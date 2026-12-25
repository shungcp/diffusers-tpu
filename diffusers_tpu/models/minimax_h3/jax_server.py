"""MiniMax-H3 native JAX, resident server: load models once, serve requests.

`jax_pipeline.py` handles one request per process (the text tower is freed
after encoding and the DiT before decoding), so a second request would reload
and recompile. This splits it into a load phase and a per-request phase:

* **Resident on chip**: DiT (tensor parallel, ~7.5 GiB per chip) and the
  decoder (tensor parallel -- a replicated decoder does not fit next to a
  resident DiT).
* **Resident on host, moved to chip per request**: text tower (62 GiB,
  7.75 per chip), vision tower, VAE encoder. `device_put` per request and
  deleted right after use.
* **Per-request arrays passed as arguments**: the packed layout
  (`position_ids` / `token_tags` / row indices / per-row timestep index).
  `jax_pipeline` closes over them as constants, so every prompt is a new
  program; here prompts of the same length share one compilation. Sparse
  block tables are cached per layout.

The per-request math is the same as `jax_pipeline` (same modules, same wiring).

  python -m diffusers_tpu.models.minimax_h3.jax_server --requests reqs.jsonl --out out

Each line of `reqs.jsonl` is a JSON object: `{"tag": .., "prompt": ..,
"reference": optional, "seed": optional, "lossy": optional,
"num_frames": optional, "height": optional, "width": optional}`.
"""

import argparse
import functools
import json
import os
import time

import numpy as np

from .jax_pipeline import (TEXT_ENCODER_LAYER, _step_sigmas, decode_chunk_batch,
                           scheduler_step, sigma_schedule)


def parse_args():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model-id", default="MiniMaxAI/MiniMax-H3",
                  help="Cached Hugging Face repo ID, local snapshot dir, or gs:// URI")
  ap.add_argument("--requests", required=True, help="JSON lines file, one request per line")
  ap.add_argument("--out", default="out")
  ap.add_argument("--height", type=int, default=768)
  ap.add_argument("--width", type=int, default=1344)
  ap.add_argument("--num-frames", type=int, default=345)
  ap.add_argument("--steps", type=int, default=20)
  ap.add_argument("--shift", type=float, default=12.0)
  ap.add_argument("--audio-shift", type=float, default=3.0)
  ap.add_argument("--block-q", type=int, default=2048)
  ap.add_argument("--block-kv", type=int, default=4096,
                  help="4096 is fastest on v7x and 345-frame t2va (with "
                       "kv_mask_last_only=1); pass 2048 for shorter clips.")
  ap.add_argument("--pad-sequence-to", type=int, default=2048)
  ap.add_argument("--full-lane-rope", action=argparse.BooleanOptionalAction,
                  default=True)
  ap.add_argument("--decode-chunk-batch", type=int, default=0)  # 0 = auto
  # With a resident DiT and a tensor-parallel decoder, per-chunk scratch memory
  # is much larger than in the pipeline: K=10 needs 42.58 GiB and OOMs.
  # Auto only balances chunks under this cap. 0 = 8 at 480p and below
  # (2.7 -> 2.4 s), 4 above (8 at 768p needs 27.6 GiB and OOMs).
  ap.add_argument("--decode-chunk-cap", type=int, default=0)
  ap.add_argument("--no-audio", action="store_true",
                  help="Skip the audio VAE decode (video-only output).")
  ap.add_argument("--vae-tile-overlap-px", type=int, default=32)
  ap.add_argument("--cache-threshold", type=float, default=None,
                  help="step-skip threshold for requests with lossy=true; defaults "
                       "per workflow: t2va 0.20, ref2va 0.15 (chosen by visual review)")
  ap.add_argument("--sparse-window", type=int, default=16,
                  help="sparse attention window for requests with lossy=true (t2va and ref2va)")
  ap.add_argument("--sparse-dense-steps", type=int, default=6)
  ap.add_argument("--text-resident", action="store_true",
                  help="Keep the text and vision towers on the chips after the "
                       "first request instead of moving them from host each "
                       "time. Fits at 480p beside the DiT and decoder; at 768p "
                       "the decoder no longer fits.")
  ap.add_argument("--pika-fl2va", default="",
                  help="Pika-H3-Flex fl2va adapter dir: text-to-video requests use "
                       "its six-step ladder and re-noising sampler")
  ap.add_argument("--pika-ref2va", default="",
                  help="Pika-H3-Flex ref2va adapter dir, for reference requests")
  ap.add_argument("--compile-cache", default="")
  ap.add_argument("--warmup", default="",
                  help="request file used to precompile every shape at startup (3 steps, "
                       "sparse from step 1, results discarded) so the first real request "
                       "runs at steady state. Same format as --requests")
  ap.add_argument("--ref-aspect-buckets", default="",
                  help="center-crop each reference to the nearest of these width:height "
                       "ratios ('default' = 13 common ones, or e.g. '16:9,9:16,1:1') so any "
                       "reference size maps to a few compiled shapes; changes the input by "
                       "the crop (off by default: references keep their own ratio)")
  ap.add_argument("--ref-pad-buckets", action="store_true",
                  help="exact alternative to --ref-aspect-buckets: keep each reference as is but "
                       "pad its vision patches, text, encoder tiles and DiT reference rows to "
                       "buckets (padding masked), so references of different sizes share "
                       "programs with unchanged output; sizes via --vision-bucket, "
                       "--text-bucket-ref, --ref-row-bucket, --enc-tile-bucket")
  ap.add_argument("--vision-bucket", type=int, default=8192,
                  help="with --ref-pad-buckets: vision patches padded to a multiple of this")
  ap.add_argument("--text-bucket-ref", type=int, default=4096,
                  help="with --ref-pad-buckets: ref2va text (vision tokens included) padded "
                       "to a multiple of this")
  ap.add_argument("--ref-row-bucket", type=int, default=4096,
                  help="with --ref-pad-buckets: DiT reference rows padded to a multiple of this")
  ap.add_argument("--enc-tile-bucket", type=int, default=1,
                  help="with --ref-pad-buckets: encode the reference by fixed-size tile groups "
                       "(one encoder program for every size); 0 = per-size program")
  ap.add_argument("--warmup-ref-buckets", action="store_true",
                  help="with --ref-aspect-buckets or --ref-pad-buckets: at startup run one 3-step "
                       "ref2va request per aspect bucket (a synthetic reference, the first ref2va "
                       "prompt of --requests) so those shapes are compiled before serving "
                       "(cached on disk afterwards)")
  ap.add_argument("--fp8", action="store_true",
                  help="float8_e4m3fn weights and activations for DiT linears (native fp8 MXU "
                       "on v7x). Do not use on v6e (no fp8 MXU; use --int8 instead): lossless "
                       "t2va 112.4 -> 120.7 s, DINO 0.9709 -> 0.9377")
  ap.add_argument("--int8", action="store_true",
                  help="W8A8 int8 weights and activations for DiT linears (native int8 MXU "
                       "on v6e/v5e; keeps text encoder, VAE, and multi-chip adaln_proj in bf16)")
  ap.add_argument("--qk-fp8", action="store_true",
                  help="Cast Q and K to float8_e4m3fn inside Pallas splash attention")
  ap.add_argument("--chips", type=int, default=0,
                  help="Use this many JAX devices; 0 uses all available devices")
  ap.add_argument("--text-bucket", type=int, default=256,
                  help="pad text length to a multiple of this so prompts in the same bucket "
                       "share one compilation (attention masks to the real length); 0 disables")
  return ap.parse_args()


class Server:
  """Load once; call `generate(req)` per request."""

  def __init__(self, args):
    os.environ.setdefault(
        "LIBTPU_INIT_ARGS",
        "--xla_tpu_enable_async_collective_fusion=true "
        "--xla_tpu_enable_async_collective_fusion_multiple_steps=true "
        "--xla_tpu_overlap_compute_collective_tc=true "
        "--xla_enable_async_all_gather=true "
        "--xla_enable_async_collective_permute=true "
        "--xla_tpu_scoped_vmem_limit_kib=65536",
    )
    os.environ.setdefault("DT_PAD_SEQUENCE_TO", str(args.pad_sequence_to))
    os.environ.setdefault("DT_FULL_LANE_ROPE", "1" if args.full_lane_rope else "0")
    import jax
    import jax.numpy as jnp
    from flax import nnx

    if args.compile_cache:
      jax.config.update("jax_compilation_cache_dir", args.compile_cache)
      jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
      jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)

    from . import jax_dit as dit
    from . import jax_text as jtext
    from . import jax_vae as jvae
    from . import jax_vision as jvision
    from ..qwen3_vl import jax_vision as _qv
    _qv.ATTN_CHUNK = int(os.environ.get("DT_VISION_ATTN_CHUNK", "2048"))
    # Shard the vision tower's 16 heads across chips (2 per chip on 8 chips),
    # which keeps the 2048 attention chunk affordable.
    _qv.HEAD_SHARD_AXIS = "tp"
    from diffusers_tpu.kernels import mesh_attention
    from diffusers_tpu.kernels import splash as csa
    from jax.sharding import NamedSharding, PartitionSpec as P

    self.a, self.jax, self.jnp, self.nnx = args, jax, jnp, nnx
    self.dit, self.jvae = dit, jvae
    self.mesh_attention = mesh_attention
    self.NS, self.P = NamedSharding, P
    t0 = time.perf_counter()
    devices = jax.devices()[:args.chips] if args.chips else jax.devices()
    self.mesh = mesh = jax.make_mesh((len(devices),), ("tp",),
                                     devices=devices,
                                     axis_types=(jax.sharding.AxisType.Auto,))
    from ...hub import join_path, resolve_snapshot, stage_metadata
    self.snapshot = snapshot = resolve_snapshot(args.model_id)
    self.meta_dir = meta_dir = stage_metadata(snapshot)
    self.dtype = dtype = jnp.bfloat16
    text_dir = join_path(snapshot, "text_encoder")

    # -- Host-resident: text tower, vision tower, VAE encoder -------------
    from transformers import AutoTokenizer
    self.tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(meta_dir, "tokenizer"), local_files_only=True)
    self.encoder, self.cfg_text = jtext.build(text_dir, dtype=dtype, abstract=True)
    jtext.load(self.encoder, text_dir, mesh=mesh, spec_fn=jtext.param_spec,
               memory_kind="pinned_host")
    self.vision, _ = jvision.build(text_dir, dtype=dtype, abstract=True)
    jvision.load(self.vision, text_dir, mesh=mesh, spec_fn=lambda k, n: P(),
                 memory_kind="pinned_host")
    self._load_vae_encoder()
    print(f"[server] text tower / vision tower / VAE encoder on host {time.perf_counter() - t0:.0f}s",
          flush=True)

    # -- Resident on chip: DiT -------------------------------------------
    _, Transformer = dit._build_modules()
    transformer = nnx.eval_shape(
        lambda: Transformer(**dit.CONFIG_FULL, dtype=dtype, rngs=nnx.Rngs(0)))
    # Two weight sets: t2va uses transformer/, ref2va uses transformer_ref/ (same
    # config). Both do not fit at once, so the active one is reloaded on workflow switch.
    self.Transformer = Transformer
    self.dit_kind = None
    self.pika = None
    self.transformer = transformer
    self._sdpa_build()
    self._load_decoder()
    self.calls = {}           # (kind, sparse layout) -> compiled DiT call
    # The video decoder runs on fixed-size tiles, so one program serves
    # every request of the default size; compile it now instead of in the
    # first request (~50 s). `DT_WARM_VIDEO_DECODE=0` skips.
    if os.environ.get("DT_WARM_VIDEO_DECODE", "1") == "1":
      from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
          align_num_frames, video_latent_num_frames)
      tw = time.perf_counter()
      lf = video_latent_num_frames(align_num_frames(int(self.a.num_frames), 17, 5), 17, 5)
      z0 = self.jnp.zeros((1, self.dit.CONFIG_FULL["in_channels"], lf,
                           self.a.height // 16, self.a.width // 16), self.jnp.float32)
      with self.jax.set_mesh(self.mesh):
        np.asarray(self._decode_latents(z0))
      print(f"[server] video decode warmed {time.perf_counter() - tw:.0f}s", flush=True)
    self._audio_compiling = {}
    print(f"[server] ready {time.perf_counter() - t0:.0f}s", flush=True)

  # ---------------------------------------------------------------------
  def _to_device(self, tree):
    jax = self.jax
    return jax.tree.map(
        lambda v: jax.device_put(v, self.NS(self.mesh, v.sharding.spec,
                                            memory_kind="device")), tree)

  def _load_vae_encoder(self):
    import torch
    from ...hub import join_path
    from ...safetensors_io import stream_matching
    jax, nnx, jvae = self.jax, self.nnx, self.jvae
    vae_dir = join_path(self.snapshot, "vae")
    params = {
        k: val.to(torch.float32).numpy().copy()
        for k, val in stream_matching(
            vae_dir, lambda k: k.startswith(("encoder.", "quant_conv.")),
            framework="pt")
    }
    ecfg = jvae.encoder_config(vae_dir)
    enc = jvae.Encoder3d(dtype=self.jnp.float32, rngs=nnx.Rngs(0), **ecfg)
    jvae.load_encoder(enc, params)
    qc = jvae.PostQuantConv(ecfg["latent_channels"] * 2, dtype=self.jnp.float32,
                            rngs=nnx.Rngs(0))
    jvae.load_quant_conv(qc, params, prefix="quant_conv.")
    self._eg, es = nnx.split(enc)
    self._qg, qs = nnx.split(qc)
    host = self.NS(self.mesh, self.P(), memory_kind="pinned_host")
    self._es_host = jax.device_put(es, host)
    self._qs_host = jax.device_put(qs, host)
    with open(os.path.join(self.meta_dir, "vae", "config.json")) as f:
      self.vae_cfg = json.load(f)

    eg, qg = self._eg, self._qg

    @jax.jit
    def encode_one(es, qs, tile):
      with jax.default_matmul_precision(os.environ.get("DT_VAE_ENC_PRECISION", "high")):
        return nnx.merge(qg, qs)(nnx.merge(eg, es)(tile))
    self._encode_one = encode_one

  def _sdpa_build(self):
    jax, jnp, a, mesh, dit = self.jax, self.jnp, self.a, self.mesh, self.dit
    from diffusers_tpu.kernels import splash as csa
    local = functools.partial(csa.attention, scale=None, block_q=a.block_q,
                              block_kv=a.block_kv, block_kv_compute=a.block_kv,
                              use_fixed_m=True, qk_fp8=a.qk_fp8)
    ma = self.mesh_attention
    from jax.experimental.shard_map import shard_map
    max_pad = (
        max(a.text_bucket, a.text_bucket_ref + a.ref_row_bucket)
        if a.ref_pad_buckets
        else a.text_bucket
    )
    allow_lo = os.environ.get("DT_SPLASH_KV_MASK_LAST_ONLY", "1") == "1"

    def sdpa(q, k, v, kv_len=None, *, pre_centered_k=False, k_norm_max=None,
             q_norm_max=None, static_m=None, pre_scaled=False):
      kw = {}
      if pre_scaled:
        kw["pre_scaled"] = True
      if static_m is not None:
        kw["static_m"] = static_m
      elif q_norm_max is not None:
        kw["q_norm_max"] = q_norm_max
      if kv_len is None:
        if not pre_centered_k and static_m is None:
          k = k - jnp.mean(k, axis=2, keepdims=True)
        fn = functools.partial(local, **kw) if kw else local
        with jax.default_matmul_precision("default"):
          return dit.on_tp_mesh(
              fn, mesh, q, k, v, True,
              k_norm_max=None if static_m is not None else k_norm_max)
      # Bucketed shape: mean of k over real rows only, padded rows zeroed (so
      # the kernel's fixed-m bound is not raised); kv_len is a replicated scalar.
      if not pre_centered_k and static_m is None:
        keep = (jnp.arange(k.shape[2]) < kv_len)[None, None, :, None]
        mean = jnp.sum(jnp.where(keep, k, 0).astype(jnp.float32), axis=2,
                       keepdims=True) / kv_len
        k = jnp.where(keep, k - mean.astype(k.dtype), 0)
      seq_k = int(k.shape[2])
      bkv_eff = min(a.block_kv, seq_k)
      r_k = seq_k % bkv_eff
      last_len = r_k if r_k else bkv_eff
      if allow_lo and max_pad > 0 and seq_k >= 2048 and last_len >= max_pad:
        kw["kv_mask_last_only"] = True
      fn = functools.partial(local, **kw) if kw else local
      qs, kvs, out_c = ma._partition_specs(mesh, q.shape, True)
      n = jnp.reshape(kv_len, (1,)).astype(jnp.int32)
      with jax.default_matmul_precision("default"):
        if k_norm_max is not None and static_m is None:
          kn_spec = self.P(dit.tp_axis_name(mesh)) if dit.tp_axis_size(mesh) > 1 else self.P()
          out = shard_map(
              lambda a_, b_, c_, m_, kn_: fn(a_, b_, c_, kv_len=m_[0], k_norm_max=kn_),
              mesh=mesh, in_specs=(qs, kvs, kvs, self.P(), kn_spec),
              out_specs=qs, check_rep=False)(q, k, v, n, k_norm_max)
        else:
          out = shard_map(
              lambda a_, b_, c_, m_: fn(a_, b_, c_, kv_len=m_[0]),
              mesh=mesh, in_specs=(qs, kvs, kvs, self.P()),
              out_specs=qs, check_rep=False)(q, k, v, n)
      return jax.lax.with_sharding_constraint(out, out_c)

    sdpa.accepts_hoisted_kv = True
    sdpa.accepts_kv_len = True
    self.sdpa = sdpa

  def _sparse_sdpa(self, seq, qlen, vs, rpf, window):
    """Same block table as `jax_pipeline`: padded q length x real kv length."""
    jax, jnp, a, mesh = self.jax, self.jnp, self.a, self.mesh
    from ...kernels import sparse_splash
    bq, bkv = min(a.block_q, qlen), min(a.block_kv, seq)
    reach = window * rpf
    table = []
    for i in range(-(-qlen // bq)):
      q0, q1 = i * bq, min((i + 1) * bq, qlen)
      table.append([j for j in range(-(-seq // bkv))
                    if q0 < vs or j * bkv < vs
                    or (j * bkv < q1 + reach and min((j + 1) * bkv, seq) > q0 - reach)])
    kept = sum(len(r) for r in table)
    full = len(table) * (-(-seq // bkv))
    if kept == full:
      return None, kept, full
    def _make_sparse_fn(tab_use):
      loc = functools.partial(sparse_splash.attention, scale=None,
                              block_q=a.block_q, block_kv=a.block_kv,
                              block_kv_compute=a.block_kv, use_fixed_m=True,
                              qk_fp8=a.qk_fp8, kv_table=tab_use)
      def _call(q, k, v, *, pre_centered_k=False, k_norm_max=None,
                q_norm_max=None, static_m=None, pre_scaled=False):
        if k.shape[2] != seq or q.shape[2] < bq:
          return dense(q, k, v, pre_centered_k=pre_centered_k,
                       k_norm_max=k_norm_max, q_norm_max=q_norm_max,
                       static_m=static_m, pre_scaled=pre_scaled)
        if not pre_centered_k and static_m is None:
          k = k - jnp.mean(k, axis=2, keepdims=True)
        kw = {}
        if pre_scaled:
          kw["pre_scaled"] = True
        if static_m is not None:
          kw["static_m"] = static_m
        elif q_norm_max is not None:
          kw["q_norm_max"] = q_norm_max
        fn = functools.partial(loc, **kw) if kw else loc
        with jax.default_matmul_precision("default"):
          return self.dit.on_tp_mesh(
              fn, mesh, q, k, v, True,
              k_norm_max=None if static_m is not None else k_norm_max)
      return _call

    sdpa = _make_sparse_fn(table)
    sdpa.accepts_hoisted_kv = True

    def _for_slab(s_i, e_i):
      if s_i % bq != 0:
        return dense
      sub_tab = table[s_i // bq : -(-e_i // bq)]
      kept_i = sum(len(r) for r in sub_tab)
      full_i = len(sub_tab) * (-(-seq // bkv))
      if kept_i == full_i:
        return dense
      return _make_sparse_fn(sub_tab)

    sdpa.for_slab = _for_slab
    return sdpa, kept, full

  def _sparse_table(self, qlen, seq_real, vs, rpf, window, seq_shape):
    """Block table (numpy): q blocks span the padded q length, kv blocks only the
    real length; fixed width."""
    a = self.a
    bq, bkv = min(a.block_q, qlen), min(a.block_kv, seq_shape)
    reach = window * rpf
    nq, W = -(-qlen // bq), -(-qlen // bkv)
    rows = []
    for i in range(nq):
      q0, q1 = i * bq, min((i + 1) * bq, qlen)
      rows.append([j for j in range(-(-seq_real // bkv))
                   if q0 < vs or j * bkv < vs
                   or (j * bkv < q1 + reach and min((j + 1) * bkv, seq_real) > q0 - reach)])
    tab = np.array([[r + [r[-1]] * (W - len(r)) for r in rows]], np.int32)
    cnt = np.array([[len(r) for r in rows]], np.int32)
    return tab, cnt, W

  def _call_sparse_dyn(self, qlen, W):
    """Sparse DiT call: block table, counts, and kv length are all arguments."""
    key = (self.dit_kind or "t2va", "sparse_dyn", qlen, W)
    if key in self.calls:
      return self.calls[key]
    jax, jnp, nnx, a, mesh = self.jax, self.jnp, self.nnx, self.a, self.mesh
    from ...kernels import sparse_splash
    from jax.experimental.shard_map import shard_map
    graphdef, dense, ma, P = self.graphdef, self.sdpa, self.mesh_attention, self.P

    max_pad = (
        max(a.text_bucket, a.text_bucket_ref + a.ref_row_bucket)
        if a.ref_pad_buckets
        else a.text_bucket
    )
    allow_lo = os.environ.get("DT_SPLASH_KV_MASK_LAST_ONLY", "1") == "1"
    bq_sp = min(a.block_q, qlen)

    @jax.jit
    def call(state, video, audio, text, t, row_step, token_tags, position_ids,
             video_idx, audio_idx, text_idx, seq_len, text_len, tab, cnt):
      def _make_dyn_attn(tab_use, cnt_use, expect_q):
        def _fn(q, k, v, kv_len=None, *, pre_centered_k=False, k_norm_max=None,
                q_norm_max=None, static_m=None, pre_scaled=False):
          if q.shape[2] != expect_q or kv_len is None:
            return dense(q, k, v, kv_len=kv_len, pre_centered_k=pre_centered_k,
                         k_norm_max=k_norm_max, q_norm_max=q_norm_max,
                         static_m=static_m, pre_scaled=pre_scaled)
          if not pre_centered_k and static_m is None:
            keep = (jnp.arange(k.shape[2]) < kv_len)[None, None, :, None]
            mean = jnp.sum(jnp.where(keep, k, 0).astype(jnp.float32), axis=2,
                           keepdims=True) / kv_len
            k = jnp.where(keep, k - mean.astype(k.dtype), 0)
          seq_k = int(k.shape[2])
          bkv_eff = min(a.block_kv, seq_k)
          r_k = seq_k % bkv_eff
          last_len = r_k if r_k else bkv_eff
          kv_lo = bool(allow_lo and max_pad > 0 and seq_k >= 2048 and last_len >= max_pad)
          qs, kvs, out_c = ma._partition_specs(mesh, q.shape, True)
          n = jnp.reshape(kv_len, (1,)).astype(jnp.int32)
          kw = {"kv_mask_last_only": kv_lo}
          if pre_scaled:
            kw["pre_scaled"] = True
          if static_m is not None:
            kw["static_m"] = static_m
          elif q_norm_max is not None:
            kw["q_norm_max"] = q_norm_max
          with jax.default_matmul_precision("default"):
            if k_norm_max is not None and static_m is None:
              kn_spec = P(self.dit.tp_axis_name(mesh)) if self.dit.tp_axis_size(mesh) > 1 else P()
              local_kn = lambda a_, b_, c_, m_, t_, c2_, kn_: sparse_splash.attention(
                  a_, b_, c_, scale=None, block_q=a.block_q, block_kv=a.block_kv,
                  block_kv_compute=a.block_kv, use_fixed_m=True, qk_fp8=a.qk_fp8,
                  kv_table_dyn=(t_, c2_), kv_len=m_[0], k_norm_max=kn_, **kw)
              out = shard_map(local_kn, mesh=mesh,
                              in_specs=(qs, kvs, kvs, P(), P(), P(), kn_spec),
                              out_specs=qs, check_rep=False)(q, k, v, n, tab_use, cnt_use, k_norm_max)
            else:
              local = lambda a_, b_, c_, m_, t_, c2_: sparse_splash.attention(
                  a_, b_, c_, scale=None, block_q=a.block_q, block_kv=a.block_kv,
                  block_kv_compute=a.block_kv, use_fixed_m=True, qk_fp8=a.qk_fp8,
                  kv_table_dyn=(t_, c2_), kv_len=m_[0], **kw)
              out = shard_map(local, mesh=mesh,
                              in_specs=(qs, kvs, kvs, P(), P(), P()),
                              out_specs=qs, check_rep=False)(q, k, v, n, tab_use, cnt_use)
          return jax.lax.with_sharding_constraint(out, out_c)
        return _fn

      attn = _make_dyn_attn(tab, cnt, qlen)
      attn.accepts_hoisted_kv = True
      attn.accepts_kv_len = True

      def _for_slab(s_i, e_i):
        if s_i % bq_sp != 0:
          return dense
        b0, b1 = s_i // bq_sp, -(-e_i // bq_sp)
        return _make_dyn_attn(tab[:, b0:b1, :], cnt[:, b0:b1], e_i - s_i)

      attn.for_slab = _for_slab
      model = nnx.merge(graphdef, state)
      return model(video, audio, text, t, row_step, token_tags, position_ids,
                   video_idx, audio_idx, text_idx, sdpa=attn, segments=None,
                   seq_len=seq_len, text_len=text_len)
    self.calls[key] = call
    return call

  def _ensure_dit(self, kind):
    """Put the t2va / ref2va DiT on chip (reloaded only on workflow switch)."""
    if self.dit_kind == kind:
      return
    jax, nnx, dit = self.jax, self.nnx, self.dit
    t0 = time.perf_counter()
    if self.dit_kind is not None:
      # Drop only the DiT weights and its compiled calls. Do not call
      # `jax.clear_caches()`: that also evicts the decoder / text / encoder
      # programs (~18 s extra decode on the next request). The DiT calls must be
      # dropped, since keeping both workflows' programs holds their HBM and the
      # first ref2va request hits RESOURCE_EXHAUSTED; cost is 3-8 s extra on the
      # first request after a switch (reloaded from the compile cache).
      del self.state
      self.calls.clear()
    self.transformer = nnx.eval_shape(
        lambda: self.Transformer(**dit.CONFIG_FULL, dtype=self.dtype,
                                 rngs=nnx.Rngs(0)))
    adapter = self.a.pika_ref2va if kind == "ref2va" else self.a.pika_fl2va
    lora, self.pika = None, None
    if adapter:
      lora, self.pika = dit.load_lora(adapter)
    from ...hub import join_path
    dit.load_transformer(self.transformer, join_path(
        self.snapshot, "transformer_ref" if kind == "ref2va" else "transformer"),
        mesh=self.mesh, lora=lora)
    del lora
    if self.a.fp8 and self.a.int8:
      raise ValueError("Cannot enable both --fp8 and --int8")
    if self.a.fp8:
      dit.quantize_transformer_fp8(self.transformer, mesh=self.mesh)
    elif self.a.int8:
      dit.INT8_ACT = True
      dit.quantize_transformer_int8(self.transformer, mesh=self.mesh)
    dit.optimize_for_inference(
        self.transformer,
        mesh=self.mesh,
        fuse_qkv=os.environ.get("DT_JAX_FUSE_QKV", "0") == "1",
        perm_rope=os.environ.get("DT_JAX_PERM_ROPE", "0") == "1",
        fold_q_scale=os.environ.get("DT_JAX_FOLD_Q_SCALE", "1") == "1",
        static_fixed_m=os.environ.get("DT_JAX_STATIC_FIXED_M", "1") == "1",
        qk_fp8=self.a.qk_fp8,
    )
    self.graphdef, self.state = nnx.split(self.transformer)
    # Copy the time_embedder weights needed by the skip criterion to host, then
    # drop the module itself: it still references the on-chip arrays, which
    # would otherwise keep HBM pinned even if `self.state` is moved to host.
    te = self.transformer.time_embedder
    self.te_w = [np.asarray(x, np.float64) for x in (
        te.linear_1.weight[...], te.linear_1.bias[...],
        te.linear_2.weight[...], te.linear_2.bias[...])]
    self.transformer = None
    self.dit_kind = kind
    print(f"[server] DiT {kind} on chip {time.perf_counter() - t0:.0f}s", flush=True)

  def _call(self, attn, key):
    """Compiled DiT call; layout arrays are arguments, not constants."""
    if key in self.calls:
      return self.calls[key]
    jax, nnx = self.jax, self.nnx
    graphdef = self.graphdef

    @jax.jit
    def call(state, video, audio, text, t, row_step, token_tags, position_ids,
             video_idx, audio_idx, text_idx, seq_len, text_len):
      model = nnx.merge(graphdef, state)
      return model(video, audio, text, t, row_step, token_tags, position_ids,
                   video_idx, audio_idx, text_idx, sdpa=attn, segments=None,
                   seq_len=seq_len, text_len=text_len)
    self.calls[key] = call
    return call

  def _load_decoder(self):
    from ...hub import join_path
    from ...safetensors_io import stream_matching
    jax, jnp, nnx, jvae, mesh = self.jax, self.jnp, self.nnx, self.jvae, self.mesh
    dec_dtype = self.dtype
    decoder = nnx.eval_shape(
        lambda: jvae.ViTDecoder(**jvae.CONFIG, dtype=dec_dtype, rngs=nnx.Rngs(0)))
    post_q = jvae.PostQuantConv(jvae.CONFIG["in_channels"], dtype=dec_dtype,
                                rngs=nnx.Rngs(0))
    params = {}
    for k, val in stream_matching(
        join_path(self.snapshot, "vae"),
        lambda k: k.startswith(("decoder.", "post_quant_conv.")),
        framework="flax"):
      if k.startswith("decoder."):
        params[k] = val
      else:
        leaf = getattr(post_q, k.split(".")[-1])
        leaf.value = jnp.asarray(val).astype(
            leaf.value.dtype).reshape(leaf.value.shape)
    _hbm = (mesh.devices.flat[0].memory_stats() or {}).get("bytes_limit", 0) / 2**30
    _use_local_vae = (
        self.dit.tp_axis_size(mesh) > 1
        and (_hbm == 0 or _hbm >= 24)
        and os.environ.get("DT_VAE_LOCAL_SHARD_MAP", "1") == "1"
    )
    # Replicated ViTDecoder weights are only ~0.62 GiB in BF16 (fits easily
    # beside the ~7.5 GiB/chip resident DiT) and let each chip decode 1/8 of
    # the spatial tiles locally inside one `shard_map` with zero ICI collectives.
    jvae.load_decoder(decoder, params, mesh=None if _use_local_vae else mesh)
    self.dec_graph, self.dec_state = nnx.split(decoder)
    pq_graph, pq_state = nnx.split(post_q)
    if _use_local_vae:
      self.dec_state = jax.device_put(self.dec_state, self.NS(mesh, self.P()))
      pq_state = jax.device_put(pq_state, self.NS(mesh, self.P()))
    self._pq_state = pq_state
    self._use_local_vae = _use_local_vae
    dec_graph = self.dec_graph
    NS, P = self.NS, self.P
    from diffusers_tpu.kernels import splash as csa
    _vbq = int(os.environ.get("DT_VAE_BLOCK_Q", "1024"))
    _vbkv = int(os.environ.get("DT_VAE_BLOCK_KV", "1024"))
    _vae_local = functools.partial(
        csa.attention, scale=None, block_q=_vbq, block_kv=_vbkv,
        block_kv_compute=_vbkv, use_fixed_m=True, static_m=12.0)

    def vae_sdpa(q, k, v):
      with jax.default_matmul_precision("default"):
        return self.dit.on_tp_mesh(_vae_local, mesh, q, k, v, True)

    @functools.partial(jax.jit, out_shardings=NS(mesh, P()))
    def decode(state, z, pq=pq_state):
      with jax.default_matmul_precision("highest"):
        z = nnx.merge(pq_graph, pq)(z)
        return nnx.merge(dec_graph, state)(z, sdpa=vae_sdpa)
    self._decode = decode
    self._decode_sharded_tiles = None
    if _use_local_vae:
      from jax.experimental.shard_map import shard_map as _shard_map
      _tile_ax = self.dit.tp_axis_name(mesh)
      _sdpa_local_vae = jvae.make_local_sdpa(block_q=_vbq, block_kv=_vbkv)

      @functools.partial(jax.jit, out_shardings=NS(mesh, P(_tile_ax)))
      def _decode_sharded_tiles(state, pq, stacked):
        def _local_tiles(st, pqs, local_t):
          n_loc, b_ch = local_t.shape[:2]
          flat_z = local_t.reshape((n_loc * b_ch,) + local_t.shape[2:])
          with jax.default_matmul_precision("highest"):
            flat_z = nnx.merge(pq_graph, pqs)(flat_z)
          out = nnx.merge(dec_graph, st)(flat_z, sdpa=_sdpa_local_vae)
          return out.reshape((n_loc, b_ch) + out.shape[1:])

        return _shard_map(
            _local_tiles, mesh=mesh,
            in_specs=(P(), P(), P(_tile_ax)),
            out_specs=P(_tile_ax), check_rep=False,
        )(state, pq, stacked)
      self._decode_sharded_tiles = _decode_sharded_tiles
    self.lat_mean = jnp.asarray(self.vae_cfg["latents_mean"], jnp.float32).reshape(1, -1, 1, 1, 1)
    self.lat_std = jnp.asarray(self.vae_cfg["latents_std"], jnp.float32).reshape(1, -1, 1, 1, 1)
    self.audio_dec = None
    if not self.a.no_audio:
      from diffusers_tpu.models.minimax_h3.audio_decode import AudioDecoder
      _hbm = (mesh.devices.flat[0].memory_stats() or {}).get("bytes_limit", 0) / 2**30
      _audio_cpu = mesh.devices.size == 1 and (0 < _hbm < 50)
      self.audio_dec = AudioDecoder(
          self.snapshot, on_cpu=_audio_cpu, devices=list(mesh.devices.flat))
      # Compile once for the default length; otherwise the first request
      # pays about 64 s for it.
      from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
          align_num_frames, audio_latent_num_frames)
      n = audio_latent_num_frames(align_num_frames(int(self.a.num_frames), 17, 5))
      if not _audio_cpu:
        self.audio_dec.decode(np.zeros((2 * n, self.audio_dec.channels), np.float32))
        self._audio_warm_n = n

  # ---------------------------------------------------------------------
  def _encode_text(self, prompt, reference_image):
    """Move the text (+ vision) tower from host, run, delete. Returns
    (embeds, text tags, host-side prep)."""
    jax, jnp, nnx = self.jax, self.jnp, self.nnx
    from . import jax_ref2va as r2v
    # The ref2va text program (7183 tokens + vision tower) can exceed the HBM
    # left beside a resident DiT; most of it is the vision tower's chunked score
    # matrix. Shrinking/sharding the chunk avoids moving the DiT (which costs
    # ~12 s per request). `DT_SERVER_PARK=1` parks the DiT on host instead.
    parked = (os.environ.get("DT_SERVER_PARK") == "1" and reference_image is not None
              and getattr(self, "state", None) is not None)
    if parked:
      t_park = time.perf_counter()
      self.state = jax.tree.map(
          lambda v: jax.device_put(v, self.NS(self.mesh, v.sharding.spec,
                                              memory_kind="pinned_host")),
          self.state)
      jax.block_until_ready(self.state)
      self._park_s = time.perf_counter() - t_park
    t_h2d = time.perf_counter()
    resident = self.a.text_resident
    if resident and getattr(self, "_enc_dev", None) is not None:
      enc = self._enc_dev
    else:
      enc_g, enc_host = nnx.split(self.encoder)
      enc = nnx.merge(enc_g, self._to_device(enc_host))
      jax.block_until_ready(nnx.state(enc))
      if resident:
        # --text-resident: the towers stay on the chips after the first
        # request (480p leaves room for them beside the DiT and decoder).
        self._enc_dev = enc
    t_h2d = time.perf_counter() - t_h2d
    with jax.set_mesh(self.mesh):
      if reference_image is not None:
        if resident and getattr(self, "_vis_dev", None) is not None:
          vis = self._vis_dev
        else:
          vis_g, vis_host = nnx.split(self.vision)
          vis = nnx.merge(vis_g, self._to_device(vis_host))
          if resident:
            self._vis_dev = vis
        t_prep = time.perf_counter()
        pres = r2v.presentation(self.snapshot, prompt, reference_image,
                                vision_cache=self._ref_entry(reference_image))
        pos3 = r2v.text_positions(self.snapshot, pres["ids"], pres["grid_thw"],
                                  pres["mm_token_type_ids"])
        t_prep = time.perf_counter() - t_prep
        t_fwd = time.perf_counter()
        # As in t2va: pad the causal text tower's tail (positions continue),
        # then slice the output back.
        n_real = int(pres["ids"].shape[0])
        b = self.a.text_bucket
        pres_in, pos_in = pres, pos3
        if b:
          pad_to = -(-n_real // b) * b
          pad_id = self.tokenizer.pad_token_id or 0
          pres_in = dict(pres, ids=np.concatenate(
              [pres["ids"], np.full(pad_to - n_real, pad_id, pres["ids"].dtype)]))
          tail = pos3[:, -1:] + np.arange(1, pad_to - n_real + 1)[None, :]
          pos_in = np.concatenate([pos3, tail], axis=1)
        if self.a.ref_pad_buckets:
          emb = self._text_vision_padded(enc, vis, pres, pos3, n_real)
        else:
          emb = r2v.encode_text_with_vision(enc, vis, pres_in, pos_in, self.cfg_text,
                                            self.dtype, TEXT_ENCODER_LAYER, jit=True)
        emb = jax.block_until_ready(emb)
        if b and not self.a.ref_pad_buckets:
          emb = self._zero_tail(emb, n_real)  # keep the bucket length: no per-length slice program
        else:
          emb = emb[:, :n_real]
        if not resident:
          r2v.release_text_jit()   # the towers go back to host after this
        del vis
        print(f"  [server] ref2va text: text tower to chip {t_h2d:.1f}s, host prep {t_prep:.1f}s, "
              f"vision+text tower {time.perf_counter() - t_fwd:.1f}s", flush=True)
        tags, extra = pres["tags"], pres
      else:
        from ..qwen3_vl import jax_text as qwen_text
        ids = np.asarray(self.tokenizer(prompt, return_tensors="np")["input_ids"], np.int32)
        n_real = ids.shape[1]
        # The text tower is causal, so tail padding cannot affect real tokens:
        # pad the input to the bucket and slice the output back, so prompts in
        # the same bucket share one compilation (avoids a ~9 s recompile).
        b = self.a.text_bucket
        if b:
          pad_to = -(-n_real // b) * b
          pad_id = self.tokenizer.pad_token_id or 0
          ids = np.concatenate(
              [ids, np.full((1, pad_to - n_real), pad_id, np.int32)], axis=1)
        pos = np.broadcast_to(np.arange(ids.shape[1])[None, :], (3, ids.shape[1]))
        cos, sin = qwen_text.mrope_cos_sin(
            pos, head_dim=self.cfg_text["head_dim"],
            rope_theta=self.cfg_text["rope_theta"],
            mrope_section=self.cfg_text["mrope_section"])
        if not hasattr(self, "_t2v_text_jit"):
          self._t2v_text_jit = nnx.jit(
              lambda m, i, c, s: m(i, c, s, stop_at_layer=TEXT_ENCODER_LAYER))
        emb = jax.block_until_ready(self._t2v_text_jit(
            enc, jnp.asarray(ids), jnp.asarray(cos, self.dtype),
            jnp.asarray(sin, self.dtype)))
        emb = self._zero_tail(emb, n_real) if b else emb[:, :n_real]
        tags, extra = np.ones(n_real, np.int64), None
    if os.environ.get("DT_EMB_NOISE"):
      # Diagnosis only: multiply the text embedding by (1 + eps * N(0,1)) to
      # measure how far a tiny, semantics-free perturbation moves the video
      # (control for the text-bucket comparison, c720/c721).
      eps = float(os.environ["DT_EMB_NOISE"])
      key = jax.random.PRNGKey(int(os.environ.get("DT_EMB_NOISE_SEED", "0")))
      jnp = self.jnp
      e32 = emb.astype(jnp.float32)
      emb = (e32 * (1 + eps * jax.random.normal(key, e32.shape))).astype(emb.dtype)
      print(f"  [emb-noise] eps={eps} seed={os.environ.get('DT_EMB_NOISE_SEED', '0')}", flush=True)
    del enc
    if parked:
      t_back = time.perf_counter()
      self.state = self._to_device(self.state)
      jax.block_until_ready(self.state)
      print(f"  [server] DiT parked on host {self._park_s:.1f}s, moved back "
            f"{time.perf_counter() - t_back:.1f}s (to make room for the ref2va text program)", flush=True)
    return emb, tags, extra

  def _zero_tail(self, emb, n_real):
    """Text rows past ``n_real`` set to zero (as the bucket padding below would), keeping the
    bucket length: slicing to the real length and padding back ran per-length eager programs,
    compiled anew for every prompt length (15 small compiles, ~0.8 s a new ref2va prompt)."""
    jnp = self.jnp
    keep = jnp.asarray((np.arange(emb.shape[1]) < n_real)[None, :, None])
    return jnp.where(keep, emb, jnp.zeros((), emb.dtype))

  def _pad_ref_rows(self, position_ids, token_tags, video_idx, seq, n_ref):
    """`--ref-pad-buckets`: reference rows padded to `--ref-row-bucket`. The
    pad rows join the reference rows in `video_idx` but sit past the real
    length at the end of the sequence, so they are masked as keys (like the
    text pad rows) and the output is unchanged."""
    jnp = self.jnp
    b = self.a.ref_row_bucket
    if not (self.a.ref_pad_buckets and n_ref and b):
      return position_ids, token_tags, video_idx, seq, n_ref
    rb = -(-n_ref // b) * b
    rpad = rb - n_ref
    if rpad:
      position_ids = jnp.concatenate([position_ids, jnp.repeat(position_ids[-1:], rpad, axis=0)])
      token_tags = jnp.concatenate(
          [token_tags, jnp.full((rpad,), token_tags[video_idx[0]], jnp.int32)])
      video_idx = jnp.concatenate([video_idx[:n_ref],
                                   jnp.arange(seq, seq + rpad, dtype=jnp.int32),
                                   video_idx[n_ref:]])
    return position_ids, token_tags, video_idx, seq + rpad, rb

  def _text_vision_padded(self, enc, vis, pres, pos3, n_real):
    """Vision + text towers with the patches padded to `--vision-bucket` (pad
    patches masked as keys in the vision tower; their merged tokens land on
    the last text pad row) and the text to `--text-bucket-ref`, so
    references of different sizes share one program. Real rows unchanged."""
    jax, jnp, nnx = self.jax, self.jnp, self.nnx
    from ..qwen3_vl import jax_text as qwen_text
    from ..qwen3_vl import jax_vision as qv
    a = self.a
    merge = pres["processor"].image_processor.merge_size ** 2
    pix = pres["pixel_values"]
    npatch = pix.shape[0]
    pb = -(-npatch // a.vision_bucket) * a.vision_bucket
    vpad = pb - npatch
    tbr = a.text_bucket_ref
    tb = -(-(n_real + 1) // tbr) * tbr          # at least one pad row
    pad_id = self.tokenizer.pad_token_id or 0
    ids = np.concatenate([pres["ids"], np.full(tb - n_real, pad_id, pres["ids"].dtype)])
    pos = np.concatenate([pos3, pos3[:, -1:] + np.arange(1, tb - n_real + 1)[None, :]], axis=1)
    vmeta = qv.vision_metadata(pres["grid_thw"])
    vcos, vsin = qv.vision_rope(vmeta["position_ids"])
    ii, iw = vmeta["interp_indices"], vmeta["interp_weights"]
    pix = np.concatenate([pix, np.zeros((vpad, pix.shape[1]), pix.dtype)])
    ii = np.concatenate([ii, np.repeat(ii[-1:], vpad, axis=0)])
    iw = np.concatenate([iw, np.zeros((vpad,) + iw.shape[1:], iw.dtype)])
    vcos = np.concatenate([vcos, np.ones((vpad, vcos.shape[1]), vcos.dtype)])
    vsin = np.concatenate([vsin, np.zeros((vpad, vsin.shape[1]), vsin.dtype)])
    vpos = np.flatnonzero(ids == int(pres["image_pad_id"]))
    vpos = np.concatenate([vpos, np.full((pb // merge - vpos.shape[0],), tb - 1, vpos.dtype)])
    cos, sin = qwen_text.mrope_cos_sin(
        pos, head_dim=self.cfg_text["head_dim"], rope_theta=self.cfg_text["rope_theta"],
        mrope_section=self.cfg_text["mrope_section"])
    ge, se = nnx.split(enc)
    gv, sv = nnx.split(vis)
    fns = self.__dict__.setdefault("_tv_padded", {})
    if (ge, gv) not in fns:
      @jax.jit
      def tv(se_, sv_, pix_, ii_, iw_, vc_, vs_, ids_, c_, s_, vpos_, kv_len):
        e_, vm = nnx.merge(ge, se_), nnx.merge(gv, sv_)
        merged, deep = vm(pix_, {"interp_indices": ii_, "interp_weights": iw_}, vc_, vs_,
                          kv_len=kv_len)
        emb0 = e_.embed_tokens[...][ids_]
        emb0 = emb0.at[:, vpos_].set(merged.astype(emb0.dtype))
        return e_(ids_, c_, s_, inputs_embeds=emb0, deepstack=deep, visual_positions=vpos_,
                  stop_at_layer=TEXT_ENCODER_LAYER)
      fns[(ge, gv)] = tv
    dt = self.dtype
    return fns[(ge, gv)](se, sv, jnp.asarray(pix, dt), jnp.asarray(ii), jnp.asarray(iw),
                         jnp.asarray(vcos, dt), jnp.asarray(vsin, dt), jnp.asarray(ids)[None],
                         jnp.asarray(cos, dt), jnp.asarray(sin, dt), jnp.asarray(vpos),
                         jnp.int32(npatch))

  def _encode_reference_tiles(self, image):
    """Reference encode by tile count (`--enc-tile-bucket`): the 256 px tiles
    of any reference are stacked, padded and encoded by one program per
    count; only the small blend-and-stitch is per layout."""
    jax, jnp, jvae = self.jax, self.jnp, self.jvae
    from . import jax_ref2va as r2v
    from . import jax_pipeline as jp
    from jax.sharding import NamedSharding, PartitionSpec as P
    mesh = self.mesh
    px = np.asarray(image, np.float32).transpose(2, 0, 1)[None, :, None] / 255.0
    px = (px - np.asarray(r2v.PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)) \
        / np.asarray(r2v.PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
    x = jnp.asarray(px, jnp.float32)
    rep = self.NS(mesh, self.P())
    w = (jax.device_put(self._es_host, rep), jax.device_put(self._qs_host, rep))
    if not hasattr(self, "_enc_tiles_fns"):
      tile_sh = NamedSharding(mesh, P(mesh.axis_names[0]))
      enc1 = self._encode_one
      kib = int(os.environ.get("DT_ENC_VMEM_KIB", 16384))

      @functools.partial(jax.jit, compiler_options=(
          {"xla_tpu_scoped_vmem_limit_kib": kib} if kib else None))
      def enc_batch(w_, tiles):
        tiles = jax.lax.with_sharding_constraint(tiles, tile_sh)
        out = jax.vmap(lambda t: enc1(w_[0], w_[1], t))(tiles)
        return jax.lax.with_sharding_constraint(out, tile_sh)

      @functools.partial(jax.jit, static_argnums=(1, 2, 3, 4))
      def stitch(flat, ny, nx, yo, xo):
        rows = [[flat[i * nx + j] for j in range(nx)] for i in range(ny)]
        return jvae.stitch_encoded_tiles(rows, list(yo), list(xo))
      self._enc_tiles_fns = (enc_batch, stitch)
    enc_batch, stitch = self._enc_tiles_fns
    ys, yl, yo = jvae.split_tiles(x.shape[-2], 256, 64)
    xs, xl, xo = jvae.split_tiles(x.shape[-1], 256, 64)
    tiles = [x[..., i:i + li, j:j + lj] for i, li in zip(ys, yl) for j, lj in zip(xs, xl)]
    # Fixed-size groups (as `tiled_encode`'s DT_ENC_GROUP: 5 tiles a chip,
    # which fits beside the resident DiT), so one encoder program serves
    # every reference size.
    g = int(os.environ.get("DT_ENC_GROUP", "5") or 5) * mesh.devices.size
    nb = -(-len(tiles) // g) * g
    with jax.set_mesh(mesh):
      tiles = tiles + [tiles[-1]] * (nb - len(tiles))
      flat = jnp.concatenate([enc_batch(w, jnp.stack(tiles[k:k + g]))
                              for k in range(0, nb, g)], axis=0)[:len(ys) * len(xs)]
      # Blend and stitch on the host: a few MB of latents, no per-layout
      # program to compile (3-6 s per new reference size on the device).
      moments = _np_stitch(np.asarray(jax.device_get(flat), np.float32),
                           len(ys), len(xs), yo, xo, jvae.SPATIAL_RATIO)
    del w
    return r2v._finish_condition(moments, self.vae_cfg["latents_mean"],
                                 self.vae_cfg["latents_std"])

  def _reference(self, ref_path):
    """The resized reference, cached by (path, mtime, size, aspect buckets) with the
    image-only work derived from it (image processor output, VAE condition): a repeated
    reference skips ~0.3-0.4 s of host resize / processing and the 0.5 s encode.
    DT_SERVER_REF_CACHE=0 disables; the last 4 references are kept."""
    from . import jax_ref2va as r2v
    buckets = self.a.ref_aspect_buckets
    if os.environ.get("DT_SERVER_REF_CACHE", "1") == "0":
      return r2v.load_reference(ref_path, aspect_buckets=r2v.parse_aspect_buckets(buckets))
    st = os.stat(ref_path)
    key = (os.path.abspath(ref_path), st.st_mtime_ns, st.st_size, buckets)
    cache = self.__dict__.setdefault("_ref_cache", {})
    if key not in cache:
      image = r2v.load_reference(ref_path, aspect_buckets=r2v.parse_aspect_buckets(buckets))
      while len(cache) >= 4:
        cache.pop(next(iter(cache)))
      cache[key] = {"image": image}
    else:
      cache[key] = cache.pop(key)  # most recently used last
    return cache[key]["image"]

  def _ref_entry(self, image):
    """The cache entry holding this (cached) reference image, or None."""
    for ent in self.__dict__.get("_ref_cache", {}).values():
      if ent["image"] is image:
        return ent
    return None

  def _encode_reference(self, image):
    if self.a.ref_pad_buckets and self.a.enc_tile_bucket:
      return self._encode_reference_tiles(image)
    jax = self.jax
    from . import jax_ref2va as r2v
    dev = self.NS(self.mesh, self.P())
    es = jax.device_put(self._es_host, dev)
    qs = jax.device_put(self._qs_host, dev)
    # The whole tiled encode as one program, tiles in groups (as in
    # `jax_pipeline`): 2.8 -> 0.5 s for a 3648x2048 reference.
    from . import jax_pipeline as jp
    os.environ.setdefault("DT_ENC_GROUP", "5")
    jp._ENC_ONE[0] = self._encode_one
    cond = r2v.encode_condition(jp._ENC_W_FN, image,
                                self.vae_cfg["latents_mean"],
                                self.vae_cfg["latents_std"], mesh=self.mesh,
                                weights=(es, qs))
    del es, qs
    return cond

  def generate(self, req):
    """One request. Returns (uint8 frames (F,H,W,3), timing dict)."""
    import torch
    from diffusers.utils.torch_utils import randn_tensor
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3PrepareLayoutStep, patchify_video_latents)
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        MINIMAX_H3_AUDIO_CHANNELS, align_num_frames, audio_latent_num_frames,
        video_latent_num_frames)
    from . import jax_ref2va as r2v
    jax, jnp, a, dit = self.jax, self.jnp, self.a, self.dit
    T = {}
    t_all = time.perf_counter()
    ref_path = req.get("reference")
    kind = "ref2va" if ref_path else "t2va"
    lossy = bool(req.get("lossy"))
    seed = int(req.get("seed", 42))
    num_frames = align_num_frames(int(req.get("num_frames", a.num_frames)), 17, 5)
    # A new audio length compiles the audio decoder (~50-60 s): start that in
    # a thread now so it overlaps the text, DiT and video decode.
    if (self.audio_dec is not None and getattr(self.audio_dec, "_cpu", None) is None):
      n_a = audio_latent_num_frames(num_frames)
      if n_a not in self._audio_compiling and n_a != getattr(self, "_audio_warm_n", None):
        import threading
        th = threading.Thread(target=self.audio_dec.precompile, args=(n_a,), daemon=True)
        th.start()
        self._audio_compiling[n_a] = th
    self._ensure_dit(kind)     # no-op unless the workflow changes
    T["dit_swap"] = time.perf_counter() - t_all

    # Text (+ vision)
    t = time.perf_counter()
    image = self._reference(ref_path) if ref_path else None
    # DT_SERVER_TEXT_PROFILE=<dir>: profile the text stage of the 2nd request
    # (the 1st includes compilation).
    _tp = os.environ.get("DT_SERVER_TEXT_PROFILE")
    _n = getattr(self, "_req_n", 0); self._req_n = _n + 1
    if _tp and _n == 1:
      jax.profiler.start_trace(_tp)
    dense_th = None
    # t2va only by default: for ref2va three compiles (vision, encode,
    # dense) already share the host CPUs and this one did not help (c606:
    # 95.4 -> 91.5 s and 78.8 -> 82.9 s; t2va 62.0 -> 54.4 s).
    _pd = os.environ.get("DT_PRE_DENSE", "t2va")
    _ps = True
    if _pd == "1" or _pd == kind or (_ps and lossy):
      try:
        dense_th = self._precompile_dense(
            kind, req["prompt"], image, num_frames,
            int(req.get("height", a.height)), int(req.get("width", a.width)),
            lossy=lossy, sparse=_ps)
      except Exception as e:   # best effort: the real call compiles anyway
        print(f"  [server] dense precompile skipped: {e!r}", flush=True)
    # ref2va: compile the reference encode (depends only on the image size)
    # in a thread while the text and vision towers compile and run; the
    # encode below then loads it from the compilation cache.
    enc_th = None
    if (image is not None
        and not (a.ref_pad_buckets and a.enc_tile_bucket)):
      hw = tuple(np.asarray(image).shape[:2])
      if hw not in self.__dict__.setdefault("_enc_precompiled", set()):
        import threading
        from . import jax_pipeline as jp
        os.environ.setdefault("DT_ENC_GROUP", "5")
        jp._ENC_ONE[0] = self._encode_one
        rep = self.NS(self.mesh, self.P())
        avals = jax.tree.map(lambda v: jax.ShapeDtypeStruct(v.shape, v.dtype, sharding=rep),
                             (self._es_host, self._qs_host))

        def _pre():
          with jax.set_mesh(self.mesh):
            r2v.precompile_condition(jp._ENC_W_FN, hw, avals, mesh=self.mesh)
        enc_th = threading.Thread(target=_pre, daemon=True)
        enc_th.start()
        self._enc_precompiled.add(hw)
    emb, text_tags, pres = self._encode_text(req["prompt"], image)
    if _tp and _n == 1:
      jax.profiler.stop_trace()
    T["text"] = time.perf_counter() - t

    # Reference condition + layout + noise
    t = time.perf_counter()
    tgen = torch.Generator().manual_seed(seed)
    # Per-request resolution (defaults to CLI args); each new resolution compiles once.
    height = int(req.get("height", a.height))
    width = int(req.get("width", a.width))
    if height % 32 or width % 32:
      raise ValueError(f"resolution must be a multiple of 32, got {width}x{height}")
    latent_h, latent_w = height // 16, width // 16
    latent_frames = video_latent_num_frames(num_frames, 17, 5)
    n_ref, cond_rows = 0, None
    if image is not None:
      if enc_th is not None:
        enc_th.join()
      ent = self._ref_entry(image)
      if ent is not None and "cond" in ent:
        cond = ent["cond"]
      else:
        cond = self._encode_reference(image)
        if ent is not None:
          ent["cond"] = cond
      if self.pika is not None:
        # Pika's anchor noise: seed + 7919, frame-major [B, F, C, H, W].
        c_ = cond.shape
        noise = torch.randn((c_[0], c_[2], c_[1], c_[3], c_[4]),
                            generator=torch.Generator().manual_seed(seed + 7919),
                            dtype=torch.float32).permute(0, 2, 1, 3, 4)
      else:
        noise = randn_tensor(tuple(cond.shape), generator=tgen, dtype=torch.float32)
      noised = r2v.NOISE_AUG * torch.from_numpy(cond) + (1 - r2v.NOISE_AUG) * noise
      cond_rows = patchify_video_latents(noised, (1, 2, 2)).numpy().astype(np.float32)
      layout = r2v.layout(pres["tags"], pres["references"], r2v.condition_shape(image),
                          num_frames, height, width)
      n_ref = int(layout[5])
    else:
      layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
          text_token_tags=torch.as_tensor(text_tags), num_latent_frames=latent_frames,
          latent_height=latent_h, latent_width=latent_w,
          num_audio_latents=audio_latent_num_frames(num_frames), patch_size=(1, 2, 2),
          audio_channels=MINIMAX_H3_AUDIO_CHANNELS, audio_tag=2, video_tag=0)
    # Built and padded on the host, then one transfer each: eager device ops here have
    # length-dependent shapes and compiled anew for every prompt length.
    position_ids = np.asarray(layout[0]).astype(np.float32)
    token_tags = np.asarray(layout[1]).astype(np.int32)
    video_idx, audio_idx, text_idx = (np.asarray(x).astype(np.int32) for x in layout[2:5])
    seq = int(position_ids.shape[0])
    # Text bucketing: padded text rows go at the end of the packed sequence and
    # attention masks to the real length, so output is unchanged while prompts
    # in the same bucket share a shape and a compilation.
    n_txt = int(len(text_tags))   # not `T`: that is the timing dict
    bucket = a.text_bucket_ref if (n_ref and a.ref_pad_buckets) else a.text_bucket
    Tb = -(-n_txt // bucket) * bucket if bucket else n_txt
    extra = Tb - n_txt
    seq_len_arg, text_len_arg = None, None
    if bucket:
      if extra:
        if os.environ.get("DT_PAD_ROW_FILL") == "randn":
          # Diagnosis only: if the pad rows are truly masked, their content
          # cannot reach the real rows and the output must be bit-identical.
          fill = (3.0 * self.jax.random.normal(self.jax.random.PRNGKey(7), (1, extra, emb.shape[2]))
                  ).astype(emb.dtype)
          emb = jnp.concatenate([emb[:, :n_txt], fill], axis=1)
          print(f"  [pad-fill] {extra} text pad rows filled with randn*3", flush=True)
        elif emb.shape[1] != Tb:  # not already padded (zeroed) to the bucket by the text stage
          emb = jnp.concatenate([emb[:, :n_txt], jnp.zeros((1, extra, emb.shape[2]), emb.dtype)], axis=1)
        position_ids = np.concatenate([position_ids, np.repeat(position_ids[-1:], extra, axis=0)])
        token_tags = np.concatenate([token_tags, np.ones((extra,), np.int32)])
        text_idx = np.concatenate([text_idx, np.arange(seq, seq + extra, dtype=np.int32)])
      seq_len_arg, text_len_arg = jnp.int32(seq), jnp.int32(n_txt)
    position_ids, token_tags, video_idx, audio_idx, text_idx = (
        jnp.asarray(x) for x in (position_ids, token_tags, video_idx, audio_idx, text_idx))
    seq_real, seq = seq, seq + extra
    n_ref_real = n_ref
    position_ids, token_tags, video_idx, seq, n_ref = self._pad_ref_rows(
        position_ids, token_tags, video_idx, seq, n_ref)
    if n_ref != n_ref_real:
      cond_rows = np.concatenate(
          [cond_rows, np.zeros((n_ref - n_ref_real, cond_rows.shape[1]), cond_rows.dtype)])
    T_info = (n_txt, Tb)
    v = randn_tensor((1, dit.CONFIG_FULL["in_channels"], latent_frames, latent_h, latent_w),
                     generator=tgen, dtype=torch.float32)
    au = randn_tensor((int(audio_idx.shape[0]), dit.CONFIG_FULL["audio_in_channels"]),
                      generator=tgen, dtype=torch.float32)
    video = jnp.asarray(patchify_video_latents(v, (1, 2, 2)).numpy())[None]
    audio = jnp.asarray(au.numpy())[None]
    pika_eps = None
    if self.pika is not None:
      # Pika's draws, as in `jax_pipeline --pika-adapter`: video then audio
      # from seed in its external layouts, re-noising eps from seed + 1.
      C_ = dit.CONFIG_FULL["in_channels"]
      vs_ = (1, latent_frames, C_, latent_h, latent_w)
      T_ = int(audio_idx.shape[0]) // 2
      ach = dit.CONFIG_FULL["audio_in_channels"]
      vrows = lambda x: jnp.asarray(patchify_video_latents(
          x.permute(0, 2, 1, 3, 4), (1, 2, 2)).reshape(1, -1, 4 * C_).numpy())
      arows = lambda x: jnp.asarray(x.view(1, T_, 2, ach).permute(0, 2, 1, 3)
                                    .reshape(1, 2 * T_, ach).numpy())
      g = torch.Generator().manual_seed(seed)
      video = vrows(torch.randn(vs_, generator=g, dtype=torch.float32))
      audio = arows(torch.randn((1, T_, 2 * ach), generator=g, dtype=torch.float32))
      g = torch.Generator().manual_seed(seed + 1)
      pika_eps = []
      for _ in range(len(self.pika["sampling"]["knots"]) - 2):
        ev = vrows(torch.randn(vs_, generator=g, dtype=torch.float32))
        ea = arows(torch.randn((1, T_, 2 * ach), generator=g, dtype=torch.float32))
        pika_eps.append((ev, ea))
    if n_ref:
      video = jnp.concatenate([jnp.asarray(cond_rows)[None], video], axis=1)
    row_step = jnp.zeros((seq,), jnp.int32).at[audio_idx].set(1)
    T_layout = (seq_len_arg, text_len_arg)
    if n_ref:
      row_step = row_step.at[video_idx[:n_ref]].set(2)
    T["prep"] = time.perf_counter() - t

    # Compiled calls: one dense; for lossy requests, one sparse per layout
    steps = int(req.get("steps", a.steps))
    dense_steps = int(req.get("sparse_dense_steps", a.sparse_dense_steps))
    sigmas = sigma_schedule(steps, a.shift)
    a_sigmas = sigma_schedule(steps, a.audio_shift)
    if self.pika is not None:
      sigmas, a_sigmas = _step_sigmas(a, self.pika)
    timesteps = 1.0 - sigmas[:-1]
    a_timesteps = 1.0 - a_sigmas[:-1]
    call = self._call(self.sdpa, (kind, "dense"))
    if dense_th is not None:
      dense_th.join()
    call_sparse, sparse_args = None, ()
    if lossy and a.sparse_window:
      # Only generated video rows (ref2va reference frames / audio come first and
      # act as global rows), as in jax_pipeline.
      vi = np.asarray(video_idx)[n_ref:]
      times = np.asarray(position_ids)[vi, 0]
      vs, rpf = int(vi.min()), int((times == times[0]).sum())
      qlen = (-(-seq // dit.PAD_SEQUENCE_TO) * dit.PAD_SEQUENCE_TO
              if dit.PAD_SEQUENCE_TO else seq)
      if bucket:
        # The block table depends on the video start (= text length), so pass it
        # as a runtime array: q over the padded length, kv up to the real length,
        # fixed width, so one program serves the bucket (bit-identical to a
        # static table).
        tab, cnt, W = self._sparse_table(qlen, seq_real, vs, rpf, a.sparse_window, seq)
        call_sparse = self._call_sparse_dyn(qlen, W)
        sparse_args = (jnp.asarray(tab), jnp.asarray(cnt))
      else:
        lay = (seq, qlen, vs, rpf, a.sparse_window)
        if (kind, lay) not in self.calls:
          sp, kept, full = self._sparse_sdpa(*lay)
          if sp is not None:
            self._call(sp, (kind, lay))
          else:
            self.calls[(kind, lay)] = None
        call_sparse = self.calls[(kind, lay)]

    # Step-skip cache (same criterion as jax_pipeline)
    W = self.te_w
    half = dit.CONFIG_FULL["freq_dim"] // 2
    freqs = np.exp(-np.log(10000.0) * np.arange(half) / half)

    def indicator(lv):
      u = np.unique(np.asarray(lv, np.float64))
      e = u[:, None] * freqs[None, :]
      e = np.concatenate([np.cos(e), np.sin(e)], -1)
      h = e @ W[0].T + W[1]
      h = h / (1 + np.exp(-h))
      return (h @ W[2].T + W[3]).mean(0)

    cache = ({"last_mod": None, "last_out": None, "drift": 0.0, "skipped": 0}
             if lossy and self.pika is None else None)

    def pika_step(x, v_, i, j):
      """Re-noising step: x0 = x + sigma v, then fresh noise at the next level."""
      sg, sn = (sigmas, a_sigmas)[j][i], (sigmas, a_sigmas)[j][i + 1]
      x0 = x.astype(jnp.float32) + float(sg) * v_.astype(jnp.float32)
      if i >= len(pika_eps):
        return x0
      return (1.0 - float(sn)) * x0 + float(sn) * pika_eps[i][j]
    args_layout = (row_step, token_tags, position_ids, video_idx, audio_idx,
                   text_idx) + T_layout

    def levels(i):
      lv = [timesteps[i], a_timesteps[i]]
      if n_ref:
        lv.append(max(float(timesteps[i]), r2v.NOISE_AUG))
      return jnp.asarray(lv, jnp.float32)

    # Step 0's latents come from the host (uncommitted, one device) and later
    # steps' from the scheduler (replicated over the mesh): two different
    # input shardings, so the same DiT call compiled twice (~30 s each).
    # Commit them to the later sharding up front: one program.
    rep = self.NS(self.mesh, self.P())
    video, audio = jax.device_put(video, rep), jax.device_put(audio, rep)
    # The sparse call (lossy requests, from step `dense_steps`) compiles in a
    # thread while the dense steps compile and run.
    sparse_future = None
    if (call_sparse is not None and dense_steps < len(timesteps)):
      import concurrent.futures as cf

      def _compile_sparse(v0, a0, t0_):
        with jax.set_mesh(self.mesh):
          return call_sparse.lower(self.state, v0, a0, emb, t0_, *args_layout,
                                   *sparse_args).compile()
      # One compiled program per call and shapes, kept for later requests
      # (a fresh `lower().compile()` each time would re-trace).
      skey = (id(call_sparse), video.shape, audio.shape, emb.shape,
              tuple(getattr(x, "shape", ()) for x in args_layout + tuple(sparse_args)))
      store = self.__dict__.setdefault("_sparse_compiled", {})
      if skey not in store:
        store[skey] = cf.ThreadPoolExecutor(1).submit(
            _compile_sparse, video, audio, levels(dense_steps))
      sparse_future = store[skey]

    t = time.perf_counter()
    with jax.set_mesh(self.mesh):
      for i in range(len(timesteps)):
        tt = levels(i)
        skip = False
        if cache is not None:
          cur = indicator(np.asarray(tt))
          if cache["last_mod"] is not None and cache["last_out"] is not None:
            cache["drift"] += float(np.abs(cur - cache["last_mod"]).mean()
                                    / (np.abs(cache["last_mod"]).mean() + 1e-9))
            if cache["drift"] < (a.cache_threshold if a.cache_threshold is not None
                                 else 0.20 if kind == "t2va" else 0.15):
              skip = True
            else:
              cache["drift"] = 0.0
          if not skip:
            cache["last_mod"] = cur
        if skip:
          dv, da = cache["last_out"]
          cache["skipped"] += 1
        else:
          if call_sparse is not None and i >= dense_steps:
            fn = sparse_future.result() if sparse_future is not None else call_sparse
            try:
              dv, da = fn(self.state, video, audio, emb, tt, *args_layout, *sparse_args)
            except (TypeError, ValueError) as e:   # a precompiled program whose
              print(f"  [server] precompiled sparse call rejected ({e!s:.120}); "
                    "using the jit", flush=True)     # inputs differ: compile normally
              sparse_future = None
              dv, da = call_sparse(self.state, video, audio, emb, tt, *args_layout,
                                   *sparse_args)
          else:
            dv, da = call(self.state, video, audio, emb, tt, *args_layout)
          if cache is not None:
            cache["last_out"] = (dv, da)
        if pika_eps is not None:
          gen = pika_step(video[:, n_ref:], dv[:, n_ref:], i, 0)
          video = jnp.concatenate([video[:, :n_ref], gen], axis=1) if n_ref else gen
          audio = pika_step(audio, da, i, 1)
        elif n_ref:
          gen = scheduler_step(video[:, n_ref:], dv[:, n_ref:], float(timesteps[i]),
                               float(sigmas[i]), float(sigmas[i + 1]))
          video = jnp.concatenate([video[:, :n_ref], gen], axis=1)
        else:
          video = scheduler_step(video, dv, float(timesteps[i]), float(sigmas[i]),
                                 float(sigmas[i + 1]))
        if pika_eps is None:
          audio = scheduler_step(audio, da, float(a_timesteps[i]), float(a_sigmas[i]),
                                 float(a_sigmas[i + 1]))
        if os.environ.get("DT_SERVER_STEP_TIMES") == "1":
          jax.block_until_ready(video)
          print(f"    step {i}: {time.perf_counter() - t:.1f}s", flush=True)
      jax.block_until_ready(video)
      T["denoise"] = time.perf_counter() - t
      T["skipped"] = cache["skipped"] if cache else 0

      # Decode
      t = time.perf_counter()
      # Audio first, so it queues with the video decode (saves about 0.3 s).
      _th = self._audio_compiling.get(audio_latent_num_frames(num_frames))
      if _th is not None:
        _th.join()
      pending_audio = (None if self.audio_dec is None else
                       self.audio_dec.start(np.asarray(jax.device_get(audio))[0]))
      vid = video[:, n_ref:]
      lat = vid.reshape(1, latent_frames, latent_h // 2, latent_w // 2,
                        dit.CONFIG_FULL["in_channels"], 2, 2)
      lat = jnp.transpose(lat, (0, 4, 1, 2, 5, 3, 6)).reshape(
          1, dit.CONFIG_FULL["in_channels"], latent_frames, latent_h, latent_w)
      lat = lat.astype(jnp.float32) * self.lat_std + self.lat_mean
      # A larger canvas can leave too little HBM beside the resident DiT for
      # the decode program at the default chunk batch (544x960 at 480p
      # settings: 361 MB needed, 279 MB free). Retry with fewer chunks per
      # call instead of failing the request.
      cap = None
      while True:
        try:
          frames = self._decode_latents(lat, cap=cap)
          break
        except Exception as e:  # noqa: BLE001
          if "RESOURCE_EXHAUSTED" not in str(e) or cap == 1:
            raise
          cap = max(1, (cap or self._last_decode_k) // 2)
          print(f"  [server] decode out of HBM; retrying with {cap} chunk(s) per call",
                flush=True)
    T["decode"] = time.perf_counter() - t
    T["wave"] = None
    if self.audio_dec is not None:
      t = time.perf_counter()
      T["wave"] = self.audio_dec.finish(pending_audio)
      T["audio"] = time.perf_counter() - t
    T["total"] = time.perf_counter() - t_all
    T["text_tokens"] = T_info
    return frames, T

  def _precompile_dense(self, kind, prompt, image, num_frames, height, width,
                        lossy=False, sparse=False):
    """Compile the dense DiT call for this request's shapes in a thread,
    from host-side shapes only (tokens, reference size), so it overlaps the
    text and vision towers; the real call then hits the compilation cache.
    Mirrors the array construction in `generate` so the cache key matches."""
    import threading
    import torch
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3PrepareLayoutStep)
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        MINIMAX_H3_AUDIO_CHANNELS, audio_latent_num_frames, video_latent_num_frames)
    from . import jax_ref2va as r2v
    jax, jnp, dit, a = self.jax, self.jnp, self.dit, self.a
    latent_h, latent_w = height // 16, width // 16
    latent_frames = video_latent_num_frames(num_frames, 17, 5)
    if image is not None:
      pres = r2v.presentation(self.snapshot, prompt, image)
      n_txt = int(pres["ids"].shape[0])
      layout = r2v.layout(pres["tags"], pres["references"], r2v.condition_shape(image),
                          num_frames, height, width)
      n_ref = int(layout[5])
    else:
      n_txt = int(np.asarray(self.tokenizer(prompt, return_tensors="np")["input_ids"]).shape[1])
      layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
          text_token_tags=torch.as_tensor(np.ones(n_txt, np.int64)),
          num_latent_frames=latent_frames, latent_height=latent_h, latent_width=latent_w,
          num_audio_latents=audio_latent_num_frames(num_frames), patch_size=(1, 2, 2),
          audio_channels=MINIMAX_H3_AUDIO_CHANNELS, audio_tag=2, video_tag=0)
      n_ref = 0
    position_ids = jnp.asarray(np.asarray(layout[0])).astype(jnp.float32)
    token_tags = jnp.asarray(np.asarray(layout[1])).astype(jnp.int32)
    video_idx, audio_idx, text_idx = (jnp.asarray(np.asarray(x)).astype(jnp.int32)
                                      for x in layout[2:5])
    seq = int(position_ids.shape[0])
    bucket = a.text_bucket_ref if (n_ref and a.ref_pad_buckets) else a.text_bucket
    Tb = -(-n_txt // bucket) * bucket if bucket else n_txt
    extra = Tb - n_txt
    seq_len_arg = text_len_arg = None
    if bucket:
      if extra:
        position_ids = jnp.concatenate(
            [position_ids, jnp.repeat(position_ids[-1:], extra, axis=0)])
        token_tags = jnp.concatenate([token_tags, jnp.ones((extra,), jnp.int32)])
        text_idx = jnp.concatenate(
            [text_idx, jnp.arange(seq, seq + extra, dtype=jnp.int32)])
      seq_len_arg, text_len_arg = jnp.int32(seq), jnp.int32(n_txt)
    seq = seq + extra
    seq_real0 = seq - extra
    position_ids, token_tags, video_idx, seq, n_ref = self._pad_ref_rows(
        position_ids, token_tags, video_idx, seq, n_ref)
    key = (kind, seq, Tb, n_ref, int(video_idx.shape[0]), int(audio_idx.shape[0]))
    done = self.__dict__.setdefault("_dense_pre", {})
    if key in done:
      return None
    row_step = jnp.zeros((seq,), jnp.int32).at[audio_idx].set(1)
    if n_ref:
      row_step = row_step.at[video_idx[:n_ref]].set(2)
    rep = self.NS(self.mesh, self.P())
    C4 = 4 * dit.CONFIG_FULL["in_channels"]
    video = jax.device_put(np.zeros((1, int(video_idx.shape[0]), C4), np.float32), rep)
    audio = jax.device_put(np.zeros((1, int(audio_idx.shape[0]),
                                     dit.CONFIG_FULL["audio_in_channels"]), np.float32), rep)
    emb = jax.device_put(np.zeros((1, Tb, self.cfg_text["hidden_size"]), np.float32),
                         rep).astype(self.dtype)
    args_layout = (row_step, token_tags, position_ids, video_idx, audio_idx, text_idx,
                   seq_len_arg, text_len_arg)
    call = self._call(self.sdpa, (kind, "dense"))

    # The sparse call too (lossy requests), into the same per-shape store
    # `generate` looks in, so its compile also overlaps the text stage.
    if sparse and lossy and a.sparse_window and bucket:
      import concurrent.futures as cf
      vi = np.asarray(video_idx)[n_ref:]
      times = np.asarray(position_ids)[vi, 0]
      vs, rpf = int(vi.min()), int((times == times[0]).sum())
      qlen = (-(-seq // dit.PAD_SEQUENCE_TO) * dit.PAD_SEQUENCE_TO
              if dit.PAD_SEQUENCE_TO else seq)
      tab, cnt, W = self._sparse_table(qlen, seq_real0, vs, rpf, a.sparse_window, seq)
      call_sparse = self._call_sparse_dyn(qlen, W)
      sparse_args = (jnp.asarray(tab), jnp.asarray(cnt))
      skey = (id(call_sparse), video.shape, audio.shape, emb.shape,
              tuple(getattr(x, "shape", ()) for x in args_layout + tuple(sparse_args)))
      store = self.__dict__.setdefault("_sparse_compiled", {})
      if skey not in store:
        def _compile_sparse():
          with jax.set_mesh(self.mesh):
            tt = jnp.asarray([0.5] * (3 if n_ref else 2), jnp.float32)
            return call_sparse.lower(self.state, video, audio, emb, tt, *args_layout,
                                     *sparse_args).compile()
        store[skey] = cf.ThreadPoolExecutor(1).submit(_compile_sparse)

    def run():
      with jax.set_mesh(self.mesh):
        tt = jnp.asarray([0.5] * (3 if n_ref else 2), jnp.float32)
        call.lower(self.state, video, audio, emb, tt, *args_layout).compile()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    done[key] = th
    return th

  def _decode_latents(self, latents, cap=None):
    """`jax_pipeline`'s temporal chunking + tiled decode + crossfade, K chunks at a time."""
    jax, jnp, jvae, a = self.jax, self.jnp, self.jvae, self.a
    clip_length, token_drop, ratio = 17, 3, 4
    tokens_chunk = -(-clip_length // ratio)
    pre_pad = (-clip_length) % ratio
    tok_overlap = (-token_drop) % tokens_chunk
    frame_overlap = max(tok_overlap * ratio - pre_pad, 0)
    chunk_frames = tokens_chunk * ratio
    dec_state, decode = self.dec_state, self._decode

    def decode_tiled(z):
      return jvae.tiled_decode(
          lambda t_: decode(dec_state, t_), z, tile_px=256,
          overlap_px=a.vae_tile_overlap_px,
          batch=28 if self.mesh.devices.size > 1 else 4,
          mesh=self.mesh if self._use_local_vae else None,
          decode_sharded=(
              (lambda stacked: self._decode_sharded_tiles(dec_state, self._pq_state, stacked))
              if self._use_local_vae else None
          ))

    frames_lat = latents.shape[2]
    num_tokens = frames_lat + token_drop
    pad_tokens = (-num_tokens) % tokens_chunk
    num_chunks = (num_tokens + pad_tokens) // tokens_chunk - int(token_drop > 0)
    z = latents.astype(self.dtype)
    if pad_tokens:
      z = jnp.concatenate([z, jnp.repeat(z[:, :, -1:], pad_tokens, axis=2)], axis=2)
    _base_cap = 8 if latents.shape[3] * latents.shape[4] <= 30 * 52 else 4
    K = decode_chunk_batch(frames_lat, a.decode_chunk_batch if cap is None else 0,
                           cap if cap is not None else
                           1 if self.mesh.devices.size == 1 else
                           a.decode_chunk_cap or
                           max(1, (_base_cap * self.mesh.devices.size) // 8))
    self._last_decode_k = K
    decoded, pieces, carry = {}, [], None
    for i in range(num_chunks):
      if i not in decoded:
        group = list(range(i, min(i + K, num_chunks)))
        zs = [z[:, :, g * tokens_chunk:g * tokens_chunk + tokens_chunk + tok_overlap]
              for g in group]
        zs += [zs[-1]] * (K - len(zs))
        out_g = decode_tiled(jnp.concatenate(zs, axis=0))
        for k, g in enumerate(group):
          decoded[g] = out_g[k:k + 1]
      out = decoded.pop(i)
      for j in range(int(token_drop > 0) + 1):
        f = j * chunk_frames
        piece = out[:, :, f:f + chunk_frames][:, :, pre_pad:]
        if j == 0:
          pieces.append(piece if carry is None else _server_helpers(self.mesh)[0](carry, piece, frame_overlap))
        else:
          carry = piece
    if carry is not None:
      pieces.append(carry)
    frames = jnp.concatenate(pieces, axis=2)
    if pad_tokens:
      intra_tail = clip_length % ratio
      before = z.shape[2] - pad_tokens
      pad_frames = sum(intra_tail if intra_tail and (before + k) % tokens_chunk == 0
                       else ratio for k in range(pad_tokens))
      frames = frames[:, :, :-pad_frames]
    shape = (frames.shape[2], frames.shape[3], frames.shape[4], frames.shape[1])
    return np.asarray(_server_helpers(self.mesh)[1](frames)).reshape(shape)


@functools.lru_cache(maxsize=1)
def _server_helpers(mesh):
  """`(blend, frames_to_uint8)`, jitted on first use: jax is imported lazily
  in this module, so nothing here may touch it at import time."""
  import jax
  import jax.numpy as jnp

  @functools.partial(jax.jit, static_argnums=(2,))
  def blend(x, y, extent):
    extent = min(x.shape[2], y.shape[2], extent)
    if extent <= 0:
      return y
    w = jnp.arange(extent, dtype=y.dtype).reshape(1, 1, extent, 1, 1) / extent
    head = x[:, :, -extent:] * (1.0 - w) + y[:, :, :extent] * w
    return head if extent == y.shape[2] else jnp.concatenate([head, y[:, :, extent:]], axis=2)

  @functools.partial(jax.jit, out_shardings=jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec()))
  def frames_to_uint8(frames):
    from .jax_pipeline import uint8_frames
    return uint8_frames(frames)

  return blend, frames_to_uint8


def _np_stitch(flat, ny, nx, yo, xo, ratio):
  """NumPy `jax_vae.stitch_encoded_tiles` over `flat` (tiles row-major)."""
  def blend(a, b, extent, axis):
    extent = min(a.shape[axis], b.shape[axis], extent)
    if extent <= 0:
      return b
    shape = [1] * a.ndim
    shape[axis] = extent
    pos = (np.arange(extent, dtype=np.float32) / np.float32(extent)).reshape(shape)
    sa = [slice(None)] * a.ndim
    sa[axis] = slice(-extent, None)
    sb = [slice(None)] * b.ndim
    sb[axis] = slice(0, extent)
    head = a[tuple(sa)] * (np.float32(1.0) - pos) + b[tuple(sb)] * pos
    if extent == b.shape[axis]:
      return head
    rest = [slice(None)] * b.ndim
    rest[axis] = slice(extent, None)
    return np.concatenate([head, b[tuple(rest)]], axis=axis)
  rows = [[flat[i * nx + j] for j in range(nx)] for i in range(ny)]
  lyo = [o // ratio for o in yo]
  lxo = [o // ratio for o in xo]
  out_rows = []
  for i, row in enumerate(rows):
    out = []
    for j, tile in enumerate(row):
      if i > 0:
        tile = blend(rows[i - 1][j], tile, lyo[i - 1], -2)
      if j > 0:
        tile = blend(row[j - 1], tile, lxo[j - 1], -1)
      if i < len(rows) - 1:
        tile = tile[..., :-lyo[i], :]
      if j < len(row) - 1:
        tile = tile[..., :, :-lxo[j]]
      out.append(tile)
    out_rows.append(np.concatenate(out, axis=-1))
  return np.concatenate(out_rows, axis=-2)


def main():
  args = parse_args()
  server = Server(args)
  os.makedirs(args.out, exist_ok=True)
  if args.warmup:
    t0 = time.perf_counter()
    with open(args.warmup) as f:
      warm = [json.loads(l) for l in f if l.strip()]
    for req in warm:
      # 3 steps, sparse from step 1: step 0's inputs come from host and later
      # steps' from the scheduler, with different shardings, so these are
      # separate programs that all need compiling here. With only 2 steps the
      # deduplicated sigma grid yields a single call and the real request still
      # compiles (~40 s each).
      req = dict(req, steps=3, sparse_dense_steps=1)
      _, T = server.generate(req)
      print(f"[warmup] {req.get('tag', '')}: {T['total']:.1f}s", flush=True)
    print(f"[warmup] {len(warm)} shapes, {time.perf_counter() - t0:.0f}s", flush=True)
  with open(args.requests) as f:
    reqs = [json.loads(l) for l in f if l.strip()]
  if args.warmup_ref_buckets and (args.ref_aspect_buckets or args.ref_pad_buckets):
    from PIL import Image
    from . import jax_ref2va as r2v
    base = next((r for r in reqs if r.get("reference")), reqs[0] if reqs else {})
    wdir = os.path.join(args.out, "_bucket_refs")
    os.makedirs(wdir, exist_ok=True)
    t0 = time.perf_counter()
    # With --ref-pad-buckets alone: synthetic references at the common ratios
    # compile the padded buckets they fall in.
    for b in r2v.parse_aspect_buckets(args.ref_aspect_buckets or "default"):
      h = 1024
      w = max(1, round(h * b))
      pth = os.path.join(wdir, f"ref_{w}x{h}.png")
      Image.new("RGB", (w, h), (128, 128, 128)).save(pth)
      req = dict(base, reference=pth, steps=3, sparse_dense_steps=1, tag=f"_warm_{w}x{h}")
      try:
        _, T = server.generate(req)
        print(f"[warmup] ref bucket {w}:{h}: {T['total']:.1f}s", flush=True)
      except Exception as e:  # noqa: BLE001
        print(f"[warmup] ref bucket {w}:{h}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
    print(f"[warmup] ref buckets done, {time.perf_counter() - t0:.0f}s", flush=True)
  for n, req in enumerate(reqs):
    tag = req.get("tag", f"req{n}")
    try:
      frames, T = server.generate(req)
    except Exception as e:  # noqa: BLE001
      # Report and go on with the next request (the models stay loaded).
      print(f"[req {n}] {tag}: FAILED {type(e).__name__}: {str(e).splitlines()[0][:300]}",
            flush=True)
      continue
    np.save(os.path.join(args.out, f"{tag}_frames.npy"), frames)
    if T["wave"] is not None:
      np.save(os.path.join(args.out, f"{tag}_audio.npy"), T["wave"])
    print(f"[req {n}] {tag}: total {T['total']:.1f}s = dit_swap {T['dit_swap']:.1f} + "
          f"text {T['text']:.1f} + prep {T['prep']:.1f} + denoise {T['denoise']:.1f} "
          f"(skipped {T['skipped']}) + decode {T['decode']:.1f}"
          + (f" + audio {T['audio']:.2f}" if T["wave"] is not None else "") +
          f"  {tuple(frames.shape)}  "
          f"text_tokens {T['text_tokens'][0]}->{T['text_tokens'][1]}",
          flush=True)


if __name__ == "__main__":
  main()
