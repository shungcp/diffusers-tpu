"""OmniVAE T2AV pipeline (``OpenMOSS-Team/OmniVAE``) on TPU (JAX & ``torchax``).

Optimizations for TPU ``v7x-8`` (and ``v6e``):
  - Algebraic ``dual`` CFG reduction: when ``modality_guidance == guidance``
    (default), the middle slot ``p[1]`` cancels identically in
    ``p[0] + g*(p[1]-p[0]) + g*(p[2]-p[1]) = p[0] + g*(p[2]-p[0])``, reducing
    ``dual`` CFG from 3 branches to 2 with zero quality loss.
  - 2D ``("cfg", "tensor")`` CFG-parallel mesh (``2x4`` on ``v7x-8``, giving
    ``m + Lc = 2048`` exact ``8x256`` MXU alignment and ``B_local = 1``) with a
    single fused 18-layer ``shard_map`` (replacing ~56 per-attention
    ``shard_map`` boundaries).
  - ``fixed_m`` Pallas SplashAttention (with valid-only key centering and
    zeroed padded queries/keys), opt-in ``--fp8`` (on-TPU W8A8 E4M3 DiT
    linears) and ``--qk-fp8``.
  - Controllable ``--lossy`` mode: audio+video TeaCache
    (``--step-cache-thresh``) + zero-HBM ``1xN`` late-step ``cond-only`` CFG
    skip (``--cfg-skip-after``, pure conditional tail preserving audio RMS).
  - On-TPU ``uint8`` Wan2.2 VAE decode (4x smaller PCIe D2H, zero host
    clip/round/transpose) + ``--dit-backend {jax,torchax}`` + Stage 0/3
    ``--encode-only`` / ``--decode-latents`` for native ``torch_tpu``.
"""

import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from diffusers_tpu.models.dac import jax_dac
from diffusers_tpu.models.omnivae import jax_dit as jd
from diffusers_tpu.models.omnivae import text as text_mod
from diffusers_tpu.models.wan_vae import jax_wan22_vae

REPO = "OpenMOSS-Team/OmniVAE"
EXPERIMENT = "t2av_recon_distill_avclip"
SAMPLE_RATE = 48000
HOP = 960


def release_root(root=None):
  if root:
    return root
  if os.environ.get("OMNIVAE_RELEASE_ROOT"):
    return os.environ["OMNIVAE_RELEASE_ROOT"]
  from diffusers_tpu.hub import local_snapshot

  return local_snapshot(REPO)


def paths(root, experiment=EXPERIMENT):
  m = os.path.join(root, "models")
  return {
      "dit": os.path.join(m, "dit", "t2av", experiment),
      "video_vae": os.path.join(m, "vae", "audio_video", "recon_distill_avclip", "state_dict.pt"),
      "audio_vae": os.path.join(m, "vae", "audio_only", "recon_distill_avclip_ft_decoder", "state_dict.pt"),
      "text": os.path.join(m, "text_encoder", "Qwen3.5-0.8B-Base"),
  }


def sigmas(dit_dir, steps):
  """The release scheduler's sigmas (``FlowMatchEulerDiscreteScheduler``, shift 3), last 0."""
  from diffusers import FlowMatchEulerDiscreteScheduler

  s = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(dit_dir, "scheduler"))
  s.set_timesteps(steps)
  return s.sigmas.numpy().astype(np.float32)


def latent_shape(frames, height, width, fps, audio_seconds=None):
  t = 1 + (frames - 1) // 4
  seconds = frames / fps if audio_seconds is None else audio_seconds
  ta = max(1, int(round(seconds * SAMPLE_RATE / HOP)))
  return (t, height // 16, width // 16), ta


def make_local_video_attn(*, use_fixed_m=True, qk_fp8=False, block_q=0, block_kv=0):
  """Single-core Pallas SplashAttention for use *inside* ``joint_forward_sp``.

  Expects ``q`` ``[B, Sq, H, D]``, ``k/v`` ``[B, Sk, H, D]``, optional
  ``kv_len`` ``[B]`` (valid prefix length), and optional ``q_mask`` ``[B, Sq]``
  (valid query rows). Falls back to ``dense_attention`` on CPU or short seqs.
  """
  if jax.default_backend() == "cpu":
    def _cpu(q, k, v, kv_len=None, q_mask=None):
      del q_mask
      if kv_len is None:
        return jd.dense_attention(q, k, v, None)
      km = jnp.arange(k.shape[1])[None] < kv_len[:, None]
      return jd.dense_attention(q, k, v, km)
    return _cpu

  from diffusers_tpu.kernels import block_sizes, splash

  def _tpu_video_attn(q, k, v, kv_len=None, q_mask=None):
    b, sq, h, d = q.shape
    sk = k.shape[1]
    if max(sq, sk) < 1024:
      km = None if kv_len is None else (jnp.arange(sk)[None] < kv_len[:, None])
      return jd.dense_attention(q, k, v, km)

    pq, pk = -sq % 128, -sk % 128
    q = q.transpose(0, 2, 1, 3)  # [B, H, Sq, D]
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)

    if q_mask is not None:
      q = jnp.where(q_mask[:, None, :, None], q, 0)
    if pq:
      q = jnp.pad(q, ((0, 0), (0, 0), (0, pq), (0, 0)))

    masked = kv_len is not None or pk > 0
    if kv_len is None:
      n = jnp.full((b,), sk, jnp.int32)
      keep_k = jnp.ones((b, sk), bool)
    else:
      n = kv_len.astype(jnp.int32)
      keep_k = jnp.arange(sk)[None] < n[:, None]
      k = jnp.where(keep_k[:, None, :, None], k, 0)
      v = jnp.where(keep_k[:, None, :, None], v, 0)

    if use_fixed_m:
      # Center keys strictly over valid prefix rows so padded tokens never
      # skew mean(k) or trip FIXED_M_SAFE_BOUND.
      denom = jnp.maximum(n.astype(jnp.float32), jnp.float32(1.0))[:, None, None, None]
      mean_k = (jnp.sum(k.astype(jnp.float32), axis=-2, keepdims=True) / denom).astype(k.dtype)
      k = jnp.where(keep_k[:, None, :, None], k - mean_k, 0)

    if pk:
      k = jnp.pad(k, ((0, 0), (0, 0), (0, pk), (0, 0)))
      v = jnp.pad(v, ((0, 0), (0, 0), (0, pk), (0, 0)))

    sq_p, sk_p = sq + pq, sk + pk
    if block_q > 0 and block_kv > 0:
      bq = min(block_q, sq_p)
      bkv = min(block_kv, sk_p)
      blocks = {"block_q": bq, "block_kv": bkv, "block_kv_compute": bkv}
    else:
      mode = "residual_fixed_m" if use_fixed_m else "residual"
      blocks = block_sizes.resolve_block_sizes(sq_p, sk_p, d, {}, mode, block_sizes.detect_spec())

    if not masked:
      out = splash.attention(q, k, v, scale=None, use_fixed_m=use_fixed_m, qk_fp8=qk_fp8, **blocks)
    elif b == 1:
      out = splash.attention(q, k, v, scale=None, use_fixed_m=use_fixed_m, qk_fp8=qk_fp8,
                             kv_len=n[0], **blocks)
    else:
      outs = [
          splash.attention(q[i:i + 1], k[i:i + 1], v[i:i + 1], scale=None,
                           use_fixed_m=use_fixed_m, qk_fp8=qk_fp8, kv_len=n[i], **blocks)
          for i in range(b)
      ]
      out = jnp.concatenate(outs, 0)
    return out[:, :, :sq].transpose(0, 2, 1, 3)

  return _tpu_video_attn


def make_mesh(chips, cfg_mode="dual", guidance=4.0, modality_guidance=None, cfg_parallel=True):
  """Create optimal 2D ``("cfg", "tensor")`` mesh for OmniVAE on ``chips`` devices."""
  from jax.experimental import mesh_utils
  from jax.sharding import Mesh

  devs = jax.devices()[:chips]
  if modality_guidance is None:
    modality_guidance = guidance
  dual_3slot = (cfg_mode == "dual" and abs(float(modality_guidance) - float(guidance)) > 1e-6)
  if cfg_parallel and chips >= 2:
    if dual_3slot:
      if chips >= 4 and chips % 4 == 0:
        shape = (4, chips // 4)
      else:
        shape = (1, chips)
    elif chips % 2 == 0:
      shape = (2, chips // 2)
    else:
      shape = (1, chips)
  else:
    shape = (1, chips)
  from diffusers_tpu.distributed import make_2d_host_mesh
  return make_2d_host_mesh(shape[0], ("cfg", "tensor"), devices=devs)


class Generator:

  def __init__(
      self,
      root=None,
      mesh=None,
      env=None,
      frames=121,
      height=256,
      width=256,
      fps=24.0,
      steps=50,
      cfg_mode="dual",
      guidance=4.0,
      modality_guidance=None,
      audio_seconds=None,
      *,
      dit_backend="jax",
      fp8=False,
      qk_fp8=False,
      use_fixed_m=True,
      block_q=0,
      block_kv=0,
      step_cache_thresh=0.0,
      cfg_skip_after=1.0,
      load_text=True,
      load_dit=True,
      load_vae=True,
  ):
    import torch
    import torchax

    root = release_root(root)
    self.p = paths(root)
    self.frames, self.height, self.width, self.fps = frames, height, width, fps
    self.grid, self.ta = latent_shape(frames, height, width, fps, audio_seconds)
    self.cfg_mode = cfg_mode
    self.guidance = float(guidance)
    self.modality_guidance = self.guidance if modality_guidance is None else float(modality_guidance)
    self.dual_3slot = (cfg_mode == "dual" and abs(self.modality_guidance - self.guidance) > 1e-6)
    self.steps = int(steps)
    self.mesh = mesh
    self.env = env or torchax.default_env()
    self.dit_backend = dit_backend
    self.fp8 = bool(fp8)
    self.qk_fp8 = bool(qk_fp8)
    self.use_fixed_m = bool(use_fixed_m)
    self.block_q = int(block_q)
    self.block_kv = int(block_kv)
    self.step_cache_thresh = float(step_cache_thresh)
    self.cfg_skip_after = float(cfg_skip_after)

    # Zero-HBM 1xN view over the same devices for late-step cond-only tail.
    if mesh is not None and mesh.shape["cfg"] > 1:
      from jax.sharding import Mesh
      self.cond_mesh = Mesh(mesh.devices.reshape(1, -1), ("cfg", "tensor"))
    else:
      self.cond_mesh = mesh

    self.text = None
    if load_text:
      self.text = text_mod.TextEncoder(
          self.p["text"], dtype=torch.bfloat16, env=self.env, mesh=mesh
      )

    self.sig = sigmas(self.p["dit"], steps)

    self.vp = self.ap = self.bp = None
    self.vc = self.ac = None
    if load_dit:
      vp, ap, bp, self.vc, self.ac = jd.load(self.p["dit"], jnp.bfloat16)
      put = self._put
      # Rotate-half RoPE: interleaved pairs make (..., 64, 2) layouts on TPU.
      self.vp, self.ap, self.bp = (jax.tree.map(put, jd.permute_rope(d)) for d in (vp, ap, bp))
      if self.fp8:
        self.vp, nv_q = jd.quantize_fp8_params(self.vp)
        self.ap, na_q = jd.quantize_fp8_params(self.ap)
        self.bp, nb_q = jd.quantize_fp8_params(self.bp)
        print(f"  [fp8] quantized {nv_q + na_q + nb_q} DiT linears to E4M3 W8A8 "
              f"(video={nv_q}, audio={na_q}, bridges={nb_q})", flush=True)
      f, h, w = self.grid
      self.vrope = jd.bridge_rope(self.ac, jd.video_time_indices(f, h, w, self.ta), 128)
      self.arope = jd.bridge_rope(self.ac, np.arange(self.ta), 128)

    self.vae = self._decode_video = None
    self.dac = self._decode_audio = None
    if load_vae:
      self.vae, _, self._decode_video = jax_wan22_vae.make(
          self.p["video_vae"], mesh, dtype=jnp.bfloat16, to_uint8=True
      )
      self.dac, self._decode_audio, _ = jax_dac.make_decoder(self.p["audio_vae"], mesh=mesh)

    self._video_attn = make_local_video_attn(
        use_fixed_m=self.use_fixed_m,
        qk_fp8=self.qk_fp8,
        block_q=self.block_q,
        block_kv=self.block_kv,
    )
    self._steps = {}
    self._cond_steps = {}
    self._tc_steps = {}
    self._tc_cond_steps = {}
    self._sig_d = [self._put(np.float32(s)) for s in self.sig]
    self._dt_d = [self._put(np.float32(self.sig[i + 1] - self.sig[i])) for i in range(len(self.sig) - 1)]
    self.times = {}
    self.stats = {}

  def _put(self, a, spec=None, mesh=None):
    m = self.mesh if mesh is None else mesh
    if m is None:
      return jnp.asarray(a)
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from diffusers_tpu.distributed import make_global_array

    return make_global_array(a, NamedSharding(m, P() if spec is None else spec))

  # -- conditioning ---------------------------------------------------------

  def conditioning(self, prompt, seed=0, template=None):
    """(cap [n, Lc, 1024], mask [n, Lc], cap lengths) in CFG slot order."""
    pos = self.text.encode(text_mod.chat(self.text.tokenizer, text_mod.wrap_prompt(prompt, template, seed)))
    neg = self.text.encode(text_mod.chat(self.text.tokenizer, ""))
    if self.cfg_mode == "simple":
      embs = [pos, neg]
    elif self.dual_3slot:
      embs = [neg, neg, pos]
    else:
      # Algebraic reduction: p[0] + g*(p[1]-p[0]) + g*(p[2]-p[1]) == p[0] + g*(p[2]-p[0]).
      embs = [neg, pos]
    lc = max(e.shape[0] for e in embs)
    lc = -(-lc // 64) * 64   # one program per 64-token bucket
    cap = np.zeros((len(embs), lc, embs[0].shape[1]), np.float32)
    mask = np.zeros((len(embs), lc), bool)
    for i, e in enumerate(embs):
      cap[i, :len(e)], mask[i, :len(e)] = e, True
    return cap, mask, [len(e) for e in embs]

  def _fwd_impl(self):
    if self.dit_backend == "torchax":
      from diffusers_tpu.models.omnivae import torchax_dit
      env = self.env
      return lambda *a, **k: torchax_dit.joint_forward_sp_torchax(*a, env=env, **k)
    return jd.joint_forward_sp

  def _build_sharded_fwd(self, cond_only=False):
    from jax.sharding import PartitionSpec as P

    vc, ac = self.vc, self.ac
    vrope, arope = self.vrope, self.arope
    video_attn = self._video_attn
    fwd = self._fwd_impl()
    mesh = self.cond_mesh if cond_only else self.mesh
    cfg_dim = 1 if mesh is None else mesh.shape["cfg"]
    sp_size = 1 if mesh is None else mesh.shape["tensor"]

    def _local_fwd(vp, ap, bp, lat_v, lat_a, t, cap, mask, v_pos, v_cap_pos, a_pos, a_cap_pos, gate):
      b_loc = cap.shape[0]
      lv = lat_v if b_loc == 1 else jnp.repeat(lat_v, b_loc, 0)
      la = lat_a if b_loc == 1 else jnp.repeat(lat_a, b_loc, 0)
      return fwd(
          vp, ap, bp, vc, ac, lv, la,
          t, cap, mask, v_pos, v_cap_pos, a_pos, a_cap_pos,
          vrope, arope, gate,
          sp_axis="tensor", sp_size=sp_size,
          video_attn_fn=video_attn, half=True,
      )

    if mesh is None:
      return _local_fwd
    cfg_p = P("cfg") if (not cond_only and cfg_dim > 1) else P()
    in_specs = (
        P(), P(), P(),
        P(), P(),
        cfg_p, cfg_p, cfg_p, cfg_p, cfg_p, cfg_p, cfg_p,
        cfg_p if (self.cfg_mode == "dual") else P(),
    )
    return jax.shard_map(
        _local_fwd, mesh=mesh, in_specs=in_specs,
        out_specs=(cfg_p, cfg_p), check_vma=False,
    )

  def _cfg_vel(self, pv, pa):
    g = self.guidance
    if self.dual_3slot:
      gm = self.modality_guidance
      return (
          pv[0:1] + gm * (pv[1:2] - pv[0:1]) + g * (pv[2:3] - pv[1:2]),
          pa[0:1] + gm * (pa[1:2] - pa[0:1]) + g * (pa[2:3] - pa[1:2]),
      )
    if self.cfg_mode == "dual":
      return pv[0:1] + g * (pv[1:2] - pv[0:1]), pa[0:1] + g * (pa[1:2] - pa[0:1])
    return pv[0:1] + g * (pv[0:1] - pv[1:2]), pa[0:1] + g * (pa[0:1] - pa[1:2])

  def _gate_arr(self, cond_only=False):
    if self.cfg_mode != "dual":
      return None
    if cond_only:
      return jnp.asarray([1.0], jnp.float32)
    cfg_dim = 1 if self.mesh is None else self.mesh.shape["cfg"]
    if self.dual_3slot:
      n_pad = max(3, cfg_dim)
      return jnp.asarray([0.0, 1.0, 1.0] + [1.0] * (n_pad - 3), jnp.float32)
    return jnp.asarray([0.0, 1.0], jnp.float32)

  def _step_fn(self, lc):
    if lc in self._steps:
      return self._steps[lc]
    sharded_fwd = self._build_sharded_fwd(cond_only=False)
    gate_arr = self._gate_arr(cond_only=False)
    cfg_dim = 1 if self.mesh is None else self.mesh.shape["cfg"]
    n_true = 3 if self.dual_3slot else 2
    n_pad = cfg_dim if (cfg_dim > n_true) else n_true

    def step(vp, ap, bp, lat_v, lat_a, cap, mask, v_pos, v_cap_pos, a_pos, a_cap_pos, s, dt):
      t = jnp.full((n_pad,), 1.0, jnp.float32) - s
      pv, pa = sharded_fwd(vp, ap, bp, lat_v, lat_a, t, cap, mask, v_pos, v_cap_pos, a_pos, a_cap_pos, gate_arr)
      vel_v, vel_a = self._cfg_vel(pv, pa)
      return lat_v - dt * vel_v, lat_a - dt * vel_a

    self._steps[lc] = jax.jit(step)
    return self._steps[lc]

  def _cond_step_fn(self, lc):
    """Zero-HBM ``1xN`` pure-conditional step (``delta_scale=0.0``) for late CFG skip."""
    if lc in self._cond_steps:
      return self._cond_steps[lc]
    sharded_fwd = self._build_sharded_fwd(cond_only=True)
    gate_arr = self._gate_arr(cond_only=True)

    def cond_step(vp, ap, bp, lat_v, lat_a, cap, mask, v_pos, v_cap_pos, a_pos, a_cap_pos, s, dt):
      t = jnp.full((1,), 1.0, jnp.float32) - s
      vel_v, vel_a = sharded_fwd(vp, ap, bp, lat_v, lat_a, t, cap, mask, v_pos, v_cap_pos, a_pos, a_cap_pos, gate_arr)
      return lat_v - dt * vel_v, lat_a - dt * vel_a

    self._cond_steps[lc] = jax.jit(cond_step)
    return self._cond_steps[lc]

  def _tc_step_fn(self, lc, cond_only=False):
    """Zero-host-sync on-TPU ``jax.lax.cond`` TeaCache step."""
    cache = self._tc_cond_steps if cond_only else self._tc_steps
    if lc in cache:
      return cache[lc]
    sharded_fwd = self._build_sharded_fwd(cond_only=cond_only)
    gate_arr = self._gate_arr(cond_only=cond_only)
    cfg_dim = 1 if self.mesh is None else self.mesh.shape["cfg"]
    n_true = 1 if cond_only else (3 if self.dual_3slot else 2)
    n_pad = 1 if cond_only else (cfg_dim if (cfg_dim > n_true) else n_true)
    thresh = jnp.float32(self.step_cache_thresh)

    def tc_step(vp, ap, bp, state, cap, mask, v_pos, v_cap_pos, a_pos, a_cap_pos, s, dt, allow_skip, reset_prev):
      lat_v, lat_a, prev_vv, prev_va, last_delta, accum_err, consec, n_cached = state
      do_skip = allow_skip & (consec < 2) & (accum_err < thresh)

      def _skip(st):
        lv, la, pvv, pva, ld, ae, cc, nc = st
        return (lv - dt * pvv, la - dt * pva, pvv, pva, ld, ae + ld, cc + 1, nc + 1)

      def _compute(st):
        lv, la, pvv, pva, _ld, _ae, _cc, nc = st
        t = jnp.full((n_pad,), 1.0, jnp.float32) - s
        pv, pa = sharded_fwd(vp, ap, bp, lv, la, t, cap, mask, v_pos, v_cap_pos, a_pos, a_cap_pos, gate_arr)
        vv, va = (pv, pa) if cond_only else self._cfg_vel(pv, pa)
        rv = jnp.linalg.norm(vv - pvv) / (jnp.linalg.norm(pvv) + jnp.float32(1e-6))
        ra = jnp.linalg.norm(va - pva) / (jnp.linalg.norm(pva) + jnp.float32(1e-6))
        rel = jnp.maximum(rv, jnp.float32(0.7) * ra)
        new_delta = jnp.where(reset_prev, thresh * jnp.float32(2.0), rel)
        return (lv - dt * vv, la - dt * va, vv, va, new_delta, new_delta, jnp.int32(0), nc)

      return jax.lax.cond(do_skip, _skip, _compute, state)

    cache[lc] = jax.jit(tc_step)
    return cache[lc]

  def noise(self, seed):
    """Video then audio latents from one CPU ``torch.Generator`` (the official
    order; on GPU it is a CUDA generator, so values differ across devices)."""
    import torch

    gen = torch.Generator().manual_seed(int(seed))
    f, h, w = self.grid
    v = torch.randn((1, 48, f, h, w), generator=gen, dtype=torch.float32)
    a = torch.randn((1, 128, self.ta), generator=gen, dtype=torch.float32)
    return self._put(v.numpy()), self._put(a.numpy())

  def denoise(self, cond, lat_v, lat_a):
    from jax.sharding import PartitionSpec as P

    cap, mask, lens = cond
    lc = cap.shape[1]
    v_pos, v_cap_pos = jd.positions(lens, lc, self.grid)
    a_pos, a_cap_pos = jd.positions(lens, lc, (self.ta, 1, 1))

    # Pad 3-slot dual CFG to 4 on a 4x2 mesh if needed.
    cfg_dim = 1 if self.mesh is None else self.mesh.shape["cfg"]
    arrs = [cap, mask, v_pos, v_cap_pos, a_pos, a_cap_pos]
    if cfg_dim > cap.shape[0]:
      pad_n = cfg_dim - cap.shape[0]
      arrs = [np.concatenate([a, np.repeat(a[-1:], pad_n, axis=0)], axis=0) for a in arrs]
    cfg_spec = P("cfg") if cfg_dim > 1 else P()
    args = [self._put(a, spec=cfg_spec) for a in arrs]

    n_steps = len(self.sig) - 1
    cfg_skip_step = int(round(n_steps * self.cfg_skip_after)) if self.cfg_skip_after < 1.0 else n_steps
    cond_args = None
    if cfg_skip_step < n_steps:
      pos_idx = 0 if self.cfg_mode == "simple" else (cap.shape[0] - 1)
      cond_args = [
          self._put(a[pos_idx:pos_idx + 1], mesh=self.cond_mesh)
          for a in (cap, mask, v_pos, v_cap_pos, a_pos, a_cap_pos)
      ]

    if self.step_cache_thresh <= 0.0:
      step = self._step_fn(lc)
      cond_step = self._cond_step_fn(lc) if cfg_skip_step < n_steps else None
      n_full = n_cond = 0
      for i in range(n_steps):
        s_i, dt_i = self._sig_d[i], self._dt_d[i]
        if i >= cfg_skip_step:
          lat_v, lat_a = cond_step(self.vp, self.ap, self.bp, lat_v, lat_a, *cond_args, s_i, dt_i)
          n_cond += 1
        else:
          lat_v, lat_a = step(self.vp, self.ap, self.bp, lat_v, lat_a, *args, s_i, dt_i)
          n_full += 1
      self.stats = {"full_cfg": n_full, "cond_only": n_cond, "cached": 0}
      return lat_v, lat_a

    # Zero-host-sync on-TPU jax.lax.cond TeaCache (zero D2H syncs across all steps!).
    tc_full = self._tc_step_fn(lc, cond_only=False)
    tc_cond = self._tc_step_fn(lc, cond_only=True) if cfg_skip_step < n_steps else None
    big = self._put(np.float32(self.step_cache_thresh * 2.0))
    state = (
        lat_v, lat_a,
        jnp.zeros_like(lat_v), jnp.zeros_like(lat_a),
        big, big,
        self._put(np.int32(0)), self._put(np.int32(0)),
    )
    t_true = self._put(np.bool_(True))
    t_false = self._put(np.bool_(False))
    for i in range(n_steps):
      s_i, dt_i = self._sig_d[i], self._dt_d[i]
      allow_skip = t_true if (i >= 10 and i < n_steps - 3 and i != cfg_skip_step) else t_false
      reset_prev = t_true if (i == 0 or i == cfg_skip_step) else t_false
      if i >= cfg_skip_step:
        state = tc_cond(self.vp, self.ap, self.bp, state, *cond_args, s_i, dt_i, allow_skip, reset_prev)
      else:
        state = tc_full(self.vp, self.ap, self.bp, state, *args, s_i, dt_i, allow_skip, reset_prev)
    lat_v, lat_a = state[0], state[1]
    self._last_cached_arr = state[7]
    self.stats = {"steps": n_steps, "cfg_skip_step": cfg_skip_step, "cached_arr": True}
    return lat_v, lat_a

  def decode(self, lat_v, lat_a):
    """(frames [F, H, W, 3] uint8, audio [samples] float32 at 48 kHz)."""
    # On-TPU uint8 NDHWC decode (4x smaller PCIe D2H, zero host clip/round/transpose).
    frames = np.asarray(self._decode_video(self.vae, self._put(lat_v)))[0]
    wave = np.clip(np.asarray(self._decode_audio(self.dac, self._put(lat_a)))[0, 0], -1, 1)
    want = int(round(self.frames * SAMPLE_RATE / self.fps))
    wave = np.pad(wave, (0, max(0, want - len(wave))))[:want]
    return frames, wave

  def __call__(self, prompt, seed=42, template=None):
    t0 = time.perf_counter()
    cond = self.conditioning(prompt, seed, template)
    lat_v, lat_a = self.noise(seed)
    t1 = time.perf_counter()
    lat_v, lat_a = jax.block_until_ready(self.denoise(cond, lat_v, lat_a))
    t2 = time.perf_counter()
    if self.stats.get("cached_arr"):
      nc = int(np.asarray(self._last_cached_arr))
      self.stats = {"steps": self.stats["steps"], "cfg_skip_step": self.stats["cfg_skip_step"], "cached": nc}
    out = self.decode(lat_v, lat_a)
    t3 = time.perf_counter()
    self.times = {"text": t1 - t0, "denoise": t2 - t1, "decode": t3 - t2}
    return out


def save_mp4(path, frames, audio, fps=24.0, rate=SAMPLE_RATE):
  import sys

  sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts"))
  from frames_to_mp4 import write

  write(frames, path, fps=int(round(fps)), wave=np.stack([audio, audio]), rate=rate)


def main():
  import argparse

  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--root", default=None, help="release bundle (default $OMNIVAE_RELEASE_ROOT or the HF cache)")
  p.add_argument("--prompt", default="A dog barks twice at a passing bicycle on a quiet street.")
  p.add_argument("--frames", type=int, default=121)
  p.add_argument("--height", type=int, default=256)
  p.add_argument("--width", type=int, default=256)
  p.add_argument("--fps", type=float, default=24.0)
  p.add_argument("--steps", type=int, default=50)
  p.add_argument("--cfg-mode", choices=("dual", "simple"), default="dual")
  p.add_argument("--guidance", type=float, default=4.0)
  p.add_argument("--modality-guidance", type=float, default=None,
                 help="Optional separate modality guidance scale for dual CFG "
                      "(default: equal to --guidance, enabling exact 3->2 slot reduction).")
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--template", type=int, default=None, help="T2AV template index (default: drawn with the seed)")
  p.add_argument("--runs", type=int, default=1)
  p.add_argument("--chips", type=int, default=0, help="0 = all")
  p.add_argument("--no-cfg-parallel", action="store_true", help="Force 1xN tensor-only mesh instead of 2D CFG-parallel.")
  p.add_argument("--dit-backend", choices=("jax", "torchax"), default="jax")
  p.add_argument("--fp8", action="store_true", help="Quantize DiT linears (min dim >= 512) to E4M3 W8A8 on TPU.")
  p.add_argument("--qk-fp8", action="store_true", help="Quantize Q/K to E4M3 inside Pallas SplashAttention.")
  p.add_argument("--fixed-m", action=argparse.BooleanOptionalAction, default=True,
                 help="Use fixed-m Pallas SplashAttention (default: True).")
  p.add_argument("--block-q", type=int, default=0, help="Override Splash block_q (0 = auto).")
  p.add_argument("--block-kv", type=int, default=0, help="Override Splash block_kv (0 = auto).")
  p.add_argument("--step-cache-thresh", type=float, default=0.0,
                 help="Audio+video TeaCache relative velocity threshold (0 = off; e.g. 0.10).")
  p.add_argument("--cfg-skip-after", type=float, default=1.0,
                 help="Fraction of steps after which to switch to 1xN pure-conditional tail (1.0 = off; e.g. 0.72).")
  p.add_argument("--lossy", action="store_true",
                 help="Controllable lossy preset (BF16 + --qk-fp8 --step-cache-thresh 0.10 --cfg-skip-after 0.72).")
  p.add_argument("--save-npy", action="store_true",
                 help="Also save <output_stem>_frames.npy and <output_stem>_audio.npy for QA.")
  p.add_argument("--encode-only", default=None,
                 help="Stage 0 for torch_tpu: encode prompt + generate noise/sigmas to <path>.npz and exit.")
  p.add_argument("--decode-latents", default=None,
                 help="Stage 3 for torch_tpu: decode lat_v/lat_a from <path>.npz to --output and exit.")
  p.add_argument("--output", default="omnivae.mp4")
  p.add_argument("--compile-cache-dir", default="~/.cache/omnivae_jax")
  args = p.parse_args()
  if args.lossy:
    args.qk_fp8 = True
    if args.step_cache_thresh <= 0.0:
      args.step_cache_thresh = 0.10
    if args.cfg_skip_after >= 1.0:
      args.cfg_skip_after = 0.72
  from diffusers_tpu.distributed import init_jax_distributed, is_main_process, to_host_numpy
  init_jax_distributed()
  if is_main_process():
    print(args, flush=True)
  if args.compile_cache_dir:
    cache = os.path.expanduser(args.compile_cache_dir)
    os.makedirs(cache, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", cache)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

  chips = args.chips or len(jax.devices())
  mesh = make_mesh(
      chips,
      cfg_mode=args.cfg_mode,
      guidance=args.guidance,
      modality_guidance=args.modality_guidance,
      cfg_parallel=not args.no_cfg_parallel,
  )
  if is_main_process():
    print(f"mesh: {dict(mesh.shape)} ({chips} device(s), backend={args.dit_backend})", flush=True)

  if args.encode_only:
    t0 = time.perf_counter()
    gen = Generator(
        args.root, mesh, frames=args.frames, height=args.height, width=args.width, fps=args.fps,
        steps=args.steps, cfg_mode=args.cfg_mode, guidance=args.guidance,
        modality_guidance=args.modality_guidance,
        load_text=True, load_dit=False, load_vae=False,
    )
    cap, mask, lens = gen.conditioning(args.prompt, args.seed, args.template)
    lat_v, lat_a = gen.noise(args.seed)
    cap_np = to_host_numpy(cap).astype(np.float32)
    mask_np = to_host_numpy(mask).astype(bool)
    lens_np = to_host_numpy(lens).astype(np.int32)
    lat_v_np = to_host_numpy(lat_v).astype(np.float32)
    lat_a_np = to_host_numpy(lat_a).astype(np.float32)
    if is_main_process():
      np.savez(
          args.encode_only,
          cap=cap_np,
          mask=mask_np,
          lens=lens_np,
          lat_v=lat_v_np,
          lat_a=lat_a_np,
          sigmas=np.asarray(gen.sig, np.float32),
          grid=np.asarray(gen.grid, np.int32),
          ta=np.asarray([gen.ta], np.int32),
          cfg_mode=np.asarray([args.cfg_mode]),
          guidance=np.asarray([args.guidance], np.float32),
          modality_guidance=np.asarray([gen.modality_guidance], np.float32),
          dit_dir=np.asarray([gen.p["dit"]]),
      )
      print(f"[stage0] wrote {args.encode_only} ({time.perf_counter() - t0:.2f}s)", flush=True)
    return

  if args.decode_latents:
    t0 = time.perf_counter()
    data = np.load(args.decode_latents)
    gen = Generator(
        args.root, mesh, frames=args.frames, height=args.height, width=args.width, fps=args.fps,
        steps=args.steps, cfg_mode=args.cfg_mode, guidance=args.guidance,
        load_text=False, load_dit=False, load_vae=True,
    )
    frames, audio = gen.decode(data["lat_v"], data["lat_a"])
    if is_main_process():
      save_mp4(args.output, frames, audio, args.fps)
      if args.save_npy:
        stem = os.path.splitext(args.output)[0]
        np.save(stem + "_frames.npy", frames)
        np.save(stem + "_audio.npy", audio)
      print(f"[stage3] wrote {args.output} ({frames.shape}, {len(audio) / SAMPLE_RATE:.2f} s audio, {time.perf_counter() - t0:.2f}s)", flush=True)
    return

  t0 = time.perf_counter()
  gen = Generator(
      args.root, mesh, frames=args.frames, height=args.height, width=args.width, fps=args.fps,
      steps=args.steps, cfg_mode=args.cfg_mode, guidance=args.guidance,
      modality_guidance=args.modality_guidance,
      dit_backend=args.dit_backend, fp8=args.fp8, qk_fp8=args.qk_fp8,
      use_fixed_m=args.fixed_m, block_q=args.block_q, block_kv=args.block_kv,
      step_cache_thresh=args.step_cache_thresh, cfg_skip_after=args.cfg_skip_after,
  )
  if is_main_process():
    print(f"load: {time.perf_counter() - t0:.1f}s", flush=True)
  for i in range(args.runs):
    t0 = time.perf_counter()
    frames, audio = gen(args.prompt, args.seed, args.template)
    split = ", ".join(f"{k} {v:.2f}" for k, v in gen.times.items())
    extra = f" stats={gen.stats}" if gen.stats else ""
    if is_main_process():
      print(f"run {i}: {time.perf_counter() - t0:.2f}s ({split}){extra}"
            + (" (includes compilation)" if i == 0 else ""), flush=True)
  if is_main_process():
    save_mp4(args.output, frames, audio, args.fps)
    if args.save_npy:
      stem = os.path.splitext(args.output)[0]
      np.save(stem + "_frames.npy", frames)
      np.save(stem + "_audio.npy", audio)
    print(f"wrote {args.output} ({frames.shape}, {len(audio) / SAMPLE_RATE:.2f} s audio)", flush=True)


if __name__ == "__main__":
  main()
