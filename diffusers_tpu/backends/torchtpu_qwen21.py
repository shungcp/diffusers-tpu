"""Qwen-Image-2.1 on TPU via torch_tpu.

Third backend for the same model, alongside ``backends/torchax_qwen21.py``
(torchax). The two reach the device very differently and the difference
decides how much work each one is:

* **torchax** traces the PyTorch model into one XLA graph. That is what makes
  it fast, and it is also why three parts of this model had to be
  restructured -- the DiT's prologue, Qwen3-VL's, and the vision tower's
  attention all derive shapes from tensor *contents*, which a trace cannot
  do.
* **torch_tpu** runs the model eagerly with deferred execution. Nothing is
  traced, so none of those restructurings are needed and the stock diffusers
  model runs as written. The price is that each operator becomes its own
  program.

So this script is short where the torchax one is long, and that is the
interesting part of the comparison rather than an accident.

**One chip, nothing sharded.** The DiT is 14.2 GB in bfloat16 and the VAE
0.7, which fits a v6e chip's 31 GB with the text encoder left on the host;
adding Qwen3-VL's 17.5 GB would not. Tensor-parallel across eight chips means
rewriting the DiT against column- and row-parallel linears, which is a
separate job -- see the notes at the bottom.

Needs diffusers main (the QwenImage21 classes are in no release) and
transformers >= 5.17.

    TORCH_TPU_TOPOLOGY=1,1,1 \\
    TORCH_TPU_SLICEBUILDER_ADDRESSES=localhost:<free port> \\
    python backends/torchtpu_qwen21.py --prompt "..."

Both environment variables are required even for a single chip: without them
PjRt refuses to start with "missing required environment variables for
distributed training". ``_auto_env`` fills them in by default; ``--no_auto_env`` opts out.
"""

import argparse
import os
import socket
import time


def _auto_env():
  """Fills in what torch_tpu's PjRt client insists on, for one chip."""
  os.environ.setdefault("TORCH_TPU_TOPOLOGY", "1,1,1")
  if "TORCH_TPU_SLICEBUILDER_ADDRESSES" not in os.environ:
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = f"localhost:{port}"
  os.environ.setdefault("TORCH_TPU_XPROF_SESSION_ID", str(time.time_ns()))
  # The default is 0, which halves host-to-device bandwidth; 16 GiB is where
  # it saturates on v6e.
  os.environ.setdefault("TPU_PREMAPPED_BUFFER_SIZE", str(16 << 30))
  # The stock LIBTPU_INIT_ARGS some launchers set includes
  # --xla_tpu_enable_async_collective_fusion_fuse_all_gather=true, which
  # aborts at PjRt client creation on v6e ("platform ghostlite").
  os.environ.setdefault(
      "LIBTPU_INIT_ARGS",
      "--xla_tpu_dvfs_p_state=7 "
      "--xla_tpu_enable_latency_hiding_scheduler=true "
      "--xla_tpu_spmd_rng_bit_generator_unsafe=true "
      "--xla_tpu_enable_dot_strength_reduction=true",
  )


def shard_qwen21(transformer, rank, world, all_reduce):
  """Tensor-parallel the stock diffusers Qwen-Image-2.1 DiT in place, on the host.

  Per block: to_q/to_k/to_v and img_mlp.{proj,gate_layer} keep this rank's
  output slice (one head group), attn.to_out[0] and img_mlp.out keep the input
  slice and all-reduce their output. 32 heads -> 4 per rank on eight chips.
  """
  from .tp_h3 import _column, _divide, _row

  for block in transformer.transformer_blocks:
    attn = block.attn
    for name in ("to_q", "to_k", "to_v"):
      _column(getattr(attn, name), rank, world)
    _row(attn.to_out[0], rank, world, all_reduce)
    attn.heads = _divide(attn.heads, world)
    if hasattr(attn, "inner_dim"):
      attn.inner_dim = _divide(attn.inner_dim, world)
    _column(block.img_mlp.proj, rank, world)
    _column(block.img_mlp.gate_layer, rank, world)
    _row(block.img_mlp.out, rank, world, all_reduce)
  return len(transformer.transformer_blocks)


def convert_qwen21_block_linears(
    blocks,
    *,
    fp8: bool = False,
    fp8_mode: str = "w8a8",
    post_fn=None,
    fuse_qkv_mlp: bool = False,
):
  """Replace Qwen-Image-2.1 block linears with :class:`TpuFastLinear`.

  Supports pre-transposed BF16 ``(in, out)`` and native ``torch._scaled_mm``
  E4M3 W8A8/W8A16 FP8. When ``fuse_qkv_mlp=True`` (replicated ``UlyssesGroup``
  blocks), ``to_q/to_k/to_v`` and ``img_mlp.{gate_layer,proj}`` are fused into
  single ``TpuFastLinear`` matmuls so activation quantization runs once per
  sub-layer instead of 3x / 2x.
  """
  import torch
  from .tp_h3 import TpuFastLinear

  def _fused_linear(weights):
    w = torch.cat([lin.weight.detach() for lin in weights], dim=0).contiguous()
    tmp = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device="meta")
    tmp.weight = torch.nn.Parameter(w, requires_grad=False)
    return tmp

  for block in blocks:
    attn = block.attn
    if fuse_qkv_mlp:
      qkv_tmp = _fused_linear((attn.to_q, attn.to_k, attn.to_v))
      attn.to_qkv = TpuFastLinear(qkv_tmp, fp8=fp8, fp8_mode=fp8_mode)
      del attn.to_q, attn.to_k, attn.to_v
    else:
      for name in ("to_q", "to_k", "to_v"):
        setattr(
            attn,
            name,
            TpuFastLinear(getattr(attn, name), fp8=fp8, fp8_mode=fp8_mode),
        )
    attn.to_out[0] = TpuFastLinear(
        attn.to_out[0], fp8=fp8, fp8_mode=fp8_mode, post_fn=post_fn
    )
    mlp = block.img_mlp
    if fuse_qkv_mlp:
      pg_tmp = _fused_linear((mlp.gate_layer, mlp.proj))
      mlp.proj_gate = TpuFastLinear(pg_tmp, fp8=fp8, fp8_mode=fp8_mode)
      del mlp.gate_layer, mlp.proj
    else:
      mlp.proj = TpuFastLinear(mlp.proj, fp8=fp8, fp8_mode=fp8_mode)
      mlp.gate_layer = TpuFastLinear(mlp.gate_layer, fp8=fp8, fp8_mode=fp8_mode)
    mlp.out = TpuFastLinear(
        mlp.out, fp8=fp8, fp8_mode=fp8_mode, post_fn=post_fn
    )
  return len(blocks)


_CACHES = [None]
_KVS_BY_CACHE = {}


def install_ulysses(transformer, full_blocks, rank, world, group_name, verbose=print,
                    aot_prefill=False, fused_qkv_a2a=True):
  """Cached steps: all 32 blocks in one AOT program, Ulysses sequence parallel
  (see `qwen21_core_tt.UlyssesGroup`). The prefill stays tensor parallel."""
  import torch
  from .aot_dit import AotBlocks
  from .qwen21_core_tt import UlyssesGroup

  unit = UlyssesGroup(full_blocks, rank, world, group_name,
                      fused_qkv_a2a=fused_qkv_a2a)
  AotBlocks([unit]).install()
  blocks = list(transformer.transformer_blocks)
  extract_units = None
  if aot_prefill:
    from .qwen21_core_tt import ExtractCore
    extract_units = [ExtractCore(b) for b in blocks]
    AotBlocks(extract_units).install()
  for index, block in enumerate(blocks):
    original = block.forward

    def forward(hidden_states, modulation, rotary_emb=None, attention_mask=None,
                target_token_mask=None, layer_cache=None, kv_cache_mode=None,
                cache_write_slice=None, segments=None, key_valid=None,
                _original=original, _index=index):
      cached = (kv_cache_mode == "cached" and layer_cache is not None
                and attention_mask is None and key_valid is None
                and hidden_states.shape[1] % world == 0)
      if cached:
        if _index:
          return hidden_states          # block 0 already ran all of them
        # Contiguous copies: the inputs can be views into bigger buffers (the
        # target rows sliced off the prefix), and a compiled program that slices
        # them again rejects a base buffer of a different size. Prefix K/V
        # tensors are immutable across cached steps, so clone/flatten them once
        # per kv_cache object rather than firing 64 eager copies every step.
        c = lambda t: None if t is None else t.clone()   # contiguous() keeps a contiguous view
        cache_obj = _CACHES[0]
        entry = _KVS_BY_CACHE.get(id(cache_obj))
        if entry is not None and entry[0] is cache_obj:
          kvs = entry[1]
        else:
          kvs = tuple(
              c(t) for i in range(len(blocks)) for t in cache_obj.get_layer(i).get()
          )
          if len(_KVS_BY_CACHE) >= 4:
            _KVS_BY_CACHE.clear()
          _KVS_BY_CACHE[id(cache_obj)] = (cache_obj, kvs)
        part = hidden_states.shape[1] // world
        s0, s1 = rank * part, (rank + 1) * part
        x_local = hidden_states[:, s0:s1].clone()
        rope_local = rotary_emb[s0:s1].clone()
        tmask_local = None if target_token_mask is None else target_token_mask[s0:s1].clone()
        return unit(x_local, c(modulation), rope_local, tmask_local, *kvs)
      if (extract_units is not None and kv_cache_mode == "extract"
          and layer_cache is not None and attention_mask is None
          and key_valid is None and segments is not None and len(segments) == 1
          and segments[0][0] == 0 and segments[0][2]
          and cache_write_slice == slice(0, segments[0][1])):
        if _index == 0:
          _KVS_BY_CACHE.pop(id(_CACHES[0]), None)
        n = segments[0][1]
        text_mask = torch.tril(torch.ones(n, n, dtype=torch.bool,
                                          device=hidden_states.device))[None, None]
        out, k_p, v_p = extract_units[_index](
            hidden_states.clone(), modulation.clone(), rotary_emb.clone(),
            None if target_token_mask is None else target_token_mask.clone(), text_mask)
        layer_cache.store(k_p, v_p)
        return out
      return _original(hidden_states, modulation, rotary_emb=rotary_emb,
                       attention_mask=attention_mask,
                       target_token_mask=target_token_mask,
                       layer_cache=layer_cache, kv_cache_mode=kv_cache_mode,
                       cache_write_slice=cache_write_slice, segments=segments,
                       key_valid=key_valid)

    block.forward = forward
  t_forward = transformer.forward

  def transformer_forward(*a, **kw):
    _CACHES[0] = kw.get("kv_cache")
    return t_forward(*a, **kw)

  transformer.forward = transformer_forward
  verbose(f"  [ulysses] {len(blocks)} cached blocks in one program, "
          f"{world}-way sequence parallel (fused_qkv_a2a={fused_qkv_a2a})", flush=True)


def install_cached_aot(transformer, verbose=print, group=1):
  """AOT-compile the cached (decode) steps of every block, once, reused for all 32.

  Eager torch_tpu pays a program launch per operator: on eight chips that is
  ~0.34 s of a ~0.35 s step. `AotBlocks` cannot take the stock block, whose
  `layer_cache` argument is a Python object holding the prefix keys/values (a
  different object per layer, so the compile key never repeats). Here the block
  is re-expressed for the cached path with the prefix keys/values as tensor
  arguments; the prefill step (and anything with a mask) keeps the stock eager
  forward.
  """
  import torch
  import diffusers.models.transformers.transformer_qwenimage21 as q21mod
  from .aot_dit import AotBlocks

  from .qwen21_core_tt import CachedCore as _CachedCore, CachedGroup

  blocks = list(transformer.transformer_blocks)
  if len(blocks) % group:
    raise ValueError(f"{len(blocks)} blocks do not split into groups of {group}")
  if group == 1:
    units = [_CachedCore(b) for b in blocks]
  else:
    units = [CachedGroup(blocks[i:i + group]) for i in range(0, len(blocks), group)]
  AotBlocks(units).install()
  for index, (block, unit) in enumerate(zip(blocks, [u for u in units for _ in range(group)])):
    original = block.forward
    first = index % group == 0
    group_blocks = blocks[index:index + group] if first else None

    def forward(hidden_states, modulation, rotary_emb=None, attention_mask=None,
                target_token_mask=None, layer_cache=None, kv_cache_mode=None,
                cache_write_slice=None, segments=None, key_valid=None,
                _unit=unit, _original=original, _first=first, _gb=group_blocks,
                _index=index):
      cached = (kv_cache_mode == "cached" and layer_cache is not None
                and attention_mask is None and key_valid is None)
      if cached:
        if not _first:
          return hidden_states          # already applied by its group's first block
        if group == 1:
          kvs = layer_cache.get()
        else:
          kvs = [t for i in range(group) for t in _CACHES[0].get_layer(_index + i).get()]
        return _unit(hidden_states, modulation, rotary_emb, target_token_mask, *kvs)
      return _original(hidden_states, modulation, rotary_emb=rotary_emb,
                       attention_mask=attention_mask,
                       target_token_mask=target_token_mask,
                       layer_cache=layer_cache, kv_cache_mode=kv_cache_mode,
                       cache_write_slice=cache_write_slice, segments=segments,
                       key_valid=key_valid)

    block.forward = forward
  if group > 1:
    # The group's first block needs the other blocks' prefix caches: stash the
    # whole cache object from the transformer's call.
    t_forward = transformer.forward

    def transformer_forward(*a, **kw):
      _CACHES[0] = kw.get("kv_cache")
      return t_forward(*a, **kw)

    transformer.forward = transformer_forward
  verbose(f"  [aot-cached] {len(blocks)} blocks, group {group}: cached steps "
          "AOT-compiled, prefill eager", flush=True)


def parse_args():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--model_id", type=str, default="Qwen/Qwen-Image-2.1")
  p.add_argument("--prompt", type=str, required=True)
  p.add_argument("--image", type=str, default=None,
                 help="Condition image; omit for text-to-image")
  p.add_argument("--height", type=int, default=1024)
  p.add_argument("--width", type=int, default=1024)
  p.add_argument("--num_inference_steps", type=int, default=20)
  p.add_argument("--true_cfg_scale", type=float, default=1.0)
  p.add_argument("--negative_prompt", type=str, default=None,
                 help="Enables true CFG together with --true_cfg_scale > 1")
  p.add_argument("--alt_prompt", type=str, default=None,
                 help="Use this prompt on odd-numbered runs (checks nothing leaks between generations)")
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--output", type=str, default="qwen_image_21_tt.png")
  p.add_argument("--runs", type=int, default=1)
  p.add_argument("--ours-attn", action="store_true",
                 help="route unmasked DiT attention through the repo's splash kernel")
  p.add_argument("--aot-dit", action="store_true",
                 help="compile one transformer block ahead of time, reuse it for all")
  p.add_argument("--text-on-host", action="store_true",
                 help="multi-chip: keep Qwen3-VL on the host CPU instead of sharding it on the chips")
  p.add_argument("--aot-cached", action="store_true",
                 help="AOT-compile the cached denoising steps per block (prefix K/V as tensors)")
  p.add_argument("--aot-prefill", action="store_true",
                 help="with --ulysses: also AOT-compile the prefill step (single text segment only)")
  p.add_argument("--ulysses", action="store_true",
                 help="multi-chip: cached steps sequence parallel with replicated weights (one program per step)")
  p.add_argument("--aot-vae", action="store_true",
                 help="AOT-compile the VAE decoder as one program (one image shape)")
  p.add_argument("--aot-group", type=int, default=1,
                 help="blocks per compiled graph with --aot-dit")
  p.add_argument("--pretranspose", dest="pretranspose", action="store_true", default=True,
                 help="pre-transpose DiT linear weights to (in, out) and fuse QKV/SwiGLU in UlyssesGroup (default: on)")
  p.add_argument("--no-pretranspose", dest="pretranspose", action="store_false",
                 help="keep stock nn.Linear weights")
  p.add_argument("--fp8", action="store_true",
                 help="E4M3 FP8 DiT linears via native torch._scaled_mm (halves weight HBM)")
  p.add_argument("--fp8-mode", choices=("w8a8", "w8a16"), default="w8a8",
                 help="FP8 linear mode: w8a8 (torch._scaled_mm) or w8a16")
  p.add_argument("--qk-fp8", action="store_true",
                 help="quantize Q/K to E4M3 inside SplashAttention (--ours-attn)")
  p.add_argument("--block-q", type=int, default=None,
                 help="SplashAttention block_q (default: 1024 with --ours-attn, or DT_OURS_BQ)")
  p.add_argument("--block-kv", type=int, default=None,
                 help="SplashAttention block_kv (default: 512 with --ours-attn, or DT_OURS_BKV)")
  p.add_argument("--fused-qkv-a2a", action=argparse.BooleanOptionalAction, default=None,
                 help="Pack Q/K/V into one Ulysses all-to-all (default: on for v7x; off on v6e, "
                      "where the packed collective is slower: 0.82 vs 0.69 s for 20 steps on a v6e-8)")
  p.add_argument("--no_auto_env", action="store_true",
                 help="Do not fill in the TORCH_TPU_* variables")
  return p.parse_args()


def main():
  args = parse_args()
  world = int(os.environ.get("WORLD_SIZE", 1))
  if not args.no_auto_env:
    if world > 1:
      from .torchtpu_h3 import _auto_env as _auto_env_multi
      _auto_env_multi()
    else:
      _auto_env()

  # Propagate optimization flags into DT_* env vars BEFORE importing
  # ours_splash_tt or compiling AOT graphs so aot_dit._persist_salt() hashes
  # each variant into its own cached .bin entry.
  fused_qkv_a2a = args.fused_qkv_a2a
  if fused_qkv_a2a is None:
    from .tt_common import is_v7x_topology
    fused_qkv_a2a = is_v7x_topology()  # v7x (v7x-8 / v7x-16)
  if args.block_q is not None:
    os.environ["DT_OURS_BQ"] = str(args.block_q)
  else:
    os.environ.setdefault("DT_OURS_BQ", "1024")
  if args.block_kv is not None:
    os.environ["DT_OURS_BKV"] = str(args.block_kv)
  else:
    os.environ.setdefault("DT_OURS_BKV", "512")
  if args.qk_fp8:
    os.environ["DT_OURS_QK_FP8"] = "1"
  os.environ["DT_QWEN_FP8"] = "1" if args.fp8 else "0"
  os.environ["DT_QWEN_FP8_MODE"] = args.fp8_mode
  os.environ["DT_QWEN_PRETRANSPOSE"] = "1" if (args.pretranspose or args.fp8) else "0"
  os.environ["DT_QWEN_FUSED_QKV_A2A"] = "1" if fused_qkv_a2a else "0"

  rank_env = int(os.environ.get("RANK", 0))
  if rank_env == 0:
    print(args, flush=True)

  import torch
  import torch.distributed as dist
  import torch_tpu  # noqa: F401  registers the 'tpu' device
  from diffusers import QwenImage21Pipeline

  dev = torch.device("tpu")
  pipe = QwenImage21Pipeline.from_pretrained(args.model_id,
                                             torch_dtype=torch.bfloat16)
  if rank_env == 0:
    for name in ("transformer", "vae"):
      n = sum(p.numel() for p in getattr(pipe, name).parameters())
      print(f"{name:12s} {n / 1e9:5.2f}B", flush=True)

  # DiT and VAE to the chip; Qwen3-VL stays on the host on 1 chip, or sharded
  # across 8 intra-host chips in multi-chip mode (dp=2 x tp=8 on v7x-16).
  rank = 0
  tp_rank = 0
  tp_size = 1
  dp_size = 1
  tp_group_name = ""
  all_reduce = None
  full_blocks = None
  if world > 1 and args.ulysses:
    import copy
    full_blocks = [copy.deepcopy(b) for b in pipe.transformer.transformer_blocks]
  if world > 1:
    from .tp_h3 import init_parallel_2d
    p2d = init_parallel_2d()
    rank = p2d["rank"]
    world = p2d["world"]
    tp_rank = p2d["tp_rank"]
    tp_size = p2d["tp_size"]
    dp_size = p2d["dp_size"]
    tp_group_name = p2d["tp_group_name"]
    all_reduce = p2d["tp_all_reduce"]
    n = shard_qwen21(pipe.transformer, tp_rank, tp_size, all_reduce)
    if rank == 0:
      mesh_desc = f"dp={dp_size} x tp={tp_size}" if dp_size > 1 else f"{tp_size} ranks"
      print(f"  [tp] {mesh_desc} (world={world}): {n} blocks sharded", flush=True)
  pipe.transformer = pipe.transformer.to(dev)
  pipe.vae = pipe.vae.to(dev)

  use_fast_linear = args.pretranspose or args.fp8
  if use_fast_linear:
    convert_qwen21_block_linears(
        list(pipe.transformer.transformer_blocks),
        fp8=args.fp8,
        fp8_mode=args.fp8_mode,
        post_fn=all_reduce if tp_size > 1 else None,
        fuse_qkv_mlp=False,
    )
    if rank == 0:
      tag = f"fp8-{args.fp8_mode}" if args.fp8 else "bf16-pretranspose"
      print(f"  [fast-linear] TP prefill blocks converted ({tag})", flush=True)
  # The pipeline takes its device from the transformer, so it would move the
  # text encoder's inputs to the chip while its weights are still on the host
  # ("embedding(): tensor is expected to be on tpu, got cpu"). Run the whole
  # encode on the host and move only the result.
  inner_encode = pipe.encode_prompt

  phase = {"text": 0.0, "decode": 0.0}

  text_on_tpu = world > 1 and not args.text_on_host
  if text_on_tpu:
    # Eight ranks each encoding on the host CPU was 3.5 s of a 5.1 s request.
    # Sharded eight ways (64/8 q heads, 8/8 kv heads) Qwen3-VL is 2.2 GB a chip.
    from .tp_h3 import shard_text_encoder
    shard_text_encoder(pipe.text_encoder, tp_rank, tp_size, all_reduce,
                       verbose=(print if rank == 0 else (lambda *a, **kw: None)))
    pipe.text_encoder = pipe.text_encoder.to(dev)

  def encode_prompt(*a, **kw):
    if not text_on_tpu:
      kw["device"] = torch.device("cpu")
    _t = time.perf_counter()
    embeds, mask, image_pad_mask = inner_encode(*a, **kw)
    if text_on_tpu:
      torch.accelerator.synchronize()
    phase["text"] += time.perf_counter() - _t
    to_dev = lambda t: t.to(dev) if t is not None else None
    return to_dev(embeds), to_dev(mask), to_dev(image_pad_mask)

  pipe.encode_prompt = encode_prompt
  inner_decode = pipe.vae.decode

  def vae_decode(*a, **kw):
    _t = time.perf_counter()
    out = inner_decode(*a, **kw)
    torch.accelerator.synchronize()
    phase["decode"] += time.perf_counter() - _t
    return out

  pipe.vae.decode = vae_decode
  if rank == 0:
    print("DiT + VAE on tpu, Qwen3-VL " + ("sharded on tpu" if text_on_tpu else "on host"),
          flush=True)

  if args.ours_attn:
    from diffusers_tpu.backends import ours_splash_tt
    import diffusers.models.transformers.transformer_qwenimage21 as q21mod
    from diffusers.models import attention_dispatch

    if ours_splash_tt.install():
      # The transformer module imported the function by name; point it at the
      # patched dispatcher too.
      q21mod.dispatch_attention_fn = attention_dispatch.dispatch_attention_fn
      if rank == 0:
        print(f"  [ours] DiT attention -> splash kernel "
              f"(BQ={ours_splash_tt.BQ}, BKV={ours_splash_tt.BKV}, qk_fp8={ours_splash_tt.QK_FP8})",
              flush=True)
  from . import qwen_vae_dupup
  if qwen_vae_dupup.install() and rank == 0:
    print("  [vae] DupUp3D shortcut -> index_select form (DT_QWEN_DUPUP=orig to disable)", flush=True)
  if args.aot_vae:
    from .aot_dit import AotBlocks
    AotBlocks([pipe.vae.decoder]).install()
    if rank == 0:
      print("  [aot-vae] VAE decoder compiled as one program", flush=True)
  if full_blocks is not None:
    full_blocks = [b.to(dev) for b in full_blocks]
    if use_fast_linear:
      convert_qwen21_block_linears(
          full_blocks,
          fp8=args.fp8,
          fp8_mode=args.fp8_mode,
          post_fn=None,
          fuse_qkv_mlp=True,
      )
      if rank == 0:
        tag = f"fp8-{args.fp8_mode}" if args.fp8 else "bf16-pretranspose"
        print(f"  [fast-linear] Ulysses replicated blocks fused QKV/SwiGLU ({tag})", flush=True)
    from . import qwen21_cached_fastpath
    if qwen21_cached_fastpath.install(pipe.transformer) and rank == 0:
      print("  [dit] cached steps skip the per-step token-layout rebuild (DT_QWEN_CACHED_FASTPATH=0 to disable)",
            flush=True)
    install_ulysses(pipe.transformer, full_blocks, tp_rank, tp_size, tp_group_name,
                    verbose=(print if rank == 0 else (lambda *a, **kw: None)),
                    aot_prefill=args.aot_prefill,
                    fused_qkv_a2a=fused_qkv_a2a)
  elif args.aot_cached:
    install_cached_aot(pipe.transformer, group=args.aot_group)
  if args.aot_dit:
    from diffusers_tpu.backends.aot_dit import AotBlocks

    AotBlocks(list(pipe.transformer.transformer_blocks),
              group=args.aot_group).install()
    if rank == 0:
      print(f"  [aot] {len(pipe.transformer.transformer_blocks)} blocks, "
            f"group {args.aot_group}", flush=True)

  image = None
  if args.image:
    from PIL import Image

    image = Image.open(args.image).convert("RGB")

  for i in range(args.runs):
    if world > 1:
      torch.accelerator.synchronize()
      dist.barrier()
    t0 = time.perf_counter()
    out = pipe(
        prompt=(args.alt_prompt if args.alt_prompt and i % 2 else args.prompt), image=image,
        height=args.height, width=args.width, num_inference_steps=args.num_inference_steps,
        true_cfg_scale=args.true_cfg_scale, negative_prompt=args.negative_prompt,
        generator=torch.Generator("cpu").manual_seed(args.seed),
    ).images[0]
    torch.accelerator.synchronize()
    if world > 1:
      dist.barrier()
    dt = time.perf_counter() - t0
    denoise_s = max(0.0, dt - phase["text"] - phase["decode"])
    if rank == 0:
      print(f"run {i}: {dt:.2f}s" + (" (includes compilation)" if i == 0 else "")
            + f"  [text {phase['text']:.2f}s, denoise {denoise_s:.2f}s, vae decode {phase['decode']:.2f}s]",
            flush=True)
    phase["text"] = phase["decode"] = 0.0

  if rank == 0:
    out.save(args.output)
    print(f"wrote {args.output}", flush=True)
  if world > 1:
    from . import tt_common
    tt_common.finalize_tpu_dist()


if __name__ == "__main__":
  main()


# Not done, and what it would take:
#
# * **Tensor parallel.** torch_tpu models are usually sharded by rebuilding
#   them against column- and row-parallel linear layers rather than by
#   sharding the diffusers module, so eight-way TP here means a rewrite of
#   QwenImage21Transformer2DModel: 32 single-stream blocks, each
#   attn.{to_q,to_k,to_v} column-parallel, attn.to_out.0 row-parallel,
#   img_mlp.{proj,gate_layer} column-parallel and img_mlp.out row-parallel,
#   every linear bias-free. Simpler than WAN's double-stream MoE, but a
#   rewrite all the same, plus a weight mapping from the diffusers
#   checkpoint.
# * **Qwen3-VL on device.** It would not fit alongside an unsharded DiT, so
#   this waits on the TP work above.
# * **Layerwise host offload** would be the other way to fit more on one
#   chip: park the blocks in pinned host memory already in the device's tiled
#   layout and DMA one in at a time (26.3 GB/s against .to()'s 7.2 for
#   bfloat16, because the layout conversion is paid once at load).
