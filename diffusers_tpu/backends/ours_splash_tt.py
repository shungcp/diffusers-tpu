"""Use this repo's Pallas splash attention kernel on torch_tpu.

Why not torch_tpu's own `splash_sdpa`: it requires the block size to divide
the sequence length, and H3's packed sequences (14,856 at 480p, 103,976 at
768p) are not multiples of 128, so no valid block exists
(`scripts/probes_aot/splash_shapes.py` reproduces this). This repo's kernel
accepts any block size by masking edge blocks in Mosaic.

On 768p/345 frames (19 steps) generic SDPA attention takes 133.8 s (~47% of
denoise) vs 72 s with this kernel under torchax.
"""

from __future__ import annotations

import functools
import math
import os

import jax


_REGISTERED: dict[tuple, object] = {}

# Block sizes are constants, not derived from shapes: registering a new op
# inside dispatch would happen under Dynamo tracing, where `jax_op`'s
# `inspect.signature(..., eval_str=True)` fails on CPython 3.14. Ops must be
# registered before compiling; dispatch only looks them up.
#
# Block sweep (`scripts/probes_aot/ours_block_sweep.py`, one chip, 768p
# seq=103976): q=2048 kv=4096 is 73.2 ms (0.52x generic SDPA); 2048/2048
# (the torchax setting) is 76.8 ms.
BQ = int(os.environ.get("DT_OURS_BQ", "2048"))
BKV = int(os.environ.get("DT_OURS_BKV", "2048"))
# Shorter sequences (e.g. the 56-token text refiner) use generic SDPA; they
# are negligible in the profile and would otherwise need their own op.
MIN_SEQ = 2048
# `DT_OURS_TRIPWIRE=1`: raise as soon as the main sequence reaches dispatch,
# reporting shapes and tracing state. Debug aid to confirm the op is used.
TRIPWIRE = os.environ.get("DT_OURS_TRIPWIRE") == "1"
QK_FP8 = os.environ.get("DT_OURS_QK_FP8") == "1"
PV_FP8 = os.environ.get("DT_OURS_PV_FP8") == "1"
# Sparse op to use, or None for dense. Set by sparse_attn_tt before each DiT call.
SPARSE_OP = None
SPARSE_SLAB_OPS = None
SPARSE_OP_SM100 = None
SPARSE_SLAB_OPS_SM100 = None
SPARSE_SEQ: int = 0
QSLAB_V = 0  # set eagerly by text_bucket_tt (bulk video rows)
TEXT_BUCKET_N: int = 0  # set by text_bucket_tt.install() when bucketing is active
VAE_SAFE_STATIC_M: float | None = None  # set by torchtpu_h3 when VAE norms are affine=False

# Populated by `install()` so cross-block Q-slab paths reuse the registered
# SplashAttention ops and BHSD RoPE rotation matrix with zero in-graph imports.
_TORCH = None
_OP = None
_OP_KV = None
_OP_KV4 = None
_OP_KV_LO = None
_OP_KV4_LO = None
_OP_KN = None
_OP_KV_KN = None
_OP_KV4_KN = None
_OP_KV_LO_KN = None
_OP_KV4_LO_KN = None
_OP_PS = None
_OP_PS_KN = None
_OP_KV_PS = None
_OP_KV4_PS = None
_OP_KV_LO_PS = None
_OP_KV4_LO_PS = None
_OP_KV_PS_KN = None
_OP_KV4_PS_KN = None
_OP_KV_LO_PS_KN = None
_OP_KV4_LO_PS_KN = None
_OP_SM100 = None
_OP_KV_SM100 = None
_OP_KV4_SM100 = None
_OP_KV_LO_SM100 = None
_OP_KV4_LO_SM100 = None
_OP_VAE = None
_OP_VAE_SM12 = None
_Q_PRESCALED: bool = False
_FIXED_M: bool = True
_ROT_TPU = None
_BHSD_MODE: str = "full"
_GET_I8_OPS = None
_GET_F8_OPS = None
_BF16_QKV_W3D_OP = None
_KV4_BKV: int = 4096


def _get_bf16_qkv_w3d_op():
  """Register and cache a BF16 ``(1, S, K) x (K, H*128) -> (1, H, S, 128)`` op."""
  global _BF16_QKV_W3D_OP
  if _BF16_QKV_W3D_OP is not None:
    return _BF16_QKV_W3D_OP
  import jax.numpy as jnp
  import torch

  def _bf16_qkv_w3d(x: jax.Array, w_t: jax.Array) -> jax.Array:
    k = int(w_t.shape[0])
    h = int(w_t.shape[1]) // 128
    w3 = w_t.reshape(k, h, 128)
    acc = jax.lax.dot_general(
        x[0], w3, (((1,), (0,)), ((), ())),
        precision=jax.lax.Precision.DEFAULT,
    )
    return jnp.swapaxes(acc, 0, 1)[None]

  op = torch.tpu.pallas.jax_op("pallas::h3_bf16_qkv_w3d_v1", _bf16_qkv_w3d)

  @op.register_fake
  def _fake_bf16_qkv_w3d(x, w_t):
    return torch.empty(
        (x.shape[0], w_t.shape[1] // 128, x.shape[1], 128),
        dtype=x.dtype, device=x.device, memory_format=torch.contiguous_format,
    )

  _BF16_QKV_W3D_OP = op
  return op


def _pinned_kv_hi() -> int:
  """High-tier runtime-KV block size registered into the ``_OP_KV4*`` slots."""
  pin = os.environ.get("DT_OURS_KV_BKV", "").strip()
  if pin:
    v = int(pin)
    if v > 0 and v != 2048:
      return v
  return 4096


def _splash_env_tag() -> str:
  """Deterministic op-name suffix for non-default splash override env vars."""
  parts = []
  for env, pfx, default in (
      ("DT_SPLASH_SM_BKV", "smb", "0"),
      ("DT_SPLASH_SM_BKVC", "smc", "0"),
      ("DT_SPLASH_SM_BQ", "smq", "0"),
      ("DT_SPLASH_HYB_BKV", "hb", "0"),
      ("DT_SPLASH_MAX_PAD", "mp", "2048"),
      ("DT_SPLASH_SM_LLO", "smllo", "base"),
      ("DT_SPLASH_COND_KVLEN", "ckv", "0"),
  ):
    val = os.environ.get(env, "").strip()
    if val and val.lower() != default:
      parts.append(f"{pfx}_{val}")
  if not parts:
    return ""
  import hashlib
  joined = "_".join(parts)
  if all(c.isalnum() or c == "_" for c in joined) and len(joined) <= 48:
    return "_" + joined
  return "_cfg" + hashlib.sha1(joined.encode("utf-8")).hexdigest()[:10]


def _lin(mod, x):
  """Applies linear module supporting standard, `TpuFastLinear`, and pretransposed weights."""
  fn = getattr(mod, "forward_local", None)
  if fn is not None:
    return fn(x)
  if getattr(mod, "_dt_pretransposed", False):
    y = _TORCH.matmul(x, mod.weight)
    return y + mod.bias if mod.bias is not None else y
  return _TORCH.nn.functional.linear(x, mod.weight, mod.bias)


def _op_for(bq: int, bkv: int, fixed_m: bool, *, pre_scaled: bool = False,
            static_m: float | None = None):
  """Register (and cache) one torch op per block-size configuration.

  `jax_op` infers the schema from `jax.Array` annotations, so the kernel is
  wrapped in a function with exactly (query, key, value); a functools.partial
  would leave csa.attention's kwarg-only `kv_len` and raise NotImplementedError.
  """
  vmem_scratch = os.environ.get("DT_SPLASH_VMEM_SCRATCH", "1") == "1"
  cost_est = os.environ.get("DT_SPLASH_COST_ESTIMATE", "1") == "1"
  par_q = os.environ.get("DT_SPLASH_PARALLEL_Q", "1") == "1"
  in_vmem_t = os.environ.get("DT_SPLASH_IN_VMEM_T", "1") == "1"
  fixed_only = os.environ.get("DT_SPLASH_FIXED_ONLY", "0").strip().lower()
  env_tag = _splash_env_tag()
  kv_hi = _pinned_kv_hi()
  key = (bq, bkv, fixed_m, QK_FP8, PV_FP8, vmem_scratch, cost_est,
         par_q, in_vmem_t, fixed_only, pre_scaled, static_m, env_tag, kv_hi)
  if key in _REGISTERED:
    return _REGISTERED[key]
  import torch
  from diffusers_tpu.kernels import splash as csa

  def fn(query: jax.Array, key: jax.Array, value: jax.Array) -> jax.Array:
    return csa.attention(
        query, key, value, scale=None, block_q=bq,
        block_kv=bkv, block_kv_compute=bkv,
        use_fixed_m=fixed_m, qk_fp8=QK_FP8, pv_fp8=PV_FP8,
        use_vmem_scratch=vmem_scratch, use_cost_estimate=cost_est,
        pre_scaled=pre_scaled, static_m=static_m,
        fixed_m_only=fixed_only, transpose_out=in_vmem_t)

  def fn_kn(query: jax.Array, key: jax.Array, value: jax.Array,
            k_norm_max: jax.Array) -> jax.Array:
    return csa.attention(
        query, key, value, scale=None, block_q=bq,
        block_kv=bkv, block_kv_compute=bkv,
        use_fixed_m=fixed_m, qk_fp8=QK_FP8, pv_fp8=PV_FP8,
        use_vmem_scratch=vmem_scratch, use_cost_estimate=cost_est,
        pre_scaled=pre_scaled, k_norm_max=k_norm_max,
        fixed_m_only=fixed_only, transpose_out=in_vmem_t)

  sm_tag = f"_sm{int(round(static_m))}" if static_m is not None else ""
  name = (f"pallas::h3_splash_q{bq}_kv{bkv}"
          + ("_fm" if fixed_m else "")
          + ("_fp8" if QK_FP8 else "")
          + ("_pv8" if PV_FP8 else "")
          + ("_vscr" if vmem_scratch else "")
          + ("_cest" if cost_est else "")
          + ("_pq" if (vmem_scratch and par_q) else "")
          + ("_vt" if in_vmem_t else "")
          + ("_ps" if pre_scaled else "")
          + sm_tag
          + (f"_fo_{fixed_only}" if (fixed_m and static_m is None and fixed_only != "0") else "")
          + (f"_sqt{os.environ.get('DT_SPLASH_SPLIT_Q_TAIL', '0')}"
             if os.environ.get("DT_SPLASH_SPLIT_Q_TAIL", "0") in ("1", "2") else "")
          + env_tag)
  op = torch.tpu.pallas.jax_op(name, fn)
  op_kn = None if static_m is not None else torch.tpu.pallas.jax_op(name + "_kn", fn_kn)

  def mk_kv(bkv_kv, last_only: bool = False):
    def fn_kv(query: jax.Array, key: jax.Array, value: jax.Array,
              kv_len: jax.Array) -> jax.Array:
      return csa.attention(
          query, key, value, scale=None, block_q=bq,
          block_kv=bkv_kv, block_kv_compute=bkv_kv,
          use_fixed_m=fixed_m, qk_fp8=QK_FP8, pv_fp8=PV_FP8, kv_len=kv_len[0],
          kv_mask_last_only=last_only,
          use_vmem_scratch=vmem_scratch, use_cost_estimate=cost_est,
          pre_scaled=pre_scaled, static_m=static_m,
          fixed_m_only=fixed_only, transpose_out=in_vmem_t)
    suffix = f"_kvlen{bkv_kv}" + ("_lo" if last_only else "")
    return torch.tpu.pallas.jax_op(name + suffix, fn_kv)

  def mk_kv_kn(bkv_kv, last_only: bool = False):
    def fn_kv_kn(query: jax.Array, key: jax.Array, value: jax.Array,
                 kv_len: jax.Array, k_norm_max: jax.Array) -> jax.Array:
      return csa.attention(
          query, key, value, scale=None, block_q=bq,
          block_kv=bkv_kv, block_kv_compute=bkv_kv,
          use_fixed_m=fixed_m, qk_fp8=QK_FP8, pv_fp8=PV_FP8, kv_len=kv_len[0],
          kv_mask_last_only=last_only,
          use_vmem_scratch=vmem_scratch, use_cost_estimate=cost_est,
          pre_scaled=pre_scaled, k_norm_max=k_norm_max,
          fixed_m_only=fixed_only, transpose_out=in_vmem_t)
    suffix = f"_kvlen{bkv_kv}" + ("_lo" if last_only else "") + "_kn"
    return torch.tpu.pallas.jax_op(name + suffix, fn_kv_kn)

  op_kv = mk_kv(2048, False)
  op_kv4 = mk_kv(kv_hi, False)
  op_kv_lo = mk_kv(2048, True)
  op_kv4_lo = mk_kv(kv_hi, True)
  op_kv_kn = None if static_m is not None else mk_kv_kn(2048, False)
  op_kv4_kn = None if static_m is not None else mk_kv_kn(kv_hi, False)
  op_kv_lo_kn = None if static_m is not None else mk_kv_kn(2048, True)
  op_kv4_lo_kn = None if static_m is not None else mk_kv_kn(kv_hi, True)
  # jax_op's default fake kernel runs a full, uncached jax.export of the
  # kernel every time Dynamo traces a call, only to read the output shape.
  # The output has the query's shape and dtype. Bitwise identical output;
  # warm run 0 -0.5 s, cold -1.0 s on Pika 480p/121 (c670).
  @op.register_fake
  def _fake(query, key, value):
    return torch.empty_like(query, memory_format=torch.contiguous_format)

  if op_kn is not None:
    op_kn.register_fake(lambda query, key, value, k_norm_max:
                        torch.empty_like(query, memory_format=torch.contiguous_format))
  for o in (op_kv, op_kv4, op_kv_lo, op_kv4_lo):
    o.register_fake(lambda query, key, value, kv_len:
                    torch.empty_like(query, memory_format=torch.contiguous_format))
  for o in (op_kv_kn, op_kv4_kn, op_kv_lo_kn, op_kv4_lo_kn):
    if o is not None:
      o.register_fake(lambda query, key, value, kv_len, k_norm_max:
                      torch.empty_like(query, memory_format=torch.contiguous_format))
  _REGISTERED[key] = op
  _REGISTERED[key + ("kn",)] = op_kn
  _REGISTERED[key + ("kv",)] = op_kv
  _REGISTERED[key + ("kv4",)] = op_kv4
  _REGISTERED[key + ("kv_lo",)] = op_kv_lo
  _REGISTERED[key + ("kv4_lo",)] = op_kv4_lo
  _REGISTERED[key + ("kv_kn",)] = op_kv_kn
  _REGISTERED[key + ("kv4_kn",)] = op_kv4_kn
  _REGISTERED[key + ("kv_lo_kn",)] = op_kv_lo_kn
  _REGISTERED[key + ("kv4_lo_kn",)] = op_kv4_lo_kn
  return op


_VAE_TRUE_LEN = {"n": None}


def _vae_op_for(static_m: float | None = None):
  """Register dedicated 1024x1024 Pallas SplashAttention ops for VAE decoder.

  Registers dense, last-block-masked `kv_len`, and full-masked `kv_len`
  variants up front (before Dynamo tracing, where `jax_op` fails on Py3.14).
  """
  bq = int(os.environ.get("DT_VAE_BLOCK_Q", "1024"))
  bkv = int(os.environ.get("DT_VAE_BLOCK_KV", "1024"))
  key = ("vae", bq, bkv, static_m)
  if key in _REGISTERED:
    return _REGISTERED[key]
  import torch
  from diffusers_tpu.kernels import splash as csa

  def fn_vae(query: jax.Array, key: jax.Array, value: jax.Array) -> jax.Array:
    return csa.attention(
        query, key, value, scale=None, block_q=bq,
        block_kv=bkv, block_kv_compute=bkv,
        use_fixed_m=True, qk_fp8=False, pv_fp8=False,
        use_vmem_scratch=True, use_cost_estimate=True,
        static_m=static_m, fixed_m_only=False, transpose_out=False)

  def _mk_kv(last_only: bool):
    def fn_vae_kv(query: jax.Array, key: jax.Array, value: jax.Array,
                  kv_len: jax.Array) -> jax.Array:
      return csa.attention(
          query, key, value, scale=None, block_q=bq,
          block_kv=bkv, block_kv_compute=bkv,
          use_fixed_m=True, qk_fp8=False, pv_fp8=False,
          kv_len=kv_len[0], kv_mask_last_only=last_only,
          use_vmem_scratch=True, use_cost_estimate=True,
          static_m=static_m, fixed_m_only=False, transpose_out=False)
    tag_kv = (f"_sm{int(round(static_m))}" if static_m is not None else "") + (
        "_kv_lo" if last_only else "_kv"
    )
    o = torch.tpu.pallas.jax_op(f"pallas::h3_vae_splash_q{bq}_kv{bkv}{tag_kv}", fn_vae_kv)
    o.register_fake(lambda query, key, value, kv_len:
                    torch.empty_like(query, memory_format=torch.contiguous_format))
    return o

  tag = f"_sm{int(round(static_m))}" if static_m is not None else ""
  op = torch.tpu.pallas.jax_op(f"pallas::h3_vae_splash_q{bq}_kv{bkv}{tag}", fn_vae)
  op.register_fake(lambda query, key, value:
                   torch.empty_like(query, memory_format=torch.contiguous_format))
  _REGISTERED[key] = op
  _REGISTERED[key + ("kv_lo",)] = _mk_kv(True)
  _REGISTERED[key + ("kv",)] = _mk_kv(False)
  return op


def prepare_dit_blocks(transformer, *, aot_group: int = 1, fixed_m: bool = True,
                       verbose=print):
  """Analyze RMSNorm weights for proven static_m and fold 1/sqrt(D)*log2(e) into norm_q.

  Must run after weights are loaded and before `AotBlocks.install()` / offload
  staging. Assigns `static_m=100.0` uniformly per AOT group so `AotBlocks`
  compiles at most two graphs (all-safe groups vs hybrid groups).
  """
  import math
  import torch

  blocks = getattr(transformer, "transformer_blocks", None)
  if not blocks:
    return
  want_static_m = (
      fixed_m and not PV_FP8
      and os.environ.get("DT_TT_STATIC_M", "1") == "1"
  )
  want_fold_q = os.environ.get("DT_TT_FOLD_Q_SCALE", "1") == "1"
  LOG2_E = 1.4426950408889634
  infl = 1.163 if QK_FP8 else 1.03

  safe_flags = []
  for b in blocks:
    attn = getattr(b, "attn", None)
    nq = getattr(attn, "norm_q", None)
    nk = getattr(attn, "norm_k", None)
    wq = getattr(nq, "weight", None)
    wk = getattr(nk, "weight", None)
    if (want_static_m and wq is not None and wk is not None
        and wq.ndim == 1 and wq.numel() == 128 and wk.numel() == 128
        and not getattr(attn, "_dt_q_prescaled", False)):
      with torch.no_grad():
        aq = wq.detach().float().abs().cpu()
        ak = wk.detach().float().abs().cpu()
        half = 48
        q_rot = torch.maximum(aq[:half], aq[half:2 * half])
        k_rot = torch.maximum(ak[:half], ak[half:2 * half])
        m_blk = float(torch.maximum(
            (q_rot * k_rot).max(), (aq[2 * half:] * ak[2 * half:]).max()
        ).item())
        b_safe = infl * math.sqrt(128.0) * LOG2_E * m_blk
        safe_flags.append(b_safe <= 100.0)
    else:
      safe_flags.append(False)

  per_blk_sm = os.environ.get("DT_TT_PER_BLOCK_STATIC_M", "0") == "1"
  g = 1 if per_blk_sm else max(1, int(aot_group))
  n_static = 0
  for start in range(0, len(blocks), g):
    end = min(len(blocks), start + g)
    grp_safe = all(safe_flags[start:end])
    for i in range(start, end):
      blocks[i].attn._dt_static_m = 100.0 if grp_safe else None
      if grp_safe:
        n_static += 1

  n_folded = 0
  if want_fold_q:
    q_factor = LOG2_E / math.sqrt(128.0)
    with torch.no_grad():
      for b in blocks:
        attn = getattr(b, "attn", None)
        nq = getattr(attn, "norm_q", None)
        wq = getattr(nq, "weight", None)
        if (wq is not None and wq.ndim == 1 and wq.numel() == 128
            and not getattr(attn, "_dt_q_prescaled", False)):
          wq.mul_(q_factor)
          attn._dt_q_prescaled = True
          n_folded += 1
  global _Q_PRESCALED
  _Q_PRESCALED = (n_folded == len(blocks) and n_folded > 0)
  verbose(f"  [ours] DiT prep: {n_static}/{len(blocks)} blocks proven static_m=100.0 "
          f"(group={g}), {n_folded}/{len(blocks)} norm_q pre-scaled", flush=True)


def _weighted_qslab_cuts(S: int, v_len: int, k: int, weights: tuple[float, ...], al: int):
  """`al`-aligned weighted Q-slab cuts keeping slabs `0..k-2` inside `v_len`."""
  if S < k * al or v_len < k * al or len(weights) < k:
    return None
  w_sum = float(sum(weights[:k]))
  if w_sum <= 0.0:
    return None
  pts = [0]
  acc = 0
  for i in range(k - 1):
    rem_leading = (k - 1) - i
    max_bulk = v_len - acc - (rem_leading - 1) * al
    max_seq = S - acc - al
    max_here = (min(max_bulk, max_seq) // al) * al
    if max_here < al:
      return None
    raw = int(round((S * float(weights[i]) / w_sum) / al)) * al
    sz = max(al, min(raw, max_here))
    acc += sz
    pts.append(acc)
  pts.append(S)
  return pts


def qslab_cuts(S: int, *, require_qslab_env: bool = True):
  """Row cuts matching `text_bucket_tt`'s K-slab pipeline, or None.

  Supports `DT_QSLAB_SCHEDULE=flat` (default) as well as `ramp` (weights
  `2..k+1`), `front`, and `taper`. When `QSLAB_V == 0` (e.g. ref2va), falls
  back to `v_len = S` so Q-slab overlap works on both T2VA and REF2VA.
  """
  if require_qslab_env and os.environ.get("DT_QSLAB_ATTN") != "1":
    return None
  k = int(os.environ.get("DT_POST_ATTN_SLABS", "2"))
  if k <= 2:
    return None
  v_len = QSLAB_V if QSLAB_V > 0 else S
  al = int(os.environ.get("DT_POST_ATTN_ALIGN", "4096"))
  if S < k * al or v_len < k * al:
    return None
  sched = os.environ.get("DT_QSLAB_SCHEDULE", "flat").strip().lower()
  if sched == "ramp":
    pts = _weighted_qslab_cuts(S, v_len, k, tuple(float(2 + i) for i in range(k)), al)
    if pts is not None:
      return pts
  elif sched == "front":
    pts = _weighted_qslab_cuts(
        S, v_len, k, tuple(float(i + 1 if i < k - 1 else k + 2) for i in range(k)), al)
    if pts is not None:
      return pts
  elif sched == "taper":
    pts = _weighted_qslab_cuts(
        S, v_len, k,
        tuple(float(3 + min(i, k - 1 - i) if i < k - 1 else 2) for i in range(k)), al)
    if pts is not None:
      return pts
  elif sched == "tail8k":
    tail_target = max(al, int(os.environ.get("DT_QSLAB_TAIL", "8192")))
    tail_sz = max(al, ((tail_target + al - 1) // al) * al)
    prefix = S - tail_sz
    if prefix >= (k - 1) * al and prefix <= v_len:
      base = ((prefix // (k - 1)) // al) * al
      rem = (prefix - base * (k - 1)) // al
      pts = [0]
      acc = 0
      for i in range(k - 1):
        acc += base + (al if i < rem else 0)
        pts.append(acc)
      pts.append(S)
      return pts
  elif sched == "arch":
    arch_w = (14.0, 18.0, 20.0, 22.0, 20.0, 8.0) if k == 6 else tuple(
        float(2 + min(i, k - 2 - i) if i < k - 1 else 1) for i in range(k))
    pts = _weighted_qslab_cuts(S, v_len, k, arch_w, al)
    if pts is not None:
      return pts
  step = max(al, ((v_len // k) // al) * al)
  if (k - 1) * step >= S:
    return None
  return [i * step for i in range(k)] + [S]


_qslab_cuts = qslab_cuts


def apply_bhsd_rope(x, cos, sin):
  """Applies MiniMax-H3 RoPE to one `(B, H, S, D)` tensor."""
  rotary_dim = cos.shape[-1]
  if _BHSD_MODE == "full" and _ROT_TPU is not None and x.shape[-1] == 128:
    if rotary_dim == 128:
      cs = cos if cos.ndim == 4 else cos[None, None, :, :]
      sn = sin if sin.ndim == 4 else sin[None, None, :, :]
      return x * cs.to(x.dtype) + (x @ _ROT_TPU) * sn.to(x.dtype)
    if rotary_dim == 96:
      cos128 = _TORCH.nn.functional.pad(cos.to(x.dtype), (0, 32), value=1.0)[None, None, :, :]
      sin128 = _TORCH.nn.functional.pad(sin.to(x.dtype), (0, 32), value=0.0)[None, None, :, :]
      return x * cos128 + (x @ _ROT_TPU) * sin128
  cos_b = cos.to(x.dtype)[None, None, :, :]
  sin_b = sin.to(x.dtype)[None, None, :, :]
  xr, xp = x[..., :rotary_dim], x[..., rotary_dim:]
  x1, x2 = xr.chunk(2, dim=-1)
  return _TORCH.cat((xr * cos_b + _TORCH.cat((-x2, x1), dim=-1) * sin_b, xp), dim=-1)


def run_q_slabs(q_slabs, key, value, attn_mask, bounds, *,
                static_m: float | None = None, pre_scaled: bool = False):
  """Runs registered SplashAttention (dense or per-slab sparse) over pre-split Q slabs."""
  kvmask = (attn_mask is not None and attn_mask.numel() == 1
            and not attn_mask.dtype.is_floating_point)
  S_tot = key.shape[-2]
  use_sm = static_m is not None and _FIXED_M and pre_scaled and _OP_SM100 is not None
  sp_slabs = (SPARSE_SLAB_OPS_SM100 if (use_sm and SPARSE_SLAB_OPS_SM100 is not None)
              else SPARSE_SLAB_OPS)
  use_sparse = (sp_slabs is not None and S_tot == SPARSE_SEQ
                and len(sp_slabs) == len(q_slabs))
  if kvmask:
    kv = attn_mask.reshape(1).to(_TORCH.int32)
    pos = _TORCH.arange(S_tot, device=key.device)
    keep = (pos < kv)[None, None, :, None]
    zero = _TORCH.zeros((), dtype=key.dtype, device=key.device)
    key = _TORCH.where(keep, key, zero)
    if _FIXED_M and not use_sm:
      mean = (key.float().sum(dim=-2, keepdim=True) / kv.float()).to(key.dtype)
      key = _TORCH.where(keep, key - mean, zero)
    value = _TORCH.where(keep, value, zero)
    okv = _select_kv_op(S_tot, use_sm=use_sm, pre_scaled=pre_scaled)
    ops = tuple(s if s is not None else okv for s in sp_slabs) if use_sparse else None
    k_norm = (key.float().square().sum(dim=-1).sqrt().amax(dim=(0, 2))
              if (_FIXED_M and not use_sm
                  and os.environ.get("DT_SPLASH_HOIST_KNORM", "1") == "1")
              else None)
    return [
        _call_slab_op(
            ops[i] if ops is not None else okv,
            _TORCH.where(keep[:, :, lo:hi, :], q_s, zero), key, value, kv, k_norm)
        .transpose(1, 2).flatten(2, 3).type_as(q_s)
        for i, (q_s, (lo, hi)) in enumerate(zip(q_slabs, bounds))
    ]
  if _FIXED_M and not use_sm:
    key = key - key.mean(dim=-2, keepdim=True)
  base_op = (_OP_SM100 if use_sm else (_OP_PS if (pre_scaled and _OP_PS is not None) else _OP))
  ops = tuple(s if s is not None else base_op for s in sp_slabs) if use_sparse else None
  k_norm = (key.float().square().sum(dim=-1).sqrt().amax(dim=(0, 2))
            if (_FIXED_M and not use_sm
                and os.environ.get("DT_SPLASH_HOIST_KNORM", "1") == "1")
            else None)
  outs = []
  for i, q_s in enumerate(q_slabs):
    fn = ops[i] if ops is not None else base_op
    o = _call_slab_op(fn, q_s, key, value, None, k_norm)
    outs.append(o.transpose(1, 2).flatten(2, 3).type_as(q_s))
  return outs


def _call_slab_op(fn, qi, key, value, kv, k_norm):
  if k_norm is not None:
    if kv is not None:
      if fn is _OP_KV4_LO_PS and _OP_KV4_LO_PS_KN is not None:
        return _OP_KV4_LO_PS_KN(qi, key, value, kv, k_norm)
      if fn is _OP_KV_LO_PS and _OP_KV_LO_PS_KN is not None:
        return _OP_KV_LO_PS_KN(qi, key, value, kv, k_norm)
      if fn is _OP_KV4_PS and _OP_KV4_PS_KN is not None:
        return _OP_KV4_PS_KN(qi, key, value, kv, k_norm)
      if fn is _OP_KV_PS and _OP_KV_PS_KN is not None:
        return _OP_KV_PS_KN(qi, key, value, kv, k_norm)
      if fn is _OP_KV4_LO and _OP_KV4_LO_KN is not None:
        return _OP_KV4_LO_KN(qi, key, value, kv, k_norm)
      if fn is _OP_KV_LO and _OP_KV_LO_KN is not None:
        return _OP_KV_LO_KN(qi, key, value, kv, k_norm)
      if fn is _OP_KV4 and _OP_KV4_KN is not None:
        return _OP_KV4_KN(qi, key, value, kv, k_norm)
      if fn is _OP_KV and _OP_KV_KN is not None:
        return _OP_KV_KN(qi, key, value, kv, k_norm)
    else:
      if fn is _OP_PS and _OP_PS_KN is not None:
        return _OP_PS_KN(qi, key, value, k_norm)
      if fn is _OP and _OP_KN is not None:
        return _OP_KN(qi, key, value, k_norm)
  return fn(qi, key, value, kv) if kv is not None else fn(qi, key, value)


def run_qslab_item(pkg, idx: int):
  """Execute one Q-slab attention call from a lazy package, returning `(B, L_i, H*D)`."""
  if len(pkg) == 9:
    _, q_src, key, value, kv, op_fn, cuts, q_dtype, k_norm = pkg
  else:
    _, q_src, key, value, kv, op_fn, cuts, q_dtype = pkg
    k_norm = None
  qi = q_src[idx] if isinstance(q_src, list) else q_src[:, :, cuts[idx]:cuts[idx + 1]]
  fn = op_fn[idx] if isinstance(op_fn, (list, tuple)) else op_fn
  o = _call_slab_op(fn, qi, key, value, kv, k_norm)
  return o.transpose(1, 2).flatten(2, 3).to(q_dtype)


def run_qslab_item_bhsd(pkg, idx: int):
  """Execute one Q-slab attention call returning `(B, H_loc, L_i, D)` in `q_dtype`."""
  if len(pkg) == 9:
    _, q_src, key, value, kv, op_fn, cuts, q_dtype, k_norm = pkg
  else:
    _, q_src, key, value, kv, op_fn, cuts, q_dtype = pkg
    k_norm = None
  qi = q_src[idx] if isinstance(q_src, list) else q_src[:, :, cuts[idx]:cuts[idx + 1]]
  fn = op_fn[idx] if isinstance(op_fn, (list, tuple)) else op_fn
  o = _call_slab_op(fn, qi, key, value, kv, k_norm)
  return o.to(q_dtype)


def ulysses_prepare_qkv(attn, norm_slabs, rotary_emb, attention_mask, sp: int, group_name: str):
  """Local QKV + norm + RoPE with 3 separate async A2As/slab (V, K, Q order).

  Each ``norm_slabs[i]`` is ``(1, l_i, C)`` (rank ``r``'s slice of global slab
  ``i`` of length ``L_i = sp * l_i``). ``rotary_emb`` holds the rank-local
  ``(cos_loc, sin_loc)`` concatenated in the same slab order. Waits ``V`` and
  ``K`` A2As to assemble global ``(1, h_loc, S_tot, D)`` while leaving ``Q``
  A2As in flight (waited lazily per slab in :func:`run_ulysses_qslab_bhsd`).
  """
  torch = _TORCH
  _a2a_fn = torch.ops._c10d_functional.all_to_all_single
  _wait = torch.ops._c10d_functional.wait_tensor
  k_n = len(norm_slabs)
  h_tot = attn.heads
  h_loc = h_tot // sp
  d = getattr(attn, "head_dim", 128)
  _sp = [1] * sp
  dev = norm_slabs[0].device
  q_dtype = norm_slabs[0].dtype
  l_cuts = [0]
  for xi in norm_slabs:
    l_cuts.append(l_cuts[-1] + xi.shape[1])
  g_cuts = [c * sp for c in l_cuts]
  S_tot = g_cuts[-1]

  kvmask = (attention_mask is not None and attention_mask.numel() == 1
            and not attention_mask.dtype.is_floating_point)

  cos128 = sin128 = cos_b = sin_b = None
  use_full_rope = False
  rotary_dim = 0
  if rotary_emb is not None:
    cos, sin = rotary_emb
    rotary_dim = cos.shape[-1]
    if _BHSD_MODE == "full" and _ROT_TPU is not None and d == 128 and rotary_dim == 128:
      use_full_rope = True
      cos128 = cos if cos.ndim == 4 else cos[None, None, :, :]
      sin128 = sin if sin.ndim == 4 else sin[None, None, :, :]
    elif _BHSD_MODE == "full" and _ROT_TPU is not None and d == 128 and rotary_dim == 96:
      use_full_rope = True
      cos128 = torch.nn.functional.pad(cos.to(q_dtype), (0, 32), value=1.0)[None, None, :, :]
      sin128 = torch.nn.functional.pad(sin.to(q_dtype), (0, 32), value=0.0)[None, None, :, :]
    else:
      cos_b = cos.to(q_dtype)[None, None, :, :]
      sin_b = sin.to(q_dtype)[None, None, :, :]

  norm_mode = os.environ.get("DT_TT_ULY_NORM", "pre_bhsd").strip().lower()
  defer_raw = os.environ.get("DT_TT_ULY_DEFER_Q", "").strip().lower()
  d_idxs = []
  if k_n >= 2 and defer_raw and defer_raw != "none":
    if defer_raw == "last":
      d_idxs = [k_n - 1]
    elif defer_raw == "rest":
      d_idxs = list(range(1, k_n))
    elif defer_raw == "rest0":
      d_idxs = list(range(0, k_n - 1))
    else:
      for tok in defer_raw.split(","):
        ts = tok.strip()
        if ts:
          di = int(ts) % k_n
          if di not in d_idxs:
            d_idxs.append(di)

  use_sq = False
  qdt = None
  if (not attn.fused_projections
      and dev.type != "cpu"
      and os.environ.get("DT_TT_QKV_SINGLE_QUANT", "1") == "1"):
    wqt0 = getattr(attn.to_q, "weight_q_t", None)
    if wqt0 is not None and wqt0.dtype in (torch.int8, torch.float8_e4m3fn):
      qdt = wqt0.dtype
      use_sq = all(
          getattr(getattr(attn, nm, None), "weight_q_t", None) is not None
          and getattr(attn, nm).weight_q_t.dtype == qdt
          and (qdt == torch.int8
               or getattr(getattr(attn, nm), "_fp8_mode", "w8a8") == "w8a8")
          for nm in ("to_q", "to_k", "to_v")
      )
  ns_op = None
  if (use_sq and qdt == torch.int8
      and getattr(attn.to_q, "_int8", False)
      and getattr(attn.to_k, "_int8", False)
      and attn.to_q.bias is None and attn.to_k.bias is None
      and q_dtype == torch.bfloat16
      and getattr(attn.norm_q, "bias", None) is None
      and getattr(attn.norm_k, "bias", None) is None
      and _GET_I8_OPS is not None):
    _i8_ops = _GET_I8_OPS()
    if _i8_ops is not None and len(_i8_ops) >= 4:
      ns_op = _i8_ops[3]
  if ns_op is not None:
    wq_t = attn.to_q.weight_q_t
    wk_t = attn.to_k.weight_q_t
    wsq = (attn.to_q.weight_scale if attn.to_q.weight_scale.ndim == 2
           else attn.to_q.weight_scale.unsqueeze(0))
    wsk = (attn.to_k.weight_scale if attn.to_k.weight_scale.ndim == 2
           else attn.to_k.weight_scale.unsqueeze(0))

  def _local_qk(tx, norm_fn, l_i, a, b):
    if norm_mode == "pre_bshd" and (rotary_emb is None or use_full_rope):
      t = norm_fn(tx.reshape(l_i, h_tot, d))
      if rotary_emb is not None:
        cs = cos128[0, 0, a:b, :].unsqueeze(1)
        sn = sin128[0, 0, a:b, :].unsqueeze(1)
        t = t * cs + (t @ _ROT_TPU) * sn
      return t.transpose(0, 1).contiguous().view(sp, h_loc, l_i, d)
    t = norm_fn(tx.reshape(1, l_i, h_tot, d).transpose(1, 2))
    if rotary_emb is not None:
      if use_full_rope:
        cs, sn = cos128[:, :, a:b, :], sin128[:, :, a:b, :]
        t = t * cs + (t @ _ROT_TPU) * sn
      else:
        cs, sn = cos_b[:, :, a:b, :], sin_b[:, :, a:b, :]
        tr, tp = t[..., :rotary_dim], t[..., rotary_dim:]
        t1, t2 = tr.chunk(2, dim=-1)
        t = torch.cat((tr * cs + torch.cat((-t2, t1), dim=-1) * sn, tp), dim=-1)
    return t.reshape(sp, h_loc, l_i, d).contiguous()

  _opt_bar = getattr(getattr(torch.ops, "tpu", None), "_optimization_barrier", None)
  s0_bar = (os.environ.get("DT_TT_ULY_S0_BAR", "0").strip()
            if (k_n >= 2 and _opt_bar is not None and not attn.fused_projections) else "0")
  _tw = lambda x: x[1] if isinstance(x, tuple) else _wait(x)

  def _emit_v(idx, v_send):
    if s0_bar in ("1", "2") and idx > 0:
      p = idx - 1
      if p not in d_idxs:
        vp, kp, qp, v_send = _opt_bar([_tw(v_reqs[p]), _tw(k_reqs[p]), _tw(q_items[p]), v_send])
        q_items[p] = ("done", qp)
      else:
        vp, kp, v_send = _opt_bar([_tw(v_reqs[p]), _tw(k_reqs[p]), v_send])
      v_reqs[p], k_reqs[p] = ("done", vp), ("done", kp)
    v_reqs.append(_a2a_fn(v_send, _sp, _sp, group_name))

  v_reqs, k_reqs, q_items = [], [], []
  for idx, xi in enumerate(norm_slabs):
    _vf = (s0_bar == "2") or (s0_bar == "1" and idx > 0)
    a, b = l_cuts[idx], l_cuts[idx + 1]
    l_i = b - a
    if attn.fused_projections:
      qx, kx, vx = attn.to_qkv(xi).chunk(3, dim=-1)
      v_send = vx.reshape(l_i, h_tot, d).transpose(0, 1).contiguous().view(sp, h_loc, l_i, d)
      v_reqs.append(_a2a_fn(v_send, _sp, _sp, group_name))
      k_reqs.append(_a2a_fn(_local_qk(kx, attn.norm_k, l_i, a, b), _sp, _sp, group_name))
      q_send = _local_qk(qx, attn.norm_q, l_i, a, b)
    elif use_sq:
      x32 = xi.float()
      rmax = x32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
      if qdt == torch.int8:
        sx = rmax / 127.0
        q_in = (x32 * (127.0 / rmax)).round().clamp(-127.0, 127.0).to(torch.int8)
      else:
        sx = rmax / 448.0
        q_in = (x32 * (448.0 / rmax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
      vx = attn.to_v.forward_preq(q_in, sx, out_dtype=q_dtype)
      v_send = vx.reshape(l_i, h_tot, d).transpose(0, 1).contiguous().view(sp, h_loc, l_i, d)
      if _vf:
        v_send, q_in = _opt_bar([v_send, q_in])
      _emit_v(idx, v_send)
      kx = (ns_op(q_in, wk_t, wsk) if ns_op is not None
            else attn.to_k.forward_preq(q_in, sx, out_dtype=q_dtype))
      k_send = _local_qk(kx, attn.norm_k, l_i, a, b)
      if not _vf:
        k_reqs.append(_a2a_fn(k_send, _sp, _sp, group_name))
      qx = (ns_op(q_in, wq_t, wsq) if ns_op is not None
            else attn.to_q.forward_preq(q_in, sx, out_dtype=q_dtype))
      q_send = _local_qk(qx, attn.norm_q, l_i, a, b)
    else:
      vx = attn.to_v(xi)
      v_send = vx.reshape(l_i, h_tot, d).transpose(0, 1).contiguous().view(sp, h_loc, l_i, d)
      if _vf:
        v_send, xi = _opt_bar([v_send, xi])
      _emit_v(idx, v_send)
      kx = attn.to_k(xi)
      k_send = _local_qk(kx, attn.norm_k, l_i, a, b)
      if not _vf:
        k_reqs.append(_a2a_fn(k_send, _sp, _sp, group_name))
      qx = attn.to_q(xi)
      q_send = _local_qk(qx, attn.norm_q, l_i, a, b)
    if _vf:
      if idx == 0 and 0 not in d_idxs:
        vi, k_send, q_send = _opt_bar([_tw(v_reqs[idx]), k_send, q_send])
      else:
        vi, k_send = _opt_bar([_tw(v_reqs[idx]), k_send])
      v_reqs[idx] = ("done", vi)
      k_reqs.append(_a2a_fn(k_send, _sp, _sp, group_name))
    if idx in d_idxs:
      q_items.append(q_send)
    else:
      q_items.append(_a2a_fn(q_send, _sp, _sp, group_name))

  vs = [
      _tw(v_reqs[i]).permute(1, 0, 2, 3).reshape(1, h_loc, g_cuts[i + 1] - g_cuts[i], d)
      for i in range(k_n)
  ]
  ks = [
      _tw(k_reqs[i]).permute(1, 0, 2, 3).reshape(1, h_loc, g_cuts[i + 1] - g_cuts[i], d)
      for i in range(k_n)
  ]

  _pre_scaled = getattr(attn, "_dt_q_prescaled", False)
  _static_m = getattr(attn, "_dt_static_m", None)
  use_sm = (_static_m is not None and _FIXED_M and _pre_scaled and _OP_SM100 is not None)
  keep_last = keep_tail = None
  t_start = 0
  hoist_kn = (_FIXED_M and not use_sm
              and os.environ.get("DT_SPLASH_HOIST_KNORM", "1") == "1")
  if kvmask:
    kv = attention_mask.reshape(1).to(torch.int32)
    a_last, b_last = g_cuts[-2], g_cuts[-1]
    z = torch.zeros((), dtype=ks[0].dtype, device=dev)
    fast_mask = (os.environ.get("DT_TT_ULY_FAST_MASK", "0") == "1"
                 and not PV_FP8
                 and (not (_FIXED_M and not use_sm)
                      or (hoist_kn and 0 < TEXT_BUCKET_N < S_tot)))
    if fast_mask:
      # splash.py sets pos >= kv to DEFAULT_MASK_VALUE (-0.7*FLT_MAX), so exp2 -> 0
      # and finite padded K/V contribute 0; mask only the tail for k_sum/k_norm.
      key = ks[0] if k_n == 1 else torch.cat(ks, dim=2)
      if _FIXED_M and not use_sm:
        t_start = S_tot - TEXT_BUCKET_N
        keep_tail = (torch.arange(t_start, S_tot, device=dev) < kv)[None, None, :, None]
        k_sum = (key[:, :, :t_start, :].float().sum(dim=-2, keepdim=True)
                 + torch.where(keep_tail, key[:, :, t_start:, :], z).float().sum(dim=-2, keepdim=True))
        key = key - (k_sum / kv.float()).to(key.dtype)
        keep_last = (torch.arange(a_last, b_last, device=dev) < kv)[None, None, :, None]
    else:
      keep_last = (torch.arange(a_last, b_last, device=dev) < kv)[None, None, :, None]
      ks[-1] = torch.where(keep_last, ks[-1], z)
      vs[-1] = torch.where(keep_last, vs[-1], z)
      if _FIXED_M and not use_sm:
        k_sum = ks[0].float().sum(dim=-2, keepdim=True)
        for ki in ks[1:]:
          k_sum = k_sum + ki.float().sum(dim=-2, keepdim=True)
        mean = (k_sum / kv.float()).to(ks[0].dtype)
        ks_c = [ki - mean for ki in ks[:-1]] + [torch.where(keep_last, ks[-1] - mean, z)]
        key = ks_c[0] if k_n == 1 else torch.cat(ks_c, dim=2)
      else:
        key = ks[0] if k_n == 1 else torch.cat(ks, dim=2)
    value = vs[0] if k_n == 1 else torch.cat(vs, dim=2)
    okv = _select_kv_op(S_tot, use_sm=use_sm, pre_scaled=_pre_scaled)
  else:
    kv = None
    key = ks[0] if k_n == 1 else torch.cat(ks, dim=2)
    if _FIXED_M and not use_sm:
      key = key - key.mean(dim=-2, keepdim=True)
    value = vs[0] if k_n == 1 else torch.cat(vs, dim=2)
    okv = _OP_SM100 if use_sm else (_OP_PS if _pre_scaled else _OP)

  if d_idxs:
    _opt_bar = getattr(getattr(torch.ops, "tpu", None), "_optimization_barrier", None)
    if _opt_bar is not None:
      _packed = _opt_bar([key, value] + [q_items[di] for di in d_idxs])
      key, value = _packed[0], _packed[1]
      for dj, di in enumerate(d_idxs):
        q_items[di] = _a2a_fn(_packed[2 + dj], _sp, _sp, group_name)
    else:
      for di in d_idxs:
        q_items[di] = _a2a_fn(q_items[di], _sp, _sp, group_name)

  if hoist_kn and keep_tail is not None:
    kn_h = key[:, :, :t_start, :].float().square().sum(dim=-1).amax(dim=(0, 2))
    kn_t = torch.where(keep_tail, key[:, :, t_start:, :], z).float().square().sum(dim=-1).amax(dim=(0, 2))
    k_norm = torch.maximum(kn_h, kn_t).sqrt()
  elif hoist_kn:
    k_norm = key.float().square().sum(dim=-1).sqrt().amax(dim=(0, 2))
  else:
    k_norm = None
  order = [i for i in range(k_n) if i not in d_idxs] + [i for i in range(k_n) if i in d_idxs]
  return (q_items, key, value, kv, okv, g_cuts, q_dtype, k_norm, keep_last, h_loc, d, order)


def run_ulysses_qslab_bhsd(pkg, idx: int, k_norm_override=None):
  """Wait slab ``idx``'s Q A2A and run SplashAttention -> ``(1, h_loc, L_i, D)``."""
  torch = _TORCH
  q_items, key, value, kv, okv, g_cuts, q_dtype, k_norm, keep_last, h_loc, d, _ = pkg
  L_i = g_cuts[idx + 1] - g_cuts[idx]
  qi_it = q_items[idx]
  q_recv = qi_it[1] if isinstance(qi_it, tuple) else torch.ops._c10d_functional.wait_tensor(qi_it)
  qi = q_recv.permute(1, 0, 2, 3).reshape(1, h_loc, L_i, d)
  if keep_last is not None and idx == len(q_items) - 1:
    qi = torch.where(keep_last, qi, torch.zeros((), dtype=qi.dtype, device=qi.device))
  o = _call_slab_op(okv, qi, key, value, kv, k_norm if k_norm_override is None else k_norm_override)
  return o.to(q_dtype)


def _use_kv_last_only(seq: int, bkv: int) -> bool:
  """True when runtime KV padding is guaranteed to sit solely inside the final KV block."""
  if os.environ.get("DT_SPLASH_KV_MASK_LAST_ONLY", "1") != "1":
    return False
  n = TEXT_BUCKET_N
  if n <= 0 or seq <= 0 or bkv <= 0:
    return False
  r = seq % bkv
  last_block_len = r if r else bkv
  return last_block_len >= n


def _select_kv_op(seq: int, *, use_sm: bool, pre_scaled: bool):
  """Selects the runtime-KV op (2048 vs ``_KV4_BKV``, last-block-only vs general)."""
  bkv = kv_bkv(seq)
  if bkv != 2048 and bkv != _KV4_BKV:
    raise ValueError(
        f"DT_OURS_KV_BKV={bkv} was not registered at install() "
        f"(registered: 2048, {_KV4_BKV})"
    )
  lo = _use_kv_last_only(seq, bkv)
  if use_sm:
    if bkv == _KV4_BKV:
      return _OP_KV4_LO_SM100 if (lo and _OP_KV4_LO_SM100 is not None) else _OP_KV4_SM100
    return _OP_KV_LO_SM100 if (lo and _OP_KV_LO_SM100 is not None) else _OP_KV_SM100
  if pre_scaled and _OP_KV_PS is not None:
    if bkv == _KV4_BKV:
      return _OP_KV4_LO_PS if (lo and _OP_KV4_LO_PS is not None) else _OP_KV4_PS
    return _OP_KV_LO_PS if (lo and _OP_KV_LO_PS is not None) else _OP_KV_PS
  if bkv == _KV4_BKV:
    return _OP_KV4_LO if (lo and _OP_KV4_LO is not None) else _OP_KV4
  return _OP_KV_LO if (lo and _OP_KV_LO is not None) else _OP_KV


def kv_bkv(seq: int) -> int:
  """Kv block for the runtime-length kernel at `seq` keys (see `_op_for`)."""
  pin = os.environ.get("DT_OURS_KV_BKV")
  if pin:
    return int(pin)
  # v7x (v7x-8 / v7x-16): 4096 was faster than 2048 at all 21 lengths swept
  # (5-7.6%), with no slow remainders; the rule below is from v6e-8.
  from diffusers_tpu.backends.tt_common import is_v7x_topology
  if is_v7x_topology():
    return 4096
  r = seq % 4096
  return 4096 if 0 < r <= 2560 else 2048


def install(verbose=print, fixed_m: bool = True) -> bool:
  """Route diffusers' attention dispatch to this kernel."""
  import torch
  from diffusers.models import attention_dispatch

  try:
    vmem_scratch = os.environ.get("DT_SPLASH_VMEM_SCRATCH", "1") == "1"
    cost_est = os.environ.get("DT_SPLASH_COST_ESTIMATE", "1") == "1"
    par_q = os.environ.get("DT_SPLASH_PARALLEL_Q", "1") == "1"
    in_vmem_t = os.environ.get("DT_SPLASH_IN_VMEM_T", "1") == "1"
    fixed_only = os.environ.get("DT_SPLASH_FIXED_ONLY", "0").strip().lower()
    env_tag = _splash_env_tag()
    kv_hi = _pinned_kv_hi()
    op = _op_for(BQ, BKV, fixed_m)   # the only config used; register before compiling
    base_key = (BQ, BKV, fixed_m, QK_FP8, PV_FP8, vmem_scratch, cost_est,
                par_q, in_vmem_t, fixed_only, False, None, env_tag, kv_hi)
    op_kn = _REGISTERED[base_key + ("kn",)]
    op_kv = _REGISTERED[base_key + ("kv",)]
    op_kv4 = _REGISTERED[base_key + ("kv4",)]
    op_kv_lo = _REGISTERED[base_key + ("kv_lo",)]
    op_kv4_lo = _REGISTERED[base_key + ("kv4_lo",)]
    op_kv_kn = _REGISTERED[base_key + ("kv_kn",)]
    op_kv4_kn = _REGISTERED[base_key + ("kv4_kn",)]
    op_kv_lo_kn = _REGISTERED[base_key + ("kv_lo_kn",)]
    op_kv4_lo_kn = _REGISTERED[base_key + ("kv4_lo_kn",)]
    op_ps = _op_for(BQ, BKV, fixed_m, pre_scaled=True)
    ps_key = (BQ, BKV, fixed_m, QK_FP8, PV_FP8, vmem_scratch, cost_est,
              par_q, in_vmem_t, fixed_only, True, None, env_tag, kv_hi)
    op_ps_kn = _REGISTERED[ps_key + ("kn",)]
    op_kv_ps = _REGISTERED[ps_key + ("kv",)]
    op_kv4_ps = _REGISTERED[ps_key + ("kv4",)]
    op_kv_lo_ps = _REGISTERED[ps_key + ("kv_lo",)]
    op_kv4_lo_ps = _REGISTERED[ps_key + ("kv4_lo",)]
    op_kv_ps_kn = _REGISTERED[ps_key + ("kv_kn",)]
    op_kv4_ps_kn = _REGISTERED[ps_key + ("kv4_kn",)]
    op_kv_lo_ps_kn = _REGISTERED[ps_key + ("kv_lo_kn",)]
    op_kv4_lo_ps_kn = _REGISTERED[ps_key + ("kv4_lo_kn",)]
    op_sm100 = op_kv_sm100 = op_kv4_sm100 = op_kv_lo_sm100 = op_kv4_lo_sm100 = None
    if fixed_m and not PV_FP8:
      op_sm100 = _op_for(BQ, BKV, True, pre_scaled=True, static_m=100.0)
      sm_key = (BQ, BKV, True, QK_FP8, PV_FP8, vmem_scratch, cost_est,
                par_q, in_vmem_t, fixed_only, True, 100.0, env_tag, kv_hi)
      op_kv_sm100 = _REGISTERED[sm_key + ("kv",)]
      op_kv4_sm100 = _REGISTERED[sm_key + ("kv4",)]
      op_kv_lo_sm100 = _REGISTERED[sm_key + ("kv_lo",)]
      op_kv4_lo_sm100 = _REGISTERED[sm_key + ("kv4_lo",)]
    op_vae = op_vae_sm12 = None
    op_vae_kv_lo = op_vae_kv = op_vae_sm12_kv_lo = op_vae_sm12_kv = None
    if os.environ.get("DT_OURS_VAE_SPLASH", "1") == "1":
      _vbq = int(os.environ.get("DT_VAE_BLOCK_Q", "1024"))
      _vbkv = int(os.environ.get("DT_VAE_BLOCK_KV", "1024"))
      op_vae = _vae_op_for(static_m=None)
      op_vae_kv_lo = _REGISTERED[("vae", _vbq, _vbkv, None, "kv_lo")]
      op_vae_kv = _REGISTERED[("vae", _vbq, _vbkv, None, "kv")]
      op_vae_sm12 = _vae_op_for(static_m=12.0)
      op_vae_sm12_kv_lo = _REGISTERED[("vae", _vbq, _vbkv, 12.0, "kv_lo")]
      op_vae_sm12_kv = _REGISTERED[("vae", _vbq, _vbkv, 12.0, "kv")]
  except Exception as exc:  # noqa: BLE001
    verbose(f"  [ours] registration failed: {type(exc).__name__}: "
            f"{' '.join(str(exc).split())[:160]}", flush=True)
    return False

  global _TORCH, _OP, _OP_KV, _OP_KV4, _OP_KV_LO, _OP_KV4_LO
  global _OP_KN, _OP_KV_KN, _OP_KV4_KN, _OP_KV_LO_KN, _OP_KV4_LO_KN
  global _OP_PS, _OP_PS_KN, _OP_KV_PS, _OP_KV4_PS, _OP_KV_LO_PS, _OP_KV4_LO_PS
  global _OP_KV_PS_KN, _OP_KV4_PS_KN, _OP_KV_LO_PS_KN, _OP_KV4_LO_PS_KN
  global _OP_SM100, _OP_KV_SM100, _OP_KV4_SM100, _OP_KV_LO_SM100, _OP_KV4_LO_SM100
  global _OP_VAE, _OP_VAE_SM12
  global _FIXED_M, _ROT_TPU, _BHSD_MODE, _GET_I8_OPS, _GET_F8_OPS, _KV4_BKV
  from diffusers_tpu.backends.tt_common import (
      get_fp8_linear_ops as _gf8,
      get_int8_linear_ops as _gi8,
  )
  _GET_I8_OPS = _gi8
  _GET_F8_OPS = _gf8
  if os.environ.get("DT_QKV_BF16_W3D", "0") == "1":
    _get_bf16_qkv_w3d_op()
  _KV4_BKV = _pinned_kv_hi()
  _TORCH = torch
  _OP, _OP_KV, _OP_KV4, _OP_KV_LO, _OP_KV4_LO = op, op_kv, op_kv4, op_kv_lo, op_kv4_lo
  _OP_KN, _OP_KV_KN, _OP_KV4_KN, _OP_KV_LO_KN, _OP_KV4_LO_KN = (
      op_kn, op_kv_kn, op_kv4_kn, op_kv_lo_kn, op_kv4_lo_kn)
  _OP_PS, _OP_PS_KN = op_ps, op_ps_kn
  _OP_KV_PS, _OP_KV4_PS, _OP_KV_LO_PS, _OP_KV4_LO_PS = (
      op_kv_ps, op_kv4_ps, op_kv_lo_ps, op_kv4_lo_ps)
  _OP_KV_PS_KN, _OP_KV4_PS_KN, _OP_KV_LO_PS_KN, _OP_KV4_LO_PS_KN = (
      op_kv_ps_kn, op_kv4_ps_kn, op_kv_lo_ps_kn, op_kv4_lo_ps_kn)
  _OP_SM100, _OP_KV_SM100, _OP_KV4_SM100, _OP_KV_LO_SM100, _OP_KV4_LO_SM100 = (
      op_sm100, op_kv_sm100, op_kv4_sm100, op_kv_lo_sm100, op_kv4_lo_sm100)
  _OP_VAE, _OP_VAE_SM12 = op_vae, op_vae_sm12
  _FIXED_M = fixed_m

  original = attention_dispatch.dispatch_attention_fn
  state = {"n": 0, "fallback": 0}

  def dispatch(query, key, value, attn_mask=None, dropout_p=0.0,
               is_causal=False, **kwargs):
    # The kernel supports no mask, causal or dropout; fall back rather than
    # silently change semantics. Short sequences also fall back (MIN_SEQ).
    # No bookkeeping while tracing: Dynamo cannot trace `print` under
    # fullgraph and dict mutation becomes a side-effect replay.
    # `is_compiling()` constant-folds to True so these branches vanish.
    already_bhsd = kwargs.pop("_already_bhsd", False)
    _pre_scaled = kwargs.pop("_pre_scaled", False)
    _static_m = kwargs.pop("_static_m", None)
    use_sm = (_static_m is not None and fixed_m and _pre_scaled
              and op_sm100 is not None)
    seq_ax = -2 if already_bhsd else -3
    tracing = torch.compiler.is_compiling()
    # A one-element integer `attn_mask` is a runtime key length
    # (`text_bucket_tt`): rows at or past it are padding.
    if (attn_mask is not None and attn_mask.numel() == 1
        and not attn_mask.dtype.is_floating_point):
      kv = attn_mask.reshape(1).to(torch.int32)
      if not already_bhsd:
        query, key, value = (t.transpose(1, 2) for t in (query, key, value))
      pos = torch.arange(key.shape[-2], device=key.device)
      keep = (pos < kv)[None, None, :, None]
      # Padded keys zeroed (the fixed-m bound assumes so), key centering over
      # the real rows only, padded queries zeroed so their content cannot
      # change a head's fixed-m choice (the JAX fix, ebfe29a).
      key = torch.where(keep, key, torch.zeros((), dtype=key.dtype, device=key.device))
      if fixed_m and not use_sm:
        mean = (key.float().sum(dim=-2, keepdim=True) / kv.float()).to(key.dtype)
        key = torch.where(keep, key - mean, torch.zeros((), dtype=key.dtype, device=key.device))
      query = torch.where(keep, query, torch.zeros((), dtype=query.dtype, device=query.device))
      value = torch.where(keep, value, torch.zeros((), dtype=value.dtype, device=value.device))
      okv = _select_kv_op(key.shape[-2], use_sm=use_sm, pre_scaled=_pre_scaled)
      _cuts = _qslab_cuts(query.shape[-2]) if tracing else None
      _sp_op = SPARSE_OP_SM100 if (use_sm and SPARSE_OP_SM100 is not None) else SPARSE_OP
      _sp_slabs = SPARSE_SLAB_OPS_SM100 if (use_sm and SPARSE_SLAB_OPS_SM100 is not None) else SPARSE_SLAB_OPS
      if _sp_op is not None and query.shape[-2] == SPARSE_SEQ:
        if (_cuts is not None and _sp_slabs is not None
            and len(_sp_slabs) == len(_cuts) - 1):
          okv = tuple(s if s is not None else okv for s in _sp_slabs)
        else:
          return _sp_op(query, key, value, kv).transpose(1, 2)
      if _cuts is not None:
        k_norm = (key.float().square().sum(dim=-1).sqrt().amax(dim=(0, 2))
                  if (fixed_m and not use_sm
                      and os.environ.get("DT_SPLASH_HOIST_KNORM", "1") == "1")
                  else None)
        if os.environ.get("DT_QSLAB_INTERLEAVE") == "1":
          return ("qslab_lazy", query, key, value, kv, okv, _cuts, query.dtype, k_norm)
        return [_call_slab_op(
                    okv[i] if isinstance(okv, tuple) else okv,
                    query[:, :, a:b], key, value, kv, k_norm).transpose(1, 2)
                for i, (a, b) in enumerate(zip(_cuts[:-1], _cuts[1:]))]
      return okv(query, key, value, kv).transpose(1, 2)
    if TRIPWIRE and max(query.shape) > 1000:   # skip the 56-token text refiner
      m = None if attn_mask is None else tuple(attn_mask.shape)
      raise RuntimeError(
          f"[ours tripwire] dispatch reached. q={tuple(query.shape)} "
          f"k={tuple(key.shape)} tracing={tracing} mask={m} "
          f"causal={is_causal} dropout={dropout_p}")
    # Dedicated 1024x1024 Pallas SplashAttention for VAE decoder (seq ~1792, D=64).
    if (op_vae is not None and attn_mask is None and not dropout_p and not is_causal
        and query.shape[-1] == 64
        and 512 <= query.shape[seq_ax] < MIN_SEQ
        and 512 <= key.shape[seq_ax] < MIN_SEQ):
      if not already_bhsd:
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
      if VAE_SAFE_STATIC_M is not None and op_vae_sm12 is not None:
        out = op_vae_sm12(query, key, value)
      else:
        key = key - key.mean(dim=-2, keepdim=True)
        out = op_vae(query, key, value)
      return out if already_bhsd else out.transpose(1, 2)
    if (attn_mask is not None or dropout_p or is_causal
        or query.shape[seq_ax] < MIN_SEQ or key.shape[seq_ax] < MIN_SEQ):
      if not tracing:
        state["fallback"] += 1
        if state["fallback"] == 1:
          verbose(f"  [ours] fallback: q={tuple(query.shape)} mask="
                  f"{None if attn_mask is None else tuple(attn_mask.shape)}"
                  f" causal={is_causal} dropout={dropout_p}", flush=True)
      if already_bhsd:
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
      if _pre_scaled:
        query = query * (math.sqrt(query.shape[-1]) / 1.4426950408889634)
      return original(query, key, value, attn_mask=attn_mask,
                      dropout_p=dropout_p, is_causal=is_causal, **kwargs)
    if not already_bhsd:
      query = query.transpose(1, 2)
      key = key.transpose(1, 2)
      value = value.transpose(1, 2)
    if fixed_m and not use_sm:
      key = key - key.mean(dim=-2, keepdim=True)
    if not tracing:
      state["n"] += 1
      if state["n"] <= 2:
        verbose(f"  [ours] hit {state['n']}, q={tuple(query.shape)} "
                f"block=({BQ},{BKV}) fallbacks={state['fallback']}",
                flush=True)
    _cuts = _qslab_cuts(query.shape[-2]) if tracing else None
    _op_use = op_sm100 if use_sm else (op_ps if _pre_scaled else op)
    _sp_op = SPARSE_OP_SM100 if (use_sm and SPARSE_OP_SM100 is not None) else SPARSE_OP
    _sp_slabs = SPARSE_SLAB_OPS_SM100 if (use_sm and SPARSE_SLAB_OPS_SM100 is not None) else SPARSE_SLAB_OPS
    if _sp_op is not None and query.shape[-2] == SPARSE_SEQ:
      if (_cuts is not None and _sp_slabs is not None
          and len(_sp_slabs) == len(_cuts) - 1):
        _op_use = tuple(s if s is not None else _op_use for s in _sp_slabs)
      else:
        return _sp_op(query, key, value).transpose(1, 2)
    # Back to `(B, seq, heads, dim)` for the caller.
    if _cuts is not None:
      if os.environ.get("DT_QSLAB_INTERLEAVE") == "1":
        k_norm = (key.float().square().sum(dim=-1).sqrt().amax(dim=(0, 2))
                  if (fixed_m and not use_sm
                      and os.environ.get("DT_SPLASH_HOIST_KNORM", "1") == "1")
                  else None)
        return ("qslab_lazy", query, key, value, None, _op_use, _cuts, query.dtype, k_norm)
      return [_call_slab_op(
                  _op_use[i] if isinstance(_op_use, tuple) else _op_use,
                  query[:, :, a:b], key, value, None, None).transpose(1, 2)
              for i, (a, b) in enumerate(zip(_cuts[:-1], _cuts[1:]))]
    return _op_use(query, key, value).transpose(1, 2)

  attention_dispatch.dispatch_attention_fn = dispatch
  import diffusers.models.transformers.transformer_minimax_h3 as h3
  if hasattr(h3, "dispatch_attention_fn"):
    h3.dispatch_attention_fn = dispatch
  try:
    import diffusers.models.transformers.transformer_minimax_h3_image as h3_img
    if hasattr(h3_img, "dispatch_attention_fn"):
      h3_img.dispatch_attention_fn = dispatch
  except ImportError:
    h3_img = None

  # "full": RoPE over all 128 lanes (cos padded with 1, sin with 0, rotate-half
  # as a signed permutation matmul) instead of slicing the 96 rotated channels
  # in halves. v6e-8: Pika 768p 43.1 -> 42.3 s (mean of three warm requests,
  # same compile time), ref2va 169.4 -> 166.4 s, H3-Image 4736x3552 3.19 ->
  # 3.11 s. "1" keeps the sliced form.
  bhsd_mode = os.environ.get("DT_BHSD_ROPE", "full")
  if bhsd_mode in ("1", "full") and hasattr(h3, "MiniMaxH3AttnProcessor"):
    orig_call = h3.MiniMaxH3AttnProcessor.__call__
    half = 48
    _rot_cpu = torch.zeros(128, 128, dtype=torch.bfloat16)
    _idx = torch.arange(half)
    _rot_cpu[_idx + half, _idx] = -1
    _rot_cpu[_idx, _idx + half] = 1
    from diffusers_tpu.backends.tp_h3 import init_parallel as _init_parallel
    _rot_tpu = _rot_cpu.to("tpu") if bhsd_mode == "full" else None
    _ROT_TPU = _rot_tpu
    _BHSD_MODE = bhsd_mode

    def _bhsd_call(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
      kvmask = (attention_mask is not None and attention_mask.numel() == 1
                and not attention_mask.dtype.is_floating_point)
      if isinstance(hidden_states, list):
        # Slab-carried QKV path (`DT_SLAB_CARRY=1` / `DT_TT_FSDP=1`): `hidden_states`
        # arrives as `k` slabs `[(B, s_i, C), ...]` (or lazy `("ag_req", req, L_i)`
        # entries waited per slab to overlap Phase-A h1 all-gathers with QKV).
        slabs = hidden_states
        k_n = len(slabs)
        cuts = [0]
        for s_t in slabs:
          if isinstance(s_t, tuple) and s_t[0] == "ag_req":
            cuts.append(cuts[-1] + s_t[2])
          elif isinstance(s_t, tuple) and s_t[0] == "ag_req_q":
            cuts.append(cuts[-1] + s_t[3])
          else:
            cuts.append(cuts[-1] + s_t.shape[1])
        S_tot = cuts[-1]
        if isinstance(slabs[0], tuple) and slabs[0][0] == "ag_req":
          first_t = slabs[0][1]
          dev = first_t.device
          q_dtype = first_t.dtype
        elif isinstance(slabs[0], tuple) and slabs[0][0] == "ag_req_q":
          dev = slabs[0][1].device
          q_dtype = slabs[0][4]
        else:
          first_t = slabs[0]
          dev = first_t.device
          q_dtype = first_t.dtype
        cos128 = sin128 = cos_b = sin_b = None
        use_full_rope = False
        rotary_dim = 0
        if rotary_emb is not None:
          cos, sin = rotary_emb
          rotary_dim = cos.shape[-1]
          if bhsd_mode == "full" and _rot_tpu is not None and rotary_dim == 128:
            use_full_rope = True
            cos128 = cos if cos.ndim == 4 else cos[None, None, :, :]
            sin128 = sin if sin.ndim == 4 else sin[None, None, :, :]
          elif bhsd_mode == "full" and _rot_tpu is not None and rotary_dim == 96:
            use_full_rope = True
            cos128 = torch.nn.functional.pad(cos.to(q_dtype), (0, 32), value=1.0)[None, None, :, :]
            sin128 = torch.nn.functional.pad(sin.to(q_dtype), (0, 32), value=0.0)[None, None, :, :]
          else:
            cos_b = cos.to(q_dtype)[None, None, :, :]
            sin_b = sin.to(q_dtype)[None, None, :, :]
        qs, ks, vs = [], [], []
        _wait_t = torch.ops._c10d_functional.wait_tensor
        for idx, xi in enumerate(slabs):
          _preq = None
          if isinstance(xi, tuple) and xi[0] == "ag_req":
            _req, _li = xi[1], xi[2]
            xi = _wait_t(_req).unsqueeze(0)
            if xi.shape[1] != _li:
              xi = xi[:, :_li]
          elif isinstance(xi, tuple) and xi[0] == "ag_req_q":
            _qreq, _sreq, _li, _odt, _qdt = xi[1], xi[2], xi[3], xi[4], xi[5]
            _qx = _wait_t(_qreq).view(_qdt).unsqueeze(0)
            _sx_raw = _wait_t(_sreq)
            if len(xi) >= 8 and (xi[6] & 255) != 0:
              _sx = _sx_raw.view(xi[7], -1)[:, :xi[6]].reshape(1, -1, 1)
            else:
              _sx = _sx_raw.view(1, -1, 1)
            if _qx.shape[1] != _li:
              _qx = _qx[:, :_li]
              _sx = _sx[:, :_li]
            _preq = (_qx, _sx, _odt)
          if (_preq is None
              and not attn.fused_projections
              and xi.device.type != "cpu"
              and os.environ.get("DT_TT_QKV_SINGLE_QUANT", "0") == "1"):
            _wqt0 = getattr(attn.to_q, "weight_q_t", None)
            if _wqt0 is not None and _wqt0.dtype in (torch.int8, torch.float8_e4m3fn):
              _qdt0 = _wqt0.dtype
              if all(
                  getattr(getattr(attn, _nm, None), "weight_q_t", None) is not None
                  and getattr(attn, _nm).weight_q_t.dtype == _qdt0
                  and (_qdt0 == torch.int8
                       or getattr(getattr(attn, _nm), "_fp8_mode", "w8a8") == "w8a8")
                  for _nm in ("to_q", "to_k", "to_v")
              ):
                _x32 = xi.float()
                _rmax = _x32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                if _qdt0 == torch.int8:
                  _sx0 = _rmax / 127.0
                  _qx0 = (_x32 * (127.0 / _rmax)).round().clamp(-127.0, 127.0).to(torch.int8)
                else:
                  _sx0 = _rmax / 448.0
                  _qx0 = (_x32 * (448.0 / _rmax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                _preq = (_qx0, _sx0, xi.dtype)
          a, b = cuts[idx], cuts[idx + 1]
          if _preq is not None:
            _qx, _sx, _odt = _preq
            if (getattr(attn.to_q, "_int8", False)
                and getattr(attn.to_k, "_int8", False)
                and attn.to_q.bias is None and attn.to_k.bias is None
                and _odt == torch.bfloat16
                and getattr(attn.norm_q, "bias", None) is None
                and getattr(attn.norm_k, "bias", None) is None):
              from diffusers_tpu.backends.tt_common import get_int8_linear_ops
              _i8_ops = get_int8_linear_ops()
              if (os.environ.get("DT_QKV_INT8_W3D", "0") == "1"
                  and _i8_ops is not None and len(_i8_ops) >= 6
                  and _qx.ndim == 3 and _qx.shape[0] == 1
                  and getattr(attn.to_v, "_int8", False)
                  and attn.to_v.bias is None
                  and getattr(attn.to_q, "weight_q_t", None) is not None
                  and getattr(attn.to_k, "weight_q_t", None) is not None
                  and getattr(attn.to_v, "weight_q_t", None) is not None
                  and attn.to_q.weight_q_t.shape[1] == attn.heads * 128
                  and attn.to_k.weight_q_t.shape[1] == attn.heads * 128
                  and attn.to_v.weight_q_t.shape[1] == attn.heads * 128):
                _bhsd_op, _bhsd_ns_op = _i8_ops[4], _i8_ops[5]
                qi = _bhsd_ns_op(_qx, attn.to_q.weight_q_t, attn.to_q.weight_scale)
                ki = _bhsd_ns_op(_qx, attn.to_k.weight_q_t, attn.to_k.weight_scale)
                vi = _bhsd_op(_qx, _sx, attn.to_v.weight_q_t, attn.to_v.weight_scale)
              elif _i8_ops is not None and len(_i8_ops) >= 4:
                _ns_op = _i8_ops[3]
                _wq_t = attn.to_q.weight_q_t if attn.to_q.weight_q_t is not None else attn.to_q.weight_q_oi.t()
                _wk_t = attn.to_k.weight_q_t if attn.to_k.weight_q_t is not None else attn.to_k.weight_q_oi.t()
                _wsq = attn.to_q.weight_scale if attn.to_q.weight_scale.ndim == 2 else attn.to_q.weight_scale.unsqueeze(0)
                _wsk = attn.to_k.weight_scale if attn.to_k.weight_scale.ndim == 2 else attn.to_k.weight_scale.unsqueeze(0)
                qi = _ns_op(_qx, _wq_t, _wsq)
                ki = _ns_op(_qx, _wk_t, _wsk)
                vi = attn.to_v.forward_preq(_qx, _sx, out_dtype=_odt)
              else:
                qi = attn.to_q.forward_preq(_qx, _sx, out_dtype=_odt)
                ki = attn.to_k.forward_preq(_qx, _sx, out_dtype=_odt)
                vi = attn.to_v.forward_preq(_qx, _sx, out_dtype=_odt)
            else:
              _qkv_w3d = (
                  os.environ.get("DT_QKV_FP8_LAYOUT", "0").strip().lower() == "w3d"
              )
              _f8_ops = (
                  _GET_F8_OPS()
                  if (_qkv_w3d and _GET_F8_OPS is not None)
                  else None
              )
              if (_f8_ops is not None and len(_f8_ops) >= 4
                  and _odt == torch.bfloat16
                  and _qx.ndim == 3 and _qx.shape[0] == 1
                  and getattr(attn.to_q, "_fp8", False)
                  and getattr(attn.to_k, "_fp8", False)
                  and getattr(attn.to_v, "_fp8", False)
                  and getattr(attn.to_q, "weight_q_t", None) is not None
                  and getattr(attn.to_k, "weight_q_t", None) is not None
                  and getattr(attn.to_v, "weight_q_t", None) is not None
                  and attn.to_q.bias is None and attn.to_k.bias is None and attn.to_v.bias is None
                  and attn.to_q.weight_q_t.shape[1] == attn.heads * 128
                  and attn.to_k.weight_q_t.shape[1] == attn.heads * 128
                  and attn.to_v.weight_q_t.shape[1] == attn.heads * 128):
                _bhsd_op = _f8_ops[3]
                qi = _bhsd_op(_qx, _sx, attn.to_q.weight_q_t, attn.to_q.weight_scale)
                ki = _bhsd_op(_qx, _sx, attn.to_k.weight_q_t, attn.to_k.weight_scale)
                vi = _bhsd_op(_qx, _sx, attn.to_v.weight_q_t, attn.to_v.weight_scale)
              else:
                qi = attn.to_q.forward_preq(_qx, _sx, out_dtype=_odt)
                ki = attn.to_k.forward_preq(_qx, _sx, out_dtype=_odt)
                vi = attn.to_v.forward_preq(_qx, _sx, out_dtype=_odt)
          elif attn.fused_projections:
            qi, ki, vi = attn.to_qkv(xi).chunk(3, dim=-1)
          elif (os.environ.get("DT_QKV_BF16_W3D", "0") == "1"
                and _BF16_QKV_W3D_OP is not None
                and xi.dtype == torch.bfloat16
                and xi.ndim == 3 and xi.shape[0] == 1
                and not getattr(attn.to_q, "_fp8", False)
                and not getattr(attn.to_k, "_fp8", False)
                and not getattr(attn.to_v, "_fp8", False)
                and not getattr(attn.to_q, "_int8", False)
                and not getattr(attn.to_k, "_int8", False)
                and not getattr(attn.to_v, "_int8", False)
                and getattr(attn.to_q, "weight_t", None) is not None
                and getattr(attn.to_k, "weight_t", None) is not None
                and getattr(attn.to_v, "weight_t", None) is not None
                and attn.to_q.weight_t.dtype == torch.bfloat16
                and attn.to_k.weight_t.dtype == torch.bfloat16
                and attn.to_v.weight_t.dtype == torch.bfloat16
                and attn.to_q.bias is None and attn.to_k.bias is None and attn.to_v.bias is None
                and attn.to_q.weight_t.shape[1] == attn.heads * 128
                and attn.to_k.weight_t.shape[1] == attn.heads * 128
                and attn.to_v.weight_t.shape[1] == attn.heads * 128):
            qi = _BF16_QKV_W3D_OP(xi, attn.to_q.weight_t)
            ki = _BF16_QKV_W3D_OP(xi, attn.to_k.weight_t)
            vi = _BF16_QKV_W3D_OP(xi, attn.to_v.weight_t)
          else:
            qi = attn.to_q(xi)
            ki = attn.to_k(xi)
            vi = attn.to_v(xi)
          # Transpose to (B, H, S_i, D) BEFORE RMSNorm so S_i (8-aligned) occupies
          # the sublane dim instead of H_loc=7 (avoids 7->8 tile padding waste).
          if qi.ndim == 4:
            qi = attn.norm_q(qi)
            ki = attn.norm_k(ki)
          else:
            qi = attn.norm_q(qi.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
            ki = attn.norm_k(ki.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
            vi = vi.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
          if rotary_emb is not None:
            if use_full_rope and qi.shape[-1] == 128:
              cs, sn = cos128[:, :, a:b, :], sin128[:, :, a:b, :]
              qi = qi * cs + (qi @ _rot_tpu) * sn
              ki = ki * cs + (ki @ _rot_tpu) * sn
            else:
              cs, sn = cos_b[:, :, a:b, :], sin_b[:, :, a:b, :]
              qr, qp = qi[..., :rotary_dim], qi[..., rotary_dim:]
              q1, q2 = qr.chunk(2, dim=-1)
              qi = torch.cat((qr * cs + torch.cat((-q2, q1), dim=-1) * sn, qp), dim=-1)
              kr, kp = ki[..., :rotary_dim], ki[..., rotary_dim:]
              k1, k2 = kr.chunk(2, dim=-1)
              ki = torch.cat((kr * cs + torch.cat((-k2, k1), dim=-1) * sn, kp), dim=-1)
          qs.append(qi)
          ks.append(ki)
          vs.append(vi)
        _pre_scaled = getattr(attn, "_dt_q_prescaled", False)
        _static_m = getattr(attn, "_dt_static_m", None)
        use_sm = (_static_m is not None and fixed_m and _pre_scaled
                  and op_sm100 is not None)
        if kvmask:
          kv = attention_mask.reshape(1).to(torch.int32)
          a_last, b_last = cuts[-2], cuts[-1]
          keep_last = (torch.arange(a_last, b_last, device=dev) < kv)[None, None, :, None]
          z = torch.zeros((), dtype=ks[0].dtype, device=dev)
          ks[-1] = torch.where(keep_last, ks[-1], z)
          qs[-1] = torch.where(keep_last, qs[-1], z)
          vs[-1] = torch.where(keep_last, vs[-1], z)
          if fixed_m and not use_sm:
            k_sum = ks[0].float().sum(dim=-2, keepdim=True)
            for ki in ks[1:]:
              k_sum = k_sum + ki.float().sum(dim=-2, keepdim=True)
            mean = (k_sum / kv.float()).to(ks[0].dtype)
            ks_c = [ki - mean for ki in ks[:-1]] + [torch.where(keep_last, ks[-1] - mean, z)]
            key = torch.cat(ks_c, dim=2)
          else:
            key = torch.cat(ks, dim=2)
          value = torch.cat(vs, dim=2)
          okv = _select_kv_op(S_tot, use_sm=use_sm, pre_scaled=_pre_scaled)
        else:
          kv = None
          key = torch.cat(ks, dim=2)
          if fixed_m and not use_sm:
            key = key - key.mean(dim=-2, keepdim=True)
          value = torch.cat(vs, dim=2)
          okv = op_sm100 if use_sm else (op_ps if _pre_scaled else op)
        _sp_slabs = SPARSE_SLAB_OPS_SM100 if (use_sm and SPARSE_SLAB_OPS_SM100 is not None) else SPARSE_SLAB_OPS
        if _sp_slabs is not None and S_tot == SPARSE_SEQ and len(_sp_slabs) == k_n:
          okv = tuple(s if s is not None else okv for s in _sp_slabs)
        k_norm = (key.float().square().sum(dim=-1).sqrt().amax(dim=(0, 2))
                  if (fixed_m and not use_sm
                      and os.environ.get("DT_SPLASH_HOIST_KNORM", "1") == "1")
                  else None)
        if os.environ.get("DT_QSLAB_INTERLEAVE") == "1":
          return ("qslab_lazy", qs, key, value, kv, okv, cuts, q_dtype, k_norm)
        return [
            _call_slab_op(
                okv[i] if isinstance(okv, tuple) else okv,
                qs[i], key, value, kv, k_norm)
            .transpose(1, 2).flatten(2, 3).to(q_dtype)
            for i in range(k_n)
        ]
      if (attention_mask is not None and not kvmask) or hidden_states.shape[-2] < MIN_SEQ:
        return orig_call(self, attn, hidden_states, rotary_emb, attention_mask)
      if attn.fused_projections:
        query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
      else:
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
      # Transpose to (B, H, S, D) BEFORE RMSNorm so S (8-aligned) occupies
      # the sublane dim instead of H_loc=7 (avoids 7->8 tile padding waste).
      query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
      key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
      value = value.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
      if rotary_emb is not None:
        cos, sin = rotary_emb
        rotary_dim = cos.shape[-1]
        if bhsd_mode == "full" and _rot_tpu is not None and query.shape[-1] == 128:
          if rotary_dim == 128:
            cos128 = cos if cos.ndim == 4 else cos[None, None, :, :]
            sin128 = sin if sin.ndim == 4 else sin[None, None, :, :]
            query = query * cos128 + (query @ _rot_tpu) * sin128
            key = key * cos128 + (key @ _rot_tpu) * sin128
          elif rotary_dim == 96:
            pad = 32
            cos128 = torch.nn.functional.pad(cos.to(query.dtype), (0, pad), value=1.0)[None, None, :, :]
            sin128 = torch.nn.functional.pad(sin.to(query.dtype), (0, pad), value=0.0)[None, None, :, :]
            query = query * cos128 + (query @ _rot_tpu) * sin128
            key = key * cos128 + (key @ _rot_tpu) * sin128
          else:
            cos_b = cos.to(query.dtype)[None, None, :, :]
            sin_b = sin.to(query.dtype)[None, None, :, :]
            qr, qp = query[..., :rotary_dim], query[..., rotary_dim:]
            q1, q2 = qr.chunk(2, dim=-1)
            query = torch.cat((qr * cos_b + torch.cat((-q2, q1), dim=-1) * sin_b, qp), dim=-1)
            kr, kp = key[..., :rotary_dim], key[..., rotary_dim:]
            k1, k2 = kr.chunk(2, dim=-1)
            key = torch.cat((kr * cos_b + torch.cat((-k2, k1), dim=-1) * sin_b, kp), dim=-1)
        else:
          cos_b = cos.to(query.dtype)[None, None, :, :]
          sin_b = sin.to(query.dtype)[None, None, :, :]
          qr, qp = query[..., :rotary_dim], query[..., rotary_dim:]
          q1, q2 = qr.chunk(2, dim=-1)
          query = torch.cat((qr * cos_b + torch.cat((-q2, q1), dim=-1) * sin_b, qp), dim=-1)
          kr, kp = key[..., :rotary_dim], key[..., rotary_dim:]
          k1, k2 = kr.chunk(2, dim=-1)
          key = torch.cat((kr * cos_b + torch.cat((-k2, k1), dim=-1) * sin_b, kp), dim=-1)
      out = dispatch(
          query, key, value, attn_mask=attention_mask if kvmask else None,
          dropout_p=0.0, is_causal=False, _already_bhsd=True,
          _pre_scaled=getattr(attn, "_dt_q_prescaled", False),
          _static_m=getattr(attn, "_dt_static_m", None),
      )
      if isinstance(out, tuple) and len(out) >= 8 and out[0] == "qslab_lazy":
        return out
      if isinstance(out, list):
        out = [o.flatten(2, 3).type_as(query) for o in out]
        if not (os.environ.get("DT_POST_ATTN_PIPE") == "1"
                and getattr(attn, "_dt_skip_to_out", False)
                and getattr(_init_parallel, "group_name", None) is not None):
          out = torch.cat(out, dim=1)
        else:
          return out
      else:
        out = out.flatten(2, 3).type_as(query)
      if (os.environ.get("DT_POST_ATTN_PIPE") == "1"
          and out.shape[1] >= 16384
          and torch.compiler.is_compiling()
          and getattr(attn, "_dt_skip_to_out", False)
          and getattr(_init_parallel, "group_name", None) is not None):
        return out
      out = attn.to_out[0](out)
      out = attn.to_out[1](out)
      return out

    h3.MiniMaxH3AttnProcessor.__call__ = _bhsd_call
    if h3_img is not None and hasattr(h3_img, "MiniMaxH3ImageAttnProcessor"):
      h3_img.MiniMaxH3ImageAttnProcessor.__call__ = _bhsd_call
    verbose(f"  [ours] BHSD-first norm+RoPE enabled (mode={bhsd_mode})", flush=True)

  # BHSD-first norm + 64-lane matmul RoPE for MiniMaxH3 Video VAE (D=64, rot=48):
  # replaces 48-dim slice/chunk/cat partial RoPE + BSHD reshapes (~51% of VAE VPU).
  if (op_vae is not None
      and os.environ.get("DT_OURS_VAE_FULL_ROPE", "1") == "1"):
    try:
      import diffusers.models.autoencoders.autoencoder_kl_minimax_h3 as h3_vae
    except Exception:  # noqa: BLE001
      h3_vae = None
    if h3_vae is not None and hasattr(h3_vae, "MiniMaxH3VideoAttnProcessor"):
      _rot64 = torch.zeros((64, 64), dtype=torch.bfloat16)
      _i24 = torch.arange(24)
      _rot64[_i24 + 24, _i24] = -1.0
      _rot64[_i24, _i24 + 24] = 1.0
      try:
        _rot64_tpu = _rot64.to(device=torch.device("tpu"))
      except Exception:  # noqa: BLE001
        _rot64_tpu = None

      if _rot64_tpu is not None and hasattr(h3_vae, "MiniMaxH3VideoRotaryPosEmbed"):
        _orig_vae_rope = getattr(
            h3_vae.MiniMaxH3VideoRotaryPosEmbed, "_dt_orig_forward",
            h3_vae.MiniMaxH3VideoRotaryPosEmbed.forward,
        )
        h3_vae.MiniMaxH3VideoRotaryPosEmbed._dt_orig_forward = _orig_vae_rope

        def _vae_rope_pad64(self, position_ids):
          cos, sin = _orig_vae_rope(self, position_ids)
          if cos.shape[-1] == 48:
            cos = torch.nn.functional.pad(cos, (0, 16), value=1.0).transpose(1, 2)
            sin = torch.nn.functional.pad(sin, (0, 16), value=0.0).transpose(1, 2)
          return cos, sin

        h3_vae.MiniMaxH3VideoRotaryPosEmbed.forward = _vae_rope_pad64

      def _vae_bhsd_call(self, attn, hidden_states, rotary_emb=None):
        q = attn.to_q(hidden_states).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        k = attn.to_k(hidden_states).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        v = attn.to_v(hidden_states).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        q_dtype = q.dtype
        q = attn.norm_q(q.float()).to(q_dtype)
        k = attn.norm_k(k.float()).to(q_dtype)
        if rotary_emb is not None:
          cos, sin = rotary_emb
          rdim = cos.shape[-1]
          if (_rot64_tpu is not None and q.device == _rot64_tpu.device
              and q.shape[-1] == 64 and rdim in (48, 64)):
            rot_m = _rot64_tpu if q_dtype == _rot64_tpu.dtype else _rot64_tpu.to(q_dtype)
            if rdim == 64:
              c64 = cos.to(q_dtype)
              s64 = sin.to(q_dtype)
            else:
              c64 = torch.nn.functional.pad(cos.to(q_dtype), (0, 16), value=1.0).transpose(1, 2)
              s64 = torch.nn.functional.pad(sin.to(q_dtype), (0, 16), value=0.0).transpose(1, 2)
            q = q * c64 + (q @ rot_m) * s64
            k = k * c64 + (k @ rot_m) * s64
          else:
            if rdim == 64 and cos.ndim == 4 and cos.shape[1] == 1:
              c_b = cos[..., :48].to(q_dtype)
              s_b = sin[..., :48].to(q_dtype)
              rdim = 48
            else:
              c_b = cos.to(q_dtype).transpose(1, 2)
              s_b = sin.to(q_dtype).transpose(1, 2)
            qr, qp = q[..., :rdim], q[..., rdim:]
            q1, q2 = qr.chunk(2, dim=-1)
            q = torch.cat((qr * c_b + torch.cat((-q2, q1), dim=-1) * s_b, qp), dim=-1)
            kr, kp = k[..., :rdim], k[..., rdim:]
            k1, k2 = kr.chunk(2, dim=-1)
            k = torch.cat((kr * c_b + torch.cat((-k2, k1), dim=-1) * s_b, kp), dim=-1)
        if q.device.type == "tpu" and q.shape[-1] == 64 and q.shape[-2] >= 512:
          _affine_free = (
              getattr(getattr(attn, "norm_q", None), "weight", None) is None
              and getattr(getattr(attn, "norm_k", None), "weight", None) is None
          )
          _kvl_vae = _VAE_TRUE_LEN["n"]
          if _kvl_vae is not None and _kvl_vae < q.shape[-2]:
            _bkv_v = int(os.environ.get("DT_VAE_BLOCK_KV", "1024"))
            _pad_v = q.shape[-2] - _kvl_vae
            _r_v = q.shape[-2] % _bkv_v
            _lo_v = (_r_v == 0 and _pad_v <= _bkv_v) or (_r_v >= _pad_v)
            _kvl_t = torch.full((1,), int(_kvl_vae), dtype=torch.int32, device=q.device)
            if _affine_free and op_vae_sm12_kv_lo is not None:
              _vop = op_vae_sm12_kv_lo if _lo_v else op_vae_sm12_kv
              out = _vop(q, k, v, _kvl_t)
            else:
              pos_v = torch.arange(k.shape[-2], device=k.device)
              keep_v = (pos_v < _kvl_vae)[None, None, :, None]
              z0 = torch.zeros((), dtype=k.dtype, device=k.device)
              q = torch.where(keep_v, q, z0)
              k = torch.where(keep_v, k, z0)
              mean_v = (k.float().sum(dim=-2, keepdim=True) / float(_kvl_vae)).to(k.dtype)
              k = torch.where(keep_v, k - mean_v, z0)
              _vop = op_vae_kv_lo if _lo_v else op_vae_kv
              out = _vop(q, k, v, _kvl_t)
          elif _affine_free and op_vae_sm12 is not None:
            out = op_vae_sm12(q, k, v)
          else:
            k = k - k.mean(dim=-2, keepdim=True)
            out = op_vae(q, k, v)
          out = out.transpose(1, 2).flatten(2, 3).to(q_dtype)
        else:
          out = original(
              q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
              attn_mask=None, dropout_p=0.0, is_causal=False,
          ).flatten(2, 3).to(q_dtype)
        return attn.to_out[0](out)

      h3_vae.MiniMaxH3VideoAttnProcessor.__call__ = _vae_bhsd_call
      # Pad Video VAE decoder token sequence (e.g. 1797 = 1792 + 4 + 1 -> 1800)
      # to a multiple of 8 so TPU MXU/VPU sublane tiling eliminates all physical
      # unaligned `%as_strided`/`%reshape` HBM copies across all 36 blocks, while
      # masking padded keys via `kv_len=1797` in SplashAttention (lossless).
      _vae_align = int(os.environ.get("DT_VAE_ALIGN_SEQ", "8"))
      if _vae_align > 1 and hasattr(h3_vae, "MiniMaxH3VideoViTDecoder3d"):
        from diffusers.models.modeling_utils import get_parameter_dtype as _gpd
        from diffusers_tpu.backends.aot_dit import AotBlocks as _AotVae
        if not getattr(_AotVae, "_dt_vae_kv_keyed", False):
          _AotVae.KEY_EXTRA.append(lambda: ("vae_kv", _VAE_TRUE_LEN["n"]))
          _AotVae._dt_vae_kv_keyed = True

        def _vae_dec_aligned_fwd(self, hidden_states):
          batch_size, num_channels, num_frames, height, width = hidden_states.shape
          hidden_states = hidden_states.permute(0, 2, 3, 4, 1).reshape(
              batch_size, num_frames * height * width, num_channels
          )
          hidden_states = self.proj_in(hidden_states)
          num_patches = hidden_states.shape[1]
          register_tokens = self.register_tokens.expand(batch_size, -1, -1).to(hidden_states.dtype)
          cls_token = torch.zeros_like(hidden_states[:, :1, :])
          hidden_states = torch.cat([hidden_states, register_tokens, cls_token], dim=1)
          s_true = hidden_states.shape[1]
          _b0_hd = (
              getattr(getattr(self.transformer_blocks[0], "attn", None), "head_dim", 64)
              if getattr(self, "transformer_blocks", None) else 0
          )
          pad = (
              (-s_true) % _vae_align
              if (hidden_states.device.type == "tpu" and _b0_hd == 64 and s_true >= 512)
              else 0
          )
          grids = [
              2.0 * (torch.arange(0.5, size, dtype=torch.float32, device=hidden_states.device) / size) - 1.0
              for size in (num_frames, height, width)
          ]
          position_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)
          position_ids = position_ids.unsqueeze(0).expand(batch_size, -1, -1)
          suffix_ids = position_ids.new_zeros((batch_size, self.num_register_tokens + 1 + pad, 3))
          position_ids = torch.cat([position_ids, suffix_ids], dim=1)
          if pad > 0:
            hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, pad))
          rotary_emb = self.rope(position_ids)
          prev_kv = _VAE_TRUE_LEN["n"]
          _VAE_TRUE_LEN["n"] = s_true if pad > 0 else None
          try:
            for block in self.transformer_blocks:
              if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(block, hidden_states, rotary_emb)
              else:
                hidden_states = block(hidden_states, rotary_emb)
          finally:
            _VAE_TRUE_LEN["n"] = prev_kv
          hidden_states = self.norm_out(hidden_states).to(_gpd(self.proj_out))
          hidden_states = self.proj_out(hidden_states)
          hidden_states = hidden_states[:, :num_patches, :]
          patch_size, patch_size_t = self.patch_size, self.patch_size_t
          hidden_states = hidden_states.view(
              batch_size, num_frames, height, width,
              self.out_channels, patch_size_t, patch_size, patch_size,
          )
          hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
          return hidden_states.reshape(
              batch_size, self.out_channels,
              num_frames * patch_size_t, height * patch_size, width * patch_size,
          )

        h3_vae.MiniMaxH3VideoViTDecoder3d.forward = _vae_dec_aligned_fwd
        verbose(f"  [ours-vae] 8-aligned decoder sequence padding enabled (align={_vae_align})", flush=True)
      verbose("  [ours-vae] BHSD-first norm + 64-lane matmul RoPE enabled", flush=True)

  verbose("  [ours] attention routed to this repo's Pallas kernel", flush=True)
  return True
