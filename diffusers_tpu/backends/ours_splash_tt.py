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
SPARSE_SEQ: int = 0


def _op_for(bq: int, bkv: int, fixed_m: bool):
  """Register (and cache) one torch op per block-size configuration.

  `jax_op` infers the schema from `jax.Array` annotations, so the kernel is
  wrapped in a function with exactly (query, key, value); a functools.partial
  would leave csa.attention's kwarg-only `kv_len` and raise NotImplementedError.
  """
  key = (bq, bkv, fixed_m, QK_FP8, PV_FP8)
  if key in _REGISTERED:
    return _REGISTERED[key]
  import torch
  from diffusers_tpu.kernels import splash as csa

  def fn(query: jax.Array, key: jax.Array, value: jax.Array) -> jax.Array:
    return csa.attention(
        query, key, value, scale=None, block_q=bq,
        block_kv=bkv, block_kv_compute=bkv,
        use_fixed_m=fixed_m, qk_fp8=QK_FP8, pv_fp8=PV_FP8)

  name = (f"pallas::h3_splash_q{bq}_kv{bkv}"
          + ("_fm" if fixed_m else "")
          + ("_fp8" if QK_FP8 else "")
          + ("_pv8" if PV_FP8 else ""))
  op = torch.tpu.pallas.jax_op(name, fn)
  # Variant with a runtime key length (`text_bucket_tt`): keys at or past
  # `kv_len[0]` are masked inside the kernel, so one compiled program serves
  # every true length up to the padded shape.
  # The runtime-length kernel with a 4096 kv block and fixed-m is
  # pathologically slow on long sequences (768p ref2va, 118k rows: 363 ms
  # against 89.6 without kv_len); a 2048 kv block is 94.3 ms (single-chip
  # sweep, 11-21). `DT_OURS_KV_BKV` overrides.
  # c860/c861 (single chip, bq 2048, fixed-m): the 4096 block is as fast as
  # the unmasked kernel while the last kv block is short (S % 4096 in
  # 1..2560: 63.4 vs 63.2 ms at 98k rows; t2va 768p 69.7 vs 69.3) and 4x
  # slow once it is nearly full or exactly full (S % 4096 = 0 or >= 2872);
  # 2048 is always 4-5% slower than unmasked. Both variants are registered
  # and `kv_bkv(S)` picks per shape (static at trace). `DT_OURS_KV_BKV` pins one.
  def mk_kv(bkv_kv):
    def fn_kv(query: jax.Array, key: jax.Array, value: jax.Array,
              kv_len: jax.Array) -> jax.Array:
      return csa.attention(
          query, key, value, scale=None, block_q=bq,
          block_kv=bkv_kv, block_kv_compute=bkv_kv,
          use_fixed_m=fixed_m, qk_fp8=QK_FP8, pv_fp8=PV_FP8, kv_len=kv_len[0])
    return torch.tpu.pallas.jax_op(name + f"_kvlen{bkv_kv}", fn_kv)
  op_kv = mk_kv(2048)
  op_kv4 = mk_kv(4096)
  # jax_op's default fake kernel runs a full, uncached jax.export of the
  # kernel every time Dynamo traces a call, only to read the output shape.
  # The output has the query's shape and dtype. Bitwise identical output;
  # warm run 0 -0.5 s, cold -1.0 s on Pika 480p/121 (c670).
  @op.register_fake
  def _fake(query, key, value):
    return torch.empty_like(query, memory_format=torch.contiguous_format)

  for o in (op_kv, op_kv4):
    o.register_fake(lambda query, key, value, kv_len:
                    torch.empty_like(query, memory_format=torch.contiguous_format))
  _REGISTERED[key] = op
  _REGISTERED[key + ("kv",)] = op_kv
  _REGISTERED[key + ("kv4",)] = op_kv4
  return op


QSLAB_V = 0  # set eagerly by text_bucket_tt (bulk video rows)


def _qslab_cuts(S: int):
  """Row cuts matching text_bucket_tt's K-slab pipeline, or None."""
  if os.environ.get("DT_QSLAB_ATTN") != "1":
    return None
  k = int(os.environ.get("DT_POST_ATTN_SLABS", "2"))
  if k <= 2:
    return None
  V = QSLAB_V
  if V <= 0:
    return None
  al = int(os.environ.get("DT_POST_ATTN_ALIGN", "4096"))
  step = max(al, ((V // k) // al) * al)
  return [i * step for i in range(k)] + [S]


def run_qslab_item(pkg, idx: int):
  """Execute one Q-slab attention call from a lazy package, returning `(B, L_i, H*D)`."""
  _, q_src, key, value, kv, op_fn, cuts, q_dtype = pkg
  qi = q_src[idx] if isinstance(q_src, list) else q_src[:, :, cuts[idx]:cuts[idx + 1]]
  fn = op_fn[idx] if isinstance(op_fn, (list, tuple)) else op_fn
  o = fn(qi, key, value, kv) if kv is not None else fn(qi, key, value)
  return o.transpose(1, 2).flatten(2, 3).to(q_dtype)


def run_qslab_item_bhsd(pkg, idx: int):
  """Execute one Q-slab attention call returning `(B, H_loc, L_i, D)` in `q_dtype`."""
  _, q_src, key, value, kv, op_fn, cuts, q_dtype = pkg
  qi = q_src[idx] if isinstance(q_src, list) else q_src[:, :, cuts[idx]:cuts[idx + 1]]
  fn = op_fn[idx] if isinstance(op_fn, (list, tuple)) else op_fn
  o = fn(qi, key, value, kv) if kv is not None else fn(qi, key, value)
  return o.to(q_dtype)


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
    op = _op_for(BQ, BKV, fixed_m)   # the only config used; register before compiling
    op_kv = _REGISTERED[(BQ, BKV, fixed_m, QK_FP8, PV_FP8, "kv")]
    op_kv4 = _REGISTERED[(BQ, BKV, fixed_m, QK_FP8, PV_FP8, "kv4")]
  except Exception as exc:  # noqa: BLE001
    verbose(f"  [ours] registration failed: {type(exc).__name__}: "
            f"{' '.join(str(exc).split())[:160]}", flush=True)
    return False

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
      if fixed_m:
        mean = (key.float().sum(dim=-2, keepdim=True) / kv.float()).to(key.dtype)
        key = torch.where(keep, key - mean, torch.zeros((), dtype=key.dtype, device=key.device))
      query = torch.where(keep, query, torch.zeros((), dtype=query.dtype, device=query.device))
      value = torch.where(keep, value, torch.zeros((), dtype=value.dtype, device=value.device))
      okv = op_kv4 if kv_bkv(key.shape[-2]) == 4096 else op_kv
      _cuts = _qslab_cuts(query.shape[-2]) if tracing else None
      if SPARSE_OP is not None and query.shape[-2] == SPARSE_SEQ:
        if (_cuts is not None and SPARSE_SLAB_OPS is not None
            and len(SPARSE_SLAB_OPS) == len(_cuts) - 1):
          okv = tuple(s if s is not None else okv for s in SPARSE_SLAB_OPS)
        else:
          return SPARSE_OP(query, key, value, kv).transpose(1, 2)
      if _cuts is not None:
        if os.environ.get("DT_QSLAB_INTERLEAVE") == "1":
          return ("qslab_lazy", query, key, value, kv, okv, _cuts, query.dtype)
        return [(okv[i] if isinstance(okv, tuple) else okv)(
                    query[:, :, a:b], key, value, kv).transpose(1, 2)
                for i, (a, b) in enumerate(zip(_cuts[:-1], _cuts[1:]))]
      return okv(query, key, value, kv).transpose(1, 2)
    if TRIPWIRE and max(query.shape) > 1000:   # skip the 56-token text refiner
      m = None if attn_mask is None else tuple(attn_mask.shape)
      raise RuntimeError(
          f"[ours tripwire] dispatch reached. q={tuple(query.shape)} "
          f"k={tuple(key.shape)} tracing={tracing} mask={m} "
          f"causal={is_causal} dropout={dropout_p}")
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
      return original(query, key, value, attn_mask=attn_mask,
                      dropout_p=dropout_p, is_causal=is_causal, **kwargs)
    # Match the torchax call exactly (`torchax_pipeline.py`): block 2048/2048,
    # use_fixed_m=True, plus `k = k - mean(k, axis=-2)` beforehand. The two go
    # together: fixed-m's no-flush guarantee presumes a k-smoothed key.
    #
    # Layout: diffusers passes `(B, seq, heads, dim)` but `kernels/splash.py`
    # expects `(B, heads, seq, dim)`, so transpose. Key centering must then
    # run along `dim=-2` (the sequence axis after the transpose).
    if not already_bhsd:
      query = query.transpose(1, 2)
      key = key.transpose(1, 2)
      value = value.transpose(1, 2)
    if fixed_m:
      key = key - key.mean(dim=-2, keepdim=True)
    if not tracing:
      state["n"] += 1
      if state["n"] <= 2:
        verbose(f"  [ours] hit {state['n']}, q={tuple(query.shape)} "
                f"block=({BQ},{BKV}) fallbacks={state['fallback']}",
                flush=True)
    # Sparse attention (`--sparse-window`, see sparse_attn_tt). Read this
    # module's global SPARSE_OP rather than another module's dict: Dynamo
    # only guards on globals the function reads directly, otherwise it would
    # reuse the dense program. ref2va's token_refiner (7,183 tokens) also
    # reaches here but its length differs from SPARSE_SEQ, so it stays dense.
    _cuts = _qslab_cuts(query.shape[-2]) if tracing else None
    _op_use = op
    if SPARSE_OP is not None and query.shape[-2] == SPARSE_SEQ:
      if (_cuts is not None and SPARSE_SLAB_OPS is not None
          and len(SPARSE_SLAB_OPS) == len(_cuts) - 1):
        _op_use = tuple(s if s is not None else op for s in SPARSE_SLAB_OPS)
      else:
        return SPARSE_OP(query, key, value).transpose(1, 2)
    # Back to `(B, seq, heads, dim)` for the caller.
    if _cuts is not None:
      if os.environ.get("DT_QSLAB_INTERLEAVE") == "1":
        return ("qslab_lazy", query, key, value, None, _op_use, _cuts, query.dtype)
      return [(_op_use[i] if isinstance(_op_use, tuple) else _op_use)(
                  query[:, :, a:b], key, value).transpose(1, 2)
              for i, (a, b) in enumerate(zip(_cuts[:-1], _cuts[1:]))]
    return op(query, key, value).transpose(1, 2)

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

    def _bhsd_call(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
      kvmask = (attention_mask is not None and attention_mask.numel() == 1
                and not attention_mask.dtype.is_floating_point)
      if isinstance(hidden_states, list):
        # Slab-carried QKV path (`DT_SLAB_CARRY=1` / `DT_TT_FSDP=1`): `hidden_states`
        # arrives as `k` slabs `[(B, s_i, C), ...]`, avoiding full-sequence Q concat;
        # only K and V are concatenated on each rank's local heads.
        slabs = hidden_states
        k_n = len(slabs)
        cuts = [0]
        for s_t in slabs:
          cuts.append(cuts[-1] + s_t.shape[1])
        S_tot = cuts[-1]
        dev = slabs[0].device
        q_dtype = slabs[0].dtype
        cos128 = sin128 = cos_b = sin_b = None
        use_full_rope = False
        rotary_dim = 0
        if rotary_emb is not None:
          cos, sin = rotary_emb
          rotary_dim = cos.shape[-1]
          if bhsd_mode == "full" and _rot_tpu is not None and rotary_dim == 96:
            use_full_rope = True
            cos128 = torch.nn.functional.pad(cos.to(q_dtype), (0, 32), value=1.0)[None, None, :, :]
            sin128 = torch.nn.functional.pad(sin.to(q_dtype), (0, 32), value=0.0)[None, None, :, :]
          else:
            cos_b = cos.to(q_dtype)[None, None, :, :]
            sin_b = sin.to(q_dtype)[None, None, :, :]
        qs, ks, vs = [], [], []
        for idx, xi in enumerate(slabs):
          a, b = cuts[idx], cuts[idx + 1]
          if attn.fused_projections:
            qi, ki, vi = attn.to_qkv(xi).chunk(3, dim=-1)
          else:
            qi = attn.to_q(xi)
            ki = attn.to_k(xi)
            vi = attn.to_v(xi)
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
        if kvmask:
          kv = attention_mask.reshape(1).to(torch.int32)
          a_last, b_last = cuts[-2], cuts[-1]
          keep_last = (torch.arange(a_last, b_last, device=dev) < kv)[None, None, :, None]
          z = torch.zeros((), dtype=ks[0].dtype, device=dev)
          ks[-1] = torch.where(keep_last, ks[-1], z)
          qs[-1] = torch.where(keep_last, qs[-1], z)
          vs[-1] = torch.where(keep_last, vs[-1], z)
          if fixed_m:
            k_sum = ks[0].float().sum(dim=-2, keepdim=True)
            for ki in ks[1:]:
              k_sum = k_sum + ki.float().sum(dim=-2, keepdim=True)
            mean = (k_sum / kv.float()).to(ks[0].dtype)
            ks_c = [ki - mean for ki in ks[:-1]] + [torch.where(keep_last, ks[-1] - mean, z)]
            key = torch.cat(ks_c, dim=2)
          else:
            key = torch.cat(ks, dim=2)
          value = torch.cat(vs, dim=2)
          okv = op_kv4 if kv_bkv(S_tot) == 4096 else op_kv
        else:
          kv = None
          key = torch.cat(ks, dim=2)
          if fixed_m:
            key = key - key.mean(dim=-2, keepdim=True)
          value = torch.cat(vs, dim=2)
          okv = op
        if SPARSE_SLAB_OPS is not None and S_tot == SPARSE_SEQ and len(SPARSE_SLAB_OPS) == k_n:
          okv = tuple(s if s is not None else okv for s in SPARSE_SLAB_OPS)
        if os.environ.get("DT_QSLAB_INTERLEAVE") == "1":
          return ("qslab_lazy", qs, key, value, kv, okv, cuts, q_dtype)
        return [
            ((okv[i] if isinstance(okv, tuple) else okv)(qs[i], key, value, kv)
             if kv is not None else
             (okv[i] if isinstance(okv, tuple) else okv)(qs[i], key, value))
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
      # Transpose to (B, H, S, D) immediately so norm_q, norm_k and RoPE
      # operate on (S, D) 2D tiles matching the VPU/HBM (8, 128) sublane x lane layout.
      query = query.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
      key = key.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
      value = value.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
      query = attn.norm_q(query)
      key = attn.norm_k(key)
      if rotary_emb is not None:
        cos, sin = rotary_emb
        rotary_dim = cos.shape[-1]
        if bhsd_mode == "full" and _rot_tpu is not None and rotary_dim == 96 and query.shape[-1] == 128:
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
      out = dispatch(
          query, key, value, attn_mask=attention_mask if kvmask else None,
          dropout_p=0.0, is_causal=False, _already_bhsd=True,
      )
      if isinstance(out, tuple) and len(out) == 8 and out[0] == "qslab_lazy":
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

  verbose("  [ours] attention routed to this repo's Pallas kernel", flush=True)
  return True
