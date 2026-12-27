# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Custom Pallas flash attention kernel for TPU.

A hand-written Pallas kernel using ``exp2`` fused softmax, ``fori_loop`` KV
tiling, and a hybrid per-head fixed-m / online softmax. One kernel body
(``_flash_attention_kernel``) serves both the normalized production path
and the ring-attention residual path via a compile-time ``emit_residuals``
flag. Two device-local entry points wrap it: ``attention`` returns the
normalized output, ``residual_attention`` the unnormalized partials a ring
merges across KV shards. Neither knows about a mesh or a runtime: callers
own the ``shard_map`` and the collectives around them.

The host-side derivation of the fixed-m bound lives in
``fixed_m_bound``; this module only consumes the
``(2, heads)`` prefetch operand it produces.
"""

import functools
import math
import os
from typing import Any

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from . import fixed_m_bound
from . import fp8_cast

DEFAULT_MASK_VALUE = -0.7 * float(np.finfo(np.dtype("float32")).max)
NUM_SUBLANES = 8
NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))


# `DT_SPLASH_UNROLL=0`: keep the kv sub-block loops as loops instead of
# unrolling them (smaller kernel to compile; see `explorations/h3_image/compile`).
UNROLL = os.environ.get("DT_SPLASH_UNROLL", "1") == "1"


def _use_vmem_scratch_default() -> bool:
  return os.environ.get("DT_SPLASH_VMEM_SCRATCH", "1") == "1"


def _use_cost_estimate_default() -> bool:
  return os.environ.get("DT_SPLASH_COST_ESTIMATE", "1") == "1"


def _use_parallel_q_default() -> bool:
  return os.environ.get("DT_SPLASH_PARALLEL_Q", "1") == "1"


def _use_in_vmem_transpose_default() -> bool:
  return os.environ.get("DT_SPLASH_IN_VMEM_T", "1") == "1"


def _static_m_fixed_only_default(qk_fp8: bool, head_dim: int) -> bool:
  """Whether proven `static_m` switches to the separate `fixed_m_only` kernel.

  On v6e, VAE (`head_dim <= 64`), and `qk_fp8`, `fixed_m_only=True` wins
  (`-0.5` to `-0.8 s`). On v7x BF16 DiT (`head_dim == 128`), keeping the
  shared hybrid kernel (`fixed_m_only=False`) avoids a `+1.3 s` Mosaic
  schedule regression while still skipping all K-centering and runtime Q/K
  norm reductions across proven blocks (and sharing one kernel across all 50
  blocks). Override with `DT_SPLASH_STATIC_M_FIXED_ONLY=0|1|auto`.
  """
  v = os.environ.get("DT_SPLASH_STATIC_M_FIXED_ONLY", "auto").strip().lower()
  if v in ("1", "true", "yes"):
    return True
  if v in ("0", "false", "no"):
    return False
  if head_dim <= 64 or qk_fp8:
    return True
  try:
    kind = jax.devices()[0].device_kind.lower()
    if "7x" in kind or "v7" in kind:
      return False
  except Exception:  # noqa: BLE001
    pass
  if os.environ.get("TORCH_TPU_TOPOLOGY", "").count(",") == 3:
    return False
  return True


def _fixed_only_mode_default() -> str:
  # "0" (default): single hybrid pallas_call (no kConditional barrier for LHS).
  # "force": single branch-free fixed_m_only pallas_call (no kConditional; caller
  #   guarantees all heads satisfy the fixed-m bound, e.g. QK-normed DiTs).
  # "cond": runtime lax.cond dispatch (safe fallback, but blocks XLA LHS overlap).
  return os.environ.get("DT_SPLASH_FIXED_ONLY", "0").strip().lower()


@functools.cache
def _splash_vmem_limit_bytes() -> int:
  """Mosaic scoped-VMEM ceiling per pallas_call, adapted to the device.

  Set to 2x physical core VMEM: 720p tiles need ~57 MiB, above the
  32 MiB Mosaic default on libtpu >= 0.0.41. Scales across generations.

  The effective ceiling for a `pallas_call` is its own
  `vmem_limit_bytes` if set, else `xla_tpu_scoped_vmem_limit_kib` if set,
  else 32 MiB (verified on v6e). The per-op value always wins.

  Returns:
    The scoped-VMEM limit in bytes.
  """
  devices = jax.devices()
  if devices and devices[0].platform == "tpu":
    vmem_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes)
  else:
    vmem_bytes = 64 * 2**20  # v7-sized fallback for CPU-only tracing.
  return 2 * vmem_bytes


def _splash_llo_flags(
    head_dim: int, fixed_m_only: bool = False
) -> dict[str, Any] | None:
  """Mosaic ``CompilerParams.flags`` for Splash attention.

  Hybrid blocks (``fixed_m_only=False``) and non-128 head dims (e.g. VAE)
  always keep the default ``XLA_TPU_FORCE_LP_LLO_SCHEDULER=True``. For
  ``fixed_m_only=True`` with ``head_dim == 128``, ``DT_SPLASH_SM_LLO`` selects:
    - ``""`` / ``"base"``: ``{"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True}``
    - ``"no_lp"``: ``None`` (omit ``XLA_TPU_FORCE_LP_LLO_SCHEDULER``)
  """
  default = {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True}
  if head_dim != 128 or not fixed_m_only:
    return default
  raw = os.environ.get("DT_SPLASH_SM_LLO", "").strip()
  low = raw.lower()
  if low in ("", "base"):
    return default
  if low == "no_lp":
    return None
  raise ValueError(
      f"Invalid DT_SPLASH_SM_LLO={raw!r}; expected 'base' or 'no_lp'"
  )


def _exp2(x: jax.Array) -> jax.Array:
  return jnp.exp2(x)


# Tried: exp2 in bf16 inside the fixed-m body (lossy; not adopted, 11-01).


# Tried: folding RoPE into this kernel. Slower (23.20 vs 22.04 ms per call
# on v7x-8): K is re-rotated once per q-block, so the fold repeats work that
# a single pass outside the kernel does once.


# pylint: disable=too-few-public-methods
class BlockSizes:
  """Pallas grid tiling for one splash-attention call.

  Attributes:
    block_q: Query rows per grid step.
    block_kv: Key/value rows per grid step.
    block_kv_compute: Key/value rows per inner compute step; defaults
      to ``block_kv``, i.e. one compute step per KV tile.
  """

  __slots__ = ("block_q", "block_kv", "block_kv_compute")

  def __init__(
      self, block_q: int, block_kv: int, block_kv_compute: int | None = None
  ):
    self.block_q = block_q
    self.block_kv = block_kv
    self.block_kv_compute = (
        block_kv_compute if block_kv_compute is not None else block_kv
    )


# pylint: disable=too-many-statements
def _flash_attention_kernel(
    mk_ref: Any,  # (2, num_heads) f32 prefetch: [0]=ceil(CS bound), [1]=flag
    q_ref: Any,  # (bq, head_dim_qk) bf16 (or e4m3 when quantized outside)
    k_ref: Any,  # (bkv, head_dim_qk) bf16 (ditto)
    v_ref: Any,  # (bkv, head_dim_v) bf16
    *refs: Any,  # (m, l, o) cross-j scratch then the real outputs
    mask_value: float,
    grid_width: int,
    bkv: int,
    bkv_compute: int,
    head_dim_v: int,
    kv_seq_len: int,
    use_fixed_m: bool,
    emit_residuals: bool,
    dynamic_kv: bool = False,
    kv_mask_all: bool = False,
    kv_mask_last_only: bool = False,
    unroll: bool | None = None,
    pv_fp8: bool = False,
    pv_recenter: float = fixed_m_bound.FIXED_M_RECENTER_E5M2,
    use_vmem_scratch: bool = False,
    fixed_m_only: bool = False,
    transpose_out: bool = False,
    static_m: float | None = None,
) -> None:
  """Hybrid fixed-m / online-softmax flash attention over one (h, i) tile.

  One body serves both output modes; ``emit_residuals`` is compile-time
  (bound via ``functools.partial``), so the epilogue branch resolves at
  trace with no runtime cost:

    - False: normalize ``o / l`` and write the attention output.
    - True (ring): emit unnormalized ``o`` and running ``(m, l)`` at
      ``log2`` scale for an outer LSE-merge across KV shards.

  With ``use_fixed_m``, per-head flag ``mk_ref[1]`` routes in-window heads
  onto the fixed-m fast path (``m`` = integral CS bound, no reduce_max /
  alpha-rescale); outliers keep online softmax. Under ``emit_residuals`` a
  fixed head's ``m`` is an upper BOUND not the rowmax, so the merge must be
  m-invariant (LSE space). Matmuls: bf16 x bf16 (or fp8 when ``qk_fp8`` /
  ``pv_fp8`` are set), f32 accumulate.
  """
  float32 = jnp.float32
  unroll = UNROLL if unroll is None else unroll
  recenter = pv_recenter if pv_fp8 else fixed_m_bound.FIXED_M_RECENTER
  c_online = fixed_m_bound.FIXED_M_RECENTER_E5M2 if pv_fp8 else 0.0
  v_scale_row = 3 if dynamic_kv else 2
  # Pallas passes inputs, then outputs, then scratch refs positionally.
  # When `use_vmem_scratch` is True, `(m, l, o)` live in explicit `pltpu.VMEM`
  # scratch_shapes (after `out_refs`) instead of dummy HBM outputs.
  # When `fixed_m_only` is also True (and not emitting residuals), `m_scratch`
  # is never read or written and is omitted from VMEM completely.
  drop_m_scratch = fixed_m_only and use_vmem_scratch and not emit_residuals
  if drop_m_scratch:
    *out_refs, l_scratch_ref, o_scratch_ref = refs
    m_scratch_ref = None
  elif use_vmem_scratch:
    *out_refs, m_scratch_ref, l_scratch_ref, o_scratch_ref = refs
  else:
    m_scratch_ref, l_scratch_ref, o_scratch_ref, *out_refs = refs
  head_dim_v_repeats, rem = divmod(head_dim_v, NUM_SUBLANES)
  if rem != 0:
    raise NotImplementedError(
        f"{head_dim_v=} should be a multiple of {NUM_SUBLANES}"
    )
  sv_dims = (((0,), (0,)), ((), ()))  # V . s contracts over the kv sub-block.

  h = pl.program_id(0)
  j = pl.program_id(2)

  # Per-head dispatch via scalar prefetch; branch at body level only
  # (per-step conditionals are far more expensive).
  is_fixed = True if fixed_m_only else (mk_ref[1, h] > 0.5 if use_fixed_m else False)

  @pl.when(j == 0)
  def init():
    o_scratch_ref[...] = jnp.zeros_like(o_scratch_ref)
    l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
    if not drop_m_scratch:
      if use_fixed_m:

        @pl.when(is_fixed)
        def init_fixed():
          # m = the head's integral Cauchy-Schwarz bound, prefetched as a
          # scalar. Deriving it per q-row in-kernel would expand the whole
          # (bq, head_dim) tile to f32 and reduce it on every (head,
          # q-block) — costly in bf16 and far worse when q_ref is e4m3.
          # The per-head max is a valid m for every row in the tile: the
          # eligibility gate already bounds it inside the no-flush window
          # (see FIXED_M_SAFE_BOUND), and m is a common scale that
          # cancels in o/l. Stored as (m - C) so the hot loop stays
          # exp2(qk - m), or (m + c_online - recenter) for pv_fp8 so the
          # online last-block transition aligns scales identically.
          m_init = (
              mk_ref[0, h] + (c_online - recenter)
              if pv_fp8
              else mk_ref[0, h] - fixed_m_bound.FIXED_M_RECENTER
          )
          m_scratch_ref[...] = jnp.full_like(m_scratch_ref, m_init)

        @pl.when(jnp.logical_not(is_fixed))
        def init_online():
          m_scratch_ref[...] = jnp.full_like(m_scratch_ref, mask_value)

      else:
        m_scratch_ref[...] = jnp.full_like(m_scratch_ref, mask_value)

  def _update(slice_k, fixed: bool, mask_start=None):
    """One KV sub-block update; ``fixed`` selects the softmax variant.

    Bit-identical arithmetic for the normalized and residual paths — the
    two output modes diverge only in the epilogue, never here.

    ``mask_start`` (dynamic_kv only): the sub-block's first kv position.
    Rows at or past the runtime kv length (``mk_ref[2, 0]``) score
    ``mask_value``, so a padded sequence attends exactly like the
    unpadded one.
    """
    q = q_ref[...]  # (bq, head_dim) bf16 or e4m3
    k_chunk = k_ref[slice_k, :]  # (bkv_compute, head_dim) bf16 or e4m3
    v_chunk = v_ref[slice_k, :]  # (bkv_compute, head_dim_v) bf16 or e4m3
    # QK matmul: bf16/e4m3 -> f32 accumulate, (bkv_compute, bq).
    qk = lax.dot_general(
        k_chunk, q, NT_DIM_NUMBERS, preferred_element_type=float32
    )
    if mask_start is not None:
      pos = mask_start + lax.broadcasted_iota(jnp.int32, qk.shape, 0)
      qk = jnp.where(pos < mk_ref[2, 0].astype(jnp.int32), qk, mask_value)

    if fixed:
      # Fixed m is a per-head constant (or compile-time literal when static_m
      # is proven from RMSNorm weights): no reduce_max and no alpha rescale.
      m_shift = (
          float(static_m - recenter)
          if static_m is not None
          else (mk_ref[0, h] - recenter)
      )
      s_curr = _exp2(qk - m_shift)
      s_cast = s_curr.astype(jnp.float8_e5m2 if pv_fp8 else jnp.bfloat16)
      # l comes from an f32 VPU reduce, not the textbook "append a ones
      # row to V and read l out of the PV matmul": s never leaves VREGs,
      # so the reduce is register work rather than a pass over the tile,
      # while the ones row pushes head_dim_v 128 -> 129 into a worse MXU
      # tile. Measured 21.87 ms (this) vs 22.61 (matmul) vs 23.02 (bf16).
      l_curr = s_curr.sum(axis=0, keepdims=True).astype(float32)
      o_curr = lax.dot_general(
          v_chunk, s_cast, sv_dims, preferred_element_type=float32
      )
      # o_prev read here, not before the matmuls: a longer live range
      # costs VMEM pressure across both dots.
      o_scratch_ref[:] = o_scratch_ref[:] + o_curr
      l_scratch_ref[...] = l_scratch_ref[...] + l_curr
      return

    # Online softmax update (all f32).
    m_prev, l_prev = m_scratch_ref[...], l_scratch_ref[...]
    m_curr = qk.max(axis=0)[None, :]
    m_next = jnp.maximum(m_prev, m_curr)
    s_curr = (
        _exp2(qk - (m_next[0:1] - c_online))
        if pv_fp8
        else _exp2(qk - m_next[0:1])
    )
    # Explicit cast: E5M2 P x E4M3 V when pv_fp8, else BF16 PV.
    s_cast = s_curr.astype(jnp.float8_e5m2 if pv_fp8 else jnp.bfloat16)
    l_curr = s_curr.sum(axis=0, keepdims=True)
    alpha = jnp.exp2(m_prev - m_next)
    o_curr = lax.dot_general(
        v_chunk,
        s_cast,
        sv_dims,
        preferred_element_type=float32,
    )
    # alpha[0:1] rescales the running o to the new max before adding.
    o_scratch_ref[:] = alpha[0:1, ...] * o_scratch_ref[:] + o_curr
    m_scratch_ref[...], l_scratch_ref[...] = m_next, l_curr + alpha * l_prev

  def _compute_body(fixed: bool):
    def compute_body(kv_compute_index, _):
      _update(pl.ds(kv_compute_index * bkv_compute, bkv_compute), fixed)

    return compute_body

  compute_online = _compute_body(False)

  def compute_masked(kv_compute_index, _):
    start = kv_compute_index * bkv_compute
    _update(pl.ds(start, bkv_compute), False, mask_start=j * bkv + start)

  def last_compute_body(kv_compute_index):
    # Final partial sub-block when kv_seq_len % bkv_compute != 0.
    slice_len = kv_seq_len % bkv_compute
    start = kv_compute_index * bkv_compute
    _update(pl.ds(start, slice_len), False,
            mask_start=(j * bkv + start) if dynamic_kv else None)

  assert bkv % bkv_compute == 0

  def _run_main(body_fn):
    lax.fori_loop(0, bkv // bkv_compute, body_fn, None, unroll=unroll)

  def _run_last():
    # The last KV block always runs the online body (see the note below).
    body = compute_masked if dynamic_kv else compute_online
    if kv_seq_len % bkv == 0:
      lax.fori_loop(0, bkv // bkv_compute, body, None, unroll=unroll)
    else:
      # The last iter may contain padding; handle it separately.
      remain = kv_seq_len % bkv
      iters = (remain + bkv_compute - 1) // bkv_compute
      if remain % bkv_compute == 0:
        lax.fori_loop(0, iters, body, None, unroll=unroll)
      else:
        lax.fori_loop(0, iters - 1, body, None, unroll=unroll)
        last_compute_body(iters - 1)

  if fixed_m_only:
    compute_fixed = _compute_body(True)

    def compute_fixed_masked(kv_compute_index, _):
      start = kv_compute_index * bkv_compute
      _update(pl.ds(start, bkv_compute), True, mask_start=j * bkv + start)

    def last_compute_fixed(kv_compute_index):
      slice_len = kv_seq_len % bkv_compute
      start = kv_compute_index * bkv_compute
      _update(
          pl.ds(start, slice_len),
          True,
          mask_start=(j * bkv + start) if dynamic_kv else None,
      )

    def _run_last_fixed():
      body_f = compute_fixed_masked if dynamic_kv else compute_fixed
      if kv_seq_len % bkv == 0:
        lax.fori_loop(0, bkv // bkv_compute, body_f, None, unroll=unroll)
      else:
        remain = kv_seq_len % bkv
        iters = (remain + bkv_compute - 1) // bkv_compute
        if remain % bkv_compute == 0:
          lax.fori_loop(0, iters, body_f, None, unroll=unroll)
        else:
          lax.fori_loop(0, iters - 1, body_f, None, unroll=unroll)
          last_compute_fixed(iters - 1)

    if dynamic_kv and kv_mask_all:

      @pl.when(j != grid_width - 1)
      def body_fixed_all_masked():
        _run_main(compute_fixed_masked)

      @pl.when(j == grid_width - 1)
      def last_body_fixed_masked():
        _run_last_fixed()
    elif dynamic_kv and not kv_mask_last_only:
      has_pad = (j + 1) * bkv > mk_ref[2, 0].astype(jnp.int32)

      @pl.when((j != grid_width - 1) & has_pad)
      def body_fixed_dyn_masked():
        _run_main(compute_fixed_masked)

      @pl.when((j != grid_width - 1) & jnp.logical_not(has_pad))
      def body_fixed_dyn_clean():
        _run_main(compute_fixed)

      @pl.when(j == grid_width - 1)
      def last_body_fixed_dyn():
        _run_last_fixed()
    elif dynamic_kv:

      @pl.when(j != grid_width - 1)
      def body_fixed_last_only():
        _run_main(compute_fixed)

      @pl.when(j == grid_width - 1)
      def last_body_fixed_last_only():
        _run_last_fixed()
    elif kv_seq_len % bkv == 0:
      _run_main(compute_fixed)
    else:

      @pl.when(j != grid_width - 1)
      def body_fixed_only():
        _run_main(compute_fixed)

      @pl.when(j == grid_width - 1)
      def last_body_fixed_only():
        _run_last_fixed()
  else:
    # dynamic_kv: a non-last block that reaches past the runtime kv length
    # runs the masked online body for every head, like the last block does
    # (exact for fixed heads too, see below). Blocks wholly before it are
    # untouched, so an unpadded call compiles to the same schedule.
    if dynamic_kv and kv_mask_all:
      # One masked online body for every non-last block, no branch. The
      # branching form below cost 2.4-3.4x at 12 heads x 16448 on a v6e
      # (10.35 / 11.07 ms against 4.34 / 3.23 unmasked, without / with
      # fixed-m); this is 4.90 ms for both. A fixed-m masked body beside the
      # online one degrades the schedule the same way (8.91 ms).

      @pl.when(j != grid_width - 1)
      def body_all_masked():
        _run_main(compute_masked)

      clean = False
    elif dynamic_kv and not kv_mask_last_only:
      has_pad = (j + 1) * bkv > mk_ref[2, 0].astype(jnp.int32)
      clean = jnp.logical_not(has_pad)

      @pl.when((j != grid_width - 1) & has_pad)
      def body_masked():
        _run_main(compute_masked)
    else:
      clean = True

    if use_fixed_m:
      compute_fixed = _compute_body(True)

      @pl.when((j != grid_width - 1) & clean & is_fixed)
      def body_fixed():
        _run_main(compute_fixed)

      @pl.when((j != grid_width - 1) & clean & jnp.logical_not(is_fixed))
      def body_online():
        _run_main(compute_online)

    else:

      @pl.when((j != grid_width - 1) & clean)
      def body():
        _run_main(compute_online)

    # Last KV block runs online for EVERY head (exact: fixed heads arrive at
    # scale 2^-m with m_scratch=m, which alpha-rescale absorbs). Must be a
    # single body: a dual fixed+online last branch degrades the Mosaic
    # schedule ~2.5x at most KV edge widths.
    @pl.when(j == grid_width - 1)
    def last_body():
      _run_last()

  @pl.when(j == grid_width - 1)
  def end():
    if emit_residuals:
      # Emit unnormalized o and running (m, l); caller slices m/l row 0.
      o_out_ref, m_out_ref, l_out_ref = out_refs
      if pv_fp8:
        o_out_ref[...] = o_scratch_ref[...] * mk_ref[v_scale_row, h]
        m_out_ref[...] = m_scratch_ref[...] - c_online
      else:
        o_out_ref[...] = o_scratch_ref[...]
        m_out_ref[...] = m_scratch_ref[...]
      l_out_ref[...] = l_scratch_ref[...]
    else:
      # Normalize by l. The scratch tile is (NUM_SUBLANES, bq) and the
      # output is (head_dim_v, bq), so the inverse is stacked
      # ``head_dim_v_repeats`` times. ``pltpu.repeat`` did this until jax
      # 0.11; a concatenate of the same copies is what it lowered to.
      (o_ref,) = out_refs
      l = l_scratch_ref[...]
      num = mk_ref[v_scale_row, h] if pv_fp8 else 1.0
      l_inv = jnp.concatenate([num / l] * head_dim_v_repeats, axis=0)
      o_norm = (o_scratch_ref[...] * l_inv).astype(o_ref.dtype)
      o_ref[...] = o_norm.T if transpose_out else o_norm


def _splash_attention_forward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mk: jax.Array,
    block_sizes: BlockSizes,
    *,
    q_seq_len: int | None = None,
    kv_seq_len: int | None = None,
    dynamic_kv: bool = False,
    kv_mask_all: bool = False,
    kv_mask_last_only: bool = False,
    use_fixed_m: bool = False,
    emit_residuals: bool = False,
    qk_fp8: bool = False,
    pv_fp8: bool = False,
    pv_recenter: float = fixed_m_bound.FIXED_M_RECENTER_E5M2,
    unroll: bool | None = None,
    use_vmem_scratch: bool = False,
    use_cost_estimate: bool | None = None,
    fixed_m_only: bool = False,
    transpose_out: bool = False,
    static_m: float | None = None,
):
  """Runs the fused splash kernel over ``(heads, seq, dim)`` q/k/v.

  Args:
      q: ``(num_heads, seq_q, head_dim)`` — already scaled by
          ``scale * log2(e)`` and cast to bf16.
      k, v: ``(num_kv_heads, seq_kv, head_dim)`` bf16.
      mk: ``(2, num_heads)`` f32 fixed-m prefetch operand (row 0 =
          integral CS bound used as m, row 1 = eligibility flag); a
          ``(2, 1)`` zeros placeholder when ``use_fixed_m`` is off.
      block_sizes: kernel block sizes (clamped to seq by the caller).
      q_seq_len, kv_seq_len: unpadded lengths (default to the padded
          shapes).
      use_fixed_m: hybrid fixed-m softmax (see the kernel docstring).
      emit_residuals: when True return unnormalized ``(o, m, l)`` for an
          outer ring LSE-merge instead of the normalized output.
      qk_fp8: E4M3 Q/K into the QK dot.

  Returns:
      If ``emit_residuals``: ``(o_unnorm, m, l)`` where ``o_unnorm`` is
      ``(num_heads, head_dim_v, seq_q)`` f32 and ``m``, ``l`` are
      ``(num_heads, NUM_SUBLANES, seq_q)`` f32. Otherwise the normalized
      output ``(num_heads, head_dim_v, seq_q)`` in ``q.dtype``.
  """
  # Output keeps the caller's dtype: Q is re-cast to E4M3 below and
  # inheriting that would halve output precision.
  compute_dtype = (
      jnp.bfloat16 if (qk_fp8 and q.dtype == jnp.float8_e4m3fn) else q.dtype
  )
  if qk_fp8:
    # E4M3 Q/K into the QK dot; casts sit at tile-load granularity and
    # halve both tiles' bytes. Saturating: post-qk-norm rows are O(1).
    if q.dtype != jnp.float8_e4m3fn:
      q = fp8_cast.quantize_saturating(q)
    if k.dtype != jnp.float8_e4m3fn:
      k = fp8_cast.quantize_saturating(k)
  num_q_heads, padded_q_seq_len, head_dim_qk = q.shape
  head_dim_v = v.shape[-1]
  bq, bkv = block_sizes.block_q, block_sizes.block_kv
  bkv_compute = block_sizes.block_kv_compute
  num_kv_heads = k.shape[0]
  padded_kv_seq_len = k.shape[1]
  # Use original (unpadded) lengths for padding handling inside the kernel.
  actual_q_seq_len = q_seq_len if q_seq_len is not None else padded_q_seq_len
  actual_kv_seq_len = (
      kv_seq_len if kv_seq_len is not None else padded_kv_seq_len
  )
  # GQA broadcast: each q-head reads the kv-head it maps to (MHA has
  # q_heads_per_kv_head == 1, so h // 1 == h — the ring path is MHA).
  q_heads_per_kv_head = num_q_heads // num_kv_heads

  def q_index_map(h, i, j, *_):
    return (h, i, 0)

  def kv_index_map(h, i, j, *_):
    return (h // q_heads_per_kv_head, j, 0)

  def out_index_map(h, i, j, *_):
    return (h, 0, i)

  def out_index_map_t(h, i, j, *_):
    return (h, i, 0)

  in_specs = [
      pl.BlockSpec((None, bq, head_dim_qk), q_index_map),
      pl.BlockSpec((None, bkv, head_dim_qk), kv_index_map),
      pl.BlockSpec((None, bkv, head_dim_v), kv_index_map),
  ]
  operands = [mk, q, k, v]
  # First three outputs are cross-j scratch (a single block reused per
  # head); the rest are the real per-head outputs. Normalized o keeps
  # q.dtype; residual o is f32 (it is merged before any downcast).
  o_out_dtype = jnp.float32 if emit_residuals else compute_dtype
  do_transpose_out = bool(
      transpose_out and not emit_residuals and head_dim_v % 128 == 0
      and bq % NUM_SUBLANES == 0
  )
  drop_m_scratch = fixed_m_only and use_vmem_scratch and not emit_residuals
  if use_vmem_scratch:
    out_shapes = []
    out_specs = []
    if drop_m_scratch:
      scratch_shapes = [
          pltpu.VMEM((NUM_SUBLANES, bq), jnp.float32),
          pltpu.VMEM((head_dim_v, bq), jnp.float32),
      ]
    else:
      scratch_shapes = [
          pltpu.VMEM((NUM_SUBLANES, bq), jnp.float32),
          pltpu.VMEM((NUM_SUBLANES, bq), jnp.float32),
          pltpu.VMEM((head_dim_v, bq), jnp.float32),
      ]
  else:
    out_shapes = [
        jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
        jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
        jax.ShapeDtypeStruct((head_dim_v, bq), jnp.float32),
    ]
    out_specs = [
        pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
        pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
        pl.BlockSpec((head_dim_v, bq), lambda *_: (0, 0)),
    ]
    scratch_shapes = None
  # Index of the first REAL output, after any HBM scratch block above.
  first_out = len(out_shapes)
  if do_transpose_out:
    out_shapes.append(
        jax.ShapeDtypeStruct(
            (num_q_heads, actual_q_seq_len, head_dim_v), o_out_dtype
        )
    )
    out_specs.append(pl.BlockSpec((None, bq, head_dim_v), out_index_map_t))
  else:
    out_shapes.append(
        jax.ShapeDtypeStruct(
            (num_q_heads, head_dim_v, actual_q_seq_len), o_out_dtype
        )
    )
    out_specs.append(pl.BlockSpec((None, head_dim_v, bq), out_index_map))
  if emit_residuals:
    # Extra per-head running max / sum, broadcast over the sublane axis.
    out_shapes += [
        jax.ShapeDtypeStruct(
            (num_q_heads, NUM_SUBLANES, actual_q_seq_len), jnp.float32
        ),
        jax.ShapeDtypeStruct(
            (num_q_heads, NUM_SUBLANES, actual_q_seq_len), jnp.float32
        ),
    ]
    out_specs += [
        pl.BlockSpec((None, NUM_SUBLANES, bq), out_index_map),
        pl.BlockSpec((None, NUM_SUBLANES, bq), out_index_map),
    ]
  # Use actual (unpadded) seq lens with ceiling division.
  grid_width = (actual_kv_seq_len + bkv - 1) // bkv
  grid_height = (actual_q_seq_len + bq - 1) // bq
  grid = (num_q_heads, grid_height, grid_width)

  grid_spec_kwargs: dict[str, Any] = {
      "num_scalar_prefetch": 1,
      "in_specs": in_specs,
      "out_specs": out_specs,
      "grid": grid,
  }
  if scratch_shapes is not None:
    grid_spec_kwargs["scratch_shapes"] = scratch_shapes

  emit_cost = (
      _use_cost_estimate_default()
      if use_cost_estimate is None
      else use_cost_estimate
  )
  pallas_kwargs: dict[str, Any] = {}
  if emit_cost:
    attn_flops = (
        2
        * num_q_heads
        * actual_q_seq_len
        * actual_kv_seq_len
        * (head_dim_qk + head_dim_v)
    )
    attn_transcendentals = num_q_heads * actual_q_seq_len * actual_kv_seq_len
    attn_bytes = (
        num_q_heads * actual_q_seq_len * head_dim_qk * q.dtype.itemsize
        + num_kv_heads * actual_kv_seq_len * head_dim_qk * k.dtype.itemsize
        + num_kv_heads * actual_kv_seq_len * head_dim_v * v.dtype.itemsize
        + num_q_heads * actual_q_seq_len * head_dim_v * jnp.dtype(o_out_dtype).itemsize
    )
    pallas_kwargs["cost_estimate"] = pl.CostEstimate(
        flops=int(attn_flops),
        transcendentals=int(attn_transcendentals),
        bytes_accessed=int(attn_bytes),
    )

  all_out = pl.pallas_call(
      functools.partial(
          _flash_attention_kernel,
          mask_value=DEFAULT_MASK_VALUE,
          grid_width=grid_width,
          bkv=bkv,
          bkv_compute=bkv_compute,
          head_dim_v=head_dim_v,
          kv_seq_len=actual_kv_seq_len,
          use_fixed_m=use_fixed_m,
          emit_residuals=emit_residuals,
          dynamic_kv=dynamic_kv,
          kv_mask_all=kv_mask_all,
          kv_mask_last_only=kv_mask_last_only,
          unroll=unroll,
          pv_fp8=pv_fp8,
          pv_recenter=pv_recenter,
          use_vmem_scratch=use_vmem_scratch,
          fixed_m_only=fixed_m_only,
          transpose_out=do_transpose_out,
          static_m=static_m,
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(**grid_spec_kwargs),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(
              ("parallel", "parallel", "arbitrary")
              if (use_vmem_scratch and _use_parallel_q_default())
              else ("parallel", "arbitrary", "arbitrary")
          ),
          flags=_splash_llo_flags(head_dim_qk, fixed_m_only=fixed_m_only),
          vmem_limit_bytes=_splash_vmem_limit_bytes(),
      ),
      out_shape=out_shapes,
      **pallas_kwargs,
  )(*operands)
  if emit_residuals:
    return all_out[first_out], all_out[first_out + 1], all_out[first_out + 2]
  return all_out[first_out]


def _local_blocks(
    q_seq_len: int,
    kv_seq_len: int,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
) -> BlockSizes:
  """Clamps the requested blocks to one device-local call's extents.

  No physical pad: Mosaic masks partial edge blocks and the kernel slices
  the last sub-block itself (padding cost ~20 ms/step). Clamping keeps an
  oversized block from allocating a full tile; a block equal to the array
  dimension is legal regardless of 8/128 alignment.

  Args:
    q_seq_len: Unpadded query length.
    kv_seq_len: Unpadded key/value length.
    block_q: Requested query block.
    block_kv: Requested key/value block.
    block_kv_compute: Requested key/value compute block.

  Returns:
    The clamped block sizes.
  """
  bkv = min(block_kv, kv_seq_len)
  bkv_compute = min(block_kv_compute, kv_seq_len)
  if bkv % bkv_compute:
    # A short kv (e.g. a few hundred text tokens) can clamp bkv to a
    # length bkv_compute does not divide; fall back to one compute step.
    bkv_compute = bkv
  return BlockSizes(
      block_q=min(block_q, q_seq_len),
      block_kv=bkv,
      block_kv_compute=bkv_compute,
  )


def attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    scale: float | None,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
    use_fixed_m: bool = False,
    qk_fp8: bool = False,
    pv_fp8: bool = False,
    kv_len: jax.Array | None = None,
    kv_mask_all: bool = False,
    kv_mask_last_only: bool = False,
    unroll: bool | None = None,
    use_vmem_scratch: bool | None = None,
    use_cost_estimate: bool | None = None,
    pre_scaled: bool = False,
    k_norm_max: jax.Array | None = None,
    q_norm_max: jax.Array | float | None = None,
    static_m: float | None = None,
    fixed_m_only: bool | str | None = None,
    transpose_out: bool | None = None,
    static_kv_len: int | None = None,
) -> jax.Array:
  """Device-local custom splash attention, normalized.

  ``kv_len`` (optional, a traced int scalar): keys at or past it are
  masked inside the kernel. Lets one compiled program serve every true
  length up to the padded shape -- the padded keys should be zero so the
  fixed-m bound is unaffected.

  Args:
    query: ``(B, heads, seq_q, dim)`` device-local.
    key: ``(B, heads, seq_kv, dim)`` device-local.
    value: ``(B, heads, seq_kv, dim)`` device-local.
    scale: Softmax scale; ``None`` means ``1/sqrt(dim)``.
    block_q: Query block rows (clamped to ``seq_q``).
    block_kv: Key/value block rows (clamped to ``seq_kv``).
    block_kv_compute: MXU compute sub-block over K/V (clamped).
    use_fixed_m: Hybrid fixed-m softmax. The per-head eligibility gate is
      ``fixed_m_bound.FIXED_M_SAFE_BOUND`` over this call's Q and K, whose
      no-flush guarantee presumes the caller k-smoothed ``key``.
    qk_fp8: E4M3 Q/K into the QK dot.
    pv_fp8: E5M2 P x E4M3 V into the PV dot (per-head scaled E4M3 V).
    kv_mask_all: With ``kv_len``, mask every KV block in one body rather
      than branching to a masked body where the padding starts; much
      faster when the padding can start anywhere (see the kernel).

  Returns:
    ``(B, heads, seq_q, dim)`` in ``query``'s dtype.
  """
  if not pre_scaled:
    scale_factor = 1.0 / math.sqrt(query.shape[-1]) if scale is None else scale
    # Fuse scale + log2(e) for exp2-based softmax
    query = query * scale_factor * fixed_m_bound.LOG2_E

  # Per-head fixed-m operands over the local shard. Computed
  # unconditionally; XLA drops it when unused. For pv_fp8, the exact CS
  # gate is tightened to FIXED_M_SAFE_BOUND_E5M2 (29.0) so E5M2 P neither
  # overflows 57344 nor flushes below 2^-14; heads above 29.0 fall back
  # cleanly to exact online softmax.
  pv_recenter = fixed_m_bound.FIXED_M_RECENTER_E5M2
  gate = (
      fixed_m_bound.FIXED_M_SAFE_BOUND_E5M2
      if pv_fp8
      else fixed_m_bound.FIXED_M_SAFE_BOUND
  )
  use_static_m = (
      static_m is not None
      and use_fixed_m
      and not pv_fp8
  )
  if use_static_m:
    # Proven static bound: skip all runtime Q/K norm reductions completely.
    mk_arr = jnp.broadcast_to(
        jnp.array([[float(static_m)], [1.0]], dtype=jnp.float32),
        (2, query.shape[1]),
    )
  else:
    mk_arr = fixed_m_bound.fixed_m_operands(
        query, key, gate=gate, k_norm_max=k_norm_max, q_norm_max=q_norm_max
    )
  if kv_len is not None:
    # Row 2 of the scalar-prefetch operand carries the runtime kv length
    # (float32 holds every length below 2^24 exactly).
    mk_arr = jnp.concatenate(
        [mk_arr, jnp.full((1, mk_arr.shape[1]), kv_len, mk_arr.dtype)], axis=0)
  if pv_fp8:
    value, v_scale_q = fp8_cast.quantize_v_per_head(value, query.shape[1])
    mk_arr = jnp.concatenate([mk_arr, v_scale_q[None, :]], axis=0)

  eff_vmem_scratch = (
      _use_vmem_scratch_default()
      if use_vmem_scratch is None
      else use_vmem_scratch
  )
  eff_transpose_out = (
      _use_in_vmem_transpose_default()
      if transpose_out is None
      else transpose_out
  )
  use_static_fo = (
      use_static_m
      and _static_m_fixed_only_default(qk_fp8, int(query.shape[-1]))
  )
  if use_static_fo:
    fo_mode = "force"
  elif use_static_m:
    fo_mode = "0"
  elif fixed_m_only is None:
    fo_mode = _fixed_only_mode_default()
  elif isinstance(fixed_m_only, bool):
    fo_mode = "force" if fixed_m_only else "0"
  else:
    fo_mode = str(fixed_m_only).strip().lower()
  _is_cond = fo_mode in ("cond", "1", "true")
  _cond_d_ok = (not _is_cond) or (int(query.shape[-1]) == 128 and not pv_fp8)
  _cond_kv_ok = (
      _is_cond and os.environ.get("DT_SPLASH_COND_KVLEN", "0") == "1"
  )
  can_fixed_only = use_fixed_m and (
      use_static_fo
      or ((kv_len is None or _cond_kv_ok) and not kv_mask_all and _cond_d_ok)
  )
  # When keeping the shared hybrid kernel with static_m (`not use_static_fo`),
  # pass `static_m=None` to the kernel body so it reads `mk_ref[0, h]` (100.0)
  # and compiles to the exact same Mosaic kernel as non-static blocks.
  kernel_static_m = float(static_m) if use_static_fo else None

  def _run_vmap(q_in, k_in, v_in, mk_in, f_only: bool):
    def _kernel_3d(q_3d, k_3d, v_3d):
      # vmap strips the batch axis: q_3d is (heads, seq, dim), shape[1]=seq.
      q_orig_len = q_3d.shape[1]
      if static_kv_len is not None and block_kv <= static_kv_len < k_3d.shape[1]:
        kv_orig_len = int(static_kv_len)
      elif static_kv_len is not None and static_kv_len < k_3d.shape[1]:
        k_3d = k_3d[:, :int(static_kv_len), :]
        v_3d = v_3d[:, :int(static_kv_len), :]
        kv_orig_len = int(static_kv_len)
      else:
        kv_orig_len = k_3d.shape[1]

      def _run_q_chunk(qc):
        ql = qc.shape[1]
        _bq, _bkv, _bkvc, _lo = block_q, block_kv, block_kv_compute, kv_mask_last_only
        if qc.shape[-1] == 128:
          _sm_bkv = int(os.environ.get("DT_SPLASH_SM_BKV", "0") or "0")
          _sm_bkvc = int(os.environ.get("DT_SPLASH_SM_BKVC", "0") or "0")
          _sm_bq = int(os.environ.get("DT_SPLASH_SM_BQ", "0") or "0")
          _hyb_bkv = int(os.environ.get("DT_SPLASH_HYB_BKV", "0") or "0")
          _max_pad = int(os.environ.get("DT_SPLASH_MAX_PAD", "2048") or "2048")
          _bkv_changed = False
          if f_only:
            if _sm_bkv > 0 and kv_orig_len >= _sm_bkv:
              _bkv = _bkvc = _sm_bkv
              _bkv_changed = (_bkv != block_kv)
            if _sm_bq > 0 and ql >= _sm_bq:
              _bq = _sm_bq
            if (_sm_bkvc > 0 and kv_orig_len >= _bkv
                and (_sm_bkv == 0 or kv_orig_len >= _sm_bkv)):
              if _bkv % _sm_bkvc != 0:
                raise ValueError(
                    f"block_kv_compute={_sm_bkvc} does not divide block_kv={_bkv}"
                )
              _bkvc = _sm_bkvc
          elif _hyb_bkv > 0 and kv_orig_len >= _hyb_bkv:
            _bkv = _bkvc = _hyb_bkv
            _bkv_changed = (_bkv != block_kv)
          if _bkv_changed and kv_len is not None and _lo:
            _rem = kv_orig_len % _bkv
            if (_rem or _bkv) < _max_pad:
              _lo = False
        bsizes = _local_blocks(
            ql, kv_orig_len, _bq, _bkv, _bkvc
        )
        do_t = bool(
            eff_transpose_out
            and v_3d.shape[-1] % 128 == 0
            and bsizes.block_q % NUM_SUBLANES == 0
        )
        # Q cast back to bf16 for the 2x MXU path (K/V already bf16 or e4m3;
        # kernel accumulates f32). mk_in is closed over, so it stays unmapped
        # under the vmap — matching the kernel's prefetch operand.
        out = _splash_attention_forward(
            qc if (qk_fp8 and qc.dtype == jnp.float8_e4m3fn) else qc.astype(jnp.bfloat16),
            k_3d,
            v_3d,
            mk_in,
            bsizes,
            q_seq_len=ql,
            kv_seq_len=kv_orig_len,
            use_fixed_m=use_fixed_m,
            qk_fp8=qk_fp8,
            pv_fp8=pv_fp8,
            pv_recenter=pv_recenter,
            dynamic_kv=kv_len is not None,
            kv_mask_all=kv_mask_all,
            kv_mask_last_only=_lo,
            unroll=unroll,
            use_vmem_scratch=eff_vmem_scratch,
            use_cost_estimate=use_cost_estimate,
            fixed_m_only=f_only,
            transpose_out=do_t,
            static_m=kernel_static_m,
        )
        if not do_t:
          # Output is (heads, dim, seq) — transpose back to (heads, seq, dim)
          out = jnp.swapaxes(out, 1, 2)
        return out[:, :ql, ...]

      _sqt = os.environ.get("DT_SPLASH_SPLIT_Q_TAIL", "0")
      _sqt_bq = block_q
      if f_only and q_3d.shape[-1] == 128:
        _sm_bq_sqt = int(os.environ.get("DT_SPLASH_SM_BQ", "0") or "0")
        if _sm_bq_sqt > 0:
          _sqt_bq = _sm_bq_sqt
      if _sqt in ("1", "2") and _sqt_bq >= 512 and q_orig_len > _sqt_bq:
        rem = q_orig_len % _sqt_bq
        lim = (_sqt_bq // 2) if _sqt == "1" else ((3 * _sqt_bq) // 4)
        if 0 < rem <= lim:
          return jnp.concatenate(
              [_run_q_chunk(q_3d[:, :-rem, :]), _run_q_chunk(q_3d[:, -rem:, :])],
              axis=1,
          )
      return _run_q_chunk(q_3d)

    return jax.vmap(_kernel_3d, in_axes=(0, 0, 0), out_axes=0)(q_in, k_in, v_in)

  if can_fixed_only and fo_mode == "force":
    return _run_vmap(query, key, value, mk_arr, True)
  if can_fixed_only and _is_cond:
    _q_cond, _k_cond = query, key
    if qk_fp8:
      # Hoist E4M3 casts outside lax.cond so K's cast is shared across Q-slabs
      # and Q's cast stays fusible with upstream RoPE.
      _q_cond = fp8_cast.quantize_saturating(query.astype(jnp.bfloat16))
      _k_cond = fp8_cast.quantize_saturating(key)
    return jax.lax.cond(
        jnp.all(mk_arr[1] > 0.5),
        lambda q_, k_, v_, mk_: _run_vmap(q_, k_, v_, mk_, True),
        lambda q_, k_, v_, mk_: _run_vmap(q_, k_, v_, mk_, False),
        _q_cond,
        _k_cond,
        value,
        mk_arr,
    )
  return _run_vmap(query, key, value, mk_arr, False)


# ---------------------------------------------------------------------------
# Ring residual path
# ---------------------------------------------------------------------------
#
# Ring attention drives ``_flash_attention_kernel`` with
# ``emit_residuals=True`` via ``residual_attention`` below, so an outer loop
# can merge unnormalized ``(o, m, l)`` across KV shards. Two ring rules: the
# local K shard is UN-smoothed (gate halved to ``FIXED_M_RING_SAFE_BOUND``),
# and a fixed head's ``m`` is an upper bound, so the merge must be
# m-invariant (LSE space).


def residual_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    scale: float | None,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
    use_fixed_m: bool = False,
    qk_fp8: bool = False,
    pv_fp8: bool = False,
    mk: jax.Array | None = None,
    use_vmem_scratch: bool | None = None,
    use_cost_estimate: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Device-local residual attention over one KV shard for ring merge.

  Args:
    query: ``(B, heads, seq_q, dim)`` device-local.
    key: ``(B, heads, seq_kv, dim)`` device-local (one ring shard).
    value: ``(B, heads, seq_kv, dim)`` device-local.
    scale: Softmax scale; ``None`` means ``1/sqrt(dim)``.
    block_q: Query block rows (clamped to ``seq_q``).
    block_kv: Key/value block rows (clamped to ``seq_kv``).
    block_kv_compute: MXU compute sub-block over K/V (clamped).
    use_fixed_m: Hybrid fixed-m softmax on the UN-smoothed local K shard,
      against the HALVED gate ``FIXED_M_RING_SAFE_BOUND``. A fixed head's
      returned ``m`` is the CS upper bound, not the rowmax, so callers
      must merge in LSE space (``lse = m + log2(l)`` is m-invariant).
    qk_fp8: E4M3 Q/K into the QK dot.
    pv_fp8: E5M2 P x E4M3 V into the PV dot (per-head scaled E4M3 V).
    mk: The ``(2, heads)`` prefetch operand, required with
      ``use_fixed_m``: a CALIBRATED operand that arrives as a graph input
      (``fixed_m_bound.static_fixed_m_operands``) or the per-step runtime
      bound (``fixed_m_bound.ring_fixed_m_operands``). Build it outside
      any vmap so it stays unmapped (a mapped operand slows the
      pallas_call ~1.6x at batch 2).

  Returns:
    ``(o_unnorm, m, l)`` where ``o_unnorm`` is ``(B, heads, seq_q, dim)``
    f32 (unnormalized, at the block's ``log2`` max scale) and ``m, l``
    are ``(B, heads, seq_q, 1)`` f32 running max / sum.

  Raises:
    ValueError: If ``use_fixed_m`` is set without ``mk``.
  """
  scale_factor = 1.0 / math.sqrt(query.shape[-1]) if scale is None else scale

  if not use_fixed_m:
    mk_arr = jnp.zeros((2, query.shape[1] if pv_fp8 else 1), jnp.float32)
  elif mk is None:
    raise ValueError("use_fixed_m needs the (2, heads) operand mk.")
  else:
    mk_arr = mk
  if pv_fp8:
    value, v_scale_q = fp8_cast.quantize_v_per_head(value, query.shape[1])
    mk_arr = jnp.concatenate([mk_arr, v_scale_q[None, :]], axis=0)

  def _kernel_3d(q_3d, k_3d, v_3d):
    q_orig_len = q_3d.shape[1]
    kv_orig_len = k_3d.shape[1]
    bsizes = _local_blocks(
        q_orig_len, kv_orig_len, block_q, block_kv, block_kv_compute
    )
    q_scaled = q_3d * scale_factor * fixed_m_bound.LOG2_E
    eff_vmem_scratch = (
        _use_vmem_scratch_default()
        if use_vmem_scratch is None
        else use_vmem_scratch
    )
    o_un, m, l = _splash_attention_forward(
        q_scaled.astype(jnp.bfloat16),
        k_3d,
        v_3d,
        mk_arr,
        bsizes,
        q_seq_len=q_orig_len,
        kv_seq_len=kv_orig_len,
        use_fixed_m=use_fixed_m,
        emit_residuals=True,
        qk_fp8=qk_fp8,
        pv_fp8=pv_fp8,
        use_vmem_scratch=eff_vmem_scratch,
        use_cost_estimate=use_cost_estimate,
    )
    # o_un (h, dim, seq) -> (h, seq, dim); m, l (h, NUM_SUBLANES, seq) -> row 0.
    o_un = jnp.swapaxes(o_un, 1, 2)[:, :q_orig_len, :]
    m = m[:, 0, :q_orig_len, None]
    l = l[:, 0, :q_orig_len, None]
    return o_un, m, l

  return jax.vmap(_kernel_3d, in_axes=(0, 0, 0), out_axes=0)(query, key, value)
