"""Tensor-parallel H3 for torch_tpu, over the stock diffusers module.

Uses torch.distributed's `tpu` backend for all-reduce / all-gather. Rather
than rewrite the stock diffusers module against parallel linears, each
block's linears are sliced in place on the host and the row-parallel ones
all-reduce through a forward hook:

    to_q, to_k, to_v      column-parallel, one head group per rank
    to_out[0]             row-parallel, all-reduce after
    ff.net[0].proj        column-parallel, and SwiGLU's gate and up
                          halves are each split so the pairing survives
    ff.net[2]             row-parallel, all-reduce after

Slicing on the host before anything reaches a chip is also what makes
this compose with `layerwise_offload`: each rank parks its own shard,
so the 60 GiB of blocks becomes 15 at four chips rather than 60 on each.

56 heads divides by 1, 2, 4, 7 and 8.
"""

import os

import torch


def _divide(a, b):
  if a % b:
    raise ValueError(f"{a} does not divide into {b} ranks")
  return a // b


def _slice_column_tensor(t, rank, world, halves=1):
  per = _divide(t.shape[0], halves)
  piece = _divide(per, world)
  return torch.cat([
      t[h * per + rank * piece: h * per + (rank + 1) * piece]
      for h in range(halves)
  ])


def _column(linear, rank, world, *, halves=1):
  """Keep this rank's slice of the output features.

  `halves` is for SwiGLU, whose projection emits `[gate | up]` in one
  tensor: splitting it as a single block would hand rank 0 all of the
  gate and rank 1 all of the up, which is not the same function. Each
  half is sliced separately and the pieces re-joined.
  """
  if getattr(linear, "_dt_tp_spec", None) is not None:
    return
  rows = _slice_column_tensor(linear.weight.data, rank, world, halves=halves)
  linear.weight.data = rows
  if linear.bias is not None:
    linear.bias.data = _slice_column_tensor(
        linear.bias.data, rank, world, halves=halves)
  linear.out_features = rows.shape[0]
  linear._dt_tp_spec = ("col", rank, world, halves)


def _row(linear, rank, world, all_reduce):
  """Keep this rank's slice of the input features and sum the outputs."""
  if getattr(linear, "_dt_tp_spec", None) is None:
    _, inp = linear.weight.shape
    piece = _divide(inp, world)
    linear.weight.data = linear.weight.data[:, rank * piece:(rank + 1) * piece]
    linear.in_features = piece
    # The bias must not be added once per rank.
    if linear.bias is not None and rank != 0:
      linear.bias.data = torch.zeros_like(linear.bias.data)
    linear._dt_tp_spec = ("row", rank, world)
  if all_reduce is not None and not getattr(linear, "_dt_tp_hooked", False):
    linear.register_forward_hook(lambda _m, _i, out: all_reduce(out))
    linear._dt_tp_hooked = True


def _adaln(module, rank, world, all_gather):
  """Column-parallel the AdaLN projection and gather its output back.

  `adaln_proj.linear` is `2688 x (6 * 5376 * 3)` -- 260.2 M parameters a
  block (13.0 B over fifty blocks, ~43% of each block). Left unsharded,
  tensor parallel only halves the model instead of dividing it by world
  size. The JAX path shards it the same way (`P("tp", None)`).

  Correctness: the module does
  `linear(temb).view(-1, 6 * hidden).chunk(6, -1)`, so the flat output
  axis is consumed positionally. Slicing that axis by rank and
  concatenating the pieces back **in rank order** reproduces it
  exactly, so an all-gather on the output restores the original
  tensor and everything downstream is untouched.

  Cost: the gathered tensor is `(rows, 6 * hidden * modalities)` with
  `rows` in the single digits -- about 580 KB, against the 26 GiB of
  adaln weights that no longer have to cross from host memory every
  step.
  """
  linear = module.linear
  _column(linear, rank, world)
  if all_gather is not None and not getattr(linear, "_dt_tp_hooked", False):
    linear.register_forward_hook(
        lambda _m, _i, out: all_gather(out, dim=-1)
    )
    linear._dt_tp_hooked = True


def shard_transformer(transformer, rank, world, all_reduce, all_gather=None, *,
                      shard_adaln=False):
  """Slice every block of a stock H3 transformer across `world` ranks.

  Idempotent when called first on a meta model with `all_reduce=None` (to
  pre-slice shapes before streaming weights) and again after `init_parallel_2d`
  to attach the collective forward hooks.
  """
  if world == 1:
    return 0
  done = 0
  for block in transformer.transformer_blocks:
    attn = block.attn
    for name in ("to_q", "to_k", "to_v"):
      _column(getattr(attn, name), rank, world)
    _row(attn.to_out[0], rank, world, all_reduce)
    if not getattr(attn, "_dt_tp_sliced", False):
      attn.heads = _divide(attn.heads, world)
      if hasattr(attn, "inner_dim"):
        attn.inner_dim = _divide(attn.inner_dim, world)
      attn._dt_tp_sliced = True
    # `ff` is diffusers' FeedForward with activation_fn="swiglu":
    # net[0] is the activation holding the projection, net[2] the
    # output linear.
    act = block.ff.net[0]
    proj = getattr(act, "proj", None)
    if proj is not None:
      _column(proj, rank, world, halves=2)
    _row(block.ff.net[2], rank, world, all_reduce)
    if ((all_gather is not None or shard_adaln)
        and getattr(block, "adaln_proj", None) is not None):
      _adaln(block.adaln_proj, rank, world, all_gather)
    done += 1
  return done


def shard_token_refiner(transformer, rank, world, all_reduce):
  """Tensor-parallelize H3's `token_refiner.refiner_blocks` across `world` ranks."""
  if world <= 1:
    return 0
  refiner = getattr(transformer, "token_refiner", None)
  blocks = getattr(refiner, "refiner_blocks", None) if refiner is not None else None
  if not blocks:
    return 0
  done = 0
  for block in blocks:
    attn = block.attn
    for name in ("to_q", "to_k", "to_v"):
      _column(getattr(attn, name), rank, world)
    _row(attn.to_out[0], rank, world, all_reduce)
    attn.to_out[0].weight.data = attn.to_out[0].weight.data.contiguous()
    attn.heads = _divide(attn.heads, world)
    if hasattr(attn, "inner_dim"):
      attn.inner_dim = _divide(attn.inner_dim, world)
    proj = getattr(block.ff.net[0], "proj", None)
    if proj is not None:
      _column(proj, rank, world, halves=2)
    _row(block.ff.net[2], rank, world, all_reduce)
    block.ff.net[2].weight.data = block.ff.net[2].weight.data.contiguous()
    done += 1
  return done


_H3_FP8_OPS: dict[str, object] = {}


def get_h3_fp8_linear_op(mode: str = "w8a8"):
  """Register and return ``pallas::h3_fp8_linear_...`` ``jax_op`` for TPU FP8 MXU.

  Matches :mod:`diffusers_tpu.models.minimax_h3.jax_dit` ``Linear`` W8A8 E4M3
  exact formula: dynamic per-row activation scale ``max(|x|)/448`` and static
  per-output-channel weight scale, accumulated in FP32 and cast back to ``x.dtype``.
  """
  mode = mode.strip().lower()
  if mode in _H3_FP8_OPS:
    return _H3_FP8_OPS[mode]

  import jax
  import jax.numpy as jnp

  if mode == "w8a16":
    def fn(x: jax.Array, w_q_t: jax.Array, w_scale: jax.Array) -> jax.Array:
      acc = jax.lax.dot_general(
          x,
          w_q_t.astype(x.dtype),
          (((2,), (0,)), ((), ())),
          preferred_element_type=jnp.float32,
      )
      return (acc * w_scale).astype(x.dtype)
    op_name = "pallas::h3_fp8_linear_w8a16_v1"
  else:
    def fn(x: jax.Array, w_q_t: jax.Array, w_scale: jax.Array) -> jax.Array:
      f8_max = jnp.float32(448.0)
      x32 = x.astype(jnp.float32)
      row_max = jnp.maximum(
          jnp.max(jnp.abs(x32), axis=-1, keepdims=True), jnp.float32(1e-12)
      )
      x_scale = row_max / f8_max
      q_x = jnp.clip(x32 / x_scale, -f8_max, f8_max).astype(jnp.float8_e4m3fn)
      acc = jax.lax.dot_general(
          q_x,
          w_q_t,
          (((2,), (0,)), ((), ())),
          preferred_element_type=jnp.float32,
      )
      return (acc * x_scale * w_scale).astype(x.dtype)
    op_name = "pallas::h3_fp8_linear_w8a8_v1"

  op = torch.tpu.pallas.jax_op(op_name, fn)

  @op.register_fake
  def _fake(x, w_q_t, w_scale):
    del w_scale
    return torch.empty(
        (x.shape[0], x.shape[1], w_q_t.shape[1]),
        dtype=x.dtype,
        device=x.device,
        memory_format=torch.contiguous_format,
    )

  _H3_FP8_OPS[mode] = op
  if mode == "w8a16":
    global _FP8_OP_W8A16
    _FP8_OP_W8A16 = op
  else:
    global _FP8_OP_W8A8
    _FP8_OP_W8A8 = op
  return op


_FP8_OP_W8A8 = None
_FP8_OP_W8A16 = None
_H3_FP8_LINEAR_OPS: tuple | None = None


def get_h3_fp8_linear_ops():
  """Register and return ``(dyn_op, preq_op, nt_preq_op[, preq_bhsd_op])`` ``jax_op``s for TPU W8A8 E4M3 FP8.

  Direct FP8 ``lax.dot_general`` via ``jax_op`` avoids ``torch._scaled_mm``
  upcasting operands to fp32 on newer libtpu. Supports 2D ``(M, K)`` and 3D
  ``(B, S, K)`` activations and keeps op refs at module scope so
  ``DT_AOT_PERSIST`` guards stay picklable.

  - ``dyn_op(x, w_q_t, w_scale)``: per-row E4M3 quant + NN ``(in, out)`` dot -> ``x.dtype``
  - ``preq_op(q_x, x_scale, w_q_t, w_scale)``: pre-quantized NN ``(in, out)`` dot -> ``bf16``
  - ``nt_preq_op(q_x, x_scale, w_q_oi, w_scale)``: pre-quantized NT ``(out, in)`` dot -> ``bf16``
  - ``preq_bhsd_op(q_x, x_scale, w_q_t, w_scale)``: optional 4th op (appended
    when ``DT_QKV_FP8_LAYOUT=w3d``), 3D-weight QKV dot -> ``(1, H, S, 128)`` ``bf16``
  """
  global _H3_FP8_LINEAR_OPS
  if _H3_FP8_LINEAR_OPS is not None:
    return _H3_FP8_LINEAR_OPS

  import jax
  import jax.numpy as jnp

  def _dyn_fn(x: jax.Array, w_q_t: jax.Array, w_scale: jax.Array) -> jax.Array:
    f8_max = jnp.float32(448.0)
    x32 = x.astype(jnp.float32)
    row_max = jnp.maximum(jnp.max(jnp.abs(x32), axis=-1, keepdims=True), jnp.float32(1e-12))
    x_scale = row_max / f8_max
    q_x = jnp.clip(x32 * (f8_max / row_max), -f8_max, f8_max).astype(jnp.float8_e4m3fn)
    acc = jax.lax.dot_general(
        q_x, w_q_t, (((q_x.ndim - 1,), (0,)), ((), ())),
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    return (acc * (x_scale * w_scale)).astype(x.dtype)

  def _preq_fn(q_x: jax.Array, x_scale: jax.Array, w_q_t: jax.Array, w_scale: jax.Array) -> jax.Array:
    acc = jax.lax.dot_general(
        q_x, w_q_t, (((q_x.ndim - 1,), (0,)), ((), ())),
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    return (acc * (x_scale * w_scale)).astype(jnp.bfloat16)

  def _nt_preq_fn(q_x: jax.Array, x_scale: jax.Array, w_q_oi: jax.Array, w_scale: jax.Array) -> jax.Array:
    acc = jax.lax.dot_general(
        q_x, w_q_oi, (((q_x.ndim - 1,), (1,)), ((), ())),
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    return (acc * (x_scale * w_scale)).astype(jnp.bfloat16)

  dyn_op = torch.tpu.pallas.jax_op("pallas::h3_fp8_linear_w8a8_v2", _dyn_fn)
  @dyn_op.register_fake
  def _fake_dyn(x, w_q_t, w_scale):
    del w_scale
    return torch.empty(
        (*x.shape[:-1], w_q_t.shape[1]),
        dtype=x.dtype, device=x.device, memory_format=torch.contiguous_format,
    )

  preq_op = torch.tpu.pallas.jax_op("pallas::h3_fp8_linear_preq_v1", _preq_fn)
  @preq_op.register_fake
  def _fake_preq(q_x, x_scale, w_q_t, w_scale):
    del x_scale, w_scale
    return torch.empty(
        (*q_x.shape[:-1], w_q_t.shape[1]),
        dtype=torch.bfloat16, device=q_x.device, memory_format=torch.contiguous_format,
    )

  nt_preq_op = torch.tpu.pallas.jax_op("pallas::h3_fp8_linear_nt_preq_v1", _nt_preq_fn)
  @nt_preq_op.register_fake
  def _fake_nt_preq(q_x, x_scale, w_q_oi, w_scale):
    del x_scale, w_scale
    return torch.empty(
        (*q_x.shape[:-1], w_q_oi.shape[0]),
        dtype=torch.bfloat16, device=q_x.device, memory_format=torch.contiguous_format,
    )

  if os.environ.get("DT_QKV_FP8_LAYOUT", "0").strip().lower() == "w3d":
    from diffusers_tpu.kernels.fp8_cast import fp8_qkv_proj_bhsd

    def _preq_bhsd_fn(
        q_x: jax.Array, x_scale: jax.Array, w_q_t: jax.Array, w_scale: jax.Array
    ) -> jax.Array:
      return fp8_qkv_proj_bhsd(
          q_x[0], w_q_t, w_scale, x_scale,
          w_is_oi=False, head_dim=128, out_dtype=jnp.bfloat16,
      )

    preq_bhsd_op = torch.tpu.pallas.jax_op(
        "pallas::h3_fp8_qkv_bhsd_w3d_v1", _preq_bhsd_fn
    )

    @preq_bhsd_op.register_fake
    def _fake_preq_bhsd(q_x, x_scale, w_q_t, w_scale):
      del x_scale, w_scale
      return torch.empty(
          (q_x.shape[0], w_q_t.shape[1] // 128, q_x.shape[1], 128),
          dtype=torch.bfloat16, device=q_x.device,
          memory_format=torch.contiguous_format,
      )

    _H3_FP8_LINEAR_OPS = (dyn_op, preq_op, nt_preq_op, preq_bhsd_op)
  else:
    _H3_FP8_LINEAR_OPS = (dyn_op, preq_op, nt_preq_op)
  from .tt_common import set_fp8_linear_ops
  set_fp8_linear_ops(_H3_FP8_LINEAR_OPS)
  return _H3_FP8_LINEAR_OPS
_H3_INT8_OPS: tuple | None = None
_H3_INT8_ULY_OPS: tuple | None = None


def get_h3_int8_linear_ops():
  """Register and return ``(dyn_op, preq_op, nt_preq_op, preq_noscale_op[, preq_bhsd_op, preq_bhsd_ns_op])`` ``jax_op``s for TPU W8A8 INT8 MXU.

  - ``dyn_op(x, w_q_t, w_scale)``: per-row int8 quant + ``int8 x int8 -> int32`` dot
  - ``preq_op(q_x, x_scale, w_q_t, w_scale)``: pre-quantized ``q_x`` (1-byte h1 AG)
  - ``nt_preq_op(q_x, x_scale, w_q_oi, w_scale)``: pre-quantized NT dot for FSDP ``ff_proj``
  - ``preq_noscale_op(q_x, w_q_t, w_scale)``: pre-quantized dot skipping ``x_scale`` (Q/K before RMSNorm)
  """
  global _H3_INT8_OPS
  if _H3_INT8_OPS is not None:
    return _H3_INT8_OPS

  import jax
  import jax.numpy as jnp

  def _dyn_fn(x: jax.Array, w_q_t: jax.Array, w_scale: jax.Array) -> jax.Array:
    x32 = x.astype(jnp.float32)
    row_max = jnp.maximum(jnp.max(jnp.abs(x32), axis=-1, keepdims=True), jnp.float32(1e-12))
    x_scale = row_max / jnp.float32(127.0)
    q_x = jnp.clip(jnp.round(x32 * (jnp.float32(127.0) / row_max)), -127.0, 127.0).astype(jnp.int8)
    acc = jax.lax.dot_general(
        q_x, w_q_t, (((2,), (0,)), ((), ())), preferred_element_type=jnp.int32
    )
    return (acc.astype(jnp.float32) * (x_scale * w_scale)).astype(x.dtype)

  def _preq_fn(q_x: jax.Array, x_scale: jax.Array, w_q_t: jax.Array, w_scale: jax.Array) -> jax.Array:
    acc = jax.lax.dot_general(
        q_x, w_q_t, (((2,), (0,)), ((), ())), preferred_element_type=jnp.int32
    )
    return (acc.astype(jnp.float32) * (x_scale * w_scale)).astype(jnp.bfloat16)

  def _nt_preq_fn(q_x: jax.Array, x_scale: jax.Array, w_q_oi: jax.Array, w_scale: jax.Array) -> jax.Array:
    acc = jax.lax.dot_general(
        q_x, w_q_oi, (((2,), (1,)), ((), ())), preferred_element_type=jnp.int32
    )
    return (acc.astype(jnp.float32) * (x_scale * w_scale)).astype(jnp.bfloat16)

  def _preq_noscale_fn(q_x: jax.Array, w_q_t: jax.Array, w_scale: jax.Array) -> jax.Array:
    acc = jax.lax.dot_general(
        q_x, w_q_t, (((2,), (0,)), ((), ())), preferred_element_type=jnp.int32
    )
    # Q/K feed directly into RMSNorm (scale-invariant to positive per-token x_scale).
    return (acc.astype(jnp.float32) * w_scale).astype(jnp.bfloat16)

  dyn_op = torch.tpu.pallas.jax_op("pallas::h3_int8_linear_w8a8_v1", _dyn_fn)
  @dyn_op.register_fake
  def _fake_dyn(x, w_q_t, w_scale):
    del w_scale
    return torch.empty(
        (x.shape[0], x.shape[1], w_q_t.shape[1]),
        dtype=x.dtype, device=x.device, memory_format=torch.contiguous_format,
    )

  preq_op = torch.tpu.pallas.jax_op("pallas::h3_int8_linear_preq_v1", _preq_fn)
  @preq_op.register_fake
  def _fake_preq(q_x, x_scale, w_q_t, w_scale):
    del x_scale, w_scale
    return torch.empty(
        (q_x.shape[0], q_x.shape[1], w_q_t.shape[1]),
        dtype=torch.bfloat16, device=q_x.device, memory_format=torch.contiguous_format,
    )

  nt_preq_op = torch.tpu.pallas.jax_op("pallas::h3_int8_linear_nt_preq_v1", _nt_preq_fn)
  @nt_preq_op.register_fake
  def _fake_nt_preq(q_x, x_scale, w_q_oi, w_scale):
    del x_scale, w_scale
    return torch.empty(
        (q_x.shape[0], q_x.shape[1], w_q_oi.shape[0]),
        dtype=torch.bfloat16, device=q_x.device, memory_format=torch.contiguous_format,
    )

  preq_noscale_op = torch.tpu.pallas.jax_op("pallas::h3_int8_linear_preq_noscale_v1", _preq_noscale_fn)
  @preq_noscale_op.register_fake
  def _fake_preq_noscale(q_x, w_q_t, w_scale):
    del w_scale
    return torch.empty(
        (q_x.shape[0], q_x.shape[1], w_q_t.shape[1]),
        dtype=torch.bfloat16, device=q_x.device, memory_format=torch.contiguous_format,
    )

  if os.environ.get("DT_QKV_INT8_W3D", "0") == "1":
    from diffusers_tpu.kernels.fp8_cast import fp8_qkv_proj_bhsd

    def _i8_preq_bhsd_fn(
        q_x: jax.Array, x_scale: jax.Array, w_q_t: jax.Array, w_scale: jax.Array
    ) -> jax.Array:
      return fp8_qkv_proj_bhsd(
          q_x[0], w_q_t, w_scale, x_scale,
          w_is_oi=False, head_dim=128, out_dtype=jnp.bfloat16,
      )

    def _i8_preq_bhsd_ns_fn(
        q_x: jax.Array, w_q_t: jax.Array, w_scale: jax.Array
    ) -> jax.Array:
      return fp8_qkv_proj_bhsd(
          q_x[0], w_q_t, w_scale, None,
          w_is_oi=False, head_dim=128, out_dtype=jnp.bfloat16,
      )

    preq_bhsd_op = torch.tpu.pallas.jax_op(
        "pallas::h3_int8_qkv_bhsd_w3d_v1", _i8_preq_bhsd_fn
    )

    @preq_bhsd_op.register_fake
    def _fake_i8_preq_bhsd(q_x, x_scale, w_q_t, w_scale):
      del x_scale, w_scale
      return torch.empty(
          (q_x.shape[0], w_q_t.shape[1] // 128, q_x.shape[1], 128),
          dtype=torch.bfloat16, device=q_x.device,
          memory_format=torch.contiguous_format,
      )

    preq_bhsd_ns_op = torch.tpu.pallas.jax_op(
        "pallas::h3_int8_qkv_bhsd_ns_w3d_v1", _i8_preq_bhsd_ns_fn
    )

    @preq_bhsd_ns_op.register_fake
    def _fake_i8_preq_bhsd_ns(q_x, w_q_t, w_scale):
      del w_scale
      return torch.empty(
          (q_x.shape[0], w_q_t.shape[1] // 128, q_x.shape[1], 128),
          dtype=torch.bfloat16, device=q_x.device,
          memory_format=torch.contiguous_format,
      )

    _H3_INT8_OPS = (
        dyn_op, preq_op, nt_preq_op, preq_noscale_op,
        preq_bhsd_op, preq_bhsd_ns_op,
    )
  else:
    _H3_INT8_OPS = (dyn_op, preq_op, nt_preq_op, preq_noscale_op)
  from .tt_common import set_int8_linear_ops
  set_int8_linear_ops(_H3_INT8_OPS)
  return _H3_INT8_OPS


def peek_h3_int8_uly_ops() -> tuple | None:
  """Return already-registered Ulysses INT8 ``to_out`` ops (safe inside Dynamo)."""
  return _H3_INT8_ULY_OPS


def get_h3_int8_uly_ops():
  """Register ``(preq2d_op, preq_hsd_op)`` for B=1-free Ulysses W8A8 INT8 ``to_out``.

  Must be called eagerly before compiling so ``jax_op`` registration never runs
  under Dynamo tracing and ops stay at module scope (``DT_AOT_PERSIST``-safe).
  """
  global _H3_INT8_ULY_OPS
  if _H3_INT8_ULY_OPS is not None:
    return _H3_INT8_ULY_OPS

  import jax
  import jax.numpy as jnp

  def _preq2d_fn(q_x: jax.Array, x_scale: jax.Array, w_q_t: jax.Array, w_scale: jax.Array) -> jax.Array:
    acc = jax.lax.dot_general(
        q_x, w_q_t, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32
    )
    return (acc.astype(jnp.float32) * (x_scale * w_scale)).astype(jnp.bfloat16)

  def _preq_hsd_fn(q_hsd: jax.Array, x_scale: jax.Array, w_q_t: jax.Array, w_scale: jax.Array) -> jax.Array:
    h, _, d = q_hsd.shape
    w3 = w_q_t.reshape(h, d, w_q_t.shape[1])
    acc = jax.lax.dot_general(
        q_hsd, w3, (((0, 2), (0, 1)), ((), ())), preferred_element_type=jnp.int32
    )
    return (acc.astype(jnp.float32) * (x_scale * w_scale)).astype(jnp.bfloat16)

  preq2d_op = torch.tpu.pallas.jax_op("pallas::h3_int8_linear_preq2d_v1", _preq2d_fn)
  @preq2d_op.register_fake
  def _fake_preq2d(q_x, x_scale, w_q_t, w_scale):
    del x_scale, w_scale
    return torch.empty(
        (q_x.shape[0], w_q_t.shape[1]),
        dtype=torch.bfloat16, device=q_x.device, memory_format=torch.contiguous_format,
    )

  preq_hsd_op = torch.tpu.pallas.jax_op("pallas::h3_int8_linear_preq_hsd_v1", _preq_hsd_fn)
  @preq_hsd_op.register_fake
  def _fake_preq_hsd(q_hsd, x_scale, w_q_t, w_scale):
    del x_scale, w_scale
    return torch.empty(
        (q_hsd.shape[1], w_q_t.shape[1]),
        dtype=torch.bfloat16, device=q_hsd.device, memory_format=torch.contiguous_format,
    )

  _H3_INT8_ULY_OPS = (preq2d_op, preq_hsd_op)
  return _H3_INT8_ULY_OPS


from .tt_common import (  # noqa: E402
    TpuFastLinear,
    all_gather_wait as _all_gather_wait,
    all_reduce_sum as _all_reduce_sum,
    init_tpu_dist_1d as _init_tpu_dist_1d,
    init_tpu_dist_2d as _init_tpu_dist_2d,
    quantize_linear_fp8_t as _quantize_linear_fp8_t,
)


def _global_row_amax(weight_oi: torch.Tensor, sync_all_gather) -> torch.Tensor | None:
  """Compute global per-output-channel amax across input-sharded TP ranks.

  Row-parallel linears (`to_out`, `ff.net[2]`) are sliced along `in_features`
  before quantization; under `DT_TT_FSDP=1` their quantized weights are
  all-gathered back along `in_features`, so every rank MUST quantize with the
  exact same global per-output-channel scale!
  """
  if sync_all_gather is None:
    return None
  world = int(os.environ.get("WORLD_SIZE", "1"))
  if world <= 1:
    return None
  orig_dev = weight_oi.device
  loc_max = weight_oi.detach().float().abs().amax(dim=1).contiguous()
  t_dev = loc_max if orig_dev.type == "tpu" else loc_max.to("tpu")
  gathered = sync_all_gather(t_dev, dim=0)
  if gathered.shape[0] <= loc_max.shape[0]:
    return loc_max
  glob = gathered.reshape(-1, loc_max.shape[0]).amax(dim=0).contiguous()
  return glob if orig_dev.type == "tpu" else glob.to(orig_dev)


def convert_block_linears(
    block,
    *,
    fp8: bool = False,
    int8: bool = False,
    pretranspose: bool = True,
    all_reduce=None,
    all_gather=None,
    sync_all_gather=None,
    fp8_op=None,
    int8_op=None,
    int8_preq_op=None,
    fp8_mode: str = "w8a8",
) -> int:
  """Replace a block's 6 main linears (+ optional adaln_proj) with :class:`TpuFastLinear`.

  Leaves ``adaln_proj.linear`` in BF16 (matching ``jax_dit.quantize_transformer_fp8``),
  pre-transposing it only when ``pretranspose=True``.
  """
  if not fp8 and not int8 and not pretranspose:
    return 0
  if int8 and _H3_INT8_OPS is None:
    get_h3_int8_linear_ops()
  if (fp8 and fp8_mode == "w8a8" and _H3_FP8_LINEAR_OPS is None
      and os.environ.get("DT_TT_FP8_JAX_OP", "1") == "1"):
    get_h3_fp8_linear_ops()
  n = 0
  attn = block.attn
  for name in ("to_q", "to_k", "to_v"):
    mod = getattr(attn, name, None)
    if isinstance(mod, torch.nn.Linear):
      setattr(
          attn, name,
          TpuFastLinear(
              mod, fp8=fp8, int8=int8, fp8_op=fp8_op,
              int8_op=int8_op, int8_preq_op=int8_preq_op, fp8_mode=fp8_mode,
          ),
      )
      n += 1
  _scale_ag = sync_all_gather if sync_all_gather is not None else all_gather
  if (fp8 or int8) and _scale_ag is None and all_reduce is not None:
    _scale_ag = getattr(init_parallel, "all_gather", None)
  if isinstance(attn.to_out[0], torch.nn.Linear):
    _rmax_out = _global_row_amax(attn.to_out[0].weight, _scale_ag) if (fp8 or int8) else None
    attn.to_out[0] = TpuFastLinear(
        attn.to_out[0], fp8=fp8, int8=int8, fp8_op=fp8_op,
        int8_op=int8_op, int8_preq_op=int8_preq_op, fp8_mode=fp8_mode,
        row_amax=_rmax_out, post_fn=all_reduce,
    )
    n += 1
  act = block.ff.net[0]
  proj = getattr(act, "proj", None)
  _fsdp_on = os.environ.get("DT_TT_FSDP") == "1" and all_reduce is not None
  # Under DT_TT_FSDP=1, ff.net[0].proj is column-parallel and all-gathered
  # along dim 0 into (ffn_tot, hidden) halves; keeping (out, in) avoids a
  # 308 MB/blk transpose copy (BF16 keeps nn.Linear; FP8/INT8 sets keep_oi=True).
  if isinstance(proj, torch.nn.Linear) and not (_fsdp_on and not fp8 and not int8):
    act.proj = TpuFastLinear(
        proj, fp8=fp8, int8=int8, fp8_op=fp8_op,
        int8_op=int8_op, int8_preq_op=int8_preq_op, fp8_mode=fp8_mode,
        keep_oi=(_fsdp_on and (int8 or (fp8 and fp8_mode == "w8a8"))),
    )
    n += 1
  if isinstance(block.ff.net[2], torch.nn.Linear):
    _rmax_ffo = _global_row_amax(block.ff.net[2].weight, _scale_ag) if (fp8 or int8) else None
    block.ff.net[2] = TpuFastLinear(
        block.ff.net[2], fp8=fp8, int8=int8, fp8_op=fp8_op,
        int8_op=int8_op, int8_preq_op=int8_preq_op, fp8_mode=fp8_mode,
        row_amax=_rmax_ffo, post_fn=all_reduce,
    )
    n += 1
  adaln = getattr(block, "adaln_proj", None)
  if pretranspose and adaln is not None and isinstance(getattr(adaln, "linear", None), torch.nn.Linear):
    # Preserve AdaLN in BF16 (quantization error accumulates across 50 blocks), keeping its all_gather hook.
    ag_fn = (lambda out, _ag=all_gather: _ag(out, dim=-1)) if all_gather is not None else None
    adaln.linear = TpuFastLinear(adaln.linear, fp8=False, post_fn=ag_fn)
    n += 1
  return n


def convert_transformer_linears(
    transformer,
    *,
    fp8: bool = False,
    int8: bool = False,
    pretranspose: bool = True,
    all_reduce=None,
    all_gather=None,
    sync_all_gather=None,
    device=None,
    fp8_mode: str = "w8a8",
    verbose=print,
) -> int:
  """Convert all transformer blocks' linears to :class:`TpuFastLinear` (optionally moving to ``device`` per block)."""
  if fp8 and int8:
    raise ValueError("Cannot enable both fp8 and int8")
  if not fp8 and not int8 and not pretranspose:
    if device is not None:
      for blk in transformer.transformer_blocks:
        blk.to(device)
    return 0
  fp8_op = None
  int8_op = int8_preq_op = None
  if int8:
    int8_op, int8_preq_op = get_h3_int8_linear_ops()[:2]
  elif fp8 and fp8_mode == "w8a8" and os.environ.get("DT_TT_FP8_JAX_OP", "1") == "1":
    get_h3_fp8_linear_ops()
  total = 0
  for blk in transformer.transformer_blocks:
    if device is not None:
      blk.to(device)
    total += convert_block_linears(
        blk,
        fp8=fp8,
        int8=int8,
        pretranspose=pretranspose,
        all_reduce=all_reduce,
        all_gather=all_gather,
        sync_all_gather=sync_all_gather,
        fp8_op=fp8_op,
        int8_op=int8_op,
        int8_preq_op=int8_preq_op,
        fp8_mode=fp8_mode,
    )
  verbose(
      f"  [tp-h3] converted {total} block linears across {len(transformer.transformer_blocks)} blocks "
      f"(fp8={fp8}{'/' + fp8_mode if fp8 else ''}, int8={int8}, pretranspose={pretranspose})",
      flush=True,
  )
  return total


_PARALLEL_2D_STATE = None


def _make_collectives(group_size: int, device_group, group_name: str):
  """Return ``(all_reduce, all_gather)`` callables bound to a ``tpu_dist`` group."""
  if group_size <= 1 or device_group is None:
    return (lambda t: t), (lambda t, dim=-1: t)

  import torch.distributed as dist

  def _all_reduce(input_: torch.Tensor) -> torch.Tensor:
    if torch.compiler.is_compiling():
      return _all_reduce_sum(input_, group_name)
    dist.all_reduce(input_, group=device_group)
    return input_

  def _all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if dim < 0:
      dim += input_.dim()
    if torch.compiler.is_compiling():
      input_size = list(input_.size())
      output = _all_gather_wait(input_, group_size, group_name)
      if dim != 0:
        output = output.reshape([group_size] + input_size)
        output = output.movedim(0, dim)
      input_size[dim] *= group_size
      return output.reshape(input_size)
    input_size = list(input_.size())
    output_tensor = torch.empty(
        [group_size * input_size[0]] + input_size[1:],
        dtype=input_.dtype,
        device=input_.device,
    )
    dist.all_gather_into_tensor(
        output_tensor, input_.contiguous(), group=device_group
    )
    if dim != 0:
      output_tensor = output_tensor.reshape([group_size] + input_size)
      output_tensor = output_tensor.movedim(0, dim)
      input_size[dim] *= group_size
      output_tensor = output_tensor.reshape(input_size)
    return output_tensor

  return _all_reduce, _all_gather


def _resolve_dp_size(world: int, local_world: int, dp_size: int | None) -> int:
  if dp_size is not None:
    return int(dp_size)
  if world > 8:
    if 0 < local_world <= 8 and world % local_world == 0:
      return world // local_world
    if world % 8 == 0:
      return world // 8
  return 1


def peek_tp_rank_size(dp_size: int | None = None) -> tuple[int, int]:
  """Return `(tp_rank, tp_size)` from env without initializing `tpu_dist`."""
  if _PARALLEL_2D_STATE is not None and (
      dp_size is None or int(dp_size) == _PARALLEL_2D_STATE["dp_size"]):
    return _PARALLEL_2D_STATE["tp_rank"], _PARALLEL_2D_STATE["tp_size"]
  rank = int(os.environ.get("RANK", "0"))
  world = int(os.environ.get("WORLD_SIZE", "1"))
  local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(world)) or str(world))
  outer = _resolve_dp_size(world, local_world, dp_size)
  if world % outer != 0:
    raise AssertionError(f"outer_size={outer} must divide WORLD_SIZE={world}")
  inner = world // max(1, min(outer, world))
  return rank % inner, inner


def init_parallel_2d(dp_size: int | None = None) -> dict:
  """Initialize a 2D ``(dp, tp)`` ``tpu_dist`` process mesh, keeping ``tp`` intra-host.

  On single-host slices (``WORLD_SIZE <= 8``), ``dp_size`` defaults to ``1`` and
  ``tp_size == WORLD_SIZE`` (identical to 1D TP). On multi-host v7x-16
  (``WORLD_SIZE == 16``, 2 hosts x 8 cores), ``dp_size`` defaults to ``2`` and
  ``tp_size == 8`` so all transformer / Qwen3-VL TP collectives stay 100%
  intra-host (``[0..7]`` and ``[8..15]``) and head counts divisible by 8 (e.g.
  56 DiT heads, 8 Qwen3-VL KV heads) shard cleanly.

  Idempotent: repeated calls return the cached state and populate
  ``init_parallel``'s compatibility attributes (``group_name``, ``device_group``,
  ``all_gather``) with the intra-host TP group.
  """
  global _PARALLEL_2D_STATE
  if _PARALLEL_2D_STATE is not None:
    if dp_size is None or int(dp_size) == _PARALLEL_2D_STATE["dp_size"]:
      return _PARALLEL_2D_STATE

  world = int(os.environ.get("WORLD_SIZE", "1"))
  local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(world)) or str(world))
  outer = _resolve_dp_size(world, local_world, dp_size)

  mesh2d = _init_tpu_dist_2d(outer_size=outer, require_exact=True)
  global_rank = mesh2d["rank"]
  global_world = mesh2d["world"]
  dp = mesh2d["outer_size"]
  dp_rank = mesh2d["outer_rank"]
  dp_pg = mesh2d["outer_pg"]
  dp_group_name = mesh2d["outer_group_name"]
  tp = mesh2d["inner_size"]
  tp_rank = mesh2d["inner_rank"]
  tp_pg = mesh2d["inner_pg"]
  tp_group_name = mesh2d["inner_group_name"]

  tp_all_reduce, tp_all_gather = _make_collectives(tp, tp_pg, tp_group_name)
  dp_all_reduce, dp_all_gather = _make_collectives(dp, dp_pg, dp_group_name)

  # Populate legacy attributes on `init_parallel` with the intra-host TP group so
  # `segmented_mod_tt`, `text_bucket_tt`, `ours_splash_tt`, and callers reading
  # `init_parallel.group_name` / `.device_group` / `.all_gather` stay intra-host.
  init_parallel.all_gather = tp_all_gather
  init_parallel.all_reduce = tp_all_reduce
  init_parallel.group_name = tp_group_name if tp > 1 else None
  init_parallel.device_group = tp_pg
  init_parallel.tp_rank = tp_rank
  init_parallel.tp_size = tp
  init_parallel.dp_rank = dp_rank
  init_parallel.dp_size = dp
  init_parallel.dp_group = dp_pg
  init_parallel.dp_group_name = dp_group_name if dp > 1 else None
  init_parallel.dp_all_reduce = dp_all_reduce
  init_parallel.dp_all_gather = dp_all_gather
  init_parallel.global_rank = global_rank
  init_parallel.global_world = global_world

  state = {
      "rank": global_rank,
      "world": global_world,
      "device": mesh2d["device"],
      "tp_rank": tp_rank,
      "tp_size": tp,
      "tp_pg": tp_pg,
      "tp_group_name": tp_group_name,
      "tp_all_reduce": tp_all_reduce,
      "tp_all_gather": tp_all_gather,
      "dp_rank": dp_rank,
      "dp_size": dp,
      "dp_pg": dp_pg,
      "dp_group_name": dp_group_name,
      "dp_all_reduce": dp_all_reduce,
      "dp_all_gather": dp_all_gather,
  }
  _PARALLEL_2D_STATE = state
  return state


def init_parallel():
  """Brings up the distributed TP group. Returns ``(tp_rank, tp_size, tp_all_reduce)``.

  On single-host slices (``<= 8`` ranks), ``tp_rank == rank`` and
  ``tp_size == world``. On multi-host v7x-16 (``16`` ranks), delegates to
  :func:`init_parallel_2d` and returns the intra-host ``tp=8`` group so 56-head
  DiTs and 8-KV-head Qwen3-VL shard cleanly with zero cross-host TP traffic.
  """
  state = init_parallel_2d()
  return state["tp_rank"], state["tp_size"], state["tp_all_reduce"]


def shard_text_encoder(encoder, rank, world, all_reduce, verbose=print):
  """Shard the Qwen3-VL decoder layers across ranks.

  The bottleneck is host-to-chip transfer, not compute: each rank would
  otherwise move 58.1 GiB of weights at ~2 GB/s (38.8 s of ref2va's text
  encoder). With eight ranks each moves 7.3 GiB.

  Manual sharding works because `hidden_shape = (*input_shape, -1,
  head_dim)` infers heads from the actual (sliced) tensor size, and
  `num_key_value_groups` (64 q heads / 8 kv heads) is unchanged by the split.
  """
  if world <= 1:
    return 0
  for attr in ("model.language_model.layers", "language_model.layers",
               "model.layers", "layers"):
    node = encoder
    try:
      for part in attr.split("."):
        node = getattr(node, part)
    except AttributeError:
      continue
    n = 0
    for layer in node:
      attn = getattr(layer, "self_attn", None)
      mlp = getattr(layer, "mlp", None)
      if attn is None or mlp is None:
        continue
      for name in ("q_proj", "k_proj", "v_proj"):
        _column(getattr(attn, name), rank, world)
      _row(attn.o_proj, rank, world, all_reduce)
      for name in ("gate_proj", "up_proj"):
        _column(getattr(mlp, name), rank, world)
      _row(mlp.down_proj, rank, world, all_reduce)
      n += 1
    verbose(f"  [shard-text] sharded {n} layers, per-rank weights now 1/{world}",
            flush=True)
    return n
  verbose("  [shard-text] layer stack not found", flush=True)
  return 0


def find_text_layers(encoder):
  """Return the Qwen3-VL decoder layer `ModuleList`, or `None`."""
  for attr in ("model.language_model.layers", "language_model.layers",
               "model.layers", "layers"):
    node = encoder
    try:
      for part in attr.split("."):
        node = getattr(node, part)
      return node
    except AttributeError:
      continue
  return None


def prepare_text_gather(encoder, rank, world):
  """Pre-slice meta text-layer params for `LayerwiseOffloadManager.gather`."""
  if world <= 1:
    return 0
  layers = find_text_layers(encoder)
  if layers is None:
    return 0
  count = 0
  for layer in layers:
    for module in layer.modules():
      for attr, param in list(module.named_parameters(recurse=False)):
        if (param.dim() >= 1 and param.shape[0] % world == 0
            and param.numel() * param.element_size() >= (1 << 20)):
          full = torch.Size(param.shape)
          n = param.shape[0] // world
          param.data = param.data[rank * n:(rank + 1) * n]
          gspec = getattr(module, "_dt_gather_spec", None)
          if gspec is None:
            gspec = {}
            module._dt_gather_spec = gspec
          gspec[attr] = (rank, world, full)
          count += 1
  return count


def slice_tp_tensor(model, name, tensor):
  """Slice a full checkpoint tensor to match a pre-sharded meta module."""
  mod_name, _, attr = name.rpartition(".")
  mod = model.get_submodule(mod_name) if mod_name else model
  spec = getattr(mod, "_dt_tp_spec", None)
  if spec is not None:
    if spec[0] == "col" and attr in ("weight", "bias"):
      _, rank, world, halves = spec
      return _slice_column_tensor(tensor, rank, world, halves=halves)
    if spec[0] == "row":
      _, rank, world = spec
      if attr == "weight":
        piece = _divide(tensor.shape[1], world)
        return tensor[:, rank * piece:(rank + 1) * piece].contiguous()
      if attr == "bias" and rank != 0:
        return torch.zeros_like(tensor)
  gspec = getattr(mod, "_dt_gather_spec", None)
  if gspec is not None and attr in gspec:
    rank, world, _ = gspec[attr]
    n = _divide(tensor.shape[0], world)
    return tensor[rank * n:(rank + 1) * n].clone()
  return tensor


class Int8WeightLinear(torch.nn.Module):
  """Weight-only INT8 (W8A16) linear matching ``qwen3_vl/jax_text.py``."""

  def __init__(self, linear: torch.nn.Linear, *, row_amax=None, post_fn=None):
    super().__init__()
    from .tt_common import quantize_linear_int8_t
    self.in_features = int(linear.in_features)
    self.out_features = int(linear.out_features)
    self._post_fn = post_fn
    qw_t, w_scale = quantize_linear_int8_t(linear.weight, row_amax=row_amax)
    self.weight_q_t = torch.nn.Parameter(qw_t, requires_grad=False)
    self.weight_scale = torch.nn.Parameter(
        w_scale.reshape(1, -1).contiguous(), requires_grad=False
    )
    if linear.bias is not None:
      self.bias = torch.nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
    else:
      self.register_parameter("bias", None)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    y = torch.matmul(x, self.weight_q_t.to(x.dtype))
    y = (y.float() * self.weight_scale).to(x.dtype)
    if self.bias is not None:
      y = y + self.bias
    return self._post_fn(y) if self._post_fn is not None else y


def quantize_text_encoder_int8(
    encoder, *, device, all_reduce=None, all_gather=None, verbose=print,
) -> int:
  """Convert Qwen3-VL language decoder linears to W8A16 INT8 layer-by-layer.

  Leaves ``embed_tokens`` and the ``visual`` tower in BF16. Call after
  :func:`shard_text_encoder` and before ``encoder.to(device)`` so full BF16
  decoder layers never accumulate in HBM.
  """
  for attr in ("model.language_model.layers", "language_model.layers",
               "model.layers", "layers"):
    node = encoder
    try:
      for part in attr.split("."):
        node = getattr(node, part)
    except AttributeError:
      continue
    n = 0
    for idx, layer in enumerate(node):
      attn = getattr(layer, "self_attn", None)
      mlp = getattr(layer, "mlp", None)
      if attn is None or mlp is None:
        continue
      layer.to(device)
      for name in ("q_proj", "k_proj", "v_proj"):
        mod = getattr(attn, name, None)
        if isinstance(mod, torch.nn.Linear):
          setattr(attn, name, Int8WeightLinear(mod))
          n += 1
      if isinstance(getattr(attn, "o_proj", None), torch.nn.Linear):
        rmax = _global_row_amax(attn.o_proj.weight, all_gather)
        attn.o_proj = Int8WeightLinear(attn.o_proj, row_amax=rmax, post_fn=all_reduce)
        n += 1
      for name in ("gate_proj", "up_proj"):
        mod = getattr(mlp, name, None)
        if isinstance(mod, torch.nn.Linear):
          setattr(mlp, name, Int8WeightLinear(mod))
          n += 1
      if isinstance(getattr(mlp, "down_proj", None), torch.nn.Linear):
        rmax = _global_row_amax(mlp.down_proj.weight, all_gather)
        mlp.down_proj = Int8WeightLinear(mlp.down_proj, row_amax=rmax, post_fn=all_reduce)
        n += 1
      if (idx + 1) % 10 == 0:
        torch.accelerator.synchronize()
    verbose(f"  [text-int8] quantized {n} decoder linears to W8A16 INT8 "
            "(vision & embed_tokens kept BF16)", flush=True)
    return n
  verbose("  [text-int8] layer stack not found", flush=True)
  return 0
