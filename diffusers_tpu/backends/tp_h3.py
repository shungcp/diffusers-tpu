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


def _column(linear, rank, world, *, halves=1):
  """Keep this rank's slice of the output features.

  `halves` is for SwiGLU, whose projection emits `[gate | up]` in one
  tensor: splitting it as a single block would hand rank 0 all of the
  gate and rank 1 all of the up, which is not the same function. Each
  half is sliced separately and the pieces re-joined.
  """
  out, _ = linear.weight.shape
  per = _divide(out, halves)
  piece = _divide(per, world)
  rows = torch.cat([
      linear.weight.data[h * per + rank * piece: h * per + (rank + 1) * piece]
      for h in range(halves)
  ])
  linear.weight.data = rows
  if linear.bias is not None:
    linear.bias.data = torch.cat([
        linear.bias.data[h * per + rank * piece: h * per + (rank + 1) * piece]
        for h in range(halves)
    ])
  linear.out_features = rows.shape[0]


def _row(linear, rank, world, all_reduce):
  """Keep this rank's slice of the input features and sum the outputs."""
  _, inp = linear.weight.shape
  piece = _divide(inp, world)
  linear.weight.data = linear.weight.data[:, rank * piece:(rank + 1) * piece]
  linear.in_features = piece
  # The bias must not be added once per rank.
  if linear.bias is not None and rank != 0:
    linear.bias.data = torch.zeros_like(linear.bias.data)
  linear.register_forward_hook(lambda _m, _i, out: all_reduce(out))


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
  linear.register_forward_hook(
      lambda _m, _i, out: all_gather(out, dim=-1)
  )


def shard_transformer(transformer, rank, world, all_reduce, all_gather=None):
  """Slice every block of a stock H3 transformer across `world` ranks."""
  if world == 1:
    return 0
  done = 0
  for block in transformer.transformer_blocks:
    attn = block.attn
    for name in ("to_q", "to_k", "to_v"):
      _column(getattr(attn, name), rank, world)
    _row(attn.to_out[0], rank, world, all_reduce)
    attn.heads = _divide(attn.heads, world)
    if hasattr(attn, "inner_dim"):
      attn.inner_dim = _divide(attn.inner_dim, world)
    # `ff` is diffusers' FeedForward with activation_fn="swiglu":
    # net[0] is the activation holding the projection, net[2] the
    # output linear.
    act = block.ff.net[0]
    proj = getattr(act, "proj", None)
    if proj is not None:
      _column(proj, rank, world, halves=2)
    _row(block.ff.net[2], rank, world, all_reduce)
    if all_gather is not None and getattr(block, "adaln_proj", None) is not None:
      _adaln(block.adaln_proj, rank, world, all_gather)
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


from .tt_common import (  # noqa: E402
    TpuFastLinear,
    all_gather_wait as _all_gather_wait,
    all_reduce_sum as _all_reduce_sum,
    init_tpu_dist_1d as _init_tpu_dist_1d,
    init_tpu_dist_2d as _init_tpu_dist_2d,
    quantize_linear_fp8_t as _quantize_linear_fp8_t,
)


def convert_block_linears(
    block,
    *,
    fp8: bool = False,
    pretranspose: bool = True,
    all_reduce=None,
    all_gather=None,
    fp8_op=None,
    fp8_mode: str = "w8a8",
) -> int:
  """Replace a block's 6 main linears (+ optional adaln_proj) with :class:`TpuFastLinear`.

  Leaves ``adaln_proj.linear`` in BF16 (matching ``jax_dit.quantize_transformer_fp8``),
  pre-transposing it only when ``pretranspose=True``.
  """
  if not fp8 and not pretranspose:
    return 0
  n = 0
  attn = block.attn
  for name in ("to_q", "to_k", "to_v"):
    mod = getattr(attn, name, None)
    if isinstance(mod, torch.nn.Linear):
      setattr(attn, name, TpuFastLinear(mod, fp8=fp8, fp8_op=fp8_op, fp8_mode=fp8_mode))
      n += 1
  if isinstance(attn.to_out[0], torch.nn.Linear):
    attn.to_out[0] = TpuFastLinear(
        attn.to_out[0], fp8=fp8, fp8_op=fp8_op, fp8_mode=fp8_mode, post_fn=all_reduce
    )
    n += 1
  act = block.ff.net[0]
  proj = getattr(act, "proj", None)
  # Under DT_TT_FSDP=1 (BF16), ff.net[0].proj is column-parallel and all-gathered
  # along dim 0 into (2*ffn_tot, hidden); keeping standard (out, in) avoids a
  # 308 MB/blk (15.4 GB/step) transpose inside einsum("blc,wcd->blwd").
  if isinstance(proj, torch.nn.Linear) and not (
      os.environ.get("DT_TT_FSDP") == "1" and not fp8
  ):
    act.proj = TpuFastLinear(proj, fp8=fp8, fp8_op=fp8_op, fp8_mode=fp8_mode)
    n += 1
  if isinstance(block.ff.net[2], torch.nn.Linear):
    block.ff.net[2] = TpuFastLinear(
        block.ff.net[2], fp8=fp8, fp8_op=fp8_op, fp8_mode=fp8_mode, post_fn=all_reduce
    )
    n += 1
  adaln = getattr(block, "adaln_proj", None)
  if pretranspose and adaln is not None and isinstance(getattr(adaln, "linear", None), torch.nn.Linear):
    # Preserve AdaLN in BF16 (fp8 error accumulates across 50 blocks), keeping its all_gather hook.
    ag_fn = (lambda out, _ag=all_gather: _ag(out, dim=-1)) if all_gather is not None else None
    adaln.linear = TpuFastLinear(adaln.linear, fp8=False, post_fn=ag_fn)
    n += 1
  return n


def convert_transformer_linears(
    transformer,
    *,
    fp8: bool = False,
    pretranspose: bool = True,
    all_reduce=None,
    all_gather=None,
    device=None,
    fp8_mode: str = "w8a8",
    verbose=print,
) -> int:
  """Convert all transformer blocks' linears to :class:`TpuFastLinear` (optionally moving to ``device`` per block)."""
  if not fp8 and not pretranspose:
    if device is not None:
      for blk in transformer.transformer_blocks:
        blk.to(device)
    return 0
  fp8_op = None
  total = 0
  for blk in transformer.transformer_blocks:
    if device is not None:
      blk.to(device)
    total += convert_block_linears(
        blk,
        fp8=fp8,
        pretranspose=pretranspose,
        all_reduce=all_reduce,
        all_gather=all_gather,
        fp8_op=fp8_op,
        fp8_mode=fp8_mode,
    )
  verbose(
      f"  [tp-h3] converted {total} block linears across {len(transformer.transformer_blocks)} blocks "
      f"(fp8={fp8}{'/' + fp8_mode if fp8 else ''}, pretranspose={pretranspose})",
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
  if dp_size is None:
    if world > 8:
      if 0 < local_world <= 8 and world % local_world == 0:
        outer = world // local_world
      elif world % 8 == 0:
        outer = world // 8
      else:
        outer = 1
    else:
      outer = 1
  else:
    outer = int(dp_size)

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
