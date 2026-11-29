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


def _quantize_linear_fp8_t(weight_oi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantize ``(out, in)`` weight to pre-transposed ``(in, out)`` E4M3 + ``(out,)`` f32 scale."""
  w32 = weight_oi.detach().float()
  scale = w32.abs().amax(dim=1).clamp(min=1e-12) / 448.0  # (out,)
  qw = (w32 / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
  return qw.transpose(0, 1).contiguous(), scale.contiguous()


class TpuFastLinear(torch.nn.Module):
  """TPU-optimized linear supporting pre-transposed BF16 and W8A8/W8A16 FP8.

  Exposes :meth:`forward_local` (matmul + bias without TP collective) so
  ``segmented_mod_tt``'s 2-Slab ``DT_POST_ATTN_PIPE=1`` pipeline composes
  seamlessly with both BF16 pre-transposed and FP8 weights.
  """

  def __init__(
      self,
      linear: torch.nn.Linear,
      *,
      fp8: bool = False,
      fp8_op=None,
      fp8_mode: str = "w8a8",
      post_fn=None,
  ) -> None:
    super().__init__()
    del fp8_op  # native torch._scaled_mm / cast needs no opaque jax_op
    self.in_features = int(linear.in_features)
    self.out_features = int(linear.out_features)
    self._fp8 = bool(fp8)
    self._fp8_mode = fp8_mode
    self._post_fn = post_fn
    if fp8:
      qw_t, w_scale = _quantize_linear_fp8_t(linear.weight)
      self.weight_q_t = torch.nn.Parameter(qw_t, requires_grad=False)
      # Keep (1, out) so torch._scaled_mm takes scale_b directly with zero reshape.
      self.weight_scale = torch.nn.Parameter(
          w_scale.reshape(1, -1).contiguous(), requires_grad=False
      )
      self.register_parameter("weight_t", None)
    else:
      wt = linear.weight.detach().transpose(0, 1).contiguous()
      self.weight_t = torch.nn.Parameter(wt, requires_grad=False)
      self.register_parameter("weight_q_t", None)
      self.register_parameter("weight_scale", None)
    if linear.bias is not None:
      self.bias = torch.nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
    else:
      self.register_parameter("bias", None)

  def forward_local(self, x: torch.Tensor) -> torch.Tensor:
    if self.weight_q_t is not None:
      orig_shape = x.shape
      if self._fp8_mode == "w8a16":
        if x.device.type != "cpu":
          y = (
              torch.matmul(x, self.weight_q_t.to(x.dtype)).float()
              * self.weight_scale
          ).to(x.dtype)
        else:
          acc = torch.matmul(x.float(), self.weight_q_t.float())
          y = (acc * self.weight_scale).to(x.dtype)
      else:
        if x.device.type != "cpu":
          # Native PyTorch/XLA E4M3 W8A8 MXU matmul via torch._scaled_mm:
          # unlike an opaque jax_op custom_call, XLA fuses norm/SwiGLU with
          # activation quantization and overlaps DT_POST_ATTN_PIPE all-reduce
          # with the FP8 MXU matmul via Latency Hiding Scheduler!
          x2 = x.reshape(-1, self.in_features)
          x32 = x2.float()
          row_max = x32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
          x_scale = row_max / 448.0
          qx = (x32 / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
          y2 = torch._scaled_mm(
              qx,
              self.weight_q_t,
              scale_a=x_scale,
              scale_b=self.weight_scale,
              out_dtype=x.dtype,
          )
          y = y2.reshape(*orig_shape[:-1], self.out_features)
        else:
          x32 = x.float()
          row_max = x32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
          x_scale = row_max / 448.0
          qx = (x32 / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
          acc = torch.matmul(qx, self.weight_q_t.float())
          y = (acc * x_scale * self.weight_scale).to(x.dtype)
    else:
      y = torch.matmul(x, self.weight_t)
    return y + self.bias if self.bias is not None else y

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    y = self.forward_local(x)
    return self._post_fn(y) if self._post_fn is not None else y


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
  if isinstance(proj, torch.nn.Linear):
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


def init_parallel():
  """Brings up the distributed group. Returns (rank, world, all_reduce).

  Falls back to one rank when the launcher did not start a group, so the
  single-chip path keeps working unchanged.
  """
  import os

  world = int(os.environ.get("WORLD_SIZE", 1))
  rank = int(os.environ.get("RANK", 0))
  if world == 1:
    init_parallel.all_gather = lambda t, dim=-1: t
    return 0, 1, lambda t: t

  import torch.distributed as dist

  if not dist.is_initialized():
    dist.init_process_group(
        backend="tpu_dist",
        init_method="env://",
        world_size=world,
        rank=rank,
    )
  device_group = dist.new_group(list(range(world)), backend="tpu_dist")
  group_name = device_group.group_name
  init_parallel.group_name = group_name
  init_parallel.device_group = device_group

  def _all_reduce(input_: torch.Tensor) -> torch.Tensor:
    if torch.compiler.is_compiling():
      t = torch.ops._c10d_functional.all_reduce(input_, "sum", group_name)
      return torch.ops._c10d_functional.wait_tensor(t)
    dist.all_reduce(input_, group=device_group)
    return input_

  def _all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if dim < 0:
      dim += input_.dim()
    if torch.compiler.is_compiling():
      input_size = list(input_.size())
      output = torch.ops._c10d_functional.all_gather_into_tensor(
          input_.contiguous(), world, group_name
      )
      output = torch.ops._c10d_functional.wait_tensor(output)
      if dim != 0:
        output = output.reshape([world] + input_size)
        output = output.movedim(0, dim)
      input_size[dim] *= world
      return output.reshape(input_size)
    input_size = list(input_.size())
    output_tensor = torch.empty(
        [world * input_size[0]] + input_size[1:],
        dtype=input_.dtype,
        device=input_.device,
    )
    dist.all_gather_into_tensor(
        output_tensor, input_.contiguous(), group=device_group
    )
    if dim != 0:
      output_tensor = output_tensor.reshape([world] + input_size)
      output_tensor = output_tensor.movedim(0, dim)
      input_size[dim] *= world
      output_tensor = output_tensor.reshape(input_size)
    return output_tensor

  init_parallel.all_gather = _all_gather
  init_parallel.group_name = group_name
  return rank, world, _all_reduce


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
