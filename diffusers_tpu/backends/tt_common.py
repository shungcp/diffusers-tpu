"""Shared ``torch_tpu`` backend primitives for multi-chip TPU inference.

Centralizes the common boilerplate previously duplicated across model-specific
``torch_tpu`` runners (:mod:`tp_h3`, :mod:`torchtpu_omnivae`,
:mod:`torchtpu_moss_image`, :mod:`torchtpu_mova`, :mod:`torchtpu_magi2`):

* :func:`setup_v7x_env` — idempotent ``LIBTPU_INIT_ARGS`` / ``TORCH_TPU_TOPOLOGY``
  defaults (never overrides launcher-provided env vars).
* :func:`tpu_sync` — device-safe synchronization (no-op on CPU).
* :func:`fast_h2d_no_pin` — non-pinning 4-byte ``int32``-bitcast H2D transfer
  for 2-byte tensors (full PCIe DMA bandwidth without host page-pinning OOM).
* :func:`init_tpu_dist_1d` / :func:`init_tpu_dist_2d` — 1D and 2D ``tpu_dist``
  process-group bring-up with clean ``WORLD_SIZE == 1`` fallback.
* AOT-picklable functional collectives (:func:`all_reduce_sum`,
  :func:`all_reduce_op`, :func:`all_gather_wait`, :func:`reduce_scatter_sum`,
  :func:`a2a_single`).
* :func:`quantize_linear_fp8_t` and :class:`TpuFastLinear` — pre-transposed
  BF16 ``(in, out)`` and native E4M3 W8A8 (``torch._scaled_mm``) / W8A16 linear.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist

_DEFAULT_V7X_LIBTPU_ARGS = (
    "--xla_tpu_dvfs_p_state=7 "
    "--slicebuilder_use_insecure_grpc=true "
    "--xla_tpu_enable_latency_hiding_scheduler=true "
    "--xla_tpu_spmd_rng_bit_generator_unsafe=true "
    "--xla_tpu_enable_dot_strength_reduction=true"
)


def setup_v7x_env(
    *,
    topology: str = "2,2,1,2",
    spmd_safe: str = "1",
    libtpu_init_args: str = _DEFAULT_V7X_LIBTPU_ARGS,
) -> None:
  """Set idempotent ``torch_tpu`` v7x defaults without overriding caller env."""
  os.environ.setdefault("TORCH_TPU_TOPOLOGY", topology)
  os.environ.setdefault("DT_SPMD_SAFE", spmd_safe)
  os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")
  os.environ.setdefault("LIBTPU_INIT_ARGS", libtpu_init_args)


def is_v7x_topology(topo: str | None = None) -> bool:
  """Return True for any 4D Ironwood (v7x) topology (e.g. ``2,2,1,2`` or ``2,2,2,2``)."""
  val = (os.environ.get("TORCH_TPU_TOPOLOGY", "") if topo is None else topo).strip()
  parts = [p for p in val.split(",") if p.strip()]
  return len(parts) == 4


def tpu_sync() -> None:
  """Synchronize pending TPU ops if a TPU accelerator is active (no-op on CPU)."""
  if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
    try:
      if hasattr(torch.accelerator, "is_available") and not torch.accelerator.is_available():
        return
      torch.accelerator.synchronize()
      return
    except Exception:
      pass
  if hasattr(torch, "tpu") and hasattr(torch.tpu, "synchronize"):
    torch.tpu.synchronize()


def fast_h2d_no_pin(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
  """Direct-to-device H2D using 4-byte ``int32`` bitcast for 2-byte tensors."""
  t_c = tensor.contiguous()
  flat = t_c.reshape(-1)
  if t_c.element_size() == 2 and (flat.numel() * 2) % 4 == 0:
    dt, sh = flat.dtype, t_c.shape
    return flat.view(torch.int32).to(device).view(dt).reshape(sh)
  return t_c.to(device)


# ---------------------------------------------------------------------------
# AOT-picklable functional collectives (torch.ops._c10d_functional)
# ---------------------------------------------------------------------------


def all_reduce_op(x: torch.Tensor, op: str, group_name: str) -> torch.Tensor:
  """Functional ``all_reduce`` + ``wait_tensor`` safe inside ``spmd_safe`` / AOT."""
  out = torch.ops._c10d_functional.all_reduce(x, op, group_name)
  return torch.ops._c10d_functional.wait_tensor(out)


def all_reduce_sum(x: torch.Tensor, group_name: str) -> torch.Tensor:
  """Functional sum ``all_reduce`` + ``wait_tensor``."""
  return all_reduce_op(x, "sum", group_name)


def all_gather_wait(
    x: torch.Tensor, group_size: int, group_name: str
) -> torch.Tensor:
  """Functional ``all_gather_into_tensor`` along dim 0 + ``wait_tensor``."""
  out = torch.ops._c10d_functional.all_gather_into_tensor(
      x.contiguous(), int(group_size), group_name
  )
  return torch.ops._c10d_functional.wait_tensor(out)


def reduce_scatter_sum(
    x: torch.Tensor, group_size: int, group_name: str
) -> torch.Tensor:
  """Functional sum ``reduce_scatter_tensor`` along dim 0 + ``wait_tensor``."""
  out = torch.ops._c10d_functional.reduce_scatter_tensor(
      x.contiguous(), "sum", int(group_size), group_name
  )
  return torch.ops._c10d_functional.wait_tensor(out)


def a2a_single(
    x: torch.Tensor, group_size: int, group_name: str
) -> torch.Tensor:
  """Equal-split functional ``all_to_all_single`` along dim 0 + ``wait_tensor``."""
  n = int(x.shape[0])
  splits = [n // int(group_size)] * int(group_size)
  out = torch.ops._c10d_functional.all_to_all_single(
      x.contiguous(), splits, splits, group_name
  )
  return torch.ops._c10d_functional.wait_tensor(out)


# ---------------------------------------------------------------------------
# 1D and 2D tpu_dist process-group initialization
# ---------------------------------------------------------------------------


def init_tpu_dist_1d() -> tuple[int, int, Any, str]:
  """Initialize 1D ``tpu_dist`` world group. Returns ``(rank, world, pg, group_name)``."""
  world = int(os.environ.get("WORLD_SIZE", "1"))
  rank = int(os.environ.get("RANK", "0"))
  if world <= 1:
    return 0, 1, None, ""
  if not dist.is_initialized():
    dist.init_process_group(
        backend="tpu_dist",
        init_method="env://",
        world_size=world,
        rank=rank,
    )
  device_group = dist.new_group(list(range(world)), backend="tpu_dist")
  return rank, world, device_group, device_group.group_name


def init_tpu_dist_2d(
    outer_size: int = 2,
    *,
    require_exact: bool = False,
) -> dict[str, Any]:
  """Initialize a 2D ``(outer_size, inner_size)`` ``tpu_dist`` mesh.

  Maps ``rank = outer_rank * inner_size + inner_rank`` (e.g. ``cfg=2 x sp=4``
  or ``cfg=2 x tp=4`` across 8 TPU cores). Safe on ``WORLD_SIZE == 1`` and CPU
  when ``torch_tpu`` is unavailable.
  """
  has_tpu = False
  try:
    import torch_tpu  # noqa: F401

    has_tpu = True
  except ImportError:
    has_tpu = False

  rank = int(os.environ.get("RANK", "0"))
  world = int(os.environ.get("WORLD_SIZE", "1"))
  if require_exact and world % int(outer_size) != 0:
    raise AssertionError(f"outer_size={outer_size} must divide WORLD_SIZE={world}")

  outer = max(1, min(int(outer_size), world))
  assert world % outer == 0, f"outer_size={outer} must divide world={world}"
  inner = world // outer
  outer_rank = rank // inner
  inner_rank = rank % inner

  if world > 1 and not dist.is_initialized():
    dist.init_process_group(
        backend="tpu_dist", init_method="env://", rank=rank, world_size=world
    )

  if has_tpu:
    try:
      device = torch.device("tpu", 0) if world > 1 else torch.device("tpu")
    except RuntimeError:
      device = torch.device("cpu")
  else:
    device = torch.device("cpu")

  my_inner_pg = None
  my_inner_name = ""
  my_outer_pg = None
  my_outer_name = ""
  if world > 1:
    if inner > 1:
      for or_i in range(outer):
        members = [or_i * inner + ir_i for ir_i in range(inner)]
        pg = dist.new_group(members, backend="tpu_dist")
        if or_i == outer_rank:
          my_inner_pg = pg
          my_inner_name = pg.group_name
    if outer > 1:
      for ir_i in range(inner):
        members = [or_i * inner + ir_i for or_i in range(outer)]
        pg = dist.new_group(members, backend="tpu_dist")
        if ir_i == inner_rank:
          my_outer_pg = pg
          my_outer_name = pg.group_name

  return {
      "rank": rank,
      "world": world,
      "device": device,
      # Generic 2D names
      "outer_size": outer,
      "inner_size": inner,
      "outer_rank": outer_rank,
      "inner_rank": inner_rank,
      "outer_pg": my_outer_pg,
      "outer_group_name": my_outer_name,
      "inner_pg": my_inner_pg,
      "inner_group_name": my_inner_name,
      # Legacy convenience aliases used by cfg x sp and cfg x tp runners
      "cp": outer,
      "sp": inner,
      "cfg_size": outer,
      "tp_size": inner,
      "cfg_rank": outer_rank,
      "sp_rank": inner_rank,
      "tp_rank": inner_rank,
      "sp_pg": my_inner_pg,
      "sp_group_name": my_inner_name,
      "tp_pg": my_inner_pg,
      "tp_group_name": my_inner_name,
      "cfg_pg": my_outer_pg,
      "cfg_group_name": my_outer_name,
  }


def finalize_tpu_dist() -> None:
  """Flush stdio, barrier, and exit cleanly without multi-host libtpu atexit hangs."""
  import sys

  sys.stdout.flush()
  sys.stderr.flush()
  if dist.is_initialized():
    try:
      dist.barrier()
    except Exception:
      pass
  if int(os.environ.get("WORLD_SIZE", "1")) > 8:
    os._exit(0)
  if dist.is_initialized():
    dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Pre-transposed BF16 & Native E4M3 FP8 Linear
# ---------------------------------------------------------------------------


def quantize_linear_fp8_t(
    weight_oi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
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
      qw_t, w_scale = quantize_linear_fp8_t(linear.weight)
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


__all__ = [
    "TpuFastLinear",
    "a2a_single",
    "all_gather_wait",
    "all_reduce_op",
    "all_reduce_sum",
    "fast_h2d_no_pin",
    "init_tpu_dist_1d",
    "init_tpu_dist_2d",
    "quantize_linear_fp8_t",
    "reduce_scatter_sum",
    "setup_v7x_env",
    "tpu_sync",
]
