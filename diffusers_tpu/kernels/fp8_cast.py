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

"""The fp8 cast the attention kernels apply to Q and K.

Kept here, free of any torchax import, so the Pallas kernels do not depend
on a runtime. Saturating rather than scaled: these tensors already sit
inside E4M3 range by construction. The scaled path, which needs a
calibrated scale, lives with the quantized linear layer.
"""

import jax.numpy as jnp

from . import e4m3


def quantize_saturating(x: "jnp.ndarray") -> "jnp.ndarray":
  """Casts a JAX array to E4M3, clamping instead of overflowing to NaN.

  Args:
    x: Real-dtype JAX array.

  Returns:
    ``jnp.float8_e4m3fn`` array with ``x``'s shape.
  """
  return jnp.clip(x.astype(jnp.float32), -e4m3.E4M3_MAX, e4m3.E4M3_MAX).astype(
      jnp.float8_e4m3fn
  )


def quantize_v_per_head(
    value: "jnp.ndarray", num_q_heads: int
) -> "tuple[jnp.ndarray, jnp.ndarray]":
  """Per-KV-head dynamic absmax E4M3 quantization for attention values.

  Computed outside ``jax.vmap`` over batch so the ``(num_q_heads,)`` scale
  vector stays unmapped in the Pallas scalar-prefetch operand.

  Args:
    value: ``(B, num_kv_heads, seq_kv, head_dim_v)`` real-dtype array.
    num_q_heads: Query head count (for GQA scale broadcast).

  Returns:
    ``(v_e4m3, v_scale_q)`` where ``v_e4m3`` is ``float8_e4m3fn`` with
    ``value``'s shape and ``v_scale_q`` is ``(num_q_heads,)`` float32.
  """
  v32 = value.astype(jnp.float32)
  v_scale = jnp.maximum(
      jnp.max(jnp.abs(v32), axis=(0, 2, 3)) / e4m3.E4M3_MAX,
      e4m3.EPS,
  )
  v_q = jnp.clip(
      v32 / v_scale[None, :, None, None], -e4m3.E4M3_MAX, e4m3.E4M3_MAX
  ).astype(jnp.float8_e4m3fn)
  repeats = num_q_heads // value.shape[1]
  v_scale_q = jnp.repeat(v_scale, repeats) if repeats > 1 else v_scale
  return v_q, v_scale_q


def fp8_qkv_proj_bhsd(
    q_x: "jnp.ndarray",
    w_q: "jnp.ndarray",
    w_scale: "jnp.ndarray",
    x_scale: "jnp.ndarray | None" = None,
    *,
    w_is_oi: bool = True,
    head_dim: int = 128,
    out_dtype=jnp.bfloat16,
) -> "jnp.ndarray":
  """3D-weight W8A8 E4M3 / INT8 Q/K/V projection returning ``(1, H, S, head_dim)``.

  Reshapes the quantized weight along the output axis into ``(H, head_dim)``
  before ``lax.dot_general`` so XLA can emit the ``(S, H, head_dim)`` result
  directly with ``head_dim`` minor and ``S`` on the sublane axis, avoiding
  post-matmul transpose/relayout copies.
  """
  import jax

  s, k = int(q_x.shape[0]), int(q_x.shape[1])
  out_dim = int(w_q.shape[0] if w_is_oi else w_q.shape[1])
  if head_dim <= 0 or out_dim % head_dim != 0:
    raise ValueError(f"out_dim={out_dim} is not divisible by head_dim={head_dim}")
  h = out_dim // head_dim
  if w_is_oi:
    w3 = w_q.reshape(h, head_dim, k)
    dnums = (((1,), (2,)), ((), ()))
  else:
    w3 = w_q.reshape(k, h, head_dim)
    dnums = (((1,), (0,)), ((), ()))
  if q_x.dtype == jnp.int8 and w_q.dtype == jnp.int8:
    acc = jax.lax.dot_general(
        q_x,
        w3,
        dnums,
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.int32,
    ).astype(jnp.float32)
  else:
    acc = jax.lax.dot_general(
        q_x,
        w3,
        dnums,
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
  ws3 = w_scale.reshape(1, h, head_dim)
  if x_scale is not None:
    y = acc * (x_scale.reshape(s, 1, 1) * ws3)
  else:
    y = acc * ws3
  return jnp.swapaxes(y.astype(out_dtype), 0, 1)[None]


def fp8_to_out_quant_pallas(
    o_hsd: "jnp.ndarray",
) -> "tuple[jnp.ndarray, jnp.ndarray]":
  """Single-pass per-token E4M3 quant + ``(H, L, 128) -> (L, H*128)`` merge.

  On TPU for ``bfloat16`` inputs with ``D == 128``, ``1 <= H <= 128``, and
  ``L >= 128`` divisible by 128, reads each ``(H, bl, 128)`` tile once into
  VMEM, computes the exact per-row ``abs().max()`` across ``(H, 128)``
  (accumulating elementwise across ``H`` before a single lane reduction), and
  writes contiguous ``(bl, H*128)`` E4M3 output with no intermediate f32 spill
  or transpose copies (``bl=256`` when ``H <= 64`` and ``L % 256 == 0``, else
  ``bl=128`` so double-buffered tiles stay within the default 16 MiB Pallas
  VMEM limit). Falls back to the equivalent XLA expression otherwise (set
  ``JAX_PLATFORMS=cpu`` when JIT-tracing on CPU on a TPU host).
  """
  import jax

  h, l, d = int(o_hsd.shape[0]), int(o_hsd.shape[1]), int(o_hsd.shape[2])
  bl_cands = (256, 128) if h <= 64 else (128,)
  bl = next((b for b in bl_cands if l >= b and l % b == 0), 0)
  try:
    is_tpu = jax.default_backend() == "tpu"
    if (is_tpu and isinstance(o_hsd, jax.Array)
        and not isinstance(o_hsd, jax.core.Tracer)):
      is_tpu = all(dev.platform == "tpu" for dev in o_hsd.devices())
  except Exception:  # noqa: BLE001
    is_tpu = False

  if (not is_tpu or bl == 0 or l < 128 or d != 128 or h < 1 or h > 128
      or o_hsd.dtype != jnp.bfloat16):
    qmax = jnp.float32(448.0)
    rmax = jnp.maximum(
        jnp.max(jnp.abs(o_hsd), axis=(0, 2)).astype(jnp.float32),
        jnp.float32(1e-12),
    )
    sc = (rmax / qmax)[:, None]
    inv = (qmax / rmax)[None, :, None]
    o_q, inv = jax.lax.optimization_barrier((o_hsd, inv))
    qo = jnp.clip(o_q.astype(jnp.float32) * inv, -qmax, qmax).astype(
        jnp.float8_e4m3fn
    )
    return jnp.swapaxes(qo, 0, 1).reshape(l, h * d), sc

  from jax.experimental import pallas as pl
  from jax.experimental.pallas import tpu as pltpu

  def _quant_merge(o_ref, q_ref, sc_ref):
    def _amax_body(hi, cur):
      return jnp.maximum(cur, jnp.abs(o_ref[hi, :, :]))

    m = jax.lax.fori_loop(
        1, h, _amax_body, jnp.abs(o_ref[0, :, :]), unroll=True
    )
    qmax = jnp.float32(448.0)
    rmax = jnp.maximum(
        jnp.max(m, axis=1, keepdims=True).astype(jnp.float32),
        jnp.float32(1e-12),
    )
    inv = qmax / rmax
    sc_ref[...] = jnp.broadcast_to(rmax / qmax, (bl, 128))

    def _q_body(hi, _):
      x = o_ref[hi, :, :].astype(jnp.float32) * inv
      q_ref[:, pl.ds(hi * d, d)] = jnp.clip(x, -qmax, qmax).astype(
          jnp.float8_e4m3fn
      )
      return None

    jax.lax.fori_loop(0, h, _q_body, None, unroll=True)

  q_out, sc_out = pl.pallas_call(
      _quant_merge,
      out_shape=(
          jax.ShapeDtypeStruct((l, h * d), jnp.float8_e4m3fn),
          jax.ShapeDtypeStruct((l, 128), jnp.float32),
      ),
      grid=(l // bl,),
      in_specs=[pl.BlockSpec((h, bl, d), lambda i: (0, i, 0))],
      out_specs=(
          pl.BlockSpec((bl, h * d), lambda i: (i, 0)),
          pl.BlockSpec((bl, 128), lambda i: (i, 0)),
      ),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
  )(o_hsd)
  return q_out, sc_out[:, 0:1]
