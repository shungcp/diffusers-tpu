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
