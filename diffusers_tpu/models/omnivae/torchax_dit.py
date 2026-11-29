"""``torchax`` bridge for OmniVAE T2AV DiT inside the fused 2D ``shard_map``.

Traces :class:`diffusers_tpu.models.omnivae.torch_dit.OmniVaeJointTorch`
directly inside the same single ``shard_map`` as Native JAX (zero extra HBM,
0% dispatch overhead), routing W8A8 E4M3 FP8 linears, ``fixed_m`` Pallas
SplashAttention, and ``v2a`` partial-softmax collectives via ``t2j`` / ``j2t``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torchax

from diffusers_tpu.models.omnivae import jax_dit as jd
from diffusers_tpu.models.omnivae.torch_dit import (
    FastLinear,
    OmniVaeHooks,
    OmniVaeJointTorch,
    bind_params_to_torch,
)


def joint_forward_sp_torchax(
    vp, ap, bp, vconf, aconf,
    video, audio, t, cap, cap_mask,
    v_pos, v_cap_pos, a_pos, a_cap_pos,
    vrope, arope,
    gate=None,
    *,
    sp_axis="tensor",
    sp_size=1,
    video_attn_fn=None,
    half=True,
    env=None,
):
  """Drop-in ``torchax`` replacement for :func:`jax_dit.joint_forward_sp`."""
  env = env or torchax.default_env()
  j2t = env.j2t_iso
  t2j = env.t2j_iso

  b, cv, f, h, w = video.shape
  ta = audio.shape[-1]
  nv = f * h * w
  m = nv // sp_size
  dtype_j = vp["layers.0.attention_norm1.weight"].dtype
  dtype_t = torch.bfloat16 if dtype_j == jnp.bfloat16 else torch.float32

  vx_full = video.astype(dtype_j).transpose(0, 2, 3, 4, 1).reshape(b, nv, cv)
  ax_j = audio.astype(dtype_j).transpose(0, 2, 1)
  cap_j = cap.astype(dtype_j)

  vrope_c_all = jnp.asarray(vrope[0])
  vrope_s_all = jnp.asarray(vrope[1])
  arope_c = jnp.asarray(arope[0])
  arope_s = jnp.asarray(arope[1])

  if sp_size > 1:
    tid = jax.lax.axis_index(sp_axis)
    vx_j = jax.lax.dynamic_slice(vx_full, (0, tid * m, 0), (b, m, cv))
    v_pos_l = jax.lax.dynamic_slice(v_pos, (0, tid * m, 0), (b, m, 3))
    b_vcos = jax.lax.dynamic_slice(vrope_c_all, (tid * m, 0), (m, vrope_c_all.shape[-1]))
    b_vsin = jax.lax.dynamic_slice(vrope_s_all, (tid * m, 0), (m, vrope_s_all.shape[-1]))
  else:
    vx_j = vx_full
    v_pos_l = v_pos
    b_vcos, b_vsin = vrope_c_all, vrope_s_all

  vtables = jd.rope_tables(vconf["axes_dims"], vconf["axes_lens"], vconf["rope_theta"])
  atables = jd.rope_tables(aconf["axes_dims"], aconf["axes_lens"], aconf["rope_theta"])
  vxcos, vxsin = jd.rope_lookup(vtables, v_pos_l)
  vccos, vcsin = jd.rope_lookup(vtables, v_cap_pos)
  axcos, axsin = jd.rope_lookup(atables, a_pos)
  accos, acsin = jd.rope_lookup(atables, a_cap_pos)

  def _linear_hook(x_t: torch.Tensor, mod: FastLinear) -> torch.Tensor:
    xj = t2j(x_t)
    if mod.weight_q_t is not None:
      wq = t2j(mod.weight_q_t)
      ws = t2j(mod.weight_scale)
      f8_max = jnp.float32(448.0)
      x32 = xj.astype(jnp.float32)
      xs = jnp.maximum(jnp.max(jnp.abs(x32), axis=-1, keepdims=True), jnp.float32(1e-12)) / f8_max
      qx = jnp.clip(x32 / xs, -f8_max, f8_max).astype(jnp.float8_e4m3fn)
      yj = (jnp.dot(qx, wq, preferred_element_type=jnp.float32) * xs * ws).astype(xj.dtype)
      if mod.bias is not None:
        yj = yj + t2j(mod.bias).astype(xj.dtype)
      return j2t(yj)
    wj = t2j(mod.weight_t)
    yj = jnp.dot(xj.astype(wj.dtype), wj, preferred_element_type=wj.dtype)
    if mod.bias is not None:
      yj = yj + t2j(mod.bias).astype(wj.dtype)
    return j2t(yj)

  def _all_gather_sp(x_t: torch.Tensor) -> torch.Tensor:
    return j2t(jax.lax.all_gather(t2j(x_t), sp_axis, axis=1, tiled=True))

  def _video_attn_hook(q_t, k_t, v_t, kv_len_t, q_mask_t):
    qj, kj, vj = t2j(q_t), t2j(k_t), t2j(v_t)
    kv_j = None if kv_len_t is None else t2j(kv_len_t)
    qm_j = None if q_mask_t is None else t2j(q_mask_t)
    if video_attn_fn is not None:
      return j2t(video_attn_fn(qj, kj, vj, kv_j, qm_j))
    if kv_j is None:
      return j2t(jd.dense_attention(qj, kj, vj, None))
    km = jnp.arange(kj.shape[1])[None] < kv_j[:, None]
    return j2t(jd.dense_attention(qj, kj, vj, km))

  def _v2a_attn_hook(q_t, k_t, v_t):
    qj, kj, vj = t2j(q_t), t2j(k_t), t2j(v_t)
    if sp_size == 1:
      return j2t(jd.dense_attention(qj, kj, vj, None))
    s = jnp.einsum("bqhd,bkhd->bhqk", qj, kj, preferred_element_type=jnp.float32) / np.sqrt(qj.shape[-1])
    mx = jax.lax.pmax(jnp.max(s, -1, keepdims=True), sp_axis)
    e = jnp.exp(s - mx)
    l = jax.lax.psum(jnp.sum(e, -1, keepdims=True), sp_axis)
    o = jax.lax.psum(
        jnp.einsum("bhqk,bkhd->bqhd", e.astype(vj.dtype), vj, preferred_element_type=jnp.float32),
        sp_axis,
    )
    return j2t((o / jnp.transpose(l, (0, 2, 1, 3))).astype(vj.dtype))

  hooks = OmniVaeHooks(
      linear=_linear_hook,
      all_gather_sp=_all_gather_sp if sp_size > 1 else None,
      video_attn=_video_attn_hook,
      v2a_attn=_v2a_attn_hook,
      sp_size=sp_size,
  )

  # Build skeleton on meta device and bind live JAX tracer leaves via j2t (0 extra HBM).
  with torch.device("meta"):
    model = OmniVaeJointTorch(vp, ap, bp, vconf, aconf, dtype=dtype_t)
  bind_params_to_torch(model, vp, ap, bp, j2t)

  with env:
    vout_t, aout_t = model.forward_local(
        j2t(vx_j), j2t(ax_j), j2t(t), j2t(cap_j), j2t(cap_mask),
        j2t(vxcos), j2t(vxsin), j2t(vccos), j2t(vcsin),
        j2t(axcos), j2t(axsin), j2t(accos), j2t(acsin),
        j2t(b_vcos), j2t(b_vsin), j2t(arope_c), j2t(arope_s),
        None if gate is None else j2t(gate),
        f, h, w,
        hooks=hooks,
        half=half,
    )
  return t2j(vout_t), t2j(aout_t)
