"""Pure-PyTorch OmniVAE T2AV DiT (``BridgedZImageJointModel``) for ``torchax`` & ``torch_tpu``.

Matches :mod:`diffusers_tpu.models.omnivae.jax_dit` bit-for-bit in FP32 CPU
(``max|d| < 1e-6``) and supports:
  - Pre-transposed ``(in, out)`` BF16 weights (zero per-step RHS transpose on TPU).
  - Native XLA-fusable ``torch._scaled_mm`` W8A8 E4M3 FP8 on ``torch_tpu``
    (zero opaque ``jax_op`` barriers, 100% picklable for ``DT_AOT_PERSIST``),
    plus ``hooks.linear`` routing for ``torchax`` ``shard_map``.
  - Modular ``pre_forward`` / ``block_forward(i)`` / ``post_forward`` split so
    ``torch_tpu`` can AOT-compile grouped layers via ``aot_dit.AotBlocks``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers_tpu.backends import tt_common as _tt_common
from diffusers_tpu.models.omnivae import jax_dit as jd


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
  xf = x.float()
  y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
  return y.to(weight.dtype) * weight


def _layer_norm_no_affine(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  xf = x.float()
  m = xf.mean(dim=-1, keepdim=True)
  y = (xf - m) * torch.rsqrt((xf - m).pow(2).mean(dim=-1, keepdim=True) + eps)
  return y.to(x.dtype)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, half: bool = True) -> torch.Tensor:
  """Rotate ``x`` ``[B, S, H, D]`` with ``cos, sin`` ``[B, S, D/2]``."""
  if half:
    xf = x.float()
    c = torch.cat([cos, cos], dim=-1).unsqueeze(2)
    s = torch.cat([sin, sin], dim=-1).unsqueeze(2)
    x1, x2 = xf.chunk(2, dim=-1)
    return (xf * c + torch.cat([-x2, x1], dim=-1) * s).to(x.dtype)
  xf = x.float().reshape(*x.shape[:-1], -1, 2)
  re, im = xf[..., 0], xf[..., 1]
  c, s = cos.unsqueeze(2), sin.unsqueeze(2)
  return torch.stack((re * c - im * s, re * s + im * c), dim=-1).reshape(x.shape).to(x.dtype)


def _time_sinusoid(t: torch.Tensor, dim: int = 256, max_period: float = 10000.0) -> torch.Tensor:
  half = dim // 2
  freqs = torch.exp(
      -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
  )
  a = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
  return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


def dense_attention_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
  """``[B, S, H, D]`` exact FP32-score attention matching ``jax_dit.dense_attention``."""
  scale = 1.0 / math.sqrt(q.shape[-1])
  qt = q.transpose(1, 2)  # [B, H, Sq, D]
  kt = k.transpose(1, 2)  # [B, H, Sk, D]
  vt = v.transpose(1, 2)  # [B, H, Sk, D]
  scores = torch.matmul(qt.float(), kt.float().transpose(-1, -2)) * scale
  if mask is not None:
    scores = torch.where(mask[:, None, None, :], scores, torch.full_like(scores, float("-inf")))
  probs = torch.softmax(scores, dim=-1).to(v.dtype)
  out = torch.matmul(probs.float(), vt.float()).to(v.dtype)
  return out.transpose(1, 2)


@dataclass
class OmniVaeHooks:
  """Backend hooks shared by ``torchax`` (JAX shard_map) and ``torch_tpu``."""
  linear: Optional[Callable[[torch.Tensor, "FastLinear"], torch.Tensor]] = None
  all_gather_sp: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
  video_attn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]], torch.Tensor]] = None
  v2a_attn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None
  sp_size: int = 1


class FastLinear(nn.Module):
  """Pre-transposed BF16 or W8A8 E4M3 FP8 linear matching ``jax_dit._linear``."""

  def __init__(
      self,
      in_features: int,
      out_features: int,
      *,
      bias: bool = False,
      dtype: torch.dtype = torch.bfloat16,
      fp8: bool = False,
  ) -> None:
    super().__init__()
    self.in_features = int(in_features)
    self.out_features = int(out_features)
    self._fp8 = bool(fp8)
    if fp8:
      self.weight_q_t = nn.Parameter(
          torch.empty((in_features, out_features), dtype=torch.float8_e4m3fn),
          requires_grad=False,
      )
      self.weight_scale = nn.Parameter(
          torch.ones((1, out_features), dtype=torch.float32),
          requires_grad=False,
      )
      self.register_parameter("weight_t", None)
      _tt_common.ensure_fp8_linear_ops()
    else:
      self.weight_t = nn.Parameter(
          torch.empty((in_features, out_features), dtype=dtype),
          requires_grad=False,
      )
      self.register_parameter("weight_q_t", None)
      self.register_parameter("weight_scale", None)
    if bias:
      self.bias = nn.Parameter(torch.zeros((out_features,), dtype=dtype), requires_grad=False)
    else:
      self.register_parameter("bias", None)

  def quantize_to_fp8_(self) -> None:
    """In-place on-device quantization of ``weight_t`` -> ``(weight_q_t, weight_scale)``."""
    if self.weight_q_t is not None:
      return
    w32 = self.weight_t.detach().float()
    scale = w32.abs().amax(dim=0, keepdim=True).clamp(min=1e-12) / 448.0  # (1, out)
    wq = (w32 / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    self.weight_q_t = nn.Parameter(wq, requires_grad=False)
    self.weight_scale = nn.Parameter(scale.contiguous(), requires_grad=False)
    self.register_parameter("weight_t", None)
    self._fp8 = True
    _tt_common.ensure_fp8_linear_ops()

  def forward(self, x: torch.Tensor, hooks: Optional[OmniVaeHooks] = None) -> torch.Tensor:
    if hooks is not None and hooks.linear is not None:
      return hooks.linear(x, self)
    if self.weight_q_t is not None:
      orig_shape = x.shape
      if x.device.type == "tpu" and _tt_common.use_fp8_jax_op():
        f8_ops = _tt_common.get_fp8_linear_ops()
        assert f8_ops is not None, "W8A8 FP8 ops not registered; call ensure_fp8_linear_ops() first"
        y = f8_ops[0](x, self.weight_q_t, self.weight_scale)
      elif x.device.type != "cpu":
        x2 = x.reshape(-1, self.in_features)
        x32 = x2.float()
        x_scale = x32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0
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
        x_scale = x32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0
        qx = (x32 / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        y = (torch.matmul(qx, self.weight_q_t.float()) * x_scale * self.weight_scale).to(x.dtype)
      return y + self.bias.to(x.dtype) if self.bias is not None else y
    y = torch.matmul(x.to(self.weight_t.dtype), self.weight_t)
    return y + self.bias.to(self.weight_t.dtype) if self.bias is not None else y


def _make_linear(params: dict[str, Any], prefix: str, dtype: torch.dtype) -> FastLinear:
  has_bias = (prefix + ".bias") in params
  if (prefix + ".weight_q") in params:
    wq = params[prefix + ".weight_q"]
    return FastLinear(wq.shape[0], wq.shape[1], bias=has_bias, dtype=dtype, fp8=True)
  w = params[prefix + ".weight"]
  w_dtype = torch.float32 if prefix.startswith("t_embedder.") else dtype
  return FastLinear(w.shape[0], w.shape[1], bias=has_bias, dtype=w_dtype, fp8=False)


class ZImageBlockTorch(nn.Module):
  """Single Z-Image transformer block (modulated or unmodulated)."""

  def __init__(
      self,
      params: dict[str, Any],
      prefix: str,
      heads: int,
      eps: float,
      modulated: bool,
      dtype: torch.dtype,
  ) -> None:
    super().__init__()
    self.heads = int(heads)
    self.eps = float(eps)
    self.modulated = bool(modulated)
    p = prefix + "."
    if modulated:
      self.adaln_proj = _make_linear(params, p + "adaLN_modulation.0", dtype)
    else:
      self.adaln_proj = None
    d = params[p + "attention_norm1.weight"].shape[0]
    hd = d // heads
    self.attention_norm1 = nn.Parameter(torch.empty((d,), dtype=dtype), requires_grad=False)
    self.attention_norm2 = nn.Parameter(torch.empty((d,), dtype=dtype), requires_grad=False)
    self.norm_q = nn.Parameter(torch.empty((hd,), dtype=dtype), requires_grad=False)
    self.norm_k = nn.Parameter(torch.empty((hd,), dtype=dtype), requires_grad=False)
    self.to_q = _make_linear(params, p + "attention.to_q", dtype)
    self.to_k = _make_linear(params, p + "attention.to_k", dtype)
    self.to_v = _make_linear(params, p + "attention.to_v", dtype)
    self.to_out = _make_linear(params, p + "attention.to_out.0", dtype)
    self.ffn_norm1 = nn.Parameter(torch.empty((d,), dtype=dtype), requires_grad=False)
    self.ffn_norm2 = nn.Parameter(torch.empty((d,), dtype=dtype), requires_grad=False)
    self.w1 = _make_linear(params, p + "feed_forward.w1", dtype)
    self.w2 = _make_linear(params, p + "feed_forward.w2", dtype)
    self.w3 = _make_linear(params, p + "feed_forward.w3", dtype)

  def forward(
      self,
      x: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
      adaln: Optional[torch.Tensor] = None,
      hooks: Optional[OmniVaeHooks] = None,
      half: bool = True,
  ) -> torch.Tensor:
    b, s, d = x.shape
    hd = d // self.heads
    if self.modulated and adaln is not None:
      mod = self.adaln_proj(adaln, hooks).unsqueeze(1)
      scale_a, gate_a, scale_f, gate_f = mod.chunk(4, dim=-1)
      scale_a, scale_f = 1.0 + scale_a, 1.0 + scale_f
      gate_a, gate_f = torch.tanh(gate_a), torch.tanh(gate_f)
    else:
      scale_a = gate_a = scale_f = gate_f = None

    y = _rms_norm(x, self.attention_norm1, self.eps)
    if scale_a is not None:
      y = y * scale_a
    q = _rms_norm(self.to_q(y, hooks).reshape(b, s, self.heads, hd), self.norm_q, 1e-5)
    k = _rms_norm(self.to_k(y, hooks).reshape(b, s, self.heads, hd), self.norm_k, 1e-5)
    v = self.to_v(y, hooks).reshape(b, s, self.heads, hd)
    q = _rope(q, cos, sin, half=half)
    k = _rope(k, cos, sin, half=half)
    out = self.to_out(attn_fn(q, k, v).reshape(b, s, d), hooks)
    out = _rms_norm(out, self.attention_norm2, self.eps)
    x = x + (gate_a * out if gate_a is not None else out)

    y = _rms_norm(x, self.ffn_norm1, self.eps)
    if scale_f is not None:
      y = y * scale_f
    h = F.silu(self.w1(y, hooks)) * self.w3(y, hooks)
    out = _rms_norm(self.w2(h, hooks), self.ffn_norm2, self.eps)
    return x + (gate_f * out if gate_f is not None else out)


class CrossAttnTorch(nn.Module):
  def __init__(self, params: dict[str, Any], prefix: str, heads: int, eps: float, dtype: torch.dtype) -> None:
    super().__init__()
    self.heads = int(heads)
    self.eps = float(eps)
    p = prefix + "."
    hd = params[p + "norm_q.weight"].shape[0]
    self.norm_q = nn.Parameter(torch.empty((hd,), dtype=dtype), requires_grad=False)
    self.norm_k = nn.Parameter(torch.empty((hd,), dtype=dtype), requires_grad=False)
    self.to_q = _make_linear(params, p + "to_q", dtype)
    self.to_k = _make_linear(params, p + "to_k", dtype)
    self.to_v = _make_linear(params, p + "to_v", dtype)
    self.to_out = _make_linear(params, p + "to_out", dtype)

  def forward(
      self,
      xq: torch.Tensor,
      xkv: torch.Tensor,
      qcos: torch.Tensor,
      qsin: torch.Tensor,
      kcos: torch.Tensor,
      ksin: torch.Tensor,
      attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
      hooks: Optional[OmniVaeHooks] = None,
      half: bool = True,
  ) -> torch.Tensor:
    b, sq, d = xq.shape
    sk = xkv.shape[1]
    hd = d // self.heads
    q = _rms_norm(self.to_q(xq, hooks).reshape(b, sq, self.heads, hd), self.norm_q, self.eps)
    k = _rms_norm(self.to_k(xkv, hooks).reshape(b, sk, self.heads, hd), self.norm_k, self.eps)
    v = self.to_v(xkv, hooks).reshape(b, sk, self.heads, hd)
    q = _rope(q, qcos.unsqueeze(0), qsin.unsqueeze(0), half=half)
    k = _rope(k, kcos.unsqueeze(0), ksin.unsqueeze(0), half=half)
    return self.to_out(attn_fn(q, k, v).reshape(b, sq, d), hooks)


class BridgeBlockTorch(nn.Module):
  def __init__(self, params: dict[str, Any], idx: int, heads: int, eps: float, dtype: torch.dtype) -> None:
    super().__init__()
    self.eps = float(eps)
    p = f"{idx}."
    d = params[p + "a2v_norm_q.weight"].shape[0]
    self.a2v_adaln = _make_linear(params, p + "a2v_adaln.proj", dtype)
    self.a2v_norm_q = nn.Parameter(torch.empty((d,), dtype=dtype), requires_grad=False)
    self.a2v_norm_kv = nn.Parameter(torch.empty((d,), dtype=dtype), requires_grad=False)
    self.a2v_norm_out = nn.Parameter(torch.empty((d,), dtype=dtype), requires_grad=False)
    self.a2v_attn = CrossAttnTorch(params, p + "a2v_attn", heads, eps, dtype)

    self.v2a_adaln = _make_linear(params, p + "v2a_adaln.proj", dtype)
    self.v2a_norm_q = nn.Parameter(torch.empty((d,), dtype=dtype), requires_grad=False)
    self.v2a_norm_kv = nn.Parameter(torch.empty((d,), dtype=dtype), requires_grad=False)
    self.v2a_norm_out = nn.Parameter(torch.empty((d,), dtype=dtype), requires_grad=False)
    self.v2a_attn = CrossAttnTorch(params, p + "v2a_attn", heads, eps, dtype)

  def forward(
      self,
      vx: torch.Tensor,
      ax: torch.Tensor,
      vcos: torch.Tensor,
      vsin: torch.Tensor,
      acos: torch.Tensor,
      asin: torch.Tensor,
      t_v: torch.Tensor,
      t_a: torch.Tensor,
      v2a_attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
      gate: Optional[torch.Tensor] = None,
      hooks: Optional[OmniVaeHooks] = None,
      half: bool = True,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    mod_a = self.a2v_adaln(F.silu(t_a), hooks)
    sa, ga = mod_a.chunk(2, dim=-1)
    sa, ga = 1.0 + sa.unsqueeze(1), torch.tanh(ga).unsqueeze(1)
    out_v = self.a2v_attn(
        _rms_norm(vx, self.a2v_norm_q, self.eps) * sa,
        _rms_norm(ax, self.a2v_norm_kv, self.eps),
        vcos, vsin, acos, asin,
        lambda q, k, v: dense_attention_torch(q, k, v, None),
        hooks=hooks, half=half,
    )
    dv = ga * _rms_norm(out_v, self.a2v_norm_out, self.eps)

    mod_v = self.v2a_adaln(F.silu(t_v), hooks)
    sv, gv = mod_v.chunk(2, dim=-1)
    sv, gv = 1.0 + sv.unsqueeze(1), torch.tanh(gv).unsqueeze(1)
    out_a = self.v2a_attn(
        _rms_norm(ax, self.v2a_norm_q, self.eps) * sv,
        _rms_norm(vx, self.v2a_norm_kv, self.eps),
        acos, asin, vcos, vsin,
        v2a_attn_fn,
        hooks=hooks, half=half,
    )
    da = gv * _rms_norm(out_a, self.v2a_norm_out, self.eps)
    if gate is not None:
      g = gate[:, None, None].to(dv.dtype)
      dv = dv * g
      da = da * g
    return dv, da


class JointLayerTorch(nn.Module):
  """Paired video layer + audio layer + cross-modal bridge (unit for ``AotBlocks``)."""

  def __init__(self, v_layer: ZImageBlockTorch, a_layer: ZImageBlockTorch, bridge: BridgeBlockTorch) -> None:
    super().__init__()
    self.v_layer = v_layer
    self.a_layer = a_layer
    self.bridge = bridge

  def forward(
      self,
      vu: torch.Tensor,
      au: torch.Tensor,
      vt: torch.Tensor,
      at: torch.Tensor,
      vcos: torch.Tensor,
      vsin: torch.Tensor,
      acos: torch.Tensor,
      asin: torch.Tensor,
      amask: torch.Tensor,
      v_kv_len: torch.Tensor,
      v_q_mask: torch.Tensor,
      b_vcos: torch.Tensor,
      b_vsin: torch.Tensor,
      b_acos: torch.Tensor,
      b_asin: torch.Tensor,
      gate: Optional[torch.Tensor],
      m: int,
      na: int,
      hooks: Optional[OmniVaeHooks] = None,
      half: bool = True,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    def _v_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
      if hooks is not None and hooks.sp_size > 1 and hooks.all_gather_sp is not None:
        k_x = hooks.all_gather_sp(k[:, :m])
        v_x = hooks.all_gather_sp(v[:, :m])
        k_all = torch.cat([k_x, k[:, m:]], dim=1)
        v_all = torch.cat([v_x, v[:, m:]], dim=1)
      else:
        k_all, v_all = k, v
      if hooks is not None and hooks.video_attn is not None:
        return hooks.video_attn(q, k_all, v_all, v_kv_len, v_q_mask)
      km = torch.arange(k_all.shape[1], device=k_all.device).unsqueeze(0) < v_kv_len.unsqueeze(1)
      return dense_attention_torch(q, k_all, v_all, km)

    def _a_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
      return dense_attention_torch(q, k, v, amask)

    def _v2a_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
      if hooks is not None and hooks.v2a_attn is not None:
        return hooks.v2a_attn(q, k, v)
      return dense_attention_torch(q, k, v, None)

    vu = self.v_layer(vu, vcos, vsin, _v_attn, vt, hooks=hooks, half=half)
    au = self.a_layer(au, acos, asin, _a_attn, at, hooks=hooks, half=half)
    dv, da = self.bridge(
        vu[:, :m], au[:, :na], b_vcos, b_vsin, b_acos, b_asin,
        vt, at, _v2a_attn, gate=gate, hooks=hooks, half=half,
    )
    vu = torch.cat([vu[:, :m] + dv, vu[:, m:]], dim=1)
    au = torch.cat([au[:, :na] + da, au[:, na:]], dim=1)
    return vu, au


class TowerStemTorch(nn.Module):
  def __init__(self, params: dict[str, Any], cfg: dict[str, Any], dtype: torch.dtype) -> None:
    super().__init__()
    self.heads = int(cfg["n_heads"])
    self.eps = float(cfg["norm_eps"])
    self.n_refiner = int(cfg["n_refiner_layers"])
    self.t_mlp0 = _make_linear(params, "t_embedder.mlp.0", torch.float32)
    self.t_mlp2 = _make_linear(params, "t_embedder.mlp.2", torch.float32)
    self.x_embed = _make_linear(params, "all_x_embedder.1-1", dtype)
    d_cap = params["cap_embedder.0.weight"].shape[0]
    self.cap_norm = nn.Parameter(torch.empty((d_cap,), dtype=dtype), requires_grad=False)
    self.cap_proj = _make_linear(params, "cap_embedder.1", dtype)
    self.context_refiner = nn.ModuleList([
        ZImageBlockTorch(params, f"context_refiner.{i}", self.heads, self.eps, False, dtype)
        for i in range(self.n_refiner)
    ])
    self.noise_refiner = nn.ModuleList([
        ZImageBlockTorch(params, f"noise_refiner.{i}", self.heads, self.eps, True, dtype)
        for i in range(self.n_refiner)
    ])
    self.final_adaln = _make_linear(params, "all_final_layer.1-1.adaLN_modulation.1", dtype)
    self.final_linear = _make_linear(params, "all_final_layer.1-1.linear", dtype)

  def embed_time(self, t: torch.Tensor, hooks: Optional[OmniVaeHooks] = None) -> torch.Tensor:
    e = _time_sinusoid(t * 1000.0)
    e = self.t_mlp0(e, hooks)
    e = self.t_mlp2(F.silu(e), hooks)
    return e.to(self.cap_norm.dtype)

  def final(self, u_x: torch.Tensor, adaln: torch.Tensor, hooks: Optional[OmniVaeHooks] = None) -> torch.Tensor:
    scale = 1.0 + self.final_adaln(F.silu(adaln), hooks)
    y = _layer_norm_no_affine(u_x) * scale.unsqueeze(1)
    return self.final_linear(y, hooks)


class OmniVaeJointTorch(nn.Module):
  """Complete ``BridgedZImageJointModel`` in pure PyTorch."""

  def __init__(
      self,
      vp: dict[str, Any],
      ap: dict[str, Any],
      bp: dict[str, Any],
      vconf: dict[str, Any],
      aconf: dict[str, Any],
      dtype: torch.dtype = torch.bfloat16,
  ) -> None:
    super().__init__()
    self.vconf = dict(vconf)
    self.aconf = dict(aconf)
    self.dtype = dtype
    self.n_layers = int(vconf["n_layers"])
    self.video_stem = TowerStemTorch(vp, vconf, dtype)
    self.audio_stem = TowerStemTorch(ap, aconf, dtype)
    vh, veps = int(vconf["n_heads"]), float(vconf["norm_eps"])
    ah, aeps = int(aconf["n_heads"]), float(aconf["norm_eps"])
    self.joint_layers = nn.ModuleList([
        JointLayerTorch(
            ZImageBlockTorch(vp, f"layers.{i}", vh, veps, True, dtype),
            ZImageBlockTorch(ap, f"layers.{i}", ah, aeps, True, dtype),
            BridgeBlockTorch(bp, i, vh, 1e-5, dtype),
        )
        for i in range(self.n_layers)
    ])

  def quantize_fp8_(self, min_dim: int = 512) -> int:
    """In-place on-device E4M3 W8A8 quantization of all large linears."""
    n_q = 0
    for name, mod in self.named_modules():
      if isinstance(mod, FastLinear) and not name.endswith(("t_mlp0", "t_mlp2")):
        if min(mod.in_features, mod.out_features) >= min_dim:
          mod.quantize_to_fp8_()
          n_q += 1
    return n_q

  def pre_forward(
      self,
      vx_local: torch.Tensor,
      ax: torch.Tensor,
      t: torch.Tensor,
      cap: torch.Tensor,
      cap_mask: torch.Tensor,
      vxcos: torch.Tensor,
      vxsin: torch.Tensor,
      vccos: torch.Tensor,
      vcsin: torch.Tensor,
      axcos: torch.Tensor,
      axsin: torch.Tensor,
      accos: torch.Tensor,
      acsin: torch.Tensor,
      hooks: Optional[OmniVaeHooks] = None,
      half: bool = True,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = self.video_stem.cap_norm.dtype
    vx_local = vx_local.to(dtype)
    ax = ax.to(dtype)
    cap = cap.to(dtype)
    b, na = ax.shape[0], ax.shape[1]

    def _v_refiner_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
      if hooks is not None and hooks.sp_size > 1 and hooks.all_gather_sp is not None:
        k_all = hooks.all_gather_sp(k)
        v_all = hooks.all_gather_sp(v)
      else:
        k_all, v_all = k, v
      if hooks is not None and hooks.video_attn is not None:
        return hooks.video_attn(q, k_all, v_all, None, None)
      return dense_attention_torch(q, k_all, v_all, None)

    vt = self.video_stem.embed_time(t, hooks)
    vx_h = self.video_stem.x_embed(vx_local, hooks)
    vc_h = self.video_stem.cap_proj(_rms_norm(cap, self.video_stem.cap_norm, self.video_stem.eps), hooks)
    for blk in self.video_stem.context_refiner:
      vc_h = blk(vc_h, vccos, vcsin, lambda q, k, v: dense_attention_torch(q, k, v, cap_mask), None, hooks=hooks, half=half)
    for blk in self.video_stem.noise_refiner:
      vx_h = blk(vx_h, vxcos, vxsin, _v_refiner_attn, vt, hooks=hooks, half=half)
    vu = torch.cat([vx_h, vc_h], dim=1)
    vcos = torch.cat([vxcos, vccos], dim=1)
    vsin = torch.cat([vxsin, vcsin], dim=1)

    at = self.audio_stem.embed_time(t, hooks)
    ax_h = self.audio_stem.x_embed(ax, hooks)
    ac_h = self.audio_stem.cap_proj(_rms_norm(cap, self.audio_stem.cap_norm, self.audio_stem.eps), hooks)
    for blk in self.audio_stem.context_refiner:
      ac_h = blk(ac_h, accos, acsin, lambda q, k, v: dense_attention_torch(q, k, v, cap_mask), None, hooks=hooks, half=half)
    for blk in self.audio_stem.noise_refiner:
      ax_h = blk(ax_h, axcos, axsin, lambda q, k, v: dense_attention_torch(q, k, v, None), at, hooks=hooks, half=half)
    au = torch.cat([ax_h, ac_h], dim=1)
    amask = torch.cat([torch.ones((b, na), dtype=torch.bool, device=cap_mask.device), cap_mask], dim=1)
    acos = torch.cat([axcos, accos], dim=1)
    asin = torch.cat([axsin, acsin], dim=1)
    return vu, au, vt, at, vcos, vsin, acos, asin, amask

  def post_forward(
      self,
      vu: torch.Tensor,
      au: torch.Tensor,
      vt: torch.Tensor,
      at: torch.Tensor,
      f: int,
      h: int,
      w: int,
      m: int,
      na: int,
      hooks: Optional[OmniVaeHooks] = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    b = vu.shape[0]
    v_local = self.video_stem.final(vu[:, :m], vt, hooks)  # [B, m, 48]
    if hooks is not None and hooks.sp_size > 1 and hooks.all_gather_sp is not None:
      v_full = hooks.all_gather_sp(v_local)
    else:
      v_full = v_local
    vout = v_full.float().reshape(b, f, h, w, -1).permute(0, 4, 1, 2, 3)
    aout = self.audio_stem.final(au[:, :na], at, hooks).float().transpose(1, 2)
    return vout, aout

  def forward_local(
      self,
      vx_local: torch.Tensor,
      ax: torch.Tensor,
      t: torch.Tensor,
      cap: torch.Tensor,
      cap_mask: torch.Tensor,
      vxcos: torch.Tensor,
      vxsin: torch.Tensor,
      vccos: torch.Tensor,
      vcsin: torch.Tensor,
      axcos: torch.Tensor,
      axsin: torch.Tensor,
      accos: torch.Tensor,
      acsin: torch.Tensor,
      b_vcos: torch.Tensor,
      b_vsin: torch.Tensor,
      b_acos: torch.Tensor,
      b_asin: torch.Tensor,
      gate: Optional[torch.Tensor],
      f: int,
      h: int,
      w: int,
      hooks: Optional[OmniVaeHooks] = None,
      half: bool = True,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    b, m = vx_local.shape[0], vx_local.shape[1]
    na = ax.shape[1]
    nv = f * h * w
    vu, au, vt, at, vcos, vsin, acos, asin, amask = self.pre_forward(
        vx_local, ax, t, cap, cap_mask,
        vxcos, vxsin, vccos, vcsin, axcos, axsin, accos, acsin,
        hooks=hooks, half=half,
    )
    v_kv_len = nv + cap_mask.sum(dim=-1).to(torch.int32)
    v_q_mask = torch.cat([torch.ones((b, m), dtype=torch.bool, device=cap_mask.device), cap_mask], dim=1)
    for layer in self.joint_layers:
      vu, au = layer(
          vu, au, vt, at, vcos, vsin, acos, asin, amask,
          v_kv_len, v_q_mask, b_vcos, b_vsin, b_acos, b_asin,
          gate, m, na, hooks=hooks, half=half,
      )
    return self.post_forward(vu, au, vt, at, f, h, w, m, na, hooks=hooks)


def _copy_linear(lin: FastLinear, params: dict[str, Any], prefix: str, converter: Callable[[Any], torch.Tensor]) -> None:
  if lin.weight_q_t is not None:
    lin.weight_q_t = nn.Parameter(converter(params[prefix + ".weight_q"]), requires_grad=False)
    lin.weight_scale = nn.Parameter(converter(params[prefix + ".weight_scale"]), requires_grad=False)
  else:
    lin.weight_t = nn.Parameter(converter(params[prefix + ".weight"]), requires_grad=False)
  if lin.bias is not None:
    lin.bias = nn.Parameter(converter(params[prefix + ".bias"]), requires_grad=False)


def _copy_zblock(blk: ZImageBlockTorch, params: dict[str, Any], prefix: str, converter: Callable[[Any], torch.Tensor]) -> None:
  p = prefix + "."
  if blk.adaln_proj is not None:
    _copy_linear(blk.adaln_proj, params, p + "adaLN_modulation.0", converter)
  blk.attention_norm1 = nn.Parameter(converter(params[p + "attention_norm1.weight"]), requires_grad=False)
  blk.attention_norm2 = nn.Parameter(converter(params[p + "attention_norm2.weight"]), requires_grad=False)
  blk.norm_q = nn.Parameter(converter(params[p + "attention.norm_q.weight"]), requires_grad=False)
  blk.norm_k = nn.Parameter(converter(params[p + "attention.norm_k.weight"]), requires_grad=False)
  _copy_linear(blk.to_q, params, p + "attention.to_q", converter)
  _copy_linear(blk.to_k, params, p + "attention.to_k", converter)
  _copy_linear(blk.to_v, params, p + "attention.to_v", converter)
  _copy_linear(blk.to_out, params, p + "attention.to_out.0", converter)
  blk.ffn_norm1 = nn.Parameter(converter(params[p + "ffn_norm1.weight"]), requires_grad=False)
  blk.ffn_norm2 = nn.Parameter(converter(params[p + "ffn_norm2.weight"]), requires_grad=False)
  _copy_linear(blk.w1, params, p + "feed_forward.w1", converter)
  _copy_linear(blk.w2, params, p + "feed_forward.w2", converter)
  _copy_linear(blk.w3, params, p + "feed_forward.w3", converter)


def _copy_stem(stem: TowerStemTorch, params: dict[str, Any], converter: Callable[[Any], torch.Tensor]) -> None:
  _copy_linear(stem.t_mlp0, params, "t_embedder.mlp.0", converter)
  _copy_linear(stem.t_mlp2, params, "t_embedder.mlp.2", converter)
  _copy_linear(stem.x_embed, params, "all_x_embedder.1-1", converter)
  stem.cap_norm = nn.Parameter(converter(params["cap_embedder.0.weight"]), requires_grad=False)
  _copy_linear(stem.cap_proj, params, "cap_embedder.1", converter)
  for i, blk in enumerate(stem.context_refiner):
    _copy_zblock(blk, params, f"context_refiner.{i}", converter)
  for i, blk in enumerate(stem.noise_refiner):
    _copy_zblock(blk, params, f"noise_refiner.{i}", converter)
  _copy_linear(stem.final_adaln, params, "all_final_layer.1-1.adaLN_modulation.1", converter)
  _copy_linear(stem.final_linear, params, "all_final_layer.1-1.linear", converter)


def _copy_bridge(br: BridgeBlockTorch, params: dict[str, Any], idx: int, converter: Callable[[Any], torch.Tensor]) -> None:
  p = f"{idx}."
  for side, attn in (("a2v", br.a2v_attn), ("v2a", br.v2a_attn)):
    _copy_linear(getattr(br, f"{side}_adaln"), params, f"{p}{side}_adaln.proj", converter)
    setattr(br, f"{side}_norm_q", nn.Parameter(converter(params[f"{p}{side}_norm_q.weight"]), requires_grad=False))
    setattr(br, f"{side}_norm_kv", nn.Parameter(converter(params[f"{p}{side}_norm_kv.weight"]), requires_grad=False))
    setattr(br, f"{side}_norm_out", nn.Parameter(converter(params[f"{p}{side}_norm_out.weight"]), requires_grad=False))
    ap = f"{p}{side}_attn."
    attn.norm_q = nn.Parameter(converter(params[ap + "norm_q.weight"]), requires_grad=False)
    attn.norm_k = nn.Parameter(converter(params[ap + "norm_k.weight"]), requires_grad=False)
    _copy_linear(attn.to_q, params, ap + "to_q", converter)
    _copy_linear(attn.to_k, params, ap + "to_k", converter)
    _copy_linear(attn.to_v, params, ap + "to_v", converter)
    _copy_linear(attn.to_out, params, ap + "to_out", converter)


def bind_params_to_torch(
    model: OmniVaeJointTorch,
    vp: dict[str, Any],
    ap: dict[str, Any],
    bp: dict[str, Any],
    converter: Callable[[Any], torch.Tensor],
) -> OmniVaeJointTorch:
  """Bind numpy or JAX parameter dicts into ``model`` via ``converter`` (e.g. ``torch.from_numpy`` or ``j2t``)."""
  _copy_stem(model.video_stem, vp, converter)
  _copy_stem(model.audio_stem, ap, converter)
  for i, jl in enumerate(model.joint_layers):
    _copy_zblock(jl.v_layer, vp, f"layers.{i}", converter)
    _copy_zblock(jl.a_layer, ap, f"layers.{i}", converter)
    _copy_bridge(jl.bridge, bp, i, converter)
  return model


def _np_to_torch(a: Any) -> torch.Tensor:
  arr = np.asarray(a)
  if str(arr.dtype) == "bfloat16":
    return torch.from_numpy(arr.view(np.uint16).copy()).view(torch.bfloat16)
  if str(arr.dtype) == "float8_e4m3fn":
    return torch.from_numpy(arr.view(np.uint8).copy()).view(torch.float8_e4m3fn)
  return torch.from_numpy(arr.copy())


def load_torch_dit(
    dit_dir: str,
    dtype: torch.dtype = torch.bfloat16,
    *,
    permute_rope: bool = True,
) -> OmniVaeJointTorch:
  """Load OmniVAE DiT directly from ``dit_dir`` into an ``OmniVaeJointTorch`` on CPU."""
  import jax.numpy as jnp
  j_dtype = jnp.bfloat16 if dtype == torch.bfloat16 else jnp.float32
  vp, ap, bp, vconf, aconf = jd.load(dit_dir, j_dtype)
  if permute_rope:
    vp, ap, bp = (jd.permute_rope(d) for d in (vp, ap, bp))
  model = OmniVaeJointTorch(vp, ap, bp, vconf, aconf, dtype=dtype).eval()
  bind_params_to_torch(model, vp, ap, bp, _np_to_torch)
  return model
