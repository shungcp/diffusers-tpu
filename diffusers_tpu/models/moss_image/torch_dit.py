"""Pure-PyTorch MOSS-Image 5B DiT for native ``torch_tpu`` (and CPU parity).

Exact 1:1 mirror of ``diffusers_tpu.models.moss_image.jax_dit``:
  * 42 single-stream joint layers (dim=3072, 24 heads x 128, FFN=8192)
  * SiTU activation: (4*tanh(g/4)*sigmoid(g)) * (25*tanh(h/25))
  * RMSNorm (fp32 variance, eps=1e-6)
  * Shared 6-vector AdaLN across all 42 layers + 2-vector video head modulation
  * 2 bidirectional text-refinement blocks (run ONCE per prompt before the loop)
  * 4-way Tensor Parallelism per CFG half (column-sharded q/k/v/ffn_up/ffn_gate,
    row-sharded o/ffn_down with 1 all-reduce per sub-layer)
  * FastLinear: on-TPU pre-transposed BF16 (in, out) and native XLA-fusable
    ``torch._scaled_mm`` E4M3 W8A8 FP8 with shared per-token activation
    quantization for (q, k, v) and (ffn_up, ffn_gate).
"""
import glob
import json
import os
from typing import Callable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers_tpu.backends import tt_common as _tt_common


def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
  xf = x.float()
  y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6)
  return y.to(x.dtype) * weight


def _situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
  return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (
      25.0 * torch.tanh(hidden / 25.0)
  )


def _rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
  """x: [B, S, H, D], rope: [B, S, D] (sin | cos halves)."""
  sin, cos = rope.chunk(2, dim=-1)
  sin = torch.cat((sin, sin), dim=-1).unsqueeze(2)
  cos = torch.cat((cos, cos), dim=-1).unsqueeze(2)
  a, b = x.chunk(2, dim=-1)
  return x * cos + torch.cat((-b, a), dim=-1) * sin


def quantize_act_e4m3(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
  """Per-token symmetric E4M3 activation quantization."""
  x2 = x.reshape(-1, x.shape[-1])
  x32 = x2.float()
  scale = (x32.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
  qx = (x32 / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
  return qx, scale


class FastLinear(nn.Module):
  """TPU-friendly linear storing weights pre-transposed as ``(in, out)``.

  Supports BF16 ``torch.matmul`` and native ``torch._scaled_mm`` E4M3 W8A8 FP8
  (with shared activation quantization via :meth:`forward_q`).
  """

  def __init__(
      self,
      weight_out_in: torch.Tensor,
      bias: Optional[torch.Tensor] = None,
      *,
      fp8: bool = False,
  ) -> None:
    super().__init__()
    self.in_features = int(weight_out_in.shape[1])
    self.out_features = int(weight_out_in.shape[0])
    self.is_fp8 = bool(fp8)
    wt = weight_out_in.detach().transpose(0, 1).contiguous()  # (in, out)
    if fp8:
      w32 = wt.float()
      w_scale = (w32.abs().amax(dim=0, keepdim=True) / 448.0).clamp(min=1e-12)
      qw = (w32 / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
      self.weight_q_t = nn.Parameter(qw.contiguous(), requires_grad=False)
      self.weight_scale = nn.Parameter(w_scale.contiguous(), requires_grad=False)
      self.register_parameter("weight_t", None)
      _tt_common.ensure_fp8_linear_ops()
    else:
      self.weight_t = nn.Parameter(wt, requires_grad=False)
      self.register_parameter("weight_q_t", None)
      self.register_parameter("weight_scale", None)
    if bias is not None:
      self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
    else:
      self.register_parameter("bias", None)

  def forward_q(
      self,
      qx: torch.Tensor,
      x_scale: torch.Tensor,
      orig_lead: Tuple[int, ...],
      out_dtype: torch.dtype,
  ) -> torch.Tensor:
    if (qx.device.type == "tpu"
        and out_dtype == torch.bfloat16
        and _tt_common.use_fp8_jax_op()):
      f8_ops = _tt_common.get_fp8_linear_ops()
      assert f8_ops is not None, "W8A8 FP8 ops not registered; call ensure_fp8_linear_ops() first"
      y2 = f8_ops[1](qx, x_scale, self.weight_q_t, self.weight_scale)
    elif qx.device.type != "cpu":
      y2 = torch._scaled_mm(
          qx,
          self.weight_q_t,
          scale_a=x_scale,
          scale_b=self.weight_scale,
          out_dtype=out_dtype,
      )
    else:
      y2 = (
          torch.matmul(qx.float(), self.weight_q_t.float())
          * x_scale
          * self.weight_scale
      ).to(out_dtype)
    y = y2.reshape(*orig_lead, self.out_features)
    return y + self.bias if self.bias is not None else y

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    if self.weight_q_t is not None:
      qx, x_scale = quantize_act_e4m3(x)
      return self.forward_q(qx, x_scale, tuple(x.shape[:-1]), x.dtype)
    wt = self.weight_t.to(x.dtype) if self.weight_t.dtype != x.dtype else self.weight_t
    y = torch.matmul(x, wt)
    return y + self.bias.to(x.dtype) if self.bias is not None else y


class TextRefinementBlock(nn.Module):
  """One bidirectional text-refinement block (replicated, BF16/FP32)."""

  def __init__(self, state: dict, pre: str, heads: int, dtype: torch.dtype) -> None:
    super().__init__()
    self.heads = int(heads)
    for name in ("norm1", "norm2", "q_norm", "k_norm"):
      self.register_parameter(
          name, nn.Parameter(state[f"{pre}.{name}.weight"].to(dtype), requires_grad=False)
      )
    for name in ("qkv", "proj", "ffn_gate", "ffn_up", "ffn_down"):
      w = state[f"{pre}.{name}.weight"].to(dtype)
      b = state.get(f"{pre}.{name}.bias")
      b = None if b is None else b.to(dtype)
      setattr(self, name, FastLinear(w, b, fp8=False))

  def forward(
      self, x: torch.Tensor, text_rope: torch.Tensor, key_mask: torch.Tensor
  ) -> torch.Tensor:
    b, s, d = x.shape
    q, k, v = self.qkv(_rms_norm(x, self.norm1)).chunk(3, dim=-1)
    hd = d // self.heads
    q = _rotate(_rms_norm(q.reshape(b, s, self.heads, hd), self.q_norm), text_rope)
    k = _rotate(_rms_norm(k.reshape(b, s, self.heads, hd), self.k_norm), text_rope)
    v = v.reshape(b, s, self.heads, hd)
    out = F.scaled_dot_product_attention(
        q.to(v.dtype).transpose(1, 2),
        k.to(v.dtype).transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=key_mask[:, None, None, :],
    ).transpose(1, 2).reshape(b, s, d)
    x = x + self.proj(out)
    y = _rms_norm(x, self.norm2)
    return x + self.ffn_down(_situ(self.ffn_up(y), self.ffn_gate(y)))


class MossJointLayerTorch(nn.Module):
  """One MOSS-Image joint DiT layer, optionally 4-way TP sharded & FP8."""

  def __init__(
      self,
      state: dict,
      layer_idx: int,
      heads: int,
      *,
      dtype: torch.dtype = torch.bfloat16,
      fp8: bool = False,
      tp_rank: int = 0,
      tp_world: int = 1,
      skip_capable: bool = False,
  ) -> None:
    super().__init__()
    assert heads % tp_world == 0
    self.layer_idx = int(layer_idx)
    self.local_heads = heads // tp_world
    self.is_fp8 = bool(fp8)
    self.skip_capable = bool(skip_capable)
    pre = f"layers.{layer_idx}"

    def _col(w: torch.Tensor) -> torch.Tensor:
      if tp_world == 1:
        return w
      chunk = w.shape[0] // tp_world
      return w[tp_rank * chunk : (tp_rank + 1) * chunk].contiguous()

    def _row(w: torch.Tensor) -> torch.Tensor:
      if tp_world == 1:
        return w
      chunk = w.shape[1] // tp_world
      return w[:, tp_rank * chunk : (tp_rank + 1) * chunk].contiguous()

    for name in ("norm1", "norm2", "q_norm", "k_norm"):
      self.register_parameter(
          name, nn.Parameter(state[f"{pre}.{name}.weight"].to(dtype), requires_grad=False)
      )
    self.q = FastLinear(_col(state[f"{pre}.proj.q.weight"].to(dtype)), fp8=fp8)
    self.k = FastLinear(_col(state[f"{pre}.proj.k.weight"].to(dtype)), fp8=fp8)
    self.v = FastLinear(_col(state[f"{pre}.proj.v.weight"].to(dtype)), fp8=fp8)
    self.o = FastLinear(_row(state[f"{pre}.proj.o.weight"].to(dtype)), fp8=fp8)
    up_w, gate_w = state[f"{pre}.proj.ffn_up_gate.weight"].to(dtype).chunk(2, dim=0)
    self.ffn_up = FastLinear(_col(up_w), fp8=fp8)
    self.ffn_gate = FastLinear(_col(gate_w), fp8=fp8)
    self.ffn_down = FastLinear(_row(state[f"{pre}.proj.ffn_down.weight"].to(dtype)), fp8=fp8)

  def forward(
      self,
      x: torch.Tensor,
      rope: torch.Tensor,
      mod: torch.Tensor,
      kv_len: torch.Tensor,
      skip_flag: torch.Tensor,
      *,
      attn_fn: Callable,
      all_reduce_fn: Optional[Callable] = None,
  ) -> torch.Tensor:
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = (
        mod[:, i].unsqueeze(1) for i in range(6)
    )
    dtype = self.norm1.dtype
    y = (_rms_norm(x, self.norm1) * (1.0 + scale_a) + shift_a).to(dtype)
    b, s, _ = y.shape
    shape = (b, s, self.local_heads, -1)
    if self.is_fp8:
      qy, ys = quantize_act_e4m3(y)
      lead = (b, s)
      q = _rms_norm(self.q.forward_q(qy, ys, lead, dtype).reshape(shape), self.q_norm)
      k = _rms_norm(self.k.forward_q(qy, ys, lead, dtype).reshape(shape), self.k_norm)
      v = self.v.forward_q(qy, ys, lead, dtype).reshape(shape)
    else:
      q = _rms_norm(self.q(y).reshape(shape), self.q_norm)
      k = _rms_norm(self.k(y).reshape(shape), self.k_norm)
      v = self.v(y).reshape(shape)

    q = _rotate(q, rope).to(v.dtype)
    k = _rotate(k, rope).to(v.dtype)
    out = attn_fn(q, k, v, kv_len).reshape(b, s, -1)
    o = self.o(out)
    if all_reduce_fn is not None:
      o = all_reduce_fn(o)
    x_next = x + o * gate_a

    y2 = (_rms_norm(x_next, self.norm2) * (1.0 + scale_f) + shift_f).to(dtype)
    if self.is_fp8:
      qy2, ys2 = quantize_act_e4m3(y2)
      lead = (b, s)
      h = _situ(
          self.ffn_up.forward_q(qy2, ys2, lead, dtype),
          self.ffn_gate.forward_q(qy2, ys2, lead, dtype),
      )
    else:
      h = _situ(self.ffn_up(y2), self.ffn_gate(y2))
    d_out = self.ffn_down(h)
    if all_reduce_fn is not None:
      d_out = all_reduce_fn(d_out)
    x_next = x_next + d_out * gate_f
    if self.skip_capable:
      return torch.where(skip_flag[:, None, None], x, x_next)
    return x_next


class MossDiTTorch(nn.Module):
  """Complete MOSS-Image 5B DiT in pure PyTorch with modular runners."""

  def __init__(
      self,
      state: dict,
      config: dict,
      *,
      dtype: torch.dtype = torch.bfloat16,
      fp8: bool = False,
      tp_rank: int = 0,
      tp_world: int = 1,
      skip_layers: Sequence[int] = (22,),
  ) -> None:
    super().__init__()
    self.config = dict(config)
    self.num_layers = int(config["num_layers"])
    self.num_heads = int(config["num_heads"])
    self.dim = int(config["dim"])
    self.tp_rank = int(tp_rank)
    self.tp_world = int(tp_world)
    self.dtype = dtype
    skip_set = set(int(i) for i in skip_layers)

    def _lin(name: str) -> FastLinear:
      w = state[name + ".weight"].to(dtype)
      b = state.get(name + ".bias")
      return FastLinear(w, None if b is None else b.to(dtype), fp8=False)

    self.time_embed_0 = _lin("time_embedding.0")
    self.time_embed_2 = _lin("time_embedding.2")
    self.shared_block_modulation = _lin("shared_block_modulation")
    self.video_head_modulation = _lin("video_head_modulation")
    self.video_embedder = _lin("video_embedder")
    self.text_proj = _lin("text_embedder.proj")
    self.text_blocks = nn.ModuleList([
        TextRefinementBlock(state, f"text_embedder.blocks.{t}", self.num_heads, dtype)
        for t in range(2)
    ])
    self.layers = nn.ModuleList([
        MossJointLayerTorch(
            state,
            i,
            self.num_heads,
            dtype=dtype,
            fp8=fp8,
            tp_rank=tp_rank,
            tp_world=tp_world,
            skip_capable=(i in skip_set),
        )
        for i in range(self.num_layers)
    ])
    self.final_norm_video = nn.Parameter(
        state["final_norm_video.weight"].to(dtype), requires_grad=False
    )
    self.final_linear_video = _lin("final_linear_video")

  @classmethod
  def from_pretrained(
      cls,
      transformer_dir: str,
      *,
      dtype: torch.dtype = torch.bfloat16,
      fp8: bool = False,
      tp_rank: int = 0,
      tp_world: int = 1,
      skip_layers: Sequence[int] = (22,),
  ) -> "MossDiTTorch":
    from safetensors.torch import load_file

    with open(os.path.join(transformer_dir, "config.json")) as fh:
      config = json.load(fh)
    state = {}
    for path in sorted(glob.glob(os.path.join(transformer_dir, "*.safetensors"))):
      state.update(load_file(path, device="cpu"))
    return cls(
        state,
        config,
        dtype=dtype,
        fp8=fp8,
        tp_rank=tp_rank,
        tp_world=tp_world,
        skip_layers=skip_layers,
    )

  def encode_text(
      self,
      context: torch.Tensor,
      rope: torch.Tensor,
      kv_len: torch.Tensor,
      n_img: int,
  ) -> torch.Tensor:
    dtype = self.final_norm_video.dtype
    text_rope = rope[:, n_img:].to(dtype)
    key_mask = torch.arange(context.shape[1], device=context.device)[None, :] < (
        kv_len - n_img
    )[:, None]
    text = self.text_proj(context.to(dtype))
    for blk in self.text_blocks:
      text = blk(text, text_rope, key_mask)
    return text

  def pre_forward(
      self,
      latents: torch.Tensor,
      sinusoid: torch.Tensor,
      text: torch.Tensor,
  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = self.final_norm_video.dtype
    batch, ch, h, w = latents.shape
    n_img = h * w
    time = self.time_embed_0(sinusoid.to(self.time_embed_0.weight_t.dtype))
    time = self.time_embed_2(F.silu(time)).float()
    mod = self.shared_block_modulation(
        time.to(self.shared_block_modulation.weight_t.dtype)
    ).reshape(time.shape[0], 6, -1)
    head = self.video_head_modulation(
        time.to(self.video_head_modulation.weight_t.dtype)
    ).reshape(time.shape[0], 2, -1)
    video = latents.reshape(batch, ch, n_img).transpose(1, 2).to(dtype)
    video = self.video_embedder(video)
    x = torch.cat((video, text), dim=1)
    return x, mod, head

  def post_forward(
      self,
      x: torch.Tensor,
      head: torch.Tensor,
      height: int,
      width: int,
  ) -> torch.Tensor:
    dtype = self.final_norm_video.dtype
    n_img = height * width
    batch = x.shape[0]
    xv = _rms_norm(x[:, :n_img], self.final_norm_video)
    xv = xv * (1.0 + head[:, 1].unsqueeze(1)) + head[:, 0].unsqueeze(1)
    xv = self.final_linear_video(xv.to(dtype))
    return xv.transpose(1, 2).reshape(batch, -1, height, width)

  def forward(
      self,
      latents: torch.Tensor,
      sinusoid: torch.Tensor,
      context: torch.Tensor,
      rope: torch.Tensor,
      kv_len: torch.Tensor,
      skip_flag: torch.Tensor,
      *,
      attn_fn: Optional[Callable] = None,
      all_reduce_fn: Optional[Callable] = None,
      precomputed_text: Optional[torch.Tensor] = None,
  ) -> torch.Tensor:
    _, _, h, w = latents.shape
    n_img = h * w
    dtype = self.final_norm_video.dtype
    rope_d = rope.to(dtype)
    text = (
        precomputed_text
        if precomputed_text is not None
        else self.encode_text(context, rope_d, kv_len, n_img)
    )
    if attn_fn is None:
      def attn_fn(q, k, v, kl):
        mask = torch.arange(k.shape[1], device=k.device)[None, :] < kl[:, None]
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=mask[:, None, None, :],
        ).transpose(1, 2)
    x, mod, head = self.pre_forward(latents, sinusoid, text)
    for layer in self.layers:
      x = layer(
          x, rope_d, mod, kv_len, skip_flag,
          attn_fn=attn_fn, all_reduce_fn=all_reduce_fn,
      )
    return self.post_forward(x, head, h, w)
