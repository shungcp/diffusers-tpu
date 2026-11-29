"""Native 8-rank ``torch_tpu`` backend for OmniVAE T2AV (2D ``cfg x sp`` + ``DT_AOT_PERSIST``).

Runs :class:`diffusers_tpu.models.omnivae.torch_dit.OmniVaeJointTorch` across
8 TPU cores via ``torchrun --nproc_per_node 8`` using a 2D ``(cfg, sp)``
``tpu_dist`` topology:
  - ``2x4`` (``cfg=2, sp=4``) for algebraic 2-slot ``dual`` CFG (exact when
    ``modality_guidance == guidance``) and ``simple`` CFG -> ``B_local = 1``,
    ``m + Lc = 2048`` exact ``8x256`` MXU tile, 1.5x less compute than 3-slot.
  - ``4x2`` (``cfg=4, sp=2``, 4th slot padded) when ``modality_guidance != guidance``.
  - Native XLA-fusable ``torch._scaled_mm`` W8A8 E4M3 FP8 (``--fp8``, zero
    opaque ``jax_op`` barriers) and ``fixed_m`` Pallas SplashAttention
    (``--qk-fp8``) via single-chip ``jax_op``s stored in module globals for
    clean ``DT_AOT_PERSIST`` serialization.
  - 100% on-TPU CFG gather + Euler update (zero per-step D2H/H2D sync).
"""

import argparse
import math
import os
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn


def _setup_env() -> None:
  os.environ.setdefault("TORCH_TPU_TOPOLOGY", "2,2,1,2")
  os.environ.setdefault("DT_SPMD_SAFE", "1")
  os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")
  os.environ.setdefault(
      "LIBTPU_INIT_ARGS",
      "--xla_tpu_dvfs_p_state=7 "
      "--slicebuilder_use_insecure_grpc=true "
      "--xla_tpu_enable_latency_hiding_scheduler=true "
      "--xla_tpu_spmd_rng_bit_generator_unsafe=true "
      "--xla_tpu_enable_dot_strength_reduction=true",
  )


_setup_env()


def _sync() -> None:
  if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
    torch.accelerator.synchronize()
  elif hasattr(torch, "tpu") and hasattr(torch.tpu, "synchronize"):
    torch.tpu.synchronize()


def _init_tpu_dist_2d(cfg_parallel: int = 2) -> dict[str, Any]:
  import torch_tpu  # noqa: F401

  rank = int(os.environ.get("RANK", "0"))
  world = int(os.environ.get("WORLD_SIZE", "1"))
  if world > 1:
    dist.init_process_group(backend="tpu_dist", init_method="env://", rank=rank, world_size=world)

  device = torch.device("tpu", 0) if world > 1 else torch.device("tpu")
  cp = max(1, min(int(cfg_parallel), world))
  assert world % cp == 0, f"cfg_parallel={cp} must divide world={world}"
  sp = world // cp
  cfg_rank = rank // sp
  sp_rank = rank % sp

  my_sp_pg = None
  my_sp_name = ""
  my_cfg_pg = None
  my_cfg_name = ""
  if world > 1:
    if sp > 1:
      for cr in range(cp):
        members = [cr * sp + sr for sr in range(sp)]
        pg = dist.new_group(members, backend="tpu_dist")
        if cr == cfg_rank:
          my_sp_pg = pg
          my_sp_name = pg.group_name
    if cp > 1:
      for sr in range(sp):
        members = [cr * sp + sr for cr in range(cp)]
        pg = dist.new_group(members, backend="tpu_dist")
        if sr == sp_rank:
          my_cfg_pg = pg
          my_cfg_name = pg.group_name

  return {
      "rank": rank,
      "world": world,
      "device": device,
      "cp": cp,
      "sp": sp,
      "cfg_rank": cfg_rank,
      "sp_rank": sp_rank,
      "sp_pg": my_sp_pg,
      "sp_group_name": my_sp_name,
      "cfg_pg": my_cfg_pg,
      "cfg_group_name": my_cfg_name,
  }


# ---------------------------------------------------------------------------
# Module-global Pallas Splash jax_ops (never stored on nn.Module instances!)
# ---------------------------------------------------------------------------

_SPLASH_OPS: dict[tuple, Any] = {}
_ACTIVE_REFINER_OP = None
_ACTIVE_VIDEO_OP = None
_ACTIVE_FIXED_M = True
_ACTIVE_SP_SIZE = 1
_ACTIVE_SP_GROUP = ""
_ACTIVE_CFG_SIZE = 1
_ACTIVE_CFG_GROUP = ""


def _register_splash_op(
    tag: str,
    sq_pad: int,
    sk_pad: int,
    head_dim: int,
    *,
    use_fixed_m: bool,
    qk_fp8: bool,
    masked: bool,
    block_q: int = 0,
    block_kv: int = 0,
):
  key = (tag, sq_pad, sk_pad, head_dim, use_fixed_m, qk_fp8, masked, block_q, block_kv)
  if key in _SPLASH_OPS:
    return _SPLASH_OPS[key]

  import jax
  import torch_tpu  # noqa: F401
  from diffusers_tpu.kernels import block_sizes, splash

  if block_q > 0 and block_kv > 0:
    bq = min(block_q, sq_pad)
    bkv = min(block_kv, sk_pad)
    blocks = {"block_q": bq, "block_kv": bkv, "block_kv_compute": bkv}
  else:
    mode = "residual_fixed_m" if use_fixed_m else "residual"
    blocks = block_sizes.resolve_block_sizes(sq_pad, sk_pad, head_dim, {}, mode, block_sizes.V7_SPEC)
    bq, bkv = blocks["block_q"], blocks["block_kv"]

  fm_tag = "fm1" if use_fixed_m else "fm0"
  fp_tag = "qk8" if qk_fp8 else "bf16"
  name = f"pallas::omnivae_{tag}_{fm_tag}_{fp_tag}_q{sq_pad}_k{sk_pad}_bq{bq}_bkv{bkv}"

  if masked:
    def fn_kv(q: jax.Array, k: jax.Array, v: jax.Array, kv_len: jax.Array) -> jax.Array:
      return splash.attention(
          q, k, v, scale=None, use_fixed_m=use_fixed_m, qk_fp8=qk_fp8,
          kv_len=kv_len[0], **blocks,
      )
    op = torch.tpu.pallas.jax_op(name + "_kv", fn_kv)

    @op.register_fake
    def _fake_kv(q, k, v, kv_len):
      del k, v, kv_len
      return torch.empty_like(q, memory_format=torch.contiguous_format)
  else:
    def fn_dense(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
      return splash.attention(
          q, k, v, scale=None, use_fixed_m=use_fixed_m, qk_fp8=qk_fp8, **blocks,
      )
    op = torch.tpu.pallas.jax_op(name, fn_dense)

    @op.register_fake
    def _fake_dense(q, k, v):
      del k, v
      return torch.empty_like(q, memory_format=torch.contiguous_format)

  _SPLASH_OPS[key] = op
  return op


def _all_gather_sp(x: torch.Tensor) -> torch.Tensor:
  if _ACTIVE_SP_SIZE <= 1:
    return x
  b = x.shape[0]
  gathered = torch.ops._c10d_functional.all_gather_into_tensor(
      x.contiguous(), _ACTIVE_SP_SIZE, _ACTIVE_SP_GROUP
  )
  gathered = torch.ops._c10d_functional.wait_tensor(gathered)
  if b == 1:
    return gathered.reshape(1, _ACTIVE_SP_SIZE * x.shape[1], *x.shape[2:])
  return (
      gathered.reshape(_ACTIVE_SP_SIZE, b, x.shape[1], *x.shape[2:])
      .transpose(0, 1)
      .reshape(b, _ACTIVE_SP_SIZE * x.shape[1], *x.shape[2:])
  )


def _v2a_attn_sp(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  scale = 1.0 / math.sqrt(q.shape[-1])
  qt = q.transpose(1, 2)  # [B, H, Sq, D]
  kt = k.transpose(1, 2)  # [B, H, m, D]
  vt = v.transpose(1, 2)  # [B, H, m, D]
  s = torch.matmul(qt.float(), kt.float().transpose(-1, -2)) * scale
  if _ACTIVE_SP_SIZE <= 1:
    p = torch.softmax(s, dim=-1).to(v.dtype)
    return torch.matmul(p.float(), vt.float()).to(v.dtype).transpose(1, 2)
  m_loc = s.amax(dim=-1, keepdim=True).contiguous()
  m_all = torch.ops._c10d_functional.wait_tensor(
      torch.ops._c10d_functional.all_reduce(m_loc, "max", _ACTIVE_SP_GROUP)
  )
  e = torch.exp(s - m_all)
  l_loc = e.sum(dim=-1, keepdim=True).contiguous()
  l_all = torch.ops._c10d_functional.wait_tensor(
      torch.ops._c10d_functional.all_reduce(l_loc, "sum", _ACTIVE_SP_GROUP)
  )
  o_loc = torch.matmul(e.to(v.dtype).float(), vt.float()).contiguous()
  o_all = torch.ops._c10d_functional.wait_tensor(
      torch.ops._c10d_functional.all_reduce(o_loc, "sum", _ACTIVE_SP_GROUP)
  )
  return (o_all / l_all).to(v.dtype).transpose(1, 2)


def _video_splash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_len: Optional[torch.Tensor],
    q_mask: Optional[torch.Tensor],
) -> torch.Tensor:
  b, sq, h, d = q.shape
  sk = k.shape[1]
  pq, pk = (-sq) % 128, (-sk) % 128
  q = q.transpose(1, 2)  # [B, H, Sq, D]
  k = k.transpose(1, 2)
  v = v.transpose(1, 2)

  if q_mask is not None:
    q = torch.where(q_mask[:, None, :, None], q, torch.zeros((), dtype=q.dtype, device=q.device))
  if pq:
    q = torch.nn.functional.pad(q, (0, 0, 0, pq))

  masked = (kv_len is not None) or (pk > 0)
  if kv_len is None:
    n = torch.full((b,), sk, dtype=torch.int32, device=q.device)
    keep_k = None
  else:
    n = kv_len.to(torch.int32)
    keep_k = torch.arange(sk, device=q.device).unsqueeze(0) < n.unsqueeze(1)
    z = torch.zeros((), dtype=k.dtype, device=k.device)
    k = torch.where(keep_k[:, None, :, None], k, z)
    v = torch.where(keep_k[:, None, :, None], v, z)

  if _ACTIVE_FIXED_M:
    if keep_k is None:
      k = k - k.float().mean(dim=-2, keepdim=True).to(k.dtype)
    else:
      denom = n.float().clamp(min=1.0)[:, None, None, None]
      mean_k = (k.float().sum(dim=-2, keepdim=True) / denom).to(k.dtype)
      k = torch.where(keep_k[:, None, :, None], k - mean_k, torch.zeros((), dtype=k.dtype, device=k.device))

  if pk:
    k = torch.nn.functional.pad(k, (0, 0, 0, pk))
    v = torch.nn.functional.pad(v, (0, 0, 0, pk))

  q = q.contiguous()
  k = k.contiguous()
  v = v.contiguous()

  if not masked:
    out = _ACTIVE_REFINER_OP(q, k, v)
  elif b == 1:
    out = _ACTIVE_VIDEO_OP(q, k, v, n.reshape(1).contiguous())
  else:
    outs = [
        _ACTIVE_VIDEO_OP(q[i:i + 1].contiguous(), k[i:i + 1].contiguous(), v[i:i + 1].contiguous(), n[i:i + 1].contiguous())
        for i in range(b)
    ]
    out = torch.cat(outs, dim=0)
  return out[:, :, :sq].transpose(1, 2)


# ---------------------------------------------------------------------------
# AOT-compilable wrappers (100% picklable for DT_AOT_PERSIST)
# ---------------------------------------------------------------------------


class _PreRunner(nn.Module):
  def __init__(self, model, nv: int, m: int, sp_rank: int, b_loc: int) -> None:
    super().__init__()
    self.model = model
    self.nv = int(nv)
    self.m = int(m)
    self.s0 = int(sp_rank * m)
    self.s1 = int((sp_rank + 1) * m)
    self.b_loc = int(b_loc)

  def forward(self, lat_v, lat_a, t, cap, cap_mask, vxcos, vxsin, vccos, vcsin, axcos, axsin, accos, acsin):
    from diffusers_tpu.models.omnivae.torch_dit import OmniVaeHooks
    hooks = OmniVaeHooks(
        all_gather_sp=_all_gather_sp if _ACTIVE_SP_SIZE > 1 else None,
        video_attn=_video_splash_attn,
        v2a_attn=_v2a_attn_sp,
        sp_size=_ACTIVE_SP_SIZE,
    )
    vx_full = lat_v.to(torch.bfloat16).permute(0, 2, 3, 4, 1).reshape(1, self.nv, 48)
    vx_local = vx_full[:, self.s0:self.s1].expand(self.b_loc, -1, -1)
    ax_local = lat_a.to(torch.bfloat16).transpose(1, 2).expand(self.b_loc, -1, -1)
    return self.model.pre_forward(
        vx_local, ax_local, t, cap, cap_mask,
        vxcos, vxsin, vccos, vcsin, axcos, axsin, accos, acsin,
        hooks=hooks, half=True,
    )


class _LayerGroupRunner(nn.Module):
  """Runs ``g`` consecutive ``JointLayerTorch`` modules inside one AOT graph."""

  def __init__(self, layers: nn.ModuleList, m: int, na: int, has_gate: bool) -> None:
    super().__init__()
    self.layers = layers
    self.m = int(m)
    self.na = int(na)
    self.has_gate = bool(has_gate)

  def forward(self, vu, au, vt, at, vcos, vsin, acos, asin, amask, v_kv_len, v_q_mask,
              b_vcos, b_vsin, b_acos, b_asin, gate):
    from diffusers_tpu.models.omnivae.torch_dit import OmniVaeHooks
    hooks = OmniVaeHooks(
        all_gather_sp=_all_gather_sp if _ACTIVE_SP_SIZE > 1 else None,
        video_attn=_video_splash_attn,
        v2a_attn=_v2a_attn_sp,
        sp_size=_ACTIVE_SP_SIZE,
    )
    g = gate if self.has_gate else None
    for layer in self.layers:
      vu, au = layer(
          vu, au, vt, at, vcos, vsin, acos, asin, amask,
          v_kv_len, v_q_mask, b_vcos, b_vsin, b_acos, b_asin,
          g, self.m, self.na, hooks=hooks, half=True,
      )
    return vu, au


class _PostCfgEulerRunner(nn.Module):
  def __init__(
      self,
      model,
      f: int,
      h: int,
      w: int,
      m: int,
      na: int,
      cfg_mode: str,
      dual_3slot: bool,
      guidance: float,
      modality_guidance: float,
  ) -> None:
    super().__init__()
    self.model = model
    self.f, self.h, self.w, self.m, self.na = int(f), int(h), int(w), int(m), int(na)
    self.cfg_mode = str(cfg_mode)
    self.dual_3slot = bool(dual_3slot)
    self.guidance = float(guidance)
    self.modality_guidance = float(modality_guidance)

  def forward(self, vu, au, vt, at, lat_v, lat_a, dt):
    from diffusers_tpu.models.omnivae.torch_dit import OmniVaeHooks
    hooks = OmniVaeHooks(
        all_gather_sp=_all_gather_sp if _ACTIVE_SP_SIZE > 1 else None,
        video_attn=_video_splash_attn,
        v2a_attn=_v2a_attn_sp,
        sp_size=_ACTIVE_SP_SIZE,
    )
    pv, pa = self.model.post_forward(vu, au, vt, at, self.f, self.h, self.w, self.m, self.na, hooks=hooks)
    if _ACTIVE_CFG_SIZE > 1:
      pv = torch.ops._c10d_functional.wait_tensor(
          torch.ops._c10d_functional.all_gather_into_tensor(pv.contiguous(), _ACTIVE_CFG_SIZE, _ACTIVE_CFG_GROUP)
      )
      pa = torch.ops._c10d_functional.wait_tensor(
          torch.ops._c10d_functional.all_gather_into_tensor(pa.contiguous(), _ACTIVE_CFG_SIZE, _ACTIVE_CFG_GROUP)
      )
    g = self.guidance
    if self.dual_3slot:
      gm = self.modality_guidance
      vel_v = pv[0:1] + gm * (pv[1:2] - pv[0:1]) + g * (pv[2:3] - pv[1:2])
      vel_a = pa[0:1] + gm * (pa[1:2] - pa[0:1]) + g * (pa[2:3] - pa[1:2])
    elif self.cfg_mode == "dual":
      vel_v = pv[0:1] + g * (pv[1:2] - pv[0:1])
      vel_a = pa[0:1] + g * (pa[1:2] - pa[0:1])
    else:
      vel_v = pv[0:1] + g * (pv[0:1] - pv[1:2])
      vel_a = pa[0:1] + g * (pa[0:1] - pa[1:2])
    return lat_v - dt * vel_v, lat_a - dt * vel_a


def parse_args():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--stage0", required=True, help="Stage 0 .npz from omnivae.pipeline --encode-only")
  p.add_argument("--out-latents", required=True, help="Output .npz path for Stage 3 --decode-latents")
  p.add_argument("--fp8", action="store_true", help="Quantize DiT linears to E4M3 W8A8 (native torch._scaled_mm)")
  p.add_argument("--qk-fp8", action="store_true", help="Quantize Q/K to E4M3 inside Pallas SplashAttention")
  p.add_argument("--fixed-m", action=argparse.BooleanOptionalAction, default=True)
  p.add_argument("--block-q", type=int, default=0)
  p.add_argument("--block-kv", type=int, default=0)
  p.add_argument("--aot-group", type=int, default=6, help="Joint layers per AOT program (divides 18; default 6)")
  p.add_argument("--runs", type=int, default=2, help="Number of full denoise runs (run 0 includes compile/AOT load)")
  return p.parse_args()


def main():
  args = parse_args()
  os.environ["DT_OMNIVAE_FP8"] = "1" if args.fp8 else "0"
  os.environ["DT_OMNIVAE_QK_FP8"] = "1" if args.qk_fp8 else "0"
  os.environ["DT_OMNIVAE_FIXED_M"] = "1" if args.fixed_m else "0"
  os.environ["DT_OMNIVAE_AOT_GROUP"] = str(args.aot_group)

  data = np.load(args.stage0)
  cap_all = data["cap"]
  mask_all = data["mask"]
  lens_all = data["lens"].tolist()
  lat_v_init = data["lat_v"]
  lat_a_init = data["lat_a"]
  sigmas_np = data["sigmas"]
  f, h, w = [int(x) for x in data["grid"]]
  ta = int(data["ta"][0])
  cfg_mode = str(data["cfg_mode"][0])
  guidance = float(data["guidance"][0])
  modality_guidance = float(data["modality_guidance"][0])
  dit_dir = str(data["dit_dir"][0])
  dual_3slot = (cfg_mode == "dual" and abs(modality_guidance - guidance) > 1e-6)
  cp_want = 4 if dual_3slot else 2

  topo = _init_tpu_dist_2d(cfg_parallel=cp_want)
  rank, world, device = topo["rank"], topo["world"], topo["device"]
  cp, sp = topo["cp"], topo["sp"]
  cfg_rank, sp_rank = topo["cfg_rank"], topo["sp_rank"]
  say = (lambda *a, **k: print(*a, **k)) if rank == 0 else (lambda *a, **k: None)

  global _ACTIVE_REFINER_OP, _ACTIVE_VIDEO_OP, _ACTIVE_FIXED_M
  global _ACTIVE_SP_SIZE, _ACTIVE_SP_GROUP, _ACTIVE_CFG_SIZE, _ACTIVE_CFG_GROUP
  _ACTIVE_FIXED_M = bool(args.fixed_m)
  _ACTIVE_SP_SIZE = sp
  _ACTIVE_SP_GROUP = topo["sp_group_name"]
  _ACTIVE_CFG_SIZE = cp
  _ACTIVE_CFG_GROUP = topo["cfg_group_name"]

  nv = f * h * w
  assert nv % sp == 0, f"Nv={nv} must divide sp={sp}"
  m = nv // sp
  lc = cap_all.shape[1]
  n_steps = len(sigmas_np) - 1
  say(f"[torchtpu_omnivae] world={world} mesh=({cp}x{sp}) cfg_mode={cfg_mode} "
      f"fp8={args.fp8} qk_fp8={args.qk_fp8} fixed_m={args.fixed_m} "
      f"aot_group={args.aot_group} Nv={nv} m={m} Lc={lc} steps={n_steps}", flush=True)

  # Pad 3-slot dual CFG to 4 if cp == 4
  if cp > cap_all.shape[0]:
    pad_n = cp - cap_all.shape[0]
    cap_all = np.concatenate([cap_all, np.repeat(cap_all[-1:], pad_n, axis=0)], axis=0)
    mask_all = np.concatenate([mask_all, np.repeat(mask_all[-1:], pad_n, axis=0)], axis=0)
    lens_all = lens_all + [lens_all[-1]] * pad_n

  # Load DiT on CPU (pre-transposed + rotate-half RoPE) -> move to TPU -> optional on-TPU FP8.
  t_load = time.perf_counter()
  from diffusers_tpu.backends import aot_dit
  from diffusers_tpu.models.omnivae import jax_dit as jd
  from diffusers_tpu.models.omnivae.torch_dit import load_torch_dit

  model = load_torch_dit(dit_dir, dtype=torch.bfloat16, permute_rope=True)
  model.to(device)
  if args.fp8:
    n_q = model.quantize_fp8_(min_dim=512)
    say(f"  [fp8] quantized {n_q} linears on TPU (native torch._scaled_mm)", flush=True)
  _sync()
  say(f"  [load] DiT ready on TPU in {time.perf_counter() - t_load:.2f}s", flush=True)

  # Pre-register single-chip Pallas Splash jax_ops BEFORE Dynamo tracing.
  sq_ref_pad = m + ((-m) % 128)
  sk_ref_pad = nv + ((-nv) % 128)
  sq_vid_pad = (m + lc) + ((-(m + lc)) % 128)
  sk_vid_pad = (nv + lc) + ((-(nv + lc)) % 128)
  _ACTIVE_REFINER_OP = _register_splash_op(
      "refiner", sq_ref_pad, sk_ref_pad, 128,
      use_fixed_m=args.fixed_m, qk_fp8=args.qk_fp8, masked=False,
      block_q=args.block_q, block_kv=args.block_kv,
  )
  _ACTIVE_VIDEO_OP = _register_splash_op(
      "video", sq_vid_pad, sk_vid_pad, 128,
      use_fixed_m=args.fixed_m, qk_fp8=args.qk_fp8, masked=True,
      block_q=args.block_q, block_kv=args.block_kv,
  )

  # Slice this rank's CFG slot(s) and SP video slice.
  b_loc = cap_all.shape[0] // cp
  c0, c1 = cfg_rank * b_loc, (cfg_rank + 1) * b_loc
  cap_loc = cap_all[c0:c1]
  mask_loc = mask_all[c0:c1]
  lens_loc = lens_all[c0:c1]

  v_pos_all, v_cap_pos = jd.positions(lens_loc, lc, (f, h, w))
  a_pos, a_cap_pos = jd.positions(lens_loc, lc, (ta, 1, 1))
  v_pos_loc = v_pos_all[:, sp_rank * m:(sp_rank + 1) * m]

  vtables = jd.rope_tables(model.vconf["axes_dims"], model.vconf["axes_lens"], model.vconf["rope_theta"])
  atables = jd.rope_tables(model.aconf["axes_dims"], model.aconf["axes_lens"], model.aconf["rope_theta"])

  def _np_lookup(tables, pos):
    cs = [c[pos[..., i]] for i, (c, _) in enumerate(tables)]
    ss = [s[pos[..., i]] for i, (_, s) in enumerate(tables)]
    return np.concatenate(cs, -1).astype(np.float32), np.concatenate(ss, -1).astype(np.float32)

  vxcos_np, vxsin_np = _np_lookup(vtables, v_pos_loc)
  vccos_np, vcsin_np = _np_lookup(vtables, v_cap_pos)
  axcos_np, axsin_np = _np_lookup(atables, a_pos)
  accos_np, acsin_np = _np_lookup(atables, a_cap_pos)

  vrope_c, vrope_s = jd.bridge_rope(model.aconf, jd.video_time_indices(f, h, w, ta), 128)
  arope_c, arope_s = jd.bridge_rope(model.aconf, np.arange(ta), 128)
  b_vcos = torch.from_numpy(vrope_c[sp_rank * m:(sp_rank + 1) * m].copy()).to(device)
  b_vsin = torch.from_numpy(vrope_s[sp_rank * m:(sp_rank + 1) * m].copy()).to(device)
  b_acos = torch.from_numpy(arope_c.copy()).to(device)
  b_asin = torch.from_numpy(arope_s.copy()).to(device)

  cap_t = torch.from_numpy(cap_loc.copy()).to(device=device, dtype=torch.bfloat16)
  mask_t = torch.from_numpy(mask_loc.copy()).to(device=device)
  vxcos_t = torch.from_numpy(vxcos_np).to(device)
  vxsin_t = torch.from_numpy(vxsin_np).to(device)
  vccos_t = torch.from_numpy(vccos_np).to(device)
  vcsin_t = torch.from_numpy(vcsin_np).to(device)
  axcos_t = torch.from_numpy(axcos_np).to(device)
  axsin_t = torch.from_numpy(axsin_np).to(device)
  accos_t = torch.from_numpy(accos_np).to(device)
  acsin_t = torch.from_numpy(acsin_np).to(device)

  v_kv_len_t = torch.tensor([nv + l for l in lens_loc], dtype=torch.int32, device=device)
  v_q_mask_t = torch.cat([torch.ones((b_loc, m), dtype=torch.bool, device=device), mask_t], dim=1)

  has_gate = (cfg_mode == "dual")
  if dual_3slot:
    gate_full = [0.0, 1.0, 1.0] + [1.0] * max(0, cp - 3)
  elif has_gate:
    gate_full = [0.0, 1.0]
  else:
    gate_full = [1.0] * cp
  gate_t = torch.tensor(gate_full[c0:c1], dtype=torch.float32, device=device)

  # Build AOT-compiled programs: pre, layer groups (reusing 1 program across groups!), post.
  pre_runner = _PreRunner(model, nv, m, sp_rank, b_loc).eval()
  g_sz = max(1, min(int(args.aot_group), model.n_layers))
  assert model.n_layers % g_sz == 0, f"n_layers={model.n_layers} must divide --aot-group={g_sz}"
  group_modules = [
      _LayerGroupRunner(nn.ModuleList(list(model.joint_layers[i:i + g_sz])), m, ta, has_gate).eval()
      for i in range(0, model.n_layers, g_sz)
  ]
  post_runner = _PostCfgEulerRunner(
      model, f, h, w, m, ta, cfg_mode, dual_3slot, guidance, modality_guidance
  ).eval()

  pre_aot = aot_dit.AotBlocks([pre_runner], dynamic=False, group=1, verbose=say).install()
  layers_aot = aot_dit.AotBlocks(group_modules, dynamic=False, group=1, verbose=say).install()
  post_aot = aot_dit.AotBlocks([post_runner], dynamic=False, group=1, verbose=say).install()
  del pre_aot, layers_aot, post_aot

  dt_t = [torch.tensor(float(sigmas_np[i + 1] - sigmas_np[i]), dtype=torch.float32, device=device) for i in range(n_steps)]
  t_vals = [torch.full((b_loc,), float(1.0 - sigmas_np[i]), dtype=torch.float32, device=device) for i in range(n_steps)]

  lat_v_out = lat_a_out = None
  for r in range(args.runs):
    lat_v = torch.from_numpy(lat_v_init.copy()).to(device)
    lat_a = torch.from_numpy(lat_a_init.copy()).to(device)
    _sync()
    if world > 1:
      dist.barrier()
    t0 = time.perf_counter()
    with torch.no_grad():
      for i in range(n_steps):
        vu, au, vt, at, vcos, vsin, acos, asin, amask = pre_runner(
            lat_v, lat_a, t_vals[i], cap_t, mask_t,
            vxcos_t, vxsin_t, vccos_t, vcsin_t, axcos_t, axsin_t, accos_t, acsin_t,
        )
        for gm in group_modules:
          vu, au = gm(
              vu, au, vt, at, vcos, vsin, acos, asin, amask,
              v_kv_len_t, v_q_mask_t, b_vcos, b_vsin, b_acos, b_asin, gate_t,
          )
        lat_v, lat_a = post_runner(vu, au, vt, at, lat_v, lat_a, dt_t[i])
    _sync()
    dt_run = time.perf_counter() - t0
    say(f"run {r}: denoise {dt_run:.3f}s ({dt_run / n_steps * 1000:.2f} ms/step)"
        + (" (includes compile/AOT load)" if r == 0 else " (steady)"), flush=True)
    lat_v_out, lat_a_out = lat_v, lat_a

  if rank == 0:
    os.makedirs(os.path.dirname(os.path.abspath(args.out_latents)), exist_ok=True)
    np.savez(
        args.out_latents,
        lat_v=lat_v_out.float().cpu().numpy(),
        lat_a=lat_a_out.float().cpu().numpy(),
    )
    say(f"[stage1] wrote {args.out_latents}", flush=True)
  if world > 1:
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
  main()
