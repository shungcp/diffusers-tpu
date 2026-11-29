"""Native 8-rank ``2x4`` (cfg=2 x tp=4) ``torch_tpu`` backend for MOSS-Image 5B.

Runs the 50-step denoising loop 100% on TPU with zero per-step D2H/H2D:
  * 2D ``tpu_dist`` process groups: ``tp_group`` (4 ranks per CFG branch) and
    ``cfg_group`` (4 pos/neg pairs ``[0,4], [1,5], [2,6], [3,7]``)
  * Pre-computed text refinement (runs ONCE before the 50-step loop)
  * Pre-transposed BF16 ``(in, out)`` and native ``torch._scaled_mm`` E4M3 W8A8
    ``--fp8`` with shared per-token activation quantization
  * Pallas SplashAttention ``jax_op`` (``--fixed-m``, ``--qk-fp8``) kept strictly
    in module globals so ``DT_AOT_PERSIST`` serializes cleanly across all 8 ranks
  * Rank-agnostic compiled ``_PreRunner``, ``_LayerGroupRunner(aot_group=6)``,
    and ``_PostCfgEulerRunner`` (all 8 ranks share the exact same `.bin` files)
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from diffusers_tpu.backends.aot_dit import AotBlocks
from diffusers_tpu.models.moss_image.torch_dit import MossDiTTorch


# Module-level state for AOT-picklable collectives and Pallas Splash jax_op.
# NEVER store jax_op or ProcessGroup on nn.Module attributes (breaks pickle!).
_TP_GROUP_NAME = None
_CFG_GROUP_NAME = None
_ACTIVE_SPLASH_OP = None
_USE_FIXED_M = False
_QK_FP8 = False


def _tp_all_reduce(x):
  out = torch.ops._c10d_functional.all_reduce(x, "sum", _TP_GROUP_NAME)
  return torch.ops._c10d_functional.wait_tensor(out)


def _cfg_all_gather(x):
  # x: [1, C, H, W] -> [2, C, H, W] across the 2-rank cfg pair (pos=slot 0, neg=slot 1)
  out = torch.ops._c10d_functional.all_gather_into_tensor(x.contiguous(), 2, _CFG_GROUP_NAME)
  return torch.ops._c10d_functional.wait_tensor(out)


def _register_splash_op(seq, head_dim):
  """Pre-register single-chip Pallas Splash jax_op BEFORE Dynamo tracing."""
  global _ACTIVE_SPLASH_OP
  import jax
  from diffusers_tpu.kernels import block_sizes, splash

  mode = "residual-fixedm" if _USE_FIXED_M else "residual"
  blocks = block_sizes.resolve_block_sizes(
      int(seq), int(seq), int(head_dim), {}, mode, block_sizes.detect_spec()
  )
  mask_all = int(seq) > 8192
  use_fm = bool(_USE_FIXED_M)
  qk_fp8 = bool(_QK_FP8)
  bq, bkv = blocks["block_q"], blocks["block_kv"]
  op_name = (
      f"pallas::moss_splash_s{seq}_q{bq}_kv{bkv}"
      + ("_fm" if use_fm else "")
      + ("_fp8" if qk_fp8 else "")
  )

  def _moss_splash(q: jax.Array, k: jax.Array, v: jax.Array, kv_len: jax.Array) -> jax.Array:
    return splash.attention(
        q, k, v,
        scale=None,
        use_fixed_m=use_fm,
        qk_fp8=qk_fp8,
        kv_len=kv_len[0],
        kv_mask_all=mask_all,
        **blocks,
    )

  _ACTIVE_SPLASH_OP = torch.tpu.pallas.jax_op(op_name, _moss_splash)
  return _ACTIVE_SPLASH_OP, blocks


def _splash_attn_local(q, k, v, kv_len):
  """q, k, v: [1, S, H_local, D]; kv_len: [1] float32 -> [1, S, H_local, D]."""
  seq = q.shape[1]
  qh = q.permute(0, 2, 1, 3).contiguous()
  kh = k.permute(0, 2, 1, 3).contiguous()
  vh = v.permute(0, 2, 1, 3).contiguous()
  # Match jax_dit.make_attend: zero padded keys and center valid keys in float32
  # (BF16 sum over 16,448 coherent late-step keys overflows/drifts and breaks fixed-m).
  pos = torch.arange(seq, device=kh.device, dtype=torch.float32)[None, None, :, None]
  valid = pos < kv_len[:, None, None, None]
  kh_f = torch.where(valid, kh.float(), torch.zeros(1, device=kh.device, dtype=torch.float32))
  k_mean = kh_f.sum(dim=2, keepdim=True) / kv_len[:, None, None, None]
  kh = torch.where(valid, kh_f - k_mean, torch.zeros(1, device=kh.device, dtype=torch.float32)).to(qh.dtype)
  out = _ACTIVE_SPLASH_OP(qh, kh, vh, kv_len)
  return out.permute(0, 2, 1, 3).contiguous()


class _PreRunner(nn.Module):
  def __init__(self, dit: MossDiTTorch):
    super().__init__()
    self.time_embed_0 = dit.time_embed_0
    self.time_embed_2 = dit.time_embed_2
    self.shared_block_modulation = dit.shared_block_modulation
    self.video_head_modulation = dit.video_head_modulation
    self.video_embedder = dit.video_embedder
    self.dtype = dit.final_norm_video.dtype

  def forward(self, latents, sinusoid, text):
    import torch.nn.functional as F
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
    video = latents.reshape(batch, ch, n_img).transpose(1, 2).to(self.dtype)
    video = self.video_embedder(video)
    return torch.cat((video, text), dim=1), mod, head


class _LayerGroupRunner(nn.Module):
  def __init__(self, layers, use_tp_ar: bool):
    super().__init__()
    self.layers = nn.ModuleList(layers)
    self.use_tp_ar = bool(use_tp_ar)

  def forward(self, x, rope, mod, kv_len):
    ar = _tp_all_reduce if self.use_tp_ar else None
    for layer in self.layers:
      x = layer(
          x, rope, mod, kv_len, None,
          attn_fn=_splash_attn_local,
          all_reduce_fn=ar,
      )
    return x


class _SkipLayerGroupRunner(nn.Module):
  def __init__(self, layers, use_tp_ar: bool):
    super().__init__()
    self.layers = nn.ModuleList(layers)
    self.use_tp_ar = bool(use_tp_ar)

  def forward(self, x, rope, mod, kv_len, skip_flag):
    ar = _tp_all_reduce if self.use_tp_ar else None
    for layer in self.layers:
      x = layer(
          x, rope, mod, kv_len, skip_flag,
          attn_fn=_splash_attn_local,
          all_reduce_fn=ar,
      )
    return x


class _PostCfgEulerRunner(nn.Module):
  def __init__(self, dit: MossDiTTorch, height: int, width: int, has_cfg: bool):
    super().__init__()
    self.final_norm_video = dit.final_norm_video
    self.final_linear_video = dit.final_linear_video
    self.height = int(height)
    self.width = int(width)
    self.has_cfg = bool(has_cfg)

  def forward(self, x, head, latents, dt, guidance):
    from diffusers_tpu.models.moss_image.torch_dit import _rms_norm
    dtype = self.final_norm_video.dtype
    n_img = self.height * self.width
    batch = x.shape[0]
    xv = _rms_norm(x[:, :n_img], self.final_norm_video)
    xv = xv * (1.0 + head[:, 1].unsqueeze(1)) + head[:, 0].unsqueeze(1)
    xv = self.final_linear_video(xv.to(dtype))
    pred = xv.transpose(1, 2).reshape(batch, -1, self.height, self.width).float()
    if self.has_cfg:
      both = _cfg_all_gather(pred)  # [2, C, H, W]: slot 0 = pos, slot 1 = neg
      pred = both[1:2] + guidance * (both[0:1] - both[1:2])
    return latents + dt * pred


def _init_2d_groups(cfg_size: int, tp_size: int):
  global _TP_GROUP_NAME, _CFG_GROUP_NAME

  rank = int(os.environ.get("RANK", 0))
  world = int(os.environ.get("WORLD_SIZE", 1))
  assert world == cfg_size * tp_size, f"WORLD_SIZE={world} != {cfg_size}x{tp_size}"
  if not dist.is_initialized():
    dist.init_process_group(
        backend="tpu_dist", init_method="env://", rank=rank, world_size=world
    )

  cfg_rank = rank // tp_size
  tp_rank = rank % tp_size

  my_tp_pg = None
  for c in range(cfg_size):
    ranks = [c * tp_size + t for t in range(tp_size)]
    pg = dist.new_group(ranks, backend="tpu_dist")
    if c == cfg_rank:
      my_tp_pg = pg

  my_cfg_pg = None
  if cfg_size > 1:
    for t in range(tp_size):
      ranks = [c * tp_size + t for c in range(cfg_size)]
      pg = dist.new_group(ranks, backend="tpu_dist")
      if t == tp_rank:
        my_cfg_pg = pg

  _TP_GROUP_NAME = my_tp_pg.group_name
  _CFG_GROUP_NAME = my_cfg_pg.group_name if my_cfg_pg is not None else None
  return rank, world, cfg_rank, tp_rank


def parse_args():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--repo", default="OpenMOSS-Team/MOSS-Image-Base")
  p.add_argument("--inputs", required=True, help="Stage 0 .npz from torchax_pipeline --encode-only")
  p.add_argument("--save-latents", required=True, help="Output .npy path for final latents [1,128,H/16,W/16]")
  p.add_argument("--fp8", action="store_true", help="E4M3 W8A8 DiT linears via native torch._scaled_mm")
  p.add_argument("--qk-fp8", action="store_true", help="E4M3 Q/K inside Pallas SplashAttention")
  p.add_argument("--fixed-m", action="store_true", help="fixed-m single-pass softmax in SplashAttention")
  p.add_argument("--aot-group", type=int, default=6, help="Layers per compiled chunk (42 divisible by 6 or 7)")
  p.add_argument("--runs", type=int, default=2, help="Number of full denoise runs (run 0 compiles/loads AOT)")
  p.add_argument("--no-auto-env", action="store_true")
  return p.parse_args()


def main():
  global _USE_FIXED_M, _QK_FP8
  args = parse_args()
  if not args.no_auto_env:
    from diffusers_tpu.backends.torchtpu_h3 import _auto_env
    _auto_env()

  _USE_FIXED_M = bool(args.fixed_m)
  _QK_FP8 = bool(args.qk_fp8)
  os.environ["DT_MOSS_FP8"] = "1" if args.fp8 else "0"
  os.environ["DT_MOSS_QK_FP8"] = "1" if args.qk_fp8 else "0"
  os.environ["DT_MOSS_FIXED_M"] = "1" if args.fixed_m else "0"
  os.environ["DT_MOSS_AOT_GROUP"] = str(args.aot_group)

  import torch_tpu  # noqa: F401
  from diffusers_tpu.models.moss_image import remote

  data = np.load(args.inputs)
  context_all = data["context"]        # [B, L, 4096]
  rope_all = data["rope"]              # [B, S, 128]
  kv_len_all = data["kv_len"]          # [B] int32
  sinusoids_all = data["sinusoids"]    # [N, 1, freq_dim] float32
  dts_all = data["dts"]                # [N] float32
  init_latents_np = data["latents"]    # [1, 128, h, w] float32
  guidance_val = float(data["guidance"])
  skip_layers = tuple(int(x) for x in data["skip_layers"].tolist())

  has_cfg = context_all.shape[0] == 2
  world_env = int(os.environ.get("WORLD_SIZE", 1))
  cfg_size = 2 if (has_cfg and world_env >= 2 and world_env % 2 == 0) else 1
  tp_size = world_env // cfg_size
  rank, world, cfg_rank, tp_rank = _init_2d_groups(cfg_size, tp_size)
  dev = torch.device("tpu")

  t_load = time.perf_counter()
  transformer_dir = remote.component(args.repo, "transformer")
  dit = MossDiTTorch.from_pretrained(
      transformer_dir,
      dtype=torch.bfloat16,
      fp8=args.fp8,
      tp_rank=tp_rank,
      tp_world=tp_size,
      skip_layers=skip_layers,
  ).to(dev)
  torch.accelerator.synchronize()
  dist.barrier()
  if rank == 0:
    print(
        f"[torchtpu_moss] mesh {cfg_size}x{tp_size}, fp8={args.fp8}, qk_fp8={args.qk_fp8}, "
        f"fixed_m={args.fixed_m}, aot_group={args.aot_group}, load={time.perf_counter() - t_load:.2f}s",
        flush=True,
    )

  _, _, h_lat, w_lat = init_latents_np.shape
  n_img = h_lat * w_lat
  branch_idx = cfg_rank if has_cfg else 0

  context_t = torch.from_numpy(context_all[branch_idx : branch_idx + 1]).to(dev, dtype=torch.bfloat16)
  rope_t = torch.from_numpy(rope_all[branch_idx : branch_idx + 1]).to(dev, dtype=torch.bfloat16)
  kv_len_i32 = torch.from_numpy(kv_len_all[branch_idx : branch_idx + 1]).to(dev, dtype=torch.int32)
  kv_len_f32 = kv_len_i32.float().contiguous()
  skip_flag_t = torch.tensor([bool(has_cfg and cfg_rank == 1)], dtype=torch.bool, device=dev)
  sinusoids_t = [torch.from_numpy(sinusoids_all[i]).to(dev, dtype=torch.float32) for i in range(len(dts_all))]
  dts_t = [torch.tensor(float(dts_all[i]), dtype=torch.float32, device=dev) for i in range(len(dts_all))]
  guidance_t = torch.tensor(guidance_val, dtype=torch.float32, device=dev)

  # Pre-compute text refinement ONCE before the 50-step loop!
  with torch.no_grad():
    precomputed_text = dit.encode_text(context_t, rope_t, kv_len_i32, n_img).contiguous()
  torch.accelerator.synchronize()

  # Pre-register Pallas Splash jax_op BEFORE Dynamo tracing (never inside compiled forward).
  total_seq = n_img + context_t.shape[1]
  head_dim = dit.dim // dit.num_heads
  _, splash_blocks = _register_splash_op(total_seq, head_dim)
  if rank == 0:
    print(f"  [splash] seq={total_seq}, blocks={splash_blocks}, fixed_m={_USE_FIXED_M}, qk_fp8={_QK_FP8}", flush=True)

  # Build rank-agnostic compiled runners (all 8 ranks share every .bin!).
  pre_runner = _PreRunner(dit)
  AotBlocks([pre_runner]).install()

  g = int(args.aot_group)
  normal_groups = []
  skip_groups = []
  ordered_groups = []
  for lo in range(0, dit.num_layers, g):
    chunk = list(dit.layers[lo : min(lo + g, dit.num_layers)])
    has_skip = any(layer.skip_capable for layer in chunk)
    if has_skip:
      runner = _SkipLayerGroupRunner(chunk, use_tp_ar=(tp_size > 1))
      skip_groups.append(runner)
    else:
      runner = _LayerGroupRunner(chunk, use_tp_ar=(tp_size > 1))
      normal_groups.append(runner)
    ordered_groups.append((runner, has_skip))
  if normal_groups:
    AotBlocks(normal_groups).install()
  if skip_groups:
    AotBlocks(skip_groups).install()

  post_runner = _PostCfgEulerRunner(dit, h_lat, w_lat, has_cfg=(cfg_size == 2))
  AotBlocks([post_runner]).install()

  final_latents = None
  for r in range(args.runs):
    latents = torch.from_numpy(init_latents_np).to(dev, dtype=torch.float32).clone()
    torch.accelerator.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    with torch.no_grad():
      for i in range(len(dts_t)):
        x, mod, head = pre_runner(latents, sinusoids_t[i], precomputed_text)
        for grp, has_skip in ordered_groups:
          if has_skip:
            x = grp(x, rope_t, mod, kv_len_f32, skip_flag_t)
          else:
            x = grp(x, rope_t, mod, kv_len_f32)
        latents = post_runner(x, head, latents, dts_t[i], guidance_t)
    torch.accelerator.synchronize()
    dist.barrier()
    dt = time.perf_counter() - t0
    if rank == 0:
      ms_step = (dt / len(dts_t)) * 1000.0
      tag = " (includes compile/load)" if r == 0 else ""
      print(f"run {r}: denoise {dt:.3f}s ({ms_step:.2f} ms/step, {len(dts_t)} steps){tag}", flush=True)
    final_latents = latents

  if rank == 0:
    np.save(args.save_latents, final_latents.cpu().float().numpy())
    print(f"wrote {args.save_latents}", flush=True)
  dist.barrier()
  dist.destroy_process_group()


if __name__ == "__main__":
  main()
