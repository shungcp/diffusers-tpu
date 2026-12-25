"""MiniMax-H3-Image (t2i and multi-reference edit) on torch_tpu.

Supports 8-way tensor parallelism across TPU devices (v7x-8 and v6e-8) for the
Qwen3-VL text encoder and the 50-layer MiniMaxH3ImageTransformer2DModel,
AOT-compiled 10-block DiT groups (`AotBlocks`), Pallas FlashAttention with
BHSD-first norm+RoPE (`ours_splash_tt`), fused segmented modulation
(`segmented_mod_tt`), and 8-rank data-parallel batched 2D ViT VAE tile
decoding over ICI.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time


def _setup_env():
  # Select the head runs of the segmented modulation with a mask instead of
  # slicing and `index_copy`ing them back: edit 2048x2048 denoise 1.43 ->
  # 1.14 s (a 2,079-row head). Video t2va stays sliced: no faster there (Pika
  # 768p 44.9 s either way) and its first request compiles 24 s longer.
  os.environ.setdefault("DT_SEGMOD_WHERE", "1")
  # The masked modulation in float32 with one rounding at the end: torch's
  # per-op bfloat16 rounding put a reduce-precision after every multiply and
  # add of both branches, inside the FF projection's prologue. 4736x3552
  # denoise 2.94 -> 2.88 s.
  os.environ.setdefault("DT_SEGMOD_F32", "1")
  from .torchtpu_h3 import _auto_env
  _auto_env()
  _ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
  _local = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", 1))))
  _premap = min(192, max(1, (_ram // 2 // _local) >> 30)) << 30
  os.environ.setdefault("TPU_PREMAPPED_BUFFER_SIZE", str(_premap))
  os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")
  os.environ.setdefault("DT_SPMD_SAFE", "1")
  os.environ.setdefault("DT_OURS_BQ", "2048")
  os.environ.setdefault("DT_OURS_BKV", "4096")
  os.environ.setdefault(
      "LIBTPU_INIT_ARGS",
      "--xla_tpu_dvfs_p_state=7 "
      "--slicebuilder_use_insecure_grpc=true "
      "--xla_tpu_enable_latency_hiding_scheduler=true "
      "--xla_tpu_spmd_rng_bit_generator_unsafe=true "
      "--xla_tpu_enable_dot_strength_reduction=true",
  )


_setup_env()

PDD_SAMPLE_SIGMAS = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
TEXT_TAG = 1
IMAGE_TAG = 0
CANVAS_MULTIPLE = 32
DEFAULT_MIN_GENERATION_AREA = 2048 * 2048


def parse_args():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--model-id", default="MiniMaxAI/MiniMax-H3-Image")
  p.add_argument("--text-model-id", default="MiniMaxAI/MiniMax-H3")
  p.add_argument("--prompt", default=(
      "A cinematic close-up portrait of a red fox in a snowy pine forest at "
      "dawn, crisp frost on whiskers, golden rim light, ultra-detailed 4K."))
  p.add_argument("--reference", action="append", default=[],
                 help="Reference image path for editing; repeat for <Picture 2>, ...")
  p.add_argument("--size", default=None,
                 help="WIDTHxHEIGHT shorthand (e.g. 2048x2048, 4096x4096, 4736x3552)")
  p.add_argument("--width", type=int, default=2048)
  p.add_argument("--height", type=int, default=2048)
  p.add_argument("--min-generation-area", type=int,
                 default=DEFAULT_MIN_GENERATION_AREA)
  p.add_argument("--steps", type=int, default=6)
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--text-layers", type=int, default=51)
  p.add_argument("--aot-group", type=int, default=10)
  p.add_argument("--aot-vae-group", type=int, default=12)
  p.add_argument("--vae-tile-batch", type=int, default=16)
  p.add_argument("--runs", type=int, default=2)
  p.add_argument("--profile", default="",
                 help="xprof directory: one trace per run after the first, to <dir>/run<N>/rank<R> "
                      "(rank 0 only unless DT_PROFILE_ALL_RANKS=1)")
  p.add_argument("--out", "--output", dest="out", default="out")
  p.add_argument("--tag", default="h3_image_torchtpu")
  p.add_argument("--fp8", action="store_true",
                 help="Quantize the 50 DiT block linears to E4M3 FP8 (per-channel "
                      "weight scale, per-row activation scale for w8a8; adaln_proj "
                      "stays BF16).")
  p.add_argument("--int8", action="store_true",
                 help="Quantize the 50 DiT block linears to W8A8 INT8 (native int8 "
                      "MXU on v6e/v5e; adaln_proj stays BF16).")
  p.add_argument("--fp8-mode", choices=("w8a8", "w8a16"), default="w8a8",
                 help="FP8 dot mode when --fp8 is set (default: w8a8).")
  p.add_argument("--qk-fp8", action="store_true",
                 help="Quantize Q and K to E4M3 inside Pallas SplashAttention "
                      "(sets DT_OURS_QK_FP8=1).")
  p.add_argument("--pretranspose", action=argparse.BooleanOptionalAction,
                 default=None,
                 help="Store DiT BF16 weights pre-transposed as (in, out) for "
                      "dot_general without per-step RHS transpose (default: on "
                      "on TPU v7x).")
  p.add_argument("--post-attn-pipe", action="store_true",
                 help="Enable 2-slab post-attention pipeline overlapping all-reduce "
                      "with MXU work (triggers when S >= 16384, e.g. 4K images).")
  p.add_argument("--ulysses", action="store_true",
                 help="Replicated-weight Ulysses sequence parallelism across the TP group "
                      "(keeps token_refiner TP, precomputes & frees adaln_proj; supports "
                      "k=1 and k>=2 Q-slab via DT_SEGMOD_QSLAB / DT_SEGMOD_QSLAB_SIZES).")
  p.add_argument("--text-int8", action="store_true",
                 help="Quantize Qwen3-VL language decoder linears to weight-only INT8 "
                      "(W8A16; leaves vision tower and embed_tokens in BF16).")
  p.add_argument("--text-offload", action="store_true",
                 help="Park Qwen3-VL text encoder on CPU outside prompt encoding "
                      "(optional HBM safety fallback for 32 GiB v6e-8).")
  args = p.parse_args()
  if args.size:
    w_str, h_str = args.size.lower().split("x")
    args.width, args.height = int(w_str), int(h_str)
  if args.pretranspose is None:
    args.pretranspose = os.environ.get("DT_H3_PRETRANSPOSE", "1") != "0"
  return args


def main():
  args = parse_args()
  if args.qk_fp8:
    os.environ["DT_OURS_QK_FP8"] = "1"
  if args.post_attn_pipe:
    os.environ["DT_POST_ATTN_PIPE"] = "1"
  if args.fp8 and args.int8:
    raise ValueError("Cannot enable both --fp8 and --int8")
  os.environ["DT_H3_FP8"] = "1" if args.fp8 else "0"
  os.environ["DT_H3_INT8"] = "1" if args.int8 else "0"
  os.environ["DT_H3_FP8_MODE"] = args.fp8_mode if args.fp8 else "bf16"
  os.environ["DT_H3_PRETRANSPOSE"] = "1" if args.pretranspose else "0"
  os.environ["DT_TT_ULYSSES"] = "1" if args.ulysses else "0"
  if args.ulysses:
    os.environ.setdefault("DT_TT_QKV_SINGLE_QUANT", "1")
    os.environ.setdefault("DT_TT_IMG_PAD", "256")
    os.environ.setdefault("DT_TT_PER_BLOCK_STATIC_M", "1")
    os.environ.setdefault("DT_TT_ULY_DEFER_Q", "last")
    os.environ.setdefault("DT_TT_ULY_FAST_MASK", "1")
    os.environ.setdefault("DT_SPLASH_SPLIT_Q_TAIL", "1")

  from ..hub import (
      is_gcs,
      join_path,
      local_rank_info,
      require_runai_gcs,
      stage_metadata,
  )
  if is_gcs(args.model_id) or is_gcs(args.text_model_id):
    # Fail fast on missing [gcs] deps and resolve GOOGLE_CLOUD_PROJECT before
    # torch_tpu / libtpu initializes.
    require_runai_gcs()

  import numpy as np
  import torch
  import torch_tpu  # noqa: F401
  from PIL import Image, ImageOps
  from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration
  from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3ImageTransformer2DModel
  from diffusers.image_processor import VaeImageProcessor
  from diffusers.utils.torch_utils import randn_tensor

  from . import aot_dit, ours_splash_tt, segmented_mod_tt, tp_h3
  from ..models.minimax_h3.jax_image_pipeline import (
      _resolve_snapshots,
      bound_short_edge,
      build_image_packed_sequence,
      patchify_2d,
      prepare_canvas,
  )

  device = torch.device("tpu")
  p2d = tp_h3.init_parallel_2d()
  rank = p2d["rank"]
  world = p2d["world"]
  tp_rank = p2d["tp_rank"]
  tp_size = p2d["tp_size"]
  dp_size = p2d["dp_size"]
  all_reduce = p2d["tp_all_reduce"]
  all_gather = p2d["tp_all_gather"]
  dp_all_reduce = p2d["dp_all_reduce"]
  if world > 1:
    device = torch.device("tpu", 0)
  say = (lambda *a, **k: print(*a, **k)) if rank == 0 else (lambda *a, **k: None)
  dtype = torch.bfloat16

  from ..safetensors_io import load_torch_model_from_gcs

  began = time.perf_counter()
  local_rank, _ = local_rank_info()
  if local_rank == 0:
    img_snap, text_dir = _resolve_snapshots(
        args.model_id, args.text_model_id, allow_gcs=True)
    img_meta = stage_metadata(img_snap)
  if world > 1:
    import torch.distributed as dist
    dist.barrier()
  if local_rank != 0:
    img_snap, text_dir = _resolve_snapshots(
        args.model_id, args.text_model_id, allow_gcs=True)
    img_meta = stage_metadata(img_snap)

  vae_sub = "vae_diffusers" if os.path.isdir(os.path.join(img_meta, "vae_diffusers")) else "vae"
  dit_sub = (
      "transformer_diffusers"
      if os.path.isdir(os.path.join(img_meta, "transformer_diffusers"))
      else "transformer"
  )

  mesh_desc = f"dp={dp_size} x tp={tp_size}" if dp_size > 1 else f"tp={tp_size}"
  say(f"MiniMax-H3-Image torch_tpu on {world} rank(s) ({mesh_desc}), "
      f"workflow={'edit' if args.reference else 't2i'}", flush=True)

  # -- 1. Load & Shard Qwen3-VL Text Encoder (Resident in HBM) ---------------
  t0 = time.perf_counter()
  tokenizer = AutoTokenizer.from_pretrained(
      os.path.join(img_meta, "tokenizer"), local_files_only=True)
  processor = AutoProcessor.from_pretrained(
      os.path.join(img_meta, "processor"), local_files_only=True)
  if is_gcs(text_dir):
    def _prep_text(m):
      layers = tp_h3.find_text_layers(m)
      if layers is not None and len(layers) > args.text_layers:
        del layers[args.text_layers:]
      if hasattr(m, "lm_head"):
        m.lm_head = None
      if tp_size > 1:
        tp_h3.shard_text_encoder(
            m, tp_rank, tp_size, None, verbose=lambda *a, **k: None)

    text_encoder = load_torch_model_from_gcs(
        Qwen3VLForConditionalGeneration, text_dir, dtype=dtype,
        prepare_fn=_prep_text,
        transform_fn=tp_h3.slice_tp_tensor if tp_size > 1 else None,
        shared=True,
    )
  else:
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        text_dir, torch_dtype=dtype, low_cpu_mem_usage=True
    ).eval()
  text_encoder.requires_grad_(False)
  # Truncate to 51 layers (layers 0..50) before sharding/moving to TPU
  for attr in ("model.language_model.layers", "language_model.layers", "model.layers"):
    node = text_encoder
    try:
      for part in attr.split("."):
        node = getattr(node, part)
      if len(node) > args.text_layers:
        del node[args.text_layers:]
      break
    except AttributeError:
      continue
  import gc
  if hasattr(text_encoder, "lm_head"):
    text_encoder.lm_head = None
  tp_h3.shard_text_encoder(text_encoder, tp_rank, tp_size, all_reduce, verbose=say)
  if args.text_int8:
    tp_h3.quantize_text_encoder_int8(
        text_encoder,
        device=device,
        all_reduce=all_reduce if tp_size > 1 else None,
        all_gather=all_gather if tp_size > 1 else None,
        verbose=say,
    )
  if args.text_offload:
    text_encoder.to("cpu")
    torch.accelerator.synchronize()
    gc.collect()
  else:
    text_encoder.to(device)
    if args.text_int8:
      torch.accelerator.synchronize()
      gc.collect()
  say(f"  text encoder loaded & sharded on TPU ({time.perf_counter() - t0:.1f}s)", flush=True)

  # -- 2. Load & Shard 50-layer DiT (Resident in HBM) ------------------------
  t0 = time.perf_counter()
  _use_uly = bool(args.ulysses and tp_size > 1)
  if is_gcs(img_snap):
    def _prep_dit(m):
      if _use_uly:
        for _blk in m.transformer_blocks:
          if getattr(_blk, "adaln_proj", None) is not None:
            tp_h3._adaln(_blk.adaln_proj, tp_rank, tp_size, None)
      elif tp_size > 1:
        tp_h3.shard_transformer(m, tp_rank, tp_size, None, shard_adaln=True)

    transformer = load_torch_model_from_gcs(
        MiniMaxH3ImageTransformer2DModel, join_path(img_snap, dit_sub),
        dtype=dtype, prepare_fn=_prep_dit,
        transform_fn=tp_h3.slice_tp_tensor if tp_size > 1 else None,
        shared=True,
    )
  else:
    transformer = MiniMaxH3ImageTransformer2DModel.from_pretrained(
        img_snap, subfolder=dit_sub, torch_dtype=dtype, low_cpu_mem_usage=True
    ).eval()
  transformer.requires_grad_(False)
  if args.ulysses and not _use_uly:
    say("  [ulysses] tp_size=1; running single-chip without Ulysses", flush=True)
  if _use_uly:
    _h0 = transformer.transformer_blocks[0].attn.heads
    if _h0 % tp_size != 0:
      raise ValueError(f"--ulysses requires attn.heads ({_h0}) divisible by tp_size ({tp_size})")
    _n_ref_tp = tp_h3.shard_token_refiner(transformer, tp_rank, tp_size, all_reduce)
    for _blk in transformer.transformer_blocks:
      if getattr(_blk, "adaln_proj", None) is not None:
        tp_h3._adaln(_blk.adaln_proj, tp_rank, tp_size, all_gather)
    gc.collect()
    say(f"  [ulysses] replicated DiT blocks (sp={tp_size}), "
        f"token_refiner TP ({_n_ref_tp} blocks), adaln_proj precompute+free", flush=True)
  else:
    tp_h3.shard_transformer(
        transformer, tp_rank, tp_size, all_reduce,
        all_gather=all_gather,
    )
  segmented_mod_tt.install(transformer, verbose=say)
  ours_splash_tt.install(verbose=say)
  ours_splash_tt.prepare_dit_blocks(
      transformer, aot_group=args.aot_group, fixed_m=True, verbose=say
  )
  _early_step_tembs = None
  _early_step_grp_mods = None
  _uly_has_ref = bool(args.reference)
  if _use_uly:
    if args.int8:
      tp_h3.get_h3_int8_uly_ops()
    _tr_mod_e = sys.modules[type(transformer).__module__]
    _mod_num_e = int(getattr(_tr_mod_e, "MINIMAX_H3_MODALITY_NUM", 3))
    _n_t_e = 2 if _uly_has_ref else 1
    _ts_e = np.asarray([1.0 - s for s in PDD_SAMPLE_SIGMAS[:-1]], dtype=np.float32)
    _early_t_vecs = [
        torch.tensor(
            [_ts_e[i], np.float32(0.999)] if _uly_has_ref else [_ts_e[i]],
            dtype=torch.float32, device=device,
        )
        for i in range(args.steps)
    ]
    transformer.time_proj.to(device)
    transformer.time_embedder.to(device)
    _te_dt_e = next(transformer.time_embedder.parameters()).dtype
    with torch.no_grad():
      _early_step_tembs = [
          transformer.time_embedder(transformer.time_proj(_tv).to(_te_dt_e))
          for _tv in _early_t_vecs
      ]
      _all_temb = torch.cat(_early_step_tembs, dim=0)
    _early_per_blk = []
    n_conv = 0
    _n_blk_e = len(transformer.transformer_blocks)
    for _bi, block in enumerate(transformer.transformer_blocks):
      with torch.no_grad():
        _ap = block.adaln_proj.to(device)
        _early_per_blk.append(torch.stack(_ap(_all_temb), dim=0).contiguous())
        del _ap
        block.adaln_proj = None
      block.to(device)
      if args.fp8 or args.int8 or args.pretranspose:
        n_conv += tp_h3.convert_block_linears(
            block,
            fp8=args.fp8,
            int8=args.int8,
            fp8_mode=args.fp8_mode,
            pretranspose=args.pretranspose,
            all_reduce=None,
            all_gather=None,
        )
      block.attn._dt_ulysses = True
      block.register_buffer(
          "_dt_rank_idx",
          torch.tensor([tp_rank], dtype=torch.long, device=device),
          persistent=False,
      )
      torch.accelerator.synchronize()
      if (_bi + 1) % 5 == 0 or _bi + 1 == _n_blk_e:
        gc.collect()
    _grp_e = max(1, int(args.aot_group))
    _early_step_grp_mods = []
    for _si in range(args.steps):
      _r0 = _si * _n_t_e * _mod_num_e
      _r1 = (_si + 1) * _n_t_e * _mod_num_e
      if _grp_e == 1:
        _early_step_grp_mods.append([
            _early_per_blk[k][:, _r0:_r1, :].clone(memory_format=torch.contiguous_format)
            for k in range(_n_blk_e)
        ])
      else:
        _early_step_grp_mods.append([
            torch.stack(
                [_early_per_blk[k][:, _r0:_r1, :] for k in range(s, min(s + _grp_e, _n_blk_e))],
                dim=0,
            ).clone(memory_format=torch.contiguous_format)
            for s in range(0, _n_blk_e, _grp_e)
        ])
    del _early_per_blk, _all_temb, _early_t_vecs
    transformer.to(device)
    torch.accelerator.synchronize()
    gc.collect()
    say(f"  [ulysses] converted {n_conv} block linears across {_n_blk_e} blocks, "
        f"freed adaln_proj (fp8={args.fp8}{'/' + args.fp8_mode if args.fp8 else ''}, "
        f"int8={args.int8}, pretranspose={args.pretranspose})", flush=True)
  elif args.fp8 or args.int8 or args.pretranspose:
    n_conv = 0
    for block in transformer.transformer_blocks:
      block.to(device)
      n_conv += tp_h3.convert_block_linears(
          block,
          fp8=args.fp8,
          int8=args.int8,
          fp8_mode=args.fp8_mode,
          pretranspose=args.pretranspose,
          all_reduce=all_reduce if tp_size > 1 else None,
          all_gather=all_gather if tp_size > 1 else None,
      )
    transformer.to(device)
    say(f"  [tp-h3-image] converted {n_conv} block linears across "
        f"{len(transformer.transformer_blocks)} blocks "
        f"(fp8={args.fp8}{'/' + args.fp8_mode if args.fp8 else ''}, "
        f"int8={args.int8}, pretranspose={args.pretranspose})", flush=True)
  else:
    transformer.to(device)
  dit_aot = aot_dit.AotBlocks(
      transformer.transformer_blocks, dynamic=False, group=args.aot_group, verbose=say
  ).install()
  say(f"  DiT loaded & sharded on TPU ({time.perf_counter() - t0:.1f}s)", flush=True)

  # VAE decoder: attention written out as two matmuls and a softmax (16 heads
  # x 64, 512 rows a tile) for XLA to fuse, instead of the SDPA kernel, and
  # the FF kept 2-D (below). 4736x3552 decode 0.131 -> 0.075 s.
  import diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image as vae_mod

  def _math_attn(query, key, value, attn_mask=None, **_):
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    s = (q @ k.transpose(-1, -2)).float() * (q.shape[-1] ** -0.5)
    p = torch.softmax(s, dim=-1).to(v.dtype)
    return (p @ v).transpose(1, 2)

  vae_mod.dispatch_attention_fn = _math_attn

  # -- 3. Load 2D Image VAE & Compile 24-layer ViT Decoder -------------------
  t0 = time.perf_counter()
  if is_gcs(img_snap):
    vae = load_torch_model_from_gcs(
        AutoencoderKLMiniMaxH3Image, join_path(img_snap, vae_sub),
        dtype=dtype, shared=True)
  else:
    vae = AutoencoderKLMiniMaxH3Image.from_pretrained(
        img_snap, subfolder=vae_sub, torch_dtype=dtype, low_cpu_mem_usage=True
    ).eval()
  vae.requires_grad_(False)
  vae.to(device)
  # A decoder tile is 261 rows, not a multiple of 8, so every 3-D view of a
  # (16 * 261, n) matmul result is a relayout copy; the SwiGLU between the two
  # FF matmuls stays 2-D and only the FF output is reshaped back.
  for block in vae.decoder.transformer_blocks:
    def _ff_2d(x, _ff=block.ff, _fwd=block.ff.forward):
      return _fwd(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:-1], -1)
    block.ff.forward = _ff_2d
  vae_aot = aot_dit.AotBlocks(
      vae.decoder.transformer_blocks, dynamic=False, group=args.aot_vae_group, verbose=say
  ).install()
  with open(os.path.join(img_meta, vae_sub, "config.json")) as f:
    vae_cfg = json.load(f)
  lat_mean = torch.tensor(vae_cfg["latents_mean"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
  lat_std = torch.tensor(vae_cfg["latents_std"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
  px_mean = torch.tensor(PIXEL_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
  px_std = torch.tensor(PIXEL_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
  say(f"  2D Image VAE loaded on TPU ({time.perf_counter() - t0:.1f}s)", flush=True)

  out_w, out_h, gen_w, gen_h, latent_h, latent_w = prepare_canvas(
      args.width, args.height, args.min_generation_area
  )
  say(f"  canvas: requested {out_w}x{out_h} -> generation {gen_w}x{gen_h} "
      f"(latent {latent_w}x{latent_h}, {(latent_h // 2) * (latent_w // 2)} image tokens)",
      flush=True)

  timesteps_np = np.asarray([1.0 - s for s in PDD_SAMPLE_SIGMAS[:-1]], dtype=np.float32)
  sigmas_np = np.concatenate([1.0 - timesteps_np, np.zeros((1,), dtype=np.float32)])

  from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds

  # The text tower op by op cost 0.35-0.75 s a request. Compiled, with the
  # ids padded to a bucket of 256 so prompts of similar length share one
  # program: the tower is causal, so trailing pad tokens change nothing
  # before them, and the real rows are sliced back out.
  _text_fns = {}

  def compiled_text(token_ids):
    n = len(token_ids)
    bucket = -(-n // 256) * 256
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ids = torch.tensor([token_ids + [pad_id] * (bucket - n)], dtype=torch.long, device=device)
    mm = torch.tensor(processor.create_mm_token_type_ids(ids.cpu().tolist()), dtype=torch.long,
                      device=device)
    fn = _text_fns.get(bucket)
    if fn is None:
      def text_fwd(ids_, mm_):
        out = text_encoder.model(input_ids=ids_, attention_mask=torch.ones_like(ids_),
                                 mm_token_type_ids=mm_, use_cache=False, output_hidden_states=True)
        return out.hidden_states[50]
      fn = torch.compile(text_fwd, backend="tpu", dynamic=False)
      _text_fns[bucket] = fn
    return fn(ids, mm)[:, :n].to(dtype)

  # Edit requests: the merge of visual features into the sequence scatters
  # through boolean masks, which torch_tpu cannot trace, so that merge runs op
  # by op. Both the 27-layer vision tower (with its grid-dependent prologue
  # cached by `image_grid_thw` and `Qwen3VLVisionAttention` patched to avoid
  # `cu_seqlens.tolist()`) and the 64-layer language model after the merge are
  # compiled into single TPU programs.
  _lm_fns = {}
  _vis_fns = {}
  _vis_meta_cache = {}

  from transformers.models.qwen3_vl import modeling_qwen3_vl as _m_qwen
  if not getattr(_m_qwen.Qwen3VLVisionAttention, "_tpu_fused_patched", False):
    def _vis_attn_fwd(self_, hidden_states, cu_seqlens=None,
                      position_embeddings=None, max_seqlen=None, **kwargs):
      del max_seqlen, kwargs
      seq_length = hidden_states.shape[0]
      q, k, v = (self_.qkv(hidden_states)
                 .reshape(seq_length, 3, self_.num_heads, -1)
                 .permute(1, 0, 2, 3).unbind(0))
      cos, sin = position_embeddings
      q, k = _m_qwen.apply_rotary_pos_emb_vision(q, k, cos, sin)
      q = q.transpose(0, 1).unsqueeze(0)
      k = k.transpose(0, 1).unsqueeze(0)
      v = v.transpose(0, 1).unsqueeze(0)
      lengths = getattr(self_, "_static_lengths", None)
      if lengths is None and cu_seqlens is not None and cu_seqlens.shape[0] > 2:
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
      if not lengths or len(lengths) == 1:
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, scale=self_.scaling)
      else:
        out = torch.cat([
            torch.nn.functional.scaled_dot_product_attention(
                qc, kc, vc, scale=self_.scaling)
            for qc, kc, vc in zip(
                q.split(lengths, dim=2),
                k.split(lengths, dim=2),
                v.split(lengths, dim=2))
        ], dim=2)
      return self_.proj(out.transpose(1, 2).reshape(seq_length, -1))
    _m_qwen.Qwen3VLVisionAttention.forward = _vis_attn_fwd
    _m_qwen.Qwen3VLVisionAttention._tpu_fused_patched = True

  class _VisPrologueDone(Exception):
    pass

  def _run_compiled_vision(vis, pv, grid):
    key = tuple(int(x) for x in grid.detach().cpu().flatten().tolist())
    hit = _vis_meta_cache.get(key)
    if hit is None:
      captured = {}
      blk0 = vis.blocks[0]
      orig_b0 = blk0.forward
      def _trap(hidden_states, cu_seqlens=None, max_seqlen=None,
                position_embeddings=None, **kw):
        captured["h0"] = hidden_states
        captured["pe"] = position_embeddings
        raise _VisPrologueDone()
      blk0.forward = _trap
      try:
        vis(pv, grid)
      except _VisPrologueDone:
        pass
      finally:
        blk0.forward = orig_b0
      pos_e = (captured["h0"] - vis.patch_embed(pv)).detach()
      cos, sin = captured["pe"]
      g_cpu = grid.detach().cpu().view(-1, 3)
      lengths = tuple(int(t * h * w) for t, h, w in g_cpu.tolist())
      hit = (pos_e, cos.detach(), sin.detach(), lengths)
      _vis_meta_cache[key] = hit
    pos_e, cos, sin, lengths = hit
    vis_fn = _vis_fns.get(lengths)
    if vis_fn is None:
      deep_idxs = list(vis.deepstack_visual_indexes)
      def _vis_fwd(pv_, pos_e_, cos_, sin_):
        for b in vis.blocks:
          b.attn._static_lengths = lengths
        h = vis.patch_embed(pv_) + pos_e_
        pe = (cos_, sin_)
        deep = []
        for i, blk in enumerate(vis.blocks):
          h = blk(h, cu_seqlens=None, position_embeddings=pe)
          if i in deep_idxs:
            deep.append(vis.deepstack_merger_list[deep_idxs.index(i)](h))
        return vis.merger(h), tuple(deep)
      vis_fn = torch.compile(_vis_fwd, backend="tpu", dynamic=False)
      _vis_fns[lengths] = vis_fn
    return vis_fn(pv, pos_e, cos, sin)

  def _dense_deepstack(self_, hidden_states, visual_pos_masks, visual_embeds):
    if visual_embeds.shape == hidden_states.shape:
      return hidden_states + visual_embeds
    return _orig_deepstack(self_, hidden_states, visual_pos_masks, visual_embeds)

  lm = text_encoder.model.language_model
  _orig_deepstack = type(lm)._deepstack_process
  type(lm)._deepstack_process = _dense_deepstack

  def compiled_text_vision(token_ids, vision_kwargs, mark=lambda: None):
    m = text_encoder.model
    n = len(token_ids)
    bucket = -(-n // 256) * 256
    ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    mm = torch.tensor(processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=device)
    pv = vision_kwargs["pixel_values"].to(device, text_encoder.dtype)
    grid = vision_kwargs["image_grid_thw"].to(device)
    embeds = m.get_input_embeddings()(ids)
    img, deep_feats = _run_compiled_vision(m.visual, pv, grid)
    img = img.to(embeds.device, embeds.dtype)
    mark()
    mask, _ = m.get_placeholder_mask(ids, inputs_embeds=embeds, image_features=img)
    embeds = embeds.masked_scatter(mask, img)
    pos = m.compute_3d_position_ids(input_ids=ids, image_grid_thw=grid, inputs_embeds=embeds,
                                    attention_mask=torch.ones_like(ids), mm_token_type_ids=mm)
    mask2 = mask[..., 0]
    deep = []
    for f in deep_feats:
      d = torch.zeros_like(embeds)
      d[mask2] = torch.cat(f, dim=0).to(d.dtype) if isinstance(f, (list, tuple)) else f.to(d.dtype)
      deep.append(d)
    pad = bucket - n
    if pad:
      embeds = torch.nn.functional.pad(embeds, (0, 0, 0, pad))
      deep = [torch.nn.functional.pad(d, (0, 0, 0, pad)) for d in deep]
      pos = torch.cat([pos, pos[..., -1:].expand(*pos.shape[:-1], pad)], dim=-1)
    mark()
    fn = _lm_fns.get((bucket, len(deep)))
    if fn is None:
      def lm_fwd(e_, p_, *d_):
        out = lm(input_ids=None, position_ids=p_, attention_mask=None, inputs_embeds=e_,
                 visual_pos_masks=None, deepstack_visual_embeds=list(d_),
                 use_cache=False, output_hidden_states=True)
        return out.hidden_states[50]
      fn = torch.compile(lm_fwd, backend="tpu", dynamic=False)
      _lm_fns[(bucket, len(deep))] = fn
    return fn(embeds, pos, *deep)[:, :n].to(dtype)

  def encode_prompt_and_refs():
    if not args.reference:
      token_ids = tokenizer(args.prompt, add_special_tokens=False)["input_ids"][:4096]
      tags = np.ones((len(token_ids),), dtype=np.int64)
      with torch.no_grad():
        p_embeds = compiled_text(token_ids)
        if os.environ.get("DT_TEXT_CHECK") == "1":
          ref = get_qwen3vl_prompt_embeds(
              text_encoder, processor, token_ids, {},
              text_encoder_layer=50, device=device, dtype=dtype)
          d = (p_embeds.float() - ref.float()).abs()
          a_, b_ = p_embeds.float().flatten(), ref.float().flatten()
          say(f"  [text-check] cos {float((a_ @ b_) / (a_.norm() * b_.norm())):.6f}", flush=True)
          say(f"  [text-check] compiled vs eager: max|d| {float(d.max()):.3g}, "
              f"mean|d| {float(d.mean()):.3g}, |ref| {float(ref.float().abs().mean()):.3g}", flush=True)
      return p_embeds, tags, [], []

    _tt = [time.perf_counter()]
    def _mark():
      if os.environ.get("DT_TEXT_TIMING") == "1":
        torch.accelerator.synchronize()
      _tt.append(time.perf_counter())
    raw_imgs = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in args.reference]
    ref_imgs = [bound_short_edge(im, 1024, 2048) for im in raw_imgs]
    vis_imgs = [bound_short_edge(im, 1024, 1024) for im in ref_imgs]
    vision = processor.image_processor(images=vis_imgs, return_tensors="pt")
    merge_size = processor.image_processor.merge_size ** 2
    v_start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    v_end = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    img_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    token_ids, token_tags = [], []
    for idx, grid in enumerate(vision["image_grid_thw"]):
      label_ids = tokenizer(f"Picture {idx + 1}: ", add_special_tokens=False)["input_ids"][:4096]
      v_len = int(grid.prod().item()) // merge_size
      v_ids = [v_start] + [img_pad] * v_len + [v_end]
      token_ids.extend(label_ids + v_ids)
      token_tags.extend([TEXT_TAG] * len(label_ids) + [IMAGE_TAG] * len(v_ids))
    p_ids = tokenizer(args.prompt, add_special_tokens=False)["input_ids"][:4096]
    token_ids.extend(p_ids)
    token_tags.extend([TEXT_TAG] * len(p_ids))
    _mark()
    vkw = {
        "pixel_values": vision["pixel_values"].to(device=device, dtype=dtype),
        "image_grid_thw": vision["image_grid_thw"].to(device=device),
    }
    with torch.no_grad():
      p_embeds = compiled_text_vision(token_ids, vkw, _mark)
      if os.environ.get("DT_TEXT_CHECK") == "1":
        ref = get_qwen3vl_prompt_embeds(
            text_encoder, processor, token_ids, vkw, text_encoder_layer=50, device=device, dtype=dtype)
        a_, b_ = p_embeds.float().flatten(), ref.float().flatten()
        say(f"  [text-check] cos {float((a_ @ b_) / (a_.norm() * b_.norm())):.6f}", flush=True)
    _mark()
    if os.environ.get("DT_TEXT_TIMING") == "1":
      say("  [text-timing] " + " ".join(f"{b - a:.3f}" for a, b in zip(_tt, _tt[1:])), flush=True)
    ref_grids = [(im.height // 16 // 2 * 2, im.width // 16 // 2 * 2) for im in ref_imgs]
    return p_embeds, np.asarray(token_tags, dtype=np.int64), ref_imgs, ref_grids

  if args.text_offload:
    _encode_prompt_and_refs_inner = encode_prompt_and_refs

    def encode_prompt_and_refs():
      text_encoder.to(device)
      try:
        return _encode_prompt_and_refs_inner()
      finally:
        text_encoder.to("cpu")
        torch.accelerator.synchronize()
        gc.collect()

  # The tiled reference encode, compiled: all tiles (same size) as one batch
  # through one program instead of ~8,000 eager ops. GroupNorm and the
  # single-frame causal convs work per sample, so batching changes nothing.
  _enc_fns = {}

  def encode_moments(x):
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    x = x.to(next(vae.encoder.parameters()).dtype)
    h, w = x.shape[-2:]
    ys, yl, yo = vae._split_tiles(h, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height)
    xs, xl, xo = vae._split_tiles(w, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width)
    if not vae.use_tiling:
      return vae.encode(x, return_dict=False)[0]
    tiles = torch.cat([x[..., i:i + li, j:j + lj] for i, li in zip(ys, yl) for j, lj in zip(xs, xl)])
    key = tuple(tiles.shape)
    fn = _enc_fns.get(key)
    if fn is None:
      fn = torch.compile(lambda t: vae.quant_conv(vae.encoder(t[:, :, None]))[:, :, -1],
                         backend="tpu", dynamic=False)
      _enc_fns[key] = fn
    out = fn(tiles)
    ncol = len(xs)
    rows = [[out[r * ncol + c:r * ncol + c + 1] for c in range(ncol)] for r in range(len(ys))]
    ratio = vae.spatial_compression_ratio
    moments = vae._stitch_tiles(rows, [o // ratio for o in yo], [o // ratio for o in xo])
    return DiagonalGaussianDistribution(moments)

  def encode_ref_latents(ref_imgs, tgen):
    ref_latents = []
    for im in ref_imgs:
      hc = im.height // 16 * 16
      wc = im.width // 16 * 16
      px = torch.from_numpy(np.asarray(im, np.float32)[:hc, :wc]).to(device).permute(2, 0, 1)[None]
      px = (px.div(255.0) - px_mean) / px_std
      with torch.no_grad():
        posterior = encode_moments(px.to(dtype))
        if os.environ.get("DT_ENC_CHECK") == "1":
          ref_m = vae.encode(px.to(dtype), return_dict=False)[0].mean.float().flatten()
          got_m = posterior.mean.float().flatten()
          say(f"  [enc-check] compiled vs eager mean cos {float(got_m @ ref_m / got_m.norm() / ref_m.norm()):.6f} "
              f"max|d| {float((got_m - ref_m).abs().max()):.3g} |ref| {float(ref_m.abs().mean()):.3g}", flush=True)
      moments = posterior. parameters if hasattr(posterior, "parameters") else None
      # Draw eps on CPU generator for deterministic cross-rank noise
      mu = posterior.mean.detach().to("cpu", torch.float32)
      std = posterior.std.detach().to("cpu", torch.float32)
      eps = randn_tensor(mu.shape, generator=tgen, dtype=torch.float32)
      lat = (mu + std * eps).to(torch.float16).float().to(device)
      lat = lat[..., :lat.shape[-2] // 2 * 2, :lat.shape[-1] // 2 * 2]
      ref_latents.append(((lat - lat_mean) / lat_std).to("cpu").numpy())
    return ref_latents

  _stitch_cache = {}

  def sharded_decode_2d(z_4d: torch.Tensor) -> np.ndarray:
    """8-rank parallel batched 2D ViT tile decode + ICI all_gather + on-chip uint8."""
    ratio = vae.spatial_compression_ratio
    ys, yl, yo = vae._split_tiles(
        z_4d.shape[-2] * ratio, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height
    )
    xs, xl, xo = vae._split_tiles(
        z_4d.shape[-1] * ratio, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width
    )
    if not yo and not xo:
      with torch.no_grad():
        dec = vae._decode(z_4d)
    else:
      tiles = [
          z_4d[..., i_pos // ratio:i_pos // ratio + i_len // ratio,
               j_pos // ratio:j_pos // ratio + j_len // ratio]
          for i_pos, i_len in zip(ys, yl)
          for j_pos, j_len in zip(xs, xl)
      ]
      n_tiles = len(tiles)
      b_tile = args.vae_tile_batch
      per_rank = -(-n_tiles // tp_size)
      # Round per_rank up to a multiple of b_tile (or keep per_rank if <= b_tile)
      if per_rank > b_tile:
        per_rank = -(-per_rank // b_tile) * b_tile
      total_padded = per_rank * tp_size
      padded_tiles = tiles + [tiles[-1]] * (total_padded - n_tiles)
      my_tiles = torch.cat(padded_tiles[tp_rank * per_rank:(tp_rank + 1) * per_rank], dim=0)
      out_chunks = []
      with torch.no_grad():
        for s in range(0, per_rank, b_tile):
          chunk = my_tiles[s:s + b_tile]
          out_chunks.append(vae.decoder(vae.post_quant_conv(chunk)))
      my_dec = torch.cat(out_chunks, dim=0) if len(out_chunks) > 1 else out_chunks[0]
      if tp_size > 1:
        all_dec = all_gather(my_dec, dim=0)[:n_tiles]
      else:
        all_dec = my_dec[:n_tiles]
      key = (tuple(all_dec.shape), tuple(yo), tuple(xo), len(ys), len(xs))
      fn = _stitch_cache.get(key)
      if fn is None:
        # Blending a few hundred tiles op by op cost 0.66 s at 4736x3552; the
        # stitch and the uint8 conversion are one program per canvas size.
        ncol, nrow = len(xs), len(ys)

        def stitch_u8(tiles_):
          rows = [[tiles_[i * ncol + j:i * ncol + j + 1] for j in range(ncol)]
                  for i in range(nrow)]
          return to_u8(vae._stitch_tiles(rows, yo, xo))
        fn = torch.compile(stitch_u8, backend="tpu", fullgraph=True, dynamic=False)
        _stitch_cache[key] = fn
      with torch.no_grad():
        u8 = fn(all_dec)
      torch.accelerator.synchronize()
      return u8.to("cpu").numpy()
    u8 = to_u8(dec)
    torch.accelerator.synchronize()
    return u8.to("cpu").numpy()

  def to_u8(dec):
    rgb = (dec.float() * px_std + px_mean).clamp(0.0, 1.0)
    return (rgb * 255.0).clamp(0.0, 255.0).to(torch.uint8)[0].permute(1, 2, 0).contiguous()

  # Initial prompt encode & sequence packing
  prompt_embeds, text_tags, ref_imgs, ref_grids = encode_prompt_and_refs()
  (pos_np, tags_np, img_idx_np, txt_idx_np,
   n_ref, n_target) = build_image_packed_sequence(
      text_tags, ref_grids, latent_h, latent_w
  )
  seq = int(pos_np.shape[0])
  row_step_np = np.zeros((seq,), dtype=np.int64)
  if n_ref > 0:
    row_step_np[img_idx_np[:n_ref]] = 1

  position_ids = torch.from_numpy(pos_np).to(device=device, dtype=torch.float32)
  token_tags = torch.from_numpy(tags_np.astype(np.int64)).to(device=device)
  image_indices = torch.from_numpy(img_idx_np.astype(np.int64)).to(device=device)
  text_indices = torch.from_numpy(txt_idx_np.astype(np.int64)).to(device=device)
  timestep_indices = torch.from_numpy(row_step_np).to(device=device)

  def prepare_initial_rows():
    tgen = torch.Generator().manual_seed(args.seed)
    ref_latents = encode_ref_latents(ref_imgs, tgen) if n_ref else []
    target_noise = randn_tensor(
        (1, 24, 1, latent_h, latent_w), generator=tgen, dtype=torch.float32
    ).numpy()[:, :, 0]
    target_rows = patchify_2d(target_noise)
    if not n_ref:
      return torch.from_numpy(target_rows).to(device=device, dtype=torch.float32)
    cond_list = []
    t0_val = np.float32(0.999)
    one_minus_t0 = np.float32(1.0) - t0_val
    for rlat in ref_latents:
      c_noise = randn_tensor(tuple(rlat.shape), generator=tgen, dtype=torch.float32).numpy()
      noised = t0_val * rlat + one_minus_t0 * c_noise
      cond_list.append(patchify_2d(noised))
    all_rows = np.concatenate(cond_list + [target_rows], axis=1)
    return torch.from_numpy(all_rows).to(device=device, dtype=torch.float32)

  t_vecs = [
      torch.tensor(
          [timesteps_np[i], np.float32(0.999)] if n_ref else [timesteps_np[i]],
          dtype=torch.float32,
          device=device,
      )
      for i in range(args.steps)
  ]
  dt_scalars = [
      float(sigmas_np[i] - sigmas_np[i + 1]) for i in range(args.steps)
  ]

  if max(1, int(args.aot_group)) == 1 and (
      int(os.environ.get("DT_SEGMOD_QSLAB", "0")) >= 2
      or bool(os.environ.get("DT_SEGMOD_QSLAB_SIZES", "").strip())
  ):
    os.environ["DT_SLAB_CARRY"] = "0"
  _img_pad = int(os.environ.get("DT_TT_IMG_PAD", "0"))
  if _use_uly:
    _img_pad = 256 if _img_pad <= 0 else math.lcm(_img_pad, tp_size)
    os.environ["DT_TT_IMG_PAD"] = str(_img_pad)
  _img_adaln = _use_uly or (os.environ.get("DT_TT_IMG_ADALN_PRECOMPUTE", "0") == "1")
  _img_fast = _use_uly or _img_adaln or (_img_pad > 0) or (os.environ.get("DT_TT_IMG_HOIST", "0") == "1")
  if _img_fast:
    import sys as _sys
    _tr_mod = _sys.modules[type(transformer).__module__]
    _mod_num = int(getattr(_tr_mod, "MINIMAX_H3_MODALITY_NUM", 3))
    seq_pad = (-(-seq // _img_pad) * _img_pad) if _img_pad > 0 else seq
    if seq_pad > seq:
      _npad = seq_pad - seq
      _pos_p = np.pad(pos_np, ((0, _npad), (0, 0)), mode="constant")
      _tags_p = np.pad(tags_np.astype(np.int64), (0, _npad), mode="edge")
      _step_p = np.pad(row_step_np, (0, _npad), mode="edge")
      pos_pad = torch.from_numpy(_pos_p).to(device=device, dtype=torch.float32)
      tags_pad = torch.from_numpy(_tags_p).to(device=device)
      ts_pad = torch.from_numpy(_step_p).to(device=device)
      kv_mask = torch.tensor([seq], dtype=torch.int32, device=device)
      ours_splash_tt.TEXT_BUCKET_N = _img_pad
    else:
      pos_pad, tags_pad, ts_pad, kv_mask = position_ids, token_tags, timestep_indices, None
    _pi_dt = next(transformer.proj_in.parameters()).dtype
    _ce_dt = next(transformer.context_embedder.parameters()).dtype
    _te_dt = next(transformer.time_embedder.parameters()).dtype
    _grp_sz = max(1, int(args.aot_group))
    _n_blk = len(transformer.transformer_blocks)
    with torch.no_grad():
      rotary_emb_pad = transformer.rope(pos_pad)
      adaln_indices_pad = ts_pad * _mod_num + tags_pad
      _n_txt = int(len(txt_idx_np))
      _contig_ti = bool(
          _n_txt + len(img_idx_np) == seq
          and np.array_equal(txt_idx_np, np.arange(_n_txt))
          and np.array_equal(img_idx_np, np.arange(_n_txt, seq))
      )
      _uly_gcuts = _uly_lcuts = _uly_ranges = _uly_ts_loc = None
      rotary_emb_in = rotary_emb_pad
      if _use_uly:
        assert (n_ref > 0) == _uly_has_ref, f"n_ref={n_ref} vs --reference={_uly_has_ref}"
        _uly_gcuts = segmented_mod_tt.compute_ulysses_cuts(seq_pad, tp_size)
        if seq_pad - seq > _uly_gcuts[-1] - _uly_gcuts[-2]:
          raise ValueError(
              f"Ulysses pad ({seq_pad - seq}) exceeds last slab "
              f"({_uly_gcuts[-1] - _uly_gcuts[-2]}) for gcuts={_uly_gcuts}"
          )
        segmented_mod_tt.set_ulysses_cuts(_uly_gcuts)
        _uly_lcuts = tuple(c // tp_size for c in _uly_gcuts)
        _uly_ranges = tuple(
            (_uly_gcuts[_i] + tp_rank * (_uly_lcuts[_i + 1] - _uly_lcuts[_i]),
             _uly_gcuts[_i] + (tp_rank + 1) * (_uly_lcuts[_i + 1] - _uly_lcuts[_i]))
            for _i in range(len(_uly_gcuts) - 1)
        )
        _rc, _rs = rotary_emb_pad
        rotary_emb_in = (
            torch.cat([_rc[_g0:_g1] for _g0, _g1 in _uly_ranges], dim=0).contiguous(),
            torch.cat([_rs[_g0:_g1] for _g0, _g1 in _uly_ranges], dim=0).contiguous(),
        )
        _uly_ts_loc = torch.cat(
            [ts_pad[_g0:_g1] for _g0, _g1 in _uly_ranges], dim=0
        ).contiguous()
      if seq_pad > seq or _use_uly:
        segmented_mod_tt.install.warmup(adaln_indices_pad, force=True)
        _extra = [lambda _r=segmented_mod_tt._RUNS: ("seg_runs", _r)]
        if _use_uly:
          _extra.append(lambda _g=_uly_gcuts, _s=tp_size: ("uly", _s, _g))
        dit_aot.KEY_EXTRA = list(aot_dit.AotBlocks.KEY_EXTRA) + _extra
      if _use_uly:
        _step_tembs = _early_step_tembs
        _step_grp_mods = _early_step_grp_mods
      else:
        _step_tembs = []
        _step_grp_mods = []
        for _tv in t_vecs:
          _tb = transformer.time_embedder(transformer.time_proj(_tv).to(_te_dt))
          _step_tembs.append(_tb)
          if _img_adaln:
            _bm = [torch.stack(blk.adaln_proj(_tb), dim=0) for blk in transformer.transformer_blocks]
            if _grp_sz == 1:
              _step_grp_mods.append([_m.contiguous() for _m in _bm])
            else:
              _step_grp_mods.append([
                  torch.stack(_bm[s:s + _grp_sz], dim=0).contiguous()
                  for s in range(0, _n_blk, _grp_sz)
              ])
          else:
            _step_grp_mods.append(None)
    _shell_head = _shell_tail = None
    if (not _use_uly and _contig_ti
        and os.environ.get("DT_TT_IMG_COMPILE_SHELL", "0") == "1"):
      _npad_s = seq_pad - seq

      def _tp_head(rows_, txt_e_):
        ie = transformer.proj_in(rows_.to(_pi_dt)).to(txt_e_.dtype)
        if _npad_s > 0:
          pz = txt_e_.new_zeros((txt_e_.shape[0], _npad_s, txt_e_.shape[-1]))
          return torch.cat([txt_e_, ie, pz], dim=1)
        return torch.cat([txt_e_, ie], dim=1)

      def _tp_tail(x_, tb_, ts_, po_w_, po_b_):
        xn = transformer.norm_out(x_[:, :seq] if _npad_s > 0 else x_, tb_, ts_)
        return torch.nn.functional.linear(xn.to(po_w_.dtype), po_w_, po_b_)[:, _n_txt:seq].contiguous()

      _shell_head = torch.compile(_tp_head, backend="tpu", dynamic=False)
      _shell_tail = torch.compile(_tp_tail, backend="tpu", dynamic=False)
    say(f"  [img-fast] seq {seq} -> {seq_pad}, adaln_precompute={_img_adaln}, "
        f"qslab={os.environ.get('DT_SEGMOD_QSLAB', '0')}, aot_group={_grp_sz}"
        + (f", ulysses={tp_size}, gcuts={_uly_gcuts}" if _use_uly else "")
        + (", compile_shell=1" if _shell_head is not None else ""), flush=True)

  u8_host = None
  for run_idx in range(args.runs):
    prof_ctx = None
    if args.profile and (rank == 0 or os.environ.get("DT_PROFILE_ALL_RANKS") == "1") and run_idx >= 1:
      from torch_tpu._internal import profiler as tt_prof
      prof_ctx = tt_prof.profile(
          activities=[tt_prof.ProfilerActivity.CPU, tt_prof.ProfilerActivity.TPU],
          on_trace_ready=tt_prof.xprof_trace_handler(dir_name=f"{args.profile}/run{run_idx}/rank{rank}"),
      )
      prof_ctx.__enter__()
    torch.accelerator.synchronize()
    t_run = time.perf_counter()

    t_te0 = time.perf_counter()
    prompt_embeds, _, _, _ = encode_prompt_and_refs()
    torch.accelerator.synchronize()
    t_te = time.perf_counter() - t_te0
    if os.environ.get("DT_RANK_TIMES") == "1":
      print(f"  [rank-times] run {run_idx} rank {rank} text start {time.time() - t_te:.4f} end {time.time():.4f}",
            flush=True)

    t_pipe0 = time.perf_counter()
    rows = prepare_initial_rows()
    torch.accelerator.synchronize()
    t_prep = time.perf_counter() - t_pipe0

    t_den0 = time.perf_counter()
    with torch.no_grad():
      if _img_fast:
        _txt_e = transformer.token_refiner(
            transformer.context_embedder(prompt_embeds.to(_ce_dt))
        )
        _pad_z = (
            _txt_e.new_zeros((_txt_e.shape[0], seq_pad - seq, _txt_e.shape[-1]))
            if (not _use_uly and _shell_head is None and _contig_ti and seq_pad > seq) else None
        )
        for i in range(args.steps):
          if _use_uly and _contig_ti:
            _parts = []
            for _g0, _g1 in _uly_ranges:
              if _g0 < _n_txt:
                _parts.append(_txt_e[:, _g0:min(_g1, _n_txt)])
              _i0, _i1 = max(_g0, _n_txt), min(_g1, seq)
              if _i1 > _i0:
                _parts.append(
                    transformer.proj_in(rows[:, _i0 - _n_txt:_i1 - _n_txt].to(_pi_dt))
                    .to(_txt_e.dtype)
                )
              if _g1 > seq:
                _parts.append(_txt_e.new_zeros((_txt_e.shape[0], _g1 - max(_g0, seq), _txt_e.shape[-1])))
            _x = _parts[0].contiguous() if len(_parts) == 1 else torch.cat(_parts, dim=1)
          elif _shell_head is not None:
            _x = _shell_head(rows, _txt_e)
          else:
            _img_e = transformer.proj_in(rows.to(_pi_dt)).to(_txt_e.dtype)
            if _contig_ti:
              _x = torch.cat([_txt_e, _img_e] if _pad_z is None else [_txt_e, _img_e, _pad_z], dim=1)
            else:
              _x = _txt_e.new_zeros((_txt_e.shape[0], seq_pad, _txt_e.shape[-1]))
              _x = _x.index_copy(1, text_indices, _txt_e)
              _x = _x.index_copy(1, image_indices, _img_e)
            if _use_uly:
              _x = torch.cat([_x[:, _g0:_g1] for _g0, _g1 in _uly_ranges], dim=1).contiguous()
          _tb = _step_tembs[i]
          _gm = _step_grp_mods[i]
          for _bi, _blk in enumerate(transformer.transformer_blocks):
            _t_in = _gm[_bi // _grp_sz] if (_gm is not None and _bi % _grp_sz == 0) else _tb
            if kv_mask is not None:
              _x = _blk(_x, _t_in, adaln_indices_pad, rotary_emb_in, attention_mask=kv_mask)
            else:
              _x = _blk(_x, _t_in, adaln_indices_pad, rotary_emb_in)
          if isinstance(_x, list):
            _x = torch.cat(_x, dim=1)
          _po = transformer.pdd_proj_out[i]
          _po_dt = next(_po.parameters()).dtype
          if _use_uly:
            _xn = transformer.norm_out(_x, _tb, _uly_ts_loc)
            _v_loc = _po(_xn.to(_po_dt))
            _v_all = all_gather(_v_loc, dim=0)
            if len(_uly_lcuts) == 2:
              _v_full = _v_all.reshape(1, seq_pad, -1)
            else:
              _v_full = torch.cat([
                  _v_all[:, _uly_lcuts[_si]:_uly_lcuts[_si + 1], :].reshape(
                      1, _uly_gcuts[_si + 1] - _uly_gcuts[_si], -1
                  )
                  for _si in range(len(_uly_lcuts) - 1)
              ], dim=1)
            dv = _v_full[:, _n_txt:seq] if _contig_ti else _v_full.index_select(1, image_indices)
          elif _shell_tail is not None:
            dv = _shell_tail(
                _x, _tb, timestep_indices, _po.weight.detach(),
                _po.bias.detach() if _po.bias is not None else None,
            )
          else:
            _xn = transformer.norm_out(_x[:, :seq] if seq_pad > seq else _x, _tb, timestep_indices)
            _xi = _xn[:, _n_txt:seq] if _contig_ti else _xn.index_select(1, image_indices)
            dv = _po(_xi.to(_po_dt))
          rows[:, n_ref:] = rows[:, n_ref:].float() + dt_scalars[i] * dv[:, n_ref:].float()
      else:
        for i in range(args.steps):
          dv = transformer(
              hidden_states=rows,
              encoder_hidden_states=prompt_embeds,
              timestep=t_vecs[i],
              timestep_indices=timestep_indices,
              token_tags=token_tags,
              position_ids=position_ids,
              image_indices=image_indices,
              text_indices=text_indices,
              pdd_step_index=i,
              return_dict=False,
          )[0]
          rows[:, n_ref:] = rows[:, n_ref:].float() + dt_scalars[i] * dv[:, n_ref:].float()
      gen_rows = rows[:, n_ref:] if n_ref else rows
      z_4d = (
          gen_rows.reshape(1, latent_h // 2, latent_w // 2, 24, 2, 2)
          .permute(0, 3, 1, 4, 2, 5)
          .reshape(1, 24, latent_h, latent_w)
      )
      z_4d = (z_4d.float() * lat_std + lat_mean).to(dtype)
    torch.accelerator.synchronize()
    t_den = time.perf_counter() - t_den0

    t_dec0 = time.perf_counter()
    u8_host = sharded_decode_2d(z_4d)
    t_dec = time.perf_counter() - t_dec0
    t_pipe = time.perf_counter() - t_pipe0
    t_total = time.perf_counter() - t_run
    say(
        f"run {run_idx}: e2e {t_total:.3f}s | pipeline (warm cond) {t_pipe:.3f}s "
        f"[text_encoder {t_te:.3f}s  prepare {t_prep:.3f}s  denoise {t_den:.3f}s  vae_decode {t_dec:.3f}s]",
        flush=True,
    )
    if prof_ctx is not None:
      prof_ctx.__exit__(None, None, None)
    if world > 1:
      # The ranks finish a request at different times when one of them is
      # still compiling (the first request): rank 3 entered the next one
      # 0.84 s after rank 6, and the first collective made every rank wait
      # for it, which showed up as the next request's text encoding. Meet
      # here so each request starts together.
      if tp_size > 1:
        all_reduce(torch.zeros(1, device=device))
      if dp_size > 1:
        dp_all_reduce(torch.zeros(1, device=device))
      torch.accelerator.synchronize()

  if rank == 0 and u8_host is not None:
    os.makedirs(args.out, exist_ok=True)
    pil_img = Image.fromarray(u8_host)
    if (out_w, out_h) != (gen_w, gen_h):
      pil_img = VaeImageProcessor().resize(pil_img, height=out_h, width=out_w)
    out_path = os.path.join(args.out, f"{args.tag}.png")
    pil_img.save(out_path)
    np.save(os.path.join(args.out, f"{args.tag}.npy"), np.asarray(pil_img))
    say(f"wrote {out_path} ({pil_img.size[0]}x{pil_img.size[1]})", flush=True)
  if world > 1:
    from . import tt_common
    tt_common.finalize_tpu_dist()


if __name__ == "__main__":
  main()
