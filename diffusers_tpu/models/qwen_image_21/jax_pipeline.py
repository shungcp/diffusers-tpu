"""Qwen-Image-2.1 end to end in native JAX.

Ties together ``jax_dit.py`` (the 7.12B DiT) and
``jax_vae.py`` (the decoder), adds the flow-match schedule and
the latent bookkeeping, and writes a PNG.

    PYTHONPATH=src python jax_pipeline.py \\
        --prompt "..." --output out.png

The text encoder is the one piece still on the host: ``--text-encoder host``
runs Qwen3-VL through PyTorch and hands the hidden states over. Everything
downstream of that -- which is all of the per-step compute -- is JAX.

What the text encoder has to hand over is more particular than it looks, and
three details decide whether the image is right:

* The hidden states are the **last decoder layer's output before the final
  RMSNorm**, not ``last_hidden_state``. transformers 5.x ties that entry to
  the normalised output, so upstream neutralises the norm with a forward hook
  for the duration of the call, and so does this file. Skipping it costs
  about a third of the signal, and it shows up first in rendered text.
* The leading system-role tokens are dropped, by a count derived from the
  tokenised system message rather than hardcoded.
* ``image_pad_mask`` marks which of the remaining positions are image slots.
  The DiT expands each of those four-fold and drops the latents in, so it is
  what ties the two sequences together.

The schedule is transcribed rather than imported: ``sigmas`` are
``linspace(1, 1/steps, steps)`` put through an exponential shift whose ``mu``
depends on the image's token count, then stretched so the last one lands on
``shift_terminal``. It agrees with ``FlowMatchEulerDiscreteScheduler`` to
8e-8, checked with ``--check-schedule``.
"""

import argparse
import glob
import math
import os
import time

import numpy as np

from . import jax_dit as dit
from . import jax_vae as vae

VAE_SCALE_FACTOR = 16  # scale_factor_spatial from the VAE config


def calculate_dimensions(target_area, ratio):
  """The condition image's working size: the target area at its aspect, to 32."""
  width = math.sqrt(target_area * ratio)
  height = width / ratio
  return round(width / 32) * 32, round(height / 32) * 32


MODEL_ID = "Qwen/Qwen-Image-2.1"


def find_snapshot(model_id=MODEL_ID):
  """The local snapshot directory, downloading only what is missing.

  Goes through `huggingface_hub` rather than globbing a cache path, so it
  honours `HF_HOME` / `HF_HUB_CACHE` and works on a machine that has never
  seen this model.
  """
  if os.path.isdir(model_id):
    return model_id
  from huggingface_hub import snapshot_download

  return snapshot_download(model_id)


# --------------------------------------------------------------------------
# schedule
# --------------------------------------------------------------------------


def flow_match_sigmas(num_steps, image_seq_len, base_image_seq_len=256,
                      max_image_seq_len=8192, base_shift=0.5, max_shift=0.9,
                      shift_terminal=0.02):
  """The sigma schedule, as numpy. Defaults are the shipped scheduler config.

  Returns `num_steps + 1` values, the last one zero, so a step reads
  `sigmas[i]` and `sigmas[i + 1]`.
  """
  sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps, dtype=np.float64)
  slope = (max_shift - base_shift) / (max_image_seq_len - base_image_seq_len)
  mu = image_seq_len * slope + base_shift - slope * base_image_seq_len
  sigmas = np.exp(mu) / (np.exp(mu) + (1.0 / sigmas - 1.0))
  if shift_terminal is not None:
    one_minus = 1.0 - sigmas
    sigmas = 1.0 - one_minus / (one_minus[-1] / (1.0 - shift_terminal))
  return np.concatenate([sigmas, [0.0]]).astype(np.float32)


# --------------------------------------------------------------------------
# text encoding, still on the host
# --------------------------------------------------------------------------


_SYS_PROMPT = "Comprehend and analyze the provided prompt."
_TEMPLATE_T2I = (
    f"<|im_start|>system\n{_SYS_PROMPT}<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n")
_TEMPLATE_TI2I = (
    f"<|im_start|>system\n{_SYS_PROMPT}<|im_end|>\n"
    "<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>{}"
    "<|im_end|>\n<|im_start|>assistant\n")


_PROCESSOR_CACHE = {}


def _get_processor(snapshot):
  """Cached: building it costs over a second, which swamps a short prompt."""
  from transformers import AutoProcessor

  if snapshot not in _PROCESSOR_CACHE:
    _PROCESSOR_CACHE[snapshot] = AutoProcessor.from_pretrained(
        os.path.join(snapshot, "processor"))
  return _PROCESSOR_CACHE[snapshot]


def _tokenize(snapshot, prompts, images=None):
  """Build the template, tokenize, and work out how much to drop.

  Shared by both text-encoder backends so they cannot drift apart.
  """
  processor = _get_processor(snapshot)
  sys_message = [{"role": "system",
                  "content": [{"type": "text", "text": _SYS_PROMPT}]}]
  drop_idx = len(processor.apply_chat_template(
      sys_message, tokenize=True, return_dict=False)[0])
  img_token_id = processor.tokenizer.encode("<|image_pad|>")[0]

  prompts = [p if p else " " for p in prompts]
  if images is None:
    texts = [_TEMPLATE_T2I.format(p) for p in prompts]
    extra = {}
  else:
    texts = [_TEMPLATE_TI2I.format(p) for p in prompts]
    extra = {"images": [img for _ in prompts for img in images]}
  inputs = processor(text=texts, padding=True, padding_side="left",
                     return_tensors="pt", **extra)
  return inputs, drop_idx, img_token_id


def _postprocess(hidden, input_ids, attention_mask, drop_idx, img_token_id):
  """Strip padding and the system prefix, then re-pad to a rectangle.

  `hidden` is `(batch, seq, dim)` numpy. Returns the three arrays the DiT
  takes: the embeddings, which of their positions are real, and which are
  image slots.
  """
  keep = [np.flatnonzero(row)[drop_idx:] for row in attention_mask]
  max_len = max(len(k) for k in keep)
  embeds = np.zeros((len(keep), max_len, hidden.shape[-1]), hidden.dtype)
  mask = np.zeros((len(keep), max_len), bool)
  pad = np.zeros((len(keep), max_len), bool)
  for i, index in enumerate(keep):
    embeds[i, :len(index)] = hidden[i, index]
    mask[i, :len(index)] = True
    pad[i, :len(index)] = input_ids[i, index] == img_token_id
  return embeds, mask, pad


def encode_prompt_host(snapshot, prompts, images=None, dtype=None):
  """Qwen3-VL through PyTorch. The reference the JAX one is checked against."""
  import torch
  from transformers import Qwen3VLForConditionalGeneration

  dtype = dtype or torch.bfloat16
  inputs, drop_idx, img_token_id = _tokenize(snapshot, prompts, images)
  text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
      os.path.join(snapshot, "text_encoder"), dtype=dtype).eval()

  forward = {"input_ids": inputs.input_ids,
             "attention_mask": inputs.attention_mask,
             "output_hidden_states": True}
  for key in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
    if getattr(inputs, key, None) is not None:
      forward[key] = getattr(inputs, key)

  # Replace the final RMSNorm with the identity for this call: the DiT was
  # trained on the last decoder layer's *unnormalised* output.
  model = getattr(text_encoder.model, "language_model", text_encoder.model)
  handle = model.norm.register_forward_hook(lambda m, args, out: args[0])
  try:
    with torch.no_grad():
      hidden = text_encoder(**forward).hidden_states[-1].float().numpy()
  finally:
    handle.remove()
  return _postprocess(hidden, inputs.input_ids.numpy(),
                      inputs.attention_mask.numpy().astype(bool),
                      drop_idx, img_token_id)


_TEXT_JIT = None


def _text_forward(model, input_ids, cos, sin, inputs_embeds=None,
                  deepstack=None, visual_positions=None):
  """Compiled per sequence length; prompts of one length reuse the program.

  The jitted wrapper is built once and kept -- `nnx.jit` returns a fresh
  callable with a fresh cache each time it is called, so building it inside
  this function recompiles on every prompt and is slower than not jitting.
  """
  global _TEXT_JIT
  if _TEXT_JIT is None:
    from flax import nnx
    _TEXT_JIT = nnx.jit(
        lambda m, i, c, s, e, d, v: m(i, c, s, None, e, d, v),
        static_argnums=())
  return _TEXT_JIT(model, input_ids, cos, sin, inputs_embeds, deepstack,
                   visual_positions)


def load_text_encoder(snapshot, dtype="bfloat16", mesh=None):
  """Build and fill Qwen3-VL's language stack. Keep it resident across calls."""
  import jax.numpy as jnp
  from flax import nnx

  from ..qwen3_vl import jax_text as text

  model = text._build_modules()(**text.DEFAULTS, dtype=getattr(jnp, dtype),
                                rngs=nnx.Rngs(0))
  text.load_text_model(model, os.path.join(snapshot, "text_encoder"),
                       mesh=mesh, spec_fn=text.param_spec if mesh else None)
  return model


def _put_replicated(arr, mesh, target_dtype=None):
  """Place a host or JAX array replicated across ``mesh`` safely on multi-host."""
  import jax
  import jax.numpy as jnp
  from jax.sharding import NamedSharding, PartitionSpec
  from ...distributed import make_global_array

  if mesh is None:
    return jnp.asarray(arr, target_dtype) if target_dtype is not None else jnp.asarray(arr)
  rep = NamedSharding(mesh, PartitionSpec())
  if isinstance(arr, jax.Array):
    out = make_global_array(arr, rep)
    if target_dtype is not None and out.dtype != target_dtype:
      out = out.astype(target_dtype)
    return out
  np_arr = np.asarray(arr, dtype=jnp.dtype(target_dtype)) if target_dtype is not None else np.asarray(arr)
  return make_global_array(np_arr, rep)


def load_vision_encoder(snapshot, dtype="bfloat16", mesh=None):
  """Qwen3-VL's vision tower. Small enough (0.5B) to leave replicated."""
  import jax.numpy as jnp
  from flax import nnx

  from ..qwen3_vl import jax_vision as vision

  model = vision._build_modules()(**vision.DEFAULTS, dtype=getattr(jnp, dtype),
                                  rngs=nnx.Rngs(0))
  vision.load_vision_model(model, os.path.join(snapshot, "text_encoder"))
  if mesh is not None:
    from jax.sharding import NamedSharding, PartitionSpec
    from ...distributed import device_put_global

    nnx.update(model, device_put_global(nnx.state(model), NamedSharding(mesh, PartitionSpec())))
  return model


def _multimodal_position_ids(snapshot, inputs):
  """The three mRoPE axes for a sequence that contains an image.

  Borrowed from transformers rather than transcribed: it is pure index
  arithmetic over the token types and the patch grid, it runs once per shape
  on the host, and the model it hangs off is instantiated on the meta device
  so no weights exist.
  """
  import torch
  from transformers import AutoConfig, Qwen3VLModel

  config = AutoConfig.from_pretrained(os.path.join(snapshot, "text_encoder"))
  with torch.device("meta"):
    shim = Qwen3VLModel(config)
  shim.rope_deltas = None
  position_ids, _ = shim.get_rope_index(
      inputs.input_ids, image_grid_thw=inputs.image_grid_thw,
      attention_mask=inputs.attention_mask,
      mm_token_type_ids=getattr(inputs, "mm_token_type_ids", None))
  return position_ids[:, 0].numpy()          # (3, seq)


def encode_prompt_jax(snapshot, prompts, images=None, dtype="bfloat16",
                      mesh=None, model=None, vision_model=None):
  """Qwen3-VL natively. With `images`, the vision tower runs too."""
  import jax.numpy as jnp
  from flax import nnx

  from ...distributed import to_host_numpy
  from ..qwen3_vl import jax_text as text
  from ..qwen3_vl import jax_vision as vision

  inputs, drop_idx, img_token_id = _tokenize(snapshot, prompts, images)
  input_ids = inputs.input_ids.numpy()
  attention_mask = inputs.attention_mask.numpy().astype(bool)
  if not attention_mask.all():
    raise NotImplementedError(
        "left-padded batches need a key mask through the decoder; encode "
        "prompts one at a time until that is wired up")

  if model is None:
    model = load_text_encoder(snapshot, dtype, mesh)

  seq = input_ids.shape[1]
  inputs_embeds = None
  deepstack = None
  visual_positions = None
  input_ids_dev = _put_replicated(input_ids, mesh)

  if images is None:
    positions = np.tile(np.arange(seq), (3, 1))  # text-only: all axes agree
  else:
    if vision_model is None:
      vision_model = load_vision_encoder(snapshot, dtype, mesh=mesh)
    grid = inputs.image_grid_thw.numpy()
    vmeta = vision.vision_metadata(grid)
    vcos, vsin = vision.vision_rope(vmeta["position_ids"])
    merged, deepstack = vision_model(
        _put_replicated(inputs.pixel_values.numpy(), mesh, getattr(jnp, dtype)),
        {"interp_indices": _put_replicated(vmeta["interp_indices"], mesh),
         "interp_weights": _put_replicated(vmeta["interp_weights"], mesh)},
        _put_replicated(vcos, mesh), _put_replicated(vsin, mesh))
    # Drop the merged tokens into the image-pad slots of the text stream.
    visual_positions = _put_replicated(
        np.flatnonzero(input_ids[0] == img_token_id), mesh)
    embeds = model.embed_tokens[...][input_ids_dev]
    inputs_embeds = embeds.at[:, visual_positions].set(
        merged.astype(embeds.dtype))
    positions = _multimodal_position_ids(snapshot, inputs)

  cos, sin = text.mrope_cos_sin(positions, text.DEFAULTS["head_dim"],
                                text.DEFAULTS["rope_theta"],
                                text.DEFAULTS["mrope_section"])
  hidden = to_host_numpy(_text_forward(
      model, input_ids_dev, _put_replicated(cos, mesh), _put_replicated(sin, mesh),
      inputs_embeds, deepstack, visual_positions)).astype(np.float32)
  return _postprocess(hidden, input_ids, attention_mask, drop_idx,
                      img_token_id)


# --------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------


def generate(prompt, height=1024, width=1024, num_inference_steps=20, seed=42,
             snapshot=None, dtype="bfloat16", embeds_cache=None, mesh=None,
             runs=1, text_encoder="jax", image=None, output_resolution=1024,
             kv_cache=True, vae_dtype_name="bfloat16",
             fp8=False, qk_fp8=False, fixed_m=False):
  """One image, start to finish. Returns uint8 RGB `(height, width, 3)`.

  With `image`, the condition image is resized to `output_resolution`'s area
  at its own aspect ratio, encoded by the VAE, and its latents are prepended
  to the noise -- the DiT sees one joint sequence with the condition image's
  tokens ahead of the target's.
  """
  # Importing Pallas registers new JAX config options, which changes the
  # tracing context: anything traced before the import misses the cache on
  # its next call. The splash kernel is first imported inside the first DiT
  # trace, so without this every program compiled twice (run 0 and run 1).
  import jax.experimental.pallas.tpu  # noqa: F401
  import jax
  import jax.numpy as jnp
  import torch
  from flax import nnx
  from ...distributed import (
      device_put_global,
      is_main_process,
      make_2d_host_mesh,
      to_host_numpy,
  )

  snapshot = snapshot or find_snapshot()
  jnp_dtype = getattr(jnp, dtype)
  encoder = None

  chips = jax.device_count()
  if mesh is None and chips > 1:
    if chips > 8 and chips % 8 == 0:
      # Multi-host v7x-16 (2 hosts x 8 cores): keep "tensor"=8 100% intra-host
      # so Qwen3-VL (8 KV heads) and DiT Ulysses/TP stay intra-host.
      mesh = make_2d_host_mesh(chips // 8, ("cfg", "tensor"))
    else:
      mesh = jax.make_mesh((chips,), ("tensor",),
                           axis_types=(jax.sharding.AxisType.Auto,))
  dit.ATTN_MESH = mesh
  if qk_fp8:
    dit.SPLASH_QK_FP8 = True
  if fixed_m:
    dit.SPLASH_FIXED_M = True

  # --- condition image ---------------------------------------------------
  condition = None
  if image is not None:
    from diffusers.image_processor import VaeImageProcessor

    processor = VaeImageProcessor(vae_scale_factor=VAE_SCALE_FACTOR * 2)
    cond_w, cond_h = calculate_dimensions(output_resolution**2,
                                          image.size[0] / image.size[1])
    rgba = image.convert("RGBA")
    # The vision encoder reads the resized RGB; the VAE reads all four
    # channels of the same pixels.
    condition = {
        "vision": processor.resize(rgba, width=cond_w, height=cond_h),
        "pixels": processor.preprocess(rgba, width=cond_w, height=cond_h),
        "size": (cond_w, cond_h),
    }
    height = height or cond_h
    width = width or cond_w

  # --- text --------------------------------------------------------------
  if embeds_cache and os.path.exists(embeds_cache):
    cached = np.load(embeds_cache)
    embeds, embeds_mask, pad_mask = (cached["embeds"], cached["mask"],
                                     cached["pad"])
    if is_main_process():
      print(f"text embeddings from {embeds_cache}")
  else:
    t0 = time.perf_counter()
    images = [condition["vision"]] if condition else None
    if text_encoder == "jax":
      encoder = load_text_encoder(snapshot, dtype, mesh)
      embeds, embeds_mask, pad_mask = encode_prompt_jax(
          snapshot, [prompt], images=images, dtype=dtype, mesh=mesh,
          model=encoder)
    else:
      embeds, embeds_mask, pad_mask = encode_prompt_host(snapshot, [prompt],
                                                         images=images)
    if is_main_process():
      print(f"text encoded ({text_encoder}) in {time.perf_counter() - t0:.1f}s")
    if embeds_cache and is_main_process():
      np.savez(embeds_cache, embeds=embeds, mask=embeds_mask, pad=pad_mask)

  # --- latents, seeded the way diffusers seeds them ----------------------
  latent_h = 2 * (height // (VAE_SCALE_FACTOR * 2))
  latent_w = 2 * (width // (VAE_SCALE_FACTOR * 2))
  # `randn_tensor` draws in the pipeline's working dtype, not fp32, and a
  # bfloat16 draw consumes the generator differently -- get this wrong and
  # the image is still good, just a different one, which is the hardest kind
  # of difference to notice.
  generator = torch.Generator("cpu").manual_seed(seed)
  noise = torch.randn((1, 1, 64, latent_h, latent_w), generator=generator,
                      dtype=getattr(torch, dtype))
  # `_pack_latents`: 2.1 consumes latents unpatched, so this is a flatten.
  latents = _put_replicated(
      noise.view(1, 64, latent_h * latent_w).transpose(1, 2).float().numpy(),
      mesh, jnp_dtype)

  img_shapes = ([] if condition is None else
                [(1, condition["size"][1] // VAE_SCALE_FACTOR,
                  condition["size"][0] // VAE_SCALE_FACTOR)])
  img_shapes.append((1, latent_h, latent_w))
  target_slots = latents.shape[1] // 4
  img_mask = np.concatenate(
      [pad_mask, np.ones((pad_mask.shape[0], target_slots), bool)], axis=1)
  meta = dit.to_device(dit.build_metadata(img_mask, img_shapes, embeds_mask),
                       mesh=mesh)

  sigmas = flow_match_sigmas(num_inference_steps, latents.shape[1])

  # --- models ------------------------------------------------------------
  _, Transformer = dit._build_modules()
  Decoder, Encoder = vae._build_modules()
  t0 = time.perf_counter()
  model = Transformer(dtype=jnp_dtype, rngs=nnx.Rngs(0))
  dit.load_transformer(model, os.path.join(snapshot, "transformer"), mesh=mesh)
  if fp8:
    dit.quantize_fp8_blocks(model, mesh=mesh)
    if is_main_process():
      print("  [fp8] quantized 32 DiT blocks to E4M3 W8A8", flush=True)
  # fp32 here was written down as costing nothing. It costs 13.3 s of a
  # 13.4 s request: measured at 1024x1024 on v6e-8, the DiT is 0.075 s a
  # step and the decode is the rest. TPU runs fp32 convolution at a
  # fraction of the bf16 rate, and this decoder is all convolution.
  # bf16 is the default; `--vae-dtype float32` is still there for anyone
  # who sees banding in flat regions and would rather pay for it.
  vae_dtype = jnp.float32 if vae_dtype_name == "float32" else jnp.bfloat16
  decoder = Decoder(**vae.DEFAULTS, dtype=vae_dtype, rngs=nnx.Rngs(0))
  vae.load_decoder(decoder, os.path.join(snapshot, "vae"))
  if mesh is not None:
    # Commit the decoder's weights to the mesh (replicated) up front. Left
    # uncommitted, the first `nnx.jit` call writes them back mesh-sharded and
    # the second request recompiles the whole decode (~11 s).
    from jax.sharding import NamedSharding, PartitionSpec
    _dstate = nnx.state(decoder)
    nnx.update(decoder, device_put_global(_dstate, NamedSharding(mesh, PartitionSpec())))
  if is_main_process():
    print(f"weights on {chips} chip(s) in {time.perf_counter() - t0:.1f}s")

  prompt_embeds = _put_replicated(embeds, mesh, jnp_dtype)

  condition_latents = None
  if condition is not None:
    import json as _json
    with open(os.path.join(snapshot, "vae", "config.json")) as handle:
      cfg = _json.load(handle)
    vae_encoder = Encoder(**vae.ENCODER_DEFAULTS, dtype=jnp.float32,
                          rngs=nnx.Rngs(0))
    vae.load_encoder(vae_encoder, os.path.join(snapshot, "vae"))
    if mesh is not None:
      from jax.sharding import NamedSharding, PartitionSpec
      nnx.update(vae_encoder,
                 device_put_global(nnx.state(vae_encoder), NamedSharding(mesh, PartitionSpec())))
    pixels = _put_replicated(
        np.transpose(condition["pixels"].numpy(), (0, 2, 3, 1)), mesh, jnp.float32)
    encoded = vae.encode_image(vae_encoder, pixels, cfg["latents_mean"],
                               cfg["latents_std"])
    condition_latents = jnp.transpose(
        encoded.reshape(1, 64, -1), (0, 2, 1)).astype(jnp_dtype)
    if is_main_process():
      print(f"condition image {condition['size']} -> "
            f"{condition_latents.shape[1]} latent tokens")

  def _joint(latents):
    return latents if condition_latents is None else jnp.concatenate(
        [condition_latents, latents], axis=1)

  @nnx.jit
  def denoise(model, latents, embeds, timestep):
    target = latents.shape[1]
    return model(_joint(latents), embeds, timestep, meta)[:, -target:]

  @nnx.jit
  def denoise_extract(model, latents, embeds, timestep):
    target = latents.shape[1]
    out, caches = model(_joint(latents), embeds, timestep, meta, extract=True)
    return out[:, -target:], caches

  @nnx.jit
  def denoise_cached(model, latents, embeds, timestep, caches):
    # The cached program returns the target rows only, which is already the
    # slice the scheduler wants.
    return model(_joint(latents), embeds, timestep, meta, kv_cache=caches)

  @nnx.jit
  def denoise_scan(model, latents, embeds, steps, caches):
    """Every remaining step inside one program.

    Worth about 4%: the gaps between twenty separate launches, not the
    dispatch itself, which is already asynchronous. `steps` is the stacked
    `(sigma, sigma_next)` pairs.
    """
    def body(x, pair):
      sigma, sigma_next = pair
      if caches is None:
        pred = model(_joint(x), embeds, sigma[None], meta)[:, -x.shape[1]:]
      else:
        pred = model(_joint(x), embeds, sigma[None], meta, kv_cache=caches)
      return x + (sigma_next - sigma) * pred, None

    out, _ = jax.lax.scan(body, latents, steps)
    return out

  import json
  with open(os.path.join(snapshot, "vae", "config.json")) as handle:
    vae_config = json.load(handle)

  @nnx.jit
  def decode(decoder, latents):
    unpacked = jnp.transpose(latents, (0, 2, 1)).reshape(
        1, 64, latent_h, latent_w).astype(jnp.float32)
    return vae.decode_latents(decoder, unpacked, vae_config["latents_mean"],
                              vae_config["latents_std"])

  sigma0_dev = _put_replicated(np.asarray([sigmas[0]], np.float32), mesh)
  first_step = 1 if kv_cache else 0
  pairs_np = np.stack([
      np.asarray(sigmas[first_step:num_inference_steps], np.float32),
      np.asarray(sigmas[first_step + 1:num_inference_steps + 1], np.float32),
  ], axis=1)
  pairs_dev = _put_replicated(pairs_np, mesh)

  for run in range(runs):
    t_text = 0.0
    if encoder is not None:
      t0 = time.perf_counter()
      encode_prompt_jax(snapshot, [prompt], dtype=dtype, mesh=mesh,
                        model=encoder)
      t_text = time.perf_counter() - t0
    t0 = time.perf_counter()
    x = latents
    caches = None
    if kv_cache:
      # Step 0 fills the cache and cannot be part of the scan.
      noise_pred, caches = denoise_extract(
          model, x, prompt_embeds, sigma0_dev)
      x = x + (sigmas[1] - sigmas[0]) * noise_pred
    _prof = os.environ.get("DT_PROFILE_DIR") if (run == runs - 1 and is_main_process()) else None
    if _prof:
      jax.profiler.start_trace(_prof)
    x = denoise_scan(model, x, prompt_embeds, pairs_dev, caches)
    x = jax.block_until_ready(x)
    if _prof:
      jax.profiler.stop_trace()
    t_steps = time.perf_counter() - t0
    t0 = time.perf_counter()
    pixels = to_host_numpy(jax.block_until_ready(decode(decoder, x)))
    t_decode = time.perf_counter() - t0
    tag = " (includes compilation)" if run == 0 else ""
    if is_main_process():
      print(f"run {run}: text {t_text:.2f}s + {num_inference_steps} steps "
            f"{t_steps:.2f}s + decode {t_decode:.2f}s = "
            f"{t_text + t_steps + t_decode:.2f}s{tag}", flush=True)

  rgb = ((pixels[0, :, :, :3] + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
  return rgb


def main():
  from ...distributed import init_jax_distributed, is_main_process, sync_global_devices

  init_jax_distributed()

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--prompt", type=str, required=False)
  parser.add_argument("--image", type=str, default=None,
                      help="condition image; omit for text-to-image")
  parser.add_argument("--height", type=int, default=1024)
  parser.add_argument("--width", type=int, default=1024)
  parser.add_argument("--num_inference_steps", type=int, default=20)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--output", type=str, default="qwen_image_21_jax.png")
  parser.add_argument("--dtype", type=str, default="bfloat16")
  parser.add_argument(
      "--vae-dtype", choices=("bfloat16", "float32"), default="bfloat16",
      help="The decoder's compute dtype. fp32 was the default and cost "
      "13.3 s of a 13.4 s request at 1024x1024.")
  parser.add_argument("--embeds-cache", type=str, default=None,
                      help="npz to reuse host text embeddings across runs")
  parser.add_argument("--no-kv-cache", action="store_true",
                      help="recompute the prefix every step, for comparison")
  parser.add_argument("--text-encoder", choices=("jax", "host"), default="jax",
                      help="'host' runs Qwen3-VL through PyTorch; needed for "
                           "condition images until the vision tower lands")
  parser.add_argument("--runs", type=int, default=1,
                      help="repeat to measure steady state; run 0 compiles")
  parser.add_argument("--fp8", action="store_true",
                      help="quantize the 32 DiT blocks' linears to E4M3 W8A8 FP8")
  parser.add_argument("--qk-fp8", action="store_true",
                      help="quantize Q/K to E4M3 inside SplashAttention")
  parser.add_argument("--fixed-m", action="store_true",
                      help="use fixed-m SplashAttention (single-pass softmax)")
  parser.add_argument("--check-schedule", action="store_true")
  args = parser.parse_args()

  if args.check_schedule:
    from diffusers import FlowMatchEulerDiscreteScheduler
    snapshot = find_snapshot()
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        os.path.join(snapshot, "scheduler"))
    steps, seq = args.num_inference_steps, 4096
    mine = flow_match_sigmas(steps, seq)
    slope = (0.9 - 0.5) / (8192 - 256)
    mu = seq * slope + 0.5 - slope * 256
    scheduler.set_timesteps(steps, sigmas=np.linspace(1.0, 1.0 / steps, steps),
                            mu=mu)
    ref = scheduler.sigmas.numpy()
    print(f"schedule max|diff| {np.abs(ref - mine).max():.3e}")
    return 0

  if not args.prompt:
    parser.error("--prompt is required")
  from PIL import Image

  condition = Image.open(args.image) if args.image else None
  rgb = generate(args.prompt, args.height, args.width,
                 args.num_inference_steps, args.seed, dtype=args.dtype,
                 embeds_cache=args.embeds_cache, runs=args.runs,
                 text_encoder=args.text_encoder, image=condition,
                 kv_cache=not args.no_kv_cache,
                 vae_dtype_name=args.vae_dtype,
                 fp8=args.fp8, qk_fp8=args.qk_fp8, fixed_m=args.fixed_m)
  if is_main_process():
    Image.fromarray(rgb).save(args.output)
    print(f"wrote {args.output}")
  sync_global_devices("qwen21_jax_done")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
