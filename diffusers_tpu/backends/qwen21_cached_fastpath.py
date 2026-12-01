"""Sync-free forward for the cached (decode) steps of QwenImage21Transformer2DModel.

diffusers' forward rebuilds the joint text/image token layout on every denoising step: a tensor-repeats
`repeat_interleave`, a boolean-mask scatter, `nonzero` and `int(mask.sum())`. Each of these makes the host wait
for the device, so on the 19 cached steps host dispatch and device compute run back to back instead of
overlapping. The layout only depends on `img_mask`, `img_shapes` and `encoder_hidden_states_mask`, which stay the
same for every step of one generation. A cached step also only keeps the target image's tokens, which are the
last `target_tokens` rows of the image latents.

This keeps, per `kv_cache` object (CFG has a separate cache for the negative prompt), the step-invariant pieces
computed by the first cached call: rotary_emb, modulation_mask and the key-padding mask for the target rows. Later
calls run only img_in on the target latents, the timestep embedding, the 32 blocks and the output head. Any call
whose host-visible inputs differ from the cached ones (another img_mask or encoder mask tensor, other img_shapes,
attention_kwargs, a non-cached mode) goes through the stock forward.

DT_QWEN_CACHED_FASTPATH=0 disables it.
"""
import os

import torch


def _layout(model, img_shapes, img_mask, encoder_hidden_states_mask, device):
  """The step-invariant metadata of a cached step, computed exactly as diffusers' forward does (syncs once)."""
  from diffusers.models.transformers import transformer_qwenimage21 as q

  repeats = torch.where(img_mask, q._IMG_TOKENS_PER_SLOT, 1)[0]
  image_pad_mask = torch.repeat_interleave(img_mask[0], repeats)
  rotary_emb = model.pos_embed(img_shapes[0], image_pad_mask, device=device)
  _, target_token_mask = model.build_token_metadata(image_pad_mask, img_shapes[0])
  joint_key_valid = None
  if encoder_hidden_states_mask is not None:
    batch_size = encoder_hidden_states_mask.shape[0]
    joint_key_valid = torch.ones(batch_size, image_pad_mask.shape[0], dtype=torch.bool, device=device)
    text_positions = (~image_pad_mask).nonzero(as_tuple=True)[0]
    vlm_text_positions = ~img_mask[0][: encoder_hidden_states_mask.shape[1]]
    joint_key_valid[:, text_positions] = encoder_hidden_states_mask.bool()[:, vlm_text_positions]
  prefix_len = int((~target_token_mask).sum())
  target_tokens = image_pad_mask.shape[0] - prefix_len
  return dict(
      img_mask=img_mask,
      enc_mask=encoder_hidden_states_mask,
      img_shapes=[list(map(tuple, s)) for s in img_shapes],
      target_tokens=target_tokens,
      rotary_emb=rotary_emb[prefix_len:],
      modulation_mask=target_token_mask[prefix_len:] if model.config.causal_condition else None,
      attention_mask=None if joint_key_valid is None else joint_key_valid[:, None, None, :],
  )


def install(transformer):
  """Wrap transformer.forward; returns True when installed."""
  if os.environ.get("DT_QWEN_CACHED_FASTPATH", "1") == "0":
    return False
  stock = transformer.forward

  def forward(hidden_states, encoder_hidden_states, timestep, img_shapes, img_mask,
              encoder_hidden_states_mask=None, attention_kwargs=None, kv_cache=None,
              kv_cache_mode=None, return_dict=True):
    if kv_cache_mode == "extract" and kv_cache is not None:
      kv_cache._dt_fast = None  # new generation: recompute the layout on its first cached step
    if kv_cache_mode != "cached" or kv_cache is None or attention_kwargs:
      return stock(hidden_states, encoder_hidden_states, timestep, img_shapes, img_mask,
                   encoder_hidden_states_mask=encoder_hidden_states_mask, attention_kwargs=attention_kwargs,
                   kv_cache=kv_cache, kv_cache_mode=kv_cache_mode, return_dict=return_dict)
    lay = getattr(kv_cache, "_dt_fast", None)
    shapes = [list(map(tuple, s)) for s in img_shapes]
    if (lay is None or lay["img_mask"] is not img_mask or lay["enc_mask"] is not encoder_hidden_states_mask
        or lay["img_shapes"] != shapes):
      lay = kv_cache._dt_fast = _layout(transformer, img_shapes, img_mask, encoder_hidden_states_mask,
                                        hidden_states.device)

    joint = transformer.img_in(hidden_states[:, -lay["target_tokens"]:])
    timestep = timestep.to(joint.dtype)
    if transformer.config.causal_condition:
      timestep = torch.cat([timestep, timestep.new_zeros(1)], dim=0)
    temb = transformer.time_text_embed(timestep, joint)
    modulation = transformer.modulation(temb)
    for index, block in enumerate(transformer.transformer_blocks):
      joint = block(hidden_states=joint, modulation=modulation, rotary_emb=lay["rotary_emb"],
                    attention_mask=lay["attention_mask"], target_token_mask=lay["modulation_mask"],
                    layer_cache=kv_cache.get_layer(index), kv_cache_mode="cached", cache_write_slice=None,
                    segments=None, key_valid=None)
    joint = transformer.norm_out(joint, temb, lay["modulation_mask"])
    output = transformer.proj_out(joint)
    if not return_dict:
      return (output,)
    from diffusers.models.modeling_outputs import Transformer2DModelOutput
    return Transformer2DModelOutput(sample=output)

  transformer.forward = forward
  return True
