"""Replacement for diffusers' QwenImage21DupUp3D.forward (the VAE decoder up_block shortcut), bit-identical
as a standalone op.

The diffusers forward (repeat_interleave -> 8-D view/permute -> view -> [:, :, ft-1:]) is a chain of
as_strided views. torch_tpu 0.3.0 lowers that chain to broadcasts with a trailing size-2 dim
(e.g. bf16[1152,128,2,128,2]) that get T(8,128) tiles, i.e. 64x padding: the Qwen-Image-2.1 decoder
program grows from 3.7 to 19.3 GiB temp at 1024^2 and no longer fits at 2048^2. This version builds
each output sub-position with index_select + stack, so no channel repeat and no strided view.

Measured, decoder up_blocks 0-4 compiled as one program on v6e-1 at a 1024^2 decode:
  torch_tpu 0.3.0: 28.35 -> 3.31 GiB, 286 -> 142 ms
  torch_tpu 0.2.0:  3.78 -> 3.58 GiB, 141 -> 152 ms
Qwen-Image-2.1 1024^2 end to end on v6e-8, torch_tpu 0.2.0 (two runs, c980b / c990):
  cold start (run 0) 100.7 / 89.1 -> 76.5 / 77.7 s: the AOT VAE decoder compiles in 33 s instead of 46-55 s
  warm run 1.00-1.01 -> 1.00-1.02 s: VAE decode 0.19 -> 0.20 s
  output is not bit-identical to the diffusers forward (PSNR 60.9 dB): the decoder program fuses differently
On by default for every torch_tpu version: 11-24 s less cold start for about 0.01 s more per image.
DT_QWEN_DUPUP=orig restores the diffusers forward (bit-identical to before this patch on 0.2.0).
Upstream fix for the 0.3.0 blow-up: google-pytorch/torch_tpu#7271 (issue #7269).
"""
import os

import torch


def _src(m, a, i, j, dev):
  fs = m.factor_s
  per = m.factor_t * fs * fs
  o = torch.arange(m.out_channels, device=dev)
  return (o * per + a * fs * fs + i * fs + j) // m.repeats


def dupup_forward(self, x, first_chunk=False):
  b, _, t, h, w = x.shape
  ft, fs = self.factor_t, self.factor_s
  frames = [ft - 1] if first_chunk and t == 1 else list(range(ft))
  subs = [torch.stack([torch.stack([x.index_select(1, _src(self, a, i, j, x.device)) for j in range(fs)], -1)
                       for i in range(fs)], -3) for a in frames]          # each [b, o, t, h, fs, w, fs]
  y = torch.stack(subs, 3).reshape(b, self.out_channels, t * len(frames), h * fs, w * fs)
  return y[:, :, ft - 1:] if first_chunk and t > 1 else y


def wanted():
  return os.environ.get("DT_QWEN_DUPUP", "gather") != "orig"


def install():
  """Patch the class if wanted; returns True when patched."""
  if not wanted():
    return False
  from diffusers.models.autoencoders import autoencoder_kl_qwenimage21 as q
  q.QwenImage21DupUp3D.forward = dupup_forward
  return True
