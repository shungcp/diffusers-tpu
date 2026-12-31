"""CPU unit tests for DT_TT_FP8_JAX_OP defaults and AOT cache salting."""
import os
import unittest
from unittest import mock

import torch
import torch.nn as nn

from diffusers_tpu.backends import aot_dit, tt_common
from diffusers_tpu.models.moss_image.torch_dit import FastLinear as MossLinear
from diffusers_tpu.models.omnivae.torch_dit import FastLinear as OmniLinear


class Fp8JaxOpTest(unittest.TestCase):

  def test_use_fp8_jax_op_default_and_override(self):
    with mock.patch.dict(os.environ, {}, clear=False):
      os.environ.pop("DT_TT_FP8_JAX_OP", None)
      self.assertTrue(tt_common.use_fp8_jax_op())
      os.environ["DT_TT_FP8_JAX_OP"] = "1"
      self.assertTrue(tt_common.use_fp8_jax_op())
      os.environ["DT_TT_FP8_JAX_OP"] = "0"
      self.assertFalse(tt_common.use_fp8_jax_op())
      os.environ["DT_TT_FP8_JAX_OP"] = ""
      self.assertFalse(tt_common.use_fp8_jax_op())

  def test_ensure_noop_without_tpu_pallas_and_cpu_forwards(self):
    if getattr(getattr(torch, "tpu", None), "pallas", None) is not None:
      self.skipTest("requires CPU-only torch without torch.tpu.pallas")
    with mock.patch.dict(os.environ, {}, clear=False):
      os.environ.pop("DT_TT_FP8_JAX_OP", None)
      self.assertIsNone(tt_common.ensure_fp8_linear_ops())

      torch.manual_seed(0)
      k, n = 32, 48
      w = (torch.randn(n, k) * 0.05).to(torch.bfloat16)
      b = (torch.randn(n) * 0.01).to(torch.bfloat16)
      x = (torch.randn(2, 8, k) * 0.2).to(torch.bfloat16)

      lin = nn.Linear(k, n, bias=True, dtype=torch.bfloat16)
      with torch.no_grad():
        lin.weight.copy_(w)
        lin.bias.copy_(b)
      m_tt = tt_common.TpuFastLinear(lin, fp8=True, fp8_mode="w8a8")
      m_moss = MossLinear(w, b, fp8=True)
      m_omni = OmniLinear(k, n, bias=True, dtype=torch.bfloat16, fp8=False)
      with torch.no_grad():
        m_omni.weight_t.copy_(w.t().contiguous())
        m_omni.bias.copy_(b)
      m_omni.quantize_to_fp8_()
      _ = OmniLinear(k, n, bias=False, dtype=torch.bfloat16, fp8=True)

      self.assertIsNone(tt_common.get_fp8_linear_ops())
      for mod in (m_tt, m_moss, m_omni):
        y = mod(x)
        self.assertEqual(tuple(y.shape), (2, 8, n))
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertFalse(torch.isnan(y).any().item())

      y_f32 = m_omni(x.float())
      self.assertEqual(y_f32.dtype, torch.float32)

  def test_persist_salt_tracks_env_and_model_torch_dit(self):
    orig_salt = aot_dit._SALT
    real_open = open
    opened = []

    def spy_open(path, *args, **kwargs):
      opened.append(os.path.normpath(str(path)))
      return real_open(path, *args, **kwargs)

    try:
      with mock.patch.dict(os.environ, {"DT_TT_FP8_JAX_OP": "1"}, clear=False):
        aot_dit._SALT = None
        with mock.patch("builtins.open", side_effect=spy_open):
          s1 = aot_dit._persist_salt()
      with mock.patch.dict(os.environ, {"DT_TT_FP8_JAX_OP": "0"}, clear=False):
        aot_dit._SALT = None
        s0 = aot_dit._persist_salt()
      self.assertNotEqual(s1, s0)
      self.assertTrue(any(p.endswith(os.path.join("models", "moss_image", "torch_dit.py")) for p in opened))
      self.assertTrue(any(p.endswith(os.path.join("models", "omnivae", "torch_dit.py")) for p in opened))
    finally:
      aot_dit._SALT = orig_salt


if __name__ == "__main__":
  unittest.main()
