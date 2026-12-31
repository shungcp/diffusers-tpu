"""CPU unit tests for 3D-weight quantized Q/K/V projection (fp8_qkv_proj_bhsd)."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from diffusers_tpu.kernels.fp8_cast import fp8_qkv_proj_bhsd


class QkvW3dTest(unittest.TestCase):

  def test_int8_matches_plain_dot_general(self):
    rng = np.random.default_rng(7)
    s, k, h, d = 16, 64, 3, 128
    qx = jnp.asarray(rng.integers(-127, 128, size=(s, k), dtype=np.int8))
    w_oi = jnp.asarray(rng.integers(-127, 128, size=(h * d, k), dtype=np.int8))
    ws = jnp.asarray(rng.uniform(1e-4, 1e-2, size=(h * d,)).astype(np.float32))
    xs = jnp.asarray(rng.uniform(1e-4, 5e-2, size=(s,)).astype(np.float32))

    acc = jax.lax.dot_general(
        qx, w_oi, (((1,), (1,)), ((), ())), preferred_element_type=jnp.int32
    ).astype(jnp.float32)

    for w_is_oi in (True, False):
      w = w_oi if w_is_oi else w_oi.T
      for use_xs in (True, False):
        with self.subTest(w_is_oi=w_is_oi, use_xs=use_xs):
          ref_y = acc * (xs[:, None] * ws[None, :]) if use_xs else acc * ws[None, :]
          ref = jnp.swapaxes(ref_y.astype(jnp.bfloat16).reshape(s, h, d), 0, 1)[None]
          got = fp8_qkv_proj_bhsd(
              qx, w, ws if w_is_oi else ws[None, :],
              xs if use_xs else None,
              w_is_oi=w_is_oi, head_dim=d, out_dtype=jnp.bfloat16,
          )
          self.assertEqual(got.shape, (1, h, s, d))
          self.assertEqual(got.dtype, jnp.bfloat16)
          np.testing.assert_array_equal(
              np.asarray(got, dtype=np.float32),
              np.asarray(ref, dtype=np.float32),
          )

  def test_fp8_matches_plain_dot_general(self):
    rng = np.random.default_rng(11)
    s, k, h, d = 16, 64, 2, 128
    qx = jnp.asarray(rng.standard_normal((s, k)).astype(np.float32)).astype(jnp.float8_e4m3fn)
    w_oi = jnp.asarray(rng.standard_normal((h * d, k)).astype(np.float32)).astype(jnp.float8_e4m3fn)
    ws = jnp.asarray(rng.uniform(1e-4, 1e-2, size=(h * d,)).astype(np.float32))
    xs = jnp.asarray(rng.uniform(1e-4, 5e-2, size=(s,)).astype(np.float32))
    acc = jax.lax.dot_general(
        qx, w_oi, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    ref = jnp.swapaxes(
        (acc * (xs[:, None] * ws[None, :])).astype(jnp.bfloat16).reshape(s, h, d),
        0, 1,
    )[None]
    got = fp8_qkv_proj_bhsd(qx, w_oi, ws, xs, w_is_oi=True, head_dim=d)
    np.testing.assert_allclose(
        np.asarray(got, dtype=np.float32),
        np.asarray(ref, dtype=np.float32),
        rtol=1e-2, atol=1e-5,
    )

  def test_invalid_head_dim_raises(self):
    qx = jnp.zeros((8, 32), dtype=jnp.int8)
    w = jnp.zeros((100, 32), dtype=jnp.int8)
    ws = jnp.ones((100,), dtype=jnp.float32)
    with self.assertRaises(ValueError):
      fp8_qkv_proj_bhsd(qx, w, ws, w_is_oi=True, head_dim=128)


if __name__ == "__main__":
  unittest.main()
