"""MiniMax-H3's DiT in native JAX (flax nnx).

`torchax_pipeline.py` traces the diffusers module; this native path writes
the layers out. The model is 33 B at the shipped config -- 50 blocks of
hidden 5376, 56 heads of 128, FFN 14336. Everything computed from tensor
*contents* runs in a host prologue, so the module is jittable with all of
it static.

Running this file checks a small random configuration against diffusers
on CPU:

    JAX_PLATFORMS=cpu python -m diffusers_tpu.models.minimax_h3.jax_dit

Three details of the PyTorch reference that are easy to get wrong:

* **The modulation is not per-sample, it is per `(timestep, modality)`.**
  `adaln_proj` projects one shared `temb` into `6 * hidden * 3` and the
  block indexes the result with `timestep_indices * 3 + token_tags`, so
  text, audio and video rows of the same step read different shift,
  scale and gate. That gather is the reason the block takes
  `adaln_indices` at all.
* **`silu(temb)` runs in float32, the projection in bfloat16.** The
  checkpoint is mixed precision and `time_embedder` is a float32 module.
  Rounding before the activation biases every block identically at every
  step, and that bias accumulates along the trajectory rather than
  cancelling.
* **RoPE rotates only the leading `rotary_dim` channels** and passes the
  rest through. With `rope_freq_dim` 16 over three axes the rotated part
  is 96 of the 128, so a third of every head is untouched.
"""

from __future__ import annotations

import functools
import math
import os

import numpy as np

# The shipped configuration, from the checkpoint's `transformer/config.json`.
CONFIG = dict(
    num_attention_heads=56,
    attention_head_dim=128,
    hidden_size=5376,
    num_layers=50,
    ffn_dim=14336,
    time_embed_dim=2688,
    norm_eps=1e-5,
    qk_norm_eps=1e-5,
)
MODALITY_NUM = 3  # text, audio, video

# The full shipped config, as the checkpoint's `config.json` has it.
CONFIG_FULL = dict(
    num_attention_heads=56, attention_head_dim=128, hidden_size=5376,
    num_layers=50, num_refiner_layers=2, ffn_dim=14336, in_channels=24,
    audio_in_channels=32, patch_size=(1, 2, 2), text_dim=5120, freq_dim=256,
    time_embed_hidden_dim=5376, time_embed_dim=2688, rope_freq_dim=16,
    rope_theta=10000.0, norm_eps=1e-5, qk_norm_eps=1e-5, final_norm_eps=1e-5,
)

IMAGE_CONFIG_FULL = dict(
    CONFIG_FULL,
    audio_in_channels=0,
    num_pdd_heads=6,
)


# Rotate all 128 lanes rather than slicing the leading 96 (see
# `apply_rope_full_lane`). Off by default so the CPU equivalence check
# compares the plain transcription.
FULL_LANE_ROPE = os.environ.get("DT_FULL_LANE_ROPE") == "1"

# Round the packed sequence up to a multiple of this before the block
# stack runs, and hand attention the true length. 0 is off. Linears and
# elementwise ops are row-independent, so padding rows cannot affect real
# ones; attention gets k and v sliced back to the true length. On 4 chips
# padding 57,290 tokens to 57,344 cut a step from 4.94 s to 3.64 s.
PAD_SEQUENCE_TO = int(os.environ.get("DT_PAD_SEQUENCE_TO", "0"))

# Sharding of the residual stream between layers (`DT_STREAM_SHARD`):
#
# * unset -- the SPMD partitioner decides (default, fastest);
# * `seq` -- pin it to `P(None, "tp", None)` across the norms, modulation
#   and gated adds, and gather it whole before attention and the two
#   column-parallel linears (as `install_sequence_parallel` does for
#   torchax);
# * `whole` -- replicate it everywhere.
#
# `seq` is ~6% slower on 8 chips: attention and `ff.proj` both want whole
# rows, so pinning the stream doubles the per-layer all-gather instead of
# removing it.
_STREAM = os.environ.get("DT_STREAM_SHARD", "")


# A hand-written collective matmul for the qkv and first FF projections
# (x rotated around the ring by ppermute, multiplied as it arrives) was no
# faster here (c419: 7.42 s either way) and was removed in the 11-23 cleanup.

def _tp_size():
  """Size of the `tp` axis of the mesh in context (1 without one)."""
  import jax
  return dict(jax.sharding.get_abstract_mesh().shape).get("tp", 1)


def make_h3_mesh(devices=None):
  """Build 1D ``('tp',)`` on ``<= 8`` cores, 2D host-aware ``('dp', 'tp')`` on ``> 8`` cores.

  On v7x-16 (2 hosts x 8 cores = 16 devices), returns ``('dp', 'tp') = (2, 8)``
  so 56 DiT heads, 8 Qwen3-VL KV heads, and 8 Agnes MoE experts shard 100%
  intra-host across ``tp=8``.
  """
  import jax
  from ...distributed import make_2d_host_mesh

  devs = list(jax.devices() if devices is None else devices)
  if len(devs) > 8 and len(devs) % 8 == 0:
    return make_2d_host_mesh(len(devs) // 8, ("dp", "tp"), devices=devs)
  return jax.make_mesh(
      (len(devs),), ("tp",),
      axis_types=(jax.sharding.AxisType.Auto,),
      devices=devs,
  )


def tp_axis_name(mesh) -> str:
  """Return the intra-host TP axis name on 1D ``('tp',)`` or 2D ``('dp', 'tp')`` meshes."""
  if "tp" in mesh.axis_names:
    return "tp"
  return mesh.axis_names[-1]


def tp_axis_size(mesh) -> int:
  """Return the size of the intra-host TP axis (``8`` on v7x-16 ``2x8``)."""
  if mesh is None:
    return 1
  return int(dict(mesh.shape)[tp_axis_name(mesh)])


def tp_attn_specs(mesh, query_shape, self_attention=True):
  """Compute ``(query_spec, kv_spec, output_constraint)`` sharded over intra-host ``tp``."""
  from jax.sharding import PartitionSpec as P

  ax = tp_axis_name(mesh)
  tp = int(dict(mesh.shape)[ax])
  num_heads = query_shape[1]
  if tp <= 1 or num_heads < tp or num_heads % tp != 0:
    return P(), P(), P()
  if self_attention:
    spec = P(None, ax, None, None)
    return spec, spec, P(None, None, ax, None)
  spec = P(None, None, ax, None)
  return spec, P(None, None, None, None), spec


def on_tp_mesh(local_attention, mesh, query, key, value, self_attention=True,
               keep_heads=False, k_norm_max=None):
  """Run a local splash attention kernel sharded over the intra-host ``tp`` axis."""
  import jax
  from jax.experimental.shard_map import shard_map
  from jax.sharding import PartitionSpec as P

  qs, kvs, out_c = tp_attn_specs(mesh, query.shape, self_attention)
  if k_norm_max is not None:
    kn_spec = P(kvs[1]) if len(kvs) > 1 and kvs[1] is not None else P()
    out = shard_map(
        lambda q_, k_, v_, kn_: local_attention(q_, k_, v_, k_norm_max=kn_),
        mesh=mesh,
        in_specs=(qs, kvs, kvs, kn_spec),
        out_specs=qs,
        check_rep=False,
    )(query, key, value, k_norm_max)
  else:
    out = shard_map(
        local_attention,
        mesh=mesh,
        in_specs=(qs, kvs, kvs),
        out_specs=qs,
        check_rep=False,
    )(query, key, value)
  if keep_heads:
    return out
  return jax.lax.with_sharding_constraint(out, out_c)


def _constrain(x, *spec):
  """`with_sharding_constraint`, or the identity when the flag is off."""
  if not _STREAM:
    return x
  import jax
  from jax.sharding import PartitionSpec as P
  if _STREAM == "whole":
    spec = (None,) * len(spec)
  return jax.lax.with_sharding_constraint(x, P(*spec))


def _wsc(x, *spec):
  """Unconditional `with_sharding_constraint` when `tp > 1`."""
  if _tp_size() <= 1:
    return x
  import jax
  from jax.sharding import PartitionSpec as P
  return jax.lax.with_sharding_constraint(x, P(*spec))


def _make_qslabs(padded: int, k: int, align: int = 2048, custom_sizes: str = "",
                 schedule: str = "flat"):
  """Partition `[0, padded)` into `k` slabs aligned to `align`.

  If `custom_sizes` (comma-separated integers summing to `padded`) is provided,
  use those exact slab lengths instead. Otherwise `schedule` selects balanced
  (`flat`), growing (`ramp`, weights `2..k+1`), front-loaded (`front`), or
  shrinking (`taper`) slab widths.
  """
  if custom_sizes:
    parts = [int(x.strip()) for x in custom_sizes.split(",") if x.strip()]
    if sum(parts) == padded and all(p > 0 for p in parts):
      slabs, pos = [], 0
      for sz in parts:
        slabs.append((pos, pos + sz))
        pos += sz
      return tuple(slabs)
  if k <= 1:
    return ((0, padded),)
  if padded % align == 0 and padded // align >= k:
    n_tiles = padded // align
    sched = schedule.strip().lower()
    if sched == "tail8k" and k >= 2 and align <= 8192 and 8192 % align == 0:
      tail_t = min(8192 // align, n_tiles - (k - 1))
      rem_t = n_tiles - tail_t
      q, r = divmod(rem_t, k - 1)
      counts = [q + (1 if i < r else 0) for i in range(k - 1)] + [tail_t]
      slabs, pos = [], 0
      for c in counts:
        slabs.append((pos, pos + c * align))
        pos += c * align
      return tuple(slabs)
    if sched in ("ramp", "front", "taper"):
      if sched == "ramp":
        weights = [i + 2 for i in range(k)]
      elif sched == "front":
        weights = [max(1, k - i) for i in range(k)]
      else:
        weights = [k + 1 - i for i in range(k)]
      wsum = sum(weights)
      counts = [max(1, int(round(n_tiles * w / wsum))) for w in weights]
      diff = n_tiles - sum(counts)
      if diff > 0:
        for i in range(diff):
          counts[-(1 + (i % k))] += 1
      elif diff < 0:
        for i in range(-diff):
          idx = (k - 1 - (i % k)) if sched == "ramp" else (i % k)
          if counts[idx] > 1:
            counts[idx] -= 1
      while sum(counts) != n_tiles:
        if sum(counts) < n_tiles:
          counts[-1] += 1
        else:
          j = max(range(k), key=lambda idx: counts[idx])
          counts[j] -= 1
      slabs, pos = [], 0
      for c in counts:
        sz = c * align
        slabs.append((pos, pos + sz))
        pos += sz
      return tuple(slabs)
    q, r = divmod(n_tiles, k)
    slabs, pos = [], 0
    for i in range(k):
      sz = (q + (1 if i < r else 0)) * align
      slabs.append((pos, pos + sz))
      pos += sz
    return tuple(slabs)
  step = max(align, ((padded // k) // align) * align)
  slabs, pos = [], 0
  for _ in range(k - 1):
    nxt = min(padded, pos + step)
    if nxt > pos:
      slabs.append((pos, nxt))
    pos = nxt
  if pos < padded:
    slabs.append((pos, padded))
  return tuple(slabs)


def _slice_segments(segments, start: int, stop: int):
  """Project global run-length `segments` onto local slab `[start, stop)`."""
  if segments is None:
    return None
  out = []
  for a, b, idx in segments:
    lo = max(a, start)
    hi = min(b, stop)
    if hi > lo:
      out.append((lo - start, hi - start, idx))
  return tuple(out)

# DT_DUMP_BLOCKS=<dir>: debug dump of per-block activation statistics
# (norm, mean, std and a strided slice) for comparing two runs layer by
# layer. Full activations are ~1.3 GB each, so only summaries are saved.
_BLK = {"n": -1}


def _blk_save(tag, x):
  d = os.environ.get("DT_DUMP_BLOCKS")
  if not d:
    return
  import numpy as _np
  if tag == "x0":
    _BLK["n"] += 1
  if _BLK["n"] != int(os.environ.get("DT_DUMP_BLOCK_CALL", "0")):
    return
  os.makedirs(d, exist_ok=True)
  a = _np.asarray(x, _np.float32)
  _np.savez(os.path.join(d, f"{tag}.npz"),
            norm=_np.linalg.norm(a.astype(_np.float64)),
            mean=a.mean(), std=a.std(),
            slice=a.reshape(-1)[::max(1, a.size // 4096)].copy())
  print(f"  [blk] {tag} norm={_np.linalg.norm(a.astype(_np.float64)):.6g}",
        flush=True)


def _build_modules():
  """Imports flax lazily, so this file can be read without it installed."""
  import jax
  import jax.numpy as jnp
  from flax import nnx

  class RMSNorm(nnx.Module):
    """Scale is `weight`; the reduction is in float32 whatever `x` is."""

    def __init__(self, dim, eps=1e-5, *, dtype=jnp.bfloat16, rngs=None):
      self.weight = nnx.Param(jnp.ones((dim,), jnp.float32))
      self.eps = eps

    def __call__(self, x):
      dtype = x.dtype
      rrms = jax.lax.rsqrt(
          jnp.mean(x.astype(jnp.float32) ** 2, axis=-1, keepdims=True) + self.eps
      )
      return (x.astype(jnp.float32) * (rrms * self.weight[...])).astype(dtype)

  class Linear(nnx.Module):
    """`y = x @ W.T (+ b)`, weight stored `(out, in)` as torch has it.

    `precision` is for `TimestepEmbedder`: TPU runs float32 matmuls in
    bfloat16 by default, and at timestep 0 the embedding is a cancelling
    sum that bfloat16 moves by ~4%. It is not set globally because
    `JAX_DEFAULT_MATMUL_PRECISION=highest` breaks the Pallas splash kernel.
    """

    def __init__(self, in_f, out_f, *, bias=False, dtype=jnp.bfloat16,
                 rngs=None, precision=None):
      self.weight = nnx.Param(jnp.zeros((out_f, in_f), dtype))
      self.bias = nnx.Param(jnp.zeros((out_f,), dtype)) if bias else None
      self.weight_scale = nnx.data(None)
      self.precision = precision
      self.row_tp_w8a8 = False

    def __call__(self, x):
      w = self.weight[...]
      is_i8 = w.dtype == jnp.int8 and self.weight_scale is not None and INT8_ACT
      is_f8 = w.dtype == jnp.float8_e4m3fn and self.weight_scale is not None
      if is_i8 or is_f8:
        q_max = jnp.float32(127.0 if is_i8 else 448.0)
        def _w8a8_local(xl, wl, wsl):
          x32 = xl.astype(jnp.float32)
          rmax = jnp.maximum(
              jnp.max(jnp.abs(x32), axis=-1, keepdims=True), jnp.float32(1e-12))
          xs = rmax / q_max
          scaled = x32 * (q_max / rmax)
          if is_i8:
            xq = jnp.clip(jnp.round(scaled), -q_max, q_max).astype(jnp.int8)
            acc = jax.lax.dot_general(
                xq, wl, (((xl.ndim - 1,), (1,)), ((), ())),
                preferred_element_type=jnp.int32).astype(jnp.float32)
          else:
            xq = jnp.clip(scaled, -q_max, q_max).astype(jnp.float8_e4m3fn)
            acc = jax.lax.dot_general(
                xq, wl, (((xl.ndim - 1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32)
          return (acc * (xs * wsl)).astype(xl.dtype)
        tp = _tp_size()
        if (getattr(self, "row_tp_w8a8", False) and _STREAM == "whole"
            and tp > 1 and x.ndim == 3 and x.shape[-1] % tp == 0
            and hasattr(jax, "shard_map")):
          # Row-parallel (to_out, ff.out) on a replicated stream (e.g. H3-Image):
          # quantize per-rank locally and dequantize to x.dtype before psum,
          # avoiding GSPMD's 128-lane-padded (B,L,1) all-reduce-max and 4-byte
          # int32/f32 all-reduce-sum (halves ICI bytes, tighter local scale).
          from jax.sharding import PartitionSpec as P
          y = jax.shard_map(
              lambda xl, wl, wsl: jax.lax.psum(_w8a8_local(xl, wl, wsl), "tp"),
              in_specs=(P(None, None, "tp"), P(None, "tp"), P()),
              out_specs=P(None, None, None),
              check_vma=False,
          )(x, w, self.weight_scale[...])
        else:
          y = _w8a8_local(x, w, self.weight_scale[...])
        return y + self.bias[...] if self.bias is not None else y
      if w.dtype == jnp.int8 and self.weight_scale is not None:
        # Weight-only int8 (`load_transformer(int8=True)`): half the bytes
        # to hold and to stream from host; the matmul stays bfloat16.
        y = jax.lax.dot_general(x, w.astype(x.dtype),
                                (((x.ndim - 1,), (1,)), ((), ())))
        y = (y.astype(jnp.float32) * self.weight_scale[...]).astype(x.dtype)
        return y + self.bias[...] if self.bias is not None else y
      y = jax.lax.dot_general(x, w,
                              (((x.ndim - 1,), (1,)), ((), ())),
                              precision=self.precision)
      return y + self.bias[...] if self.bias is not None else y

  def apply_rope(x, cos, sin):
    """Rotate the leading `cos.shape[-1]` channels, pass the rest through.

    `x` is `(batch, seq, heads, head_dim)`; `cos`/`sin` are `(seq, rotary)`.
    """
    rotary = cos.shape[-1]
    rotated, passed = x[..., :rotary], x[..., rotary:]
    cos = cos.astype(x.dtype)[None, :, None, :]
    sin = sin.astype(x.dtype)[None, :, None, :]
    x1, x2 = jnp.split(rotated, 2, axis=-1)
    turned = jnp.concatenate([-x2, x1], axis=-1)
    return jnp.concatenate([rotated * cos + turned * sin, passed], axis=-1)

  @functools.lru_cache(maxsize=8)
  def rotate_half_matrix(rotary, head_dim):
    """R with `x @ R == cat(-x2, x1, 0)`, x1/x2 the halves of x[:rotary].

    One +-1 per column, so the bf16 matmul is exact.

    Built in numpy and converted at the use site: the `lru_cache` outlives
    a trace, and a cached `jnp` array would leak a tracer into later
    traces (`UnexpectedTracerError`).
    """
    index = np.arange(rotary // 2)
    r = np.zeros((head_dim, head_dim), np.float32)
    r[index + rotary // 2, index] = -1.0
    r[index, index + rotary // 2] = 1.0
    return r

  def apply_rope_full_lane(x, cos, sin):
    """The same rotation over all 128 lanes instead of the leading 96.

    96 of 128 channels rotate, and slicing them, splitting in half and
    concatenating back lands on none of the 128-lane vector register
    boundaries, so XLA spends the time on relayouts rather than on the
    multiply-add. Padding the tables (cos with 1, sin with 0) and
    rotating by a signed permutation matmul keeps every operation on
    whole vregs. The arithmetic is identical (~4% faster on the torchax
    backend).
    """
    head_dim = x.shape[-1]
    if cos.shape[-1] == head_dim:
      cos = cos.astype(x.dtype)[None, :, None, :]
      sin = sin.astype(x.dtype)[None, :, None, :]
      rotary = 96
    else:
      rotary = cos.shape[-1]
      cos = jnp.pad(cos.astype(x.dtype), ((0, 0), (0, head_dim - rotary)),
                    constant_values=1.0)[None, :, None, :]
      sin = jnp.pad(sin.astype(x.dtype), ((0, 0), (0, head_dim - rotary)),
                    constant_values=0.0)[None, :, None, :]
    rotate = jnp.asarray(rotate_half_matrix(rotary, head_dim), x.dtype)
    return x * cos + (x @ rotate) * sin

  def _permute_rope_tables(cos, sin):
    """Repack `(seq, 96)` RoPE tables into `(seq, 128)` BF16 for 64/64 half-swap.

    Matches channel permutation `[0..47, 96..111 | 48..95, 112..127]` on `Q`/`K`,
    so rotary application is pure VPU half-swap with zero MXU matmul.
    """
    ones = jnp.ones((cos.shape[0], 16), jnp.bfloat16)
    zeros = jnp.zeros((sin.shape[0], 16), jnp.bfloat16)
    c = cos.astype(jnp.bfloat16)
    s = sin.astype(jnp.bfloat16)
    return (
        jnp.concatenate([c[:, :48], ones, c[:, 48:96], ones], axis=-1),
        jnp.concatenate([s[:, :48], zeros, s[:, 48:96], zeros], axis=-1),
    )

  def _pad_rope_tables_128(cos, sin):
    """Pre-pad `(seq, 96)` RoPE tables to `(seq, 128)` BF16 once per request."""
    extra_c = 128 - cos.shape[-1]
    c = jnp.pad(cos.astype(jnp.bfloat16), ((0, 0), (0, extra_c)), constant_values=1.0)
    s = jnp.pad(sin.astype(jnp.bfloat16), ((0, 0), (0, extra_c)), constant_values=0.0)
    return c, s

  def apply_rope_bhsd(x, cos, sin, permuted=False):
    """Apply rotary embedding directly on `(batch, heads, seq, head_dim)`."""
    if permuted:
      c = cos.astype(x.dtype)[None, None, :, :]
      s = sin.astype(x.dtype)[None, None, :, :]
      x1, x2 = x[..., :64], x[..., 64:]
      turned = jnp.concatenate([-x2, x1], axis=-1)
      return x * c + turned * s
    if FULL_LANE_ROPE:
      head_dim = x.shape[-1]
      if cos.shape[-1] == head_dim:
        c = cos.astype(x.dtype)[None, None, :, :]
        s = sin.astype(x.dtype)[None, None, :, :]
        rotary = 96
      else:
        rotary = cos.shape[-1]
        c = jnp.pad(cos.astype(x.dtype), ((0, 0), (0, head_dim - rotary)),
                    constant_values=1.0)[None, None, :, :]
        s = jnp.pad(sin.astype(x.dtype), ((0, 0), (0, head_dim - rotary)),
                    constant_values=0.0)[None, None, :, :]
      rotate = jnp.asarray(rotate_half_matrix(rotary, head_dim), x.dtype)
      return x * c + (x @ rotate) * s
    rotary = cos.shape[-1]
    rotated, passed = x[..., :rotary], x[..., rotary:]
    c = cos.astype(x.dtype)[None, None, :, :]
    s = sin.astype(x.dtype)[None, None, :, :]
    x1, x2 = jnp.split(rotated, 2, axis=-1)
    turned = jnp.concatenate([-x2, x1], axis=-1)
    return jnp.concatenate([rotated * c + turned * s, passed], axis=-1)

  class AdaLNModulation(nnx.Module):
    """One `temb` into six modulation tensors, per `(timestep, modality)`."""

    def __init__(self, time_embed_dim, hidden_size, *, dtype=jnp.bfloat16,
                 rngs=None):
      self.hidden_size = hidden_size
      self.linear = Linear(time_embed_dim, 6 * hidden_size * MODALITY_NUM,
                           bias=True, dtype=dtype, rngs=rngs)

    def __call__(self, temb):
      # float32 through the activation, the projection's dtype after it.
      activated = jax.nn.silu(temb.astype(jnp.float32))
      w_dtype = self.linear.weight[...].dtype
      in_dtype = jnp.bfloat16 if w_dtype == jnp.float8_e4m3fn else w_dtype
      out = self.linear(activated.astype(in_dtype))
      out = out.reshape(-1, 6 * self.hidden_size)
      return jnp.split(out, 6, axis=-1)

  class Attention(nnx.Module):
    """Full self-attention over the one packed sequence. No mask, no cross."""

    def __init__(self, hidden_size, heads, dim_head, qk_norm_eps=1e-5, *,
                 dtype=jnp.bfloat16, rngs=None):
      self.heads = heads
      self.head_dim = dim_head
      inner = heads * dim_head
      self.to_q = Linear(hidden_size, inner, dtype=dtype, rngs=rngs)
      self.to_k = Linear(hidden_size, inner, dtype=dtype, rngs=rngs)
      self.to_v = Linear(hidden_size, inner, dtype=dtype, rngs=rngs)
      self.w_qkv = nnx.data(None)
      self.permuted_rope = False
      self.q_pre_scaled = False
      self.static_m = None
      self.static_q_norm_ub = None
      self.norm_q = RMSNorm(dim_head, qk_norm_eps, dtype=dtype, rngs=rngs)
      self.norm_k = RMSNorm(dim_head, qk_norm_eps, dtype=dtype, rngs=rngs)
      self.to_out = Linear(inner, hidden_size, dtype=dtype, rngs=rngs)

    def __call__(self, x, rope, sdpa=None, true_len=None, static_seq_len=None):
      shape = x.shape[:-1] + (self.heads, self.head_dim)
      turn = apply_rope_full_lane if FULL_LANE_ROPE else apply_rope
      already_bhsd = False
      if self.w_qkv is not None:
        xr = _wsc(x, None, None, None)
        y_qkv = _wsc(
            jax.lax.dot_general(xr, self.w_qkv[...],
                                (((xr.ndim - 1,), (1,)), ((), ()))),
            None, None, "tp",
        )
        tp = _tp_size()
        y_qkv = y_qkv.reshape(
            xr.shape[0], xr.shape[1], tp, 3, self.heads // tp, self.head_dim
        )
        q_h = jnp.transpose(y_qkv[:, :, :, 0, :, :], (0, 2, 3, 1, 4)).reshape(
            xr.shape[0], self.heads, xr.shape[1], self.head_dim
        )
        k_h = jnp.transpose(y_qkv[:, :, :, 1, :, :], (0, 2, 3, 1, 4)).reshape(
            xr.shape[0], self.heads, xr.shape[1], self.head_dim
        )
        v = jnp.transpose(y_qkv[:, :, :, 2, :, :], (0, 2, 3, 1, 4)).reshape(
            xr.shape[0], self.heads, xr.shape[1], self.head_dim
        )
        q = self.norm_q(q_h)
        k = self.norm_k(k_h)
        if rope is not None:
          q = apply_rope_bhsd(q, *rope, permuted=self.permuted_rope)
          k = apply_rope_bhsd(k, *rope, permuted=self.permuted_rope)
        already_bhsd = True
      elif QKV_CHUNK and rope is not None and x.shape[1] > QKV_CHUNK:
        # DT_QKV_CHUNK=<rows>: projections, q/k norm and rope a slab of rows
        # at a time. Their float32 intermediates are 3.2 GB each at 768p
        # ref2va (118,784 rows), one too many for a 16 GB v5e chip.
        c, b, s_ = QKV_CHUNK, x.shape[0], x.shape[1]
        n = -(-s_ // c)
        pad = n * c - s_
        xp = jnp.pad(x, ((0, 0), (0, pad), (0, 0))) if pad else x
        cos, sin = (jnp.pad(t, ((0, pad), (0, 0))) if pad else t for t in rope)
        xs = xp.reshape(b, n, c, x.shape[2]).swapaxes(0, 1)
        cs = cos.reshape(n, c, -1)
        ss = sin.reshape(n, c, -1)

        def one(args):
          xc, cc, sc = args
          sh = xc.shape[:-1] + (self.heads, self.head_dim)
          qc = turn(self.norm_q(self.to_q(xc).reshape(sh)), cc, sc)
          kc = turn(self.norm_k(self.to_k(xc).reshape(sh)), cc, sc)
          return qc, kc, self.to_v(xc).reshape(sh)
        q, k, v = (t.swapaxes(0, 1).reshape((b, n * c) + shape[2:])[:, :s_]
                   for t in jax.lax.map(one, (xs, cs, ss)))
      else:
        qkv_mode = os.environ.get("DT_JAX_QKV_MODE", "").strip().lower()
        if qkv_mode == "fsdp" and rope is not None and x.shape[1] >= 1024:
          # FSDP Q/K/V: keep linear + QK-norm + RoPE sequence-sharded so XLA
          # prefetches W_q/W_k/W_v over ICI during attention, then all-to-all
          # to head-sharded layout after RoPE.
          xs = _wsc(x, None, "tp", None)
          kx = _wsc(self.to_k(xs), None, "tp", None)
          k = self.norm_k(kx.reshape(shape))
          if rope is not None:
            k = (apply_rope_bhsd(jnp.swapaxes(k, 1, 2), *rope, permuted=True).swapaxes(1, 2)
                 if self.permuted_rope else turn(k, *rope))
          k = _wsc(k, None, None, "tp", None)
          vx = _wsc(self.to_v(xs), None, "tp", None)
          v = _wsc(vx.reshape(shape), None, None, "tp", None)
          qx = _wsc(self.to_q(xs), None, "tp", None)
          q = self.norm_q(qx.reshape(shape))
          if rope is not None:
            q = (apply_rope_bhsd(jnp.swapaxes(q, 1, 2), *rope, permuted=True).swapaxes(1, 2)
                 if self.permuted_rope else turn(q, *rope))
          q = _wsc(q, None, None, "tp", None)
        elif qkv_mode == "tp":
          # Pure TP Q/K/V: single activation all-gather, then head-sharded Q/K/V
          # with no Q/K/V all-to-all.
          xr = _wsc(x, None, None, None)
          kx = _wsc(self.to_k(xr), None, None, "tp")
          vx = _wsc(self.to_v(xr), None, None, "tp")
          qx = _wsc(self.to_q(xr), None, None, "tp")
          k = self.norm_k(jnp.swapaxes(kx.reshape(shape), 1, 2))
          v = jnp.swapaxes(vx.reshape(shape), 1, 2)
          q = self.norm_q(jnp.swapaxes(qx.reshape(shape), 1, 2))
          if rope is not None:
            q = apply_rope_bhsd(q, *rope, permuted=self.permuted_rope)
            k = apply_rope_bhsd(k, *rope, permuted=self.permuted_rope)
          already_bhsd = True
        else:
          qx, kx, vx = self.to_q(x), self.to_k(x), self.to_v(x)
          q = self.norm_q(jnp.swapaxes(qx.reshape(shape), 1, 2))
          k = self.norm_k(jnp.swapaxes(kx.reshape(shape), 1, 2))
          v = jnp.swapaxes(vx.reshape(shape), 1, 2)
          if rope is not None:
            q = apply_rope_bhsd(q, *rope, permuted=self.permuted_rope)
            k = apply_rope_bhsd(k, *rope, permuted=self.permuted_rope)
          already_bhsd = True
      dynamic = true_len is not None and not isinstance(true_len, int)
      if not already_bhsd:
        q, k, v = (jnp.swapaxes(t, 1, 2) for t in (q, k, v))
      if dynamic:
        # A traced true length (`jax_server`'s bucketed shapes): trim any
        # `--pad-sequence-to` tail off K/V before masking so `kv_mask_last_only`
        # stays sound even when Q-slabs are disabled (e.g. `--fp8`), then zero
        # bucket-pad keys and let the kernel mask by `kv_len`.
        if static_seq_len is not None and static_seq_len < k.shape[2]:
          k = k[:, :, :static_seq_len, :]
          v = v[:, :, :static_seq_len, :]
        keep_k = (jnp.arange(k.shape[2]) < true_len)[None, None, :, None]
        k, v = jnp.where(keep_k, k, 0), jnp.where(keep_k, v, 0)
        keep_q = (jnp.arange(q.shape[2]) < true_len)[None, None, :, None]
        q = jnp.where(keep_q, q, 0)
      elif true_len is not None and true_len != x.shape[1]:
        k, v = k[:, :, :true_len, :], v[:, :, :true_len, :]
      if dynamic:
        if getattr(sdpa, "accepts_hoisted_kv", False):
          if self.static_m is not None:
            out = sdpa(q, k, v, kv_len=true_len, pre_centered_k=True,
                       static_m=self.static_m, pre_scaled=self.q_pre_scaled)
          else:
            out = sdpa(q, k, v, kv_len=true_len,
                       q_norm_max=self.static_q_norm_ub,
                       pre_scaled=self.q_pre_scaled)
        else:
          if self.q_pre_scaled:
            q = (q.astype(jnp.float32) * (math.sqrt(self.head_dim) / fixed_m_bound.LOG2_E)).astype(q.dtype)
          out = sdpa(q, k, v, kv_len=true_len)
        out = jnp.swapaxes(out, 1, 2).reshape(x.shape[:-1] + (-1,))
        return self.to_out(out.astype(x.dtype))
      if sdpa is None:
        if self.q_pre_scaled:
          q = (q.astype(jnp.float32) * (math.sqrt(self.head_dim) / fixed_m_bound.LOG2_E)).astype(q.dtype)
        scale = self.head_dim ** -0.5
        scores = jnp.einsum("bhqd,bhkd->bhqk", q.astype(jnp.float32),
                            k.astype(jnp.float32)) * scale
        out = jnp.einsum("bhqk,bhkd->bhqd",
                         jax.nn.softmax(scores, axis=-1),
                         v.astype(jnp.float32)).astype(q.dtype)
      elif getattr(sdpa, "accepts_hoisted_kv", False):
        if self.static_m is not None:
          out = sdpa(q, k, v, pre_centered_k=True, static_m=self.static_m,
                     pre_scaled=self.q_pre_scaled)
        else:
          out = sdpa(q, k, v, q_norm_max=self.static_q_norm_ub,
                     pre_scaled=self.q_pre_scaled)
      else:
        if self.q_pre_scaled:
          q = (q.astype(jnp.float32) * (math.sqrt(self.head_dim) / fixed_m_bound.LOG2_E)).astype(q.dtype)
        out = sdpa(q, k, v)
      out = jnp.swapaxes(out, 1, 2).reshape(x.shape[:-1] + (-1,))
      return self.to_out(out.astype(x.dtype))

  class FeedForward(nnx.Module):
    """SwiGLU: one projection to `2 * ffn_dim`, split, `a * silu(b)`."""

    def __init__(self, hidden_size, ffn_dim, *, dtype=jnp.bfloat16, rngs=None):
      self.proj = Linear(hidden_size, 2 * ffn_dim, dtype=dtype, rngs=rngs)
      self.out = Linear(ffn_dim, hidden_size, dtype=dtype, rngs=rngs)
      self.swiglu_tp = 1

    def __call__(self, x):
      if (
          os.environ.get("DT_PALLAS_FFN") == "1"
          and getattr(self, "swiglu_tp", 1) == _tp_size()
          and x.shape[1] >= 1024
          and self.proj.weight[...].dtype != jnp.int8
      ):
        from ...kernels import pallas_ffn
        ws_proj = (
            self.proj.weight_scale[...]
            if self.proj.weight_scale is not None
            and self.proj.weight_scale[...] is not None
            else None
        )
        ws_out = (
            self.out.weight_scale[...]
            if self.out.weight_scale is not None
            and self.out.weight_scale[...] is not None
            else None
        )
        bm = int(os.environ.get("DT_PALLAS_FFN_BM", "512"))
        return pallas_ffn.pallas_swiglu_ffn_sharded(
            x,
            self.proj.weight[...],
            self.out.weight[...],
            ws_proj,
            ws_out,
            block_m=bm,
        )
      if FF_CHUNK and x.shape[1] > FF_CHUNK:
        # DT_FF_CHUNK=<rows>: the feed-forward a slab of rows at a time. Its
        # (seq, 2 x 14336) intermediate is 6 GB at 768p/345 frames, which
        # tips a 16 GB v5e chip over.
        n = -(-x.shape[1] // FF_CHUNK)
        pad = n * FF_CHUNK - x.shape[1]
        xp = jnp.pad(x, ((0, 0), (0, pad), (0, 0))) if pad else x
        xs = xp.reshape(x.shape[0], n, FF_CHUNK, x.shape[2]).swapaxes(0, 1)

        def one(xc):
          value, gate = jnp.split(self.proj(xc), 2, axis=-1)
          return self.out(value * jax.nn.silu(gate))
        ys = jax.lax.map(one, xs)
        return ys.swapaxes(0, 1).reshape(x.shape[0], n * FF_CHUNK, -1)[:, :x.shape[1]]
      y = self.proj(x)
      tp = getattr(self, "swiglu_tp", 1)
      if tp > 1:
        yr = y.reshape(*y.shape[:-1], tp, 2, -1)
        value, gate = yr[..., 0, :], yr[..., 1, :]
        return self.out((value * jax.nn.silu(gate)).reshape(*x.shape[:-1], -1))
      value, gate = jnp.split(y, 2, axis=-1)
      return self.out(value * jax.nn.silu(gate))

  class Block(nnx.Module):
    """Pre-norm attention and feed-forward, each modulated per row."""

    def __init__(self, hidden_size, num_attention_heads, attention_head_dim,
                 ffn_dim, time_embed_dim, norm_eps, qk_norm_eps, *,
                 dtype=jnp.bfloat16, rngs=None):
      self.norm1 = RMSNorm(hidden_size, norm_eps, dtype=dtype, rngs=rngs)
      self.attn = Attention(hidden_size, num_attention_heads,
                            attention_head_dim, qk_norm_eps, dtype=dtype,
                            rngs=rngs)
      self.norm2 = RMSNorm(hidden_size, norm_eps, dtype=dtype, rngs=rngs)
      self.ff = FeedForward(hidden_size, ffn_dim, dtype=dtype, rngs=rngs)
      self.adaln_proj = AdaLNModulation(time_embed_dim, hidden_size,
                                        dtype=dtype, rngs=rngs)

    def __call__(self, x, temb, adaln_indices, rope, sdpa=None,
                 segments=None, true_len=None, mod=None, static_seq_len=None):
      if mod is None:
        mods = self.adaln_proj(temb)
      else:
        # Precomputed on the host (`load_transformer(adaln_temb=)`): the
        # modulation depends on the timestep levels alone.
        mods = jnp.split(mod.reshape(-1, 6 * self.adaln_proj.hidden_size), 6,
                         axis=-1)
      shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods

      def apply(h, combine):
        """Modulate by run rather than by row.

        Gathering per row with `jnp.take` materialises a `(seq, hidden)`
        tensor six times a block. Instead the last run (the video rows,
        ~98% of the sequence) is broadcast over the whole tensor and the
        few leading runs are written back over the front. Same arithmetic,
        nothing of sequence length allocated.
        """
        if segments is None:
          return combine(h, None)
        *head_runs, (_, _, bulk) = segments
        out = combine(h, bulk)
        if not head_runs:
          return out
        # Run bounds may be traced (bucketed prompts in the image server):
        # then only the masked selection works.
        traced = any(isinstance(b, jax.Array) for r in head_runs for b in r[:2])
        head_width = 0 if traced else sum(stop - start for start, stop, _ in head_runs)
        # `DT_SEGMOD_SELECT_MIN`: the image pipeline sets 1 (every head).
        if traced or head_width >= int(os.environ.get("DT_SEGMOD_SELECT_MIN", "512")):
          pos = jnp.arange(h.shape[1])[None, :, None]
          for start, stop, index in head_runs:
            out = jnp.where((pos >= start) & (pos < stop), combine(h, index), out)
          return out
        head = jnp.concatenate(
            [combine(h[:, start:stop], index)
             for start, stop, index in head_runs], axis=1)
        return out.at[:, :head.shape[1]].set(head)

      def rows(param, index):
        return param[index] if index is not None else jnp.take(
            param, adaln_indices, axis=0)

      # `_constrain` is the identity unless DT_STREAM_SHARD is set; see
      # `_STREAM`. Attention and the two column-parallel linears
      # (`to_q/k/v`, `ff.proj`) want whole rows, everything else here is
      # row-independent and runs eight times narrower when cut.
      x = _constrain(x, None, "tp", None)
      residual = x
      h = apply(self.norm1(x),
                lambda t, i: t * (1.0 + rows(scale_msa, i)) + rows(shift_msa, i))
      attended = self.attn(_constrain(h, None, None, None), rope, sdpa,
                           true_len, static_seq_len=static_seq_len)
      x = residual + apply(_constrain(attended, None, "tp", None),
                           lambda t, i: t * rows(gate_msa, i))

      residual = x
      h = apply(self.norm2(x),
                lambda t, i: t * (1.0 + rows(scale_mlp, i)) + rows(shift_mlp, i))
      h_ff = h if getattr(self.ff, "seq_sharded_input", False) else _constrain(h, None, None, None)
      ff = _constrain(self.ff(h_ff), None, "tp", None)
      return residual + apply(ff, lambda t, i: t * rows(gate_mlp, i))

    def call_slabs(self, x_slabs, slab_specs, temb, adaln_indices, rope,
                   sdpa, true_len, mod=None, qkv_mode="tp",
                   whole_stream=False, ffn_tp=False, static_seq_len=None,
                   prefetched_h1=None, next_block=None, next_mod=None):
      """Q-slab pipelined block carrying the residual stream across `k` slabs.

      Each slab `i` covers `[s_i, e_i)` aligned to `block_q` (default 2048).
      Splitting Q, attention output, and FFN into `k` slabs lets SparseCore
      offloaded collectives overlap with SplashAttention on the TensorCore:
        - `qkv_mode="tp"` (default, fastest on v6e-8 / v7x-8): sequence-sharded
          residual stream + per-slab activation all-gather for TP QKV + block-
          level FSDP weights for `to_out` and SwiGLU FFN + per-slab all-to-all
          on attention output.
        - `qkv_mode="fsdp"`: block-level FSDP weights on Q/K/V as well, with
          post-RoPE all-to-all per slab.
        - `whole_stream=True` (`qkv_mode="whole"`): replicated stream with TP
          QKV, `--attn-keep-heads`, `DT_SWIGLU_INTERLEAVE=1`, and 2x SC AR.
      """
      if mod is None:
        mods = self.adaln_proj(temb)
      else:
        mods = jnp.split(mod.reshape(-1, 6 * self.adaln_proj.hidden_size), 6,
                         axis=-1)
      shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods
      turn = apply_rope_full_lane if FULL_LANE_ROPE else apply_rope
      stream_spec = (None, None, None) if whole_stream else (None, "tp", None)

      def apply_slab(h, seg_i, idx_i, combine):
        if seg_i is None:
          return combine(h, None, idx_i)
        *head_runs, (_, _, bulk) = seg_i
        out = combine(h, bulk, idx_i)
        if not head_runs:
          return out
        head_width = sum(stop - start for start, stop, _ in head_runs)
        # On a sequence-sharded slab (`not whole_stream`), slice-and-set forces
        # GSPMD to all-gather the entire slab; pure elementwise `jnp.where`
        # with a sequence-sharded `pos` stays 100% local with zero ICI traffic.
        sel_min = int(os.environ.get(
            "DT_SEGMOD_SELECT_MIN", "0" if not whole_stream else "512"
        ))
        if head_width >= sel_min:
          pos = jnp.arange(h.shape[1])[None, :, None]
          if not whole_stream:
            pos = _wsc(pos, None, "tp", None)
          for start, stop, index in head_runs:
            out = jnp.where((pos >= start) & (pos < stop),
                            combine(h, index, idx_i), out)
          return out
        head = jnp.concatenate(
            [combine(h[:, start:stop], index, idx_i)
             for start, stop, index in head_runs], axis=1)
        return out.at[:, :head.shape[1]].set(head)

      def rows_slab(param, index, idx_i):
        return param[index] if index is not None else jnp.take(
            param, idx_i, axis=0)

      def _dot_nt(a, w):
        return jax.lax.dot_general(a, w, (((a.ndim - 1,), (1,)), ((), ())))

      def _dot_nt_q(a, w_q, w_scale):
        is_i8 = (w_q.dtype == jnp.int8)
        q_max = jnp.float32(127.0) if is_i8 else jnp.float32(448.0)
        a32 = a.astype(jnp.float32)
        row_max = jnp.maximum(
            jnp.max(jnp.abs(a32), axis=-1, keepdims=True), jnp.float32(1e-12))
        a_scale = row_max / q_max
        inv_scale = q_max / row_max
        if is_i8:
          q_a = jnp.clip(jnp.round(a32 * inv_scale), -q_max, q_max).astype(jnp.int8)
          acc = jax.lax.dot_general(
              q_a, w_q, (((a.ndim - 1,), (1,)), ((), ())),
              preferred_element_type=jnp.int32).astype(jnp.float32)
        else:
          q_a = jnp.clip(a32 * inv_scale, -q_max, q_max).astype(jnp.float8_e4m3fn)
          acc = jax.lax.dot_general(
              q_a, w_q, (((a.ndim - 1,), (1,)), ((), ())),
              preferred_element_type=jnp.float32)
        return (acc * a_scale * w_scale).astype(a.dtype)

      def _is_plain_linear(lin):
        if lin is None:
          return False
        ws = lin.weight_scale[...] if lin.weight_scale is not None else None
        return ws is None and lin.bias is None

      def _is_q_linear(lin):
        if lin is None or lin.bias is not None:
          return False
        ws = lin.weight_scale[...] if lin.weight_scale is not None else None
        if ws is None:
          return False
        dt = lin.weight[...].dtype
        return dt == jnp.float8_e4m3fn or (dt == jnp.int8 and INT8_ACT)

      # Pre-gather plain BF16/FP32 or W8A8 (FP8/INT8) FSDP weights once per block
      # so GSPMD shares one SparseCore-offloaded weight all-gather across all k slabs.
      use_fsdp_out_q = (not whole_stream) and _is_q_linear(self.attn.to_out)
      use_fsdp_out = (not whole_stream) and (_is_plain_linear(self.attn.to_out) or use_fsdp_out_q)
      _ff_uninterleaved = getattr(self.ff, "swiglu_tp", 1) == 1
      use_fsdp_ffn_q = (
          not whole_stream and not ffn_tp and _ff_uninterleaved
          and _is_q_linear(getattr(self.ff, "proj", None))
          and _is_q_linear(getattr(self.ff, "out", None))
      )
      use_fsdp_ffn = (
          not whole_stream and not ffn_tp and _ff_uninterleaved
          and ((_is_plain_linear(getattr(self.ff, "proj", None))
                and _is_plain_linear(getattr(self.ff, "out", None)))
               or use_fsdp_ffn_q)
      )
      use_fsdp_qkv_q = (
          not whole_stream and qkv_mode == "fsdp"
          and self.attn.w_qkv is None
          and _is_q_linear(self.attn.to_q)
          and _is_q_linear(self.attn.to_k)
          and _is_q_linear(self.attn.to_v)
          and (self.attn.to_q.weight[...].dtype
               == self.attn.to_k.weight[...].dtype
               == self.attn.to_v.weight[...].dtype)
      )
      use_fsdp_qkv = (
          not whole_stream and qkv_mode == "fsdp"
          and self.attn.w_qkv is None
          and ((_is_plain_linear(self.attn.to_q)
                and _is_plain_linear(self.attn.to_k)
                and _is_plain_linear(self.attn.to_v))
               or use_fsdp_qkv_q)
      )
      use_fused_qkv = (not use_fsdp_qkv) and (self.attn.w_qkv is not None)
      use_q_qkv = (
          not use_fsdp_qkv and not use_fused_qkv
          and _is_q_linear(self.attn.to_q)
          and _is_q_linear(self.attn.to_k)
          and _is_q_linear(self.attn.to_v)
          and (self.attn.to_q.weight[...].dtype
               == self.attn.to_k.weight[...].dtype
               == self.attn.to_v.weight[...].dtype)
      )
      w_out = _wsc(self.attn.to_out.weight[...], None, None) if use_fsdp_out else None
      ws_out = _wsc(self.attn.to_out.weight_scale[...], None) if use_fsdp_out_q else None
      w_ff_proj = _wsc(self.ff.proj.weight[...], None, None) if use_fsdp_ffn else None
      ws_ff_proj = self.ff.proj.weight_scale[...] if use_fsdp_ffn_q else None
      if use_fsdp_ffn_q:
        ws_ff_proj = _wsc(ws_ff_proj, None)
      w_ff_out = _wsc(self.ff.out.weight[...], None, None) if use_fsdp_ffn else None
      ws_ff_out = _wsc(self.ff.out.weight_scale[...], None) if use_fsdp_ffn_q else None
      if use_fsdp_qkv:
        w_k = _wsc(self.attn.to_k.weight[...], None, None)
        w_v = _wsc(self.attn.to_v.weight[...], None, None)
        w_q = _wsc(self.attn.to_q.weight[...], None, None)
        if use_fsdp_qkv_q:
          ws_k = _wsc(self.attn.to_k.weight_scale[...], None)
          ws_v = _wsc(self.attn.to_v.weight_scale[...], None)
          ws_q = _wsc(self.attn.to_q.weight_scale[...], None)
      _uly_v_bar = (os.environ.get("DT_JAX_ULY_V_BAR", "1") == "1")
      _uly_o_quant = (os.environ.get("DT_JAX_ULY_O_QUANT", "1") == "1")
      _to_out_fp8_pallas = (os.environ.get("DT_TO_OUT_FP8_PALLAS", "0") == "1")
      _qkv_fp8_w3d = (os.environ.get("DT_QKV_FP8_LAYOUT", "0").strip().lower() == "w3d")
      _qkv_bf16_w3d = (os.environ.get("DT_QKV_BF16_W3D", "0") == "1")
      _qkv_i8_w3d = (os.environ.get("DT_QKV_INT8_W3D", "0") == "1")
      _uly_defer_raw = os.environ.get("DT_JAX_ULY_DEFER_Q", "").strip().lower()
      _ns = len(slab_specs)
      _uly_defer_set = set()
      if use_fsdp_qkv and _ns >= 2 and _uly_defer_raw and _uly_defer_raw != "none":
        if _uly_defer_raw == "last":
          _uly_defer_set = {_ns - 1}
        elif _uly_defer_raw == "rest":
          _uly_defer_set = set(range(1, _ns))
        else:
          _uly_defer_set = {int(t) % _ns for t in _uly_defer_raw.split(",") if t.strip()}

      # Phase A: per-slab norm1 + modulation + QKV + QK-norm + RoPE directly
      # in `(B, H, S_i, D)` layout (eliminates `H=7->8` sublane padding waste
      # and full-sequence `swapaxes` copies).
      tp = _tp_size()
      perm_rope = self.attn.permuted_rope
      qs, ks, vs, xs_normed = [], [], [], []
      for _si, (x_i, (s_i, e_i, seg_i, rope_i, idx_i)) in enumerate(zip(x_slabs, slab_specs)):
        x_i = _wsc(x_i, *stream_spec)
        xs_normed.append(x_i)
        if prefetched_h1 is not None and not use_fsdp_qkv:
          h1_i = prefetched_h1[_si]
        else:
          h1_i = apply_slab(
              self.norm1(x_i), seg_i, idx_i,
              lambda t, ix, ii: t * (1.0 + rows_slab(scale_msa, ix, ii)) + rows_slab(shift_msa, ix, ii))
        sh = h1_i.shape[:-1] + (self.attn.heads, self.attn.head_dim)
        if use_fsdp_qkv:
          h1_s = _wsc(h1_i, None, "tp", None)
          if use_fsdp_qkv_q:
            # Quantize h1 once locally on each rank's S_i/tp shard; Q/K skip
            # the positive per-token act scale (RMSNorm is scale-invariant).
            _qkv_i8 = (w_q.dtype == jnp.int8)
            q_max = jnp.float32(127.0) if _qkv_i8 else jnp.float32(448.0)
            h1_f32 = h1_s.astype(jnp.float32)
            row_max = jnp.maximum(
                jnp.max(jnp.abs(h1_f32), axis=-1, keepdims=True), jnp.float32(1e-12))
            h1_sc_s = row_max / q_max
            inv_sc = q_max / row_max
            if _qkv_i8:
              q_h1_s = jnp.clip(jnp.round(h1_f32 * inv_sc), -q_max, q_max).astype(jnp.int8)
            else:
              q_h1_s = jnp.clip(h1_f32 * inv_sc, -q_max, q_max).astype(jnp.float8_e4m3fn)
            q_h1_s = _wsc(q_h1_s, None, "tp", None)
            def _uq(wq_, ws_, *, apply_act_scale=True):
              _pref = jnp.int32 if _qkv_i8 else jnp.float32
              acc = jax.lax.dot_general(
                  q_h1_s, wq_, (((q_h1_s.ndim - 1,), (1,)), ((), ())),
                  preferred_element_type=_pref).astype(jnp.float32)
              y = acc * (h1_sc_s * ws_) if apply_act_scale else (acc * ws_)
              # Per-tensor barrier keeps each dot single-output bf16 without
              # serializing K/V/Q all-to-all launches behind all three GEMMs.
              return jax.lax.optimization_barrier(
                  _wsc(y.astype(h1_i.dtype), None, "tp", None))
            kx = _uq(w_k, ws_k, apply_act_scale=False)
            vx = _uq(w_v, ws_v, apply_act_scale=True)
            qx = _uq(w_q, ws_q, apply_act_scale=False)
          else:
            kx = _wsc(_dot_nt(h1_s, w_k), None, "tp", None)
            vx = _wsc(_dot_nt(h1_s, w_v), None, "tp", None)
            qx = _wsc(_dot_nt(h1_s, w_q), None, "tp", None)
          _ri_loc = (
              None if rope_i is None
              else (_wsc(rope_i[0], "tp", None), _wsc(rope_i[1], "tp", None))
          )
          def _uly_qk(tx, norm_fn, *, defer_a2a=False):
            # Transpose to (B, H, S_i/tp, D) locally, run norm + RoPE in BHSD,
            # and barrier post-RoPE so GSPMD emits one A2A instead of pushing
            # duplicate A2As into both branches of `x * cos + (x @ R) * sin`.
            t_sw = _wsc(jnp.swapaxes(tx.reshape(sh), 1, 2), None, None, "tp", None)
            if use_fsdp_qkv_q:
              t_sw = jax.lax.optimization_barrier(t_sw)
            t_n = norm_fn(t_sw)
            t_t = (apply_rope_bhsd(t_n, *_ri_loc, permuted=perm_rope)
                   if _ri_loc is not None else t_n)
            t_loc = jax.lax.optimization_barrier(
                _wsc(t_t.astype(h1_i.dtype), None, None, "tp", None))
            if defer_a2a:
              return ("loc", t_loc)
            return _wsc(t_loc, None, "tp", None, None)
          k_i = _uly_qk(kx, self.attn.norm_k)
          v_sw = jnp.swapaxes(vx.reshape(sh), 1, 2)
          if _uly_v_bar:
            v_sw = jax.lax.optimization_barrier(_wsc(v_sw, None, None, "tp", None))
          v_i = _wsc(v_sw, None, "tp", None, None)
          q_i = _uly_qk(qx, self.attn.norm_q, defer_a2a=(_si in _uly_defer_set))
        elif use_fused_qkv:
          h1_rep = h1_i if (whole_stream or prefetched_h1 is not None) else _wsc(h1_i, None, None, None)
          y_qkv = _wsc(_dot_nt(h1_rep, self.attn.w_qkv[...]), None, None, "tp")
          y_qkv = y_qkv.reshape(
              h1_rep.shape[0], h1_rep.shape[1], tp, 3,
              self.attn.heads // tp, self.attn.head_dim,
          )
          q_h = jnp.transpose(y_qkv[:, :, :, 0, :, :], (0, 2, 3, 1, 4)).reshape(
              h1_rep.shape[0], self.attn.heads, h1_rep.shape[1], self.attn.head_dim
          )
          k_h = jnp.transpose(y_qkv[:, :, :, 1, :, :], (0, 2, 3, 1, 4)).reshape(
              h1_rep.shape[0], self.attn.heads, h1_rep.shape[1], self.attn.head_dim
          )
          v_i = jnp.transpose(y_qkv[:, :, :, 2, :, :], (0, 2, 3, 1, 4)).reshape(
              h1_rep.shape[0], self.attn.heads, h1_rep.shape[1], self.attn.head_dim
          )
          k_n = self.attn.norm_k(k_h)
          k_i = apply_rope_bhsd(k_n, *rope_i, permuted=perm_rope) if rope_i is not None else k_n
          q_n = self.attn.norm_q(q_h)
          q_i = apply_rope_bhsd(q_n, *rope_i, permuted=perm_rope) if rope_i is not None else q_n
        else:
          if use_q_qkv:
            # Quantize h1 ONCE on each chip's 1/8 shard BEFORE all-gathering:
            # exact W8A8 math, 50% smaller h1 AG payload, 24x less quant work.
            _qkv_i8 = (self.attn.to_q.weight[...].dtype == jnp.int8)
            q_max = jnp.float32(127.0) if _qkv_i8 else jnp.float32(448.0)
            h1_f32 = h1_i.astype(jnp.float32)
            row_max = jnp.maximum(
                jnp.max(jnp.abs(h1_f32), axis=-1, keepdims=True), jnp.float32(1e-12))
            h1_sc = row_max / q_max
            inv_sc = q_max / row_max
            if _qkv_i8:
              q_h1_loc = jnp.clip(jnp.round(h1_f32 * inv_sc), -q_max, q_max).astype(jnp.int8)
            else:
              q_h1_loc = jnp.clip(h1_f32 * inv_sc, -q_max, q_max).astype(jnp.float8_e4m3fn)
            if whole_stream or prefetched_h1 is not None:
              q_h1_rep = q_h1_loc
              s_h1_rep = h1_sc
            else:
              # Barrier prevents GSPMD from hoisting all-gather above f32->s8/fp8.
              # Squeeze trailing dim=1 before AG so TPU does NOT pad (B,L,1) to
              # 128 lanes (which otherwise all-gathers 128x padded zeros!).
              q_h1_loc = _wsc(q_h1_loc, None, "tp", None)
              if h1_sc.shape[0] == 1:
                h1_sc_s = _wsc(h1_sc.reshape(-1), "tp")
                q_h1_loc, h1_sc_s = jax.lax.optimization_barrier((q_h1_loc, h1_sc_s))
                q_h1_rep = _wsc(q_h1_loc, None, None, None)
                s_h1_rep = _wsc(h1_sc_s, None)[None, :, None]
              else:
                h1_sc_s = _wsc(h1_sc[..., 0], None, "tp")
                q_h1_loc, h1_sc_s = jax.lax.optimization_barrier((q_h1_loc, h1_sc_s))
                q_h1_rep = _wsc(q_h1_loc, None, None, None)
                s_h1_rep = _wsc(h1_sc_s, None, None)[:, :, None]
            def _qkv_q(lin, *, apply_act_scale=True):
              if _qkv_i8:
                acc = jax.lax.dot_general(
                    q_h1_rep, lin.weight[...], (((q_h1_rep.ndim - 1,), (1,)), ((), ())),
                    preferred_element_type=jnp.int32).astype(jnp.float32)
              else:
                acc = jax.lax.dot_general(
                    q_h1_rep, lin.weight[...], (((q_h1_rep.ndim - 1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32)
              y = acc * (s_h1_rep * lin.weight_scale[...]) if apply_act_scale else (acc * lin.weight_scale[...])
              return _wsc(y.astype(h1_i.dtype), None, None, "tp")
            # Q and K go directly into RMSNorm (scale-invariant to positive
            # per-token s_h1_rep). Barrier in bf16 BOTH before and after
            # swapaxes(1, 2): before keeps Q/K dots single-output bf16; after
            # prevents norm_k/norm_q from hoisting bf16->f32 above swapaxes
            # while keeping S_i (8-aligned) on the sublane dim (~50 ms/step saved!).
            _tp_d = max(tp, 1) * 128
            if (((not _qkv_i8 and _qkv_fp8_w3d)
                 or (_qkv_i8 and _qkv_i8_w3d))
                and q_h1_rep.ndim == 3
                and q_h1_rep.shape[0] == 1
                and self.attn.head_dim == 128
                and self.attn.to_q.weight[...].shape[0] % _tp_d == 0
                and self.attn.to_k.weight[...].shape[0] % _tp_d == 0
                and self.attn.to_v.weight[...].shape[0] % _tp_d == 0):
              from ...kernels.fp8_cast import fp8_qkv_proj_bhsd
              _q2 = q_h1_rep[0]
              _s1 = s_h1_rep.reshape(-1)
              def _qkv_bhsd(lin, *, apply_act_scale=True):
                _w = lin.weight[...]
                _ws = lin.weight_scale[...]
                if tp > 1 and hasattr(jax, "shard_map"):
                  _P = jax.sharding.PartitionSpec
                  if apply_act_scale:
                    return jax.shard_map(
                        lambda ql, wl, wsl, sl: fp8_qkv_proj_bhsd(
                            ql, wl, wsl, sl, w_is_oi=True,
                            head_dim=128, out_dtype=h1_i.dtype),
                        in_specs=(_P(), _P("tp", None), _P("tp"), _P()),
                        out_specs=_P(None, "tp", None, None),
                        check_vma=False,
                    )(_q2, _w, _ws, _s1)
                  return jax.shard_map(
                      lambda ql, wl, wsl: fp8_qkv_proj_bhsd(
                          ql, wl, wsl, None, w_is_oi=True,
                          head_dim=128, out_dtype=h1_i.dtype),
                      in_specs=(_P(), _P("tp", None), _P("tp")),
                      out_specs=_P(None, "tp", None, None),
                      check_vma=False,
                  )(_q2, _w, _ws)
                return fp8_qkv_proj_bhsd(
                    _q2, _w, _ws, _s1 if apply_act_scale else None,
                    w_is_oi=True, head_dim=128, out_dtype=h1_i.dtype,
                )
              k_sw = jax.lax.optimization_barrier(_qkv_bhsd(self.attn.to_k, apply_act_scale=False))
              v_i = _qkv_bhsd(self.attn.to_v, apply_act_scale=True)
              q_sw = jax.lax.optimization_barrier(_qkv_bhsd(self.attn.to_q, apply_act_scale=False))
            else:
              kx = _qkv_q(self.attn.to_k, apply_act_scale=False)
              vx = _qkv_q(self.attn.to_v, apply_act_scale=True)
              qx = _qkv_q(self.attn.to_q, apply_act_scale=False)
              kx, qx, vx = jax.lax.optimization_barrier((kx, qx, vx))
              k_sw, q_sw = jax.lax.optimization_barrier((
                  jnp.swapaxes(kx.reshape(sh), 1, 2),
                  jnp.swapaxes(qx.reshape(sh), 1, 2),
              ))
              v_i = jnp.swapaxes(vx.reshape(sh), 1, 2)
            k_n = self.attn.norm_k(k_sw)
            q_n = self.attn.norm_q(q_sw)
            k_i = apply_rope_bhsd(k_n, *rope_i, permuted=perm_rope) if rope_i is not None else k_n
            q_i = apply_rope_bhsd(q_n, *rope_i, permuted=perm_rope) if rope_i is not None else q_n
          else:
            h1_rep = h1_i if (whole_stream or prefetched_h1 is not None) else _wsc(h1_i, None, None, None)
            _tp_d = max(tp, 1) * 128
            if (_qkv_bf16_w3d
                and h1_rep.ndim == 3
                and h1_rep.shape[0] == 1
                and self.attn.head_dim == 128
                and _is_plain_linear(self.attn.to_q)
                and _is_plain_linear(self.attn.to_k)
                and _is_plain_linear(self.attn.to_v)
                and self.attn.to_q.weight[...].shape[0] % _tp_d == 0
                and self.attn.to_k.weight[...].shape[0] % _tp_d == 0
                and self.attn.to_v.weight[...].shape[0] % _tp_d == 0):
              _h2 = h1_rep[0]
              def _qkv_bf16_bhsd(lin):
                _w = lin.weight[...]
                _prec = lin.precision
                def _proj(hl, wl):
                  w3 = wl.reshape(wl.shape[0] // 128, 128, wl.shape[1])
                  acc = jax.lax.dot_general(
                      hl, w3, (((1,), (2,)), ((), ())), precision=_prec)
                  return jnp.swapaxes(acc, 0, 1)[None]
                if tp > 1 and hasattr(jax, "shard_map"):
                  _P = jax.sharding.PartitionSpec
                  return jax.shard_map(
                      _proj,
                      in_specs=(_P(), _P("tp", None)),
                      out_specs=_P(None, "tp", None, None),
                      check_vma=False,
                  )(_h2, _w)
                return _proj(_h2, _w)
              k_sw = _qkv_bf16_bhsd(self.attn.to_k)
              v_i = _qkv_bf16_bhsd(self.attn.to_v)
              q_sw = _qkv_bf16_bhsd(self.attn.to_q)
              k_n = self.attn.norm_k(k_sw)
              q_n = self.attn.norm_q(q_sw)
              k_i = apply_rope_bhsd(k_n, *rope_i, permuted=perm_rope) if rope_i is not None else k_n
              q_i = apply_rope_bhsd(q_n, *rope_i, permuted=perm_rope) if rope_i is not None else q_n
            else:
              kx = _wsc(self.attn.to_k(h1_rep), None, None, "tp")
              vx = _wsc(self.attn.to_v(h1_rep), None, None, "tp")
              qx = _wsc(self.attn.to_q(h1_rep), None, None, "tp")
              k_n = self.attn.norm_k(jnp.swapaxes(kx.reshape(sh), 1, 2))
              q_n = self.attn.norm_q(jnp.swapaxes(qx.reshape(sh), 1, 2))
              k_i = apply_rope_bhsd(k_n, *rope_i, permuted=perm_rope) if rope_i is not None else k_n
              v_i = jnp.swapaxes(vx.reshape(sh), 1, 2)
              q_i = apply_rope_bhsd(q_n, *rope_i, permuted=perm_rope) if rope_i is not None else q_n
        ks.append(k_i)
        vs.append(v_i)
        qs.append(q_i)

      # Assemble K and V locally on each chip's heads along axis=2 (already
      # `(B, H, S_i, D)` — zero full-sequence swapaxes copy).
      dyn_kv = true_len is not None and not isinstance(true_len, int)
      trim_len = static_seq_len if dyn_kv else (
          true_len if isinstance(true_len, int) else None
      )
      _use_static_kv = (
          not dyn_kv
          and trim_len is not None
          and getattr(sdpa, "accepts_static_kv_len", False)
          and os.environ.get("DT_JAX_ULY_STATIC_KV", "0") == "1"
      )
      _skv_len = None
      if _use_static_kv:
        K = jnp.concatenate(ks, axis=2)
        V = jnp.concatenate(vs, axis=2)
        if trim_len < K.shape[2]:
          _skv_len = int(trim_len)
      elif trim_len is not None:
        ks_t, vs_t = [], []
        for k_i, v_i, (s_i, e_i, _, _, _) in zip(ks, vs, slab_specs):
          if s_i >= trim_len:
            continue
          if e_i > trim_len:
            keep = trim_len - s_i
            ks_t.append(k_i[:, :, :keep, :])
            vs_t.append(v_i[:, :, :keep, :])
          else:
            ks_t.append(k_i)
            vs_t.append(v_i)
        K = jnp.concatenate(ks_t, axis=2)
        V = jnp.concatenate(vs_t, axis=2)
      else:
        K = jnp.concatenate(ks, axis=2)
        V = jnp.concatenate(vs, axis=2)

      if use_fsdp_qkv and _uly_defer_set:
        # Hold deferred Q A2A(s) until K/V finish so they overlap the first
        # slab's SplashAttention instead of blocking K/V on SparseCore.
        _d_idxs = [_di for _di, _qv in enumerate(qs) if isinstance(_qv, tuple)]
        if _d_idxs:
          _packed = jax.lax.optimization_barrier((K, V, *(qs[_di][1] for _di in _d_idxs)))
          K, V = _packed[0], _packed[1]
          for _dj, _di in enumerate(_d_idxs):
            qs[_di] = _wsc(_packed[2 + _dj], None, "tp", None, None)

      # Under a mathematically proven static Cauchy-Schwarz bound (`static_m`),
      # K-centering and runtime norm reductions are redundant and skipped.
      # Otherwise hoist K-centering and `k_norm_max` ONCE per block.
      _hoist_kv = getattr(sdpa, "accepts_hoisted_kv", False)
      _static_m = self.attn.static_m if _hoist_kv else None
      _static_q_ub = self.attn.static_q_norm_ub if _hoist_kv else None
      k_norm_max = None
      if dyn_kv:
        keep_kv = (jnp.arange(K.shape[2]) < true_len)[None, None, :, None]
        K = jnp.where(keep_kv, K, 0)
        V = jnp.where(keep_kv, V, 0)
        if _hoist_kv and _static_m is None:
          mean_k = jnp.sum(K.astype(jnp.float32), axis=2, keepdims=True) / true_len
          K = jnp.where(keep_kv, K - mean_k.astype(K.dtype), 0)
          k_norm_max = jnp.sqrt(
              (K.astype(jnp.float32) ** 2).sum(axis=-1)
          ).max(axis=(0, 2))
      elif _hoist_kv and _static_m is None:
        if _skv_len is not None:
          K = K - jnp.mean(K[:, :, :_skv_len, :], axis=2, keepdims=True)
          k_norm_max = jnp.sqrt(
              (K[:, :, :_skv_len, :].astype(jnp.float32) ** 2).sum(axis=-1)
          ).max(axis=(0, 2))
        else:
          K = K - jnp.mean(K, axis=2, keepdims=True)
          k_norm_max = jnp.sqrt(
              (K.astype(jnp.float32) ** 2).sum(axis=-1)
          ).max(axis=(0, 2))

      # Phase B: per-slab attention -> to_out -> residual + norm2 + FFN -> residual.
      _slab_sdpa_fn = getattr(sdpa, "for_slab", None)
      _pipe_lag = int(os.environ.get("DT_JAX_QSLAB_PIPE_BARRIER", "0"))
      _do_next_h1 = (next_block is not None and not whole_stream and not use_fsdp_qkv)
      if _do_next_h1:
        if next_mod is None:
          _n_shift_msa, _n_scale_msa = next_block.adaln_proj(temb)[:2]
        else:
          _n_mods = jnp.split(
              next_mod.reshape(-1, 6 * next_block.adaln_proj.hidden_size), 6, axis=-1
          )
          _n_shift_msa, _n_scale_msa = _n_mods[0], _n_mods[1]
        next_h1_reps = []
      else:
        next_h1_reps = None
      _pair_splash = (
          use_fsdp_qkv
          and _ns >= 2
          and _pipe_lag == 0
          and getattr(sdpa, "accepts_keep_heads_out", False)
          and os.environ.get("DT_JAX_ULY_PAIR_SPLASH", "0") == "1"
      )
      _pre_os = None
      if _pair_splash:
        _order = [i for i in range(_ns) if i not in _uly_defer_set] + [
            i for i in range(_ns) if i in _uly_defer_set
        ]
        _pre_os = [None] * _ns
        _prev_i = None
        for _oi in _order:
          _si0, _ei0, _, _, _ = slab_specs[_oi]
          _qi0 = qs[_oi]
          if dyn_kv and _static_m is None:
            _qi0 = jnp.where((jnp.arange(_si0, _ei0) < true_len)[None, None, :, None], _qi0, 0)
          _at0 = _slab_sdpa_fn(_si0, _ei0) if _slab_sdpa_fn is not None else sdpa
          _kw0 = {"kv_len": true_len} if dyn_kv else (
              {"static_kv_len": _skv_len} if _skv_len is not None else {}
          )
          _kw0["keep_heads_out"] = True
          if _static_m is not None:
            _oraw = _at0(_qi0, K, V, pre_centered_k=True, static_m=_static_m,
                         pre_scaled=self.attn.q_pre_scaled, **_kw0)
          elif _hoist_kv:
            _oraw = _at0(_qi0, K, V, pre_centered_k=True, k_norm_max=k_norm_max,
                         q_norm_max=_static_q_ub,
                         pre_scaled=self.attn.q_pre_scaled, **_kw0)
          elif self.attn.q_pre_scaled:
            _oraw = _at0(_qi0, K, V, pre_scaled=True, **_kw0)
          else:
            _oraw = _at0(_qi0, K, V, **_kw0)
          if _prev_i is not None:
            _pp, _oraw = jax.lax.optimization_barrier((_pre_os[_prev_i], _oraw))
            _pre_os[_prev_i] = _pp
          _pre_os[_oi] = _wsc(_oraw, None, None, "tp", None)
          _prev_i = _oi
      out_slabs = []
      for _idx, (x_i, q_i, (s_i, e_i, seg_i, _, idx_i)) in enumerate(zip(xs_normed, qs, slab_specs)):
        if _pipe_lag > 0 and _idx >= _pipe_lag:
          # Optional LHS scheduling cue: complete slab `_idx - _pipe_lag`
          # (forcing earlier all-to-all & next-block h1 all-gather launches)
          # before starting this splash call.
          if _do_next_h1:
            q_i, _prev, _nh1 = jax.lax.optimization_barrier(
                (q_i, out_slabs[_idx - _pipe_lag], next_h1_reps[_idx - _pipe_lag])
            )
            out_slabs[_idx - _pipe_lag] = _prev
            next_h1_reps[_idx - _pipe_lag] = _nh1
          else:
            q_i, _prev = jax.lax.optimization_barrier((q_i, out_slabs[_idx - _pipe_lag]))
            out_slabs[_idx - _pipe_lag] = _prev
        if dyn_kv and _static_m is None:
          q_i = jnp.where((jnp.arange(s_i, e_i) < true_len)[None, None, :, None], q_i, 0)
        _attn = _slab_sdpa_fn(s_i, e_i) if _slab_sdpa_fn is not None else sdpa
        _kv_kw = {"kv_len": true_len} if dyn_kv else (
            {"static_kv_len": _skv_len} if _skv_len is not None else {}
        )
        if _pre_os is not None:
          o_i = _pre_os[_idx]
        elif _static_m is not None:
          o_i = _attn(q_i, K, V, pre_centered_k=True, static_m=_static_m,
                      pre_scaled=self.attn.q_pre_scaled, **_kv_kw)
        elif _hoist_kv:
          o_i = _attn(q_i, K, V, pre_centered_k=True, k_norm_max=k_norm_max,
                      q_norm_max=_static_q_ub,
                      pre_scaled=self.attn.q_pre_scaled, **_kv_kw)
        elif self.attn.q_pre_scaled:
          o_i = _attn(q_i, K, V, pre_scaled=True, **_kv_kw)
        else:
          o_i = _attn(q_i, K, V, **_kv_kw)
        if use_fsdp_out_q and _uly_o_quant and o_i.shape[0] == 1:
          o_3d = _wsc(o_i[0].astype(x_i.dtype), None, "tp", None)
          _o_i8 = (w_out.dtype == jnp.int8)
          _tp_l = max(tp, 1) * 128
          if (_to_out_fp8_pallas
              and w_out.dtype == jnp.float8_e4m3fn
              and o_3d.dtype == jnp.bfloat16
              and o_3d.shape[-1] == 128
              and 1 <= o_3d.shape[0] <= 128
              and o_3d.shape[1] >= _tp_l
              and o_3d.shape[1] % _tp_l == 0):
            from ...kernels.fp8_cast import fp8_to_out_quant_pallas
            if tp > 1 and hasattr(jax, "shard_map"):
              _P = jax.sharding.PartitionSpec
              _qo2, _o_sc = jax.shard_map(
                  fp8_to_out_quant_pallas,
                  in_specs=(_P(None, "tp", None),),
                  out_specs=(_P("tp", None), _P("tp", None)),
                  check_vma=False,
              )(o_3d)
            else:
              _qo2, _o_sc = fp8_to_out_quant_pallas(o_3d)
            _o_pref = jnp.float32
          else:
            _o_qmax = jnp.float32(127.0) if _o_i8 else jnp.float32(448.0)
            _o_rmax = jnp.maximum(
                jnp.max(jnp.abs(o_3d), axis=(0, 2)).astype(jnp.float32),
                jnp.float32(1e-12),
            )
            _o_sc = (_o_rmax / _o_qmax)[:, None]
            _o_inv = (_o_qmax / _o_rmax)[None, :, None]
            if _o_i8:
              _qo = jnp.clip(
                  jnp.round(o_3d.astype(jnp.float32) * _o_inv), -_o_qmax, _o_qmax
              ).astype(jnp.int8)
              _o_pref = jnp.int32
            else:
              _qo = jnp.clip(
                  o_3d.astype(jnp.float32) * _o_inv, -_o_qmax, _o_qmax
              ).astype(jnp.float8_e4m3fn)
              _o_pref = jnp.float32
            _qo2 = jnp.swapaxes(_qo, 0, 1).reshape(o_3d.shape[1], -1)
          _o_acc = jax.lax.dot_general(
              _qo2, w_out, (((1,), (1,)), ((), ())),
              preferred_element_type=_o_pref,
          ).astype(jnp.float32)
          att_i = _wsc((_o_acc * _o_sc * ws_out).astype(x_i.dtype)[None, :, :],
                       None, "tp", None)
        else:
          o_i = jnp.swapaxes(o_i, 1, 2).reshape(x_i.shape[:-1] + (-1,))
          if use_fsdp_out_q:
            att_i = _wsc(_dot_nt_q(_wsc(o_i.astype(x_i.dtype), None, "tp", None), w_out, ws_out),
                         None, "tp", None)
          elif use_fsdp_out:
            att_i = _wsc(_dot_nt(_wsc(o_i.astype(x_i.dtype), None, "tp", None), w_out),
                         None, "tp", None)
          else:
            att_i = _wsc(self.attn.to_out(o_i.astype(x_i.dtype)), *stream_spec)
        x_i = _wsc(
            x_i + apply_slab(att_i, seg_i, idx_i,
                             lambda t, ix, ii: t * rows_slab(gate_msa, ix, ii)),
            *stream_spec)
        h2_i = _wsc(
            apply_slab(
                self.norm2(x_i), seg_i, idx_i,
                lambda t, ix, ii: t * (1.0 + rows_slab(scale_mlp, ix, ii)) + rows_slab(shift_mlp, ix, ii)),
            *stream_spec)
        if use_fsdp_ffn_q:
          y_ff = _wsc(_dot_nt_q(h2_i, w_ff_proj, ws_ff_proj), None, "tp", None)
          val_ff, gate_ff = jnp.split(y_ff, 2, axis=-1)
          ff_i = _wsc(_dot_nt_q(val_ff * jax.nn.silu(gate_ff), w_ff_out, ws_ff_out),
                      None, "tp", None)
        elif use_fsdp_ffn:
          y_ff = _wsc(_dot_nt(h2_i, w_ff_proj), None, "tp", None)
          val_ff, gate_ff = jnp.split(y_ff, 2, axis=-1)
          ff_i = _wsc(_dot_nt(val_ff * jax.nn.silu(gate_ff), w_ff_out),
                      None, "tp", None)
        else:
          h2_in = (h2_i if (whole_stream or getattr(self.ff, "seq_sharded_input", False))
                   else _wsc(h2_i, None, None, None))
          ff_i = _wsc(self.ff(h2_in), *stream_spec)
        x_i = _wsc(
            x_i + apply_slab(ff_i, seg_i, idx_i,
                             lambda t, ix, ii: t * rows_slab(gate_mlp, ix, ii)),
            *stream_spec)
        out_slabs.append(x_i)
        if _do_next_h1:
          nh1_i = apply_slab(
              next_block.norm1(x_i), seg_i, idx_i,
              lambda t, ix, ii: t * (1.0 + rows_slab(_n_scale_msa, ix, ii)) + rows_slab(_n_shift_msa, ix, ii))
          next_h1_reps.append(_wsc(nh1_i, None, None, None))
      if _do_next_h1:
        return out_slabs, next_h1_reps
      return out_slabs

  class TokenRefinerBlock(nnx.Module):
    """Plain pre-norm block over the text stream. No AdaLN, no rotary."""

    def __init__(self, hidden_size, heads, head_dim, ffn_dim, norm_eps,
                 qk_norm_eps, *, dtype=jnp.bfloat16, rngs=None):
      self.norm1 = RMSNorm(hidden_size, norm_eps, dtype=dtype, rngs=rngs)
      self.attn = Attention(hidden_size, heads, head_dim, qk_norm_eps,
                            dtype=dtype, rngs=rngs)
      self.norm2 = RMSNorm(hidden_size, norm_eps, dtype=dtype, rngs=rngs)
      self.ff = FeedForward(hidden_size, ffn_dim, dtype=dtype, rngs=rngs)

    def __call__(self, x, sdpa=None, text_len=None):
      if _tp_size() > 1 and os.environ.get("DT_JAX_QKV_MODE", "").strip().lower() == "fsdp":
        x = _wsc(x, None, None, None)
        a = _wsc(self.attn(_wsc(self.norm1(x), None, None, None), None, sdpa, text_len),
                 None, None, None)
        x = _wsc(x + a, None, None, None)
        f = _wsc(self.ff(_wsc(self.norm2(x), None, None, None)), None, None, None)
        return _wsc(x + f, None, None, None)
      x = x + self.attn(self.norm1(x), None, sdpa, text_len)
      return x + self.ff(self.norm2(x))

  class TokenRefiner(nnx.Module):
    def __init__(self, hidden_size, heads, head_dim, ffn_dim, layers,
                 norm_eps, qk_norm_eps, final_norm_eps, *,
                 dtype=jnp.bfloat16, rngs=None):
      self.refiner_blocks = nnx.List([
          TokenRefinerBlock(hidden_size, heads, head_dim, ffn_dim, norm_eps,
                            qk_norm_eps, dtype=dtype, rngs=rngs)
          for _ in range(layers)])
      self.final_norm = RMSNorm(hidden_size, final_norm_eps, dtype=dtype,
                                rngs=rngs)

    def __call__(self, x, sdpa=None, text_len=None):
      for block in self.refiner_blocks:
        x = block(x, sdpa, text_len)
      return self.final_norm(x)

  class AdaLNOut(nnx.Module):
    """Final norm, shift and scale selected per row by its timestep."""

    def __init__(self, hidden_size, time_embed_dim, eps, *,
                 dtype=jnp.bfloat16, rngs=None):
      self.norm = RMSNorm(hidden_size, eps, dtype=dtype, rngs=rngs)
      self.linear = Linear(time_embed_dim, 2 * hidden_size, bias=True,
                           dtype=dtype, rngs=rngs)

    def __call__(self, x, temb, timestep_indices):
      activated = jax.nn.silu(temb.astype(jnp.float32))
      shift, scale = jnp.split(
          self.linear(activated.astype(self.linear.weight[...].dtype)), 2, -1)
      x = self.norm(x)
      # Optional debug dump (DT_DUMP_BLOCKS) of the final modulation inputs.
      if os.environ.get("DT_DUMP_BLOCKS"):
        jax.debug.callback(functools.partial(_blk_save, "ada_temb"), temb)
        jax.debug.callback(functools.partial(_blk_save, "ada_normed"), x)
        jax.debug.callback(functools.partial(_blk_save, "ada_scale"), scale)
        jax.debug.callback(functools.partial(_blk_save, "ada_shift"), shift)
        jax.debug.callback(functools.partial(_blk_save, "ada_tsidx"),
                           timestep_indices.astype(jnp.float32))
      return (x * (1.0 + jnp.take(scale, timestep_indices, axis=0))
              + jnp.take(shift, timestep_indices, axis=0))

  def rope_angles(position_ids, rope_freq_dim=16, rope_theta=10000.0):
    """`(seq, 3)` coordinates to `cos`/`sin` of `(seq, 6 * rope_freq_dim)`.

    One `inv_freq` serves all three axes; the three blocks are
    concatenated and then concatenated with themselves, so `rotate_half`
    turns `2 * 3 * rope_freq_dim` = 96 of the 128 head channels.
    """
    inv = 1.0 / (rope_theta ** (
        jnp.arange(0, 2 * rope_freq_dim, 2, dtype=jnp.float32)
        / (2 * rope_freq_dim)))
    freqs = position_ids.astype(jnp.float32)[..., None] * inv.reshape(1, 1, -1)
    freqs = jnp.concatenate(
        [freqs[:, 0], freqs[:, 1], freqs[:, 2]], axis=-1)
    freqs = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(freqs), jnp.sin(freqs)

  def timestep_embedding(timestep, channels=256):
    """`Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0)`.

    Cosines first, then sines -- the flip is not cosmetic, it decides
    which half of the embedding the MLP's first column sees.
    """
    half = channels // 2
    exponent = -math.log(10000.0) * jnp.arange(half, dtype=jnp.float32)
    emb = jnp.exp(exponent / half)
    emb = timestep.astype(jnp.float32)[:, None] * emb[None, :]
    return jnp.concatenate([jnp.cos(emb), jnp.sin(emb)], axis=-1)

  class TimestepEmbedder(nnx.Module):
    """`TimestepEmbedding`: linear, SiLU, linear. float32 in the checkpoint."""

    def __init__(self, in_channels, hidden, out_dim, *, dtype=jnp.float32,
                 rngs=None):
      self.linear_1 = Linear(in_channels, hidden, bias=True, dtype=dtype,
                             rngs=rngs, precision=jax.lax.Precision.HIGHEST)
      self.linear_2 = Linear(hidden, out_dim, bias=True, dtype=dtype,
                             rngs=rngs, precision=jax.lax.Precision.HIGHEST)

    def __call__(self, x):
      return self.linear_2(jax.nn.silu(self.linear_1(x)))

  class Transformer(nnx.Module):
    """The whole stack over one packed sequence.

    The checkpoint is mixed precision and it matters: `proj_in`,
    `audio_proj_in`, `time_embedder`, `proj_out` and `audio_proj_out`
    are float32 while `context_embedder` and the fifty blocks are
    bfloat16. The text stream's dtype is what the packed buffer takes.
    """

    def __init__(self, *, num_attention_heads=56, attention_head_dim=128,
                 hidden_size=5376, num_layers=50, num_refiner_layers=2,
                 ffn_dim=14336, in_channels=24, audio_in_channels=32,
                 patch_size=(1, 2, 2), text_dim=5120, freq_dim=256,
                 time_embed_hidden_dim=5376, time_embed_dim=2688,
                 rope_freq_dim=16, rope_theta=10000.0, norm_eps=1e-5,
                 qk_norm_eps=1e-5, final_norm_eps=1e-5, num_pdd_heads=0,
                 dtype=jnp.bfloat16, rngs=None):
      patch = patch_size[0] * patch_size[1] * patch_size[2]
      video_patch_dim = in_channels * patch
      self.freq_dim = freq_dim
      self.rope_freq_dim = rope_freq_dim
      self.rope_theta = rope_theta
      self.permuted_rope = False
      self.proj_in = Linear(video_patch_dim, hidden_size, bias=True,
                            dtype=jnp.float32, rngs=rngs)
      self.audio_proj_in = (
          Linear(audio_in_channels, hidden_size, bias=True,
                 dtype=jnp.float32, rngs=rngs)
          if audio_in_channels else None
      )
      self.context_embedder = Linear(text_dim, hidden_size, bias=True,
                                     dtype=dtype, rngs=rngs)
      self.time_embedder = TimestepEmbedder(freq_dim, time_embed_hidden_dim,
                                            time_embed_dim, rngs=rngs)
      self.token_refiner = TokenRefiner(
          hidden_size, num_attention_heads, attention_head_dim, ffn_dim,
          num_refiner_layers, norm_eps, qk_norm_eps, final_norm_eps,
          dtype=dtype, rngs=rngs)
      self.transformer_blocks = nnx.List([
          Block(hidden_size, num_attention_heads, attention_head_dim,
                ffn_dim, time_embed_dim, norm_eps, qk_norm_eps,
                dtype=dtype, rngs=rngs)
          for _ in range(num_layers)])
      self.norm_out = AdaLNOut(hidden_size, time_embed_dim, final_norm_eps,
                               dtype=dtype, rngs=rngs)
      if num_pdd_heads > 0:
        self.proj_out = None
        self.pdd_proj_out = nnx.List([
            Linear(hidden_size, video_patch_dim, bias=True,
                   dtype=jnp.float32, rngs=rngs)
            for _ in range(num_pdd_heads)
        ])
      else:
        self.proj_out = Linear(hidden_size, video_patch_dim, bias=True,
                               dtype=jnp.float32, rngs=rngs)
        self.pdd_proj_out = None
      self.audio_proj_out = (
          Linear(hidden_size, audio_in_channels, bias=True,
                 dtype=jnp.float32, rngs=rngs)
          if audio_in_channels else None
      )

    def prepare_static(self, text, position_ids, sdpa=None, text_len=None):
      """Precompute step-invariant padded RoPE `(cos, sin)` and refined text embeddings."""
      seq = position_ids.shape[0]
      padded = -(-seq // PAD_SEQUENCE_TO) * PAD_SEQUENCE_TO if PAD_SEQUENCE_TO else seq
      rope = rope_angles(position_ids, self.rope_freq_dim, self.rope_theta)
      if padded != seq:
        extra = padded - seq
        rope = (jnp.pad(rope[0], ((0, extra), (0, 0)), constant_values=1.0),
                jnp.pad(rope[1], ((0, extra), (0, 0)), constant_values=0.0))
      if self.permuted_rope and rope[0].shape[-1] == 96:
        rope = _permute_rope_tables(*rope)
      elif FULL_LANE_ROPE and rope[0].shape[-1] == 96:
        rope = _pad_rope_tables_128(*rope)
      text_embeds = self.context_embedder(
          text.astype(self.context_embedder.weight[...].dtype))
      text_embeds = self.token_refiner(text_embeds, sdpa, text_len)
      return rope, text_embeds

    def __call__(self, video, audio, text, timestep, timestep_indices,
                 token_tags, position_ids, video_indices, audio_indices,
                 text_indices, sdpa=None, segments=None, seq_len=None,
                 text_len=None, adaln_mods=None, pdd_step=None, scan_blocks=None,
                 video_contiguous=False, precomputed_rope=None,
                 precomputed_text=None, text_then_video=False):
      """`seq_len` / `text_len` (optional, traced scalars): true lengths of
      the packed sequence / text. When given, inputs use bucketed shapes and
      attention masks by the true length (`jax_server`)."""
      seq = position_ids.shape[0]
      # Everything outside attention is row-independent, so the stack may
      # run on a rounded-up sequence and the extra rows are dropped at
      # the end by `video_indices`/`audio_indices`, which never name them.
      padded = seq
      if PAD_SEQUENCE_TO:
        padded = -(-seq // PAD_SEQUENCE_TO) * PAD_SEQUENCE_TO
      if precomputed_rope is not None:
        rope = precomputed_rope
      else:
        rope = rope_angles(position_ids, self.rope_freq_dim, self.rope_theta)
      if padded != seq:
        if segments is not None:
          # The padded rows sit at the end, where the bulk run is, so
          # extending its stop is all the runs need.
          *rest, (start, _, index) = segments
          segments = (*rest, (start, padded, index))
        extra = padded - seq
        if precomputed_rope is None:
          # cos 1 / sin 0 is the identity rotation, so the padded rows stay
          # whatever the zero buffer and their modulation make them.
          rope = (jnp.pad(rope[0], ((0, extra), (0, 0)), constant_values=1.0),
                  jnp.pad(rope[1], ((0, extra), (0, 0)), constant_values=0.0))
        timestep_indices = jnp.pad(timestep_indices, (0, extra))
        token_tags = jnp.pad(token_tags, (0, extra))
      if precomputed_rope is None and self.permuted_rope and rope[0].shape[-1] == 96:
        rope = _permute_rope_tables(*rope)
      elif precomputed_rope is None and FULL_LANE_ROPE and rope[0].shape[-1] == 96:
        rope = _pad_rope_tables_128(*rope)

      video_embeds = self.proj_in(video.astype(jnp.float32))
      if precomputed_text is not None:
        text_embeds = precomputed_text
      else:
        text_embeds = self.context_embedder(
            text.astype(self.context_embedder.weight[...].dtype))
        text_embeds = self.token_refiner(text_embeds, sdpa, text_len)

      dtype = text_embeds.dtype
      if text_then_video and audio is None:
        _parts = [text_embeds, video_embeds.astype(dtype)]
        _rem_p = padded - (text_embeds.shape[1] + video_embeds.shape[1])
        if _rem_p > 0:
          _parts.append(jnp.zeros((text_embeds.shape[0], _rem_p, text_embeds.shape[-1]), dtype))
        x = jnp.concatenate(_parts, axis=1)
      else:
        x = jnp.zeros((text_embeds.shape[0], padded, text_embeds.shape[-1]),
                      dtype)
        x = x.at[:, text_indices].set(text_embeds)
        if video_contiguous:
          # The image rows are one block starting at `video_indices[0]`: a
          # dynamic-update-slice instead of a scatter (a much smaller program
          # for the TPU backend to generate).
          x = jax.lax.dynamic_update_slice(
              x, video_embeds.astype(dtype), (0, video_indices[0], 0))
        else:
          x = x.at[:, video_indices].set(video_embeds.astype(dtype))
      if self.audio_proj_in is not None and audio is not None:
        audio_embeds = self.audio_proj_in(audio.astype(jnp.float32))
        x = x.at[:, audio_indices].set(audio_embeds.astype(dtype))

      temb = self.time_embedder(
          timestep_embedding(timestep, self.freq_dim))
      adaln_indices = timestep_indices * MODALITY_NUM + token_tags

      if os.environ.get("DT_DUMP_BLOCKS"):
        jax.debug.callback(functools.partial(_blk_save, "x0"), x)
        jax.debug.callback(functools.partial(_blk_save, "temb"), temb)
      _barrier = (_tp_size() <= 2
                  or os.environ.get("DT_BLOCK_BARRIER") == "1")
      if scan_blocks is not None:
        # `(block_graph, stacked_states)`: the 50 blocks as one `scan` body,
        # so XLA compiles one block instead of fifty (image server).
        block_graph, stacked = scan_blocks
        true_len = seq if seq_len is None else seq_len

        def body(h, xs):
          st, m = xs
          blk = nnx.merge(block_graph, st)
          return blk(h, temb, adaln_indices, rope, sdpa, segments, true_len, m), None
        x, _ = jax.lax.scan(body, x, (stacked, adaln_mods))
      _qslab_k = int(os.environ.get("DT_JAX_QSLAB", "0"))
      _qslab_custom = os.environ.get("DT_JAX_QSLAB_SIZES", "").strip()
      _qslab_align = int(os.environ.get("DT_JAX_QSLAB_ALIGN", "2048"))
      _b0_out = self.transformer_blocks[0].attn.to_out if self.transformer_blocks else None
      _quant_weights = (_b0_out is not None and _b0_out.weight_scale is not None
                        and _b0_out.weight_scale[...] is not None)
      _q_qslab_ok = (
          _quant_weights
          and (
              (_b0_out.weight[...].dtype == jnp.float8_e4m3fn
               and os.environ.get("DT_JAX_QSLAB_FP8", "1") == "1")
              or (_b0_out.weight[...].dtype == jnp.int8
                  and INT8_ACT
                  and os.environ.get("DT_JAX_QSLAB_INT8", "1") == "1")
          )
      )
      _qkv_mode = os.environ.get("DT_JAX_QKV_MODE", "tp").strip().lower()
      _whole_stream = (_STREAM == "whole") or (_qkv_mode == "whole")
      _allow_k1 = (_qkv_mode == "fsdp" and not _whole_stream and _qslab_k == 1)
      _qslab_ok = (
          (_qslab_k > 1 or _allow_k1 or bool(_qslab_custom))
          and _tp_size() > 1
          and scan_blocks is None
          and sdpa is not None
          and (seq_len is None or getattr(sdpa, "accepts_kv_len", False))
          and padded >= (1 if _allow_k1 else 2) * _qslab_align
          and (padded % _qslab_align == 0 or bool(_qslab_custom))
          and os.environ.get("DT_PALLAS_FFN") != "1"
          and (not _quant_weights or _q_qslab_ok or os.environ.get("DT_JAX_QSLAB_FORCE") == "1")
      )
      if _qslab_ok:
        _slab_carry = (os.environ.get("DT_JAX_SLAB_CARRY", "1") == "1")
        _ffn_tp = os.environ.get("DT_JAX_FFN_TP", "0") == "1"
        _qslab_sched = os.environ.get("DT_JAX_QSLAB_SCHEDULE", "flat")
        _bounds = _make_qslabs(padded, _qslab_k, _qslab_align, _qslab_custom,
                               _qslab_sched)
        _slab_specs = tuple(
            (s_i, e_i, _slice_segments(segments, s_i, e_i),
             None if rope is None else (rope[0][s_i:e_i], rope[1][s_i:e_i]),
             adaln_indices[s_i:e_i])
            for s_i, e_i in _bounds
        )
        _stream_spec = (None, None, None) if _whole_stream else (None, "tp", None)
        if not _whole_stream and os.environ.get("DT_JAX_REPL_X0", "1") == "1":
          # Build initial packed `x` replicated so slicing into 6 sequence-sharded
          # slabs is a pure local slice with zero TC collective-permute ops.
          x = _wsc(x, None, None, None)
          if os.environ.get("DT_JAX_REPL_X0_BAR", "0") in ("1", "2"):
            x = jax.lax.optimization_barrier(x)
        if (not _whole_stream
            and os.environ.get("DT_JAX_REPL_X0_BAR", "0") == "2"
            and all((e_i - s_i) % _tp_size() == 0 for s_i, e_i in _bounds)):
          _P = jax.sharding.PartitionSpec
          _tp_n = _tp_size()
          _x_slabs = [
              jax.shard_map(
                  lambda _t, _s=s_i, _l=(e_i - s_i) // _tp_n: jax.lax.dynamic_slice_in_dim(
                      _t, _s + jax.lax.axis_index("tp") * _l, _l, axis=1),
                  in_specs=_P(), out_specs=_P(None, "tp", None), check_vma=False,
              )(x)
              for s_i, e_i in _bounds
          ]
        else:
          _x_slabs = [_wsc(x[:, s_i:e_i, :], *_stream_spec) for s_i, e_i in _bounds]
        _xblk_h1_jax = (
            _slab_carry
            and not _whole_stream
            and _qkv_mode == "tp"
            and os.environ.get("DT_JAX_XBLK_H1_PREFETCH", "0") == "1"
        )
        _pref_h1 = None
        _n_blks = len(self.transformer_blocks)
        for _i, block in enumerate(self.transformer_blocks):
          if _barrier and _i > 0:
            _x_slabs = jax.lax.optimization_barrier(_x_slabs)
          _nxt_blk = (
              self.transformer_blocks[_i + 1]
              if (_xblk_h1_jax and _i + 1 < _n_blks) else None
          )
          _nxt_mod = (
              None if (_nxt_blk is None or adaln_mods is None)
              else adaln_mods[_i + 1]
          )
          _res = block.call_slabs(
              _x_slabs, _slab_specs, temb, adaln_indices, rope, sdpa,
              seq if seq_len is None else seq_len,
              None if adaln_mods is None else adaln_mods[_i],
              qkv_mode=_qkv_mode, whole_stream=_whole_stream, ffn_tp=_ffn_tp,
              static_seq_len=seq, prefetched_h1=_pref_h1,
              next_block=_nxt_blk, next_mod=_nxt_mod)
          if _nxt_blk is not None:
            _x_slabs, _pref_h1 = _res
          else:
            _x_slabs = _res
            _pref_h1 = None
          if not _slab_carry and _i + 1 < _n_blks:
            _x_full = jnp.concatenate(_x_slabs, axis=1)
            _x_slabs = [_wsc(_x_full[:, s_i:e_i, :], *_stream_spec) for s_i, e_i in _bounds]
        if (not _whole_stream and len(_x_slabs) > 1
            and self.pdd_proj_out is not None and self.audio_proj_out is None
            and not os.environ.get("DT_DUMP_BLOCKS")
            and os.environ.get("DT_JAX_SLAB_EPILOGUE", "0") == "1"):
          idx = 0 if pdd_step is None else pdd_step
          w = jnp.stack([h.weight[...] for h in self.pdd_proj_out])[idx]
          b = jnp.stack([h.bias[...] for h in self.pdd_proj_out])[idx]
          _v_slabs = []
          for _xi, (_si, _ei) in zip(_x_slabs, _bounds):
            _xn = self.norm_out(_xi, temb, timestep_indices[_si:_ei]).astype(jnp.float32)
            _vo = jnp.einsum("...i,oi->...o", _xn, w.astype(_xn.dtype)) + b.astype(_xn.dtype)
            _v_slabs.append(_wsc(_vo, None, None, None))
          vid_out = jnp.concatenate(_v_slabs, axis=1)
          if video_contiguous:
            return jax.lax.dynamic_slice_in_dim(
                vid_out, video_indices[0], video_indices.shape[0], axis=1)
          return jnp.take(vid_out, video_indices, axis=1)
        x = jnp.concatenate(_x_slabs, axis=1)
      else:
        for _i, block in enumerate(self.transformer_blocks if scan_blocks is None else ()):
          if _barrier and _i > 0:
            x, temb, adaln_indices = jax.lax.optimization_barrier(
                (x, temb, adaln_indices))
          x = block(x, temb, adaln_indices, rope, sdpa, segments,
                    seq if seq_len is None else seq_len,
                    None if adaln_mods is None else adaln_mods[_i],
                    static_seq_len=seq)
          if os.environ.get("DT_DUMP_BLOCKS") and _i in (0, 4, 9, 19, 29, 39,
                                                         49):
            jax.debug.callback(functools.partial(_blk_save, f"b{_i:02d}"), x)

      x = self.norm_out(x, temb, timestep_indices).astype(jnp.float32)
      if os.environ.get("DT_DUMP_BLOCKS"):
        jax.debug.callback(functools.partial(_blk_save, "normout"), x)
      if self.pdd_proj_out is not None:
        idx = 0 if pdd_step is None else pdd_step
        w = jnp.stack([h.weight[...] for h in self.pdd_proj_out])[idx]
        b = jnp.stack([h.bias[...] for h in self.pdd_proj_out])[idx]
        vid_out = jnp.einsum("...i,oi->...o", x, w.astype(x.dtype)) + b.astype(x.dtype)
      else:
        vid_out = self.proj_out(x)
      vid_out = jnp.take(vid_out, video_indices, axis=1)
      if self.audio_proj_out is None:
        return vid_out
      return (vid_out, jnp.take(self.audio_proj_out(x), audio_indices, axis=1))

  return Block, Transformer


# --------------------------------------------------------------------------
# numerical equivalence against diffusers
# --------------------------------------------------------------------------


def _torch_block(config, dtype):
  import torch
  from diffusers.models.transformers import transformer_minimax_h3 as h3

  block = h3.MiniMaxH3TransformerBlock(**config)
  return block.to(dtype).eval()


def test_block(verbose=True):
  """One block, random weights, JAX against PyTorch on CPU."""
  import jax.numpy as jnp
  import numpy as np
  import torch
  from flax import nnx

  # Small enough to run on a laptop, same structure as the real thing.
  config = dict(hidden_size=128, num_attention_heads=4, attention_head_dim=32,
                ffn_dim=256, time_embed_dim=64, norm_eps=1e-5,
                qk_norm_eps=1e-5)
  torch.manual_seed(0)
  reference = _torch_block(config, torch.float32)

  Block, _ = _build_modules()
  ours = Block(**config, dtype=jnp.float32, rngs=nnx.Rngs(0))

  # The checkpoint names map one-to-one apart from the feed-forward, which
  # diffusers nests as `ff.net.0.proj` and `ff.net.2`.
  renames = {"ff.net.0.proj": "ff.proj", "ff.net.2": "ff.out",
             "attn.to_out.0": "attn.to_out"}
  state = dict(reference.named_parameters())
  for name, tensor in state.items():
    target = name
    for old, new in renames.items():
      target = target.replace(old, new)
    node = ours
    for part in target.split(".")[:-1]:
      node = getattr(node, part)
    leaf = target.split(".")[-1]
    getattr(node, leaf)[...] = jnp.asarray(
        tensor.detach().float().numpy(), jnp.float32)

  seq, timesteps = 16, 2
  rotary = 2 * (config["attention_head_dim"] // 4)   # an even, smaller dim
  rng = np.random.default_rng(0)
  x = rng.standard_normal((1, seq, config["hidden_size"]), np.float32)
  temb = rng.standard_normal((timesteps, config["time_embed_dim"]), np.float32)
  cos = rng.standard_normal((seq, rotary), np.float32)
  sin = rng.standard_normal((seq, rotary), np.float32)
  tags = rng.integers(0, MODALITY_NUM, seq)
  steps = rng.integers(0, timesteps, seq)
  indices = (steps * MODALITY_NUM + tags).astype(np.int32)

  with torch.no_grad():
    want = reference(
        torch.from_numpy(x), torch.from_numpy(temb),
        torch.from_numpy(indices).long(),
        (torch.from_numpy(cos), torch.from_numpy(sin)),
    ).numpy()
  got = np.asarray(ours(
      jnp.asarray(x), jnp.asarray(temb), jnp.asarray(indices),
      (jnp.asarray(cos), jnp.asarray(sin)),
  ))

  diff = np.abs(want - got)
  scale = np.abs(want).mean()
  ok = diff.max() < 2e-4 * max(scale, 1.0)
  if verbose:
    print(f"  block {str(want.shape):18s} max|diff| {diff.max():.3e}  "
          f"relative {diff.max() / scale:.3e}  "
          + ("MATCH" if ok else "MISMATCH"))
  return ok


def test_transformer(verbose=True):
  """The whole stack at a small config, JAX against diffusers on CPU."""
  import jax.numpy as jnp
  import numpy as np
  import torch
  from flax import nnx
  from diffusers.models.transformers import transformer_minimax_h3 as h3

  config = dict(num_attention_heads=4, attention_head_dim=32, hidden_size=128,
                num_layers=2, num_refiner_layers=1, ffn_dim=256,
                in_channels=8, audio_in_channels=6, patch_size=(1, 2, 2),
                text_dim=64, freq_dim=32, time_embed_hidden_dim=128,
                time_embed_dim=64, rope_freq_dim=4, rope_theta=10000.0,
                norm_eps=1e-5, qk_norm_eps=1e-5, final_norm_eps=1e-5)
  torch.manual_seed(0)
  reference = h3.MiniMaxH3Transformer3DModel(**config).to(torch.float32).eval()

  _, Transformer = _build_modules()
  ours = Transformer(**config, dtype=jnp.float32, rngs=nnx.Rngs(0))

  renames = (("ff.net.0.proj", "ff.proj"), ("ff.net.2", "ff.out"),
             ("attn.to_out.0", "attn.to_out"))
  for name, tensor in reference.named_parameters():
    target = name
    for old, new in renames:
      target = target.replace(old, new)
    node = ours
    for part in target.split(".")[:-1]:
      node = node[int(part)] if part.isdigit() else getattr(node, part)
    getattr(node, target.split(".")[-1])[...] = jnp.asarray(
        tensor.detach().float().numpy(), jnp.float32)

  n_video, n_audio, n_text, n_steps = 12, 5, 4, 2
  seq = n_video + n_audio + n_text
  patch = config["in_channels"] * 4
  rng = np.random.default_rng(0)
  video = rng.standard_normal((1, n_video, patch), np.float32)
  audio = rng.standard_normal((1, n_audio, config["audio_in_channels"]),
                              np.float32)
  text = rng.standard_normal((1, n_text, config["text_dim"]), np.float32)
  timestep = rng.random(n_steps).astype(np.float32)
  order = rng.permutation(seq)
  text_i = np.sort(order[:n_text]).astype(np.int32)
  video_i = np.sort(order[n_text:n_text + n_video]).astype(np.int32)
  audio_i = np.sort(order[n_text + n_video:]).astype(np.int32)
  tags = np.zeros(seq, np.int32)
  tags[text_i], tags[audio_i] = 1, 2
  steps = rng.integers(0, n_steps, seq).astype(np.int32)
  pos = rng.integers(0, 7, (seq, 3)).astype(np.int32)

  t = torch.from_numpy
  with torch.no_grad():
    want_v, want_a = reference(
        t(video), t(audio), t(text), t(timestep), t(steps).long(),
        t(tags).long(), t(pos).long(), t(video_i).long(), t(audio_i).long(),
        t(text_i).long(), return_dict=False)
  got_v, got_a = ours(
      jnp.asarray(video), jnp.asarray(audio), jnp.asarray(text),
      jnp.asarray(timestep), jnp.asarray(steps), jnp.asarray(tags),
      jnp.asarray(pos), jnp.asarray(video_i), jnp.asarray(audio_i),
      jnp.asarray(text_i))

  ok = True
  for label, want, got in (("video", want_v.numpy(), np.asarray(got_v)),
                           ("audio", want_a.numpy(), np.asarray(got_a))):
    diff = np.abs(want - got)
    scale = np.abs(want).mean()
    here = diff.max() < 2e-4 * max(scale, 1.0)
    ok &= here
    if verbose:
      print(f"  {label:<6}{str(want.shape):18s} max|diff| {diff.max():.3e}  "
            f"relative {diff.max() / scale:.3e}  "
            + ("MATCH" if here else "MISMATCH"))
  return ok


# --------------------------------------------------------------------------
# the checkpoint
# --------------------------------------------------------------------------

# Where our names differ from the checkpoint's. Only the feed-forward and
# the attention output do: diffusers nests them in `net`/`to_out` lists.
_RENAMES = (
    ("ff.net.0.proj", "ff.proj"),
    ("ff.net.2", "ff.out"),
    ("attn.to_out.0", "attn.to_out"),
)


def find_snapshot(repo="MiniMaxAI/MiniMax-H3"):
  """The local snapshot directory of `repo` (see `diffusers_tpu.hub.local_snapshot`)."""
  from ...hub import local_snapshot

  return local_snapshot(repo)


def build_sharded(mesh, dtype=None, config=None):
  """A model whose parameters are only ever allocated sharded.

  Constructing it the plain way allocates every `jnp.zeros` on device 0
  first -- 62 GB of it at the shipped config -- and the chip is out of
  memory before a single weight is read. `nnx.eval_shape` builds the
  tree abstractly, and each parameter is then materialised straight
  into its shard.
  """
  import jax
  import jax.numpy as jnp
  from flax import nnx
  from ...distributed import make_global_array

  _, Transformer = _build_modules()
  dtype = dtype or jnp.bfloat16
  config = config or CONFIG_FULL
  model = nnx.eval_shape(
      lambda: Transformer(**config, dtype=dtype, rngs=nnx.Rngs(0)))
  state = nnx.state(model, nnx.Param)
  for path, leaf in nnx.to_flat_state(state):
    name = ".".join(str(part) for part in path).removesuffix(".value")
    sharding = jax.sharding.NamedSharding(mesh, _spec_for(name))
    leaf.value = make_global_array(
        np.zeros(leaf.value.shape, dtype=jnp.dtype(leaf.value.dtype)), sharding)
  nnx.update(model, state)
  return model


def load_lora(adapter_dir):
  """A PEFT LoRA adapter (e.g. Pika-H3-Flex) as `{checkpoint key: (A, B, scale)}`.

  `adapter_dir` holds `adapter.safetensors` and a `manifest.json` with
  `rank` and `alpha`. Keys are the checkpoint's own (`...to_q.weight`),
  so the merge happens before `_RENAMES`, on the tensor as read.
  """
  import json
  import os

  from ...hub import join_path, stage_metadata
  from ...safetensors_io import load_file

  meta_dir = stage_metadata(adapter_dir)
  with open(os.path.join(meta_dir, "manifest.json")) as f:
    manifest = json.load(f)
  scale = float(manifest["alpha"]) / float(manifest["rank"])
  state = load_file(join_path(adapter_dir, "adapter.safetensors"),
                    framework="pt")
  out = {}
  for key, a in state.items():
    if ".lora_A." not in key:
      continue
    base = key.split(".lora_A.")[0]
    b = state[key.replace(".lora_A.", ".lora_B.")]
    out[base + ".weight"] = (a, b, scale)
  return out, manifest


def _merge_lora(key, t, lora):
  """`W + scale * B @ A` in float32, back in `W`'s dtype.

  The reference keeps the adapter unmerged and in bfloat16
  (`apply_lora(master_dtype=bfloat16)`); merging in float32 and rounding
  once is the closer of the two to the trained function.
  """
  import torch

  if not lora or key not in lora:
    return t
  a, b, scale = lora[key]
  with torch.no_grad():
    return (t.float() + scale * (b.float() @ a.float())).to(t.dtype)


_INT8_TARGETS = ("attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight",
                 "attn.to_out.0.weight", "ff.net.0.proj.weight",
                 "ff.net.2.weight")


def _quantize_int8(t, rows=1024):
  """Per-output-channel symmetric int8 of an `(out, in)` weight, by slabs."""
  import torch

  q = torch.empty(t.shape, dtype=torch.int8)
  scale = torch.empty((t.shape[0],), dtype=torch.float32)
  for r in range(0, t.shape[0], rows):
    w = t[r:r + rows].float()
    sc = w.abs().amax(dim=1).clamp_min(1e-12) / 127.0
    q[r:r + rows] = torch.round(w / sc[:, None]).clamp(-127, 127).to(torch.int8)
    scale[r:r + rows] = sc
  return q, scale


INT8_ACT = os.environ.get("DT_INT8_ACT", "0") == "1"
FF_CHUNK = int(os.environ.get("DT_FF_CHUNK", "0"))
QKV_CHUNK = int(os.environ.get("DT_QKV_CHUNK", "0"))

# Write-through weight cache: set CACHE_WRITE["dir"] before a load and the
# loaders save each host array as it is made, before it goes to the chips.
# Saving the loaded module afterwards instead copied every
# pinned array back into host memory and kept the copy: +1 GB per GB saved,
# which killed a 47 GB v5e host at 17 GB written.
CACHE_WRITE = {}


def cache_put(name, arr):
  """Save one host array under the module's parameter path (thread-safe)."""
  import os

  import numpy as np
  from ...distributed import is_main_process

  d = CACHE_WRITE.get("dir")
  if not d or not is_main_process():
    return
  os.makedirs(d, exist_ok=True)
  arr = np.asarray(arr)
  dt = str(arr.dtype)
  np.save(os.path.join(d, name + ".npy"),
          arr.view(np.uint16) if dt == "bfloat16" else arr)
  CACHE_WRITE.setdefault("dtypes", {})[name] = dt


def cache_finish(extra=None):
  """Write the index for everything `cache_put` saved; turn writing off."""
  import json
  import os
  from ...distributed import is_main_process

  d = CACHE_WRITE.pop("dir", None)
  dtypes = CACHE_WRITE.pop("dtypes", {})
  if not d or not is_main_process():
    return
  for key, arr in (extra or {}).items():
    CACHE_WRITE["dir"] = d
    cache_put("_extra." + key, arr)
    CACHE_WRITE.pop("dir")
    dtypes["_extra." + key] = CACHE_WRITE.pop("dtypes")["_extra." + key]
  with open(os.path.join(d, "index.json"), "w") as f:
    json.dump({"params": sorted(k for k in dtypes if not k.startswith("_extra.")),
               "extra": sorted(extra or {}), "dtypes": dtypes}, f)


# `load_transformer(adaln_temb=)` leaves its `(steps, blocks, levels, out)`
# modulation here rather than on the nnx module, which holds jax arrays only.
ADALN_MODS = {}


def load_param_cache(model, cache_dir, mesh, spec_fn, memory_kind=None):
  """Fill an abstract module from a weight-cache directory; returns extras.

  Params the module was not built with (int8 `weight_scale`) are created.
  Shapes that do not match the module (placeholders) are replicated.
  """
  import json
  import os

  import jax
  import ml_dtypes
  import numpy as np
  from flax import nnx
  from jax.sharding import NamedSharding, PartitionSpec as P
  from ...distributed import make_global_array

  with open(os.path.join(cache_dir, "index.json")) as f:
    index = json.load(f)

  def get(fname):
    # One large sequential read per file, not a memory map: on a disk that
    # is limited in operations rather than bytes (Colab's loop device, read-
    # ahead fixed at 128 KB) page-faulting a 20 GB DiT cache in ran at
    # ~20 MB/s. Same bytes either way.
    with open(os.path.join(cache_dir, fname + ".npy"), "rb", buffering=0) as f:
      version = np.lib.format.read_magic(f)
      read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                     else np.lib.format.read_array_header_2_0)
      shape, fortran, dtype = read_header(f)
      arr = np.empty(shape, dtype, order="F" if fortran else "C")
      view, got = memoryview(arr.reshape(-1).view(np.uint8)), 0
      while got < view.nbytes:
        k = f.readinto(view[got:])
        if not k:
          raise IOError(f"short read in {fname}.npy")
        got += k
    if index["dtypes"][fname] == "bfloat16":
      arr = arr.view(ml_dtypes.bfloat16)
    return arr

  # A few files read ahead on threads: each read stays large and
  # sequential, and a fast disk still gets parallel requests (one thread
  # alone loaded the v5e DiT cache in 165 s against 117 s memory-mapped).
  import concurrent.futures as cf
  names = list(index["params"])
  pool = cf.ThreadPoolExecutor(int(os.environ.get("DT_CACHE_READ_THREADS", "4")))
  pending = {n: pool.submit(get, n) for n in names[:8]}
  mesh_shape = dict(mesh.shape) if mesh is not None else {}
  for i, name in enumerate(names):
    if i + 8 < len(names):
      pending[names[i + 8]] = pool.submit(get, names[i + 8])
    arr = pending.pop(name).result()
    parts = name.split(".")
    node = model
    for part in parts[:-1]:
      node = node[int(part)] if part.isdigit() else getattr(node, part)
    spec = spec_fn(name, arr.ndim) if spec_fn else P()
    if mesh is not None and any(
        ax is not None and d % (
            int(np.prod([mesh_shape[a] for a in ax])) if isinstance(ax, tuple)
            else mesh_shape.get(ax, mesh.devices.size)
        )
        for d, ax in zip(arr.shape, spec)):
      spec = P()
    kind = memory_kind(name) if callable(memory_kind) else memory_kind
    value = make_global_array(np.ascontiguousarray(arr),
                              NamedSharding(mesh, spec, memory_kind=kind))
    del arr
    current = getattr(node, parts[-1], None)
    if isinstance(current, nnx.Param):
      current.value = value
    else:
      setattr(node, parts[-1], nnx.data(nnx.Param(value)))
  pool.shutdown()
  return {k: np.asarray(get("_extra." + k)) for k in index["extra"]}


def host_temb(transformer_dir, levels_per_step, freq_dim=256):
  """`time_embedder(timestep_embedding(levels))` on the host, per step.

  Float64 through the tiny float32 MLP; returns one `(levels, 2688)`
  float32 array per step. This is what lets `load_transformer` turn the
  26 GB of `adaln_proj` weights into a few hundred MB of modulation.
  """
  import json
  import os

  import numpy as np
  from ...hub import join_path, stage_metadata
  from ...safetensors_io import safe_open

  meta_dir = stage_metadata(transformer_dir)
  with open(os.path.join(
      meta_dir, "diffusion_pytorch_model.safetensors.index.json")) as f:
    index = json.load(f)
  by_shard = {}
  for k in ("linear_1.weight", "linear_1.bias", "linear_2.weight",
            "linear_2.bias"):
    key = "time_embedder." + k
    by_shard.setdefault(index["weight_map"][key], []).append((k, key))
  w = {}
  for fname, items in by_shard.items():
    with safe_open(join_path(transformer_dir, fname), framework="np") as r:
      for k, key in items:
        w[k] = r.get_tensor(key).astype(np.float64)
  half = freq_dim // 2
  freqs = np.exp(-np.log(10000.0) * np.arange(half, dtype=np.float32) / half)
  out = []
  for levels in levels_per_step:
    e = np.asarray(levels, np.float32)[:, None] * freqs[None, :]
    e = np.concatenate([np.cos(e), np.sin(e)], -1).astype(np.float64)
    h = e @ w["linear_1.weight"].T + w["linear_1.bias"]
    h = h / (1 + np.exp(-h))
    out.append((h @ w["linear_2.weight"].T + w["linear_2.bias"]).astype(np.float32))
  return out


def _adaln_mods(t, temb_steps):
  """`adaln_proj.linear(silu(temb))` without the bias, every step: `(S, L, out)`.

  As the module does it: silu in float32, input rounded to the weight's
  bfloat16, product rounded to bfloat16 (the bias is added later, and
  rounded again, in `load_transformer`).
  """
  import ml_dtypes
  import numpy as np
  import torch

  w = t.float()
  res = []
  for temb in temb_steps:
    a = temb / (1 + np.exp(-temb))
    a = torch.from_numpy(a.astype(ml_dtypes.bfloat16).astype(np.float32))
    res.append((a @ w.T).numpy().astype(ml_dtypes.bfloat16).astype(np.float32))
  return np.stack(res)


def load_transformer(model, transformer_dir, mesh=None, verbose=False,
                     place=None, memory_kind=None, round_bf16=False,
                     lora=None, int8=False, adaln_temb=None):
  """Read the checkpoint into the nnx module, sharding as it goes.

  Every tensor must land and every parameter must be filled: a name that
  does not resolve is an error, not a warning, because a silently
  skipped tensor is the failure this is written to catch. The dtype each
  parameter was built with wins, which is what keeps the mixed-precision
  layout (`proj_in` and the output heads in float32, the stack in
  bfloat16) intact.

  `memory_kind="pinned_host"` parks the weights in host memory while
  still splitting them across the mesh. `place=` puts every weight on one
  device, which only suits a single chip (jit rejects single-device
  arrays against a multi-device mesh).
  """
  import jax
  import jax.numpy as jnp
  from flax import nnx
  from ...safetensors_io import list_shards, stream_tensors

  shards = list_shards(transformer_dir)
  if not shards:
    raise FileNotFoundError(f"no safetensors in {transformer_dir}")

  def resolve(name):
    node = model
    for part in name.split(".")[:-1]:
      node = node[int(part)] if part.isdigit() else getattr(node, part)
    return getattr(node, name.split(".")[-1])

  if (mesh is not None
      and place is None and not round_bf16):
    return _load_transformer_parallel(model, shards, mesh, memory_kind,
                                      resolve, verbose, lora=lora, int8=int8,
                                      adaln_temb=adaln_temb)
  if lora or int8 or adaln_temb is not None:
    raise NotImplementedError("lora= needs the parallel loader (a mesh)")

  loaded = 0
  for key, value in stream_tensors(shards, framework="flax"):
    name = key
    for old, new in _RENAMES:
      name = name.replace(old, new)
    param = resolve(name)
    # `nnx.eval_shape` leaves each `Param` holding a
    # `ShapeDtypeStruct`, which is not subscriptable; `.value`
    # works for both that and a real array.
    want = param.value if hasattr(param, "value") else param[...]
    if round_bf16 and value.dtype == jnp.float32:
      # Match the torchax backend, whose
      # `from_pretrained(torch_dtype=torch.bfloat16)` also rounds the
      # float32 `proj_in` and output heads, so outputs are comparable.
      value = value.astype(jnp.bfloat16)
    value = value.astype(want.dtype)
    value = value.reshape(want.shape)
    if place is not None:
      from ...distributed import make_global_array
      value = make_global_array(value, place)
    elif mesh is not None:
      from ...distributed import make_global_array
      # `memory_kind` may be a callable deciding per tensor, so only as
      # many weights as needed are offloaded to host memory.
      kind = memory_kind(name) if callable(memory_kind) else memory_kind
      value = make_global_array(
          value, jax.sharding.NamedSharding(mesh, _spec_for(name),
                                            memory_kind=kind))
    if hasattr(param, "value"):
      param.value = value
    else:
      param[...] = value
    loaded += 1

  expected = len(jax.tree.leaves(nnx.state(model, nnx.Param)))
  if loaded != expected:
    raise ValueError(f"loaded {loaded} tensors into {expected} parameters")
  if verbose:
    print(f"loaded {loaded} tensors from {len(shards)} shards")
  return model


def _map_bounded(stream, fn, workers, max_inflight=None):
  """Apply `fn(key, tensor)` over a stream with bounded in-flight futures.

  `SafetensorsStreamer(..., owned=True)` keeps each yielded CPU tensor alive
  until dropped; capping `pending` prevents unbounded host RAM when CPU work
  (LoRA, AdaLN, int8) or H2D lags GCS. `fn` must not call multi-host `jax.jit`
  because stream completion order is non-deterministic across hosts.
  """
  import concurrent.futures as cf

  workers = max(1, int(workers))
  cap = max(1, int(max_inflight)) if max_inflight is not None else workers * 2
  out = []
  pending = set()
  close = getattr(stream, "close", None)
  try:
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
      try:
        for key, val in stream:
          pending.add(ex.submit(fn, key, val))
          del val
          if len(pending) >= cap:
            done, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for fut in done:
              out.append(fut.result())
        for fut in cf.as_completed(pending):
          out.append(fut.result())
      except BaseException:
        for fut in pending:
          fut.cancel()
        raise
  finally:
    if close is not None:
      close()
  return out


def _load_transformer_parallel(model, shards, mesh, memory_kind, resolve,
                               verbose, lora=None, int8=False,
                               adaln_temb=None):
  """Parallel `load_transformer`: one thread per safetensors file.

  Tensors are read as host numpy (bf16 via a zero-copy ml_dtypes view) and
  `make_global_array` with a NamedSharding, so each chip receives only its shard.
  The serial `framework="flax"` path instead lands every tensor whole on
  chip 0 before splitting it, which is much slower at cold start.
  """
  import concurrent.futures as cf

  import jax
  import ml_dtypes
  import numpy as np
  import torch
  from flax import nnx
  from ...distributed import make_global_array
  from ...hub import is_gcs
  from ...safetensors_io import safe_open, stream_tensors

  def target(name):
    param = resolve(name)
    want = param.value if hasattr(param, "value") else param[...]
    return param, want

  def one_tensor(key, t):
    name = key
    for old, new in _RENAMES:
      name = name.replace(old, new)
    _, want = target(name)
    t = _merge_lora(key, t, lora)
    if key in (lora or {}):
      merged.append(key)
    kind = memory_kind(name) if callable(memory_kind) else memory_kind
    if adaln_temb is not None and ".adaln_proj.linear." in key:
      b = int(key.split(".")[1])
      if key.endswith(".weight"):
        return (name, ("adaln_w", b, _adaln_mods(t, adaln_temb)))
      return (name, ("adaln_b", b, t.float().numpy().copy()))
    if int8 and key.startswith("transformer_blocks.") and key.endswith(
        _INT8_TARGETS):
      q, sc = _quantize_int8(t)
      cache_put(name, q.numpy().reshape(want.shape))
      cache_put(name[:-len("weight")] + "weight_scale", sc.numpy())
      value = make_global_array(
          q.numpy().reshape(want.shape),
          jax.sharding.NamedSharding(mesh, _spec_for(name), memory_kind=kind))
      s_name = name[:-len("weight")] + "weight_scale"
      scale = make_global_array(
          sc.numpy(),
          jax.sharding.NamedSharding(mesh, _spec_for(s_name), memory_kind=kind))
      return (name, (value, scale))
    if t.dtype == torch.bfloat16:
      arr = t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    else:
      arr = t.numpy()
    arr = arr.astype(np.dtype(want.dtype), copy=False).reshape(want.shape)
    cache_put(name, arr)
    value = make_global_array(
        arr, jax.sharding.NamedSharding(mesh, _spec_for(name),
                                        memory_kind=kind))
    return (name, value)

  def one_shard(shard):
    with safe_open(shard, framework="pt") as reader:
      return [one_tensor(key, reader.get_tensor(key)) for key in reader.keys()]

  merged = []
  # A small host (v5e-1: 47 GB) cannot hold fourteen shards' worth of
  # float32 temporaries at once; DT_LOAD_THREADS bounds them.
  if is_gcs(shards[0]):
    # One SafetensorsStreamer across all shards (its own C++ pool fetches in
    # parallel); bounded consumer pool handles CPU-only prep + H2D placement.
    workers = int(os.environ.get("DT_LOAD_THREADS", min(len(shards), 8)))
    results = [_map_bounded(stream_tensors(shards, framework="pt"),
                            one_tensor, workers)]
  else:
    workers = int(os.environ.get("DT_LOAD_THREADS", len(shards)))
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
      results = list(ex.map(one_shard, shards))
  if lora and len(merged) != len(lora):
    raise ValueError(f"LoRA merged into {len(merged)} of {len(lora)} modules")
  if lora:
    print(f"  [lora] merged {len(merged)} modules", flush=True)
  loaded = 0
  n_scales = 0
  adaln_w, adaln_b = {}, {}
  for out in results:
    for name, value in out:
      param, _ = target(name)
      if isinstance(value, tuple) and value[0] in ("adaln_w", "adaln_b"):
        (adaln_w if value[0] == "adaln_w" else adaln_b)[value[1]] = value[2]
        # A placeholder keeps the module whole without 26 GB behind it.
        cache_put(name, np.zeros((1,) * len(param.value.shape),
                                 np.dtype(param.value.dtype)))
        ph = make_global_array(np.zeros((1,) * len(param.value.shape),
                                        np.dtype(param.value.dtype)),
                               jax.sharding.NamedSharding(
                                   mesh, jax.sharding.PartitionSpec()))
        param.value = ph
        loaded += 1
        continue
      if isinstance(value, tuple):
        value, scale = value
        node = model
        for part in name.split(".")[:-1]:
          node = node[int(part)] if part.isdigit() else getattr(node, part)
        node.weight = nnx.Param(value)
        node.weight_scale = nnx.data(nnx.Param(scale))
        loaded += 1
        n_scales += 1
        continue
      if hasattr(param, "value"):
        param.value = value
      else:
        param[...] = value
      loaded += 1
  expected = len(jax.tree.leaves(nnx.state(model, nnx.Param)))
  expected -= n_scales
  if loaded != expected:
    raise ValueError(f"loaded {loaded} tensors into {expected} parameters")
  if adaln_temb is not None:
    import ml_dtypes
    blocks = sorted(adaln_w)
    # (S, blocks, L, out): bias added and rounded the way `y + bias` is.
    mods = np.stack([(adaln_w[b] + adaln_b[b].astype(ml_dtypes.bfloat16)
                      .astype(np.float32)[None, None]) for b in blocks], 1)
    ADALN_MODS["last"] = mods.astype(ml_dtypes.bfloat16)
    print(f"  [adaln-host] {len(blocks)} blocks x {mods.shape[0]} steps -> "
          f"{ADALN_MODS['last'].nbytes / 2**20:.0f} MiB of modulation",
          flush=True)
  if verbose:
    print(f"loaded {loaded} tensors from {len(shards)} shards (parallel)"
          + (f", {n_scales} int8" if n_scales else ""))
  return model


def load_transformer_from(model, params, mesh=None, place=None):
  """Fill the nnx module from weights that are already on the chips.

  The traced backend holds the whole transformer as a dict of jax
  arrays keyed by the diffusers module path (the checkpoint names); this
  reuses them instead of reading the checkpoint again. Names go through
  `_RENAMES` as in `load_transformer`, and every parameter must be filled.
  """
  import jax
  from flax import nnx

  def resolve(name):
    node = model
    for part in name.split(".")[:-1]:
      node = node[int(part)] if part.isdigit() else getattr(node, part)
    return getattr(node, name.split(".")[-1])

  filled, skipped = 0, []
  for key, value in params.items():
    name = key
    for old, new in _RENAMES:
      name = name.replace(old, new)
    try:
      param = resolve(name)
    except AttributeError:
      # Non-persistent buffers such as `rope.inv_freq`; this module
      # computes its own.
      skipped.append(key)
      continue
    # `.value` works for both real arrays and the `ShapeDtypeStruct`
    # leaves `nnx.eval_shape` leaves behind.
    want = param.value if hasattr(param, "value") else param[...]
    value = value.astype(want.dtype).reshape(want.shape)
    if place is not None:
      from ...distributed import make_global_array
      value = make_global_array(value, place)
    elif mesh is not None:
      from ...distributed import make_global_array
      value = make_global_array(
          value, jax.sharding.NamedSharding(mesh, _spec_for(name)))
    if hasattr(param, "value"):
      param.value = value
    else:
      param[...] = value
    filled += 1

  expected = len(jax.tree.leaves(nnx.state(model, nnx.Param)))
  if filled != expected:
    raise ValueError(
        f"filled {filled} of {expected} parameters"
        + (f"; skipped {skipped}" if skipped else ""))
  if skipped:
    print(f"  [native] skipped {len(skipped)} non-persistent buffers: {skipped}",
          flush=True)
  return model


def _spec_for(name):
  """Where each weight is cut over the one `tp` axis.

  The head axis splits `q`, `k`, `v` and the feed-forward's gate; the
  contraction splits `to_out` and the feed-forward's output, so each
  block ends with one all-reduce. Norms and the timestep MLP are small
  and stay whole. Same layout as the torchax path.
  """
  from jax.sharding import PartitionSpec as P

  rows = ("attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight",
          "ff.proj.weight", "adaln_proj.linear.weight")
  row_scales = ("attn.to_q.weight_scale", "attn.to_k.weight_scale",
                "attn.to_v.weight_scale", "ff.proj.weight_scale",
                "adaln_proj.linear.weight_scale")
  columns = ("attn.to_out.weight", "ff.out.weight")
  if any(name.endswith(suffix) for suffix in rows):
    return P("tp", None)
  if any(name.endswith(suffix) for suffix in row_scales):
    return P("tp")
  if any(name.endswith(suffix) for suffix in columns):
    return P(None, "tp")
  if name.endswith("adaln_proj.linear.bias"):
    return P("tp")
  return P()


def _quantize_transformer(model, *, q_dtype, q_max: float, round_vals: bool,
                          tag: str, mesh=None):
  """Quantize the 6 big Linears per transformer block to `q_dtype` (per-out-channel)."""
  import jax
  import jax.numpy as jnp
  from flax import nnx
  from ...distributed import make_global_array

  qmax_f = jnp.float32(q_max)

  @jax.jit
  def _quant_w(w):
    w32 = w.astype(jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(w32), axis=1), jnp.float32(1e-12)) / qmax_f
    scaled = w32 / scale[:, None]
    if round_vals:
      scaled = jnp.round(scaled)
    qw = jnp.clip(scaled, -qmax_f, qmax_f).astype(q_dtype)
    return qw, scale

  targets = (
      ("attn", "to_q"),
      ("attn", "to_k"),
      ("attn", "to_v"),
      ("attn", "to_out"),
      ("ff", "proj"),
      ("ff", "out"),
      ("adaln_proj", "linear"),
  )
  count = 0
  for i, block in enumerate(model.transformer_blocks):
    for parent_attr, leaf_attr in targets:
      lin = getattr(getattr(block, parent_attr), leaf_attr)
      w = lin.weight[...]
      if parent_attr == "adaln_proj" and (
          (mesh is not None and mesh.devices.size > 1) or w.shape[0] == 1):
        # Leave the modulation in bfloat16 when HBM is not the constraint
        # (several chips) or when it is a placeholder (`--adaln-host`): its
        # quantization error accumulates over 50 blocks.
        continue
      mem_kind = getattr(w.sharding, "memory_kind", None) if hasattr(w, "sharding") else None
      w_name = f"transformer_blocks.{i}.{parent_attr}.{leaf_attr}.weight"
      s_name = f"transformer_blocks.{i}.{parent_attr}.{leaf_attr}.weight_scale"
      # Replicate tiny 1D ff.proj.weight_scale (112 KB/block = 5.6 MB total) so
      # FSDP Q-slab skips 50 synchronous 1D all-gathers every denoise step.
      s_spec = jax.sharding.PartitionSpec() if (parent_attr == "ff" and leaf_attr == "proj") else _spec_for(s_name)
      # Compute on device then place back in original memory_kind if offloaded
      if mesh is not None and mem_kind == "pinned_host":
        w_dev = make_global_array(
            w, jax.sharding.NamedSharding(mesh, _spec_for(w_name), memory_kind="device"))
        qw_dev, scale_dev = _quant_w(w_dev)
        qw = make_global_array(
            qw_dev, jax.sharding.NamedSharding(mesh, _spec_for(w_name), memory_kind="pinned_host"))
        scale = make_global_array(
            scale_dev, jax.sharding.NamedSharding(mesh, s_spec, memory_kind="pinned_host"))
      else:
        qw, scale = _quant_w(w)
        if mesh is not None:
          qw = make_global_array(
              qw, jax.sharding.NamedSharding(mesh, _spec_for(w_name), memory_kind=mem_kind))
          scale = make_global_array(
              scale, jax.sharding.NamedSharding(mesh, s_spec, memory_kind=mem_kind))
      lin.weight = nnx.Param(qw)
      lin.weight_scale = nnx.data(nnx.Param(scale))
      lin.row_tp_w8a8 = (
          (parent_attr, leaf_attr) in (("attn", "to_out"), ("ff", "out"))
          and mesh is not None and tp_axis_size(mesh) > 1
      )
      count += 1
  print(f"  [{tag}] Quantized {count} Linear layers to {q_dtype} across "
        f"{len(model.transformer_blocks)} blocks", flush=True)
  return model


def quantize_transformer_fp8(model, mesh=None):
  """Quantize the 6 big Linears per transformer block to float8_e4m3fn."""
  import jax.numpy as jnp
  return _quantize_transformer(
      model, q_dtype=jnp.float8_e4m3fn, q_max=448.0, round_vals=False,
      tag="fp8", mesh=mesh)


def quantize_transformer_int8(model, mesh=None):
  """Quantize the 6 big Linears per transformer block to W8A8 int8 (native MXU on v6e/v5e)."""
  import jax.numpy as jnp
  return _quantize_transformer(
      model, q_dtype=jnp.int8, q_max=127.0, round_vals=True,
      tag="int8", mesh=mesh)


def replicate_transformer_weights(model, mesh, max_blocks=None):
  """Replicate the 6 big DiT block Linears to `P()` for Ulysses SP (zero weight AG).

  Runs on-device via ICI block-by-block after TP load (and optional FP8/INT8
  quantization) so peak HBM never holds an unquantized replicated copy.
  When `max_blocks` is smaller than `len(blocks)`, replicated blocks are spaced
  evenly so remaining FSDP blocks overlap their weight all-gathers under
  neighboring replicated blocks; tiny 1-D `weight_scale`s are always replicated.
  """
  import functools
  import jax
  from flax import nnx
  from jax.sharding import NamedSharding, PartitionSpec as P

  if mesh is None or tp_axis_size(mesh) <= 1:
    return model
  blocks = model.transformer_blocks
  n = len(blocks)
  if max_blocks is None or max_blocks >= n:
    chosen = set(range(n))
  elif max_blocks <= 0:
    chosen = set()
  else:
    chosen = {(k * n) // max_blocks for k in range(max_blocks)}
  targets = (
      ("attn", "to_q"), ("attn", "to_k"), ("attn", "to_v"),
      ("attn", "to_out"), ("ff", "proj"), ("ff", "out"),
  )
  rep_fns = {}
  def _to_rep(arr):
    sh = getattr(arr, "sharding", None)
    mem_kind = getattr(sh, "memory_kind", None)
    if mem_kind == "pinned_host":
      return arr, False
    if sh is not None and getattr(sh, "is_fully_replicated", False):
      return arr, False
    fn = rep_fns.get(mem_kind)
    if fn is None:
      rep_sh = NamedSharding(mesh, P(), memory_kind=mem_kind)
      @functools.partial(jax.jit, out_shardings=rep_sh)
      def fn(x):
        return x
      rep_fns[mem_kind] = fn
    return fn(arr), True

  rep_bytes = 0
  for i, blk in enumerate(blocks):
    do_w = i in chosen
    old_arrs, new_arrs = [], []
    for pa, la in targets:
      lin = getattr(getattr(blk, pa), la, None)
      if lin is None:
        continue
      if do_w:
        w = lin.weight[...]
        nw, changed = _to_rep(w)
        if changed:
          lin.weight = nnx.Param(nw)
          old_arrs.append(w)
          new_arrs.append(nw)
        lin.row_tp_w8a8 = False
        rep_bytes += int(nw.nbytes)
      if lin.weight_scale is not None and lin.weight_scale[...] is not None:
        ws = lin.weight_scale[...]
        nws, changed = _to_rep(ws)
        if changed:
          lin.weight_scale = nnx.data(nnx.Param(nws))
          old_arrs.append(ws)
          new_arrs.append(nws)
    if new_arrs:
      jax.block_until_ready(new_arrs)
      for oa in old_arrs:
        if hasattr(oa, "delete") and not oa.is_deleted():
          oa.delete()
  used = (jax.local_devices()[0].memory_stats() or {}).get("bytes_in_use", 0) / 2**30
  print(f"  [ulysses] replicated {len(chosen)}/{n} blocks "
        f"({rep_bytes / 2**30:.2f} GiB/dev), HBM in use {used:.2f} GiB", flush=True)
  return model


def interleave_swiglu_weights(model, mesh=None):
  """Permute `ff.proj` weights from `(2, tp, ffn // tp, in)` to `(tp, 2, ffn // tp, in)`.

  With `P("tp", None)` sharding on `(2 * ffn_dim, hidden)`, the unpermuted layout
  places all `value` rows on the first half of the mesh and all `gate` rows on
  the second half. Interleaving `(tp, 2, ffn_dim // tp, hidden)` gives every chip
  matching `(value, gate)` pairs so `value * silu(gate)` and the sequence-tiled
  Pallas SwiGLU FFN megakernel (`pallas_swiglu_ffn_sharded`) run locally per chip.
  """
  import jax
  import jax.numpy as jnp
  from flax import nnx
  from ...distributed import make_global_array

  tp = tp_axis_size(mesh) if mesh is not None else 1
  if tp <= 1:
    for blk in (*model.token_refiner.refiner_blocks, *model.transformer_blocks):
      blk.ff.swiglu_tp = 1
    return model

  @jax.jit
  def _perm_w(w):
    return jnp.swapaxes(w.reshape(2, tp, -1, w.shape[-1]), 0, 1).reshape(w.shape)

  @jax.jit
  def _perm_s(s):
    return jnp.swapaxes(s.reshape(2, tp, -1), 0, 1).reshape(s.shape)

  for blk in (*model.token_refiner.refiner_blocks, *model.transformer_blocks):
    lin = blk.ff.proj
    w = lin.weight[...]
    if w.shape[0] % (2 * tp) != 0 or getattr(blk.ff, "swiglu_tp", 1) == tp:
      continue
    sh = w.sharding
    mem = getattr(sh, "memory_kind", None)
    if mem == "pinned_host":
      dev_sh = jax.sharding.NamedSharding(mesh, sh.spec, memory_kind="device")
      w_p = make_global_array(_perm_w(make_global_array(w, dev_sh)), sh)
    else:
      w_p = make_global_array(_perm_w(w), sh)
    lin.weight = nnx.Param(w_p)
    if lin.weight_scale is not None and lin.weight_scale[...] is not None:
      s = lin.weight_scale[...]
      s_sh = s.sharding
      if getattr(s_sh, "memory_kind", None) == "pinned_host":
        s_dev = jax.sharding.NamedSharding(mesh, s_sh.spec, memory_kind="device")
        s_p = make_global_array(_perm_s(make_global_array(s, s_dev)), s_sh)
      else:
        s_p = make_global_array(_perm_s(s), s_sh)
      lin.weight_scale = nnx.data(nnx.Param(s_p))
    blk.ff.swiglu_tp = tp
  print(f"  [swiglu] interleaved ff.proj weights across tp={tp}", flush=True)
  return model


def optimize_for_inference(model, mesh=None, *, fuse_qkv=True, perm_rope=True,
                           fold_q_scale=True, static_fixed_m=True,
                           qk_fp8=False):
  """Apply pure-lossless load-time weight transforms to `transformer_blocks`.

  0. `static_fixed_m`: compute the exact RoPE block-diagonal Cauchy-Schwarz
     bound from `norm_q.weight` and `norm_k.weight`. Blocks with proven
     `B_safe <= 100.0` (40/50 on MiniMax-H3) use a compile-time `static_m=100.0`
     branch-free fixed-m kernel without K-centering or runtime norm reductions
     (zero flush, zero overflow, zero `lax.cond`). Medium blocks (`<= 200.0`)
     keep hybrid attention with static `q_norm_max`, skipping runtime Q norms.
  1. `perm_rope`: optional head-channel permutation for 64/64 half-swap RoPE.
  2. `fold_q_scale`: fold `(1 / sqrt(head_dim)) * log2(e)` into `norm_q.weight`
     (float32), removing per-slab `Q` scaling passes before SplashAttention.
  3. `fuse_qkv`: optional per-rank fused `w_qkv`.
  """
  import jax
  import jax.numpy as jnp
  from flax import nnx
  from ...distributed import make_global_array
  from ...kernels import fixed_m_bound

  tp = tp_axis_size(mesh) if mesh is not None else 1
  if not model.transformer_blocks:
    return model
  b0 = model.transformer_blocks[0]
  head_dim = b0.attn.head_dim
  heads = b0.attn.heads
  did_perm = False
  did_fold = False
  did_fuse = False
  n_static_m = 0
  n_static_q = 0

  # 0. Exact static analytical Cauchy-Schwarz bound BEFORE norm_q is rescaled.
  if static_fixed_m:
    infl = 1.163 if qk_fp8 else 1.03
    rotary_dim = 6 * model.rope_freq_dim
    for blk in model.transformer_blocks:
      if blk.attn.q_pre_scaled:
        continue
      wq_np = np.abs(np.asarray(blk.attn.norm_q.weight[...], dtype=np.float32))
      wk_np = np.abs(np.asarray(blk.attn.norm_k.weight[...], dtype=np.float32))
      if head_dim == 128 and rotary_dim == 96:
        pair_max = (np.maximum(wq_np[:48], wq_np[48:96])
                    * np.maximum(wk_np[:48], wk_np[48:96]))
        pass_max = wq_np[96:128] * wk_np[96:128]
        m_blk = float(max(pair_max.max(), pass_max.max()))
      else:
        m_blk = float(wq_np.max() * wk_np.max())
      b_safe = infl * math.sqrt(head_dim) * fixed_m_bound.LOG2_E * m_blk
      if b_safe <= 100.0:
        blk.attn.static_m = 100.0
        n_static_m += 1
      elif b_safe <= 200.0:
        blk.attn.static_q_norm_ub = float(
            1.015 * fixed_m_bound.LOG2_E * wq_np.max()
        )
        n_static_q += 1

  # 1. Permute head channels for matmul-free 64/64 VPU RoPE (128 dim, 96 rotary).
  if perm_rope and head_dim == 128 and 6 * model.rope_freq_dim == 96:
    perm_np = np.concatenate([
        np.arange(0, 48), np.arange(96, 112),
        np.arange(48, 96), np.arange(112, 128),
    ])
    perm_j = jnp.asarray(perm_np, jnp.int32)

    @jax.jit
    def _perm_head_w(w):
      return w.reshape(heads, 128, w.shape[-1])[:, perm_j, :].reshape(w.shape)

    @jax.jit
    def _perm_head_s(s):
      return s.reshape(heads, 128)[:, perm_j].reshape(s.shape)

    @jax.jit
    def _perm_1d(v):
      return v[perm_j]

    for blk in model.transformer_blocks:
      if blk.attn.permuted_rope or blk.attn.w_qkv is not None:
        continue
      for lin in (blk.attn.to_q, blk.attn.to_k):
        w = lin.weight[...]
        sh = w.sharding
        if getattr(sh, "memory_kind", None) == "pinned_host":
          dev_sh = jax.sharding.NamedSharding(mesh, sh.spec, memory_kind="device")
          w_p = make_global_array(_perm_head_w(make_global_array(w, dev_sh)), sh)
        else:
          w_p = make_global_array(_perm_head_w(w), sh)
        lin.weight = nnx.Param(w_p)
        if lin.bias is not None:
          b = lin.bias[...]
          lin.bias = nnx.Param(make_global_array(_perm_head_s(b), b.sharding))
        if lin.weight_scale is not None and lin.weight_scale[...] is not None:
          s = lin.weight_scale[...]
          s_sh = s.sharding
          if getattr(s_sh, "memory_kind", None) == "pinned_host":
            s_dev = jax.sharding.NamedSharding(mesh, s_sh.spec, memory_kind="device")
            s_p = make_global_array(_perm_head_s(make_global_array(s, s_dev)), s_sh)
          else:
            s_p = make_global_array(_perm_head_s(s), s_sh)
          lin.weight_scale = nnx.data(nnx.Param(s_p))
      for nrm in (blk.attn.norm_q, blk.attn.norm_k):
        nw = nrm.weight[...]
        nrm.weight = nnx.Param(make_global_array(_perm_1d(nw), nw.sharding))
      blk.attn.permuted_rope = True
    model.permuted_rope = True
    did_perm = True

  # 2. Fold `(1 / sqrt(head_dim)) * LOG2_E` into `norm_q.weight` (float32).
  if fold_q_scale:
    q_factor = float((1.0 / math.sqrt(head_dim)) * fixed_m_bound.LOG2_E)
    for blk in model.transformer_blocks:
      if blk.attn.q_pre_scaled:
        continue
      nw = blk.attn.norm_q.weight[...]
      blk.attn.norm_q.weight = nnx.Param(
          make_global_array(nw * jnp.float32(q_factor), nw.sharding)
      )
      blk.attn.q_pre_scaled = True
    did_fold = True

  # 3. Fuse plain BF16/FP32 `(to_q, to_k, to_v)` per TP rank into `w_qkv`.
  qkv_mode = os.environ.get("DT_JAX_QKV_MODE", "tp").strip().lower()
  if fuse_qkv and tp > 1 and heads % tp == 0 and qkv_mode != "fsdp":
    _concat_cache = {}
    for blk in model.transformer_blocks:
      a = blk.attn
      if a.w_qkv is not None or a.to_q is None:
        continue
      lins = (a.to_q, a.to_k, a.to_v)
      if any(
          (l.bias is not None)
          or (l.weight_scale is not None and l.weight_scale[...] is not None)
          for l in lins
      ):
        continue
      wq, wk, wv = (l.weight[...] for l in lins)
      if wq.dtype != wk.dtype or wq.dtype != wv.dtype:
        continue
      sh = wq.sharding
      if getattr(sh, "memory_kind", None) == "pinned_host":
        continue
      fn = _concat_cache.get(sh)
      if fn is None:
        @functools.partial(jax.jit, out_shardings=sh)
        def fn(q_, k_, v_):
          in_f = q_.shape[-1]
          return jnp.concatenate(
              [q_.reshape(tp, -1, in_f), k_.reshape(tp, -1, in_f),
               v_.reshape(tp, -1, in_f)],
              axis=1,
          ).reshape(-1, in_f)
        _concat_cache[sh] = fn
      w_qkv = fn(wq, wk, wv)
      a.w_qkv = nnx.Param(w_qkv)
      a.to_q = None
      a.to_k = None
      a.to_v = None
      did_fuse = True

  if did_perm or did_fold or did_fuse or n_static_m or n_static_q:
    print(f"  [dit-opt] static_m={n_static_m}/{len(model.transformer_blocks)} "
          f"static_q_ub={n_static_q}/{len(model.transformer_blocks)} "
          f"perm_rope={int(did_perm)} fold_q_scale={int(did_fold)} "
          f"fuse_qkv={int(did_fuse)} (tp={tp})", flush=True)
  return model


def test_checkpoint_names(verbose=True):
  """Every checkpoint key resolves, and every parameter is covered.

  Checked against the index rather than by loading: the real config is
  32 B parameters and the point is the name mapping, not the bytes.
  `nnx.eval_shape` builds the module tree without allocating any of it.
  """
  import glob
  import json
  import os

  import jax
  import jax.numpy as jnp
  from flax import nnx

  try:
    snapshot = find_snapshot()
  except FileNotFoundError as missing:
    if verbose:
      print(f"  checkpoint names: skipped ({missing})")
    return True
  index = glob.glob(os.path.join(snapshot, "transformer", "*.index.json"))
  if not index:
    if verbose:
      print("  checkpoint names: skipped (no index)")
    return True
  keys = sorted(json.load(open(index[0]))["weight_map"])

  _, Transformer = _build_modules()
  abstract = nnx.eval_shape(
      lambda: Transformer(**CONFIG_FULL, dtype=jnp.bfloat16,
                          rngs=nnx.Rngs(0)))
  ours = set()
  for path, _ in nnx.to_flat_state(nnx.state(abstract, nnx.Param)):
    ours.add(".".join(str(part) for part in path).removesuffix(".value"))

  renamed = []
  for key in keys:
    name = key
    for old, new in _RENAMES:
      name = name.replace(old, new)
    renamed.append(name)

  missing = sorted(set(renamed) - ours)
  extra = sorted(ours - set(renamed))
  ok = not missing and not extra
  if verbose:
    print(f"  checkpoint names: {len(keys)} keys, {len(ours)} parameters  "
          + ("MATCH" if ok else "MISMATCH"))
    for name in missing[:4]:
      print(f"    in the checkpoint, not in our model: {name}")
    for name in extra[:4]:
      print(f"    in our model, not in the checkpoint: {name}")
  return ok


def parameter_count():
  """What the shipped config comes to, as a check on the transcription."""
  c = CONFIG
  inner = c["num_attention_heads"] * c["attention_head_dim"]
  per_block = (
      3 * c["hidden_size"] * inner            # q, k, v
      + inner * c["hidden_size"]              # out
      + 2 * c["attention_head_dim"]           # q/k norms
      + 2 * c["hidden_size"]                  # the two norms
      + c["hidden_size"] * 2 * c["ffn_dim"]   # swiglu projection
      + c["ffn_dim"] * c["hidden_size"]       # ff out
      + c["time_embed_dim"] * 6 * c["hidden_size"] * MODALITY_NUM
      + 6 * c["hidden_size"] * MODALITY_NUM   # adaln bias
  )
  return per_block, per_block * c["num_layers"]


def main():
  ok = test_block()
  ok &= test_transformer()
  ok &= test_checkpoint_names()
  per_block, total = parameter_count()
  print(f"  one block {per_block / 1e9:.2f}B, x{CONFIG['num_layers']} = "
        f"{total / 1e9:.1f}B  ({total * 2 / 2**30:.0f} GiB in bfloat16)")
  print("all match" if ok else "FAILED")
  return 0 if ok else 1


if __name__ == "__main__":
  raise SystemExit(main())
