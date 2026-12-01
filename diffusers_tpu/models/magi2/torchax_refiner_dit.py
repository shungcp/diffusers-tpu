"""Priority 2 (`torchax`) runner for ``MAGI-2-preview`` Stage 2 6.72B 1080p Refiner DiT on TPU.

Executes :mod:`diffusers_tpu.models.magi2.torch_refiner_dit` (pure PyTorch
``nn.Module`` code via ``torch.func.functional_call`` inside
``torchax.default_env()``) under a single outer ``jax.jit(jax.shard_map)`` with
``jax.lax.scan`` over the 26 identical single-modality layers (layers ``2..27``).

Hot TPU v7x kernels are bridged via ``env.t2j_iso`` / ``env.j2t_iso`` through
:class:`diffusers_tpu.models.magi2.torch_refiner_dit.Magi2RefinerTpuHooks`:
- **3D Block-Grid Sparse + Tail Attention**: In-tree Pallas GQA-grouped +
  W-coalesced kernel (``jax_refiner_dit.refiner_sparse_attention``), supporting
  both BF16 and E4M3 ``--refiner-qk-fp8`` as well as custom ``--refiner-radius``
  and Ulysses CP ``jax.lax.all_to_all``.
- **Modality Linear (`M=3`, layers 0, 1, 28, 29)**: ``jax.lax.ragged_dot``.
- **FP32 Adapters**: ``jnp.matmul(..., precision=jax.lax.Precision.HIGHEST)``.

Exposes the exact same API as :mod:`jax_refiner_dit`:
- :func:`load_torchax_refiner`
- :func:`make_torchax_refiner_jitted_forward` (CP=8 / single-branch)
- :func:`make_torchax_refiner_cfg_jitted_forward` (DP=2 x CP=4 lossless CFG-parallel)
so it plugs seamlessly into :mod:`jax_pipeline` / :mod:`torchax_pipeline` via
``--refiner-backend torchax``.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .config import Magi2RefinerConfig
from .jax_refiner_dit import (
    RefinerAttentionLayout,
    refiner_sparse_attention,
)
from .torch_refiner_dit import (
    Magi2RefinerTpuHooks,
    Magi2RefinerTransformerTorch,
    RefinerLayerTorch,
    RefinerPostAdapterTorch,
    RefinerPreAdapterTorch,
)
from .upstream_compat import load_safetensors_weight_map

try:
  import jax
  import jax.lax as lax
  import jax.numpy as jnp
  from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
except ImportError:  # pragma: no cover
  jax = None  # type: ignore[assignment]
  lax = None  # type: ignore[assignment]
  jnp = None  # type: ignore[assignment]
  Mesh = NamedSharding = P = None  # type: ignore[assignment]


_ROPE_BANDS_KEYS = frozenset({"pre_adapter.rope.bands", "block.rope.bands"})


def _shard_map(fn, *, mesh, in_specs, out_specs, check_vma=False):
  if hasattr(jax, "shard_map"):
    return jax.shard_map(
        fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=check_vma
    )
  from jax.experimental.shard_map import shard_map as _exp_shard_map

  return _exp_shard_map(
      fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=check_vma
  )


def _put_replicated(arr_np: np.ndarray, mesh: Any | None, target_dtype: Any) -> Any:
  from diffusers_tpu.distributed import make_global_array

  dt = jnp.dtype(target_dtype)
  if arr_np.dtype != np.dtype(dt):
    arr_np = arr_np.astype(np.dtype(dt))
  arr_np = np.ascontiguousarray(arr_np)
  if mesh is None:
    return jnp.asarray(arr_np, dtype=dt)
  return make_global_array(arr_np, NamedSharding(mesh, P()))


@dataclass
class TorchaxRefinerBundle:
  """JAX-backed parameter bundle matching :class:`Magi2RefinerTransformerTorch`."""

  config: Magi2RefinerConfig
  dtype: Any
  pre_params: dict[str, Any]
  post_params: dict[str, Any]
  layers: list[dict[str, Any]]


def _is_m3_linear_key(subkey: str, num_modality: int) -> bool:
  if num_modality <= 1 or not subkey.endswith(".weight"):
    return False
  return any(
      tok in subkey
      for tok in (
          "linear_qkv.",
          "linear_g.",
          "linear_proj.",
          "up_gate_proj.",
          "down_proj.",
      )
  )


def _is_norm_key(subkey: str) -> bool:
  return any(
      tok in subkey
      for tok in (
          "pre_norm.",
          "q_norm.",
          "k_norm.",
          "final_norm_",
      )
  )


def load_torchax_refiner(
    checkpoint_dir: str | Path,
    *,
    config: Magi2RefinerConfig | None = None,
    mesh: Any | None = None,
    dtype: Any = None,
    sharding: str = "replicated",
    axis_name: str = "cp",
    num_workers: int = 8,
    verbose: bool = True,
) -> TorchaxRefinerBundle:
  """Parallel-stream 6.72B MAGI-2 Refiner safetensors into a JAX-backed torchax bundle."""
  del sharding, axis_name  # 6.72B (13.4 GB bf16) replicates cleanly on v7x/v6e.
  if jax is None or jnp is None:
    raise ImportError("load_torchax_refiner requires JAX.")

  from ...safetensors_io import safe_open

  cfg = config or Magi2RefinerConfig()
  j_dtype = jnp.bfloat16 if dtype is None else dtype
  ckpt, weight_map = load_safetensors_weight_map(checkpoint_dir)

  by_shard: dict[str, list[str]] = {}
  for k, sh in weight_map.items():
    if k in _ROPE_BANDS_KEYS:
      continue
    by_shard.setdefault(str(ckpt / sh), []).append(k)

  pre_params: dict[str, Any] = {}
  post_params: dict[str, Any] = {}
  layers: list[dict[str, Any]] = [{} for _ in range(cfg.num_layers)]

  t0 = time.perf_counter()

  def _load_one_shard(item: tuple[str, list[str]]) -> list[tuple[str, Any]]:
    shard_path, keys = item
    key_set = set(keys)
    out: list[tuple[str, Any]] = []
    with safe_open(shard_path, framework="np") as reader:
      ordered = [k for k in reader.keys() if k in key_set]
      for key in ordered:
        arr = reader.get_tensor(key)
        if key.startswith("pre_adapter.") or key.startswith("post_adapter."):
          out.append((key, _put_replicated(np.ascontiguousarray(arr), mesh, jnp.float32)))
        elif key.startswith("block.layers."):
          parts = key.split(".")
          li = int(parts[2])
          subkey = ".".join(parts[3:])
          num_mod = 3 if li in cfg.mm_layers else 1
          if _is_norm_key(subkey):
            if num_mod == 1:
              arr = arr.reshape(-1)
            else:
              arr = arr.reshape(num_mod, -1)
            out.append((key, _put_replicated(np.ascontiguousarray(arr), mesh, jnp.float32)))
          elif _is_m3_linear_key(subkey, num_mod):
            # Checkpoint stores (3 * out, in) -> (3, in, out) for jax.lax.ragged_dot
            m_out, in_f = arr.shape
            out_f = m_out // num_mod
            arr_t = np.ascontiguousarray(
                arr.reshape(num_mod, out_f, in_f).transpose(0, 2, 1)
            )
            out.append((key, _put_replicated(arr_t, mesh, j_dtype)))
          else:
            out.append((key, _put_replicated(np.ascontiguousarray(arr), mesh, j_dtype)))
    return out

  loaded = 0
  items = sorted(by_shard.items())
  max_w = max(1, min(int(num_workers), len(items)))
  if max_w > 1:
    with ThreadPoolExecutor(max_workers=max_w) as pool:
      for shard_res in pool.map(_load_one_shard, items):
        for key, arr_j in shard_res:
          if key.startswith("pre_adapter."):
            pre_params[key[len("pre_adapter.") :]] = arr_j
          elif key.startswith("post_adapter."):
            post_params[key[len("post_adapter.") :]] = arr_j
          else:
            parts = key.split(".")
            layers[int(parts[2])][".".join(parts[3:])] = arr_j
          loaded += 1
  else:
    for item in items:
      for key, arr_j in _load_one_shard(item):
        if key.startswith("pre_adapter."):
          pre_params[key[len("pre_adapter.") :]] = arr_j
        elif key.startswith("post_adapter."):
          post_params[key[len("post_adapter.") :]] = arr_j
        else:
          parts = key.split(".")
          layers[int(parts[2])][".".join(parts[3:])] = arr_j
        loaded += 1

  if verbose:
    print(
        f"[torchax_refiner_dit] Streamed {loaded} Refiner tensors ({j_dtype}) in "
        f"{time.perf_counter() - t0:.2f}s",
        flush=True,
    )
  return TorchaxRefinerBundle(
      config=cfg,
      dtype=j_dtype,
      pre_params=pre_params,
      post_params=post_params,
      layers=layers,
  )


def torchax_refiner_bundle_from_torch_model(
    model: Magi2RefinerTransformerTorch,
    *,
    mesh: Any | None = None,
    dtype: Any = None,
) -> TorchaxRefinerBundle:
  """Convert an in-memory :class:`Magi2RefinerTransformerTorch` into a :class:`TorchaxRefinerBundle`."""
  if jax is None or jnp is None:
    raise ImportError("torchax_refiner_bundle_from_torch_model requires JAX.")

  def _to_jax(t: torch.Tensor, target_dtype: Any | None = None) -> Any:
    if t.dtype == torch.bfloat16:
      arr = t.detach().cpu().float().numpy()
      dt = jnp.bfloat16 if target_dtype is None else target_dtype
    else:
      arr = t.detach().cpu().numpy()
      dt = jnp.float32 if target_dtype is None else target_dtype
    return _put_replicated(np.ascontiguousarray(arr), mesh, dt)

  j_dtype = (
      dtype
      if dtype is not None
      else (jnp.bfloat16 if model.dtype == torch.bfloat16 else jnp.float32)
  )
  pre_params = {k: _to_jax(v, jnp.float32) for k, v in model.pre_adapter.named_parameters()}
  post_params = {k: _to_jax(v, jnp.float32) for k, v in model.post_adapter.named_parameters()}
  layers: list[dict[str, Any]] = []
  for lyr in model.layers:
    ld: dict[str, Any] = {}
    for k, v in lyr.named_parameters():
      dt = jnp.float32 if _is_norm_key(k) else j_dtype
      ld[k] = _to_jax(v, dt)
    layers.append(ld)

  return TorchaxRefinerBundle(
      config=model.config,
      dtype=j_dtype,
      pre_params=pre_params,
      post_params=post_params,
      layers=layers,
  )


def _stack_layer_dicts(
    layer_dicts: list[dict[str, Any]], *, mesh: Any | None
) -> dict[str, Any]:
  keys = sorted(layer_dicts[0].keys())
  out: dict[str, Any] = {}
  rep_sh = NamedSharding(mesh, P()) if mesh is not None else None
  for k in keys:
    arrs = [d[k] for d in layer_dicts]
    if rep_sh is not None:
      st = jax.jit(lambda xs: jnp.stack(xs, axis=0), out_shardings=rep_sh)(arrs)
    else:
      st = jnp.stack(arrs, axis=0)
    out[k] = st
  return out


def _group_refiner_segments(
    config: Magi2RefinerConfig,
    layers: list[dict[str, Any]],
    *,
    scan_layers: bool,
    mesh: Any | None,
) -> tuple[list[tuple[bool, int, list[int]]], tuple[dict[str, Any], ...]]:
  """Group contiguous identical layers (e.g. layers 2..27) for ``jax.lax.scan``."""
  from diffusers_tpu.distributed import device_put_global

  n_layers = len(layers)

  def _sig(li: int) -> int:
    return 3 if li in config.mm_layers else 1

  segments: list[tuple[bool, int, list[int]]] = []
  idx = 0
  while idx < n_layers:
    if idx == 0 or not scan_layers or n_layers < 4:
      segments.append((False, idx, [idx]))
      idx += 1
      continue
    sig = _sig(idx)
    j = idx + 1
    while j < n_layers and _sig(j) == sig:
      j += 1
    run = list(range(idx, j))
    if len(run) >= 3:
      segments.append((True, run[0], run))
    else:
      for k in run:
        segments.append((False, k, [k]))
    idx = j

  rep_sh = NamedSharding(mesh, P()) if mesh is not None else None
  seg_states: list[dict[str, Any]] = []
  for is_scan, _rep_idx, run in segments:
    if is_scan:
      seg_states.append(_stack_layer_dicts([layers[k] for k in run], mesh=mesh))
    else:
      d = layers[run[0]]
      if rep_sh is not None:
        d = device_put_global(d, rep_sh)
      seg_states.append(d)
  return segments, tuple(seg_states)


def _build_templates(
    config: Magi2RefinerConfig, compute_dtype: Any
) -> tuple[RefinerPreAdapterTorch, RefinerPostAdapterTorch, dict[int, RefinerLayerTorch]]:
  pt_dtype = torch.float32 if compute_dtype == jnp.float32 else torch.bfloat16
  with torch.device("meta"):
    pre_tpl = RefinerPreAdapterTorch(config)
    post_tpl = RefinerPostAdapterTorch(config)
    layer_tpls = {
        3: RefinerLayerTorch(config, 0, dtype=pt_dtype),
        1: RefinerLayerTorch(config, 2 if config.num_layers > 2 else 0, dtype=pt_dtype),
    }
    # Ensure num_modality=1 template even for tiny test configs where mm_layers=(0,).
    if layer_tpls[1].num_modality != 1:
      for li in range(config.num_layers):
        if li not in config.mm_layers:
          layer_tpls[1] = RefinerLayerTorch(config, li, dtype=pt_dtype)
          break
  return pre_tpl, post_tpl, layer_tpls


def _build_torchax_refiner_hooks(
    env: Any,
    layout: RefinerAttentionLayout,
    *,
    mesh: Any | None,
    cp_axis: str | None,
    parallel_mode: str,
    attn_impl: str | None,
    in_shard_map: bool,
) -> Magi2RefinerTpuHooks:
  def _grouped_linear(x_t, w_t, gs_t, _mod_t):
    x_j, w_j, gs_j = env.t2j_iso((x_t, w_t, gs_t))
    prec = lax.Precision.HIGHEST if x_j.dtype == jnp.float32 else None
    out_j = lax.ragged_dot(x_j, w_j, gs_j, precision=prec)
    return env.j2t_iso(out_j)

  def _fp32_matmul_highest(a_t, b_t):
    a_j, b_j = env.t2j_iso((a_t, b_t))
    return env.j2t_iso(jnp.matmul(a_j, b_j, precision=lax.Precision.HIGHEST))

  def _block_grid_attn(q_t, k_t, v_t, blen_t):
    q_j, k_j, v_j, blen_j = env.t2j_iso((q_t, k_t, v_t, blen_t))
    out_j = refiner_sparse_attention(
        q_j,
        k_j,
        v_j,
        blen_j,
        layout=layout,
        mesh=mesh,
        cp_axis=cp_axis,
        parallel_mode=parallel_mode,
        impl=attn_impl,
        in_shard_map=in_shard_map,
    )
    return env.j2t_iso(out_j)

  # Ulysses CP all-to-all is performed inside refiner_sparse_attention itself.
  return Magi2RefinerTpuHooks(
      cp_size=1,
      ulysses_s2h=None,
      ulysses_h2s=None,
      grouped_linear=_grouped_linear,
      block_grid_attn=_block_grid_attn,
      fp32_matmul_highest=_fp32_matmul_highest,
  )


def _run_pre_adapter_torchax(
    env: Any,
    pre_tpl: RefinerPreAdapterTorch,
    pre_p: dict[str, Any],
    video_packed: Any,
    audio_tokens: Any | None,
    text_packed: Any | None,
    hooks: Magi2RefinerTpuHooks,
) -> Any:
  from torch.func import functional_call

  p_t = env.j2t_iso(pre_p)
  v_t = env.j2t_iso(video_packed)
  a_t = env.j2t_iso(audio_tokens) if audio_tokens is not None else None
  txt_t = env.j2t_iso(text_packed) if text_packed is not None else None
  out_t = functional_call(pre_tpl, p_t, (v_t, a_t, txt_t), {"hooks": hooks})
  return env.t2j_iso(out_t)


def _run_post_adapter_torchax(
    env: Any,
    post_tpl: RefinerPostAdapterTorch,
    post_p: dict[str, Any],
    x_full: Any,
    modality_lens: tuple[int, int, int],
    hooks: Magi2RefinerTpuHooks,
) -> tuple[Any, Any | None]:
  from torch.func import functional_call

  n_v, n_a, _ = modality_lens
  p_t = env.j2t_iso(post_p)
  xv_t = env.j2t_iso(x_full[:n_v])
  out_v_t = functional_call(post_tpl, p_t, (xv_t,), {"hooks": hooks})
  out_v = env.t2j_iso(out_v_t)
  if n_a <= 0:
    return out_v, None
  # Optional audio head (unused in 1080p video-only Refiner, kept for parity).
  xa_j = x_full[n_v : n_v + n_a].astype(jnp.float32)
  inv_rms = lax.rsqrt(jnp.mean(xa_j * xa_j, axis=-1, keepdims=True) + jnp.float32(1e-6))
  xa_norm = xa_j * inv_rms * (jnp.float32(1.0) + post_p["final_norm_audio.weight"])
  out_a = jnp.matmul(
      xa_norm, post_p["final_linear_audio.weight"].T, precision=lax.Precision.HIGHEST
  )
  return out_v, out_a


def make_torchax_refiner_jitted_forward(
    bundle: TorchaxRefinerBundle,
    layout: RefinerAttentionLayout,
    *,
    mesh: Any = None,
    cp_axis: str | None = None,
    parallel_mode: str = "cp",
    compute_dtype: Any = None,
    attn_impl: str | None = None,
    scan_layers: bool = True,
) -> tuple[Callable[..., tuple[Any, Any | None]], Any, Any]:
  """Compile Stage 2 Refiner via ``torchax`` + ``jax.lax.scan`` (CP=8 or single-device)."""
  import torchax

  env = torchax.default_env()
  cfg = bundle.config
  c_dtype = bundle.dtype if compute_dtype is None else compute_dtype
  pre_tpl, post_tpl, layer_tpls = _build_templates(cfg, c_dtype)
  segments, seg_states = _group_refiner_segments(
      cfg, bundle.layers, scan_layers=scan_layers, mesh=mesh
  )
  from diffusers_tpu.distributed import device_put_global, make_global_array

  rep_sh = NamedSharding(mesh, P()) if mesh is not None else None
  pre_st = (
      device_put_global(bundle.pre_params, rep_sh)
      if rep_sh is not None
      else bundle.pre_params
  )
  post_st = (
      device_put_global(bundle.post_params, rep_sh)
      if rep_sh is not None
      else bundle.post_params
  )
  packed_state = (pre_st, seg_states, post_st)

  use_shard_map = (
      mesh is not None and mesh.size > 1 and parallel_mode == "cp"
  )
  axis = (
      cp_axis or ("cp" if "cp" in mesh.axis_names else mesh.axis_names[0])
      if mesh is not None
      else None
  )

  n_v, n_a, n_t = layout.modality_lens
  mod_ids_np = np.concatenate([
      np.zeros((n_v,), dtype=np.int32),
      np.ones((n_a,), dtype=np.int32),
      np.full((n_t,), 2, dtype=np.int32),
  ])
  if use_shard_map and mesh is not None and axis is not None:
    mod_ids_j = make_global_array(mod_ids_np, NamedSharding(mesh, P(axis,)))
  else:
    mod_ids_j = jnp.asarray(mod_ids_np, dtype=jnp.int32)

  hooks = _build_torchax_refiner_hooks(
      env,
      layout,
      mesh=mesh,
      cp_axis=axis,
      parallel_mode=parallel_mode,
      attn_impl=attn_impl,
      in_shard_map=use_shard_map,
  )

  from torch.func import functional_call

  def _run_layer(layer_p, x_j, rope_j, blen_j, mod_j, gs_j, num_mod: int):
    tpl = layer_tpls[num_mod]
    with env:
      p_t = env.j2t_iso(layer_p)
      x_t, r_t, b_t, m_t, g_t = env.j2t_iso((x_j, rope_j, blen_j, mod_j, gs_j))
      out_t = functional_call(
          tpl,
          p_t,
          (x_t, r_t, b_t, m_t, g_t),
          {"layout": layout, "hooks": hooks},
      )
      return env.t2j_iso(out_t)

  def _run_all_layers(layer_ss, x_loc, rope_loc, mod_loc, blen_loc):
    gs_loc = jnp.bincount(mod_loc, length=3).astype(jnp.int32)
    cur = x_loc
    for (is_scan, rep_idx, _run), lst in zip(segments, layer_ss):
      num_mod = 3 if rep_idx in cfg.mm_layers else 1
      if is_scan:
        def _step(carry, one_st, _nm=num_mod):
          nxt = _run_layer(one_st, carry, rope_loc, blen_loc, mod_loc, gs_loc, _nm)
          return nxt, None

        cur, _ = lax.scan(_step, cur, lst)
      else:
        cur = _run_layer(lst, cur, rope_loc, blen_loc, mod_loc, gs_loc, num_mod)
    return cur

  if use_shard_map and mesh is not None and axis is not None:
    layer_specs = jax.tree_util.tree_map(lambda _: P(), seg_states)
    run_layers_sharded = _shard_map(
        _run_all_layers,
        mesh=mesh,
        in_specs=(layer_specs, P(axis, None), P(axis, None), P(axis,), P()),
        out_specs=P(axis, None),
    )

    @jax.jit
    def _forward(st, video_packed, text_packed, rope_96, kv_blen, audio_tokens=None):
      pre_s, layer_ss, post_s = st
      with env:
        x = _run_pre_adapter_torchax(
            env, pre_tpl, pre_s, video_packed, audio_tokens, text_packed, hooks
        ).astype(c_dtype)
      x_s = lax.with_sharding_constraint(x, NamedSharding(mesh, P(axis, None)))
      rope_s = lax.with_sharding_constraint(rope_96, NamedSharding(mesh, P(axis, None)))
      x_out = run_layers_sharded(layer_ss, x_s, rope_s, mod_ids_j, kv_blen)
      with env:
        return _run_post_adapter_torchax(
            env, post_tpl, post_s, x_out, layout.modality_lens, hooks
        )

    return _forward, ("torchax_refiner_cp", segments), packed_state

  @jax.jit
  def _forward_single(st, video_packed, text_packed, rope_96, kv_blen, audio_tokens=None):
    pre_s, layer_ss, post_s = st
    with env:
      x = _run_pre_adapter_torchax(
          env, pre_tpl, pre_s, video_packed, audio_tokens, text_packed, hooks
      ).astype(c_dtype)
    x_out = _run_all_layers(layer_ss, x, rope_96, mod_ids_j, kv_blen)
    with env:
      return _run_post_adapter_torchax(
          env, post_tpl, post_s, x_out, layout.modality_lens, hooks
      )

  return _forward_single, ("torchax_refiner_single", segments), packed_state


def make_torchax_refiner_cfg_jitted_forward(
    bundle: TorchaxRefinerBundle,
    layout: RefinerAttentionLayout,
    *,
    mesh: Any,
    cfg_axis: str = "cfg",
    cp_axis: str = "cp",
    compute_dtype: Any = None,
    attn_impl: str | None = None,
    scan_layers: bool = True,
) -> tuple[Callable[..., Any], Any, Any]:
  """Compile a fused 2-branch CFG-parallel Refiner via ``torchax`` on ``(cfg=2, cp=N)``."""
  import torchax

  if mesh is None or cfg_axis not in mesh.axis_names or cp_axis not in mesh.axis_names:
    raise ValueError(
        f"make_torchax_refiner_cfg_jitted_forward requires a 2D mesh with axes "
        f"({cfg_axis!r}, {cp_axis!r}); got {getattr(mesh, 'axis_names', None)}"
    )
  if int(mesh.shape[cfg_axis]) != 2:
    raise ValueError(f"Expected mesh.shape[{cfg_axis!r}] == 2, got {mesh.shape[cfg_axis]}")

  env = torchax.default_env()
  cfg = bundle.config
  c_dtype = bundle.dtype if compute_dtype is None else compute_dtype
  pre_tpl, post_tpl, layer_tpls = _build_templates(cfg, c_dtype)
  segments, seg_states = _group_refiner_segments(
      cfg, bundle.layers, scan_layers=scan_layers, mesh=mesh
  )
  from diffusers_tpu.distributed import device_put_global, make_global_array

  rep_sh = NamedSharding(mesh, P())
  pre_st = device_put_global(bundle.pre_params, rep_sh)
  post_st = device_put_global(bundle.post_params, rep_sh)
  packed_state = (pre_st, seg_states, post_st)

  n_v, n_a, n_t = layout.modality_lens
  mod_ids_np = np.concatenate([
      np.zeros((n_v,), dtype=np.int32),
      np.ones((n_a,), dtype=np.int32),
      np.full((n_t,), 2, dtype=np.int32),
  ])
  mod_ids_sharded = make_global_array(
      mod_ids_np, NamedSharding(mesh, P(cp_axis,))
  )
  layer_specs = jax.tree_util.tree_map(lambda _: P(), seg_states)

  hooks = _build_torchax_refiner_hooks(
      env,
      layout,
      mesh=mesh,
      cp_axis=cp_axis,
      parallel_mode="cp",
      attn_impl=attn_impl,
      in_shard_map=True,
  )

  from torch.func import functional_call

  def _run_layer(layer_p, x_j, rope_j, blen_j, mod_j, gs_j, num_mod: int):
    tpl = layer_tpls[num_mod]
    with env:
      p_t = env.j2t_iso(layer_p)
      x_t, r_t, b_t, m_t, g_t = env.j2t_iso((x_j, rope_j, blen_j, mod_j, gs_j))
      out_t = functional_call(
          tpl,
          p_t,
          (x_t, r_t, b_t, m_t, g_t),
          {"layout": layout, "hooks": hooks},
      )
      return env.t2j_iso(out_t)

  def _run_layers_cfg_local(layer_ss, x_loc, rope_loc, mod_loc, blen_loc):
    # x_loc: (1, S//cp, D), rope_loc: (1, S//cp, 96), blen_loc: (1, num_kv_blocks)
    cur = x_loc[0]
    rope_1 = rope_loc[0]
    blen_1 = blen_loc[0]
    gs_loc = jnp.bincount(mod_loc, length=3).astype(jnp.int32)
    for (is_scan, rep_idx, _run), lst in zip(segments, layer_ss):
      num_mod = 3 if rep_idx in cfg.mm_layers else 1
      if is_scan:
        def _step(carry, one_st, _nm=num_mod):
          nxt = _run_layer(one_st, carry, rope_1, blen_1, mod_loc, gs_loc, _nm)
          return nxt, None

        cur, _ = lax.scan(_step, cur, lst)
      else:
        cur = _run_layer(lst, cur, rope_1, blen_1, mod_loc, gs_loc, num_mod)
    return cur[None, ...]

  run_layers_cfg_sharded = _shard_map(
      _run_layers_cfg_local,
      mesh=mesh,
      in_specs=(
          layer_specs,
          P(cfg_axis, cp_axis, None),
          P(cfg_axis, cp_axis, None),
          P(cp_axis,),
          P(cfg_axis, None),
      ),
      out_specs=P(cfg_axis, cp_axis, None),
  )

  @jax.jit
  def _forward_cfg(st, video_packed, text_packed_2, rope_2, kv_blen_2, cfg_scale):
    pre_s, layer_ss, post_s = st
    with env:
      x_c = _run_pre_adapter_torchax(
          env, pre_tpl, pre_s, video_packed, None, text_packed_2[0], hooks
      ).astype(c_dtype)
      x_u = _run_pre_adapter_torchax(
          env, pre_tpl, pre_s, video_packed, None, text_packed_2[1], hooks
      ).astype(c_dtype)
    x_2 = jnp.stack([x_c, x_u], axis=0)
    x_2 = lax.with_sharding_constraint(x_2, NamedSharding(mesh, P(cfg_axis, cp_axis, None)))
    rope_s = lax.with_sharding_constraint(rope_2, NamedSharding(mesh, P(cfg_axis, cp_axis, None)))
    blen_s = lax.with_sharding_constraint(kv_blen_2, NamedSharding(mesh, P(cfg_axis, None)))

    x_out_2 = run_layers_cfg_sharded(layer_ss, x_2, rope_s, mod_ids_sharded, blen_s)

    with env:
      v_c, _ = _run_post_adapter_torchax(
          env, post_tpl, post_s, x_out_2[0], layout.modality_lens, hooks
      )
      v_u, _ = _run_post_adapter_torchax(
          env, post_tpl, post_s, x_out_2[1], layout.modality_lens, hooks
      )
    return v_u + cfg_scale.astype(jnp.float32) * (v_c - v_u)

  return _forward_cfg, ("torchax_refiner_cfg", segments), packed_state


__all__ = [
    "TorchaxRefinerBundle",
    "load_torchax_refiner",
    "torchax_refiner_bundle_from_torch_model",
    "make_torchax_refiner_jitted_forward",
    "make_torchax_refiner_cfg_jitted_forward",
]
