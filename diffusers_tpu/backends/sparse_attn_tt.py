"""Temporal-window block-sparse attention for torch_tpu (port of torchax `--sparse-window`).

Lossy. The first `dense_steps` DiT calls are dense; afterwards each video row
only attends to video rows within `window` latent frames (text and audio rows
still attend to everything). On torchax 768p/345 frames sparsity alone took
120.5 -> 90.3 s at DINO 0.9733 (see README "Which half of the recipe costs
the quality?").

Three pieces:

1. Kernel: `sparse_splash.attention` has the same interface as the dense
   `kernels/splash.attention` plus a `kv_table` (kv blocks each q block
   visits). It is registered via `jax_op` as in `ours_splash_tt`.
2. When to go sparse: DiT calls are counted (including skipped-step calls,
   matching torchax's `calls_this_request`); from call `dense_steps` on we
   switch to sparse. Video start and rows per frame are derived once per
   request from `video_indices` / `position_ids`.
3. Compile cache: sparse and dense programs have identical input shapes, so
   the `AotBlocks` cache key includes the sparse flag. Ops must be
   registered before tracing (see `ours_splash_tt`), hence
   `AotBlocks.PRE_TRACE`.
"""

from __future__ import annotations

import functools
import os

# Must be a module-level import: with `from __future__ import annotations`,
# `jax_op` resolves the "jax.Array" annotation string in module globals.
import jax
import jax.numpy as jnp
import numpy as np

STATE: dict = {"active": False, "layout": None, "op": None, "slab_ops": None,
               "op_key": None, "seq": 0, "calls": 0}
_REGISTERED: dict = {}


def _table(seq, layout, bq, bkv):
  """Kv blocks each q block attends to, in ascending order.

  Copy of `Sparsity.table` in `models/minimax_h3/h3_tpu.py`; not imported
  because that module imports torchax, which the torch_tpu env lacks.
  """
  if layout[0] == "tail":
    # `text_bucket_tt` reorder: target video rows [0, V), everything else
    # (text, conditions, audio, padding) after it and global.
    _, V, rows_per_frame, window = layout
    block_q, block_kv = min(bq, seq), min(bkv, seq)
    reach = window * rows_per_frame
    num_q, num_kv = -(-seq // block_q), -(-seq // block_kv)
    rows = []
    for i in range(num_q):
      q0, q1 = i * block_q, min((i + 1) * block_q, seq)
      rows.append([
          j for j in range(num_kv)
          if q1 > V or min((j + 1) * block_kv, seq) > V
          or (j * block_kv < q1 + reach
              and min((j + 1) * block_kv, seq) > q0 - reach)
      ])
    return rows
  video_start, rows_per_frame, window = layout
  block_q, block_kv = min(bq, seq), min(bkv, seq)
  reach = window * rows_per_frame
  num_q, num_kv = -(-seq // block_q), -(-seq // block_kv)
  rows = []
  for i in range(num_q):
    q0, q1 = i * block_q, min((i + 1) * block_q, seq)
    rows.append([
        j for j in range(num_kv)
        if q0 < video_start or j * block_kv < video_start
        or (j * block_kv < q1 + reach
            and min((j + 1) * block_kv, seq) > q0 - reach)
    ])
  return rows


def register(seq: int, bq: int, bkv: int, fixed_m: bool):
  """Register a sparse op for the current layout (call before compiling)."""
  import torch
  from diffusers_tpu.kernels import sparse_splash

  qk_fp8 = os.environ.get("DT_OURS_QK_FP8") == "1"
  pv_fp8 = os.environ.get("DT_OURS_PV_FP8") == "1"
  vmem_scratch = os.environ.get("DT_SPLASH_VMEM_SCRATCH", "1") == "1"
  cost_est = os.environ.get("DT_SPLASH_COST_ESTIMATE", "1") == "1"
  par_q = os.environ.get("DT_SPLASH_PARALLEL_Q", "1") == "1"
  in_vmem_t = os.environ.get("DT_SPLASH_IN_VMEM_T", "1") == "1"
  fixed_only = os.environ.get("DT_SPLASH_FIXED_ONLY", "0").strip().lower()
  if (fixed_only in ("cond", "1", "true")
      and os.environ.get("DT_SPLASH_COND_DENSE_ONLY", "0") == "1"):
    fixed_only = "0"
  layout = STATE["layout"]
  from diffusers_tpu.backends.ours_splash_tt import _qslab_cuts, _use_kv_last_only, kv_bkv
  from diffusers_tpu.backends.tt_common import is_v7x_topology
  kv_last_only = False
  _is_tail = layout[0] in ("tail", "tail_topk")
  _is_topk = layout[0] in ("topk", "tail_topk")
  if _is_tail:
    bkv = kv_bkv(seq)
    kv_last_only = _use_kv_last_only(seq, bkv)
    if not kv_last_only and not is_v7x_topology():
      r_k = seq % 4096
      if r_k == 0 or r_k > 2560:
        bkv = 2048
        kv_last_only = _use_kv_last_only(seq, bkv)
  cuts = _qslab_cuts(seq)
  cuts_key = tuple(cuts) if cuts is not None else None
  _per_head_tk = os.environ.get("DT_SPARSE_TOPK_PER_HEAD", "1") == "1"
  key = (seq, layout, bq, bkv, fixed_m, qk_fp8, pv_fp8, vmem_scratch, cost_est,
         par_q, in_vmem_t, fixed_only, kv_last_only, cuts_key,
         _per_head_tk if _is_topk else None)
  if key in _REGISTERED:
    op, slab_ops, op_sm, slab_ops_sm = _REGISTERED[key]
    STATE["op"], STATE["slab_ops"] = op, slab_ops
    STATE["op_sm100"], STATE["slab_ops_sm100"] = op_sm, slab_ops_sm
    STATE["op_key"], STATE["seq"] = key, seq
    return

  from diffusers_tpu.backends import ours_splash_tt as _ot_reg
  pre_scaled = bool(getattr(_ot_reg, "_Q_PRESCALED", False))

  if _is_topk:
    _, _v_bound, _ratio = layout
    block_q, block_kv = min(bq, seq), min(bkv, seq)
    num_kv = -(-seq // block_kv)
    glob_cols = [
        j for j in range(num_kv)
        if (min((j + 1) * block_kv, seq) > _v_bound if _is_tail
            else j * block_kv < _v_bound)
    ]

    def _build_mand_tt(s_off: int, s_len: int):
      nq_l = -(-s_len // block_q)
      m = np.zeros((nq_l, num_kv), dtype=np.bool_)
      for qi in range(nq_l):
        q0, q1 = s_off + qi * block_q, min(s_off + (qi + 1) * block_q, seq)
        for gj in glob_cols:
          m[qi, gj] = True
        for kj in range(num_kv):
          if kj * block_kv < q1 and min((kj + 1) * block_kv, seq) > q0:
            m[qi, kj] = True
      return m

    max_mand = int(_build_mand_tt(0, seq).sum(axis=1).max())
    k_keep = max(4, max_mand, int(round(float(_ratio) * num_kv)))
    if k_keep >= num_kv:
      _REGISTERED[key] = (None, None, None, None)
      STATE["op"] = STATE["slab_ops"] = None
      STATE["op_sm100"] = STATE["slab_ops_sm100"] = None
      STATE["op_key"], STATE["seq"] = key, seq
      print(f"  [sparse-topk] k_keep={k_keep} >= {num_kv} kv blocks "
            f"(max_mand={max_mand}), same as dense; not switching", flush=True)
      return
    k_pad = num_kv * block_kv - seq
    k_den = np.full((num_kv,), float(block_kv), dtype=np.float32)
    if k_pad > 0:
      k_den[-1] = float(seq - (num_kv - 1) * block_kv)
    k_den_j = jnp.asarray(k_den)[None, :, None]

    def _make_topk_fn(s_off: int, s_len: int, sm=None):
      nq = -(-s_len // block_q)
      q_pad = nq * block_q - s_len
      mand_j = jnp.asarray(_build_mand_tt(s_off, s_len))

      def _run(query, key, value, kv_len_s):
        B, H, _, D = query.shape
        qp = jnp.pad(query, ((0, 0), (0, 0), (0, q_pad), (0, 0))) if q_pad else query
        kp = jnp.pad(key, ((0, 0), (0, 0), (0, k_pad), (0, 0))) if k_pad else key
        q_bar = qp.reshape(B, H, nq, block_q, D).astype(jnp.float32).mean(axis=(0, 3))
        k_bar = kp.reshape(B, H, num_kv, block_kv, D).astype(jnp.float32).sum(axis=(0, 3)) / (B * k_den_j)
        if _per_head_tk:
          sc = jnp.einsum("hqd,hkd->hqk", q_bar, k_bar)
          sc = jnp.where(mand_j[None, :, :], jnp.float32(1e9), sc)
          _, top_idx = jax.lax.top_k(sc, k_keep)
          tab = jnp.sort(top_idx, axis=-1).astype(jnp.int32)
          cnt = jnp.full((H, nq), k_keep, jnp.int32)
        else:
          sc = jnp.einsum("hqd,hkd->qk", q_bar, k_bar)
          sc = jnp.where(mand_j, jnp.float32(1e9), sc)
          _, top_idx = jax.lax.top_k(sc, k_keep)
          tab = jnp.sort(top_idx, axis=-1).astype(jnp.int32)[None, :, :]
          cnt = jnp.full((1, nq), k_keep, jnp.int32)
        kw = dict(
            scale=None, block_q=bq, block_kv=bkv, block_kv_compute=bkv,
            use_fixed_m=fixed_m, qk_fp8=qk_fp8, pv_fp8=pv_fp8,
            kv_table_dyn=(tab, cnt),
            use_vmem_scratch=vmem_scratch, use_cost_estimate=cost_est,
            pre_scaled=pre_scaled, static_m=sm, transpose_out=in_vmem_t,
        )
        if kv_len_s is not None:
          kw["kv_len"] = kv_len_s
          kw["kv_mask_last_only"] = kv_last_only
        else:
          kw["fixed_m_only"] = fixed_only
        return sparse_splash.attention(query, key, value, **kw)

      if _is_tail:
        def fn(query: jax.Array, key: jax.Array, value: jax.Array,
               kv_len: jax.Array) -> jax.Array:
          return _run(query, key, value, kv_len[0])
        return fn
      def fn(query: jax.Array, key: jax.Array, value: jax.Array) -> jax.Array:
        return _run(query, key, value, None)
      return fn

    def _reg_tk(op_name, s_off, s_len, sm):
      o = torch.tpu.pallas.jax_op(op_name, _make_topk_fn(s_off, s_len, sm))
      if _is_tail:
        o.register_fake(lambda query, key, value, kv_len:
                        torch.empty_like(query, memory_format=torch.contiguous_format))
      else:
        o.register_fake(lambda query, key, value:
                        torch.empty_like(query, memory_format=torch.contiguous_format))
      return o

    tag = "_tail" if _is_tail else ""
    name = (f"pallas::h3_topk_q{bq}_kv{bkv}_s{seq}_v{_v_bound}_k{k_keep}{tag}"
            + ("_ph" if _per_head_tk else "_sh")
            + ("_fm" if fixed_m else "")
            + ("_fp8" if qk_fp8 else "")
            + ("_pv8" if pv_fp8 else "")
            + ("_vscr" if vmem_scratch else "")
            + ("_cest" if cost_est else "")
            + ("_pq" if (vmem_scratch and par_q) else "")
            + ("_vt" if in_vmem_t else "")
            + ("_ps" if pre_scaled else "")
            + ("_lo" if kv_last_only else ""))
    want_sm = fixed_m and not pv_fp8 and pre_scaled
    op = _reg_tk(name, 0, seq, None)
    op_sm = _reg_tk(name + "_sm100", 0, seq, 100.0) if want_sm else None
    slab_ops = slab_ops_sm = None
    if cuts is not None and all(c % bq == 0 for c in cuts[:-1]):
      s_list, s_list_sm = [], []
      for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        s_list.append(_reg_tk(f"{name}_s{i}_{a}_{b}", a, b - a, None))
        s_list_sm.append(_reg_tk(f"{name}_sm100_s{i}_{a}_{b}", a, b - a, 100.0) if want_sm else None)
      slab_ops = tuple(s_list)
      slab_ops_sm = tuple(s_list_sm) if want_sm else None
    _REGISTERED[key] = (op, slab_ops, op_sm, slab_ops_sm)
    STATE["op"], STATE["slab_ops"] = op, slab_ops
    STATE["op_sm100"], STATE["slab_ops_sm100"] = op_sm, slab_ops_sm
    STATE["op_key"], STATE["seq"] = key, seq
    print(f"  [sparse-topk] registered {name}: keeps {k_keep}/{num_kv} kv blocks "
          f"({100 * k_keep / num_kv:.0f}%, per_head={_per_head_tk})"
          + (f" + {len(slab_ops)} Q-slab ops" if slab_ops is not None else "")
          + (" + sm100" if want_sm else ""),
          flush=True)
    return

  table = _table(seq, layout, bq, bkv)
  kept = sum(len(r) for r in table)
  full = len(table) * (-(-seq // min(bkv, seq)))
  if kept == full:
    # No block skipped means dense attention; use the dense kernel. This
    # happens for ref2va, where the window covers the whole sequence (same
    # as torchax). Forcing the sparse kernel here fails an assert at trace.
    _REGISTERED[key] = (None, None, None, None)
    STATE["op"] = STATE["slab_ops"] = None
    STATE["op_sm100"] = STATE["slab_ops_sm100"] = None
    STATE["op_key"], STATE["seq"] = key, seq
    print(f"  [sparse] layout {layout} keeps {kept}/{full} kv blocks, "
          f"same as dense; not switching to the sparse kernel", flush=True)
    return

  # Not functools.partial: `jax_op` infers the schema from the signature and
  # requires every parameter (even bound ones) to be annotated; this kernel's
  # `kv_table` is not.
  def _make_op_fn(kv_tab, sm=None):
    if layout[0] == "tail":
      def fn(query: jax.Array, key: jax.Array, value: jax.Array,
             kv_len: jax.Array) -> jax.Array:
        return sparse_splash.attention(
            query, key, value, scale=None, block_q=bq, block_kv=bkv,
            block_kv_compute=bkv, use_fixed_m=fixed_m, qk_fp8=qk_fp8,
            pv_fp8=pv_fp8, kv_table=kv_tab, kv_len=kv_len[0],
            kv_mask_last_only=kv_last_only,
            use_vmem_scratch=vmem_scratch, use_cost_estimate=cost_est,
            pre_scaled=pre_scaled, static_m=sm,
            transpose_out=in_vmem_t)
      return fn
    def fn(query: jax.Array, key: jax.Array, value: jax.Array) -> jax.Array:
      return sparse_splash.attention(
          query, key, value, scale=None, block_q=bq, block_kv=bkv,
          block_kv_compute=bkv, use_fixed_m=fixed_m, qk_fp8=qk_fp8,
          pv_fp8=pv_fp8, kv_table=kv_tab,
          use_vmem_scratch=vmem_scratch, use_cost_estimate=cost_est,
          pre_scaled=pre_scaled, static_m=sm,
          fixed_m_only=fixed_only, transpose_out=in_vmem_t)
    return fn

  if layout[0] == "tail":
    _, vs, rpf, win = layout
    tag = "_tail"
  else:
    vs, rpf, win = layout
    tag = ""
  name = (f"pallas::h3_sparse_q{bq}_kv{bkv}_s{seq}_v{vs}_r{rpf}_w{win}{tag}"
          + ("_fm" if fixed_m else "")
          + ("_fp8" if qk_fp8 else "")
          + ("_pv8" if pv_fp8 else "")
          + ("_vscr" if vmem_scratch else "")
          + ("_cest" if cost_est else "")
          + ("_pq" if (vmem_scratch and par_q) else "")
          + ("_vt" if in_vmem_t else "")
          + ("_ps" if pre_scaled else "")
          + ("_lo" if kv_last_only else "")
          + (f"_fo_{fixed_only}" if (fixed_m and fixed_only != "0" and layout[0] != "tail") else ""))
  op = torch.tpu.pallas.jax_op(name, _make_op_fn(table, None))
  want_sm = fixed_m and not pv_fp8 and pre_scaled
  op_sm = torch.tpu.pallas.jax_op(name + "_sm100", _make_op_fn(table, 100.0)) if want_sm else None
  slab_ops = None
  slab_ops_sm = None
  if cuts is not None and all(c % bq == 0 for c in cuts[:-1]):
    num_kv = -(-seq // min(bkv, seq))
    s_list = []
    s_list_sm = []
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
      sub_tab = table[a // bq : -(-b // bq)]
      kept_i = sum(len(r) for r in sub_tab)
      full_i = len(sub_tab) * num_kv
      if kept_i == full_i:
        s_list.append(None)
        s_list_sm.append(None)
      else:
        s_list.append(
            torch.tpu.pallas.jax_op(f"{name}_s{i}_{a}_{b}", _make_op_fn(sub_tab, None)))
        s_list_sm.append(
            torch.tpu.pallas.jax_op(f"{name}_sm100_s{i}_{a}_{b}", _make_op_fn(sub_tab, 100.0))
            if want_sm else None)
    slab_ops = tuple(s_list)
    slab_ops_sm = tuple(s_list_sm) if want_sm else None
  _REGISTERED[key] = (op, slab_ops, op_sm, slab_ops_sm)
  STATE["op"], STATE["slab_ops"] = op, slab_ops
  STATE["op_sm100"], STATE["slab_ops_sm100"] = op_sm, slab_ops_sm
  STATE["op_key"], STATE["seq"] = key, seq
  print(f"  [sparse] registered {name}: keeps {kept}/{full} kv blocks "
        f"({100 * kept / full:.0f}%)"
        + (f" + {len(slab_ops)} Q-slab ops" if slab_ops is not None else "")
        + (" + sm100" if want_sm else ""),
        flush=True)


def install(pipe, window: int, dense_steps: int, bq: int, bkv: int,
            fixed_m: bool, verbose=print, *, topk: float = 0.0):
  """Install the call-counting wrapper and pre-trace hook; returns a per-request reset."""
  import torch
  from diffusers_tpu.backends.aot_dit import AotBlocks

  # ref2va's DiT is `transformer_ref`. `_dit_of` is not imported from
  # torchtpu_h3 because that module runs as __main__ and would re-execute.
  try:
    tr = pipe.transformer
  except AttributeError:
    tr = pipe.transformer_ref
  inner = tr.forward   # keep existing _inputs_to_device / step-skip wrappers

  @functools.wraps(inner)
  def forward(*a, **k):
    if STATE["layout"] is None:
      video = k["video_indices"]
      pos = k["position_ids"]
      vi = video.to("cpu")
      audio = k.get("audio_indices")
      if audio is not None and audio.numel() > 0:
        target_vi = vi[vi > int(audio.to("cpu").max())]
        if target_vi.numel() > 0:
          vi = target_vi
      if topk > 0.0:
        STATE["layout"] = ("topk", int(vi.min()), round(float(topk), 4))
        verbose(f"  [sparse-topk] layout {STATE['layout']} (video start, keep ratio)",
                flush=True)
      else:
        times = pos.to("cpu")[vi, 0]
        STATE["layout"] = (int(vi.min()), int((times == times[0]).sum()),
                           window)
        verbose(f"  [sparse] layout {STATE['layout']} (video start, rows per frame, window)",
                flush=True)
    STATE["active"] = STATE["calls"] >= dense_steps
    STATE["calls"] += 1
    # Flip the global the dispatch function reads. Registration happens in
    # PRE_TRACE using the block's real input length, which can differ from
    # the `token_tags` length (it does for ref2va).
    from diffusers_tpu.backends import ours_splash_tt as _ot
    _ot.SPARSE_OP = STATE["op"] if STATE["active"] else None
    _ot.SPARSE_SLAB_OPS = STATE["slab_ops"] if STATE["active"] else None
    _ot.SPARSE_OP_SM100 = STATE.get("op_sm100") if STATE["active"] else None
    _ot.SPARSE_SLAB_OPS_SM100 = STATE.get("slab_ops_sm100") if STATE["active"] else None
    _ot.SPARSE_SEQ = STATE["seq"] if STATE["active"] else 0
    try:
      return inner(*a, **k)
    finally:
      STATE["active"] = False

  tr.forward = forward

  _dit_dim = int(getattr(getattr(tr, "proj_in", None), "out_features", 0) or 0)

  def pre_trace(args, kwargs):
    if not STATE["active"]:
      return
    hs = args[0] if args else kwargs.get("hidden_states")
    if isinstance(hs, tuple) and hs and all(isinstance(t, torch.Tensor) for t in hs):
      if _dit_dim and hs[0].shape[-1] != _dit_dim:
        return
      from diffusers_tpu.backends import text_bucket_tt as _tb
      seq = _tb.ALL_RUNS.get("seq", 0)
      if seq <= 0:
        return
    elif isinstance(hs, torch.Tensor) and hs.dim() >= 2:
      if _dit_dim and hs.shape[-1] != _dit_dim:
        return
      seq = hs.shape[1]
    else:
      return       # not a DiT block (e.g. VAE); ignore
    register(seq, bq, bkv, fixed_m)
    from diffusers_tpu.backends import ours_splash_tt as _ot
    _ot.SPARSE_OP = STATE["op"]
    _ot.SPARSE_SLAB_OPS = STATE["slab_ops"]
    _ot.SPARSE_OP_SM100 = STATE.get("op_sm100")
    _ot.SPARSE_SLAB_OPS_SM100 = STATE.get("slab_ops_sm100")
    _ot.SPARSE_SEQ = STATE["seq"]

  AotBlocks.PRE_TRACE.append(pre_trace)
  # Key on layout, not op_key: op_key is only set in PRE_TRACE inside
  # `_build`, so using it would change the key after the first compile and
  # trigger a needless recompile.
  AotBlocks.KEY_EXTRA.append(lambda: ("sparse", STATE["layout"])
                             if STATE["active"] else ("dense",))

  def reset():
    STATE.update(active=False, calls=0)

  if topk > 0.0:
    verbose(f"  [sparse-topk] installed: first {dense_steps} calls dense, then online top-{topk:.2f}",
            flush=True)
  else:
    verbose(f"  [sparse] installed: first {dense_steps} calls dense, then window {window}",
            flush=True)
  return reset
