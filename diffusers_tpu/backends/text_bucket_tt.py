"""Text-length buckets for the torch_tpu H3 DiT (`--text-bucket N`, default 256).

A new prompt length changes the packed sequence, so the DiT programs (and, for
lossy runs, the sparse attention program) compile again: step 0 took 27-34 s
for every new length at 768p. Here prompts whose text rows round up to the
same multiple of N share one set of programs:

* Text rows are padded to a multiple of N. Attention masks keys at or past
  the true length at run time (a one-element integer `attention_mask`, see
  `ours_splash_tt`); padded queries/keys/values are zeroed, so the padding's
  content never reaches real rows (randn-filled vs zero-filled padding gave
  bit-identical output, c800/c802).
* The packed sequence is reordered: the target video rows (the last run of
  equal modulation index, ~98% of t2va rows) move to the front, everything
  else (text, conditions, audio) follows, padding last. The video then starts
  at row 0 with a length fixed by the video shape, so
  - each block broadcasts one modulation row over the video and gathers
    per row only over the short tail (what segmod does, without baking
    text-dependent row runs into the program; segmod cannot bucket);
  - the sparse block table (`sparse_attn_tt`, "tail" layout) depends only on
    the video shape and the bucketed length, so lossy runs bucket too.
* The token refiner masks by the true text length as well.

Outputs are not bit-identical to the unbucketed path (shapes and summation
order change; the difference is chaos-level, DINO within or near the
semantics-free 1e-3 perturbation floor, and judged visually equivalent on
11-22). README config (768p, v6e-8), new prompt in the same bucket: t2va
lossless 152.6 -> 128.3 s, lossy 89.4 -> 42.4 s; ref2va lossless 191.3 ->
166.9 s, lossy 103.2 -> 59.1 s; steady state per step +0-2% (c840).
"""
import os

import torch

EAGER_KV: dict = {"n": None}
# Rows of the broadcast video run (0 = per-row gather everywhere) and its
# modulation index; read by the block forward while tracing.
BULK: dict = {"V": 0, "i": None}
# Static contiguous `(start, end, slot)` runs of `adaln_indices` for pure-VPU
# `DT_ADALN_MODE=where_blend` modulation (works for both T2VA and REF2VA).
ALL_RUNS: dict = {"r": (), "seq": 0}
# Per-request cache for static RoPE + token_refiner (`DT_PRECOMPUTE_ROPE_REFINER=1`).
_PRECOMP: dict = {}
# Precomputed per-step AdaLN modulations (`DT_TT_ADALN_PRECOMPUTE=1`),
# populated once per request on `i == 0` in MiniMaxH3LoopDenoiser.__call__.
_ADALN_PLAN_CACHE: dict = {}
_STEP_MODS: dict = {"plan": None, "cur": None, "tr_id": None}
_AOT_GROUP: dict = {"g": 1}
_DENOISER_HOOKED: dict = {"done": False}
# Below this share of rows in the video run (ref2va: text + reference rows +
# audio are 13%), recomputing the tail beside the broadcast was slower than
# the per-row gather (8.91 vs 8.10 s a step, c813); keep the gather then.
_MIN_BULK = 0.95
_orig_block = None
_init_parallel = None
_ost = None
_LAYOUT: dict = {}


def _compute_runs(adaln_indices_cpu) -> tuple[tuple[int, int, int], ...]:
  """Compresses 1-D CPU `adaln_indices` into contiguous `(start, end, slot)` runs."""
  vals = adaln_indices_cpu.tolist()
  if not vals:
    return ()
  runs = []
  start = 0
  for i in range(1, len(vals) + 1):
    if i == len(vals) or vals[i] != vals[start]:
      runs.append((start, i, int(vals[start])))
      start = i
  return tuple(runs)


def _clip_runs(
    runs: tuple[tuple[int, int, int], ...], lo: int, hi: int
) -> tuple[tuple[int, int, int], ...]:
  """Clips contiguous `(start, end, slot)` runs to slab `[lo, hi)` (0-based)."""
  out = []
  for s, e, slot in runs:
    cs = max(s, lo)
    ce = min(e, hi)
    if ce > cs:
      out.append((cs - lo, ce - lo, slot))
  return tuple(out)


def _runs_where_select(param, runs, pos):
  """Selects per-row AdaLN parameter `(1, T, D)` via pure-VPU `torch.where`."""
  if len(runs) == 1:
    return param[runs[0][2]].view(1, 1, -1)
  out = param[runs[-1][2]].view(1, 1, -1)
  for _, end, slot in reversed(runs[:-1]):
    out = torch.where(pos < end, param[slot].view(1, 1, -1), out)
  return out


def _runs_where_mod(x, scale, shift, runs, pos):
  if len(runs) == 1:
    slot = runs[0][2]
    return x * (1.0 + scale[slot]) + shift[slot]
  sc = _runs_where_select(scale, runs, pos)
  sh = _runs_where_select(shift, runs, pos)
  return x * (1.0 + sc) + sh


def _runs_where_res(residual, gate, y, runs, pos):
  if len(runs) == 1:
    slot = runs[0][2]
    return residual + gate[slot] * y
  return residual + _runs_where_select(gate, runs, pos) * y


def _lin_local_mod(mod, x):
  """Applies linear projection without all-reduce (supports standard & TpuFastLinear)."""
  fn = getattr(mod, "forward_local", None)
  if fn is not None:
    return fn(x)
  if getattr(mod, "_dt_pretransposed", False):
    y = torch.matmul(x, mod.weight)
    return y + mod.bias if mod.bias is not None else y
  return torch.nn.functional.linear(x, mod.weight, mod.bias)


def _qkv_proj(attn, nh):
  if getattr(attn, "fused_projections", False):
    return attn.to_qkv(nh).chunk(3, dim=-1)
  return attn.to_q(nh), attn.to_k(nh), attn.to_v(nh)


def _make_slab_helpers(bounds, V, S, adaln_indices, use_where_blend,
                       use_tail_cat, all_runs, pick, tsel):
  """Builds per-slab `(res_fns, mod_fns)` for `where_blend`, `tail_cat`, or default."""
  dev = adaln_indices.device
  res_fns, mod_fns = [], []
  for lo, hi in bounds:
    if use_where_blend:
      s_runs = _clip_runs(all_runs, lo, hi)
      if len(s_runs) == 1:
        slot = s_runs[0][2]
        res_fns.append(lambda r, g, y, _sl=slot: r + g[_sl] * y)
        mod_fns.append(lambda x, sc, sh, _sl=slot: x * (1.0 + sc[_sl]) + sh[_sl])
      else:
        s_pos = torch.arange(hi - lo, dtype=torch.int32, device=dev).view(1, hi - lo, 1)
        res_fns.append(lambda r, g, y, _sr=s_runs, _p=s_pos: _runs_where_res(r, g, y, _sr, _p))
        mod_fns.append(lambda x, sc, sh, _sr=s_runs, _p=s_pos: _runs_where_mod(x, sc, sh, _sr, _p))
    elif V > 0:
      if hi <= V:
        res_fns.append(lambda r, g, y, _p=pick: r + _p(g) * y)
        mod_fns.append(lambda x, sc, sh, _p=pick: x * (1.0 + _p(sc)) + _p(sh))
      else:
        tail_off = V - lo
        tail_len = S - V
        tpos = torch.arange(tail_off, hi - lo, device=dev)

        def _mk_res(off=tail_off, tlen=tail_len, tp=tpos, _p=pick, _t=tsel, _tc=use_tail_cat):
          def _fn(r, g, y):
            if tlen > 0 and _tc:
              return torch.cat([r[:, :off] + _p(g) * y[:, :off],
                                r[:, off:] + _t(g) * y[:, off:]], dim=1)
            out = r + _p(g) * y
            if tlen > 0:
              t = r[:, off:] + _t(g) * y[:, off:]
              return out.index_copy(1, tp, t)
            return out
          return _fn

        def _mk_mod(off=tail_off, tlen=tail_len, tp=tpos, _p=pick, _t=tsel, _tc=use_tail_cat):
          def _fn(x, sc, sh):
            if tlen > 0 and _tc:
              return torch.cat([x[:, :off] * (1.0 + _p(sc)) + _p(sh),
                                x[:, off:] * (1.0 + _t(sc)) + _t(sh)], dim=1)
            out = x * (1.0 + _p(sc)) + _p(sh)
            if tlen > 0:
              t = x[:, off:] * (1.0 + _t(sc)) + _t(sh)
              return out.index_copy(1, tp, t)
            return out
          return _fn

        res_fns.append(_mk_res())
        mod_fns.append(_mk_mod())
    else:
      idx_s = adaln_indices[lo:hi]
      res_fns.append(lambda r, g, y, _ix=idx_s: r + g.index_select(0, _ix) * y)
      mod_fns.append(lambda x, sc, sh, _ix=idx_s:
                     x * (1.0 + sc.index_select(0, _ix)) + sh.index_select(0, _ix))
  return res_fns, mod_fns


def _block_forward_xblk(self, hidden_states, temb, adaln_indices, rotary_emb,
                        attention_mask=None, pending_xblk=None, defer_tail=False):
  """Top-level block forward supporting K-slab Q-attn, `where_blend`, and cross-block overlap."""
  V = BULK["V"]
  S = adaln_indices.shape[0]
  dev = adaln_indices.device
  group_name = getattr(_init_parallel, "group_name", None) if _init_parallel is not None else None
  all_runs = ALL_RUNS["r"]
  use_where_blend = (os.environ.get("DT_ADALN_MODE") == "where_blend"
                     and bool(all_runs) and ALL_RUNS["seq"] == S)
  use_tail_cat = (os.environ.get("DT_TAIL_CAT") == "1"
                  and V > 0 and not use_where_blend)
  use_pipe = (os.environ.get("DT_POST_ATTN_PIPE") == "1"
              and group_name is not None
              and torch.compiler.is_compiling()
              and getattr(self.attn, "_dt_skip_to_out", False)
              and S >= 16384)
  if V <= 0 and not use_pipe and not use_where_blend:
    return _orig_block(self, hidden_states, temb, adaln_indices, rotary_emb,
                       attention_mask)
  if temb.ndim == 3 and temb.shape[0] == 6:
    (shift_msa, scale_msa, gate_msa,
     shift_mlp, scale_mlp, gate_mlp) = temb.unbind(0)
  else:
    (shift_msa, scale_msa, gate_msa,
     shift_mlp, scale_mlp, gate_mlp) = self.adaln_proj(temb)

  pick = None
  tsel = None
  if use_where_blend:
    full_pos = torch.arange(S, dtype=torch.int32, device=dev).view(1, S, 1)
    mod = lambda x, sc, sh: _runs_where_mod(x, sc, sh, all_runs, full_pos)
    res = lambda r, g, y: _runs_where_res(r, g, y, all_runs, full_pos)
  elif V > 0:
    bulk = adaln_indices[:1]
    tail = adaln_indices[V:]
    tail_pos = torch.arange(V, S, device=dev)
    pick = lambda p: p.index_select(0, bulk)
    oh = torch.nn.functional.one_hot(tail, scale_msa.shape[0]).to(scale_msa.dtype)
    tsel = lambda p: oh @ p

    def mod(x, scale, shift):
      if use_tail_cat:
        return torch.cat([x[:, :V] * (1.0 + pick(scale)) + pick(shift),
                          x[:, V:] * (1.0 + tsel(scale)) + tsel(shift)], dim=1)
      out = x * (1.0 + pick(scale)) + pick(shift)
      t = x[:, V:] * (1.0 + tsel(scale)) + tsel(shift)
      return out.index_copy(1, tail_pos, t)

    def res(r, gate, y):
      if use_tail_cat:
        return torch.cat([r[:, :V] + pick(gate) * y[:, :V],
                          r[:, V:] + tsel(gate) * y[:, V:]], dim=1)
      out = r + pick(gate) * y
      t = r[:, V:] + tsel(gate) * y[:, V:]
      return out.index_copy(1, tail_pos, t)
  else:
    mod = lambda x, sc, sh: (x * (1.0 + sc.index_select(0, adaln_indices))
                             + sh.index_select(0, adaln_indices))
    res = lambda r, g, y: r + g.index_select(0, adaln_indices) * y

  if use_pipe:
    cuts = _ost.qslab_cuts(S, require_qslab_env=False) if _ost is not None else None
    is_sparse = (_ost is not None and _ost.SPARSE_OP is not None and S == _ost.SPARSE_SEQ)
    if cuts is not None:
      bounds = tuple((cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1))
      n_slabs = len(bounds)
      slab_res_fns, slab_mod_fns = _make_slab_helpers(
          bounds, V, S, adaln_indices, use_where_blend, use_tail_cat,
          all_runs, pick, tsel)
      to_out_lin = self.attn.to_out[0]
      ff_in_act = self.ff.net[0]
      ff_out_lin = self.ff.net[2]
      sparse_ok = (not is_sparse or (_ost.SPARSE_SLAB_OPS is not None
                                     and len(_ost.SPARSE_SLAB_OPS) == n_slabs))
      can_xblk = (os.environ.get("DT_XBLK_OVERLAP") == "1"
                  and os.environ.get("DT_QSLAB_ATTN") == "1"
                  and _ost._OP is not None
                  and sparse_ok
                  and n_slabs >= 2)
      prefix_mode = os.environ.get("DT_XBLK_PREFIX_MODE", "defer_ar1_slab_qkv").strip().lower()

      if pending_xblk is not None:
        attn = self.attn
        cos_full, sin_full = rotary_emb if rotary_emb is not None else (None, None)
        if pending_xblk[0] == "ar1":
          (_, prev_ready_slabs, prev_bounds, prev_r_last, prev_ar1_last,
           prev_res_last, prev_mod_last, prev_gate_msa, prev_scale_mlp,
           prev_shift_mlp, prev_gate_mlp, prev_norm2, prev_ff_in,
           prev_ff_out) = pending_xblk
          prev_prefix_end = prev_bounds[-1][0]
          q_raw, k_raw, v_raw = [], [], []
          for s_idx in range(n_slabs - 1):
            n_s = slab_mod_fns[s_idx](
                self.norm1(prev_ready_slabs[s_idx]), scale_msa, shift_msa)
            q_s, k_s, v_s = _qkv_proj(attn, n_s)
            q_raw.append(q_s)
            k_raw.append(k_s)
            v_raw.append(v_s)
          u_last_p = torch.ops._c10d_functional.wait_tensor(prev_ar1_last)
          prev_h_last = prev_res_last(prev_r_last, prev_gate_msa, u_last_p)
          n_last_p = prev_mod_last(
              prev_norm2(prev_h_last), prev_scale_mlp, prev_shift_mlp)
          f_last_p = _lin_local_mod(prev_ff_out, prev_ff_in(n_last_p))
          prev_ar2_last = torch.ops._c10d_functional.all_reduce(
              f_last_p, "sum", group_name)
          q_slabs, k_slabs, v_slabs = [], [], []
          for s_idx, (lo_s, hi_s) in enumerate(prev_bounds[:-1]):
            q_sb = attn.norm_q(q_raw[s_idx].unflatten(-1, (attn.heads, -1)).transpose(1, 2))
            k_sb = attn.norm_k(k_raw[s_idx].unflatten(-1, (attn.heads, -1)).transpose(1, 2))
            if cos_full is not None:
              cs_s = cos_full[:, :, lo_s:hi_s, :] if cos_full.ndim == 4 else cos_full[lo_s:hi_s]
              sn_s = sin_full[:, :, lo_s:hi_s, :] if sin_full.ndim == 4 else sin_full[lo_s:hi_s]
              q_sb = _ost.apply_bhsd_rope(q_sb, cs_s, sn_s)
              k_sb = _ost.apply_bhsd_rope(k_sb, cs_s, sn_s)
            q_slabs.append(q_sb)
            k_slabs.append(k_sb)
            v_slabs.append(v_raw[s_idx].unflatten(-1, (attn.heads, -1)).transpose(1, 2))
          f_last_done = torch.ops._c10d_functional.wait_tensor(prev_ar2_last)
          last_h = prev_res_last(prev_h_last, prev_gate_mlp, f_last_done)
          norm_last = slab_mod_fns[-1](self.norm1(last_h), scale_msa, shift_msa)
          q_l, k_l, v_l = _qkv_proj(attn, norm_last)
          q_lb = attn.norm_q(q_l.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
          k_lb = attn.norm_k(k_l.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
          if cos_full is not None:
            cs_l = cos_full[:, :, prev_prefix_end:, :] if cos_full.ndim == 4 else cos_full[prev_prefix_end:]
            sn_l = sin_full[:, :, prev_prefix_end:, :] if sin_full.ndim == 4 else sin_full[prev_prefix_end:]
            q_lb = _ost.apply_bhsd_rope(q_lb, cs_l, sn_l)
            k_lb = _ost.apply_bhsd_rope(k_lb, cs_l, sn_l)
          q_slabs.append(q_lb)
          k_slabs.append(k_lb)
          v_slabs.append(v_l.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
          key = torch.cat(k_slabs, dim=-2)
          value = torch.cat(v_slabs, dim=-2)
          attn_out = _ost.run_q_slabs(
              q_slabs, key, value, attention_mask, bounds,
              static_m=getattr(attn, "_dt_static_m", None),
              pre_scaled=getattr(attn, "_dt_q_prescaled", False))
          rs = list(prev_ready_slabs) + [last_h]
        else:
          (_, prev_ready_slabs, prev_bounds, prev_h_last, prev_ar2_last,
           prev_res_last, prev_gate_mlp) = pending_xblk
          prev_prefix_end = prev_bounds[-1][0]
          q_slabs, k_slabs, v_slabs = [], [], []
          for s_idx, (lo_s, hi_s) in enumerate(prev_bounds[:-1]):
            n_s = slab_mod_fns[s_idx](
                self.norm1(prev_ready_slabs[s_idx]), scale_msa, shift_msa)
            q_s, k_s, v_s = _qkv_proj(attn, n_s)
            q_sb = attn.norm_q(q_s.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
            k_sb = attn.norm_k(k_s.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
            if cos_full is not None:
              cs_s = cos_full[:, :, lo_s:hi_s, :] if cos_full.ndim == 4 else cos_full[lo_s:hi_s]
              sn_s = sin_full[:, :, lo_s:hi_s, :] if sin_full.ndim == 4 else sin_full[lo_s:hi_s]
              q_sb = _ost.apply_bhsd_rope(q_sb, cs_s, sn_s)
              k_sb = _ost.apply_bhsd_rope(k_sb, cs_s, sn_s)
            q_slabs.append(q_sb)
            k_slabs.append(k_sb)
            v_slabs.append(v_s.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
          f_last_done = torch.ops._c10d_functional.wait_tensor(prev_ar2_last)
          last_h = prev_res_last(prev_h_last, prev_gate_mlp, f_last_done)
          norm_last = slab_mod_fns[-1](self.norm1(last_h), scale_msa, shift_msa)
          q_l, k_l, v_l = _qkv_proj(attn, norm_last)
          q_lb = attn.norm_q(q_l.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
          k_lb = attn.norm_k(k_l.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
          if cos_full is not None:
            cs_l = cos_full[:, :, prev_prefix_end:, :] if cos_full.ndim == 4 else cos_full[prev_prefix_end:]
            sn_l = sin_full[:, :, prev_prefix_end:, :] if sin_full.ndim == 4 else sin_full[prev_prefix_end:]
            q_lb = _ost.apply_bhsd_rope(q_lb, cs_l, sn_l)
            k_lb = _ost.apply_bhsd_rope(k_lb, cs_l, sn_l)
          q_slabs.append(q_lb)
          k_slabs.append(k_lb)
          v_slabs.append(v_l.unflatten(-1, (attn.heads, -1)).transpose(1, 2))
          key = torch.cat(k_slabs, dim=-2)
          value = torch.cat(v_slabs, dim=-2)
          attn_out = _ost.run_q_slabs(
              q_slabs, key, value, attention_mask, bounds,
              static_m=getattr(attn, "_dt_static_m", None),
              pre_scaled=getattr(attn, "_dt_q_prescaled", False))
          rs = list(prev_ready_slabs) + [last_h]
      else:
        norm_in = mod(self.norm1(hidden_states), scale_msa, shift_msa)
        attn_out = self.attn(norm_in, rotary_emb, attention_mask)
        rs = [hidden_states[:, s0:s1] for s0, s1 in bounds]

      _is_lazy = (isinstance(attn_out, tuple) and len(attn_out) >= 8
                  and attn_out[0] == "qslab_lazy")
      ar1s = []
      for idx, (s0, s1) in enumerate(bounds):
        _a = (_ost.run_qslab_item(attn_out, idx) if _is_lazy
              else (attn_out[idx] if isinstance(attn_out, list) else attn_out[:, s0:s1]))
        u = _lin_local_mod(to_out_lin, _a)
        ar1s.append(torch.ops._c10d_functional.all_reduce(u, "sum", group_name))

      defer_ar1 = (can_xblk and defer_tail
                   and prefix_mode in ("defer_ar1", "defer_ar1_slab_qkv"))
      defer_ar2 = (can_xblk and defer_tail and not defer_ar1)
      ffn_limit = n_slabs - 1 if defer_ar1 else n_slabs

      hs, ar2s = [], []
      for idx in range(ffn_limit):
        u = torch.ops._c10d_functional.wait_tensor(ar1s[idx])
        h = slab_res_fns[idx](rs[idx], gate_msa, u)
        hs.append(h)
        n = slab_mod_fns[idx](self.norm2(h), scale_mlp, shift_mlp)
        f = _lin_local_mod(ff_out_lin, ff_in_act(n))
        ar2s.append(torch.ops._c10d_functional.all_reduce(f, "sum", group_name))

      outs = [
          slab_res_fns[idx](hs[idx], gate_mlp,
                            torch.ops._c10d_functional.wait_tensor(ar2s[idx]))
          for idx in range(n_slabs - 1)
      ]
      if defer_ar1:
        return (
            "ar1", outs, bounds, rs[-1], ar1s[-1], slab_res_fns[-1],
            slab_mod_fns[-1], gate_msa, scale_mlp, shift_mlp, gate_mlp,
            self.norm2, ff_in_act, ff_out_lin,
        )
      if defer_ar2:
        return ("ar2", outs, bounds, hs[-1], ar2s[-1], slab_res_fns[-1], gate_mlp)
      outs.append(
          slab_res_fns[-1](hs[-1], gate_mlp,
                           torch.ops._c10d_functional.wait_tensor(ar2s[-1]))
      )
      return torch.cat(outs, dim=1)

  norm_in = mod(self.norm1(hidden_states), scale_msa, shift_msa)
  attn_out = self.attn(norm_in, rotary_emb, attention_mask)
  if isinstance(attn_out, list):
    attn_out = torch.cat(attn_out, dim=1)
  if getattr(self.attn, "_dt_skip_to_out", False) and group_name is not None:
    u = _lin_local_mod(self.attn.to_out[0], attn_out)
    u = torch.ops._c10d_functional.wait_tensor(
        torch.ops._c10d_functional.all_reduce(u, "sum", group_name))
    attn_out = self.attn.to_out[1](u)
  hidden_states = res(hidden_states, gate_msa, attn_out)
  norm_ff = mod(self.norm2(hidden_states), scale_mlp, shift_mlp)
  ff_out = self.ff(norm_ff)
  return res(hidden_states, gate_mlp, ff_out)


def _fixed_slots() -> bool:
  # `DT_FIXED_TSLOTS=0`/`pad` give steps different timestep indices.
  return os.environ.get("DT_FIXED_TSLOTS", "1") == "1"


def _pipe_slab_split(seq_len: int, bulk_v: int) -> int:
  """Pick 4096-aligned (256-fallback) Slab 0 length for 2-slab pipeline.

  For `bulk_v > 0` (`text_bucket_tt` moves target video rows to `[0, bulk_v)`
  and everything else to `[bulk_v, seq_len)`), clamping `S0 <= bulk_v` keeps
  Slab 0 100% pure video rows (broadcast modulation only, zero `index_copy`).
  """
  half = seq_len // 2
  hi = bulk_v if bulk_v > 0 else seq_len - 1
  bound = min(half, hi)
  s0 = (bound // 4096) * 4096
  if s0 <= 0 or s0 >= seq_len:
    s0 = (bound // 256) * 256
  if s0 <= 0:
    s0 = max(1, bound)
  return s0


def _install_block(transformer, verbose):
  global _init_parallel, _ost
  import diffusers.models.transformers.transformer_minimax_h3 as h3
  from diffusers_tpu.backends.tp_h3 import init_parallel
  from diffusers_tpu.backends import ours_splash_tt as _ost_mod
  _init_parallel = init_parallel
  _ost = _ost_mod
  bcls = h3.MiniMaxH3TransformerBlock
  F_linear = torch.nn.functional.linear

  from diffusers_tpu.backends.ours_splash_tt import run_qslab_item, run_qslab_item_bhsd
  from diffusers_tpu.backends.tt_common import all_gather_wait as _ag_wait
  _rank_int = int(os.environ.get("RANK", "0"))
  _world_int = int(os.environ.get("WORLD_SIZE", "1"))
  if os.environ.get("DT_TT_FSDP") == "1" and _world_int > 1:
    for _blk in transformer.transformer_blocks:
      if not hasattr(_blk, "_dt_rank_idx"):
        _pdev = next(_blk.parameters()).device
        _blk.register_buffer(
            "_dt_rank_idx",
            torch.tensor([_rank_int], dtype=torch.long, device=_pdev),
            persistent=False,
        )

  def block_forward(self, hidden_states, temb, adaln_indices, rotary_emb,
                    attention_mask=None, *, _prefetched_h1=None,
                    _next_blk=None, _next_temb=None):
    V = BULK["V"]
    _is_fsdp_tuple = (
        isinstance(hidden_states, tuple)
        and len(hidden_states) > 0
        and all(isinstance(t, torch.Tensor) for t in hidden_states)
    )
    _is_fsdp_in = _is_fsdp_tuple or (
        isinstance(hidden_states, tuple) and len(hidden_states) == 2
        and hidden_states[0] == "fsdp_slabs"
    )
    _is_slab_in = isinstance(hidden_states, list)
    if _is_fsdp_tuple:
      _in_slabs = hidden_states
      S = ALL_RUNS["seq"] if ALL_RUNS["seq"] > 0 else sum(t.shape[1] * _world_int for t in _in_slabs)
      _dev = _in_slabs[0].device
    elif _is_fsdp_in:
      _in_slabs = hidden_states[1]
      S = sum(t.shape[1] * _world_int for t in _in_slabs[:-1]) + _in_slabs[-1].shape[1]
      _dev = _in_slabs[0].device
    elif _is_slab_in:
      S = sum(t.shape[1] for t in hidden_states)
      _dev = hidden_states[0].device
    else:
      S = hidden_states.shape[1]
      _dev = hidden_states.device
    group_name = getattr(init_parallel, "group_name", None)
    use_pipe = (os.environ.get("DT_POST_ATTN_PIPE") == "1"
                and group_name is not None
                and torch.compiler.is_compiling()
                and getattr(self.attn, "_dt_skip_to_out", False)
                and S >= 16384)
    if V <= 0 and not use_pipe:
      return _orig_block(self, hidden_states, temb, adaln_indices, rotary_emb,
                         attention_mask)
    if temb.ndim == 3 and temb.shape[0] == 6:
      (shift_msa, scale_msa, gate_msa,
       shift_mlp, scale_mlp, gate_mlp) = temb.unbind(0)
    else:
      (shift_msa, scale_msa, gate_msa,
       shift_mlp, scale_mlp, gate_mlp) = self.adaln_proj(temb)

    if V > 0:
      bulk = adaln_indices[:1]
      tail = adaln_indices[V:]
      tail_pos = torch.arange(V, S, device=_dev)
      pick = lambda p: p.index_select(0, bulk)
      # The tail's parameter rows as a one-hot matmul: exact (one nonzero term)
      # and on the MXU, unlike a per-row gather with runtime indices.
      oh = torch.nn.functional.one_hot(tail, scale_msa.shape[0]).to(scale_msa.dtype)
      tsel = lambda p: oh @ p

      def mod(x, scale, shift):
        if os.environ.get("DT_TAIL_CAT") == "1":
          return torch.cat([x[:, :V] * (1.0 + pick(scale)) + pick(shift),
                            x[:, V:] * (1.0 + tsel(scale)) + tsel(shift)], dim=1)
        out = x * (1.0 + pick(scale)) + pick(shift)
        t = x[:, V:] * (1.0 + tsel(scale)) + tsel(shift)
        return out.index_copy(1, tail_pos, t)

      def res(r, gate, y):
        if os.environ.get("DT_TAIL_CAT") == "1":
          return torch.cat([r[:, :V] + pick(gate) * y[:, :V],
                            r[:, V:] + tsel(gate) * y[:, V:]], dim=1)
        out = r + pick(gate) * y
        t = r[:, V:] + tsel(gate) * y[:, V:]
        return out.index_copy(1, tail_pos, t)

    if use_pipe:
      _k_slabs = int(os.environ.get("DT_POST_ATTN_SLABS", "2"))
      cuts = _ost.qslab_cuts(S, require_qslab_env=False) if _k_slabs > 2 else None
      if cuts is not None:
        _k_slabs = len(cuts) - 1
        bounds = tuple((cuts[i], cuts[i + 1]) for i in range(_k_slabs))
        all_runs = ALL_RUNS["r"]
        use_where_blend = (os.environ.get("DT_ADALN_MODE") == "where_blend"
                           and bool(all_runs) and ALL_RUNS["seq"] == S)
        use_tail_cat = (os.environ.get("DT_TAIL_CAT") == "1"
                        and V > 0 and not use_where_blend)
        _pick = pick if V > 0 else None
        _tsel = tsel if V > 0 else None
        slab_res_fns, slab_mod_fns = _make_slab_helpers(
            bounds, V, S, adaln_indices, use_where_blend, use_tail_cat,
            all_runs, _pick, _tsel)
        res_v = slab_res_fns[0]
        mod_v = slab_mod_fns[0]
        res_last = slab_res_fns[-1]
        mod_last = slab_mod_fns[-1]
        def _lin_local(mod_l, x):
          return _lin_local_mod(mod_l, x)
        to_out_lin = self.attn.to_out[0]
        ff_in_act = self.ff.net[0]
        ff_proj_lin = getattr(ff_in_act, "proj", None)
        ff_out_lin = self.ff.net[2]
        _plain_bf16 = (
            ff_proj_lin is not None
            and getattr(to_out_lin, "weight_q_t", None) is None
            and getattr(ff_proj_lin, "weight_q_t", None) is None
            and getattr(ff_proj_lin, "weight_q_oi", None) is None
            and getattr(ff_out_lin, "weight_q_t", None) is None
        )
        _q_out_t = getattr(to_out_lin, "weight_q_t", None)
        _q_ffo_t = getattr(ff_out_lin, "weight_q_t", None)
        _q_ffp_oi = getattr(ff_proj_lin, "weight_q_oi", None) if ff_proj_lin is not None else None
        _quant_w8a8 = (
            ff_proj_lin is not None
            and _q_out_t is not None and _q_ffo_t is not None and _q_ffp_oi is not None
            and _q_out_t.dtype in (torch.int8, torch.float8_e4m3fn)
            and _q_out_t.dtype == _q_ffo_t.dtype == _q_ffp_oi.dtype
            and getattr(to_out_lin, "bias", None) is None
            and getattr(ff_proj_lin, "bias", None) is None
            and getattr(ff_out_lin, "bias", None) is None
            and (_q_out_t.dtype == torch.int8
                 or getattr(to_out_lin, "_fp8_mode", "w8a8") == "w8a8")
        )
        if (os.environ.get("DT_TT_FSDP") == "1" and _world_int > 1
            and (_plain_bf16 or _quant_w8a8)
            and bool(all_runs) and ALL_RUNS["seq"] == S
            and all((cuts[i + 1] - cuts[i]) % _world_int == 0 for i in range(_k_slabs - 1))):
          # TP-QKV + block-level FSDP to_out/FFN + interleaved Q-slab all-to-all
          # across ALL k slabs (including multi-run slabs such as ref2va and
          # Slab k-1) with deferred weight AGs (BF16, W8A8 FP8, or W8A8 INT8).
          _rank_buf = self._dt_rank_idx
          _ag_fn = torch.ops._c10d_functional.all_gather_into_tensor
          _a2a_fn = torch.ops._c10d_functional.all_to_all_single
          _wait = torch.ops._c10d_functional.wait_tensor
          _q_dt = _q_out_t.dtype if _quant_w8a8 else None
          _is_i8 = (_q_dt == torch.int8)
          _q_dyn_op = _q_nt_preq_op = None
          if _is_i8:
            from diffusers_tpu.backends.tp_h3 import get_h3_int8_linear_ops
            _i8_ops = get_h3_int8_linear_ops()
            _q_dyn_op, _q_nt_preq_op = _i8_ops[0], _i8_ops[2]
          elif _q_dt == torch.float8_e4m3fn and os.environ.get("DT_TT_FP8_JAX_OP", "0") == "1":
            from diffusers_tpu.backends.tt_common import get_fp8_linear_ops
            _f8_ops = get_fp8_linear_ops()
            assert _f8_ops is not None, "W8A8 FP8 ops not registered; call get_h3_fp8_linear_ops() first"
            _q_dyn_op, _q_nt_preq_op = _f8_ops[0], _f8_ops[2]

          def _ag_1d_pad(s1d):
            # Pad 1D f32 scale vectors to a multiple of 256 elements (1024 B)
            # so SparseCore AG offload handles them asynchronously instead of
            # falling back to synchronous TensorCore all-reduce (~22 ms/step!).
            n_l = s1d.shape[0]
            rem = n_l & 255
            if rem:
              s1d = torch.nn.functional.pad(s1d, (0, 256 - rem))
            return _ag_fn(s1d.contiguous(), _world_int, group_name), n_l

          def _quant_act(x_in):
            x32 = x_in.float()
            rmax = x32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            if _is_i8:
              sc = rmax / 127.0
              qx = (x32 * (127.0 / rmax)).round().clamp(-127.0, 127.0).to(torch.int8)
            else:
              sc = rmax / 448.0
              qx = (x32 * (448.0 / rmax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return qx, sc

          def _qkv_supports_preq(blk_obj):
            a_m = blk_obj.attn
            if getattr(a_m, "fused_projections", False):
              return False
            return all(
                getattr(getattr(a_m, nm, None), "weight_q_t", None) is not None
                and getattr(a_m, nm).weight_q_t.dtype == _q_dt
                and (_q_dt == torch.int8
                     or getattr(getattr(a_m, nm), "_fp8_mode", "w8a8") == "w8a8")
                for nm in ("to_q", "to_k", "to_v")
            )

          _use_preq_h1 = _quant_w8a8 and _qkv_supports_preq(self)

          def _w_t(mod_l):
            wt = getattr(mod_l, "weight_t", None)
            return wt if wt is not None else mod_l.weight.transpose(0, 1).contiguous()

          _wp_wt = None if _quant_w8a8 else getattr(ff_proj_lin, "weight_t", None)
          ffn_loc = ff_out_lin.in_features
          ffn_tot = ffn_loc * _world_int
          h_loc = self.attn.heads
          h_tot = h_loc * _world_int

          def _ff_proj_mul(n_in, wp_f, l_loc):
            if _wp_wt is not None:
              return torch.einsum(
                  "blc,wcd->blwd", n_in,
                  wp_f.view(_world_int, _wp_wt.shape[0], 2 * ffn_loc)
              ).reshape(1, l_loc, _world_int, 2, ffn_loc)
            return F_linear(n_in, wp_f).view(1, l_loc, _world_int, 2, ffn_loc)

          L_last = cuts[-1] - cuts[-2]
          pad_r = (-L_last) % _world_int
          L_p_last = L_last + pad_r
          L_loc_last = L_p_last // _world_int
          fsdp_mod_fns, fsdp_res_fns = [], []
          for i in range(_k_slabs):
            s_runs = _clip_runs(all_runs, cuts[i], cuts[i + 1])
            if len(s_runs) == 1:
              fsdp_mod_fns.append(slab_mod_fns[i])
              fsdp_res_fns.append(slab_res_fns[i])
            else:
              L_loc_i = L_loc_last if i == _k_slabs - 1 else ((cuts[i + 1] - cuts[i]) // _world_int)
              loc_pos_i = (
                  _rank_buf.to(torch.int32) * L_loc_i
                  + torch.arange(L_loc_i, dtype=torch.int32, device=_dev)
              ).view(1, L_loc_i, 1)
              fsdp_mod_fns.append(
                  lambda x, sc, sh, _sr=s_runs, _p=loc_pos_i: _runs_where_mod(x, sc, sh, _sr, _p)
              )
              fsdp_res_fns.append(
                  lambda r, g, y, _sr=s_runs, _p=loc_pos_i: _runs_where_res(r, g, y, _sr, _p)
              )

          # Phase A: sequence-sharded norm1 + mod + async h1 all-gather across ALL k slabs.
          # Passing ("ag_req", req, L_i) into attn.processor pipelines slab i's QKV
          # matmuls underneath slab i+1..k-1's h1 all-gathers. When cross-block
          # prefetch (`_prefetched_h1`) already launched those all-gathers during
          # the previous block's SplashAttention windows, consume them directly.
          rs_loc, norm_in = [], []
          if _is_fsdp_tuple:
            if _prefetched_h1 is not None:
              rs_loc = list(_in_slabs)
              for item in _prefetched_h1:
                if len(item) >= 5:
                  norm_in.append(("ag_req_q", *item))
                else:
                  norm_in.append(("ag_req", item[0], item[1]))
            else:
              _ag_reqs = []
              for i in range(_k_slabs):
                xi_loc = _in_slabs[i]
                rs_loc.append(xi_loc)
                h1_loc = fsdp_mod_fns[i](self.norm1(xi_loc), scale_msa, shift_msa)
                if _use_preq_h1:
                  qh1_l, sh1_l = _quant_act(h1_loc)
                  # Bitcast 1-byte tensor to int8 for c10d all-gather (safe for both int8 & fp8).
                  # Squeeze trailing dim=1 on sh1_l -> 1D (L_loc,) & pad to 256 for async SC AG.
                  _s_req, _s_nloc = _ag_1d_pad(sh1_l.reshape(-1))
                  _ag_reqs.append((
                      "ag_req_q",
                      _ag_fn(qh1_l.view(torch.int8).squeeze(0).contiguous(), _world_int, group_name),
                      _s_req,
                      cuts[i + 1] - cuts[i],
                      h1_loc.dtype,
                      _q_dt,
                      _s_nloc,
                      _world_int,
                  ))
                else:
                  _ag_reqs.append((
                      "ag_req",
                      _ag_fn(h1_loc.squeeze(0).contiguous(), _world_int, group_name),
                      cuts[i + 1] - cuts[i],
                  ))
              norm_in.extend(_ag_reqs)
          else:
            for i in range(_k_slabs - 1):
              ri = hidden_states[:, cuts[i]:cuts[i + 1]]
              L_loc = (cuts[i + 1] - cuts[i]) // _world_int
              rs_loc.append(ri.view(1, _world_int, L_loc, -1).index_select(1, _rank_buf).squeeze(1))
              norm_in.append(slab_mod_fns[i](self.norm1(ri), scale_msa, shift_msa))
            r_last_full = hidden_states[:, cuts[-2]:cuts[-1]]
            r_last_p = torch.nn.functional.pad(r_last_full, (0, 0, 0, pad_r)) if pad_r else r_last_full
            rs_loc.append(r_last_p.view(1, _world_int, L_loc_last, -1).index_select(1, _rank_buf).squeeze(1))
            norm_in.append(mod_last(self.norm1(r_last_full), scale_msa, shift_msa))

          attn_pkg = self.attn.processor(
              self.attn, norm_in, rotary_emb=rotary_emb, attention_mask=attention_mask)
          _is_lazy = isinstance(attn_pkg, tuple) and len(attn_pkg) >= 8 and attn_pkg[0] == "qslab_lazy"
          assert _is_lazy, "DT_TT_FSDP=1 requires DT_QSLAB_INTERLEAVE=1"

          # Launch FSDP weight all-gathers AFTER Phase-A h1 all-gathers so they
          # overlap cleanly with SplashAttention (no ICI collision with Phase-A).
          # Under W8A8 (INT8/FP8), all-gather 1-byte weights (50% less ICI traffic!)
          # plus tiny 1D scales for ff_proj (to_out & ff_out scales are already replicated).
          Sp_v_req = Sp_g_req = None
          if _quant_w8a8:
            Wo_req = _ag_fn(_q_out_t.view(torch.int8).contiguous(), _world_int, group_name)
            _split_wp = True
            Wp_v_req = _ag_fn(_q_ffp_oi[:ffn_loc].view(torch.int8).contiguous(), _world_int, group_name)
            Wp_g_req = _ag_fn(_q_ffp_oi[ffn_loc:].view(torch.int8).contiguous(), _world_int, group_name)
            Sp_v_req = _ag_fn(ff_proj_lin.weight_scale[:ffn_loc].contiguous(), _world_int, group_name)
            Sp_g_req = _ag_fn(ff_proj_lin.weight_scale[ffn_loc:].contiguous(), _world_int, group_name)
            Wp_req = None
            Wfo_req = _ag_fn(_q_ffo_t.view(torch.int8).contiguous(), _world_int, group_name)
          else:
            Wo_req = _ag_fn(_w_t(to_out_lin).contiguous(), _world_int, group_name)
            _split_wp = (
                _wp_wt is None
                and ff_proj_lin.bias is None
                and os.environ.get("DT_TT_SPLIT_FF_PROJ", "1") == "1"
            )
            if _split_wp:
              Wp_v_req = _ag_fn(ff_proj_lin.weight[:ffn_loc].contiguous(), _world_int, group_name)
              Wp_g_req = _ag_fn(ff_proj_lin.weight[ffn_loc:].contiguous(), _world_int, group_name)
              Wp_req = None
            else:
              Wp_req = _ag_fn((_wp_wt if _wp_wt is not None else ff_proj_lin.weight).contiguous(),
                              _world_int, group_name)
              Wp_v_req = Wp_g_req = None
            Wfo_req = _ag_fn(_w_t(ff_out_lin).contiguous(), _world_int, group_name)

          _sp = [1] * _world_int
          Wo_full = Wp_full = Wp_v_full = Wp_g_full = Wfo_full = None
          Sp_v_full = Sp_g_full = None
          a2a_reqs = [None] * _k_slabs
          out_slabs = [None] * _k_slabs
          _do_next_h1 = (_next_blk is not None and _next_temb is not None)
          _next_preq_h1 = _do_next_h1 and _quant_w8a8 and _qkv_supports_preq(_next_blk)
          if _do_next_h1:
            if _next_temb.ndim == 3 and _next_temb.shape[0] == 6:
              _n_shift_msa, _n_scale_msa = _next_temb[0], _next_temb[1]
            else:
              _n_shift_msa, _n_scale_msa = _next_blk.adaln_proj(_next_temb)[:2]
            _next_h1_reqs = [None] * _k_slabs
          else:
            _next_h1_reqs = None

          def _finish_slab(p):
            nonlocal Wo_full, Wp_full, Wp_v_full, Wp_g_full, Wfo_full, Sp_v_full, Sp_g_full
            if Wo_full is None:
              if _quant_w8a8:
                Wo_full = _wait(Wo_req).view(_q_dt)
                Wp_v_full = _wait(Wp_v_req).view(_q_dt)
                Wp_g_full = _wait(Wp_g_req).view(_q_dt)
                Sp_v_full = _wait(Sp_v_req)
                Sp_g_full = _wait(Sp_g_req)
                Wfo_full = _wait(Wfo_req).view(_q_dt)
              else:
                Wo_full = _wait(Wo_req)
                if _split_wp:
                  Wp_v_full = _wait(Wp_v_req)
                  Wp_g_full = _wait(Wp_g_req)
                else:
                  Wp_full = _wait(Wp_req)
                Wfo_full = _wait(Wfo_req)
            is_last = (p == _k_slabs - 1)
            L_loc = L_loc_last if is_last else ((cuts[p + 1] - cuts[p]) // _world_int)
            oi_recv = _wait(a2a_reqs[p])
            oi_flat = oi_recv.permute(2, 0, 1, 3).reshape(1, L_loc, h_tot * 128)
            if _quant_w8a8:
              if _q_dyn_op is not None:
                att_loc = _q_dyn_op(oi_flat, Wo_full, to_out_lin.weight_scale)
              else:
                q_oi, s_oi = _quant_act(oi_flat)
                att_loc = torch._scaled_mm(
                    q_oi.reshape(-1, h_tot * 128), Wo_full,
                    scale_a=s_oi.reshape(-1, 1), scale_b=to_out_lin.weight_scale,
                    out_dtype=oi_flat.dtype,
                ).reshape(1, L_loc, to_out_lin.out_features)
              h_loc_x = fsdp_res_fns[p](rs_loc[p], gate_msa, att_loc)
              n_loc = fsdp_mod_fns[p](self.norm2(h_loc_x), scale_mlp, shift_mlp)
              qn_loc, sn_loc = _quant_act(n_loc)
              if _q_nt_preq_op is not None:
                val_ff = _q_nt_preq_op(qn_loc, sn_loc, Wp_v_full, Sp_v_full)
                gate_ff = _q_nt_preq_op(qn_loc, sn_loc, Wp_g_full, Sp_g_full)
                if n_loc.dtype != torch.bfloat16:
                  val_ff = val_ff.to(n_loc.dtype)
                  gate_ff = gate_ff.to(n_loc.dtype)
                mid = val_ff * torch.nn.functional.silu(gate_ff)
                ff_loc = _q_dyn_op(mid, Wfo_full, ff_out_lin.weight_scale)
              else:
                qn_2d = qn_loc.reshape(-1, n_loc.shape[-1])
                sn_2d = sn_loc.reshape(-1, 1)
                val_ff = torch._scaled_mm(
                    qn_2d, Wp_v_full.t(), scale_a=sn_2d,
                    scale_b=Sp_v_full.unsqueeze(0), out_dtype=n_loc.dtype,
                ).reshape(1, L_loc, ffn_tot)
                gate_ff = torch._scaled_mm(
                    qn_2d, Wp_g_full.t(), scale_a=sn_2d,
                    scale_b=Sp_g_full.unsqueeze(0), out_dtype=n_loc.dtype,
                ).reshape(1, L_loc, ffn_tot)
                mid = val_ff * torch.nn.functional.silu(gate_ff)
                qm_loc, sm_loc = _quant_act(mid)
                ff_loc = torch._scaled_mm(
                    qm_loc.reshape(-1, ffn_tot), Wfo_full,
                    scale_a=sm_loc.reshape(-1, 1), scale_b=ff_out_lin.weight_scale,
                    out_dtype=mid.dtype,
                ).reshape(1, L_loc, ff_out_lin.out_features)
            else:
              att_loc = oi_flat @ Wo_full
              h_loc_x = fsdp_res_fns[p](rs_loc[p], gate_msa, att_loc)
              n_loc = fsdp_mod_fns[p](self.norm2(h_loc_x), scale_mlp, shift_mlp)
              if _split_wp:
                mid = F_linear(n_loc, Wp_v_full) * torch.nn.functional.silu(F_linear(n_loc, Wp_g_full))
              else:
                yr = _ff_proj_mul(n_loc, Wp_full, L_loc)
                mid = (yr[..., 0, :] * torch.nn.functional.silu(yr[..., 1, :])).reshape(1, L_loc, ffn_tot)
              ff_loc = mid @ Wfo_full
            out_p = fsdp_res_fns[p](h_loc_x, gate_mlp, ff_loc)
            out_slabs[p] = out_p
            if _do_next_h1:
              # Launch the next block's slab-p h1 all-gather immediately so it
              # hides under this block's remaining SplashAttention slabs.
              nh1_loc = fsdp_mod_fns[p](_next_blk.norm1(out_p), _n_scale_msa, _n_shift_msa)
              if _next_preq_h1:
                nqh1, nsh1 = _quant_act(nh1_loc)
                _ns_req, _ns_nloc = _ag_1d_pad(nsh1.reshape(-1))
                _next_h1_reqs[p] = (
                    _ag_fn(nqh1.view(torch.int8).squeeze(0).contiguous(), _world_int, group_name),
                    _ns_req,
                    cuts[p + 1] - cuts[p],
                    nh1_loc.dtype,
                    _q_dt,
                    _ns_nloc,
                    _world_int,
                )
              else:
                _next_h1_reqs[p] = (
                    _ag_fn(nh1_loc.squeeze(0).contiguous(), _world_int, group_name),
                    cuts[p + 1] - cuts[p],
                )

          _pipe_lag = int(os.environ.get("DT_TT_QSLAB_PIPE_BARRIER", "0"))
          _opt_bar = getattr(getattr(torch.ops, "tpu", None), "_optimization_barrier", None)
          for idx in range(_k_slabs):
            if (_pipe_lag > 0 and _opt_bar is not None and idx >= _pipe_lag
                and out_slabs[idx - _pipe_lag] is not None):
              _q_src = attn_pkg[1]
              if isinstance(_q_src, list):
                _qb, _pb = _opt_bar([_q_src[idx], out_slabs[idx - _pipe_lag]])
                _q_src[idx] = _qb
                out_slabs[idx - _pipe_lag] = _pb
            oi = run_qslab_item_bhsd(attn_pkg, idx)
            L_i = cuts[idx + 1] - cuts[idx]
            if idx < _k_slabs - 1:
              L_loc = L_i // _world_int
              oi_send = oi.view(h_loc, _world_int, L_loc, 128).permute(1, 0, 2, 3).contiguous()
            else:
              oi_p = torch.nn.functional.pad(oi, (0, 0, 0, pad_r)) if pad_r else oi
              oi_send = oi_p.view(h_loc, _world_int, L_loc_last, 128).permute(1, 0, 2, 3).contiguous()
            a2a_reqs[idx] = _a2a_fn(oi_send, _sp, _sp, group_name)
            if idx >= 1:
              _finish_slab(idx - 1)
          _finish_slab(_k_slabs - 1)
          if _do_next_h1:
            return ("fsdp_prefetch", (tuple(out_slabs), tuple(_next_h1_reqs)))
          return tuple(out_slabs)

        _carry = os.environ.get("DT_SLAB_CARRY") == "1"
        if _carry:
          rs = hidden_states if _is_slab_in else [hidden_states[:, cuts[i]:cuts[i + 1]] for i in range(_k_slabs)]
          norm_in = [
              slab_mod_fns[i](self.norm1(rs[i]), scale_msa, shift_msa)
              for i in range(_k_slabs)
          ]
          attn_out = self.attn.processor(self.attn, norm_in, rotary_emb=rotary_emb, attention_mask=attention_mask)
        else:
          h_full = torch.cat(hidden_states, dim=1) if _is_slab_in else hidden_states
          if V > 0:
            norm_in = mod(self.norm1(h_full), scale_msa, shift_msa)
          elif use_where_blend:
            _fpos = torch.arange(S, dtype=torch.int32, device=_dev).view(1, S, 1)
            norm_in = _runs_where_mod(self.norm1(h_full), scale_msa, shift_msa, all_runs, _fpos)
          else:
            norm_in = (self.norm1(h_full) * (1.0 + scale_msa.index_select(0, adaln_indices))
                       + shift_msa.index_select(0, adaln_indices))
          attn_out = self.attn(norm_in, rotary_emb, attention_mask)
          rs = [h_full[:, cuts[i]:cuts[i + 1]] for i in range(_k_slabs)]
        _is_lazy = isinstance(attn_out, tuple) and len(attn_out) >= 8 and attn_out[0] == "qslab_lazy"
        if _is_lazy or os.environ.get("DT_QSLAB_INTERLEAVE") == "1":
          ar1s, hs, ar2s = [None] * _k_slabs, [None] * _k_slabs, [None] * _k_slabs
          def _run_ffn(p):
            up = torch.ops._c10d_functional.wait_tensor(ar1s[p])
            hp = slab_res_fns[p](rs[p], gate_msa, up)
            hs[p] = hp
            np_ = slab_mod_fns[p](self.norm2(hp), scale_mlp, shift_mlp)
            fp = _lin_local(ff_out_lin, ff_in_act(np_))
            ar2s[p] = torch.ops._c10d_functional.all_reduce(fp, "sum", group_name)
          for idx in range(_k_slabs):
            _a = run_qslab_item(attn_out, idx) if _is_lazy else (
                attn_out[idx] if isinstance(attn_out, list) else attn_out[:, cuts[idx]:cuts[idx + 1]])
            u = _lin_local(to_out_lin, _a)
            ar1s[idx] = torch.ops._c10d_functional.all_reduce(u, "sum", group_name)
            if idx >= 1:
              _run_ffn(idx - 1)
          _run_ffn(_k_slabs - 1)
          outs = []
          for idx in range(_k_slabs):
            f = torch.ops._c10d_functional.wait_tensor(ar2s[idx])
            outs.append(slab_res_fns[idx](hs[idx], gate_mlp, f))
          return outs if _carry else torch.cat(outs, dim=1)
        ar1s = []
        for idx in range(_k_slabs):
          _a = attn_out[idx] if isinstance(attn_out, list) else attn_out[:, cuts[idx]:cuts[idx + 1]]
          u = _lin_local(to_out_lin, _a)
          ar1s.append(torch.ops._c10d_functional.all_reduce(u, "sum", group_name))
        hs, ar2s = [], []
        for idx in range(_k_slabs):
          u = torch.ops._c10d_functional.wait_tensor(ar1s[idx])
          h = slab_res_fns[idx](rs[idx], gate_msa, u)
          hs.append(h)
          n = slab_mod_fns[idx](self.norm2(h), scale_mlp, shift_mlp)
          f = _lin_local(ff_out_lin, ff_in_act(n))
          ar2s.append(torch.ops._c10d_functional.all_reduce(f, "sum", group_name))
        outs = []
        for idx in range(_k_slabs):
          f = torch.ops._c10d_functional.wait_tensor(ar2s[idx])
          outs.append(slab_res_fns[idx](hs[idx], gate_mlp, f))
        return outs if _carry else torch.cat(outs, dim=1)
      S0 = _pipe_slab_split(S, V)
      if V > 0:
        norm_in = mod(self.norm1(hidden_states), scale_msa, shift_msa)
        tail_off = V - S0
        tail_len = S - V
        tail_pos1 = torch.arange(tail_off, S - S0, device=hidden_states.device)
        res0 = lambda r, g, y: r + pick(g) * y
        mod0 = lambda x, sc, sh: x * (1.0 + pick(sc)) + pick(sh)

        def res1(r, g, y):
          out = r + pick(g) * y
          if tail_len > 0:
            t = r[:, tail_off:] + tsel(g) * y[:, tail_off:]
            return out.index_copy(1, tail_pos1, t)
          return out

        def mod1(x, sc, sh):
          out = x * (1.0 + pick(sc)) + pick(sh)
          if tail_len > 0:
            t = x[:, tail_off:] * (1.0 + tsel(sc)) + tsel(sh)
            return out.index_copy(1, tail_pos1, t)
          return out
      else:
        norm_in = (self.norm1(hidden_states)
                   * (1.0 + scale_msa.index_select(0, adaln_indices))
                   + shift_msa.index_select(0, adaln_indices))
        i0, i1 = adaln_indices[:S0], adaln_indices[S0:]
        res0 = lambda r, g, y: r + g.index_select(0, i0) * y
        mod0 = lambda x, sc, sh: x * (1.0 + sc.index_select(0, i0)) + sh.index_select(0, i0)
        res1 = lambda r, g, y: r + g.index_select(0, i1) * y
        mod1 = lambda x, sc, sh: x * (1.0 + sc.index_select(0, i1)) + sh.index_select(0, i1)

      attn_out = self.attn(norm_in, rotary_emb, attention_mask)
      to_out_lin = self.attn.to_out[0]
      ff_in_act = self.ff.net[0]
      ff_out_lin = self.ff.net[2]

      def _lin_local(mod, x):
        fn = getattr(mod, "forward_local", None)
        if fn is not None:
          return fn(x)
        return F_linear(x, mod.weight, mod.bias)

      a0, a1 = attn_out[:, :S0], attn_out[:, S0:]
      r0, r1 = hidden_states[:, :S0], hidden_states[:, S0:]

      u0 = _lin_local(to_out_lin, a0)
      ar1_0 = torch.ops._c10d_functional.all_reduce(u0, "sum", group_name)

      u1 = _lin_local(to_out_lin, a1)
      ar1_1 = torch.ops._c10d_functional.all_reduce(u1, "sum", group_name)

      u0 = torch.ops._c10d_functional.wait_tensor(ar1_0)
      h0 = res0(r0, gate_msa, u0)
      n0 = mod0(self.norm2(h0), scale_mlp, shift_mlp)
      f0 = _lin_local(ff_out_lin, ff_in_act(n0))
      ar2_0 = torch.ops._c10d_functional.all_reduce(f0, "sum", group_name)

      u1 = torch.ops._c10d_functional.wait_tensor(ar1_1)
      h1 = res1(r1, gate_msa, u1)
      n1 = mod1(self.norm2(h1), scale_mlp, shift_mlp)
      f1 = _lin_local(ff_out_lin, ff_in_act(n1))
      ar2_1 = torch.ops._c10d_functional.all_reduce(f1, "sum", group_name)

      f0 = torch.ops._c10d_functional.wait_tensor(ar2_0)
      out0 = res0(h0, gate_mlp, f0)
      f1 = torch.ops._c10d_functional.wait_tensor(ar2_1)
      out1 = res1(h1, gate_mlp, f1)
      return torch.cat([out0, out1], dim=1)

    h = res(hidden_states, gate_msa,
            self.attn(mod(self.norm1(hidden_states), scale_msa, shift_msa),
                      rotary_emb, attention_mask))
    return res(h, gate_mlp, self.ff(mod(self.norm2(h), scale_mlp, shift_mlp)))

  block_forward._supports_xblk_h1 = True
  global _orig_block
  _orig_block = bcls.forward
  bcls.forward = block_forward
  # AotBlocks captured each block's forward at install time (`_aot_fwd`);
  # patching the class alone does not reach the compiled programs (c819).
  n_fix = 0
  for b in transformer.transformer_blocks:
    if getattr(b, "attn", None) is not None:
      b.attn._dt_skip_to_out = True
    if "_aot_fwd" in b.__dict__:
      b.__dict__["_aot_fwd"] = block_forward
      b.__dict__["_aot_fwd_xblk"] = _block_forward_xblk
      n_fix += 1
  from diffusers_tpu.backends.aot_dit import AotBlocks
  AotBlocks.KEY_EXTRA.append(lambda: ("bulkV", BULK["V"]))
  AotBlocks.KEY_EXTRA.append(
      lambda: ("runs", ALL_RUNS["r"])
      if (os.environ.get("DT_ADALN_MODE") == "where_blend"
          or os.environ.get("DT_TT_FSDP") == "1") else ()
  )
  _slabs = int(os.environ.get("DT_POST_ATTN_SLABS", "2"))
  _sched = os.environ.get("DT_QSLAB_SCHEDULE", "flat")
  _xblk = " + xblk" if os.environ.get("DT_XBLK_OVERLAP") == "1" else ""
  pipe_msg = (f" (+ {_slabs}-slab {_sched}{_xblk} post-attn pipe)"
              if os.environ.get("DT_POST_ATTN_PIPE") == "1" else "")
  verbose(f"  [text-bucket] video run broadcast in {n_fix} blocks{pipe_msg}", flush=True)


def _install_adaln_denoiser_hook(verbose=print):
  """Hooks `MiniMaxH3LoopDenoiser.__call__` to precompute/cache all steps' AdaLN once."""
  if _DENOISER_HOOKED["done"]:
    return
  try:
    import time as _time
    import diffusers.modular_pipelines.minimax_h3.denoise as _h3_den
    from diffusers.models.modeling_utils import get_parameter_dtype
  except Exception:  # noqa: BLE001
    return
  dcls = getattr(_h3_den, "MiniMaxH3LoopDenoiser", None)
  if dcls is None:
    return
  orig_call = dcls.__call__

  @torch.no_grad()
  def wrapped_call(self, components, block_state, i, t):
    plan = getattr(block_state, "row_timestep_plan", None)
    if (os.environ.get("DT_TT_ADALN_PRECOMPUTE", "1") == "1"
        and plan is not None and len(plan) > 0):
      tr = getattr(components, self.transformer_name, None)
      blks = getattr(tr, "transformer_blocks", None)
      p0 = (next(blks[0].adaln_proj.parameters(), None)
            if (blks and hasattr(blks[0], "adaln_proj")) else None)
      _all_adaln_on_tpu = (
          p0 is not None and p0.device.type == "tpu" and p0.numel() > 0
          and all(
              (_bp := next(b.adaln_proj.parameters(), None)) is not None
              and _bp.device.type == "tpu" and _bp.numel() > 0
              for b in blks if hasattr(b, "adaln_proj")
          )
      )
      if _all_adaln_on_tpu:
        grp_sz = _AOT_GROUP["g"]
        if i == 0 or _STEP_MODS.get("tr_id") != id(tr):
          ts_plan_cpu = tuple(
              tuple(round(float(v), 6) for v in ut.detach().float().cpu().reshape(-1).tolist())
              for ut, _ in plan
          )
          ck = (id(tr), ts_plan_cpu, grp_sz)
          plan_mods = _ADALN_PLAN_CACHE.get(ck)
          if plan_mods is None:
            t0 = _time.perf_counter()
            if len(_ADALN_PLAN_CACHE) >= 8:
              _ADALN_PLAN_CACHE.clear()
            dev = p0.device
            counts = [int(ut.numel()) for ut, _ in plan]
            all_ts = torch.cat([ut.reshape(-1).to(dev) for ut, _ in plan], dim=0)
            te = tr.time_proj(all_ts)
            all_temb = tr.time_embedder(te.to(get_parameter_dtype(tr.time_embedder)))
            per_blk = [torch.stack(b.adaln_proj(all_temb), dim=0) for b in blks]
            plan_mods = []
            off = 0
            for n_s in counts:
              r0, r1 = off * 3, (off + n_s) * 3
              off += n_s
              if grp_sz > 1:
                step_g = [
                    torch.stack([per_blk[k][:, r0:r1, :] for k in range(s, min(s + grp_sz, len(blks)))], dim=0)
                    .clone(memory_format=torch.contiguous_format)
                    for s in range(0, len(blks), grp_sz)
                ]
              else:
                step_g = [
                    per_blk[k][:, r0:r1, :].clone(memory_format=torch.contiguous_format)
                    for k in range(len(blks))
                ]
              plan_mods.append(step_g)
            _ADALN_PLAN_CACHE[ck] = plan_mods
            if int(os.environ.get("RANK", "0")) == 0:
              verbose(
                  f"  [adaln-precomp] cached {len(plan)} steps x {len(blks)} blocks "
                  f"(group={grp_sz}, {sum(counts)} unique ts) in {_time.perf_counter() - t0:.2f}s",
                  flush=True,
              )
          _STEP_MODS["plan"] = plan_mods
          _STEP_MODS["tr_id"] = id(tr)
        _p = _STEP_MODS.get("plan")
        _STEP_MODS["cur"] = _p[i] if (_p is not None and i < len(_p)) else None
        try:
          return orig_call(self, components, block_state, i, t)
        finally:
          _STEP_MODS["cur"] = None
    return orig_call(self, components, block_state, i, t)

  dcls.__call__ = wrapped_call
  _DENOISER_HOOKED["done"] = True


def install(transformer, n: int, verbose=print, aot_group: int = 1) -> bool:
  if n <= 0:
    return False
  _AOT_GROUP["g"] = max(1, int(aot_group))
  from diffusers_tpu.backends import ours_splash_tt as _ost_inst
  _ost_inst.TEXT_BUCKET_N = int(n)
  _install_adaln_denoiser_hook(verbose=verbose)
  from diffusers_tpu.backends.aot_dit import AotBlocks
  if AotBlocks.PRE_TRACE:
    verbose("  [text-bucket] off: segment-wise modulation bakes row runs into the program",
            flush=True)
    return False
  import diffusers.models.transformers.transformer_minimax_h3 as h3
  from diffusers.models.modeling_utils import get_parameter_dtype

  rcls = h3.MiniMaxH3TokenRefinerBlock

  def refiner_forward(self, hidden_states):
    kv = EAGER_KV["n"]
    mask = None if kv is None else torch.tensor([kv], dtype=torch.int32,
                                                 device=hidden_states.device)
    hidden_states = hidden_states + self.attn(self.norm1(hidden_states), None, mask)
    return hidden_states + self.ff(self.norm2(hidden_states))
  rcls.forward = refiner_forward

  _install_block(transformer, verbose)
  cls = type(transformer)

  def forward(self, hidden_states, audio_hidden_states, encoder_hidden_states,
              timestep, timestep_indices, token_tags, position_ids,
              video_indices, audio_indices, text_indices,
              attention_kwargs=None, return_dict=True):
    seq = position_ids.shape[0]
    n_txt = encoder_hidden_states.shape[1]
    # The layout depends only on the request's row description (the same
    # tensors every step) and, with fixed timestep slots, on per-step indices
    # that are identical on every step; built once a request instead of
    # copying to the host -- a sync that drained the queued step -- every step.
    key = tuple(id(t) for t in (position_ids, token_tags, text_indices, video_indices,
                                audio_indices, encoder_hidden_states))
    dev = position_ids.device
    if _LAYOUT.get("key") == key and _fixed_slots():
      (position_ids, token_tags, timestep_indices, text_indices, video_indices,
       audio_indices, encoder_hidden_states, n_bulk, all_runs, _cat_vta) = _LAYOUT["val"]
    else:
      _PRECOMP.clear()
      src = (position_ids, token_tags, text_indices, video_indices, audio_indices,
             encoder_hidden_states)
      # The packed layout is rebuilt on the host: every op below has a shape
      # that follows the prompt length, so on the chip each new length compiled
      # its own small eager programs (c886: 33 a new prompt). The tensors are
      # small; they go back to the chip once at the end. Values are unchanged.
      position_ids, token_tags, timestep_indices = (
          position_ids.cpu(), token_tags.cpu(), timestep_indices.cpu())
      text_indices, video_indices, audio_indices = (
          text_indices.cpu(), video_indices.cpu(), audio_indices.cpu())
      # Video run (the last run of equal modulation index) to the front.
      ai = timestep_indices * h3.MINIMAX_H3_MODALITY_NUM + token_tags
      chg = (ai[1:] != ai[:-1]).nonzero()
      s_last = int(chg[-1]) + 1 if chg.numel() else 0
      cpu = torch.device("cpu")   # explicit: the caller runs under `with torch.device("tpu")`
      perm = torch.cat([torch.arange(s_last, seq, device=cpu), torch.arange(0, s_last, device=cpu)])
      inv = torch.empty_like(perm)
      inv[perm] = torch.arange(seq, device=cpu)
      position_ids = position_ids.index_select(0, perm)
      token_tags = token_tags.index_select(0, perm)
      timestep_indices = timestep_indices.index_select(0, perm)
      text_indices = inv.index_select(0, text_indices).to(text_indices.dtype)
      video_indices = inv.index_select(0, video_indices).to(video_indices.dtype)
      audio_indices = inv.index_select(0, audio_indices).to(audio_indices.dtype)
      n_bulk = seq - s_last

      extra = (
          (-(-seq // n) * n - seq)
          if os.environ.get("DT_BUCKET_ALIGN_TOTAL", "1") == "1"
          else (-(-n_txt // n) * n - n_txt)
      )
      if extra:
        ehs = encoder_hidden_states.cpu()
        encoder_hidden_states = torch.cat(
            [ehs, ehs.new_zeros((ehs.shape[0], extra, ehs.shape[2]))], dim=1).to(dev)
        text_indices = torch.cat([text_indices, torch.arange(
            seq, seq + extra, dtype=text_indices.dtype, device=cpu)])
        position_ids = torch.cat([position_ids, position_ids[-1:].expand(extra, -1)])
        token_tags = torch.cat([token_tags, token_tags.new_ones(extra)])
        t_text = timestep_indices.index_select(0, text_indices[:1])
        timestep_indices = torch.cat([timestep_indices, t_text.expand(extra)])
      all_runs = _compute_runs(
          timestep_indices * h3.MINIMAX_H3_MODALITY_NUM + token_tags)
      # Detect exact contiguous `[video, real_text, audio, pad_text]` layout on
      # CPU once per request so the outer step shell replaces `3x index_copy`
      # with a single `torch.cat`.
      _v_len = int(video_indices.numel())
      _a_len = int(audio_indices.numel())
      _cat_vta = (
          _v_len == n_bulk and _v_len > 0 and n_txt > 0 and _a_len > 0
          and _v_len + n_txt + _a_len == seq
          and int(text_indices.numel()) == n_txt + extra
          and int(video_indices[0]) == 0 and int(video_indices[-1]) == _v_len - 1
          and bool((video_indices[1:] == video_indices[:-1] + 1).all())
          and int(text_indices[0]) == _v_len and int(text_indices[n_txt - 1]) == _v_len + n_txt - 1
          and (n_txt == 1 or bool((text_indices[1:n_txt] == text_indices[:n_txt - 1] + 1).all()))
          and int(audio_indices[0]) == _v_len + n_txt
          and int(audio_indices[-1]) == _v_len + n_txt + _a_len - 1
          and (_a_len == 1 or bool((audio_indices[1:] == audio_indices[:-1] + 1).all()))
          and (extra == 0 or (int(text_indices[n_txt]) == seq
                              and int(text_indices[-1]) == seq + extra - 1))
      )
      position_ids, token_tags, timestep_indices = (
          position_ids.to(dev), token_tags.to(dev), timestep_indices.to(dev))
      text_indices, video_indices, audio_indices = (
          text_indices.to(dev), video_indices.to(dev), audio_indices.to(dev))
      _LAYOUT["key"], _LAYOUT["src"] = key, src   # `src` keeps the ids from being reused
      _LAYOUT["val"] = (position_ids, token_tags, timestep_indices, text_indices,
                        video_indices, audio_indices, encoder_hidden_states,
                        n_bulk, all_runs, _cat_vta)
    try:
      from diffusers_tpu.backends import sparse_attn_tt as _sp
      lay = _sp.STATE.get("layout")
      if lay is not None and lay[0] == "topk":
        _sp.STATE["layout"] = ("tail_topk", n_bulk, lay[2])
      elif lay is not None and lay[0] not in ("tail", "tail_topk"):
        _sp.STATE["layout"] = ("tail", n_bulk, lay[1], lay[2])
    except Exception:  # noqa: BLE001
      pass
    BULK["V"] = n_bulk if n_bulk >= _MIN_BULK * seq else 0
    ALL_RUNS["r"] = all_runs
    ALL_RUNS["seq"] = position_ids.shape[0]
    from diffusers_tpu.backends import ours_splash_tt as _ost_cur
    _ost_cur.QSLAB_V = BULK["V"]
    if not BULK.get("said"):
      BULK["said"] = True
      verbose(f"  [text-bucket] video run {n_bulk} of {seq} rows "
              f"({100 * n_bulk / seq:.1f}%): "
              f"{'broadcast' if BULK['V'] else 'per-row gather'}", flush=True)
    kv = torch.tensor([seq], dtype=torch.int32, device=dev)
    sequence_length = position_ids.shape[0]

    use_precomp = os.environ.get("DT_PRECOMPUTE_ROPE_REFINER", "1") == "1"
    precomp_key = (
        key, n_txt, id(self),
        getattr(position_ids, "_version", 0),
        getattr(encoder_hidden_states, "_version", 0),
    ) if use_precomp else None
    if use_precomp and _PRECOMP.get("key") == precomp_key:
      rotary_emb, text_embeds = _PRECOMP["val"]
    else:
      rotary_emb = self.rope(position_ids)
      # Hoist 128-lane BF16 RoPE padding once per request instead of 50x/step.
      if (rotary_emb is not None and _ost_cur._BHSD_MODE == "full"
          and _ost_cur._ROT_TPU is not None and rotary_emb[0].shape[-1] == 96):
        _rdtype = get_parameter_dtype(self.context_embedder)
        _c128 = torch.nn.functional.pad(rotary_emb[0].to(_rdtype), (0, 32), value=1.0)[None, None, :, :]
        _s128 = torch.nn.functional.pad(rotary_emb[1].to(_rdtype), (0, 32), value=0.0)[None, None, :, :]
        rotary_emb = (_c128, _s128)
      text_embeds = self.context_embedder(
          encoder_hidden_states.to(get_parameter_dtype(self.context_embedder)))
      EAGER_KV["n"] = n_txt
      try:
        text_embeds = self.token_refiner(text_embeds)
      finally:
        EAGER_KV["n"] = None
      if use_precomp:
        _PRECOMP["key"] = precomp_key
        _PRECOMP["val"] = (rotary_emb, text_embeds)
    _fsdp_cuts = None
    _world_f = int(os.environ.get("WORLD_SIZE", "1"))
    if (os.environ.get("DT_TT_FSDP") == "1"
        and os.environ.get("DT_POST_ATTN_PIPE") == "1"
        and os.environ.get("DT_QSLAB_INTERLEAVE") == "1"
        and _world_f > 1 and sequence_length >= 16384):
      _c = _ost_cur.qslab_cuts(sequence_length, require_qslab_env=False)
      _b0 = self.transformer_blocks[0]
      _ff0 = getattr(_b0.ff.net[0], "proj", None)
      _plain0 = (
          _ff0 is not None
          and getattr(_b0.attn.to_out[0], "weight_q_t", None) is None
          and getattr(_ff0, "weight_q_t", None) is None
          and getattr(_ff0, "weight_q_oi", None) is None
          and getattr(_b0.ff.net[2], "weight_q_t", None) is None
      )
      _qo0 = getattr(_b0.attn.to_out[0], "weight_q_t", None)
      _qfo0 = getattr(_b0.ff.net[2], "weight_q_t", None)
      _qfp0 = getattr(_ff0, "weight_q_oi", None) if _ff0 is not None else None
      _quant0 = (
          _ff0 is not None
          and _qo0 is not None and _qfo0 is not None and _qfp0 is not None
          and _qo0.dtype in (torch.int8, torch.float8_e4m3fn)
          and _qo0.dtype == _qfo0.dtype == _qfp0.dtype
          and getattr(_b0.attn.to_out[0], "bias", None) is None
          and getattr(_ff0, "bias", None) is None
          and getattr(_b0.ff.net[2], "bias", None) is None
          and (_qo0.dtype == torch.int8
               or getattr(_b0.attn.to_out[0], "_fp8_mode", "w8a8") == "w8a8")
      )
      if (_c is not None and (_plain0 or _quant0) and bool(all_runs)
          and all((_c[i + 1] - _c[i]) % _world_f == 0 for i in range(len(_c) - 2))):
        _fsdp_cuts = tuple(_c)

    _compile_shell = (os.environ.get("DT_TT_COMPILE_SHELL", "1") == "1")
    _v_len_cur = int(video_indices.shape[0])
    _a_len_cur = int(audio_indices.shape[0])
    _r_idx = int(os.environ.get("RANK", "0"))
    _shell_cache = getattr(self, "_dt_shell_cache", None)
    if _shell_cache is None:
      _shell_cache = {}
      self._dt_shell_cache = _shell_cache

    # Pre-block head: `proj_in + audio_proj_in + cat + time_embed + FSDP slice`.
    def _run_head_eager(hs_v, hs_a, t_emb_in, ts_in, v_idx, a_idx, t_idx):
      ve = self.proj_in(hs_v.to(get_parameter_dtype(self.proj_in)))
      ae = self.audio_proj_in(hs_a.to(get_parameter_dtype(self.audio_proj_in)))
      if _cat_vta:
        parts = [ve.to(t_emb_in.dtype), t_emb_in[:, :n_txt], ae.to(t_emb_in.dtype)]
        if t_emb_in.shape[1] > n_txt:
          parts.append(t_emb_in[:, n_txt:])
        x_out = torch.cat(parts, dim=1)
      else:
        x_out = t_emb_in.new_zeros((t_emb_in.shape[0], sequence_length, t_emb_in.shape[-1]))
        x_out = x_out.index_copy(1, t_idx, t_emb_in)
        x_out = x_out.index_copy(1, v_idx, ve.to(t_emb_in.dtype))
        x_out = x_out.index_copy(1, a_idx, ae.to(t_emb_in.dtype))
      te_out = self.time_embedder(
          self.time_proj(ts_in).to(get_parameter_dtype(self.time_embedder))
      )
      if _fsdp_cuts is not None:
        slabs_out = []
        for i in range(len(_fsdp_cuts) - 1):
          xi_f = x_out[:, _fsdp_cuts[i]:_fsdp_cuts[i + 1]]
          L_i = _fsdp_cuts[i + 1] - _fsdp_cuts[i]
          pad_r = (-L_i) % _world_f
          if pad_r:
            xi_f = torch.nn.functional.pad(xi_f, (0, 0, 0, pad_r))
          L_loc = (L_i + pad_r) // _world_f
          slabs_out.append(
              xi_f[:, _r_idx * L_loc:(_r_idx + 1) * L_loc]
              .clone(memory_format=torch.contiguous_format)
          )
        return tuple(slabs_out), te_out
      return x_out, te_out

    if _compile_shell:
      _hkey = (
          "head", tuple(hidden_states.shape), hidden_states.dtype,
          tuple(audio_hidden_states.shape), audio_hidden_states.dtype,
          tuple(text_embeds.shape), text_embeds.dtype,
          tuple(timestep.shape), timestep.dtype,
          n_txt, sequence_length, _cat_vta, _fsdp_cuts, _r_idx,
      )
      _hfn = _shell_cache.get(_hkey)
      if _hfn is None:
        try:
          _hfn = torch.compile(_run_head_eager, backend="tpu", dynamic=False)
        except Exception:  # noqa: BLE001
          _hfn = False
        _shell_cache[_hkey] = _hfn
      if callable(_hfn):
        try:
          x, temb = _hfn(hidden_states, audio_hidden_states, text_embeds,
                         timestep, video_indices, audio_indices, text_indices)
        except Exception:  # noqa: BLE001
          _shell_cache[_hkey] = False
          x, temb = _run_head_eager(hidden_states, audio_hidden_states, text_embeds,
                                    timestep, video_indices, audio_indices, text_indices)
      else:
        x, temb = _run_head_eager(hidden_states, audio_hidden_states, text_embeds,
                                  timestep, video_indices, audio_indices, text_indices)
    else:
      x, temb = _run_head_eager(hidden_states, audio_hidden_states, text_embeds,
                                timestep, video_indices, audio_indices, text_indices)

    adaln_indices = timestep_indices * h3.MINIMAX_H3_MODALITY_NUM + token_tags
    # Precomputed per-step AdaLN modulations from `_install_adaln_denoiser_hook`
    # (`DT_TT_ADALN_PRECOMPUTE=1`), eliminating 13B weight reads & 50 AGs/step.
    _grp_sz = _AOT_GROUP["g"]
    _grp_mods = (_STEP_MODS.get("cur")
                 if (_STEP_MODS.get("tr_id") == id(self)
                     and os.environ.get("DT_TT_ADALN_PRECOMPUTE", "1") == "1")
                 else None)
    for _bi, block in enumerate(self.transformer_blocks):
      _t_in = (_grp_mods[_bi // _grp_sz]
               if (_grp_mods is not None and _bi % _grp_sz == 0)
               else temb)
      x = block(x, _t_in, adaln_indices, rotary_emb, attention_mask=kv)

    # Post-block tail: concurrent FSDP slab all-gathers + norm_out + pre-sliced
    # `proj_out` & `audio_proj_out` (avoids projecting discarded modality rows).
    _x_is_tuple = isinstance(x, tuple)
    _proj_dtype = get_parameter_dtype(self.proj_out)
    from diffusers_tpu.backends.tp_h3 import init_parallel as _ip_out
    _g_out = getattr(_ip_out, "group_name", None) if _x_is_tuple else None

    _tail_rank_buf = (
        getattr(self.transformer_blocks[0], "_dt_rank_idx", None)
        if _x_is_tuple and self.transformer_blocks else None
    )
    _shard_tail = (
        _x_is_tuple and _cat_vta and _fsdp_cuts is not None
        and len(_fsdp_cuts) >= 2
        and _fsdp_cuts[-2] <= _v_len_cur
        and _tail_rank_buf is not None and _tail_rank_buf.numel() == 1
        and all((_fsdp_cuts[i + 1] - _fsdp_cuts[i]) % _world_f == 0
                for i in range(len(_fsdp_cuts) - 2))
        and os.environ.get("DT_TT_SHARD_TAIL", "1") == "1"
    )

    def _run_tail_eager(x_in, te_in, ts_idx_in, v_idx, a_idx):
      if _shard_tail:
        # Pure-video slabs 0..k-2: run point-wise `norm_out + proj_out` locally
        # on each rank's 1/8 shard and all-gather only the tiny output channels
        # (5376 -> 16/24 = >200x less ICI traffic and 8x less tail compute).
        _n_slabs = len(x_in)
        _v_parts = []
        _ag_v_reqs = []
        for i in range(_n_slabs - 1):
          c0, c1 = _fsdp_cuts[i], _fsdp_cuts[i + 1]
          l_loc = (c1 - c0) // _world_f
          ts_loc = ts_idx_in[c0:c1].view(_world_f, l_loc).index_select(0, _tail_rank_buf).squeeze(0)
          y_loc = self.proj_out(self.norm_out(x_in[i], te_in, ts_loc).to(_proj_dtype))
          _ag_v_reqs.append(torch.ops._c10d_functional.all_gather_into_tensor(
              y_loc.squeeze(0).contiguous(), _world_f, _g_out))
        c0_last, c1_last = _fsdp_cuts[-2], _fsdp_cuts[-1]
        _last_req = torch.ops._c10d_functional.all_gather_into_tensor(
            x_in[-1].squeeze(0).contiguous(), _world_f, _g_out)
        for req in _ag_v_reqs:
          _v_parts.append(torch.ops._c10d_functional.wait_tensor(req).unsqueeze(0))
        g_last = torch.ops._c10d_functional.wait_tensor(_last_req).unsqueeze(0)
        L_i = min(c1_last, sequence_length) - c0_last
        if g_last.shape[1] > L_i:
          g_last = g_last[:, :L_i]
        x_last = self.norm_out(g_last, te_in, ts_idx_in[c0_last:c0_last + L_i]).to(_proj_dtype)
        v_rem = _v_len_cur - c0_last
        if v_rem > 0:
          _v_parts.append(self.proj_out(x_last[:, :v_rem]))
        a0 = _v_len_cur + n_txt - c0_last
        a_out = self.audio_proj_out(x_last[:, a0:a0 + _a_len_cur])
        v_out = torch.cat(_v_parts, dim=1) if len(_v_parts) > 1 else _v_parts[0]
        return v_out, a_out
      if _x_is_tuple:
        _ag_reqs = [
            torch.ops._c10d_functional.all_gather_into_tensor(
                s_t.squeeze(0).contiguous(), _world_f, _g_out)
            for s_t in x_in
        ]
        _full_slabs = []
        for i, req in enumerate(_ag_reqs):
          g_s = torch.ops._c10d_functional.wait_tensor(req).unsqueeze(0)
          if _fsdp_cuts is not None:
            L_i = _fsdp_cuts[i + 1] - _fsdp_cuts[i]
            if g_s.shape[1] > L_i:
              g_s = g_s[:, :L_i]
          _full_slabs.append(g_s)
        x_f = torch.cat(_full_slabs, dim=1)
        if x_f.shape[1] > sequence_length:
          x_f = x_f[:, :sequence_length]
      else:
        x_f = x_in
      x_f = self.norm_out(x_f, te_in, ts_idx_in).to(_proj_dtype)
      if _cat_vta:
        v_out = self.proj_out(x_f[:, :_v_len_cur])
        a_out = self.audio_proj_out(x_f[:, _v_len_cur + n_txt:_v_len_cur + n_txt + _a_len_cur])
      else:
        v_out = self.proj_out(x_f.index_select(1, v_idx))
        a_out = self.audio_proj_out(x_f.index_select(1, a_idx))
      return v_out, a_out

    if _compile_shell:
      _x_sig = tuple(tuple(t.shape) for t in x) if _x_is_tuple else tuple(x.shape)
      _tkey = (
          "tail", _x_is_tuple, _shard_tail, _x_sig, tuple(temb.shape), temb.dtype,
          tuple(timestep_indices.shape), _v_len_cur, n_txt, _a_len_cur,
          sequence_length, _cat_vta, _fsdp_cuts, _proj_dtype,
          os.environ.get("DT_SPMD_SAFE"),
      )
      _tfn = _shell_cache.get(_tkey)
      if _tfn is None:
        try:
          _fn_t = _run_tail_eager
          if _x_is_tuple and os.environ.get("DT_SPMD_SAFE") == "1":
            _spmd_s = getattr(torch.tpu.distributed, "spmd_safe", None)
            if _spmd_s is None:
              from torch_tpu._internal.distributed.spmd_util import spmd_safe as _spmd_s
            _fn_t = _spmd_s(_fn_t)
          _tfn = torch.compile(_fn_t, backend="tpu", dynamic=False)
        except Exception:  # noqa: BLE001
          _tfn = False
        _shell_cache[_tkey] = _tfn
      if callable(_tfn):
        try:
          video_output, audio_output = _tfn(x, temb, timestep_indices, video_indices, audio_indices)
        except Exception:  # noqa: BLE001
          _shell_cache[_tkey] = False
          video_output, audio_output = _run_tail_eager(x, temb, timestep_indices, video_indices, audio_indices)
      else:
        video_output, audio_output = _run_tail_eager(x, temb, timestep_indices, video_indices, audio_indices)
    else:
      video_output, audio_output = _run_tail_eager(x, temb, timestep_indices, video_indices, audio_indices)
    if not return_dict:
      return (video_output, audio_output)
    return h3.MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)

  cls.forward = forward
  verbose(f"  [text-bucket] text rows padded to a multiple of {n}, masked by "
          f"true length at run time", flush=True)
  return True
