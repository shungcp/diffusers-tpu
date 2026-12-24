"""Segment-wise modulation instead of a per-row gather (torch_tpu).

diffusers' block does 6 `index_select(0, adaln_indices)` per layer
(scale/shift/gate twice), each materialising a full-sequence tensor. The rows
form contiguous runs and the last run (video rows) is ~98% of the sequence,
so we compute the whole tensor with the last run's parameter row broadcast
and rewrite only the short head:

    out = f(hidden, params[last_run])
    out[:, :head] = f(hidden[:, :head], params[head_runs])

Same arithmetic (torchax's `install_segmented_modulation` measured 1.21x on a
15 s clip, within one bfloat16 ULP).

The runs must be Python constants before compiling, so they are computed
eagerly from the real `adaln_indices`. The block class's `forward` is
replaced; `aot_dit._flat_forward` uses `type(module).forward`, so the
compiled program picks up this version.
"""

from __future__ import annotations

import math
import os

_RUNS: tuple | None = None
_ULY_GCUTS: tuple | None = None
_SAID = []


def compute_ulysses_cuts(seq_pad: int, sp: int) -> tuple[int, ...]:
  """Global slab boundaries for Ulysses (every slab length divisible by ``sp``)."""
  if seq_pad <= 0 or seq_pad % sp != 0:
    raise ValueError(f"Ulysses seq_pad={seq_pad} must be a positive multiple of sp={sp}")
  custom = os.environ.get("DT_SEGMOD_QSLAB_SIZES", "").strip()
  if custom:
    parts = [int(x.strip()) for x in custom.split(",") if x.strip()]
    if not parts or sum(parts) != seq_pad or any(p <= 0 or p % sp != 0 for p in parts):
      raise ValueError(
          f"Invalid DT_SEGMOD_QSLAB_SIZES={custom!r} for seq_pad={seq_pad}, sp={sp}"
      )
    cuts = [0]
    for p in parts:
      cuts.append(cuts[-1] + p)
    return tuple(cuts)
  qk = int(os.environ.get("DT_SEGMOD_QSLAB", "0"))
  qmin = int(os.environ.get("DT_SEGMOD_QSLAB_MIN_SEQ", "16384"))
  if qk < 2 or seq_pad < qmin:
    return (0, seq_pad)
  align = max(1, int(os.environ.get("DT_SEGMOD_QSLAB_ALIGN", "256")))
  align = math.lcm(align, sp)
  cuts = [0]
  for i in range(1, qk):
    c = ((seq_pad * i // qk) // align) * align
    if c <= cuts[-1]:
      c = cuts[-1] + align
    if c < seq_pad - align + 1:
      cuts.append(c)
  cuts.append(seq_pad)
  return tuple(cuts)


def set_ulysses_cuts(gcuts: tuple[int, ...] | None) -> None:
  global _ULY_GCUTS
  _ULY_GCUTS = tuple(gcuts) if gcuts is not None else None


def _compute_runs(adaln_indices) -> tuple:
  """Compress per-row segment ids into contiguous `(start, end, index)` runs."""
  idx = adaln_indices.detach().to("cpu").tolist()
  runs = []
  start = 0
  for i in range(1, len(idx) + 1):
    if i == len(idx) or idx[i] != idx[start]:
      runs.append((start, i, int(idx[start])))
      start = i
  return tuple(runs)


def install(transformer, verbose=print) -> bool:
  """Replace the block class's forward with a segment-wise modulation version."""
  import torch

  blocks = getattr(transformer, "transformer_blocks", None)
  if not blocks:
    verbose("  [segmod] transformer_blocks not found", flush=True)
    return False
  cls = type(blocks[0])
  original = cls.forward

  # `adaln_indices` is generated inside the transformer, so a pre-hook on the
  # transformer cannot see it. Runs are computed eagerly (outside compiled
  # regions) from the block's real `adaln_indices` via `warmup()`, which the
  # AOT pre-trace hook calls before each compile.
  def warmup(adaln_indices, force=False):
    global _RUNS
    if _RUNS is not None and not force:
      return
    # Recompute before every compile: the modulation index per run differs
    # between step 1 and later steps, and AotBlocks compiles one program for
    # each. Freezing the first result bakes wrong indices into later programs.
    _RUNS = _compute_runs(adaln_indices)
    head = sum(e - s for s, e, _ in _RUNS[:-1])
    last = _RUNS[-1][1] - _RUNS[-1][0]
    verbose(f"  [segmod] {len(_RUNS)} runs, {head} head rows, "
            f"last run {last} rows ({100 * last / _RUNS[-1][1]:.1f}%)", flush=True)

  install.warmup = warmup

  # AOT pre-trace hook; block positional args are
  # (hidden_states, temb, adaln_indices, rotary_emb, ...).
  try:
    from diffusers_tpu.backends.aot_dit import AotBlocks

    def _maybe_warmup(a, k):
      # PRE_TRACE is a class-level list shared by all AotBlocks instances,
      # including VAE blocks (`--aot-vae`) that have no adaln_indices. If none
      # is found this is not a DiT block; skip it.
      if "adaln_indices" in k:
        return warmup(k["adaln_indices"], force=True)
      for x in list(a) + list(k.values()):
        if (isinstance(x, torch.Tensor) and x.dim() == 1
            and x.dtype == torch.int64):
          return warmup(x, force=True)

    AotBlocks.PRE_TRACE.append(_maybe_warmup)
  except Exception as exc:  # noqa: BLE001
    verbose(f"  [segmod] could not install AOT pre-trace hook: {type(exc).__name__}",
            flush=True)

  def _use_where(runs):
    """`DT_SEGMOD_WHERE=1`: select each head run with a mask over the whole
    sequence instead of slicing, concatenating and `index_copy`ing it back.
    On for images (torchtpu_h3_image), off for video: a 2,079-row edit head
    denoises 1.43 -> 1.14 s; a 1,173-row Pika t2va head gains nothing (44.9 s
    a request either way) and compiles 24 s longer. `DT_SEGMOD_F32=1` does
    the masked arithmetic in float32 and rounds once (images default to it)."""
    return os.environ.get("DT_SEGMOD_WHERE", "0") == "1"

  def by_runs(x, runs, fn):
    """Apply `fn` to `x` run by run; equivalent to a per-row parameter gather.

    As in torchax: compute the whole tensor broadcasting the last run's single
    parameter row (~98% of rows), then recompute the short head and write it back.
    """
    *head_runs, (_, _, bulk) = runs
    if not head_runs:
      return fn(x, bulk)
    # Recompute the head and write it back: cheap for t2va (head ~1% of
    # rows, 146.4 -> ~143 s) but slower than the gather for ref2va (head
    # ~13%, ~188 -> ~205 s). Per-run concatenation and a head-only gather
    # were tried and dropped (11-23 flag cleanup).
    if _use_where(runs):
      pos = torch.arange(x.shape[1], device=x.device)[None, :, None]
      xc = x.float() if os.environ.get("DT_SEGMOD_F32") == "1" else x
      out = fn(xc, bulk)
      for s, e, i in head_runs:
        out = torch.where((pos >= s) & (pos < e), fn(xc, i), out)
      return out.to(x.dtype)
    out = fn(x, bulk)
    head = torch.cat([fn(x[:, s:e], i) for s, e, i in head_runs], dim=1)
    return out.index_copy(
        1, torch.arange(head.shape[1], device=x.device), head)

  def by_runs_add(residual, x, gate, runs, head_idx):
    """Fuse `residual + gate * x` before `index_copy` to avoid materialising `gate * x`."""
    *head_runs, (_, _, bulk) = runs
    if not head_runs:
      return residual + gate[bulk] * x
    if _use_where(runs):
      dt = x.dtype
      if os.environ.get("DT_SEGMOD_F32") == "1":
        residual, x = residual.float(), x.float()
      out = residual + gate[bulk] * x
      pos = torch.arange(x.shape[1], device=x.device)[None, :, None]
      for s, e, i in head_runs:
        out = torch.where((pos >= s) & (pos < e), residual + gate[i] * x, out)
      return out.to(dt)
    out = residual + gate[bulk] * x
    head = torch.cat([
        residual[:, s:e] + gate[i] * x[:, s:e]
        for s, e, i in head_runs
    ], dim=1)
    return out.index_copy(1, head_idx, head)

  from diffusers_tpu.backends.tp_h3 import init_parallel, peek_h3_int8_uly_ops
  from diffusers_tpu.backends.ours_splash_tt import (
      run_qslab_item,
      run_ulysses_qslab_bhsd,
      ulysses_prepare_qkv,
  )

  def forward(self, hidden_states, temb, adaln_indices, rotary_emb,
              attention_mask=None, **kw):
    if _RUNS is None and not torch.compiler.is_compiling():
      warmup(adaln_indices)
    runs = _RUNS
    if runs is None:          # not warmed up while tracing: original (correct, slower)
      return original(self, hidden_states, temb, adaln_indices,
                      rotary_emb, attention_mask, **kw)
    if temb.ndim == 3 and temb.shape[0] == 6:
      (shift_msa, scale_msa, gate_msa,
       shift_mlp, scale_mlp, gate_mlp) = temb.unbind(0)
    else:
      (shift_msa, scale_msa, gate_msa,
       shift_mlp, scale_mlp, gate_mlp) = self.adaln_proj(temb)

    _is_slab_in = isinstance(hidden_states, list)
    _dev = hidden_states[0].device if _is_slab_in else hidden_states.device
    _S_tot = (sum(t.shape[1] for t in hidden_states)
              if _is_slab_in else hidden_states.shape[1])
    _qk = int(os.environ.get("DT_SEGMOD_QSLAB", "0"))
    _qmin = int(os.environ.get("DT_SEGMOD_QSLAB_MIN_SEQ", "16384"))
    group_name = getattr(init_parallel, "group_name", None)
    if getattr(self.attn, "_dt_ulysses", False):
      if not torch.compiler.is_compiling() or group_name is None:
        raise RuntimeError("Ulysses block requires compiled execution with tp_size > 1")
      _sp_n = int(getattr(init_parallel, "tp_size", 1))
      g_cuts = _ULY_GCUTS if _ULY_GCUTS is not None else compute_ulysses_cuts(_S_tot * _sp_n, _sp_n)
      l_cuts = tuple(c // _sp_n for c in g_cuts)
      assert l_cuts[-1] == _S_tot, f"Ulysses l_cuts {l_cuts} != local seq {_S_tot}"
      _kn = len(l_cuts) - 1
      if _is_slab_in:
        rs = hidden_states
      elif _kn == 1:
        rs = [hidden_states]
      else:
        rs = [hidden_states[:, l_cuts[_i]:l_cuts[_i + 1]] for _i in range(_kn)]
      assert rs[0].shape[0] == 1, "Ulysses requires batch size 1"

      _f32 = os.environ.get("DT_SEGMOD_F32", "1") == "1"
      _rank_i32 = self._dt_rank_idx.to(torch.int32)
      slab_runs, slab_pos = [], []
      for _i in range(_kn):
        s_i, e_i = g_cuts[_i], g_cuts[_i + 1]
        l_i = l_cuts[_i + 1] - l_cuts[_i]
        sr = []
        for _s, _e, _slot in runs:
          cs, ce = max(_s, s_i), min(_e, e_i)
          if ce > cs:
            sr.append((cs - s_i, ce - s_i, _slot))
        sr_t = tuple(sr)
        slab_runs.append(sr_t)
        if len(sr_t) > 1:
          slab_pos.append(
              (_rank_i32 * l_i + torch.arange(l_i, dtype=torch.int32, device=_dev)).view(1, l_i, 1)
          )
        else:
          slab_pos.append(None)

      def _uly_mod(x, sr, pos, scale, shift):
        *head_runs, (_, _, bulk) = sr
        if not head_runs:
          return x * (1.0 + scale[bulk]) + shift[bulk]
        xc = x.float() if _f32 else x
        out = xc * (1.0 + scale[bulk]) + shift[bulk]
        for _s, _e, _slot in head_runs:
          out = torch.where((pos >= _s) & (pos < _e),
                            xc * (1.0 + scale[_slot]) + shift[_slot], out)
        return out.to(x.dtype)

      def _uly_res(res, x, gate, sr, pos):
        *head_runs, (_, _, bulk) = sr
        if not head_runs:
          return res + gate[bulk] * x
        dt = x.dtype
        if _f32:
          res, x = res.float(), x.float()
        out = res + gate[bulk] * x
        for _s, _e, _slot in head_runs:
          out = torch.where((pos >= _s) & (pos < _e), res + gate[_slot] * x, out)
        return out.to(dt)

      norm_in = [
          _uly_mod(self.norm1(rs[_i]), slab_runs[_i], slab_pos[_i], scale_msa, shift_msa)
          for _i in range(_kn)
      ]
      pkg = ulysses_prepare_qkv(
          self.attn, norm_in, rotary_emb, attention_mask, _sp_n, group_name
      )
      order = pkg[-1]
      h_tot = self.attn.heads
      h_loc = h_tot // _sp_n
      d = getattr(self.attn, "head_dim", 128)
      _sp = [1] * _sp_n
      _a2a_fn = torch.ops._c10d_functional.all_to_all_single
      _wait = torch.ops._c10d_functional.wait_tensor
      to_out_lin = self.attn.to_out[0]
      ff_in_act = self.ff.net[0]
      ff_out_lin = self.ff.net[2]
      F_linear = torch.nn.functional.linear

      def _lin_local(mod_l, x):
        if hasattr(mod_l, "forward_local"):
          return mod_l.forward_local(x)
        return F_linear(x, mod_l.weight, mod_l.bias)

      _o_wqt = getattr(to_out_lin, "weight_q_t", None)
      _o_is_i8 = (_o_wqt is not None and _o_wqt.dtype == torch.int8)
      _o_w8a8 = (
          _o_wqt is not None
          and _dev.type != "cpu"
          and _o_wqt.dtype in (torch.int8, torch.float8_e4m3fn)
          and (_o_is_i8 or getattr(to_out_lin, "_fp8_mode", "w8a8") == "w8a8")
      )
      _o_quant = os.environ.get("DT_TT_ULY_O_QUANT", "1").strip()
      o_reqs = [None] * _kn
      out_slabs = [None] * _kn

      def _finish_slab(p):
        l_p = l_cuts[p + 1] - l_cuts[p]
        oi_recv = _wait(o_reqs[p])  # (sp, h_loc, l_p, d)
        if _o_w8a8 and _o_quant in ("1", "2"):
          # Quantize directly in (H, l_p, D) without B=1 to avoid T(1,128) layout blowup.
          o_3d = oi_recv.reshape(h_tot, l_p, d)
          o_rmax = o_3d.abs().amax(dim=(0, 2)).float().clamp(min=1e-12)
          if _o_is_i8:
            o_sc = (o_rmax / 127.0).unsqueeze(1)
            o_inv = (127.0 / o_rmax).view(1, l_p, 1)
            qo = (o_3d.float() * o_inv).round().clamp(-127.0, 127.0).to(torch.int8)
            _uops = peek_h3_int8_uly_ops()
            if _uops is not None:
              _wsc = (to_out_lin.weight_scale if to_out_lin.weight_scale.ndim == 2
                      else to_out_lin.weight_scale.unsqueeze(0))
              if _o_quant == "2":
                att_2d = _uops[1](qo, o_sc, _o_wqt, _wsc)
              else:
                qo_2d = qo.transpose(0, 1).reshape(l_p, h_tot * d)
                att_2d = _uops[0](qo_2d, o_sc, _o_wqt, _wsc)
              if o_3d.dtype != torch.bfloat16:
                att_2d = att_2d.to(o_3d.dtype)
              att_loc = att_2d.unsqueeze(0)
              if to_out_lin.bias is not None:
                att_loc = att_loc + to_out_lin.bias
            else:
              qo_3d = qo.transpose(0, 1).reshape(1, l_p, h_tot * d)
              att_loc = to_out_lin.forward_preq(qo_3d, o_sc.unsqueeze(0), out_dtype=o_3d.dtype)
          else:
            o_sc = (o_rmax / 448.0).unsqueeze(1)
            o_inv = (448.0 / o_rmax).view(1, l_p, 1)
            qo = (o_3d.float() * o_inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            qo_2d = qo.transpose(0, 1).reshape(l_p, h_tot * d)
            att_loc = to_out_lin.forward_preq(qo_2d, o_sc, out_dtype=o_3d.dtype).unsqueeze(0)
        else:
          oi_flat = oi_recv.permute(2, 0, 1, 3).reshape(1, l_p, h_tot * d)
          att_loc = _lin_local(to_out_lin, oi_flat)
        hp = _uly_res(rs[p], att_loc, gate_msa, slab_runs[p], slab_pos[p])
        np_ = _uly_mod(self.norm2(hp), slab_runs[p], slab_pos[p], scale_mlp, shift_mlp)
        fp = _lin_local(ff_out_lin, ff_in_act(np_))
        out_slabs[p] = _uly_res(hp, fp, gate_mlp, slab_runs[p], slab_pos[p])

      _q1_bar = (getattr(getattr(torch.ops, "tpu", None), "_optimization_barrier", None)
                 if (_kn >= 2 and pkg[7] is not None
                     and os.environ.get("DT_TT_ULY_Q1_BAR", "0") == "1") else None)
      _kn_cur = pkg[7]
      prev = None
      for idx in order:
        oi = run_ulysses_qslab_bhsd(pkg, idx, _kn_cur if _q1_bar is not None else None)
        l_i = l_cuts[idx + 1] - l_cuts[idx]
        oi_send = oi.reshape(h_loc, _sp_n, l_i, d).permute(1, 0, 2, 3).contiguous()
        if _q1_bar is not None and idx != order[-1]:
          oi_send, _kn_cur = _q1_bar([oi_send, _kn_cur])
        o_reqs[idx] = _a2a_fn(oi_send, _sp, _sp, group_name)
        if prev is not None:
          _finish_slab(prev)
        prev = idx
      _finish_slab(prev)
      if _kn == 1:
        return out_slabs[0]
      return out_slabs if os.environ.get("DT_SLAB_CARRY", "1") == "1" else torch.cat(out_slabs, dim=1)
    if (_qk >= 2
        and group_name is not None
        and torch.compiler.is_compiling()
        and _S_tot >= _qmin):
      _align = int(os.environ.get("DT_SEGMOD_QSLAB_ALIGN", "256"))
      if _is_slab_in:
        cuts = [0]
        for _t in hidden_states:
          cuts.append(cuts[-1] + _t.shape[1])
        rs = hidden_states
      else:
        cuts = [0]
        for _i in range(1, _qk):
          _c = ((_S_tot * _i // _qk) // _align) * _align
          if _c <= cuts[-1]:
            _c = cuts[-1] + _align
          if _c < _S_tot - _align + 1:
            cuts.append(_c)
        cuts.append(_S_tot)
        rs = [hidden_states[:, cuts[_i]:cuts[_i + 1]] for _i in range(len(cuts) - 1)]
      _kn = len(rs)
      if _kn >= 2:
        slab_runs = []
        slab_hidx = []
        for _i in range(_kn):
          lo, hi = cuts[_i], cuts[_i + 1]
          sr = []
          for _s, _e, _slot in runs:
            cs, ce = max(_s, lo), min(_e, hi)
            if ce > cs:
              sr.append((cs - lo, ce - lo, _slot))
          sr_t = tuple(sr)
          slab_runs.append(sr_t)
          hl = sr_t[-1][0] if len(sr_t) > 1 else 0
          slab_hidx.append(torch.arange(hl, device=_dev) if hl > 0 else None)

        norm_in = [
            by_runs(self.norm1(rs[_i]), slab_runs[_i],
                    lambda x, idx: x * (1.0 + scale_msa[idx]) + shift_msa[idx])
            for _i in range(_kn)
        ]
        attn_out = self.attn.processor(
            self.attn, norm_in, rotary_emb=rotary_emb, attention_mask=attention_mask
        )
        to_out_lin = self.attn.to_out[0]
        ff_in_act = self.ff.net[0]
        ff_out_lin = self.ff.net[2]
        F_linear = torch.nn.functional.linear

        def _lin_local(mod_l, x):
          if hasattr(mod_l, "forward_local"):
            return mod_l.forward_local(x)
          return F_linear(x, mod_l.weight, mod_l.bias)

        _is_lazy = (isinstance(attn_out, tuple) and len(attn_out) >= 8
                    and attn_out[0] == "qslab_lazy")
        ar1s, hs, ar2s = [None] * _kn, [None] * _kn, [None] * _kn

        def _run_ffn(p):
          up = torch.ops._c10d_functional.wait_tensor(ar1s[p])
          hp = by_runs_add(rs[p], up, gate_msa, slab_runs[p], slab_hidx[p])
          hs[p] = hp
          np_ = by_runs(self.norm2(hp), slab_runs[p],
                        lambda x, idx: x * (1.0 + scale_mlp[idx]) + shift_mlp[idx])
          fp = _lin_local(ff_out_lin, ff_in_act(np_))
          ar2s[p] = torch.ops._c10d_functional.all_reduce(fp, "sum", group_name)

        for idx in range(_kn):
          _a = (run_qslab_item(attn_out, idx) if _is_lazy else
                (attn_out[idx] if isinstance(attn_out, list)
                 else attn_out[:, cuts[idx]:cuts[idx + 1]]))
          u = _lin_local(to_out_lin, _a)
          ar1s[idx] = torch.ops._c10d_functional.all_reduce(u, "sum", group_name)
          if idx >= 1:
            _run_ffn(idx - 1)
        _run_ffn(_kn - 1)
        outs = []
        for idx in range(_kn):
          f = torch.ops._c10d_functional.wait_tensor(ar2s[idx])
          outs.append(by_runs_add(hs[idx], f, gate_mlp, slab_runs[idx], slab_hidx[idx]))
        return outs if os.environ.get("DT_SLAB_CARRY", "1") == "1" else torch.cat(outs, dim=1)
    if _is_slab_in:
      hidden_states = torch.cat(hidden_states, dim=1)

    # `DT_SEGMOD_PART=msa|mlp`: segment only half of the modulations and keep
    # the per-row gather for the other half. The gathers run on the async
    # stream overlapping all-reduce; removing all of them on ref2va exposed
    # the all-reduce (1.2 s -> 21.7 s exclusive, net 17 s slower).
    part = os.environ.get("DT_SEGMOD_PART", "all")
    fused_res = True
    head_len = runs[-1][0] if len(runs) > 1 else 0
    head_idx = (torch.arange(head_len, device=_dev)
                if (fused_res and head_len > 0) else None)

    def mod(x, fn, which):
      if part == "all" or part == which:
        return by_runs(x, runs, fn)
      return fn(x, adaln_indices)          # original per-row gather

    residual = hidden_states
    norm_hidden_states = mod(
        self.norm1(hidden_states),
        lambda x, i: x * (1.0 + scale_msa[i]) + shift_msa[i], "msa")
    attn_output = self.attn(norm_hidden_states, rotary_emb, attention_mask)

    group_name = getattr(init_parallel, "group_name", None)
    if (os.environ.get("DT_POST_ATTN_PIPE") == "1"
        and group_name is not None
        and torch.compiler.is_compiling()
        and hidden_states.shape[1] >= 16384):
      S = hidden_states.shape[1]
      # Multiple of 4096 (and 256, matching the 256x256 MXU on TPU v6e/v7x);
      # for 768p 345f (S=103989), S0=49152 (192x256) keeps all 1,173 head rows
      # in Slab 0 so Slab 1 is 100% video rows and needs no index_copy.
      S0 = max(((S // 2) // 4096) * 4096, -(-runs[-1][0] // 4096) * 4096)
      if S0 >= S:
        S0 = ((S // 2) // 256) * 256
      runs_0 = (*runs[:-1], (runs[-1][0], S0, runs[-1][2]))
      bulk = runs[-1][2]
      to_out_lin = self.attn.to_out[0]
      ff_in_act = self.ff.net[0]
      ff_out_lin = self.ff.net[2]
      F_linear = torch.nn.functional.linear

      def _lin_local(mod, x):
        if hasattr(mod, "forward_local"):
          return mod.forward_local(x)
        return F_linear(x, mod.weight, mod.bias)

      a0, a1 = attn_output[:, :S0], attn_output[:, S0:]
      r0, r1 = residual[:, :S0], residual[:, S0:]

      u0 = _lin_local(to_out_lin, a0)
      ar1_0 = torch.ops._c10d_functional.all_reduce(u0, "sum", group_name)

      u1 = _lin_local(to_out_lin, a1)
      ar1_1 = torch.ops._c10d_functional.all_reduce(u1, "sum", group_name)

      u0 = torch.ops._c10d_functional.wait_tensor(ar1_0)
      h0 = (by_runs_add(r0, u0, gate_msa, runs_0, head_idx)
            if head_idx is not None else (r0 + gate_msa[bulk] * u0))
      n0 = by_runs(self.norm2(h0), runs_0,
                   lambda x, i: x * (1.0 + scale_mlp[i]) + shift_mlp[i])
      f0 = _lin_local(ff_out_lin, ff_in_act(n0))
      ar2_0 = torch.ops._c10d_functional.all_reduce(f0, "sum", group_name)

      u1 = torch.ops._c10d_functional.wait_tensor(ar1_1)
      h1 = r1 + gate_msa[bulk] * u1
      n1 = self.norm2(h1) * (1.0 + scale_mlp[bulk]) + shift_mlp[bulk]
      f1 = _lin_local(ff_out_lin, ff_in_act(n1))
      ar2_1 = torch.ops._c10d_functional.all_reduce(f1, "sum", group_name)

      f0 = torch.ops._c10d_functional.wait_tensor(ar2_0)
      out0 = (by_runs_add(h0, f0, gate_mlp, runs_0, head_idx)
              if head_idx is not None else (h0 + gate_mlp[bulk] * f0))
      f1 = torch.ops._c10d_functional.wait_tensor(ar2_1)
      out1 = h1 + gate_mlp[bulk] * f1
      return torch.cat([out0, out1], dim=1)

    if fused_res and (part == "all" or part == "msa") and head_idx is not None:
      hidden_states = by_runs_add(residual, attn_output, gate_msa, runs, head_idx)
    else:
      hidden_states = residual + mod(
          attn_output, lambda x, i: gate_msa[i] * x, "msa")

    residual = hidden_states
    norm_hidden_states = mod(
        self.norm2(hidden_states),
        lambda x, i: x * (1.0 + scale_mlp[i]) + shift_mlp[i], "mlp")
    ff_output = self.ff(norm_hidden_states)
    if fused_res and (part == "all" or part == "mlp") and head_idx is not None:
      hidden_states = by_runs_add(residual, ff_output, gate_mlp, runs, head_idx)
    else:
      hidden_states = residual + mod(
          ff_output, lambda x, i: gate_mlp[i] * x, "mlp")
    return hidden_states

  for b in blocks:
    if getattr(b, "attn", None) is not None:
      b.attn._dt_skip_to_out = True
  cls.forward = forward
  verbose("  [segmod] block modulation is now segment-wise (no per-row gather)",
          flush=True)
  return True
