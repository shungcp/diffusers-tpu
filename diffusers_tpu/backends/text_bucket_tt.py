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
# Below this share of rows in the video run (ref2va: text + reference rows +
# audio are 13%), recomputing the tail beside the broadcast was slower than
# the per-row gather (8.91 vs 8.10 s a step, c813); keep the gather then.
_MIN_BULK = 0.95
_orig_block = None
_LAYOUT: dict = {}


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
  import diffusers.models.transformers.transformer_minimax_h3 as h3
  from diffusers_tpu.backends.tp_h3 import init_parallel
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
                    attention_mask=None):
    V = BULK["V"]
    _is_fsdp_in = (isinstance(hidden_states, tuple) and len(hidden_states) == 2
                   and hidden_states[0] == "fsdp_slabs")
    _is_slab_in = isinstance(hidden_states, list)
    if _is_fsdp_in:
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
      if _k_slabs > 2 and V > 0:
        _align = int(os.environ.get("DT_POST_ATTN_ALIGN", "4096"))
        step = max(_align, ((V // _k_slabs) // _align) * _align)
        cuts = [i * step for i in range(_k_slabs)] + [S]
        tail_off = V - cuts[-2]
        tail_len = S - V
        tail_pos_last = torch.arange(tail_off, S - cuts[-2], device=_dev)
        res_v = lambda r, g, y: r + pick(g) * y
        mod_v = lambda x, sc, sh: x * (1.0 + pick(sc)) + pick(sh)
        def res_last(r, g, y):
          if tail_len > 0 and os.environ.get("DT_TAIL_CAT") == "1":
            return torch.cat([r[:, :tail_off] + pick(g) * y[:, :tail_off],
                              r[:, tail_off:] + tsel(g) * y[:, tail_off:]], dim=1)
          out = r + pick(g) * y
          if tail_len > 0:
            t = r[:, tail_off:] + tsel(g) * y[:, tail_off:]
            return out.index_copy(1, tail_pos_last, t)
          return out
        def mod_last(x, sc, sh):
          if tail_len > 0 and os.environ.get("DT_TAIL_CAT") == "1":
            return torch.cat([x[:, :tail_off] * (1.0 + pick(sc)) + pick(sh),
                              x[:, tail_off:] * (1.0 + tsel(sc)) + tsel(sh)], dim=1)
          out = x * (1.0 + pick(sc)) + pick(sh)
          if tail_len > 0:
            t = x[:, tail_off:] * (1.0 + tsel(sc)) + tsel(sh)
            return out.index_copy(1, tail_pos_last, t)
          return out
        def _lin_local(mod_l, x):
          fn = getattr(mod_l, "forward_local", None)
          if fn is not None:
            return fn(x)
          return F_linear(x, mod_l.weight, mod_l.bias)
        to_out_lin = self.attn.to_out[0]
        ff_in_act = self.ff.net[0]
        ff_proj_lin = getattr(ff_in_act, "proj", None)
        ff_out_lin = self.ff.net[2]
        _plain_bf16 = (
            ff_proj_lin is not None
            and getattr(to_out_lin, "weight_q_t", None) is None
            and getattr(ff_proj_lin, "weight_q_t", None) is None
            and getattr(ff_out_lin, "weight_q_t", None) is None
        )
        if (os.environ.get("DT_TT_FSDP") == "1" and _world_int > 1 and _plain_bf16
            and all((cuts[i + 1] - cuts[i]) % _world_int == 0 for i in range(_k_slabs - 1))):
          # TP-QKV + block-level FSDP to_out/FFN + interleaved Q-slab all-to-all (zero all-reduce).
          _rank_buf = self._dt_rank_idx
          _ag_fn = torch.ops._c10d_functional.all_gather_into_tensor
          _a2a_fn = torch.ops._c10d_functional.all_to_all_single
          _wait = torch.ops._c10d_functional.wait_tensor

          def _w_t(mod_l):
            wt = getattr(mod_l, "weight_t", None)
            return wt if wt is not None else mod_l.weight.transpose(0, 1).contiguous()

          def _w_row(mod_l):
            wt = getattr(mod_l, "weight_t", None)
            return wt.transpose(0, 1).contiguous() if wt is not None else mod_l.weight

          Wo_req = _ag_fn(_w_t(to_out_lin).contiguous(), _world_int, group_name)
          Wp_req = _ag_fn(_w_row(ff_proj_lin).contiguous(), _world_int, group_name)
          Wfo_req = _ag_fn(_w_t(ff_out_lin).contiguous(), _world_int, group_name)
          ffn_loc = ff_out_lin.in_features
          ffn_tot = ffn_loc * _world_int
          h_loc = self.attn.heads
          h_tot = h_loc * _world_int

          rs_loc, norm_in = [], []
          if _is_fsdp_in:
            _in_slabs = hidden_states[1]
            _ag_reqs = []
            for i in range(_k_slabs - 1):
              xi_loc = _in_slabs[i]
              rs_loc.append(xi_loc)
              h1_loc = mod_v(self.norm1(xi_loc), scale_msa, shift_msa)
              _ag_reqs.append(_ag_fn(h1_loc.squeeze(0).contiguous(), _world_int, group_name))
            r_last = _in_slabs[-1]
            h1_last = mod_last(self.norm1(r_last), scale_msa, shift_msa)
            for req in _ag_reqs:
              norm_in.append(_wait(req).unsqueeze(0))
            norm_in.append(h1_last)
          else:
            for i in range(_k_slabs - 1):
              ri = hidden_states[:, cuts[i]:cuts[i + 1]]
              L_loc = (cuts[i + 1] - cuts[i]) // _world_int
              rs_loc.append(ri.view(1, _world_int, L_loc, -1).index_select(1, _rank_buf).squeeze(1))
              norm_in.append(mod_v(self.norm1(ri), scale_msa, shift_msa))
            r_last = hidden_states[:, cuts[-2]:cuts[-1]]
            norm_in.append(mod_last(self.norm1(r_last), scale_msa, shift_msa))

          attn_pkg = self.attn.processor(
              self.attn, norm_in, rotary_emb=rotary_emb, attention_mask=attention_mask)
          _is_lazy = isinstance(attn_pkg, tuple) and len(attn_pkg) == 8 and attn_pkg[0] == "qslab_lazy"
          assert _is_lazy, "DT_TT_FSDP=1 requires DT_QSLAB_INTERLEAVE=1"

          _sp = [1] * _world_int
          Wo_full = Wp_full = Wfo_full = None
          a2a_reqs = [None] * _k_slabs
          out_slabs = [None] * _k_slabs

          def _finish_bulk(p):
            nonlocal Wo_full, Wp_full, Wfo_full
            if Wo_full is None:
              Wo_full = _wait(Wo_req)
              Wp_full = _wait(Wp_req)
              Wfo_full = _wait(Wfo_req)
            L_loc = (cuts[p + 1] - cuts[p]) // _world_int
            oi_recv = _wait(a2a_reqs[p])
            oi_flat = oi_recv.permute(2, 0, 1, 3).reshape(1, L_loc, h_tot * 128)
            att_loc = oi_flat @ Wo_full
            h_loc_x = res_v(rs_loc[p], gate_msa, att_loc)
            n_loc = mod_v(self.norm2(h_loc_x), scale_mlp, shift_mlp)
            y = F_linear(n_loc, Wp_full)
            yr = y.view(1, L_loc, _world_int, 2, ffn_loc)
            mid = (yr[..., 0, :] * torch.nn.functional.silu(yr[..., 1, :])).reshape(1, L_loc, ffn_tot)
            ff_loc = mid @ Wfo_full
            out_slabs[p] = res_v(h_loc_x, gate_mlp, ff_loc)

          for idx in range(_k_slabs):
            oi = run_qslab_item_bhsd(attn_pkg, idx)
            L_i = cuts[idx + 1] - cuts[idx]
            if idx < _k_slabs - 1:
              L_loc = L_i // _world_int
              oi_send = oi.view(h_loc, _world_int, L_loc, 128).permute(1, 0, 2, 3).contiguous()
              a2a_reqs[idx] = _a2a_fn(oi_send, _sp, _sp, group_name)
              if idx >= 1:
                _finish_bulk(idx - 1)
            else:
              pad_r = (-L_i) % _world_int
              L_p = L_i + pad_r
              L_loc = L_p // _world_int
              oi_p = torch.nn.functional.pad(oi, (0, 0, 0, pad_r)) if pad_r else oi
              oi_send = oi_p.view(h_loc, _world_int, L_loc, 128).permute(1, 0, 2, 3).contiguous()
              a2a_reqs[idx] = _a2a_fn(oi_send, _sp, _sp, group_name)
              if idx >= 1:
                _finish_bulk(idx - 1)
              if Wo_full is None:
                Wo_full = _wait(Wo_req)
                Wp_full = _wait(Wp_req)
                Wfo_full = _wait(Wfo_req)
              oi_recv = _wait(a2a_reqs[idx])
              oi_flat = oi_recv.permute(2, 0, 1, 3).reshape(1, L_loc, h_tot * 128)
              att_loc = oi_flat @ Wo_full
              att_full = _ag_wait(att_loc.squeeze(0), _world_int, group_name).unsqueeze(0)[:, :L_i]
              h_last = res_last(r_last, gate_msa, att_full)
              n_last = mod_last(self.norm2(h_last), scale_mlp, shift_mlp)
              n_p = torch.nn.functional.pad(n_last, (0, 0, 0, pad_r)) if pad_r else n_last
              n_loc = n_p.view(1, _world_int, L_loc, -1).index_select(1, _rank_buf).squeeze(1)
              y = F_linear(n_loc, Wp_full)
              yr = y.view(1, L_loc, _world_int, 2, ffn_loc)
              mid = (yr[..., 0, :] * torch.nn.functional.silu(yr[..., 1, :])).reshape(1, L_loc, ffn_tot)
              ff_loc = mid @ Wfo_full
              ff_full = _ag_wait(ff_loc.squeeze(0), _world_int, group_name).unsqueeze(0)[:, :L_i]
              out_slabs[idx] = res_last(h_last, gate_mlp, ff_full)
          return ("fsdp_slabs", out_slabs)

        _carry = os.environ.get("DT_SLAB_CARRY") == "1"
        if _carry:
          rs = hidden_states if _is_slab_in else [hidden_states[:, cuts[i]:cuts[i + 1]] for i in range(_k_slabs)]
          norm_in = [
              mod_last(self.norm1(rs[i]), scale_msa, shift_msa) if i == _k_slabs - 1
              else mod_v(self.norm1(rs[i]), scale_msa, shift_msa)
              for i in range(_k_slabs)
          ]
          attn_out = self.attn.processor(self.attn, norm_in, rotary_emb=rotary_emb, attention_mask=attention_mask)
        else:
          h_full = torch.cat(hidden_states, dim=1) if _is_slab_in else hidden_states
          norm_in = mod(self.norm1(h_full), scale_msa, shift_msa)
          attn_out = self.attn(norm_in, rotary_emb, attention_mask)
          rs = [h_full[:, cuts[i]:cuts[i + 1]] for i in range(_k_slabs)]
        _is_lazy = isinstance(attn_out, tuple) and len(attn_out) == 8 and attn_out[0] == "qslab_lazy"
        if _is_lazy or os.environ.get("DT_QSLAB_INTERLEAVE") == "1":
          ar1s, hs, ar2s = [None] * _k_slabs, [None] * _k_slabs, [None] * _k_slabs
          def _run_ffn(p):
            up = torch.ops._c10d_functional.wait_tensor(ar1s[p])
            last_p = (p == _k_slabs - 1)
            hp = res_last(rs[p], gate_msa, up) if last_p else res_v(rs[p], gate_msa, up)
            hs[p] = hp
            np_ = mod_last(self.norm2(hp), scale_mlp, shift_mlp) if last_p else mod_v(self.norm2(hp), scale_mlp, shift_mlp)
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
            last = (idx == _k_slabs - 1)
            outs.append(res_last(hs[idx], gate_mlp, f) if last else res_v(hs[idx], gate_mlp, f))
          return outs if _carry else torch.cat(outs, dim=1)
        ar1s = []
        for idx in range(_k_slabs):
          _a = attn_out[idx] if isinstance(attn_out, list) else attn_out[:, cuts[idx]:cuts[idx + 1]]
          u = _lin_local(to_out_lin, _a)
          ar1s.append(torch.ops._c10d_functional.all_reduce(u, "sum", group_name))
        hs, ar2s = [], []
        for idx in range(_k_slabs):
          u = torch.ops._c10d_functional.wait_tensor(ar1s[idx])
          last = idx == _k_slabs - 1
          h = res_last(rs[idx], gate_msa, u) if last else res_v(rs[idx], gate_msa, u)
          hs.append(h)
          n = mod_last(self.norm2(h), scale_mlp, shift_mlp) if last else mod_v(self.norm2(h), scale_mlp, shift_mlp)
          f = _lin_local(ff_out_lin, ff_in_act(n))
          ar2s.append(torch.ops._c10d_functional.all_reduce(f, "sum", group_name))
        outs = []
        for idx in range(_k_slabs):
          f = torch.ops._c10d_functional.wait_tensor(ar2s[idx])
          last = idx == _k_slabs - 1
          outs.append(res_last(hs[idx], gate_mlp, f) if last else res_v(hs[idx], gate_mlp, f))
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
      n_fix += 1
  from diffusers_tpu.backends.aot_dit import AotBlocks
  AotBlocks.KEY_EXTRA.append(lambda: ("bulkV", BULK["V"]))
  pipe_msg = " (+ 2-slab post-attn pipe)" if os.environ.get("DT_POST_ATTN_PIPE") == "1" else ""
  verbose(f"  [text-bucket] video run broadcast in {n_fix} blocks{pipe_msg}", flush=True)


def install(transformer, n: int, verbose=print) -> bool:
  if n <= 0:
    return False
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
       audio_indices, encoder_hidden_states, n_bulk) = _LAYOUT["val"]
    else:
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

      extra = -(-n_txt // n) * n - n_txt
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
      position_ids, token_tags, timestep_indices = (
          position_ids.to(dev), token_tags.to(dev), timestep_indices.to(dev))
      text_indices, video_indices, audio_indices = (
          text_indices.to(dev), video_indices.to(dev), audio_indices.to(dev))
      _LAYOUT["key"], _LAYOUT["src"] = key, src   # `src` keeps the ids from being reused
      _LAYOUT["val"] = (position_ids, token_tags, timestep_indices, text_indices,
                        video_indices, audio_indices, encoder_hidden_states, n_bulk)
    try:
      from diffusers_tpu.backends import sparse_attn_tt as _sp
      lay = _sp.STATE.get("layout")
      if lay is not None and lay[0] != "tail":
        _sp.STATE["layout"] = ("tail", n_bulk, lay[1], lay[2])
    except Exception:  # noqa: BLE001
      pass
    BULK["V"] = n_bulk if n_bulk >= _MIN_BULK * seq else 0
    from diffusers_tpu.backends import ours_splash_tt as _ost
    _ost.QSLAB_V = BULK["V"]
    if not BULK.get("said"):
      BULK["said"] = True
      verbose(f"  [text-bucket] video run {n_bulk} of {seq} rows "
              f"({100 * n_bulk / seq:.1f}%): "
              f"{'broadcast' if BULK['V'] else 'per-row gather'}", flush=True)
    kv = torch.tensor([seq], dtype=torch.int32, device=dev)
    sequence_length = position_ids.shape[0]

    rotary_emb = self.rope(position_ids)
    video_embeds = self.proj_in(hidden_states.to(get_parameter_dtype(self.proj_in)))
    audio_embeds = self.audio_proj_in(audio_hidden_states.to(get_parameter_dtype(self.audio_proj_in)))
    text_embeds = self.context_embedder(
        encoder_hidden_states.to(get_parameter_dtype(self.context_embedder)))
    EAGER_KV["n"] = n_txt
    try:
      text_embeds = self.token_refiner(text_embeds)
    finally:
      EAGER_KV["n"] = None
    x = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
    x = x.index_copy(1, text_indices, text_embeds)
    x = x.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
    x = x.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))
    temb = self.time_proj(timestep)
    temb = self.time_embedder(temb.to(get_parameter_dtype(self.time_embedder)))
    adaln_indices = timestep_indices * h3.MINIMAX_H3_MODALITY_NUM + token_tags
    for block in self.transformer_blocks:
      x = block(x, temb, adaln_indices, rotary_emb, attention_mask=kv)
    x = self.norm_out(x, temb, timestep_indices).to(get_parameter_dtype(self.proj_out))
    video_output = self.proj_out(x).index_select(1, video_indices)
    audio_output = self.audio_proj_out(x).index_select(1, audio_indices)
    if not return_dict:
      return (video_output, audio_output)
    return h3.MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)

  cls.forward = forward
  verbose(f"  [text-bucket] text rows padded to a multiple of {n}, masked by "
          f"true length at run time", flush=True)
  return True
