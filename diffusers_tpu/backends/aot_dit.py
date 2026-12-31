"""AOT-compile the DiT's blocks on torch_tpu, one artifact for all fifty.

The key point: pass the module as an argument, do not close over it.

    def flat_forward(module, *args):
        return module(*args)

    with torch.no_grad():
        compiled = torch.compile(flat_forward, backend="tpu",
                                 fullgraph=True, dynamic=False)
        art = compiled.aot_compile(((block_0, *args), {}))
    # and then, for every one of the fifty blocks:
    compiled(block_i, *args)

Dynamo lifts each module's parameters into the graph's arguments, so:

* One artifact serves all fifty blocks (bit-exact across blocks).
* It composes with host-side weight streaming: weights are arguments,
  not constants baked into the program, so a block can be moved to the
  chip right before its call. Compiling the whole transformer as one
  graph would instead need all weights resident (32.6 GiB per rank
  against a 31.25 GiB chip).

Parameters must have `requires_grad=False` (`.eval()` does not clear it):
otherwise aot_autograd takes the autograd path, torch_tpu never attaches
`.serialize`, and PyTorch rejects the result with "does not implement
SerializableCallable".
"""

from __future__ import annotations

import os
import time

import torch


def _use_artifact():
  """Whether to call the `aot_compile` artifact directly. Never, now: every
  program gets its own function object (`_fresh_function`), so the
  `torch.compile` wrapper serves dense and sparse programs alike, and the
  artifact's AOTAutograd key holds a per-process uuid that a later process
  would never find in the cache."""
  return False


def _fresh_function(fn, tag):
  """A copy of `fn` with its own code object (same globals and closure)."""
  import types
  code = fn.__code__.replace(co_name=f"{fn.__code__.co_name}_p{tag}")
  new = types.FunctionType(code, fn.__globals__, fn.__name__, fn.__defaults__,
                           fn.__closure__)
  new.__kwdefaults__ = fn.__kwdefaults__
  new.__dict__.update({k: v for k, v in fn.__dict__.items() if k != "__wrapped__"})
  return new


def _flat_forward(module, *args, **kwargs):
  """The module is the first argument so its parameters get lifted.

  Calls `type(module).forward(module, ...)` rather than `module(...)`:

  * `module(...)` runs forward hooks via `_call_impl`; the offload
    manager's hooks are plain Python (e.g. `time.perf_counter`) that
    Dynamo cannot trace.
  * `install()` replaces each block's `forward`, so `module(...)` would
    recurse into this function.

  Hooks thus stay in Python outside the graph; only the block's
  arithmetic is compiled.
  """
  # Read the class's forward off the instance (stored by `AotBlocks`): Dynamo
  # refuses `type(module).forward` for classes diffusers marks allow-in-graph.
  fwd = module.__dict__.get("_aot_fwd") or type(module).forward
  return fwd(module, *args, **kwargs)


def _flat_group(modules, hidden_states, *rest, **kwargs):
  """Chain a group of blocks into a single graph.

  Uses `type(m).forward` like `_flat_forward`, so hooks stay in Python.
  Saves a program launch per layer and keeps intermediates on chip.
  When `DT_XBLK_OVERLAP=1` and `DT_POST_ATTN_PIPE=1` (and `DT_TT_FSDP!=1`),
  chains the final slab's deferred collective(s) across consecutive blocks.
  """
  # Precomputed AdaLN `(G, 6, 3*N_t, D)` passed as `rest[0]`: slice per block.
  _has_grp_mods = (
      len(rest) >= 1
      and isinstance(rest[0], torch.Tensor)
      and rest[0].ndim == 4
      and rest[0].shape[0] == len(modules)
      and rest[0].shape[1] == 6
  )
  if (os.environ.get("DT_XBLK_OVERLAP") == "1"
      and os.environ.get("DT_POST_ATTN_PIPE") == "1"
      and os.environ.get("DT_TT_FSDP") != "1"
      and len(modules) > 1
      and modules[0].__dict__.get("_aot_fwd_xblk") is not None):
    pending = None
    n = len(modules)
    for idx, m in enumerate(modules):
      fwd_xblk = m.__dict__["_aot_fwd_xblk"]
      _r = (rest[0][idx], *rest[1:]) if _has_grp_mods else rest
      res = fwd_xblk(m, hidden_states, *_r, pending_xblk=pending,
                     defer_tail=(idx < n - 1), **kwargs)
      if isinstance(res, tuple):
        pending = res
      else:
        hidden_states = res
        pending = None
    return hidden_states
  _in_was_fsdp = (
      isinstance(hidden_states, tuple)
      and len(hidden_states) > 0
      and all(isinstance(t, torch.Tensor) for t in hidden_states)
  )
  _orig_seq = hidden_states.shape[1] if isinstance(hidden_states, torch.Tensor) else None
  _first_fwd = modules[0].__dict__.get("_aot_fwd") or type(modules[0]).forward
  _xblk_h1 = (
      _in_was_fsdp
      and len(modules) > 1
      and os.environ.get("DT_TT_FSDP") == "1"
      and os.environ.get("DT_TT_XBLK_H1_PREFETCH", "0") == "1"
      and getattr(_first_fwd, "_supports_xblk_h1", False)
  )
  _prefetched_h1 = None
  for idx, m in enumerate(modules):
    fwd = m.__dict__.get("_aot_fwd") or type(m).forward
    _r = (rest[0][idx], *rest[1:]) if _has_grp_mods else rest
    if _xblk_h1:
      _next_m = modules[idx + 1] if idx + 1 < len(modules) else None
      _next_t = (
          rest[0][idx + 1] if (_next_m is not None and _has_grp_mods)
          else (rest[0] if (_next_m is not None and len(rest) >= 1) else None)
      )
      res = fwd(
          m, hidden_states, *_r,
          _prefetched_h1=_prefetched_h1,
          _next_blk=_next_m,
          _next_temb=_next_t,
          **kwargs,
      )
      if isinstance(res, tuple) and len(res) == 2 and res[0] == "fsdp_prefetch":
        hidden_states, _prefetched_h1 = res[1]
      else:
        hidden_states = res
        _prefetched_h1 = None
    else:
      hidden_states = fwd(m, hidden_states, *_r, **kwargs)
  if (isinstance(hidden_states, tuple)
      and len(hidden_states) > 0
      and all(isinstance(t, torch.Tensor) for t in hidden_states)):
    if not _in_was_fsdp:
      from diffusers_tpu.backends.tp_h3 import init_parallel as _ip
      from diffusers_tpu.backends.tt_common import all_gather_wait as _agw
      _gname = getattr(_ip, "group_name", None)
      _world = int(os.environ.get("WORLD_SIZE", "1"))
      _full = [_agw(s.squeeze(0), _world, _gname).unsqueeze(0) for s in hidden_states]
      hidden_states = torch.cat(_full, dim=1)
      if _orig_seq is not None and hidden_states.shape[1] > _orig_seq:
        hidden_states = hidden_states[:, :_orig_seq]
  elif (isinstance(hidden_states, tuple) and len(hidden_states) == 2
        and hidden_states[0] == "fsdp_slabs"):
    from diffusers_tpu.backends.tp_h3 import init_parallel as _ip
    from diffusers_tpu.backends.tt_common import all_gather_wait as _agw
    _slabs = hidden_states[1]
    _gname = getattr(_ip, "group_name", None)
    _world = int(os.environ.get("WORLD_SIZE", "1"))
    _full = [
        _agw(s.squeeze(0), _world, _gname).unsqueeze(0) for s in _slabs[:-1]
    ] + [_slabs[-1]]
    hidden_states = torch.cat(_full, dim=1)
  elif isinstance(hidden_states, list):
    hidden_states = torch.cat(hidden_states, dim=1)
  return hidden_states


_SALT = None


def _persist_salt():
  """What else decides the program besides the shape key: torch / torch_tpu /
  libtpu versions, chip type, world size, every `DT_*` setting, and the
  source of the modules that build the block graph. A change to any of them gives new file names instead of
  loading a stale program (the loaded function's guards check shapes, not
  code)."""
  global _SALT
  if _SALT is None:
    import hashlib
    import importlib
    import sys
    h = hashlib.sha1()
    h.update(torch.__version__.encode())
    tt = sys.modules.get("torch_tpu")
    h.update(str(getattr(tt, "__version__", "")).encode())
    # Chip generation and world size: a shared disk must not hand a v6e
    # program to a v7x host, or an 8-chip program to a 4-chip run.
    try:
      import importlib.metadata as md
      h.update(md.version("libtpu").encode())
    except Exception:  # noqa: BLE001
      pass
    try:
      h.update(str(torch.tpu.get_device_name(0)).encode())
    except Exception:  # noqa: BLE001
      pass
    h.update(os.environ.get("WORLD_SIZE", "1").encode())
    h.update(repr(sorted((k, v) for k, v in os.environ.items()
                         if k.startswith("DT_") and not k.startswith("DT_GCS_")
                         and k not in ("DT_AOT_PERSIST", "DT_VL_HOST_META", "DT_DIT_PRECOMPILE", "DT_DIT_PRECOMPILE_START", "DT_REF_CACHE", "DT_TEXT_CACHE", "DT_TEXT_GATHER"))).encode())
    for name in ("diffusers.models.transformers.transformer_minimax_h3",
                 "diffusers_tpu.backends.aot_dit",
                 "diffusers_tpu.backends.ours_splash_tt",
                 "diffusers_tpu.backends.segmented_mod_tt",
                 "diffusers_tpu.backends.text_bucket_tt",
                 "diffusers.models.transformers.transformer_minimax_h3_image",
                 "diffusers_tpu.backends.tp_h3",
                 "diffusers_tpu.backends.tt_common",
                 "diffusers_tpu.backends.fixed_tslots",
                 "diffusers_tpu.backends.sparse_attn_tt",
                 "diffusers_tpu.kernels.splash"):
      try:
        mod = sys.modules.get(name) or importlib.import_module(name)
        with open(mod.__file__, "rb") as f:
          h.update(f.read())
      except Exception:  # noqa: BLE001
        h.update(name.encode())
    # Compiler flags change the program too, and so may any backend module
    # (c770-c772: a DiT program saved in the morning gave different output
    # than a fresh compile under the same key; which change it missed is not
    # known). Hash every backend/kernel source and the flags, so editing
    # any of them recompiles instead of reusing a stale program.
    for var in ("XLA_FLAGS", "LIBTPU_INIT_ARGS"):
      h.update(f"{var}={os.environ.get(var, '')}".encode())
    import glob
    here = os.path.dirname(os.path.abspath(__file__))
    for path in sorted(glob.glob(os.path.join(here, "*.py"))
                       + glob.glob(os.path.join(here, "..", "kernels", "*.py"))
                       + glob.glob(os.path.join(here, "..", "models", "*", "torch_dit.py"))):
      with open(path, "rb") as f:
        h.update(f.read())
    _SALT = h.hexdigest()
  return _SALT


class AotBlocks:
  """Compiles one transformer block, then runs all of them through it.

  Installed by replacing each block's `forward`. The offload manager's
  hooks stay where they are: they stage a block's weights onto the
  chip before its forward runs, and this calls the compiled artifact
  with that block as an argument, so the weights arrive the same way
  they always did.
  """

  def __init__(self, blocks, *, dynamic: bool = False, group: int = 1,
               verbose=print):
    self._blocks = list(blocks)
    self._dynamic = dynamic
    #: Number of blocks compiled into one graph.
    #:
    #: With one block per program, ~16% of the denoise window is idle
    #: program-launch overhead (~25 ms per launch, 50 layers x 19 steps),
    #: and each block's trailing all-reduce is fully exposed. Grouping
    #: reduces both launches and sync points.
    self._group = max(1, int(group))
    self._manager = None
    self._say = verbose
    self._art = None
    self._compiled = None
    self._key = None
    self._cache: dict = {}
    self._originals = [b.forward for b in self._blocks]
    for b in self._blocks:
      b.__dict__["_aot_fwd"] = type(b).forward

  @staticmethod
  def _shape_key(args, kwargs):
    # Recurse into tuples and lists: H3's block takes `rotary_emb` as a
    # tuple of two tensors, which must not end up in the key as tensors.
    def one(a):
      if isinstance(a, torch.Tensor):
        return ("t", tuple(a.shape), str(a.dtype))
      if isinstance(a, (tuple, list)):
        return ("seq", tuple(one(x) for x in a))
      if isinstance(a, dict):
        return ("map", tuple((k, one(v)) for k, v in sorted(a.items())))
      return ("v", repr(a))
    return (tuple(one(a) for a in args),
            tuple((k, one(v)) for k, v in sorted(kwargs.items())))

  #: Callbacks `(args, kwargs)` run before each compile.
  #
  #: Some rewrites need runtime values as Python constants (e.g. segmented
  #: modulation derives its runs from `adaln_indices`), which cannot be
  #: computed during tracing.
  PRE_TRACE: list = []

  #: Extra cache-key parts, each a zero-arg callable. Needed when inputs of
  #: the same shape map to different programs (e.g. dense vs sparse
  #: attention steps).
  KEY_EXTRA: list = []

  def _build(self, block, args, kwargs, persist_path=None):
    for fn in self.PRE_TRACE:
      fn(args, kwargs)
    begin = time.perf_counter()
    if persist_path and os.path.exists(persist_path):
      # `DT_AOT_PERSIST`: a program saved by an earlier process. The file
      # holds the whole program, PJRT executable included, so loading it
      # skips Dynamo, AOTAutograd and torch_tpu's own caches alike.
      try:
        with open(persist_path, "rb") as f:
          art = torch.compiler.load_compiled_function(f, f_globals=globals())
        self._say(f"  [aot] loaded saved program in {time.perf_counter() - begin:.1f}s"
                  f" ({os.path.basename(persist_path)})", flush=True)
        return None, art
      except Exception as exc:  # noqa: BLE001
        self._say(f"  [aot] saved program unusable, recompiling: "
                  f"{type(exc).__name__}: {' '.join(str(exc).split())[:200]}", flush=True)
    # Put the block's original `forward` back for the duration of the
    # compile. `install()` leaves a closure in the instance `__dict__`,
    # and `aot_compile` serialises its guards (`save=True`, hard-coded
    # in `aot_compile_fullgraph`) -- which walks the module, reaches
    # that closure, reaches the `AotBlocks` it captures, reaches the
    # compiled artifact already stored on it, and dies with "cannot
    # pickle 'torch._C._dynamo.guards.RootGuardManager' object".
    # Compiling against a pristine module avoids the cycle entirely.
    # When grouping, `block` is a tuple of modules; restore each one.
    members = block if isinstance(block, tuple) else (block,)
    installed = [(m, m.__dict__.pop("forward", None)) for m in members]
    try:
      with torch.no_grad():
        fn = _flat_group if isinstance(block, tuple) else _flat_forward
        # `DT_SPMD_SAFE=1`: compile the block's all-reduces into the same
        # graph as its compute. By default torch_tpu's `SplitCompiler`
        # splits the graph at every collective (to avoid deadlocks if ranks
        # fuse differently), leaving each all-reduce exposed (~11 ms each).
        # `spmd_safe` declares that every rank runs the same op sequence,
        # which holds for DiT blocks (no rank-dependent branches).
        if os.environ.get("DT_SPMD_SAFE") == "1":
          spmd_safe_fn = getattr(torch.tpu.distributed, "spmd_safe", None)
          if spmd_safe_fn is None:
            from torch_tpu._internal.distributed.spmd_util import (
                spmd_safe as spmd_safe_fn,
            )
          fn = spmd_safe_fn(fn)
          self._say("  [aot] spmd_safe: graph no longer split at all-reduce", flush=True)
        # One function object (own code object) per program: Dynamo keeps
        # its compiled frames per code object, so programs for the same
        # shapes (dense vs sparse steps) no longer share a frame cache and
        # the wrapper can serve lossy runs too, without `aot_compile`.
        fn = _fresh_function(fn, len(self._cache))
        compiled = torch.compile(fn, backend="tpu",
                                 fullgraph=True, dynamic=self._dynamic)
        # The artifact is called only to load a saved program; otherwise the
        # `torch.compile` wrapper compiles the same graph again on its first
        # call. And `aot_compile` never hits the AOTAutograd cache: the key
        # includes the backend id `__compiled_fn_<n>_<uuid4>`, new in every
        # process (c629), so every start recompiled each block twice
        # (8-chip Pika 480p/121: warm start 37.6 -> 19 s, cold 85 -> 63 s,
        # c630). A cache-loaded graph is not serializable, so `aot_compile`
        # cannot simply be given stable names (c631).
        art = (compiled.aot_compile(((block, *args), kwargs))
               if (_use_artifact() or persist_path) else None)
        if persist_path and art is not None and os.environ.get("RANK", "0") == "0":
          # One copy for all ranks: the per-rank files differ only in a few
          # bytes and any of them serves every rank (bit-identical, c680).
          try:
            art.save_compiled_function(persist_path)
            self._say(f"  [aot] saved program to {os.path.basename(persist_path)}", flush=True)
          except Exception as exc:  # noqa: BLE001
            self._say(f"  [aot] could not save program: {type(exc).__name__}: "
                      f"{' '.join(str(exc).split())[:200]}", flush=True)
    finally:
      for m, fn in installed:
        if fn is not None:
          m.__dict__["forward"] = fn
    # Log the shape key so distinct compiles can be told apart.
    self._say(f"  [aot] compiled one block in {time.perf_counter() - begin:.1f}s"
              f", artifact {type(art).__name__}, serializable="
              f"{hasattr(art, 'serialize')}, reused across {len(self._blocks)} layers",
              flush=True)
    self._say(f"  [aot] key={self._shape_key(args, kwargs)}", flush=True)
    return compiled, art

  def _run(self, block, args, kwargs, group: bool = False):
    if group and isinstance(block, tuple):
      _sm_sig = tuple(
          getattr(getattr(b, "attn", None), "_dt_static_m", None)
          for b in block
      )
      _gkey = (("g", len(block), _sm_sig) if any(x is not None for x in _sm_sig)
               else ("g", len(block)))
    elif group:
      _gkey = ("g",)
    else:
      _sm_val = getattr(getattr(block, "attn", None), "_dt_static_m", None)
      _gkey = (("sm", _sm_val),) if _sm_val is not None else ()
    key = (self._shape_key(args, kwargs) + _gkey
           + tuple(f() for f in self.KEY_EXTRA))
    # Cache one program per shape: the time embedding is (1, 2688) on step 1
    # and (2, 2688) afterwards, so a single-slot cache would recompile twice
    # per request (~26 s each when grouping 10 blocks).
    hit = self._cache.get(key)
    if hit is not None and key != self._key and self._art is None and hit[1] is None:
      # Without the artifact the wrapper traces lazily, and Dynamo guards on
      # the state PRE_TRACE sets (segmod's runs): restore it for this
      # program when the shape changes (twice a request), or a later call
      # retraces against the other program's state.
      for fn in self.PRE_TRACE:
        fn(args, kwargs)
    if hit is None:
      if self._cache:
        self._say(f"  [aot] new shape, compiling program #{len(self._cache) + 1}",
                  flush=True)
      hit = self._build(block, args, kwargs, persist_path=self._persist_path(key))
      self._cache[key] = hit
    self._compiled, self._art = hit
    self._key = key
    # The artifact is called directly (bypassing the `torch.compile`
    # wrapper) only when there is no wrapper or the program was loaded from
    # disk. Dense and sparse programs of the same shapes no longer collide in
    # the wrapper's frame cache: each program has its own function object.
    if self._art is not None and (_use_artifact() or self._compiled is None
                                  or os.environ.get("DT_AOT_PERSIST")):
      return self._art(block, *args, **kwargs)
    return self._compiled(block, *args, **kwargs)

  def _persist_path(self, key):
    """Where `DT_AOT_PERSIST=<dir>` keeps this program: one file shared by
    all ranks, written by rank 0. The name hashes the shape key, the group
    size and `_persist_salt()`."""
    root = os.environ.get("DT_AOT_PERSIST")
    if not root:
      return None
    import hashlib
    os.makedirs(root, exist_ok=True)
    tag = hashlib.sha1(repr((key, self._group, _persist_salt())).encode()).hexdigest()[:16]
    return os.path.join(root, f"prog_{tag}.bin")

  def set_manager(self, manager):
    """Set the offload manager. When grouping, we stage weights ourselves:
    non-leading blocks in a group never go through `_call_impl`, so their
    offload hooks do not fire."""
    self._manager = manager

  def _stage(self, idx_list, up: bool):
    m = self._manager
    if m is None:
      return
    for i in idx_list:
      (m.prefetch_layer if up else m.release_layer)(i)

  def _run_group(self, members, start, args, kwargs):
    idx = list(range(start, start + len(members)))
    self._stage(idx, True)
    try:
      return self._run(tuple(members), args, kwargs, group=True)
    finally:
      self._stage(idx, False)

  def install(self):
    if self._group > 1:
      n = self._group
      for start in range(0, len(self._blocks), n):
        members = self._blocks[start:start + n]
        head = members[0]

        def forward(*args, _m=members, _s=start, **kwargs):
          return self._run_group(_m, _s, args, kwargs)
        head.forward = forward
        for rest in members[1:]:
          # Other blocks in the group become identity; the leader computed them.
          def passthrough(*args, **kwargs):
            return args[0]
          rest.forward = passthrough
      for block in self._blocks:
        block.requires_grad_(False)
      self._say(f"  [aot] {n} blocks per graph, "
                f"{len(self._blocks)} layers -> "
                f"{-(-len(self._blocks) // n)} launches/step", flush=True)
      return self

    for block in self._blocks:
      def forward(*args, _b=block, **kwargs):
        return self._run(_b, args, kwargs)
      block.forward = forward
    for block in self._blocks:
      block.requires_grad_(False)
    return self

  def release(self):
    """Drop compiled artifacts so the next request recompiles.

    Works around program-allocation OOMs (`error_0101`) on a second 768p
    request. Dropping our references is not enough: `TpuBackend` keeps its
    own `_compiled_executables`, cleared by
    `torch_tpu._internal.compile.clear_cache()`. Recompiling one block takes
    ~7 s, negligible against a ~350 s request.
    """
    had = self._compiled is not None
    self._compiled = None
    self._art = None
    self._key = None
    self._cache.clear()
    try:
      from torch_tpu._internal import compile as tt_compile

      tt_compile.clear_cache()
      self._say("  [aot] also cleared TpuBackend's cached executables", flush=True)
    except Exception as exc:  # noqa: BLE001
      self._say(f"  [aot] clear_cache unavailable: {type(exc).__name__}",
                flush=True)
    return had

  def uninstall(self):
    for block, original in zip(self._blocks, self._originals):
      block.forward = original
