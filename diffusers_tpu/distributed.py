"""Multi-host Cloud TPU (e.g. v7x-16 / 2x2x2) helpers for JAX & torchax.

Zero-overhead no-ops on single-host slices (v7x-8, v6e-8, CPU) while making
multi-host JAX pipelines (2+ hosts, 16+ logical TensorCores) work seamlessly:

1. ``init_jax_distributed()``: idempotently initializes ``jax.distributed``
   whenever GKE / Cloud TPU multi-host env vars (``TPU_WORKER_HOSTNAMES`` with
   >=2 hosts or ``JAX_COORDINATOR_ADDRESS`` + ``TPU_WORKER_ID``) are present.
2. ``make_2d_host_mesh(dp_size, axis_names)``: constructs a topology-aware 2D
   ``Mesh`` on multi-host slices where ``dp`` spans hosts along direct 1-hop
   inter-host ICI links and the inner axis (``sp``/``cp``/``tp``/``ep``) stays
   100% intra-host (zero cross-host collectives inside transformer layers).
3. ``make_global_array(arr, sharding)`` / ``device_put_global(tree, sharding)``:
   replaces single-host ``jax.device_put(np_arr, NamedSharding(...))`` (which
   raises on non-addressable remote devices in multi-host JAX) using
   ``jax.make_array_from_callback`` so each host only transfers its own local
   shards to local HBM.
4. ``to_host_numpy(arr)``: gathers any sharded global ``jax.Array`` to host
   NumPy safely across all processes via an ICI ``NamedSharding(mesh, P())``
   all-gather (no replicated-axis duplication bugs).
5. ``is_main_process()`` & ``sync_global_devices()``: rank-0 file-save guard
   and cross-host barrier.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Sequence

import numpy as np

_JAX_DIST_INITIALIZED = False


def _parse_worker_hostnames() -> list[str]:
    raw = os.environ.get("TPU_WORKER_HOSTNAMES", "").strip()
    if not raw:
        return []
    return [h.strip() for h in raw.split(",") if h.strip()]


def is_multihost_env() -> bool:
    """Return True if process environment indicates a multi-host TPU slice."""
    hostnames = _parse_worker_hostnames()
    if len(hostnames) > 1:
        return True
    num_workers = int(os.environ.get("NUM_WORKERS", "1") or "1")
    if num_workers > 1:
        return True
    if os.environ.get("JAX_COORDINATOR_ADDRESS") and os.environ.get("TPU_WORKER_ID") is not None:
        return len(hostnames) != 1
    return False


def init_jax_distributed(
    coordinator_address: str | None = None,
    num_processes: int | None = None,
    process_id: int | None = None,
) -> bool:
    """Idempotently initialize ``jax.distributed`` on multi-host TPU slices.

    Returns True if multi-host distributed mode is active (``process_count > 1``),
    False on single-host runs. Safe to call multiple times or before any JAX
    device access.
    """
    global _JAX_DIST_INITIALIZED
    import jax

    if _JAX_DIST_INITIALIZED:
        return jax.process_count() > 1

    if not is_multihost_env() and num_processes is None:
        _JAX_DIST_INITIALIZED = True
        return jax.process_count() > 1

    # Already initialized externally?
    try:
        from jax._src import distributed as _jax_dist

        if getattr(_jax_dist.global_state, "client", None) is not None:
            _JAX_DIST_INITIALIZED = True
            return jax.process_count() > 1
    except Exception:
        pass

    hostnames = _parse_worker_hostnames()
    if num_processes is None:
        if len(hostnames) > 1:
            num_processes = len(hostnames)
        elif os.environ.get("NUM_WORKERS"):
            num_processes = int(os.environ["NUM_WORKERS"])

    if process_id is None:
        for key in ("TPU_WORKER_ID", "JAX_PROCESS_ID", "JOB_COMPLETION_INDEX"):
            if os.environ.get(key) is not None and os.environ[key] != "":
                process_id = int(os.environ[key])
                break

    if coordinator_address is None:
        coordinator_address = os.environ.get("JAX_COORDINATOR_ADDRESS") or os.environ.get(
            "MEGASCALE_COORDINATOR_ADDRESS"
        )
        if not coordinator_address and len(hostnames) > 1:
            port = os.environ.get("JAX_COORDINATOR_PORT", "8476")
            coordinator_address = f"{hostnames[0]}:{port}"

    if num_processes is not None and num_processes > 1:
        kwargs: dict[str, Any] = {
            "num_processes": int(num_processes),
            "process_id": int(process_id or 0),
        }
        if coordinator_address:
            kwargs["coordinator_address"] = coordinator_address
        jax.distributed.initialize(**kwargs)
    else:
        jax.distributed.initialize()

    _JAX_DIST_INITIALIZED = True
    return jax.process_count() > 1


def is_main_process() -> bool:
    """Return True on process 0 (safe before or after JAX initialization)."""
    try:
        import jax

        return jax.process_index() == 0
    except Exception:
        return int(os.environ.get("TPU_WORKER_ID", "0") or "0") == 0


def sync_global_devices(name: str = "diffusers_tpu_sync") -> None:
    """Cross-host barrier on multi-host slices; no-op on single-host."""
    import jax

    if jax.process_count() > 1:
        from jax.experimental import multihost_utils

        multihost_utils.sync_global_devices(name)


def local_hbm_gib() -> float:
    """Return per-core HBM limit (GiB) from a local addressable device.

    ALWAYS use ``jax.local_devices()[0]`` rather than ``jax.devices()[0]``:
    on multi-host slices ``jax.devices()[0]`` lives on Host 0, so calling
    ``.memory_stats()`` on Host 1 raises and can silently diverge host-0 vs
    host-1 config flags (e.g. ``resident`` / ``cfg_parallel``).
    """
    try:
        import jax

        stats = jax.local_devices()[0].memory_stats() or {}
        return float(stats.get("bytes_limit", 0)) / (1024.0**3)
    except Exception:
        return 0.0


def local_peak_hbm_gib() -> float:
    """Return max peak HBM (GiB) across this host's local addressable devices."""
    try:
        import jax

        peaks = [
            float((d.memory_stats() or {}).get("peak_bytes_in_use", 0)) / (1024.0**3)
            for d in jax.local_devices()
        ]
        return max(peaks) if peaks else 0.0
    except Exception:
        return 0.0


def is_high_hbm(threshold_gib: float = 80.0) -> bool:
    """Return True when per-core HBM exceeds ``threshold_gib`` (v7x=96 GiB)."""
    return local_hbm_gib() > threshold_gib


def _intra_host_sort_key(dev: Any, host_axis: int | None) -> tuple[Any, ...]:
    coords = getattr(dev, "coords", None)
    core = getattr(dev, "core_on_chip", 0)
    if coords is not None:
        c = tuple(int(v) for v in coords)
        if host_axis is not None and 0 <= host_axis < len(c):
            intra = tuple(v for i, v in enumerate(c) if i != host_axis)
        else:
            intra = c
        # Gray-code-friendly 2x2 ring order when intra has 2 binary coords:
        # (0,0) -> (0,1) -> (1,1) -> (1,0) keeps every adjacent chip 1 hop apart.
        if len(intra) == 2 and intra[0] in (0, 1) and intra[1] in (0, 1):
            ring_pos = {(0, 0): 0, (0, 1): 1, (1, 1): 2, (1, 0): 3}[intra]
            return (ring_pos, int(core), int(dev.id))
        return (*intra, int(core), int(dev.id))
    return (int(core), int(dev.id))


def _detect_host_axis(by_proc: dict[int, list[Any]]) -> int | None:
    """Detect which physical torus coordinate axis separates hosts (e.g. z on 2x2x2)."""
    procs = sorted(by_proc.keys())
    if len(procs) < 2:
        return None
    sample0 = getattr(by_proc[procs[0]][0], "coords", None)
    if sample0 is None:
        return None
    ndim = len(sample0)
    for ax in range(ndim):
        per_proc_vals = [
            {int(getattr(d, "coords")[ax]) for d in by_proc[p]}
            for p in procs
        ]
        # Axis separates hosts if each host has disjoint values along this axis.
        union = set().union(*per_proc_vals)
        if sum(len(s) for s in per_proc_vals) == len(union) and len(union) >= len(procs):
            return ax
    return None


def make_2d_host_mesh(
    dp_size: int,
    axis_names: tuple[str, str] = ("dp", "sp"),
    devices: Sequence[Any] | None = None,
):
    """Build a 2D ``jax.sharding.Mesh`` that keeps ``axis_names[1]`` intra-host.

    On a 2-host TPU v7x-16 (``2x2x2``, 16 cores = 2 hosts x 8 local cores):
    - ``dp_size=2`` -> shape ``(2, 8)``: Host 0 = ``dp=0``, Host 1 = ``dp=1``;
      each host's 8 cores form a 100% intra-host ``2x2`` ICI ring along axis 1,
      and ``host0[k] <-> host1[k]`` sit directly opposite each other across the
      1-hop Z-axis ICI link for minimal CFG all-gather latency.
    - ``dp_size=4`` -> shape ``(4, 4)``: ``dp in {0,1}`` on Host 0, ``dp in {2,3}``
      on Host 1; every ``axis_names[1]`` group of 4 cores stays 100% intra-host.
    - ``dp_size=1`` -> shape ``(1, 16)``: full 3D ``2x2x2`` ICI torus via
      ``mesh_utils.create_device_mesh``.
    """
    import jax
    from jax.experimental import mesh_utils
    from jax.sharding import Mesh

    devs = list(jax.devices() if devices is None else devices)
    n_dev = len(devs)
    if dp_size <= 0 or n_dev % dp_size != 0:
        raise ValueError(f"dp_size={dp_size} must divide total device count {n_dev}")
    inner_size = n_dev // dp_size

    by_proc: dict[int, list[Any]] = defaultdict(list)
    for d in devs:
        by_proc[int(getattr(d, "process_index", 0))].append(d)
    n_procs = len(by_proc)

    if n_procs > 1 and dp_size >= n_procs and dp_size % n_procs == 0:
        host_axis = _detect_host_axis(by_proc)
        ordered: list[Any] = []
        for p in sorted(by_proc.keys()):
            proc_devs = sorted(by_proc[p], key=lambda d: _intra_host_sort_key(d, host_axis))
            ordered.extend(proc_devs)
        dev_arr = np.asarray(ordered, dtype=object).reshape(dp_size, inner_size)
        return Mesh(dev_arr, axis_names=axis_names)

    try:
        dev_arr = mesh_utils.create_device_mesh((dp_size, inner_size), devices=devs)
    except Exception:
        dev_arr = np.asarray(devs, dtype=object).reshape(dp_size, inner_size)
    return Mesh(dev_arr, axis_names=axis_names)


def _to_numpy_preserve_dtype(arr: Any) -> np.ndarray:
    """Convert NumPy / JAX / PyTorch tensor to host NumPy preserving bf16/fp8."""
    if isinstance(arr, np.ndarray):
        return arr
    # Handle PyTorch tensors (including torch.bfloat16 which numpy() rejects).
    cls_mod = type(arr).__module__
    if cls_mod.startswith("torch"):
        t = arr.detach().cpu()
        if str(t.dtype) == "torch.bfloat16":
            import ml_dtypes

            return t.view(getattr(__import__("torch"), "uint16")).numpy().view(ml_dtypes.bfloat16)
        if "float8_e4m3fn" in str(t.dtype):
            import ml_dtypes

            return t.view(getattr(__import__("torch"), "uint8")).numpy().view(ml_dtypes.float8_e4m3fn)
        return t.numpy()
    return np.asarray(arr)


_RESHARD_CACHE: dict[tuple[Any, Any], Any] = {}


def _reshard_on_device(arr: Any, out_sharding: Any):
    """On-device ICI reshard for multi-host global arrays (explicit in_shardings).

    Passing ``in_shardings=arr.sharding`` prevents XLA SPMD from propagating
    ``out_sharding`` backward onto the input parameter, which would otherwise
    trigger host-side resharding and crash on non-fully-addressable arrays with
    ``NotImplementedError: Cannot reshard an input that is not fully addressable``.
    """
    import jax

    in_sh = arr.sharding
    key = (in_sh, out_sharding)
    fn = _RESHARD_CACHE.get(key)
    if fn is None:
        fn = jax.jit(lambda x: x, in_shardings=in_sh, out_shardings=out_sharding)
        _RESHARD_CACHE[key] = fn
    return fn(arr)


def make_global_array(arr: Any, sharding: Any):
    """Put a host array (or reshard an existing global ``jax.Array``) safely on multi-host.

    On single-host slices this delegates directly to ``jax.device_put``.
    On multi-host slices:
    - If ``arr`` is already a global ``jax.Array`` on the same device set,
      returns it unchanged when sharding is equivalent or reshards on-device
      via ``_reshard_on_device`` (explicit ``in_shardings`` + ``out_shardings``).
    - Otherwise builds a global ``jax.Array`` via ``jax.make_array_from_callback``
      so each host only transfers its own local shards into local TPU HBM.
    """
    import jax

    if jax.process_count() == 1:
        if isinstance(arr, jax.Array):
            return jax.device_put(arr, sharding)
        return jax.device_put(_to_numpy_preserve_dtype(arr), sharding)

    if isinstance(arr, jax.Array):
        try:
            if arr.sharding.is_equivalent_to(sharding, arr.ndim):
                return arr
        except Exception:
            if arr.sharding == sharding:
                return arr
        if arr.sharding.device_set == sharding.device_set:
            return _reshard_on_device(arr, sharding)
        if not arr.is_fully_addressable:
            np_arr = to_host_numpy(arr)
        else:
            np_arr = _to_numpy_preserve_dtype(arr)
    else:
        np_arr = _to_numpy_preserve_dtype(arr)

    return jax.make_array_from_callback(
        np_arr.shape,
        sharding,
        lambda idx: np_arr[idx],
    )


def device_put_global(tree: Any, sharding: Any):
    """PyTree version of ``make_global_array`` (drop-in for ``jax.device_put``)."""
    import jax

    if jax.process_count() == 1:
        return jax.device_put(tree, sharding)
    if isinstance(sharding, (dict, list, tuple)):
        return jax.tree_util.tree_map(make_global_array, tree, sharding)
    return jax.tree_util.tree_map(lambda leaf: make_global_array(leaf, sharding), tree)


def to_host_numpy(arr: Any) -> np.ndarray:
    """Safely bring a (possibly multi-host sharded) ``jax.Array`` to host NumPy.

    Fast-paths fully-replicated arrays via ``arr.addressable_data(0)`` (zero
    ICI/compile overhead) and gathers sharded multi-host arrays on-device via
    ``_reshard_on_device(..., NamedSharding(mesh, P()))`` first.
    """
    import jax
    from jax.sharding import NamedSharding, PartitionSpec

    if not isinstance(arr, jax.Array):
        return _to_numpy_preserve_dtype(arr)
    if jax.process_count() == 1 or arr.is_fully_addressable:
        return np.asarray(arr)
    if getattr(arr, "is_fully_replicated", False):
        return np.asarray(arr.addressable_data(0))
    if isinstance(arr.sharding, NamedSharding):
        rep = NamedSharding(arr.sharding.mesh, PartitionSpec())
        arr = _reshard_on_device(arr, rep)
        return np.asarray(arr.addressable_data(0))
    from jax.experimental import multihost_utils

    return np.asarray(multihost_utils.process_allgather(arr, tiled=True))


def torch_to_local_cpu_xla(obj: Any, env: Any):
    """Wrap CPU PyTorch tensors (or dicts/lists/tuples thereof) as ``torchax``
    tensors on THIS host's local CPU device.

    Avoids ``env.to_xla`` placing weights onto ``jax.devices()[0]`` (which is
    non-addressable on Host 1 during multi-host startup) before ``_shard``
    distributes them onto the global TPU mesh.
    """
    import jax

    if jax.process_count() == 1:
        with jax.default_device(jax.devices("cpu")[0]):
            return env.to_xla(obj)

    cpu_dev = jax.local_devices(backend="cpu")[0]

    def _one(x: Any):
        if hasattr(x, "apply_jax_"):
            return x
        if type(x).__module__.startswith("torch"):
            np_arr = _to_numpy_preserve_dtype(x)
            return env.j2t_iso(jax.device_put(np_arr, cpu_dev))
        return x

    if isinstance(obj, dict):
        return {k: _one(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_one(v) for v in obj)
    return _one(obj)
