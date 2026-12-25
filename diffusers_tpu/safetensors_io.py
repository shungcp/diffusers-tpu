"""`safe_open` and streaming readers for local and `gs://` safetensors shards.

safetensors' own `safe_open` memory-maps the file, so a tensor arrives as
page faults: 4 KB at a time plus whatever the kernel reads ahead. On a disk
limited in operations per second rather than bytes, that is all the disk
does -- the Colab TPU runtime's disk (a loop device, read-ahead fixed at
128 KB and not settable from inside the container) read a checkpoint at
0.5 MB/s that way. Here every tensor is one `readinto` of its whole byte
range, and `keys()` lists tensors in file order, so a shard is read front to
back in a few large requests.

Same interface and same bytes as `safetensors.safe_open` for the parts this
repository uses (`keys`, `get_tensor`, and the context manager), for the
`np`, `pt` and `flax` frameworks. DT_SAFETENSORS_MMAP=1 restores the
memory-mapped reader for local files. For `gs://` URIs, `safe_open` issues
HTTP byte-range reads via `google-cloud-storage`, while `stream_tensors`
streams concurrently through `runai_model_streamer.SafetensorsStreamer`
(both optional and lazily imported only when a `gs://` URI is passed).
"""

import contextlib
import datetime
import functools
import glob
import io
import json
import mmap
import os
import shutil
import struct
import tempfile
import warnings

import numpy as np

from .hub import (GCS_INSTALL_HINT, _ensure_gcs_project, is_gcs, join_path,
                  local_rank_info, parse_gcs_uri, require_runai_gcs,
                  stage_metadata)

_DTYPES = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
    "U8": np.uint8, "BOOL": np.bool_,
}
_FRAMEWORKS = ("np", "numpy", "pt", "flax", "jax")


def _np_dtype(name):
  if name == "BF16":
    import ml_dtypes
    return np.dtype(ml_dtypes.bfloat16)
  if name in ("F8_E4M3", "F8_E5M2"):
    import ml_dtypes
    return np.dtype(ml_dtypes.float8_e4m3fn if name == "F8_E4M3"
                    else ml_dtypes.float8_e5m2)
  return np.dtype(_DTYPES[name])


def _check_framework(framework):
  if framework not in _FRAMEWORKS:
    raise ValueError(f"framework {framework!r} not supported")


def _read_exact(f, n, what):
  """Loop `readinto` until `n` bytes arrive (unbuffered FUSE reads can be short)."""
  arr = np.empty(n, np.uint8)
  view, got = memoryview(arr), 0
  while got < n:
    k = f.readinto(view[got:])
    if not k:
      raise IOError(f"short read for {what}: {got} of {n} bytes")
    got += k
  return arr


def _np_to_framework(arr, framework):
  if framework == "pt":
    import torch
    name = arr.dtype.name
    if name == "bfloat16":
      return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
    if name == "float8_e4m3fn":
      return torch.from_numpy(arr.view(np.uint8)).view(torch.float8_e4m3fn)
    if name == "float8_e5m2":
      return torch.from_numpy(arr.view(np.uint8)).view(torch.float8_e5m2)
    return torch.from_numpy(arr)
  if framework in ("flax", "jax"):
    import jax.numpy as jnp
    return jnp.asarray(arr)
  return arr


def _torch_to_framework(t, framework):
  if framework == "pt":
    return t
  import torch
  if t.dtype == torch.bfloat16:
    import ml_dtypes
    arr = t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
  elif t.dtype == torch.float8_e4m3fn:
    import ml_dtypes
    arr = t.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
  elif t.dtype == torch.float8_e5m2:
    import ml_dtypes
    arr = t.view(torch.uint8).numpy().view(ml_dtypes.float8_e5m2)
  else:
    arr = t.numpy()
  if framework in ("flax", "jax"):
    import jax.numpy as jnp
    return jnp.asarray(arr)
  return arr


@functools.lru_cache(maxsize=1)
def _gcs_client():
  try:
    from google.cloud import storage
  except ImportError as exc:
    raise ImportError(GCS_INSTALL_HINT) from exc
  anon = os.environ.get("RUNAI_STREAMER_GCS_USE_ANONYMOUS_CREDENTIALS", "")
  if anon.lower() in ("1", "true"):
    return storage.Client.create_anonymous_client()
  _ensure_gcs_project()
  sa = os.environ.get("RUNAI_STREAMER_GCS_CREDENTIAL_FILE")
  if sa:
    import importlib
    try:
      google_auth = importlib.import_module("google.auth")
    except ImportError as exc:
      raise ImportError(GCS_INSTALL_HINT) from exc
    creds, proj = google_auth.load_credentials_from_file(sa)
    env_proj = ((os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip()
                or (os.environ.get("GCLOUD_PROJECT") or "").strip())
    return storage.Client(credentials=creds, project=env_proj or proj or None)
  return storage.Client()


class _GcsRangeFile:
  """Minimal seekable binary reader backed by GCS byte-range GETs."""

  def __init__(self, uri, client=None):
    bucket, key = parse_gcs_uri(uri)
    if not key:
      raise ValueError(f"missing object name in GCS URI: {uri!r}")
    self._blob = (client or _gcs_client()).bucket(bucket).blob(key)
    self._pos = 0
    self.closed = False

  def seek(self, offset, whence=io.SEEK_SET):
    if whence == io.SEEK_SET:
      pos = offset
    elif whence == io.SEEK_CUR:
      pos = self._pos + offset
    elif whence == io.SEEK_END:
      if self._blob.size is None:
        self._blob.reload()
      pos = self._blob.size + offset
    else:
      raise ValueError(f"invalid whence: {whence!r}")
    if pos < 0:
      raise ValueError(f"negative seek position {pos}")
    self._pos = pos
    return pos

  def tell(self):
    return self._pos

  def _download(self, start, end=None):
    # google-cloud-storage `start` and `end` are both inclusive (HTTP Range).
    try:
      return self._blob.download_as_bytes(start=start, end=end)
    except Exception as exc:
      if getattr(exc, "code", None) == 416:
        return b""
      raise

  def readinto(self, buf):
    mv = memoryview(buf).cast("B")
    n = len(mv)
    if n == 0:
      return 0
    data = self._download(self._pos, self._pos + n - 1)
    k = len(data)
    if k > n:
      raise IOError(f"GCS range read returned {k} bytes, expected at most {n}")
    mv[:k] = data
    self._pos += k
    return k

  def read(self, n=-1):
    if n == 0:
      return b""
    end = None if n is None or n < 0 else self._pos + n - 1
    data = self._download(self._pos, end)
    self._pos += len(data)
    return data

  def close(self):
    self.closed = True


class _Reader:
  def __init__(self, path, framework):
    _check_framework(framework)
    self.framework = framework
    self._f = _GcsRangeFile(path) if is_gcs(path) else open(path, "rb", buffering=0)
    try:
      (n,) = struct.unpack("<Q", _read_exact(self._f, 8, "header length").tobytes())
      header = json.loads(_read_exact(self._f, n, "header").tobytes())
    except BaseException:
      self._f.close()
      raise
    header.pop("__metadata__", None)
    self._base = 8 + n
    self._meta = header
    self._order = sorted(header, key=lambda k: header[k]["data_offsets"][0])

  def keys(self):
    return list(self._order)

  def get_numpy(self, key):
    m = self._meta[key]
    start, stop = m["data_offsets"]
    self._f.seek(self._base + start)
    arr = _read_exact(self._f, stop - start, key)
    return arr.view(_np_dtype(m["dtype"])).reshape(m["shape"])

  def get_tensor(self, key):
    return _np_to_framework(self.get_numpy(key), self.framework)

  def close(self):
    self._f.close()

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.close()
    return False


def safe_open(path, framework="np", device="cpu"):
  if not is_gcs(path) and os.environ.get("DT_SAFETENSORS_MMAP") == "1":
    from safetensors import safe_open as _mmap_open
    return _mmap_open(path, framework=framework, device=device)
  return _Reader(path, framework)


def list_shards(folder):
  """Sorted `*.safetensors` paths directly inside `folder` (local or `gs://`)."""
  if is_gcs(folder):
    return sorted(require_runai_gcs().list_safetensors(folder.rstrip("/")))
  return sorted(glob.glob(os.path.join(folder, "*.safetensors")))


def _read_index_weight_map(meta_dir):
  """Return `weight_map` from `*.safetensors.index.json` in `meta_dir`, or None."""
  candidates = (
      os.path.join(meta_dir, "model.safetensors.index.json"),
      os.path.join(meta_dir, "diffusion_pytorch_model.safetensors.index.json"),
  )
  idx_path = next((p for p in candidates if os.path.isfile(p)), None)
  if idx_path is None:
    found = sorted(glob.glob(os.path.join(meta_dir, "*.safetensors.index.json")))
    idx_path = found[0] if found else None
  if idx_path is None:
    return None
  with open(idx_path) as f:
    wm = json.load(f).get("weight_map")
  return wm if isinstance(wm, dict) else None


def select_shards(folder, shards, keep):
  """Return `(needed_shards, tensor_names)` for keys matching `keep(key)`.

  Uses `*.safetensors.index.json` in `stage_metadata(folder)` when present so
  unneeded shards are never opened; falls back to scanning shard headers.
  """
  if folder is not None:
    try:
      meta_dir = stage_metadata(folder)
    except RuntimeError as exc:
      if "No files were downloaded" not in str(exc):
        raise
      meta_dir = None
    wm = _read_index_weight_map(meta_dir) if meta_dir is not None else None
    if wm is not None:
      names = [k for k in wm if keep(k)]
      needed = sorted({join_path(folder, wm[k]) for k in names})
      if set(needed).issubset(shards):
        return needed, names
  needed, names = [], []
  for shard in shards:
    with safe_open(shard, framework="np") as reader:
      hits = [k for k in reader.keys() if keep(k)]
    if hits:
      needed.append(shard)
      names.extend(hits)
  return needed, names


def stream_tensors(shards, framework="pt", tensor_names=None, owned=True):
  """Yield `(name, tensor)` across `shards` (local or `gs://`).

  For `gs://`, uses one `SafetensorsStreamer` on CPU. With `owned=True`
  (default), yielded tensors stay valid across iterations and worker threads;
  with `owned=False`, they view reused ring buffers and must be copied or
  dropped before advancing. An empty `tensor_names` yields nothing. Local
  shards are read sequentially via `safe_open`.
  """
  _check_framework(framework)
  if isinstance(tensor_names, str):
    raise ValueError("tensor_names must be a collection of names, not a single str")
  want = None if tensor_names is None else frozenset(tensor_names)
  shards = list(shards)
  if not shards or (want is not None and not want):
    return
  gcs_flags = [is_gcs(s) for s in shards]
  if any(gcs_flags):
    if not all(gcs_flags):
      raise ValueError("cannot mix gs:// and local shard paths in stream_tensors")
    mod = require_runai_gcs()
    with mod.SafetensorsStreamer() as streamer:
      streamer.stream_files(
          shards,
          device="cpu",
          is_distributed=False,
          tensor_names=want,
          owned=owned,
      )
      for name, tensor in streamer.get_tensors():
        out = _torch_to_framework(tensor, framework)
        del tensor
        yield name, out
        del out
    return
  for shard in shards:
    with safe_open(shard, framework=framework) as reader:
      for key in reader.keys():
        if want is None or key in want:
          yield key, reader.get_tensor(key)


def stream_matching(folder, keep, framework="pt"):
  """Yield `(name, tensor)` for keys matching `keep(key)` in `folder`."""
  _check_framework(framework)
  shards = list_shards(folder)
  if not shards:
    return
  if is_gcs(folder):
    needed, names = select_shards(folder, shards, keep)
    yield from stream_tensors(needed, framework=framework, tensor_names=names)
    return
  for shard in shards:
    with safe_open(shard, framework=framework) as reader:
      for key in reader.keys():
        if keep(key):
          yield key, reader.get_tensor(key)


_SLOT_ALIGN = 64
_SHM_MARGIN = 256 << 20
# Cap rank 0's runai-model-streamer host ring when sharing a host across ranks
# (upstream defaults to 40 GB; 16 GiB keeps ~3 s of read-ahead at 5 GiB/s).
_DEFAULT_SHARED_MEMORY_LIMIT = 16 << 30
_LOCAL_GLOO_CACHE = None  # (world_pg, world, local_world, pg, src)


def _check_stage_space(root, nbytes):
  margin = min(_SHM_MARGIN, max(64 << 20, nbytes))
  need = nbytes + margin
  free = shutil.disk_usage(root).free
  if free < need:
    raise OSError(
        f"insufficient free space in {root} for GCS shared slot: "
        f"need {need / (1 << 20):.0f} MiB "
        f"({nbytes / (1 << 20):.0f} MiB slot + {margin / (1 << 20):.0f} MiB margin), "
        f"have {free / (1 << 20):.0f} MiB")
  return root


def _stage_root(nbytes):
  override = os.environ.get("DT_GCS_STAGE_DIR")
  if override:
    os.makedirs(override, exist_ok=True)
    return _check_stage_space(override, nbytes)
  if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
    try:
      if shutil.disk_usage("/dev/shm").free >= nbytes + _SHM_MARGIN:
        return "/dev/shm"
    except OSError:
      pass
  return _check_stage_space(tempfile.gettempdir(), nbytes)


def _local_gloo_group(local_rank, local_world, timeout, group=None):
  """Return `(pg, src_global_rank)` for this host's cached gloo subgroup."""
  global _LOCAL_GLOO_CACHE
  import torch.distributed as dist
  if not dist.is_available() or not dist.is_initialized():
    raise RuntimeError(
        "stream_tensors_shared requires torch.distributed to be initialized "
        "when LOCAL_WORLD_SIZE > 1")
  if group is not None:
    gr, gw = dist.get_rank(group), dist.get_world_size(group)
    if (gr, gw) != (local_rank, local_world):
      raise ValueError(
          f"group rank/size ({gr}, {gw}) does not match "
          f"LOCAL_RANK/LOCAL_WORLD_SIZE ({local_rank}, {local_world})")
    return group, dist.get_global_rank(group, 0)
  rank, world = dist.get_rank(), dist.get_world_size()
  if world == local_world and dist.get_backend() == "gloo":
    if rank != local_rank:
      raise ValueError(
          f"expected rank == LOCAL_RANK for single-host gloo: "
          f"rank={rank}, LOCAL_RANK={local_rank}")
    return dist.group.WORLD, 0
  if world % local_world != 0:
    raise ValueError(
        f"WORLD_SIZE={world} is not divisible by LOCAL_WORLD_SIZE={local_world}")
  cached = _LOCAL_GLOO_CACHE
  if (cached is not None and cached[0] is dist.group.WORLD
      and cached[1] == world and cached[2] == local_world):
    return cached[3], cached[4]
  # All global ranks must create every host's subgroup in identical order.
  td = datetime.timedelta(seconds=timeout)
  my_pg, my_src = None, None
  for base in range(0, world, local_world):
    pg = dist.new_group(
        ranks=list(range(base, base + local_world)), backend="gloo", timeout=td)
    if base <= rank < base + local_world:
      my_pg, my_src = pg, base
  if rank - my_src != local_rank:
    raise ValueError(
        f"expected contiguous local ranks: rank={rank}, base={my_src}, "
        f"LOCAL_RANK={local_rank}")
  _LOCAL_GLOO_CACHE = (dist.group.WORLD, world, local_world, my_pg, my_src)
  return my_pg, my_src


def _open_shared_mmap(size, is_leader, pg, src):
  """Create, mmap on all local ranks, and immediately unlink a shared slot."""
  import torch
  import torch.distributed as dist
  cpu = torch.device("cpu")
  f = None
  if is_leader:
    try:
      f = tempfile.NamedTemporaryFile(
          dir=_stage_root(size), prefix="dt_gcs_", delete=True)
      f.truncate(size)
      box = [(f.name, size, None)]
    except BaseException as exc:
      if f is not None:
        f.close()
      try:
        dist.broadcast_object_list(
            [(None, 0, f"local rank 0: {type(exc).__name__}: {exc}")],
            src=src, group=pg, device=cpu)
      except Exception:  # noqa: BLE001
        pass
      raise
  else:
    box = [None]
  dist.broadcast_object_list(box, src=src, group=pg, device=cpu)
  path, cap, err = box[0]
  if err is not None:
    raise RuntimeError(f"GCS shared stream aborted: {err}")
  mm = None
  fd = None
  alloc_fd = None
  synced = False
  try:
    fd = os.open(path, os.O_RDWR if is_leader else os.O_RDONLY)
    access = mmap.ACCESS_WRITE if is_leader else mmap.ACCESS_READ
    mm = mmap.mmap(fd, cap, access=access)
    if is_leader and hasattr(os, "posix_fallocate"):
      alloc_fd, fd = fd, None
    else:
      os.close(fd)
      fd = None
    synced = True
    if not _sync_batch(pg, True):
      raise RuntimeError(
          "GCS shared stream aborted: a sibling local rank failed to map "
          "the shared slot")
  except BaseException:
    if not synced:
      try:
        _sync_batch(pg, False)
      except Exception:  # noqa: BLE001
        pass
    if fd is not None:
      os.close(fd)
    if mm is not None:
      mm.close()
    if alloc_fd is not None:
      os.close(alloc_fd)
    raise
  finally:
    if f is not None:
      f.close()  # unlinked only after all peers sync; zero leak on SIGKILL
  return mm, np.frombuffer(mm, dtype=np.uint8), cap, alloc_fd


def _close_mmap(mm):
  """Close an unlinked mmap; defer to GC if a caller still holds the last view."""
  if mm is None:
    return True
  try:
    mm.close()
    return True
  except BufferError:
    # e.g. CPython's enumerate() tuple cache, an un-deleted loop variable, or an
    # unwinding exception frame; CPython munmaps once that last ref drops.
    return False


def _sync_batch(pg, ok=True):
  import torch
  import torch.distributed as dist
  flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device="cpu")
  dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=pg)
  return bool(flag.item())


def _probe_max_tensor_bytes(shards):
  mod = require_runai_gcs()
  from runai_model_streamer.safetensors_streamer.safetensors_pytorch import (
      SafetensorsMetadata,
  )
  with mod.SafetensorsStreamer() as st:
    metas = SafetensorsMetadata.from_files(
        st.file_streamer, shards, None, discover_ranks=False)
  return max((sz for m in metas for sz in m.read_sizes), default=0)


def _iter_leader_stream(shards, want, max_tensor_bytes=0):
  """Stream on local rank 0 with `owned=False` and an auto-capped ring limit."""
  prev = os.environ.get("RUNAI_STREAMER_MEMORY_LIMIT")
  auto = not (prev and prev.strip())
  limit = max(_DEFAULT_SHARED_MEMORY_LIMIT, int(max_tensor_bytes))
  for attempt in range(2):
    yielded = False
    if auto:
      os.environ["RUNAI_STREAMER_MEMORY_LIMIT"] = str(limit)
    try:
      with contextlib.closing(
          stream_tensors(shards, framework="pt", tensor_names=want,
                         owned=False)) as it:
        for item in it:
          yielded = True
          yield item
          del item
      return
    except Exception as exc:
      if (not auto or attempt or yielded
          or type(exc).__name__ != "RunaiStreamerMemoryLimitException"):
        raise
      try:
        probed = _probe_max_tensor_bytes(shards)
      except (ImportError, AttributeError, TypeError):
        probed = 0
      # "0" selects upstream MemoryCapMode.largest_chunk if probing fails or
      # cannot raise the limit past the rejected value.
      limit = probed if probed > limit else 0
    finally:
      if auto:
        if prev is None:
          os.environ.pop("RUNAI_STREAMER_MEMORY_LIMIT", None)
        else:
          os.environ["RUNAI_STREAMER_MEMORY_LIMIT"] = prev


def _release_tcmalloc():
  """Return freed tcmalloc pages (e.g. streamer ring buffers) to the OS."""
  try:
    import ctypes
    fn = getattr(ctypes.CDLL(None), "MallocExtension_ReleaseFreeMemory", None)
    if fn is not None:
      fn()
  except Exception:  # noqa: BLE001
    pass


def stream_tensors_shared(shards, framework="pt", tensor_names=None, owned=True,
                          *, group=None, max_tensor_bytes=0):
  """Stream `gs://` shards once per host across `LOCAL_WORLD_SIZE` processes.

  Local rank 0 streams via `SafetensorsStreamer(..., owned=False)` into one
  unlinked `mmap` slot under `DT_GCS_STAGE_DIR` (default `/dev/shm` when free
  space suffices, else `<tmpdir>`), coordinated over a cached per-host `gloo`
  subgroup (requires `torch.distributed` initialized when
  `LOCAL_WORLD_SIZE > 1`). With `owned=False`, yielded tensors view the reused
  ring buffer (rank 0) or read-only `mmap` (followers) and must be copied and
  dropped before advancing; with `owned=True` (default), each tensor is cloned.
  Wrap iteration in `contextlib.closing(...)` so early exits or exceptions
  notify sibling ranks and release the slot promptly. Falls straight through to
  `stream_tensors` for local paths or `LOCAL_WORLD_SIZE == 1`.
  """
  _check_framework(framework)
  if isinstance(tensor_names, str):
    raise ValueError("tensor_names must be a collection of names, not a single str")
  want = None if tensor_names is None else frozenset(tensor_names)
  shards = list(shards)
  if not shards or (want is not None and not want):
    return
  gcs_flags = [is_gcs(s) for s in shards]
  if not any(gcs_flags):
    yield from stream_tensors(shards, framework=framework, tensor_names=want,
                              owned=owned)
    return
  if not all(gcs_flags):
    raise ValueError("cannot mix gs:// and local shard paths in stream_tensors_shared")
  local_rank, local_world = local_rank_info()
  if local_world <= 1:
    yield from stream_tensors(shards, framework=framework, tensor_names=want,
                              owned=owned)
    return

  import torch
  import torch.distributed as dist
  cpu = torch.device("cpu")
  shards = sorted(shards)
  slot_mib = max(1, int(os.environ.get("DT_GCS_STAGE_SLOT_MIB", "2048") or "2048"))
  timeout = float(os.environ.get("DT_GCS_STAGE_TIMEOUT", "600") or "600")
  pg, src = _local_gloo_group(local_rank, local_world, timeout, group=group)
  is_leader = local_rank == 0
  mm, buf_np, cap, alloc_fd = _open_shared_mmap(slot_mib << 20, is_leader, pg, src)
  allocated = 0
  t = raw = out = None
  waiting_msg = True
  in_batch = False
  try:
    if is_leader:
      meta, off = [], 0

      def _flush(done=False):
        nonlocal meta, off, waiting_msg
        waiting_msg = False
        dist.broadcast_object_list([(meta, done, 0, None)],
                                   src=src, group=pg, device=cpu)
        if meta and not _sync_batch(pg, True):
          raise RuntimeError(
              "GCS shared stream aborted: a sibling local rank failed")
        meta, off = [], 0
        waiting_msg = not done

      with contextlib.closing(
          _iter_leader_stream(shards, want, max_tensor_bytes)) as it:
        for name, t in it:
          nb = t.nbytes
          if nb:
            if meta and off + nb > cap:
              _flush(False)
            if nb > cap:
              waiting_msg = False
              dist.broadcast_object_list([([], False, nb, None)],
                                         src=src, group=pg, device=cpu)
              buf_np = None
              _close_mmap(mm)
              mm = None
              if alloc_fd is not None:
                os.close(alloc_fd)
                alloc_fd = None
              mm, buf_np, cap, alloc_fd = _open_shared_mmap(nb, True, pg, src)
              allocated = 0
              waiting_msg = True
            if alloc_fd is not None and off + nb > allocated:
              # Back pages lazily so concurrent tmpfs shrink raises OSError
              # (broadcast to peers) instead of SIGBUS, without reserving the
              # full slot for a small file.
              new_end = off + nb
              os.posix_fallocate(alloc_fd, allocated, new_end - allocated)
              allocated = new_end
            raw = t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
            buf_np[off:off + nb] = raw
            raw = None
            t_off = off
            off = (off + nb + _SLOT_ALIGN - 1) & ~(_SLOT_ALIGN - 1)
          else:
            t_off = 0
          meta.append((name, str(t.dtype).split(".")[-1], tuple(t.shape), t_off, nb))
          out = _torch_to_framework(t.clone() if owned else t, framework)
          t = None
          yield name, out
          out = None
      _flush(True)
    else:
      while True:
        box = [None]
        dist.broadcast_object_list(box, src=src, group=pg, device=cpu)
        meta, done, grow, err = box[0]
        if err is not None:
          raise RuntimeError(f"GCS shared stream aborted: {err}")
        if grow:
          buf_np = None
          _close_mmap(mm)
          mm = None
          mm, buf_np, cap, alloc_fd = _open_shared_mmap(grow, False, pg, src)
          continue
        if meta:
          in_batch = True
          for name, dt_s, shape, off, nb in meta:
            dt = getattr(torch, dt_s)
            if nb == 0:
              t = torch.empty(shape, dtype=dt)
            else:
              with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", "The given NumPy array is not writable", UserWarning)
                t = torch.from_numpy(buf_np[off:off + nb]).view(dt).reshape(shape)
              if owned:
                t = t.clone()
            out = _torch_to_framework(t, framework)
            t = None
            yield name, out
            out = None
          in_batch = False
          if not _sync_batch(pg, True):
            raise RuntimeError(
                "GCS shared stream aborted: a sibling local rank failed")
        if done:
          break
  except BaseException as exc:
    try:
      if is_leader and waiting_msg:
        dist.broadcast_object_list(
            [([], True, 0, f"local rank 0: {type(exc).__name__}: {exc}")],
            src=src, group=pg, device=cpu)
      elif not is_leader and in_batch:
        _sync_batch(pg, False)
    except Exception:  # noqa: BLE001
      pass
    raise
  finally:
    t = raw = out = buf_np = None
    _close_mmap(mm)
    if alloc_fd is not None:
      os.close(alloc_fd)


def load_file(path, framework="np", device="cpu", *, shared=False):
  """Read every tensor in one safetensors file into a `{name: tensor}` dict."""
  _check_framework(framework)
  if is_gcs(path):
    if shared and local_rank_info()[1] > 1:
      with contextlib.closing(
          stream_tensors_shared([path], framework=framework, owned=True)) as it:
        return dict(it)
    out = {}
    with contextlib.closing(
        stream_tensors([path], framework=framework, owned=False)) as it:
      for k, v in it:
        if framework == "pt":
          out[k] = v.clone()
        elif framework in ("np", "numpy"):
          out[k] = v.copy()
        else:
          out[k] = v
        del v
    return out
  with safe_open(path, framework=framework, device=device) as reader:
    return {k: reader.get_tensor(k) for k in reader.keys()}


def load_torch_model_from_gcs(cls, folder, *, dtype=None, prepare_fn=None,
                              transform_fn=None, shared=True):
  """Stream a diffusers or transformers model from `gs://` into a meta shell.

  Matches `from_pretrained(..., torch_dtype=dtype, low_cpu_mem_usage=True,
  local_files_only=True)` without staging the full checkpoint to disk:
  non-persistent buffers (such as `rope.inv_freq`) stay initialized on CPU,
  and `cls._keep_in_fp32_modules` stays in full `torch.float32`.

  `prepare_fn(model)` runs on the meta model before shard selection so dropped
  layers/heads are never downloaded and pre-sharded shapes match
  `transform_fn(model, name, tensor)` (called after dtype casting).
  `transform_fn` must not mutate `tensor` in place (it may view a read-only
  `PROT_READ` `mmap` on follower ranks).
  """
  import torch
  from accelerate import init_empty_weights
  from accelerate.utils import set_module_tensor_to_device

  if not is_gcs(folder):
    raise ValueError(f"expected a gs:// URI, got {folder!r}")
  meta_dir = stage_metadata(folder)
  tied = False
  if hasattr(cls, "load_config"):
    cfg = cls.load_config(meta_dir, local_files_only=True)
    with init_empty_weights(include_buffers=False):
      model = cls.from_config(cfg)
  else:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(meta_dir, local_files_only=True)
    tied = bool(
        getattr(cfg, "tie_word_embeddings", False)
        or getattr(getattr(cfg, "text_config", None), "tie_word_embeddings", False)
    )
    kw = {"dtype": dtype} if dtype is not None else {}
    with init_empty_weights(include_buffers=False):
      model = cls._from_config(cfg, **kw)

  full_sd = model.state_dict()
  full_keys = set(full_sd.keys())
  max_t_bytes = max((t.nbytes for t in full_sd.values()), default=0)
  del full_sd
  if prepare_fn is not None:
    prepare_fn(model)
  expected = set(model.state_dict().keys())

  shards = list_shards(folder)
  if not shards:
    raise FileNotFoundError(f"no safetensors in {folder}")
  if expected != full_keys:
    needed, names = select_shards(folder, shards, expected.__contains__)
  else:
    # Prefer shards listed in *.safetensors.index.json so repos holding both
    # sharded and consolidated files do not stream duplicate weights.
    wm = _read_index_weight_map(meta_dir)
    indexed = sorted({join_path(folder, v) for v in wm.values()}) if wm else []
    needed = indexed if (indexed and set(indexed).issubset(shards)) else shards
    names = None

  keep_fp32 = set()
  for attr in ("_keep_in_fp32_modules", "_keep_in_fp32_modules_strict"):
    raw = getattr(type(model), attr, None)
    if isinstance(raw, str):
      keep_fp32.add(raw)
    elif raw:
      keep_fp32.update(raw)

  if shared:
    stream_it = stream_tensors_shared(
        needed, framework="pt", tensor_names=names, owned=False,
        max_tensor_bytes=max_t_bytes)
  else:
    stream_it = stream_tensors(
        needed, framework="pt", tensor_names=names, owned=False)
  seen = set()
  with contextlib.closing(stream_it) as it:
    for key, tensor in it:
      if key not in expected:
        del tensor
        raise ValueError(
            f"unexpected checkpoint key {key!r} for {cls.__name__} in {folder}")
      orig_storage = tensor.untyped_storage()
      orig_ptr = orig_storage.data_ptr()
      orig_end = orig_ptr + orig_storage.nbytes()
      if dtype is not None and torch.is_floating_point(tensor):
        if keep_fp32 and any(part in keep_fp32 for part in key.split(".")):
          target_dt = torch.float32
        else:
          target_dt = dtype
        tensor = tensor.to(target_dt)
      if transform_fn is not None:
        tensor = transform_fn(model, key, tensor)
      if not tensor.is_contiguous():
        tensor = tensor.contiguous()
      elif (tensor.nbytes == 0
            or tensor.untyped_storage().nbytes() > tensor.nbytes
            or tensor.untyped_storage().data_ptr() == orig_ptr
            or orig_ptr <= tensor.data_ptr() < orig_end):
        # Detach from the reused owned=False streamer ring or shared mmap slot.
        tensor = tensor.clone()
      del orig_storage
      set_module_tensor_to_device(
          model, key, "cpu", value=tensor, dtype=tensor.dtype, clear_cache=False)
      del tensor
      seen.add(key)
  _release_tcmalloc()

  missing = sorted(expected - seen)
  if missing and tied and hasattr(model, "tie_weights"):
    pre_sd = model.state_dict()
    was_meta = {k for k in missing if pre_sd[k].device.type == "meta"}
    model.tie_weights()
    sd = model.state_dict()
    missing = [k for k in missing
               if k not in was_meta or sd[k].device.type == "meta"]
  if missing:
    raise ValueError(
        f"missing {len(missing)} checkpoint keys for {cls.__name__} in "
        f"{folder}: {missing[:5]}")
  still_meta = [
      n for n, t in list(model.named_parameters()) + list(model.named_buffers())
      if t.device.type == "meta"
  ]
  if still_meta:
    raise ValueError(
        f"{len(still_meta)} tensors still on meta for {cls.__name__}: "
        f"{still_meta[:5]}")
  model.eval()
  return model
