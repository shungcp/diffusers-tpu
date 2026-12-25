"""CPU-only unit tests for local-dir, FUSE-safe, and optional gs:// loading.

Run with:
    JAX_PLATFORMS=cpu python -m unittest tests/test_gcs_loading.py
"""

import contextlib
import datetime
import hashlib
import io
import json
import multiprocessing
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
import warnings
from unittest import mock

import ml_dtypes
import numpy as np
import torch

from diffusers_tpu import hub, safetensors_io

_ST_DTYPE = {
    "float32": "F32",
    "float16": "F16",
    "bfloat16": "BF16",
    "float8_e4m3fn": "F8_E4M3",
    "float8_e5m2": "F8_E5M2",
    "int8": "I8",
}


def _encode_safetensors(tensors, metadata=None):
  """Serialize `{name: np.ndarray}` into raw safetensors bytes."""
  header = {}
  if metadata is not None:
    header["__metadata__"] = metadata
  chunks = []
  offset = 0
  for name, arr in tensors.items():
    arr = np.ascontiguousarray(arr)
    raw = arr.tobytes()
    header[name] = {
        "dtype": _ST_DTYPE[arr.dtype.name],
        "shape": list(arr.shape),
        "data_offsets": [offset, offset + len(raw)],
    }
    chunks.append(raw)
    offset += len(raw)
  hdr_bytes = json.dumps(header).encode("utf-8")
  return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)


def _write_safetensors(path, tensors, metadata=None):
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "wb") as f:
    f.write(_encode_safetensors(tensors, metadata=metadata))


class _ShortReadFile:
  """Simulates raw `FileIO` on FUSE returning short chunks from `readinto`."""

  def __init__(self, data, first_chunk=3, max_chunk=4096):
    self._data = data
    self._pos = 0
    self._first = first_chunk
    self._max = max_chunk
    self._calls = 0
    self.closed = False

  def seek(self, offset, whence=io.SEEK_SET):
    assert whence == io.SEEK_SET
    self._pos = offset
    return self._pos

  def readinto(self, buf):
    mv = memoryview(buf).cast("B")
    cap = self._first if self._calls < 4 else self._max
    self._calls += 1
    end = min(len(self._data), self._pos + min(len(mv), cap))
    chunk = self._data[self._pos:end]
    mv[:len(chunk)] = chunk
    self._pos = end
    return len(chunk)

  def close(self):
    self.closed = True


class _RangeError(Exception):
  code = 416


class _FakeBlob:
  """Mimics `google.cloud.storage.Blob` with inclusive `start`/`end` ranges."""

  def __init__(self, data):
    self._data = data
    self.size = None
    self.calls = []
    self.reloads = 0

  def reload(self):
    self.reloads += 1
    self.size = len(self._data)

  def download_as_bytes(self, start=None, end=None):
    self.calls.append((start, end))
    s = 0 if start is None else start
    if s >= len(self._data):
      raise _RangeError("range not satisfiable")
    e = len(self._data) if end is None else min(len(self._data), end + 1)
    return self._data[s:e]


class _FakeGcsClient:
  def __init__(self, blobs):
    self._blobs = blobs  # {(bucket, key): _FakeBlob}

  def bucket(self, name):
    return types.SimpleNamespace(blob=lambda key: self._blobs[(name, key)])


def _make_fake_runai(*, files_by_uri=None, shards_by_uri=None, tensors_by_shard=None):
  """Build fake `runai_model_streamer` + `_gcs` modules matching 0.18.1 API."""
  files_by_uri = files_by_uri or {}
  shards_by_uri = shards_by_uri or {}
  tensors_by_shard = tensors_by_shard or {}
  log = {"osm_inits": [], "pulls": [], "list_calls": [], "streams": []}

  class FakeObjectStorageModel:
    SENTINEL_NAME = ".runai_complete"

    def __init__(self, model_path, dst, s3_credentials=None):
      assert s3_credentials is None
      assert os.path.isdir(os.path.dirname(dst)), "parent dir must exist for lock"
      self.dir = dst.rstrip("/")
      self._model_path = model_path.rstrip("/")
      self._sentinel = os.path.join(self.dir, self.SENTINEL_NAME)
      self._skip = os.path.exists(self._sentinel)
      log["osm_inits"].append((model_path, dst, self._skip))
      if not self._skip:
        if os.path.exists(self.dir):
          shutil.rmtree(self.dir)
        os.makedirs(self.dir, exist_ok=True)

    def pull_files(self, allow_pattern=None, ignore_pattern=None):
      if self._skip:
        return
      log["pulls"].append((self._model_path, allow_pattern, ignore_pattern))
      for rel, content in files_by_uri.get(self._model_path, {}).items():
        if ignore_pattern and any(rel.endswith(p.lstrip("*")) for p in ignore_pattern):
          continue
        out = os.path.join(self.dir, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as f:
          f.write(content if isinstance(content, bytes) else content.encode("utf-8"))

    def __enter__(self):
      return self

    def __exit__(self, exc_type, exc, tb):
      if exc_type is None and not self._skip:
        if not os.listdir(self.dir):
          raise RuntimeError(f"No files were downloaded to {self.dir!r}")
        with open(self._sentinel, "w"):
          pass
      return False

  class FakeSafetensorsStreamer:
    def __init__(self):
      self._items = []
      self._owned = True

    def __enter__(self):
      return self

    def __exit__(self, exc_type, exc, tb):
      return False

    def stream_files(self, paths, s3_credentials=None, device="cpu",
                     is_distributed=False, tensor_names=None, owned=True):
      assert s3_credentials is None
      if tensor_names is not None and len(tensor_names) == 0:
        raise ValueError("tensor_names must not be empty")
      log["streams"].append({
          "paths": list(paths),
          "device": device,
          "is_distributed": is_distributed,
          "tensor_names": tensor_names,
          "owned": owned,
      })
      items = []
      for p in paths:
        for k, v in tensors_by_shard[p].items():
          if tensor_names is None or k in tensor_names:
            items.append((k, v))
      if tensor_names is not None:
        missing = set(tensor_names) - {k for k, _ in items}
        if missing:
          raise ValueError(f"tensor_names not found: {sorted(missing)}")
      self._items = items
      self._owned = owned

    def get_tensors(self):
      if self._owned:
        yield from self._items
        return
      max_nb = max((v.nbytes for _, v in self._items), default=0)
      # Reuse one 8-byte-aligned buffer and poison it after each yield so any
      # caller that forgets to copy an owned=False view reads garbage.
      ring = np.empty((max(max_nb, 8) + 7) // 8, dtype=np.uint64).view(np.uint8)
      for k, v in self._items:
        nb = v.nbytes
        if nb == 0:
          yield k, torch.empty(v.shape, dtype=v.dtype)
          continue
        raw = v.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        ring[:nb] = raw
        yield k, torch.from_numpy(ring[:nb]).view(v.dtype).reshape(v.shape)
        ring[:nb] = 0xAA

  def fake_list_safetensors(path, s3_credentials=None):
    assert s3_credentials is None
    log["list_calls"].append(path)
    return list(shards_by_uri.get(path.rstrip("/"), []))

  mod = types.ModuleType("runai_model_streamer")
  mod.ObjectStorageModel = FakeObjectStorageModel
  mod.SafetensorsStreamer = FakeSafetensorsStreamer
  mod.list_safetensors = fake_list_safetensors
  gcs_mod = types.ModuleType("runai_model_streamer_gcs")
  # Block google.auth so mocked tests never hit real ADC or metadata servers.
  return {
      "runai_model_streamer": mod,
      "runai_model_streamer_gcs": gcs_mod,
      "runai_model_streamer_gcs.files.files": types.ModuleType(
          "runai_model_streamer_gcs.files.files"),
      "google.cloud.storage": types.ModuleType("google.cloud.storage"),
      "google.auth": None,
  }, log


def _shared_test_tensors():
  """Deterministic multi-dtype payload (~3.6 MiB, spans >= 4 1-MiB batches)."""
  g = torch.Generator().manual_seed(7)
  return {
      "gs://my-bucket/m/s1.safetensors": {
          "f32": torch.randn(256, 512, generator=g, dtype=torch.float32),  # 512 KiB
          "bf16": torch.randn(512, 600, generator=g, dtype=torch.bfloat16),  # 600 KiB
          "f8e4m3": torch.tensor([0.0, 1.5, -6.0, 448.0, -0.125], dtype=torch.float8_e4m3fn),
          "f8e5m2": torch.tensor([0.0, 2.0, -0.5, 16.0], dtype=torch.float8_e5m2),
          "i8": torch.tensor([-128, -1, 0, 7, 127], dtype=torch.int8),
          "flag": torch.tensor([True, False, True], dtype=torch.bool),
          "empty": torch.empty(0, 4, dtype=torch.float8_e4m3fn),
          # Keep a non-empty tensor right before "oversize" so grow exercises
          # dropping a non-empty mmap view before closing the old slot.
          "scalar": torch.tensor(3.25, dtype=torch.bfloat16),
      },
      "gs://my-bucket/m/s2.safetensors": {
          # Larger than a single 1-MiB slot (1.25 MiB).
          "oversize": torch.randn(320 * 1024, generator=g, dtype=torch.float32),
          "tail_a": torch.randn(160 * 1024, generator=g, dtype=torch.float32),  # 640 KiB
          "tail_b": torch.randn(160 * 1024, generator=g, dtype=torch.float32),  # 640 KiB
      },
  }


def _tensor_digest(t):
  raw = t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
  return (str(t.dtype), list(t.shape), hashlib.sha256(raw).hexdigest())


def _shared_worker(rank, world, stage_dir, store_path, out_q, mode="ok"):
  """Spawned worker for `stream_tensors_shared` gloo+mmap multi-process tests."""
  import torch.distributed as dist

  os.environ["RANK"] = str(rank)
  os.environ["WORLD_SIZE"] = str(world)
  os.environ["LOCAL_RANK"] = str(rank)
  os.environ["LOCAL_WORLD_SIZE"] = str(world)
  os.environ["GROUP_RANK"] = "0"
  os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
  os.environ["DT_GCS_STAGE_DIR"] = stage_dir
  os.environ["DT_GCS_STAGE_SLOT_MIB"] = "1"
  os.environ["DT_GCS_STAGE_TIMEOUT"] = "10"
  os.environ["NO_GCE_CHECK"] = "true"

  payload = _shared_test_tensors()
  shards = list(payload.keys())
  mods, log = _make_fake_runai(tensors_by_shard=payload)
  if mode == "fail_rank0" and rank == 0:
    base_cls = mods["runai_model_streamer"].SafetensorsStreamer

    class FailingStreamer(base_cls):
      def get_tensors(self):
        for i, item in enumerate(self._items):
          if i == 2:
            raise RuntimeError("gcs boom")
          yield item

    mods["runai_model_streamer"].SafetensorsStreamer = FailingStreamer

  seen_files = []
  nw_warnings = 0
  closed_ok = []
  orig_close = safetensors_io._close_mmap

  def _spy_close(mm):
    ok = orig_close(mm)
    closed_ok.append(ok)
    return ok
  try:
    dist.init_process_group(
        backend="gloo", init_method=f"file://{store_path}",
        rank=rank, world_size=world, timeout=datetime.timedelta(seconds=10))
    if mode == "fail_rank0_open" and rank == 0:
      open_ctx = mock.patch.object(
          tempfile, "NamedTemporaryFile", side_effect=OSError("no space"))
    elif ((mode == "fail_rank0_mmap" and rank == 0)
          or (mode == "fail_rank1_mmap" and rank == 1)):
      open_ctx = mock.patch.object(
          safetensors_io.mmap, "mmap", side_effect=OSError("mmap boom"))
    else:
      open_ctx = contextlib.nullcontext()
    with mock.patch.dict(sys.modules, mods), open_ctx, \
         mock.patch.object(safetensors_io, "_close_mmap", side_effect=_spy_close):
      # Call 1: owned=False — verify slot is already unlinked while streaming
      # (including after oversize grow), zero non-writable UserWarning,
      # detached copies survive slot reuse, and mm.close() succeeds immediately
      # with no BufferError (avoid enumerate(), which caches the prior tuple).
      kept = {}
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        with contextlib.closing(
            safetensors_io.stream_tensors_shared(
                shards, framework="pt", owned=False)) as it:
          idx = 0
          for k, v in it:
            seen_files.extend(os.listdir(stage_dir))
            if mode == "fail_rank1" and rank == 1 and idx == 0:
              # Leave `v` bound to verify BufferError does not mask caller error.
              raise RuntimeError("follower boom")
            kept[k] = v.clone()
            del v
            idx += 1
        nw_warnings = sum(
            1 for w in caught if "not writable" in str(w.message))
      got = {k: _tensor_digest(t) for k, t in kept.items()}
      # Call 2: default owned=True across 2 batches (f32 512 KiB + bf16 600 KiB
      # > 1 MiB slot) — retain all tensors past mm.close() like load_file() /
      # pika.py to verify rank-0 clone (vs poisoned ring) and follower clone
      # (vs overwritten mmap slot) with no BufferError.
      got2 = {}
      if mode == "ok":
        with contextlib.closing(
            safetensors_io.stream_tensors_shared(
                shards, framework="pt",
                tensor_names=["f32", "bf16", "f8e4m3", "scalar", "i8"])) as it:
          held = dict(it)
        got2 = {k: _tensor_digest(t) for k, t in held.items()}
    owned_flags = [s["owned"] for s in log["streams"]]
    out_q.put((rank, "ok", owned_flags, seen_files, nw_warnings, closed_ok, got, got2))
  except BaseException as exc:  # noqa: BLE001
    import traceback
    owned_flags = [s["owned"] for s in log["streams"]]
    out_q.put((rank, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
               owned_flags, seen_files, nw_warnings, closed_ok, {}, {}))
  finally:
    if dist.is_initialized():
      dist.destroy_process_group()


class HubAndSafetensorsTest(unittest.TestCase):

  def setUp(self):
    self._tmp = tempfile.TemporaryDirectory()
    self.tmp = self._tmp.name
    hub._STAGED_META.clear()
    hub._REFRESHED.clear()
    hub._GCS_PROJECT_CHECKED = False
    safetensors_io._gcs_client.cache_clear()
    safetensors_io._LOCAL_GLOO_CACHE = None
    self._env_patch = mock.patch.dict(os.environ, {
        "NO_GCE_CHECK": "true",
        "LOCAL_RANK": "0",
        "LOCAL_WORLD_SIZE": "1",
        "DT_GCS_META_REFRESH": "0",
        "DT_SAFETENSORS_MMAP": "0",
    })
    self._env_patch.start()

  def tearDown(self):
    self._env_patch.stop()
    hub._STAGED_META.clear()
    hub._REFRESHED.clear()
    hub._GCS_PROJECT_CHECKED = False
    safetensors_io._gcs_client.cache_clear()
    safetensors_io._LOCAL_GLOO_CACHE = None
    self._tmp.cleanup()

  def test_is_gcs_parse_and_join_path(self):
    self.assertTrue(hub.is_gcs("gs://my-bucket/models/h3"))
    self.assertFalse(hub.is_gcs("/gcs/my-bucket/models/h3"))
    self.assertFalse(hub.is_gcs("s3://my-bucket/h3"))
    self.assertFalse(hub.is_gcs(None))

    self.assertEqual(hub.parse_gcs_uri("gs://my-bucket/a/b.safetensors"),
                     ("my-bucket", "a/b.safetensors"))
    self.assertEqual(hub.parse_gcs_uri("gs://my-bucket"), ("my-bucket", ""))
    with self.assertRaises(ValueError):
      hub.parse_gcs_uri("gs:///no-bucket")
    with self.assertRaises(ValueError):
      hub.parse_gcs_uri("/local/path")

    self.assertEqual(hub.join_path("gs://my-bucket/h3/", "/vae/", "", "a.json"),
                     "gs://my-bucket/h3/vae/a.json")
    self.assertEqual(hub.join_path("gs://my-bucket/h3", "gs://other/m/"),
                     "gs://other/m")
    self.assertEqual(hub.join_path("/local/h3", "vae"), "/local/h3/vae")
    with self.assertRaises(ValueError):
      hub.join_path("gs://", "vae")

  def test_local_and_resolve_snapshot(self):
    flat = os.path.join(self.tmp, "MiniMax-H3")
    os.makedirs(flat)
    with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
      self.assertEqual(hub.local_snapshot(flat), flat)
      self.assertEqual(hub.resolve_snapshot(flat), flat)
    self.assertEqual(hub.resolve_snapshot("gs://my-bucket/models/h3/"),
                     "gs://my-bucket/models/h3")
    with self.assertRaises(ValueError):
      hub.local_snapshot("gs://my-bucket/models/h3")
    with self.assertRaises(ValueError):
      hub.resolve_snapshot("gs://")

  def test_missing_dep_import_error(self):
    fake_rms = types.ModuleType("runai_model_streamer")
    fake_gcs = types.ModuleType("runai_model_streamer_gcs")
    fake_files = types.ModuleType("runai_model_streamer_gcs.files.files")
    fake_storage = types.ModuleType("google.cloud.storage")
    for mods in (
        {"runai_model_streamer": None, "runai_model_streamer_gcs": None,
         "runai_model_streamer_gcs.files.files": None},
        {"runai_model_streamer": fake_rms, "runai_model_streamer_gcs": None,
         "runai_model_streamer_gcs.files.files": None},
        {"runai_model_streamer": fake_rms, "runai_model_streamer_gcs": fake_gcs,
         "runai_model_streamer_gcs.files.files": None,
         "google.cloud.storage": fake_storage},
        {"runai_model_streamer": fake_rms, "runai_model_streamer_gcs": fake_gcs,
         "runai_model_streamer_gcs.files.files": fake_files,
         "google.cloud.storage": None},
    ):
      with mock.patch.dict(sys.modules, mods):
        for fn in (
            hub.require_runai_gcs,
            lambda: hub.stage_metadata("gs://my-bucket/m", cache_root=self.tmp),
            lambda: safetensors_io.list_shards("gs://my-bucket/m"),
            lambda: list(safetensors_io.stream_tensors(["gs://my-bucket/m/a.safetensors"])),
        ):
          with self.assertRaises(ImportError) as ctx:
            fn()
          msg = str(ctx.exception)
          self.assertIn("runai-model-streamer[gcs]>=0.18.1", msg)
          self.assertIn("--extra-index-url https://download.pytorch.org/whl/cpu", msg)
          self.assertNotIn("--no-deps", msg)

    with mock.patch.dict(sys.modules, {"google.cloud": None, "google.cloud.storage": None}):
      with self.assertRaises(ImportError) as ctx:
        safetensors_io._GcsRangeFile("gs://my-bucket/m/a.safetensors")
      self.assertIn("runai-model-streamer[gcs]>=0.18.1", str(ctx.exception))

  def test_stage_metadata_refresh_and_subdir(self):
    local = os.path.join(self.tmp, "local")
    self.assertEqual(hub.stage_metadata(local), local)
    self.assertEqual(hub.stage_subdir(local, "audio_vae"),
                     os.path.join(local, "audio_vae"))

    files = {
        "gs://my-bucket/h3": {
            "config.json": '{"v": 1}',
            "text_encoder/config.json": '{"layers": 2}',
            "text_encoder/model.safetensors.index.json": '{"weight_map": {}}',
            "text_encoder/model.safetensors": b"BIG",
            "old.bin": b"X",
        },
        "gs://my-bucket/h3/audio_vae": {
            "config.json": '{"sr": 44100}',
            "diffusion_pytorch_model.safetensors": b"AUDIO",
        },
    }
    mods, log = _make_fake_runai(files_by_uri=files)
    cache_root = os.path.join(self.tmp, "nested", "gcs_cache")
    with mock.patch.dict(sys.modules, mods), mock.patch.dict(
        os.environ, {"DT_GCS_META_CACHE": cache_root, "DT_GCS_META_REFRESH": "0"}):
      meta = hub.stage_metadata("gs://my-bucket/h3/")
      self.assertTrue(meta.startswith(cache_root))
      with open(os.path.join(meta, "config.json")) as f:
        self.assertEqual(f.read(), '{"v": 1}')
      self.assertTrue(os.path.isfile(
          os.path.join(meta, "text_encoder", "model.safetensors.index.json")))
      self.assertFalse(os.path.exists(
          os.path.join(meta, "text_encoder", "model.safetensors")))
      self.assertEqual(log["pulls"], [(
          "gs://my-bucket/h3", None,
          ["*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt"],
      )])

      # Subdir of already-staged snapshot reuses parent with zero extra calls.
      sub_meta = hub.stage_metadata("gs://my-bucket/h3/text_encoder")
      self.assertEqual(sub_meta, os.path.join(meta, "text_encoder"))
      self.assertEqual(len(log["osm_inits"]), 1)

      # Refresh unlinks sentinel and re-pulls once per process.
      files["gs://my-bucket/h3"]["config.json"] = '{"v": 2}'
      with mock.patch.dict(os.environ, {"DT_GCS_META_REFRESH": "1"}):
        meta2 = hub.stage_metadata("gs://my-bucket/h3")
        self.assertEqual(meta2, meta)
        with open(os.path.join(meta2, "config.json")) as f:
          self.assertEqual(f.read(), '{"v": 2}')
        self.assertEqual(len(log["pulls"]), 2)
        hub.stage_metadata("gs://my-bucket/h3")
        hub.stage_metadata("gs://my-bucket/h3/text_encoder")
        self.assertEqual(len(log["pulls"]), 2)

      # stage_subdir downloads full contents into a separate `full-` directory.
      audio_dir = hub.stage_subdir("gs://my-bucket/h3", "audio_vae")
      self.assertTrue(os.path.basename(audio_dir).startswith("full-"))
      with open(os.path.join(audio_dir, "diffusion_pytorch_model.safetensors"), "rb") as f:
        self.assertEqual(f.read(), b"AUDIO")
      self.assertEqual(log["pulls"][-1], ("gs://my-bucket/h3/audio_vae", None, None))

  def test_fuse_short_read_header_and_truncation(self):
    arr = np.arange(4096, dtype=np.float32).reshape(64, 64)
    empty = np.zeros((0, 4), dtype=np.float32)
    raw = _encode_safetensors({"w": arr, "empty": empty},
                              metadata={"pad": "x" * 200_000})
    fake = _ShortReadFile(raw, first_chunk=3, max_chunk=4096)
    with mock.patch("builtins.open", return_value=fake):
      with safetensors_io.safe_open("/mnt/fuse/model.safetensors", framework="np") as r:
        self.assertEqual(r.keys(), ["w", "empty"])
        np.testing.assert_array_equal(r.get_tensor("w"), arr)
        self.assertEqual(r.get_tensor("empty").shape, (0, 4))
    self.assertTrue(fake.closed)

    trunc = _ShortReadFile(raw[:100], first_chunk=3, max_chunk=64)
    with mock.patch("builtins.open", return_value=trunc):
      with self.assertRaises(IOError):
        safetensors_io.safe_open("/mnt/fuse/bad.safetensors", framework="np")
    self.assertTrue(trunc.closed)

  def test_fp8_and_bf16_roundtrip(self):
    f32 = np.array([1.5, -2.25], dtype=np.float32)
    bf16 = np.array([1.0, -3.5, 0.25], dtype=ml_dtypes.bfloat16)
    e4m3 = np.array([0.0, 1.5, -6.0, 448.0], dtype=ml_dtypes.float8_e4m3fn)
    e5m2 = np.array([0.0, 2.0, -0.5, 16.0], dtype=ml_dtypes.float8_e5m2)
    path = os.path.join(self.tmp, "dtypes.safetensors")
    _write_safetensors(path, {"f32": f32, "bf16": bf16, "e4m3": e4m3, "e5m2": e5m2})

    pt = safetensors_io.load_file(path, framework="pt")
    self.assertEqual(pt["bf16"].dtype, torch.bfloat16)
    self.assertEqual(pt["e4m3"].dtype, torch.float8_e4m3fn)
    self.assertEqual(pt["e5m2"].dtype, torch.float8_e5m2)
    np.testing.assert_array_equal(pt["bf16"].view(torch.uint16).numpy(), bf16.view(np.uint16))
    np.testing.assert_array_equal(pt["e4m3"].view(torch.uint8).numpy(), e4m3.view(np.uint8))
    np.testing.assert_array_equal(pt["e5m2"].view(torch.uint8).numpy(), e5m2.view(np.uint8))

    for k, orig in (("f32", f32), ("bf16", bf16), ("e4m3", e4m3), ("e5m2", e5m2)):
      back = safetensors_io._torch_to_framework(pt[k], "np")
      self.assertEqual(back.dtype, orig.dtype)
      np.testing.assert_array_equal(back.view(np.uint8), orig.view(np.uint8))

  def test_list_shards_select_shards_and_stream_tensors(self):
    d = os.path.join(self.tmp, "shards")
    s1 = os.path.join(d, "model-00001.safetensors")
    s2 = os.path.join(d, "model-00002.safetensors")
    _write_safetensors(s1, {"a.w": np.ones((2,), np.float32)})
    _write_safetensors(s2, {"b.w": np.full((3,), 2.0, np.float32),
                            "c.w": np.full((1,), 3.0, np.float32)})
    self.assertEqual(safetensors_io.list_shards(d), [s1, s2])

    # Local stream_tensors (no optional GCS deps imported).
    with mock.patch.dict(sys.modules, {"runai_model_streamer": None}):
      got = dict(safetensors_io.stream_tensors([s1, s2], framework="np"))
      self.assertEqual(set(got), {"a.w", "b.w", "c.w"})
      sub = dict(safetensors_io.stream_tensors([s1, s2], framework="np", tensor_names=["b.w"]))
      self.assertEqual(list(sub), ["b.w"])
      self.assertEqual(list(safetensors_io.stream_tensors([s1], tensor_names=[])), [])
      self.assertEqual(list(safetensors_io.stream_tensors([])), [])
      self.assertEqual(
          list(safetensors_io.stream_tensors(["gs://my-bucket/m/s1.safetensors"], tensor_names=[])),
          [])
    with self.assertRaises(ValueError):
      list(safetensors_io.stream_tensors([s1], tensor_names="a.w"))
    with self.assertRaises(ValueError):
      list(safetensors_io.stream_tensors([s1, "gs://my-bucket/m/s2.safetensors"]))

    # select_shards fallback without index file.
    needed, names = safetensors_io.select_shards(d, [s1, s2], lambda k: k.startswith("b."))
    self.assertEqual((needed, names), ([s2], ["b.w"]))

    # select_shards with index file skips opening shards.
    idx = os.path.join(d, "model.safetensors.index.json")
    with open(idx, "w") as f:
      json.dump({"weight_map": {
          "a.w": "model-00001.safetensors",
          "b.w": "model-00002.safetensors",
          "c.w": "model-00002.safetensors",
      }}, f)
    with mock.patch.object(safetensors_io, "safe_open", side_effect=AssertionError("opened!")):
      needed, names = safetensors_io.select_shards(d, [s1, s2], lambda k: k.startswith("b."))
    self.assertEqual((needed, names), ([s2], ["b.w"]))

    # Stale index pointing to missing shard falls back to header scan.
    with open(idx, "w") as f:
      json.dump({"weight_map": {"b.w": "missing.safetensors"}}, f)
    self.assertEqual(
        safetensors_io.select_shards(d, [s1, s2], lambda k: k.startswith("b.")),
        ([s2], ["b.w"]))
    # Weights-only gs:// dir (no metadata files) falls back to header scan.
    with mock.patch.object(
        safetensors_io, "stage_metadata",
        side_effect=RuntimeError("No files were downloaded from bucket")):
      self.assertEqual(
          safetensors_io.select_shards(
              "gs://my-bucket/weights-only", [s1, s2],
              lambda k: k.startswith("b.")),
          ([s2], ["b.w"]))
    with mock.patch.object(
        safetensors_io, "stage_metadata", side_effect=RuntimeError("auth failed")):
      with self.assertRaisesRegex(RuntimeError, "auth failed"):
        safetensors_io.select_shards("gs://my-bucket/bad", [s1, s2], lambda _k: True)
    # Local stream_tensors_shared ignores stray LOCAL_RANK without LOCAL_WORLD_SIZE.
    with mock.patch.dict(os.environ, {"LOCAL_RANK": "3", "LOCAL_WORLD_SIZE": "1"}):
      self.assertEqual(
          sorted(dict(safetensors_io.stream_tensors_shared([s1, s2], framework="pt"))),
          ["a.w", "b.w", "c.w"])

    # GCS list_shards, stream_tensors, stream_matching, and load_file.
    gs_dir = "gs://my-bucket/m"
    gs1, gs2 = f"{gs_dir}/s1.safetensors", f"{gs_dir}/s2.safetensors"
    mods, log = _make_fake_runai(
        files_by_uri={gs_dir: {
            "model.safetensors.index.json": json.dumps({
                "weight_map": {
                    "a.w": "s1.safetensors",
                    "b.w": "s2.safetensors",
                    "c.w": "s2.safetensors",
                },
            }),
        }},
        shards_by_uri={gs_dir: [gs2, gs1]},  # intentionally unsorted
        tensors_by_shard={
            gs1: {"a.w": torch.tensor([1.0, 2.0], dtype=torch.bfloat16)},
            gs2: {
                "b.w": torch.tensor([3.0, 4.0], dtype=torch.float32),
                "c.w": torch.tensor([9.0, 10.0], dtype=torch.float32),
            },
        },
    )
    with mock.patch.dict(sys.modules, mods), mock.patch.dict(
        os.environ, {"DT_GCS_META_CACHE": self.tmp}):
      self.assertEqual(safetensors_io.list_shards(gs_dir + "/"), [gs1, gs2])
      out = dict(safetensors_io.stream_matching(gs_dir, lambda k: k == "a.w", framework="np"))
      self.assertEqual(out["a.w"].dtype, np.dtype(ml_dtypes.bfloat16))
      self.assertEqual(log["streams"], [{
          "paths": [gs1],
          "device": "cpu",
          "is_distributed": False,
          "tensor_names": frozenset({"a.w"}),
          "owned": True,
      }])
      for shared_flag in (False, True):  # local_world == 1 clones owned=False
        loaded = safetensors_io.load_file(gs2, framework="pt", shared=shared_flag)
        self.assertFalse(log["streams"][-1]["owned"])
        self.assertTrue(torch.equal(loaded["b.w"], torch.tensor([3.0, 4.0])))
        self.assertTrue(torch.equal(loaded["c.w"], torch.tensor([9.0, 10.0])))
      loaded_np = safetensors_io.load_file(gs2, framework="np")
      self.assertFalse(log["streams"][-1]["owned"])
      np.testing.assert_array_equal(loaded_np["b.w"], np.array([3.0, 4.0], np.float32))
      np.testing.assert_array_equal(loaded_np["c.w"], np.array([9.0, 10.0], np.float32))

  def test_gcs_range_file_and_safe_open(self):
    a = np.arange(8, dtype=np.float32)
    b = np.arange(100, 116, dtype=np.float32).reshape(4, 4)
    raw = _encode_safetensors({"a": a, "b": b})
    blob = _FakeBlob(raw)
    client = _FakeGcsClient({("my-bucket", "m/s.safetensors"): blob})

    with self.assertRaises(ValueError):
      safetensors_io._GcsRangeFile("gs://my-bucket", client=client)

    rf = safetensors_io._GcsRangeFile("gs://my-bucket/m/s.safetensors", client=client)
    self.assertEqual(rf.readinto(bytearray(0)), 0)
    self.assertEqual(blob.calls, [])
    buf = bytearray(5)
    self.assertEqual(rf.readinto(buf), 5)
    self.assertEqual(bytes(buf), raw[:5])
    self.assertEqual(blob.calls[-1], (0, 4))  # inclusive end
    self.assertEqual(rf.seek(2, io.SEEK_CUR), 7)
    self.assertEqual(rf.seek(-4, io.SEEK_END), len(raw) - 4)
    self.assertEqual(blob.reloads, 1)
    self.assertEqual(rf.read(-1), raw[-4:])
    self.assertEqual(rf.readinto(buf), 0)  # 416 -> EOF
    with self.assertRaises(ValueError):
      rf.seek(-1)

    blob2 = _FakeBlob(raw)
    client2 = _FakeGcsClient({("my-bucket", "m/s.safetensors"): blob2})
    with mock.patch.object(safetensors_io, "_gcs_client", return_value=client2), \
         mock.patch.dict(os.environ, {"DT_SAFETENSORS_MMAP": "1"}):
      with safetensors_io.safe_open("gs://my-bucket/m/s.safetensors", framework="np") as r:
        self.assertEqual(r.keys(), ["a", "b"])
        np.testing.assert_array_equal(r.get_tensor("a"), a)
        # Only 3 range reads: 8-byte len, header, and tensor `a` (`b` untouched).
        self.assertEqual(len(blob2.calls), 3)
        # Direct sub-tensor slice via preserved _meta / _base / _f (row 2 of `b`).
        row_off = r._base + r._meta["b"]["data_offsets"][0] + 2 * 4 * 4
        r._f.seek(row_off)
        row = np.empty(4, dtype=np.float32)
        self.assertEqual(r._f.readinto(row), 16)
        np.testing.assert_array_equal(row, b[2])
    self.assertTrue(r._f.closed)

  def test_h3_map_bounded_host_temb_adapters_and_resolve(self):
    from diffusers_tpu.models.minimax_h3 import (
        agnes_moe, jax_dit, jax_image_pipeline, jax_pipeline, jax_server, pika)

    # _map_bounded never pulls more than max_inflight items ahead of completion.
    lock = threading.Lock()
    state = {"yielded": 0, "done": 0, "max_gap": 0, "closed": False}

    def gen(n):
      try:
        for i in range(n):
          with lock:
            state["yielded"] += 1
            state["max_gap"] = max(state["max_gap"], state["yielded"] - state["done"])
          yield f"k{i}", i
      finally:
        state["closed"] = True

    def work(k, v):
      time.sleep(0.01)
      with lock:
        state["done"] += 1
      return (k, v * 2)

    res = dict(jax_dit._map_bounded(gen(12), work, workers=2, max_inflight=3))
    self.assertEqual(res, {f"k{i}": i * 2 for i in range(12)})
    self.assertLessEqual(state["max_gap"], 3)
    self.assertTrue(state["closed"])

    # Exception closes the generator promptly.
    state["closed"] = False
    def boom(k, v):
      if v == 1:
        raise RuntimeError("boom")
      return (k, v)
    with self.assertRaises(RuntimeError):
      jax_dit._map_bounded(gen(20), boom, workers=1, max_inflight=1)
    self.assertTrue(state["closed"])

    # host_temb opens each shard only once (not 4x).
    td = os.path.join(self.tmp, "transformer")
    _write_safetensors(os.path.join(td, "s1.safetensors"), {
        "time_embedder.linear_1.weight": np.ones((4, 8), np.float32) * 0.1,
        "time_embedder.linear_1.bias": np.zeros((4,), np.float32),
        "time_embedder.linear_2.weight": np.eye(4, dtype=np.float32),
        "time_embedder.linear_2.bias": np.zeros((4,), np.float32),
    })
    with open(os.path.join(td, "diffusion_pytorch_model.safetensors.index.json"), "w") as f:
      json.dump({"weight_map": {
          f"time_embedder.{k}": "s1.safetensors"
          for k in ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias")
      }}, f)
    with mock.patch.object(safetensors_io, "safe_open", wraps=safetensors_io.safe_open) as sp:
      temb = jax_dit.host_temb(td, [[0.5, 0.25]], freq_dim=8)
    self.assertEqual(sp.call_count, 1)
    self.assertEqual(temb[0].shape, (2, 4))

    # load_lora, pika.merge_pika_lora, agnes_moe, and _resolve_snapshots on gs://.
    ad = "gs://my-bucket/pika/fl2va"
    moe = "gs://my-bucket/moe"
    base_tf = "gs://my-bucket/h3/transformer"
    k1 = "transformer_blocks.15.ff.net.0.proj.weight"
    k2 = "transformer_blocks.15.ff.net.2.weight"
    mods, log = _make_fake_runai(
        files_by_uri={
            ad: {"manifest.json": json.dumps({"rank": 2, "alpha": 4, "trunk": "transformer"})},
            moe: {"snapshots/rev1/init.json": "{}"},
            base_tf: {"diffusion_pytorch_model.safetensors.index.json": json.dumps({
                "weight_map": {k1: "s1.safetensors", k2: "s2.safetensors"},
            })},
        },
        shards_by_uri={
            "gs://my-bucket/h3-img/text_encoder": [],
        },
        tensors_by_shard={
            f"{ad}/adapter.safetensors": {
                "proj.lora_A.default.weight": torch.ones(2, 3),
                "proj.lora_B.default.weight": torch.ones(4, 2),
            },
            f"{base_tf}/s1.safetensors": {k1: torch.ones(2, 2, dtype=torch.bfloat16)},
            f"{base_tf}/s2.safetensors": {k2: torch.full((2, 2), 3.0, dtype=torch.bfloat16)},
        },
    )
    with mock.patch.dict(sys.modules, mods), mock.patch.dict(
        os.environ, {"DT_GCS_META_CACHE": self.tmp}):
      lora, manifest = jax_dit.load_lora(ad)
      self.assertEqual(lora["proj.weight"][2], 2.0)
      self.assertEqual(manifest["trunk"], "transformer")

      net = torch.nn.Module()
      net.proj = torch.nn.Linear(3, 4, bias=False)
      net.proj.weight.data.zero_()
      pika.merge_pika_lora(net, ad)
      self.assertTrue(torch.allclose(net.proj.weight, torch.full((4, 3), 4.0)))

      self.assertEqual(agnes_moe._snapshot(moe), f"{moe}/snapshots/rev1")
      get_base = agnes_moe._tensor_reader(base_tf, prefetch_names=[k1, k2])
      self.assertEqual(log["streams"][-1]["tensor_names"], frozenset({k1, k2}))
      self.assertFalse(log["streams"][-1]["owned"])
      v1 = get_base(k1)
      self.assertEqual(v1.dtype, torch.float32)
      self.assertTrue(torch.equal(v1, torch.ones(2, 2)))
      self.assertTrue(torch.equal(get_base(k2), torch.full((2, 2), 3.0)))

      with self.assertRaises(ValueError):
        jax_image_pipeline._resolve_snapshots("gs://my-bucket/h3-img", "gs://my-bucket/h3")
      self.assertEqual(
          jax_image_pipeline._resolve_snapshots(
              "gs://my-bucket/h3-img/", "gs://my-bucket/h3/", allow_gcs=True),
          ("gs://my-bucket/h3-img", "gs://my-bucket/h3/text_encoder"))

    # CLI --model-id defaults and overrides.
    with mock.patch.object(sys, "argv", ["prog", "--model-id", "gs://my-bucket/h3"]):
      self.assertEqual(jax_pipeline.parse_args().model_id, "gs://my-bucket/h3")
    with mock.patch.object(sys, "argv", ["prog", "--requests", "r.jsonl",
                                         "--model-id", "gs://my-bucket/h3"]):
      self.assertEqual(jax_server.parse_args().model_id, "gs://my-bucket/h3")

  def test_jax_loaders_and_qwen_guards_on_cpu(self):
    try:
      import jax
      import jax.numpy as jnp
      from flax import nnx
    except ImportError:
      self.skipTest("requires jax and flax")
    from diffusers_tpu.models.minimax_h3 import jax_dit, jax_text, jax_vision
    from diffusers_tpu.models.qwen3_vl import jax_text as qt, jax_vision as qv
    from diffusers_tpu.models.qwen_image_21 import jax_pipeline as qp, jax_vae as qvae

    flat = os.path.join(self.tmp, "qwen")
    os.makedirs(flat)
    with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
      for mod in (qt, qv, qp, qvae):
        self.assertEqual(mod.find_snapshot(flat), flat)

    mesh = jax.make_mesh((1,), ("tp",), devices=jax.devices("cpu")[:1])
    P = jax.sharding.PartitionSpec

    # Tiny DiT with adaln_temb streamed from mocked gs://.
    class _Lin(nnx.Module):
      def __init__(self, shape):
        self.weight = nnx.Param(jnp.zeros(shape, jnp.bfloat16))
        self.bias = nnx.Param(jnp.zeros((shape[0],), jnp.bfloat16))

    class _Adaln(nnx.Module):
      def __init__(self):
        self.linear = _Lin((6, 4))

    class _Block(nnx.Module):
      def __init__(self):
        self.adaln_proj = _Adaln()
        self.norm = nnx.Param(jnp.zeros((4,), jnp.float32))

    class _TinyDit(nnx.Module):
      def __init__(self):
        self.transformer_blocks = nnx.List([_Block()])

    class _Layer(nnx.Module):
      def __init__(self):
        self.w = nnx.Param(jnp.zeros((2, 2), jnp.bfloat16))

    class _TinyText(nnx.Module):
      def __init__(self):
        self.embed_tokens = nnx.Param(jnp.zeros((3, 2), jnp.bfloat16))
        self.layers = nnx.List([_Layer(), _Layer()])

    class _TinyVision(nnx.Module):
      def __init__(self):
        self.pos_embed = nnx.Param(jnp.zeros((2, 3), jnp.bfloat16))

    tf_uri = "gs://my-bucket/h3/transformer"
    te_uri = "gs://my-bucket/h3/text_encoder"
    mods, log = _make_fake_runai(
        files_by_uri={
            te_uri: {"model.safetensors.index.json": json.dumps({"weight_map": {
                "model.language_model.embed_tokens.weight": "s1.safetensors",
                "model.language_model.layers.0.w": "s1.safetensors",
                "model.language_model.layers.1.w": "s2.safetensors",
                "lm_head.weight": "s2.safetensors",
                "model.visual.pos_embed.weight": "s3.safetensors",
            }})},
        },
        shards_by_uri={
            tf_uri: [f"{tf_uri}/s1.safetensors", f"{tf_uri}/s2.safetensors"],
            te_uri: [f"{te_uri}/s1.safetensors", f"{te_uri}/s2.safetensors",
                     f"{te_uri}/s3.safetensors"],
        },
        tensors_by_shard={
            f"{tf_uri}/s1.safetensors": {
                "transformer_blocks.0.adaln_proj.linear.weight": torch.ones(6, 4, dtype=torch.bfloat16),
                "transformer_blocks.0.adaln_proj.linear.bias": torch.zeros(6, dtype=torch.bfloat16),
            },
            f"{tf_uri}/s2.safetensors": {
                "transformer_blocks.0.norm": torch.full((4,), 5.0, dtype=torch.float32),
            },
            f"{te_uri}/s1.safetensors": {
                "model.language_model.embed_tokens.weight": torch.ones(3, 2, dtype=torch.bfloat16),
                "model.language_model.layers.0.w": torch.full((2, 2), 2.0, dtype=torch.bfloat16),
            },
            f"{te_uri}/s3.safetensors": {
                "model.visual.pos_embed.weight": torch.full((2, 3), 7.0, dtype=torch.bfloat16),
            },
        },
    )
    with mock.patch.dict(sys.modules, mods), mock.patch.dict(
        os.environ, {"DT_GCS_META_CACHE": self.tmp}):
      dit_m = nnx.eval_shape(_TinyDit)
      with mock.patch.object(jax, "jit", side_effect=AssertionError("jit called in stream")):
        jax_dit.load_transformer(dit_m, tf_uri, mesh=mesh,
                                 adaln_temb=[np.ones((2, 4), np.float32)])
      mods_arr = jax_dit.ADALN_MODS.pop("last")
      self.assertEqual(mods_arr.shape, (1, 1, 2, 6))
      np.testing.assert_array_equal(
          np.asarray(dit_m.transformer_blocks[0].norm.value), np.full((4,), 5.0))
      # Single streamer call across both DiT shards.
      self.assertEqual(log["streams"][0]["paths"],
                       [f"{tf_uri}/s1.safetensors", f"{tf_uri}/s2.safetensors"])

      # jax_text with keep_layers=1 skips s2 (layer 1 + lm_head) and s3 (vision).
      txt_m = nnx.eval_shape(_TinyText)
      self.assertEqual(
          jax_text.load(txt_m, te_uri, mesh=mesh, spec_fn=lambda k, n: P(), keep_layers=1),
          2)
      self.assertEqual(log["streams"][1]["paths"], [f"{te_uri}/s1.safetensors"])
      self.assertEqual(log["streams"][1]["tensor_names"], frozenset({
          "model.language_model.embed_tokens.weight",
          "model.language_model.layers.0.w",
      }))

      # jax_vision reads only s3 (never touches s1/s2).
      vis_m = nnx.eval_shape(_TinyVision)
      self.assertEqual(
          jax_vision.load(vis_m, te_uri, mesh=mesh, spec_fn=lambda k, n: P()), 1)
      self.assertEqual(log["streams"][2]["paths"], [f"{te_uri}/s3.safetensors"])

  def test_ensure_gcs_project(self):
    def _clean_env(**extra):
      env = {
          k: v for k, v in os.environ.items()
          if k not in (
              "GOOGLE_CLOUD_PROJECT",
              "GCLOUD_PROJECT",
              "RUNAI_STREAMER_GCS_CREDENTIAL_FILE",
              "RUNAI_STREAMER_GCS_USE_ANONYMOUS_CREDENTIALS",
              "GCE_METADATA_HOST",
              "NO_GCE_CHECK",
          )
      }
      env.update(extra)
      return env

    def _fake_auth(default_ret=(object(), "my-project"), file_ret=(object(), "sa-project"),
                   err=None):
      m = types.ModuleType("google.auth")
      m.default = mock.Mock(side_effect=err) if err else mock.Mock(return_value=default_ret)
      m.load_credentials_from_file = mock.Mock(return_value=file_ret)
      return m

    import urllib.request

    # 1. Populated from ADC via require_runai_gcs() when unset, then latched.
    fa = _fake_auth()
    mods = {
        "runai_model_streamer": types.ModuleType("runai_model_streamer"),
        "runai_model_streamer_gcs": types.ModuleType("runai_model_streamer_gcs"),
        "runai_model_streamer_gcs.files.files": types.ModuleType(
            "runai_model_streamer_gcs.files.files"),
        "google.cloud.storage": types.ModuleType("google.cloud.storage"),
        "google.auth": fa,
    }
    with mock.patch.dict(os.environ, _clean_env(), clear=True), \
         mock.patch.dict(sys.modules, mods), \
         mock.patch.object(urllib.request, "build_opener") as bo:
      hub._GCS_PROJECT_CHECKED = False
      hub.require_runai_gcs()
      self.assertEqual(os.environ.get("GOOGLE_CLOUD_PROJECT"), "my-project")
      self.assertTrue(hub._GCS_PROJECT_CHECKED)
      self.assertEqual(fa.default.call_count, 1)
      bo.assert_not_called()

    # 2. Skipped when GOOGLE_CLOUD_PROJECT or GCLOUD_PROJECT is already set.
    for key in ("GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT"):
      fa = _fake_auth()
      with mock.patch.dict(os.environ, _clean_env(**{key: "preset"}), clear=True), \
           mock.patch.dict(sys.modules, {"google.auth": fa}), \
           mock.patch.object(urllib.request, "build_opener") as bo:
        hub._GCS_PROJECT_CHECKED = False
        hub._ensure_gcs_project()
        fa.default.assert_not_called()
        bo.assert_not_called()

    # 3. Uses load_credentials_from_file when credential file is set.
    fa = _fake_auth()
    with mock.patch.dict(
        os.environ, _clean_env(RUNAI_STREAMER_GCS_CREDENTIAL_FILE="/tmp/sa.json"),
        clear=True), mock.patch.dict(sys.modules, {"google.auth": fa}), \
         mock.patch.object(urllib.request, "build_opener") as bo:
      hub._GCS_PROJECT_CHECKED = False
      hub._ensure_gcs_project()
      fa.load_credentials_from_file.assert_called_once_with("/tmp/sa.json")
      fa.default.assert_not_called()
      bo.assert_not_called()
      self.assertEqual(os.environ.get("GOOGLE_CLOUD_PROJECT"), "sa-project")
      self.assertTrue(hub._GCS_PROJECT_CHECKED)

    # 4. Skipped for anonymous credentials.
    for val in ("1", "true", "TRUE"):
      fa = _fake_auth()
      with mock.patch.dict(
          os.environ, _clean_env(RUNAI_STREAMER_GCS_USE_ANONYMOUS_CREDENTIALS=val),
          clear=True), mock.patch.dict(sys.modules, {"google.auth": fa}), \
           mock.patch.object(urllib.request, "build_opener") as bo:
        hub._GCS_PROJECT_CHECKED = False
        hub._ensure_gcs_project()
        fa.default.assert_not_called()
        bo.assert_not_called()
        self.assertNotIn("GOOGLE_CLOUD_PROJECT", os.environ)

    # 5. Transient ADC/metadata failure is ignored and NOT latched so later
    #    calls can retry.
    for fa in (_fake_auth(default_ret=(object(), None)),
               _fake_auth(default_ret=(object(), "  ")),
               _fake_auth(err=RuntimeError("no adc"))):
      with mock.patch.dict(os.environ, _clean_env(), clear=True), \
           mock.patch.dict(sys.modules, {"google.auth": fa}), \
           mock.patch.object(urllib.request, "build_opener",
                             side_effect=OSError("unreachable")) as bo:
        hub._GCS_PROJECT_CHECKED = False
        hub._ensure_gcs_project()
        self.assertFalse(hub._GCS_PROJECT_CHECKED)
        hub._ensure_gcs_project()
        self.assertEqual(fa.default.call_count, 2)
        self.assertEqual(bo.call_count, 2)
        self.assertNotIn("GOOGLE_CLOUD_PROJECT", os.environ)

    # 6. Post-libtpu fallback: creds.project_id -> creds.quota_project_id,
    #    and overwrites empty/whitespace GOOGLE_CLOUD_PROJECT (not setdefault).
    for creds, preset, want in (
        (types.SimpleNamespace(project_id="cred-proj", quota_project_id="q-proj"),
         "", "cred-proj"),
        (types.SimpleNamespace(project_id=None, quota_project_id="q-proj"),
         "   ", "q-proj"),
    ):
      fa = _fake_auth(default_ret=(creds, None))
      with mock.patch.dict(os.environ, _clean_env(GOOGLE_CLOUD_PROJECT=preset),
                           clear=True), \
           mock.patch.dict(sys.modules, {"google.auth": fa}), \
           mock.patch.object(urllib.request, "build_opener") as bo:
        hub._GCS_PROJECT_CHECKED = False
        hub._ensure_gcs_project()
        self.assertEqual(os.environ.get("GOOGLE_CLOUD_PROJECT"), want)
        bo.assert_not_called()

    # 7. Zero-fork GCE metadata fallback (default & custom GCE_METADATA_HOST).
    class _FakeResp:
      def __init__(self, body, status=200):
        self._body = body
        self.status = status
      def read(self, _n=-1):
        return self._body
      def __enter__(self):
        return self
      def __exit__(self, *a):
        return False

    for extra, want_url, body, status, want_proj in (
        ({}, "http://metadata.google.internal/computeMetadata/v1/project/project-id",
         b"meta-proj\n", 200, "meta-proj"),
        ({"GCE_METADATA_HOST": "127.0.0.1:8080/", "GOOGLE_CLOUD_PROJECT": ""},
         "http://127.0.0.1:8080/computeMetadata/v1/project/project-id",
         b"custom-proj", 200, "custom-proj"),
        ({}, "http://metadata.google.internal/computeMetadata/v1/project/project-id",
         b"not-found", 404, None),
        ({}, "http://metadata.google.internal/computeMetadata/v1/project/project-id",
         b"bad\nline", 200, None),
    ):
      seen_req = {}
      def _open(req, timeout=None, _b=body, _s=status, _sr=seen_req):
        _sr["url"] = req.full_url
        _sr["headers"] = {k.lower(): v for k, v in req.header_items()}
        _sr["timeout"] = timeout
        return _FakeResp(_b, _s)
      opener = types.SimpleNamespace(open=_open)
      fa = _fake_auth(default_ret=(
          types.SimpleNamespace(project_id=None, quota_project_id=None), None))
      with mock.patch.dict(os.environ, _clean_env(**extra), clear=True), \
           mock.patch.dict(sys.modules, {"google.auth": fa}), \
           mock.patch.object(urllib.request, "build_opener", return_value=opener):
        hub._GCS_PROJECT_CHECKED = False
        hub._ensure_gcs_project()
        self.assertEqual(seen_req["url"], want_url)
        self.assertEqual(seen_req["headers"].get("metadata-flavor"), "Google")
        self.assertEqual(seen_req["timeout"], 2.0)
        self.assertEqual(os.environ.get("GOOGLE_CLOUD_PROJECT"), want_proj)

    # 8. NO_GCE_CHECK skips the metadata HTTP call and latches.
    for val in ("1", "true", "TRUE"):
      fa = _fake_auth(default_ret=(object(), None))
      with mock.patch.dict(os.environ, _clean_env(NO_GCE_CHECK=val), clear=True), \
           mock.patch.dict(sys.modules, {"google.auth": fa}), \
           mock.patch.object(urllib.request, "build_opener") as bo:
        hub._GCS_PROJECT_CHECKED = False
        hub._ensure_gcs_project()
        hub._ensure_gcs_project()
        self.assertTrue(hub._GCS_PROJECT_CHECKED)
        self.assertEqual(fa.default.call_count, 1)
        bo.assert_not_called()
        self.assertNotIn("GOOGLE_CLOUD_PROJECT", os.environ)

    # 9. _gcs_client() ensures project and honors anonymous / credential file.
    fake_storage = types.ModuleType("google.cloud.storage")
    seen_calls = []
    class _FakeClient:
      def __new__(cls, **kw):
        seen_calls.append((os.environ.get("GOOGLE_CLOUD_PROJECT"), kw))
        return "cli"
      @classmethod
      def create_anonymous_client(cls):
        seen_calls.append(("anon", {}))
        return "anon-cli"
    fake_storage.Client = _FakeClient
    fake_cloud = types.ModuleType("google.cloud")
    fake_cloud.storage = fake_storage
    sa_creds = object()
    fa = _fake_auth(
        default_ret=(types.SimpleNamespace(project_id=None, quota_project_id="cli-proj"), None),
        file_ret=(sa_creds, "sa-proj"),
    )
    gc_mods = {
        "google.auth": fa,
        "google.cloud": fake_cloud,
        "google.cloud.storage": fake_storage,
    }
    with mock.patch.dict(os.environ, _clean_env(), clear=True), \
         mock.patch.dict(sys.modules, gc_mods), \
         mock.patch.object(urllib.request, "build_opener") as bo:
      hub._GCS_PROJECT_CHECKED = False
      safetensors_io._gcs_client.cache_clear()
      self.assertEqual(safetensors_io._gcs_client(), "cli")
      self.assertEqual(seen_calls, [("cli-proj", {})])
      bo.assert_not_called()
    with mock.patch.dict(
        os.environ, _clean_env(RUNAI_STREAMER_GCS_USE_ANONYMOUS_CREDENTIALS="1"),
        clear=True), mock.patch.dict(sys.modules, gc_mods), \
         mock.patch.object(urllib.request, "build_opener") as bo:
      safetensors_io._gcs_client.cache_clear()
      self.assertEqual(safetensors_io._gcs_client(), "anon-cli")
      self.assertEqual(seen_calls[-1], ("anon", {}))
      bo.assert_not_called()
    with mock.patch.dict(
        os.environ, _clean_env(RUNAI_STREAMER_GCS_CREDENTIAL_FILE="/tmp/sa.json"),
        clear=True), mock.patch.dict(sys.modules, gc_mods), \
         mock.patch.object(urllib.request, "build_opener") as bo:
      hub._GCS_PROJECT_CHECKED = False
      safetensors_io._gcs_client.cache_clear()
      self.assertEqual(safetensors_io._gcs_client(), "cli")
      self.assertEqual(
          seen_calls[-1],
          ("sa-proj", {"credentials": sa_creds, "project": "sa-proj"}))
      bo.assert_not_called()

  def test_stage_metadata_refresh_once_per_local_launch(self):
    files = {"gs://my-bucket/h3": {"config.json": '{"v": 1}'}}
    mods, log = _make_fake_runai(files_by_uri=files)
    with mock.patch.dict(sys.modules, mods), mock.patch.dict(
        os.environ, {"DT_GCS_META_CACHE": self.tmp, "DT_GCS_META_REFRESH": "0",
                     "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "0",
                     "TORCHELASTIC_RUN_ID": "run-a"}):
      hub.stage_metadata("gs://my-bucket/h3")
      self.assertEqual(len(log["pulls"]), 1)
      # Simulate two sibling ranks in run-b both starting with REFRESH=1.
      with mock.patch.dict(os.environ, {"DT_GCS_META_REFRESH": "1",
                                        "TORCHELASTIC_RUN_ID": "run-b"}):
        hub._STAGED_META.clear(); hub._REFRESHED.clear()
        hub.stage_metadata("gs://my-bucket/h3")
        with mock.patch.dict(os.environ, {"LOCAL_RANK": "1"}):
          hub._STAGED_META.clear(); hub._REFRESHED.clear()
          hub.stage_metadata("gs://my-bucket/h3")
        self.assertEqual(len(log["pulls"]), 2)
      # A fresh launch run-c refreshes again.
      with mock.patch.dict(os.environ, {"DT_GCS_META_REFRESH": "1",
                                        "TORCHELASTIC_RUN_ID": "run-c"}):
        hub._STAGED_META.clear(); hub._REFRESHED.clear()
        hub.stage_metadata("gs://my-bucket/h3")
        self.assertEqual(len(log["pulls"]), 3)

  def _run_shared(self, world, mode="ok"):
    stage_dir = tempfile.mkdtemp(prefix=f"stage_{mode}_", dir=self.tmp)
    store_path = os.path.join(self.tmp, f"store_{os.path.basename(stage_dir)}")
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_shared_worker,
                    args=(r, world, stage_dir, store_path, q, mode))
        for r in range(world)
    ]
    results = {}
    try:
      for p in procs:
        p.start()
      for _ in range(world):
        item = q.get(timeout=25)
        results[item[0]] = item[1:]
      for p in procs:
        p.join(timeout=10)
        self.assertEqual(p.exitcode, 0)
    finally:
      for p in procs:
        if p.is_alive():
          p.kill()
          p.join()
      q.close()
      q.join_thread()
    return stage_dir, results

  def test_stream_tensors_shared_multiprocess(self):
    stage_dir, results = self._run_shared(4, mode="ok")
    expected = {
        k: _tensor_digest(v)
        for shard in _shared_test_tensors().values()
        for k, v in shard.items()
    }
    expected2 = {k: expected[k] for k in ("f32", "bf16", "f8e4m3", "scalar", "i8")}
    statuses = {r: results[r][0] for r in range(4)}
    self.assertEqual(statuses, {r: "ok" for r in range(4)}, statuses)
    for r in range(4):
      status, owned_flags, seen_files, nw_warnings, closed_ok, got, got2 = results[r]
      self.assertEqual(status, "ok", f"rank {r}: {status}")
      # Only local rank 0 streams from GCS, always with owned=False.
      self.assertEqual(owned_flags, [False, False] if r == 0 else [])
      # Backing file is already unlinked while streaming (even after grow).
      self.assertEqual(seen_files, [])
      self.assertEqual(nw_warnings, 0)
      # Every mm.close() (grow + call 1 exit + call 2 exit) succeeded immediately.
      self.assertEqual(closed_ok, [True, True, True], f"rank {r}: {closed_ok}")
      self.assertEqual(got, expected)
      self.assertEqual(got2, expected2)
    self.assertEqual(os.listdir(stage_dir), [])

    # _local_gloo_group: uninitialized, single-host gloo reuse, multi-host
    # identical-order creation + caching + global src rank, and explicit group.
    import torch.distributed as dist
    safetensors_io._LOCAL_GLOO_CACHE = None
    try:
      with mock.patch.object(dist, "is_initialized", return_value=False):
        with self.assertRaisesRegex(RuntimeError, "initialized"):
          safetensors_io._local_gloo_group(0, 8, 30.0)
      world_pg = object()
      with mock.patch.object(dist, "is_available", return_value=True), \
           mock.patch.object(dist, "is_initialized", return_value=True), \
           mock.patch.object(dist, "group", types.SimpleNamespace(WORLD=world_pg)), \
           mock.patch.object(dist, "get_rank", return_value=2), \
           mock.patch.object(dist, "get_world_size", return_value=8), \
           mock.patch.object(dist, "get_backend", return_value="gloo"), \
           mock.patch.object(dist, "new_group") as ng:
        self.assertEqual(safetensors_io._local_gloo_group(2, 8, 30.0), (world_pg, 0))
        with self.assertRaisesRegex(ValueError, "rank == LOCAL_RANK"):
          safetensors_io._local_gloo_group(3, 8, 30.0)
        ng.assert_not_called()
      created = []
      def _fake_ng(ranks=None, backend=None, timeout=None):
        created.append((ranks, backend, timeout))
        return f"pg-{ranks[0]}"
      with mock.patch.object(dist, "is_available", return_value=True), \
           mock.patch.object(dist, "is_initialized", return_value=True), \
           mock.patch.object(dist, "group", types.SimpleNamespace(WORLD=world_pg)), \
           mock.patch.object(dist, "get_rank",
                             side_effect=lambda g=None: 2 if g == "custom" else 10), \
           mock.patch.object(dist, "get_world_size",
                             side_effect=lambda g=None: 8 if g == "custom" else 16), \
           mock.patch.object(dist, "get_backend", return_value="tpu_dist"), \
           mock.patch.object(dist, "new_group", side_effect=_fake_ng), \
           mock.patch.object(dist, "get_global_rank", return_value=8):
        self.assertEqual(safetensors_io._local_gloo_group(2, 8, 45.0), ("pg-8", 8))
        self.assertEqual(safetensors_io._local_gloo_group(2, 8, 45.0), ("pg-8", 8))
        td = datetime.timedelta(seconds=45.0)
        self.assertEqual(created, [
            (list(range(0, 8)), "gloo", td),
            (list(range(8, 16)), "gloo", td),
        ])
        self.assertEqual(
            safetensors_io._local_gloo_group(2, 8, 45.0, group="custom"),
            ("custom", 8))
        with self.assertRaisesRegex(ValueError, "does not match"):
          safetensors_io._local_gloo_group(2, 8, 45.0, group="bad")
    finally:
      safetensors_io._LOCAL_GLOO_CACHE = None

    # _stage_root checks /dev/shm .free (256 MiB margin) and enforces free
    # space on both the tmpdir fallback and explicit DT_GCS_STAGE_DIR.
    env = {k: v for k, v in os.environ.items() if k != "DT_GCS_STAGE_DIR"}
    tiny = types.SimpleNamespace(total=1 << 40, used=0, free=32 << 20)
    low = types.SimpleNamespace(total=1 << 40, used=0, free=200 << 20)
    high = types.SimpleNamespace(total=1 << 40, used=0, free=512 << 20)
    with mock.patch.dict(os.environ, env, clear=True), \
         mock.patch.object(os.path, "isdir", return_value=True), \
         mock.patch.object(os, "access", return_value=True):
      with mock.patch.object(
          shutil, "disk_usage",
          side_effect=lambda p: low if p == "/dev/shm" else high):
        self.assertEqual(safetensors_io._stage_root(1 << 20), tempfile.gettempdir())
      with mock.patch.object(shutil, "disk_usage", return_value=high):
        self.assertEqual(safetensors_io._stage_root(1 << 20), "/dev/shm")
      with mock.patch.object(shutil, "disk_usage", return_value=tiny):
        with self.assertRaisesRegex(OSError, "insufficient free space"):
          safetensors_io._stage_root(1 << 20)
    custom_dir = os.path.join(self.tmp, "custom_stage")
    with mock.patch.dict(os.environ, dict(env, DT_GCS_STAGE_DIR=custom_dir), clear=True):
      with mock.patch.object(shutil, "disk_usage", return_value=tiny):
        with self.assertRaisesRegex(OSError, "insufficient free space"):
          safetensors_io._stage_root(1 << 20)
      with mock.patch.object(
          shutil, "disk_usage",
          return_value=types.SimpleNamespace(total=1 << 40, used=0, free=(2 << 30) + (100 << 20))):
        with self.assertRaisesRegex(OSError, "insufficient free space"):
          safetensors_io._stage_root(2 << 30)
      with mock.patch.object(shutil, "disk_usage", return_value=high):
        self.assertEqual(safetensors_io._stage_root(1 << 20), custom_dir)

  def test_stream_tensors_shared_failure_propagation(self):
    # Rank 0 fails mid-stream: followers fail fast with rank 0's error, no leaks.
    stage0, res0 = self._run_shared(4, mode="fail_rank0")
    self.assertTrue(res0[0][0].startswith("RuntimeError: gcs boom"), res0[0][0])
    for r in (1, 2, 3):
      self.assertTrue(
          res0[r][0].startswith(
              "RuntimeError: GCS shared stream aborted: local rank 0: RuntimeError: gcs boom"),
          res0[r][0])
      self.assertEqual(res0[r][1], [])
    self.assertEqual(os.listdir(stage0), [])

    # Rank 0 fails creating the shared slot: follower fails fast, no leaks.
    stage_o, res_o = self._run_shared(2, mode="fail_rank0_open")
    self.assertTrue(res_o[0][0].startswith("OSError: no space"), res_o[0][0])
    self.assertTrue(
        res_o[1][0].startswith(
            "RuntimeError: GCS shared stream aborted: local rank 0: OSError: no space"),
        res_o[1][0])
    self.assertEqual(os.listdir(stage_o), [])

    # Either rank fails mmap inside _open_shared_mmap: peer aborts fast before
    # rank 0 unlinks the file, no hang and no leaks.
    for mode, bad, peer in (("fail_rank0_mmap", 0, 1), ("fail_rank1_mmap", 1, 0)):
      stage_m, res_m = self._run_shared(2, mode=mode)
      self.assertTrue(res_m[bad][0].startswith("OSError: mmap boom"), res_m[bad][0])
      self.assertTrue(
          res_m[peer][0].startswith(
              "RuntimeError: GCS shared stream aborted: a sibling local rank failed to map"),
          res_m[peer][0])
      self.assertEqual(os.listdir(stage_m), [])

    # Follower fails mid-batch (owned=False): unmasked error, rank 0 aborts fast.
    stage1, res1 = self._run_shared(2, mode="fail_rank1")
    self.assertTrue(res1[1][0].startswith("RuntimeError: follower boom"), res1[1][0])
    self.assertEqual(res1[1][4], [False])
    self.assertTrue(
        res1[0][0].startswith(
            "RuntimeError: GCS shared stream aborted: a sibling local rank failed"),
        res1[0][0])
    self.assertEqual(os.listdir(stage1), [])

  def test_load_torch_model_from_gcs_keep_fp32_and_tp_slice(self):
    try:
      import accelerate  # noqa: F401
    except ImportError:
      self.skipTest("requires accelerate")
    from diffusers_tpu.backends import tp_h3

    class _Attn(torch.nn.Module):
      def __init__(self):
        super().__init__()
        self.heads = 4
        self.inner_dim = 8
        self.to_q = torch.nn.Linear(4, 8)
        self.to_k = torch.nn.Linear(4, 8)
        self.to_v = torch.nn.Linear(4, 8)
        self.to_out = torch.nn.ModuleList([torch.nn.Linear(8, 4)])

    class _Act(torch.nn.Module):
      def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 16)  # SwiGLU halves=2

    class _FF(torch.nn.Module):
      def __init__(self):
        super().__init__()
        self.net = torch.nn.ModuleList([_Act(), torch.nn.Identity(), torch.nn.Linear(8, 4)])

    class _Adaln(torch.nn.Module):
      def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 12)

    class _Block(torch.nn.Module):
      def __init__(self):
        super().__init__()
        self.attn = _Attn()
        self.ff = _FF()
        self.adaln_proj = _Adaln()

    class _FakeDit(torch.nn.Module):
      _keep_in_fp32_modules = ["proj_in", "norm_out"]

      def __init__(self, n_blocks=2):
        super().__init__()
        self.proj_in = torch.nn.Linear(4, 4)
        self.norm_out = torch.nn.Parameter(torch.ones(4))
        self.register_buffer("inv_freq", torch.linspace(1.0, 0.1, 4, dtype=torch.float32),
                             persistent=False)
        self.transformer_blocks = torch.nn.ModuleList([_Block() for _ in range(n_blocks)])

      @classmethod
      def load_config(cls, path, local_files_only=False):
        assert local_files_only is True
        with open(os.path.join(path, "config.json")) as f:
          return json.load(f)

      @classmethod
      def from_config(cls, cfg):
        return cls(n_blocks=cfg["n_blocks"])

    torch.manual_seed(11)
    src = _FakeDit(n_blocks=2)
    # Ensure proj_in has non-zero low-16 fp32 bits to verify no bf16 rounding.
    src.proj_in.weight.data.fill_(1.2345678)
    sd = {k: v.detach().clone() for k, v in src.state_dict().items()}
    s1_t = {k: v for k, v in sd.items() if not k.startswith("transformer_blocks.1.")}
    s2_t = {k: v for k, v in sd.items() if k.startswith("transformer_blocks.1.")}
    wm = {**{k: "s1.safetensors" for k in s1_t}, **{k: "s2.safetensors" for k in s2_t}}
    uri = "gs://my-bucket/dit"
    mods, log = _make_fake_runai(
        files_by_uri={uri: {
            "config.json": json.dumps({"n_blocks": 2}),
            "diffusion_pytorch_model.safetensors.index.json": json.dumps({"weight_map": wm}),
        }},
        # Include an unindexed consolidated file to verify index.json dedup.
        shards_by_uri={uri: [
            f"{uri}/consolidated.safetensors",
            f"{uri}/s1.safetensors",
            f"{uri}/s2.safetensors",
        ]},
        tensors_by_shard={
            f"{uri}/consolidated.safetensors": {"dup.weight": torch.zeros(1)},
            f"{uri}/s1.safetensors": s1_t,
            f"{uri}/s2.safetensors": s2_t,
        },
    )
    lora_a = torch.randn(2, 4)
    lora_b = torch.randn(8, 2)
    lora_key = "transformer_blocks.0.attn.to_q.weight"

    with mock.patch.dict(sys.modules, mods), mock.patch.dict(
        os.environ, {"DT_GCS_META_CACHE": self.tmp}):
      for r in (0, 1):
        # Reference: full load -> bf16/fp32 -> LoRA merge -> shard_transformer.
        ref = safetensors_io.load_torch_model_from_gcs(
            _FakeDit, uri, dtype=torch.bfloat16, shared=False)
        self.assertEqual(log["streams"][-1]["paths"],
                         [f"{uri}/s1.safetensors", f"{uri}/s2.safetensors"])
        self.assertFalse(log["streams"][-1]["owned"])
        self.assertFalse(ref.training)
        self.assertEqual(ref.proj_in.weight.dtype, torch.float32)
        self.assertTrue(torch.equal(ref.proj_in.weight, src.proj_in.weight))
        self.assertEqual(ref.norm_out.dtype, torch.float32)
        self.assertEqual(ref.inv_freq.dtype, torch.float32)
        self.assertEqual(ref.inv_freq.device.type, "cpu")
        self.assertEqual(ref.transformer_blocks[0].attn.to_q.weight.dtype, torch.bfloat16)
        del ref.transformer_blocks[1:]
        with torch.no_grad():
          w = ref.transformer_blocks[0].attn.to_q.weight
          w.copy_((w.float() + 2.0 * (lora_b @ lora_a)).to(w.dtype))
        tp_h3.shard_transformer(ref, r, 2, lambda x: x, all_gather=lambda x, dim=-1: x)

        # Streamed: drop block 1 + pre-slice meta + merge LoRA in-stream + attach hooks.
        def _prep(m, _r=r):
          del m.transformer_blocks[1:]
          tp_h3.shard_transformer(m, _r, 2, None, shard_adaln=True)

        def _xfm(m, name, t):
          if name == lora_key:
            with torch.no_grad():
              t = (t.float() + 2.0 * (lora_b @ lora_a)).to(t.dtype)
          return tp_h3.slice_tp_tensor(m, name, t)

        got = safetensors_io.load_torch_model_from_gcs(
            _FakeDit, uri, dtype=torch.bfloat16,
            prepare_fn=_prep, transform_fn=_xfm, shared=False)
        # Block 1 shard s2 was skipped entirely.
        self.assertEqual(log["streams"][-1]["paths"], [f"{uri}/s1.safetensors"])
        calls = []
        tp_h3.shard_transformer(
            got, r, 2,
            lambda x: (calls.append("ar"), x)[1],
            all_gather=lambda x, dim=-1: (calls.append("ag"), x)[1],
        )
        self.assertEqual(got.transformer_blocks[0].attn.heads, 2)
        self.assertEqual(got.transformer_blocks[0].attn.inner_dim, 4)
        for (kn, pr), (_, pg) in zip(ref.named_parameters(), got.named_parameters()):
          self.assertEqual(pr.dtype, pg.dtype, kn)
          self.assertTrue(torch.equal(pr, pg), kn)
          self.assertEqual(pg.untyped_storage().nbytes(), pg.nbytes, kn)
        got.transformer_blocks[0].attn.to_out[0](torch.zeros(1, 4, dtype=torch.bfloat16))
        got.transformer_blocks[0].adaln_proj.linear(torch.zeros(1, 4, dtype=torch.bfloat16))
        self.assertEqual(calls, ["ar", "ag"])

      # Unsliced tensors backed by a torch.from_numpy slice of a larger ring
      # slot must be detached so the underlying numpy slot can be freed.
      import gc
      import weakref
      orig_pi = s1_t["proj_in.weight"]
      slot = np.zeros(1 << 20, dtype=np.uint8)
      slot_ref = weakref.ref(slot)
      raw_pi = orig_pi.detach().numpy().view(np.uint8).reshape(-1)
      slot[:raw_pi.nbytes] = raw_pi
      s1_t["proj_in.weight"] = torch.from_numpy(
          slot[:raw_pi.nbytes]).view(orig_pi.dtype).reshape(orig_pi.shape)
      self.assertEqual(s1_t["proj_in.weight"].untyped_storage().nbytes(),
                       orig_pi.nbytes)
      del slot, raw_pi
      real_stream = safetensors_io.stream_tensors
      def _direct_stream(shards, framework="pt", tensor_names=None, owned=True):
        self.assertFalse(owned)
        yield from real_stream(
            shards, framework=framework, tensor_names=tensor_names, owned=True)
      with mock.patch.object(safetensors_io, "stream_tensors",
                             side_effect=_direct_stream):
        detached = safetensors_io.load_torch_model_from_gcs(
            _FakeDit, uri, dtype=torch.bfloat16, shared=False)
      self.assertTrue(torch.equal(detached.proj_in.weight, orig_pi))
      s1_t["proj_in.weight"] = orig_pi
      gc.collect()
      self.assertIsNone(slot_ref())

      # Followers (shared=True, LOCAL_RANK=1) also detach owned=False mmap views
      # (including a raw sub-slice returned via torch.from_numpy).
      slot2 = np.zeros(1 << 20, dtype=np.uint8)
      slot2_ref = weakref.ref(slot2)
      raw_pi2 = orig_pi.detach().numpy().view(np.uint8).reshape(-1)
      slot2[64:64 + raw_pi2.nbytes] = raw_pi2
      s1_t["proj_in.weight"] = torch.from_numpy(
          slot2[64:64 + raw_pi2.nbytes]).view(orig_pi.dtype).reshape(orig_pi.shape)
      del slot2, raw_pi2
      def _fake_shared(shards, framework="pt", tensor_names=None, owned=True,
                       max_tensor_bytes=0):
        self.assertFalse(owned)
        self.assertGreater(max_tensor_bytes, 0)
        yield from real_stream(
            shards, framework=framework, tensor_names=tensor_names, owned=True)
      with mock.patch.dict(os.environ, {"LOCAL_RANK": "1", "LOCAL_WORLD_SIZE": "2"}), \
           mock.patch.object(safetensors_io, "stream_tensors_shared",
                             side_effect=_fake_shared):
        fol = safetensors_io.load_torch_model_from_gcs(
            _FakeDit, uri, dtype=torch.bfloat16, shared=True,
            transform_fn=lambda _m, k, t: (
                torch.from_numpy(t.numpy()) if k == "proj_in.weight" else t))
      self.assertTrue(torch.equal(fol.proj_in.weight, orig_pi))
      s1_t["proj_in.weight"] = orig_pi
      gc.collect()
      self.assertIsNone(slot2_ref())

      # _iter_leader_stream defaults/floors RUNAI_STREAMER_MEMORY_LIMIT when
      # unset/empty, restores it, preserves explicit values, and retries once
      # on RunaiStreamerMemoryLimitException using _probe_max_tensor_bytes.
      dflt = str(safetensors_io._DEFAULT_SHARED_MEMORY_LIMIT)
      for preset, max_tb, want_seen in (
          (None, 0, dflt),
          ("", 0, dflt),
          (None, 20 << 30, str(20 << 30)),
          ("0", 20 << 30, "0"),
          ("8589934592", 20 << 30, "8589934592"),
      ):
        seen_lim = []
        def _fake_st(_shards, framework="pt", tensor_names=None, owned=True,
                     _sl=seen_lim):
          self.assertFalse(owned)
          _sl.append(os.environ.get("RUNAI_STREAMER_MEMORY_LIMIT"))
          yield "x", torch.ones(2, dtype=torch.float32)
        env = {k: v for k, v in os.environ.items()
               if k != "RUNAI_STREAMER_MEMORY_LIMIT"}
        if preset is not None:
          env["RUNAI_STREAMER_MEMORY_LIMIT"] = preset
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch.object(safetensors_io, "stream_tensors", side_effect=_fake_st):
          items = list(safetensors_io._iter_leader_stream(
              ["gs://my-bucket/s.safetensors"], None, max_tb))
          self.assertEqual(len(items), 1)
          self.assertEqual(seen_lim, [want_seen])
          self.assertEqual(os.environ.get("RUNAI_STREAMER_MEMORY_LIMIT"), preset)

      class RunaiStreamerMemoryLimitException(Exception):
        pass

      seen_retry = []
      def _retry_st(_shards, framework="pt", tensor_names=None, owned=True):
        cur = int(os.environ["RUNAI_STREAMER_MEMORY_LIMIT"])
        seen_retry.append(cur)
        if cur != 0 and cur < (24 << 30):
          raise RunaiStreamerMemoryLimitException("too small")
        yield "x", torch.ones(1)
      env = {k: v for k, v in os.environ.items()
             if k != "RUNAI_STREAMER_MEMORY_LIMIT"}
      with mock.patch.dict(os.environ, env, clear=True), \
           mock.patch.object(safetensors_io, "stream_tensors", side_effect=_retry_st), \
           mock.patch.object(safetensors_io, "_probe_max_tensor_bytes",
                             return_value=24 << 30):
        self.assertEqual(
            len(list(safetensors_io._iter_leader_stream(["gs://my-bucket/s"], None))), 1)
        self.assertEqual(seen_retry, [16 << 30, 24 << 30])
        self.assertNotIn("RUNAI_STREAMER_MEMORY_LIMIT", os.environ)
      seen_retry.clear()
      with mock.patch.dict(os.environ, env, clear=True), \
           mock.patch.object(safetensors_io, "stream_tensors", side_effect=_retry_st), \
           mock.patch.object(safetensors_io, "_probe_max_tensor_bytes",
                             side_effect=ImportError("api changed")):
        self.assertEqual(
            len(list(safetensors_io._iter_leader_stream(["gs://my-bucket/s"], None))), 1)
        self.assertEqual(seen_retry, [16 << 30, 0])
        self.assertNotIn("RUNAI_STREAMER_MEMORY_LIMIT", os.environ)
      with mock.patch.dict(os.environ, dict(env, RUNAI_STREAMER_MEMORY_LIMIT="1024"),
                           clear=True), \
           mock.patch.object(safetensors_io, "stream_tensors", side_effect=_retry_st):
        with self.assertRaises(RunaiStreamerMemoryLimitException):
          list(safetensors_io._iter_leader_stream(["gs://my-bucket/s"], None))

      # Unexpected and missing keys fail loudly.
      s1_t["bogus.weight"] = torch.zeros(1)
      with self.assertRaisesRegex(ValueError, "unexpected checkpoint key"):
        safetensors_io.load_torch_model_from_gcs(_FakeDit, uri, dtype=torch.bfloat16, shared=False)
      del s1_t["bogus.weight"]
      saved = s1_t.pop("norm_out")
      with self.assertRaisesRegex(ValueError, "missing 1 checkpoint keys"):
        safetensors_io.load_torch_model_from_gcs(_FakeDit, uri, dtype=torch.bfloat16, shared=False)
      s1_t["norm_out"] = saved

    # tie_weights() forgives a tied meta param, NOT a missing persistent CPU buffer.
    class _FakeTied(torch.nn.Module):
      def __init__(self):
        super().__init__()
        self.embed = torch.nn.Linear(2, 2, bias=False)
        self.lm_head = torch.nn.Linear(2, 2, bias=False)
        self.register_buffer("scale", torch.ones(2), persistent=True)

      @classmethod
      def _from_config(cls, cfg, dtype=None):
        return cls()

      def tie_weights(self):
        self.lm_head.weight = self.embed.weight

    tied_uri = "gs://my-bucket/tied"
    tied_t = {
        "embed.weight": torch.full((2, 2), 2.0),
        "scale": torch.full((2,), 5.0),
    }
    tied_mods, _ = _make_fake_runai(
        files_by_uri={tied_uri: {"config.json": "{}"}},
        shards_by_uri={tied_uri: [f"{tied_uri}/m.safetensors"]},
        tensors_by_shard={f"{tied_uri}/m.safetensors": tied_t},
    )
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoConfig = types.SimpleNamespace(
        from_pretrained=lambda *a, **kw: types.SimpleNamespace(tie_word_embeddings=True))
    tied_mods["transformers"] = fake_tf
    with mock.patch.dict(sys.modules, tied_mods), mock.patch.dict(
        os.environ, {"DT_GCS_META_CACHE": self.tmp}):
      tm = safetensors_io.load_torch_model_from_gcs(_FakeTied, tied_uri, shared=False)
      self.assertIs(tm.lm_head.weight, tm.embed.weight)
      self.assertTrue(torch.equal(tm.scale, torch.full((2,), 5.0)))
      del tied_t["scale"]
      with self.assertRaisesRegex(ValueError, r"missing 1 checkpoint keys.*\['scale'\]"):
        safetensors_io.load_torch_model_from_gcs(_FakeTied, tied_uri, shared=False)

    # prepare_text_gather + slice_tp_tensor + peek_tp_rank_size.
    class _Enc(torch.nn.Module):
      def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(1024, 1024, bias=False)])

    with torch.device("meta"):
      enc = _Enc().to(torch.bfloat16)  # 2 MiB >= 1 MiB threshold
    self.assertEqual(tp_h3.prepare_text_gather(enc, 1, 4), 1)
    self.assertEqual(tuple(enc.layers[0].weight.shape), (256, 1024))
    self.assertEqual(enc.layers[0]._dt_gather_spec["weight"],
                     (1, 4, torch.Size([1024, 1024])))
    full_w = torch.arange(1024 * 1024, dtype=torch.bfloat16).reshape(1024, 1024)
    sl = tp_h3.slice_tp_tensor(enc, "layers.0.weight", full_w)
    self.assertTrue(torch.equal(sl, full_w[256:512]))
    self.assertEqual(sl.untyped_storage().nbytes(), sl.nbytes)

    with mock.patch.object(tp_h3, "_PARALLEL_2D_STATE", None):
      with mock.patch.dict(os.environ, {"RANK": "5", "WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8"}):
        self.assertEqual(tp_h3.peek_tp_rank_size(), (5, 8))
      with mock.patch.dict(os.environ, {"RANK": "11", "WORLD_SIZE": "16", "LOCAL_WORLD_SIZE": "8"}):
        self.assertEqual(tp_h3.peek_tp_rank_size(), (3, 8))

  def test_h3_image_fallback_offline_and_diffusers_subdirs(self):
    from diffusers_tpu.backends import torchtpu_h3, torchtpu_h3_image
    from diffusers_tpu.models.minimax_h3 import jax_image_pipeline

    empty_hf = os.path.join(self.tmp, "empty_hf")
    os.makedirs(empty_hf)
    img_uri = "gs://my-bucket/MiniMax-H3-Image"
    base_uri = "gs://my-bucket/MiniMax-H3"
    mods, _ = _make_fake_runai(
        files_by_uri={img_uri: {
            "text_encoder/config.json": "{}",
            "text_encoder/model.safetensors.index.json": '{"weight_map": {"a": "m.safetensors"}}',
            "transformer/config.json": "{}",
            "transformer_diffusers/config.json": '{"diffusers": true}',
            "vae/config.json": "{}",
            "vae_diffusers/config.json": '{"diffusers": true}',
        }},
        shards_by_uri={
            f"{img_uri}/text_encoder": [],  # config/index only, zero .safetensors
            f"{base_uri}/text_encoder": [f"{base_uri}/text_encoder/model-00001.safetensors"],
        },
    )
    mods["huggingface_hub"] = None
    with mock.patch.dict(sys.modules, mods), mock.patch.dict(
        os.environ, {"HF_HOME": empty_hf, "HF_HUB_OFFLINE": "1",
                     "DT_GCS_META_CACHE": os.path.join(self.tmp, "meta")}):
      img_snap, text_dir = jax_image_pipeline._resolve_snapshots(
          img_uri + "/", base_uri + "/", allow_gcs=True)
      self.assertEqual(img_snap, img_uri)
      self.assertEqual(text_dir, f"{base_uri}/text_encoder")
      meta = hub.stage_metadata(img_snap)
      self.assertTrue(os.path.isdir(os.path.join(meta, "transformer_diffusers")))
      self.assertTrue(os.path.isdir(os.path.join(meta, "vae_diffusers")))
      self.assertEqual(os.listdir(empty_hf), [])

    with mock.patch.object(sys, "argv", ["prog", "--model-id", base_uri]):
      self.assertEqual(torchtpu_h3.parse_args().model_id, base_uri)
    with mock.patch.object(sys, "argv", ["prog", "--model-id", img_uri,
                                         "--text-model-id", base_uri]):
      a = torchtpu_h3_image.parse_args()
      self.assertEqual((a.model_id, a.text_model_id), (img_uri, base_uri))

  def test_aot_dit_persist_salt_ignores_dt_gcs(self):
    from diffusers_tpu.backends import aot_dit

    orig_salt = aot_dit._SALT
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("DT_GCS_")}
    base_env["DT_SPMD_SAFE"] = "1"
    gcs_env = dict(base_env, **{
        "DT_GCS_META_CACHE": "/tmp/a",
        "DT_GCS_META_REFRESH": "1",
        "DT_GCS_STAGE_DIR": "/dev/shm/custom",
        "DT_GCS_STAGE_SLOT_MIB": "512",
        "DT_GCS_STAGE_TIMEOUT": "120",
    })
    try:
      # Prime once so one-time module imports inside _persist_salt() (e.g.
      # JAX/libtpu appending to LIBTPU_INIT_ARGS) do not skew s0 vs s1.
      with mock.patch.dict(os.environ, base_env, clear=True):
        aot_dit._SALT = None
        aot_dit._persist_salt()
      with mock.patch.dict(os.environ, base_env, clear=True):
        aot_dit._SALT = None
        s0 = aot_dit._persist_salt()
      with mock.patch.dict(os.environ, gcs_env, clear=True):
        aot_dit._SALT = None
        s1 = aot_dit._persist_salt()
      with mock.patch.dict(os.environ, dict(base_env, DT_SPMD_SAFE="0"), clear=True):
        aot_dit._SALT = None
        s2 = aot_dit._persist_salt()
      self.assertEqual(s0, s1)
      self.assertNotEqual(s0, s2)
    finally:
      aot_dit._SALT = orig_salt


if __name__ == "__main__":
  unittest.main()
