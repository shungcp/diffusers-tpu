"""Locating model snapshots: local dirs, HF cache, and optional `gs://` URIs."""
import hashlib
import importlib
import os
import tempfile
import threading

GCS_PREFIX = "gs://"
GCS_INSTALL_HINT = (
    "Loading from gs:// requires the optional runai-model-streamer[gcs] "
    "package. Install it while keeping your existing CPU PyTorch: "
    "`pip install --extra-index-url https://download.pytorch.org/whl/cpu "
    '"runai-model-streamer[gcs]>=0.18.1"`.'
)
_WEIGHT_IGNORE_PATTERNS = ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt")

_STAGE_LOCK = threading.Lock()
_STAGED_META = {}  # (cache_root, norm_uri) -> (dst, sentinel_name)
_REFRESHED = set()  # dst paths already refreshed once in this process
_GCS_PROJECT_CHECKED = False


def is_gcs(path):
  """True when `path` is a `gs://` URI string."""
  return isinstance(path, str) and path.startswith(GCS_PREFIX)


def parse_gcs_uri(uri):
  """Split `gs://bucket/prefix` into `(bucket, key)` (no leading slash on key)."""
  if not is_gcs(uri):
    raise ValueError(f"expected a gs:// URI, got {uri!r}")
  bucket, _, key = uri[len(GCS_PREFIX):].partition("/")
  if not bucket:
    raise ValueError(f"missing bucket name in GCS URI: {uri!r}")
  return bucket, key.lstrip("/")


def join_path(base, *parts):
  """Join path segments without mangling `gs://` URIs (no `Path`/`normpath`)."""
  if not is_gcs(base):
    return os.path.join(base, *parts)
  parse_gcs_uri(base)
  out = base.rstrip("/")
  for part in parts:
    if not part:
      continue
    if is_gcs(part):
      parse_gcs_uri(part)
      out = part.rstrip("/")
    else:
      seg = part.strip("/")
      if seg:
        out = f"{out}/{seg}"
  return out


def _clean_project(val):
  if isinstance(val, str):
    val = val.strip()
    if val and "\n" not in val and "\r" not in val:
      return val
  return None


def _gce_metadata_project(timeout=2.0):
  """Zero-fork GCE metadata lookup for the VM's project ID, or `None`."""
  if os.environ.get("NO_GCE_CHECK", "").lower() in ("1", "true"):
    return None
  host = (os.environ.get("GCE_METADATA_HOST")
          or "metadata.google.internal").strip().rstrip("/")
  if not host.startswith(("http://", "https://")):
    host = f"http://{host}"
  url = f"{host}/computeMetadata/v1/project/project-id"
  try:
    import urllib.request
    req = urllib.request.Request(url, headers={"Metadata-Flavor": "Google"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
      if getattr(resp, "status", 200) != 200:
        return None
      return _clean_project(resp.read(256).decode("utf-8"))
  except Exception:  # noqa: BLE001
    return None


def _ensure_gcs_project():
  """Populate `GOOGLE_CLOUD_PROJECT` from ADC or GCE metadata when unset.

  `runai-model-streamer-gcs` 0.18.1 discards the project returned by
  `google.auth.default()` / `load_credentials_from_file()` and calls
  `storage.Client(credentials=creds)`, which raises `OSError` when
  `creds.project_id` is `None` and neither `GOOGLE_CLOUD_PROJECT` nor
  `GCLOUD_PROJECT` is set. After `libtpu` initializes, `google.auth.default()`
  can also return `project=None` when its `gcloud` subprocess probe fails, so
  fall back to `creds.project_id`, `creds.quota_project_id`, and finally a
  short-timeout zero-fork GCE metadata GET (honoring `GCE_METADATA_HOST` and
  `NO_GCE_CHECK`). Skip anonymous credentials rather than inventing a fake
  project (callers must set `GOOGLE_CLOUD_PROJECT` if required).
  """
  global _GCS_PROJECT_CHECKED
  if _GCS_PROJECT_CHECKED:
    return
  if (_clean_project(os.environ.get("GOOGLE_CLOUD_PROJECT"))
      or _clean_project(os.environ.get("GCLOUD_PROJECT"))):
    return
  anon = os.environ.get("RUNAI_STREAMER_GCS_USE_ANONYMOUS_CREDENTIALS", "")
  if anon.lower() in ("1", "true"):
    return
  with _STAGE_LOCK:
    if _GCS_PROJECT_CHECKED:
      return
    if (_clean_project(os.environ.get("GOOGLE_CLOUD_PROJECT"))
        or _clean_project(os.environ.get("GCLOUD_PROJECT"))):
      return
    proj = None
    try:
      google_auth = importlib.import_module("google.auth")
      sa = os.environ.get("RUNAI_STREAMER_GCS_CREDENTIAL_FILE")
      if sa:
        creds, raw = google_auth.load_credentials_from_file(sa)
      else:
        creds, raw = google_auth.default()
      proj = (
          _clean_project(raw)
          or _clean_project(getattr(creds, "project_id", None))
          or _clean_project(getattr(creds, "quota_project_id", None))
      )
    except Exception:  # noqa: BLE001
      proj = None
    no_gce = os.environ.get("NO_GCE_CHECK", "").lower() in ("1", "true")
    if not proj and not no_gce:
      proj = _gce_metadata_project()
    if proj:
      # Assign directly (not setdefault) in case GOOGLE_CLOUD_PROJECT="".
      os.environ["GOOGLE_CLOUD_PROJECT"] = proj
      _GCS_PROJECT_CHECKED = True
    elif no_gce:
      # Do not latch transient metadata failures; only latch when resolved or
      # when metadata probing is explicitly disabled.
      _GCS_PROJECT_CHECKED = True


def require_runai_gcs():
  """Lazily import `runai_model_streamer` and verify its `[gcs]` extra."""
  try:
    import runai_model_streamer
    importlib.import_module("runai_model_streamer_gcs.files.files")
    importlib.import_module("google.cloud.storage")
  except ImportError as exc:
    raise ImportError(GCS_INSTALL_HINT) from exc
  _ensure_gcs_project()
  return runai_model_streamer


def local_snapshot(repo="MiniMaxAI/MiniMax-H3"):
  """Directory of `repo` if already local, else its cached HF snapshot.

  Honours HF_HOME / HF_HUB_CACHE and never touches the network: with several
  processes starting at once, a hub lookup per process gets rate limited. A
  partial download (only the components a workflow needs) is accepted; missing
  files fail later, when they are loaded.
  """
  if is_gcs(repo):
    raise ValueError(
        f"{repo!r} is a GCS URI, but this loader expects a local directory; "
        "use a mounted path (e.g. GCSFuse) or a backend with gs:// support")
  if os.path.isdir(repo):
    return repo
  from huggingface_hub import constants

  root = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
  ref = os.path.join(root, "refs", "main")
  snaps = os.path.join(root, "snapshots")
  if os.path.isfile(ref):
    with open(ref) as fh:
      path = os.path.join(snaps, fh.read().strip())
    if os.path.isdir(path):
      return path
  if os.path.isdir(snaps) and os.listdir(snaps):
    return os.path.join(snaps, sorted(os.listdir(snaps))[-1])
  raise FileNotFoundError(
      f"no local snapshot of {repo} under {constants.HF_HUB_CACHE}; run "
      f"`huggingface-cli download {repo}` first (HF_HOME chooses the cache location)")


def resolve_snapshot(repo="MiniMaxAI/MiniMax-H3"):
  """Resolve a `gs://` URI, local directory, or cached Hugging Face repo ID."""
  if is_gcs(repo):
    parse_gcs_uri(repo)
    return repo.rstrip("/")
  return local_snapshot(repo)


def local_rank_info():
  """Return `(LOCAL_RANK, LOCAL_WORLD_SIZE)` for this host (default `(0, 1)`)."""
  local_world = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1") or "1"))
  local_rank = int(os.environ.get("LOCAL_RANK", "0") or "0")
  if not 0 <= local_rank < local_world:
    raise ValueError(
        f"invalid LOCAL_RANK={local_rank} for LOCAL_WORLD_SIZE={local_world}")
  return local_rank, local_world


def local_run_tag():
  """Deterministic 16-hex tag shared by all local ranks of one launch."""
  _, local_world = local_rank_info()
  if local_world <= 1:
    raw = f"pid:{os.getpid()}"
  else:
    raw = "|".join((
        str(os.getppid()),
        os.environ.get("MASTER_ADDR", ""),
        os.environ.get("MASTER_PORT", ""),
        os.environ.get("GROUP_RANK", "0"),
        os.environ.get("TORCHELASTIC_RUN_ID", ""),
        os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"),
    ))
  return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _gcs_cache_dir(norm_uri, kind, cache_root=None):
  root = (cache_root or os.environ.get("DT_GCS_META_CACHE")
          or os.path.join(tempfile.gettempdir(), "diffusers_tpu_gcs"))
  tail = norm_uri.rsplit("/", 1)[-1] or "root"
  slug = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in tail)[:48]
  digest = hashlib.sha256(norm_uri.encode("utf-8")).hexdigest()[:16]
  return root, os.path.join(root, f"{kind}-{slug}-{digest}")


def _stage_gcs(uri, kind, *, ignore_pattern=None, cache_root=None):
  import fcntl

  mod = require_runai_gcs()
  osm_cls = mod.ObjectStorageModel
  sentinel_name = getattr(osm_cls, "SENTINEL_NAME", ".runai_complete")
  parse_gcs_uri(uri)
  norm = uri.rstrip("/")
  root, dst = _gcs_cache_dir(norm, kind, cache_root)
  os.makedirs(root, exist_ok=True)
  refresh = os.environ.get("DT_GCS_META_REFRESH") == "1"
  with _STAGE_LOCK:
    need_refresh = refresh and dst not in _REFRESHED
  if need_refresh:
    # Remove the sentinel once per local launch under the same lock file
    # ObjectStorageModel uses, so sibling ranks do not wipe an active cache.
    # Release before __init__ opens its own fd and re-pulls cleanly.
    tag = local_run_tag()
    marker = dst + ".refresh"
    with open(dst + ".lock", "a") as lf:
      fcntl.flock(lf, fcntl.LOCK_EX)
      try:
        prev = None
        if os.path.exists(marker):
          with open(marker) as mf:
            prev = mf.read().strip()
        if prev != tag:
          sentinel = os.path.join(dst, sentinel_name)
          if os.path.exists(sentinel):
            os.unlink(sentinel)
          with open(marker, "w") as mf:
            mf.write(tag)
      finally:
        fcntl.flock(lf, fcntl.LOCK_UN)
  with osm_cls(model_path=norm, dst=dst) as obj:
    if ignore_pattern is None:
      obj.pull_files()
    else:
      obj.pull_files(ignore_pattern=list(ignore_pattern))
  if refresh:
    with _STAGE_LOCK:
      _REFRESHED.add(dst)
  return dst, sentinel_name


def stage_metadata(uri, cache_root=None):
  """Return a local directory holding non-weight files for `uri`.

  Local paths are returned unchanged. For `gs://` URIs (e.g.
  `gs://my-bucket/models/h3`), downloads configs, tokenizers, `*.index.json`,
  and other small files (skipping weight binaries) into
  `${DT_GCS_META_CACHE:-<tmpdir>/diffusers_tpu_gcs}/<key>` using
  `runai_model_streamer.ObjectStorageModel`. Keep the cache on local disk
  (not shared NFS). Set `DT_GCS_META_REFRESH=1` to re-pull once per launch.
  """
  if not is_gcs(uri):
    return uri
  parse_gcs_uri(uri)
  norm = uri.rstrip("/")
  root, _ = _gcs_cache_dir(norm, "meta", cache_root)
  refresh = os.environ.get("DT_GCS_META_REFRESH") == "1"
  with _STAGE_LOCK:
    entries = sorted(_STAGED_META.items(),
                     key=lambda kv: len(kv[0][1]), reverse=True)
    refreshed = set(_REFRESHED)
  for (p_root, p_uri), (p_dst, sentinel_name) in entries:
    if p_root != root:
      continue
    if norm == p_uri or norm.startswith(p_uri + "/"):
      if refresh and p_dst not in refreshed:
        continue
      rel = norm[len(p_uri):].lstrip("/")
      cand = os.path.join(p_dst, rel) if rel else p_dst
      if os.path.exists(os.path.join(p_dst, sentinel_name)) and os.path.isdir(cand):
        return cand
  dst, sentinel_name = _stage_gcs(
      norm, "meta", ignore_pattern=_WEIGHT_IGNORE_PATTERNS, cache_root=root)
  with _STAGE_LOCK:
    _STAGED_META[(root, norm)] = (dst, sentinel_name)
  return dst


def stage_subdir(uri, sub, cache_root=None):
  """Return a local copy of a small component subdirectory (e.g. `audio_vae`).

  Local paths return `os.path.join(uri, sub)` unchanged. For `gs://` URIs,
  downloads all files (including weights) under `join_path(uri, sub)`.
  """
  if not is_gcs(uri):
    return os.path.join(uri, sub)
  dst, _ = _stage_gcs(join_path(uri, sub), "full", cache_root=cache_root)
  return dst
