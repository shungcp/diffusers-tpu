#!/usr/bin/env bash
# OmniVAE T2AV on TPU via torchax (pure-PyTorch DiT traced into fused 2D shard_map).
set -euo pipefail
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON:-python}" -u -m diffusers_tpu.models.omnivae.pipeline --dit-backend torchax "$@"
