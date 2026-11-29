#!/bin/bash
# MOSS-Image 5B end-to-end on TPU via native 8-rank 2x4 torch_tpu DiT.
#
#   bash scripts/run_moss_image_torchtpu.sh --prompt "..." [--size 1024] [--steps 50] [--fp8] [--qk-fp8] [--fixed-m]
#
# Stage 0 (Qwen3.5-9B text encode + schedule/RoPE prep) and Stage 3 (JAX Flux2 VAE
# decode) run via PYTHON_JAX (default: /workspace/venvs/venv_052/bin/python or python),
# while Stage 1-2 (50-step 2x4 DiT denoising) runs natively on 8 torch_tpu ranks via
# PYTHON_TT (default: /workspace/venvs/venv_tt/bin/python or python).
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
PYTHON_JAX=${PYTHON_JAX:-${PYTHON:-/workspace/venvs/venv_052/bin/python}}
PYTHON_TT=${PYTHON_TT:-/workspace/venvs/venv_tt/bin/python}
CHIPS=${CHIPS:-8}
WORK_DIR=${WORK_DIR:-/tmp/moss_torchtpu_$$}
mkdir -p "$WORK_DIR"

REPO="OpenMOSS-Team/MOSS-Image-Base"
PROMPT="a red fox in the snow"
NEG_PROMPT=""
SIZE="1024"
STEPS="50"
GUIDANCE="3.0"
SKIP_LAYERS="22"
SEED="42"
RUNS="2"
OUTPUT="moss_image_torchtpu.png"
AOT_GROUP="6"
TT_EXTRA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --negative-prompt) NEG_PROMPT="$2"; shift 2 ;;
    --size) SIZE="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --guidance-scale) GUIDANCE="$2"; shift 2 ;;
    --uncond-skip-layers) SKIP_LAYERS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --aot-group) AOT_GROUP="$2"; shift 2 ;;
    --fp8|--qk-fp8|--fixed-m) TT_EXTRA+=("$1"); shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

S0_NPZ="$WORK_DIR/stage0.npz"
LAT_NPY="$WORK_DIR/latents.npy"

echo "=== Stage 0: Qwen3.5-9B encode + schedule/RoPE prep ==="
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON_JAX" -u -m diffusers_tpu.models.moss_image.torchax_pipeline \
  --repo "$REPO" --prompt "$PROMPT" --negative-prompt "$NEG_PROMPT" \
  --size "$SIZE" --steps "$STEPS" --guidance-scale "$GUIDANCE" \
  --uncond-skip-layers "$SKIP_LAYERS" --seed "$SEED" \
  --encode-only "$S0_NPZ"

echo "=== Stage 1-2: Native ${CHIPS}-rank 2x4 torch_tpu DiT (${STEPS} steps) ==="
export DT_AOT_PERSIST=${DT_AOT_PERSIST:-$HOME/.cache/diffusers_tpu/aot_moss_image}
if [ -z "${LD_PRELOAD:-}" ] && [ -r /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]; then
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
fi
BASE=""
for b in $(seq 20000 20 31000 | shuf | head -200); do
  busy=0
  for j in $(seq 0 10); do (exec 3<>/dev/tcp/127.0.0.1/$((b + j))) 2>/dev/null && { busy=1; break; }; done
  [ $busy = 0 ] && { BASE=$b; break; }
done
[ -n "$BASE" ] || { echo "no free port range" >&2; exit 1; }
export TORCH_TPU_SLICEBUILDER_ADDRESSES=$(for j in $(seq 0 $((CHIPS - 1))); do printf "localhost:%d," $((BASE + j)); done | sed 's/,$//')

PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON_TT" -m torch.distributed.run --nproc_per_node "$CHIPS" --master_port $((BASE + 10)) \
  -m diffusers_tpu.backends.torchtpu_moss_image \
  --repo "$REPO" --inputs "$S0_NPZ" --save-latents "$LAT_NPY" \
  --aot-group "$AOT_GROUP" --runs "$RUNS" "${TT_EXTRA[@]}"

echo "=== Stage 3: JAX Flux2 VAE decode -> $OUTPUT ==="
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON_JAX" -u -m diffusers_tpu.models.moss_image.torchax_pipeline \
  --repo "$REPO" --decode-latents "$LAT_NPY" --output "$OUTPUT"
