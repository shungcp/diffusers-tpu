#!/usr/bin/env bash
# Native 8-rank torch_tpu 3-stage runner for OmniVAE T2AV:
#   Stage 0 (JAX_PYTHON): Qwen3.5-0.8B prompt encode + CPU RNG latents -> stage0.npz
#   Stage 1 (TT_PYTHON, torchrun --nproc_per_node 8): 2x4 DiT denoise -> latents.npz
#   Stage 3 (JAX_PYTHON): Wan2.2 uint8 + DAC 48 kHz decode -> --output MP4
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export DT_AOT_PERSIST="${DT_AOT_PERSIST:-${HOME}/.cache/diffusers_tpu/aot_omnivae}"
mkdir -p "$DT_AOT_PERSIST"

JAX_PYTHON="${JAX_PYTHON:-/workspace/venvs/venv_052/bin/python}"
TT_PYTHON="${TT_PYTHON:-/workspace/venvs/venv_tt/bin/python}"
NPROC="${NPROC:-8}"
WORKDIR="${OMNIVAE_TT_WORKDIR:-/tmp/omnivae_tt_work}"
mkdir -p "$WORKDIR"

STAGE0_ARGS=()
STAGE1_ARGS=()
STAGE3_ARGS=()
OUTPUT="omnivae_torchtpu.mp4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fp8|--qk-fp8|--fixed-m|--no-fixed-m)
      STAGE1_ARGS+=("$1"); shift ;;
    --block-q|--block-kv|--aot-group|--runs)
      STAGE1_ARGS+=("$1" "$2"); shift 2 ;;
    --save-npy)
      STAGE3_ARGS+=("$1"); shift ;;
    --output)
      OUTPUT="$2"; STAGE3_ARGS+=("$1" "$2"); shift 2 ;;
    --root|--frames|--height|--width|--fps|--steps|--cfg-mode|--guidance|--modality-guidance|--compile-cache-dir)
      STAGE0_ARGS+=("$1" "$2"); STAGE3_ARGS+=("$1" "$2"); shift 2 ;;
    --prompt|--seed|--template)
      STAGE0_ARGS+=("$1" "$2"); shift 2 ;;
    *)
      STAGE0_ARGS+=("$1"); shift ;;
  esac
done

STAGE0_NPZ="${WORKDIR}/stage0.npz"
LATENTS_NPZ="${WORKDIR}/latents.npz"

echo "=== [OmniVAE torch_tpu Stage 0: Text Encode + Noise] ==="
TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$JAX_PYTHON" -u -m diffusers_tpu.models.omnivae.pipeline \
  "${STAGE0_ARGS[@]}" --encode-only "$STAGE0_NPZ"

echo "=== [OmniVAE torch_tpu Stage 1: ${NPROC}-rank DiT Denoise] ==="
BASE=""
for b in $(seq 20000 20 31000 | shuf | head -200); do
  busy=0
  for j in $(seq 0 10); do
    (exec 3<>/dev/tcp/127.0.0.1/$((b + j))) 2>/dev/null && { busy=1; break; }
  done
  [ $busy = 0 ] && { BASE=$b; break; }
done
[ -n "$BASE" ] || { echo "no free port range" >&2; exit 1; }
export TORCH_TPU_SLICEBUILDER_ADDRESSES=$(for j in $(seq 0 $((NPROC - 1))); do printf "localhost:%d," $((BASE + j)); done | sed 's/,$//')
export TORCH_TPU_TOPOLOGY="${TORCH_TPU_TOPOLOGY:-2,2,1,2}"
export TORCH_TPU_DEVICES_PER_HOST="${TORCH_TPU_DEVICES_PER_HOST:-${NPROC}}"
export TPU_PREMAPPED_BUFFER_SIZE="${TPU_PREMAPPED_BUFFER_SIZE:-2147483648}"
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:---slicebuilder_use_insecure_grpc=true --xla_tpu_dvfs_p_state=7 --xla_tpu_enable_latency_hiding_scheduler=true --xla_tpu_spmd_rng_bit_generator_unsafe=true --xla_tpu_enable_dot_strength_reduction=true}"
if [ -f /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]; then
  export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
unset TORCH_DEVICE_BACKEND_AUTOLOAD || true

"$TT_PYTHON" -m torch.distributed.run \
  --nproc_per_node "$NPROC" \
  --master_port $((BASE + 10)) \
  -m diffusers_tpu.backends.torchtpu_omnivae \
  --stage0 "$STAGE0_NPZ" --out-latents "$LATENTS_NPZ" "${STAGE1_ARGS[@]}"

echo "=== [OmniVAE torch_tpu Stage 3: Wan2.2 uint8 + DAC Decode] ==="
TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$JAX_PYTHON" -u -m diffusers_tpu.models.omnivae.pipeline \
  "${STAGE3_ARGS[@]}" --output "$OUTPUT" --decode-latents "$LATENTS_NPZ"
