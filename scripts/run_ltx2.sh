#!/bin/bash
# VideoGym-LTX-2.3 image + text -> video (+ audio), JAX + torchax. Official settings by default:
# 768x512 (a 512x512 puzzle centered on a black canvas), 129 frames at 24 fps, 30 steps, CFG 3 + STG 1 (block 28),
# guidance rescale 0.7.
#
#   bash scripts/run_ltx2.sh --image canvas.png --prompt "..."
#
# Writes --output (default ltx2.mp4). Env: PYTHON, HF_HOME, DT_LTX2_V6E_SC.
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONPATH=$R${PYTHONPATH:+:$PYTHONPATH}
# On single-host v6e-8 (8+ 0x006f PCI devices) with the default JAX
# CFG-parallel path (2 cfg x 4 sp, 16 resident blocks), offload all-gather and
# all-reduce to SparseCore (keeping all-to-all on TensorCore) to overlap the
# per-block weight gathers with compute (768x512x129, 30 steps, libtpu 0.0.55:
# 13.62 -> 12.37 s warm E2E, 13.80 -> 12.78 s uncached prompt). Set
# DT_LTX2_V6E_SC=0 to opt out. Skipped on v7x-8 (all 48 blocks resident),
# fewer than 8 visible chips, --cfg-parallel 1/4, --dit-backend torchax, and
# --encode-only / --decode-latents.
_is_v6e8=0
if [ -r /sys/bus/pci/devices ]; then
  _v6e_n=$(grep -l "0x006f" /sys/bus/pci/devices/*/device 2>/dev/null | wc -l || true)
  [ "${_v6e_n:-0}" -ge 8 ] && _is_v6e8=1
else
  case "${TPU_ACCELERATOR_TYPE:-}" in v6e-8) _is_v6e8=1 ;; esac
fi
_backend="jax"; _cp=""; _skip_sc=0; _prev=""
case "${TPU_VISIBLE_CHIPS:-}" in
  ""|*,*,*,*,*,*,*,*) ;;
  *) _skip_sc=1 ;;
esac
for _a in "$@"; do
  case "$_prev" in
    --dit-backend) _backend="$_a" ;;
    --cfg-parallel) _cp="$_a" ;;
  esac
  case "$_a" in
    --dit-backend=*) _backend="${_a#--dit-backend=}" ;;
    --cfg-parallel=*) _cp="${_a#--cfg-parallel=}" ;;
    --encode-only|--encode-only=*|--decode-latents|--decode-latents=*) _skip_sc=1 ;;
  esac
  _prev="$_a"
done
_BASE_ARGS="--xla_tpu_dvfs_p_state=7 --xla_tpu_enable_latency_hiding_scheduler=true --xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_overlap_compute_collective_tc=true --xla_enable_async_all_gather=true --xla_tpu_enable_async_all_to_all=true"
if [ "$_is_v6e8" = "1" ] && [ "$_skip_sc" = "0" ] && [ "$_backend" = "jax" ] && { [ -z "$_cp" ] || [ "$_cp" = "2" ]; } && [ "${DT_LTX2_V6E_SC:-1}" = "1" ]; then
  export LIBTPU_INIT_ARGS=${LIBTPU_INIT_ARGS:-"$_BASE_ARGS --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true --xla_tpu_enable_concurrent_sparse_core_offloading=true --xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true --xla_tpu_scheduler_using_real_cost_model=true --xla_tpu_use_aggressive_scheduling=true --xla_tpu_enable_scheduler_memory_pressure_tracking=true --xla_tpu_enable_sparse_core_collective_offload_all_reduce=true --xla_tpu_enable_async_collective_fusion_fuse_all_reduce=true"}
else
  export LIBTPU_INIT_ARGS=${LIBTPU_INIT_ARGS:-"$_BASE_ARGS"}
fi
exec "${PYTHON:-python}" -u -m diffusers_tpu.models.ltx2.pipeline "$@"
