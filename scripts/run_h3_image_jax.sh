#!/bin/bash
# MiniMax-H3-Image (6-step distilled 2K/4K t2i & edit), JAX backend.
#
#   bash scripts/run_h3_image_jax.sh                       # 2048x2048 t2i
#   bash scripts/run_h3_image_jax.sh --size 4736x3552      # 4K (4:3) t2i
#   bash scripts/run_h3_image_jax.sh --size 4096x4096 --reference ref.png  # 4K edit
set -eu
CC=${H3_IMAGE_COMPILE_CACHE:-$HOME/.cache/h3_image/jax_cc}
mkdir -p "$CC"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
# An image is a short sequence (4k-16k rows): keep the residual stream whole
# so each block costs two all-reduces (with the attention output kept split
# by heads and SwiGLU rows interleaved, both keyed on this), instead of the
# partitioner's sequence-sharded stream and its gathers (v6e-8 4736x3552:
# denoise 7.42 -> 2.99 s; v7x-8 4736x3552: denoise 3.08 -> 2.24 s).
export DT_STREAM_SHARD=${DT_STREAM_SHARD:-whole}
export DT_SPLASH_VMEM_SCRATCH=${DT_SPLASH_VMEM_SCRATCH:-1}
export DT_SPLASH_COST_ESTIMATE=${DT_SPLASH_COST_ESTIMATE:-1}
export DT_SPLASH_PARALLEL_Q=${DT_SPLASH_PARALLEL_Q:-1}
export DT_SPLASH_IN_VMEM_T=${DT_SPLASH_IN_VMEM_T:-1}
export DT_SPLASH_FIXED_ONLY=${DT_SPLASH_FIXED_ONLY:-0}
export DT_SPLASH_STATIC_M_FIXED_ONLY=${DT_SPLASH_STATIC_M_FIXED_ONLY:-auto}
export DT_JAX_FOLD_Q_SCALE=${DT_JAX_FOLD_Q_SCALE:-1}
export DT_JAX_STATIC_FIXED_M=${DT_JAX_STATIC_FIXED_M:-1}
# On v6e-8 at 4K (>= 16 MP, e.g. 4736x3552 / 4096x4096), pairing SparseCore
# all-reduce offload with Q-slab (pb=0, ~8k rows/slab: k=2 for t2i, k=3 for
# edit with --reference) overlaps all-reduce under compute (4736x3552 BF16:
# 2.764 -> 2.118 s, --int8: 2.083 s; 4096x4096 edit: 3.710 -> 2.935 s). 2K
# stays on default TC all-reduce because SC offload is slower at 4k rows.
_is_v6e=0
if [ -r /sys/bus/pci/devices ]; then
  grep -q "0x006f" /sys/bus/pci/devices/*/device 2>/dev/null && _is_v6e=1 || true
else
  case "${TPU_ACCELERATOR_TYPE:-}" in v6e*) _is_v6e=1 ;; esac
fi
_px=0; _chips=8; _has_ref=0; _skip_4k=0; _prev=""
for _a in "$@"; do
  case "$_prev" in
    --size) case "$_a" in *x*) _w=${_a%x*}; _h=${_a#*x}; if [[ "$_w" =~ ^[0-9]+$ && "$_h" =~ ^[0-9]+$ ]]; then _px=$((10#$_w * 10#$_h)); fi ;; esac ;;
    --chips) if [[ "$_a" =~ ^[0-9]+$ ]]; then _chips=$((10#$_a)); fi ;;
    --reference) [ -n "$_a" ] && _has_ref=1 || _has_ref=0 ;;
  esac
  case "$_a" in
    --size=*x*) _s=${_a#--size=}; _w=${_s%x*}; _h=${_s#*x}; if [[ "$_w" =~ ^[0-9]+$ && "$_h" =~ ^[0-9]+$ ]]; then _px=$((10#$_w * 10#$_h)); fi ;;
    --chips=*) _c=${_a#--chips=}; if [[ "$_c" =~ ^[0-9]+$ ]]; then _chips=$((10#$_c)); fi ;;
    --reference=*) [ -n "${_a#--reference=}" ] && _has_ref=1 || _has_ref=0 ;;
    --requests|--requests=*|--offload) _skip_4k=1 ;;
  esac
  _prev="$_a"
done
_EXTRA=()
if [ "$_is_v6e" = "1" ] && [ "$_skip_4k" = "0" ] && [ "$_chips" -ge 8 ] && [ "$_px" -ge 16000000 ] && [ "${DT_H3_IMAGE_4K_QSLAB:-1}" = "1" ]; then
  _def_q=2
  [ "$_has_ref" = "1" ] && _def_q=3
  export DT_SPLASH_KV_MASK_LAST_ONLY=${DT_SPLASH_KV_MASK_LAST_ONLY:-1}
  export DT_JAX_QSLAB=${DT_JAX_QSLAB:-$_def_q}
  export DT_JAX_QSLAB_ALIGN=${DT_JAX_QSLAB_ALIGN:-256}
  export DT_JAX_SLAB_CARRY=${DT_JAX_SLAB_CARRY:-1}
  export LIBTPU_INIT_ARGS=${LIBTPU_INIT_ARGS:-"--xla_tpu_dvfs_p_state=7 --xla_tpu_enable_latency_hiding_scheduler=true --xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_fuse_all_reduce=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_overlap_compute_collective_tc=true --xla_enable_async_all_gather=true --xla_tpu_enable_async_all_to_all=true --xla_jf_spmd_threshold_for_windowed_einsum_mib=1000000 --xla_tpu_enable_sparse_core_collective_offload_all_reduce=true --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all=true --xla_tpu_enable_concurrent_sparse_core_offloading=true --xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true --xla_tpu_scheduler_using_real_cost_model=true --xla_tpu_use_aggressive_scheduling=true --xla_tpu_enable_scheduler_memory_pressure_tracking=true --xla_tpu_scoped_vmem_limit_kib=65536"}
  _EXTRA=(--pad-sequence-to 256)
else
  export LIBTPU_INIT_ARGS=${LIBTPU_INIT_ARGS:-"--xla_tpu_dvfs_p_state=7 --xla_tpu_enable_latency_hiding_scheduler=true --xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_overlap_compute_collective_tc=true --xla_enable_async_all_gather=true --xla_tpu_enable_async_all_to_all=true --xla_tpu_scoped_vmem_limit_kib=65536"}
fi
exec "${PYTHON:-python}" -u -m diffusers_tpu.models.minimax_h3.jax_image_pipeline \
  --chips 8 --steps 6 --seed 42 --warmup --adaln-host --full-lane-rope --segments \
  ${_EXTRA[@]+"${_EXTRA[@]}"} \
  --compile-cache "$CC" --out out --tag h3_image_jax "$@"
