#!/bin/bash
# MiniMax-H3-Image (6-step distilled 2K/4K t2i & edit), torch_tpu backend (8 chips/devices).
#
#   bash scripts/run_h3_image_torchtpu.sh                  # 2048x2048 t2i
#   bash scripts/run_h3_image_torchtpu.sh --size 4736x3552 # 4K (4:3) t2i
#   bash scripts/run_h3_image_torchtpu.sh --size 4096x4096 --reference ref.png
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
BASE=""
for b in $(seq 20000 20 31000 | shuf | head -200); do
  busy=0
  for j in $(seq 0 10); do (exec 3<>/dev/tcp/127.0.0.1/$((b + j))) 2>/dev/null && { busy=1; break; }; done
  [ $busy = 0 ] && { BASE=$b; break; }
done
[ -n "$BASE" ] || { echo "no free port range" >&2; exit 1; }
export TORCH_TPU_SLICEBUILDER_ADDRESSES=$(for j in 0 1 2 3 4 5 6 7; do printf "localhost:%d," $((BASE + j)); done | sed 's/,$//')
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export PYTHONPATH=$R/compat/torchvision_stub${PYTHONPATH:+:$PYTHONPATH}
export DT_SPMD_SAFE=1 DT_OURS_BQ=${DT_OURS_BQ:-2048} DT_OURS_BKV=${DT_OURS_BKV:-4096}
export DT_SPLASH_VMEM_SCRATCH=${DT_SPLASH_VMEM_SCRATCH:-1}
export DT_SPLASH_COST_ESTIMATE=${DT_SPLASH_COST_ESTIMATE:-1}
export DT_SPLASH_PARALLEL_Q=${DT_SPLASH_PARALLEL_Q:-1}
export DT_SPLASH_IN_VMEM_T=${DT_SPLASH_IN_VMEM_T:-1}
export DT_SPLASH_FIXED_ONLY=${DT_SPLASH_FIXED_ONLY:-0}
export DT_SPLASH_STATIC_M_FIXED_ONLY=${DT_SPLASH_STATIC_M_FIXED_ONLY:-auto}
export DT_SPLASH_HOIST_KNORM=${DT_SPLASH_HOIST_KNORM:-1}
export DT_TT_STATIC_M=${DT_TT_STATIC_M:-1}
export DT_TT_FOLD_Q_SCALE=${DT_TT_FOLD_Q_SCALE:-1}
export DT_OURS_VAE_SPLASH=${DT_OURS_VAE_SPLASH:-1}
# On v6e-8 at 4K (>= 4096x4096 = 16,384 image tokens, matching segmented_mod_tt's
# 16384-row pipe threshold), pair SparseCore all-reduce offload with
# --post-attn-pipe (4736x3552 BF16: 2.885 -> 2.633 s; 2K stays on default TC AR).
_is_v6e=0
if [ -r /sys/bus/pci/devices ]; then
  grep -q "0x006f" /sys/bus/pci/devices/*/device 2>/dev/null && _is_v6e=1 || true
else
  case "${TPU_ACCELERATOR_TYPE:-}" in v6e*) _is_v6e=1 ;; esac
fi
_px=0; _skip_4k=0; _prev=""
for _a in "$@"; do
  case "$_prev" in
    --size) case "$_a" in *x*) _w=${_a%x*}; _h=${_a#*x}; if [[ "$_w" =~ ^[0-9]+$ && "$_h" =~ ^[0-9]+$ ]]; then _px=$((10#$_w * 10#$_h)); fi ;; esac ;;
  esac
  case "$_a" in
    --size=*x*) _s=${_a#--size=}; _w=${_s%x*}; _h=${_s#*x}; if [[ "$_w" =~ ^[0-9]+$ && "$_h" =~ ^[0-9]+$ ]]; then _px=$((10#$_w * 10#$_h)); fi ;;
    --requests|--requests=*) _skip_4k=1 ;;
  esac
  _prev="$_a"
done
_EXTRA=()
if [ "$_is_v6e" = "1" ] && [ "$_skip_4k" = "0" ] && [ "$_px" -ge 16777216 ] && [ "${DT_H3_IMAGE_4K_PIPE:-1}" = "1" ]; then
  export DT_SPLASH_KV_MASK_LAST_ONLY=${DT_SPLASH_KV_MASK_LAST_ONLY:-1}
  export LIBTPU_INIT_ARGS=${LIBTPU_INIT_ARGS:-"--xla_tpu_dvfs_p_state=7 --slicebuilder_use_insecure_grpc=true --xla_tpu_spmd_rng_bit_generator_unsafe=true --xla_tpu_enable_dot_strength_reduction=true --xla_tpu_enable_latency_hiding_scheduler=true --xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_fuse_all_reduce=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_overlap_compute_collective_tc=true --xla_enable_async_all_gather=true --xla_tpu_enable_async_all_to_all=true --xla_jf_spmd_threshold_for_windowed_einsum_mib=1000000 --xla_tpu_enable_sparse_core_collective_offload_all_reduce=true --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all=true --xla_tpu_enable_concurrent_sparse_core_offloading=true --xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true --xla_tpu_scheduler_using_real_cost_model=true --xla_tpu_use_aggressive_scheduling=true --xla_tpu_enable_scheduler_memory_pressure_tracking=true --xla_tpu_scoped_vmem_limit_kib=65536"}
  _EXTRA=(--post-attn-pipe)
fi
# Save compiled DiT programs and load them in later processes, skipping Dynamo (v7x-8 2048x2048
# warm first run 14.6 -> 6.7 s, bit-identical). DT_AOT_PERSIST= (empty) turns it off.
export DT_AOT_PERSIST=${DT_AOT_PERSIST-$HOME/.cache/diffusers_tpu/aot_programs}
exec "${PYTHON:-python}" -m torch.distributed.run --nproc_per_node 8 --master_port $((BASE + 10)) \
  -m diffusers_tpu.backends.torchtpu_h3_image \
  --steps 6 --seed 42 --aot-group 10 --aot-vae-group 12 \
  ${_EXTRA[@]+"${_EXTRA[@]}"} \
  --out out --tag h3_image_torchtpu "$@"
