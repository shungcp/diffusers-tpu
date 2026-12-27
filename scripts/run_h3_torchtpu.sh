#!/bin/bash
# MiniMax-H3 through torch_tpu (eager PyTorch on TPU, one process per chip), 8 chips, 768x1344, 345 frames.
#
#   bash scripts/run_h3_torchtpu.sh t2va   [torchtpu_h3 args...]
#   bash scripts/run_h3_torchtpu.sh ref2va --reference image.png [args...]
#   lossy: add --cache-threshold 0.20 --sparse-window 16 --sparse-dense-steps 6 (ref2va: 0.15)
#
# Needs the torch_tpu environment (requirements/torchtpu.txt). Env: PYTHON, HF_HOME,
# TORCH_TPU_TOPOLOGY (auto-detected: v6e-8 "2,4,1", v7x-8 "2,2,1,2").
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
WF=${1:?usage: run_h3_torchtpu.sh t2va|ref2va [args...]}; shift
EXTRA=()
case "$WF" in
  # Text encoder tensor-parallel on the chips (8 x 7.3 GiB) instead of on
  # the host, freed after encoding so the lossless denoise still fits:
  # Pika 768p t2va 71.1 -> 51.9 s, lossy 52.5 -> 49.8 s, video DINO 0.967.
  # The VAE stays resident (1-2 s less a request); ref2va, which also holds
  # the reference encoder, does not fit that way and moves it per request.
  t2va) EXTRA=(--shard-text --free-text-after --seg-mod) ;;
  ref2va) EXTRA=(--free-text-after --vae-on-demand)
    case " $* " in *" --reference "*) ;; *) echo "ref2va needs --reference <image>" >&2; exit 2 ;; esac ;;
  *) echo "workflow must be t2va or ref2va" >&2; exit 2 ;;
esac
# 8 consecutive free ports for the slice builder, below the kernel's ephemeral range so an
# outgoing connection cannot grab one between probing and binding.
BASE=""
for b in $(seq 20000 20 31000 | shuf | head -200); do
  busy=0
  for j in $(seq 0 10); do (exec 3<>/dev/tcp/127.0.0.1/$((b + j))) 2>/dev/null && { busy=1; break; }; done
  [ $busy = 0 ] && { BASE=$b; break; }
done
[ -n "$BASE" ] || { echo "no free port range" >&2; exit 1; }
export TORCH_TPU_SLICEBUILDER_ADDRESSES=$(for j in 0 1 2 3 4 5 6 7; do printf "localhost:%d," $((BASE + j)); done | sed 's/,$//')
unset TORCH_DEVICE_BACKEND_AUTOLOAD
# torch_tpu environments usually lack torchvision; diffusers only needs a few names from it.
export PYTHONPATH=$R/compat/torchvision_stub${PYTHONPATH:+:$PYTHONPATH}
# SparseCore collective offload + Q-slab FSDP pipeline + compiled outer shell (libtpu 0.0.55+):
# v6e-8 lossless 128.3 -> 85.6 s (aot-group 5) / 85.5 s (aot-group 10), lossy 24.0 s (window 16) / 23.3 s (--sparse-topk 0.30);
# v7x-8 lossless 85.1 -> 67.8 s (aot-group 10, 66.1 s --qk-fp8), lossy 19.5 s.
# Override any variable to disable.
# Detect v6e/v5e (32/16 GiB HBM) by PCI device ID (0x006f=v6e, 0x0063=v5e);
# both v6e-8 and v7x-8 expose 8 /dev/vfio entries. Fall back to env hints if sysfs is hidden.
_is_small_hbm=0
if [ -r /sys/bus/pci/devices ]; then
  if grep -qE "0x006f|0x0063" /sys/bus/pci/devices/*/device 2>/dev/null; then
    _is_small_hbm=1
  fi
else
  case "${TPU_ACCELERATOR_TYPE:-}" in v6e*|v5e*) _is_small_hbm=1 ;; esac
fi
case "${TORCH_TPU_TOPOLOGY:-}" in *,*,*,*) _is_small_hbm=0 ;; esac
_vmem_flag=""
_def_aot_group=10
_def_vae_batch=12
if [ "$_is_small_hbm" = "1" ]; then
  _vmem_flag=" --xla_tpu_scoped_vmem_limit_kib=65536"
  _def_aot_group=5
  _def_vae_batch=6
fi
if [ -z "${LD_PRELOAD+x}" ] && [ "${DT_USE_TCMALLOC:-1}" = "1" ] && [ -f /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]; then
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
fi
export LIBTPU_INIT_ARGS=${LIBTPU_INIT_ARGS:-"--xla_tpu_dvfs_p_state=7 --slicebuilder_use_insecure_grpc=true --xla_tpu_spmd_rng_bit_generator_unsafe=true --xla_tpu_enable_dot_strength_reduction=true --xla_tpu_enable_latency_hiding_scheduler=true --xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_fuse_all_reduce=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_overlap_compute_collective_tc=true --xla_enable_async_all_gather=true --xla_tpu_enable_async_all_to_all=true --xla_jf_spmd_threshold_for_windowed_einsum_mib=1000000 --xla_tpu_enable_sparse_core_collective_offload_all_reduce=true --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all=true --xla_tpu_enable_concurrent_sparse_core_offloading=true --xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true --xla_tpu_scheduler_using_real_cost_model=true --xla_tpu_use_aggressive_scheduling=true --xla_tpu_enable_scheduler_memory_pressure_tracking=true${_vmem_flag}"}
export DT_SPMD_SAFE=${DT_SPMD_SAFE-1}
export DT_POST_ATTN_PIPE=${DT_POST_ATTN_PIPE-1}
export DT_POST_ATTN_SLABS=${DT_POST_ATTN_SLABS-6}
export DT_POST_ATTN_ALIGN=${DT_POST_ATTN_ALIGN-2048}
export DT_QSLAB_ATTN=${DT_QSLAB_ATTN-1}
export DT_QSLAB_INTERLEAVE=${DT_QSLAB_INTERLEAVE-1}
export DT_SLAB_CARRY=${DT_SLAB_CARRY-1}
export DT_TT_FSDP=${DT_TT_FSDP-1}
export DT_XBLK_OVERLAP=${DT_XBLK_OVERLAP-0}
export DT_QSLAB_SCHEDULE=${DT_QSLAB_SCHEDULE-tail8k}
export DT_ADALN_MODE=${DT_ADALN_MODE-where_blend}
export DT_PRECOMPUTE_ROPE_REFINER=${DT_PRECOMPUTE_ROPE_REFINER-1}
export DT_TT_ADALN_PRECOMPUTE=${DT_TT_ADALN_PRECOMPUTE-1}
export DT_BUCKET_ALIGN_TOTAL=${DT_BUCKET_ALIGN_TOTAL-1}
export DT_TT_SPLIT_FF_PROJ=${DT_TT_SPLIT_FF_PROJ-1}
export DT_TT_COMPILE_SHELL=${DT_TT_COMPILE_SHELL-1}
export DT_TT_SHARD_TAIL=${DT_TT_SHARD_TAIL-1}
export DT_SPLASH_VMEM_SCRATCH=${DT_SPLASH_VMEM_SCRATCH-1}
export DT_SPLASH_COST_ESTIMATE=${DT_SPLASH_COST_ESTIMATE-1}
export DT_SPLASH_PARALLEL_Q=${DT_SPLASH_PARALLEL_Q-1}
export DT_SPLASH_IN_VMEM_T=${DT_SPLASH_IN_VMEM_T-1}
export DT_SPLASH_FIXED_ONLY=${DT_SPLASH_FIXED_ONLY-0}
export DT_SPLASH_STATIC_M_FIXED_ONLY=${DT_SPLASH_STATIC_M_FIXED_ONLY-auto}
export DT_SPLASH_KV_MASK_LAST_ONLY=${DT_SPLASH_KV_MASK_LAST_ONLY-1}
export DT_SPLASH_HOIST_KNORM=${DT_SPLASH_HOIST_KNORM-1}
export DT_TT_STATIC_M=${DT_TT_STATIC_M-1}
export DT_TT_FOLD_Q_SCALE=${DT_TT_FOLD_Q_SCALE-1}
export DT_OURS_VAE_SPLASH=${DT_OURS_VAE_SPLASH-1}
export DT_OURS_VAE_FULL_ROPE=${DT_OURS_VAE_FULL_ROPE-1}
export DT_VAE_AOT_GROUP=${DT_VAE_AOT_GROUP-6}
export DT_VAE_ALIGN_SEQ=${DT_VAE_ALIGN_SEQ-8}
export DT_VAE_TILE_BATCH=${DT_VAE_TILE_BATCH-$_def_vae_batch}
export DT_VAE_COMPILE_UINT8=${DT_VAE_COMPILE_UINT8-1}
export DT_VAE_ICI_TAIL_SPLIT=${DT_VAE_ICI_TAIL_SPLIT-1}
export DT_VAE_TPU_UINT8=${DT_VAE_TPU_UINT8-1}
export DT_OVERLAP_AUDIO_DECODE=${DT_OVERLAP_AUDIO_DECODE-1}
export DT_COMPILE_AUDIO_VAE=${DT_COMPILE_AUDIO_VAE-1}
# Background precompile across bucket boundaries (auto-disabled under where_blend).
export DT_DIT_PRECOMPILE=${DT_DIT_PRECOMPILE-1} DT_DIT_PRECOMPILE_START=${DT_DIT_PRECOMPILE_START-prefetch}
# Save each compiled DiT program and load it in later processes, skipping Dynamo: a fresh
# process's first request runs at steady-state speed (Pika 480p t2va warm run 0 20 -> 8-9 s).
# One file per program for all ranks; names hash shapes, versions, DT_* settings and sources.
# DT_AOT_PERSIST= (empty) turns it off.
export DT_AOT_PERSIST=${DT_AOT_PERSIST-$HOME/.cache/diffusers_tpu/aot_programs}
exec "${PYTHON:-python}" -m torch.distributed.run --nproc_per_node 8 --master_port $((BASE + 10)) \
  -m diffusers_tpu.backends.torchtpu_h3 --workflow "$WF" --runs 2 \
  --num-frames 345 --max-duration 15 --height 768 --width 1344 --steps 20 --vae-clip 0 \
  --shard-decode --shard-adaln --aot-dit --ours-attn --text-layers 51 --aot-vae \
  --no-offload --aot-group "${DT_AOT_GROUP:-$_def_aot_group}" --prefetch 1 \
  --post-attn-pipe --kv-block 4096 --vae-tile-overlap-px 32 --pretranspose \
  --out out --tag "torchtpu_$WF" ${EXTRA[@]+"${EXTRA[@]}"} "$@"
