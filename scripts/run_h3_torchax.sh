#!/bin/bash
# MiniMax-H3 t2va through torchax (PyTorch model code, JAX execution), 8 chips, 768x1344, 345 frames.
#
#   bash scripts/run_h3_torchax.sh            # lossy: step cache 0.20 + sparse window 16
#   bash scripts/run_h3_torchax.sh --cache-threshold 0 --sparse-window 0 --block-kv 4096   # lossless
#   bash scripts/run_h3_torchax.sh --native-dit --cache-threshold 0 --sparse-window 0      # native DiT (v6e-8: 90.5 s)
#   bash scripts/run_h3_torchax.sh --workflow ref2va --reference image.png --cache-threshold 0.15
#
# Env: PYTHON, HF_HOME. Later arguments override the defaults below.
set -eu
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export DT_QK_BARRIER=${DT_QK_BARRIER:-0}
_n_vfio=$(ls /dev/vfio/[0-9]* 2>/dev/null | wc -l || echo 0)
if [ "$_n_vfio" -ge 8 ]; then
  _def_sched=ramp; _def_pb=2
else
  _def_sched=flat; _def_pb=0
fi
export DT_JAX_QKV_MODE=${DT_JAX_QKV_MODE:-tp}
export DT_JAX_QSLAB=${DT_JAX_QSLAB:-6}
export DT_JAX_SLAB_CARRY=${DT_JAX_SLAB_CARRY:-1}
export DT_JAX_QSLAB_SCHEDULE=${DT_JAX_QSLAB_SCHEDULE:-$_def_sched}
export DT_JAX_QSLAB_PIPE_BARRIER=${DT_JAX_QSLAB_PIPE_BARRIER:-$_def_pb}
export DT_SPLASH_VMEM_SCRATCH=${DT_SPLASH_VMEM_SCRATCH:-1}
export DT_SPLASH_COST_ESTIMATE=${DT_SPLASH_COST_ESTIMATE:-1}
export DT_SPLASH_PARALLEL_Q=${DT_SPLASH_PARALLEL_Q:-1}
export DT_SPLASH_IN_VMEM_T=${DT_SPLASH_IN_VMEM_T:-1}
export DT_SPLASH_FIXED_ONLY=${DT_SPLASH_FIXED_ONLY:-0}
export DT_SPLASH_STATIC_M_FIXED_ONLY=${DT_SPLASH_STATIC_M_FIXED_ONLY:-auto}
export DT_SPLASH_KV_MASK_LAST_ONLY=${DT_SPLASH_KV_MASK_LAST_ONLY:-1}
export DT_JAX_FOLD_Q_SCALE=${DT_JAX_FOLD_Q_SCALE:-1}
export DT_JAX_STATIC_FIXED_M=${DT_JAX_STATIC_FIXED_M:-1}
export DT_VAE_LOCAL_SHARD_MAP=${DT_VAE_LOCAL_SHARD_MAP:-1}
export DT_VAE_BLOCK_Q=${DT_VAE_BLOCK_Q:-1024}
export DT_VAE_BLOCK_KV=${DT_VAE_BLOCK_KV:-1024}
export LIBTPU_INIT_ARGS=${LIBTPU_INIT_ARGS:-"--xla_tpu_dvfs_p_state=7 \
--xla_tpu_enable_latency_hiding_scheduler=true \
--xla_tpu_enable_async_collective_fusion=true \
--xla_tpu_enable_async_collective_fusion_fuse_all_reduce=true \
--xla_tpu_enable_async_collective_fusion_multiple_steps=true \
--xla_tpu_overlap_compute_collective_tc=true \
--xla_enable_async_all_gather=true --xla_tpu_enable_async_all_to_all=true \
--xla_jf_spmd_threshold_for_windowed_einsum_mib=1000000 \
--xla_tpu_enable_sparse_core_collective_offload_all_reduce=true \
--xla_tpu_enable_sparse_core_collective_offload_all_gather=true \
--xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true \
--xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all=true \
--xla_tpu_enable_concurrent_sparse_core_offloading=true \
--xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true \
--xla_tpu_scheduler_using_real_cost_model=true \
--xla_tpu_use_aggressive_scheduling=true \
--xla_tpu_enable_scheduler_memory_pressure_tracking=true \
--xla_tpu_scoped_vmem_limit_kib=65536"}
exec "${PYTHON:-python}" -u -m diffusers_tpu.models.minimax_h3.torchax_pipeline \
  --num-frames 345 --steps 20 \
  --fixed-m --warmup --scoped-vmem-kib 65536 --full-lane-rope --timestep-pad \
  --pad-sequence-to 2048 --block-kv 4096 --vae-tile-overlap-px 32 \
  --jax-vae --text-encoder-on-tpu --text-encoder-tp \
  --cache-threshold 0.20 --sparse-window 16 --sparse-dense-steps 6 \
  --out out --tag torchax "$@"
