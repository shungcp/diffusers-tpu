#!/bin/bash
# Resident server (JAX backend): load once, then serve every request in a JSONL file.
#
#   bash scripts/run_h3_jax_server.sh requests.jsonl [--warmup warmup.jsonl] [--out DIR] [jax_server args...]
#
# One request per line: {"tag", "prompt", "reference"?, "seed"?, "lossy"?, "num_frames"?, "height"?, "width"?}
# Env: PYTHON, H3_COMPILE_CACHE (default ~/.cache/h3/jax_cc_server), HF_HOME.
set -eu
REQ=${1:?usage: run_h3_jax_server.sh requests.jsonl [args...]}; shift
CC=${H3_COMPILE_CACHE:-$HOME/.cache/h3/jax_cc_server}
mkdir -p "$CC"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
_is_small_hbm=0
if [ -r /sys/bus/pci/devices ]; then
  if grep -qE "0x006f|0x0063" /sys/bus/pci/devices/*/device 2>/dev/null; then
    _is_small_hbm=1
  fi
else
  case "${TPU_ACCELERATOR_TYPE:-}" in v6e*|v5e*) _is_small_hbm=1 ;; esac
fi
_vmem_flag=""
if [ "$_is_small_hbm" = "1" ]; then
  _def_sched=ramp; _def_pb=2
  _vmem_flag=" --xla_tpu_scoped_vmem_limit_kib=65536"
else
  _def_sched=flat; _def_pb=0
fi
export DT_JAX_QKV_MODE=${DT_JAX_QKV_MODE:-tp}
export DT_JAX_QSLAB=${DT_JAX_QSLAB:-6}
export DT_JAX_SLAB_CARRY=${DT_JAX_SLAB_CARRY:-1}
export DT_JAX_QSLAB_SCHEDULE=${DT_JAX_QSLAB_SCHEDULE:-$_def_sched}
export DT_JAX_QSLAB_PIPE_BARRIER=${DT_JAX_QSLAB_PIPE_BARRIER:-$_def_pb}
export DT_JAX_REPL_X0=${DT_JAX_REPL_X0:-1}
export DT_JAX_QSLAB_FP8=${DT_JAX_QSLAB_FP8:-1}
export DT_SPLASH_VMEM_SCRATCH=${DT_SPLASH_VMEM_SCRATCH:-1}
export DT_SPLASH_COST_ESTIMATE=${DT_SPLASH_COST_ESTIMATE:-1}
export DT_SPLASH_PARALLEL_Q=${DT_SPLASH_PARALLEL_Q:-1}
export DT_SPLASH_IN_VMEM_T=${DT_SPLASH_IN_VMEM_T:-1}
export DT_SPLASH_FIXED_ONLY=${DT_SPLASH_FIXED_ONLY:-0}
export DT_SPLASH_STATIC_M_FIXED_ONLY=${DT_SPLASH_STATIC_M_FIXED_ONLY:-auto}
export DT_SPLASH_KV_MASK_LAST_ONLY=${DT_SPLASH_KV_MASK_LAST_ONLY:-1}
export DT_JAX_PRECOMPUTE_STATIC=${DT_JAX_PRECOMPUTE_STATIC:-1}
export DT_JAX_FOLD_Q_SCALE=${DT_JAX_FOLD_Q_SCALE:-1}
export DT_JAX_STATIC_FIXED_M=${DT_JAX_STATIC_FIXED_M:-1}
export DT_VAE_LOCAL_SHARD_MAP=${DT_VAE_LOCAL_SHARD_MAP:-1}
export DT_VAE_BLOCK_Q=${DT_VAE_BLOCK_Q:-1024}
export DT_VAE_BLOCK_KV=${DT_VAE_BLOCK_KV:-1024}
export LIBTPU_INIT_ARGS=${LIBTPU_INIT_ARGS:-"--xla_tpu_dvfs_p_state=7 --xla_tpu_enable_latency_hiding_scheduler=true --xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_fuse_all_reduce=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_overlap_compute_collective_tc=true --xla_enable_async_all_gather=true --xla_tpu_enable_async_all_to_all=true --xla_jf_spmd_threshold_for_windowed_einsum_mib=1000000 --xla_tpu_enable_sparse_core_collective_offload_all_reduce=true --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all=true --xla_tpu_enable_concurrent_sparse_core_offloading=true --xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true --xla_tpu_scheduler_using_real_cost_model=true --xla_tpu_use_aggressive_scheduling=true --xla_tpu_enable_scheduler_memory_pressure_tracking=true${_vmem_flag}"}
exec "${PYTHON:-python}" -u -m diffusers_tpu.models.minimax_h3.jax_server \
  --requests "$REQ" --compile-cache "$CC" \
  --block-kv 4096 --pad-sequence-to 2048 --vae-tile-overlap-px 32 "$@"
