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
# torch_tpu environments usually lack torchvision; diffusers only needs a few names from it.
export PYTHONPATH=$R/compat/torchvision_stub${PYTHONPATH:+:$PYTHONPATH}
# SparseCore collective offload + Q-slab FSDP pipeline (libtpu 0.0.55+):
# v6e-8 lossless 124.0 -> 97.5 s (aot-group 5); v7x-8 lossless 85.1 -> 77.1 s
# (76.7 s at aot-group 10), lossy 26.9 -> 24.2 s. Override any variable to disable.
_n_vfio=$(ls /dev/vfio/[0-9]* 2>/dev/null | wc -l || echo 0)
_vmem_flag=""
if [ "$_n_vfio" -ge 8 ]; then
  _vmem_flag=" --xla_tpu_scoped_vmem_limit_kib=65536"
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
# A prompt that crosses into a new text bucket compiles its DiT program in the
# background once the text tower starts streaming its layers (the copies wait
# in C++, so the compile does not slow the encoder through the GIL): 768p
# ref2va crossing 7424 -> 7680 rows 189.9 -> 182.9 s (c867). Same-bucket
# prompts trigger nothing. DT_DIT_PRECOMPILE=0 turns it off.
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
  --no-offload --aot-group "${DT_AOT_GROUP:-5}" --prefetch 1 --kv-block 4096 --no-pretranspose \
  --out out --tag "torchtpu_$WF" ${EXTRA[@]+"${EXTRA[@]}"} "$@"
