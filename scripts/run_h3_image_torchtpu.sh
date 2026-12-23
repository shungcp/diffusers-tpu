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
export DT_SPMD_SAFE=1 DT_OURS_BQ=2048 DT_OURS_BKV=4096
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
# Save compiled DiT programs and load them in later processes, skipping Dynamo (v7x-8 2048x2048
# warm first run 14.6 -> 6.7 s, bit-identical). DT_AOT_PERSIST= (empty) turns it off.
export DT_AOT_PERSIST=${DT_AOT_PERSIST-$HOME/.cache/diffusers_tpu/aot_programs}
exec "${PYTHON:-python}" -m torch.distributed.run --nproc_per_node 8 --master_port $((BASE + 10)) \
  -m diffusers_tpu.backends.torchtpu_h3_image \
  --steps 6 --seed 42 --aot-group 10 --aot-vae-group 12 \
  --out out --tag h3_image_torchtpu "$@"
