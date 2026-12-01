#!/bin/bash
# Dispatch a JAX / torchax or torch_tpu command concurrently across the two
# GKE TPU v7x-16 (2x2x2) dev pods (tpu7x-16-host0 and tpu7x-16-host1).
#
# Usage:
#   # JAX / torchax (runs identical command on both hosts with TPU_WORKER_ID=0/1):
#   bash scripts/run_v7x16_pod.sh --mode jax -- \
#     /workspace/venvs/venv_052/bin/python -u -m diffusers_tpu.models.moss_image.jax_pipeline ...
#
#   # torch_tpu (runs 2-node x 8-rank = 16-rank torchrun with TORCH_TPU_TOPOLOGY=2,2,2,2):
#   bash scripts/run_v7x16_pod.sh --mode torch_tpu -- \
#     -m diffusers_tpu.backends.torchtpu_moss_image --repo ... --inputs ...
#
# Options:
#   --mode jax|torch_tpu     Execution mode (default: jax)
#   --python PATH            Python binary for torch_tpu (default: /workspace/venvs/venv_tt/bin/python)
#   --repo-dir PATH          Repo path inside pod (default: /workspace/shun/route_c_repo)
#   --host1-log PATH         Where to save host1 stdout/stderr locally (default: /tmp/v7x16_host1_$$.log)
#   --port-base PORT         Base TCP port for torch_tpu SliceBuilder + rendezvous (default: random 22000-29000)
#   --env KEY=VAL            Extra env var forwarded to both pods (repeatable)
set -euo pipefail

MODE="jax"
PYTHON_TT="/workspace/venvs/venv_tt/bin/python"
REPO_DIR="/workspace/shun/route_c_repo"
HOST1_LOG="/tmp/v7x16_host1_$$.log"
PORT_BASE=""
EXTRA_ENVS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --python) PYTHON_TT="$2"; shift 2 ;;
    --repo-dir) REPO_DIR="$2"; shift 2 ;;
    --host1-log) HOST1_LOG="$2"; shift 2 ;;
    --port-base) PORT_BASE="$2"; shift 2 ;;
    --env) EXTRA_ENVS+=("$2"); shift 2 ;;
    --) shift; break ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ $# -eq 0 ]; then
  echo "Usage: $0 [--mode jax|torch_tpu] [--env K=V ...] -- <command...>" >&2
  exit 2
fi

POD0=$(kubectl get pod -l app=tpu7x-16-dev,role=host0 --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
POD1=$(kubectl get pod -l app=tpu7x-16-dev,role=host1 --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
IP0=$(kubectl get pod "$POD0" -o jsonpath='{.status.podIP}')
IP1=$(kubectl get pod "$POD1" -o jsonpath='{.status.podIP}')

if [ -z "$POD0" ] || [ -z "$POD1" ] || [ -z "$IP0" ] || [ -z "$IP1" ]; then
  echo "ERROR: Both tpu7x-16-host0 and tpu7x-16-host1 pods must be Running with podIPs." >&2
  exit 1
fi

if [ -z "$PORT_BASE" ]; then
  PORT_BASE=$((22000 + (RANDOM % 700) * 10))
fi

# Safely quote user command args for remote bash -lc.
CMD_QUOTED=""
for arg in "$@"; do
  CMD_QUOTED+=" $(printf '%q' "$arg")"
done

ENV_EXPORT="export PYTHONPATH=$(printf '%q' "$REPO_DIR")\${PYTHONPATH:+:\$PYTHONPATH};"
for kv in "${EXTRA_ENVS[@]}"; do
  ENV_EXPORT+=" export $(printf '%q' "$kv");"
done

if [ "$MODE" = "jax" ]; then
  REMOTE0="$ENV_EXPORT export TPU_WORKER_ID=0; cd $(printf '%q' "$REPO_DIR") &&$CMD_QUOTED"
  REMOTE1="$ENV_EXPORT export TPU_WORKER_ID=1; cd $(printf '%q' "$REPO_DIR") &&$CMD_QUOTED"
elif [ "$MODE" = "torch_tpu" ]; then
  SB_ADDRS=""
  for j in $(seq 0 7); do
    SB_ADDRS+="${IP0}:$((PORT_BASE + j)),"
  done
  for j in $(seq 0 7); do
    SB_ADDRS+="${IP1}:$((PORT_BASE + j)),"
  done
  SB_ADDRS="${SB_ADDRS%,}"
  MPORT=$((PORT_BASE + 10))
  TT_COMMON="$ENV_EXPORT export TORCH_TPU_TOPOLOGY=2,2,2,2; export TORCH_TPU_SLICEBUILDER_ADDRESSES=$(printf '%q' "$SB_ADDRS"); export DT_SPMD_SAFE=\${DT_SPMD_SAFE:-1}; export TORCHINDUCTOR_AUTOGRAD_CACHE=0; if [ -z \"\${LD_PRELOAD:-}\" ] && [ -r /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]; then export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4; fi;"
  REMOTE0="$TT_COMMON export TPU_WORKER_ID=0; cd $(printf '%q' "$REPO_DIR") && $(printf '%q' "$PYTHON_TT") -m torch.distributed.run --nnodes=2 --nproc_per_node=8 --node_rank=0 --master_addr=$(printf '%q' "$IP0") --master_port=$MPORT$CMD_QUOTED"
  REMOTE1="$TT_COMMON export TPU_WORKER_ID=1; cd $(printf '%q' "$REPO_DIR") && $(printf '%q' "$PYTHON_TT") -m torch.distributed.run --nnodes=2 --nproc_per_node=8 --node_rank=1 --master_addr=$(printf '%q' "$IP0") --master_port=$MPORT$CMD_QUOTED"
else
  echo "Unknown --mode '$MODE' (expected jax or torch_tpu)" >&2
  exit 2
fi

echo "[v7x-16] mode=$MODE host0=$POD0($IP0) host1=$POD1($IP1) host1_log=$HOST1_LOG" >&2

PID1=""
cleanup() {
  if [ -n "$PID1" ] && kill -0 "$PID1" 2>/dev/null; then
    kill "$PID1" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

kubectl exec "$POD1" -- bash -lc "$REMOTE1" >"$HOST1_LOG" 2>&1 &
PID1=$!

set +e
kubectl exec "$POD0" -- bash -lc "$REMOTE0"
RC0=$?
wait "$PID1"
RC1=$?
set -e

if [ "$RC0" -ne 0 ] || [ "$RC1" -ne 0 ]; then
  echo "[v7x-16] FAILED: host0_rc=$RC0 host1_rc=$RC1" >&2
  echo "--- host1 log tail ($HOST1_LOG) ---" >&2
  tail -n 60 "$HOST1_LOG" >&2 || true
  exit $((RC0 != 0 ? RC0 : RC1))
fi
if [ "$MODE" = "jax" ] && [ -s "$HOST1_LOG" ]; then
  echo "--- [host1 stdout/stderr] ---"
  cat "$HOST1_LOG"
fi
