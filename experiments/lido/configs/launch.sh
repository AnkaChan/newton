#!/usr/bin/env bash
# Launch one training run of the 2026-10 ablation campaign on one or more GPUs of this machine.
# Usage: bash experiments/lido/configs/launch.sh <config.json> <run-dir> <gpus, e.g. 0 or 0,1,2,3> <master-port> [extra train args]
# Example: bash experiments/lido/configs/launch.sh experiments/lido/configs/ablation_24h/base_s73.json generated/ablation_20261009/base_s73 0 29601
# The run directory must not exist yet unless --resume is among the extra arguments. Runs from the repository root.
set -euo pipefail
cd "$(dirname "$0")/../../.."
CONFIG=$1; RUN=$2; GPUS=$3; PORT=$4; shift 4
NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)
if [ -e "$RUN/report.json" ] && ! printf '%s ' "$@" | grep -q -- '--resume'; then
  echo "refusing to start into an existing run directory $RUN without --resume" >&2; exit 2
fi
mkdir -p "$RUN/logs"
cp "$CONFIG" "$RUN/config.json"
export NCCL_P2P_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=10800 TORCH_NCCL_ENABLE_MONITORING=0 LIDO_COLLECTIVE_TIMEOUT_S=10800
exec env CUDA_VISIBLE_DEVICES="$GPUS" .venv/bin/python -m torch.distributed.run --nproc_per_node "$NPROC" --master_addr 127.0.0.1 --master_port "$PORT" \
  -m experiments.lido.train --config "$RUN/config.json" --run-dir "$RUN" "$@" 2>&1 | tee -a "$RUN/logs/train.log"
