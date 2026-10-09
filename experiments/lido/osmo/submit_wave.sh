#!/usr/bin/env bash
# Print (or run with --go) the osmo submit commands of the ablation wave with Anka's first-fit rule of 2026-10-09:
# 8 GPUs for the most expensive arms, 4 for the middle, 2 for the cheap ones (8 CPU cores and 32 GiB per GPU).
# Order: the 8-GPU jobs first, then 4, then 2, so the scarce 8-GPU nodes go to the arms that need them.
# Usage: bash experiments/lido/osmo/submit_wave.sh [l40-platform] [ring2-platform] [--go] [seeds, default "73"]
set -euo pipefail
cd "$(dirname "$0")/../../.."
L40=${1:-ovx-l40}; RING2=${2:-ovx-l40s}; GO=${3:-}; SEEDS=${4:-73}  # one seed only (Anka, 2026-10-09)
declare -A GPUS=( [L2ring2]=8 [L1ring2]=8 [L3ring1]=8 [w256]=8 [L2ring1]=4 [L3face]=4 [heads12]=4 [base]=4 [scaled]=4 [nopenalty]=4 [no_head]=4 [w128]=4 [contact_add]=4 [L2face]=2 [edge48]=2 [L1face]=2 )
ORDER="L2ring2 L1ring2 L3ring1 w256 L2ring1 L3face heads12 base scaled nopenalty no_head w128 contact_add L2face edge48 L1face"
# w256, w128 and contact_add were added on 2026-10-09 23:50 UTC (Anka); submit them one by one through the inbox
for arm in $ORDER; do
  for seed in $SEEDS; do
    cfg=experiments/lido/configs/ablation_8gpu/${arm}_s${seed}.json; [ -f "$cfg" ] || { echo "missing $cfg" >&2; continue; }
    n=${GPUS[$arm]}; platform=$L40
    case "$arm" in L1ring2|L2ring2) platform=$RING2;; esac
    cmd="osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=$arm seed=$seed platform=$platform num_gpu=$n num_cpu=$((8 * n)) memory=$((32 * n))"
    if [ "$GO" = "--go" ]; then echo "+ $cmd"; eval "$cmd"; else echo "$cmd"; fi
  done
done
