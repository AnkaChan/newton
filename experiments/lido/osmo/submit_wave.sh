#!/usr/bin/env bash
# Print (or run with --go) the osmo submit commands of the ablation wave: every arm of the plan at both seeds,
# minus the runs already running on the DGXC VMs. The two-ring arms ask for 1 GPU on H100 when a dgx-h100 pool
# is given as the second argument, else they stay on the L40 pool with the others.
# Usage: bash experiments/lido/osmo/submit_wave.sh [l40-platform] [h100-platform] [--go]
set -euo pipefail
cd "$(dirname "$0")/../../.."
L40=${1:-ovx-l40}; H100=${2:-}; GO=${3:-}
SKIP=" base_s73 heads12_s73 L1face_s73 L2ring1_s73 no_head_s73 scaled_s73 "
for cfg in experiments/lido/configs/ablation_24h/*.json; do
  name=$(basename "$cfg" .json); arm=${name%_s*}; seed=${name##*_s}
  case " $SKIP " in *" $name "*) continue;; esac
  platform=$L40
  case "$arm" in L1ring2|L2ring2) [ -n "$H100" ] && platform=$H100;; esac
  cmd="osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=$arm seed=$seed platform=$platform"
  if [ "$GO" = "--go" ]; then echo "+ $cmd"; eval "$cmd"; else echo "$cmd"; fi
done
