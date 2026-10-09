#!/usr/bin/env bash
# Print (or run with --go) the osmo submit commands of the ablation wave: every arm of the plan at both seeds,
# minus the runs already running on the DGXC VMs. The two-ring arms ask for 1 GPU on H100 when a dgx-h100 pool
# is given as the second argument, else they stay on the L40 pool with the others.
# Usage: bash experiments/lido/osmo/submit_wave.sh [l40-platform] [ring2-platform] [--go] [seed]
# Prints the 13 arms of one seed (default 73) at 8 GPUs each; the two-ring arms go to the second platform.
set -euo pipefail
cd "$(dirname "$0")/../../.."
L40=${1:-ovx-l40}; H100=${2:-}; GO=${3:-}; SEED=${4:-73}
for cfg in experiments/lido/configs/ablation_8gpu/*_s${SEED}.json; do
  name=$(basename "$cfg" .json); arm=${name%_s*}; seed=${name##*_s}
  platform=$L40
  case "$arm" in L1ring2|L2ring2) [ -n "$H100" ] && platform=$H100;; esac
  cmd="osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=$arm seed=$seed platform=$platform"
  if [ "$GO" = "--go" ]; then echo "+ $cmd"; eval "$cmd"; else echo "$cmd"; fi
done
