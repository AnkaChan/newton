#!/bin/bash
# Record the nine NeIO stage 1 demo scenes.
#
#   experiments/neio/demos/run_scenes.sh <out_dir> [main|ablation] [rigid_e|rigid_c|rigid_two_scales]
#
#   main:     every scene with the SolverVBD look reference and NeIO at 10 and 30 iterations (27 runs)
#   ablation: the four ablation arms on the seven contact scenes (28 runs)
# A run whose .json result exists is skipped, so the script can be started again.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
O=$(realpath -m "${1:?usage: run_scenes.sh <out_dir> [main|ablation] [rigid_e|rigid_c|rigid_two_scales]}")
SET=${2:-main}
RIGID=${3:-rigid_e}
mkdir -p "$O"
cd "$HERE/../../.." || exit 1
PYTHON=${PYTHON:-.venv/bin/python}

one() {
  [ -f "$O/$1_$2.json" ] && return 0
  timeout 1800 $PYTHON -m experiments.neio.demos.record $1 $2 "$O" --rigid=$RIGID > "$O/$1_$2.log" 2>&1
  echo "$1 $2 exit=$?" >> "$O/done.txt"
}
if [ "$SET" = "main" ]; then
  for scene in rigid_chain box_stack chain_on_ground cloth_hang cloth_sphere tet_drop cloth_on_boxes box_on_soft grasp; do
    for arm in vbd neio10 neio30; do one $scene $arm; done
  done
else
  for scene in box_stack chain_on_ground tet_drop cloth_sphere cloth_on_boxes box_on_soft grasp; do
    for arm in neio30_split neio30_velocity neio30_clear neio30_keepscale; do one $scene $arm; done
  done
fi
