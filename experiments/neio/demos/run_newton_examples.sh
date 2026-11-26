#!/bin/bash
# Record Newton examples with their own solver and with SolverNeIO.
#
#   experiments/neio/demos/run_newton_examples.sh <out_dir> [jobs_file] [parallel_runs] [rigid checkpoint]
#
# jobs_file (default: newton_examples.txt next to this script) has one line per example:
#   <example> <frames> [arguments of the example]
# Each example gets three runs: newton (as it ships), neio (the example's iteration count) and neio30
# (30 iterations). A run whose .json result exists is skipped, so the script can be started again.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
O=$(realpath -m "${1:?usage: run_newton_examples.sh <out_dir> [jobs_file] [parallel_runs]}")
JOBS=$(realpath "${2:-$HERE/newton_examples.txt}")
PARALLEL=${3:-3}
RIGID=${4:-rigid_e}
mkdir -p "$O"
cd "$HERE/../../.." || exit 1
PYTHON=${PYTHON:-.venv/bin/python}

run_one() {
  name=$1; frames=$2; arm=$3; shift 3
  [ -f "$O/${name}_${arm}.json" ] && return 0
  options="--frames=$frames"
  case $arm in
    newton) solver=newton ;;
    neio)   solver=neio; options="$options --rigid=$RIGID" ;;
    neio30) solver=neio; options="$options --rigid=$RIGID --iterations=30 --tag=neio30" ;;
  esac
  if [ $# -gt 0 ]; then options="$options -- $*"; fi
  timeout 3600 $PYTHON -m experiments.neio.demos.newton_examples $name $solver "$O" $options > "$O/${name}_${arm}.log" 2>&1
  echo "$name $arm exit=$?" >> "$O/done.txt"
}
export -f run_one; export O PYTHON RIGID

grep -v '^\s*#' "$JOBS" | while read -r name frames extra; do
  [ -z "$name" ] && continue
  for arm in newton neio neio30; do echo "$name $frames $arm${extra:+ $extra}"; done   # no trailing blank: xargs -L
done | xargs -P "$PARALLEL" -L 1 bash -c 'run_one $0 "$@"'
