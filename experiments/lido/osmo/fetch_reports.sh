#!/usr/bin/env bash
# Mirror the OSMO jobs' report branches into local run directories, one per run, for the campaign board and the
# benchmark. Each job force-pushes its report files to the branch osmo/<arm>_s<seed> (osmo/<arm>_s<seed>-migrated for
# a migrated run) under experiments/lido/docs/osmo_runs/<run>/ (see lido.yaml.j2). This script fetches every osmo/*
# branch of the private repository and writes those files into <out-dir>/<run>/; a run whose branch is gone keeps
# its local copy.
# Usage: bash experiments/lido/osmo/fetch_reports.sh <out-dir> [--checkpoints] [repo-url]
#   --checkpoints  also extract latest.pt and best_validation.pt (a finished job adds them with its final push)
set -euo pipefail
OUT=${1:?usage: fetch_reports.sh <out-dir> [--checkpoints] [repo-url]}; shift
REPO=https://github.com/AnkaChan/newton-lido.git; CKPT=0
for a in "$@"; do case "$a" in --checkpoints) CKPT=1;; *) REPO=$a;; esac; done
FILES="progress.json report.json epochs.csv config.json failure.json train_tail.log"
[ "$CKPT" = 1 ] && FILES="$FILES latest.pt best_validation.pt"
cd "$(dirname "$0")/../../.."
git fetch -q --prune "$REPO" '+refs/heads/osmo/*:refs/remotes/osmo/*'
n=0
for b in $(git for-each-ref --format='%(refname:short)' refs/remotes/osmo/); do
  run=${b#osmo/}; mkdir -p "$OUT/$run"
  for f in $FILES; do
    path="$b:experiments/lido/docs/osmo_runs/$run/$f"
    mkdir -p "$OUT/$run"  # another loop may prune directories under $OUT while this runs
    if git cat-file -e "$path" 2>/dev/null; then git show "$path" > "$OUT/$run/$f"
    elif [ "$f" = report.json ] && git cat-file -e "$path.gz" 2>/dev/null; then git show "$path.gz" | gunzip -c > "$OUT/$run/$f"  # long runs publish report.json gzip-compressed (GitHub's 100 MB file limit)
    else rm -f "$OUT/$run/$f"; fi
  done
  if [ "$CKPT" = 1 ]; then  # epoch checkpoints kept by keep_epochs (epoch_0060.pt, ...)
    for f in $(git ls-tree --name-only "$b:experiments/lido/docs/osmo_runs/$run/" 2>/dev/null | grep -E '^epoch_[0-9]+\.pt$'); do
      git show "$b:experiments/lido/docs/osmo_runs/$run/$f" > "$OUT/$run/$f"
    done
  fi
  n=$((n + 1))
done
echo "fetched $n report branches into $OUT"
