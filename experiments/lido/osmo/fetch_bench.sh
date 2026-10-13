#!/usr/bin/env bash
# Fetch the results of an OSMO benchmark job (branch osmo/bench-<name>, written by bench_job.sh) into a local
# directory, then rebuild and publish the page from here (the publishing credentials live on this machine only):
#   bash experiments/lido/osmo/fetch_bench.sh <name> <out-dir> [repo-url]
#   uv run -m experiments.lido.bench report --out <out-dir> --publish-slug <slug>
set -euo pipefail
NAME=${1:?usage: fetch_bench.sh <name> <out-dir> [repo-url]}; OUT=${2:?usage: fetch_bench.sh <name> <out-dir> [repo-url]}
REPO=${3:-https://github.com/AnkaChan/newton-lido.git}
cd "$(dirname "$0")/../../.."
git fetch -q "$REPO" "+refs/heads/osmo/bench-$NAME:refs/remotes/osmo/bench-$NAME"
mkdir -p "$OUT"
git archive "refs/remotes/osmo/bench-$NAME" "experiments/lido/docs/osmo_bench/$NAME" | tar -x -C "$OUT" --strip-components=5
echo "fetched osmo/bench-$NAME into $OUT: $(ls "$OUT" | wc -l) entries"
