#!/usr/bin/env bash
# The benchmark job inside an OSMO container (lido.yaml.j2, job=bench, args="..."): fetch a state set from the
# assets branch and checkpoints from report branches, score them over the job's GPUs with
# `python -m experiments.lido.bench run` (one process per GPU, the checkpoints split round-robin), merge with
# `compare` + `report`, and push the results to the branch osmo/bench-<name>. Runs in the repository root with the
# virtual environment built by the template. README section 10.
# Usage: bench_job.sh --set <assets bench/<set>> --runs <run>... [--files latest.pt best_validation.pt]
#                     [--tiers A B] [--quick] [--gpus N] --name <result name>
set -uo pipefail
SET=""; NAME=""; TIERS="A B"; QUICK=""; GPUS=""; RUNS=(); FILES=(latest.pt best_validation.pt)
while [ $# -gt 0 ]; do
  case "$1" in
    --set) SET=$2; shift 2;;
    --name) NAME=$2; shift 2;;
    --tiers) TIERS=""; shift; while [ $# -gt 0 ] && [[ $1 != --* ]]; do TIERS="$TIERS $1"; shift; done;;
    --quick) QUICK="--quick"; shift;;
    --gpus) GPUS=$2; shift 2;;
    --runs) shift; RUNS=(); while [ $# -gt 0 ] && [[ $1 != --* ]]; do RUNS+=("$1"); shift; done;;
    --files) shift; FILES=(); while [ $# -gt 0 ] && [[ $1 != --* ]]; do FILES+=("$1"); shift; done;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$SET" ] && [ -n "$NAME" ] && [ ${#RUNS[@]} -gt 0 ] || { echo "usage: bench_job.sh --set <set> --runs <run>... --name <name> [--files ...] [--tiers ...] [--quick] [--gpus N]" >&2; exit 2; }
PY=.venv/bin/python; [ -x "$PY" ] || PY=python
[ -n "$GPUS" ] || GPUS=$(nvidia-smi -L 2>/dev/null | wc -l); [ "$GPUS" -ge 1 ] || GPUS=1
echo "[INFO] bench job $NAME: set $SET, ${#RUNS[@]} runs x ${FILES[*]}, tiers $TIERS $QUICK, $GPUS GPUs $(date -u)"

# --- the state set from the assets branch (unstaged again so the result commit stays small)
git fetch -q origin assets && git checkout -q FETCH_HEAD -- "bench/$SET/" && git rm -rq --cached "bench/$SET/" >/dev/null 2>&1  # FETCH_HEAD: the clone is single-branch, origin/assets does not exist
STATES="bench/$SET"; [ -f "$STATES/manifest.json" ] || { echo "no manifest in $STATES" >&2; exit 1; }
echo "[INFO] state set: $(ls "$STATES"/state_*.pt | wc -l) states"

# --- the checkpoints from the report branches
CK=bench_ckpts; mkdir -p "$CK"; LIST=()
for run in "${RUNS[@]}"; do
  git fetch -q origin "osmo/$run" || { echo "[WARN] no report branch osmo/$run"; continue; }
  mkdir -p "$CK/$run"
  for f in "${FILES[@]}"; do
    p="FETCH_HEAD:experiments/lido/docs/osmo_runs/$run/$f"
    if git cat-file -e "$p" 2>/dev/null; then git show "$p" > "$CK/$run/$f" && LIST+=("$CK/$run/$f"); else echo "[WARN] $run has no $f"; fi
  done
done
[ ${#LIST[@]} -gt 0 ] || { echo "no checkpoints fetched" >&2; exit 1; }
echo "[INFO] ${#LIST[@]} checkpoints"

# --- the scoring: one process per GPU, the checkpoints split round-robin
OUT="bench_results/$NAME"; mkdir -p "$OUT"
for ((g = 0; g < GPUS; g++)); do
  mine=(); for ((i = g; i < ${#LIST[@]}; i += GPUS)); do mine+=("${LIST[$i]}"); done
  [ ${#mine[@]} -gt 0 ] || continue
  # shellcheck disable=SC2086
  "$PY" -m experiments.lido.bench run --checkpoints "${mine[@]}" --states "$STATES" --out "$OUT" --devices "cuda:$g" --tiers $TIERS $QUICK > "$OUT/gpu$g.log" 2>&1 &
done
wait
"$PY" -m experiments.lido.bench compare --out "$OUT" --states "$STATES" && "$PY" -m experiments.lido.bench report --out "$OUT"
STATUS=$?
echo "[INFO] scoring exited with $STATUS"

# --- the results to the branch osmo/bench-<name> (small files only)
DST="experiments/lido/docs/osmo_bench/$NAME"; mkdir -p "$DST"
cp "$OUT"/benchmark.json "$OUT"/index.html "$OUT"/gpu*.log "$DST/" 2>/dev/null || true
# a checkpoint label holds a slash (<run>/latest), so its directory is two levels down; keep the relative paths
while IFS= read -r f; do
  rel=$(dirname "${f#"$OUT"/}"); mkdir -p "$DST/$rel" && cp "$(dirname "$f")"/*.json "$DST/$rel/" 2>/dev/null || true
done < <(find "$OUT" -name checkpoint.json)
# one parentless commit that replaces the branch head: the branch holds only the results directory (repository content
# rules, 2026-10-15); built in a temporary index so the job's checkout stays untouched
IDX="$(mktemp -u)"
GIT_INDEX_FILE="$IDX" git add -f "$DST" && TREE=$(GIT_INDEX_FILE="$IDX" git write-tree) \
  && COMMIT=$(git -c commit.gpgsign=false commit-tree "$TREE" -m "osmo bench $NAME: results $(date -u +%Y-%m-%dT%H:%MZ), code $(git rev-parse --short HEAD)") \
  && git push -q -f origin "$COMMIT:refs/heads/osmo/bench-$NAME" && echo "[INFO] results pushed to osmo/bench-$NAME" || echo "[WARN] result push failed"
rm -f "$IDX"
exit "$STATUS"
