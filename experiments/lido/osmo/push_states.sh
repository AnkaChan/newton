#!/usr/bin/env bash
# Push a benchmark state set (manifest.json + state_NNNN.pt, no raw/ captures) to the assets branch of the private
# repository under bench/<name>/, in commits of CHUNK files each (GitHub refuses very large single pushes), so that
# an OSMO benchmark job can fetch it (bench_job.sh --set <name>). Re-running skips files already on the branch.
# Usage: bash experiments/lido/osmo/push_states.sh <set-dir> <name>
# Environment: LIDO_REMOTE (default: the remote whose URL has "newton-lido"); CHUNK (default 40); DRY_RUN=1 = no push.
set -euo pipefail
SET_DIR=${1:?usage: push_states.sh <set-dir> <name>}; NAME=${2:?usage: push_states.sh <set-dir> <name>}
CHUNK=${CHUNK:-40}
cd "$(dirname "$0")/../../.."
REMOTE=${LIDO_REMOTE:-$(git remote -v | awk '/newton-lido/ && /push/ {print $1; exit}')}
[ -n "$REMOTE" ] || { echo "no git remote of the private repository found; set LIDO_REMOTE" >&2; exit 1; }
[ -f "$SET_DIR/manifest.json" ] || { echo "missing $SET_DIR/manifest.json" >&2; exit 1; }
git fetch -q "$REMOTE" assets
WT=$(mktemp -d "${TMPDIR:-/tmp}/lido_states.XXXXXX")
git worktree add -q --detach "$WT" "$REMOTE/assets"
trap 'git worktree remove --force "$WT" 2>/dev/null || true' EXIT
DST="$WT/bench/$NAME"; mkdir -p "$DST"
files=("$SET_DIR"/manifest.json "$SET_DIR"/state_*.pt)
pending=()
for f in "${files[@]}"; do [ -f "$DST/$(basename "$f")" ] || pending+=("$f"); done
echo "${#pending[@]} of ${#files[@]} files to push to bench/$NAME ($(du -shc "${pending[@]}" 2>/dev/null | tail -1 | cut -f1))"
i=0; n=0
while [ $i -lt ${#pending[@]} ]; do
  batch=("${pending[@]:$i:$CHUNK}"); i=$((i + CHUNK)); n=$((n + 1))
  for f in "${batch[@]}"; do cp "$f" "$DST/"; done
  git -C "$WT" add "bench/$NAME"
  git -C "$WT" commit -q -m "assets: bench/$NAME part $n ($(hostname), $(date -u +%Y-%m-%dT%H:%MZ))"
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY_RUN=1: part $n committed, not pushed"; else
    git -C "$WT" push -q "$REMOTE" HEAD:assets && echo "pushed part $n (${#batch[@]} files) $(date -u +%H:%M:%S)"; fi
done
echo "bench/$NAME complete on the assets branch of $REMOTE"
