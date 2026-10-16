#!/usr/bin/env bash
# Replace a report branch by ONE parentless commit with the strict content (repository content rules, section 2):
# the report files, latest.pt, best_validation.pt and the epoch checkpoints at every 20th epoch. For the branches of
# cancelled or finished runs that were written by the old template (one commit per report, every epoch kept).
# Only after the run's training job is cancelled or finished and its last benchmark has started (a job that still
# pushes would overwrite the rewrite; a benchmark reads its checkpoints at start).
# Usage: bash experiments/lido/osmo/strict_rewrite_branch.sh <repo-url> <branch> [--dry-run]
#   e.g. bash experiments/lido/osmo/strict_rewrite_branch.sh git@github.com:AnkaChan/newton-lido.git osmo/L3combo_s73-comboall
# The blobs stay on the server (they are reachable from the old head when the push is negotiated), so the push sends
# only the new tree and commit; the old commits become unreachable and GitHub's garbage collection frees them.
set -euo pipefail
URL=${1:?usage: strict_rewrite_branch.sh <repo-url> <branch> [--dry-run]}; BRANCH=${2:?usage: ... <branch>}; DRY=${3:-}
cd "$(dirname "$0")/../../.."
export GIT_ASKPASS= GIT_TERMINAL_PROMPT=0
chmod 600 ~/.config/lido/github_user_ed25519 2>/dev/null || true
git fetch -q --filter=blob:none "$URL" "refs/heads/$BRANCH"
HEAD_SHA=$(git rev-parse FETCH_HEAD)
RUN=${BRANCH#osmo/}
DIR="experiments/lido/docs/osmo_runs/$RUN"
mapfile -t ENTRIES < <(git ls-tree -r "$HEAD_SHA" -- "$DIR" | awk '{print $1" "$3" "$4}')
[ "${#ENTRIES[@]}" -gt 0 ] || { echo "no files under $DIR on $BRANCH" >&2; exit 2; }
keep() {  # path -> 0 when the strict content keeps it
  local f; f=$(basename "$1")
  case "$f" in
    config.json|progress.json|report.json|report.json.gz|epochs.csv|train_tail.log|failure.json|latest.pt|best_validation.pt) return 0 ;;
    epoch_*.pt) local n=${f#epoch_}; n=${n%.pt}; n=$((10#$n)); [ $((n % 20)) -eq 0 ] && return 0 || return 1 ;;
    *) return 1 ;;
  esac
}
IDX=$(mktemp -u); export GIT_INDEX_FILE=$IDX
kept=0; dropped=0
for e in "${ENTRIES[@]}"; do
  mode=${e%% *}; rest=${e#* }; sha=${rest%% *}; path=${rest#* }
  if keep "$path"; then git update-index --add --cacheinfo "$mode,$sha,$path"; kept=$((kept+1)); else dropped=$((dropped+1)); fi
done
TREE=$(git write-tree); unset GIT_INDEX_FILE; rm -f "$IDX"
COMMIT=$(git -c commit.gpgsign=false commit-tree "$TREE" -m "osmo $RUN: strict report (rules section 2), rewritten from $(git rev-parse --short "$HEAD_SHA") on $(date -u +%Y-%m-%dT%H:%MZ)")
echo "$BRANCH: $kept files kept, $dropped dropped; $(git rev-list --count "$HEAD_SHA") commits -> 1; new commit ${COMMIT:0:10}"
if [ "$DRY" = "--dry-run" ]; then echo "(dry run, nothing pushed)"; exit 0; fi
LIDO_PUSH_ALLOW_LARGE="strict rewrite of $BRANCH keeps the run's checkpoints" git push -q -f "$URL" "$COMMIT:refs/heads/$BRANCH"
echo "pushed; remote head now $(git ls-remote "$URL" "refs/heads/$BRANCH" | cut -c1-10)"
