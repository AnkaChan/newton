#!/usr/bin/env bash
# Push a local run's latest checkpoint and records to the assets branch of the private repository under
# migrate/<run>/, so that an OSMO job submitted with `--set migrate=1` continues the run: lido.yaml.j2 fetches these
# files when its run directory has no checkpoint yet. Stop the local run first, so latest.pt is the last one.
# Usage: bash experiments/lido/osmo/migrate_push.sh <run-dir> [run-name] [config-label]
#   run-dir       the local run directory: checkpoints/latest.pt, report.json, progress.json, epochs.csv, config.json
#   run-name      <arm>_s<seed> as the job names it (default: the directory name)
#   config-label  config.json is stored as config_<label>.json; the label says where the run came from (default dgxc_1gpu)
# Environment: LIDO_REMOTE = the git remote of the private repository (default: the one whose URL has "newton-lido");
#              DRY_RUN=1 commits in a temporary worktree but does not push.
set -euo pipefail
RUN_DIR=${1:?usage: migrate_push.sh <run-dir> [run-name] [config-label]}
RUN=${2:-$(basename "$RUN_DIR")}; LABEL=${3:-dgxc_1gpu}
cd "$(dirname "$0")/../../.."
REMOTE=${LIDO_REMOTE:-$(git remote -v | awk '/newton-lido/ && /push/ {print $1; exit}')}
[ -n "$REMOTE" ] || { echo "no git remote of the private repository found; set LIDO_REMOTE" >&2; exit 1; }
[ -f "$RUN_DIR/checkpoints/latest.pt" ] || { echo "missing $RUN_DIR/checkpoints/latest.pt" >&2; exit 1; }
git fetch -q "$REMOTE" assets
WT=$(mktemp -d "${TMPDIR:-/tmp}/lido_migrate.XXXXXX")
git worktree add -q --detach "$WT" "$REMOTE/assets"
trap 'git worktree remove --force "$WT" 2>/dev/null || true' EXIT
mkdir -p "$WT/migrate/$RUN"
cp "$RUN_DIR/checkpoints/latest.pt" "$WT/migrate/$RUN/latest.pt"
if [ -f "$RUN_DIR/checkpoints/best_validation.pt" ]; then cp "$RUN_DIR/checkpoints/best_validation.pt" "$WT/migrate/$RUN/best_validation.pt"; fi  # keeps the best epoch of the first part
for f in report.json progress.json epochs.csv; do
  if [ -f "$RUN_DIR/$f" ]; then cp "$RUN_DIR/$f" "$WT/migrate/$RUN/$f"; fi
  # GitHub rejects files above 100 MB; a long run's report.json is stored gzip-compressed (lido.yaml.j2 unpacks it)
  if [ "$f" = report.json ] && [ -f "$WT/migrate/$RUN/$f" ] && [ "$(stat -c %s "$WT/migrate/$RUN/$f")" -gt 41943040 ]; then
    gzip -c "$WT/migrate/$RUN/$f" > "$WT/migrate/$RUN/$f.gz" && rm -f "$WT/migrate/$RUN/$f"
  fi
done
if [ -f "$RUN_DIR/config.json" ]; then cp "$RUN_DIR/config.json" "$WT/migrate/$RUN/config_$LABEL.json"; fi
git -C "$WT" add "migrate/$RUN"
if ! git -C "$WT" commit -q -m "assets: migrate $RUN from $(hostname) ($(date -u +%Y-%m-%dT%H:%MZ))" >/dev/null; then
  echo "nothing new to push for $RUN"; exit 0
fi
git -C "$WT" log --format='%h %s' -1
du -sh "$WT/migrate/$RUN" | awk '{print "size of migrate/'"$RUN"': " $1}'
if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY_RUN=1: not pushing"; else git -C "$WT" push -q "$REMOTE" HEAD:assets && echo "pushed migrate/$RUN to the assets branch of $REMOTE"; fi
