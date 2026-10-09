#!/usr/bin/env bash
# Write an order for the OSMO dispatcher agent into experiments/lido/docs/osmo_dispatcher_inbox.md: the next entry
# number, the UTC time, the author, a title and the body (plain words plus the exact commands). Entries are newest
# first; the script inserts the entry before the newest one. With --push it commits the inbox and pushes it, which
# is what makes the dispatcher see the order at its next 30-minute pass.
# Usage: bash experiments/lido/osmo/order.sh "<title>" "<body>" [--push]
#        bash experiments/lido/osmo/order.sh "<title>" - [--push] < body.md     # body from standard input
# Example:
#   bash experiments/lido/osmo/order.sh "run L3face seed 73 with 4 GPUs" \
#     "Submit this in the L40 pool with the most free GPUs:
#
#     osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L3face seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128" --push
set -euo pipefail
TITLE=${1:?usage: order.sh "<title>" "<body>" [--push]}; BODY=${2:?usage: order.sh "<title>" "<body>" [--push]}; PUSH=${3:-}
[ "$BODY" = "-" ] && BODY=$(cat)
cd "$(dirname "$0")/../../.."
INBOX=experiments/lido/docs/osmo_dispatcher_inbox.md
REMOTE=${LIDO_REMOTE:-$(git remote -v | awk '/newton-lido/ && /push/ {print $1; exit}')}
BRANCH=ankac/learned-instrinic-solver
if [ "$PUSH" = "--push" ]; then git fetch -q "$REMOTE" "$BRANCH" && git merge -q --no-edit FETCH_HEAD; fi
WHO=${LIDO_ORDER_AUTHOR:-coordinator}
NUM=$(grep -oE '^## [0-9]+\.' "$INBOX" | grep -oE '[0-9]+' | sort -n | tail -1); NUM=$(( ${NUM:-0} + 1 ))
STAMP=$(date -u '+%Y-%m-%d %H:%M UTC')
ENTRY="## ${NUM}. ${STAMP} ${WHO}: ${TITLE}

${BODY}
"
python3 - "$INBOX" "$ENTRY" <<'PY'
import re, sys
path, entry = sys.argv[1], sys.argv[2]
text = open(path).read()
m = re.search(r"^## \d+\. ", text, flags=re.M)      # the newest entry; the new one goes before it
i = m.start() if m else len(text)
open(path, "w").write(text[:i] + entry + "\n" + text[i:])
PY
echo "wrote entry ${NUM} to ${INBOX}:"; sed -n "/^## ${NUM}\. /,/^## /p" "$INBOX" | sed '$d'
if [ "$PUSH" = "--push" ]; then
  git add "$INBOX"
  git commit -q -m "lido osmo: inbox entry ${NUM}, ${TITLE}"
  git push -q "$REMOTE" "HEAD:${BRANCH}"
  echo "committed and pushed; the dispatcher reads the inbox at its next 30-minute pass"
fi
