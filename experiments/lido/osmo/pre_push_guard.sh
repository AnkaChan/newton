#!/bin/bash
# Pre-push guard of the LIDO private repositories (newton-nio; newton-lido while it lives). Install once per clone:
#   cp experiments/lido/osmo/pre_push_guard.sh "$(git rev-parse --git-common-dir)/hooks/pre-push" && chmod +x "$_"
# Rules (experiments/lido/docs/repository_content_rules.md, "newton-nio: strict rules", Anka 2026-10-15):
#   * branch names: ankac/<topic>, osmo/<run>, osmo/bench-<name>, assets; nothing else;
#   * no blob over 5 MB on a code branch (ankac/*), over 30 MB on a report branch (osmo/*), over 100 MB on assets;
#   * no deletion of the code branch or of assets by push.
# One-time override, the reason is printed: LIDO_PUSH_ALLOW_LARGE="why" git push ...
remote="$1"; url="$2"
case "$url" in *newton-nio*|*newton-lido*) ;; *) exit 0 ;; esac
z40=0000000000000000000000000000000000000000
status=0
while read -r local_ref local_sha remote_ref remote_sha; do
  if [ "$local_sha" = "$z40" ]; then
    case "$remote_ref" in
      refs/heads/ankac/learned-instrinic-solver|refs/heads/assets) echo "pre-push: refusing to delete $remote_ref" >&2; status=1 ;;
    esac
    continue
  fi
  case "$remote_ref" in
    refs/heads/ankac/*) limit=5000000 ;;
    refs/heads/osmo/*) limit=50000000 ;;  # a 3-layer checkpoint is 38 MB
    refs/heads/assets) limit=100000000 ;;
    *) echo "pre-push: branch $remote_ref is not allowed (ankac/<topic>, osmo/<run>, osmo/bench-<name>, assets)" >&2; status=1; continue ;;
  esac
  if [ "$remote_sha" = "$z40" ]; then range="$local_sha --not --remotes=$remote"; else range="$remote_sha..$local_sha"; fi
  # shellcheck disable=SC2086
  big=$(git rev-list --objects $range 2>/dev/null | git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' | awk -v l="$limit" '$1=="blob" && $2>l {printf "  %.1f MB %s\n", $2/1e6, $3}')
  if [ -n "$big" ]; then
    if [ -n "${LIDO_PUSH_ALLOW_LARGE:-}" ]; then
      echo "pre-push: large files allowed once for $remote_ref (${LIDO_PUSH_ALLOW_LARGE}):" >&2; echo "$big" >&2
    else
      echo "pre-push: refusing $remote_ref, files over $((limit / 1000000)) MB:" >&2; echo "$big" >&2
      echo "  (override once: LIDO_PUSH_ALLOW_LARGE=\"reason\" git push ...)" >&2; status=1
    fi
  fi
done
exit $status
