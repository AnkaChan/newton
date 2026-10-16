#!/usr/bin/env bash
# The follow-up jobs of the open-ended combination runs (Anka, 2026-10-13; README section 11): for every epoch
# checkpoint epoch_NNNN.pt that a combination run has pushed to its report branch osmo/<arm>_s<seed>-combo, print
# (1) the cooldown job when the branch osmo/<arm>_s<seed>-cool<N> does not exist yet: a 4-GPU training job that starts
#     from that checkpoint and lowers the learning rate from the constant 1.4e-4 to 1e-6 over 5 epochs (the trainer's
#     config's cooldown_epochs, the trainer's cooldown path: --override cooldown_from_epoch=N), and
# (2) the benchmark job when the cooldown run has finished (its branch holds latest.pt) and the branch
#     osmo/bench-<arm>_s<seed>-e<N> does not exist yet: the raw epoch-N network and the cooled one on states_20261012.
# Idempotent: the existing branches are the record, so the dispatcher runs it at every pass and submits what it prints.
# Usage: bash experiments/lido/osmo/combo_followups.sh <pool> [repo-url]      (prints commands; run them with | bash -x)
set -euo pipefail
POOL=${1:?usage: combo_followups.sh <pool> [repo-url]}; REPO=${2:-git@github.com:AnkaChan/newton-nio.git}
PLATFORM=ovx-l40; POOLSET=""
# the platform follows the pool (isaac-lab-l40s-03 is ovx-l40s); on the L40S pool the template's root is a shared file
# system, so cache_user=none keeps each job in /workspace/lido (concurrent jobs race at the clone otherwise; dispatcher 2026-10-13)
case "$POOL" in *l40s*) PLATFORM=ovx-l40s; POOLSET=" cache_user=none";; esac
# the template defaults to newton-nio and its deploy key (2026-10-15); follow-ups of the arms that still report to
# newton-lido must name that repository and its key (inbox 67, 2026-10-16), so the commands carry both when REPO is it
REPOSET=""; case "$REPO" in *newton-lido*) REPOSET=" repo=git@github.com:AnkaChan/newton-lido.git deploy_key_credential=lido_deploy_key";; esac  # the job's URL is the ssh form; this script may read over https
STATES=${LIDO_BENCH_STATES:-states_20261012}; TAG=${LIDO_COMBO_TAG:-combo}
# the selective-token reference (tag combo, started 2026-10-13 08:00) trained with the contact-cell head; its config file
# in the repository has since moved to "all", so its cooldown copies get the head back by override (the trainer refuses
# to resume across cell sets otherwise)
EXTRA=""; [ "$TAG" = "combo" ] && EXTRA=" translation_cells=contact"
# The follow-up names. The tag-combo reference keeps the plain names (osmo/<arm>_s<seed>-cool<N>, osmo/bench-<arm>_s<seed>-e<N>);
# every other tag carries the tag (osmo/<arm>_s<seed>-<TAG>cool<N>, osmo/bench-<arm>_s<seed>-<TAG>-e<N>), because an arm that
# trained under two tags (L2combo under combo and comboall) would otherwise share one cooldown branch and the script would take
# the reference's follow-ups for the comboall run's (dispatcher, 2026-10-14). One exception: the L3combo comboall epoch-20
# cooldown was submitted with the plain tag before this rule (lido-train-L3combo-s73-cool20-1, branch osmo/L3combo_s73-cool20).
cool_run() {  # arm seed N -> the cooldown run name; its branch is osmo/<name> and its template tag is the part after "<arm>_s<seed>-"
  if [ "$TAG" = combo ] || { [ "$TAG" = comboall ] && [ "${1}_s${2}" = L3combo_s73 ] && [ "$3" = 20 ]; }; then echo "${1}_s${2}-cool${3}"; else echo "${1}_s${2}-${TAG}cool${3}"; fi; }
bench_name() { if [ "$TAG" = combo ]; then echo "${1}_s${2}-e${3}"; else echo "${1}_s${2}-${TAG}-e${3}"; fi; }
refs=$(git ls-remote --heads "$REPO" 'osmo/*' | awk '{print $2}' | sed 's|refs/heads/||')
for br in $(echo "$refs" | grep -E "^osmo/[A-Za-z0-9_]+_s[0-9]+-${TAG}$"); do
  # the seed is the digits after the LAST "_s" (an arm name may hold "_s" itself: L2combo_contact_query_slots4; dispatcher 2026-10-15)
  run=${br#osmo/}; base=${run%-"$TAG"}; seed=${base##*_s}; arm=${base%_s"$seed"}
  files=$(git ls-remote "$REPO" "refs/heads/$br" >/dev/null && git fetch -q "$REPO" "+refs/heads/$br:refs/remotes/combo/$run" && git ls-tree --name-only "refs/remotes/combo/$run" "experiments/lido/docs/osmo_runs/$run/" | grep -oE 'epoch_[0-9]+\.pt$' || true)
  for f in $files; do
    n=$((10#$(echo "$f" | grep -oE '[0-9]+')))  # epoch_0020.pt -> 20 (the digits only; "10#0020.pt" is not a number)
    coolrun=$(cool_run "$arm" "$seed" "$n"); cooltag=${coolrun#"${arm}_s${seed}-"}; cool="osmo/$coolrun"
    benchname=$(bench_name "$arm" "$seed" "$n"); bench="osmo/bench-$benchname"
    if ! echo "$refs" | grep -qx "$cool"; then
      echo "osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool $POOL --set job=train arm=$arm seed=$seed platform=$PLATFORM num_gpu=4 num_cpu=32 memory=128$POOLSET config_set=ablation_combo tag=$cooltag init_branch=$br init_file=$f$REPOSET args=\"--override cooldown_from_epoch=$n$EXTRA\""
    elif ! echo "$refs" | grep -qx "$bench"; then
      git fetch -q "$REPO" "+refs/heads/$cool:refs/remotes/combo/$coolrun"
      if git cat-file -e "refs/remotes/combo/$coolrun:experiments/lido/docs/osmo_runs/$coolrun/latest.pt" 2>/dev/null; then
        echo "osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool $POOL --set job=bench arm=bench seed=$seed platform=$PLATFORM num_gpu=4 num_cpu=32 memory=128$POOLSET$REPOSET args=\"--set $STATES --runs $run $coolrun --files $f latest.pt --tiers A B --quick --name $benchname\""
      fi
    fi
  done
done
