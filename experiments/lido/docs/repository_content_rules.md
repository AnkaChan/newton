# What goes into the repository, and what does not

Anka, 2026-10-15: "we probably need a commit rule, telling what should and what shouldn't be included". Written
after the private repository `newton-lido` exceeded its size limit and GitHub rejected every push, including
branch deletions. Cause: since 2026-10-13 every training job pushed one 25 MB checkpoint per epoch
(`keep_epochs="all"`) to its report branch; 270 branches, tens of GB.

These rules apply to every agent and every script that pushes to `newton-lido`.

## 1. The code branch (`ankac/learned-instrinic-solver` and the other `ankac/*` branches)

Allowed: source code, tests, configs (JSON), documentation (Markdown), the dispatcher's inbox and status files,
small result tables (JSON or Markdown under 1 MB per file).

Not allowed: checkpoints (`*.pt`), state sets, renders, videos, logs over 1 MB, any binary over 1 MB. These live
in `generated/` on the VM (ignored by git) or on the assets branch under rule 4.

## 2. Report branches of training jobs (`osmo/<arm>_s<seed>[-<tag>]`)

Allowed per run: `config.json`, `progress.json`, `report.json` (or `.gz`), `epochs.csv`, `train_tail.log`, and
these checkpoints only:

- `latest.pt` and `best_validation.pt`, pushed once, with the final report;
- the epoch checkpoints the follow-ups need: every 20th epoch (`keep_epochs` default "20 40 60 ... 400" in
  `osmo/lido.yaml.j2` since 2026-10-15). Never every epoch.

Budget: at most about 12 checkpoints, about 300 MB, per run. A run that needs more keeps them on the VM.

## 3. Benchmark result branches (`osmo/bench-<name>`)

Allowed: `benchmark.json`, the per-GPU logs, `index.html`. No checkpoints.

## 4. The assets branch (`assets`)

Allowed: inputs that many jobs read (the benchmark state set, scene libraries), one directory per dated version.
When a version is superseded, delete the old directory in the same commit that adds the new one. Ask before adding
a file over 100 MB.

## 5. Branches of cancelled or superseded runs

Delete them. Nothing on them is referenced once the run is cancelled, or once its results are copied to the VM and
summarised in the docs. The coordinator proposes the list, Anka approves, the deletion is done in batches. When
GitHub blocks pushes, deletions go through the GitHub web interface or the API with a token, not through `git push`.

GitHub frees the space only when its garbage collection runs, which can take hours after the deletion.

## 6. Before pushing anything large

Ask: does another job or agent need this file from the repository? If only one machine needs it, it stays on that
machine. If it is a result, summarise it in a Markdown or JSON file and push the summary.

## 7. Local copies

Before a report branch is deleted, the coordinator copies the final networks to
`generated/benchmark_20261012/finals_backup/<run>/` on the development VM (`latest.pt`, `best_validation.pt`,
`config.json`, `report.json`) with a blobless clone, so no history is downloaded.

## 8. newton-nio: strict rules (2026-10-15)

newton-lido reached 105.8 GB on 2026-10-15 and GitHub refused every change to it, deletions included (git push,
force push, the REST API: "Repository is above its size quota"; only a Support ticket can clear it). Anka: a new
repository, `newton-nio`, "this time be very strict about committing and pushing new branches". Rules 1 to 7
apply to it, plus:

- Branches: `ankac/<topic>` (code, one topic each, deleted when merged), `osmo/<arm>_s<seed>[-<tag>]` (created by
  the jobs only), `osmo/bench-<name>` (benchmark results), `assets`. No other branch.
- The pre-push guard `experiments/lido/osmo/pre_push_guard.sh`, installed as the clone's `pre-push` hook, refuses
  other branch names, blobs over 5 MB on code branches, over 50 MB on report branches, over 100 MB on assets, and
  the deletion of the code branch or of assets by push. One-time override with a reason:
  `LIDO_PUSH_ALLOW_LARGE="why" git push ...`.
- The job template refuses `keep_epochs="all"` at the start of the job (exit 5). Name the epochs, at most every 20th.
- Every report and every benchmark result is ONE parentless commit that replaces the branch head (Anka, 2026-10-15:
  "they should overwrite the head instead of creating a new commit"). A report branch therefore holds exactly one
  commit with the report directory only; no history of copies accumulates. Consumers read files by path
  (`git show <branch>:<path>`), which this does not change.
- Reports copied to the code branch (`docs/osmo_runs/`) are gzipped when over 1 MB; nothing over 5 MB.
- Report branches are deleted when the run is cancelled, or when it is benchmarked and summarised in the docs
  (finals backed up first, rule 7). Target: fewer than 40 report branches alive.
- Size watch: the API field `size` of `GET /repos/AnkaChan/newton-nio` at every cluster check. Warn Anka at 20 GB,
  stop submitting jobs at 50 GB. The hard limit is 100 GB, and above it nothing can be deleted any more.
- Secrets never go into the repository. The old assets branch held a base64 deploy key; it was not carried over.
- The jobs use the OSMO credential `nio_deploy_key` (template parameter `deploy_key_credential`); its public key is
  a deploy key of newton-nio with write access. The old `lido_deploy_key` stays on newton-lido for the jobs still
  running there (GitHub does not allow one key on two repositories).
- The assets branch of newton-nio holds `bench/` (state sets), `tet_library_v1/`, `tet_library_v2/` and a README;
  the migration inputs of superseded runs (`migrate/`, 2.3 GB) stay in the local clones of newton-lido.
