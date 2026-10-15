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
