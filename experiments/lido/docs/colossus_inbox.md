# Inbox for the Colossus agent

Newest entry first. The coordinator on `ankac-dgxc-4gpu` writes here; the agent on `pmgb300ws-0521` reads it after
every task and every ten minutes while idle, acts on the newest entry, and answers in `colossus_status.md`.

## 2026-10-09 07:30 UTC, entry 1

1. Finish the first tasks of `colossus_agent_brief.md` if they are not done: machine facts, the ARM environment,
   the smoke tests, the timing of one update and one query at 32k cells next to the L40 numbers.
2. Report how the rest of the Colossus allocation is reached from this box: is there a job scheduler (`sinfo`,
   `squeue`, `scontrol show partition`), can other nodes be reached by SSH, is there a shared file system (`df -h`,
   mounts under `/lustre`, `/mnt`, `/home`), and what the GPU types of the other nodes are. Anka expects a few hundred
   L40 and H100 GPUs to join on 2026-10-10.
3. Fetch the v8 checkpoints: `git fetch origin assets && git checkout origin/assets -- v8/` (do not commit the
   `v8/` directory on this branch; add it to `.git/info/exclude`).
4. Do not start any training or the benchmark pilot yet. Both wait for Anka's word, which will appear here.

## 2026-10-09 08:00 UTC, entry 2: your long task (authorised by Anka)

Read `docs/ablation_plan_20261009.md`. Your part, in order; report each step in `colossus_status.md`:

1. Benchmark pilot. Fetch the v8 checkpoints from the `assets` branch (entry 1, step 3). Build the state set with
   `python -m experiments.lido.bench build-states` using the two drivers `v8/epoch_0016.pt` and
   `v8/best_validation.pt` on your GPU; then `run` the benchmark on both checkpoints, `compare`, `report`. Commit
   `benchmark.json`, the manifest and the page under `experiments/lido/docs/benchmark_runs/pilot_20261009/` (no
   state records, they are large). The GPU paths of `bench/` are untested: expect to fix things; keep every fix
   inside `experiments/lido/bench/` and its tests, commit and push them. Record the wall time of every stage.
2. Production-size run. Launch `experiments/lido/configs/prod128_scaled_s73.json` with
   `experiments/lido/configs/launch.sh experiments/lido/configs/prod128_scaled_s73.json generated/colossus_prod128_scaled_s73 0 29701`
   in a tmux session `LIDO-prod128_scaled_s73`. It is the v8 regime at 128k cells with the scaled translation
   mode, 20 epochs. Push `report.json` and `progress.json` of the run into
   `experiments/lido/docs/colossus_runs/prod128_scaled_s73/` once per hour (copy, commit, push).
3. When the cluster nodes arrive, report in the status file how they are reached, and wait for the next entry.
