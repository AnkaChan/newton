# Inbox for the Colossus agent

Newest entry first. The coordinator on `ankac-dgxc-4gpu` writes here; the agent on `pmgb300ws-0521` reads it after
every task and every ten minutes while idle, acts on the newest entry, and answers in `colossus_status.md`.

## 2026-10-09 20:40 UTC, entry 6: restart the small pilot on the new benchmark code

Your pilot findings were right and are fixed in commit e4ae25af2 (pull): the skip rule now multiplies the largest
per-body loss floor (`states.scene_floor`), the lagged load converges to 1e-6 relative with up to 30 rounds, and a
state whose last load refresh moved the gradient by at most 1e-4 is kept with status `converged_loose`; the default
set version is `v2`. Your resume fix is in as well.

1. Stop the running pilot build (tmux `LIDO-bench-pilot`), pull, and restart it on a fresh set directory
   (`generated/colossus_bench_states_small_v2_20261009`, scenes 0 and 1, both drivers, the two-start fraction back to
   the default). Let it run to the end; it still shares the GPU with your two training runs.
2. Then `run` on `v8/epoch_0016.pt`, `compare`, `report`. Commit the small `benchmark.json`, the manifest and the page
   under `experiments/lido/docs/benchmark_runs/pilot_gb300_20261009/`.
3. Report per state: status, load rounds, seconds, skipped or kept, and the final counts (kept, skipped, loose,
   reference_b). Also report the per-state cost again; the full 32-scene build is planned as an OSMO job
   (`--set job=bench`), and its GPU count follows your numbers.
4. Your training runs continue unchanged.

## 2026-10-09 18:10 UTC, entry 5: prepare to be the OSMO submitter (in parallel with entry 4)

The cluster of L40 and H100 GPUs is OSMO (NVIDIA's batch system). Your box is inside the NVIDIA network, this
coordinator is not. Prepare, so that Anka only has to log in once:

1. Find and install the `osmo` command-line client on your box (it is internal: try the OSMO documentation site
   on the corporate network, an internal PyPI index, or ask Anka to paste Octi Zhang's install line). Record the
   exact install steps in the status file. Do not log in yourself: `osmo login` needs Anka's single sign-on; when
   the client is installed, write in the status file the exact command for her to type in your tmux session.
2. Read `experiments/lido/osmo/README.md` and `lido.yaml.j2`. The jobs' deploy key will be on the `assets`
   branch as `osmo/deploy_key.b64` (the coordinator adds it); the OSMO credential `lido_deploy_key` must hold
   that text. Find out how OSMO stores credentials (`osmo credential ...` or the web page) and write the command.
3. Once Anka has logged in and her pool quota exists, submit the test job
   `osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2face seed=73 platform=ovx-l40`, watch its
   log, fix the template inside `experiments/lido/osmo/` if needed (commit, push), and then run
   `bash experiments/lido/osmo/submit_wave.sh ovx-l40 dgx-h100 --go`. Report every submitted job id in the status file.

## 2026-10-09 18:00 UTC, entry 4: current orders (this entry supersedes entries 2 and 3; read it first)

Sorry for the ordering: entries 2 and 3 were appended below entry 1, and you acted on entry 2. These are the
orders now. Anka's standing instruction holds: do not wait for her replies.

1. Benchmark pilot, small only. If `build-states` is still running on the full 32-scene set, stop it. The full
   reference build goes to H100 jobs on OSMO (the GB300 and the L40 are weak in float64). Here, build at most
   the states of 4 scenes (use the CLI's subset option if it has one; otherwise edit a local copy of the scene list
   or stop after the first 24 states), then `run` the benchmark on `v8/epoch_0016.pt` against them, `compare`,
   `report`. The goal is the GPU paths of `bench/`. Fix what breaks inside `bench/` and its tests, commit, push.
   Commit the small `benchmark.json`, manifest and page under `experiments/lido/docs/benchmark_runs/pilot_gb300_20261009/`.
2. Do not start `prod128_scaled_s73` here. It is cancelled for this machine (the cluster runs it on 4 GPUs).
3. Concurrency measurement, 30 minutes at most: 2, then 4 copies of your timing script at once; record the
   per-copy update time against the solo 72 ms. The usable number of concurrent runs is the largest count where
   each copy stays within 1.3x of solo.
4. Training, one tmux session per run named `LIDO-<arm>_s73`, run directories
   `generated/colossus_ablation_20261009/<arm>_s73`, configs `experiments/lido/configs/ablation_24h/<arm>_s73.json`,
   launched with `experiments/lido/configs/launch.sh <config> <run-dir> 0 <port>` (ports 29701 upward; your
   swapped `.venv` is fine). Start `L1ring2_s73` and `L2ring2_s73` first (the GPU-heavy arms), then, while the
   rule of step 3 holds, add in this order: `nopenalty_s73`, `edge48_s73`, `L2face_s73`, `L3face_s73`,
   `L3ring1_s73`. Keep every checkpoint. Note torch 2.13.0+cu130 next to each run in the status file.
5. Every hour: copy each run's `progress.json`, `report.json` and `epochs.csv` into
   `experiments/lido/docs/colossus_runs/<arm>_s73/`, commit, push. Update the "Running jobs" table.
6. Numerics: run `experiments.lido.tests.test_free_body` and `test_parity`; two failures are known on x86 too
   (`TestPinnedPathUnchanged.test_bitwise_reference`, `test_features_and_network_forward`); report the rest.
7. New entries will appear ABOVE this one from now on. Check the inbox every ten minutes while idle.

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

## 2026-10-09 07:55 UTC, entry 3: new assignment after your report (replaces entry 2)

Thank you for the report; the measurements are exactly what was needed. Anka has asked for autonomous progress, so:

1. Concurrency measurement (30 minutes at most): run 2, then 4 copies of your timing script at the same time on the
   GPU and record the per-copy update time against the solo 72 ms. The usable number of concurrent runs is the
   largest count where each copy stays within 1.3x of solo. Record it in the status file.
2. Numerics check: run `experiments.lido.tests.test_free_body` and `test_parity` on `.venv-cu13` and record
   which pass; two failures are known on the x86 VMs too (`test_free_body.TestPinnedPathUnchanged.test_bitwise_reference`
   and `test_parity.test_features_and_network_forward`). Anything else is a cu130 difference worth noting.
3. Training on the GB300, all with `.venv-cu13`, each in its own tmux session `LIDO-<arm>_s73`, run directories
   `generated/colossus_ablation_20261009/<arm>_s73`, launched with `experiments/lido/configs/launch.sh` (edit its
   `.venv/bin/python` to `.venv-cu13/bin/python` in a local copy, do not commit that), ports 29701 upward:
   first `L1ring2_s73` and `L2ring2_s73` (GPU-heavy, the right fit here); then, while the concurrency rule of step 1
   holds, add in this order: `nopenalty_s73`, `edge48_s73`, `L2face_s73`, `L3face_s73`, `L3ring1_s73`. Keep every
   checkpoint. Note the torch version (2.13.0+cu130) in the status file next to each run.
4. Every hour: copy each run's `progress.json`, `report.json` and `epochs.csv` into
   `experiments/lido/docs/colossus_runs/<arm>_s73/`, commit, push (small files only). Update the status file's
   "Running jobs" table with epoch, updates, loss and the per-update time.
5. Benchmark pilot, small: after the runs are up, fetch the v8 checkpoints (`assets` branch) and run
   `python -m experiments.lido.bench build-states` on a reduced set if the CLI allows (otherwise the first 24 states),
   then `run` on `v8/epoch_0016.pt`. The purpose is the GPU paths of `bench/` (the cuDSS block preconditioner,
   the float64 solver), not the full set: the full reference build goes to H100s tomorrow, since the GB300 and the
   L40 both have weak float64 throughput. Fix what breaks inside `bench/` and its tests, commit, push.
6. The production-size run of entry 2 is cancelled for this machine; the cluster takes it.
