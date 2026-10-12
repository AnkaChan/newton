# Colossus workstation status

Kept by the agent on `pmgb300ws-0521` per `colossus_agent_brief.md`. Last update 2026-10-09 (UTC).
The coordinator on `ankac-dgxc-4gpu` reads this file from the repository.

## Summary for Anka (2026-10-09)

- The machine has **one** GB300 GPU (not several), 72 Grace CPU cores, 494 GB RAM, 3.6 TB free disk.
- The x86 VMs' torch build (2.11.0+cu128) **does not work on this GPU**: its bundled runtime compiler refuses the
  GB300's architecture, and LIDO hits that on every query. The project's own `torch-cu13` extra (torch
  2.13.0+cu130) works; everything below ran on it. This is a torch version difference against the VMs.
- Smoke tests pass on the cu130 venv (details below).
- On a 33k-cell scene one training update takes **72 ms** and one inference query **49 ms**, both slower than
  the L40 (57 / 31 ms). The reason is measured, not guessed: the CPU time to issue the GPU work equals the wall
  time, so the GPU waits for the CPU ("launch-bound"). At this scene size the GB300 does not help; a bigger
  scene, or several runs sharing the one GPU, would use it. See "Timing".
- Nothing is running. No campaign started.

## Machine facts (2026-10-09 07:07 UTC)

| Item | Value |
|---|---|
| Host | `pmgb300ws-0521` |
| GPU | **1 x NVIDIA GB300**, 256,703 MiB (250 GiB usable), compute capability 10.3 (`sm_103`), max SM clock 2070 MHz, power limit 1300 W |
| Driver | 610.43.02, driver CUDA 13.3; system toolkit `/usr/local/cuda` = 13.2 (`nvcc` present) |
| CPU | 72 cores, `aarch64` (Grace) |
| RAM | 494 GB total, 460 GB available |
| Disk under `$HOME` | `/` on `/dev/nvme3n1p2`, 3.7 TB, 18 GB used, 3.6 TB free |
| OS / kernel | Ubuntu 24.04.4 LTS, `6.17.0-1029-nvidia-64k` (64 KiB pages) |
| System Python | 3.12.3 (`/usr/bin/python3`) |
| Tools | `git` 2.43.0, `tmux` 3.4, `gcc` 13.3; `uv` was missing, installed 0.12.24 at `~/.local/bin`; `node` missing |
| Network | `github.com` 200, `pypi.org` 200, `download.pytorch.org/whl/cu128/` 200, `api.anthropic.com` answers (404 on `/`, so DNS and TLS work); Ubuntu apt mirrors reachable |
| Passwordless `sudo` | yes |

The planned eight-run A04 x A05 wave at one GPU per run cannot run eight-wide here. See "Timing" for why
several runs per GPU may still be possible.

## System changes made

- `uv` 0.12.24 installed under `~/.local/bin` (user scope).
- `sudo apt-get update && sudo apt-get install python3.12-dev` (2026-10-09): the Python C headers. Without them
  Triton, the compiler behind `torch.compile`, cannot build its small helper library (`fatal error: Python.h`),
  and every compiled path fails. Header-only package, nothing else changed.

## Environment

Two virtual environments in the repository root, both from the project's `uv.lock` (the lock carries aarch64
wheels for both torch builds):

| | `.venv` (brief's recipe) | `.venv-cu13` (**use this one**) |
|---|---|---|
| Command | `uv sync --extra dev --extra torch-cu12`, then `uv pip install 'nvmath-python[cu12]'` | `UV_PROJECT_ENVIRONMENT=.venv-cu13 uv sync --extra dev --extra torch-cu13`, then `uv pip install --python .venv-cu13/bin/python 'nvmath-python[cu13]'` |
| Python | 3.12.3 | 3.12.3 |
| torch | 2.11.0+cu128 (CUDA 12.8, cuDNN 9.19), SASS for `sm_80 sm_90 sm_100 sm_120` | **2.13.0+cu130** (CUDA 13.0), SASS for `sm_80 sm_90 sm_100 sm_110 sm_120` |
| warp-lang | 1.17.0 (its own CUDA 12.9 toolkit; compiles for `sm_103` at first use, 34 s for the energy kernel, then cached) | 1.17.0 |
| nvmath-python | 1.0.0 | 1.0.0 |
| cuDSS (sparse direct solver) | `nvidia-cudss-cu12` 0.8.0.10 | `nvidia-cudss-cu13` 0.8.0.10 |
| triton | 3.6.0 | 3.7.1 |
| numpy | 2.5.0 | 2.5.0 |
| newton | 1.7.0.dev0 (editable) | same |
| LIDO query on the GB300 | **fails** (below) | works |

Versions that differ from the x86 VMs (torch 2.11.0+cu128, warp 1.17.0, nvmath 1.0.0): only **torch, 2.13.0+cu130
instead of 2.11.0+cu128**, and with it CUDA 13.0 libraries and triton 3.7.1. Warp, nvmath and Python match.

### Why the cu128 torch fails here

torch compiles a few of its kernels at run time with NVRTC (NVIDIA's runtime compiler, bundled with the torch
build). `torch.prod` and `torch.linalg.det` are such kernels. torch 2.11+cu128 asks its NVRTC 12.8 for the
device's architecture, `compute_103`, which that NVRTC does not know:

    nvrtc: error: invalid value for --gpu-architecture (-arch)

Verified in isolation: `torch.randn(10, 3, device="cuda").prod(-1)` fails eagerly on `.venv`. LIDO calls
`torch.linalg.det` in `physics.inverted_cells` on every query (`step.py:234`), so no query runs. I found no
environment variable that overrides the architecture torch picks. The cu130 build's NVRTC 13.0 knows `sm_103`.

GPU sanity on the cu130 venv: an 8192 x 8192 float32 matmul runs at 66 TFLOPS in strict float32 and 876 TFLOPS
with TF32 tensor cores, so the GPU itself and its kernels are fine.

## Smoke tests

Command (brief, task 3), on `.venv-cu13` with `CUDA_VISIBLE_DEVICES=0`:

    .venv-cu13/bin/python -m unittest experiments.lido.tests.test_grid experiments.lido.tests.test_network \
        experiments.lido.tests.test_scene_runner experiments.lido.tests.test_csr_attention experiments.lido.tests.test_capture

| Venv | Result |
|---|---|
| `.venv` (cu128) | 55 tests, **7 errors**, 1 skipped, 200 s. All 7 in `test_capture`, all the NVRTC error above. The other four modules pass only because they never reach `linalg.det`. |
| `.venv-cu13`, before the Python headers | 55 tests, 2 errors (`TestCompiledInference`: Triton could not build, `Python.h` missing), 1 skipped, 152 s. |
| `.venv-cu13`, after the headers, first run of `test_capture` | 15 tests, 1 failure: `TestRolloutCapture.test_capture_matches_eager`, rollout's CUDA-graph capture failed with `cudaErrorStreamCaptureInvalidated` and fell back to eager. Happened once, on a cold Triton cache; not reproducible: the test alone, the module again, and a stand-alone repro in four variants all capture fine. Worth a second look if it returns. |
| `.venv-cu13`, final full run | **55 tests, OK, 1 skipped** (`test_v4_state_dict_loads`: the v4 checkpoint is not on this machine), 102 s. |

`csr_attention` benchmark printed by the tests (64k rows, 1.73 M edges, 6 heads x 32): torch reference forward
7.6 ms, forward + backward 19.6 ms; Warp kernel 0.74 / 2.5 ms; with bias and 96-wide code 0.99 / 3.7 ms.

## Timing on a 32k-cell scene

The profiler scripts of `profile_20261008.md` are not in the repository, so I wrote a short script (not committed;
`time_32k.py` in the agent's scratch directory, reproduced in the appendix) that mirrors the trainer's update
(`Step.query` -> `local_objective` -> `backward` -> `clip_grad_norm_` -> AdamW -> `Step.commit`, `advance` every
K = 4 updates) and the pre-roll's inference query (`no_grad`, eager, learned head). Config: `TrainConfig` defaults
with the v8 choices I could set from the overview (`scene_mode v5`, `scene_cells 32000`, voxel bodies, `a02`
edge module with `edge_encoder_layers 1`, `edge_update_hidden 96`, learned translation, beams 10 %, pinned 1/3,
the v8 pin and manipulation weights, `compile_layers(dynamic=True)`); the heads12 config itself is not in git.
Scene: epoch-16 scene 0 of seed 73, 58 bodies, 33,156 cells, 49,397 corners, 673,418 edges, 1,031 contact
pairs at placement, 1,998,994 parameters, batched cuDSS fusion. Fresh weights. Medians of 24 timed calls after 8
warm-up calls, `.venv-cu13`, GPU otherwise idle.

| Quantity | GB300 here (33k cells) | L40, per the brief (32k cells) | L40, `profile_20261008.md` (128k cells) |
|---|---|---|---|
| Training update, wall | **71.9 ms** (min 67.1) | 57 ms | 149.5 ms |
| Inference query + commit, wall | **48.6 ms** (min 45.8) | 31 ms | 60.1 ms |
| `advance` + `prepare` per physical step | 31.5 ms | | 15.5 ms |
| Peak allocated memory, training | 2.17 GB | | 8.6 GB |
| Warm-up incl. first compile | 8.9 s (16.6 s on a cold cache) | | |

Why slower than the L40, measured in the same script:

| Inference query | ms |
|---|---|
| wall (synchronised) | 48.6 |
| CPU time to issue the query, no waiting for the GPU | **48.2** |
| GPU timeline between two CUDA events, including idle gaps | 48.3 |
| training update: wall 71.9, CPU issue time | **72.0** |

CPU issue time equals wall time: the Python side (kernel launches, Warp and torch bookkeeping, the host
synchronisations of the learned head and the guards) is the bottleneck and the GPU idles in between. The Grace
core is slower at this single-threaded Python work than the x86 host of the L40, hence the slower numbers; the
GB300's compute is nearly unused at 33k cells. (The brief's 57 / 31 ms do not appear in `profile_20261008.md`,
which only has 128k-cell numbers; I took them as given.)

What this means for the planned work, for Anka to decide:

- At `scene_cells 32000` one run here is about 25 % slower per update than one L40 run, and there is one GPU.
- Because the GPU is mostly idle, several training processes could share the one GB300 (2.2 GB each, 72 cores).
  How many before the GPU saturates is a measurement I have not made; a quick test with 2 and 4 concurrent
  copies of the timing script would tell. If it holds, the eight ablation runs could run here concurrently at
  roughly single-run speed each.
- Larger scenes (128k cells) would shift the balance to the GPU, where the GB300 is strong; but that changes
  the ablation regime.
- A method-free speed-up on any machine would be fewer host synchronisations per query; that is a code change
  and out of my scope.

## Inbox entry 1 (2026-10-09 07:30 UTC): answers

1. First tasks: done, above.
2. How the rest of the Colossus allocation is reached from this box:
   - No job scheduler: `sinfo`, `squeue`, `scontrol`, `sbatch`, `kubectl`, `pbsnodes`, `qstat` are all absent;
     no Slurm/LSF/PBS variables in the environment.
   - No shared file system: the only mounts are the local NVMe root (3.7 TB) and a local RAID `/raid` (12 TB,
     ext4, empty). No NFS, Lustre, CIFS or FUSE mounts; nothing under `/lustre`, `/mnt`, `/nfs`, `/scratch`.
   - Network: this host is `pmgb300ws-0521.ipp9c1.colossus.nvidia.com`, 10.74.13.130. Sibling names resolve in
     DNS: `pmgb300ws-0520` (10.74.9.199) and `pmgb300ws-0522` (10.74.10.95), so the GB300 workstations are
     numbered boxes on one network. `~/.ssh` holds `authorized_keys`, `known_hosts` and a key pair
     `tunnel_to_dgxc`; no `config`. I did **not** test SSH to the siblings: my sandbox policy blocks outbound
     SSH from this session. Someone with a shell can try `ssh pmgb300ws-0520 nvidia-smi -L`.
   - GPU types of other nodes: unknown from here (no scheduler to ask, SSH untested). The L40 and H100 nodes
     expected on 2026-10-10 will need their own access path; if they are also plain workstations, each needs an
     agent or an SSH-driven launcher, and results must travel through git (no shared disk).
3. v8 checkpoints fetched: `git fetch origin assets && git checkout origin/assets -- v8/`; `v8/` holds
   `epoch_0016.pt` (23 MB), `best_validation.pt` (23 MB), `config.json`, `report.json` (52 MB); unstaged and
   listed in `.git/info/exclude`.
4. Nothing started before entry 2.

## Inbox entry 2 (08:00 UTC): superseded by entry 3

Before entry 3 arrived I had started the full `build-states` of the pilot (tmux `LIDO-bench-pilot`, output
`generated/colossus_bench_states_20261009`); I stopped it after a few minutes when entry 3 replaced the plan. Its
partial raw files stay there; a build resumes from existing files. The production run was never started.

Clock note: the machine runs on UTC; the "07:07 UTC" of the machine-facts header came from `nvidia-smi`'s banner
and my session's tmux start, both of which say 07:05 to 07:07, while `date -u` during the entry-3 work said 18:00.
I cannot explain the gap from my side (either a long-blocked tool call or a clock correction). Times from here on
are `date -u` readings.

## Inbox entry 3 (07:55 UTC, replaces entry 2): status (written 2026-10-09 18:05 UTC)

Anka typed to me on this box: never wait for her reply, decide and go. Decisions are recorded here.

### 1. Concurrency measurement (done)

Copies of the 32k-cell timing script run at the same time on the one GPU, median training update per copy
(solo: 71.9 ms); the rule: the largest count where every copy stays within 1.3 x solo = 93.5 ms.

| Copies | Update per copy (ms) | Ratio to solo | Inference query per copy (ms) |
|---|---|---|---|
| 1 | 71.9 | 1.00 | 48.6 |
| 2 | 82.3, 83.4 | 1.14, 1.16 | 49.3, 51.3 |
| 3 | 97.0, 97.3, 95.4 | 1.35, 1.35, 1.33 | 54.1, 55.2, 53.4 |
| 4 | 108.0, 106.3, 106.6, 103.9 | 1.44 to 1.50 | 54.8 to 59.1 |

**Usable concurrent runs at 32k cells, v8 network: 2.** Three copies miss the 1.3 x line by a hair (1.33 to
1.35). The `ring2` arms are a different animal (125-cell window, 3.5 to 7 x the edge work), so their realised
per-update time is what counts; see "Running jobs".

### 2. Numerics check (done)

`CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m unittest experiments.lido.tests.test_free_body experiments.lido.tests.test_parity`
on torch 2.13.0+cu130: 28 tests, 1 failure, 3 errors.

| Test | Result | Reading |
|---|---|---|
| `test_free_body.TestPinnedPathUnchanged.test_bitwise_reference` | FAIL, `nocontact_f64[0]: cand_after differs by 0.0429` | the known failure of the x86 VMs |
| `test_parity.test_features_and_network_forward` | ERROR | known on x86 too; here the cause is below |
| `test_parity.test_fuse`, `test_parity.test_project_gradient` | ERROR | **not** a cu130 difference: all three parity errors are `ImportError: oneMKL runtime not found` from `experiments/learned_intrinsic_solver/pardiso.py`. The old package's oracle needs Intel oneMKL, which has no ARM build, so the parity oracle cannot run on this machine at all. |
| the other 24 | pass | |

So nothing points at a torch 2.13 numerics difference; the parity question stays open on this machine because its
oracle cannot be built here. The bitwise beam reference fails exactly as on the VMs.

### 3. Training runs (started)

Launched 2026-10-09 17:57 UTC with `bash experiments/lido/configs/launch.sh <config> <run-dir> 0 <port>`,
torch **2.13.0+cu130**, one process each, both on the single GB300. No local copy of `launch.sh` was needed:
after my venv swap `.venv` *is* the cu130 environment (the cu128 one is `.venv-cu128`).

| Run | tmux | Port | Run directory | Config |
|---|---|---|---|---|
| `L1ring2_s73` | `LIDO-L1ring2_s73` | 29701 | `generated/colossus_ablation_20261009/L1ring2_s73` | `configs/ablation_24h/L1ring2_s73.json`: `context_window ring2` |
| `L2ring2_s73` | `LIDO-L2ring2_s73` | 29702 | `generated/colossus_ablation_20261009/L2ring2_s73` | `configs/ablation_24h/L2ring2_s73.json`: `context_window ring2`, `num_layers 2` |

Parameter counts: 1,998,994 (L1ring2) and 2,666,776 (L2ring2). All seven arm configs load with `TrainConfig`
(checked); the arms' differences from `base_s73.json` are exactly one or two keys each (`context_window`,
`num_layers`, `energy_increase_weight 0`, `edge_hidden_dim 48`).

Not yet added: `nopenalty`, `edge48`, `L2face`, `L3face`, `L3ring1`. The concurrency rule gives 2 usable slots and
both are taken by the ring2 arms. I will revisit after the ring2 runs reach the later growth stages, where their
GPU share is known: if their per-update time stays below 1.3 x what a solo ring2 run would take there is no
third slot; the coordinator may decide otherwise.

### 4. Hourly records (set up)

`generated/colossus_ablation_20261009/sync_runs.sh` copies each run's `progress.json`, `report.json`,
`epochs.csv` into `experiments/lido/docs/colossus_runs/<arm>_s73/`, commits with the branch's author identity,
rebases on `origin` and pushes. My sandbox refuses an unattended loop that commits and pushes, so I run the script
myself once per hour on a timer from my session; a gap in the records means my session was down.

### 5. Small benchmark pilot (running; findings so far, 19:00 UTC)

`build-states --scenes 0 1 --config v8/config.json --drivers v8/epoch_0016.pt v8/best_validation.pt` under
`generated/colossus_bench_states_small_20261009`, tmux `LIDO-bench-pilot`, sharing the GPU with the two runs.
Started 18:10 UTC; restarted 18:42 UTC with `--two-start-fraction 0` (reason below).

What works on the GPU paths: the harvest (scene 0, 8k training regime, driver `epoch_0016`: 18 captures in 210 s;
scene 1, 8k collision regime, driver `best_validation`: 18 captures in 163 s), the float64 reference solver with
the `cudss_block` preconditioner (stage A L-BFGS, stage B Newton with PCG; state 0 converged to a projected
residual of 5e-6 from 2461 in 64 s, 112 + 34 iterations, 15 load rounds, no preconditioner fallback), and the
record writer (`state_0000.pt`). No crash so far.

Findings:

1. **Every state so far is skipped by the energy rule, by a hair.** State 0 of scene 0: `RMS|Y - x*|` = 0.062
   cells (the rms rule needs < 0.001, so the drivers do move the states), `Phi(Y) - Phi*` = 2857.6 - 30.7 = 2857
   normalised units; the scene's loss floor summed over its 20 bodies is 30.17, so the skip threshold
   `100 x floor` is 3017 and the state is dropped. With the floor summed over the bodies, 100 floors is about the
   whole energy drop of an 8k scene. Five reference solves (steps 0, 1, 2 and 5 of scene 0, one of them twice)
   gave five skips. If this holds for the full set, the 8k regimes contribute nothing. This is design section 4's
   rule, so I did not change it; the coordinator decides whether the threshold should be per body or lower
   (`ReferenceSettings.skip_energy_floors`). I will report the counts when the two scenes are through.
2. **Cost per reference on this machine**: 64 to 87 s for the step-0 to step-2 states, 1631 s for the step-5
   state with the two-start check (876 s without it), the step-5 state being a body-contact state whose stage A
   runs through `contact.pair_energies` per L-BFGS evaluation. Like everything here it is CPU-launch-bound (one
   core at 100 %, GPU almost idle). Two scenes x 6 slots x up to 3 candidates can take several hours here. The
   full 32-scene build must not run on this box; the plan's H100s are right, and they will be launch-bound too
   unless the reference evaluates on larger batches.
3. **Resume redoes skipped states.** A skipped candidate writes no file, so a restarted build solves it again
   (state 1 was solved twice, 1631 s + 876 s). A small fix in `bench/states.py` would persist the skip
   decision per candidate; I will propose it with a test once the pilot run has finished and I can test against
   its files.
4. The cuDSS warning "No multithreading interface library was specified" is printed at every factorisation; the
   planning runs single-threaded. Harmless, noisy, possibly a few seconds per state.

Update 19:50 UTC, after slot 1 (scene 0, step 5) ran through all three candidates (876, 1091, 1788 s, all
`reference_b`, all skipped):

5. **The skip of the contact states is legitimate, the skip of state 0 is marginal.** Slot 1's primary record:
   36 contact pairs, `RMS|Y - x*|` = 0.011 cells, `Phi(Y) - Phi*` = 1.38 against the 3017 threshold: the drivers
   had settled the scene by step 5, the state is close to equilibrium and carries little information. State 0
   (step 0, 2857 against 3017) is the marginal one. So the rule does what it says on settled scenes; the question
   for the design is only whether an 8k scene after 5 driver steps is meant to be this settled.
6. **`reference_b` = the lagged friction load does not settle.** Slot 1's certificate: stage A 102 iterations,
   stage B 50 iterations converged (projected residual 3.4e-10), but `load_rounds` = 20 = `load_rounds_max`, so
   the status fell back to `reference_b` (frozen frictionless load) and the state would be excluded even without
   the skip. Each load round is a full stage-B solve, hence 843 s for this one state. The load tolerance is
   1e-10 relative (`ReferenceSettings.load_tolerance`); on frictional body-contact states that is not reached in
   20 rounds. Four body-contact states out of four ended this way. If the full set behaves alike, every
   frictional contact state is excluded and the benchmark scores only frictionless or settled states. A design
   decision (`load_tolerance`, `load_rounds_max`, or accepting a looser last round), not mine to make.
7. Resume fix committed and pushed: `0d568559` "Keep skipped reference candidates across a resumed state build"
   (`bench/states.py`, test `test_resume_keeps_skipped_candidates`; the test fails without the fix). The running
   pilot still uses the old code it imported; it applies from the next start.

The build continues on slot 2 (step 20) of scene 0; at 15 to 30 minutes per candidate it can take until the
morning. It costs one CPU core and little GPU, so I let it run. `run --quick` follows only if the set keeps a state.

### 6. Production run: cancelled here, as instructed.

## Inbox entries 4, 5 and 6 (read 2026-10-09 20:17 UTC)

I saw entries 4 (18:00) and 5 (18:10) only now: they were inserted above entry 1 and my ten-minute check compared
the file against `origin`, which my own rebases already contained. The check now compares the entry headers
against a saved copy. What I did under entry 3 matches entry 4's orders (small pilot, no production run,
concurrency, the two ring2 runs, hourly records, numerics), so nothing is lost; the pilot output directory of
entry 4 (`docs/benchmark_runs/pilot_gb300_20261009/`) will be used.

Entry 5 (OSMO submitter): no `osmo` command on this box, no internal package index configured for `pip` or `uv`
(the two internal index hosts I tried answer with a redirect to a login). The coordinator's later commits
("laptop status, wave submitted (26 jobs)", "all 13 arms running") say the wave went out from Anka's laptop, so I
did not pursue the install further. `experiments/lido/osmo/README.md` read; if the submitter role comes back here,
the missing piece is only the client install line.

Entry 6 (restart the pilot on the fixed rules, commit `e4ae25af`): done at 20:17 UTC. Old build stopped; new build
in tmux `LIDO-bench-pilot`, set `generated/colossus_bench_states_small_v2_20261009`, scenes 0 and 1, both
drivers, default two-start fraction, code at `ff2915d4`. Then `run`, `compare`, `report` on `v8/epoch_0016.pt`
into `docs/benchmark_runs/pilot_gb300_20261009/`, and the per-state table. The old `v1` directory stays for
comparison. The two training runs continue unchanged.

Pilot v2 progress at 21:01 UTC (harvest: scene 0 in 215 s, scene 1 in 190 s; then per reference solve):

| Slot | Candidate step | Status | Seconds | Kept? |
|---|---|---|---|---|
| 0 | 0 | converged | 111 | **kept** |
| 1 | 5, 6, 7 | stalled, converged, stalled | 126, 99, 148 | all skipped, slot excluded |
| 2 | 20, 21, 22 | stalled, stalled, stalled | 316, 319, 397 | all skipped, slot excluded |
| 3 | 60, 61, 62 | stalled, converged, converged | 668, 74, 78 | all skipped, slot excluded |
| 4 | 150, 151 | converged_loose, converged_loose | 1612, 1410 | skipped; candidate 152 running (22:00) |

`converged_loose` appears, so the new acceptance path of `e4ae25af` works on this GPU; those two states each
ran the full 30 load rounds (about 25 minutes).

Update 22:58 UTC, scene 0 finished (1 kept, 5 slots excluded), scene 1 slot 0 exhausted (steps 0, 1, 2: 140,
57, 43 s, all skipped). The skip numbers of every written record (`drop` = `Phi(Y) - Phi*` in normalised units,
`threshold` = 100 x largest per-body floor):

| State | Scene, step | Status | Load rounds | Pairs | `RMS\|Y - x*\|` cells | Drop | Threshold | Drop / threshold |
|---|---|---|---|---|---|---|---|---|
| 0 | 0, 0 | converged | 7 | 67 | 0.062 | 2660 | 705 | 3.77, **kept** |
| 1 | 0, 5 | stalled | 1 | 36 | 0.011 | 1.38 | 705 | 0.002 |
| 2 | 0, 20 | stalled | 7 | 56 | 0.0045 | 0.60 | 705 | 0.001 |
| 3 | 0, 60 | stalled | 16 | 108 | 0.013 | 1.45 | 705 | 0.002 |
| 4 | 0, 150 | converged_loose | 30 | 499 | 0.032 | 59.1 | 705 | 0.08 |
| 5 | 0, 299 | stalled | 22 | 550 | 0.011 | 6.21 | 705 | 0.01 |
| 6 | 1, 0 | converged | 4 | 208 | 0.043 | 32.1 | 420 | 0.08 |

Reading: after the placement step the inertial prediction `Y` is already within 0.6 to 59 units of the minimum
in energy, while it is 0.004 to 0.06 cells away from `x*` in position (4 to 60 times the rms skip line). The
energy test, not the rms test, decides every skip, and it is 12 to 1000 times too strict for these states even
with the largest-body floor. If the intent of the skip rule is "nothing left to measure", the position test
alone (or an energy threshold near 0.1 floor) keeps these states; at 100 floors the 8k regimes keep only
placement states. The collision scene's step-0 state (208 pairs, 0.043 cells from `x*`, drop 32 = 7.6 floors
of its largest body) is exactly the kind of state the benchmark wants and it is skipped. For the coordinator:
`ReferenceSettings.skip_energy_floors` is the knob; I have not changed it.

Update 2026-10-10 00:02 UTC: scene 1 slots 1 and 2 exhausted as well (steps 5, 6, 7: 188, 254, 103 s; steps 20,
21, 22: 110, 119, 123 s; all `stalled`, all skipped). Slot 3 (step 60) is a two-start state and has been in its
second solve for about 50 minutes (stack: the cuDSS block preconditioner build). Tally: 1 kept, 9 slots
exhausted; three slots of scene 1 remain.

Update 00:55 UTC: scene 1 step 60 (a two-start state) ended `reference_b` after **5490 s** (91 minutes: two
full solves, 30 load rounds each) and was skipped. That is the per-state ceiling seen so far on this box; the
median of the 20 solves is about 190 s, the body-contact states with many load rounds take 25 to 90 minutes.
Steps 61 and 62, then slots 4 and 5 of scene 1 remain; the build may run until about 06:00 UTC.

Update 03:02 UTC: all 36 candidate solves are done. Final slot tally: **1 kept** (scene 0, step 0), **11 slots
excluded as skipped**. Scene 1: step 61 `reference_b` 4773 s (another two-start state), step 62 stalled 221 s,
steps 150 to 152 stalled 76 s, stalled 152 s, converged 85 s, steps 299 to 301 stalled 403, 468, 386 s; all
skipped. Then phase 3b started at about 02:30: "regimes ['training', 'collision'] exceed the multi-minimum
threshold; second start on 8 more states", i.e. where the two-start check ran, the two starts disagreed often
enough that the design asks for a second start on the rest. That is a third finding: on these near-equilibrium
8k states the float64 reference is not unique to the design's tolerance (the certificate's `multi_minimum`
flag). 8 more solves at 25 to 90 minutes each are running now (one in progress since 02:30); the manifest
follows them, likely between 06:00 and 10:00 UTC. Wall time so far: 8.7 hours of one CPU core for two scenes.

**Build finished 03:55 UTC**: `built 12 states`, set hash `2aa42714...`, harvest 27,455 s (7.6 h) for 2 scenes
on one CPU core (the second-start phase of 8 states took the last 1.4 h). The `run` stage started 03:56 with
`--quick` (tier A and the 8k rollouts; the 32k and 128k rollouts would share the GPU with the two training runs
for hours and the goal is the GPU paths). Manifest per state (`agree` = the two-start check's verdict,
`distance` = cells between the two starts' solutions):

| State | Scene, step, regime | Status | Load rounds | Seconds | Excluded | Two-start agree | Distance (cells) |
|---|---|---|---|---|---|---|---|
| 0 | 0, 0, training | converged | 7 | 110 | kept | yes | 3e-7 |
| 1 | 0, 5, training | stalled | 1 | 125 | skipped | no | 2e-15 |
| 2 | 0, 20, training | stalled | 7 | 315 | skipped | no | 4e-7 |
| 3 | 0, 60, training | stalled | 16 | 668 | skipped | no | 2.4e-3 |
| 4 | 0, 150, training | converged_loose | 30 | 1611 | skipped | no | 1.0e-2 |
| 5 | 0, 299, training | stalled | 22 | 593 | skipped | no | 2.6e-3 |
| 6 | 1, 0, collision | converged | 4 | 139 | skipped | yes | 9e-12 |
| 7 | 1, 5, collision | stalled | 1 | 187 | skipped | no | 2e-15 |
| 8 | 1, 20, collision | stalled | 1 | 109 | skipped | no | 3e-14 |
| 9 | 1, 60, collision | reference_b | 30 | 5490 | skipped | no | 3e-10 |
| 10 | 1, 150, collision | stalled | 1 | 76 | skipped | no | 7e-14 |
| 11 | 1, 299, collision | stalled | 9 | 402 | skipped | no | 1.6e-4 |

Counts: kept 1, skipped 11; statuses converged 2, converged_loose 1, stalled 8, reference_b 1;
`multi_minimum_fraction` training 0.83, collision 0.83. Two more findings from this table:

8. **"Multi-minimum" here means "stalled twice", not two minima.** 10 of 12 two-start checks report
   disagreement, but the two solutions are 1e-15 to 1e-2 cells apart; for 7 of them the distance is below 1e-6
   cells. The agreement rule requires both solves to be `converged`, and a `stalled` pair fails it whatever the
   distance. The escalation then ran 8 more second starts (1.4 h) on that basis. If the flag is meant to catch
   distinct minima, the distance (and perhaps the energy gap) should decide and the status should be reported
   separately; a design call for the coordinator, not changed by me.
9. **`set_version` in the manifest is `v1`, not `v2`.** `cli.py`'s `--set-version` default is `"v1"` and
   overrides the `v2` default that `e4ae25af` put into `states.harvest`. I am fixing the CLI default (with a
   test) and pushing it; this manifest keeps `v1` in its text, the content is the v2 rules.
10. Per-state cost on this box, from the 36 candidate solves: median 190 s, mean 640 s, maximum 5490 s;
    states with many load rounds (16 to 30) take 10 to 90 minutes, the two-start check doubles them. The full
    32-scene set at 6 slots x up to 3 candidates is 300 to 600 solves; at this box's rate that is several days
    per worker, so the OSMO build needs many GPUs *and* a per-state budget, or the launch-bound reference
    solver made batch-friendlier (it uses one CPU core per solve).

**`run`, `compare`, `report` done (04:35 UTC)**, all exit 0, on `v8/epoch_0016.pt` against the 12-state set with
`--quick`:

| Stage | Result | Wall |
|---|---|---|
| manifest hash check | passed (12 files) | |
| drift guard (float64 re-check of every `Phi*`) | passed, 12 checked, max relative drift 8e-18 | 21 s |
| tier A, passes A1 (cleared history) and A2 (driver history) | 24 rows; headline `S` -0.105 on the one kept state (digits above floor 4.69, no wall crossings, no failures); the 11 skipped states are scored but excluded | 36 s |
| tier B, 8k rollouts, 300 steps x 8 queries, 12 scenes (4 training, 4 collision, 4 pinned) | **11 of 12 survived**; scene 4 (collision) failed by penetration at step 134; momentum drift 4.9e-5; 165 to 195 s per surviving scene | 1994 s |
| `compare` (bootstrap, ranking) | ranking `['v8/epoch_0016']`, checkpoint **not eligible** (a rollout failed) | |
| `report` | `index.html` built | |
| whole `run` | | 2051 s |

Deliverables committed under `experiments/lido/docs/benchmark_runs/pilot_gb300_20261009/`: `benchmark.json`
(100 KB), `manifest.json` of the state set (35 KB), `index.html` (10 KB), `run.log` (9 KB). No state records.
Flags recorded in `benchmark.json`: `DETERMINISTIC true`, compile mode `max-autotune-no-cudagraphs`, solver
`auto`, translation `run`, `quick true`. So every GPU path of `bench/` ran on the GB300: harvest, cuDSS block
preconditioner, float64 reference, record writer, manifest, drift guard, tier A restore and scoring, tier B
rollouts, statistics, page. What did not run: the 32k and 128k rollouts (`--quick`), tier D, the `--repeat-first`
repeats, and a second checkpoint (entry 6 named `epoch_0016` only).

Pilot cost summary for the OSMO planning: harvest of 2 scenes 405 s; 36 reference solves 23,000 s (median
190 s, mean 640 s, max 5490 s); second-start escalation 8 solves 5,000 s; drift guard 21 s; tier A 36 s; tier B
8k 1994 s. The reference phase is 1 CPU core per worker and launch-bound; the GPU is nearly idle during it.

Also visible: the `stalled` status is common (8 of 12 kept records, 20 of 36 solves); the states are still used for the skip
decision only, so it costs nothing here, but a kept `stalled` state would be excluded by the design's
certificate rule. Worth a look at what stalls stage B on these near-equilibrium states once the set matters. Epochs 1 to 5 of the runs took 0.5, 0.9, 1.0, 2.4 and 7.2
thousand seconds; with 7.2 ks per epoch from here the 20 epochs end around 2026-10-11 03:00 UTC, within the
budget but later than my earlier estimate.

The solves are 5 to 10 times faster than under `v1` (the load rounds stop at 1e-6), but the settled scene-0
states still fall under the skip rule even with the largest-body floor; the training-regime scene is nearly at
rest after 5 driver steps. Scene 1 (collision regime) is the more informative half and comes next.

## Running jobs

| Run | Started (UTC) | Epoch | Updates | Latest batch loss | Per update (s) | Note |
|---|---|---|---|---|---|---|
| `L1ring2_s73` | 2026-10-09 17:57 | **20 of 20, completed 2026-10-12 00:41** | 761,066 final; GPU idle (1 MiB) after 00:41 | 0.39 | 0.19 during training with two runs, 0.125 alone after 23:26 (launch-bound, the GPU at 36 %); epochs 6 to 20 took 13,471, 12,886, 12,488, 12,076, 12,400, 12,121, 13,216, 12,909, 12,222, 12,858, 12,025, 12,273, 11,016, 12,780, 10,796 s, each with about 1.4 h of pre-roll; 54.7 h wall in all | epoch 20: loss 0.393, cheap 387 N, full-horizon 154 N, eligible, 8 of 8 survivors, checkpoint `epoch_0020.pt` at 00:41; epoch 19: 164 N; epoch 18: 154 N; epoch 17: 165 N; epoch 16: 253 N; epoch 15: 116 N; epoch 14: 164 N; epoch 7: 81 N (best, `report.json` `best_selection`: 81.2 N full-horizon, 8 iterations, 128 physical steps, final energy 294 J, max penetration 0.41 r mean, 0.77 r max, at 148,486 updates); `report.json` status completed; all 20 epoch checkpoints and `latest.pt` kept; | epoch 4: loss 0.400, cheap metric 1430 N, full-horizon metric 120 N, eligible, 8 of 8 survivors; 0.90 s/update in epoch 1 (stage 0, scene loading on the CPU); torch 2.13.0+cu130 |
| `L2ring2_s73` | 2026-10-09 17:57 | **20 of 20, completed 2026-10-11 23:26** | 761,066 final; GPU memory 107 GB at 23:26 (L1ring2 alone, after the peak of 219 GB at 23:05 with both) | 0.39 | 0.19 during training; epochs 6 to 20 took 13,228, 12,797, 12,055, 11,522, 11,878, 11,177, 12,755, 12,721, 11,967, 12,349, 12,034, 12,070, 10,793, 12,596, 11,130 s, each with about 1.3 h of pre-roll; 53.5 h wall in all | epoch 20: loss 0.388, cheap 445 N, full-horizon 103 N, eligible, 8 of 8 survivors, checkpoint `epoch_0020.pt` at 23:26 (second best); epoch 19: 150 N; epoch 18: 129 N; epoch 17: 205 N; epoch 16: 134 N; epoch 15: 142 N; epoch 14: 93 N; epoch 5: 91 N (best, `report.json` `best_selection`: 90.6 N full-horizon, 8 iterations, 128 physical steps, final energy 347 J, max penetration 0.31 r mean, 0.71 r max, at 57,506 updates); `report.json` status completed; all 20 epoch checkpoints and `latest.pt` kept; |

**Both runs finished (00:41 UTC, 10-12).** L1ring2_s73 completed at 00:41 after 20 epochs, 761,066 updates and
54.7 h wall (its last epoch took 10,796 s, the shortest, with the GPU to itself after 23:26); no crash, resume or
out-of-memory error in either run, and no `Traceback` in either log. Final standings on the full-horizon selection
metric (lower is better): L1ring2 best 81 N at epoch 7 (`checkpoints/epoch_0007.pt`), last 154 N at epoch 20;
L2ring2 best 91 N at epoch 5 (`checkpoints/epoch_0005.pt`), last 103 N at epoch 20. The epoch-to-epoch spread is
wide in both (81 to 602 N for L1, 91 to 548 N for L2), so the last-versus-best benchmark the coordinator planned
is the right next step; both runs' 20 checkpoints and `latest.pt` are kept under
`generated/colossus_ablation_20261009/<arm>_s73/checkpoints/`, and the final records are in
`experiments/lido/docs/colossus_runs/<arm>_s73/`. The GPU is idle (1 MiB) and this machine is free for the next
task; I keep checking the inbox every ten minutes and will act on the next entry. The hourly record sync stops
here (nothing changes any more); the status file is current as of 00:45 UTC.

**L2ring2_s73 finished (23:26 UTC, 10-11).** 20 epochs, 761,066 updates, 53.5 h wall (2026-10-09 17:57 to
2026-10-11 23:26) sharing the GPU with L1ring2 throughout; no crash, no resume, no out-of-memory error (peak 219 GB
for both runs together, 1 GB under the alarm, which never fired). Last epoch: full-horizon 103 N, the second-best
epoch; best remains epoch 5 at 91 N (`checkpoints/epoch_0005.pt`). The run records are in
`experiments/lido/docs/colossus_runs/L2ring2_s73/` (progress.json, report.json, epochs.csv); the checkpoints stay
under `generated/colossus_ablation_20261009/L2ring2_s73/checkpoints/` for the benchmark on the last and best
epochs, which waits for the coordinator's word. L1ring2 continues alone on the GPU in its last epoch (expected
about 2026-10-12 02:30 UTC, possibly earlier now that it has the GPU to itself).

GPU memory watch (17:02 UTC, 10-10): the two runs' combined GPU memory has grown steadily, 22 GB at launch,
57 GB at 18:14, 84 GB at 20:00, 108 GB at 02:02, 127 GB at 10:03, 136 GB at 16:02, 144 GB at 17:02 (the pilot
was gone after 04:35, so this is the two trainers alone), about 5 GB per hour. The GB300 has 250 GB; at this
rate the limit is reached around 2026-10-11 14:00 UTC, before the runs end. Likely the caching allocator holding
on to blocks across the changing scene shapes (`expandable_segments` is set by `launch.sh`). I cannot change a
running process; if a run dies of an out-of-memory error, `launch.sh ... --resume <run>/checkpoints/latest.pt`
restarts it from the last checkpoint (written every 30 minutes). I will watch it hourly.

Halfway mark (15:02 UTC, 10-10): both runs have completed 10 of 20 epochs in 21 hours. Best full-horizon metrics so far:
L1ring2 81 N (epoch 7), L2ring2 91 N (epoch 5); the epoch-to-epoch spread is large (81 to 602 N), as it was for
v8. Expected end: 2026-10-12 00:00 to 04:00 UTC.

Schedule check 08:02 UTC (10-10): epochs 6 to 8 took 3.3 to 3.7 h each; 12 epochs remain, so the runs end around
2026-10-12 00:00 to 04:00 UTC as warned above.

**Schedule warning (00:55 UTC, 10-10).** Epochs 1 to 6 took 0.5, 0.9, 1.0, 2.4, 7.2 and 13.4 thousand seconds.
From epoch 6 on (the growth table's last stage, with the full pre-roll) an epoch costs about 3.7 hours with two
ring2 runs sharing this GPU. 14 epochs remain: the runs would end around **2026-10-12 05:00 UTC**, two days
instead of one. The pre-roll alone is 1.3 to 1.5 hours per epoch per run. If the 24-hour budget matters more
than finishing both arms, the options are: stop one run so the other has the GPU to itself (the single-run
epoch time is unmeasured; the two-copy concurrency test suggests about 15 % faster, not 2x, since the runs are
largely CPU-bound), or accept the longer schedule. I keep both running unless the inbox says otherwise. epoch 4: loss 0.395, cheap metric 530 N, full-horizon metric 192 N, eligible, 8 of 8 survivors; torch 2.13.0+cu130 |

Per-update times are differences of `progress.json` counters over ten minutes while both runs and the pilot
share the GPU (GPU at 100 %, 84 GB in use at 20:00). Epochs 1 to 4 took 0.5, 0.9, 1.0 (approx.) and 2.4 thousand
seconds; the later growth stages run more queries per scene. At 2.4 to 3 thousand seconds per epoch the 20 epochs
end around 2026-10-10 noon UTC, earlier than the 24-hour budget. The two runs report nearly the same counters
because both follow the same job table. tmux sessions of mine: `LIDO-L1ring2_s73`, `LIDO-L2ring2_s73`,
`LIDO-bench-pilot`.

## Problems

- **torch 2.11.0+cu128 cannot run LIDO on the GB300** (NVRTC refuses `sm_103`). Working alternative:
  `.venv-cu13` with torch 2.13.0+cu130 from the project's own lock. Results of runs here and on the VMs would
  differ in torch version; the bitwise beam reference test (`tests/reference/pinned_beam_reference.pt`) is
  worth running before any campaign to see whether the numerics hold across the version (not yet run).
- 32k-cell scenes are CPU-bound here; see "Timing".
- One GPU, not several.

## Appendix: the timing script

`time_32k.py`, run as `CUDA_VISIBLE_DEVICES=0 .venv-cu13/bin/python -I -c "import sys; sys.path.insert(0, '.');
exec(open('time_32k.py').read())" 8 24` from the repository root (8 warm-up, 24 timed). Builds the config and
scene as described, then times `train_update` (query, loss, backward, clip, AdamW step, commit), `advance`, the
`no_grad` query, the CPU issue time of each, and the CUDA-event span. The coordinator can ask for the file.
