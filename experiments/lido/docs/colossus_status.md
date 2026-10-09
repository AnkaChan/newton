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

## Inbox entry 2 (2026-10-09 08:00 UTC): the long task

Anka's go (typed to me on this box, 2026-10-09): run the pilot, then the production run, and never wait for a
reply from her. Decisions I took:

- `launch.sh` and the overview use `.venv/bin/python`. Since the cu128 venv cannot run here, I swapped the two
  venvs locally: `.venv` is now torch 2.13.0+cu130 (the former `.venv-cu13`), the cu128 one is `.venv-cu128`.
  No repository change.
- Benchmark pilot: state set under `generated/colossus_bench_states_20261009`, run under
  `generated/colossus_bench_pilot_20261009`, both built with `v8/config.json` as the base config (the default
  would look for `v8/../config.json`, which does not exist here). Progress below.

## Running jobs

None yet. tmux sessions: none of mine.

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
