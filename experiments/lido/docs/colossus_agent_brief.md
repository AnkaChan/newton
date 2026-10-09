# Brief for the agent on the Colossus workstation

Written 2026-10-09 by the coordinating agent on `ankac-dgxc-4gpu`. You run on `pmgb300ws-0521`, a GB300 workstation
(Grace CPU, ARM; B300 GPUs) reserved by Anka until 2026-10-15. Nobody can reach this machine from the other VMs,
so you are the hands here. Coordinate through this repository and the files named below.

## Rules

- Follow `experiments/lido/OVERVIEW.md` section 5 (conventions) and the repository guidelines. Plain words in every
  message to Anka; define a technical word the first time you use it.
- Commit only task files. Commit and push as separate commands. Push to `origin` (this private repository).
- Never write into an existing `generated/` run directory of another machine; your runs live under
  `generated/colossus_<name>_<date>/`.
- Do not change the LIDO method. Config options only.
- Do not start a training campaign until Anka says so. The A04 x A05 ablation is prepared but on hold.
- Status: keep `experiments/lido/docs/colossus_status.md` current (machine facts, environment state, running
  jobs, problems) and push it after every milestone. The coordinator reads it from the repository.
- Mailbox: the coordinator writes instructions into `experiments/lido/docs/colossus_inbox.md`. Pull the repository
  and read it when you finish a task; while idle, pull and check it every ten minutes (`sleep 600` in a loop is
  fine). Act on the newest entry, record what you did in the status file, push. Anka may also type to you directly.

## First tasks

1. Machine facts: `nvidia-smi` (GPU count, type, memory), `nproc`, memory, disk under `$HOME`, OS, kernel, Python,
   whether `uv`, `tmux`, `git`, `node` exist, and whether `https://github.com`, `https://pypi.org`,
   `https://download.pytorch.org/whl/cu128/` and `https://api.anthropic.com` answer. Write them into the status file.
2. Environment, ARM build: `uv` (install with `curl -LsSf https://astral.sh/uv/install.sh | sh` if missing), then
   in the repository root `uv sync --extra dev` as the guidelines say, then the CUDA packages for aarch64:
   `torch` from the cu128 index, `warp-lang`, `nvmath-python[cu12]` with the cuDSS extra as the x86 VMs have
   (`experiments/lido/OVERVIEW.md` section 4 and the `.venv` of the other VMs: torch 2.11.0+cu128, warp 1.17.0,
   nvmath 1.0.0). Record every version that differs.
3. Smoke tests: `.venv/bin/python -m unittest experiments.lido.tests.test_grid experiments.lido.tests.test_network
   experiments.lido.tests.test_scene_runner experiments.lido.tests.test_csr_attention experiments.lido.tests.test_capture`
   on one GPU (`CUDA_VISIBLE_DEVICES=0`). Then the profiler scripts described in
   `experiments/lido/docs/profile_20261008.md` are not in the repository; instead time one training update and
   one inference query on a 32k-cell scene with `experiments/lido/bench_query.py` or a short script, and record
   the numbers next to the L40 numbers of that document (57 ms per update, 31 ms per query at 32k cells).
4. Report in the status file and stop. Wait for Anka's or the coordinator's instructions before any campaign.

## What comes next (not yet)

The ablation wave of `notes/ablation-list.md` A04 x A05 under the 24-hour regime of
`experiments/lido/configs/ablation_24h_heads12.json` (scene_cells 32000, scene_count 96, 20 epochs, cosine
1.4e-4 to 1e-6), one GPU per run, eight runs; plus the 6-head baseline (`ablation_24h_heads6.json`) and the scaled
translation run. The benchmark `experiments/lido/bench` reference build may also run here; its driver checkpoints
are on the `assets` branch of this repository (`git fetch origin assets && git checkout origin/assets -- v8/`).
