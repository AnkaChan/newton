# To-do list for the agent on Anka's laptop: launch the LIDO ablation wave on OSMO

Written 2026-10-09 by the coordinating agent on `ankac-dgxc-4gpu`. You run on Anka's laptop (Windows, PowerShell;
a WSL shell also works), which is inside the NVIDIA network. Your job is to submit the training jobs of
`docs/ablation_plan_20261009.md` to OSMO, NVIDIA's batch system, and to keep them running. Results come back to the
coordinator through the repository by themselves; you do not collect them.

Rules: plain words in every message to Anka, define a technical word the first time. Do not change any config under
`experiments/lido/configs/`. You may fix the workflow files under `experiments/lido/osmo/` when a submission fails;
commit and push such fixes. Keep `experiments/lido/docs/laptop_status.md` current (what you did, job ids, problems)
and push it after every step; the coordinator reads it.

## Before you start

- Anka's pool quota on OSMO must be active (the OSMO web page shows pools `isaac-lab-l40-06`, `isaac-lab-l40-07`,
  `isaac-lab-l40s-03` with her quota). If it is not, stop and tell her.
- The `osmo` command-line client: Anka or Octi Zhang has the install line (it is internal; you cannot download it
  from the public internet). Install it, then `osmo login` and follow the browser link. Anka has to approve the
  single sign-on in the browser; ask her.
- Clone or pull the private repository: `git clone -b ankac/learned-instrinic-solver https://github.com/AnkaChan/newton-lido.git`.

## Step 1. The jobs' credential

The jobs clone the repository with a deploy key. Store it as the OSMO credential named `lido_deploy_key`. The value
is one line of base64 text. Get it either from the repository's `assets` branch:
`git fetch origin assets && git show origin/assets:osmo/deploy_key.b64`, or from the VM:
`ssh dgxc-4gpu "base64 -w0 ~/.config/lido/osmo_deploy_key"`. Use the client's credential command
(`osmo credential --help` shows the syntax; Octi's workflows use the same mechanism for `wandb_api_key`). The
workflow maps the credential into the environment variable `LIDO_DEPLOY_KEY_B64`; see `experiments/lido/osmo/lido.yaml.j2`,
block `credentials`. If OSMO names that block differently, adjust the template.

## Step 2. One test job

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2face seed=73 platform=ovx-l40

If the client asks for a pool, use `isaac-lab-l40-06`. Open the job's log (OSMO web page or the client's log
command). Success looks like `[INFO] torch 2.11.0+cu128 warp 1.17.0 ...` followed by training lines. Things only a real
job can confirm, each a one-line fix in `lido.yaml.j2`:

- the container image (`image` default `nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04`; any image with git, curl, a
  C compiler and the CUDA 12.8 user space works, since the Python environment comes from `uv.lock`);
- the spelling of the `credentials` block;
- the shared file system path (`/mnt/amlfs-*/home/<user>`; the run falls back to the container disk).

Fix, commit, push, resubmit. Record the job id in the status file. Each job uses 8 GPUs of one node, 64 CPU
cores, 256 GiB memory, and runs about 4 to 5 hours.

## Step 3. Wave 1: the 13 arms at seed 73 (104 GPUs)

Skip the arm of the test job if it is already running.

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=base seed=73 platform=ovx-l40
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=heads12 seed=73 platform=ovx-l40
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L1face seed=73 platform=ovx-l40
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2face seed=73 platform=ovx-l40
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L3face seed=73 platform=ovx-l40
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2ring1 seed=73 platform=ovx-l40
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L3ring1 seed=73 platform=ovx-l40
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L1ring2 seed=73 platform=ovx-l40s
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2ring2 seed=73 platform=ovx-l40s
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=scaled seed=73 platform=ovx-l40
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=no_head seed=73 platform=ovx-l40
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=nopenalty seed=73 platform=ovx-l40
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=edge48 seed=73 platform=ovx-l40

Pools are separate; a job runs inside one pool and waits there if it is full. Spread one wave over the pools by
their free quota (Anka's page on 2026-10-09: `isaac-lab-l40-06` 79 free, `isaac-lab-l40-07` 52 free,
`isaac-lab-l40s-03` 10 free). If the client has a pool option, use this split; if it places jobs by platform alone,
submit as above and check that nothing waits in a queue:

| Pool | Jobs (8 GPUs each) |
|---|---|
| `isaac-lab-l40-06` | base, heads12, L1face, L2face, L3face, L2ring1, L3ring1, scaled, no_head (72 GPUs) |
| `isaac-lab-l40-07` | nopenalty, edge48, L2ring2 (platform `ovx-l40` for this one), plus the test job's arm if it was not L2face (24 to 32 GPUs) |
| `isaac-lab-l40s-03` | L1ring2 (platform `ovx-l40s`, 8 GPUs) |

A job that sits in "pending" or "queued" for more than 15 minutes while another pool has free GPUs: cancel it and
resubmit to the pool with room. Record every job id and its arm in the status file (a table: arm, seed, job id,
pool, submitted at, state).

## Step 4. Watch wave 1

Every 30 minutes, list the jobs' states. A job that failed before training started: read its log, fix the cause
if it is in `experiments/lido/osmo/`, resubmit. A job that failed during training: resubmit the same command; the run
script resumes from its last checkpoint when the shared file system holds the run directory, else it restarts. Note
each event in the status file.

## Step 5. Wave 2: the same 13 commands with `seed=74`

Submit when wave 1's jobs have finished (about 5 hours), or earlier if Anka or Octi says enough GPUs are free.
Watch it as in step 4.

## Step 6. Report

When both waves are done, write the final table of job ids and states in the status file and tell Anka. The
coordinator picks up every job's results from the repository branches `osmo/<arm>_s<seed>` and shows them at
https://ankachen.com/artifacts/lido-ablation-20261009/index.html .

## If something is unclear

Write the question into the status file and tell Anka; do not guess at config changes.
