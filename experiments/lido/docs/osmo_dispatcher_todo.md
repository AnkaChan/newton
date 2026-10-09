# To-do list of the OSMO dispatcher agent: launch and keep the LIDO runs on OSMO

Written 2026-10-09 by the coordinating agent on `ankac-dgxc-4gpu`. You run on a machine inside the NVIDIA network (since 2026-10-09 20:40 UTC Anka's on-premises instance
`ankac-eogl0x`, 10.176.215.200; before that her laptop). Your job is to submit the training jobs of
`docs/ablation_plan_20261009.md` to OSMO, NVIDIA's batch system, and to keep them running. Results come back to the
coordinator through the repository by themselves; you do not collect them.

Rules: plain words in every message to Anka, define a technical word the first time. Do not change any config under
`experiments/lido/configs/`. You may fix the workflow files under `experiments/lido/osmo/` when a submission fails;
commit and push such fixes. Keep `experiments/lido/docs/osmo_dispatcher_status.md` current (what you did, job ids, problems)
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

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2face seed=73 platform=ovx-l40 num_gpu=2 num_cpu=16 memory=64

If the client asks for a pool, use `isaac-lab-l40-06`. Open the job's log (OSMO web page or the client's log
command). Success looks like `[INFO] torch 2.11.0+cu128 warp 1.17.0 ...` followed by training lines. Things only a real
job can confirm, each a one-line fix in `lido.yaml.j2`:

- the container image (`image` default `nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04`; any image with git, curl, a
  C compiler and the CUDA 12.8 user space works, since the Python environment comes from `uv.lock`);
- the spelling of the `credentials` block;
- the shared file system path (`/mnt/amlfs-*/home/<user>`; the run falls back to the container disk).

Fix, commit, push, resubmit. Record the job id in the status file. A job uses 2, 4 or 8 GPUs of one node by the table in step 3,
8 CPU cores and 32 GiB per GPU, and runs 8 to 20 hours depending on the arm and the GPU count.

## Step 3. The wave, first-fit by cost (Anka's rule of 2026-10-09)

Nodes with 8 free GPUs are scarce. Give them to the most expensive arms, the middle arms get 4 GPUs, the cheap ones 2;
8 CPU cores and 32 GiB of memory per GPU. Submit the 8-GPU jobs first, then the 4-GPU, then the 2-GPU ones. Both
seeds can go in one wave: 116 GPUs in total, which fits the 141 free under Anka's quota.

| GPUs per job | Arms | GPUs for both seeds |
|---|---|---|
| 8 | L2ring2, L1ring2 (platform `ovx-l40s`), L3ring1 | 48 |
| 4 | L2ring1, L3face, heads12, base, scaled, nopenalty, no_head | 56 |
| 2 | L2face, edge48, L1face | 12 |

The commands, in this order (`bash experiments/lido/osmo/submit_wave.sh ovx-l40 ovx-l40s` prints the same list;
with `--go` it runs them; a fourth argument such as `"73"` limits the seeds):

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2ring2 seed=73 platform=ovx-l40s num_gpu=8 num_cpu=64 memory=256
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2ring2 seed=74 platform=ovx-l40s num_gpu=8 num_cpu=64 memory=256
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L1ring2 seed=73 platform=ovx-l40s num_gpu=8 num_cpu=64 memory=256
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L1ring2 seed=74 platform=ovx-l40s num_gpu=8 num_cpu=64 memory=256
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L3ring1 seed=73 platform=ovx-l40 num_gpu=8 num_cpu=64 memory=256
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L3ring1 seed=74 platform=ovx-l40 num_gpu=8 num_cpu=64 memory=256
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2ring1 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2ring1 seed=74 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L3face seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L3face seed=74 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=heads12 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=heads12 seed=74 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=base seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=base seed=74 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=scaled seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=scaled seed=74 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=nopenalty seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=nopenalty seed=74 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=no_head seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=no_head seed=74 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2face seed=73 platform=ovx-l40 num_gpu=2 num_cpu=16 memory=64
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2face seed=74 platform=ovx-l40 num_gpu=2 num_cpu=16 memory=64
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=edge48 seed=73 platform=ovx-l40 num_gpu=2 num_cpu=16 memory=64
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=edge48 seed=74 platform=ovx-l40 num_gpu=2 num_cpu=16 memory=64
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L1face seed=73 platform=ovx-l40 num_gpu=2 num_cpu=16 memory=64
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L1face seed=74 platform=ovx-l40 num_gpu=2 num_cpu=16 memory=64

Pools are separate; a job waits in its pool if the pool is full. The L40S pool has 10 free GPUs of quota, so only
one 8-GPU two-ring job fits there at a time; submit the other three two-ring jobs to the L40 pools with
`platform=ovx-l40`. Spread the rest over `isaac-lab-l40-06` (79 free) and `isaac-lab-l40-07` (52 free) if the client
takes a pool option; if a job waits more than 15 minutes while another pool has room, cancel and resubmit there.
Record every job id, arm, seed, GPU count, pool and state in the status file.

## Step 4. Watch the wave

Every 30 minutes, list the jobs' states. A job that failed before training started: read its log, fix the cause
if it is in `experiments/lido/osmo/`, resubmit. A job that failed during training: resubmit the same command; the run
script resumes from its last checkpoint when the shared file system holds the run directory, else it restarts. Note
each event in the status file.

## Step 5. Second pass

If some jobs could not start for lack of GPUs, resubmit them as GPUs free up, keeping their GPU count.

## Step 7. Migrate the four DGXC runs to the cluster (Anka, 2026-10-09 20:50 UTC)

The four 1-GPU runs of `ankac-dgxc-4gpu` (base, L2ring1, L1face, no_head, all seed 73) were stopped at their last
checkpoints so that machine's GPUs go back to development and testing. Their checkpoints and records are on the
`assets` branch under `migrate/<arm>_s73/`. Resume each on the cluster with 4 GPUs; the job fetches the files itself
when `migrate=1` is set and continues from the saved epoch:

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=base seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 migrate=1
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2ring1 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 migrate=1
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L1face seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 migrate=1
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=no_head seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 migrate=1

These four report to the same branches `osmo/<arm>_s73` as the cluster's own seed-73 runs of the same arms. To keep
them apart, the migrated runs are the ones whose `progress.json` shows 10 or more completed epochs right after the
start; the coordinator separates them on the campaign page. Record their job ids in the Jobs table with the note
"migrated from dgxc-4gpu". If a migrated job restarts (no shared disk), it fetches the migration files again and
loses only the epochs it trained on the cluster.

## Step 8. Resubmit the four migrated runs on the fixed template (2026-10-09 21:00 UTC)

The template of step 7 made a migrated run report to the same branch as the cluster's own run of that arm, so the
two overwrote each other every 15 minutes. Fixed in the template: a job with `migrate=1` now reports to
`osmo/<arm>_s<seed>-migrated`. Pull, cancel the four migrated jobs of step 7 (`lido-train-*-s73-2`), and submit the
same four commands again. They fetch the migration files again and lose only the minutes since 20:52 UTC. Record the
new ids with the note "migrated from dgxc-4gpu, branch -migrated".

## Step 6. Report

When both waves are done, write the final table of job ids and states in the status file and tell Anka. The
coordinator picks up every job's results from the repository branches `osmo/<arm>_s<seed>` and shows them at
https://ankachen.com/artifacts/lido-ablation-20261009/index.html .

## If something is unclear

Write the question into the status file and tell Anka; do not guess at config changes.
