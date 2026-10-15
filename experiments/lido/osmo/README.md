# Running LIDO on OSMO: the cluster side of the project

OSMO is NVIDIA's batch system. It runs a job as a container on a GPU node of a pool and gives the job the GPUs,
CPU cores, memory and disk it asked for. For this project OSMO is the training cluster: one job is one training
run of one arm of the ablation plan (`../docs/ablation_plan_20261009.md`) at one seed, or one benchmark job. The
nodes have no shared file system, so a job owns nothing beyond its lifetime; everything a run produces comes back
through branches of the private repository.

The scheme is deliberately simple: the `osmo` client's own commands, one job template, three short scripts, and
a dispatcher agent that records what it did in a status file. This directory holds it:

| File | What it is |
|---|---|
| `lido.yaml.j2` | the job template: resources, environment, credential and the run script of one job |
| `submit_wave.sh` | prints or runs the submit commands of a wave in first-fit order (section 3) |
| `fetch_reports.sh` | copies every job's report branch into a local run directory, for the campaign board and the benchmark (section 4) |
| `migrate_push.sh` | pushes a local run's checkpoint and records to the `assets` branch so a job can continue it (section 6) |
| `order.sh` | writes an order for the dispatcher into the inbox, numbered and newest first, and pushes it (section 9) |
| `../docs/osmo_dispatcher_brief.md` | the standing brief of the dispatcher agent (section 7) |
| `../docs/osmo_dispatcher_todo.md` | the steps and exact commands of the current campaign |
| `../docs/osmo_dispatcher_status.md` | the dispatcher's record: what it did, job ids, the Jobs table |
| `../docs/osmo_dispatcher_inbox.md` | orders from Anka or the coordinator to the dispatcher |

The development VMs (`ankac-dgxc-*`) have no `osmo` client and cannot reach the cluster. Submitting and watching
happens on a machine inside the NVIDIA network: Anka's laptop (WSL) on 2026-10-09, her on-premises instance
`ankac-eogl0x` since 20:40 UTC that day.

## 1. One-time setup

Do this once per machine that submits jobs. Anka has to be present for steps 2 and 3 (single sign-on).

1. Install the client: `curl -fsSL https://us-west-2-aws.osmo.nvidia.com/cli/install.sh | bash` (client 6.3.1 on
   2026-10-09; the script is internal and needs `sudo`).
2. Log in: `osmo login --method code https://us-west-2-aws.osmo.nvidia.com`. The client prints a device code and
   a link; Anka approves the code in her browser.
3. Check the pools: `osmo pool list`. Anka's quota is in `isaac-lab-l40-06` and `isaac-lab-l40-07` (platform
   `ovx-l40`) and `isaac-lab-l40s-03` (platform `ovx-l40s`). The first number pair of a row is GPUs used and the
   quota limit. The client has no default pool, so every submission names its pool.
4. Store the jobs' deploy key as the OSMO credential `lido_deploy_key`. The jobs clone the private repository with
   this key and push their reports with it. The value is one line of base64 text, from the repository's `assets`
   branch (`git fetch origin assets && git show origin/assets:osmo/deploy_key.b64 > key.b64`) or from the VM
   (`base64 -w0 ~/.config/lido/osmo_deploy_key`). Then
   `osmo credential set lido_deploy_key --type GENERIC --payload-file key_b64=key.b64`. The template's
   `credentials` block maps payload key `key_b64` into the environment variable `LIDO_DEPLOY_KEY_B64`; the key
   never appears in the template or the repository.
5. Clone the repository on that machine:
   `git clone -b ankac/learned-instrinic-solver https://github.com/AnkaChan/newton-lido.git` and run every command
   from its root. On Windows git, turn `autocrlf` off for this checkout: the shell scripts do not tolerate CRLF
   line endings.

## 2. The job template `lido.yaml.j2`

OSMO reads a workflow file; ours is a Jinja template (the `.j2` suffix keeps the YAML checker off it), adapted on
2026-10-09 from Octi Zhang's Isaac Lab workflow.
`osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set k=v ...` renders it with these values
(`default-values` at the end of the file):

| Variable | Default | Meaning |
|---|---|---|
| `job` | `train` | `train` (one arm at one seed) or `bench` (the benchmark on the checkpoints of the assets branch) |
| `arm`, `seed` | `base`, `73` | the run; the config is `experiments/lido/configs/<config_set>/<arm>_s<seed>.json` |
| `num_gpu` | `8` | GPUs of one node; one training process per GPU |
| `num_cpu`, `memory` | `64`, `256` | cores and GiB; the rule is 8 cores and 32 GiB per GPU |
| `storage` | `0` = 64 GiB per GPU | node disk in GiB; OSMO gives a job only its GPU share of the node |
| `platform` | `ovx-l40` | the pool's GPU type: `ovx-l40`, `ovx-l40s` or `dgx-h100` |
| `image` | `nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04` | any image with the CUDA 12.8 user space works; the job installs git, curl, ssh and a compiler when they are missing |
| `repo`, `branch` | the private repository, `ankac/learned-instrinic-solver` | what the job clones |
| `config_set` | `ablation_8gpu` | the config directory: the 24-hour regime plus `continue_failed_jobs` and 16 spare scenes |
| `args` | empty | extra trainer or benchmark arguments, appended to the command line |
| `migrate` | empty | `1`: continue a run migrated from another machine (section 6) |
| `tag` | empty | a suffix for a repeat of an arm: `-<tag>` on the job name and the report branch (second wave: `60ep`) |
| `report_minutes` | `15` | minutes between report pushes |
| `keep_epochs` | every 20th epoch (`"20 40 60 ... 400"`) | epoch checkpoints pushed as they appear, e.g. `"60 100"` (`epoch_0060.pt`, `epoch_0100.pt`), so one long run is benchmarked at several epochs; `fetch_reports.sh --checkpoints` fetches them. Never `"all"`: that filled the repository on 2026-10-15 (`docs/repository_content_rules.md`) |
| `cache_user`, `master_port` | `ankac`, `29500` | the shared file system path (`/mnt/amlfs-*/home/<user>`, not mounted on the L40 nodes) and the port of the training processes |

The workflow name is `lido-<job>-<arm>-s<seed>`; OSMO appends `-<n>` and that is the job id
(`lido-train-L2face-s73-3`: the third submission of that name). The overview page of a job is
`https://us-west-2-aws.osmo.nvidia.com/workflows/<job id>`.

What the run script does, in order:

1. Installs the missing tools, writes the deploy key, clones the repository at `branch` (on the shared file
   system when one is mounted, else on the container disk under `/workspace/lido`).
2. Builds the Python environment from the lock file: `uv sync --locked --extra dev --extra torch-cu12` plus
   `nvmath-python[cu12]`, the environment of the DGXC VMs. About one minute.
3. With `migrate=1` and no checkpoint yet: fetches `migrate/<arm>_s<seed>/` from the `assets` branch into the run
   directory.
4. Trains with `torch.distributed.run` on `num_gpu` processes into `runs/<arm>_s<seed>/`, resuming from
   `checkpoints/latest.pt` when it exists (`job=bench` runs `experiments.lido.bench` instead).
5. Every `report_minutes`, and once more at the end, copies the run's report files (`progress.json`,
   `report.json`, `epochs.csv`, `config.json`, `failure.json`, the last 200 log lines as `train_tail.log`) into
   `experiments/lido/docs/osmo_runs/<run>/` and force-pushes them to the branch `osmo/<run>`. The final push adds
   `latest.pt` and `best_validation.pt`.

## 3. Submitting and watching

GPUs per job follow Anka's first-fit rule of 2026-10-09: nodes with 8 free GPUs are scarce, so the most expensive
arms get 8, the middle ones 4, the cheap ones 2, with 8 CPU cores and 32 GiB per GPU, submitted largest first.
`submit_wave.sh` holds the table and prints the commands; with `--go` it runs them (one seed, 73, by default):

    bash experiments/lido/osmo/submit_wave.sh ovx-l40 ovx-l40s           # print the 13 commands
    bash experiments/lido/osmo/submit_wave.sh ovx-l40 ovx-l40s --go      # run them

A repeat of the arms with other settings is a second wave: give the script the config directory, a tag and, when
they differ, the order and the GPU counts through environment variables (header of `submit_wave.sh`). The tag goes
to the job as `tag=<tag>`, which appends `-<tag>` to the job name and to the report branch, so the second wave never
overwrites the first (the 60-epoch wave of 2026-10-10 uses `tag=60ep`, branches `osmo/<arm>_s73-60ep`):

    LIDO_CONFIG_SET=ablation_60ep LIDO_TAG=60ep LIDO_ORDER="base no_translation ..." LIDO_GPUS="L1ring2=8 L2ring2=8" bash experiments/lido/osmo/submit_wave.sh ovx-l40 ovx-l40

One job by hand, for example a 2-GPU run of the L2face arm with the pool named:

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool isaac-lab-l40-06 --set arm=L2face seed=73 platform=ovx-l40 num_gpu=2 num_cpu=16 memory=64

Watching is `osmo workflow list` (states seen so far: `PENDING`, `RUNNING`, `FAILED`, `FAILED_CANCELED`),
`osmo workflow logs <job id>` (streams while the job runs, so read it with a timeout) and
`osmo workflow cancel <job id>`. The dispatcher agent does this every 15-minutes and writes job ids, states and
pool usage into `../docs/osmo_dispatcher_status.md`; that file is the record of the campaign. A pool is
separate from the others: a job waits in a full pool even when another pool has room, so a job that waits more
than 15 minutes is cancelled and submitted to the other pool of its platform.

## 4. Where the results live: the report branches

| What | Where | Written by |
|---|---|---|
| a job's reports (`progress.json`, `report.json`, `epochs.csv`, `config.json`, `failure.json`, `train_tail.log`) | branch `osmo/<arm>_s<seed>`, directory `experiments/lido/docs/osmo_runs/<arm>_s<seed>/` | the job, every 15 minutes |
| a job's final checkpoints (`latest.pt`, `best_validation.pt`) | the same directory, final push only | the job |
| a migrated run's reports | branch `osmo/<arm>_s<seed>-migrated`, same layout | the job (`migrate=1`) |
| a migrated run's input files (`latest.pt`, `report.json`, `progress.json`, `epochs.csv`, `config_<label>.json`) | branch `assets`, directory `migrate/<arm>_s<seed>/` | `migrate_push.sh` |
| the benchmark's driver checkpoints | branch `assets`, directory `v8/` | by hand |
| the jobs' deploy key (base64) | branch `assets`, file `osmo/deploy_key.b64` | by hand |
| local copies of the reports | `<out-dir>/<run>/` | `fetch_reports.sh <out-dir>` (`--checkpoints` adds the final checkpoints) |

Conventions: a report branch holds one run and is force-pushed, so its history is only the latest report; never
commit anything else to an `osmo/*` branch. A resubmitted job reports to the same branch as the job it replaces, so
the branch always shows the newest state of the run. The `assets` branch is the only branch with large binary
files (checkpoints) and is never merged into the code branch. Removing a run from the campaign means deleting its
branch (`git push <remote> --delete osmo/<run>`), as was done for seed 74 on 2026-10-09.

The campaign board (`experiments/lido/campaign_board.py`) shows the fetched runs: run `fetch_reports.sh` into a
directory and pass `--runs-dir <that directory> --runs-label OSMO`; every run directory with a `progress.json`
becomes a row named `<run> (OSMO)` unless the spec names it already. The campaign's loop
(`generated/ablation_20261009/board_loop.sh`) does both every 10 minutes.

## 5. Resubmits, and why a restarted job starts over

The L40 nodes of the pools mount no shared file system (checked 2026-10-09: the run root is the container disk
`/workspace/lido`). When a job dies, its run directory dies with it. The run script resumes from
`checkpoints/latest.pt` only when that file exists on its disk, which it never does for a fresh container. So a
resubmitted job starts the run from epoch 0, and the report branch is overwritten with the new run's reports.
Resubmit a failed job with its original command once; a run that fails twice during training has a cause in the
code or the config, and that does not get better by resubmission. Cancel a job only when you mean to lose its
progress; moving a job to another pool is cheap only while it is still waiting.

If a pool ever mounts `/mnt/amlfs-*/home/<cache_user>`, the script uses it, and a restarted job resumes from its
checkpoint by itself.

## 6. Migrating a run from another machine

A run that trains on a DGXC VM or on the Colossus workstation can continue on the cluster with more GPUs. Stop the
local run first, so the checkpoint is the last one. On the machine that holds the run:

    bash experiments/lido/osmo/migrate_push.sh generated/ablation_20261009/base_s73                    # run name = directory name
    bash experiments/lido/osmo/migrate_push.sh generated/ablation_20261009/newton_s73 no_head_s73      # the arm was renamed

This pushes `checkpoints/latest.pt`, `report.json`, `progress.json`, `epochs.csv` and `config.json` (stored as
`config_dgxc_1gpu.json`; the third argument changes the label) to the `assets` branch under `migrate/<run>/`.
Then the dispatcher submits the run with `migrate=1`, for example with 4 GPUs:

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool isaac-lab-l40-06 --set arm=base seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 migrate=1

The job fetches the files, resumes from the saved epoch, and reports to `osmo/<run>-migrated`, so it never
overwrites the cluster's own run of the same arm and seed. If a migrated job restarts (section 5), it fetches the
migration files again and loses only the epochs it trained on the cluster. The optimizer path of a continued run
differs from a run trained with one GPU count throughout; the benchmark table records the GPU count of every run.

## 7. The dispatcher agent

Nobody on the development VMs can reach OSMO, so an agent on a machine inside the NVIDIA network submits and
watches the jobs. Its standing brief is `../docs/osmo_dispatcher_brief.md`; in short, it

- follows the steps and exact commands of `../docs/osmo_dispatcher_todo.md` and the orders of
  `../docs/osmo_dispatcher_inbox.md`;
- checks `osmo workflow list` every 15-minutes, resubmits a failed job once with its original command, reads the
  log of a failed job and fixes causes that lie in `experiments/lido/osmo/`;
- records every job id, state and pool usage in `../docs/osmo_dispatcher_status.md` and pushes it;
- never changes a config under `experiments/lido/configs/`, never commits anything but its status file and
  template fixes, and never prints a credential.

The coordinator on `ankac-dgxc-4gpu` fetches the report branches, builds the campaign board, and runs the
benchmark on the collected checkpoints; it needs nothing from the dispatcher beyond the pushed files.

## 9. Ordering a job from the development VM

Nobody on this machine can call `osmo`. To start, cancel or move a job, write an order for the dispatcher into
`../docs/osmo_dispatcher_inbox.md` and push it; the dispatcher reads the inbox at every 15-minute pass, runs the
order, and records the job id in `../docs/osmo_dispatcher_status.md`. `order.sh` writes the entry in the right
form (the next number, the UTC time, the author, the title, the body) at the top of the file, and with `--push`
commits and pushes it:

    bash experiments/lido/osmo/order.sh "run L3face seed 73 with 4 GPUs" \
      "Submit this in the L40 pool with the most free GPUs (osmo pool list), then record the job id here:

        osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L3face seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128" --push

An order holds the exact command, so the dispatcher runs it as given and never has to guess. The pieces of a
training command:

| Piece | Rule |
|---|---|
| `arm=<arm> seed=<seed>` | the config `experiments/lido/configs/<config_set>/<arm>_s<seed>.json` must be on the branch `ankac/learned-instrinic-solver` of the private repository before the order: the job clones that branch |
| `config_set=<set>` | only when the config is not in `ablation_8gpu/`; the job's run is named `<arm>_s<seed>` whatever the set |
| `num_gpu=<g> num_cpu=<8g> memory=<32g>` | 8 cores and 32 GiB per GPU; 8 GPUs only for the most expensive arms (nodes with 8 free GPUs are scarce) |
| `platform=ovx-l40` or `ovx-l40s` | the GPU type of the pool; `--pool <pool>` is the pool of that platform with the most free GPUs, so write "<pool>" and let the dispatcher pick, or name it |
| `migrate=1` | only for a run whose files `migrate_push.sh` put on the `assets` branch (section 6) |
| `job=bench args="..."` | a benchmark job instead of training |

Other orders: "cancel <job id>", "move <job id> to <pool>" (cancel and resubmit the same command with the new
`--pool`), "resubmit <job id>" (the dispatcher takes the command from its status file). Write what you want in
plain words first, then the command. One order per entry; several entries are fine.

## 8. Facts learned on 2026-10-09

- A job may use only its GPU share of the node's disk (787 GiB, 127 cores, 989 GiB of memory, 8 GPUs); the
  template therefore defaults storage to 64 GiB per GPU.
- The base CUDA image has no git, curl, ssh or compiler; the script installs them with apt (one minute).
- Start-up to the first training line takes a few minutes: image pull about 1.5 minutes, apt about 1, `uv sync`
  about 1, then the scene generation.
- A migrated run reported to the cluster run's branch at first; the template now appends `-migrated`.
- At epoch 6 the 4-GPU arms of the 24-hour regime were on pace to finish in a few hours, not in 8 to 20.
- Not yet seen: the state words of a finished and of a queued job in `osmo workflow list`, and whether the client
  has a JSON output.

## 10. Benchmark jobs (2026-10-13)

A benchmark job scores trained networks on a state set with `experiments/lido/bench` (the reference-free mode of
2026-10-12: the force residual and the energy change on shared states, the rollouts with the failure criteria).
The pieces:

| Piece | What |
|---|---|
| `push_states.sh <set-dir> <name>` | puts a state set (manifest and `state_NNNN.pt`, not `raw/`) on the `assets` branch under `bench/<name>/`, in chunks of 40 files per push. The set of 2026-10-12 is `bench/states_20261012` (192 states, 2.4 GB). |
| `bench_job.sh` | runs inside the job: fetches the set and the checkpoints (`latest.pt`, `best_validation.pt` from the report branches `osmo/<run>`), scores with one process per GPU, merges, pushes the results (small JSON and the page, no checkpoints) to `osmo/bench-<name>`. |
| `fetch_bench.sh <name> <out-dir>` | fetches those results to the development VM; `uv run -m experiments.lido.bench report --out <out-dir> --publish-slug <slug>` then publishes the page from here. |

The order for the dispatcher (section 9) is one submit command with `job=bench`; `arm` and `seed` only name the job:

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set job=bench arm=bench seed=0 platform=ovx-l40 \
      num_gpu=8 num_cpu=64 memory=256 \
      args="--set states_20261012 --runs base_s73-loss base_s75-loss base_s76-loss --tiers A B --quick --name loss-20261013"

`--runs` takes report-branch names without the `osmo/` prefix; `--files latest.pt` restricts the checkpoints;
`--tiers A` skips the rollouts; `--quick` keeps the 8k-cell rollouts only. Cost on one L40: tier A about 7 minutes
per checkpoint (192 states, two passes), a quick tier B about 11 minutes per checkpoint. With 8 GPUs, 60 checkpoints
take about one hour. The job needs no shared file system: everything comes from and goes back to the repository.

## 11. Open-ended runs: constant learning rate, cooldown copies, a benchmark every 20 epochs (2026-10-13)

Anka's scheme, since 2026-10-13 the trainer's default path (`TrainConfig`: `lr_schedule` "constant", `max_epochs` 400 as a
formality, `checkpoint_interval` 20, `cooldown_epochs` 5, `cooldown_from_epoch` for a cooldown copy): the main run never
stops (she stops it), it saves a checkpoint every 20 epochs and the job pushes every one of them as it appears
(`keep_epochs`: every 20th epoch is the template's default since 2026-10-15; `all` filled the repository). Every 20 epochs two follow-up jobs give the
curve its points:

| Job | What |
|---|---|
| cooldown `tag=cool<N>` | a 4-GPU training job that starts from `epoch_<N>.pt` of the main run (`init_branch=osmo/<run> init_file=epoch_00N0.pt`) and lowers the rate from the constant rate to `lr_final` over the config's `cooldown_epochs` (5) epochs (`args="--override cooldown_from_epoch=N"`, the trainer's cooldown path; it ends at N + 5 by itself). Its `latest.pt` is the "cooled" network of epoch N. A checkpoint taken at the constant rate is noisy; the cooled one is that moment's true level (the WSD schedule: MiniCPM 2024, Hägele et al. 2024). |
| benchmark `name=<run>-e<N>` | scores the raw epoch-N network and the cooled one on `states_20261012` (section 10). |

`combo_followups.sh <pool>` prints the commands that are due, using the branches as the record (a cooldown is due when
`osmo/<run>-cool<N>` does not exist, a benchmark when the cooldown's `latest.pt` exists and `osmo/bench-<run>-e<N>`
does not), so the dispatcher runs it at every pass and submits what it prints:

    bash experiments/lido/osmo/combo_followups.sh <pool> | bash -x

Cost: the cooldown is 5 of every 20 epochs, about 25 percent on top of the main runs; a benchmark job is about 40
minutes including the environment build. The trainer's `--override KEY=VALUE` applies config changes after
`--config` (JSON values), which is how the cooldown jobs reuse the main run's config.

