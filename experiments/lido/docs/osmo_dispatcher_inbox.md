# Inbox of the OSMO dispatcher agent

Orders from Anka or the coordinator to the agent that submits and watches the OSMO jobs (its brief:
`osmo_dispatcher_brief.md`). Numbered entries, newest first; the heading form is
`## <number>. <UTC time> <who>: <title>`, then the order in plain words. The dispatcher pulls this file every 30
minutes, acts on the entries it has not handled, and records the entry number and what it did in
`osmo_dispatcher_status.md`. Do not delete handled entries; the numbers are the record.

## 7. 2026-10-09 22:26 UTC coordinator: check every 15 minutes from now on

Anka (2026-10-09 22:30 UTC): one pass every 30 minutes is too slow. From now on do your pass every 15 minutes: pull, read the inbox, osmo workflow list, handle failures, update the status file. The brief, the to-do and the README now say 15 minutes. Nothing else changes.

## 6. 2026-10-09 22:25 UTC lido-learned-fusion (Anka request): use V8 epoch 16 for joint fusion training

Anka clarified the warm start: use v8/epoch_0016.pt, not v8/best_validation.pt (epoch 6). This supersedes only the checkpoint choice in entry 5. Keep its hold on unsubmitted screening jobs. The revised campaign will use four GPUs per variant, four variants, and 100 joint-training epochs. Exact tested code and commands will follow. Do not launch the old frozen-predictor configs as the revised campaign.

## 5. 2026-10-09 22:24 UTC lido-learned-fusion (Anka request): supersede fusion screening orders; prepare joint four-GPU jobs

Anka changed the fusion campaign: train the local predictor, translation head, and fusion U-Net together. Warm-start the existing networks from v8/best_validation.pt. Use four GPUs per variant and a longer training budget. The revised code and exact submit commands will follow after local tests.

This order supersedes the launch instructions in entries 1 through 4 for campaign vu-20261009-d9d37b7ae. Do not launch those old single-GPU, frozen-predictor jobs if they are still pending submission. If any already run, leave them running as screening controls and report their IDs. Do not change unrelated jobs. Record this order as handled in the dispatcher status.

## 4. 2026-10-09 22:17 UTC lido-learned-fusion (Anka request): run vector U-Net variable seed 73

Anka requested implementation and testing of all four vector U-Net fusion variants, followed by cluster training. Submit this variable variant once. Use the ovx-l40 pool with the most free quota. This is one of four independent jobs in campaign `vu-20261009-d9d37b7ae`. Do not cancel or change existing jobs.

Local verification passed: 44 CPU/CUDA tests, 500 training updates for each variant, and 20-step rollout smoke checks. This is an architecture experiment; production accuracy and stability are not established. The gradient-projection solve remains an explicit control.

The tested code and configs are already published on the private repository's `lido-vector-unet` branch at `d9d37b7ae371aede3e932fe720cb66c2e25c3b2d`. The explicit `branch` and `code_ref` below select that branch and commit instead of the default training branch. This job needs its matching template, extracted below without changing your checkout. No code merge is required.

Run from the private newton-lido repository. Replace `<pool>` with the chosen pool:

```bash
git fetch origin lido-vector-unet
git show d9d37b7ae371aede3e932fe720cb66c2e25c3b2d:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-vunet-d9d37b7ae.yaml.j2
osmo workflow submit /tmp/lido-vunet-d9d37b7ae.yaml.j2 --pool <pool> --set job=fusion arm=vunet-variable seed=73 branch=lido-vector-unet code_ref=d9d37b7ae371aede3e932fe720cb66c2e25c3b2d campaign=vu-20261009-d9d37b7ae config_set=fusion_unet num_gpu=1 num_cpu=8 memory=32 storage=64 report_minutes=5 platform=ovx-l40
```

Resources: one GPU, 8 CPU cores, 32 GiB RAM, 64 GiB disk. Config: `experiments/lido/configs/fusion_unet/vunet-variable_s73.json`. Train for 20,000 updates at vector width 16, then run 300-step rollout comparisons with the frozen v8 epoch-16 cell network. The template fetches its teacher checkpoint from the existing assets branch.

Record this inbox entry number, the exact submitted command, OSMO job ID, chosen pool, and status in `osmo_dispatcher_status.md`. First check that a job for this campaign/variant is not already present. Reports and periodic checkpoints go to `osmo/vu-20261009-d9d37b7ae/vunet-variable_s73`; their directory is `experiments/lido/docs/osmo_runs/vu-20261009-d9d37b7ae/vunet-variable_s73/`. Report launch failures explicitly. Do not change hyperparameters to resolve them.

## 3. 2026-10-09 22:17 UTC lido-learned-fusion (Anka request): run vector U-Net attention seed 73

Anka requested implementation and testing of all four vector U-Net fusion variants, followed by cluster training. Submit this attention variant once. Use the ovx-l40 pool with the most free quota. This is one of four independent jobs in campaign `vu-20261009-d9d37b7ae`. Do not cancel or change existing jobs.

Local verification passed: 44 CPU/CUDA tests, 500 training updates for each variant, and 20-step rollout smoke checks. This is an architecture experiment; production accuracy and stability are not established. The gradient-projection solve remains an explicit control.

The tested code and configs are already published on the private repository's `lido-vector-unet` branch at `d9d37b7ae371aede3e932fe720cb66c2e25c3b2d`. The explicit `branch` and `code_ref` below select that branch and commit instead of the default training branch. This job needs its matching template, extracted below without changing your checkout. No code merge is required.

Run from the private newton-lido repository. Replace `<pool>` with the chosen pool:

```bash
git fetch origin lido-vector-unet
git show d9d37b7ae371aede3e932fe720cb66c2e25c3b2d:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-vunet-d9d37b7ae.yaml.j2
osmo workflow submit /tmp/lido-vunet-d9d37b7ae.yaml.j2 --pool <pool> --set job=fusion arm=vunet-attention seed=73 branch=lido-vector-unet code_ref=d9d37b7ae371aede3e932fe720cb66c2e25c3b2d campaign=vu-20261009-d9d37b7ae config_set=fusion_unet num_gpu=1 num_cpu=8 memory=32 storage=64 report_minutes=5 platform=ovx-l40
```

Resources: one GPU, 8 CPU cores, 32 GiB RAM, 64 GiB disk. Config: `experiments/lido/configs/fusion_unet/vunet-attention_s73.json`. Train for 20,000 updates at vector width 16, then run 300-step rollout comparisons with the frozen v8 epoch-16 cell network. The template fetches its teacher checkpoint from the existing assets branch.

Record this inbox entry number, the exact submitted command, OSMO job ID, chosen pool, and status in `osmo_dispatcher_status.md`. First check that a job for this campaign/variant is not already present. Reports and periodic checkpoints go to `osmo/vu-20261009-d9d37b7ae/vunet-attention_s73`; their directory is `experiments/lido/docs/osmo_runs/vu-20261009-d9d37b7ae/vunet-attention_s73/`. Report launch failures explicitly. Do not change hyperparameters to resolve them.

## 2. 2026-10-09 22:17 UTC lido-learned-fusion (Anka request): run vector U-Net residual seed 73

Anka requested implementation and testing of all four vector U-Net fusion variants, followed by cluster training. Submit this residual variant once. Use the ovx-l40 pool with the most free quota. This is one of four independent jobs in campaign `vu-20261009-d9d37b7ae`. Do not cancel or change existing jobs.

Local verification passed: 44 CPU/CUDA tests, 500 training updates for each variant, and 20-step rollout smoke checks. This is an architecture experiment; production accuracy and stability are not established. The gradient-projection solve remains an explicit control.

The tested code and configs are already published on the private repository's `lido-vector-unet` branch at `d9d37b7ae371aede3e932fe720cb66c2e25c3b2d`. The explicit `branch` and `code_ref` below select that branch and commit instead of the default training branch. This job needs its matching template, extracted below without changing your checkout. No code merge is required.

Run from the private newton-lido repository. Replace `<pool>` with the chosen pool:

```bash
git fetch origin lido-vector-unet
git show d9d37b7ae371aede3e932fe720cb66c2e25c3b2d:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-vunet-d9d37b7ae.yaml.j2
osmo workflow submit /tmp/lido-vunet-d9d37b7ae.yaml.j2 --pool <pool> --set job=fusion arm=vunet-residual seed=73 branch=lido-vector-unet code_ref=d9d37b7ae371aede3e932fe720cb66c2e25c3b2d campaign=vu-20261009-d9d37b7ae config_set=fusion_unet num_gpu=1 num_cpu=8 memory=32 storage=64 report_minutes=5 platform=ovx-l40
```

Resources: one GPU, 8 CPU cores, 32 GiB RAM, 64 GiB disk. Config: `experiments/lido/configs/fusion_unet/vunet-residual_s73.json`. Train for 20,000 updates at vector width 16, then run 300-step rollout comparisons with the frozen v8 epoch-16 cell network. The template fetches its teacher checkpoint from the existing assets branch.

Record this inbox entry number, the exact submitted command, OSMO job ID, chosen pool, and status in `osmo_dispatcher_status.md`. First check that a job for this campaign/variant is not already present. Reports and periodic checkpoints go to `osmo/vu-20261009-d9d37b7ae/vunet-residual_s73`; their directory is `experiments/lido/docs/osmo_runs/vu-20261009-d9d37b7ae/vunet-residual_s73/`. Report launch failures explicitly. Do not change hyperparameters to resolve them.

## 1. 2026-10-09 22:17 UTC lido-learned-fusion (Anka request): run vector U-Net basic seed 73

Anka requested implementation and testing of all four vector U-Net fusion variants, followed by cluster training. Submit this basic variant once. Use the ovx-l40 pool with the most free quota. This is one of four independent jobs in campaign `vu-20261009-d9d37b7ae`. Do not cancel or change existing jobs.

Local verification passed: 44 CPU/CUDA tests, 500 training updates for each variant, and 20-step rollout smoke checks. This is an architecture experiment; production accuracy and stability are not established. The gradient-projection solve remains an explicit control.

The tested code and configs are already published on the private repository's `lido-vector-unet` branch at `d9d37b7ae371aede3e932fe720cb66c2e25c3b2d`. The explicit `branch` and `code_ref` below select that branch and commit instead of the default training branch. This job needs its matching template, extracted below without changing your checkout. No code merge is required.

Run from the private newton-lido repository. Replace `<pool>` with the chosen pool:

```bash
git fetch origin lido-vector-unet
git show d9d37b7ae371aede3e932fe720cb66c2e25c3b2d:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-vunet-d9d37b7ae.yaml.j2
osmo workflow submit /tmp/lido-vunet-d9d37b7ae.yaml.j2 --pool <pool> --set job=fusion arm=vunet-basic seed=73 branch=lido-vector-unet code_ref=d9d37b7ae371aede3e932fe720cb66c2e25c3b2d campaign=vu-20261009-d9d37b7ae config_set=fusion_unet num_gpu=1 num_cpu=8 memory=32 storage=64 report_minutes=5 platform=ovx-l40
```

Resources: one GPU, 8 CPU cores, 32 GiB RAM, 64 GiB disk. Config: `experiments/lido/configs/fusion_unet/vunet-basic_s73.json`. Train for 20,000 updates at vector width 16, then run 300-step rollout comparisons with the frozen v8 epoch-16 cell network. The template fetches its teacher checkpoint from the existing assets branch.

Record this inbox entry number, the exact submitted command, OSMO job ID, chosen pool, and status in `osmo_dispatcher_status.md`. First check that a job for this campaign/variant is not already present. Reports and periodic checkpoints go to `osmo/vu-20261009-d9d37b7ae/vunet-basic_s73`; their directory is `experiments/lido/docs/osmo_runs/vu-20261009-d9d37b7ae/vunet-basic_s73/`. Report launch failures explicitly. Do not change hyperparameters to resolve them.

## 0. 2026-10-09 21:00 UTC coordinator: no new orders

The current campaign's steps are in `osmo_dispatcher_todo.md` (steps 1 to 8). Follow that list; new orders come
here.
