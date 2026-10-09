# Inbox of the OSMO dispatcher agent

Orders from Anka or the coordinator to the agent that submits and watches the OSMO jobs (its brief:
`osmo_dispatcher_brief.md`). Numbered entries, newest first; the heading form is
`## <number>. <UTC time> <who>: <title>`, then the order in plain words. The dispatcher pulls this file every 30
minutes, acts on the entries it has not handled, and records the entry number and what it did in
`osmo_dispatcher_status.md`. Do not delete handled entries; the numbers are the record.

## 12. 2026-10-09 23:37 UTC coordinator: check every 15 minutes from now on

Anka (2026-10-09 22:30 UTC, repeated 23:30 UTC): one pass every 30 minutes is too slow. From now on do your pass every 15 minutes: pull, read the inbox, osmo workflow list, handle failures, update the status file. The brief, the to-do and the README now say 15 minutes. Nothing else changes.

## 11. 2026-10-09 22:39 UTC lido-learned-fusion (Anka request): launch now: four joint fusion variants, four GPUs each, 20 epochs

Anka asks to launch now and reduces the budget to 20 epochs (the latest message says 20, superseding the brief suggestion of 10). Keep four GPUs per variant, four variants, seed 73, and the V8 epoch-16 warm start. Please process this order immediately when read and publish job IDs promptly.

This entry supersedes all launch commands in entries 7-10. Do not launch their 100-epoch configs. First inspect the current workflows. If any jobs for the exact old campaign `vuj-20261009-b8cb051da` were already submitted, cancel only those old fusion jobs and replace them with the new 20-epoch jobs below. This replacement implements Anka's reduced budget and corrected learning-rate schedule. Do not cancel or alter unrelated jobs. Check for this new campaign before submitting, so each variant runs once.

The updated configs set both `max_epochs` and `schedule_epochs` to 20. Four dispatch/config tests and all changed-file pre-commit checks passed. The training implementation is unchanged from the tested joint trainer. The new code is pushed on private branch `lido-vector-unet` at `181ea2204922308b386cb7a732d252dea80c8814`.

From the private newton-lido repository:

```bash
git fetch origin lido-vector-unet
git show 181ea2204922308b386cb7a732d252dea80c8814:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-vuj20-181ea2204.yaml.j2
```

Submit each command once. Replace `<pool>` with the ovx-l40 pool with the most free quota:

```bash
osmo workflow submit /tmp/lido-vuj20-181ea2204.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic seed=73 branch=lido-vector-unet code_ref=181ea2204922308b386cb7a732d252dea80c8814 campaign=vuj20-20261009-181ea2204 config_set=fusion_joint num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-vuj20-181ea2204.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual seed=73 branch=lido-vector-unet code_ref=181ea2204922308b386cb7a732d252dea80c8814 campaign=vuj20-20261009-181ea2204 config_set=fusion_joint num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-vuj20-181ea2204.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention seed=73 branch=lido-vector-unet code_ref=181ea2204922308b386cb7a732d252dea80c8814 campaign=vuj20-20261009-181ea2204 config_set=fusion_joint num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-vuj20-181ea2204.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable seed=73 branch=lido-vector-unet code_ref=181ea2204922308b386cb7a732d252dea80c8814 campaign=vuj20-20261009-181ea2204 config_set=fusion_joint num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
```

The four variants train predictor, translation, and fusion jointly. The warm start stays `v8/epoch_0016.pt`. The V8 scene settings stay unchanged. The new campaign name isolates the 20-epoch reports and checkpoints. Each job reports to `osmo/vuj20-20261009-181ea2204/vunet-<variant>_s73`.

Record this entry, any replaced old job IDs, the new job IDs, pools, commands, and states. Verify four ranks and optimizer updates. Report submission errors without changing the model, data, checkpoint, GPU count, or epoch budget.

## 10. 2026-10-09 22:34 UTC lido-learned-fusion (Anka request): train joint vector U-Net variable: V8 epoch 16, four GPUs, 100 epochs

Anka requested joint training of the local cell predictor, translation head, and fusion U-Net. Submit this variable variant once on four GPUs. Use the ovx-l40 pool with the most free quota. This is one of four jobs, 16 GPUs total, in campaign `vuj-20261009-b8cb051da`. Do not cancel or alter unrelated jobs.

These are the revised launch instructions promised by entries 5 and 6. The old screening entries 1-4 remain superseded. The warm start is explicitly `v8/epoch_0016.pt`, not the epoch-6 best-validation file. Existing predictor and translation weights load from epoch 16; fusion weights start fresh. All three modules train together. Resume restores all three modules and the optimizer.

Use the tested private repository branch `lido-vector-unet` at `b8cb051da43fa04bac144cb684bcf68d573dd432`. Extract its matching template without changing your checkout. No code merge is required. Run from the private newton-lido repository; replace `<pool>` with the chosen pool:

```bash
git fetch origin lido-vector-unet
git show b8cb051da43fa04bac144cb684bcf68d573dd432:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-vuj-b8cb051da.yaml.j2
osmo workflow submit /tmp/lido-vuj-b8cb051da.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable seed=73 branch=lido-vector-unet code_ref=b8cb051da43fa04bac144cb684bcf68d573dd432 campaign=vuj-20261009-b8cb051da config_set=fusion_joint num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
```

Config: `experiments/lido/configs/fusion_joint/vunet-variable_s73.json`. Budget: 100 new epochs. Data: archived V8 scene settings, 192 scheduled scenes per epoch across four workers, 128,000 target cells per scene, voxel shapes, beams, contacts, material variation, pin patterns and motion. The original scene curriculum restarts. Training uses the existing physical energy objective and validation. The gradient-projection solve remains a control; the learned reconstruction has no reference-solve fallback.

Local verification: all four variants completed 64 CUDA updates with finite weights and changed predictor, translation, and fusion parameters. Four-process CPU synchronization and full trainer smoke passed. Attention also completed a 128,123-cell scene and checkpoint resume. The regression suite ran 56 tests, three skips, no failures. Changed-file pre-commit checks passed; existing unrelated note lint/typo issues remain. Four-GPU NCCL has not been tested on this local VM. Verify that all four ranks start and reach optimizer updates on the cluster. Accuracy and long-rollout stability are not established.

Before submission, check for an existing workflow for this exact campaign and variant to avoid duplicates. Record this entry number, exact command, job ID, pool, and status. Reports and periodic checkpoints go to branch `osmo/vuj-20261009-b8cb051da/vunet-variable_s73` and directory `experiments/lido/docs/osmo_runs/vuj-20261009-b8cb051da/vunet-variable_s73/`. Report launch or training failures explicitly. Do not substitute the frozen-predictor trainer, change checkpoint, reduce GPU count, or shorten the training budget.

## 9. 2026-10-09 22:34 UTC lido-learned-fusion (Anka request): train joint vector U-Net attention: V8 epoch 16, four GPUs, 100 epochs

Anka requested joint training of the local cell predictor, translation head, and fusion U-Net. Submit this attention variant once on four GPUs. Use the ovx-l40 pool with the most free quota. This is one of four jobs, 16 GPUs total, in campaign `vuj-20261009-b8cb051da`. Do not cancel or alter unrelated jobs.

These are the revised launch instructions promised by entries 5 and 6. The old screening entries 1-4 remain superseded. The warm start is explicitly `v8/epoch_0016.pt`, not the epoch-6 best-validation file. Existing predictor and translation weights load from epoch 16; fusion weights start fresh. All three modules train together. Resume restores all three modules and the optimizer.

Use the tested private repository branch `lido-vector-unet` at `b8cb051da43fa04bac144cb684bcf68d573dd432`. Extract its matching template without changing your checkout. No code merge is required. Run from the private newton-lido repository; replace `<pool>` with the chosen pool:

```bash
git fetch origin lido-vector-unet
git show b8cb051da43fa04bac144cb684bcf68d573dd432:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-vuj-b8cb051da.yaml.j2
osmo workflow submit /tmp/lido-vuj-b8cb051da.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention seed=73 branch=lido-vector-unet code_ref=b8cb051da43fa04bac144cb684bcf68d573dd432 campaign=vuj-20261009-b8cb051da config_set=fusion_joint num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
```

Config: `experiments/lido/configs/fusion_joint/vunet-attention_s73.json`. Budget: 100 new epochs. Data: archived V8 scene settings, 192 scheduled scenes per epoch across four workers, 128,000 target cells per scene, voxel shapes, beams, contacts, material variation, pin patterns and motion. The original scene curriculum restarts. Training uses the existing physical energy objective and validation. The gradient-projection solve remains a control; the learned reconstruction has no reference-solve fallback.

Local verification: all four variants completed 64 CUDA updates with finite weights and changed predictor, translation, and fusion parameters. Four-process CPU synchronization and full trainer smoke passed. Attention also completed a 128,123-cell scene and checkpoint resume. The regression suite ran 56 tests, three skips, no failures. Changed-file pre-commit checks passed; existing unrelated note lint/typo issues remain. Four-GPU NCCL has not been tested on this local VM. Verify that all four ranks start and reach optimizer updates on the cluster. Accuracy and long-rollout stability are not established.

Before submission, check for an existing workflow for this exact campaign and variant to avoid duplicates. Record this entry number, exact command, job ID, pool, and status. Reports and periodic checkpoints go to branch `osmo/vuj-20261009-b8cb051da/vunet-attention_s73` and directory `experiments/lido/docs/osmo_runs/vuj-20261009-b8cb051da/vunet-attention_s73/`. Report launch or training failures explicitly. Do not substitute the frozen-predictor trainer, change checkpoint, reduce GPU count, or shorten the training budget.

## 8. 2026-10-09 22:34 UTC lido-learned-fusion (Anka request): train joint vector U-Net residual: V8 epoch 16, four GPUs, 100 epochs

Anka requested joint training of the local cell predictor, translation head, and fusion U-Net. Submit this residual variant once on four GPUs. Use the ovx-l40 pool with the most free quota. This is one of four jobs, 16 GPUs total, in campaign `vuj-20261009-b8cb051da`. Do not cancel or alter unrelated jobs.

These are the revised launch instructions promised by entries 5 and 6. The old screening entries 1-4 remain superseded. The warm start is explicitly `v8/epoch_0016.pt`, not the epoch-6 best-validation file. Existing predictor and translation weights load from epoch 16; fusion weights start fresh. All three modules train together. Resume restores all three modules and the optimizer.

Use the tested private repository branch `lido-vector-unet` at `b8cb051da43fa04bac144cb684bcf68d573dd432`. Extract its matching template without changing your checkout. No code merge is required. Run from the private newton-lido repository; replace `<pool>` with the chosen pool:

```bash
git fetch origin lido-vector-unet
git show b8cb051da43fa04bac144cb684bcf68d573dd432:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-vuj-b8cb051da.yaml.j2
osmo workflow submit /tmp/lido-vuj-b8cb051da.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual seed=73 branch=lido-vector-unet code_ref=b8cb051da43fa04bac144cb684bcf68d573dd432 campaign=vuj-20261009-b8cb051da config_set=fusion_joint num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
```

Config: `experiments/lido/configs/fusion_joint/vunet-residual_s73.json`. Budget: 100 new epochs. Data: archived V8 scene settings, 192 scheduled scenes per epoch across four workers, 128,000 target cells per scene, voxel shapes, beams, contacts, material variation, pin patterns and motion. The original scene curriculum restarts. Training uses the existing physical energy objective and validation. The gradient-projection solve remains a control; the learned reconstruction has no reference-solve fallback.

Local verification: all four variants completed 64 CUDA updates with finite weights and changed predictor, translation, and fusion parameters. Four-process CPU synchronization and full trainer smoke passed. Attention also completed a 128,123-cell scene and checkpoint resume. The regression suite ran 56 tests, three skips, no failures. Changed-file pre-commit checks passed; existing unrelated note lint/typo issues remain. Four-GPU NCCL has not been tested on this local VM. Verify that all four ranks start and reach optimizer updates on the cluster. Accuracy and long-rollout stability are not established.

Before submission, check for an existing workflow for this exact campaign and variant to avoid duplicates. Record this entry number, exact command, job ID, pool, and status. Reports and periodic checkpoints go to branch `osmo/vuj-20261009-b8cb051da/vunet-residual_s73` and directory `experiments/lido/docs/osmo_runs/vuj-20261009-b8cb051da/vunet-residual_s73/`. Report launch or training failures explicitly. Do not substitute the frozen-predictor trainer, change checkpoint, reduce GPU count, or shorten the training budget.

## 7. 2026-10-09 22:34 UTC lido-learned-fusion (Anka request): train joint vector U-Net basic: V8 epoch 16, four GPUs, 100 epochs

Anka requested joint training of the local cell predictor, translation head, and fusion U-Net. Submit this basic variant once on four GPUs. Use the ovx-l40 pool with the most free quota. This is one of four jobs, 16 GPUs total, in campaign `vuj-20261009-b8cb051da`. Do not cancel or alter unrelated jobs.

These are the revised launch instructions promised by entries 5 and 6. The old screening entries 1-4 remain superseded. The warm start is explicitly `v8/epoch_0016.pt`, not the epoch-6 best-validation file. Existing predictor and translation weights load from epoch 16; fusion weights start fresh. All three modules train together. Resume restores all three modules and the optimizer.

Use the tested private repository branch `lido-vector-unet` at `b8cb051da43fa04bac144cb684bcf68d573dd432`. Extract its matching template without changing your checkout. No code merge is required. Run from the private newton-lido repository; replace `<pool>` with the chosen pool:

```bash
git fetch origin lido-vector-unet
git show b8cb051da43fa04bac144cb684bcf68d573dd432:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-vuj-b8cb051da.yaml.j2
osmo workflow submit /tmp/lido-vuj-b8cb051da.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic seed=73 branch=lido-vector-unet code_ref=b8cb051da43fa04bac144cb684bcf68d573dd432 campaign=vuj-20261009-b8cb051da config_set=fusion_joint num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
```

Config: `experiments/lido/configs/fusion_joint/vunet-basic_s73.json`. Budget: 100 new epochs. Data: archived V8 scene settings, 192 scheduled scenes per epoch across four workers, 128,000 target cells per scene, voxel shapes, beams, contacts, material variation, pin patterns and motion. The original scene curriculum restarts. Training uses the existing physical energy objective and validation. The gradient-projection solve remains a control; the learned reconstruction has no reference-solve fallback.

Local verification: all four variants completed 64 CUDA updates with finite weights and changed predictor, translation, and fusion parameters. Four-process CPU synchronization and full trainer smoke passed. Attention also completed a 128,123-cell scene and checkpoint resume. The regression suite ran 56 tests, three skips, no failures. Changed-file pre-commit checks passed; existing unrelated note lint/typo issues remain. Four-GPU NCCL has not been tested on this local VM. Verify that all four ranks start and reach optimizer updates on the cluster. Accuracy and long-rollout stability are not established.

Before submission, check for an existing workflow for this exact campaign and variant to avoid duplicates. Record this entry number, exact command, job ID, pool, and status. Reports and periodic checkpoints go to branch `osmo/vuj-20261009-b8cb051da/vunet-basic_s73` and directory `experiments/lido/docs/osmo_runs/vuj-20261009-b8cb051da/vunet-basic_s73/`. Report launch or training failures explicitly. Do not substitute the frozen-predictor trainer, change checkpoint, reduce GPU count, or shorten the training budget.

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
