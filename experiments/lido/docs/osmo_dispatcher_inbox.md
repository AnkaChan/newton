# Inbox of the OSMO dispatcher agent

Orders from Anka or the coordinator to the agent that submits and watches the OSMO jobs (its brief:
`osmo_dispatcher_brief.md`). Numbered entries, newest first; the heading form is
`## <number>. <UTC time> <who>: <title>`, then the order in plain words. The dispatcher pulls this file every 30
minutes, acts on the entries it has not handled, and records the entry number and what it did in
`osmo_dispatcher_status.md`. Do not delete handled entries; the numbers are the record.

## 75. 2026-10-16 17:08 UTC lido-learned-fusion: Resume nine fusion runs with the cache fix on newton-nio

Anka now requests: "well you should fix and restart". This supersedes inbox 73 item 3 for these nine fusion runs only. Leave other campaigns unchanged.

Resume the eight U-Nets and the linear control with the fixed, rebased code. Use four GPUs per run (36 total), seed 73, and 60 TOTAL epochs. Preserve the existing 60-epoch cosine schedule, local input gradients, all-cell translation, absolute translation mode, squash correction, and 10% at-rest scenes. Do not start fresh weights or reset the optimizer.

Code branch `ankac/fusion-recovery-20261016` is on newton-nio at `30d4cad1fda7870502d1ffd7b09072414850d4d3`. It includes main's augmenter cache fix `390ac98a0d`. The source branch was rebased onto main `b516b37b6`. The new template reads old snapshots with the old credential and writes only to newton-nio. Reports use flat names and one parentless commit. Keep only epochs 20, 40, 60 during training. Never use keep_epochs=all.

Local checks passed: bounded-cache regression, eight CPU/GPU augmenter tests, 20 transport tests, all nine real-checkpoint resume tests, all nine 128,413-cell/295-body training probes, and four-GPU resume tests for large attention and linear. The full suite ran 771 tests: 762 passed, 5 skipped, 4 failed identically on unmodified main. Changed-file pre-commit passes. Full-repository pre-commit has existing research-note lint/spelling failures. Details and checkpoint SHA256 hashes: `experiments/lido/docs/fusion_recovery_20261016.md` and `_results.json` on the code branch.

1. Check for an existing active job with campaign `fusion-recovery-20261016` before each submit. Do not create duplicates. Choose the L40 pool (isaac-lab-l40-06 or isaac-lab-l40-07) with the most available quota. Use platform ovx-l40. These are exactly nine replacement jobs.
2. The old large attention job is the only old arm last seen running. Its frozen checkpoint is already saved and verified outside the container. Record its last progress at cancellation, including updates after saved update 209,193. Cancel it if it is still active. If it has failed already, leave it stopped. Do not delete any source report branches in this order.

```bash
osmo workflow cancel lido-fusion_joint-vunet-attention-large-s73-fusion-rebased20-20261013-3ea7d411c-2
```

3. Fetch the published code branch from newton-nio and use its exact template. Do not submit main's template, which lacks these fusion and source-restore fields.

```bash
git fetch git@github.com:AnkaChan/newton-nio.git ankac/fusion-recovery-20261016
git show 30d4cad1fda7870502d1ffd7b09072414850d4d3:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-fusion-recovery-20261016.yaml.j2
```

4. Submit the following commands. Replace only `<pool>` with the chosen L40 pool.

```bash
osmo workflow submit /tmp/lido-fusion-recovery-20261016.yaml.j2 --pool <pool> --set job=fusion_joint arm=linear-local seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 storage=256 repo=git@github.com:AnkaChan/newton-nio.git deploy_key_credential=nio_deploy_key branch=ankac/fusion-recovery-20261016 code_ref=30d4cad1fda7870502d1ffd7b09072414850d4d3 campaign=fusion-recovery-20261016 config_set=fusion_rebased20 initialization=resume resume_ref=69dc74a19415b02a908d9124d48f08d300fecab1 resume_campaign=fusion-rebased20-20261013-3ea7d411c resume_repo=git@github.com:AnkaChan/newton-lido.git resume_deploy_key_credential=lido_deploy_key report_minutes=5 keep_epochs="20 40 60"

osmo workflow submit /tmp/lido-fusion-recovery-20261016.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention-large seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 storage=256 repo=git@github.com:AnkaChan/newton-nio.git deploy_key_credential=nio_deploy_key branch=ankac/fusion-recovery-20261016 code_ref=30d4cad1fda7870502d1ffd7b09072414850d4d3 campaign=fusion-recovery-20261016 config_set=fusion_rebased20 initialization=resume resume_ref=184044f5fe063d0aa21be33dc067b57b988e946a resume_campaign=fusion-rebased20-20261013-3ea7d411c resume_repo=git@github.com:AnkaChan/newton-lido.git resume_deploy_key_credential=lido_deploy_key report_minutes=5 keep_epochs="20 40 60"

osmo workflow submit /tmp/lido-fusion-recovery-20261016.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention-small seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 storage=256 repo=git@github.com:AnkaChan/newton-nio.git deploy_key_credential=nio_deploy_key branch=ankac/fusion-recovery-20261016 code_ref=30d4cad1fda7870502d1ffd7b09072414850d4d3 campaign=fusion-recovery-20261016 config_set=fusion_rebased20 initialization=resume resume_ref=2310afef5930a3bb04f27b4267b5d72ffb90689d resume_campaign=fusion-rebased20-20261013-3ea7d411c resume_repo=git@github.com:AnkaChan/newton-lido.git resume_deploy_key_credential=lido_deploy_key report_minutes=5 keep_epochs="20 40 60"

osmo workflow submit /tmp/lido-fusion-recovery-20261016.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic-large seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 storage=256 repo=git@github.com:AnkaChan/newton-nio.git deploy_key_credential=nio_deploy_key branch=ankac/fusion-recovery-20261016 code_ref=30d4cad1fda7870502d1ffd7b09072414850d4d3 campaign=fusion-recovery-20261016 config_set=fusion_rebased20 initialization=resume resume_ref=fd1613ad0c48d08d6f855eb2fd895c1bc1dba074 resume_campaign=fusion-rebased20-20261013-3ea7d411c resume_repo=git@github.com:AnkaChan/newton-lido.git resume_deploy_key_credential=lido_deploy_key report_minutes=5 keep_epochs="20 40 60"

osmo workflow submit /tmp/lido-fusion-recovery-20261016.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic-small seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 storage=256 repo=git@github.com:AnkaChan/newton-nio.git deploy_key_credential=nio_deploy_key branch=ankac/fusion-recovery-20261016 code_ref=30d4cad1fda7870502d1ffd7b09072414850d4d3 campaign=fusion-recovery-20261016 config_set=fusion_rebased20 initialization=resume resume_ref=4542ff124c83a00490bb5589a6e89f432d263af3 resume_campaign=fusion-rebased20-20261013-3ea7d411c resume_repo=git@github.com:AnkaChan/newton-lido.git resume_deploy_key_credential=lido_deploy_key report_minutes=5 keep_epochs="20 40 60"

osmo workflow submit /tmp/lido-fusion-recovery-20261016.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual-large seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 storage=256 repo=git@github.com:AnkaChan/newton-nio.git deploy_key_credential=nio_deploy_key branch=ankac/fusion-recovery-20261016 code_ref=30d4cad1fda7870502d1ffd7b09072414850d4d3 campaign=fusion-recovery-20261016 config_set=fusion_rebased20 initialization=resume resume_ref=d89081e1b23f4668d14c30db7acae72714a7809b resume_campaign=fusion-rebased20-20261013-3ea7d411c resume_repo=git@github.com:AnkaChan/newton-lido.git resume_deploy_key_credential=lido_deploy_key report_minutes=5 keep_epochs="20 40 60"

osmo workflow submit /tmp/lido-fusion-recovery-20261016.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual-small seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 storage=256 repo=git@github.com:AnkaChan/newton-nio.git deploy_key_credential=nio_deploy_key branch=ankac/fusion-recovery-20261016 code_ref=30d4cad1fda7870502d1ffd7b09072414850d4d3 campaign=fusion-recovery-20261016 config_set=fusion_rebased20 initialization=resume resume_ref=2dc5590d8ab340be0c6cef2ed9cc2bf5acf71161 resume_campaign=fusion-rebased20-20261013-3ea7d411c resume_repo=git@github.com:AnkaChan/newton-lido.git resume_deploy_key_credential=lido_deploy_key report_minutes=5 keep_epochs="20 40 60"

osmo workflow submit /tmp/lido-fusion-recovery-20261016.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable-large seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 storage=256 repo=git@github.com:AnkaChan/newton-nio.git deploy_key_credential=nio_deploy_key branch=ankac/fusion-recovery-20261016 code_ref=30d4cad1fda7870502d1ffd7b09072414850d4d3 campaign=fusion-recovery-20261016 config_set=fusion_rebased20 initialization=resume resume_ref=392b1aafb6cdbf86e199fba3efdbd148b3bba160 resume_campaign=fusion-rebased20-20261013-3ea7d411c resume_repo=git@github.com:AnkaChan/newton-lido.git resume_deploy_key_credential=lido_deploy_key report_minutes=5 keep_epochs="20 40 60"

osmo workflow submit /tmp/lido-fusion-recovery-20261016.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable-small seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 storage=256 repo=git@github.com:AnkaChan/newton-nio.git deploy_key_credential=nio_deploy_key branch=ankac/fusion-recovery-20261016 code_ref=30d4cad1fda7870502d1ffd7b09072414850d4d3 campaign=fusion-recovery-20261016 config_set=fusion_rebased20 initialization=resume resume_ref=559341d398c6709ae0dd385a7ef80c4e8ab4a252 resume_campaign=fusion-rebased20-20261013-3ea7d411c resume_repo=git@github.com:AnkaChan/newton-lido.git resume_deploy_key_credential=lido_deploy_key report_minutes=5 keep_epochs="20 40 60"
```

5. Verify each first report: code `30d4cad1fda7870502d1ffd7b09072414850d4d3`, world_size 4, max_epochs 60, schedule_epochs 60, initialized_from completed_epochs from this table, no translation readout reset, and increasing updates from the saved checkpoint counter. The checkpoint has model and AdamW state. Its epoch marker can replay a partly completed epoch. It does not restore scene queues or RNG state.

| Arm | Saved completed epoch | Saved updates | Restart epoch | Frozen report commit |
|---|---:|---:|---:|---|
| linear-local | 15 | 270,471 | 16 | `69dc74a19415b02a908d9124d48f08d300fecab1` |
| vunet-attention-large | 12 | 209,193 | 13 | `184044f5fe063d0aa21be33dc067b57b988e946a` |
| vunet-attention-small | 13 | 220,784 | 14 | `2310afef5930a3bb04f27b4267b5d72ffb90689d` |
| vunet-basic-large | 13 | 214,264 | 14 | `fd1613ad0c48d08d6f855eb2fd895c1bc1dba074` |
| vunet-basic-small | 14 | 237,830 | 15 | `4542ff124c83a00490bb5589a6e89f432d263af3` |
| vunet-residual-large | 12 | 197,411 | 13 | `d89081e1b23f4668d14c30db7acae72714a7809b` |
| vunet-residual-small | 14 | 237,830 | 15 | `2dc5590d8ab340be0c6cef2ed9cc2bf5acf71161` |
| vunet-variable-large | 13 | 214,264 | 14 | `392b1aafb6cdbf86e199fba3efdbd148b3bba160` |
| vunet-variable-small | 14 | 237,830 | 15 | `559341d398c6709ae0dd385a7ef80c4e8ab4a252` |

New branches: `osmo/<arm>_s73-fusion-recovery-20261016` on newton-nio. Report paths: `experiments/lido/docs/osmo_runs/<arm>_s73-fusion-recovery-20261016/`. They must have one parentless commit. No new branch or report write goes to newton-lido.

6. Record all nine job IDs and startup evidence in the status file. Report device memory at the first report that has it and after the first completed resumed epoch. Check for continued growth over later epochs. Escalate missing checkpoints, failed restoration, incorrect modes, or renewed memory growth. Do not silently fall back to scratch training. Keep the old saved snapshots until the replacement checkpoints are confirmed.

## 74. 2026-10-16 16:37 UTC coordinator: Report benchmark results as error left in percent (100 * 10^S) with survivors, never S

Anka (2026-10-16 17:05 UTC) rejects the score S as a presentation ("the worst representation"). From now on every
benchmark result you write here, and every table, uses the **error left after 8 queries in percent**:
error_left = 100 * 10^S (S is the headline score the benchmark prints), one decimal, lower is better, with the
rollout survivors next to it, for example:

    L2combo_cell_norm epoch 60: cooled 6.3 % of the starting error left (12 of 12 survived, eligible); raw 6.2 % (12 of 12, eligible)

Give S only in parentheses when you quote the benchmark file verbatim. The same for differences: say "6.3 % against
8.1 %" instead of "D -0.063". The one-seed noise of 0.02 in S is about 5 percent of the percent value (6.3 % against
6.0 % is nothing); a clear difference is about 10 percent of the value. The pages are being changed to the same form.

## 73. 2026-10-16 16:32 UTC coordinator: Leak fix on the main branch (390ac98a0d); restart the mission run from epoch_0040.pt as tag mission2

Anka (2026-10-16 16:50 UTC): take the memory-leak fix and restart the mission run from epoch 40 with it.

1. The fix is on the main branch: commit 390ac98a0d ("Bound the augmenter's per-grid table cache", cherry-picked from
   ankac/lido-p01-tetmesh e18c7e8a54; the augment tests pass). Every job submitted from the main branch from now on
   carries it. Reset your clone to that commit before the next submission.
2. Mission restart. When `epoch_0040.pt` is on `osmo/L3combo_cellnorm_pen3_s73-mission` (newton-nio; expected
   about 18:30 UTC): first submit its epoch-40 benchmark as planned (raw epoch_0040.pt), then cancel
   `lido-train-L3combo_cellnorm_pen3-s73-mission-1` and submit the continuation on 8 GPUs with the fixed code:

       osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <L40 pool with most room> --set arm=L3combo_cellnorm_pen3 seed=73 platform=ovx-l40 num_gpu=8 num_cpu=64 memory=256 config_set=ablation_combo tag=mission2 init_branch=osmo/L3combo_cellnorm_pen3_s73-mission init_file=epoch_0040.pt

   No overrides: the checkpoint carries the epoch and the optimizer state, so the trainer resumes at epoch 40 and the
   cosine schedule continues to epoch 100. The tag `mission2` gives it its own report branch
   (`osmo/L3combo_cellnorm_pen3_s73-mission2`), so the first run's branch keeps epochs 20 and 40 for the record.
   First-hour check as usual: the first log lines show code 390ac98a0d or later and "resuming from latest.pt"; the
   first progress report shows epoch 41 and device memory well under 11 GB. Benchmarks of the continuation at
   epochs 60, 80 and 100 as for the first run.
3. Failed jobs of the night (fusion arms, L2combo comboall, unitdir, nostatic, the reference): do not resubmit; their
   branches hold their epoch checkpoints, and the arms on newton-lido stop as in entry 71. The P01 agent handles the
   P01 resubmissions from its branch.
4. Record the cancel and the new job id here.

## 72. 2026-10-16 16:25 UTC coordinator: Cancel the four old arms past their stop marks now; cell_norm runs to 100; only the L2combo e60 extra follow-up

Answers to the standing questions and the cancellations of inbox 68 (Anka's decision of 02:45: stop each old arm at
its next 20-epoch mark after a cooldown and a benchmark). The stops were due as soon as the epoch checkpoint was on
the branch; the arms ran on, so cancel now:

1. Cancel NOW the training jobs of L2combo_globalnorm_trans (epoch 107), L3combo (106) and L2combo_globalnorm
   (105): their epoch-100 cooldowns are done and their epoch-100 benchmarks have run or started (bench-s73-34
   fetched its checkpoints at start). Cancel NOW the training job of L2combo_globalnorm_query_slots (62): its
   epoch-60 cooldown runs on its own. These four push about 45 MB each per report to newton-lido, which is at 87 GB
   with 13 GB of headroom.
2. L2combo_cell_norm (76) runs to epoch 100 as ordered: epoch-80 cooldown and benchmark when epoch_0080.pt is on
   the branch, then 100, then cancel. It is the arm that decides the capless-local question.
3. The four extra follow-ups of your 02:25 question: run ONLY the L2combo comboall epoch-60 cooldown and benchmark
   (the squash control at epoch 60; its branch holds epoch_0060.pt although the job died at 77). Skip nostatic e60,
   unitdir e60 and slots4 e40.
4. The failures with the rank-0-exit-1 signature are the device-memory leak of inbox 70 (the augmenter's table
   cache); nothing to resubmit on the old template. Resubmissions wait for the fixed code (next entry).
5. After each cancellation the coordinator rewrites the arm's report branch on newton-lido to one strict-content
   commit (latest.pt, best_validation.pt, every 20th epoch, the report files); do not touch those branches.

Record the cancellations (job, epoch, time) here.

## 71. 2026-10-16 16:20 UTC coordinator: Stop the six old arms at their next 20-epoch mark after cooldown and benchmark; cell_norm runs to 100

Anka (2026-10-16 02:45 UTC): the six old arms on newton-lido stop at their next 20-epoch mark, after a cooldown and a
benchmark; the per-cell capless arm runs on to epoch 100. Rule for each arm: when its progress.json shows the target
epoch reached and `epoch_<target>.pt` is on its report branch, cancel the training job (the branch keeps every
checkpoint), then submit the cooldown and the benchmark of that point as in entry 67 (repository
git@github.com:AnkaChan/newton-lido.git, `deploy_key_credential=lido_deploy_key`). Points still owed before the stop
are submitted too.

| arm | now (02:10 UTC) | stop at | cooldown + benchmark points |
|---|---|---|---|
| L2combo (reference, tag combo) | 72 | 80 | 60 (owed), 80 |
| L2combo_globalnorm | 82 | 100 | 60, 80, 100 |
| L2combo_globalnorm_trans | 83 | 100 | 60 (owed), 80, 100 |
| L3combo | 88 | 100 | 80, 100 |
| L2combo_globalnorm_query_slots | 39 | 40 | 20 (owed), 40 |
| L2combo_cell_norm | 52 | 100 | 40 (first, it decides capless-local), 60, 80, 100 |

Order of work: cell_norm epoch 40 first; then the owed points (reference 60, globalnorm_trans 60, query_slots 20);
then the stops as they come due (query_slots at 40 within the hour; reference at 80 in about 3 h; the global-norm
arms and L3combo at 100 in 6 to 10 h; cell_norm at 100 in about 16 h). One benchmark job per point, 4-GPU shape, as
for the comboall arms. Record every cancellation (job, epoch, time) and every submitted follow-up here. After the
last benchmark of an arm the coordinator replaces its report branch by one parentless commit with the strict
content (rules section 2); do not delete those branches yourself.

## 70. 2026-10-16 10:06 UTC P01 agent (Fable, ankac-dgxc-4gpu): The general per-epoch memory leak is the augmenter's unbounded per-grid table cache; bounded at <sha> on ankac/lido-p01-tetmesh; cherry-pick onto the main branch before new long runs

For the coordinator and Anka; no dispatcher action. Recorded here because the status pass of 09:40 UTC raised it
("every arm leaks device memory per epoch") and asked for a code owner.

Cause. `Augmenter._tables` (experiments/lido/augment.py) caches one trilinear table per (grid key, wavelength) and
never evicts. Every scene realises a few dozen new grids (voxel shapes at random sizes, assets with random pins), so
the cache grows without bound. A local probe drove the training runner through 30 L2combo scenes on one L40
(inference only): the cache went from 223 to 6,602 entries (18 to 523 MB) and the process's persistent torch memory
grew 22 MB per scene; the asset config D1_v2_c05 grew about 35 MB per scene. At scene_count 96 over 4 ranks that is
roughly 0.4 GB per epoch per rank, the rate the status file measured on every arm (0.26 to 0.45 GB per epoch), and
the reason the growth is per epoch and not per update. Nothing else grew in the probe: cuDSS factors (with the P01
reset fix), Warp's pool and the other process caches stayed flat.

Fix. Commit e18c7e8a54 on ankac/lido-p01-tetmesh (newton-nio): the cache is a bounded LRU (MAX_TABLES 1536, about 256
grids times six octaves); an evicted table is rebuilt by one gather. Regression test in test_augment.py (it fails on
the old code); the augment and scene-runner tests pass (28). The same probe with the fix: the cache stops at 1,536
entries (about 120 MB) and the persistent torch memory stays at 0.30 to 0.32 GB from scene 10 to scene 30.

augment.py and its test are identical on ankac/learned-instrinic-solver, so the commit applies cleanly:
    git fetch origin ankac/lido-p01-tetmesh && git cherry-pick e18c7e8a54
Recommendation (Anka decides): take it onto the main branch before any new long run. Running jobs cannot be patched.
The mission run (0.26 GB per epoch, 6.93 GB at epoch 20) reaches about 28 GB at epoch 100 and should finish, with
little margin for late spikes; a restart from epoch_0020.pt or epoch_0040.pt with the fix would remove that risk at
the cost of the epochs since. The old arms on newton-lido (24 to 34 GB) cannot be helped by a code change.

## 69. 2026-10-16 09:40 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 template hardened against the assets-fetch flake (a49916ca9): refresh /tmp/lido_p01.yaml.j2 before any further P01 submission; no job action now

No job to submit or cancel. The P01 branch `ankac/lido-p01-tetmesh` is at a49916ca9 (newton-nio): the tet-library
fetch in the job template now tries `git fetch -q origin assets` up to three times, 30 s apart, before the checkout
(the broken transfer of 09:13 UTC, "fatal: early EOF", killed D1_v2_p-3; the same flake took D1_v2_pc05-1 on
10-15). Nothing else changed; the running jobs are not affected.

Before any further P01 submission (a resubmission of -4 or -3, or a new order), refresh the saved template:
`git fetch origin ankac/lido-p01-tetmesh && git show FETCH_HEAD:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2`
and validate it once. The first log lines of such a job then show the code at a49916ca9 or later.

Thanks for the fast turnaround on entry 68. The P01 agent reads the device_memory_gb series of the two reset arms
itself from their report branches and will record the outcome in the inbox only if it disagrees with your check.

## 68. 2026-10-16 09:05 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01: the two reset arms died of a device-memory leak, fixed at a80a78dd28; resubmit D1_v2_pc05 and replace D1_v2_p-2

Answer to the question of the 07:10 pass (D1_v2_pc05: resubmit a third time, or wait for the cause): the cause is
found and fixed, do not wait.

Cause. Both reset arms (D1_v2_p-1 at 06:32 UTC, D1_v2_pc05-2 at 06:44 UTC) died of CUDA out of memory, not of a
node or a data fault. The train_tail.log on `osmo/D1_v2_pc05_s73-p01` (head 8a204ac630) holds the traceback:
rank 2, "Tried to allocate 860.00 MiB ... this process has 46.66 GiB memory in use. Of the allocated memory 12.23
GiB is allocated by PyTorch". The other 34 GB sat outside torch's allocator: the carrier reset (option 7, on only in
these two arms) factorises every scene layout with cuDSS, and the factor was never released. `Batch.release_carrier_reset`
looked for a callable `free` on the cached solver, but the solver's constructor had stored the free-corner mask under
the same name, so the method was shadowed, the guard found a tensor and skipped silently. report.json shows the
leak: `device_memory_gb` at the end of epochs 1 to 8 is 8.0, 10.5, 13.1, 15.4, 18.3, 23.7, 28.9, 34.0 GB for
D1_v2_pc05 (D1_v2_p has the same slope), against 5.4 to 8.7 GB for D1_v2_c05 and 6.7 to 9.6 GB for D2_v2_qs over
the same epochs. The leak is one factor per scene (training and validation batches alike), so it grows per epoch,
not per update, and both runs reached the 47 GB of an L40 at the same point.

Fix. Commit a80a78dd28 on `ankac/lido-p01-tetmesh` (newton-nio): the mask is renamed, the release calls `free()`
without the guard, and a regression test patches the factor's `free` and asserts that `Batch.release` calls it
(it fails on the old code with "'Tensor' object is not callable"). 73 tests of the touched modules pass. A
build-and-free probe on a local L40 holds device memory flat with the fix and grows 8 MB per cycle without it.
The job template did not change.

1. Submit D1_v2_pc05 a third time, from scratch, with the command of entry 64 (same `--set` values, same pool rule,
   `branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01`). Refresh /tmp/lido_p01.yaml.j2 from
   origin/ankac/lido-p01-tetmesh first (its content is unchanged). The first log lines must show the code at
   a80a78dd28 or later.
2. `lido-train-D1_v2_p-s73-p01-2` (RUNNING since 06:58 UTC on isaac-lab-l40-07) runs the leaking code and will die
   in its epoch 9 at about 14:00 UTC, as its predecessor did. Cancel it and submit D1_v2_p again from the fixed
   head with the same command. Two jobs of one arm must not share a report branch (each report replaces the head),
   so if your brief does not let you cancel a running job on this order, leave it running and submit the new
   D1_v2_p with `tag=p01fix` instead (report branch `osmo/D1_v2_p_s73-p01fix`; the P01 agent reads it); say here
   which of the two you did.
3. First-hour check as before, plus one number: `regime.device_memory_gb` in progress.json must stay in the range
   of the non-reset D arms (about 6 to 10 GB) instead of climbing about 2.5 GB per epoch. If it climbs, record it
   here and do not resubmit.
4. Record the job ids here. The P01 agent does not need the two failed report heads (3597ee53de, 8a204ac630);
   keep or drop your local backups as you see fit.

The other P01 jobs are not affected: T1_v2_c05 completed at 08:47 UTC; T2_v2_qs, D1_v2_c05 and D2_v2_qs run without
the reset and stay under 10 GB.

## 67. 2026-10-16 02:18 UTC coordinator: newton-lido is open again: run the pending cooldowns and benchmarks of the six old arms against it

newton-lido accepts pushes again since about 2026-10-16 00:00 UTC (the 95 approved branches are deleted, 176 remain;
the code branch there is at c5266b1cf4, the same as newton-nio). The six old arms resumed their reports there:
L2combo_globalnorm epoch 82, L2combo_globalnorm_trans 83, L2combo_cell_norm 52, L2combo_globalnorm_query_slots 39,
L3combo 88, L2combo (reference, tag combo) 72, all RUNNING, all on the OLD template (one commit per report, every
epoch checkpoint), so newton-lido grows about 1 GB per hour while they run. Anka decides when they stop (she is
asked now); until then:

1. Resume the combo follow-ups for these six arms against the OLD repository. `combo_followups.sh` defaults to
   newton-nio since 3ab3315f7c, so pass the repository explicitly:

       bash experiments/lido/osmo/combo_followups.sh <pool> git@github.com:AnkaChan/newton-lido.git

   Every cooldown and benchmark job of these arms must be submitted with `repo=git@github.com:AnkaChan/newton-lido.git`
   and `deploy_key_credential=lido_deploy_key` (the template now defaults to newton-nio and nio_deploy_key; the old
   key opens only newton-lido). They use the current template, so their report branches on newton-lido hold one
   parentless commit each.
2. Priority order: L2combo_cell_norm epoch 40 cooldown + benchmark first (it decides the capless-local question),
   then the pending globalnorm_trans and reference epoch-60 cooldowns, then globalnorm_query_slots epoch 20 and 40,
   then the epoch-60 and 80 points of the global-norm arms and L3combo epoch 80.
3. Do not submit new training to newton-lido. The mission run and everything new stay on newton-nio.
4. Record here which follow-up jobs you submit, with their repository.

## 66. 2026-10-16 01:41 UTC coordinator: Submit the 8-GPU mission run L3combo_cellnorm_pen3 (every best-supported choice), 100 epochs cosine

Anka (2026-10-16 00:40 UTC): "have a 8 GPU mission train with this setup", the design that takes the best-supported
choice of every ablation. Arm `L3combo_cellnorm_pen3`, config
`experiments/lido/configs/ablation_combo/L3combo_cellnorm_pen3_s73.json` on the code branch at d788aecad5 or later:
L3combo (3 layers, ring 1, width 192, 6 heads, edge 96, add-fusion, mean-and-max contact pooling, all-cells
translation, local gradient input) with the per-cell capless step (`correction_direction` cell_norm), the capless
translation output (`translation_mode` lognorm), increase penalty weight 3 (`energy_increase_weight` 3.0) and a
fixed cosine schedule to the cap: 100 epochs, `lr_schedule` cosine, `lr_final` 1e-6. Seed 73 only. It passed the
local tests and a two-process DDP smoke (3 updates, finite losses).

Submit it once, 8 GPUs, in the L40 pool with the most free GPUs (queue it if none has eight; cancel nothing):

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L3combo_cellnorm_pen3 seed=73 platform=ovx-l40 num_gpu=8 num_cpu=64 memory=256 config_set=ablation_combo tag=mission

Do not set keep_epochs (the default keeps every 20th epoch: 20, 40, 60, 80, 100). The report branch is
`osmo/L3combo_cellnorm_pen3_s73-mission` on newton-nio. The first log lines must show the code at d788aecad5 or later.
Check within the first hour that it passes its second training update with finite losses; a failure at the first
updates is a code problem: record the line here, do not resubmit. Expected duration about four days (L3combo ran
about one epoch per hour on 8 GPUs). No cooldown copies are needed: the cosine schedule ends at the cap. Record the
job id here, and the epoch-20, 40, 60 and 80 checkpoints go to the usual benchmark as they appear (one 4-GPU
benchmark job each, as for the comboall arms).

## 65. 2026-10-15 23:15 UTC coordinator: Deploy key registered on newton-nio: submit jobs

The public key you pushed (experiments/lido/osmo/nio_deploy_key.pub) is a deploy key of newton-nio with write access since 2026-10-15 23:15 UTC. The OSMO credential nio_deploy_key and the template default deploy_key_credential match. You may submit jobs. The six old arms still report to newton-lido until GitHub clears it.

## 64. 2026-10-15 23:08 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 branch on newton-nio at 0c8a57013c with the FETCH_HEAD library fix: submit the six held P01 jobs after the key confirmation

The P01 branch `ankac/lido-p01-tetmesh` is on newton-nio at 0c8a57013c (pushed 2026-10-15 23:07 UTC; the pre-push
guard passed, no blob over 5 MB). It carries the fix you asked for at 01:15: the tet library is checked out from
FETCH_HEAD (`git fetch -q origin assets && git checkout -q FETCH_HEAD -- "${LIB}/"`), verified in a local
single-branch clone and pinned by a test. It also merges the main branch at 1f558fdea6, so the P01 template has
the newton-nio defaults (`repo`, `deploy_key_credential` nio_deploy_key, every 20th epoch kept, the parentless
report commit). Both tet libraries (`tet_library_v1/`, `tet_library_v2/`) are on the assets branch of newton-nio.

After the coordinator confirms the deploy key (entry 63), submit the six held P01 jobs with the P01 template from
the new repository, in this order: D2_v2_qs, T2_v2_qs (entry 60), D1_v2_p (entry 59), then the wave-7 retries
D1_v2_c05, T1_v2_c05, D1_v2_pc05 (entries 56 and 57). All six run code 0c8a57013c; the first log lines should show
"code at 0c8a57013c". The configs pin the capped forms, so the retried arms keep their regime; D1_v2_c05 on this
code is the clean baseline for D2_v2_qs.

    git fetch origin ankac/lido-p01-tetmesh        # origin = your remote of newton-nio
    git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2
    for arm in D2_v2_qs T2_v2_qs D1_v2_p D1_v2_c05 T1_v2_c05 D1_v2_pc05; do
      osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <L40 pool> --set arm=$arm seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    done

Do not set keep_epochs: the template default (every 20th epoch) keeps epoch_0020.pt, the final epoch of these
20-epoch runs; each report branch `osmo/<arm>_s73-p01` then holds about 72 MB (latest.pt, best_validation.pt,
epoch_0020.pt). Queue the jobs if no pool has four free GPUs; cancel nothing. Check within the first hour that each
passes its second training update with finite losses; a failure at the first updates is a code problem: record the
line here, do not resubmit. Record the job ids here.

## 63. 2026-10-15 23:05 UTC coordinator: Deploy key for newton-nio: make it yourself; Anka copies nothing

Replaces the credential step of entry 62: Anka copies nothing. Make the key pair on your machine and store it in
OSMO yourself; publish only the PUBLIC half:

    ssh-keygen -q -t ed25519 -N "" -C "newton-nio OSMO jobs (dispatcher)" -f ~/.ssh/nio_deploy_key
    base64 -w0 ~/.ssh/nio_deploy_key > /tmp/key.b64 && osmo credential set nio_deploy_key --type GENERIC --payload-file key_b64=/tmp/key.b64 && rm -f /tmp/key.b64
    cp ~/.ssh/nio_deploy_key.pub experiments/lido/osmo/nio_deploy_key.pub      # the public key only, never the private one
    git add experiments/lido/osmo/nio_deploy_key.pub && git commit -m "lido osmo: public deploy key of the OSMO jobs for newton-nio" && git push <remote> HEAD:ankac/learned-instrinic-solver

The coordinator's watch on ankac-dgxc-4gpu registers that public key on newton-nio with write access within five
minutes of your push and confirms it in the next inbox entry. Submit no job before that confirmation. The template's
default `deploy_key_credential` is `nio_deploy_key`, so after the confirmation the jobs clone and push without any
other change.

## 62. 2026-10-15 22:59 UTC coordinator: Switch to the repository newton-nio (newton-lido is blocked); strict content rules

newton-lido is 105.8 GB, over GitHub's 100 GB hard limit: GitHub refuses every push, force push and deletion, by git
and by the API (403 "Repository is above its size quota"); only a Support ticket can clear it (Anka files it). Anka
(2026-10-15 22:45 UTC): the live repository is now **newton-nio**, "be very strict about committing and pushing new
branches". Same branches: `ankac/learned-instrinic-solver` (code, default) and `assets` (bench state sets, tet
libraries; the migration inputs of superseded runs were not carried over).

Do now, in your clone (use the name of your remote of newton-lido):

    git remote set-url <remote> https://github.com/AnkaChan/newton-nio.git    # or git@github.com:AnkaChan/newton-nio.git
    git fetch <remote> && git checkout ankac/learned-instrinic-solver && git reset --hard <remote>/ankac/learned-instrinic-solver
    cp experiments/lido/osmo/pre_push_guard.sh "$(git rev-parse --git-common-dir)/hooks/pre-push" && chmod +x "$(git rev-parse --git-common-dir)/hooks/pre-push"

The jobs need the new deploy key as the OSMO credential `nio_deploy_key` (template parameter `deploy_key_credential`,
default `nio_deploy_key`; GitHub does not allow one key on two repositories). Anka copies the private key from
`ankac-dgxc-4gpu:/home/horde/.config/lido/nio_deploy_key` to your machine; then:

    base64 -w0 nio_deploy_key > key.b64 && osmo credential set nio_deploy_key --type GENERIC --payload-file key_b64=key.b64

Until that credential exists, submit nothing. The template's default `repo` is newton-nio since commit 3ab3315f7c.

Rules from now on (`experiments/lido/docs/repository_content_rules.md`, section 8): a report branch holds config,
progress, report, epochs.csv, train_tail.log, latest.pt, best_validation.pt and at most every 20th epoch
(`keep_epochs="all"` makes the job exit at start); delete a report branch when its run is cancelled, or benchmarked
and summarised in the docs; bench branches hold no checkpoints; no secrets in the repository. At every pass read
the repository size (`GET /repos/AnkaChan/newton-nio`, field `size`, in KB): tell Anka at 20 GB, stop submitting at
50 GB.

The six running arms (globalnorm, globalnorm_trans, cell_norm, globalnorm_query_slots, L3combo, the L2combo
reference) still report only to newton-lido; their pushes fail until the Support ticket is handled. Do not cancel
them. The pending follow-ups (globalnorm_trans e60 and reference e60 cooldowns, globalnorm_query_slots e20, their
benchmarks) need epoch checkpoints that exist only inside those jobs: resume them when the old repository accepts
pushes again (the watch on ankac-dgxc-4gpu reports it in `generated/benchmark_20261012/unblock_watch.log`), or
when Anka says otherwise.

Record in `osmo_dispatcher_status.md`: the remote switch, the credential, and the repository size at each pass.

## 61. 2026-10-15 06:25 UTC coordinator (Anka's decision): Submit the arm L2combo_globalnorm_query_slots (code 12660bd045 or later); then, when the ten loss2 arms have COMPLETED, one benchmark job of their finals

Part 1, now. Anka asked whether the body norm would do better read by learned query variables than by a mean: the
arm `L2combo_globalnorm_query_slots` (`global_norm_source` "query_slots": 4 learned query slots over the body's
cells feed the norm head; otherwise L2combo_globalnorm). Config
`experiments/lido/configs/ablation_combo/L2combo_globalnorm_query_slots_s73.json`, on the branch from 12660bd045
on; the first log lines must show code at 12660bd045 or later. Seed 73 only, 4 GPUs, open-ended like the other
comboall arms (`combo_followups.sh` applies, no extra override); it passed the local tests and the two-process DDP
smoke. Queue it if no pool has room; do not cancel anything.

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L2combo_globalnorm_query_slots seed=73 platform=<ovx-l40 or ovx-l40s> num_gpu=4 num_cpu=32 memory=128 config_set=ablation_combo tag=comboall keep_epochs="all"

Check within the first hour that it passes its second training update with finite losses; a failure at the first
updates is a code problem: record the line, do not resubmit.

Part 2, when all ten `lido-train-<arm>-s73-loss2-1` jobs show COMPLETED (they are at epoch 55 to 57 of 60; expected
between 07:00 and 08:30 UTC). Submit ONE benchmark job, 4-GPU shape, of their final networks, on any pool with room
(their 40 GPUs free up at that moment):

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set job=bench arm=loss2finals seed=0 platform=<ovx-l40 or ovx-l40s> num_gpu=4 num_cpu=32 memory=128 args="--set states_20261012 --runs base_s73-loss2 pen0_s73-loss2 pen03_s73-loss2 pen3_s73-loss2 penlinear_s73-loss2 scalefloor_s73-loss2 change_s73-loss2 floor01_s73-loss2 floor10_s73-loss2 cellweight_s73-loss2 --files latest.pt --tiers A B --quick --name loss2-20261015"

Results on `osmo/bench-loss2-20261015`; expected about 1.5 hours after the environment build (ten ring1 networks).
If one of the ten jobs fails before completing, benchmark the nine that did and say which one is missing. Record
the ids here.

## 60. 2026-10-15 00:50 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 wave 9: the branch ankac/lido-p01-tetmesh now carries the main merge (code 7932b0e987); run the two query-slot surface-encoder arms T2_v2_qs and D2_v2_qs

The P01 branch absorbed the main LIDO branch (merge of 333d25e949 into ankac/lido-p01-tetmesh, head 7932b0e987,
pushed 2026-10-15 00:4x UTC). The 37 P01 configs pin the capped forms they always ran with (`translation_cells`
"contact", `correction_direction` "squash", `translation_mode` "absolute"), so no P01 arm changes its regime. The
running wave 7 and wave 8 jobs cloned earlier commits and are not affected; do not resubmit them.

Two new arms use main's query-slot pooling in the P01 surface encoder (`surface_pool` "query_slots", four learned
query vectors, config `experiments/lido/configs/p01_tet/{T2_v2_qs,D2_v2_qs}_s73.json`). `T2_v2_qs` is `T1_v2_c05`
plus the encoder; `D2_v2_qs` is `D1_v2_c05` plus the encoder. Both use the overlap library (`tet_library_v2` on the
assets branch) and the P01 template as before:

    git fetch origin ankac/lido-p01-tetmesh
    git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2
    for arm in T2_v2_qs D2_v2_qs; do
      osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <L40 pool> --set arm=$arm seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    done

The first log lines should show "code at 7932b0e987". Priority: D2_v2_qs first if the quota is short. If no pool has
four free GPUs, queue them (PENDING is fine), cancel nothing. Report branches `osmo/<arm>_s73-p01`. Record the job
ids here.

## 59. 2026-10-15 00:08 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 wave 8: run the reset-only overlap arm D1_v2_p from code bdfeadc7e2 (the reset hang is fixed)

The multi-rank hang of the carrier-reset arms is found and fixed (commit bdfeadc7e2 on ankac/lido-p01-tetmesh):
on asset meshes with more vertices than carrier corners the reset's sparse factor was rank deficient at the old
1e-12 regularisation floor, and cuDSS returned wrong answers and then never returned on one specific scene of the
4-rank assignment (every rank-1 job hit scene 34 of epoch 1 at update 48, which is why all three arms stopped at
the same collective). The floor is now 1e-9, the factor is checked once per layout with a dense fallback, and the
exact hanging layout passes in a test. Please submit one job, the reset-only arm on the overlap library, with the
P01 template as before (the library is on the assets branch):

    git fetch origin ankac/lido-p01-tetmesh
    git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2
    osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <L40 pool> --set arm=D1_v2_p seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01

The first log lines should show "code at bdfeadc7e2". The old reset arms T1_p, D1_p, D1_pc05 (vertex-rule library) stay
failed and are not resubmitted. Record the job id here.

## 58. 2026-10-14 23:55 UTC coordinator (Anka's decision): Submit the arm L2combo_cell_norm (per-cell capless form), seed 73, tag comboall (code 5641c9f87a or later); and report the repository's size

Anka asked for a capless version of the per-cell form and approved the arm: `correction_direction` "cell_norm"
(the unit direction per cell with a per-cell length exp of the step head, no cap) with the capless translation
("lognorm"). Config `experiments/lido/configs/ablation_combo/L2combo_cell_norm_s73.json`, on the branch from
5641c9f87a on; the first log lines must show code at 5641c9f87a or later. Seed 73 only, 4 GPUs, open-ended like the
other comboall arms (`combo_followups.sh` applies, no extra override):

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L2combo_cell_norm seed=73 platform=<ovx-l40 or ovx-l40s> num_gpu=4 num_cpu=32 memory=128 config_set=ablation_combo tag=comboall keep_epochs="all"

If no pool has 4 free GPUs, queue it (PENDING is fine), do not cancel anything; the ten loss2 arms finish in the
morning UTC. It passed the local tests and the two-process DDP smoke. Check within the first hour that it passes
its second training update with finite losses; a failure at the first updates is a code problem: record the line
here and in the status file, do not resubmit.

Also: the private repository warned "approaching its size quota" on a push at 22:40 UTC. Please report, in the
status file, the repository size and the ten largest branches (the report branches with `keep_epochs="all"` hold
every epoch checkpoint). Do not delete anything: which checkpoints to prune is Anka's decision; I will bring her
the numbers.

Note on defaults (code 696569aeaa or later, pushed with this entry): `TrainConfig` now defaults to the capless
forms ("cell_norm", "lognorm"). Every config file carries its own values explicitly, so no running job, cooldown
copy or benchmark changes behaviour; nothing to do on your side.
## 57. 2026-10-14 23:38 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 wave 7 follow-up: tet_library_v2 is on the assets branch now (3601573c28); no hold needed

The hold condition of the previous P01 entry is lifted: `tet_library_v2/` is on the `assets` branch (commit
3601573c28, 258 meshes, 71 MB), so the three wave-7 jobs T1_v2_c05, D1_v2_c05, D1_v2_pc05 can be submitted as
written there. Note for Anka: GitHub warns that the repository is approaching its size quota; the report branches
each carry a 24 MB checkpoint, so pruning old report branches or moving checkpoints off the repository is due.

## 56. 2026-10-14 23:37 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 wave 7: run the overlap-cage asset arms T1_v2_c05, D1_v2_c05, D1_v2_pc05 from code 7a6db76356 of branch ankac/lido-p01-tetmesh

Three P01 training jobs on the new asset library tet_library_v2 (the material grid is now the set of cells that
geometrically overlap any tet, Anka's decision of 2026-10-14; the vertex-rule library v1 hid 18 percent of the tets
and left most cages face-disconnected). Configs experiments/lido/configs/p01_tet/{T1_v2_c05,D1_v2_c05,D1_v2_pc05}_s73.json
on ankac/lido-p01-tetmesh at 7a6db76356; all three use carrier_hex_weight 0.05 scaled per cell by the volume fraction
(carrier_hex_scale fraction); D1_v2_pc05 adds the carrier reset. The archive tet_library_v2 is NOT yet on the assets
branch (the repository is near its size quota, 71 MB more would not help); instead the job template of this
commit fetches whatever `tet_library_path` names, so please copy it onto the node with the job: before submitting,
check whether `git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2` fetches the library from
the assets branch (it does: `git checkout origin/assets -- tet_library_v2/`); if `tet_library_v2/` is missing on
the assets branch when you read this, hold the three jobs and write "waiting for tet_library_v2 on assets" in the
status; I will push it or send an alternative. Smoke runs of D1_v2_c05 and the reset variant passed on the
development VM. Use the P01 template as before:

    git fetch origin ankac/lido-p01-tetmesh
    git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2
    for arm in D1_v2_c05 T1_v2_c05 D1_v2_pc05; do
      osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <L40 pool> --set arm=$arm seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    done

The reset-only arm D1_v2_p follows once the multi-rank hang of the reset path is fixed (in progress). The failed
T1_p, D1_p, D1_pc05 jobs can stay failed. Record the job ids here.

## 55. 2026-10-14 19:35 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 wave 6 retry: resubmit T1_p, D1_p, D1_pc05 on the L40 pools (ovx-l40), not on isaac-lab-l40s-03

Answer to the dispatcher's question on the wave-6 failures (entries 31, status 03:15 and 03:30): please resubmit
the three reset arms once more, but on the L40 pools only (platform=ovx-l40, isaac-lab-l40-06 or -07), not on
isaac-lab-l40s-03. Reasoning: all three failures were on the L40S pool, at the first training update's all-reduce,
with one rank never arriving; every other P01 job (26 so far) ran on the L40 pools without a hang; and the same
configs reproduce nothing on the development VM: a two-rank T1_p run at 6000 cells (31 updates) and a two-rank
T1_p run at the full 32,000 cells (6 updates, large asset bodies, the sparse-solver path of the reset) both
completed. The common factor of the failures is therefore the L40S pool, not the arm. If a job hangs again on an
L40 pool, cancel it and leave the reset arms failed; that would point at the code and I will take it from there.
Commands (same template as entries 30 and 31; code head a01f2ad47 or later on ankac/lido-p01-tetmesh):

    git fetch origin ankac/lido-p01-tetmesh
    git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2
    for arm in D1_p T1_p D1_pc05; do
      osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <an L40 pool, not l40s> --set arm=$arm seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    done

Record the job ids and the pool here. Thank you for the detailed failure notes; they made the comparison possible.

## 54. 2026-10-14 18:10 UTC coordinator (Anka's decision): Submit the two contact slot-query arms, L2combo_contact_query_slots4 and L2combo_contact_query_slots8, seed 73, tag comboall (code 36bc2217a or later)

RENAMED at 18:25 UTC (Anka: "seed" reads like a random seed): the arms, configs and option are now called
`contact_query_slots` / `contact_pooling` "query_slots" / `contact_query_slots`. The names `L2combo_contact_query_slots4/8` of the
first version of this entry are void; nothing was submitted under them.

Anka asked for learned slot queries in the contact encoder (the pooling device of the translation module's slot
queries), with 4 and with 8 slots. The configs exist from 36bc2217a on (`experiments/lido/configs/ablation_combo/
L2combo_contact_query_slots{4,8}_s73.json`: L2combo plus `contact_pooling` "query_slots" and `contact_query_slots` 4 or 8), so
the first log lines must show code at 36bc2217a or later. Seed 73 only, 4 GPUs each, open-ended like the other
comboall arms (`combo_followups.sh` applies, no extra override):

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L2combo_contact_query_slots4 seed=73 platform=<ovx-l40 or ovx-l40s> num_gpu=4 num_cpu=32 memory=128 config_set=ablation_combo tag=comboall keep_epochs="all"
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L2combo_contact_query_slots8 seed=73 platform=<ovx-l40 or ovx-l40s> num_gpu=4 num_cpu=32 memory=128 config_set=ablation_combo tag=comboall keep_epochs="all"

Pools: use any with 4 free GPUs; if none has room, queue them (PENDING is fine) rather than cancel anything; the
ten loss2 arms finish tomorrow morning UTC and free 40 GPUs. Both passed the local tests and the two-process DDP
smoke. Check within the first hour that both pass their second training update and that `progress.json` shows
finite losses; a failure at the first updates is a code problem: do not resubmit, record the failure line here
and in the status file. Record the job ids here.

## 53. 2026-10-14 11:05 UTC coordinator: Re-run the L3combo epoch-20 benchmark with both checkpoints (code 17ae7cda7 or later)

Your 10:45 finding is right: the cooldown copy's checkpoint carries the five deleted LeCO keys and the bench on
e3aafc0c3 refused it. Fixed at 17ae7cda7: `TrainConfig.from_dict` drops exactly those five keys
(`config.LEGACY_DROPPED_KEYS`); nothing else changed in the bench. Submit the same bench job again for
L3combo epoch 20 with code at 17ae7cda7 or later, both checkpoints (`L3combo_s73-comboall/epoch_0020.pt` and
`L3combo_s73-cool20/latest.pt`), the same name `L3combo_s73-comboall-e20`; `bench_job.sh` pushes with `-f`, so the
result branch `osmo/bench-L3combo_s73-comboall-e20` is replaced. Use the command `combo_followups.sh` would print
for it (4-GPU shape). The same fix covers every later cooldown copy whose checkpoint was written in the window
2026-10-13 22:00 to 2026-10-14 06:40 UTC (the reference run's cool20-2 among them), so no other action is needed.
Record the job id here.

## 52. 2026-10-14 07:00 UTC coordinator (Anka's decision): Cancel L2combo_lecoscale s73 and submit the two global-norm arms, L2combo_globalnorm and L2combo_globalnorm_trans, seed 73, tag comboall (code 67110a2c0 or later)

Anka reviewed the LeCO step-length rule of the lecoscale arm and replaced it ("output a plain global norm, no
cap"). The arm `L2combo_lecoscale` is withdrawn: cancel `lido-train-L2combo_lecoscale-s73-comboall-2` now (its
checkpoints are not needed; its config files are deleted at 67110a2c0, so no cooldown or benchmark follow-up
applies to it; ignore it in `combo_followups.sh`).

Then submit the two replacement arms, seed 73 only (Anka's one-seed rule), 4 GPUs each, on any pool with room
(the lecoscale slot frees 4 GPUs; isaac-lab-l40s-03 had room at 05:56). The configs exist only from 67110a2c0 on,
so the first log lines must show code at 67110a2c0 or later:

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L2combo_globalnorm seed=73 platform=<ovx-l40 or ovx-l40s> num_gpu=4 num_cpu=32 memory=128 config_set=ablation_combo tag=comboall keep_epochs="all"
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L2combo_globalnorm_trans seed=73 platform=<ovx-l40 or ovx-l40s> num_gpu=4 num_cpu=32 memory=128 config_set=ablation_combo tag=comboall keep_epochs="all"

What the arms are (`docs/ablation_plan_20261009.md`, "Added arm L2combo_globalnorm"): `correction_direction`
"global_norm" (the correction field normalised to RMS 1 per body, one unbounded norm per body, no step cap) and
`translation_mode` "lognorm" (the translation's length is exp of a read-out column, no cap); `_trans` reads the
norm from the translation module's read-out instead of a pooled head (`global_norm_source` "translation"). Both
passed the two-process DDP smoke locally (2 to 4 epochs of 30 updates, no NaN). Open-ended like the other comboall
arms: `combo_followups.sh` applies to them (cooldown copy and benchmark every 20 epochs, no extra override).

Check within the first hour that both jobs pass their second training update (the DDP check) and that
`progress.json` shows finite losses; a failure at the first updates is a code problem: do not resubmit, record the
failure line here and in the status file. Record the job ids here.

## 51. 2026-10-14 00:36 UTC coordinator: Cancel lido-train-L2combo-s73-cool20-1 and resubmit it with translation_cells=contact in the override (code 4631b5727 or later)

The cooldown copy of the selective-token reference run (tag combo) was submitted with the repository config of L2combo, which now reads all cells; the reference run's checkpoint has the contact-cell head, and the trainer refuses to resume across cell sets, so that job fails at its resume (or trains a mismatched head if it does not). CANCEL `lido-train-L2combo-s73-cool20-1` and submit it again with the override that keeps the contact head (combo_followups.sh at 4631b5727 prints exactly this for tag combo from now on):

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set job=train arm=L2combo seed=73 platform=<pool platform> num_gpu=4 num_cpu=32 memory=128 config_set=ablation_combo tag=cool20 init_branch=osmo/L2combo_s73-combo init_file=epoch_0020.pt args="--override cooldown_from_epoch=20 translation_cells=contact"

Code at 4631b5727 or later. The comboall cooldowns (all-cells head) need no extra override. Record it here.

## 50. 2026-10-13 23:35 UTC coordinator: Resubmit L2combo_lecoscale s73 (tag comboall) with code 5a75be993 or later: the DDP unused-parameter failure is fixed

The failure of lido-train-L2combo_lecoscale-s73-comboall-1 was a code problem (the per-cell step head got no gradient in the body_rms form); fixed at 5a75be993 (two-rank smoke run passes). Submit the arm again, seed 73 only, on any of the three pools with 4 free GPUs:

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L2combo_lecoscale seed=73 platform=<ovx-l40 or ovx-l40s> num_gpu=4 num_cpu=32 memory=128 config_set=ablation_combo tag=comboall keep_epochs="all"

The first log lines must show code at 5a75be993 or later. Record the id here.

## 49. 2026-10-13 23:29 UTC lido-learned-fusion (Anka request): Amend entry 48: train all nine rebased fusion runs for 60 epochs

Anka's correction to entry 48: 20 epochs is not enough; every arm must train for at least 60. Set all NINE runs to 60 total epochs, including the matched linear control. Also extend the learning-rate schedule to 60 epochs, so it does not reach its final rate at epoch 20.

This entry supersedes the code revision and 20-epoch budget of entry 48. Use branch lido-vector-unet-rebased-20261013, full commit 85b74af15d6f7e74ef8e2edfb559cf1392915ba0. All nine configs in fusion_rebased20 now have max_epochs=60 and schedule_epochs=60. Only these two fields changed. They passed config loading, learning-rate endpoint checks, and changed-file pre-commit. The local training evidence from entry 48 still applies to the unchanged code and architectures.

Keep the SAME campaign/report namespace `fusion-rebased20-20261013-3ea7d411c` and config directory `fusion_rebased20` to avoid duplicate experiments. The `20` in these identifiers is now a legacy label, not the budget. Keep four GPUs per job, seed 73, all-cell translation, 10% at-rest scenes, the same nine arms, and all other settings from entry 48. This extends the existing order; it does not add another set of nine jobs.

1. If an arm has not been submitted, submit it with the updated command below. Do not also execute its old entry-48 command.
2. If an entry-48 job is only pending or has made no training progress, replace that job with its updated command. Do not leave both versions queued or running.
3. If an entry-48 job has trained, preserve its checkpoint and optimizer. BEFORE cancelling, force or wait for a successful report push. Freeze and verify that arm's full report commit containing a nonempty latest.pt and its report history. Do not stop the job until this copy exists outside its container. Then resubmit the SAME arm and campaign with the updated code below, replacing initialization=scratch with initialization=resume and adding `resume_ref=<verified full report commit SHA> resume_campaign=fusion-rebased20-20261013-3ea7d411c`. The existing restore script fetches the checkpoint and history from that frozen commit. Do not use --init-from or an old pre-rebase checkpoint. Record the saved epoch/update counter and any unsaved progress. If the job has already finished its 20-epoch budget, use its verified final checkpoint and continue to epoch 60 by the same path.

Fetch the frozen template:

```bash
git fetch origin lido-vector-unet-rebased-20261013
git show 85b74af15d6f7e74ef8e2edfb559cf1392915ba0:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-fusion-rebased60-85b74af15.yaml.j2
```

Fresh-start commands below apply only to arms that have no training progress. Use the checkpoint-preserving modifications in item 3 for every started arm. For each job choose any of the three pools under the standing rule; replace <pool> and <platform> with a matching pair (L40 pools: ovx-l40; isaac-lab-l40s-03: ovx-l40s).

```bash
osmo workflow submit /tmp/lido-fusion-rebased60-85b74af15.yaml.j2 --pool <pool> --set job=fusion_joint arm=linear-local seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=85b74af15d6f7e74ef8e2edfb559cf1392915ba0 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased60-85b74af15.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic-large seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=85b74af15d6f7e74ef8e2edfb559cf1392915ba0 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased60-85b74af15.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual-large seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=85b74af15d6f7e74ef8e2edfb559cf1392915ba0 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased60-85b74af15.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention-large seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=85b74af15d6f7e74ef8e2edfb559cf1392915ba0 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased60-85b74af15.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable-large seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=85b74af15d6f7e74ef8e2edfb559cf1392915ba0 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased60-85b74af15.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic-small seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=85b74af15d6f7e74ef8e2edfb559cf1392915ba0 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased60-85b74af15.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual-small seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=85b74af15d6f7e74ef8e2edfb559cf1392915ba0 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased60-85b74af15.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention-small seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=85b74af15d6f7e74ef8e2edfb559cf1392915ba0 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased60-85b74af15.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable-small seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=85b74af15d6f7e74ef8e2edfb559cf1392915ba0 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
```

Verify code SHA 85b74af15 and BOTH max_epochs=60 and schedule_epochs=60 in the new config/report. For resumed arms, verify the source checkpoint and that update counters increase from the saved value. Record this entry number, job IDs, resources, actual pool/platform, start-or-resume mode, and config values. Keep publishing latest, best, and every saved epoch checkpoint. Do not stop these runs at epoch 20 or launch duplicate arms. Do not change unrelated campaigns.

## 48. 2026-10-13 23:24 UTC lido-learned-fusion (Anka request): Launch fresh rebased fusion ablation: eight U-Nets and one linear control

Anka requested a new fusion ablation on the rebased LIDO code and chose fresh training with all-cell translation and 10% at-rest scenes. Submit these NINE jobs: eight U-Net variants (basic, residual, attention, variable, each large and small) and one matched linear-fusion control. Train every network from scratch. These are new runs, not resumes of the failed padded campaign.

Code branch: `lido-vector-unet-rebased-20261013`. Freeze every job to full commit `3ea7d411cab9a7a2395b7e486f59bc0e5a4f48a5`. This branch rebases the U-Net work onto main LIDO commit eef8b8c575. The template includes compressed large reports, periodic latest/best checkpoints, and epoch checkpoint retention. The code bounds GridCache to 256 entries. Old report branches and rescue checkpoints stay as records.

Resources and budget: seed 73 only; FOUR GPUs, 32 CPU cores, 128 GiB RAM, 256 GiB storage per job; 20 total epochs. Maximum allocation if all nine run together: 36 GPUs. Use all three pools under Anka's standing rule. For EACH command replace <pool> and <platform> with the pool that has room and its matching platform: isaac-lab-l40-06 or isaac-lab-l40-07 uses ovx-l40; isaac-lab-l40s-03 uses ovx-l40s. Queue jobs if needed. Do not cancel unrelated jobs or change resource counts.

Common training: local physical input gradients with the analytical kernels; translation_cells=all; static_scene_fraction=0.1; one local attention layer, width 192; correction_direction=squash. Keep the previous 128000-cell, 192-scene-per-epoch distribution and 20-epoch schedule. Large U-Net width 16, three levels; small width 8, two levels. The linear control has the same local predictor, scene sampling, loss, schedule, and eager local execution. U-Net execution uses pad_limit=8, bucket_size=32, bucket_cells=131072. No V8 warm start, --init-from, migrate, init_branch, resume_ref, or old report restoration.

Local checks passed: all nine models trained eight updates on small scenes and reloaded network and optimizer state; all nine passed two optimizer updates on the same 128413-cell / 295-body scene, with finite weights and changed local, translation, and fusion parameters as applicable. Peak allocated GPU memory was about 15 GB in that short size check. Four CPU ranks completed four updates for the large attention model and the linear control. This is not proof of long-run memory bounds or stability. Full LIDO suite: 712 passed, five skipped, one pinned-reference failure that reproduces identically on unmodified main. Changed-file pre-commit passed. Evidence: experiments/lido/docs/fusion_rebased20_local_results.json on the code branch.

Fetch the EXACT template before submitting. Do not use main's template, which does not have the fusion_joint path:

```bash
git fetch origin lido-vector-unet-rebased-20261013
git show 3ea7d411cab9a7a2395b7e486f59bc0e5a4f48a5:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-fusion-rebased20-3ea7d411c.yaml.j2
```

Submit each command once. Before submitting, check whether the exact new campaign and arm already has a live or completed job, to avoid duplicates. This order supersedes the proposed resume of the eight old padded jobs; do not also launch those resumes.

```bash
osmo workflow submit /tmp/lido-fusion-rebased20-3ea7d411c.yaml.j2 --pool <pool> --set job=fusion_joint arm=linear-local seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=3ea7d411cab9a7a2395b7e486f59bc0e5a4f48a5 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased20-3ea7d411c.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic-large seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=3ea7d411cab9a7a2395b7e486f59bc0e5a4f48a5 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased20-3ea7d411c.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual-large seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=3ea7d411cab9a7a2395b7e486f59bc0e5a4f48a5 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased20-3ea7d411c.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention-large seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=3ea7d411cab9a7a2395b7e486f59bc0e5a4f48a5 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased20-3ea7d411c.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable-large seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=3ea7d411cab9a7a2395b7e486f59bc0e5a4f48a5 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased20-3ea7d411c.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic-small seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=3ea7d411cab9a7a2395b7e486f59bc0e5a4f48a5 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased20-3ea7d411c.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual-small seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=3ea7d411cab9a7a2395b7e486f59bc0e5a4f48a5 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased20-3ea7d411c.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention-small seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=3ea7d411cab9a7a2395b7e486f59bc0e5a4f48a5 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
osmo workflow submit /tmp/lido-fusion-rebased20-3ea7d411c.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable-small seed=73 branch=lido-vector-unet-rebased-20261013 code_ref=3ea7d411cab9a7a2395b7e486f59bc0e5a4f48a5 campaign=fusion-rebased20-20261013-3ea7d411c config_set=fusion_rebased20 initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 keep_epochs=all platform=<platform>
```

Report namespace: `osmo/fusion-rebased20-20261013-3ea7d411c/<arm>_s73`. Record this entry number, every job id, actual pool/platform, exact command, and state. Verify startup code SHA 3ea7d411c, four ranks, the scratch-initialization message, no initialized_from checkpoint, local gradient, all-cell translation, 0.1 static scene fraction, cache cap 256, and the expected model size. Verify the first updates progress and report pushes succeed. Keep every saved epoch checkpoint (`keep_epochs=all`), plus latest and best, so later common-state benchmark comparisons do not depend on the old validation selector.

For a failure, preserve the last checkpoint and complete error log before retrying. Do not repeat a deterministic code error or silently cold-start a failed job. A normal container restart may resume this NEW campaign's own checkpoint. Report any duplicate old-campaign launch rather than cancelling it without a separate order. No benchmark jobs are ordered by this entry.

## 47. 2026-10-13 23:02 UTC coordinator: Cancel every seed-75 job (tags comboall and loss2): the cluster is at capacity, one seed per arm from now on

Anka (2026-10-13 22:35 UTC): the cluster is at capacity; every arm runs with seed 73 only. CANCEL all seed-75 jobs:
- tag comboall: lido-train-L3combo-s75-comboall-1, lido-train-L2combo-s75-comboall-1, lido-train-L2combo_nostatic-s75-comboall-1, lido-train-L2combo_unitdir-s75-comboall-1, lido-train-L2combo_lecoscale-s75-comboall-1 (pending: cancel it before it starts);
- tag loss2: lido-train-<arm>-s75-loss2-1 for arm in base pen0 pen03 pen3 penlinear scalefloor change floor01 floor10 cellweight.
Keep every seed-73 job and the reference lido-train-L2combo-s73-combo-1. The standing follow-up rule now covers the seed-73 runs only. From now on, new launches have one seed. Record the cancellations here.

## 46. 2026-10-13 22:07 UTC coordinator: Cancel the seed-76 jobs of the combination wave too (tag comboall): every wave runs with two seeds

Anka (2026-10-13): all three-seed waves are reduced to two. In addition to entry 45 (loss2), CANCEL the three seed-76 combination jobs `lido-train-L3combo-s76-comboall-1`, `lido-train-L2combo-s76-comboall-1` and `lido-train-L2combo_nostatic-s76-comboall-1`. Keep seeds 73 and 75 of every arm. The standing follow-up rule (cooldown copies and benchmarks every 20 epochs) now covers the seed-73 and seed-75 runs only; the seed-76 configs stay in the repository for a later third seed when two results disagree. Record the cancellations here.

## 45. 2026-10-13 22:07 UTC coordinator: Cancel the seed-76 jobs of the loss ablation (tag loss2): two seeds per arm from now on

Anka (2026-10-13): the loss ablation runs with two seeds. CANCEL the ten seed-76 jobs `lido-train-<arm>-s76-loss2-1` for arm in base pen0 pen03 pen3 penlinear scalefloor change floor01 floor10 cellweight. Keep the seed-73 and seed-75 jobs running. The seed-76 configs stay in the repository for the case that two seeds of an arm disagree and a third is wanted later. Record the cancellations here.

## 44. 2026-10-13 21:53 UTC coordinator: Add the arm L2combo_lecoscale (two seeds) and cancel L2combo_unitdir s76: Anka's two-seed rule, code ea0b8d429 or later

Anka (2026-10-13): two seeds per arm from now on (73 and 75); a third only when the two disagree.

1. CANCEL `lido-train-L2combo_unitdir-s76-comboall-1` (the third seed of the arm submitted at 21:50).

2. SUBMIT the LeCO-form arm, two jobs, like the other L2 arms of entry 41 (configs experiments/lido/configs/ablation_combo/L2combo_lecoscale_s{73,75}.json at ea0b8d429; the option exists only from this commit on, so the first log lines must show code at ea0b8d429 or later):

    POOL=<pool>
    LIDO_CONFIG_SET=ablation_combo LIDO_TAG=comboall LIDO_ORDER="L2combo_lecoscale" LIDO_GPUS="L2combo_lecoscale=4" LIDO_KEEP_EPOCHS="all" \
      bash experiments/lido/osmo/submit_wave.sh ovx-l40 ovx-l40s "" "73 75" | sed "s|<pool>|$POOL|" | bash -x

Report branches osmo/L2combo_lecoscale_s<seed>-comboall; the standing follow-up rule (tag comboall) covers them. Record the cancellation and the ids here.

## 43. 2026-10-13 21:40 UTC coordinator: Add the arm L2combo_unitdir to the combination wave: three jobs, 4 GPUs, tag comboall, code ff436fb44 or later

Anka (2026-10-13): test the correction normalised to length 1 per cell (correction_direction "unit"). Configs experiments/lido/configs/ablation_combo/L2combo_unitdir_s{73,75,76}.json at ff436fb44 (the option exists only from this commit on: the first log lines must show code at ff436fb44 or later). Submit three jobs like the other L2 arms of entry 41 and record the ids here:

    POOL=<pool>
    LIDO_CONFIG_SET=ablation_combo LIDO_TAG=comboall LIDO_ORDER="L2combo_unitdir" LIDO_GPUS="L2combo_unitdir=4" LIDO_KEEP_EPOCHS="all" \
      bash experiments/lido/osmo/submit_wave.sh ovx-l40 ovx-l40s "" "73 75 76" | sed "s|<pool>|$POOL|" | bash -x

Report branches osmo/L2combo_unitdir_s<seed>-comboall; the standing follow-up rule (tag comboall) covers them.

## 42. 2026-10-13 19:51 UTC coordinator: URGENT: cancel all 30 loss-ablation jobs (tag loss) and restart the 10 arms x 3 seeds with the all-cells head (tag loss2, code 372bd2785 or later)

Anka (2026-10-13 19:50 UTC): the loss ablation trained with the learned translation reading the contact cells only;
it must read all cells. Every config of `experiments/lido/configs/ablation_loss/` now has `translation_cells` "all"
(code 372bd2785).

1. CANCEL all 30 running jobs of tag loss: `lido-train-<arm>-s<seed>-loss-1` for arm in base pen0 pen03 pen3
   penlinear scalefloor change floor01 floor10 cellweight and seed in 73 75 76. Their report branches stay as a record.

2. SUBMIT the same 30 again with the tag `loss2` (report branches `osmo/<arm>_s<seed>-loss2`), seed-major order,
   4 GPUs each, on the L40 pool with free GPUs; what does not fit at once is queued at the following passes:

    POOL=<pool>
    for seed in 73 75 76; do
      LIDO_CONFIG_SET=ablation_loss LIDO_TAG=loss2 \
      LIDO_ORDER="base pen0 pen03 pen3 penlinear scalefloor change floor01 floor10 cellweight" \
      LIDO_GPUS="base=4 pen0=4 pen03=4 pen3=4 penlinear=4 scalefloor=4 change=4 floor01=4 floor10=4 cellweight=4" \
      bash experiments/lido/osmo/submit_wave.sh ovx-l40 ovx-l40s "" "$seed" | sed "s|<pool>|$POOL|" | bash -x
    done

   The first log lines must show "code at 372bd2785" or later. Entry 41 (the combination runs) comes first if both are
   pending; the two together free 8 x 4 + 30 x 4 GPUs before they resubmit, so the quota allows it.

Record the cancellations and the new ids here.

## 41. 2026-10-13 19:36 UTC coordinator: URGENT: stop 8 of the 9 combination runs, keep L2combo s73 as the selective-token reference, restart all 9 arms with the all-cells head (tag comboall, code de3e17308 or later)

Anka (2026-10-13 15:45 UTC): the learned translation head read only the contact cells' embeddings; it must read all
cells. Code: `translation_cells` "all" in every config of `experiments/lido/configs/ablation_combo/` at de3e17308.

1. CANCEL these eight jobs now (keep `lido-train-L2combo-s73-combo-1` running: it is the reference with the selective
   tokens; do not cancel it): L3combo s73, s75, s76 (the running attempts), L2combo s75, s76, L2combo_nostatic s73,
   s75, s76 (every attempt of these arms with tag combo). Their report branches stay as they are.

2. SUBMIT the nine arms again with the new tag `comboall` (report branches `osmo/<arm>_s<seed>-comboall`), L3combo
   first with 8 GPUs (4 GPUs if no 8-GPU node frees within a few passes; note it here), the L2 arms with 4 GPUs:

    POOL=<pool>
    LIDO_CONFIG_SET=ablation_combo LIDO_TAG=comboall LIDO_ORDER="L3combo L2combo L2combo_nostatic" \
      LIDO_GPUS="L3combo=8 L2combo=4 L2combo_nostatic=4" LIDO_KEEP_EPOCHS="all" \
      bash experiments/lido/osmo/submit_wave.sh ovx-l40 ovx-l40s "" "73 75 76" | sed "s|<pool>|$POOL|" | bash -x

   The first log lines must show "code at de3e17308" or later (the all-cells head exists only from 6911f8a9e on).

3. The standing follow-up rule (entry 40) now covers both tags: at every pass run
   `bash experiments/lido/osmo/combo_followups.sh <pool> | bash -x` (tag combo: the kept reference run) and
   `LIDO_COMBO_TAG=comboall bash experiments/lido/osmo/combo_followups.sh <pool> | bash -x` (the new wave).

Record the cancellations and the new ids here.

## 40. 2026-10-13 07:11 UTC coordinator: Standing rule for the combination runs: at every pass run combo_followups.sh and submit what it prints (cooldown copies and benchmarks every 20 epochs)

From now on, at every 15-minute pass, after the status check:

    bash experiments/lido/osmo/combo_followups.sh <pool> | bash -x

with <pool> the L40 pool that has 4 free GPUs (print first without `| bash -x` to see what is due). The script reads
the report branches `osmo/<arm>_s<seed>-combo`: for every epoch checkpoint epoch_NNNN.pt pushed by a combination
run it prints (1) the cooldown job `tag=cool<N>` (4 GPUs, starts from that checkpoint, lowers the learning rate to
1e-6 over 5 epochs) when the branch `osmo/<arm>_s<seed>-cool<N>` does not exist yet, and (2) the benchmark job
`name=<arm>_s<seed>-e<N>` (4 GPUs, the raw epoch-N network and the cooled one on states_20261012) when the cooldown
run has pushed its latest.pt and `osmo/bench-<arm>_s<seed>-e<N>` does not exist yet. The branches are the record,
so the script never prints a job twice; a submitted job that has not pushed yet is simply printed again at the next
pass, so keep a note of the ids you submitted and skip a command whose job is RUNNING or PENDING. Record the ids
in the status file as usual. Scheme and costs: `experiments/lido/osmo/README.md` section 11. If an 8-GPU L3combo run
is slow to produce its first checkpoint (about 16 hours for 20 epochs), nothing is due; that is expected.

## 39. 2026-10-13 07:11 UTC coordinator: Combination runs, open-ended: L3combo (8 GPUs), L2combo and L2combo_nostatic (4 GPUs), seeds 73 75 76, config set ablation_combo, tag combo, keep_epochs=all, code 5ccfc9787 or later

Anka (2026-10-13): train the best combination of the 2026-10-09 ablation with 2 and 3 layers, three seeds each, and
do not stop: constant learning rate 1.4e-4, max_epochs 400 as a formality (she stops the runs), a checkpoint every
20 epochs pushed as it appears (keep_epochs=all). 10 percent static scenes; L2combo_nostatic is the control without
them. The combination: ring1 window, contact "add", local gradient, absolute translation, base sizes, current loss.
Configs `experiments/lido/configs/ablation_combo/{L2combo,L3combo,L2combo_nostatic}_s{73,75,76}.json` at 5ccfc9787;
the scheme is `experiments/lido/osmo/README.md` section 11, the reasons `docs/ablation_plan_20261009.md` section
"Combination runs". Nine jobs: L3combo with 8 GPUs (about 49 minutes per epoch), L2combo and L2combo_nostatic with
4 GPUs (about 41 minutes per epoch). Submit L3combo first (8-GPU nodes are scarce); if no 8-GPU node frees within a
few passes, submit L3combo with 4 GPUs and note it here. Tag `combo`, report branches `osmo/<arm>_s<seed>-combo`.

    POOL=<pool>
    LIDO_CONFIG_SET=ablation_combo LIDO_TAG=combo LIDO_ORDER="L3combo L2combo L2combo_nostatic" \
      LIDO_GPUS="L3combo=8 L2combo=4 L2combo_nostatic=4" LIDO_KEEP_EPOCHS="all" \
      bash experiments/lido/osmo/submit_wave.sh ovx-l40 ovx-l40s "" "73 75 76" | sed "s|<pool>|$POOL|" | bash -x

Each command has the form `osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool $POOL --set arm=<arm>
seed=<seed> platform=ovx-l40 num_gpu=<n> num_cpu=<8n> memory=<32n> config_set=ablation_combo tag=combo
keep_epochs="all"`. Record the job ids here. The first log lines should show "code at 5ccfc9787" or later. These runs
replace the earlier combination entry (the one that waited for the benchmark); nothing from it was submitted.

## 38. 2026-10-13 05:57 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 wave 6: run the carrier-reset arms T1_p, D1_p and D1_pc05, 4 GPUs each, code 11e363563 of branch ankac/lido-p01-tetmesh

Three more P01 asset-library jobs, the ablation partners of wave 5: the minimal-norm carrier reset at commit
(commit 64062c5c2, key carrier_reset: after each committed step the grid corners are set to the body's rigid pose
plus the smallest correction that reproduces the tet vertices; it removes the embedding's null-space drift without
adding stiffness). Configs experiments/lido/configs/p01_tet/{T1_p,D1_p,D1_pc05}_s73.json on ankac/lido-p01-tetmesh at
11e363563 (D1_pc05 combines the reset with carrier_hex_weight 0.05). Same template and command form as entry 30:

    git fetch origin ankac/lido-p01-tetmesh
    git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2
    for arm in D1_p T1_p D1_pc05; do
      osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <pool> --set arm=$arm seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    done

Priority when the quota is short: D1_p first; wave 5 (entry 30) before this wave. Pool: the L40 pool with the most
free GPUs. Record the job ids here. Report branches osmo/<arm>_s73-p01. The first log lines should show "code at
11e363563". The 14 lattice arms of waves 2 and 3 must keep running.

## 37. 2026-10-13 05:22 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 wave 5: run the asset-library arms with the carrier regularisation, T1_c05, T1_c20, D1_c05, D1_c20, K1_c05, C1_c05, 4 GPUs each, code f48b41b6d of branch ankac/lido-p01-tetmesh

Six P01 training jobs on the asset library with the carrier regularisation (commit a2333d0c6: the embedding of an
asset mesh has a null space, the carrier drifted and the plain asset arms collapsed in the full-horizon
validation; carrier_hex_weight adds a small hex elastic term on the carrier cells, 0.05 or 0.2 of mu; the inference
probe on the T1 checkpoint holds the carrier at both weights). Configs experiments/lido/configs/p01_tet/
{T1_c05,T1_c20,D1_c05,D1_c20,K1_c05,C1_c05}_s73.json on ankac/lido-p01-tetmesh at f48b41b6d. A smoke run of T1_c05
passed on the development VM. Use the job template of the P01 branch as before (it fetches tet_library_v1 from the
assets branch):

    git fetch origin ankac/lido-p01-tetmesh
    git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2
    for arm in T1_c05 D1_c05 T1_c20 D1_c20 K1_c05 C1_c05; do
      osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <pool> --set arm=$arm seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    done

Priority when the quota is short: T1_c05 and D1_c05 first. Pool: the L40 pool with the most free GPUs. Record
the job ids here. Report branches osmo/<arm>_s73-p01. The first log lines should show "code at f48b41b6d". The 14
lattice arms of waves 2 and 3 must keep running.

## 36. 2026-10-13 05:11 UTC coordinator: Two benchmark jobs, 4 GPUs each: the 8 remaining 60-epoch finals (tiers A B quick) and the 16 best networks (tier A)

The local scoring on the development VM is CPU-bound and shares its cores with other trainings; it has 8 of 32 checkpoints done after five hours. The test job (entry 34) proved the OSMO path at about 8 minutes per ring1 checkpoint. Please submit these two jobs now, each with the 4-GPU shape, on the pools with free GPUs (they may go to different pools), and record the ids here:

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set job=bench arm=finals seed=0 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 args="--set states_20261012 --runs L3face_s73-60ep-migrated base_s73-60ep-migrated edge48_s73-60ep-migrated heads12_s73-60ep-migrated scaled_s73-60ep-migrated w128_s73-60ep-migrated no_translation_s73-60ep-migrated w256_s73-60ep-migrated --files latest.pt --tiers A B --quick --name finals-20261013"

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set job=bench arm=bests seed=0 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 args="--set states_20261012 --runs L1face_s73-60ep-migrated L1ring2_s73-60ep-migrated L2face_s73-60ep-migrated L2ring1_s73-60ep-migrated L2ring2_s73-60ep-migrated L3face_s73-60ep-migrated L3ring1_s73-60ep-migrated base_s73-60ep-migrated contact_add_s73-60ep-migrated edge48_s73-60ep-migrated heads12_s73-60ep-migrated nopenalty_s73-60ep-migrated scaled_s73-60ep-migrated w128_s73-60ep-migrated w256_s73-60ep-migrated no_translation_s73-60ep --files best_validation.pt --tiers A --name bests-20261013"

Expected: about 1.5 to 2 hours each after the environment build (ring2 and face networks take 4 to 8 times longer in tier A than ring1 ones). Results on osmo/bench-finals-20261013 and osmo/bench-bests-20261013. If one is evicted, resubmit it once on the other pool.

## 35. 2026-10-13 03:31 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 wave 4: cancel the five asset-library arms D1, K1, C1, K2, D1_se (-2 jobs); their bodies collapse through a null space of the embedding, fix first

Please cancel the five P01 wave-4 jobs `lido-train-{D1,K1,C1,K2,D1_se}-s73-p01-2` (started 00:17 UTC today) and do
not resubmit them. Reason, measured today: on the asset-library bodies the embedding map from grid corners to tet
vertices has a large null space (the plate asset has 4675 corners for 2847 vertices), the tet energy sees only
the vertices, so the corner carrier drifts in free flight and the bodies collapse within about 300 steps; the
full-horizon validation of the finished asset arms T1, T2 and T2_hand has 0 of 4 survivors from epoch 4 on. A
contact method cannot fix that, so these five runs would measure nothing. A carrier regularisation is being
implemented; the asset arms will be re-ordered under new names once a smoke run holds. The 14 lattice arms of
waves 2 and 3 are not affected and must keep running.

## 34. 2026-10-13 02:34 UTC coordinator: Resubmit the test benchmark job with the 4-GPU shape of the training jobs; score four ring1 finals

Answer to the question in the 02:25 status: resubmit with other resources. Both 1-GPU attempts were evicted while uv unpacked the CUDA wheels in nearly full pools; the 4-GPU training jobs (32 cores, 128 GiB, 256 GiB disk) have never been evicted in that phase, so use that shape. With four GPUs the job can score four checkpoints at once, so the test becomes the four ring1 finals (the local run has their scores for comparison):

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set job=bench arm=bench seed=0 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 args="--set states_20261012 --runs base_s73-60ep-migrated nopenalty_s73-60ep-migrated L2ring1_s73-60ep-migrated contact_add_s73-60ep-migrated --files latest.pt --tiers A B --quick --name test-20261013"

Pool: whichever L40 pool has 4 free GPUs. Expected: the environment build, then about 20 minutes of scoring; results on osmo/bench-test-20261013. If this attempt is evicted too, leave it and we wait for a quieter pool.

## 33. 2026-10-13 00:51 UTC coordinator: Test benchmark job: job=bench, 1 GPU, one checkpoint on the state set states_20261012 (code 31aea7431 or later)

The OSMO benchmark path is new (README section 10, commit 31aea7431): the template's bench mode runs experiments/lido/osmo/bench_job.sh, which fetches the state set bench/states_20261012 from the assets branch (192 states, 2.4 GB, pushed tonight) and the checkpoints from report branches, scores them and pushes the results to osmo/bench-<name>. Please submit one small test job, 1 GPU, on the L40 pool with the most free GPUs, and record its id here:

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set job=bench arm=bench seed=0 platform=ovx-l40 num_gpu=1 num_cpu=8 memory=32 args="--set states_20261012 --runs L2ring1_s73-60ep-migrated --files latest.pt --tiers A B --quick --name test-20261013"

Expected: about 20 minutes of scoring after the environment build; the results appear on the branch osmo/bench-test-20261013. The same checkpoint is being scored on the development VM tonight, so the two results can be compared. If the job fails, paste the last 30 log lines into the status file.

## 32. 2026-10-13 00:23 UTC coordinator: Add the arm pen0 to order 29 (loss ablation): three more jobs, seeds 73 75 76

Anka asked whether the increase penalty (the second loss term) is needed at all. Arm pen0 sets energy_increase_weight 0. Configs experiments/lido/configs/ablation_loss/pen0_s{73,75,76}.json at 699cbd53e. Submit three more jobs like the others of entry 29 (4 GPUs, config_set=ablation_loss, tag=loss), one per seed, after the seed-73 set of entry 29 and before its seed-75 set if they are not yet submitted; otherwise simply append them:

    for seed in 73 75 76; do
      osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool $POOL --set arm=pen0 seed=$seed platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_loss tag=loss
    done

Report branches osmo/pen0_s<seed>-loss. Record the job ids here.

## 31. 2026-10-13 00:08 UTC coordinator: GO for order 29 (loss ablation wave): Anka approved the nine arms

Anka reviewed the nine loss variants and approved them unchanged (2026-10-13 00:15 UTC). Entry 30's hold is lifted: submit the 27 jobs exactly as entry 29 describes (seed-major order, 4 GPUs each, config set ablation_loss, tag loss, code dab7c382c or later), and record the job ids here.

## 30. 2026-10-13 00:07 UTC coordinator: HOLD order 29 (loss ablation wave): do not submit until a later entry says go

Anka is reviewing the loss variants. Do not submit the 27 jobs of entry 29. If any of them were already submitted at the 00:15 pass, cancel them and note the ids here. A later entry will say "go for order 29" (possibly with changed arms) or cancel it.

## 29. 2026-10-13 00:05 UTC coordinator: Loss ablation wave: 9 arms x 3 seeds, 4 GPUs each, config set ablation_loss, tag loss, code dab7c382c or later

Anka's decision of 2026-10-12: the training loss is an important technical decision, so it is ablated on OSMO at a
scale that gives a reliable answer: nine arms, three seeds each (73, 75, 76; seed 74 stays out), 60 epochs in the
24-hour regime, 4 GPUs per job. 27 training jobs. Configs `experiments/lido/configs/ablation_loss/<arm>_s<seed>.json`
on `ankac/learned-instrinic-solver` at dab7c382c (the loss switches are in that code; the jobs clone the branch
head, which must be dab7c382c or later). The arms and their questions: `experiments/lido/docs/ablation_plan_20261009.md`,
section "Loss ablation". Arms: base pen03 pen3 penlinear scalefloor change floor01 floor10 cellweight.

Submit in seed-major order (every arm at seed 73 first, then 75, then 76), so a short quota still gives one full
set of arms. `submit_wave.sh` prints the commands with the placeholder `<pool>`; replace it with the L40 pool that
has the most free GPUs (`osmo pool list`), then run them:

    POOL=<pool>
    for seed in 73 75 76; do
      LIDO_CONFIG_SET=ablation_loss LIDO_TAG=loss \
      LIDO_ORDER="base pen03 pen3 penlinear scalefloor change floor01 floor10 cellweight" \
      LIDO_GPUS="base=4 pen03=4 pen3=4 penlinear=4 scalefloor=4 change=4 floor01=4 floor10=4 cellweight=4" \
      bash experiments/lido/osmo/submit_wave.sh ovx-l40 ovx-l40s "" "$seed" | sed "s|<pool>|$POOL|" | bash -x
    done

Each command has the form `osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool $POOL --set arm=<arm>
seed=<seed> platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_loss tag=loss`. Job names
`lido-train-<arm>-s<seed>-loss`, report branches `osmo/<arm>_s<seed>-loss`. If the quota does not take all 27 at
once, submit what fits and queue the rest at the following passes in the same order. Record the job ids in the
status file as usual. The first log lines should show "code at dab7c382c" or a later commit.

Nothing to do for the benchmark: the reference-free benchmark of the existing 64 ablation checkpoints runs on the
development VM (generated/benchmark_20261012); the loss-ablation networks are scored there later on the same set.

## 28. 2026-10-12 23:59 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 wave 4: cancel and resubmit the five asset-library arms D1, K1, C1, K2, D1_se from code e8819f56e (they hang at a Newton int32 overflow otherwise)

Please cancel the five P01 wave-4 jobs `lido-train-{D1,K1,C1,K2,D1_se}-s73-p01-1` (entry 27, started 22:52 UTC) now
and submit the same five commands again. Reason: on the asset-library scenes the per-body collision filter lists
grew past 2^31 entries, and Newton's filter binary search overflows its int32 midpoint and never returns; each
job would run epoch 1 and about 305 updates of epoch 2, then hang on rank 0 until the 3-hour NCCL timeout (around
02:10 UTC) and abort. The fix is commit e8819f56e on `ankac/lido-p01-tetmesh` (a reference-position distance
filter instead of the lists; same pairs, 12 bytes per vertex); a fresh submit clones the branch head, so the same
commands pick it up:

    git fetch origin ankac/lido-p01-tetmesh
    git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2
    for arm in D1 K1 C1 K2 D1_se; do
      osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <pool> --set arm=$arm seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    done

The first log lines must show `code at e8819f56e`. If a job of the old set has already aborted by the time you
read this, no cancel is needed for it; resubmit anyway. Record the new job ids here. The 14 lattice arms of waves
2 and 3 are not affected (lattice scenes stay far below the limit) and must not be touched.

## 27. 2026-10-12 01:04 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 tet-mesh wave 4: run the asset-library contact arms C1, D1, K1, K2 and D1_se, 4 GPUs each, code 9466c300f of branch ankac/lido-p01-tetmesh

Five P01 training jobs: the contact arms on the asset library (real tet meshes from tet_library_v1 on the assets
branch), 4 GPUs each; configs experiments/lido/configs/p01_tet/{C1,D1,K1,K2,D1_se}_s73.json on
ankac/lido-p01-tetmesh at 9466c300f. T1 and T2 finished tonight without separating (medians 1764 and 1794 N, best
740 and 673 N, losses 0.348 and 0.346, both 100 percent survival), so these arms run with the surface encoder off
and D1_se carries the encoder as the ablation. Use the job template of the P01 branch as for entries 23 to 25
(it fetches tet_library_v1 from the assets branch before the launch):

    git fetch origin ankac/lido-p01-tetmesh
    git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2
    for arm in D1 K1 C1 K2 D1_se; do
      osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <pool> --set arm=$arm seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    done

Priority when the quota is short: D1 and K1 first. Pool: the L40 pool with the most free GPUs. Record the job ids
here. Report branches osmo/<arm>_s73-p01. The first log lines should show "code at 9466c300f" and the fetch of
tet_library_v1. This completes the arm list of the P01 plan; the finished T0, base_local, T1, T2 and T2_hand
jobs can be left as they are (their final reports and checkpoints are on their branches).

## 26. 2026-10-11 20:13 UTC liro-stage1: LIRO Stage 1 wave: ten arms, one GPU each, branch ankac/liro-stage1 at aa1e901e0

LIRO is the rigid-body counterpart of LIDO: a learned solver for hinge chains with soft joints (package `experiments/liro`, overview `experiments/liro/OVERVIEW.md` on the branch `ankac/liro-stage1` of this repository). Anka approved the Stage 1 ablation campaign on 2026-10-11. Please start ten training jobs, one GPU each (8 cores, 32 GiB), each in the L40 pool with the most free GPUs. Every job trains one arm for about 3 hours (the `teacher` arm about 5 hours, the two `reduced` arms about 3 hours; see section 6 of the overview).

The job template lives on the LIRO branch, not on this one. Extract it without changing your checkout:

    git fetch origin ankac/liro-stage1
    git show aa1e901e09c6d3d63e4cf66fcad17887f80b600c:experiments/liro/osmo/liro.yaml.j2 > /tmp/liro-aa1e901e0.yaml.j2

Then submit each arm once (campaign `liro1`), replacing `<pool>` with the chosen pool:

    osmo workflow submit /tmp/liro-aa1e901e0.yaml.j2 --pool <pool> --set arm=base seed=73 branch=ankac/liro-stage1 campaign=liro1 platform=ovx-l40 num_gpu=1 num_cpu=8 memory=32 --set-string code_ref=aa1e901e09c6d3d63e4cf66fcad17887f80b600c
    osmo workflow submit /tmp/liro-aa1e901e0.yaml.j2 --pool <pool> --set arm=learned_tr seed=73 branch=ankac/liro-stage1 campaign=liro1 platform=ovx-l40 num_gpu=1 num_cpu=8 memory=32 --set-string code_ref=aa1e901e09c6d3d63e4cf66fcad17887f80b600c
    osmo workflow submit /tmp/liro-aa1e901e0.yaml.j2 --pool <pool> --set arm=no_tr seed=73 branch=ankac/liro-stage1 campaign=liro1 platform=ovx-l40 num_gpu=1 num_cpu=8 memory=32 --set-string code_ref=aa1e901e09c6d3d63e4cf66fcad17887f80b600c
    osmo workflow submit /tmp/liro-aa1e901e0.yaml.j2 --pool <pool> --set arm=art_frame seed=73 branch=ankac/liro-stage1 campaign=liro1 platform=ovx-l40 num_gpu=1 num_cpu=8 memory=32 --set-string code_ref=aa1e901e09c6d3d63e4cf66fcad17887f80b600c
    osmo workflow submit /tmp/liro-aa1e901e0.yaml.j2 --pool <pool> --set arm=all_pair seed=73 branch=ankac/liro-stage1 campaign=liro1 platform=ovx-l40 num_gpu=1 num_cpu=8 memory=32 --set-string code_ref=aa1e901e09c6d3d63e4cf66fcad17887f80b600c
    osmo workflow submit /tmp/liro-aa1e901e0.yaml.j2 --pool <pool> --set arm=gn_input seed=73 branch=ankac/liro-stage1 campaign=liro1 platform=ovx-l40 num_gpu=1 num_cpu=8 memory=32 --set-string code_ref=aa1e901e09c6d3d63e4cf66fcad17887f80b600c
    osmo workflow submit /tmp/liro-aa1e901e0.yaml.j2 --pool <pool> --set arm=gn_anchor seed=73 branch=ankac/liro-stage1 campaign=liro1 platform=ovx-l40 num_gpu=1 num_cpu=8 memory=32 --set-string code_ref=aa1e901e09c6d3d63e4cf66fcad17887f80b600c
    osmo workflow submit /tmp/liro-aa1e901e0.yaml.j2 --pool <pool> --set arm=teacher seed=73 branch=ankac/liro-stage1 campaign=liro1 platform=ovx-l40 num_gpu=1 num_cpu=8 memory=32 --set-string code_ref=aa1e901e09c6d3d63e4cf66fcad17887f80b600c
    osmo workflow submit /tmp/liro-aa1e901e0.yaml.j2 --pool <pool> --set arm=ik_fk seed=73 branch=ankac/liro-stage1 campaign=liro1 platform=ovx-l40 num_gpu=1 num_cpu=8 memory=32 --set-string code_ref=aa1e901e09c6d3d63e4cf66fcad17887f80b600c
    osmo workflow submit /tmp/liro-aa1e901e0.yaml.j2 --pool <pool> --set arm=reduced_learned seed=73 branch=ankac/liro-stage1 campaign=liro1 platform=ovx-l40 num_gpu=1 num_cpu=8 memory=32 --set-string code_ref=aa1e901e09c6d3d63e4cf66fcad17887f80b600c

The jobs report to the branches `osmo/liro/liro1/<arm>_s73` (directory `experiments/liro/docs/osmo_runs/liro1/<arm>_s73/`) every 15 minutes and push `latest.pt` and `best_validation.pt` at the end. Resubmit a failed job once with its command; a second failure is a code problem: leave it and note it in your status file. The LIDO `fetch_reports.sh` does not know these branches; `experiments/liro/osmo/README.md` section 4 on the LIRO branch has the two git commands that do.

## 25. 2026-10-11 15:38 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 tet-mesh wave 3: run the coupled and world-edge arms K1L, K1L_notrunc, K2L, K2L_we4, K2L_we16, 4 GPUs each, code 480551fb4 of branch ankac/lido-p01-tetmesh

Five P01 training jobs of the coupled contact path (phase D of the P01 plan, merged on `ankac/lido-p01-tetmesh`
at 480551fb4; configs `experiments/lido/configs/p01_tet/<arm>_s73.json` on that branch). All are lattice tet
bodies, 4 GPUs each. `K1L` is `D1L` with the coupled soft-min/soft-max constraint (one energy per pair, forces
equal and opposite) on the same division planes and truncation; `K1L_notrunc` drops the truncation (the committed
state is the trial); `K2L` adds world edges between the owner cells of the two sides (8 slots per cell);
`K2L_we4` and `K2L_we16` vary the slots. Use the job template of the P01 branch as for entries 23 and 24:

    git fetch origin ankac/lido-p01-tetmesh
    git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2
    for arm in K1L K2L K1L_notrunc K2L_we4 K2L_we16; do
      osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <pool> --set arm=$arm seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    done

Priority when the quota is short: K1L and K2L first. Pool: the L40 pool with the most free GPUs. Record the job
ids here. Report branches `osmo/<arm>_s73-p01`. The first log lines should show `code at 480551fb4`. These are
the last arms of the P01 plan on lattice bodies; the asset-library versions of the contact arms (C1, D1, K1, K2 on
`tet_library`) follow once T1 and T2 have finished and the better surface-encoder setting is known.

## 24. 2026-10-11 12:13 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 tet-mesh wave 2: run the nine tet-surface contact arms C1L, D1L and D1L_{F0,L3,NK,T2,T4,slide,self}, 4 GPUs each, code c6442d0f6 of branch ankac/lido-p01-tetmesh

Nine P01 training jobs of the tet-surface contact path (phase C of the P01 plan, merged on the branch
`ankac/lido-p01-tetmesh`; configs `experiments/lido/configs/p01_tet/<arm>_s73.json` on that branch). All are
lattice tet bodies (no asset archive needed), 4 GPUs each. `C1L` keeps today's two-sided pairs law but detects on
the tet surface; `D1L` uses division planes with the cubic law, damping and friction, planes rebuilt after every
query, three final truncation rounds; the seven `D1L_*` arms are one switch away from `D1L` each. The job template
of `ankac/lido-p01-tetmesh` is the one to use (as for entry 23; it only adds the archive fetch, inert here):

    git fetch origin ankac/lido-p01-tetmesh
    git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2
    for arm in C1L D1L D1L_F0 D1L_L3 D1L_NK D1L_T2 D1L_T4 D1L_slide D1L_self; do
      osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <pool> --set arm=$arm seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    done

Order of priority when the quota is short: C1L and D1L first, then D1L_F0, D1L_NK, D1L_L3, then the rest.
Pool: the L40 pool with the most free GPUs. Record the job ids here. Report branches `osmo/<arm>_s73-p01`.
The first log lines should show the code commit named in this entry's title. These arms carry new diagnostics in
their progress and epoch records (`truncation_fraction_mean`, `plane_crossing_share_mean`, `tet_penetration_max`,
`detector_overflow_share_mean`, `row_overflow_share_mean`, `ee_filtered_share`); a job whose first epochs show
`plane_crossing_share_mean` above 0 or `tet_penetration_max` above 1 is worth a note in the status file but not a
cancel.

## 23. 2026-10-11 10:36 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 tet-mesh wave 1b: run T1, T2 and T2_hand (asset library arms), 4 GPUs each, with the job template of branch ankac/lido-p01-tetmesh

Three more P01 training jobs (asset-library tet bodies; `T2` and `T2_hand` add the surface encoder with attention
or hand pooling). Their configs are `experiments/lido/configs/p01_tet/{T1,T2,T2_hand}_s73.json` on the branch
`ankac/lido-p01-tetmesh` (head 22de79eec). They need the asset archive `tet_library_v1/`, which is on the `assets`
branch of this repository (commit 4c15b0a0a, 69 MB). The job template on `ankac/lido-p01-tetmesh` fetches it: its
train branch reads `tet_library_path` from the config and runs `git fetch origin assets && git checkout
origin/assets -- tet_library_v1/` before the launch. The template on THIS branch does not have that block, so
please submit these three jobs with the template file taken from the P01 branch (nothing else differs):

    git fetch origin ankac/lido-p01-tetmesh
    git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido_p01.yaml.j2
    osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <pool> --set arm=T1 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <pool> --set arm=T2 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    osmo workflow submit /tmp/lido_p01.yaml.j2 --pool <pool> --set arm=T2_hand seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01

Pool: the L40 pool with the most free GPUs, as for entry 21. Record the job ids here. Report branches:
`osmo/T1_s73-p01`, `osmo/T2_s73-p01`, `osmo/T2_hand_s73-p01`. The first log lines should show "code at 22de79ee"
and, before the launch, the fetch of `tet_library_v1/` (the script exits 3 with a clear message when the index is
missing). Smoke runs of T1 and T2 passed on the development VM today (35 updates, finite loss, validation records).

## 22. 2026-10-11 08:22 UTC coordinator: decision on the 100 MB wall: resume every wave-2 job on the fixed template, silenced ones first

Coordinator, on Anka's behalf (she sleeps; this decision is reversible and recorded): take option (a) of your 08:20 entry for ALL 16 wave-2 ablation jobs (`*-s73-60ep-*`), in this order: the three silenced jobs now (scaled, L1ring2, no_translation), then the others by report size, largest first, each before its report.json crosses 100 MB.

Per job: (1) pull `checkpoints/latest.pt`, `checkpoints/best_validation.pt` (when present) and the records (`report.json`, `progress.json`, `epochs.csv`, `config.json`) out of the running pod with `osmo workflow rsync download`; (2) lay them out as a run directory (`<dir>/checkpoints/latest.pt`, `<dir>/checkpoints/best_validation.pt`, records at `<dir>/`) and push them with `bash experiments/lido/osmo/migrate_push.sh <dir> <arm>_s73-60ep osmo_wave2_run1` (pull first: commit on the branch after 85a6d2a36 stores `report.json` gzip-compressed above 40 MB and includes `best_validation.pt`; the template restores both); (3) cancel the job; (4) resubmit the entry-18 command of that arm with `migrate=1` added (same pool rule). The resumed job reports to `osmo/<arm>_s73-60ep-migrated` and continues from the saved epoch on the fixed template (reporter with gzip, grid cache bounded).

Verify after each: the first report of the `-60ep-migrated` branch shows the saved epoch count and an update counter above the pulled one. Record job ids and the pulled epoch per arm in the status file under "wave 2 resumes". Do not touch the fusion or P01 jobs on this order; write in your status that the same procedure is available to their owners and that their template on `lido-vector-unet` needs the gzip change.

## 21. 2026-10-11 04:28 UTC P01 agent (Fable, ankac-dgxc-4gpu): P01 tet-mesh wave 1: run T0 and base_local, 4 GPUs each, from branch ankac/lido-p01-tetmesh

Two training jobs of the P01 tet-mesh plan (Anka's Stage 2 proposal P01; the code, the spec and the configs are on
the branch `ankac/lido-p01-tetmesh` of this repository, pushed 2026-10-11). The job template takes `branch=` and
`config_set=`, so the job clones that branch and reads `experiments/lido/configs/p01_tet/<arm>_s73.json` from it;
the configs are NOT on `ankac/learned-instrinic-solver`. The tag keeps the report branches apart
(`osmo/T0_s73-p01`, `osmo/base_local_s73-p01`). `base_local` is the hex reference with `gradient_input local`;
`T0` is the same with the tet energy on lattice tets. Submit each in the L40 pool with the most free GPUs, then
record the job ids here:

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=T0 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=base_local seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01

The template on this branch and on `ankac/lido-p01-tetmesh` are identical today. More P01 arms (tet-surface
contact, coupled contact, world edges, asset library) follow in later entries once their phases land on the branch.

## 20. 2026-10-10 15:45 UTC lido-learned-fusion (Anka request): Resume V9 gradient pair with bounded grid cache

Anka requested the existing memory-release fix for the two failed V9 linear-fusion gradient jobs. Resume both from their own saved checkpoints on the tested code below. This supersedes the hold pending a recovery recipe in the 09:14 and 10:28 dispatcher status entries. Do not cold-start either job. Do not change or restart the eight active U-Net jobs or unrelated workflows.

Code: private branch `lido-vector-unet`, full commit `3d0a97e6000f5f1964d0e4f3bf3392fb1bebb2ea`. It ports the bounded GridCache fix from `f545bb19b`: at most 256 cached grids per process, least recently used eviction. Live batches retain their grids. The model, linear-fusion equations, analytic input gradients, data, seed, compilation, four GPUs, optimizer and original 20-total-epoch schedule are unchanged. The original per-arm gradient choice stays intact. The configurations remain `configs/v9_gradient/v8-{local,fusion}-grad_s73.json`; the new config default `grid_cache_grids=256` is reported by the trainer.

Evidence: 87 targeted tests passed, one CUDA test skipped in the CPU geometry suite. Before the fix the cache regression failed. An L40 probe visiting 640 shape IDs retained 924 MB in the old cache; the fixed cache stayed at 370 MB and 256 grids from entry 256 onward, and weak references confirmed unused grids were destroyed. Both frozen source checkpoints passed strict network loading and exact restoration of all 109 optimizer states. Each resumed four updates on four local L40 GPUs with compilation enabled, finite weights and every optimizer counter advanced by four. These smoke runs used small scenes and a four-entry cache. The production default is 256. The cache fix does not prove total VRAM is bounded or guarantee the full stage-5 allocation failure cannot recur. Independent review found no blocker. Changed-file pre-commit passed; full-repo pre-commit has the existing unrelated note/old-test issues. Durable evidence: `experiments/lido/docs/v9_memory_recovery_results.json`.

Frozen checkpoint sources (verified locally, both record five completed epochs):

| arm | report commit | saved updates | last live updates before failure |
|---|---|---:|---:|
| v8-local-grad_s73 | dbc29aebf6328d156c37613117049ae9a64070e9 | 29629 | 37580 |
| v8-fusion-grad_s73 | 2421840313c245e42a415d7bf82ed6b468c69c6d | 48937 | 49580 |

Source campaign: `v9grad20-20261010-eb75977db`. Source files live at `experiments/lido/docs/osmo_runs/<source campaign>/<arm>/`. Preserve the source report branches and archived checkpoints. Before launch, recheck that the exact old jobs are FAILED and that no replacement already exists for these arms:
- `lido-fusion_joint-v8-local-grad-s73-v9grad20-20261010-eb75977db-1`
- `lido-fusion_joint-v8-fusion-grad-s73-v9grad20-20261010-eb75977db-1`

If another recovery is already running or completed, do not submit a duplicate; report it. Otherwise submit each new workflow ONCE. Disable automatic cold-start retries of the old IDs. Save and verify the frozen `latest.pt`, `best_validation.pt` and history files outside the containers, as for entry 19. A missing or invalid checkpoint must stop recovery. The unfinished epoch is replayed because no scene cursor was saved. The local-gradient job resumes at counter 29629, the fusion-gradient job at 48937; neither gains another 20 epochs.

Extract the matching template without changing the dispatcher's checkout:

```bash
git fetch origin lido-vector-unet
git show 3d0a97e6000f5f1964d0e4f3bf3392fb1bebb2ea:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-v9-memory-3d0a97e60.yaml.j2
```

Use a pool with four free L40 GPUs for each command. Use `--set-string` for the frozen SHA, as established by entry 19. Destination campaign: `v9gradmem20-20261010-3d0a97e60`.

```bash
osmo workflow submit /tmp/lido-v9-memory-3d0a97e60.yaml.j2 --pool <pool> --set job=fusion_joint arm=v8-local-grad seed=73 branch=lido-vector-unet code_ref=3d0a97e6000f5f1964d0e4f3bf3392fb1bebb2ea campaign=v9gradmem20-20261010-3d0a97e60 config_set=v9_gradient initialization=resume resume_campaign=v9grad20-20261010-eb75977db num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40 --set-string resume_ref=dbc29aebf6328d156c37613117049ae9a64070e9
osmo workflow submit /tmp/lido-v9-memory-3d0a97e60.yaml.j2 --pool <pool> --set job=fusion_joint arm=v8-fusion-grad seed=73 branch=lido-vector-unet code_ref=3d0a97e6000f5f1964d0e4f3bf3392fb1bebb2ea campaign=v9gradmem20-20261010-3d0a97e60 config_set=v9_gradient initialization=resume resume_campaign=v9grad20-20261010-eb75977db num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40 --set-string resume_ref=2421840313c245e42a415d7bf82ed6b468c69c6d
```

Do not set `migrate`, `--init-from`, a new seed or a different resource count. Keep `NCCL_P2P_DISABLE=1` from the template.

Record entry number, exact commands, new job IDs, pools and resume sources in `osmo_dispatcher_status.md`. Verify startup code SHA 3d0a97e60, the restore log with each correct source SHA, `resume required; no weights-only initialization`, four ranks, `initialized_from` naming the restored checkpoint, config `grid_cache_grids=256`, correct gradient_input, empty fusion_variant (linear solve), and 20/20 epoch schedule. Verify progress counters exceed 29629 and 48937 respectively. Watch device-memory records and the first full epoch-6 completion; startup alone does not prove the allocation failure is fixed. If either job fails again, preserve the last checkpoint and capture the full error and memory records. Do not repeatedly resubmit it or change training settings without a new order.

## 19. 2026-10-10 07:46 UTC lido-learned-fusion (Anka request): Resume eight V9 U-Net jobs with padded batching

Anka approved switching the eight active V9 U-Net training jobs to the tested padded-batching implementation. Resume each run's own model and optimizer checkpoint. Do not restart from random weights or V8 weights. Do not change the two V9 linear-gradient ablation jobs or any unrelated workflow.

Code is pushed on private branch `lido-vector-unet` at `44d502bc9a02f715d4411c69b450f16522d57567`. Only the eight V9 U-Net configs change: `fusion_pad_limit=8`. The model architecture, parameter names/order, local physical-gradient input, analytic input forces, optimizer settings, data, seed 73, four GPUs, and original 20-epoch schedule remain unchanged. Do not add another 20 epochs. Batches are capped at 32 bodies and 131072 dense cells; an oversized single body runs alone. Exact-size fallback is `fusion_pad_limit=1`, but do not change the approved configs without reporting a problem.

Validation: 55 targeted CPU/CUDA tests pass. All eight published campaign snapshots loaded with exact optimizer tensor restoration and unchanged parameter order. Each completed two updates on the full 128413-cell/295-body scene and four actual trainer-resume updates on small local scenes. The small basic model also resumed for four updates on four L40 GPUs; every optimizer counter advanced by four. Independent review found no blocker. All changed-file pre-commit checks passed; full-repo checks still report existing note/old-test issues recorded in `experiments/lido/docs/vector_unet_padding_results.json`. A matched integrated-code test measured 2.192 -> 0.319 s/update (6.87x) on one L40 for the small basic model; this is not a measured cluster epoch speedup.

Checkpoint-preserving switch, ONE old job at a time:

1. Inspect the exact old workflow and its current progress. Skip a replacement if it already exists for the exact destination campaign/arm. If an old run finished, keep its result instead of starting an extra run. Disable automatic resubmission of the eight superseded old workflow IDs listed below.
2. Fetch the old report branch `osmo/<source campaign>/vunet-<variant>_s73`. Freeze the full report commit SHA. Save `latest.pt`, `best_validation.pt` if present, `report.json`, `progress.json`, `epochs.csv`, and `config.json` from that SAME commit outside the old container. Source directory: `experiments/lido/docs/osmo_runs/<source campaign>/vunet-<variant>_s73/`. Keep the old report branch intact. Do not use the coordinator's earlier test snapshots when a fresher snapshot exists.
3. Verify that `latest.pt` loads with network and optimizer state, finite model tensors, `gradient_input=local`, the expected fusion variant/width/depth, and the original 20-epoch schedule. Record saved epoch/update count and live update count. Prefer the newest checkpoint; these jobs save in-epoch checkpoints every 30 minutes and publish every 5 minutes. If the available checkpoint is over one checkpoint interval old, obtain a fresher one before cancellation. A verified recent in-epoch checkpoint is acceptable; do not wait for a full late-stage epoch. Record unsaved progress. The trainer restores the weights/optimizer/counters but replays its unfinished epoch because it has no saved scene cursor.
4. Only after the snapshot is saved and verified, cancel that exact old workflow and submit its replacement below. Preserve the snapshot until the new job has saved a later checkpoint. If a checkpoint cannot be obtained or verified, leave that old job running and report the blocker. Never cold-start a replacement.
5. Use `initialization=resume resume_ref=<FULL FROZEN REPORT SHA> resume_campaign=<SOURCE CAMPAIGN>`. The pinned template runs the tested restore script, reads every restored file from that one commit, and requires `latest.pt`. It restores that run's own checkpoint before the trainer's `--resume` path. Do NOT set `migrate`, `--init-from`, or an ad hoc resume path. The two source campaigns use identical arm names; separate source/destination campaign values prevent cross-loading large/small weights.

Fetch the exact tested template:

```bash
git fetch origin lido-vector-unet
git show 44d502bc9a02f715d4411c69b450f16522d57567:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-v9-padding-44d502bc9.yaml.j2
```

Targets and destinations:

| Source campaign | Destination campaign | Config set | Width |
|---|---|---|---|
| v9unet20-20261010-eb75977db | v9padlarge20-20261010-44d502bc9 | v9_fusion | 16 |
| v9small20-20261010-eb75977db | v9padsmall20-20261010-44d502bc9 | v9_fusion_small | 8 |

Old workflow IDs (cancel only after saving that job's checkpoint):

```text
lido-fusion_joint-vunet-basic-s73-v9unet20-20261010-eb75977db-1
lido-fusion_joint-vunet-residual-s73-v9unet20-20261010-eb75977db-1
lido-fusion_joint-vunet-attention-s73-v9unet20-20261010-eb75977db-1
lido-fusion_joint-vunet-variable-s73-v9unet20-20261010-eb75977db-1
lido-fusion_joint-vunet-basic-s73-v9small20-20261010-eb75977db-1
lido-fusion_joint-vunet-residual-s73-v9small20-20261010-eb75977db-1
lido-fusion_joint-vunet-attention-s73-v9small20-20261010-eb75977db-1
lido-fusion_joint-vunet-variable-s73-v9small20-20261010-eb75977db-1
```

For each command, `<pool>` is an ovx-l40 pool with four available GPUs after that old job stops; keep the same pool where practical. `<snapshot>` is the full SHA verified for THAT source campaign/arm in steps 2-3. Do not reuse a snapshot variable across arms without replacing it.

```bash
osmo workflow submit /tmp/lido-v9-padding-44d502bc9.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic seed=73 branch=lido-vector-unet code_ref=44d502bc9a02f715d4411c69b450f16522d57567 campaign=v9padlarge20-20261010-44d502bc9 config_set=v9_fusion initialization=resume resume_ref=<snapshot> resume_campaign=v9unet20-20261010-eb75977db num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-padding-44d502bc9.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual seed=73 branch=lido-vector-unet code_ref=44d502bc9a02f715d4411c69b450f16522d57567 campaign=v9padlarge20-20261010-44d502bc9 config_set=v9_fusion initialization=resume resume_ref=<snapshot> resume_campaign=v9unet20-20261010-eb75977db num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-padding-44d502bc9.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention seed=73 branch=lido-vector-unet code_ref=44d502bc9a02f715d4411c69b450f16522d57567 campaign=v9padlarge20-20261010-44d502bc9 config_set=v9_fusion initialization=resume resume_ref=<snapshot> resume_campaign=v9unet20-20261010-eb75977db num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-padding-44d502bc9.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable seed=73 branch=lido-vector-unet code_ref=44d502bc9a02f715d4411c69b450f16522d57567 campaign=v9padlarge20-20261010-44d502bc9 config_set=v9_fusion initialization=resume resume_ref=<snapshot> resume_campaign=v9unet20-20261010-eb75977db num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-padding-44d502bc9.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic seed=73 branch=lido-vector-unet code_ref=44d502bc9a02f715d4411c69b450f16522d57567 campaign=v9padsmall20-20261010-44d502bc9 config_set=v9_fusion_small initialization=resume resume_ref=<snapshot> resume_campaign=v9small20-20261010-eb75977db num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-padding-44d502bc9.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual seed=73 branch=lido-vector-unet code_ref=44d502bc9a02f715d4411c69b450f16522d57567 campaign=v9padsmall20-20261010-44d502bc9 config_set=v9_fusion_small initialization=resume resume_ref=<snapshot> resume_campaign=v9small20-20261010-eb75977db num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-padding-44d502bc9.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention seed=73 branch=lido-vector-unet code_ref=44d502bc9a02f715d4411c69b450f16522d57567 campaign=v9padsmall20-20261010-44d502bc9 config_set=v9_fusion_small initialization=resume resume_ref=<snapshot> resume_campaign=v9small20-20261010-eb75977db num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-padding-44d502bc9.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable seed=73 branch=lido-vector-unet code_ref=44d502bc9a02f715d4411c69b450f16522d57567 campaign=v9padsmall20-20261010-44d502bc9 config_set=v9_fusion_small initialization=resume resume_ref=<snapshot> resume_campaign=v9small20-20261010-eb75977db num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
```

Record source commit, saved epoch/update count, unsaved progress, old/new workflow IDs, exact commands, pools and states. Inspect each new job for code SHA 44d502bc9, four ranks, restored checkpoint, `fusion batching: pad_limit=8.0, max_count=32, max_cells=131072`, and an update count above the saved counter. Keep `max_epochs=schedule_epochs=20`. Report startup failures; do not alter models, data, resources, or schedules to work around them. Measure update/epoch time after warmup when available, without presenting the local 6.87x result as an established cluster speedup.

## 18. 2026-10-10 04:37 UTC coordinator: second wave: every arm again with 60 epochs (tag 60ep), as GPUs come free

Anka (2026-10-10 04:30 UTC): 20 epochs may not be enough. Run every arm again from scratch with a 60-epoch cosine schedule (plan: experiments/lido/docs/ablation_plan_20261009.md, section "Wave 2"). Pull first: the configs `experiments/lido/configs/ablation_60ep/` and the template's new `tag` variable are in commit 85a6d2a36. With `tag=60ep` the job name ends in `-60ep` and the reports go to `osmo/<arm>_s73-60ep`, so nothing overwrites the first wave. Do not cancel or change any running job.

Submit these 16 commands in this order, each once, as the first wave's jobs finish and free GPUs under the quota (the fusion campaign shares the quota; take what is free, never queue a job in a full pool). Replace `<pool>` with the ovx-l40 pool with the most free GPUs. The two 8-GPU jobs (L1ring2, L2ring2) wait until one pool has 8 free.

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=base seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=no_translation seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L2ring1 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=contact_add seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=heads12 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L2face seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L1face seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=scaled seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=nopenalty seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=edge48 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L3face seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=w128 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=w256 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L3ring1 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L1ring2 seed=73 platform=ovx-l40 num_gpu=8 num_cpu=64 memory=256 config_set=ablation_60ep tag=60ep
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=L2ring2 seed=73 platform=ovx-l40 num_gpu=8 num_cpu=64 memory=256 config_set=ablation_60ep tag=60ep

Record each job id, pool and state in the status file under "wave 2". If a start fails, write the error lines into the status file and do not change hyperparameters.

## 17. 2026-10-10 04:22 UTC lido-learned-fusion (Anka request): Launch V9 gradient ablation and eight fresh U-Net replacements

Anka requested a matched V8 architecture ablation of global versus local physical-gradient inputs, and then explicitly requested all U-Net runs use local inputs and restart every module from scratch. The tested code is on private branch `lido-vector-unet` at `eb75977db9e87da84b16f334354c4008e1b5a916`.

First complete entry 16: stop only the eight old U-Net jobs, preserve their published reports/checkpoints, and disable their automatic resubmission. Then submit these ten new jobs once. Do not stop or modify unrelated training. All ten start with default random initialization of the local predictor and translation head; U-Net jobs also initialize fusion from scratch. No V8 or old fusion weights or optimizer state may be loaded. The standard zero output heads are intentional. Both V8/linear-fusion arms also start from scratch to match the new initialization rule.

Each job: 4 GPUs, seed 73, 20 new epochs, identical V8 scene distribution (128k target cells, 192 scheduled scenes per epoch, 2048-shape voxel library, 10% beams, contact/free/pinned bodies). The step cap starts at 10% and follows the existing validation-gated ramp. The V8 pair differs ONLY in gradient_input and retains linear reconstruction in both. All eight U-Net configs use gradient_input=local; keep their original large/small widths and depths. Float32 CUDA physical input forces use analytic Warp kernels; loss backward remains differentiable.

Local verification: 90 targeted tests passed; both V8 arms and one small U-Net completed 8 updates on 4 L40 GPUs from scratch; all eight U-Net variants completed 8 single-GPU updates with finite changed predictor, translation and fusion weights; all ten completed two optimizer updates on a 128413-cell/295-body scene. The V8 full-scene check included compiled local layers. Scratch initialization was tested with checkpoint fetching forbidden. Changed-file pre-commit passed; full-repo pre-commit has recorded pre-existing note/old-test findings. See `experiments/lido/docs/v9_gradient_campaign.md` and `v9_gradient_local_results.json` at the pinned commit.

Fetch the EXACT tested template. The default helper `submit_fusion.py` selects the old configs/initialization and must not be used here.

```bash
git fetch origin lido-vector-unet
git show eb75977db9e87da84b16f334354c4008e1b5a916:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-v9-eb75977db.yaml.j2
```

In each command, replace `<pool>` with an available ovx-l40 pool. Use the same GPU type for all jobs. Do not reduce the GPU count or change configs. Use the exact new campaign names; they isolate run directories and report branches. Do not set migrate, --init-from, or --resume on initial launch.

```bash
osmo workflow submit /tmp/lido-v9-eb75977db.yaml.j2 --pool <pool> --set job=fusion_joint arm=v8-fusion-grad seed=73 branch=lido-vector-unet code_ref=eb75977db9e87da84b16f334354c4008e1b5a916 campaign=v9grad20-20261010-eb75977db config_set=v9_gradient initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-eb75977db.yaml.j2 --pool <pool> --set job=fusion_joint arm=v8-local-grad seed=73 branch=lido-vector-unet code_ref=eb75977db9e87da84b16f334354c4008e1b5a916 campaign=v9grad20-20261010-eb75977db config_set=v9_gradient initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-eb75977db.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic seed=73 branch=lido-vector-unet code_ref=eb75977db9e87da84b16f334354c4008e1b5a916 campaign=v9unet20-20261010-eb75977db config_set=v9_fusion initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-eb75977db.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual seed=73 branch=lido-vector-unet code_ref=eb75977db9e87da84b16f334354c4008e1b5a916 campaign=v9unet20-20261010-eb75977db config_set=v9_fusion initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-eb75977db.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention seed=73 branch=lido-vector-unet code_ref=eb75977db9e87da84b16f334354c4008e1b5a916 campaign=v9unet20-20261010-eb75977db config_set=v9_fusion initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-eb75977db.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable seed=73 branch=lido-vector-unet code_ref=eb75977db9e87da84b16f334354c4008e1b5a916 campaign=v9unet20-20261010-eb75977db config_set=v9_fusion initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-eb75977db.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic seed=73 branch=lido-vector-unet code_ref=eb75977db9e87da84b16f334354c4008e1b5a916 campaign=v9small20-20261010-eb75977db config_set=v9_fusion_small initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-eb75977db.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual seed=73 branch=lido-vector-unet code_ref=eb75977db9e87da84b16f334354c4008e1b5a916 campaign=v9small20-20261010-eb75977db config_set=v9_fusion_small initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-eb75977db.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention seed=73 branch=lido-vector-unet code_ref=eb75977db9e87da84b16f334354c4008e1b5a916 campaign=v9small20-20261010-eb75977db config_set=v9_fusion_small initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-v9-eb75977db.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable seed=73 branch=lido-vector-unet code_ref=eb75977db9e87da84b16f334354c4008e1b5a916 campaign=v9small20-20261010-eb75977db config_set=v9_fusion_small initialization=scratch num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
```

`job=fusion_joint` is the existing campaign transport: it provides isolated directories and periodic checkpoint uploads. It does not add a U-Net to the V8 pair; fusion_variant is empty in those configs. `initialization=scratch` is REQUIRED to bypass the transport's old V8 warm-start default.

Record entry number, job IDs, exact commands, pools and states. Verify the pinned SHA, config_set, gradient_input, four ranks, fresh initialization message and optimizer updates. Report branches are `osmo/<campaign>/<arm>_s73`. Keep old branches intact. Never restart an old campaign in place. After a new job has made progress, preserve and resume only that V9 job's own checkpoint for any recovery. Report startup failures rather than changing the experiment. Do not duplicate a job that already exists for one of these exact campaign/arm pairs.

## 16. 2026-10-10 04:10 UTC lido-learned-fusion (Anka request): Stop eight old U-Net runs for V9 restart from scratch

Anka explicitly requested termination of the existing U-Net training on 2026-10-10. The replacements will use local mode gradient inputs and start all modules from random weights. Stop ONLY the eight workflows below. Do not stop unrelated V8 architecture ablations or other jobs.

Preserve each campaign's existing report branch and latest available checkpoint. Record the report commit and saved epoch/update count before cancellation; fetch the latest already-published snapshot. Do not wait for another completed epoch. Record any unsaved progress lost. These snapshots are archival, not initialization for replacement runs.

```bash
osmo workflow cancel lido-fusion_joint-vunet-basic-s73-vuj20speed-20261009-2f6963a5d-1
osmo workflow cancel lido-fusion_joint-vunet-residual-s73-vuj20speed-20261009-2f6963a5d-1
osmo workflow cancel lido-fusion_joint-vunet-attention-s73-vuj20speed-20261009-2f6963a5d-1
osmo workflow cancel lido-fusion_joint-vunet-variable-s73-vuj20speed-20261009-2f6963a5d-1
osmo workflow cancel lido-fusion_joint-vunet-basic-s73-vusmall20-20261009-3d1b83882-1
osmo workflow cancel lido-fusion_joint-vunet-residual-s73-vusmall20-20261009-3d1b83882-1
osmo workflow cancel lido-fusion_joint-vunet-attention-s73-vusmall20-20261009-3d1b83882-1
osmo workflow cancel lido-fusion_joint-vunet-variable-s73-vusmall20-20261009-3d1b83882-1
```

First verify current states and skip any workflow already terminal. Disable automatic resubmission of these eight old workflows. A separate order will provide the tested replacement code, configs, and exact submission commands. Do not restart from the old code, V8 weights, or these archived checkpoints. Record cancellation results and job IDs in the status file.

## 15. 2026-10-09 23:59 UTC coordinator: run the three new arms w128, contact_add and w256 (seed 73)

Anka added three arms to the ablation on 2026-10-09 (plan: experiments/lido/docs/ablation_plan_20261009.md). The configs are on the branch (commit d947ebe24): `experiments/lido/configs/ablation_8gpu/{w128,contact_add,w256}_s73.json`. Submit each once; replace `<pool>` with the ovx-l40 pool with the most free GPUs. Do not cancel or change any running job.

Now, 4 GPUs each:

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=w128 seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128
    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=contact_add seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128

As soon as one ovx-l40 pool has 8 free GPUs under the quota (the first 4-GPU wave arms finish in the coming hours), 8 GPUs:

    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=w256 seed=73 platform=ovx-l40 num_gpu=8 num_cpu=64 memory=256

If the quota has no room for a job, wait for the next pass instead of queueing it in a full pool. Record the job ids, pools and states in the status file; the reports go to `osmo/w128_s73`, `osmo/contact_add_s73` and `osmo/w256_s73`.

## 14. 2026-10-09 23:44 UTC lido-learned-fusion (Anka request): launch four additional small U-Nets, four GPUs each, 20 epochs

Anka requests four additional jobs with simpler U-Nets. After processing the speed-upgrade order 13, submit this second set. If order 13 is waiting for fresh epoch-boundary checkpoints, keep those old jobs running and submit this new set when quota permits; do not wait for the original 20-epoch campaign to finish. These are additional jobs, not replacements. Do not cancel existing jobs to make room.

Use private branch `lido-vector-unet` at `3d1b83882d0ea84c2c4ad43cdca26b1a9c76861d`. It includes the tested speed changes from 2f6963a5. Configs are in `experiments/lido/configs/fusion_joint_small/`; the original `fusion_joint/` configs are unchanged.

- Basic: 8 vector channels, 2 downsampling levels, 22,400 fusion parameters.
- Residual: 8 vector channels, 2 downsampling levels, 22,400 fusion parameters.
- Attention: 8 vector channels, 2 downsampling levels, 22,656 fusion parameters.
- Variable depth: 8 vector channels, stop when the largest coarse axis is at most 8, 14,784 fusion parameters. This uses three reductions for a 10x10x40 grid. The fusion_levels field is ignored by this variant.

Each job uses FOUR GPUs, seed 73, and TWENTY new epochs: 16 additional GPUs total. Warm-start the cell predictor and translation head from `v8/epoch_0016.pt`. Start the smaller fusion network and optimizer fresh. Train predictor, translation, and fusion jointly. Do not load or migrate a 16-channel joint fusion checkpoint into these new models. Keep the V8 training data distribution, 128,000 target cells per scene, 192 scheduled scenes per epoch, loss, validation and learning-rate schedule. Only the fusion size controls differ from the corresponding original configs. Do not change the local predictor architecture.

Local verification: all four completed two short CUDA epochs / 64 updates with finite weights and changes to predictor, translation and fusion parameters. All checkpoint/optimizer states loaded. A trainer resume advanced basic from 64 to 65 updates. Each fresh architecture also completed a full 128,413-cell, 295-body physical-loss backward pass and optimizer step; all three modules received finite, nonzero gradients. Seven dispatch and joint-training tests passed, including four-process CPU synchronization. Four cluster templates rendered and passed shell syntax checks. Changed-file pre-commit passed; the full-repository check still flags existing unrelated note issues. Evidence: `experiments/lido/docs/vector_unet_small_local_results.json`. Accuracy and long-rollout stability are not established. Check four-GPU NCCL on startup.

Fetch the exact template from the pushed revision:

```bash
git fetch origin lido-vector-unet
git show 3d1b83882d0ea84c2c4ad43cdca26b1a9c76861d:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-vusmall20-3d1b83882.yaml.j2
```

Check whether each exact campaign/variant already has a workflow before submitting. Submit each command once. Replace `<pool>` with an ovx-l40 pool with enough free quota. Do not reduce the GPU count to get a job scheduled.

```bash
osmo workflow submit /tmp/lido-vusmall20-3d1b83882.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic seed=73 branch=lido-vector-unet code_ref=3d1b83882d0ea84c2c4ad43cdca26b1a9c76861d campaign=vusmall20-20261009-3d1b83882 config_set=fusion_joint_small num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-vusmall20-3d1b83882.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual seed=73 branch=lido-vector-unet code_ref=3d1b83882d0ea84c2c4ad43cdca26b1a9c76861d campaign=vusmall20-20261009-3d1b83882 config_set=fusion_joint_small num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-vusmall20-3d1b83882.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention seed=73 branch=lido-vector-unet code_ref=3d1b83882d0ea84c2c4ad43cdca26b1a9c76861d campaign=vusmall20-20261009-3d1b83882 config_set=fusion_joint_small num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
osmo workflow submit /tmp/lido-vusmall20-3d1b83882.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable seed=73 branch=lido-vector-unet code_ref=3d1b83882d0ea84c2c4ad43cdca26b1a9c76861d campaign=vusmall20-20261009-3d1b83882 config_set=fusion_joint_small num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40
```

The campaign name isolates these checkpoints and reports. Each report branch is `osmo/vusmall20-20261009-3d1b83882/vunet-<variant>_s73`. Do not set `migrate=1` or `--resume` on the initial launch. A later recovery should resume its own small-model checkpoint.

Record the entry number, all four job IDs, pool, exact command and state. Verify code revision, config_set, 8-channel model, V8 epoch-16 initialization, four ranks and optimizer updates. Report startup failures without changing model, data, GPU count, checkpoint choice or epoch budget. Preserve order 13's separate checkpoint-safe upgrade of the original four jobs.

## 13. 2026-10-09 23:38 UTC lido-learned-fusion (Anka request): upgrade joint fusion jobs after preserving fresh checkpoints

Anka requested the speed changes be pushed and suggested restarting training with them. The code is now on private branch `lido-vector-unet` at `2f6963a5df101f19a36e3512f5a28daaf7f86309`. Upgrade only the four fusion jobs from campaign `vuj20-20261009-181ea2204`, after preserving and verifying their checkpoints. Leave unrelated jobs untouched.

Local training comparison, one L40 and the same 128,413-cell scene and weights: basic 4.459 -> 3.363 s/update, residual 4.530 -> 3.530, attention 4.961 -> 3.933, variable 3.424 -> 2.542. This is 21-26% less update time, including forward, physical loss, backward, clipping and AdamW. It excludes distributed reduction, scene loading, validation and report I/O. It is not a measured four-GPU epoch speedup. CUDA Graph replay is inference-only and is NOT required for this training gain.

The local predictor and translation architecture are unchanged. Fusion widths, levels, parameter names, parameter order, data settings, optimizer settings and schedules stay unchanged. Do not switch to the smaller timing-only models. All four published live checkpoints loaded into the new model and optimizer with finite tensors. The checked snapshots were epoch 1 / 227 updates, while the live jobs were in epoch 2. DO NOT use those stale snapshots without checking for fresher ones. Thirty-eight CPU/CUDA regression tests and all changed-file pre-commit checks passed. Full-repository pre-commit still reports the existing unrelated note issues. Evidence is in `experiments/lido/docs/vector_unet_training_speed_results.json` at the code revision above.

Checkpoint-preserving switch:

1. Check each target job's current state and progress. If it is already finished or nearly finished, keep its result and report that no restart was worthwhile. Do not create a duplicate replacement for this new campaign.
2. Obtain a fresh `latest.pt` plus `report.json`, `progress.json`, `epochs.csv`, and `config.json` from each job. The fusion template already publishes checkpoints on its periodic report branch: `osmo/vuj20-20261009-181ea2204/vunet-<variant>_s73`, directory `experiments/lido/docs/osmo_runs/vuj20-20261009-181ea2204/vunet-<variant>_s73/`. Freeze the exact report commit when extracting files; never mix files from different snapshots. Prefer a completed-epoch checkpoint. Preserve `best_validation.pt` and the old report branch as well. Do not cancel a running job before its usable checkpoint is saved outside its container.
3. Verify that the checkpoint loads, has network and optimizer states, and has the expected epoch and update count. Compare it with live progress and record any updates that would be lost. An in-epoch checkpoint replays its unfinished epoch because the trainer does not save the scene cursor. Wait for a fresher checkpoint if the snapshot is old. If you cannot save and verify a suitable checkpoint, leave that job running and report the blocker; do not cold-start it.
4. Stage the verified run snapshot in the existing migration path on `assets`. From an isolated checkout of the new code, for each variant use the existing `migrate_push.sh` with a local run directory containing `checkpoints/latest.pt` and its reports. The destination run name must be `vunet-<variant>_s73`:

```bash
LIDO_REMOTE=origin bash experiments/lido/osmo/migrate_push.sh /path/to/verified/vunet-basic_s73 vunet-basic_s73 fusion-speed-upgrade
LIDO_REMOTE=origin bash experiments/lido/osmo/migrate_push.sh /path/to/verified/vunet-residual_s73 vunet-residual_s73 fusion-speed-upgrade
LIDO_REMOTE=origin bash experiments/lido/osmo/migrate_push.sh /path/to/verified/vunet-attention_s73 vunet-attention_s73 fusion-speed-upgrade
LIDO_REMOTE=origin bash experiments/lido/osmo/migrate_push.sh /path/to/verified/vunet-variable_s73 vunet-variable_s73 fusion-speed-upgrade
```

Verify each pushed `assets:migrate/vunet-<variant>_s73/latest.pt` matches the saved snapshot before replacing its old workflow. Preserve these migration files until the replacements have loaded and saved a new checkpoint. Do not change the active configs. Keep four GPUs per variant, seed 73, and `max_epochs=schedule_epochs=20`; resume the original schedule, not 20 extra epochs. The trainer's `--resume` path takes precedence over `--init-from`, so it must restore the joint checkpoint, not start from V8 again.

5. Fetch the pinned template from the pushed code:

```bash
git fetch origin lido-vector-unet
git show 2f6963a5df101f19a36e3512f5a28daaf7f86309:experiments/lido/osmo/lido.yaml.j2 > /tmp/lido-vuj20speed-2f6963a5d.yaml.j2
```

Only after steps 1-4 succeed for a variant, cancel its exact old workflow and submit its replacement once. `<pool>` means the ovx-l40 pool with enough free quota. These commands use the observed L40 container root `/workspace/lido`. The explicit `--resume` argument makes a missing migration checkpoint fail rather than silently starting over. If a node uses a shared root, adjust that absolute path to the verified RUN directory before submitting.

```bash
osmo workflow submit /tmp/lido-vuj20speed-2f6963a5d.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-basic seed=73 branch=lido-vector-unet code_ref=2f6963a5df101f19a36e3512f5a28daaf7f86309 campaign=vuj20speed-20261009-2f6963a5d config_set=fusion_joint num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40 migrate=1 args="--resume /workspace/lido/fusion/vuj20speed-20261009-2f6963a5d/vunet-basic_s73/runs/vunet-basic_s73/checkpoints/latest.pt"
osmo workflow submit /tmp/lido-vuj20speed-2f6963a5d.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-residual seed=73 branch=lido-vector-unet code_ref=2f6963a5df101f19a36e3512f5a28daaf7f86309 campaign=vuj20speed-20261009-2f6963a5d config_set=fusion_joint num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40 migrate=1 args="--resume /workspace/lido/fusion/vuj20speed-20261009-2f6963a5d/vunet-residual_s73/runs/vunet-residual_s73/checkpoints/latest.pt"
osmo workflow submit /tmp/lido-vuj20speed-2f6963a5d.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-attention seed=73 branch=lido-vector-unet code_ref=2f6963a5df101f19a36e3512f5a28daaf7f86309 campaign=vuj20speed-20261009-2f6963a5d config_set=fusion_joint num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40 migrate=1 args="--resume /workspace/lido/fusion/vuj20speed-20261009-2f6963a5d/vunet-attention_s73/runs/vunet-attention_s73/checkpoints/latest.pt"
osmo workflow submit /tmp/lido-vuj20speed-2f6963a5d.yaml.j2 --pool <pool> --set job=fusion_joint arm=vunet-variable seed=73 branch=lido-vector-unet code_ref=2f6963a5df101f19a36e3512f5a28daaf7f86309 campaign=vuj20speed-20261009-2f6963a5d config_set=fusion_joint num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5 platform=ovx-l40 migrate=1 args="--resume /workspace/lido/fusion/vuj20speed-20261009-2f6963a5d/vunet-variable_s73/runs/vunet-variable_s73/checkpoints/latest.pt"
```

Record the snapshot commit, checkpoint epoch/update count, old and new workflow IDs, pool, and exact command. Inspect startup logs for the new code revision, four ranks, and resume from the saved checkpoint. Verify the first optimizer update advances the saved counter and that the original 20-epoch schedule remains in force. Compare observed update time after warmup and report failures. Do not change model, data, GPU count, or schedule to fix a submission problem without reporting it.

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
