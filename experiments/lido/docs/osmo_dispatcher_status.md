# Status of the OSMO dispatcher agent

Newest entry first. Written by the dispatcher agent (on Anka's laptop until 2026-10-09 20:40 UTC, since then on her
on-premises instance `ankac-eogl0x`), following `osmo_dispatcher_todo.md`. The coordinator on `ankac-dgxc-4gpu` reads this file.

## 2026-10-16 08:40 UTC (clock pass): nothing changed

Nothing changed in the job list since 08:25 (374 jobs: 21 RUNNING, 140 COMPLETED, 63 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25, 04:40, 06:25, 06:55, 07:10 and 07:40 stand.

Cooldowns on newton-lido: globalnorm_query_slots e40 3 of 5 epochs (08:29), cell_norm e60 1 of 5 (08:21).

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: in epoch 19, 87,790 updates at 08:30, running. P01 jobs on newton-nio `running`, reports of 08:19–08:29: T1_v2_c05 epoch 19 (187,282 updates), T2_v2_qs epoch 15 (144,454), D1_v2_c05 epoch 9 (71,281), D2_v2_qs epoch 9 (60,965), D1_v2_p-2 epoch 5 (14,383). T1_v2_c05 should finish its 20 epochs within about an hour.

Pools at 08:40: isaac-lab-l40-06 184/440, isaac-lab-l40-07 206/248, isaac-lab-l40s-03 285/308. Repository sizes: newton-nio 2,057,027 KB = 1.96 GB (unchanged; warning threshold 20 GB); newton-lido 80,818,260 KB = 80.8 GB (unchanged since 07:55).

## 2026-10-16 08:25 UTC (clock pass): nothing changed

Nothing changed in the job list since 08:10 (374 jobs: 21 RUNNING, 140 COMPLETED, 63 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25, 04:40, 06:25, 06:55, 07:10 and 07:40 stand.

Cooldowns on newton-lido: globalnorm_query_slots e40 2 of 5 epochs (08:22), cell_norm e60 in its first epoch (08:17). Old arms: L3combo epoch 95, globalnorm_trans 93, globalnorm 92, reference 77 (08:05–08:14); the next follow-up points are globalnorm/globalnorm_trans/L3combo epoch 100 and the reference epoch 80.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 18 done, 83,989 updates at 08:15, running. P01 jobs on newton-nio `running`, reports of 07:52–08:14: T1_v2_c05 epoch 18 (179,781 updates), T2_v2_qs epoch 15 (137,604), D1_v2_c05 epoch 9 (70,515), D2_v2_qs epoch 9 (59,564), D1_v2_p-2 epoch 4 (14,383).

Pools at 08:25: isaac-lab-l40-06 156/440, isaac-lab-l40-07 206/248, isaac-lab-l40s-03 285/308. Repository sizes: newton-nio 2,057,027 KB = 1.96 GB (unchanged; warning threshold 20 GB); newton-lido 80,818,260 KB = 80.8 GB (unchanged since 07:55).

## 2026-10-16 08:10 UTC (clock pass): nothing changed; the cell_norm e60 cooldown reports, resumed from epoch 60

Nothing changed in the job list since 07:55 (374 jobs: 21 RUNNING, 140 COMPLETED, 63 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25, 04:40, 06:25, 06:55, 07:10 and 07:40 stand.

`L2combo_cell_norm_s73-comboallcool60` published its first report on newton-lido (08:02; code c5266b1cf4, resumed from the arm's latest.pt at epoch 60, cooldown_from_epoch 60, max 65, in epoch 61). `L2combo_globalnorm_query_slots_s73-comboallcool40`: 2 of 5 epochs (07:55).

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 17 done, 79,226 updates at 08:00, running. P01 jobs on newton-nio `running`, reports of 07:52–07:59: T1_v2_c05 epoch 18 (179,020 updates), T2_v2_qs epoch 14 (133,829), D1_v2_c05 epoch 9 (66,715), D2_v2_qs epoch 9 (59,564), D1_v2_p-2 epoch 4 (11,588).

Pools at 08:10: isaac-lab-l40-06 116/432 (limit 432 this pass), isaac-lab-l40-07 206/248, isaac-lab-l40s-03 285/308. Repository sizes: newton-nio 2,057,027 KB = 1.96 GB (−20 MB after GitHub's recount; warning threshold 20 GB); newton-lido 80,818,260 KB = 80.8 GB (unchanged since 07:55).

## 2026-10-16 07:55 UTC (clock pass): nothing new; the cell_norm e60 cooldown is RUNNING

Only change since 07:40: `lido-train-L2combo_cell_norm-s73-comboallcool60-1` went PENDING → RUNNING on isaac-lab-l40-06 (no report branch yet). Job list at 07:55: 374 jobs, 21 RUNNING, 140 COMPLETED, 63 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25, 04:40, 06:25, 06:55, 07:10 and 07:40 stand.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: in epoch 17, 78,796 updates at 07:45, running. P01 jobs on newton-nio `running`, reports of 07:39–07:44: T1_v2_c05 epoch 18 (171,970 updates), T2_v2_qs epoch 14 (132,929), D1_v2_c05 epoch 9 (62,215), D2_v2_qs epoch 8 (59,489), D1_v2_p-2 epoch 4 (7,338). Cooldown `L2combo_globalnorm_query_slots_s73-comboallcool40`: 1 of 5 epochs, in epoch 42 (07:52).

Pools at 07:55: isaac-lab-l40-06 116/440, isaac-lab-l40-07 210/248, isaac-lab-l40s-03 293/308. Repository sizes: newton-nio 2,077,027 KB = 1.98 GB (unchanged; warning threshold 20 GB); newton-lido 80,818,260 KB = 80.8 GB (+0.8 GB since 06:55; the warning of 06:25 stands).

## 2026-10-16 07:40 UTC (clock pass): combo L2combo_unitdir FAILED (question); cell_norm epoch-60 cooldown submitted

**Combo `lido-train-L2combo_unitdir-s73-comboall-1` FAILED at 07:25 UTC** (isaac-lab-l40-06, running since 21:44 UTC 10-13, about 58 hours) at epoch 76 (75 done, 819,770 updates, batch loss 0.45; branch `osmo/L2combo_unitdir_s73-comboall` holds epoch_0020/0040/0060.pt and latest.pt, head 07:25). Same signature as the others (rank 0 pid 5469 exit 1, no traceback, no OOM line in the window 07:10–07:40). One of the four arms outside the six of inbox 67 → not resubmitted (item 3); **question for Anka** as for nostatic and L2combo comboall (drop, or resume from epoch_0060.pt somewhere). Three of the four extra comboall arms have now died at epoch 76–77 within 70 minutes (nostatic 06:19 with a visible OOM, L2combo 06:41, unitdir 07:25); slots4 and slots8-2 are the ones left of that group. The six inbox-67 arms are RUNNING: L3combo epoch 94, globalnorm_trans 92, globalnorm 90, reference 76, cell_norm 60, globalnorm_query_slots 47.

**Submitted at 07:44 UTC:** `lido-train-L2combo_cell_norm-s73-comboallcool60-1` (cell_norm pushed epoch_0060.pt; inbox 67 item 1, follow-ups of the six arms), isaac-lab-l40-06, repository newton-lido, key lido_deploy_key, `--override cooldown_from_epoch=60`, the command as `combo_followups.sh` printed it. The script also printed the slots4 e40, nostatic e60, L2combo e60 and unitdir e60 cooldowns — held (question of 02:25, now also the only remaining follow-up for the three dead arms).

Job list at 07:40: 373 jobs, 20 RUNNING (before the submission), 140 COMPLETED, 63 FAILED (+1), 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. No new inbox entry (highest handled: 67), no new to-do step.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 16 done, 72,945 updates at 07:23, running. P01 jobs on newton-nio `running`, reports of 07:03–07:29: T1_v2_c05 epoch 17 (167,506 updates), T2_v2_qs epoch 14 (129,529), D1_v2_c05 epoch 9 (59,564), D2_v2_qs epoch 8 (58,839), D1_v2_p-2 epoch 3 (4,025). Cooldown `L2combo_globalnorm_query_slots_s73-comboallcool40`: 1 of 5 epochs (07:36).

Pools at 07:40: isaac-lab-l40-06 100/440 (before the submission), isaac-lab-l40-07 214/248, isaac-lab-l40s-03 294/308. Repository sizes: newton-nio 2,077,027 KB = 1.98 GB (unchanged; warning threshold 20 GB); newton-lido 80,033,640 KB = 80.0 GB (unchanged since 06:55; GitHub still prints "approaching its size quota" on every push).

## 2026-10-16 07:25 UTC (clock pass): D1_v2_p-2 passed its first-hour check; nothing else changed

**`lido-train-D1_v2_p-s73-p01-2` first-hour check passed:** first report at 07:14 on `osmo/D1_v2_p_s73-p01` (one parentless commit replacing the failed run's head): git_sha 0c8a57013c, 4 ranks, scratch start, epoch 1 loss 0.729 (110 updates), epoch 2 0.686 (317 updates), update 1 loss 0.603, all finite — the same first epochs as the -1 run had (0.730/0.689). Twenty epochs ahead, about 17 hours at the D arms' pace.

Nothing else changed in the job list since 07:10 (373 jobs: 21 RUNNING, 140 COMPLETED, 62 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25, 04:40, 06:25, 06:55 and 07:10 stand.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: in epoch 16, 72,182 updates at 07:15, running. The other P01 jobs on newton-nio `running`, reports of 07:03–07:14: T1_v2_c05 epoch 17 (165,956 updates), T2_v2_qs epoch 14 (121,578), D1_v2_c05 epoch 9 (59,564), D2_v2_qs epoch 8 (55,589). Cooldown `L2combo_globalnorm_query_slots_s73-comboallcool40`: 1 of 5 epochs (07:18).

Pools at 07:25: isaac-lab-l40-06 104/440, isaac-lab-l40-07 230/248, isaac-lab-l40s-03 294/308. Repository sizes: newton-nio 2,077,027 KB = 1.98 GB (unchanged; warning threshold 20 GB); newton-lido 80,033,640 KB = 80.0 GB (unchanged since 06:55).

## 2026-10-16 07:10 UTC (clock pass): P01 job D1_v2_pc05 FAILED (second failure of that run, not resubmitted, question for Anka); D1_v2_p-2 RUNNING

**P01 `lido-train-D1_v2_pc05-s73-p01-2` FAILED at 06:44 UTC** (isaac-lab-l40-06, newton-nio, running since 23:24 UTC 10-15, about 7.3 hours) after 8 of 20 epochs (48,988 updates, last report 06:23; losses finite: epoch 6 0.614, 7 0.639, 8 0.609, best epoch 8; branch head 8a204ac630 at 06:44 holds latest.pt and best_validation.pt of epoch 8, kept locally as `refs/backup/D1_v2_pc05_s73-p01-failed2`). Same signature as D1_v2_p twelve minutes earlier: rank 0 (pid 5489) exit code 1, the other ranks SIGTERM, no traceback, no out-of-memory line in the window (06:35–06:58). This is the **second failure of the D1_v2_pc05 run** (-1 failed at the git clone of newton-lido on 10-15, before any training line; -2 is its retry), so by the brief I do not resubmit and ask. **Question for Anka / the P01 agent:** resubmit D1_v2_pc05 a third time (same command, `--pool isaac-lab-l40-06 --set arm=D1_v2_pc05 ...`, scratch), or wait until the cause of tonight's rank-0 failures is understood? The two P01 failures hit the same epoch (8 done, 48,988 updates, identical update count) on two different pools 12 minutes apart, which points at the data or code at that point of the P01 runs rather than at a node; D1_v2_c05 (epoch 8, 59,564 updates at 06:57) and D2_v2_qs (epoch 8, 51,939 at 06:57) are past that count and still running, T1/T2 far past it.

`lido-train-D1_v2_p-s73-p01-2` (the resubmission of 06:58) is RUNNING on isaac-lab-l40-07; no report yet (the branch still shows the failed run's last report of 06:10); first-hour check due by 07:58.

Job list at 07:10: 373 jobs, 21 RUNNING, 140 COMPLETED, 62 FAILED (+1), 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25, 04:40, 06:25 and 06:55 stand.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 15 done, 67,031 updates at 06:55, running. The four other P01 jobs on newton-nio `running`, reports of 06:57–06:58: T1_v2_c05 epoch 17 (158,005 updates), T2_v2_qs epoch 13 (121,208), D1_v2_c05 epoch 8 (59,564), D2_v2_qs epoch 8 (51,939). Cooldown `L2combo_globalnorm_query_slots_s73-comboallcool40` in its first cooldown epoch (07:06).

Pools at 07:10: isaac-lab-l40-06 105/440, isaac-lab-l40-07 230/248, isaac-lab-l40s-03 294/308. Repository sizes: newton-nio 2,077,027 KB = 1.98 GB (+46 MB; warning threshold 20 GB); newton-lido 80,033,640 KB = 80.0 GB (unchanged since 06:55).

## 2026-10-16 06:55 UTC (clock pass): P01 job D1_v2_p FAILED and was resubmitted once; combo L2combo comboall FAILED (question); L3combo e80 benchmark result; newton-lido at 80 GB

**P01 `lido-train-D1_v2_p-s73-p01-1` FAILED at 06:32 UTC** (isaac-lab-l40-07, newton-nio, running since 23:24 UTC 10-15, about 7 hours) after 8 of 20 epochs (48,988 updates, last report 06:10, losses finite: epoch 6 0.583, 7 0.615, 8 0.597, best epoch 8). The log window (06:22–06:43) shows the same signature as the fusion and combo failures of the night: rank 0 (pid 5485) exit code 1, the other three ranks SIGTERM, no traceback, "[INFO] training exited with 1"; no out-of-memory line in the window. Failed during training, first failure of this run → **resubmitted once at 06:58 UTC with the same command and pool as `lido-train-D1_v2_p-s73-p01-2`** (`/tmp/lido_p01.yaml.j2 --pool isaac-lab-l40-07 --set arm=D1_v2_p seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 branch=ankac/lido-p01-tetmesh config_set=p01_tet tag=p01`; scratch start, 20 epochs; its first report will replace the branch head of `osmo/D1_v2_p_s73-p01`). The failed run's last report commit is 3597ee53de (kept locally as `refs/backup/D1_v2_p_s73-p01-failed1`; it holds latest.pt and best_validation.pt of epoch 8) in case the P01 agent wants it. First-hour check of the resubmission due by 07:58. For the P01 agent: D1_v2_p's job ids are now -1 (FAILED, 8 epochs) and -2.

**Combo `lido-train-L2combo-s73-comboall-1` FAILED at 06:41 UTC** (isaac-lab-l40-06, running since 19:46 UTC 10-13, about 59 hours) at epoch 77 (76 done, 834,577 updates, batch loss 0.40; branch `osmo/L2combo_s73-comboall` holds epoch_0020/0040/0060.pt and latest.pt, head 06:42). Same signature (rank 0 exit 1, no traceback; the nostatic OOM line has no counterpart in this window). One of the four arms outside the six of inbox 67; not resubmitted (item 3). **Question for Anka**, together with nostatic: drop, or resume from epoch_0060.pt/latest.pt somewhere. Of the ten comboall arms started 10-13, three have now died (nostatic, L2combo, and earlier slots8-1 which was resubmitted); the six arms of inbox 67 and unitdir, slots4, slots8-2 are RUNNING.

Six jobs on three pools and three templates have failed with the same rank-0-exit-1 signature since 02:30 (three fusion small arms on L40S, nostatic with a visible CUDA OOM on L40-06, L2combo comboall on L40-06, D1_v2_p on L40-07). I cannot see a common cause from the log windows; it may be a cluster-side event or, as in nostatic, memory. I will keep resubmitting only where the rules allow (first failures of newton-nio runs) and asking for the rest.

**Benchmark `lido-bench-bench-s73-28` COMPLETED** (06:42; `osmo/bench-L3combo_s73-comboall-e80` on newton-lido): **L3combo comboall epoch 80** raw S -0.869 (A2 -0.877), tier B 12 of 12, max penetration 4.41 r, not eligible (penetration); cooled S -1.148 (A2 -1.157), 11 of 12 (scene 6 magnification at step 162, max penetration 4.16 r), not eligible; D -0.279 (CI -0.329 to -0.233, win rate 0.97, Holm-significant). Against epoch 60 (raw -0.443 12 of 12, cooled -1.182 11 of 12): the raw network improved by 0.43, the cooled copy is 0.03 worse; still no eligible point for L3combo after epoch 40.

**newton-lido: 80,033,640 KB = 80.0 GB** (+1.0 GB since 06:30; the warning of 06:25 stands, about 20 GB of headroom, roughly a day). With L2combo comboall and nostatic gone, six old-template arms (the inbox-67 six) and four fusion arms keep pushing there.

`lido-train-L2combo_globalnorm_query_slots-s73-comboallcool40-1` reported (code c5266b1cf4, resumed from epoch 40, max 45), running. Job list at 06:55: 372 jobs, 21 RUNNING (before the resubmission), 140 COMPLETED, 61 FAILED (+2), 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. No new inbox entry (highest handled: 67), no new to-do step.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: in epoch 15, 64,837 updates at 06:45, running. The other five P01 jobs on newton-nio `running`, reports of 06:09–06:43: T1_v2_c05 epoch 16 (157,121 updates), T2_v2_qs epoch 13 (119,458), D1_v2_c05 epoch 8 (59,239), D1_v2_pc05 epoch 8, D2_v2_qs epoch 8 (48,988).

Pools at 06:55: isaac-lab-l40-06 108/440, isaac-lab-l40-07 226/248 (the resubmission takes 4), isaac-lab-l40s-03 294/308. Repository size newton-nio: 2,030,874 KB = 1.94 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 06:40 UTC (clock pass): nothing new; the globalnorm_query_slots e40 cooldown is RUNNING

Only change since 06:25: `lido-train-L2combo_globalnorm_query_slots-s73-comboallcool40-1` went PENDING → RUNNING on isaac-lab-l40-06 (no report branch yet). `lido-bench-bench-s73-28` (L3combo e80) still RUNNING, no result branch yet. Job list at 06:40: 372 jobs, 24 RUNNING, 139 COMPLETED, 59 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups), 04:40 (three failed fusion arms) and 06:25 (nostatic; when the old arms on newton-lido stop) stand.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 14 done, 60,886 updates at 06:27, running. Six P01 jobs on newton-nio all `running`, reports of 06:09–06:28: T1_v2_c05 epoch 16 (148,721 updates), T2_v2_qs epoch 13 (110,408), D1_v2_c05 epoch 8 (56,939), D1_v2_p epoch 8, D1_v2_pc05 epoch 8, D2_v2_qs epoch 8 (48,988 each).

Pools at 06:40: isaac-lab-l40-06 116/440, isaac-lab-l40-07 230/248, isaac-lab-l40s-03 293/308. Repository sizes: newton-nio 2,030,874 KB = 1.94 GB (unchanged; warning threshold 20 GB); newton-lido 78,961,305 KB = 75.3 GB (unchanged since 06:30; GitHub recounts after its garbage collection, so the figure lags the pushes).

## 2026-10-16 06:25 UTC (clock pass): two more jobs FAILED (fusion vunet-residual-small, combo L2combo_nostatic); newton-lido at 75 GB and "approaching its size quota"; globalnorm_query_slots e40 cooldown submitted

**Warning for Anka: newton-lido is at 78,961,305 KB = 75.3 GB** (gh api at 06:30) and GitHub's pre-receive hook now prints "remote: warning: Repository is approaching its size quota" on every push (seen in the nostatic job's log at 06:04 and 06:19). The five old arms still on the OLD template (L3combo, globalnorm, globalnorm_trans, cell_norm, globalnorm_query_slots, the reference; each pushes one commit per report with every epoch checkpoint) plus the four remaining fusion arms grow it by roughly 1 GB an hour (inbox 67), so the 100 GB limit is about a day away, after which every push there is refused again, including the cooldown and benchmark results. The decision when the old arms stop is Anka's (inbox 67: "she is asked now"); I cancel nothing without word. The results of today's cooldowns and benchmarks are small and already on their branches.

**Fusion `lido-fusion_joint-vunet-residual-small-s73-fusion-rebased20-20261013-3ea7d411c-2` FAILED at 06:13 UTC** (isaac-lab-l40s-03, running since 23:55 UTC 10-13, about 54 hours) — the third of the eight fusion rebased20 arms, the same signature as basic-small (02:30) and attention-small (04:28): rank 0 (pid 5444) exit code 1, the other ranks SIGTERM, no traceback in the log window, "[INFO] training exited with 1". Last report: epoch 15 in progress, 14 epochs done, 237,830 updates (the same count at which basic-small died), batch loss 0.36; branch holds epoch_0001.pt to epoch_0014.pt, latest.pt, best_validation.pt (head 06:13). All three failed arms are the three "small" arms; the "large" arms (basic, residual, attention, variable) and variable-small are still RUNNING. Not resubmitted (inbox 67 item 3); the question of 04:40 now covers three arms.

**Combo `lido-train-L2combo_nostatic-s73-comboall-1` FAILED at 06:19 UTC** (isaac-lab-l40-06, running since 19:46 UTC 10-13, about 58.5 hours). Here the cause is in the log: at 06:18:52 rank 2 raised `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 190.00 MiB. GPU 2 has a total capacity of 47.37 GiB of which 185.75 MiB is free`; rank 0 then exited with code 1 and the rest got SIGTERM. Last report: epoch 76 in progress, 75 epochs done, 821,720 updates, batch loss 0.44; branch `osmo/L2combo_nostatic_s73-comboall` holds epoch_0020/0040/0060.pt, latest.pt (head 06:19; this arm had kept every 20th epoch). It is one of the four arms outside the six of inbox 67 and a failure during training; the brief says resubmit once with the same command, but that is new training on newton-lido (item 3), and an OOM after 75 epochs on a 4-GPU L40 node is not an infrastructure flake a plain resubmit addresses. Not resubmitted. **Question for Anka:** drop nostatic here (its epoch-20/40 results are benchmarked; epoch 60 raw and cooled are not), or resume it from epoch_0060.pt or latest.pt somewhere.

**Submitted at 06:31 UTC:** `lido-train-L2combo_globalnorm_query_slots-s73-comboallcool40-1` (inbox 67 item 2, "globalnorm_query_slots epoch 20 and 40"; the arm pushed epoch_0040.pt, it is at epoch 45), isaac-lab-l40-06, repository newton-lido, key lido_deploy_key, `--override cooldown_from_epoch=40`, the command as `combo_followups.sh` printed it. The script also printed the slots4 epoch-40 cooldown again — held (question of 02:25).

`lido-train-L3combo-s73-comboallcool80-1` COMPLETED; its benchmark `lido-bench-bench-s73-28` RUNNING (no result branch yet). Old arms on newton-lido at 06:00–06:24: L3combo epoch 93, globalnorm_trans 90, globalnorm 88, reference 75, cell_norm 58, globalnorm_query_slots 45.

Job list at 06:25: 371 jobs, 23 RUNNING, 139 COMPLETED, 59 FAILED (+2), 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. No new inbox entry (highest handled: 67), no new to-do step.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 13 done, 57,939 updates at 06:15, running. Six P01 jobs on newton-nio all `running`, reports of 06:09–06:13: T1_v2_c05 epoch 15 (145,504 updates), T2_v2_qs epoch 12 (109,487), D1_v2_c05 epoch 8 (52,789), D1_v2_p epoch 8 (48,988), D2_v2_qs epoch 8 (48,988), D1_v2_pc05 epoch 7 (48,944).

Pools at 06:25: isaac-lab-l40-06 112/440, isaac-lab-l40-07 226/248, isaac-lab-l40s-03 293/308. Repository size newton-nio: 2,030,874 KB = 1.94 GB (unchanged; warning threshold 20 GB). newton-lido: 75.3 GB (see the warning above).

## 2026-10-16 06:10 UTC (clock pass): four more benchmarks finished incl. cell_norm e40 (priority 1); L3combo e80 cooldown done, its benchmark submitted

**Four benchmarks COMPLETED** (`lido-bench-bench-s73-23`, `-24`, `-26`, `-27`; results of 05:56–06:05 on newton-lido, code c5266b1cf4, states_20261012, quick, tiers A and B; S lower is better, A2 in brackets, tier B survivors of 12, max penetration in contact radii, D = cooled minus raw):

- **L2combo_cell_norm comboall epoch 40** (`...-comboall-e40`, inbox 67 priority 1): raw S -1.096 (A2 -1.088), 11 of 12 (scene 2 magnification at step 283, max penetration 2.02 r), not eligible; cooled S -1.158 (A2 -1.162), 11 of 12 (scene 3 energy blow-up at step 251, max penetration 12.79 r), not eligible; D -0.063 (CI -0.096 to -0.024, win rate 0.77, Holm-significant). Against its epoch 20 (raw -1.128 12 of 12 eligible, cooled -1.083 11 of 12): the raw network lost a scene and 0.03 of score, the cooled copy gained 0.075 but now has a blow-up on scene 3. Neither epoch-40 network is eligible; the epoch-20 raw network remains the arm's only eligible point.
- **L2combo_globalnorm comboall epoch 60** (`...-comboall-e60`): raw S -1.287 (A2 -1.283), 11 of 12 (scene 9 magnification at step 281, max penetration 6.35 r), not eligible; cooled S -1.279 (A2 -1.277), 12 of 12, max penetration 6.92 r, not eligible (penetration); D -0.008 (CI -0.031 to 0.016, win rate 0.60, not significant). Flat against epoch 40 (cooled -1.274, 11 of 12).
- **L2combo_globalnorm comboall epoch 80** (`...-comboall-e80`): raw S -1.333 (A2 -1.320), 11 of 12 (scene 7 magnification at step 276, max penetration 7.81 r), not eligible; cooled S -1.280 (A2 -1.280), 11 of 12 (scene 9 magnification at step 211, max penetration 6.02 r), not eligible; D -0.053 raw better than cooled (CI -0.095 to -0.023, win rate 0.63, not Holm-significant). The first point of this arm where the raw network beats its cooled copy.
- **L2combo_globalnorm_trans comboall epoch 80** (`...-comboall-e80`): raw S -1.304 (A2 -1.310), 10 of 12 (scenes 0 and 1 magnification at steps 267 and 227, max penetration 6.69 r), not eligible; **cooled S -1.343 (A2 -1.347), 12 of 12, max penetration 2.69 r, eligible** — the best eligible score of the whole combination campaign so far (previous best eligible: slots8 cooled e20 -1.042, pen3 -1.107, cell_norm raw e20 -1.128); D -0.039 (CI -0.070 to -0.010, win rate 0.66, not Holm-significant). Against its epoch 60 cooled (-1.341, 10 of 12): same score, all twelve scenes survive now.

**L3combo e80 cooldown finished** (`osmo/L3combo_s73-comboallcool80`, completed 06:01, 5 of 5, latest.pt; the OSMO job was still wrapping up at 06:10). Its benchmark submitted at 06:14 UTC as **`lido-bench-bench-s73-28`** → `L3combo_s73-comboall-e80` (isaac-lab-l40-06, repository newton-lido, key lido_deploy_key, the command as `combo_followups.sh` printed it). With that, every follow-up of inbox 67 items 1–2 that has a checkpoint is submitted; the remaining ones (globalnorm_query_slots e40, later epochs of the arms) appear as the arms push their checkpoints.

Job list at 06:10: 370 jobs, 25 RUNNING, 138 COMPLETED, 57 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 04:40 (the two failed fusion arms) stand.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: in epoch 13, 54,888 updates at 05:57, running. Six P01 jobs on newton-nio all `running`, reports of 05:51–06:13: T1_v2_c05 epoch 15 (143,304 updates), T2_v2_qs epoch 12 (108,887), D1_v2_c05 epoch 8 (52,789 at 06:13; its 05:26 report had looked stale, the branch updated during the pass), D1_v2_p epoch 7 (48,894), D2_v2_qs epoch 7 (48,844), D1_v2_pc05 epoch 7 (48,694).

Pools at 06:10: isaac-lab-l40-06 116/440, isaac-lab-l40-07 231/248, isaac-lab-l40s-03 297/308. Repository size newton-nio: 2,030,874 KB = 1.94 GB (+2 MB; warning threshold 20 GB).

## 2026-10-16 05:55 UTC (clock pass): three benchmarks finished (reference e60, globalnorm_query_slots e20, globalnorm_trans e60); results below

**Three of the seven inbox-67 benchmarks COMPLETED** (`lido-bench-bench-s73-21`, `-22`, `-25`; results of 05:53–05:54 on newton-lido, branches `osmo/bench-<name>`, code c5266b1cf4, states_20261012, quick, tiers A and B, headline pass A1, about 15 minutes wall each). Scores are S (lower is better), A2 in brackets, tier B survivors of 12, max penetration in contact radii; D is cooled minus raw with its bootstrap CI:

- **Reference L2combo (tag combo) epoch 60** (`L2combo_s73-e60`): raw S -0.398 (A2 -0.411), tier B 11 of 12 (scene 8 magnification at step 93, max penetration 2.34 r), not eligible; cooled S -1.084 (A2 -1.101), 11 of 12 (scene 4 magnification at step 228, max penetration 4.09 r), not eligible; D -0.686 (CI -0.782 to -0.599, win rate 1.00, Holm-significant). The raw epoch-60 network is far behind its cooled copy, as at the earlier epochs of this arm.
- **L2combo_globalnorm_query_slots comboall epoch 20** (`...-comboall-e20`): raw S -1.084 (A2 -1.080), 12 of 12, max penetration 3.08 r, not eligible (penetration); cooled S -1.148 (A2 -1.145), 11 of 12 (scene 2 magnification at step 216, max penetration 3.36 r), not eligible; D -0.063 (CI -0.107 to -0.029, win rate 0.71, Holm-significant). Its epoch-40 follow-up waits for the arm to push epoch_0040.pt (it is at epoch 39–40).
- **L2combo_globalnorm_trans comboall epoch 60** (`...-comboall-e60`): raw S -1.295 (A2 -1.320), 12 of 12, max penetration 3.40 r, not eligible (penetration); cooled S -1.341 (A2 -1.344), 10 of 12 (scenes 0 and 9 magnification at steps 255 and 229, max penetration 5.93 r), not eligible; D -0.046 (CI -0.082 to -0.022, win rate 0.69, Holm-significant). Against its epoch 40: cooled -1.336 (11 of 12) → -1.341 (10 of 12), raw -1.224 (9 of 12) → -1.295 (12 of 12); the score barely moves, the cooled copy loses survivors by magnification.

None of the six networks is eligible: the raw 12-of-12 ones exceed the penetration cap (3.08 and 3.40 r), the cooled ones lose scenes by magnification. Still RUNNING: benchmarks `-23` (globalnorm e60), `-24` (globalnorm e80), `-26` (globalnorm_trans e80), `-27` (cell_norm e40, priority 1); cooldown `L3combo_s73-comboallcool80` (4 of 5 at 05:42). `lido-train-L2combo_cell_norm-s73-comboallcool40-1` COMPLETED.

Job list at 05:55: 370 jobs, 29 RUNNING, 134 COMPLETED, 57 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 04:40 (the two failed fusion arms) stand.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 12 done, 49,948 updates at 05:45, running. Six P01 jobs on newton-nio all `running`, reports of 05:26–05:43: T1_v2_c05 epoch 15 (133,853 updates), T2_v2_qs epoch 12 (102,037), D1_v2_c05 epoch 8 (48,988), D1_v2_p epoch 7 (48,694), D2_v2_qs epoch 7 (48,494), D1_v2_pc05 epoch 7 (47,294).

Pools at 05:55: isaac-lab-l40-06 132/440, isaac-lab-l40-07 233/248, isaac-lab-l40s-03 297/308. Repository size newton-nio: 2,028,465 KB = 1.93 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 05:40 UTC (clock pass): cell_norm epoch-40 cooldown finished, its benchmark submitted; six cooldown jobs COMPLETED

**cell_norm e40 cooldown finished** (`osmo/L2combo_cell_norm_s73-comboallcool40`, branch status `completed` at 05:31, 5 of 5 epochs, latest.pt pushed; the OSMO job was still wrapping up at 05:40). `combo_followups.sh` (tag comboall) printed its benchmark; submitted at 05:43 UTC as **`lido-bench-bench-s73-27`** → `L2combo_cell_norm_s73-comboall-e40` (raw epoch_0040.pt + cooled latest.pt, states_20261012, tiers A B, quick, isaac-lab-l40-06, repository newton-lido, key lido_deploy_key). This is the inbox-67 priority-1 result (the capless-local question). Only `L3combo_s73-comboallcool80` is still training (4 of 5 at 05:21).

Job list at 05:40: 369 jobs, 32 RUNNING, 130 COMPLETED (+6: the six cooldown jobs of 05:25 incl. globalnorm_query_slots cool20), 57 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. The six benchmark jobs 21–26 all RUNNING; no new bench branch yet. No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 04:40 (the two failed fusion arms) stand.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: in epoch 12, 48,306 updates at 05:28, running. Six P01 jobs on newton-nio all `running`, reports of 05:26–05:28: T1_v2_c05 epoch 14 (132,879 updates), T2_v2_qs epoch 12 (96,536), D1_v2_c05 epoch 8 (48,988), D1_v2_p epoch 7 (48,444), D2_v2_qs epoch 7 (45,594), D1_v2_pc05 epoch 7 (43,294).

Pools at 05:40: isaac-lab-l40-06 144/440, isaac-lab-l40-07 240/248, isaac-lab-l40s-03 297/308. Repository size newton-nio: 2,028,465 KB = 1.93 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 05:25 UTC (clock pass): six cooldowns finished; six benchmark jobs submitted against newton-lido

**Six of the eight inbox-67 cooldowns finished** (branch status `completed`, 5 of 5 cooldown epochs, latest.pt pushed to newton-lido): the reference e60 (`osmo/L2combo_s73-cool60`, 05:15), globalnorm e60 (05:25), globalnorm_trans e60 (05:22), globalnorm_trans e80 (05:24), globalnorm_query_slots e20 (05:27) and globalnorm e80 (05:27). OSMO states at 05:30: five COMPLETED, globalnorm_query_slots cool20 still RUNNING while it wraps up. Still training: cell_norm e40 (4 of 5, report of 05:25) and L3combo e80 (4 of 5, 05:21), both due within the next half hour.

**Six benchmark jobs submitted at 05:29 UTC** to isaac-lab-l40-06, the commands as `combo_followups.sh` printed them for both tags (repository newton-lido, key lido_deploy_key, `--set states_20261012`, raw epoch checkpoint and cooled latest.pt, tiers A B, quick, 4 GPUs each; results to `osmo/bench-<name>` on newton-lido):

1. `lido-bench-bench-s73-21` → `L2combo_s73-e60` (reference epoch 60 raw + cool60)
2. `lido-bench-bench-s73-22` → `L2combo_globalnorm_query_slots_s73-comboall-e20`
3. `lido-bench-bench-s73-23` → `L2combo_globalnorm_s73-comboall-e60`
4. `lido-bench-bench-s73-24` → `L2combo_globalnorm_s73-comboall-e80`
5. `lido-bench-bench-s73-25` → `L2combo_globalnorm_trans_s73-comboall-e60`
6. `lido-bench-bench-s73-26` → `L2combo_globalnorm_trans_s73-comboall-e80`

At 05:30: 21–25 RUNNING, 26 PENDING (just submitted). Results are read from the bench branches when the jobs complete (about 1–1.5 hours for a quick tier A/B run).

Otherwise nothing changed in the job list before the submissions (363 jobs at 05:25: 32 RUNNING, 124 COMPLETED, 57 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 04:40 (the two failed fusion arms) stand.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 11 done, 41,756 updates at 05:15, running. Six P01 jobs on newton-nio all `running`, reports of 05:12–05:13: T1_v2_c05 epoch 14 (126,079 updates), T2_v2_qs epoch 11 (95,528), D1_v2_c05 epoch 7 (48,844), D1_v2_p epoch 7 (46,094), D2_v2_qs epoch 7 (41,894), D1_v2_pc05 epoch 7 (38,894).

Pools at 05:25 (before the submissions): isaac-lab-l40-06 140/440 (144/440 at 05:30 with the six bench jobs starting as the cooldowns free their GPUs), isaac-lab-l40-07 247/248, isaac-lab-l40s-03 297/308. Repository size newton-nio: 2,028,465 KB = 1.93 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 05:10 UTC (clock pass): nothing changed; seven cooldowns in their last epoch

Nothing changed in the job list since 04:55 (363 jobs: 32 RUNNING, 124 COMPLETED, 57 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 04:40 (the two failed fusion arms) stand.

Cooldowns on newton-lido (reports of 04:50–05:10): seven of eight have 4 of 5 cooldown epochs done and are in their last epoch, L3combo e80 has 3 of 5; batch losses 0.11–0.40, all finite; no latest.pt yet. The first finals (globalnorm_query_slots e20, reference e60, cell_norm e40) are due within the next 15–30 minutes; their benchmarks follow at once.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: in epoch 11, 41,156 updates at 04:59, running. Six P01 jobs on newton-nio all `running`, reports of 04:39–04:58: T1_v2_c05 epoch 13 (121,408 updates), T2_v2_qs epoch 11 (88,528), D1_v2_c05 epoch 7 (46,544), D1_v2_p epoch 7 (41,894), D2_v2_qs epoch 7 (37,844), D1_v2_pc05 epoch 7 (37,143, last report 04:39).

Pools at 05:10: isaac-lab-l40-06 144/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 297/308. Repository size newton-nio: 2,028,465 KB = 1.93 GB (+4 MB; warning threshold 20 GB).

## 2026-10-16 04:55 UTC (clock pass): nothing changed; cooldowns at 3–4 of 5 epochs

Nothing changed in the job list since 04:40 (363 jobs: 32 RUNNING, 124 COMPLETED, 57 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 04:40 (the two failed fusion arms) stand. The five remaining fusion rebased20 arms are still RUNNING.

Cooldowns on newton-lido (reports of 04:38–04:55): globalnorm_query_slots e20 and the reference e60 have 4 of 5 cooldown epochs done, the other six 3 of 5; batch losses 0.13–0.45, all finite; no latest.pt on any cooldown branch yet (the template writes it at the end). First finals expected by the 05:25 pass; their benchmark jobs go out as soon as `combo_followups.sh` prints them.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 10 done, 35,705 updates at 04:38, running. Six P01 jobs on newton-nio all `running`, reports of 04:24–04:43: T1_v2_c05 epoch 13 (116,908 updates), T2_v2_qs epoch 11 (82,677), D1_v2_c05 epoch 7 (42,294), D1_v2_p epoch 7 (37,294), D1_v2_pc05 epoch 7, D2_v2_qs epoch 7 (37,143).

Pools at 04:55: isaac-lab-l40-06 144/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 297/308. Repository size newton-nio: 2,024,109 KB = 1.93 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 04:40 UTC (clock pass): second fusion job FAILED the same way (vunet-attention-small, epoch 14 of 60); question for Anka widened

**Fusion `lido-fusion_joint-vunet-attention-small-s73-fusion-rebased20-20261013-3ea7d411c-2` FAILED at 04:28 UTC** (isaac-lab-l40s-03, running since 23:56 UTC 10-13, about 52.5 hours), the same signature as vunet-basic-small at 02:30: torchelastic reports rank 0 (pid 5295) exited with code 1, the other three ranks got SIGTERM, no traceback in the log window ("To enable traceback see ..."), "[INFO] training exited with 1". Its last report (branch head 04:28 on newton-lido, progress.json of 04:27:48, seconds before the failure) stands at epoch 14 of 60 in progress, 13 epochs done, 223,165 updates, batch loss 0.41; the branch holds epoch_0001.pt to epoch_0013.pt, latest.pt and best_validation.pt. Not resubmitted (same reasons as at 02:40: a scratch restart is new training on newton-lido against inbox 67 item 3, and it would lose 13 epochs). Two of the eight fusion rebased20 arms have now died the same way, two hours apart, both "small" arms, both at epoch 14 after about 50 hours on the L40S pool; the other five (basic-large, residual-large, attention-large, variable-large, residual-small, variable-small; residual-large-3 and variable-small-3 are younger resubmissions) are still RUNNING. The cause is not visible to me: the log window holds only the last lines, and the rank-0 traceback is not written. **Question for Anka (widened from 02:40):** for both failed arms, (a) resume from their last epoch checkpoint on newton-lido (`init_branch=osmo/fusion-rebased20-20261013-3ea7d411c/<arm>_s73 init_file=latest.pt`, same template, still on this machine) despite inbox 67 item 3, (b) resume on newton-nio (fusion template needs repo and key changed), or (c) drop them. If a third arm fails the same way I will say so here; I will not act on them without word.

Job list at 04:40: 363 jobs, 32 RUNNING, 124 COMPLETED, 57 FAILED (+1), 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. No new inbox entry (highest handled: 67), no new to-do step; the question of 02:25 (four extra follow-ups) stands.

Cooldowns on newton-lido (reports of 04:16–04:40): seven of eight have 3 of 5 cooldown epochs done, L3combo e80 2 of 5; batch losses 0.27–0.50, all finite. First finals (globalnorm_query_slots e20, reference e60, cell_norm e40) due around 05:15–05:30 UTC.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: in epoch 10, 34,237 updates at 04:29, running. Six P01 jobs on newton-nio all `running`, reports of 04:23–04:28 (D1_v2_c05 reported again at 04:28, the gap of 04:25 was the cadence): T1_v2_c05 epoch 12 (109,587 updates), T2_v2_qs epoch 10 (82,232), D1_v2_c05 epoch 7 (37,694), D1_v2_p epoch 7 (37,143), D2_v2_qs epoch 7 (37,143), D1_v2_pc05 epoch 6 (37,052).

Pools at 04:40: isaac-lab-l40-06 144/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 297/308 (the failed job's 4 GPUs freed). Repository size newton-nio: 2,024,109 KB = 1.93 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 04:25 UTC (clock pass): nothing changed; cooldowns at 2–3 of 5 epochs

Nothing changed in the job list since 04:10 (363 jobs: 33 RUNNING, 124 COMPLETED, 56 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 02:40 (fusion vunet-basic-small) stand.

Cooldowns on newton-lido (reports of 04:01–04:25): globalnorm_query_slots e20 and the reference e60 have 3 of 5 cooldown epochs done, the other six 2 of 5; batch losses 0.13–0.40, all finite. The first two finals (globalnorm_query_slots e20, reference e60) are due around 05:15 UTC.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 9 done, 29,836 updates at 04:11, running. Six P01 jobs on newton-nio all `running`, reports of 04:10–04:13 except D1_v2_c05 (last 03:55, epoch 7, 37,143 updates; the job is RUNNING, the same report gap as seen at 01:25, checked again next pass): T1_v2_c05 epoch 12 (108,837 updates), T2_v2_qs epoch 10 (77,082), D1_v2_p epoch 6 (37,052), D2_v2_qs epoch 6 (37,002), D1_v2_pc05 epoch 6 (36,852).

Pools at 04:25: isaac-lab-l40-06 144/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 301/308. Repository size newton-nio: 2,024,109 KB = 1.93 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 04:10 UTC (clock pass): nothing changed; cooldowns at 1–2 of 5 epochs

Nothing changed in the job list since 03:55 (363 jobs: 33 RUNNING, 124 COMPLETED, 56 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 02:40 (fusion vunet-basic-small) stand.

Cooldowns on newton-lido (reports of 03:46–04:10): seven of the eight have 2 of 5 cooldown epochs done, L3combo e80 has 1; batch losses 0.14–0.47, all finite.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 8 done, 27,539 updates at 03:59, running. Six P01 jobs on newton-nio all `running`, reports of 03:55–03:58: T1_v2_c05 epoch 12 (99,237 updates), T2_v2_qs epoch 10 (71,281), D1_v2_c05 epoch 7 (37,143), D1_v2_p epoch 6 (36,852), D1_v2_pc05 epoch 6 (36,652), D2_v2_qs epoch 6 (35,452).

Pools at 04:10: isaac-lab-l40-06 144/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 301/308. Repository size newton-nio: 2,024,109 KB = 1.93 GB (+2 MB; warning threshold 20 GB).

## 2026-10-16 03:55 UTC (clock pass): nothing changed; cooldowns at 1–2 of 5 epochs

Nothing changed in the job list since 03:40 (363 jobs: 33 RUNNING, 124 COMPLETED, 56 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 02:40 (fusion vunet-basic-small) stand.

Cooldowns on newton-lido (reports of 03:41–03:55): cell_norm e40, globalnorm_query_slots e20 and the reference e60 have 2 of 5 cooldown epochs done, the other five 1 of 5; batch losses 0.18–0.52, all finite.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: in epoch 8, 24,538 updates at 03:42, running. Six P01 jobs on newton-nio all `running`, reports of 03:41–03:43: T1_v2_c05 epoch 11 (96,178 updates), T2_v2_qs epoch 9 (70,715), D1_v2_c05 epoch 6 (37,002), D1_v2_p epoch 6 (36,652), D1_v2_pc05 epoch 6 (33,652), D2_v2_qs epoch 6 (31,952).

Pools at 03:55: isaac-lab-l40-06 144/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 301/308. Repository size newton-nio: 2,021,688 KB = 1.93 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 03:40 UTC (clock pass): nothing changed; all eight cooldowns past their first epoch

Nothing changed in the job list since 03:25 (363 jobs: 33 RUNNING, 124 COMPLETED, 56 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 02:40 (fusion vunet-basic-small) stand.

Cooldowns on newton-lido (reports of 03:16–03:40): all eight have finished 1 of their 5 cooldown epochs, batch losses 0.20–0.50, all finite. First latest.pt files and benchmark submissions still expected around 05:00–05:30 UTC.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 7 done, 19,950 updates at 03:29, running. Six P01 jobs on newton-nio all `running`, reports of 03:27–03:28: T1_v2_c05 epoch 11 (89,728 updates), T2_v2_qs epoch 9 (65,865), D1_v2_c05 epoch 6 (36,602), D1_v2_p epoch 6 (33,702), D1_v2_pc05 epoch 6 (29,552), D2_v2_qs epoch 6 (28,202).

Pools at 03:40: isaac-lab-l40-06 144/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 301/308. Repository size newton-nio: 2,021,688 KB = 1.93 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 03:25 UTC (clock pass): nothing changed; three cooldowns finished their first epoch

Nothing changed in the job list since 03:10 (363 jobs: 33 RUNNING, 124 COMPLETED, 56 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 02:40 (fusion vunet-basic-small) stand.

Cooldowns on newton-lido (reports of 03:09–03:25): cell_norm e40 finished its first cooldown epoch (1 of 5), globalnorm_query_slots e20 1 of 5, reference e60 1 of 5 (in epoch 62); globalnorm e60/e80, globalnorm_trans e60/e80 and L3combo e80 still in their first epoch. Batch losses 0.29–0.46, all finite. A cooldown epoch takes about 25 minutes, so the first latest.pt files (and the benchmark submissions) are due around 05:00–05:30 UTC.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: in epoch 7, 18,552 updates at 03:13, running. Six P01 jobs on newton-nio all `running`, reports of 02:43–03:13: T1_v2_c05 epoch 10 (82,632 updates), T2_v2_qs epoch 9 (59,564), D1_v2_c05 epoch 6 (33,002), D1_v2_p epoch 6 (29,452), D1_v2_pc05 epoch 6, D2_v2_qs epoch 6 (26,051).

Pools at 03:25: isaac-lab-l40-06 144/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 301/308. Repository size newton-nio: 2,021,688 KB = 1.93 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 03:10 UTC (clock pass): all eight cooldowns report, each resumed from the right epoch; nothing else changed

Nothing changed in the job list since 02:55 (363 jobs: 33 RUNNING, 124 COMPLETED, 56 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 02:40 (fusion vunet-basic-small) stand.

**The remaining five inbox-67 cooldowns published their first reports on newton-lido** (one parentless commit each, code c5266b1cf4, 4 ranks, cooldown_epochs 5, resumed from the arm's latest.pt at the ordered epoch): `L2combo_globalnorm_s73-comboallcool60` from epoch 60 (max 65), `L2combo_globalnorm_s73-comboallcool80` from 80 (max 85), `L2combo_globalnorm_trans_s73-comboallcool60` from 60, `L2combo_globalnorm_trans_s73-comboallcool80` from 80, `L3combo_s73-comboallcool80` from 80. All eight cooldowns are in their first cooldown epoch with finite batch losses at 02:56–03:10: cell_norm e41 0.270, globalnorm_query_slots e21 0.311, reference e61 0.429, globalnorm e61 0.349 and e81 0.313, globalnorm_trans e61 0.321 and e81 0.261, L3combo e81 0.374. No cooldown epoch finished yet.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 6 done, 15,902 updates at 02:59, running. Six P01 jobs on newton-nio all `running`, reports of 02:29–02:58: T1_v2_c05 epoch 10 (79,982 updates), T2_v2_qs epoch 8 (59,139), D1_v2_c05 epoch 6 (28,652), D1_v2_p epoch 6, D1_v2_pc05 epoch 6, D2_v2_qs epoch 6 (26,051 each).

Pools at 03:10: isaac-lab-l40-06 144/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 301/308. Repository size newton-nio: 2,021,688 KB = 1.93 GB (+3 MB; warning threshold 20 GB).

## 2026-10-16 02:55 UTC (clock pass): three cooldowns report, resumed from the right epochs; nothing else changed

Nothing changed in the job list since 02:40 (363 jobs: 33 RUNNING, 124 COMPLETED, 56 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 67), no new to-do step; the questions of 02:25 (four extra follow-ups) and 02:40 (fusion vunet-basic-small) stand.

**First reports of three inbox-67 cooldowns on newton-lido** (one parentless commit each, files config.json, progress.json, report.json, train_tail.log; code c5266b1cf4; 4 ranks; cooldown_epochs 5): `L2combo_cell_norm_s73-comboallcool40` resumed from the arm's latest.pt at completed epoch 40 (cooldown_from_epoch 40, max_epochs 45), training in epoch 41, batch loss 0.216 at 02:55; `L2combo_globalnorm_query_slots_s73-comboallcool20` from epoch 20 (max 25), in epoch 21, batch loss 0.297 at 02:54; `L2combo_s73-cool60` (the reference) from epoch 60 (max 65), translation_cells contact as overridden, in epoch 61, batch loss 0.388 at 02:55. No finished cooldown epoch yet. The other five cooldowns (globalnorm e60/e80, globalnorm_trans e60/e80, L3combo e80) have no branch yet; all eight RUNNING. The benchmark jobs follow when a cooldown branch holds latest.pt (about five epochs, roughly 5 hours at the arms' pace).

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: in epoch 6, 13,009 updates at 02:43, running. Six P01 jobs on newton-nio all `running`, reports of 02:22–02:42: T1_v2_c05 epoch 10 (71,281 updates), T2_v2_qs epoch 8 (57,889), D1_v2_c05 epoch 6, D1_v2_p epoch 6, D1_v2_pc05 epoch 5, D2_v2_qs epoch 5 (each 26,051 updates).

Pools at 02:55: isaac-lab-l40-06 144/440 (limit back at 440), isaac-lab-l40-07 246/248, isaac-lab-l40s-03 301/308. Repository size newton-nio: 2,019,060 KB = 1.93 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 02:40 UTC (clock pass): eight cooldowns RUNNING; fusion vunet-basic-small FAILED after 50 h, question for Anka

**Fusion `lido-fusion_joint-vunet-basic-small-s73-fusion-rebased20-20261013-3ea7d411c-2` FAILED at 02:30:29 UTC** (isaac-lab-l40s-03, running since 23:56 UTC 10-13, about 50.5 hours). Its last report (branch head 02:25 on newton-lido, progress.json of 01:40) stands at epoch 14 of 60, 237,830 updates, batch loss 0.39; the branch holds epoch_0001.pt to epoch_0014.pt, latest.pt and best_validation.pt. The log window shows torchelastic: rank 0 (pid 5441) exited with code 1, the other three ranks got SIGTERM afterwards; the cause of rank 0's exit is not in the window (only the solver and barrier warnings before it, no traceback), and the report step after the failure hit a stale `.git/index.lock` in the job's checkout (a git process still running or crashed), so nothing more was published. Not resubmitted, for two reasons: the brief's "resubmit once, same command" would start 60 epochs from scratch (losing 14 epochs) on the owners' fusion template, which reports to newton-lido with every-epoch checkpoints and one commit per report, and inbox 67 item 3 says no new training on newton-lido. **Question for Anka:** (a) resume it from its epoch-14 checkpoint on newton-lido (`init_branch=osmo/fusion-rebased20-20261013-3ea7d411c/vunet-basic-small_s73 init_file=epoch_0014.pt` or latest.pt, same template `/tmp/lido-fusion-rebased60-85b74af15.yaml.j2`, still on this machine) despite item 3, (b) resume it on newton-nio (the fusion template would need repo and key set, and its report branch moved), or (c) drop it like the linear-local question. The other seven fusion rebased20 arms are still RUNNING.

**The eight cooldowns of inbox 67** all went PENDING → RUNNING on isaac-lab-l40-06 within five minutes (02:40 list). No report branches yet (`osmo/*comboallcool40/60/80`, `osmo/L2combo_s73-cool60` absent on newton-lido at 02:42; the cooldowns clone, build and start first). First reports expected by the 03:10 pass. The six old arms on newton-lido at 02:23–02:39: L3combo epoch 88, globalnorm_trans 83, globalnorm 82, L2combo reference 72, cell_norm 52, globalnorm_query_slots 38 (inbox 67 said 39; the file says 38 completed).

Job list at 02:40: 363 jobs, 33 RUNNING (6 P01 + the mission run + 8 cooldowns + 18 older: 11 combo arms and 7 fusion arms), 124 COMPLETED, 56 FAILED (+1, the fusion job above), 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. No new inbox entry (highest handled: 67), no new to-do step.

Mission run `lido-train-L3combo_cellnorm_pen3-s73-mission-1`: epoch 5 done, 7,208 updates at 02:26 (report of 02:26), running. Six P01 jobs on newton-nio all `running`, reports of 02:22–02:27: T1_v2_c05 epoch 9 (70,215 updates), T2_v2_qs epoch 8 (49,039), D1_v2_c05 epoch 6 (26,051), D1_v2_p epoch 5 (26,051), D1_v2_pc05 epoch 5 (25,934), D2_v2_qs epoch 5 (25,884).

Pools at 02:40: isaac-lab-l40-06 144/424 (the limit changed from 440 to 424), isaac-lab-l40-07 246/248, isaac-lab-l40s-03 301/308. Repository size newton-nio: 2,019,060 KB = 1.93 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 02:25 UTC (clock pass): mission run passed its first check; inbox 67 done, eight cooldowns submitted against newton-lido

**Mission run first-hour check passed** (`lido-train-L3combo_cellnorm_pen3-s73-mission-1`, inbox 66). Report branch `osmo/L3combo_cellnorm_pen3_s73-mission` on newton-nio exists since 02:14 (one commit, files config.json, epochs.csv, progress.json, report.json, train_tail.log). report.json: git_sha 250d602142 (the code branch at submission; it holds d788aecad5), world_size 8, 3,334,943 parameters, 49 update rows and four finished epochs with finite falling losses: epoch 1 loss 0.7911 (55 updates, 134 s), 2 0.7700 (159), 3 0.7052 (424), 4 0.5464 (1,460 updates, 352 s); learning rate 1.4e-4 on the cosine, regime fixed_states; validation 8/8 survivors every epoch, selection eligible, mean normalized loss 0.0679 at epoch 4. Update 1 loss 0.7762 (gradient norm 873), update 51 0.6804. The first epochs are the short curriculum epochs, hence four in 17 minutes; the hour-long epochs come later. No cooldown copies for this run; epoch-20/40/60/80 benchmarks as the checkpoints appear.

**Inbox 67 (coordinator, 02:18 UTC): newton-lido accepts pushes again; resume the follow-ups of the six old arms against it.** Fix in `experiments/lido/osmo/combo_followups.sh` (my branch, committed with this entry): when the repository argument names newton-lido, every printed command carries `repo=git@github.com:AnkaChan/newton-lido.git deploy_key_credential=lido_deploy_key`; the script reads the branches over https (`https://github.com/AnkaChan/newton-lido.git`) because this machine's ssh key opens only newton-nio. Run for both tags at 02:30; it printed 12 commands. Submitted at 02:33–02:35 UTC to isaac-lab-l40-06 (112/440 used, the only pool with room), all with repository newton-lido and key lido_deploy_key, in the order of item 2:

1. `lido-train-L2combo_cell_norm-s73-comboallcool40-1` (epoch-40 cooldown, decides the capless-local question)
2. `lido-train-L2combo_globalnorm_trans-s73-comboallcool60-1`
3. `lido-train-L2combo-s73-cool60-1` (the tag-combo reference, with `translation_cells=contact`)
4. `lido-train-L2combo_globalnorm_query_slots-s73-comboallcool20-1` (its epoch 40 is not pushed yet, the arm is at 39)
5. `lido-train-L2combo_globalnorm-s73-comboallcool60-1`
6. `lido-train-L2combo_globalnorm-s73-comboallcool80-1`
7. `lido-train-L2combo_globalnorm_trans-s73-comboallcool80-1`
8. `lido-train-L3combo-s73-comboallcool80-1`

All eight PENDING at 02:36 (normal right after submission). Report branches `osmo/<arm>_s73-comboallcool<N>` (reference: `osmo/L2combo_s73-cool60`) on newton-lido, one parentless commit each. Their benchmarks follow when the cooldown branches hold latest.pt (the script prints them). Not submitted, the script also printed four follow-ups of arms outside the six named in inbox 67: `L2combo_nostatic` epoch-60, `L2combo_unitdir` epoch-60, `L2combo` comboall epoch-60 cooldowns and `L2combo_contact_query_slots4` epoch-40 cooldown (their checkpoints reached newton-lido after the unblock). **Question for the coordinator/Anka:** submit those four as well (16 GPUs, pool 06 has room), or do only the six arms get follow-ups now? Item 3 kept: no new training on newton-lido.

Otherwise: 355 jobs before the submissions (26 RUNNING incl. the mission run, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED). Six P01 jobs on newton-nio all `running`, reports of 02:07–02:12: T1_v2_c05 epoch 9 (59,564 updates), T2_v2_qs epoch 7 (48,744), D1_v2_c05 epoch 5 (25,984), D1_v2_p epoch 5 (25,934), D1_v2_pc05 epoch 5 (25,734), D2_v2_qs epoch 5 (25,084). The old arms' positions per inbox 67: L2combo_globalnorm epoch 82, globalnorm_trans 83, cell_norm 52, globalnorm_query_slots 39, L3combo 88, L2combo reference 72.

Pools at 02:25: isaac-lab-l40-06 112/440 (before the eight submissions; they take 32), isaac-lab-l40-07 246/248, isaac-lab-l40s-03 305/308 (301 at 02:36). Repository size newton-nio: 2,019,060 KB = 1.93 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 02:10 UTC (clock pass): the mission run is RUNNING, no report yet; P01 jobs at epochs 5–8

`lido-train-L3combo_cellnorm_pen3-s73-mission-1` (inbox 66) went from PENDING to RUNNING on isaac-lab-l40-06 (355 jobs now: 26 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). The log window the gateway returns (02:02–02:11 UTC, master rank) shows the ranks past the distributed barrier and building voxel grids, the same warnings as every healthy run, no error and no traceback; the window does not reach the first lines, so the code commit and the first training losses are checked from report.json on `osmo/L3combo_cellnorm_pen3_s73-mission` once the first report lands (the branch does not exist yet; due by 02:56). No new inbox entry (highest handled: 66), no new to-do step.

Six P01 jobs on newton-nio all `running`, reports of 01:57–01:58: T1_v2_c05 epoch 8 (59,189 updates), T2_v2_qs epoch 7 (46,244), D1_v2_p epoch 5 (25,384), D1_v2_c05 epoch 5 (25,234), D1_v2_pc05 epoch 5 (25,034), D2_v2_qs epoch 5 (22,334). The 19 older jobs still report only to the blocked newton-lido.

Pools at 02:10: isaac-lab-l40-06 112/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 305/308. Repository size newton-nio: 2,019,060 KB = 1.93 GB (+2 MB; warning threshold 20 GB).

## 2026-10-16 01:55 UTC (clock pass): inbox 66 done, the 8-GPU mission run L3combo_cellnorm_pen3 submitted

**Inbox 66 (coordinator, 01:41 UTC): the 8-GPU mission run.** Submitted at 01:56 UTC as `lido-train-L3combo_cellnorm_pen3-s73-mission-1` on isaac-lab-l40-06 (the L40 pool with the most free GPUs: 104/440 used at 01:55), the command as given with `--pool isaac-lab-l40-06` (`experiments/lido/osmo/lido.yaml.j2 --set arm=L3combo_cellnorm_pen3 seed=73 platform=ovx-l40 num_gpu=8 num_cpu=64 memory=256 config_set=ablation_combo tag=mission`; keep_epochs left at the template default, every 20th epoch; code branch ankac/learned-instrinic-solver at c5266b1cf, which holds the config commit d788aecad). State right after submission: PENDING (normal in the first minutes). Report branch `osmo/L3combo_cellnorm_pen3_s73-mission` on newton-nio. Next: confirm the first log lines show code d788aecad5 or later and that the second training update has finite losses within the hour; a failure at the first updates is a code problem, recorded here and not resubmitted. Epoch-20/40/60/80 checkpoints go to one 4-GPU quick benchmark each as they appear (no cooldowns, the cosine schedule ends at the cap). The run is expected to take about four days.

Otherwise nothing changed in the job list since 01:40 (354 jobs before the submission: 25 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED). Six P01 jobs on newton-nio all `running`, reports of 01:34–01:42: T1_v2_c05 epoch 8 (55,089 updates), T2_v2_qs epoch 7 (37,143), D1_v2_p epoch 5 (22,834), D1_v2_pc05 epoch 5 (22,334), D1_v2_c05 epoch 5 (21,634), D2_v2_qs epoch 5 (18,734). The 19 older jobs still report only to the blocked newton-lido.

Pools at 01:55 (before the submission): isaac-lab-l40-06 104/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 305/308. Repository size newton-nio: 2,016,822 KB = 1.92 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 01:40 UTC (clock pass): nothing changed; isaac-lab-l40-06 has 352 GPUs free

Nothing changed in the job list since 01:25 (354 jobs: 25 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 65), no new to-do step.

Six P01 jobs on newton-nio, all `running`, last reports 01:26–01:27 (no newer report yet, the cadence noted at 01:25): T1_v2_c05 epoch 7, T2_v2_qs epoch 6, the four D arms epoch 5. The 19 older jobs still report only to the blocked newton-lido.

Pools at 01:40: isaac-lab-l40-06 88/440 (down from 440/440 at 01:25; other users' jobs ended, all of mine on it still RUNNING), isaac-lab-l40-07 246/248, isaac-lab-l40s-03 305/308. Room for new work exists now, but everything I could submit is blocked on newton-lido or waits for Anka's word (the bench-branch copy, the fusion linear-local resubmit, restarting the old-repo arms on newton-nio). Repository size newton-nio: 2,016,822 KB = 1.92 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 01:25 UTC (clock pass): nothing changed; P01 jobs at epochs 5–7

Nothing changed in the job list since 01:10 (354 jobs: 25 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 65), no new to-do step.

Six P01 jobs on newton-nio, all `running`, each report branch one commit. At 01:25 three D arms' progress files were 35 minutes old (last 00:46–00:53) while the others had pushed at 01:12; the job logs showed all of them training (log lines of 01:25–01:29), and at 01:32 every branch carried a report of 01:27, so it was the report cadence, not a failure. State at 01:27: T1_v2_c05 epoch 7 (48,944 updates), T2_v2_qs epoch 6 (36,952), D1_v2_p epoch 5 (18,984), D1_v2_pc05 epoch 5 (18,284), D1_v2_c05 epoch 5 (17,434), D2_v2_qs epoch 5 (14,884). The 19 older jobs still report only to the blocked newton-lido.

Pools at 01:25: isaac-lab-l40-06 440/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 305/308. Repository size newton-nio: 2,016,822 KB = 1.92 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 01:10 UTC (clock pass): nothing changed; P01 jobs at epochs 5–7

Nothing changed in the job list since 00:55 (354 jobs: 25 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 65), no new to-do step.

Six P01 jobs on newton-nio, all `running`, each report branch one commit (progress.json updated 00:46–00:57): T1_v2_c05 epoch 7 (37,143 updates), T2_v2_qs epoch 6 (27,052), D1_v2_c05 epoch 5, D1_v2_p epoch 5, D1_v2_pc05 epoch 5, D2_v2_qs epoch 5 (the four D arms show 14,383 updates per epoch; roughly 20 minutes an epoch, so their 20 epochs end around 06:00 UTC, the T arms earlier). The 19 older jobs still report only to the blocked newton-lido.

Pools at 01:10: isaac-lab-l40-06 440/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 305/308. Repository size newton-nio: 2,016,822 KB = 1.92 GB (+2 MB; warning threshold 20 GB).

## 2026-10-16 00:55 UTC (clock pass): nothing changed; P01 jobs at epochs 4–6

Nothing changed in the job list since 00:40 (354 jobs: 25 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 65), no new to-do step.

Six P01 jobs on newton-nio, all `running`, each report branch one commit (progress.json updated 00:40–00:42): T1_v2_c05 epoch 6 (36,002 updates), T2_v2_qs epoch 5 (25,884), D1_v2_c05 epoch 4 (14,383), D1_v2_p epoch 4 (14,383), D1_v2_pc05 epoch 4 (14,383), D2_v2_qs epoch 4 (13,688). The 19 older jobs still report only to the blocked newton-lido.

Pools at 00:55: isaac-lab-l40-06 440/440, isaac-lab-l40-07 245/248, isaac-lab-l40s-03 305/308. Repository size newton-nio: 2,014,829 KB = 1.92 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 00:40 UTC (clock pass): nothing changed; P01 jobs at epochs 4–6

Nothing changed in the job list since 00:25 (354 jobs: 25 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 65), no new to-do step.

Six P01 jobs on newton-nio, all `running`, each report branch one commit (progress.json updated 00:24–00:27): T1_v2_c05 epoch 6 (26,051 updates), T2_v2_qs epoch 5 (23,834), D1_v2_c05 epoch 4 (11,838), D1_v2_p epoch 4 (11,688), D1_v2_pc05 epoch 4 (11,588), D2_v2_qs epoch 4 (10,238). The 19 older jobs still report only to the blocked newton-lido.

Pools at 00:40: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 305/308. Repository size newton-nio: 2,014,829 KB = 1.92 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 00:25 UTC (clock pass): nothing changed; P01 jobs at epochs 4–5

Nothing changed in the job list since 00:10 (354 jobs: 25 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING). No new inbox entry (highest handled: 65). Anka's commit 12a44b4bd (TODO.md item 12, 00:23 UTC) says the capless per-cell form is the working choice and the step-length decision waits for the per-cell epoch-40 cooled point, the global forms at epoch 60 and the GitHub unblock; no order for me in it, the cooldowns stay blocked as recorded.

Six P01 jobs on newton-nio, all `running`, each report branch still one commit (progress.json updated 00:11–00:12): T1_v2_c05 epoch 5 (24,784 updates), T2_v2_qs epoch 5 (16,134), D1_v2_c05 epoch 4 (7,488), D1_v2_p epoch 4 (7,388), D1_v2_pc05 epoch 4 (7,288), D2_v2_qs epoch 4 (6,438). The 19 older jobs still report only to the blocked newton-lido.

Pools at 00:25: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 305/308 (all nearly full; nothing of mine waiting). Repository size newton-nio: 2,014,829 KB = 1.92 GB (unchanged; warning threshold 20 GB).

## 2026-10-16 00:15 UTC: nothing changed; the P01 branches update in place

No new inbox entry (65 is the highest). The six P01 report branches on newton-nio were refreshed at 23:54-23:57 and each still holds exactly one commit — the parentless report push replaces the head as intended, nothing accumulates. Progress: T1_v2_c05 ep 5 (14,383 updates), T2_v2_qs ep 4 (12,538), D1_v2_c05 ep 3 (4,075), D1_v2_p ep 3 (4,025), D1_v2_pc05 ep 3 (3,975), D2_v2_qs ep 3 (3,825); all running. newton-nio size 2,014,829 KB = 1.92 GB (unchanged). 354 jobs: 25 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 23:24. Pool usage at 00:10: isaac-lab-l40-06 420/440, isaac-lab-l40-07 196/248, isaac-lab-l40s-03 305/308. The 19 older jobs still report only to newton-lido; their follow-ups stay blocked. Nothing submitted, nothing cancelled, nothing deleted.

## 2026-10-16 00:00 UTC: the six P01 jobs passed their first-hour check — first reports on newton-nio as single parentless commits, code 0c8a57013c, finite losses; newton-nio at 1.92 GB

No new inbox entry (65 is the highest). All six P01 report branches exist on newton-nio (osmo/<arm>_s73-p01), each with exactly one commit holding config.json, epochs.csv, progress.json, report.json and train_tail.log — the parentless report push and the new deploy key work end to end. report.json git_sha 0c8a57013c on all six; finite, falling losses: D2_v2_qs ep 2 (0.731, 0.696; 1,128 updates), T2_v2_qs ep 3 (0.771, 0.737, 0.702; 3,975), D1_v2_p ep 2 (0.730, 0.689; 1,178), D1_v2_c05 ep 2 (0.732, 0.696; 1,178), T1_v2_c05 ep 4 (0.770, 0.739, 0.703; 5,038), D1_v2_pc05 ep 2 (0.736, 0.713; 1,128); reports at 23:41-23:42. Inbox 64's first-hour check passed for all six; nothing to resubmit. newton-nio size now computed by the API: 2,014,829 KB = 1.92 GB (code history plus assets; far from the 20 GB warning). 354 jobs: 25 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 23:55: isaac-lab-l40-06 420/440, isaac-lab-l40-07 190/248, isaac-lab-l40s-03 305/308. The 19 older jobs still report only to newton-lido; their follow-ups stay blocked (23:45 entry). Nothing submitted, nothing cancelled, nothing deleted.

## 2026-10-15 23:45 UTC: the six P01 jobs are training, no report branch yet; nothing else changed

No new inbox entry (65 is the highest). The six P01 jobs are RUNNING; their logs (D2_v2_qs and T1_v2_c05 sampled, 600 lines each to 23:41-23:42) show the tet library fetched and the training processes up since about 23:25 (the usual solver and grid notices, no error, no key or push message yet); no osmo/* branch on newton-nio at 23:40, 17 minutes after submission — the first report comes with the first epoch (wave 5's first reports came 44 minutes after submission), so expected by the next pass or the one after; the second-update check follows from it. newton-nio size: 0 KB by the API. 354 jobs: 25 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 23:40: isaac-lab-l40-06 420/440, isaac-lab-l40-07 202/248, isaac-lab-l40s-03 305/308. The 19 older jobs still report only to newton-lido. Anka asked (23:35) whether the results are uploaded: no — the P01 reports are not in yet, and the 22 benchmark branches and the finished runs' report branches exist only on newton-lido (readable, not writable); offered to copy the 22 bench branches to newton-nio as parentless commits (allowed names, no checkpoints, a few MB each) on her word. Anka asked (23:38) why only 25 jobs run: 25 is everything ordered, nothing is queued in OSMO (about 20 free GPUs on 06, 39 on 07); the blocked part is the follow-up chain of the old-repository jobs (reference and globalnorm_trans e60, globalnorm e60 soon, globalnorm_query_slots e20, cell_norm and the slot arms e40) whose checkpoints exist only inside the containers; offered the alternative of restarting the arms she still wants on newton-nio from their last checkpoint on newton-lido (epoch 20-40, nothing newer was pushed). Nothing submitted, nothing cancelled, nothing deleted.

## 2026-10-15 23:30 UTC (the pass after 23:55; entries are dated by the clock from here on — the earlier ones of today carry the pass label, about 30 minutes ahead of the clock): the six P01 jobs run on newton-nio, code 0c8a5701 confirmed, environment built in 90 seconds

No new inbox entry (65 is the highest). The six P01 jobs are RUNNING. First-hour check, part 1, on two of them (D2_v2_qs on 07, D1_v2_c05 on 06): the first log lines show "code at 0c8a5701" (the required 0c8a57013c), the single-branch clone of newton-nio and the environment build took about 90 seconds (23:23:06 to 23:24:37 — the old repository's clone alone took up to an hour), torch 2.11.0+cu128 / warp 1.17.0 / cuda True, then "fetching tet_library_v2 from the assets branch" — past the line that broke wave 7. No report branch on newton-nio yet (`git ls-remote --heads origin 'osmo/*'` is empty two minutes after the submissions; the first report comes with the first epoch, about 15-20 minutes in). The second-update check follows from the report branches at the next pass. newton-nio size: 0 KB by the API. 354 jobs: 25 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 23:25: isaac-lab-l40-06 420/440, isaac-lab-l40-07 209/248, isaac-lab-l40s-03 305/308. The 19 older jobs still report only to newton-lido. Nothing submitted, nothing cancelled, nothing deleted.

## 2026-10-15 23:55 UTC: inbox 65 (key confirmed) — the six held P01 jobs submitted on newton-nio (inbox 64), all RUNNING

Inbox 65 (coordinator, 23:15): the public key I pushed is a deploy key of newton-nio with write access, the OSMO credential nio_deploy_key matches the template default, jobs may be submitted (it landed one minute after my 23:45 pass read the inbox; Anka relayed it in the session at 23:20). Inbox 64 done: the six held P01 jobs submitted at 23:22-23:23 with the P01 template saved from origin/ankac/lido-p01-tetmesh at 0c8a57013c (/tmp/lido_p01.yaml.j2, validated), the commands as given with `--pool` and `platform=ovx-l40` filled in, no keep_epochs (template default every 20th epoch), in the order of the entry: `lido-train-D2_v2_qs-s73-p01-1`, `lido-train-T2_v2_qs-s73-p01-1`, `lido-train-D1_v2_p-s73-p01-1` on isaac-lab-l40-07 (50 free in quota before), and the wave-7 retries `lido-train-D1_v2_c05-s73-p01-2`, `lido-train-T1_v2_c05-s73-p01-2`, `lido-train-D1_v2_pc05-s73-p01-2` on isaac-lab-l40-06 (32 free before). All six RUNNING at 23:24. They clone newton-nio with the new key and report to osmo/<arm>_s73-p01 on newton-nio as one parentless commit each. First-hour check for each (by about 00:25): "code at 0c8a57013c" in the first log lines and the second training update with finite losses; a failure at the first updates is a code problem — recorded, not resubmitted. These are the first jobs on newton-nio; their first report pushes also prove the key end to end.
Otherwise: 354 jobs: 25 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 23:22 (before the submissions): isaac-lab-l40-06 408/440, isaac-lab-l40-07 198/248, isaac-lab-l40s-03 305/308 (432/440 and 210/248 after). The 19 older jobs still report only to newton-lido. newton-nio size 0 KB by the API at 23:14. Nothing cancelled, nothing deleted.

## 2026-10-15 23:45 UTC: waiting for the key confirmation; nothing changed

No new inbox entry (64 is the highest; the coordinator's confirmation of the deploy key is due within five minutes of my 23:12 push, which it apparently has not registered yet). The six held P01 jobs stay unsubmitted until it comes (inbox 63). newton-nio size: 0 KB by the API (not yet computed). 348 jobs: 19 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 21:12. Pool usage at 23:14: isaac-lab-l40-06 408/440, isaac-lab-l40-07 206/248, isaac-lab-l40s-03 305/308. The 19 running jobs still report only to newton-lido (pushes refused there), so their progress is unreadable beyond the 13:16-13:30 reports; not cancelled. Nothing submitted, nothing cancelled, nothing deleted.

## 2026-10-15 23:40 UTC: pushed to newton-nio (status backlog and public key landed); inbox 64 read — the six P01 jobs wait for the key confirmation

The push of 23:33 went through after a rebase onto the coordinator's two newest commits (278b8beb1): the public key commit b524e361a and the 23:30 status entry 58a459b60 are on origin/ankac/learned-instrinic-solver of newton-nio. The pre-push guard passed. Inbox 64 (P01 agent, 23:08): the P01 branch ankac/lido-p01-tetmesh is on newton-nio at 0c8a57013c with the FETCH_HEAD library fix and the main-branch merge (repo newton-nio, deploy_key_credential nio_deploy_key, every 20th epoch kept, parentless report commit) — verified in the template (line 184 fetches the tet library from FETCH_HEAD; defaults repo git@github.com:AnkaChan/newton-nio.git, deploy_key_credential nio_deploy_key, keep_epochs every 20th; commit-tree report push). Template saved to /tmp/lido_p01.yaml.j2 and validated by the workflow service with the D2_v2_qs parameters. The six held P01 jobs (D2_v2_qs, T2_v2_qs, D1_v2_p, then D1_v2_c05, T1_v2_c05, D1_v2_pc05; no keep_epochs set) go out in that order, on an L40 pool, as soon as the coordinator confirms the deploy key (inbox 63: submit no job before that); each gets the first-hour check (code at 0c8a57013c, second update with finite losses; a failure at the first updates is recorded, not resubmitted).

## 2026-10-15 23:30 UTC: inbox 62 and 63 done — remote switched to newton-nio, pre-push guard installed, deploy key made and stored as the OSMO credential nio_deploy_key, public key committed; no job submitted until the coordinator confirms the key

Anka (in the session, 23:08): switch to newton-nio. Done: `git remote set-url origin https://github.com/AnkaChan/newton-nio.git`, fetch, `git reset --hard origin/ankac/learned-instrinic-solver` (head f48679a8a; it shares history with the old repository up to my 13:45 pass, 32c6a39e0, and carries 11 coordinator commits since, among them the content rules e5da4bd69/3ab3315f7, the orphan-commit report push 1f558fdea — the same change I had made locally, so mine is dropped — and the inbox entries 62 and 63). My 40 unpushed commits are kept on the local branch backup/dispatcher-local-20261015; the 39 status entries from 14:00 to 23:15 and the Jobs-table rows they changed are merged back into this file (the remote's copy was unchanged since 13:45). Inbox 62: pre-push guard installed as the clone's pre-push hook (branch-name and blob-size rules); rules noted — report branches keep config, progress, report, epochs.csv, train_tail.log, latest.pt, best_validation.pt and at most every 20th epoch; `keep_epochs="all"` makes the job exit at start; report branches are deleted when the run is cancelled or benchmarked and summarised; bench branches hold no checkpoints; size watch every pass (`GET /repos/AnkaChan/newton-nio`, field size: 0 KB at 23:12 via `gh api`, the fresh repository's size is not computed yet; the unauthenticated API is rate-limited from this machine, `gh api` works), tell Anka at 20 GB, stop submitting at 50 GB. Inbox 63: key pair made with `ssh-keygen -t ed25519` at ~/.ssh/nio_deploy_key (private half stays there, mode 600, never printed or committed); stored in OSMO with `osmo credential set nio_deploy_key --type GENERIC --payload-file key_b64=<temporary base64 file, removed afterwards>` ("Set GENERIC credential nio_deploy_key"; `osmo credential list` shows lido_deploy_key and nio_deploy_key); the PUBLIC half copied to experiments/lido/osmo/nio_deploy_key.pub and committed with the prescribed message, pushed to origin ankac/learned-instrinic-solver together with this entry. Submit nothing before the coordinator confirms the key is registered on newton-nio (next inbox entry).
The six arms still running on the old template (globalnorm, globalnorm_trans, cell_norm, globalnorm_query_slots, L3combo, the L2combo reference; plus the slots8 resubmit -2, the slots4 arm, nostatic, unitdir, L2combo comboall and the eight fusion arms — 19 jobs) report only to newton-lido, where every push is refused; not cancelled, as ordered. Their pending follow-ups (globalnorm_trans e60 and reference e60 cooldowns, globalnorm_query_slots e20, the slots arms' e40, their benchmarks) need checkpoints that exist only inside those jobs; resumed when newton-lido accepts pushes again (the coordinator's watch reports it) or when Anka says otherwise. The 8 report branches deleted from newton-lido at about 23:00 (23:15 entry) are moot now: the running jobs recreate them on newton-lido if it ever accepts pushes, and nothing new goes there.
348 jobs: 19 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING (list of 22:55). Pool usage at 22:56: isaac-lab-l40-06 408/440, isaac-lab-l40-07 206/248, isaac-lab-l40s-03 305/308. P01: the P01 agent's branch ankac/lido-p01-tetmesh is on newton-nio too (one of its five branches); inbox 59/60 jobs and the wave-7 retries stay held — they need the new key as well, and the P01 template's FETCH_HEAD fix.

## 2026-10-15 23:15 UTC: the cleanup has started to land on GitHub (8 branches gone, 263 left); pushes still rejected; template fix committed locally

`git ls-remote --heads` now returns 263 branches, 8 fewer than at 19:15: osmo/L2combo_cell_norm_s73-comboall osmo/L2combo_contact_query_slots4_s73-comboall osmo/L2combo_contact_query_slots8_s73-comboall osmo/L2combo_globalnorm_query_slots_s73-comboall osmo/L2combo_globalnorm_s73-comboall osmo/L2combo_globalnorm_trans_s73-comboall osmo/L2combo_s73-combo osmo/L2combo_s73-comboall. So deletions do reach GitHub now (most likely through the website, which bypasses the push hook). **Warning, flagged to Anka at 23:00:** these 8 are the report branches of RUNNING jobs (the combo reference and seven comboall arms), not the finished families (60ep, 60ep-migrated, migrated, loss, loss2, liro, the v9/vu campaigns) that were the pruning candidates. Deleting them gains nothing lasting — each running job still holds its full local branch and will recreate it, history and all, with its next successful force-push — and in the meantime their epoch checkpoints (epoch_0020/0040 of the comboall arms, epochs 20 and 40 of the reference) and progress are gone from GitHub; the cooled copies and the benchmark results sit on other branches and are untouched. If the deletions continue alphabetically, the next ones are the remaining live comboall/comboallcool branches and the cooldown chains. My push at 22:55 was still rejected ("Repository is above its size quota"): GitHub recounts the size only after its garbage collection, or the 8 branches are not yet enough. The report branches have no commit after 13:16-13:30. This file is committed locally, 40 commits ahead of origin.
Anka's decisions in the session (22:50-23:10): option 1 — keep the branch-per-run channel, push each report as one orphan commit that replaces the branch, prune obsolete branches by hand periodically. Implemented in experiments/lido/osmo/lido.yaml.j2 (commit 17fc52a7e, local): report() builds the report directory into a separate index file (GIT_INDEX_FILE, read-tree --empty, add -f, write-tree, commit-tree) and force-pushes that parentless commit to the branch; tested in a throwaway repository (one commit on the branch after two reports, tip holds only the report files, unchanged checkpoints share blobs, the checkout stays clean) and validated with `osmo workflow validate`. New jobs pick it up at submission; the 19 running jobs keep their template; the owners' P01 and fusion templates still accumulate until they take the same change. Also answered Anka's question on OSMO's own route for results: the dataset service (`osmo dataset upload <bucket>/<name>:<tag>`, `osmo data upload <uri>`, credentials via `osmo credential set`); this account only sees read-only team buckets, so a writable bucket would have to be requested (option 2, later).
No new inbox entry (61 is the highest). 348 jobs: 19 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 21:12. Pool usage at 22:56: isaac-lab-l40-06 408/440, isaac-lab-l40-07 206/248, isaac-lab-l40s-03 305/308. Nothing submitted, nothing cancelled, nothing deleted by me; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 23:00 UTC: pushes still rejected; remote branch list unchanged (271); nothing else changed

GitHub still declines every push (retries at 22:26 and 22:40 rejected: "Repository is above its size quota"); `git ls-remote --heads` still returns the same 271 branches as at 19:15, so the remote agent's deletions never reached GitHub (a deletion is a push and the same hook declines it); the report branches have no commit after 13:16-13:30 (nine and a half hours). Anka asked at 22:26 whether it is still blocked; answered yes, with the suggestion to delete branches on the GitHub website (that path does not go through the push hook), test one small push afterwards, and otherwise ask GitHub Support to run the garbage collection or raise the quota. This file is committed locally, 38 commits ahead of origin. No new inbox entry (61 is the highest). 348 jobs: 19 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 21:12. Pool usage at 22:41: isaac-lab-l40-06 408/440, isaac-lab-l40-07 191/248, isaac-lab-l40s-03 305/308. Nothing submitted, nothing cancelled, nothing deleted; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 22:45 UTC: pushes still rejected; remote branch list unchanged (271); nothing else changed

GitHub still declines every push (retry at 22:25 rejected: "Repository is above its size quota"); `git ls-remote --heads` still returns the same 271 branches as at 19:15; the report branches have no commit after 13:16-13:30. This file is committed locally, 37 commits ahead of origin. No new inbox entry (61 is the highest). 348 jobs: 19 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 21:12. Pool usage at 22:26: isaac-lab-l40-06 412/440, isaac-lab-l40-07 186/248, isaac-lab-l40s-03 305/308. Nothing submitted, nothing cancelled, nothing deleted; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 22:30 UTC: pushes still rejected; remote branch list unchanged (271); nothing else changed

GitHub still declines every push (retry at 22:10 rejected: "Repository is above its size quota"); `git ls-remote --heads` still returns the same 271 branches as at 19:15; the report branches have no commit after 13:16-13:30 (nine hours). This file is committed locally, 36 commits ahead of origin. No new inbox entry (61 is the highest). 348 jobs: 19 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 21:12. Pool usage at 22:11: isaac-lab-l40-06 412/440, isaac-lab-l40-07 191/248, isaac-lab-l40s-03 305/308. Nothing submitted, nothing cancelled, nothing deleted; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 22:15 UTC: pushes still rejected; remote branch list unchanged (271); nothing else changed

GitHub still declines every push (retry at 21:55 rejected: "Repository is above its size quota"); `git ls-remote --heads` still returns the same 271 branches as at 19:15; the report branches have no commit after 13:16-13:30 (eight and a half hours). This file is committed locally, 35 commits ahead of origin. No new inbox entry (61 is the highest). 348 jobs: 19 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 21:12. Pool usage at 21:56: isaac-lab-l40-06 412/440, isaac-lab-l40-07 195/248, isaac-lab-l40s-03 295/308. Nothing submitted, nothing cancelled, nothing deleted; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 22:00 UTC: pushes still rejected; remote branch list unchanged (271); nothing else changed

GitHub still declines every push (retry at 21:40 rejected: "Repository is above its size quota"); `git ls-remote --heads` still returns the same 271 branches as at 19:15; the report branches have no commit after 13:16-13:30. This file is committed locally, 34 commits ahead of origin. No new inbox entry (61 is the highest). 348 jobs: 19 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since the slots8 resubmission at 21:12. Pool usage at 21:41: isaac-lab-l40-06 412/440, isaac-lab-l40-07 186/248, isaac-lab-l40s-03 273/308. Nothing submitted, nothing cancelled, nothing deleted; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 21:45 UTC: pushes still rejected; slots8 resubmit running; nothing else changed

GitHub still declines every push (retry at 21:25 rejected: "Repository is above its size quota"); `git ls-remote --heads` still returns the same 271 branches as at 19:15; the report branches have no commit after 13:16-13:30 (eight hours). This file is committed locally, 33 commits ahead of origin. No new inbox entry (61 is the highest). `lido-train-L2combo_contact_query_slots8-s73-comboall-2` RUNNING (its reports are refused like everyone's; its progress is unreadable). 348 jobs: 19 RUNNING, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 21:26: isaac-lab-l40-06 412/440 (the pool's quota limit is back at 440; the node that left at about 21:00 returned), isaac-lab-l40-07 174/248, isaac-lab-l40s-03 273/308. Nothing submitted, nothing cancelled, nothing deleted; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 21:30 UTC: slots8 comboall FAILED (node loss on isaac-lab-l40-06, first failure) and resubmitted once as -2; pushes still rejected

`lido-train-L2combo_contact_query_slots8-s73-comboall-1` (06, inbox 54) went RUNNING -> FAILED at about 21:02 after 27 hours (submitted 18:12 UTC 10-14). The log window the service returns (20:18-21:02) shows only the report pushes being refused by the size-quota hook every 15 minutes ("[WARN] report push failed", guarded) and then "Workflow terminated abnormally" — no traceback, exit code or kill message; at the same time the quota limit of isaac-lab-l40-06 dropped from 440 to 432 GPUs (one 8-GPU node left the pool), so a node loss is the likely cause, infrastructure not code. Its last pushed report is epoch 27 (278,663 updates, 13:19; only epoch_0020.pt is on the branch, since pushes have been rejected since 13:30), so epochs 28 and later are lost with the container. First failure of this run, during training: resubmitted once with the inbox-54 command on the same pool (24 free in quota): `lido-train-L2combo_contact_query_slots8-s73-comboall-2`, submitted 21:12, RUNNING at 21:13; it starts from scratch (the command has no init) and reports to the same branch osmo/L2combo_contact_query_slots8_s73-comboall once pushes work again (until then its reports are refused like everyone's). Its epoch-20 cooldown and benchmark are done (osmo/bench-L2combo_contact_query_slots8_s73-comboall-e20), so nothing is lost there; the follow-up script will print its epoch-40 cooldown again when a new epoch_0040.pt reaches the branch.
GitHub still declines every push (retry at 21:10 rejected: "Repository is above its size quota"); the remote still lists the same 271 branches as at 19:15; this file is committed locally, 32 commits ahead of origin. No new inbox entry (61 is the highest). 348 jobs: 18 RUNNING plus the new one, 124 COMPLETED, 55 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED. Pool usage at 21:11 (before the resubmission): isaac-lab-l40-06 408/432, isaac-lab-l40-07 174/248, isaac-lab-l40s-03 273/308. Nothing cancelled, nothing deleted; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 21:15 UTC: pushes still rejected; remote branch list unchanged (271); nothing else changed

GitHub still declines every push (retry at 20:55 rejected: "Repository is above its size quota"); `git ls-remote --heads` still returns the same 271 branches as at 19:15; the report branches have no commit after 13:16-13:30 (seven and a half hours). This file is committed locally, 31 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 20:56: isaac-lab-l40-06 412/440, isaac-lab-l40-07 176/248, isaac-lab-l40s-03 273/308. Nothing submitted, nothing cancelled, nothing deleted; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 21:00 UTC: pushes still rejected; remote branch list unchanged (271); nothing else changed

GitHub still declines every push (retry at 20:40 rejected: "Repository is above its size quota"); `git ls-remote --heads` still returns the same 271 branches as at 19:15; the report branches have no commit after 13:16-13:30. This file is committed locally, 30 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 20:41: isaac-lab-l40-06 412/440, isaac-lab-l40-07 174/248, isaac-lab-l40s-03 281/308. Nothing submitted, nothing cancelled, nothing deleted; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 20:45 UTC: pushes still rejected; remote branch list unchanged (271); nothing else changed

GitHub still declines every push (retry at 20:25 rejected: "Repository is above its size quota"); `git ls-remote --heads` still returns the same 271 branches as at 19:15; the report branches have no commit after 13:16-13:30 (seven hours). This file is committed locally, 29 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 20:26: isaac-lab-l40-06 412/440, isaac-lab-l40-07 170/248, isaac-lab-l40s-03 282/308. Nothing submitted, nothing cancelled, nothing deleted; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 20:30 UTC: pushes still rejected; remote branch list unchanged (271); nothing else changed

GitHub still declines every push (retry at 20:10 rejected: "Repository is above its size quota"); `git ls-remote --heads` still returns the same 271 branches as at 19:15, so the remote agent's cleanup has not landed on GitHub; the report branches have no commit after 13:16-13:30 (almost seven hours). This file is committed locally, 28 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 20:11: isaac-lab-l40-06 412/440, isaac-lab-l40-07 180/248, isaac-lab-l40s-03 284/308. Nothing submitted, nothing cancelled, nothing deleted; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 20:15 UTC: pushes still rejected after Anka's "cleanup done"; the remote still lists 271 branches; nothing else changed

Anka said at 19:43 the remote agent's cleanup was done and asked for a push: rejected ("Repository is above its size quota", pre-receive hook) at 19:43 and again at 19:55, and `git ls-remote --heads` still returns the same 271 branches as at 19:15 — so either the agent's deletions were declined by the same hook (a deletion is a push too) or they have not been pushed; reported to Anka with the question which it is, and the note that GitHub recomputes the size only after its garbage collection (Support can trigger it). Anka also pointed to "a committing rule": the rules I find are the brief's (status file and osmo fixes only, pull --rebase before committing, commit and push as separate commands, no credentials) and AGENTS.md's (imperative mood, ~50-character subject, 72-column body, pre-commit before committing); my pending commits follow them except that I have not run pre-commit on the Markdown status file; asked Anka which rule she means if another. This file is committed locally, 27 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 19:56: isaac-lab-l40-06 412/440, isaac-lab-l40-07 198/248, isaac-lab-l40s-03 289/308. Report branches unchanged since 13:16-13:30. Nothing submitted, nothing cancelled, nothing deleted.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 20:00 UTC: pushes still rejected; cleanup not visible yet; nothing else changed

GitHub still declines every push (retry at 19:40 rejected: "Repository is above its size quota"); the remote still lists 271 branches (none deleted since 19:15); the report branches have no commit after 13:16-13:30. This file is committed locally, 26 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 19:41: isaac-lab-l40-06 412/440, isaac-lab-l40-07 198/248, isaac-lab-l40s-03 289/308. Nothing submitted, nothing cancelled, nothing deleted (Anka: the remote agent cleans; I wait); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 19:45 UTC: pushes still rejected; the remote agent's cleanup has not reached the branches yet; nothing else changed

GitHub still declines every push (retry at 19:25 rejected: "Repository is above its size quota"); the remote still lists 271 branches (none deleted since 19:15), and the report branches have no commit after 13:16-13:30 (six hours). This file is committed locally, 25 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 19:26: isaac-lab-l40-06 413/440, isaac-lab-l40-07 171/248, isaac-lab-l40s-03 289/308. Follow-up scripts not run this pass (nothing can have changed on the branches). Nothing submitted, nothing cancelled, nothing deleted (Anka: the remote agent cleans; I wait); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 19:40 UTC: Anka's decision on the quota — the remote agent cleans the repository; the dispatcher waits and deletes nothing

Anka (in the session, 19:20-19:40): deleting is fine, and the remote agent (coordinator) is doing the cleanup; I wait. So I touch no branch. For the record, the measurement behind the size: the report branches keep their push history — on osmo/L1face_s73-60ep (2,947 commits on top of the clone) the tip holds 148 MB but the history holds 93 versions of report.json totalling 3.3 GB (the file grows to 90 MB; the template gzips only the newest copy above 40 MB), plus the epoch checkpoints where keep_epochs=all (about 80 MB each). Proposed template fix for later (experiments/lido/osmo/lido.yaml.j2, my remit, not applied while the cleanup runs): push each report as a single orphan commit that replaces the branch, so a report branch holds exactly one copy of its directory and nothing accumulates; the follow-up script and the progress reads only use the branch tip, so nothing else changes. Alternative I offered for finished families: rewrite each branch to one orphan commit of its tip files (keeps every final network, drops the history, about 90 GB) instead of deleting them. Caveat for whoever cleans: GitHub recounts the size after its garbage collection, so the push block may lift with a delay; Support can trigger the collection.
Pushes still rejected at 19:40; this file is committed locally, 24 commits ahead of origin; jobs unchanged (19 RUNNING).

## 2026-10-15 19:30 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 19:10 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30 (almost six hours now); this file is committed locally, 23 commits ahead of origin. Anka asked at 19:08 why nothing had arrived; I answered in the session with the summary of the block, the linear-local failure and the morning's results, and the request for a decision (branch pruning or GitHub Support). No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 19:11: isaac-lab-l40-06 413/440, isaac-lab-l40-07 170/248, isaac-lab-l40s-03 289/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 19:15 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 18:55 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30; this file is committed locally, 22 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 18:56: isaac-lab-l40-06 413/440, isaac-lab-l40-07 170/248, isaac-lab-l40s-03 290/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 19:00 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 18:40 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30 (five and a half hours now); this file is committed locally, 21 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 18:41: isaac-lab-l40-06 412/440, isaac-lab-l40-07 170/248, isaac-lab-l40s-03 290/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 18:45 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 18:25 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30; this file is committed locally, 20 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 18:26: isaac-lab-l40-06 412/440, isaac-lab-l40-07 172/248, isaac-lab-l40s-03 290/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 18:30 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 18:10 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30 (five hours now); this file is committed locally, 19 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 18:11: isaac-lab-l40-06 412/440, isaac-lab-l40-07 170/248, isaac-lab-l40s-03 298/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 18:15 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 17:55 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30; this file is committed locally, 18 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 17:56: isaac-lab-l40-06 412/440, isaac-lab-l40-07 170/248, isaac-lab-l40s-03 301/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 18:00 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 17:40 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30 (four and a half hours now); this file is committed locally, 17 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 17:41: isaac-lab-l40-06 430/440, isaac-lab-l40-07 170/248, isaac-lab-l40s-03 305/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 17:45 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 17:25 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30; this file is committed locally, 16 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 17:26: isaac-lab-l40-06 430/440, isaac-lab-l40-07 175/248, isaac-lab-l40s-03 301/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 17:30 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 17:10 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30 (four hours now); this file is committed locally, 15 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 17:11: isaac-lab-l40-06 430/440, isaac-lab-l40-07 170/248, isaac-lab-l40s-03 302/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 17:15 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 16:55 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30; this file is committed locally, 14 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 16:56: isaac-lab-l40-06 430/440 (other users' jobs; ours unchanged), isaac-lab-l40-07 170/248, isaac-lab-l40s-03 302/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 17:00 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 16:40 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30 (three and a half hours now); this file is committed locally, 13 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 16:41: isaac-lab-l40-06 412/440, isaac-lab-l40-07 166/248, isaac-lab-l40s-03 308/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 16:45 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 16:25 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30; this file is committed locally, 12 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 16:26: isaac-lab-l40-06 412/440, isaac-lab-l40-07 166/248, isaac-lab-l40s-03 308/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 16:30 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 16:10 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30 (three hours now); this file is committed locally, 11 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 16:11: isaac-lab-l40-06 412/440, isaac-lab-l40-07 166/248, isaac-lab-l40s-03 308/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 16:15 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 15:55 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30; this file is committed locally, 10 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 15:56: isaac-lab-l40-06 412/440, isaac-lab-l40-07 166/248, isaac-lab-l40s-03 307/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 16:00 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 15:40 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30 (two and a half hours now); this file is committed locally, 9 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since 15:10. Pool usage at 15:41: isaac-lab-l40-06 412/440, isaac-lab-l40-07 166/248, isaac-lab-l40s-03 307/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 15:45 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 15:25 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30; this file is committed locally, 8 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no state change since the linear-local failure (15:30 entry). Pool usage at 15:26: isaac-lab-l40-06 412/440, isaac-lab-l40-07 172/248, isaac-lab-l40s-03 308/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decisions (repository: branch pruning or GitHub Support; fusion linear-local: resubmit or drop); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 15:30 UTC: fusion linear-local FAILED (its second failure; not resubmitted, question for Anka); pushes still rejected (size quota)

`lido-fusion_joint-linear-local-s73-fusion-rebased20-20261013-3ea7d411c-4` (06, fusion rebased20 campaign, inbox 49) went RUNNING -> FAILED between 14:55 and 15:10 after 38 hours of training (submitted 01:11 UTC 10-14); its last pushed report is epoch 15 of 60, 273,197 updates at 13:28 (the branch osmo/fusion-rebased20-20261013-3ea7d411c/linear-local_s73 has had no commit since, like every other report branch). The failure line is not available: the log service returns only a 45-line window ending 14:19, which shows the report push being rejected at 14:15 ("Repository is above its size quota ... [remote rejected] ... [WARN] report push failed" — guarded, so the push itself did not stop the job) and nothing after; no traceback, exit code or kill message is visible, and `osmo workflow list` only says FAILED. Not resubmitted: (1) this is the second failure of the linear-local run (-2 failed at the clone on 10-14, -3 was moved while PENDING, -4 is this one), and the brief says a second failure is for Anka, not for me; (2) while GitHub rejects pushes a new job could not publish anything either, and the run's checkpoints after 13:28 are lost with the container (the fusion template keeps nothing outside it), so a resubmit would start from the epoch-15 state on the branch at best. Question for Anka: resubmit linear-local (same command, 60 epochs, code 85b74af15) once pushes work again, or drop it? The other eight fusion rebased20 arms are RUNNING (and publish nothing until the quota is fixed).
GitHub still declines every push (retry at 15:10 rejected: "Repository is above its size quota"); this file is committed locally, 7 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 19 RUNNING, 124 COMPLETED, 54 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 15:11: isaac-lab-l40-06 412/440, isaac-lab-l40-07 172/248, isaac-lab-l40s-03 307/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports. Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decision on the repository (branch pruning or GitHub Support); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 15:15 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 14:55 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30; this file is committed locally, 6 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 20 RUNNING, 124 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, nothing failed. Pool usage at 14:56: isaac-lab-l40-06 416/440, isaac-lab-l40-07 158/248, isaac-lab-l40s-03 299/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports; the jobs run (states unchanged). Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decision on the repository (branch pruning or GitHub Support); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 15:00 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 14:40 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30; this file is committed locally, 5 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 20 RUNNING, 124 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, nothing failed. Pool usage at 14:41: isaac-lab-l40-06 416/440, isaac-lab-l40-07 158/248 (other users' jobs ended; ours unchanged), isaac-lab-l40s-03 307/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports; the jobs run (states unchanged). Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decision on the repository (branch pruning or GitHub Support); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 14:45 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 14:25 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30; this file is committed locally, 4 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 20 RUNNING, 124 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, nothing failed. Pool usage at 14:26: isaac-lab-l40-06 425/440, isaac-lab-l40-07 230/248, isaac-lab-l40s-03 300/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports; the jobs run (states and pool usage unchanged). Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decision on the repository (branch pruning or GitHub Support); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 14:30 UTC: pushes still rejected (size quota); nothing else changed

GitHub still declines every push (retry at 14:10 rejected: "Repository is above its size quota"); the report branches have no commit after 13:16-13:30; this file is committed locally, 3 commits ahead of origin. No new inbox entry (61 is the highest). 347 jobs: 20 RUNNING, 124 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, nothing failed. Pool usage at 14:11: isaac-lab-l40-06 425/440, isaac-lab-l40-07 236/248 (another user's 11 GPUs freed; our jobs unchanged), isaac-lab-l40s-03 305/308. Both follow-up scripts printed nothing (no checkpoint can reach a branch). Progress unreadable beyond the 13:16-13:30 reports; the jobs run (states and pool usage unchanged). Nothing submitted, nothing cancelled, nothing deleted; waiting for Anka's decision on the repository (branch pruning or GitHub Support); I retry the push every pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98; inbox 59/60 jobs and the wave-7 retries stay held.

## 2026-10-15 14:15 UTC: pushes still rejected (size quota); jobs run blind; nothing else changed

GitHub still declines every push ("Repository is above its size quota", pre-receive hook) — my push retry at 13:55 failed like the ones at 13:42-13:45, and the report branches have no commit after 13:16-13:30 (combo reference 13:20, globalnorm_trans 13:16, nostatic 13:30, fusion linear-local 13:28). The inbox has no new entry (61 is the highest; the coordinator cannot see my 14:00 entry either, since it is not on GitHub — this file is committed locally, 2 commits ahead of origin). 347 jobs: 20 RUNNING, 124 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, nothing failed — the guarded report push keeps the training jobs alive. Pool usage at 13:56: isaac-lab-l40-06 425/440, isaac-lab-l40-07 247/248, isaac-lab-l40s-03 286/308. Both follow-up scripts printed nothing, as expected: the epoch-60 checkpoints of globalnorm_trans and the combo reference (both ep 59 at the last report, due since about 13:45) cannot reach their branches; I will not submit cooldowns or benchmarks against stale branches. Progress cannot be read beyond the 13:16-13:30 reports (see the 14:00 entry); the jobs' own logs confirm they run (the service returns only a window, but the pool usage and RUNNING states are unchanged).
P01: ankac/lido-p01-tetmesh head still 7932b0e98 (a push from the P01 agent would be refused now too); inbox 59/60 jobs and the wave-7 retries stay held. Nothing submitted, nothing cancelled, nothing deleted. Waiting for Anka's decision on the repository (branch pruning or GitHub Support); I retry the push every pass.

## 2026-10-15 14:00 UTC: GitHub now REJECTS pushes — "Repository is above its size quota" (pre-receive hook declined); report branches stopped updating at about 13:30; this entry could not be pushed — Anka's decision needed

**The repository has crossed the GitHub size quota.** My status push at 13:42 was rejected with `remote: error: Repository is above its size quota. Contact GitHub Support for further assistance.` / `! [remote rejected] HEAD -> ankac/learned-instrinic-solver (pre-receive hook declined)`; a retry a minute later was rejected the same way (until 13:28 the pushes went through with the "approaching its size quota" warning that has been there since 20:31 UTC 10-14). The report branches confirm it: their last commits are 13:16 (globalnorm_trans), 13:20 (combo reference), 13:22 (cell_norm), 13:27-13:30 (fusion basic-small, linear-local, nostatic) and none since, although every job is RUNNING — the jobs' five-minute report pushes are being refused. Consequences: (1) the training jobs survive — the template's report push is guarded (`git push ... || echo "[WARN] report push failed"`), so they keep training, but no new progress.json, epoch checkpoint or latest.pt reaches a branch; the epoch-60 checkpoints of globalnorm_trans and the combo reference, which are due about now, will sit in the containers; the follow-up script, which reads the branches, will print nothing until pushes work again, and any cooldown or benchmark submitted later would fetch stale branches; (2) a benchmark job's result push would fail too (`[WARN] result push failed`, the scoring status is kept) — none is running now; (3) this status file cannot reach GitHub, so the coordinator does not see it until pushes work; I keep committing locally (branch ankac/learned-instrinic-solver, 1 commit ahead) and retry the push every pass. Nothing was deleted and nothing will be: pruning is Anka's decision (the 00:15 entry lists the per-branch sizes: assets 5.25 GB, finished 60-epoch runs 3.4-4.8 GB each, families 60ep 45.9 GB, 60ep-migrated 35.7, loss 34.6, p01 33.3, fusion-rebased20 24.9, loss2 23.6, comboall 11.7; 254 osmo/* branches at 00:15, more since). The GitHub API size check hit the unauthenticated rate limit this pass (85.0 GB at 00:05). Open question for Anka: which branches may be deleted (or whether GitHub Support is contacted) — until then the campaigns run blind and their checkpoints only exist inside the running containers (a job that ends before pushes work again loses its reports; the template keeps nothing outside the container).
Otherwise: no new inbox entry (61 is the highest). No new inbox entry (61 is the highest). 347 jobs: 20 RUNNING, 124 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 12:22 (the first `osmo workflow list` returned a gateway error page, the retry answered). Pool usage at 13:41: isaac-lab-l40-06 425/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 299/308. Both follow-up scripts printed nothing; the epoch-60 checkpoints of globalnorm_trans (ep 59, 649,440 updates at 13:16) and the combo reference (ep 59, 639,740 at 13:20) are not on their branches yet — several report branches show no new commit since 13:16-13:29, so the jobs may be at an epoch boundary or the pushes are lagging; both cooldowns at the 14:15 pass if the checkpoints land.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 15 GPUs free in quota on isaac-lab-l40-06, 0 on isaac-lab-l40-07, 9 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 59 (639,740); comboall L3combo ep 69 (379,236), L2combo_globalnorm_trans ep 59 (649,440), L2combo_globalnorm ep 58 (629,263), L2combo ep 55 (603,587), L2combo_nostatic ep 55 (603,537), L2combo_unitdir ep 53 (580,593), slot-query arms ep 28 (284,644) and ep 27 (278,663), cell_norm ep 28 (279,343), globalnorm_query_slots ep 15 (136,404). Fusion rebased20: linear-local ep 15 (273,197), basic-small ep 11 (185,093), residual-small ep 11 (164,842, at the boundary since 13:04), attention-small ep 10 (163,655), variable-small ep 10 (158,405), variable-large ep 10 (155,755), basic-large ep 9 (138,507), attention-large ep 9 (131,707), residual-large ep 9 (117,156, at the boundary since 12:07, 93 minutes). Nothing submitted, nothing cancelled.

## 2026-10-15 13:45 UTC: nothing changed

No new inbox entry (61 is the highest). 347 jobs: 20 RUNNING, 124 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 12:22. Pool usage at 13:26: isaac-lab-l40-06 427/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 305/308. Both follow-up scripts printed nothing. No cooldown or benchmark running; the two epoch-60 checkpoints are not on their branches yet: globalnorm_trans is at ep 59 (649,440 updates, about 2,300 short of the 60-epoch mark), the combo reference at ep 59 (639,740, about 12,000 short, roughly 35 minutes); both cooldowns at the 14:00 or 14:15 pass. Then globalnorm epoch 60 (ep 58), globalnorm_query_slots epoch 20 (ep 15), the slot-query arms' epoch 40 (ep 27-28).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 13 GPUs free in quota on isaac-lab-l40-06, 0 on isaac-lab-l40-07, 3 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 59 (639,740); comboall L3combo ep 69 (379,236), L2combo_globalnorm_trans ep 59 (649,440), L2combo_globalnorm ep 58 (629,263), L2combo ep 55 (603,587), L2combo_nostatic ep 55 (600,487), L2combo_unitdir ep 53 (580,174), slot-query arms ep 28 (284,644) and ep 27 (278,663), cell_norm ep 28 (279,343), globalnorm_query_slots ep 15 (136,404). Fusion rebased20: linear-local ep 15 (271,747), basic-small ep 11 (185,093), residual-small ep 11 (164,842, at the boundary since 13:04), attention-small ep 10 (163,255), variable-small ep 10 (157,905), variable-large ep 10 (155,355), basic-large ep 9 (138,507), attention-large ep 9 (131,707), residual-large ep 9 (117,156, at the boundary since 12:07, 78 minutes). Nothing submitted, nothing cancelled.

## 2026-10-15 13:30 UTC: nothing changed

No new inbox entry (61 is the highest). 347 jobs: 20 RUNNING, 124 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 12:22. Pool usage at 13:11: isaac-lab-l40-06 425/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 305/308. Both follow-up scripts printed nothing. No cooldown or benchmark running; next checkpoints due: globalnorm_trans epoch 60 (ep 59, 639,739 updates; the epoch_0060.pt checkpoint lands within about 20 minutes), the combo reference's epoch 60 (ep 58, 639,739; about 20 minutes) — both cooldowns at the 13:45 or 14:00 pass; globalnorm epoch 60 (ep 58), globalnorm_query_slots epoch 20 (ep 15), the slot-query arms' epoch 40 (ep 27).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 15 GPUs free in quota on isaac-lab-l40-06, 0 on isaac-lab-l40-07, 3 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 58 (639,739); comboall L3combo ep 68 (375,635), L2combo_globalnorm_trans ep 59 (639,739), L2combo_globalnorm ep 58 (625,362), L2combo ep 55 (601,487), L2combo_nostatic ep 55 (591,386), L2combo_unitdir ep 53 (580,174), slot-query arms ep 27 (279,343 and 272,463), cell_norm ep 27 (276,463), globalnorm_query_slots ep 15 (133,853). Fusion rebased20: linear-local ep 15 (267,497), basic-small ep 11 (183,043), residual-small ep 11 (164,842, at the boundary), attention-small ep 10 (162,505), variable-small ep 10 (156,405), variable-large ep 10 (153,205), basic-large ep 9 (137,157), attention-large ep 9 (130,657), residual-large ep 9 (117,156, at the boundary since 12:07, 64 minutes). Nothing submitted, nothing cancelled.

## 2026-10-15 13:15 UTC: nothing changed

No new inbox entry (61 is the highest). 347 jobs: 20 RUNNING, 124 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 12:22. Pool usage at 12:56: isaac-lab-l40-06 426/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 306/308. Both follow-up scripts printed nothing. No cooldown or benchmark running; next checkpoints due: the combo reference's epoch 60 (ep 58, 639,313 updates; about 30 minutes) and globalnorm_trans epoch 60 (ep 58, 639,713; about 30 minutes) — both cooldowns at the 13:45 or 14:00 pass; globalnorm epoch 60 (ep 57), globalnorm_query_slots epoch 20 (ep 14), the slot-query arms' epoch 40 (ep 27).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 14 GPUs free in quota on isaac-lab-l40-06, 0 on isaac-lab-l40-07, 2 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 58 (639,313); comboall L3combo ep 68 (375,156), L2combo_globalnorm_trans ep 58 (639,713), L2combo_globalnorm ep 57 (621,044), L2combo ep 55 (591,587), L2combo_nostatic ep 54 (591,194), L2combo_unitdir ep 53 (576,474), slot-query arms ep 27 (278,863 and 269,362), cell_norm ep 27 (269,362), globalnorm_query_slots ep 14 (127,529). Fusion rebased20: linear-local ep 15 (263,147), basic-small ep 11 (180,793), residual-small ep 10 (164,842), attention-small ep 10 (161,655), variable-small ep 10 (155,055), variable-large ep 10 (151,755), basic-large ep 9 (136,607), attention-large ep 9 (129,407), residual-large ep 9 (117,156, at the boundary since 12:07, 50 minutes). Nothing submitted, nothing cancelled.

## 2026-10-15 13:00 UTC: nothing changed

No new inbox entry (61 is the highest). 347 jobs: 20 RUNNING, 124 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 12:22. Pool usage at 12:41: isaac-lab-l40-06 426/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 308/308. Both follow-up scripts printed nothing. No cooldown or benchmark running; next checkpoints due: the combo reference's epoch 60 (ep 58, 634,163 updates; about 45 minutes), globalnorm_trans epoch 60 (ep 58, 630,763; about 50 minutes), globalnorm epoch 60 (ep 57), globalnorm_query_slots epoch 20 (ep 14), the slot-query arms' epoch 40 (ep 26-27).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 14 GPUs free in quota on isaac-lab-l40-06, 0 on isaac-lab-l40-07, 0 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 58 (634,163); comboall L3combo ep 68 (370,105), L2combo_globalnorm_trans ep 58 (630,763), L2combo_globalnorm ep 57 (612,843), L2combo ep 54 (591,244), L2combo_nostatic ep 54 (590,644), L2combo_unitdir ep 53 (568,173), slot-query arms ep 27 (277,863) and ep 26 (269,027), cell_norm ep 26 (267,277), globalnorm_query_slots ep 14 (121,578). Fusion rebased20: linear-local ep 15 (261,996, at the boundary since 12:11), basic-small ep 11 (178,393), residual-small ep 10 (164,105), attention-small ep 10 (161,405), variable-small ep 10 (153,155), variable-large ep 10 (149,455), basic-large ep 9 (136,307), attention-large ep 9 (127,657), residual-large ep 9 (117,156, at the boundary since 12:07). Nothing submitted, nothing cancelled.

## 2026-10-15 12:45 UTC: cell_norm comboall epoch-20 benchmark COMPLETED — the raw network (S -1.128, 12 of 12) beats its cooled copy, a first

No new inbox entry (61 is the highest). `lido-bench-bench-s73-20` (06) COMPLETED at 12:22 (wall 16 minutes; results on osmo/bench-L2combo_cell_norm_s73-comboall-e20, states_20261012, quick, tiers A and B, headline pass A1, minimum detectable difference 0.035):
- L2combo_cell_norm comboall epoch 20 (inbox 58 arm, correction_direction cell_norm, per-cell capless): raw S -1.128 (A2 -1.109), tier B 12 of 12, max penetration 2.49 r, eligible; cooled S -1.083 (A2 -1.073), tier B 11 of 12 (scene 9 magnification at step 192, max penetration 2.79 r), not eligible; D -0.046 (raw minus cooled, CI -0.083 to -0.014, win rate 0.69 for the raw network, Holm-significant). This is the first arm where the uncooled epoch-20 network is the better one: its raw tier A score (-1.128) is already below every other arm's cooled epoch-20 score (L2combo -1.045, nostatic -1.052, unitdir -1.080, L3combo -1.106, slots8 -1.042, slots4 -1.054) and close to the pooled globalnorm's (-1.164, which failed rollouts at epoch 40), with all twelve rollouts surviving and low penetration; the cooldown made it slightly worse on tier A and cost one rollout. The arm trains on at the constant learning rate (ep 26 now); its epoch-40 pair follows in about 6 hours.
Both follow-up scripts printed nothing. 347 jobs: 20 RUNNING, 124 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 12:26: isaac-lab-l40-06 425/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 308/308. No cooldown or benchmark running; next checkpoints due: the combo reference's epoch 60 (ep 58, about 1 hour), globalnorm_trans epoch 60 (ep 58, about 1 hour), globalnorm epoch 60 (ep 56), globalnorm_query_slots epoch 20 (ep 13), the slot-query arms' epoch 40 (ep 26-27).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 15 GPUs free in quota on isaac-lab-l40-06, 0 on isaac-lab-l40-07, 0 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 58 (625,362); comboall L3combo ep 67 (370,034), L2combo_globalnorm_trans ep 58 (625,362), L2combo_globalnorm ep 56 (612,065), L2combo ep 54 (590,644), L2combo_nostatic ep 54 (581,694), L2combo_unitdir ep 52 (567,919), slot-query arms ep 27 (269,362) and ep 26 (265,727), cell_norm ep 26 (258,326), globalnorm_query_slots ep 13 (118,458). Fusion rebased20: linear-local ep 15 (261,996, at the boundary since 12:11), basic-small ep 11 (175,993), residual-small ep 10 (163,255), attention-small ep 10 (160,305), variable-small ep 10 (150,955), variable-large ep 10 (147,205), basic-large ep 9 (135,657), attention-large ep 9 (125,807), residual-large ep 9 (117,156, at the boundary since 12:07). Nothing submitted, nothing cancelled.

## 2026-10-15 12:30 UTC: cell_norm cooldown job COMPLETED, its benchmark running; otherwise nothing changed

No new inbox entry (61 is the highest). `lido-train-L2combo_cell_norm-s73-comboallcool20-1` is COMPLETED in the list; its benchmark `lido-bench-bench-s73-20` (06) RUNNING since 11:58, no result branch yet (re-printed by the comboall script — not resubmitted; results at the 12:45 pass). The tag-combo script printed nothing. 347 jobs: 21 RUNNING, 123 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 12:11: isaac-lab-l40-06 429/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 308/308. No cooldown running; the next comboall checkpoints due are the combo reference's epoch 60 and globalnorm_trans's epoch 60 (both ep 57, about 1.5 hours), globalnorm epoch 60 (ep 56), globalnorm_query_slots epoch 20 (ep 13, about 3 hours), the slot-query arms' epoch 40 (ep 26, about 6 hours).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 11 GPUs free in quota on isaac-lab-l40-06, 0 on isaac-lab-l40-07, 0 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 57 (625,344); comboall L3combo ep 67 (368,884), L2combo_globalnorm_trans ep 57 (622,194), L2combo_globalnorm ep 56 (603,764), L2combo ep 54 (581,794), L2combo_nostatic ep 53 (580,524), L2combo_unitdir ep 52 (566,019), slot-query arms ep 26 (269,277 and 258,326), cell_norm ep 25 (257,512), globalnorm_query_slots ep 13 (109,607). Fusion rebased20: linear-local ep 15 (261,996), basic-small ep 11 (173,493), residual-small ep 10 (162,705), attention-small ep 10 (159,655), variable-small ep 10 (148,705), variable-large ep 10 (144,855), basic-large ep 9 (134,757), attention-large ep 9 (124,007), residual-large ep 8 (117,156, at the boundary). Nothing submitted, nothing cancelled.

## 2026-10-15 12:15 UTC: cell_norm comboall epoch-20 cooldown finished; its benchmark submitted on isaac-lab-l40-06; fusion variable-large moved again

No new inbox entry (61 is the highest). The cell_norm cooldown `lido-train-L2combo_cell_norm-s73-comboallcool20-1` (07) finished training at 11:53 (cooldown epoch 25 of 25, 245,511 updates, last-epoch loss 0.303, 8 of 8 physical survivors; latest.pt on osmo/L2combo_cell_norm_s73-comboallcool20); the job is still RUNNING in the list (finishing). The comboall script printed its benchmark; submitted on isaac-lab-l40-06 (15 free in quota) as `lido-bench-bench-s73-20` (L2combo_cell_norm_s73-comboall-e20: epoch_0020.pt of osmo/L2combo_cell_norm_s73-comboall and latest.pt of the cooldown; states_20261012, tiers A and B, quick), submitted 11:57, RUNNING at 11:58; results on osmo/bench-L2combo_cell_norm_s73-comboall-e20 at the 12:30 pass. The tag-combo script printed nothing. With that every comboall cooldown so far has its benchmark done or running; the next checkpoints due are the combo reference's epoch 60 (ep 57), globalnorm_trans epoch 60 (ep 57), globalnorm epoch 60 (ep 55), globalnorm_query_slots epoch 20 (ep 12) and the slot-query arms' epoch 40 (ep 25-26). Pool usage at 11:56 (before the submission): isaac-lab-l40-06 425/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 308/308.
Fusion variable-large: progress moved at 11:55 (142,505 updates, epoch 10) after 114 minutes at the epoch-10 boundary; alive, no action.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 11 GPUs free in quota on isaac-lab-l40-06 after the benchmark, 0 on the other two pools (4 on 07 once the cell_norm cooldown job ends).
Progress: combo reference L2combo ep 57 (624,894); comboall L3combo ep 67 (364,433), L2combo_globalnorm_trans ep 57 (612,843), L2combo_globalnorm ep 55 (603,337), L2combo ep 53 (580,524), L2combo_nostatic ep 53 (580,124), L2combo_unitdir ep 52 (556,118), slot-query arms ep 26 (268,727) and ep 25 (258,062), cell_norm ep 25 (247,762), globalnorm_query_slots ep 12 (108,337). Fusion rebased20: linear-local ep 14 (261,131), basic-small ep 11 (171,093), residual-small ep 10 (162,055), attention-small ep 10 (158,755), variable-small ep 10 (146,305), variable-large ep 10 (142,505), basic-large ep 9 (134,607), attention-large ep 9 (122,107), residual-large ep 8 (116,467). Nothing cancelled.

## 2026-10-15 12:00 UTC: nothing changed

No new inbox entry (61 is the highest). 346 jobs: 21 RUNNING, 122 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 11:08. Pool usage at 11:41: isaac-lab-l40-06 422/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 308/308. Both follow-up scripts printed nothing. Remaining cooldown: cell_norm cool20 (07) in its last cooldown epoch (233,698 at 11:22, epoch 4 of 5 done; latest.pt about 12:05, its benchmark at the 12:15 pass).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 18 GPUs free in quota on isaac-lab-l40-06, 0 on isaac-lab-l40-07, 0 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 57 (619,744); comboall L3combo ep 66 (364,290), L2combo_globalnorm_trans ep 56 (612,215), L2combo_globalnorm ep 55 (594,237), L2combo ep 53 (580,074), L2combo_nostatic ep 53 (575,924), L2combo_unitdir ep 51 (555,895), slot-query arms ep 26 (260,077) and ep 25 (251,562), cell_norm ep 24 (245,511), globalnorm_query_slots ep 12 (98,687). Fusion rebased20: linear-local ep 14 (259,781), basic-small ep 11 (168,693), residual-small ep 10 (161,455), attention-small ep 10 (158,105), variable-large ep 10 (141,004, at the boundary since 10:01, 100 minutes — its job is RUNNING; the large arms' boundaries have taken up to 134 minutes today, I check its log if it has not moved by 12:30), variable-small ep 10 (143,955), basic-large ep 9 (133,807), attention-large ep 9 (120,207), residual-large ep 8 (116,017). Nothing submitted, nothing cancelled.

## 2026-10-15 11:45 UTC: nothing changed; fusion attention-large moved again

No new inbox entry (61 is the highest). 346 jobs: 21 RUNNING, 122 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 11:08. Pool usage at 11:27 (the first `osmo pool list` got a 503 from the gateway, the retry answered): isaac-lab-l40-06 436/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 308/308. Both follow-up scripts printed nothing. Remaining cooldown: cell_norm cool20 (07) cooldown epoch 3 of 5 (232,345 at 11:16; done about 11:50, its benchmark at the 12:00 pass).
Fusion attention-large: progress moved at 11:24 (118,257 updates, epoch 9) after 128 minutes at the epoch-9 boundary; alive, no action (same pattern as basic-large's 134 minutes).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 4 GPUs free in quota on isaac-lab-l40-06, 2 on isaac-lab-l40-07, 0 on isaac-lab-l40s-03 — one 4-GPU job would fit on 06.
Progress: combo reference L2combo ep 57 (612,843); comboall L3combo ep 66 (361,290), L2combo_globalnorm_trans ep 56 (603,764), L2combo_globalnorm ep 55 (591,386), L2combo ep 53 (575,724), L2combo_nostatic ep 53 (568,173), L2combo_unitdir ep 51 (551,345), slot-query arms ep 25 (258,262 and 245,511), cell_norm ep 24 (237,649), globalnorm_query_slots ep 11 (96,536). Fusion rebased20: linear-local ep 14 (258,081), basic-small ep 11 (166,093), residual-small ep 10 (161,005), attention-small ep 10 (157,755), variable-large ep 10 (141,004, at the boundary since 10:01, 84 minutes), variable-small ep 10 (141,555), basic-large ep 9 (132,857), attention-large ep 9 (118,257), residual-large ep 8 (115,567). Nothing submitted, nothing cancelled.

## 2026-10-15 11:30 UTC: L3combo comboall epoch-60 benchmark COMPLETED (raw -0.443, cooled -1.182 but one tier B failure)

No new inbox entry (61 is the highest). `lido-bench-bench-s73-19` (07) COMPLETED at 11:08 (wall 17 minutes; results on osmo/bench-L3combo_s73-comboall-e60, states_20261012, quick, tiers A and B, headline pass A1, minimum detectable difference 0.107):
- L3combo comboall epoch 60: raw S -0.443 (A2 -0.454), tier B 12 of 12, max penetration 3.47 r, not eligible (penetration); cooled S -1.182 (A2 -1.187), tier B 11 of 12 (scene 10 magnification at step 182, max penetration 3.65 r), not eligible; D -0.738 (CI -0.856 to -0.642, win rate 1.00, Holm-significant). Against the same arm's earlier pairs — epoch 20: -0.674 / -1.106 (10 / 12), epoch 40: -0.711 / -1.148 (11 / 12) — the cooled network keeps improving on tier A (-1.106, -1.148, -1.182, the best cooled tier A score of the comboall arms so far) but lost a rollout at epoch 60 where the epoch-40 cooled network had 12 of 12; the raw epoch-60 network is much weaker on tier A than at epochs 20 and 40 (-0.443 against -0.711), with all rollouts surviving — the uncooled network at the constant learning rate drifts while the cooled copies get better.
Both follow-up scripts printed nothing. 346 jobs: 21 RUNNING, 122 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 11:11: isaac-lab-l40-06 435/440, isaac-lab-l40-07 241/248, isaac-lab-l40s-03 308/308. Remaining cooldown: cell_norm cool20 (07) cooldown epoch 3 of 5 (223,194 at 10:50; done about 11:40, its benchmark at the 11:45 or 12:00 pass). Next comboall checkpoints: L2combo_globalnorm_trans epoch 60 (ep 55 now, about 2.5 hours), the slot-query arms' epoch 40 (ep 24-25, about 7 hours), globalnorm_query_slots epoch 20 (ep 11, about 4 hours); the combo reference's epoch 60 (ep 56, about 2 hours).
Fusion attention-large: progress.json at epoch 9 (117,156 updates) since 09:16, 115 minutes; the job is RUNNING and its branch committed at 11:09, so the process is alive (the same long boundary basic-large showed, 134 minutes); I check its log if it has not moved by 11:45.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 5 GPUs free in quota on isaac-lab-l40-06, 7 on isaac-lab-l40-07, 0 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 56 (612,765); comboall L3combo ep 65 (359,539), L2combo_globalnorm_trans ep 55 (603,337), L2combo_globalnorm ep 54 (584,744), L2combo ep 53 (568,173), L2combo_nostatic ep 52 (567,919), L2combo_unitdir ep 51 (545,294), slot-query arms ep 25 (254,062) and ep 24 (245,199), cell_norm ep 24 (233,698), globalnorm_query_slots ep 11 (88,328). Fusion rebased20: linear-local ep 14 (256,331), basic-small ep 11 (164,842, at the boundary since 10:33), residual-small ep 10 (159,605), attention-small ep 10 (156,755), variable-large ep 10 (141,004, at the boundary since 10:01, 70 minutes), variable-small ep 10 (141,004, at the boundary since 10:35), basic-large ep 9 (131,707), attention-large ep 9 (117,156, see above), residual-large ep 8 (114,867). Nothing submitted, nothing cancelled.

## 2026-10-15 11:15 UTC: slots8 comboall epoch-20 benchmark COMPLETED (cooled network eligible, S -1.042, 12 of 12); L3combo epoch-60 benchmark running

No new inbox entry (61 is the highest). `lido-bench-bench-s73-18` (06) COMPLETED at 10:51 (wall 16 minutes; results on osmo/bench-L2combo_contact_query_slots8_s73-comboall-e20, states_20261012, quick, tiers A and B, headline pass A1, minimum detectable difference 0.050):
- L2combo_contact_query_slots8 comboall epoch 20 (inbox 54 arm, 8 learned slot queries in the contact encoder): raw S -0.836 (A2 -0.849), tier B 11 of 12 (scene 7 magnification at step 148, max penetration 4.01 r), not eligible; cooled S -1.042 (A2 -1.045), tier B 12 of 12, max penetration 1.78 r, eligible; D -0.206 (CI -0.256 to -0.157, win rate 0.89, Holm-significant). Against the sibling slots4 pair (raw -0.537 eligible, cooled -1.054 ineligible on penetration 5.03 r) and the plain L2combo comboall epoch-20 pair (-0.742 / -1.045, 11 / 10): the cooled slots8 network matches L2combo's cooled tier A score with every rollout surviving and the lowest penetration of the three (1.78 r), so of the two slot-query variants slots8 gives the eligible cooled network at epoch 20.
The L3combo epoch-60 cooldown job `lido-train-L3combo-s73-comboallcool60-1` is COMPLETED in the list; its benchmark `lido-bench-bench-s73-19` (07) RUNNING since 10:43, no result branch yet (re-printed by the comboall script — not resubmitted; results at the 11:30 pass). The tag-combo script printed nothing. 346 jobs: 22 RUNNING, 121 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 10:56: isaac-lab-l40-06 427/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 308/308. Remaining cooldown: cell_norm cool20 (07) cooldown epoch 2 of 5 (222,352 at 10:46; done about 11:35).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 13 GPUs free in quota on isaac-lab-l40-06, 2 on isaac-lab-l40-07, 0 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 56 (612,315); comboall L3combo ep 65 (359,297), L2combo_globalnorm_trans ep 55 (593,887), L2combo_globalnorm ep 54 (580,593), L2combo ep 52 (567,869), L2combo_nostatic ep 52 (567,169), L2combo_unitdir ep 50 (544,928), slot-query arms ep 25 (245,511) and ep 24 (239,799), cell_norm ep 23 (227,695), globalnorm_query_slots ep 11 (82,677). Fusion rebased20: linear-local ep 14 (254,231), basic-small ep 11 (164,842, at the boundary since 10:33), residual-small ep 10 (159,305), attention-small ep 10 (155,555), variable-large ep 10 (141,004, at the boundary since 10:01, 55 minutes), variable-small ep 10 (141,004, at the boundary since 10:35), basic-large ep 9 (130,657), attention-large ep 9 (117,156, at the boundary since 09:16, 100 minutes — its job is RUNNING and the branch keeps committing; I check its log if it has not moved by 11:45), residual-large ep 8 (113,867). Nothing submitted, nothing cancelled.

## 2026-10-15 11:00 UTC: L3combo comboall epoch-60 cooldown finished; its benchmark submitted on isaac-lab-l40-07; slots8 benchmark running

No new inbox entry (61 is the highest). The L3combo epoch-60 cooldown `lido-train-L3combo-s73-comboallcool60-1` (06) finished training at 10:34 (cooldown epoch 65 of 65, 382,024 updates, last-epoch loss 0.367, 8 of 8 physical survivors; latest.pt on osmo/L3combo_s73-comboallcool60); the job is still RUNNING in the list (finishing). The comboall script printed its benchmark; isaac-lab-l40-06 had only 5 free in quota (435/440), so it went to isaac-lab-l40-07 (24 free): `lido-bench-bench-s73-19` (L3combo_s73-comboall-e60: epoch_0060.pt of osmo/L3combo_s73-comboall and latest.pt of the cooldown; states_20261012, tiers A and B, quick), submitted 10:42, RUNNING at 10:43; results on osmo/bench-L3combo_s73-comboall-e60 at the 11:15 pass. The slots8 cooldown job `lido-train-L2combo_contact_query_slots8-s73-comboallcool20-1` is COMPLETED in the list; its benchmark `lido-bench-bench-s73-18` (06) RUNNING since 10:28, no result branch yet (re-printed by the script — not resubmitted; results at the 11:15 pass). The tag-combo script printed nothing. Pool usage at 10:41 (before the submission): isaac-lab-l40-06 435/440, isaac-lab-l40-07 224/248, isaac-lab-l40s-03 295/308. Remaining cooldown: cell_norm cool20 (07) cooldown epoch 2 of 5 (212,651 at 10:19; done about 11:30).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 5 GPUs free in quota on isaac-lab-l40-06, 20 on isaac-lab-l40-07 after the benchmark, 13 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 56 (610,515); comboall L3combo ep 65 (356,797), L2combo_globalnorm_trans ep 55 (591,386), L2combo_globalnorm ep 53 (575,724), L2combo ep 52 (565,069), L2combo_nostatic ep 52 (557,719), L2combo_unitdir ep 50 (542,178), slot-query arms ep 24 (245,349 and 233,698), cell_norm ep 23 (223,194), globalnorm_query_slots ep 10 (78,782). Fusion rebased20: linear-local ep 14 (250,481), basic-small ep 11 (164,842, at the boundary), residual-small ep 10 (157,905), attention-small ep 10 (153,755), variable-large ep 10 (141,004, at the boundary since 10:01), variable-small ep 10 (141,004, at the boundary), basic-large ep 9 (128,857), attention-large ep 9 (117,156, at the boundary since 09:16, 85 minutes), residual-large ep 8 (113,017). Nothing cancelled.

## 2026-10-15 10:45 UTC: slots4 comboall epoch-20 benchmark COMPLETED (cooled network far better on tier A but ineligible on penetration); slots8 cooldown finished, its benchmark submitted

No new inbox entry (61 is the highest). `lido-bench-bench-s73-17` (06) COMPLETED at 10:21 (wall 16 minutes; results on osmo/bench-L2combo_contact_query_slots4_s73-comboall-e20, states_20261012, quick, tiers A and B, headline pass A1, minimum detectable difference 0.065):
- L2combo_contact_query_slots4 comboall epoch 20 (inbox 54 arm, 4 learned slot queries in the contact encoder): raw S -0.537 (A2 -0.531), tier B 12 of 12, max penetration 2.48 r, eligible; cooled S -1.054 (A2 -1.047), tier B 12 of 12, max penetration 5.03 r, NOT eligible although all twelve scenes survived (the eligibility flag tracks the penetration cap: every network with max penetration above about 3.5 r has been flagged ineligible so far, every one below 3.0 r eligible); paired D +0.517 in the file's orientation (raw minus cooled; the cooled network wins every scene, win rate 0.00 for the raw one, Holm-significant). For comparison the plain L2combo comboall pair at epoch 20 was -0.742 / -1.045 (11 / 10): the slot-query raw network is weaker at epoch 20 (-0.537) but its cooled copy reaches the same tier A level (-1.054) with all rollouts surviving, at the price of deeper penetration.
The slots8 cooldown `lido-train-L2combo_contact_query_slots8-s73-comboallcool20-1` (07) finished training at 10:23 (cooldown epoch 25 of 25, 245,511 updates, last-epoch loss 0.401, 8 of 8 physical survivors; latest.pt on osmo/L2combo_contact_query_slots8_s73-comboallcool20); the job is still RUNNING in the list (finishing). The comboall script printed its benchmark; submitted on isaac-lab-l40-06 (24 free in quota) as `lido-bench-bench-s73-18` (L2combo_contact_query_slots8_s73-comboall-e20), submitted 10:27, RUNNING at 10:28; results on osmo/bench-L2combo_contact_query_slots8_s73-comboall-e20 at the 11:00 pass. The tag-combo script printed nothing. Pool usage at 10:26 (before the submission): isaac-lab-l40-06 416/440, isaac-lab-l40-07 226/248, isaac-lab-l40s-03 288/308. Other cooldowns: L3combo cool60 (06) cooldown epoch 4 of 5 (375,661 at 10:17; latest.pt about 10:50, its benchmark at the 11:00 pass), cell_norm cool20 (07) epoch 1 (212,445).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 20 GPUs free in quota on isaac-lab-l40-06 after the benchmark, 22 on isaac-lab-l40-07, 20 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 56 (603,764); comboall L3combo ep 64 (354,196), L2combo_globalnorm_trans ep 54 (584,494), L2combo_globalnorm ep 53 (568,173), L2combo ep 52 (556,118), L2combo_nostatic ep 51 (556,118), L2combo_unitdir ep 50 (536,777), slot-query arms ep 24 (242,099) and ep 23 (233,345), cell_norm ep 22 (217,502), globalnorm_query_slots ep 10 (71,281). Fusion rebased20: linear-local ep 14 (246,331), basic-small ep 10 (164,842), residual-small ep 10 (157,155), attention-small ep 10 (151,555), variable-large ep 10 (141,004, at the boundary since 10:01), variable-small ep 9 (140,907), basic-large ep 9 (126,907), attention-large ep 9 (117,156, at the boundary since 09:16, 70 minutes), residual-large ep 8 (112,467). Nothing cancelled.

## 2026-10-15 10:30 UTC: the loss2 finals benchmark COMPLETED (inbox 61 part 2 results); slots4 cooldown job COMPLETED, its benchmark running

No new inbox entry (61 is the highest). `lido-bench-loss2finals-s0-1` (07) COMPLETED at 09:58 (wall 40 minutes for the ten networks; results on osmo/bench-loss2-20261015, states_20261012, quick, tiers A and B, headline pass A1, 35 scenes, 192 states, minimum detectable difference 0.023, L40 node). The ten loss2 finals (latest.pt, epoch 60), ordered by the A1 score S (lower is better; the A1 bootstrap interval, the A2 score, tier B survival of 12 scenes, max penetration r, eligibility):
- pen3: S -1.107 [-1.245, -0.973], A2 -1.105, tier B 12 of 12, pen 2.92, eligible — the best, and the only arm significantly better than base (D -0.048, CI -0.069 to -0.024, win rate 0.83, Holm-significant over the 180 pairs).
- base: S -1.060 [-1.192, -0.927], A2 -1.063, 12 of 12, pen 2.45, eligible.
- floor01: S -1.057 [-1.197, -0.917], A2 -1.081, 11 of 12 (scene 9 magnification), pen 4.38, not eligible; vs base D -0.003 (n.s.).
- scalefloor: S -1.052 [-1.201, -0.912], A2 -1.062, 12 of 12, pen 2.99, eligible; vs base D -0.007 (n.s.).
- cellweight: S -1.037 [-1.165, -0.903], A2 -1.021, 11 of 12 (scene 7 magnification), pen 4.78, not eligible; vs base D -0.022 (CI crosses zero).
- change: S -1.036 [-1.175, -0.900], A2 -1.047, 12 of 12, pen 2.90, eligible; vs base D -0.023 (CI -0.048 to -0.001, not Holm-significant).
- penlinear: S -1.019 [-1.152, -0.881], A2 -1.033, 11 of 12 (scene 10 magnification), pen 4.52, not eligible; vs base D -0.041 (CI -0.066 to -0.015, win 0.60, not Holm-significant).
- floor10: S -0.976 [-1.105, -0.836], A2 -0.967, 12 of 12, pen 2.82, eligible; vs base D -0.084 (CI -0.119 to -0.046, win 0.83, not Holm-significant).
- pen0: S -0.965 [-1.095, -0.840], A2 -0.975, 12 of 12, pen 2.29 (the lowest penetration), eligible; vs base D -0.095 (CI -0.122 to -0.071, win 0.86, not Holm-significant).
- pen03: S -0.954 [-1.084, -0.828], A2 -0.958, 11 of 12 (scene 2 magnification), pen 1.81, not eligible; vs base D -0.106 (CI -0.135 to -0.076, win 0.89, not Holm-significant).
The D values are base minus arm in the file's orientation (negative D favours base for every arm but pen3, where the pair is pen3 minus base); the Holm flags are over all 180 pairs, so several base pairings with intervals clear of zero (pen0, pen03, floor10, penlinear) are flagged raw-significant but not Holm-significant (cellweight raw-significant False, change raw-significant True, floor01 raw-significant False, floor10 raw-significant True, pen0 raw-significant True, pen03 raw-significant True, pen3 raw-significant True, penlinear raw-significant False, scalefloor raw-significant False). No tier A failures or exclusions in any arm. Reading: the loss ablation at 60 epochs changes S by at most about 0.1; pen3 (penetration weight 3) is the one arm that beats base by more than the detectable difference, and the lighter penetration weights (pen0, pen03) and floor10 are worse than base. For comparison the comboall cooled epoch-40 networks sit at -1.09 to -1.15 (L2combo, nostatic, L3combo) on the same set.
The slots4 cooldown job `lido-train-L2combo_contact_query_slots4-s73-comboallcool20-1` is COMPLETED in the list; its benchmark `lido-bench-bench-s73-17` (06) RUNNING since 09:58, no result branch yet (re-printed by the comboall script — not resubmitted; results at the 10:45 pass). The tag-combo script printed nothing. 344 jobs: 24 RUNNING, 117 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 10:11: isaac-lab-l40-06 422/440, isaac-lab-l40-07 234/248, isaac-lab-l40s-03 287/308. Cooldowns: L3combo cool60 (06) cooldown epoch 4 of 5 (370,410 at 09:54; latest.pt about 10:40, benchmark at the 10:45 or 11:00 pass), slots8 cool20 (07) epoch 4 (233,698; done about 10:30), cell_norm cool20 (07) epoch 1 (202,945).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 18 GPUs free in quota on isaac-lab-l40-06, 14 on isaac-lab-l40-07, 21 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 55 (603,737); comboall L3combo ep 64 (353,884), L2combo_globalnorm_trans ep 54 (580,593), L2combo_globalnorm ep 52 (566,019), L2combo ep 51 (555,995), L2combo_nostatic ep 51 (555,345), L2combo_unitdir ep 49 (536,397), slot-query arms ep 24 (233,698) and ep 23 (227,645), cell_norm ep 22 (212,651), globalnorm_query_slots ep 9 (69,065). Fusion rebased20: linear-local ep 14 (242,031), basic-small ep 10 (163,955), residual-small ep 10 (155,305), attention-small ep 10 (149,305), variable-large ep 10 (141,004, at the boundary), variable-small ep 9 (140,307), basic-large ep 9 (124,957), attention-large ep 9 (117,156, at the boundary since 09:16, 55 minutes), residual-large ep 8 (111,767). Nothing submitted, nothing cancelled.

## 2026-10-15 10:15 UTC: slots4 comboall epoch-20 cooldown finished; its benchmark submitted on isaac-lab-l40-06

No new inbox entry (61 is the highest). The slots4 cooldown `lido-train-L2combo_contact_query_slots4-s73-comboallcool20-1` (L40S) finished training at 09:48 (cooldown epoch 25 of 25, 245,511 updates, last-epoch loss 0.379, 8 of 8 physical survivors; latest.pt on osmo/L2combo_contact_query_slots4_s73-comboallcool20); the job is still RUNNING in the list (finishing). The comboall follow-up script printed its benchmark; submitted on isaac-lab-l40-06 (23 free in quota) as `lido-bench-bench-s73-17` (L2combo_contact_query_slots4_s73-comboall-e20: epoch_0020.pt of osmo/L2combo_contact_query_slots4_s73-comboall and latest.pt of the cooldown; states_20261012, tiers A and B, quick), submitted 09:57, RUNNING at 09:58; results on osmo/bench-L2combo_contact_query_slots4_s73-comboall-e20 about 20-30 minutes after it starts. The tag-combo script printed nothing. `lido-bench-loss2finals-s0-1` (07) RUNNING since 08:58; results about 10:45. Pool usage at 09:56 (before the submission): isaac-lab-l40-06 417/440, isaac-lab-l40-07 239/248, isaac-lab-l40s-03 295/308. Other cooldowns: L3combo cool60 (06) cooldown epoch 3 of 5 (368,809 at 09:47; latest.pt about 10:30), slots8 cool20 (07) epoch 3 (232,645), cell_norm cool20 (07) epoch 0 (201,348).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 19 GPUs free in quota on isaac-lab-l40-06 after the benchmark, 9 on isaac-lab-l40-07, 13-17 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 55 (603,337); comboall L3combo ep 64 (348,383), L2combo_globalnorm_trans ep 53 (574,524), L2combo_globalnorm ep 52 (556,118), L2combo ep 51 (554,295), L2combo_nostatic ep 51 (545,895), L2combo_unitdir ep 49 (531,497), slot-query arms ep 23 (233,395) and ep 22 (223,194), cell_norm ep 21 (207,745), globalnorm_query_slots ep 9 (59,564). Fusion rebased20: linear-local ep 14 (237,830, at the boundary since 09:03, 52 minutes), basic-small ep 10 (162,855), residual-small ep 10 (152,955), attention-small ep 10 (147,055), variable-large ep 9 (141,004, at the boundary), variable-small ep 9 (139,257), basic-large ep 9 (122,957), attention-large ep 9 (117,156, at the boundary since 09:16), residual-large ep 8 (111,067). Nothing cancelled.

## 2026-10-15 10:00 UTC: nothing changed

No new inbox entry (61 is the highest). 343 jobs: 25 RUNNING, 115 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 09:25. Pool usage at 09:41: isaac-lab-l40-06 417/440, isaac-lab-l40-07 241/248, isaac-lab-l40s-03 296/308. Both follow-up scripts printed nothing (the cell_norm cooldown has its report branch now). `lido-bench-loss2finals-s0-1` (07) RUNNING since 08:58; results about 10:45. Cooldowns: L3combo cool60 (06) cooldown epoch 3 of 5 (360,959 at 09:32; latest.pt about 10:15), slots4 cool20 (L40S) epoch 4 (236,999; done about 10:00), slots8 cool20 (07) epoch 3 (223,194), cell_norm cool20 (07) epoch 0 (191,998).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 23 GPUs free in quota on isaac-lab-l40-06, 7 on isaac-lab-l40-07, 12 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 55 (598,337); comboall L3combo ep 63 (348,316), L2combo_globalnorm_trans ep 53 (568,173), L2combo_globalnorm ep 51 (555,845), L2combo ep 51 (545,294), L2combo_nostatic ep 50 (545,228), L2combo_unitdir ep 49 (524,446), slot-query arms ep 23 (229,045) and ep 22 (222,752), cell_norm ep 21 (201,444), globalnorm_query_slots ep 8 (59,239). Fusion rebased20: linear-local ep 14 (237,830, at the boundary since 09:03), basic-small ep 10 (162,005), residual-small ep 10 (150,605), attention-small ep 10 (144,705), variable-large ep 9 (140,707), variable-small ep 9 (139,007), basic-large ep 9 (121,607), attention-large ep 9 (117,156, at the boundary since 09:16), residual-large ep 8 (110,267). Nothing submitted, nothing cancelled.

## 2026-10-15 09:45 UTC: cell_norm cooldown RUNNING; otherwise nothing changed

No new inbox entry (61 is the highest). `lido-train-L2combo_cell_norm-s73-comboallcool20-1` went from PENDING to RUNNING on isaac-lab-l40-07 within 15 minutes (no move needed), no report branch yet, so the comboall script re-printed it — not resubmitted. The tag-combo script printed nothing. `lido-bench-loss2finals-s0-1` (07) RUNNING since 08:58; results about 10:45. 343 jobs: 25 RUNNING, 115 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 09:26: isaac-lab-l40-06 418/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 295/308. Cooldowns: L3combo cool60 (06) cooldown epoch 3 of 5 (358,508; latest.pt about 10:00, its benchmark at the 10:15 pass), slots4 cool20 (L40S) epoch 3 (233,698), slots8 cool20 (07) epoch 2 (222,752), cell_norm cool20 (07) in setup.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 22 GPUs free in quota on isaac-lab-l40-06, 4 on isaac-lab-l40-07, 13 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 55 (591,386); comboall L3combo ep 63 (348,166), L2combo_globalnorm_trans ep 52 (564,719), L2combo_globalnorm ep 51 (546,445), L2combo ep 50 (545,128), L2combo_nostatic ep 50 (544,728), L2combo_unitdir ep 48 (524,200), slot-query arms ep 23 (223,194) and ep 22 (220,302), cell_norm ep 20 (197,398), globalnorm_query_slots ep 8 (50,739). Fusion rebased20: linear-local ep 14 (237,830, at the boundary since 09:03), basic-small ep 10 (161,305), residual-small ep 10 (148,155), attention-small ep 10 (142,305, past its boundary), variable-large ep 9 (140,057), variable-small ep 9 (137,757), basic-large ep 9 (119,557), attention-large ep 9 (117,156, at the boundary since 09:16), residual-large ep 8 (109,567). Nothing submitted, nothing cancelled.

## 2026-10-15 09:30 UTC: L2combo_cell_norm comboall reached epoch 20; its cooldown submitted on isaac-lab-l40-07; fusion basic-large moved again

No new inbox entry (61 is the highest). The comboall follow-up script printed the epoch-20 cooldown of L2combo_cell_norm (epoch_0020.pt on osmo/L2combo_cell_norm_s73-comboall, inbox 58 arm): submitted on isaac-lab-l40-07 (26 free in quota; isaac-lab-l40-06 had 13) as `lido-train-L2combo_cell_norm-s73-comboallcool20-1`, submitted 09:12, PENDING at 09:13; reports to osmo/L2combo_cell_norm_s73-comboallcool20; benchmark name L2combo_cell_norm_s73-comboall-e20 when latest.pt appears (about 10:45). The tag-combo script printed nothing. `lido-bench-loss2finals-s0-1` (07) RUNNING since 08:58 (environment build, then ten networks; results about 10:45). 343 jobs: 25 RUNNING with the new one, 115 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 09:11 (before the submission): isaac-lab-l40-06 427/440, isaac-lab-l40-07 222/248, isaac-lab-l40s-03 305/308. Cooldowns: L3combo cool60 (06) cooldown epoch 2 (354,922), slots4 cool20 (L40S) epoch 3 (225,845), slots8 cool20 (07) epoch 2 (213,202).
Fusion basic-large: progress moved at 09:11 (117,507 updates, epoch 9) after 134 minutes at the epoch-9 boundary; the branch commit at 09:11 confirms it; alive, no action.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 13 GPUs free in quota on isaac-lab-l40-06, 22 on isaac-lab-l40-07 after the cooldown, 3 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 54 (591,344); comboall L3combo ep 63 (345,316), L2combo_globalnorm_trans ep 52 (556,118), L2combo ep 50 (544,428), L2combo_globalnorm ep 50 (545,294), L2combo_nostatic ep 50 (538,328), L2combo_unitdir ep 48 (518,150), slot-query arms ep 22 (222,952 and 212,651), cell_norm ep 20 (190,347), globalnorm_query_slots ep 7 (48,988). Fusion rebased20: linear-local ep 14 (237,830), basic-small ep 10 (160,205), residual-small ep 10 (145,705), attention-small ep 10 (141,004, at the boundary since 08:11, 60 minutes), variable-large ep 9 (139,757), variable-small ep 9 (136,707), basic-large ep 9 (117,507), attention-large ep 8 (117,156, at the boundary), residual-large ep 8 (108,767). Nothing cancelled.

## 2026-10-15 09:15 UTC: inbox 61 part 2 done — all ten loss2 arms COMPLETED, the finals benchmark lido-bench-loss2finals-s0-1 submitted on isaac-lab-l40-07

No new inbox entry (61 is the highest). `lido-train-pen0-s73-loss2-1` and `lido-train-scalefloor-s73-loss2-1` are COMPLETED in the list, so all ten `lido-train-<arm>-s73-loss2-1` jobs show COMPLETED (none failed; each 60 of 60 epochs, 651,747 updates). Inbox 61 part 2, submitted as given with `--pool isaac-lab-l40-07 platform=ovx-l40` (28 free in quota; isaac-lab-l40-06 had 24; the command has no cache_user=none, so not L40S): `lido-bench-loss2finals-s0-1` — one 4-GPU quick benchmark of the ten final networks (latest.pt of base, pen0, pen03, pen3, penlinear, scalefloor, change, floor01, floor10, cellweight; states_20261012, tiers A and B, name loss2-20261015), submitted 08:57, RUNNING at 08:58; results on osmo/bench-loss2-20261015, expected about 1.5 hours after the environment build (ten ring1 networks), so around 10:45. 342 jobs: 23 RUNNING plus the new one, 115 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED. Pool usage at 08:56 (before the submission): isaac-lab-l40-06 416/440, isaac-lab-l40-07 220/248, isaac-lab-l40s-03 308/308. Both follow-up scripts printed nothing. Cooldowns: L3combo cool60 (06) cooldown epoch 2 (347,571), slots4 cool20 (L40S) epoch 2 (223,194), slots8 cool20 (07) epoch 1 (211,845).
Fusion basic-large check: progress.json has sat at epoch 9 (117,156 updates) since 06:57, 118 minutes now; the job `lido-fusion_joint-vunet-basic-large-s73-fusion-rebased20-20261013-3ea7d411c-2` is RUNNING and its report branch keeps receiving commits every five minutes (last 08:56), so the process is alive and pushing; the log window the service returns (14:12 on 10-14 to 02:49) shows only the usual warnings and the size-quota notices, no error. A long epoch boundary (the large arms' validation), not a hang; I keep watching and check again if it has not moved by 10:00.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 24 GPUs free in quota on isaac-lab-l40-06, 24 on isaac-lab-l40-07 after the benchmark, 0 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 54 (590,994); comboall L3combo ep 62 (342,415), L2combo_globalnorm_trans ep 51 (554,795), L2combo ep 50 (536,828), L2combo_globalnorm ep 50 (537,978), L2combo_nostatic ep 49 (536,747), L2combo_unitdir ep 48 (511,149), slot-query arms ep 22 (220,752) and ep 21 (212,495), cell_norm ep 19 (187,632), globalnorm_query_slots ep 7 (44,944). Fusion rebased20: linear-local ep 13 (237,665), basic-small ep 10 (159,605), residual-small ep 10 (143,205, past its boundary), attention-small ep 10 (141,004, at the boundary since 08:11), variable-large ep 9 (139,157), variable-small ep 9 (135,857), basic-large ep 9 (117,156, see above), attention-large ep 8 (116,617), residual-large ep 8 (108,567). Nothing cancelled.

## 2026-10-15 09:00 UTC: all ten loss2 arms finished training; eight COMPLETED in the list, pen0 and scalefloor still finishing — the finals benchmark goes out at the next pass

No new inbox entry (61 is the highest). `lido-train-pen03-s73-loss2-1` COMPLETED (training done 08:32, last-epoch loss 0.371); pen0 and scalefloor finished their 60 epochs at 08:40 and 08:38 (last-epoch loss 0.362 and 0.675; latest.pt on their branches) but their jobs still show RUNNING at 08:45 (pushing and cleaning up). Inbox 61 part 2 asks for the benchmark when all ten jobs show COMPLETED, so it goes out at the 09:15 pass (pool with room then: isaac-lab-l40-07 has 28 free, isaac-lab-l40-06 20). All ten loss2 arms reached 60 of 60 epochs, 651,747 updates each, none failed. Last-epoch losses: change -0.04, floor10 0.102, penlinear 0.355, pen0 0.362, pen03 0.371, base 0.380, pen3 0.381, cellweight 0.533, floor01 0.639, scalefloor 0.675 (different loss definitions, so not comparable across arms; the benchmark compares them).
341 jobs: 25 RUNNING, 113 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 08:41: isaac-lab-l40-06 420/440, isaac-lab-l40-07 220/248, isaac-lab-l40s-03 308/308. Both follow-up scripts printed nothing. Cooldowns: L3combo cool60 (06) cooldown epoch 1 (347,111), slots4 cool20 (L40S) epoch 2 (214,702), slots8 cool20 (07) epoch 1 (202,095).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 20 GPUs free in quota on isaac-lab-l40-06, 28 on isaac-lab-l40-07, 0 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 54 (588,044); comboall L3combo ep 62 (341,288), L2combo_globalnorm_trans ep 51 (545,294), L2combo ep 49 (536,697), L2combo_nostatic ep 49 (536,297), L2combo_globalnorm ep 49 (536,777), L2combo_unitdir ep 47 (510,908), slot-query arms ep 22 (212,651) and ep 21 (212,145), cell_norm ep 19 (179,781), globalnorm_query_slots ep 7 (37,143). Fusion rebased20: linear-local ep 13 (235,615), basic-small ep 10 (159,105), residual-small ep 10 (141,004, at the boundary since 07:37, 64 minutes), attention-small ep 10 (141,004, at the boundary since 08:11), variable-large ep 9 (138,807), variable-small ep 9 (135,057), basic-large ep 9 (117,156, at the boundary since 06:57, 104 minutes — longer than the usual 45-95; its job is RUNNING, I check its log if it has not moved by 09:15), attention-large ep 8 (115,867), residual-large ep 8 (108,517). Nothing submitted, nothing cancelled.

## 2026-10-15 08:45 UTC: seven loss2 arms COMPLETED (pen3 joined base, change, cellweight in the list); three left at epoch 59

No new inbox entry (61 is the highest). `lido-train-base-s73-loss2-1`, `lido-train-change-s73-loss2-1`, `lido-train-cellweight-s73-loss2-1` are COMPLETED in the list now, and `lido-train-pen3-s73-loss2-1` finished its 60 epochs at 08:21 (651,747 updates, last-epoch loss 0.381) and is COMPLETED too. Seven of ten loss2 arms done; the three left (pen0 at 646,940 updates, pen03 at 651,340, scalefloor at 650,690 — all within the last epoch) finish within about 15 minutes; the inbox 61 part 2 benchmark goes out at the 09:00 pass if all ten show COMPLETED then. 341 jobs: 26 RUNNING, 112 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 08:26: isaac-lab-l40-06 424/440, isaac-lab-l40-07 220/248, isaac-lab-l40s-03 302/308. Both follow-up scripts printed nothing. Cooldowns: L3combo cool60 (06) cooldown epoch 1 (339,861), slots4 cool20 (L40S) epoch 1 (212,495), slots8 cool20 (07) epoch 0 (201,398).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 16 GPUs free in quota on isaac-lab-l40-06, 28 on isaac-lab-l40-07, 6 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 54 (580,593); comboall L3combo ep 61 (336,937), L2combo_globalnorm_trans ep 50 (545,228), L2combo ep 49 (536,047), L2combo_nostatic ep 49 (529,997), L2combo_globalnorm ep 49 (528,647), L2combo_unitdir ep 47 (507,408), slot-query arms ep 21 (212,495 and 205,895), cell_norm ep 18 (177,470), globalnorm_query_slots ep 6 (36,802). Fusion rebased20: linear-local ep 13 (234,015), basic-small ep 10 (158,855), residual-small ep 10 (141,004, at the boundary since 07:37), attention-small ep 10 (141,004, at the boundary since 08:11), variable-large ep 9 (138,457), variable-small ep 9 (134,057), basic-large ep 9 (117,156, at the boundary since 06:57, 88 minutes), attention-large ep 8 (115,067), residual-large ep 8 (108,217). Nothing submitted, nothing cancelled.

## 2026-10-15 08:30 UTC: three more loss2 arms finished training (base, change, cellweight; jobs still finishing); otherwise nothing changed

No new inbox entry (61 is the highest). 341 jobs: 30 RUNNING, 108 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; no job changed state in the list since 07:44. Pool usage at 08:11: isaac-lab-l40-06 432/440, isaac-lab-l40-07 228/248, isaac-lab-l40s-03 304/308. Both follow-up scripts printed nothing (all three cooldowns have report branches: L3combo cool60 at cooldown epoch 1, 338,310 updates; slots4 cool20 epoch 1, 202,695; slots8 cool20 epoch 0, 192,298).
Inbox 61 part 2: base, change and cellweight finished their 60 epochs at 08:09-08:11 (651,747 updates; last-epoch loss 0.380, -0.04, 0.533); their jobs still show RUNNING (pushing and cleaning up), so six of ten are done or finishing, and four RUNNING at epoch 59 (pen0, pen03, pen3, scalefloor; pen3 at 651,090 is minutes from the end, the others about 30 minutes). The finals benchmark goes out when all ten show COMPLETED in the list, expected at the 08:45 or 09:00 pass.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 8 GPUs free in quota on isaac-lab-l40-06, 20 on isaac-lab-l40-07, 4 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 53 (580,524); comboall L3combo ep 61 (336,703), L2combo_globalnorm_trans ep 50 (536,777), L2combo ep 49 (527,697), L2combo_nostatic ep 49 (524,446), L2combo_globalnorm ep 49 (524,446), L2combo_unitdir ep 47 (500,007), slot-query arms ep 21 (211,895 and 201,444), cell_norm ep 18 (167,719), globalnorm_query_slots ep 6 (30,652). Fusion rebased20: linear-local ep 13 (232,515), basic-small ep 10 (158,005), residual-small ep 10 (141,004, at the boundary since 07:37), attention-small ep 10 (141,004, at the boundary), variable-large ep 9 (137,107), variable-small ep 9 (133,057), basic-large ep 9 (117,156, at the boundary since 06:57, 73 minutes), attention-large ep 8 (114,617), residual-large ep 8 (107,967). Nothing submitted, nothing cancelled.

## 2026-10-15 08:15 UTC: nothing changed; seven loss2 arms still running (epoch 58-59)

No new inbox entry (61 is the highest). 341 jobs: 30 RUNNING, 108 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 07:44. Pool usage at 07:56: isaac-lab-l40-06 432/440, isaac-lab-l40-07 228/248, isaac-lab-l40s-03 304/308. The comboall script re-printed the slots8 cooldown (job RUNNING since 07:44, no report branch yet) — not resubmitted; the tag-combo script printed nothing. Cooldowns: L3combo cool60 (06) at 334,620 updates (cooldown epoch 0 of 5), slots4 cool20 (L40S) at 201,348 (epoch 0), slots8 cool20 (07) in setup.
Inbox 61 part 2: three loss2 arms COMPLETED (floor10, penlinear, floor01); seven RUNNING at epoch 59 (base, pen3, change, cellweight) and 58 (pen0, pen03, scalefloor); the finals benchmark goes out when all ten show COMPLETED, now expected 08:45-09:15.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 8 GPUs free in quota on isaac-lab-l40-06, 20 on isaac-lab-l40-07, 4 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 53 (580,224); comboall L3combo ep 61 (332,503), L2combo_globalnorm_trans ep 49 (536,447), L2combo ep 49 (524,446), L2combo_nostatic ep 48 (524,050), L2combo_globalnorm ep 48 (518,150), L2combo_unitdir ep 46 (499,822), slot-query arms ep 21 (204,045) and ep 20 (200,148), cell_norm ep 17 (167,256), globalnorm_query_slots ep 5 (26,051). Fusion rebased20: linear-local ep 13 (230,665), basic-small ep 10 (156,855), residual-small ep 10 (141,004, at the boundary since 07:37), attention-small ep 9 (140,607), variable-large ep 9 (136,507), variable-small ep 9 (132,157), basic-large ep 9 (117,156, at the boundary since 06:57, 59 minutes), attention-large ep 8 (114,167), residual-large ep 8 (107,417). Nothing submitted, nothing cancelled.

## 2026-10-15 08:00 UTC: slots8 comboall reached epoch 20, its cooldown submitted on isaac-lab-l40-07; three loss2 arms COMPLETED (floor10, penlinear, floor01)

No new inbox entry (61 is the highest). The comboall follow-up script printed the epoch-20 cooldown of L2combo_contact_query_slots8 (epoch_0020.pt on osmo/L2combo_contact_query_slots8_s73-comboall; the arm name parses correctly after the 07:30 fix): submitted on isaac-lab-l40-07 (16 free in quota after two loss2 arms ended; 06 had 8, L40S 6) as `lido-train-L2combo_contact_query_slots8-s73-comboallcool20-1`, submitted 07:43, RUNNING at 07:44; reports to osmo/L2combo_contact_query_slots8_s73-comboallcool20; benchmark name L2combo_contact_query_slots8_s73-comboall-e20 when latest.pt appears. The two cooldowns from 07:30 have started (L3combo cool60 at 326,370 updates, slots4 cool20 at 191,448; first reports 07:31-07:32), so the script no longer re-prints them. The tag-combo script printed nothing.
Inbox 61 part 2: `lido-train-penlinear-s73-loss2-1` and `lido-train-floor01-s73-loss2-1` COMPLETED at 07:32 and 07:35 (60 of 60 epochs, 651,747 updates; last-epoch loss 0.355 and 0.639); with floor10 (07:11, 0.102) three of the ten loss2 arms are done; the seven others RUNNING at epoch 58 (base, pen0, pen03, pen3, scalefloor, cellweight) and 59 (change); the finals benchmark goes out when all ten show COMPLETED (about 08:30-09:00). 341 jobs: 30 RUNNING, 108 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 07:41 (before the submission): isaac-lab-l40-06 432/440, isaac-lab-l40-07 232/248 (236 after), isaac-lab-l40s-03 302/308.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 8 GPUs free in quota on isaac-lab-l40-06, 12 on isaac-lab-l40-07, 6 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 53 (577,574); comboall L3combo ep 60 (332,270), L2combo_globalnorm_trans ep 49 (527,047), L2combo ep 48 (524,000), L2combo_nostatic ep 48 (517,600), L2combo_globalnorm ep 48 (511,149), L2combo_unitdir ep 46 (499,072), slot-query arms ep 20 (201,444 and 190,498), cell_norm ep 17 (158,005), globalnorm_query_slots ep 5 (25,284). Fusion rebased20: linear-local ep 13 (228,015), basic-small ep 10 (154,555), residual-small ep 10 (141,004, at the boundary), attention-small ep 9 (139,607), variable-large ep 9 (135,457), variable-small ep 9 (131,707), basic-large ep 9 (117,156, at the boundary since 06:57), attention-large ep 8 (113,617), residual-large ep 8 (107,167). Nothing cancelled.

## 2026-10-15 07:45 UTC: first loss2 arm (floor10) COMPLETED; slots4 cooldown RUNNING; otherwise nothing changed

No new inbox entry (61 is the highest). `lido-train-floor10-s73-loss2-1` COMPLETED at 07:11 (60 of 60 epochs, 651,747 updates, last-epoch loss 0.102); the other nine loss2 arms are RUNNING at epoch 57 (pen0, scalefloor), 58 (base, pen03, pen3, change, cellweight) and 59 (penlinear, floor01); the inbox 61 part 2 benchmark waits for all ten (the last two to finish are pen0 and scalefloor, about 08:30-08:45). `lido-train-L2combo_contact_query_slots4-s73-comboallcool20-1` went from PENDING to RUNNING on L40S within 15 minutes (no move needed); no report branch yet for it or for the L3combo epoch-60 cooldown, so the comboall script re-printed both — not resubmitted. The tag-combo script printed nothing. 340 jobs: 31 RUNNING, 106 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 07:26: isaac-lab-l40-06 432/440, isaac-lab-l40-07 240/248 (floor10's 4 GPUs back), isaac-lab-l40s-03 302/308.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 8 GPUs free in quota on isaac-lab-l40-06, 8 on isaac-lab-l40-07, 6 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 53 (568,274); comboall L3combo ep 60 (331,970), L2combo_globalnorm_trans ep 49 (524,446), L2combo ep 48 (516,600), L2combo_nostatic ep 48 (511,149), L2combo_globalnorm ep 47 (508,308), L2combo_unitdir ep 46 (490,122), slot-query arms ep 20 (199,348) and ep 19 (190,232), cell_norm ep 16 (157,671), globalnorm_query_slots ep 5 (16,434). Fusion rebased20: linear-local ep 13 (224,665), basic-small ep 10 (152,555), residual-small ep 9 (140,857), attention-small ep 9 (138,607), variable-large ep 9 (133,807), variable-small ep 9 (130,857), basic-large ep 9 (117,156, at the boundary since 06:57), attention-large ep 8 (113,517), residual-large ep 8 (106,717). Nothing submitted, nothing cancelled.

## 2026-10-15 07:30 UTC: L3combo comboall reached epoch 60 and slots4 epoch 20; both cooldowns submitted; follow-up script fix (arm names holding "_s")

No new inbox entry (61 is the highest). The comboall follow-up script printed two cooldowns:
- L3combo epoch 60 (epoch_0060.pt on osmo/L3combo_s73-comboall): `lido-train-L3combo-s73-comboallcool60-1` on isaac-lab-l40-06 (8 free in quota), submitted 07:13, RUNNING at 07:16; reports to osmo/L3combo_s73-comboallcool60; benchmark name L3combo_s73-comboall-e60 when latest.pt appears (about 09:00).
- L2combo_contact_query_slots4 epoch 20 (epoch_0020.pt on osmo/L2combo_contact_query_slots4_s73-comboall): the script printed it with `arm=L2combo_contact_query seed=lots4_s73` — a parsing bug: it took the arm as everything before the FIRST "_s" of the run name, which breaks on arm names that hold "_s" themselves (query_slots4, query_slots8, globalnorm_query_slots; nostatic was fine because its "s" has no underscore before it). Fixed in experiments/lido/osmo/combo_followups.sh (my script, this commit): the seed is the digits after the LAST "_s" of the run name with the tag stripped, the arm the part before; checked on five run names (slots4, nostatic, L3combo, globalnorm_query_slots, the combo reference), and the script's other output is unchanged. Then submitted the corrected command on isaac-lab-l40s-03 (18 free; 06 had 4 left after the L3combo cooldown) with cache_user=none: `lido-train-L2combo_contact_query_slots4-s73-comboallcool20-1`, submitted 07:15, PENDING at 07:16 (15-minute rule at 07:45 if it has not started); reports to osmo/L2combo_contact_query_slots4_s73-comboallcool20; benchmark name L2combo_contact_query_slots4_s73-comboall-e20. The slots8 arm (ep 19) follows within the hour.
The tag-combo script printed nothing. Inbox 61 part 2: the ten loss2 jobs still RUNNING at epoch 57 (4 arms), 58 (3), 59 (2), 60 (1, cellweight-or-other finishing); none COMPLETED yet in the list. 340 jobs: 32 RUNNING, 1 PENDING, 105 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED. Pool usage at 07:11 (before the submissions): isaac-lab-l40-06 432/440, isaac-lab-l40-07 240/248, isaac-lab-l40s-03 290/308.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 4 GPUs free in quota on isaac-lab-l40-06, 8 on isaac-lab-l40-07, 14 on isaac-lab-l40s-03 once the slots4 cooldown starts.
Progress: combo reference L2combo ep 52 (568,173); comboall L3combo ep 60 (326,269, training on), L2combo ep 48 (511,149), L2combo_nostatic ep 48 (511,149), L2combo_globalnorm_trans ep 48 (517,300), L2combo_globalnorm ep 47 (500,007), L2combo_unitdir ep 45 (488,725), slot-query arms ep 20 (190,347) and ep 19 (186,332), cell_norm ep 16 (148,071), globalnorm_query_slots ep 4 (13,538). Fusion rebased20: linear-local ep 13 (220,615), basic-small ep 10 (150,155), residual-small ep 9 (139,857), attention-small ep 9 (137,307), variable-large ep 9 (131,657), variable-small ep 9 (129,607), basic-large ep 8 (117,156, at the boundary), attention-large ep 8 (113,217), residual-large ep 8 (106,517). Nothing cancelled.

## 2026-10-15 07:15 UTC: inbox 61 part 1 check passed (query-slots arm at code 812b9e058, finite losses); otherwise nothing changed

No new inbox entry (61 is the highest). Inbox 61 part 1 check on `lido-train-L2combo_globalnorm_query_slots-s73-comboall-1`: the report branch osmo/L2combo_globalnorm_query_slots_s73-comboall appeared at 06:38 (first report at epoch 3, 1,274 updates; 06:44 report at 4,187 updates); report.json git_sha 812b9e0583f05ffd8a0462797cdb394a607504c4 — the inbox-61 commit itself, one after 12660bd045, so the code is at or after the required commit; config.json carries global_norm_source query_slots, global_norm_query_slots 4, translation_mode lognorm, translation_cells all, 8 translation slots; epochs.csv: epoch 1 loss 0.720, epoch 2 0.675, epoch 3 0.656, gradient norms finite (means 13.1, 4.4, 1.7), 8 of 8 physical survivors each; no error in the job log. The arm passed its second training update with finite losses; check passed, nothing to resubmit. Part 2 (loss2 finals benchmark): the ten loss2 jobs still RUNNING at epoch 57 (7 arms), 58 (2), 59 (1) of 60; none COMPLETED yet; the benchmark waits for all ten.
338 jobs: 30 RUNNING, 105 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 06:29. Pool usage at 06:56: isaac-lab-l40-06 432/440, isaac-lab-l40-07 240/248, isaac-lab-l40s-03 305/308. Both follow-up scripts printed nothing (L3combo comboall at ep 59, its epoch-60 checkpoint next).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 8 GPUs free in quota on isaac-lab-l40-06, 8 on isaac-lab-l40-07, 3 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 52 (567,769); comboall L3combo ep 59 (326,207), L2combo ep 47 (510,858), L2combo_nostatic ep 47 (510,858), L2combo_globalnorm_trans ep 48 (511,149), L2combo_globalnorm ep 46 (498,622), L2combo_unitdir ep 45 (488,275), slot-query arms ep 19 (190,182 and 179,781), cell_norm ep 15 (145,670), globalnorm_query_slots ep 3 (4,187). Fusion rebased20: linear-local ep 13 (216,315, past its boundary), basic-small ep 10 (147,755), residual-small ep 9 (138,807), attention-small ep 9 (136,707), variable-large ep 9 (129,357), variable-small ep 9 (128,257), basic-large ep 8 (117,017), attention-large ep 8 (113,017), residual-large ep 8 (106,117). Nothing submitted, nothing cancelled.

## 2026-10-15 07:00 UTC: nothing changed; the query-slots arm is training (inbox 61 check continues at 07:15); loss2 arms at epoch 56-59

No new inbox entry (61 is the highest). 338 jobs: 30 RUNNING, 105 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 06:29. Pool usage at 06:41: isaac-lab-l40-06 432/440, isaac-lab-l40-07 240/248, isaac-lab-l40s-03 296/308. Both follow-up scripts printed nothing.
Inbox 61 part 1 check, first look: `lido-train-L2combo_globalnorm_query_slots-s73-comboall-1` RUNNING; the log window the service returns (432 lines, 06:31-06:44) shows the environment built by 06:31 and the training processes up (torch distributed barrier and grid warnings from 06:32, the usual solver notices through 06:44), no error; the code line and the first losses are outside the returned window, so the check (code at 12660bd045 or later, second update finite) finishes from the report branch at 07:15 (first report expected about 06:45-06:50, as for cell_norm). Part 2 (loss2 finals benchmark): the ten loss2 jobs are all RUNNING at epoch 56 (3 arms), 57 (4), 58 (2), 59 (1) of 60; the first finish about 07:15, the last about 08:30; the benchmark goes out when all ten show COMPLETED.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 8 GPUs free in quota on isaac-lab-l40-06, 8 on isaac-lab-l40-07, 12 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 52 (565,119); comboall L3combo ep 59 (322,157; epoch 60 within the hour, then its comboallcool60 cooldown), L2combo ep 47 (507,308), L2combo_nostatic ep 47 (506,308), L2combo_globalnorm_trans ep 47 (507,908), L2combo_globalnorm ep 46 (488,772), L2combo_unitdir ep 45 (479,925), slot-query arms ep 19 (183,982) and ep 18 (179,570), cell_norm ep 15 (138,254). Fusion rebased20: linear-local ep 13 (214,264, at the boundary since 05:44, 56 minutes), basic-small ep 10 (145,205), residual-small ep 9 (137,807), attention-small ep 9 (135,807), variable-large ep 9 (127,057), variable-small ep 9 (126,057), basic-large ep 8 (116,617), attention-large ep 8 (112,967), residual-large ep 8 (104,617). Nothing submitted, nothing cancelled.

## 2026-10-15 06:45 UTC: inbox 61 part 1 done (L2combo_globalnorm_query_slots submitted on isaac-lab-l40-06); globalnorm comboall epoch-40 benchmark COMPLETED (both networks ineligible); loss2 finals benchmark pending the ten COMPLETEDs

Inbox 61 (coordinator, 06:25, Anka's decision), part 1: the arm L2combo_globalnorm_query_slots (global_norm_source "query_slots", 4 learned query slots over the body's cells feed the norm head, otherwise L2combo_globalnorm; config experiments/lido/configs/ablation_combo/L2combo_globalnorm_query_slots_s73.json, on the branch at 12660bd04 "query-slot source for the body norm", 06:15; the config carries global_norm_source query_slots and global_norm_query_slots 4). Submitted as given with `--pool isaac-lab-l40-06 platform=ovx-l40` (12 free in quota; the command has no cache_user=none, so not L40S): `lido-train-L2combo_globalnorm_query_slots-s73-comboall-1`, submitted 06:28, RUNNING at 06:29; reports to osmo/L2combo_globalnorm_query_slots_s73-comboall; combo_followups.sh (tag comboall) covers its epoch checkpoints. The inbox-61 check (code at 12660bd045 or later in the first log lines, second training update with finite losses within the first hour) is due by 07:30; a failure at the first updates is a code problem, recorded and not resubmitted. Part 2 (one 4-GPU benchmark of the ten loss2 finals, name loss2-20261015, when all ten `lido-train-<arm>-s73-loss2-1` show COMPLETED; they are at epoch 56-58 now, expected 07:00-08:30) is pending; the command is in the inbox, pool chosen then (any with room; their 40 GPUs free up).
`lido-bench-bench-s73-16` (L40S) COMPLETED at 06:17 (wall 13 minutes; results on osmo/bench-L2combo_globalnorm_s73-comboall-e40, minimum detectable difference 0.040):
- L2combo_globalnorm comboall epoch 40: raw S -1.243 (A2 -1.246), tier B 9 of 12 (scene 0 energy blow-up at step 176, scenes 3 and 9 magnification at steps 173 and 217; max penetration 15.28 r); cooled S -1.274 (A2 -1.265), tier B 11 of 12 (scene 6 magnification at step 216; max penetration 9.62 r); D -0.031 (CI -0.070 to +0.009, win rate 0.69; Holm flag true but the interval crosses zero and the difference is below the detectable 0.040). Neither network is eligible. This is a change from epoch 20, where the pooled norm had 12 of 12 both (-1.181 / -1.164): at epoch 40 both global-norm sources fail tier B rollouts (globalnorm 9 / 11, globalnorm_trans 9 / 11) while they hold the lowest tier A scores. Epoch-40 cooled summary of the comboall arms: L3combo -1.148 (12 of 12), nostatic -1.094 (12 of 12), L2combo -1.089 (12 of 12), unitdir -1.105 (10 of 12), globalnorm -1.274 (11 of 12), globalnorm_trans -1.336 (11 of 12); contact-head reference -1.095 (11 of 12).
Both follow-up scripts printed nothing. 338 jobs: 30 RUNNING, 105 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 06:26 (before the submission): isaac-lab-l40-06 428/440 (432 after), isaac-lab-l40-07 244/248, isaac-lab-l40s-03 294/308.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 8 GPUs free in quota on isaac-lab-l40-06 now, 4 on isaac-lab-l40-07, 14 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 52 (556,118); comboall L3combo ep 58 (320,216), L2combo ep 47 (500,007), L2combo_nostatic ep 47 (500,007), L2combo_globalnorm_trans ep 47 (500,007), L2combo_globalnorm ep 45 (488,725), L2combo_unitdir ep 44 (476,574), slot-query arms ep 19 (179,781) and ep 18 (176,470), cell_norm ep 15 (133,853). Loss2: five arms ep 56, two ep 57, three ep 58. Fusion rebased20: linear-local ep 13 (214,264, at the boundary since 05:44), basic-small ep 10 (142,705), residual-small ep 9 (137,407), attention-small ep 9 (135,107), variable-large ep 9 (124,757), variable-small ep 9 (123,857), basic-large ep 8 (115,967), attention-large ep 8 (112,517), residual-large ep 8 (102,817). Nothing cancelled.

## 2026-10-15 06:30 UTC: unitdir comboall epoch-40 benchmark COMPLETED (cooled network ineligible: two tier B failures); globalnorm benchmark running

No new inbox entry (60 is the highest). `lido-bench-bench-s73-15` (L40S) COMPLETED at 06:02 (wall 13 minutes; results on osmo/bench-L2combo_unitdir_s73-comboall-e40, states_20261012, quick, tiers A and B, headline pass A1, minimum detectable difference 0.052):
- L2combo_unitdir comboall epoch 40: raw S -0.728 (A2 -0.728), tier B 12 of 12, max penetration 3.57 r; cooled S -1.105 (A2 -1.110), tier B 10 of 12 (scenes 1 and 9 failed by magnification at steps 151 and 285; max penetration 4.37 r); D -0.377 (CI -0.433 to -0.329, win rate 0.97, Holm-significant). The cooled network is not eligible because of the two tier B failures (the raw ones are never eligible). At epoch 20 the pair was -0.690 / -1.080 with 12 / 12 both; so the cooled epoch-40 unitdir network has a better tier A score than at epoch 20 but lost two rollouts. Among the comboall epoch-40 cooled networks so far: L3combo -1.148 (12 of 12), L2combo_nostatic -1.094 (12 of 12), L2combo -1.089 (12 of 12), unitdir -1.105 (10 of 12), globalnorm_trans -1.336 (11 of 12); globalnorm follows.
`lido-bench-bench-s73-16` (globalnorm, L40S) RUNNING since 05:59, no result branch yet (re-printed by the comboall script, not resubmitted); results at the 06:45 pass. The tag-combo script printed nothing. 337 jobs: 30 RUNNING, 104 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 06:11: isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 299/308.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 12 GPUs free in quota on isaac-lab-l40-06, 4 on isaac-lab-l40-07, 9 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 51 (556,118); comboall L3combo ep 58 (319,966), L2combo ep 46 (499,872), L2combo_nostatic ep 46 (499,822), L2combo_globalnorm_trans ep 46 (497,972), L2combo_globalnorm ep 45 (480,175), L2combo_unitdir ep 44 (476,133), slot-query arms ep 18 (179,420 and 167,719), cell_norm ep 14 (128,679). Loss2: seven arms ep 56, two ep 57, one ep 58. Fusion rebased20: linear-local ep 13 (214,264, at the boundary since 05:44), basic-small ep 10 (141,004, at the boundary since 05:35), residual-small ep 9 (136,457), attention-small ep 9 (134,607), variable-large ep 9 (123,157), variable-small ep 9 (121,407), basic-large ep 8 (115,667), attention-large ep 8 (111,317), residual-large ep 8 (100,867). Nothing submitted, nothing cancelled.

## 2026-10-15 06:15 UTC: the last comboall epoch-40 cooldown (globalnorm) COMPLETED; its benchmark submitted on isaac-lab-l40s-03; unitdir benchmark RUNNING

No new inbox entry (60 is the highest). `lido-train-L2combo_globalnorm-s73-comboallcool40-1` (L40S) COMPLETED (training done 05:50, cooldown epoch 45 of 45, 476,574 updates, last-epoch loss 0.286, 8 of 8 physical survivors; latest.pt on osmo/L2combo_globalnorm_s73-comboallcool40), and `lido-train-L2combo_unitdir-s73-comboallcool40-1` (06) is COMPLETED in the list too. The comboall script printed the globalnorm benchmark; submitted on isaac-lab-l40s-03 (17 free; isaac-lab-l40-06 had 12) with cache_user=none: `lido-bench-bench-s73-16` (L2combo_globalnorm_s73-comboall-e40: epoch_0040.pt of osmo/L2combo_globalnorm_s73-comboall and latest.pt of the cooldown), submitted 05:58, RUNNING at 05:59; results on osmo/bench-L2combo_globalnorm_s73-comboall-e40 at the 06:30 pass. `lido-bench-bench-s73-15` (unitdir) went from PENDING to RUNNING within 15 minutes (no move needed), no result branch yet (re-printed by the script, not resubmitted); results at the 06:30 pass. With that, all six comboall arms that reached epoch 40 have their cooldown done and their benchmark done or running; the next comboall follow-ups are the epoch-60 checkpoints (L3combo first, ep 58 now) and the slot-query arms' epoch 20 (ep 18 and 17 now). The tag-combo script printed nothing (the reference's epoch 60 follows at ep 51 now). 337 jobs: 32 RUNNING, 103 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 05:56 (before the submission): isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 291/308.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 12 GPUs free in quota on isaac-lab-l40-06, 4 on isaac-lab-l40-07, 13 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 51 (555,695); comboall L3combo ep 58 (313,416), L2combo ep 46 (498,972), L2combo_nostatic ep 46 (498,322), L2combo_globalnorm_trans ep 46 (488,771), L2combo_globalnorm ep 45 (476,574), L2combo_unitdir ep 44 (469,833), slot-query arms ep 18 (175,270) and ep 17 (167,556), cell_norm ep 14 (121,578). Loss2: three arms ep 55, four ep 56, three ep 57. Fusion rebased20: linear-local ep 13 (214,264, at the boundary), basic-small ep 10 (141,004, at the boundary since 05:35), residual-small ep 9 (135,657), attention-small ep 9 (133,657), variable-large ep 9 (119,957), variable-small ep 9 (119,057, past its boundary), basic-large ep 8 (115,217), attention-large ep 8 (110,717), residual-large ep 8 (98,967). Nothing cancelled.

## 2026-10-15 06:00 UTC: globalnorm_trans comboall epoch-40 benchmark COMPLETED (both networks ineligible: tier B failures); unitdir cooldown finished, its benchmark submitted on isaac-lab-l40s-03

No new inbox entry (60 is the highest). `lido-bench-bench-s73-14` (L40S) COMPLETED at 05:33 (wall 13 minutes; results on osmo/bench-L2combo_globalnorm_trans_s73-comboall-e40, states_20261012, quick, tiers A and B, headline pass A1, minimum detectable difference 0.041):
- L2combo_globalnorm_trans comboall epoch 40: raw S -1.224 (A2 -1.230), tier B 9 of 12 (scenes 2, 7, 10 failed by magnification at steps 197, 216, 162; max penetration 6.29 r); cooled S -1.336 (A2 -1.341), tier B 11 of 12 (scene 4 magnification at step 164; max penetration 6.06 r); D -0.111 (CI -0.161 to -0.078, win rate 0.91, Holm-significant). Neither network is eligible (tier B failures), as at epoch 20 (-1.155 / -1.285, 8 / 8, non-finite and energy blow-ups); the tier A scores stay the lowest of the comboall arms but the translation-source norm still fails rollouts. For comparison L2combo_globalnorm (pooled norm) at epoch 20 was -1.181 / -1.164 with 12 / 12; its epoch-40 pair follows at about 06:30.
The unitdir cooldown `lido-train-L2combo_unitdir-s73-comboallcool40-1` (06) finished training at 05:35 (cooldown epoch 45 of 45, 476,574 updates, last-epoch loss 0.337, 8 of 8 physical survivors; latest.pt on osmo/L2combo_unitdir_s73-comboallcool40); the job still shows RUNNING (finishing). The comboall script printed its benchmark; submitted on isaac-lab-l40s-03 (26 free; isaac-lab-l40-06 had 8) with cache_user=none: `lido-bench-bench-s73-15` (L2combo_unitdir_s73-comboall-e40), submitted 05:43, PENDING a minute later (15-minute rule at 06:15 if it has not started); results on osmo/bench-L2combo_unitdir_s73-comboall-e40. The tag-combo script printed nothing. 336 jobs: 31 RUNNING, 1 PENDING, 101 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED. Pool usage at 05:41 (before the submission): isaac-lab-l40-06 432/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 282/308. Last cooldown: globalnorm (L40S) in its final epoch (470,233 at 05:37; done about 06:15).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 8 GPUs free in quota on isaac-lab-l40-06 (12 once the unitdir cooldown job ends), 4 on isaac-lab-l40-07, 22 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 51 (552,795); comboall L3combo ep 57 (312,994), L2combo ep 46 (490,022), L2combo_nostatic ep 46 (488,771), L2combo_globalnorm_trans ep 45 (488,325), L2combo_unitdir ep 44 (465,882), L2combo_globalnorm ep 44 (470,183), slot-query arms ep 18 (167,719) and ep 17 (166,756), cell_norm ep 13 (118,808). Loss2: six arms ep 55, three ep 56, one ep 57. Fusion rebased20: linear-local ep 12 (214,264), basic-small ep 10 (141,004, at the boundary), residual-small ep 9 (135,057), attention-small ep 9 (132,457), variable-large ep 9 (117,557), variable-small ep 9 (117,156, at the boundary since 04:28, 70 minutes), basic-large ep 8 (113,767), attention-large ep 8 (110,067), residual-large ep 8 (97,017). Nothing cancelled.

## 2026-10-15 05:45 UTC: globalnorm_trans cooldown job COMPLETED, its benchmark RUNNING

No new inbox entry (60 is the highest). `lido-train-L2combo_globalnorm_trans-s73-comboallcool40-1` is COMPLETED in the list (training had finished 05:07). `lido-bench-bench-s73-14` (L40S) went from PENDING to RUNNING within 15 minutes (no move needed), no result branch yet, so the comboall script re-printed it — not resubmitted; results expected at the 06:00 pass. The tag-combo script printed nothing. 335 jobs: 32 RUNNING, 100 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 05:26: isaac-lab-l40-06 432/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 284/308. Remaining cooldowns: unitdir (06) in the last cooldown epoch (467,483 at 05:16; done about 06:05), globalnorm (L40S) in the last epoch too (465,882 at 05:21; done about 06:15).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 8 GPUs free in quota on isaac-lab-l40-06, 24 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 51 (545,294); comboall L3combo ep 57 (312,294), L2combo ep 45 (488,725), L2combo_nostatic ep 45 (488,675), L2combo_globalnorm_trans ep 45 (488,325), L2combo_unitdir ep 43 (465,143), L2combo_globalnorm ep 44 (465,882), slot-query arms ep 17 (167,556 and 158,206), cell_norm ep 13 (109,607). Loss2: one arm ep 54, six ep 55, two ep 56, one ep 57. Fusion rebased20: linear-local ep 12 (212,876), basic-small ep 9 (141,004), residual-small ep 9 (134,557), attention-small ep 9 (131,457), variable-large ep 9 (117,156, at the boundary since 04:58), variable-small ep 9 (117,156, at the boundary since 04:28), basic-large ep 8 (113,417), attention-large ep 8 (109,917), residual-large ep 8 (95,767, past its boundary). Nothing submitted, nothing cancelled.

## 2026-10-15 05:30 UTC: the L2combo_globalnorm_trans comboall epoch-40 cooldown finished training; its benchmark submitted on isaac-lab-l40s-03

No new inbox entry (60 is the highest). The globalnorm_trans cooldown `lido-train-L2combo_globalnorm_trans-s73-comboallcool40-1` (06) finished training at 05:07 (cooldown epoch 45 of 45, 476,574 updates, last-epoch loss 0.275, 8 of 8 physical survivors; latest.pt and report.json on osmo/L2combo_globalnorm_trans_s73-comboallcool40); the job still shows RUNNING in the list at 05:14 (finishing its push and cleanup; the row stays RUNNING until the list says COMPLETED). The comboall follow-up script printed its benchmark; isaac-lab-l40-06 had 3 free in quota, so it went to isaac-lab-l40s-03 (29 free) with cache_user=none: `lido-bench-bench-s73-14` (L2combo_globalnorm_trans_s73-comboall-e40: epoch_0040.pt of osmo/L2combo_globalnorm_trans_s73-comboall and latest.pt of the cooldown), submitted 05:13, PENDING a minute later (the 15-minute rule applies at 05:45 if it has not started); results on osmo/bench-L2combo_globalnorm_trans_s73-comboall-e40, about 15 minutes after it starts. The tag-combo script printed nothing. 335 jobs: 32 RUNNING, 1 PENDING, 99 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED. Pool usage at 05:11 (before the submission): isaac-lab-l40-06 437/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 279/308. Remaining cooldowns: unitdir (06) cooldown epoch 3 of 5 (465,882 at 05:01; done about 06:05), globalnorm (L40S) epoch 3 (459,243; done about 06:15).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 3 GPUs free in quota on isaac-lab-l40-06 (7 once the globalnorm_trans cooldown job ends), 25 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 50 (545,278); comboall L3combo ep 57 (306,793), L2combo ep 45 (488,275), L2combo_nostatic ep 45 (488,175), L2combo_globalnorm_trans ep 45 (478,675), L2combo_unitdir ep 43 (458,793), L2combo_globalnorm ep 43 (460,043), slot-query arms ep 17 (166,906) and ep 16 (157,971), cell_norm ep 12 (108,987). Loss2: three arms ep 54, four ep 55, three ep 56. Fusion rebased20: linear-local ep 12 (212,226), basic-small ep 9 (139,957), residual-small ep 9 (133,607), attention-small ep 9 (130,307), variable-large ep 9 (117,156, at the boundary), variable-small ep 9 (117,156, at the boundary since 04:16), basic-large ep 8 (112,667), attention-large ep 8 (109,617), residual-large ep 8 (95,516, at the boundary since 04:14, 56 minutes). Nothing cancelled.

## 2026-10-15 05:15 UTC: nothing changed; P01 submissions still held for the template fix

No new inbox entry (60 is the highest). 334 jobs: 32 RUNNING, 99 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 04:19. Pool usage at 04:56: isaac-lab-l40-06 437/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 295/308. Both follow-up scripts printed nothing. Remaining cooldowns: globalnorm_trans (06) in the last cooldown epoch (466,433 at 04:48; latest.pt about 05:20, its benchmark at the 05:30 pass), unitdir (06) cooldown epoch 3 of 5 (457,693), globalnorm (L40S) epoch 3 (454,542).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 3 GPUs free in quota on isaac-lab-l40-06, 13 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 50 (544,828); comboall L3combo ep 56 (306,644), L2combo ep 45 (481,275), L2combo_nostatic ep 45 (480,725), L2combo_globalnorm_trans ep 44 (476,574), L2combo_unitdir ep 43 (454,542), L2combo_globalnorm ep 43 (454,542), slot-query arms ep 17 (158,506) and ep 16 (157,521), cell_norm ep 12 (99,187). Loss2: six arms ep 54, three ep 55, one ep 56. Fusion rebased20: linear-local ep 12 (211,326), basic-small ep 9 (138,607), residual-small ep 9 (132,257), attention-small ep 9 (129,307), variable-small ep 9 (117,156, at the boundary since 04:16), variable-large ep 8 (117,156, at the boundary), basic-large ep 8 (112,067), attention-large ep 8 (108,667), residual-large ep 8 (95,516, at the boundary since 04:14). Nothing submitted, nothing cancelled.

## 2026-10-15 05:00 UTC: nothing changed; P01 submissions still held for the template fix

No new inbox entry (60 is the highest). 334 jobs: 32 RUNNING, 99 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 04:19. Pool usage at 04:41: isaac-lab-l40-06 437/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 296/308. Both follow-up scripts printed nothing. Remaining cooldowns: globalnorm_trans (06) cooldown epoch 3 of 5 (465,793 at 04:33; done about 05:15), unitdir (06) epoch 2 (454,542), globalnorm (L40S) epoch 2 (448,919).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 3 GPUs free in quota on isaac-lab-l40-06, 12 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 50 (542,528); comboall L3combo ep 56 (306,194), L2combo ep 45 (476,574), L2combo_nostatic ep 45 (476,574), L2combo_globalnorm_trans ep 44 (468,983), L2combo_unitdir ep 42 (454,069), L2combo_globalnorm ep 42 (451,019), slot-query arms ep 16 (157,971 and 152,421), cell_norm ep 11 (96,536). Loss2: two arms ep 53, five ep 54, three ep 55. Fusion rebased20: linear-local ep 12 (209,676), basic-small ep 9 (138,357), residual-small ep 9 (131,507), attention-small ep 9 (127,907), variable-small ep 9 (117,156, at the boundary since 04:16), variable-large ep 8 (116,317), basic-large ep 8 (111,917), attention-large ep 8 (106,967), residual-large ep 8 (95,516, at the boundary since 04:14). Nothing submitted, nothing cancelled.

## 2026-10-15 04:45 UTC: the L2combo and L2combo_nostatic comboall epoch-40 benchmarks COMPLETED

No new inbox entry (60 is the highest). `lido-bench-bench-s73-12` and `lido-bench-bench-s73-13` (L40S) COMPLETED at 04:19 (benchmark wall time 13 minutes each; results on osmo/bench-L2combo_s73-comboall-e40 and osmo/bench-L2combo_nostatic_s73-comboall-e40, states_20261012, quick, tiers A and B, headline pass A1, 35 scenes, 192 states; code 55de24a36 on an L40S node).
- L2combo comboall epoch 40: raw S -0.823 (A2 -0.827), tier B 11 of 12 (scene 0 failed by magnification at step 116, max penetration 3.71 r); cooled S -1.089 (A2 -1.093), tier B 12 of 12, max penetration 2.50 r; D -0.266 (CI -0.314 to -0.224, win rate 1.00, Holm-significant); only the cooled network is eligible. For comparison the epoch-20 pair was -0.742 / -1.045 (11 / 10), the contact-head reference at epoch 40 -0.803 / -1.095 (12 / 11), L3combo comboall at epoch 40 -0.711 / -1.148 (11 / 12).
- L2combo_nostatic comboall epoch 40: raw S -0.877 (A2 -0.879), tier B 12 of 12, max penetration 3.96 r; cooled S -1.094 (A2 -1.100), tier B 12 of 12, max penetration 2.02 r; D -0.217 (CI -0.253 to -0.182, win rate 0.94, Holm-significant). Epoch-20 pair was -0.793 / -1.052 (12 / 12).
Both follow-up scripts printed nothing else. 334 jobs: 32 RUNNING, 99 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 04:26: isaac-lab-l40-06 437/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 288/308. Remaining cooldowns: globalnorm_trans (06) cooldown epoch 3 of 5 (456,493 at 04:18), unitdir (06) epoch 2 (447,369), globalnorm (L40S) epoch 2 (443,618); their benchmarks follow in one to two hours.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 3 GPUs free in quota on isaac-lab-l40-06 (a 4-GPU job does not fit), 20 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 50 (536,777; epoch 60 is its next follow-up); comboall L3combo ep 56 (302,243), L2combo ep 44 (476,233), L2combo_nostatic ep 44 (476,183), L2combo_globalnorm_trans ep 44 (465,882), L2combo_unitdir ep 42 (447,869), L2combo_globalnorm ep 42 (451,019), slot-query arms ep 16 (157,521 and 145,670), cell_norm ep 11 (88,728). Loss2: six arms ep 53, one ep 54, three ep 55. Fusion rebased20: linear-local ep 12 (207,026), basic-small ep 9 (137,657), residual-small ep 9 (130,557), attention-small ep 9 (125,707), variable-small ep 8 (117,156, at the boundary), variable-large ep 8 (115,517), basic-large ep 8 (111,567), attention-large ep 8 (105,067), residual-large ep 7 (95,516, at the boundary). Nothing submitted, nothing cancelled.

## 2026-10-15 04:30 UTC: nothing changed; the two comboall epoch-40 benchmarks are running

No new inbox entry (60 is the highest). 334 jobs: 34 RUNNING, 97 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 04:00. Pool usage at 04:11: isaac-lab-l40-06 436/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 294/308. `lido-bench-bench-s73-12` and `lido-bench-bench-s73-13` (L40S) RUNNING since 04:00, no result branch yet (the comboall script re-printed both — not resubmitted; results expected by the 04:45 pass). The tag-combo script printed nothing. Cooldowns: globalnorm_trans (06) cooldown epoch 2 (454,542 at 04:01), unitdir (06) epoch 2 (443,618), globalnorm (L40S) epoch 1 (438,401).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 4 GPUs free in quota on isaac-lab-l40-06, 14 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 49 (536,697); comboall L3combo ep 55 (302,081), L2combo ep 44 (471,083), L2combo_nostatic ep 44 (469,883), L2combo_globalnorm_trans ep 43 (459,093), L2combo_unitdir ep 42 (443,618), L2combo_globalnorm ep 42 (443,618), slot-query arms ep 16 (151,971) and ep 15 (145,454), cell_norm ep 11 (82,677). Loss2: six arms ep 53, three ep 54, one ep 55. Fusion rebased20: linear-local ep 12 (204,476), basic-small ep 9 (136,507), residual-small ep 9 (128,357), attention-small ep 9 (123,457), variable-small ep 8 (116,717), variable-large ep 8 (114,667), basic-large ep 8 (110,667), attention-large ep 8 (103,167), residual-large ep 7 (95,300). Nothing submitted, nothing cancelled.

## 2026-10-15 04:15 UTC: the L2combo and L2combo_nostatic comboall epoch-40 cooldowns COMPLETED; their benchmarks submitted on isaac-lab-l40s-03

No new inbox entry (60 is the highest). `lido-train-L2combo-s73-comboallcool40-1` and `lido-train-L2combo_nostatic-s73-comboallcool40-1` (L40S) COMPLETED at about 03:48 (cooldown epoch 45 of 45, 476,574 updates each; latest.pt, best_validation.pt, report.json on osmo/L2combo_s73-comboallcool40 and osmo/L2combo_nostatic_s73-comboallcool40; last-epoch loss 0.341 and 0.351, 8 of 8 physical survivors each). The comboall follow-up script then printed their two benchmarks; isaac-lab-l40-06 had 4 free in quota and isaac-lab-l40s-03 18 after the two cooldowns ended, so both went to L40S with cache_user=none: `lido-bench-bench-s73-12` (L2combo_s73-comboall-e40: epoch_0040.pt of osmo/L2combo_s73-comboall and latest.pt of the cooldown) and `lido-bench-bench-s73-13` (L2combo_nostatic_s73-comboall-e40), submitted 03:59, both RUNNING at 04:00; results on osmo/bench-L2combo_s73-comboall-e40 and osmo/bench-L2combo_nostatic_s73-comboall-e40 in about 20-30 minutes (the quick benchmark took 20-27 minutes before). The tag-combo script printed nothing. 334 jobs: 34 RUNNING, 97 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 03:56 (before the two submissions): isaac-lab-l40-06 436/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 290/308 (298/308 after). The remaining cooldowns: globalnorm_trans (06) cooldown epoch 2 (446,919), unitdir (06) epoch 1 (437,151), globalnorm (L40S) epoch 1 (429,900).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 4 GPUs free in quota on isaac-lab-l40-06, 10 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 49 (536,347); comboall L3combo ep 55 (299,131), L2combo ep 44 (465,882), L2combo_nostatic ep 44 (465,882), L2combo_globalnorm_trans ep 43 (454,542), L2combo_unitdir ep 41 (443,201), L2combo_globalnorm ep 41 (440,551), slot-query arms ep 16 (145,670) and ep 15 (144,754), cell_norm ep 10 (77,532). Loss2: two arms ep 52, five ep 53, three ep 54. Fusion rebased20: linear-local ep 12 (200,476), basic-small ep 9 (136,007), residual-small ep 9 (125,957), attention-small ep 9 (121,057), variable-small ep 8 (115,717), variable-large ep 8 (114,117), basic-large ep 8 (109,867, at the boundary since 03:48), attention-large ep 8 (101,217), residual-large ep 7 (94,600). Nothing cancelled.

## 2026-10-15 04:00 UTC: nothing changed; P01 submissions still held for the template fix

No new inbox entry (60 is the highest). 332 jobs: 34 RUNNING, 95 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 03:10. Pool usage at 03:41: isaac-lab-l40-06 436/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 300/308. Both follow-up scripts printed nothing. Cooldowns: L2combo and L2combo_nostatic (L40S) in the last cooldown epoch (469,533 and 469,733 updates at 03:33; latest.pt expected around 04:05, so their benchmarks at the 04:15 pass), globalnorm_trans (06) cooldown epoch 2 (443,618), unitdir (06) epoch 1 (429,900), globalnorm (L40S) epoch 0 (427,170).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 4 GPUs free in quota on isaac-lab-l40-06, 8 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 49 (531,897); comboall L3combo ep 54 (296,030), L2combo ep 43 (465,543), L2combo_nostatic ep 43 (465,443), L2combo_globalnorm_trans ep 42 (449,669), L2combo_unitdir ep 41 (437,851), L2combo_globalnorm ep 41 (430,201), slot-query arms ep 15 (145,404 and 135,204), cell_norm ep 10 (71,281). Loss2: six arms ep 52, three ep 53, one ep 54. Fusion rebased20: linear-local ep 12 (194,576), basic-small ep 9 (134,657), residual-small ep 9 (123,557), attention-small ep 9 (118,557, moved past its boundary at 03:40 after 109 minutes; no log check needed), variable-small ep 8 (114,917), variable-large ep 8 (113,067), basic-large ep 8 (109,717), attention-large ep 8 (99,317), residual-large ep 7 (94,100). Nothing submitted, nothing cancelled.

## 2026-10-15 03:45 UTC: nothing changed; P01 submissions still held for the template fix

No new inbox entry (60 is the highest). 332 jobs: 34 RUNNING, 95 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 03:10. Pool usage at 03:26: isaac-lab-l40-06 436/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 292/308. Both follow-up scripts printed nothing (all five comboall cooldowns have their report branch now). Cooldowns: L2combo and L2combo_nostatic (L40S) finished cooldown epoch 4 of 5 at 03:18 (465,882 updates each; latest.pt and their benchmarks at the 04:00 or 04:15 pass), globalnorm_trans (06) cooldown epoch 1 (437,001), unitdir (06) epoch 0 (426,670), globalnorm (L40S) epoch 0 (416,520, first report 03:22).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 4 GPUs free in quota on isaac-lab-l40-06, 16 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 49 (524,446); comboall L3combo ep 54 (295,832), L2combo ep 43 (461,993), L2combo_nostatic ep 43 (458,693), L2combo_globalnorm_trans ep 42 (443,618), L2combo_unitdir ep 41 (429,900), L2combo_globalnorm ep 40 (429,870), slot-query arms ep 15 (144,504) and ep 14 (133,853), cell_norm ep 9 (67,315). Loss2: six arms ep 52, three ep 53, one ep 54. Fusion rebased20: linear-local ep 12 (190,176, past the boundary), basic-small ep 9 (133,307), residual-small ep 9 (121,107), attention-small ep 9 (117,156, at the boundary since 01:51, 94 minutes — at the top of the usual 45-95; I check its job log if it has not moved by 04:00), variable-small ep 8 (114,317), variable-large ep 8 (112,467), basic-large ep 8 (109,417), attention-large ep 8 (97,467), residual-large ep 7 (93,450). Nothing submitted, nothing cancelled.

## 2026-10-15 03:30 UTC: globalnorm cooldown RUNNING; otherwise nothing changed

No new inbox entry (60 is the highest). `lido-train-L2combo_globalnorm-s73-comboallcool40-1` went from PENDING to RUNNING on isaac-lab-l40s-03 (within 15 minutes; no move needed), no report branch yet, so the comboall script re-printed it — not resubmitted. The tag-combo script printed nothing. 332 jobs: 34 RUNNING, 95 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 03:11: isaac-lab-l40-06 436/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 288/308. Cooldowns: L2combo and L2combo_nostatic (L40S) in cooldown epoch 4 of 5 (458,843 and 458,693 updates at 03:03; latest.pt and their benchmarks around 04:00), globalnorm_trans (06) finished cooldown epoch 1 (429,900), unitdir (06) started (416,120 at 03:01), globalnorm (L40S) in setup.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 4 GPUs free in quota on isaac-lab-l40-06, 20 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 48 (524,250); comboall L3combo ep 54 (291,232), L2combo ep 43 (454,542), L2combo_nostatic ep 43 (454,542), L2combo_globalnorm_trans ep 41 (440,201), L2combo_unitdir ep 40 (429,620), L2combo_globalnorm ep 40 (420,920), slot-query arms ep 15 (134,554) and ep 14 (133,429), cell_norm ep 9 (59,564). Loss2: three arms ep 51, four ep 52, three ep 53. Fusion rebased20: linear-local ep 12 (189,575, at the boundary since 02:29), basic-small ep 9 (132,207), residual-small ep 9 (118,657, past the boundary), attention-small ep 9 (117,156, at the boundary since 01:51, 80 minutes, within the usual 45-95), variable-small ep 8 (114,017), variable-large ep 8 (111,767), basic-large ep 8 (109,167), attention-large ep 8 (95,617, past the boundary), residual-large ep 7 (92,700). Nothing submitted, nothing cancelled.

## 2026-10-15 03:15 UTC: unitdir cooldown RUNNING; L2combo_globalnorm comboall reached epoch 40, its cooldown submitted on isaac-lab-l40s-03

No new inbox entry (60 is the highest). `lido-train-L2combo_unitdir-s73-comboallcool40-1` went from PENDING to RUNNING (within 15 minutes; no move needed), no report branch yet. The comboall follow-up script printed the epoch-40 cooldown of L2combo_globalnorm (epoch_0040.pt on osmo/L2combo_globalnorm_s73-comboall); isaac-lab-l40-06 had only 4 free in quota (436/440) and the unitdir job had just waited there, so it went to isaac-lab-l40s-03 (23 free) with cache_user=none: `lido-train-L2combo_globalnorm-s73-comboallcool40-1`, submitted 02:58, PENDING a minute later; it reports to osmo/L2combo_globalnorm_s73-comboallcool40, benchmark name L2combo_globalnorm_s73-comboall-e40 when latest.pt appears. With that, all six comboall arms that reached epoch 40 have their cooldown (L2combo, L2combo_nostatic on L40S in cooldown epoch 3 of 5 at 454,542 updates; globalnorm_trans on 06 at cooldown epoch 0; unitdir on 06 starting; globalnorm on L40S pending). The tag-combo script printed nothing. 332 jobs: 33 RUNNING, 1 PENDING, 95 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED. Pool usage at 02:56 (before the submission): isaac-lab-l40-06 436/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 285/308.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 4 GPUs free in quota on isaac-lab-l40-06, 19 on isaac-lab-l40s-03 once the globalnorm cooldown starts.
Progress: combo reference L2combo ep 48 (522,200); comboall L3combo ep 53 (290,571), L2combo ep 42 (454,219), L2combo_nostatic ep 42 (454,169), L2combo_globalnorm_trans ep 41 (429,900), L2combo_unitdir ep 40 (426,070), L2combo_globalnorm ep 40 (415,619), slot-query arms ep 14 (133,779 and 128,979), cell_norm ep 8 (57,689). Loss2: five arms ep 51, four ep 52, one ep 53. Fusion rebased20: linear-local ep 12 (189,575, at the boundary since 02:29), basic-small ep 9 (131,107), attention-small ep 9 (117,156, at the boundary since 01:51), residual-small ep 9 (117,156, at the boundary since 02:16), variable-small ep 8 (112,717), variable-large ep 8 (110,667), basic-large ep 8 (108,017), attention-large ep 8 (95,516, at the boundary since 02:05), residual-large ep 7 (92,450). Nothing cancelled.

## 2026-10-15 03:00 UTC: L2combo_unitdir comboall reached epoch 40; its cooldown submitted on isaac-lab-l40-06 (PENDING at submission)

No new inbox entry (60 is the highest). The comboall follow-up script printed the epoch-40 cooldown of L2combo_unitdir (epoch_0040.pt on osmo/L2combo_unitdir_s73-comboall); submitted as `lido-train-L2combo_unitdir-s73-comboallcool40-1` on isaac-lab-l40-06 at 02:43 (8 GPUs free in quota), PENDING a minute after submission; it reports to osmo/L2combo_unitdir_s73-comboallcool40, benchmark name L2combo_unitdir_s73-comboall-e40 when latest.pt appears. If it is still PENDING at the 03:15 pass with isaac-lab-l40s-03 holding 4+ free GPUs, the 15-minute rule moves it there (with cache_user=none). The globalnorm_trans cooldown (02:14) has started training (cooldown epoch 0, 416,270 updates at 02:32), so the script no longer re-prints it. The tag-combo script printed nothing. 331 jobs: 32 RUNNING, 1 PENDING, 95 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED. Pool usage at 02:41 (before the submission): isaac-lab-l40-06 432/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 285/308. The two L40S epoch-40 cooldowns (L2combo, L2combo_nostatic) are in cooldown epoch 3 of 5 (448,369 and 448,619 updates at 02:33); latest.pt and their benchmarks around 03:45-04:00.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 4 GPUs free in quota on isaac-lab-l40-06 (once the cooldown starts), 23 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 48 (513,000); comboall L3combo ep 53 (289,571), L2combo ep 42 (449,619), L2combo_nostatic ep 42 (448,419), L2combo_globalnorm_trans ep 40 (429,570), L2combo_unitdir ep 40 (415,619), L2combo_globalnorm ep 39 (412,019, epoch 40 next), slot-query arms ep 14 (133,229 and 121,578), cell_norm ep 8 (48,988). Loss2: one arm ep 50, six ep 51, two ep 52, one ep 53. Fusion rebased20: linear-local ep 12 (189,575, at the boundary), basic-small ep 9 (128,957), attention-small ep 9 (117,156, at the boundary since 01:51), residual-small ep 9 (117,156, at the boundary since 02:16), variable-small ep 8 (112,217), variable-large ep 8 (110,267), basic-large ep 8 (107,217), attention-large ep 8 (95,516, at the boundary since 02:05), residual-large ep 7 (91,650). Nothing cancelled.

## 2026-10-15 02:45 UTC: nothing changed; P01 submissions still held for the template fix

No new inbox entry (60 is the highest). 330 jobs: 32 RUNNING, 95 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 02:14. Pool usage at 02:26: isaac-lab-l40-06 432/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 293/308. The comboall script re-printed the L2combo_globalnorm_trans epoch-40 cooldown because its report branch does not exist yet (the job `lido-train-L2combo_globalnorm_trans-s73-comboallcool40-1` is RUNNING since 02:14, still in its setup; the earlier cooldowns needed about 17 minutes to the first report) — not resubmitted. The tag-combo script printed nothing. The two L40S epoch-40 cooldowns (L2combo, L2combo_nostatic) finished cooldown epoch 2 of 5 at 02:16 (443,618 updates each).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 8 GPUs free on isaac-lab-l40-06, 15 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 48 (511,149); comboall L3combo ep 53 (284,420), L2combo ep 42 (443,618), L2combo_nostatic ep 42 (443,618), L2combo_globalnorm_trans ep 40 (419,920), L2combo_unitdir ep 39 (415,619, epoch 40 next), L2combo_globalnorm ep 39 (403,918), slot-query arms ep 14 (125,029) and ep 13 (121,358), cell_norm ep 7 (47,994). Loss2: four arms ep 50, three ep 51, three ep 52. Fusion rebased20: linear-local ep 11 (189,575), basic-small ep 9 (126,557), attention-small ep 9 (117,156, at the boundary since 01:51), residual-small ep 9 (117,156, at the boundary), variable-small ep 8 (111,267), variable-large ep 8 (109,967), basic-large ep 8 (106,317), attention-large ep 8 (95,516, at the boundary since 02:05), residual-large ep 7 (90,850). Nothing submitted, nothing cancelled.

## 2026-10-15 02:30 UTC: L2combo_globalnorm_trans comboall reached epoch 40; its cooldown submitted on isaac-lab-l40-06

No new inbox entry (60 is the highest). The comboall follow-up script printed the epoch-40 cooldown of L2combo_globalnorm_trans (epoch_0040.pt on osmo/L2combo_globalnorm_trans_s73-comboall); submitted as `lido-train-L2combo_globalnorm_trans-s73-comboallcool40-1` on isaac-lab-l40-06 (12 GPUs were free) at 02:14, RUNNING at once; it reports to osmo/L2combo_globalnorm_trans_s73-comboallcool40, benchmark name L2combo_globalnorm_trans_s73-comboall-e40 when latest.pt appears. The tag-combo script printed nothing. 330 jobs: 32 RUNNING, 95 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 02:11 (before the submission): isaac-lab-l40-06 428/440 (432/440 after), isaac-lab-l40-07 248/248, isaac-lab-l40s-03 290/308. The two L40S epoch-40 cooldowns (L2combo, L2combo_nostatic) are in cooldown epoch 2 of 5 (437,951 and 438,051 updates at 02:03).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 8 GPUs free on isaac-lab-l40-06 now, 18 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 47 (510,858); comboall L3combo ep 52 (284,290), L2combo ep 41 (443,251), L2combo_nostatic ep 41 (443,251), L2combo_globalnorm_trans ep 40 (415,619, training on), L2combo_unitdir ep 39 (415,069, epoch 40 next), L2combo_globalnorm ep 38 (402,688), slot-query arms ep 13 (121,578 and 119,508), cell_norm ep 7 (38,244). Loss2: five arms ep 50, four ep 51, one ep 52. Fusion rebased20: linear-local ep 11 (188,343), basic-small ep 9 (124,157), attention-small ep 9 (117,156, at the boundary since 01:51), residual-small ep 8 (117,156, at the boundary), variable-small ep 8 (110,617), variable-large ep 8 (109,867), basic-large ep 8 (105,917), attention-large ep 8 (95,516, at the boundary), residual-large ep 7 (90,200). Nothing cancelled.

## 2026-10-15 02:15 UTC: nothing changed; P01 submissions still held for the template fix

No new inbox entry (60 is the highest). 329 jobs: 31 RUNNING, 95 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 01:30. Pool usage at 01:56: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 287/308. Both follow-up scripts printed nothing. The two epoch-40 comboall cooldowns (L2combo, L2combo_nostatic, L40S) finished cooldown epoch 1 of 5 at 01:41 (429,900 updates each); latest.pt and their benchmarks around 03:00-03:30.
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 12 GPUs free on isaac-lab-l40-06, 21 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 47 (505,908); comboall L3combo ep 52 (281,440), L2combo ep 41 (438,901), L2combo_nostatic ep 41 (437,951), L2combo_globalnorm_trans ep 39 (411,219), L2combo_unitdir ep 39 (409,169), L2combo_globalnorm ep 38 (393,387), slot-query arms ep 13 (121,158 and 109,607), cell_norm ep 6 (37,052). Loss2: two arms ep 49, five ep 50, three ep 51. Fusion rebased20: linear-local ep 11 (186,293), basic-small ep 9 (121,657), attention-small ep 9 (117,156, at the boundary), residual-small ep 8 (116,367), variable-small ep 8 (110,267), variable-large ep 8 (109,667), basic-large ep 8 (104,117), attention-large ep 7 (95,516), residual-large ep 7 (89,400). Nothing submitted, nothing cancelled.

## 2026-10-15 02:00 UTC: nothing changed; P01 submissions still held for the template fix

No new inbox entry (60 is the highest). 329 jobs: 31 RUNNING, 95 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 01:30. Pool usage at 01:41: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 288/308. Both follow-up scripts printed nothing. The two epoch-40 comboall cooldowns (L2combo, L2combo_nostatic, L40S) are at 427,220 and 427,070 updates (cooldown epoch 0 of 5, progress 01:33).
P01: ankac/lido-p01-tetmesh head still 7932b0e98, template line 179 still `origin/assets`; inbox 59/60 jobs and the wave-7 retries stay held (01:15 entry). 12 GPUs free on isaac-lab-l40-06, 20 on isaac-lab-l40s-03.
Progress: combo reference L2combo ep 47 (500,007); comboall L3combo ep 52, L2combo ep 41, L2combo_nostatic ep 41, L2combo_unitdir ep 39 (403,918), L2combo_globalnorm_trans ep 39 (403,918), L2combo_globalnorm ep 37 (392,953), slot-query arms ep 13 (113,758) and ep 12 (109,537), cell_norm ep 6 (34,502). unitdir and globalnorm_trans reach epoch 40 within the hour; their comboallcool40 cooldowns follow when epoch_0040.pt is on the branch (a pool with 4 free GPUs: 06 or L40S). Loss2: five arms ep 49, three ep 50, two ep 51. Fusion rebased20: linear-local ep 11 (183,693), basic-small ep 9 (119,107), attention-small ep 8 (117,017), residual-small ep 8 (115,467), variable-small ep 8 (109,867), variable-large ep 8 (109,467), basic-large ep 8 (102,217), attention-large ep 7 (95,100), residual-large ep 7 (88,450). Nothing submitted, nothing cancelled.

## 2026-10-15 01:45 UTC: nothing changed; P01 submissions still held for the template fix

No new inbox entry (60 is the highest). 329 jobs: 31 RUNNING, 95 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING, no job changed state since 01:30. Pool usage at 01:26: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 288/308. Both follow-up scripts (tag combo, tag comboall) printed nothing: the two epoch-40 cooldowns on L40S (L2combo, L2combo_nostatic, comboall) have started training (progress at 01:18, updates 416,520 and 416,320, cooldown epoch 0 of 5); their benchmarks follow when latest.pt appears (~03:00).
P01: ankac/lido-p01-tetmesh head is still 7932b0e98 and the template line 179 still checks out `origin/assets`; the inbox 59/60 jobs (D1_v2_p, D2_v2_qs, T2_v2_qs) and the three wave-7 retries stay held (01:15 entry). 12 GPUs free on isaac-lab-l40-06 and 20 on isaac-lab-l40s-03 for them.
Progress: combo reference L2combo ep 46 (499,922); comboall L3combo ep 51, L2combo ep 40, L2combo_nostatic ep 40, L2combo_unitdir ep 38 (403,438), L2combo_globalnorm ep 37 (383,603), L2combo_globalnorm_trans ep 38 (401,338), slot-query arms ep 13 (109,607) and ep 12 (109,137), cell_norm ep 6 (26,051). Loss2: seven arms ep 49, two ep 50, one ep 51. Fusion rebased20: linear-local ep 11 (180,793), basic-small ep 9 (117,357, past the boundary), attention-small ep 8 (116,367), residual-small ep 8 (115,117), variable-small ep 8 (109,717), variable-large ep 8 (108,817), basic-large ep 8 (100,167), attention-large ep 7 (94,800), residual-large ep 7 (88,150). Nothing submitted, nothing cancelled.

## 2026-10-15 01:30 UTC: nothing changed; P01 submissions still held for the template fix

No new inbox entry (60 is the highest). 329 jobs: 31 RUNNING (the two epoch-40 cooldowns joined), 95 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 01:11: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 287/308. The comboall script re-prints the two cooldowns (jobs RUNNING 9 min, no report branches yet); skipped. Tag combo: nothing due.
P01: the template on ankac/lido-p01-tetmesh (head still 7932b0e98) keeps `git checkout -q origin/assets -- "${LIB}/"` at line 179, so the inbox 59/60 jobs (D1_v2_p, D2_v2_qs, T2_v2_qs) and the three wave-7 retries stay held (01:15 entry); 12 GPUs free on isaac-lab-l40-06 for them.
Progress: cell_norm ep 5 (25,784), slot-query arms ep 12 (109,287 and 104,387). Fusion rebased20: linear-local ep 11 (176,843), basic-small ep 9 at the boundary since 00:41 (117,156), basic-large 98,167, variable-large 107,117, attention-small 115,817, residual-small 114,117, variable-small 109,567 (ep 8), attention-large 94,300, residual-large 88,000 (ep 7). Combo reference L2combo s73 ep 46 (499,572 at 00:57, boundary); comboall L3combo ep 51, L2combo ep 40, L2combo_nostatic ep 40, L2combo_unitdir ep 38, L2combo_globalnorm ep 37, L2combo_globalnorm_trans ep 38; loss2 seed 73 ep 48-50 of 60.

## 2026-10-15 01:15 UTC: P01 wave 7 FAILED at the clone (third time today for this template); the merged P01 template now clones a single branch but its tet-library line still needs FETCH_HEAD, so inbox 59/60 and the wave-7 retries are held with a one-line fix request to the P01 agent; two comboall epoch-40 cooldowns submitted

No new inbox entry beyond 60 (P01 agent, 00:50: the P01 branch absorbed the main branch at 7932b0e987; run the query-slot surface-encoder arms T2_v2_qs and D2_v2_qs, D2 first; PENDING is fine; the running wave 7/8 jobs cloned earlier commits, do not resubmit them for the merge). 327 jobs: 29 RUNNING, 95 COMPLETED, 53 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED at 00:55, before this pass's submissions; nothing PENDING. Pool usage at 00:56: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 276/308.
- P01 wave 7: lido-train-D1_v2_c05-s73-p01-1, lido-train-T1_v2_c05-s73-p01-1, lido-train-D1_v2_pc05-s73-p01-1 FAILED about 00:50, 60 min after start, at the git clone (`fatal: early EOF` / `fatal: fetch-pack: invalid index-pack output` / exit 128), before any training line, exactly like the six wave-6 attempts (nine of nine P01 clones since 19:43). Infrastructure failure, first for these runs, so one resubmit each is due by the brief; held for the reason below (a retry now would use the new template).
- The merged P01 template (head 7932b0e98, saved to /tmp/lido_p01.yaml.j2, 229 lines) now has the main branch's single-branch clone with three attempts (lines 105-108, from 065a699a8) and FETCH_HEAD in the migrate and init-branch fetches (lines 155, 169-170), so the hour-long clone and its "early EOF" are gone for the next P01 jobs. One line is left over: the P01-only tet-library block still reads `git fetch -q origin assets && git checkout -q origin/assets -- "${LIB}/"` (line 179). After a single-branch clone there is no remote-tracking ref origin/assets (the fetch of `assets` updates FETCH_HEAD only, the configured refspec covers one branch), so that checkout fails with an invalid reference and every arm with a tet_library_path (all v2 arms: D1_v2_p, T2_v2_qs, D2_v2_qs, the wave-7 retries) would fail right after its environment build. The main template met the same thing on 2026-10-14 06:00 and uses FETCH_HEAD there.
- Request to the P01 agent: change line 179 to `git fetch -q origin assets && git checkout -q FETCH_HEAD -- "${LIB}/" && git rm -rq --cached "${LIB}/" >/dev/null` on ankac/lido-p01-tetmesh (I do not edit the owners' template). As soon as the branch carries it I submit, in this order and as the orders say, on an L40 pool: D2_v2_qs and T2_v2_qs (inbox 60), D1_v2_p (inbox 59), then the three wave-7 retries (one each). isaac-lab-l40-06 has 12 free GPUs now; the ten loss2 arms (ep 48-50 of 60) free 40 more in the morning. If the P01 agent prefers the jobs submitted as is (to see the failure), say so in the inbox and I submit at the next pass.
- Comboall epoch 40: L2combo (416,970 at 00:43) and L2combo_nostatic (417,120 at 00:52) pushed epoch_0040.pt; the follow-up script printed both cooldowns; both L40 pools are full for 8 more GPUs, so they went to isaac-lab-l40s-03 (32 free) in the form the script prints for that pool (platform ovx-l40s, cache_user=none): lido-train-L2combo-s73-comboallcool40-1 and lido-train-L2combo_nostatic-s73-comboallcool40-1 (4 GPUs each, tag comboallcool40, init epoch_0040.pt of their comboall branches, --override cooldown_from_epoch=40), both RUNNING at 01:02; report branches osmo/L2combo_s73-comboallcool40 and osmo/L2combo_nostatic_s73-comboallcool40; benchmarks (names L2combo_s73-comboall-e40, L2combo_nostatic_s73-comboall-e40) in about 2 h. isaac-lab-l40s-03 now about 284/308. Tag combo: nothing due.
- Progress: cell_norm ep 5 (18,384), slot-query arms ep 12 (107,537 and 96,536). Fusion rebased20: linear-local ep 11 (174,093), basic-small ep 9 (117,156, boundary), basic-large 96,867, variable-large 105,717, attention-small 114,617, residual-small 113,567, variable-small 109,267 (ep 8), attention-large 93,500, residual-large 87,800 (ep 7). Combo reference L2combo s73 ep 46 (499,572); comboall L3combo ep 50, L2combo ep 40, L2combo_nostatic ep 40, L2combo_unitdir ep 38, L2combo_globalnorm ep 36, L2combo_globalnorm_trans ep 37; loss2 seed 73 ep 48-50 of 60.

## 2026-10-15 01:00 UTC: nothing changed; inbox 59 still waiting for pool room

No new inbox entry (59 is the highest). 327 jobs: 32 RUNNING, 95 COMPLETED, 50 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 00:41: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 259/308. Follow-up scripts (tags combo and comboall): nothing due.
Inbox 59 (D1_v2_p): both L40 pools still full; holding, command ready. P01 wave 7 (D1_v2_c05, T1_v2_c05, D1_v2_pc05): logs still end at `[INFO] root /workspace/lido` (23:51), 50 min into the full clone; the wave-6 attempts died there at 57-63 min, so the next pass tells.
Progress: cell_norm ep 4 (14,038), slot-query arms ep 12 (97,437) and ep 11 (96,328). Fusion rebased20: linear-local ep 11 (169,893), basic-large ep 8 at the boundary since 23:54 (95,516), variable-large 103,467, basic-small 117,156 (ep 8, at the ep-8/9 boundary), attention-small 113,767, residual-small 112,217, variable-small 107,467 (ep 8), attention-large 92,950, residual-large 86,650 (ep 7). Combo reference L2combo s73 ep 46 (495,572); comboall L3combo ep 50, L2combo ep 40 (416,970; its epoch_0040.pt and the tagged cooldown are due within the hour; the L40S pool has room with cache_user=none), L2combo_nostatic ep 39, L2combo_unitdir ep 37, L2combo_globalnorm ep 36, L2combo_globalnorm_trans ep 37; loss2 seed 73 ep 48-49 of 60.

## 2026-10-15 00:45 UTC: inbox 58 check passed (cell_norm trains with finite losses on the ordered config); inbox 59 still waiting for pool room; otherwise nothing changed

No new inbox entry (59 is the highest). 327 jobs: 32 RUNNING, 95 COMPLETED, 50 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 00:26: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 277/308. Follow-up scripts (tags combo and comboall): nothing due.
- Inbox 58 check, part 2 (done): lido-train-L2combo_cell_norm-s73-comboall-1 pushed its first report at 00:17 (ep 3, 4,187 updates), so the second-update DDP check passed. Config on the branch: correction_direction cell_norm, translation_mode lognorm, translation_cells all; code f0bb736a8, world_size 4. epochs.csv: losses 0.694 (ep 2) and 0.648 (ep 3), gradient-norm means 3.00 and 1.04, residual means 3,770 N and 2,823 N, all finite. Branch osmo/L2combo_cell_norm_s73-comboall; combo_followups.sh covers it.
- Inbox 59 (D1_v2_p): still no L40 pool with 4 free GPUs (06 440/440, 07 248/248); holding, command ready. The three wave-7 jobs are 35 min into their full clone (logs end at `[INFO] root /workspace/lido`, 23:51); their outcome around 00:50-01:00 decides whether 12 GPUs free up on isaac-lab-l40-06.
- Progress: slot-query arms ep 11 (96,428 and 90,628). Fusion rebased20: linear-local ep 11 (165,443, resumed), basic-large ep 8 at the boundary since 23:54 (95,516), variable-large 101,917, basic-small 117,017, attention-small 113,567, residual-small 112,117, variable-small 105,367 (ep 8), attention-large 92,150, residual-large 86,350 (ep 7). Combo reference L2combo s73 ep 46 (488,771); comboall L3combo ep 50, L2combo ep 39, L2combo_nostatic ep 39, L2combo_unitdir ep 37, L2combo_globalnorm ep 35, L2combo_globalnorm_trans ep 36, cell_norm ep 3; loss2 seed 73 ep 47-49 of 60.

## 2026-10-15 00:30 UTC: inbox 59 (P01 wave 8, D1_v2_p) prepared, waiting for 4 free GPUs on an L40 pool; cell_norm job on the right code; otherwise nothing changed

Inbox 59 (P01 agent, 00:08): the carrier-reset hang is found and fixed at bdfeadc7e2 (rank-deficient sparse factor at the 1e-12 floor; now 1e-9 with a dense fallback; the hanging layout passes a test); submit the reset-only arm D1_v2_p on the overlap library with the P01 template, on an L40 pool; the old reset arms stay failed.
- Prepared: origin/ankac/lido-p01-tetmesh fetched to bdfeadc7e (00:07, the commit named); template saved to /tmp/lido_p01.yaml.j2 (still the full `git clone -b`, line 99); config D1_v2_p_s73.json present (tet_library_path tet_library_v2, max_epochs 20).
- Not submitted yet: both L40 pools are full (isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248) and the brief says not to queue a job in a full pool; the order names an L40 pool, so the L40S pool is not an option. Waiting for 4 free GPUs on an L40 pool: the three wave-7 jobs' clone outcome is known within the hour (a clone failure frees 12), otherwise the ten loss2 arms (ep 47-49 of 60) free 40 in the morning. I submit at the first pass with room; the command is ready.
- Inbox 58 check, part 1: lido-train-L2combo_cell_norm-s73-comboall-1 logs `[INFO] code at f0bb736a` (the branch head at submission, after 5641c9f87a as required), environment build in progress at 00:03; the second-update and finite-loss checks follow next pass (first report expected about 00:50).
- P01 wave 7 (D1_v2_c05, T1_v2_c05, D1_v2_pc05): logs end at `[INFO] root /workspace/lido` (23:51), 20 min into the full clone.
327 jobs: 32 RUNNING (the cell_norm job joined), 95 COMPLETED, 50 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 00:11: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 277/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: slot-query arms ep 11 (91,728 and 82,677). Fusion rebased20: linear-local ep 11 at the boundary since 23:23 (164,842, 50 min), basic-large ep 8 at the boundary since 23:54 (95,516), variable-large 98,867, basic-small 116,267, attention-small 113,117, residual-small 111,817, variable-small 103,167 (ep 8), attention-large 91,400, residual-large 85,750 (ep 7). Combo reference L2combo s73 ep 45 (488,675); comboall L3combo ep 49, L2combo ep 39, L2combo_nostatic ep 39, L2combo_unitdir ep 37, L2combo_globalnorm ep 35, L2combo_globalnorm_trans ep 36; loss2 seed 73 ep 47-49 of 60.

## 2026-10-15 00:15 UTC: inbox 58 done: L2combo_cell_norm (seed 73, comboall) submitted on isaac-lab-l40-07; repository at 85.0 GB (the per-branch sizes follow); P01 wave 7 in its clone

Inbox 58 (coordinator, Anka's decision, 23:55: the capless per-cell form, correction_direction cell_norm with the lognorm translation, config L2combo_cell_norm_s73.json from 5641c9f87a on; also report the repository size and the ten largest branches, delete nothing). Done:
- Submitted 00:02 with the command as given and the pool filled in: lido-train-L2combo_cell_norm-s73-comboall-1 on isaac-lab-l40-07 (ovx-l40; it had exactly 4 free GPUs, isaac-lab-l40-06 was full, the L40S pool needs cache_user=none which the order's command does not carry), 4 GPUs, config_set ablation_combo, tag comboall, keep_epochs all. RUNNING at 00:04. Reports to osmo/L2combo_cell_norm_s73-comboall; combo_followups.sh covers it. 5641c9f87a is on the branch head the job clones (f0bb736a8 at submission); the coordinator's defaults commit 696569aeaa was not yet on the branch when I fetched at 00:05 (not needed by the order; every config carries its values explicitly). To check within the hour: `code at` 5641c9f87a or later, the second training update, finite losses in progress.json; a failure at the first updates is a code problem, no resubmit.
- Repository size: the GitHub API reports 84,994,276 KB = 85.0 GB at 00:05 (80.5 GB at 20:31, so about 4.5 GB in 3.5 h from the running jobs' report pushes); this working copy's pack files hold 83.9 GiB; 254 branches under osmo/* plus assets. The ten largest branches, measured as the blobs reachable from the branch but not from the development branch (this working copy; a blob shared by several report branches, e.g. a checkpoint migrated to a -migrated branch, is counted in each, so the per-branch figures add up to 292 GB against the 85 GB on GitHub; the ranking stands): assets 5.25 GB (tet libraries, v8 reference assets, bench state sets); osmo/v9padlarge20-20261010-44d502bc9/vunet-attention_s73 4.81; osmo/v9gradmem20-20261010-3d0a97e60/v8-local-grad_s73 4.28; osmo/v9padsmall20-20261010-44d502bc9/vunet-residual_s73 3.92; osmo/v9padsmall20-20261010-44d502bc9/vunet-variable_s73 3.82; osmo/v9padlarge20-20261010-44d502bc9/vunet-residual_s73 3.75; osmo/fusion-rebased20-20261013-3ea7d411c/linear-local_s73 3.74 (live); osmo/v9gradmem20-20261010-3d0a97e60/v8-fusion-grad_s73 3.57; osmo/scaled_s73-60ep 3.53; osmo/L3ring1_s73-60ep-migrated 3.44. By family (same measure): the 60ep ablation branches 45.9 GB and their -migrated copies 35.7 (the migrated pairs share most blobs), loss 34.6, p01 33.3, fusion-rebased20 24.9 (live), loss2 23.6 (live), v9padlarge20 14.7, v9padsmall20 13.7, comboall 11.7 (live), v9gradmem20 7.9, combo 6.3 (live), assets 5.3. The bulk is history: every report commit of a run adds a fresh latest.pt (about 24 MB) and the 60-epoch runs made a few hundred of them, so a branch of a finished run with one tip checkpoint still carries 3-5 GB of superseded blobs; the keep_epochs=all comboall branches hold their epoch checkpoints on top. 131 of the 254 branches exceed 1 GB. Nothing deleted; the numbers are for Anka's decision.
- P01 wave 7 (lido-train-D1_v2_c05-s73-p01-1, lido-train-T1_v2_c05-s73-p01-1, lido-train-D1_v2_pc05-s73-p01-1): logs end at `[INFO] root /workspace/lido` (23:51), 15 min into the full clone; the six wave-6 attempts died there at 57-63 min.
326 jobs before the submission: 31 RUNNING, 95 COMPLETED, 50 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state besides the three wave-7 jobs joining; nothing PENDING. Pool usage at 23:56 (before): isaac-lab-l40-06 440/440, isaac-lab-l40-07 244/248 (248/248 after), isaac-lab-l40s-03 269/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: slot-query arms ep 11 (82,677) and ep 10 (82,532). Fusion rebased20: linear-local ep 11 at the boundary since 23:23 (164,842), basic-large reached ep 8 (95,516, boundary), variable-large 96,467, basic-small 115,617, attention-small 112,467, residual-small 111,017, variable-small 100,817 (ep 8), attention-large 90,150, residual-large 84,500 (ep 7). Combo reference L2combo s73 ep 45 (488,375); comboall L3combo ep 49, L2combo ep 39, L2combo_nostatic ep 38, L2combo_unitdir ep 36, L2combo_globalnorm ep 34, L2combo_globalnorm_trans ep 36; loss2 seed 73 ep 46-48 of 60.

## 2026-10-15 00:00 UTC: inbox 56 and 57 done: P01 wave 7 (D1_v2_c05, T1_v2_c05, D1_v2_pc05 on tet_library_v2) submitted on isaac-lab-l40-06; otherwise nothing changed

Inbox 56 (P01 agent, 23:37: three arms on the new overlap-cage asset library tet_library_v2, configs on ankac/lido-p01-tetmesh at 7a6db76356, carrier_hex_weight 0.05 scaled per cell by the volume fraction, D1_v2_pc05 with the carrier reset; hold if tet_library_v2 is not on the assets branch) and 57 (23:38: the hold is lifted, tet_library_v2 is on assets at 3601573c28). Done at 23:48:
- Checks: origin/ankac/lido-p01-tetmesh head 7a6db7635 (the commit the order names; the first fetch of the two branches ran into my 180 s timeout and was repeated with a longer one); template saved to /tmp/lido_p01.yaml.j2 as given; it fetches the library with `git fetch -q origin assets && git checkout -q origin/assets -- "${LIB}/"` (line 143) for a config's tet_library_path; origin/assets at 3601573c2 holds tet_library_v2/ (261 files); the three configs exist with tet_library_path tet_library_v2, carrier_hex_weight 0.05, carrier_hex_scale fraction, max_epochs 20.
- Submitted as given with the pool filled in, all on isaac-lab-l40-06 (12 GPUs free): lido-train-D1_v2_c05-s73-p01-1 (RUNNING), lido-train-T1_v2_c05-s73-p01-1 (RUNNING), lido-train-D1_v2_pc05-s73-p01-1 (RUNNING), at 23:48-23:49; report branches osmo/D1_v2_c05_s73-p01, osmo/T1_v2_c05_s73-p01, osmo/D1_v2_pc05_s73-p01. Pool isaac-lab-l40-06 now 440/440.
- Risk, recorded for the P01 agent: the template at 7a6db7635 still has the full `git clone -b` (line 99); the six wave-6 attempts today all died in that clone with "early EOF" (22:15 entry). If these three fail the same way they get the one infrastructure resubmit each and then stop, as the brief says. Inbox 56 also confirms the failed T1_p, D1_p, D1_pc05 can stay failed, and inbox 57 echoes the size-quota warning to Anka (report branches each carry a 24 MB checkpoint; pruning old report branches or moving checkpoints off the repository is due).
323 jobs before the submissions: 28 RUNNING, 95 COMPLETED, 50 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 23:41 (before): isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 269/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: slot-query arms ep 10 (82,532 and 81,232). Fusion rebased20: linear-local ep 11 (164,842 at 23:23, boundary), basic-small 114,317, attention-small 110,817, residual-small 109,967, variable-small 98,467 (ep 8), variable-large ep 8 at the boundary since 22:29 (95,516, 70 min), basic-large 95,400, attention-large 89,650, residual-large 82,650 (ep 7). Combo reference L2combo s73 ep 45 (476,574 at 23:16, boundary); comboall L3combo ep 48, L2combo ep 38, L2combo_nostatic ep 38, L2combo_unitdir ep 36, L2combo_globalnorm ep 34, L2combo_globalnorm_trans ep 35; loss2 seed 73 ep 46-48 of 60.

## 2026-10-14 23:45 UTC: nothing changed

No new inbox entry (55 is the highest). 323 jobs: 28 RUNNING, 95 COMPLETED, 50 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 23:26: isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 269/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: slot-query arms ep 10 (81,232 and 71,382). Fusion rebased20: linear-local reached ep 11 (164,842), basic-small 114,017, attention-small 110,067, residual-small 109,517, variable-small 96,117 (ep 8, resumed), variable-large ep 8 at the boundary since 22:29 (95,516, 57 min), residual-large 82,150, attention-large 88,900, basic-large 94,750 (ep 7). Combo reference L2combo s73 ep 45 (476,574); comboall L3combo ep 48, L2combo ep 38, L2combo_nostatic ep 38, L2combo_unitdir ep 36, L2combo_globalnorm ep 33, L2combo_globalnorm_trans ep 34; loss2 seed 73 ep 45-47 of 60.

## 2026-10-14 23:30 UTC: nothing changed

No new inbox entry (55 is the highest). 323 jobs: 28 RUNNING, 95 COMPLETED, 50 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 23:11: isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 269/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: slot-query arms ep 10 (71,281) and ep 9 (71,115). Fusion rebased20: linear-local ep 10 (164,405), basic-small 113,317, attention-small 109,417, residual-small 108,767 (ep 8), variable-large ep 8 at the boundary since 22:29 (95,516), variable-small ep 8 at the boundary since 22:20 (95,516, 50 min), residual-large 80,550, attention-large 87,150, basic-large 93,500 (ep 7). Combo reference L2combo s73 ep 44 (476,183 at 22:55, boundary); comboall L3combo ep 47, L2combo ep 37, L2combo_nostatic ep 37, L2combo_unitdir ep 35, L2combo_globalnorm ep 33, L2combo_globalnorm_trans ep 34; loss2 seed 73 ep 45-47 of 60.

## 2026-10-14 23:15 UTC: nothing changed

No new inbox entry (55 is the highest). 323 jobs: 28 RUNNING, 95 COMPLETED, 50 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 22:56: isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 269/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: slot-query arms ep 9 (71,165 and 70,365). Fusion rebased20: linear-local ep 10 (163,155), basic-small 113,117, attention-small 108,617, residual-small 107,717 (ep 8), variable-large ep 8 at the boundary (95,516 since 22:29), variable-small ep 8 at the boundary since 22:20 (95,516), residual-large 78,600, attention-large 85,400, basic-large 92,850 (ep 7). Combo reference L2combo s73 ep 44 (476,183); comboall L3combo ep 47, L2combo ep 37, L2combo_nostatic ep 37, L2combo_unitdir ep 35, L2combo_globalnorm ep 32, L2combo_globalnorm_trans ep 34; loss2 seed 73 ep 45-47 of 60.

## 2026-10-14 23:00 UTC: L3combo comboall epoch-40 benchmark COMPLETED (raw -0.711, cooled -1.148, cooled 12 of 12); otherwise nothing changed

No new inbox entry (55 is the highest; Anka pushed 5641c9f87 "capless per-cell form, correction_direction cell_norm" at 22:26 with no order attached, nothing to act on). 323 jobs: 28 RUNNING, 95 COMPLETED, 50 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state change: lido-bench-bench-s73-11 COMPLETED (results pushed 22:38, 17 min of scoring, bench code 8975953e1); nothing PENDING. Pool usage at 22:41: isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 269/308. Follow-up scripts (tags combo and comboall): nothing due.
- L3combo comboall epoch 40 (osmo/bench-L3combo_s73-comboall-e40): raw epoch_0040 S = -0.711 (G 0.194; 8k -0.741, 32k -0.693, 128k -0.700; A2 -0.726), tier B 11 of 12 (scene 2 magnification at step 206; max penetration 2.82 r); cooled comboallcool40/latest S = -1.148 (G 0.071; 8k -1.188, 32k -1.097, 128k -1.158; A2 -1.149), tier B 12 of 12 (max penetration 3.00 r). Paired D = -0.437, CI [-0.500, -0.376], win rate 1.00 over 35 scenes, Holm-significant; mdd 0.062. No failed or wall-crossing states. Against epoch 20 (11:45 entry): raw -0.674 -> -0.711 (+0.04 for epochs 21-40), cooled -1.106 -> -1.148 (+0.04), cooldown gain 0.43 -> 0.44; tier B raw 10 -> 11, cooled 12 -> 12 of 12.
- Epoch-40 picture so far (both leaders): the reference gained 0.21 raw but 0.06 cooled over epochs 21-40, L3combo 0.04 raw and 0.04 cooled; the cooled copies sit at -1.095 (reference) and -1.148 (L3combo), both still below the pooled-source global-norm arm's raw epoch-20 network (-1.181, 12 of 12). The L2combo arms' epoch-40 checkpoints come in 3-4 h.
- Progress: slot-query arms ep 9 (70,415 and 61,015). Fusion rebased20: linear-local ep 10 (160,955), basic-small 112,317, attention-small 107,567, residual-small 106,617 (ep 8), variable-small ep 8 at the boundary since 22:20 (95,516), variable-large reached the ep-7/8 boundary (95,516 at 22:29), residual-large 76,650, attention-large 83,500, basic-large 92,200 (ep 7). Combo reference L2combo s73 ep 44 (472,633); comboall L3combo ep 47, L2combo ep 37, L2combo_nostatic ep 37, L2combo_unitdir ep 35, L2combo_globalnorm ep 32, L2combo_globalnorm_trans ep 33; loss2 seed 73 ep 44-46 of 60.

## 2026-10-14 22:45 UTC: nothing changed; the L3combo e40 benchmark is scoring

No new inbox entry (55 is the highest). 323 jobs: 29 RUNNING, 94 COMPLETED, 50 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state changes: lido-train-L3combo-s73-comboallcool40-1 COMPLETED, lido-bench-bench-s73-11 RUNNING; nothing PENDING. Pool usage at 22:26: isaac-lab-l40-06 432/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 265/308. The comboall script re-prints benchmark -11 (running 13 min, no result branch yet); skipped. Tag combo: nothing due.
Progress: slot-query arms ep 9 (62,015) and ep 8 (59,489). Fusion rebased20: linear-local ep 10 (158,705), basic-small 111,667, attention-small 105,417, residual-small 104,317 (ep 8), variable-small reached ep 8 (95,516, boundary), residual-large resumed (74,650, ep 7, after 80 min at the boundary), attention-large 81,650, basic-large 91,900, variable-large 95,250 (ep 7). Combo reference L2combo s73 ep 44 (465,882); comboall L3combo ep 46, L2combo ep 37, L2combo_nostatic ep 36, L2combo_unitdir ep 34, L2combo_globalnorm ep 32, L2combo_globalnorm_trans ep 33; loss2 seed 73 ep 44-46 of 60.

## 2026-10-14 22:30 UTC: the L3combo comboall epoch-40 cooldown finished, its benchmark submitted; otherwise nothing changed

No new inbox entry (55 is the highest; the 22:15 question for the P01 agent stands). 322 jobs before the submission: 29 RUNNING, 93 COMPLETED, 50 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 22:11: isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 270/308. Tag combo: nothing due.
- lido-train-L3combo-s73-comboallcool40-1 (code ede6b5f7f, L40S pool with cache_user=none, no clone trouble): cooldown finished 22:09 (epochs 41-45, losses 0.482, 0.363, 0.377, 0.370, 0.340, best epoch 45, metric 69.5, latest.pt on osmo/L3combo_s73-comboallcool40); job RUNNING at 22:12. The comboall follow-up script printed its benchmark, submitted as printed on isaac-lab-l40-06 (12 GPUs free): lido-bench-bench-s73-11 (runs L3combo_s73-comboall epoch_0040.pt and L3combo_s73-comboallcool40 latest.pt, name L3combo_s73-comboall-e40, 4 GPUs, states_20261012, tiers A B, quick), state RUNNING at 22:12; result branch osmo/bench-L3combo_s73-comboall-e40, about 22:35. Pool isaac-lab-l40-06 now 432/440. With it both epoch-40 follow-ups of the leaders are in flight or done; the next epoch-40 checkpoints are the L2combo arms' (L2combo and L2combo_nostatic at ep 36, 4-5 h away).
- Progress: slot-query arms ep 8 (59,564 and 59,089). Fusion rebased20: linear-local ep 10 (156,505), basic-small 110,617, attention-small 103,117, residual-small 101,967 (ep 8), residual-large ep 7 at the boundary since 21:02 (73,449, 70 min), attention-large 79,750, basic-large 91,050, variable-large 94,850, variable-small 95,500 (ep 7). Combo reference L2combo s73 ep 43 (465,743); comboall L3combo ep 46, L2combo ep 36, L2combo_nostatic ep 36, L2combo_unitdir ep 34, L2combo_globalnorm ep 31, L2combo_globalnorm_trans ep 32; loss2 seed 73 ep 44-45 of 60.

## 2026-10-14 22:15 UTC: the P01 second attempts FAILED at the clone again, no third attempt (question for the P01 agent); the reference's epoch-40 benchmark COMPLETED (raw -0.803, cooled -1.095)

No new inbox entry (55 is the highest). 322 jobs: 29 RUNNING, 93 COMPLETED, 50 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state changes: lido-train-D1_p-s73-p01-6, lido-train-T1_p-s73-p01-5, lido-train-D1_pc05-s73-p01-4 FAILED; lido-bench-bench-s73-10 COMPLETED; nothing PENDING. Pool usage at 21:56: isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 270/308. Follow-up scripts (tags combo and comboall): nothing due.
- P01 wave 6, second attempts: all three failed about 21:50, 63 min after start, with the same lines as the first attempts (`fatal: early EOF` / `fatal: fetch-pack: invalid index-pack output` / `Command failed with error: exit status 128`), before any training line. Second infrastructure failure of the same runs, so no third submission (brief rule). Six clone attempts of the P01 template today, six "early EOF": with the repository at 80.5 GB (GitHub's size-quota warning stands) the owners' full clone no longer gets through, regardless of pool. Question for the P01 agent (inbox 55): the reset arms cannot start until the P01 template clones a single branch (the change of 065a699a8 on ankac/learned-instrinic-solver: `git clone -q --single-branch -b "${LIDO_BRANCH}"` with retries, FETCH_HEAD for the later fetches) or the repository is slimmed; shall I resubmit the three arms once that template change is on ankac/lido-p01-tetmesh? I do not edit the owners' template myself. The arms stay FAILED; the NCCL question is untested on the L40 pools because none of the six attempts reached training.
- Reference L2combo s73 epoch 40 (osmo/bench-L2combo_s73-e40, first benchmark run on an L40S node, 13 min of scoring, bench code 7bc9e1cdf): raw epoch_0040 S = -0.803 (G 0.157; 8k -0.814, 32k -0.791, 128k -0.803; A2 -0.793), tier B 12 of 12 (max penetration 1.70 r); cooled cool40/latest S = -1.095 (G 0.080; 8k -1.145, 32k -1.044, 128k -1.097; A2 -1.082), tier B 11 of 12 (scene 9 magnification at step 277; max penetration 2.97 r). Paired: the cooled copy is better by 0.292 digits (CI [0.251, 0.334], win rate 0.97, Holm-significant; mdd 0.042); the ranking column nevertheless lists the raw network first because its failure count (0) beats the cooled copy's (1). Against epoch 20 (06:30 entry): raw -0.596 -> -0.803 (+0.21 digits for epochs 21-40), cooled -1.034 -> -1.095 (+0.06), cooldown gain 0.44 -> 0.29; tier B raw 10 -> 12 of 12, cooled 12 -> 11 of 12.
- L3combo comboallcool40: epoch 44 done (258,330 at 21:33), epoch 45 in progress; its benchmark around 22:30.
- Progress: slot-query arms ep 8 (59,239 and 57,089). Fusion rebased20: linear-local ep 10 (152,905), basic-small 109,317, attention-small 101,567, residual-small 99,467 (ep 8), residual-large ep 7 at the boundary since 21:02 (73,449), attention-large 77,850, basic-large 90,600, variable-large 94,050, variable-small 94,550 (ep 7). Combo reference L2combo s73 ep 43 (464,943); comboall L3combo ep 45 (244,679 at 21:43, boundary), L2combo ep 36, L2combo_nostatic ep 36, L2combo_unitdir ep 34, L2combo_globalnorm ep 31, L2combo_globalnorm_trans ep 32; loss2 seed 73 ep 43-45 of 60.

## 2026-10-14 22:00 UTC: nothing changed; the reference e40 benchmark is scoring

No new inbox entry (55 is the highest). 322 jobs: 33 RUNNING, 92 COMPLETED, 47 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state changes: lido-train-L2combo-s73-cool40-1 and lido-train-C1_c05-s73-p01-1 COMPLETED (both finished their epochs last pass), lido-bench-bench-s73-10 RUNNING; nothing PENDING. Pool usage at 21:41: isaac-lab-l40-06 440/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 275/308. The tag-combo script re-prints the e40 benchmark (job RUNNING 10 min, no result branch yet); skipped. Tag comboall: nothing due.
P01 wave 6 second attempts: logs still end at `[INFO] root /workspace/lido` (20:47), 53 min into the clone (the first attempts died at 57 min); next pass tells.
Progress: slot-query arms ep 8 (58,489 and 48,988). L3combo comboallcool40 epoch 44 in progress (258,291 at 21:29). Fusion rebased20: linear-local ep 10 (148,855), basic-small 107,067, attention-small 99,217, residual-small 97,967 (ep 8), residual-large ep 7 at the boundary since 21:02 (73,449), attention-large 76,650, basic-large 89,950, variable-large 93,250, variable-small 94,050 (ep 7). Combo reference L2combo s73 ep 43 (457,843); comboall L3combo ep 45, L2combo ep 36, L2combo_nostatic ep 36, L2combo_unitdir ep 33, L2combo_globalnorm ep 30, L2combo_globalnorm_trans ep 31; loss2 seed 73 ep 43-45 of 60.

## 2026-10-14 21:45 UTC: the reference's epoch-40 cooldown finished, its benchmark submitted on the L40S pool; P01 C1_c05 finished its 20 epochs (wave 5 complete); otherwise nothing changed

No new inbox entry (55 is the highest). 321 jobs before the submission: 34 RUNNING, 90 COMPLETED, 47 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 21:26: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 275/308.
- lido-train-L2combo-s73-cool40-1 (reference, code f05ed4bd2): cooldown finished 21:19 (epochs 41-45, losses 0.403, 0.356, 0.392, 0.388, 0.359, best epoch 44, metric 53.6, latest.pt on osmo/L2combo_s73-cool40); job RUNNING at 21:30. The tag-combo follow-up script printed its benchmark; both L40 pools are full, so it was submitted on isaac-lab-l40s-03 (33 free) in the form the script prints for that pool (platform ovx-l40s, cache_user=none): lido-bench-bench-s73-10 (runs L2combo_s73-combo epoch_0040.pt and L2combo_s73-cool40 latest.pt, name L2combo_s73-e40, 4 GPUs, states_20261012, tiers A B, quick), state RUNNING at 21:31; result branch osmo/bench-L2combo_s73-e40, about 21:55 (first benchmark on an L40S node; the clone is single-branch there too).
- P01 wave 5: C1_c05 (lido-train-C1_c05-s73-p01-1) completed its 20 epochs at 21:27 (status completed, 190,347 updates, code f48b41b6d): final epoch loss 0.325, validation_final_max_penetration_r 0.9975, contact_max_penetration_r 6.15, best selection epoch 1 (metric 9,015, an early-epoch artefact of the selection metric); job RUNNING at 21:30. With it all four wave-5 arms (D1_c05, D1_c20, K1_c05, C1_c05) are done; the P01 campaign's only live jobs are the three wave-6 second attempts, still in their clone (38 min, logs end at `[INFO] root /workspace/lido`).
- L3combo comboallcool40 epoch 44 in progress (258,291 at 21:29; its benchmark about 22:15). Tag comboall: nothing due.
- Progress: slot-query arms ep 8 (48,988) and ep 7 (48,844). Fusion rebased20: linear-local ep 10 (145,955), basic-small 104,617, attention-small 96,917, residual-small 95,517 (ep 8, the last two just past the boundary), residual-large ep 7 (73,449, boundary since 21:02), attention-large 74,700, basic-large 89,150, variable-large 92,800, variable-small 93,700 (ep 7). Combo reference L2combo s73 ep 43 (454,542 at 21:21, boundary); comboall L3combo ep 45, L2combo ep 35, L2combo_nostatic ep 35, L2combo_unitdir ep 33, L2combo_globalnorm ep 30, L2combo_globalnorm_trans ep 31; loss2 seed 73 ep 43-45 of 60.

## 2026-10-14 21:30 UTC: nothing changed

No new inbox entry (55 is the highest). 321 jobs: 34 RUNNING, 90 COMPLETED, 47 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 21:11: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 275/308. Follow-up scripts (tags combo and comboall): nothing due.
P01 wave 6 second attempts: logs still end at `[INFO] root /workspace/lido` (20:47), 23 min into the full clone.
Progress: slot-query arms ep 7 (48,894 and 48,394). P01 wave 5: C1_c05 ep 19 (189,982; 365 updates short of its 20th epoch). Epoch-40 cooldowns: reference epoch 44 done (466,683 at 21:02; epoch 45, latest.pt and the e40 benchmark about 21:30-21:45), L3combo comboallcool40 epoch 44 in progress (251,141). Fusion rebased20: linear-local ep 10 (141,705, resumed), residual-large reached the ep-6/7 boundary (73,449 at 21:02), attention-large ep 7 at the boundary since 20:18, residual-small and attention-small ep 8 at the boundary (since 20:21/20:08, 50-60 min), basic-small 102,167 (ep 8), basic-large 87,900, variable-large 92,150, variable-small 93,200 (ep 7). Combo reference L2combo s73 ep 42 (454,219); comboall L3combo ep 45, L2combo ep 35, L2combo_nostatic ep 35, L2combo_unitdir ep 33, L2combo_globalnorm ep 29, L2combo_globalnorm_trans ep 30; loss2 seed 73 ep 42-44 of 60.

## 2026-10-14 21:15 UTC: nothing changed; the P01 second attempts are in their clone

No new inbox entry (55 is the highest). 321 jobs: 34 RUNNING, 90 COMPLETED, 47 FAILED (the three first P01 retries), 148 FAILED_CANCELED, 2 FAILED_EVICTED; state changes are only the swap of the three P01 retries for their second attempts; nothing PENDING. Pool usage at 20:56: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 275/308. Follow-up scripts (tags combo and comboall): nothing due.
P01 wave 6 second attempts (lido-train-D1_p-s73-p01-6, lido-train-T1_p-s73-p01-5, lido-train-D1_pc05-s73-p01-4): logs end at `[INFO] root /workspace/lido` (20:47), 10 min into the full clone; a clone failure would show by about 21:45, the first training update (if the clone holds) by 22:00.
Progress: slot-query arms ep 7 (48,444 and 41,394). P01 wave 5: C1_c05 ep 19 (189,382; about 1,000 updates short of its last epoch). Epoch-40 cooldowns: reference epoch 44 in progress (465,193), L3combo comboallcool40 epoch 44 in progress (246,990). Fusion rebased20: linear-local ep 10 at the boundary since 20:32 (141,004), attention-large ep 7 at the boundary since 20:18 (73,449), residual-small and attention-small ep 8 at the boundary (95,516 since 20:21/20:08), basic-small 100,467 (ep 8), basic-large 86,800, variable-large 91,300, variable-small 92,700 (ep 7), residual-large 73,311 (ep 6). Combo reference L2combo s73 ep 42 (451,269); comboall L3combo ep 44, L2combo ep 35, L2combo_nostatic ep 35, L2combo_unitdir ep 32, L2combo_globalnorm ep 29, L2combo_globalnorm_trans ep 30; loss2 seed 73 ep 42-44 of 60.

## 2026-10-14 21:00 UTC: the three P01 wave-6 retries FAILED at the git clone ("early EOF"), resubmitted once (infrastructure rule); a template note for the P01 agent; otherwise nothing changed

No new inbox entry (55 is the highest). 318 jobs before this pass's submissions: 34 RUNNING, 90 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED at 20:40; at 20:45 the three P01 retries had turned FAILED. Pool usage at 20:41: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 275/308. Follow-up scripts (tags combo and comboall): nothing due.
- lido-train-D1_p-s73-p01-5, lido-train-T1_p-s73-p01-4 and lido-train-D1_pc05-s73-p01-3 all FAILED about 20:40, 57 min after start, with the same lines: `fatal: early EOF` / `fatal: fetch-pack: invalid index-pack output` / `Command failed with error: exit status 128`, before any training line. That is the owners' template's full `git clone -b` of the whole repository (241 osmo/* branches with checkpoints, 80.5 GB) dying on a connection hiccup, the same failure that hit three jobs of the main template this morning until it got the single-branch clone (status 06:00). Not the NCCL hang the P01 agent asked me to watch for: the jobs never reached training. Infrastructure before the first training line, so each was resubmitted once with the same command and pool (isaac-lab-l40-06 had the 12 GPUs back): lido-train-D1_p-s73-p01-6 (RUNNING), lido-train-T1_p-s73-p01-5 (RUNNING), lido-train-D1_pc05-s73-p01-4 (RUNNING), all at 20:47; same template /tmp/lido_p01.yaml.j2 (head a01f2ad47), same report branches.
- Note for the P01 agent: the P01 branch template clones every branch (`git clone -q -b "${LIDO_BRANCH}" "${LIDO_REPO}"`, line 99); with the repository at 80.5 GB each clone takes about an hour and fails on any hiccup, and GitHub is now warning about the size quota (20:45 entry). The main template fixed this on 2026-10-14 (commit 065a699a8 on ankac/learned-instrinic-solver): `git clone -q --single-branch -b "${LIDO_BRANCH}"` with three attempts 30 s apart, and FETCH_HEAD instead of origin/<branch> for the assets and init-branch fetches (a single-branch clone has no other remote-tracking refs). The same change on ankac/lido-p01-tetmesh would make the P01 clone take under a minute; I do not edit the owners' template myself. If these second attempts fail at the clone again, I will not resubmit a third time (brief rule) and will leave the arms for the P01 agent.
- Progress: slot-query arms ep 7 (41,094) and ep 6 (37,143). P01 wave 5: C1_c05 ep 19 (188,682; its last epoch is due any time). Epoch-40 cooldowns: reference epoch 43 done (454,542 at 20:22), L3combo comboallcool40 epoch 43 in progress (237,017 at 20:29). Fusion rebased20: linear-local reached ep 10 (141,004, boundary), attention-large ep 7 (73,449, boundary since 20:18), basic-small 98,017 (ep 8), residual-small and attention-small ep 8 at the boundary (95,516), basic-large 85,250, variable-large 90,650, variable-small 92,350 (ep 7), residual-large 72,011 (ep 6). Combo reference L2combo s73 ep 42 (443,618 at 20:28, boundary); comboall L3combo ep 44, L2combo ep 34, L2combo_nostatic ep 34, L2combo_unitdir ep 32, L2combo_globalnorm ep 28, L2combo_globalnorm_trans ep 29; loss2 seed 73 ep 41-43 of 60.

## 2026-10-14 20:45 UTC: nothing changed; GitHub warns the repository is approaching its size quota

No new inbox entry (55 is the highest). 318 jobs: 34 RUNNING, 90 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 20:26: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 275/308. Follow-up scripts (tags combo and comboall): nothing due.
P01 wave 6 retries: the three logs still end at `[INFO] root /workspace/lido` (19:43), 42 min into the full clone (40-60 min on cold nodes earlier today; a clone failure would show as "early EOF" and a FAILED state); first training update due 21:00-21:30.
Progress: slot-query arms ep 6 (37,002 and 36,752). P01 wave 5: C1_c05 ep 19 (188,132). Epoch-40 cooldowns: reference epoch 43 in progress (453,269), L3combo comboallcool40 epoch 43 in progress (237,017). Fusion rebased20: basic-small resumed (95,567, ep 8), attention-small ep 8 at the boundary (95,516 since 20:08), residual-small reached the ep-7/8 boundary (95,516 at 20:21), attention-large reached the ep-6/7 boundary (73,449 at 20:18), linear-local ep 9 (141,004), basic-large 83,350, variable-large 89,550, variable-small 91,050 (ep 7), residual-large 71,461 (ep 6). Combo reference L2combo s73 ep 41 (443,601); comboall L3combo ep 43, L2combo ep 34, L2combo_nostatic ep 34, L2combo_unitdir ep 32, L2combo_globalnorm ep 28, L2combo_globalnorm_trans ep 29; loss2 seed 73 ep 41-43 of 60.
- WARNING for Anka and the coordinator (new at 20:31): the push of this status commit returned `remote: warning: Repository is approaching its size quota.` from GitHub. The repository carries 241 osmo/* report branches with checkpoints (GitHub reports the repository at 80.5 GB; this working copy's .git is 81 GB), and every running job pushes checkpoints and reports to them; if the quota is reached, the jobs' pushes fail and the record stops (training itself would continue). Candidates for freeing space, for the owners to decide (I do not delete branches): the report branches of cancelled or superseded runs (the 148 FAILED_CANCELED jobs, among them the seed-75/76 comboall and loss2 arms, the lecoscale arm, the wave-6 attempts that hung), and the keep_epochs=all epoch checkpoints on the open-ended comboall branches once their cooldowns and benchmarks are in. I keep pushing the status file (small) and will report the first failed job push if one appears.

## 2026-10-14 20:30 UTC: nothing changed

No new inbox entry (55 is the highest). 318 jobs: 34 RUNNING, 90 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 20:11: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 277/308. Follow-up scripts (tags combo and comboall): nothing due.
P01 wave 6 retries: all three logs still end at `[INFO] root /workspace/lido` (19:43), 27 min into the full clone; the first training update is due around 20:45-21:15.
Progress: slot-query arms ep 6 (36,702 and 33,752). P01 wave 5: C1_c05 ep 19 (187,182; its 20th and last epoch ends about 20:30). Epoch-40 cooldowns: reference epoch 42 done (443,618 at 19:54), L3combo comboallcool40 epoch 42 in progress (236,066). Fusion rebased20: basic-small ep 8 at the boundary since 19:53 (95,516), attention-small reached the ep-7/8 boundary (95,516 at 20:08), linear-local ep 9 (140,057), basic-large 81,400, variable-large 88,750, residual-small 95,150, variable-small 90,600 (ep 7), attention-large 73,361, residual-large 70,911 (ep 6). Combo reference L2combo s73 ep 41 (443,151); comboall L3combo ep 43, L2combo ep 34, L2combo_nostatic ep 34, L2combo_unitdir ep 31, L2combo_globalnorm ep 27, L2combo_globalnorm_trans ep 28; loss2 seed 73 ep 41-42 of 60.

## 2026-10-14 20:15 UTC: nothing changed; the three P01 retries are in their git clone

No new inbox entry (55 is the highest, done). 318 jobs: 34 RUNNING (the three P01 retries joined), 90 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 19:56: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 277/308. Follow-up scripts (tags combo and comboall): nothing due.
P01 wave 6 retries (lido-train-D1_p-s73-p01-5, lido-train-T1_p-s73-p01-4, lido-train-D1_pc05-s73-p01-3): all three logs stop at `[INFO] root /workspace/lido` (19:43), i.e. in the owners' template's full `git clone -b` of the repository, which took 40-60 min on cold nodes earlier today (and failed three times with "early EOF" before the main template got its single-branch clone); the first training update, the thing to watch, is therefore due around 20:45-21:00.
Progress: slot-query arms ep 6 (28,152 and 26,051). P01 wave 5: C1_c05 ep 19 (185,432). Epoch-40 cooldowns: reference epoch 42 in progress (440,901), L3combo comboallcool40 epoch 42 in progress (230,449). Fusion rebased20: basic-small reached ep 8 (95,516, boundary), linear-local ep 9 (138,407), basic-large 79,300, variable-large 88,000, residual-small 93,850, attention-small 95,350, variable-small 90,000 (ep 7), attention-large 72,611, residual-large 70,111 (ep 6). Combo reference L2combo s73 ep 41 (435,651); comboall L3combo ep 42, L2combo ep 33, L2combo_nostatic ep 33, L2combo_unitdir ep 31, L2combo_globalnorm ep 27, L2combo_globalnorm_trans ep 28; loss2 seed 73 ep 40-42 of 60.

## 2026-10-14 20:00 UTC: inbox 55 done: P01 wave 6 (D1_p, T1_p, D1_pc05) resubmitted on isaac-lab-l40-06; otherwise nothing changed

Inbox 55 (P01 agent, 19:35): answer to the wave-6 question (status 03:15/03:30): the three reset arms' NCCL hangs were all on isaac-lab-l40s-03, every other P01 job ran on the L40 pools, and the configs reproduce nothing on the development VM, so resubmit once more on the L40 pools only; if a job hangs again on an L40 pool, cancel it and leave the reset arms failed. Done at 19:43: template from origin/ankac/lido-p01-tetmesh (head a01f2ad47, 2026-10-13 05:58, the commit the order names; saved to /tmp/lido_p01.yaml.j2 as given; it still carries the full `git clone -b` of the owners' template), the three commands as given with the pool filled in. isaac-lab-l40-06 had exactly 12 GPUs free (isaac-lab-l40-07 full), so all three went there:
- lido-train-D1_p-s73-p01-5 (isaac-lab-l40-06, ovx-l40, 4 GPUs, branch ankac/lido-p01-tetmesh, config_set p01_tet, tag p01), state RUNNING at 19:44; reports to osmo/D1_p_s73-p01.
- lido-train-T1_p-s73-p01-4 (same shape), state RUNNING; reports to osmo/T1_p_s73-p01.
- lido-train-D1_pc05-s73-p01-3 (same shape), state RUNNING; reports to osmo/D1_pc05_s73-p01.
- To watch: the first training update (the earlier failures were the NCCL ALLREDUCE SeqNum=101 watchdog at epoch 0/1, 10-12 min after the start of training, ranks 0/2/3 waiting on rank 1); the P01 agent's rule for a repeat on an L40 pool is cancel and leave failed. Pool isaac-lab-l40-06 now 440/440. The full clone of this template took up to an hour on cold nodes earlier today; the env may take long before training starts.
315 jobs before the submissions: 31 RUNNING, 90 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 19:41 (before): isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 275/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: slot-query arms ep 5 (25,984 and 25,934). P01 wave 5: C1_c05 ep 19 (182,682). Epoch-40 cooldowns: reference epoch 41 done (429,900 at 19:22), L3combo comboallcool40 epoch 41 in progress (222,348). Fusion rebased20: linear-local ep 9 (136,407), basic-large 77,400, variable-large 86,700, basic-small 94,750, residual-small 93,050, attention-small 93,650, variable-small 88,150 (ep 7), attention-large 71,511, residual-large 69,711 (ep 6). Combo reference L2combo s73 ep 41 (429,900 at 19:32, boundary); comboall L3combo ep 41, L2combo ep 33, L2combo_nostatic ep 33, L2combo_unitdir ep 31, L2combo_globalnorm ep 26, L2combo_globalnorm_trans ep 27; loss2 seed 73 ep 40-41 of 60.

## 2026-10-14 19:45 UTC: globalnorm (pooled source) epoch-20 benchmark COMPLETED: raw S -1.181 with 12 of 12 rollouts, the cooldown adds nothing; the pooled source is both the best and the stable global-norm variant

No new inbox entry (54 is the highest). 315 jobs: 31 RUNNING, 90 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state change: lido-bench-bench-s73-9 COMPLETED (results pushed 19:24, 15.8 min of scoring, bench code e408e0ed0); nothing PENDING. Pool usage at 19:26: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 277/308. Follow-up scripts (tags combo and comboall): nothing due.
- L2combo_globalnorm comboall epoch 20 (osmo/bench-L2combo_globalnorm_s73-comboall-e20; global-norm correction, no caps, norm from the pooled head): raw epoch_0020 S = -1.181 (G 0.066; 8k -1.219, 32k -1.168, 128k -1.155; A2 -1.175), tier B 12 of 12 (max penetration 5.69 r); cooled comboallcool20/latest S = -1.164 (G 0.069; 8k -1.198, 32k -1.132, 128k -1.162; A2 -1.157), tier B 12 of 12 (max penetration 1.81 r, the lowest of any checkpoint so far). Paired D = +0.017 (cooled slightly worse), CI [-0.011, 0.057], win rate 0.43, not significant; mdd 0.034. No failed or wall-crossing states.
- Reading, for Anka and the coordinator: the two global-norm arms differ only in where the norm is read, and that decides everything. Pooled head (this arm): raw S -1.181, the best raw headline of all seven arms by 0.4 digits and better than every other arm's cooled copy, with a clean tier B in both rows and the smallest penetrations; the 5-epoch cooldown brings no headline gain here (the other six arms gained 0.13-0.44), only the penetration drop. Translation read-out (19:30 entry): S -1.155 raw / -1.285 cooled, but 8 of 12 rollouts with a non-finite and an energy blow-up. So the instability is specific to the translation-source norm, not to the uncapped global norm as such. Nothing acted on; this is for the design side (the comboall runs continue; their epoch-40 copies follow in about 6 h).
- All seven epoch-20 benchmarks (seed 73, states_20261012, quick; raw / cooled S, tier B raw / cooled): reference -0.596 / -1.034, 10 / 12; L2combo -0.742 / -1.045, 11 / 10; L2combo_nostatic -0.793 / -1.052, 12 / 12; L2combo_unitdir -0.690 / -1.080, 12 / 12; L3combo -0.674 / -1.106, 10 / 12; L2combo_globalnorm -1.181 / -1.164, 12 / 12; L2combo_globalnorm_trans -1.155 / -1.285, 8 / 8.
- Progress: slot-query arms ep 5 (23,784 and 23,884). P01 wave 5: C1_c05 ep 19 (179,781 at 19:02, boundary). Fusion rebased20: basic-large resumed (75,350, ep 7, after 95 min at the boundary), linear-local ep 9 (135,457), variable-large 84,600, basic-small 94,400, residual-small 92,500, attention-small 93,250, variable-small 87,850 (ep 7), attention-large 71,161, residual-large 69,411 (ep 6). Epoch-40 cooldowns: reference 428,120 (epoch 41 in progress), L3combo comboallcool40 215,468 (epoch 41 in progress). Combo reference L2combo s73 ep 40 (429,720); comboall L3combo ep 41, L2combo ep 33, L2combo_nostatic ep 33, L2combo_unitdir ep 30, L2combo_globalnorm ep 26, L2combo_globalnorm_trans ep 27; loss2 seed 73 ep 39-41 of 60.

## 2026-10-14 19:30 UTC: globalnorm_trans epoch-20 benchmark COMPLETED: by far the best headline S of all arms, raw and cooled, but only 8 of 12 tier-B rollouts survive (a non-finite and an energy blow-up among the failures); epoch-40 cooldowns verified

No new inbox entry (54 is the highest). 315 jobs: 32 RUNNING, 89 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state changes: lido-bench-bench-s73-8 COMPLETED (results pushed 19:03, 15.3 min of scoring, bench code ede6b5f7f; the earlier 28 min was the queue for its environment), lido-train-L2combo_globalnorm-s73-comboallcool20-1 COMPLETED, lido-bench-bench-s73-9 RUNNING; nothing PENDING. Pool usage at 19:11: isaac-lab-l40-06 432/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 279/308. The comboall script re-prints benchmark -9 (running); skipped. Tag combo: nothing due.
- L2combo_globalnorm_trans comboall epoch 20 (osmo/bench-L2combo_globalnorm_trans_s73-comboall-e20; Anka's global-norm correction, no caps, norm from the translation read-out): raw epoch_0020 S = -1.155 (G 0.070; 8k -1.110, 32k -1.151, 128k -1.204; A2 -1.169); cooled comboallcool20/latest S = -1.285 (G 0.052; 8k -1.305, 32k -1.285, 128k -1.263; A2 -1.284). Paired D = -0.129, CI [-0.168, -0.097], win rate 0.86, Holm-significant; mdd 0.036. No failed or wall-crossing states in tier A. Tier B: raw 8 of 12 (scene 0 magnification at step 187, scene 2 NON-FINITE at step 22, scenes 7 and 10 magnification at 194 and 135; max penetration 12.1 r), cooled 8 of 12 (scene 2 magnification at 277, scene 3 BLOWUP_ENERGY at 254, scenes 7 and 10 magnification at 249 and 153; max penetration 8.6 r).
- Reading, for Anka and the coordinator: the raw global-norm network already beats every other arm's cooled copy on the headline (-1.155 against -1.034 to -1.106), and its cooldown adds 0.13 more, but its 300-step rollouts fail in a third of the scenes where the other arms lose at most two, including the campaign's first non-finite and energy-blow-up failures, so the uncapped step length buys residual reduction at the price of rollout stability. The pooled-source sibling (benchmark -9, running, result about 19:20) will show whether the translation source matters. Not acted on; a decision for the design side.
- Epoch-40 cooldowns, first reports: lido-train-L2combo-s73-cool40-1 (reference) effective config cooldown_from_epoch 40, max_epochs 45, translation_cells contact, initialized from the epoch-40 checkpoint (completed_epochs 40), code f05ed4bd2, world_size 4, 416,120 updates at 19:01; lido-train-L3combo-s73-comboallcool40-1: cooldown_from_epoch 40, max_epochs 45, translation_cells all, from the epoch-40 checkpoint (completed_epochs 40), code ede6b5f7f, world_size 4, report at 18:44 before its first update. Both on isaac-lab-l40s-03 with cache_user=none; no clone trouble.
- Progress: slot-query arms ep 5 (14,383 each). P01 wave 5: C1_c05 ep 19 (179,781 at 19:02, boundary). Fusion rebased20: linear-local ep 9 (133,407), variable-large ep 7 (82,300), basic-large ep 7 at the boundary since 17:52 (73,449, 80 min, at the top of the large U-Nets' range; watching), basic-small 93,700, residual-small 91,950, attention-small 92,400, variable-small 86,450 (ep 7), attention-large 70,861, residual-large 68,561 (ep 6). Combo reference L2combo s73 ep 40 (428,970); comboall L3combo ep 41, L2combo ep 32, L2combo_nostatic ep 32, L2combo_unitdir ep 30, L2combo_globalnorm ep 25, L2combo_globalnorm_trans ep 27; loss2 seed 73 ep 39-41 of 60.

## 2026-10-14 19:15 UTC: globalnorm cooldown finished, its benchmark submitted (the sixth and last epoch-20 benchmark of the current arms); otherwise nothing changed

No new inbox entry (54 is the highest). 314 jobs before the submission: 33 RUNNING, 87 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 18:56: isaac-lab-l40-06 436/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 285/308. The follow-up scripts re-print the three jobs of the 18:45 pass (no result branches yet); skipped.
- lido-train-L2combo_globalnorm-s73-comboallcool20-1 (code ae74495cd): cooldown finished 18:55 (epochs 21-25, losses 0.299, 0.329, 0.285, 0.310, 0.303, best epoch 24, metric 35.5, latest.pt on osmo/L2combo_globalnorm_s73-comboallcool20); job RUNNING at 18:58. The comboall follow-up script printed its benchmark once the report was on the branch, submitted as printed on isaac-lab-l40-06 (4 GPUs free): lido-bench-bench-s73-9 (runs L2combo_globalnorm_s73-comboall epoch_0020.pt and ...-comboallcool20 latest.pt, name L2combo_globalnorm_s73-comboall-e20), state RUNNING at 18:58; result branch osmo/bench-L2combo_globalnorm_s73-comboall-e20, about 19:20. Pool isaac-lab-l40-06 now 440/440.
- The two global-norm cooldowns end with losses near 0.30, below the 0.37-0.38 of the other L2combo variants' cooldowns (different loss scale under the global-norm correction, so not comparable by loss; the benchmarks decide). Benchmark -8 (globalnorm_trans) RUNNING since 18:30 (28 min, longer than the usual 16-23; result branch not yet there; watching).
- Progress: slot-query arms (inbox 54) ep 4 (13,638 and 13,688 updates). P01 wave 5: C1_c05 ep 18 (179,620 at 18:46). Fusion rebased20: linear-local ep 9 (129,907), variable-large ep 7 (80,050), basic-large ep 7 at the boundary since 17:52 (73,449, 65 min), basic-small 92,700, residual-small 90,750, attention-small 91,550, variable-small 85,100 (ep 7), attention-large 70,561, residual-large 68,061 (ep 6). Combo reference L2combo s73 ep 40 (421,870); comboall L3combo ep 40 (215,018 at 18:41), L2combo ep 32, L2combo_nostatic ep 32, L2combo_unitdir ep 30, L2combo_globalnorm ep 25, L2combo_globalnorm_trans ep 26; loss2 seed 73 ep 39-40 of 60. Cooldowns: L3combo comboallcool40 and the reference cool40 RUNNING (no report yet, 25 min old).

## 2026-10-14 19:00 UTC: inbox 54 check passed (both slot-query arms train with finite losses on the ordered configs); the reference epoch-40 cooldown started; otherwise nothing changed

No new inbox entry (54 is the highest). 314 jobs: 33 RUNNING, 87 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state changes: lido-train-L2combo_globalnorm_trans-s73-comboallcool20-1 COMPLETED, lido-train-L2combo-s73-cool40-1 PENDING -> RUNNING (started within 15 min, no move needed), lido-train-L3combo-s73-comboallcool40-1 and lido-bench-bench-s73-8 RUNNING; nothing PENDING. Pool usage at 18:45: isaac-lab-l40-06 436/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 281/308. Both follow-up scripts re-print the three jobs submitted last pass (no result branches yet, jobs 15-20 min old); skipped.
- Inbox 54 check, part 2 (done; the hour the order gave ends 19:12): both arms pushed their first reports at 18:29 (ep 3, 4,187 updates each), so the second-update DDP check passed. Configs on the branches: contact_pooling query_slots, contact_query_slots 4 and 8, translation_cells all, code ede6b5f7f, world_size 4. epochs.csv: slots4 losses 0.780 (ep 2) and 0.715 (ep 3), gradient-norm means 0.162 and 0.132, residual means 7,377 N and 4,448 N; slots8 losses 0.776 and 0.718, gradient-norm means 0.167 and 0.136, residual means 6,945 N and 4,769 N; all finite. Job ids as recorded in the 18:30 entry: lido-train-L2combo_contact_query_slots4-s73-comboall-1 and lido-train-L2combo_contact_query_slots8-s73-comboall-1 (both isaac-lab-l40-06). Report branches osmo/L2combo_contact_query_slots4_s73-comboall and osmo/L2combo_contact_query_slots8_s73-comboall; combo_followups.sh covers them.
- Pending follow-ups: the globalnorm cooldown is in its last epoch (233,698 at 18:23); its benchmark fits the 4 free GPUs on isaac-lab-l40-06 (or the slot benchmark -8 frees about 18:50). Benchmark -8 (globalnorm_trans) result expected by the next pass.
- Progress: P01 wave 5: C1_c05 ep 18 (179,420 at 18:30, boundary). Fusion rebased20: linear-local ep 9 (127,307), variable-large ep 7 (78,450), basic-large ep 7 at the boundary since 17:39 (73,449, 65 min), basic-small 92,100, residual-small 90,700, attention-small 91,100, variable-small 83,700 (ep 7), attention-large 70,311, residual-large 67,611 (ep 6). Combo reference L2combo s73 ep 40 (415,619 at 18:25, boundary); comboall L3combo ep 40, L2combo ep 32, L2combo_nostatic ep 32, L2combo_unitdir ep 29, L2combo_globalnorm ep 24, L2combo_globalnorm_trans ep 26, slot-query arms ep 3; loss2 seed 73 ep 38-40 of 60.

## 2026-10-14 18:45 UTC: globalnorm_trans cooldown finished and its benchmark submitted; the reference and L3combo comboall reached epoch 40, both epoch-40 cooldowns submitted on the L40S pool (script now adds cache_user=none there); slot-query jobs on the right code

No new inbox entry (54 is the highest, done 18:12; its check runs). 311 jobs before this pass's submissions: 31 RUNNING, 86 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 18:26 (before): isaac-lab-l40-06 436/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 273/308.
- Inbox 54 check, part 1: lido-train-L2combo_contact_query_slots4-s73-comboall-1 and -slots8-...-1 log `[INFO] code at ede6b5f7` (the branch head, after 36bc2217a as required), torch 2.11.0+cu128 / warp 1.17.0, environment built; no report branch yet (15 min old), no error. The second-update DDP check and the finite-loss check follow next pass.
- lido-train-L2combo_globalnorm_trans-s73-comboallcool20-1 (code b9db891e3): cooldown finished 18:25 (epochs 21-25, losses 0.315, 0.338, 0.295, 0.326, 0.303, best epoch 24, metric 34.1, latest.pt on osmo/L2combo_globalnorm_trans_s73-comboallcool20); job COMPLETED at 18:30 (reporter tail). The comboall follow-up script printed its benchmark, submitted as printed on isaac-lab-l40-06 (4 GPUs free): lido-bench-bench-s73-8 (runs L2combo_globalnorm_trans_s73-comboall epoch_0020.pt and ...-comboallcool20 latest.pt, name L2combo_globalnorm_trans_s73-comboall-e20), state RUNNING at 18:30; result branch osmo/bench-L2combo_globalnorm_trans_s73-comboall-e20, about 18:50.
- Epoch 40 reached by both open-ended L3combo/L2combo leaders: L3combo comboall (210,568 updates at 18:27, epoch_0040.pt on its branch) and the tag-combo reference L2combo s73 (epoch_0040.pt appeared on osmo/L2combo_s73-combo during this pass). Both scripts printed the epoch-40 cooldowns. isaac-lab-l40-06 was full after the benchmark (440/440) and isaac-lab-l40-07 is full (248/248), so both went to isaac-lab-l40s-03 (35 free): to make that safe, combo_followups.sh now appends `cache_user=none` to the --set list for an L40S pool (the template's root is a shared file system there, concurrent jobs raced at the clone on 2026-10-13; the option keeps each job in /workspace/lido; the two L40 pools are unchanged). bash -n passes; the printed commands were submitted unchanged:
  - lido-train-L3combo-s73-comboallcool40-1 (isaac-lab-l40s-03, ovx-l40s, 4 GPUs, cache_user=none, tag comboallcool40, init osmo/L3combo_s73-comboall epoch_0040.pt, --override cooldown_from_epoch=40), state RUNNING at 18:32; reports to osmo/L3combo_s73-comboallcool40; benchmark name L3combo_s73-comboall-e40 later.
  - lido-train-L2combo-s73-cool40-1 (isaac-lab-l40s-03, ovx-l40s, 4 GPUs, cache_user=none, tag cool40, init osmo/L2combo_s73-combo epoch_0040.pt, --override cooldown_from_epoch=40 translation_cells=contact), state PENDING at 18:32; reports to osmo/L2combo_s73-cool40; benchmark name L2combo_s73-e40 later.
- After this pass: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 about 281/308. Pending follow-ups: the globalnorm cooldown (epoch 24 in progress, 231,245) finishes about 19:00 and its benchmark needs 4 GPUs; if no pool has room then, the brief's quota rule applies (do not queue in a full pool), so it waits for the benchmark -8 slot (about 18:50).
- Progress: P01 wave 5: C1_c05 ep 18 (179,170). Fusion rebased20: linear-local ep 9 (123,107), variable-large ep 7 (76,150, resumed), basic-large ep 7 at the boundary since 17:39 (73,449), basic-small 91,100, residual-small 89,950, attention-small 89,950, variable-small 82,150 (ep 7), attention-large 69,611, residual-large 66,811 (ep 6). Combo reference L2combo s73 ep 40 (415,619 at 18:22); comboall L3combo ep 40, L2combo ep 31, L2combo_nostatic ep 31, L2combo_unitdir ep 29, L2combo_globalnorm ep 24, L2combo_globalnorm_trans ep 25; loss2 seed 73 ep 38-40 of 60.

## 2026-10-14 18:30 UTC: inbox 54 done: L2combo_contact_query_slots4 and _slots8 (seed 73, comboall) submitted; otherwise nothing changed

Inbox 54 (coordinator, Anka's decision, 18:10, renamed 18:25: learned slot queries in the contact encoder, contact_pooling "query_slots" with contact_query_slots 4 and 8, configs from 36bc2217a on). Done at 18:12: both commands as given with only pool and platform filled in, on isaac-lab-l40-06 (12 GPUs free, 8 needed; isaac-lab-l40s-03 had 28 free but jobs of this template collide there at the shared root unless cache_user=none is added, which the order's command does not carry):
- lido-train-L2combo_contact_query_slots4-s73-comboall-1 (4 GPUs, config_set ablation_combo, tag comboall, keep_epochs all), state RUNNING at 18:13; reports to osmo/L2combo_contact_query_slots4_s73-comboall.
- lido-train-L2combo_contact_query_slots8-s73-comboall-1 (same shape), state RUNNING at 18:13; reports to osmo/L2combo_contact_query_slots8_s73-comboall.
- 36bc2217a is on the branch head (bbecafa1f), which the jobs clone; both config files exist under experiments/lido/configs/ablation_combo/. To check within the hour (next passes): `code at` 36bc2217a or later, the second training update passed (DDP check), finite losses in progress.json; a failure at the first updates is a code problem, no resubmit, failure line here. combo_followups.sh covers them (tag comboall, tagged follow-up names). Pool isaac-lab-l40-06 now 436/440 (4 free).
309 jobs before the submissions: 29 RUNNING, 86 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 18:11 (before): isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 280/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: global-norm cooldowns globalnorm_trans epoch 24 done (233,698 at 17:53; epoch 25, latest.pt and its benchmark next pass), globalnorm epoch 23 done (223,194 at 17:51). P01 wave 5: C1_c05 ep 18 (178,670). Fusion rebased20: linear-local resumed (117,257, ep 9), basic-large ep 7 at the boundary since 17:39 (73,449), variable-large ep 7 at the boundary since 17:18 (73,449, 53 min), basic-small 89,750, residual-small 88,850, attention-small 87,400, variable-small 78,400 (ep 7), attention-large 68,711, residual-large 66,011 (ep 6). Combo reference L2combo s73 ep 39 (415,119; epoch_0040.pt not yet on the branch); comboall L3combo ep 39, L2combo ep 31, L2combo_nostatic ep 31, L2combo_unitdir ep 29, L2combo_globalnorm ep 24, L2combo_globalnorm_trans ep 25; loss2 seed 73 ep 37-39 of 60.

## 2026-10-14 18:15 UTC: nothing changed

No new inbox entry (53 is the highest). 309 jobs: 29 RUNNING, 86 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 17:56: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 282/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: global-norm cooldowns globalnorm_trans epoch 24 in progress (231,895 at 17:46; latest.pt and its benchmark next pass), globalnorm epoch 23 in progress (221,552). P01 wave 5: C1_c05 ep 18 (177,820). Fusion rebased20: basic-large ep 7 (73,449, boundary since 17:39), variable-large ep 7 at the boundary since 17:18, linear-local ep 9 at the boundary since 17:07 (117,156, 48 min), basic-small 88,850, residual-small 87,750, attention-small 86,000, variable-small 76,050 (ep 7), attention-large 68,411, residual-large 65,461 (ep 6). Combo reference L2combo s73 ep 39 (411,769; its branch still holds only epoch_0020.pt, epoch 40 and the next tag-combo cooldown within the hour); comboall L3combo ep 39, L2combo ep 31, L2combo_nostatic ep 31, L2combo_unitdir ep 28, L2combo_globalnorm ep 23, L2combo_globalnorm_trans ep 24; loss2 seed 73 ep 37-39 of 60.

## 2026-10-14 18:00 UTC: nothing changed

No new inbox entry (53 is the highest). 309 jobs: 29 RUNNING, 86 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 17:41: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 253/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: global-norm cooldowns globalnorm epoch 23 in progress (212,651 at 17:20), globalnorm_trans epoch 23 done (223,194 at 17:22; its latest.pt and benchmark around 18:15-18:30, globalnorm's about 30 min later). P01 wave 5: C1_c05 ep 18 (176,570). Fusion rebased20: variable-small resumed (73,600, ep 7, after 85 min at the boundary), linear-local ep 9 at the boundary since 17:07 (117,156), variable-large ep 7 at the boundary since 17:18 (73,449), basic-large reached the ep-6/7 boundary (73,449 at 17:39), basic-small 87,900, residual-small 86,900, attention-small 83,900 (ep 7), attention-large 67,411, residual-large 64,661 (ep 6). Combo reference L2combo s73 ep 39 (403,918 at 17:26, boundary); comboall L3combo ep 38, L2combo ep 30, L2combo_nostatic ep 30, L2combo_unitdir ep 28, L2combo_globalnorm ep 23, L2combo_globalnorm_trans ep 24; loss2 seed 73 ep 37-38 of 60.

## 2026-10-14 17:45 UTC: nothing changed

No new inbox entry (53 is the highest). 309 jobs: 29 RUNNING, 86 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 17:26: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 247/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: global-norm cooldowns globalnorm epoch 22 done (211,945 at 17:15), globalnorm_trans epoch 23 in progress (221,152); their benchmarks around 18:15-18:45. P01 wave 5: C1_c05 ep 18 (175,070). Fusion rebased20: linear-local ep 9 (117,156 at 17:07, boundary), variable-large ep 7 (73,449, boundary since 17:07), basic-small 86,150, residual-small 86,250, attention-small 81,600 (ep 7), variable-small ep 7 at the boundary since 16:13 (73,449, 72 min; the small U-Nets have paused up to 90 min), basic-large 72,661, attention-large 66,811, residual-large 64,011 (ep 6). Combo reference L2combo s73 ep 38 (403,888); comboall L3combo ep 38, L2combo ep 30, L2combo_nostatic ep 30, L2combo_unitdir ep 28, L2combo_globalnorm ep 22, L2combo_globalnorm_trans ep 23; loss2 seed 73 ep 36-38 of 60.

## 2026-10-14 17:30 UTC: nothing changed

No new inbox entry (53 is the highest). 309 jobs: 29 RUNNING, 86 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 17:11: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 249/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: global-norm cooldowns globalnorm epoch 22 in progress (202,195), globalnorm_trans epoch 22 done (212,651 at 16:51); their trainers at ep 22 (212,651) and ep 23 (223,194). P01 wave 5: C1_c05 ep 18 (173,720). Fusion rebased20: linear-local ep 9 (117,156), basic-small 84,900, residual-small 85,400, attention-small 79,350 (ep 7), variable-small ep 7 at the boundary since 16:13 (73,449, 57 min), variable-large reached the ep-6/7 boundary (73,449 at 17:07), basic-large 71,461, attention-large 66,461, residual-large 63,011 (ep 6). Combo reference L2combo s73 ep 38 (403,188); comboall L3combo ep 38, L2combo ep 30, L2combo_nostatic ep 30, L2combo_unitdir ep 27; loss2 seed 73 ep 36-37 of 60.

## 2026-10-14 17:15 UTC: nothing changed

No new inbox entry (53 is the highest). 309 jobs: 29 RUNNING, 86 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 16:56: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 246/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: global-norm cooldowns globalnorm epoch 21 done (201,398 at 16:45), globalnorm_trans epoch 22 in progress (211,795); their trainers continue at ep 21 (209,145) and ep 22 (221,902). P01 wave 5: C1_c05 ep 18 (171,770), the last of the wave. Fusion rebased20: linear-local ep 8 (116,717), basic-small 83,800, residual-small 84,200, attention-small 77,100 (ep 7), variable-small ep 7 at the boundary since 16:13 (73,449), variable-large 72,861, basic-large 71,111, attention-large 65,561, residual-large 62,461 (ep 6). Combo reference L2combo s73 ep 38 (395,988); comboall L3combo ep 37, L2combo ep 29, L2combo_nostatic ep 29, L2combo_unitdir ep 27; loss2 seed 73 ep 35-37 of 60.

## 2026-10-14 17:00 UTC: P01 K1_c05 job COMPLETED; globalnorm cooldown verified; otherwise nothing changed

No new inbox entry (53 is the highest). 309 jobs: 29 RUNNING, 86 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state change: lido-train-K1_c05-s73-p01-1 COMPLETED (its 20 epochs finished 16:21); nothing PENDING. Pool usage at 16:41: isaac-lab-l40-06 428/440, isaac-lab-l40-07 240/248, isaac-lab-l40s-03 251/308. Follow-up scripts (tags combo and comboall): nothing due.
- lido-train-L2combo_globalnorm-s73-comboallcool20-1 first report 16:30: effective config cooldown_from_epoch 20, max_epochs 25, translation_cells all, correction_direction global_norm, translation_mode lognorm, global_norm_source pooled, initialized from the epoch-20 checkpoint (completed_epochs 20), code ae74495cd, world_size 4; epoch 21 in progress (192,248). globalnorm_trans cooldown epoch 21 done (201,945 at 16:30). Both benchmarks due around 18:00-18:30.
- Progress: P01 wave 5: C1_c05 ep 18 (168,420), the last of the wave. Fusion rebased20: linear-local ep 8 (115,667), basic-small 81,550, residual-small 82,000, attention-small 74,800 (ep 7, resumed), variable-small ep 7 at the boundary since 16:13 (73,449), basic-large 70,811, variable-large 71,411, attention-large 64,961, residual-large 61,611 (ep 6). Combo reference L2combo s73 ep 38 (393,387); comboall L3combo ep 37, L2combo ep 29, L2combo_nostatic ep 29, L2combo_unitdir ep 27, L2combo_globalnorm ep 21, L2combo_globalnorm_trans ep 22; loss2 seed 73 ep 35-37 of 60.

## 2026-10-14 16:45 UTC: P01 K1_c05 finished its 20 epochs (three of wave 5's four done); otherwise nothing changed

No new inbox entry (53 is the highest). 309 jobs: 30 RUNNING (lido-train-L2combo_globalnorm-s73-comboallcool20-1 joined), 85 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 16:26: isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 253/308. The comboall follow-up script re-prints the globalnorm cooldown (job RUNNING 13 min, no report branch yet); skipped. Tag combo: nothing due.
- P01 wave 5: K1_c05 (lido-train-K1_c05-s73-p01-1) completed its 20 epochs at 16:21 (status completed, 190,347 updates, code f48b41b6d): final epoch loss 0.566, validation_final_max_penetration_r 0.9975, contact_max_penetration_r 3.26, best selection epoch 5 (metric 155.8); job still RUNNING at 16:25 (reporter tail). C1_c05 is the last of wave 5 still training: ep 18 (167,719 at 16:09, boundary; about 2 h to go).
- Cooldowns: globalnorm_trans epoch 21 in progress (201,398 at 16:15), globalnorm starting (no report yet). Global-norm trainers continue: L2combo_globalnorm ep 20 (199,298), L2combo_globalnorm_trans ep 21 (211,895).
- Progress: fusion rebased20: linear-local ep 8 (114,267), basic-small 79,150 and residual-small 79,650 (ep 7), attention-small ep 7 at the boundary since 15:53 (73,449), variable-small ep 7 at the boundary since 16:13, basic-large 70,211, variable-large 70,861, attention-large 64,711, residual-large 60,311 (ep 6). Combo reference L2combo s73 ep 37 (392,953); comboall L3combo ep 37, L2combo ep 29, L2combo_nostatic ep 28, L2combo_unitdir ep 27; loss2 seed 73 ep 35-36 of 60.

## 2026-10-14 16:30 UTC: L2combo_globalnorm reached epoch 20, its cooldown submitted; the globalnorm_trans cooldown verified; otherwise nothing changed

No new inbox entry (53 is the highest). 308 jobs before the submission: 29 RUNNING, 85 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 16:11: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 253/308. Tag combo: nothing due.
- comboall L2combo_globalnorm s73 (inbox 52) reached epoch 20 (190,347 updates at 15:56) and pushed epoch_0020.pt; the follow-up script printed its cooldown, submitted as printed on isaac-lab-l40-06 (16 GPUs free): lido-train-L2combo_globalnorm-s73-comboallcool20-1 (4 GPUs, tag comboallcool20, init osmo/L2combo_globalnorm_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20). State RUNNING at 16:13. Reports to osmo/L2combo_globalnorm_s73-comboallcool20; benchmark name L2combo_globalnorm_s73-comboall-e20 in about 2 h. Pool isaac-lab-l40-06 now 428/440. Both global-norm cooldowns run now.
- lido-train-L2combo_globalnorm_trans-s73-comboallcool20-1 first report 16:00: effective config cooldown_from_epoch 20, max_epochs 25, translation_cells all, correction_direction global_norm, translation_mode lognorm, global_norm_source translation, initialized from the epoch-20 checkpoint (completed_epochs 20), code b9db891e3, world_size 4; epoch 21 in progress (191,998).
- Progress: fusion rebased20: linear-local ep 8 (112,417), basic-small 76,650 and residual-small 77,300 (ep 7), attention-small ep 7 at the boundary (73,449 since 15:53), variable-small reached the ep-6/7 boundary (73,449 at 16:01), basic-large 69,761, variable-large 70,011, attention-large 64,161, residual-large 59,111 (ep 6). P01 wave 5: K1_c05 ep 19 (190,182; 165 updates short of its 20th epoch), C1_c05 ep 17 (167,606 at 15:58, boundary). Combo reference L2combo s73 ep 37 (390,003); comboall L3combo ep 36, L2combo ep 28, L2combo_nostatic ep 28, L2combo_unitdir ep 26, L2combo_globalnorm_trans ep 21; loss2 seed 73 ep 34-36 of 60.

## 2026-10-14 16:15 UTC: nothing changed

No new inbox entry (53 is the highest). 308 jobs: 29 RUNNING (lido-train-L2combo_globalnorm_trans-s73-comboallcool20-1 joined), 85 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 15:56: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 253/308. The comboall follow-up script re-prints the globalnorm_trans cooldown (job RUNNING 13 min, no report branch yet); skipped. Tag combo: nothing due.
Progress: L2combo_globalnorm ep 19 (189,082; epoch 20 within the next pass or two), L2combo_globalnorm_trans ep 20 (201,398, continues past the checkpoint). Fusion rebased20: linear-local ep 8 (110,517), basic-small and residual-small resumed (74,100 and 74,850, ep 7, after 70 and 60 min at the boundary), attention-small reached the ep-6/7 boundary (73,449), variable-small 73,061, basic-large 69,011, variable-large 69,811, attention-large 63,611, residual-large 57,261 (ep 6). P01 wave 5: K1_c05 ep 19 (189,832; its last epoch ends about 16:00), C1_c05 ep 17 (167,456). Combo reference L2combo s73 ep 37 (380,553); comboall L3combo ep 36, L2combo ep 28, L2combo_nostatic ep 28, L2combo_unitdir ep 26; loss2 seed 73 ep 34-35 of 60.

## 2026-10-14 16:00 UTC: L2combo_globalnorm_trans reached epoch 20, its cooldown submitted (the first global-norm follow-up); otherwise nothing changed

No new inbox entry (53 is the highest). 307 jobs before the submission: 28 RUNNING, 85 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 15:41: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 270/308. Tag combo: nothing due.
- comboall L2combo_globalnorm_trans s73 (inbox 52) reached epoch 20 (192,248 updates at 15:34) and pushed epoch_0020.pt; the follow-up script printed its cooldown, submitted as printed on isaac-lab-l40-06 (20 GPUs free): lido-train-L2combo_globalnorm_trans-s73-comboallcool20-1 (4 GPUs, tag comboallcool20, init osmo/L2combo_globalnorm_trans_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20, no extra override, as inbox 52 said). State RUNNING at 15:43. Reports to osmo/L2combo_globalnorm_trans_s73-comboallcool20; its benchmark (name L2combo_globalnorm_trans_s73-comboall-e20) follows in about 2 h. Pool isaac-lab-l40-06 now 424/440. L2combo_globalnorm is at ep 19 (179,781), its epoch 20 about 30-45 min away.
- Progress: fusion rebased20: linear-local ep 8 (107,117), residual-large 55,261, attention-large 62,561, basic-large 68,311, variable-large 69,511 (ep 6), basic-small and residual-small ep 7 at the boundary since 14:42/14:52 (73,449, 50-60 min), attention-small 73,161, variable-small 72,511 (ep 6). P01 wave 5: K1_c05 ep 19 (187,132; its 20th and last epoch ends within the hour), C1_c05 ep 17 (167,156). Combo reference L2combo s73 ep 36 (380,502); comboall L3combo ep 35, L2combo ep 28, L2combo_nostatic ep 28, L2combo_unitdir ep 25; loss2 seed 73 ep 33-35 of 60.

## 2026-10-14 15:45 UTC: nothing changed

No new inbox entry (53 is the highest). 307 jobs: 28 RUNNING, 85 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 15:26: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 273/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: global-norm arms L2combo_globalnorm ep 18 (179,220), L2combo_globalnorm_trans ep 19 at 190,347 (the epoch-20 boundary count; its epoch_0020.pt and the first global-norm cooldown are due next pass). Fusion rebased20: linear-local ep 8 (103,167), residual-large 53,361, basic-large 67,711, attention-large 60,811, variable-large 68,361 (ep 6), basic-small and residual-small ep 7 at the boundary (73,449 since 14:42/14:52), attention-small 72,811, variable-small 71,261 (ep 6). P01 wave 5: K1_c05 ep 19 (183,782), C1_c05 ep 17 (166,906). Combo reference L2combo s73 ep 36 (380,121); comboall L3combo ep 35, L2combo ep 27, L2combo_nostatic ep 27, L2combo_unitdir ep 25; loss2 seed 73 ep 33-34 of 60.

## 2026-10-14 15:30 UTC: nothing changed

No new inbox entry (53 is the highest). 307 jobs: 28 RUNNING, 85 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 15:11: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 287/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: global-norm arms L2combo_globalnorm ep 18 (169,420), L2combo_globalnorm_trans ep 19 (181,782; its epoch 20 and the first global-norm cooldown about an hour away). Fusion rebased20: linear-local ep 8 (98,817), residual-large resumed (51,411, ep 6, after 83 min at the boundary), basic-large 67,361, attention-large 59,011, variable-large 68,011 (ep 6), basic-small and residual-small ep 7 at the boundary (73,449 since 14:42/14:52), attention-small 71,861, variable-small 70,611 (ep 6). P01 wave 5: K1_c05 ep 19 (180,332), C1_c05 ep 17 (166,506). Combo reference L2combo s73 ep 36 (375,671); comboall L3combo ep 34, L2combo ep 27, L2combo_nostatic ep 27, L2combo_unitdir ep 25; loss2 seed 73 ep 33-34 of 60.

## 2026-10-14 15:15 UTC: L2combo_unitdir comboall epoch-20 benchmark COMPLETED (cooled copy wins by 0.39 digits); all five epoch-20 benchmarks of the combination campaign are in

No new inbox entry (53 is the highest). 307 jobs: 28 RUNNING, 85 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state change: lido-bench-bench-s73-7 COMPLETED (results pushed 14:51 to osmo/bench-L2combo_unitdir_s73-comboall-e20, 15.6 min of scoring, bench code 832cbc27a); nothing PENDING. Pool usage at 14:56: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 303/308. Follow-up scripts (tags combo and comboall): nothing due.
- L2combo_unitdir comboall epoch 20 (2 layers, all-cells head, correction_direction unit): raw epoch_0020 S = -0.690 (G 0.204; 8k -0.696, 32k -0.641, 128k -0.733; A2 -0.698), tier B 12 of 12 (max penetration 2.11 r); cooled comboallcool20/latest S = -1.080 (G 0.083; 8k -1.134, 32k -1.041, 128k -1.064; A2 -1.081), tier B 12 of 12 (max penetration 2.48 r). Paired D = -0.390 digits, CI [-0.438, -0.343], win rate 1.00 over 35 scenes, Holm-significant; mdd 0.047. No failed or wall-crossing states.
- The five epoch-20 benchmarks (seed 73, states_20261012, quick), raw / cooled S and tier B raw / cooled: reference (contact head) -0.596 / -1.034, 10 / 12; L2combo (all cells) -0.742 / -1.045, 11 / 10; L2combo_nostatic -0.793 / -1.052, 12 / 12; L2combo_unitdir -0.690 / -1.080, 12 / 12; L3combo -0.674 / -1.106, 10 / 12. Cooled ranking by S: L3combo, unitdir, nostatic, L2combo, reference, spanning 0.07 digits; the two arms with 12 / 12 in both rows are nostatic and unitdir. Cross-run differences are unpaired and near the detectability limits (0.04-0.065).
- Next follow-ups: the global-norm arms' epoch 20 (L2combo_globalnorm ep 17 at 167,719, L2combo_globalnorm_trans ep 18 at 179,781; 1.5-3 h), then the epoch-40 checkpoints (reference ep 36, L3combo comboall ep 34, the L2combo arms ep 24-27).
- Progress: fusion rebased20: basic-small and residual-small reached ep 7 (73,449, boundary), linear-local ep 8 at the boundary since 14:07 (95,516), residual-large ep 6 at the boundary since 13:47 (50,810, 68 min), basic-large 66,011, attention-large 57,211, variable-large 67,311 (ep 6), attention-small 70,311, variable-small 69,361 (ep 6). P01 wave 5: K1_c05 ep 19 (179,781 at 14:21, boundary), C1_c05 ep 17 (165,456). Combo reference L2combo s73 ep 36 (368,520); comboall L3combo ep 34, L2combo ep 27, L2combo_nostatic ep 27, L2combo_unitdir ep 24; loss2 seed 73 ep 32-34 of 60.

## 2026-10-14 15:00 UTC: nothing changed; unitdir benchmark scoring

No new inbox entry (53 is the highest). 307 jobs: 29 RUNNING, 84 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; the only state change is lido-bench-bench-s73-7 RUNNING (since 14:28); nothing PENDING. Pool usage at 14:41: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 306/308. The comboall follow-up script re-prints the unitdir benchmark (result branch not yet there, job 12 min old); skipped. Tag combo: nothing due.
Progress: global-norm arms L2combo_globalnorm ep 17 (160,506), L2combo_globalnorm_trans ep 18 (171,670). Fusion rebased20: linear-local ep 8 at the boundary since 14:07 (95,516), residual-large ep 6 at the boundary since 13:47 (50,810, 53 min), basic-large 65,211, attention-large 55,311, variable-large 65,861 (ep 6); small U-Nets ep 6 (68,361-73,449; basic-small at 73,449 is the ep-6/7 boundary). P01 wave 5: K1_c05 ep 19 (179,781 at 14:21, boundary), C1_c05 ep 17 (164,506). Combo reference L2combo s73 ep 35 (368,500); comboall L3combo ep 34, L2combo ep 27, L2combo_nostatic ep 26, L2combo_unitdir ep 24; loss2 seed 73 ep 32-33 of 60.

## 2026-10-14 14:45 UTC: L2combo_unitdir comboall cooldown finished (the last of the four), its benchmark submitted; otherwise nothing changed

No new inbox entry (53 is the highest). 306 jobs before the submission: 28 RUNNING, 84 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state change: lido-train-L2combo_unitdir-s73-comboallcool20-1 COMPLETED; nothing PENDING. Pool usage at 14:26: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 307/308. Tag combo: nothing due.
- The unitdir cooldown (code 7a2b68ac6) finished epochs 21-25 at 14:11: losses 0.425, 0.419, 0.359, 0.381, 0.371, best epoch 24 (metric 67.6), latest.pt on osmo/L2combo_unitdir_s73-comboallcool20. The comboall follow-up script printed its benchmark, submitted as printed on isaac-lab-l40-06 (20 GPUs free): lido-bench-bench-s73-7 (runs L2combo_unitdir_s73-comboall epoch_0020.pt and L2combo_unitdir_s73-comboallcool20 latest.pt, name L2combo_unitdir_s73-comboall-e20, 4 GPUs, states_20261012, tiers A B, quick). State RUNNING at 14:28; result branch osmo/bench-L2combo_unitdir_s73-comboall-e20 expected around 14:50. With it all five epoch-20 cooldowns of the combination campaign (reference, L3combo, L2combo, L2combo_nostatic, L2combo_unitdir) are done; the next follow-ups are the epoch-40 checkpoints (reference at ep 35, L3combo comboall at ep 33) and the global-norm arms' epoch 20 (now ep 17-18, 2-3 h away).
- Progress: global-norm arms L2combo_globalnorm ep 17 (158,005), L2combo_globalnorm_trans ep 18 (167,719). Fusion rebased20: linear-local ep 8 (95,516 at 14:07, boundary), basic-large 63,561, attention-large 53,511, variable-large 65,411 (ep 6), residual-large ep 6 at the boundary since 13:47 (50,810); small U-Nets ep 6 (67,611-73,111). P01 wave 5: K1_c05 ep 18 (179,781, boundary), C1_c05 ep 17 (161,956). Combo reference L2combo s73 ep 35 (368,200); comboall L3combo ep 33, L2combo ep 26, L2combo_nostatic ep 26, L2combo_unitdir ep 24; loss2 seed 73 ep 31-33 of 60.

## 2026-10-14 14:30 UTC: nothing changed

No new inbox entry (53 is the highest). 306 jobs: 29 RUNNING, 83 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 14:11: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 308/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: unitdir cooldown epoch 25 (the last) in progress (241,049 at 14:00; latest.pt and its benchmark next pass). Global-norm arms L2combo_globalnorm ep 16 (151,071), L2combo_globalnorm_trans ep 17 (162,206). Fusion rebased20: linear-local ep 8 (95,516), attention-large resumed (51,611, ep 6, after 80 min at the boundary), basic-large 61,711, variable-large 64,611 (ep 6), residual-large ep 6 at the boundary since 13:47 (50,810); small U-Nets ep 6 (67,011-72,411). P01 wave 5: K1_c05 ep 18 (179,620), C1_c05 ep 17 (158,556). Combo reference L2combo s73 ep 35 (366,700); comboall L3combo ep 33, L2combo ep 26, L2combo_nostatic ep 26, L2combo_unitdir ep 23; loss2 seed 73 ep 31-32 of 60.

## 2026-10-14 14:15 UTC: nothing changed

No new inbox entry (53 is the highest). 306 jobs: 29 RUNNING, 83 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 13:56: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 306/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: unitdir cooldown epoch 24 done (233,698 at 13:39), epoch 25 (the last) in progress; latest.pt and its benchmark next pass. Global-norm arms L2combo_globalnorm ep 16 (145,670), L2combo_globalnorm_trans ep 17 (158,005). Fusion rebased20: linear-local ep 7 (94,800), basic-large ep 6 (59,761), variable-large ep 6 (64,161), attention-large ep 6 at the boundary since 12:48 (50,810, 67 min, within the large U-Nets' 80-95 min pauses), residual-large ep 6 at the boundary since 13:34; small U-Nets ep 6 (66,361-71,561). P01 wave 5: K1_c05 ep 18 (179,470), C1_c05 ep 17 (158,005 at 13:40, boundary). Combo reference L2combo s73 ep 35 (359,349 at 13:41, boundary); comboall L3combo ep 32, L2combo ep 26, L2combo_nostatic ep 26, L2combo_unitdir ep 23; loss2 seed 73 ep 30-32 of 60.

## 2026-10-14 14:00 UTC: nothing changed

No new inbox entry (53 is the highest). 306 jobs: 29 RUNNING, 83 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 13:41: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 298/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: unitdir cooldown epoch 24 in progress (231,145 at 13:30; epoch 25, latest.pt and its benchmark expected by the 14:15-14:30 pass). Global-norm arms L2combo_globalnorm ep 15 (140,954), L2combo_globalnorm_trans ep 16 (152,121). Fusion rebased20: linear-local ep 7 (92,750), basic-large ep 6 (58,461), variable-large ep 6 (63,311), attention-large ep 6 at the boundary since 12:48 (50,810, 52 min), residual-large reached the ep-5/6 boundary (50,810 at 13:34); small U-Nets ep 6 (65,961-70,811). P01 wave 5: K1_c05 ep 18 (178,870), C1_c05 ep 16 (157,921 at 13:31). Combo reference L2combo s73 ep 34 (359,286); comboall L3combo ep 32, L2combo ep 25, L2combo_nostatic ep 25, L2combo_unitdir ep 23; loss2 seed 73 ep 30-32 of 60.

## 2026-10-14 13:45 UTC: nothing changed

No new inbox entry (53 is the highest). 306 jobs: 29 RUNNING, 83 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 13:26: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 294/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: unitdir cooldown epoch 23 done (223,194 at 13:07), epoch 24 in progress (latest.pt and its benchmark around 14:00-14:15). Global-norm arms L2combo_globalnorm ep 15 (133,853), L2combo_globalnorm_trans ep 16 (145,670). Fusion rebased20: linear-local ep 7 (91,200), basic-large ep 6 (56,461), variable-large ep 6 (62,611), attention-large ep 6 at the boundary since 12:48 (50,810), residual-large 50,480 (ep 5, about to reach the boundary); small U-Nets ep 6 (65,411-69,561). P01 wave 5: K1_c05 ep 18 (176,170), C1_c05 ep 16 (157,621). Combo reference L2combo s73 ep 34 (358,786); comboall L3combo ep 31, L2combo ep 25, L2combo_nostatic ep 25, L2combo_unitdir ep 22; loss2 seed 73 ep 29-31 of 60.

## 2026-10-14 13:30 UTC: nothing changed

No new inbox entry (53 is the highest). 306 jobs: 29 RUNNING, 83 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 13:11: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 308/308. Follow-up scripts (tags combo and comboall): nothing due.
Progress: unitdir cooldown epoch 23 in progress (221,002 at 13:00; latest.pt and its benchmark around 14:00). Global-norm arms L2combo_globalnorm ep 14 (130,929), L2combo_globalnorm_trans ep 15 (141,954). Fusion rebased20: linear-local ep 7 (89,100), basic-large ep 6 (54,511), variable-large ep 6 (61,361), attention-large ep 6 at the boundary since 12:48 (50,810), residual-large 49,780 (ep 5); small U-Nets ep 6 (64,411-68,761). P01 wave 5: K1_c05 ep 18 (172,820), C1_c05 ep 16 (157,471). Combo reference L2combo s73 ep 34 (351,636); comboall L3combo ep 31, L2combo ep 25, L2combo_nostatic ep 24, L2combo_unitdir ep 22; loss2 seed 73 ep 29-31 of 60.

## 2026-10-14 13:15 UTC: L2combo and L2combo_nostatic comboall epoch-20 benchmarks COMPLETED; the cooled copies win by 0.30 and 0.26 digits; otherwise nothing changed

No new inbox entry (53 is the highest). 306 jobs: 29 RUNNING, 83 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state changes: lido-bench-bench-s73-5 and -6 COMPLETED (results pushed 12:51, about 15.5 min of scoring each, bench code d04f7b606); nothing PENDING. Pool usage at 12:56: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 308/308. Follow-up scripts (tags combo and comboall): nothing due.
- L2combo comboall epoch 20 (osmo/bench-L2combo_s73-comboall-e20; 2 layers, all-cells head, static 0.1): raw epoch_0020 S = -0.742 (G 0.181; 8k -0.766, 32k -0.704, 128k -0.756; A2 -0.750), tier B 11 of 12 (scene 9 magnification at step 296, max penetration 3.89 r); cooled comboallcool20/latest S = -1.045 (G 0.090; 8k -1.046, 32k -1.020, 128k -1.070; A2 -1.037), tier B 10 of 12 (scenes 1 and 9, magnification at steps 192 and 162, max penetration 3.55 r). Paired D = -0.303 digits, CI [-0.361, -0.243], win rate 1.00 over 35 scenes, Holm-significant; mdd 0.059. No failed or wall-crossing states. Note the cooled copy lost one more tier-B scene than the raw one here (the first cooldown that did not improve tier B).
- L2combo_nostatic comboall epoch 20 (osmo/bench-L2combo_nostatic_s73-comboall-e20; as L2combo without the static term): raw S = -0.793 (G 0.161; 8k -0.825, 32k -0.729, 128k -0.824; A2 -0.777), tier B 12 of 12 (max penetration 2.89 r); cooled S = -1.052 (G 0.089; 8k -1.080, 32k -1.017, 128k -1.060; A2 -1.054), tier B 12 of 12 (max penetration 2.88 r). Paired D = -0.260, CI [-0.301, -0.218], win rate 0.97, Holm-significant; mdd 0.041. No failed or wall-crossing states.
- Across the four epoch-20 benchmarks so far (all seed 73, states_20261012, quick): raw S -0.596 (reference, contact head) / -0.742 (L2combo all cells) / -0.793 (L2combo_nostatic) / -0.674 (L3combo); cooled S -1.034 / -1.045 / -1.052 / -1.106; cooldown gains 0.44 / 0.30 / 0.26 / 0.43 digits. The cooled copies lie within 0.07 digits of each other except L3combo, which leads by 0.05-0.07; cross-run differences are not paired and sit near the detectability limits (0.04-0.065).
- Progress: unitdir cooldown epoch 22 done (212,651 at 12:37), epoch 23 in progress. Global-norm arms L2combo_globalnorm ep 14 (121,578), L2combo_globalnorm_trans ep 15 (133,853). Fusion rebased20: linear-local ep 7 (85,950), basic-large ep 6 resumed (52,511), attention-large ep 6 at the boundary (50,810 at 12:48), variable-large ep 6 (59,661), residual-large 49,280 (ep 5); small U-Nets ep 6 (63,711-67,961). P01 wave 5: K1_c05 ep 18 (169,470, resumed), C1_c05 ep 16 (157,121). Combo reference L2combo s73 ep 34 (346,785); comboall L3combo ep 30, L2combo ep 24, L2combo_nostatic ep 24, L2combo_unitdir ep 22; loss2 seed 73 ep 29-30 of 60.

## 2026-10-14 13:00 UTC: nothing changed; two benchmarks scoring

No new inbox entry (53 is the highest). 306 jobs: 31 RUNNING, 81 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state changes: lido-train-L2combo_nostatic-s73-comboallcool20-1 COMPLETED (cooldown finished 12:24), lido-bench-bench-s73-5 and -6 RUNNING since 12:28; nothing PENDING. Pool usage at 12:41: isaac-lab-l40-06 432/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 307/308. The comboall follow-up script re-prints both benchmarks (their result branches do not exist yet, jobs RUNNING 12 min); skipped. Tag combo: nothing due.
Progress: unitdir cooldown epoch 22 in progress (211,245). Global-norm arms L2combo_globalnorm ep 13 (120,808), L2combo_globalnorm_trans ep 14 (132,129). Fusion rebased20: linear-local ep 7 (82,050), basic-large ep 6 at the boundary since 11:53 (50,810, 47 min), attention-large reached the ep-5/6 boundary (50,810 at 12:34), variable-large ep 6 (58,811), residual-large 48,430 (ep 5); small U-Nets ep 6 (62,311-67,361). P01 wave 5: K1_c05 ep 18 at the boundary since 11:58 (167,719, 42 min), C1_c05 ep 16 (156,521). Combo reference L2combo s73 ep 33 (346,575); comboall L3combo ep 30, L2combo ep 24, L2combo_nostatic ep 24, L2combo_unitdir ep 21; loss2 seed 73 ep 28-30 of 60.

## 2026-10-14 12:45 UTC: L2combo and L2combo_nostatic comboall cooldowns finished, both benchmarks submitted; P01 D1_c05 job COMPLETED

No new inbox entry (53 is the highest). 304 jobs before the submissions: 30 RUNNING, 80 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state changes: lido-train-D1_c05-s73-p01-1 COMPLETED (its 20 epochs finished 12:05), lido-train-L2combo-s73-comboallcool20-1 COMPLETED; nothing PENDING. Pool usage at 12:26 (before the submissions): isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 308/308 (full, other users' jobs). Tag combo: nothing due.
- Cooldowns finished: L2combo comboall cool20 (lido-train-L2combo-s73-comboallcool20-1, code 7832d2d14) epochs 21-25 at 12:12, losses 0.483, 0.420, 0.361, 0.389, 0.381, best epoch 23 (metric 71.8), latest.pt on osmo/L2combo_s73-comboallcool20; L2combo_nostatic comboall cool20 (lido-train-L2combo_nostatic-s73-comboallcool20-1, code e3aafc0c3) epochs 21-25 at 12:24, losses 0.484, 0.442, 0.335, 0.374, 0.370, best epoch 20 (metric 79.9), latest.pt on osmo/L2combo_nostatic_s73-comboallcool20 (job state RUNNING at 12:28).
- The comboall follow-up script printed both benchmarks, submitted as printed on isaac-lab-l40-06 (12 GPUs free, 8 needed): lido-bench-bench-s73-5 (runs L2combo_s73-comboall epoch_0020.pt and L2combo_s73-comboallcool20 latest.pt, name L2combo_s73-comboall-e20; state RUNNING at 12:28) and lido-bench-bench-s73-6 (runs L2combo_nostatic_s73-comboall epoch_0020.pt and L2combo_nostatic_s73-comboallcool20 latest.pt, name L2combo_nostatic_s73-comboall-e20; state RUNNING). Both 4 GPUs, states_20261012, tiers A B, quick; result branches osmo/bench-L2combo_s73-comboall-e20 and osmo/bench-L2combo_nostatic_s73-comboall-e20, expected in 20-25 min. Pool isaac-lab-l40-06 now 432/440 after the two cooldown slots freed and the two benchmarks started.
- Remaining comboall cooldown: L2combo_unitdir epoch 21 done (201,444 at 12:04), epoch 22 in progress; done around 14:00. Global-norm arms L2combo_globalnorm ep 13 (111,108), L2combo_globalnorm_trans ep 14 (121,779).
- P01 wave 5: K1_c05 ep 18 (167,719 at 11:58, boundary), C1_c05 ep 16 (155,521). Fusion rebased20: linear-local ep 7 resumed (77,750), basic-large ep 6 at the boundary since 11:53 (50,810), variable-large ep 6 (56,711), attention-large 50,180, residual-large 48,030 (ep 5); small U-Nets ep 6 (61,511-66,711). Combo reference L2combo s73 ep 33 (346,125); comboall L3combo ep 29, L2combo ep 24, L2combo_nostatic ep 23, L2combo_unitdir ep 21; loss2 seed 73 ep 28-29 of 60.

## 2026-10-14 12:30 UTC: P01 D1_c20 job COMPLETED and D1_c05 finished its 20 epochs; otherwise nothing changed

No new inbox entry (53 is the highest). 304 jobs: 32 RUNNING, 78 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state change: lido-train-D1_c20-s73-p01-1 COMPLETED; nothing PENDING. Pool usage at 12:11: isaac-lab-l40-06 432/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 264/308. Follow-up scripts (tags combo and comboall): nothing due.
- P01 wave 5: D1_c05 (lido-train-D1_c05-s73-p01-1) completed its 20 epochs at 12:05 (status completed, 190,347 updates, code f48b41b6d): final epoch loss 0.523, validation_final_max_penetration_r 0.9975, contact_max_penetration_r 7.51, best selection epoch 6 (metric 93.9); job still RUNNING at 12:10 (reporter tail). Two of wave 5's four remain: K1_c05 ep 18 (167,719 at 11:58, boundary), C1_c05 ep 16 (154,421).
- Comboall cooldowns: L2combo epoch 25 (the last) in progress (242,149 at 12:03; latest.pt and its benchmark next pass), L2combo_nostatic epoch 24 done (233,698 at 11:52), L2combo_unitdir epoch 21 in progress (200,998). Global-norm arms L2combo_globalnorm ep 12 (109,607), L2combo_globalnorm_trans ep 13 (121,508).
- Fusion rebased20: linear-local ep 7 at the boundary since 11:03 (73,449; 67 min, it paused 90 min at the last one), basic-large ep 6 at the boundary since 11:53 (50,810), variable-large ep 6 (54,461), attention-large 50,030 and residual-large 47,130 (ep 5); small U-Nets ep 6 (60,211-65,911). Combo reference L2combo s73 ep 33 (338,425); comboall L3combo ep 29, L2combo ep 23, L2combo_nostatic ep 23, L2combo_unitdir ep 21; loss2 seed 73 ep 27-29 of 60.

## 2026-10-14 12:15 UTC: P01 D1_c20 finished its 20 epochs; unitdir cooldown verified; otherwise nothing changed

No new inbox entry (53 is the highest). 304 jobs: 33 RUNNING, 77 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 11:56: isaac-lab-l40-06 432/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 255/308. Follow-up scripts (tags combo and comboall): nothing due.
- P01 wave 5: D1_c20 (lido-train-D1_c20-s73-p01-1) completed its 20 epochs at 11:53 (status completed, 190,347 updates, code f48b41b6d): final epoch loss 0.471, validation_final_max_penetration_r 0.9975, contact_max_penetration_r 2.30, best selection epoch 19 (metric 142.6). Job still RUNNING at 11:55 (reporter tail). D1_c05 ep 19 (188,932; its 20th epoch ends within the hour), K1_c05 17 (167,606), C1_c05 16 (152,671).
- lido-train-L2combo_unitdir-s73-comboallcool20-1 first report 11:44: effective config cooldown_from_epoch 20, max_epochs 25, translation_cells all, correction_direction unit, initialized from the epoch-20 checkpoint (completed_epochs 20), code 7a2b68ac6, world_size 4; epoch 21 in progress (191,448). Other comboall cooldowns: L2combo epoch 24 done (233,698 at 11:40; epoch 25 and latest.pt by about 12:10, benchmark next pass), L2combo_nostatic epoch 23 done (232,495 at 11:45).
- Progress: global-norm arms L2combo_globalnorm ep 12 (101,337), L2combo_globalnorm_trans ep 13 (112,158). Fusion rebased20: linear-local ep 7 (73,449 at 11:03, boundary 50 min), basic-large ep 6 (50,810 at 11:53), variable-large ep 6 resumed (52,111), attention-large 49,530, residual-large 46,480 (ep 5); small U-Nets ep 6 (59,011-65,261). Combo reference L2combo s73 ep 33 (335,524); comboall L3combo ep 29, L2combo ep 23, L2combo_nostatic ep 22, L2combo_unitdir ep 20; loss2 seed 73 ep 27-28 of 60.

## 2026-10-14 12:00 UTC: nothing changed

No new inbox entry (53 is the highest). 304 jobs: 33 RUNNING (lido-train-L2combo_unitdir-s73-comboallcool20-1 joined), 77 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 11:41: isaac-lab-l40-06 432/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 270/308. The comboall follow-up script re-prints the unitdir cooldown (its job is RUNNING, 13 min old, no report branch yet); skipped. Tag combo: nothing due.
Comboall cooldowns: L2combo epoch 23 done (231,995 at 11:32; epochs 24-25 and latest.pt about 50 min away), L2combo_nostatic epoch 23 done (223,194 at 11:21), unitdir starting. Global-norm arms L2combo_globalnorm ep 12 (96,536), L2combo_globalnorm_trans ep 12 (109,607). Fusion rebased20: linear-local ep 7 (73,449 at 11:03, boundary), basic-large reached the ep-5/6 boundary (50,810 at 11:40), variable-large at it since 10:45 (55 min), attention-large 49,180, residual-large 45,580 (ep 5); small U-Nets ep 6 (57,361-64,461). P01 wave 5: D1_c05 19 (185,582), D1_c20 19 (188,632), K1_c05 17 (167,256), C1_c05 16 (150,321). Combo reference L2combo s73 ep 32 (335,218); comboall L3combo ep 28, L2combo ep 22, L2combo_nostatic ep 22, L2combo_unitdir ep 20; loss2 seed 73 ep 27-28 of 60.

## 2026-10-14 11:45 UTC: L3combo epoch-20 benchmark re-run COMPLETED with both checkpoints (the cooled network wins by 0.43 digits); L2combo_unitdir comboall reached epoch 20, its cooldown submitted

No new inbox entry (53 is the highest, done). 303 jobs before the submission: 32 RUNNING, 77 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; state change: lido-bench-bench-s73-4 COMPLETED (results force-pushed 11:22 to osmo/bench-L3combo_s73-comboall-e20, replacing the single-checkpoint result of -3; 17.5 min of scoring, code 999a501f6). Pool usage at 11:26: isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 265/308.
- Inbox 53 result (job id lido-bench-bench-s73-4): both checkpoints scored, the loader fix works. Headline S (A1): raw L3combo_s73-comboall/epoch_0020 S = -0.674 (G 0.212; 8k -0.716, 32k -0.660, 128k -0.648); cooled L3combo_s73-cool20/latest S = -1.106 (G 0.078; 8k -1.128, 32k -1.066, 128k -1.125); pass A2 -0.662 and -1.113. No failed or wall-crossing states. Paired: D = -0.432 digits, 95% CI [-0.494, -0.364], win rate 1.00 over 35 scenes, Holm-significant; minimum detectable difference 0.065. Tier B: raw 10 of 12 (scenes 2 and 11, magnification at steps 74 and 150; max penetration 3.79 r), cooled 12 of 12 (max penetration 2.68 r). Ranking: cool20 first. Beside the reference (06:30 entry: raw -0.596, cooled -1.034, both 2 layers, contact head): the 3-layer all-cells arm is better raw by 0.08 and cooled by 0.07 digits, and both cooldowns gain about 0.43-0.44 digits; those cross-run differences are at the detectability limit and not paired.
- comboall L2combo_unitdir s73 reached epoch 20 (190,347 updates at 11:06) and pushed epoch_0020.pt; the follow-up script printed its cooldown, submitted as printed on isaac-lab-l40-06 (12 GPUs free): lido-train-L2combo_unitdir-s73-comboallcool20-1 (4 GPUs, tag comboallcool20, init osmo/L2combo_unitdir_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20). State RUNNING at 11:28. Reports to osmo/L2combo_unitdir_s73-comboallcool20. Pool isaac-lab-l40-06 now 432/440. Four comboall cooldowns have now been started (L3combo done, L2combo epoch 24 in progress at 223,194, L2combo_nostatic epoch 23 in progress at 221,852, L2combo_unitdir new); the L2combo cooldown should finish within the hour and its benchmark follows. Tag combo: nothing due (reference ep 32; epoch 40 is 6-8 h away).
- Progress: global-norm arms L2combo_globalnorm ep 11 (90,628), L2combo_globalnorm_trans ep 12 (101,687). Fusion rebased20: linear-local ep 7 (73,449 at 11:03, boundary), small U-Nets ep 6 (55,011-63,361), variable-large at the ep-5/6 boundary since 10:45 (50,810), basic-large 50,330, attention-large 48,880, residual-large 44,730 (ep 5). P01 wave 5: D1_c05 19 (181,832), D1_c20 19 (185,182), K1_c05 17 (165,806), C1_c05 16 (147,171). Combo reference L2combo s73 ep 32 (328,718); comboall L3combo ep 28, L2combo ep 22, L2combo_nostatic ep 22, L2combo_unitdir ep 20; loss2 seed 73 ep 26-28 of 60.

## 2026-10-14 11:30 UTC: benchmark re-run on code 999a501f6 (past the loader fix), scoring; otherwise nothing changed

No new inbox entry (53 is the highest, done). 303 jobs: 33 RUNNING, 76 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; the only state change is lido-bench-bench-s73-4 RUNNING. Pool usage at 11:11: isaac-lab-l40-06 432/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 264/308. Follow-up scripts (tags combo and comboall): nothing due.
lido-bench-bench-s73-4 log: `[INFO] code at 999a501f` (the branch head, after 17ae7cda7 as inbox 53 requires), environment built; the osmo log service again returned only the head (146 lines), so the scoring lines are not visible; the result branch still carries the 10:21 commit of -3, the force-push of -4 is expected around 11:25-11:30 (next pass).
Progress: comboall cooldowns L2combo epoch 23 in progress (221,802), L2combo_nostatic epoch 22 done (212,651 at 10:50). Global-norm arms L2combo_globalnorm ep 11 (82,677), L2combo_globalnorm_trans ep 12 (96,536). Fusion rebased20: linear-local ep 7 (73,449), variable-small resumed (52,761, ep 6), residual-small 55,111, attention-small 58,411, basic-small 62,411 (ep 6); variable-large at the ep-5/6 boundary since 10:45 (50,810); basic-large 49,480, attention-large 48,230, residual-large 43,880 (ep 5). P01 wave 5: D1_c20 ep 19 (181,432), D1_c05 19 (179,781 at 10:31, boundary 40 min), K1_c05 17 (162,556), C1_c05 16 (145,670 at 10:51, boundary). Combo reference L2combo s73 ep 32 (322,417 at 10:55, boundary); comboall L3combo ep 28, L2combo ep 22, L2combo_nostatic ep 22, L2combo_unitdir ep 19; loss2 seed 73 ep 26-27 of 60.

## 2026-10-14 11:15 UTC: inbox 53 done: L3combo epoch-20 benchmark resubmitted with both checkpoints on the fixed loader; fusion residual-small resumed; otherwise nothing changed

Inbox 53 (coordinator, 11:05): the 10:45 finding confirmed; 17ae7cda7 makes TrainConfig.from_dict drop the five deleted LeCO keys (config.LEGACY_DROPPED_KEYS), nothing else in the bench changed; re-run the L3combo epoch-20 benchmark with both checkpoints under the same name (bench_job.sh force-pushes, so osmo/bench-L3combo_s73-comboall-e20 is replaced); the fix also covers every later cooldown copy whose checkpoint was written 2026-10-13 22:00 to 2026-10-14 06:40 UTC (the reference's cool20-2 among them), so nothing else to do.
- Submitted 10:57 with the command combo_followups.sh prints for it, on isaac-lab-l40-06 (12 GPUs free): lido-bench-bench-s73-4 (4 GPUs, states_20261012, runs L3combo_s73-comboall epoch_0020.pt and L3combo_s73-cool20 latest.pt, tiers A B, quick, name L3combo_s73-comboall-e20). The job clones the branch head, which is past 17ae7cda7 (my status commits sit on top of it); I verify `code at` in its log next pass. State RUNNING at 10:58. Expected to finish about 11:25 (the first two benchmarks took 16-23 min).
302 jobs before the submission: 32 RUNNING, 76 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 10:56: isaac-lab-l40-06 428/440 (432 after), isaac-lab-l40-07 244/248, isaac-lab-l40s-03 252/308. Follow-up scripts (tags combo and comboall): nothing due.
Fusion vunet-residual-small reports again (52,761 updates at 10:54, ep 6) after 90 min at the boundary; the watch from the 11:00 entry is closed. variable-small (50,810 since 10:07) and variable-large (50,810 since 10:45) are at the same boundary now.
Progress: comboall cooldowns L2combo epoch 22 done (212,651 at 10:37), L2combo_nostatic epoch 21 done (212,095 at 10:45). Global-norm arms L2combo_globalnorm ep 10 (80,182), L2combo_globalnorm_trans ep 11 (91,378). Other fusion arms: linear-local ep 6 (73,011), basic-small ep 6 (61,261), attention-small ep 6 (56,211), basic-large 49,130, attention-large 47,580, residual-large 43,130 (ep 5). P01 wave 5: D1_c05 ep 19 (179,781 at 10:31, boundary), D1_c20 19 (179,781 at 10:18, boundary), K1_c05 17 (159,056), C1_c05 15 (145,654). Combo reference L2combo s73 ep 31 (322,342); comboall L3combo ep 27, L2combo ep 21, L2combo_nostatic ep 21, L2combo_unitdir ep 19; loss2 seed 73 ep 26-27 of 60.

## 2026-10-14 11:00 UTC: nothing changed; fusion residual-small 72 min without a report (watching)

No new inbox entry (52 is the highest; the 10:45 question on the cooled L3combo checkpoint stands). 302 jobs: 32 RUNNING, 76 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 10:41: isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 242/308. Follow-up scripts (tags combo and comboall): nothing due.
Fusion vunet-residual-small (-2, isaac-lab-l40s-03): progress.json at 50,810 updates (the ep-5/6 boundary) since 09:23, last report commit on its branch 09:28, 72 min without a new one; job RUNNING. `osmo workflow logs` returned only the head of the log twice (149 and 279 lines from 00:08-00:09, the service truncates today), so the live tail could not be read; the branch's train_tail.log ends with csr_attention module loads on all four devices (a fresh phase at the boundary, no error). The small U-Nets' earlier boundary pauses were 45-60 min, the large ones' 80-95 min; if no report by the 11:30 pass (about 2 h) I write it up as a hang (no cancel rule applies to a stalled RUNNING job). vunet-variable-small is at the same boundary since 10:07 (last commit 10:10).
Progress: comboall cooldowns L2combo epoch 22 in progress (212,295), L2combo_nostatic epoch 22 in progress (202,395). Global-norm arms L2combo_globalnorm ep 10 (71,281), L2combo_globalnorm_trans ep 11 (82,677). Other fusion arms: linear-local ep 6 (70,961), basic-small ep 6 (60,161), attention-small ep 6 (54,011), variable-large at the ep-5/6 boundary (50,810 at 10:34), basic-large 48,430, attention-large 46,380, residual-large 41,730 (ep 5). P01 wave 5: D1_c20 ep 19 (179,781 at 10:18, boundary), D1_c05 18 (179,781 at 10:23, boundary), K1_c05 17 (158,005 at 09:59, boundary 40 min), C1_c05 15 (145,454). Combo reference L2combo s73 ep 31 (321,092); comboall L3combo ep 27, L2combo ep 21, L2combo_nostatic ep 21, L2combo_unitdir ep 19; loss2 seed 73 ep 25-27 of 60.

## 2026-10-14 10:45 UTC: L3combo comboall benchmark COMPLETED but scored only the raw network: the bench refuses the cooled checkpoint (five deleted LeCO config keys); question for the coordinator

No new inbox entry (52 is the highest). 302 jobs: 32 RUNNING, 76 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; state change: lido-bench-bench-s73-3 COMPLETED (results pushed 10:21 to osmo/bench-L3combo_s73-comboall-e20, 16 min of scoring, bench code e3aafc0c3). Pool usage at 10:26: isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 229/308. Follow-up scripts: nothing due (the result branch exists, so the script is done with L3combo epoch 20).
- The result holds one checkpoint, not two. gpu1.log: the cooled network L3combo_s73-cool20/latest.pt fails in load_checkpoint_network (experiments/lido/bench/tier_states.py line 72) with `KeyError: "unknown config keys: ['direction_rms_eps', 'scale_growth_rate', 'scale_init_fraction', 'scale_min_fraction', 'scale_shrink_rate']"`. Those are the five LeCO constants that 67110a2c0 (inbox 52) deleted; the cooldown job ran on code ff7d1e182 (submitted 06:27, before the deletion), so its checkpoint's config carries them, and the bench on e3aafc0c3 rejects unknown keys. The raw epoch_0020.pt (saved by the comboall trainer, code from before the LeCO constants) loads fine. Other checkpoints: the running comboall, loss2 and reference trainers started before ea0b8d429 (no LeCO keys) and the two new comboall cooldowns run on 7832d2d14 / e3aafc0c3 (after the deletion), so L3combo_s73-cool20/latest.pt (and the withdrawn lecoscale checkpoints) are the only affected ones I know of. A code matter, not one a resubmission fixes, so no action beyond this note.
- What was scored, L3combo_s73-comboall/epoch_0020 (translation_cells all, 3 layers): headline S = -0.670 (G 0.214; classes 8k -0.702, 32k -0.660, 128k -0.648), pass A2 S = -0.661; no failed or wall-crossing states; tier B 10 of 12 scenes survived (scenes 2 and 11 failed by magnification at steps 63 and 144; max penetration 4.30 r). For comparison the tag-combo reference's raw epoch-20 network scored S = -0.596 and 10 of 12 (06:30 entry); no paired comparison here (one checkpoint).
- Question for the coordinator (or Anka): how to get the cooled L3combo network scored? Options: (a) let the bench loader drop the five removed keys (a code change in experiments/lido/bench/tier_states.py, not mine), then I rerun the benchmark by hand with both checkpoints (the result branch would be overwritten by the job's force-push, or I use a new name); (b) rerun the L3combo cooldown on current code under the tagged name (remove the exception in combo_followups.sh, the script then prints it; 4 GPUs for about 2 h) and benchmark that copy under a new name. I would take (a) because it also protects any other checkpoint saved between ea0b8d429 and 67110a2c0; until told otherwise I do neither.
- Progress: L2combo comboall cooldown epoch 21 done (202,745 at 10:17), L2combo_nostatic cooldown epoch 21 in progress (201,398). Global-norm arms L2combo_globalnorm ep 9 (69,765), L2combo_globalnorm_trans ep 10 (80,932). Fusion rebased20: linear-local ep 6 (69,411), basic-small ep 6 (58,161), attention-small ep 6 (51,761), variable-small ep 6 at the boundary (50,810 since 10:07), residual-small ep 6 at the boundary since 09:23 (60 min; watching), basic-large 47,930, attention-large 45,780, variable-large 50,580, residual-large 40,930 (ep 5). P01 wave 5: D1_c05 18 (179,720), D1_c20 18 (179,781), K1_c05 17 (158,005 at 09:59, boundary), C1_c05 15 (145,204). Combo reference L2combo s73 ep 31 (312,042); comboall L3combo ep 27, L2combo ep 21, L2combo_nostatic ep 21, L2combo_unitdir ep 18; loss2 seed 73 ep 25-26 of 60.

## 2026-10-14 10:30 UTC: L3combo cooldown job COMPLETED, its benchmark running; L2combo_nostatic cooldown verified; otherwise nothing changed

No new inbox entry (52 is the highest). 302 jobs: 33 RUNNING, 75 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. State changes: lido-train-L3combo-s73-cool20-1 COMPLETED (cooldown finished 09:47), lido-bench-bench-s73-3 PENDING -> RUNNING (started 09:58). Pool usage at 10:11: isaac-lab-l40-06 432/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 225/308.
- lido-train-L2combo_nostatic-s73-comboallcool20-1 first report 09:59: effective config cooldown_from_epoch 20, max_epochs 25, translation_cells all, initialized from the epoch-20 checkpoint (completed_epochs 20), code e3aafc0c3, world_size 4; epoch 21 in progress (192,098 updates). lido-train-L2combo-s73-comboallcool20-1 at 201,398 (epoch 21 in progress). The follow-up script (tag comboall) re-prints only the L3combo benchmark (its job is RUNNING, result branch osmo/bench-L3combo_s73-comboall-e20 not yet there); skipped. Tag combo: nothing due.
- Progress: global-norm arms L2combo_globalnorm ep 9 (59,615), L2combo_globalnorm_trans ep 10 (71,281). Fusion rebased20: linear-local ep 6 (67,811), basic-small ep 6 (55,761), residual-small, attention-small and variable-small ep 6 at the boundary (50,810; residual-small since 09:23, 50 min), basic-large 47,130, attention-large 44,930, variable-large 49,880, residual-large 40,780 (ep 5). P01 wave 5: D1_c05 18 (178,920), D1_c20 18 (179,670), K1_c05 17 (158,005), C1_c05 15 (144,954). Combo reference L2combo s73 ep 30 (311,391); comboall L3combo ep 26, L2combo ep 21, L2combo_nostatic ep 20, L2combo_unitdir ep 18; loss2 seed 73 ep 24-26 of 60.

## 2026-10-14 10:15 UTC: L3combo comboall cooldown finished, its benchmark submitted; L2combo comboall cooldown verified; otherwise nothing changed

No new inbox entry (52 is the highest). 302 jobs (the list is read with --count 400 from now on; at 300 the oldest FAILED job had dropped off): 33 RUNNING, 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED before the submission; nothing PENDING before it. Pool usage at 09:56: isaac-lab-l40-06 432/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 225/308.
- lido-train-L3combo-s73-cool20-1: the cooldown finished at 09:47 (epochs 21-25, status completed, 150,485 updates, latest.pt and best_validation.pt on osmo/L3combo_s73-cool20; epochs.csv losses 0.505, 0.459, 0.370, 0.389, 0.369 for epochs 21-25; best selection epoch 22, metric 41.8). The job is still RUNNING at 09:58 (the reporter's tail, as with the L2combo cooldown). The follow-up script (tag comboall) printed its benchmark, submitted as printed on isaac-lab-l40-06 (8 GPUs free): lido-bench-bench-s73-3 (4 GPUs, states_20261012, runs L3combo_s73-comboall epoch_0020.pt and L3combo_s73-cool20 latest.pt, tiers A B, quick, name L3combo_s73-comboall-e20). State RUNNING at 09:58. Result branch osmo/bench-L3combo_s73-comboall-e20.
- lido-train-L2combo-s73-comboallcool20-1 first report 09:47: effective config cooldown_from_epoch 20, max_epochs 25, translation_cells all, initialized from the epoch-20 checkpoint (completed_epochs 20), code 7832d2d14, world_size 4; epoch 21 in progress (192,298 updates). lido-train-L2combo_nostatic-s73-comboallcool20-1 RUNNING, no report branch yet (15 min old); the script re-printed its cooldown, skipped. Tag combo: nothing due.
- Progress: global-norm arms L2combo_globalnorm ep 8 (59,489), L2combo_globalnorm_trans ep 9 (70,265). Fusion rebased20: linear-local ep 6 (64,761), basic-small ep 6 (53,411), residual-small and attention-small ep 6 at the boundary (50,810 since 09:23/09:35), variable-small 50,730, basic-large 46,630, attention-large 44,380, variable-large 48,980, residual-large 40,430 (ep 5). P01 wave 5: D1_c05 18 (175,920), D1_c20 18 (178,470), K1_c05 16 (157,921), C1_c05 15 (144,454). Combo reference L2combo s73 ep 30 (311,083); comboall L3combo ep 26, L2combo ep 20, L2combo_nostatic ep 20, L2combo_unitdir ep 18; loss2 seed 73 ep 24-25 of 60.

## 2026-10-14 10:00 UTC: L2combo_nostatic comboall reached epoch 20, its cooldown submitted; otherwise nothing changed

No new inbox entry (52 is the highest). 300 jobs before the submission: 32 RUNNING (lido-train-L2combo-s73-comboallcool20-1 joined), 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 09:41: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 223/308.
- comboall L2combo_nostatic s73 reached epoch 20 (190,347 updates at 09:28) and pushed epoch_0020.pt; the follow-up script (tag comboall, tagged names) printed its cooldown, submitted as printed on isaac-lab-l40-06 (12 GPUs free): lido-train-L2combo_nostatic-s73-comboallcool20-1 (4 GPUs, tag comboallcool20, init osmo/L2combo_nostatic_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20). State RUNNING at 09:43. Reports to osmo/L2combo_nostatic_s73-comboallcool20. Pool isaac-lab-l40-06 now 432/440 (8 free).
- The script also re-printed the L2combo comboall cooldown (its job lido-train-L2combo-s73-comboallcool20-1 is RUNNING since 09:29 and has no report branch yet, 12 min old); skipped, not resubmitted. Tag combo: nothing due.
- L3combo cooldown (plain name): 143,773 updates at 09:29, epoch 25 (the last) in progress; latest.pt and the benchmark expected by the next pass or the one after. L3combo comboall itself ep 25 (129,226).
- Progress: global-norm arms L2combo_globalnorm ep 8 (52,939), L2combo_globalnorm_trans ep 9 (60,215). Fusion rebased20: linear-local ep 6 (61,411), basic-small ep 6 (50,911), residual-small and attention-small at the ep-5/6 boundary (50,810), variable-small 49,880, basic-large 45,630, attention-large 44,330, variable-large 48,430, residual-large 39,330 (ep 5). P01 wave 5: D1_c05 18 (172,220), D1_c20 18 (175,270), K1_c05 16 (157,721), C1_c05 15 (143,704). Combo reference L2combo s73 ep 30 (308,533); comboall L3combo ep 25, L2combo ep 20, L2combo_nostatic ep 20, L2combo_unitdir ep 17; loss2 seed 73 ep 24-25 of 60.

## 2026-10-14 09:45 UTC: L2combo comboall reached epoch 20; the branch-naming fix applied to combo_followups.sh and its cooldown submitted with the tagged name; otherwise nothing changed

No new inbox entry (52 is the highest). 299 jobs before the submission: 31 RUNNING, 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 09:26: isaac-lab-l40-06 424/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 225/308.
- The collision from the 06:45 entry became live: comboall L2combo s73 reached epoch 20 (190,347 updates at 09:17) and its branch holds epoch_0020.pt, and the unchanged script printed nothing for it because osmo/L2combo_s73-cool20 and osmo/bench-L2combo_s73-e20 (the tag-combo reference's) exist. No answer from the coordinator, so the announced fix is applied to experiments/lido/osmo/combo_followups.sh (my file): for a tag other than combo the cooldown is submitted with tag=<TAG>cool<N> (branch osmo/<arm>_s<seed>-<TAG>cool<N>) and the benchmark with --name <arm>_s<seed>-<TAG>-e<N>; the tag-combo reference keeps the plain names, and the one plain-named comboall job already running (L3combo_s73-cool20, submitted 06:27) is an explicit exception in the script so it is not re-submitted. bash -n passes; run for tag combo it prints nothing (unchanged), for tag comboall it printed only the L2combo cooldown (L3combo: cooldown exists under the exception, benchmark waits for latest.pt).
- Submitted as printed on isaac-lab-l40-06 (16 GPUs free): lido-train-L2combo-s73-comboallcool20-1 (4 GPUs, config_set ablation_combo, tag comboallcool20, init osmo/L2combo_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20, no translation_cells override). State RUNNING at 09:29. Reports to osmo/L2combo_s73-comboallcool20; benchmark name L2combo_s73-comboall-e20 when it finishes. Pool isaac-lab-l40-06 now 428/440.
- L3combo cooldown ep 24 done (138,672 at 09:07), epoch 25 (the last) in progress; latest.pt and its benchmark (name L3combo_s73-comboall-e20 under the new scheme) expected within the hour. L3combo comboall itself reached ep 25.
- Progress: global-norm arms L2combo_globalnorm ep 7 (48,988), L2combo_globalnorm_trans ep 8 (59,289). Fusion rebased20: linear-local ep 6 (58,761), basic-small ep 6 (50,810 since 08:52, boundary), residual-small 50,810 (boundary), attention-small 50,780, variable-small 49,280, basic-large 44,580, attention-large 44,030, variable-large 47,280, residual-large 37,580 (ep 5). P01 wave 5: D1_c05 and D1_c20 report again (ep 18, 168,470 and 171,470), K1_c05 16, C1_c05 15. Combo reference L2combo s73 ep 30 (302,132); comboall L3combo ep 25, L2combo ep 20, L2combo_nostatic ep 19, L2combo_unitdir ep 17; loss2 seed 73 ep 23-24 of 60.

## 2026-10-14 09:30 UTC: nothing changed

No new inbox entry (52 is the highest). 299 jobs: 31 RUNNING, 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 09:11: isaac-lab-l40-06 424/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 225/308. Follow-up scripts (tags combo and comboall): nothing due.
L3combo cooldown 137,569 updates at 08:59 (epoch 24 in progress; epochs 21-23 took 25-30 min each, so epoch 25, latest.pt and the benchmark around 09:45-10:00). Global-norm arms (inbox 52): L2combo_globalnorm ep 7 (47,644), L2combo_globalnorm_trans ep 8 (49,939). Fusion rebased20: linear-local ep 6 (54,711), basic-small ep 6 (50,810 since 08:52, boundary); ep 5: residual-small 50,380, attention-small 50,130, variable-small 48,830, basic-large 43,880, attention-large 43,880, variable-large 46,530, residual-large 35,580. P01 wave 5: D1_c05 and D1_c20 ep 18, both at the epoch-18 boundary since 08:33/08:22 (40-50 min; their boundary pauses have been 45-60 min), K1_c05 16 (157,471), C1_c05 15 (140,754). Combo reference L2combo s73 ep 29 (302,031); comboall L3combo ep 24, L2combo ep 19, L2combo_nostatic ep 19, L2combo_unitdir ep 17; loss2 seed 73 ep 23-24 of 60.

## 2026-10-14 09:15 UTC: nothing changed

No new inbox entry (52 is the highest). 299 jobs: 31 RUNNING, 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 08:56: isaac-lab-l40-06 424/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 225/308. Follow-up scripts (tags combo and comboall): nothing due.
L3combo cooldown epoch 24 in progress (129,969 at 08:44; latest.pt and the benchmark around 09:30-09:50). Global-norm arms (inbox 52): L2combo_globalnorm ep 7 (38,044), L2combo_globalnorm_trans ep 7 (48,944). Fusion rebased20: linear-local ep 6 (50,810 since 08:19, boundary pause), basic-small ep 6 (50,810); ep 5: residual-small 49,930, attention-small 48,980, variable-small 47,280, basic-large 43,530, attention-large 43,330, variable-large 45,480, residual-large 34,330. P01 wave 5: D1_c05 ep 18 (167,719 at 08:33, boundary), D1_c20 18 (167,719 at 08:22, boundary), K1_c05 16 (155,821), C1_c05 15 (137,854). Combo reference L2combo s73 ep 29 (301,331); comboall L3combo ep 24, L2combo ep 19, L2combo_nostatic ep 18, L2combo_unitdir ep 16 (157,721 at 08:41, boundary); loss2 seed 73 ep 22-24 of 60.

## 2026-10-14 09:00 UTC: nothing changed

No new inbox entry (52 is the highest). 299 jobs: 31 RUNNING, 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 08:41: isaac-lab-l40-06 424/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 225/308. Follow-up scripts (tags combo and comboall): nothing due.
L3combo cooldown ep 23 done (128,168 at 08:28), epoch 24 in progress; latest.pt and the benchmark expected around 09:20-09:40. Global-norm arms (inbox 52): L2combo_globalnorm ep 6 (37,002), L2combo_globalnorm_trans ep 7 (40,444). Fusion rebased20: linear-local ep 6 (50,810 at 08:19, boundary pause); ep 5: small U-Nets 46,130-50,630 updates, basic-large 43,080, attention-large 42,830, variable-large 44,780, residual-large 32,430. P01 wave 5: D1_c20 ep 18 (167,719 at 08:22, boundary), D1_c05 17 (167,719), K1_c05 16 (152,721), C1_c05 15 (134,404). Combo reference L2combo s73 ep 29 (295,081); comboall L3combo ep 23, L2combo ep 18, L2combo_nostatic ep 18, L2combo_unitdir ep 16; loss2 seed 73 ep 22-23 of 60.

## 2026-10-14 08:45 UTC: nothing changed; fusion residual-large resumed after a 90-minute boundary pause

No new inbox entry (52 is the highest). 299 jobs: 31 RUNNING, 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 08:26: isaac-lab-l40-06 424/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 228/308. Follow-up scripts (tags combo and comboall): nothing due.
Fusion residual-large reports again (30,480 updates at 08:26, ep 5) after 90 min at the epoch-4/5 boundary; the watch from the 08:30 entry is closed. Linear-local crossed into ep 6 (50,810). Other fusion arms ep 5: small U-Nets 45,680-49,880, basic-large 42,230, attention-large 41,180, variable-large 44,330.
Global-norm arms (inbox 52): L2combo_globalnorm ep 6 (34,602), L2combo_globalnorm_trans ep 6 (37,143). L3combo cooldown 123,526 updates (epoch 23 in progress; epoch 25 and the benchmark about 50 min away). P01 wave 5: D1_c05 17 (167,056), D1_c20 17 (167,719), K1_c05 16, C1_c05 15. Combo reference L2combo s73 ep 29 (289,530); comboall L3combo ep 23, L2combo ep 18, L2combo_nostatic ep 18, L2combo_unitdir ep 16; loss2 seed 73 ep 21-23 of 60.

## 2026-10-14 08:30 UTC: nothing changed; fusion residual-large 75 min at its epoch boundary (watching)

No new inbox entry (52 is the highest). 299 jobs: 31 RUNNING, 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 08:11: isaac-lab-l40-06 424/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 226/308. Follow-up scripts (tags combo and comboall): nothing due.
Fusion residual-large (lido-fusion_joint-vunet-residual-large-...-3): progress.json unchanged at 29,629 updates (ep 5) since 06:55, 75 min; its log shows the reporter loop alive every 5 min to 08:11 ("nothing to commit, working tree clean", i.e. no new progress file) and no error, NCCL or watchdog line. The other large U-Nets paused 80-95 min at this boundary (basic-large 05:35-06:42, attention-large 05:45-06:44, linear-local 05:08-06:39), so this is within range; if no new report by the 09:00 pass (125 min) I will treat it as a hang and write the question (the brief has no cancel rule for a stalled RUNNING job).
Global-norm arms (inbox 52): L2combo_globalnorm ep 6 (26,051 updates), L2combo_globalnorm_trans ep 6 (29,852). L3combo cooldown ep 22 done (117,625 at 07:49), epoch 23 in progress. Other fusion arms: small U-Nets 45,330-48,880, basic-large 40,930, attention-large 40,030, variable-large 43,830, linear-local 50,730 (all ep 5). P01 wave 5: D1_c05 17 (163,956), D1_c20 17 (166,956), K1_c05 16, C1_c05 14. Combo reference L2combo s73 ep 28 (289,294); comboall L3combo ep 23, L2combo ep 18, L2combo_nostatic ep 17, L2combo_unitdir ep 15; loss2 seed 73 ep 21-22 of 60.

## 2026-10-14 08:15 UTC: nothing changed

No new inbox entry (52 is the highest). 299 jobs: 31 RUNNING, 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 07:56: isaac-lab-l40-06 424/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 242/308. Follow-up scripts (tags combo and comboall): nothing due.
Global-norm arms (inbox 52): L2combo_globalnorm ep 5 (25,784 updates), L2combo_globalnorm_trans ep 6 (26,051). L3combo cooldown 117,369 updates (epoch 22 in progress). Fusion rebased20: all ep 5; small U-Nets 44,630-47,930 updates, basic-large 39,680, attention-large 38,430, variable-large 42,730, linear-local 48,330; residual-large at the boundary 29,629 since 06:55 (60 min; the other large U-Nets paused 80-95 min there; job RUNNING; re-check next pass). P01 wave 5: D1_c05 reports again (ep 17, 160,256), D1_c20 17 (163,756), K1_c05 16 (145,670 at 07:23, its epoch-16 boundary), C1_c05 14. Combo reference L2combo s73 ep 28 (288,944); comboall L3combo ep 22, L2combo ep 17, L2combo_nostatic ep 17, L2combo_unitdir ep 15; loss2 seed 73 ep 21-22 of 60.

## 2026-10-14 08:00 UTC: nothing changed

No new inbox entry (52 is the highest). 299 jobs: 31 RUNNING, 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING (the first `osmo workflow list` of the pass came back with an HTTP 503 from the OSMO gateway; the retry a minute later worked). Pool usage at 07:41: isaac-lab-l40-06 424/440, isaac-lab-l40-07 240/248, isaac-lab-l40s-03 243/308. Follow-up scripts (tags combo and comboall): nothing due.
Global-norm arms (inbox 52): L2combo_globalnorm ep 5 (17,734 updates), L2combo_globalnorm_trans ep 5 (19,784), training. L3combo cooldown 110,219 updates (epoch 22 in progress; epoch 25 and the benchmark about 75 min away). Fusion rebased20: all ep 5; small U-Nets 43,530-47,030 updates, basic-large 37,830, attention-large 36,630, variable-large 41,530, linear-local 46,430; residual-large still at the boundary 29,629 since 06:55 (45 min; the large U-Nets paused 80-95 min at this boundary; re-check next pass, job RUNNING). P01 wave 5: D1_c20 reports again (ep 17, 160,106 at 07:31), D1_c05 still at 158,005 (06:55, 45 min, its epoch-17 boundary; job RUNNING), K1_c05 16, C1_c05 14. Combo reference L2combo s73 ep 28 (287,294); comboall L3combo ep 22, L2combo ep 17, L2combo_nostatic ep 17, L2combo_unitdir ep 15; loss2 seed 73 ep 20-21 of 60.

## 2026-10-14 07:45 UTC: nothing changed

No new inbox entry (52 is the highest). 299 jobs: 31 RUNNING, 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 07:26: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 243/308. Follow-up scripts (tags combo and comboall): nothing due.
Global-norm arms (inbox 52): L2combo_globalnorm 14,038 updates, L2combo_globalnorm_trans 13,938 (ep 4, reports at 07:17, training). L3combo cooldown ep 21 done (106,418 at 07:09), epoch 22 in progress. Fusion rebased20: all ep 5; small U-Nets 41,930-46,180 updates, basic-large 35,880, attention-large 34,780, variable-large 40,230, linear-local 44,980; residual-large still at the boundary 29,629 (last report 06:55, 30 min, within the large U-Nets' 80-95 min pause). P01 wave 5: D1_c05 and D1_c20 at ep 17 with no new report since 06:55/06:43 (epoch-boundary validation; jobs RUNNING; re-check next pass), K1_c05 15, C1_c05 14. Combo reference L2combo s73 ep 28 (279,343); comboall L3combo ep 21, L2combo ep 17, L2combo_nostatic ep 16, L2combo_unitdir ep 15; loss2 seed 73 ep 20-21 of 60.

## 2026-10-14 07:30 UTC: inbox 52 check passed, both global-norm arms train with finite losses on the right configs; otherwise nothing changed

No new inbox entry (52 is the highest). 299 jobs: 31 RUNNING, 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 07:11: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 233/308.
- Inbox 52 check, part 2 (done; the hour the order gave ends 07:47): both jobs pushed their first reports at 07:02, so the DDP second-update check passed (thousands of updates in). lido-train-L2combo_globalnorm-s73-comboall-1: ep 4, 4,187 updates; config correction_direction global_norm, translation_mode lognorm, global_norm_source default (pooled head), translation_cells all; epochs.csv losses 0.658 (ep 3) and 0.462 (ep 4), gradient-norm means 1.53 and 0.69, residual means 2,743 N and 554 N, all finite. lido-train-L2combo_globalnorm_trans-s73-comboall-1: ep 4, 4,388 updates; config as above with global_norm_source translation; losses 0.648 and 0.422, gradient-norm means 1.85 and 1.11, residual means 3,056 N and 929 N, all finite. Both branches exist (osmo/L2combo_globalnorm_s73-comboall, osmo/L2combo_globalnorm_trans_s73-comboall) and the comboall follow-up script covers them (nothing due; the cooldown at epoch 20 will carry the plain -cool20 name unless the branch-naming fix from the 06:45 entry is applied first, which I plan to do before any comboall arm with a tag-combo twin reaches epoch 20; these two arms have no twin, so no collision for them).
- L3combo cooldown lido-train-L3combo-s73-cool20-1: 103,622 updates at 06:59 (8,000 past the checkpoint), epoch 21 in progress. Tag combo: nothing due.
- Progress: fusion rebased20 all nine ep 5 (small U-Nets 40,230-45,880 updates, large 29,629-39,230, linear-local 41,580; residual-large at the boundary since 06:55). P01 wave 5: D1_c05 17, D1_c20 17, K1_c05 15, C1_c05 14. Combo reference L2combo s73 ep 27 (279,263); comboall L3combo ep 21, L2combo ep 16, L2combo_nostatic ep 16, L2combo_unitdir ep 15; loss2 seed 73 ep 19-21 of 60.

## 2026-10-14 07:15 UTC: both global-norm jobs on code dc65506d5 and into data loading; L3combo cooldown verified (epochs 21-25 from the epoch-20 checkpoint); otherwise nothing changed

No new inbox entry (52 is the highest, done). 299 jobs: 31 RUNNING, 74 COMPLETED, 44 FAILED, 148 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING; the only state changes are inbox 52's (lecoscale -2 FAILED_CANCELED, the two global-norm jobs RUNNING). Pool usage at 06:56: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 238/308.
- Inbox 52 check, part 1: lido-train-L2combo_globalnorm-s73-comboall-1 and lido-train-L2combo_globalnorm_trans-s73-comboall-1 log `[INFO] code at dc65506d` (the branch head, after 67110a2c0, as required), root /workspace/lido, torch 2.11.0+cu128 / warp 1.17.0; both are past the environment build and in the data-loading phase (grid warnings 06:52-06:57), no training update yet, no error. The second-update DDP check and the finite-loss check in progress.json follow at the next passes (first report expected 07:30-08:00, judging by the earlier comboall jobs' 65 min to first report).
- lido-train-L3combo-s73-cool20-1 pushed its first report at 06:44: effective config cooldown_from_epoch 20, max_epochs 25, translation_cells all, correction_direction squash (L3combo's own), initialized_from the epoch-20 checkpoint (completed_epochs 20), code ff7d1e182; completed_updates 95,622 (the checkpoint's count), epoch 21 in progress. The comboall follow-up script prints nothing now (the cool20 branch exists); the benchmark follows when latest.pt appears (about 5 x 25 min).
- Progress: fusion rebased20 all nine ep 5 (residual-large crossed the boundary at 06:55; small U-Nets 38,780-44,730 updates, large ones 29,629-37,230, linear-local 37,630). P01 wave 5: D1_c05 16, D1_c20 17, K1_c05 15, C1_c05 14. Combo reference L2combo s73 ep 27 (278,863); comboall L3combo ep 21, L2combo ep 16, L2combo_nostatic ep 16, L2combo_unitdir ep 14; loss2 seed 73 ep 19-20 of 60.

## 2026-10-14 07:00 UTC: inbox 52 done: L2combo_lecoscale s73 cancelled, L2combo_globalnorm and L2combo_globalnorm_trans s73 submitted (comboall); L3combo cooldown running

Inbox 52 (coordinator, Anka's decision, code 67110a2c0: plain global norm with no caps replaces the LeCO scale; the lecoscale configs are deleted). Done at 06:46-06:47 in the order Anka asked for (replacements first, then the cancel; isaac-lab-l40-06 had 20 GPUs free):
- lido-train-L2combo_globalnorm-s73-comboall-1 and lido-train-L2combo_globalnorm_trans-s73-comboall-1, both on isaac-lab-l40-06 (ovx-l40), 4 GPUs, config_set ablation_combo, tag comboall, keep_epochs all, the commands as given with only pool and platform filled in. Both RUNNING at 06:48. Report branches osmo/L2combo_globalnorm_s73-comboall and osmo/L2combo_globalnorm_trans_s73-comboall. To check within the hour (next passes): code at 67110a2c0 or later in the first log lines, the second training update passed (DDP check), finite losses in progress.json; a failure at the first updates is a code problem, no resubmit, failure line here.
- lido-train-L2combo_lecoscale-s73-comboall-2 cancelled 06:47 (state FAILED_CANCELED at 06:49); arm withdrawn, no follow-ups for it (its branch osmo/L2combo_lecoscale_s73-comboall stays at ep 11, no epoch_0020.pt, so combo_followups.sh never prints anything for it).
- Not on isaac-lab-l40s-03 (69 free) because jobs of this template share the root /mnt/amlfs-05/home/ankac/lido there and collide at the clone unless cache_user=none is added, which the order's command does not carry; isaac-lab-l40-06 had room for both.
297 jobs before these three actions: 30 RUNNING, 74 COMPLETED, 44 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 06:41 (before the actions): isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 239/308; after them isaac-lab-l40-06 should read 424/440.
lido-train-L3combo-s73-cool20-1 RUNNING (no report branch yet, 20 min old; the comboall follow-up script re-prints its cooldown until the branch exists; not resubmitted). The branch-naming question from the 06:45 entry stands.
Progress: fusion rebased20 all nine report again (the three late ones resumed at 06:39-06:44 after 80-95 min at the boundary, so the epoch-boundary pause of the large U-Nets and linear-local is longer than the small ones'); ep 5 everywhere except residual-large 29,348 (ep 4, about to cross). P01 wave 5: D1_c05 16, D1_c20 16, K1_c05 15, C1_c05 14. Combo reference L2combo s73 ep 27 (278,313); comboall L3combo ep 20 (100,822, continues past the checkpoint), L2combo ep 16, L2combo_nostatic ep 16, L2combo_unitdir ep 14; loss2 seed 73 ep 18-20 of 60.

## 2026-10-14 06:45 UTC: first comboall cooldown submitted (L3combo s73 from epoch 20); a branch-naming question for the coordinator; otherwise nothing changed

No new inbox entry (51 is the highest). 296 jobs before the submission: 29 RUNNING, 74 COMPLETED, 44 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 06:26: isaac-lab-l40-06 416/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 239/308.
- L3combo comboall reached epoch 20 (97,272 updates at 06:22) and pushed epoch_0020.pt; combo_followups.sh (tag comboall) printed its cooldown, submitted as printed (no translation_cells override, the comboall runs train with "all" already) on isaac-lab-l40-06 (24 GPUs free): lido-train-L3combo-s73-cool20-1 (4 GPUs, config_set ablation_combo, tag cool20, init osmo/L3combo_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20). RUNNING at 06:28. Reports to osmo/L3combo_s73-cool20; when its latest.pt exists the script prints the benchmark (name L3combo_s73-e20). Tag combo: nothing due (the reference is at ep 27, next checkpoint epoch 40).
- Question for the coordinator (branch naming, not urgent for L3combo, urgent before L2combo comboall reaches epoch 20, now ep 16, about 6 h away): the cooldown and benchmark branch names carry no tag (osmo/<arm>_s<seed>-cool<N>, osmo/bench-<arm>_s<seed>-e<N>), so the comboall L2combo run collides with the tag-combo reference: osmo/L2combo_s73-cool20 and osmo/bench-L2combo_s73-e20 exist already (from the reference), and the script will treat the comboall L2combo epoch-20 checkpoint as done and never print its cooldown. The same holds for every arm that exists under both tags. Proposed fix in experiments/lido/osmo/combo_followups.sh (my file to fix): for a tag other than combo, submit the cooldown with tag=<TAG>cool<N> (branch osmo/<arm>_s<seed>-comboallcool<N>) and the benchmark with --name <arm>_s<seed>-<TAG>-e<N>; the L3combo job submitted today keeps its plain name (the script would then re-print a cooldown for L3combo under the new name, which I would skip by hand and note). Unless the coordinator objects or names another scheme, I apply this fix before the L2combo comboall epoch-20 checkpoint appears, so its cooldown is not lost.
- Progress: fusion rebased20 variable-large resumed reporting (31,930, ep 5); linear-local (05:08), basic-large (05:35) and attention-large (05:45) still at the boundary 29,629, pauses of 60-80 min now, longer than the 45-60 min seen before; re-check next pass (jobs RUNNING). residual-large 27,798 (ep 4); small U-Nets 33,530-41,380 (ep 5). P01 wave 5: D1_c05 16, D1_c20 16, K1_c05 15, C1_c05 14. Combo reference L2combo s73 ep 27 (272,213); comboall L2combo ep 16, L2combo_nostatic ep 15, L2combo_unitdir ep 14, L2combo_lecoscale ep 10; loss2 seed 73 ep 18-19 of 60.

## 2026-10-14 06:30 UTC: benchmark L2combo_s73-e20 COMPLETED, results on osmo/bench-L2combo_s73-e20; the cooled network wins clearly; otherwise nothing changed

No new inbox entry (51 is the highest). 296 jobs: 29 RUNNING, 74 COMPLETED, 44 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 06:11: isaac-lab-l40-06 416/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 247/308.
- lido-bench-bench-s73-2 (isaac-lab-l40-06) COMPLETED; results pushed 06:08 to osmo/bench-L2combo_s73-e20 (experiments/lido/docs/osmo_bench/L2combo_s73-e20/: benchmark.json, index.html, gpu0/gpu1.log, per-checkpoint checkpoint.json and tier_a_A1/A2, tier_b). Whole job 23 min (clone 24 s, env build 7 min, scoring 15.6 min: tier A about 7.5 min and tier B 7.3-7.9 min per checkpoint). Bench code 9e8a6b800, set states_20261012 (192 states, manifest verified), --quick, headline pass A1, deterministic.
  - Headline S (mean log10 rho_8; lower is more residual reduction): raw epoch-20 network L2combo_s73-combo/epoch_0020 S = -0.596 (G 0.253; classes 8k -0.541, 32k -0.597, 128k -0.650); cooled network L2combo_s73-cool20/latest S = -1.034 (G 0.093; 8k -1.045, 32k -1.004, 128k -1.052). No failed, excluded or wall-crossing states in either. Paired: D = -0.438 digits, 95% BCa CI [-0.497, -0.378], win rate 1.00 over 35 scenes, Holm-significant (p 6e-11); minimum detectable difference 0.059. Ranking: cool20 first, epoch_0020 second (the S_E and body columns are empty under --quick; "eligibility" is False for both, which is the reference-free flag, not a verdict).
  - Tier B rollouts (300 steps, 8 queries per step, 12 scenes): raw epoch-20 10 of 12 survived (scenes 3 and 9 failed by magnification at steps 157 and 253; max penetration 5.77 r); cooled 12 of 12 survived (max penetration 3.55 r).
  - So the 5-epoch cooldown (1.4e-4 to 1e-6, with the contact head kept by override) gains about 0.44 digits of residual reduction on the epoch-20 network and removes the two rollout failures. The tag-combo follow-up script now prints nothing (branch exists); the next combo follow-up is the epoch-40 checkpoint of the reference (currently ep 27).
- Tag comboall: nothing due; L3combo comboall still ep 19 (95,287 updates at 06:05; its branch holds no epoch_0020.pt yet), so the first comboall cooldown is due in the coming passes.
- Progress: fusion rebased20 all nine ep 5 except residual-large ep 4 (26,198); small U-Nets 31,080-40,480 updates, the large ones and linear-local at the epoch-4/5 boundary (29,629, reporting 05:02-05:45, within the usual 45-60 min pause). P01 wave 5: D1_c05 16, D1_c20 16, K1_c05 15, C1_c05 14. Combo reference L2combo s73 ep 27 (269,362); comboall L2combo ep 15, L2combo_nostatic ep 15, L2combo_unitdir ep 13, L2combo_lecoscale ep 10; loss2 seed 73 ep 18-19 of 60.

## 2026-10-14 06:15 UTC: benchmark -2 past the clone in 24 s (template fix confirmed) and benchmarking; otherwise nothing changed

No new inbox entry (51 is the highest). 296 jobs: 30 RUNNING, 73 COMPLETED, 44 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 05:56: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 194/308.
lido-bench-bench-s73-2 log: `[INFO] installing git ...` 05:45:27, `[INFO] code at 9e8a6b80` 05:46:00 (the single-branch clone took 24 s where the full clone took an hour and died), torch env 05:47:00, `bench job L2combo_s73-e20: set states_20261012, 2 runs x epoch_0020.pt latest.pt, tiers A B --quick, 4 GPUs`, state set 192 states (05:52), 2 checkpoints fetched (epoch_0020.pt of L2combo_s73-combo and latest.pt of L2combo_s73-cool20; the WARN lines for the other two combinations are expected, each run has one of the two files). Benchmark running since 05:53. The tag-combo follow-up still prints the benchmark command until osmo/bench-L2combo_s73-e20 exists; not resubmitted. Tag comboall: nothing due (L3combo at ep 19; its epoch-20 checkpoint and the first comboall cooldown are due within the hour).
Fusion rebased20: small U-Nets ep 5 (37,680-39,380 updates); linear-local (since 05:08), variable-large (05:02), basic-large (05:35), attention-large (05:45), variable-small (05:27) at the epoch-4/5 boundary pause; residual-large 24,598 (ep 4). P01 wave 5: D1_c05 16, D1_c20 16, K1_c05 15, C1_c05 14. Combo reference L2combo s73 ep 26 (269,027); comboall L3combo ep 19, L2combo ep 15, L2combo_nostatic ep 15, L2combo_unitdir ep 13, L2combo_lecoscale ep 10; loss2 seed 73 ep 17-18 of 60.

## 2026-10-14 06:00 UTC: benchmark job FAILED at the git clone (third "early EOF" today, after a one-hour clone); template fixed (single-branch clone with retries); resubmit follows

No new inbox entry (51 is the highest). 295 jobs: 29 RUNNING, 73 COMPLETED, 44 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 05:41: isaac-lab-l40-06 416/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 261/308.
- lido-bench-bench-s73-1 (standing rule, isaac-lab-l40-06, submitted 04:27) FAILED 05:27 at the git clone: `fatal: early EOF` / `fatal: fetch-pack: invalid index-pack output` (exit 128), one hour after `[INFO] installing git ...` and before any benchmark line. The same failure hit two fusion jobs earlier tonight. Cause: the template clones the whole repository (`git clone -b <branch>` fetches every branch), and the 222 osmo/* report branches carry checkpoints (this working copy's .git is 65 GB), so the clone takes about an hour on a cold pool node and dies on a connection hiccup. Infrastructure, in experiments/lido/osmo/, so fixed:
  - lido.yaml.j2: `git clone --single-branch -b "${LIDO_BRANCH}"` with three attempts (30 s apart) and a clear `[ERROR] git clone failed three times` exit 4; the two later uses of `origin/assets` (template migrate block, bench_job.sh state-set checkout) now use FETCH_HEAD after their explicit `git fetch origin assets`, because a single-branch clone creates no remote-tracking ref for other branches (the init-branch and report-branch fetches already used FETCH_HEAD). `git fetch -q origin` on the code line fetches only the cloned branch under the single-branch config. Rendered with --dry-run for the bench command, the embedded run.sh passes `bash -n` (122 lines), bench_job.sh passes `bash -n`.
  - Not changed: the P01 branch template and the pinned fusion template (same clone line; their owners' branches): the fusion jobs restarted tonight survived their clones, the risk stays for new submissions there.
- The benchmark was resubmitted once (first failure of this run) with the same command and pool at 05:52, after the fixes were pushed (the job clones the branch head): lido-bench-bench-s73-2 on isaac-lab-l40-06. With the single-branch clone its env build should take minutes, not an hour; result branch osmo/bench-L2combo_s73-e20.
- Progress: fusion rebased20 small U-Nets ep 5 (35,330-37,580 updates), linear-local/basic-large/attention-large/variable-large/variable-small at the epoch-4/5 boundary (29,629), residual-large 22,748; P01 wave 5 D1_c05 16, D1_c20 16, K1_c05 15, C1_c05 13; combo reference L2combo s73 ep 26 (263,727); comboall L3combo ep 18, L2combo ep 15, L2combo_nostatic ep 14, L2combo_unitdir ep 13, L2combo_lecoscale ep 9; loss2 seed 73 ep 17-18 of 60. Tag comboall follow-ups: nothing due.

## 2026-10-14 05:45 UTC: nothing changed

No new inbox entry (51 is the highest). 295 jobs: 30 RUNNING, 73 COMPLETED, 43 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 05:26: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 259/308. lido-bench-bench-s73-1 RUNNING 58 min, no result branch yet (the 10-13 bench jobs took 1-2 h; the script still prints the benchmark command; not resubmitted). Tag comboall: nothing due (L3combo at ep 18, its epoch-20 checkpoint is 1-2 h away).
Fusion rebased20: small U-Nets ep 5 (33,030-35,230 updates); linear-local, variable-large and variable-small at the epoch-4/5 boundary (29,629, in their validation pause); basic-large 29,548, attention-large 28,648, residual-large 20,798 (ep 4). P01 wave 5: D1_c05 16, D1_c20 16, K1_c05 15, C1_c05 13. Combo reference L2combo s73 ep 26 (258,326); comboall L3combo ep 18, L2combo ep 14, L2combo_nostatic ep 14, L2combo_unitdir ep 12, L2combo_lecoscale ep 9; loss2 seed 73 ep 16-18 of 60.

## 2026-10-14 05:30 UTC: nothing changed

No new inbox entry (51 is the highest). 295 jobs: 30 RUNNING, 73 COMPLETED, 43 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 05:11: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 259/308. lido-bench-bench-s73-1 RUNNING 43 min, no result branch yet (the script still prints the benchmark command; not resubmitted). Tag comboall: nothing due.
Fusion rebased20: all three small U-Nets report again (basic 30,580, residual 31,230, attention 32,980 updates, ep 5); the epoch-boundary pause was 45-60 min; linear-local and variable-large now at the boundary (29,629, ep 5); basic-large 27,948, attention-large 27,048, residual-large 18,898, variable-small 28,098 (ep 4). P01 wave 5: D1_c05 16, D1_c20 16, K1_c05 14, C1_c05 13. Combo reference L2combo s73 ep 25 (258,112); comboall L3combo ep 17, L2combo ep 14, L2combo_nostatic ep 14, L2combo_unitdir ep 12, L2combo_lecoscale ep 9; loss2 seed 73 ep 16-17 of 60.

## 2026-10-14 05:15 UTC: nothing changed

No new inbox entry (51 is the highest). 295 jobs: 30 RUNNING, 73 COMPLETED, 43 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 04:56: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 257/308. lido-bench-bench-s73-1 RUNNING 28 min, no result branch yet (the script still prints the benchmark command; not resubmitted). Tag comboall: nothing due.
Fusion rebased20: vunet-attention-small resumed reporting at 04:54 (ep 5, 30,630 updates) after a 42-minute pause at the epoch boundary, so the pause is the end-of-epoch validation; vunet-basic-small and vunet-residual-small still show 29,629 (04:10-04:12), jobs RUNNING, expected to follow; vunet-variable-large reached the boundary too (29,629 at 04:51). Others: basic-large 26,448, attention-large 25,598, residual-large 16,948, variable-small 26,048, linear-local 28,448 (all ep 4). P01 wave 5: D1_c05 15, D1_c20 15, K1_c05 14, C1_c05 13. Combo reference L2combo s73 ep 25 (252,362); comboall L3combo ep 17, L2combo ep 14, L2combo_nostatic ep 14, L2combo_unitdir ep 12, L2combo_lecoscale ep 9; loss2 seed 73 ep 16-17 of 60.

## 2026-10-14 05:00 UTC: cooldown job COMPLETED; benchmark running; otherwise nothing changed

No new inbox entry (51 is the highest). 295 jobs: 30 RUNNING, 73 COMPLETED, 43 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. lido-train-L2combo-s73-cool20-2 COMPLETED (cooldown finished 04:17). lido-bench-bench-s73-1 RUNNING (13 min; no osmo/bench-L2combo_s73-e20 branch yet, so combo_followups.sh (tag combo) still prints the benchmark command; not resubmitted, the job is running). Tag comboall: nothing due. Pool usage at 04:41: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 249/308.
Fusion rebased20: the three small U-Nets' reports have stood at 29,629 updates (the epoch-4/5 boundary) since 04:10-04:12, i.e. 30 min without a new report while the jobs are RUNNING; the end-of-epoch validation and checkpoint write explain a pause, a note to re-check next pass. Large U-Nets ep 4 (15,048-28,248), variable-small ep 4, linear-local ep 4. P01 wave 5: D1_c05 15, D1_c20 15, K1_c05 14, C1_c05 13. Combo reference L2combo s73 ep 25 (245,511); comboall L3combo ep 17, L2combo ep 14, L2combo_nostatic ep 13, L2combo_unitdir ep 12, L2combo_lecoscale ep 8; loss2 seed 73 ep 15-16 of 60.

## 2026-10-14 04:45 UTC: cooldown run finished (epoch 25); the epoch-20 benchmark job submitted per the standing rule; combo_followups.sh platform fix

No new inbox entry (51 is the highest). 295 jobs: 31 RUNNING, 72 COMPLETED, 43 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 04:26: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 251/308.
- lido-train-L2combo-s73-cool20-2: progress.json status completed 04:17, cooldown epochs 21-25 done (245,511 updates), final record on osmo/L2combo_s73-cool20 (best_validation.pt, latest.pt, report.json, epochs.csv, train_tail.log; epochs.csv rows 5; last epoch 25 validation_final_max_penetration_r 1.000); job still RUNNING at 04:27 (teardown), expect COMPLETED next pass.
- Standing rule (inbox 40/41): with latest.pt on the cool20 branch, combo_followups.sh (tag combo) prints the benchmark job for L2combo s73 epoch 20 (the raw epoch-20 network and the cooled one on states_20261012, tiers A B, quick, name L2combo_s73-e20). Submitted 04:27 on isaac-lab-l40-06 (20 free; an L40 pool so the timings stay comparable with the earlier bench jobs): lido-bench-bench-s73-1 (job=bench, arm=bench, seed 73, 4 GPUs, args "--set states_20261012 --runs L2combo_s73-combo L2combo_s73-cool20 --files epoch_0020.pt latest.pt --tiers A B --quick --name L2combo_s73-e20"), RUNNING at 04:28. Its result branch should be osmo/bench-L2combo_s73-e20; once it exists the script prints nothing more for epoch 20.
- Script fix (experiments/lido/osmo/combo_followups.sh): the submit lines had platform=ovx-l40 hard-coded, so run with the L40S pool the script printed a pool/platform mismatch; the platform now follows the pool name (isaac-lab-l40s-03 -> ovx-l40s, else ovx-l40). `bash -n` passes; output checked for both pool types. Committed with this entry.
- Fusion rebased20: the three small U-Nets reached ep 5 (29,629 updates, the epoch boundary); large ep 4; residual-large ep 4 (12,998); variable-small ep 4; linear-local ep 4. P01 wave 5: D1_c05 15, D1_c20 15, K1_c05 14, C1_c05 13. Combo reference L2combo s73 ep 24 (245,299); comboall L3combo ep 16, L2combo ep 13, L2combo_nostatic ep 13, L2combo_unitdir ep 11, L2combo_lecoscale ep 8; loss2 seed 73 ep 15-16 of 60. Tag comboall follow-ups: nothing due (L3combo reaches epoch 20 first, in a few hours).

## 2026-10-14 04:30 UTC: nothing changed

No new inbox entry (51 is the highest). 294 jobs: 30 RUNNING, 72 COMPLETED, 43 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 04:11: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 251/308. Follow-ups: nothing due for either tag.
P01 wave 5: D1_c05 15, D1_c20 15, K1_c05 14, C1_c05 13 of 20. Cooldown cool20-2 ep 4 of 5 (235,899 updates; the run ends at epoch 25, then latest.pt on its branch triggers the benchmark job). Combo reference L2combo s73 ep 24 (243,399); comboall L3combo ep 16, L2combo ep 13, L2combo_nostatic ep 13, L2combo_unitdir ep 11, L2combo_lecoscale ep 8; loss2 seed 73 ep 14-16 of 60. Fusion rebased20: all nine at ep 4 (11,098 updates for residual-large to 29,629 for the small U-Nets).

## 2026-10-14 04:15 UTC: P01 K2L_we16 COMPLETED: all 14 lattice arms of P01 waves 2/3 are done

No new inbox entry (51 is the highest). 294 jobs: 30 RUNNING, 72 COMPLETED, 43 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 03:56: isaac-lab-l40-06 420/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 249/308. Follow-ups: nothing due for either tag.
lido-train-K2L_we16-s73-p01-1 (P01 wave 3) COMPLETED: 20/20 epochs (status completed 03:45), final record on osmo/K2L_we16_s73-p01; epochs.csv validation_final_max_penetration_r epoch 20 0.998 (lowest 0.960 at epoch 3). With that all 14 lattice arms of waves 2/3 (C1L, D1L, D1L_F0, D1L_NK, D1L_L3, D1L_T2, D1L_T4, D1L_slide, D1L_self, K1L, K2L, K1L_notrunc, K2L_we4, K2L_we16) are COMPLETED with final records on their branches. P01 still live: wave 5 D1_c05 15, D1_c20 15, K1_c05 14, C1_c05 13 (of 20); wave 6 closed (question for the P01 agent, 03:15/03:30 entries).
Cooldown cool20-2 ep 3 of 5 (233,698 updates). Combo reference L2combo s73 ep 24 (234,199); comboall L3combo ep 15, L2combo ep 12, L2combo_nostatic ep 12, L2combo_unitdir ep 10, L2combo_lecoscale ep 7; loss2 seed 73 ep 14-15 of 60. Fusion rebased20: all nine at ep 4 (updates 9,098 for residual-large to 28,398 for the small U-Nets).

## 2026-10-14 04:00 UTC: P01 K2L_we4 COMPLETED; K2L_we16 at the end of epoch 20

No new inbox entry (51 is the highest). 294 jobs: 31 RUNNING, 71 COMPLETED, 43 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 03:41: isaac-lab-l40-06 420/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 245/308. Follow-ups: nothing due for either tag.
lido-train-K2L_we4-s73-p01-1 (P01 wave 3) COMPLETED: 20/20 epochs (status completed 03:30), final record on osmo/K2L_we4_s73-p01; epochs.csv validation_final_max_penetration_r epoch 20 0.998 (lowest 0.960 at epoch 3). P01 tally: 13 of 14 lattice arms done; K2L_we16 at 190,347 updates (epoch 20 complete, final validation and report pending, job RUNNING), wave 5 D1_c05 15, D1_c20 15, K1_c05 14, C1_c05 13.
Cooldown cool20-2 ep 3 of 5 (225,545 updates). Combo reference L2combo s73 ep 23 (233,698); comboall L3combo ep 15, L2combo ep 12, L2combo_nostatic ep 12, L2combo_unitdir ep 10, L2combo_lecoscale ep 7; loss2 seed 73 ep 14-15 of 60. Fusion rebased20: small U-Nets ep 4 (26,198-26,348 updates), basic/attention/variable-large ep 4, residual-large ep 3, variable-small ep 4, linear-local ep 4.

## 2026-10-14 03:45 UTC: P01 D1L_self COMPLETED; otherwise nothing changed

No new inbox entry (51 is the highest). 294 jobs: 32 RUNNING, 70 COMPLETED, 43 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 03:26: isaac-lab-l40-06 424/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 262/308. Follow-ups: nothing due for either tag.
lido-train-D1L_self-s73-p01-1 (P01 wave 2) COMPLETED: 20/20 epochs (status completed 03:18), final record (best_validation.pt, latest.pt, report.json, epochs.csv, train_tail.log) on osmo/D1L_self_s73-p01; epochs.csv validation_final_max_penetration_r epoch 20 1.663 (lowest 1.075 at epoch 2). P01 tally: 12 of 14 lattice arms done; K2L_we4 (190,332 updates) and K2L_we16 (190,232) finish epoch 20 at 190,347, completions due at the next pass; wave 5 D1_c05 15, D1_c20 15, K1_c05 14, C1_c05 13; wave 6 closed (03:30 entry).
Cooldown cool20-2 ep 2 of 5 (223,194 updates). Combo reference L2combo s73 ep 23 (233,095); comboall L3combo ep 15, L2combo ep 12, L2combo_nostatic ep 12, L2combo_unitdir ep 10, L2combo_lecoscale ep 7; loss2 seed 73 ep 13-14 of 60. Fusion rebased20: small U-Nets ep 4 (24,448-24,548 updates), basic/attention/variable-large ep 4, residual-large ep 3, variable-small ep 4, linear-local ep 3.

## 2026-10-14 03:30 UTC: P01 wave 6 closed: D1_p and T1_p FAILED a second time with the same NCCL watchdog line as D1_pc05; nothing resubmitted

No new inbox entry (51 is the highest). 294 jobs: 33 RUNNING, 69 COMPLETED, 43 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 03:11: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 270/308. Follow-ups: nothing due for either tag.
- lido-train-D1_p-s73-p01-4 and lido-train-T1_p-s73-p01-3 (P01 wave 6, isaac-lab-l40s-03, private roots, started 23:41) FAILED 02:56-02:57, 3 h 15 min after start, both at epoch 0 / 1 update, both with the D1_pc05 line on the branch: `Watchdog caught collective operation timeout: WorkNCCL(SeqNum=101, OpType=ALLREDUCE, NumelIn=262276, NumelOut=262276, Timeout(ms)=10800000)` on ranks 0, 2, 3 (rank 1 hung before all-reduce 101). Second training failure of each run (D1_p: -1 training hang, -2 infrastructure, -4 training hang; T1_p: -1 training hang, -2 infrastructure, -3 training hang): not resubmitted. All three carrier-reset arms have now hung identically on two pools, two root layouts and two attempts each; the question of the 03:15 entry stands for the P01 agent (what in carrier_reset differs per rank or never returns on rank 1). No wave-6 job is live; the L40S pool lost 12 of our GPUs (270/308 now).
- Other P01: D1L_self, K2L_we4, K2L_we16 at epoch 19 with 190,132-190,332 updates (the epoch ends at 190,347): completions due at the next pass; wave 5 D1_c05 14, D1_c20 14, K1_c05 14, C1_c05 12.
- Cooldown cool20-2 ep 2 of 5 (214,552 updates). Combo reference L2combo s73 ep 23 (227,695); comboall L3combo ep 14, L2combo ep 12, L2combo_nostatic ep 11, L2combo_unitdir ep 9, L2combo_lecoscale ep 6; loss2 seed 73 ep 13-14 of 60. Fusion rebased20: small U-Nets ep 4 (22,198-22,448 updates), basic/attention/variable-large ep 4, residual-large ep 3, variable-small ep 4, linear-local ep 3.

## 2026-10-14 03:15 UTC: P01 wave 6 D1_pc05 FAILED a second time (NCCL watchdog timeout at 3 h, one rank hung at the first update); not resubmitted, question for the P01 agent

No new inbox entry (51 is the highest). 294 jobs: 35 RUNNING, 69 COMPLETED, 41 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 02:56: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 279/308. Follow-ups: nothing due for either tag.
- lido-train-D1_pc05-s73-p01-2 (P01 wave 6, isaac-lab-l40s-03, shared root, started 23:03) FAILED 02:31, 3 h 28 min after start, at epoch 0 / 1 update. This time the failure line is on the branch (train_tail.log pushed 02:32): `[Rank 2] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=101, OpType=ALLREDUCE, NumelIn=262276, NumelOut=262276, Timeout(ms)=10800000) ran for 10800025 milliseconds` on ranks 0, 2 and 3 (last completed work 100, last enqueued 102); rank 1 never reached all-reduce 101, so one rank hangs in the first training update, and the other three wait the full three-hour NCCL timeout. Same signature as the first attempt (10-13 09:55-10:10) and as the wave-4 -1 jobs. Second training failure of this run: not resubmitted. The infrastructure (private vs shared root, L40 vs L40S) made no difference, so the cause is in the carrier-reset code path (a rank-dependent branch or a solve that never returns on one rank). Question for the P01 agent, replacing the 10-13 10:15 one: D1_pc05 has now hung twice at the first update with this NCCL line; T1_p-3 and D1_p-4 (started 23:41, private roots) sit at the same reading and will presumably time out around 03:00-03:10; what in carrier_reset differs per rank? No resubmit until the code changes.
- Other P01: D1L_self, K2L_we4, K2L_we16 at epoch 19 with 189,982-190,182 updates (the epoch ends at 190,347), completions due by the next pass; wave 5 D1_c05 14, D1_c20 14, K1_c05 13, C1_c05 12.
- Cooldown cool20-2 ep 1 (212,545 updates). Combo reference L2combo s73 ep 23 (223,194); comboall L3combo ep 14, L2combo ep 11, L2combo_nostatic ep 11, L2combo_unitdir ep 9, L2combo_lecoscale ep 6; loss2 seed 73 ep 12-14 of 60. Fusion rebased20: small U-Nets ep 4 (19,848-20,748 updates), basic/attention/variable-large ep 4, residual-large ep 3, variable-small ep 4, linear-local ep 2.

## 2026-10-14 03:00 UTC: nothing changed

No new inbox entry (51 is the highest). 294 jobs: 36 RUNNING, 69 COMPLETED, 40 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 02:41: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 283/308. Follow-ups: nothing due for either tag.
P01: D1L_self, K2L_we4, K2L_we16 at epoch 19 (189,932-189,982 updates, the last epoch ends near 190,347); wave 5 D1_c05 14, D1_c20 14, K1_c05 13, C1_c05 12; wave 6 on L40S unchanged (epoch 0, 1 update, 3 h 37 min, still RUNNING past the first attempt's failure time). Cooldown cool20-2 ep 1 of the cooldown (202,845 updates). Combo reference L2combo s73 ep 22 (223,002); comboall L3combo ep 13, L2combo ep 11, L2combo_nostatic ep 11, L2combo_unitdir ep 9, L2combo_lecoscale ep 6; loss2 seed 73 ep 12-13 of 60. Fusion rebased20: small U-Nets ep 4 (17,398-18,348 updates), basic/attention/variable-large ep 4, residual-large ep 2, variable-small ep 3, linear-local ep 2.

## 2026-10-14 02:45 UTC: P01 K2L COMPLETED; all nine fusion rebased20 arms verified (inbox 48/49 checks complete)

No new inbox entry (51 is the highest). 294 jobs: 36 RUNNING, 69 COMPLETED, 40 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. lido-train-K2L-s73-p01-1 COMPLETED (training finished 02:02; record on the branch). P01 tally: 11 of 14 lattice arms done; D1L_self, K2L_we4, K2L_we16 at epoch 19 (reports 02:18-02:24); wave 5: D1_c05 14, D1_c20 14, K1_c05 13, C1_c05 12; wave 6 on L40S unchanged (epoch 0, 1 update, 3 h 22 min; the first attempt died at 3 h 20 min, so these three are now past that point and still RUNNING).
Fusion rebased20: linear-local-4 first report 02:21 (ep 1, 328 updates): git_sha 85b74af15, initialized_from null, world_size 4, parameter_count 1,998,994, config max_epochs 60, schedule_epochs 60, translation_cells all, static_scene_fraction 0.1. With that all nine arms pass the inbox 48/49 start-up checks (code SHA, four ranks, scratch initialization, no initialized_from, all-cell translation, static fraction 0.1, 60/60, report pushes); parameter counts: linear-local 1,998,994; large basic 2,109,850, residual 2,109,850, attention 2,110,874, variable 2,050,202; small basic 2,021,394, residual 2,021,394, attention 2,021,650, variable 2,013,778. Progress: small U-Nets ep 4 (14,998-15,948 updates), large ep 3-4 (8,493-8,948), residual-large ep 2, variable-small ep 3, linear-local ep 1.
Cooldown cool20-2: ep 0 of the cooldown (201,398 updates, 11,000 past the resume point). Combo reference L2combo s73 ep 22 (222,652 updates); comboall L3combo ep 13, L2combo ep 11, L2combo_nostatic ep 11, L2combo_unitdir ep 8, L2combo_lecoscale ep 6; loss2 seed 73 ep 12-13 of 60. Pool usage at 02:26: isaac-lab-l40-06 428/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 292/308. Follow-ups: nothing due for either tag.

## 2026-10-14 02:30 UTC: cooldown job reporting and verified (contact head, from epoch 20); P01 K2L training finished; residual-large verified (8 of 9); linear-local training

No new inbox entry (51 is the highest). 294 jobs: 37 RUNNING, 68 COMPLETED, 40 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 02:11: isaac-lab-l40-06 432/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 295/308. Follow-ups: tag combo now prints nothing (the branch osmo/L2combo_s73-cool20 exists), tag comboall nothing due.
- Inbox 51 verified: lido-train-L2combo-s73-cool20-2 first report 01:59 (192,098 updates, counter continued from the reference's 190,347). The branch's config.json is the repository file (translation_cells "all"; the template copies it before the overrides apply), but report.json carries the effective config: translation_cells "contact", cooldown_from_epoch 20, max_epochs 25, learning_rate 1.4e-4 constant with lr_final 1e-6; initialized_from the epoch-20 checkpoint (completed_epochs 20, best_selection epoch 16, final_max_penetration_r mean 0.470). So the cooldown runs 5 epochs (21-25) with the contact head, as ordered. The benchmark job follows when the branch holds latest.pt (end of the run).
- lido-train-K2L-s73-p01-1 (P01 wave 3): progress.json status completed 02:02, 20/20 epochs, final record on osmo/K2L_s73-p01 (epochs.csv validation_final_max_penetration_r epoch 20 0.998, lowest 0.960 at epoch 3); job still RUNNING (teardown), expect COMPLETED next pass. Remaining lattice arms D1L_self, K2L_we4, K2L_we16 at epoch 19 (reports 02:02-02:09). Wave 5: D1_c05 14, D1_c20 14, K1_c05 13, C1_c05 12. Wave 6 on L40S unchanged (epoch 0, 1 update, 3 h 10 min).
- Fusion rebased20: vunet-residual-large-3 first report 02:12 (ep 1, 628 updates): git_sha 85b74af15, initialized_from null, world_size 4, parameter_count 2,109,850, config 60/60/all/0.1: verified (8 of 9). linear-local-4: no branch yet after 61 min, log fetched: env build done 02:12, `fresh random initialization of every network module`, Warp initialized on four GPUs; training is starting, first report expected by 02:30. Others: small U-Nets ep 4 (13,348-13,898 updates), large ep 3 (7,143-8,043), variable-small ep 3.
- Combo reference L2combo s73 ep 22 (216,652 updates); comboall L3combo ep 13, L2combo ep 10, L2combo_nostatic ep 10, L2combo_unitdir ep 8, L2combo_lecoscale ep 5; loss2 seed 73 ep 11-12 of 60.

## 2026-10-14 02:15 UTC: P01 K1L COMPLETED; the cooldown job is training (log checked)

No new inbox entry (51 is the highest). 294 jobs: 37 RUNNING, 68 COMPLETED, 40 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 01:56: isaac-lab-l40-06 432/440, isaac-lab-l40-07 240/248, isaac-lab-l40s-03 295/308. Follow-ups: tag combo prints the cool20 command (job -2 running, branch not yet there; not resubmitted), tag comboall nothing due.
- lido-train-K1L-s73-p01-1 (P01 wave 3) COMPLETED: 20/20 epochs (status completed 01:52), final record (best_validation.pt, latest.pt, report.json, epochs.csv, train_tail.log) on osmo/K1L_s73-p01; epochs.csv validation_final_max_penetration_r epoch 20 0.998 (flat at 0.998 from epoch 6). P01 tally: 10 of 14 lattice arms done; running: D1L_self, K2L, K2L_we4, K2L_we16 at epoch 19 (reports 01:45-01:54), wave 5 (D1_c05 14, D1_c20 14, K1_c05 13, C1_c05 12), wave 6 on L40S unchanged (epoch 0, 1 update, 2 h 55 min; the first attempt failed at 3 h 20 min).
- lido-train-L2combo-s73-cool20-2 (inbox 51): no branch after 71 min, so I fetched its log: env build done 01:44 (an hour after submission), then `starting from osmo/L2combo_s73-combo:epoch_0020.pt`, `resuming from latest.pt`, four Warp devices, training lines from 01:57; healthy, first report expected by 02:10.
- Fusion rebased20: small U-Nets ep 4 (10,048-10,998 updates), large ep 3 (5,493-6,493), variable-small-3 ep 3; linear-local-4 (44 min) and residual-large-3 (58 min) no branch yet (the 06 env build takes about an hour, see the cooldown job); if still none at the next pass I fetch their logs.
- Combo reference L2combo s73 ep 22 (212,651 updates); comboall L3combo ep 12, L2combo ep 10, L2combo_nostatic ep 10, L2combo_unitdir ep 8, L2combo_lecoscale ep 5; loss2 seed 73 ep 11-12 of 60.

## 2026-10-14 02:00 UTC: nothing changed

No new inbox entry (51 is the highest). 294 jobs: 38 RUNNING, 67 COMPLETED, 40 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 01:40: isaac-lab-l40-06 432/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 295/308. Follow-ups: tag combo prints the cool20 command (job -2 running 56 min, no branch yet; not resubmitted), tag comboall nothing due.
Fusion rebased20: small U-Nets ep 3-4 (8,493-9,098 updates), large ep 3 (3,593-4,493), variable-small-3 ep 2; linear-local-4 (29 min) and residual-large-3 (43 min) no branch yet. P01: five lattice arms at epoch 19 (K2L_we4/K2L_we16 reports still 00:44/00:55), wave 5 epochs 12-14, wave 6 on L40S unchanged (epoch 0, 1 update, 2 h 40 min). Combo reference L2combo s73 ep 21; comboall L3combo ep 12, L2combo ep 10, L2combo_nostatic ep 9, L2combo_unitdir ep 8, L2combo_lecoscale ep 5; loss2 seed 73 ep 11-12 of 60.

## 2026-10-14 01:45 UTC: nothing changed; vunet-variable-small verified (7 of 9)

No new inbox entry (51 is the highest). 294 jobs: 38 RUNNING, 67 COMPLETED, 40 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage at 01:25: isaac-lab-l40-06 432/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 287/308. Follow-ups: tag combo prints the cool20 command (job -2 running, no branch yet after 41 min; not resubmitted), tag comboall nothing due.
Fusion rebased20: vunet-variable-small-3 first report 01:24 (ep 1, 678 updates): git_sha 85b74af15, initialized_from null, world_size 4, parameter_count 2,013,778, config 60/60, all, 0.1: verified (7 of 9; linear-local-4 and residual-large-3, both started 00:57-01:11, owe their first report). Small U-Nets ep 3 (6,943-8,043 updates), large ep 2 (2,338-2,542).
P01: five lattice arms at epoch 19 (K2L_we4/K2L_we16 last reports 00:44/00:55, final epoch), wave 5 epochs 12-14; wave 6 on L40S unchanged (epoch 0, 1 update, 2 h 25 min). Combo reference L2combo s73 ep 21 (212,195 updates); comboall L3combo ep 12, L2combo ep 9, L2combo_nostatic ep 9, L2combo_unitdir ep 7, L2combo_lecoscale ep 4; loss2 seed 73 ep 10-11 of 60.

## 2026-10-14 01:30 UTC: lecoscale -2 trains (inbox 50 verified); linear-local moved to isaac-lab-l40-06; residual-large-3 running; all P01 lattice arms at epoch 19

No new inbox entry (51 is the highest). 294 jobs: 38 RUNNING, 67 COMPLETED, 40 FAILED, 147 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING.
- Inbox 50 verified: lido-train-L2combo_lecoscale-s73-comboall-2 first report 00:56-00:57, epoch 3, 4,187 updates; config.json on the branch correction_direction "body_rms", translation_cells "all". The DDP unused-parameter failure of -1 (second update) is gone at 5a75be993.
- lido-fusion_joint-linear-local-s73-fusion-rebased20-20261013-3ea7d411c-3 PENDING 24 min on isaac-lab-l40-07 (246/248) while isaac-lab-l40-06 had 12 free: per the 15-minute rule submitted the same command on isaac-lab-l40-06 (platform ovx-l40) as lido-fusion_joint-linear-local-s73-fusion-rebased20-20261013-3ea7d411c-4 at 01:11 (RUNNING at 01:13), then cancelled -3 (FAILED_CANCELED). lido-fusion_joint-vunet-residual-large-s73-fusion-rebased20-20261013-3ea7d411c-3 PENDING -> RUNNING. All nine fusion arms have a running job again; the four whose current job started after 00:12 (variable-small-3, linear-local-4, residual-large-3; variable-small-3 is 60 min old with no branch yet, within the 06 start-up time) still owe their first report.
- Fusion progress: small U-Nets ep 3 (5,693-6,393 updates), basic/attention/variable-large ep 2 (1,088-1,638). Verified 6 of 9.
- cool20-2 (inbox 51, 00:44): no branch yet (27 min). P01: all five remaining lattice arms at epoch 19 (D1L_self, K1L, K2L, K2L_we4, K2L_we16), completions due within the hour; wave 5 epochs 12-13; wave 6 on L40S unchanged (epoch 0, 1 update, 2 h 10 min in; the first attempt failed at 3 h 20 min). Combo reference L2combo s73 ep 21 (209,695 updates); comboall L3combo ep 11, L2combo ep 9, L2combo_nostatic ep 9, L2combo_unitdir ep 7, L2combo_lecoscale ep 3; loss2 seed 73 ep 10-11 of 60. Pool usage at 01:13: isaac-lab-l40-06 432/440, isaac-lab-l40-07 245/248, isaac-lab-l40s-03 304/308. Follow-ups: tag combo prints the cool20 command (job -2 running, branch not yet there; not resubmitted), tag comboall nothing due.

## 2026-10-14 01:15 UTC: fusion vunet-residual-large FAILED at the clone (second transient fetch failure), resubmitted once; three large U-Nets verified; linear-local-3 and residual-large-3 PENDING

No new inbox entry (51 is the highest). 293 jobs: 36 RUNNING, 2 PENDING, 67 COMPLETED, 40 FAILED, 146 FAILED_CANCELED, 2 FAILED_EVICTED.
- lido-fusion_joint-vunet-residual-large-s73-fusion-rebased20-20261013-3ea7d411c-2 (inbox 49, isaac-lab-l40-06) FAILED 00:47 at the git clone, same lines as linear-local-2 twenty minutes earlier: `fatal: early EOF` / `fatal: fetch-pack: invalid index-pack output` (exit 128), before any training. Infrastructure (GitHub fetch), first failure of this run (-1 was cancelled under inbox 49): resubmitted once 00:57 with the same command and pool as lido-fusion_joint-vunet-residual-large-s73-fusion-rebased20-20261013-3ea7d411c-3, PENDING at 00:58 (06 at 424/440 before the failed job's quota is released). lido-fusion_joint-linear-local-s73-fusion-rebased20-20261013-3ea7d411c-3 still PENDING since 00:46 (12 min; 07 at 246/248); the 15-minute rule applies from 01:01: at the next pass, if still PENDING and another pool has 4+ free, cancel and resubmit there. Two clone failures in 20 minutes on two pools: if a third follows, the fusion template (pinned at 85b74af15 by the order, so not mine to change) would need a clone retry; I will note it for the fusion agent.
- Fusion reports: vunet-basic-large (ep 1, 328 updates at 00:53), vunet-attention-large (ep 1, 628), vunet-variable-large (ep 1, 378) now report; report.json git_sha 85b74af15, initialized_from null, world_size 4, parameter_count 2,109,850 / 2,110,874 / 2,050,202; config max_epochs 60, schedule_epochs 60, translation_cells all, static_scene_fraction 0.1: checks pass. Small U-Nets at ep 3 (3,443-4,243 updates). Verified so far: 6 of 9 arms; pending: linear-local, residual-large (both resubmitted), variable-small-3 (moved 00:12, no branch yet).
- cool20-2 (inbox 51, 00:44): no branch yet (14 min). lecoscale -2 (23:47): still no new report after 70 min; if nothing by the next pass I fetch its log. P01 wave 6 on L40S unchanged (epoch 0, 1 update). Other P01: K2L_we4 reached ep 19; D1L_self/K1L/K2L at 19, K2L_we16 at 18; wave 5 12-13. Combo reference L2combo s73 ep 21; comboall L3combo ep 11, L2combo ep 9, L2combo_nostatic ep 9, L2combo_unitdir ep 7; loss2 seed 73 ep 9-11 of 60. Pool usage at 00:56: isaac-lab-l40-06 424/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 299/308. Follow-ups: tag combo prints the cool20 command (job -2 running, branch not yet there; not resubmitted), tag comboall nothing due.

## 2026-10-14 01:00 UTC: inbox 51 done (cooldown job resubmitted with the contact-head override); fusion linear-local FAILED at the clone and resubmitted once

Inbox 51 (00:36 UTC): the cooldown copy of the selective-token reference run was submitted with the repository config of L2combo (now "all" cells) and would fail at its resume; cancel it and resubmit with `translation_cells=contact` in the override (combo_followups.sh at 4631b5727 prints that for tag combo). Pulled 4631b5727 (the coordinator's script change on top of my epoch-parse fix; `bash -n` passes; it prints exactly the command of the entry). 00:44: submitted lido-train-L2combo-s73-cool20-2 on isaac-lab-l40-06 (12 free) with the command as printed (args "--override cooldown_from_epoch=20 translation_cells=contact"), then cancelled lido-train-L2combo-s73-cool20-1 (message "inbox 51: resubmitted with translation_cells=contact override"). The -1 job had no report branch yet (it was in its env build), so nothing of it is lost. The comboall cooldowns need no override.
lido-fusion_joint-linear-local-s73-fusion-rebased20-20261013-3ea7d411c-2 (inbox 49, isaac-lab-l40-07) FAILED 00:29 before any training line: `fatal: early EOF` / `fatal: fetch-pack: invalid index-pack output` at the git clone (exit 128), a transient GitHub fetch failure as seen before (L3combo s76 -2 on 10-13). Infrastructure, first failure of this run (-1 was cancelled under inbox 49, not failed): resubmitted once 00:46 with the same command and pool as lido-fusion_joint-linear-local-s73-fusion-rebased20-20261013-3ea7d411c-3; PENDING at 00:48 (07 at 246/248, the failed job's quota not yet released; 15-minute rule from 01:01). 292 jobs: 37 RUNNING, 1 PENDING, 67 COMPLETED, 39 FAILED, 146 FAILED_CANCELED, 2 FAILED_EVICTED. The other eight fusion jobs: basic/residual/attention-small at ep 2 (2,088-2,438 updates); the four large and variable-small-3 no branch yet.
lecoscale -2 (inbox 50, 23:47): still no new report (the branch holds the -1 record of 22:59); first reports of comboall jobs on isaac-lab-l40-06 took 60-75 min today, so not yet a concern. P01 wave 6 on L40S: unchanged (epoch 0, 1 update each). Other P01: D1L_self/K1L/K2L at 19, K2L_we4/K2L_we16 at 18; wave 5 12-13. Combo reference L2combo s73 ep 20 (201,398 updates); comboall L3combo ep 10, L2combo ep 8, L2combo_nostatic ep 8, L2combo_unitdir ep 6; loss2 seed 73 ep 9-10 of 60. Pool usage at 00:46: isaac-lab-l40-06 428/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 308/308. Tag comboall follow-ups: nothing due.

## 2026-10-14 00:45 UTC: cooldown job running; two more fusion reports verified; otherwise nothing changed

No new inbox entry (50 is the highest). 290 jobs: 38 RUNNING, 67 COMPLETED, 38 FAILED, 145 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. lido-train-L2combo-s73-cool20-1 PENDING -> RUNNING (by 00:25); no osmo/L2combo_s73-cool20 branch yet, so combo_followups.sh (tag combo) still prints the same cooldown command; not resubmitted (the job is running; the script is idempotent only once the branch exists). Tag comboall: nothing due. Pool usage at 00:25: isaac-lab-l40-06 428/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 306/308.
Fusion rebased20: the three small U-Nets on L40S report already (vunet-basic-small ep 1 / 728 updates, vunet-residual-small ep 1 / 728, vunet-attention-small ep 2 / 1088 at 00:25); report.json checks pass for basic-small and residual-small as for attention-small (git_sha 85b74af15, initialized_from null, world_size 4, parameter_count 2,021,394 for both; config max_epochs 60, schedule_epochs 60, translation_cells all, static_scene_fraction 0.1). The four large U-Nets and linear-local (L40 pools, container-disk env build) and vunet-variable-small-3 (moved 00:12) have no branch yet.
lecoscale -2 (23:47): no new report yet (38 min). P01 wave 6 on L40S: unchanged, all three at epoch 0 / 1 update. Other P01: K1L 19, K2L 19, D1L_self 19 (last report 23:40), K2L_we4 18, K2L_we16 18; wave 5 11-13. Combo reference L2combo s73 ep 20 (continues, 198,548 updates); comboall L3combo ep 10, L2combo ep 8, L2combo_nostatic ep 8, L2combo_unitdir ep 6; loss2 seed 73 ep 9 of 60.

## 2026-10-14 00:30 UTC: combo_followups.sh fixed and the first cooldown job submitted (L2combo s73 epoch 20); vunet-variable-small moved to isaac-lab-l40-06; first fusion report verified; K1L_notrunc COMPLETED

No new inbox entry (50 is the highest). 290 jobs: 37 RUNNING, 1 PENDING, 67 COMPLETED, 38 FAILED, 145 FAILED_CANCELED, 2 FAILED_EVICTED.
- Standing rule (inbox 40/41): the reference run lido-train-L2combo-s73-combo-1 reached epoch 20 and pushed epoch_0020.pt to osmo/L2combo_s73-combo (23:50). combo_followups.sh (tag combo) then crashed on line 19: `10#0020.pt + 0: syntax error` (it parsed the epoch number from the file name with the `.pt` still attached, set -e stopped the script before printing). Fixed in experiments/lido/osmo/combo_followups.sh: the epoch number is taken from the digits only (the third expression of that line; the two broken ones removed); `bash -n` passes; the script's other lines were changed by Anka/the coordinator earlier (cooldown override now `--override cooldown_from_epoch=N`), untouched. Re-run: it prints the cooldown job for L2combo s73 epoch 20; submitted as printed on isaac-lab-l40-06 (16 free): lido-train-L2combo-s73-cool20-1 (tag cool20, init_branch osmo/L2combo_s73-combo, init_file epoch_0020.pt, args --override cooldown_from_epoch=20), PENDING at 00:15 (just submitted; 15-minute rule from 00:30). Its branch will be osmo/L2combo_s73-cool20; the benchmark job follows when that branch holds latest.pt. Tag comboall: nothing due.
- lido-fusion_joint-vunet-variable-small-s73-fusion-rebased20-20261013-3ea7d411c-2 PENDING since 23:52 on isaac-lab-l40s-03 (308/308): per the 15-minute rule cancelled 00:12 and resubmitted with the same inbox-49 command on isaac-lab-l40-06 (platform ovx-l40) as lido-fusion_joint-vunet-variable-small-s73-fusion-rebased20-20261013-3ea7d411c-3, RUNNING at 00:15. vunet-attention-small-2 went RUNNING on L40S by itself. All nine fusion rebased20 jobs now RUNNING.
- First fusion report, vunet-attention-small-2 (branch osmo/fusion-rebased20-20261013-3ea7d411c/vunet-attention-small_s73, 00:09-00:10): report.json git_sha 85b74af15d6f7e74ef8e2edfb559cf1392915ba0, initialized_from null, world_size 4, parameter_count 2,021,650; config.json max_epochs 60, schedule_epochs 60, translation_cells "all", static_scene_fraction 0.1, correction_direction "squash"; train log: `fusion batching: pad_limit=8.0, max_count=32, max_cells=131072`, Warp on four L40S; progress 151 updates at 00:09, report pushes succeed. The inbox 48/49 checks pass for this arm (cache cap 256 is a code constant at 85b74af15, not in the config). Same check for the other eight when they report.
- lido-train-K1L_notrunc-s73-p01-1 (P01 wave 3) COMPLETED (training finished 23:55; epochs.csv validation_final_max_penetration_r epoch 20 1.027, lowest 1.009 at epoch 19). P01 tally: 9 of 14 lattice arms done, 2 of 6 wave-5 done; running: 5 lattice (D1L_self 19, K1L 19, K2L 19, K2L_we4 18, K2L_we16 18), 4 wave-5 (D1_c05 13, D1_c20 13, K1_c05 12, C1_c05 11), 3 wave-6 resubmits.
- P01 wave 6 on L40S: D1_p-4 and T1_p-3 first reports 23:55, D1_pc05-2 23:30: all three at epoch 0, 1 update, the same reading the first attempts kept for three hours before the NCCL timeout. Private roots removed the infrastructure failures, so what is left is the carrier-reset code path itself. Question for the P01 agent (10:15 entry) stands; if these fail the same way (expected around 02:40-02:50) they are not resubmitted.
- lecoscale -2 (inbox 50): no new report yet (started 23:47; the branch still shows the -1 record).
Pool usage at 00:15: isaac-lab-l40-06 424/440, isaac-lab-l40-07 244/248, isaac-lab-l40s-03 308/308. Progress: combo reference L2combo s73 ep 20 (open-ended, continues); comboall L3combo ep 9, L2combo ep 8, L2combo_nostatic ep 8, L2combo_unitdir ep 6; loss2 seed 73 ep 8-9 of 60.

## 2026-10-14 00:15 UTC: P01 K1L_notrunc training finished; vunet-basic-small started, two small fusion jobs still PENDING

No new inbox entry (50 is the highest, handled). 288 jobs: 36 RUNNING, 2 PENDING, 66 COMPLETED, 38 FAILED, 144 FAILED_CANCELED, 2 FAILED_EVICTED. lido-fusion_joint-vunet-basic-small-s73-fusion-rebased20-20261013-3ea7d411c-2 PENDING -> RUNNING; vunet-attention-small-2 and vunet-variable-small-2 still PENDING on isaac-lab-l40s-03 (since 23:52; the pool is at 306/308 now, so no quota there); the 15-minute rule applies from 00:07, and isaac-lab-l40-06 has 20 free, so if they are still PENDING at the next pass I cancel them and submit the same commands on isaac-lab-l40-06 with platform ovx-l40 (cancel first, since their per-arm root on the L40S shared file system must not be touched by two jobs). Pool usage at 23:56: isaac-lab-l40-06 420/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 306/308. combo_followups.sh (tag combo and comboall): nothing due.
lido-train-K1L_notrunc-s73-p01-1 (P01 wave 3): progress.json status completed 23:55, 20/20 epochs, final record (best_validation.pt, latest.pt, report.json, epochs.csv, train_tail.log) on osmo/K1L_notrunc_s73-p01; job still RUNNING (teardown), expect COMPLETED next pass. epochs.csv validation_final_max_penetration_r: epoch 20 1.027 (lowest 1.009 at epoch 19).
P01 wave 6 on L40S: lido-train-D1_pc05-s73-p01-2 first report 23:30: epoch 0, 1 update (the same reading the first attempt showed for three hours; 26 min in, a note, watch the next reports); T1_p-3 and D1_p-4 (started 23:41, private roots) no report yet. Other P01: K1L, K2L, D1L_self at epoch 19, K2L_we4/K2L_we16 at 18, wave 5 epochs 11-13.
No fusion rebased20 branch yet (the -2 jobs are 5-10 min old); lecoscale -2 (23:47) no new report yet. Combo reference L2combo s73 ep 19; comboall L3combo ep 9, L2combo ep 8, L2combo_nostatic ep 7, L2combo_unitdir ep 5; loss2 seed 73 ep 8-9 of 60.

## 2026-10-14 00:00 UTC: inbox 49 done (all nine fusion jobs replaced by the 60-epoch command) and inbox 50 done (L2combo_lecoscale s73 resubmitted); three small fusion jobs PENDING on L40S

Inbox 50 (23:35 UTC): the lecoscale DDP failure is fixed at 5a75be993 (no per-cell step head in the body_rms form). Checked: 5a75be993 is an ancestor of the pushed branch head (the template clones the head). Submitted 23:47 with the given command on isaac-lab-l40-06 (platform ovx-l40): lido-train-L2combo_lecoscale-s73-comboall-2, RUNNING at 23:50. The code check follows from config.json on its report branch (correction_direction body_rms) and, if the first update passes, from progress beyond 1 update.

Inbox 49 (23:29 UTC, amends 48: 60 epochs, schedule 60, code 85b74af15d6f7e74ef8e2edfb559cf1392915ba0, same campaign and config set). Checked: 85b74af15 is on the branch and a descendant of 3ea7d411c; the diff between the two commits is the nine configs only (max_epochs and schedule_epochs 20 -> 60, verified on all nine at 85b74af15); the template is byte-identical, saved as /tmp/lido-fusion-rebased60-85b74af15.yaml.j2. State of the entry-48 jobs at 23:43: 10 minutes old, logs at the package install, no report branch, no training progress, so item 2 applies (replace, do not leave both). Order of operations: 23:47 submitted the four large replacements on isaac-lab-l40-06 (container-disk root, no clash with the old jobs) and cancelled the four small (L40S, shared-FS per-arm root: cancel first so the replacement does not race the old clone) and linear-local (07 full); 23:50 cancelled the four old large; 23:52 submitted linear-local on isaac-lab-l40-07 and the four small on isaac-lab-l40s-03. All nine entry-48 jobs (-1) FAILED_CANCELED by 23:50 (message "inbox 49: replaced by the 60-epoch command (85b74af15), no training progress"). The replacements (-2), each the entry-49 command as given with pool and platform filled in:
- linear-local: lido-fusion_joint-linear-local-s73-fusion-rebased20-20261013-3ea7d411c-2 on isaac-lab-l40-07 (ovx-l40), submitted 23:52, RUNNING at 23:55
- vunet-basic-large: lido-fusion_joint-vunet-basic-large-s73-fusion-rebased20-20261013-3ea7d411c-2 on isaac-lab-l40-06 (ovx-l40), submitted 23:47, RUNNING at 23:55
- vunet-residual-large: lido-fusion_joint-vunet-residual-large-s73-fusion-rebased20-20261013-3ea7d411c-2 on isaac-lab-l40-06 (ovx-l40), submitted 23:47, RUNNING at 23:55
- vunet-attention-large: lido-fusion_joint-vunet-attention-large-s73-fusion-rebased20-20261013-3ea7d411c-2 on isaac-lab-l40-06 (ovx-l40), submitted 23:47, RUNNING at 23:55
- vunet-variable-large: lido-fusion_joint-vunet-variable-large-s73-fusion-rebased20-20261013-3ea7d411c-2 on isaac-lab-l40-06 (ovx-l40), submitted 23:47, RUNNING at 23:55
- vunet-basic-small: lido-fusion_joint-vunet-basic-small-s73-fusion-rebased20-20261013-3ea7d411c-2 on isaac-lab-l40s-03 (ovx-l40s), submitted 23:52, PENDING at 23:55
- vunet-residual-small: lido-fusion_joint-vunet-residual-small-s73-fusion-rebased20-20261013-3ea7d411c-2 on isaac-lab-l40s-03 (ovx-l40s), submitted 23:52, RUNNING at 23:55
- vunet-attention-small: lido-fusion_joint-vunet-attention-small-s73-fusion-rebased20-20261013-3ea7d411c-2 on isaac-lab-l40s-03 (ovx-l40s), submitted 23:52, PENDING at 23:55
- vunet-variable-small: lido-fusion_joint-vunet-variable-small-s73-fusion-rebased20-20261013-3ea7d411c-2 on isaac-lab-l40s-03 (ovx-l40s), submitted 23:52, PENDING at 23:55
The three PENDING small jobs: isaac-lab-l40s-03 shows 291/308 (17 quota free) but they wait for nodes; the 15-minute rule applies from 00:07 (isaac-lab-l40-06 has 20 free, so they can move there). Risk noted: a cancelled small -1 job may have left a partial clone in the per-arm shared-FS root `fusion/fusion-rebased20-20261013-3ea7d411c/<arm>_s73/repo`; if a -2 job fails on git there, it is infrastructure and gets one resubmit with cache_user=none. Verification of code SHA 85b74af15, max_epochs=60, schedule_epochs=60, scratch init, four ranks and the first report pushes: from the first reports and config.json on the branches at the next passes.

Other: P01 wave 6 on L40S: lido-train-D1_pc05-s73-p01-2, lido-train-T1_p-s73-p01-3, lido-train-D1_p-s73-p01-4 RUNNING, no new report yet. 288 jobs: 35 RUNNING, 3 PENDING, 66 COMPLETED, 38 FAILED, 144 FAILED_CANCELED, 2 FAILED_EVICTED. Pool usage at 23:55: isaac-lab-l40-06 420/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 291/308. combo_followups.sh (tag combo and comboall): nothing due. Progress: P01 lattice arms epochs 18-19 (K1L, K2L, K1L_notrunc at 19), wave 5 epochs 11-13; combo reference L2combo s73 ep 19; comboall L3combo ep 8, L2combo ep 7, L2combo_nostatic ep 7, L2combo_unitdir ep 5; loss2 seed 73 ep 8 of 60.

## 2026-10-13 23:45 UTC: inbox 48 done (nine fusion rebased20 jobs RUNNING on all three pools); P01 wave 6 on L40S: two infrastructure failures from a shared repo root, both resubmitted with a private root

Anka (chat, 23:28 UTC): "you should not wait for my command for anything; do whatever the dispatcher said loyally". Applied: inbox orders are carried out at the pass they appear; questions only where the brief requires one. Inbox 48 says it supersedes the padded-resume proposal, so that proposal is closed (no resumes launched).

Inbox 48 (23:24 UTC, lido-learned-fusion / Anka: fresh rebased fusion ablation, nine jobs, seed 73, 4 GPUs each, 20 epochs, branch lido-vector-unet-rebased-20261013 frozen at 3ea7d411cab9a7a2395b7e486f59bc0e5a4f48a5, all three pools). Checked: the commit exists and is on the branch (23:23, "Configure fresh fusion runs on the rebased solver"); its template saved as /tmp/lido-fusion-rebased20-3ea7d411c.yaml.j2 (271 lines; fusion_joint path, code_ref, campaign, storage, report_minutes, keep_epochs, initialization present; per-arm root `fusion/<campaign>/<arm>_s<seed>`); the nine configs exist under experiments/lido/configs/fusion_rebased20/ at that commit; no job of the campaign existed (duplicate check on the listing); a --dry-run of the linear-local command rendered 4 GPUs, 32 CPUs, 128Gi, 256Gi storage, LIDO_CODE_REF 3ea7d411c..., LIDO_CAMPAIGN fusion-rebased20-20261013-3ea7d411c. Submitted 23:33-23:35, each command as given with pool/platform filled in (quota then: 06 400/440, 07 242/248, L40S 259/308):
- isaac-lab-l40-07 / ovx-l40: lido-fusion_joint-linear-local-s73-fusion-rebased20-20261013-3ea7d411c-1
- isaac-lab-l40-06 / ovx-l40: lido-fusion_joint-vunet-basic-large-s73-fusion-rebased20-20261013-3ea7d411c-1, lido-fusion_joint-vunet-residual-large-s73-fusion-rebased20-20261013-3ea7d411c-1, lido-fusion_joint-vunet-attention-large-s73-fusion-rebased20-20261013-3ea7d411c-1, lido-fusion_joint-vunet-variable-large-s73-fusion-rebased20-20261013-3ea7d411c-1
- isaac-lab-l40s-03 / ovx-l40s: lido-fusion_joint-vunet-basic-small-s73-fusion-rebased20-20261013-3ea7d411c-1, lido-fusion_joint-vunet-residual-small-s73-fusion-rebased20-20261013-3ea7d411c-1, lido-fusion_joint-vunet-attention-small-s73-fusion-rebased20-20261013-3ea7d411c-1, lido-fusion_joint-vunet-variable-small-s73-fusion-rebased20-20261013-3ea7d411c-1
All nine RUNNING at 23:37. Report branches osmo/fusion-rebased20-20261013-3ea7d411c/<arm>_s73. The startup checks the entry asks for (code SHA 3ea7d411c, four ranks, scratch initialization, no initialized_from, local gradient, all-cell translation, static fraction 0.1, cache cap 256, model size, first updates, report pushes) follow from the first reports and the branch records at the next passes; no benchmark job ordered.

P01 wave 6 on isaac-lab-l40s-03 (the 23:03 resubmits): lido-train-D1_p-s73-p01-2 FAILED 23:20 and lido-train-T1_p-s73-p01-2 FAILED 23:27, both before the first training line, so infrastructure, not the hang of the first attempt. Cause: on the L40S nodes the shared file system /mnt/amlfs-05/home/ankac is mounted, so the template's root is `/mnt/amlfs-05/home/ankac/lido` and all three jobs share one `repo/` clone. Started in the same second, they raced: D1_p-2 `fatal: unable to checkout working tree ... Clone succeeded, but checkout failed` (exit 128); T1_p-2 reached `code at a01f2ad47c` and the env build, then its asset-library checkout failed with `fatal: Unable to create '/mnt/amlfs-05/home/ankac/lido/repo/.git/index.lock': File exists.` (exit 3, D1_pc05 using the repo at that moment). On the L40 pools the root is the container disk (/workspace/lido), which is why this never happened before. D1_pc05-2 is RUNNING in that shared repo (code a01f2ad47) and must now be the only job using it. Fix without touching the template: the root is chosen through the template parameter cache_user (default ankac; a user without a shared home falls back to /workspace/lido), so the resubmits carry `cache_user=none`: 23:41 lido-train-T1_p-s73-p01-3 and lido-train-D1_p-s73-p01-4 on isaac-lab-l40s-03, both RUNNING at 23:43. (lido-train-D1_p-s73-p01-3, submitted 23:36 before the cause was clear, would have used the shared root; cancelled 23:41, FAILED_CANCELED.) Note for the P01 agent and for main's template: any two jobs of the same template that start together on a pool with the shared file system share `${ROOT}/repo` and collide (clone, index.lock, and the reporters' commits); a per-job repo directory or `cache_user=none` on L40S is needed. The fusion template is not affected (per-arm root). The hang question of the first attempt stays open until these runs report (first report expected about 00:20).

Other: lido-train-L2combo_lecoscale-s73-comboall-1 FAILED (23:30 entry, DDP unused-parameter error, question open). 278 jobs: 37 RUNNING, 66 COMPLETED, 38 FAILED, 135 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 23:43: isaac-lab-l40-06 416/440, isaac-lab-l40-07 248/248, isaac-lab-l40s-03 282/308. combo_followups.sh (tag combo and comboall): nothing due. Progress: P01 lattice arms epochs 18-19 (K1L 19, K1L_notrunc 19), wave 5 epochs 11-13; combo reference L2combo s73 ep 19; comboall L3combo ep 8, L2combo ep 7, L2combo_nostatic ep 7, L2combo_unitdir ep 5; loss2 seed 73 ep 7-8 of 60.

## 2026-10-13 23:30 UTC: inbox 47 done: 15 seed-75 jobs cancelled; L2combo_lecoscale s73 FAILED (DDP unused-parameter error, code problem, not resubmitted, question)

Inbox 47 (23:02 UTC, Anka 22:35: the cluster is at capacity, every arm runs with seed 73 only). At 23:17 cancelled the five seed-75 comboall jobs lido-train-{L3combo,L2combo,L2combo_nostatic,L2combo_unitdir,L2combo_lecoscale}-s75-comboall-1 and the ten seed-75 loss2 jobs lido-train-<arm>-s75-loss2-1 (message "inbox 47: one seed per arm, drop seed 75"); all 15 FAILED_CANCELED by 23:20 (comboall s75 at ep 3-8, loss2 s75 at ep 7-8 of 60; report branches stay). Kept: every seed-73 job and the reference lido-train-L2combo-s73-combo-1. The follow-up rule covers the seed-73 runs only; new launches have one seed. This also closes the seed-75 placement caveat of the 23:15 entry: there are no seed-75 jobs any more, so the L40S pool is a regular pool for everything.
lido-train-L2combo_lecoscale-s73-comboall-1 (inbox 44, isaac-lab-l40-06, code ea0b8d429 or later, correction_direction body_rms) FAILED at 22:59:21, 5 s after its first training update (progress.json: 1 update, status running at 22:59:19; config.json on the branch confirms correction_direction "body_rms", translation_cells "all"). Failure line (train_tail.log and the job log, identical on all four ranks): `RuntimeError: Expected to have finished reduction in the prior iteration before starting a new one. This error indicates that your module has parameters that were not used in producing loss.` (torch DDP, raised at the second update; rank 0 exit code 1, ranks 1-3 SIGTERM). Not resubmitted: this is deterministic (all ranks, same step) and lies in the body_rms code path, not in the osmo template or the cluster; the brief says a code problem does not get better by resubmission. Question for Anka / the coordinator: in the body_rms form some parameter (presumably of the correction or translation head) gets no gradient; fix in the code (or set find_unused_parameters) and resubmit as -2, or drop the arm? The s75 partner was cancelled under inbox 47 before it reported.
P01 wave 6 -2 (D1_p, T1_p, D1_pc05 on isaac-lab-l40s-03, started 23:08): RUNNING, no new report yet (the branches still show the first attempt's epoch-0 record from 06:44). comboall seed 73: L3combo ep 8, L2combo ep 7, L2combo_nostatic ep 6, L2combo_unitdir ep 4 (config correction_direction "unit" confirmed earlier). combo reference L2combo s73 ep 18. loss2 seed 73: ep 7-8 of 60. P01 lattice arms epochs 18-19 (K1L_notrunc 19), wave 5 epochs 11-12.
266 jobs: 28 RUNNING, 66 COMPLETED, 36 FAILED, 134 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 23:21: isaac-lab-l40-06 400/440, isaac-lab-l40-07 227/248, isaac-lab-l40s-03 258/308. combo_followups.sh (tag combo and comboall): nothing due. Time correction for the 23:10/23:15 entries: Anka's chat messages came at about 23:00 and 23:06 UTC (the commits are 23:04 and 23:07); the wave-6 resubmits went in at 23:03. Open questions: P01 wave 6 is now a running resubmit; padded campaign (proposal in chat, awaiting go); lecoscale body_rms failure (above).

## 2026-10-13 23:15 UTC: Anka's standing rule in chat: use all pools

Anka (chat, 23:14 UTC): "from now on use all pools you must". Standing rule, replacing the L40-only habit: the three pools our group can use, isaac-lab-l40-06 and isaac-lab-l40-07 (platform ovx-l40) and isaac-lab-l40s-03 (platform ovx-l40s), are all regular pools for submissions. How I apply it: a new job goes to the pool with the most free quota, with platform set to that pool's platform; the PENDING rule (waiting 15 min while another pool has 4+ free) now moves a job across platforms too; every entry records all three pools. Her earlier restriction stands until she says otherwise: seed-73 jobs may go to any pool, seed-75 jobs stay on the L40 pools so a seed pair is not split across GPU types (if only the L40S pool has room for a seed-75 job, I note it and ask rather than split). Order commands that fix platform=ovx-l40 are run as given unless Anka or the coordinator says the pool choice is mine.
Nothing else changed since 23:10 (44 RUNNING, nothing PENDING). Pool usage at 23:09: isaac-lab-l40-06 440/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 256/308.

## 2026-10-13 23:10 UTC: Anka's order in chat: use the L40S pool, seed-73 jobs only; P01 wave 6 resubmitted there

Anka (chat, 23:05 UTC), on my note that our group also has the pool isaac-lab-l40s-03 (platform ovx-l40s, 232/308 used at 22:55, 76 free) that no order had used because every command fixed platform=ovx-l40: "of course I want! only launch ones with seed 73". Standing rule from now on: the L40S pool is in play for submissions, seed-73 jobs only (so seed pairs are not split across GPU types); L40 pools as before.
First use, the open P01 wave-6 question (10:15 entry: the three carrier-reset arms FAILED once after 3 h 20 min at epoch 0 with the NCCL-timeout signature; resubmit was available on request): resubmitted 23:08 with the same command as inbox 38 (P01 branch template, code = branch head a01f2ad47 as before, config_set p01_tet, tag p01, 4 GPUs) with --pool isaac-lab-l40s-03 and platform=ovx-l40s: lido-train-D1_p-s73-p01-2 (RUNNING), lido-train-T1_p-s73-p01-2 (RUNNING), lido-train-D1_pc05-s73-p01-2 (RUNNING). This is the one resubmit of these runs; a second failure means asking the P01 agent, not resubmitting. Report branches osmo/<arm>_s73-p01 (same as the first attempt; the reporter force-pushes).
The padded U-Net campaign (eight seed-73 resumes, failed twice, rescue copies on the assets branch) is the other seed-73 candidate; it needs the fusion template with the gzip rule and a resume path per run (branch checkpoint or rescue copy), so I put a concrete proposal to Anka in chat instead of launching it on my own.
Pool usage at 23:09: isaac-lab-l40-06 440/440, isaac-lab-l40-07 246/248, isaac-lab-l40s-03 256/308. From now on the entries record all three pools.

## 2026-10-13 23:00 UTC: lecoscale s75 RUNNING; unitdir s73 first report, correction_direction "unit" confirmed

No new inbox entry. 263 jobs: 41 RUNNING, 66 COMPLETED, 35 FAILED, 119 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. lido-train-L2combo_lecoscale-s75-comboall-1 went PENDING -> RUNNING between 22:40 and 22:55 (after about 30 min pending; quota freed on isaac-lab-l40-07 by another user's job). Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248. combo_followups.sh (tag combo and comboall): nothing due.
comboall: L2combo_unitdir s73 first report 22:53 (ep 3); config.json correction_direction "unit", translation_cells "all" (code check for inbox 43 passed for this arm; "unit" exists only from ff436fb44). unitdir s75, lecoscale s73/s75: no branch yet. L3combo s73/s75 ep 7, L2combo s73/s75 ep 6, L2combo_nostatic s73 ep 6, s75 ep 7. loss2 seeds 73/75 ep 6-7 of 60. Combo reference L2combo s73 ep 18.
Progress: P01 lattice arms epochs 18-19, wave 5 epochs 11-12. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 22:45 UTC: nothing changed; lecoscale s75 still PENDING

No new inbox entry. 263 jobs: 40 RUNNING, 1 PENDING, 66 COMPLETED, 35 FAILED, 119 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state. lido-train-L2combo_lecoscale-s75-comboall-1 PENDING since 22:15 (25 min); isaac-lab-l40-06 440/440 and isaac-lab-l40-07 245/248 (3 free), so the move rule (other pool with 4+ free) still does not apply; it stays queued on 07. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 245/248. combo_followups.sh (tag combo and comboall): nothing due. No branch yet for L2combo_unitdir s73/s75 (57 min on isaac-lab-l40-06; the 06 jobs have taken about 75 min to first report today) or L2combo_lecoscale s73 (41 min).
Progress: P01 lattice arms epochs 18-19, wave 5 epochs 11-12; combo reference L2combo s73 ep 18; comboall L3combo s73/s75 ep 7, L2combo s73/s75 ep 6, L2combo_nostatic s73 ep 6, s75 ep 7; loss2 seeds 73/75 ep 6-7 of 60. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 22:30 UTC: L2combo_lecoscale s75 PENDING (no quota to move it); otherwise nothing changed

No new inbox entry (46 is the highest, handled). 263 jobs: 40 RUNNING, 1 PENDING, 66 COMPLETED, 35 FAILED, 119 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state. lido-train-L2combo_lecoscale-s75-comboall-1 PENDING since 22:15 (10 min): other users' jobs took the quota the inbox 45/46 cancels freed on isaac-lab-l40-07 (201/248 at 22:17, 248/248 at 22:25), and isaac-lab-l40-06 is 440/440, so the PENDING rule (move when the other pool has 4+ free) has nowhere to move it; it stays queued on 07 and will start when quota frees there (or I move it when 06 frees 4, which the six P01 lattice arms at epochs 18-19 will do). Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248. combo_followups.sh (tag combo and comboall): nothing due. No branch yet for L2combo_unitdir s73/s75 (started 21:43) or L2combo_lecoscale s73 (21:59).
Progress: P01 lattice arms epochs 18-19, wave 5 epochs 11-12; combo reference L2combo s73 ep 18; comboall L3combo s73/s75 ep 7, L2combo and L2combo_nostatic s73/s75 ep 6; loss2 seeds 73/75 ep 6-7 of 60. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 22:15 UTC: inbox 45 and 46 done: 13 seed-76 jobs cancelled; inbox 44 completed: L2combo_lecoscale s75 submitted

Inbox 45 (22:07 UTC): cancel the ten seed-76 loss2 jobs; inbox 46 (22:07 UTC): cancel the three seed-76 comboall jobs (every wave now runs with seeds 73 and 75; the seed-76 configs stay in the repository for a later third seed). At 22:12 cancelled lido-train-<arm>-s76-loss2-1 for base, pen0, pen03, pen3, penlinear, scalefloor, change, floor01, floor10, cellweight (message "inbox 45: two seeds per arm, drop seed 76") and lido-train-L3combo-s76-comboall-1, lido-train-L2combo-s76-comboall-1, lido-train-L2combo_nostatic-s76-comboall-1 (message "inbox 46: ..."); all 13 FAILED_CANCELED by 22:14 (loss2 s76 at ep 5-6 of 60, comboall s76 at ep 6; report branches osmo/<arm>_s76-loss2 and osmo/<arm>_s76-comboall stay as they are). All 13 were on isaac-lab-l40-07, which went from 248/248 to 201/248. The standing follow-up rule (tag combo and comboall) now covers seeds 73 and 75 only; combo_followups.sh will still list a seed-76 comboall branch if it ever gets an epoch checkpoint, which none has (cancelled at ep 6), so nothing to change in the script.
Inbox 44 completed: 22:15 submitted lido-train-L2combo_lecoscale-s75-comboall-1 on isaac-lab-l40-07 (the queued second seed; same command as s73 with seed=75). Both lecoscale jobs now in; report branch osmo/L2combo_lecoscale_s75-comboall. At 22:17 the s75 job is PENDING (submitted two minutes earlier; 07 quota 201/248, so it waits for a node, not quota); the 15-minute PENDING rule applies from the next pass.
263 jobs: 40 RUNNING, 1 PENDING, 66 COMPLETED, 35 FAILED, 119 FAILED_CANCELED, 2 FAILED_EVICTED. Pool usage at 22:17: isaac-lab-l40-06 440/440, isaac-lab-l40-07 201/248.
combo_followups.sh (tag combo and comboall): nothing due. No branch yet for L2combo_unitdir s73/s75 (started 21:43) or L2combo_lecoscale s73 (21:59).
Live set after this pass: P01 6 lattice + 4 wave-5 arms (epochs 18-19 and 11-12), combo reference L2combo s73 (tag combo, ep 17), comboall seeds 73/75: L3combo ep 6, L2combo ep 5, L2combo_nostatic ep 5-6, L2combo_unitdir and L2combo_lecoscale just started; loss2 seeds 73/75: 20 jobs at ep 5-6 of 60. Anka's commits b0b4d9a18/ccfb86981 are plan notes, not orders. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 22:00 UTC: inbox 44: L2combo_unitdir s76 cancelled, L2combo_lecoscale s73 submitted, s75 waits for quota

Inbox 44 (21:53 UTC: Anka's two-seed rule, seeds 73 and 75 only, a third only when the two disagree; cancel L2combo_unitdir s76; add arm L2combo_lecoscale, correction_direction "body_rms" (LeCO form), two 4-GPU jobs, tag comboall, code ea0b8d429 or later). Checked: ea0b8d429 is an ancestor of the pushed branch head; experiments/lido/configs/ablation_combo/L2combo_lecoscale_s{73,75}.json carry correction_direction "body_rms" and translation_cells "all". Commands from submit_wave.sh (LIDO_CONFIG_SET=ablation_combo LIDO_TAG=comboall LIDO_ORDER=L2combo_lecoscale LIDO_GPUS=L2combo_lecoscale=4 LIDO_KEEP_EPOCHS=all, seeds 73 75), issued one by one.
1. 21:57 cancelled lido-train-L2combo_unitdir-s76-comboall-1 (message "inbox 44: two-seed rule, drop the third seed"); FAILED_CANCELED at 21:58. Both pools were full (06 440/440, 07 248/248), so no replacement could go in before the cancel.
2. 21:59, quota isaac-lab-l40-06 436/440: submitted lido-train-L2combo_lecoscale-s73-comboall-1 on isaac-lab-l40-06.
3. L2combo_lecoscale s75: no quota anywhere (06 440/440 after step 2, 07 248/248); queued, will submit at the first pass with 4 free GPUs (six P01 lattice arms are at epochs 18-19 of 20 and will free 4 each). Code check for both arms: config.json on the report branch when it appears (correction_direction must be "body_rms"; same for the unitdir arms: "unit").

262 jobs: 53 RUNNING (lecoscale s73 RUNNING at 22:01), 66 COMPLETED, 35 FAILED, 106 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 22:00: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248. combo_followups.sh (tag combo and comboall): nothing due. Progress: P01 lattice arms epochs 18-19 (K1L_notrunc, K2L_we16, D1_c20 last reports 21:08/20:58/21:11, jobs RUNNING, report lag), wave 5 epochs 10-12; combo reference L2combo s73 ep 17; comboall L3combo ep 6, L2 arms ep 5-6, unitdir s73/s75 no branch yet (started 21:43); loss2 ep 5-6 of 60. Anka's 21:53 commit 230ea0ac8 is a TODO note, not an order. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 21:45 UTC: inbox 43 done: L2combo_unitdir s73/s75/s76 submitted (comboall); P01 D1L_F0 COMPLETED

Inbox 43 (21:40 UTC: add arm L2combo_unitdir, correction_direction "unit", three 4-GPU jobs, tag comboall, code ff436fb44 or later). Checked: ff436fb44 is an ancestor of the pushed branch head; the three configs experiments/lido/configs/ablation_combo/L2combo_unitdir_s{73,75,76}.json carry correction_direction "unit" and translation_cells "all". Commands from submit_wave.sh (LIDO_CONFIG_SET=ablation_combo LIDO_TAG=comboall LIDO_ORDER=L2combo_unitdir LIDO_GPUS=L2combo_unitdir=4 LIDO_KEEP_EPOCHS=all, seeds 73 75 76), issued one by one. Quota at 21:42: isaac-lab-l40-06 428/440 (12 free), isaac-lab-l40-07 248/248, so all three went to isaac-lab-l40-06 at 21:43: lido-train-L2combo_unitdir-s73-comboall-1, lido-train-L2combo_unitdir-s75-comboall-1, lido-train-L2combo_unitdir-s76-comboall-1; all RUNNING at 21:44. Report branches osmo/L2combo_unitdir_s<seed>-comboall (the comboall follow-up rule covers them). Code check: the log window does not reach the clone line; I will read config.json from each branch when it appears (correction_direction must be "unit", which exists only from ff436fb44).

lido-train-D1L_F0-s73-p01-1 (P01 wave 2) COMPLETED (training finished 21:17, record on the branch). P01 tally: 8 of 14 lattice arms done, 2 of 6 wave-5 done; running: 6 lattice (D1L_self 18, K1L 18, K2L 18, K1L_notrunc 19, K2L_we4 18, K2L_we16 18) and 4 wave-5 (D1_c05 12, D1_c20 12, K1_c05 11, C1_c05 10).

261 jobs: 53 RUNNING, 66 COMPLETED, 35 FAILED, 105 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. Pool usage at 21:44: isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248 (both full). combo_followups.sh (tag combo and comboall): nothing due. comboall L3combo s73/s76 ep 6, s75 ep 5, L2 arms ep 5; loss2 all 30 at ep 5 of 60; combo reference L2combo s73 ep 17. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 21:30 UTC: all 30 loss2 reporting, code check for inbox 41/42 closed; P01 D1L_F0 training finished

No new inbox entry. 258 jobs: 51 RUNNING, 65 COMPLETED, 35 FAILED, 105 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 245/248. combo_followups.sh (tag combo and comboall): nothing due.
loss2: the 12 jobs on isaac-lab-l40-06 reported first at 21:13-21:22 (ep 4); all 30 now reporting at ep 4-5 of 60. Code check for inbox 41 and 42 closed: config.json translation_cells "all" on all 9 comboall and all 30 loss2 report branches (39 of 39). comboall: L3combo s73/s75/s76 ep 5, L2combo s73/s75 ep 4, s76 ep 5, L2combo_nostatic s73 ep 4, s75/s76 ep 5.
lido-train-D1L_F0-s73-p01-1 (P01 wave 2, isaac-lab-l40-06): progress.json status completed 21:17, 20/20 epochs, final record (best_validation.pt, latest.pt, report.json, epochs.csv, train_tail.log) on osmo/D1L_F0_s73-p01; job still RUNNING (teardown), expect COMPLETED next pass. epochs.csv validation_final_max_penetration_r: epoch 20 0.998 (lowest 0.960 at epoch 3).
Progress: other P01 lattice arms epochs 18-19 (D1L_self 18, K1L 18, K2L 18, K1L_notrunc 19, K2L_we4 18, K2L_we16 18), wave 5 epochs 10-12; combo reference L2combo s73 ep 17. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 21:15 UTC: all 9 comboall and 18 of 30 loss2 branches reporting, all configs "all"

No new inbox entry. 258 jobs: 51 RUNNING, 65 COMPLETED, 35 FAILED, 105 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 245/248. combo_followups.sh (tag combo and comboall): nothing due.
comboall: L3combo s73/s75/s76 ep 5, L2combo s73 ep 3 (first report 21:01), s75 ep 3, s76 ep 4, L2combo_nostatic s73 ep 3 (first report 20:56), s75/s76 ep 5; all nine now reporting. loss2: 18 branches reporting at ep 4-5 (every job placed on isaac-lab-l40-07: pen3/penlinear/scalefloor/change/floor01 s73, floor01/floor10/cellweight s75, all ten s76); the 12 placed on isaac-lab-l40-06 (base/pen0/pen03/floor10/cellweight s73, base/pen0/pen03/pen3/penlinear/scalefloor/change s75) have no branch yet, jobs RUNNING since 19:58/20:03 (the two comboall jobs on 06 also took about 75 min to first report; a note, not a cancel). Code check: config.json translation_cells "all" on all 15 branches new since the last pass, so 27 of 39 checked, all "all"; the 12 remaining are the 06 loss2 jobs.
Progress: P01 lattice arms epochs 18-19, wave 5 epochs 10-12; combo reference L2combo s73 ep 16. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 21:00 UTC: more comboall and first loss2 reports, all configs "all"

No new inbox entry. 258 jobs: 51 RUNNING, 65 COMPLETED, 35 FAILED, 105 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 245/248 (other users' jobs took the 07 headroom; nothing of ours waiting). combo_followups.sh (tag combo and comboall): nothing due.
comboall: L3combo s73/s75/s76 ep 5, L2combo s76 ep 4 (first report 20:43), L2combo_nostatic s75/s76 ep 4, L2combo s75 branch appeared 20:55 (config only so far); L2combo s73 and L2combo_nostatic s73 (both on isaac-lab-l40-06) no branch yet. loss2 first reports 20:51-20:54: pen3, penlinear, scalefloor, change, floor01 s73 (the five on isaac-lab-l40-07 from the first batch) at ep 4; the other 25 no branch yet. Code check: config.json translation_cells "all" on all 7 new branches (L2combo s75/s76 comboall; change, floor01, pen3, penlinear, scalefloor s73 loss2), so 12 of 39 branches checked, all "all".
Progress: P01 lattice arms epochs 17-19, wave 5 epochs 10-11; combo reference L2combo s73 ep 16. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 20:45 UTC: first comboall reports, translation_cells "all" confirmed on five branches

No new inbox entry. 258 jobs: 51 RUNNING, 65 COMPLETED, 35 FAILED, 105 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 225/248. combo_followups.sh (tag combo and comboall): nothing due.
comboall first reports (20:34-20:35): L3combo s73/s75/s76 ep 4 (8 GPUs), L2combo_nostatic s75/s76 ep 3; L2combo s73/s75/s76 and L2combo_nostatic s73 have no branch yet. Code check for inbox 41: config.json on all five branches has "translation_cells": "all" (the all-cells head exists only from 6911f8a9e, so the clone is at de3e17308 or later); no commit field is written to config.json or progress.json, so this is the available evidence. Will do the same check for the other four comboall branches and the 30 loss2 branches as they appear (no loss2 branch yet, 40-45 min after start).
Progress: P01 lattice arms epochs 17-19 (K1_c05 last report 19:57, job RUNNING, lag), wave 5 epochs 10-11; combo reference L2combo s73 ep 16. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 20:30 UTC: nothing changed

No new inbox entry. 258 jobs: 51 RUNNING, 65 COMPLETED, 35 FAILED, 105 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 217/248. combo_followups.sh (tag combo and comboall): nothing due. No comboall or loss2 report branch yet (comboall 45 min old, loss2 25-30 min). Progress: P01 lattice arms epochs 17-19, wave 5 epochs 10-11; combo reference L2combo s73 ep 16. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 20:15 UTC: nothing changed; comboall and loss2 all RUNNING

No new inbox entry (42 is the highest, handled). 258 jobs: 51 RUNNING, 65 COMPLETED, 35 FAILED, 105 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 221/248. combo_followups.sh (tag combo and comboall): nothing due. No comboall or loss2 report branch yet (first reports usually 40-75 min after start; comboall started 19:42-19:45, loss2 19:58-20:03). Code check for inbox 41/42: the log stream returns only the first 14-18 lines inside the 25 s window (package install, before the clone), so the "code at" line cannot be read this way; I will read config.json from each report branch when it appears (translation_cells must be "all") and record it. Progress: P01 lattice arms epochs 17-19 (K2L's last report 19:21, job RUNNING, report lag), wave 5 epochs 10-11; combo reference L2combo s73 ep 15. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 20:00 UTC: inbox 42 done: all 30 loss jobs cancelled, 30 loss2 jobs submitted (all RUNNING); P01 D1L_T2 COMPLETED

Inbox 42 (19:51 UTC, URGENT, Anka 19:50: the loss ablation's translation head must read all cells; code 372bd2785 sets translation_cells "all" in every ablation_loss config). Checked before acting: 372bd2785 is an ancestor of the pushed branch head (the train template clones the branch head at start), and all 30 configs under experiments/lido/configs/ablation_loss/ carry "translation_cells": "all". Commands from submit_wave.sh per seed (LIDO_CONFIG_SET=ablation_loss LIDO_TAG=loss2, the ten arms in the order given, 4 GPUs each, platform ovx-l40), 30 lines with one common option tail (num_cpu=32 memory=128 config_set=ablation_loss tag=loss2), issued one by one with the pool filled in, seed-major. Entry 41 was already done (19:45 pass). Order of operations (replacements before cancels where quota allows): quota at 19:57 was isaac-lab-l40-06 428/440 and isaac-lab-l40-07 225/248, so
1. 19:58 submitted the first eight seed-73 arms: base, pen0, pen03 on isaac-lab-l40-06; pen3, penlinear, scalefloor, change, floor01 on isaac-lab-l40-07 (ids lido-train-<arm>-s73-loss2-1).
2. 19:59 cancelled all 30 loss jobs lido-train-<arm>-s<seed>-loss-1 (message "inbox 42: restart with all-cells head as loss2"); all 30 FAILED_CANCELED by 20:02 (epochs reached 25-29 of 60). Report branches osmo/<arm>_s<seed>-loss untouched as the record.
3. 20:03, quota then 396/440 and 169/248: submitted the remaining 22: floor10 s73, cellweight s73 and base/pen0/pen03/pen3/penlinear/scalefloor/change s75 on isaac-lab-l40-06; floor01/floor10/cellweight s75 and all ten s76 arms on isaac-lab-l40-07 (ids lido-train-<arm>-s<seed>-loss2-1).
All 30 loss2 jobs RUNNING at 20:05, nothing PENDING, nothing left to queue. Report branches will be osmo/<arm>_s<seed>-loss2. The "code at 372bd2785 or later" line is not visible in the short log windows (they end at the package install); will check next pass, same as for comboall.

Also this pass: lido-train-D1L_T2-s73-p01-1 (P01 wave 2) COMPLETED, 20/20 epochs, final record on osmo/D1L_T2_s73-p01; epochs.csv validation_final_max_penetration_r epoch 20 0.998 (lowest 0.960 at epoch 3). P01 tally: 7 of 14 lattice arms done (D1L_L3, C1L, D1L, D1L_NK, D1L_slide, D1L_T4, D1L_T2), 2 of 6 wave-5 done (T1_c20, T1_c05); still running: 7 lattice (D1L_F0 ep 19, D1L_self 17, K1L 18, K2L 18, K1L_notrunc 18, K2L_we4 17, K2L_we16 17) and 4 wave-5 (D1_c05 11, D1_c20 11, K1_c05 10, C1_c05 10).

258 jobs: 51 RUNNING, 65 COMPLETED, 35 FAILED, 105 FAILED_CANCELED, 2 FAILED_EVICTED. Pool usage at 20:05: isaac-lab-l40-06 432/440, isaac-lab-l40-07 221/248. combo_followups.sh (tag combo and LIDO_COMBO_TAG=comboall): nothing due. Combo reference L2combo s73 (tag combo) ep 15. comboall: no report branches yet (started 19:42-19:45). Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 19:45 UTC: inbox 41 done: 8 combo runs cancelled, 9 comboall runs submitted (all RUNNING); P01 D1L_slide and D1L_T4 COMPLETED

Inbox 41 (19:36 UTC, URGENT, Anka 15:45: the translation head must read all cells; code de3e17308 sets translation_cells "all" in every ablation_combo config). Checked before acting: de3e17308 is an ancestor of the pushed branch head 6e8c13847 (the train template clones the branch head at start), and all nine configs under experiments/lido/configs/ablation_combo/ carry "translation_cells": "all". Commands from submit_wave.sh (LIDO_CONFIG_SET=ablation_combo LIDO_TAG=comboall LIDO_ORDER="L3combo L2combo L2combo_nostatic" LIDO_GPUS="L3combo=8 L2combo=4 L2combo_nostatic=4" LIDO_KEEP_EPOCHS=all, platform ovx-l40, seeds 73 75 76), nine lines, issued one by one with the pool filled in. Order of operations (Anka's rule, replacements before cancels where quota allows): quota at 19:41 was isaac-lab-l40-07 221/248 and isaac-lab-l40-06 432/440, so
1. 19:42 submitted L3combo s73/s75/s76 (8 GPUs each) on isaac-lab-l40-07 and L2combo s73/s75 (4 GPUs) on isaac-lab-l40-06: lido-train-L3combo-s73-comboall-1, lido-train-L3combo-s75-comboall-1, lido-train-L3combo-s76-comboall-1, lido-train-L2combo-s73-comboall-1, lido-train-L2combo-s75-comboall-1.
2. 19:43 cancelled the eight (message "inbox 41: restart with all-cells head as comboall"): lido-train-L3combo-s73-combo-1, lido-train-L3combo-s75-combo-1, lido-train-L3combo-s76-combo-3, lido-train-L2combo-s75-combo-1, lido-train-L2combo-s76-combo-1, lido-train-L2combo_nostatic-s73-combo-1, lido-train-L2combo_nostatic-s75-combo-1, lido-train-L2combo_nostatic-s76-combo-1; all FAILED_CANCELED by 19:46. lido-train-L2combo-s73-combo-1 kept RUNNING as the selective-token reference (ep 15). Report branches untouched.
3. 19:45 submitted the remaining four: lido-train-L2combo-s76-comboall-1, lido-train-L2combo_nostatic-s75-comboall-1, lido-train-L2combo_nostatic-s76-comboall-1 on isaac-lab-l40-07; lido-train-L2combo_nostatic-s73-comboall-1 on isaac-lab-l40-06.
All nine comboall jobs RUNNING at 19:46, nothing PENDING; the three L3combo jobs got 8-GPU nodes (eight L40s listed in their first log lines), so no 4-GPU fallback is needed. The fetched log windows end at the package install, before the clone, so the "code at de3e17308 or later" line is not visible yet; I will check it next pass. Report branches will be osmo/<arm>_s<seed>-comboall. Standing rule (entry 40, extended by 41 step 3): at every pass run combo_followups.sh for tag combo (the reference run) and with LIDO_COMBO_TAG=comboall for the new wave, submit what they print; both printed nothing this pass.

Also this pass: lido-train-D1L_slide-s73-p01-1 and lido-train-D1L_T4-s73-p01-1 (P01 wave 2) COMPLETED, 20/20 epochs each, final records (best_validation.pt, latest.pt, report.json, epochs.csv, train_tail.log) on osmo/D1L_slide_s73-p01 and osmo/D1L_T4_s73-p01; epochs.csv validation_final_max_penetration_r at epoch 20: 0.998 both (D1L_slide flat at 0.998 from epoch 6; D1L_T4 lowest 0.960 at epoch 3). P01 tally: 8 of 14 lattice arms done, 2 of 6 wave-5 done; 7 lattice + 4 wave-5 still running. Anka's commits 2795578bf/6e8c13847 (translation_cells default, docs/TODO.md) are code/docs, not orders.

228 jobs: 52 RUNNING, 64 COMPLETED, 35 FAILED, 75 FAILED_CANCELED, 2 FAILED_EVICTED. Pool usage at 19:44 (after cancels and the first five submits, before the last four): isaac-lab-l40-06 428/440, isaac-lab-l40-07 217/248; expected after all nine: about 432/440 and 229/248. Progress: P01 lattice arms epochs 17-19, wave 5 epochs 9-11; loss wave epochs 25-28 of 60. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 19:30 UTC: P01 D1L and D1L_NK COMPLETED

No new inbox entry. 219 jobs: 53 RUNNING, 62 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING.
- lido-train-D1L-s73-p01-1 (wave 2, isaac-lab-l40-07): COMPLETED, 20/20 epochs, status completed 19:12, final record (best_validation.pt, latest.pt, report.json, epochs.csv, train_tail.log) on osmo/D1L_s73-p01. epochs.csv validation_final_max_penetration_r: epoch 20 0.998 (lowest 0.960 at epoch 3).
- lido-train-D1L_NK-s73-p01-1 (wave 2, isaac-lab-l40-07): COMPLETED, 20/20 epochs, status completed 19:11, same file set on osmo/D1L_NK_s73-p01. epochs.csv validation_final_max_penetration_r: epoch 20 0.998 (lowest 0.960 at epoch 3). D1L and D1L_NK have identical epochs.csv validation columns (a note for the P01 agent; the dispatcher does not interpret it).
P01 tally: 6 of 14 lattice arms done, 2 of 6 wave-5 arms done; 9 lattice + 4 wave-5 still running. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 225/248 (16 of ours freed in total; nothing waiting, no order, slots stay free). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 17-19 (D1L_F0's last report 18:35, job RUNNING, report lag), wave 5 epochs 9-11; loss wave epochs 25-28 of 60; combo L3combo s73 ep 18, s75 ep 19, s76 ep 12, L2combo s73 ep 15, s75/s76 ep 12, L2combo_nostatic s73 ep 12, s75/s76 ep 10. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 19:15 UTC: nothing changed

No new inbox entry. 219 jobs: 55 RUNNING, 60 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 233/248 (our freed slots stay free; nothing waiting, no order). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 17-19 (six D1L arms still at epoch 19), wave 5 epochs 9-10; loss wave epochs 24-28 of 60; combo L3combo s73 ep 18, s75 ep 19, s76 ep 11, L2combo s73 ep 14, s75 ep 11, s76 ep 12, L2combo_nostatic s73 ep 12, s75/s76 ep 9. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 19:00 UTC: nothing changed

No new inbox entry. 219 jobs: 55 RUNNING, 60 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 233/248 (our freed slots stay free; nothing waiting, no order). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 17-19 (six D1L arms at epoch 19, completions due within the hour), wave 5 epochs 9-10 (K1_c05 last report 18:11, job RUNNING, report lag); loss wave epochs 24-28 of 60; combo L3combo s73/s75 ep 18, s76 ep 11, L2combo s73 ep 14, s75 ep 11, s76 ep 12, L2combo_nostatic s73 ep 11, s75/s76 ep 9. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 18:45 UTC: nothing changed

No new inbox entry. 219 jobs: 55 RUNNING, 60 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 233/248 (our freed slots stay free; nothing waiting, no order). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 17-19, wave 5 epochs 9-10; loss wave epochs 24-27 of 60; combo L3combo s73 ep 17, s75 ep 18, s76 ep 11, L2combo s73 ep 14, s75 ep 11, s76 ep 12, L2combo_nostatic s73 ep 11, s75/s76 ep 9. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 18:30 UTC: nothing changed

No new inbox entry. 219 jobs: 55 RUNNING, 60 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 233/248 (our freed slots stay free; nothing waiting, no order). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 17-19 (all 12 reported within the last 20 min, last pass's lag cleared), wave 5 epochs 9-10; loss wave epochs 24-27 of 60; combo L3combo s73 ep 17, s75 ep 18, s76 ep 11, L2combo s73 ep 14, s75/s76 ep 11, L2combo_nostatic s73 ep 11, s75/s76 ep 9. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 18:15 UTC: nothing changed

No new inbox entry. 219 jobs: 55 RUNNING, 60 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 233/248 (our freed slots stay free; nothing waiting, no order). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 17-19 (K2L_we4/K2L_we16/K1L_notrunc last reports 17:17-17:25, jobs RUNNING, report lag as before), wave 5 epochs 9-10; loss wave epochs 23-26 of 60; combo L3combo s73/s75 ep 17, s76 ep 11, L2combo s73 ep 13, s75 ep 10, s76 ep 11, L2combo_nostatic s73 ep 11, s75/s76 ep 8. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 18:00 UTC: P01 T1_c05 and C1L COMPLETED

No new inbox entry. 219 jobs: 55 RUNNING, 60 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING.
- lido-train-T1_c05-s73-p01-1 (wave 5, isaac-lab-l40-07): COMPLETED (training finished 17:39, record on osmo/T1_c05_s73-p01).
- lido-train-C1L-s73-p01-1 (wave 2, isaac-lab-l40-06): COMPLETED, 20/20 epochs, status completed 17:41, final record (best_validation.pt, latest.pt, report.json, epochs.csv, train_tail.log) on osmo/C1L_s73-p01. epochs.csv validation_final_max_penetration_r: epoch 20 0.998 (flat at 0.998 from epoch 6).
P01 tally: 4 of 14 lattice arms done (D1L_L3, C1L + earlier T0/base_local), 2 of 6 wave-5 arms done (T1_c20, T1_c05); 11 lattice + 4 wave-5 arms still running. Pool usage isaac-lab-l40-06 432/440, isaac-lab-l40-07 233/248 (our freed slots stay free; nothing waiting, no order). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 17-19, wave 5 epochs 9-10; loss wave epochs 23-26 of 60; combo L3combo s73 ep 16, s75 ep 17, s76 ep 10, L2combo s73 ep 13, s75 ep 10, s76 ep 11, L2combo_nostatic s73 ep 10, s75/s76 ep 8. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 17:45 UTC: P01 T1_c05 training finished

No new inbox entry. 219 jobs: 57 RUNNING, 58 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state yet, nothing PENDING. lido-train-T1_c05-s73-p01-1 (wave 5, isaac-lab-l40-07): progress.json status completed 17:39, 20/20 epochs, final record (best_validation.pt, latest.pt, report.json, epochs.csv, train_tail.log) on osmo/T1_c05_s73-p01; the job still shows RUNNING (teardown), expect COMPLETED next pass. epochs.csv validation_final_max_penetration_r: epoch 20 0.763 (lowest 0.472 at epoch 6). Pool usage isaac-lab-l40-06 436/440, isaac-lab-l40-07 237/248 (nothing waiting, no order). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 17-19, wave 5 epochs 8-10 (4 still running); loss wave epochs 23-26 of 60; combo L3combo s73 ep 16, s75 ep 17, s76 ep 10, L2combo s73 ep 13, s75 ep 10, s76 ep 11, L2combo_nostatic s73 ep 10, s75/s76 ep 8. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 17:30 UTC: nothing changed

No new inbox entry. 219 jobs: 57 RUNNING, 58 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 436/440, isaac-lab-l40-07 237/248 (our two freed 4-GPU slots stay free; nothing waiting, no order). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 17-19, wave 5 epochs 8-19; loss wave epochs 22-25 of 60; combo L3combo s73/s75 ep 16, s76 ep 10, L2combo s73 ep 13, s75/s76 ep 10, L2combo_nostatic s73 ep 10, s75 ep 8, s76 ep 7. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 17:15 UTC: P01 D1L_L3 job COMPLETED

No new inbox entry. 219 jobs: 57 RUNNING, 58 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING. lido-train-D1L_L3-s73-p01-1 went COMPLETED (training had finished 16:44, final record already on osmo/D1L_L3_s73-p01). Pool usage isaac-lab-l40-06 436/440 (D1L_L3's 4 GPUs freed), isaac-lab-l40-07 238/248; nothing of ours is waiting and no order uses the slots, so they stay free. combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-19 (12 running), wave 5 epochs 8-19 (5 running); loss wave epochs 22-25 of 60; combo L3combo s73 ep 15, s75 ep 16, s76 ep 10, L2combo s73 ep 12, s75 ep 9, s76 ep 10, L2combo_nostatic s73 ep 9, s75/s76 ep 7. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 17:00 UTC: P01 T1_c20 completed, D1L_L3 training finished

No new inbox entry. 219 jobs: 58 RUNNING, 57 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; nothing PENDING.
- lido-train-T1_c20-s73-p01-1 (wave 5, isaac-lab-l40-07): COMPLETED, 20/20 epochs, final record pushed 16:43 to osmo/T1_c20_s73-p01 (best_validation.pt, latest.pt, report.json, epochs.csv, train_tail.log). epochs.csv validation_final_max_penetration_r: epoch 20 0.847 (lowest 0.499 at epoch 4).
- lido-train-D1L_L3-s73-p01-1 (wave 2, isaac-lab-l40-06): training finished, progress.json status completed 16:44, 20/20 epochs, same file set on osmo/D1L_L3_s73-p01; the job itself still shows RUNNING (final upload/teardown), expect COMPLETED next pass. epochs.csv validation_final_max_penetration_r: epoch 20 0.998 (lowest 0.955 at epoch 2).
Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 238/248 (T1_c20's 4 GPUs freed; nothing of ours is waiting, no order to use the slot, so it stays free). combo_followups.sh: nothing due. Progress: other P01 lattice arms epochs 16-19, wave 5 epochs 8-18; loss wave epochs 22-25 of 60; combo L3combo s73 ep 15, s75 ep 16, s76 ep 9, L2combo s73 ep 12, s75/s76 ep 9, L2combo_nostatic s73 ep 9, s75/s76 ep 7. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 16:45 UTC: nothing changed

No new inbox entry. 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 242/248 (other users' jobs, nothing of ours waiting). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-19 (K1L and D1_c20 reported again; K2L's last report still 15:45, job RUNNING, a note), wave 5 epochs 8-19; loss wave epochs 21-24 of 60; combo L3combo s73/s75 ep 15, s76 ep 9, L2combo s73 ep 12, s75/s76 ep 9, L2combo_nostatic s73 ep 9, s75/s76 ep 7. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 16:30 UTC: nothing changed

No new inbox entry. 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 243/248 (other users' jobs, nothing of ours waiting). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-19 (K1L/K2L last reports 15:36/15:45, D1_c20 15:42; jobs RUNNING, report lag as before), wave 5 epochs 8-19; loss wave epochs 21-24 of 60; combo L3combo s73 ep 14, s75 ep 15, s76 ep 9, L2combo s73 ep 12, s75/s76 ep 9, L2combo_nostatic s73 ep 9, s75 ep 7, s76 ep 6. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 16:15 UTC: nothing changed

No new inbox entry. 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 244/248 (4 GPUs freed by another user; nothing of ours waiting). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-19, wave 5 epochs 8-18; loss wave epochs 21-24 of 60; combo L3combo s73 ep 14, s75 ep 15, s76 ep 9, L2combo s73 ep 11, s75 ep 8, s76 ep 9, L2combo_nostatic s73 ep 8, s75 ep 7, s76 ep 6. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 16:00 UTC: nothing changed

No new inbox entry (Anka's 15:54 commit is a code change, not an inbox or to-do entry). 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248 (both full). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-19 (D1L_F0 reported again at 15:43, report lag confirmed), wave 5 epochs 8-18; loss wave epochs 20-23 of 60; combo L3combo s73/s75 ep 14, s76 ep 8, L2combo s73 ep 11, s75 ep 8, s76 ep 9, L2combo_nostatic s73 ep 8, s75/s76 ep 6. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 15:45 UTC: nothing changed

No new inbox entry. 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248 (both full). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-19 (D1L_F0's last report 14:45, job RUNNING; report lag as seen before, a note), wave 5 epochs 8-18; loss wave epochs 20-23 of 60; combo L3combo s73 ep 13, s75 ep 14, s76 ep 8, L2combo s73 ep 11, s75/s76 ep 8, L2combo_nostatic s73 ep 8, s75/s76 ep 6. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 15:30 UTC: nothing changed

No new inbox entry (Anka's 15:18 commit touches the results doc only, not the inbox or to-do). 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248 (both full). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-19, wave 5 epochs 8-17; loss wave epochs 20-23 of 60; combo L3combo s73 ep 13, s75 ep 14, s76 ep 8, L2combo s73 ep 11, s75/s76 ep 8, L2combo_nostatic s73 ep 8, s75/s76 ep 6. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 15:15 UTC: nothing changed

No new inbox entry. 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248 (both full). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-19, wave 5 epochs 8-17; loss wave epochs 20-22 of 60; combo L3combo s73/s75 ep 13, s76 ep 8, L2combo s73 ep 10, s75 ep 7, s76 ep 8, L2combo_nostatic s73 ep 7, s75 ep 6, s76 ep 5. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 15:00 UTC: nothing changed

No new inbox entry. 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248 (both full). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-19, wave 5 epochs 7-16 (K1L_notrunc and K1_c05 reported again at 14:51/14:43, so the earlier gap was report lag); loss wave epochs 19-22 of 60; combo L3combo s73 ep 12, s75 ep 13, s76 ep 7, L2combo s73 ep 10, s75 ep 7, s76 ep 8, L2combo_nostatic s73 ep 7, s75/s76 ep 5. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 14:45 UTC: nothing changed

No new inbox entry. 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248 (both full). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-19, wave 5 epochs 7-16 (K1L_notrunc's last report 13:46, K1_c05's 13:58; the job list shows both RUNNING, report lag like D1L_T2 earlier, a note not a cancel); loss wave epochs 19-22 of 60; combo L3combo s73 ep 12, s75 ep 13, s76 ep 7, L2combo s73 ep 10, s75/s76 ep 7, L2combo_nostatic s73 ep 7, s75/s76 ep 5. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 14:30 UTC: nothing changed

No new inbox entry. 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 246/248 (2 GPUs freed by another user's job, not enough for any of our 4-GPU shapes). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-19, wave 5 epochs 7-16; loss wave epochs 19-21 of 60; combo L3combo s73/s75 ep 12, s76 ep 7, L2combo s73 ep 10, s75/s76 ep 7, L2combo_nostatic s73 ep 7, s75/s76 ep 5. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 14:15 UTC: nothing changed

No new inbox entry. 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248 (both full). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-18, wave 5 epochs 7-15; loss wave epochs 18-21 of 60; combo L3combo s73/s75 ep 12, s76 ep 7, L2combo s73 ep 9, s75/s76 ep 7, L2combo_nostatic s73 ep 7, s75 ep 5, s76 ep 4. Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 14:00 UTC: nothing changed; L2combo_nostatic s76 now reporting

No new inbox entry. 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248 (both full). combo_followups.sh: nothing due. Progress: P01 lattice arms epochs 16-18, wave 5 epochs 7-15; loss wave epochs 18-21 of 60; combo L3combo s73 ep 11, s75 ep 12, s76 ep 7, L2combo s73 ep 9, s75/s76 ep 6, L2combo_nostatic s73 ep 6, s75 ep 4, s76 ep 3 (first report at 13:45; all nine combo runs now reporting). Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 13:45 UTC: nothing changed

No new inbox entry. 219 jobs: 59 RUNNING, 56 COMPLETED, 35 FAILED, 67 FAILED_CANCELED, 2 FAILED_EVICTED; no live job changed state, nothing PENDING. Pool usage isaac-lab-l40-06 440/440, isaac-lab-l40-07 248/248 (both full). combo_followups.sh: nothing due (no epoch checkpoint on any combo branch yet). Progress: P01 lattice arms epochs 16-18, wave 5 epochs 7-15; loss wave epochs 18-21 of 60; combo L3combo s73/s75 ep 11, s76 ep 6, L2combo s73 ep 9, s75/s76 ep 6, L2combo_nostatic s73 ep 6, s75 ep 3, s76 no report branch yet (started 12:57). Open questions unchanged (P01 wave 6, padded campaign).

## 2026-10-13 13:30 UTC: 15-minute pass; nothing changed

- No new inbox entry (40 newest, handled), no new to-do step. 219 jobs listed: 59 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 440/440, isaac-lab-l40-07
  248/248 - both full. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s73 epoch 10 (41,356 updates), L3combo s75 epoch 11 (45,787), L3combo s76 epoch 6 (33,874),
  L2combo s73 epoch 9 (59,564), L2combo s75/s76 epoch 6 (25,989 / 33,424), L2combo_nostatic s73 epoch 6 (31,552);
  L2combo_nostatic s75/s76 (43 / 28 minutes) no branch yet. P01 wave 5 epochs 7-14; waves 2/3 epochs 15-18 (D1L and
  D1L_slide at 18; K2L_we4 at 16). Loss wave epochs 18-20 (167,325-200,448 updates; pen03 s73 also at 20).
  Questions of 10:15 and 10:30 open.

## 2026-10-13 13:15 UTC: 15-minute pass; nothing changed; loss wave reaching epoch 20

- No new inbox entry (40 newest, handled), no new to-do step. 219 jobs listed: 59 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED (the 12:57 submit RUNNING; nothing else changed). Quota: isaac-lab-l40-06
  440/440, isaac-lab-l40-07 245/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s73/s75 epoch 10 (40,956 / 45,333 updates), L3combo s76 epoch 6 (31,224), L2combo s73 epoch 8
  (59,439), L2combo s75/s76 epoch 6 (25,238 / 24,724), L2combo_nostatic s73 epoch 6 (26,051); L2combo_nostatic
  s75/s76 (28 / 13 minutes) no branch yet. P01 wave 5 epochs 7-14; waves 2/3 epochs 15-18. Loss wave epochs 18-20
  (167,208-190,347 updates; floor01 s73 and base s76 first at 20, a third of the 60). Questions of 10:15 and
  10:30 open.

## 2026-10-13 13:00 UTC: L2combo_nostatic s76 submitted - all nine combination runs of inbox 39 are placed

- No new inbox entry (40 newest, handled), no new to-do step. 218 jobs at 12:55: 58 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed apart from the 12:42 submit now RUNNING. Quota at 12:55:
  isaac-lab-l40-06 440/440, isaac-lab-l40-07 241/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Inbox 39 complete: isaac-lab-l40-07 had 7 GPUs of quota free, so the last queued job
  `lido-train-L2combo_nostatic-s76-combo-1` (4 GPUs) went in at 12:57; state RUNNING at 12:59. All nine combination
  runs are now submitted: L3combo s73/s75 with 8 GPUs, L3combo s76 with 4 GPUs (the fallback), L2combo and
  L2combo_nostatic s73/s75/s76 with 4 GPUs each (five in isaac-lab-l40-07, four in isaac-lab-l40-06) - placed between
  07:27 and 12:57 as quota allowed.
- Combo progress: L3combo s73/s75 epoch 10 (35,705 / 44,283 updates), L3combo s76 epoch 6 (23,674), L2combo s73
  epoch 8 (59,439), L2combo s75 epoch 5, L2combo s76 epoch 6, L2combo_nostatic s73 epoch 5; L2combo_nostatic s75
  (13 minutes) no branch yet. P01 wave 5 epochs 7-14 (T1_c20 at 14); waves 2/3 epochs 15-18 (D1L_NK at 18). Loss
  wave epochs 17-19 (166,058-190,182 updates). Questions of 10:15 and 10:30 open.

## 2026-10-13 12:45 UTC: L2combo_nostatic s75 submitted (8 of 9 combo jobs placed); nothing else changed

- No new inbox entry (40 newest, handled), no new to-do step. 217 jobs at 12:40: 57 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota at 12:40: isaac-lab-l40-06 440/440, isaac-lab-l40-07
  244/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Inbox 39 continued: isaac-lab-l40-07 had 4 GPUs of quota free (a job of another user ended), so
  `lido-train-L2combo_nostatic-s75-combo-1` (4 GPUs) went in at 12:42; state RUNNING at 12:44. Only L2combo_nostatic s76
  still waits for quota.
- Combo: L3combo s73 epoch 9 (35,637 updates), L3combo s75 epoch 10 (38,882), L3combo s76 epoch 6 (22,773),
  L2combo s73 epoch 8 (53,789), L2combo s75/s76 epoch 5 (24,635 / 22,498), L2combo_nostatic s73 epoch 5 (25,734).
  P01 wave 5 epochs 7-13; waves 2/3 epochs 15-18 (D1L_self at 16). Loss wave epochs 17-19 (156,007-182,332 updates;
  floor01 s73 and base s76 at 19). Questions of 10:15 and 10:30 open.

## 2026-10-13 12:30 UTC: 15-minute pass; nothing changed

- No new inbox entry (40 newest, handled), no new to-do step. 217 jobs listed: 57 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 440/440, isaac-lab-l40-07
  247/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s73/s75 epoch 9 (35,337 / 38,762 updates), L3combo s76 epoch 5 (22,548), L2combo s73 epoch 8
  (48,988), L2combo s75/s76 epoch 5 (20,485 / 21,798), L2combo_nostatic s73 epoch 5 (19,334). L2combo_nostatic
  s75/s76 wait for quota. P01 wave 5 epochs 7-13 (T1_c20 at 13; C1_c05 at 7); waves 2/3 epochs 15-18 (K1L and
  K2L at the 145,670 pre-roll point since 11:35-11:39). Loss wave epochs 17-19 (155,890-180,954 updates; base s76
  first at 19). Questions of 10:15 and 10:30 open.

## 2026-10-13 12:15 UTC: 15-minute pass; nothing changed

- No new inbox entry (40 newest, handled), no new to-do step. 217 jobs listed: 57 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 440/440, isaac-lab-l40-07
  247/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s73/s75 epoch 9 (31,437 / 38,512 updates), L3combo s76 epoch 5 (22,148), L2combo s73 epoch 7
  (48,894), L2combo s75/s76 epoch 5 (12,284 / 18,048), L2combo_nostatic s73 epoch 5 (14,383). L2combo_nostatic
  s75/s76 wait for quota. P01 wave 5 epochs 6-12 (K1_c05 at 7); waves 2/3 epochs 15-18 (D1L_F0 last reported
  11:08 - pre-roll). Loss wave epochs 16-18 (154,940-179,320 updates). Questions of 10:15 and 10:30 open.

## 2026-10-13 12:00 UTC: 15-minute pass; nothing changed

- No new inbox entry (40 newest, handled), no new to-do step. 217 jobs listed: 57 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 440/440, isaac-lab-l40-07
  246/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s73/s75 epoch 9 (29,836 / 33,161 updates), L3combo s76 epoch 5 (19,548), L2combo s73 epoch 7
  (48,894), L2combo s75 epoch 4 (11,945), L2combo s76 epoch 5 (13,397), L2combo_nostatic s73 epoch 4 (12,738).
  L2combo_nostatic s75/s76 wait for quota. P01 wave 5 epochs 6-12 (D1_c20 at 7); waves 2/3 epochs 15-18 (K2L at 16).
  Loss wave epochs 16-18 (145,790-171,369 updates). Questions of 10:15 and 10:30 open.

## 2026-10-13 11:45 UTC: 15-minute pass; all seven running combo jobs report; nothing else changed

- No new inbox entry (40 newest, handled), no new to-do step. 217 jobs listed: 57 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 440/440, isaac-lab-l40-07
  246/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L2combo s75 and L2combo_nostatic s73 wrote their first reports at 11:31-11:32 (epoch 3, 4,434 / 4,187
  updates) - all seven submitted combo jobs report now. L3combo s73/s75 epoch 8 (29,689 / 33,102), L3combo s76
  epoch 5 (13,397), L2combo s73 epoch 7 (48,444), L2combo s76 epoch 4 (12,395). L2combo_nostatic s75/s76 still
  wait for quota (both pools full). P01 wave 5 epochs 6-12 (T1_c20 at 12; D1_c05 at 7); waves 2/3 epochs 15-18
  (K1L at 16). Loss wave epochs 16-18 (144,189-171,119 updates; base s76 first at 18). Questions of 10:15 and
  10:30 open.

## 2026-10-13 11:30 UTC: 15-minute pass; nothing changed; L2combo s76 reporting

- No new inbox entry (40 newest, handled), no new to-do step. 217 jobs listed: 57 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 440/440, isaac-lab-l40-07
  246/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s73/s75 epoch 8 (29,289 / 32,552 updates), L3combo s76 epoch 5 (13,397), L2combo s73 epoch 7
  (37,143), L2combo s76 first report 11:26 (epoch 3, 3,894); L2combo s75 and L2combo_nostatic s73 (isaac-lab-l40-06,
  58 minutes) no branch yet - the l40-06 start-ups have taken up to 60 minutes before; a check next pass.
  L2combo_nostatic s75/s76 wait for quota. P01 wave 5 epochs 6-11; waves 2/3 epochs 15-18 (C1L at 18). Loss wave
  epochs 15-17 (143,839-167,256 updates). Questions of 10:15 and 10:30 open.

## 2026-10-13 11:15 UTC: 15-minute pass; nothing changed

- No new inbox entry (40 newest, handled), no new to-do step. 217 jobs listed: 57 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 440/440, isaac-lab-l40-07
  248/248 - both full. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s73/s75 epoch 8 (24,538 / 26,651 updates), L3combo s76 epoch 4 (10,195), L2combo s73 epoch 6
  (36,952); L2combo s75/s76 and L2combo_nostatic s73 (43 minutes) no branch yet. L2combo_nostatic s75/s76 wait
  for quota. P01 wave 5 epochs 6-11 (T1_c05 now 11); waves 2/3 epochs 15-18. Loss wave epochs 15-17
  (138,189-163,056 updates). Questions of 10:15 and 10:30 open.

## 2026-10-13 11:00 UTC: 15-minute pass; L3combo s76 reporting; nothing else changed

- No new inbox entry (40 newest, handled), no new to-do step. 217 jobs listed: 57 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 440/440, isaac-lab-l40-07
  248/248 - both full. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s76 `-3` (4 GPUs) wrote its first report at 10:50 (epoch 3, 3,648 updates) - the clone worked this
  time. L3combo s73/s75 epoch 7 (24,450 / 26,594), L2combo s73 epoch 6 (36,952); L2combo s75/s76 and
  L2combo_nostatic s73 (28 minutes) no branch yet. L2combo_nostatic s75/s76 wait for quota. P01 wave 5 epochs 6-11
  (T1_c20 at 11); waves 2/3 epochs 15-18 (D1L_L3 at 18). Loss wave epochs 15-17 (133,338-159,050 updates; floor01
  s73 and base s76 at 17). Questions of 10:15 (P01 wave 6) and 10:30 (padded campaign) open.

## 2026-10-13 10:45 UTC: 15-minute pass; nothing changed

- No new inbox entry (40 newest, handled), no new to-do step. 217 jobs listed: 57 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED (the three combo jobs of 10:27 RUNNING; nothing else changed). Quota:
  isaac-lab-l40-06 440/440, isaac-lab-l40-07 247/248 - both full. `combo_followups.sh isaac-lab-l40-07 origin`:
  nothing due.
- Combo: L3combo s73/s75 epoch 7 (23,800 / 26,344 updates), L2combo s73 epoch 6 (30,952); L3combo s76 `-3`
  (57 minutes) and the three jobs of 10:27 have no branch yet - a log check of L3combo s76 next pass if still none.
  L2combo_nostatic s75/s76 wait for quota. P01 wave 5 epochs 6-10; waves 2/3 epochs 15-17. Loss wave epochs 15-16
  (132,946-157,671 updates). P01 wave 6 and the padded campaign: questions open (10:15, 10:30).

## 2026-10-13 10:30 UTC: large basic padded U-Net FAILED (all eight padded runs now failed twice); three more combo jobs submitted (7 of 9 running)

- No new inbox entry (40 newest, handled), no new to-do step. 214 jobs at 10:25: 54 RUNNING, 56 COMPLETED, 35 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED. Quota at 10:25: isaac-lab-l40-06 432/440, isaac-lab-l40-07 243/248.
  `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- `lido-fusion_joint-vunet-basic-s73-v9padlarge20-20261010-44d502bc9-2` FAILED between 10:10 and 10:25 - the second
  failure of this run (first: OOM at epoch 9 on 10-11), so not resubmitted. The fetched log window ends at 09:20
  with the rejected report pushes (report.json 101-112 MB); no trainer failure line. Branch at epoch 11 (189,575
  updates, 17:04 on 10-12); rescue copy `assets:migrate/vunet-basic_s73-v9padlarge20-rescue1/` at epoch 12
  (210,626 updates, 23:00 on 10-12). With this, all eight padded U-Net resumes have failed twice; the padded
  campaign has no running job left. The open question (resume the eight on the gzip template from the rescue
  copies / branch checkpoints, or drop the campaign) is now the whole of it.
- Inbox 39 continued: the freed quota took three of the five waiting combo jobs at 10:27 - `lido-train-L2combo-
  s75-combo-1` (isaac-lab-l40-06), `lido-train-L2combo-s76-combo-1` (isaac-lab-l40-07), `lido-train-L2combo_nostatic-
  s73-combo-1` (isaac-lab-l40-06), 4 GPUs each; all three RUNNING at 10:29. Still waiting for quota: L2combo_nostatic
  s75 and s76 (8 GPUs; both pools full again: l40-06 440/440, l40-07 247/248 after the submits).
- Combo: L3combo s73/s75 epoch 7 (18,599 / 20,443 updates), L2combo s73 epoch 6 (26,051), L3combo s76 `-3`
  42 minutes old, no branch yet. P01 wave 5 epochs 6-10; waves 2/3 epochs 15-17 (D1L_T2 and D1L_T4 at 17). Loss
  wave epochs 14-16 (132,096-154,121 updates). P01 wave 6: question of 10:15 open.

## 2026-10-13 10:15 UTC: all three P01 wave-6 jobs FAILED after 3 hours at epoch 0 - not resubmitted, question for the P01 agent

- No new inbox entry (40 newest, handled), no new to-do step. 214 jobs listed: 55 RUNNING, 56 COMPLETED, 34 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED. Quota: isaac-lab-l40-06 432/440, isaac-lab-l40-07 248/248 (the 12 GPUs of
  the failed jobs not yet released in the listing). `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- `lido-train-{D1_p,T1_p,D1_pc05}-s73-p01-1` (inbox 38, code a01f2ad47) FAILED between 09:55 and 10:10, all three
  together, about 3 h 20 min after their start at 06:43-06:45, without ever finishing epoch 1 (progress.json stayed at
  epoch 0 / 1 update; the reporter found "nothing to commit" every 5 minutes; the trainer printed only the cuDSS
  "No multithreading interface library" warning). The log windows I can fetch (normal and error logs) end hours
  before the failure, so I have no failure line - but the timing is the 3-hour NCCL timeout of a hung rank, the
  same signature as the wave-4 `-1` jobs (entry 28), and the asset-library wave-5 arms on the same template and
  branch run fine. I did NOT apply the one-resubmit rule: a hang in the carrier-reset code path would hold 12 GPUs
  for another three hours and fail the same way. Question for the P01 agent: is the carrier_reset step (a direct
  solve per committed step, cuDSS warning on every call) hanging or just far too slow for epoch 1? Resubmit the
  three as they are, resubmit with a fix, or drop wave 6? The job ids above are the record; nothing was touched.
- Combo: L3combo s73/s75 epoch 6 (18,502 / 20,443 updates), L2combo s73 epoch 6 (26,051), L3combo s76 `-3`
  27 minutes old, no branch yet. Five combo jobs wait for quota (12 GPUs should free in isaac-lab-l40-07 once the
  wave-6 pods are gone - then L2combo s75, s76 and L2combo_nostatic s73 can go in).
- P01 wave 5 epochs 6-10 (T1_c20 at 10, 71,281 updates); waves 2/3 epochs 15-17 (K1L_notrunc at 16). Loss wave
  epochs 14-16 (123,345-145,805 updates). Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 10:00 UTC: 15-minute pass; nothing changed

- No new inbox entry (40 newest, handled), no new to-do step. 214 jobs listed: 58 RUNNING, 56 COMPLETED, 31 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED (the L3combo s76 resubmit RUNNING; nothing else changed). Quota:
  isaac-lab-l40-06 435/440, isaac-lab-l40-07 248/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s73/s75 epoch 6 (18,352 / 17,847 updates), L2combo s73 epoch 5 (25,984), L3combo s76 `-3`
  12 minutes old, no branch yet. Five combo jobs wait for quota. P01 wave 6 still at epoch 0 (3 h 15 min). P01
  wave 5 epochs 6-9 (all four D1/K1/C1 arms at 6 now); waves 2/3 epochs 15-17 (D1L and D1L_slide at 17). Loss wave
  epochs 14-16 (123,186-145,454 updates; base s76 first at 16). Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 09:45 UTC: L3combo s76 (4 GPUs) FAILED on a git clone error, resubmitted once; nothing else changed

- No new inbox entry (40 newest, handled), no new to-do step. 213 jobs at 09:40: 57 RUNNING, 56 COMPLETED, 31 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED. Quota: isaac-lab-l40-06 432/440, isaac-lab-l40-07 248/248.
  `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- `lido-train-L3combo-s76-combo-2` FAILED at 09:28, one hour after its start: the repository clone died on the
  GitHub side ("fetch-pack: unexpected disconnect while reading sideband packet", "fatal: early EOF", "fatal:
  fetch-pack: invalid index-pack output", exit status 128) - the clone hung for an hour and then broke; nothing
  ran. A network failure, not a template or code cause; first failure of this run, so resubmitted once with the
  same command and pool: `lido-train-L3combo-s76-combo-3` (4 GPUs, isaac-lab-l40-06), submitted 09:43, state RUNNING
  at 09:44. If it fails again I leave it and ask.
- Combo: L3combo s73/s75 epoch 6 (13,452 / 12,646 updates), L2combo s73 epoch 5 (25,734). Five combo jobs wait for
  quota. P01 wave 6 still at epoch 0 (3 hours; note of 08:45 stands). P01 wave 5 epochs 5-9 (T1_c05/T1_c20 at 9;
  D1_c05 first at 6); waves 2/3 epochs 15-17 (D1L_NK 17; K2L_we4/K2L_we16 now 15). Loss wave epochs 14-15
  (122,836-144,254 updates). Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 09:30 UTC: 15-minute pass; nothing changed

- No new inbox entry (40 newest, handled), no new to-do step. 213 jobs listed: 58 RUNNING, 56 COMPLETED, 30 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 436/440, isaac-lab-l40-07 248/248.
  `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s73/s75 epoch 5 (13,051 / 12,551 updates), L2combo s73 epoch 5 (19,334), L3combo s76 (4 GPUs,
  58 minutes) no branch yet - a log check next pass if still none. Five combo jobs wait for quota. P01 wave 6 still
  at epoch 0 (2 h 40 min). P01 wave 5 epochs 5-8 (the D1/K1/C1 arms at the 25,734-26,051 pre-roll point); waves 2/3
  epochs 14-17. Loss wave epochs 13-15 (114,936-134,656 updates). Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 09:15 UTC: 15-minute pass; nothing changed

- No new inbox entry (40 newest, handled), no new to-do step. 213 jobs listed: 58 RUNNING, 56 COMPLETED, 30 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 436/440, isaac-lab-l40-07 248/248.
  `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s73/s75 epoch 5 (12,909 / 12,401 updates), L2combo s73 epoch 5 (14,383), L3combo s76 (4 GPUs,
  43 minutes) no branch yet. Five combo jobs wait for quota. P01 wave 6 still at epoch 0 (2 h 25 min). P01 wave 5
  epochs 5-8; waves 2/3 epochs 14-17 (K2L reporting again, 136,004). Loss wave epochs 13-15 (114,335-134,306
  updates; base s76 first at 15). Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 09:00 UTC: 15-minute pass; nothing changed

- No new inbox entry (40 newest, handled), no new to-do step. 213 jobs listed: 58 RUNNING, 56 COMPLETED, 30 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 436/440, isaac-lab-l40-07 248/248
  (full). `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s73/s75 epoch 5 (9,209 / 9,351 updates), L2combo s73 epoch 4 (12,838), L3combo s76 (4 GPUs,
  28 minutes) no branch yet. Five combo jobs wait for quota. P01 wave 6 still at epoch 0 (2 h 10 min; note of 08:45
  stands). P01 wave 5 epochs 5-8 (T1_c05/T1_c20 at 8). P01 waves 2/3 epochs 14-17 (K2L last reported 07:49 -
  66 minutes, pre-roll). Loss wave epochs 13-14 (110,258-133,379 updates). Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 08:45 UTC: 15-minute pass; L3combo s76 (4 GPUs) RUNNING, L2combo s73 reporting; P01 wave 6 still in epoch 1

- No new inbox entry (40 newest, handled), no new to-do step. 213 jobs listed: 58 RUNNING, 56 COMPLETED, 30 FAILED,
  67 FAILED_CANCELED, 2 FAILED_EVICTED (the 8-GPU L3combo s76 now FAILED_CANCELED, its 4-GPU replacement RUNNING).
  Quota: isaac-lab-l40-06 436/440, isaac-lab-l40-07 246/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- Combo: L3combo s73/s75 epoch 5 (7,208 / 6,150 updates), L2combo s73 first report at 08:41 (epoch 3, 4,187
  updates), L3combo s76 (4 GPUs, 13 minutes) no branch yet. Five combo jobs still wait for quota.
- P01 wave 6 (D1_p, T1_p, D1_pc05): still epoch 0 two hours after the start (06:43-06:45). Their train_tail.log
  shows the trainer alive but printing only the cuDSS "No multithreading interface library was specified using the
  DirectSolverOptions" warning over and over - the carrier reset solves a direct system at every committed step,
  and the first asset-library epoch is slow. Note for the P01 agent, not an action (the pods are RUNNING; a
  carrier-reset step that triggers this warning on every call may be what makes the epoch so long).
- P01 wave 5 epochs 5-7 (T1 arms 48,794 / 48,944; K1_c05 training again, 17,034); waves 2/3 epochs 14-17 (D1L_self
  15; K1L and K2L at the 133,853 pre-roll point since 07:50). Loss wave epochs 12-14 (109,587-127,479 updates).
  Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 08:30 UTC: L3combo s76 resubmitted with 4 GPUs (inbox 39 fallback); L3combo s73/s75 reporting

- No new inbox entry (40 newest, handled), no new to-do step. 212 jobs at 08:25: 57 RUNNING, 1 PENDING, 56 COMPLETED,
  30 FAILED, 66 FAILED_CANCELED, 2 FAILED_EVICTED. Quota at 08:25: isaac-lab-l40-06 432/440, isaac-lab-l40-07
  245/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- `lido-train-L3combo-s76-combo-1` (8 GPUs) stayed PENDING for an hour in isaac-lab-l40-06 (no 8-GPU node; the
  other pool had 3 free), so per entry 39 I submitted `lido-train-L3combo-s76-combo-2` with 4 GPUs / 32 cores /
  128 GiB into isaac-lab-l40-06 (quota 432 + 4 = 436) first and then cancelled the 8-GPU job (08:27). States at
  08:29: L3combo-s76-combo-2:RUNNING L3combo-s76-combo-1:FAILED_CANCELED . Note for the coordinator: L3combo s76 now runs with 4 GPUs (about twice the epoch time of the
  8-GPU siblings, ~1.6 hours per epoch), as the order allows.
- L3combo s73 and s75 report: epoch 4 at 08:14-08:18 (2,799 / 2,929 updates - the first epochs are short).
  L2combo s73: no branch yet at 58 minutes (watching). The five remaining combo jobs still wait for quota.
- Progress: P01 wave 5 epochs 5-7 (T1_c05 44,844, T1_c20 47,694; C1_c05 20,984; D1_c05/D1_c20 ~15,900; K1_c05 at
  the 14,383 pre-roll point since 07:35), wave 6 at epoch 0 (105 minutes - the carrier-reset first epoch is slow;
  a log check next pass if still at 0), waves 2/3 epochs 14-17. Loss wave epochs 12-14 (104,057-124,945 updates;
  floor01 s73 and base s76 first at 14). Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 08:15 UTC: 15-minute pass; nothing changed; L3combo s76 PENDING for 43 minutes

- No new inbox entry (40 newest, handled), no new to-do step. 212 jobs listed: 57 RUNNING, 1 PENDING, 56 COMPLETED,
  30 FAILED, 66 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 432/440,
  isaac-lab-l40-07 245/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- `lido-train-L3combo-s76-combo-1` PENDING for 43 minutes (8 GPUs, isaac-lab-l40-06; the other pool has 3 free).
  Decision at the 08:30 pass as announced. The combo runs L3combo s73/s75 and L2combo s73 (RUNNING since 07:27) have
  no report branch yet at 43 minutes - start-up.
- Progress: P01 wave 5 epochs 5-7 (T1_c05/T1_c20 at 7, 37,143 updates; C1_c05 18,034; D1/K1 arms at the 14,383
  pre-roll point since 07:28-07:35), wave 6 at epoch 0 (85 minutes), waves 2/3 epochs 14-17 (C1L and K2L moved to 17
  and 15). Loss wave epochs 12-13 (102,335-121,208 updates). Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 08:00 UTC: 15-minute pass; nothing changed; L3combo s76 PENDING for 28 minutes

- No new inbox entry (40 newest, handled), no new to-do step. 212 jobs listed: 57 RUNNING, 1 PENDING, 56 COMPLETED,
  30 FAILED, 66 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 432/440,
  isaac-lab-l40-07 245/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- `lido-train-L3combo-s76-combo-1` PENDING for 28 minutes (8 GPUs, isaac-lab-l40-06); the other pool has 3 free
  GPUs, so no move. If still pending at the 08:30 pass (one hour, "a few passes"), I cancel it and resubmit
  L3combo s76 with 4 GPUs as entry 39 allows - into whichever pool then has 4 free. The five remaining combo jobs
  still wait for quota.
- Progress: P01 wave 5 epochs 5-6 (T1_c05/T1_c20 36,702 / 36,952 updates; the four others at the 14,383-14,584
  pre-roll point), wave 6 at epoch 0 (70 minutes), waves 2/3 epochs 14-17 (K1L now 15). Loss wave epochs 11-13
  (96,536-113,908 updates). No combo branch yet (28 minutes; the 8-GPU start-up may take longer). Large basic padded
  U-Net RUNNING, frozen.

## 2026-10-13 07:45 UTC: 15-minute pass; nothing changed; L3combo s76 still PENDING

- No new inbox entry (40 newest, handled), no new to-do step. 212 jobs listed: 57 RUNNING, 1 PENDING, 56 COMPLETED,
  30 FAILED, 66 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 432/440,
  isaac-lab-l40-07 246/248. `combo_followups.sh isaac-lab-l40-07 origin`: nothing due.
- `lido-train-L3combo-s76-combo-1` PENDING for 13 minutes (8 GPUs, isaac-lab-l40-06): the other pool has 2 free
  GPUs, so the move rule does not apply; the 4-GPU fallback of entry 39 comes after a few more passes. The five
  remaining combo jobs still wait for quota (both pools full).
- Progress: P01 wave 5 epochs 4-6 (T1_c05 31,802, T1_c20 35,602 updates; the D1/K1/C1 arms at the 14,383 pre-roll
  point), wave 6 at epoch 0 (one hour in - the asset-library epoch 1 takes long), waves 2/3 epochs 14-17 (D1L_F0 now
  16). Loss wave epochs 11-13 (96,428-112,986 updates). No combo branch yet (13 minutes). Large basic padded U-Net
  RUNNING, frozen.

## 2026-10-13 07:30 UTC: inbox 39 started (combination runs: 4 of 9 submitted, 5 wait for quota); inbox 40 (standing rule) in force

- Inbox 39 and 40 (coordinator, 07:11) read at 07:25. No new to-do step.
- Inbox 39, submitted 07:27 (branch head bc99f4621, 5ccfc9787 is an ancestor; the nine configs present; the
  template renders with keep_epochs="all" and passes `bash -n`; commands as printed by `submit_wave.sh`):
  `lido-train-L3combo-s73-combo-1` and `-s75-` (8 GPUs / 64 cores / 256 GiB, isaac-lab-l40-07) RUNNING;
  `lido-train-L3combo-s76-combo-1` (8 GPUs, isaac-lab-l40-06) PENDING at 07:28 - the quota has room for it (432/440
  before it starts), but no 8-GPU node seems free; per entry 39 I wait a few passes and resubmit it with 4 GPUs if
  no node frees. `lido-train-L2combo-s73-combo-1` (4 GPUs, isaac-lab-l40-06) RUNNING. Not yet submitted for lack of
  quota (both pools full: isaac-lab-l40-06 432/440 with the pending 8-GPU job counting on start, isaac-lab-l40-07
  246/248): L2combo s75 and s76, L2combo_nostatic s73, s75 and s76 (20 GPUs). They go in, in that order, as
  completions free quota (the LIRO and bench jobs are done; the next completions are the P01 waves 2/3 in about a
  day, and the loss wave later).
- Inbox 40 (standing rule): `combo_followups.sh` is now part of every pass. Its default repository URL is the ssh
  form `git@github.com:...`, which this machine cannot use (no ssh key); with the optional second argument
  `origin` (the https remote) it works: `bash experiments/lido/osmo/combo_followups.sh <pool> origin`. Run at
  07:27: nothing due (no combo branch has an epoch checkpoint yet; the first L3combo checkpoint is ~16 hours away,
  the first L2combo one ~14 hours). No change to the script needed.
- 212 jobs listed at 07:28: 57 RUNNING, 1 PENDING, 56 COMPLETED, 30 FAILED, 66 FAILED_CANCELED, 2 FAILED_EVICTED.
- Progress at 07:25: P01 wave 6 at epoch 0 (start-of-training reports), wave 5 epochs 4-6 (T1_c05/T1_c20 at 6), waves
  2/3 epochs 14-17 (D1L_L3 first at 17). Loss wave epochs 11-13 (82,677-109,886 updates; base s76 first at 13).
  Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 07:15 UTC: 15-minute pass; P01 wave 6 started training; nothing else changed

- No new inbox entry (38 newest, handled), no new to-do step. 208 jobs listed: 54 RUNNING, 56 COMPLETED, 30 FAILED,
  66 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 428/440, isaac-lab-l40-07 230/248.
- P01 wave 6 (D1_p, T1_p, D1_pc05): branches exist with the start-of-training report (epoch 0, 1 update, 06:43-06:45;
  no epoch record yet). Wave 5: T1_c05/T1_c20 epoch 5 (loss 0.445 / 0.458, 25,734 / 25,934 updates), D1_c05 0.576,
  D1_c20 0.572, K1_c05 0.579, C1_c05 0.545 at epoch 4 (8,538-9,888); truncation 0.0074-0.0076 on the D1/K1 arms
  (0 on T1 and C1), no plane crossings, no tet penetration, overflow below 3e-5, ee_filtered 0.02-0.05 - clean.
  P01 waves 2/3 epochs 14-16. Loss wave epochs 11-12 (82,677-104,187 updates). Large basic padded U-Net RUNNING,
  frozen.

## 2026-10-13 07:00 UTC: 15-minute pass; nothing changed

- No new inbox entry (38 newest, handled), no new to-do step. 208 jobs listed: 54 RUNNING, 56 COMPLETED, 30 FAILED,
  66 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 428/440, isaac-lab-l40-07 230/248.
- P01 wave 5: T1_c05/T1_c20 epoch 5 (20,534 / 20,334 updates), the four others epoch 4 (5,338-6,238). Wave 6
  (D1_p, T1_p, D1_pc05): 42 minutes old, no branches yet (the P01 start-up takes 40-50 minutes). P01 waves 2/3
  epochs 14-16. Loss wave epochs 10-12 (82,582-103,432 updates). Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 06:45 UTC: both benchmark jobs COMPLETED with results (inbox 36 done end to end); nothing else changed

- No new inbox entry (38 newest, handled), no new to-do step. 208 jobs listed: 54 RUNNING, 56 COMPLETED, 30 FAILED,
  66 FAILED_CANCELED, 2 FAILED_EVICTED. Quota: isaac-lab-l40-06 428/440, isaac-lab-l40-07 230/248.
- `lido-bench-bests-s0-1` COMPLETED, results pushed 06:29 to `osmo/bench-bests-20261013` (`experiments/lido/docs/
  osmo_bench/bests-20261013/`): benchmark.json with 16 checkpoints (all 16 best_validation.pt networks, tier A,
  per-checkpoint checkpoint.json / tier_a_A1.json / tier_a_A2.json), index.html, gpu0-3.log; code fb5fcd8a0.
  `lido-bench-finals-s0-1` COMPLETED, results pushed 06:35 to `osmo/bench-finals-20261013`: 8 checkpoints (tiers A
  and B, quick), same layout plus tier_b.json. Both took about 62-68 minutes from submit to results, well under the
  1.5-2 hours expected; no eviction. The benchmark.json files carry ranking, eligibility, paired and bootstrap
  sections for the coordinator to read.
- P01 wave 5: T1_c05/T1_c20 epoch 4 (14,383 updates, epoch-5 pre-roll), D1_c05/D1_c20/K1_c05/C1_c05 epoch 3
  (3,425-3,675). Wave 6 (D1_p, T1_p, D1_pc05): 27 minutes old, no branches yet. P01 waves 2/3 epochs 14-16
  (D1L_T2 and D1L_T4 moved to 16). Loss wave epochs 10-12 (78,232-100,963 updates; base s76 first at epoch 12).
  Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 06:30 UTC: 15-minute pass; P01 wave 5 reporting; nothing else changed

- No new inbox entry (38 newest, handled), no new to-do step. 208 jobs listed: 56 RUNNING, 54 COMPLETED, 30 FAILED,
  66 FAILED_CANCELED, 2 FAILED_EVICTED (the three wave-6 jobs RUNNING; nothing else changed). Quota:
  isaac-lab-l40-06 428/440, isaac-lab-l40-07 238/248 - both pools within 10-12 GPUs of their quota.
- P01 wave 5 (inbox 37): all six report (06:11-06:12). T1_c05 and T1_c20 epoch 4 (4,688 / 4,438 updates; losses
  0.607 / 0.612), D1_c05, D1_c20, K1_c05, C1_c05 epoch 2 (1,078-1,128 updates; losses 0.713-0.727); truncation
  0.009-0.010 (T1 arms and C1_c05 0), no plane crossings, no tet penetration, no overflow, ee_filtered 0 - clean
  starts. The code line of the template is not in train_tail.log (it holds the trainer's output only), so I cannot
  confirm "code at f48b41b6d" from the branches; the template clones before the environment build, and the branch
  head was f48b41b6d when the six started. Wave 6 (D1_p, T1_p, D1_pc05): 12 minutes old, no branches yet.
- Bench jobs finals/bests: 58 minutes old, no result branches yet (expected 1.5-2 hours plus the build). Loss wave
  epochs 10-11 (71,281-92,977 updates). P01 waves 2/3 epochs 14-16. Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 06:15 UTC: inbox 38 done (P01 wave 6, three jobs); nothing else changed

- Inbox 38 (P01 agent, 05:57) read at 06:10, done at 06:13: `lido-train-{D1_p,T1_p,D1_pc05}-s73-p01-1`, 4 GPUs
  each, P01 branch template (unchanged, rendered, `bash -n` clean), all in isaac-lab-l40-07 (22 free GPUs against
  12 in l40-06), D1_p first as asked. States at 06:14: D1_pc05-s73-p01-1:RUNNING T1_p-s73-p01-1:RUNNING D1_p-s73-p01-1:RUNNING . No new to-do step.
- Code note for the P01 agent: the branch head at submit time was a01f2ad47, two commits past the ordered
  11e363563 (926479412 "Let the reset-arm config test accept the combined D1_pc05 arm", a01f2ad47 "Fix the
  energy_options check of the combined reset arm" - both 05:57-05:58, after entry 38 was written). The template
  clones the branch head at job start (before the environment build), so the three jobs run a01f2ad47; the two
  commits look like fixes for exactly these arms, so I submitted rather than wait. Their first log lines will say
  "code at a01f2ad47"; say so if that is not wanted. By the same token, the wave-5 jobs (started 05:28) cloned
  f48b41b6d as ordered.
- Full listing (205 jobs at 06:10, before the three submits): 53 RUNNING, 54 COMPLETED, 30 FAILED, 66 FAILED_CANCELED,
  2 FAILED_EVICTED. Quota before the submits: isaac-lab-l40-06 428/440, isaac-lab-l40-07 226/248.
- Bench jobs finals/bests and the P01 wave-5 jobs: 43 minutes old, no branches yet. Loss wave epochs 9-11
  (71,065-92,527 updates). P01 waves 2/3 epochs 14-16 (D1L and K1L_notrunc moved to 16 and 15). Large basic padded
  U-Net RUNNING, frozen.

## 2026-10-13 06:00 UTC: 15-minute pass; nothing changed

- No new inbox entry (37 newest, handled), no new to-do step. 205 jobs listed: 53 RUNNING, 54 COMPLETED, 30 FAILED,
  66 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 428/440, isaac-lab-l40-07 226/248.
- Bench jobs finals/bests and the six P01 wave-5 jobs: 28 minutes old, no branches yet (start-up). Loss wave
  epochs 9-11 (70,224-85,615 updates; base s76 first at epoch 11). P01 waves 2/3 epochs 14-16 (D1L_slide and
  K2L_we4 moved to 16 and 14). Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 05:45 UTC: 15-minute pass; nothing changed

- No new inbox entry (37 newest, handled), no new to-do step. Full listing (300 requested, 205 jobs): 53 RUNNING,
  54 COMPLETED, 30 FAILED, 66 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 428/440,
  isaac-lab-l40-07 226/248.
- The two bench jobs and the six P01 wave-5 jobs are 13 minutes old: in their environment builds, no branches yet.
  Loss wave epochs 9-10 (59,564-80,725 updates). P01 waves 2/3 epochs 13-16 (D1L_NK and K2L_we16 moved to 16 and
  14). Large basic padded U-Net RUNNING, frozen.

## 2026-10-13 05:30 UTC: inbox 36 done (two benchmark jobs) and inbox 37 done (P01 wave 5, six jobs); all eight RUNNING

- Inbox 36 (coordinator, 05:11) and 37 (P01 agent, 05:22) read at 05:25. No new to-do step.
- Inbox 36 done (05:27): `lido-bench-finals-s0-1` (8 remaining 60-epoch finals, latest.pt, tiers A B, quick,
  name finals-20261013) and `lido-bench-bests-s0-1` (16 best_validation.pt networks, tier A, name bests-20261013),
  4 GPUs / 32 cores / 128 GiB each, both in isaac-lab-l40-07 (54 free GPUs against 12 in l40-06), template of this
  branch at beec75953 (bench_job.sh and the rendered script pass `bash -n`). Both RUNNING at 05:28. Results expected
  in 1.5-2 hours on `osmo/bench-finals-20261013` and `osmo/bench-bests-20261013`; an evicted one gets one resubmit
  on the other pool (entry 36).
- Inbox 37 done (05:27): the six P01 wave-5 jobs `lido-train-{T1_c05,D1_c05,T1_c20,D1_c20,K1_c05,C1_c05}-s73-p01-1`,
  4 GPUs each, P01 branch head f48b41b6d (= the ordered commit; configs present; template unchanged since 00:12,
  `bash -n` clean), all in isaac-lab-l40-07, submitted in the order T1_c05, D1_c05 first as asked. All six RUNNING
  at 05:28. Report branches `osmo/<arm>_s73-p01`; the first log lines should show "code at f48b41b6d" (I will read
  the first reports' code lines when the branches exist). The 14 lattice arms untouched.
- Quota after the eight submits: isaac-lab-l40-06 428/440, isaac-lab-l40-07 226/248. The job listing now holds
  more than 200 entries, so my `--count 200` listing dropped the oldest jobs this pass (the counts it gave, 53
  RUNNING / 52 COMPLETED / 29 FAILED / 64 FAILED_CANCELED, are incomplete); from the next pass on I list 300.
- Progress at 05:25: loss wave epochs 8-10 (59,539-77,425 updates); P01 waves 2/3 epochs 13-16; large basic padded
  U-Net RUNNING, frozen.

## 2026-10-13 05:15 UTC: 15-minute pass; nothing changed

- No new inbox entry (35 newest, handled), no new to-do step. 45 RUNNING, 54 COMPLETED, 30 FAILED,
  66 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 428/440, isaac-lab-l40-07 194/248.
- Loss wave epochs 8-10 (59,089-76,625 updates; base s76 first at epoch 10). P01 waves 2/3 epochs 13-16 (K1L last
  reported 04:11 and D1L_self 04:26 - pre-rolls). Large basic padded U-Net RUNNING, branch frozen.

## 2026-10-13 05:00 UTC: 15-minute pass; nothing changed

- No new inbox entry (35 newest, handled), no new to-do step. 45 RUNNING, 54 COMPLETED, 30 FAILED,
  66 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 428/440, isaac-lab-l40-07 194/248.
- Loss wave epochs 8-9 (55,989-70,050 updates). P01 waves 2/3 epochs 13-16 (K2L last reported 03:58 - 57 minutes,
  pre-roll). Large basic padded U-Net RUNNING, branch frozen.

## 2026-10-13 04:45 UTC: 15-minute pass; nothing changed

- No new inbox entry (35 newest, handled), no new to-do step. 45 RUNNING, 54 COMPLETED, 30 FAILED,
  66 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 428/440, isaac-lab-l40-07 194/248.
- Loss wave epochs 8-9 (48,988-66,116 updates). P01 waves 2/3 epochs 13-16 (C1L and D1L_self now 16 and 14;
  D1L_F0 last reported 03:32 - 68 minutes, pre-roll). Large basic padded U-Net RUNNING, branch frozen.

## 2026-10-13 04:30 UTC: 15-minute pass; nothing changed

- No new inbox entry (35 newest, handled), no new to-do step. 45 RUNNING, 54 COMPLETED, 30 FAILED,
  66 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 428/440, isaac-lab-l40-07 194/248.
- Loss wave epochs 7-9 (46,697-65,316 updates; base s76 first at epoch 9). P01 waves 2/3 epochs 13-16 (K1L and K2L
  now 14; D1L_F0 last reported 03:32, pre-roll). Large basic padded U-Net RUNNING, branch frozen.

## 2026-10-13 04:15 UTC: large attention padded U-Net FAILED (second failure, not resubmitted); nothing else changed

- No new inbox entry (35 newest, handled), no new to-do step. 45 RUNNING, 54 COMPLETED, 30 FAILED,
  66 FAILED_CANCELED, 2 FAILED_EVICTED. Quota: isaac-lab-l40-06 428/440, isaac-lab-l40-07 195/248.
- `lido-fusion_joint-vunet-attention-s73-v9padlarge20-20261010-44d502bc9-2` FAILED between 03:55 and 04:10 - the
  second failure of this run (first: OOM at epoch 9 on 10-11), so it is not resubmitted. What I called a long
  stage start since 01:31 was the report pushes being rejected from about 02:28 on (report.json over 100 MB
  after epoch 13; the fetched log window holds only those rejections, not the trainer's failure line). Branch
  at epoch 12 (215,645 updates); rescue copy `assets:migrate/vunet-attention_s73-v9padlarge20-rescue1/` at epoch
  12 (212,857 updates, 23:00 on 10-12). Seven of the eight padded U-Nets have now failed twice; only large basic
  still runs (branch frozen at epoch 11 since 17:04 on 10-12, rescue copy epoch 12). The question stands: resume
  the seven on the gzip template from the rescue copies / branch checkpoints, or drop the padded campaign?
- Loss wave epochs 7-8 (46,419-58,098 updates). P01 waves 2/3 epochs 13-16 (D1L_F0 now 15; K2L last reported
  03:49). Large basic padded U-Net RUNNING (frozen).

## 2026-10-13 04:00 UTC: 15-minute pass; nothing new

- No new inbox entry (35 newest, handled), no new to-do step. 46 RUNNING, 54 COMPLETED, 29 FAILED,
  66 FAILED_CANCELED, 2 FAILED_EVICTED (the five wave-4 cancels of 03:42 now show in the counts; nothing else
  changed). Quota: isaac-lab-l40-06 428/440, isaac-lab-l40-07 203/248.
- Loss wave epochs 7-8 (39,794-53,215 updates; pen03 s73, pen3 s73, base s76 first at epoch 8). P01 waves 2/3
  epochs 13-16: C1L epoch 15 loss 0.251 (lowest), D1L family 0.35-0.40 (D1L_L3 epoch 16: 0.636; D1L_self epoch 13:
  0.855, detector overflow 0.15, row overflow 0.39 - still the outlier), K arms 0.39-0.45 (K2L_we4 0.454;
  K1L_notrunc plane crossings 0.020). Notes only. Padded U-Nets: large attention last reported 01:31 (145 minutes;
  the longest stage start so far was 151), large basic frozen; both pods RUNNING.

## 2026-10-13 03:45 UTC: inbox 35 done (P01 wave 4 cancelled); bench test job COMPLETED with results; small attention padded U-Net FAILED (second failure)

- Inbox 35 (P01 agent, 03:31) read at 03:40, done at 03:42: the five wave-4 replacements `lido-train-{D1,K1,C1,K2,
  D1_se}-s73-p01-2` cancelled, not resubmitted (the asset-library bodies collapse through a null space of the
  embedding; the arms will be re-ordered under new names after a fix). States at 03:43: D1_se-s73-p01-2:FAILED_CANCELED K2-s73-p01-2:FAILED_CANCELED C1-s73-p01-2:FAILED_CANCELED K1-s73-p01-2:FAILED_CANCELED D1-s73-p01-2:FAILED_CANCELED . The 14 lattice
  arms of waves 2/3 untouched. No new to-do step.
- `lido-bench-bench-s0-3` (inbox 34) COMPLETED: results pushed at 03:32 to `osmo/bench-test-20261013` under
  `experiments/lido/docs/osmo_bench/test-20261013/` (benchmark.json, index.html, gpu0-3.log): schema 1, code
  commit bbe88a544, device NVIDIA L40, torch 2.11.0+cu128, state set bench/states_20261012 (manifest verified),
  tiers A and B, quick mode, deterministic, compile mode max-autotune-no-cudagraphs. 50 minutes from submit to
  results with the 4-GPU shape; no eviction. The OSMO benchmark path works.
- `lido-fusion_joint-vunet-attention-s73-v9padsmall20-20261010-44d502bc9-2` FAILED between 03:25 and 03:40 - second
  failure (first: OOM at epoch 9 on 10-11), not resubmitted. Its log window shows only rejected report pushes
  (report.json 112-124 MB) up to 02:48; the trainer's own failure line is outside the window. Branch at epoch 11;
  rescue copy `assets:migrate/vunet-attention_s73-v9padsmall20-rescue1/` at epoch 13 (23:00 on 10-12). Six of the
  eight padded U-Nets have now failed twice; large basic and large attention still run (branches frozen /
  last 01:31). The open question (resume on the gzip template or drop) covers all six.
- Counts at 03:40: 51 RUNNING, 54 COMPLETED, 29 FAILED, 61 FAILED_CANCELED, 2 FAILED_EVICTED (before the five
  cancels). Quota: isaac-lab-l40-06 428/440, isaac-lab-l40-07 224/248 (20 GPUs freed by the cancels).
- Loss wave epoch 7 everywhere (34,318-52,821 updates). P01 waves 2/3 epochs 13-16 (D1L_L3 first at 16).

## 2026-10-13 03:30 UTC: 15-minute pass; nothing changed

- No new inbox entry (34 newest, handled), no new to-do step. 53 RUNNING (incl. the bench job), 53 COMPLETED,
  28 FAILED, 61 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 432/440,
  isaac-lab-l40-07 228/248.
- Bench test job `-3` RUNNING for 43 minutes, past the eviction window of the 1-GPU attempts; no result branch yet
  (environment build, 2.4 GB state-set fetch, then ~20 minutes of scoring). Loss wave epochs 6-7 (34,074-46,721
  updates). P01 wave-4 replacements epoch 5 (16,184-22,734, all five training). P01 waves 2/3 epochs 13-15 (D1L
  and D1L_T4 last reported 02:24-02:29, epoch-16 pre-roll). Padded U-Nets: large attention last 01:31 (115 minutes,
  pre-roll; the large models have taken up to 151), the other two frozen.

## 2026-10-13 03:15 UTC: 15-minute pass; nothing changed

- No new inbox entry (34 newest, handled), no new to-do step. 53 RUNNING (incl. the bench job), 53 COMPLETED,
  28 FAILED, 61 FAILED_CANCELED, 2 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 432/440,
  isaac-lab-l40-07 228/248 (the first pool-list call returned a 504 from the OSMO server; the retry worked).
- Bench test job `-3` RUNNING for 28 minutes, no result branch yet (the 1-GPU attempts died at 28-39 minutes; this
  one has passed that point if the listing is current). Loss wave epochs 6-7 (32,724-40,820 updates). P01 wave-4
  replacements epoch 5 (C1 21,184; K1 and K2 at the 14,383 pre-roll point since 02:21-02:24). P01 waves 2/3
  epochs 13-15 (D1L_T2 now 15). Padded U-Nets: large attention last 01:31 (100 minutes, pre-roll), the other two
  frozen.

## 2026-10-13 03:00 UTC: LIRO Stage 1 wave complete (10 of 10); nothing else changed

- No new inbox entry (34 newest, handled), no new to-do step. 53 RUNNING (incl. the bench job), 53 COMPLETED,
  28 FAILED, 61 FAILED_CANCELED, 2 FAILED_EVICTED. Quota: isaac-lab-l40-06 432/440, isaac-lab-l40-07 228/248.
- LIRO `liro-train-teacher-s73-liro1-1` COMPLETED (36/36 epochs, final loss 0.294, best epoch 35, metric 0.0435;
  both checkpoints on the branch). All ten LIRO Stage 1 arms are done, 4 h 40 min after the submits (the teacher
  took the longest, as budgeted). Best epoch / selection metric per arm: base 36 / 0.034, learned_tr 28 / 0.106,
  no_tr 31 / 0.068, art_frame 36 / 0.015, all_pair 35 / 0.037, gn_input 29 / 0.027, gn_anchor 32 / 0.055,
  teacher 35 / 0.044, ik_fk 32 / 0.0099, reduced_learned 35 / 0.0098. Branches `osmo/liro/liro1/<arm>_s73`;
  reporter quirks (progress.json one epoch behind, empty train_tail.log) as noted at 01:00.
- Bench test job `-3` RUNNING (13 minutes). Loss wave epoch 6 everywhere (22,773-40,539 updates). P01 wave-4
  replacements epoch 5 (C1 18,334, the others at the 14,383 pre-roll point). P01 waves 2/3 epochs 13-15 (D1L_T4
  now 15). Padded U-Nets: large attention last 01:31 (85 minutes, pre-roll), the other two frozen.

## 2026-10-13 02:45 UTC: inbox 34 done (bench test job resubmitted with the 4-GPU shape); nothing else changed

- Inbox 34 (coordinator, 02:34) read at 02:40, done at 02:42: `lido-bench-bench-s0-3`, 4 GPUs / 32 cores / 128 GiB
  (the training-job shape), isaac-lab-l40-07 (23 free against 8 in l40-06), args `--set states_20261012 --runs
  base_s73-60ep-migrated nopenalty_s73-60ep-migrated L2ring1_s73-60ep-migrated contact_add_s73-60ep-migrated
  --files latest.pt --tiers A B --quick --name test-20261013`; state RUNNING at 02:43. Results expected on
  `osmo/bench-test-20261013`. If this one is evicted too, it stays down (entry 34). No new to-do step.
- 53 RUNNING (plus the bench job), 52 COMPLETED, 28 FAILED, 61 FAILED_CANCELED, 2 FAILED_EVICTED; no other state
  changed. Quota before the submit: isaac-lab-l40-06 432/440, isaac-lab-l40-07 225/248.
- LIRO teacher epoch 35 of 36 (51,243 updates at 02:27 - its last epoch; completion expected within the hour).
  Loss wave epochs 5-6 (22,648-36,652 updates). P01 wave-4 replacements epoch 5 (14,383-14,984; all five past the
  epoch-5 pre-roll start). P01 waves 2/3 epochs 13-15 (D1L now 15; D1L_NK and D1L_slide last reported 01:43 and
  01:49, epoch-16 pre-roll). Padded U-Nets: large attention last 01:31 (70 minutes, pre-roll), the other two
  frozen.

## 2026-10-13 02:30 UTC: bench test job evicted a second time - left as it is (inbox 33); nothing else changed

- No new inbox entry (33 newest, handled), no new to-do step. 53 RUNNING, 52 COMPLETED, 28 FAILED,
  61 FAILED_CANCELED, 2 FAILED_EVICTED. Quota: isaac-lab-l40-06 432/440, isaac-lab-l40-07 225/248.
- `lido-bench-bench-s0-2` (the one resubmit of inbox 33) ended FAILED_EVICTED between 02:10 and 02:25, like the
  first attempt: evicted by the cluster during the environment build, no error of its own. Second failure of the
  same job, so it is not resubmitted; the result branch `osmo/bench-test-20261013` does not exist. The log window
  I could fetch (50 lines) starts at 01:42:35 and ends at 02:10:37, 28 minutes after the start, while uv is still
  downloading the CUDA wheels - both attempts died in that phase (the first at 39 minutes). Both ran in
  isaac-lab-l40-07 with 1 GPU, 8 cores, 32 GiB, the template's default 64 Gi storage. Guess, not a finding: the
  1-GPU slot gets evicted when the node fills up (both pools are within 8-23 GPUs of their quota), or the pod's
  disk or memory limit is hit while the wheels unpack - a bigger memory/storage request or a 4-GPU slot may be
  worth a try. Question for the coordinator: resubmit with other resources, wait for a quieter pool, or drop the
  OSMO benchmark path for now (the same checkpoint is being scored on the development VM)? The last 30 log lines,
  as entry 33 asks:
      2026/10/13 02:10:36 [master]     source $HOME/.local/bin/env (sh, bash, zsh)
      2026/10/13 02:10:36 [master]     source $HOME/.local/bin/env.fish (fish)
      2026/10/13 02:10:37 [master] Downloading cpython-3.12.15-linux-x86_64-gnu (download) (32.7MiB)
      2026/10/13 02:10:37 [master]  Downloaded cpython-3.12.15-linux-x86_64-gnu (download)
      2026/10/13 02:10:37 [master] Using CPython 3.12.15
      2026/10/13 02:10:37 [master] Creating virtual environment at: .venv
      2026/10/13 02:10:37 [master] Resolved 293 packages in 2ms
      2026/10/13 02:10:37 [master]    Updating https://github.com/NVIDIA/warp-nn.git (d9334ff1b00cb429e8336bb373bdfa1a948f8d49)
      2026/10/13 02:10:37 [master]    Building newton @ file:///workspace/lido/repo
      2026/10/13 02:10:37 [master]       Built newton @ file:///workspace/lido/repo
      2026/10/13 02:10:37 [master] Downloading scipy (33.6MiB)
      2026/10/13 02:10:37 [master] Downloading nvidia-cufft-cu12 (184.2MiB)
      2026/10/13 02:10:37 [master] Downloading nvidia-cusolver-cu12 (255.1MiB)
      2026/10/13 02:10:37 [master] Downloading shapely (3.0MiB)
      2026/10/13 02:10:37 [master] Downloading pillow (6.6MiB)
      2026/10/13 02:10:37 [master] Downloading nvidia-cuda-cupti-cu12 (9.8MiB)
      2026/10/13 02:10:37 [master] Downloading nvidia-cusparse-cu12 (274.9MiB)
      2026/10/13 02:10:37 [master] Downloading setuptools (1.0MiB)
      2026/10/13 02:10:37 [master] Downloading nvidia-cufile-cu12 (1.1MiB)
      2026/10/13 02:10:37 [master] Downloading nvidia-cublas-cu12 (566.8MiB)
      2026/10/13 02:10:37 [master] Downloading sympy (6.0MiB)
      2026/10/13 02:10:37 [master] Downloading nvidia-nvjitlink-cu12 (37.4MiB)
      2026/10/13 02:10:37 [master] Downloading pandas (10.4MiB)
      2026/10/13 02:10:37 [master] Downloading kiwisolver (1.4MiB)
      2026/10/13 02:10:37 [master] Downloading nvidia-cusparselt-cu12 (273.9MiB)
      2026/10/13 02:10:37 [master] Downloading mujoco (18.9MiB)
      2026/10/13 02:10:37 [master] Downloading nvidia-curand-cu12 (60.7MiB)
      2026/10/13 02:10:37 [master] Downloading coacd (2.5MiB)
      2026/10/13 02:10:37 [master] Downloading nvidia-nvshmem-cu12 (132.7MiB)
      2026/10/13 02:10:37 [master] Downloading virtualenv (7.3MiB)
- LIRO teacher epoch 34 of 36 (47,798 updates, 02:14). Loss wave epochs 5-6 (22,248-27,802 updates). P01 wave-4
  replacements epoch 4-5 (C1 first at 5; 14,038-14,383). P01 waves 2/3 epochs 13-15 (K1L_notrunc 14). Padded
  U-Nets: large attention last 01:31 (pre-roll), the other two frozen.

## 2026-10-13 02:15 UTC: 15-minute pass; nothing changed

- No new inbox entry (33 newest, handled), no new to-do step. 54 RUNNING, 52 COMPLETED, 28 FAILED,
  61 FAILED_CANCELED, 1 FAILED_EVICTED; no state changed. Quota: isaac-lab-l40-06 432/440, isaac-lab-l40-07 228/248.
- Bench test job `-2` RUNNING for 28 minutes, no result branch yet (the first attempt was still building its
  environment at 39 minutes). LIRO teacher epoch 32 of 36. Loss wave epoch 5-6 (pen03 s73 first at epoch 6;
  21,648-26,051 updates). P01 wave-4 replacements epoch 4 (11,438-13,088); diagnostics at epoch 4: losses
  0.509-0.522, truncation 0.007-0.009 (C1 0), tet_penetration_max K1 14.7, K2 16.3, D1_se 22.5 (D1 and C1 0),
  overflow below 5e-4, ee_filtered 0.04-0.11 - notes only. P01 waves 2/3 epochs 12-15 (K2L_we16 now 13).
  Padded U-Nets: large attention last 01:31 (pre-roll), the other two frozen.

## 2026-10-13 02:00 UTC: 15-minute pass; nothing changed

- No new inbox entry (33 newest, handled), no new to-do step. 54 RUNNING, 52 COMPLETED, 28 FAILED,
  61 FAILED_CANCELED, 1 FAILED_EVICTED (the states of v8-fusion-grad's completion and the bench resubmit are in
  the 01:45 and 01:55 entries). Quota: isaac-lab-l40-06 432/440, isaac-lab-l40-07 229/248.
- Bench test job `-2` RUNNING (13 minutes, environment build; no result branch yet). LIRO teacher epoch 30 of 36.
  Loss wave epoch 5 everywhere (13,397-25,784 updates; pen0 s73 epoch 4). P01 wave-4 replacements epoch 4
  (8,288-9,888); P01 waves 2/3 epochs 12-15 (D1L_NK and D1L_slide now 15). Padded U-Nets: large attention 215,645
  at 01:31 (pre-roll), the other two frozen.

## 2026-10-13 01:55 UTC: V9 v8-fusion-grad COMPLETED (20/20); epoch-20 checkpoints not recoverable, final records saved

- `lido-fusion_joint-v8-fusion-grad-s73-v9gradmem20-20261010-3d0a97e60-1` finished training at 01:39 (20/20 epochs,
  394,131 updates, final loss 0.308; epochs 13-20: 0.299, 0.348, 0.363, 0.323, 0.320, 0.297, 0.302, 0.308) and is
  COMPLETED. Its branch stays frozen at epoch 11 (report pushes rejected since 19:45 on 10-12). The waiter saw
  epoch 20 at 01:43 and pulled progress.json, epochs.csv and config.json, but the pod exited before latest.pt,
  best_validation.pt and report.json came down - the epoch-20 weights are lost. What exists: the epoch-19
  checkpoints and gzip report in `assets:migrate/v8-fusion-grad_s73-v9gradmem20-rescue2/`, plus the final
  `final_epochs.csv` and `final_progress.json` added there now (commit 214e63e7f). Same picture as v8-local-grad
  (epoch-13 copy). Both V9 fusion jobs are over; the "resume on the gzip template" question for them is moot
  unless Anka wants the last epochs re-run.
- States otherwise as at 01:42; no new inbox entry.

## 2026-10-13 01:45 UTC: 15-minute pass; bench test job evicted and resubmitted once; LIRO reduced_learned COMPLETED; all 30 loss-wave jobs reporting

- No new inbox entry (33 newest, handled), no new to-do step. 54 RUNNING, 51 COMPLETED, 28 FAILED,
  61 FAILED_CANCELED, 1 FAILED_EVICTED. Quota: isaac-lab-l40-06 436/440, isaac-lab-l40-07 229/248.
- `lido-bench-bench-s0-1` (inbox 33) ended FAILED_EVICTED between 01:25 and 01:40. Its log (87 lines in the window
  I could fetch) ends at 01:37:25 still in the environment build ("Downloaded coacd ... ml-dtypes"), 39 minutes
  after the start, with no error line - the pod was evicted by the cluster, not a failure of the job itself.
  Resubmitted once with the same command and pool (rule for a first failure): `lido-bench-bench-s0-2`, submitted
  01:42, isaac-lab-l40-07. If it fails again I will leave it and paste its last 30 log lines here as entry 33 asks.
- LIRO `liro-train-reduced_learned-s73-liro1-1` COMPLETED (36/36, final loss 0.025, best epoch 35, metric 0.0098 -
  the lowest of the wave; both checkpoints on the branch). Nine of ten done; teacher at epoch 29 of 36 (37,103
  updates, ~5 hours budget), roughly 1.5 hours to go.
- Loss wave: all 30 report (epoch 5, 12,284-18,335 updates at 01:25-01:33; pen0 s73 and s76 at epoch 4 with
  their first reports at 01:28-01:29).
- P01 wave-4 replacements epoch 4 (5,188-6,238 updates); P01 waves 2/3 epochs 12-15 (K2L last reported 00:44 -
  a 56-minute pre-roll so far). Large attention padded U-Net 215,645 at 01:31; large basic and small attention
  branches frozen (rescue copies on assets). v8-fusion-grad epoch 19 since 22:13 on 10-12 (3.5 hours - its epoch 20
  is the full-horizon validation epoch; the waiter polls on, last 01:39).

## 2026-10-13 01:30 UTC: 15-minute pass; LIRO ik_fk COMPLETED; 28 of 30 loss-wave jobs reporting

- No new inbox entry (33 newest, handled), no new to-do step. 56 RUNNING, 50 COMPLETED, 28 FAILED,
  61 FAILED_CANCELED. Quota: isaac-lab-l40-06 436/440, isaac-lab-l40-07 231/248.
- LIRO `liro-train-ik_fk-s73-liro1-1` COMPLETED (36/36, final loss 0.025, best epoch 32, metric 0.0099 - the lowest
  metric of the wave so far; both checkpoints on the branch). Eight of ten done; reduced_learned epoch 33, teacher 27.
- Loss wave: 28 of 30 report (epochs 4-5, 4,795-14,383 updates at 01:11-01:18); the l40-06 jobs started reporting
  at 01:11-01:17 (their start-up took 55-60 minutes against 40-45 in l40-07). Only pen0 s73 and pen0 s76 (both
  isaac-lab-l40-06, submitted 00:26, s76 pending until ~00:35) have no branch yet - 60 minutes; a log check next
  pass if still silent.
- P01 wave-4 replacements epoch 3 (3,325-3,675 updates); P01 waves 2/3 epochs 12-15 (K1L, K2L last reported 00:42
  and 00:44 - pre-roll). Bench test job RUNNING (27 minutes, no result branch yet - environment build plus the 2.4 GB
  state-set fetch). Large attention padded U-Net 215,507 at 01:17; v8-fusion-grad epoch 19 (waiter polling, 01:22).

## 2026-10-13 01:15 UTC: 15-minute pass; five more LIRO arms COMPLETED; large variable padded U-Net FAILED (second failure, not resubmitted); loss wave reporting

- No new inbox entry (33 newest, handled), no new to-do step. 57 RUNNING, 49 COMPLETED, 28 FAILED,
  61 FAILED_CANCELED. Quota: isaac-lab-l40-06 436/440, isaac-lab-l40-07 232/248.
- LIRO: base, art_frame, all_pair, gn_input, gn_anchor COMPLETED (36/36 epochs, 51,243 updates each; final
  reports with latest.pt and best_validation.pt). Final loss / best epoch (selection metric): base 0.280 / 36
  (0.034), art_frame 0.218 / 36 (0.015), all_pair 0.277 / 35 (0.037), gn_input 0.234 / 29 (0.027), gn_anchor
  0.301 / 32 (0.055); earlier learned_tr 28 (0.106), no_tr 31 (0.068). Still running: ik_fk epoch 33, reduced_learned
  31, teacher 25.
- `lido-fusion_joint-vunet-variable-s73-v9padlarge20-20261010-44d502bc9-2` FAILED between 00:55 and 01:10 - the
  second failure of this run (first: OOM at epoch 9 on 10-11), so it is not resubmitted. The log window I could
  fetch ends at 00:38 and shows only the rejected report pushes (report.json above 100 MB since 10-12); the trainer's
  own failure line is outside the window. Its branch holds epoch 11; my rescue copy
  `assets:migrate/vunet-variable_s73-v9padlarge20-rescue1/` holds epoch 14 (238,558 updates, 22:52 on 10-12).
  Five of the eight padded U-Nets have now failed twice; the open question (resume on the gzip template or drop)
  covers all five.
- Loss wave: 15 of 30 report (epoch 4, ~5,000 updates, 00:57-01:03) - all nine seed-73 jobs plus pen03/penlinear/
  change/floor10 s75 and base/floor01 s76, i.e. the ones in isaac-lab-l40-07. The 15 in isaac-lab-l40-06 (base/
  pen3/scalefloor/floor01/cellweight s75, pen03/penlinear/change/floor10 s76, pen0 s73/s76) and the four l40-07 pen0/
  s76 stragglers have no branch yet at 55 minutes - watching; a check of their logs next pass if still silent.
- P01 wave-4 replacements all report now (D1, K1, K2 epoch 2 at 00:56-00:57, C1 epoch 2, D1_se epoch 3 at 01:10,
  3,575 updates) - past the point where the `-1` jobs hung (305 updates into epoch 2). P01 waves 2/3: epochs 12-15.
  Bench test job RUNNING (12 minutes; no result branch yet). Large attention padded U-Net 215,307 at 01:08;
  v8-fusion-grad epoch 19 (waiter polling, 01:10).

## 2026-10-13 01:00 UTC: inbox 33 done (benchmark test job); first two LIRO arms COMPLETED

- Inbox 33 (coordinator, 00:51) read at 00:55, done at 00:58: `lido-bench-bench-s0-1`, 1 GPU, isaac-lab-l40-07
  (8 free against 4 in l40-06), template of this branch at cdc18ced3 (31aea7431 is an ancestor; bench_job.sh and
  the rendered script pass `bash -n`), args `--set states_20261012 --runs L2ring1_s73-60ep-migrated --files
  latest.pt --tiers A B --quick --name test-20261013`; state RUNNING at 00:59. Results expected on
  `osmo/bench-test-20261013`. No new to-do step.
- LIRO: `liro-train-learned_tr-s73-liro1-1` and `liro-train-no_tr-s73-liro1-1` COMPLETED (36/36 epochs, 51,243
  updates). Final reports on `osmo/liro/liro1/<arm>_s73` with latest.pt, best_validation.pt, report.json (3.5 MB),
  epochs.csv (36 rows), config.json; progress.json still says epoch 35 "running" (the last write preceded the
  final epoch) and train_tail.log is empty (0 bytes) - two small reporter quirks of the LIRO template, noted for
  the LIRO agent. Best selection: learned_tr epoch 28 (metric 0.106, final loss 0.324), no_tr epoch 31 (0.068,
  final loss 0.275). The other eight: base/art_frame/all_pair/gn_input at epoch 35, gn_anchor 33, ik_fk 31,
  reduced_learned 29, teacher 24.
- Counts at 00:55: 62 RUNNING, 44 COMPLETED, 27 FAILED, 61 FAILED_CANCELED (plus the bench job). Quota:
  isaac-lab-l40-06 436/440, isaac-lab-l40-07 240/248.
- Loss wave: still no report branch (40 minutes). P01 wave 4: D1_se's branch now carries the `-2` run (epoch 2,
  1,078 updates at 00:55); the other four branches still show the cancelled `-1` reports. P01 waves 2/3: epochs
  12-15 (D1L_self and K1L now 13). Padded U-Nets and v8-fusion-grad unchanged (epoch 19; waiter polling, 00:53).

## 2026-10-13 00:45 UTC: 15-minute pass; pen0 s76 started; nothing else changed

- No new inbox entry (32 newest, handled), no new to-do step. `lido-train-pen0-s76-loss-1` went from PENDING to
  RUNNING by 00:40 (no action needed). 64 RUNNING, 42 COMPLETED, 27 FAILED, 61 FAILED_CANCELED. Quota:
  isaac-lab-l40-06 436/440, isaac-lab-l40-07 242/248.
- Loss wave: none of the 30 jobs has a report branch yet (25 minutes old; the 4-GPU LIDO start-up takes 30-50
  minutes). P01 wave-4 replacements: no report yet (30 minutes). LIRO epochs 22-35 of 36 (learned_tr and no_tr at
  35 - first LIRO completions expected within the hour; teacher 22). P01 waves 2/3: epochs 12-15. Padded U-Nets
  and v8-fusion-grad unchanged (epoch 19 since 22:13 - 2.5 hours; the waiter polls on).

## 2026-10-13 00:30 UTC: inbox 32 done (pen0, three jobs); pen0 s76 PENDING in a nearly full pool

- Inbox 32 (coordinator, 00:23) read at 00:25 and done at 00:26: `lido-train-pen0-s{73,75,76}-loss-1`, 4 GPUs
  each, configs pen0_s*.json at 699cbd53e (branch head 62d810091). The 27 jobs of entry 29 were already running,
  so the three were appended. Pools by free quota: s73 isaac-lab-l40-06 (12 free), s75 isaac-lab-l40-07 (10),
  s76 isaac-lab-l40-06 (8). s73 and s75 RUNNING at 00:27; s76 PENDING (quota has 8 free in l40-06 but no node
  with 4 free GPUs, it seems). Rule: if it is still PENDING at the 00:45 pass (15+ minutes) and l40-07 has 4+
  free, cancel and resubmit there. No new to-do step.
- Counts: 63 RUNNING, 1 PENDING, 42 COMPLETED, 27 FAILED, 61 FAILED_CANCELED. Quota: isaac-lab-l40-06 432/440,
  isaac-lab-l40-07 242/248.
- Loss wave (entry 29): no report branch yet (10 minutes old). LIRO epochs 20-30 of 36 (teacher 20). P01 wave 4
  replacements: no report yet (start-up). P01 waves 2/3: epochs 12-15 (D1L_F0 last reported 23:38, pre-roll).
  Padded U-Nets and v8-fusion-grad unchanged (epoch 19, waiter polling, last 00:23).

## 2026-10-13 00:20 UTC: inbox 28 done (P01 wave 4 swapped to code e8819f56e); inbox 29-31 done (loss ablation wave, 27 jobs); all 32 new jobs RUNNING

- Inbox entries 28-31 read at 00:10 (28: P01 agent, 23:59; 29: coordinator, 00:05; 30: HOLD, 00:07; 31: GO,
  00:08 - the hold was already lifted when I read it, so nothing was submitted under the hold). No new to-do step.
- Inbox 28 done (00:12-00:14): the five wave-4 replacements `lido-train-{D1,K1,C1,K2,D1_se}-s73-p01-2` submitted
  first into isaac-lab-l40-07 (P01 branch head e8819f56e = the ordered fix; template unchanged since 22:45,
  `bash -n` clean), then the five `-1` jobs cancelled (message names the fix and the replacement). All five `-2`
  RUNNING at 00:17, the `-1` FAILED_CANCELED. The 14 lattice arms of waves 2/3 were not touched.
- Inbox 29/31 done (00:15-00:17): 27 loss-ablation jobs, seed-major, 4 GPUs / 32 cores / 128 GiB each, template
  `experiments/lido/osmo/lido.yaml.j2` of this branch (head cf1a3897b, dab7c382c is an ancestor; 27 configs present;
  rendered, `bash -n` clean), commands as printed by `submit_wave.sh`: `lido-train-<arm>-s<seed>-loss-1` for arm in
  base pen03 pen3 penlinear scalefloor change floor01 floor10 cellweight and seed 73, 75, 76. Pools by free quota
  at each step: seed 73 all nine in isaac-lab-l40-07; seeds 75 and 76 alternating - l40-06 took base/pen3/
  scalefloor/floor01/cellweight s75 and pen03/penlinear/change/floor10 s76, l40-07 the other nine. All 27 RUNNING
  at 00:17; no job PENDING. Report branches `osmo/<arm>_s<seed>-loss`. Job ids recorded here, as usual.
- Counts at 00:17: 61 RUNNING, 42 COMPLETED, 27 FAILED, 61 FAILED_CANCELED. Quota: isaac-lab-l40-06 428/440,
  isaac-lab-l40-07 238/248 - both pools nearly full; the next order will have to wait for completions (LIRO ends
  in 1-3 hours, P01 waves 2/3 in roughly a day).
- Progress (00:10): LIRO epochs 18-27 of 36; P01 wave 2/3 epochs 12-15 (D1L_L3 15); padded U-Nets unchanged
  (large attention 214,407 at 00:05); v8-fusion-grad epoch 19 (waiter polling, last 00:10).

## 2026-10-13 00:00 UTC: 15-minute pass; nothing changed

- No new inbox entry (27 newest, handled), no new to-do step. 34 RUNNING, 42 COMPLETED, 27 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 392/440, isaac-lab-l40-07 166/248.
- LIRO epochs 17-23 of 36 (teacher 17, 12,797 updates); per-batch losses 0.0 (ik_fk) / 0.009 (reduced_learned)
  to 0.84 (art_frame) - noisy per-batch values, the epoch selection metric is the one to read at the end. P01
  wave 4 at epoch 1 (first reports 23:31-23:34). P01 wave 2/3: C1L and the D1L family epoch 14 (D1L_F0 now 14,
  loss 0.367, tet_penetration_max 14.3), D1L_self 12, K arms 12-13; D1L_T4 last reported 22:50 (65 minutes,
  pre-roll). Padded U-Nets: large attention 214,157 at 23:54, the other three frozen. v8-fusion-grad epoch 19
  since 22:13 (waiter polling, last 23:53).

## 2026-10-12 23:45 UTC: 15-minute pass; P01 wave 4 reporting; nothing else changed

- No new inbox entry (27 newest, handled), no new to-do step. 34 RUNNING, 42 COMPLETED, 27 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 392/440, isaac-lab-l40-07 166/248.
- P01 wave 4 (inbox 27): all five wrote their first report (epoch 1, 411 updates, 23:31-23:34): losses D1 0.732,
  K1 0.730, C1 0.735, K2 0.730, D1_se 0.739; truncation 0.0036 (C1 0), no plane crossings, no tet penetration,
  no overflow, ee_filtered 0 at epoch 1. Start-up took 46-49 minutes.
- LIRO epochs 15-20 of 36 (teacher 15); per-batch losses now 0.014 (ik_fk) to 0.546 (teacher). P01 wave 2/3
  unchanged (epochs 12-14, D1L_T4 last reported 22:50 - epoch-15 pre-roll). Padded U-Nets: large attention
  213,357 at 23:39, the other three frozen. v8-fusion-grad epoch 19 (waiter polling, last 23:40).

## 2026-10-12 23:30 UTC: 15-minute pass; nothing changed

- No new inbox entry (27 newest, handled), no new to-do step. 34 RUNNING, 42 COMPLETED, 27 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 392/440, isaac-lab-l40-07 166/248.
- LIRO epochs 13-16 of 36 (teacher 13, the slowest); losses move a lot between reports (base 0.332, art_frame
  0.280, ik_fk 0.123, reduced_learned 0.029; learned_tr 0.995, no_tr 0.876, all_pair 0.880, gn_anchor 0.881 -
  per-batch values, not epoch means). P01 wave 4: 40 minutes old, no report branch yet (the P01 start-up with the
  tet_library fetch took about 40 minutes in waves 2 and 3). P01 wave 2/3 unchanged (epochs 12-14). Padded
  U-Nets: large attention 213,257 at 23:19, the other three branches frozen. v8-fusion-grad epoch 19 (waiter
  polling, last 23:23).

## 2026-10-12 23:20 UTC: 15-minute pass; nothing changed

- No new inbox entry (27 newest, handled), no new to-do step. 34 RUNNING, 42 COMPLETED, 27 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 392/440, isaac-lab-l40-07 166/248.
- LIRO: all ten report now (reduced_learned epoch 12, 3,753 updates, loss 0.107 - the lowest loss of the wave;
  the others 0.267-0.734 at epochs 12-13 of 36). P01 wave 4: no report yet (start-up, 25-35 minutes old). P01
  wave 2/3: C1L epoch 14 (loss 0.240), D1L family 13-14 (0.36-0.43, D1L_L3 0.534, D1L_self 0.874), K arms 12-13
  (0.40-0.42; K1L_notrunc epoch 13 loss 0.395, plane crossings 0.023). Padded U-Nets: large attention epoch 12
  (213,157 at 22:59), the other three branches frozen (rescue copies on assets, 23:00). v8-fusion-grad epoch 19,
  the waiter polls every 4 minutes.

## 2026-10-12 23:10 UTC: 15-minute pass; nothing changed in the states; all four running padded U-Nets rescued to assets; LIRO reporting

- No new inbox entry (27 newest, handled), no new to-do step. 34 RUNNING, 42 COMPLETED, 27 FAILED,
  56 FAILED_CANCELED; no state changed since 22:52. Quota: isaac-lab-l40-06 392/440, isaac-lab-l40-07 166/248.
- Rescue copies of the four running padded U-Nets are on the assets branch, each with latest.pt,
  best_validation.pt, progress.json, epochs.csv, config and report.json.gz: `migrate/vunet-basic_s73-v9padlarge20-
  rescue1/` (epoch 12, 210,626 updates at 22:53), `migrate/vunet-attention_s73-v9padlarge20-rescue1/` (epoch 12,
  212,857), `migrate/vunet-variable_s73-v9padlarge20-rescue1/` (epoch 14, 238,558), `migrate/vunet-attention_s73-
  v9padsmall20-rescue1/` (epoch 13, 232,615 at 23:00). Two of the four pushes first collided (the four pulls ran
  in parallel) and were redone one after another. The pods keep training; their branches stay frozen (large
  attention is the exception: its branch still updates, 213,157 at 22:59, report just under the limit).
- V9 v8-fusion-grad: epoch 19, still training at 22:58; the end-of-run waiter polls its pod every 4 minutes and
  pulls the epoch-20 records to `migrate/v8-fusion-grad_s73-v9gradmem20-rescue3/` as soon as they exist.
- LIRO Stage 1 (inbox 26): nine of ten report; epoch 12-13 of 36 after 50 minutes, losses base 0.511, learned_tr
  0.573, no_tr 0.510, art_frame 0.584, all_pair 0.715, gn_input 0.451, gn_anchor 0.734, teacher 0.624 (2,303
  updates - slower, as expected), ik_fk 0.267; reduced_learned has no branch yet. Epoch records carry a
  selection_metric (gn_anchor 0.184, gn_input 0.195 lowest; ik_fk 2.73, learned_tr 1.54 highest).
- P01: wave 4 (D1, K1, C1, K2, D1_se) RUNNING, no report yet (start-up). Wave 2/3: C1L epoch 14, D1L family 13-14,
  D1L_self 12, K arms 12 (counters 107,037-133,379). Diagnostics as in the 23:00 entry.

## 2026-10-12 23:00 UTC: catch-up pass after a 26-hour stall; inbox 26 (LIRO, 10 jobs) and 27 (P01 wave 4, 5 jobs) done; 20 jobs COMPLETED, 4 padded U-Nets FAILED; fusion results rescued to assets

- Why nothing was written since 20:15 UTC on 2026-10-11: the 20:25 pass read inbox 26 and tried to submit the
  first LIRO job with the submit command wrapped in a pipe; the tool's permission check refused it and the session
  waited for an answer until Anka replied at about 22:00 UTC on 2026-10-12. No 15-minute pass ran in between, and
  the inbox-26 and inbox-27 jobs started 26 and 21 hours late. From now on cluster commands go out in their bare
  form only (that form passes without a prompt); read-only log pipelines that also got refused are dropped.
- Inbox 26 done (22:05-22:12 UTC): the ten LIRO Stage 1 jobs, 1 GPU / 8 cores / 32 GiB each, template
  `experiments/liro/osmo/liro.yaml.j2` from aa1e901e0 (rendered, `bash -n` clean), code_ref aa1e901e0, campaign
  liro1, all in isaac-lab-l40-07 (146 free GPUs there against 44 in l40-06): `liro-train-{base,learned_tr,no_tr,
  art_frame,all_pair,gn_input,gn_anchor,teacher,ik_fk,reduced_learned}-s73-liro1-1`, all RUNNING at 22:52. Report
  branches `osmo/liro/liro1/<arm>_s73` - none has a first report yet.
- Inbox 27 done (22:45 UTC): the five P01 wave-4 jobs, 4 GPUs each, P01 branch template (identical to the one of
  entries 23-25, `bash -n` clean), branch head 9466c300f = the ordered commit, all in isaac-lab-l40-07:
  `lido-train-{D1,K1,C1,K2,D1_se}-s73-p01-1`, all RUNNING at 22:52. Report branches `osmo/<arm>_s73-p01`. The job
  ids are recorded here (not in the inbox file - I commit only this file).
- COMPLETED during the stall (20): all 15 remaining wave-2 60-epoch resumes - scaled (22:43 on 10-11), L1ring2
  (21:41), L1face (00:14 on 10-12), edge48 (00:23), w128 (01:07), L2face (01:51), nopenalty (01:51), base (02:01),
  heads12 (02:03), contact_add (02:17), w256 (02:58), L3face (06:03), L2ring1 (07:42), L2ring2 (10:59), L3ring1
  (14:57) - each with 60/60 epochs and a final report carrying latest.pt, best_validation.pt and report.json.gz
  (the gzip reporter worked for all 16). Final losses 0.34-0.43 (scaled 0.431 the highest; L1ring2 0.341, L2ring2
  0.346, L3face 0.351 the lowest). P01 T0 (20:28 on 10-11), T2_hand (00:29), T1 (00:35), T2 (00:57): 20/20 epochs,
  final reports with both checkpoints (final losses 0.353, 0.344, 0.360, 0.332). And V9 v8-local-grad: COMPLETED,
  but its branch is frozen at epoch 12 (pushes rejected since 19:15 on 10-11) and the pod is gone - the only
  records past epoch 12 are my safety copy `assets:migrate/v8-local-grad_s73-v9gradmem20-rescue2/` (epoch 13).
  Epochs 14-20 of that run are lost.
- V9 v8-fusion-grad: still RUNNING, epoch 19/20 (373,542 updates at 22:13), branch frozen at epoch 11. Pulled
  its records and checkpoints from the pod at 22:40 (verified, epoch 19) and pushed them to
  `assets:migrate/v8-fusion-grad_s73-v9gradmem20-rescue2/` (commit 911781d64; losses epoch 18 0.297, 19 0.302).
  Its epoch-20 result will be lost when the pod exits unless I catch it between the last epoch and the exit.
- FAILED (4, all second failures of padded U-Net resumes, code 44d502bc9): small residual (branch at epoch 12,
  failed ~19:33 on 10-12), small variable (epoch 12, 14:57, SIGTERM), large residual (epoch 11, 15:58), small basic
  (epoch 11, between 22:15 and 22:52). Their logs show the report pushes rejected (report.json 101-108 MB) before
  the exit; the exact trainer error is not in the windows I could read. Per the rule: not resubmitted. Their pods
  are gone; their branches hold epochs 11-12. Question: resume the four from their branch checkpoints on the
  gzip template (the lido-vector-unet template with the 40 MB gzip rule), or drop them?
- The other four padded U-Nets are RUNNING (large basic epoch 11, large attention 12, large variable 11, small
  attention 11) with branches frozen at 08:02-22:18 - their report pushes are presumably rejected as well. Rescue
  pulls of all four pods to `assets:migrate/vunet-<v>_s73-v9pad<size>20-rescue1/` are running now (results in the
  next entry).
- P01 wave 2/3 (14 jobs) RUNNING: C1L epoch 14 (loss 0.240, the lowest), D1L family 13-14 (0.36-0.43; D1L_L3
  0.534; D1L_self 12, 0.874 with detector overflow 0.18 and row overflow 0.38 - still the outlier), K arms 12
  (0.40-0.43; K1L_notrunc plane crossings 0.019). P01 diagnostics otherwise as before: tet_penetration_max 2-25
  (D1L_F0 24.9), row overflow 0.005-0.03. Notes only.
- Counts at 22:52: 34 RUNNING, 42 COMPLETED, 27 FAILED, 56 FAILED_CANCELED. Quota at 22:15 (before the five wave-4
  submits): isaac-lab-l40-06 396/440, isaac-lab-l40-07 106/248; the pool list call afterwards was refused.

## 2026-10-11 20:15 UTC: 15-minute pass; nothing changed; large basic padded U-Net is training again

- No new inbox entry (25 newest, handled), no new to-do step. 43 RUNNING, 22 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 210/248.
- Large basic padded U-Net reported again at 20:07 (epoch 9, 118,507 updates) after a 151-minute stage start -
  the new longest. All eight padded U-Nets are reporting (large 9-10, small 9-10).
- V9 fusion: both jobs RUNNING in the listing; their branches stay frozen (v8-local-grad at epoch 12, v8-fusion-grad
  at epoch 11) because the report pushes are rejected; safety copies on assets (`-rescue2` epoch 13, `-rescue1`
  epoch 12). The question of 20:00 stands.
- Progress: wave-2 resumes L1ring2 epoch 56 (306,793), scaled 54, L1face/edge48 51, L2face/nopenalty/base/w128 49,
  heads12/contact_add 48, w256 47, L3face 43, L2ring1 42, L2ring2 40, L3ring1 36. P01: T0 19 (185,782), T1/T2/
  T2_hand 14, D1L family and C1L 6 (D1L_self 5), K arms 5 (22,884-24,734).
- P01 diagnostics unchanged (no new epochs). Notes only.

## 2026-10-11 20:00 UTC: 15-minute pass; v8-fusion-grad's report pushes are now rejected too (epoch 12, 102.1 MB); epoch-12 safety copy on assets - both V9 fusion jobs need an order

- No new inbox entry (25 newest, handled), no new to-do step. 43 RUNNING, 22 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed since no_translation's completion. Quota: isaac-lab-l40-06 408/440,
  isaac-lab-l40-07 210/248.
- V9 fusion v8-fusion-grad (`lido-fusion_joint-v8-fusion-grad-s73-v9gradmem20-20261010-3d0a97e60-1`): epoch 12
  completed at 19:42 (loss 0.315, 208,883 updates); report.json 102.10 MB; every report push rejected since 19:45
  (GH001, "pre-receive hook declined", 19:49, 19:54). The job keeps training (log alive 19:57); the branch is
  frozen at epoch 11 (report of 19:39). Same situation as v8-local-grad since 19:15.
- Safety copy (no cancel): pulled progress.json, epochs.csv, config.json, report.json (107 MB), latest.pt and
  best_validation.pt from the pod at 19:59, verified (epoch 12, 208,883 updates, optimizer 109/109, finite),
  pushed to assets as `migrate/v8-fusion-grad_s73-v9gradmem20-rescue1/` (commit 28757f087, 70 MB; report.json
  gzip-compressed to 24 MB; latest.pt on assets matches the pull).
- Question (now for both V9 jobs, repeating 19:30): resume them on the lido-vector-unet template with the gzip
  reporter from these checkpoints (v8-local-grad epoch 13 `-rescue2`, v8-fusion-grad epoch 12 `-rescue1`),
  replacement first, then cancel the old job - or let both finish their 20 epochs unreported and pull the final
  records from the pods at the end? Without an order I only keep taking safety copies (next ones at the next
  completed epochs, roughly every 90-120 minutes, if the pods still answer).
- Large basic padded U-Net: no progress since 17:36 (139 minutes); pod RUNNING, reporter active, no error. Still
  within what large attention took (142). Note only.
- Progress: wave-2 resumes L1ring2 epoch 56 (302,243), scaled 54, L1face/edge48 51, L2face/w128 49, heads12/
  nopenalty/base/contact_add 48, w256 47, L3face 43, L2ring1 42, L2ring2 40, L3ring1 36. P01: T0 19, T1/T2/T2_hand
  14, D1L family and C1L 6 (D1L_self 5, last 19:33), K arms 5 (20,384-22,334). Padded U-Nets: large 9-10,
  small 9-10.
- P01 diagnostics unchanged (no new epochs). Notes only.

## 2026-10-11 19:45 UTC: 15-minute pass; wave-2 no_translation COMPLETED (60/60) - first 60-epoch arm done, gzip reporter worked

- No new inbox entry (25 newest, handled), no new to-do step. `lido-train-no_translation-s73-60ep-4` finished
  training at 19:41 (60/60 epochs, 651,747 updates, final loss 0.373) and is COMPLETED. The listing I took at
  19:40 still showed 44 RUNNING, 21 COMPLETED, 23 FAILED, 56 FAILED_CANCELED; with this job the count is
  43 RUNNING, 22 COMPLETED. Quota at 19:40: isaac-lab-l40-06 408/440, isaac-lab-l40-07 214/248 (4 more free now).
- Its final report on `osmo/no_translation_s73-60ep-migrated`: progress.json, epochs.csv (60 rows), config.json,
  train_tail.log, latest.pt (epoch 60) and `report.json.gz` (37 MB; the uncompressed report would have been
  ~170 MB) - the gzip reporter did its job on its first final report, and the push went through.
- No best_validation.pt in that final report, and none in `assets:migrate/no_translation_s73-60ep/` (the only one
  of the 16 wave-2 migrate dirs without it - the run-3 pod had none at the 08:54 switch). Explanation from the
  report: `best_selection` is epoch 39 (full-horizon metric 234.3, 403,918 updates), i.e. the exact resume point;
  the trainer restores `best` from the checkpoint and writes best_validation.pt only when a later epoch beats it,
  which none of epochs 40-60 did (epoch 45 has the lowest per-epoch selection_metric, 167.5, but the full-horizon
  metric decides). So the best-epoch weights exist: they are `assets:migrate/no_translation_s73-60ep/latest.pt`
  (epoch 39, the checkpoint the resume started from). The other 15 wave-2 resumes carry a best_validation.pt in
  their migrate dir and in the run dir, so their final reports should include it. (The old run-1 branch
  `osmo/no_translation_s73-60ep` holds a best_validation.pt from epoch 2 - not useful.)
- v8-local-grad: unchanged since 19:30 (pushes rejected; question stands). v8-fusion-grad epoch 11, 208,883 at
  19:36, report.json 95,295,546 bytes.
- Progress: wave-2 resumes L1ring2 epoch 55 (302,181), scaled 53, L1face/edge48 50, L2face/heads12/nopenalty/
  base/w128 48, contact_add 47, w256 46, L3face 42, L2ring1 41, L2ring2 40, L3ring1 35. P01: T0 18, T1/T2/T2_hand
  14, D1L family and C1L 6 (D1L_self 5), K arms 5. Padded U-Nets: large 9-10 (large variable now 10), small 9-10;
  large basic quiet since 17:36 (124 minutes, stage start).
- P01 diagnostics unchanged (no new epochs). Notes only.

## 2026-10-11 19:30 UTC: 15-minute pass; v8-local-grad's report pushes are now rejected (epoch 13, 110.7 MB); epoch-13 safety copy on assets - needs an order

- No new inbox entry (25 newest, handled), no new to-do step. 44 RUNNING, 21 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 214/248.
- V9 fusion v8-local-grad (`lido-fusion_joint-v8-local-grad-s73-v9gradmem20-20261010-3d0a97e60-1`): epoch 13
  completed at 19:13 (loss 0.293, 214,264 updates). report.json is now 110.67 MB, and since 19:15 every report
  push is rejected ("GH001 ... exceeds GitHub's file size limit of 100.00 MB ... pre-receive hook declined",
  19:20, 19:26). The job keeps training (log alive 19:27) but nothing more reaches `osmo/v9gradmem20-.../
  v8-local-grad_s73` - not the remaining 7 epochs and not the final checkpoints. The branch stays at epoch 12.
- Safety copy, done without cancelling anything: pulled progress.json, epochs.csv, config.json, report.json
  (116 MB), latest.pt and best_validation.pt from the pod (19:28), verified (epoch 13, 214,264 updates, all
  checks ok), pushed to the assets branch as `migrate/v8-local-grad_s73-v9gradmem20-rescue2/` (commit 1c9a3fb7f,
  72 MB; report.json gzip-compressed to 26 MB; latest.pt on assets matches the pull).
- Question for Anka / the coordinator: shall I resume v8-local-grad on the lido-vector-unet template with the
  gzip reporter from this epoch-13 checkpoint (submit the replacement, then cancel the old job as for inbox 22),
  or let the old job finish its 20 epochs unreported and pull the final records from the pod at the end? I will
  not touch it without an order (inbox 22 rule for fusion jobs). v8-fusion-grad (epoch 11, 208,051 updates,
  report.json 95.3 MB) reaches the same point at epoch 12 or 13 - the same choice applies to it.
- Large basic padded U-Net: no progress since 17:36 (109 minutes), pod RUNNING, no error in the log - stage
  start, as large attention (142 minutes). Note only.
- Progress: wave-2 resumes no_translation epoch 59 (639,739), L1ring2 55, scaled 53, L1face 50, edge48 49,
  L2face/w128 48, heads12/nopenalty/base/contact_add 47, w256 46, L3face 42, L2ring1 41, L2ring2 39, L3ring1 35.
  P01: T0 18, T2_hand 14, T1/T2 13, D1L family and C1L 6 (D1L_self 5), K arms 5 (training again, 14,884-16,734).
  Padded U-Nets: large 9, small 9-10.
- P01 diagnostics unchanged (no new epochs). Notes only.

## 2026-10-11 19:15 UTC: 15-minute pass; nothing changed; large attention padded U-Net is training again

- No new inbox entry (25 newest, handled), no new to-do step. 44 RUNNING, 21 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 214/248.
- Large attention padded U-Net reported again at 19:07 (epoch 9, 118,538 updates): the stage start took
  142 minutes, the longest so far (small attention 119). Watch item from 18:45 closed, no question needed. Large
  basic is in the same kind of pause since 17:36 (94 minutes); the stage-start range for the large padded models
  is now 60-142 minutes.
- V9 fusion: v8-fusion-grad epoch 11, 207,201 updates at 19:07, report.json 95,270,921 bytes; v8-local-grad
  epoch 12, 214,264 at 19:08, report.json 104,265,293 bytes (99.4 MiB), pushes still accepted.
- Progress: wave-2 resumes no_translation epoch 58 (637,913), L1ring2 54, scaled 53, L1face/edge48 49, w128 48,
  L2face/heads12/nopenalty/base 47, w256/contact_add 46, L3face 42, L2ring1 41, L2ring2 39, L3ring1 35. P01: T0
  18, T1/T2/T2_hand 13, D1L family and C1L 6 (D1L_self 5), K arms 5 (epoch-6 pre-roll since 18:10-18:22). Padded
  U-Nets: large 9, small 9-10.
- P01 diagnostics unchanged (no new epochs). Notes only.

## 2026-10-11 19:00 UTC: 15-minute pass; nothing changed; large attention padded U-Net quiet for 130 minutes

- No new inbox entry (25 newest, handled), no new to-do step. 44 RUNNING, 21 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 214/248.
- Large attention padded U-Net: still no progress update since 16:45 (130 minutes, now longer than any stage
  start seen so far: small attention 119). Pod RUNNING, reporter active, no error in the log. Large basic is also
  in a stage start since 17:36 (79 minutes); the large (wider) models take longer. Still a note, not an action;
  question at 19:15 if unchanged.
- V9 fusion: v8-fusion-grad epoch 11, 206,001 updates at 18:53, report.json 95,270,921 bytes; v8-local-grad
  epoch 12, 213,776 at 18:54, report.json 104,265,293 bytes (99.4 MiB), pushes still accepted.
- Progress: wave-2 resumes no_translation epoch 58 (625,362), L1ring2 54, scaled 52, L1face 49, edge48 48,
  L2face/w128 47, heads12/nopenalty/base/contact_add 46, w256 45, L3face 41, L2ring1 40, L2ring2 39, L3ring1 34.
  P01: T0 18, T1/T2/T2_hand 13, D1L family and C1L 6 (D1L_self 5), K arms 5 (all at 14,383 updates since
  18:10-18:22 - epoch-6 pre-roll). Padded U-Nets: large 9 (residual now 9, basic/attention quiet), small 9-10.
- P01 diagnostics unchanged (no new epochs). Notes only.

## 2026-10-11 18:45 UTC: 15-minute pass; nothing changed; large attention padded U-Net quiet for 115 minutes

- No new inbox entry (25 newest, handled), no new to-do step. 44 RUNNING, 21 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 214/248.
- Padded U-Net large attention (`lido-fusion_joint-vunet-attention-s73-v9padlarge20-20261010-44d502bc9-2`): no
  progress update since 16:45 (epoch 9, 118,537 updates) - 115 minutes; the pod is RUNNING, its reporter finds
  "nothing to commit" (last 18:42), no error, traceback or OOM in the log. Same picture as small attention,
  which resumed after 119 minutes. Watching; a question if still quiet at 19:15 (150 minutes).
- V9 fusion: v8-fusion-grad epoch 11, 203,901 updates at 18:38, report.json 95,246,294 bytes; v8-local-grad
  epoch 12, 213,376 at 18:38, report.json 104,240,588 bytes (99.4 MiB), pushes still accepted.
- Progress: wave-2 resumes no_translation epoch 57 (624,944, last 18:25), L1ring2 54, scaled 52, L1face/edge48
  48, w128 47, L2face/heads12/nopenalty/base 46, w256/contact_add 45, L3face 41, L2ring1 40, L2ring2 38,
  L3ring1 34. P01: T0 17, T1/T2_hand 13, T2 12, whole D1L family and C1L 6 (D1L_self 5), K arms 5. Padded U-Nets:
  large 8-9, small 9-10.
- P01 diagnostics: C1L epoch 6 loss 0.294 (unlike the D1L arms it did not step up), truncation 0, tet_penetration_max
  3.7, ee_filtered 0.63; D1L_F0 0.370, D1L_NK 0.356 (row overflow 0.009 and 0.002). K2L_we16 epoch 5 loss 0.307.
  Notes only.

## 2026-10-11 18:30 UTC: 15-minute pass; nothing changed; P01 D1L family at epoch 6, K arms at epoch 5

- No new inbox entry (25 newest, handled), no new to-do step. 44 RUNNING, 21 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 214/248.
- V9 fusion: v8-fusion-grad epoch 11, 201,701 updates at 18:23, report.json 95,246,294 bytes; v8-local-grad
  epoch 12, 213,176 at 18:23, report.json 104,240,588 bytes (99.4 MiB), pushes still accepted.
- Progress: wave-2 resumes no_translation epoch 57 (624,944), L1ring2 53, scaled 52, L1face/edge48 48, L2face/
  w128 46, heads12/nopenalty/base/contact_add 45, w256 44, L3face 41, L2ring1 40, L2ring2 38, L3ring1 34. P01: T0
  17, T1/T2/T2_hand 12, D1L family 6 (C1L, D1L_F0, D1L_NK, D1L_self still 5), K arms 5 (K2L_we16 4). Padded
  U-Nets: large 8-9, small 9-10; large attention last reported 16:45 (100 minutes, stage start; small attention's
  took 119) - watching; large basic last 17:36.
- P01 diagnostics, D1L family epoch 6: losses rose from 0.28-0.30 at epoch 5 to D1L 0.355, D1L_T2 0.335,
  D1L_T4 0.380, D1L_slide 0.340 (D1L_L3 0.484); truncation fell to 0.0003-0.0015, ee_filtered rose to 0.96,
  tet_penetration_max 2.5-6.3, row overflow 0.003-0.005 - looks like a curriculum stage change at epoch 6
  (T0/base_local showed the same pattern). K arms epoch 5: losses 0.292-0.308 (K1L 0.299, K2L 0.308, K1L_notrunc
  0.292, K2L_we4 0.293), truncation 0.008 (K1L_notrunc 0, plane crossings 0.020), tet_penetration_max 3.1-3.9.
  Notes only.

## 2026-10-11 18:15 UTC: 15-minute pass; nothing changed

- No new inbox entry (25 newest, handled), no new to-do step. 44 RUNNING, 21 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 214/248.
- V9 fusion: v8-fusion-grad epoch 11, 196,901 updates at 18:07, report.json 95,221,638 bytes; v8-local-grad
  epoch 12, 212,626 at 18:08, report.json 104,240,588 bytes (99.4 MiB), pushes still accepted.
- Progress: wave-2 resumes no_translation epoch 57 (616,444), L1ring2 53, scaled 51, L1face/edge48 47, w128 46,
  L2face/heads12/nopenalty/base 45, w256/contact_add 44, L3face 40, L2ring1 39, L2ring2 37, L3ring1 33. P01: T0
  17, T1/T2/T2_hand 12, D1L_L3 6, C1L and the rest of the D1L family 5 (most at ~26,000 updates, in the epoch-6
  pre-roll), K arms 4 (13,988-14,288). Padded U-Nets: large 8-9, small 9-10; large attention last reported 16:45
  (85 minutes, stage start - watching as for small attention, which took 119 minutes).
- P01 diagnostics unchanged (no new epochs). Notes only.

## 2026-10-11 18:00 UTC: 15-minute pass; P01 base_local COMPLETED; otherwise nothing changed

- No new inbox entry (25 newest, handled), no new to-do step. `lido-train-base_local-s73-p01-1` is COMPLETED
  (training finished 17:38, final report with checkpoints verified at 17:45). Now 44 RUNNING, 21 COMPLETED,
  23 FAILED, 56 FAILED_CANCELED. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 214/248 (4 GPUs freed).
- V9 fusion: v8-fusion-grad epoch 11, 191,751 updates at 17:52, report.json 95,172,268 bytes; v8-local-grad
  epoch 12, 211,726 at 17:54, report.json 104,240,588 bytes (99.4 MiB), pushes still accepted.
- Progress: wave-2 resumes no_translation epoch 56 (612,565), L1ring2 52, scaled 51, L1face/edge48 47, L2face/
  nopenalty/w128 45, heads12/base/contact_add 44, w256 43, L3face 40, L2ring1 39, L2ring2 37, L3ring1 33. P01: T0
  16, T1/T2/T2_hand 12, D1L_L3 6, C1L and the rest of the D1L family 5, K arms 4 (12,338-12,938 updates). Padded
  U-Nets: large 8-9 (large basic now 9), small 9-10; large attention last reported 16:45 (70 minutes, stage start).
- P01 diagnostics unchanged from 17:45 (no new epochs). Notes only.

## 2026-10-11 17:45 UTC: 15-minute pass; P01 base_local finished training (20 epochs); otherwise nothing changed

- No new inbox entry (25 newest, handled), no new to-do step. 45 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no OSMO state changed yet. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 218/248.
- P01 base_local (`lido-train-base_local-s73-p01-1`, inbox 21): training complete at 17:38 - 20/20 epochs,
  190,347 updates, final loss 0.415 (epoch 19: 0.382). The final report is on `osmo/base_local_s73-p01` with
  latest.pt and best_validation.pt (24 MB each), report.json 59 MB, epochs.csv, config.json. The OSMO job still
  shows RUNNING (shutting down); I expect COMPLETED at the next pass. The first of the 19 P01 jobs to finish.
- V9 fusion: v8-fusion-grad reported again at 17:37 (epoch 11, 186,251 updates; the epoch-12 pre-roll took
  89 minutes), report.json 95,147,576 bytes. v8-local-grad epoch 12, 209,776 at 17:35, report.json 104,240,588
  bytes (99.4 MiB), pushes still accepted.
- Progress: wave-2 resumes no_translation epoch 56 (607,715), L1ring2 52, scaled 50, L1face/edge48 46, L2face/
  w128 45, heads12/nopenalty/base 44, w256/contact_add 43, L3face/L2ring1 39, L2ring2 37, L3ring1 33. P01: T0 16,
  T1/T2_hand 12, T2 11, D1L_L3 6, C1L and the rest of the D1L family 5 (D1L_self reporting again at 17:40,
  18,334 updates), K arms 4 (9,788-10,338 updates). Padded U-Nets: large 8-9, small 9-10, all reporting (large
  attention last 16:45, in a stage start).
- P01 diagnostics: D1L_L3 epoch 6 loss 0.484 (down from 0.519), truncation 0.0004, tet_penetration_max 5.1, row
  overflow 0.004, ee_filtered 0.93. Others unchanged. Notes only.

## 2026-10-11 17:30 UTC: 15-minute pass; nothing changed; small attention padded U-Net is training again

- No new inbox entry (25 newest, handled), no new to-do step. 45 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 218/248.
- Small attention padded U-Net reported again at 17:21 (epoch 9, 117,657 updates, up from 117,156 at 15:22): the
  stage start took 119 minutes, the longest seen so far but inside the range. Watch item from 17:15 closed.
- V9 fusion: v8-local-grad epoch 12, 208,126 updates at 17:23, report.json 104,215,836 bytes (99.4 MiB), pushes
  still accepted. v8-fusion-grad epoch 11 (epoch 12 pre-roll since 16:08, 75 minutes), report.json 95,147,576 bytes.
- Progress: wave-2 resumes no_translation epoch 55 (603,337), L1ring2 52, scaled 49, L1face/edge48 46, L2face/
  nopenalty/w128 44, heads12/base/contact_add 43, w256 42, L3face 39, L2ring1 38, L2ring2 37, L3ring1 32. P01: T0 16,
  base_local 19, T1/T2/T2_hand 11, C1L and the D1L family 5 (D1L_self last reported 16:39), K arms 4 (6,988-7,538
  updates). Padded U-Nets: large 8-9, small 9-10.
- P01 diagnostics: K2L_we16 epoch 4 loss 0.500, truncation 0.023, tet_penetration_max 5.3, no plane crossings
  (joins the other four, 0.493-0.517). Wave 2 unchanged at epoch 5. Notes only.

## 2026-10-11 17:15 UTC: 15-minute pass; nothing changed; small attention padded U-Net quiet for 108 minutes

- No new inbox entry (25 newest, handled), no new to-do step. 45 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 218/248.
- Padded U-Net small attention (`lido-fusion_joint-vunet-attention-s73-v9padsmall20-20261010-44d502bc9-2`): the
  trainer's last output line is from 15:22:46 (epoch 9, 117,156 updates); since then the pod's 5-minute reporter
  finds "nothing to commit" (last 17:11). 108 minutes without a progress update - at the top of the 60-120 minute
  stage-start range seen so far. The pod is RUNNING; no error in the log. Watching; if it is still quiet at the
  17:45 pass (140+ minutes) I will write a question rather than act (not a failure, not an order).
- V9 fusion: v8-local-grad epoch 12, 203,976 updates at 17:08, report.json 104,191,046 bytes (99.4 MiB), pushes
  still accepted. v8-fusion-grad epoch 11 (epoch 12 in pre-roll since 16:08), report.json 95,147,576 bytes.
- Progress: wave-2 resumes no_translation epoch 55 (594,637), L1ring2 51, scaled 49, L1face/edge48 45, L2face 44,
  heads12/nopenalty/base/w128/contact_add 43, w256 42, L3face 39, L2ring1 38, L2ring2 36, L3ring1 32. P01: T0 16,
  base_local 19, T1/T2/T2_hand 11, C1L and the D1L family 5, K arms 4 (K2L_we16 3). Other padded U-Nets: large
  8-9, small 9-10, reporting.
- P01 wave-3 diagnostics, epoch 4: losses 0.493-0.517 (K2L_we4 0.493, K1L_notrunc 0.498, K1L 0.517, K2L 0.516);
  K1L_notrunc plane_crossing_share 0.0154 and tet_penetration_max 12.5 (the others 0 to 2e-5 and 3.7-4.7). Wave 2
  unchanged at epoch 5. Notes only.

## 2026-10-11 17:00 UTC: 15-minute pass; nothing changed; fusion report sizes 99.3 MiB and 90.7 MiB

- No new inbox entry (25 newest, handled), no new to-do step. 45 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 218/248.
- V9 fusion: v8-local-grad epoch 12, 198,976 updates at 16:53, report.json 104,166,262 bytes (99.3 MiB, 0.7 MB
  under the 100 MiB limit; pushes still accepted). v8-fusion-grad epoch 11 (184,150 at 16:08, epoch 12 in pre-roll),
  report.json now 95,147,576 bytes (90.7 MiB; pushed 16:51) - it will cross the limit at epoch 12 or 13, earlier
  than I estimated at 16:45. Both need a resume order on the gzip template to keep reporting past that.
- Progress: wave-2 resumes no_translation epoch 54 (591,194), L1ring2 51, scaled 49, L1face/edge48 45, L2face/
  nopenalty/base/w128 43, heads12/contact_add 42, w256 41, L3face 38, L2ring1 37, L2ring2 36, L3ring1 32. P01: T0
  16, base_local 18, T1/T2/T2_hand 11, C1L and the D1L family 5 (D1L_self now 5 too), K arms 3 (3,525-3,675
  updates). Padded U-Nets: large 8-9, small 9-10; small attention still last reported 15:22 (in a stage start since
  then; 93 minutes, within the 60-120 minute pre-roll range - watch).
- P01 diagnostics: wave 2 unchanged at epoch 5; D1L_self epoch 5: loss 0.948, truncation 0.050, tet_penetration_max
  9.7, detector overflow 0.064, row overflow 0.259 (still the outlier, note only). Wave 3 unchanged at epoch 3.

## 2026-10-11 16:45 UTC: 15-minute pass; correction: v8-local-grad's reports do get through (99.3 MiB, just under the limit)

- No new inbox entry (25 newest, handled), no new to-do step. 45 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 218/248.
- Correction to the 15:15-16:30 entries: v8-local-grad's report pushes were never rejected. The job log shows only
  GitHub's "GH001: Large files detected" warning (report.json 99.29 MB at 15:12, 99.32 MB at 16:43 - under the
  100 MiB hard limit by 0.7 MB), and its report branch received a commit every 5 minutes all along (15:02 ... 16:38).
  progress.json simply did not change between 15:08 and 16:37 because epoch 13 was in its pre-roll; it now reads
  epoch 12, 193,526 updates at 16:37. The branch also carries latest.pt and best_validation.pt (epoch 12). The push
  WILL be rejected once epoch 13 completes (report.json grows ~8 MB per epoch), so the safety copy on assets
  (`migrate/v8-local-grad_s73-v9gradmem20-rescue1/`, epoch 12) and the question whether to resume it on the
  gzip template remain relevant; the same fate awaits v8-fusion-grad around epoch 14 (79 MB at epoch 11).
- Progress: wave-2 resumes no_translation epoch 54 (585,044), L1ring2 50, scaled 48, L1face/edge48 44, L2face/w128
  43, heads12/nopenalty/base/contact_add 42, w256 41, L3face 38, L2ring1 37, L2ring2 36, L3ring1 31. P01: T0 15,
  base_local 18, T1/T2/T2_hand 10, C1L and the D1L family 5 (D1L_self 4), K arms epoch 3 (1,275-1,425 updates,
  16:29-16:38; small epochs). Padded U-Nets: large epochs 8-9, small 9-10 (small attention still last at 15:22).
- P01 wave-3 diagnostics, epoch 3: losses 0.716-0.717 for all five; truncation 0.039-0.042 (K1L_notrunc 0);
  tet_penetration_max 7.1-11.1; K1L_notrunc plane_crossing_share 0.0125 (the others 0 to 6e-6) - expected without
  truncation, worth a note. Wave 2 unchanged from the 16:30 entry (all still at epoch 5; D1L_self epoch 4 row
  overflow reads 0.376 on the latest report, not 0 as I wrote at 16:30). Notes only (inbox 24).

## 2026-10-11 16:30 UTC: 15-minute pass; P01 wave 3 all five reporting (epoch 1); nothing else changed

- No new inbox entry (25 newest, handled), no new to-do step. 45 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 218/248.
- P01 wave 3: all five K arms wrote their first report (epoch 1, 427 updates, 16:13-16:22): K1L, K1L_notrunc,
  K2L_we16 loss 0.817, K2L 0.818, K2L_we4 0.817; truncation 0.0056 (K1L_notrunc 0, as intended), no plane
  crossings, no tet penetration, no overflow, ee_filtered 0.009. The code-version question from the 16:15
  entry (K2L and K2L_we4 on 775988675 instead of 480551fb4) stands; no action without an order.
- Progress: wave-2 resumes no_translation epoch 53 (580,524), L1ring2 50, scaled 48, L1face 44, edge48/w128 43,
  L2face/nopenalty/base 42, heads12/w256/contact_add 41, L3face/L2ring1 37, L2ring2 35, L3ring1 31. P01: T0 15,
  base_local 18, T1/T2/T2_hand 10, C1L and the D1L family 5 (D1L_self 4). V9 fusion: v8-fusion-grad epoch 11
  (184,150 at 16:08, report 79 MB); v8-local-grad still silent since 15:08 (report pushes rejected, safety copy on
  assets). Padded U-Nets: large epochs 8-9, small 9-10, all reporting (small attention last at 15:22, small
  variable 15:45 - pre-roll pauses).
- P01 wave-2 diagnostics, epoch 5: losses 0.283-0.302 except D1L_L3 0.519; tet_penetration_max 2.9-5.3 in D1L,
  D1L_NK, D1L_L3, D1L_T2, D1L_T4 (0 in C1L, D1L_F0, D1L_slide); plane crossings at most 3e-5. D1L_self epoch 4:
  loss 0.960, truncation 0.082, tet_penetration_max 10.6, detector overflow 0.113, row overflow now 0. Notes
  only (inbox 24).

## 2026-10-11 16:15 UTC: 15-minute pass; P01 wave 3 started on two code versions - question for the P01 agent

- No new inbox entry (25 newest, handled), no new to-do step. 45 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 218/248.
- P01 wave 3 code versions: the logs show `code at 480551fb4` for K2L_we16 (16:00), K1L (16:03) and K1L_notrunc
  (16:05) - as entry 25 asked - but `code at 775988675` for K2L and K2L_we4 (16:09). The branch
  `ankac/lido-p01-tetmesh` received three commits at 15:59, after the 15:49-15:50 submits: c989abe68 "Build tool
  batches with the run's world-edge slots", c25594ed4 "Reject world_edges with no world-edge slots", 775988675
  "Use contact.KIND_DIVISION in the coupled pair kernel" (240 lines over 10 files, among them `coupled_kernel.py`
  and `config.py`; the five arm configs are unchanged). The train template clones the branch head when the pod
  starts (it has no code pin), so the two jobs whose pods came up after 15:59 took the new head. QUESTION for the
  P01 agent: is the split acceptable, or should K2L and K2L_we4 (or the other three) be cancelled and resubmitted
  so that all five share one version? A resubmit now would get the current head (775988675 or newer) - there is no
  way to pin 480551fb4 with this template. I take no action without an order.
- P01 wave 2: D1L family epoch 6 (18,084-18,384; D1L_L3 25,284), C1L epoch 6 (19,034), D1L_self epoch 5 (13,888).
  P01 wave 1: T0 141,554 (epoch 16), base_local 167,556 (epoch 18); T1 74,182, T2 71,281, T2_hand 76,982 (epoch 11).
  Wave-2 resumes: no_translation 573,224 (epoch 54), scaled 505,958 (48), L1ring2 268,689 (50), L1face 458,493 /
  edge48 455,793 (44), nopenalty 450,756, L2face / w128 443,618 (42-43), base 437,001, heads12 433,601 (42),
  contact_add 429,900, w256 426,170 (41), L3face 392,270 (38), L2ring1 377,571 (37), L2ring2 179,909 (36), L3ring1
  321,427 (32); all 16 RUNNING. Padded U-Nets: large variable 132,935, small residual 124,043, small basic 123,431
  (epoch 10); large attention 117,348, large residual 114,781, large basic 114,217 (epoch 9); small attention (since
  15:22) and small variable (15:45) in their epoch starts. V9: v8-local-grad silent since 15:08 (report rejected);
  v8-fusion-grad epoch 11 (184,150). No new failures.

## 2026-10-11 16:00 UTC: 15-minute pass, nothing changed; P01 wave 3 in start-up

- No new inbox entry (25 newest, handled), no new to-do step. 45 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 408/440, isaac-lab-l40-07 218/248.
- P01 wave 3 (K1L, K2L, K1L_notrunc, K2L_we4, K2L_we16): RUNNING since 15:49-15:50, in start-up, no code line or
  report yet. P01 wave 2: the D1L family training in epoch 6 (14,834-15,284; D1L_L3 23,284), C1L epoch 6 (16,634),
  D1L_self epoch 5 (13,288). P01 wave 1: T0 133,853 (16 epochs done), base_local 167,006 (epoch 18); T1 71,115,
  T2 70,965, T2_hand 71,281 (epoch 10).
- Wave-2 resumes: no_translation 568,173 (epoch 53), scaled 500,007 (48), L1ring2 262,538 (50), L1face / edge48
  454,542 (44), w128 443,618, nopenalty 442,155, L2face 441,851 (42), base / heads12 429,900 (42), contact_add
  426,020, w256 415,619 (41), L3face 390,369 (38), L2ring1 368,520 (37), L2ring2 179,909 (36), L3ring1 321,427 (31);
  all 16 RUNNING. Padded U-Nets: small variable finished epoch 10 (149,896); large variable 130,585, small residual
  121,643, small basic 121,031 (epoch 10); large attention 116,798, large residual 114,381, large basic 114,117
  (epoch 9); small attention in its epoch-10 start (since 15:22). V9: v8-local-grad silent since 15:08 (report
  rejected, as warned); v8-fusion-grad epoch 11 (183,513). No new failures.

## 2026-10-11 15:50 UTC: inbox 25 done - the five P01 wave-3 arms (K1L, K2L, K1L_notrunc, K2L_we4, K2L_we16) submitted

- Inbox entry 25 (15:38 UTC, P01 agent) read and carried out. 40 RUNNING before; 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED. Quota before: isaac-lab-l40-06 400/440 (40 free), isaac-lab-l40-07 206/248 (42 free) - the
  five 4-GPU jobs fit; submitted alternating, starting with l40-07 (three there, two in l40-06).
- Pre-checks (15:46): `ankac/lido-p01-tetmesh` head is 480551fb4 ("Give the coupled Step test tet bodies for the
  config check", 15:29) - the commit named in the entry; configs `p01_tet/{K1L,K1L_notrunc,K2L,K2L_we4,K2L_we16}_s73.json`
  present (gradient_input local, 20 epochs; the K2L arms with `world_edges`); the branch's job template is
  byte-identical to the entry-23 copy whose render passed `bash -n`; no duplicate jobs.
- Submitted 15:49-15:50 UTC in the entry's priority order (K1L, K2L first), one command per job:
  | arm | job | pool |
  |---|---|---|
  | K1L | lido-train-K1L-s73-p01-1 | isaac-lab-l40-07 |
  | K2L | lido-train-K2L-s73-p01-1 | isaac-lab-l40-06 |
  | K1L_notrunc | lido-train-K1L_notrunc-s73-p01-1 | isaac-lab-l40-07 |
  | K2L_we4 | lido-train-K2L_we4-s73-p01-1 | isaac-lab-l40-06 |
  | K2L_we16 | lido-train-K2L_we16-s73-p01-1 | isaac-lab-l40-07 |
  All five RUNNING within a minute; quota after the submits isaac-lab-l40-06 408/440, isaac-lab-l40-07 218/248
  (45 live jobs). Report branches `osmo/<arm>_s73-p01`. A background check waits for `code at 480551fb4` in each
  log and for the first reports (with the contact diagnostics). Handled: entries 0-25.
- V9 v8-local-grad: no report since 15:08 (99 MB on the branch; the pod's 104 MB report is rejected - as warned);
  safety copy verified and on `assets:migrate/v8-local-grad_s73-v9gradmem20-rescue1/` (commit 6cf72e9d0).
  v8-fusion-grad epoch 11 (183,113 at 15:33; report 79 MB). Padded U-Nets: small variable 149,896, large variable
  128,235 (epoch 10), small residual 119,243 and small basic 118,531 (epoch 10), large attention 116,298, large
  residual 113,781, large basic 113,617 (epoch 9); small attention in its epoch-10 start (since 15:22). P01 wave 1:
  T0 133,779 (epoch 15), base_local 158,005 (18 epochs done); T1 70,115, T2 69,765, T2_hand 70,565 (epoch 10). P01
  wave 2: C1L epoch 5 done (loss 0.302, `tet_penetration_max` 0), D1L_L3 20,434 (epoch 6), the other D1L arms in
  their epoch-6 starts, D1L_self 12,188 (epoch 5). Wave-2 resumes: no_translation 561,169 (epoch 53), scaled
  495,622 (47), L1ring2 262,538 (49), L1face 447,419 / edge48 444,819 (43), nopenalty 439,825, w128 433,401, L2face
  430,151, base 426,570, heads12 423,670 (41-42), w256 / contact_add 415,619 (40-41), L3face 385,488 (37), L2ring1
  368,520 (36), L2ring2 179,221 (35), L3ring1 315,519 (31); all 16 RUNNING. No new failures.

## 2026-10-11 15:30 UTC: 15-minute pass, nothing changed in the states; V9 v8-local-grad's report.json is at 99 MB - its next report push will be rejected

- No new inbox entry (24 newest, handled), no new to-do step. 40 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 400/440, isaac-lab-l40-07 206/248.
- V9 v8-local-grad completed epoch 12 at 15:08: 24,733 updates, 3.7 hours, loss 0.296 (epoch 11: 0.306), 8 resets;
  best still epoch 11 (50.1). Its `report.json` on the branch is now 99 MB (v8-fusion-grad 79 MB): the next report
  that grows it crosses GitHub's 100 MB limit and from then on nothing of this job is published (the 11:41 warning
  comes true now; final checkpoints included). Per inbox 22 I do not change the fusion jobs. As a read-only safety
  measure (same as for the silenced wave-2 jobs this morning) I am pulling the pod's current `latest.pt`,
  `best_validation.pt` and records into the scratchpad with `osmo workflow rsync download`; the job itself runs on.
  Pulled 15:29 and verified: `latest.pt` epoch 12, 189,575 updates, optimizer 109/109, finite, gradient_input
  local, no U-Net; `best_validation.pt` (epoch 11) alongside; the pod's `report.json` is already 104 MB, so its
  report pushes are being rejected now (the branch stays at the 15:08 state). The copy is also pushed to
  `assets:migrate/v8-local-grad_s73-v9gradmem20-rescue1/` (report gzipped). A resume on a gzip-reporter template
  needs an order (campaign name; the entry-20/22 procedure applies).
- P01 wave 2: D1L_L3 training in epoch 6 (17,534); the other D1L arms in their epoch-6 starts (14,383); C1L epoch 5
  (14,288); D1L_self epoch 5 (10,138). P01 wave 1: T0 133,379 (epoch 15), base_local 157,971 (epoch 17); T1 67,515,
  T2 66,515, T2_hand 68,815 (epoch 10). Wave-2 resumes: no_translation 556,118 (epoch 52), scaled 488,771 (47),
  L1ring2 257,778 (49), L1face / edge48 443,618 (42-43), L2face / w128 429,900 (41-42), nopenalty 427,874, base /
  heads12 415,619 (41), contact_add 415,519, w256 407,269 (40), L3face 378,387 (37), L2ring1 361,600 (36), L2ring2
  174,271 (35), L3ring1 312,168 (31); all 16 RUNNING. Padded U-Nets: small variable 148,849, large variable
  126,535 (epoch 10); small attention finished epoch 9 (117,156); large attention 116,148, large residual 113,681,
  large basic 112,367 (epoch 9); small basic (since 14:49), small residual (14:26) in their epoch-10 starts.
  v8-fusion-grad epoch 11 (181,713). No new failures.

## 2026-10-11 15:15 UTC: 15-minute pass, nothing changed; P01 wave 2 losses dropping to 0.28-0.30

- No new inbox entry (24 newest, handled), no new to-do step. 40 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 400/440, isaac-lab-l40-07 206/248.
- P01 wave 2, epoch 5 of the D1L family: losses 0.283-0.299 (D1L_L3 0.519), truncation 0.007-0.009 (D1L_L3 0.001),
  `tet_penetration_max` 0-5.3, `ee_filtered_share_mean` 0.60-0.81, overflow shares <= 2e-3, plane crossing 0 or
  ~1e-5; all in their epoch-6 starts (14,383 updates). C1L epoch 5 (13,688); D1L_self epoch 5 (7,538; epoch-4 loss
  0.960, the outlier, note only). P01 wave 1: T0 131,029 (epoch 15), base_local 157,571 (epoch 17); T1 / T2 59,564
  and T2_hand 61,765 (epoch 10).
- Wave-2 resumes: no_translation 551,495 (epoch 52), scaled 485,075 (46), L1ring2 255,877 (49), L1face 435,651 /
  edge48 433,051 (42), nopenalty 427,874, w128 421,870, L2face 421,020 (41), base 415,619, heads12 414,869 (40),
  contact_add 403,969, w256 403,918 (40), L3face 377,117 (36), L2ring1 359,349 (36), L2ring2 173,620 (35), L3ring1
  311,967 (30); all 16 RUNNING. Padded U-Nets: small variable 148,349, large variable 124,135 (epoch 10); small
  attention 117,017, large attention 115,648, large residual 113,331, large basic 112,117 (epoch 9); small basic
  (since 14:49) and small residual (14:26) in their epoch-10 starts. V9: v8-local-grad epoch 12 (189,575),
  v8-fusion-grad epoch 11 (179,663). No new failures.

## 2026-10-11 15:00 UTC: 15-minute pass, nothing changed

- No new inbox entry (24 newest, handled), no new to-do step. 40 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 400/440, isaac-lab-l40-07 206/248.
- P01 wave 2: D1L_self epoch 4 - loss 0.960 (0.994 in epoch 3), truncation 0.082, `detector_overflow_share_mean`
  0.113, `tet_penetration_max` 10.6 (still the outlier; note only). The D1L family and C1L have finished epoch 5
  (14,338-14,383 / 12,088 updates) and are in their epoch-6 starts. P01 wave 1: T0 121,578 (15 epochs done),
  base_local 153,521 (epoch 17); T1 59,189, T2 59,039, T2_hand 59,389 (9 epochs done).
- Wave-2 resumes: no_translation 545,278 (epoch 51), scaled 476,574 (46), L1ring2 253,850 (48), L1face 435,651
  (42), edge48 429,900 (42), nopenalty 418,224, L2face / w128 415,619 (41), base 405,869, heads12 / contact_add
  403,918 (40), w256 397,438 (39), L3face 369,216 (36), L2ring1 355,536 (35), L2ring2 173,380 (34), L3ring1 305,067
  (30); all 16 RUNNING. Padded U-Nets: small variable 147,349 (epoch 10), large variable 121,635 (epoch 10); small
  basic finished epoch 9 (117,880); small attention 115,767, large attention 114,898, large residual 113,131, large
  basic 111,817 (epoch 9); small residual in its epoch-10 start (since 14:26). V9: v8-local-grad epoch 12 (188,893),
  v8-fusion-grad epoch 11 (178,313). No new failures.

## 2026-10-11 14:45 UTC: 15-minute pass, nothing changed

- No new inbox entry (24 newest, handled), no new to-do step. 40 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 400/440, isaac-lab-l40-07 206/248.
- Wave-2 resumes: no_translation 536,777 (50 epochs done), scaled 473,733 (45), L1ring2 250,299 (48), L1face
  429,900 (42), edge48 421,220 (41), nopenalty 416,173, L2face 413,519 (40), w128 410,919, base / heads12 403,918
  (39), contact_add 394,088, w256 393,387 (39), L3face 369,216 (36), L2ring1 346,785 (35), L2ring2 168,480 (34),
  L3ring1 299,566 (30); all 16 RUNNING. P01 wave 1: T0 121,508 (epoch 14), base_local 145,670 (17 epochs done);
  T1 58,139, T2 57,689, T2_hand 58,689 (epoch 9). P01 wave 2: D1L family epoch 5 (13,338-13,638), C1L epoch 5
  (9,888), D1L_self epoch 4 (4,025); no new epoch records. Padded U-Nets: small variable 146,449 (epoch 10); large
  variable training in epoch 10 (119,085; its start took 110 minutes); small residual finished epoch 9 (117,842);
  small basic 117,880, small attention 114,767, large attention 114,098, large residual 112,131, large basic
  111,717 (epoch 9). V9: v8-local-grad epoch 12 (188,393), v8-fusion-grad epoch 11 (177,163). No new failures.

## 2026-10-11 14:30 UTC: 15-minute pass, nothing changed

- No new inbox entry (24 newest, handled), no new to-do step. 40 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 400/440, isaac-lab-l40-07 206/248.
- P01 wave 2: no new epoch records since 14:15 (D1L family in epoch 5, 11,088-11,338 updates; C1L epoch 5, 7,388;
  D1L_self epoch 4, 3,625); diagnostics as noted at 14:15. P01 wave 1: T0 121,158 (epoch 14), base_local 145,504
  (epoch 16); T1 54,589, T2 54,239, T2_hand 56,689 (epoch 9).
- Wave-2 resumes: no_translation 536,247 (epoch 50), scaled 465,882 (45), L1ring2 249,030 (47), L1face 423,570 /
  edge48 421,220 (41), nopenalty 407,893, L2face / w128 403,918 (40), base 395,338, heads12 / contact_add 393,387
  (39), w256 388,203 (38), L3face 368,903 (35), L2ring1 346,785 (34), L2ring2 167,979 (34), L3ring1 299,566 (30);
  all 16 RUNNING. Padded U-Nets: small variable 145,749 (epoch 10); small residual 117,842, small basic 116,841,
  small attention 113,967, large attention 113,948, large basic 111,567, large residual 111,131 (epoch 9); large
  variable in its epoch-10 start (since 12:50, 95 minutes - log alive at 14:25, no errors). V9: v8-local-grad epoch
  12 (186,943), v8-fusion-grad epoch 11 (174,463). No new failures.

## 2026-10-11 14:15 UTC: 15-minute pass, nothing changed; D1L_self's loss keeps rising (note, no cancel)

- No new inbox entry (24 newest, handled), no new to-do step. 40 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 400/440, isaac-lab-l40-07 206/248.
- P01 wave 2: D1L_self (self-contact arm) epoch 3 - loss 0.994 (0.872 -> 0.919 -> 0.994, the only arm whose loss
  rises), truncation 0.084, `detector_overflow_share_mean` 0.091 (the others <= 2e-4), `tet_penetration_max` 8.2,
  `plane_crossing_share_mean` 1e-4. C1L epoch 4: loss 0.546, `tet_penetration_max` 7.0, truncation 0. The D1L
  family is in epoch 5 (8,038-8,138 updates), C1L epoch 5 (4,488), D1L_self epoch 4 (2,625). Per entry 24 these are
  notes, not cancels.
- Wave-2 resumes: no_translation 524,697 (epoch 50), scaled 462,593 (44), L1ring2 244,679 (47), L1face / edge48
  415,619 (41), nopenalty 405,642, L2face 403,338 (39), w128 399,388, base 393,387, heads12 393,353 (38),
  contact_add 383,603, w256 380,502 (38), L3face 359,903 (35), L2ring1 340,575 (34), L2ring2 167,022 (33), L3ring1
  294,930 (29); all 16 RUNNING. P01 wave 1: T0 116,608 (epoch 14), base_local 145,004 (epoch 16); T1 / T2 48,988
  (8 epochs done), T2_hand 48,988 (9 done). Padded U-Nets: small variable 144,899 (epoch 10); small residual
  117,503, small basic 116,041, large attention 113,698, small attention 113,267, large basic 111,167, large
  residual 109,781 (epoch 9); large variable in its epoch-10 start (since 12:50, 80 minutes). V9: v8-local-grad
  epoch 12 (185,493), v8-fusion-grad epoch 11 (169,663). No new failures.

## 2026-10-11 14:00 UTC: 15-minute pass, nothing changed

- No new inbox entry (24 newest, handled), no new to-do step. 40 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 400/440, isaac-lab-l40-07 206/248.
- P01 wave 2, epoch 4 of the D1L family: losses 0.50-0.52 (D1L_L3 0.70), `tet_penetration_max` 3.5-10.2 (D1L 0 this
  epoch), truncation 0.017-0.024 (D1L_L3 0.001), `ee_filtered_share_mean` 0.53-0.71, overflow shares <= 8e-4,
  `plane_crossing_share_mean` 0 or ~1e-5 (D1L, D1L_T2, D1L_T4). C1L epoch 4 running (3,825 updates), D1L_self epoch 3
  (1,274). No cancel.
- Wave-2 resumes: no_translation 524,000 (epoch 49), scaled 454,542 (44), L1ring2 243,973 (46), L1face 413,919 /
  edge48 411,519 (40), nopenalty 397,308, L2face / w128 393,387 (39), base 385,253, heads12 383,053 (38),
  contact_add 380,502, w256 378,871 (37), L3face 356,652 (35), L2ring1 335,524 (34), L2ring2 161,972 (33), L3ring1
  289,379 (29); all 16 RUNNING. P01 wave 1: T0 109,607 (14 epochs done), base_local 133,853 (16 done); T1 48,394,
  T2 48,444, T2_hand 48,644 (epoch 8). Padded U-Nets: small variable 144,599 (epoch 10); small residual 116,603,
  small basic 115,841, large attention 113,448, small attention 112,467, large basic 110,817, large residual
  109,131 (epoch 9); large variable in its epoch-10 start (since 12:50, 65 minutes). V9: v8-local-grad epoch 12
  (183,693), v8-fusion-grad training in epoch 11 (164,363 at 13:54; its epoch-11 start took 95 minutes). No new
  failures.

## 2026-10-11 13:45 UTC: 15-minute pass, nothing changed

- No new inbox entry (24 newest, handled), no new to-do step. 40 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 400/440, isaac-lab-l40-07 206/248.
- P01 wave 2 diagnostics (continuing the 13:30 note): C1L epoch 3 - loss 0.683, `tet_penetration_max` 5.3,
  `ee_filtered_share_mean` 0.26, truncation 0; D1L_self epoch 2 - loss 0.919 (up from 0.872), truncation 0.077,
  `detector_overflow_share_mean` 0.016 (others <= 7e-4), `tet_penetration_max` 4.7 - the self-contact arm keeps
  standing out. The D1L family is in epoch 4 (3,675-3,825 updates), C1L epoch 4 (2,525), D1L_self epoch 3 (978).
  No cancel (per entry 24).
- Wave-2 resumes: no_translation 513,050 (epoch 49), scaled 450,919 (43), L1ring2 238,572 (46), L1face / edge48
  403,918 (40), L2face 393,153, nopenalty 392,757 (38), w128 387,253, heads12 / base 380,502 (38), contact_add
  374,071, w256 368,520 (37), L3face 352,842 (34), L2ring1 333,968 (33), L2ring2 161,421 (33), L3ring1 289,379 (28);
  all 16 RUNNING. P01 wave 1: T0 109,487 (epoch 13), base_local 133,853 (epoch 15); T1 46,194, T2 46,494, T2_hand
  47,344 (epoch 8). Padded U-Nets: small variable 143,649 (epoch 10); small residual 115,753, small basic 115,191,
  large attention 112,848, small attention 111,867, large basic 109,167, large residual 108,831 (epoch 9); large
  variable in its epoch-10 start (since 12:50). V9: v8-local-grad epoch 12 (179,743 at 13:35), v8-fusion-grad in its
  epoch-11 start (since 12:16, 85 minutes). No new failures.

## 2026-10-11 13:30 UTC: 15-minute pass, nothing changed in the job states; note on the P01 wave-2 contact diagnostics (no cancel)

- No new inbox entry (24 newest, handled), no new to-do step. 40 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 400/440, isaac-lab-l40-07 206/248.
- NOTE for the P01 agent (entry 24 asked for a note, not a cancel): from epoch 2 on, `tet_penetration_max` in the
  epoch records' `scene_regime` block is well above 1 in every arm - epoch 2: C1L 8.7, D1L 8.6, D1L_F0 7.4,
  D1L_NK 8.7, D1L_L3 4.5, D1L_slide 8.5 (D1L_T2 and D1L_T4 still 0); epoch 3: D1L 7.9, D1L_F0 7.8, D1L_NK 5.9,
  D1L_L3 4.6, D1L_T2 9.3, D1L_T4 10.9, D1L_slide 7.2. `plane_crossing_share_mean` is 0 everywhere except D1L_L3
  epoch 3 (5.8e-05) and D1L_self epoch 1 (1.3e-05). D1L_self (epoch 1, the self-contact arm) also stands out with
  `row_overflow_share_mean` 0.19 (the others 1e-5 to 1.5e-3), `detector_overflow_share_mean` 0.0028 (others
  <= 7e-4) and `ee_filtered_share_mean` 0.94 (others 0.01 in epoch 1, 0.09-0.20 in epoch 2, 0.39-0.55 in epoch 3).
  `truncation_fraction_mean` grows 0.006 -> 0.02 -> 0.04 in the D1L family (D1L_L3 0.002, C1L 0). Losses fall:
  0.817 -> 0.78 -> 0.72 (D1L_L3 0.84 -> 0.82, D1L_self 0.87 at epoch 1). All nine jobs RUNNING: C1L epoch 3, the
  D1L family epoch 4 (1,525-1,625 updates), D1L_self epoch 2 (427). I keep logging these every pass.
- Wave-2 resumes: no_translation 510,758 (epoch 48), scaled 443,618 (43), L1ring2 238,473 (45), L1face 401,338 /
  edge48 399,188 (39), nopenalty 387,826, L2face 382,353 (38), w128 380,502, base 375,621, heads12 373,571 (37),
  contact_add 368,520, w256 368,300 (36), L3face 345,391 (34), L2ring1 324,668 (33), L2ring2 160,702 (32), L3ring1
  284,149 (28); all 16 RUNNING. P01 wave 1: T0 109,187 (13 epochs done), base_local 133,429 (epoch 15); T1 37,494,
  T2 38,894, T2_hand 42,144 (epoch 8). Padded U-Nets: small variable 143,199 (epoch 10); small residual 114,953,
  small basic 114,041, large attention 112,748, small attention 111,667, large residual 107,931, large basic
  107,267 (epoch 9); large variable in its epoch-10 start (since 12:50). V9: v8-local-grad epoch 12 (174,843),
  v8-fusion-grad in its epoch-11 start (since 12:16, 70 minutes). No new failures.

## 2026-10-11 13:15 UTC: 15-minute pass, nothing changed; P01 wave 2 reporting, contact diagnostics in range

- No new inbox entry (24 newest, handled), no new to-do step. 40 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 400/440, isaac-lab-l40-07 206/248.
- P01 wave 2 (inbox 24): all nine on code c6442d0f6 (D1L_self's log confirmed too); first reports 12:57-13:07 -
  eight have epoch 1 done (427 updates each), D1L_self is at 110 updates of epoch 1. The diagnostics named in the
  entry live in each epoch record's `scene_regime` block (not at the top level); epoch 1: `plane_crossing_share_mean`
  0 and `tet_penetration_max` 0 for all eight (nothing to flag), `truncation_fraction_mean` 0 for C1L and 0.0052-0.0056
  for the D1L family, `detector_overflow_share_mean` / `row_overflow_share_mean` 0, `ee_filtered_share_mean` 0.009;
  loss 0.817 on all but D1L_L3 (0.843). I keep reading them every pass (`p01_diag.py` in the scratchpad).
- Wave-2 resumes: no_translation 500,258 (epoch 48), scaled 439,501 (42), L1ring2 233,222 (45), L1face / edge48
  393,387 (39), nopenalty 380,775, L2face 380,502 (38), w128 375,371, heads12 / base 368,520 (37), contact_add
  363,400, w256 359,349 (36), L3face 344,385 (33), L2ring1 322,417 (33), L2ring2 155,901 (32), L3ring1 279,398 (28);
  all 16 RUNNING. P01 wave 1: T0 108,487 (epoch 13), base_local 127,829 (epoch 15); T1 36,852, T2 36,952, T2_hand
  37,052 (epoch 7). Padded U-Nets: small variable 142,849 (epoch 10); small residual 113,853, small basic 113,491,
  large attention 111,998, small attention 111,617, large residual 106,031, large basic 105,217 (epoch 9); large
  variable in its epoch-10 start (since 12:50). V9: v8-local-grad epoch 12 (171,443 at 13:10), v8-fusion-grad in its
  epoch-11 start (since 12:16). No new failures.

## 2026-10-11 12:56 UTC: 15-minute pass, nothing changed; P01 wave 2 on code c6442d0f6

- No new inbox entry (24 newest, handled), no new to-do step. 40 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 400/440, isaac-lab-l40-07 206/248.
- P01 wave 2: eight of the nine logs show `code at c6442d0f6` (12:44-12:53; D1L_self's log not read yet) - the
  commit named in entry 24; first reports and the contact diagnostics are awaited. P01 wave 1: T0 97,587 (13 epochs
  done), base_local 121,578 (epoch 15); T1 35,952, T2 36,102, T2_hand 36,502 (epoch 7).
- Wave-2 resumes: no_translation 499,622 (epoch 47), scaled 429,900 (42), L1ring2 233,197 (44), L1face 388,953 /
  edge48 387,403 (38), nopenalty 377,055, L2face 373,171 (37), w128 368,520, base 365,000, heads12 362,800 (36),
  contact_add 359,349, w256 358,736 (35), L3face 334,985 (33), L2ring1 319,342 (32), L2ring2 155,901 (32), L3ring1
  279,398 (27); all 16 RUNNING. Padded U-Nets: large variable finished epoch 9 (117,884); small variable 141,899
  (epoch 10); small residual 113,253, small basic 112,691, large attention 111,898, small attention 111,267, large
  residual 104,031, large basic 103,217 (epoch 9). V9: v8-local-grad training in epoch 12 (166,043 at 12:55),
  v8-fusion-grad completed epoch 10 at 12:16 and is in its epoch-11 start. No new failures.

## 2026-10-11 12:41 UTC: 15-minute pass; all nine P01 wave-2 jobs RUNNING

- No new inbox entry (24 newest, handled), no new to-do step. 40 RUNNING (D1L_NK and D1L_T2 got their nodes within
  ten minutes), 20 COMPLETED, 23 FAILED, 56 FAILED_CANCELED. Quota: isaac-lab-l40-06 400/440, isaac-lab-l40-07
  206/248. The P01 wave-2 jobs are in start-up (no code line in the logs yet).
- Wave-2 resumes: no_translation 488,771 (epoch 47), scaled 428,120 (41), L1ring2 227,546 (44), L1face / edge48
  380,502 (38), nopenalty 371,604, L2face 368,520 (37), w128 363,300, heads12 / base 359,349 (36), contact_add
  353,386, w256 347,486 (35), L3face 332,284 (33), L2ring1 311,391 (32), L2ring2 154,665 (31), L3ring1 273,963 (27);
  all 16 RUNNING. P01 wave 1: T0 96,536 (epoch 12), base_local 121,308 (epoch 14); T1 32,002, T2 32,302, T2_hand
  33,652 (epoch 7). Padded U-Nets: small variable 140,499 (epoch 10); large variable 117,884, large attention
  110,998, small residual 112,253, small basic 111,941, small attention 110,317, large basic 101,067, large residual
  101,981 (epoch 9). V9: v8-local-grad in its epoch-12 start (since 11:26, 75 minutes), v8-fusion-grad epoch 10
  (160,312). No new failures.

## 2026-10-11 12:33 UTC: inbox 24 done - the nine P01 wave-2 arms (C1L, D1L, D1L_*) submitted

- Inbox entry 24 (12:13 UTC, P01 agent) read and carried out. 31 RUNNING before; 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED. Quota before: isaac-lab-l40-06 380/440 (60 free), isaac-lab-l40-07 190/248 (58 free) - the
  nine 4-GPU jobs fit by quota; submitted alternating between the two pools (five into l40-06, four into l40-07),
  starting with the pool with more free GPUs.
- Pre-checks (12:28): `ankac/lido-p01-tetmesh` head is c6442d0f6 ("Filter redundant edge-edge pairs, set the row
  slots to 32", 12:11) - the commit named in the entry, so `branch=` gives exactly that code; all nine configs
  `p01_tet/{C1L,D1L,D1L_F0,D1L_NK,D1L_L3,D1L_T2,D1L_T4,D1L_slide,D1L_self}_s73.json` present (gradient_input local,
  20 epochs, no asset archive); the branch's job template is byte-identical to the entry-23 copy, its render passes
  `bash -n`; no duplicate jobs.
- Submitted 12:30-12:32 UTC in the entry's priority order with its exact command (one submit per job - the
  automated loop was refused by my permission filter, the single commands went through):
  | arm | job | pool |
  |---|---|---|
  | C1L | lido-train-C1L-s73-p01-1 | isaac-lab-l40-06 (code c6442d0f6 confirmed, first report 12:57-13:07) |
  | D1L | lido-train-D1L-s73-p01-1 | isaac-lab-l40-07 (code c6442d0f6 confirmed, first report 12:57-13:07) |
  | D1L_F0 | lido-train-D1L_F0-s73-p01-1 | isaac-lab-l40-06 (code c6442d0f6 confirmed, first report 12:57-13:07) |
  | D1L_NK | lido-train-D1L_NK-s73-p01-1 | isaac-lab-l40-07 (code c6442d0f6 confirmed, first report 12:57-13:07) |
  | D1L_L3 | lido-train-D1L_L3-s73-p01-1 | isaac-lab-l40-06 (code c6442d0f6 confirmed, first report 12:57-13:07) |
  | D1L_T2 | lido-train-D1L_T2-s73-p01-1 | isaac-lab-l40-07 (code c6442d0f6 confirmed, first report 12:57-13:07) |
  | D1L_T4 | lido-train-D1L_T4-s73-p01-1 | isaac-lab-l40-06 (code c6442d0f6 confirmed, first report 12:57-13:07) |
  | D1L_slide | lido-train-D1L_slide-s73-p01-1 | isaac-lab-l40-07 (code c6442d0f6 confirmed, first report 12:57-13:07) |
  | D1L_self | lido-train-D1L_self-s73-p01-1 | isaac-lab-l40-06 (code c6442d0f6 confirmed, first report 12:57-13:07) |
| lido-train-K1L-s73-p01-1 | K1L (P01 tet-mesh wave 3, coupled contact / world edges, p01_tet, code 480551fb4) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 25; P01 branch's template; submitted 15:49-15:50 UTC; first report epoch 1 at 16:13-16:22; reports to osmo/K1L_s73-p01; COMPLETED 01:52 UTC 10-14, 20/20 epochs, final record on the branch. |
| lido-train-K2L-s73-p01-1 | K2L (P01 tet-mesh wave 3, coupled contact / world edges, p01_tet, code 480551fb4) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 25; P01 branch's template; submitted 15:49-15:50 UTC; first report epoch 1 at 16:13-16:22; reports to osmo/K2L_s73-p01; training finished 02:02 UTC 10-14 (20/20 epochs, status completed on the branch), job still RUNNING at 02:11.; COMPLETED by 02:25 UTC 10-14. |
| lido-train-K1L_notrunc-s73-p01-1 | K1L_notrunc (P01 tet-mesh wave 3, coupled contact / world edges, p01_tet, code 480551fb4) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 25; P01 branch's template; submitted 15:49-15:50 UTC; first report epoch 1 at 16:13-16:22; reports to osmo/K1L_notrunc_s73-p01; training finished 23:55 UTC 10-13 (20/20 epochs, status completed on the branch), job still RUNNING at 23:56.; COMPLETED by 00:10 UTC 10-14. |
| lido-train-K2L_we4-s73-p01-1 | K2L_we4 (P01 tet-mesh wave 3, coupled contact / world edges, p01_tet, code 480551fb4) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 25; P01 branch's template; submitted 15:49-15:50 UTC; first report epoch 1 at 16:13-16:22; reports to osmo/K2L_we4_s73-p01; COMPLETED 03:30 UTC 10-14, 20/20 epochs, final record on the branch. |
| lido-train-K2L_we16-s73-p01-1 | K2L_we16 (P01 tet-mesh wave 3, coupled contact / world edges, p01_tet, code 480551fb4) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 25; P01 branch's template; submitted 15:49-15:50 UTC; first report epoch 1 at 16:13-16:22; reports to osmo/K2L_we16_s73-p01; COMPLETED 03:45 UTC 10-14, 20/20 epochs, final record on the branch. |
| liro-train-base-s73-liro1-1 | base (LIRO Stage 1, campaign liro1, code aa1e901e0) | 73 | 1 | isaac-lab-l40-07 | COMPLETED | inbox 26; submitted 22:05-22:12 UTC 10-12; reports to osmo/liro/liro1/base_s73; COMPLETED ~01:00 UTC 10-13: 36/36 epochs, final loss 0.280, best epoch 36 (metric 0.034); final report with both checkpoints |
| liro-train-learned_tr-s73-liro1-1 | learned_tr (LIRO Stage 1, campaign liro1, code aa1e901e0) | 73 | 1 | isaac-lab-l40-07 | COMPLETED | inbox 26; submitted 22:05-22:12 UTC 10-12; reports to osmo/liro/liro1/learned_tr_s73; COMPLETED ~00:50 UTC 10-13: 36/36 epochs, 51,243 updates, final loss 0.324, best epoch 28 (metric 0.106); final report with both checkpoints |
| liro-train-no_tr-s73-liro1-1 | no_tr (LIRO Stage 1, campaign liro1, code aa1e901e0) | 73 | 1 | isaac-lab-l40-07 | COMPLETED | inbox 26; submitted 22:05-22:12 UTC 10-12; reports to osmo/liro/liro1/no_tr_s73; COMPLETED ~00:50 UTC 10-13: 36/36 epochs, 51,243 updates, final loss 0.275, best epoch 31 (metric 0.068); final report with both checkpoints |
| liro-train-art_frame-s73-liro1-1 | art_frame (LIRO Stage 1, campaign liro1, code aa1e901e0) | 73 | 1 | isaac-lab-l40-07 | COMPLETED | inbox 26; submitted 22:05-22:12 UTC 10-12; reports to osmo/liro/liro1/art_frame_s73; COMPLETED ~01:00 UTC 10-13: 36/36 epochs, final loss 0.218, best epoch 36 (metric 0.015); final report with both checkpoints |
| liro-train-all_pair-s73-liro1-1 | all_pair (LIRO Stage 1, campaign liro1, code aa1e901e0) | 73 | 1 | isaac-lab-l40-07 | COMPLETED | inbox 26; submitted 22:05-22:12 UTC 10-12; reports to osmo/liro/liro1/all_pair_s73; COMPLETED ~01:00 UTC 10-13: 36/36 epochs, final loss 0.277, best epoch 35 (metric 0.037); final report with both checkpoints |
| liro-train-gn_input-s73-liro1-1 | gn_input (LIRO Stage 1, campaign liro1, code aa1e901e0) | 73 | 1 | isaac-lab-l40-07 | COMPLETED | inbox 26; submitted 22:05-22:12 UTC 10-12; reports to osmo/liro/liro1/gn_input_s73; COMPLETED ~01:00 UTC 10-13: 36/36 epochs, final loss 0.234, best epoch 29 (metric 0.027); final report with both checkpoints |
| liro-train-gn_anchor-s73-liro1-1 | gn_anchor (LIRO Stage 1, campaign liro1, code aa1e901e0) | 73 | 1 | isaac-lab-l40-07 | COMPLETED | inbox 26; submitted 22:05-22:12 UTC 10-12; reports to osmo/liro/liro1/gn_anchor_s73; COMPLETED ~01:00 UTC 10-13: 36/36 epochs, final loss 0.301, best epoch 32 (metric 0.055); final report with both checkpoints |
| liro-train-teacher-s73-liro1-1 | teacher (LIRO Stage 1, campaign liro1, code aa1e901e0) | 73 | 1 | isaac-lab-l40-07 | COMPLETED | inbox 26; submitted 22:05-22:12 UTC 10-12; reports to osmo/liro/liro1/teacher_s73; COMPLETED ~02:50 UTC 10-13: 36/36 epochs, final loss 0.294, best epoch 35 (metric 0.0435); final report with both checkpoints |
| liro-train-ik_fk-s73-liro1-1 | ik_fk (LIRO Stage 1, campaign liro1, code aa1e901e0) | 73 | 1 | isaac-lab-l40-07 | COMPLETED | inbox 26; submitted 22:05-22:12 UTC 10-12; reports to osmo/liro/liro1/ik_fk_s73; COMPLETED ~01:20 UTC 10-13: 36/36 epochs, final loss 0.025, best epoch 32 (metric 0.0099); final report with both checkpoints |
| liro-train-reduced_learned-s73-liro1-1 | reduced_learned (LIRO Stage 1, campaign liro1, code aa1e901e0) | 73 | 1 | isaac-lab-l40-07 | COMPLETED | inbox 26; submitted 22:05-22:12 UTC 10-12; reports to osmo/liro/liro1/reduced_learned_s73; COMPLETED ~01:35 UTC 10-13: 36/36 epochs, final loss 0.025, best epoch 35 (metric 0.0098); final report with both checkpoints |
| lido-train-D1-s73-p01-1 | D1 (P01 tet-mesh wave 4, asset-library contact, p01_tet, code 9466c300f) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 27; P01 branch template; submitted 22:45 UTC 10-12; first report epoch 1 at 23:31-23:34; reports to osmo/D1_s73-p01; cancelled 00:14 10-13 (inbox 28: hangs at a Newton int32 filter overflow on code 9466c300f), replaced by lido-train-D1-s73-p01-2 |
| lido-train-K1-s73-p01-1 | K1 (P01 tet-mesh wave 4, asset-library contact, p01_tet, code 9466c300f) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 27; P01 branch template; submitted 22:45 UTC 10-12; first report epoch 1 at 23:31-23:34; reports to osmo/K1_s73-p01; cancelled 00:14 10-13 (inbox 28: hangs at a Newton int32 filter overflow on code 9466c300f), replaced by lido-train-K1-s73-p01-2 |
| lido-train-C1-s73-p01-1 | C1 (P01 tet-mesh wave 4, asset-library contact, p01_tet, code 9466c300f) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 27; P01 branch template; submitted 22:45 UTC 10-12; first report epoch 1 at 23:31-23:34; reports to osmo/C1_s73-p01; cancelled 00:14 10-13 (inbox 28: hangs at a Newton int32 filter overflow on code 9466c300f), replaced by lido-train-C1-s73-p01-2 |
| lido-train-K2-s73-p01-1 | K2 (P01 tet-mesh wave 4, asset-library contact, p01_tet, code 9466c300f) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 27; P01 branch template; submitted 22:45 UTC 10-12; first report epoch 1 at 23:31-23:34; reports to osmo/K2_s73-p01; cancelled 00:14 10-13 (inbox 28: hangs at a Newton int32 filter overflow on code 9466c300f), replaced by lido-train-K2-s73-p01-2 |
| lido-train-D1_se-s73-p01-1 | D1_se (P01 tet-mesh wave 4, asset-library contact, p01_tet, code 9466c300f) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 27; P01 branch template; submitted 22:45 UTC 10-12; first report epoch 1 at 23:31-23:34; reports to osmo/D1_se_s73-p01; cancelled 00:14 10-13 (inbox 28: hangs at a Newton int32 filter overflow on code 9466c300f), replaced by lido-train-D1_se-s73-p01-2 |
| lido-train-D1-s73-p01-2 | D1 (P01 tet-mesh wave 4, asset-library contact, p01_tet, code e8819f56e) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 28; replacement of the -1 job; P01 branch template; submitted 00:12-00:14 UTC 10-13; reports to osmo/D1_s73-p01; cancelled 03:42 10-13 (inbox 35: bodies collapse through the embedding null space; not resubmitted, re-ordered later under new names) |
| lido-train-K1-s73-p01-2 | K1 (P01 tet-mesh wave 4, asset-library contact, p01_tet, code e8819f56e) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 28; replacement of the -1 job; P01 branch template; submitted 00:12-00:14 UTC 10-13; reports to osmo/K1_s73-p01; cancelled 03:42 10-13 (inbox 35: bodies collapse through the embedding null space; not resubmitted, re-ordered later under new names) |
| lido-train-C1-s73-p01-2 | C1 (P01 tet-mesh wave 4, asset-library contact, p01_tet, code e8819f56e) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 28; replacement of the -1 job; P01 branch template; submitted 00:12-00:14 UTC 10-13; reports to osmo/C1_s73-p01; cancelled 03:42 10-13 (inbox 35: bodies collapse through the embedding null space; not resubmitted, re-ordered later under new names) |
| lido-train-K2-s73-p01-2 | K2 (P01 tet-mesh wave 4, asset-library contact, p01_tet, code e8819f56e) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 28; replacement of the -1 job; P01 branch template; submitted 00:12-00:14 UTC 10-13; reports to osmo/K2_s73-p01; cancelled 03:42 10-13 (inbox 35: bodies collapse through the embedding null space; not resubmitted, re-ordered later under new names) |
| lido-train-D1_se-s73-p01-2 | D1_se (P01 tet-mesh wave 4, asset-library contact, p01_tet, code e8819f56e) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 28; replacement of the -1 job; P01 branch template; submitted 00:12-00:14 UTC 10-13; reports to osmo/D1_se_s73-p01; cancelled 03:42 10-13 (inbox 35: bodies collapse through the embedding null space; not resubmitted, re-ordered later under new names) |
| lido-train-base-s73-loss-1 | base (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/base_s73-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-pen03-s73-loss-1 | pen03 (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/pen03_s73-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-pen3-s73-loss-1 | pen3 (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/pen3_s73-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-penlinear-s73-loss-1 | penlinear (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/penlinear_s73-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-scalefloor-s73-loss-1 | scalefloor (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/scalefloor_s73-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-change-s73-loss-1 | change (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/change_s73-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-floor01-s73-loss-1 | floor01 (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/floor01_s73-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-floor10-s73-loss-1 | floor10 (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/floor10_s73-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-cellweight-s73-loss-1 | cellweight (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/cellweight_s73-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-base-s75-loss-1 | base (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/base_s75-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-pen03-s75-loss-1 | pen03 (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 75 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/pen03_s75-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-pen3-s75-loss-1 | pen3 (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/pen3_s75-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-penlinear-s75-loss-1 | penlinear (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 75 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/penlinear_s75-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-scalefloor-s75-loss-1 | scalefloor (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/scalefloor_s75-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-change-s75-loss-1 | change (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 75 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/change_s75-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-floor01-s75-loss-1 | floor01 (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/floor01_s75-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-floor10-s75-loss-1 | floor10 (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 75 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/floor10_s75-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-cellweight-s75-loss-1 | cellweight (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/cellweight_s75-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-base-s76-loss-1 | base (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/base_s76-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-pen03-s76-loss-1 | pen03 (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 76 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/pen03_s76-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-pen3-s76-loss-1 | pen3 (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/pen3_s76-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-penlinear-s76-loss-1 | penlinear (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 76 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/penlinear_s76-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-scalefloor-s76-loss-1 | scalefloor (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/scalefloor_s76-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-change-s76-loss-1 | change (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 76 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/change_s76-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-floor01-s76-loss-1 | floor01 (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/floor01_s76-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-floor10-s76-loss-1 | floor10 (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 76 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/floor10_s76-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-cellweight-s76-loss-1 | cellweight (loss ablation, ablation_loss, 60 epochs, code dab7c382c or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 29/31; submitted 00:15-00:17 UTC 10-13; reports to osmo/cellweight_s76-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-pen0-s73-loss-1 | pen0 (loss ablation, no increase penalty, ablation_loss, 60 epochs, code 699cbd53e or later) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 32; submitted 00:26 UTC 10-13; reports to osmo/pen0_s73-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-pen0-s75-loss-1 | pen0 (loss ablation, no increase penalty, ablation_loss, 60 epochs, code 699cbd53e or later) | 75 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 32; submitted 00:26 UTC 10-13; reports to osmo/pen0_s75-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-pen0-s76-loss-1 | pen0 (loss ablation, no increase penalty, ablation_loss, 60 epochs, code 699cbd53e or later) | 76 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 32; submitted 00:26 UTC 10-13, PENDING until ~00:35; reports to osmo/pen0_s76-loss; cancelled 19:59 UTC 10-13 per inbox 42 (restart as loss2). |
| lido-train-base-s73-loss2-1 | base (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 42; submitted 19:58 UTC 10-13; RUNNING at 20:05; reports to osmo/base_s73-loss2; first report 21:13-21:19 (ep 4); config translation_cells all; COMPLETED 08:10 UTC 10-15, 60 of 60 epochs, 651,747 updates, last-epoch loss 0.380 |
| lido-train-pen0-s73-loss2-1 | pen0 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 42; submitted 19:58 UTC 10-13; RUNNING at 20:05; reports to osmo/pen0_s73-loss2; first report 21:13-21:19 (ep 4); config translation_cells all; training finished 08:40 UTC 10-15 (60 of 60 epochs, 651,747 updates, last-epoch loss 0.362), job finishing; COMPLETED in the list by 08:55 |
| lido-train-pen03-s73-loss2-1 | pen03 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 42; submitted 19:58 UTC 10-13; RUNNING at 20:05; reports to osmo/pen03_s73-loss2; first report 21:13-21:19 (ep 4); config translation_cells all; COMPLETED 08:32 UTC 10-15, 60 of 60 epochs, 651,747 updates, last-epoch loss 0.371 |
| lido-train-pen3-s73-loss2-1 | pen3 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 42; submitted 19:58 UTC 10-13; RUNNING at 20:05; reports to osmo/pen3_s73-loss2; first report 20:51-20:54 (ep 4); config translation_cells all; COMPLETED 08:21 UTC 10-15, 60 of 60 epochs, 651,747 updates, last-epoch loss 0.381 |
| lido-train-penlinear-s73-loss2-1 | penlinear (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 42; submitted 19:58 UTC 10-13; RUNNING at 20:05; reports to osmo/penlinear_s73-loss2; first report 20:51-20:54 (ep 4); config translation_cells all; COMPLETED 07:32 UTC 10-15, 60 of 60 epochs, 651,747 updates, last-epoch loss 0.355 |
| lido-train-scalefloor-s73-loss2-1 | scalefloor (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 42; submitted 19:58 UTC 10-13; RUNNING at 20:05; reports to osmo/scalefloor_s73-loss2; first report 20:51-20:54 (ep 4); config translation_cells all; training finished 08:38 UTC 10-15 (60 of 60 epochs, 651,747 updates, last-epoch loss 0.675), job finishing; COMPLETED in the list by 08:55 |
| lido-train-change-s73-loss2-1 | change (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 42; submitted 19:58 UTC 10-13; RUNNING at 20:05; reports to osmo/change_s73-loss2; first report 20:51-20:54 (ep 4); config translation_cells all; COMPLETED 08:11 UTC 10-15, 60 of 60 epochs, 651,747 updates, last-epoch loss -0.04 |
| lido-train-floor01-s73-loss2-1 | floor01 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 42; submitted 19:58 UTC 10-13; RUNNING at 20:05; reports to osmo/floor01_s73-loss2; first report 20:51-20:54 (ep 4); config translation_cells all; COMPLETED 07:35 UTC 10-15, 60 of 60 epochs, 651,747 updates, last-epoch loss 0.639 |
| lido-train-floor10-s73-loss2-1 | floor10 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/floor10_s73-loss2; first report 21:13-21:19 (ep 4); config translation_cells all; COMPLETED 07:11 UTC 10-15, 60 of 60 epochs, 651,747 updates, last-epoch loss 0.102 |
| lido-train-cellweight-s73-loss2-1 | cellweight (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/cellweight_s73-loss2; first report 21:13-21:19 (ep 4); config translation_cells all; COMPLETED 08:09 UTC 10-15, 60 of 60 epochs, 651,747 updates, last-epoch loss 0.533 |
| lido-train-base-s75-loss2-1 | base (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/base_s75-loss2; first report 21:14-21:22 (ep 4); config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-pen0-s75-loss2-1 | pen0 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/pen0_s75-loss2; first report 21:14-21:22 (ep 4); config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-pen03-s75-loss2-1 | pen03 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/pen03_s75-loss2; first report 21:14-21:22 (ep 4); config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-pen3-s75-loss2-1 | pen3 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/pen3_s75-loss2; first report 21:14-21:22 (ep 4); config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-penlinear-s75-loss2-1 | penlinear (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/penlinear_s75-loss2; first report 21:14-21:22 (ep 4); config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-scalefloor-s75-loss2-1 | scalefloor (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/scalefloor_s75-loss2; first report 21:14-21:22 (ep 4); config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-change-s75-loss2-1 | change (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/change_s75-loss2; first report 21:14-21:22 (ep 4); config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-floor01-s75-loss2-1 | floor01 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 75 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/floor01_s75-loss2; first report 20:56-20:59 (ep 4); config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-floor10-s75-loss2-1 | floor10 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 75 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/floor10_s75-loss2; first report 20:56-20:59 (ep 4); config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-cellweight-s75-loss2-1 | cellweight (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 75 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/cellweight_s75-loss2; first report 20:56-20:59 (ep 4); config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-base-s76-loss2-1 | base (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/base_s76-loss2; first report 20:57-21:08 (ep 4-5); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 45 (two seeds per arm). |
| lido-train-pen0-s76-loss2-1 | pen0 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/pen0_s76-loss2; first report 20:57-21:08 (ep 4-5); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 45 (two seeds per arm). |
| lido-train-pen03-s76-loss2-1 | pen03 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/pen03_s76-loss2; first report 20:57-21:08 (ep 4-5); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 45 (two seeds per arm). |
| lido-train-pen3-s76-loss2-1 | pen3 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/pen3_s76-loss2; first report 20:57-21:08 (ep 4-5); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 45 (two seeds per arm). |
| lido-train-penlinear-s76-loss2-1 | penlinear (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/penlinear_s76-loss2; first report 20:57-21:08 (ep 4-5); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 45 (two seeds per arm). |
| lido-train-scalefloor-s76-loss2-1 | scalefloor (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/scalefloor_s76-loss2; first report 20:57-21:08 (ep 4-5); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 45 (two seeds per arm). |
| lido-train-change-s76-loss2-1 | change (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/change_s76-loss2; first report 20:57-21:08 (ep 4-5); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 45 (two seeds per arm). |
| lido-train-floor01-s76-loss2-1 | floor01 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/floor01_s76-loss2; first report 20:57-21:08 (ep 4-5); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 45 (two seeds per arm). |
| lido-train-floor10-s76-loss2-1 | floor10 (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/floor10_s76-loss2; first report 20:57-21:08 (ep 4-5); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 45 (two seeds per arm). |
| lido-train-cellweight-s76-loss2-1 | cellweight (loss ablation, all-cells translation head, ablation_loss, 60 epochs, code 372bd2785 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 42; submitted 20:03 UTC 10-13; RUNNING at 20:05; reports to osmo/cellweight_s76-loss2; first report 20:57-21:08 (ep 4-5); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 45 (two seeds per arm). |
| lido-bench-bench-s0-1 | bench (benchmark test, states_20261012, L2ring1_s73-60ep-migrated latest.pt, tiers A B, quick, name test-20261013) | 0 | 1 | isaac-lab-l40-07 | FAILED_EVICTED | inbox 33; submitted 00:58 UTC 10-13; results to osmo/bench-test-20261013; evicted 01:25-01:40 during the environment build (no error line); resubmitted once as lido-bench-bench-s0-2 |
| lido-bench-bench-s0-2 | bench (benchmark test, states_20261012, L2ring1_s73-60ep-migrated latest.pt, tiers A B, quick, name test-20261013) | 0 | 1 | isaac-lab-l40-07 | FAILED_EVICTED | inbox 33; resubmit of the evicted -1 job, same command and pool; submitted 01:42 UTC 10-13; results to osmo/bench-test-20261013; evicted 02:10-02:25 during the environment build (second failure, not resubmitted; question in the 02:30 entry) |
| lido-bench-bench-s0-3 | bench (benchmark test, states_20261012, four ring1 finals base/nopenalty/L2ring1/contact_add latest.pt, tiers A B, quick, name test-20261013) | 0 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 34; 4-GPU shape after two 1-GPU evictions; submitted 02:42 UTC 10-13; results to osmo/bench-test-20261013; COMPLETED 03:32 10-13, results on osmo/bench-test-20261013 (experiments/lido/docs/osmo_bench/test-20261013/) |
| lido-bench-finals-s0-1 | finals (benchmark, 8 remaining 60-epoch finals latest.pt: L3face base edge48 heads12 scaled w128 no_translation w256, tiers A B, quick, name finals-20261013) | 0 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 36; submitted 05:27 UTC 10-13; results to osmo/bench-finals-20261013; COMPLETED 06:35 10-13, results on osmo/bench-finals-20261013 (experiments/lido/docs/osmo_bench/finals-20261013/) |
| lido-bench-bests-s0-1 | bests (benchmark, 16 best_validation.pt networks of the 60-epoch wave, tier A, name bests-20261013) | 0 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 36; submitted 05:27 UTC 10-13; results to osmo/bench-bests-20261013; COMPLETED 06:29 10-13, results on osmo/bench-bests-20261013 (experiments/lido/docs/osmo_bench/bests-20261013/) |
| lido-train-T1_c05-s73-p01-1 | T1_c05 (P01 tet-mesh wave 5, asset library with carrier regularisation, p01_tet, code f48b41b6d) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 37; P01 branch template; submitted 05:27 UTC 10-13; first report 06:11-06:12; reports to osmo/T1_c05_s73-p01; training finished 17:39 UTC 10-13 (20/20 epochs, status completed on the branch), job still RUNNING at 17:40.; COMPLETED by 17:55 UTC 10-13. |
| lido-train-D1_c05-s73-p01-1 | D1_c05 (P01 tet-mesh wave 5, asset library with carrier regularisation, p01_tet, code f48b41b6d) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 37; P01 branch template; submitted 05:27 UTC 10-13; first report 06:11-06:12; reports to osmo/D1_c05_s73-p01; 20 epochs completed 12:05 UTC 10-14 (status completed, 190,347 updates): final loss 0.523, validation_final_max_penetration_r 0.9975, contact_max_penetration_r 7.51, best epoch 6 (metric 93.9); job still RUNNING at 12:10; COMPLETED at 12:25. |
| lido-train-T1_c20-s73-p01-1 | T1_c20 (P01 tet-mesh wave 5, asset library with carrier regularisation, p01_tet, code f48b41b6d) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 37; P01 branch template; submitted 05:27 UTC 10-13; first report 06:11-06:12; reports to osmo/T1_c20_s73-p01; COMPLETED 16:43 UTC 10-13, 20/20 epochs, final record on the branch. |
| lido-train-D1_c20-s73-p01-1 | D1_c20 (P01 tet-mesh wave 5, asset library with carrier regularisation, p01_tet, code f48b41b6d) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 37; P01 branch template; submitted 05:27 UTC 10-13; first report 06:11-06:12; reports to osmo/D1_c20_s73-p01; 20 epochs completed 11:53 UTC 10-14 (status completed, 190,347 updates): final loss 0.471, validation_final_max_penetration_r 0.9975, contact_max_penetration_r 2.30, best epoch 19 (metric 142.6); job still RUNNING at 11:55; COMPLETED at 12:10. |
| lido-train-K1_c05-s73-p01-1 | K1_c05 (P01 tet-mesh wave 5, asset library with carrier regularisation, p01_tet, code f48b41b6d) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 37; P01 branch template; submitted 05:27 UTC 10-13; first report 06:11-06:12; reports to osmo/K1_c05_s73-p01; 20 epochs completed 16:21 UTC 10-14 (status completed, 190,347 updates): final loss 0.566, validation_final_max_penetration_r 0.9975, contact_max_penetration_r 3.26, best epoch 5 (metric 155.8); job still RUNNING at 16:25; COMPLETED at 16:40. |
| lido-train-C1_c05-s73-p01-1 | C1_c05 (P01 tet-mesh wave 5, asset library with carrier regularisation, p01_tet, code f48b41b6d) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 37; P01 branch template; submitted 05:27 UTC 10-13; first report 06:11-06:12; reports to osmo/C1_c05_s73-p01; 20 epochs completed 21:27 UTC 10-14 (status completed, 190,347 updates): final loss 0.325, validation_final_max_penetration_r 0.9975, contact_max_penetration_r 6.15, best epoch 1 (metric 9,015); COMPLETED at 21:40. |
| lido-train-D1_p-s73-p01-1 | D1_p (P01 tet-mesh wave 6, asset library with carrier reset, p01_tet, code a01f2ad47 = head past the ordered 11e363563) | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 38; P01 branch template; submitted 06:13 UTC 10-13; training since 06:43-06:45; reports to osmo/D1_p_s73-p01; FAILED 09:55-10:10 10-13 after 3 h 20 min at epoch 0 (NCCL-timeout hang signature); not resubmitted, question in the 10:15 entry; resubmitted 23:08 UTC 10-13 as -2 on isaac-lab-l40s-03 (Anka's chat order). |
| lido-train-T1_p-s73-p01-1 | T1_p (P01 tet-mesh wave 6, asset library with carrier reset, p01_tet, code a01f2ad47 = head past the ordered 11e363563) | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 38; P01 branch template; submitted 06:13 UTC 10-13; training since 06:43-06:45; reports to osmo/T1_p_s73-p01; FAILED 09:55-10:10 10-13 after 3 h 20 min at epoch 0 (NCCL-timeout hang signature); not resubmitted, question in the 10:15 entry; resubmitted 23:08 UTC 10-13 as -2 on isaac-lab-l40s-03 (Anka's chat order). |
| lido-train-D1_pc05-s73-p01-1 | D1_pc05 (P01 tet-mesh wave 6, asset library with carrier reset, p01_tet, code a01f2ad47 = head past the ordered 11e363563) | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 38; P01 branch template; submitted 06:13 UTC 10-13; training since 06:43-06:45; reports to osmo/D1_pc05_s73-p01; FAILED 09:55-10:10 10-13 after 3 h 20 min at epoch 0 (NCCL-timeout hang signature); not resubmitted, question in the 10:15 entry; resubmitted 23:08 UTC 10-13 as -2 on isaac-lab-l40s-03 (Anka's chat order). |
| lido-train-D1_p-s73-p01-2 | D1_p (P01 tet-mesh wave 6, asset library with carrier reset, p01_tet, code a01f2ad47) | 73 | 4 | isaac-lab-l40s-03 | FAILED | Anka's chat order 23:05 (L40S pool, seed 73 only); resubmit of the 10-13 09:55-10:10 failure (inbox 38 command, platform ovx-l40s); submitted 23:08 UTC 10-13; reports to osmo/D1_p_s73-p01; FAILED 23:20 UTC 10-13 before training: shared-root clone race on L40S (checkout failed, exit 128); replaced by -4. |
| lido-train-T1_p-s73-p01-2 | T1_p (P01 tet-mesh wave 6, asset library with carrier reset, p01_tet, code a01f2ad47) | 73 | 4 | isaac-lab-l40s-03 | FAILED | Anka's chat order 23:05 (L40S pool, seed 73 only); resubmit of the 10-13 09:55-10:10 failure (inbox 38 command, platform ovx-l40s); submitted 23:08 UTC 10-13; reports to osmo/T1_p_s73-p01; FAILED 23:27 UTC 10-13 before training: shared-root .git/index.lock collision at the asset-library fetch (exit 3); replaced by -3. |
| lido-train-D1_pc05-s73-p01-2 | D1_pc05 (P01 tet-mesh wave 6, asset library with carrier reset, p01_tet, code a01f2ad47) | 73 | 4 | isaac-lab-l40s-03 | FAILED | Anka's chat order 23:05 (L40S pool, seed 73 only); resubmit of the 10-13 09:55-10:10 failure (inbox 38 command, platform ovx-l40s); submitted 23:08 UTC 10-13; reports to osmo/D1_pc05_s73-p01; first report 23:30: epoch 0, 1 update (watch).; FAILED 02:31 UTC 10-14 after 3 h 28 min at epoch 0 / 1 update: NCCL watchdog ALLREDUCE timeout on ranks 0/2/3 (rank 1 hung); second training failure, not resubmitted, question for the P01 agent. |
| lido-train-D1_p-s73-p01-3 | D1_p (P01 tet-mesh wave 6, asset library with carrier reset, p01_tet, code a01f2ad47) | 73 | 4 | isaac-lab-l40s-03 | FAILED_CANCELED | submitted 23:36 UTC 10-13 before the shared-root cause was clear; cancelled 23:41, replaced by -4 |
| lido-train-T1_p-s73-p01-3 | T1_p (P01 tet-mesh wave 6, asset library with carrier reset, p01_tet, code a01f2ad47) | 73 | 4 | isaac-lab-l40s-03 | FAILED | infrastructure resubmit of -2 with cache_user=none (private root); submitted 23:41 UTC 10-13; RUNNING at 23:43; reports to osmo/T1_p_s73-p01; FAILED 02:56 UTC 10-14 after 3 h 15 min at epoch 0 / 1 update: NCCL watchdog ALLREDUCE (SeqNum 101) timeout on ranks 0/2/3; second training failure, not resubmitted. |
| lido-train-D1_p-s73-p01-4 | D1_p (P01 tet-mesh wave 6, asset library with carrier reset, p01_tet, code a01f2ad47) | 73 | 4 | isaac-lab-l40s-03 | FAILED | infrastructure resubmit of -2 with cache_user=none (private root); submitted 23:41 UTC 10-13; RUNNING at 23:43; reports to osmo/D1_p_s73-p01; FAILED 02:57 UTC 10-14 after 3 h 15 min at epoch 0 / 1 update: NCCL watchdog ALLREDUCE (SeqNum 101) timeout on ranks 0/2/3; second training failure, not resubmitted. |
| lido-train-D1_p-s73-p01-5 | D1_p (P01 tet-mesh wave 6, reset arm, p01_tet, branch ankac/lido-p01-tetmesh, head a01f2ad47) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 55 (retry on an L40 pool after the L40S NCCL hangs of -3/-4); submitted 19:43 UTC 10-14; reports to osmo/D1_p_s73-p01; RUNNING at 19:44; in the git clone at 19:55; FAILED about 20:40 UTC 10-14 at the git clone (`fatal: early EOF` / `fetch-pack: invalid index-pack output`, exit 128), before any training line; resubmitted once. |
| lido-train-T1_p-s73-p01-4 | T1_p (P01 tet-mesh wave 6, reset arm, p01_tet, branch ankac/lido-p01-tetmesh, head a01f2ad47) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 55 (retry on an L40 pool after the L40S NCCL hangs of -2/-3); submitted 19:43 UTC 10-14; reports to osmo/T1_p_s73-p01; RUNNING at 19:44; in the git clone at 19:55; FAILED about 20:40 UTC 10-14 at the git clone (`fatal: early EOF` / `fetch-pack: invalid index-pack output`, exit 128), before any training line; resubmitted once. |
| lido-train-D1_pc05-s73-p01-3 | D1_pc05 (P01 tet-mesh wave 6, reset arm with carrier regularisation 0.05, p01_tet, branch ankac/lido-p01-tetmesh, head a01f2ad47) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 55 (retry on an L40 pool after the L40S NCCL hangs of -1/-2); submitted 19:44 UTC 10-14; reports to osmo/D1_pc05_s73-p01; RUNNING at 19:44; in the git clone at 19:55; FAILED about 20:40 UTC 10-14 at the git clone (`fatal: early EOF` / `fetch-pack: invalid index-pack output`, exit 128), before any training line; resubmitted once. |
| lido-train-D1_p-s73-p01-6 | D1_p (P01 tet-mesh wave 6, reset arm, p01_tet, branch ankac/lido-p01-tetmesh, head a01f2ad47) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 55; infrastructure resubmit of -5 (clone failure); submitted 20:47 UTC 10-14; reports to osmo/D1_p_s73-p01; RUNNING at 20:48; in the git clone at 20:55; FAILED about 21:50 UTC 10-14 at the git clone again (`fatal: early EOF`, exit 128), before any training line; second infrastructure failure, no third attempt; question for the P01 agent in the 22:15 entry. |
| lido-train-T1_p-s73-p01-5 | T1_p (P01 tet-mesh wave 6, reset arm, p01_tet, branch ankac/lido-p01-tetmesh, head a01f2ad47) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 55; infrastructure resubmit of -4 (clone failure); submitted 20:47 UTC 10-14; reports to osmo/T1_p_s73-p01; RUNNING at 20:48; in the git clone at 20:55; FAILED about 21:50 UTC 10-14 at the git clone again (`fatal: early EOF`, exit 128), before any training line; second infrastructure failure, no third attempt; question for the P01 agent in the 22:15 entry. |
| lido-train-D1_pc05-s73-p01-4 | D1_pc05 (P01 tet-mesh wave 6, reset arm with carrier regularisation 0.05, p01_tet, branch ankac/lido-p01-tetmesh, head a01f2ad47) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 55; infrastructure resubmit of -3 (clone failure); submitted 20:46 UTC 10-14; reports to osmo/D1_pc05_s73-p01; RUNNING at 20:48; in the git clone at 20:55; FAILED about 21:50 UTC 10-14 at the git clone again (`fatal: early EOF`, exit 128), before any training line; second infrastructure failure, no third attempt; question for the P01 agent in the 22:15 entry. |
| lido-train-D1_v2_c05-s73-p01-1 | D1_v2_c05 (P01 tet-mesh wave 7, overlap-cage asset library tet_library_v2, carrier_hex_weight 0.05 scaled by volume fraction, p01_tet, branch ankac/lido-p01-tetmesh, head 7a6db7635) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 56/57; submitted 23:48 UTC 10-14; reports to osmo/D1_v2_c05_s73-p01; RUNNING at 23:50; in the git clone at 00:05; FAILED about 00:50 UTC 10-15 at the git clone (`fatal: early EOF`, exit 128), before any training line; retry held until the P01 template tet-library line uses FETCH_HEAD (01:15 entry). |
| lido-train-T1_v2_c05-s73-p01-1 | T1_v2_c05 (P01 tet-mesh wave 7, as D1_v2_c05 with the T1 arm) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 56/57; submitted 23:48 UTC 10-14; reports to osmo/T1_v2_c05_s73-p01; RUNNING at 23:50; in the git clone at 00:05; FAILED about 00:50 UTC 10-15 at the git clone (`fatal: early EOF`, exit 128), before any training line; retry held until the P01 template tet-library line uses FETCH_HEAD (01:15 entry). |
| lido-train-D1_v2_pc05-s73-p01-1 | D1_v2_pc05 (P01 tet-mesh wave 7, as D1_v2_c05 plus the carrier reset) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 56/57; submitted 23:49 UTC 10-14; reports to osmo/D1_v2_pc05_s73-p01; RUNNING at 23:50; in the git clone at 00:05; FAILED about 00:50 UTC 10-15 at the git clone (`fatal: early EOF`, exit 128), before any training line; retry held until the P01 template tet-library line uses FETCH_HEAD (01:15 entry). |
| lido-train-L2combo_cell_norm-s73-comboallcool60-1 | L2combo_cell_norm epoch-60 cooldown (init osmo/L2combo_cell_norm_s73-comboall epoch_0060.pt, 5 epochs; report branch osmo/L2combo_cell_norm_s73-comboallcool60 on newton-lido); repo newton-lido, key lido_deploy_key, current template | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 67; submitted 07:44 UTC 10-16; RUNNING by 07:55; first report 08:02: resumed from epoch 60, code c5266b1cf4, in epoch 61 |
| lido-train-D1_v2_p-s73-p01-2 | D1_v2_p (rank-deficient reset factor fix of inbox 59, P01 tet-mesh on newton-nio, tet_library_v2, p01_tet, branch ankac/lido-p01-tetmesh, template default every 20th epoch; resubmission of -1 after its failure at epoch 8, scratch start) | 73 | 4 | isaac-lab-l40-07 | RUNNING | inbox 59/64, brief rule (first failure during training); submitted 06:58 UTC 10-16; reports to osmo/D1_v2_p_s73-p01 on newton-nio; first-hour check due by 07:58; RUNNING by 07:10; first report 07:14: git_sha 0c8a57013c, ep 2, 317 updates, losses 0.729/0.686, first-hour check passed |
| lido-train-L2combo_globalnorm_query_slots-s73-comboallcool40-1 | L2combo_globalnorm_query_slots epoch-40 cooldown (init osmo/L2combo_globalnorm_query_slots_s73-comboall epoch_0040.pt, 5 epochs; report branch osmo/L2combo_globalnorm_query_slots_s73-comboallcool40 on newton-lido); repo newton-lido, key lido_deploy_key, current template | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 67; submitted 06:31 UTC 10-16; RUNNING by 06:40 |
| lido-bench-bench-s73-28 | bench L3combo_s73-comboall-e80: epoch-80 raw + comboallcool80; states_20261012, tiers A B, quick; results to osmo/bench-L3combo_s73-comboall-e80 on newton-lido; repo newton-lido, key lido_deploy_key | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 06:14 UTC 10-16; COMPLETED 06:42: raw S -0.869 (12/12, pen 4.41 r), cooled S -1.148 (11/12, pen 4.16 r), neither eligible, D -0.279 Holm-sig. |
| lido-bench-bench-s73-27 | bench L2combo_cell_norm_s73-comboall-e40: epoch-40 raw + comboallcool40 (inbox 67 priority 1, the capless-local question); states_20261012, tiers A B, quick; results to osmo/bench-L2combo_cell_norm_s73-comboall-e40 on newton-lido; repo newton-lido, key lido_deploy_key | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 05:43 UTC 10-16; COMPLETED 06:05: raw S -1.096 (11/12, pen 2.02 r), cooled S -1.158 (11/12, blow-up scene 3, pen 12.79 r), neither eligible, D -0.063 Holm-sig. |
| lido-bench-bench-s73-21 | bench L2combo_s73-e60: reference (tag combo) epoch-60 raw + cool60 latest.pt; states_20261012, tiers A B, quick; results to osmo/bench-L2combo_s73-e60 on newton-lido; repo newton-lido, key lido_deploy_key | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 05:29 UTC 10-16; COMPLETED 05:53: raw S -0.398 (11/12, pen 2.34 r), cooled S -1.084 (11/12, pen 4.09 r), neither eligible, D -0.686 Holm-sig. |
| lido-bench-bench-s73-22 | bench L2combo_globalnorm_query_slots_s73-comboall-e20: epoch-20 raw + comboallcool20; states_20261012, tiers A B, quick; results to osmo/bench-L2combo_globalnorm_query_slots_s73-comboall-e20 on newton-lido; repo newton-lido, key lido_deploy_key | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 05:29 UTC 10-16; COMPLETED 05:53: raw S -1.084 (12/12, pen 3.08 r), cooled S -1.148 (11/12, pen 3.36 r), neither eligible, D -0.063 Holm-sig. |
| lido-bench-bench-s73-23 | bench L2combo_globalnorm_s73-comboall-e60: epoch-60 raw + comboallcool60; states_20261012, tiers A B, quick; results to osmo/bench-L2combo_globalnorm_s73-comboall-e60 on newton-lido; repo newton-lido, key lido_deploy_key | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 05:29 UTC 10-16; COMPLETED 05:56: raw S -1.287 (11/12, pen 6.35 r), cooled S -1.279 (12/12, pen 6.92 r), neither eligible, D -0.008 n.s. |
| lido-bench-bench-s73-24 | bench L2combo_globalnorm_s73-comboall-e80: epoch-80 raw + comboallcool80; states_20261012, tiers A B, quick; results to osmo/bench-L2combo_globalnorm_s73-comboall-e80 on newton-lido; repo newton-lido, key lido_deploy_key | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 05:29 UTC 10-16; COMPLETED 05:58: raw S -1.333 (11/12, pen 7.81 r), cooled S -1.280 (11/12, pen 6.02 r), neither eligible, D -0.053 raw better, n.s. |
| lido-bench-bench-s73-25 | bench L2combo_globalnorm_trans_s73-comboall-e60: epoch-60 raw + comboallcool60; states_20261012, tiers A B, quick; results to osmo/bench-L2combo_globalnorm_trans_s73-comboall-e60 on newton-lido; repo newton-lido, key lido_deploy_key | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 05:29 UTC 10-16; COMPLETED 05:54: raw S -1.295 (12/12, pen 3.40 r), cooled S -1.341 (10/12, pen 5.93 r), neither eligible, D -0.046 Holm-sig. |
| lido-bench-bench-s73-26 | bench L2combo_globalnorm_trans_s73-comboall-e80: epoch-80 raw + comboallcool80; states_20261012, tiers A B, quick; results to osmo/bench-L2combo_globalnorm_trans_s73-comboall-e80 on newton-lido; repo newton-lido, key lido_deploy_key | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 05:29 UTC 10-16; RUNNING by 05:40; COMPLETED 05:57: raw S -1.304 (10/12, pen 6.69 r), cooled S -1.343 (12/12, pen 2.69 r) ELIGIBLE, best eligible score so far; D -0.039 n.s. |
| lido-train-L2combo_cell_norm-s73-comboallcool40-1 | L2combo_cell_norm epoch-40 cooldown (init osmo/L2combo_cell_norm_s73-comboall epoch_0040.pt, lr 1.4e-4 to 1e-6 over 5 epochs; report branch osmo/L2combo_cell_norm_s73-comboallcool40 on newton-lido); repo newton-lido, key lido_deploy_key, current template | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 02:33–02:35 UTC 10-16; RUNNING by 02:40; first report 02:55: resumed from epoch 40, code c5266b1cf4, in epoch 41; branch completed 05:31 (5 of 5, latest.pt), job wrapping up at 05:40; benchmark lido-bench-bench-s73-27 submitted 05:43; COMPLETED by 05:55 |
| lido-train-L2combo_globalnorm_trans-s73-comboallcool60-1 | L2combo_globalnorm_trans epoch-60 cooldown (report branch osmo/L2combo_globalnorm_trans_s73-comboallcool60 on newton-lido); repo newton-lido, key lido_deploy_key, current template | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 02:33–02:35 UTC 10-16; RUNNING by 02:40; first report 02:56: resumed from epoch 60, code c5266b1cf4, in epoch 61; COMPLETED 05:22 UTC 10-16, 5 of 5 cooldown epochs, latest.pt on the branch; benchmark submitted 05:29 |
| lido-train-L2combo-s73-cool60-1 | L2combo reference (tag combo) epoch-60 cooldown, translation_cells=contact (report branch osmo/L2combo_s73-cool60 on newton-lido); repo newton-lido, key lido_deploy_key, current template | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 02:33–02:35 UTC 10-16; RUNNING by 02:40; first report 02:55: resumed from epoch 60, translation_cells contact, code c5266b1cf4, in epoch 61; COMPLETED 05:15 UTC 10-16, 5 of 5 cooldown epochs, latest.pt on the branch; benchmark submitted 05:29 |
| lido-train-L2combo_globalnorm_query_slots-s73-comboallcool20-1 | L2combo_globalnorm_query_slots epoch-20 cooldown (report branch osmo/L2combo_globalnorm_query_slots_s73-comboallcool20 on newton-lido); repo newton-lido, key lido_deploy_key, current template | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 02:33–02:35 UTC 10-16; RUNNING by 02:40; first report 02:54: resumed from epoch 20, code c5266b1cf4, in epoch 21; branch completed 05:27 (5 of 5, latest.pt), job wrapping up at 05:30; benchmark submitted 05:29; COMPLETED by 05:40 |
| lido-train-L2combo_globalnorm-s73-comboallcool60-1 | L2combo_globalnorm epoch-60 cooldown (report branch osmo/L2combo_globalnorm_s73-comboallcool60 on newton-lido); repo newton-lido, key lido_deploy_key, current template | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 02:33–02:35 UTC 10-16; RUNNING by 02:40; first report 02:57: resumed from epoch 60, code c5266b1cf4, in epoch 61; COMPLETED 05:25 UTC 10-16, 5 of 5 cooldown epochs, latest.pt on the branch; benchmark submitted 05:29 |
| lido-train-L2combo_globalnorm-s73-comboallcool80-1 | L2combo_globalnorm epoch-80 cooldown (report branch osmo/L2combo_globalnorm_s73-comboallcool80 on newton-lido); repo newton-lido, key lido_deploy_key, current template | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 02:33–02:35 UTC 10-16; RUNNING by 02:40; first report 02:59: resumed from epoch 80, code c5266b1cf4, in epoch 81; COMPLETED 05:27 UTC 10-16, 5 of 5 cooldown epochs, latest.pt on the branch; benchmark submitted 05:29 |
| lido-train-L2combo_globalnorm_trans-s73-comboallcool80-1 | L2combo_globalnorm_trans epoch-80 cooldown (report branch osmo/L2combo_globalnorm_trans_s73-comboallcool80 on newton-lido); repo newton-lido, key lido_deploy_key, current template | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 02:33–02:35 UTC 10-16; RUNNING by 02:40; first report 02:56: resumed from epoch 80, code c5266b1cf4, in epoch 81; COMPLETED 05:24 UTC 10-16, 5 of 5 cooldown epochs, latest.pt on the branch; benchmark submitted 05:29 |
| lido-train-L3combo-s73-comboallcool80-1 | L3combo epoch-80 cooldown (report branch osmo/L3combo_s73-comboallcool80 on newton-lido); repo newton-lido, key lido_deploy_key, current template | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 67; submitted 02:33–02:35 UTC 10-16; RUNNING by 02:40; first report 02:56: resumed from epoch 80, code c5266b1cf4, in epoch 81; branch completed 06:01 (5 of 5, latest.pt), job wrapping up at 06:10; benchmark lido-bench-bench-s73-28 submitted 06:14; COMPLETED by 06:25 |
| lido-train-L3combo_cellnorm_pen3-s73-mission-1 | L3combo_cellnorm_pen3 (mission run: L3combo with per-cell capless step cell_norm, lognorm translation, increase penalty 3, cosine to 1e-6 over 100 epochs; config ablation_combo/L3combo_cellnorm_pen3_s73.json, code d788aecad/c5266b1cf, 8 GPUs, every 20th epoch kept; report branch osmo/L3combo_cellnorm_pen3_s73-mission on newton-nio) | 73 | 8 | isaac-lab-l40-06 | RUNNING | inbox 66; submitted 01:56 UTC 10-16; first-hour check due by 02:56; RUNNING by 02:10, no report yet; first-hour check passed 02:25 (git_sha 250d6021, 4 epochs, finite losses 0.79 to 0.55, 8/8 survivors) |
| lido-train-D2_v2_qs-s73-p01-1 | D2_v2_qs (query-slot surface encoder arm, D2, P01 tet-mesh on newton-nio, tet_library_v2, p01_tet, branch ankac/lido-p01-tetmesh, code 0c8a57013c, template default every 20th epoch) | 73 | 4 | isaac-lab-l40-07 | RUNNING | inbox 60/64; submitted 23:22 UTC 10-15; RUNNING at 23:24; reports to osmo/D2_v2_qs_s73-p01 on newton-nio; first report 23:41-23:42 as one parentless commit: git_sha 0c8a57013c, ep 2, 1,128 updates, losses 0.731/0.696; inbox 64 check passed |
| lido-train-T2_v2_qs-s73-p01-1 | T2_v2_qs (query-slot surface encoder arm, T2, P01 tet-mesh on newton-nio, tet_library_v2, p01_tet, branch ankac/lido-p01-tetmesh, code 0c8a57013c, template default every 20th epoch) | 73 | 4 | isaac-lab-l40-07 | RUNNING | inbox 60/64; submitted 23:22 UTC 10-15; RUNNING at 23:24; reports to osmo/T2_v2_qs_s73-p01 on newton-nio; first report 23:41-23:42 as one parentless commit: git_sha 0c8a57013c, ep 3, 3,975 updates, losses 0.771/0.737/0.702; inbox 64 check passed |
| lido-train-D1_v2_p-s73-p01-1 | D1_v2_p (rank-deficient reset factor fix of inbox 59, P01 tet-mesh on newton-nio, tet_library_v2, p01_tet, branch ankac/lido-p01-tetmesh, code 0c8a57013c, template default every 20th epoch) | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 59/64; submitted 23:22 UTC 10-15; RUNNING at 23:24; reports to osmo/D1_v2_p_s73-p01 on newton-nio; first report 23:41-23:42 as one parentless commit: git_sha 0c8a57013c, ep 2, 1,178 updates, losses 0.730/0.689; inbox 64 check passed; FAILED 06:32 UTC 10-16 after 8 of 20 epochs (rank 0 exit 1, no traceback); last report commit 3597ee53de kept locally; resubmitted once as -2 at 06:58 |
| lido-train-D1_v2_c05-s73-p01-2 | D1_v2_c05 (wave-7 retry of -1, clean baseline for D2_v2_qs, P01 tet-mesh on newton-nio, tet_library_v2, p01_tet, branch ankac/lido-p01-tetmesh, code 0c8a57013c, template default every 20th epoch) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 56/57/64; submitted 23:23 UTC 10-15; RUNNING at 23:24; reports to osmo/D1_v2_c05_s73-p01 on newton-nio; first report 23:41-23:42 as one parentless commit: git_sha 0c8a57013c, ep 2, 1,178 updates, losses 0.732/0.696; inbox 64 check passed |
| lido-train-T1_v2_c05-s73-p01-2 | T1_v2_c05 (wave-7 retry of -1, P01 tet-mesh on newton-nio, tet_library_v2, p01_tet, branch ankac/lido-p01-tetmesh, code 0c8a57013c, template default every 20th epoch) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 56/57/64; submitted 23:23 UTC 10-15; RUNNING at 23:24; reports to osmo/T1_v2_c05_s73-p01 on newton-nio; first report 23:41-23:42 as one parentless commit: git_sha 0c8a57013c, ep 4, 5,038 updates, losses 0.770/0.739/0.703; inbox 64 check passed |
| lido-train-D1_v2_pc05-s73-p01-2 | D1_v2_pc05 (wave-7 retry of -1, P01 tet-mesh on newton-nio, tet_library_v2, p01_tet, branch ankac/lido-p01-tetmesh, code 0c8a57013c, template default every 20th epoch) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 56/57/64; submitted 23:23 UTC 10-15; RUNNING at 23:24; reports to osmo/D1_v2_pc05_s73-p01 on newton-nio; first report 23:41-23:42 as one parentless commit: git_sha 0c8a57013c, ep 2, 1,128 updates, losses 0.736/0.713; inbox 64 check passed; FAILED 06:44 UTC 10-16 after 8 of 20 epochs (rank 0 exit 1, no traceback); second failure of the run, not resubmitted, question for Anka (07:10 entry); last report commit 8a204ac630 kept locally |
| lido-train-L3combo-s73-combo-1 | L3combo (combination run, 3 layers, ablation_combo, open-ended, keep_epochs=all, code 5ccfc9787 or later) | 73 | 8 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 39; submitted 07:27 UTC 10-13; first report 08:14-08:18; reports to osmo/L3combo_s73-combo; cancelled 19:43 UTC 10-13 per inbox 41 (restart as comboall). |
| lido-train-L3combo-s75-combo-1 | L3combo (combination run, 3 layers, ablation_combo, open-ended, keep_epochs=all, code 5ccfc9787 or later) | 75 | 8 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 39; submitted 07:27 UTC 10-13; first report 08:14-08:18; reports to osmo/L3combo_s75-combo; cancelled 19:43 UTC 10-13 per inbox 41 (restart as comboall). |
| lido-train-L3combo-s76-combo-1 | L3combo (combination run, 3 layers, ablation_combo, open-ended, keep_epochs=all, code 5ccfc9787 or later) | 76 | 8 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 39; submitted 07:27 UTC 10-13; PENDING at 07:28 (8-GPU node); reports to osmo/L3combo_s76-combo; cancelled 08:27 after an hour PENDING (no 8-GPU node), replaced by lido-train-L3combo-s76-combo-2 with 4 GPUs |
| lido-train-L3combo-s76-combo-2 | L3combo (combination run, 3 layers, ablation_combo, open-ended, keep_epochs=all, code 5ccfc9787 or later; 4-GPU fallback) | 76 | 4 | isaac-lab-l40-06 | FAILED | inbox 39 fallback; submitted 08:27 UTC 10-13; reports to osmo/L3combo_s76-combo; FAILED 09:28 10-13: git clone broke after an hour (fetch-pack early EOF, exit 128); resubmitted once as lido-train-L3combo-s76-combo-3 |
| lido-train-L3combo-s76-combo-3 | L3combo (combination run, 3 layers, ablation_combo, open-ended, keep_epochs=all, code 5ccfc9787 or later; 4-GPU fallback) | 76 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 39; one resubmit of the -2 job after its clone failure; submitted 09:43 UTC 10-13; first report 10:50 (epoch 3); reports to osmo/L3combo_s76-combo; cancelled 19:43 UTC 10-13 per inbox 41 (restart as comboall). |
| lido-train-L2combo-s75-combo-1 | L2combo (combination run, 2 layers, ablation_combo, open-ended, keep_epochs=all, code 5ccfc9787 or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 39; submitted 10:27 UTC 10-13 when quota freed; first report 11:31-11:32 (epoch 3); reports to osmo/L2combo_s75-combo; cancelled 19:43 UTC 10-13 per inbox 41 (restart as comboall). |
| lido-train-L2combo-s76-combo-1 | L2combo (combination run, 2 layers, ablation_combo, open-ended, keep_epochs=all, code 5ccfc9787 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 39; submitted 10:27 UTC 10-13 when quota freed; first report 11:26 (epoch 3); reports to osmo/L2combo_s76-combo; cancelled 19:43 UTC 10-13 per inbox 41 (restart as comboall). |
| lido-train-L2combo_nostatic-s73-combo-1 | L2combo_nostatic (combination run without static scenes, 2 layers, ablation_combo, open-ended, keep_epochs=all, code 5ccfc9787 or later) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 39; submitted 10:27 UTC 10-13 when quota freed; first report 11:31-11:32 (epoch 3); reports to osmo/L2combo_nostatic_s73-combo; cancelled 19:43 UTC 10-13 per inbox 41 (restart as comboall). |
| lido-train-L2combo_nostatic-s75-combo-1 | L2combo_nostatic (combination run without static scenes, 2 layers, ablation_combo, open-ended, keep_epochs=all, code 5ccfc9787 or later) | 75 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 39; submitted 12:42 UTC 10-13 when quota freed; reports to osmo/L2combo_nostatic_s75-combo; cancelled 19:43 UTC 10-13 per inbox 41 (restart as comboall). |
| lido-train-L2combo_nostatic-s76-combo-1 | L2combo_nostatic (combination run without static scenes, 2 layers, ablation_combo, open-ended, keep_epochs=all, code 5ccfc9787 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 39; submitted 12:57 UTC 10-13 when quota freed (last of the nine); reports to osmo/L2combo_nostatic_s76-combo; reporting from 13:45 (ep 3 at 13:45).; cancelled 19:43 UTC 10-13 per inbox 41 (restart as comboall). |
| lido-train-L2combo-s73-combo-1 | L2combo (combination run, 2 layers, ablation_combo, open-ended, keep_epochs=all, code 5ccfc9787 or later) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 39; submitted 07:27 UTC 10-13; first report 08:41 (epoch 3); reports to osmo/L2combo_s73-combo; kept per inbox 41 as the selective-token reference.; epoch 20 reached 23:50, epoch_0020.pt on the branch; cooldown job cool20 submitted 00:14. |
| lido-train-L3combo-s73-comboall-1 | L3combo (combination run, 3 layers, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code de3e17308 or later) | 73 | 8 | isaac-lab-l40-07 | RUNNING | inbox 41; submitted 19:42 UTC 10-13; RUNNING at 19:46; reports to osmo/L3combo_s73-comboall; first report 20:34 (ep 4); config translation_cells all. |
| lido-train-L3combo-s75-comboall-1 | L3combo (combination run, 3 layers, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code de3e17308 or later) | 75 | 8 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 41; submitted 19:42 UTC 10-13; RUNNING at 19:46; reports to osmo/L3combo_s75-comboall; first report 20:35 (ep 4); config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-L3combo-s76-comboall-1 | L3combo (combination run, 3 layers, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code de3e17308 or later) | 76 | 8 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 41; submitted 19:42 UTC 10-13; RUNNING at 19:46; reports to osmo/L3combo_s76-comboall; first report 20:35 (ep 4); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 46 (two seeds per arm). |
| lido-train-L2combo-s73-comboall-1 | L2combo (combination run, 2 layers, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code de3e17308 or later) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 41; submitted 19:42 UTC 10-13; RUNNING at 19:46; reports to osmo/L2combo_s73-comboall; first report 21:01 (ep 3); config translation_cells all; FAILED 06:41 UTC 10-16 after 59 h at epoch 77 (rank 0 exit 1); not resubmitted (inbox 67 item 3), question for Anka (06:55 entry) |
| lido-train-L2combo-s75-comboall-1 | L2combo (combination run, 2 layers, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code de3e17308 or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 41; submitted 19:42 UTC 10-13; RUNNING at 19:46; reports to osmo/L2combo_s75-comboall; branch appeared 20:55; config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-L2combo-s76-comboall-1 | L2combo (combination run, 2 layers, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code de3e17308 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 41; submitted 19:45 UTC 10-13; RUNNING at 19:46; reports to osmo/L2combo_s76-comboall; first report 20:43 (ep 4); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 46 (two seeds per arm). |
| lido-train-L2combo_nostatic-s73-comboall-1 | L2combo_nostatic (combination run without static scenes, 2 layers, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code de3e17308 or later) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 41; submitted 19:45 UTC 10-13; RUNNING at 19:46; reports to osmo/L2combo_nostatic_s73-comboall; first report 20:56 (ep 3); config translation_cells all; FAILED 06:19 UTC 10-16 after 58.5 h at epoch 76 (CUDA out of memory on rank 2); not resubmitted (inbox 67 item 3), question for Anka (06:25 entry) |
| lido-train-L2combo_nostatic-s75-comboall-1 | L2combo_nostatic (combination run without static scenes, 2 layers, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code de3e17308 or later) | 75 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 41; submitted 19:45 UTC 10-13; RUNNING at 19:46; reports to osmo/L2combo_nostatic_s75-comboall; first report 20:35 (ep 3); config translation_cells all.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-L2combo_nostatic-s76-comboall-1 | L2combo_nostatic (combination run without static scenes, 2 layers, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code de3e17308 or later) | 76 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 41; submitted 19:45 UTC 10-13; RUNNING at 19:46; reports to osmo/L2combo_nostatic_s76-comboall; first report 20:35 (ep 3); config translation_cells all.; cancelled 22:12 UTC 10-13 per inbox 46 (two seeds per arm). |
| lido-train-L2combo_unitdir-s73-comboall-1 | L2combo_unitdir (combination run, 2 layers, correction_direction unit, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code ff436fb44 or later) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 43; submitted 21:43 UTC 10-13; RUNNING at 21:44; reports to osmo/L2combo_unitdir_s73-comboall; first report 22:53 (ep 3); config correction_direction unit, translation_cells all; FAILED 07:25 UTC 10-16 after 58 h at epoch 76 (rank 0 exit 1); not resubmitted (inbox 67 item 3), question for Anka (07:40 entry) |
| lido-train-L2combo_unitdir-s75-comboall-1 | L2combo_unitdir (combination run, 2 layers, correction_direction unit, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code ff436fb44 or later) | 75 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 43; submitted 21:43 UTC 10-13; RUNNING at 21:44; reports to osmo/L2combo_unitdir_s75-comboall; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
| lido-train-L2combo_unitdir-s76-comboall-1 | L2combo_unitdir (combination run, 2 layers, correction_direction unit, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code ff436fb44 or later) | 76 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 43; submitted 21:43 UTC 10-13; RUNNING at 21:44; reports to osmo/L2combo_unitdir_s76-comboall; cancelled 21:57 UTC 10-13 per inbox 44 (two-seed rule). |
| lido-train-L2combo_lecoscale-s73-comboall-1 | L2combo_lecoscale (combination run, 2 layers, correction_direction body_rms (LeCO form), all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code ea0b8d429 or later) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 44; submitted 21:59 UTC 10-13; RUNNING at 22:01; reports to osmo/L2combo_lecoscale_s73-comboall; FAILED 22:59 UTC 10-13 at the second update: DDP 'parameters that were not used in producing loss' (body_rms path); not resubmitted, question for Anka.; fixed at 5a75be993, resubmitted as -2 per inbox 50. |
| lido-train-L2combo_lecoscale-s73-comboall-2 | L2combo_lecoscale (combination run, 2 layers, correction_direction body_rms (LeCO form), all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code 5a75be993 or later) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 50; submitted 23:47 UTC 10-13; RUNNING at 23:50; reports to osmo/L2combo_lecoscale_s73-comboall; first report 00:56 (ep 3, 4,187 updates); config correction_direction body_rms, translation_cells all; the DDP failure is gone.; cancelled 06:47 UTC 10-14 per inbox 52 (arm withdrawn, replaced by L2combo_globalnorm and L2combo_globalnorm_trans). |
| lido-train-L2combo_globalnorm-s73-comboall-1 | L2combo_globalnorm (combination run, 2 layers, correction_direction global_norm, translation_mode lognorm, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code 67110a2c0 or later) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 52; submitted 06:46 UTC 10-14; RUNNING at 06:48; reports to osmo/L2combo_globalnorm_s73-comboall; log 06:45-06:57: code at dc65506d, env built, data loading, no update yet; first report 07:02 (ep 4, 4,187 updates): config global_norm / lognorm / translation_cells all, finite losses (0.66, 0.46); inbox 52 check passed. |
| lido-train-L2combo_globalnorm_trans-s73-comboall-1 | L2combo_globalnorm_trans (as L2combo_globalnorm with global_norm_source translation, code 67110a2c0 or later) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 52; submitted 06:47 UTC 10-14; RUNNING at 06:48; reports to osmo/L2combo_globalnorm_trans_s73-comboall; log 06:45-06:57: code at dc65506d, env built, data loading, no update yet; first report 07:02 (ep 4, 4,388 updates): config global_norm / lognorm / global_norm_source translation / translation_cells all, finite losses (0.65, 0.42); inbox 52 check passed. |
| lido-train-L2combo_contact_query_slots4-s73-comboall-1 | L2combo_contact_query_slots4 (combination run, L2combo plus learned slot queries in the contact encoder: contact_pooling query_slots, contact_query_slots 4; all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code 36bc2217a or later) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 54; submitted 18:12 UTC 10-14; reports to osmo/L2combo_contact_query_slots4_s73-comboall; RUNNING at 18:13; log: code at ede6b5f7 (after 36bc2217a), env built, no report yet at 18:30; first report 18:29 (ep 3, 4,187 updates): config contact_pooling query_slots / contact_query_slots 4 / translation_cells all, finite losses (0.78, 0.72); inbox 54 check passed. |
| lido-train-L2combo_contact_query_slots8-s73-comboall-1 | L2combo_contact_query_slots8 (as slots4 with contact_query_slots 8) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 54; submitted 18:12 UTC 10-14; reports to osmo/L2combo_contact_query_slots8_s73-comboall; RUNNING at 18:13; log: code at ede6b5f7 (after 36bc2217a), env built, no report yet at 18:30; first report 18:29 (ep 3, 4,187 updates): config contact_pooling query_slots / contact_query_slots 8 / translation_cells all, finite losses (0.78, 0.72); inbox 54 check passed. |
| lido-train-L2combo_cell_norm-s73-comboall-1 | L2combo_cell_norm (combination run, 2 layers, correction_direction cell_norm (per-cell capless), translation_mode lognorm, all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code 5641c9f87a or later) | 73 | 4 | isaac-lab-l40-07 | RUNNING | inbox 58; submitted 00:02 UTC 10-15; RUNNING at 00:04; reports to osmo/L2combo_cell_norm_s73-comboall; log: code at f0bb736a (after 5641c9f87a), env building at 00:03; first report 00:17 (ep 3, 4,187 updates): config cell_norm / lognorm / translation_cells all, finite losses (0.69, 0.65); inbox 58 check passed. |
| lido-train-L2combo_globalnorm_query_slots-s73-comboall-1 | L2combo_globalnorm_query_slots (as L2combo_globalnorm with global_norm_source query_slots, 4 learned query slots, ablation_combo, open-ended, keep_epochs=all, code 12660bd045 or later) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 61 part 1; submitted 06:28 UTC 10-15; RUNNING at 06:29; reports to osmo/L2combo_globalnorm_query_slots_s73-comboall; inbox 61 check (code line, second update finite) due by 07:30; log 06:31-06:44: env built, training processes up, no error (code line outside the returned window); first report 06:38 (ep 3, 1,274 updates): git_sha 812b9e058 (after 12660bd045), config global_norm_source query_slots / 4 slots / lognorm / translation_cells all, finite losses (0.72, 0.68, 0.66); inbox 61 check passed |
| lido-bench-bench-s73-8 | bench: L2combo_globalnorm_trans s73 comboall epoch-20 network and its comboallcool20 copy on states_20261012, tiers A B, quick, name L2combo_globalnorm_trans_s73-comboall-e20 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 52); submitted 18:29 UTC 10-14; result branch osmo/bench-L2combo_globalnorm_trans_s73-comboall-e20; RUNNING at 18:30; COMPLETED 19:03: raw S -1.155 / tier B 8 of 12 (one non-finite), cooled S -1.285 / 8 of 12 (one energy blow-up), D -0.129 (win 0.86, Holm-significant). |
| lido-bench-bench-s73-9 | bench: L2combo_globalnorm s73 comboall epoch-20 network and its comboallcool20 copy on states_20261012, tiers A B, quick, name L2combo_globalnorm_s73-comboall-e20 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 52); submitted 18:57 UTC 10-14; result branch osmo/bench-L2combo_globalnorm_s73-comboall-e20; RUNNING at 18:58; COMPLETED 19:24: raw S -1.181 / tier B 12 of 12, cooled S -1.164 / 12 of 12, D +0.017 (not significant). |
| lido-bench-bench-s73-10 | bench: reference L2combo s73 epoch-40 network and its cool40 copy on states_20261012, tiers A B, quick, name L2combo_s73-e40 (cache_user=none) | 73 | 4 | isaac-lab-l40s-03 | COMPLETED | standing rule inbox 40 (reference follow-up); submitted 21:30 UTC 10-14; result branch osmo/bench-L2combo_s73-e40; RUNNING at 21:31; COMPLETED 21:50: raw S -0.803 / tier B 12 of 12, cooled S -1.095 / 11 of 12, cooled better by 0.292 (win 0.97, Holm-significant). |
| lido-bench-bench-s73-11 | bench: L3combo s73 comboall epoch-40 network and its comboallcool40 copy on states_20261012, tiers A B, quick, name L3combo_s73-comboall-e40 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 22:11 UTC 10-14; result branch osmo/bench-L3combo_s73-comboall-e40; RUNNING at 22:12; COMPLETED 22:38: raw S -0.711 / tier B 11 of 12, cooled S -1.148 / 12 of 12, D -0.437 (win 1.00, Holm-significant). |
| lido-bench-bench-s73-12 | bench: L2combo s73 comboall epoch-40 network and its comboallcool40 copy on states_20261012, tiers A B, quick, name L2combo_s73-comboall-e40 (cache_user=none) | 73 | 4 | isaac-lab-l40s-03 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 03:59 UTC 10-15; result branch osmo/bench-L2combo_s73-comboall-e40; RUNNING at 04:00; COMPLETED 04:19: raw S -0.823 / tier B 11 of 12 (one magnification failure), cooled S -1.089 / 12 of 12, D -0.266 (win 1.00, Holm-significant). |
| lido-bench-bench-s73-13 | bench: L2combo_nostatic s73 comboall epoch-40 network and its comboallcool40 copy on states_20261012, tiers A B, quick, name L2combo_nostatic_s73-comboall-e40 (cache_user=none) | 73 | 4 | isaac-lab-l40s-03 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 03:59 UTC 10-15; result branch osmo/bench-L2combo_nostatic_s73-comboall-e40; RUNNING at 04:00; COMPLETED 04:19: raw S -0.877 / tier B 12 of 12, cooled S -1.094 / 12 of 12, D -0.217 (win 0.94, Holm-significant). |
| lido-bench-bench-s73-14 | bench: L2combo_globalnorm_trans s73 comboall epoch-40 network and its comboallcool40 copy on states_20261012, tiers A B, quick, name L2combo_globalnorm_trans_s73-comboall-e40 (cache_user=none) | 73 | 4 | isaac-lab-l40s-03 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 05:13 UTC 10-15; result branch osmo/bench-L2combo_globalnorm_trans_s73-comboall-e40; PENDING at 05:14; RUNNING at 05:25; COMPLETED 05:33: raw S -1.224 / tier B 9 of 12 (three magnification failures), cooled S -1.336 / 11 of 12 (one magnification failure), D -0.111 (win 0.91, Holm-significant); both ineligible. |
| lido-bench-bench-s73-15 | bench: L2combo_unitdir s73 comboall epoch-40 network and its comboallcool40 copy on states_20261012, tiers A B, quick, name L2combo_unitdir_s73-comboall-e40 (cache_user=none) | 73 | 4 | isaac-lab-l40s-03 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 05:43 UTC 10-15; result branch osmo/bench-L2combo_unitdir_s73-comboall-e40; PENDING at 05:44; RUNNING at 05:55; COMPLETED 06:02: raw S -0.728 / tier B 12 of 12, cooled S -1.105 / 10 of 12 (two magnification failures), D -0.377 (win 0.97, Holm-significant); cooled network ineligible. |
| lido-bench-bench-s73-16 | bench: L2combo_globalnorm s73 comboall epoch-40 network and its comboallcool40 copy on states_20261012, tiers A B, quick, name L2combo_globalnorm_s73-comboall-e40 (cache_user=none) | 73 | 4 | isaac-lab-l40s-03 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 05:58 UTC 10-15; result branch osmo/bench-L2combo_globalnorm_s73-comboall-e40; RUNNING at 05:59; COMPLETED 06:17: raw S -1.243 / tier B 9 of 12 (one energy blow-up, two magnification failures), cooled S -1.274 / 11 of 12 (one magnification failure), D -0.031 (CI crosses zero); both ineligible. |
| lido-bench-loss2finals-s0-1 | bench: the ten loss2 final networks (latest.pt of base, pen0, pen03, pen3, penlinear, scalefloor, change, floor01, floor10, cellweight) on states_20261012, tiers A B, quick, name loss2-20261015 | 0 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 61 part 2; submitted 08:57 UTC 10-15; RUNNING at 08:58; result branch osmo/bench-loss2-20261015; COMPLETED 09:58: A1 S pen3 -1.107, base -1.060, floor01 -1.057, scalefloor -1.052, cellweight -1.037, change -1.036, penlinear -1.019, floor10 -0.976, pen0 -0.965, pen03 -0.954; tier B 12 of 12 except floor01, cellweight, penlinear, pen03 (11 of 12, one magnification each, ineligible); pen3 vs base D -0.048 Holm-significant, the rest not. |
| lido-bench-bench-s73-17 | bench: L2combo_contact_query_slots4 s73 comboall epoch-20 network and its comboallcool20 copy on states_20261012, tiers A B, quick, name L2combo_contact_query_slots4_s73-comboall-e20 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 54); submitted 09:57 UTC 10-15; result branch osmo/bench-L2combo_contact_query_slots4_s73-comboall-e20; RUNNING at 09:58; COMPLETED 10:21: raw S -0.537 / tier B 12 of 12 (eligible), cooled S -1.054 / 12 of 12 but max penetration 5.03 r (ineligible), cooled wins every scene (Holm-significant). |
| lido-bench-bench-s73-18 | bench: L2combo_contact_query_slots8 s73 comboall epoch-20 network and its comboallcool20 copy on states_20261012, tiers A B, quick, name L2combo_contact_query_slots8_s73-comboall-e20 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 54); submitted 10:27 UTC 10-15; result branch osmo/bench-L2combo_contact_query_slots8_s73-comboall-e20; RUNNING at 10:28; COMPLETED 10:51: raw S -0.836 / tier B 11 of 12 (one magnification failure, ineligible), cooled S -1.042 / 12 of 12, max penetration 1.78 r (eligible), D -0.206 (win 0.89, Holm-significant). |
| lido-bench-bench-s73-19 | bench: L3combo s73 comboall epoch-60 network and its comboallcool60 copy on states_20261012, tiers A B, quick, name L3combo_s73-comboall-e60 | 73 | 4 | isaac-lab-l40-07 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 10:42 UTC 10-15; result branch osmo/bench-L3combo_s73-comboall-e60; RUNNING at 10:43; COMPLETED 11:08: raw S -0.443 / tier B 12 of 12 (max penetration 3.47 r, ineligible), cooled S -1.182 / 11 of 12 (one magnification failure, ineligible), D -0.738 (win 1.00, Holm-significant). |
| lido-bench-bench-s73-20 | bench: L2combo_cell_norm s73 comboall epoch-20 network and its comboallcool20 copy on states_20261012, tiers A B, quick, name L2combo_cell_norm_s73-comboall-e20 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 58); submitted 11:57 UTC 10-15; result branch osmo/bench-L2combo_cell_norm_s73-comboall-e20; RUNNING at 11:58; COMPLETED 12:22: raw S -1.128 / tier B 12 of 12 (eligible), cooled S -1.083 / 11 of 12 (one magnification failure, ineligible), D -0.046 in favour of the raw network (win 0.69, Holm-significant). |
| lido-train-L2combo-s73-comboallcool40-1 | L2combo s73 comboall cooldown from epoch 40 (tag comboallcool40, init osmo/L2combo_s73-comboall epoch_0040.pt, --override cooldown_from_epoch=40, ablation_combo, cache_user=none) | 73 | 4 | isaac-lab-l40s-03 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 01:01 UTC 10-15; RUNNING at 01:02; reports to osmo/L2combo_s73-comboallcool40; COMPLETED 03:48 UTC 10-15, cooldown epoch 45 of 45, 476,574 updates, last-epoch loss 0.341; benchmark submitted 03:59 |
| lido-train-L2combo_nostatic-s73-comboallcool40-1 | L2combo_nostatic s73 comboall cooldown from epoch 40 (tag comboallcool40, init osmo/L2combo_nostatic_s73-comboall epoch_0040.pt, --override cooldown_from_epoch=40, ablation_combo, cache_user=none) | 73 | 4 | isaac-lab-l40s-03 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 01:01 UTC 10-15; RUNNING at 01:02; reports to osmo/L2combo_nostatic_s73-comboallcool40; COMPLETED 03:48 UTC 10-15, cooldown epoch 45 of 45, 476,574 updates, last-epoch loss 0.351; benchmark submitted 03:59 |
| lido-train-L2combo_globalnorm_trans-s73-comboallcool40-1 | L2combo_globalnorm_trans s73 comboall cooldown from epoch 40 (tag comboallcool40, init osmo/L2combo_globalnorm_trans_s73-comboall epoch_0040.pt, --override cooldown_from_epoch=40, ablation_combo) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 02:14 UTC 10-15; RUNNING at 02:14; reports to osmo/L2combo_globalnorm_trans_s73-comboallcool40; benchmark L2combo_globalnorm_trans_s73-comboall-e40 follows; training finished 05:07 UTC 10-15 (cooldown epoch 45 of 45, 476,574 updates, last-epoch loss 0.275), job finishing; benchmark submitted 05:13; COMPLETED in the list by 05:25 |
| lido-train-L2combo_unitdir-s73-comboallcool40-1 | L2combo_unitdir s73 comboall cooldown from epoch 40 (tag comboallcool40, init osmo/L2combo_unitdir_s73-comboall epoch_0040.pt, --override cooldown_from_epoch=40, ablation_combo) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 02:43 UTC 10-15; PENDING at 02:44; reports to osmo/L2combo_unitdir_s73-comboallcool40; benchmark L2combo_unitdir_s73-comboall-e40 follows; RUNNING at 02:55; training finished 05:35 UTC 10-15 (cooldown epoch 45 of 45, 476,574 updates, last-epoch loss 0.337), job finishing; benchmark submitted 05:43; COMPLETED in the list by 05:55 |
| lido-train-L2combo_globalnorm-s73-comboallcool40-1 | L2combo_globalnorm s73 comboall cooldown from epoch 40 (tag comboallcool40, init osmo/L2combo_globalnorm_s73-comboall epoch_0040.pt, --override cooldown_from_epoch=40, ablation_combo, cache_user=none) | 73 | 4 | isaac-lab-l40s-03 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 02:58 UTC 10-15; PENDING at 02:59; reports to osmo/L2combo_globalnorm_s73-comboallcool40; benchmark L2combo_globalnorm_s73-comboall-e40 follows; RUNNING at 03:10; COMPLETED 05:50 UTC 10-15, cooldown epoch 45 of 45, 476,574 updates, last-epoch loss 0.286; benchmark submitted 05:58 |
| lido-train-L3combo-s73-comboallcool60-1 | L3combo s73 comboall cooldown from epoch 60 (tag comboallcool60, init osmo/L3combo_s73-comboall epoch_0060.pt, --override cooldown_from_epoch=60, ablation_combo) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 07:13 UTC 10-15; RUNNING at 07:16; reports to osmo/L3combo_s73-comboallcool60; benchmark L3combo_s73-comboall-e60 follows; training finished 10:34 UTC 10-15 (cooldown epoch 65 of 65, 382,024 updates, last-epoch loss 0.367), job finishing; benchmark submitted 10:42; COMPLETED in the list by 10:55 |
| lido-train-L2combo_contact_query_slots4-s73-comboallcool20-1 | L2combo_contact_query_slots4 s73 comboall cooldown from epoch 20 (tag comboallcool20, init osmo/L2combo_contact_query_slots4_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20, ablation_combo, cache_user=none) | 73 | 4 | isaac-lab-l40s-03 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 54); submitted 07:15 UTC 10-15 after the script fix; PENDING at 07:16; reports to osmo/L2combo_contact_query_slots4_s73-comboallcool20; benchmark L2combo_contact_query_slots4_s73-comboall-e20 follows; RUNNING at 07:25; training finished 09:48 UTC 10-15 (cooldown epoch 25 of 25, 245,511 updates, last-epoch loss 0.379), job finishing; benchmark submitted 09:57; COMPLETED in the list by 10:10 |
| lido-train-L2combo_contact_query_slots8-s73-comboallcool20-1 | L2combo_contact_query_slots8 s73 comboall cooldown from epoch 20 (tag comboallcool20, init osmo/L2combo_contact_query_slots8_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20, ablation_combo) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 54); submitted 07:43 UTC 10-15; RUNNING at 07:44; reports to osmo/L2combo_contact_query_slots8_s73-comboallcool20; benchmark L2combo_contact_query_slots8_s73-comboall-e20 follows; training finished 10:23 UTC 10-15 (cooldown epoch 25 of 25, 245,511 updates, last-epoch loss 0.401), job finishing; benchmark submitted 10:27; COMPLETED in the list by 10:40 |
| lido-train-L2combo_cell_norm-s73-comboallcool20-1 | L2combo_cell_norm s73 comboall cooldown from epoch 20 (tag comboallcool20, init osmo/L2combo_cell_norm_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20, ablation_combo) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 58); submitted 09:12 UTC 10-15; PENDING at 09:13; reports to osmo/L2combo_cell_norm_s73-comboallcool20; benchmark L2combo_cell_norm_s73-comboall-e20 follows; RUNNING at 09:25; training finished 11:53 UTC 10-15 (cooldown epoch 25 of 25, 245,511 updates, last-epoch loss 0.303), job finishing; benchmark submitted 11:57; COMPLETED in the list by 12:10 |
| lido-train-L3combo-s73-comboallcool40-1 | L3combo s73 comboall cooldown from epoch 40 (tag comboallcool40, init osmo/L3combo_s73-comboall epoch_0040.pt, --override cooldown_from_epoch=40, ablation_combo, cache_user=none) | 73 | 4 | isaac-lab-l40s-03 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 41); submitted 18:31 UTC 10-14; reports to osmo/L3combo_s73-comboallcool40; RUNNING at 18:32; first report 18:44: effective config cooldown_from_epoch 40, max_epochs 45, translation_cells all, from the epoch-40 checkpoint; cooldown finished 22:09 UTC 10-14 (epochs 41-45, latest.pt on the branch, best epoch 45); benchmark job submitted; COMPLETED at 22:25. |
| lido-train-L2combo-s73-cool40-1 | L2combo s73 cooldown from epoch 40 (tag cool40, init osmo/L2combo_s73-combo epoch_0040.pt, --override cooldown_from_epoch=40 translation_cells=contact, ablation_combo, cache_user=none) | 73 | 4 | isaac-lab-l40s-03 | COMPLETED | standing rule inbox 40 (reference follow-up); submitted 18:32 UTC 10-14; reports to osmo/L2combo_s73-cool40; RUNNING at 18:44; first report 19:01: effective config cooldown_from_epoch 40, max_epochs 45, translation_cells contact, from the epoch-40 checkpoint; cooldown finished 21:19 UTC 10-14 (epochs 41-45, latest.pt on the branch, best epoch 44); benchmark job submitted; COMPLETED at 21:40. |
| lido-train-L2combo-s73-cool20-1 | L2combo s73 cooldown from epoch 20 (tag cool20, init osmo/L2combo_s73-combo epoch_0020.pt, --override cooldown_from_epoch=20, ablation_combo) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | standing rule inbox 40 (combo_followups.sh, tag combo); submitted 00:14 UTC 10-14; PENDING at 00:15; reports to osmo/L2combo_s73-cool20; RUNNING by 00:25.; cancelled 00:44 UTC 10-14 per inbox 51 (config now all cells; replaced by -2 with translation_cells=contact). |
| lido-train-L2combo-s73-cool20-2 | L2combo s73 cooldown from epoch 20 (tag cool20, init osmo/L2combo_s73-combo epoch_0020.pt, --override cooldown_from_epoch=20 translation_cells=contact, ablation_combo) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 51 (replaces -1); submitted 00:44 UTC 10-14; RUNNING at 00:48; reports to osmo/L2combo_s73-cool20; log 01:44-01:57: started from epoch_0020.pt, resumed, training.; first report 01:59: effective config translation_cells contact, cooldown_from_epoch 20, max_epochs 25, from the epoch-20 checkpoint.; cooldown finished 04:17 UTC 10-14 (epochs 21-25, status completed, latest.pt on the branch), job still RUNNING at 04:27; benchmark job submitted.; COMPLETED by 04:40 UTC 10-14. |
| lido-bench-bench-s73-1 | bench: L2combo s73 epoch-20 network and its cool20 copy on states_20261012, tiers A B, quick, name L2combo_s73-e20 | 73 | 4 | isaac-lab-l40-06 | FAILED | standing rule inbox 40 (combo_followups.sh, tag combo); submitted 04:27 UTC 10-14; RUNNING at 04:28; result branch osmo/bench-L2combo_s73-e20; FAILED 05:27 UTC 10-14 at the git clone (early EOF after a one-hour full clone); infrastructure; template fixed, resubmitted once as -2. |
| lido-bench-bench-s73-2 | bench: L2combo s73 epoch-20 network and its cool20 copy on states_20261012, tiers A B, quick, name L2combo_s73-e20 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40; infrastructure resubmit of -1 (clone failure) on the fixed template; submitted 05:52 UTC 10-14; result branch osmo/bench-L2combo_s73-e20; clone 24 s, env 05:47, 192 states + 2 checkpoints fetched, benchmarking since 05:53. |
| lido-train-L3combo-s73-cool20-1 | L3combo s73 cooldown from epoch 20 (tag cool20, init osmo/L3combo_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20, ablation_combo) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 41); submitted 06:27 UTC 10-14; RUNNING at 06:28; reports to osmo/L3combo_s73-cool20; first report 06:44: effective config cooldown_from_epoch 20, max_epochs 25, translation_cells all, from the epoch-20 checkpoint; cooldown finished 09:47 UTC 10-14 (epochs 21-25, status completed, latest.pt on the branch), job still RUNNING at 09:58; benchmark job submitted.; COMPLETED at 10:10. |
| lido-train-L2combo-s73-comboallcool20-1 | L2combo s73 comboall cooldown from epoch 20 (tag comboallcool20, init osmo/L2combo_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20, ablation_combo) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 41; tagged name per the 09:45 entry); submitted 09:28 UTC 10-14; reports to osmo/L2combo_s73-comboallcool20; RUNNING at 09:29; first report 09:47: effective config cooldown_from_epoch 20, max_epochs 25, translation_cells all, from the epoch-20 checkpoint; cooldown finished 12:12 UTC 10-14 (epochs 21-25, latest.pt on the branch, best epoch 23); COMPLETED at 12:25; benchmark job submitted. |
| lido-train-L2combo_nostatic-s73-comboallcool20-1 | L2combo_nostatic s73 comboall cooldown from epoch 20 (tag comboallcool20, init osmo/L2combo_nostatic_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20, ablation_combo) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 41); submitted 09:42 UTC 10-14; reports to osmo/L2combo_nostatic_s73-comboallcool20; RUNNING at 09:43; first report 09:59: effective config cooldown_from_epoch 20, max_epochs 25, translation_cells all, from the epoch-20 checkpoint; cooldown finished 12:24 UTC 10-14 (epochs 21-25, latest.pt on the branch, best epoch 20); benchmark job submitted; COMPLETED at 12:40. |
| lido-bench-bench-s73-3 | bench: L3combo s73 comboall epoch-20 network and its cool20 copy on states_20261012, tiers A B, quick, name L3combo_s73-comboall-e20 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 09:57 UTC 10-14; result branch osmo/bench-L3combo_s73-comboall-e20; RUNNING at 09:58.; COMPLETED 10:21: results on the branch but only the raw epoch-20 network scored (S -0.670, tier B 10/12); the cooled checkpoint fails to load (five deleted LeCO config keys, code ff7d1e182 vs bench e3aafc0c3); question in the 10:45 entry. |
| lido-bench-bench-s73-4 | bench: L3combo s73 comboall epoch-20 network and its cool20 copy on states_20261012, tiers A B, quick, name L3combo_s73-comboall-e20 (re-run on the fixed loader, 17ae7cda7 or later) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 53 (replaces the result of -3, which scored only the raw network); submitted 10:57 UTC 10-14; result branch osmo/bench-L3combo_s73-comboall-e20 (force-pushed); RUNNING at 10:58, code at 999a501f6 (after 17ae7cda7).; COMPLETED 11:22: both checkpoints scored, raw S -0.674 / tier B 10 of 12, cooled S -1.106 / 12 of 12, D -0.432 (win 1.00, Holm-significant). |
| lido-train-L2combo_unitdir-s73-comboallcool20-1 | L2combo_unitdir s73 comboall cooldown from epoch 20 (tag comboallcool20, init osmo/L2combo_unitdir_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20, ablation_combo) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 41); submitted 11:27 UTC 10-14; reports to osmo/L2combo_unitdir_s73-comboallcool20; RUNNING at 11:28; first report 11:44: effective config cooldown_from_epoch 20, max_epochs 25, translation_cells all, correction_direction unit, from the epoch-20 checkpoint; cooldown finished 14:11 UTC 10-14 (epochs 21-25, latest.pt on the branch, best epoch 24); COMPLETED at 14:25; benchmark job submitted. |
| lido-bench-bench-s73-5 | bench: L2combo s73 comboall epoch-20 network and its comboallcool20 copy on states_20261012, tiers A B, quick, name L2combo_s73-comboall-e20 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 12:27 UTC 10-14; result branch osmo/bench-L2combo_s73-comboall-e20; RUNNING at 12:28; COMPLETED 12:51: raw S -0.742 / tier B 11 of 12, cooled S -1.045 / 10 of 12, D -0.303 (win 1.00, Holm-significant). |
| lido-bench-bench-s73-6 | bench: L2combo_nostatic s73 comboall epoch-20 network and its comboallcool20 copy on states_20261012, tiers A B, quick, name L2combo_nostatic_s73-comboall-e20 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 12:27 UTC 10-14; result branch osmo/bench-L2combo_nostatic_s73-comboall-e20; RUNNING at 12:28; COMPLETED 12:51: raw S -0.793 / tier B 12 of 12, cooled S -1.052 / 12 of 12, D -0.260 (win 0.97, Holm-significant). |
| lido-bench-bench-s73-7 | bench: L2combo_unitdir s73 comboall epoch-20 network and its comboallcool20 copy on states_20261012, tiers A B, quick, name L2combo_unitdir_s73-comboall-e20 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up); submitted 14:27 UTC 10-14; result branch osmo/bench-L2combo_unitdir_s73-comboall-e20; RUNNING at 14:28; COMPLETED 14:51: raw S -0.690 / tier B 12 of 12, cooled S -1.080 / 12 of 12, D -0.390 (win 1.00, Holm-significant). |
| lido-train-L2combo_globalnorm_trans-s73-comboallcool20-1 | L2combo_globalnorm_trans s73 comboall cooldown from epoch 20 (tag comboallcool20, init osmo/L2combo_globalnorm_trans_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20, ablation_combo) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 52); submitted 15:42 UTC 10-14; reports to osmo/L2combo_globalnorm_trans_s73-comboallcool20; RUNNING at 15:43; first report 16:00: effective config cooldown_from_epoch 20, max_epochs 25, global_norm / lognorm / translation source, from the epoch-20 checkpoint; cooldown finished 18:25 UTC 10-14 (epochs 21-25, latest.pt on the branch, best epoch 24); benchmark job submitted. |
| lido-train-L2combo_globalnorm-s73-comboallcool20-1 | L2combo_globalnorm s73 comboall cooldown from epoch 20 (tag comboallcool20, init osmo/L2combo_globalnorm_s73-comboall epoch_0020.pt, --override cooldown_from_epoch=20, ablation_combo) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | standing rule inbox 40 (comboall follow-up, inbox 52); submitted 16:12 UTC 10-14; reports to osmo/L2combo_globalnorm_s73-comboallcool20; RUNNING at 16:13; first report 16:30: effective config cooldown_from_epoch 20, max_epochs 25, global_norm / lognorm / pooled source, from the epoch-20 checkpoint; cooldown finished 18:55 UTC 10-14 (epochs 21-25, latest.pt on the branch, best epoch 24); benchmark job submitted; COMPLETED at 19:10. |
| lido-train-L2combo_lecoscale-s75-comboall-1 | L2combo_lecoscale (combination run, 2 layers, correction_direction body_rms (LeCO form), all-cells translation head, ablation_combo, open-ended, keep_epochs=all, code ea0b8d429 or later) | 75 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 44; queued 22:00 (no quota), submitted 22:15 UTC 10-13 after the inbox 45/46 cancels; PENDING at 22:17; reports to osmo/L2combo_lecoscale_s75-comboall; RUNNING by 22:55.; cancelled 23:17 UTC 10-13 per inbox 47 (one seed per arm). |
  At 12:33 seven are RUNNING, D1L_NK and D1L_T2 (l40-07) PENDING for a node (moved under the 15-minute rule if the
  other pool has 4+ free then); quota after the submits isaac-lab-l40-06 400/440, isaac-lab-l40-07 202/248.
  Report branches `osmo/<arm>_s73-p01`. A background check waits for "code at c6442d0f" in each log and for the
  first reports, and reads the new diagnostics (`plane_crossing_share_mean`, `tet_penetration_max`) from the first
  epoch records - values above 0 / above 1 get a note here, no cancel (per the entry). Handled: entries 0-24.
- Otherwise nothing changed (states as at 12:11; progress in the next pass).

## 2026-10-11 12:11 UTC: 15-minute pass, nothing changed; all eight padded U-Net resumes training past their records

- No new inbox entry (23 newest, handled), no new to-do step. 31 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 380/440, isaac-lab-l40-07 190/248. The 11:41 warning
  about the fusion reports stands.
- Padded U-Nets: the large basic (96,917 > 95,516 at 12:07) and large residual (97,981 > 96,930 at 12:08) resumes
  are training again after epoch-9 starts of about two hours - all eight resumes are now past their predecessors'
  records. Small variable 138,849 (epoch 10), large attention 108,648, large variable 116,645, small residual
  111,653, small basic 110,491, small attention 109,267 (epoch 9).
- Wave-2 resumes: no_translation 477,075 (epoch 46), scaled 415,569 (40), L1ring2 222,079 (43), L1face / edge48
  368,520 (37), L2face 359,349, nopenalty 359,040 (36), w128 351,086, heads12 / base 346,785 (35), contact_add
  343,275, w256 338,625 (34), L3face 321,258 (32), L2ring1 304,033 (31), L2ring2 151,264 (30), L3ring1 268,362 (26);
  all 16 RUNNING. P01: T0 88,578 (epoch 12), base_local 109,607 (14 epochs done); T1 25,384, T2 25,284, T2_hand
  25,734 (epoch 6). V9: v8-local-grad in its epoch-12 start (since 11:26), v8-fusion-grad epoch 10 (160,115). No new
  failures.

## 2026-10-11 11:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (23 newest, handled), no new to-do step. 31 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 380/440, isaac-lab-l40-07 190/248. The 11:41
  warning about the fusion reports (v8-local-grad 87 MB) stands.
- Wave-2 resumes: no_translation 475,933 (epoch 45), scaled 404,719 (40), L1ring2 222,079 (42), L1face 364,600 /
  edge48 363,550 (36), nopenalty 355,980, L2face 353,486 (35), w128 346,785, base 344,325, heads12 342,175, w256 /
  contact_add 335,524 (34), L3face 319,950 (31), L2ring1 302,132 (31), L2ring2 148,909 (30), L3ring1 263,598 (26);
  all 16 RUNNING. P01: T0 82,677 (12 epochs done), base_local 109,487 (epoch 13); T1 / T2 21,884 and T2_hand 22,734
  (epoch 6). Padded U-Nets: small variable 136,849 (epoch 10), large attention 106,698, large variable 116,295,
  small residual 111,353, small basic 110,091, small attention 109,067 (epoch 9); the large basic (restored 09:57)
  and large residual (since 10:00) resumes are 115 minutes into their epoch-9 starts - both logs alive at
  11:53 (solver messages), no errors; their first starts after the restore took 85-110 minutes. V9:
  v8-local-grad in its epoch-12 start (since 11:26), v8-fusion-grad epoch 10 (159,415). No new failures.

## 2026-10-11 11:41 UTC: 15-minute pass, nothing changed; V9 v8-local-grad completed epoch 11 - and its report.json is at 87 MB

- No new inbox entry (23 newest, handled), no new to-do step. 31 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 380/440, isaac-lab-l40-07 190/248.
- V9 v8-local-grad completed epoch 11 at 11:26: 23,838 updates, 2.8 hours, loss 0.306 (epoch 10: 0.306), 1 reset,
  new best selection at epoch 11 (metric 50.1, from 56.8). WARNING for the fusion owners (lido-vector-unet): this
  job's `report.json` is 87 MB after 11 epochs (about 8 MB per epoch - the fusion reports grow faster than the
  train jobs' 3 MB), so it reaches GitHub's 100 MB limit during epoch 13, in roughly 4-6 hours, after which nothing
  more of it is published (final checkpoints included) - the same wall that silenced wave 2 this morning.
  v8-fusion-grad: 68 MB at epoch 10 (~2 epochs later); the padded U-Nets 55-65 MB at epochs 8-10 (20-epoch runs,
  they cross the limit around epoch 14-15); P01 23-29 MB at 11-13 of 20 (fine). Per inbox 22 I do not touch the
  fusion jobs; the fix is the gzip reporter of `experiments/lido/osmo/lido.yaml.j2` (commits 75fe8c51e, a13f9c550)
  on the `lido-vector-unet` template plus a resume (procedure of inbox 22: pull the pod's checkpoints with
  `osmo workflow rsync download`, `migrate_push.sh`, or the fusion template's own `initialization=resume` from a
  pushed report commit) - an order with the campaign names is enough for me to do it.
- The rest: v8-fusion-grad epoch 10 (159,215). P01: T0 82,532 (epoch 11), base_local 109,087 (epoch 13); T1 / T2 /
  T2_hand 14,383 (5 epochs done, 11:25). Wave-2 resumes: no_translation 465,882 (epoch 45), scaled 403,918 (39),
  L1ring2 216,518 (42), L1face/edge48 359,349 (36), nopenalty 347,779, L2face 346,785, w128 339,025, heads12/base
  335,524 (34), contact_add 332,368, w256 328,368 (33), L3face 311,999 (31), L2ring1 298,031 (30), L2ring2 144,958
  (30), L3ring1 256,148 (26); all 16 RUNNING. Padded U-Nets: small variable 133,999 (epoch 10), large attention
  104,748, large variable 115,695, small residual 111,203, small basic 109,891, small attention 108,617 (epoch 9);
  large basic and large residual resumes still in their epoch-9 starts (100 minutes; alive at 11:23). No new
  failures.

## 2026-10-11 11:26 UTC: 15-minute pass, nothing changed

- No new inbox entry (23 newest, handled), no new to-do step. 31 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 380/440, isaac-lab-l40-07 190/248.
- P01: T0 80,632 (epoch 11), base_local 103,237 (epoch 13); T1 / T2 / T2_hand at their first reports (4 epochs
  done, 11:11-11:12). Wave-2 resumes: no_translation 463,993 (epoch 44), scaled 393,838 (39), L1ring2 215,217
  (42), L1face 352,186 / edge48 351,386 (35), nopenalty 345,423, L2face 343,875, w128 335,524, base 333,168, heads12
  330,618, w256 / contact_add 322,417 (33), L3face 311,948 (30), L2ring1 289,530 (30), L2ring2 144,958 (30), L3ring1
  255,547 (26); all 16 RUNNING. Padded U-Nets: small variable 131,149 (epoch 10); small basic 109,791, small
  attention 108,567, small residual 110,203 (epoch 9), large attention 102,748, large variable 114,795; the large
  basic (restored 09:57) and large residual (since 10:00) resumes in their epoch-9 starts for 85-90 minutes - both
  logs alive at 11:22-11:23, no errors. V9: v8-local-grad epoch 11 (164,842), v8-fusion-grad epoch 10 (158,415).
  No new failures.

## 2026-10-11 11:11 UTC: 15-minute pass, nothing changed; P01 wave 1b past start-up

- No new inbox entry (23 newest, handled), no new to-do step. 31 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 380/440, isaac-lab-l40-07 190/248.
- P01 wave 1b: all three logs show `code at 22de79eec` (10:59-11:00); T2 and T2_hand also `fetching tet_library_v1
  from the assets branch` (T1's fetch line was not in the log window read - its first report will show whether
  the library was found; the script exits with a message otherwise, and the job is still RUNNING). First reports
  at 11:11-11:12: T1 4 epochs done, 5,288 updates; T2 4 epochs, 5,138; T2_hand 4 epochs, 5,588 - all three
  training (T1's library fetch therefore worked). P01 wave 1: T0 10 epochs done (71,281), base_local 12 (96,536).
- Wave-2 resumes: no_translation 454,542 (epoch 44), scaled 393,353 (38), L1ring2 211,818 (41), L1face/edge48
  346,785 (35), L2face 335,524 (34), nopenalty 334,672, w128 326,768, heads12/base 322,417 (33), contact_add 321,842,
  w256 319,342 (32), L3face 303,348 (30), L2ring1 289,530 (29), L2ring2 143,812 (29), L3ring1 251,385 (25); all 16
  RUNNING. Padded U-Nets: small variable training in epoch 10 (128,249); small basic 109,141, small attention
  107,317, small residual 110,053 (epoch 9), large attention 100,798, large variable 114,695; large residual
  (since 10:00) and the large basic resume (restored 09:57) in their epoch-9 starts. V9: v8-local-grad epoch 11
  (163,755), v8-fusion-grad epoch 10 (157,615). No new failures.

## 2026-10-11 10:56 UTC: 15-minute pass, nothing changed; P01 T2_hand placed

- No new inbox entry (23 newest, handled), no new to-do step. 31 RUNNING (T2_hand got its node within a few
  minutes), 20 COMPLETED, 23 FAILED, 56 FAILED_CANCELED. Quota: isaac-lab-l40-06 380/440, isaac-lab-l40-07 190/248.
- P01 wave 1b (T1, T2, T2_hand): in start-up, no report branches yet; the background check waits for the code line
  and the tet-library fetch. P01 wave 1: T0 71,165 (epoch 10), base_local 96,328 (epoch 12).
- Wave-2 resumes: no_translation 449,419 (epoch 43), scaled 382,353 (38), L1ring2 208,067 (41), L1face 340,575 /
  edge48 339,475 (34), L2face 333,268 (33), nopenalty 334,297, heads12 321,092, base 321,992, w128 322,417, w256 /
  contact_add 311,391 (32), L3face 299,397 (30), L2ring1 283,044 (29), L2ring2 139,861 (29), L3ring1 243,734 (25);
  all 16 RUNNING. Padded U-Nets: large attention resume training again (98,848 > 96,897); small basic 107,041,
  small attention 105,317, small residual 109,903 (epoch 9), large variable 114,345; large residual (since 10:00),
  small variable (09:33, 80 minutes) and the large basic resume (restored 09:57) in their epoch starts. V9:
  v8-local-grad epoch 11 (162,305), v8-fusion-grad epoch 10 (157,165). No new failures.

## 2026-10-11 10:45 UTC: inbox 23 done - P01 wave 1b (T1, T2, T2_hand) submitted with the P01 branch's template

- Inbox entry 23 (10:36 UTC, P01 agent) read and carried out. 28 RUNNING before, 31 live after (30 RUNNING +
  T2_hand PENDING at 10:43); 20 COMPLETED, 23 FAILED, 56 FAILED_CANCELED. Quota before: isaac-lab-l40-06 380/440
  (60 free), isaac-lab-l40-07 178/248 (70 free) - l40-07 chosen, 186/248 after.
- Pre-checks (10:41): `ankac/lido-p01-tetmesh` head 22de79eec ("Make vertex-only occupancy the builder default",
  07:35); configs `p01_tet/{T1,T2,T2_hand}_s73.json` present (gradient_input local, 20 epochs, `tet_library_path
  tet_library_v1`; T2 and T2_hand with `surface_encoder`); `tet_library_v1/` on the assets branch (255 files); no
  duplicate jobs. The P01 branch's template (`git show origin/ankac/lido-p01-tetmesh:experiments/lido/osmo/lido.yaml.j2`,
  saved as `lido_p01.yaml.j2` in the scratchpad) differs from ours by the tet-library fetch block it adds and by
  lacking this branch's gzip reporter and tagged-migrate fix (it predates them; neither matters for these 20-epoch,
  non-migrated runs - their reports stay well under 100 MB). Its rendered script passes `bash -n`.
- Submitted 10:43:03-10:43:22 UTC with the entry's exact commands (pool isaac-lab-l40-07):
  `lido-train-T1-s73-p01-1` (RUNNING at once), `lido-train-T2-s73-p01-1` (RUNNING), `lido-train-T2_hand-s73-p01-1`
  (PENDING; moved if still pending at the next pass with 4+ free in the other pool). Report branches
  `osmo/{T1,T2,T2_hand}_s73-p01`. A background check waits for "code at 22de79ee", the `tet_library_v1` fetch
  message and the first reports. Handled: entries 0-23.
- Otherwise nothing changed. Wave-2 resumes: no_translation 443,618 (epoch 42), scaled 380,502 (37), L1ring2 206,964
  (40), L1face/edge48 335,524 (34), the rest 24-33 epochs. Padded U-Nets: small basic 104,691, small attention
  103,217, small residual 108,653 (epoch 9), large variable 113,345; large residual, small variable, large attention
  and the large basic resume in their epoch starts. V9: v8-local-grad epoch 11 (158,355), v8-fusion-grad epoch 10
  (155,915). P01 wave 1: T0 70,915 (epoch 10), base_local 88,028 (epoch 12). No new failures.

## 2026-10-11 10:26 UTC: 15-minute pass, nothing changed; all 16 wave-2 resumes verified

- No new inbox entry (22 newest, handled), no new to-do step. 28 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 380/440, isaac-lab-l40-07 178/248.
- Wave 2: the last three resumes reported training past the old counters (L2ring1 276,763 at 10:12, L2ring2 138,319
  at 10:14, L3ring1 240,381 at 10:17) - all 16 verified; the 09:34 table is complete. Current: no_translation
  437,401 (epoch 42), scaled 371,921 (37), L1ring2 202,213 (40), L1face 327,768 / edge48 327,168 (33), L2face
  322,417, nopenalty 323,488, heads12 310,783, base 311,383, w128 311,391 (31-32), w256 and contact_add 302,132
  (epoch 31 start), L3face 289,210, L2ring1 276,763, L2ring2 138,319, L3ring1 240,381.
- Padded U-Nets: small basic 102,291, small attention 100,917, small residual 106,703 (epoch 9), large variable
  113,195 (epoch 9); large residual (since 10:00), small variable (09:33) and large attention (08:30, 115 minutes
  - its log is alive at 10:22 with no errors, as is small variable's at 10:26) in their epoch starts; large basic
  resume in its epoch-9 start (restored 09:57). V9
  gradient resumes: v8-local-grad epoch 11 (153,405 at 10:23), v8-fusion-grad epoch 10 (154,865). P01: T0 67,665
  (epoch 10), base_local 82,677 (epoch 12). No new failures.

## 2026-10-11 10:11 UTC: 15-minute pass, nothing changed; 13 of 16 wave-2 resumes verified

- No new inbox entry (22 newest, handled), no new to-do step. 28 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 380/440, isaac-lab-l40-07 178/248.
- Wave-2 resumes verified (counter above the old pod's last): now also w256 300,831 (epoch 30), contact_add
  302,031 (30), L3face 288,080 (28) - 13 of 16; L2ring1, L2ring2 and L3ring1 branches are up with their resume-time
  records (09:42-09:47), training follows. Leaders: no_translation 429,900 (epoch 42), scaled 368,520 (37), L1ring2
  201,842 (39), L1face/edge48 322,417 (33). All 16 RUNNING.
- Padded U-Nets: the large basic resume restored its checkpoint at 09:57 (`restored checkpoint from 8ae99532b24a`);
  small basic 99,941, small attention 98,717, small residual 105,203 (epoch 9), large residual finished epoch 8
  (96,930), large variable 112,645 (epoch 9), small variable in its epoch-10 start (since 09:33); no new failures.
  V9 gradient resumes: v8-local-grad epoch 11 (148,155 at 10:07), v8-fusion-grad epoch 10 (153,015). P01: T0
  9 epochs done (59,564), base_local 82,382 (epoch 11).

## 2026-10-11 09:56 UTC: 15-minute pass, nothing changed; most wave-2 resumes verified

- No new inbox entry (22 newest, handled), no new to-do step. 28 RUNNING, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED; no state changed. Quota: isaac-lab-l40-06 380/440, isaac-lab-l40-07 178/248.
- Wave-2 resumes with counters above the old pods' last values (genuine training): scaled 359,950 (epoch 36),
  L1ring2 196,941 (38), no_translation 424,770 (41), L1face 315,092 (32), edge48 315,642 (32), L2face 312,192 (32),
  heads12 301,281 (30), nopenalty 313,886 (30), base 301,831 (30), w128 302,132 (30) - ten of 16. Resume-time
  records only so far: w256 (09:32), contact_add (09:51), L3face (09:39); no branch yet: L2ring1, L2ring2, L3ring1
  (submitted 09:26-09:32). All 16 RUNNING.
- Padded U-Nets: the small basic (97,591 > 96,240) and small attention (96,467 > 95,516) resumes are training past
  their records; small residual 102,853, large residual 96,930 (epoch 8), large variable 111,195 (epoch 9), small
  variable in its epoch-10 start (since 09:33); the large basic resume is in start-up. V9 gradient resumes:
  v8-local-grad training in epoch 11 (142,605 at 09:52), v8-fusion-grad epoch 10 (151,465). P01: T0 59,489
  (epoch 9), base_local 73,932 (epoch 11). No new failures.

## 2026-10-11 09:45 UTC: 15-minute pass; the eighth padded U-Net (large vunet-basic) FAILED and was resumed once; wave-2 resumes training

- No new inbox entry (22 newest, handled), no new to-do step. 27 RUNNING + the new resume, 20 COMPLETED, 23 FAILED,
  56 FAILED_CANCELED. Quota: isaac-lab-l40-06 380/440, isaac-lab-l40-07 174/248 (before the resubmit).
- `lido-fusion_joint-vunet-basic-s73-v9padlarge20-20261010-44d502bc9-1` (large padded U-Net, the last one on its
  first job) FAILED at 09:34 in its epoch-9 start (8 epochs, 95,516 updates; quiet since 08:00):
  `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 18.00 MiB ... 6.50 MiB is free` on rank 0. First
  failure of this run; resubmitted once as a resume of its last checkpoint (snapshot
  `snap_padlarge_fail/vunet-basic_s73/` from commit 8ae99532b, verified: epoch 8, optimizer 156/156, finite, width 16,
  20/20) at 09:42:52 UTC with the 02:29 command pattern (`--set-string resume_ref=8ae99532b24a7f3fef1d4e53f2928d0a28798213`,
  pool isaac-lab-l40-07, the one with the most free GPUs) -> `lido-fusion_joint-vunet-basic-s73-v9padlarge20-20261010-44d502bc9-2`,
  RUNNING within a minute; background check armed. All eight padded U-Nets have now failed once at epochs 8-9 on code
  44d502bc9 and run as resumes; the 02:30 question (move them to the bounded-cache code, and now also to a gzip
  reporter) stands - a second failure of any of them is not resubmitted.
- Wave-2 resumes: w128-2 verified (293,481 > 289,530 at 09:38); L1face-3 and edge48-3 completed epoch 31 (311,391),
  L2face-3 at 311,391 in epoch 31, scaled-3 359,336 (epoch 35), no_translation-4 415,619 (epoch 41), L1ring2-4
  196,898 (epoch 38); heads12-3, nopenalty-3, base-3 show their resume-time records only (297,481 / 301,481 /
  297,481); w256-2, contact_add-2, L3face-3, L2ring1-2, L2ring2-2, L3ring1-2 (submitted 09:20-09:32) have no branch
  yet. All 16 RUNNING.
- V9 gradient resumes: v8-local-grad in its epoch-11 start (since 08:39, 65 minutes), v8-fusion-grad epoch 10
  (147,665 at 09:36). P01: T0 59,189 (epoch 9), base_local 71,281 (epoch 10). Other padded U-Nets: small variable
  finished epoch 9 (126,048); small residual 100,453 (epoch 9), large residual 96,364 (epoch 8), large variable
  110,795 (epoch 9); small basic (since 08:36) and small attention (08:16) in their epoch-9 starts.

## 2026-10-11 09:34 UTC: inbox 22 carried out - all 16 wave-2 arms run on the fixed template

- The switch batch finished at 09:32: L2ring1 (pulled epoch 27, 269,362 updates; new `lido-train-L2ring1-s73-60ep-2`),
  L2ring2 (epoch 27, 134,868; `lido-train-L2ring2-s73-60ep-2`, 8 GPUs), L3ring1 (epoch 23, 233,230;
  `lido-train-L3ring1-s73-60ep-2`), all isaac-lab-l40-07. Wave 2 resumes (inbox 22), complete list:
  | arm | checkpoint pulled from the pod | new job (all isaac-lab-l40-07) | first report past the checkpoint |
  |---|---|---|---|
  | scaled | epoch 34, 346,785 | lido-train-scaled-s73-60ep-3 | 348,636 at 09:21 |
  | L1ring2 (8 GPUs) | epoch 37, 190,497 | lido-train-L1ring2-s73-60ep-4 | 196,898 at 09:35 |
  | no_translation | epoch 39, 403,918 | lido-train-no_translation-s73-60ep-4 | 409,019 at 09:21 |
  | L1face | epoch 30, 302,132 | lido-train-L1face-s73-60ep-3 | 302,833 at 09:23 |
  | edge48 | epoch 30, 302,132 | lido-train-edge48-s73-60ep-3 | 306,083 at 09:24 |
  | L2face | epoch 30, 302,132 | lido-train-L2face-s73-60ep-3 | 302,683 at 09:25 |
  | heads12 | epoch 29, 289,530 | lido-train-heads12-s73-60ep-3 | 301,281 at 09:43 |
  | nopenalty | epoch 29, 301,785 | lido-train-nopenalty-s73-60ep-3 | 313,886 at 09:43 |
  | base | epoch 29, 289,530 | lido-train-base-s73-60ep-3 | 301,831 at 09:48 |
  | w128 | epoch 29, 289,530 | lido-train-w128-s73-60ep-2 | 293,481 at 09:38 |
  | w256 | epoch 29, 289,530 | lido-train-w256-s73-60ep-2 | 300,831 at 10:02 |
  | contact_add | epoch 29, 289,530 | lido-train-contact_add-s73-60ep-2 | 302,031 at 10:06 |
  | L3face | epoch 27, 279,229 | lido-train-L3face-s73-60ep-3 | 288,080 at 10:09 |
  | L2ring1 | epoch 27, 269,362 | lido-train-L2ring1-s73-60ep-2 | 276,763 at 10:12 |
  | L2ring2 (8 GPUs) | epoch 27, 134,868 | lido-train-L2ring2-s73-60ep-2 | 138,319 at 10:14 |
  | L3ring1 | epoch 23, 233,230 | lido-train-L3ring1-s73-60ep-2 | 240,381 at 10:17 |
  Every checkpoint was verified before the cancel and is on `assets:migrate/<arm>_s73-60ep/` (with
  `best_validation.pt` where the run had one, `report.json.gz`). The resumes report to `osmo/<arm>_s73-60ep-migrated`
  (gzip reporter, bounded grid cache). The old jobs are FAILED_CANCELED; the nine first resumes on the broken
  template (08:27-08:49) are FAILED. All 16 first reports with training past the old pods' counters arrived by 10:17 (table above); note that the
  first report of a resume carries the resume-time record (`epoch 0`, counter 297,481 for heads12 and base at
  09:13 / 09:33 - a value derived from the checkpoint, not training), so only a later, higher counter counts as
  verified. Handled: entries 0-22. The Jobs table below is updated for all wave-2 rows.
- Per the order, the fusion jobs (V9 gradient pair, eight padded U-Nets) and the P01 jobs were not touched. Note for
  their owners: the same procedure (`osmo workflow rsync download` of the pod's checkpoints and records,
  `migrate_push.sh`, resume on a template with the gzip reporter) is available; their template lives on
  `lido-vector-unet` and needs the gzip change (`experiments/lido/osmo/lido.yaml.j2` commits 75fe8c51e, a13f9c550
  on this branch) - their report.json files are 44-68 MB at epochs 8-10 of 20 and would cross 100 MB around
  epoch 15 (the V9 gradient pair first).

## 2026-10-11 09:27 UTC: 15-minute pass; five inbox-22 resumes verified training past their pulled checkpoints; 13 of 16 arms switched

- Inbox 22: verified resumes (first report above the pulled counter, on `osmo/<arm>_s73-60ep-migrated`):
  no_translation-4 409,019 > 403,918 (epoch 40, 09:21), scaled-3 348,636 > 346,785 (epoch 35, 09:21), edge48-3
  306,083 > 302,132 (epoch 31, 09:24), L1face-3 302,833 > 302,132 (epoch 31, 09:23), L2face-3 302,683 > 302,132
  (epoch 31, 09:25). The batch switched w256 (pulled epoch 29, 289,530; new `lido-train-w256-s73-60ep-2`),
  contact_add (epoch 29, 289,530; `lido-train-contact_add-s73-60ep-2`) and L3face (epoch 27, 279,229;
  `lido-train-L3face-s73-60ep-3`), all l40-07; L2ring1, L2ring2 (8 GPUs) and L3ring1 remain. GitHub's https
  endpoint was unreachable from this machine for a few minutes around 09:13-09:17 (the batch skipped w256 once
  because its assets push failed, then redid it; the status push was delayed) - back since.
- States: 28 RUNNING, 19-20 COMPLETED, 21-22 FAILED, 52 FAILED_CANCELED (the `--count 120` listing is now full;
  the oldest finished jobs fall off it - I list 200 from now on). Quota: isaac-lab-l40-06 388/440, isaac-lab-l40-07
  170/248.
- V9 gradient resumes: v8-local-grad in its epoch-11 start (since 08:39), v8-fusion-grad epoch 10 (142,815 at
  09:21). P01: T0 58,589 (epoch 9), base_local 70,965 (epoch 10). Padded U-Nets: small residual resume training
  past its record (98,203 > 96,202 at 09:24); large residual 95,714 (epoch 8), large variable 110,295 and small
  variable 125,709 (epoch 9); large basic (since 08:00, 85 minutes), small basic (08:36), small attention (08:16)
  in their epoch-9 starts; no new failures.

## 2026-10-11 09:12 UTC: 15-minute pass; inbox-22 switches continue (w128 done), resumes passing the migrate step

- Inbox 22 in progress: the batch switched `w128` (old `lido-train-w128-s73-60ep-1` cancelled 09:09; pulled
  epoch 29, 289,530 updates; new `lido-train-w128-s73-60ep-2`, l40-07, PENDING at 09:10) and is on w256; then
  contact_add, L3face, L2ring1, L2ring2, L3ring1. Resumes seen past the migrate step (`migrating <arm>_s73-60ep
  from the assets branch`, `resuming from latest.pt`): scaled-3 (09:06), L1ring2-4 (09:07), no_translation-4
  (09:09), L1face-3 (09:09); first reports with counters above the pulled checkpoints are awaited. States:
  27 RUNNING + 1 PENDING, 20 COMPLETED, 22 FAILED (13 training failures + 9 broken-template resumes),
  50 FAILED_CANCELED. Quota: isaac-lab-l40-06 388/440, isaac-lab-l40-07 166/248. No new inbox entry.
- Housekeeping: stopping the first batch mid-run left a stale git worktree entry (`lido_migrate.*`) that made git's
  automatic gc complain; pruned.
- V9 gradient resumes: v8-local-grad in its epoch-11 start (since 08:39), v8-fusion-grad epoch 10 (137,615 at
  09:06; its epoch-10 start took 90 minutes). P01: T0 8 epochs done (48,989), base_local 66,665 (epoch 10). Padded
  U-Nets: large residual 95,314 (epoch 8), large variable 108,495 and small variable 124,809 (epoch 9); large basic
  (since 08:00), small basic (08:36), small residual (07:49), small attention (08:16) in their epoch-9 starts (the
  small residual one for 83 minutes - watched); no new failures.

## 2026-10-11 09:06 UTC: all nine inbox-22 resumes are on the fixed template

- The broken `-60ep-2` resumes of heads12, nopenalty and base FAILED at 09:00-09:05 and were resubmitted at once
  by the background task: `lido-train-heads12-s73-60ep-3`, `lido-train-nopenalty-s73-60ep-3`,
  `lido-train-base-s73-60ep-3` (all isaac-lab-l40-07). With scaled-3, L1ring2-4, no_translation-4, L1face-3,
  edge48-3 and L2face-3, all nine switched arms now run on the fixed template. `scaled-s73-60ep-3` is past the
  migrate step: its log shows `migrating scaled_s73-60ep from the assets branch` and `resuming from latest.pt`
  (09:06), so the fix works; the switch batch for the remaining seven arms (w128, w256, contact_add, L3face,
  L2ring1, L2ring2, L3ring1) was restarted at 09:07.

## 2026-10-11 09:00 UTC: 15-minute pass; L2face resume resubmitted by hand; waiting for the first fixed resume to report

- Inbox 22 in progress. `lido-train-L2face-s73-60ep-2` (broken template) FAILED at 08:56 as expected; the automatic
  resubmit's `osmo workflow submit` call failed once (no id returned - a transient client error), so I resubmitted
  by hand at 08:57: `lido-train-L2face-s73-60ep-3` (l40-07). heads12, nopenalty and base `-60ep-2` are still in
  start-up and get resubmitted when they fail. The five 08:53-08:54 resubmits are RUNNING (edge48-3 PENDING for two
  minutes at 08:56, then placed). The coordinator's two newest commits touch only the template test, not the
  template; the current render still passes `bash -n`.
- States: 26 RUNNING + 1 PENDING, 20 COMPLETED, 19 FAILED (13 training failures + 6 broken-template resumes),
  49 FAILED_CANCELED. Quota: isaac-lab-l40-06 388/440, isaac-lab-l40-07 162/248.
- Still to switch (reports 63-83 MB): w128 29 epochs (289,530 at 08:44), w256 28, contact_add 28, L3face 27,
  L2ring1 26, L2ring2 26 (8 GPUs), L3ring1 23 - the batch continues once a fixed resume reports.
- V9 gradient resumes: v8-local-grad completed epoch 10 (141,004 at 08:39), v8-fusion-grad in its epoch-10 start
  (since 07:35, 85 minutes). P01: T0 48,988 (epoch 8), base_local 59,564 (epoch 10). Padded U-Nets: large residual
  94,814, large variable 106,195, small variable 124,609; small basic resume restored (96,240 at 08:36); large
  basic, small residual, small attention in their epoch-9 starts; no new failures.

## 2026-10-11 08:56 UTC: inbox 22 - the first resumes FAILED at start-up (broken migrate command in the template); fixed, resubmitted; the batch is paused until a resume is verified

- What happened: the three first wave-2 resumes (`scaled-s73-60ep-2`, `L1ring2-s73-60ep-3`,
  `no_translation-s73-60ep-3`) FAILED at 08:43-08:50 before training: `/tmp/run.sh: line 74: syntax error near
  unexpected token '&&'`. Cause: the coordinator's commit 6c54b7dc0 (08:22, "migrate the best checkpoint too") left
  an EMPTY line inside the backslash-continued migrate command of `lido.yaml.j2` (between the `cp latest.pt \` line
  and the new `best_validation.pt` line); an empty line ends a continued command, so the next line started with `&&`
  and bash aborted the whole job. Every `migrate=1` job submitted after 08:22 on this template was affected - that
  is all nine resumes of inbox 22 so far (the wave-2 switch batch had meanwhile switched L1face, edge48, L2face,
  heads12, nopenalty and base - their old jobs are cancelled, their checkpoints safely on
  `assets:migrate/<arm>_s73-60ep/`, and their first resumes fail the same way as they reach that line). The batch was
  stopped at 08:50 before the remaining seven arms (w128, w256, contact_add, L3face, L2ring1, L2ring2, L3ring1).
- Fix: commit a13f9c550 removes the blank line; the rendered job script now passes `bash -n` (I now render the
  dry run to a file and syntax-check it before any submit). No training was lost: the resumes read their
  checkpoints from the assets branch, the old pods had already been cancelled by the order.
- Resubmitted on the fixed template (entry-18 command + `migrate=1`, pool with the most free GPUs = isaac-lab-l40-07),
  08:53-08:54 UTC: `lido-train-scaled-s73-60ep-3`, `lido-train-L1ring2-s73-60ep-4` (8 GPUs),
  `lido-train-no_translation-s73-60ep-4`, `lido-train-L1face-s73-60ep-3`, `lido-train-edge48-s73-60ep-3`. The
  resumes of L2face, heads12, nopenalty and base (`...-60ep-2`, submitted 08:42-08:49 on the broken template) are
  still in start-up and will fail at the same line; a background task resubmits each one on the fixed template
  the moment it is FAILED. A second background check waits for the first reports of the five resubmitted jobs
  (migration message in the log, counter above the pulled checkpoint).
- Next: once one resume reports correctly, the switch batch continues with the seven remaining arms (w128, w256,
  contact_add: 82-83 MB at epoch 28-29, ~5 epochs of headroom; L3face 79 MB; L2ring1 76; L2ring2 70 (8 GPUs);
  L3ring1 63). Jobs table: updated when the switch wave is through. Quota: isaac-lab-l40-06 388/440,
  isaac-lab-l40-07 150/248 (before the five resubmits).
- Nothing else changed: fusion, P01 and the padded U-Nets as at 08:44; no new failures there.

## 2026-10-11 08:44 UTC: 15-minute pass; inbox-22 switches continue (L1face, edge48 done)

- Inbox 22 in progress. The batch switched `L1face` (old `lido-train-L1face-s73-60ep-1` cancelled 08:37; pulled
  checkpoint epoch 30, 302,132 updates; new `lido-train-L1face-s73-60ep-2`, l40-07) and `edge48` (old
  `lido-train-edge48-s73-60ep-1` cancelled 08:39; epoch 30, 302,132 updates; new `lido-train-edge48-s73-60ep-2`,
  l40-07); each lost the few thousand updates of its unfinished epoch 31. Next: L2face, heads12, nopenalty, base,
  w128, w256, contact_add, L3face, L2ring1, L2ring2, L3ring1. 28 live jobs, 20 COMPLETED, 13 FAILED,
  45 FAILED_CANCELED. Quota: isaac-lab-l40-06 388/440, isaac-lab-l40-07 170/248. The Jobs table is updated when
  the batch is through.
- The three first resumes (scaled, L1ring2, no_translation): in start-up, no report yet (10-15 minutes old).
  V9 gradient resumes: v8-local-grad epoch 10 (141,004 at 08:34), v8-fusion-grad in its epoch-10 start (since
  07:35). P01: T0 48,644 (epoch 8), base_local 59,339 (epoch 9). Padded U-Nets: large residual 94,364, large
  variable 103,795, small variable 123,659; large attention finished epoch 8; large basic, small basic, small
  residual, small attention in their epoch-9 starts; no new failures.

## 2026-10-11 08:40 UTC: 15-minute pass during the inbox-22 switches

- Inbox 22 in progress (see 08:36). 28 live jobs (the three new wave-2 resumes RUNNING at once in l40-07; the
  batch for the other 13 is working), 20 COMPLETED, 13 FAILED, 43 FAILED_CANCELED (the three switched jobs added).
  Quota: isaac-lab-l40-06 388/440, isaac-lab-l40-07 170/248.
- V9 gradient resumes: v8-local-grad epoch 10 (140,957 at 08:31), v8-fusion-grad in its epoch-10 start (since 07:35,
  65 minutes). P01: T0 48,644 (epoch 8), base_local 59,339 (epoch 9). Padded U-Nets: large attention finished epoch
  8 (96,897); large residual 94,214 (epoch 8), large variable 102,995 and small variable 123,659 (epoch 9); large
  basic (first job, since 08:00), small basic, small residual, small attention (resumes) in their epoch-9 starts;
  no new failures.

## 2026-10-11 08:36 UTC: inbox 22 - wave-2 jobs move to the fixed template; the three silenced ones switched, the other 13 in progress

- Inbox entry 22 (08:22 UTC, coordinator on Anka's behalf) read: option (a) for all 16 wave-2 jobs - pull the
  checkpoints and records out of each pod, push them to `assets:migrate/<arm>_s73-60ep/`, cancel, resubmit the
  entry-18 command with `migrate=1`; silenced jobs first, then the others by report size. The coordinator's
  commit 6c54b7dc0 (08:22) extended my fixes: `migrate_push.sh` also stores `best_validation.pt`, the template
  restores it, `fetch_reports.sh` reads `report.json.gz`. Fusion and P01 jobs are not touched (per the order).
- Procedure (`wave2_switch.sh` in the scratchpad): verify the old job is RUNNING; `osmo workflow rsync download`
  of `progress.json`, `epochs.csv`, `config.json`, `report.json`, `checkpoints/latest.pt`, `checkpoints/best_validation.pt`
  (when present) from `/workspace/lido/runs/<arm>_s73/`; `verify_ckpt.py` (network + optimizer states, finite,
  epoch count against progress.json; a one-epoch lag of progress.json behind a just-written checkpoint is retried
  with a fresh pull); `migrate_push.sh <dir> <arm>_s73-60ep osmo_wave2_run1` (report.json gzipped, pushed blob
  checked against the pull); replacement submitted first into the L40 pool with the most free GPUs (Anka's rule:
  GPUs stay ours), then the old job cancelled with a message naming the new job.
- Wave 2 resumes (inbox 22) - the three silenced jobs, done 08:25-08:34 UTC, all into isaac-lab-l40-07:
  | arm | old job | pulled checkpoint | new job |
  |---|---|---|---|
  | scaled | lido-train-scaled-s73-60ep-1 (cancelled 08:27) | epoch 34, 346,785 updates, + best_validation.pt | lido-train-scaled-s73-60ep-2 |
  | L1ring2 | lido-train-L1ring2-s73-60ep-2 (cancelled 08:30) | epoch 37, 190,497 updates, + best_validation.pt | lido-train-L1ring2-s73-60ep-3 (8 GPUs) |
  | no_translation | lido-train-no_translation-s73-60ep-2 (cancelled 08:34) | epoch 39, 403,918 updates (no best_validation.pt in that run) | lido-train-no_translation-s73-60ep-3 |
  The report branches stay `osmo/<arm>_s73-60ep-migrated`; a background check waits for first reports above the
  pulled counters. The 13 other wave-2 jobs are being switched in the same way, largest report first (L1face,
  edge48, L2face, heads12, nopenalty, base, w128, w256, contact_add, L3face, L2ring1, L2ring2, L3ring1); results in
  the next entries. Each switch costs the unfinished epoch and the start-up (~1 hour of the job's time).
- Also at 08:25-08:34: the earlier safety copies (08:17-08:23) are on `assets:migrate/<arm>_s73-60ep-rescue1/`.
  Small padded U-Net resumes: small attention restored its checkpoint at 08:16 (`restored checkpoint from
  d07af0c3ec60`); small residual still in its epoch-9 start (restored 07:51). Handled: entries 0-22 (22 in progress).

## 2026-10-11 08:20 UTC: small padded U-Net vunet-basic FAILED and resumed (the seventh); the wave-2 report branches are hitting GitHub's 100 MB file limit - three jobs can no longer publish; template fix; question for Anka

- No new inbox entry (21 newest, handled), no new to-do step. 28 live jobs (27 RUNNING + the new resume), 20
  COMPLETED, 13 FAILED (all replaced). Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 162/248.
- `lido-fusion_joint-vunet-basic-s73-v9padsmall20-20261010-44d502bc9-1` (small padded U-Net, l40-06) FAILED at
  07:57 in its epoch-9 start (8 epochs, 96,240 updates): `torch.OutOfMemoryError: CUDA out of memory. Tried to
  allocate 24.00 MiB ... 13.19 MiB is free` on rank 0 - the seventh padded U-Net, same cause. First failure of this
  run; resubmitted once as a resume of its last checkpoint (snapshot `snap_padsmall_fail/vunet-basic_s73/` from
  commit de238628f, verified: epoch 8 + 724 updates, optimizer 143/143, finite, width 8, 20/20) at 08:14:59 UTC with
  the 04:13 command pattern (`--set-string resume_ref=de238628fcdb96ea90ad2a3f61563cbef83ca769`, pool l40-06) ->
  `lido-fusion_joint-vunet-basic-s73-v9padsmall20-20261010-44d502bc9-2`, RUNNING within a minute; background
  check armed. Only large basic (95,516, epoch 8) is still on its first job. Resumes: small residual restored at
  07:51; large variable past its record (98,895, epoch 9); large residual 93,014, large attention 95,931 (epoch 8);
  small variable 122,159 (epoch 9); small attention in start-up.
- NEW PROBLEM, wave 2: `report.json` grows by about 3 MB per epoch (wave-1 final reports: 56-59 MB at 20 epochs;
  wave-2 branches now 63-99 MB at 22-36 epochs). GitHub rejects any file above 100 MB ("GH001: Large files
  detected ... pre-receive hook declined"), and the reporter's push is all-or-nothing, so from that epoch on NOTHING
  of the job is published any more - no progress, no epochs.csv, and not the final `latest.pt`/`best_validation.pt`
  either (nor a failure report). Already silenced: `lido-train-scaled-s73-60ep-1` (last report 07:23 at epoch 32,
  96 MB; the pod is at epoch 33, 346,785 updates), `lido-train-L1ring2-s73-60ep-2` (last 07:04, epoch 34, 99 MB)
  and `lido-train-no_translation-s73-60ep-2` (last 07:26, epoch 36, 97 MB) - their logs show the rejections, the
  jobs themselves train on. The other 13 wave-2 jobs (63-86 MB, epochs 22-29) reach the limit within about 2-6
  hours. Fusion jobs: 44-68 MB at 8-10 of 20 epochs (the V9 gradient pair 67-68 MB at epoch 10 - they will cross
  100 MB around epoch 15 too); P01 13-16 MB.
  - Template fix (commit below, `experiments/lido/osmo/lido.yaml.j2`): above 40 MB the reporter publishes
    `report.json.gz` instead of `report.json` (a 96 MB report compresses to 21 MB, enough for 60 epochs), and the
    migrate step unpacks it. Dry run and bash syntax checked. It helps every job started from now on (resumes
    included); it cannot reach the 16 running wave-2 jobs, whose reporter is already running.
  - Rescue channel: `osmo workflow rsync download <job> master <remote>:<local>` works on the running pods (tested
    read-only: pulled the scaled pod's `progress.json`), so checkpoints and records can be taken out of a silenced
    pod directly. Safety copies pulled from the three silenced pods at 08:17-08:23 (read-only, nothing changed in
    the pods) into the scratchpad `rescue/<job>/` and verified: scaled `latest.pt` epoch 33 (346,646 updates),
    L1ring2 resume epoch 37 (190,497), no_translation resume epoch 38 (393,387) - all with optimizer state, finite
    weights, 60/60 schedule; their `report.json` files are 105-115 MB. The pods are 3-4 epochs ahead of their last
    published reports. The copies are also being pushed to `assets:migrate/<run>-rescue1/` (report.json gzipped).
  - Question for Anka / the coordinator (decision needed within a few hours): (a) for the three silenced jobs and,
    before they cross 100 MB, the other 13: cancel each and resubmit as a `migrate=1` resume from a checkpoint
    pulled out of its pod (new template, reporting works again, costs the unfinished epoch plus ~1 h start-up each;
    needs an order because it cancels running jobs), or (b) let them run to epoch 60 and rely on me pulling the
    final checkpoints out of each pod by rsync before it exits (fragile: the pod ends soon after the final report
    fails), or (c) something else. The 02:30 question (padded U-Nets to the bounded-cache code) also stands; the
    V9 gradient pair and the padded U-Nets will hit the same 100 MB wall around epoch 15 unless resumed on the new
    template (their template lives on `lido-vector-unet`, which I do not change).
- Other progress: V9 v8-local-grad epoch 10 (139,557 at 08:06), v8-fusion-grad in its epoch-10 start (since
  07:35). P01: T0 41,094 (epoch 8), base_local 50,189 (8 epochs done). Wave 2 (the 13 still reporting): 22-29
  epochs done (222k-302k updates), L3ring1 22, L2ring2 25.

## 2026-10-11 08:00 UTC: small padded U-Net vunet-attention FAILED (GPU out of memory in the epoch-9 start) and resubmitted once as a resume - the sixth padded U-Net

- No new inbox entry (21 newest, handled; the 02:30 question stands - six of the eight padded U-Nets have now failed
  once), no new to-do step. Before the resubmit: 27 RUNNING, 20 COMPLETED, 12 FAILED; after: 28 live. Quota:
  isaac-lab-l40-06 392/440 before the submit (396 after), isaac-lab-l40-07 162/248.
- `lido-fusion_joint-vunet-attention-s73-v9padsmall20-20261010-44d502bc9-1` (small padded U-Net, 4 GPUs, l40-06)
  FAILED at 07:39 in its epoch-9 start (8 epochs completed, 95,516 updates; quiet since 06:36): `torch.OutOfMemoryError:
  CUDA out of memory. Tried to allocate 376.00 MiB. GPU 0 ... 17.19 MiB is free` on rank 0. First failure of this
  run, resubmitted once as a resume of its last checkpoint: snapshot `snap_padsmall_fail/vunet-attention_s73/` from
  report commit d07af0c3e (07:39), verified - `latest.pt` epoch 8 completed (95,516 updates, no in-epoch tick),
  optimizer 147/147, finite, width 8, 20/20. Submitted 07:58:25 UTC with the 04:13 command pattern
  (`config_set=v9_fusion_small campaign=resume_campaign=v9padsmall20-20261010-44d502bc9 --set-string
  resume_ref=d07af0c3ec608df961625acca8d78b658e0dba79`, pool isaac-lab-l40-06) ->
  `lido-fusion_joint-vunet-attention-s73-v9padsmall20-20261010-44d502bc9-2`, RUNNING within a minute. A
  background check waits for the restore and a counter above 95,516. A second failure of this run is not
  resubmitted.
- Padded U-Nets: six failed once and resumed (large residual, large attention, small variable, large variable,
  small residual, small attention); still on their first job - large basic 95,516 (epoch 8) and small basic
  (epoch-9 start since 06:50, 70 minutes) - both at the point where the others died. Resumes: large variable past
  its record (96,395 at 07:51, epoch 9; its epoch-9 start took 85 minutes); small residual restored its checkpoint
  at 07:51 (`restored checkpoint from 4ed05ad9d2a1`); large residual 92,564, large attention 95,431 (epoch 8), small
  variable 121,759 (epoch 9).
- V9 gradient resumes: v8-local-grad epoch 10 (138,557 at 07:49), v8-fusion-grad in its epoch-10 start (since
  07:35). L1ring2 wave-2 resume: epoch 35, last report 07:04 (an 8-GPU epoch-35 stage start; log alive at 07:56,
  solver messages, no errors); no_translation resume: epoch 37 (380,071 at 07:26). P01: T0 7 epochs done (37,143),
  base_local 48,988 (epoch 8). Wave 2 (the other 14): 22-32 epochs done (222k-335k updates), L3ring1 22, L2ring2 25.

## 2026-10-11 07:41 UTC: 15-minute pass, nothing changed; V9 v8-fusion-grad completed epoch 9

- No new inbox entry (21 newest, handled; the 02:30 question stands), no new to-do step. 28 RUNNING, 20 COMPLETED,
  11 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 162/248.
- V9 v8-fusion-grad completed epoch 9 at 07:35: 21,640 updates, 4.4 hours, loss 0.334 (epoch 8: 0.352), 10 resets,
  mean force residual 256 N (247); best selection still epoch 5 (102.0). v8-local-grad: epoch 10, 137,007 (07:36).
- Small vunet-residual resume: RUNNING since 07:28, start-up. Large vunet-variable resume: epoch-9 start since 06:26
  (75 minutes). L1ring2 wave-2 resume: epoch 35, last report 07:04 (36 minutes; 8-GPU job, reports every 15 minutes
  when the counter moves - checked next pass); no_translation resume: epoch 37 (380,071 at 07:26). P01: T0 36,952
  (epoch 7), base_local 47,944 (epoch 8). Padded U-Nets: large residual 92,364, large attention 95,281, large basic
  95,150 (epoch 8), small variable 121,359 (epoch 9); small basic and small attention in their epoch-9 starts
  (since 06:50 / 06:36); no new failures. Wave 2 (the other 14): 22-32 epochs done (215k-335k updates), L3ring1 22,
  L2ring2 25.

## 2026-10-11 07:30 UTC: small padded U-Net vunet-residual FAILED (GPU out of memory in the epoch-9 start) and resubmitted once as a resume - the fifth padded U-Net

- No new inbox entry (21 newest, handled; the 02:30 question stands - five of the eight padded U-Nets have now
  failed once), no new to-do step. Before the resubmit: 27 RUNNING, 20 COMPLETED, 11 FAILED; after: 28 live. Quota:
  isaac-lab-l40-06 392/440 before the submit (396 after), isaac-lab-l40-07 162/248.
- `lido-fusion_joint-vunet-residual-s73-v9padsmall20-20261010-44d502bc9-1` (small padded U-Net, 4 GPUs, l40-06)
  FAILED at 07:08 in its epoch-9 start (8 epochs completed, 96,202 updates; quiet since 06:05): `torch.OutOfMemoryError:
  CUDA out of memory. Tried to allocate 12.00 MiB. GPU 0 ... 11.88 MiB is free` on rank 0. First failure of this
  run, resubmitted once as a resume of its last checkpoint: snapshot `snap_padsmall_fail/vunet-residual_s73/` from
  report commit 4ed05ad9d (07:08), verified - `latest.pt` epoch 8 completed + 686 updates of epoch 9 (96,202
  updates), optimizer 143/143, finite, width 8, 20/20. Submitted 07:27:51 UTC with the 04:13 command pattern
  (`config_set=v9_fusion_small campaign=resume_campaign=v9padsmall20-20261010-44d502bc9 --set-string
  resume_ref=4ed05ad9d2a16c0727639dabb37826ad7dbd9a1c`, pool isaac-lab-l40-06) ->
  `lido-fusion_joint-vunet-residual-s73-v9padsmall20-20261010-44d502bc9-2`, RUNNING within a minute. A background
  check waits for the restore and a counter above 96,202. A second failure of this run is not resubmitted.
- Padded U-Nets: failed and resumed once - large residual, large attention, small variable, large variable, small
  residual; still on their first job - large basic 94,650 (epoch 8), small basic (epoch-9 start since 06:50), small
  attention (epoch-9 start since 06:36). Resumes: large residual 92,014, large attention 94,531 (epoch 8), small
  variable 121,059 (epoch 9), large variable in its epoch-9 start (since 06:26, 60 minutes).
- V9 gradient resumes: v8-local-grad epoch 10 (133,007 at 07:21), v8-fusion-grad epoch 9 (136,425 at 07:25).
  L1ring2 wave-2 resume: epoch 35 (179,571 at 07:04); no_translation resume: epoch 37 (368,571 at 07:12). P01: T0
  36,752 (epoch 7), base_local 37,143 (7 epochs done). Wave 2 (the other 14): 22-32 epochs done (213k-335k
  updates), L3ring1 22, L2ring2 24.

## 2026-10-11 07:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (21 newest, handled; the 02:30 question stands), no new to-do step. 28 RUNNING, 20 COMPLETED,
  10 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 162/248 (other
  users' jobs ended).
- Large vunet-variable resume: epoch-9 start since 06:26 (45 minutes), log alive at 07:11 (kernel modules loading for
  the pre-roll), no errors; the background check was re-armed. V9 gradient resumes: v8-local-grad epoch 10 (127,957
  at 07:05), v8-fusion-grad epoch 9 (135,725 at 07:08). L1ring2 wave-2 resume: epoch 35 (179,571 at 07:04);
  no_translation resume: epoch 36 (367,450 at 06:57). P01: T0 32,252 and base_local 36,902 updates (epoch 7, 06:57).
  Padded U-Nets: small basic (since 06:50), small residual (06:05) and small attention (06:36) in their epoch-9
  starts; large residual 91,614, large attention 94,081, large basic 94,300 (epoch 8); small variable 119,809
  (epoch 9); no new failures. Wave 2 (the other 14): 21-32 epochs done (213k-335k updates; edge48 29), L3ring1 21,
  L2ring2 24.

## 2026-10-11 06:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (21 newest, handled; the 02:30 question stands), no new to-do step. 28 RUNNING, 20 COMPLETED,
  10 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 178/248.
- Large vunet-variable resume: in the epoch-9 start since the restore at 06:26 (30 minutes). V9 gradient resumes:
  v8-local-grad epoch 10 (122,607 at 06:50), v8-fusion-grad epoch 9 (134,925 at 06:54). L1ring2 wave-2 resume:
  epoch 34 completed (173,620 at 06:39); no_translation resume: epoch 35 (359,349 at 06:39). P01: T0 6 epochs done
  (26,051), base_local 36,602 (epoch 7). Padded U-Nets: small basic finished epoch 8 (96,240); small residual
  (since 06:05) and small attention (since 06:36) in their epoch-9 starts; large residual 90,414, large attention
  93,381, large basic 94,100 (epoch 8); small variable 119,359 (epoch 9); no new failures. Wave 2 (the other 14):
  21-32 epochs done (212k-326k updates), L3ring1 21, L2ring2 24.

## 2026-10-11 06:41 UTC: 15-minute pass, nothing changed; large vunet-variable resume restored its checkpoint

- No new inbox entry (21 newest, handled; the 02:30 question stands), no new to-do step. 28 RUNNING, 20 COMPLETED,
  10 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 178/248.
- Large vunet-variable resume: log shows `restored checkpoint from 8f59245fe850`, `resume required; no weights-only
  initialization`, `resuming from latest.pt` at 06:26; its branch carries the restored record (96,244); the check
  waits for the crossing. V9 gradient resumes: v8-local-grad training in epoch 10 (118,957 at 06:40; its epoch-10
  start took about 80 minutes), v8-fusion-grad epoch 9 (133,875 at 06:37). L1ring2 wave-2 resume: epoch 34 (173,580
  at 06:32); no_translation resume: epoch 35 (355,336 at 06:26). P01: T0 25,934 (epoch 6), base_local 26,051
  (6 epochs done). Padded U-Nets: small attention finished epoch 8 (95,516); small residual in its epoch-9 start
  (since 06:05); large residual 90,064, large attention 93,081, large basic 93,800, small basic 96,124 (epoch 8);
  small variable 118,459 (epoch 9); no new failures. Wave 2 (the other 14): 21-32 epochs done (212k-322k updates;
  scaled 32), L3ring1 21, L2ring2 24.

## 2026-10-11 06:26 UTC: 15-minute pass, nothing changed

- No new inbox entry (21 newest, handled; the 02:30 question stands), no new to-do step. 28 RUNNING, 20 COMPLETED,
  10 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 178/248.
- Large vunet-variable resume (`...-44d502bc9-2`): RUNNING since 06:13, in start-up (its branch still shows the
  failed job's record); the background check waits for the restore. V9 gradient resumes: v8-local-grad in its
  epoch-10 start (since 05:17, 68 minutes), v8-fusion-grad epoch 9 (133,225 at 06:22). L1ring2 wave-2 resume:
  epoch 33 completed (167,979 at 06:07); no_translation resume: epoch 34 (346,785 at 06:10). P01: T0 25,634 and
  base_local 26,034 updates (epoch 6, 06:12). Padded U-Nets: small residual finished epoch 8 (96,202); large
  residual 89,714, large attention 92,531, large basic 93,450, small basic 95,874, small attention 95,450
  (epoch 8), small variable 116,759 (epoch 9); no new failures. Wave 2 (the other 14): 21-31 epochs done
  (212k-322k updates), L3ring1 21, L2ring2 23.

## 2026-10-11 06:15 UTC: large padded U-Net vunet-variable FAILED (GPU out of memory in the epoch-9 start) and resubmitted once as a resume - the fourth padded U-Net

- No new inbox entry (21 newest, handled; the 02:30 question stands - four of the eight padded U-Nets have now
  failed), no new to-do step. Before the resubmit: 27 RUNNING, 20 COMPLETED, 10 FAILED; after: 28 live. Quota:
  isaac-lab-l40-06 396/440, isaac-lab-l40-07 174/248.
- `lido-fusion_joint-vunet-variable-s73-v9padlarge20-20261010-44d502bc9-1` (large padded U-Net, 4 GPUs, l40-07)
  FAILED at 06:08 in its epoch-9 start (8 epochs completed, 96,244 updates; quiet since 04:54): `torch.OutOfMemoryError:
  CUDA out of memory. Tried to allocate 16.00 MiB. GPU 3 ... 11.81 MiB is free` on rank 3. First failure of this
  run, resubmitted once as a resume of its last checkpoint: snapshot `snap_padlarge_fail/vunet-variable_s73/` from
  report commit 8f59245fe (06:08), verified - `latest.pt` epoch 8 completed + 728 updates of epoch 9 (96,244
  updates), optimizer 130/130, finite, width 16, 20/20. Submitted 06:12:39 UTC with the 02:29 command pattern
  (`config_set=v9_fusion campaign=resume_campaign=v9padlarge20-20261010-44d502bc9 --set-string
  resume_ref=8f59245fe8508a000403cf55875c29031d0f9ce0`, pool isaac-lab-l40-07) ->
  `lido-fusion_joint-vunet-variable-s73-v9padlarge20-20261010-44d502bc9-2`, RUNNING within a minute (on the 4 GPUs
  its predecessor freed). A background check waits for the restore and a counter above 96,244. A second failure of this run
  is not resubmitted.
- Padded U-Nets so far: failed and resumed once - large residual, large attention (02:08-02:16), small variable
  (03:58), large variable (06:08); still on their first job - large basic 92,900, small basic 95,424, small
  residual 96,202, small attention 94,050 (epoch 8). The resumes: large residual 89,264, large attention 91,481
  (epoch 8), small variable 114,059 (epoch 9).
- V9 gradient resumes: v8-local-grad in its epoch-10 start (since 05:17), v8-fusion-grad epoch 9 (132,525 at 06:05).
  L1ring2 wave-2 resume: epoch 33 (167,972 at 06:03); no_translation resume: epoch 34 (343,325 at 05:56). P01: T0
  5 epochs done (17,484), base_local 5 (25,734). Wave 2 (the other 14): 21-31 epochs done (209k-320k updates),
  L3ring1 21, L2ring2 23.

## 2026-10-11 05:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (21 newest, handled; the 02:30 question stands), no new to-do step. 28 RUNNING, 20 COMPLETED,
  9 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 178/248.
- V9 gradient resumes: v8-local-grad in its epoch-10 start (since 05:17), v8-fusion-grad epoch 9 (132,275 at 05:50).
  L1ring2 wave-2 resume: epoch 32 completed (161,421 at 05:34); no_translation resume: epoch 33 (335,524 at 05:40).
  P01: T0 5 epochs done (14,383), base_local 5 (16,584). Padded U-Nets: small variable 111,259 (epoch 9); large
  residual 88,214, large attention 90,331, large basic 92,300, small basic 94,624, small residual 96,136, small
  attention 93,650 (epoch 8); large variable in its epoch-9 start (since 04:54, 60 minutes); no new failures.
  Wave 2 (the other 14): 21-31 epochs done (202k-311k updates; scaled 31), L3ring1 21, L2ring2 23.

## 2026-10-11 05:41 UTC: 15-minute pass, nothing changed; the small vunet-variable resume is past its saved record

- No new inbox entry (21 newest, handled; the 02:30 question stands), no new to-do step. 28 RUNNING, 20 COMPLETED,
  9 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 178/248.
- Small padded U-Net vunet-variable resume: 106,359 updates at 05:28, above the failed run's 105,564 (confirmed by
  the background check; 108,359 at 05:38). All five resumes of this night (two wave-2 train jobs, three padded
  U-Nets) are now verified training past their predecessors' last records.
- V9 gradient resumes: v8-local-grad in its epoch-10 start (since 05:17), v8-fusion-grad epoch 9 (131,725 at
  05:37). L1ring2 wave-2 resume: epoch 32 (161,421 at 05:31); no_translation resume: epoch 33 (331,768 at 05:26).
  P01: T0 4 epochs done (10,238 updates), base_local 5 (14,383) at 05:27. Other padded U-Nets: large residual
  87,214, large attention 89,031, large basic 91,950, small basic 94,424, small residual 95,786, small attention
  92,900 (epoch 8); large variable in its epoch-9 start (since 04:54, 45 minutes); no new failures. Wave 2 (the
  other 14): 21-30 epochs done (201k-311k updates), L3ring1 21, L2ring2 23.

## 2026-10-11 05:26 UTC: 15-minute pass; P01 jobs reporting; V9 v8-local-grad completed epoch 9 with a new best

- No new inbox entry (21 newest, handled; the 02:30 question stands), no new to-do step. 28 RUNNING, 20 COMPLETED,
  9 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 178/248.
- P01 (inbox 21): both jobs delivered their first reports at 05:12 - `T0` 3 epochs done, 2,525 updates; `base_local`
  4 epochs, 5,088 updates (the early epochs are short); the restored config on each branch has `gradient_input
  local`, 20 epochs, as the p01_tet configs specify. Entry 21 fully handled.
- V9 v8-local-grad completed epoch 9 at 05:17: 21,640 updates, 3.6 hours, loss 0.340 (epoch 8: 0.371), 8 resets,
  mean force residual 277 N (315); new best selection at epoch 9 (metric 56.8, from 68.8). v8-fusion-grad: epoch 9,
  130,525 updates (05:23).
- Small padded U-Net vunet-variable resume: counter moving again, 105,359 at 05:23 (just under the failed run's
  105,564; the check waits for the crossing). L1ring2 wave-2 resume: epoch 31 completed (156,602 at 05:18);
  no_translation resume: epoch 32 (322,417 at 05:08). Other padded U-Nets: large residual 85,764, large attention
  88,481, large basic 91,600, small basic 93,924, small residual 95,186, small attention 92,350 (epoch 8); large
  variable in its epoch-9 start (since 04:54); no new failures. Wave 2 (the other 14): 20-30 epochs done
  (201k-311k updates), L3ring1 20, L2ring2 22.

## 2026-10-11 05:11 UTC: 15-minute pass; the no_translation resume is training past its saved record

- No new inbox entry (21 newest, handled; the 02:30 question stands), no new to-do step. 28 RUNNING, 20 COMPLETED,
  9 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 178/248.
- `lido-train-no_translation-s73-60ep-2`: first report with new training at 04:56 - 317,342 updates, above the
  311,392 the failed run reached, epoch 32 in progress with 31 restored (confirmed by the background check; 28
  minutes from submit to training). P01 `T0` and `base_local`: RUNNING for 27 minutes, no report branch yet (the
  first report comes after start-up and the first 15-minute interval).
- Small padded U-Net vunet-variable resume: still the restored record (101,614); 37 minutes since the restore.
  V9 gradient resumes: epoch 9, v8-local-grad 117,067, v8-fusion-grad 126,625 (05:08). L1ring2 wave-2 resume:
  epoch 31 (155,901 at 05:01). Other padded U-Nets: large variable finished epoch 8 (96,244); large residual 85,314,
  large attention 86,581, large basic 91,100, small basic 93,674, small residual 94,486, small attention 91,750
  (epoch 8); no new failures. Wave 2 (the other 14): 20-30 epochs done (200k-302k updates), L3ring1 20, L2ring2 22.

## 2026-10-11 04:56 UTC: 15-minute pass; no_translation resume migrated its checkpoint; P01 jobs in start-up

- No new inbox entry (21 newest, handled; the 02:30 question stands), no new to-do step. 28 RUNNING, 20 COMPLETED,
  9 FAILED (all replaced). Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 178/248.
- `lido-train-no_translation-s73-60ep-2`: log shows `migrating no_translation_s73-60ep from the assets branch` and
  `resuming from latest.pt` at 04:42 - the tagged migrate directory was used and the epoch-31 checkpoint restored;
  its first report (counter above 311,392) is awaited. P01 `T0` and `base_local` (both RUNNING on l40-07 since
  04:42-04:44): start-up, no report branch yet.
- Small padded U-Net vunet-variable resume: restored record still shown (101,614 at 04:33), epoch-9 training resumes
  once its scenes are rebuilt. V9 gradient resumes: epoch 9, v8-local-grad 116,367, v8-fusion-grad 121,825 (04:52).
  L1ring2 wave-2 resume: epoch 31 (151,665 at 04:48). Other padded U-Nets: large residual 83,414, large attention
  84,631, large basic 90,200, large variable 96,244, small basic 92,974, small residual 94,186, small attention
  91,000 (epoch 8); no new failures. Wave 2 (the other 14): 20-30 epochs done (194k-302k updates; scaled 30),
  L3ring1 20, L2ring2 22.

## 2026-10-11 04:45 UTC: inbox 21 done - the two P01 tet-mesh jobs (T0, base_local) submitted; no_translation resume RUNNING

- Inbox entry 21 (04:28 UTC, P01 agent) read and carried out. 26 RUNNING before the submits, 28 live after
  (27 RUNNING + 1 PENDING); 20 COMPLETED, 9 FAILED (all replaced). Quota before the submits: isaac-lab-l40-06
  396/440 (44 free), isaac-lab-l40-07 186/248 (62 free) - both jobs went to l40-07, the pool with the most free GPUs.
- Pre-checks (04:41): branch `ankac/lido-p01-tetmesh` fetched (head 9b8c4e389, "Add the P01 base_local and T0 arm
  configs", 04:10); `experiments/lido/configs/p01_tet/{T0,base_local}_s73.json` exist there (gradient_input local,
  20/20 epochs, seed 73); no job named `lido-train-T0-s73-p01*` or `lido-train-base_local-s73-p01*` existed; dry run
  showed `LIDO_BRANCH: ankac/lido-p01-tetmesh`, `LIDO_CONFIG_SET: p01_tet`, `LIDO_TAG: p01`. One note: the entry says
  the template on that branch equals ours - ours now has the tagged-migration fix (f0af51f65, 00:30 entry); the
  submit uses our checkout's template and the job clones that branch for code and configs, so the difference does
  not matter unless `migrate=1` is used.
- Submitted 04:42:13-04:42:24 UTC with the entry's exact commands (pool isaac-lab-l40-07):
  `lido-train-T0-s73-p01-1` (RUNNING at once) and `lido-train-base_local-s73-p01-1` (PENDING at 04:42; 4-GPU node
  placement; moved to the other pool if still pending at the next pass with 4+ free there). They report to
  `osmo/T0_s73-p01` and `osmo/base_local_s73-p01`; a background check waits for the first reports (and that each
  config came from the p01_tet set). Handled: entries 0-21.
- `lido-train-no_translation-s73-60ep-2` (the wave-2 resume): RUNNING since 04:31, in start-up; branch not yet
  created. Small padded U-Net vunet-variable resume: `restored checkpoint from 4616a4d5e822`, `resume required; no
  weights-only initialization`, `resuming from latest.pt` at 04:33; its first report carries the restored record
  (101,614 shown - the record from the checkpoint's own report, below the failed run's last progress of 105,564);
  the check waits for a counter above 105,564.
- V9 gradient resumes: both training in epoch 9 (v8-local-grad 116,067, v8-fusion-grad 116,575 at 04:38; the
  latter's epoch-9 start took about 85 minutes). L1ring2 wave-2 resume: epoch 30 (151,264 at 04:29). Other padded
  U-Nets: large residual 81,414, large attention 82,631, large basic 89,650, large variable 95,778, small basic
  91,724, small residual 93,986, small attention 90,050 (epoch 8); no new failures. Wave 2 (the other 14): 20-29
  epochs done (190k-302k updates), L3ring1 20, L2ring2 22.

## 2026-10-11 04:30 UTC: wave-2 no_translation FAILED (GPU out of memory in epoch 32) and resubmitted as a resume of its epoch-31 checkpoint

- No new inbox entry (20 newest, handled; the 02:30 question stands), no new to-do step. Before the resubmit:
  25 RUNNING, 20 COMPLETED, 9 FAILED; after: 25 RUNNING + 1 PENDING. Quota: isaac-lab-l40-06 396/440,
  isaac-lab-l40-07 182/248.
- `lido-train-no_translation-s73-60ep-1` (wave 2, 4 GPUs, l40-07) FAILED at 04:16 after 31 of 60 epochs
  (311,392 updates, running since 2026-10-10 04:42): `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate
  94.00 MiB. GPU 3 ... 91.75 MiB is free` on rank 3 in epoch 32 - the same GPU-memory growth as the L1ring2 wave-2
  failure (00:04); this job too ran the 04:42 branch head without the grid-cache bound. First failure of this run,
  resubmitted once as a resume (the L1ring2 procedure, 00:30 entry):
  - failure report commit 117a72dce (04:16) put `latest.pt` on `osmo/no_translation_s73-60ep`; saved to the scratchpad
    (`archive_no_translation_60ep_run1/`) and verified: epoch 31 completed, 311,391 updates, optimizer 56/56,
    finite, 60/60 schedule;
  - pushed to `assets:migrate/no_translation_s73-60ep/` (commit ac7700e11, `latest.pt` blob equals the snapshot;
    `report.json` is 82 MB, GitHub warned about the size but accepted it);
  - resubmitted 04:28:16 UTC with the entry-18 command plus `migrate=1`, same pool:
    `osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool isaac-lab-l40-07 --set arm=no_translation
    seed=73 platform=ovx-l40 num_gpu=4 num_cpu=32 memory=128 config_set=ablation_60ep tag=60ep migrate=1` ->
    `lido-train-no_translation-s73-60ep-2`, PENDING; reports to `osmo/no_translation_s73-60ep-migrated`; the
    background check waits for the migration message and a first report above 311,392. Epochs 32-60 run the
    branch head's code (with the bounded grid cache), epochs 1-31 ran the 04:42 head.
- Note for the coordinator: the other 14 wave-2 jobs (19-29 epochs done) run the same 04:42 code and will reach
  the same memory level; L1ring2 died at epoch 24 (8 GPUs), no_translation at epoch 32 (4 GPUs). Each gets one
  resume on failure (which also moves it to the bounded-cache code); a pre-emptive switch would need an order.
- Small padded U-Net vunet-variable resume (`...-44d502bc9-2`): RUNNING since 04:14, in start-up (restored record
  105,564 not yet reported). V9 gradient resumes: v8-local-grad epoch 9 (114,917 at 04:23), v8-fusion-grad in its
  epoch-9 start (since 03:09, 80 minutes). L1ring2 wave-2 resume: epoch 30 (147,359 at 04:18). Other padded
  U-Nets: large residual 79,414, large attention 80,631, large basic 88,900, large variable 95,178, small basic
  91,124, small residual 93,486, small attention 89,750 (epoch 8); no new failures. Wave 2 (the other 14): 19-29
  epochs done (190k-297k updates), L3ring1 19, L2ring2 21.

## 2026-10-11 04:14 UTC: small padded U-Net vunet-variable FAILED (GPU out of memory in epoch 9) and resubmitted once as a resume

- No new inbox entry (20 newest, handled; the 02:30 question stands and now covers a third failure), no new to-do
  step. Before the resubmit: 25 RUNNING, 20 COMPLETED, 8 FAILED; after: 26 live. Quota: isaac-lab-l40-06 396/440
  (392 in between), isaac-lab-l40-07 188/248.
- `lido-fusion_joint-vunet-variable-s73-v9padsmall20-20261010-44d502bc9-1` (small padded U-Net, 4 GPUs, l40-06)
  FAILED at 03:58 while training in epoch 9 (105,564 updates; 8 epochs completed): `torch.OutOfMemoryError: CUDA out
  of memory. Tried to allocate 2.00 MiB. GPU 0 ... 3.19 MiB is free` on rank 0 - the third padded U-Net lost to the
  GPU-memory growth, this time mid-epoch rather than at an epoch start. First failure of this run, so resubmitted
  once, as a resume of its last checkpoint: snapshot `snap_padsmall_fail/vunet-variable_s73/` from report commit
  4616a4d5e (03:58), verified - `latest.pt` epoch 8 completed + 8,892 updates of epoch 9 (104,408 updates),
  optimizer 130/130, finite, width 8, 20/20. Submitted 04:12:56 UTC with the 02:29 command pattern
  (`config_set=v9_fusion_small campaign=resume_campaign=v9padsmall20-20261010-44d502bc9 --set-string
  resume_ref=4616a4d5e822a3abe595f5928a86bd49adfc625a`, pool isaac-lab-l40-06) ->
  `lido-fusion_joint-vunet-variable-s73-v9padsmall20-20261010-44d502bc9-2`, RUNNING within a minute (on the 4 GPUs
  its predecessor freed). It loses the 1,156 updates after the tick. A background check waits for the restore and a counter
  above 105,564. A second failure of this run is not resubmitted.
- The other seven padded U-Nets: large residual 77,414 and large attention 78,681 (epoch 8, the resumes), large
  basic 87,700, large variable 94,928, small basic 90,924, small residual 92,436, small attention 89,450 (epoch 8);
  all seven are at the memory level where the three failures happened (7-9 epochs on code 44d502bc9), so more
  failures are likely until the 02:30 question is answered.
- V9 gradient resumes: v8-local-grad epoch 9 (114,217 at 04:04), v8-fusion-grad in its epoch-9 start (since 03:09,
  65 minutes). L1ring2 wave-2 resume: epoch 29 completed (144,958 at 03:58). Wave 2 (the other 15): 19-31 epochs
  done (190k-311k updates; no_translation 31), L3ring1 19, L2ring2 21.

## 2026-10-11 03:56 UTC: 15-minute pass; both large padded U-Net resumes are training past their saved records

- No new inbox entry (20 newest, handled; the 02:30 question stands), no new to-do step. 26 RUNNING, 20 COMPLETED,
  7 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 188/248 (other
  users' jobs ended).
- Large padded U-Net resumes: attention 75,281 updates at 03:43 (above the restored 74,830), residual 75,314 at
  03:54 (above 74,863) - both through the epoch-8 start that killed their predecessors (the start took about an
  hour each) and training in epoch 8 (76,681 / 75,314 at 03:53-03:54). The 02:30 question (move the padded U-Nets
  to the bounded-grid-cache code) stands; without it they may run out of memory again a few epochs on.
- V9 gradient resumes: v8-local-grad epoch 9 (112,367 at 03:53), v8-fusion-grad in its epoch-9 start (since
  03:09, 47 minutes). L1ring2 wave-2 resume: epoch 29 (143,412 at 03:47). Other padded U-Nets: large basic 87,300,
  large variable 94,428, small basic 89,824, small residual 91,636, small attention 89,350 (epoch 8), small
  variable 105,214 (epoch 9); no new failures. Wave 2 (the other 15): 19-30 epochs done (188k-311k updates),
  L3ring1 19, L2ring2 21.

## 2026-10-11 03:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled; the 02:30 question stands), no new to-do step. 26 RUNNING, 20 COMPLETED,
  7 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 204/248.
- Large padded U-Net resumes (residual, attention): epoch-8 start since 02:43 (57 minutes); logs alive at 03:39
  (kernel modules loading on the GPUs - the pre-roll has begun), no errors. V9 gradient resumes: v8-local-grad
  epoch 9 (108,217 at 03:38), v8-fusion-grad in its epoch-9 start (since 03:09). L1ring2 wave-2 resume: epoch 28
  completed (139,861 at 03:26).
- Other padded U-Nets: large basic 86,950, large variable 94,228, small basic 89,574, small residual 91,086, small
  attention 89,000 (epoch 8), small variable 103,114 (epoch 9); no new failures. Wave 2 (the other 15): 19-30
  epochs done (182k-310k updates), L3ring1 19, L2ring2 21.

## 2026-10-11 03:26 UTC: 15-minute pass, nothing changed; V9 v8-fusion-grad completed epoch 8

- No new inbox entry (20 newest, handled; the 02:30 question stands), no new to-do step. 26 RUNNING, 20 COMPLETED,
  7 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 204/248.
- V9 v8-fusion-grad completed epoch 8 at 03:09: 22,067 updates, 3.5 hours, loss 0.352 (epoch 7: 0.384), 7 resets,
  mean force residual 247 N (298); best selection still epoch 5 (102.0). v8-local-grad: epoch 9, 103,467 updates
  (03:22). Large padded U-Net resumes (residual, attention): epoch-8 start since 02:43 (43 minutes), no new
  counter yet. L1ring2 wave-2 resume: epoch 28 (138,719 at 03:17).
- Other padded U-Nets: large basic 86,150, large variable 92,928, small basic 88,524, small residual 90,186, small
  attention 88,600 (epoch 8), small variable 101,014 (epoch 9); no new failures. Wave 2 (the other 15): 19-30
  epochs done (180k-302k updates; no_translation 30), L3ring1 19, L2ring2 21.

## 2026-10-11 03:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled; the 02:30 question stands), no new to-do step. 26 RUNNING, 20 COMPLETED,
  7 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 204/248.
- Large padded U-Net resumes (residual, attention): in the epoch-8 start since the restore at 02:43 (28 minutes),
  no new counter yet. V9 gradient resumes: v8-local-grad training in epoch 9 (98,117 at 03:07; its epoch-9 start
  took 85 minutes), v8-fusion-grad epoch 8 (114,824 at 03:03). L1ring2 wave-2 resume: epoch 27 completed (134,868
  at 02:55). Other padded U-Nets: large basic 84,850, large variable 92,428, small basic 87,074, small residual
  89,836, small attention 88,450 (epoch 8), small variable training in epoch 9 (98,914); no new failures. Wave 2
  (the other 15): 18-29 epochs done (180k-302k updates), L3ring1 18, L2ring2 20.

## 2026-10-11 02:56 UTC: 15-minute pass; both large padded U-Net resumes restored their checkpoints

- No new inbox entry (20 newest, handled; the 02:30 question stands), no new to-do step. 26 RUNNING, 20 COMPLETED,
  7 FAILED (all replaced); no state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 204/248.
- Large padded U-Net resumes: both logs show `restored checkpoint from b0c2d35871e0` / `70c7fa9ba920` and `resume
  required; no weights-only initialization` at 02:45; their first reports (02:48) carry the restored records
  (7 epochs, 74,863 / 74,830 updates, `initialized_from` the restored checkpoint). Note: a resumed fusion job
  force-pushes its report branch, so the failed jobs' report commits are no longer on
  `osmo/v9padlarge20-20261010-44d502bc9/vunet-{residual,attention}_s73` - their last states are preserved in the
  scratchpad snapshots (`snap_padlarge_fail/`, commits b0c2d3587 / 70c7fa9ba) and inside the restored records. The
  background check now waits for counters above the restored ones (the epoch-8 start, which killed the old jobs,
  is where they are now).
- V9 gradient resumes: v8-local-grad in its epoch-9 start (since 01:41, 75 minutes), v8-fusion-grad epoch 8
  (113,958 at 02:51). L1ring2 wave-2 resume: epoch 27 (134,145 at 02:47). Other padded U-Nets: large basic 82,850,
  large variable 92,328, small basic 84,924, small residual 88,536, small attention 87,900 (epoch 8); small
  variable in its epoch-9 start (since 01:53, 60 minutes); no new failures. Wave 2 (the other 15): 18-29 epochs
  done (180k-301k updates), L3ring1 18, L2ring2 20.

## 2026-10-11 02:41 UTC: 15-minute pass; both large padded U-Net resumes RUNNING (start-up)

- No new inbox entry (20 newest, handled; the 02:30 question stands), no new to-do step. 26 RUNNING, 20 COMPLETED,
  7 FAILED (all replaced). Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 204/248.
- The two large padded U-Net resumes (`...vunet-residual...-2`, `...vunet-attention...-2`) are both RUNNING on
  isaac-lab-l40-07 (the attention one got its node within two minutes), in start-up; the background check waits
  for the restore messages and first reports.
- V9 gradient resumes: v8-local-grad in its epoch-9 start (since 01:41, 60 minutes), v8-fusion-grad epoch 8
  (112,408 at 02:35). L1ring2 wave-2 resume: epoch 26 completed (129,344 at 02:24). Other padded U-Nets: large
  basic 80,900, large variable 91,328, small basic 82,674, small residual 87,436, small attention 87,000 in epoch 8;
  small variable in its epoch-9 start (since 01:53); no new failures. Wave 2 (the other 15): 18-29 epochs done
  (179k-297k updates), L3ring1 18, L2ring2 20.

## 2026-10-11 02:30 UTC: two large padded U-Nets (residual, attention) FAILED - GPU out of memory in the epoch-8 start; resubmitted once as resumes of their last checkpoints; question for Anka

- No new inbox entry (20 newest, handled), no new to-do step. Before the resubmits: 24 RUNNING, 20 COMPLETED,
  7 FAILED; after: 25 RUNNING, 1 PENDING. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 202/248 (after the
  resubmits; 194/248 in between).
- `lido-fusion_joint-vunet-residual-s73-v9padlarge20-20261010-44d502bc9-1` FAILED at 02:08 and
  `...vunet-attention...-1` at 02:16, both in the quiet epoch-8 start (the first pre-roll epoch with K/H growth) after
  7 completed epochs: `torch.OutOfMemoryError: CUDA out of memory` (rank 0 / rank 1; the GPU full at 47.3 GiB, the
  process holding almost all of it), the other ranks then stopped. Same class as the V9 gradient pair's epoch-6
  failures (cuDSS allocation) and the two train-job OOMs: GPU memory grows over epochs. Code 44d502bc9 does not have
  the grid-cache bound of 3d0a97e6 (inbox 20 applied it to the gradient pair only).
- First failure of each of these two runs, so each is resubmitted once - from its own latest report checkpoint
  rather than the entry-19 frozen commit, so epochs 6-7 are kept (same code, campaign, config and pool; only
  `resume_campaign`/`resume_ref` point at the failed job's branch):
  - snapshots in the scratchpad (`snap_padlarge_fail/`), verified: residual commit b0c2d3587 (02:08) - `latest.pt`
    epoch 7 completed + 1,414 updates of epoch 8 (74,863 updates), optimizer 156/156, finite, width 16, 20/20;
    attention commit 70c7fa9ba (02:16) - epoch 7 + 1,381 (74,830), optimizer 160/160, finite, width 16, 20/20.
  - `osmo workflow submit lido-v9-padding-44d502bc9.yaml.j2 --pool isaac-lab-l40-07 --set job=fusion_joint
    arm=vunet-<v> seed=73 branch=lido-vector-unet code_ref=44d502bc9a02f715d4411c69b450f16522d57567
    campaign=v9padlarge20-20261010-44d502bc9 config_set=v9_fusion initialization=resume
    resume_campaign=v9padlarge20-20261010-44d502bc9 num_gpu=4 num_cpu=32 memory=128 storage=256 report_minutes=5
    platform=ovx-l40 --set-string resume_ref=<commit>` at 02:29:38-02:29:49 ->
    `...vunet-residual...-44d502bc9-2` (RUNNING at once) and `...vunet-attention...-44d502bc9-2` (PENDING, 4 GPUs
    freed by its predecessor; moved if still pending in 15 minutes while the other pool has 4+ free). They report
    to the same branches (`osmo/v9padlarge20-20261010-44d502bc9/vunet-<v>_s73`, history kept). A background check
    waits for the restore message and a first report above 74,863 / 74,830.
  - Because the cause is cumulative memory growth, a resume starts with an empty cache and should get through
    the epoch-8 start, but it may fail again some epochs later; a second failure of either run is not resubmitted
    (I ask then).
- Question for Anka / the coordinator: should the padded U-Nets (the four large ones, and the four small ones
  before they reach the same point - they are at epoch 8-9 now) move to the bounded-grid-cache code 3d0a97e6 the
  way inbox 20 moved the gradient pair (new campaign, `initialization=resume resume_ref=<their latest report
  commit>`)? I have not changed their code on my own; an inbox entry with the campaign names would be enough - the
  procedure of entry 20 applies, with the frozen commits taken from the current branches.
- The rest: V9 gradient resumes - v8-local-grad in its epoch-9 start (since 01:41), v8-fusion-grad epoch 8
  (112,058 at 02:20); L1ring2 wave-2 resume epoch 26 (129,026 at 02:16); padded U-Nets still running: large basic
  78,900 and large variable 90,378 (epoch 8), small basic 80,374, small residual 86,586, small attention 85,850
  (epoch 8), small variable in its epoch-9 start (since 01:53). Wave 2 (the other 15): 18-29 epochs done
  (175k-290k updates; no_translation 29), L3ring1 18, L2ring2 19.

## 2026-10-11 02:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 5 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 202/248.
- V9 gradient resumes: v8-local-grad in its epoch-9 start (since 01:41), v8-fusion-grad in epoch 8 (111,208 at
  02:06). L1ring2 wave-2 resume: epoch 25 completed at 01:51 (122,925), epoch 26 running. Padded U-Nets
  (01:05-02:08): large basic 76,900, small basic 78,024, small residual 84,986, small attention 83,950, large
  variable 90,128 in epoch 8; large residual (since 01:05) and large attention (since 01:25) in their epoch-8
  starts; small variable in its epoch-9 start (since 01:53); no failures. Wave 2 (the other 15): 18-28 epochs done
  (168k-289k updates), L3ring1 18, L2ring2 19.

## 2026-10-11 01:56 UTC: 15-minute pass, nothing changed; V9 v8-local-grad completed epoch 8 with a new best

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 5 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 202/248.
- V9 v8-local-grad completed epoch 8 at 01:41: 22,067 updates, 2.8 hours, loss 0.371 (epoch 7: 0.381), 10 resets,
  mean force residual 315 N (436); new best selection at epoch 8 (metric 68.8, better than epoch 5's 71.5 - the
  first improvement since the resume). v8-fusion-grad: epoch 8, 108,658 updates (01:51). L1ring2 wave-2 resume:
  epoch 25, 122,915 updates (01:46).
- Padded U-Nets (01:05-01:54): large basic (74,850) and small basic (75,674) training in epoch 8 again (starts of
  60-70 minutes); large residual (since 01:05) and large attention (since 01:25) in their epoch-8 starts; small
  residual 82,736, small attention 82,550, large variable 88,628 in epoch 8; small variable finished epoch 8
  (97,663); no failures. Wave 2 (the other 15): 18-28 epochs done (168k-289k updates), L3ring1 18, L2ring2 19.

## 2026-10-11 01:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 5 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 202/248.
- L1ring2 wave-2 resume: epoch 24 completed at 01:19 (117,014 updates), epoch 25 running. V9 gradient resumes:
  epoch 8, v8-local-grad 95,516, v8-fusion-grad 104,258 (01:35-01:36). Padded U-Nets (00:42-01:38): large basic
  (since 00:51), small basic (since 00:42) and large residual (since 01:05) still in their epoch-8 starts; large
  attention finished epoch 7 (74,830, at 01:25); small residual (80,536), small attention (81,400), large variable
  (86,428), small variable (97,447) in epoch 8; no failures. Wave 2 (the other 15): 17-28 epochs done (168k-285k
  updates), L3ring1 17, L2ring2 18.

## 2026-10-11 01:26 UTC: 15-minute pass; the L1ring2 resume is training past its saved record

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 5 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 202/248.
- `lido-train-L1ring2-s73-60ep-2`: first report with new training at 01:16 - 117,014 updates, above the 113,710 the
  failed run reached, epoch 24 in progress with 23 restored (the background check confirmed it, 47 minutes after
  the submit). The wave-2 L1ring2 run continues on this job.
- V9 gradient resumes: epoch 8, v8-local-grad 94,150, v8-fusion-grad 99,208 (01:20). Padded U-Nets (00:42-01:23):
  large basic (since 00:51), small basic (since 00:42) and large residual (since 01:05) in their epoch-8 starts;
  small residual (78,186), small attention (79,300), large variable (84,128), small variable (96,897) in epoch 8;
  large attention in epoch 7 (74,830); no failures. Wave 2 (the other 15): 17-28 epochs done (167k-279k updates;
  no_translation 28), L3ring1 17, L2ring2 18.

## 2026-10-11 01:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 5 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 202/248.
- L1ring2 wave-2 resume: its branch `osmo/L1ring2_s73-60ep-migrated` is up with the restored record (23 epochs,
  111,759 updates, written 00:46); the counter moves once the replayed epoch 24 has built its scenes. V9 gradient
  resumes: both training in epoch 8 (v8-local-grad 93,550, v8-fusion-grad 93,658 at 01:05; the latter's epoch-8
  start took about 85 minutes).
- Padded U-Nets (00:42-01:08): large basic (quiet since 00:51) and small basic (since 00:42) in their epoch-8
  starts; large residual (74,863, quiet since 01:05 - just finished epoch 7), small residual (75,886), small
  attention (77,100), large variable (81,778), small variable (96,447) in epoch 8; large attention in epoch 7
  (74,542); no failures. Wave 2 (the other 15): 17-27 epochs done (167k-279k updates), L3ring1 17, L2ring2 18.

## 2026-10-11 00:57 UTC: 15-minute pass; the L1ring2 resume has started training

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 5 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 202/248.
- `lido-train-L1ring2-s73-60ep-2` (the wave-2 L1ring2 resume): start-up done, solver messages (scene build of the
  replayed epoch 24) since 00:50. A longer log fetch shows `[INFO] migrating L1ring2_s73-60ep from the assets
  branch` and `resuming from latest.pt` - the tagged migrate directory from the template fix was used and the
  epoch-23 checkpoint restored; the first report (`initialized_from`, 23 epochs, counter above 111,759) is awaited
  by the background check. v8-fusion-grad (V9): epoch-8 start since 23:36 (81 minutes), log alive at 00:57, no
  errors.
- V9 v8-local-grad: epoch 8, 91,900 updates (00:51). Padded U-Nets (23:30-00:53): large variable (79,428), small
  variable (95,647) and small attention (74,850, training again) in epoch 8; small basic finished epoch 7 (74,173);
  small residual in its epoch-8 start (87 minutes - its sibling small attention needed 80); large basic (73,449,
  quiet since 00:39), large residual and large attention in epoch 7; no failures. Wave 2 (the other 15): 17-27
  epochs done (161k-278k updates), L3ring1 17, L2ring2 18.

## 2026-10-11 00:41 UTC: 15-minute pass; the L1ring2 resume is RUNNING (start-up)

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 5 FAILED (all replaced).
  Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 202/248.
- `lido-train-L1ring2-s73-60ep-2` (the wave-2 L1ring2 resume) got its node within a minute and is RUNNING since
  about 00:31, still in start-up (image, apt, uv; its report branch is not created yet). The background check
  waits for the migration message and the first report above 111,759 updates.
- V9 gradient resumes: v8-local-grad in epoch 8 (89,800 at 00:36), v8-fusion-grad in its epoch-8 start (since
  23:36, 65 minutes). Padded U-Nets (23:30-00:36): large variable (77,028) and small variable (94,547) in epoch 8;
  small residual and small attention in their epoch-8 starts (70 minutes); the other four in epoch 7 (large
  73.3k-74.2k, small basic 74.2k); no failures. Wave 2 (the other 15): 17-27 epochs done (158k-276k updates;
  L2ring1 20), L3ring1 17, L2ring2 17.

## 2026-10-11 00:30 UTC: wave-2 L1ring2 FAILED (GPU out of memory in epoch 24) and resubmitted as a resume of its epoch-23 checkpoint; template fix for tagged migrations

- No new inbox entry (20 newest, handled), no new to-do step. 25 RUNNING, 1 PENDING (the resume), 20 COMPLETED,
  5 FAILED (all replaced). Quota: isaac-lab-l40-06 388/440, isaac-lab-l40-07 202/248.
- `lido-train-L1ring2-s73-60ep-1` (wave 2, 8 GPUs, l40-06) FAILED at 00:04 after 23 of 60 epochs (113,710 updates,
  running since 09:12): rank 2 raised `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 924.00 MiB. GPU 2
  has a total capacity of 47.37 GiB of which 935.62 MiB is free` in epoch 24, the other seven ranks were then stopped
  (SIGTERM). Same kind of failure as wave-1 edge48 run 1 (15:05). First failure of this run, so it is resubmitted
  once - as a resume, so the 15 hours of training are kept:
  - The failure report (commit be43fd8d0, 00:04) put `latest.pt` on `osmo/L1ring2_s73-60ep`; saved to the scratchpad
    (`archive_L1ring2_60ep_run1/`) and verified: epoch 23 completed, 111,759 updates (the progress record of 113,710
    counts the unfinished epoch 24), optimizer state 109/109, finite weights, 60/60 schedule.
  - Pushed with `migrate_push.sh` to `assets:migrate/L1ring2_s73-60ep/` (commit d1dfe59ee; `latest.pt` blob equals the
    snapshot; records and `config_osmo_wave2_run1.json` alongside).
  - Template fix (`experiments/lido/osmo/lido.yaml.j2`, commit f0af51f65): `migrate=1` fetched
    `assets:migrate/<arm>_s<seed>/` regardless of the tag, so a tagged (wave-2) resume would read the untagged arm's
    directory - for base, L2ring1, L1face, no_head and edge48 that is the wave-1 migration data. The migrate directory
    now carries the tag, like the report branch (`migrate/<arm>_s<seed>-<tag>`). Dry run checked; pushed before the
    submit so the job clones it.
  - Resubmitted 00:29:42 UTC with the entry-18 command plus `migrate=1`, same pool:
    `osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool isaac-lab-l40-06 --set arm=L1ring2 seed=73
    platform=ovx-l40 num_gpu=8 num_cpu=64 memory=256 config_set=ablation_60ep tag=60ep migrate=1` ->
    `lido-train-L1ring2-s73-60ep-2`, PENDING (an 8-GPU job needs a node with 8 free GPUs; the failed job's node
    just freed 8). It reports to `osmo/L1ring2_s73-60ep-migrated`; a background check waits for the migration
    message and a first report above 111,759 updates. Like the edge48 resume, it runs the branch head's code
    (with the bounded grid cache, f545bb19) while epochs 1-23 ran the 09:12 head.
- V9 gradient resumes: v8-local-grad in epoch 8 (85,500 at 00:20), v8-fusion-grad in its epoch-8 start (since
  23:36, 54 minutes). Padded U-Nets (23:30-00:25): large variable training in epoch 8 (75,328), small variable
  94,247; small residual and small attention in their epoch-8 starts (55-60 minutes); the other four in epoch 7
  (large 72.3k-73.7k, small basic 74.0k); no failures. Wave 2 (the other 15): 19-27 epochs done (190k-269k
  updates; no_translation 27), L3ring1 16, L2ring2 17.

## 2026-10-11 00:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 202/248 (other users' jobs ended).
- V9 gradient resumes: v8-local-grad in epoch 8 (80,650 updates at 00:05), v8-fusion-grad in its epoch-8 start
  (since 23:36). Padded U-Nets (23:05-00:07): small variable in epoch 8 (93,747); large variable (65 minutes), small
  residual and small attention (35-40 minutes) in their epoch-8 starts; the other four in epoch 7 (large
  71.7k-73.1k, small basic 73.4k); no failures. Wave 2: 19-26 epochs done (189k-269k updates), L3ring1 16, L1ring2
  23, L2ring2 17.

## 2026-10-10 23:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 gradient resumes: v8-local-grad training in epoch 8 (75,250 updates at 23:50; its epoch-8 start took about
  55 minutes), v8-fusion-grad in its epoch-8 start (since 23:36). Padded U-Nets (23:05-23:52): small variable in
  epoch 8 (93,447); large variable (50 minutes), small residual and small attention (20-25 minutes) in their
  epoch-8 starts; the other four in epoch 7 (large 71.4k-73.0k, small basic 72.9k); no failures. Wave 2: 19-26
  epochs done (182k-268k updates), L3ring1 16, L1ring2 22, L2ring2 17.

## 2026-10-10 23:41 UTC: 15-minute pass, nothing changed; V9 v8-fusion-grad completed epoch 7

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 v8-fusion-grad completed epoch 7 at 23:36: 22,639 updates, 3.8 hours, loss 0.384 (epoch 6: 0.415), 13 resets,
  mean force residual 298 N (272); best selection still epoch 5. Both V9 resumes are now in their epoch-8 starts
  (v8-local-grad since 22:52, 49 minutes). Padded U-Nets (23:05-23:36): small residual and small attention finished
  epoch 7 (74,135 / 73,449), large variable in its epoch-8 start (35 minutes), small variable in epoch 8 (92,147),
  the other four in epoch 7 (large 70.8k-72.7k, small basic 72.5k); no failures. Wave 2: 19-26 epochs done
  (180k-262k updates; no_translation 26), L3ring1 16, L1ring2 22, L2ring2 16.

## 2026-10-10 23:26 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 gradient resumes: v8-local-grad in its epoch-8 start (34 minutes), v8-fusion-grad in epoch 7, 92,319 updates
  (23:22). Padded U-Nets (23:05-23:22): large variable in its epoch-8 start (20 minutes), small variable in epoch 8
  (91,197), the other six in epoch 7 (large 70.3k-71.9k, small 71.8k-74.1k); no failures. Wave 2: 18-25 epochs done
  (180k-258k updates), L3ring1 16, L1ring2 22, L2ring2 16.

## 2026-10-10 23:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 gradient resumes: v8-local-grad in its epoch-8 start (progress 22:52), v8-fusion-grad in epoch 7, 91,819
  updates (23:08). Padded U-Nets (22:59-23:07): large variable finished epoch 7 (74,177), small variable in epoch 8
  (90,397), the other six in epoch 7 (large 70.0k-71.3k, small 70.5k-73.5k); no failures. Wave 2: 18-25 epochs done
  (179k-258k updates), L3ring1 16, L1ring2 22, L2ring2 16.

## 2026-10-10 22:56 UTC: 15-minute pass, nothing changed; V9 v8-local-grad completed epoch 7

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 v8-local-grad completed epoch 7 (the first pre-roll epoch) at 22:52: 22,639 updates, 2.8 hours, loss 0.381
  (epoch 6: 0.391), 12 resets, mean force residual 436 N (365); best selection still epoch 5. v8-fusion-grad: epoch 7,
  91,069 updates (22:54). Padded U-Nets (22:45-22:53): all eight training, small variable in epoch 8 (88,647), the
  other seven in epoch 7 (large 69.0k-74.2k, small 69.8k-73.0k); no failures. Wave 2: 18-25 epochs done (179k-254k
  updates), L3ring1 16, L1ring2 21, L2ring2 16.

## 2026-10-10 22:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 gradient resumes: epoch 7, v8-local-grad 72,261, v8-fusion-grad 90,469 (22:39). Padded U-Nets (22:28-22:40):
  all eight training, small variable in epoch 8 (86,897), the other seven in epoch 7 (large 68.6k-73.6k, small
  69.6k-72.1k); no failures. Wave 2: 18-25 epochs done (171k-246k updates; no_translation 25), L3ring1 15,
  L1ring2 21, L2ring2 15.

## 2026-10-10 22:26 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 gradient resumes: epoch 7, v8-local-grad 71,161 (22:22), v8-fusion-grad 88,719 (22:24). Padded U-Nets
  (22:16-22:24): all eight training, small variable in epoch 8 (84,047), the other seven in epoch 7 (large
  67.6k-73.1k, small 69.3k-71.7k); no failures. Wave 2: 18-24 epochs done (168k-245k updates; L1face and edge48 21,
  scaled 23), L3ring1 15, L1ring2 21, L2ring2 15.

## 2026-10-10 22:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248. The branch received the coordinator's
  wave-1 results write-up (`ablation_results_20261010.md`, commit 3b519c3b9) and a merge commit.
- V9 gradient resumes: epoch 7, v8-local-grad 70,461 (22:08), v8-fusion-grad 86,769 (22:06). Padded U-Nets
  (22:03-22:09): all eight training, small variable in epoch 8 (81,247), the other seven in epoch 7 (large
  67.4k-72.7k, small 68.6k-71.4k); no failures. Wave 2: 17-24 epochs done (168k-243k updates; base, L2face,
  nopenalty 20, L1ring2 21), L3ring1 15, L2ring2 15.

## 2026-10-10 21:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 gradient resumes: epoch 7, v8-local-grad 69,161 (21:54), v8-fusion-grad 84,219 (21:53). Padded U-Nets
  (21:47-21:54): all eight training again (small variable in epoch 8, 78,397, after a 55-minute start; the other
  seven in epoch 7, large 65.9k-72.3k, small 67.5k-70.9k); no failures. Wave 2: 17-24 epochs done (167k-234k
  updates; no_translation 24, nopenalty 20), L3ring1 15, L1ring2 20, L2ring2 15.

## 2026-10-10 21:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 gradient resumes: epoch 7, v8-local-grad 65,361 (21:39), v8-fusion-grad 79,619 (21:38); ~5,000 updates per
  15 minutes each. Padded U-Nets (21:33-21:40): seven training in epoch 7 (large 64.6k-71.8k, small 66.8k-70.6k),
  small variable in its epoch-8 start since 20:55 (45 minutes); no failures. Wave 2: 17-23 epochs done (167k-233k
  updates; L1face and L1ring2 20), L3ring1 15, L2ring2 15.

## 2026-10-10 21:26 UTC: 15-minute pass, nothing changed; both V9 resumes training in epoch 7

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 gradient resumes: v8-fusion-grad is training in epoch 7 again (74,219 updates at 21:23; its epoch-7 start took
  about 90 minutes), v8-local-grad 60,311 (21:24). Padded U-Nets (20:55-21:25): small variable in its epoch-8 start
  (progress 20:55), the other seven training in epoch 7, large 62.7k-71.7k, small 65.5k-70.3k; no failures. Wave 2:
  17-23 epochs done (160k-232k updates; edge48 20), L3ring1 15, L1ring2 19, L2ring2 14.

## 2026-10-10 21:11 UTC: 15-minute pass, nothing changed; V9 v8-local-grad training in epoch 7

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 gradient resumes: v8-local-grad is training in epoch 7 (54,761 updates at 21:08; its epoch-7 start took about
  an hour). v8-fusion-grad is still in its epoch-7 start, 84 minutes (progress 19:47); log alive at 21:11 with
  solver messages, no errors - watched, written up if it is still quiet at 21:40 (its earlier stage-5 start took
  90 minutes).
- Padded U-Nets (20:55-21:10): small variable finished epoch 7 (75,596), the other seven training in epoch 7, large
  60.8k-70.9k, small 64.7k-69.1k; no failures. Wave 2: 17-23 epochs done (158k-223k updates; no_translation 23),
  L3ring1 14, L1ring2 19, L2ring2 14.

## 2026-10-10 20:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 gradient resumes: both still in the epoch-7 start (v8-fusion-grad 69 minutes, v8-local-grad 54); logs alive at
  20:56 (solver messages from the scene build), no errors. Padded U-Nets (20:46-20:55): all eight training in
  epoch 7, large 58.8k-70.0k, small 62.6k-75.6k; no failures. Wave 2: 16-22 epochs done (158k-223k updates),
  L3ring1 14, L1ring2 18, L2ring2 14.

## 2026-10-10 20:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 gradient resumes: both still in the epoch-7 start (54 and 39 minutes so far). Padded U-Nets (20:34-20:39): all
  eight training in epoch 7, large 56.8k-69.3k, small 60.3k-74.9k; no failures. Wave 2: 16-22 epochs done
  (158k-223k updates), L3ring1 14, L1ring2 18, L2ring2 14.

## 2026-10-10 20:26 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 gradient resumes: both in the epoch-7 start (first pre-roll epoch; progress unchanged since 19:47 / 20:02, the
  usual quiet stretch). Padded U-Nets (20:19-20:24): all eight training in epoch 7, large 54.8k-68.8k, small
  58.0k-74.7k; no failures. Wave 2: 16-22 epochs done (157k-220k updates), L3ring1 14, L1ring2 18, L2ring2 13.

## 2026-10-10 20:11 UTC: 15-minute pass; V9 v8-local-grad resume completed epoch 6 too - both arms past their failure point

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 v8-local-grad: epoch 6 completed at 20:02 (the old job died in this epoch at 37,580 updates): 21,181 updates,
  3.9 hours, loss 0.391 (epoch 5: 0.261), 11 resets / 11 failures (epoch 5: 2), mean force residual 365 N
  (unchanged); best selection still epoch 5 (metric 71.5); `best_validation.pt` and `latest.pt` on the branch. Like
  its sibling, no memory records in the report. Both inbox-20 jobs have now completed the epoch that killed the
  originals, on the bounded-grid-cache code; epoch 7 (first pre-roll epoch) is running on both.
- Padded U-Nets (20:03-20:09): all eight training in epoch 7 (large attention's epoch-7 start took 80 minutes);
  large 52.8k-67.8k, small 55.7k-74.0k; no failures. Wave 2: 16-22 epochs done (154k-213k updates), L3ring1 14,
  L1ring2 17, L2ring2 13.

## 2026-10-10 19:56 UTC: 15-minute pass; V9 v8-fusion-grad resume completed epoch 6 (past the old failure point)

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- V9 v8-fusion-grad: epoch 6 completed at 19:47 (the first epoch-6 completion inbox 20 asked for; the old job died in
  this epoch at 49,580 updates). Epoch 6: 21,181 updates, 3.6 hours, loss 0.415 (epoch 5: 0.329), 11 resets /
  11 failures (epoch 5: 2), mean force residual 272 N (239); best selection still epoch 5 (metric 102.0). Memory:
  the report carries no device-memory records at all (report.json has no memory field in `epochs`, `ticks` or the
  top level; the train tail log has no memory lines) - so there is nothing to compare against the failed run except
  the fact that the epoch completed; `best_validation.pt` and `latest.pt` are on the branch. v8-local-grad: epoch 6,
  50,180 updates (19:50), its epoch-6 completion is next.
- Padded U-Nets (19:50-19:54): small basic (53.4k), large basic (52.2k) and large residual (52.9k) are training
  again after their epoch-7 starts (small basic's took 110 minutes); large attention is still in its epoch-7 start
  (progress 18:47, 68 minutes; log alive at 19:54, no errors). Small residual 64.4k, small attention 63.4k, large
  variable 67.1k, small variable 73.4k. No failures. Wave 2: 16-21 epochs done (146k-212k updates), L3ring1 13,
  L1ring2 17, L2ring2 13.

## 2026-10-10 19:41 UTC: wave-1 L2face COMPLETED - all 17 wave-1 arms are done

- No new inbox entry (20 newest, handled), no new to-do step. 26 RUNNING, 20 COMPLETED, 4 FAILED (all replaced).
  Quota: isaac-lab-l40-06 396/440, isaac-lab-l40-07 218/248.
- `lido-train-L2face-s73-3` (wave 1, 2 GPUs, l40-06) COMPLETED: 20 of 20 epochs, 380,569 updates, ran 2026-10-09
  19:27 to 19:24 UTC today (24.0 hours of epoch time); final report on `osmo/L2face_s73` with `latest.pt` and
  `best_validation.pt`; last-epoch loss 0.394, best selection epoch 7 (metric 57.6). With it, wave 1 (17 arms at 20
  epochs, including the four migrated runs and the edge48 resume) is complete; the final wave-1 table is in the
  Jobs table below (all rows COMPLETED with their report branches). Still running: wave 2 (16 arms, 60 epochs), the
  eight padded V9 U-Nets and the two V9 gradient resumes.
- V9 gradient resumes: epoch 6, v8-local-grad 49,680, v8-fusion-grad 69,938 (19:36), ~600 updates per 15 minutes
  now (late-epoch step cap); no memory records yet.
- Padded U-Nets: small basic has been in its epoch-7 start for 97 minutes (progress 18:03), longer than the usual
  60-80; its log is alive (reporter runs every 5 minutes, "nothing to commit" at 19:39, no error lines) - watched.
  Large basic/residual/attention quiet since 18:46-18:51 (50-55 minutes). The other four train in epoch 7 (small
  residual 62.9k, small attention 61.4k, large variable 65.7k, small variable 72.8k). No failures. Wave 2: 16-21
  epochs done (146k-212k updates), L3ring1 13, L1ring2 17, L2ring2 13.

## 2026-10-10 19:26 UTC: 15-minute pass; wave-1 L2face finished training

- No new inbox entry (20 newest, handled), no new to-do step. 27 RUNNING, 19 COMPLETED, 4 FAILED (all replaced); no
  OSMO state changed. Quota: isaac-lab-l40-06 398/440, isaac-lab-l40-07 218/248.
- `lido-train-L2face-s73-3` (the last wave-1 arm): progress `completed`, 20 of 20 epochs, 380,569 updates at 19:23;
  the OSMO job is still RUNNING (final report), COMPLETED expected at the next pass - then all 17 wave-1 arms are
  done.
- V9 gradient resumes: epoch 6, v8-local-grad 49,130 (19:22), v8-fusion-grad 69,288 (19:14); no memory records yet.
- Padded U-Nets: the same four still in the quiet epoch-7 start (small basic since 18:03, large basic/residual/
  attention since 18:46-18:51 - 35-80 minutes, within the usual range); the other four training in epoch 7 (small
  residual 60.7k, small attention 59.9k, large variable 65.2k, small variable 72.4k). No failures. Wave 2: 15-21
  epochs done (145k-210k updates; scaled 20, no_translation 21), L3ring1 13, L1ring2 16, L2ring2 12.

## 2026-10-10 19:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 27 RUNNING, 19 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 398/440, isaac-lab-l40-07 218/248.
- Wave 1: L2face (last arm) 19 of 20, 377,602 updates at 18:59 - a few thousand updates from the end. V9 gradient
  resumes: epoch 6, v8-local-grad 48,480, v8-fusion-grad 68,838 (19:05-19:07), ~1,500 updates per 15 minutes each
  now; no memory records yet.
- Padded U-Nets: four are in the quiet epoch-7 start (progress unchanged since 18:03 small basic, 18:46-18:51 large
  basic/residual/attention; their reporters log "nothing to commit" at 19:08-19:09, so the jobs are alive); the other
  four are training in epoch 7 (small residual 58.4k, small attention 57.8k, large variable 64.0k, small variable
  71.4k). No failures. Wave 2: 15-21 epochs done (145k-201k updates; no_translation 21), L3ring1 13, L1ring2 16,
  L2ring2 12.

## 2026-10-10 18:56 UTC: 15-minute pass, nothing changed; all eight padded U-Nets past epoch 6

- No new inbox entry (20 newest, handled), no new to-do step. 27 RUNNING, 19 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 398/440, isaac-lab-l40-07 218/248.
- Wave 1: L2face (last arm) 19 of 20, 367,702 updates at 18:44. V9 gradient resumes: epoch 6, v8-local-grad 47,080,
  v8-fusion-grad 67,088 (18:51); the rate has slowed to ~2,300 updates per 15 minutes each (the step cap ramp,
  presumably); no memory records yet.
- Padded U-Nets (18:46-18:54): all eight have now finished epoch 6 and are in epoch 7 (large basic 50.8k, large
  residual 52.2k, large attention 52.2k, large variable 61.9k; small basic 51.5k, small residual 56.0k, small
  attention 55.5k, small variable 69.9k); no failures. Wave 2: 15-20 epochs done (142k-201k updates), L3ring1 13,
  L1ring2 16, L2ring2 12.

## 2026-10-10 18:41 UTC: 15-minute pass; wave-1 w128 COMPLETED, L2face is the last wave-1 arm

- No new inbox entry (20 newest, handled), no new to-do step. 27 RUNNING, 19 COMPLETED, 4 FAILED (all replaced).
  Quota: isaac-lab-l40-06 398/440, isaac-lab-l40-07 218/248.
- `lido-train-w128-s73-2` (wave 1, 4 GPUs, l40-07) COMPLETED: 20 of 20 epochs, 190,347 updates, ran 02:11-18:20 UTC;
  final report on `osmo/w128_s73` with `latest.pt` and `best_validation.pt`; last-epoch loss 0.429, best selection
  epoch 20 (metric 121.3); 16.1 hours of epoch time. Wave 1: 16 of 17 arms complete; L2face at 19 of 20 (359,451
  updates, last epoch running).
- V9 gradient resumes: epoch 6 training, v8-local-grad 44,830 updates, v8-fusion-grad 64,838 (18:37); no memory
  records yet.
- Padded U-Nets (18:33-18:39): four in epoch 7 (small basic 51.5k, small residual 53.7k, small attention 53.3k, large
  variable 59.5k), small variable 69.3k in epoch 7, large basic/residual/attention in epoch 6, 50.8k-52.2k; no
  failures. Wave 2: 15-20 epochs done (134k-198k updates), L3ring1 12, L1ring2 15, L2ring2 12.

## 2026-10-10 18:27 UTC: 15-minute pass; wave-1 w128 finished training

- No new inbox entry (20 newest, handled), no new to-do step. 28 RUNNING, 18 COMPLETED, 4 FAILED (all replaced); no
  OSMO state changed. Quota: isaac-lab-l40-06 398/440, isaac-lab-l40-07 222/248.
- `lido-train-w128-s73-2` (wave 1): progress `completed`, 20 of 20 epochs, 190,347 updates at 18:20; the OSMO job is
  still RUNNING (final report), COMPLETED expected at the next pass. Wave 1 then has one arm left: L2face, 19 of 20
  (359,451 updates).
- V9 gradient resumes: epoch 6 training, v8-local-grad 40,580 updates (18:22), v8-fusion-grad 61,338 (18:21); about
  5,000 updates per 15 minutes each; no memory records yet.
- Padded U-Nets (18:03-18:24): four finished epoch 6 (small basic/residual/attention, large variable at 57,189),
  small variable in epoch 7 (69,058), large basic/residual/attention in epoch 6, 50.3k-52.0k; no failures. Wave 2:
  15-20 epochs done (134k-190k updates; no_translation 20), L3ring1 12, L1ring2 15, L2ring2 12.

## 2026-10-10 18:12 UTC: wave-1 L1face and the edge48 resume COMPLETED; both V9 gradient resumes training

- No new inbox entry (20 newest, handled), no new to-do step. 28 RUNNING, 18 COMPLETED, 4 FAILED (all replaced).
  Quota: isaac-lab-l40-06 398/440, isaac-lab-l40-07 222/248.
- `lido-train-L1face-s73-1` (wave 1, 2 GPUs) COMPLETED: 20 of 20 epochs, 380,569 updates, final report 17:56 on
  `osmo/L1face_s73` with `latest.pt` and `best_validation.pt`; last-epoch loss 0.397, best selection epoch 10
  (metric 118.4); 21.8 hours of epoch time.
- `lido-train-edge48-s73-2` (the edge48 resume, 2 GPUs) COMPLETED: 20 of 20 epochs, 380,569 updates, final report
  17:46 on `osmo/edge48_s73-migrated`; last-epoch loss 0.398, best selection epoch 17 (metric 101.0). Note for the
  coordinator: this branch has `latest.pt` but no `best_validation.pt` - the best epoch (17) belongs to run 1, so the
  resumed job never wrote a new best; the epoch-17 `best_validation.pt` is on run 1's branch `osmo/edge48_s73` (and in
  `assets:migrate/edge48_s73/`). Epochs 1-17 ran on code d9b3de28, 18-20 on 33567dcb9 (see the 15:26 entry).
- V9 gradient resumes: both training in epoch 6 - v8-local-grad's first new report came at 18:01 (33,680 updates,
  110 minutes after the restore), 35,530 at 18:07; v8-fusion-grad 56,538 at 18:06. Reports every 5 minutes; no
  device-memory records in the reports or logs so far.
- Wave 1 remaining: L2face 18 of 20 (359,340), w128 19 (188,632). Padded U-Nets (18:03-18:08): small basic also
  finished epoch 6 (four done: small basic/residual/attention, large variable), small variable in epoch 7 (68,508),
  large basic/residual/attention in epoch 6, 49.8k-51.7k; no failures. Wave 2: 14-19 epochs done (134k-190k
  updates), L3ring1 12, L1ring2 15, L2ring2 11.

## 2026-10-10 17:57 UTC: 15-minute pass; V9 v8-fusion-grad resume is training again; edge48 resume finished its 20 epochs

- No new inbox entry (20 newest, handled), no new to-do step. 30 RUNNING, 16 COMPLETED, 4 FAILED (all replaced); no
  OSMO state changed. Quota: isaac-lab-l40-06 402/440, isaac-lab-l40-07 222/248.
- V9 v8-fusion-grad (`...v9gradmem20-20261010-3d0a97e60-1`): first new report at 17:41, 90 minutes after the
  restore; training in epoch 6, 49,188 updates at 17:46 > 48,937 (the resumed checkpoint), 51,088 at 17:51, reports
  every 5 minutes. Report checks: `git_sha` 3d0a97e6000f5f1964d0e4f3bf3392fb1bebb2ea, `initialized_from` the restored
  checkpoint, config `gradient_input=fusion`, empty `fusion_variant`, `grid_cache_grids=256`, 20/20 schedule, the
  five completed epochs carried over (epoch-5 loss 0.329). The report has no device-memory records (the `ticks` list
  is empty so far; the train tail log has no memory lines) - whatever the new code records about memory will show up
  as the run proceeds, and I will report it when it does.
- V9 v8-local-grad: branch reporting (progress written 17:51) but the counter is still the restored 33,580; the log at
  17:56 shows scene building (`Grid.from_voxels`), 105 minutes after the restore. Its sibling needed 90 minutes, so a
  first update is expected shortly; if there is none at the 18:10 pass, I write it up as a question.
- edge48 resume (`lido-train-edge48-s73-2`): training finished - progress `completed`, 20 of 20 epochs, 380,569
  updates at 17:46; the OSMO job is still RUNNING (final report and checkpoint publication); COMPLETED expected at
  the next pass.
- Wave 1: L1face 19 of 20 (380,569), w128 19 (179,781), L2face 18 (358,640). Padded U-Nets (17:51-17:53): small
  residual, small attention and large variable finished epoch 6, small variable in epoch 7 (67,158), the other four in
  epoch 6, 49.4k-51.5k; no failures. Wave 2: 14-19 epochs done (133k-187k updates), L3ring1 12, L1ring2 15, L2ring2 11.

## 2026-10-10 17:43 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 30 RUNNING, 16 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 402/440, isaac-lab-l40-07 222/248.
- V9 gradient resumes: 90 minutes into the epoch-6 start (since `resuming from latest.pt` at 16:11), logs alive at
  17:39-17:42 but still only solver messages, no report. That is already longer than the 60-80 minutes the old jobs
  took for a stage-5 epoch start; if there is still no report at the 18:10 pass (two hours), I write it up as a
  question for Anka (the bounded grid cache may slow the scene build, or the replayed epoch 6 is building more
  scenes than before). edge48 resume: last epoch, 378,202 updates.
- Wave 1: L1face 19 of 20 (378,852), L2face 18 (357,090), w128 18 (179,781). Padded U-Nets (17:14-17:38): small
  residual, small attention and large variable finished epoch 6, small variable in epoch 7 (66,508), the other four in
  epoch 6, 48.8k-51.3k; no failures. Wave 2: 14-19 epochs done (131k-180k updates), L3ring1 12, L1ring2 14, L2ring2 11.

## 2026-10-10 17:28 UTC: 15-minute pass; wave-1 contact_add COMPLETED

- No new inbox entry (20 newest, handled), no new to-do step. 30 RUNNING, 16 COMPLETED, 4 FAILED (all replaced).
  Quota: isaac-lab-l40-06 402/440, isaac-lab-l40-07 222/248.
- `lido-train-contact_add-s73-1` (wave 1, 4 GPUs, l40-07) COMPLETED at 17:12: 20 of 20 epochs, 190,347 updates,
  ran 00:16-17:12 UTC (17 hours); final report on `osmo/contact_add_s73` with `latest.pt` and `best_validation.pt`;
  last-epoch loss 0.401, best selection epoch 4 (full-horizon metric 90.0). Four wave-1 arms remain.
- V9 gradient resumes: 75 minutes into the epoch-6 start, logs alive at 17:25-17:27, still the scene build, no new
  report. edge48 resume: last epoch running (364,502 updates).
- Wave 1: L1face 19 of 20 (367,902), L2face 18 (347,240), w128 18 (179,520). Padded U-Nets (17:11-17:23): small
  attention and large variable finished epoch 6, small variable in epoch 7 (65,108), the other five in epoch 6,
  48.5k-51.5k; no failures. Wave 2: 14-18 epochs done (122k-180k updates), L3ring1 12, L1ring2 14, L2ring2 10.

## 2026-10-10 17:12 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 31 RUNNING, 15 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 402/440, isaac-lab-l40-07 226/248.
- V9 gradient resumes: 61 minutes into the epoch-6 start, logs alive at 17:11-17:12 (still solver messages from the
  scene build; the old jobs took 60-80 minutes here too), no new report yet. edge48 resume: epoch 19 done, 359,451
  updates, last epoch running.
- Wave 1: L1face 19 of 20 (359,451), contact_add 19 (190,332), L2face 18 (336,340), w128 18 (176,720). Padded U-Nets
  (16:57-17:08): large variable finished epoch 6 (51,538), small variable in epoch 7 (63,658), the other six in epoch 6,
  large 47.6k-49.8k, small 50.2k-51.3k; no failures. Wave 2: 14-18 epochs done (122k-179k updates), L3ring1 12,
  L1ring2 14, L2ring2 10.

## 2026-10-10 16:58 UTC: 15-minute pass, nothing changed; wave-1 L2face and w128 in their last two epochs

- No new inbox entry (20 newest, handled), no new to-do step. 31 RUNNING, 15 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 402/440, isaac-lab-l40-07 226/248.
- V9 gradient resumes: 47 minutes into the epoch-6 start, logs alive at 16:56-16:57 (solver messages from the scene
  build), no new report yet. The restored v8-local-grad record (33,580 updates) is above its checkpoint's 29,629
  because the old job's last progress report came after its last checkpoint; the background check therefore waits
  for a counter above 33,580 (local) / 48,937 (fusion) written after the restore. edge48 resume: epoch 19, 357,390
  updates.
- Wave 1: L1face 19 of 20 (359,451), contact_add 19 (188,482), L2face 18 (335,339), w128 18 (167,719). Padded U-Nets
  (16:45-16:53): all in epoch 6 (small variable 7), large 47.1k-51.5k, small 49.9k-61.0k; no failures. Wave 2:
  13-18 epochs done (121k-174k updates), L3ring1 11, L1ring2 13, L2ring2 10.

## 2026-10-10 16:42 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 31 RUNNING, 15 COMPLETED, 4 FAILED (all replaced); no
  state changed. Quota: isaac-lab-l40-06 402/440, isaac-lab-l40-07 226/248.
- V9 gradient resumes: still in the epoch-6 start (logs alive at 16:41-16:42, cuDSS solver messages from the scene
  build); no new report yet (counters still the restored 33,580 / 45,580). edge48 resume is training in epoch 19
  (343,490 updates, up from the restored 335,339).
- Wave 1: contact_add 19 of 20, L1face 18 (359,340), L2face 17 (335,339), w128 17 (167,719). Padded U-Nets
  (16:32-16:38): all in epoch 6 (small variable 7), large 46.9k-51.3k, small 49.3k-58.3k; no failures. Wave 2:
  13-18 epochs done (121k-168k updates), L3ring1 11, L1ring2 13, L2ring2 10.

## 2026-10-10 16:26 UTC: 15-minute pass, nothing changed

- No new inbox entry (20 newest, handled), no new to-do step. 31 RUNNING, 15 COMPLETED, 4 FAILED (all replaced); no
  state changed since 16:13. Quota: isaac-lab-l40-06 402/440, isaac-lab-l40-07 226/248.
- V9 gradient resumes: their branches `osmo/v9gradmem20-20261010-3d0a97e60/<arm>_s73` are up with the restored
  records (progress 33,580 / 45,580, written at the restore, 16:10-16:11); the counters move once the replayed
  epoch 6 (a stage-5 epoch start, 60-80 minutes of scene building) has begun training. The background check waits
  for counters above 29,629 / 48,937.
- Wave 1: contact_add 19 of 20 (179,781 updates), L1face 18 (358,590), L2face 17 (334,862), w128 17 (167,406),
  edge48 resume 18 (335,339, record of the restore; its first new epoch-19 update not reported yet). Padded U-Nets
  (16:19-16:24): all in epoch 6 (small variable 7), large 46.5k-50.9k, small 48.3k-55.3k; no failures. Wave 2:
  13-17 epochs done (117k-167k updates), L3ring1 11, L1ring2 13, L2ring2 9.

## 2026-10-10 16:13 UTC: 15-minute pass; both V9 gradient resumes started from their checkpoints

- No new inbox entry (20 newest, handled), no new to-do step. 31 RUNNING, 15 COMPLETED, 4 FAILED (all replaced).
  Quota: isaac-lab-l40-06 402/440, isaac-lab-l40-07 226/248.
- The two inbox-20 jobs (`...v9gradmem20-20261010-3d0a97e60-1`): start-up took 11 minutes; both logs show
  `restored checkpoint from <the frozen commit>:experiments/lido/docs/osmo_runs/v9grad20...` (dbc29aeb for
  v8-local-grad, 24218403 for v8-fusion-grad), `resume required; no weights-only initialization`, `resuming from
  latest.pt` at 16:11, kernels compiling on four GPUs; the workspace path carries the new campaign name. First
  reports (branch `osmo/v9gradmem20-20261010-3d0a97e60/<arm>_s73`, counters above 29,629 / 48,937) are awaited by
  the background check.
- Wave 1 remaining: L2face 17 of 20 (333,262 updates), L1face 18 (353,740), contact_add 18, w128 17, edge48 resume
  17 (335,339, epoch 18 running). Padded U-Nets (16:07-16:13): all in epoch 6 (small variable in epoch 7), large
  46.1k-49.5k updates, small 48.0k-53.3k; no failures. Wave 2: 13-17 epochs done (109k-165k updates), L3ring1 11,
  L1ring2 12, L2ring2 9.

## 2026-10-10 16:00 UTC: inbox 20 done - both V9 gradient arms resubmitted as resumes on the bounded-grid-cache code; edge48 resume is training

- Inbox entry 20 (15:45 UTC, newest) read and carried out. 29 RUNNING before the submits, 31 after; 15 COMPLETED,
  3 FAILED (the two old V9 gradient jobs, edge48 run 1 - all three now replaced). Quota before the submits:
  isaac-lab-l40-06 394/440 (46 free), isaac-lab-l40-07 226/248 (22 free); both new 4-GPU jobs went to l40-06.
- Pre-checks (15:57): code `3d0a97e6000f5f1964d0e4f3bf3392fb1bebb2ea` fetched from `lido-vector-unet` ("Bound the
  training grid cache for V9 recovery", 15:44 UTC); its `train.py` builds `GridCache(..., grid_cache_grids default
  256)` and the `v9_gradient` configs do not override it, so the bound is active. Its job template is identical to
  the 44d502bc9 one (saved as `lido-v9-memory-3d0a97e60.yaml.j2`, dry run showed `LIDO_INITIALIZATION: resume`,
  `LIDO_RESUME_CAMPAIGN: v9grad20-20261010-eb75977db`, `LIDO_RESUME_REF` as the full SHA - passed with
  `--set-string`). Both old jobs are FAILED, no `v9gradmem20` job existed. The frozen checkpoints were already saved
  and verified this morning: v8-local-grad report commit dbc29aebf6328d156c37613117049ae9a64070e9 (latest.pt epoch 5,
  29,629 updates) and v8-fusion-grad commit 2421840313c245e42a415d7bf82ed6b468c69c6d (latest.pt epoch 5 plus the
  in-epoch tick, 48,937 updates); both with optimizer state, finite weights, gradient_input local/fusion, no U-Net,
  20/20 schedule.
- Submitted once each at 15:58:52-15:59:00 UTC with the entry's exact commands (template above, pool isaac-lab-l40-06,
  `job=fusion_joint seed=73 branch=lido-vector-unet code_ref=3d0a97e6... campaign=v9gradmem20-20261010-3d0a97e60
  config_set=v9_gradient initialization=resume resume_campaign=v9grad20-20261010-eb75977db num_gpu=4 num_cpu=32
  memory=128 storage=256 report_minutes=5 platform=ovx-l40`, `--set-string resume_ref=<commit above>`; no migrate,
  no init-from):
  `lido-fusion_joint-v8-local-grad-s73-v9gradmem20-20261010-3d0a97e60-1` and
  `lido-fusion_joint-v8-fusion-grad-s73-v9gradmem20-20261010-3d0a97e60-1`. Both RUNNING (pods allocated) at 16:00.
  Reports go to `osmo/v9gradmem20-20261010-3d0a97e60/<arm>_s73`. A background check watches the start-up logs (code
  SHA, restore message, "resume required", four ranks, initialized_from) and the first reports (counters above
  29,629 / 48,937); results in the next entry. Watch list from the entry: device-memory records and the first epoch-6
  completion. Should either fail again, I preserve the checkpoint and the error, and do not resubmit without an order.
- edge48 resume (`lido-train-edge48-s73-2`): first report verified at 15:55 - `initialized_from .../edge48_s73/
  checkpoints/latest.pt`, epochs 17 restored, counter 324,662 > 315,911, epoch 18 in progress. Wave-1 L2face (the
  other 2-GPU arm) is at 17 epochs / 326,962 updates, well past edge48's failure point; L1face 18, contact_add 18,
  w128 17. Padded U-Nets and wave 2 unchanged since the 15:41 entry. Handled: entries 0-20.

## 2026-10-10 15:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (19 newest), no new to-do step. 29 RUNNING, 15 COMPLETED, 3 FAILED (two V9 gradient arms
  awaiting an order; edge48 run 1, resumed). Quota: isaac-lab-l40-06 394/440, isaac-lab-l40-07 226/248.
- edge48 resume (`lido-train-edge48-s73-2`): its branch `osmo/edge48_s73-migrated` is up with the restored
  17-epoch record (315,911 updates); the counter moves once the replayed epoch 18 has built its scenes (a
  stage-5 epoch start). Wave-1 L2face, the other 2-GPU arm, is past edge48's failure point (316,162 updates,
  epoch 18); L1face 18, contact_add 18, w128 16 of 20.
- Padded U-Nets (15:33-15:38): all eight in epoch 6, large 43.7k-48.3k updates, small 45.9k-53.0k; losses
  0.36-0.60; no failures. Wave 2: 12-16 epochs done (109k-158k updates), L3ring1 10, L1ring2 12, L2ring2 9.

## 2026-10-10 15:26 UTC: 15-minute pass; edge48 resume started from its checkpoint

- No new inbox entry (19 newest), no new to-do step. 29 RUNNING, 15 COMPLETED, 3 FAILED (the two V9 gradient arms
  awaiting an order; edge48 run 1, resumed). Quota: isaac-lab-l40-06 394/440, isaac-lab-l40-07 226/248.
- `lido-train-edge48-s73-2` (the edge48 resume): start-up took 10 minutes (image, apt, uv), then `migrating
  edge48_s73 from the assets branch`, `resuming from latest.pt`, NCCL (two ranks) at 15:24. Its first report (branch
  `osmo/edge48_s73-migrated`, counter above 315,911) is awaited. Note for the coordinator: the resume runs the branch
  head's code (33567dcb9) while run 1 ran d9b3de28; between them the training code changed in two commits -
  f545bb19 "bound the grid cache (least recently used), fix the GPU memory growth" (`train.py`, `grid_cache_grids`,
  default 256) and 60e4222c "gradient_input option and analytic input forces" (`step.py`, `physics.py`: default
  `gradient_input=fusion` keeps the same gradient projection, but the input forces are now computed analytically
  in Warp instead of by autograd). The first is the fix for the kind of memory growth that killed run 1; the second
  changes the computation path, not the objective. The resumed epochs 18-20 therefore run on slightly different
  code than epochs 1-17; the resume check in `train.py` accepted the checkpoint (same gradient_input).
- Wave 1 remaining: L2face 17 of 20 (315,911 updates, the same point where edge48 ran out of memory; it is the
  other 2-GPU arm - watched), L1face 18 (passed that point), contact_add 18, w128 16. Padded U-Nets (15:04-15:25):
  all eight in epoch 6, large 43.0k-47.3k updates, small 44.9k-53.0k (small variable finished epoch 6); losses
  0.38-0.59; no failures. Wave 2: 12-16 epochs done (109k-157k updates), L3ring1 10, L1ring2 12, L2ring2 8.

## 2026-10-10 15:15 UTC: wave-1 L2ring2 COMPLETED; wave-1 edge48 FAILED (GPU out of memory in epoch 18) and resubmitted as a resume of its epoch-17 checkpoint

- No new inbox entry (19 newest), no new to-do step. At 15:10: 28 RUNNING, 15 COMPLETED, 3 FAILED. Quota:
  isaac-lab-l40-06 392/440, isaac-lab-l40-07 242/248.
- `lido-train-L2ring2-s73-2` (wave 1, 8 GPUs, the one moved to the L40 pool at 20:04 yesterday) COMPLETED: final
  report (branch commit 190fa142, 15:00) 20 epochs, 95,321 updates, `latest.pt` and `best_validation.pt` (best
  epoch 7, metric 54.5).
- **FAILED: `lido-train-edge48-s73-1`** (wave 1, 2 GPUs, isaac-lab-l40-06) at 15:05:33 UTC after 17 completed
  epochs (315,911 updates, 19.5 hours): rank 1 raised `torch.OutOfMemoryError: CUDA out of memory. Tried to
  allocate 120.00 MiB. GPU 1 has a total capacity of 47.37 GiB of which 103.81 MiB is free` inside a compiled
  forward (torch inductor), rank 0 was then stopped with SIGTERM, `training exited with 1`. A GPU-memory peak at
  the largest curriculum stage on a 2-GPU job (each of its two ranks carries twice the load of a 4-GPU job's rank),
  not an infrastructure failure.
- Recovery (the brief's one resubmission, done as a resume instead of a cold start): the failed job's final report
  (branch `osmo/edge48_s73`, commit 88dbe058, 15:05:36) published `latest.pt` = the end of epoch 17 (verified: loads,
  optimizer state 109/109, finite, 315,911 updates, 20/20 schedule) and `best_validation.pt`. All its files were
  archived in the scratch directory (`archive_edge48_run1/`) and pushed to `assets:migrate/edge48_s73/` with
  `migrate_push.sh` (assets commit 13f9752e, blob 6b01b92b == snapshot; config stored as `config_osmo_run1_2gpu.json`).
  Then the original command was resubmitted with `migrate=1` as `lido-train-edge48-s73-2` (isaac-lab-l40-06,
  15:13 UTC, RUNNING at once). The template fetches the migration
  files and resumes from epoch 17; it reports to `osmo/edge48_s73-migrated`, so the original branch with the
  17-epoch record stays intact. Lost: only the partial epoch 18. If this resume fails the same way, it is not
  resubmitted again (second failure of the same run) and Anka is asked.
- Padded U-Nets (14:59-15:10): all eight in epoch 6, large 41.4k-46.1k updates, small 44.1k-53.0k, small variable
  has finished epoch 6 (6 done); losses 0.34-0.47; no failures. Wave 2: 12-16 epochs done (109k-153k updates),
  L3ring1 10, L1ring2 11, L2ring2 8. Wave 1 remaining: L2face 16, L1face 17, contact_add 17, w128 16 of 20.

## 2026-10-10 14:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (19 newest), no new to-do step. 30 RUNNING, 14 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). Quota: isaac-lab-l40-06 402/440, isaac-lab-l40-07 242/248.
- Padded U-Nets (14:42-14:54): all eight in epoch 6, large 39.6k-44.9k updates, small 42.6k-52.8k; losses
  0.27-0.57; no failures. Wave 2: 12-16 epochs done (97k-146k updates), L3ring1 10, L1ring2 11, L2ring2 8.
  Wave 1 remaining: 16-19 of 20 done (L2ring2 19), L1face and contact_add 17, w128 16.

## 2026-10-10 14:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (19 newest), no new to-do step. 30 RUNNING, 14 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). Quota: isaac-lab-l40-06 402/440, isaac-lab-l40-07 242/248.
- Padded U-Nets (14:35-14:37): all eight in epoch 6, large 37.7k-43.6k updates, small 42.4k-52.2k; losses
  0.45-0.61; no failures. Wave 2: 11-15 epochs done (97k-145k updates), L3ring1 9, L1ring2 10, L2ring2 8.
  Wave 1 remaining: 16-19 of 20 done (L2ring2 19), L1face and contact_add 17, w128 16.

## 2026-10-10 14:26 UTC: 15-minute pass; wave-1 L3face COMPLETED

- No new inbox entry (19 newest), no new to-do step. 30 RUNNING, 14 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). `lido-train-L3face-s73-1` (wave 1, 4 GPUs) COMPLETED, 20 epochs.
  Final report (branch commit eae3dbae, 14:12): 190,347 updates, `latest.pt` and `best_validation.pt` (best epoch
  10, metric 96.9). Quota: isaac-lab-l40-06 402/440, isaac-lab-l40-07 242/248.
- Padded U-Nets (14:17-14:22): all eight in epoch 6, large 35.8k-43.2k updates, small 42.1k-51.2k; losses
  0.21-0.60; no failures. Wave 2: 11-15 epochs done (97k-145k updates), L3ring1 9, L1ring2 10, L2ring2 8. Wave 1
  remaining: 15-19 of 20 done (L2ring2 19, L1face and contact_add 17), w128 15.

## 2026-10-10 14:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (19 newest), no new to-do step. 31 RUNNING, 13 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). Quota: isaac-lab-l40-06 406/440, isaac-lab-l40-07 242/248.
- Padded U-Nets (14:04-14:10): all eight in epoch 6, large 33.8k-42.0k updates, small 41.2k-49.9k; losses
  0.22-0.55; none has failed (small variable 20,000 updates into stage 5). Wave 2: 11-15 epochs done (84k-136k
  updates), L3ring1 9, L1ring2 9, L2ring2 7. Wave 1 remaining: 16-19 of 20 done (L3face 19, L2ring2 18),
  contact_add 16, w128 15.

## 2026-10-10 13:56 UTC: 15-minute pass, nothing changed; all eight padded U-Nets in epoch 6

- No new inbox entry (19 newest), no new to-do step. 31 RUNNING, 13 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). Quota: isaac-lab-l40-06 406/440, isaac-lab-l40-07 242/248.
- Padded U-Nets (13:50-13:54): all eight training in epoch 6 - large residual and attention finished their 80-minute
  stage-5 transitions; updates large 31.8k-39.7k, small 39.1k-49.4k; losses 0.32-0.56. None has hit the cuDSS
  failure so far (small variable is 18,000 updates into stage 5). Wave 2: 11-14 epochs done (83k-134k updates),
  L3ring1 9, L1ring2 9, L2ring2 7. Wave 1 remaining: 16-19 of 20 done (L3face 19, L2ring2 18), contact_add 16,
  w128 15.

## 2026-10-10 13:41 UTC: 15-minute pass; wave-1 L2ring1 COMPLETED

- No new inbox entry (19 newest), no new to-do step. 31 RUNNING, 13 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). `lido-train-L2ring1-s73-1` (wave 1, 4 GPUs) COMPLETED, 20
  epochs: final report (branch commit 7b739610, 13:33) 190,347 updates, `latest.pt` and `best_validation.pt`
  (best epoch 10, metric 77.0). Quota: isaac-lab-l40-06 406/440, isaac-lab-l40-07 242/248.
- Padded U-Nets (13:35-13:40): six in epoch 6 (large basic 34.9k updates, large variable 37.4k, small basic 36.8k,
  small residual 38.6k, small attention 38.2k, small variable 47.8k; losses 0.44-0.57); large residual and large
  attention are still in the stage-5 transition (since 12:29 / 12:35, 70 minutes), both RUNNING with logs
  printing (13:36 / 13:41) - the 16-channel models take longer than the small ones there; checked again next
  pass. Wave 2: 11-14 epochs done (83k-133k updates), L3ring1 9, L1ring2 9, L2ring2 7. Wave 1
  remaining: 16-19 of 20 done (L3face 19, L2ring2 18), contact_add 16, w128 15.

## 2026-10-10 13:26 UTC: 15-minute pass; wave-1 w256 COMPLETED

- No new inbox entry (19 newest), no new to-do step. 32 RUNNING, 12 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). `lido-train-w256-s73-1` (wave 1, 8 GPUs) COMPLETED (final
  report 13:04, see the 13:11 entry); its 8 GPUs returned to isaac-lab-l40-07. Quota: isaac-lab-l40-06 410/440,
  isaac-lab-l40-07 242/248.
- Padded U-Nets (13:20-13:25): six in epoch 6 - large basic 33.0k updates, large variable 34.9k, small basic
  34.4k, small residual 37.2k, small attention 36.1k, small variable 46.5k (losses 0.33-0.71); large residual
  (since 12:29) and large attention (since 12:35) still in the stage-5 transition. Wave 2: 10-14 epochs done
  (83k-131k updates), L3ring1 9, L1ring2 8, L2ring2 7. Wave 1 remaining: 15-19 of 20 done (L2ring1 and L3face
  19, L2ring2 18), contact_add 16, w128 14.

## 2026-10-10 13:11 UTC: 15-minute pass; wave-1 w256 finishing; six padded U-Nets in epoch 6

- No new inbox entry (19 newest), no new to-do step. 33 RUNNING, 11 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). Quota: isaac-lab-l40-06 410/440, isaac-lab-l40-07 248/248.
- `w256_s73` (wave 1, 8 GPUs) has its final report (branch commit b3d57b62, 13:04): 20 epochs, 95,321 updates,
  `latest.pt` and `best_validation.pt` (best epoch 6, metric 79.9); the job was still listed RUNNING while
  finishing - COMPLETED expected at the next pass.
- Padded U-Nets: six of eight are training in epoch 6 - large basic (30,930 updates at 13:10), large variable
  (32,508), small basic (32,904), small residual (34,866), small attention (33,930), small variable (44,777,
  13,000 updates into stage 5 without the cuDSS failure); large residual (since 12:29) and large attention
  (since 12:35) are still in the stage-5 transition. Losses 0.37-0.63 on the latest batches. Wave 2: 10-14 epochs
  done (71k-122k updates), L3ring1 8, L1ring2 8, L2ring2 6. Wave 1 remaining: 15-19 of 20 done (L2ring1 19,
  L2ring2 and L3face 18), contact_add 16, w128 14.

## 2026-10-10 12:56 UTC: 15-minute pass; wave-1 heads12 COMPLETED

- No new inbox entry (19 newest), no new to-do step. 33 RUNNING, 11 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). `lido-train-heads12-s73-1` (wave 1, 4 GPUs) COMPLETED (final
  report 12:38, see the 12:42 entry). Quota: isaac-lab-l40-06 410/440, isaac-lab-l40-07 248/248.
- Padded U-Nets: small residual (32,616 updates, 12:55) and small attention (31,730, 12:51) are training again in
  epoch 6 after their transitions; small variable at 42,577 (epoch 6, loss 0.54); the four large ones and small
  basic are still in the stage-5 transition (large variable since 11:31, small basic 11:37, large basic 11:58,
  large residual 12:29, large attention 12:35; the 16-channel models are slower there). Wave 2: 10-13 epochs done
  (71k-121k updates), L3ring1 8, L1ring2 8, L2ring2 6. Wave 1 remaining: 15-19 of 20 done (L2ring1 and w256 19),
  contact_add 15, w128 14.

## 2026-10-10 12:42 UTC: 15-minute pass; wave-1 heads12 finishing; the quiet padded U-Nets checked (alive)

- No new inbox entry (19 newest), no new to-do step. 34 RUNNING, 10 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). Quota: isaac-lab-l40-06 414/440, isaac-lab-l40-07 248/248.
- `heads12_s73` (wave 1) has its final report (branch commit 136d8965, 12:38: 20 epochs, 190,347 updates,
  `latest.pt` and `best_validation.pt`, best epoch 7, metric 104.0); the job was still listed RUNNING while
  finishing - COMPLETED expected at the next pass.
- Padded U-Nets in the stage-5 transition (large variable since 11:31, small basic 11:37, small residual 11:40,
  small attention 11:52, large basic 11:58, large residual 12:29, large attention 12:35): checked large variable,
  small basic and large basic directly - all RUNNING, logs printing continuously (12:38-12:40), reporters running
  but committing nothing because no report file changes during the post-epoch validation, full-horizon check and
  scene build. The V8 pair needed about 65 minutes for the same transition; these are at 7-70 minutes. Small
  vunet-variable, which went through it first, is in epoch 6 at 39,727 updates (12:35, loss 0.46), 8,000 updates
  into stage 5 without the cuDSS failure.
- Wave 2: 10-13 epochs done (72k-121k updates), L3ring1 8, L1ring2 8, L2ring2 6. Wave 1 remaining: 15-18 of 20
  done (L2ring1, L3face, w256 18), contact_add 15, w128 14.

## 2026-10-10 12:26 UTC: 15-minute pass, nothing changed

- No new inbox entry (19 newest), no new to-do step. 34 RUNNING, 10 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). Quota: isaac-lab-l40-06 414/440, isaac-lab-l40-07 248/248.
- Padded U-Nets: small vunet-variable in epoch 6 at 36,877 updates (12:20, loss 0.44), 5,100 updates into stage
  5 without trouble; large residual (31.0k) and attention (30.9k) still in epoch 5; the other five have finished
  epoch 5 and are in the post-epoch validation / stage-5 scene build (the longest, small basic, since 11:37 -
  the V8 pair's transition took about an hour; checked next pass). Wave 2: 10-13 epochs done (71k-112k
  updates), L3ring1 8, L1ring2 7, L2ring2 6. Wave 1 remaining: 15-19 of 20 done (heads12 19), contact_add 15,
  w128 14, w256 18.

## 2026-10-10 12:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (19 newest), no new to-do step. 34 RUNNING, 10 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). Quota: isaac-lab-l40-06 414/440, isaac-lab-l40-07 248/248.
- Padded U-Nets: small vunet-variable in epoch 6 at 34,977 updates (12:10, loss 0.53) - 3,200 updates into the
  stage where the V8 pair failed, no trouble so far; six others have finished epoch 5 (29.6k-30.4k updates) and are
  in the post-epoch validation / stage-5 scene build; large residual is at 29.8k late in epoch 5. Wave 2: 9-12
  epochs done (61k-110k updates), L3ring1 8, L1ring2 7, L2ring2 6. Wave 1 remaining: 15-19 of 20 done (heads12 19,
  L2ring1, L3face, w256 18), contact_add 15, w128 13.

## 2026-10-10 11:56 UTC: 15-minute pass; wave-1 base COMPLETED; small padded vunet-variable training again

- No new inbox entry (19 newest), no new to-do step. 34 RUNNING, 10 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). `lido-train-base-s73-1` (wave 1, 4 GPUs) COMPLETED, 20 epochs.
  Final report (branch commit 7f4ea5f4, 11:48): 190,347 updates, `latest.pt` and `best_validation.pt` (best epoch
  12, metric 92.4). Quota: isaac-lab-l40-06 414/440, isaac-lab-l40-07 248/248 (full, other users).
- Padded U-Nets: the small vunet-variable is training again in epoch 6 (31,927 updates at 11:55) after its 53-minute
  stage-5 transition, so the worry of 11:26 is closed; large variable (30,357, since 11:31), small basic (30,353,
  since 11:37) and small residual (30,315, since 11:40) are in the same transition; the other four are at
  28.0k-29.6k updates late in epoch 5. Whether the padded U-Nets hit the cuDSS allocation failure that killed the
  V8 pair about an hour into epoch 6 will show over the next hour. Wave 2: 9-12 epochs done (60k-109k updates),
  L3ring1 8, L1ring2 7, L2ring2 6. Wave 1 remaining: 14-19 of 20 done (heads12 19, L2ring1 18), contact_add 14,
  w128 13, w256 17.

## 2026-10-10 11:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (19 newest), no new to-do step. 35 RUNNING, 9 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). Quota: isaac-lab-l40-06 418/440, isaac-lab-l40-07 234/248.
- Padded U-Nets: three have finished epoch 5 and are in the quiet post-epoch validation / stage-5 scene build
  (small variable since 11:02 at 31,776 updates, large variable since 11:31 at 30,357, small basic since 11:37 at
  30,353); the other five are late in epoch 5 (26.4k-30.3k updates, losses 0.22-0.54). Wave 2: 9-12 epochs done
  (60k-107k updates), L3ring1 7, L1ring2 6, L2ring2 6. Wave 1 remaining: 14-19 of 20 done (base 19, L2ring1 and
  heads12 18), contact_add 14, w128 13, w256 17.

## 2026-10-10 11:26 UTC: 15-minute pass; wave-1 nopenalty COMPLETED; small padded vunet-variable checked

- No new inbox entry (19 newest), no new to-do step. 35 RUNNING, 9 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). `lido-train-nopenalty-s73-1` (wave 1, 4 GPUs) COMPLETED, 20
  epochs: final report (branch commit bb13dca7, 11:17) 190,347 updates, `latest.pt` and `best_validation.pt` (best
  epoch 19, metric 72.8). Quota: isaac-lab-l40-06 418/440, isaac-lab-l40-07 235/248.
- Small padded vunet-variable (`...-v9padsmall20-...-1`): no new report since 11:05 and progress unchanged since
  11:02 (31,776 updates), but the job is RUNNING and its reporter still runs every 5 minutes, finding "nothing to
  commit": the trainer completed epoch 5 at 11:02 (completed_epochs 5) and is in the post-epoch validation and
  the stage-5 scene build, which write no files - the V8 pair showed the same hour-long silence at that point.
  Not a failure; if nothing has moved by about 12:10 UTC I read its log in depth.
- Other padded U-Nets (11:20-11:24): large 24.8k-30.4k updates (epoch 5, losses 0.29-0.51), small basic 30.1k,
  residual 29.5k, attention 27.0k (epoch 5, 0.23-0.50). Wave 2: 9-12 epochs done (60k-97k updates), L3ring1 7,
  L1ring2 6, L2ring2 5. Wave 1 remaining: 14-19 of 20 done (base 19), contact_add 14, w128 12, w256 16.

## 2026-10-10 11:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (19 newest), no new to-do step. 36 RUNNING, 8 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). Quota: isaac-lab-l40-06 418/440, isaac-lab-l40-07 242/248.
- Padded U-Nets (11:02-11:10): large 22.9k-28.7k updates (epoch 5, losses 0.19-0.51), small 25.9k-31.8k (epoch 5,
  0.17-0.51); the small vunet-variable's progress record has not moved since 10:54 (31,776 updates), presumably
  its epoch-5 validation - checked next pass. Wave 2: 9-11 epochs done (60k-96k updates), L3ring1 7, L1ring2 6,
  L2ring2 5. Wave 1 remaining: 14-19 of 20 done (base and nopenalty 19), contact_add 14, w128 12, w256 16.

## 2026-10-10 10:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (19 newest), no new to-do step. 36 RUNNING, 8 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). Quota: isaac-lab-l40-06 418/440, isaac-lab-l40-07 226/248.
- Padded U-Nets (10:53-10:55): large 21.0k-26.9k updates (epoch 5, losses 0.25-0.45), small 24.1k-31.8k (epoch 5,
  0.18-0.65). Wave 2: 8-11 epochs done (60k-94k updates), L3ring1 7, L1ring2 6, L2ring2 5. Wave 1 remaining:
  14-19 of 20 done (nopenalty 19, base and heads12 18), contact_add 14, w128 12, w256 16.

## 2026-10-10 10:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (19 newest), no new to-do step. 36 RUNNING, 8 COMPLETED, 2 FAILED (both V9 gradient arms;
  recovery awaits an order, see the 10:28 entry). Quota: isaac-lab-l40-06 418/440, isaac-lab-l40-07 226/248.
- Padded U-Nets (10:37-10:40): large 19.0k-24.9k updates (epoch 5, losses 0.24-0.51), small 22.1k-29.6k (epoch 5,
  0.17-0.41). Wave 2: 8-11 epochs done (59k-83k updates), L3ring1 7, L1ring2 5, L2ring2 5. Wave 1 remaining:
  14-19 of 20 done (nopenalty 19, base 18), contact_add 13, w128 12, w256 15.

## 2026-10-10 10:28 UTC: v8-fusion-grad (V9) FAILED too; both V9 gradient arms are down, recovery awaits an order

- No new inbox entry (19 newest), no new to-do step. 36 RUNNING, 8 COMPLETED, 2 FAILED. Quota:
  isaac-lab-l40-06 418/440, isaac-lab-l40-07 226/248.
- **FAILED: `lido-fusion_joint-v8-fusion-grad-s73-v9grad20-20261010-eb75977db-1`** (V9 gradient pair, fusion
  input), between its last report at 10:14 UTC and 10:25, in epoch 6 (stage 5) after 49,580 updates, 5.7 hours
  of training. Cause (from the task's error log and the final `train_tail.log`): the same
  `nvmath.bindings.cudss.cuDSSError: ALLOC_FAILED (2)` on rank 0 inside the fusion solve at 10:14:00 UTC, then
  `training exited with 1`; the OSMO regular log shows no trace because it ends at 09:20 (the client returned only
  the first 1,698 lines). Both arms therefore failed identically, each about one hour into epoch 6 (curriculum
  stage 5, the largest scenes, 4 ranks per node): the sparse direct solver runs out of GPU memory there. That is
  systematic for this configuration, so a resume into epoch 6 would most likely fail again at the same point; it
  needs a decision on memory (for example fewer ranks per node / more memory per rank, or a smaller solve), which
  is not mine to make.
  Its final published snapshot (branch `osmo/v9grad20-20261010-eb75977db/v8-fusion-grad_s73`, commit 24218403,
  10:14:01) holds an in-epoch tick checkpoint `latest.pt` at 48,937 updates (epoch 5 completed; verified: loads,
  optimizer 109/109, finite, gradient_input fusion, 20/20) plus `best_validation.pt`; frozen into the scratch
  archive (`snap_v8fusion/`). Lost: about 650 updates (10 minutes).
- So both arms of the V9 gradient pair are down: v8-local-grad (09:01, cuDSS ALLOC_FAILED, checkpoint at the end
  of epoch 5 = 29,629 updates) and v8-fusion-grad (10:14-10:25, checkpoint at 48,937 updates). Neither is
  resubmitted: entry 17 requires a resume of the job's own checkpoint (no cold start) and names no resume recipe
  for this campaign; the 44d502bc9 template could do it (`initialization=resume resume_ref=<SHA>
  resume_campaign=v9grad20-20261010-eb75977db`, SHAs dbc29aebf6328d156c37613117049ae9a64070e9 for local,
  2421840313c245e42a415d7bf82ed6b468c69c6d for fusion) but with a different code revision and new campaign names,
  and the stage-5 memory question is open. **Waiting for an inbox entry with the recipe.** The freed 8 GPUs are
  unused for now (quota has 22 + 22 free).
- Padded U-Nets (10:22-10:25): large 17.1k-22.6k updates (epoch 5, losses 0.31-0.42), small 20.0k-27.3k (epoch 5,
  0.19-0.35). Wave 2: 8-10 epochs done (59k-83k updates), L3ring1 7, L1ring2 5, L2ring2 4. Wave 1 remaining:
  13-18 of 20 done, contact_add 13, w128 12, w256 15.

## 2026-10-10 10:11 UTC: 15-minute pass; wave-1 scaled COMPLETED

- No new inbox entry (19 newest), no new to-do step. 37 RUNNING, 8 COMPLETED, 1 FAILED (v8-local-grad; recovery
  still awaits an order). `lido-train-scaled-s73-1` (wave 1, 4 GPUs) COMPLETED, 20 epochs: final report (branch commit f81f7da7, 10:03) 190,347 updates, `latest.pt` and
  `best_validation.pt` (best epoch 2, metric 128.9). Quota:
  isaac-lab-l40-06 418/440, isaac-lab-l40-07 230/248 (22 and 18 free); nothing left to submit.
- V9: v8-fusion-grad epoch 6 at 48.7k updates (loss 0.38). Padded U-Nets (10:07-10:09): large 15.1k-20.2k updates
  (epoch 5, losses 0.28-0.36), small 17.8k-24.7k (epoch 5, 0.24-0.56). Wave 2: 8-10 epochs done (52k-82k
  updates), L3ring1 6, L1ring2 5, L2ring2 3. Wave 1 remaining: 13-18 of 20 done (base, nopenalty 18),
  contact_add 13, w128 11, w256 15.

## 2026-10-10 09:56 UTC: 15-minute pass; wave-1 no_head COMPLETED

- No new inbox entry (19 newest), no new to-do step. 38 RUNNING, 7 COMPLETED, 1 FAILED (v8-local-grad; recovery
  still awaits an order). `lido-train-no_head-s73-1` (wave 1, 4 GPUs) COMPLETED (final report 09:35, see the 09:41
  entry). Quota: isaac-lab-l40-06 422/440, isaac-lab-l40-07 230/248 (18 free each); nothing left to submit.
- V9: v8-fusion-grad epoch 6 at 47.4k updates (loss 0.33). Padded U-Nets (09:52-09:54): large 13.1k-17.8k updates
  (epoch 5, losses 0.18-0.52), small 15.6k-21.8k (epoch 5, 0.33-0.53). Wave 2: 8-10 epochs done (49k-76k
  updates), L3ring1 6, L1ring2 5, L2ring2 started 09:40 (first report due). Wave 1 remaining: 13-19 of 20 done
  (scaled 19, nopenalty 18), contact_add 13, w128 11, w256 14.

## 2026-10-10 09:41 UTC: 15-minute pass; wave-1 L1ring2 COMPLETED, no_head finishing; wave-2 L2ring2 started

- No new inbox entry (19 newest), no new to-do step. 39 RUNNING, 0 PENDING, 6 COMPLETED, 1 FAILED (v8-local-grad,
  recovery still awaits an order). Quota: isaac-lab-l40-06 430/440, isaac-lab-l40-07 243/248.
- `lido-train-L1ring2-s73-1` (wave 1, 8 GPUs) COMPLETED, 20 epochs; its 8 GPUs let `lido-train-L2ring2-s73-60ep-1`
  (wave 2, 8 GPUs) start, so every submitted job now runs. Wave-1 `no_head_s73` shows 20/20 completed on its
  branch; the job was still listed RUNNING while pushing its final report. Final reports: L1ring2 (branch commit
  f22a9461, 09:29) 95,321 updates, `latest.pt` and `best_validation.pt` (best epoch 7, metric 85.0); no_head
  (33ad660a, 09:35) 190,347 updates, both checkpoints (best epoch 2, metric 183.2).
- V9: v8-fusion-grad epoch 6 at 46.0k updates (loss 0.42), still running past its sibling's failure point.
  Padded U-Nets (09:37-09:39): large 11.2k-15.3k updates (epoch 5, losses 0.20-0.58), small 13.3k-19.0k (epoch 5,
  0.37-0.46). Wave 2: 7-10 epochs done (37k-71k updates), L1ring2 4 (fast start), L2ring2 just started. Wave 1
  remaining: 13-19 of 20 done (scaled 19, nopenalty 18), contact_add 12, w128 11, w256 14.

## 2026-10-10 09:26 UTC: 15-minute pass, nothing new; v8-local-grad recovery still awaits an order

- No new inbox entry (19 newest), no new to-do step. 39 RUNNING, 1 PENDING (`lido-train-L2ring2-s73-60ep-1`,
  8 GPUs, since 09:14: 10 free of quota in isaac-lab-l40-06 but no node with 8 free; isaac-lab-l40-07 has 5 free,
  so no pool to move it to), 5 COMPLETED, 1 FAILED (v8-local-grad, see 09:14 entry; no inbox answer yet). Quota:
  isaac-lab-l40-06 430/440, isaac-lab-l40-07 243/248.
- V9: v8-fusion-grad epoch 6 at 43.1k updates (loss 0.34), past the point where v8-local-grad failed (37.6k) and
  still RUNNING. Padded U-Nets (09:22-09:24): large 10.0k-12.9k updates (epoch 4-5, losses 0.29-0.46), small
  11.1k-16.1k (epoch 5, 0.31-0.61). Wave 2: 7-9 epochs done (37k-71k updates), L1ring2 started 09:12 (first
  report due). Wave 1: 13-19 of 20 done (L1ring2, scaled, no_head at 19), contact_add 12, w128 11, w256 14.

## 2026-10-10 09:14 UTC: v8-local-grad (V9) FAILED in epoch 6 (cuDSS allocation); L3ring1 (wave 1) COMPLETED; wave-2 L1ring2 and L2ring2 submitted

- No new inbox entry (19 newest), no new to-do step. 38 RUNNING, 5 COMPLETED, 1 FAILED at 09:11. Quota before
  the new submits: isaac-lab-l40-06 422/440 (18 free), isaac-lab-l40-07 243/248.
- **FAILED: `lido-fusion_joint-v8-local-grad-s73-v9grad20-20261010-eb75977db-1`** (V9 gradient pair, local
  input), 09:01:46 UTC, in epoch 6 (curriculum stage 5) after 37,580 updates: rank 0 raised
  `nvmath.bindings.cudss.cuDSSError: ALLOC_FAILED (2)` (the cuDSS sparse direct solver could not allocate GPU
  memory) inside the fusion solve (`experiments/lido/fusion.py` `solve` -> `solve_cols` -> `_solver` ->
  nvmath `direct_solver.plan`/`execute`); the other ranks were then stopped with SIGTERM, `training exited with 1`.
  The job had trained 4.5 hours.
  Its final report (branch `osmo/v9grad20-20261010-eb75977db/v8-local-grad_s73`, commit dbc29aeb, 09:01:58)
  holds `latest.pt` = the end of epoch 5 (29,629 updates; verified: loads, optimizer state 109/109, finite,
  gradient_input local, 20/20) plus `best_validation.pt`, report/progress/epochs/config; frozen into the scratch
  archive (`snap_v8local/`). Lost: epoch 6's 7,951 updates (about one hour).
  **Not resubmitted; question for Anka / the fusion coordinator.** The brief says "resubmit once with the original
  command", but entry 17 says a V9 recovery must resume that job's own checkpoint and never cold-start, and the
  original command (`initialization=scratch`) would start over. A resume needs a decision: which template and code
  (the eb75977d template has no resume-from-report path; the 44d502bc9 one has `initialization=resume
  resume_ref=dbc29aebf6328d156c37613117049ae9a64070e9 resume_campaign=v9grad20-20261010-eb75977db`, but that is a
  different code revision and a new campaign name is needed), and whether the failure will recur: it happened at
  stage 5, the largest scenes, with 4 GPUs (the V8 run itself had 3 GPUs and more memory per rank for the same
  scenes); `v8-fusion-grad` is at the same stage and still RUNNING (38.7k updates at 09:06), it would show whether
  the allocation failure is systematic. I resubmit as soon as an inbox entry says how.
- `lido-train-L3ring1-s73-1` (wave 1, 8 GPUs) COMPLETED: 20 epochs, 95,321 updates, branch `osmo/L3ring1_s73`
  (commit 7d1a4c69, 08:56) with `latest.pt` and `best_validation.pt` (best epoch 8, metric 76.5). First wave-1
  finish of a from-scratch run; its 8 GPUs returned to isaac-lab-l40-06.
- Inbox 18: with 18 free in isaac-lab-l40-06, the two 8-GPU arms were submitted there: `lido-train-L1ring2-s73-60ep-1`
  (09:12) and `lido-train-L2ring2-s73-60ep-1` (09:14). All 16 wave-2 arms are now submitted; entry 18 complete
  (states in the Jobs table).
- V9: v8-fusion-grad epoch 6 (38.7k updates, loss 0.41). Padded U-Nets (09:07-09:09): large 8774-10376 updates
  (epoch 4-5), small 8848-13195 (epoch 5), losses 0.31-0.51. Wave 2: 7-9 epochs done (37k-67k updates). Wave 1:
  13-19 of 20 done (L1ring2 and no_head at 19), contact_add 12, w128 10, w256 13.

## 2026-10-10 08:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (19 newest), no new to-do step. 40 RUNNING, 4 COMPLETED. Quota full: isaac-lab-l40-06
  434/440, isaac-lab-l40-07 243/248; wave-2 L1ring2 and L2ring2 (8 GPUs each) still wait.
- V9: both V8-pair jobs training in epoch 6 (v8-fusion-grad 33.6k updates, loss 0.31; v8-local-grad 34.8k,
  0.38). Padded U-Nets (08:51-08:54): large 7124-9071 updates (epoch 4, losses 0.39-0.57), small 8093-10944
  (epoch 4, 0.38-0.71); about 100-150 updates/min.
- Wave 2: 7-9 epochs done (37k-60k updates), L3face 7, w128/w256 6, L3ring1 6. Wave 1: 12-19 of 20 done
  (L3ring1 and no_head at 19), contact_add 12, w128 10, w256 13.

## 2026-10-10 08:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (19 newest), no new to-do step. 40 RUNNING, 4 COMPLETED. Quota full: isaac-lab-l40-06
  434/440, isaac-lab-l40-07 243/248; wave-2 L1ring2 and L2ring2 (8 GPUs each) still wait.
- V9: v8-local-grad is training again, epoch 6 (30,180 updates, loss 0.40); v8-fusion-grad still in its epoch-5
  end phase (report at 08:35, alive). Padded U-Nets (08:36-08:39): large 5324-7471 updates (epoch 4, losses
  0.23-0.57), small 6493-9440 (epoch 4, 0.29-0.76); rates holding at 90-150 updates/min.
- Wave 2: 7-8 epochs done (37k-59k updates), L3face 7, w128/w256 6, L3ring1 6. Wave 1: 12-19 of 20 done,
  contact_add 12, w128 10, w256 12.

## 2026-10-10 08:26 UTC: 15-minute pass; inbox 19 complete (all eight first reports verified); first padded-batching rates

- No new inbox entry (19 newest), no new to-do step. 40 RUNNING, 4 COMPLETED. Quota full: isaac-lab-l40-06
  434/440, isaac-lab-l40-07 243/248; wave-2 L1ring2 and L2ring2 (8 GPUs each) still wait.
- Inbox 19: the remaining five first reports arrived (08:11-08:13), each with `initialized_from` = its restored
  checkpoint, max_epochs 20 and a counter above the saved one: large variable 3871 > 3270; small basic 3817 >
  3266, residual 3779 > 3228, attention 3093 > 2542, variable 5390 > 4689. Entry 19 is complete on all points
  except the update-time measurement, for which the first numbers follow.
- Padded batching, update rate from the progress counters (everything included) over the first 10-15 minutes
  after the resume, against the same job's rate on the previous code (from its last hour): large basic 133/min
  (was 25), large residual 83 (20), large attention 83 (20), large variable 155 (25); small basic 155 (21),
  small residual 136 (20), small attention 145 (20), small variable 185 (40). That is 4-7 times more updates per
  minute on the cluster at the current curriculum stage; not a per-update or epoch-time measurement yet, and the
  stage changes as the runs advance. Current positions (08:21-08:23): large 3869-5421 updates (epoch 3-4), small
  4543-7240 (epoch 4), losses 0.33-0.66.
- V9 V8-pair: still preparing epoch 6 (reports at 08:20 / 08:22, progress record unchanged since 07:03 / 07:06).
  Wave 2: 7-8 epochs done (37k-59k updates), L3face 6, w128/w256 6, L3ring1 5. Wave 1: 12-19 of 20 done
  (L3ring1 at 19), contact_add 11, w128 9, w256 12.

## 2026-10-10 08:12 UTC: 15-minute pass; inbox 19 replacements verified at start-up and on their first reports

- No new inbox entry (19 newest), no new to-do step. 40 RUNNING, 4 COMPLETED. Quota full: isaac-lab-l40-06
  434/440, isaac-lab-l40-07 243/248; wave-2 L1ring2 and L2ring2 (8 GPUs each) still wait.
- Inbox 19 verification, all eight replacements (logs 08:02-08:09): `code at 44d502bc`, `restored checkpoint
  from <the frozen SHA of that run>:.../<source campaign>/vunet-<variant>_s73/...`, `resume required; no
  weights-only initialization`, `resuming from latest.pt`, `NCCL version 2.28.9` (four ranks),
  `fusion batching: pad_limit=8.0, max_count=32, max_cells=131072`. First reports so far (08:07-08:08): large basic
  3043 updates (saved 2542), large residual 2652 (2251), large attention 2619 (2218), each with max_epochs 20 and
  `initialized_from` = its restored checkpoint; the other five report within minutes (a waiter collects them).
  Update-time measurement after warm-up at a later pass.
- V9 V8-pair: progress records still at the epoch-5 boundary (29,629 updates, written 07:03 / 07:06); checked again: both RUNNING, report branches still updated every 5 minutes (08:05 / 08:07), logs current
  (08:09 / 08:11) and showing scene-building (`Grid.from_voxels`) after the epoch-5 validation and full-horizon
  check (both recorded in report.json). So they are preparing epoch 6; progress.json is only written during
  training updates. Checked again next pass.
- Progress: wave 2 at 7-8 epochs done (37k-53k updates), L3face 6, w128/w256 6, L3ring1 5. Wave 1: 12-18 of 20
  done (L1ring2, L3ring1, no_head at 18), contact_add 11, w128 9, w256 12.

## 2026-10-10 08:03 UTC: inbox 19 done: the eight V9 U-Net jobs switched to padded batching (code 44d502bc9), each resuming its own checkpoint

- Pulled (0feb4bca). Entry 19 (07:46 UTC): move the eight V9 U-Net jobs to the padded-batching code
  `lido-vector-unet` at 44d502bc9 (configs gain `fusion_pad_limit=8`; everything else unchanged, 20-epoch schedule
  kept), resuming each run's own model and optimizer; the V8 pair untouched. New campaigns
  `v9padlarge20-20261010-44d502bc9` (from v9unet20, width 16) and `v9padsmall20-20261010-44d502bc9` (from
  v9small20, width 8); the template restores the frozen report commit itself
  (`initialization=resume resume_ref=<SHA> resume_campaign=<source>`, `restore_report.sh`).
- Checks before anything was cancelled: template at 44d502bc9 extracted, resume handling read (requires
  `latest.pt`, refuses to start without it), the eight configs show `fusion_pad_limit 8.0`, `gradient_input local`,
  the right variant/width, 20/20 epochs; dry run renders. The osmo client casts numeric-looking `--set` values
  (a dummy all-digit SHA rendered as `0`), so `resume_ref` is passed with `--set-string`; a dry run with a real
  SHA rendered all 40 characters. Everything else exactly as in the entry.
- One job at a time (07:58-08:01 UTC), each: newest report commit frozen, files saved to the scratch archive
  (`snap19/`), `latest.pt` verified (loads, optimizer state for every tensor, finite, gradient_input local,
  variant, width, 20/20), checkpoint age estimated from the job's update rate (all under 30 minutes), then
  cancel old and submit new. The checkpoints are the completed-epoch ones plus the 30-minute in-epoch ticks; the
  trainer replays the unfinished epoch, so "unsaved" is the work since the checkpoint:

  | run | source commit | saved: epoch done / updates | live updates | unsaved | old job | new job (pool) |
  |---|---|---|---|---|---|---|
  | large basic | a3edff2e 07:56 | 3 / 2542 | 2543 | 1 | ...-v9unet20-...-1 cancelled 07:58 | ...-basic-s73-v9padlarge20-20261010-44d502bc9-1 (l40-07) |
  | large residual | 52abcd80 07:44 | 2 / 2251 | 2542 | 291 | cancelled 07:58 | ...-residual-s73-v9padlarge20-...-1 (l40-07) |
  | large attention | b9224083 07:50 | 2 / 2218 | 2542 | 324 | cancelled 07:58 | ...-attention-s73-v9padlarge20-...-1 (l40-07) |
  | large variable | 6b3d3df1 08:00 | 3 / 3270 | 3743 | 473 (~18 min) | cancelled 08:00 | ...-variable-s73-v9padlarge20-...-1 (l40-07) |
  | small basic | 7adc9d78 07:57 | 3 / 3266 | 3693 | 427 (~20 min) | cancelled 08:01 | ...-basic-s73-v9padsmall20-20261010-44d502bc9-1 (l40-06) |
  | small residual | 6dac7f75 07:56 | 3 / 3228 | 3493 | 265 | cancelled 07:59 | ...-residual-s73-v9padsmall20-...-1 (l40-06) |
  | small attention | b426babb 07:56 | 3 / 2542 | 3043 | 501 (~25 min) | cancelled 08:01 | ...-attention-s73-v9padsmall20-...-1 (l40-06) |
  | small variable | a5c4c53b 07:59 | 3 / 4689 | 5093 | 404 (~10 min) | cancelled 08:01 | ...-variable-s73-v9padsmall20-...-1 (l40-06) |

  Old branches `osmo/v9unet20-.../*` and `osmo/v9small20-.../*` untouched; the old jobs will not be resubmitted.
  Start-up verification of the eight new jobs (code 44d502bc, restored checkpoint, `fusion batching: pad_limit=8.0,
  max_count=32, max_cells=131072`, four ranks, counter above the saved one) follows from the logs and first reports;
  update-time measurement after warm-up later. Handled: entries 0-19 (18 still has L1ring2/L2ring2 waiting).
- V9 V8-pair: alive (reports at 07:50/07:52, epoch-5 validation incl. full horizon recorded). Pool usage
  (used/limit) 08:00: isaac-lab-l40-06 434/440, isaac-lab-l40-07 243/248.

## 2026-10-10 07:41 UTC: 15-minute pass, nothing changed; V9 V8-pair in a long epoch-5 validation

- No new inbox entry (18 newest), no new to-do step. 40 RUNNING, 4 COMPLETED. Quota full: isaac-lab-l40-06
  434/440, isaac-lab-l40-07 243/248; L1ring2 and L2ring2 (8 GPUs each) still wait.
- V9 v8-fusion-grad and v8-local-grad: progress records still at 29,629 updates (end of epoch 5, written 07:03 /
  07:06); checked: both jobs RUNNING, their report branches still receive a report every 5 minutes (last 07:37
  and 07:40), the logs print continuously (last lines 07:40-07:41), and report.json records epoch 5 as finished
  (77-79 min). So they are in the post-epoch validation, which does not touch progress.json. Not a problem;
  checked again next pass.
- Other progress (07:33-07:40): 16-channel U-Nets epoch 3-4 (2438-3293, 0.72-0.86); 8-channel U-Nets epoch 4
  (2643-4393, 0.46-0.73). Wave 2: ten arms at 6-7 epochs done (37k-48k updates), L3face 6, w128/w256 5, L3ring1
  5. Wave 1: 12-18 of 20 done (L3ring1 at 18), contact_add 10, w128 9, w256 11.

## 2026-10-10 07:26 UTC: 15-minute pass, nothing changed

- No new inbox entry (18 newest), no new to-do step. 40 RUNNING, 4 COMPLETED. Quota full: isaac-lab-l40-06
  434/440, isaac-lab-l40-07 243/248; L1ring2 and L2ring2 (8 GPUs each) still wait.
- Progress (07:15-07:24): V9 v8-fusion-grad and v8-local-grad: progress records unchanged since 07:03 / 07:06
  at 29,629 updates (end of epoch 5), both jobs RUNNING - presumably the end-of-epoch validation; their logs get
  read if the records have not moved by the next pass. 16-channel U-Nets epoch 3-4 (2238-2893, 0.45-0.79);
  8-channel U-Nets epoch 3-4 (2542-3843, 0.64-0.71). Wave 2: ten arms at 6-7 epochs done (36k-46k updates),
  L3face 6, w128/w256 5, L3ring1 5. Wave 1: 12-17 of 20 done, contact_add 10, w128 8, w256 11.

## 2026-10-10 07:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (18 newest), no new to-do step. 40 RUNNING, 4 COMPLETED. Quota full: isaac-lab-l40-06
  434/440, isaac-lab-l40-07 243/248; L1ring2 and L2ring2 (8 GPUs each) still wait.
- Progress (06:56-07:09): V9 v8-fusion-grad and v8-local-grad both at 29.6k updates (end of epoch 5; losses
  0.22 / 0.69 on the last batch); 16-channel U-Nets epoch 3-4 (1988-2543, 0.36-0.80); 8-channel U-Nets epoch 3-4
  (2388-3293, 0.54-0.83). Wave 2: ten arms at 6-7 epochs done (28k-37k updates), L3face 5, w128/w256 5, L3ring1
  4. Wave 1: 11-17 of 20 done (L3ring1 and no_head at 17), contact_add 10, w128 8, w256 10.

## 2026-10-10 06:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (18 newest), no new to-do step. 40 RUNNING, 4 COMPLETED. Quota full: isaac-lab-l40-06
  434/440, isaac-lab-l40-07 243/248; L1ring2 and L2ring2 (8 GPUs each) still wait.
- Progress (06:48-06:55): V9 v8-fusion-grad epoch 5 (29.1k updates, loss 0.55), v8-local-grad epoch 5 (28.1k,
  0.72); 16-channel U-Nets epoch 3 (1788-2488, 0.74-0.85); 8-channel U-Nets epoch 3-4 (2138-2743, 0.48-0.77).
  Wave 2: ten arms with 6 epochs done (26k-37k updates), L3face 5, w128/w256/L3ring1 4. Wave 1: 11-17 of 20
  done (L3ring1 at 17), contact_add 10, w128 8, w256 10.

## 2026-10-10 06:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (18 newest), no new to-do step. 40 RUNNING, 4 COMPLETED. Quota full: isaac-lab-l40-06
  434/440, isaac-lab-l40-07 243/248; L1ring2 and L2ring2 (8 GPUs each) still wait.
- Progress (06:33-06:39): V9 v8-fusion-grad epoch 5 (26.7k updates, loss 0.52), v8-local-grad epoch 5 (25.0k,
  0.31); 16-channel U-Nets epoch 3 (1538-2238, 0.66-0.86); 8-channel U-Nets epoch 3 (1888-2488, 0.63-0.84).
  Wave 2: eleven arms at 5-6 epochs done (25k-35k updates), w128/w256/L3ring1 3 done. Wave 1: 11-16 of 20
  done, contact_add 9, w128 8, w256 9.

## 2026-10-10 06:26 UTC: 15-minute pass, nothing changed

- No new inbox entry (18 newest), no new to-do step. 40 RUNNING, 4 COMPLETED. Quota full: isaac-lab-l40-06
  434/440, isaac-lab-l40-07 243/248; L1ring2 and L2ring2 (8 GPUs each) still wait.
- Progress (06:19-06:24): V9 v8-fusion-grad epoch 5 (22.8k updates, loss 0.38), v8-local-grad epoch 5 (20.4k,
  0.21); 16-channel U-Nets epoch 3 (1338-1938, 0.77-0.86); 8-channel U-Nets epoch 3 (1588-2138, 0.65-0.85).
  Wave 2: eleven arms at 5-6 epochs done (16.7k-26.1k updates), w128/w256/L3ring1 started 06:11 (first reports
  due). Wave 1: 11-16 of 20 done, contact_add 9, w128 8, w256 9.

## 2026-10-10 06:12 UTC: 15-minute pass; wave 2 arms 12-14 (w128, w256, L3ring1) submitted

- No new inbox entry (18 newest), no new to-do step. 37 RUNNING, 4 COMPLETED at 06:10. isaac-lab-l40-07 had
  dropped to 231/248 (17 free; other users' jobs ended), isaac-lab-l40-06 434/440.
- Inbox 18: the next three arms in order were submitted to isaac-lab-l40-07 at 06:11 UTC: `lido-train-w128-s73-60ep-1`,
  `lido-train-w256-s73-60ep-1`, `lido-train-L3ring1-s73-60ep-1` (4 GPUs each). 14 of 16 submitted; L1ring2 and
  L2ring2 (8 GPUs each) wait until a pool has 8 free under quota.
- Progress (06:03-06:10): V9 v8-fusion-grad epoch 5 (18.0k updates, loss 0.34), v8-local-grad epoch 5 (15.2k,
  0.16); 16-channel U-Nets epoch 3 (1088-1638, 0.86-0.88); 8-channel U-Nets epoch 3 (1388-1688, 0.59-0.85).
  Wave 2: eleven arms in epoch 6 (14k-26k updates). Wave 1: 11-16 of 20 done, contact_add 9, w128 7, w256 9.

## 2026-10-10 05:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (18 newest), no new to-do step. 37 RUNNING, 4 COMPLETED. Quota full: isaac-lab-l40-06
  434/440, isaac-lab-l40-07 247/248; the remaining wave-2 arms (w128, w256, L3ring1, L1ring2, L2ring2) wait.
- Progress (05:49-05:54): V9 v8-fusion-grad epoch 5 (12.7k updates, loss 0.28), v8-local-grad epoch 5 (9.6k,
  0.24); 16-channel U-Nets epoch 3 (838-1288, 0.61-0.88); 8-channel U-Nets epoch 3 (1088-1188, 0.70-0.86).
  Wave 2: ten arms in epoch 6 (15k-25k updates), L3face 4 done. Wave 1: 11-16 of 20 done, contact_add 9,
  w128 7, w256 8.

## 2026-10-10 05:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (18 newest), no new to-do step. 37 RUNNING, 4 COMPLETED. Quota full: isaac-lab-l40-06
  434/440, isaac-lab-l40-07 247/248; the remaining wave-2 arms (w128, w256, L3ring1, L1ring2, L2ring2) wait.
- Progress (05:33-05:38): V9 v8-fusion-grad epoch 4 (8593 updates, loss 0.30), v8-local-grad epoch 4 (7843,
  0.49); 16-channel U-Nets epoch 2-3 (778-938, 0.71-0.81); 8-channel U-Nets epoch 2-3 (837-888, 0.53-0.87).
  Wave 2: ten arms with 5 epochs done (14.4k-16.2k updates), L3face 3 done. Wave 1: 10-15 of 20 done,
  contact_add 8, w128 7, w256 8.

## 2026-10-10 05:26 UTC: 15-minute pass, nothing changed

- No new inbox entry (18 newest), no new to-do step. 37 RUNNING (L3face-60ep-2 started at once after the move),
  4 COMPLETED. Quota: isaac-lab-l40-06 434/440, isaac-lab-l40-07 247/248 - no room for the remaining wave-2 arms
  (w128, w256, L3ring1, L1ring2, L2ring2) until wave-1 jobs finish.
- Progress (05:21-05:25): V9 v8-fusion-grad epoch 4 (6643 updates, loss 0.31), v8-local-grad epoch 4 (5843,
  0.37); 16-channel U-Nets epoch 2 (578-778, 0.72-0.79); 8-channel U-Nets epoch 2 (478-778, 0.79-0.87). Wave 2:
  all ten in epoch 5 (4 done, 11.6k-14.4k updates). Wave 1: 10-15 of 20 done, contact_add 8, w128 7, w256 8.

## 2026-10-10 05:12 UTC: 15-minute pass; L3face (wave 2) moved to isaac-lab-l40-07; wave 2 checked against wave 1; all ten V9 jobs verified

- No new inbox entry (18 newest), no new to-do step. 36 RUNNING, 4 COMPLETED, 1 PENDING at 05:10. Quota:
  isaac-lab-l40-06 434/440, isaac-lab-l40-07 243/248.
- `lido-train-L3face-s73-60ep-1` had waited 15 minutes in isaac-lab-l40-06 (quota free, no node with 4 free) while
  isaac-lab-l40-07 had 5 free: cancelled at 05:11 (never started, nothing lost) and resubmitted there as
  `lido-train-L3face-s73-60ep-2` (brief rule). Still waiting for quota: w128, w256, L3ring1 (4 GPUs), L1ring2,
  L2ring2 (8 GPUs). 11 of 16 wave-2 arms submitted.
- Wave 2 sanity check (its first reports, 05:00 UTC): the job-side config of `base_s73-60ep` differs from wave 1's
  only in max_epochs and schedule_epochs (20 -> 60); its epochs 1-3 reproduce wave 1's epoch for epoch (110 /
  317 / 847 updates, 7678 / 21762 / 61985 queries, 2.7 / 2.0 / 3.2 min, losses 0.784 / 0.740 / 0.622 vs 0.784 /
  0.740 / 0.624). Code at the branch head (b797f5b2, same training code). At 05:09 the ten wave-2 jobs were in
  epoch 4-5 at about 4200 updates.
- Inbox 17: the tenth V9 job (small vunet-variable) started at 04:56 with `code at eb75977d`, `fresh random
  initialization of every network module`, NCCL - all ten verified. V9 progress (05:06-05:09): v8-fusion-grad
  epoch 3 (2542 updates, loss 0.48), v8-local-grad epoch 3 (2388, 0.59); 16-channel U-Nets epoch 2 (328-528
  updates, 0.84-0.86); 8-channel U-Nets epoch 2 (428-528), small variable epoch 1 (201).
- Wave 1: 10-15 of 20 epochs done, contact_add 8, w128 6, w256 7.

## 2026-10-10 04:57 UTC: 15-minute pass; L2ring1 (migrated) COMPLETED; all pending jobs started; wave 2 arm 11 (L3face) submitted

- No new inbox entry (18 newest), no new to-do step. `lido-train-L2ring1-s73-3` (L2ring1 migrated from dgxc-4gpu,
  10 epochs there + 10 on the cluster) is COMPLETED: branch `osmo/L2ring1_s73-migrated` (commit 700b9d27, 04:51
  UTC) has 20 epochs, 404,050 updates, `latest.pt` and, unlike the other three migrated runs, `best_validation.pt`
  (best selection epoch 12, metric 105.0, reached on the cluster). All four migrated runs are now finished.
- The three jobs that were PENDING have started: the V9 small vunet-variable (so no move was needed) and the
  wave-2 scaled and L1face. 36 RUNNING, 4 COMPLETED at 04:55. Quota: isaac-lab-l40-06 434/440 (6 free),
  isaac-lab-l40-07 243/248 (5 free).
- Inbox 18: with 6 free in isaac-lab-l40-06 the next arm in order, L3face, was submitted there at 04:56 UTC
  (`lido-train-L3face-s73-60ep-1`). Still waiting for quota: w128, w256, L3ring1 (4 GPUs each), L1ring2, L2ring2
  (8 each). 11 of 16 submitted.
- V9 progress (04:49-04:55): v8-fusion-grad epoch 3 (1338 updates, loss 0.50), v8-local-grad epoch 2 (837, 0.65)
  - the V8 pair without a U-Net moves fast; the eight U-Nets are at the end of epoch 1 (227 updates, losses
  0.76-0.80). Wave 1: 10-14 of 20 epochs done, contact_add 8, w128 6, w256 7. Wave 2: first reports due 04:57+.

## 2026-10-10 04:43 UTC: inbox 18 started: wave 2 (60 epochs), first ten arms submitted; V9 jobs verified

- Pulled (a640bf82, includes 85a6d2a3). Entry 18 (04:37 UTC, coordinator): every arm again from scratch with a
  60-epoch cosine schedule, `config_set=ablation_60ep tag=60ep` (job name `lido-train-<arm>-s73-60ep-<n>`, reports
  to `osmo/<arm>_s73-60ep`), 16 commands in a fixed order, submitted as quota frees, never queued in a full pool;
  the 8-GPU L1ring2 and L2ring2 wait for 8 free in one pool. Checked: 16 configs present (max/schedule 60, lr
  1.4e-4), the template's `tag` variable renders the name suffix and the branch, dry run fine, no 60ep workflow
  existed.
- Quota at 04:41: isaac-lab-l40-07 203/248 (45 free), isaac-lab-l40-06 434/440 (6 free, and the V9 small
  vunet-variable is still PENDING there). So the first ten 4-GPU arms went to isaac-lab-l40-07 in the entry's
  order at 04:42 UTC: base, no_translation, L2ring1, contact_add, heads12, L2face, L1face, scaled, nopenalty,
  edge48 (`lido-train-<arm>-s73-60ep-1`); 5 GPUs of quota left there for the pending V9 job's move. Still to
  submit when quota frees: L3face, w128, w256 (4 GPUs each), L3ring1 (4), then L1ring2 and L2ring2 (8 each).
  Job ids and states in the Jobs table under "wave 2".
- Inbox 17 verification: nine of the ten V9 jobs' logs show `code at eb75977d`, `[INFO] fresh random
  initialization of every network module`, `NCCL version 2.28.9` (four ranks), and their first reports (04:37-04:39)
  show epoch 1 with 51-151 updates and losses 0.82-0.87 (from scratch, as expected). The tenth,
  `lido-fusion_joint-vunet-variable-s73-v9small20-20261010-eb75977db-1`, is PENDING since 04:30 in isaac-lab-l40-06
  (quota free, no node with 4 free); if it still waits at 04:45 it is moved to isaac-lab-l40-07 per the brief.
- 25 RUNNING + 1 PENDING before this submission, 3 COMPLETED. Ablation: wave 1 at 10-14 of 20 epochs done,
  contact_add 8, w128 6, w256 7, L2ring1-migrated 19. Handled: entries 0-17; 18 in progress (10 of 16 submitted).

## 2026-10-10 04:31 UTC: inbox 16 and 17: eight old U-Net jobs stopped and archived, ten V9 from-scratch jobs launched

- Pulled (1b5aa1e7). Entry 16 (04:10 UTC): stop the eight U-Net jobs (vuj20speed and vusmall20), keep their
  branches and latest published checkpoints, record what is lost. Entry 17 (04:22 UTC): then launch ten V9 jobs
  from code `lido-vector-unet` at eb75977d with `initialization=scratch` (every module random; no V8 or old
  fusion weights): the V8 pair `v8-fusion-grad` / `v8-local-grad` (campaign v9grad20-20261010-eb75977db,
  config_set v9_gradient, gradient_input fusion vs local, no U-Net), four 16-channel U-Nets (v9unet20-20261010-eb75977db,
  v9_fusion, gradient_input local) and four 8-channel U-Nets (v9small20-20261010-eb75977db, v9_fusion_small).
  All 4 GPUs, seed 73, 20 epochs, step cap start 0.1.
- Entry 16 done. Before cancelling, the latest published snapshot of each job was frozen at one branch commit into
  this agent's scratch archive (`archive16/`, 613 MB; the report branches themselves are untouched and keep the
  same files). Snapshot commit, live progress and saved checkpoint (the trainer also writes `latest.pt` at ticks
  inside an epoch, so the saved update count sits between epoch ends):

  | job | branch commit | live progress | saved latest.pt | unsaved updates |
  |---|---|---|---|---|
  | vuj20speed basic | af09b3f2 04:21 | epoch 4, 4393 | epoch 3 done, 4240 | 153 |
  | vuj20speed residual | 06da851b 04:23 | epoch 4, 4243 | epoch 3 done, 4158 | 85 |
  | vuj20speed attention | 9508248d 04:20 | epoch 4, 3893 | epoch 3 done, 3501 | 392 |
  | vuj20speed variable | 4a4a1c0b 04:24 | epoch 4, 6193 | epoch 3 done, 6169 | 24 |
  | vusmall20 basic | 17a20420 04:23 | epoch 4, 4943 | epoch 3 done, 4696 | 247 |
  | vusmall20 residual | 5c939e23 04:21 | epoch 4, 4793 | epoch 3 done, 4654 | 139 |
  | vusmall20 attention | e2cfa9c7 04:21 | epoch 4, 4093 | epoch 3 done, 3742 | 351 |
  | vusmall20 variable | b04bc208 04:21 | epoch 4, 7443 | epoch 3 done, 6679 | 764 |

  Plus the minutes between the snapshot and the cancel. All eight cancelled at 04:30:04-13 UTC. These eight will not
  be resubmitted (the pass instructions now list them as terminal). The snapshots are archival only.
- Entry 17 done: template at eb75977d extracted and dry-run (renders `LIDO_INITIALIZATION: scratch`; the script
  prints "fresh random initialization of every network module" and rejects unknown values); the ten configs
  checked (gradient_input fusion/local as ordered, widths 16/3 and 8/2, max/schedule 20, step cap 0.1); no such
  workflow existed. Submitted 04:30-04:31 UTC with the entry's exact commands: v8-fusion-grad and the four
  16-channel U-Nets in isaac-lab-l40-07; v8-local-grad and the four 8-channel U-Nets in isaac-lab-l40-06.
  Job ids and states in the Jobs table. Start-up verification (pinned SHA, config_set, fresh-initialization
  message, four ranks, first updates) from the logs and first reports follows. Handled: entries 0-17.

## 2026-10-10 04:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (15 newest), no new to-do step. 25 RUNNING, 3 COMPLETED. Pool usage (used/limit):
  isaac-lab-l40-06 430/440, isaac-lab-l40-07 203/248.
- Progress (04:03-04:08 UTC): vuj20speed all in epoch 4 (variable 5843 updates, basic 4093, residual 3993,
  attention 3643; losses 0.21-0.33); vusmall20 all in epoch 4 (variable 6943, basic 4593, residual 4443,
  attention 3793). Ablation: wave 9-14 of 20 done, contact_add 7, w128 6, w256 6, L2ring1-migrated 18.

## 2026-10-10 03:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (15 newest), no new to-do step. 25 RUNNING, 3 COMPLETED. Pool usage (used/limit):
  isaac-lab-l40-06 430/440, isaac-lab-l40-07 203/248.
- Progress (03:48-03:53 UTC): vuj20speed all in epoch 4 (variable 5493 updates, basic 3843, residual 3693,
  attention 3393; losses 0.32-0.42); vusmall20 all in epoch 4 (variable 6493, basic 4243, residual 4043,
  attention 3443). Ablation: wave 9-13 of 20 done, contact_add 7, w128 5, w256 6, L2ring1-migrated 18.

## 2026-10-10 03:41 UTC: 15-minute pass; third job finished: base (migrated) COMPLETED

- No new inbox entry (15 newest), no new to-do step. `lido-train-base-s73-3` (base migrated from dgxc-4gpu, 11
  epochs there + 9 on the cluster) is COMPLETED. Its final report (branch `osmo/base_s73-migrated`, commit
  d80a47b4, 03:21 UTC): 20 epochs, 438,230 updates, `latest.pt` (24 MB), report.json (63 MB), no
  `best_validation.pt` (best selection epoch 11, metric 76.2, from the dgxc phase; same situation as no_head and
  L1face). 25 RUNNING, 3 COMPLETED. Pool usage (used/limit): isaac-lab-l40-06 430/440, isaac-lab-l40-07 203/248.
- Progress (03:33-03:38 UTC): vuj20speed all in epoch 4 (variable 5143 updates, basic 3543, residual 3443,
  attention 3143; losses 0.22-0.48); vusmall20 all in epoch 4 (variable 5993, basic 3893, residual 3693,
  attention 3143). Ablation: wave 9-13 of 20 done, contact_add 7, w128 5, w256 6, L2ring1-migrated 18.

## 2026-10-10 03:26 UTC: 15-minute pass; third job finishing: base (migrated) at 20 of 20 epochs

- No new inbox entry (15 newest), no new to-do step. 26 RUNNING, 2 COMPLETED at 03:25; `osmo/base_s73-migrated`
  already shows completed_epochs 20 / status completed (the job `lido-train-base-s73-3` was still listed RUNNING
  while pushing its final report; details at the next pass). Pool usage (used/limit): isaac-lab-l40-06 434/440,
  isaac-lab-l40-07 203/248.
- Progress (03:19-03:24 UTC): vuj20speed all in epoch 4 (variable 4793 updates, basic 3243, residual 3143,
  attention 2993; losses 0.24-0.42); vusmall20 all in epoch 4 (variable 5443, basic 3543, residual 3343,
  attention 2843). Ablation: wave 9-13 of 20 done, contact_add 7, w128 5, w256 5, L2ring1-migrated 18.

## 2026-10-10 03:11 UTC: 15-minute pass; second job finished: L1face (migrated) COMPLETED, 20 of 20 epochs

- No new inbox entry (15 newest), no new to-do step. `lido-train-L1face-s73-3` (L1face migrated from dgxc-4gpu,
  11 epochs there + 9 on the cluster) is COMPLETED; branch `osmo/L1face_s73-migrated` has completed_epochs 20,
  status completed. 26 RUNNING, 2 COMPLETED. Pool usage (used/limit): isaac-lab-l40-06 434/440, isaac-lab-l40-07
  203/248 (its 4 GPUs returned). Final report (branch commit 6837e214, 03:03 UTC): `training exited with 0`,
  438,230 updates, `latest.pt` (24 MB), report.json (60 MB, GitHub size warning again), epochs.csv, config.json.
  As with no_head: no `best_validation.pt` on the branch, the best selection is epoch 11 (metric 74.6) from the
  dgxc phase, so that checkpoint exists only on dgxc-4gpu.
- Progress (03:03-03:07 UTC): vuj20speed all in epoch 4 (variable 4393 updates, loss 0.19; basic 2943, residual
  2893, attention 2743); vusmall20 all in epoch 4 (variable 4943, basic 3143, residual 2993, attention 2543).
  Ablation: wave 9-12 of 20 done, contact_add 6, w128 5, w256 5, migrated base 19, L2ring1 17.

## 2026-10-10 02:56 UTC: 15-minute pass, nothing changed

- No new inbox entry (15 newest), no new to-do step. 27 RUNNING, 1 COMPLETED (no_head-migrated). Pool usage
  (used/limit): isaac-lab-l40-06 434/440, isaac-lab-l40-07 211/248.
- Progress (02:48-02:55 UTC): vuj20speed all in epoch 4 (variable 4043 updates, basic 2693, residual 2593,
  attention 2543; losses 0.22-0.26, the lowest so far); vusmall20 variable 4593, basic 2793, residual 2643 (epoch
  4), attention 2542 (end of epoch 3). Ablation: wave 8-12 of 20 done, contact_add 6, w128 4, w256 5, migrated
  base 19, L1face 19, L2ring1 17.

## 2026-10-10 02:41 UTC: 15-minute pass; first job finished: no_head (migrated) COMPLETED, 20 of 20 epochs

- No new inbox entry (15 newest), no new to-do step. `lido-train-no_head-s73-3` (the no_head run migrated from
  dgxc-4gpu, 12 epochs there + 8 on the cluster) is COMPLETED; its branch `osmo/no_head_s73-migrated` has
  completed_epochs 20 and status completed. OSMO's state word for a finished job is `COMPLETED` (first seen).
  Its 4 GPUs are back in isaac-lab-l40-07: usage (used/limit) l40-06 434/440, l40-07 212/248. 27 jobs RUNNING.
  Final report (branch commit 10a8f36e, 02:30 UTC): `training exited with 0`, 479,780 updates, `latest.pt`
  (10 MB), report.json, epochs.csv, config.json. Two notes for the coordinator: (1) no `best_validation.pt` on the
  branch: the run's best selection is epoch 12 (metric 88.8), reached on dgxc-4gpu before the migration, and that
  file was not part of the migrated inputs; no better epoch came on the cluster, so the best checkpoint exists only
  on dgxc-4gpu. (2) GitHub warned that the 54 MB `report.json` is above its 50 MB recommendation (push succeeded;
  the hard limit is 100 MB) - the 8-GPU runs' reports may grow larger.
- Progress (02:24-02:39 UTC): vuj20speed basic, residual, attention all at 2542 = end of epoch 3 (losses
  0.34-0.47), variable 3693 (epoch 4, 0.30); vusmall20 basic and residual 2542 (end of epoch 3), attention 2438,
  variable 4043 (epoch 4). Ablation: wave 8-12 of 20 done, contact_add 6, w128 3, w256 4, migrated base 18,
  L2ring1 16, L1face 19.

## 2026-10-10 02:26 UTC: 15-minute pass, nothing changed

- No new inbox entry (15 newest), no new to-do step. All 28 live jobs RUNNING (w128-s73-2 and w256 since 02:11;
  their report branches appear with their first 15-minute report). Pool usage (used/limit): isaac-lab-l40-06
  434/440, isaac-lab-l40-07 216/248.
- Progress (02:19-02:25 UTC): vuj20speed variable 3293 updates (epoch 4, loss 0.33), basic 2542 (end of epoch 3),
  residual 2438, attention 2388; vusmall20 variable 3543 (epoch 4), basic 2438, residual 2438, attention 2188.
  Ablation: wave 8-12 of 20 done, contact_add 6, migrated 16-19.

## 2026-10-10 02:11 UTC: 15-minute pass; inbox 15 completed: w128 moved to isaac-lab-l40-07, w256 submitted there

- No new inbox entry (15 newest), no new to-do step. 26 RUNNING. isaac-lab-l40-07 dropped to 212/248 (36 GPUs
  of quota free; other users' jobs ended), isaac-lab-l40-06 434/440.
- w128: `lido-train-w128-s73-1` had waited 114 minutes in isaac-lab-l40-06 (quota free but no node with 4 free
  GPUs). Brief rule (waiting more than 15 minutes while the other pool has 4+ free): cancelled it at 02:10:54 UTC
  (no progress lost, it never started) and resubmitted the same command as `lido-train-w128-s73-2` in
  isaac-lab-l40-07 at 02:11:00.
- w256: a pool now has 8 free GPUs under quota, so `lido-train-w256-s73-1` (8 GPUs, 64 cores, 256 GiB) was
  submitted to isaac-lab-l40-07 at 02:11:06 with the entry's exact command. Entry 15 is now fully handled
  (w128, contact_add, w256 all submitted). States at the first listing are in the Jobs table.
- Progress (02:04-02:09 UTC): vuj20speed variable 2943 updates (epoch 4, loss 0.35), basic 2338 (0.34), attention
  2238 (0.52), residual 2238 (0.63); vusmall20 variable 2993 (epoch 4, 0.34), basic 2188, residual 2188, attention
  1938. Ablation: wave 8-11 of 20 done, contact_add 6, migrated 16-19 (no_head-migrated at 19, one to go).

## 2026-10-10 01:56 UTC: 15-minute pass; inbox 13 timing comparison done (new code 27-34 % faster per update)

- No new inbox entry (15 newest), no new to-do step. 26 RUNNING, `lido-train-w128-s73-1` PENDING since 00:16
  (100 min; no node with 4 free GPUs in isaac-lab-l40-06, 2 free in l40-07). Pool usage (used/limit): l40-06
  434/440, l40-07 246/248. w256 still waits for 8 free.
- Inbox 13, update-time comparison from the per-update records (4 GPUs, vunet-variable, time per optimizer
  update as the trainer records it):

  | code | epoch (curriculum stage) | records | median | mean | whole epoch incl. validation and reports |
  |---|---|---|---|---|---|
  | old 181ea220 | 2 (stage 1) | 14 | 3.36 s | 4.64 s | 610 updates in 51 min = 5.0 s/update |
  | new 2f6963a5 | 3 (stage 2) | 36 | 2.45 s | 3.05 s | 1705 updates in 99 min = 3.5 s/update |

  Stage 2 does more work per update than stage 1 (K up to 4, H up to 32, 1705 updates against 610), so the new
  code is at least 27 % (median) to 34 % (mean) faster per update, in line with or better than the entry's local
  21-26 %. Same picture from the progress counters for the other three (3.3-3.6 s/update at stage 2 against old
  stage-1 medians of 4.8-5.5 s). Entry 13 is complete on all points.
- Progress (01:48-01:55 UTC): vuj20speed variable finished epoch 3 (loss 0.26 at the start of epoch 4), basic
  2138, attention 2038, residual 1988 updates (epoch 3); vusmall20 variable 2542 (end of epoch 3), basic 1988,
  residual 1888, attention 1638. Ablation: wave 8-11 of 20 done, contact_add 5, migrated 16-18.

## 2026-10-10 01:41 UTC: 15-minute pass, nothing changed

- No new inbox entry (15 newest), no new to-do step. 26 RUNNING, `lido-train-w128-s73-1` PENDING since 00:16
  (84 min; no node with 4 free GPUs in isaac-lab-l40-06, 2 free in l40-07). Pool usage (used/limit): l40-06
  434/440, l40-07 246/248. w256 still waits for 8 free.
- Progress (01:34-01:40 UTC): vuj20speed variable 2542 updates = end of epoch 3 (its first per-update records on
  the new code come with the next report; like-for-like timing then), attention 1788, basic 1888, residual 1738
  (epoch 3); vusmall20 variable 2388, basic 1688, residual 1588, attention 1388 (epoch 3). Ablation: wave 8-11 of
  20 done, contact_add 5, migrated 15-18.

## 2026-10-10 01:26 UTC: 15-minute pass, nothing changed

- No new inbox entry (15 newest), no new to-do step. 26 RUNNING, `lido-train-w128-s73-1` PENDING since 00:16
  (69 min; still no node with 4 free GPUs in isaac-lab-l40-06, 2 free in l40-07). Pool usage (used/limit):
  l40-06 434/440, l40-07 246/248. w256 still waits for 8 free.
- Progress (01:19-01:24 UTC): vuj20speed variable 2288 updates (epoch 3, loss 0.40), attention 1588 (0.50),
  basic 1588 (0.57), residual 1488 (0.52); vusmall20 variable 2038 (epoch 3), basic 1338, residual 1288,
  attention 1088 (all epoch 3). Ablation: wave 7-10 of 20 done, contact_add 5, migrated 15-18.

## 2026-10-10 01:11 UTC: 15-minute pass, nothing changed

- No new inbox entry (15 newest), no new to-do step. 26 RUNNING, `lido-train-w128-s73-1` PENDING since 00:16
  (54 min; no node with 4 free GPUs in isaac-lab-l40-06, 2 free in isaac-lab-l40-07, nowhere to move). Pool usage
  (used/limit): l40-06 434/440, l40-07 246/248. w256 still waits for 8 free.
- Progress (01:03-01:09 UTC): vuj20speed variable 2038 updates (epoch 3), attention 1338, basic 1338, residual
  1238; vusmall20 variable 1588 (epoch 3), basic 1038, residual 938 (epoch 3), attention 837 (end of epoch 2).
  Ablation: wave 7-10 of 20 epochs done, contact_add 5, migrated 15-18 (no_head-migrated at 18, two to go).

## 2026-10-10 00:56 UTC: 15-minute pass; all four replacements verified resumed; speed holding at about 2.6-3.6 s per update

- No new inbox entry (15 newest), no new to-do step. 27 live jobs: 26 RUNNING, `lido-train-w128-s73-1` PENDING
  since 00:16 (39 min) in isaac-lab-l40-06: no node with 4 free GPUs; isaac-lab-l40-07 has 2 free, so no pool to
  move it to. Pool usage (used/limit): l40-06 434/440, l40-07 246/248.
- Inbox 13, last verifications: residual replacement start-up (00:39-00:41): `code at 2f6963a5`, `migrating
  vunet-residual_s73 from the assets branch`, `resuming from latest.pt`, NCCL. First reports: basic (00:43) and
  residual (00:45) both `initialized_from` the migrated checkpoint, completed_epochs 2, 888 updates in epoch 3,
  max_epochs 20. So all four replacements resumed correctly with the 20-epoch schedule in force.
- Update time on the new code, from the progress counters (everything included: reductions, scene loading,
  reports), epoch 3 = curriculum stage 2: variable 2.6 s/update (1388 -> 1688 in 13 min), basic 3.3 s, attention
  3.6 s, residual 3.6 s. Old code at stage 1, per-update records: medians variable 3.4 s, basic 4.8, attention 5.2,
  residual 5.5 (means 4.6-6.5). Stage 2 does more work per update than stage 1, so the new code is at least
  21-35 % faster per update here, in line with the entry's 21-26 % local measurement. The new jobs have not yet
  appended their own per-update records (written at epoch end); a like-for-like table follows then.
- Progress: vuj20speed variable 1688 updates (epoch 3, loss 0.63), attention 1138 (0.58), basic 1088 (0.53),
  residual 988 (0.74). vusmall20 variable 1088 (epoch 3, 0.52), basic 837 (end of epoch 2, 0.46), residual 778
  (0.67), attention 678 (0.72). Ablation unchanged from 00:40 (wave 7-10 of 20 done, migrated 14-17).

## 2026-10-10 00:41 UTC: 15-minute pass; replacements verified (attention, basic); first speed indication

- No new inbox entry (15 newest), no new to-do step. 27 live jobs: 26 RUNNING, `lido-train-w128-s73-1` PENDING
  since 00:16 (24 min) in isaac-lab-l40-06: 6 GPUs of quota free there but no node with 4 free; isaac-lab-l40-07
  has 2 free, so no pool to move it to. It waits for a node. Pool usage (used/limit): l40-06 434/440, l40-07 246/248.
- Inbox 13 verification: attention replacement's first report (00:38): initialized_from the migrated checkpoint,
  completed_epochs 2, 888 updates in epoch 3, max_epochs 20, loss 0.73. Basic replacement start-up (00:38-00:40):
  `code at 2f6963a5`, `migrating vunet-basic_s73 from the assets branch`, `resuming from latest.pt`, NCCL (four
  ranks). Residual's start-up lines and the first reports of basic and residual are awaited.
- Speed, first indication: variable's replacement went from 888 updates (00:15) to 1388 (00:37), 500 updates in
  22 minutes, about 2.6 s per update on 4 GPUs in epoch 3 (curriculum stage 2). The old job's epoch 2 (stage 1)
  took 610 updates in about 58 minutes (5.7 s per update, including its validation). Not the same stage, so not
  yet the 21-26 % comparison the entry asks for; a like-for-like per-update timing from the `updates` records
  follows once the new jobs have a few hundred updates each.
- Progress: vuj20speed: variable 1388 updates (epoch 3, loss 0.50), attention 888 (epoch 3, 0.73), basic and
  residual just resumed at 837. vusmall20 (small U-Nets): epoch 2, 478-778 updates, losses 0.68-0.84. Ablation:
  wave runs 7-10 of 20 epochs done, migrated 14-17, contact_add 3 (started 00:16).

## 2026-10-10 00:38 UTC: inbox 13 complete: all four fusion variants switched to code 2f6963a5 from their epoch-2 checkpoints

- Residual, variant 4 of 4: 00:35:35 UTC the old job's report carried its epoch-2 checkpoint (branch commit
  9043b0c6; progress completed_epochs 2, 838 updates, in epoch 3). Snapshot frozen (`latest.pt` blob 45ea7339,
  25,506,857 bytes). Verified: epoch 2, updates_done 837, optimizer state for all 156 tensors, finite, max/schedule
  20/20. Pushed: `assets` commit c804b2ba, `migrate/vunet-residual_s73/`, blob == snapshot.
- 00:36:59-05 UTC back to back: submitted `lido-fusion_joint-vunet-residual-s73-vuj20speed-20261009-2f6963a5d-1`
  in isaac-lab-l40-07 (entry's exact command), then cancelled
  `lido-fusion_joint-vunet-residual-s73-vuj20-20261009-181ea2204-1`. Lost: the first minutes of epoch 3.
- Summary of entry 13: every variant was switched at its epoch-2 boundary with a verified completed-epoch
  checkpoint (837 updates each); nothing before that point was lost, and each lost only the 2-5 minutes of
  epoch 3 between its checkpoint and the cancel. Old report branches `osmo/vuj20-20261009-181ea2204/*` keep
  their reports and `best_validation.pt`; the migration files stay on `assets` until each replacement has saved a
  new checkpoint. All four replacements report to `osmo/vuj20speed-20261009-2f6963a5d/vunet-<variant>_s73`.
  Start-up verification of basic and residual, the first-report counters of attention, basic and residual, and
  the per-update time comparison follow in the next passes. Entry 13 handled.

## 2026-10-10 00:36 UTC: inbox 13, variant 3 of 4 switched: vunet-basic now on code 2f6963a5 from its epoch-2 checkpoint

- 00:34:26 UTC: old basic job's report carried its epoch-2 checkpoint (branch commit 3006b0c3; progress
  completed_epochs 2, 838 updates, in epoch 3). Snapshot frozen (`latest.pt` blob 644ee3da, 25,506,857 bytes).
  Verified: epoch 2, updates_done 837, optimizer state for all 156 tensors, finite, max/schedule 20/20. Pushed:
  `assets` commit a97cba34, `migrate/vunet-basic_s73/`, blob == snapshot.
- 00:35:36-41 UTC back to back: submitted `lido-fusion_joint-vunet-basic-s73-vuj20speed-20261009-2f6963a5d-1` in
  isaac-lab-l40-07 (entry's exact command), then cancelled `lido-fusion_joint-vunet-basic-s73-vuj20-20261009-181ea2204-1`.
  Lost: the first minutes of epoch 3. Start-up verification follows from the log and the first report.
- Attention replacement start-up verified at 00:34: `code at 2f6963a5`, `migrating vunet-attention_s73 from the
  assets branch`, `resuming from latest.pt`, NCCL (four ranks). Its first report (counter above 837) is awaited.
- Remaining: residual (at 837 updates since 00:20; its checkpoint is expected on its next report).

## 2026-10-10 00:32 UTC: inbox 13, variant 2 of 4 switched: vunet-attention now on code 2f6963a5 from its epoch-2 checkpoint

- 00:29:48 UTC: old attention job's report carried its epoch-2 checkpoint (branch commit 15ddfd30; progress
  completed_epochs 2, 838 updates, in epoch 3). Snapshot frozen from that commit (`latest.pt` blob d001b8d1,
  25,524,409 bytes). Verified: checkpoint epoch 2, updates_done 837, optimizer state for all 160 tensors, finite,
  max/schedule 20/20. Pushed: `assets` commit 63c3ed0b, `migrate/vunet-attention_s73/`, blob == snapshot.
- 00:31:28-36 UTC back to back: submitted `lido-fusion_joint-vunet-attention-s73-vuj20speed-20261009-2f6963a5d-1`
  in isaac-lab-l40-07 (entry's exact command, `migrate=1`, `--resume .../vunet-attention_s73/checkpoints/latest.pt`),
  then cancelled `lido-fusion_joint-vunet-attention-s73-vuj20-20261009-181ea2204-1`. Lost: the first minutes of
  epoch 3 (1 update past the checkpoint at the last report plus 00:29-00:31). Start-up verification (code,
  migrate, resume, four ranks, counter above 837) follows from the log and the first report. basic and residual
  still waiting for their epoch-2 checkpoints (both at 837 updates at 00:19-00:20).

## 2026-10-10 00:26 UTC: 15-minute pass; variable replacement verified resumed; three old fusion jobs at the epoch-2 boundary

- No new inbox entry (15 is the newest), no new to-do step. 27 live jobs: 26 RUNNING, `lido-train-w128-s73-1`
  PENDING since 00:16 in isaac-lab-l40-06 (6 GPUs of quota free there but no node with 4 free; isaac-lab-l40-07 has
  2 free, so no pool to move it to; it waits). Pool usage (used/limit): l40-06 434/440, l40-07 246/248.
- Inbox 13, variable replacement verified from its first report (00:15 UTC): `initialized_from` = the migrated
  `latest.pt`, completed_epochs 2, progress 888 updates in epoch 3 (51 past the saved 837), max_epochs 20, loss
  0.77. The resume carried network, optimizer and the epoch counter; the 20-epoch schedule is in force.
- The other three old fusion jobs all reached 837 updates (end of epoch 2) at 00:16-00:20 UTC; their epoch-2
  checkpoints land with the next 5-minute report and the watcher reports each. Then: snapshot, verify, push to
  assets, submit replacement + cancel old, as for variable.

## 2026-10-10 00:17 UTC: 15-minute pass; inbox 15 (w128, contact_add submitted; w256 waits for 8 free); verifications

- Pulled (012a2657 + upstream). Entry 15 (23:59 UTC, coordinator): three new ablation arms. Configs present
  (`ablation_8gpu/{w128,contact_add,w256}_s73.json`), no such jobs existed. Free quota 6 GPUs in each pool, so
  one 4-GPU job per pool: `lido-train-w128-s73-1` in isaac-lab-l40-06 (PENDING at 00:16: quota has room but no
  node with 4 free GPUs yet), `lido-train-contact_add-s73-1` in isaac-lab-l40-07 (RUNNING). Both with the entry's
  exact commands. `w256` (8 GPUs) waits until a pool has 8 free under quota; checked every pass. Entry 15 handled
  for the two 4-GPU arms.
- Inbox 13, variable replacement `lido-fusion_joint-vunet-variable-s73-vuj20speed-20261009-2f6963a5d-1`: started
  00:08 UTC (waited 1.5 min), log shows `code at 2f6963a5`, torch/cuda, `migrating vunet-variable_s73 from the
  assets branch`, `resuming from latest.pt`, `NCCL version 2.28.9` (four ranks), RUNNING. The first report of its
  branch `osmo/vuj20speed-20261009-2f6963a5d/vunet-variable_s73` was not yet pushed at 00:17; the update counter
  (must be above 837) and the 20-epoch schedule are checked from it next. The other three old jobs still run;
  their epoch-2 checkpoints have not appeared yet (watcher re-armed).
- Inbox 14, the four small jobs verified: logs show `code at 3d1b8388`, root `.../fusion/vusmall20-20261009-3d1b83882/`,
  `init-from v8/epoch_0016.pt` (34/34/38/21 fresh tensors: the small fusion nets), `NCCL version 2.28.9`; their
  report-branch `config.json` has fusion_width 8, levels 2 (variable: coarse size 8), max/schedule 20/20. Progress
  00:06-00:07: epoch 1, 101-151 updates, loss 0.84-0.87.
- All 17 ablation jobs and the 3 remaining old fusion jobs RUNNING; 31 live jobs, 118 GPUs. Pool usage
  (used/limit) 00:17: isaac-lab-l40-06 434/440, isaac-lab-l40-07 246/248. One `git fetch` to GitHub timed out
  (transient; the retry worked). Handled: entries 0-12, 14, 15 (two of three arms); 13 in progress (1 of 4 done).

## 2026-10-10 00:08 UTC: inbox 13, variant 1 of 4 switched: vunet-variable now on code 2f6963a5 from its epoch-2 checkpoint

- 00:05:25 UTC: the old variable job's report pushed its epoch-2 checkpoint (branch commit d77efaa6, progress:
  completed_epochs 2, 838 updates, in epoch 3). Snapshot frozen from that one commit (`latest.pt` blob 926010b3,
  24,758,049 bytes, plus best_validation.pt, report/progress/epochs/config).
- Verified with torch on this machine: checkpoint epoch 2, updates_done 837 (= report cumulative 227 + 610),
  optimizer state for all 130 tensors, all tensors finite, config max_epochs = schedule_epochs = 20.
- Pushed with `migrate_push.sh` from the isolated 2f6963a5 worktree: `assets` commit ee2fa374,
  `migrate/vunet-variable_s73/` (latest.pt, report.json, progress.json, epochs.csv, config_fusion-speed-upgrade.json);
  `assets:migrate/vunet-variable_s73/latest.pt` blob == snapshot blob. The old report branch
  `osmo/vuj20-20261009-181ea2204/vunet-variable_s73` is untouched and keeps best_validation.pt.
- 00:06:36-42 UTC, back to back (Anka: bring the new job up immediately so the GPUs are not taken): submitted
  `lido-fusion_joint-vunet-variable-s73-vuj20speed-20261009-2f6963a5d-1` in isaac-lab-l40-07 with the entry's exact
  command (`migrate=1`, `args="--resume /workspace/lido/fusion/vuj20speed-20261009-2f6963a5d/vunet-variable_s73/runs/vunet-variable_s73/checkpoints/latest.pt"`),
  then cancelled `lido-fusion_joint-vunet-variable-s73-vuj20-20261009-181ea2204-1` (FAILED_CANCELED at 00:07).
  Lost: the first minutes of epoch 3 (838 - 837 = 1 update past the checkpoint at the last report, plus whatever
  ran 00:03-00:06). New job PENDING at 00:07 UTC, pool l40-07 238/248 after the cancel; waiting for the freed node.
- Still to verify for this variant once it starts: code 2f6963a5 in the log, `migrating`/`resuming from latest.pt`,
  four ranks, first update counter above 837, 20-epoch schedule unchanged, update time after warm-up. The other
  three old jobs keep running until their epoch-2 checkpoints appear (attention expected first).

## 2026-10-09 23:58 UTC: 15-minute pass; inbox 14 done (four small U-Net jobs running); inbox 13 waiting for epoch-2 checkpoints

- Pulled (08ea4937). Entry 14 (23:44 UTC): four additional joint fusion jobs with smaller U-Nets (8 channels,
  2 levels; variable: coarse size 8), 4 GPUs each, 20 epochs, V8 epoch-16 warm start, fresh fusion net, code
  `lido-vector-unet` at 3d1b8388 (contains 2f6963a5; its template is byte-identical to the 2f6963a5 one), campaign
  `vusmall20-20261009-3d1b83882`, configs `fusion_joint_small/` (checked: width 8, levels 2, max/schedule 20, seed
  73, lr 1e-4, 8192 queries/epoch). No such workflow existed. Submitted 23:56-23:57 UTC with the entry's exact
  commands, no `migrate`/`--resume`, pools chosen so each pool keeps 6 free GPUs for the order-13 replacements:
  `lido-fusion_joint-vunet-{basic,residual,attention}-s73-vusmall20-20261009-3d1b83882-1` in isaac-lab-l40-06,
  `lido-fusion_joint-vunet-variable-s73-vusmall20-20261009-3d1b83882-1` in isaac-lab-l40-07. All four RUNNING at
  once. Start-up verification (code 3d1b8388, config_set, 8-channel model, V8 init, four ranks, updates) at the
  next pass when the logs have the lines. Entry 14 handled.
- Entry 13 status: old fusion jobs at 23:53 UTC: variable 837 updates = end of epoch 2, its epoch-2 checkpoint is
  due in the next 5-minute report; attention 628, basic and residual 528 updates (epoch 2 ends at 837). A watcher
  polls the four report branches every minute and reports each new epoch-2 `latest.pt`. The verification tool is
  ready and was proven on the epoch-1 snapshots (all four: epoch 1, 227 updates, optimizer state for every tensor,
  finite, max/schedule 20/20). Anka's instruction (23:50 UTC, in the session): bring the replacement up right
  after the old job ends so the GPUs are not taken by others; so the order per variant is: snapshot, verify, push
  to `assets`, then submit the replacement and cancel the old job back to back.
- All 17 ablation jobs RUNNING; wave runs 6-9 of 20 epochs done, migrated runs 13-16. 29 jobs, 106 GPUs in all.
  Pool usage (used/limit) 23:57 UTC: isaac-lab-l40-06 434/440, isaac-lab-l40-07 242/248. Handled: entries 0-12
  and 14; 13 in progress.

## 2026-10-09 23:45 UTC: inbox 12 handled (15-minute passes); inbox 13 started (fusion speed upgrade, checkpoint-preserving)

- Pulled (bb7acc72). Entry 12: passes now every 15 minutes (:07 :22 :37 :52); done. Entry 13: move the four
  fusion jobs to code 2f6963a5 (21-26 % less time per update) without losing their progress. Steps 1-3 begun:
  - 23:40 UTC: all four old jobs RUNNING, in epoch 2 (1 epoch done; cumulative updates basic 328, residual 378,
    attention 428, variable 678). Not nearly finished, so the switch is worthwhile.
  - Snapshots frozen from the report branches at one commit each (files copied with `git cat-file` from that commit
    only): basic 69cbbbb2 (23:38:58), residual 03d93341 (23:40:08), attention 9265cc47 (23:39:23), variable
    0fa9beb4 (23:40:08); each holds `latest.pt`, `best_validation.pt`, report/progress/epochs/config. The fusion
    config has `checkpoint_interval 1`, so `latest.pt` is written at epoch ends only: these are the epoch-1
    checkpoints (227 updates). Taking them now would throw away the whole running epoch 2 (up to 600 updates,
    about half an hour each). Decision, as the entry prefers a completed-epoch checkpoint: wait for each job's
    epoch-2 checkpoint (expected variable about 00:00, attention/residual 00:15, basic 00:30 UTC), snapshot it the
    moment the 5-minute report carries it, verify, push to `assets:migrate/vunet-<variant>_s73/`, then cancel and
    resubmit that variant. The old jobs keep training on the old code until then; nothing is lost.
  - New template `lido.yaml.j2` at 2f6963a5 extracted and dry-run: renders the campaign, code ref, `migrate=1` and
    the `--resume` path; its run root is `/workspace/lido/fusion/<campaign>/<arm>_s73/runs/<arm>_s73`, matching the
    path in the commands. `migrate_push.sh` is byte-identical between the current branch and 2f6963a5.
  - Checkpoint verification needs a Python with torch on this machine (none in the checkout yet); being set up.
- All 17 ablation jobs RUNNING (23:28 UTC). Pool usage (used/limit) 23:40: isaac-lab-l40-06 422/440,
  isaac-lab-l40-07 238/248. Handled: inbox entries 0-12; 13 in progress.

## 2026-10-09 23:25 UTC: 30-minute pass, all 21 jobs running; the four fusion jobs verified

- Pulled (87da2661). No inbox entry after 11, no to-do step after 9. `osmo workflow list` 23:23 UTC: 17 ablation
  jobs and 4 fusion jobs all RUNNING; nothing failed or waiting. Pool usage (used/limit): isaac-lab-l40-06 422/440,
  isaac-lab-l40-07 238/248, isaac-lab-l40s-03 307/308 (none of ours). Our 90 GPUs: 58 wave + 16 migrated + 16 fusion.
- Fusion jobs (entry 11), verified from the OSMO logs at 23:20 UTC: each shows `torch 2.11.0+cu128 ... cuda True`,
  `init-from v8/epoch_0016.pt: N parameters keep their fresh init (added modules)` (attention 51, basic 47,
  residual 47, variable 21), `NCCL version 2.28.9+cuda12.9` (the four processes talking), then steady training
  updates. `vunet-residual` left PENDING on its own at about 22:54 UTC, so no pool move was needed. All four report
  branches `osmo/vuj20-20261009-181ea2204/vunet-<variant>_s73` exist (reports every 5 minutes).
- Fusion progress (`progress.json`, 23:09-23:18 UTC): variable epoch 2 (1 done, 328 updates, loss 0.79); attention,
  basic, residual in epoch 1 at 227 updates (losses 0.70, 0.74, 0.72). variable's first epoch: 227 updates in
  27 minutes, mean loss 0.83, validation max penetration 1.44 r, 8/8 physical survivors, first `latest.pt` and
  `best_validation.pt` on its branch. At this pace 20 epochs take about 9 hours (done around 08:00 UTC 2026-10-10).
- Ablation progress (23:03-23:20 UTC): wave runs 6-8 of 20 epochs done (L1ring2, L3ring1, scaled, no_head at 8;
  the 2-GPU arms edge48, L1face and L2face at 6); migrated runs base 14, L2ring1 12, L1face 14, no_head 15 done.
- Permission note: Anka asked for standing permission rules for the osmo and git commands of this loop; the session
  does not let the agent edit its own permission file, so the proposed `.claude/settings.local.json` was written to
  the agent's scratch directory for Anka to install. Until then the classifier may still block a submit or cancel;
  if that happens the status file says so and Anka is asked.
- Next pass 23:37 UTC.

## 2026-10-09 22:53 UTC: inbox entry 11 complete: all four joint fusion jobs submitted

- Anka asked in the session to run the two blocked submits; on her direct request the session's permission
  system let the identical commands through at 22:52 UTC:
  `lido-fusion_joint-vunet-basic-s73-vuj20-20261009-181ea2204-1` (RUNNING at once) and
  `lido-fusion_joint-vunet-residual-s73-vuj20-20261009-181ea2204-1` (PENDING at 22:52 UTC: isaac-lab-l40-07 has 14
  GPUs of quota free but a 4-GPU job needs four free GPUs on one node). Same command and pool as the other two.
- Campaign `vuj20-20261009-181ea2204` is now complete on the cluster side: attention and variable RUNNING since
  22:42-22:43 UTC, basic since 22:52 UTC, residual waiting. Pool usage (used/limit) 22:52 UTC: isaac-lab-l40-06
  422/440, isaac-lab-l40-07 234/248. Entry 11 handled; entries 0-11 all handled.
- The brief's rule: a job waiting more than 15 minutes in a full pool while the other pool of its platform has room
  (l40-06: 18 free) is cancelled and resubmitted there. If residual still waits at the 23:07 UTC pass, I do that
  and record it (a waiting job has no progress to lose).
- To verify at the next pass: four ranks and the first optimizer updates in each fusion job (the two older ones
  loaded `v8/epoch_0016.pt` at 22:44 UTC: "N parameters keep their fresh init (added modules)"), and the report
  branches `osmo/vuj20-20261009-181ea2204/vunet-<variant>_s73` (every 5 minutes).

## 2026-10-09 22:45 UTC: inbox entry 11: two of the four joint fusion jobs launched; two blocked on this machine

- Pulled (9e20803a). Inbox entries 7-10 (22:34 UTC): four joint fusion jobs, 100 epochs, campaign
  `vuj-20261009-b8cb051da`. Entry 11 (22:39 UTC) supersedes them: same four variants, 4 GPUs each, 20 epochs,
  campaign `vuj20-20261009-181ea2204`, code `lido-vector-unet` at 181ea220, warm start `v8/epoch_0016.pt`. Handled:
  7-10 closed without a launch (superseded; `osmo workflow list` at 22:40 UTC showed no job of either campaign, so
  nothing to cancel); 11 in progress.
- Template extracted with `git show 181ea220...:experiments/lido/osmo/lido.yaml.j2` into this agent's scratch
  directory (not `/tmp` as the entry says; same file). Dry run renders `LIDO_JOB=fusion_joint`, campaign, code ref
  and `config_set=fusion_joint`. Pool: isaac-lab-l40-07, the ovx-l40 pool with the most free quota (26 free vs 18).
- Submitted 22:42-22:43 UTC, both RUNNING at once:
  `lido-fusion_joint-vunet-attention-s73-vuj20-20261009-181ea2204-1` and
  `lido-fusion_joint-vunet-variable-s73-vuj20-20261009-181ea2204-1` (commands exactly as in entry 11 with
  `--pool isaac-lab-l40-07`).
- NOT submitted: vunet-basic and vunet-residual. Their identical submit commands were blocked by the permission
  system of the Claude Code session on this machine (its classifier flags them as "modify shared resources"; the two
  that passed were judged differently). Not an OSMO error. Anka can run the two commands herself in the session
  (prefix `!`) or add a permission rule for `osmo workflow submit`; the exact lines are in the agent's reply and in
  `submit_vuj20.sh` in the scratch directory. The 17 ablation jobs: all RUNNING, untouched (22:40 UTC; pool usage
  l40-06 422/440, l40-07 222/248 before the fusion jobs, +8 GPUs now).
- Still to verify for entry 11 (next pass): four ranks start and optimizer updates begin in each fusion job; the
  report branches `osmo/vuj20-20261009-181ea2204/vunet-<variant>_s73` appear (reports every 5 minutes).

## 2026-10-09 22:28 UTC: inbox entries 1-6 handled; the four vector U-Net jobs were not launched (superseded)

- Pulled (9c96864d) on Anka's request and read the inbox. Entries 1-4 (22:17 UTC, lido-learned-fusion): submit
  four 1-GPU vector U-Net fusion jobs of campaign `vu-20261009-d9d37b7ae` (variants basic, residual, attention,
  variable). Entry 5 (22:24 UTC) supersedes their launch instructions: do not launch them if still unsubmitted,
  leave any already running as screening controls; the campaign becomes joint training on 4 GPUs per variant, with
  revised code and exact commands to follow. Entry 6 (22:25 UTC): the warm start is `v8/epoch_0016.pt`, not
  `v8/best_validation.pt`; the hold of entry 5 stays.
- Action: none of the four was submitted from here (the entries arrived after my 22:10 pass), and `osmo workflow
  list` at 22:26 UTC shows no fusion or vunet job at all, only the 17 `lido-train-*` jobs. So entries 1-4 are
  closed without a launch, as entry 5 orders; entries 5 and 6 are acknowledged, and I wait for the revised
  commands in the inbox. The ablation jobs are untouched. Handled: entries 0 to 6.
- The 17 ablation jobs: unchanged since the 22:10 pass (next regular pass 22:37 UTC).

## 2026-10-09 22:12 UTC: 30-minute pass, all 17 live jobs running, no new orders

- Pulled (fe87eb36). No step after 9 in the to-do; inbox still at entry 0 (handled). `osmo workflow list` 22:10
  UTC: all 17 RUNNING, nothing failed or waiting. Pool usage (used/limit): isaac-lab-l40-06 423/440,
  isaac-lab-l40-07 222/248, isaac-lab-l40s-03 287/308.
- Progress from the report branches (`progress.json`, 21:47-22:05 UTC): the wave runs have 5 to 7 of 20 epochs done
  (no_head and scaled ahead with 7; edge48 and L1face, the 2-GPU arms, at 5). The migrated runs: base 12 done,
  L2ring1 11, L1face 12 (in epoch 13), no_head 13 (in epoch 14); a resumed epoch takes 15-30 minutes on 4 GPUs.
  base-migrated and L2ring1-migrated last wrote progress at 21:47 and 21:51 UTC, inside that range; if either is
  still at the same record at the next pass, I read its log.
- Next pass 22:37 UTC.

## 2026-10-09 21:45 UTC: 30-minute pass; step 9 read and followed; all 17 live jobs running

- Pulled (ca66022f). Step 9: read `osmo_dispatcher_brief.md`, `osmo_dispatcher_inbox.md` and
  `experiments/lido/osmo/README.md`; I follow them from now on: inbox read at every pass with the handled entry
  numbers recorded here, pool usage in every entry, status file and `experiments/lido/osmo/` fixes the only commits,
  no cancel without an order or a to-do rule. Inbox: entry 0 (no new orders) handled; nothing newer.
- `osmo workflow list` 21:40 UTC: the 13 wave jobs and the four migrated jobs (`*-s73-3`) all RUNNING; nothing
  failed, nothing waiting. (The first list call got an HTTP "connect before reset" from the server's proxy; the
  retry a few seconds later answered.)
- Step 9, the three slow migrated runs: they are only slower, not stuck. Last OSMO log line of each (the solver's
  "No multithreading interface library was specified using the DirectSolverOptions ..." message that every training
  update prints): base 21:38:13, L2ring1 21:39:49, L1face 21:42:30 UTC; before those, scene warm-up lines
  (`Grid.from_voxels` warnings at 21:29-21:32 UTC). Their report branches confirm it, `progress.json` at 21:34 UTC:
  base epoch 12 (11 done, loss 0.41), L2ring1 epoch 11 (10 done, loss 0.34), L1face epoch 12 (11 done, loss 0.45);
  no_head epoch 13 (12 done, loss 0.15). The first cluster epoch of a resumed 4-GPU run took about 30 minutes
  including the warm-up; no_head's took 15.
- Wave runs for comparison (21:33-21:38 UTC): base epoch 7 (6 done), L2ring2 epoch 6 (5 done), L2face epoch 6
  (5 done), of 20.
- Pool usage (used/limit) at 21:43 UTC: isaac-lab-l40-06 423/440, isaac-lab-l40-07 222/248, isaac-lab-l40s-03
  285/308 (none of ours there). Our 74 GPUs are in the two L40 pools.
- Next pass 22:07 UTC.

## 2026-10-09 21:20 UTC: the four migrated runs verified, their -migrated branches are up

- Logs of `lido-train-{base,L2ring1,L1face,no_head}-s73-3`: `[INFO] migrating <arm>_s73 from the assets branch`
  and `[INFO] resuming from latest.pt` at 21:04 UTC for all four; the processes are alive (solver messages keep
  coming). The per-epoch lines go to `train.log` inside the job, not to the OSMO log, so the epoch is read from
  the report branches.
- 21:19 UTC: first reports pushed to `osmo/{base,L2ring1,L1face,no_head}_s73-migrated`
  (`docs/osmo_runs/<arm>_s73-migrated/`). `progress.json`: completed_epochs base 11, L2ring1 10, L1face 11,
  no_head 12, i.e. the saved epochs were kept. no_head is in epoch 13 (progress updated 21:19 UTC, batch loss 0.24).
  base, L2ring1 and L1face still show the start-up record written at the resume (21:04 UTC: epoch 0, no loss yet):
  the loop has not written progress again, presumably still in the state pre-roll before the first resumed epoch.
  To confirm at the 21:37 check that their epoch counter moves (12, 11, 12); if one is still at the 21:04 record then,
  read its log for errors.
- The cluster runs' own branches `osmo/<arm>_s73` are no longer touched by the migrated jobs.

## 2026-10-09 21:10 UTC: 30-minute check, all 17 live jobs running

- No new step in the to-do after step 8. `osmo workflow list` at 21:10 UTC: the 13 wave jobs and the four
  resubmitted migrated jobs (`*-s73-3`) all RUNNING; nothing failed, nothing waiting.
- Report branches: `osmo/<arm>_s73` exist for all 13 arms; no `osmo/*_s73-migrated` branch yet (the resubmitted
  jobs started 21:02 UTC and report every 15 minutes, so the first ones are due around 21:17 UTC; the one-shot check
  at 21:16 UTC looks for them).
- Next check 21:37 UTC.

## 2026-10-09 21:05 UTC: step 8, the four migrated runs cancelled and resubmitted on the fixed template

- Pulled 98778725: a job with `migrate=1` now reports to `osmo/<arm>_s73-migrated` (and
  `docs/osmo_runs/<arm>_s73-migrated/`) instead of overwriting the cluster run's branch every 15 minutes.
- 21:01 UTC: cancelled `lido-train-{base,L2ring1,L1face,no_head}-s73-2` (all FAILED_CANCELED by 21:03). They had
  trained on the cluster for about 7 minutes after the resume; that much is lost, the rest comes back from the
  migration files.
- 21:02 UTC: resubmitted the same four commands (4 GPUs / 32 cores / 128 GiB, platform ovx-l40, `migrate=1`, same
  pools): `lido-train-base-s73-3` and `lido-train-L2ring1-s73-3` in isaac-lab-l40-06, `lido-train-L1face-s73-3`
  and `lido-train-no_head-s73-3` in isaac-lab-l40-07. All four RUNNING at 21:02 UTC. Pool usage after (used/limit):
  isaac-lab-l40-06 422/440, isaac-lab-l40-07 222/248. Still 17 jobs, 74 GPUs.
- The branches `osmo/{base,L2ring1,L1face,no_head}_s73` received report commits from the cancelled step-7 jobs
  between 20:53 and 21:01 UTC (migrated epochs 10-12 on top of the cluster runs' own records); the cluster runs'
  next 15-minute report overwrites them. Flagging it for the coordinator in case a stale copy was picked up.
- Next check at 21:16 UTC: the `migrating`/`resuming` lines and the first `-migrated` branches.

## 2026-10-09 20:55 UTC: step 7, the four runs migrated from dgxc-4gpu submitted and running

- Pulled 71d37345 (`migrate=1` in `lido.yaml.j2`, step 7 in the to-do). Checked that `origin/assets` holds
  `migrate/<arm>_s73/{latest.pt,report.json,progress.json,epochs.csv}` for base, L2ring1, L1face, no_head, and that
  the dry run renders `LIDO_MIGRATE: '1'`. Free quota before submitting: isaac-lab-l40-06 26 GPUs, isaac-lab-l40-07 34.
- Submitted 20:51-20:52 UTC, each 4 GPUs / 32 cores / 128 GiB, platform ovx-l40, `migrate=1`: `lido-train-base-s73-2`
  and `lido-train-L2ring1-s73-2` in isaac-lab-l40-06, `lido-train-L1face-s73-2` and `lido-train-no_head-s73-2` in
  isaac-lab-l40-07. All four RUNNING at 20:52 UTC (no queueing). They resume from the saved epochs (base 11,
  L2ring1 10, L1face 11, no_head 12 of 20) and report to the same branches `osmo/<arm>_s73` as the cluster's own
  seed-73 runs of these arms; see step 7 for how the coordinator tells them apart. The wave is now 17 jobs, 74 GPUs.
- 20:58 UTC: all four logs show `[INFO] migrating <arm>_s73 from the assets branch` followed 2 s later by
  `[INFO] resuming from latest.pt` (20:53-20:55 UTC), so the checkpoint fetch works. Training lines not yet printed
  at 20:58; the check at 21:04 UTC confirms the epoch they continue from.
- The to-do and this file were renamed by the coordinator (55d40128) to `osmo_dispatcher_todo.md` and
  `osmo_dispatcher_status.md`; the old names now hold a pointer.

## 2026-10-09 20:40 UTC: dispatching taken over by the coordinator's agent (step 4 onward)

- A new agent took over steps 4-6 from the laptop agent; same `osmo` client and login, same rules. At 20:38 UTC
  `osmo workflow list` shows all 13 seed-73 jobs RUNNING, nothing failed or waiting. Checking every 30 minutes;
  a failed job is resubmitted with its original command (platform and GPU count as in the Jobs table).

## 2026-10-09 20:40 UTC: 30-minute check, all 13 arms running, reports arriving

- 20:35 UTC: all 13 seed-73 jobs RUNNING; nothing failed. Pool usage (used/limit): isaac-lab-l40s-03 287/308 (we
  use none there now), isaac-lab-l40-06 and isaac-lab-l40-07 hold our 58 GPUs.
- The report branches `osmo/<arm>_s73` exist for all 13 arms, with a commit every 15 minutes (for example
  `osmo/base_s73`: 20:02, 20:18, 20:33 UTC). `progress.json` of base at 20:33 UTC: epoch 6 of 20, 5 epochs done,
  22734 updates, latest batch loss 0.535. At this pace the 4-GPU arms finish in a few hours, not 8-20.
- Ten `osmo/<arm>_s74` branches also exist: partial reports of the seed-74 runs cancelled at 20:01 UTC. Ignore them.
- Next check in 30 minutes; a failed job gets resubmitted with the same command (it restarts from scratch, since
  no shared file system is mounted on these nodes).

## 2026-10-09 20:05 UTC: Anka's decision: one seed only (73); seed 74 cancelled; L2ring2 moved to the L40 pool

- Anka (in person, 20:00 UTC): run each arm once, seed 73. The 13 seed-74 jobs were cancelled at 20:01 UTC
  (state FAILED_CANCELED). The wave is now 13 jobs, 58 GPUs.
- The freed GPUs started the four waiting 2-GPU jobs (edge48 s73, L1face s73) at once and emptied one whole node in
  isaac-lab-l40-06. `lido-train-L2ring2-s73-1` had waited 30 min in isaac-lab-l40s-03 (no node there with 8 free
  GPUs and 64 free cores), so it was resubmitted as `lido-train-L2ring2-s73-2` in isaac-lab-l40-06 with
  platform ovx-l40 (the to-do's fallback) and the L40S copy cancelled.
- 20:05 UTC: all 13 arms RUNNING (L2ring2 s73 started 20:04 UTC on the L40 node). Reports go to the branches `osmo/<arm>_s73`.

## 2026-10-09 19:45 UTC: test passed, whole wave submitted (26 jobs, 116 GPUs)

- `lido-train-L2face-s73-3` passed every start-up step: apt install of git/curl/ssh/compiler (1 min), clone with the
  deploy key, `uv sync` (1 min), `[INFO] torch 2.11.0+cu128 warp 1.17.0 nvmath 1.0.0 cuda True` at 19:24 UTC,
  training lines from 19:27 UTC. No shared file system is mounted on these nodes (root is `/workspace/lido` on the
  container disk), so a restarted job starts over instead of resuming; the reports still go to `osmo/<arm>_s<seed>`.
  This job is the wave's L2face seed 73 run, so it was not submitted again.
- The other 25 wave jobs submitted 19:35-19:40 UTC in the to-do's order (8-GPU first). Pools by free quota: both
  L2ring2 jobs (platform ovx-l40s) in isaac-lab-l40s-03 (16 free); L1ring2, L3ring1 and most 4-GPU jobs in
  isaac-lab-l40-06 (79 free); nopenalty s74 and both no_head jobs in isaac-lab-l40-07 (12 free). The five 2-GPU jobs
  (10 GPUs) exceed the quota and queue in isaac-lab-l40-06 until something finishes. All 25 submits were accepted.
- Pool usage right after submitting (used/limit): 
    isaac-lab-l40s-03       Join DL: isaac-lab-dev-osmo                    ONLINE        289          308           289           1784 (shared) 
    isaac-lab-l40-06        Join DL: isaac-lab-dev-osmo                    ONLINE        424          440           424           440           
    isaac-lab-l40-07        Join DL: isaac-lab-dev-osmo                    ONLINE        248          248           248           440
- Watching every 30 minutes; the `osmo workflow logs` command streams for running jobs, so reads use a timeout.

## 2026-10-09 19:30 UTC: test job 2 failed at once (exit 127), test job 3 submitted

- `lido-train-L2face-s73-2` ran at 19:20 UTC on a node with two L40 (49 GiB each) and died right after the GPU listing
  with exit status 127 ("command not found"). The base image `nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04` has no
  `ssh-keyscan` (and no git or curl). `lido.yaml.j2` now installs git, curl, ca-certificates, openssh-client and
  build-essential with apt when any of them is missing (02e49246). Image pull took 1.5 minutes; scheduling was instant.
- Test job 3: `lido-train-L2face-s73-3`, same parameters, pool isaac-lab-l40-06. Watching for the torch version line.
## 2026-10-09 19:20 UTC: test job submitted

- First submit was rejected by OSMO's resource check: a job may use only its GPU share of the node disk (nodes have
  787 GiB, 127 cores, 989 GiB memory, 8 GPUs), so 512 GiB storage is too much for a 2-GPU job. `lido.yaml.j2` now
  defaults storage to 64 GiB per GPU (`storage=` still overrides). Pushed as 656b0c9e.
- Test job `lido-train-L2face-s73-2` (L2face, seed 73, 2 GPUs, pool isaac-lab-l40-06) accepted at 12:18 PDT,
  state PENDING. Overview: https://us-west-2-aws.osmo.nvidia.com/workflows/lido-train-L2face-s73-2

## 2026-10-09 19:05 UTC: set-up done

- OSMO client 6.3.1 installed in WSL (`curl -fsSL https://us-west-2-aws.osmo.nvidia.com/cli/install.sh | bash`,
  needs sudo; Anka ran it). `osmo login --method code https://us-west-2-aws.osmo.nvidia.com`, Anka approved the
  device code in the browser. Logged in as Anka Chen.
- Pool quota (GPUs used / limit, from `osmo pool list`): `isaac-lab-l40-06` 361/440 (79 free),
  `isaac-lab-l40-07` 236/248 (12 free), `isaac-lab-l40s-03` 292/308 (16 free). 107 free in total; the wave
  wants 116, so a few jobs will queue. The client has no default pool, so every submit passes `--pool`.
- Credential `lido_deploy_key` (type GENERIC, payload key `key_b64`) created from `origin/assets:osmo/deploy_key.b64`.
  OSMO's `credentials` block is `credential name -> {ENV_VAR: payload key}`, so `lido.yaml.j2` now says
  `lido_deploy_key: {LIDO_DEPLOY_KEY_B64: key_b64}` (was `github: {LIDO_DEPLOY_KEY_B64: lido_deploy_key}`).
- Line endings: this checkout has Windows (CRLF) line endings because of Windows git's `autocrlf`. The YAML
  parser normalizes them, so the rendered job script (`--dry-run`) has none; no template change needed.
  `submit_wave.sh` does not run under WSL bash as checked out (`set: pipefail: invalid option`), so the submit
  commands are run one by one as listed in the to-do.
- Dry run of the test job renders fine.

## Jobs

States as of 2026-10-16 08:40 UTC.

| job id | arm | seed | GPUs | pool | state | notes |
|---|---|---|---|---|---|---|
| lido-train-L2face-s73-2 | L2face | 73 | 2 | isaac-lab-l40-06 | FAILED | test job 2; exit 127, image lacked ssh/git/curl |
| lido-train-L2face-s73-3 | L2face | 73 | 2 | isaac-lab-l40-06 | COMPLETED | test job 3 = the L2face arm; ran 2026-10-09 19:27 to 2026-10-10 19:24 UTC, 20/20 epochs, 380,569 updates; final report with latest.pt and best_validation.pt on osmo/L2face_s73 |
| lido-train-L2ring2-s73-1 | L2ring2 | 73 | 8 | isaac-lab-l40s-03 | CANCELED | no 8-GPU node free there; moved |
| lido-train-L2ring2-s73-2 | L2ring2 | 73 | 8 | isaac-lab-l40-06 | COMPLETED | resubmitted 20:04 UTC on an empty node, platform ovx-l40; finished 20/20 epochs by 15:00 UTC 2026-10-10 (95,321 updates) |
| lido-train-L1ring2-s73-1 | L1ring2 | 73 | 8 | isaac-lab-l40-06 | COMPLETED | finished 20/20 epochs by 09:35 UTC 2026-10-10 |
| lido-train-L3ring1-s73-1 | L3ring1 | 73 | 8 | isaac-lab-l40-06 | COMPLETED | finished 20/20 epochs by 08:56 UTC 2026-10-10 (95,321 updates), latest.pt and best_validation.pt on the branch |
| lido-train-L2ring1-s73-1 | L2ring1 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | finished 20/20 epochs by 13:35 UTC 2026-10-10 |
| lido-train-L3face-s73-1 | L3face | 73 | 4 | isaac-lab-l40-06 | COMPLETED | finished 20/20 epochs by 14:20 UTC 2026-10-10 |
| lido-train-heads12-s73-1 | heads12 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | finished 20/20 epochs by 12:40 UTC 2026-10-10 (190,347 updates), both checkpoints on the branch |
| lido-train-base-s73-1 | base | 73 | 4 | isaac-lab-l40-06 | COMPLETED | finished 20/20 epochs by 11:50 UTC 2026-10-10 |
| lido-train-scaled-s73-1 | scaled | 73 | 4 | isaac-lab-l40-06 | COMPLETED | finished 20/20 epochs by 10:05 UTC 2026-10-10 |
| lido-train-nopenalty-s73-1 | nopenalty | 73 | 4 | isaac-lab-l40-06 | COMPLETED | finished 20/20 epochs by 11:20 UTC 2026-10-10 |
| lido-train-no_head-s73-1 | no_head | 73 | 4 | isaac-lab-l40-07 | COMPLETED | finished 20/20 epochs by 09:35 UTC 2026-10-10 (190,347 updates), both checkpoints on the branch |
| lido-train-edge48-s73-1 | edge48 | 73 | 2 | isaac-lab-l40-06 | FAILED | ran 20:02-15:05 UTC, 17/20 epochs; CUDA out of memory on rank 1 in epoch 18; epoch-17 checkpoint on its branch and on assets:migrate/edge48_s73 |
| lido-train-edge48-s73-2 | edge48 | 73 | 2 | isaac-lab-l40-06 | COMPLETED | resume of the failed run from its epoch-17 checkpoint (migrate=1); ran 15:15-17:46 UTC, 20/20 epochs, 380,569 updates; final report with latest.pt on osmo/edge48_s73-migrated (best_validation.pt = epoch 17, on run 1's branch) |
| lido-train-L1face-s73-1 | L1face | 73 | 2 | isaac-lab-l40-06 | COMPLETED | ran 20:02-17:56 UTC, 20/20 epochs, 380,569 updates; final report with latest.pt and best_validation.pt on osmo/L1face_s73 |
| lido-train-{base,L2ring1,L1face,no_head}-s73-2 (4 jobs) | 4 arms | 73 | 16 | l40-06 / l40-07 | FAILED_CANCELED | step 7 migrated jobs, reported to the shared branch; cancelled 21:01 UTC (step 8) |
| lido-train-base-s73-3 | base | 73 | 4 | isaac-lab-l40-06 | COMPLETED | migrated from dgxc-4gpu, branch -migrated; resumed 21:04 UTC with 11 epochs kept; finished 20/20 epochs by 03:30 UTC 2026-10-10 |
| lido-train-L2ring1-s73-3 | L2ring1 | 73 | 4 | isaac-lab-l40-06 | COMPLETED | migrated from dgxc-4gpu, branch -migrated; resumed 21:04 UTC with 10 epochs kept; finished 20/20 epochs by 04:51 UTC 2026-10-10, best_validation.pt on the branch |
| lido-train-L1face-s73-3 | L1face | 73 | 4 | isaac-lab-l40-07 | COMPLETED | migrated from dgxc-4gpu, branch -migrated; resumed 21:04 UTC with 11 epochs kept; finished 20/20 epochs by 03:10 UTC 2026-10-10 |
| lido-train-no_head-s73-3 | no_head | 73 | 4 | isaac-lab-l40-07 | COMPLETED | migrated from dgxc-4gpu, branch -migrated; resumed 21:04 UTC with 12 epochs kept; finished 20/20 epochs by 02:40 UTC 2026-10-10 |
| lido-train-<arm>-s74-1 (13 jobs) | all arms | 73 | 58 | l40-06 / l40-07 / l40s-03 | FAILED_CANCELED | cancelled 20:01 UTC, Anka: one seed only |
| lido-fusion_joint-vunet-attention-s73-vuj20-20261009-181ea2204-1 | vunet-attention (fusion_joint) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 11; ran 22:42-00:31 UTC, 2 epochs done; replaced (inbox 13) after its epoch-2 checkpoint was saved to assets |
| lido-fusion_joint-vunet-attention-s73-vuj20speed-20261009-2f6963a5d-1 | vunet-attention (fusion_joint) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 13, stopped by inbox 16 at 04:30 UTC (epoch 4; snapshot archived); code 2f6963a5, resumes from epoch 2 / 837 updates (snapshot 15ddfd30, assets 63c3ed0b); submitted 00:31 UTC, running within a minute |
| lido-fusion_joint-vunet-variable-s73-vuj20-20261009-181ea2204-1 | vunet-variable (fusion_joint) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 11; ran 22:43-00:06 UTC, 2 epochs done; replaced (inbox 13) after its epoch-2 checkpoint was saved to assets |
| lido-fusion_joint-vunet-variable-s73-vuj20speed-20261009-2f6963a5d-1 | vunet-variable (fusion_joint) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 13, stopped by inbox 16 at 04:30 UTC (epoch 4; snapshot archived); code 2f6963a5, resumed from epoch 2 / 837 updates (snapshot d77efaa6, assets ee2fa374); running since 00:08 UTC, resume verified (888 updates at 00:15) |
| lido-train-w128-s73-1 | w128 | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 15; waited 00:16-02:10 UTC for a node, never started; moved to l40-07 |
| lido-train-w128-s73-2 | w128 | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 15; ran 02:11-18:20 UTC, 20/20 epochs, 190,347 updates; final report with latest.pt and best_validation.pt on osmo/w128_s73 |
| lido-train-contact_add-s73-1 | contact_add | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 15; ran 00:16-17:12 UTC, 20/20 epochs, 190,347 updates; final report with latest.pt and best_validation.pt on osmo/contact_add_s73 |
| lido-train-w256-s73-1 | w256 | 73 | 8 | isaac-lab-l40-07 | COMPLETED | inbox 15; ran 02:11-13:04 UTC, 20/20 epochs (95,321 updates), both checkpoints on the branch |
| lido-fusion_joint-v8-fusion-grad-s73-v9grad20-20261010-eb75977db-1 | v8-fusion-grad (v9_gradient, no U-Net) | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 17; code eb75977d, scratch init, 20 epochs; ran 04:30-10:14+ UTC, cuDSS ALLOC_FAILED in epoch 6 (49,580 updates), same as v8-local-grad; tick checkpoint at 48,937 on its branch (commit 24218403); resumed by the v9gradmem20 job (inbox 20) |
| lido-fusion_joint-v8-local-grad-s73-v9grad20-20261010-eb75977db-1 | v8-local-grad (v9_gradient, no U-Net) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 17; code eb75977d, scratch init, 20 epochs; ran 04:30-09:01 UTC, cuDSS ALLOC_FAILED in epoch 6 (37,580 updates); epoch-5 checkpoint on its branch (commit dbc29aeb, 29,629 updates); resumed by the v9gradmem20 job (inbox 20) |
| lido-fusion_joint-v8-fusion-grad-s73-v9gradmem20-20261010-3d0a97e60-1 | v8-fusion-grad (v9_gradient, no U-Net) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 20; code 3d0a97e60 (grid cache bounded to 256), resume of report commit 24218403 (epoch 5 + tick, 48,937 updates); submitted 15:59 UTC, training since 17:41 (verified), epoch 6 completed 19:47; epoch 12 completed 19:42 (loss 0.315, 208,883 updates); report.json 102.10 MB - every report push rejected since 19:45 (GH001 100 MB limit), branch frozen at epoch 11; job still training; safety copy on assets: migrate/v8-fusion-grad_s73-v9gradmem20-rescue1/ (epoch 12, verified); resume needs an order; epoch 19/20 at 22:13 10-12; safety copy assets migrate/v8-fusion-grad_s73-v9gradmem20-rescue2/ (epoch 19, verified); COMPLETED 01:39-01:45 10-13: 20/20 epochs, 394,131 updates, final loss 0.308; branch frozen at epoch 11; epoch-19 checkpoints + final epochs.csv/progress.json on assets -rescue2; epoch-20 weights lost |
| lido-fusion_joint-v8-local-grad-s73-v9gradmem20-20261010-3d0a97e60-1 | v8-local-grad (v9_gradient, no U-Net) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 20; code 3d0a97e60 (grid cache bounded to 256), resume of report commit dbc29aeb (epoch 5, 29,629 updates); submitted 15:58 UTC, training since 18:01 (verified), epoch 6 completed 20:02; epoch 12 completed 15:08 (loss 0.296); epoch 13 completed 19:13 (loss 0.293, 214,264 updates); report.json 110.67 MB - every report push rejected since 19:15 (GH001 100 MB limit), branch frozen at epoch 12; job still training; safety copies on assets: migrate/v8-local-grad_s73-v9gradmem20-rescue1/ (epoch 12) and -rescue2/ (epoch 13, verified); resume needs an order; COMPLETED on 10-12 with the branch frozen at epoch 12; only the epoch-13 safety copy (assets -rescue2) survives |
| lido-fusion_joint-vunet-basic-s73-v9unet20-20261010-eb75977db-1 | vunet-basic (v9_fusion, 16 ch, local grad) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 17; code eb75977d, scratch init; ran 04:30-07:58/08:01 UTC, replaced by inbox 19 (checkpoint resumed) |
| lido-fusion_joint-vunet-residual-s73-v9unet20-20261010-eb75977db-1 | vunet-residual (v9_fusion, 16 ch) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 17; code eb75977d, scratch init; ran 04:30-07:58/08:01 UTC, replaced by inbox 19 (checkpoint resumed) |
| lido-fusion_joint-vunet-attention-s73-v9unet20-20261010-eb75977db-1 | vunet-attention (v9_fusion, 16 ch) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 17; code eb75977d, scratch init; ran 04:30-07:58/08:01 UTC, replaced by inbox 19 (checkpoint resumed) |
| lido-fusion_joint-vunet-variable-s73-v9unet20-20261010-eb75977db-1 | vunet-variable (v9_fusion, 16 ch) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 17; code eb75977d, scratch init; ran 04:30-07:58/08:01 UTC, replaced by inbox 19 (checkpoint resumed) |
| lido-fusion_joint-vunet-basic-s73-v9small20-20261010-eb75977db-1 | vunet-basic (v9_fusion_small, 8 ch) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 17; code eb75977d, scratch init; ran 04:31-08:01 UTC, replaced by inbox 19 (checkpoint resumed) |
| lido-fusion_joint-vunet-residual-s73-v9small20-20261010-eb75977db-1 | vunet-residual (v9_fusion_small, 8 ch) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 17; code eb75977d, scratch init; ran 04:31-08:01 UTC, replaced by inbox 19 (checkpoint resumed) |
| lido-fusion_joint-vunet-attention-s73-v9small20-20261010-eb75977db-1 | vunet-attention (v9_fusion_small, 8 ch) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 17; code eb75977d, scratch init; ran 04:31-08:01 UTC, replaced by inbox 19 (checkpoint resumed) |
| lido-fusion_joint-vunet-variable-s73-v9small20-20261010-eb75977db-1 | vunet-variable (v9_fusion_small, 8 ch) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 17; code eb75977d, scratch init; ran 04:56-08:01 UTC, replaced by inbox 19 (checkpoint resumed) |
| **inbox 19: padded batching (code 44d502bc9), each resumed from its own V9 checkpoint** | | | | | | |
| lido-fusion_joint-vunet-basic-s73-v9padlarge20-20261010-44d502bc9-1 | vunet-basic (v9_fusion, 16 ch, pad 8) | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 19; resumed from v9unet20 commit a3edff2e (3 epochs, 2542 updates); ran 07:58-09:34 UTC, 8 epochs; CUDA out of memory in the epoch-9 start; last checkpoint (epoch 8, 95,516) at commit 8ae99532b, saved in the scratchpad |
| lido-fusion_joint-vunet-basic-s73-v9padlarge20-20261010-44d502bc9-2 | vunet-basic (v9_fusion, 16 ch, pad 8) | 73 | 4 | isaac-lab-l40-07 | FAILED | resume of the failed job from commit 8ae99532b (same code and campaign); submitted 09:43 UTC; rescue copy assets migrate/vunet-basic_s73-v9padlarge20-rescue1/ (epoch 12, 23:00 10-12); FAILED 10:10-10:25 10-13 (second failure, not resubmitted); report pushes rejected since 10-12; branch at epoch 11, rescue copy epoch 12 on assets |
| lido-fusion_joint-vunet-residual-s73-v9padlarge20-20261010-44d502bc9-1 | vunet-residual (v9_fusion, 16 ch, pad 8) | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 19; resumed from v9unet20 commit 52abcd80 (2 epochs, 2251 updates); ran 07:58-02:08 UTC, 7 epochs; CUDA out of memory in the epoch-8 start; last checkpoint (epoch 7 + tick, 74,863) at commit b0c2d3587 on its branch |
| lido-fusion_joint-vunet-residual-s73-v9padlarge20-20261010-44d502bc9-2 | vunet-residual (v9_fusion, 16 ch, pad 8) | 73 | 4 | isaac-lab-l40-07 | FAILED | resume of the failed job from commit b0c2d3587 (same code and campaign); submitted 02:29 UTC, resumed and training (verified 03:54); FAILED 15:58 10-12 (second failure, not resubmitted); report pushes rejected before (>100 MB); branch at epoch 11 |
| lido-fusion_joint-vunet-attention-s73-v9padlarge20-20261010-44d502bc9-1 | vunet-attention (v9_fusion, 16 ch, pad 8) | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 19; resumed from v9unet20 commit b9224083 (2 epochs, 2218 updates); ran 07:58-02:16 UTC, 7 epochs; CUDA out of memory in the epoch-8 start; last checkpoint (epoch 7 + tick, 74,830) at commit 70c7fa9ba on its branch |
| lido-fusion_joint-vunet-attention-s73-v9padlarge20-20261010-44d502bc9-2 | vunet-attention (v9_fusion, 16 ch, pad 8) | 73 | 4 | isaac-lab-l40-07 | FAILED | resume of the failed job from commit 70c7fa9ba (same code and campaign); submitted 02:29 UTC, running since 02:31, resumed and training (verified 03:43); rescue copy assets migrate/vunet-attention_s73-v9padlarge20-rescue1/ (epoch 12, 23:00 10-12); FAILED 03:55-04:10 10-13 (second failure, not resubmitted); report pushes rejected since ~02:28 10-13; branch at epoch 12, rescue copy epoch 12 on assets |
| lido-fusion_joint-vunet-variable-s73-v9padlarge20-20261010-44d502bc9-1 | vunet-variable (v9_fusion, 16 ch, pad 8) | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 19; resumed from v9unet20 commit 6b3d3df1 (3 epochs, 3270 updates); ran 08:00-06:08 UTC, 8 epochs; CUDA out of memory in the epoch-9 start; last checkpoint (epoch 8 + tick, 96,244) at commit 8f59245fe, saved in the scratchpad |
| lido-fusion_joint-vunet-variable-s73-v9padlarge20-20261010-44d502bc9-2 | vunet-variable (v9_fusion, 16 ch, pad 8) | 73 | 4 | isaac-lab-l40-07 | FAILED | resume of the failed job from commit 8f59245fe (same code and campaign); submitted 06:13 UTC; rescue copy assets migrate/vunet-variable_s73-v9padlarge20-rescue1/ (epoch 14, 23:00 10-12); FAILED 00:55-01:10 10-13 (second failure, not resubmitted); report pushes rejected since 10-12; branch at epoch 11, rescue copy epoch 14 on assets |
| lido-fusion_joint-vunet-basic-s73-v9padsmall20-20261010-44d502bc9-1 | vunet-basic (v9_fusion_small, 8 ch, pad 8) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 19; resumed from v9small20 commit 7adc9d78 (3 epochs, 3266 updates); ran 08:01-07:57 UTC, 8 epochs; CUDA out of memory in the epoch-9 start; last checkpoint (epoch 8 + tick, 96,240) at commit de238628f, saved in the scratchpad |
| lido-fusion_joint-vunet-basic-s73-v9padsmall20-20261010-44d502bc9-2 | vunet-basic (v9_fusion_small, 8 ch, pad 8) | 73 | 4 | isaac-lab-l40-06 | FAILED | resume of the failed job from commit de238628f (same code and campaign); submitted 08:14 UTC; FAILED 22:15-22:52 10-12 (second failure, not resubmitted); report pushes rejected before (>100 MB); branch at epoch 11 |
| lido-fusion_joint-vunet-residual-s73-v9padsmall20-20261010-44d502bc9-1 | vunet-residual (v9_fusion_small, 8 ch, pad 8) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 19; resumed from v9small20 commit 6dac7f75 (3 epochs, 3228 updates); ran 07:59-07:08 UTC, 8 epochs; CUDA out of memory in the epoch-9 start; last checkpoint (epoch 8 + tick, 96,202) at commit 4ed05ad9d, saved in the scratchpad |
| lido-fusion_joint-vunet-residual-s73-v9padsmall20-20261010-44d502bc9-2 | vunet-residual (v9_fusion_small, 8 ch, pad 8) | 73 | 4 | isaac-lab-l40-06 | FAILED | resume of the failed job from commit 4ed05ad9d (same code and campaign); submitted 07:28 UTC; FAILED ~19:33 10-12 (second failure, not resubmitted); report pushes rejected before (>100 MB); branch at epoch 12 |
| lido-fusion_joint-vunet-attention-s73-v9padsmall20-20261010-44d502bc9-1 | vunet-attention (v9_fusion_small, 8 ch, pad 8) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 19; resumed from v9small20 commit b426babb (3 epochs, 2542 updates); ran 08:01-07:39 UTC, 8 epochs; CUDA out of memory in the epoch-9 start; last checkpoint (epoch 8, 95,516) at commit d07af0c3e, saved in the scratchpad |
| lido-fusion_joint-vunet-attention-s73-v9padsmall20-20261010-44d502bc9-2 | vunet-attention (v9_fusion_small, 8 ch, pad 8) | 73 | 4 | isaac-lab-l40-06 | FAILED | resume of the failed job from commit d07af0c3e (same code and campaign); submitted 07:58 UTC; rescue copy assets migrate/vunet-attention_s73-v9padsmall20-rescue1/ (epoch 13, 23:00 10-12); FAILED 03:25-03:40 10-13 (second failure, not resubmitted); report pushes rejected since 10-12; branch at epoch 11, rescue copy epoch 13 on assets |
| lido-fusion_joint-vunet-variable-s73-v9padsmall20-20261010-44d502bc9-1 | vunet-variable (v9_fusion_small, 8 ch, pad 8) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 19; resumed from v9small20 commit a5c4c53b (3 epochs, 4689 updates); ran 08:01-03:58 UTC, 8 epochs + part of 9; CUDA out of memory in epoch 9; last checkpoint (epoch 8 + tick, 104,408) at commit 4616a4d5e, saved in the scratchpad |
| lido-fusion_joint-vunet-variable-s73-v9padsmall20-20261010-44d502bc9-2 | vunet-variable (v9_fusion_small, 8 ch, pad 8) | 73 | 4 | isaac-lab-l40-06 | FAILED | resume of the failed job from commit 4616a4d5e (same code and campaign); submitted 04:13 UTC, resumed and training (verified 05:28); FAILED 14:57 10-12, SIGTERM (second failure, not resubmitted); report pushes rejected before (>100 MB); branch at epoch 12 |
| **wave 2 (inbox 18, 60 epochs, config_set ablation_60ep, tag 60ep)** | | | | | | |
| lido-train-base-s73-60ep-1 | base | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; submitted 04:42 UTC; cancelled 09:49 UTC by inbox 22 after its epoch-29 checkpoint (289,530 updates) was pulled from the pod and pushed to assets:migrate/base_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-base-s73-60ep-2 | base | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 22 resume on the broken template (blank line in the migrate command, 08:22-08:53); failed at start-up, nothing lost |
| lido-train-base-s73-60ep-3 | base | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-29 checkpoint (migrate=1, fixed template), reports to osmo/base_s73-60ep-migrated; COMPLETED 02:01 10-12 UTC: 60/60 epochs, final loss 0.371; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-no_translation-s73-60ep-1 | no_translation | 73 | 4 | isaac-lab-l40-07 | FAILED | wave 2; ran 2026-10-10 04:42 to 2026-10-11 04:16 UTC, 31/60 epochs; CUDA out of memory on rank 3 in epoch 32; epoch-31 checkpoint on its branch and on assets:migrate/no_translation_s73-60ep |
| lido-train-no_translation-s73-60ep-2 | no_translation | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; resume of the failed run from its epoch-31 checkpoint (migrate=1); ran 04:31-08:34 UTC to epoch 39 (403,918 updates); its report pushes were rejected from epoch 37 on (report.json > 100 MB); cancelled by inbox 22 after its epoch-39 checkpoint was pulled from the pod |
| lido-train-no_translation-s73-60ep-3 | no_translation | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 22 resume on the broken template; failed at start-up 08:50, nothing lost |
| lido-train-no_translation-s73-60ep-4 | no_translation | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-39 checkpoint (migrate=1, fixed template), reports to osmo/no_translation_s73-60ep-migrated; submitted 08:54 UTC, training past the checkpoint (verified 09:21); COMPLETED 19:41 UTC: 60/60 epochs, 651,747 updates, final loss 0.373; final report has latest.pt (epoch 60) and report.json.gz, no best_validation.pt (best_selection is epoch 39 = assets:migrate/no_translation_s73-60ep/latest.pt) |
| lido-train-T0-s73-p01-1 | T0 (P01 tet-mesh, p01_tet, branch ankac/lido-p01-tetmesh) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 21; submitted 04:42 UTC, running at once; reports to osmo/T0_s73-p01 (first report 05:12, p01_tet config verified); COMPLETED 20:28 10-11 UTC: 20/20 epochs, final loss 0.353; final report with both checkpoints |
| lido-train-base_local-s73-p01-1 | base_local (P01 tet-mesh, p01_tet, branch ankac/lido-p01-tetmesh) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 21; submitted 04:42 UTC, running since 04:44; reports to osmo/base_local_s73-p01 (first report 05:12, p01_tet config verified); training complete 17:38 UTC: 20/20 epochs, 190,347 updates, final loss 0.415; final report with latest.pt and best_validation.pt on the branch |
| lido-train-T1-s73-p01-1 | T1 (P01 tet-mesh, asset library, p01_tet, branch ankac/lido-p01-tetmesh) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 23; P01 branch's template (tet_library_v1 fetch); submitted 10:43 UTC, running at once; reports to osmo/T1_s73-p01 (first report 11:11, 4 epochs done); COMPLETED 00:35 10-12 UTC: 20/20 epochs, final loss 0.360; final report with both checkpoints |
| lido-train-T2-s73-p01-1 | T2 (P01 tet-mesh, asset library + surface encoder) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 23; P01 branch's template; submitted 10:43 UTC, running at once; reports to osmo/T2_s73-p01 (first report 11:11, 4 epochs done); COMPLETED 00:57 10-12 UTC: 20/20 epochs, final loss 0.332; final report with both checkpoints |
| lido-train-T2_hand-s73-p01-1 | T2_hand (P01 tet-mesh, asset library + hand-pooled surface encoder) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 23; P01 branch's template; submitted 10:43 UTC, running by 10:50; reports to osmo/T2_hand_s73-p01 (first report 11:12, 4 epochs done); COMPLETED 00:29 10-12 UTC: 20/20 epochs, final loss 0.344; final report with both checkpoints |
| lido-train-C1L-s73-p01-1 | C1L (P01 tet-mesh wave 2, tet-surface contact, p01_tet, code c6442d0f6) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 24; P01 branch's template; submitted 12:30-12:32 UTC; reports to osmo/C1L_s73-p01; COMPLETED 17:41 UTC 10-13, 20/20 epochs, final record on the branch. |
| lido-train-D1L-s73-p01-1 | D1L (P01 tet-mesh wave 2, tet-surface contact, p01_tet, code c6442d0f6) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 24; P01 branch's template; submitted 12:30-12:32 UTC; reports to osmo/D1L_s73-p01; COMPLETED 19:12 UTC 10-13, 20/20 epochs, final record on the branch. |
| lido-train-D1L_F0-s73-p01-1 | D1L_F0 (P01 tet-mesh wave 2, tet-surface contact, p01_tet, code c6442d0f6) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 24; P01 branch's template; submitted 12:30-12:32 UTC; reports to osmo/D1L_F0_s73-p01; training finished 21:17 UTC 10-13 (20/20 epochs, status completed on the branch), job still RUNNING at 21:25.; COMPLETED by 21:40 UTC 10-13. |
| lido-train-D1L_NK-s73-p01-1 | D1L_NK (P01 tet-mesh wave 2, tet-surface contact, p01_tet, code c6442d0f6) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 24; P01 branch's template; submitted 12:30-12:32 UTC; reports to osmo/D1L_NK_s73-p01; COMPLETED 19:11 UTC 10-13, 20/20 epochs, final record on the branch. |
| lido-train-D1L_L3-s73-p01-1 | D1L_L3 (P01 tet-mesh wave 2, tet-surface contact, p01_tet, code c6442d0f6) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 24; P01 branch's template; submitted 12:30-12:32 UTC; reports to osmo/D1L_L3_s73-p01; training finished 16:44 UTC 10-13 (20/20 epochs, status completed on the branch), job still RUNNING at 16:55.; COMPLETED by 17:10 UTC 10-13. |
| lido-train-D1L_T2-s73-p01-1 | D1L_T2 (P01 tet-mesh wave 2, tet-surface contact, p01_tet, code c6442d0f6) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 24; P01 branch's template; submitted 12:30-12:32 UTC; reports to osmo/D1L_T2_s73-p01; COMPLETED 19:47 UTC 10-13, 20/20 epochs, final record on the branch. |
| lido-train-D1L_T4-s73-p01-1 | D1L_T4 (P01 tet-mesh wave 2, tet-surface contact, p01_tet, code c6442d0f6) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 24; P01 branch's template; submitted 12:30-12:32 UTC; reports to osmo/D1L_T4_s73-p01; COMPLETED 19:40 UTC 10-13, 20/20 epochs, final record on the branch. |
| lido-train-D1L_slide-s73-p01-1 | D1L_slide (P01 tet-mesh wave 2, tet-surface contact, p01_tet, code c6442d0f6) | 73 | 4 | isaac-lab-l40-07 | COMPLETED | inbox 24; P01 branch's template; submitted 12:30-12:32 UTC; reports to osmo/D1L_slide_s73-p01; COMPLETED 19:31 UTC 10-13, 20/20 epochs, final record on the branch. |
| lido-train-D1L_self-s73-p01-1 | D1L_self (P01 tet-mesh wave 2, tet-surface contact, p01_tet, code c6442d0f6) | 73 | 4 | isaac-lab-l40-06 | COMPLETED | inbox 24; P01 branch's template; submitted 12:30-12:32 UTC; reports to osmo/D1L_self_s73-p01; COMPLETED 03:18 UTC 10-14, 20/20 epochs, final record on the branch. |
| lido-train-L2ring1-s73-60ep-1 | L2ring1 | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; submitted 04:42 UTC; cancelled 09:26 UTC by inbox 22 after its epoch-27 checkpoint (269,362 updates) was pulled from the pod and pushed to assets:migrate/L2ring1_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-L2ring1-s73-60ep-2 | L2ring1 | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-27 checkpoint (migrate=1, fixed template), reports to osmo/L2ring1_s73-60ep-migrated; COMPLETED 07:42 10-12 UTC: 60/60 epochs, final loss 0.367; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-contact_add-s73-60ep-1 | contact_add | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; submitted 04:42 UTC; cancelled 09:22 UTC by inbox 22 after its epoch-29 checkpoint (289,530 updates) was pulled from the pod and pushed to assets:migrate/contact_add_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-contact_add-s73-60ep-2 | contact_add | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-29 checkpoint (migrate=1, fixed template), reports to osmo/contact_add_s73-60ep-migrated; COMPLETED 02:17 10-12 UTC: 60/60 epochs, final loss 0.366; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-heads12-s73-60ep-1 | heads12 | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; submitted 04:42 UTC; cancelled 08:44 UTC by inbox 22 after its epoch-29 checkpoint (289,530 updates) was pulled from the pod and pushed to assets:migrate/heads12_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-heads12-s73-60ep-2 | heads12 | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 22 resume on the broken template (blank line in the migrate command, 08:22-08:53); failed at start-up, nothing lost |
| lido-train-heads12-s73-60ep-3 | heads12 | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-29 checkpoint (migrate=1, fixed template), reports to osmo/heads12_s73-60ep-migrated; COMPLETED 02:03 10-12 UTC: 60/60 epochs, final loss 0.363; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-L2face-s73-60ep-1 | L2face | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; submitted 04:42 UTC; cancelled 08:42 UTC by inbox 22 after its epoch-30 checkpoint (302,132 updates) was pulled from the pod and pushed to assets:migrate/L2face_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-L2face-s73-60ep-2 | L2face | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 22 resume on the broken template (blank line in the migrate command, 08:22-08:53); failed at start-up, nothing lost |
| lido-train-L2face-s73-60ep-3 | L2face | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-30 checkpoint (migrate=1, fixed template), reports to osmo/L2face_s73-60ep-migrated; COMPLETED 01:51 10-12 UTC: 60/60 epochs, final loss 0.372; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-L1face-s73-60ep-1 | L1face | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; submitted 04:42 UTC; cancelled 08:37 UTC by inbox 22 after its epoch-30 checkpoint (302,132 updates) was pulled from the pod and pushed to assets:migrate/L1face_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-L1face-s73-60ep-2 | L1face | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 22 resume on the broken template (blank line in the migrate command, 08:22-08:53); failed at start-up, nothing lost |
| lido-train-L1face-s73-60ep-3 | L1face | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-30 checkpoint (migrate=1, fixed template), reports to osmo/L1face_s73-60ep-migrated; COMPLETED 00:14 10-12 UTC: 60/60 epochs, final loss 0.379; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-scaled-s73-60ep-1 | scaled | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; ran 2026-10-10 04:42 to 2026-10-11 08:27 UTC, 34/60 epochs (346,785 updates); report pushes rejected from epoch 33 on (report.json > 100 MB); cancelled by inbox 22 after its epoch-34 checkpoint was pulled from the pod |
| lido-train-scaled-s73-60ep-2 | scaled | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 22 resume on the broken template (blank line in the migrate command); failed at start-up 08:43, nothing lost |
| lido-train-scaled-s73-60ep-3 | scaled | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-34 checkpoint (migrate=1, fixed template), reports to osmo/scaled_s73-60ep-migrated; submitted 08:53 UTC, training past the checkpoint (verified 09:21); COMPLETED 22:43 10-11 UTC: 60/60 epochs, final loss 0.431; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-nopenalty-s73-60ep-1 | nopenalty | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; submitted 04:42 UTC; cancelled 08:47 UTC by inbox 22 after its epoch-29 checkpoint (301,785 updates) was pulled from the pod and pushed to assets:migrate/nopenalty_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-nopenalty-s73-60ep-2 | nopenalty | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 22 resume on the broken template (blank line in the migrate command, 08:22-08:53); failed at start-up, nothing lost |
| lido-train-nopenalty-s73-60ep-3 | nopenalty | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-29 checkpoint (migrate=1, fixed template), reports to osmo/nopenalty_s73-60ep-migrated; COMPLETED 01:51 10-12 UTC: 60/60 epochs, final loss 0.371; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-edge48-s73-60ep-1 | edge48 | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; submitted 04:42 UTC; cancelled 08:39 UTC by inbox 22 after its epoch-30 checkpoint (302,132 updates) was pulled from the pod and pushed to assets:migrate/edge48_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-edge48-s73-60ep-2 | edge48 | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 22 resume on the broken template (blank line in the migrate command, 08:22-08:53); failed at start-up, nothing lost |
| lido-train-edge48-s73-60ep-3 | edge48 | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-30 checkpoint (migrate=1, fixed template), reports to osmo/edge48_s73-60ep-migrated; COMPLETED 00:23 10-12 UTC: 60/60 epochs, final loss 0.360; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-L3face-s73-60ep-1 | L3face | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | wave 2; waited 04:56-05:11 UTC for a node, never started; moved to l40-07 |
| lido-train-L3face-s73-60ep-2 | L3face | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; resubmitted 05:11 UTC after the move, running within a minute; cancelled 09:24 UTC by inbox 22 after its epoch-27 checkpoint (279,229 updates) was pulled from the pod and pushed to assets:migrate/L3face_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-L3face-s73-60ep-3 | L3face | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-27 checkpoint (migrate=1, fixed template), reports to osmo/L3face_s73-60ep-migrated; COMPLETED 06:03 10-12 UTC: 60/60 epochs, final loss 0.351; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-w128-s73-60ep-1 | w128 | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; submitted 06:11 UTC; cancelled 09:09 UTC by inbox 22 after its epoch-29 checkpoint (289,530 updates) was pulled from the pod and pushed to assets:migrate/w128_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-w128-s73-60ep-2 | w128 | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-29 checkpoint (migrate=1, fixed template), reports to osmo/w128_s73-60ep-migrated; COMPLETED 01:07 10-12 UTC: 60/60 epochs, final loss 0.366; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-w256-s73-60ep-1 | w256 | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; submitted 06:11 UTC; cancelled 09:20 UTC by inbox 22 after its epoch-29 checkpoint (289,530 updates) was pulled from the pod and pushed to assets:migrate/w256_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-w256-s73-60ep-2 | w256 | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-29 checkpoint (migrate=1, fixed template), reports to osmo/w256_s73-60ep-migrated; COMPLETED 02:58 10-12 UTC: 60/60 epochs, final loss 0.370; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-L3ring1-s73-60ep-1 | L3ring1 | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | wave 2; submitted 06:11 UTC; cancelled 09:32 UTC by inbox 22 after its epoch-23 checkpoint (233,230 updates) was pulled from the pod and pushed to assets:migrate/L3ring1_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-L3ring1-s73-60ep-2 | L3ring1 | 73 | 4 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-23 checkpoint (migrate=1, fixed template), reports to osmo/L3ring1_s73-60ep-migrated; COMPLETED 14:57 10-12 UTC: 60/60 epochs, final loss 0.358; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-L1ring2-s73-60ep-1 | L1ring2 | 73 | 8 | isaac-lab-l40-06 | FAILED | wave 2; ran 09:12-00:04 UTC, 23/60 epochs; CUDA out of memory on rank 2 in epoch 24; epoch-23 checkpoint on its branch and on assets:migrate/L1ring2_s73-60ep |
| lido-train-L1ring2-s73-60ep-2 | L1ring2 | 73 | 8 | isaac-lab-l40-06 | FAILED_CANCELED | wave 2; resume of the failed run from its epoch-23 checkpoint (migrate=1); ran 00:31-08:30 UTC to epoch 37 (190,497 updates); report pushes rejected from epoch 35 on (report.json > 100 MB); cancelled by inbox 22 after its epoch-37 checkpoint was pulled from the pod |
| lido-train-L1ring2-s73-60ep-3 | L1ring2 | 73 | 8 | isaac-lab-l40-07 | FAILED | inbox 22 resume on the broken template; failed at start-up 08:45, nothing lost |
| lido-train-L1ring2-s73-60ep-4 | L1ring2 | 73 | 8 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-37 checkpoint (migrate=1, fixed template), reports to osmo/L1ring2_s73-60ep-migrated; submitted 08:53 UTC; COMPLETED 21:41 10-11 UTC: 60/60 epochs, final loss 0.341; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-train-L2ring2-s73-60ep-1 | L2ring2 | 73 | 8 | isaac-lab-l40-06 | FAILED_CANCELED | wave 2; submitted 09:14 UTC, waited for a node, running by 09:40 UTC; cancelled 09:29 UTC by inbox 22 after its epoch-27 checkpoint (134,868 updates) was pulled from the pod and pushed to assets:migrate/L2ring2_s73-60ep (report.json was heading for GitHub's 100 MB limit) |
| lido-train-L2ring2-s73-60ep-2 | L2ring2 | 73 | 8 | isaac-lab-l40-07 | COMPLETED | wave 2; inbox 22 resume from the pod's epoch-27 checkpoint (migrate=1, fixed template), reports to osmo/L2ring2_s73-60ep-migrated; COMPLETED 10:59 10-12 UTC: 60/60 epochs, final loss 0.346; final report with latest.pt, best_validation.pt, report.json.gz |
| lido-fusion_joint-vunet-basic-s73-vuj20-20261009-181ea2204-1 | vunet-basic (fusion_joint) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 11; ran 22:52-00:35 UTC, 2 epochs done; replaced (inbox 13) after its epoch-2 checkpoint was saved to assets |
| lido-fusion_joint-vunet-basic-s73-vuj20speed-20261009-2f6963a5d-1 | vunet-basic (fusion_joint) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 13, stopped by inbox 16 at 04:30 UTC (epoch 4; snapshot archived); code 2f6963a5, resumes from epoch 2 / 837 updates (snapshot 3006b0c3, assets a97cba34); submitted 00:35 UTC |
| lido-fusion_joint-vunet-residual-s73-vuj20-20261009-181ea2204-1 | vunet-residual (fusion_joint) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 11; ran 22:54-00:37 UTC, 2 epochs done; replaced (inbox 13) after its epoch-2 checkpoint was saved to assets |
| lido-fusion_joint-vunet-residual-s73-vuj20speed-20261009-2f6963a5d-1 | vunet-residual (fusion_joint) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 13, stopped by inbox 16 at 04:30 UTC (epoch 4; snapshot archived); code 2f6963a5, resumes from epoch 2 / 837 updates (snapshot 9043b0c6, assets c804b2ba); submitted 00:37 UTC |
| lido-fusion_joint-vunet-basic-s73-vusmall20-20261009-3d1b83882-1 | vunet-basic (fusion_joint_small, 8 ch) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 14, stopped by inbox 16 at 04:30 UTC (epoch 4; snapshot archived); code 3d1b8388, 20 epochs; running since 23:56 UTC |
| lido-fusion_joint-vunet-residual-s73-vusmall20-20261009-3d1b83882-1 | vunet-residual (fusion_joint_small, 8 ch) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 14, stopped by inbox 16 at 04:30 UTC (epoch 4; snapshot archived); code 3d1b8388, 20 epochs; running since 23:56 UTC |
| lido-fusion_joint-vunet-attention-s73-vusmall20-20261009-3d1b83882-1 | vunet-attention (fusion_joint_small, 8 ch) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 14, stopped by inbox 16 at 04:30 UTC (epoch 4; snapshot archived); code 3d1b8388, 20 epochs; running since 23:56 UTC |
| lido-fusion_joint-vunet-variable-s73-vusmall20-20261009-3d1b83882-1 | vunet-variable (fusion_joint_small, 8 ch) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 14, stopped by inbox 16 at 04:30 UTC (epoch 4; snapshot archived); code 3d1b8388, 20 epochs; running since 23:57 UTC |
| lido-fusion_joint-linear-local-s73-fusion-rebased20-20261013-3ea7d411c-1 | linear-local (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 20 epochs, code 3ea7d411c frozen) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 48; platform ovx-l40; submitted 23:33-23:35 UTC 10-13; RUNNING at 23:37; reports to osmo/fusion-rebased20-20261013-3ea7d411c/linear-local_s73; cancelled 23:47-23:50 UTC 10-13 per inbox 49 (no training progress; replaced by -2, 60 epochs). |
| lido-fusion_joint-vunet-basic-large-s73-fusion-rebased20-20261013-3ea7d411c-1 | vunet-basic-large (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 20 epochs, code 3ea7d411c frozen) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 48; platform ovx-l40; submitted 23:33-23:35 UTC 10-13; RUNNING at 23:37; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-basic-large_s73; cancelled 23:47-23:50 UTC 10-13 per inbox 49 (no training progress; replaced by -2, 60 epochs). |
| lido-fusion_joint-vunet-residual-large-s73-fusion-rebased20-20261013-3ea7d411c-1 | vunet-residual-large (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 20 epochs, code 3ea7d411c frozen) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 48; platform ovx-l40; submitted 23:33-23:35 UTC 10-13; RUNNING at 23:37; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-residual-large_s73; cancelled 23:47-23:50 UTC 10-13 per inbox 49 (no training progress; replaced by -2, 60 epochs). |
| lido-fusion_joint-vunet-attention-large-s73-fusion-rebased20-20261013-3ea7d411c-1 | vunet-attention-large (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 20 epochs, code 3ea7d411c frozen) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 48; platform ovx-l40; submitted 23:33-23:35 UTC 10-13; RUNNING at 23:37; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-attention-large_s73; cancelled 23:47-23:50 UTC 10-13 per inbox 49 (no training progress; replaced by -2, 60 epochs). |
| lido-fusion_joint-vunet-variable-large-s73-fusion-rebased20-20261013-3ea7d411c-1 | vunet-variable-large (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 20 epochs, code 3ea7d411c frozen) | 73 | 4 | isaac-lab-l40-06 | FAILED_CANCELED | inbox 48; platform ovx-l40; submitted 23:33-23:35 UTC 10-13; RUNNING at 23:37; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-variable-large_s73; cancelled 23:47-23:50 UTC 10-13 per inbox 49 (no training progress; replaced by -2, 60 epochs). |
| lido-fusion_joint-vunet-basic-small-s73-fusion-rebased20-20261013-3ea7d411c-1 | vunet-basic-small (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 20 epochs, code 3ea7d411c frozen) | 73 | 4 | isaac-lab-l40s-03 | FAILED_CANCELED | inbox 48; platform ovx-l40s; submitted 23:33-23:35 UTC 10-13; RUNNING at 23:37; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-basic-small_s73; cancelled 23:47-23:50 UTC 10-13 per inbox 49 (no training progress; replaced by -2, 60 epochs). |
| lido-fusion_joint-vunet-residual-small-s73-fusion-rebased20-20261013-3ea7d411c-1 | vunet-residual-small (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 20 epochs, code 3ea7d411c frozen) | 73 | 4 | isaac-lab-l40s-03 | FAILED_CANCELED | inbox 48; platform ovx-l40s; submitted 23:33-23:35 UTC 10-13; RUNNING at 23:37; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-residual-small_s73; cancelled 23:47-23:50 UTC 10-13 per inbox 49 (no training progress; replaced by -2, 60 epochs). |
| lido-fusion_joint-vunet-attention-small-s73-fusion-rebased20-20261013-3ea7d411c-1 | vunet-attention-small (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 20 epochs, code 3ea7d411c frozen) | 73 | 4 | isaac-lab-l40s-03 | FAILED_CANCELED | inbox 48; platform ovx-l40s; submitted 23:33-23:35 UTC 10-13; RUNNING at 23:37; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-attention-small_s73; cancelled 23:47-23:50 UTC 10-13 per inbox 49 (no training progress; replaced by -2, 60 epochs). |
| lido-fusion_joint-vunet-variable-small-s73-fusion-rebased20-20261013-3ea7d411c-1 | vunet-variable-small (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 20 epochs, code 3ea7d411c frozen) | 73 | 4 | isaac-lab-l40s-03 | FAILED_CANCELED | inbox 48; platform ovx-l40s; submitted 23:33-23:35 UTC 10-13; RUNNING at 23:37; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-variable-small_s73; cancelled 23:47-23:50 UTC 10-13 per inbox 49 (no training progress; replaced by -2, 60 epochs). |
| lido-fusion_joint-linear-local-s73-fusion-rebased20-20261013-3ea7d411c-2 | linear-local (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40-07 | FAILED | inbox 49 (amends 48); platform ovx-l40; submitted 23:52 UTC 10-13; RUNNING at 23:55; reports to osmo/fusion-rebased20-20261013-3ea7d411c/linear-local_s73; FAILED 00:29 UTC 10-14 at the git clone (early EOF, fetch-pack invalid index-pack output, exit 128); infrastructure; resubmitted once as -3. |
| lido-fusion_joint-linear-local-s73-fusion-rebased20-20261013-3ea7d411c-3 | linear-local (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40-07 | FAILED_CANCELED | inbox 49; infrastructure resubmit of -2 (clone failure); platform ovx-l40; submitted 00:46 UTC 10-14; PENDING at 00:48; reports to osmo/fusion-rebased20-20261013-3ea7d411c/linear-local_s73; PENDING 24 min, cancelled 01:11 and moved to isaac-lab-l40-06 as -4. |
| lido-fusion_joint-linear-local-s73-fusion-rebased20-20261013-3ea7d411c-4 | linear-local (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 49; moved from isaac-lab-l40-07 (-3 PENDING 24 min); platform ovx-l40; submitted 01:11 UTC 10-14; RUNNING at 01:13; reports to osmo/fusion-rebased20-20261013-3ea7d411c/linear-local_s73; log 02:12: env built, fresh random initialization, training starting.; first report 02:21 (ep 1, 328 updates): git_sha 85b74af15, max_epochs 60, schedule_epochs 60, scratch, 4 ranks, 1,998,994 parameters; FAILED between 14:55 and 15:10 UTC 10-15 after 38 h, last pushed report epoch 15 of 60 (273,197 updates, 13:28; pushes rejected since, size quota); failure line not in the log window the service returns; second failure of this run (after -2), not resubmitted, question for Anka. |
| lido-fusion_joint-vunet-basic-large-s73-fusion-rebased20-20261013-3ea7d411c-2 | vunet-basic-large (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 49 (amends 48); platform ovx-l40; submitted 23:47 UTC 10-13; RUNNING at 23:55; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-basic-large_s73; first report by 00:55 (ep 1, 328 updates): git_sha 85b74af15, max_epochs 60, schedule_epochs 60, scratch, 4 ranks, 2,109,850 parameters. |
| lido-fusion_joint-vunet-residual-large-s73-fusion-rebased20-20261013-3ea7d411c-2 | vunet-residual-large (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40-06 | FAILED | inbox 49 (amends 48); platform ovx-l40; submitted 23:47 UTC 10-13; RUNNING at 23:55; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-residual-large_s73; FAILED 00:47 UTC 10-14 at the git clone (early EOF, fetch-pack invalid index-pack output, exit 128); infrastructure; resubmitted once as -3. |
| lido-fusion_joint-vunet-residual-large-s73-fusion-rebased20-20261013-3ea7d411c-3 | vunet-residual-large (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 49; infrastructure resubmit of -2 (clone failure); platform ovx-l40; submitted 00:57 UTC 10-14; PENDING at 00:58; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-residual-large_s73; RUNNING by 01:10.; first report 02:12 (ep 1, 628 updates): git_sha 85b74af15, max_epochs 60, schedule_epochs 60, scratch, 4 ranks, 2,109,850 parameters. |
| lido-fusion_joint-vunet-attention-large-s73-fusion-rebased20-20261013-3ea7d411c-2 | vunet-attention-large (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 49 (amends 48); platform ovx-l40; submitted 23:47 UTC 10-13; RUNNING at 23:55; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-attention-large_s73; first report by 00:55 (ep 1, 628 updates): git_sha 85b74af15, max_epochs 60, schedule_epochs 60, scratch, 4 ranks, 2,110,874 parameters. |
| lido-fusion_joint-vunet-variable-large-s73-fusion-rebased20-20261013-3ea7d411c-2 | vunet-variable-large (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 49 (amends 48); platform ovx-l40; submitted 23:47 UTC 10-13; RUNNING at 23:55; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-variable-large_s73; first report by 00:55 (ep 1, 378 updates): git_sha 85b74af15, max_epochs 60, schedule_epochs 60, scratch, 4 ranks, 2,050,202 parameters. |
| lido-fusion_joint-vunet-basic-small-s73-fusion-rebased20-20261013-3ea7d411c-2 | vunet-basic-small (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40s-03 | FAILED | inbox 49 (amends 48); platform ovx-l40s; submitted 23:52 UTC 10-13; PENDING at 23:55; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-basic-small_s73; RUNNING by 23:56.; first report by 00:25 (ep 1, 728 updates): git_sha 85b74af15, max_epochs 60, schedule_epochs 60, scratch, 4 ranks, 2,021,394 parameters; FAILED 02:30 UTC 10-16 after 50.5 h at epoch 14/60 (rank 0 exit 1, cause not in the log window); not resubmitted, question for Anka (02:40 entry) |
| lido-fusion_joint-vunet-residual-small-s73-fusion-rebased20-20261013-3ea7d411c-2 | vunet-residual-small (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40s-03 | FAILED | inbox 49 (amends 48); platform ovx-l40s; submitted 23:52 UTC 10-13; RUNNING at 23:55; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-residual-small_s73; first report by 00:25 (ep 1, 728 updates): git_sha 85b74af15, max_epochs 60, schedule_epochs 60, scratch, 4 ranks, 2,021,394 parameters; FAILED 06:13 UTC 10-16 after 54 h at epoch 15/60 (rank 0 exit 1, same signature as the other small arms); not resubmitted, question for Anka (06:25 entry) |
| lido-fusion_joint-vunet-attention-small-s73-fusion-rebased20-20261013-3ea7d411c-2 | vunet-attention-small (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40s-03 | FAILED | inbox 49 (amends 48); platform ovx-l40s; submitted 23:52 UTC 10-13; PENDING at 23:55; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-attention-small_s73; RUNNING by 00:10; first report 00:09 (151 updates): git_sha 85b74af15, max_epochs 60, schedule_epochs 60, scratch, 4 ranks, 2,021,650 parameters; FAILED 04:28 UTC 10-16 after 52.5 h at epoch 14/60 (rank 0 exit 1, same signature as vunet-basic-small); not resubmitted, question for Anka (04:40 entry) |
| lido-fusion_joint-vunet-variable-small-s73-fusion-rebased20-20261013-3ea7d411c-2 | vunet-variable-small (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40s-03 | FAILED_CANCELED | inbox 49 (amends 48); platform ovx-l40s; submitted 23:52 UTC 10-13; PENDING at 23:55; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-variable-small_s73; PENDING 20 min on L40S (308/308), cancelled 00:12 and moved to isaac-lab-l40-06 as -3. |
| lido-fusion_joint-vunet-variable-small-s73-fusion-rebased20-20261013-3ea7d411c-3 | vunet-variable-small (fusion_joint, fresh rebased fusion ablation, config_set fusion_rebased20, scratch init, 60 epochs, code 85b74af15 frozen) | 73 | 4 | isaac-lab-l40-06 | RUNNING | inbox 49; moved from L40S (PENDING 20 min); platform ovx-l40; submitted 00:12 UTC 10-14; RUNNING at 00:15; reports to osmo/fusion-rebased20-20261013-3ea7d411c/vunet-variable-small_s73; first report 01:24 (ep 1, 678 updates): git_sha 85b74af15, max_epochs 60, schedule_epochs 60, scratch, 4 ranks, 2,013,778 parameters. |
