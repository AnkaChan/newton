# Ablation plan, 2026-10-09

Owner: Anka. Coordinator: the agent on `ankac-dgxc-4gpu`. Workers: the agent on the Colossus GB300 box
(`pmgb300ws-0521`) and, from 2026-10-10, agents on the Colossus cluster (a few hundred L40 and H100 GPUs).

## Goal

Decide which of the candidate changes to the v8 network and training improve the solver, measured by the benchmark
(`docs/benchmark_design_20261008.md`) after training, and at what cost per update and per query. Every arm trains
under the same regime, seed, scenes and schedule as the baseline; only the arm's option differs.

## The arms

Configs: `experiments/lido/configs/ablation_24h/<arm>_s<seed>.json`, built from the 24-hour regime
(32k-cell scenes, 96 scenes per epoch, warm-up up to 300 steps, 20 epochs, cosine learning rate 1.4e-4 to 1e-6,
everything else as v8). One seed per arm, 73; seed 74 was removed by Anka on 2026-10-09 (see the decisions below).

| Arm | Option | Question | Cost per update vs base |
|---|---|---|---|
| `base` | the v8 network: 6 heads of 32, 1 layer, 27-cell window | the reference | 1.0 |
| `heads12` | 12 heads of 16 | does a finer head split help | 1.04 |
| `L1face` | 7-cell window | are the diagonal neighbours needed | about 0.6 |
| `L2face`, `L3face` | 2 or 3 layers, 7-cell window | depth instead of width | about 0.9, 1.2 |
| `L2ring1`, `L3ring1` | 2 or 3 layers, 27-cell window | does depth help at the current window | about 1.9, 2.8 |
| `L1ring2`, `L2ring2` | 125-cell window, 1 or 2 layers | does a wider window help | about 3.5, 7 (H100 or GB300 only) |
| `scaled` | translation head in the scaled mode | the fix for sliding resting bodies | 1.0 |
| `nopenalty` | energy-increase penalty weight 0 | is the penalty needed | 1.0 |
| `no_head` | no learned translation; the free bodies move by the implicit-contact Newton step on the centre of mass | does the learned head help at all | 0.95 |
| `edge48` | edge code width 48 instead of 96 | the cheap edge-cost test | about 0.75 |
| `w128` | width 128, 4 heads of 32 (957,520 parameters with the translation head; base 1,998,994) | does half the parameters lose accuracy | about 0.6 |
| `w256` | width 256, 8 heads of 32 (3,441,876 parameters) | does more capacity help | about 1.7 (8 GPUs) |
| `contact_add` | the pooled collision vector projected to the width and added to the node embedding (`contact_fusion` "add") instead of appended before the node encoder | is addition a better way in for the collision information | 1.0 |

The arms `w128`, `w256` and `contact_add` were added on 2026-10-09 23:50 UTC (Anka: sweep the parameter size, and test
adding the collision vector to the node value instead of appending it). The parameter counts are those of the full
configs, translation head included (`contact_add` has 1,999,186).

The cost factors come from the profile of 2026-10-08 (`docs/profile_20261008.md`): the edge chain is 43 % of an
update and scales with the edge count and the edge width; a layer adds about 90 % of an update.

Naming note: the arm without the learned head was first called `newton`; it is `no_head` from 2026-10-09 07:50 UTC on
(the running directory `generated/ablation_20261009/newton_s73` keeps its name). The Colossus GB300 is CPU-bound at
32k cells (one run there is 25 % slower than on an L40, the GPU mostly idle), so it runs several arms at once and
the GPU-heavy `ring2` arms; see `colossus_status.md` and inbox entry 3.

## Resources and assignment

| Machine | GPUs | Assignment |
|---|---|---|
| `ankac-dgxc-4gpu` (this VM) | 4 L40 | GPUs 0 to 2: three arms at a time; GPU 3 stays free for tests and benchmark runs. |
| `ankac-dgxc-2gpu` | 2 L40 | GPU 0: `heads12_s73` since 2026-10-08 21:47 UTC; GPU 1: one arm. |
| Colossus `pmgb300ws-0521` | 1 GB300 (torch 2.13+cu130) | several arms sharing the GPU: `L1ring2_s73`, `L2ring2_s73` first, then light arms while each run stays within 1.3x of its solo speed; a small benchmark pilot for the GPU paths. The production-size run moves to the cluster (4 GPUs). |
| Colossus cluster, from 2026-10-10 | a few hundred L40 and H100 | the full wave: every arm, both seeds, one GPU per run, 24 hours; the `ring2` arms on H100s; then the production-size confirmation of the two or three winning arms with 4 GPUs each; then the benchmark on every finished run. |

Started on 2026-10-09 from the DGXC VMs (seed 73): `base` (GPU 0 here), `L2ring1` (GPU 1 here), `L1face` (GPU 2
here), `scaled` (GPU 1 of the 2-GPU VM). These give a one-day head start on the arms that interpret `heads12`.

## Decisions of 2026-10-09 evening

- Cluster jobs use 8, 4 or 2 GPUs by the arm's cost (Anka's first-fit rule): 8 for L2ring2, L1ring2, L3ring1; 4 for
  L2ring1, L3face, heads12, base, scaled, nopenalty, no_head; 2 for L2face, edge48, L1face. Arms with different GPU
  counts follow different optimisation paths (more processes average more scenes per update and make fewer updates
  per epoch); the benchmark table carries the GPU count of every run.
- One seed only, 73 (Anka, 20:00 UTC): the seed-74 jobs were cancelled. Confidence intervals come from the
  benchmark's bootstrap over the 32 scenes; the 1-GPU runs of the DGXC VMs give a second measurement of six arms at
  a different GPU count, not a second seed.
- The cluster is OSMO (`experiments/lido/osmo/`); the wave of 13 jobs, 58 GPUs, started 2026-10-09 19:27 to 20:04 UTC;
  no shared file system on its nodes, so a restarted job starts over.

## Schedule

1. 2026-10-09: the four DGXC runs above start; the Colossus pilot starts; this plan and the configs are in the repository.
2. 2026-10-10: the cluster agents start the wave (26 runs: 13 arms x 2 seeds, minus the 5 already running on
   DGXC). One GPU per run; `ring2` arms on H100s. Each run writes its own `generated/ablation_20261010/<arm>_s<seed>/`.
3. 2026-10-11: the first DGXC runs finish; the benchmark runs on their last and best checkpoints (about 100 minutes
   per checkpoint on one L40, less on an H100); results into `docs/benchmark_runs/`.
4. 2026-10-11 to 12: the wave finishes; benchmark on every run; the comparison table against `base` with bootstrap
   intervals over the two seeds.
5. 2026-10-12 onward: production-size confirmation of the winners (128k cells, 4 GPUs per run, with
   `continue_failed_jobs` and `spare_scene_count 16` to avoid the waiting measured in v8).

## Rules for every run

- Launch with `experiments/lido/configs/launch.sh <config> <run-dir> <gpus> <port>`; never into an existing run
  directory without `--resume`. One tmux session per run named `LIDO-<arm>_s<seed>`.
- Record the machine, GPU type and start time in the campaign table of this document or in `colossus_status.md`.
- No change to the method or the configs after a run has started. A crashed run resumes from `latest.pt`.
- Evaluate only after training, with the benchmark, on the last checkpoint and `best_validation.pt`. The
  in-training validation is for monitoring only.
- A run counts as converged when the training loss and the validation metric change by less than 5 % over the
  last four epochs; report it either way.

## Decision rule

Adopt an arm's change when its benchmark headline beats `base` by more than the minimum detectable difference on
both seeds, its failure column is not worse, and its cost per update is justified by the gain. Report cost next to
accuracy in every table; a cheaper arm that ties the baseline is a win.

## Monitoring

- DGXC runs: one dashboard per run through `publish_mixed_report` (slugs `lido-<arm>-s<seed>-20261009`), the
  2-GPU VM's runs mirrored here every two minutes.
- Colossus runs: `report.json` and `progress.json` pushed to the repository every hour by the agent there, read by
  the coordinator; a campaign table in this document updated by the coordinator.
- A campaign overview page that lists every run with epoch, loss, validation metric and cost is the coordinator's
  task for 2026-10-10.

## Wave 2: the same arms with 60 epochs (Anka, 2026-10-10 04:30 UTC)

Anka: "maybe 20 epochs are not enough". A 4-GPU run makes about 9,000 updates per epoch (a 1-GPU run 37,000), so
the first wave tests the arms at about 180,000 updates, and the 8-GPU arms at 90,000; the 1-GPU runs at 19 epochs
still improve. The second wave runs every arm again from scratch with one cosine schedule over 60 epochs
(`max_epochs` 60, `schedule_epochs` 60, everything else as the first wave): about 540,000 updates per 4-GPU arm,
about 17 hours each. The first wave stays as the short-budget result; the second wave is the real one.

- Configs: `experiments/lido/configs/ablation_60ep/<arm>_s73.json`. The arm without the learned translation module
  is named `no_translation` here (it was `no_head` in the first wave, a name that reads as "no attention heads").
- Jobs: `tag=60ep`, so the report branches are `osmo/<arm>_s73-60ep` and the job names end in `-60ep`.
- GPUs: 4 for every arm, including the 2-GPU arms of the first wave, so that all arms make the same number of
  updates per epoch; 8 only for `L1ring2` and `L2ring2`, whose update costs 3.5 and 7 times the base (at 4 GPUs
  they would take 60 hours and 5 days). 14 x 4 + 2 x 8 = 72 GPUs.
- Order, as GPUs come free from the first wave: base, no_translation, L2ring1, contact_add, heads12, L2face, L1face,
  scaled, nopenalty, edge48, L3face, w128, w256, L3ring1, L1ring2, L2ring2.
- Command list: `LIDO_CONFIG_SET=ablation_60ep LIDO_TAG=60ep LIDO_ORDER="..." LIDO_GPUS="..." bash experiments/lido/osmo/submit_wave.sh ovx-l40 ovx-l40`
  (the exact line is in the dispatcher's inbox entry).

## Options tested before the 2026-10-09 ablation

Compiled 2026-10-10 00:20 UTC by a research agent from the design spec, the config comments, the configs, the run
records and Anka's notes (Anka, 2026-10-09: "summarize all the previously tested configuration options to the
ablations list"). Dates are the dates of the runs or decisions; "never compared at equal data" means the change came
with other changes, so the effect of the option alone is unknown.

Terms. A **run** is one training campaign (v1 to v8, parity, pair-edge). **K** is the number of network queries per physical step; **H** is the number of physical steps a scene runs. The **full-horizon metric** is the mean final free-corner force residual in newtons (N) over held-out scenes after K queries on each of H steps; lower is better. The **cheap metric** is the same residual after one step of 32 queries. **kappa** is the contact stiffness ratio ke / (E h). The **step cap** is the largest per-cell correction per query, in cells. **LeCO** is the learned cloth optimizer whose loss and input conventions LIDO reused. "(in the 2026-10-09 ablation)" marks an option that one of the ablation arms varies. Paths are relative to the worktree `learned-instrinic-solver`; `spec` is `docs/superpowers/specs/2026-09-30-lido-rewrite-design.md`; `config.py` is `experiments/lido/config.py`.

### Network architecture

| Option | Values tested | When / campaign | Outcome | Source |
|---|---|---|---|---|
| `hidden_dim` (token width) | 128; 192 | 128 in v1 to v3 (2026-09-24 to 09-27); 192 from v4 (2026-09-28) to v8. v6 plan (2026-10-02) measured 256 and 320 and rejected them. (in the 2026-10-09 ablation: w128, w256, added 2026-10-09 23:50 UTC) | Never compared at equal data. The v4 switch came with the 21-value representation. Cost measured for a 128k-cell scene: width 192 0.136 s per update and 7.3 GB, 256 0.164 s and 9.6 GB, 320 0.219 s and 12.0 GB; Anka kept 192 ("the parameters do not scale with the data"). | notes/v4-plan-20260928.md "Representation"; spec section 12; config.py:23 |
| `num_heads` | 4; 6; 12 | 4 in v1 to v3; 6 from v4 to v8; 12 in run `generated/ablation_heads_20261008/heads12` (started 2026-10-08 21:47 UTC, 1 GPU, 24-hour regime). (in the 2026-10-09 ablation: heads12 arm, base = 6 heads) | heads12 interim at 18 of 20 epochs: best full-horizon 114.1 N at epoch 4 (K 8, H 64), 130 to 340 N over epochs 8 to 18, loss 0.35 to 0.47, 1,999,576 parameters; the matched 6-head run (`ablation_24h_heads6.json`) was never started, so no comparison exists yet. | experiments/lido/configs/README.md; generated/ablation_heads_20261008/heads12/report.json; notes/ablation-list.md A03 |
| `num_layers` (attention layers; old name "hops") | three layers [1,1,1]; one layer [1] | Three layers in v1 (865,942 parameters, 2026-09-24); one layer from V2 (2026-09-25) on; v3 record: "Anka: do not try deeper layouts yet"; v4 plan deferred "depth [1,2,2,1]". (in the 2026-10-09 ablation: L2ring1, L3ring1, L2face, L3face, L2ring2) | No LIDO comparison was run. The only plotted sweep ([1], [1,1,1], [2,2,2]) in the presentation is digitized from a 2026-09-24 LeCO cloth plot ("five D-LAYERS sequences"), not a LIDO run; all three reach 0.0025 to 0.0032 relative residual at iteration 30. | notes/v1-DECISIONS.MD sections 6, 22, 39; notes/v3-implementation-record-20260927.md header; notes/presentation/20261006/context-window-sweep-approximate.csv; notes/presentation/20261006/lido-principles/index.html:378 |
| `context_window` (cells a cell attends to) | ring1 only (27 cells) | Every run to v8. "face" (7) and "ring2" (125) were added 2026-10-08 (commit 261069520) and never trained before the ablation. (in the 2026-10-09 ablation: L1face, L2face, L3face, L1ring2, L2ring2) | no recorded result. | config.py:30-32; experiments/lido/grid.py:66; notes/ablation-list.md A05 |
| `edge_hidden_dim` (edge code width) | 64; 96 | 64 in v1 to v3; 96 from v4 on; 128 considered with width 256 in the v6 plan and rejected. (in the 2026-10-09 ablation: edge48) | Never compared at equal data; the profile of 2026-10-08 found the per-edge chain is about 43 % of a training update (about 25 of 62 ms forward, 40 of 80 ms backward on 2.5 M edges), which motivated edge48. | notes/v4-plan-20260928.md; experiments/lido/docs/profile_20261008.md "The edge chain"; config.py:24 |
| `target_modes` (values per cell) | 3 (nine values); 7 (21 values) | 3 in v1 to v3 (A01 logged 2026-09-25: compare 9, 21 and 72 values); 7 from v4 (Anka 2026-09-28). | No controlled comparison. v4 (21 values, with wider network and new data) reached 65.9 N at epoch 8 (K 8, H 64) and 112.3 N at epoch 20 (K 8, H 128); run 3 (9 values) reached a cheap metric of 49.7 N at epoch 21 under a different budget, so the numbers are not comparable. | notes/ablation-list.md A01; notes/v4-plan-20260928.md; generated/training_v4_20260928/report.json |
| Step head: one scalar per object vs one per cell | object-level sigmoid step; per-cell step | Object-level in v1 and v2; per-cell from 2026-09-26 (Anka). | No comparison; the v1 object-level controller saturated at its 0.05 bound and the model drifted from rest (energy up on all 10 force-free updates). | notes/v2-plan.md "Input and output contract"; notes/v1-DECISIONS.MD section 31 |
| `max_step_size` (step cap, cells per query) | 0.05 only in training; 0.033 vs 0.05 at inference | Every run. Capacity experiment on v5 attempt-5 epoch-11 weights (2026-10-02): stiff goal scene, 128 steps, cap 0.033 vs 0.05, K 8/16/32. Step-cap restore bug (fixed 2026-10-07): v8 epoch-8 beam tests ran at cap 0.05 instead of the trained 0.033. | More capacity made the collapse worse: 7,425 inverted cells with K 8 at cap 0.033, 13,925 at cap 0.05, 17,780 at K 16, 26,886 at K 32; collapse began at step 44 to 49 in every case. Beam tests with the trained cap 0.033: average error 8.6 / 3.4 / 0.7 / 2.7 % at K 2/4/8/16 (a second identical run gave 12.3 / 1.2 / 3.1 / 3.0 %, the run-to-run spread). | spec section 11 "fifth attempt"; notes/presentation/20261006/README.md "Note of 2026-10-07"; config.py:38 |
| Node input layout | 9 axes + 38 state (v1); + 48 damping metric = 86 (v2 damping); six 9-value blocks = 70 (v3); 159 with 21-value blocks and 17 contact channels (v4 on) | 2026-09-24 to 2026-09-28, decided in rounds Q2, Q5, Q8 to Q12. | Design decisions only; no ablation of individual input blocks. | notes/decision-review.md rounds 1 to 4; spec section 1 |

### Edge module

| Option | Values tested | When / campaign | Outcome | Source |
|---|---|---|---|---|
| `edge_module` / `edge_network` | geometry-only edges; A02 (state-dependent edge update); pair | Geometry-only in v1 and v2; A02 from v3 (2026-09-27, +49,344 parameters); pair module (Anka's redesign 2026-10-01) compared against A02 on the v4 configuration for 9 epochs, 3 ranks (`generated/lido_pair_edge_20261002`); then used in v5, v6, v7. A02 restored in v8 (2026-10-06) after beam-test matched checkpoints: parity (A02, v4 data), pair-edge (pair, v4 data), v5 (pair, v5 data), ablation `lido_ablation_a02_v5_20261005` (A02, v5 data, 2 ranks, 21 epochs). | 9-epoch comparison: pair had lower loss in all 9 epochs (mean 0.747 vs 0.755 over epochs 3 to 9), lower full-horizon metric in 6 of 9 (91 vs 113 N), forward+backward 52 vs 75 ms, memory 3.8 vs 6.9 GB, 797k vs 903k parameters. Beam tests at epoch 15: pair on v5 data gave stretch lateral contraction 0.882 (reference 0.770) and a twist that unwound (min centre Jacobian at the peak 0.047 vs 0.863); A02 on the same v5 data gave 0.770 and 0.831. The trained A02 checkpoint depends on the A02 term: removing it at inference moved the median final residual from 0.19 N to 509 N. | spec section 10 "Edge network cost", section 11 "Pair edge module" and "Pair edge comparison result", section 14; generated/fem_accuracy_v5_ep15_20261005 and its A02 twin directory of the same date (summary.json); notes/ablation-list.md A02; config.py:44 |
| `edge_encoder_layers` and `edge_update_hidden` (A02-lite) | 2 and 0 (= width 192) in the v4 A02; 1 and 96 in v8 | Anka 2026-10-06 (commit 85c78f3cb); v8 only. | Per edge 21.9k multiply-adds against 49.5k (v4 A02) and 16.7k (pair); 838,924 parameters without the head. Beam time per query 1.48 ms (v8 A02-lite) vs 1.66 ms (parity A02) vs 1.36 ms (pair). Beam average error at K 4/8/16: v8 epoch 8 3.4 / 0.7 / 2.7 %, parity 3.1 / 0.4 / 0.4 % (deterministic runs 1.4 / 1.4 / 5.0 % vs 3.1 / 0.4 / 0.4 %). No same-data comparison with the full A02. | spec section 14; notes/presentation/20261006/README.md tables; config.py:45-46 |
| Aggregated edge values (code change, model unchanged) | per-edge value projection; aggregated code then one projection per cell | 2026-10-01 | Exact reformulation: forward+backward at batch 16 95.2 to 90.8 ms, peak memory 7.70 to 6.39 GiB; outputs equal within 7.7e-7. | spec section 10 "Aggregated edge values" |

### Contact and collision handling

| Option | Values tested | When / campaign | Outcome | Source |
|---|---|---|---|---|
| `contact` (plane and static points) | off; on | Off in v1 and v2; on from v3 (2026-09-27). Never switched off since. | v3-contact run 2 reached a cheap metric of 13.1 N at epoch 60 (the best of the old package); contact scenes were 99.7 % of scenes, realized contact lower. | notes/contact-design-20260927.md; notes/v3-implementation-record-20260927.md; generated/training_v3_contact_20260927_r2/report.json |
| `contact_plane_height_range` (m below the rest bottom) | (-0.35, -0.02); (-0.15, -0.005) | Changed 2026-09-27 after a read-only diagnostic of the v3-contact run. | With the deep range the floor never penetrated in 512 validation seeds (the floor part of the model was untested); the shallow range let beams reach the floor within 128 steps. | notes/contact-design-20260927.md section 7 second amendment; notes/v3-implementation-record-20260927.md |
| Static point placement rules (code) | points inside the body box; shell outside with one-cell clearance; plus one-sided disc, normal opposition filter and rejection loop | 2026-09-27, two amendments | Scenes with a rest-state contact candidate fell from 61 % to 0 % (200 seeds); 95 % of default scenes had started with 25 r penetrations. | notes/contact-design-20260927.md sections 3.3 and 4; notes/v3-implementation-record-20260927.md |
| `contact_kappa_range` (kappa = ke / (E h)) | [0.1, 10]; [0.5, 10]; [10, 1000] | [0.1, 10] in v3; [0.5, 10] at the v4 launch (2026-09-28); [10, 1000] from v4 epoch 12 (Anka 2026-09-29) and in every run since. A narrower range was proposed and rejected by Anka on 2026-10-05. | With [0.5, 10] the softest heavy beams (E 1e3 Pa, rho 1e4, 6,130 N) sank about a metre through the floor at rest. With [10, 1000] about 65 % of v5 scenes have kappa above 50; the stiff goal scene (kappa 102) collapsed over 128 steps while the soft one (kappa 13) stayed healthy; v6 stability boundary on the stiff voxel-well demo: kappa 10 stable, 30 fails at step 130, 60 at step 100, 191 at step 45 to 78. | notes/v4-plan-20260928.md "contact stiffness rule"; spec section 11 "fifth attempt", section 13; generated/training_v4_20260928/report.json configuration_changes; config.py:102 |
| `contact_static_penetration_max` (load-based stiffness floor) | none; 0.5 | Added 2026-09-29 with the kappa change. | Floor 2,452 N/m for the E 1e3, rho 1e4 beam, binding for kappa below 98; never varied after. | notes/contact-design-20260927.md amendment 2026-09-29; config.py:103 |
| Body-body contact, static faces, well | absent; present | v5 (2026-10-02) added body pairs and static quads; v6 added the four walls (`world_well`). Never toggled in a run. | A stack of two bodies rested only after the coupled centroid solve and the material-point slip were added (see translation head); the walls keep bodies colliding (no number recorded). | spec section 11 "Body-body contact", "Static faces"; section 12 |
| `static_face_count_range`, `static_face_size_cells` | defaults (0, 8) and (2, 10); campaign values (4, 12) and (6, 24) | Campaign values in every v5 to v8 config. | With the defaults no static pair appeared in 24 extrapolated steps ("rare events"); the larger values were set before the first v5 attempt and never compared. | spec section 11 "Static faces"; config.py:118-119 |
| `pinned_contact_face_fraction` | 0; 0.5 | 0 in v5 attempts 1 to 4; 0.5 from attempt 5 (2026-10-02) on. | In the all-pinned phase the faces gave about 3,000 static pairs per detection (none before); the cheap metric started at 11 kN and fell to 1 to 2 kN. | spec section 11 "Pinned contact faces", "fifth attempt"; config.py:139 |
| `inversion_lambda_factor` | off (v5); 10 (v6 on) | Anka 2026-10-02 (commit aa4a46a01), with `poissons_ratio_range` 0.25 so lambda >= mu. | Introduced to replace the inverted-surface-cell failures of v5; no isolated result recorded (the v6 run still exploded at stiff contact for a different reason). | config.py:165-168 comment; spec section 12; notes/ideas/idea-normalize-cells.md |
| `poissons_ratio_range` | (0.2, 0.49); (0.25, 0.49) | (0.2, 0.49) from 2026-09-24 to v5; (0.25, 0.49) from v6 (Anka 2026-10-02). | no recorded result. | config.py:86; notes/v1-DECISIONS.MD section 36 |
| Detection margin for body pairs (code) | sample speed; relative speed to the partner face | Review fix 2026-10-02. | Co-moving bodies at distance 0.7 cells no longer pair; a body at rest sees an approaching body from both sides (9 + 9 pairs). | spec section 11 "Review fixes" |
| Contact conditioning at inference (`fem_accuracy` `CONTACT_CONDITIONING`, no partners exist) | kappa 0; kappa 100 (beta 0.5, mu_f 0.5) | 2026-10-05 on the pair-edge, v5 and v6 checkpoints. | Pair-edge checkpoint, K 8: twist min Jacobian at the peak 0.030 (collapsed) with kappa 0 vs 0.941 with kappa 100; extension tip 6.40 vs 8.25 mm. v6 latest: extension tip -180 mm without vs -0.6 mm with conditioning. kappa 100 became the standard setting of every later beam test. | generated/fem_accuracy_pairedge_20261005/cond0 and cond100/summary.json; generated/fem_accuracy_v6_20261005 and _cond/summary.json; notes/presentation/20261006/README.md header |

### Translation head

| Option | Values tested | When / campaign | Outcome | Source |
|---|---|---|---|---|
| `Step(translation=...)` for free bodies | picard; implicit_contact | 2026-10-01, zero-init network, 2x2x3 box dropped on a plane. | kappa 1 (Picard constant 0.222): Picard converged, residual times 0.222 per query, rest penetration 9.8102e-3 cells vs analytic 9.8100e-3. kappa 20 (constant 4.44): Picard 2-cycled and the body fell through the floor (y = -42 cells after 200 steps); implicit_contact reached residual 1e-14 in one or two queries. Decision: implicit_contact default. | spec section 10 "Free bodies"; experiments/lido/step.py:123-183 |
| Coupled centroid Newton step with damping and friction stiffness (code) | per-body step; coupled 3O x 3O solve with the exact pair stiffness | 2026-10-02 (v5 body contact). | A 2x2x2 box on a 3x3x3 box cycled and fell through with the per-body step; the coupled step converges in one query (1e-13), two with friction. A damped single body (beta 0.3 or 1.0, kappa 20) two-cycled forever before the damping and friction terms were added. | spec section 11 "Body-body contact" |
| `translation_step_max` (trust region, cells per query) | unbounded; 1.0 | Unbounded in v5 attempts 1 to 4; 1.0 from attempt 5 (2026-10-02) on. | Attempt 4: the centroid target of one squeezed body grew 37, 405, 5,600, 1e5 ... 1e9 cells over eight queries; attempt 5 had no failed training scene through epoch 10. | spec section 11 "fourth attempt"; config.py:142 |
| `translation_step_factor` (bound follows the body's inertial displacement) | fixed bound; 2 x inertial displacement | Anka 2026-10-02 evening; applied from v6 on. | A clamp that never binds in v5 scenes (at most 0.6 cells per step) but still catches the blow-up steps; no separate result. | spec section 11 "Anka's review of the trust region"; config.py:143 |
| `learned_translation` | False (Newton centroid step); True (learned read-out) | False in v5 and v6; True from v7 (2026-10-05, warm start from v6 epoch 21) and v8. (in the 2026-10-09 ablation: no_head) | Cause of the switch: at kappa 191 the Newton step flipped sign 3.9 times per step (0.66 at kappa 10) and saturated the 1-cell bound in 7 of 8 queries; L-BFGS on the same potential survived 150 steps at 0.10 r. v7 best 44.6 N at epoch 7 (K 4, H 32, 9 epochs); v8 best 51.0 N at epoch 6 (K 8, H 128, 16 epochs); the v6 render sequences were clean from v7 epoch 5. Costs: head 8.4 ms of a 150 ms update; it cannot be CUDA-graph captured. | spec section 13; experiments/lido/OVERVIEW.md sections 6.1 and 6.3; config.py:149 |
| Learned head resting bias (`translation_rest_bias_*` diagnostic) | absolute mode, measured | 2026-10-07 and 2026-10-08 on v8. | A residual horizontal shift of 0.0003 to 0.003 cells per query (1 to 2 % of the cap) on resting floor bodies; the fusion enforces it, so resting bodies slide. | experiments/lido/OVERVIEW.md section 6.3; config.py:153-160 comment |
| `translation_mode` | absolute only | v7 and v8. "scaled" (a scalar times the Newton step) was added 2026-10-08 (commit 8e982a5a) and never trained before the ablation. (in the 2026-10-09 ablation: scaled) | no recorded result. | config.py:161-164; experiments/lido/tests/test_translation_mode.py |
| `render_scenes --translation implicit_contact` on a learned-head checkpoint | learned; implicit_contact override | Collision galleries 2026-10-07 and 2026-10-08 (v8 epochs 10 and 13). | no recorded result in the documents (gallery files only). | generated/collision_gallery_implicit_20261007, _ep13_20261008; experiments/lido/render_scenes.py:234 |
| `translation_slots` 8, `translation_layers` 2, `translation_cap_factor` 4, `translation_scale_max` 2 | single values | v7, v8. | never varied. | config.py:150-164 |

### Loss and penalties

| Option | Values tested | When / campaign | Outcome | Source |
|---|---|---|---|---|
| Loss form | linear normalized change with a 1 J floor; LeCO asinh + linear relu penalty; asinh + asinh(relu) penalty with the physical floor | v1 and v2 (2026-09-24); v3 to v5 attempt 1 (Q9, 2026-09-25); `bounded_increase` and `physical_floor` from v5 attempt 2 (Anka 2026-10-02) on. | 1 J floor: 26 % of validation initial energies were below 1 J, so it changed sample weights. v5 attempt 1 (round-off floor, linear penalty): losses 1e4 to 1e5, gradient norms 1e10, diverged by epoch 6 (loss 5e8, full-horizon 4e5 N, penetration 26 r). Attempt 2: loss 0.64 to 0.14, gradient norms below 2. | notes/decision-review.md Q9, Q10; spec section 11 "first attempt"; config.py:75-76 |
| `energy_increase_weight` | 1.0 only | Every run (LeCO reference value). (in the 2026-10-09 ablation: nopenalty = 0) | never varied before the ablation. | config.py:73; notes/decision-review.md Q9 |
| `energy_floor_scale` | 1.0 only | c = 1 from the float32 near-rest calibration probe (2026-09-26). | never varied. | notes/v2-plan.md "Implementation record" ("Loss and floor"); config.py:74 |
| `blowup_energy_factor` | none; 1e6 x floor | Added v5 attempt 2 (2026-10-02). | A guard; no scene reached it in attempt 5 while penetrations grew, which led to the next guard. | spec section 11 "first attempt", "fifth attempt"; config.py:77 |
| `reset_penetration_r` (scene replaced above this depth, in sample radii) | off; 3.0 | Off through attempt 5 epoch 10; 3.0 from the epoch-10 resume (2026-10-02) and every later run. | Before: deepest training penetration rose 1.1 to 8.2 r over epochs 7 to 10 and the stiff goal scene read 26 kN then 717 kN. After: v5 finished 48 epochs; the stiff goal scene still read 1e4 to 1e7 N in validation (no guard there); best 41.7 N at epoch 10 (K 4, H 32). | spec section 11 "fifth attempt"; generated/lido_v5_20261002/report.json; config.py:78-82 |
| `weight_decay` 1e-6, `gradient_clip_norm` 1.0 (AdamW) | Adam without clipping; AdamW 1e-6 with clip 1.0 | Anka's choice 2026-09-27 (v3 resume config and every run since). | never compared. | notes/v3-implementation-record-20260927.md table; generated/training_v3_config_resume.json |
| Residual (force) penalty in the loss | not added | Rejected in Q6 (2026-09-25). | Energy stays the only loss; residuals are inputs and metrics. | notes/decision-review.md Q6 |
| Elastic law and inversion handling | logarithmic Neo-Hookean with rejection of inverted cells; geometry backtracking (halve the displacement); stable Neo-Hookean with inversion accepted | v1 and v2; backtracking from v2 epoch 43 (2026-09-25); stable law from v3 (Q1, 2026-09-25). | v1 two-iteration rollouts: 2 of 10 seeds finished 10 s, 8 stopped on an inverted Jacobian between 4.3 and 9.7 s. v2 failed at epoch 43, update 5,502 on a folded corner (minimum corner determinant -0.0095); the run was paused at epoch 44 and never resumed. | notes/v1-DECISIONS.MD sections 29, 39; notes/v2-plan.md "Corner-inversion failure recovery"; generated/training_v2_damping_20260924/report.json |
| Quadrature (1 point vs 8 Gauss points) | 8 points only | One-point integration requested 2026-09-25, kept at 8 points as a deferred comparison. | never tested. | notes/decision-review.md "Latest representation and damping clarification"; notes/ablation-list.md A01 |

### Training regime (learning rate, schedule, batch, horizon sampling, step cap curriculum)

| Option | Values tested | When / campaign | Outcome | Source |
|---|---|---|---|---|
| `learning_rate` and `lr_final` | 1e-4 constant with plateau halving; cosine 1e-4 to 2.5e-5; cosine 1e-4 to 1e-6; 1.4e-4 to 2.5e-5; 9.79e-5 anchored at epoch 13 to 1e-6 over 30 epochs | v1, v2 (halving to 5e-5 at v2 epoch 38); v3 run of 2026-09-26 (1e-4 to 1e-6 with halvings, reached 3.1e-6 by epoch 57); v3 contact, v4, parity, pair-edge, v5 (1e-4 to 2.5e-5 over 48 epochs); v6, v7 (1.4e-4, square-root scaling for the doubled batch, Anka 2026-10-02); v8 1.4e-4 until the switch on 2026-10-07 19:32 UTC (Anka: "a cosine that ends at 1e-6 without a jump"). | No comparison at equal data. v8 full-horizon after the switch: 96 and 102 N at epochs 12 and 13, 1,830 N at 14 (unexplained), 84 and 60 N at 15 and 16. | config.py:58-67; generated/lido_v8_20261006/logs/train.log:9896; generated/lido_v8_20261006/config.json.bak-20261007-lr; spec section 12 |
| `lr_warmup_updates` | 0 only | Added 2026-10-07 for the next run; never used. | no recorded result. | config.py:61-63; git commit a4a33fc5e |
| `early_stopping` and plateau rules | plateau stop and LR halving (v1, v2); no early stopping (from 2026-09-27) | v1 stopped by Anka at epoch 198 on a plateau; v2 capped at 500 epochs; Anka 2026-09-27 chose no early stopping and fixed schedules. | v1 (one iteration per query, K 1): one-step validation energy change -0.59 with 512 of 512 states descending, but 100 iterations with frozen weights raised the mean energy ratio to 1.246 (380 of 512 above the start). | notes/v1-DECISIONS.MD sections 24, 27, 28; notes/epoch-regime-20260927.md |
| Regime: trajectory pool vs fixed states (`regime`, `state_count`) | open pool (8,192 queries per epoch, pool 4B, validation-gated curriculum); fixed_states 2048 with a fixed growth timetable | Pool in v2 and the v3 runs; fixed states from run 3 (2026-09-28, Anka 2026-09-27). | The pool spent most queries at K 16 to 32 with H 128 while the full-horizon check ended at about 270 J, 16 r penetration and 2 inverted cells; run 3 reached a cheap metric of 49.7 N at epoch 21 and showed the final residual growing with H (epoch 20: 30 N after 8 steps, 796 N after 128). | notes/epoch-regime-20260927.md; notes/v4-plan-20260928.md "Selection"; generated/training_v3_fixed_20260928/report.json |
| Curriculum gate (`stage_descent_rate`, `stage_max_epochs`) | descent 0.9 then 0.8; hard cap 20 epochs; then no gate | v2 (lowered 2026-09-25 at epoch 32); replaced by the fixed timetable 2026-09-27. | v2 stayed in stage 0 for 31 epochs and advanced at the hard cap (stage 1 at 32, stage 2 at 41). | generated/training_v2_damping_20260924/report.json configuration_changes; notes/v2-plan.md "Curriculum" |
| `budget_cap` (K x H) | 1024; 2048 | 1024 in run 3; 2048 from v4 on. | Raised so H 128 keeps K up to 16 and H up to 64 keeps K 32; no isolated result. | notes/v4-plan-20260928.md "Regime"; config.py:52 |
| `growth_stage_epochs` | 2; 1 | 2 from run 3 to v6; 1 in v7, v8 and the ablation. | no recorded result. | config.py:54; generated/lido_v7_20261005/config.json |
| K and H sampling (`iteration_counts`, uniform H from 1) | K and H fixed per stage; independent uniform draws, H from 1 | Anka 2026-09-27 ("both start from 1 and grow"). Slot caps on long horizons (LeCO) noted as a contradiction, never tested. | never varied after; the first two growth stages (H <= 16) train v5 scenes almost without contact (zero pairs in stage-0 smokes). | notes/epoch-regime-20260927.md; notes/References/leco-digest-20260926.md theme 14; spec section 11 "Scene regime" |
| K at inference (queries per step) | 2, 4, 8, 16 on the beam; 8, 16, 32 on the stiff goal scene | Beam tests 2026-10-05 to 10-07; capacity experiment 2026-10-02; PD comparison 2026-10-07. | Parity checkpoint average error 9.3 / 3.1 / 0.4 / 0.4 % at K 2/4/8/16 (deterministic); v8 epoch 8 11.4 / 1.4 / 1.4 / 5.0 %. Against ADMM-PD on the same potential, LIDO wins at equal K for K <= 4 but PD wins at equal wall time in 15 of 16 cells (one LIDO iteration costs 1.43 ms plus 1.74 ms physics per substep; one PD iteration 0.38 ms). | notes/presentation/20261006/README.md; notes/presentation/20261006/pd_comparison.md sections 5 and 6 |
| Step cap curriculum (`step_cap_start` 0.1, `step_cap_ramp_epochs` 8, `step_cap_gate_on_validation`) | none; ramp 10 % to 100 % over 8 advancing epochs, gated | Added v5 attempt 2 (Anka 2026-10-02); on in every later run. | Attempt 2 trained tamely but scenes collapsed as the cap loosened (failed scenes per epoch 0, 1, 1, 1, 3, 3, 11, 6; deepest penetration 4 to 350 r); in v8 the cap reached 0.05 at epoch 12. | spec section 11 "first attempt", "second attempt"; experiments/lido/OVERVIEW.md section 6.1 table; config.py:39-41 |
| Candidate mixture (`candidate_noise_prob`, `candidate_noise_range`) | 50/35/10/5 (inertial / noisy / previous / rigid-guided); 50/50 inertial / perturbed with noise RMS 1 to 10 % of a cell | v1 and v2 default; Q13 (2026-09-25) from v3 on; the config key `candidate_noise_prob` was added 2026-10-07 and never changed. | no recorded result. | notes/decision-review.md Q13; config.py:90-95 |
| Gradient window and unrolling | 2-step windows with activation checkpointing (probe); 1 physical step, detached queries | Probe 2026-09-24 (8 steps x 32 iterations: 58.6 s, 742 MB peak); Anka chose one-step detached; connected unrolling never trained. | Feasibility only; the connected unroll was never compared. | notes/v1-DECISIONS.MD sections 30, 38 |
| Warm start vs fresh start | fresh; weights-only from the previous run (`--init-from`) | Run 3 from run 2's best (schema change re-initialised the conditioning encoder); v4 fresh (head changed); v7 from v6 epoch 21 (53 parameters fresh); v8 fresh (2026-10-06 07:32 UTC); heads12 fresh. | never compared. | notes/epoch-regime-20260927.md; generated/lido_v7_20261005/logs/train.log:6; experiments/lido/OVERVIEW.md section 4.1 |
| GPUs (DDP ranks) per run | 4; 3; 2; 1 | 4 in most runs; 3 in pair-edge and v8 after its last resume; 2 in the A02 ablation and v7 after 2026-10-05; 1 in heads12. The ablation plan notes that the rank count changes the optimisation path. | 4-GPU probe 2026-09-24: 3.75x speedup over one GPU in a short test; `NCCL_P2P_DISABLE=1` needed on this VM (default transport hung). | notes/v1-DECISIONS.MD section 25; experiments/lido/docs/ablation_plan_20261009.md "Decisions"; generated/distributed_probe/summary.json |
| Batch (`batch_size` 16 per rank; one scene per rank in v5 mode) | 16 (body mode); batch 72 capacity test | Capacity test 2026-09-24 on the old pipeline: batch 72 passed, 73 out of memory. | never varied in a LIDO run. | notes/results/README.md; notes/v1-DECISIONS.MD section 23 |
| `validation_full_scene_count`, `validation_iterations`, `tick_updates`, `checkpoint_minutes` | 2 then 4 (v6 on); 32 in every LIDO run (default 8); 0 then 4000; 0 then 30 min | Monitoring settings, changed at v6 (Anka 2026-10-02: 3-hour epochs). | Monitoring only; no effect on training. | config.py:68, 218, 221, 233 |

### Scene curriculum and pre-roll

| Option | Values tested | When / campaign | Outcome | Source |
|---|---|---|---|---|
| `scene_mode` | body (one clamped beam per slot); v5 (one multi-body scene per rank) | body in parity and pair-edge; v5 from 2026-10-02. | v5 scenes cost 0.4 to 0.5 s per update at first (159 bodies, 64k cells) and 65 to 68 ms after the batched fusion and noise; body mode 90 ms per 16-beam batch. | spec section 11 "Scene regime", "Review fixes"; config.py:110 |
| `scene_cells` | 64,000; 128,000 | 64k in v5; 128k in v6 to v8 (Anka 2026-10-02: scale the data, not the network). The ablation uses 32k (24-hour regime) and 128k (production confirmation). | Standalone update 0.075 s and 3.7 GB at 64k, 0.136 s and 7.3 GB at 128k (width 192); live update about 0.18 to 0.21 s in v8. | spec section 12; experiments/lido/docs/profile_20261008.md; config.py:111 |
| `scene_count` (scenes per epoch) | 64; 192 | 64 in v5; 192 in v6 to v8; 96 in the ablation. | no recorded result (sets the epoch length). | config.py:216 |
| `scene_curriculum`, `scene_curriculum_epochs` | off; (4, 20); (4, 24); (1, 6) | Off in v5 attempt 2 (full mix from epoch 1); (4, 20) from attempt 3 (decided autonomously 2026-10-02 after Anka: "start with pinned + artificial collision as in v4"); (4, 24) in v6; (1, 6) in v7, v8 and the ablation. | Attempt 2 collapsed as the cap loosened (both goal scenes lost at epochs 7 and 8). Attempt 3 was clean through the all-pinned phase (full-horizon 52.6 N at epoch 4, no failed scene) and collapsed when 19 to 23 % free bodies arrived (1 then 5 failed scenes, penetration 1,713 r) because of the materials. (1, 6) has no isolated result. | spec section 11 "second attempt", "third attempt"; config.py:120-127 |
| Material band (`scene_wave_speed_min` 15, `scene_wave_speed_band` 3, `scene_density_band` 10) | off; on | Off through attempt 3; on from attempt 4 (2026-10-02) and every later run. | Attempt 3: soft dense bodies were crushed (elastic wave speed down to 0.3 m/s against 4.4 m/s landing speed; 594 inverted cells in a scene by step 63, 839 in a goal scene). Attempt 4: the surviving goal scene had 0 inverted cells over 64 steps. | spec section 11 "third attempt", "fourth attempt"; config.py:128-135 |
| `pinned_body_fraction` | 0.25; 0.35; 1/3 | 0.25 in v5 and v6; 0.35 in v7; 1/3 of the non-beams in v8 (bodies: 10 % beams, 30 % other clamped, 18 % resting, 42 % moving free). | no isolated result. | spec sections 13, 14; config.py:116 |
| `resting_body_fraction` | 0; 0.3 | 0 before Anka's early-contact decision (2026-10-02); 0.3 in every v5 run since. | With 0, stages with H <= 16 were contact-free (bodies need 20+ steps to meet); with 0.3, step 0 of a default scene has 1,492 pairs. | spec section 11 "Review fixes, resting start"; config.py:117 |
| `beam_fraction` (pinned beams in the scenes) | 0; 0.1 | 0 through v6; 0.1 from v7 (Anka 2026-10-05: "add a bit of pinned example") after v6 lost the clamped-beam tests. | v6 latest checkpoint: extension tip -180 mm (reference 9.81), stretch lateral contraction 1.15 (0.770), compression recovery 0.76; v7 epoch 9: 9.31 mm, 0.938, 0.990 at K 8; v8 epoch 8 (beams plus A02-lite): 8.68 mm, 0.774, 0.999. | generated/fem_accuracy_v6_20261005, _v7_ep9_det_20261007, _v8_ep8_20261007 summary.json; spec section 13 "Implementation"; config.py:193-205 |
| `pin_mode_weights`, `manipulation_weights` (pin shapes and pin motions) | face / held only; 25/30/15/15/15 and 50/20/10/10/10 | Face/held in v5 to v7; the mixed weights in v8 (Anka 2026-10-06: "more subtle pinning point selection and pinning"). | no isolated result; v8's beam tests at epochs 8 to 13 are the only evidence (average error 0.7 to 3.4 % at K 8 depending on the epoch and run). | spec section 14; notes/presentation/20261006/README.md; config.py:206-215 |
| `body_shapes` | box; voxel | Box in v5; voxel from v6 (2026-10-02; library of 2048 shapes, seed 2026, 27 to 1728 cells). `shape_kind_weights` (plate, ring, L-shape) added 2026-10-07 and never used. | no isolated result; the voxel scenes need the batched cuDSS fusion (0.8 ms per solve vs 100 ms for the per-group loop). | spec section 12; config.py:170-178 |
| `drift_speed_range` (m/s) | (0.1, 0.5); (0.1, 1.0) | (0.1, 0.5) in v5; (0.1, 1.0) from v6. | no recorded result. | config.py:113; spec section 12 |
| Placement density (`placement_height`, code constant `PLACEMENT_FILL`) | 0.5 m and fill 0.3; 1.0 m and fill 0.6 | Anka 2026-10-02 ("dense stacking"), before the first v5 attempt. | The sparse setting spread 1 m^3 of material over 40 to 50 m^2 with a median box separation of 3.4 cells; no run used it. | spec section 11 "v5 scene generator", "Scene density"; config.py:114 |
| Scene seeds per epoch (code) | the same 64 layouts every epoch; fresh seeds (epoch x 2^20 + index) | Bug found and fixed 2026-10-02 (v5 attempt 3 on). | no isolated result. | spec section 11 "second attempt" |
| Augmenter displacement scale (code) | strength x L; strength x 4.45 h | First parity attempt (2026-10-01) vs the parity run. | strength x L gave 10 to 40 times larger deformations and deep initial penetration (0.67 r mean against 0.04 r); full-horizon 8.6e10 N at epoch 1. | spec section 10 deviations table; generated/lido_parity_20261001/attempt1_strength_x_L/report.json |
| `gravity_magnitude_range` | fixed 9.81; log-uniform (2, 40) m/s^2 | Fixed through v3; (2, 40) from v4 on. | no isolated result (covers the dimensionless groups at fixed h and dt). | notes/v4-plan-20260928.md "Scale"; config.py:20 |
| Pre-roll (`pre_roll_max_steps`, `pre_roll_queries`) | none; U{0..150} at 4 queries (plan); U{0..900} at 4 queries (v6 to v8); 300 in the ablation | None before v6; v6 to v8 configs 900 and 4 (the config default is 150 and 8). | Pre-roll took 29 to 49 % of rank-0 epoch wall time in v8 epochs 7 to 16 (80 ms per pre-roll query, 104 s per 128k-cell scene, 90 scenes per rank); v7 mean pre-roll 388 to 434 steps per scene. | experiments/lido/OVERVIEW.md section 6.1 and 6.3; experiments/lido/docs/profile_20261008.md "Pre-roll cost"; config.py:179-180 |
| `pre_roll_exempt_manipulated` | True (implicit); False | Scenes with a hanging or manipulated body skipped the pre-roll in the first v8 epochs (with about 110 clamped bodies per scene that exempted all); False from 2026-10-06 (Anka: the pre-roll stays for every scene). | no recorded result beyond the cost above. | config.py:181-184; git commit f920c4fce; experiments/lido/OVERVIEW.md section 7 |
| Pre-roll truncation and up-front pre-roll (code) | drop the scene on a guard trip; truncate 15 steps earlier; pre-roll all queued scenes at the epoch start | 2026-10-03 (commits f3262022a, b4d283070, 84d14f0cc). | no recorded result. | git log experiments/lido; experiments/lido/OVERVIEW.md section 2.8 |
| `refill_scenes` | off; on | On from 2026-10-03 (a rank whose queue runs dry draws fresh scenes). | Refill pre-rolls cost 0.29 to 0.82 s per update in the affected v8 epoch-16 segments against 0.18 to 0.21 s in clean segments. | experiments/lido/docs/profile_20261008.md "Summary"; config.py:70 |
| `continue_failed_jobs`, `spare_scene_count` | off; True with 16 spares | Added 2026-10-08 (commit 4ec18b3cd); first used in the ablation 8-GPU configs and planned for the production confirmation. (in the 2026-10-09 ablation) | no recorded result. | config.py:185-192; experiments/lido/configs/ablation_8gpu/base_s73.json |
| `world_well` (four walls) | absent; present | From v6 (Anka 2026-10-02). | no isolated result. | spec section 12; config.py:193 |

### Numerics and performance (TF32, compile, CUDA graphs, solvers)

| Option | Values tested | When / campaign | Outcome | Source |
|---|---|---|---|---|
| TF32 (reduced-precision tensor-core matmuls) | off everywhere; "high" inside `Net.forward` only; "high" in the backward too (experiment); bf16 autocast (experiment) | Off in v1 to v4 (old package); forward-only TF32 from the LIDO rewrite (2026-10-01); backward TF32 and bf16 measured, not adopted. | Backward with TF32: update 137.4 to 122.7 ms (-10 %), not applied because it changes the gradient numerics (owner decides). bf16 autocast: 73 vs 95 ms compiled forward+backward, declined 2026-10-01. | experiments/lido/docs/profile_20261008.md "Backward GEMM precision"; spec section 10 "Still open"; experiments/lido/network.py:340-345 |
| `compile_network` (torch.compile of the cell-graph layer) | eager; compiled static shapes; compiled dynamic shapes (v5 mode); inference mode `max-autotune-no-cudagraphs` | 2026-10-01 to 2026-10-02; on in every LIDO run. | Training batch 16: 130 to 95 ms forward+backward (static). v5 scenes: static compile recompiled per scene (8 s each); dynamic keeps 5 graphs and gives 65 vs 68 ms eager (small gain). Beam inference: 7.86 ms eager, 7.29 ms compiled, 1.13 ms as a CUDA graph. | spec section 10 deviations table, section 11 "Review fixes (e)"; experiments/lido/docs/profile_20261008.md "Inference query"; config.py:47 |
| CUDA-graph capture at inference (`capture`) | eager; captured | 2026-10-01 (`capture.py`); default inside Newton; the learned head cannot be captured. | Beam: 1.13 ms per query captured and compiled vs 7.86 eager; 128k-cell scene: 64.2 ms replay vs 66.1 eager (3 %). | experiments/lido/docs/profile_20261008.md; experiments/lido/rollout.py:148-232 |
| Fusion solver (`Fusion(solver=...)`: kron, cuDSS sparse, multigrid, dense; batched variants) | all four plus BatchedKron and BatchedSparse | 2026-10-01 (idle L40, 3 right-hand sides); batched variants 2026-10-02. | Box 4.8k free corners: kron 0.17 ms, cuDSS 0.23, multigrid 0.71; 1.02 M corners: kron 1.49, cuDSS 17.3 (13.4 GB), multigrid 33.4 (658 MB). Multigrid fixed iterations 4/6/8/10: 8 chosen (6 leaves two orders of magnitude); `fp64_every` 2 is a free 10 to 15 % above 600k corners. BatchedKron in v5: fuse 77 to 0.9 ms, update 346 to 68 ms. | spec section 10 "Fusion solvers", "Multigrid solve", section 11 "Review fixes (a)"; notes/presentation/20261006/lido-principles/fusion-evidence.json |
| CPU sparse solver (old package) | SciPy SuperLU; oneMKL PARDISO; GPU CG | 2026-09-24. | SuperLU 2.22 to 2.29 s vs PARDISO 2.19 s per 32-iteration update; GPU CG slower and needing a looser tolerance; PARDISO chosen, then replaced by the GPU solvers of the rewrite. | notes/v1-DECISIONS.MD section 37 |
| Warp kernels vs torch (energy, frames, attention) | torch; Warp | 2026-10-01. | Energy and gradient 0.7 ms (Warp) vs 1.6 to 2 ms (torch); frames 0.09 ms vs 14.6 ms per 64k cells; CSR attention forward+backward 10.2 ms vs 54 ms at 1.7 M edges. | spec section 10 measured table |
| `physics.DETERMINISTIC` (bitwise-reproducible sums and Kron beam solve) | off; on | Added 2026-10-07; off by default, on in `fem_accuracy --deterministic`. | Two runs become bitwise identical; cost 1.40 vs 1.11 ms per query on the beam; before it, two identical runs differed by several percent in average error (8.6 vs 12.3 % at K 2). | notes/presentation/20261006/README.md "Deterministic re-run"; experiments/lido/physics.py:26-31 |
| Energy passes per query | 3 (old package); 1 | Rewrite decision 2026-09-30, implemented 2026-10-01. | Part of the 40 ms to 8.3 ms per-query gain of the rewrite (batch 1, beam). | spec section 2 |

## Options in config.py that were never varied in any run

`cell_counts`, `cell_size`, `time_step`, `gravity`, `pins`; `contact_hidden_dim`; `max_step_size` (training), `step_cap_start`, `step_cap_ramp_epochs`, `step_cap_gate_on_validation`; `feature_schema_version` (6 in every LIDO run); `compile_network`; `regime`, `batch_size`, `state_count`, `growth_stages`, `iteration_counts`; `lr_schedule` (always cosine), `lr_warmup_updates`; `tick_scene_count`; `weight_decay`, `gradient_clip_norm`, `energy_increase_weight` (before the ablation), `energy_floor_scale`; `early_stopping` (False in every LIDO run); `youngs_modulus_range`, `density_range`, `damping_range`, `strength_range`, `velocity_dt_range`, `perturbation_scale_range`, `candidate_noise_range`, `candidate_noise_prob`; `contact`, `contact_plane_probability`, `contact_max_points`, `contact_point_radius_range`, `contact_kappa_range` (10 to 1000 in every LIDO run), `contact_static_penetration_max`, `contact_beta_range`, `contact_mu_range`, `contact_max_pairs`, `contact_tokens_per_cell`, `contact_friction_epsilon`; `body_sides`, `placement_height`, `placement_gap_cells`; `scene_wave_speed_min`, `scene_wave_speed_band`, `scene_density_band` (fixed since their introduction); `translation_step_max`, `translation_step_factor`, `translation_slots`, `translation_layers`, `translation_cap_factor`, `translation_mode` (before the ablation), `translation_scale_max`; `inversion_lambda_factor`; `shape_library_size`, `shape_library_seed`, `shape_cell_range`, `shape_kind_weights`; `pre_roll_exempt_manipulated` (as a config key); `continue_failed_jobs`, `spare_scene_count` (before the ablation); `world_well`, `well_margin_cells`, `well_height_m`; `beam_sides`, `beam_pin`; `validation_scene_count`, `validation_count`, `validation_iterations` (32 in every LIDO run), `validation_interval`, `validation_full_count`, `validation_full_interval`, `validation_full_iterations`, `validation_full_steps`, `selection_source`; `seed` (73 everywhere; seed 74 was cancelled on 2026-10-09); `device`, `log_every`, `verbose`; and the accepted legacy keys (`hops`, `query_chunk_size`, `pool_multiplier`, `queries_per_epoch`, `stage_*`, `physical_step_counts`, `validation_physical_*`, `cpu_threads`, `preparation_workers`, `plateau_min_final_stage_epochs`, `updates_history_limit`), which the LIDO trainer ignores.

Note on the ablation configs against v8: besides the arm's own option, every arm changes the regime to `scene_cells` 32000, `scene_count` 96, `pre_roll_max_steps` 300, `max_epochs` 20, `learning_rate` 1.4e-4 to `lr_final` 1e-6 over `schedule_epochs` 20 from epoch 1; the 8-GPU configs add `continue_failed_jobs` True and `spare_scene_count` 16. The arms `w128`, `w256` and `contact_add` were added at 2026-10-09 23:50 UTC and are not in the plan's original list of 13.

## Loss ablation (ordered 2026-10-13, Anka's decision of 2026-10-12)

**Restart of 2026-10-13 19:50 UTC (Anka):** the first wave (tag `loss`, 30 jobs, epoch 27 of 60 when stopped) trained
with the learned translation reading the contact cells only; Anka had all 30 cancelled and restarted with the
all-cells head (`translation_cells` "all") under the tag `loss2`, report branches `osmo/<arm>_s<seed>-loss2`. The
first wave's report branches stay as a record. At 22:10 UTC Anka reduced the wave to two seeds and at 22:35 UTC
to one (73; the seed-76 and seed-75 jobs cancelled); a further seed runs only on Anka's word.

Anka: the loss is an important technical decision, so it runs on the OSMO cluster at a scale that gives a reliable
answer: every arm with three seeds (73, 75, 76; seed 74 stays out), 60 epochs in the 24-hour regime, 4 GPUs per
job, 27 jobs. The arms differ from the base control in one option each; every config of the set uses the local-mode
input gradient (`gradient_input` "local", the rule for new configs) so the set is comparable within itself but not
with the 2026-10-09 arms, which keep the fusion gradient. Config set `experiments/lido/configs/ablation_loss/`, tag
`loss`, report branches `osmo/<arm>_s<seed>-loss`. The current loss per body is
`asinh(E_after / scale) + w asinh(relu((E_after - E_before) / scale))` with `scale = max(|E_before|, floor)` and the
physical floor (body weight times one cell).

| Arm | Option | Question |
|---|---|---|
| `base` | the current loss, `w` 1 | the control, three seeds give the run-to-run spread |
| `pen0` | `energy_increase_weight` 0: no increase penalty (added 2026-10-13 on Anka's question) | is the second term needed at all; the single-seed `nopenalty` arm of 2026-10-09 was inconclusive |
| `pen03` | `energy_increase_weight` 0.3 | is a weaker increase penalty enough |
| `pen3` | `energy_increase_weight` 3 | does a stronger penalty help the long rollouts |
| `penlinear` | `bounded_increase` false (the linear relu penalty of the design document) | does the asinh bound on the penalty matter |
| `scalefloor` | `loss_scale` "floor": divide by the floor only | should large-energy states weigh more |
| `change` | `loss_form` "change": `asinh((E_after - E_before) / scale)` | is progress a better target than a low absolute energy |
| `floor01` | `loss_floor_scale` 0.1 | do nearly settled bodies deserve more weight |
| `floor10` | `loss_floor_scale` 10 | or less |
| `cellweight` | `loss_body_weight` "cells": bodies weighted by their cell count | should large bodies count more in the batch mean |

Reading: the mean and the spread over the three seeds per arm; a difference counts when it exceeds the spread. The
benchmark of 2026-10-12 (reference-free: the force residual and the energy change on the shared state set, and the
rollouts) scores the final and best networks of every job on the same state set as the 2026-10-09 arms. Variants
that need new code and Anka's approval stay out of this wave: a force-residual term in the loss and a loss over the
whole step (all K queries, backpropagated through the committed states).

## Combination runs (Anka, 2026-10-13)

After the reference-free benchmark of the 60-epoch arms (results page `lido-benchmark-20261012`), Anka asked for
training runs of the best combination with 2 and 3 layers, and then for three changes to how they train:

- **No stop.** The 60-epoch runs were still improving (base loss 0.398 at 20 epochs, 0.371 at 60; L3ring1 0.428 to
  0.358), so the runs do not end: constant learning rate 1.4e-4 (`schedule_epochs` 1), `max_epochs` 400 as a
  formality, a checkpoint every 20 epochs pushed to the report branch (`checkpoint_interval` 20, `keep_epochs=all`).
- **Cooldown copies and a benchmark every 20 epochs.** A constant-rate checkpoint is noisy, so every 20 epochs a
  separate job copies the checkpoint and lowers the rate to 1e-6 over 5 epochs (the WSD schedule); the raw and the
  cooled network are both scored on the shared state set. `osmo/README.md` section 11.
- **Static scenes.** 10 percent of the training scenes are entirely at rest (`static_scene_fraction` 0.1: no drift,
  no body velocity, no deformation field, every free body resting, pinned bodies held), so the network learns to
  keep rest; `L2combo_nostatic` is the control without them.

**Restart of 2026-10-13 (Anka):** the learned translation of v7 and v8 read only the contact cells' embeddings, a
design detail never put to her ("the global translation is related to the global inertia and stiffness; we should
read all the tokens"). The nine runs were stopped after 8 to 15 hours; `L2combo_s73-combo` stays running as the
selective-token reference, and all nine arms restart with `translation_cells` "all" (every cell's embedding feeds
the head) under the tag `comboall`, report branches `osmo/<arm>_s<seed>-comboall`, the same follow-up rule.
At 22:15 UTC Anka reduced every wave to two seeds (73, 75) and at 22:35 UTC, the cluster being at capacity, to
one seed (73): the seed-76 and seed-75 jobs were cancelled; a further seed runs only on Anka's word.

**Added arm `L2combo_unitdir` (Anka, 2026-10-13, option 1 of the output-form question):** the correction's 21-vector
is normalised to length 1 per cell (`correction_direction` "unit"), so the displacement's magnitude is the step
head's alone; the squashed form of v1 to v8 (`raw / sqrt(1 + |raw|^2)`) still carries a norm of its own, so two
magnitudes multiplied. The step head starts at sigmoid(-5.3) = 0.005 of the cap, so a fresh network barely moves,
as the zero-initialised squash form did. LeCO's fuller form (RMS-normalised field, one adaptive log-scale per body)
Three seeds (73, 75, 76), 4 GPUs, tag `comboall`.

**Added arm `L2combo_lecoscale` (Anka, 2026-10-13, option 2, "meets Metamizer better"):** LeCO's output form,
`correction_direction` "body_rms": the squashed 21-vector field is normalised by its root-mean-square over the
body's cells (cells keep their relative lengths, the body's field has RMS 1), and the magnitude is ONE log step
length per body, reset to 0.25 x cap at each physical step and changed at every query by a pooled tanh controller
(growth and shrink rates 0.25), clamped between 0.001 x cap and the cap; the per-cell step head is unused. Two
seeds (73, 75) under Anka's rule of 2026-10-13 (a third only if the two disagree); 4 GPUs, tag `comboall`.
**Stopped on 2026-10-14 at epoch 10 and deleted** (code and configs): Anka reviewed the rule ("hacky": five
constants copied from LeCO, a change of at most a factor 1.28 per query, a fixed start of 0.25 x cap at every
step, so in 8 queries the length can only reach e^-2 to e^2 times the start, 0.0017 to 0.05 cells at the full cap
of 0.05 cells) and asked for the plain form below.

**Added arm `L2combo_globalnorm` (Anka, 2026-10-14, "output a plain global norm, no cap; a fixed upper bound limits
what the physics can do"):** `correction_direction` "global_norm": the raw 21-vector field is normalised to RMS 1
over the body's cells (eps 1e-3 only keeps the zero start defined) and ONE norm per body scales it, n_b = exp(w .
mean_b(y) + w0), the exp of a linear head on the body's mean cell embedding: positive, no upper bound, predicted
afresh at every query (no state, no reset, no growth or shrink rates, no clamp); w0 = log(`global_norm_start`),
0.005 cells, the value the old cap's ramp started at. `translation_mode` "lognorm": the translation read-out emits
4 numbers per body, a direction (normalised to length 1, 0 at the zero start) and the log of the increment's length,
t = exp(raw[3]) x direction, no cap (the "absolute" mode's cap was 4 x 0.05 cells). The validity check that
replaces the caps: `Step.commit` rejects a query whose energy is not finite for an object and keeps that object's
previous state (`batch.rejected` counts it). Everything else as `L2combo`; seed 73; 4 GPUs; tag `comboall`. Note
the confound against the other comboall arms: two changes at once (the cell norm and the translation cap), as Anka
asked ("全部去掉").

**Added arm `L2combo_globalnorm_trans` (Anka, 2026-10-14, "再试一个 global step length 吧, 做成 translation net 的一部分"):**
the same form with `global_norm_source` "translation": the body's log norm is one more column of the translation
module's read-out (5 columns in "lognorm" mode: direction, log translation length, log correction norm) instead of
a linear head on the body's mean cell embedding. The norm then comes from the attention pooling over the body's
cells, its kinematics and the two global layers over all bodies, and shares that representation with the
translation. Pinned bodies and bodies without tokens keep a norm (the column is not zeroed; the head's bias for a
body without tokens). The comparison `L2combo_globalnorm` against `L2combo_globalnorm_trans` is the "separated
against combined" question of 2026-10-14. Seed 73; 4 GPUs; tag `comboall`.

**Added arm `L2combo_globalnorm_query_slots` (Anka, 2026-10-15, "the body level is pooled... will it be better if
it's also using query variables"):** `global_norm_source` "query_slots": k = 4 learned query slots attend over the
body's cell embeddings (`network.query_slot_attention_pool`, segments = bodies) and the zero-initialised norm head
reads their k outputs (bias log(`global_norm_start`)). It separates query pooling from what `globalnorm_trans` adds
on top (the translation module's kinematic inputs, its cross-body layers and the shared read-out): the three
sources are mean pooling, query pooling, and the translation module. Everything else as `L2combo_globalnorm`
(capless translation included). Seed 73; 4 GPUs; tag `comboall`.

**Added arm `L2combo_cell_norm` (Anka, 2026-10-14, "the local mode of cell-update should also have a capless
version, i.e. a unit mode but is capless"):** `correction_direction` "cell_norm": the "unit" direction per cell
(length 1, eps 1e-3 keeps the zero start defined) with a per-cell length exp(step head), positive and unbounded;
the step head starts at zero weights and bias log(`cell_norm_start`), 0.005 cells. The per-cell counterpart of
"global_norm" (one norm per body); against `L2combo_unitdir` it removes only the cap and the sigmoid. With
`translation_mode` "lognorm" like the other capless arms, so the comparison is: unitdir (capped, per cell) against
cell_norm (capless, per cell) against globalnorm (capless, per body). Seed 73; 4 GPUs; tag `comboall`.

**Added arms `L2combo_contact_query_slots4` and `L2combo_contact_query_slots8` (Anka, 2026-10-14, "the learnable query variables
in the global translation module is a good idea ... try having a branch with learned slot query for contacts";
"why not try both 4 and 8"):** `contact_pooling` "query_slots": the contact encoder pools a cell's contact tokens with k
learned slot queries (`contact_query_slots` 4 or 8, width 64, 2 heads) that attend to the cell's tokens after
the existing token self-attention (`network.query_slot_attention_pool`, the Set Transformer's pooling by multihead
attention, the device the translation module's slot queries use per body); the k outputs are concatenated and
projected by the same zero-initialised linear to the 16 contact channels, so a fresh network's contact vector is
zero as before. The mean and the max are removed in this mode. About 24k (k = 4) or 41k (k = 8) parameters more;
no measurable time (at most 24 tokens per cell). Everything else as `L2combo` (caps included), so the comparison
at epoch 20 is against `L2combo` (-1.045), `L2combo_nostatic` (-1.052) and `L2combo_unitdir` (-1.080). The
default stays "meanmax". Seed 73; 4 GPUs each; tag `comboall`. Follow-ups if a slot arm wins by more than the
noise (0.02): a cell-dependent offset to the slots (the cell's own state shaping its question, as the body
kinematics do for the translation slots), a wider contact vector, and the same pooling in the pooled
global-norm head.

The combination: `context_window` ring1, `num_layers` 2 or 3, `contact_fusion` "add", the absolute translation
module reading all cells (`translation_cells` "all"), width 192, 6 heads, edge width 96 (the base sizes; `edge_hidden_dim` 96 in `configs/ablation_combo/L2combo_s73.json`, the text said 24 until 2026-10-15), the current loss (the loss ablation decides the loss
later), `gradient_input` "local" (Anka: much cheaper than the fusion gradient). Arms `L2combo`, `L3combo`,
`L2combo_nostatic`, seeds 73, 75, 76 (nine jobs; L3combo on 8 GPUs, the others on 4). Config set
`experiments/lido/configs/ablation_combo/`, tag `combo`, report branches `osmo/<arm>_s<seed>-combo`, cooldown
branches `osmo/<arm>_s<seed>-cool<N>`, benchmark branches `osmo/bench-<arm>_s<seed>-e<N>`.

Why these: on the shared benchmark states the residual left after 8 queries is 10.0 % for base (1 layer), 9.2 %
for 2 layers and 8.3 % for 3 layers at ring1, a monotone effect; a 2- or 3-layer network reaches base's 8-query
residual with 4 queries. ring2 equals 3-layer ring1 at twice the GPUs; face windows are worse at every depth;
w256, heads12 and edge48 do not help; contact "add" equals "concat" and is simpler; the scaled and absent
translation modules fail in rollouts. The best-validation checkpoints of the arms were mostly far worse than the
final ones on the benchmark (the 4-scene validation metric picked mid-training checkpoints), so the final
checkpoints are the ones to compare.
