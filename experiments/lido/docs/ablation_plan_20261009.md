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
