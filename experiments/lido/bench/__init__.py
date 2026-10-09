# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""LIDO evaluation benchmark (design: `experiments/lido/docs/benchmark_design_20261008.md`, approved 2026-10-08).

The benchmark ranks checkpoints of the same method by per-step accuracy on frozen held-out states. It runs once
after a training run, on the checkpoints the owner names. The method itself is not changed by anything here.

Data flow, in the order the CLI runs it (`python -m experiments.lido.bench`):

1. build-states (`states.py`, `scene_sets.py`, `reference.py`). The 32 held-out scenes of `scene_sets` are rolled
   by two alternating driver checkpoints. At the harvest steps the state of the scene is saved as a record
   (`state_NNNN.pt`). For every record the reference solver computes `x*`, LIDO's own fixed point in float64 on a
   twin of the float32 problem, with a certificate (`schema.ReferenceCertificate`) and the float32 floors. The
   `manifest.json` (`schema.Manifest`) lists every record with its hashes, the drivers, the configs and the device.
2. run (`tier_states.py`, `tier_rollout.py`). Per checkpoint: tier A loads every record, restores the state and runs
   K = 1, 2, 4, 8 queries from the start candidate, in two passes (A1 cleared history, A2 the driver's history), and
   measures the position ratio `rho_K`, the energy fraction `r_K` and the residual ratio `nu_K` against `x*`. Tier B
   rolls the 32 scenes from placement for 300 steps and records survival and the scene metrics. The speed and beam
   tools of the package are reused as they are and reported, not ranked. The drift guard re-checks `x*` before any
   scoring. Results go to `<out>/<checkpoint>/checkpoint.json` (`schema.CheckpointResult`).
3. compare (`stats.py`). The per-state scores are aggregated to the headline `S` (mean of `log10 rho_8` per size
   class, then over the classes), with stratified cluster-bootstrap intervals by scene, the paired matrix over all
   checkpoint pairs, the Holm marks, the repeatability floor `R` and the ranking. The result is one
   `benchmark.json` (`schema.BenchmarkResult`).
4. report (`site.py`). One `index.html` built from `benchmark.json`: the headline table, one table per tier, the
   excluded states and the compare matrix, with links to the raw files.

Module map: `schema` the dataclasses and their JSON; `scene_sets` the frozen scene specification; `reference` the
float64 reference solver; `states` the harvest, the records, the manifest and the drift guard; `tier_states` tier A;
`tier_rollout` tier B; `tools` the reused beam tool (tier D) and the speed tool's note; `stats` the aggregation and
the statistics; `site` the page; `cli` the subcommands.
"""
