# Pilot v4: frozen raw quick rest evaluation

2026-10-17. V4 completed all 12 scenes and passed none of the frozen settling
gates. Each scene ran 600 physical steps and 4800 committed queries. The primary
with the same inference source also passed none. All six ground scenes had
more COM travel with V4. V4 does not fix ghost sliding.

Formal status remains `inputs_not_ready`, with `benchmark_qualified: false`.
Independent reference qualification is pending. These are raw frozen scorer
results, not a formal benchmark pass. No scene, input, threshold, query budget,
scorer rule, or physical-step protocol changed. No scene was rerun.

| Scene | Primary travel [mm] | V4 travel [mm] | Primary wall/step [ms] | V4 wall/step [ms] |
| --- | ---: | ---: | ---: | ---: |
| G01 | 1.205 | 1.412 | 143.54 | 140.19 |
| G02 | 2.212 | 2.313 | 133.97 | 414.95 |
| G03 | 10.426 | 10.518 | 135.40 | 135.48 |
| G04 | 3.939 | 4.279 | 131.19 | 134.23 |
| G05 | 3.171 | 3.404 | 204.38 | 131.15 |
| G06 | 4.129 | 4.441 | 127.61 | 179.51 |
| O01 | 8421.408 | 8615.797 | 114.45 | 110.35 |
| O02 | 9789.344 | 9767.984 | 113.28 | 112.06 |
| O03 | 6470.345 | 8709.091 | 268.66 | 112.65 |
| O04 | 248741.463 | 68136.127 | 163.67 | 166.88 |
| O05 | 280.202 | 279.853 | 151.14 | 142.27 |
| O06 | 289918.549 | 272437.107 | 204.01 | 200.35 |

Travel is the largest cumulative COM path across world and relative traces.
It is not final net displacement. The frozen window uses intervals 301--600
with anchor 300. The movement limit is 0.125 mm. The support-loss limit is
10 ms. V4's maximum support losses for G01--G06 are 1000, 723.3, 0, 70, 0,
and 10 ms. Object-scene maxima are 1000 ms, except O05 at 870 ms.

V4 records confirmed falls in all six object scenes. O06 has two confirmed
fall records. It records committed query inversions in O03, O04, and O06:
1, 4353, and 4091 records. All faults, failed gates, traces, and scene rows
remain available. No unfinished scene or query was omitted.

Measured mean scene wall time is 165.006 ms/step for V4 and 157.607 for the
primary, a raw increase of 4.69%. This does not establish a speed regression
or pass. Both runs had shared GPU load. V4 recorded outside jobs in 58 of 89
five-second samples. The initial outside job used GPU1. It ended during the
run. Five-second sampling can miss shorter jobs. Scene wall time includes
queries, validity checks, scoring, trace writes, advance, and scene overhead.

The coordinator approved shared load before launch. Four separate shells used
the required claim script. The 1200-second clock started before the first
claim, at 02:59:54 UTC. The four fixed shards ran unchanged. All claims were
released by 03:07:39.961299 UTC, after final audits. The observed allocation
upper bound is 465.731 s. No outside process was stopped. A prospective
4800-GPU-second reservation was recorded. The conservative campaign stop
remains 04:50 UTC; this is not a formal OSMO reservation.

The primary SHA256 stays
`46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
V4 SHA256 is
`fd66517d5ec193d0adaf6adf26b93caa55d534fd03adf6d2d93bca72e0a3e21a`.
Before-and-after frozen input, checkpoint, scorer, and runtime-source checks
all pass. No integrity error occurred. Full runtime source is
`947bad8d0a1ba845620303c1bcb9925e848aba44425194df8341ba5a6523c5f1`.
Inference source matches the primary comparison, `b544594f...`.
Only three independent training/data/evaluation helpers differ in the full
source set: `equilibrium_closed_loop.py`, `equilibrium_finetune.py`, and
`equilibrium_trajectory_data.py`. Scorer identity stays `a6fae909...`.
A separate HEAD record was made during the run, not before launch; it is not
a prelaunch attestation. The exact runtime files have before-and-after audits.

At this note's creation, V4's separate reference-free A/B evaluation is running.
This rest result supplies no 4.5% force-error or rollout-survival claim. That
evaluation must keep both 192-state passes, all 12 rollouts, and their gates.

Records are under `generated/rest_contact_fix_20261016/`:

- `primary_fusion_vs_pilot_v4_raw_quick_comparison.json` keeps all 12 comparison
  rows, faults, support losses, runtimes, and exact source identities.
- `pilot_v4_raw_quick_20261017/` keeps worker summaries and committed traces.
- `pilot_v4_raw_quick_20261017_run_record/` keeps input checks and GPU samples.
- `pilot_v4_raw_quick_20261017_allocation.json` keeps the reservation and each
  claim request, acquisition, and release event.

The baseline record is
[the primary/v3 evaluation](rest_contact_fix_evaluation_20261017.md).
