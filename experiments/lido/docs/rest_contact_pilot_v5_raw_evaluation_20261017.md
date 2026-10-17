# Pilot v5: frozen raw quick rest evaluation

2026-10-17. V5 completed all 12 scenes and passed none of the frozen settling gates. Each scene ran 600 physical steps and 4800 queries. The primary with the same inference files also passed none. Five of six ground scenes had more travel with V5. All six object scenes recorded falls. V5 does not fix ghost sliding.

Formal status remains `inputs_not_ready`, with `benchmark_qualified: false`. Independent reference qualification is pending. These are raw frozen scorer results. No scene, input, threshold, scorer rule, or protocol changed. No scene was rerun.

| Scene | Primary travel [mm] | V5 travel [mm] | Primary wall/step [ms] | V5 wall/step [ms] |
| --- | ---: | ---: | ---: | ---: |
| G01 | 1.205 | 42.822 | 143.54 | 138.37 |
| G02 | 2.212 | 10.452 | 133.97 | 137.45 |
| G03 | 10.426 | 0.647 | 135.40 | 150.73 |
| G04 | 3.939 | 28.047 | 131.19 | 140.71 |
| G05 | 3.171 | 23.060 | 204.38 | 128.73 |
| G06 | 4.129 | 11.225 | 127.61 | 130.77 |
| O01 | 8421.408 | 6969.611 | 114.45 | 116.59 |
| O02 | 9789.344 | 9899.385 | 113.28 | 115.79 |
| O03 | 6470.345 | 10276.886 | 268.66 | 104.71 |
| O04 | 248741.463 | 7036415.030 | 163.67 | 145.17 |
| O05 | 280.202 | 537.280 | 151.14 | 141.50 |
| O06 | 289918.549 | 611107.271 | 204.01 | 180.11 |

Travel is the largest cumulative COM path across world and relative traces. It is not final net displacement. The frozen window uses intervals 301–600 with anchor 300. The movement limit is 0.125 mm. The support-loss limit is 10 ms. All six V5 ground cases have zero support-loss time, but fail the movement limit. Object support loss is 1000 ms, except O05 at 906.7 ms.

All fault records remain available. O01, O03, O04, and O06 have 37, 143, 3904, and 4174 committed query inversion records. O06 also has 48 rejected nonfinite query records. O04 has two confirmed fall records; O06 has four. Completing 600 steps is not a stability pass.

Measured mean scene wall time is 135.887 ms/step for V5 and 157.607 for the primary, a raw decrease of 13.78%. This is not a qualified speed gain. The primary run had outside GPU load. V5 had no outside job in 52 five-second samples. Sampling can miss shorter jobs. Scene wall time includes queries, validity checks, scoring, trace writes, advance, and scene overhead.

The four fixed shards used four required claim-script shells. The 1200-second clock started before the first claim at 03:31:39.404285 UTC. All claims were released by 03:36:10.046030 UTC. The allocation took 270.642 s. The launcher recorded a prospective 4800-GPU-second reservation, each claim interval, and GPU load. This is a local record, not a formal OSMO reservation. The conservative hard stop remains 04:50 UTC.

The earlier independent physical pair completed all eight rows. Each row ran 120 steps and 960 queries from four fixed private starts. All paired initial tensors matched. Its wrapper, source, input, and checkpoint audits passed. No outside job appeared in 26 samples. The full claim took 131.188 s.

| Private start | Primary path [mm] | V5 path [mm] | Primary solver/step [ms] | V5 solver/step [ms] |
| --- | ---: | ---: | ---: | ---: |
| 0: balanced | 7.480 | 3.355 | 108.43 | 106.56 |
| 1: undeformed | 173.296 | 7.102 | 106.79 | 106.95 |
| 2: balanced | 109.375 | 7.981 | 107.38 | 107.04 |
| 3: undeformed | 190.358 | 66.564 | 106.61 | 106.88 |

The two balanced private paths fell by 55.1% and 92.7%. This did not transfer to a frozen rest pass. The first balanced candidate still ended at 0.01638 m/s RMS velocity with three contacts. Its primary ended at 0.00784 m/s with ten contacts. Repeated primary paths also varied between the V4 and V5 physical evaluations: the first balanced path changed from 6.921 to 7.480 mm despite the same initial tensor hash. These rows do not prove a universal zero update or static rest.

The primary SHA256 remains `46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`. V5 SHA256 is `cda324ef9e08f3ab170959a14e8cc95a2594f2a63908474f7823328bdc6eb071`. All frozen input, checkpoint, scorer, and runtime-source audits pass before and after the raw run. The launcher post-audit also passes. There is no integrity error.

Raw runtime source is `5c87e6003c25a3cd66755ff846bc1de0aa5354090280caba207a40ebae93efce`. Inference files match the primary comparison, `b544594f...`. Only `equilibrium_closed_loop.py`, `equilibrium_finetune.py`, and `equilibrium_trajectory_data.py` differ in the broader source set. Scorer identity remains `a6fae909...`. HEAD `427be74d6a3e11c5b4f4d10434f4286d4bfa67ca` was recorded before and after and stayed unchanged.

At this note’s creation, V5 reference-free A/B evaluation is running. This note makes no 4.5% force-error or 12-of-12 rollout claim. Both 192-state passes and all 12 rollouts remain required.

Records are under `generated/rest_contact_fix_20261016/`:

- `primary_fusion_vs_pilot_v5_raw_quick_comparison.json` retains all comparison rows and faults.
- `pilot_v5_raw_quick_20261017/` retains worker summaries and committed traces.
- `pilot_v5_raw_quick_20261017_run_record/` retains input audits and GPU samples.
- `pilot_v5_raw_quick_20261017_allocation.json` retains all claim and budget records.
- `heldout_physical_v5_summary_report.json` retains the independent physical comparison.

The baseline is documented in [the primary/v3 evaluation](rest_contact_fix_evaluation_20261017.md).
