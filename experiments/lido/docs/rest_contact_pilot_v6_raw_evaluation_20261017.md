# V6A and V6B frozen raw rest evaluation

Date: 2026-10-17. Both variants failed all 12 frozen quick settling gates. The primary baseline also failed all 12. Each run completed all 600 physical steps and 4,800 queries per scene. Completion does not mean survival or rest. No scene, input, threshold, protocol, or scoring rule changed.

Formal status remains **`inputs_not_ready`**. The reviewed Newton mapping, physical feasibility evidence, convergence runs, repeat checks, and full reference certificate are still missing. The initial O-scene audit explicitly says mechanical stability is not certified. An O-scene fall is an observed raw failure. It does not by itself prove a network-only cause. These results establish neither a valid fixture rejection nor a verified fix.

V6A changes the zero-target loss to `epsilon_log`. V6B also preserves normalized active directions instead of their raw sizes. Both use the fixed V6 recipe. The architecture and inference path remain unchanged. Neither trial gives a universal zero-update guarantee. See [the fixed paired plan](rest_contact_finetune_pilot_v6_20261017.md).

The table reports maximum cumulative COM travel in the fixed 1–2 second settling window. It takes the maximum across all world and support-relative traces. It is not final displacement. The unchanged travel allowance is 0.125 mm. The unchanged support-loss allowance is 10 ms. Every row below fails the settling gate.

| Scene | Primary travel mm | V6A travel mm | V6B travel mm | Primary ms/step | V6A ms/step | V6B ms/step |
|---|---:|---:|---:|---:|---:|---:|
| G01 | 1.205 | 22.507 | 25.300 | 143.535 | 140.678 | 140.000 |
| G02 | 2.212 | 25.316 | 25.510 | 133.975 | 147.330 | 155.487 |
| G03 | 10.426 | 1.261 | 22.848 | 135.396 | 155.590 | 146.576 |
| G04 | 3.939 | 13.877 | 16.375 | 131.186 | 138.027 | 132.799 |
| G05 | 3.171 | 30.388 | 29.798 | 204.376 | 133.128 | 130.091 |
| G06 | 4.129 | 18.843 | 17.248 | 127.609 | 141.342 | 145.397 |
| O01 | 8421.408 | 5289.297 | 5899.961 | 114.454 | 122.607 | 116.113 |
| O02 | 9789.344 | 10300.399 | 9718.636 | 113.277 | 115.176 | 111.374 |
| O03 | 6470.345 | 10501.088 | 10970.179 | 268.659 | 108.000 | 105.753 |
| O04 | 248741.463 | 12347.896 | 5658.454 | 163.667 | 171.155 | 186.552 |
| O05 | 280.202 | 2025.406 | 2533.381 | 151.139 | 148.096 | 143.222 |
| O06 | 289918.549 | 712559.823 | 5312.078 | 204.010 | 200.025 | 185.256 |

Mean runtime is 157.607 ms/step for the primary, 143.430 for V6A, and 141.552 for V6B. These are measured values only. The baseline used shared GPU load, so speed acceptance remains unqualified. The candidate checkpoint and input audits passed for both variants.

In the next table, each cell uses the order **primary / V6A / V6B**. Support loss is the maximum per trace in the settling window. Falls count the retained confirmed-fall records over the full run. Query inversions count individual query faults. Inverted states count committed physical states with `inverted_cells`. No run recorded a rejected nonfinite query. All invalid events, their first and last steps, and all fault rows remain in the linked JSON.

| Scene | Support loss ms | Confirmed falls | Query inversions | Inverted committed states |
|---|---:|---:|---:|---:|
| G01 | 1000.000 / 0.000 / 0.000 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G02 | 633.333 / 0.000 / 0.000 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G03 | 0.000 / 0.000 / 26.667 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G04 | 43.333 / 0.000 / 0.000 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G05 | 0.000 / 0.000 / 0.000 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G06 | 10.000 / 0.000 / 0.000 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| O01 | 1000.000 / 1000.000 / 1000.000 | 1 / 1 / 1 | 0 / 83 / 76 | 0 / 9 / 8 |
| O02 | 1000.000 / 1000.000 / 1000.000 | 1 / 1 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| O03 | 1000.000 / 1000.000 / 1000.000 | 1 / 1 / 1 | 64 / 319 / 203 | 6 / 39 / 24 |
| O04 | 1000.000 / 980.000 / 996.667 | 1 / 2 / 2 | 4342 / 4515 / 4517 | 542 / 564 / 565 |
| O05 | 700.000 / 1000.000 / 1000.000 | 1 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| O06 | 1000.000 / 1000.000 / 1000.000 | 3 / 3 / 3 | 3656 / 4500 / 4499 | 453 / 563 / 563 |

All G scenes remain above the travel limit. V6A lowers G03 travel, but it still fails. V6B also loses G03 support for 26.667 ms. Both variants show severe motion or contact loss in the O scenes. V6B O05 has no confirmed-fall event, but it still fails travel and support. No failed row was removed or replaced.

The independent physical checks used four private held-out draws, two models per draw, 120 steps, and eight queries per step. All 16 rows completed and stayed finite. Each model pair used identical initial tensors. These checks have no rest-pass threshold. They are separate from the frozen benchmark.

| Private draw | Start | Primary for A path mm | V6A path mm | Primary for B path mm | V6B path mm |
|---|---|---:|---:|---:|---:|
| 8010170000 | balanced | 7.391 | 5.478 | 7.025 | 5.188 |
| 8010170001 | undeformed | 178.994 | 7.171 | 175.451 | 6.179 |
| 8010170002 | balanced | 109.565 | 8.132 | 109.424 | 8.400 |
| 8010170003 | undeformed | 191.818 | 66.403 | 187.378 | 66.889 |

The two balanced rows improve by about 26% and 92% against each run’s primary. Their remaining motion is not static rest. The repeated primary paths also vary across runs. Do not treat small differences between variants as exact.

Physical-pair mean runtime was 103.801 / 105.034 ms per step for primary / V6A and 109.695 / 108.468 for primary / V6B. The pairs overlapped on host CPU. Neither GPU had an outside compute process. V6B released its physical claim at 04:00:59.215763 UTC; V6A released at 04:01:18.174950 UTC. The full claim times were 133.780 s and 127.987 s, respectively.

The raw runs used four fixed shards and the reviewed 1,200-second whole-allocation cap. Each prospective reservation was 4,800 GPU-seconds. Both caps fit before the 04:50 UTC campaign stop. All four holders exited with code zero and were reaped after each run. No owned work from these raw runs remains.

| Raw run | Allocation requested UTC | All four claims released UTC | Wall upper bound s | Load samples | Flagged outside samples |
|---|---|---|---:|---:|---:|
| V6A | 2026-10-17T04:01:59.075657+00:00 | 2026-10-17T04:06:43.831645+00:00 | 284.756 | 55 | 1 |
| V6B | 2026-10-17T04:07:17.307502+00:00 | 2026-10-17T04:12:18.547395+00:00 | 301.240 | 58 | 0 |

Both launches found all four GPUs idle. V6A has one terminal outside-process flag for PID 1965175, with process name `[No data]`. Earlier samples identify that same PID as the campaign’s GPU1 worker. This suggests an exit-time classification race. The original flag is retained. V6B has no outside-process flag. Both runs have zero monitor errors.

All frozen input checks passed before and after execution. Solver and scorer identities remained unchanged within each run. Actual checkpoint bytes matched the final training summaries before and after use. Main HEAD stayed fixed. The only source differences from the primary-plus-fusion baseline are the three training/private-evaluation helpers listed in the comparison JSON. Inference source is identical.

| Identity | SHA256 or commit |
|---|---|
| Main HEAD | `f5faf715a943101be5dd060e3391c8017754c159` |
| Full V6 training/evaluation source | `0318d42c37546e0888ed0e30ed4e0c7a29dbb34031d45d3241aa840e61366b11` |
| Raw runner source identity | `801728b4ef113917506dc0ac2be8df51c92eb822271460868bd7e225f84563d4` |
| Inference source | `b544594fdfc2764f5719e385a66169b5e3469843f872287865041491a086afc6` |
| Scorer source | `a6fae9097b401dfdaa25093414680bcce4696bbe238f60b8adea42d439c4a28a` |
| Frozen manifest | `8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e` |
| Primary checkpoint | `46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b` |
| V6A checkpoint | `9220ff98e56348159319d9e47bb301084cc2d8b34cb062383b011a220ee71e2e` |
| V6B checkpoint | `f4e6ec8c9a73f097afa1914aa3cb8e8f27eacfed9934e0cbe0f9b1f1e5549f30` |

Detailed evidence: [V6A raw comparison](../../../generated/rest_contact_fix_20261016/primary_fusion_vs_pilot_v6a_raw_quick_comparison.json), [V6B raw comparison](../../../generated/rest_contact_fix_20261016/primary_fusion_vs_pilot_v6b_raw_quick_comparison.json), [V6A physical pair](../../../generated/rest_contact_fix_20261016/heldout_physical_v6a_summary_report.json), and [V6B physical pair](../../../generated/rest_contact_fix_20261016/heldout_physical_v6b_summary_report.json). The allocation records contain every GPU request, ready, and release interval: [V6A](../../../generated/rest_contact_fix_20261016/pilot_v6a_raw_quick_20261017_allocation.json) and [V6B](../../../generated/rest_contact_fix_20261016/pilot_v6b_raw_quick_20261017_allocation.json).

The separate [accuracy evaluation](rest_contact_v6_accuracy_20261017.md) is complete. Both variants exceed both 4.5% force limits. V6A survives 12/12 rollouts but fails penetration eligibility. V6B survives 11/12 and also fails eligibility. Neither variant is an accepted fix.
