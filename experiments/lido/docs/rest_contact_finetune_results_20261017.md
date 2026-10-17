# NIO fine-tuning results

Date: 2026-10-17. Status: ongoing. No verified fix yet.

Anka approved fine-tuning, OSMO, and autonomous work. OSMO access failed from
this VM. All runs below use local L40 GPUs. No push or OSMO job occurred.
The primary checkpoint bytes and frozen benchmark inputs remain unchanged.

## Pilot v1

Pilot v1 used 48 certified training states and 12 separate held-out states.
It trained both learned proposals and the fused position. Active teacher
replay preserved general behavior. The 2048-update run took 103.05 seconds,
including held-out checks. Its checkpoint hash is
`84564d7bf981f636356c713e73da64bf4b2d819e64c68a41999cda4c4b501fd0`.

| Check | Primary | Pilot v1 |
|---|---:|---:|
| Held-out equilibrium: mean first update [cells] | 0.00044457 | 0.00005674 |
| Held-out equilibrium: mean position error after 8 queries [cells] | 0.01046881 | 0.00125927 |
| Small input change: mean input error [cells] | 0.00009115 | 0.00009115 |
| Small input change: mean error after 8 queries [cells] | 0.01064480 | 0.00076540 |
| Reference-free A1 remaining force after 8 queries | 4.54684677% | 4.36306116% |
| Reference-free A2 remaining force after 8 queries | 4.50577860% | 4.31069630% |
| Reference-free rollout survival | 12/12 | 12/12 |
| Full reference-free eligibility | false | true |
| Reference-free rollout time [ms/step] | 142.083* | 138.788* |
| G01 raw quick COM travel [mm/body] | 1.177–1.201 | 5.573–5.630 |
| G01 maximum support loss [ms/body] | 306.7–1000 | 86.7–163.3 |
| G01 wall time [ms/step] | 144.84* | 134.91* |

The rest limits are 0.125 mm and 10 ms. Both G01 runs fail. Both keep formal
status `inputs_not_ready`, because reference qualification remains pending.
Only G01 was requested in these two diagnostic runs. The other 11 scene rows
remain visible as not requested. These are not full-suite results.

The candidate improves local tests and force accuracy. It still amplifies
small input errors and worsens contact drift. Reject it as a fix.

`*` Timing is preliminary. Other GPUs were busy during the G01 pair. An
external job also shared the baseline GPU late in its rollout run. Do not
claim a speed improvement. Run clean comparisons before speed acceptance.

## Cause evidence

G01 contains four headings. Pilot v1 moves almost the same way in each
body's local frame: net x travel is 5.23–5.25 mm and net z travel is
−1.47 to −1.49 mm during the scored second. Horizontal paths are over 99.7%
straight. Vertical net travel is small. This supports a learned direction
bias; it is not mainly vertical bounce.

The primary often loses all normal contact load at only a few micrometres
of clearance. Pilot v1 restores support more often but still slides while
supported. Support recovery alone does not fix drift. The saved traces do
not contain full residual tensors, so they do not prove force balance.

Native friction is smoothed. Its force and contact damping force are zero
at zero slip. The equilibrium certificate includes both. Energy alone is
not a balance certificate, because the friction normal load is detached.

The first data pool has only single bodies. The global head mixes body
information. Physical stepping also turns position error into velocity and
changes the next query objective. These are concrete coverage gaps.

## Pilot v2

See [the fixed v2 protocol](rest_contact_finetune_pilot_v2_20261017.md).
It adds mixed bodies, larger supported boxes, contact damping, and stronger
small-displacement supervision. It starts from the primary checkpoint.
Training completed after 8192 updates. It took 504.39 seconds, including
held-out checks. The new checkpoint hash is
`513828f0a679756607aad7460f6a95ac4c5ed8cbaaed2b53301b74861f38e8f3`.

| Independent held-out check [cells] | Primary | Pilot v2 |
|---|---:|---:|
| Single bodies: mean first update at equilibrium | 0.00044457 | 0.00001847 |
| Single bodies: mean error after 8 queries at equilibrium | 0.01046881 | 0.00081509 |
| Single bodies: mean error after 8 queries from small noise | 0.01064480 | 0.00066073 |
| Mixed bodies: mean first update at equilibrium | 0.00015484 | 0.00001021 |
| Mixed bodies: mean error after 8 queries at equilibrium | 0.00049366 | 0.00003342 |
| Mixed bodies: mean error after 8 queries from small noise | 0.00048062 | 0.00005834 |

The saved committed states were finite. The old report did not check raw
nonfinite proposals that commit could reject. The first update fell by 24.1 times
for single bodies and 15.2 times for mixed bodies. This is useful progress,
but it is not a stability guarantee. One held-out free body still reaches
0.01035 cells of error after 8 queries with history. Single-body noise
starts at 0.00009115 cells on average, so that set still amplifies error.
The full raw quick comparison is complete. Both primary and v2 failed all
12 scenes. G01 maximum travel increased from 1.216 mm to 10.815 mm.
V2 removed support loss in the six ground scenes, but all six still slid.
O04 and O06 also had committed inversions. O06 rejected 1273 nonfinite
queries. Keep these failures in the record. V2 is not a fix.

Mean measured quick-run cost was 152.795 ms/step for primary and
161.016 ms/step for v2. Outside jobs shared the GPUs in both runs.
These timings do not qualify a speed comparison. All input, checkpoint,
scorer, and source checks passed. Formal status stays `inputs_not_ready`.
The reference-free accuracy check is pending.

## Next data coverage check

The existing pools use zero physical velocity. Query noise changes the
candidate but not the physical state. A separate CPU prototype solved 12
small incremental states with nonzero physical velocity. All 12 passed a
fresh native residual check. The largest residual was 1.23e-10 in float64
and 8.84e-6 after float32 reconstruction. Supported cases included friction
and contact damping. The prototype did not alter either existing dataset.

The mixed predictor also changes only one body's candidate. On one
independent eight-body training scene, changing all bodies to their actual
predictor increased the input residual norm by 14.15 times. This identifies
a coverage gap. It does not measure network performance or prove the cause.

## Records

Detailed outputs are under `generated/rest_contact_fix_20261016/`. The
first pilot uses `finetune_pilot_v1/`. Its paired single-scene outputs use
`primary_G01_diagnostic_20261017/` and `pilot_v1_G01_diagnostic_20261017/`.
Supplementary motion analysis is
`G01_primary_vs_pilot_v1_motion_analysis.json`.

The primary eligibility mismatch with the older report is recorded in
[the recheck](rest_contact_accuracy_primary_recheck_20261017.md).
Keep the original penetration gate. The shared-workspace files outside this
task stay unchanged.
