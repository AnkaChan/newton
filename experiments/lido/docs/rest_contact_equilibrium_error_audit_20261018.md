# Equilibrium data and error audit

Date: 2026-10-18. This audit reads saved records only. It runs no model,
training, or GPU job. Frozen benchmark inputs and primary weights stay
unchanged.

The held-out equilibrium errors decreased in V5 and both V6 variants.
The failed rest benchmark does not mean that these models learned nothing.
It also does not show that longer fine-tuning cannot work. The runs were
short pilots. They did not establish convergence.

## Data used for fine-tuning

All files below are under `generated/rest_contact_fix_20261016/`.
Each later trial keeps the earlier pools. V5, V6A, and V6B use the same five
dataset hashes. They each restart from the unchanged primary checkpoint.

| First used | Dataset file | Accepted train / held-out sources | Coverage |
|---|---|---:|---|
| V1 | `equilibrium_pilot_v1.pt` | 48 / 12 bodies | 1–8 cells. Free, plane-supported, and pinned bodies. |
| V2 | `equilibrium_mixed_v2.pt` | 48 / 12 groups | 224 / 56 bodies. Groups of 2, 4, or 8 separated bodies; 2–64 cells per body. No body-to-body contact. |
| V3 | `equilibrium_incremental_v3.pt` | 92 / 24 query objectives | Original single and mixed sources, with physical velocity and position perturbations. Four failed training solves remain recorded. |
| V3 | `equilibrium_coupled_incremental_v3.pt` | 9 / 1 groups | Two- and three-body contacts. Accepted bodies have 4 or 8 cells. Twenty failed groups remain recorded. |
| V4 | `trajectory_v4_replay_qualified/dataset.pt` | 98 / 20 query objectives | All 16 training and 4 held-out source draws contribute. Training bodies have 80–378 cells; held-out bodies have 80–270. |

The trajectory pool comes from independent training scene draws. Primary
and V3 drivers supply captured states at steps 1, 2, 4, 8, 16, and 32.
The records retain all 240 planned IDs: 118 accepted targets, 64 failed
solves, and 58 missing captures after collection failure. Frozen benchmark
states are not training inputs.

Single-body targets pass native float64 balance and static-tangent checks.
Mixed groups use those per-body static solves and check the group residual.
The later three pools solve one fixed physical query objective. They do not
certify stable physical rest. All accepted coupled groups retain failed
static-stability labels. Trajectory targets also lack static-stability
qualification. The empty strict-static coupled pool is not used.

Training mixes solved targets, nearby perturbed states, and predictor
states. It also preserves primary-model behavior on active training scenes.
The V5 and V6 runs use 6144 active-preservation updates and 2048 supervised
updates. Only 777 updates start at an equilibrium target and apply the
direct raw-zero term. Eight queries in a supervised chain produce one
optimizer update.

## Measured error on the same held-out targets

Each comparison pairs the same source and history setting before and after
training. The initial position equals the stored target. We exclude
perturbed and predictor cases from the equilibrium table.

The first metric is the RMS nodal position change after one fused query.
The second is RMS position error against the target after eight committed
queries. Both use solver cell units. Each case gives equal weight to its
nodes, including pins. The reported mean gives equal weight to each case
and history row. It is not a mass-weighted or equal-body mean.

V6B gives these results:

| Pool | Equilibrium rows | First query: primary → V6B | Reduction | Eight queries: primary → V6B | Reduction |
|---|---:|---:|---:|---:|---:|
| Single | 24 | 4.44570e-4 → 6.84251e-5 | 84.6% | 1.04697e-2 → 1.21655e-3 | 88.4% |
| Mixed | 24 | 1.54795e-4 → 3.63430e-5 | 76.5% | 4.94359e-4 → 9.55410e-5 | 80.7% |
| Incremental | 48 | 9.46697e-4 → 1.06432e-4 | 88.8% | 8.46689e-3 → 1.31949e-3 | 84.4% |
| Coupled | 2 | 2.83758e-4 → 3.84529e-5 | 86.4% | 5.48331e-3 → 1.46148e-4 | 97.3% |
| Trajectory | 40 | 1.32983e-5 → 1.16555e-5 | 12.4% | 3.48054e-5 → 2.41483e-5 | 30.6% |

The two coupled rows come from one source with two history settings.
The 40 trajectory rows come from 20 targets and only four source draws.
These row counts are not independent scene counts.

V5 first-query errors fall by 86.2%, 74.9%, 87.0%, 86.5%, and 42.7% in the
same pool order. V6A reductions are 84.6%, 76.5%, 88.4%, 86.6%, and 14.1%.
Each percentage uses that trial's own primary measurement. Repeated
primary measurements differ slightly in some pools.

V3 reduces first-query means by 97.9–99.2% across its four pools. Its
eight-query reductions are 98.5–99.9%. Its physical rest and accuracy tests
still fail. This is direct evidence that a better fixed-query target score
does not by itself establish stable physical contact.

The [endpoint plot](../../../generated/rest_contact_fix_20261016/equilibrium_error_endpoints_20261018.png)
shows both query metrics for V5, V6A, and V6B. It contains only two
measurements per line. The connecting lines are not validation curves.

## Separate outputs and limits

Lower fused error does not mean that both output heads improve. V6B's mean
first-query translation measure increases in two pools:

- Mixed: 4.66594e-6 → 7.61680e-6 cells, an increase of 63.2%.
- Trajectory: 2.21571e-6 → 3.87672e-6 cells, an increase of 75.0%.

This translation measure is the mean of each case's largest body centroid
target shift. It is not the eight-query COM error. The shape measure is
RMS proposed modal magnitude. Neither measure is an additive component of
the fused position RMS. All V6B equilibrium cases are finite and unrejected.

The stored target displacement is exactly zero at the start. The fresh
float32 force residual is not zero. The certificates apply to the float64
solve within tolerance. These tests therefore do not establish a universal
zero-residual invariant. The eight queries keep one objective fixed and
do not advance physical time. Stable physical contact remains a separate,
failed requirement.

## What the duration evidence shows

V5, V6A, and V6B train for about 15.2, 16.2, and 15.8 minutes. Their learning
rate falls from 6e-6 to 6e-7 over 8192 optimizer updates. Validation runs
only before and after training. There is no fixed training-set or held-out
error curve at intermediate checkpoints.

Sampled late equilibrium training losses still decrease. The sampled cases
and pool mix change, so those losses neither prove a plateau nor predict
the benefit of more training. The saved checkpoints failed the task. The
records do not reject longer fine-tuning as a method.

The held-out pools were used repeatedly during development. They are
development validation sets, not untouched final tests.

A training-duration study should measure a fixed training subset and a
fixed held-out subset at regular checkpoints. It should report shape,
translation, fused one-query error, eight-query target error, and worst-body
errors separately. It should retain active accuracy and physical rollout
checks. This audit does not launch that study or extend the campaign budget.

Evidence:

- [Paired errors for all trials](../../../generated/rest_contact_fix_20261016/equilibrium_error_audit_20261018.md).
- [Duration audit](../../../generated/rest_contact_fix_20261016/training_duration_audit_20261018.json).
- [Metric implementation](../equilibrium_finetune.py#L512).
- [Full campaign result](rest_contact_fix_campaign_20261017.md).
