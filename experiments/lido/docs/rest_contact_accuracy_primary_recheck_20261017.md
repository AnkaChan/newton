# Primary accuracy recheck, 2026-10-17

The fresh primary run kept all 12 rollouts alive. It failed the existing
benchmark eligibility check. This is not a change to a threshold.

| Measure | Historical primary | Fresh primary |
| --- | ---: | ---: |
| A1 force error after 8 queries | 4.5406997% | 4.5468468% |
| A2 force error after 8 queries | 4.4952659% | 4.5057786% |
| A states per pass | 192 | 192 |
| Failed A states | 0 | 0 |
| B rollouts survived | 12/12 | 12/12 |
| B eligibility | true | false |
| Peak penetration, all sampled candidates | 2.6894474 radii | 4.9588852 radii |
| Peak penetration after committed queries | 0.8114116 radii | 2.9266753 radii |
| Recorded B time per step | 128.4936 ms | 142.0827 ms, shared load |

The fresh speed number cannot support speed acceptance. An external process
started on the claimed GPU near the final rollout. The primary held the
`nio-rest-fix-astra` exclusive claim on physical GPU 1. PID 1771156 started
at 00:42:21 UTC on the same GPU. No external process was stopped. The claim
was released when the run ended. Repeat B with an idle GPU before making a
speed claim. Keep all 12 scenes, 300 steps, and 8 queries per step.

## Eligibility drift

`bench/stats.py:eligible` requires `penetration_max_r < 3` for every scene.
`bench/tier_rollout.py:rollout_scene` measures this maximum at step start
and after the eight committed queries. Survival uses separate guards.
Thus 12/12 survival does not imply eligibility.

Two fresh scenes exceeded the eligibility limit:

| Scene | Regime | Historical peak | Fresh peak | Fresh committed peak |
| --- | --- | ---: | ---: | ---: |
| 0 | training | 1.8273227 | 4.0659046 | 2.9266753 |
| 9 | training | 1.8599689 | 4.9588852 | 1.6556532 |

Both use master seed 20261008. Their scene seeds are 0 and 9. Both use the
manifest base configuration with only `scene_cells=8000`. The manifest
lists 8460 cells and 20 bodies for scene 0. It lists 8792 cells and 21
bodies for scene 9. The quick B protocol used scenes 0 through 11, with
300 steps and 8 queries per step, in both runs.

The historical and fresh reports have the same checkpoint hash, state-set
hash, manifest hash, L40 device type, Torch 2.11.0+cu128 version, and run
flags. Both use the trained translation, solver `auto`, and deterministic
physics. The historical code commit is
`c5266b1cf4625e0af9b70b1e5cf007a8a4ec9f2d`. The fresh report records
`f795a9cbc87641edc21d33bf9f5a02464bb178a4` and ran with the local proposal
graph exposure changes.

A source comparison found no change to the A/B protocol, scene sampler,
base configuration, physics, fusion, network, or translation module.
The Step changes add default-off C0/S0 paths and proposal graph outputs.
The augmentation change bounds its interpolation-table cache. Its field
formula is unchanged. These observations do not establish the cause.

The reports do not retain B initial tensors or all native library
versions. Matching seeds and configuration do not prove bitwise equality
of the two rollout trajectories. Numerical repeatability remains an open
hypothesis. The late external GPU job explains a timing limit, not the
earlier penetration drift. A clean repeat must precede a cause claim.

## Input identity

The primary checkpoint SHA256 stayed unchanged before and after the run:
`46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.

`rest_contact_inputs` passed before and after the run. The frozen rest
manifest hash stayed
`8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e`.
No frozen scene, input, threshold, or protocol was changed.

The reference-free state set hash is
`300d4aa178e1f21aedb0e5b7d891ea8f5784e0a2725f03345b43b572e1f5a193`.
Its manifest SHA256 is
`66cde45f3c56903afe0f333307d7bba83abf0c9280cbf22b793c6d76b670c2c8`.
The benchmark checked every state file before scoring. A separate
`verify_manifest` check found no bad files after the run.

## Records

- Fresh result: `generated/rest_contact_fix_20261016/accuracy/baseline_20261017/benchmark.json`.
- Small measured summary: `generated/rest_contact_fix_20261016/accuracy/baseline_20261017/measured_summary.json`.
- Timing observation: `generated/rest_contact_fix_20261016/accuracy/baseline_20261017/timing_qualification.md`.
- Input checks: `frozen_inputs_before.json` and `frozen_inputs_after.json` in the same directory.
- Historical result: `generated/benchmark_20261012/combo_curve/L2combo_globalnorm_trans_s73-comboall-e80/benchmark.json`.

## Pilot 1 reference-free result

Pilot 1 passed both force-error gates and the existing rollout eligibility
check. This result does not establish rest stability.

| Measure | Fresh primary | Pilot 1 |
| --- | ---: | ---: |
| A1 force error after 8 queries | 4.5468468% | 4.3630612% |
| A2 force error after 8 queries | 4.5057786% | 4.3106963% |
| A states per pass | 192 | 192 |
| Failed A states | 0 | 0 |
| B rollouts survived | 12/12 | 12/12 |
| B eligibility | false | true |
| Peak penetration, all sampled candidates | 4.9588852 radii | 1.9213634 radii |
| Peak penetration after committed queries | 2.9266753 radii | 0.9723557 radii |
| Recorded B time per step | 142.0827 ms, shared load | 138.7879 ms |

Both Pilot 1 force errors are below 4.5%. All 3600 physical steps completed.
The run kept the original 12 scenes, 300 steps, and 8 queries per step.
The score is the equal-size-class mean in log space, converted back to a
remaining-force ratio. It is not an arithmetic mean of state ratios.

Pilot 1 ran on physical GPU 0, with four OMP and MKL threads. No external
process on GPU 0 was reported during that run. Continuous GPU isolation
was not logged. The shared-load primary time prevents a clean speed-cost
claim. Keep both recorded times, and repeat paired timing under isolation.
The time covers the rollout loop, including preparation, queries,
commits, advancement, metrics, and first-use work. It excludes scene
construction and the separate momentum check.

Pilot 1 checkpoint SHA256 was unchanged after the benchmark:
`84564d7bf981f636356c713e73da64bf4b2d819e64c68a41999cda4c4b501fd0`.
The post-run frozen-input check passed with the unchanged primary hash
and rest manifest hash listed above. The post-run reference-free state
manifest check found no bad files.

Records are in
`generated/rest_contact_fix_20261016/accuracy/pilot_v1_20261017/`:
`benchmark.json`, `measured_summary.json`, and `inputs_after.json`.
No solver or benchmark Python file changed for this summary.
