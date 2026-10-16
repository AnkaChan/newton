# NIO rest-on-contact benchmark plan

Status: scene set approved; benchmark criteria and reference remain proposed. Date: 2026-10-16.

Use **12 scenes, two measurements, and one saved model per test**. Plan for
four GPUs. The quick target is 10 minutes, with a hard cap of 20 minutes when
needed. The full test must stop within 59 minutes. These are wall times for
one model, not GPU-hours. The runner-up is a separate test.

Anka approved short previews to inspect every scene. The current work builds
those scenes and evaluates the existing saved model. The scored benchmark and
its Newton reference are not complete. This document keeps proposed criteria
separate from preview observations. Solver changes come after benchmark review.

## 1. Goal and scope

Measure whether an object can reach rest and remain at rest on a support.
Check total COM travel and time without valid support. Report ground
contact and object-on-object contact separately.

Use a fixed set of measured bodies. Keep a body in the results if it starts to
slide, leaves its support, or becomes unstable. Do not select the measured set
from the solver's current speed. A low final speed does not erase earlier drift.

The main set must contain varied geometry and contact graphs. Simple boxes are
controls only. Use stepped rocks, thin and holed plates, rings, L shapes,
compliant supports, free stacks, bridges, and unequal loads. Qualify each pose
for physical rest before testing a learned solver. A valid fall or tip is not
ghost sliding. This plan measures rest behavior. It uses the reported fault to guide the
fixtures. It does not propose or implement a solver fix.

## 2. Existing work to reuse

The code was inspected at `a71edb0a8257a34f5821d629a571ce01b812fcee` on
`ankac/learned-instrinic-solver`. Record the actual code revision again when the
benchmark runs. Other agents have uncommitted work in this clone.

| Source | Reuse and limit |
|---|---|
| [Benchmark design](benchmark_design_20261008.md), sections 4–7 | Frozen scenes, paired checkpoint comparisons, 8 queries per step, scene-level statistics, manifests and small result tables. Keep this rest test separate from the old ranking. |
| [Benchmark overview](benchmark_overview_20261009.md), sections 3–5 | Reference certificates, rollout reporting, and the distinction between an NIO fixed point and a plain energy minimum. The overview describes the October 9 implementation. |
| [`bench/scene_sets.py`](../bench/scene_sets.py), [`bench/states.py`](../bench/states.py) | Scene records, explicit state capture, hashes, and restore checks. Do not apply the exclusion of already settled states. Those states are central to this test. |
| [`bench/tier_rollout.py`](../bench/tier_rollout.py) | Eager query/commit loop, timing, and failure reporting. Extend it with a separate rest tier or helper. The present aggregate output is not a full motion trace. |
| [`rollout.py`](../rollout.py): `load_network` | Load architecture, trained step cap, and saved configuration. Reuse SI output conventions. The standalone `rollout` builds one box and defaults to `implicit_contact`; it is not a complete multibody driver. |
| [`step.py`](../step.py): `Step`, `translation_options` | Use `prepare`, 8 calls to `query`/`commit`, then `advance`. Use `translation_options(cfg)` without a forced mode for the production result. |
| [`fusion.py`](../fusion.py): `Fusion` | Use the existing shape solve and centroid placement. Record the selected backend. Do not add a position lock or drift correction. |
| [`scenes_v5.py`](../scenes_v5.py), [`runner.py`](../runner.py): `scene_batch` | Build explicit `SceneV5`/`BodySpec` fixtures in one world frame. Reuse box and voxel grids, held pins, materials, and body-contact detection. |
| [`validation.py`](../validation.py), [`physics.py`](../physics.py) | Reuse the invalid-state guards. Keep extra physics diagnostics outside the default report. |

Important differences from the older docs:

- The local October 12 state set is reference-free. In that mode, Tier A's
  `rho` is a force-residual ratio, not position error against `x*`. Check the
  manifest mode before interpreting an old result.
- `physics.resting_translation_bias` only selects free bodies with plane pairs.
  It reports the last query's learned translation shift. It can omit a sliding
  body after that body's speed grows. It does not measure object-on-object rest.
- Current Tier B reports penetration without failing on it by default. Its
  explosion guards are too loose to certify rest. This plan adds separate rest
  criteria and preserves the old Tier B policy.
- `Step.advance` sets velocity from position change. After the final query,
  measure the committed candidate and its displacement velocity before a new
  `prepare` replaces `batch.x` with the next inertial candidate. Include the last
  physical step; the existing Tier B loop does not advance after that step.

### New evidence: the four-box probe

Anka supplied another agent's
[friction and ghost-sliding report](https://ankachen.com/artifacts/lido-friction-ghost-sliding-20261016/index.html).
Its four boxes start on the floor with zero velocity. Reported floor speeds
after one second are:

| Checkpoint | Own learned head: median / maximum | Same weights with implicit-contact centroid step |
|---|---|---|
| `globalnorm_trans`, cooled from epoch 80 | `2.3 / 4.2 m/s` | Unsupported: the head also supplies the correction norm. |
| `cell_norm`, cooled from epoch 60 | `1.7 / 2.0 m/s` | Median `0.002 m/s`. |
| Mission run, epoch 40 | `2.1 / 2.7 m/s` | Median `0.006 m/s`. |

These are reported observations, not benchmark golden values. The probe source was later found in the local cache and inspected. The mission
checkpoint identity was not verified. Keep the report as evidence; freeze the
original inputs before claiming an exact replay. The mission run is an
optional third model; it does not replace either named checkpoint.

The new G01 preview is a different four-box fixture. The old probe sampled
cuboids, materials, and resting faces. It used `kappa=11.468`, `mu_f=0.532`,
structured box grids, and the Kron fusion path. G01 uses fixed material,
`kappa=100`, `mu_f=0.6`, voxel grids, and sparse fusion. The grid paths also
choose different local reference frames for the network. The stepping order
and saved translation settings agree. These differences are not isolated causes.
Do not use G01 to claim an exact replay of the reported probe.

Code inspection supports the proposed mechanism: the learned head supplies a
centroid increment, fusion imposes that target, and the next physical step
carries the position change as velocity. Thus contact force is an input to the
learned update, but its force balance is not an independent constraint on that
centroid target. A separate diagnostic can log accepted increments to test this mechanism.
The default suite reports only the two key checks. Speed alone does
not establish a single cause.

One qualifier matters. The `0.01 m/s` friction smoothing scale bounds steady
creep in a converged, persistent, sub-Coulomb contact balance. It is not a cap
on transient or learned-solver speed. For fixed normal load and
`a=|F_t|/(mu_f*f_n)<1`, the implemented smooth law gives
`v_slip = friction_epsilon*(1-sqrt(1-a))`. Normal load is recomputed at each
candidate and detached for differentiation; it is not held for the whole
physical step. Record contact loss and load as well as translation.
The reported `2–6 mm/s` ablations still need the proposed rest gates; they are
not automatically passing references.

## 3. Networks and reproducibility

A **checkpoint** is a saved version of the trained network, here a `latest.pt`
file. Evaluate the primary checkpoint by default. The runner-up
is a separately selected comparison. Do not run both automatically:

| Role | Source on remote `lido` (`AnkaChan/newton-nio`) |
|---|---|
| Primary | Branch `osmo/L2combo_globalnorm_trans_s73-comboallcool80`; file `experiments/lido/docs/osmo_runs/L2combo_globalnorm_trans_s73-comboallcool80/latest.pt` |
| Runner-up | Branch `osmo/L2combo_cell_norm_s73-comboallcool60`; file `experiments/lido/docs/osmo_runs/L2combo_cell_norm_s73-comboallcool60/latest.pt` |

Use the cooled checkpoints. Do not substitute raw epoch 80 or raw epoch 60.
Cached benchmark metadata labels their saved epochs as 85 and 65 after five
cooldown epochs. The named primary branch was absent from remote `lido` when fetched on October
16. A cached copy from the earlier friction probe matched the recorded SHA256:
`46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
The previews use that exact copy in the ignored output directory. The runner-up
recorded hash is
`b84ff57472cf832a9e0e5164532071a3997bd5dbcc9f4c347c7d1cb56bbd0ae3`.
Verify it before a later runner-up test.

For later retrieval, fetch only the named report refs from `lido`. Resolve and record each
commit before extracting the checkpoint to an ignored `generated/` directory.
Record SHA256, saved epoch, cooldown origin, saved config, missing-key warnings,
and step-cap source. Do not check out or merge the report branch into the code
branch. Never push to `lido-old` (`newton-lido`).

Use float32 inference, eager execution, `net.eval()`, no candidate noise, no
compilation, compact pairs, and `physics.DETERMINISTIC = True`. Use
`Fusion(solver="auto", batched=True)` consistently and log the actual factors
used. Float64 accumulation is required for the reported metrics. Deterministic
mode does not guarantee bitwise equality for all GPU operations.

Restore each checkpoint's own translation mode, correction mode, global-norm
source, context window, contact-token settings, and step cap. Freeze the scene
physics independently of those network settings. Record both groups of values. The primary model uses `physical_floor=True`;
this sets its energy normalization floor. It does not alter `ke` or `kd`.
A missing learned parameter or incompatible network load makes the run invalid.

The runner-up's `implicit_contact` translation ablation is an optional,
separately budgeted diagnostic. It is outside the default quick and full tests. It is **not supported** by `Step` when
`global_norm_source="translation"`, as reported for the primary network.
Check the loaded config and report
`unsupported`; do not bypass the check or relabel the ablation as production.

## 4. Data: twelve fixed scenes

Use **six ground scenes and six object-contact scenes**. Use one start per
scene. The quick and full tests use the same inputs. The old three-world plan
is superseded. Each new scene has its own preview, result, and failure reason.

| ID | Contact family | Contents | Bodies | Occupied cells |
|---|---|---|---:|---:|
| G01 | ground | Four blocks | 4 | 864 |
| G02 | ground | Stepped rocks | 2 | 666 |
| G03 | ground | Thin plate with a hole | 1 | 444 |
| G04 | ground | Flat elliptical ring | 1 | 396 |
| G05 | ground | L-shaped body | 1 | 440 |
| G06 | ground | Long notched beam | 1 | 544 |
| O01 | object | Rock on a held slab | 2 | 1085 |
| O02 | object | L shape on a stepped support | 2 | 1358 |
| O03 | object | Ring on an end-clamped plate | 2 | 508 |
| O04 | object | Three-body free stack | 3 | 872 |
| O05 | object | Holed bridge on two supports | 3 | 912 |
| O06 | object | Three unequal loads | 4 | 1242 |

There are 26 bodies in 12 worlds. G01 is the simple control. Other scenes add
holes, uneven outlines, thin parts, flexible supports, stacks, a bridge, and
unequal loads. O01–O03 have held support nodes and no ground plane. O04–O06
have free supports on the ground. Score their foundation/ground contacts too.
Keep ground results separate from object-interface results. Also measure each
free body's world motion, so a whole stack cannot slide without detection.

### Exact geometry and small scenes

The approved preview inputs are in
`generated/rest_contact_preview_20261016/scenes/`. Each JSON stores the full
occupied-cell list, body poses, materials, pins, and expected support graph.
`scene_factory.py` passes the recorded grids through `GridCache.get_voxel`,
`SceneV5`, and `runner.scene_batch`. The wrapper is required: the inner
`SceneV5` alone does not preserve the holes in these custom grids.

The preview files contain 396–1,358 cells per world. The later benchmark cap
is 3,072 cells per world, including supports. Keep the actual meshes fixed
when measuring cost. Do not silently shrink a slow fixture.

The input checks confirm occupied support overlap, gaps of `h/2`, no overlapping
body bounds, and each free-body COM inside its combined support hull. CPU
construction confirms the cell counts, pins, and zero initial velocity. These
checks do **not** establish whole-stack force balance or a converged rest state.
Anka approved these twelve scene layouts after viewing the previews. Keep this
set fixed. The scenes are not Newton-qualified fixtures yet.

This is a small regression suite. It can expose faults. It cannot estimate
performance over a broad shape distribution. Report each scene and its worst
body or interface. Do not claim that these meshes are unseen by the network.

### Fixed seeds and initial state

Set `REST_SEED=20261016`. The preview meshes are explicit constructions, so
there is no random draw during a run. The JSON records store the seed and every
selected value. Ground yaws are recorded per body. Object assemblies currently
use zero yaw to make occupied support checks exact. This regularity is a known
coverage limit. Add a rotated object assembly only as a reviewed replacement
if these previews show that it adds useful coverage.

Freeze complete occupancies, topology hashes, transforms, pin masks, materials,
initial node positions, and the directed support graph. Check duplicate meshes
and training membership against each network's available records. A new library
seed alone does not prove that a mesh is unseen. Do not claim a held-out test.
Store the selected files; do not regenerate inputs from seeds during a timed test.

Use the same baseline physics for all twelve scenes:
`h=0.025 m`, `dt=1/300 s`, gravity `(0,-9.81,0) m/s²`, `E=3e5 Pa`,
`rho=1000 kg/m³`, `eta=100 Pa·s`, `nu=0.30`, `mu_f=0.6`, `kappa=100`,
`beta=0.2`, and friction smoothing speed `0.01 m/s`.
Use `units.material_from_si`. The baseline gives `ke=750,000 N/m` and
`kd=500 N·s/m`. Record effective constants and every floor or clamp.

Use **one tangent start with zero velocity**. Place undeformed bodies at first
intended contact with sample radius `r=0.5h`; do not use `2r` for body pairs.
Set `X_prev=X` and clear history once. Do not copy history between networks.
The state is not gravity-balanced yet. Both test modes allow the same initial
settling period. Starts with a drop or kick are outside this version.

### Qualify and freeze the twelve scenes once

Prepare these inputs before routine network tests. Use one explicit preparation
batch, capped at 59 minutes total. Do not hide preparation inside the routine runtime estimate.

1. Use exposed occupied faces and actual sample-to-face contact. Require
   nonzero support area and three noncollinear support locations over the union
   of each body's intended support patches.
2. For one horizontal fixed support, require projected mass COM inside the
   support hull with a margin of `0.5h`. For free stacks, bridges, and shared
   foundations, require nonnegative contact loads that balance gravity and
   torque on every free body. An isolated COM test is not sufficient.
3. Reject mesh overlap, unintended initial contact, invalid pins, and missing
   occupied support. Validate the resulting pin mask; requested corners on
   irregular meshes may map to nearby occupied corners.
4. Use the converged classical protocol in section 7. Freeze the first
   geometrically and classically qualified candidate, before learned scoring.
   Allow at most 32 cheap geometric candidates and at most two expensive
   classical qualification attempts per scene. Stop at the total preparation
   deadline. Log all rejected and unresolved candidates.
5. If a scene cannot be filled, the suite is incomplete. Do not silently replace
   it with a box or remove the slow scene. Revise the manifest for review.

Save the qualification traces and certificate with scene, physics, code, and
reference-setting hashes. Qualification selects cases expected to rest. Its
success rate is not an independent Newton benchmark score. Cached Newton traces
are comparisons for those exact inputs. Requalify when relevant hashes change.

### Outside the default tests

Do not automatically run other seeds, extra starts, repeats, broad physics
sweeps, slope tests, larger batches, or the other network. The original four-box
probe, same-network implicit-centroid ablation, and long-creep tests remain
possible diagnostic requests. Each needs a named purpose and its own time cap.
A requested diagnostic must not silently expand a routine quick or full test.

## 5. Quick and full time protocols

Both modes run **G01–G06 and O01–O06 once**, with the same frozen inputs,
`dt=1/300 s`, and eight network queries per physical step. Record scalar traces
at every committed physical step. Keep a fixed body cohort and support graph.

| Mode | Physical steps per scene | Simulated time per scene | Scoring | Wall-time cap, one saved network |
|---|---:|---:|---|---|
| Quick | 600 | 2 s | Early motion and the settling gate in steps 301–600. | 10 min target; 20 min hard deadline. |
| Full | 3,600 | 12 s | 2 s settling, then 10 s scored rest. | 59 min hard deadline; below the requested 1 h. |

The quick test is an **early-motion screen**. It can fail on a clear motion,
contact, or numerical fault. A `quick_pass` only means that the short screen
passed. It never certifies ten-second rest. The full result is `full_pass` only
after all twelve complete traces pass every applicable criterion.

Use the following fixed windows:

1. Steps 1–600 are the settling period. Never reset velocity, recenter bodies,
   freeze free nodes, or add damping. Keep network history after initialization.
2. Apply the two checks over steps 301–600, using step 300 as the anchor.
   The one-second movement budget is 0.125 mm. The total support-loss allowance
   is 10 ms. Record initial settling motion without adding another threshold. The first
   second is outside the scored movement/contact checks. A body can move during
   this unscored second and still pass if it then settles. These tangent starts
   test rest after settling; they do not certify zero motion from launch.
   A compliant support can move while it settles.
3. The quick test ends at step 600. Report COM travel and support-loss
   time over the last second. Report `did_not_settle` if the settling gate fails.
   Report the specific failed gate and time, not only an average across the scene.
4. In the full test, steps 601–3,600 form the 10-second rest window. Step 600
   is its position anchor. Keep these boundaries even if settling
   fails. Retain later metrics if the run continues; otherwise mark them unavailable.

The two scoring checks apply from step 301. Nonfinite states,
inversions, and rejected nonfinite queries fail at any time. If a different
time step is studied later, preserve window durations in a separate manifest.
Do not reduce queries or physical duration to make the current test appear to fit.

A full test may resume a matching quick prefix only if it restores the exact
physical state and network history. Record that reuse and its original cost.
The advertised full-test estimate assumes a fresh run; do not rely on prefix
reuse or early failures to meet the budget.

Run synthetic metric tests during implementation. Cover constant drift,
out-and-back motion, fixed-COM rotation, jitter, moving supports, contact loss,
failed traces, and a body that leaves the old rest mask. These are scorer checks,
not extra simulation scenes in the timed suite.

## 6. Two checks with different failure reasons

Each check must catch an important failure that the other can miss. Use only
these two physical checks in the default test:

| Check | What it measures | Proposed full-test limit | Failure the other check can miss |
|---|---|---|---|
| COM travel [mm] | Sum of all 3D COM motion over the scored window, including reversals. | **At most 1.25 mm over 10 s.** | A body can stay in contact while it drifts or moves back and forth. |
| Time without valid support [ms] | Total time that each expected support interface is absent or invalid. | **At most 10 ms over the window.** | A body can hover or lose its expected support while its COM stays nearly fixed. |

COM travel replaces maximum drift, speed, and jitter scores. Slow
drift adds distance. Bouncing and repeated reversals also add distance, even
when the final position is unchanged. A separate speed threshold is not needed for this test's
chosen displacement tolerance. Do not add it as a hidden gate.

The movement check uses all three dimensions. It catches vertical bouncing
without adding a separate vertical-speed or jitter score.

The support check uses **total missing time**, not a percentage plus a separate
longest-gap limit. Thus it catches both one long gap and many short gaps with
one threshold. At `dt=1/300 s`, at most three missing intervals are allowed
in each scored window. Four missing intervals fail even when they are separated.

Scale the distance budget with the scored duration: `0.125 mm per second`.
The quick test and the full test's last-second settling gate each allow
**0.125 mm over one second**. The full rest window allows **1.25 mm over ten
seconds**. Keep the support-loss allowance at 10 ms in either window. These
are two underlying thresholds, not separate quick/full tuning choices.

These limits differ from the earlier maximum-drift and RMS-speed proposal.
The distance limit now applies to total travel, so reversals consume the same
budget as net sliding. The support limit now applies to total lost time. Both
are strict proposals. Validate them with the frozen Newton reference before
learned scoring. Do not present an old result as passing the new definition.

### Coordinates and contact validity

Use mass-weighted COM, SI units, and float64 reductions. Measure all three
position coordinates in the world frame. For object contact, also measure
motion relative to each expected support. Apply the same distance budget to
both. A bridge has one relative trace per support. Common movement of a stack
must not disappear in a relative trace.

Freeze every measured body, support ID, and material patch at initialization.
Fit each support frame using a fixed set of patch vertices with equal weights.
Use a proper rigid fit. A planar patch with three noncollinear vertices is
valid. A degenerate frame is invalid, not zero motion. Section 9 gives the
equations. Compute COM travel on every interval, including contact-loss intervals.

An interface counts as valid support only on the expected body pair. Use fresh
geometry at the committed state, an upward-facing support, and positive
compressive normal load. Require gap at most `r+0.01h` and penetration at most
`0.25h`, using the matched effective sample radius. Require three noncollinear
support locations over the union of a body's patches. Pair IDs may change on
the same body. A new support body cannot silently replace a lost one.
These are contact validity conditions, not extra reported physical metrics.

The Newton adapter must expose equivalent native support data and record
contact-model differences. Missing data or an undefined support frame makes
the result unresolved. Keep every required body/interface in the denominator.
Report each scene's largest cumulative movement, largest lost-support time, and the
IDs responsible. Every measured trace must pass; an average cannot hide failure.

Nonfinite states, inverted cells, rejected nonfinite queries, and a fall from
support remain invalid-run failures. Missing scenes and timeouts cannot pass.
Do not mistake a complete short screen for a complete full test.

This suite measures translational rest. COM travel can miss pure rotation or
local surface slip with a fixed COM. Those need a separate test if requested.
Do not claim that this small suite certifies every mode of rest.

### Reference and measurement noise

Cumulative distance can amplify small step-to-step numerical noise. Use the
actual committed-state samples without smoothing, a velocity dead band, or
downsampling. Those changes could erase the motion the test must catch.
Check the noise level during the single capped preparation batch. One extra
short prefix for G01 and O04 provides a limited repeat check. If reference
motion or numerical variability uses a material part of the distance budget,
mark the threshold or fixture unresolved. Review it before learned scoring.
Do not raise a threshold after observing the learned results.

Keep speed, maximum displacement, rotation, energy, force balance, and other
diagnostics outside the required suite. A later investigation may request one
to answer a specific question. It must not expand the routine run by default.

## 7. Newton comparison and same-method diagnostics

Use **Newton `SolverVBD`** as the proposed independent comparator for deformable
bodies. Confirm this choice with Anka. Reuse
[`convergence_vbd.py`](../convergence_vbd.py): `voxel_tetrahedra` splits each hex
into five conforming tetrahedra. Preserve surface geometry, SI dimensions,
materials, gravity, pin sets, and initial poses/velocities.

The present one-step VBD helper disables self-contact and passes `contacts=None`.
It must not be used unchanged. A later adapter needs exposed surface triangles
and edges, a ground collision shape/pipeline, and enabled deformable contact
between the two objects. Exclude adjacent elements from self-collision. Verify
that the expected body pair actually supports the upper object. The soft-rigid
example provides the collision-pipeline pattern:
[`example_vbd_soft_rigid_contact.py`](../../../newton/examples/vbd/example_vbd_soft_rigid_contact.py).

The contact discretizations differ. NIO uses face-center samples of radius
`h/2`; Newton uses its own particle/surface contact. Match the effective surface
clearance, material values, friction coefficient, smoothing scale, and damping
where the APIs permit. Store a mapping table of the actual Newton settings.
If equal clearance cannot use the exact same node positions, keep a separately
labelled clearance-matched comparison beside the common-geometry comparison.
Never hide a different initial gap. Record total mass and COM: the tet split
uses different nodal mass lumping from the hex formulation.

Prepare the independent Newton reference once for the twelve frozen scenes.
Start at 50 VBD iterations and `dt=1/300 s`. Check 100 and 200 iterations, then
200 iterations at `dt/2`, with the same physical windows. Accept the lowest
tested setting whose metrics agree with the next tighter setting and the finest
time-step result: same pass/fail and differences within 10% of each metric's
allowed error: 1.25 mm for COM travel and 10 ms for total support
loss over the full window. For support loss, time discretization may dominate
that comparison; if the 1 ms convergence allowance cannot be resolved, record
that check as unresolved rather than rounding it into agreement. If these checks do not
converge, mark the reference unresolved; do not call it ground truth.

Use one initial preparation batch with a **59-minute total cap**, covering
geometry qualification, reference convergence, and a small repeat check. Measure
its cost; NIO's query timing does not predict VBD cost. Limit expensive candidates
as specified in section 4. If preparation does not finish, report
`inputs_not_ready` with the unfinished checks. Do not automatically launch more
preparation jobs. Further setup needs a revised, explicit budget.

Cache full Newton traces, physical metric summaries, contact/mass mapping, and
convergence certificates. Key the cache by exact geometry, initial state,
materials, time step, reference code, and solver settings. Every routine quick
or full test reads the matching reference summary. It does not rerun the Newton
sweep. Missing or stale inputs yield `inputs_not_ready`, not a long hidden setup
run. A changed reference or fixture needs an explicit new manifest version.

Compare rest metrics and failures, not node-by-node hex/tet positions. Keep
common geometry and the contact-model differences visible. Numerical convergence
does not make two different friction laws equivalent. Any later slope test
needs a matched friction law before numerical creep-speed envelopes can be used.

The float64 [`bench/reference.py`](../bench/reference.py) is a separate,
optional same-NIO diagnostic. It can solve selected committed-state snapshots
and report fixed-point certificates. It does not replace the independent Newton
rollout. Do not run these solves, extra query counts, or implicit-centroid
ablations inside the default quick/full budgets.

## 8. Results, wall-time budget, and later work

### Approved preview results, October 16

All 12 scenes completed 600 physical steps, or two simulated seconds each.
The runner used the exact primary model hash in section 3, its learned
translation mode, and eight queries per step. No load warning occurred.
The published HTML contains one real MP4 and one initial close view per scene.
The camera stays fixed at the initial-state framing for every frame. Objects
can leave the view. Playback speed does not change the displayed physical time.

The elapsed simulation batch time was **11.42 minutes**,
including an interrupted attempt. Two workers started on L40 GPUs 1 and 2.
Other jobs later shared GPU 2 despite its advisory lock. We retained four
completed scenes and restarted only its two unfinished scenes on GPU 3.
These timings are shared-machine observations, not isolated performance results.
CPU rendering ran alongside the simulation jobs. Report assembly and browser
checks followed the runs and are not part of the measured simulation batch.

The table below reports only **raw world COM travel** over the last second.
It uses the largest value among free bodies in each scene. Held supports are
excluded from that maximum. There is no relative-frame score or valid-support
time measurement yet, so there is **no complete benchmark pass/fail result**.
All twelve scene maxima exceed the proposed quick world-COM travel limit of
0.125 mm over this one-second window. This is a comparison to a proposed limit,
not a reference-qualified result. Missing measurements remain explicitly unmeasured.

| Scene | Largest raw world COM travel, 1–2 s [mm] | Completed scene wall time [s] |
|---|---:|---:|
| G01 | 1.191 | 112.8 |
| G02 | 1.904 | 71.0 |
| G03 | 10.417 | 79.7 |
| G04 | 3.921 | 146.2 |
| G05 | 3.174 | 66.0 |
| G06 | 4.106 | 125.4 |
| O01 | 8338.479 | 58.3 |
| O02 | 9681.032 | 75.9 |
| O03 | 9557.824 | 56.7 |
| O04 | 1160.051 | 79.1 |
| O05 | 282.314 | 84.6 |
| O06 | 2343.866 | 72.6 |

A saved-frame audit confirms invalid shapes in O04 and O06. Their first saved
frames with a nonpositive cell-center determinant occur at 0.233 s and 0.300 s.
O01 and O02 instead leave their supports while nearly undeformed. All saved
positions remain finite. Held pins do not move. These are diagnostic findings,
not additional default benchmark measurements. Frames are 33 ms apart, so the
first observed time is an upper bound on onset.

A CPU audit of the six initial object scenes detects every intended interface.
Gaps, normals, pins, and initial cell orientation pass those checks. The tangent
pairs start with zero compression. This rules out several obvious setup errors;
it does not certify equilibrium or validate the later GPU contact history.

Several object-contact loads leave their supports and fall. The ground cases
show much smaller COM motion. A quiet-looking clip does not prove rest at the
proposed tolerance. These traces start from geometry-checked tangent poses;
Newton has not qualified the poses. They cannot separate solver error from
fixture problems by themselves.

A four-worker schedule, with three scenes per worker, projects roughly
**6.1 minutes quick** and
**32.6 minutes full** from these short scene costs.
Those figures include assumed overhead of 90 and 300 seconds. They exclude
unimplemented scorer costs. The full projection scales the two-second costs
by six. Lost contact can reduce later cost; a passing full test could cost
more. Use these figures only to plan the next timing check. The fixed caps
remain 20 minutes quick and 59 minutes full.

The exact manifests, model hash, settings, completed horizons, and raw movement
values are linked from the HTML. The preview summary and videos are in ignored
`generated/rest_contact_preview_20261016/` storage. The published copy contains
scene JSON and small summaries; it does not contain the model file.

### Result rules

Publish separate **ground** and **object-on-object** tables. Show G01–G06 and O01–O06 individually. Use one row per scene, with COM travel and
time without valid support. Show the worst body/interface and world/relative frame.
Add pass/fail, a short reason, completed horizon, and runtime as run metadata.
Keep per-body traces available for a failed case.

An individual scene passes only if all required measurements pass. The full
suite passes only if all twelve complete scenes settle and pass the 10-second
window. The quick screen passes only its short criteria. Use distinct statuses
`quick_pass` and `full_pass`; a missing, timed-out, or partial scene cannot pass.
Keep a failed body in the denominator. Report worst-body and worst-interface
values. With twelve fixed scenes, use paired per-scene comparisons and cached
repeat noise, not bootstrap confidence intervals or a generalization claim.

After a definitive failure, a later runner may stop that scene to save time.
Retain the failure, first failure time, and completed horizon. Mark later metrics
unavailable. Continue other scenes only within the total deadline. A timeout
adds `budget_exceeded`; it never converts missing tests into passes. Preserve
already established physics failures beside that completion status.

### Runtime arithmetic

Use one saved network per invocation. The main cooled-epoch-80 network is the
default. Test the cooled-epoch-60 runner-up separately. A pair comparison takes
two tests; the stated cap does not cover both together.

The historical estimate is **33 ms/query**. Twelve scenes on four GPUs mean
three scenes per GPU. Under equal costs, the critical path is:

| Item | Quick | Full |
|---|---:|---:|
| Scenes / starts | 12 / one each | 12 / one each |
| Physical steps per scene | 600 | 3,600 |
| Total physical steps | 7,200 | 43,200 |
| Total queries across four GPUs | 57,600 | 345,600 |
| Queries on each GPU, if balanced | 14,400 | 86,400 |
| Query time on the critical GPU at 33 ms | 7.92 min | 47.52 min |
| Planned allowance for all other work | 1.50 min | 5.00 min |
| Estimated wall time | **9.42 min** | **52.52 min** |
| Hard wall deadline | **20 min** | **59 min** |

These are forecasts, not measured benchmark completion times. A four-GPU quick
run at 9.42 minutes uses about 0.63 GPU-hours. A full run at 52.52 minutes uses
about 3.50 GPU-hours. Four parallel workers do not divide the work or its cost
by four; they shorten wall time when the scene batches are balanced.

The allowance covers model loading, prepared data reads, metrics, synchronization,
and the summary. Each worker loads the model once. Assign scenes from measured
costs and use the slowest worker for the forecast. Record GPU type and load.
Reserve GPUs without interrupting other agents. If four are not free, report
available resources. A run on fewer GPUs needs its own measured forecast.

The short previews may use fewer free GPUs. Their timing is useful evidence,
but it is not a measured four-GPU benchmark. Video rendering and this initial
report build are preview-production costs. Routine tests must include scalar
metrics and summary output in their deadline; any requested video export must
show its extra cost.

### Enforce the time caps

Use a monotonic whole-test timer and a supervisor deadline. The deadline includes
loading, all scenes, metrics, output, and cleanup. Reserve the last 20 seconds
for cancellation and writing a small partial summary. Stop simulation work
before that reserve. A worker overrun must not extend the test beyond the cap.
This is a required behavior for later implementation, not an existing guarantee.

During the first approved pilot, measure all twelve scenes and their contact
cost. Use measured per-scene timings and observed overhead for the completion
forecast. Count calibration work against that invocation; a pilot is not a free
extra run. The final recipe needs evidence that complete passing runs fit.
Do not base its budget on the current networks failing early.

At the historical equal-cost rate, the 10-minute quick target allows
35.42 ms/query with a 90-second allowance. The 20-minute hard cap allows
77.08 ms/query. The full cap allows 37.50 ms/query with a 300-second allowance.
These are arithmetic limits, not safe throughput targets. Forecast each worker
from its actual scenes and reserve 20 seconds for finalization.

If the forecast cannot fit, return `budget_not_met` before further work or
`budget_exceeded` at the deadline. Keep the missing coverage visible. Do not
drop the object cases, lower the query count, shorten the scored window, or
quietly select smaller geometry. A smaller fixture or faster backend requires
a reviewed manifest revision and a new timing check.

Asset download, scene qualification, Newton convergence, and noise estimation
are explicit preparation, outside routine invocation. The initial preparation
batch has a 59-minute total cap, including those tasks. Cache only inputs and reference/noise results. Never
reuse learned-model output from another model or hide network evaluation in
setup. Show total preparation cost separately. The routine command must fail
fast if the prepared inputs are not ready.

### Storage and later implementation

Keep large states, checkpoints, traces, and any videos in
`generated/rest_contact_v1/`. Keep this plan, later configs/code/tests, and small
summary tables on the code branch. Follow
[repository content rules, section 8](repository_content_rules.md#8-newton-nio-strict-rules-2026-10-15):
no checkpoints on code branches and no code-branch file over 5 MB. Keep summaries
under 1 MB where possible. Never push to `lido-old`. The current short-preview helpers and traces stay in
ignored `generated/` storage. The canonical plan is the only repository document
changed by this work. No commit or push is part of this task.

Next benchmark work, after review of these previews and criteria:

- Build and freeze twelve qualified fixtures. Check occupied supports, complete
  force/torque balance, pins, units, hashes, and the scene cell cap.
- Add the metric scorer and focused tests. Cover changing contact pairs,
  disappearing bodies, bridge loads, undefined slip, boundaries, and truncation.
- Add quick/full modes around `load_network`, `Step`, and `Fusion`. Keep eight
  queries, correct final committed-state sampling, and history across steps.
- Add whole-command deadlines, a completion forecast, partial summaries, and
  explicit budget statuses. Test that timeouts cannot report a passing suite.
- Prepare the contact-enabled Newton comparison and repeat-noise cache in
  the single capped preparation batch. Validate the adapter before accepting its references.
- Measure complete-run cost on the intended four GPUs. Freeze the recipe only when
  it meets both caps. Run the main network by default; select the runner-up
  explicitly when a comparison is wanted.

Use `uv` for later commands. Before a later commit, run relevant tests and
`uvx pre-commit run -a`. A future solver fix needs a regression test that fails
without the fix. This plan does not include that fix.

## 9. Key equations

Use SI units. The full rest window starts at committed step 600 and has
$N=3000$ intervals. The quick test scores its last second, starting at step
300, with $N=300$. In both cases, $\Delta t=1/300\,\mathrm{s}$ and
$T=N\Delta t$. A bar marks NIO's solver units.

### COM and coordinates

Use the actual fixed nodal masses. NIO uses lumped volume weights $\omega_i$;
Newton uses its own actual nodal masses. Convert NIO positions to SI once:

$$
m_i=\rho_bh^3\omega_i,\qquad
\mathbf c_{b,k}=\frac{\sum_{i\in b}m_i\mathbf x_{i,k}}{\sum_{i\in b}m_i},
\qquad \mathbf x=h\bar{\mathbf x}.
$$

For each object support, fit its center $\mathbf a_k$ and proper rotation
$R_k$ from a fixed material patch. Keep all three coordinates:

$$
\mathbf q_k^{\mathrm{world}}=\mathbf c_{b,k},\qquad
\mathbf q_k^{\mathrm{relative}}=R_k^T(\mathbf c_{b,k}-\mathbf a_k).
$$

Use one relative trace per support. Keep axes and fit weights fixed. A planar
rank-two patch is valid; a collinear patch is not. Score world and relative
travel. Do not average frames from different supports.

### COM travel

For each required trace, sum the length of every three-dimensional displacement:

$$
L=\sum_{k=1}^{N}\left\|\mathbf q_k-\mathbf q_{k-1}\right\|,
\qquad
L\le L_{\mathrm{limit}}(T)=0.05h\frac{T}{10\,\mathrm{s}}.
$$

At $h=25$ mm, the limit is 1.25 mm for the full 10-second window and
0.125 mm for the quick one-second scored window. Reversed motion adds distance;
it cannot cancel earlier motion. This is a path-length check, not final offset.

### Time without valid support

Let $I_{e,k}=1$ when expected interface $e$ has valid support and 0 otherwise.
Sum every missing interval, whether isolated or consecutive:

$$
\tau_e=\Delta t\sum_{k=1}^{N}(1-I_{e,k})\le0.010\,\mathrm{s}.
$$

Use the same 10 ms allowance in the settling gate and full window. At the base
time step, three missing intervals are allowed in each window; four fail.
If there is no missing interval, $\tau_e=0$. The expected support graph stays fixed.

### Time budget

Each test uses twelve trajectories and eight queries per physical step:

$$
Q_{\mathrm{quick}}=12\times600\times8=57{,}600,\qquad
Q_{\mathrm{full}}=12\times3600\times8=345{,}600.
$$

Let $W_g$ contain the scenes assigned to GPU $g$. Let $n_s$ be physical steps,
$c_s$ be measured seconds per step, and $B$ be non-simulation overhead:

$$
T_{\mathrm{estimate}}=\max_{g=1,\ldots,4}
\left(\sum_{s\in W_g}n_s c_s\right)+B.
$$

For three equal-cost scenes per GPU at 33 ms/query, use $B=90$ s for quick
and $B=300$ s for full:

$$
T_{\mathrm{quick}}=565.2\,\mathrm{s}=9.42\,\mathrm{min},\qquad
T_{\mathrm{full}}=3151.2\,\mathrm{s}=52.52\,\mathrm{min}.
$$

The hard deadlines are 1,200 s and 3,540 s, including final output. The quick
target remains 600 s. Measure all scenes and enforce section 8's stop rules.

## 10. Open decisions for Anka

The requested design is **12 visible scenes, two measurements, four GPUs**.
The quick target is 10 minutes, with up to 20 minutes if needed. The full cap
is 59 minutes. Use the primary saved model; the runner-up is a separate run.

Anka approved all twelve scene layouts after viewing the previews. Keep the
current set. The camera now uses initial-state framing for every frame. The
next review should resolve:

1. Is Newton VBD the right independent comparator? Its contact and mass
   discretizations differ from NIO. The adapter must expose real body contact.
   The approved scenes still need reference qualification before a motion can
   be called an unphysical rest failure.
2. Are the proposed limits useful: 1.25 mm COM travel over 10 seconds,
   and 10 ms total without support? Check numerical noise and reference motion
   before using these limits to score the learned network.

The two checks measure translational rest and support retention. Pure rotation
at fixed COM and local surface motion remain outside this narrow version.
The previews are observations of the existing model. They are not benchmark
passes, Newton comparisons, or evidence that a solver change works.
