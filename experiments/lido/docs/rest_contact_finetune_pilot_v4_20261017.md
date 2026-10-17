# NIO fine-tuning pilot v4

Date: 2026-10-17. Status: design fixed before data generation and training.
Anka authorized autonomous fine-tuning and evaluation. No push is authorized.
This is an experiment. It is not a verified fix.

## Evidence and choice

V3 fails rest, both force scores, and one of 12 rollouts. It makes the first
update at independent solved targets smaller. That local gain does not carry
through physical time. In a G01 prefix diagnostic, its translation head adds
a sideways shift when the sideways net force is nearly zero. The next query
moves against the sideways restoring force. Fusion follows the head target.

The loss audit gives a reason to change the training scheme. Every v3
balanced-target update reaches the gradient clip. The median raw gradient
norm is 51.34. The active median is 0.553. Active energy loss averages 0.02927,
while active translation preservation loss averages 0.000508. Translation
preservation error in the last quarter is 3.05 times its first-quarter value.
These facts show a weak preservation objective. They do not show that clipping
prevents learning.

V3 also changes the shared features. At the same first G01 input, its raw
translation x component changes from -0.102 to +1.197. Its translation length
grows from 59.23 to 81.17 micrometres. The direction-row weights change by
less than 1% in relative norm. Thus a small final-head weight change does not
bound the change in output when the features also change.

V4 will keep all feature layers fixed. It will train only `correction_head`
and `translation.head`, which contain 5018 parameters. It will use direct
teacher preservation on active states, without the active energy term.
It will also add larger independent physical trajectories. No inference
gate, force multiplier, network layer, or benchmark rule changes.

## Independent physical-state data

Fix 16 training draws and four held-out draws. Use separate seed streams
791017 and 801017. Store the exact draws before collection. Use boxes with
80 to 400 cells, varied dimensions, material stiffness, size, damping,
friction, and heading. Do not copy frozen meshes, placements, or evaluation
states. Half of the draws start at a solved static shape. Half start
undeformed with native plane samples in contact. Native sample height must
set placement; corner height alone does not establish active contact.

Advance the unchanged primary and v3 separately. Use the native physical
step and eight queries. Capture the objective at steps 1, 2, 4, 8, 16, and 32.
This gives 240 planned objectives. Store physical X, X_prev, V, the inertial
target, history anchors, and contact data separately from each solved target.
Use only training draws for training. Keep every failed collection or solve.
Do not replace a failed draw with an easier one.

Solve each fixed objective in float64. Use a Hessian-vector product solve,
with a bounded fresh-native-residual fallback. Accept only a fresh native
force certificate and positive cells. Report float32 reconstruction error
separately. Physical fields and anchors must stay fixed during each solve.
Keep the solve time cap and acceptance tolerances in the data manifest.
The initial target is at most ten seconds per state. Failed states remain
visible. Data generation does not certify static stability.

A two-draw prototype accepted 10 of 16 objectives. Six later tilted-contact
states failed. Near contact activation, the native damping branch can make
force discontinuous. A fresh-residual retry did not solve those six states.
This is a coverage risk, not evidence that no root exists. Preserve both
prototype versions and their failures. Do not weaken the native certificate.

## Fixed training scheme

Start again from the primary checkpoint. Preserve its bytes. Use the fusion
centroid identity fix. Save a new final checkpoint after 8192 updates.
Use seed 781017, AdamW without weight decay, and cosine learning rate from
3e-6 to 3e-7. Keep gradient clip 1. Train only the two output heads. Check that
all other parameter tensors stay bitwise unchanged.

Set `physics.DETERMINISTIC=True` for both student and teacher. This matches
the frozen evaluation and the trajectory collector. Earlier pilot training
used the default fast reduction path. Near-zero residual directions can
depend on rounding. This difference is not a proven cause of the v3 drift.
Store the numerical path with each observation. Test exact physical state,
direct features, and topology when restoring a query on the same device.
Also preserve prepared centroid and velocity inputs. Check derived network
values against the bounded GPU repeat rule below.

Use three active-preservation updates for each solved-chain update. On an
active update, evaluate the teacher and student at the same candidate and
history. Preserve raw shape modes, the global centroid target, and the fused
position. Scale each loss by its own teacher displacement size, with a floor
of 1e-4 cells. Do not let a large shape correction hide a translation error.
Set the active energy-loss weight to zero. Advance physical active states
with the student's committed updates. Advance prescribed pins normally.
Retain and report any failed trajectory.

Each solved update uses eight committed student queries at a fixed physical
objective and solved target. Average the eight local losses. Commit detached
states and history between queries. Do not backpropagate through physical
time. Keep the solved displacement floor at 1e-6 cells. This floor sets the
training loss scale. It does not convert force into displacement. Fix each
chain's denominator at its first query. Later drift must not enlarge that
denominator and weaken its own penalty. Exact-target chains keep the absolute
floor for all eight queries.

Give the new trajectory pool half of solved updates. Within that pool, use
25% solved-target starts, 25% perturbed starts, and 50% physical predictors.
Split the other half equally across the existing single, mixed, incremental,
and coupled pools. Within each old pool, use 50% solved-target starts,
25% perturbed starts, and 25% predictors. Use log-uniform query noise from
1e-6 to 1e-2 cells, with tangent, rotation, and random modes equally likely
where the builder supports them. Record exact choices and any builder limit.

This gives 2048 solved-chain updates and 6144 active updates. The planned
query counts are 16384 supervised queries and 6144 active queries. Fix all
dataset hashes, accepted counts, and the final configuration before training.

## Tests and evaluation

Implement in an isolated source clone while the v3 raw pair runs. Do not
change that pair's source or HEAD. Test fresh native target reconstruction,
physical-state preservation, split isolation, failed-solve retention, and
both learned heads. Test that frozen parameter tensors remain bitwise equal
after training updates. Check real student commits and pin advancement.

Before using the frozen tests, report independent held-out equilibrium,
predictor, perturbation, and physical-trajectory errors. Compare active
teacher preservation with the primary. Keep all nonfinite and rejected
proposals in the report. A quieter output that fails to correct the predictor
is a failure.

Then use the unchanged frozen rest benchmark, all 192 states for each force
pass, and all 12 rollouts. Keep the 4.5% force limit and every rollout gate.
Verify frozen inputs before and after each run. Report runtime per step next
to the same-source primary. Mark shared GPU or CPU load. Keep the campaign
GPU-hour limit. Formal rest qualification is still pending; raw results
cannot become a formal pass by omitting that condition.

Local GPU accounting uses a conservative bound. Charge all four GPUs
continuously from 23:50 UTC on 16 October, before the first saved probe.
This includes idle time and outside use. Stop GPU work by 04:50 UTC on
17 October unless measured allocation records justify a smaller charge.
Each new job must fit its whole wall cap inside that window. The generated
record is `local_gpu_budget_upper_bound_20261017.json`. It is a local budget
bound, not a formal OSMO allocation ledger. Do not claim that earlier jobs
had reservations which were not recorded.

## Limits

Fixed features may not separate equilibrium from nearby active states well
enough. Output heads can still change active directions. Direct preservation
must measure that error. The larger data pool covers plane contact first;
the old coupled pool has limited size and only one held-out group. Failed
contact-boundary solves can leave a biased accepted subset.

Finite data cannot prove zero change for every balanced body and contact.
This trial tests whether better coverage and stronger preservation can meet
the measured limits without changing inference. Reject it if rest, accuracy,
survival, or speed fails. Do not relax a threshold or reuse held-out states
as training examples.

The independent physical check uses all four held-out draws. Restore each
draw's first captured physical objective. Run primary and final v4 from
the same tensors for 120 physical steps, with eight native queries per step.
Report COM paths, velocity, residuals, contact counts, raw proposal faults,
committed rejections, and runtime. Keep every planned row and any missing
start. Balanced starts should remain near their initial state. Undeformed
starts must settle, so their motion is not an exact-zero test. This check
has no new pass threshold and is not a substitute for the frozen benchmark.

## GPU replay qualification

The first production collection required bitwise equal query outputs. It
accepted only four of 240 planned objectives and no held-out objective.
The failed run remains in `trajectory_v4`. All 20 initial physical states
were valid. A 72-query repeat probe used six fixed failed records. It found
that the same unchanged GPU batch can produce different last bits. The
largest candidate difference was 4.77e-7 cells. Physical snapshots, native
pre-query gradients, and direct node, contact, and edge features stayed exact
in this probe. The `DETERMINISTIC` flag does not remove every GPU atomic sum.

The revised collection uses the same 240 objective IDs and fixed draws.
It writes to `trajectory_v4_replay_qualified`. It keeps exact checks for
saved physical, prepared, query, material, contact, and geometry tensors.
Direct input features and topology must also match exactly.

For a derived network tensor, measure three further queries on the unchanged
batch. Let B be its largest repeat difference. Let epsilon be the tensor
dtype's machine epsilon. Set S to max(1e-3, largest absolute reference value).
The allowed restored difference is min(8 epsilon S, B + 2 epsilon S).
The repeat difference must itself stay within 8 epsilon S. For candidate
and centroid positions, set S to one cell. Thus the float32 positional cap
is 9.54e-7 cells. Relative errors are reported; they do not grant more error
near zero. For native energy and gradient at the same candidate, use
S = max(1, largest absolute reference value).

Small candidate differences can cause larger force differences in stiff
material. Record those downstream differences. Check restored native forces
again at the exact same candidate before applying the repeat rule. Do not
use force differences at two different positions as a replay error test.
Record the rule, repeat bounds, and all measured differences before any
training. This changes a training-data replay check. It does not change
target force certificates or any frozen benchmark input or threshold.

## Code verification before training

All 59 focused CPU tests pass. They cover all ten equilibrium data, training,
replay, reporting, and physical evaluation test modules. New regression tests
failed before their fixes. They cover frozen parameter bytes and buffers,
fixed chain scales, native replay, Gauss-point inversions, and retained
failure records. The copied source hashes are in `v4_code_verification.json`.

All checks pass for the eight changed task files. A full
`uvx pre-commit run -a` ran in an isolated clone. It still fails on existing
Ruff and spelling findings in unrelated notes and older documents. The log
is `v4_precommit_all.log`. Formatter changes stayed in that isolated clone.
No other agent's working files were changed or staged.

## Sealed data and launch

Collection saved 182 of 240 planned objectives. It retained all 58 missing
IDs and 14 triggering replay failures. All four primary held-out starting
states are available. No raw inversion, nonfinite proposal, or rejected
commit occurred in the 7376 saved queries. Geometry spans 80 to 378 cells.
The observation audit is `v4_trajectory_observation_audit.md`.

The first target-solve segment saved 110 attempts. Worker tensor transfer
then exhausted the local shared-memory limit. The serial continuation kept
all 110 attempts and solved only unfinished states. It used the same solver
and original time budget. No completed numerical failure was retried.
All 182 observed objectives were attempted. Total target-stage time was
648.41 seconds, including the interruption, below the 1200-second limit.

The final pool has 98 training and 20 held-out targets. All 16 training
draws and all four held-out draws contribute. It retains 122 rejected or
missing rows: 58 collection gaps and 64 failed native solves. Training
contains 49 targets from balanced starts and 49 from undeformed starts.
Accepted physical velocity reaches 0.190 cells per step. All accepted
physical-field hashes match. Float64 residuals pass the fixed native limits.
Float32 reconstruction residuals range from 5.26e-6 to 1.53e-3; these are
reported, and they are not exact equilibria.

Sealed data: `trajectory_v4_replay_qualified/dataset.pt`.
SHA256: `70b80c6addbebba8cbde8cb7cc2fcf9d532d5dbb224f62fba6a64f7d9c9e65c2`.
Manifest SHA256:
`1ba2edec663fba366008c13458db62b63c6e9f74997a4d1e9a66f95e7bbbd735`.
The separate `result.md`, `data_summary.json`, and `schema_and_limits.md`
record coverage and limits. The sealed data files will not change.

Training started on GPU 0 at 02:39:47 UTC. Its whole wrapper has an
1800-second cap, including audits and cleanup. The primary, all five data
pools, and their split counts were checked before launch. Metadata confirms
5018 trainable parameters and 128 frozen tensors. The fixed recipe is
unchanged. Input hashes and accepted IDs are pinned in `v4_launch_inputs.json`
(SHA256 `b71958d8f6130777b8e728467c4a598f84a2a791b1b6fb0d8c14069f1edf85ac`).
No result is claimed from this launch record.

## Training and independent result

Training and private validation finished in 787.44 seconds. The optimizer
loop took 683.38 seconds. All 8192 updates completed. All input hashes stayed
fixed. All 128 frozen tensors stayed bitwise unchanged. The candidate SHA256 is
`fd66517d5ec193d0adaf6adf26b93caa55d534fd03adf6d2d93bca72e0a3e21a`.

V4 did not learn near-zero output across the private sets. Relative changes
in mean first update were +0.55% single, +3.02% mixed, +1.31% incremental,
and -3.68% coupled. Trajectory first-update error fell 6.23%. Its eight-query
target error rose 20.96%, from 3.46e-5 to 4.19e-5 cells. All 3312 private
queries were finite, with no reported commit rejection. Every equilibrium
update clipped; its median clip scale was 0.0283. This does not prove that
clipping caused the weak result. See `pilot_v4_training_review.md` under the
generated campaign directory.

The independent physical pair completed all four draws for both models.
Each used 120 steps and eight queries per step. Initial tensor hashes match
within every pair. The wrapper, source, and frozen-input audits pass.

| Draw | Initial state | Primary COM path (mm) | V4 COM path (mm) | Primary ms/step | V4 ms/step |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | Balanced | 6.921 | 6.657 | 116.68 | 117.34 |
| 1 | Undeformed | 176.766 | 173.382 | 114.48 | 115.21 |
| 2 | Balanced | 109.549 | 106.181 | 116.34 | 114.93 |
| 3 | Undeformed | 191.268 | 188.058 | 116.06 | 113.61 |

The two balanced cases improve only 3--4%. Neither stays near its initial
state. Undeformed cases need to settle; their movement is not an exact-zero
test. The report has no new pass threshold. Times include query, commit,
advance, and first-call costs. They do not certify speed in the frozen scenes.
Full rows are in `heldout_physical_v4_20261017/comparison.md` and `summary.json`.

The frozen quick-rest and accuracy checks started after this independent
evaluation. No final benchmark result is claimed in this section.
