# Long-horizon contact criteria

Date: 2026-10-18. Status: proposed development criteria. No solver change,
training run, model query, or GPU job was made for this note.

The aim is to keep balanced bodies at rest through many physical steps.
A small error on one fixed query objective is necessary but insufficient.
Position errors become velocity. They then change the predictor, contact
state, and later network inputs. Validation must measure that feedback.

## The current gap

- The equilibrium reports run eight queries on one fixed objective.
  They do not advance physical time.
- Active training replay resets after 32 queries, or four physical steps.
- The independent physical checks run for 120 steps at each draw's timestep.
- The frozen quick benchmark runs for 600 steps, or 2 seconds. Its scored
  settling window is 1–2 seconds.
- The frozen full benchmark defines 3600 steps, or 12 seconds. It keeps
  the settling gate and adds the 2–12 second rest window. No campaign
  candidate passed quick screening, so no full candidate run was made.

The main gap is long physical validation during training, and exposure to
the late states that a learned solver creates. The frozen acceptance test
already has a longer protocol. Its definition remains unchanged.

## Separate development rollouts

Use independent scene draws and fixed training/validation splits. Save the
initial positions, velocities, material data, contacts, history, and hashes.
Run each model from identical saved initial tensors. Do not train on frozen
benchmark states.

Use continuous physical episodes. At each physical step, prepare the normal
objective, run eight solver queries, commit, and advance. Carry position,
velocity, support state, and history into the next step. Do not reset the
state at a reporting endpoint or replace the student state with a teacher
state. Static external forces remain active.

For this development proposal, use dt = 1/300 s and report at 2, 12, and
30 seconds: 600, 3600, and 9000 physical steps. These are proposed separate
development horizons, not edits to the frozen protocol. Record every step.
Use fixed one-second windows to show decay, persistence, or growth. Keep
the initial transient and all later windows visible.

Keep three populations separate:

1. **Balanced starts.** Use physically stationary, supported states with
   consistent history. Validate their balance and stability independently.
   The current coupled query targets do not meet that requirement.
2. **Small disturbances.** Apply fixed, recorded position or velocity
   disturbances to qualified independent states. Measure whether motion
   decays without contact failure. Dry friction can permit a different
   final resting position, so return to the exact original position is
   not a universal target.
3. **Active motion.** Preserve the existing moving-scene accuracy and
   survival checks. A solver that merely freezes bodies must fail these.

## Measurements at every horizon

Report each body and interface. Keep means, upper quantiles, and worst
cases. A mean must not hide a failing body or a small failing subgroup.

| Measure | Definition | Failure it exposes |
|---|---|---|
| Cumulative COM travel | Sum the length of every COM increment from a fixed anchor. Report both world and support-relative traces. | Sliding and back-and-forth motion, even if final displacement is small. |
| COM offset | Distance and signed components from the anchor. | A persistent directional bias. |
| Late motion | COM speed and nodal RMS speed in each fixed one-second window, including their peaks. Also separate mean velocity from its fluctuating part. | Residual drift, internal motion, oscillation, and growing motion. |
| Nodal and shape error | Nodal RMS and maximum against the balanced reference; also shape error after a proper rigid alignment. Report the removed translation and rotation separately. | Deformation or rotation hidden by a stable COM. |
| Contact and survival | Support-loss duration, penetration, inversions, nonfinite values, rejected updates, and first failure time. | Apparent low drift caused by invalid or lost contact. |
| Runtime | Total solver time divided by completed steps, beside the baseline and the planned step count. | A stability gain bought with unacceptable cost. |

Use SI units and cell units. Define each support frame with fixed material
correspondences and an explicit degeneracy policy. A failed frame fit is
unknown, never zero motion. A moving support needs both world and relative
traces: either alone can hide a failure. Separate tangential sliding from
normal compression and settling.

Use the fixed physical masses for COM. Compute nodal RMS from Euclidean
position errors over free nodes in each body. Report pinned-node motion
separately. A body with no free nodes has no free-node error measure; mark
it not applicable. Use the same free-node weights for the proper rigid
alignment, and report degenerate fits as unknown.

Do not replace cumulative travel with endpoint displacement. Do not demand
monotonic total-energy decay for general moving scenes with external work.
Do not turn force magnitude alone into a displacement tolerance.

Keep every planned case. If a run stops, retain its failure time, completed
duration, partial metrics, and missing duration. Partial cumulative travel
is only a lower bound. Do not fill an unused trace tail with zeros or count
a short failed run as a speed improvement.

The current private physical runner can label a finite fallen or inverted
trajectory as complete. Completion is not a pass. Also keep residual labels
explicit: the residual after physical advance belongs to the newly prepared
objective. It is not the previous step's final-query residual.

These development measurements add no new frozen pass thresholds. The
frozen 0.125 mm settling allowance, 1.25 mm full-window allowance, support
rules, and validity rules remain unchanged. The existing 4.5% force gate,
12-of-12 rollout survival, penetration eligibility, and runtime comparison
also remain required. Formal reference qualification is still incomplete.

## How to use these measurements during training

Save checkpoints at fixed update intervals. Evaluate the same fixed
training subset and fixed held-out subset. Plot each horizon metric against
optimizer updates, alongside the existing one-query and eight-query errors.
Use the same planned schedule for compared recipes. Do not select a
checkpoint from the frozen test score.

Use those curves to judge convergence. Do not stop only because a fixed
update count has elapsed. Define the minimum meaningful improvement and
the number of checks without that improvement before a run starts. Base
the improvement level on measured validation variation. Keep the best
eligible validation checkpoint. Do not accept a checkpoint that fails
accuracy. Revise the recipe if degradation persists through the planned
checks. One poor check alone does not establish failure. A plateau above
the required level means the method has stalled. It does not mean that
the stability problem is fixed.
Training loss alone is not a stopping rule. The approved compute limit
still applies. This monitoring and stopping logic is not implemented yet.

Extend the physical episodes used to collect student states. A staged
increase from 4 to 32, 128, and 512 physical steps is a proposed curriculum,
not an implemented change. Later student states need valid target solves
and active-behavior checks. Longer replay alone does not give gradients
through physical time.

The current `Step.commit` and `Step.advance` run without autograd.
Supervised chains also detach committed states. Thus a loss computed at
the end of a long rollout cannot train earlier decisions through the
current path. True multi-step training needs an explicit gradient design
and tests. Short differentiable windows with carried state are one option;
they would still give truncated gradients. Contact changes and memory cost
must remain visible limitations. This note does not claim that such a
training path exists.

No new GPU budget is assumed. The old campaign has stopped. New long runs
need a concrete allocation within an authorized budget. No OSMO job or
push follows from this note.

Evidence: [equilibrium error audit](rest_contact_equilibrium_error_audit_20261018.md),
[physical and quick results](rest_contact_pilot_v6_raw_evaluation_20261017.md),
[active replay](../equilibrium_finetune.py#L470),
[physical advance](../step.py#L647), and
[frozen windows](../bench/rest_contact_metrics.py#L365).
