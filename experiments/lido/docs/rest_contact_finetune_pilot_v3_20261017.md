# NIO fine-tuning pilot v3

Date: 2026-10-17. Status: full v3 training complete on one local L40 GPU.
The four-update incremental-only and eight-update all-data CPU checks passed.
They are integration checks, not candidates.

## Reason for this pilot

Pilot v2 reduces the first update at independently solved equilibria.
It still lets small errors grow over repeated queries. One held-out free
body reaches 0.01035 cells of error after eight queries. This fails the
intended fixed-point behavior. The full raw quick suite also failed all
12 scenes. G01 travel increased from 1.216 mm to 10.815 mm.

The current supervised data uses zero physical velocity. Query noise does
not change physical position, velocity, contact anchors, or the inertial
target. The mixed predictor changes only one body. These cases do not cover
the feedback of a small committed error into the next physical step.

The current trainer also discards each supervised batch after one query.
Its synthetic history differs from the history created by repeated learned
updates. Both history settings fail on the free-body example above.

## Data fixed before training

Keep both existing data pools. Add a separate pool with 96 requested training
states and 24 requested held-out states. Half are single bodies. Half are
separated mixed bodies. Use each source pool only within its original split.
Do not use any frozen benchmark state or reference-free evaluation state.

Use paired signs for tangent motion, rigid rotation, and random deformation.
Physical velocity RMS ranges from 1e-6 to 1e-3 cells per step. Physical
position noise has one tenth of that scale. Mixed states alternate one-body
and all-body activation. Keep X, X_prev, and V. Call native preparation to
build the objective and contact anchors. Solve for a separate target.

Certify a fresh native residual in float64. Also report the residual after
float32 reconstruction. For separated bodies, solve each active body and
then certify all bodies together in the common units. Record failed solves.
Do not replace failures with easier draws. Keep the exact data hashes and
accepted counts in the run metadata before training.

The incremental pool contains 92 accepted training states and 24 held-out
states. Four planned training states failed. They form two sign pairs at
1e-3 cells per step with beta=0.5. The native solve stopped reducing the
residual. Keep that coverage gap and all failed trials. The data hash is
`cbb64474380cfd0067e2a48c4d9ee02df863fde669444107e49e680fe8a76d31`.

A separate pool tests body contact. Keep 24 training draws and six held-out
draws of two or three stacked boxes. The strict static pool accepted none.
Some force-balanced states have a negative static lagged tangent. They are
not certified stable rest states. Keep the empty pool and all 30 failures.

For training, separately test whether the same draws provide valid targets
for the full incremental query objective. That objective includes inertia,
viscosity, friction, and fixed contact anchors. Require a fresh native
residual certificate, positive cells, body contacts, a matching local
objective gradient, and a positive full lagged-objective tangent. Keep the negative
static tangent in each record. Store physical state separately from target.
Call these incremental stationary targets. Do not call them stable rest
targets or use them as a benchmark reference. Keep this pool in a new file.
The successful small probe has incremental minimum curvature 0.734 and
native residual 1.55e-10; its static tangent is negative.

The separate coupled query pool accepted nine training groups and one
held-out group. All ten have a positive full lagged-objective tangent and an
exact match between the local objective gradient and native residual.
All ten have a negative static lagged tangent. The other 20 draws remain rejected.
These tangents hold contact weights fixed. The incremental tangent also
holds normal loads fixed. Positive curvature does not certify the Jacobian
of the fresh native residual near the target.
The data hash is
`45391b447e9bc9fc8b838e6876b040bf531e615653b1b83d0085080b66d842e2`.
The one held-out group gives limited coverage. Existing held-out sets are
development validation after repeated pilot use, not untouched final tests.

A separate numerical check recomputed the fresh native residual Jacobian
at all ten accepted targets. Central differences used 1e-6 and 5e-7 cells.
The symmetric part had positive minimum eigenvalues, from 0.06544 to 7.07469.
The largest relative change between step sizes was 1.574e-5 for that minimum.
The full Jacobian was not exactly symmetric. This supports the local query
targets. It does not certify stable physical rest or global convergence.
The finite-difference steps exceed the 1e-12 slip-norm floor. These are
finite-scale local estimates, not a proof of the derivative at zero slip.
All physical fields, anchors, and dataset bytes stayed unchanged.
The complete record is `coupled_native_jacobian_probe.json` under the run folder.

## Training fixed before the run

Start from the unchanged primary checkpoint. Keep the same network and
learned output format. Select the final checkpoint after 8192 updates.
Use AdamW with zero weight decay. Start at 6e-6 learning rate and use cosine
decay to 6e-7. Keep the primary gradient clip. Use seed 271017.

Alternate one supervised update and one active teacher replay update.
Choose the incremental pool for half of supervised updates. If the separate
coupled query pool has certified training and held-out targets, give it one
quarter of supervised updates. Split the remaining quarter equally between
the existing single-body and mixed-body pools. If the coupled pool is empty,
split the remaining half between those two old pools. Record the actual
choice and counts before training.
The actual v3 run will include the certified coupled query pool. Its shares
are 50% incremental, 25% coupled, 12.5% old single, and 12.5% old mixed within
supervised updates. Active replay still occupies half of all updates.

For each supervised update, use four consecutive queries at the same fixed
physical objective and solved target. Apply the loss at each query. Backward
each loss before committing that query. Average the four losses, then clip
gradients and update the weights once. Commit detached candidates and actual
history between queries. This trains on states visited by the current
network. It does not backpropagate through the physical solver or time.

Keep the losses on the raw shape proposal, the global centroid target, and
the fused position. Use a displacement floor of 1e-6 cells. The floor is a
loss scale. It does not gate updates or convert force into displacement.
Report 16384 supervised queries and 4096 active queries separately from the
8192 optimizer updates. Keep the active replay loss weights from v2.

For the new pool, choose a solved-target candidate 25% of the time, a
perturbed candidate 25%, and the physical predictor 50%. Choose tangent,
rotation, or random query perturbations equally. Half of mixed queries
change one body; half change all bodies. Keep old-pool query probabilities
from v2. Query perturbation RMS remains log-uniform from 1e-6 to 1e-2 cells.
For the coupled pool, use 50% solved-target, 25% perturbed, and 25% predictor
candidates. Use the same one/all-body and perturbation-mode choices.

Fix active replay so that prescribed pins advance before each new physical
step, as they do in the normal training and benchmark drivers. A regression
test already fails on the old replay code. Preserve that failure record.

## Commit identity and tests

A separate CPU probe found tiny voxel shifts from fusion with an exact zero
proposal. The centroid arithmetic differs between fusion and physics.
The focused identity tests now pass with a common centroid calculation.
Keep this numerical change separate from the learned update. Do not alter input construction.
Measure its runtime and accuracy with the primary weights as well.

The private held-out report now checks each raw proposal for nonfinite
values. The old report could call a run finite after commit rejected a bad
proposal. The failing-before test used a real network with a NaN head.
Do not infer success from an unchanged committed state after rejection.

Tests must check stored physical state and anchors, paired signs and split
isolation, native residual certificates, pin advancement, and gradients on
both learned heads across a committed query chain. A chain must preserve
the physical objective while updating the candidate and history.

The combined focused check passed 135 tests with nine CUDA-only skips.
The all-data CPU smoke completed eight updates and 16 supervised queries.
All recorded proposals were finite. Full repository pre-commit found
existing errors in unrelated notes and old documents. Its formatting edits
stayed in an isolated validation clone. Scoped checks cover this change.
Both changes are committed locally: `178d5a0c0` for fusion and `a92cf9eee`
for data and training. The full run records source hashes before and after.
Its first launch stopped before training because the wrapper had created
the output folder. The corrected wrapper keeps its record in a separate
folder. Preserve that failed launch. It changed no weights.

## Evaluation and risks

Use the unchanged frozen quick suite first. Keep all 12 scenes, all bodies,
all failures, and the fixed time cap. Verify the frozen input hashes before
and after each run. Formal qualification remains pending. Report raw
measurements as such. A quick failure cannot become a formal pass.

Run reference-free A1 and A2 on all 192 states and the same 12 rollouts.
Keep the 4.5% force target and all rollout eligibility checks. Report runtime
per step next to the primary, with shared GPU load marked. The new network
has no added inference operation. Any fusion arithmetic cost is separate.

Finite training data cannot prove an exact zero update for every state.
Long-horizon stability, coupled contacts, very stiff materials, and finite
precision remain risks. Reject a candidate that becomes quiet by failing
to correct nearby states. Do not relax a benchmark limit to accept it.

## Completed training

All 8192 updates completed. Training and validation took 923.88 seconds.
The wrapper took 927.03 seconds, including input checks. It recorded outside
GPU jobs. Training time is not inference speed. The final checkpoint SHA256 is
`2783f99dbbf04ba85c50da9fb034dd0287788e09e5545970107a2cd437f2560c`.
The primary, all four datasets, frozen inputs, and source hashes stayed unchanged.

The supervised populations were 2048 incremental, 1014 coupled, 535 mixed,
and 499 single-body updates. There were 1557 balanced-target, 1107 perturbed,
and 1432 predictor updates. They used 16384 supervised queries in total.
Active replay used 4096 updates and queries.

| Validation population | Primary first balanced update, cells | v3 first balanced update, cells | Primary error after 8 balanced queries, cells | v3 error after 8 balanced queries, cells |
| --- | ---: | ---: | ---: | ---: |
| Single | 4.446e-4 | 8.050e-6 | 1.047e-2 | 5.355e-5 |
| Mixed | 1.548e-4 | 3.241e-6 | 4.938e-4 | 7.607e-6 |
| Incremental | 9.467e-4 | 1.480e-5 | 8.466e-3 | 6.070e-5 |
| Coupled | 2.837e-4 | 2.407e-6 | 5.485e-3 | 6.262e-6 |

All raw validation queries were finite. No query was rejected. These means
do not prove a fixed point. The worst single-body error after eight balanced
queries was 5.743e-4 cells. Incremental input noise grew on average from
9.363e-5 to 1.207e-4 cells. The coupled predictor improved only from
1.869e-3 to 1.780e-3 cells. That population has one held-out group.
Keep these limits with the improvements.

## First acceptance results

Reject this candidate. Reference-free A1 is 4.70665348% and A2 is 4.68183298%.
Both exceed 4.5%. Each pass includes all 192 states with zero failed or
excluded states. The same-source primary gives 4.53504822% and 4.48110635%.
Only 11 of 12 rollouts survive. One fails at step 283 with 445 inverted
cells. Full eligibility is false; peak penetration is 6.203 radii.

G01 completes all 600 steps and 4800 queries. Maximum COM travel is
1999.1311 mm during the scored second. The limit is 0.125 mm. Maximum support
loss is 356.667 ms against a 10 ms limit. No query is rejected, nonfinite,
or inverted in that scene. The same-source primary reaches 1.19854 mm and
1000 ms. It also fails. Formal status remains `inputs_not_ready` because
reference qualification is missing. The full 12-scene raw pair is pending.

Measured G01 runtime is 216.474 ms per step for v3 and 138.882 ms for primary.
V3 shares its GPU with an outside process. The primary samples are clean.
These measurements do not qualify a speed comparison. Primary reference-free
rollouts take 129.064 ms per step. V3 takes 171.087 ms per step across
3583 completed steps, with shared GPU load. This pair does not qualify speed.

The failure starts in the first physical step. A separate 12-step prefix
diagnostic shows a 24.10 micrometre local-x translation target at query 1,
while the native lateral net force is below 1e-10 N. Query 2 moves against
the restoring lateral force in all 48 observed body-query pairs. Fusion
follows the target within 0.024 micrometres. This directly identifies a
translation-head error. Shape can still affect later inputs. The prefix
uses the same initial tensors but is not bitwise equal to the full trace.

Input, checkpoint, scorer, and runtime source checks pass. The frozen inputs
and primary weights are unchanged. Keep all failed results.

Records: `finetune_pilot_v3/summary.json`, `detailed_validation_summary.json`,
and the full per-query files. The wrapper audits are in
`finetune_pilot_v3_record/`. All paths are under the campaign generated folder.
