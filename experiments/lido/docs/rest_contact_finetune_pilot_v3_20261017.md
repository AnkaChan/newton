# NIO fine-tuning pilot v3

Date: 2026-10-17. Status: preparation. No full v3 pilot has started.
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
