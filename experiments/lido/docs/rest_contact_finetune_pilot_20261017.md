# NIO equilibrium fine-tuning pilot

Date: 2026-10-17. Status: implementation and validation in progress.

Anka authorized fine-tuning and OSMO in this session. She then asked the agent
to continue on its own. Pushes remain unapproved. The primary checkpoint and
the frozen benchmark stay unchanged.

## Hypothesis

The current network can represent zero updates. Its training data does not
certify force balance. Its energy loss can give small drift a weak penalty.
Test whether explicit equilibrium targets reduce the learned bias. This is
an empirical test. Fine-tuning cannot prove an exact zero-update invariant
for every possible body and contact.

## Fixed first pilot

- Start from primary SHA256
  `46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
- Keep the architecture, physical equations, fusion, and inference options.
  Add graph references to query outputs so training can see both proposals.
- Generate 48 training and 12 held-out small bodies with separate seeds.
  Cover free rest, plane support, and a pinned face. Vary stiffness, density,
  contact stiffness, damping, size, and yaw. Save failed solves as failures.
- Solve static elasticity, gravity, and normal contact in float64. Certify
  the full native incremental residual with natural inertia and fresh contact
  anchors. Recompute target residuals after casting to float32.
- Alternate one supervised query and one active replay query. Half of the
  supervised queries start at equilibrium. Another 35% use position changes
  from `1e-6` to `1e-2` cells. The remaining 15% start at the inertial predictor.
  Half use a valid prior query history.
- Supervise the shape proposal, centroid target, and fused position. Each
  loss uses a displacement scale. It does not use force magnitude as a
  displacement scale. Use `log1p(error_squared / scale_squared)` with a
  `1e-3` cell floor for rest data. Weight bodies equally.
- Sample independent active scenes from the existing sampler. Use 2048 cells
  per scene. Keep the primary model as a fixed teacher. Replay four physical
  steps with eight queries each. Match its proposals and fused position with
  a `1e-2` cell floor. Retain the original energy loss with weight 0.1.
- Run 2048 optimizer updates with AdamW. Start at `3e-6`. Use a cosine decay
  to `3e-7`, zero weight decay, and the primary gradient clip setting.
  Reset optimizer moments. Save a new checkpoint under `generated/`.
- First run a short local integration check. This checks the data and
  gradient path. It is not a separate selected candidate.

The initial rest targets have one body each. They do not cover object pairs,
stacks, slopes, or moving supports. Active replay retains some multi-body
coverage. This limit may prevent generalization to the frozen rest suite.

## Evaluation

Keep all frozen scenes, inputs, thresholds, and protocol. Check their hashes
with `rest_contact_inputs` before and after runs. Never train on these scenes
or the reference-free accuracy state set.

Measure held-out shape, translation, fused update, and eight-query error
before and after training. Check equilibrium, nearby, and predictor queries,
with and without history. These are development checks, not the frozen test.

Run the frozen quick rest suite with B0 and the new checkpoint. Use the same
batched automatic fusion backend. Keep per-body and per-interface failures.
The reference certificate is still absent. Raw metrics must keep
`inputs_not_ready`; do not claim a qualified benchmark pass.

Run existing reference-free tiers A and B for both checkpoints. Report the
eight-query remaining-force score and all 12 rollout outcomes. The published
4.5% target was rounded; the historical A1 value is 4.540699671%. Report exact
fresh values and the literal 4.5000% target separately. Do not silently relax
the gate. Report milliseconds per physical step beside each result.

Reject a candidate that loses the accuracy or survival gate. Do not hide
failed training, data solves, invalid states, or failed rollouts. Do not pick
a checkpoint from frozen test performance. Select the pilot's final checkpoint
as specified before training.

## Execution notes

The OSMO client is absent on this VM. The existing internal submission host
does not resolve here. SSH to its documented private address timed out.
No job was submitted. Local L40 GPUs are available, so the pilot proceeds
locally. The existing OSMO template pushes reports automatically; it cannot
be used unchanged without separate push approval.

Record all outputs in `generated/rest_contact_fix_20261016/`. Count local and
cluster allocation time against the retained 20 GPU-hour campaign budget.
Include setup and warm-up in invocation clocks. Record later changes to this
pilot before running them.

## Preparation results

All 48 training and 12 held-out targets passed certification. No target was
dropped or replaced. The largest float64 residual was `7.27e-11` in solver
units. The largest recomputed float32 CPU residual was `5.15e-6`. Float32
targets are therefore approximate equilibria. Each target also passed the
static tangent stability check, with a recorded numerical allowance for
rigid null modes.

The first two integration attempts found reporting bugs. One included tensors
in the JSON manifest. Another called a missing scene serialization method.
Both logs remain in generated storage. The third attempt completed eight
updates and held-out evaluation. This checkpoint is only an integration
artifact. The 2048-update pilot starts again from the primary checkpoint.

The focused CPU suite passed 48 tests. The changed files passed pre-commit.
The required `uvx pre-commit run -a` ran in an isolated worktree. It found
existing Ruff errors in `notes/build_walkthrough_html.py` and existing typo
errors outside the changed files. No shared notes were changed.
