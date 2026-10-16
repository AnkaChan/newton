# Ghost sliding: proposed fix plan

Status: proposal for Anka. No solver edits or jobs have started. Date: 2026-10-16.

**Goal:** Stop drift and unstable contact with the existing saved weights first.

**Approach:** Keep the learned shape update. Test a physical center-of-mass
correction and a separate check on proposed states. Measure both changes on
the same frozen benchmark. Fine-tuning is a later option if these tests fail.

**Code:** PyTorch, NIO `Step`, `Fusion`, the contact derivatives, and the OSMO
dispatcher. Use the primary cooled epoch-80 model. Its saved epoch is 85.

**Test contract:** `rest_on_contact_benchmark_freeze_v1.md` and its linked
manifest. The original specification is `rest_on_contact_benchmark_plan.md`.
The freeze rule takes precedence over that document's older selection rules.

## Fixed constraints

- Keep all 12 scenes, exact meshes, starts, seeds, pins, material values,
  friction, gravity, time step, measured bodies, and support graph.
- Keep eight network queries per physical step. Keep 600 quick steps and
  3,600 full steps. Keep the original scoring windows and thresholds.
- Report COM travel and total time without valid support. Add no new physical
  pass threshold. Keep invalid states, missing data, and timeouts visible.
- Never drop a body because it starts moving. Never smooth or subsample the
  scoring traces. Never zero velocity, recenter bodies, or lock free bodies.
- Keep the primary checkpoint bytes unchanged in the first campaign.
  SHA256: `46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
- Record separate identities for the frozen test, scorer, solver, and weights.
  Verify test hashes before and after each run.
- Keep code on the assigned branch until an approved commit is needed.
  Preserve other agents' changes. Use remote `lido` only. Keep checkpoints,
  state sets, and videos outside code branches. Follow repository rule 8.

## What the evidence supports

The learned head supplies a center-of-mass target. Fusion places the body at
that target. The next physical step turns the displacement into velocity.
This path can impose drift even when a physical force balance would have no
translation. It is the first cause to test, not a complete diagnosis.

The primary head also supplies the norm used for the shape correction. Keep
that output and all trained weights. Simply selecting `implicit_contact` is
unsupported for this model. Changing the head mode or norm source can load a
different architecture. That would not be a clean comparison.

The saved traces also contain inverted cells in O04 and O06. The current
commit check rejects nonfinite energy but can accept finite inverted states.
A center-of-mass correction alone cannot repair a bad shape proposal.

There is a measurement gap. The previews measured world-space COM travel.
They did not measure support-relative COM travel or total support-loss time.
The Newton comparison is also unfinished. No preview is a complete passing
benchmark result.

## 1. Complete and audit measurement before testing fixes

- [ ] Implement the two existing checks at every committed physical step.
  Use float64 reductions. Keep all 23 free bodies and all 24 expected support
  interfaces. Ten object interfaces also need support-relative COM traces.
- [ ] Resolve the unfinished support-patch vertex lists and numerical
  degeneracy tolerances in a visible scorer specification. These were not
  fully defined in the preview. Submit any semantic choice to Anka before
  using it. Do not treat missing details as permission to loosen the test.
- [ ] Validate the scorer with known traces: constant drift, reversed motion,
  common movement of a stack, separate support motion, and three versus four
  missing support intervals. A moving body must remain in the scored set.
- [ ] Have a separate reviewer check the scorer against the frozen contract.
  Hash the approved scorer before any fix comparison. Preserve the original
  frozen bundle; publish scorer completion as a linked, separate record.
- [ ] Use the budgeted B0 quick job in section 4 for the unchanged primary
  model's first complete scoring run. Keep the old videos and measurements
  as preview evidence. Do not add an extra unbudgeted baseline run.
- [ ] Build the already proposed Newton VBD comparison with actual ground and
  body contact. Check contact clearance, mass, pins, friction, and convergence.
  Keep the 59-minute preparation cap. If a case fails qualification, mark it
  unresolved. Do not replace the case or relax its threshold.

If scorer completion or reference qualification is unfinished, report
`inputs_not_ready`. Stop before the four comparison jobs. State what remains
unresolved. Do not select a candidate on incomplete qualification or silently
extend preparation beyond its cap.

Reuse `bench/states.py`, `bench/tier_rollout.py`, and `rollout.load_network`.
Keep the scorer and reference adapter separate from solver changes. Any
benchmark bug correction needs an exact diff, a version record, and a notice
to Anka after the change and before relying on its results.

## 2. First fix: replace only the learned translation

Work in `step.py` and use the existing contact derivatives and `Fusion`.
Keep `translation_mode="lognorm"` and `global_norm_source="translation"`.

For each query:

1. Run the same network. Retain its shape correction and learned norm.
2. Fuse the shape proposal while preserving the body's current COM.
3. Re-evaluate contact on this shape. Solve the small, coupled translation
   system for all free bodies. Keep held pins exact.
4. Commit the resulting proposal through the usual physical-step flow.

The correction has the form

\[
J_c\,\Delta c=-r_c,\qquad c_{\mathrm{new}}=c+\Delta c.
\]

Here, \(r_c\) is the existing inertial/contact force residual. \(J_c\) is
its coupled translation approximation. Reuse NIO's units and factors rather
than copying a separate formula. At zero residual, the correction is zero.
The system includes ground contact, body contact, damping, and friction.

Use one coupled correction per network query for this first arm. Keep the
existing translation trust-bound rule, with its one-cell base limit. Log remaining residuals in a
diagnostic trace. Do not add them to the benchmark's pass criteria.

This is an approximate correction. Its friction load is lagged. One correction
may not converge. It also cannot recover contact absent from the pair list.
Check those limits before attributing all remaining drift to the network.

- [ ] Add focused checks for zero residual, free fall, a loaded contact, a
  coupled two-body contact, and exact held pins. Use separate development
  fixtures. Verify that a body with real sliding momentum can still slide.
- [ ] Record the learned translation proposal, physical correction, and
  residual before and after fusion on short diagnostic traces. This tests
  whether the proposed mechanism explains the change.

## 3. Separate fix: check a proposal before accepting it

Test this independently because the shape instability may have a different
cause. Work in the query/commit path and reuse existing energy/contact code.

- [ ] Check the new candidate for nonfinite values and cell inversion.
  `QueryOutput.inverted` describes the old query state; it is not enough.
- [ ] Use a bounded line search with trial scales 1, 1/2, 1/4, and 1/8.
  Require a valid candidate and descent of a consistent incremental physical
  objective. Check that the chosen objective matches the lagged-load
  friction gradient before using this acceptance rule.
- [ ] Hold physical-step slip anchors fixed during all trials. Hold the
  lagged friction load fixed within each objective comparison. Refresh
  contact geometry without resetting the physical slip anchor.
- [ ] Accept or reject the coupled scene together. Do not combine accepted
  and rejected bodies from the same contact proposal. Refresh history and
  derivatives from the accepted state.
- [ ] If all trials fail, report nonconvergence. Retaining an old state must
  never become a false rest pass. Preserve attempted invalid-state records.
- [ ] Check inversion, joint acceptance, slip-anchor preservation, and failed
  search reporting on separate development fixtures.

Do not add an analytic fallback in this first comparison. If every learned
direction fails, an analytic descent fallback is a later named experiment.
Keeping it separate makes the first result easier to explain.

## 4. Compare four variants, then run the full test

| Variant | Translation | Proposal safeguard | Weights |
|---|---|---|---|
| B0 | Current learned target | Current behavior | Original |
| C0 | Physical correction after the shape update | Current behavior | Original |
| S0 | Current learned target | Bounded candidate check | Original |
| CS | Same as C0 | Same as S0 | Original |

- [ ] Run all four on all 12 quick scenes. Freeze each variant's source
  revision before submission. Record every failure and all added solve work.
- [ ] A full-test candidate must pass every quick scene and all validity
  checks. If more than one passes, prefer the simpler change, then the lower
  runtime. Do not average away failed bodies or interfaces.
- [ ] Run B0 and the selected candidate on the full suite. Report the two
  measurements by scene, the failing body/interface, validity, and runtime.
  Show paired videos with the same fixed initial-state camera.
- [ ] If no variant passes the quick screen, stop this campaign and report
  the remaining failure. Do not quietly tune the benchmark or launch a sweep.

Keep eight network queries. Physical solves and line-search trials still cost
time. Report that cost. A slower solver must fit the frozen deadline or receive
a timeout result. Do not shorten the test to make it fit.

## 5. OSMO execution and proposed budget

Use the existing dispatcher inbox and evaluation job path. Do not submit a
training job. The existing benchmark worker divides checkpoints between GPUs;
one checkpoint therefore does not use four GPUs. Add scene-level division for
this suite: three frozen scenes per GPU, then merge all 12 results.

Pin the exact solver revision, scorer hash, input manifest, and checkpoint
hash in each job. Use an isolated job directory. Stage the verified checkpoint
as an input asset. Do not fetch a substitute model if its old branch is absent.

Enforce deadlines inside the allocation, with a reliable job-level stop.
Dispatcher polling alone is too slow. Check the available OSMO timeout controls
during implementation. Count setup, output, failed attempts, and restarts in
allocated GPU time. Disable automatic retries and training follow-up scripts.

| Stage | Jobs | GPUs per job | Maximum per job | Planned GPU-hours |
|---|---:|---:|---:|---:|
| Scorer/reference qualification | 1 | 4 | 59 min | 3.93 |
| B0, C0, S0, CS quick comparison | 4 | 4 | 20 min | 5.33 |
| B0 and selected candidate full comparison | 2 | 4 | 59 min | 7.87 |
| Total planned allocation | | | | 17.13 |

Propose a **20 allocated GPU-hour campaign cap**. The spare 2.87 GPU-hours
cover overhead and failed attempts, not extra experiments. Stop at the cap.
Four quick variants can run together if 16 GPUs are free. Otherwise queue them.
Do not cancel other users' jobs. Queue time is separate from allocated runtime.

The quick target remains 10 minutes, with a 20-minute maximum per variant on
four GPUs. The full maximum remains 59 minutes per variant. These limits are
budgets, not measured performance guarantees for the proposed changes.

No OSMO order has been written or submitted for this proposal. The dispatcher
needs a new rest-evaluation entry point before these jobs can run.

## 6. Fine-tuning only if the first campaign leaves a clear gap

Prefer the inference change if it passes the full suite and the independent
motion controls. If shape quality or remaining head bias still limits it,
propose a small fine-tuning run of the existing model, with a separate budget.
Do not train a new model from scratch.

Use new contact and rest states, plus moving and free-flight states. Derive
targets from converged physical solves. Include irregular supports and coupled
loads. Keep separate development validation data. Check that better rest does
not come from suppressing all motion.

Never train on the 12 frozen scenes, their trajectories, or copies of their
states. Do not use the frozen test for epoch-by-epoch model selection. Select
on the separate validation set, then evaluate the chosen model once. This
small, already viewed benchmark is a regression suite, not a blind test of
generalization.

## Review points

The recommended first intervention is C0: physical translation with the
trained shape update and norm preserved. Test the safeguard separately to
learn whether it addresses the object-contact instability.

Anka's review is needed for this proposed experiment order and its 20 GPU-hour
cap. The missing scorer details and the Newton contact mapping must be made
explicit before fix results can receive a complete benchmark score. If those
checks expose a test bug, preserve the old bundle and notify Anka of the exact
correction. Never change a test to improve a solver's score.
