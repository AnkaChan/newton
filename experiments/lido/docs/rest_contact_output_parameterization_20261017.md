# NIO output parameterization: evidence and conditional options

2026-10-17. This note reports a read-only source review and a small CPU probe.
It proposes no change to the active v3 run. The proposed output gates below are
not implemented. No frozen state was used for training or for this probe.

The current network can express exact zero. However, its normalized direction
heads make shrinkage of the raw direction a weak route to zero at the measured
values. Fine-tuning lowers the learned lengths. This does not guarantee zero
for every balanced body, contact state, or history.

The raw primary and v2 rest runs both passed 0 of 12 scenes. Formal status stays
`inputs_not_ready` because reference qualification is pending. Shared GPU load
makes their speed measurements unqualified. See
[the evaluation record](rest_contact_fix_evaluation_20261017.md).

## What the source enforces

The shape field is `exp(log_norm) * raw / sqrt(body_mean(raw^2) + eps^2)`.
The translation uses the same form with one direction per body. Both use
`eps = 1e-3`. Thus raw zero gives exact zero at finite log length. A positive
exponential alone does not make zero unreachable. See
[shape normalization](../network.py#L329),
[shape scaling](../step.py#L262), and
[translation scaling](../step.py#L434).

For raw norm `q`, the logarithmic sensitivity of normalized amplitude to `q` is
`eps^2 / (q^2 + eps^2)`. It is very small when `q` is much larger than `eps`.
Reducing `log_norm` remains effective, but its exponential approaches zero
asymptotically in real arithmetic. Float underflow is not a useful design rule.

Zero residual does not zero the network input. Geometry, history, flags, and
contact features remain. The residual direction is divided by its body RMS,
with floor `1e-12`; its log RMS is a separate feature. Small residual noise above
that floor can still give a substantial direction feature. See
[feature construction](../features.py#L75). Global body attention also lets
another body's state affect this body's output. See
[global readout](../global_translation.py#L271).

The fusion centroid correction must also preserve zero. The current fix uses
the same current centroid as the target builder. It addresses a separate
rounding mismatch; it does not force the network proposal to zero. See
[fusion](../fusion.py#L615).

## Measured heads on independent heldout states

The CPU probe used two saved heldout plane cases, three saved checkpoints, and
the first query at each balanced target and its physical predictor. It used two
CPU threads and no CUDA. It took 0.70 s. These were natural float32 states, not
synthetic inputs with a forced zero residual. Their native target residuals
were `2.82e-6` and `8.05e-7`. The two elastic moduli were 28.8 and 566.9 kPa.

| Checkpoint | Case | Shape raw RMS | Shape log length | Translation raw norm | Translation log length | Fused update RMS, cells |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary | 1 | 9.341 | -8.338 | 3.632 | -12.737 | 3.469e-5 |
| v1 | 1 | 9.451 | -8.577 | 3.862 | -12.568 | 2.805e-5 |
| v2 | 1 | 10.453 | -10.073 | 4.916 | -14.225 | 4.817e-6 |
| Primary | 7 | 13.120 | -8.471 | 4.307 | -13.630 | 1.491e-5 |
| v1 | 7 | 12.924 | -8.593 | 4.222 | -12.721 | 1.293e-5 |
| v2 | 7 | 12.865 | -10.060 | 6.077 | -13.635 | 2.811e-6 |

The measured shape radial sensitivities are `5.81e-9` to `1.15e-8`.
Translation sensitivities are `2.71e-8` to `7.58e-8`. These are analytic
sensitivities computed from raw norms, not measured optimizer gradients.
The raw directions remain thousands of times larger than `eps`. In these
cases, v2 mainly reduces shape length through its log readout.

The predictor is a different input. Its native residual is 0.502 or 0.150.
Primary predictor update RMS values are `2.429e-3` and `1.984e-3` cells;
v2 values are `1.393e-3` and `1.149e-3`. These output sizes alone do not show
whether the correction is accurate. They show why a rule learned only at the
balanced target need not solve the physical predictor.

Full records, checkpoint hashes, and the unchanged source identity are in
`generated/rest_contact_fix_20261016/output_parameterization_probe_20261017.json`.
The probe uses the current fusion fix. It is not a frozen benchmark result.

## What the saved losses do and do not show

Both fine-tunes used learning rate `3e-6`, decayed to `3e-7`, and gradient norm
limit 1.0. The saved checkpoint config's older learning rate is not the actual
fine-tune rate. The displacement loss divides body errors by target displacement
energy plus a floor squared, then applies `log1p`. At a zero target, normalized
shape amplitude is almost independent of raw direction radius at these norms.
See [loss](../equilibrium_finetune.py#L56) and
[clipping](../equilibrium_finetune.py#L418).

| Run and update kind | Clipped / total | Median raw gradient norm | Mean loss, first to last quarter |
| --- | ---: | ---: | ---: |
| v1 balanced target | 61 / 518 | 0.268 | 0.465 to 0.0247 |
| v2 balanced target | 2050 / 2050 | 58.121 | 5.421 to 1.971 |
| v2 predictor | 642 / 642 | 38.485 | 3.579 to 1.683 |
| v2 active replay | 934 / 4096 | 0.379 | 0.0299 to 0.0320 |

V2 used a `1e-5` cell rest floor; v1 used `1e-3`. V2 also changed the data and
update count. This is not a controlled test of more updates. The median v2
balanced gradient scale after clipping was 0.0172. Yet its loss and heldout
updates improved. Clipping therefore does not prove that learning failed.
Saved total norms cannot establish gradient conflict with active replay or
identify a head-specific learning-rate limit. Raising the loss weight alone
does little to the clipped gradient norm; Adam's history also matters.

The saved summary is
`generated/rest_contact_fix_20261016/saved_finetune_loss_review_20261017.json`.
More updates or a larger learning rate alone do not have enough support here.

## A zero query is not a balanced physical step

[Step.prepare](../step.py#L552) sets the inertial target to `Y = X + V + g`,
then starts the candidate at `Y` on unpinned nodes. Thus a force-balanced
physical state with `V = 0` still starts its solve away from `X` under gravity.
The network must return to balance within eight queries on every physical
step. Zero proposal at the balanced candidate is necessary, but is not enough
to prove this return or prevent velocity feedback from a small solve error.

The saved plane heldout rows support this distinction. Each mean below uses
eight rows, including both history settings. These are independent heldout
errors against the target, not benchmark COM travel.

| Start | Mean initial error, cells | v1 mean error after 8 queries | v2 mean error after 8 queries |
| --- | ---: | ---: | ---: |
| Balanced target | 0 | 3.571e-5 | 9.630e-6 |
| Physical predictor | 2.563e-3 | 1.835e-3 | 1.398e-3 |

These values come from each run's `heldout_after.json`. V2 improves both cases,
but its predictor solve leaves a much larger error than its balanced start.

V3 adds incremental data with 50% predictor draws within that population and
supervision along committed query chains. This addresses a real difference
between the target and the starting candidate. It remains an empirical test.
Its results must be measured before changing the current run.

## Ranked options if v3 fails

1. **Small learned-gate trial, with limited claims.** Add two separate scalar
   readouts of the existing global body latent. Use `ReLU(w*h + b)`, initialize
   `w = 0`, `b = 1`, and multiply shape length and translation increment
   separately. This preserves the original mapping at initialization and can
   produce exact zero over a finite region of latent states. It uses no physical
   force threshold. Existing state and stiffness conditioning remains available.
   It does **not** guarantee zero at every equilibrium. The gate can close on a
   needed small correction. A negative gate has zero derivative through that
   branch; other samples or latent changes may reopen it, but need not do so.
   Even a zero-target loss can approach the ReLU boundary without crossing it.
   Gates above one can also enlarge active proposals. Test nearby predictors,
   tiny active corrections, mixed resting/active bodies, history, and pinned
   bodies on independent data. A good finite test still is not a universal proof.

   A signed linear alternative is `gate = 1 + head(latent)`, with zero weights
   and zero bias. It also preserves the primary mapping at initialization and
   reaches zero at finite parameters. It has no inactive ReLU region, so a
   nonzero correction target can drive the gate away from zero. However, zero
   lies on a latent hyperplane, not an open region. Small changes can reverse
   the proposal direction. This may restore a needed correction or harm active
   convergence. It still gives no universal balance identity. Compare these
   two learned-gate forms on the same independent near-balance cases before
   selecting either. Neither form is implemented here.

   Keep the original head dimensions and keys. The
   [current loader](../network.py#L614) drops a translation head when its shape
   differs; adding columns to that head could lose pretrained values. Add an
   explicit migration for the new gate keys and record the architecture change.
   The [raw runner](../bench/rest_contact_development.py#L89) currently rejects
   changed inference config; do not disguise architecture fields as training
   metadata. Shape gates must apply to pinned bodies too. Translation alone is
   masked for nonfree bodies in the current readout. Verify the no-token fallback.
   Check initialization equivalence, accuracy, rollouts, and runtime per step.

2. **Residual-applied learned operator for a structural guarantee.** Predict a
   finite compliance operator from stiffness, geometry, contact state, and
   history, then apply it to the full signed physical residual:
   `delta_i = -P_i(context) * residual_i`. Both shape and translation must factor
   through that residual, with no additive history or learned motion term.
   Zero residual then gives zero proposal for any learned weights. The fusion
   path must preserve it. For each-body zero even when neighbors remain active,
   use that body's own residual as the mandatory factor. A dense operator that
   mixes other bodies' residuals gives only a whole-system zero guarantee.

   Stiffness can set the scale, for example
   `P = D^(-1/2) * A(context) * D^(-1/2)`, where positive `D` includes inertial,
   elastic, damping, and contact stiffness scales. Bound `A` to control small
   residual amplification. Matched residual/proposal spaces and adjoints need
   care; zero alone proves neither descent nor good convergence. Strict
   homogeneity holds with fixed context. Residual-dependent context can preserve
   zero without preserving homogeneity. This is the stronger match to the
   universal requirement, but it is a larger model and training change. It
   cannot preserve the old nonzero-at-balance mapping at initialization.

3. **Separate warm-start study.** Starting the candidate at `X + V` could avoid
   restarting a resting body at the gravity-shifted predictor. Keep `Y` as the
   physical objective. This remains a proposal, not an allowed benchmark input
   edit. Audit the frozen protocol before any variant; check free fall and active
   accuracy, and determine whether new training is needed. No warm start or
   frozen initial state was changed in this review.

These options need baseline comparisons under the same input hashes, query
budget, scoring, and physical-step protocol. Keep the primary checkpoint bytes
unchanged. Report raw rest results, the reference-free accuracy gate, rollout
survival, and runtime per step for every tested variant.

## V3 accuracy follow-up

V3 checkpoint `2783f99dbbf04ba85c50da9fb034dd0287788e09e5545970107a2cd437f2560c`
completed both 192-state passes. A1 remaining force error was 4.706653%; A2 was
4.681833%. Both exceed the 4.5% gate. The primary with the same fusion fix gave
4.535048% and 4.481106%. V3 had no failed or excluded states in either pass.
This is an accuracy result, not a rest-benchmark pass or a rollout result.

The before-and-after checkpoint and input audits passed. Source identity was
unchanged and matched the primary-plus-fusion run. GPU2 had outside load during
part of the run. Total wrapper wall time was 613.61 s; it does not establish a
speed comparison. Full records are under
`generated/rest_contact_fix_20261016/accuracy/pilot_v3_tier_a_20261017/`.
