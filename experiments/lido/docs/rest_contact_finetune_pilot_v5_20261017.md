# NIO fine-tuning pilot v5

Date: 2026-10-17. Status: recipe fixed before implementation and training.
Anka authorized autonomous fine-tuning and local GPU work. No push is authorized.
This is a new experiment. It is not a verified fix.

## Evidence

V4 kept the shared features fixed. It changed only the two output heads.
It made little progress on independent solved targets. The mean first update
changed by +0.55% for single bodies, +3.02% for mixed bodies, +1.31% for
incremental objectives, and -3.68% for coupled objectives. On the new trajectory
pool, the first update improved 6.23%, but the eight-query error grew 20.96%.
All 3312 private validation queries were finite.

The paired physical check completed all four draws and both models. In the
two balanced starts, COM path changed from 6.921 to 6.657 mm and from 109.549
to 106.181 mm over 120 steps. This is only a 3--4% reduction. Runtime ranged
from 114.48 to 116.68 ms/step for primary, and 113.61 to 117.34 for v4.
These independent cases have no new pass threshold. Frozen rest and accuracy
evaluation remain separate. V4 does not solve the balanced-state problem.

The current head divides a raw direction by its norm, then multiplies it by
an exponential length. Exact zero is representable through a zero raw direction.
For a direct zero-target loss, radial sensitivity becomes very small when the
raw norm is far above the normalization epsilon, 1e-3.

A fixed CPU probe used six training queries. It used no optimizer and changed
no weights. The current total loss had a logarithmic radial derivative near
1e-7. Direct squared raw-output loss gave about two for each head. The fused
loss still gave substantial gradients in other directions. Thus the total
gradient is not absent. The probe shows a weak radial route to zero, not proof
that the optimizer cannot learn. Four probe records share one source draw.
Its coverage is narrow. See `raw_zero_gradient_probe_20261017/results.md`.

## Fixed mechanism

Restart from the unchanged primary checkpoint. Train all network parameters.
Keep the architecture, inference path, and fusion centroid identity fix.
Add training-only output hooks. Remove hooks after each capture. They must not
change inference or become part of a saved network.

At the first query of a certified solved-target chain, require that the entire
candidate equals its saved target. Apply a direct zero loss to the raw shape
direction and the first three raw translation outputs. Compute shape squared
norm as the mean over cells of each body's sum over 21 components. Compute
translation squared norm over its three components. Divide each by the frozen
primary's squared raw norm at the same query, with floor 1e-6. Average over
active bodies. Include translation only for active free bodies.

Set this auxiliary weight to 10. Add it once per eligible chain, outside the
eight-query average. Keep the ordinary eight-query displacement loss. Do not
apply the zero auxiliary to later queries after the student has moved, to
perturbed starts, or to predictor starts. Do not apply it when one coupled
body has changed the objective for another. Do not give log-length outputs
a zero target. Record eligibility, skipped reasons, raw norms, and loss terms.

For active replay, preserve the frozen primary's raw direction outputs at the
same candidate and history. Use squared raw differences with the same detached
per-body primary norm scales. Also preserve both raw log-length channels with
unscaled squared differences. Apply shape length to all active token bodies.
Apply translation length only to active free token bodies. Set this active
auxiliary weight to 10. Keep the
existing per-term shape, translation, and fused displacement losses. Teacher
values must be detached. Student commits still drive physical active states.
This term is intended to oppose uniform output collapse. Its success must be
measured on required nonzero corrections and independent accuracy tests.

Use all five sealed v4 data pools with unchanged splits and failed records.
Use the same population ratios, noise range, eight-query chains, fixed initial
chain scales, student active replay, and three active updates per solved update.
Use seed 881017 and 8192 optimizer updates. Set AdamW weight decay to zero.
Use cosine learning rate 6e-6 to 6e-7 and gradient clip 1. Set active energy
weight to zero. Enable the deterministic physics path explicitly. The solved
displacement floor stays 1e-6 cells. The active displacement floor stays
1e-4 cells. Keep 2048 active scene cells and four physical steps per active draw.
Expected counts are 16384 supervised queries and 6144 active queries.

The auxiliary does not convert force to displacement. It does not bound motion
by force size. Material stiffness remains part of the network's inputs and
native objective. At a literal zero raw direction, both learned proposals are
zero, and the tested fusion identity preserves that zero. A finite trained
network may not reach zero on every balanced state. No universal guarantee is
claimed from this loss or from finite data.

## Checks and evaluation

Implement in the isolated v5 source clone while v4 evaluations use fixed main
source. Test the radial gradient, body masks, detached fixed denominators,
certified first-query eligibility, active preservation, finite checks, and hook
cleanup. Record meaningful fail-before tests. Do not alter frozen benchmark code.

Pin data and source identities before training. Verify `rest_contact_inputs`
before and after runs. Keep primary SHA256
`46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
Keep trajectory data SHA256
`70b80c6addbebba8cbde8cb7cc2fcf9d532d5dbb224f62fba6a64f7d9c9e65c2`.
Save a separate final checkpoint. Preserve failed runs and partial outputs.
Enable `--eval-raw` to record first-query raw norms in private validation.
This diagnostic does not change the evaluation state or model output.

Use independent held-out first-query, eight-query, perturbation, predictor,
and 120-step physical comparisons first. Then run all 12 frozen quick-rest
scenes, all 192 states for both force passes, and all 12 accuracy rollouts.
Keep the 4.5% force gate and every rollout gate. Report each runtime next to
the same-source primary. Mark outside load. The full frozen rest run is needed
for a final result, but only after a viable quick candidate. Formal rest status
remains `inputs_not_ready` until the independent reference qualification is done.

Reserve at most 1810 seconds for the complete training allocation, including
setup, audits, validation, and cleanup. Give each evaluation its existing cap.
Every complete allocation must fit before 04:50 UTC. The conservative budget
charges all four GPUs continuously from 23:50 UTC. Do not exceed 20 GPU-hours.

## Risks

Full-feature changes can cause the v3 sideways bias again. Strong active
preservation and physical checks address this risk but do not remove it.
The direct raw loss may still converge too slowly to reach the small epsilon.
It may conflict with the required nonzero correction near equilibrium.
Accepted training targets omit failed contact-boundary solves. Body sizes and
coupled contacts still have limited coverage. Float32 solved targets have small
nonzero residuals. Reusing private validation across pilots can overfit design
choices even though those records never enter training.

Reject a candidate that fails rest, accuracy, survival, or speed. Keep all
failures visible. Do not change thresholds or train on frozen test states.

## Code verification and launch

All 73 equilibrium CPU tests pass. New tests cover the raw radial gradient,
body masks, fixed teacher scales, one auxiliary per chain, empty token sets,
overflow rejection, hook cleanup, and retained failed-query prefixes.
The initial tests failed before implementation. All scoped hooks pass.
The full `uvx pre-commit run -a` still finds existing Ruff and spelling
errors in unrelated notes. Its log is `v5_precommit_all.log`. All hook edits
stayed in the isolated clone. The main clone's other work stayed untouched.

The isolated source commit is `ad3261898e0d1fad263fa1d1ea5acc6ebed78e6b`
on local branch `ankac/nio-rest-v5-pilot`. Its full source SHA256 is
`040594b0c4c348d60ded7f4c07de20d94947c4560d450efcd1be7c387fc36795`.
The inference source still matches the primary-plus-fusion baseline exactly:
`b544594fdfc2764f5719e385a66169b5e3469843f872287865041491a086afc6`.
The immutable launch manifest is `v5_launch_inputs.json`, SHA256
`4b9d8aea1d8b86dc678a4b1fe8050a17550aa692fd8303a2c6660187e3b416c7`.

Training started on physical GPU 1 at 03:10:56 UTC. The source clone is
`/tmp/nio-rest-v5-development-20261017`. Inputs and outputs stay in the main
campaign directory. Frozen scene origins were copied byte for byte into the
source clone so its input audit can check real contained files. All frozen
input checks pass. The run has 2667161 trainable parameters in 131 tensors.
No feature tensor is claimed to be frozen in this trial.

The outer owner limits the whole claim to 1810 seconds. It stops owned work
before it releases the GPU lock. The inner 1790-second wrapper includes
input audits, training, private validation, monitoring, and cleanup. The
training clone stays fixed while v4 accuracy uses the unchanged main source.
No result is claimed from this launch record.

## Completed training and private checks

All 8192 updates completed. Training plus private validation took
1013.628 seconds. The complete owned interval took 1018.150 seconds.
All source, data, launch-manifest, and frozen-input audits passed. The
primary checkpoint bytes stayed unchanged. The separate candidate SHA256 is
`cda324ef9e08f3ab170959a14e8cc95a2594f2a63908474f7823328bdc6eb071`.

| Private pool | Primary first update, cells | V5 first update, cells | Primary error after eight queries, cells | V5 error after eight queries, cells |
| --- | ---: | ---: | ---: | ---: |
| Single | 0.000444569988 | 6.15619044e-05 | 0.0104696566 | 0.00135920174 |
| Mixed | 0.000154794625 | 3.8899702e-05 | 0.000494208012 | 0.000101880311 |
| Incremental | 0.000946696495 | 0.000123139613 | 0.00846673844 | 0.00142890531 |
| Coupled | 0.000283757581 | 3.821263e-05 | 0.0054833137 | 0.000106176394 |
| Trajectory | 1.32983405e-05 | 7.6253926e-06 | 3.483441e-05 | 1.36422416e-05 |

These are errors on fixed solved objectives. They are not physical rest
results. All reported pools stayed finite. The raw shape norms remain
1083–11921 times the normalization epsilon. The free translation norms
remain 298–5076 times the epsilon. The direction normalization therefore
still has almost unit length. No held-out raw norm reaches the epsilon.
Shorter learned lengths explain part of the smaller physical updates.
The new loss does not yet establish zero proposals at balance.

The main source milestone is `427be74d6`. Its source files match the training
clone. The frozen rest and reference-free evaluation results will be
recorded separately. No successful fix is claimed here.
