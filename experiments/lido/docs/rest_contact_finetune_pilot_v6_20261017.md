# NIO fine-tuning pilot v6: paired loss study

Date: 2026-10-17. This recipe is fixed before code and training.
Anka authorized autonomous fine-tuning and local GPU work. No push is authorized.
No candidate in this campaign is a verified fix.

## Evidence and purpose

V5 improves all five private solved-target pools. Its first-query errors fall
by 43--87%. Both independent balanced physical paths also fall, from 7.480
to 3.355 mm and from 109.375 to 7.981 mm over 120 steps. The first candidate
still ends with RMS velocity 0.01638 m/s and three contacts. This is motion,
not stable rest. The frozen rest and accuracy runs remain in progress.

V5 raw norms stay far above the normalization epsilon, 0.001. Final shape
RMS is 1.083--11.921. Free translation direction norm is 0.298--5.076.
No private raw norm reaches epsilon. The normalization therefore removes
almost all amplitude reduction from shrinking the raw norm. Learned lengths
also become smaller. The present raw-zero loss decreases its radial signal
before the normalized proposal becomes small.

Let q be one body's raw norm and e its existing normalization epsilon.
The V5 loss is q squared divided by the fixed primary norm squared, with
an epsilon floor. Its derivative with respect to log(q) falls quadratically
as q falls. The proposed loss is log1p(q squared / e squared). Its derivative
is 2 q squared / (q squared + e squared). It stays near two above epsilon.
It has exact zero loss and gradient at a zero vector. Compute the squared
norm directly. Do not differentiate a square root at zero.

The saved active rows show a second risk. Raw preservation penalizes changes
in raw size even while normalization makes that size nearly irrelevant to
the physical proposal. Setting raw outputs to zero costs ten for each active
head before the body mean. Some active queries have small residuals and small
primary updates, but none of these rows has a balanced-state certificate.
This is evidence of loss tension, not proof of opposite parameter gradients.
A scalar toy also shows a large-norm local minimum when active raw-size
preservation is frequent. Adam, clipping, and distinct inputs limit that toy.

## Two fixed variants

Both variants restart from the unchanged primary checkpoint. They use the
same data, seed, draws, masks, optimizer settings, and update count as V5.
They change training losses only. They keep the model architecture and
inference runtime unchanged, including the fusion identity fix.

Variant V6A uses the epsilon-based log1p raw-zero loss. It keeps V5 active
raw-size and log-length preservation. This tests the zero-loss form alone.

Variant V6B uses the same epsilon-based log1p raw-zero loss. For active
preservation, compare the normalized shape field and normalized translation
direction to the primary at the same query. Normalize with the exact existing
body RMS and direction formulas, including their epsilon. For shape, sum
the squared differences over all 21 components, then take the mean over
cells in each body. Do not divide by 21. Take equal means over active
bodies. Use squared translation difference per active free body.
Keep both raw log-length preservation terms unchanged. This allows raw size
to fall while it leaves the active proposal nearly unchanged. It still
penalizes the loss of a required active correction near epsilon.

Use weight ten for raw-zero loss and weight ten for active auxiliary loss
in both variants. Keep the regular physical shape, translation, and fused
losses. The zero auxiliary applies only to the first query at a certified
whole-group target. Never apply it to a changed or perturbed objective.
Do not give log-length outputs a zero target. Keep detached primary targets.

Use seed 881017, as in V5. Train all 2667161 parameters for 8192 updates.
Use AdamW with zero weight decay, cosine learning rate 6e-6 to 6e-7, and
gradient clip one. Keep three active updates per supervised update,
eight-query supervised chains, fixed initial chain scales, 2048 active
scene cells, four physical steps per active draw, and student commits.
Keep solved displacement floor 1e-6 cells and active floor 1e-4 cells.
Keep energy weight zero. Enable deterministic physics and raw diagnostics.
Expected counts per variant are 16384 supervised and 6144 active queries.

Use the five sealed V5 pools without changes. Do not add the coupled
feasibility data. Do not use any frozen test state for training. Keep every
failed source record and all existing train/private splits.

## Guarantees and limits

Both zero losses have their minimum at a zero raw direction. The tested
fusion path commits exact zero when both proposals are exact zero. This
does not prove that finite training reaches zero for every balanced state.
No force magnitude becomes a displacement bound. Stiffness remains part
of the existing network inputs and native target solve.

The study tests whether a persistent radial signal and removal of an
unneeded active size constraint can teach the network a better fixed point.
It cannot repair missing long active trajectories or sparse coupled data
by itself. Both variants can still regress accuracy or physical stability.

## Implementation and checks

Use a new isolated clone from V5 source. Leave active evaluation sources
fixed. Add explicit loss-form options with V5 behavior as the default.
Test radial gradients at large norm, epsilon, and zero. Test equal body
means, pinned and inactive masks, finite checks, detached teacher values,
and unchanged log-length terms. Test that active normalized preservation
does not strongly penalize radial scaling far above epsilon, but detects
direction errors and lost amplitude near epsilon. Retain fail-before logs.
Run the existing equilibrium tests and scoped hooks. Run full pre-commit
in the isolated clone and retain any unrelated pre-existing failures.

Pin source, data, recipe, and wrapper identities before either launch.
Claim separate idle local GPUs and record allocation limits in advance.
Each complete training allocation has a maximum of 1810 seconds, including
setup, input audits, private validation, and cleanup. Keep the shared
20 GPU-hour conservative cap and 04:50 UTC stop. Do not launch a job whose
whole cap cannot fit. Neither variant may change after the first launch.

The remaining wall time does not cover every stage at its maximum cap.
The two training jobs can run together. The two four-GPU rest runs must
run in series. Recent measured times suggest that quick evaluation can
fit, but this is conditional. Recheck time before each allocation. Keep
any missing evaluation explicit at the stop. An incomplete variant cannot
be accepted. A full rest run also needs its entire separate cap to fit.

## Evaluation

Verify frozen inputs before and after every run with rest_contact_inputs.
Keep primary SHA256
`46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
Save each candidate separately. Analyze all private cases, raw norms divided
by epsilon, log lengths, per-term gradients, clipping, faults, and target
errors. Do not choose a best intermediate checkpoint.

For each completed variant, run the same four independent 120-step physical
pairs. Run all 12 frozen quick-rest scenes with the fixed four shards and
1200-second whole-allocation cap. Run both 192-state force passes and all
12 accuracy rollouts with their unchanged gates. Report runtime per step
next to the same-source primary. Keep incomplete rows and outside load.
The literal force threshold remains 4.5%; survival remains 12 of 12.
Any official eligibility failure remains a failure.

Run a full frozen rest test only for a viable quick candidate and within
the remaining cap. Formal rest status stays inputs_not_ready because the
independent reference qualification is still missing. Neither raw results
nor this plan can award a formal pass. Reject a variant that fails rest,
accuracy, survival, or speed. Report both variants, including failures.

## Risks

The log loss can strengthen clipping near epsilon. The normalized active
loss can permit larger changes in internal outputs. Shared features may
still fail to distinguish balanced and active states. Longer physical
rollouts can reveal errors absent from four-step training replay. Source
target rounding and small coupled coverage remain known limits. Repeated
private evaluation can also bias design choices. This is a bounded study,
not a guarantee or a change to the benchmark.

## Verified source and launch

The local source commit is `cf59c39ba41551d2b57b4a71f8bec5d2e845ca69`.
Its branch is `ankac/nio-rest-v6-pilot`. A durable branch ref also exists
in the main local repository. No push occurred.

All 81 equilibrium CPU tests pass. Eight new tests failed before the
implementation. Scoped hooks pass. Full pre-commit still finds existing
notes-file lint and spelling errors. Unrelated hook edits were restored
only in the isolated clone. Two code reviews found no material issue.

The fixed source clone is `/tmp/nio-rest-v6-development-20261017`.
Its full source SHA256 is
`0318d42c37546e0888ed0e30ed4e0c7a29dbb34031d45d3241aa840e61366b11`.
The inference source still matches the primary-plus-fusion baseline:
`b544594fdfc2764f5719e385a66169b5e3469843f872287865041491a086afc6`.
The frozen input audit passes with real copied origin files in this clone.

V6A started on physical GPU 1 at 03:40:31 UTC. V6B started on physical
GPU 2 at 03:40:32 UTC. Both use the reviewed 1810-second outer owner and
1790-second inner wrapper. Both source and input manifests were sealed
before launch. Their SHA256 values are:

- V6A: `8e73783f04eb6e4be5e05fd1baaa1de8f6f857922fcd1d46a22c3b7fbe5c52b1`.
- V6B: `1c756bf19835c0868be2f14ea8c724951d501d2d125c09ff5f7dca51d94d2468`.

The main source stayed fixed for the separate V5 accuracy run. Its GPU 0
samples do not rule out CPU contention from these two training jobs.
No successful training or solver result is claimed by this launch record.
