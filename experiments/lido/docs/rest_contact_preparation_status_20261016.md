# Rest-contact preparation milestone

Date: 2026-10-16. Status: prepared locally and checked on CPU development
fixtures. No frozen trajectory, GPU job, training, or push has run.
There is no frozen benchmark result or claim that ghost sliding is fixed.

Later [development controls](rest_contact_development_findings_20261016.md)
show a material limit: C0 removes most COM error but worsens unwanted
rotation and strain in three no-contact controls. S0/CS reject every proposal
there. A diagnostic cost fix reduces C0 CPU query time on two contact
fixtures, but C0 still costs about 25-30% more than B0 there. The early
two-step checks below must not be read as a complete accuracy or speed result.

A later [equilibrium audit](rest_contact_equilibrium_audit_20261016.md)
constructs a native supported equilibrium without Newton. C0 strongly
improves its short rollout, while S0 alone still drifts. The learned shape
also moves the exact float64 equilibrium. The remaining shape error is
not explained by a loader or forward-fusion defect.

The [training coverage audit](rest_contact_equilibrium_training_audit_20261016.md)
finds nominal resting placements but no explicit verified equilibrium pool.
The user's next focus is the network's behavior at balance. No training or
new shape rule has started.

The final combined run passed all 202 CPU tests in the 15 focused test
modules. It covers the scorer, reference, certificate, runner, C0, S0, and
campaign controller. New regressions failed before their fixes. Full
pre-commit ran in an isolated clone. Its remaining failures are existing
notes formatting, two Ruff findings in a note builder, and 46 spelling
findings in unchanged files. No shared notes were edited. Final scoped
hooks cover the files in this milestone.

The audited float64 scorer covers all 23 free bodies, 24 support interfaces,
and 10 support-relative traces in the 12 frozen scenes. It measures every
committed physical step. Missing support, invalid states, and incomplete
traces remain visible. The scenes, inputs, thresholds, and protocol stay fixed.

The committed-state runner records positions, velocities, COM coordinates,
support evidence, and query diagnostics. The reference suite certificate
checks all 12 scenes and their full source and saved-evidence identities.
It requires the separate mapping, physical feasibility, convergence, and
repeat gates. Physical feasibility does not depend on Newton staying still.
A Newton failure cannot excuse a NIO failure or prove that a scene is invalid.

[C0](rest_contact_c0_status_20261016.md) and
[S0](rest_contact_s0_status_20261016.md) are separate options. Both default
to off. C0 keeps the learned shape and norm, then applies one coupled
physical translation correction. S0 checks four bounded proposal scales.
A failed search preserves state and reports nonconvergence.

The unchanged primary checkpoint ran 192 CPU queries on three small
development fixtures. On the force-free fixture, B0 moved the COM about
0.348 mm. C0 showed no change at the stored float32 COM precision. S0 and
CS rejected all 16 proposals there and reported nonconvergence. Their lack
of motion does not count as a pass. Loaded sliding and coupled-contact
fixtures retained motion. These short checks do not select a benchmark
candidate. The existing stored-reference test mismatch remains documented
in the C0 record.

The [inactive execution plan](rest_contact_execution_v1.md) uses four GPUs
per job, with three frozen scenes per GPU. Seven planned jobs reserve
17.1333 GPU-hours within the 20-hour cap: one reference job, four quick
variants, and B0 plus the selected candidate in full. The controller uses
fresh output directories, exact scene identities, a shared deadline, and
an allocation ledger. It retains missing and timeout rows. It has no
automatic retry, follow-up, submission, or push. The
[independent campaign review](rest_contact_campaign_review_v1.md) records
the CPU tests and the remaining infrastructure gates.

The local base archive is
`generated/rest_contact_staging_20261016/inputs.tar`:

- Size: `35471360` bytes.
- SHA256: `b85fb7eee5751dd6d8e9a0c4927bc2514540227c3450f8a664a7f02921ee23bb`.
- Frozen manifest SHA256: `8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e`.
- Unchanged checkpoint SHA256: `46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.

The scorer identity is now
`a6fae9097b401dfdaa25093414680bcce4696bbe238f60b8adea42d439c4a28a`.
Only the committed-observation return record changed. The
[output review](rest_contact_scene_output_review_v1.md) confirms that this
exposes existing measurements without changing scorer semantics.

The remaining gates are explicit:

- The original [Newton mapping](rest_contact_reference_mapping_v1.md)
  remains unapproved. Anka asked “what does this do?”. No approval answer
  is recorded.
- The separate [qualification proposal](rest_contact_reference_qualification_proposal_v1.md)
  adds feasibility tolerances and a defined repeat check. These choices
  still need review before frozen use.
- Anka must give an explicit go before any GPU job. Every push also needs
  her approval, including the staged assets.
- OSMO client and service access, the pinned image, allocation-time bounds,
  and durable output storage still need verification. The known L40 setup
  lacks verified durable storage. The template is inactive and cannot
  launch there as written.

Next: resolve these review and infrastructure gates. Then pin the final
code and assets, obtain Anka's go, and start the single capped reference
qualification job.
