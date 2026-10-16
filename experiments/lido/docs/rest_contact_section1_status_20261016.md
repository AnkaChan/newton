# Rest-contact scorer milestone

Date: 2026-10-16. Campaign status: **inputs_not_ready**.

The scorer components and the native Newton contact adapter pass their CPU
checks. This is a code milestone. It is not a benchmark result or a reference
qualification. No frozen trajectory, GPU job, training, or push ran.

## Completed work

- Verified the frozen manifest, archive, all checksums, original input files,
  and the primary checkpoint. All twelve rebuilt CPU initial states match.
  The checkpoint still has its original bytes and saved epoch 85.
- Bound all 23 free bodies, 24 support interfaces, and ten support-relative
  traces. The scorer uses float64 reductions and every committed sample.
- Recorded Anka's approval of the fixed patch IDs and numerical semantics.
  The exact approved proposal and patch file retain their original bytes.
- Applied Anka's delegated fall decision. A confirmed fall requires known
  loss of every expected support and a mass COM below every support level.
  Unknown evidence stays unresolved. No new distance or time allowance was
  added. The root agent separately reviewed the fall module and its tests.
- Built a Newton adapter with native ground and body contact, actual masses,
  held pins, native load observations, and convergence checks. Its contact
  mapping still needs Anka's approval.
- Completed separate scorer and reference adapter reviews. The linked review
  records state their exact scope and source hashes.

The new adapter first added a ground plane to every scene. An integration
check found this error before any frozen run. The adapter now preserves
`plane=False` in O01-O03. A CPU regression checks that body contact remains
active with zero ground shapes. This was an adapter correction. The frozen
bundle, constructors, and initial states did not change.

## Validation

All **89 focused CPU tests** pass. They cover known motion traces, threshold
boundaries, missing support, reciprocal contacts, frame degeneracy, invalid
states, input mutation, committed sampling, fall events, native contact laws,
and reference convergence boundaries. Tests for new modules first failed
before implementation. Review defects were reproduced before their fixes.
The two separate review records give the narrower evidence for each scope.

`uvx pre-commit run -a` ran in an isolated snapshot. It failed on existing
issues in the baseline: Ruff errors and formatting in the two notes HTML
builders, and spelling checks in old notes, status records, and tests.
The snapshot kept these formatter edits out of the shared clone. The new
milestone files pass their scoped pre-commit checks. The full log stays in
`generated/rest_contact_section1_20261016/precommit_all.log`.

## Remaining work

Finish the reference and learned-run driver integration. The reference still
needs the mapping decision, geometric qualification, convergence, and repeat
checks on the frozen inputs within the single preparation allocation. Keep
the campaign at `inputs_not_ready` until those gates pass.

Next, implement C0 and S0 as separate options and test them on development
fixtures. Prepare the scene shards and hard deadlines. Ask Anka for explicit
go before any OSMO submission or GPU spend. Ask separately before any push.
No training or fine-tuning belongs to this campaign.

## Records

- [Freeze contract](rest_on_contact_benchmark_freeze_v1.md)
- [Scorer approval](rest_contact_scorer_approval_v1.json)
- [Delegated fall rule](rest_contact_fall_rule_v1.md)
- [Separate scorer review](rest_contact_section1_review_v1.md)
- [Separate reference review](rest_contact_reference_review_v1.md)
- [Pending reference mapping](rest_contact_reference_mapping_v1.md)
- [Scorer source identity](rest_contact_scorer_identity_v1.json)

Scorer, solver, frozen input, and checkpoint identities remain separate.
Later source edits need a new identity and a review of the affected scope.
