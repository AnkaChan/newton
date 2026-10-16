# Rest-contact Section 1: separate code review

Date: 2026-10-16. Reviewer: `scorer_spec` subagent, separate from the metric,
input, observation, support-classifier, and scene-binding authors. The same
reviewer later authored the delegated fall module. The root agent reviewed
that module separately; this record does not approve the reviewer's own code.

**Fit verdict: Fits.** This is a bounded experiment under `experiments/lido`.
The metric core, native observations, support rules, and byte checks have
separate roles. They add no core Newton API or new dependency. Their settings
are runtime benchmark records; they do not add an authorable USD scene schema.

**Requirements verdict: the reviewed components pass the checks below. The
complete benchmark is not ready.** No unresolved demonstrated code defect was
found in these components after the fixes listed below. Complete driver
integration and reference qualification remain separate gates.

**Standards verdict: no material standards defect found in this scope.** The
new files use the existing experiment layer and `unittest`. Focused Ruff checks
passed. Repository-wide pre-commit and any later commit are the root agent's
responsibility. This review does not approve a push or an OSMO job.

## Exact scope

The reviewed work is uncommitted, on base/head
`a71edb0a8257a34f5821d629a571ce01b812fcee`. There are no commits in the review
range. Unrelated working-copy edits were excluded. The reviewer read
`REVIEW_GUIDELINES.rst`, `CODING_GUIDELINES.rst`, and
`.claude/skills/code-review-newton/SKILL.md` in full.

The frozen contract and sections 4, 5, 6, and 9 of the original plan define
the requirements. The separate
[scorer choices](rest_contact_scorer_proposal_v1.md) define the proposed
numerical semantics examined here. The root agent reported Anka's approval
of those choices during this review. The approval identity and exact hashes
belong in the separate approval record. This review is not that approval.
Anka later delegated the fall-event choice. The separate
[fall rule](rest_contact_fall_rule_v1.md) records that decision and its limits.

| Examined file | SHA256 |
|---|---|
| `bench/rest_contact_inputs.py` | `9666baa0a6c35d751040d459d2086d32851c078670000eb36096c0d68ca29746` |
| `bench/rest_contact_metrics.py` | `fcbd898b2a0aeb55dae0cabd73ad4ee240f4710bfed6a9d56063f96ad3044b93` |
| `bench/rest_contact_observations.py` | `5a1c805106a610bd4dbf885e7b8cd086adacb1edaf0410a5e6767d925696a630` |
| `bench/rest_contact_support.py` | `b17b65a03ed9feb39c4d244f162f4e04a92a9a575afe5a9fd9caa925c04c5ade` |
| `bench/rest_contact_scene.py` | `f9e27da065f7f073776ecf86f14e0b1b18ce5ea9a07910a417a897e38f28782b` |
| `tests/test_rest_contact_inputs.py` | `4c2a03f00fbf2b83eb23cce3e5ea64b715c21e9866287c01c0710a251ed0de41` |
| `tests/test_rest_contact_metrics.py` | `1fad23b7a907d9eead95cad3e2e5ee1e71d9316bfce3654494b04859981336f8` |
| `tests/test_rest_contact_observations.py` | `57d984cca5b1ca2d1f6474acab9ad3f7bc692f112b4872c9e850b62926ed6ddb` |
| `tests/test_rest_contact_support.py` | `e010a0ff4ac25baa8b3fb5a8f0524c991d59d7dfaf4ce589a36d795f879c3eb6` |
| `tests/test_rest_contact_scene.py` | `6cc98fec91018be70b72dd722b50a9c47b844b5345391e1774b801d538129d38` |

Paths in this table are relative to `experiments/lido/`. A later source change
needs its own check; these hashes do not cover future edits.

## Findings resolved during review

- **P1, requirements: movement threshold arithmetic.** The first quick budget
  calculation rounded to `0.00012500000000000003 m`. It accepted the next
  representable value above the frozen `0.000125 m` threshold. The reviewer
  reproduced the failing boundary test. The metric author changed the
  calculation to preserve the exact frozen quick and full limits. The boundary
  test now passes. No frozen input or threshold was changed.
- **P1, requirements: frame policy mismatch and ambiguous reflected fit.**
  The earlier implementation tested coordinate singular values for patch rank,
  while the proposed policy specifies mean covariance in square meters. It
  also lacked the nonunique reflected-fit rejection. The root and metric
  author identified these points before the final review snapshot. The final
  implementation checks both point covariances and the cross covariance. It
  rejects the specified reflected ambiguity. The reviewer checked the code
  and passing synthetic tests against the written equations.
- **P1, requirements: nonfinite computed metrics.** An adversarial test by the
  metric author found that finite coordinates near `1e308 m` could overflow
  COM arithmetic and produce a false pass. This is outside the frozen
  float32 scene scale, but it violated the generic scorer's failure contract.
  The final code records nonfinite COM, relative coordinates, and cumulative
  travel. The reviewer reran the passing regression after the fix.
- **P1, requirements: incomplete initial-state binding.** The first binding
  checked direct tensors only. It accepted changed `material.si` data and a
  changed `body_contact` flag. A development probe doubled the observer's
  reported mass from 1.5 to 3 kg while passing that check. The root author now
  compares all frozen tensor groups and behavior-setting metadata, including
  SI material data and manipulations. Both mutation regression tests pass.
- **P1, requirements: attempted versus committed invalid states.** The first
  sampler promoted every attempted invalid record into a fatal fault. The root
  author identified that a finite inverted trial repaired by the planned line
  search must remain a diagnostic. The final API separates attempted records
  from fatal query reasons. A development sampler test confirms this behavior.
  Committed inversion, nonfinite rejection, and nonconvergence still fail.
- **P2, provenance: attempt-record step overwrite.** A supplied diagnostic
  could replace the actual physical step in its saved record. The root author
  changed merge order. A sampler test now supplies a conflicting step of 999
  and confirms that the actual step of 1 is preserved.

## Verification evidence

The final focused run passed **72 CPU tests**. This includes 12 fall-module
tests authored by this reviewer and separately inspected by the root agent:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python \
  -m unittest \
  experiments.lido.tests.test_rest_contact_inputs \
  experiments.lido.tests.test_rest_contact_metrics \
  experiments.lido.tests.test_rest_contact_observations \
  experiments.lido.tests.test_rest_contact_support \
  experiments.lido.tests.test_rest_contact_scene \
  experiments.lido.tests.test_rest_contact_fall
```

These tests cover float64 mass weighting; drift and reversals; jitter;
fixed-COM rotation; common and separate support motion; rank-two and undefined
fits; fixed masses and patch IDs; exact window anchors; three versus four
missing intervals; missing bodies and channels; nonfinite states and inversion;
partial coverage; checksum changes; reciprocal support; and bridge unions.
The reference-only 600 Hz constructor preserves physical windows and budgets.
It accepts six missing intervals and rejects seven. A suite cannot mix NIO
and reference sampling protocols. Independent sampler tests preserve repaired
trial diagnostics, rejected nonfinite failures, and early confirmed falls.

The reviewer also ran independent CPU probes on development fixtures:

- Two touching boxes, in both float32 and float64, produced all 18 native rows
  in both directions. A common rigid translation preserved the solver's
  original mesh points and anchors. Maximum measured relative slip was zero
  in float32 and `2.8e-18 m` in float64.
- A nonfinite required contact channel produced an unknown support decision.
  Downward normals and zero support-face area produced invalid support.
- The exact penetration bound passed. The next representable excess failed.
  Ground plane rows accepted their infinite-area sentinel.
- Reciprocal rows used the support owner's sample location. Collapsing only
  the unrelated child-side point did not collapse the support location set.

Ruff checking and formatting checks passed for all ten examined files.
The reviewer ran no frozen trajectory, GPU simulation, training, or OSMO job.
Warp initialization during a CPU body-contact probe reported that no CUDA
device was visible, then used its CPU backend. This was expected with
`CUDA_VISIBLE_DEVICES=''`.

## Remaining gates, distinct from code defects

- The metric core holds its supplied cohort fixed. The suite summary checks
  12 scenes and totals of 23 bodies, 24 interfaces, and 10 relative traces.
  The scene binder now binds exact per-scene IDs, approved patch hashes, and
  initial-state fingerprints. Its tests cover both bridge support traces and
  rejection of changed input data.
- The native observer supplies raw rows. The classifier applies the reviewed
  geometric policy. A complete runner must sample the eighth committed query,
  preserve query-attempt faults, and pass unknown data through without filling
  it with stationary or valid values. The development sampler tests exercise
  fault propagation through the binding. They do not exercise the future full
  solver loop or score any frozen trajectory.
- The delegated fall rule is now implemented. The scene binder checks it on
  each supplied commit and retains its event. This review checked the binding;
  the root separately reviewed the fall implementation. No new displacement,
  speed, or duration allowance was added.
- The observer reports native capacity overflow as incomplete data. No
  exhaustive geometric contact search was certified by this review. Contact
  mapping for Newton requires a separate decision and validation. Its explicit
  native `support_geometry_valid` mask has a boolean type check and focused
  coverage. This does not certify how Newton computes that mask.
- The Newton VBD comparison, convergence and noise checks, allocation-wide
  deadlines, timeout records, and runtime cost are outside this component
  review. They remain required before complete comparison results.

Keep the campaign at `inputs_not_ready` until its full Section 1 gates are
complete. Passing these component tests does not establish physical rest or
approve the later comparison jobs.
