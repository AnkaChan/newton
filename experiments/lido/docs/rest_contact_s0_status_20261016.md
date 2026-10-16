# S0 development milestone

Date: 2026-10-16. Status: implemented and checked on CPU development fixtures.
No frozen benchmark result or GPU timing is available.

`Step(..., bounded_proposal_check=True)` enables the separate S0 option.
It tries scales 1, 1/2, 1/4, and 1/8. Each trial must preserve pins, have
finite values and positive cell determinants, and reduce one consistent
float64 objective. The whole contact scene shares one decision.

The objective fixes the base contact weights and friction load. It updates
body face normals and positions. It preserves physical slip anchors. The
[objective record](rest_contact_s0_objective_v1.md) explains the gradient
checks and the limits of this lagged contact model.

An accepted state gets fresh native energy and derivatives. Its history
stores the actual accepted update and the trained previous-input gradient.
A failed search preserves all state and history and reports nonconvergence.
Nonfinite attempted states remain benchmark faults even if a later trial
succeeds. A repaired finite inverted trial remains a diagnostic. The option
requires inference under `torch.no_grad()` and defaults to off.

The helper passes 16 CPU tests. The five integration tests, 13 C0 tests,
and selected existing capture tests also pass. Ten CUDA capture tests are
skipped on CPU. The separate integration review includes bitwise comparison
with the pre-S0 solver and joint rejection of nonfinite native derivatives.
The root agent separately reviewed the helper and its gradient tests.

The unchanged primary checkpoint also ran 192 CPU queries on three small
development fixtures, with two physical steps and eight queries per step for
each of B0, C0, S0, and CS. None is a frozen scene. On the force-free fixture,
B0 moved the COM by about 0.348 mm. C0 showed no change at the stored float32
COM precision. S0 and CS rejected all sixteen proposals there. They report
nonconvergence, so their lack of motion is not a passing rest result. The
loaded sliding and coupled-contact fixtures retained motion. Several S0/CS
queries also failed their search. These short diagnostics do not select a
benchmark candidate.

Anka requested removal of the CPU experiment files at handoff. The full
traces and reproduction script were removed. This historical summary is
not benchmark qualification. The checkpoint hash before and after the
original check matched
`46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.

Full pre-commit ran in an isolated snapshot and reports the existing baseline
issues. Scoped checks pass. No frozen input, threshold, or protocol changed.
No GPU job, training, or push ran. Solver work stopped at Anka's request.
See the [benchmark handoff](rest_contact_benchmark_handoff_20261016.md).

See the [independent integration review](rest_contact_s0_integration_review_v1.md).
