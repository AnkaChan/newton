# Reference preparation code review

Date: 2026-10-16. Base commit: `a4d1e8bbe`.
Scope: the uncommitted reference runner, qualification helpers, their tests,
and the small native-adapter changes at the hashes below. The reviewer did
not write these files. The review follows `REVIEW_GUIDELINES.rst`,
`CODING_GUIDELINES.rst`, and `.claude/skills/code-review-newton/SKILL.md`.

## Result

Fit: **Fits**. This is a bounded NIO experiment. The source-physics check,
Newton comparison, and suite certificate have separate roles. The code
adds no core public API or authorable USD setting.

No demonstrated code defect remains in this scope after the fixes below.
The final checks use CPU development fixtures. They do not qualify the
frozen benchmark. The separate Newton mapping and qualification proposals
still need Anka's review. This code review supplies no approval record.

The source binding preserves occupied cells, node order, exact pin masks,
SI material values, gravity, and initial positions and velocities. It checks
the frozen initial-state hashes before use. Newton uses its actual tet
masses for rollout COM measurements. The independent geometry check uses
the original hex masses and source exposed-face contacts.

The geometry helper solves coupled gravity and torque balance with shared,
nonnegative normal loads. It does not use Newton motion as a feasibility
test. Its load witness is separate from measured support loads. Overlapping
material bounds remain unresolved; they do not prove mesh intersection.

The runner samples each committed physical step. The 600 Hz refinement
keeps the same physical windows. Both windows must share one converged
solver setting. Only G01 and O04 have a named extra repeat. Each repeat uses
the selected setting, the same inputs, and the original shared deadline.
Per-scene qualification does not certify the complete 12-scene suite.

Runtime source hashes include the native contact and topology helpers,
locked dependencies, and scorer policy. Before/after checks bind the review
records and mapping. Saved evidence uses output-relative paths and file
hashes. The hard process supervisor and complete suite assembler remain
separate review scopes.

## Findings fixed during review

- **P1: incomplete runtime identity.** The first source list missed executed
  contact and topology files. It could label changed reference code with an
  old identity. The runner now hashes the runtime Python trees and dependency
  lock. A regression checks `contact_kernel.py`, `tri_mesh_collision.py`,
  and `vbd_samples.py`.
- **P1: final output could exceed the deadline.** A delayed final write let
  the direct sampler return `measured` at 3,541 seconds. The sampler and
  standalone physics entry now check the deadline after final output. The
  delayed-write regression failed before the fix and passes after it.
- **P1: nonfinite velocity could pass.** An independent trace probe had
  finite positions, valid contacts, and NaN native velocity. It returned
  `quick_pass` with no invalid event. The native adapter and recorder now
  reject nonfinite initial and committed velocities. They save the available
  state and an explicit reason. The new regressions failed before the fix.
- **P2: a deadline exception lost the last committed state.** The native
  step checked its clock after commit and threw before returning the
  snapshot. It now returns that snapshot with an explicit deadline fault.
  The recorder saves it and stops. A fresh CPU regression covers this case.

The review also caught shared-session contamination in a new fault test.
That test now uses a fresh session and restores its saved state. No frozen
bundle, scene, checkpoint, threshold, or protocol changed for these fixes.

## Evidence and limits

The final focused command passed 77 CPU tests:

```text
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python -m unittest \
  experiments.lido.tests.test_rest_contact_reference_qualification \
  experiments.lido.tests.test_rest_contact_reference_run \
  experiments.lido.tests.test_rest_contact_reference \
  experiments.lido.tests.test_rest_contact_metrics
```

Ruff checks and format checks passed for the six Python files below. The
tests cover known support hulls, stacked load balance, torque imbalance,
occupied holes and pins, both time steps, repeat identity, native contact
evidence, and deadline failures. No frozen trajectory, GPU run, OSMO job,
training run, or push was used in this review.

The proposed clearance and force/torque tolerances, 600-step repeat, and
10% noise criterion are still unapproved. Conservative geometry tests may
leave a frozen scene unresolved. CUDA behavior, full-scene runtime, actual
reference convergence, repeat noise, and scheduler timeout behavior remain
unmeasured. Repository-wide pre-commit belongs to the coordinator.

## Examined SHA256

Paths are relative to `experiments/lido/`. Later edits need a new check.

| File | SHA256 |
|---|---|
| `bench/rest_contact_reference_run.py` | `c9d071e7b9daef67091d4605708a64635b159c3746b70cc4a0cf9ead249b0bfb` |
| `bench/rest_contact_reference_qualification.py` | `fd52e78233cd7c8c76e0a327da0ec86aa0a259feb5e79483ae868113c485cb22` |
| `bench/rest_contact_reference.py` | `5347a516c57b78bcd6b6daa7e0b6e7945c333ff1491bab2854668c5be0fc2695` |
| `tests/test_rest_contact_reference_run.py` | `e7eb18dbecead19acb851f890fdf7ee56fe40c2ef380a59c16ba31f668b89b1f` |
| `tests/test_rest_contact_reference_qualification.py` | `b156571b496657ef9663c3db0fe69f08bf78bfb3402aa2b5ba48e70d5a2eeb1a` |
| `tests/test_rest_contact_reference.py` | `28295758fb1f0583ea564db3a59b725f5edc53bfaf6794391fc3b2eef9841484` |
| `docs/rest_contact_reference_qualification_proposal_v1.md` | `b1b4e5b351fb67f5346702c406f9f571094a9f5eabfd1487a24707d9d71a402a` |
| `docs/rest_contact_reference_mapping_v1.md` | `533badd8e8d9e1c9b59e0a57ba2bb3b0781c6e829fa107fa8319f514fab8516f` |
