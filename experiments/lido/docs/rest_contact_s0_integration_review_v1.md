# S0 Step integration review

Date: 2026-10-16. Base commit: `5ef2e47c4`.
Scope: the uncommitted S0 changes to `step.py`, `structs.py`, and
`tests/test_proposal_step.py` at the hashes below.

The reviewer did not write these integration changes. The reviewer wrote
`proposal_check.py`, so this is not an independent review of that helper.
The coordinator reviews the helper separately.

## Result

Fit: **Fits**. This is a separate, default-off inference option in the NIO
experiment. It has no persistent model or USD configuration change.

No supported behavior defect was found in the examined integration. The
default path remains unchanged. S0 accepts or rejects the whole coupled
scene. A failed search retains positions, energy, gradient, and all history.
It reports nonconvergence. A nonfinite native energy or gradient rejects the
whole scene after the double-precision check.

Accepted history keeps the trained meaning: `hist_grad` contains the query
input gradient, and `hist_update` contains the actual accepted transition.
Native energy and gradient are refreshed at the accepted coordinates. A
repaired nonfinite attempt remains a benchmark fault. A repaired finite
inverted trial remains a diagnostic.

## Evidence

The focused CPU command ran 33 tests successfully. Ten CUDA tests were
skipped because the device was disabled:

```text
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python -m unittest \
  experiments.lido.tests.test_proposal_step \
  experiments.lido.tests.test_rest_contact_translation \
  experiments.lido.tests.test_capture
```

An independent CPU probe also checked these cases:

- The default-off path matches the pre-S0 commit bit for bit on a coupled
  two-body fixture. It compares positions, energy, gradient, history, and
  rejection counts.
- A repaired nonfinite trial followed by acceptance keeps its fatal runner
  record and increments both bodies' rejection counters.
- Accepted gradient history matches the projected input gradient. Accepted
  update history matches modes of the actual committed displacement.
- A nonfinite energy or gradient in one body preserves both bodies and all
  history. The probe starts with nonzero history and mixed validity flags.

The probe is local at
`generated/nio_s0_design_20261016/check_step_integration.py`.
Ruff checks, Ruff format checks, and `git diff --check` passed.

The first integration test run exposed an assertion that read `E_before`
after commit. That field aliases `batch.E` in the existing API. The author
fixed the test to save the input energy first. The next run passed.

## Limits

These checks use independent development fixtures. They do not establish a
frozen benchmark result. No frozen trajectory, saved checkpoint inference,
GPU run, OSMO job, or training run was used in this review.

S0 is eager and requires `torch.no_grad()`. Its enabled path performs host
decisions and float64 work. CUDA graph support and GPU cost were not tested.
The default-off capture tests were skipped on this CPU-only run.

## Examined SHA256

| File | SHA256 |
|---|---|
| `experiments/lido/step.py` | `0eb9419ffe0b57a8a633b7cd1d67ff4982518ef9e428a57cca161e3d55e2675b` |
| `experiments/lido/structs.py` | `3ed6f2cc7c0324c40cec308cfd5c77c772d62657be653abf9d3c99180c163af5` |
| `experiments/lido/tests/test_proposal_step.py` | `2444918c14e8c732acb7a89406db4323eeb73403cb1ad303e50f18b5c9a3bcc7` |
