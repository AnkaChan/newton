# Coupled-target audit

The fixed static-stack campaign accepted no target: 0 of 24 training
draws and 0 of 6 held-out draws. The generator kept all failures. It did
not replace failed draws or lower a certificate limit. No benchmark input
was used.

| Split | Negative static tangent | Line search | Residual convergence | Fresh certificate |
|---|---:|---:|---:|---:|
| Train | 9 | 11 | 3 | 1 |
| Held out | 1 | 3 | 2 | 0 |

The records use independent seeds 571017 and 572017. They contain two or
three centered stacked boxes. Each group shares cell size, time step,
gravity, and yaw. The material and shape ranges follow the campaign plan.
The generator solves independent plane sources, stacks their deformed
bounds, solves native joint force balance, and rebuilds natural physical
step data before certification. It rejects negative static tangents and
numerical null modes outside the per-body rigid-motion space.

Output: `generated/rest_contact_fix_20261016/equilibrium_coupled_v3.pt`.
SHA256: `287fe96e11840e1e844c02e292e29e396030b2ce398825f8a46f1ca99da0e7b7`.
The adjacent manifest retains source hashes, every sampled specification,
solve failures, and available residual and tangent diagnostics. No source
hash changed during generation. Both accepted splits are empty. This file
must not be used as a training source.

The earlier v5 two-box target reaches a native residual of 1.55e-10.
Its static autograd tangent has a minimum eigenvalue of -2.76e-4.
Fresh central differences of the static native gradient give about
-2.98e-4 along the same direction. These values exceed the numerical
allowance. Changing closest-point geometry causes a scalar energy cusp,
so the negative native force tangent is the clearer evidence for rejection.

The full incremental objective gives a different result at that same
target. Its `ProposalObjective` gradient matches the native gradient
exactly at the base point. Its Hessian minimum is 0.7341321, with maximum
185.78446 and roundoff allowance 1.71e-9. This supports a local incremental
query target with fixed inertia and contact anchors. It does not establish
stable rest across physical steps. No such target was admitted to the
static dataset.

Both autograd tangents hold closest-point contact weights fixed.
`ProposalObjective` also holds normal friction loads fixed. Its Hessian
uses every degree of freedom and includes inertia, elasticity, damping,
and contact. It is a lagged-objective tangent. Exact gradient agreement
at the base does not prove agreement with the full Jacobian of refreshed
native residuals nearby. The fresh negative-direction check above applies
only to the v5 probe. Other draw rejections use the conservative static
autograd tangent criterion.

The separate incremental-stationary mode requires a fresh full native
residual certificate, positive cells, body contacts, an exact lagged base
gradient match, and a positive full-DOF lagged-objective Hessian. Its records use
the schema `nio_coupled_incremental_stationary_v1`. They mark
`stable_rest_qualified=false` and retain the static tangent diagnostics.
Physical `X`, `X_prev`, and `V` are stored separately from the query target.
Query changes preserve those fields and all physical contact anchors.

The separate incremental campaign accepted 9 of 24 training draws and
1 of 6 held-out draws. All 30 specifications exactly match the static
campaign. All ten accepted query targets have negative static tangents.
Training covers eight two-body groups and one three-body group. The one
held-out two-body group gives limited validation coverage. No failed draw
was replaced.

Output: `generated/rest_contact_fix_20261016/equilibrium_coupled_incremental_v3.pt`.
SHA256: `45391b447e9bc9fc8b838e6876b040bf531e615653b1b83d0085080b66d842e2`.
The original static dataset hash stayed unchanged. Source hashes stayed
fixed during generation. The smallest lagged-objective Hessian eigenvalue
is 0.0451611 in training and 1.0391145 in the held-out set. Maximum native
float64 residuals are 2.39e-10 and 1.95e-11. Maximum per-body float32
rebuild residuals are 1.16e-4 and 5.87e-5. Float32 rebuilds do not claim
exact balance.

Six focused CPU tests pass. They distinguish a rejected static target
from an accepted incremental query target. Query-transform tests now use
the real incremental certificate; no stability mock remains. A changed
stored velocity causes native certification to fail. The generator always
uses the full validator for the selected mode. Scoped Ruff checks pass.

Evidence is under `generated/rest_contact_fix_20261016/`:

- `coupled_tests_before.log` and `coupled_tests_after.log`
- `coupled_generation_v3.log` and `equilibrium_coupled_v3.manifest.json`
- `coupled_stability_probe.log`
- `coupled_tangent_direction_probe.log`
- `coupled_incremental_hessian_probe.py`, `.json`, and `.log`
- `coupled_incremental_tests_before.log` and `coupled_incremental_tests_after.log`
- `coupled_incremental_generation_v3.log` and `coupled_incremental_v3_summary.json`
