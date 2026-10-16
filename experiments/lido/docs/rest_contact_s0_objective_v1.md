# S0 proposal objective, version 1

Date: 2026-10-16. Scope: the separate proposal check in fix-plan section 3.
This is a solver change. It does not change a frozen scene, scorer threshold,
checkpoint, or benchmark protocol.

## Comparison rule

Try the proposed scene at scales 1, 1/2, 1/4, and 1/8. Stop at the first
valid trial with a strictly smaller objective. Compare the sum for the whole
coupled scene. Use float64 for the objective and determinant checks.

Check the actual coordinates that the solver would commit. Keep their
original dtype. Reject nonfinite coordinates, nonfinite determinants, and
determinants at or below zero. Check every cell centre and all eight Gauss
points. Require exact equality to the base position at every pinned corner.
Check contact geometry and the objective for nonfinite values too.

Use one length, time, and energy unit for the scene. The helper rejects a
batch with different per-body `h`, `dt`, or `mu_norm` values. The bodies can
still have different material properties in the common unit.

Zero motion gives no strict decrease. It fails this search. There is no
stationary-state allowance, residual threshold, or analytic fallback.

## Fixed and current data

For each query, copy the pair list and its valid-row mask. Hold these data
fixed for the base and all four trials:

- Physical step-start corners `X` and the recorded pair anchors.
- Inertial target `Y` and the damping tensor `C_prev`.
- Friction load `ke * max(radius - base_gap, 0)` for each pair.
- Body-face closest-point weights at the base.
- Static-face closest points at the base.

For a body partner, let `w_i` be its fixed base weights. At each trial, use
the current partner corners `c_i` to compute its material point and slip:

```
p = sum_i w_i c_i
delta = sample - anchor - sum_i w_i (c_i - X_i)
```

Recompute the body normal from the current quad diagonals. Use the existing
normal rule from `contact.quad_normals`. Compute the current gap, tangential
slip, penetration energy, contact damping, and friction potential from these
values. Preserve the native penetration gate on contact damping. Reuse the
existing elastic, material-damping, inertia, and smooth-friction formulas.

The partner point follows the same material point during a comparison. It
need not remain the closest point at a trial. This is a lagged contact
objective. The next query rebuilds its correspondence at the accepted state.
The search does not detect new pairs or reset physical slip anchors. It has
the same absent-pair limitation as the current query.

## Why these choices are needed

The native contact gradient holds normal load and closest-point weights
fixed. A scalar that updates those weights at each trial has a different
derivative on a deforming support. Holding only the load is insufficient.

A CPU two-box probe stretched the support by 20 percent and moved the upper
body by 0.25 cell. The native gradient projected along upper-body translation
was -9.36000037. A central difference with refreshed weights gave -8.58000034.
The fixed-weight objective gave -9.36000037.

Body normals must remain current. Holding them fixed gave a 1.31 percent
gradient error on a warped support. Fixed weights with current normals gave
the same base value and gradient as native float64 autograd. Central
differences also agreed. The existing float32 Warp contact kernel, launched
on CPU, agreed to about 4.1e-8 relative gradient error in the contact probe.

The equality is local at the base, away from the native piecewise boundaries.
The contact damping gate can still make the scalar discontinuous at zero
penetration. S0 does not change that native contact law.

The probe is stored locally at
`generated/nio_s0_design_20261016/check_contact_objective.py`.
The permanent development tests cover the full incremental objective,
warped body and static faces, joint acceptance, fixed anchors, pin motion,
Gauss-only inversion, nonfinite values, and failed search.

## Integration contract

`check_proposal(batch, base_x, proposed_x)` does not mutate the batch. It
returns one candidate, one accepted scale, and all attempted trial records.
On failure, it returns a copy of the full base state and
`proposal_search_nonconverged`. Retaining that state cannot count as rest.

The caller must refresh native energy and derivatives at an accepted state.
If the native calculation is nonfinite, reject the whole scene. Float64
comparison does not guarantee that float32 evaluation stays finite.

History must describe the actual accepted transition. In the current network,
`hist_grad` holds the previous query's input gradient; `hist_update` holds
the update from that input. Preserve that trained meaning. Scale the stored
update to the accepted transition. Refresh `batch.gX` at the accepted state.
Preserve all history when the search fails.

Keep finite inverted trial records even when a smaller trial succeeds. Keep
nonfinite attempted-trial records as benchmark faults even when repaired.
The frozen contract requires that distinction.

This implementation is eager and uses float64 work. Its GPU cost has not
been measured. No frozen trajectory, GPU run, OSMO job, or training run was
used to make these choices or tests.
