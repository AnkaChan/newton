# Supported equilibrium and model audit

Date: 2026-10-16. Source: `c8ba828a008db01a607e9b29cd6819d11e3c875c`.
These CPU checks use separate development fixtures. They change no solver
code, frozen input, criterion, or checkpoint. No training or GPU job ran.

The native physics permits rest in the new supported fixture. The learned
shape proposal still moves it away from equilibrium. This conclusion does
not depend on Newton VBD. C0 greatly improves the short supported rollout,
but it does not remove the learned shape bias or establish a complete fix.

## A supported state from the native physics

The fixture is the existing unpinned 2 by 2 by 3 hex box. It has 12 cells,
36 corners, 0.05 m cells, and a 1/300 s step. It uses E = 100 kPa, Poisson
ratio 0.3, density 1,000 kg/m³, material damping 50 Pa·s, and contact
stiffness ratio 20. The fixed plane is at -0.5 cells. Contact friction and
contact damping are zero. No artificial pin or external holding force is
added.

A CPU diagnostic solve minimizes the native static potential:

`U(q) = elastic(q) + plane_contact(q) - sum(m_normalized * g * q)`.

At `X = X_prev = q`, `V = 0`, `Y = q + g`, and the matching material and
contact anchors, the incremental gradient equals `grad(U)`. Material
damping contributes zero there. The static optimizer is used only to make
the diagnostic initial state. It is not a runtime fallback.

L-BFGS stops after 35 iterations at nodal residual 4.29e-8. Three native
Hessian refinements reduce the full normalized nodal residual to 2.85e-15.
The verification uses this residual, not the optimizer's success flag.

- Six bottom-face contacts supply 14.71500089176154 N upward.
- The stored body's weight is 14.71500089176126 N downward.
- Net vertical force is about 2.77e-13 N. Maximum contact torque is about
  6.98e-15 N·m about the mass center.
- The minimum Gauss determinant is 0.99612715. Contact redetection preserves
  the active pair samples and kinds.
- The static Hessian has three numerical zero modes for the free planar
  translations and yaw. The remaining eigenvalues range from 0.11897 to
  36.0891. This supports a local minimum apart from those symmetries.

An independent reviewer checked the force and torque reductions, the
gradient identity, and saved state continuity. This establishes native
supported equilibrium for this regular box on a frictionless infinite
plane. It does not certify any of the 12 frozen scenes or replace their
pending physical qualification.

## What the unchanged model does at equilibrium

One stationary-candidate probe promotes the original weights to float64
and uses the unquantized equilibrium. Its input nodal residual is 2.85e-15.
The model emits shape norm 0.000276100. The centered displacement RMS is
1.77e-5 cells. The complete incremental objective rises from
0.000661541831316 to 0.000661571067389.

The initial translation residual is about 2.89e-15. The learned shape
raises it to 0.00105620. C0 then corrects vertical translation by
-2.76e-6 cells and reduces that residual to 3.64e-14. Its full nodal
residual remains 0.000572175. The translation solve does its local job;
the full state still moves away from equilibrium.

Separate float32 stationary probes retain the quantized input residual
of 1.09e-6. All four arms emit the same learned norm. S0 and CS reject
all four trial scales. These probes set the inner candidate to the known
stationary state once. They are clearly separate from the rollouts below.

## Ten physical steps with the normal predictor

All four arms start from identical float32 positions and zero velocity.
Each runs ten physical steps and eight queries per step. The run uses the
normal `prepare`, `query`, `commit`, and `advance` flow. It does not reset
positions, zero velocities, or apply the static optimizer during rollout.
Saved velocities equal physical position differences bit for bit.

| Arm | Horizontal COM travel [cells] | Final nonrigid RMS [cells] | Final upward contact force [N] |
|---|---:|---:|---:|
| B0 | 0.0564819 | 0.023916 | 101.986 |
| C0 | 0.00000183 | 0.000154 | 14.644 |
| S0 | 0.0564658 | 0.023895 | 101.903 |
| CS | 0.00000207 | 0.000124 | 14.650 |

The reference weight is 14.715 N. Nonrigid RMS uses a proper mass-weighted
rigid fit against the initial equilibrium. All 320 query states retain
six active bottom-face contacts. No state is nonfinite or inverted.
Active contacts alone do not establish valid benchmark support.

S0 and CS accept all 80 rollout proposals per arm. S0 still drifts almost
as much as B0. Descent of each incremental objective does not guarantee
accurate rest after a fixed number of queries. B0 and C0 have no acceptance
gate. Their zero rejection counts do not establish convergence either.

This is only 0.0333 seconds on one regular, frictionless fixture. C0 and
CS retain small nonzero motion and nodal residuals. The result is useful
evidence for the translation mechanism, not a frozen pass or a long-term
accuracy guarantee. Concurrent CPU timings are not performance evidence.

## The remaining error is already in the learned field

The primary checkpoint loads all 131 state tensors exactly. No parameter
is missing, adapted, or dropped. Its configuration and feature schema
match. Eight core runtime modules match the saved training revision.

At force-free rest, the float32 model emits shape norm 0.000189669. A
float64 query reduces the physical gradient to 1.88e-15 but still emits
norm 0.000261322. An isolated exact-zero-gradient input probe also emits
a nonzero update. Gradient roundoff is not a sufficient explanation.
No zero-gradient substitution was added to the solver.

An independent dense reconstruction of Fusion matches the first eight
B0 and C0 queries to at most 1.53e-9 cells after translation removal.
Zero, affine, and finite-rotation probes also agree. The first learned
field already contains rotation and strain. The active local-gradient
map and frame transforms match their documented definitions. The audit
ran 39 existing tests: 33 passed and six GPU tests were skipped.

A separate adjoint mismatch exists in the unused `gradient_input="fusion"`
feature path. The primary checkpoint uses `local`. That mismatch cannot
explain these results. Changing the old feature contract needs a separate
compatibility decision; this audit leaves it unchanged.

## Evidence and next decision

The scripts, measurements, state arrays, and checks remain under:

- `generated/rest_contact_static_control_20261016/`.
- `generated/rest_contact_model_audit_20261016/`.
- `generated/rest_contact_fusion_audit_20261016/`.

The primary checkpoint SHA256 remains
`46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.

The remaining repair must address the shape update while preserving real
motion. A separate CPU-only L1 probe has been proposed: choose a signed
step length from native energy slope and directional curvature, then check
validity and energy. No such probe or new solver rule has run. Its review
is pending because the current campaign preserves the learned norm.
B0, C0, S0, and CS remain unchanged. Frozen qualification choices, cluster
readiness, every push, and all GPU work retain their existing review gates.
