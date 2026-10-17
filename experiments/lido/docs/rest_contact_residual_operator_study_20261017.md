# Proposed residual-conditioned learned update

Date: 2026-10-17. Status: proposal only. Not implemented or run.

The next structural study should use the full native residual as an input
to a learned compliance operator. The proposed update is

`d = -P_theta(state) r`.

Here `r` is the native objective gradient at every unpinned node in one
connected moving-body contact group. This fixes the sign in the update.
It comes from the current query and the fixed native physical objective.
`d` is the nodal position correction in matching solver units.
Geometry, materials, contact state, and physical and query history enter
`P_theta`. They have no separate additive path to `d`. Independent contact
groups must not exchange residuals through this operator.

If `P_theta` is finite, `r = 0` gives `d = 0`. If its norm stays bounded near
equilibrium, `norm(d) <= C norm(r)` gives continuity at zero. This statement
does not require the operator itself to vary smoothly at every contact
branch. It does require a uniform local bound. Nonfinite values must remain
reported failures. They must not be hidden by a zero mask.

This is a whole-group zero invariant. A zero sum of nodal forces is weaker
than zero at every free node. Also, a mixed operator can move body A when
`r_A = 0` but a contacting body B has a nonzero residual. A coupled Newton
step can do this too. Independent body zero in that case is a distinct
requirement. It does not follow from this proposal and can restrict the
coupled response.

The operator should learn compliance, which maps force imbalance to
position change. Its scale must account for elastic and contact stiffness,
as well as inertia and damping. Mass alone does not supply that scale.
The units must match the native residual normalization and the solver's
position units. A symmetric positive semidefinite operator gives
`r dot d <= 0`. This would not prove a finite nonlinear step is stable or
decreases the native objective across contact changes. The operator form,
bounds, and cost still need a design and tests.

Global translation and nodal shape should come from the same nodal field.
For an unpinned body, define `M = sum_i m_i`,
`t = sum_i m_i d_i / M`, and `s_i = d_i - t`.
Then `sum_i m_i s_i = 0`. The matching residual split is
`R = sum_i r_i` and `r_shape_i = r_i - (m_i / M) R`.
It obeys `sum_i r_i dot d_i = R dot t + sum_i r_shape_i dot s_i`.
Thus `R = 0` does not remove a nonzero shape residual. Both outputs must
keep their dependence on the full residual. Pinned bodies need a constrained
free-DOF map; the unpinned rigid split must not move pins.

The V5 and V6 measurements support this study. V6 strengthened the radial
zero-loss signal and tested normalized active-output preservation. Yet its
private raw shape norms stayed at least 932 times above epsilon. Its raw
direction norms stayed at least 118 times above epsilon. The corresponding
normalization factors stayed above 0.9999994 and 0.9999641. Neither trial
entered a range that attenuates motion toward zero. All 777 equilibrium
updates in each trial hit the global gradient clip. These results do not
prove that the existing model cannot learn zero. They give little support
for another weight change to the same loss and output form.

The proposed algebra addresses a query invariant. It does not prove a
fixed point of the full physical step. A static body starts the next step
at its gravity predictor. The solver still must return to the supported
state within eight queries and keep consistent contact history. The saved
V6A and V6B G01 traces show coherent early local corrections across four
headings, followed by corrections that change sign. Their final COM
displacements at two seconds are below V5, but above the primary checkpoint.
These traces have no per-query head diagnostics. They do not identify a
head as the cause. A zero-query invariant alone would not establish that
this physical feedback is stable.

A separate follow-up control could start queries at `X + V`, with pinned
nodes kept at `X`. Gravity would remain in `Y = X + V + g` and in the native
objective. `Step.prepare` sets
[`Y` and the candidate separately](../step.py#L560). It then
[detects contacts from physical `X` and `V` and evaluates the candidate](../step.py#L595).
This control need not change the physical initial state, objective, or contact
anchors. It must still refresh candidate-dependent residuals and features.
At exact static native balance with `V = 0`, it starts at `X`. A finite
zero-preserving operator could then retain that state from the first query,
if preparation preserves the same native balance and contact history.

This initialization control is also unimplemented and untested. It is not
part of V6. Current `Y` already solves rigid free flight under gravity.
Starting at `X + V` instead creates the nodal inertial residual
`r_inertia = -D_inertia g` there. `D_inertia` is the native diagonal inertia
operator on free nodes. Its nodal coefficient is
`unit_rho[body_i] * batch.mass[i]` in the solver's units.
Here `g` is the stored gravity displacement, not SI acceleration.
The solver must recover the gravity displacement within its query budget.
Active accuracy can regress. A separate solver-variant study must retain
the frozen physical inputs and protocol. It cannot credit the operator
alone with fixing the current gravity predictor.

Validation must include exact group-zero and shrinking-residual tests,
mixed groups, pins, stale query history, rotations, material scale, and
contact changes. It also needs longer independent coupled physical replay
with fresh native target checks. The current coupled pool has only nine
training groups and one private group. Its query certificates do not
certify stable static stacks. Frozen O-scene stability is also unqualified.
Neither source can support a general stability claim on its own.

The unchanged frozen rest, accuracy, rollout-survival, and step-time gates
remain necessary. No speed claim, accepted architecture, or passing result
is attached to this proposal. No frozen state would enter training.

Evidence is under `generated/rest_contact_fix_20261016/`:

- `pilot_v6_final_findings.md` and `pilot_v6_paired_review_final.md`.
- `pilot_v6_strata_final.csv` and `v6_private_before_repeat_differences.json`.
- `G01_v6_saved_trace_final.json`, with all headings and fault rows.
- `G01_v6_saved_trace_final.png` and `.csv`, with the full two-second trace.

See the [campaign report](rest_contact_fix_campaign_20261017.md) for the
current acceptance status.
