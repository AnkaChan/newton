# Rest-contact confirmed-fall rule v1

Date: 2026-10-16. Status: delegated semantic decision; no frozen trajectory
was used to select or validate this rule.

Anka replied **"you decide"** when asked to resolve the missing fall-event
definition. The root agent delegated this implementation. This record adds
that definition separately from the previously approved scorer proposal.
It does not change the approved proposal or its hash.

## Decision

At every committed physical step, starting at step 1, mark a free body as a
confirmed fall only when both statements are true:

1. Every expected support interface is known invalid at that step.
2. The body's actual mass COM is strictly below every expected support level.

For an object support, use the minimum upward projection of its **current
fixed material patch vertices**. Upward means opposite the frozen gravity.
For ground, use signed distance to the actual upward ground plane. Do not
add a sample radius to the plane or patch level.

Let `u = -gravity / norm(gravity)`, and let `c` be the actual mass COM. For
object support `e` with fixed material vertex IDs `P_e`, define:

```text
d_e = dot(c, u) - min(dot(x_j, u) for j in P_e)
```

For ground `n dot x = a`, with `n` pointing upward, define:

```text
d_e = (dot(n, c) - a) / norm(n)
```

The body is a confirmed fall when each expected interface is known invalid
and every `d_e < 0`. Equality is not a crossing. There is no length allowance,
speed allowance, duration allowance, or new physical pass threshold.

This is a conservative event definition. It records confirmed downward
passage. It does not estimate the first instant of detachment. A detached
body above a support is not yet a confirmed fall under this rule. The
existing total support-loss measurement still counts that absence from the
frozen start of its scoring window. World and relative COM travel still
include every committed interval.

## Multiple supports and missing evidence

A bridge must cross all its expected support levels. Use each support's own
fixed patch. Do not average the two levels. A single known valid expected
interface prevents a confirmed-fall label, even if another interface has
missing data. This preserves an observed physical support.

When no expected interface is known valid, unknown contact data makes the
fall decision unresolved. An unavailable support frame, missing patch,
nonfinite coordinates, or missing ground plane also makes it unresolved.
Do not replace those cases with a zero clearance or a fall label. Invalid
positions, undefined relative frames, and other faults retain their separate
failure or unresolved records in the metric scorer.

Use actual fixed nodal masses and float64 COM reduction. Keep all measured
free bodies. A body remains in the cohort after the event. Record the first
confirmed-fall step as an invalid-run event. Keep later metrics if the run
continues. A later return to support cannot erase the event.

## Implementation and checks

Implementation: [`rest_contact_fall.py`](../bench/rest_contact_fall.py).
The caller supplies positions, masses, expected interfaces, contact decisions,
frame availability, and ground planes explicitly. The module never moves a
body, changes contact state, or advances a solver. It returns one decision
per measured body and evaluated support clearances as diagnostics.

The separate tests use small development geometry only. They cover:

- Detachment above a support and strict crossing below it.
- Exact zero clearance and a small negative clearance.
- A known valid support and mixed known/unknown bridge contacts.
- Crossing one versus all bridge supports.
- The minimum current patch level instead of its mean or initial level.
- Actual unequal nodal masses.
- Unknown contacts, undefined frames, missing positions, and missing ground.
- Signed ground distance and NumPy boolean evidence.

All 12 tests pass on CPU. A regression test first exposed rejection of NumPy
boolean frame evidence. The implementation now accepts both Python and NumPy
booleans. Ruff checking and formatting checks pass.

This rule needs separate review by the root agent because its author also
reviewed the earlier metric modules. It does not approve reference contact
mapping, physical reference qualification, GPU work, or OSMO submission.
