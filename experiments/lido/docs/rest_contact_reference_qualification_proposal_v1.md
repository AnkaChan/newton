# Reference preparation checks for review

Status: proposal for Anka. Date: 2026-10-16. No frozen rollout has used these
choices. This proposal does not change the frozen scenes or score limits.
The earlier Newton mapping proposal remains a separate, unchanged file.

Physical feasibility and solver performance are separate facts. The geometry
check below asks whether the contact graph can balance gravity. It does not
need Newton to hold the bodies still. A Newton failure leaves its comparison
unresolved. It does not excuse a NIO failure or show that a fixture is invalid.

## Physical feasibility before a rollout

Use the verified frozen scene wrapper. Check every realized initial tensor
against the frozen hashes. This includes the actual pin mask, occupied cells,
positions, material constants, and zero velocities. Keep all 12 scenes fixed.

Use the source hex masses and float64 COM reductions for this physics check.
Read exposed face contact geometry at the initial state. The existing NIO
observer can provide these locations without a learned query or physical step.
It does not use the Newton mapping. Record the source masses and contacts.
Newton rollout COM measurements still use Newton's actual tet masses.

The proposed initial contact rule uses the frozen `h/2` clearance. A contact
row must reach an intended body pair, have a finite upward normal, and have
nonzero exposed support area. Reuse the approved source support deduplication,
area, upward-normal, and covariance-rank rules. Do not require positive load
at the tangent start. Zero initial compression is expected.

The new clearance tolerance is **proposed as 1e-6 m**. Use it only to recognize
initial tangency in the stored geometry. It permits no pose change. An initial
surface gap below minus this tolerance is a visible clearance fault. A contact
within this tolerance on an unintended pair is also a visible fault. The
scored support limits stay unchanged.

For each free body, form the union of actual support locations. Require at
least three noncollinear locations and nonzero horizontal hull area. For one
horizontal support on the ground or a held body, require the projected COM
margin to be at least the frozen `0.5h`. The helper reports the actual margin
and area. Its hull uses sampled locations. This is a conservative subset of
the occupied support patch. Failure to prove the margin leaves geometry
unresolved; it does not prove that the full occupied patch cannot support it.

For stacks, bridges, and shared foundations, solve all free-body balances
together. Give each actual contact location one nonnegative normal-load
variable. Apply equal and opposite forces to its two bodies. Use the two
actual application points for torque. Include each body's own mass and COM.
Held bodies and the ground can supply external reactions. This method must
carry the weight of bodies above a foundation. An isolated COM test cannot
replace it. The implementation also reports this balance witness for the
other scenes.

These are hypothetical static loads. They prove a gravity and torque balance
within the stated residuals. They are not measured Newton loads, and they
never enter the rest scorer. The witness uses normal forces only. It makes
no extra friction assumption. Failure to find this sufficient witness leaves
the physics unresolved; it is not a proof of impossibility or a full elastic
equilibrium solve.

The new numerical values below need review before frozen use:

| Quantity | Proposed value | Use |
|---|---:|---|
| Initial clearance tolerance | `1e-6 m` | Recognize the recorded tangent contacts. |
| Maximum force residual norm per free body | `1e-6 N` | Verify the static witness in SI units. |
| Maximum torque residual norm per free body | `1e-8 N m` | Verify the static witness about each actual COM. |
| HiGHS primal and dual feasibility tolerance | `1e-9` | Produce a candidate witness; raw SI residuals still decide acceptance. |

The linear solve uses SciPy's existing HiGHS interface. Its time limit is the
remaining shared allocation minus the final 20-second output reserve. It
gets no separate extension. Record solver status, each hypothetical load,
each force and torque residual, and the tolerances.

For overlap, disjoint axis-aligned material bounds prove that two meshes do
not intersect. Touching bounds have no positive-volume overlap. Overlapping
bounds do not prove mesh intersection. Such a pair needs an exact mesh check
and remains unresolved. No shrink, pose shift, replacement, or retry follows.

Pin identity is a separate exact frozen-state hash check. This physics check
does not infer pins from nearby surfaces or from a requested pin name.

## One short repeat for G01 and O04

The original plan requests one extra short prefix for G01 and O04. It gives
no exact prefix duration or numeric meaning for a material noise fraction.
The following fills that gap and needs review before use.

Propose **600 steps at 300 Hz, or 2 seconds**, once for each of G01 and O04.
Use the lowest common reference setting selected by the four convergence
runs. Restore the same frozen initial state. Use the same mapping and code.
Compare this repeat with the matching first 600 steps of that setting's
existing full trace. This is the named repeat check, not another calibration
or baseline. All work stays inside the original 59-minute preparation cap.

Record every committed state. Use the exact 1–2 second scoring window. Do
not smooth, apply a dead band, or downsample. For every world and relative
travel trace, report both absolute travel values, their unrounded difference,
and their fractions of the fixed `0.000125 m` one-second budget. Report all
support-loss values and differences too. Keep the fixed cohort.

Propose **10%** as the meaning of a material part of the travel budget for
this reference-noise review. Under this proposal, either absolute reference
travel or repeat variability above 10% leaves the reference-noise check
unresolved. The implementation has no default for this fraction. A record
with `material_budget_fraction: null` reports measurements and explicitly
leaves the decision open. This does not raise or lower the NIO score limit.
If the check is unresolved, review the evidence; do not adjust the fixture,
threshold, or repeat count to obtain a pass.

## Records and entry points

The proposed record has an explicit `review_record`, all four numerical
values above, `repeat_prefix_steps: 600`, and the reviewed
`material_budget_fraction`. No tool creates an approval record for Anka.

`bench/rest_contact_reference_qualification.py` contains the small geometry,
coupled load-balance, and repeat-metric helpers. Its tests use analytical CPU
fixtures. `bench/rest_contact_reference_run.py` provides a CPU-only source
physics entry point, `prepare_frozen_physical_geometry`. It needs this review
record and the shared deadline. It needs no Newton mapping or rollout.

The reference entry point can run the four specified refinements and the two
named repeats only after the required approvals. It records physical
feasibility, Newton comparison convergence, repeat evidence, and suite
completeness as separate fields. A per-scene result never certifies all 12
scenes. The final cache must match the exact scene, scorer, reference source,
mapping, review-record, and solver-setting hashes.

The job supervisor must enforce the same hard deadline while a kernel runs.
These helpers submit no job and spend no GPU budget by themselves. No OSMO
job or GPU work may start without Anka's explicit go.
