# Rest-contact scorer: choices for review

Status: **proposal; Anka approval required before use on frozen trajectories**.
Date: 2026-10-16. No result in this document is a benchmark score.

The [freeze contract](rest_on_contact_benchmark_freeze_v1.md) takes precedence.
This record completes missing scorer details from sections 4, 5, 6, and 9 of
the [original specification](rest_on_contact_benchmark_plan.md). It changes no
scene, input, physical threshold, cohort, time window, or query count.

The proposed IDs are in
[rest_contact_support_patches_proposed_v1.json](rest_contact_support_patches_proposed_v1.json).
The [CPU extractor](../bench/rest_contact_patch_proposal.py) can reproduce them.
The JSON is a separate record. It is not part of the frozen bundle.

## Decisions requested

Approve or revise these choices before the scorer uses them on frozen traces:

1. Use the fixed support-side vertex lists in the linked JSON. Use each vertex
   once, with equal weight. Keep a separate frame for each expected interface.
2. Use the numerical tolerances below. These detect undefined geometry. They do
   not create a motion dead band or change either physical threshold.
3. Include both NIO contact directions. Express their normals and locations on
   the child/support sides as defined below. Require positive elastic normal
   load. Check the three-location condition over the child's expected supports.
4. Use explicit missing-data states. Do not turn an undefined frame or absent
   contact data into zero motion or valid support. Keep a separate unresolved
   fall-event definition until it has an agreed operational rule.

Newton contact mapping is a separate review item. These NIO rules do not
approve a Newton radius, force model, contact discretization, or mesh split.

## Fixed material patches

Select patches from the frozen input geometry, before any solver output:

- Read occupied cells from each frozen scene JSON. Preserve its body order.
- Use exposed upward support faces and exposed downward child faces.
- Select a support face when its initial vertical gap to a child face is
  `h/2`, and their horizontal rectangles have positive area overlap.
- Include all four corners of every selected support face. Remove duplicate
  vertex IDs. Give every resulting vertex weight `1 / vertex_count`.
- Use `1e-10 h` only to resolve decimal roundoff in this initial selection:
  require both overlap lengths greater than this value, and gap error no
  greater than this value. At the fixed `h`, this is `2.5e-12 m`.
- Freeze these IDs. Never reselect them from later contacts, normal loads,
  COM motion, or network output.

The patch includes complete support faces. A selected face can cross the
child's footprint boundary. This keeps real support material vertices and
avoids invented intersection vertices. It can extend the patch by less than
one cell past that boundary. A whole-support fit would mix remote deformation
into the frame. A three-corner fit would depend more on local deformation.
The proposed complete-face patch is the recommended middle choice.

All IDs are zero-based. Global IDs index a single scene's `batch.X` or
`batch.sample_corners`. Local IDs index the support body's grid. The JSON
records both lists, their offset, selected support sample IDs, source hashes,
and initial patch geometry. It contains all IDs explicitly, without ranges.

| Scene | Child → support | Vertices | Support faces | Global corner offset |
|---|---|---:|---:|---:|
| O01 | 1 → 0 | 121 | 100 | 0 |
| O02 | 1 → 0 | 91 | 70 | 0 |
| O03 | 1 → 0 | 60 | 36 | 0 |
| O04 | 1 → 0 | 99 | 80 | 0 |
| O04 | 2 → 1 | 30 | 20 | 780 |
| O05 | 2 → 0 | 55 | 40 | 0 |
| O05 | 2 → 1 | 55 | 40 | 385 |
| O06 | 1 → 0 | 49 | 36 | 0 |
| O06 | 2 → 0 | 55 | 40 | 0 |
| O06 | 3 → 0 | 30 | 20 | 0 |

Use the exact committed step-0 coordinates as the frame reference. Convert
them to float64 SI once. The JSON's input-geometry centers are audit values;
they must not replace the realized step-0 coordinates.

At every committed step, let `a` be the selected vertices' equal-weight mean.
Let `P0` and `Pk` be their centered reference and current positions. Form
`H = P0.T @ Pk / n`. For `H = U diag(s) V.T`, use
`R = V diag(1, 1, det(V @ U.T)) U.T`. This maps reference axes into current
world axes. Use `q = R.T @ (COM - a)`. Keep the reference fixed throughout
settling and rest. A planar rank-two patch is valid. Do not align axes again
at steps 300 or 600. Those steps anchor path length only.

## Numerical geometry rules proposed

Use float64 for SI conversion, COM reductions, frame fits, gap/load
evaluation used by the scorer, and path-length accumulation. Float64 cannot
restore information lost by float32 simulation; it prevents further reduction
loss. Do not use a tolerance on COM increments or smooth their traces.

| Quantity | Proposed rule | Reason |
|---|---|---|
| Duplicate support locations | Distance at most `1e-6 h` (`2.5e-8 m`) | Merge repeated geometric locations; do not count copies as independent support. |
| Rank of centered location covariance | Second singular value greater than `max((1e-6 h)^2, 1e-10 s1)` | Require two independent directions; permit planar patches. |
| Rank of each frame point covariance and cross covariance `H` | Same second-singular-value rule | Reject collapsed patches and undefined correspondence fits. |
| Degenerate quad | Diagonal cross-product norm at most `1e-12 h^2` | Reject an undefined normal; never substitute a rest normal in the scorer. |
| Upward normal | `dot(n, -gravity / norm(gravity)) > 1e-8` | Exclude horizontal or downward normals, including roundoff near zero. |
| Positive load | Elastic compressive normal load strictly greater than `0 N` | No numerical force floor or gravity-load fraction is added. |
| Gap and penetration | Use the frozen inclusive limits directly | No slack is added to `gap <= r + 0.01h` and `penetration <= 0.25h`. |

Here `s1` is the largest singular value of the same mean covariance matrix.
Its units are square meters. The absolute covariance cutoff is `6.25e-16 m²`
at the frozen `h`. The smallest initial patch's second singular value is
`0.00125 m²`, well above that cutoff. These values are numerical choices for
review. They have not been fitted to learned trajectories or reference scores.

For location deduplication, sort by `(x, y, z, stable_contact_id)`. Keep the
first location as a representative. Drop a later location if its distance
to any kept representative is at most the duplicate tolerance. Do not merge
transitively through chains. Apply the rank test to the remaining 3D support
locations. Using a horizontal projection instead would be another semantic
choice; it is not proposed here.

For a proper rigid fit, also reject a nonunique reflected solution: if
`det(V @ U.T) < 0` and the second and third cross-covariance singular values
differ by no more than the covariance cutoff above, mark the frame undefined.
Never use an arbitrary SVD rotation to invent a relative-motion value.

## NIO support observations proposed

Use fresh geometry at each committed state. Do not reuse the step-start
contact mask as the scorer's only evidence. Preserve the solver's contact
state and physical-step anchors while collecting observations.

NIO has two directed rows for many body interfaces. Both contribute forces.
For an expected child `b` on support `s`, use these mappings:

| Native row | Normal acting on child | Location on support material |
|---|---|---|
| Owner `b`, partner `s` | Native partner normal `n` | Closest partner point `p` |
| Owner `s`, partner `b` | `-n` | Owner's exposed face sample position `xs` |
| Owner `b`, ground plane | Plane normal `n` | Plane projection `p` |

Keep row identity through geometry evaluation. Do not add two loads together
only because they have opposite native directions. This scorer uses load
positivity to classify locations; it does not report a summed support force.
Deduplicate the mapped support locations after filtering valid rows.

For NIO, use `ke * max(r - gap, 0)` in SI as the elastic normal load, with the
native row's owner material. This is the load used by NIO's lagged friction
law. Damping acts only when penetration is positive in the current law. It
cannot create positive load on a nonpenetrating row. Including damping would
therefore not change positivity for finite positive `ke` in these scenes.
Keep load values distinct from proof of static force/torque balance.

The tangent starts have zero exact compression. Float32 coordinate roundoff
can create tiny signed gap errors. No special exemption is proposed. Record
raw gaps and loads. The first second is outside support-loss scoring, as the
frozen protocol already states.

For every expected interface, retain only rows with finite geometry, a valid
nondegenerate support-side face, an upward mapped normal, positive load, and
both frozen gap limits. Require at least one retained location on each
interface. Then collect the union of retained locations over all expected
supports of the same child. Require at least three distinct noncollinear
locations in that union. If that union fails, all expected interfaces of
that child are invalid for that interval. This follows the specification's
explicit union rule. It does not add three locations per bridge support.

Pair IDs may change. Contacts may move to another face of the same expected
support body. The fixed material patch defines the relative frame; it is not
a filter that deletes otherwise valid contacts elsewhere on that body.
An unexpected body cannot replace a missing expected interface.

## Missing observations and remaining semantic limits

The scorer must distinguish an observed missing support from missing data.
An observed empty valid set makes `I=0`. A failed contact query or absent
required channel makes support-loss time unavailable. An undefined material
frame makes its relative motion unavailable. Neither case can pass. Preserve
world motion and other known failures. Never bridge a missing frame by a
straight segment or hold its previous value.

For known finite traces, add every 3D COM increment at every physical step,
including intervals with no valid contact. Keep all 23 free bodies and 24
expected interfaces. The ten object interfaces each add one relative trace.
Use endpoint `I[k]` for interval `(k-1, k]`. Keep integer missing-interval
counts and multiply by the frozen `dt` only for reporting. Three missing
intervals pass the 10 ms allowance; four fail. Preserve the exact frozen
steps 301–600 and 601–3600, with anchors 300 and 600.

One ambiguity remains beyond these proposed choices. The specification says
that a "fall from support" fails at any time. It does not define that event
in geometric terms. The support-loss check starts at step 301 and permits
three missing intervals. A tangent start is unloaded. A brief lift and a
fall therefore cannot be distinguished by "no positive load" alone. Do not
invent a displacement, speed, gap-duration, or new COM-hull threshold. Until
Anka approves an operational fall rule, report the fall-event check as
unresolved. Nonfinite states and inverted cells remain immediate failures.

Another adapter limit requires review: NIO's nearest-pair capacity can omit
a native contact. The scorer must state whether it uses the solver's complete
fresh native list or a separate exhaustive expected-body search. The proposed
default is a fresh native list, with capacity overflow reported. It does not
prove that a missing pair was physically absent. An overflow that can hide
expected support makes the observation unresolved, not a physical failure.

## Audit and reproduction

The extractor checks the externally anchored manifest hash and every
`SHA256SUMS` entry before and after extraction. It checks all six object
scenes' corner lattices and corner/sample offsets against the frozen realized
state hashes. It does not import the scene factory or run contact detection.
It refuses to write inside the frozen bundle or overwrite an existing file.

An independent CPU rebuild of all 12 scenes on 2026-10-16 matched all frozen
state arrays and constructor sources. Its aggregate state hash was
`2c43d61bb20e4d37fa7157b1cb10854ec18e18dbbfba6d6b7f13924375048b77`.
The proposal generator found all ten patches. Every initial patch has rank
two. These checks establish geometry and identity only, not physical rest.

Reproduce the proposal without changing it:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python \
  -m experiments.lido.bench.rest_contact_patch_proposal \
  --bundle generated/rest_contact_benchmark_v1_freeze_20261016 \
  --check experiments/lido/docs/rest_contact_support_patches_proposed_v1.json
```

After approval, record the reviewed JSON hash, scorer source hash, approval
identity, and date separately from the frozen manifest and solver revision.
Run synthetic trace tests and an independent scorer review before comparisons.
Do not relabel this proposal as approved by changing a default flag.
