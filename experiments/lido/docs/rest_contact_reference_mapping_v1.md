# Newton rest-contact reference mapping v1

Status: draft for Anka. No frozen reference run has started. This file does
not approve the mapping or change the frozen benchmark. Date: 2026-10-16.

The implementation is `bench/rest_contact_reference.py`. Its tests use two
one-cell cubes on the CPU. Those fixtures are separate from the frozen inputs.
All mapping fields are required. There is no default benchmark mapping.
Production construction rejects a missing review record or unresolved choices.

## Preserved inputs and actual model data

Use the verified frozen `scene_factory` wrapper and its exact initial state.
The generic `bench/states.py` SceneV5 reconstruction loses custom holes and
must not rebuild these frozen meshes. Reuse its capture/restore helpers only
where they preserve the verified geometry. Pass each body's realized pin mask
and original node order. Convert
positions and velocities to SI once. Do not regenerate scenes or change poses.
Keep held support bodies in the model and in the frame measurements.

The adapter splits each hex into the five parity-dependent tetrahedra from
`convergence_vbd.voxel_tetrahedra`. It builds material rest matrices first. It
then installs the supplied source positions before collision filtering starts.
It adds exposed surface triangles and edges with zero elastic stiffness.
It creates a real ground collision shape and enables deformable contact.

Newton stores solver positions as float32. The adapter retains the unmodified
float64 source positions and returns float64 observations. This conversion
does not make the Newton solve float64. Scoring reductions remain float64.
The run record must store the maximum source-to-storage position difference.
There is no translation to compensate for it.

Use actual `model.particle_mass` for Newton COM. Tet volume lumping differs
from NIO hex volume lumping. Record total geometric mass, actual dynamic mass,
and COM separately. Both mass and inverse mass are zero on held pins. The
adapter checks exact pin equality in native float32 storage after each step.
It does not repair drift, velocities, or positions.

## Proposed mapping for review

These are proposals only. The numerical values below have not been used on
the frozen scenes. Source NIO constants come from the unchanged SI material
record. Newton parameter names and laws were checked in this clone.

| Quantity | NIO | Proposed Newton common-geometry mapping | Remaining difference |
|---|---|---|---|
| Material | `E=300000 Pa`, `nu=0.30`, `rho=1000 kg/m³`, `eta=100 Pa·s` | Same values; Lamé parameters from `E,nu`; native tet masses | Five tetrahedra replace one hex. Mass lumping and elastic response differ. |
| Ground contact distance | Face-center samples, radius `h/2=0.0125 m` | Particle radius `0.0125 m`; ground margin `0` | Newton samples nodes. NIO samples face centers. The same scalar clearance does not give identical contact patches. |
| Body contact distance | Sample-to-face interaction at `h/2`, not `2r` | Self-contact margin `0.0125 m` | Newton uses vertex-triangle and edge-edge pairs. It also permits within-body self-contact. |
| Extra detection reach | NIO pair detection is unchanged | Ground gap `0.00625 m`; self-contact gap `0.00625 m` | Detection reach is not physical clearance. It must not filter out expected support. |
| Normal stiffness | `ke=750000 N/m` | Set soft and ground `ke=750000`; disable penalty ramp | Newton body contact switches from a quadratic law to a log barrier at half the interaction distance. Equal constants do not make the laws equal. |
| Ground normal law | NIO native law | Keep Newton quadratic ground law (`ground_log_barrier=False`) | Ground and body native laws differ. This is an explicit comparator limit. |
| Contact damping | `kd=500 N·s/m` | Set soft and ground `kd=500` | Newton adds approach damping. Deformable contact has a native `-1e-6 m/s` approach cutoff. Ground uses zero. No claim of law equivalence. |
| Friction | `mu_f=0.6`; smoothing speed `0.01 m/s` | Set both material sides to `0.6`; Newton friction epsilon `0.01 m/s` | Newton and NIO update normal loads and slip differently. Matching speed and coefficient is not matching the entire law. |
| Ground features | Face-center samples | Particle contacts (`ground_full_surface=False`) | Newton full-surface detection is a separate option and is not silently enabled. |
| Adjacent-element exclusion | NIO grid contacts | Newton topological filter: two rings; world-space rest exclusion: zero | Zero global exclusion avoids suppressing contact between close but separate bodies. |
| Edge degeneracy | Different native representation | Newton edge parallel epsilon `1e-5` | This is a solver geometry parameter, distinct from scorer frame rank tolerances. |
| Contact update | NIO physical/query flow | Detect before initialization and every VBD iteration; contact matching `latest` | The adapter refreshes detection again at each committed state for measurement. |
| Displacement bound | NIO native behavior | Newton DAT relaxation `0.85` | This changes the nonlinear iteration path. It is recorded as a solver setting. |
| Candidate buffers | NIO pair buffers | Propose 128 per vertex, 128 per edge, and one ground slot per particle | Check all native count-versus-capacity fields. Any overflow invalidates that run. Do not silently increase capacity within the capped preparation. |

The tests use smaller development constants. They do not instantiate this
proposed benchmark table. A reviewed record must name each field and store
the mapping SHA256 from `ReferenceContactMapping.identity()`.

Anka must decide whether to approve this common-geometry mapping with its
explicit law differences. If a clearance-matched variant needs moved source
nodes, keep that variant separate. Never shift the common-geometry source.

## Native observation and support decisions

At each committed physical step the adapter copies native ground,
vertex-triangle, and edge-edge candidate lists. It clamps reads to buffer
capacity and reports overflow. It recomputes geometry at the committed
positions. It retains the physical-step start positions for damping.

A read-only Warp observer calls Newton's exact native normal-force helpers.
It does not infer force from displacement or use NIO's force law. Ground uses
`_compute_body_particle_contact_force`. Deformable contact uses
`evaluate_self_contact_force_norm` and `damp_collision`. Friction is omitted
from the normal observation because its force is tangent to the native normal.
Stiffness is fixed and the same on the soft and ground material sides. This
makes the observed ground coefficient equal to the solver's mixed coefficient.

Each directed observation contains owner body, partner body (or ground), both
contact points, normal, raw feature distance (`gap_m`), signed surface gap
(`surface_gap_m = gap_m - radius_m`), interaction radius, native elastic load,
native compressive load including damping, feature kind, and row identity.
Body pairs emit opposite directions for
the two owners. Duplicate edge-edge candidate rows represent one interaction.
Zero-distance deformable pairs have undefined native normals and invalidate
the observation; no replacement normal or new tolerance is selected.

Use strict positive native elastic load for support, as in the reviewed NIO
scorer. Also report total compressive load. With positive native stiffness,
both are positive only inside the native interaction range. Approach damping
adds force inside that range. It cannot create an extra loaded contact outside
the range.

`support_geometry_valid` supplies the following proposed native feature mask:

- Ground: the exact plane is present. Its normal and observation must be finite.
- Vertex-triangle: the native triangle's cross-product norm is strictly
  positive. Its vertex is an exposed surface vertex. The same feature-pair
  mask applies to its two directed observations. No quad area is fabricated.
- Edge-edge: both squared edge lengths exceed Newton's supplied
  `edge_parallel_epsilon`. Despite that API name, Warp uses the value as a
  squared-length cutoff to collapse short segments to points. The proposed
  value is `1e-5`, as recorded above. The native closest-point routine treats
  a nonpositive compensated determinant `a*e-b*b` as parallel and uses its
  parallel branch. Parallel edges remain valid if their lengths and resulting
  normal are valid. The adapter does not choose another parallel tolerance.

**Anka must review this native geometry mask before reference support
classification.** NIO keeps its approved quad cross-product rule. The mask
does not replace the fixed support graph, loaded locations, upward normal,
penetration limit, or noncollinear support union checks.
Support classification must use the reviewed fixed support patches and the
same frozen support test. Detection alone is never proof of support. The
adapter returns no support boolean until that classification runs.

The observer uses internal Newton helper functions. They are available in this
clone but are not a stable public API. Hash the adapter and those helper source
files in the reference identity. Revalidate the observer if they change.

## Convergence and preparation limit

Use 50, 100, and 200 iterations at `dt=1/300 s`. Then use 200 iterations at
`dt=1/600 s`. Keep the same physical windows. The half-step full run has 7200
committed states. Its scoring must not discard intermediate states.

`certify_convergence` selects the lowest tested setting that agrees with both
the next tighter setting and the half-step result. All required runs must be
present, complete, finite, and measured on the same fixed cohort. Pass/fail
must agree. Travel differences must be at most ten percent of the frozen
window's travel allowance. Support-loss differences must be at most 1 ms.
A numerically converged but failed reference does not qualify a scene.

Support-loss metrics are the frozen discrete endpoint sums. Compare their
unrounded values in seconds. For example, a one-interval difference at 600 Hz
is about 1.667 ms and does not meet the 1 ms convergence allowance. Keep a
check unresolved when time discretization prevents agreement. Report both
step sizes and metric values. This is not a continuous-time guarantee and
does not add an uncertainty threshold to the frozen test.

Use one shared `PreparationBudget` with the allocation's original monotonic
start time. It ends after 3540 seconds, including setup and output. All scenes
and refinements receive that same deadline. It never adds time or restarts.
A job-level supervisor must enforce the same deadline while a kernel is
active. No preparation job or GPU use is authorized by this module.

Before the four comparison jobs, require the approved scorer, the reviewed
mapping, complete geometry qualification, all per-scene convergence
certificates, and the small repeat check. Cache traces and summaries with
separate input, scorer, Newton source, mapping, and runtime-setting hashes.
Missing evidence yields `inputs_not_ready`. Do not replace a failed scene.
