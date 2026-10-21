# NIO refactor

- Purpose: the design document of the NIO refactor. One chapter per component, written before the code. Each chapter gives the intent, the old and the new shape, the argument list, the data structures with dtype, shape and the meaning of every dimension, and the pseudo code. The pseudo code is what we iterate on.
- Inputs: the design digest (`inputs/design_digest.md`), the switch inventory (`inputs/switch_inventory.md`), the hard-bounds audit (`inputs/hard_bounds.md`) and the requirements with the decision log R1 to R6 (`decisions.md`). Code references point at the clone `learned-instrinic-solver` at bb613eab3 and at Newton `newton/_src/sim/builder.py` of the same checkout.
- Pseudo code convention: a call tree of function names. Names that exist today are written as they are (`newton.ModelBuilder.add_particles`, `grid.cell_graph`). Names that do not exist yet carry `(new)` the first time. Comments stand on their own lines. Forks are written as switches and get an ablation entry.
- Status: chapter 1 drafted 2026-10-21. Nothing implemented.

## Chapter 1: `ModelBuilderNIO.add_nio_body`

### 1.1 Intent

Newton's `add_soft_mesh` (`builder.py:11020-11249`) is the model: the builder owns the geometry work. It resolves the parameters (explicit argument, then the mesh's own arrays, then the builder defaults), places the vertices as particles, adds every element with its rest data computed at add time (`add_tetrahedron` stores the inverse rest matrix and returns the volume, `builder.py:10155-10220`), lumps the element mass onto the particles, generates the collision surface (`TetMesh.compute_surface_triangles`, then `add_triangle` per face) and the collision edges, and the model ends up with plain arrays. The solver never sees a mesh file, a dict or a Python object; it reads arrays and allocates device data.

`add_nio_body` does the same for a hex body: corners become particles, hex cells become elements with their lattice data, the cell graph of the context window and the exposed faces are built at add time, the collision proxy mesh is embedded into the cells at add time, and everything lands on the model through Newton's custom frequencies. The solver of chapter 2 reads those arrays only.

### 1.2 Old and new

| | Today (`newton_solver.py`, lines of the clone after the docstring edit of 2026-10-21) | New |
|---|---|---|
| Entry | free function `add_hex_body(builder, cell_counts, h, ...)` (`newton_solver.py:87-149`) plus `attach_bodies(model, builder)` after `finalize` (`:152-155`) | method `ModelBuilderNIO.add_nio_body(...)`; `finalize` carries the tables to the model through custom frequencies; no second call |
| Shapes | full box only (`Grid.build`) | any hex lattice body (`HexMesh`: box, voxel shape, lattice with holes); tet bodies later through the same table layout (R6) |
| Particles | the hex corners are the Newton particles (`add_particles`, mass rho h³ lumped, pins by zero inverse mass) | the collision proxy vertices are the Newton particles (kinematic, radius = collision radius); the hex corners live in their own table `nio:corner` with their state in `State` custom attributes; the solver updates the proxy from the corners (Anka, 2026-10-21) |
| Pins | one name from `grid.BOX_PINS` | a name for boxes, or a bool mask over the corners, or none |
| Collision geometry | the exposed hex faces, built inside the solver at every init (`BodyMeshes`, `contact.py:162-190`) | a collision proxy mesh given by the caller, or generated from the exposed faces with duplicated corners when none is given; its vertices are the Newton particles, embedded in the cells at add time |
| Precomputation | `Grid.build` inside the solver per distinct shape (`GridCache`) | in the builder once per body: lattice, cell graph, faces, masses, pins, frame corners, proxy embedding |
| Model data | `model.lido_bodies`, a Python list of `HexBody` records | plain arrays on the model under the frequencies `nio:body`, `nio:hex`, `nio:edge`, `nio:face`, `nio:proxy` (section 1.5) |

### 1.3 Argument list

```
ModelBuilderNIO.add_nio_body(
    hex_mesh:        HexMesh,                      # (new) corners [P,3] in metres, hex cells [C,8]; a cubic lattice (section 1.4)
    collision_mesh:  newton.Mesh | None = None,    # triangle surface for collision detection, body frame, metres; None = exposed hex faces
    *,
    pos:             Vec3  = (0, 0, 0),            # world position of the body frame origin [m]
    rot:             Quat  = (0, 0, 0, 1),         # orientation of the body frame (x, y, z, w)
    vel:             Vec3  = (0, 0, 0),            # initial velocity of every corner [m/s]
    scale:           float = 1.0,                  # uniform scale on hex_mesh and collision_mesh vertices
    density:         float | None = None,          # rho [kg/m^3]; None = hex_mesh.density, else builder default
    youngs_modulus:  float | np.ndarray | None,    # E [Pa], scalar or per cell [C]; None = hex_mesh.E, else default
    poissons_ratio:  float | np.ndarray | None,    # nu, scalar or per cell
    damping:         float | np.ndarray | None,    # eta [Pa s], scalar or per cell (metric damping 0.5 eta/dt |F^T F - C_prev|^2)
    pins:            str | np.ndarray | None = None,  # "none" / a lattice face name (box only) / bool mask [P]; pinned = kinematic, mass 0
    contact_radius:  float | None = None,          # collision radius of a proxy vertex [m], also its Newton particle radius; None = 0.5 h
    contact_stiffness: float | None = None,        # ke [N/m] per proxy vertex (the law of chapter 3 reads it)
    contact_damping: float = 0.0,                  # kd [N s/m]
    friction:        float = 0.0,                  # Coulomb coefficient mu_f
    proxy_radius:    np.ndarray | None = None,     # per proxy vertex radius [Vc], overrides contact_radius
    proxy_stiffness: np.ndarray | None = None,     # per proxy vertex stiffness [Vc], overrides contact_stiffness
    label:           str | None = None,
    custom_attributes: dict | None = None,         # forwarded per entity as add_soft_mesh does
) -> int                                           # body index in the nio:body table
```

What is deliberately not an argument: the context window, the mode count, the solver's numerical options and the checkpoint. Those belong to the solver (chapter 2) and to the network config; the body is geometry and material only. `contact_stiffness`, `contact_damping` and `friction` are kept per body so that chapter 3 (collision) can read them per proxy vertex; whether the law uses them as a stiffness, as a stiffness ratio kappa = ke / (E h), or as a network input is chapter 3's decision.

### 1.4 Input types

`HexMesh` (new, in the spirit of `newton.TetMesh`, `newton/_src/geometry/types.py:1782`):

| Field | dtype, shape | Meaning |
|---|---|---|
| `vertices` | float32 [P, 3] | corner rest positions, body frame, metres |
| `hex_indices` | int32 [C, 8] | corner ids per cell, local order 000..111 with z fastest, the order of `Grid.cells` (`grid.py:120`) |
| `h` | float | edge length of the cubic cell [m]; the solver's length unit |
| `corner_lattice` | int32 [P, 3] | integer lattice coordinates of every corner; `vertices = h × corner_lattice` |
| `cell_lattice` | int32 [C, 3] | lattice coordinates of every cell (its 000 corner) |
| `density`, `E`, `nu`, `eta` | float or float32 [C] | optional, per body or per cell, overridden by explicit arguments |
| `custom_attributes` | dict | per-vertex or per-cell arrays with their frequency, as `TetMesh` carries them |

Constructors: `HexMesh.from_voxels(occupancy [nx, ny, nz] bool, h)` (the voxel shapes of `scenes_v5`; the same enumeration as `Grid.from_voxels`, `grid.py:239-270`), `HexMesh.box(cell_counts, h)`, `HexMesh(vertices, hex_indices)` with a check that the cells form an axis-aligned cubic lattice (the energy of `hex.py` is written for the unit cube; a general hexahedron is not supported and the check says so).

Lattice and origin. The lattice is an index space, not a shape assumption: a body occupies any subset of the cells of its bounding lattice (nx, ny, nz) (an L-shape, a shape with holes; `Grid.from_voxels` takes an occupancy array of that shape, `grid.py:239-253`). Lattice corner (0, 0, 0) is the minimum corner of the bounding lattice, its world position is `pos`, and it need not belong to the body; it is only the origin of the body's coordinates (`HexBody.origin`, `newton_solver.py:66`; the solver normalises every position as (q − pos) / h). For a `HexMesh(vertices, hex_indices)` input the lattice is derived: origin = the minimum of the vertices (or `pos` when given), `corner_lattice` = round((vertices − origin) / h), `lattice_shape` = max(corner_lattice) + 1. Today's dense bounding-lattice tables (the padded `cell_id` lookup of `grid.cell_graph`, `grid.py:97-100`; the linear `corner_index` of the full lattice, `grid.py:110-112`) are an implementation convenience with memory of the order of the bounding volume, not a requirement; a sorted or hashed neighbour lookup removes them.

Collision proxy: `newton.Mesh(vertices [Vc, 3], indices [3 Tc])`, body frame, metres. It does not need to share vertices with the hex lattice. When `None`, the builder generates it from the exposed hex faces: two triangles per quad, the quad corners as vertices (today's `BodyMeshes`, `contact.py:179-180`).

### 1.5 Data structures on the model

All through Newton custom frequencies (`ModelBuilder.add_custom_frequency`, `add_custom_attribute`, `add_custom_values_batch`, `builder.py:2141-2225, 2420-2510`), declared once in `ModelBuilderNIO.__init__`. Every array below is one row per entity of its frequency; `finalize` turns the lists into Warp arrays on the model and checks that all attributes of one frequency have the same count.

Frequency `nio:body`, one row per body (B rows):

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `corner_start`, `corner_count` | int32 | the body's hex corners in `nio:corner` |
| `particle_start`, `particle_count` | int32 | the body's proxy vertices in `model.particle_q` (kinematic Newton particles) |
| `hex_start`, `hex_count` | int32 | its rows in `nio:hex` |
| `edge_start`, `edge_count` | int32 | its rows in `nio:edge` |
| `face_start`, `face_count` | int32 | its rows in `nio:face` |
| `proxy_start`, `proxy_count`, `proxy_tri_start`, `proxy_tri_count` | int32 | its rows in `nio:proxy` and `nio:proxy_tri` |
| `h` | float32 | cell size [m] |
| `origin` | vec3 | world position of lattice corner (0, 0, 0) at rest (`pos`) |
| `rot` | quat | the body frame rotation applied at add time |
| `lattice_shape` | vec3i | (nx, ny, nz) of the bounding lattice |
| `density`, `E`, `nu`, `eta` | float32 | body values (per-cell overrides live in `nio:hex`) |
| `contact_stiffness`, `contact_damping`, `friction`, `contact_radius` | float32 | body contact values |
| `pin_kind` | int32 | 0 none, 1 lattice face, 2 mask |
| `free` | bool | no pinned corner (a free body: the centroid completion applies) |
| `kron` | bool | box lattice with a lattice-face pin or no pin: the Kron fast-diagonalisation solve applies (`fusion.py:559`) |
| `ref_corners` | vec3i | three corner ids that fix the frozen frame R_ref (`grid.reference_corners`) |
| `label` | str | optional name |

Frequency `nio:corner`, one row per hex corner (P rows over all bodies; the corners are not Newton particles, Anka 2026-10-21):

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `rest` | vec3 | rest position, body frame, metres (= h × lattice) |
| `lattice` | vec3i | integer lattice coordinates |
| `mass` | float32 | rho h³ × (cells sharing the corner) / 8 (`Grid.from_voxels`, `grid.py:299`) |
| `pinned` | bool | kinematic corner: its position and velocity are prescribed by the incoming state |
| `body` | int32 | body index |
| `q`, `qd` (STATE) | vec3, vec3 | the corner positions and velocities, custom attributes with `assignment = Model.AttributeAssignment.STATE` (`model.py:161`): they travel in `state_in` / `state_out` like `particle_q` / `particle_qd`; `finalize` seeds them with pos + rot(rest) and `vel` |

Frequency `nio:hex`, one row per cell (C rows over all bodies):

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `corners` | int32 [8] (stored as 8 int32 attributes or one `wp.types.vector(8, int32)`) | global ids into `nio:corner`, local order 000..111 z fastest |
| `body` | int32 | body index |
| `lattice` | vec3i | lattice coordinates of the cell |
| `exposed` | int32 bit mask of 6 | which of the six faces are exposed (neighbour voxel absent) |
| `E`, `nu`, `eta` | float32 | per-cell material (equal to the body values unless given per cell) |

Frequency `nio:edge`, one row per directed cell-graph edge (E rows), the context window (`grid.NEIGHBOURHOODS`, built by `grid.cell_graph`, `grid.py:88-107`), sorted by destination within a body, self edge included:

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `src`, `dst` | int32 | global cell ids |
| `rest` | vec3 | rest centre offset src − dst in cells |

The CSR offsets `[C+1]` are derived at solver init from `dst` (sorted), not stored. These are not Newton's bending edges (`add_edge`, `builder.py:10222`); they have their own frequency on purpose.

Frequency `nio:face`, one row per exposed face (S rows; today's `FaceSamples`, `structs.py:27-32`):

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `cell` | int32 | global cell id |
| `side` | int32 | face id 0..5 in `hex.FACE_NORMALS` order |
| `corners` | int32 [4] | global ids into `nio:corner`, counter-clockwise around the outward normal |

Frequency `nio:proxy`, one row per collision proxy vertex (Vc rows), and `nio:proxy_tri`, one row per proxy triangle (Tc rows):

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `particle` | int32 | the Newton particle id of this proxy vertex (`model.particle_q` row) |
| `cell` | int32 | the hex cell the vertex is embedded in |
| `weights` | float32 [8] | trilinear weights of the vertex in that cell at rest; position = sum_k weights_k × corner_k |
| `rest_offset` | vec3 | rest position minus the cell centre, cells; for vertices outside every cell the nearest cell is used and the offset says how far |
| `normal_rest` | vec3 | area-weighted vertex normal at rest, body frame |
| `radius` | float32 | collision radius [m] |
| `stiffness` | float32 | contact stiffness [N/m] |
| `body` | int32 | body index |
| `tri` (on `nio:proxy_tri`) | int32 [3] | proxy vertex ids |

Newton particles are the proxy vertices only: `particle_q` and `particle_qd` their positions and velocities, `particle_mass` and `particle_inv_mass` 0 (kinematic: Newton's integrators and the other solvers leave them alone, the collision pipeline treats them as moving geometry), `particle_radius` the collision radius. One particle-frequency attribute, `nio:particle_body` int32, says which body a proxy particle belongs to (−1 for particles that are not NIO). Pins are a corner property (`nio:corner.pinned`); the zero-inverse-mass trick of today (`newton_solver.py:240`) goes.

Decided (Anka, 2026-10-21): the proxy vertices are the Newton particles, the corners are not; the solver writes the proxy from the corners (F1 in section 1.7 is closed).

### 1.6 Pseudo code

```
class ModelBuilderNIO(newton.ModelBuilder)

__init__()
  -> newton.ModelBuilder.__init__
  -> add_custom_frequency, add_custom_attribute      # declare the nio:* tables of 1.5, once

add_nio_body(hex_mesh, collision_mesh=None, pos, rot, vel, material, pins, contact) -> body index
  -> _resolve_material                               # argument > hex_mesh field > builder default
  -> _resolve_pins                                   # face name / bool mask / none -> corner mask
  # corners: NIO table, not particles
  -> _lumped_corner_mass                             # rho h^3 x (cells sharing the corner) / 8
  -> add_custom_values_batch                         # nio:corner
  # cells
  -> grid.cell_graph                                 # context-window edges, CSR by dst
  -> _exposed_faces                                  # face exposed = neighbour voxel absent
  -> grid.reference_corners                          # three corners for the frozen frame
  -> add_custom_values_batch                         # nio:hex, nio:edge, nio:face
  # proxy = the Newton particles
  -> _proxy_from_faces      (only if collision_mesh is None)   # duplicated exposed corners, 2 triangles per quad
  -> _embed_proxy                                    # per proxy vertex: cell + trilinear weights
  -> add_particles                                   # kinematic (mass 0), radius = contact radius
  -> add_triangles                                   # collision geometry only, zero stiffness
  -> add_custom_values_batch                         # nio:proxy, nio:proxy_tri
  # body
  -> add_custom_values                               # nio:body row: ranges, h, origin, material, contact, flags

finalize(device)
  -> newton.ModelBuilder.finalize                    # tables -> Warp arrays; corner_q / corner_qd seeded from rest, vel
  -> _check_nio_tables                               # ranges contiguous, proxies reference valid cells and corners

class SolverNIO(newton.SolverBase)                   # chapter 2; shown only where it touches the tables

step(state_in, state_out, control, contacts, dt)
  -> read  state_in.nio_corner_q, nio_corner_qd      # pinned corners: these are the prescribed values
  -> prepare, K iterations, advance                  # chapter 2
  -> write state_out.nio_corner_q, nio_corner_qd
  -> _update_proxy                                   # particle_q / qd [proxy] = weights . corner q / qd
```

Names without a prefix are methods of the class above them; `grid.cell_graph` and `grid.reference_corners` exist today (`grid.py:88, 334`), everything else is new.

### 1.7 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| F1 proxy visibility | closed | decided by Anka on 2026-10-21: the proxy vertices are the Newton particles (kinematic, plus `add_triangles`); the hex corners are not particles; the solver updates the proxy from the corners | none |
| F2 default proxy | closed | decided 2026-10-21: a given mesh is used; without one the builder generates the proxy from the cell-mesh surface with duplicated corners, for compatibility | none |
| F3 context window | builder stores the widest window, the solver selects | or the builder stores one window given at add time | implementation choice; the benchmark result (depth helps, ring2 does not) favours storing "ring1" and "ring2" both and letting the solver pick |
| F4 material granularity | per body scalars or per cell arrays | per cell costs one float per cell per field; `units.material_from_si` is per body today | arm: per-cell E on a graded body |
| F5 mass lumping | cells sharing the corner / 8 (`Grid.from_voxels`) or exact volume shares | identical on a cubic lattice; differs only for a future non-cubic element | none |
| F6 proxy embedding | trilinear in the containing cell, nearest cell outside | or projection onto the nearest exposed face with barycentric weights (the embedding `contact_kernel.py` uses for partner faces today) | chapter 3 decides what the proxy must follow: the volume (trilinear) or the surface (face weights) |

### 1.8 Open questions for Anka

1. Does the collision proxy need per-vertex stiffness and radius as inputs to the network (your idea note: radius as the seventh input, stiffness as an input), or per body? The table carries both; the argument list exposes both.
2. May a proxy vertex lie outside the hex volume (an offset skin)? If yes, F6 "nearest cell with rest_offset" is the embedding; if no, the builder rejects it.
3. Per-cell material (F4): wanted now, or later with the tet bodies?
4. Should `pins` also accept a per-corner target motion (kinematic trajectory) at add time, or does that stay with the state as today (the incoming `nio:corner_q` of a pinned corner is the prescribed position)?
5. The proxy particles are updated from the corners every iteration or only at the step end? Every iteration costs one small kernel per iteration and lets chapter 3 re-detect inside a step; step end is what today's frozen pair list does.
