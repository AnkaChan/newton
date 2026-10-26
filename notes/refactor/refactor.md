# NIO refactor

- Purpose: the design document of the NIO refactor. One chapter per component, written before the code. Each chapter gives the intent, the old and the new shape, the argument list, the data structures with dtype, shape and the meaning of every dimension, and the pseudo code. The pseudo code is what we iterate on.
- Inputs: the design digest (`inputs/design_digest.md`), the switch inventory (`inputs/switch_inventory.md`), the hard-bounds audit (`inputs/hard_bounds.md`) and the requirements with the decision log R1 to R6 (`decisions.md`). Code references point at the clone `learned-instrinic-solver` at bb613eab3 and at Newton `newton/_src/sim/builder.py` of the same checkout.
- Pseudo code convention: a call tree of function names. Names that exist today are written as they are (`newton.ModelBuilder.add_particles`, `grid.cell_graph`). Names that do not exist yet carry `(new)` the first time. Comments stand on their own lines. Forks are written as switches and get an ablation entry. From chapter 2 on, the control flow (for, if, else) is written out with indentation, one statement per line, so the logic of a step is visible (Anka, PR #3 review round 1, 2026-10-23).
- Status: chapter 1 drafted 2026-10-21, agreed 2026-10-22 (PR #1, two review rounds), implemented in `experiments/nio/` (PR #2: `hex_mesh.py`, `builder.py`, `_legacy.py`, `tests/`); the tables are exposed as `model.nio.<table>_<field>` and the corner state as `state.nio.corner_q` / `corner_qd`. Chapter 2 drafted 2026-10-23 from the design discussion of the same day (Anka, chat), agreed 2026-10-23 (PR #3, two review rounds plus chat), implemented in `experiments/nio/` (PR #4: `solver.py`, `optimizer.py`, `objective.py`, tests); no optimizer implementation yet.

## Chapter 1: `ModelBuilderNIO.add_nio_body`

### 1.1 Intent

Newton's `add_soft_mesh` (`builder.py:11020-11249`) is the model: the builder owns the geometry work. It resolves the parameters (explicit argument, then the mesh's own arrays, then the builder defaults), places the vertices as particles, adds every element with its rest data computed at add time (`add_tetrahedron` stores the inverse rest matrix and returns the volume, `builder.py:10155-10220`), lumps the element mass onto the particles, generates the collision surface (`TetMesh.compute_surface_triangles`, then `add_triangle` per face) and the collision edges, and the model ends up with plain arrays. The solver never sees a mesh file, a dict or a Python object; it reads arrays and allocates device data.

`add_nio_body` does the same for a hex body: the collision proxy vertices become particles, the corners become rows of their own table, hex cells become elements with their lattice data, the cell graph of the context window and the exposed faces are built at add time, the collision proxy mesh is embedded into the cells at add time, and everything lands on the model through Newton's custom frequencies. The solver of chapter 2 reads those arrays only.

### 1.2 Old and new

| | Today (`newton_solver.py`, lines of the clone after the docstring edit of 2026-10-21) | New |
|---|---|---|
| Entry | free function `add_hex_body(builder, cell_counts, h, ...)` (`newton_solver.py:87-149`) plus `attach_bodies(model, builder)` after `finalize` (`:152-155`) | method `ModelBuilderNIO.add_nio_body(...)`; `finalize` carries the tables to the model through custom frequencies; no second call |
| Shapes | full box only (`Grid.build`) | any hex lattice body (`HexMesh`: box, voxel shape, lattice with holes); tet bodies later through the same table layout (R6) |
| Particles | the hex corners are the Newton particles (`add_particles`, mass rho h³ lumped, pins by zero inverse mass) | the collision proxy vertices are the Newton particles (mass 0, `ParticleFlags.ACTIVE`, radius `particle_radius`); the hex corners live in their own table `nio:corner` with a particle's mass and flags and their state in `State` custom attributes; the solver updates the proxy from the corners (Anka, 2026-10-21) |
| Pins | one name from `grid.BOX_PINS`, applied as inverse mass 0 (`newton_solver.py:239-240`) | no argument, as `add_soft_mesh`; `pin_corners(body, mask)` sets mass 0 and clears `ParticleFlags.ACTIVE` on the corner rows, the convention of `add_cloth_grid` (`builder.py:10560-10571`) |
| Collision geometry | the exposed hex faces, built inside the solver at every init (`BodyMeshes`, `contact.py:162-190`) | a collision proxy mesh given by the caller and used as given, or `mesh.surface_tri_indices` with duplicated corners when none is given; its vertices are the Newton particles, embedded in the cells at add time |
| Precomputation | `Grid.build` inside the solver per distinct shape (`GridCache`) | in the builder (`HexMesh` and `add_nio_body`) once per body: lattice, exposed faces, cell graph, masses, frame corners, proxy embedding |
| Model data | `model.lido_bodies`, a Python list of `HexBody` records | plain arrays on the model under the frequencies `nio:body`, `nio:corner`, `nio:hex`, `nio:edge`, `nio:face`, `nio:proxy`, `nio:proxy_tri` (section 1.5), read as `model.nio.<table>_<field>` |

### 1.3 Argument list

Names, order and the keyword-only form follow `add_soft_mesh` (`builder.py:11020-11047`); review round 1 (PR #1, 2026-10-21) asked for that.

```
ModelBuilderNIO.add_nio_body(
    *,                                             # keyword only, as add_soft_mesh
    pos:   Vec3,                                   # world position of the mesh frame origin [m]; vertex -> pos + rot (scale x vertex), as add_soft_mesh (builder.py:11185)
    rot:   Quat,                                   # body frame rotation (x, y, z, w)
    scale: float,                                  # uniform scale on the mesh and collision_mesh vertices; h scales with them
    vel:   Vec3,                                   # initial velocity of every corner [m/s]
    mesh:  HexMesh,                                # corners, cells, lattice, h; may carry k_mu, k_lambda, k_damp, density (section 1.4)
    collision_mesh: newton.Mesh | None = None,     # collision proxy, body frame [m]; given = used as given; None = the exposed faces of mesh
    density:  float | None = None,                 # rho [kg/m^3]
    k_mu:     float | np.ndarray | None = None,    # first Lame parameter [Pa], scalar or per cell [C]
    k_lambda: float | np.ndarray | None = None,    # second Lame parameter [Pa], scalar or per cell [C]
    k_damp:   float | np.ndarray | None = None,    # viscous damping [Pa s], scalar or per cell [C]
    particle_radius: float | None = None,          # radius of every proxy particle [m]; None = 0.5 h, today's r
    label: str | None = None,
    custom_attributes: dict | None = None,         # per entity, as add_soft_mesh forwards them
) -> int                                           # body index in the nio:body table
```

Resolution order is the `add_soft_mesh` rule (`builder.py:11100-11103, 11113-11148`): explicit argument, then the `mesh` attribute, then the builder default (`default_tet_density`, `default_tet_k_mu`, `default_tet_k_lambda`, `default_tet_k_damp`, `builder.py:1558-1567`).

Material in Lame form. The solver already works in (mu, lambda): `units.lame` converts E, nu once (`units.py:18-21`) and `material_from_si` normalises every term by mu (`units.py:54-109`). The one place that still reads E is the contact ratio kappa = ke / (E h) of `add_hex_body` (`newton_solver.py:115-116`); E = mu (3 lambda + 2 mu) / (lambda + mu) when chapter 3 keeps kappa. `k_damp` keeps Newton's name and unit, but the law is NIO's metric damping 0.5 eta (C_now - C_prev)^2 per Gauss point (`physics.py:110-111`), not the rate-of-F term of Newton's tetrahedra (`kernels_particle.py:111-112`); the `HexMesh` docstring says so.

One radius. `particle_radius` is the Newton particle radius of every proxy particle (`add_particles`, `builder.py:9806`); there is no second radius and no per-vertex override. `None` is 0.5 h, today's sample radius r (`newton_solver.py:130`), because the builder knows h; `add_soft_mesh` passes `None` through to `add_particle`, which falls back to `default_particle_radius` (`builder.py:9789`); the lattice does not need that.

Contact values are not arguments (Anka, 2026-10-22: keep them as Newton has them). Newton keeps the particle-side contact stiffness, damping, friction gain and friction coefficient on the model, global, as `soft_contact_ke`, `soft_contact_kd`, `soft_contact_kf`, `soft_contact_mu` (`model.py:1134-1140`; set after `finalize`, for example `example_cloth_hanging.py:115`), and mixes them with the shape's own material in the contact kernel (`ke = 0.5 (particle_ke + shape_material_ke[shape])`, `semi_implicit/kernels_contact.py:210`). The NIO solver reads the same model values at step time; a per-shape value comes from the shape, as everywhere in Newton. Today's per-object kappa (`structs.py:55`, drawn per object in `scenes.py:104-124`, read by the token at `contact.py:874`) therefore becomes one value per scene; with a global ke the ratio kappa = ke / (E h) still differs between bodies through E and h, and chapter 3 decides whether the token reads kappa or ke.

No proxy-specific arguments. A given `collision_mesh` is used as given: its vertices are the proxy particles, its triangles the collision triangles, `particle_radius` their radius. Nothing is snapped to the lattice, merged with the hex surface or overridden per vertex (review round 1).

Not arguments: pins (section 1.5: the particle convention, applied after the call), the context window, the mode count, the solver's numerical options and the checkpoint. Those belong to the solver (chapter 2) and to the network config; the body is geometry and material only.

### 1.4 Input types

`HexMesh` is new and written after `TetMesh` (`newton/_src/geometry/types.py:1782-2314`): the same constructor shape, the same material fields, the same helpers, plus the lattice.

```
HexMesh(vertices, hex_indices, *, k_mu=None, k_lambda=None, k_damp=None, density=None, custom_attributes=None)
```

| Member | dtype, shape | `TetMesh` counterpart | Meaning |
|---|---|---|---|
| `vertices` | float32 [P, 3] | `vertices` (`types.py:2004`) | corner rest positions, body frame, metres |
| `hex_indices` | int32 [8 C], flat | `tet_indices` (`:2009`) | eight corner ids per cell, local order 000..111 with z fastest, the order of `Grid.cells` (`grid.py:120`) |
| `hex_count`, `vertex_count` | int | `tet_count`, `vertex_count` (`:2014, 2019`) | |
| `k_mu`, `k_lambda`, `k_damp` | float32 [C] or None | the same (`:2033-2046`) | per cell; a scalar is broadcast by `_broadcast_material` (`:1892`) |
| `density` | float or None | the same (`:2048`) | |
| `surface_quad_indices` | int32 [4 S], flat | none | exposed faces: faces owned by one cell, corners counter-clockwise around the outward normal; `compute_surface_quads` is the hex form of `compute_surface_triangles` (`:1952-1997`, boundary faces by counting face keys) |
| `surface_tri_indices` | int32 [6 S], flat | `surface_tri_indices` (`:2024`) | two triangles per exposed quad: the default collision proxy, reused by the builder as `add_soft_mesh` reuses the tet one (`builder.py:11218-11221`) |
| `exposed_faces`, `surface_quad_cells`, `surface_quad_sides` | bool [C, 6], int32 [S], int32 [S] | none | which faces of every cell are exposed; the cell and the side (0..5) of every exposed face: the rows of `nio:face` (implementation, `experiments/nio/hex_mesh.py`) |
| `h` | float | none | edge length of the cubic cell [m], the solver's length unit, measured from the vertices |
| `corner_lattice` | int32 [P, 3] | none | integer lattice coordinates of every corner; `vertices = origin + h x corner_lattice` |
| `cell_lattice` | int32 [C, 3] | none | lattice coordinates of every cell (its 000 corner) |
| `lattice_shape` | int [3] | none | (nx, ny, nz) of the bounding lattice |
| `custom_attributes` | dict name -> (array, frequency) | the same (`:1875-1889`) | per corner, per cell or per face; the frequency is inferred from the length as `_infer_frequency` does (`:1906`), against `nio:corner`, `nio:hex`, `nio:face`; reserved names as `_RESERVED_ATTR_KEYS` (`:1807`) with `hex_indices` in place of `tet_indices` |

Constructor checks in the `TetMesh` order (`:1853-1863`): index count a multiple of 8, ids in range. Then the lattice check that `TetMesh` has no counterpart for: every cell edge is axis aligned and of one length h; anything else is rejected with a message that says the energy of `hex.py` is written for the unit cube. `origin` is the minimum vertex; `corner_lattice = round((vertices - origin) / h)`.

Static constructors, named as `TetMesh.create_from_file` and `create_from_usd` (`:2117, 2055`): `HexMesh.create_box(cell_counts, h, **material)`; `HexMesh.create_from_voxels(occupancy [nx, ny, nz] bool, h, **material)` (the voxel shapes of `scenes_v5`; the enumeration of `Grid.from_voxels`, `grid.py:239-270`); `HexMesh.create_from_file(filename)` (the hexahedron cells of a VTK or VTU file through meshio, as the tet loader). `save` (`:2230`), `__eq__` and `__hash__` on vertices and indices with a cached hash (`:2303-2311`), so that a solver-side cache can key on the mesh as `GridCache` keys on the shape today.

Lattice and origin. The lattice is an index space, not a shape assumption: a body occupies any subset of the cells of its bounding lattice (nx, ny, nz) (an L-shape, a shape with holes; `Grid.from_voxels` takes an occupancy array of that shape, `grid.py:239-253`). Lattice corner (0, 0, 0) is the minimum corner of the bounding lattice, its world position is `pos`, and it need not belong to the body; it is only the origin of the body's coordinates (`HexBody.origin`, `newton_solver.py:66`; the solver normalises every position as (q - pos) / h). Today's dense bounding-lattice tables (the padded `cell_id` lookup of `grid.cell_graph`, `grid.py:97-100`; the linear `corner_index` of the full lattice, `grid.py:110-112`) are an implementation convenience with memory of the order of the bounding volume, not a requirement; a sorted or hashed neighbour lookup removes them.

Collision proxy: `newton.Mesh(vertices [Vc, 3], indices [3 Tc])` (`types.py:171`), body frame, metres. It is used as given: its vertices become the proxy particles, its triangles the collision triangles, `particle_radius` their radius; it does not need to share vertices with the lattice. When `None`, the builder takes `mesh.surface_tri_indices` and duplicates the corners per face (today's `BodyMeshes`, `contact.py:179-180`).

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
| `origin` | vec3 | world position of lattice corner (0, 0, 0) at rest: pos + rot (scale x `mesh.origin`); equal to `pos` for a mesh whose vertices start at (0, 0, 0) (review round 1 of PR #2) |
| `rot` | quat | the body frame rotation applied at add time |
| `lattice_shape` | vec3i | (nx, ny, nz) of the bounding lattice |
| `world` | int32 | the builder's world context at add time (`ModelBuilder.current_world`, -1 = global), `references = "world"`; chapter 2 reads `model.gravity[world]` through it (amendment of 2026-10-23) |
| `density`, `k_mu`, `k_lambda`, `k_damp` | float32 | body values; the per-cell arrays live in `nio:hex` |
| `free` | bool | no corner with mass 0 (a free body: the centroid completion applies); derived at `finalize` |
| `kron` | bool | box lattice, and the pinned corners form a pattern of `grid.BOX_PINS` (`grid.py:27-29`: none, one lattice face, both faces of one axis): the Kron fast-diagonalisation solve applies (`fusion.py:557-559`); derived at `finalize` |
| `ref_corners` | vec3i | three corner ids (global, into `nio:corner`) that fix the frozen frame R_ref: `grid.reference_corners` from the pinned corners (`grid.py:334`); a free box keeps the `Grid.build` rule (0, 0, 0), (nx, ny, 0), (0, ny, 0) (`grid.py:211-213`); derived at `finalize`, after `pin_corners` (implementation note: the pins are not known at add time) |
| `label` | str | optional name |

Frequency `nio:corner`, one row per hex corner (P rows over all bodies; the corners are not Newton particles, Anka 2026-10-21, but they carry a particle's mass and flags):

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `rest` | vec3 | rest position, body frame, metres (= h x lattice) |
| `lattice` | vec3i | integer lattice coordinates |
| `mass` | float32 | rho h^3 x (cells sharing the corner) / 8 (`Grid.from_voxels`, `grid.py:299`); 0 = kinematic, as a Newton particle with mass 0 (`add_soft_grid` fix_*, `builder.py:10932-10942`) |
| `inv_mass` | float32 | 1 / mass, 0 for a pinned corner: the solver's kinematic test, the test VBD applies to particles (`particle_vbd_kernels.py:1424`) |
| `flags` | uint32 | `ParticleFlags` bits (`flags.py:8-16`); a pinned corner has `ACTIVE` cleared and mass 0, the `add_cloth_grid` convention (`builder.py:10560-10571`) |
| `body` | int32 | body index |
| `q`, `qd` (STATE) | vec3, vec3 | the corner positions and velocities, custom attributes with `assignment = Model.AttributeAssignment.STATE` (`model.py:161`): they travel in `state_in` / `state_out` like `particle_q` / `particle_qd`; `finalize` seeds them with pos + rot(rest) and `vel` |

Pinning reuses the particle convention instead of a `pins` argument (review round 1). `add_soft_mesh` has no pin argument; the grid helpers expose `fix_left` and friends and implement them as mass 0 (`add_soft_grid`, `builder.py:10932-10942`) or as mass 0 plus `ACTIVE` cleared (`add_cloth_grid`, `builder.py:10560-10571`); the solvers test the flag and the inverse mass (`particle_vbd_kernels.py:1424`, `xpbd/kernels.py:73`). `ModelBuilderNIO.pin_corners(body, mask)` applies that convention to the corner rows: mass and inverse mass 0, `ACTIVE` cleared. The caller builds the mask from `mesh.corner_lattice` (a lattice face is one comparison); the six names of `grid.BOX_PINS` become a helper in the test scenes, not builder API. A pinned corner's position and velocity are prescribed by the incoming state, as today (`newton_solver.py:239-240` tests the same thing through `particle_inv_mass`); no target motion at add time (Anka, 2026-10-22: pinning stays as is).

Frequency `nio:hex`, one row per cell (C rows over all bodies):

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `corners` | int32 [8] (stored as 8 int32 attributes or one `wp.types.vector(8, int32)`) | global ids into `nio:corner`, local order 000..111 z fastest |
| `body` | int32 | body index |
| `lattice` | vec3i | lattice coordinates of the cell |
| `exposed` | int32 bit mask of 6 | which of the six faces are exposed (neighbour voxel absent) |
| `k_mu`, `k_lambda`, `k_damp` | float32 | per-cell material, the `TetMesh` pattern: equal to the body values unless given per cell |

Frequency `nio:edge`, one row per directed cell-graph edge (E rows), the context window (`grid.NEIGHBOURHOODS`, built by `grid.cell_graph`, `grid.py:88-107`), sorted by destination within a body, self edge included:

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `src`, `dst` | int32 | global cell ids |
| `rest` | vec3 | rest centre offset src - dst in cells |

The CSR offsets `[C+1]` are derived at solver init from `dst` (sorted), not stored. These are not Newton's bending edges (`add_edge`, `builder.py:10222`); they have their own frequency on purpose.

Frequency `nio:face`, one row per exposed face (S rows; today's `FaceSamples`, `structs.py:27-32`; the rows come from `mesh.surface_quad_indices`):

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
| `weights` | float32 [8] | trilinear weights of the vertex in that cell at rest; position = sum_k weights_k x corner_k; a vertex outside every cell is rejected by the builder (Anka, 2026-10-22), so no offset column is needed |
| `normal_rest` | vec3 | area-weighted vertex normal at rest, body frame |
| `body` | int32 | body index |
| `tri` (on `nio:proxy_tri`) | int32 [3] | proxy vertex ids |

No per-vertex radius or stiffness (review round 1): the radius is the particle's `model.particle_radius`, the contact values are the model's `soft_contact_*` (global, as in Newton).

Newton particles are the proxy vertices only, added with `add_particles(pos, vel, mass = 0, radius = particle_radius, flags = ParticleFlags.ACTIVE)` (`builder.py:9806`; `ACTIVE` is the default flag of `add_particle`, `builder.py:9766`). Inverse mass 0 keeps the other solvers from moving them (VBD skips a particle with inverse mass 0, `particle_vbd_kernels.py:1424`); `ACTIVE` keeps them in the collision pipeline (`create_soft_contacts` skips inactive particles, `geometry/kernels.py:1139`; `collide.py:982-987`). `ParticleFlags.PROXY` (`flags.py:16`) marks coupled-solver proxies, but it is view-local and experimental (`model_view.py:614-633`), so it is not used. One particle-frequency attribute, `nio:particle_body` int32, says which body a proxy particle belongs to (-1 for particles that are not NIO).

Decided (Anka, 2026-10-21): the proxy vertices are the Newton particles, the corners are not; the solver writes the proxy from the corners (F1 in section 1.7 is closed).

### 1.6 Pseudo code

```
class ModelBuilderNIO(newton.ModelBuilder)

__init__()
  -> newton.ModelBuilder.__init__
  -> add_custom_frequency, add_custom_attribute      # declare the nio:* tables of 1.5, once

add_nio_body(*, pos, rot, scale, vel, mesh, collision_mesh=None, density, k_mu, k_lambda, k_damp,
             particle_radius, label, custom_attributes) -> body index
  -> _resolve_material                               # argument > mesh attribute > default_tet_*, the add_soft_mesh rule
  # corners: NIO table, not particles
  -> _lumped_corner_mass                             # rho h^3 x (cells sharing the corner) / 8
  -> add_custom_values_batch                         # nio:corner: rest, lattice, mass, inv_mass, flags = ACTIVE, body
  # cells
  -> grid.cell_graph                                 # context-window edges, CSR by dst; window = builder.nio_context_window (F3)
  -> add_custom_values_batch                         # nio:hex (k_mu, k_lambda, k_damp per cell), nio:edge, nio:face (from mesh.surface_quad_indices)
  # proxy = the Newton particles
  -> _proxy_from_surface    (only if collision_mesh is None)   # mesh.surface_tri_indices, corners duplicated per face
  -> _embed_proxy                                    # per proxy vertex: containing cell + trilinear weights; outside every cell = ValueError
  -> add_particles                                   # mass 0, radius = particle_radius, flags = ACTIVE
  -> add_triangles                                   # collision geometry only, zero stiffness
  -> add_custom_values_batch                         # nio:proxy, nio:proxy_tri
  # body
  -> add_custom_values                               # nio:body row: ranges, h, origin, material, ref_corners

pin_corners(body, mask)                              # the add_cloth_grid convention (builder.py:10560-10571)
  -> nio:corner mass, inv_mass = 0; flags &= ~ParticleFlags.ACTIVE    # mask built by the caller from mesh.corner_lattice

finalize(device)
  -> newton.ModelBuilder.finalize                    # tables -> Warp arrays; corner_q / corner_qd seeded from rest, vel
  -> _body_flags                                     # free = no pinned corner; kron = box lattice and a grid.BOX_PINS pattern; ref_corners = grid.reference_corners (needs the pins, so here)
  -> _check_nio_tables                               # ranges contiguous, proxies reference valid cells and corners

class SolverNIO(newton.SolverBase)                   # chapter 2 (its pseudo code is section 2.6)
```

Names without a prefix are methods of the class above them; `grid.cell_graph` and `grid.reference_corners` exist today (`grid.py:88, 334`), everything else is new.

### 1.7 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| F1 proxy visibility | closed | decided by Anka on 2026-10-21: the proxy vertices are the Newton particles (kinematic, plus `add_triangles`); the hex corners are not particles; the solver updates the proxy from the corners | none |
| F2 default proxy | closed | decided 2026-10-21: a given mesh is used as given; without one the builder generates the proxy from the cell-mesh surface with duplicated corners, for compatibility | none |
| F3 context window | builder stores the widest window, the solver selects | or the builder stores one window given at add time | implementation choice; the benchmark result (depth helps, ring2 does not) favours storing "ring1" and "ring2" both and letting the solver pick. Implemented for now as one window per builder, `ModelBuilderNIO.nio_context_window` (default "ring1"), not an `add_nio_body` argument |
| F4 material granularity | closed | review round 1 (`HexMesh` after `TetMesh`): stored per cell as `TetMesh` stores `k_mu`, `k_lambda`, `k_damp` per element; a scalar argument is broadcast | a graded body in training stays an arm; it is no longer a storage question |
| F5 mass lumping | cells sharing the corner / 8 (`Grid.from_voxels`) or exact volume shares | identical on a cubic lattice; differs only for a future non-cubic element | none |
| F6 proxy embedding | trilinear in the containing cell; a vertex outside every cell is rejected (Anka, 2026-10-22) | or projection onto the nearest exposed face with barycentric weights (the embedding `contact_kernel.py` uses for partner faces today) | chapter 3 decides what the proxy must follow: the volume (trilinear) or the surface (face weights) |

### 1.8 Open questions for Anka

None open. Closed in review round 1 (2026-10-21 and 2026-10-22): per-vertex radius and stiffness (one `particle_radius`; contact values global on the model, as in Newton); per-cell material (F4); a proxy vertex outside the hex volume is rejected by the builder; a pinned corner stays prescribed by the incoming state, no target motion at add time; the proxy exists for collision detection only and `SolverNIO.update_collision_proxy()` refreshes it before detection, the solver's job.

## Chapter 2: `SolverNIO` and the `NIOOptimizer` protocol

### 2.1 Intent

Newton's `SolverVBD` is the model (`solver_vbd.py:2361-2438`): `step(state_in, state_out, control, contacts, dt)` runs three phases, initialize, iterate, finalize (`:2371-2374`). Initialize copies the step-start positions into `particle_q_prev` and writes the inertial prediction into `inertia` (`_initialize_particles`, `:3014-3052`, kernel `forward_step`, `particle_vbd_kernels.py:1408-1437`: `inertia = q + (qd + (g + f / m) dt) dt`, a kinematic particle keeps `inertia = q`, `:1424`). The iterate phase runs `iterations` times `_solve_particle_iteration` (`:2425-2435`, `:3564`), which changes `state_out.particle_q` in place. Finalize sets `qd = (q - q_prev) / dt` (`_finalize_particles`, `:4233-4245`, kernel `update_velocity`, `particle_vbd_kernels.py:1529-1531`). Detection runs at fixed points of the step (`_pre_initialization_detection`, `:4371`). The solver carries buffers between steps, not physical state; the physical state is the `State`. Everything is flat: one row per particle, no per-body loop anywhere in the step.

`SolverNIO` does the same for the hex corners of chapter 1, with one difference: the iteration is not a kernel of the solver. It is `NIOOptimizer.iterate`, a black box that maps the solver's physical view of the step to one displacement of the corners (Anka, 2026-10-23: "decouple the solver framework from the neural optimizer"; "要尽可能抽象, 谁说就一定要是 local-global"). The solver owns the physical state, the physical objective (energy and forces), the validity guard of an iteration, the contacts (a placeholder until chapter 3), and the Newton interface; it is flat like Newton, with no per-body loop (Anka, review round 2: "newton 的一切都是 flatten 的"). How a displacement is truncated against penetration (DAT) is not decided and not in this chapter (Anka, review round 2). It knows no modes, frames, fusion or graph; those belong to one optimizer family and stay out of this chapter. Every quantity that crosses the boundary is SI (Anka, 2026-10-23: "SI 可以, solver 内部是自己的事情").

### 2.2 Old and new

| | Today (`experiments/lido`, clone at bb613eab3) | New |
|---|---|---|
| Entry | `SolverLIDO.step` wraps `Step.prepare`, K x (`Step.query`, `Step.commit`), `Step.advance` (`newton_solver.py:334-384`); 24 driver files call `Step` directly (R6) | `SolverNIO.step`, the only public method; the Trainer and the scripts call the internal phases of 2.6 in the package (R6, R1) |
| Iteration | `Step.query` (`step.py:239-359`): modes, frames, projected gradient, features, network, mode increment, centroid target, fusion, energy of the candidate, all in one method | `_solve_corner_iteration`: forces at the current iterate first (as `_solve_particle_iteration` starts from the current positions, `solver_vbd.py:3564`), then `optimizer.iterate(data, clear_history)` returns the displacement; the solver zeroes the rows that are not finite, applies it and hands the applied displacement to `optimizer.commit`; K force passes per step, none after the last iteration |
| Word | "query" | "iteration" (hard rule, Anka 2026-10-23); `iterations` is the constructor argument, as `SolverVBD` (`solver_vbd.py:311`) |
| Units | cells, dt = 1, energies in mu_norm h^3 (`structs.py:36-60`), conversion at the Newton boundary (`newton_solver.py:354-355, 379-380`) | SI everywhere the optimizer can see: m, m/s, J, N, s; any internal scaling is private to the objective kernels |
| Physical state | the batch tensors `X`, `V`, `X_prev`, `x`, `E`, `gX` (`batch.py:61-110`), kept between steps and re-initialised when `state_in` differs from the last write (`newton_solver.py:356, 386-390`) | `state.nio.corner_q` / `corner_qd` (chapter 1); the iterate is `state_out.nio.corner_q`; the solver keeps step buffers only (`corner_q_prev`, `inertia`, `energy`, `corner_forces`), nothing between steps |
| Optimizer state | the history `hist_grad`, `hist_update`, `hist_valid` on the batch (`batch.py:100-102`), updated by `Step.commit` (`step.py:545-547`), cleared by the runner at a scene change (`runner.py:652-654`) | inside the `NIOOptimizer`; `initialize` marks a new step and keeps it, `commit` updates it, `reset` clears it |
| Training | `train.py:344-374` calls `Step.query`, the loss, `Step.commit`; the candidate noise lives in `Step.prepare` (`step.py:601-620`, R1); the energy of every iteration is computed for the loss (`step.py:330`) | the Trainer calls `_initialize_corners`, writes `state_out.nio.corner_q`, then `_solve_corner_iteration(..., clear_history)` with autograd on and `_evaluate_energy` for its loss; the solver computes no energy on its own and carries no training code |
| Acceptance | `Step.commit` keeps the previous candidate of a body whose energy after the iteration is not finite (`step.py:540-548`) | a corner whose displacement has a non-finite component gets a zero row in `_solve_corner_iteration`, flat, no body granularity; no `accepted` flag, no energy (Anka, review rounds 1 and 2) |
| Optimizer creation | every driver loads the network and builds `Step` itself (`rollout.load_network`, `rollout.py:112-150`; `newton_solver.py:217-222`) | `SolverNIO.__init__` creates the optimizer by its registered name from `optimizer_options` (Anka, review round 1) |
| External force | none | `state_in.particle_f` on the proxy particles, carried to the corners by the transpose of the embedding weights (Anka, 2026-10-23) |
| CUDA graph | the solver records one iteration with `torch.cuda.CUDAGraph` and replays it (`capture.py:86-130`, `newton_solver.py:365-371`) | the caller captures `step` with `wp.ScopedCapture`, as for every Newton solver; the solver owns no capture (R7) |
| Contacts | `contact.detect` in `prepare` (`step.py:595`), its own detection and energy | one placeholder named after `SolverVBD`, `_pre_initialization_detection`; chapter 3 fills it. No truncation in this chapter: how to truncate is undecided (Anka, review round 2) |

### 2.3 Argument list

Names and order follow `SolverBase.__init__` and `SolverVBD.__init__` (`solver.py:239-246`, `solver_vbd.py:306-311`). The optimizer is named, not passed (Anka, PR #3 review round 1, 2026-10-23: its construction may be complex and solver dependent, so the solver chooses and creates it).

```
SolverNIO(newton.SolverBase)
SolverNIO.__init__(
    model: newton.Model,                       # finalised by ModelBuilderNIO; the nio:* tables of 1.5
    *,
    optimizer: str,                            # registered name of an NIOOptimizer subclass (NIOOptimizer.register); the solver creates it
    optimizer_options: dict | None = None,     # keyword arguments of that subclass's constructor (checkpoint, network options, ...)
    iterations: int = 8,                       # iterations per physical step, the SolverVBD name
)
SolverNIO.step(state_in, state_out, control, contacts, dt)      # the SolverBase signature (solver.py:571-586); the only public method
```

Not arguments (Anka, 2026-10-23): a checkpoint, a config, a network option, `translation`, `compile_network` (they travel inside `optimizer_options` and never appear in the solver's signature); `static_points`, `ground` (chapter 3, through `contacts` and the shapes of the model); `capture` (R7: the caller captures); `deterministic` ("dont care about determinism"); `device` (the model's device, as every Newton solver).

`control` is unused in this chapter. `contacts` is stored for the step and handed to the optimizer unchanged; nothing reads it until chapter 3.

### 2.4 Input types

`NIOOptimizer` is new. Its host counterpart is the iteration kernel of `SolverVBD` (`_solve_particle_iteration`, `solver_vbd.py:3564`), replaced by a Python object because the iteration is learned. It is an `nn.Module` so that its parameters train, save and load as every torch module does. Subclasses register under a name; the solver creates the named one (Anka, review round 1).

```
class NIOOptimizer(torch.nn.Module)
    registry: dict[str, type]                          # name -> subclass, filled by the class decorator NIOOptimizer.register(name)
    create(name, solver, **options) -> NIOOptimizer    # class method: registry[name](solver, **options); SolverNIO.__init__ calls it
    __init__(self, solver, **options)                  # reads solver.model (the nio:* tables), the solver's buffers and its own options; builds its caches
    initialize(self, data: NIOStateData)               # a new physical step starts; its own step constants; the history is kept
    iterate(self, data: NIOStateData, clear_history: bool) -> Tensor   # abstract: the displacement of one iteration [N, 3], metres, 0 on pinned rows;
                                                       # clear_history = the stored history (gradients, updates) belongs to another candidate or objective: drop it first
    commit(self, displacement: Tensor)                 # the displacement the solver applied: 0 in the rows that were not finite
    reset(self, world_mask)                            # clear own state for the selected worlds; called by SolverNIO.reset
```

Only `iterate` is abstract; the other hooks default to no-ops, so a stateless optimizer implements one method and ignores `clear_history`. `initialize` marks the new step and lets the optimizer build its own step constants; `clear_history` is the per-iteration signal about its memory: `step` passes True for the first iteration of a step and False after (Anka, 2026-10-23, chat: the history of the previous step belongs to another objective), the Trainer passes what it wants (True after it perturbed the candidate). Today's code never clears the history inside a scene (`runner.py:652-654` clears it only at a scene change), so an optimizer that reproduces the trained v8 behaviour ignores the flag. What an optimizer may depend on at construction is the solver (hence the model and the buffers of 2.5); what it may depend on per iteration is exactly `NIOStateData`. It must be capturable (static shapes, no host synchronisation), because `step` is (R7).

`NIOStateData` is new (name: Anka, review round 1): the solver's physical view of one step, built once per step by `_initialize_corners`, every field a torch view of solver or `State` memory. Under autograd (a Trainer) `corner_q` and `corner_forces` are snapshots of the iteration's start instead of the live views, so a graph that saved them survives the in-place update of the iterate (review round 1 of PR #4).

| Member | dtype, shape | `SolverVBD` counterpart | Meaning |
|---|---|---|---|
| `dt` | float | `dt` of `step` | time step [s] |
| `corner_q_prev` | float32 [N, 3] | `particle_q_prev` (`solver_vbd.py:942`) | corner positions at step start, `state_in.nio.corner_q` [m] |
| `corner_qd_prev` | float32 [N, 3] | `state_in.particle_qd` | corner velocities at step start [m/s] |
| `inertia` | float32 [N, 3] | `inertia` (`:945`) | inertial prediction y = q + (qd + (g + f / m) dt) dt; pinned rows y = q [m] |
| `corner_q` | float32 [N, 3] | `state_out.particle_q` | the iterate: a view of `state_out.nio.corner_q`, changed in place by every iteration [m] |
| `corner_forces` | float32 [N, 3] | `particle_forces` (`:1007`) | f = -grad of the physical objective at `corner_q`, evaluated at the start of every iteration [N]; 0 on pinned rows |
| `contacts` | `newton.Contacts` or None | `contacts` of `step` | placeholder, chapter 3 |

No energy in the data (Anka, review round 1: the energy value is computation that the solving process does not use; today it feeds only the loss and `Step`'s own bookkeeping, `step.py:328-345, 543`, never the network). `_evaluate_energy` computes it on demand, flat per cell and per corner (2.5). The sign is Newton's: forces, not gradients. Today's `gX` is +grad (`physics.py:150-170`); the optimizer family that consumes it flips the sign itself.

`_solve_corner_iteration` returns the applied displacement [N, 3], with the autograd graph when grad is enabled; there is no result record (review round 1 removed `IterationResult`: `accepted` is replaced by zero rows of the displacement, the energies by `_evaluate_energy`).

### 2.5 Data structures on the solver

Buffers of `_init_corner_system`, allocated once per solver on the model's device, sized by the chapter 1 tables (N corners, B bodies):

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `corner_q_prev`, `corner_qd_prev` | vec3 [N], vec3 [N] | copies of `state_in.nio.corner_q`, `corner_qd` at `_initialize_corners` |
| `inertia` | vec3 [N] | the inertial prediction of this step (`forward_step` rule, `particle_vbd_kernels.py:1408-1437`, with g = `model.gravity[world]` and f from `particle_f`) |
| `corner_f` | vec3 [N] | the external force gathered from `state_in.particle_f` through `nio:proxy_weights`: f_corner_k += w_k f_particle for the eight corners of the proxy vertex's cell |
| `corner_forces` | vec3 [N] | -grad of the physical objective at the current iterate; pinned rows 0 |
| `pinned` | bool [N] | `model.nio.corner_inv_mass == 0` (chapter 1: mass 0 and `ACTIVE` cleared), the kinematic test of `forward_step` (`:1424`) |

No energy buffer and no `rejected` counter (review round 1: both were computation the solving process does not use; see 2.8 for the counter).

State attributes read and written, all from chapter 1 (`Model.AttributeAssignment.STATE`, `model.py:161`): `state_in.nio.corner_q`, `corner_qd` (read), `state_out.nio.corner_q` (the iterate, written in place during the step), `state_out.nio.corner_qd` (written by `_finalize_corners`), `state_in.particle_f` (read, `state.py:125`). Pinned rows of `state_out` take the values of `state_in` (chapter 1, decision 13). Between steps the solver keeps nothing physical: a user who writes `state.nio.corner_q` between two steps is obeyed without any "did it change" test (today's `_matches_written`, `newton_solver.py:386-390`, goes).

Physical objective, SI, one Warp kernel with two entry points: `_evaluate_forces(positions)` fills `corner_forces` (at the start of every iteration, K passes per step, none after the last iteration: a pass after the displacement would go stale with any later change of the iterate, Anka 2026-10-23), `_evaluate_energy(positions) -> (cell_energy [C], corner_energy [N])` returns the elastic plus damping energy per cell and the inertia energy per corner on demand only (the Trainer's loss, diagnostics; `step` never calls it; a per-body or per-scene sum is one segment reduction with `model.nio.hex_body` / `corner_body` on the caller's side, as Newton keeps everything flat), through the torch autograd bridge of today's `ElasticDamping(torch.autograd.Function)` (`energy_kernel.py:224-270`) so that a loss differentiates through the displacement; the torch path of `physics.py:101-135` stays the test reference. With the lumped corner masses m_i of `nio:corner_mass` and the per-cell material of `nio:hex`:

| Term | Form | Today (normalised) |
|---|---|---|
| inertia | sum_i m_i / (2 dt^2) \|x_i - y_i\|^2, pinned rows excluded | `physics.inertia` (`physics.py:115-120`) |
| elastic | sum_c h^3 sum_q w_q Psi(F_cq; mu_c, lambda_c), stable Neo-Hookean of `physics.stable_neo_hookean` (`:78-84`) at the 8 Gauss points of `HexConstants` (`hex.py:120`) | `physics.elastic_damping` (`:101-108`) |
| damping | sum_c (eta_c h^3 / 2 dt) sum_q w_q \|C(F_cq) - C(F_cq at corner_q_prev)\|^2, C = F^T F, NIO's metric damping (chapter 1, 1.3) | `physics.elastic_damping` (`:109-111`); the anchor C_prev is a step constant (`step.py:566`) |
| contact | 0 | `contact.contact_energy` (`contact.py:712`); chapter 3 |

`corner_forces` is minus the gradient of the sum with pinned rows zeroed, as `energy_and_grad` does today (`physics.py:150-170`). The Gauss weights, the shape-function gradients divided by h, and the mapping from `nio:hex_corners` to the eight local corners come from `HexConstants` and the chapter 1 corner order.

Gravity per body: `model.gravity[world]` needs the body's world. Chapter 1 amendment: `nio:body` gets a column `world` int32 with `references = "world"` (`builder.py:1179`), filled from `ModelBuilder.current_world` (`:1934`) in `add_nio_body`.

Validity guard (Anka, review rounds 1 and 2: no `accepted` flag, no body granularity): a corner with a non-finite component in its displacement gets a zero row (`isfinite(d).all(dim=1)`) and keeps its position; the forces of the next iteration are evaluated there again. One masked write over the rows, no host synchronisation, no per-body reduction (today's rule rejects the whole object, `step.py:540`; Newton has no object granularity, so the guard is flat). The stable Neo-Hookean energy is a polynomial in F and finite at J = 0 (`physics.py:67-84`), so with finite positions the forces stay finite short of overflow, and the guard catches overflow and NaN only; the energy-decrease check of `proposal_check.check_proposal` (`proposal_check.py:156`) is decision R4-A6 and is not in this chapter.

### 2.6 Pseudo code

Real names as they will exist; control flow written out (review round 1); `->` marks a call.

```
class SolverNIO(newton.SolverBase)

__init__(model, *, optimizer, optimizer_options=None, iterations=8)
  -> newton.SolverBase.__init__
  -> _init_corner_system                                # buffers of 2.5; torch views of the model.nio tables; objective constants
  self.optimizer = -> NIOOptimizer.create(optimizer, self, **optimizer_options)   # by name, from the registry

step(state_in, state_out, control, contacts, dt)             # the only public method; capturable by the caller (R7); inference only: runs under
                                                             # torch.no_grad, a Trainer builds its graph from the phases (Anka, 2026-10-26, chat)
  -> _pre_initialization_detection(state_in, dt)             # update_collision_proxy; detection = placeholder (chapter 3)
  -> _initialize_corners(state_in, state_out, contacts, dt)
  for k in range(iterations):
    -> _solve_corner_iteration(state_in, state_out, contacts, dt, clear_history = (k == 0))
  -> _finalize_corners(state_out, dt)

_initialize_corners(state_in, state_out, contacts, dt)
  corner_q_prev, corner_qd_prev = state_in.nio.corner_q, state_in.nio.corner_qd
  corner_f = proxy_weights^T . state_in.particle_f           # external force on the corners
  inertia = corner_q_prev + (corner_qd_prev + (g + corner_f / m) dt) dt;   pinned rows: inertia = corner_q_prev
  state_out.nio.corner_q = inertia                           # the iterate
  data = NIOStateData(dt, corner_q_prev, corner_qd_prev, inertia, corner_q, corner_forces, contacts)
  -> optimizer.initialize(data)                              # new step: the optimizer's own step constants

_solve_corner_iteration(state_in, state_out, contacts, dt, clear_history) -> displacement
  corner_forces = -> _evaluate_forces(corner_q)              # the optimizer's input: the forces at the current iterate
  d = -> optimizer.iterate(data, clear_history)              # [N, 3], 0 on pinned rows
  finite = isfinite(d).all(dim=1);  d[~finite] = 0          # validity guard per corner (a row = one corner's 3 components); no host sync
  corner_q = corner_q + d                                    # stored detached; the graph stays on the returned d
  -> optimizer.commit(d)                                     # the displacement that was applied
  return d

_evaluate_forces(positions)   -> objective.forces            # one Warp pass: inertia + elastic + damping (+ contact = 0)
  # called once per iteration, at its start, at the current iterate: that is the only place the forces are consumed
  # not called after the displacement (the next iteration evaluates wherever the iterate is by then), not in
  # _initialize_corners (same reason), not in _finalize_corners (velocities need positions only), never by _evaluate_energy
_evaluate_energy(positions)   -> objective.energy            # (cell_energy [C], corner_energy [N]); on demand only: Trainer loss,
                                                             # diagnostics; autograd bridge; step never calls it

_finalize_corners(state_out, dt)
  state_out.nio.corner_qd = (corner_q - corner_q_prev) / dt;   pinned rows of q and qd = state_in

reset(state, world_mask, flags)   -> newton.SolverBase.reset; -> optimizer.reset(world_mask)
notify_model_changed(flags)       # refresh the gravity and material views
```

Names without a prefix are methods of `SolverNIO`; `update_collision_proxy` is chapter 1; `newton.SolverBase.__init__`, `reset`, `notify_model_changed` exist today (`solver.py:239, 538, 588`), the VBD names they mirror are cited in 2.1; everything else is new.

The Trainer, for the record of what the design must allow (not part of this chapter): `_initialize_corners`; write `state_out.nio.corner_q` (the perturbed start); per iteration `x0 = corner_q.clone()`, `E0 = _evaluate_energy(x0)` without grad, `d = _solve_corner_iteration(..., clear_history)` with grad (True after the perturbation, its own choice after), `E1 = _evaluate_energy(x0 + d)` with grad, loss from E0 and E1, backward, optimizer step; `_finalize_corners`.

### 2.7 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| F7 capture | closed | Anka, 2026-10-23: `step` is capturable by the caller with `wp.ScopedCapture`; a design that cannot be captured is a design error, so the optimizer's capturability is its own responsibility; no solver-owned `torch.cuda.CUDAGraph` | none |
| F8 objective kernel scaling | internal | the Warp pass evaluates in SI, or scales internally for float32 and converts the result; invisible at the interface (Anka: "solver 内部是自己的事情") | none; decided by a precision probe at implementation |
| F9 gradient assembly | closed | Anka, 2026-10-23: no `deterministic` option; atomic scatter | none |
| F10 force pass location | closed | first `_prepare_iteration(evaluate)` (Anka, 2026-10-23, chat); superseded the same day after round 1: the forces are evaluated at the start of every iteration, unconditionally, and `_prepare_iteration` is gone; the only per-iteration flag is `clear_history` on `optimizer.iterate` (True for the first iteration of a step) | none |
| F11 acceptance signal | closed | Anka, 2026-10-23 (PR #3 round 1): no `accepted` flag and no energy in the loop; a body whose iteration is not finite gets displacement 0, `optimizer.commit` receives the applied displacement | none |

### 2.8 Open questions for Anka

None open. Anka closed the review on 2026-10-23 ("大概就这样了, 你写吧"); the two questions left were decided by Fable's judgment and can be overruled in the implementation PR: (1) no counter of zeroed displacement rows in the solver (the Trainer counts from the returned displacement if it wants to); (2) gravity per body through the chapter 1 amendment `nio:body_world` (a column of `nio:body`, `references = "world"`), not through the proxy particles' `particle_world`.

Closed in review round 2 (2026-10-23): no truncation in this chapter; the validity guard and the energies are flat (per row, per cell), no per-body loop. Closed in review round 1 (2026-10-23): the result record (`IterationResult`) is gone, `_solve_corner_iteration` returns the applied displacement and the Trainer computes its energies with `_evaluate_energy`; `StepData` is `NIOStateData`; the optimizer is created by name inside the solver; the pseudo code shows the control flow.

Closed in chat (2026-10-26): `step` is inference only (`torch.no_grad`); the training gradient dL/dtheta is the Trainer's, built from the phases of 2.6 (`decisions.md`, decision 39).
