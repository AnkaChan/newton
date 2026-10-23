# NIO refactor

- Purpose: the design document of the NIO refactor. One chapter per component, written before the code. Each chapter gives the intent, the old and the new shape, the argument list, the data structures with dtype, shape and the meaning of every dimension, and the pseudo code. The pseudo code is what we iterate on.
- Inputs: the design digest (`inputs/design_digest.md`), the switch inventory (`inputs/switch_inventory.md`), the hard-bounds audit (`inputs/hard_bounds.md`) and the requirements with the decision log R1 to R6 (`decisions.md`). Code references point at the clone `learned-instrinic-solver` at bb613eab3 and at Newton `newton/_src/sim/builder.py` of the same checkout.
- Pseudo code convention: a call tree of function names. Names that exist today are written as they are (`newton.ModelBuilder.add_particles`, `grid.cell_graph`). Names that do not exist yet carry `(new)` the first time. Comments stand on their own lines. Forks are written as switches and get an ablation entry.
- Status: chapter 1 drafted 2026-10-21, agreed 2026-10-22 (PR #1, two review rounds), implemented in `experiments/nio/` (PR #2: `hex_mesh.py`, `builder.py`, `_legacy.py`, `tests/`); the tables are exposed as `model.nio.<table>_<field>` and the corner state as `state.nio.corner_q` / `corner_qd`.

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

class SolverNIO(newton.SolverBase)                   # chapter 2; shown only where it touches the tables

step(state_in, state_out, control, contacts, dt)
  -> read  state_in.nio_corner_q, nio_corner_qd      # corners with inv_mass 0: these are the prescribed values
  -> update_collision_proxy                          # particle_q / qd [proxy] = weights . corner q / qd; before detection only (Anka, 2026-10-22)
  -> prepare, K iterations, advance                  # chapter 2
  -> write state_out.nio_corner_q, nio_corner_qd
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
