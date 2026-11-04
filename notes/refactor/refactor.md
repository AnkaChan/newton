# NIO refactor

- Purpose: the design document of the NIO refactor. One chapter per component, written before the code. Each chapter gives the intent, the old and the new shape, the argument list, the data structures with dtype, shape and the meaning of every dimension, and the pseudo code. The pseudo code is what we iterate on.
- Inputs: the design digest (`inputs/design_digest.md`), the switch inventory (`inputs/switch_inventory.md`), the hard-bounds audit (`inputs/hard_bounds.md`) and the requirements with the decision log R1 to R6 (`decisions.md`). Code references point at the clone `learned-instrinic-solver` at bb613eab3 and at Newton `newton/_src/sim/builder.py` of the same checkout. Chapter 3 also cites the legacy training code of that clone (`experiments/lido/train.py`, `runner.py`, `jobs.py`, `step.py`, `augment.py`, `validation.py`, `units.py`, `report.py`, `config.py`) and `experiments/nio/` at the PR #4 head (0566b80e9). Chapter 4 also cites the legacy scene generator of that clone (`experiments/lido/scenes_v5.py`, `pinning.py`, `shapes.py`, `scenes.py`, `grid.py`) and Newton's multi-world builder API (`newton/_src/sim/builder.py`, `sim/collide.py`, `geometry/types.py`). Chapter 5 also cites the legacy network and iteration code of that clone (`experiments/lido/network.py`, `csr_attention.py`, `features.py`, `frames.py`, `fusion.py`, `multigrid.py`, `global_translation.py`, `hex.py`, `physics.py`, `batch.py`, `capture.py`, `rollout.py`, `docs/TODO.md`, `configs/`) and `experiments/nio/` at the PR #9 head (5e35dc883).
- Pseudo code convention: a call tree of function names. Names that exist today are written as they are (`newton.ModelBuilder.add_particles`, `grid.cell_graph`). Names that do not exist yet carry `(new)` the first time. Comments stand on their own lines. Forks are written as switches and get an ablation entry. From chapter 2 on, the control flow (for, if, else) is written out with indentation, one statement per line, so the logic of a step is visible (Anka, PR #3 review round 1, 2026-10-23).
- Status: chapter 1 drafted 2026-10-21, agreed 2026-10-22 (PR #1, two review rounds), implemented in `experiments/nio/` (PR #2: `hex_mesh.py`, `builder.py`, `_legacy.py`, `tests/`); the tables are exposed as `model.nio.<table>_<field>` and the corner state as `state.nio.corner_q` / `corner_qd`. Chapter 2 drafted 2026-10-23 from the design discussion of the same day (Anka, chat), agreed 2026-10-23 (PR #3, two review rounds plus chat), implemented in `experiments/nio/` (PR #4: `solver.py`, `optimizer.py`, `objective.py`, tests); no optimizer implementation yet. Chapter 3 (the Trainer) drafted 2026-11-02 from the design chat of 2026-10-26 to 2026-11-02 (grill, Anka and Fable); PR #7; its five open questions were closed in chat on 2026-11-02 and 2026-11-03. Chapter 4 (the scene source `SceneSourceV5`) drafted 2026-11-02 (Anka, chat: "now create the scene generator's design"); PR #8; its forks and open questions were closed in chat the same day. Chapter 5 (the volumetric optimizer `VolumetricNIO`: today's network as an `NIOOptimizer`) drafted 2026-11-03 from the design chat of the same day (grill, Anka and Fable, eight questions, all closed in chat; the three open questions of 5.9 closed in chat the same day, decisions 74 to 76); PR #10. Contacts are chapter 6. Chapters 3 and 4 implemented 2026-11-03 in `experiments/nio/` (review round 1 of PR #9, Astra, 2026-11-04, ten comments applied: `decisions.md`; PR #9: `fields.py`, `jobs.py`, `scenes.py`, `trainer.py`, `report.py`, `NIOOptimizer.bind`, tests), with the deviations I1 to I7 recorded in `decisions.md`. Chapter 5 implemented 2026-11-04 in `experiments/nio/` (PR #11: `volumetric.py`, `network.py`, `csr_attention.py`, `features.py`, `frames.py`, `global_translation.py`, `hex.py`, `fusion.py`, `legacy_checkpoint.py`, `_streams.py`, the chapter 1 and 2 amendments, tests), with the deviations recorded as decisions 83 to 85 in `decisions.md`; review round 1 of PR #11 (Astra, ten comments: the per-world layout of the translation head, the cuDSS edge cases, the material refusals, the per-body context window, the bind-time constants) applied 2026-11-04 as decisions R11-1 to R11-10.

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
| `context_window` | int32 | the index into `grid.NEIGHBOURHOODS` of the window the body's edges were built with (`ModelBuilderNIO.nio_context_window` at add time); one value per model: `add_nio_body` refuses another window, `finalize` refuses a mix and advertises it as `model.nio_context_window` (amendment of 2026-11-04, review round 1 of PR #11) |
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

The CSR offsets `[C+1]` are derived at solver init from `dst` (sorted), not stored. These are not Newton's bending edges (`add_edge`, `builder.py:10222`); they have their own frequency on purpose. Amendment 2026-11-04 (review round 1 of PR #10): `add_nio_body` rejects a hex set whose corner-incidence graph is not connected (two voxel components would share one `free` flag and one reference corner, and the fusion matrix of chapter 5 would keep a null mode; `experiments/nio/hex_mesh.py:331-359` accepts any occupancy today). Amendment 2026-11-03 (chapter 5): `finalize` records the window name as `model.nio_context_window` (the builder's `nio_context_window`, `experiments/nio/builder.py:146-152`), so an optimizer can check that the edges match its checkpoint. Amendment 2026-11-04 (review round 1 of PR #11): the window is stored per body at add time (`nio:body_context_window`), `add_nio_body` refuses a window other than the rows' window, `finalize` refuses a mix (rows copied with `add_builder` keep theirs) and advertises the rows' window, so the model's claim always matches its edges (the builder's option alone was stamped before, and rows built under another window passed `bind`).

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
    optimizer: str | NIOOptimizer,             # registered name of an NIOOptimizer subclass (NIOOptimizer.register): the solver creates it;
                                               # or an existing instance: the solver binds it (amended 2026-11-02, chapter 3)
    optimizer_options: dict | None = None,     # keyword arguments of that subclass's constructor (checkpoint, network options, ...)
    iterations: int = 8,                       # iterations per physical step, the SolverVBD name
)
SolverNIO.step(state_in, state_out, control, contacts, dt)      # the SolverBase signature (solver.py:571-586); the only public method
```

Amended 2026-11-02 for chapter 3 (Anka, chat: "solver 不应该支持换 model, 需要换就重建一个"): a solver never changes its model; a Trainer builds one solver per batch of scenes and hands every solver after the first the same `NIOOptimizer` instance, so the parameters and the AdamW state outlive the model. The solver then calls `optimizer.bind(self)` instead of creating it (2.4).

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
    bind(self, solver)                                 # rebuild the caches that depend on the model (history, graph, CSR tables); never creates parameters;
                                                       # __init__ ends with it; SolverNIO.__init__ calls it for a given instance (amended 2026-11-02, chapter 3)
```

Only `iterate` is abstract; the other hooks default to no-ops, so a stateless optimizer implements one method and ignores `clear_history`. `initialize` marks the new step and lets the optimizer build its own step constants; `clear_history` is the per-iteration signal about its memory: `step` passes True for the first iteration of a step and False after (Anka, 2026-10-23, chat: the history of the previous step belongs to another objective), the Trainer passes what it wants (True after it perturbed the candidate). Today's code never clears the history inside a scene (`runner.py:652-654` clears it only at a scene change), so an optimizer that reproduces the trained v8 behaviour ignores the flag. Amended 2026-11-03 (chapter 5): that carry across physical steps is a bug, not behaviour to keep (Anka, chat: "keep the old behavior unless it's a bug"); `VolumetricNIO` honours the flag. What an optimizer may depend on at construction is the solver (hence the model and the buffers of 2.5); what it may depend on per iteration is exactly `NIOStateData`. It must be capturable (static shapes, no host synchronisation), because `step` is (R7).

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
  self.optimizer = -> NIOOptimizer.create(optimizer, self, **optimizer_options)  (only if optimizer is a name)   # from the registry
  -> optimizer.bind(self)  (only if optimizer is an instance)   # a Trainer's shared optimizer (amended 2026-11-02, chapter 3)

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
  -> optimizer.bind(self)         # amended 2026-11-04 (review round 1 of PR #10): the optimizer's material caches follow the model; outside capture, parameters untouched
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

Closed in chat (2026-11-02, chapter 3): a solver never changes its model; the `NIOOptimizer` instance outlives the model through `bind` (2.3 and 2.4, amended; `decisions.md`, decision 47).

## Chapter 3: `NIOTrainer`

### 3.1 Intent

Today's trainer is `train.train` (`train.py:168-176`) with `SceneRunner` (`runner.py:235-259`). Per epoch it draws one `Job(seed, K, H)` per scene from the growth table and assigns the jobs to the ranks by LPT with a common update count U (`jobs.py:34-60, 62-74`). Per update it runs one iteration on the rank's scene, builds the loss `local_objective` from the energy before and after the iteration (`validation.py:48-80`), averages it over the finite active bodies (`train.py:355-359`), runs backward, clips the gradient and steps AdamW when the norm is finite (`train.py:360-364`), then commits: k += 1, the guard (`runner.py:620-636`), `advance` after K iterations (`step.py:648-668`), the next scene after H steps (`runner.py:678-706`). At the epoch end rank 0 validates, selects the best checkpoint and saves (`train.py:396-437, 507-510`). The network is a torch module independent of the scene; the scene is data.

`NIOTrainer` does the same with Newton objects. Its scene is a batch: one Newton model of W worlds from the scene source, with one `SolverNIO` built for it and released with it (Anka, 2026-11-02, chat: "solver 不应该支持换 model, 需要换就重建一个"). Its update is one iteration of one physical step, driven through the phases of 2.6, because `step` is inference only (decision 39). Its loss is the per-world physical objective: the flat cell and corner energies summed by world, one scale per world (Anka, 2026-10-27, chat). Its guard is per world and energy only; a failed world is reset at the end of the step, not replaced (Anka, 2026-10-31, chat). Its ranks average their gradients with one all-reduce after backward, without a DDP wrapper (Anka, 2026-11-02, chat). The `NIOOptimizer` instance is the only object that outlives a batch: the first solver of the run creates it, every later solver binds it (2.3, amended). The solver carries no training code (R1); scene generation is not the Trainer's (Anka, 2026-10-26, chat).

### 3.2 Old and new

| | Today (file:line) | New |
|---|---|---|
| Entry point | `train(cfg, run_dir, resume, rank, world, ...)` (`train.py:168-176`), a function with module state (`STEP_CAP_STATE`, `train.py:103`) | `NIOTrainer(...).train()`; every counter on the instance |
| Training unit | one update = one query of the scene; the candidate, the gradient input and the history enter the next query detached (`physics.py:169`, `step.py:542`) | one update = one iteration, the same detachment (Anka, 2026-10-26, chat: option (a)); unrolling a step is F12 |
| Scene container | `Batch` of O bodies, one scene per rank (`runner.py:235-240`) | a Newton model of W worlds, one scene per world, and its two states (3.5) |
| Solver and network | `Step` (`step.py`) holds `net`; the `Batch` is data passed in | `SolverNIO` built per batch with `iterations = job.K`; the `NIOOptimizer` instance passed to it and bound (2.3, amended) |
| Loss granularity | per body, "mean" or "cells" weights (`train.py:355-359`) | per world, equal weights; F13: one scale for the whole system |
| Loss form | five switches (`validation.py:40-45`) | today's default branch, fixed (Anka, 2026-11-02, chat); `energy_increase_weight` stays a number (F16) |
| Candidate noise | `Step._perturb_batched` inside the solver's `prepare` (`step.py:600-618`) | `Perturbation`, a Trainer component that writes `state_out.nio.corner_q` after `_initialize_corners` (3.4) |
| E_before | recomputed by `prepare` at the step start and after every commit (`step.py:596-597`) | the previous iteration's E_after, detached; one energy evaluation per iteration (Anka, 2026-10-31, chat) |
| Guard | per scene: energy finite and at most factor x floor, penetration depth (`runner.py:620-636`); fails the scene | per world, energy only, penetration is not a failure (Anka, 2026-10-31, chat); the world leaves the loss, freezes, is reset at the step end |
| Failed scene | replaced by the next or a spare scene (`runner.py:685-693, 524-545`) | reset to the model's seeds with `SolverNIO.reset(state_in, world_mask)` (`experiments/nio/solver.py:243-246`); F14 |
| Horizon advance | `Step.advance`: X_prev <- X, X <- x, V = (X - X_prev) / dt, pins prescribed (`step.py:648-668`) | `_finalize_corners`, then the state swap of every Newton example (`example_basic_pendulum.py:134`) |
| (K, H) | per scene from the growth table and the budget cap (`jobs.py:22-26, 55-60`) | per batch, the same draw (Anka, 2026-10-31, chat) |
| Multi-GPU | DDP wrapper, `unwrap(net)`; an idle rank forwards with a zero loss (`runner.py:638-655`) | one all-reduce of the gradients per update after backward; an idle rank skips the forward and contributes zeros (Anka, 2026-11-02, chat: "it's okay to not use DDP") |
| Validation | cheap and full horizon, `selection_source` (`train.py:396-413`) | full horizon only, through `SolverNIO.step` |
| Step cap | ramped while the validation metric does not worsen (`train.py:95-100, 424-430`) | none; no callback from the Trainer to the optimizer |
| Learning rate | constant or cosine by epoch, warm-up by update, cooldown copies (`train.py:47-92`, `config.py:108-121`) | one function `lr(epoch, update)`: constant, or cosine from `schedule_start_epoch` over `schedule_epochs` down to `lr_final`, times the warm-up factor |
| Checkpoints, run record | `save_checkpoint` (`train.py:113-130`), `RunReport` (`report.py:458`) | the same files and JSON shape, without the step-cap fields |

### 3.3 Argument list

```
NIOTrainer(
    *,                                               # keyword only, as the keyword part of train() (train.py:175-176)
    scenes: SceneSource,                             # 3.4: train(job, epoch), validation(), prescribe(model, state, steps, dt); chapter 4 gives SceneSourceV5
    config: NIOTrainConfig,                          # 3.4
    run_dir: str | Path,                             # checkpoints/ and report.json, as today (train.py:183)
    rank: int = 0,                                   # this process
    rank_count: int = 1,                             # processes training together; 1 = single process
    device: torch.device | None = None,              # None = cuda:rank (train.py:179-182)
    resume: str | None = None,                       # checkpoint path: parameters, AdamW, epoch, updates_done, best (train.py:239-241)
    init_from: str | None = None,                    # checkpoint path: parameters only (train.py:550)
)
NIOTrainer.train() -> None                           # the only public method: epochs start_epoch .. config.max_epochs
```

The order follows `train()`; `cfg` becomes `config`, `world` becomes `rank_count` (a Newton world is a scene slot, so "world size" is not used), `max_updates` goes (a debugging knob; `batches_per_epoch` bounds an epoch). The process group of `torch.distributed` is initialised by the launcher, as today (`train.py:168-176` receives `rank` and `world`).

Not arguments: the optimizer name and its options (inside `config`, handed to `SolverNIO` as in 2.3); scene generation (the scene source); `dt` (the scene source gives it with the model); `iterations` (= `job.K`); DDP flags; the step cap; the validation scene count (`config`).

### 3.4 Input types

`NIOTrainConfig` is new; its counterpart is today's `TrainConfig` (`config.py`). Every member keeps today's name and default where one exists.

| Member | dtype, default | `TrainConfig` counterpart | Meaning |
|---|---|---|---|
| `optimizer`, `optimizer_options` | str, dict | the `Net.from_config` fields (`train.py:187`) | the `SolverNIO` arguments of 2.3 |
| `seed` | int | `seed` | master seed of the job draws and the perturbation streams |
| `max_epochs`, `batches_per_epoch` | int 400, int | `max_epochs` (`config.py:105`), `scene_count` | epochs of the run; jobs per epoch over all ranks |
| `growth_stages`, `growth_stage_epochs`, `iteration_counts`, `budget_cap` | tuple of (K_max, H_max), int 2, tuple, int 2048 | the same (`config.py:99-101, 106`) | the (K, H) draw of `jobs.py:22-26, 55-60` |
| `perturbation_probability`, `perturbation_rms` | float 0.5, (float, float) (0.01, 0.10) | `candidate_noise_prob`, `candidate_noise_range` (`config.py:152-155`) | per body: the field is applied with this probability, with RMS U(lo, hi) in units of the body's h |
| `energy_increase_weight` | float 1.0 | the same (`config.py:127`) | weight of the increase term (F16) |
| `loss_scale_unit` | "world" or "system", "world" | none | F13 |
| `energy_floor_scale` | float 1.0 | the same (`config.py:128`) | multiplier of the floor (`units.py:61-63`); one floor serves the loss and the guard |
| `blowup_energy_factor` | float 1e6 | the same (`config.py:137`) | guard: E_w > factor x floor_w fails the world |
| `failed_world` | "reset" or "inactive", "reset" | `continue_failed_jobs` (`runner.py:262-273`), loosely | F14 |
| `pre_roll_max_steps`, `pre_roll_iterations` | int 150, int 8 | `pre_roll_max_steps`, `pre_roll_queries` (`config.py:255-256`) | pre-roll at the last growth stage (`runner.py:335`); 0 = off |
| `learning_rate`, `lr_final`, `lr_schedule`, `schedule_start_epoch`, `schedule_epochs`, `lr_warmup_updates`, `weight_decay` | float 1e-4, float 2.5e-5, "constant" or "cosine", int, int, int 0, float 1e-6 | `config.py:108-125` | the learning-rate row of 3.2 |
| `gradient_clip_norm` | float 1.0 | the same (`config.py:126`) | global-norm clip before the AdamW step |
| `validation_iterations` | int 8 | `validation_full_iterations` (`config.py:301`) | K_full = min(K_max, validation_iterations), H_full = H_max of the stage (`train.py:399`); the number of validation batches is the scene source's (amended 2026-11-02, chapter 4; closed in chat the same day, decision 59) |
| `checkpoint_interval`, `checkpoint_minutes`, `log_every` | int, float 0, int | the same (`config.py:308-311`) | as today |

Gone from `TrainConfig`: the five loss switches (`loss_form`, `loss_scale`, `loss_floor_scale`, `loss_body_weight`, `bounded_increase`: no measured difference, `switch_inventory.md:173`), the step-cap fields, `selection_source`, the cheap-validation fields, the cooldown fields (expressed by `schedule_start_epoch` and `schedule_epochs`), `reset_penetration_r` (penetration is not a failure), the spare and refill scene fields (a failed world is reset, not replaced).

`Job` is today's frozen dataclass `(seed, K, H)` (`structs.py:20-24`), reused as it is; so are `sample_epoch_jobs` and `assign` (`jobs.py:34, 62`), with `rank_count` for `world_size`.

`SceneSource` is new, a protocol the caller implements; the Trainer owns nothing of it:

```
class SceneSource(Protocol)
    train(self, job: Job, epoch: int) -> tuple[newton.Model, float]   # the batch of this job: a finalised model of W worlds built with ModelBuilderNIO, its
                                                               # corner_q / corner_qd seeded (chapter 1), and dt [s]; deterministic in (job.seed, epoch)
                                                               # (epoch added 2026-11-02, chapter 4: the scene seed and the curriculum mix are per epoch)
    validation(self) -> list[tuple[newton.Model, float]]       # the validation batches; the scene source decides how many (amended 2026-11-02, chapter 4)
    prescribe(self, model: newton.Model, state: newton.State, steps: Tensor, dt: float) -> None
                                                               # writes the pinned rows of state.nio.corner_q / corner_qd of the manipulated bodies at the
                                                               # manipulation times steps [W] (physical steps per world); nothing when the model has none
                                                               # (added 2026-11-02, chapter 4: the moving manipulations are in the main design)
```

The Trainer takes `model.state()` twice for the two states (`sim/model.py:1665`). Prescribed motion of pinned corners: a pinned corner follows the incoming state (chapter 1), and the scene source writes that state through `prescribe` before every physical step (chapter 4, 4.5), so the Trainer computes no pin position itself. The schedule lives in the scene source; the solver and the model carry nothing of it (Anka, 2026-11-02, chat).

`Perturbation` is new, the port of today's candidate noise onto the chapter 1 tables. `apply(model, corner_q, generator)` draws per body (Anka, 2026-11-03, chat) a use flag with `perturbation_probability` and an RMS U(lo, hi) x h (`step.py:608-612`), builds the multiscale trilinear fields of all bodies from one generator (`Augmenter.candidate_noise_all`, `augment.py:181`; the octaves of `augment.py:46-107`), zeroes the pinned rows (`augment.py:144`), removes the mass-weighted mean on free bodies so the start candidate keeps the inertial centroid (`step.py:614-618`, one `index_add` by `corner_body`), and adds the result to `corner_q` in place. It reads `nio:corner_lattice`, `corner_mass`, `corner_body`, `body_lattice_shape`, `body_h`, `body_free`.

`NIOOptimizer` gains one hook (2.4, amended 2026-11-02): `bind(solver)` rebuilds the caches that depend on the model (history buffers, graphs, CSR tables) and never creates parameters; `__init__` ends with it, and `SolverNIO.__init__` calls it when it receives an instance.

### 3.5 Data structures on the Trainer

The batch, one per rank at a time (today's `runner.batch`, `runner.job`, `runner.k`, `runner.h`, `runner.py:289-294`):

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `job` | Job | (seed, K, H) of the batch |
| `model` | newton.Model | from `scenes.train(job, epoch)` (chapter 4); W = `model.world_count` (`sim/model.py:588`) |
| `solver` | SolverNIO | built for `model` with `iterations = job.K` and the shared optimizer instance; released with the batch |
| `state_in`, `state_out` | newton.State | `model.state()` twice; swapped at every step end |
| `dt` | float | from the scene source [s] |
| `hex_world`, `corner_world` | int32 [C], int32 [N] | `body_world[hex_body]`, `body_world[corner_body]` (chapter 1 tables): the segment maps of the per-world sums |
| `floor` | float32 [W] | sum over the bodies of the world of today's per-body floor (`units.py:61-68`) times `energy_floor_scale`; from the `nio:body` columns (cell count, h, density, k_mu, k_lambda, k_damp, proxy count), dt, gravity and the model's contact stiffness; once per batch |
| `energy` | float32 [W] | E_before of the next iteration: the energy after the perturbation at the step start, then the previous iteration's E_after, detached |
| `x0` | float32 [N, 3] | the iterate at the start of the current iteration; the loss evaluates `x0 + d`; failed worlds freeze on it |
| `active` | bool [W] | worlds in this step's loss; cleared by the guard; all True again after the step-end reset (F14 "inactive": cleared until the batch ends) |
| `failed` | bool [W] | worlds the guard failed in this step; the `world_mask` of the step-end reset (padded with the global slot, `solvers/solver.py:555-561`) |
| `k`, `h` | int | iterations done in this step; steps done in this batch; host integers as today |
| `steps` | int32 [W] | physical steps since the world's start or its last reset: the manipulation clock handed to `scenes.prescribe` (chapter 4); the pre-roll counts, as today's `manip_step` (`runner.py:487`) |
| `generator` | torch.Generator | the perturbation stream, seeded by (config.seed, job.seed, epoch) as today (`runner.py:395, 478`) |

The Trainer itself:

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `rank`, `rank_count`, `device` | int, int, torch.device | the arguments |
| `config`, `scenes`, `run_dir` | | the arguments |
| `optimizer` | NIOOptimizer or None | created by the first solver of the run, bound to every later one; parameters broadcast from rank 0 once |
| `torch_optimizer` | torch.optim.AdamW | over `optimizer.parameters()`, created with the optimizer (`train.py:191`) |
| `perturbation` | Perturbation | 3.4 |
| `epoch`, `updates_done`, `U` | int | the epoch; updates of the run; updates per rank in this epoch (`jobs.py:73`) |
| `queue` | deque of Job | this rank's jobs of the epoch (`jobs.py:62-74`) |
| `batch` | Batch or None | None = idle: the queue is empty |
| `best` | dict or None | the selection record (`report.py:396-412`) |
| `report` | RunReport | rank 0 only (`train.py:274`); today's class with `NIOTrainConfig` and `rank_count` in place of `TrainConfig` and `world_size` (`report.py:466-470`), the step-cap and tick fields gone, the same four files (`report.py:458-464`); `log_update` and `log_epoch` as today (`report.py:506, 533`), plus a `skipped` column for updates the gate dropped (Anka, 2026-11-03, chat) |

The checkpoint keeps today's keys (`train.py:116-130`) without `step_cap`, `step_cap_state` and `feature_schema_version`, and no queue position: a resume starts at `epoch + 1` and an in-epoch checkpoint carries `epoch - 1`, so the epoch replays, as today (`train.py:238, 338-342`; Anka, 2026-11-03, chat): `optimizer_state` (the `NIOOptimizer` `state_dict`), `torch_optimizer_state`, `epoch`, `updates_done`, `best_selection`, `config`, `git_sha`. Files: `latest.pt` every epoch and every `checkpoint_minutes` inside an epoch, `epoch_NNNN.pt` every `checkpoint_interval`, `best_validation.pt` (`train.py:341, 432-437, 507-510`).

Per-world sums: `_world_energy(cell_energy [C], corner_energy [N]) -> [W]` is one `index_add` by `hex_world` plus one by `corner_world`; the same two maps serve the loss, the guard and the validation metric. No per-body loop anywhere; the per-body energies exist only for diagnostics. The cost is one reduction per energy evaluation (Anka's question of 2026-10-27; today's loss is 0.3 ms against a backward of 80 ms, `design_digest.md:561`).

### 3.6 Pseudo code

The loop:

```
class NIOTrainer

__init__(*, scenes, config, run_dir, rank, rank_count, device, resume, init_from)
  self.optimizer = None                                   # created with the first solver (block B), bound to every later one
  -> _load_checkpoint  (only if resume or init_from)      # parameters when the optimizer exists; with resume also AdamW, epoch, updates_done, best

train()
  for epoch in range(start_epoch, config.max_epochs + 1):
    -> _start_epoch(epoch)                                # jobs = sample_epoch_jobs; queue = assign(jobs, rank_count)[rank]; U; lr(epoch, updates_done) into the AdamW groups
    for u in range(U):
      -> _update()
    -> torch.distributed.barrier  (only if rank_count > 1)
    if rank == 0:
      -> _validate(epoch)                                 # block D
      -> _save_checkpoint                                 # latest.pt; epoch_NNNN.pt every checkpoint_interval
      -> report.log_epoch

_update()
  if lr_warmup_updates > 0 and updates_done <= lr_warmup_updates:
    lr(epoch, updates_done) into the AdamW groups          # the warm-up is per update (train.py:301-305; review round 1 of PR #9)
  if batch is None:
    -> _load_batch()                                      # block B; stays None when the queue is empty: the rank is idle for the rest of the epoch
  if batch is None:
    loss = None                                           # idle rank: no forward, zero gradients into the all-reduce (today's _idle, runner.py:638-655)
  else:
    if batch.k == 0:
      -> _begin_physical_step()                           # block C
    loss = -> _iteration()                                # block C: one update's loss with its graph
    if loss requires a gradient:                          # an iteration that used no parameter (every row pinned) leaves zero gradients
      -> loss.backward
  -> _all_reduce_gradients  (only if rank_count > 1)      # one coalesced all_reduce of the trainable parameters' gradients, divided by rank_count; no DDP wrapper
  gn = -> torch.nn.utils.clip_grad_norm_                  # config.gradient_clip_norm (train.py:361), the trainable parameters; a frozen parameter is never touched
  if isfinite(gn):
    -> torch_optimizer.step                               # train.py:362-363; the same decision on every rank
  -> torch_optimizer.zero_grad
  if batch is not None:
    -> _guard()                                           # block C
    batch.k += 1
    if batch.k == batch.job.K:
      -> _end_physical_step()                             # block C
    if batch.h == batch.job.H:
      batch = None                                        # model, solver and states released; the next _update loads the next job
  updates_done += 1
  -> report.log_update  (only on rank 0, every log_every updates of the epoch and at its last update, train.py:384)
```

The batch:

```
_load_batch()
  job = queue.popleft()  (return if the queue is empty)
  model, dt = -> scenes.train(job, epoch)                   # chapter 4: SceneSourceV5
  solver = -> SolverNIO(model, optimizer = self.optimizer or config.optimizer, optimizer_options = config.optimizer_options, iterations = job.K)
  if self.optimizer is None:                              # first batch of the run
    self.optimizer = solver.optimizer                     # created by name inside that solver (2.3)
    -> torch.distributed.broadcast  (only if rank_count > 1)   # the parameters of rank 0 to every rank, once
    torch_optimizer = -> torch.optim.AdamW                # config.learning_rate, config.weight_decay (train.py:191)
    -> _load_checkpoint  (only if resume)                 # the AdamW state, now that its parameters exist
  state_in, state_out = -> model.state, -> model.state
  hex_world, corner_world = -> _world_maps(model)
  floor = -> _world_floor(model, dt)                      # [W], units.py:61-68 per body, summed by world
  generator = seeded by (config.seed, job.seed, epoch)
  steps = zeros [W]                                       # the manipulation clock (chapter 4)
  -> _pre_roll  (only if the epoch's growth stage is the last and config.pre_roll_max_steps > 0)
  k = 0;  h = 0;  active = all True;  failed = all False

_pre_roll()                                               # under torch.no_grad, the optimizer in eval mode for its duration and its mode restored after; inference only, as today (runner.py:574-600)
  n ~ U{0..config.pre_roll_max_steps} from generator
  for step in range(n):
    -> scenes.prescribe(model, state_in, steps + 1, dt)     # the pinned rows at the step's end time (chapter 4)
    -> solver._pre_initialization_detection(state_in, dt)
    -> solver._initialize_corners(state_in, state_out, contacts = None, dt)
    for i in range(config.pre_roll_iterations):
      -> solver._solve_corner_iteration(state_in, state_out, None, dt, clear_history = (i == 0))
    -> solver._finalize_corners(state_out, dt)
    state_in, state_out = state_out, state_in
    energy = -> _world_energy(solver._evaluate_energy(state_in.nio.corner_q))
    failed = not (isfinite(energy) & energy <= config.blowup_energy_factor x floor)
    -> solver.reset(state_in, world_mask = failed)         # a mask without a True entry resets nothing
    steps = where(failed, 0, steps + 1)                    # a reset world restarts its manipulation clock
```

The physical step and the update's loss:

```
_begin_physical_step()
  -> scenes.prescribe(model, state_in, steps + 1, dt)                           # the pinned rows at the step's end time (chapter 4)
  -> solver._pre_initialization_detection(state_in, dt)
  -> solver._initialize_corners(state_in, state_out, contacts = None, dt)      # contacts: chapter 4
  -> perturbation.apply(model, state_out.nio.corner_q, generator)             # 3.4; per body with probability p
  energy = -> _world_energy(solver._evaluate_energy(corner_q))  under no_grad  # E_before of iteration 0 [W]

_iteration() -> loss
  x0 = copy of state_out.nio.corner_q                                           # the start of this iteration
  d = -> solver._solve_corner_iteration(state_in, state_out, None, dt, clear_history = (k == 0))   # with grad; corner_q becomes x0 + d
  E_after = -> _world_energy(solver._evaluate_energy(x0 + d))                  # [W], with grad
  scale = max(|energy|, floor)  detached                                        # [W]; F13 "system": one value from the batch sums
  loss_w = asinh(E_after / scale) + energy_increase_weight x asinh(relu((E_after - energy) / scale))   # validation.py:73-80, default branch
  valid = active & isfinite(E_after)
  loss = mean of loss_w over valid                                              # torch.where into the sum, not a product (0 x NaN is NaN)
  return loss

_guard()
  failed_now = active & not (isfinite(E_after) & E_after <= config.blowup_energy_factor x floor)   # runner.py:627, per world
  active = active & not failed_now;  failed = failed | failed_now
  corner_q rows of failed worlds = x0 rows                                      # frozen for the rest of the step: no forward on a diverged state
  energy = where(active, E_after detached, energy)                              # E_before of the next iteration
  -> optimizer.reset(world_mask = failed_now)                                   # the history of a world that failed now is dropped at once (I8); the solver's reset of the world is the step end's

_end_physical_step()
  -> solver._finalize_corners(state_out, dt)
  state_in, state_out = state_out, state_in                                     # example_basic_pendulum.py:134
  -> solver.reset(state_in, world_mask = failed)  (F14 "reset")                 # the model's seeds; the optimizer's history of those worlds cleared; no host sync
  steps = where(failed, 0, steps + 1)                                           # the manipulation clock; a reset world restarts at 0
  active = all True  (F14 "inactive": active = not failed);  failed = all False
  k = 0;  h += 1
```

Validation:

```
_validate(epoch)                                          # rank 0, under torch.no_grad, optimizer.eval() then train() (train.py:397, 412)
  K_full = min(K_max of the stage, config.validation_iterations);  H_full = H_max of the stage     # train.py:399
  for model, dt in scenes.validation():
    solver = -> SolverNIO(model, optimizer = self.optimizer, iterations = K_full)
    state_in, state_out = -> model.state, -> model.state;  survived = all True;  steps = zeros [W]
    for step in range(H_full):
      -> scenes.prescribe(model, state_in, steps + 1, dt)                          # chapter 4
      -> solver.step(state_in, state_out, None, None, dt)                        # inference, the deployment path
      state_in, state_out = state_out, state_in;  steps += 1
      energy = -> _world_energy(solver._evaluate_energy(state_in.nio.corner_q))
      survived = survived & isfinite(energy) & energy <= config.blowup_energy_factor x floor      # the training guard (Anka, 2026-11-03)
    forces = -> solver._evaluate_forces(state_in.nio.corner_q)                   # at the final positions
    residual per world = mean |forces| over the free corners  [N]                # today's selection quantity (train.py:366-369, report.py:375)
  metric = mean of the residuals over the surviving worlds of all batches;  eligible = every world survived
  if -> selection_better(candidate, best)  (report.py:396-412):
    best = candidate;  -> _save_checkpoint best_validation.pt                   # train.py:432-437
```

Names without a prefix are methods of `NIOTrainer`. `SolverNIO` and its phases exist (`experiments/nio/solver.py:228-405`); `Job`, `sample_epoch_jobs`, `assign`, `selection_better` and `RunReport` exist in the legacy code (`structs.py:20`, `jobs.py:34, 62`, `report.py:396, 458`) and are ported unchanged; everything else is new.

### 3.7 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| F12 training unit | `unroll` | "iteration" (default): one update per iteration, the candidate and the history enter the next iteration detached (Anka, 2026-10-26, chat); "step": the K iterations of a physical step in one graph, which needs the out-of-place iterate left open in chapter 2 (`decisions.md`, open items of 2026-10-26) | later, after the first campaign of the new code |
| F13 loss scale unit | `loss_scale_unit` | "world" (default): scale [W] from the world's E_before and floor; "system": one scale [1] from the batch sums; both are one reduction of the flat energies (Anka, 2026-10-27, chat) | the loss ablation protocol, two arms (`switch_inventory.md:107-112`) |
| F14 failed world | `failed_world` | "reset" (default): `SolverNIO.reset(state_in, failed)` at the step end, the world trains on from the model's seeds; "inactive": the world stays out of the loss until the batch ends, no reset | none unless the failure counts of the first campaign are high |
| F15 multi-GPU | closed | Anka, 2026-11-02: part of the main design, one all-reduce after backward, no DDP wrapper ("it's okay to not use DDP"); a single process is rank_count = 1 | none |
| F16 increase weight | `energy_increase_weight` | 1.0 (default) or 3.0, the only loss arm that beat the base in the inventory | the pen3 arm (`switch_inventory.md:111`) |
| F17 job granularity | `closed` | one (K, H) per batch (Anka, 2026-11-02, chat: "fine, keep it this way"); per-world K or H would need per-world iteration masks or a re-seed of the same geometry, since the solver's `iterations` is fixed at construction and the model lives for H steps (decisions 46, 47) | none |

### 3.8 Open questions for Anka

None open. Closed in chat (2026-11-02): the validation set is one fixed held-out set for the run, owned by the scene source (chapter 4, decision 59). Closed in chat (2026-11-03): the perturbation's use flag stays per body, as today (Anka: "可以"; decision 60); resume replays the epoch from `latest.pt`, as today, and the checkpoint keeps no queue position (Anka: "ok"; decision 61); a validation world survives under the training guard, finite energy at most `blowup_energy_factor` x floor, one failure definition for both (Anka: "好"; decision 62); the run record is today's `RunReport` without the step-cap and tick fields, the same files and JSON shape (Anka: "ok"; decision 63).

## Chapter 4: `SceneSourceV5`

### 4.1 Intent

Newton builds a model of many worlds by scoping: `begin_world()` opens a world and every entity added until `end_world()` belongs to it, bodies, shapes and particles alike (`builder.py:4553-4575`); the shared ground plane is added afterwards in the global scope, world -1 (the `end_world` example, `builder.py:4630-4635`); `add_world(builder, xform)` is the shortcut for copies of one scene (`builder.py:4643-4660`). A world pairs its own entities with the global ones and with nothing else (`collide.py:626-627`). A shape carries its contact material in a `ShapeConfig` (`ke`, `kd`, `kf`, `mu`, `has_particle_collision`, `builder.py:785-833`); the particle-side contact values are global on the model (`sim/model.py:1134-1142`); gravity is one vector per world (`sim/model.py:1150`). The sampler exists already: `scenes_v5.sample_scene` is a pure function of (master seed, scene seed, validation flag), the config and the mix (`scenes_v5.py:873-881`) and returns a `SceneV5` in SI: the bodies with their box or voxel shape, material, pose, velocity, pins, manipulation and field seed (`scenes_v5.py:220-254, 1079-1093`), the static faces, the contact constants (`scenes_v5.py:1097-1111`). Today `realise` converts the scene to normalised units and `scene_batch` to a `Batch` (`scenes_v5.py:1177-1261`, `runner.py:179-196`).

`SceneSourceV5` keeps the sampler and replaces the realisation (Anka, 2026-11-02, chat: "now create the scene generator's design", after the offer of a legacy-equivalent source). Per batch it samples one `SceneV5` per world, with fresh seeds every epoch and the curriculum mix of the epoch. It opens a world per scene, adds every body with `add_nio_body` from a cached `HexMesh`, pins the corners with `pin_corners`, adds the scene's static faces as one static mesh shape and the ground plane, both with the scene's contact constants as their shape material, and closes the world. It finalises, keeps the schedule of the manipulated bodies for the model, writes the initial deformation and velocity fields into the corner seeds, sets the model's particle-side contact values, and returns the model with dt. Before every physical step the Trainer calls `prescribe`, which moves the pinned corners of the manipulated bodies along their schedules. `validation()` builds the same way from the held-out stream with fixed seeds and the final mix.

### 4.2 Old and new

| | Today (file:line) | New |
|---|---|---|
| Entry point | `SceneRunner.load` -> `_load_scene`: `sample_scene` then `scene_batch` (`runner.py:447-461, 463-478`) | `SceneSourceV5.train(job, epoch)` and `validation()`; nothing else is public |
| Scenes per model | one scene per batch, one world frame (`scenes_v5.py:4-7`, `runner.py:234`) | W = `worlds_per_batch` scenes, one Newton world each (`begin_world` / `end_world`), the same frame with origin zero |
| Scene seed | `epoch_scene_seed(epoch, job.seed)` (`runner.py:476-478`, `scenes_v5.py:160, 185`) | the same, with index job.seed W + w for world w |
| Sampler | `sample_scene` (`scenes_v5.py:873`) | the same function, borrowed through `_legacy.py` (decision 59) |
| Units | cells and steps, one energy unit `mu_ref` per scene (`scenes_v5.py:1206-1216`, `units.py:114-118`) | SI, as chapter 2 requires; no unit of energy |
| Body geometry | `GridCache.get(cell_counts, pins)` and `get_voxel(shape, occupancy, pins)`, pins part of the grid (`grid.py:410-445`) | `HexMesh.create_box` and `create_from_voxels` (`experiments/nio/hex_mesh.py:331-368`), cached by geometry; pins are not part of the mesh |
| Pins | the grid's pinned corner set from `pinning.pin_mask` (`grid.py:424-426`) | `pin_corners(body, mask)` with the same mask read at `mesh.corner_lattice` (`experiments/nio/builder.py:543-565`) |
| Material | `material_from_si(E, nu, rho, eta, ...)` -> `Material` (`units.py:24-60`) | `add_nio_body(density = rho, k_mu, k_lambda = lame(E, nu), k_damp = eta)` (`units.py:18-21`) |
| Pose and velocity | `rigid_pose`: R (rest - centre) + position / h in cells (`scenes_v5.py:680-686, 1211-1216`) | `add_nio_body(pos = position - R centre, rot = quaternion, vel)` in metres: the same world positions |
| Initial deformation | `Augmenter.initial_states` on the grid (`augment.py:114-137`) | the same octaves on `mesh.corner_lattice` (`fields.py`, new, shared with the chapter 3 `Perturbation`), written to the seeds after `finalize` |
| Ground plane | `ContactScene.plane_n`, `plane_d`, `plane_present` per body (`scenes_v5.py:1245-1247`) | `add_ground_plane()` at y = 0 inside the world (`builder.py:7694-7723`), one per world, so it carries the world's contact material |
| Static faces | `ContactScene.faces [F, 4, 3]` in cells (`scenes_v5.py:1252`) | one static `add_shape_mesh(-1, newton.Mesh)` per world, two triangles per quad (`builder.py:8081-8110`) |
| Contact constants | kappa, beta, mu_f per scene, kappa floored by the load rule (`scenes_v5.py:914-916, 1097-1111`) | where Newton keeps them: per shape, as the `ShapeConfig` of the world's ground plane and static faces (`builder.py:785-805`), and per model as `soft_contact_ke`, `kd`, `mu` (`sim/model.py:1134-1140`), the means over the worlds (F18, closed) |
| Manipulations | `apply_pinning` -> `Batch.prescribed` per body at every `advance` (`scenes_v5.py:1288-1293`, `batch.py:363-401`, `pinning.py:284-312`) | the source's `Schedule` per model (4.5), applied by `prescribe(model, state, steps, dt)` before every physical step: one flat torch expression, no per-body loop; nothing on the model or in the solver (F19, closed) |
| Validation scenes | `held_out_scene(master_seed, index, cfg)` one at a time (`validation.py:336-338`) | `validation()`: `validation_batches` batches of W held-out scenes, fixed seeds |
| Records | `scene_summary` appended by the runner (`runner.py:492-498`) | `SceneSourceV5.scenes`, the `SceneV5` list of the last batch; `scene_summary` unchanged (`scenes_v5.py:1135`) |
| Energy floor | `material_from_si(physical_floor = True)` (`units.py:61-68`) | the Trainer's `_world_floor` (chapter 3); not the source's |

### 4.3 Argument list

```
SceneSourceV5(
    *,                                               # keyword only, as NIOTrainer (3.3)
    config: NIOSceneConfig,                          # 4.4: the fields sample_scene reads, same names and defaults, plus worlds_per_batch and validation_batches
    seed: int,                                       # master seed of the scene streams; the caller passes NIOTrainConfig.seed (one seed for the run today, config.py:305)
    device: torch.device | str,                      # finalize(device) and the field generators (augment.py:40-41)
)
SceneSourceV5.train(job: Job, epoch: int) -> tuple[newton.Model, float]     # the protocol of 3.4, amended: epoch added
SceneSourceV5.validation() -> list[tuple[newton.Model, float]]
SceneSourceV5.prescribe(model: newton.Model, state: newton.State, steps: Tensor, dt: float) -> None   # 3.4, added: the pinned rows of state at the manipulation times steps [W]
```

Deviation from the protocol of 3.4: `train` takes `epoch`. The scene seed is a function of the epoch (`epoch_scene_seed`, fresh scenes every epoch, `scenes_v5.py:160, 185-192`) and so is the curriculum mix (`scene_mix(cfg, epoch)`, `scenes_v5.py:172-183`); the Trainer knows the epoch and passes it. 3.4 and 3.6 are amended (2026-11-02). `train` is then a pure function of (seed, epoch, job.seed, config), `validation` of (seed, config); the device changes nothing but where the arrays live.

Not arguments: W and the validation count (in `config`); the growth table and (K, H) (the Trainer's job, 3.5); the candidate perturbation (the Trainer's `Perturbation`, 3.4); the contact friction epsilon and the energy floor (chapter 6 and chapter 3); a spacing between worlds (the worlds share the frame and never pair with each other).

### 4.4 Input types

`NIOSceneConfig` is the part of today's `TrainConfig` that `sample_scene` reads, with today's names and defaults, so the sampler runs on it unchanged:

| Member | dtype, shape | `TrainConfig` counterpart | Meaning |
|---|---|---|---|
| `cell_size`, `time_step` | float 0.025, float 1/300 | the same (`config.py:24-25`) | h [m] of every body, dt [s] of the batch (`scenes_v5.py:902`) |
| `gravity` | (float, float, float) (0, -9.81, 0) | the same (`config.py:26`) | the builder's gravity vector [m/s^2]; y is up (`scenes_v5.py:4-7`) |
| `scene_cells`, `body_sides`, `drift_speed_range`, `placement_height`, `placement_gap_cells` | int 64000, (3, 12), (0.1, 0.5) m/s, 1.0 m, (1, 3) cells | the same (`config.py:171-175`) | bodies per scene until the cell budget, their sides, the drift speed, the placement column |
| `pinned_body_fraction`, `resting_body_fraction`, `static_scene_fraction`, `static_face_count_range`, `static_face_size_cells` | 0.25, 0.3, 0.0, (0, 8), (2, 10) | the same (`config.py:176-183`) | the pinned, resting and static draws; the static quads per scene |
| `scene_curriculum`, `scene_curriculum_epochs` | bool True, (4, 20) | the same (`config.py:190-191`) | the mix ramp over epochs (`scene_mix`, `scenes_v5.py:172-183`) |
| `scene_wave_speed_min`, `scene_wave_speed_band`, `scene_density_band`, `pinned_contact_face_fraction` | 15.0 m/s, 3.0, 10.0, 0.5 | the same (`config.py:197-203`) | the material band of a scene (`scenes_v5.py:801-826`); the quads near pinned bodies |
| `body_shapes`, `shape_library_size`, `shape_library_seed`, `shape_cell_range`, `shape_kind_weights` | "box", 2048, 2026, (27, 1728), {blob: 1} | the same (`config.py:246-254`) | the voxel shape library (`shapes.py:353-414`); "box" = cuboids |
| `world_well`, `well_margin_cells`, `well_height_m` | True, 2.0, 1.5 | the same (`config.py:269-271`) | the four walls around the footprint, part of `static_faces` |
| `beam_fraction`, `beam_sides`, `beam_pin` | 0.0, ((4, 10), (4, 10), (20, 40)), "end" | the same (`config.py:281-283`) | the pinned beams |
| `pin_mode_weights`, `manipulation_weights` | (1, 0, 0, 0, 0) each | the same (`config.py:290-291`) | over `pinning.PIN_MODES` and `MANIPULATIONS` (`pinning.py:41, 43`); the moving kinds drive `prescribe` (4.5) |
| `youngs_modulus_range`, `poissons_ratio_range`, `density_range`, `damping_range` | (1e3, 1e6) Pa, (0.25, 0.49), (100, 1e4) kg/m^3, (10, 1000) | the same (`config.py:145-148`) | E, nu, rho, eta per body (`draw_material`, `scenes_v5.py:829-842`) |
| `strength_range`, `velocity_dt_range`, `perturbation_scale_range` | (0.02, 0.1), (0.0, 0.1), (0.0, 1.0) | the same (`config.py:149-151`) | the initial deformation and velocity fields (4.5) |
| `contact_kappa_range`, `contact_static_penetration_max`, `contact_beta_range`, `contact_mu_range` | (10, 1000), 0.5, (0, 1), (0, 1) | the same (`config.py:162-165`) | kappa = ke / (E h), the load floor's d_max in sample radii, beta = kd / (ke dt), the friction coefficient |
| `contact_friction_epsilon`, `energy_floor_scale` | 0.01, 1.0 | the same (`config.py:128, 168`) | carried only because `sample_scene` copies them into the record (`scenes_v5.py:1109-1110`); the solver's epsilon is chapter 6, the floor is the Trainer's |
| `worlds_per_batch` | int 1 | none: one scene per batch today (`runner.py:234`) | W; the cell budget `scene_cells` is per world, so the batch holds W x 64000 cells by default |
| `validation_batches` | int 2 | `validation_full_scene_count` (`config.py:294`) | held-out batches of W scenes, indices 0 .. `validation_batches` W - 1 of the validation stream |

The fields `sample_scene` reads with a `getattr` default keep that default. `scene_count` and `validation_scene_count` are gone: the number of jobs is the Trainer's `batches_per_epoch` (3.4), the cheap validation is gone (decision 49).

`BodySpec` and `SceneV5` are today's records (`scenes_v5.py:220-254, 257-272`), reused as they are; what the source reads from them:

| Member | dtype, shape | Where it lands | Meaning |
|---|---|---|---|
| `cell_counts`, `shape`, `voxels` | (int, int, int), int or None, int or None | `mesh` of `add_nio_body` | `HexMesh.create_box(cell_counts, h)` or `create_from_voxels(library[shape], h)` (`experiments/nio/hex_mesh.py:331-368`), from the cache |
| `material` | dict E [Pa], nu, rho [kg/m^3], eta [Pa s] | `k_mu`, `k_lambda`, `density`, `k_damp` | (mu, lambda) = `units.lame(E, nu)` (`units.py:18-21`); eta is NIO's metric damping (1.3) |
| `position`, `quaternion` | [3] m, [4] (x, y, z, w) | `pos`, `rot` | pos = position - R (h cell_counts / 2): `add_nio_body` puts lattice corner (0, 0, 0) at `pos` (`experiments/nio/builder.py:273-274`), today's centre rule (`scenes_v5.py:1212-1215`) |
| `velocity` | [3] m/s | `vel` | 0 for a pinned body (`scenes_v5.py:1214`) |
| `pins`, `pin_spec` | str, dict or None | `pin_corners(body, mask)` | mask = `pinning.pin_mask(spec, cell_counts, occupancy)` at `mesh.corner_lattice` (`pinning.py:201-224`); a face name becomes `pinning.face_spec(pins)` (`pinning.py:123-125`) |
| `manipulation` | dict or None | one manipulation row of the `Schedule` and the pin rows of the body's pinned corners (4.5) | translate, rotate, separate (`pinning.py:235-276`); held and hanging add no row |
| `strength`, `velocity_dt`, `perturbation_scale`, `seed` | float, float, float, int | the seeds `nio:corner_q`, `corner_qd` | the field RMS and the generator seed (4.5) |
| `resting`, `beam` | bool, bool | nothing | records only (`scene_summary`, `scenes_v5.py:1135-1177`) |
| `SceneV5.h`, `dt`, `gravity` | float, float, [3] | `cell_size`, `time_step`, the builder's gravity | equal to the config by construction (`scenes_v5.py:902-903`) |
| `SceneV5.static_faces` | list [F][4][3] m | one `add_shape_mesh` per world | corners in order around each quad (`scenes_v5.py:515-519`) |
| `SceneV5.contact` | dict kappa, beta, mu_f, ... | the `ShapeConfig` of the world's shapes; the model's `soft_contact_*` | ke, kd, mu of the world (4.5); the model values are the means over the worlds |
| `SceneV5.plane_height`, `drift`, `placement`, `shape_library` | float 0, [3], dict, dict | nothing | the plane is y = 0 (`scenes_v5.py:1063`); the rest are records |

### 4.5 Data structures on the source and on the model

Members of `SceneSourceV5`:

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `config`, `seed`, `device` | `NIOSceneConfig`, int, torch.device | the constructor arguments |
| `library` | `shapes.ShapeLibrary` or None | the run's voxel shapes, built once per process (`shapes.py:409-414`); None for boxes |
| `meshes` | dict, key -> `HexMesh` | the geometry cache: key `cell_counts` for a box, `("voxel", shape id)` for a library shape; a `HexMesh` is immutable geometry (`experiments/nio/hex_mesh.py:483-491`), so bodies share one object as they share a `Grid` today (`grid.py:410-445`) |
| `scenes` | list of `SceneV5` [W] | the records of the last batch built, for the run record (`scene_summary` per world) |
| `schedules` | `WeakKeyDictionary`, model -> `Schedule` | the prescribed motion of every model the source built (below); nothing of it is on the model or in the solver |

What `_build` puts on the model (W worlds, B_w bodies in world w, F_w static quads):

| Entity | dtype, shape | Meaning |
|---|---|---|
| `nio:body` rows | B = sum_w B_w rows, `world` = w | the chapter 1 tables, filled by `add_nio_body` inside `begin_world` / `end_world` (`builder.py:1934` fills `world`) |
| proxy particles | `particle_world` = w | the Newton particles of chapter 1; `particle_q`, `particle_qd` seeded from the deformed corners (below) |
| static mesh shape, one per world with F_w > 0 | body -1, world w; `newton.Mesh(vertices [4 F_w, 3] m, indices [6 F_w])` | the scene's static quads, walls and pinned contact faces, two triangles (c0, c1, c2), (c0, c2, c3) per quad: counter-clockwise seen from the normal (c2 - c0) x (c3 - c1) (`scenes_v5.py:515-519`), the winding Newton's mesh contact expects (`types.py:141-144`); `ShapeConfig(ke, kd, mu of the world, has_shape_collision = False)`: the world's contact material, particles only (`builder.py:797-805, 831-833`) |
| ground plane | one shape per world, body -1 | `add_ground_plane(cfg)` inside the world, the plane y = 0 (`builder.py:7694-7723`), with the same `ShapeConfig` as the world's static faces; y = 0 in every world, as today's `plane_d` (`scenes_v5.py:1246`) |
| `model.gravity` | vec3 [W] | the config's vector in every world (`sim/model.py:1150`) |
| `model.soft_contact_ke`, `soft_contact_kd`, `soft_contact_mu` | float [N/m], float [N s/m], float | the particle-side values, one per model: the geometric means of ke_w and kd_w and the mean of mu_w over the worlds (below) |
| `model.nio.corner_q`, `corner_qd` | vec3 [N], vec3 [N] | the seeds: rest pose plus the fields (below); `SolverNIO.reset` restores them (`experiments/nio/solver.py:243-266`) |

The seeds. `add_nio_body` seeds every corner with pos + R rest and `vel` (`experiments/nio/builder.py:273-281`). `_seed_states` adds the fields of today's `Augmenter.initial_states` (`augment.py:114-137`), in metres: one torch generator per body seeded by `BodySpec.seed` (`scenes_v5.py:1205`); a displacement field d with RMS perturbation_scale x strength x `DISPLACEMENT_SCALE` x h (`augment.py:30, 122-125`) and a velocity field v with RMS perturbation_scale x velocity_dt x h / dt (`augment.py:126-128`), both the sum over the octaves of wavelength 2, 4, 8, ... cells up to the longest side of trilinearly interpolated unit lattice noise, rescaled to the RMS (`augment.py:46-52, 75-103`); pinned rows d = 0 and v = 0 (`augment.py:132-133`); then corner_q += R d, corner_qd += R v (today's `(X_b - centre) R^T + p`, `V_b R^T + v`, `scenes_v5.py:1215-1216`). A resting body has perturbation_scale 0 and a static scene strength 0 (`scenes_v5.py:1079-1093`), so they get no field, as today. The proxy particles are then recomputed from the corners by the trilinear weights of `nio:proxy` (the rule of `update_collision_proxy_kernel`, `experiments/nio/solver.py:31-51`), so the model is consistent before the first step. The octave code is `fields.py` (new), the same module the chapter 3 `Perturbation` uses at step time; here it runs at build time, per body, in Python, as `add_nio_body` does.

The contact constants (F18, closed: Anka, 2026-11-02, chat, "do whatever accords with newton's infra"). Newton keeps contact material in two places: per shape, from the `ShapeConfig` of `add_shape_*` (`shape_material_ke`, `kd`, `kf`, `mu`, `sim/model.py:308-312`), and per model on the particle side (`soft_contact_ke`, `kd`, `kf`, `mu`, `sim/model.py:1134-1140`); each solver combines the two in its own kernel (the semi-implicit solver averages the stiffness, `kernels_contact.py:210`; VBD takes the model's stiffness and the shape's friction, `particle_vbd_kernels.py:1571-1572, 1867`; XPBD averages the friction, `xpbd/kernels.py:192`). The source fills both as a Newton user does. Per world w, from its scene's draws (`scenes_v5.py:914-916`): E_ref,w is the geometric mean of E over the world's bodies (the rule of `reference_modulus`, `units.py:114-118`); ke_w = max(kappa_w E_ref,w h, max over the world's bodies of `contact_stiffness_floor`) in N/m (`units.py:56`, `scenes.py:35-40`, n_face as `scenes_v5.py:1099`); kd_w = beta_w ke_w dt (`units.py:57`); mu_w = mu_f,w; the three go into the `ShapeConfig` of the world's ground plane and static faces, `kf` keeps Newton's default (today's friction smoothing `friction_epsilon` is a solver option, chapter 6). Per model: `soft_contact_ke` and `soft_contact_kd` are the geometric means of ke_w and kd_w over the worlds, `soft_contact_mu` the mean of mu_w; with W = 1 they equal the world's values. The one difference from today is one ke per world where today's ke = kappa E h was per body (`units.py:56`). How the NIO solver combines the shape and the model values, and what the optimizer's contact token reads, is chapter 6.

Pins. The mask of a pinned body is `pinning.pin_mask(spec, cell_counts, occupancy)`, a bool lattice [nx + 1, ny + 1, nz + 1] (`pinning.py:201-224`), read at `mesh.corner_lattice` into a bool per corner of the body and handed to `pin_corners` (`experiments/nio/builder.py:543-565`); a voxel body passes its occupancy, so an absent corner moves to the nearest present one, as today (`pinning.py:203-205`). `finalize` then derives `free`, `kron` and `ref_corners` from the pins (`experiments/nio/builder.py:573-609`). A hanging body differs from a held one only by its pose, which `sample_scene` has already set (`scenes_v5.py:1033-1036`).

The prescribed motion (F19, closed: Anka, 2026-11-02, chat, "那些manipulation也很重要吧"; v8 and the production configs draw the mixed weights, `configs/prod128_scaled_s73.json:232-245`, `docs/ablation_plan_20261009.md:236`). Newton drives a kinematic particle by writing its position into the state before the step (`example_cloth_twist.py:60-61, 236-246`), and the NIO solver keeps the pinned rows of `state_in` (`experiments/nio/solver.py:87-93, 116-118`). The schedule is the source's, never the solver's or the model's (Anka, 2026-11-02, chat: "manipulation should never be a part of the solver"), as the twist example keeps its rotation data in the example object (`example_cloth_twist.py:206-216`): `_build` makes one `Schedule` per model, flat torch tensors on the device, and keeps it in `schedules`, a `WeakKeyDictionary` from the model to its schedule, so a released model takes its schedule with it. `prescribe(model, state, steps, dt)` looks the schedule up and writes the pinned rows of `state.nio.corner_q` and `corner_qd` in one flat torch expression, with no per-body loop; a model without manipulated bodies has an empty schedule, and `prescribe` writes nothing. The model carries no table for this, and the solver never sees it.

`Schedule`, part one: one row per manipulated body (M rows; today's `Batch.manipulation`, `body_R`, `body_offset`, `batch.py:136-144`), tensors `manipulation_<name>` [M]:

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `body`, `world` | int32, int32 | the `nio:body` row and its world |
| `kind` | int32 | 0 translate, 1 rotate, 2 separate (`pinning.MANIPULATIONS`, `pinning.py:43`); held and hanging add no row |
| `origin`, `rot` | vec3 [m], quat | the body's `pos` and `rot` of `add_nio_body`: world position = origin + rot(x) |
| `translation` | vec3 [m] | translate: amplitude x direction x h; separate: (factor - 1) (c_1 - c_0) along the axis, c_0 and c_1 the rest means of the two groups; rotate: 0 (`pinning.py:284-312`) |
| `axis`, `angle` | vec3, float32 [rad] | rotate: the axis and the full angle; 0 for the other kinds |
| `centre` | vec3 [m] | rotate: the mean of the pinned rest positions |
| `duration` | int32 [steps] | the ramp length, stretched at sampling so that no corner moves faster than `MAX_SPEED` cells per step (`pinning.py:45, 235-276`) |

`Schedule`, part two: one row per pinned corner of a manipulated body (P_m rows; today's `Batch.pin_rest`, `pin_group`, `batch.py:139-140`), tensors `pin_<name>` [P_m]:

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `corner` | int32 | the global `nio:corner` row |
| `rest` | vec3 [m] | the rest position in the body frame (`mesh.corner_lattice` x h) |
| `group` | int32 | 0 or 1 of `pinning.pin_groups` (`pinning.py:147`); separate moves group 1 |
| `manipulation` | int32 | the row of part one |

At manipulation time t (physical steps, per world), with s = smoothstep(t / duration) (`pinning.py:225`): x(t) = centre + R(axis, s angle)(rest - centre) for rotate, and x(t) = rest + s translation (group 1 only for separate) for the other kinds (`pinning.py:284-312`); the world position is origin + rot(x(t)) and the velocity (x(t) - x(t - 1)) / dt (`pinning.py:314-316`). The clock is the Trainer's `steps [W]` (3.5): physical steps since the world's start or its last reset, the pre-roll included (today's `manip_step` continues after the pre-roll, `runner.py:487`); a world the guard resets restarts its clock, as a replacement scene started at 0 today. Before physical step number s the Trainer calls `prescribe(model, state_in, steps + 1, dt)`, so the pins sit at their end-of-step positions while the free corners are solved, the Dirichlet data of implicit Euler; today they moved at `advance`, after the step's queries (`batch.py:391-401`, `step.py:662-666`), one step later.

### 4.6 Pseudo code

The source:

```
class SceneSourceV5                                         # new; the SceneSource protocol of 3.4

__init__(*, config, seed, device)
  library = -> shapes.shape_library(size, seed, cell_range, kind_weights)  (only if config.body_shapes == "voxel")   # shapes.py:409
  meshes = {}                                               # HexMesh cache: cell_counts -> mesh, ("voxel", shape id) -> mesh
  scenes = []                                               # the SceneV5 records of the last batch

train(job, epoch) -> (model, dt)
  W = config.worlds_per_batch
  mix = -> scenes_v5.scene_mix(config, epoch)               # the curriculum mix of the epoch, scenes_v5.py:172
  scenes = []
  for w in range(W):
    scene_seed = -> scenes_v5.epoch_scene_seed(epoch, job.seed * W + w)       # fresh scenes every epoch, scenes_v5.py:185
    scenes.append(-> scenes_v5.sample_scene(seed, scene_seed, config, validation = False, mix = mix))   # scenes_v5.py:873
  return -> _build(scenes)

validation() -> list of (model, dt)
  W = config.worlds_per_batch
  batches = []
  for b in range(config.validation_batches):
    scenes = []
    for w in range(W):
      scenes.append(-> scenes_v5.held_out_scene(seed, b * W + w, config))     # the held-out stream, fixed seeds, the final mix, scenes_v5.py:1129
    batches.append(-> _build(scenes))
  return batches
```

The batch:

```
_build(scenes) -> (model, dt)
  builder = -> ModelBuilderNIO(up_axis = Axis.Y, gravity = config.gravity)    # y up, the ground at y = 0, as today (scenes_v5.py:4-7; builder.py:1482-1486)
  for scene in scenes:                                      # one Newton world per scene
    -> builder.begin_world()                                # builder.py:4553
    for body in scene.bodies:
      mesh = -> _mesh(body)                                 # cache hit, else HexMesh.create_box / create_from_voxels (experiments/nio/hex_mesh.py:362, 331)
      pos = body.position - R(body.quaternion) (h cell_counts / 2)              # lattice corner (0, 0, 0); the centre rule of scenes_v5.py:1212-1215
      vel = 0 if body.pinned else body.velocity             # scenes_v5.py:1214
      k_mu, k_lambda = -> units.lame(E, nu)                 # units.py:18
      index = -> builder.add_nio_body(pos, rot = body.quaternion, scale = 1, vel, mesh, density = rho, k_mu, k_lambda, k_damp = eta)
      if body.pinned:
        mask = -> _pin_mask(body, mesh)                     # pinning.pin_mask at mesh.corner_lattice (pinning.py:201)
        -> builder.pin_corners(index, mask)                 # experiments/nio/builder.py:543
    cfg = -> _shape_config(scene)                           # ShapeConfig(ke, kd, mu of the world, has_shape_collision = False), 4.5
    if scene.static_faces:
      -> builder.add_shape_mesh(-1, mesh = -> _face_mesh(scene.static_faces), cfg)   # builder.py:8081
    -> builder.add_ground_plane(cfg)                        # the world's plane y = 0, body -1 (builder.py:7694)
    -> builder.end_world()                                  # builder.py:4619
  model = -> builder.finalize(device)                       # experiments/nio/builder.py:566
  schedules[model] = -> _schedule(scenes, model)            # the Schedule of 4.5; the corner rows from model.nio.body_corner_start; empty without manipulated bodies
  -> _seed_states(model, scenes)
  -> _soft_contact(model, scenes)                           # the particle-side values: the means over the worlds, 4.5
  self.scenes = scenes
  return model, config.time_step
```

The seeds and the contact constants:

```
_seed_states(model, scenes)                                 # today's Augmenter.initial_states (augment.py:114), in metres
  q = model.nio.corner_q;  qd = model.nio.corner_qd         # [N, 3]: pos + R rest and vel from add_nio_body (experiments/nio/builder.py:273-281)
  for each body b of the batch, in nio:body order:          # build time, Python, as add_nio_body
    generator = torch.Generator(device).manual_seed(body.seed)                 # scenes_v5.py:1205
    d = -> fields.multiscale_field(lattice, shape, generator, rms = perturbation_scale strength DISPLACEMENT_SCALE h)   # m; augment.py:30, 122
    v = -> fields.multiscale_field(lattice, shape, generator, rms = perturbation_scale velocity_dt h / dt)              # m/s; augment.py:126
    d[pinned rows] = 0;  v[pinned rows] = 0                 # augment.py:132-133
    q[rows of b] += R d;  qd[rows of b] += R v              # scenes_v5.py:1215-1216
  model.particle_q, model.particle_qd = trilinear(q, qd) by nio:proxy_cell, nio:proxy_weights     # the rule of update_collision_proxy_kernel (experiments/nio/solver.py:31-51)

_shape_config(scene) -> ShapeConfig                         # the world's contact material, where Newton keeps it (builder.py:785-805)
  kappa, beta, mu_f = scene.contact                         # the scene-stream draws (scenes_v5.py:914-916)
  E_ref = geometric mean of E over the scene's bodies       # the reference_modulus rule (units.py:114)
  ke_floor = max over the scene's bodies of -> contact_stiffness_floor(rho, |g|, h, cells, n_face, config.contact_static_penetration_max)   # scenes.py:35; scenes_v5.py:1099-1100
  ke = max(kappa E_ref h, ke_floor)                         # units.py:56
  return ShapeConfig(ke, kd = beta ke dt, mu = mu_f, has_shape_collision = False)   # units.py:57; builder.py:797-805, 831

_soft_contact(model, scenes)                                # the particle-side values, one per model (sim/model.py:1134-1140)
  model.soft_contact_ke = geometric mean over the worlds of ke_w
  model.soft_contact_kd = geometric mean over the worlds of kd_w
  model.soft_contact_mu = mean over the worlds of mu_w
```

The prescribed motion:

```
prescribe(model, state, steps, dt)                          # before every physical step; the pinned rows of state at the manipulation times steps [W]
  schedule = schedules[model]
  if schedule is empty:
    return
  m = schedule.pin_manipulation                             # [P_m]: row -> manipulation row; the other tensors of the schedule likewise
  t = steps[world[m]]                                       # [P_m], the world's clock
  s = smoothstep(t / duration[m]);  s_prev = smoothstep((t - 1) / duration[m])                        # pinning.py:225
  x = -> _prescribed_positions(rest, group, kind[m], translation[m], axis[m], angle[m], centre[m], s)       # [P_m, 3], body frame
  x_prev = -> _prescribed_positions(rest, group, kind[m], translation[m], axis[m], angle[m], centre[m], s_prev)
  state.nio.corner_q[corner] = origin[m] + rot[m](x)        # one scatter, no host sync
  state.nio.corner_qd[corner] = rot[m](x - x_prev) / dt     # pinning.py:314-316

_prescribed_positions(rest, group, kind, translation, axis, angle, centre, s) -> x   # pinning.py:284-312, flat
  moving = where(kind == separate, group == 1, True)
  x_linear = rest + s moving translation                    # translate and separate
  x_rotated = centre + R(axis, s angle)(rest - centre)      # rotate
  return where(kind == rotate, x_rotated, x_linear)
```

Names without a prefix are methods of `SceneSourceV5`. `scenes_v5.sample_scene`, `held_out_scene`, `scene_mix`, `epoch_scene_seed`, `pinning.pin_mask`, `pinning.face_spec`, `shapes.shape_library`, `contact_stiffness_floor` and `units.lame` exist in the legacy code (`scenes_v5.py:873, 1129, 172, 185`, `pinning.py:201, 123`, `shapes.py:409`, `scenes.py:35`, `units.py:18`) and are borrowed through `_legacy.py` (`experiments/nio/_legacy.py:4-9`); `ModelBuilderNIO.add_nio_body`, `pin_corners`, `finalize`, `HexMesh.create_box` and `create_from_voxels` exist (`experiments/nio/builder.py:190, 543, 566`, `experiments/nio/hex_mesh.py:362, 331`); Newton's `begin_world`, `end_world`, `add_shape_mesh`, `add_ground_plane` and `ShapeConfig` exist (`builder.py:4553, 4619, 8081, 7694, 785`); everything else is new.

### 4.7 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| F18 contact constants | `closed` | per shape and per model, where Newton keeps them: the world's draws on its ground plane and static faces (`ShapeConfig`), the means over the worlds on `model.soft_contact_*` (Anka, 2026-11-02, chat: "do whatever accords with newton's infra"); a `nio:world` table was the alternative | none; chapter 6 decides how the solver combines the two, as every Newton solver does in its kernel |
| F19 manipulations | `closed` | the moving kinds (translate, rotate, separate) are in the main design: the source's `Schedule` of 4.5 and `prescribe` before every physical step, nothing in the solver or on the model (Anka, 2026-11-02, chat: "那些manipulation也很重要吧", "manipulation should never be a part of the solver"); "static", held and hanging only, was the alternative | none; the beam and manipulation tests of `fem_accuracy` measure the data mix, not this choice |

### 4.8 Open questions for Anka

None open. Closed in chat (2026-11-02): F18, the contact constants follow Newton's two placements, per shape and per model (Anka: "do whatever accords with newton's infra"); F19, the moving manipulations are in the main design through `prescribe`, with the schedule in the source and nothing on the model or in the solver (Anka: "那些manipulation也很重要吧", "manipulation should never be a part of the solver"); the three questions of the draft go as recommended (Anka: "the three problem we go as u say"): the sampler is borrowed through `_legacy.py`, bit for bit today's scenes; `worlds_per_batch` = 1 by default with `scene_cells` per world; the scene source owns the validation set, `validation_batches` held-out batches with fixed seeds and the final mix, and `validation_batches` leaves `NIOTrainConfig`, which answers question 1 of 3.8 with "fixed" (decision 59).

## Chapter 5: `VolumetricNIO`

### 5.1 Intent

The host counterpart of an optimizer is the iteration kernel of `SolverVBD` (2.4). Today's learned iteration is `Step.query` (`step.py:239-359`): the modes and the centre deformation of every cell (`physics.py:96-98`, `hex.py:151-161`), the cell frames (`frames.py:101-120`), the gradient input (`step.py:246-252`), the 142 node, 24 edge and 7 conditioning values (`features.py:58-166`), the network `Net` (`network.py:336-551`), the per-cell correction rotated to world axes (`step.py:262-269`), the centroid target of the free bodies from the learned translation head (`step.py:361-447`), the least-squares fusion to a corner displacement (`fusion.py:600-642`), and the history the next iteration reads (`step.py:540-548`). Its step constants come from `Step.prepare` (`step.py:552-599`), its units from `units.material_from_si` (`units.py:24-111`), its parameters from a checkpoint through `rollout.load_network` (`rollout.py:112-150`). Anka calls this network the volumetric NIO (2026-11-03, chat).

`VolumetricNIO` is that iteration as an `NIOOptimizer` (2.4). The code is ported, not borrowed (Anka, 2026-11-03, chat: "b"); the module tree and the parameter names of `Net` stay, so a saved `network_state` loads; the old behaviour stays unless it is a bug (Anka, 2026-11-03, chat: "keep the old behavior unless it's a bug"); the switches become one schema (R3). `bind` reads the chapter 1 tables and builds the model-sized caches and the fusion solver. `initialize` converts the step's SI state to cells and builds the step constants. `iterate` runs the pipeline above on `NIOStateData` and returns the displacement in metres. `commit` writes the history. `reset` clears it per world. Contacts enter in chapter 6: here the contact tokens are empty and the contact terms of the translation head's inputs are zero.

### 5.2 Old and new

| | Today (file:line) | New |
|---|---|---|
| Entry point | `Step.prepare`, `query`, `commit`, called by 24 driver files (R6) | `initialize`, `iterate`, `commit`, called by `SolverNIO` only (`experiments/nio/solver.py:368, 397, 402`) |
| Creation | `Net.from_config(cfg)` and `Step(net, Fusion(), ...)`, four sets of defaults (`network.py:574-600`, `step.py:128-145, 149-230`, `switch_inventory.md:17-18`) | `NIOOptimizer.create("volumetric", solver, config, checkpoint)` (`experiments/nio/optimizer.py:60-63`): one `VolumetricConfig`, one default per field, validated once (5.4) |
| Switches | 164 `TrainConfig` fields, `getattr` defaults in three layers, fills at load (`switch_inventory.md:16-26`) | the kept switches of 5.4; a dropped value is refused by the conversion tool with its reason |
| Units | cells, a `Material` per object (`structs.py:36-64`), SI only in the Newton wrapper (`newton_solver.py:354-355, 379-380`) | SI at the interface (2.4); cells inside, h per body, one reference modulus per world (5.5) |
| Data | the `Batch` (`batch.py:59-144`): grids, edges, flags, material, history, step constants | the `nio:*` tables (1.5), read once in `bind`; the step constants and the history are the optimizer's own tensors (5.5) |
| Frames and features | the `frames` Warp kernel, `node_features`, `edge_features` (`frames.py:101`, `features.py:58, 95`) | the same kernel and the same two chains, copied into `experiments/nio/frames.py` and `features.py` |
| Network | `Net`, `Layer`, `ContactEncoder`, `csr_attention` (`network.py:157-551`, `csr_attention.py:556-581`) | the same classes and parameter names in `experiments/nio/network.py` and `csr_attention.py`; the backward lane race of `backward_rows_kernel` fixed (`csr_attention.py:189-227`; F1 of the correctness review) |
| Output form | squash, unit, cell_norm or global_norm, with the step cap (`network.py:514-551`, `step.py:262-269`) | cell_norm or global_norm; no cap (5.4, 5.7) |
| Gradient input | local or fusion (`step.py:246-252`, `fusion.py:676-711`) | both (F20); the fusion form applies the adjoint of the centroid completion to g on free bodies, g_i - w_i sum_j g_j (F2 of the correctness review, corrected in review round 1 of PR #10, decision 77) |
| Free bodies | the centroid target: Newton step, Picard or the learned head on the contact cells or on all cells, three read-out modes (`step.py:270-277, 361-512`) | the learned head on all cells in `lognorm` mode, as the old code runs it (Anka, 2026-11-03, chat: "just keep old network unchanged"); the contact terms of its inputs are zero until chapter 6; its attention stays within a world (today's batch is one scene; a batch here spans W independent worlds, decision 78) |
| Fusion | `Fusion(solver = "auto", batched)`, five solver classes (`fusion.py:507-592`) | one solve per model: the Kron chain when every body is `kron`, the cuDSS block-diagonal factor otherwise (`experiments/nio/fusion.py`, new); dense on CPU |
| History | carried across physical steps (`step.py:545-547`), cleared only at a body reload or a scene reset (`runner.py:127-129, 652-654`) | invalid at every step start and after the perturbation (`clear_history`), cleared per world by `reset`; the carry was a bug (Anka, 2026-11-03, chat) |
| Contact tokens | `contact.contact_tokens`, 23 channels (`contact.py:70, 826`) | empty [0, 23]; chapter 6 |
| Checkpoint | `network_state`, `config`, `step_cap`; fills at load (`train.py:113-130`, `rollout.py:124-135`) | `legacy_checkpoint.convert` writes the chapter 3 format once; the runtime reads one format (5.4) |
| Capture and compile | `CapturedQuery` and `compile_layers` (`capture.py:24-34`, `network.py:553-571`) | nothing in the optimizer: the caller captures `step` (R7); compile is an implementation option |

### 5.3 Argument list

```
VolumetricNIO(NIOOptimizer)                                  # experiments/nio/volumetric.py; @NIOOptimizer.register("volumetric")
VolumetricNIO.__init__(
    solver,                                                  # the SolverNIO that creates it (experiments/nio/solver.py:177) or binds it (:178)
    *,
    config: VolumetricConfig | dict | None = None,           # 5.4; None = the defaults, or the checkpoint's config
    checkpoint: str | None = None,                           # a chapter 3 checkpoint: the config from ck["config"]["optimizer_options"]["config"],
                                                             # the parameters from ck["optimizer_state"] (experiments/nio/trainer.py:747-765)
)
VolumetricNIO.initialize(data: NIOStateData) -> None         # the hooks of 2.4, signatures unchanged (experiments/nio/optimizer.py:73-88)
VolumetricNIO.iterate(data: NIOStateData, clear_history: bool) -> Tensor      # [N, 3] m, 0 on pinned rows
VolumetricNIO.commit(displacement: Tensor) -> None
VolumetricNIO.reset(world_mask) -> None
VolumetricNIO.bind(solver) -> None

legacy_checkpoint.convert(src: str, dst: str) -> dict        # experiments/nio/legacy_checkpoint.py; python -m experiments.nio.legacy_checkpoint old.pt new.pt
```

Resolution of the configuration: with `checkpoint` the config is the file's, and a `config` argument must equal it (today's `overrides` of `rollout.load_network`, `rollout.py:113, 138`, go: the file says what the weights mean); without a checkpoint the given config, else the defaults. The model must carry the context window the config names: chapter 1 amendment (2026-11-03), `ModelBuilderNIO.finalize` records `nio_context_window` (`experiments/nio/builder.py:146-152`) on the model, and `bind` raises when the two differ.

Not arguments: `translation`, `translation_mode`, `translation_cells` (one path, 5.4); `capture` and `compile_network` (R7, implementation); `max_step_size` and the cap ramp (gone, 5.7); the candidate noise (the Trainer's `Perturbation`, 3.4); the fusion solver options `sparse_max_free`, `max_factors` and the multigrid keywords (`fusion.py:514-531`: implementation constants of a solver that is not ported); `device` (the model's).

### 5.4 Input types

`VolumetricConfig` is new, the schema of R3 for this optimizer: one field per surviving switch, one default each, validated in `__post_init__`, read once in `__init__`; `to_dict` and `from_dict` as `NIOTrainConfig` (3.4). The defaults are the values of the kept arms of 2026-10-16 (`configs/ablation_combo/L2combo_cell_norm_s73.json`, `L3combo_cellnorm_pen3_s73.json`), except `num_layers`, which keeps the legacy default of 1 (question 1, closed).

| Member | dtype, default | Today | Meaning |
|---|---|---|---|
| `hidden_dim`, `num_heads`, `edge_hidden_dim`, `contact_hidden_dim` | int 192, 6, 96, 64 | `config.py:30-32, 40` | the widths W, H, E_h, W_c of 5.5; D = W / H; W_c a multiple of the contact encoder's two heads (review round 1 of PR #11) |
| `num_layers` | int 1 | `config.py:36` | cell-graph layers; 1 is the legacy default, which 66 of the 100 saved configs take; the kept arms set 2 and 3, the one firm architectural gain (`switch_inventory.md:65`), and a converted checkpoint carries its own depth; question 1 closed: default 1 (Anka, 2026-11-03, chat) |
| `context_window` | "face", "ring1" or "ring2", "ring1" | `grid.py:69` | must equal the model's `nio_context_window` |
| `gradient_input` | "local" or "fusion", "local" | `config.py:57` | F20 |
| `correction_direction` | "cell_norm" or "global_norm", "cell_norm" | `network.py:35`, `config.py` | F21; the capped forms are gone |
| `global_norm_source` | "pooled" or "translation", "pooled" | `network.py:45` | with global_norm only (`network.py:380-385`), the config refuses it with cell_norm (review round 1 of PR #11); F21 |
| `cell_norm_start`, `global_norm_start` | float 0.005, 0.005 | `network.py:358, 362` | the fresh network's lengths [cells]; never varied |
| `translation_slots`, `translation_layers` | int 8, 2 | `config.py:221` | the learned translation head, always on, lognorm, all cells |
| `contact_tokens_per_cell` | int 24 | `network.py:345` | the count normaliser of the contact encoder; chapter 6 fills the tokens |

What is not a field any more, and what the conversion tool does with a legacy value:

| Today's switch | Fixed to, or dropped | Why |
|---|---|---|
| `edge_module` | a02; `PairEdge` is not ported | pair lost the beam tests; 0 of the 100 saved configs (`switch_inventory.md:66`) |
| `edge_network`, `edge_encoder_layers`, `edge_update_hidden` | the A02-lite form: update on, one linear 24 to E_h, refinement hidden 96 | 342 of 352 configs (`switch_inventory.md:67-69`) |
| `contact_fusion` | "add" (`network.py:406-408`) | no measured difference; every kept arm uses add (`switch_inventory.md:73`) |
| `contact_pooling`, `contact_query_slots` | mean and max (`network.py:245-255`) | no gain in two runs (`switch_inventory.md:72`) |
| `correction_direction` squash, unit; `max_step_size`, `step_cap_start`, `step_cap_ramp_epochs`, `step_cap_gate_on_validation` | dropped | TODO 9 (`docs/TODO.md:46-51`); R4-A1, A2 (`hard_bounds.md:12-13`) |
| `global_norm_source` query_slots | dropped | 9 of 12 rollouts at epoch 40 (`switch_inventory.md:86`) |
| `learned_translation`, `translation` picard, implicit_contact | the learned head always | the Newton and Picard targets are contact business (TODO 13, `docs/TODO.md:75`); without contacts both equal the inertial centroid (`step.py:464, 498`) |
| `translation_mode` absolute, scaled; `translation_cap_factor`, `translation_scale_max` | lognorm | R4-A3, A4 (`hard_bounds.md:14-15`); scaled 4 of 12 rollouts (`switch_inventory.md:93`) |
| `translation_cells` contact | all | TODO 2 (`docs/TODO.md:20-28`) |
| `translation_step_max`, `translation_step_factor` | not in this chapter | the trust region of the Newton step (R4-A5); chapter 6 |
| `physical_translation_correction`, `bounded_proposal_check` | dropped | inference experiments without a frozen result (`switch_inventory.md:99-100`) |
| `inversion_lambda_factor` | 10, the constant of the chapter 2 objective (E2, `experiments/nio/objective.py:234`) | a legacy switch, 0 = off (`config.py:241-244`); the kept arms carry 10 (`L2combo_cell_norm_s73.json:202`); another saved value is refused |
| `compile_network`, `USE_WARP`, `CUSTOM_OP`, `DETERMINISTIC` | not switches | Warp kernels on CUDA, the torch path is the test reference; compile is implementation |

The legacy checkpoint. `legacy_checkpoint.convert(src, dst)` reads a legacy file (`network_state`, `config`, `step_cap`, `train.py:113-130`), expands the saved config with the legacy defaults of `TrainConfig` (`rollout.py:136`; an absent `gradient_input` is "fusion", `config.py:54-57`, while the new default is "local"), applies the fills of `rollout.load_network` explicitly (`edge_module` from the weight names, `translation_cells` "contact", `correction_direction` "squash" and `translation_mode` "absolute" when absent, `rollout.py:124-135`), refuses an active value of the table above with its reason (a field the saved forms do not read, `max_step_size` and `translation_cap_factor` under cell_norm and lognorm, is dropped and reported: both kept arms still carry them, `configs/ablation_combo/L2combo_cell_norm_s73.json:21, 211`), refuses `inversion_lambda_factor` other than 10 (the constant of the chapter 2 objective, `experiments/nio/objective.py:234`; `config.py:241-244`: the weights were trained against another energy), maps the rest onto `VolumetricConfig`, adapts the shapes as `adapt_state_dict` does (the token encoder's columns zero-padded to 23, a translation read-out of another width dropped and reported, `network.py:620-659`), and writes the chapter 3 format (`experiments/nio/trainer.py:747-765`): `optimizer_state` = the adapted state dict, `config` = an `NIOTrainConfig` dict with `optimizer = "volumetric"` and the `VolumetricConfig` under `optimizer_options["config"]`, `epoch` 0, `updates_done` 0, `best_selection` None, `torch_optimizer_state` {}, `initialized_from` = the source path and the dropped keys. The converted file enters through `checkpoint` (5.3: the file's config is adopted) or through the Trainer's `init_from` (3.3), which loads the parameters into the optimizer the caller configured and adopts nothing (`experiments/nio/trainer.py:767-779`): the caller copies the file's `optimizer_options` into its `NIOTrainConfig`; a strict `load_state_dict` fails loudly on another depth, and a same-shaped mismatch (`gradient_input`) does not, so `checkpoint` is the safe route. A legacy run cannot `resume`: its AdamW state and its epoch count have another meaning. The checkpoints that convert are the capless arms of 2026-10-14 and later; v8 and everything before (squash, absolute, contact cells) do not, which TODO 2 and TODO 9 accepted.

### 5.5 Data structures on the optimizer

The module tree, the parameter names of `Net` (W = `hidden_dim`, H = `num_heads`, D = W / H, E_h = `edge_hidden_dim`, W_c = `contact_hidden_dim`; a saved `network_state` loads by these names):

| Submodule | Parameters, shapes | Today |
|---|---|---|
| `contact_encoder` | `token_encoder` 23 to W_c to W_c; `attention_norm`; `qkv` [3 W_c, W_c]; `out_projection` [W_c, W_c]; `ffn_norm`; `ffn` W_c to 4 W_c to W_c; `pool_projection` [16, 2 W_c], zero-init | `ContactEncoder` (`network.py:157-245`) |
| `node_encoder`, `contact_projection` | 142 to W to W; [W, 17] | the "add" form (`network.py:406-408`) |
| `edge_encoder` | one linear [E_h, 24] | A02-lite (`network.py:416-420`) |
| `condition_encoder` | 7 to W to W | `network.py:424` |
| `layers.k`, k < `num_layers` | `attention_norm`, `ffn_norm`; `qkv` [3 W, W]; `edge_bias` [H, E_h]; `edge_val` [W, E_h]; `out_projection` [W, W]; `ffn` W to 4 W to W; `film` [4 W, W], zero-init; `edge_update` (2 W + E_h) to 96 to E_h, last zero-init | `Layer` (`network.py:271-317`) |
| `output_norm`, `correction_head` | LayerNorm W; [21, W], zero-init | `network.py:431-432` |
| `step_head` | [1, W], zero weights, bias log(`cell_norm_start`); cell_norm only | `network.py:433, 441-444` |
| `norm_head` | [1, W], zero weights, bias log(`global_norm_start`); global_norm with the pooled source only | `network.py:453-456` |
| `translation` | `GlobalTranslation(W, H, translation_slots, translation_layers, mode = "lognorm", norm_column)`: `hidden_projection` [W, W], `kin_projection` [W, 18], `token_norm` (LayerNorm W), `slot_query` [slots, W], `slot_body` [W, 9], `pool_kv` [2 W, W], `pool_out` [W, W], `layers.k` for k < translation_layers (`SlotLayer`: `attention_norm`, `qkv` [3 W, W], `out_projection` [W, W], `same_body_bias` scalar, `ffn_norm`, `ffn` W to 4 W to W), `read_query` [W], `read_body` [W, 9], `read_norm`, `read_kv` [2 W, W], `read_out` [W, W], `read_same_bias` scalar, `output_norm`, `head` [4 or 5, W] zero-init with bias log(start) on the length and norm columns; every Linear with its bias, every LayerNorm with weight and bias: 133 keys for the L2 arm, 155 for L3 (Astra's state-dict comparison, review round 1 of PR #10) | `global_translation.py:148-157, 182-243`; `norm_column` = (`global_norm_source` == "translation") |

No buffer: the `step_cap` buffer goes with the caps (`network.py:396-398`).

Caches of `bind`, from the model (B bodies, N corners, C cells, E edges, W worlds; every tensor on the model's device):

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `corner_body`, `hex_body`, `hex_corners` | int64 [N], [C], [C, 8] | `nio:corner_body`, `nio:hex_body`, `nio:hex_corners` (1.5) |
| `edges`, `edge_offsets`, `edge_rest` | int64 [2, E], int64 [C+1], float32 [E, 3] cells | `nio:edge_src`, `dst`, `rest`; the offsets from `dst`, which is sorted (1.5) |
| `corner_lattice`, `lattice_shape` | int64 [N, 3], int64 [B, 3] | `nio:corner_lattice`, `nio:body_lattice_shape` (1.5): the Kron chain's padded lattices and its gather and scatter maps (`fusion.py:395-430`) |
| `pinned` | bool [N] | `nio:corner_inv_mass` == 0 |
| `token_offsets` | int64 [C + 1] | zeros: the contact encoder's row offsets without tokens (`network.py:202-207`) |
| `flags` | float32 [C, 14] | the six exposed faces of the cell (`nio:hex_exposed`) and its eight pinned corners (`pinned[hex_corners]`), the layout of `batch.py:221` and `grid.py:128` |
| `h` | float32 [B], gathered to [N] and [C] | `nio:body_h` [m] |
| `mass` | float32 [N] | the physical lumped mass of every corner, pinned ones included: density h^3 x (cells sharing the corner) / 8 from `hex_corners` and `nio:body_density` (chapter 1, `_lumped_corner_mass`); today's head reads every corner's mass (`physics.py:177-196`), and `nio:corner_mass` is 0 on pinned corners (`experiments/nio/builder.py:559-563`), which would move the centroids, the log-mass input and make an all-pinned body's centroid 0 / 0 (decision 79) |
| `centroid_weight`, `cells_per_body` | float64 [N], float32 [B] | m_i / M_b per corner (the weights of `_centroid`, the head's kinematics) and the cells per body (the divisor of the per-body RMS and means: `features.seg_rms`, `network.segment_mean`), with the zero contact channels of the kinematics and log1p(cells): constants of the model kept by `bind` (review round 1 of PR #11: nothing of them is rebuilt per iteration) |
| `free`, `kron`, `ref_corners`, `body_world` | bool [B], bool [B], int64 [B, 3], int64 [B] | `nio:body_free`, `kron`, `ref_corners`, `world` |
| `mu_norm` | float32 [B] | per world: exp of the mean of log `nio:body_k_mu` over the world's bodies, gathered per body; today's scene rule (`units.py:114-117`; Anka, 2026-11-03, chat: "a") |
| `force_scale` | float32 [N] | mu_norm h^2 per corner (`units.py:147-149`) |
| `lam`, `eta_mu`, `rho_h2_mu`, `E` | float32 [B] | k_lambda / k_mu, k_damp / k_mu, density h^2 / k_mu, and E = k_mu (3 k_lambda + 2 k_mu) / (k_lambda + k_mu): the dt-free parts of the conditioning (`units.py:94-96, 120-134`) |
| `ke_w`, `kd_w`, `mu_w` | float32 [B] | the contact material of the body's world, read from the world's shapes (`shape_material_ke`, `kd`, `mu` by `shape_world`; chapter 4, 4.5); 0 when the world has no shape |
| `hist_grad`, `hist_update` | float32 [C, 7, 3] | the history (`batch.py:100-101`); zero at bind |
| `hist_valid` | bool [B] | `batch.py:102`; False at bind |
| `hc` | `HexConstants` | Gq [8, 8, 3], weights [8], P_modes [7, 8], Gamma [8, 9, 21] on the device (`hex.py:120-138`) |
| `segments` | `Segments`: W and P ints, `body_world` int64 [B], `world_slots` int64 [W, P], `slot_valid` bool [W, P], `slot_pos` int64 [S], `same` bool [W, P, P], `read_same` bool [B, P] | the per-world layout of the translation head's attention: W the worlds that have bodies, P = translation_slots x the most bodies in one world, S = B x translation_slots; built once from `body_world` (decisions 78 and 82); review round 1 of PR #11: the slot layers and the read-out run batched over the worlds on this padded layout, because a score mask alone let a non-finite key or value of one world reach every softmax row |
| `fusion` | `KronChain` or `BlockSparse` | the solver of the model (below); `bind` releases the previous `BlockSparse` factor before it builds the next one, and `__del__` releases the last (cuDSS memory outside torch's allocator: `fusion.py:288-296, 475-479`, `batch.py:252-268`) |

Step constants of `initialize`, in cells and steps (dt = `data.dt`):

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `X`, `V`, `Y` | float32 [N, 3] | `corner_q_prev` / h, `corner_qd_prev` dt / h, `inertia` / h (`newton_solver.py:354-355`) |
| `m_Y`, `m_prev` | float32 [C, 7, 3] | the modes of Y and X (`step.py:562-564`) |
| `R_ref` | float32 [B, 3, 3] | `reference_rotation(X, ref_corners)` (`grid.py:453-465`) |
| `mass_norm`, `M_tot` | float32 [N], [B] | mass / (mu_norm h dt^2): today's `corner_mass` (`physics.py:177-180`, `units.py:95, 137-139`); its sum per body (`physics.py:183-186`), log(max(M_tot, 1e-12)) is a head input (`step.py:101`) |
| `g_w` | float32 [B, 3] | `model.gravity[world]` dt^2 / h: gravity in cells per step (`units.py:97`) |
| `c_n`, `cdot_n`, `c_rig` | float32 [B, 3] | the mass-weighted centroids of X and V, float64 sums (`step.py:568-569`, `physics.py:188-196`); c_rig = c_n + cdot_n + g_w, today's inertial target without a contact force (`step.py:404`); not centroid(Y): Y's pinned rows are frozen at X (`step.py:560-561`), so the two differ on a pinned body |
| `cond` | float32 [B, 7] | log1p(lam), log(rho h^2 / (k_mu dt^2)), log1p(\|g\| dt^2 / h), log1p(eta / (k_mu dt)), log1p(kappa), beta, mu_f with kappa = ke_w / (E h), beta = kd_w / (ke_w dt) where ke_w > 0 and 0 otherwise; kappa, beta and mu_f are 0 for a world without a shape, as today's `Material` stores them (`units.py:35-37, 102, 130`); g = `model.gravity[world]` (`units.py:94-103, 120-134`) |

Per iteration (the layouts the network reads; `structs.py:198-218`):

| Tensor | dtype, shape | Meaning |
|---|---|---|
| `x`, `g` | float32 [N, 3] | the iterate / h; minus `corner_forces` / `force_scale`, pinned rows 0: today's +grad in normalised units (`step.py:249`, the sign rule of 2.4) |
| `m_c`, `F_c`, `R` | float32 [C, 7, 3], [C, 3, 3], [C, 3, 3] | the modes, the centre deformation, the frames (`hex.py:151-161`, `frames.py:101-120`) |
| `g_m` | float32 [C, 7, 3] | local: 2 modes of g (`step.py:250`); fusion: `project_gradient(g)` (`fusion.py:676-711`) |
| `node`, `edge_attr`, `tokens` | float32 [C, 142], [E, 24], [0, 23] | six packed 21-blocks, 14 flags, log rms, hist_valid (`features.py:58-92`); rest offset, centre offset, R^T R, R^T F (`features.py:95-116`); the sender block of the legacy "pair" edge module is not built: the A02 network never read it (`step.py:224`, `features.py:122`; decision 83); no tokens (`contact.py:70`) |
| `out` | corr [C, 7, 3], step [C] or log_norm [B], hidden [C, W] | `NetOutput` (`structs.py:212-218`) |
| `kin`, `body_kin` | float32 [C, 18], [B, 9] | the head's kinematics in the body frame (`global_translation.py:77-78`, `step.py:82-125`): the contact entries (picard, token counts) are 0 |
| `c_t`, `dm`, `dF`, `d` | [B, 3], [C, 7, 3], [C, 8, 3, 3], [N, 3] | the centroid target, the world modes, `modes_to_gauss(dm)` (`hex.py:169-171`), the displacement in cells |

The fusion (`experiments/nio/fusion.py`, new; the maths of `fusion.py:1-33`). K_b = B^T W B is one constant matrix per body on the unit lattice, assembled from `hex_corners` and Gq (`fusion.py:224-239`); the pinned corners are removed (Dirichlet, `fusion.py:90-100`). `KronChain`, when every body is `kron`: the 1D stiffness and mass factors per axis of every body, padded to the largest side, generalised eigenvectors, a pointwise division, the zero eigenvalue of a free body inverted as 0 (`fusion.py:102-194, 388-454`). `BlockSparse` otherwise: the free systems of all bodies in one block-diagonal CSR, a free body with its reference corner fixed, one cuDSS factorisation per model through nvmath (`fusion.py:455-505, 241-256`). `Dense` on CPU (`fusion.py:364-386`), the test reference. Every solve is an autograd Function whose backward is the same solve (`fusion.py:258-269`). Both solvers run under the caller's CUDA-graph capture of `step` (R7; question 2 closed, Anka, 2026-11-03, chat: "both"): the Kron chain's pointwise division and the cuDSS solve phase. Today's capture records the whole iteration and falls back to eager on any failure (`capture.py:86-121`, `newton_solver.py:363-366`), so a captured cuDSS solve is not demonstrated yet; a test of the implementation captures `step` on each path, and a failure there is a finding to report, not a fallback. The two public operations: `fuse(dF, c_x, centroid_target) -> d` [N, 3] and `project_gradient(g) -> [C, 7, 3]` (5.6). `fuse` completes a free body's centroid with I - 1 w^T on the shape solution (w_i = m_i / M, physical masses, `fusion.py:664-672`); `project_gradient` applies the adjoint of that completion, I - w 1^T (g_i - w_i sum_j g_j), to the gradient before the solve: the right-hand side then sums to zero per body, the solve does not depend on the gauge, and the result equals autograd through `fuse` (decision 77; today's plain mean, `fusion.py:683-690`, is the adjoint of a uniform-weight completion, and the draft's mass-weighted mean was the completion itself, which K cannot absorb). The free systems need a body whose corner-incidence graph is connected (chapter 1, amended in this round): one fixed reference corner then leaves no null mode in `BlockSparse`, and the Kron chain's one zero eigenvalue per axis is the translation. `BlockSparse.free` releases the cuDSS factor; `bind` calls it on the previous solver before it builds the next, `__del__` calls it too, and a failed construction leaves no factor behind (today: `fusion.py:288-296`, `batch.py:252-268`). The learned iteration has no host synchronisation: today's head compacts the bodies with tokens through `nonzero` on every forward (`global_translation.py:262-268`, the capture blocker of `docs/TODO.md:29-31`); with all cells every body is active, so `bind` builds the segment ids, the slot layout and the per-world masks once and the forward is static (decision 82). The test of the implementation captures the complete iteration (features, network, head, fusion) on each fusion path. The multigrid (`multigrid.py`) is not ported (Anka, 2026-11-03, chat: "a").

### 5.6 Pseudo code

The optimizer:

```
class VolumetricNIO(NIOOptimizer)                           # experiments/nio/volumetric.py, @NIOOptimizer.register("volumetric")

__init__(solver, *, config=None, checkpoint=None)
  -> NIOOptimizer.__init__(solver)                          # nn.Module.__init__ first: a child module cannot be registered before it (experiments/nio/optimizer.py:66-70); SolverNIO calls bind afterwards (I1)
  if checkpoint is not None:
    ck = torch.load(checkpoint)
    saved = -> VolumetricConfig.from_dict(ck["config"]["optimizer_options"]["config"])
    if config is not None and config != saved:
      raise ValueError                                      # no override: the file says what the weights mean
    config = saved
  self.config = config or VolumetricConfig()
  self.fusion = None
  -> _build_modules(config, device = solver.model.device)   # the module tree of 5.5, network.py's classes under the same names, on the model's device (the framework moves no parameter)
  if checkpoint is not None:
    -> load_state_dict(ck["optimizer_state"])               # strict

bind(solver)                                                # the caches of 5.5; never parameters
  model = solver.model
  if model.nio_context_window != config.context_window:
    raise ValueError
  -> _read_tables(model)                                    # corner_body, hex_body, hex_corners, corner_lattice, lattice_shape, edges, edge_rest, pinned, flags, h, free, kron, ref_corners, body_world
  -> _check_materials(model)                                # density > 0, k_mu > 0, k_lambda >= 0 per body, else raise: a body of density 0 (chapter 1: every corner kinematic) has no centroid weight, no inertia group and no mass to log (review round 1 of PR #11, R11-3)
  -> _check_connected(hex_corners, corner_body)             # every body's corner-incidence graph is connected (chapter 1 amendment); else raise
  -> _edge_offsets                                          # CSR from the sorted dst, as grid.cell_graph gave it (grid.py:88)
  token_offsets = zeros [C + 1]                             # no tokens (network.py:202-207)
  mass = -> _lumped_mass(hex_corners, density, h)           # physical, pinned corners included (physics.py:177-180; decision 79)
  centroid_weight = mass / M_body;  cells_per_body = cells of every body   # constants of the model: the centroid weights and the per-body divisors (review round 1 of PR #11)
  -> _units(model)                                          # mu_norm per world, force_scale, lam, eta_mu, rho_h2_mu, E, g_w; ke_w, kd_w, mu_w from the world's shapes, 0 without a shape
  -> _segments(body_world, config.translation_slots)        # the head's per-world slot and read-out masks, static (decisions 78, 82)
  hist_grad, hist_update = zeros [C, 7, 3];  hist_valid = False [B]
  if fusion is not None:
    -> fusion.free()                                        # the previous model's cuDSS factor (fusion.py:288-296)
  if every body is kron:
    fusion = -> fusion.KronChain(hex_corners, corner_lattice, lattice_shape, pinned, free, corner_body, mass, hc)   # fusion.py:388-430
  else:
    fusion = -> fusion.BlockSparse(hex_corners, pinned, free, ref_corners, corner_body, mass, hc)   # fusion.py:455; Dense on CPU; no kept row (every corner pinned): no factor, the solve is 0; a failed plan or factorisation frees its cuDSS object before the error (review round 1 of PR #11)
```

The hooks:

```
initialize(data)                                            # a new physical step: the step constants of 5.5
  X = data.corner_q_prev / h;  V = data.corner_qd_prev dt / h;  Y = data.inertia / h
  m_Y = -> hex.modes(Y[hex_corners]);  m_prev = -> hex.modes(X[hex_corners])         # step.py:562-564
  R_ref = -> reference_rotation(X, ref_corners)             # grid.py:453
  mass_norm = mass / (mu_norm h dt^2);  M_tot = sum of mass_norm per body       # physics.py:177-186
  log_m = log(max(M_tot, 1e-12))                            # the head's mass input, a step constant (step.py:101)
  c_n = -> _centroid(X);  cdot_n = -> _centroid(V)          # physics.py:188; step.py:568-569; the physical masses
  c_rig = c_n + cdot_n + g_w                                # the inertial target without a contact force (step.py:404), not centroid(Y)
  cond = -> _conditioning(dt)                               # units.py:120, the seven groups; kappa = ke_w / (E h); beta = kd_w / (ke_w dt) where ke_w > 0, else 0; no floor between the inputs and the channels (review round 1 of PR #11)

iterate(data, clear_history) -> d [N, 3] m
  if clear_history:
    hist_valid[:] = False;  hist_grad[:] = 0;  hist_update[:] = 0   # the carry across steps was a bug (Anka, 2026-11-03, chat); the flag alone leaves NaN x 0 = NaN in the features (features.py:85-86)
  x = data.corner_q / h
  g = -data.corner_forces / force_scale;  g[pinned] = 0     # +grad in normalised units (step.py:249)
  m_c = -> hex.modes(x[hex_corners]);  F_c = -> hex.center_deformation(m_c)           # physics.py:96
  R = -> frames.frames(F_c, R_ref[hex_body])                # the Warp kernel, detached (frames.py:101)
  if config.gradient_input == "local":
    g_m = 2 -> hex.modes(g[hex_corners])                    # step.py:250
  else:
    g_m = -> fusion.project_gradient(g)                     # fusion.py:676, with the mass-weighted mean removed on free bodies (F2)
  node = -> features.node_features(R, m_c, m_Y, m_prev, g_m, hist_grad, hist_update, hist_valid, flags, hex_body, B)   # features.py:58
  edge_attr = -> features.edge_features(edges, edge_rest, R, F_c, centre = mean of x over the cell's corners)   # features.py:95-116; no sender block (decision 83)
  out = -> _forward(node, edge_attr, cond, tokens = empty [0, 23], token_offsets, edges, edge_offsets, hex_body)   # network.forward on this module: Net._forward, network.py:501-538
  c_x = -> _centroid(x)                                     # physical masses, float64 sums (physics.py:188-196)
  c_t, norm_column = -> _centroid_target(x, c_x, out.hidden)                                       # the learned head, every body
  if config.correction_direction == "global_norm":
    log_norm = norm_column if config.global_norm_source == "translation" else out.log_norm         # step.py:258-264
    dm = R (exp(log_norm)[hex_body] out.corr)               # step.py:265
  else:
    dm = R (out.step out.corr)                              # cell_norm: unit direction x exp(step head) (step.py:268)
  d = -> fusion.fuse(-> hex.modes_to_gauss(dm), c_x, centroid_target = c_t)      # fusion.py:600; pinned rows 0; free bodies completed to c_t
  self._g_world = g_m, detached
  return d h                                                # metres

commit(displacement)                                        # the applied displacement, 0 in the rows the solver zeroed
  hist_grad = _g_world with its non-finite cells set to 0   # the row-guard rule of 2.6 on the history, so a rejected iteration cannot poison the next
  hist_update = -> hex.modes((displacement / h)[hex_corners])                       # the achieved modes (step.py:343, 546)
  hist_valid[:] = True                                      # step.py:547

reset(world_mask)
  bodies = body_world in the masked worlds
  hist_valid[bodies] = False;  hist_grad and hist_update of their cells = 0         # runner.py:652-654, per world
```

The centroid target and the fusion:

```
_centroid_target(x, c_x, hidden) -> (c_t [B, 3], norm_column [B] or None)          # step.py:361-447, lognorm, all cells
  picard = 0 [B];  counts = 0 [C]                           # sum of active ke over M, tokens per cell: chapter 6
  kin, body_kin = -> _translation_features(x, V, Y, c_x, c_rig, picard, counts, M_tot)   # step.py:82-125, in the body frame R_ref; log(max(M_tot, 1e-12))
  raw = -> translation.forward(hidden, kin, hex_body, body_kin, free, segments)             # global_translation.py:245; [B, 4] or [B, 5]; the slot layers and the read-out attend within one world (decision 78), no compaction (decision 82), batched over the worlds on the padded [W, P] layout of segments, so a non-finite world never reaches another's softmax (review round 1 of PR #11)
  if config.global_norm_source == "translation":
    norm_column = raw[:, -1];  raw = raw[:, :-1]             # step.py:427-429
  else:
    norm_column = None
  direction = raw[:, :3] / sqrt(|raw[:, :3]|^2 + eps^2)      # LOGNORM_DIRECTION_EPS (step.py:54, 437-438), gate A7
  t = R_ref (exp(raw[:, 3]) direction);  t[not free] = 0     # step.py:439-444
  return c_x + t, norm_column

fusion.fuse(dF, c_x, centroid_target) -> d [N, 3]           # experiments/nio/fusion.py, from fusion.py:600-674
  rhs = sum over the Gauss points of w_q dF_q Gq, scattered to the corners        # fusion.py:594-598, 654-659
  d = -> solve(rhs)                                         # pinned rows 0; a free body: the translation-free shape solution
  if centroid_target is not None:
    c_d = -> _centroid(d)
    d = d + (centroid_target - c_x - c_d)[corner_body]  (rows of free bodies only)   # eq. 7.21 (fusion.py:664-672)
  return d

fusion.project_gradient(g) -> [C, 7, 3]                     # fusion.py:676-711
  g = g - w (sum of g over the body's rows)  (rows of free bodies only; w_i = m_i / M, physical masses)   # the adjoint of fuse's completion, (I - 1 w^T)^T = I - w 1^T: the RHS sums to zero per body (F2, decision 77)
  z = -> solve(g)
  return Gamma^T W B z per cell                             # fusion.py:694-695
```

The conversion tool:

```
legacy_checkpoint.convert(src, dst) -> dict                 # experiments/nio/legacy_checkpoint.py
  ck = torch.load(src)                                      # network_state, config, step_cap (train.py:113-130)
  saved = dict(ck["config"])
  -> _legacy_fills(saved, ck["network_state"])              # rollout.py:124-135, written out
  for key, value in saved:
    if value is a dropped choice of 5.4:
      raise ValueError(reason)
  config = -> VolumetricConfig.from_legacy(saved)           # the migration table of 5.4
  state = -> _adapt_state(ck["network_state"], config)      # network.adapt_state_dict's rules (network.py:620-659)
  out = {"optimizer_state": state, "config": NIOTrainConfig(optimizer = "volumetric", optimizer_options = {"config": config}).to_dict(),
         "epoch": 0, "updates_done": 0, "best_selection": None, "torch_optimizer_state": {}, "initialized_from": {src, dropped keys}}
  torch.save(out, dst)
  return out
```

Names without a prefix are methods of `VolumetricNIO`. `hex.modes`, `center_deformation`, `modes_to_gauss`, `reference_rotation`, `frames.frames`, `features.node_features`, `edge_features`, `Net._forward`, `GlobalTranslation.forward`, `adapt_state_dict` and the fusion maths exist in the legacy code (`hex.py:151, 159, 169`, `grid.py:453`, `frames.py:101`, `features.py:58, 95`, `network.py:501, 620`, `global_translation.py:245`, `fusion.py:102, 388, 455, 594, 676`) and are copied into `experiments/nio/`; `NIOOptimizer.register`, `create`, the hooks, `SolverNIO`, `NIOTrainConfig` exist (`experiments/nio/optimizer.py:46, 60, 73-88`, `experiments/nio/solver.py:163`, `experiments/nio/trainer.py:50`); everything else is new.

### 5.7 Hard gates

Every clamp, cap, cut-off and binary gate on this optimizer's path (R4: no hard bound on a physical quantity without a natural bound; Anka, 2026-11-03, chat: "we have to be very careful with hard gate"). The numbers are the audit's (`hard_bounds.md:10-37`).

| # | Gate | Where today | Limits | Status |
|---|---|---|---|---|
| A1 | per-cell step cap 0.05 x sigmoid, ramped | `network.py:537`, `train.py:95-100` | the correction length of squash and unit | gone with the forms (TODO 9) |
| A2 | squash raw / sqrt(1 + \|raw\|^2) | `network.py:551` | the norm of the 21-vector | gone |
| A3 | learned translation cap 4 x step cap | `step.py:441-442` | the shift per iteration in absolute mode | gone with absolute |
| A4 | scaled range s in (0, 2) | `step.py:431` | the Newton step scale | gone with scaled |
| A5 | Newton trust region max(1 cell, 2 x inertial) | `step.py:499-508` | the contact Newton centroid step | not on this path (no Newton step without contacts); chapter 6, after the R4-M probe |
| A6 | bounded proposal check | `proposal_check.py:156` | the whole proposal | gone |
| A7 | direction floors eps 1e-3 | `network.py:39, 43`, `step.py:54` | not a bound: below \|raw\| = 1e-3 the output fades to 0 instead of keeping unit length | kept unchanged in cell_norm, global_norm and lognorm; probe (decision 76): the 192 `bench/` states, pass A1 (cleared history) and pass A2 (the driver's history) of `bench/tier_states.py:25-27, 78-82`, iterations 1 and 8, the first converted checkpoint with its own config, contacts off; cell_norm: the share of cells with \|raw\| < eps; global_norm: the share of bodies with RMS(raw) < eps (`network.py:329-333, 519`); lognorm: the share of free bodies with \|raw_dir\| < eps; per state class |
| B1 | node feature clip +-10 body-RMS | `features.py:84-86` | the gradient, previous gradient and previous update blocks | kept unchanged; probe (decision 76): the same run as A7, the saturated share of components and of cells per block (gradient, previous gradient, previous update), passes A1 and A2 (A1 makes the history blocks trivially 0), per state class (`hard_bounds.md:119`) |
| B2, B3 | token clips | `contact.py:863, 873` | the contact tokens | chapter 6 |
| hist_valid | binary: the history blocks x 0 or 1 | `features.py:77-89` | what the network sees of the history | kept; set by `clear_history`, `reset`, `commit`; the buffers are zeroed with the flag (NaN x 0 = NaN otherwise, `features.py:85-86`) |
| history finite | binary: a cell whose gradient is not finite at `commit` stores 0 in `hist_grad` | `experiments/nio/volumetric.py` (`commit`) | the history buffers (NaN x 0 = NaN otherwise, `features.py:85-86`) | kept (decision 82); listed in review round 1 of PR #11 |
| row guard | non-finite displacement row -> 0 | `experiments/nio/solver.py:398-399` | NaN and overflow only | chapter 2 (decisions 29, 36) |
| inversion | lambda = 10 x max(mu, lambda) at J <= 0 | `experiments/nio/objective.py:101-103`, `physics.py:67-75` | the energy at inverted Gauss points | chapter 2 (E2) |
| centroid completion | c(x + d) = c_t exactly for a free body | `fusion.py:664-672` | the network cannot move a free body's centre of mass except through the head | kept (by construction) |
| translation removal | the adjoint of the centroid completion applied to g before the fusion solve | `fusion.py:683-690` | the input of the fusion gradient form | kept, in the adjoint form g_i - w_i sum_j g_j (F2, decision 77) |
| F | numerical floors: RMS floor 1e-12 (`features.py:19, 40`), frames 12 Jacobi sweeps stopping at 1e-7 x trace with negative eigenvalues clipped to 0, 6 polar steps with the determinant floored at 1e-30, tie eps 1e-4 (`frames.py:17-19, 48-66, 79`), frame normalisation 1e-12 (`grid.py:461-463`), softmax 1e-12 (`network.py:102`), the masked attention score -1e30 (`global_translation.py:79, 128`), LayerNorm eps 1e-5, total mass floor 1e-12 before its log (`step.py:101`), centroid mass 1e-300 (`fusion.py:666`); the conditioning has none: kappa = ke / (E h), beta = kd / (ke dt) or 0 without a shape (two 1e-30 clamps of the first implementation, absent from the legacy, removed in review round 1 of PR #11) | round-off, ties and masks | kept |
| multigrid | 8 V-cycles, rtol 1e-5 | `multigrid.py:199-200` | the solve accuracy of voxel bodies | gone with the multigrid (Kron and cuDSS are exact) |
| G1, D3 | gradient clip 1.0 with the isfinite gate; the world guard 1e6 x floor | `experiments/nio/trainer.py:470-471, 580, 630` | the parameter update; the training states | chapter 3 (decisions 45, 48), listed for completeness |

### 5.8 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| F20 gradient input | `gradient_input` | "local": 2 P_modes on the corner gradient, no solve, the rule for new configs since 2026-10-10 (`config.py:54-57`); "fusion": the gradient projected through K^-1, one solve per iteration, with F2 in the adjoint form (`fusion.py:676-711`, decision 77) | none measured so far (`switch_inventory.md:74`); one arm of each from a converted checkpoint, same data |
| F21 correction form | `correction_direction`, `global_norm_source` | "cell_norm": a length per cell, exp of the step head, the working choice; "global_norm" with "pooled": one length per body from the mean embedding; "global_norm" with "translation": the length from the translation read-out's extra column | TODO 12 (`docs/TODO.md:64-73`): the per-cell cooled point at epoch 40 and the global forms at epoch 60 |
| F22 history across steps | `closed` | invalid at every step start and after the perturbation; no switch for the old carry (Anka, 2026-11-03, chat: "that is a wrong behavior! keep the old behavior unless it's a bug!") | none |
| F23 free bodies without contacts | `closed` | the learned head runs on all cells with the contact terms of its inputs at zero, as the old code (Anka, 2026-11-03, chat: "just keep old network unchanged"); the alternative was the inertial centroid with the head idle until chapter 6 | none; the free-fall momentum drift is a diagnostic of the contacts chapter (TODO 13, `docs/TODO.md:75`) |

### 5.9 Open questions for Anka

None open. Closed in chat (2026-11-03): (1) `num_layers` defaults to 1, the legacy default (`config.py:36`), not to the 2 of `L2combo_cell_norm` (12 of 12 eligible at epoch 60, `switch_inventory.md:83`) or the 3 of `L3combo_cellnorm_pen3` that the draft offered (Anka: "default 1"; the table row of 5.4; decision 74); (2) both fusion solvers, the Kron chain and the cuDSS block-diagonal factor, run under the caller's CUDA-graph capture (R7), verified by a test of the implementation on each path (Anka: "both"; the fusion paragraph of 5.5; decision 75); (3) the two probes of 5.7 (A7, B1) run on the `bench/` states with the first converted checkpoint before chapter 6 starts (Anka: "ok"; the status rows of 5.7; decision 76). Review round 1 of PR #10 (Astra, 2026-11-04, 17 comments) changed 5.2 to 5.8 in place and amended chapters 1 and 2; the list is in `decisions.md` (P10-1 to P10-17, decisions 77 to 82). Implemented in PR #11 (2026-11-04): the parity with `Step.query`, the capture of `step` on both fusion paths, the per-world head and the conversion are tests (`experiments/nio/tests/test_volumetric.py`, `test_fusion.py`, `test_legacy_checkpoint.py`); the A7 and B1 probes (decision 76) wait for a converted checkpoint and the bench states.
