# NeIO design

- Purpose: the Neural Intrinsic Optimizer (NeIO) as a Newton solver, stage 1: NeIO rigid, NeIO deformable and their coupling, inference only. One chapter per component, written before the code.
- Inputs: `inputs/prior-work.md` (the study, with the two source checkouts of the networks), `decisions.md` (D1 to D16, H1), `inputs/tests-and-hooks.md` (tests, demos, training hooks, risks). Code: this repository at 95674b470.
- Pseudo code convention: structured statements with real function names. Names that exist today are written as they are; names that do not exist yet carry (new) in the sentence under the block. Comments stand after #.
- Citations: Newton files by name (`solver_vbd.py`, `rigid_vbd_kernels.py`, `particle_vbd_kernels.py`, `solvers/solver.py`). The files of the two source checkouts are cited as "deformable source" and "rigid source" with their path under the package root.
- Status: chapters 1 to 3 drafted 2026-11-24 after a chat grill with Anka. Nothing implemented.

## Chapter 1: `SolverNeIO`, the API and the step

### 1.1 Intent

Newton's `SolverVBD` is the model. `step(state_in, state_out, control, contacts, dt)` (`solver_vbd.py:2361-2368`) runs detection, then `_initialize_rigid_bodies` and `_initialize_particles`, then `iterations` times `_solve_rigid_body_iteration` and `_solve_particle_iteration`, then `_finalize_rigid_bodies` and `_finalize_particles` (`solver_vbd.py:2395-2437`). Each solve is a block Newton solve per node, Gauss-Seidel by colour (`solver_vbd.py:3802`, `solver_vbd.py:3590`). The solver owns a collision pipeline or takes `contacts` from the caller (`solvers/solver.py:239-246`).

`SolverNeIO(newton.SolverBase)` keeps the phases, the buffers and the detection points. One thing differs: the solve of an iteration is a learned optimizer that maps the forces at the iterate to an update. The solver owns the physical state, the objective, the contacts, the truncation and the Newton interface. An optimizer owns its network, its frames and its history. `SolverNeIO` is a separate solver, with no base shared with `SolverNIO` (Anka, 2026-11-24, chat: "C").

### 1.2 Old and new

| | `SolverVBD` (file:line) | `SolverNeIO` |
|---|---|---|
| Entry | `step` (`solver_vbd.py:2361`) | `step`, the same signature |
| Solve of one iteration | 6x6 solve per body (`rigid_vbd_kernels.py:5919`), 3x3 solve per particle (`particle_vbd_kernels.py:2549`) | `rigid_optimizer.iterate`, `particle_optimizer.iterate` (chapter 2); forces only, no Hessian |
| Order in an iteration | bodies, then particles; the particles see the new body poses (`solver_vbd.py:2425-2432`) | one force pass, then both optimizers act from the same iterate (Anka, 2026-11-24, chat: "A") |
| Node order | Gauss-Seidel by colour; the model must be coloured | all nodes at once; no colouring needed |
| Joints | compliant ALM or legacy AVBD with duals (`solver_vbd.py:4034`) | plain penalty with the authored stiffness (Anka: "A no ALM for now") |
| Contact normal law | quadratic, optional log barrier (`rigid_vbd_kernels.py:1961-1989`) | cubic, on Newton's detection (Anka: "let's stick with cubic contact law but use newton's colision detection"); chapter 3 |
| Detection | pipeline slots `PRE_INIT`, `PRE_POST_INIT`, `ITERATIONS` (`solvers/solver.py:201-227`) | the same |
| Truncation | particles: `_penetration_free_truncation` after each colour (`solver_vbd.py:3742`); bodies: `_rigid_penetration_free_truncation` after the forward step and each colour, only with `rigid_soft_enable_dat` (`solver_vbd.py:3467`, `solver_vbd.py:3965`) | the same two methods and the same option, once per iteration, on the optimizer's update |
| Attachment of a particle to a body | none; a kinematic particle whose position the caller writes | the same; nothing new |
| State between steps | duals with decay (`solver_vbd.py:338`) | nothing physical; each optimizer keeps its history |
| Additions to `Model` and `State` | custom attributes `vbd:joint_is_hard`, `vbd:dahl_eps_max`, `vbd:dahl_tau` (`solver_vbd.py:2121`) | none |

### 1.3 Argument list

```
SolverNeIO.__init__(
    model: newton.Model,
    *,                                                    # keyword only, as SolverVBD
    iterations: int = 10,                                 # iterations per step, the SolverVBD default (Anka: "10")
    friction_epsilon: float = 1e-2,                       # as SolverVBD [m/s]: slip below friction_epsilon * dt is regularised
    rigid_optimizer: str | NeIOOptimizer | None = "neio_rigid",        # registered name, an instance, or None = bodies not integrated
    rigid_optimizer_options: dict | None = None,                       # constructor options of that optimizer (2.3)
    particle_optimizer: str | NeIOOptimizer | None = "neio_deformable",
    particle_optimizer_options: dict | None = None,
    particle_enable_self_contact: bool = False,           # as SolverVBD
    particle_self_contact_radius: float | None = None,    # as SolverVBD [m]; also the band r of the cubic law for self-contact
    particle_self_contact_margin: float | None = None,    # as SolverVBD [m]: detection distance
    particle_vertex_contact_buffer_size: int = 32,        # as SolverVBD
    particle_edge_contact_buffer_size: int = 64,          # as SolverVBD
    dat_conservative_bound_relaxation: float = 0.85,      # as SolverVBD
    rigid_joint_linear_ke: float = 1.0e5,                 # as SolverVBD [N/m]: stiffness of structural linear joint rows
    rigid_joint_angular_ke: float = 1.0e5,                # as SolverVBD [N m/rad]
    rigid_soft_enable_dat: bool = False,                  # as SolverVBD: truncate body pose updates against the rigid-soft division planes
    collision_pipeline: CollisionPipeline | None = None,  # as SolverBase: the solver detects; step then takes contacts=None
    collision_frequency: Mapping[CollisionSlot, int] | None = None,
    collision_frequency_type: Mapping[CollisionSlot, CollisionFrequencyType] | None = None,
)
SolverNeIO.step(state_in, state_out, control, contacts, dt)     # the SolverBase signature (solvers/solver.py:571)
SolverNeIO.reset(state, world_mask=None, flags=None)            # as solvers/solver.py:538; also clears the optimizer histories
SolverNeIO.notify_model_changed(flags)                          # as solvers/solver.py:588; rebinds the optimizers
```

Names, order and defaults follow `SolverVBD.__init__` (`solver_vbd.py:306-363`). Two things are new: the two optimizer slots with their options. Every contact number comes from the model.

`SolverNeIO` adds nothing to `Model` and nothing to `State` (Anka, 2026-11-24, chat: "solver specific data should stay in solver"). It declares no custom attribute and has no `register_custom_attributes`. It reads the standard model arrays and reads and writes the standard state arrays `particle_q`, `particle_qd`, `body_q`, `body_qd`, `particle_f`, `body_f`.

Use, as a caller writes it:

```
builder = newton.ModelBuilder()
# bodies, joints, shapes, cloth and tets exactly as for SolverVBD; no builder.color() call, no NeIO attribute
model = builder.finalize()

solver = SolverNeIO(
    model,
    rigid_optimizer_options={"checkpoint": "rigid_c/weights_80000.pt"},
    particle_optimizer_options={"checkpoint": "particle_local_iso_500k/weights_500000.pt"},
    particle_enable_self_contact=True,
    collision_pipeline=newton.CollisionPipeline(model),
)
for each substep:
    state_0.clear_forces()
    solver.step(state_0, state_1, control, None, dt)
    state_0, state_1 = state_1, state_0
```

Rules:

- A model without bodies needs no rigid optimizer; a model without particles needs no particle optimizer (Anka: "A").
- `rigid_optimizer=None` with bodies in the model: the bodies are not integrated and the particles collide against the poses of the state. This replaces `integrate_with_external_rigid_solver` (`solver_vbd.py:3569-3572`).
- An optimizer instance instead of a name: the solver calls `bind(self)` on it and does not create one. A later Trainer hands the same instance to every solver.
- Contact stiffness, damping and friction come from the model: `shape_material_ke/kd/mu`, `soft_contact_ke/kd/mu`, with the lookup of `SolverVBD` (`rigid_vbd_kernels.py:1000-1016`).

Not arguments: every ALM and AVBD argument of `SolverVBD` (`rigid_compliant_alm`, `rigid_avbd_*`, `rigid_contact_hard`, `rigid_contact_k_start`, `rigid_joint_*_k_start`), `rigid_soft_contact_use_log_barrier`, `particle_enable_tile_solve`, `deterministic`, `rigid_body_contact_buffer_size` and `rigid_body_particle_contact_buffer_size` (the force pass launches per contact and keeps no per-body list; chapter 3), a checkpoint or any network option (they travel in the optimizer options), `initialization` (reserved; Anka, 2026-11-24: later values inertia-full, inertia-velocity-only, inertia-adaptive; stage 1 has the `SolverVBD` forward step only), `concurrent_optimizers` (reserved, F7).

### 1.4 Input types

`NeIOStateData` is new: the solver's view of one step, the single input of an optimizer. Every member is a torch view of solver or `State` memory, float32, SI.

| Member | dtype, shape | `SolverVBD` counterpart | Meaning |
|---|---|---|---|
| `dt` | float | `dt` of `step` | time step [s] |
| `particle_q_prev` | float32 [P, 3] | `particle_q_prev` (`solver_vbd.py:942`) | particle positions at step start [m] |
| `particle_inertia` | float32 [P, 3] | `inertia` (`solver_vbd.py:945`) | inertial target `x + dt v + dt^2 (g + f / m)` [m] |
| `particle_q` | float32 [P, 3] | `state_in.particle_q` | the iterate, changed in place every iteration [m] |
| `particle_forces` | float32 [P, 3] | `particle_forces` (`solver_vbd.py:1007`) | minus the gradient of the objective at the iterate [N]; 0 on kinematic rows |
| `body_q_prev` | float32 [B, 7] | `body_q_prev` (`solver_vbd.py:1137`) | body poses at step start |
| `body_inertia_q` | float32 [B, 7] | `body_inertia_q` (`solver_vbd.py:1139`) | inertial target pose |
| `body_q` | float32 [B, 7] | `state_in.body_q` | the iterate |
| `body_forces` | float32 [B, 3] | `body_forces` (`solver_vbd.py:1146`) | world frame [N]; 0 on kinematic rows |
| `body_torques` | float32 [B, 3] | `body_torques` (`solver_vbd.py:1145`) | world frame, about the centre of mass [N m] |
| `contacts` | `newton.Contacts` or None | `contacts` of `step` | not read by the stage 1 optimizers |

### 1.5 Data structures on the solver and on the model

Buffers of the solver, allocated once on the model's device (P particles, B bodies):

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `particle_q_prev`, `inertia` | vec3 [P], vec3 [P] | written by `forward_step` (`particle_vbd_kernels.py:1408-1435`) |
| `particle_forces` | vec3 [P] | the force pass (chapter 3) |
| `particle_displacements`, `pos_prev_collision_detection`, `truncation_ts` | vec3 [P], vec3 [P], float [P] | the truncation state of `SolverVBD` (`solver_vbd.py:1017-1019`) |
| `body_q_prev`, `body_inertia_q` | transform [B], transform [B] | written by `forward_step_rigid_bodies` (`rigid_vbd_kernels.py:3952`) |
| `body_forces`, `body_torques` | vec3 [B], vec3 [B] | the force pass |

Nothing is added to the model or to the state. Every array above lives on the solver.

Conventions reused from Newton: a kinematic particle has mass 0 or lacks `ParticleFlags.ACTIVE` (`particle_vbd_kernels.py:2578`); a kinematic body has inverse mass 0 (`rigid_vbd_kernels.py:5777-5780`); The iterate lives in `state_in` during the step and is copied to `state_out`, as in `SolverVBD` (`solver_vbd.py:3744`).

### 1.6 Pseudo code

```
step(state_in, state_out, control, contacts, dt):                      # mirrors solver_vbd.py:2361
    _pre_initialization_detection(state_in, dt)             # contacts from the owned pipeline, or the argument
    _initialize_rigid_bodies(state_in, control, contacts, dt)
    _initialize_particles(state_in, state_out, contacts, dt)
    _mid_step_detection(state_in, dt)                       # only for a PRE_POST_INIT slot
    for k in range(iterations):
        _mid_step_detection(state_in, dt)                   # the same method inside the loop, as SolverVBD; only for an ITERATIONS slot when due
        _evaluate_forces(state_in, contacts, dt)            # chapter 3: bodies and particles at the same iterate
        body_update = _solve_rigid_body_iteration(clear_history = (k == 0))    # independent of the next line: neither pass reads the other (F7)
        displacement = _solve_particle_iteration(clear_history = (k == 0))
        _apply_rigid_body_update(state_in, contacts, body_update)
        _apply_particle_update(state_in, contacts, displacement)
        state_out.particle_q = state_in.particle_q; state_out.body_q = state_in.body_q
    _finalize_rigid_bodies(state_in, state_out, dt)         # update_body_velocity
    _finalize_particles(state_out, dt)                      # update_velocity: v = (x - x_prev) / dt

_initialize_rigid_bodies(state_in, control, contacts, dt):             # mirrors solver_vbd.py:3345
    if rigid_optimizer is None:
        return                                              # the bodies keep the poses of state_in
    forward_step_rigid_bodies(...)                          # body_q_prev, body_inertia_q; the iterate starts at the target
    _rigid_penetration_free_truncation(state_in, contacts)  # only with rigid_soft_enable_dat, as SolverVBD
    rigid_optimizer.initialize(data)

_initialize_particles(state_in, state_out, contacts, dt):              # mirrors solver_vbd.py:3014
    forward_step(...)                                       # particle_q_prev, inertia; the iterate starts at the target
    _penetration_free_truncation(state_in, contacts)        # kinematic rows are exempt
    particle_optimizer.initialize(data)

_solve_rigid_body_iteration(clear_history):                            # replaces solver_vbd.py:3746
    if rigid_optimizer is None:
        return None
    body_update = rigid_optimizer.iterate(data, clear_history)   # [B, 6], world frame: translation [m], rotation vector [rad]
    keep = (every component of the row is finite) and (the body is not kinematic)    # bool [B], one batched operation on all bodies
    body_update = where(keep, body_update, 0)               # one batched write, no loop, no host read
    return body_update

_solve_particle_iteration(clear_history):                              # replaces solver_vbd.py:3564
    same steps with particle_optimizer; displacement [P, 3], world frame [m]

_apply_rigid_body_update(state_in, contacts, body_update):
    apply_body_update(body_update, state_in.body_q)         # one launch over all bodies
    _rigid_penetration_free_truncation(state_in, contacts)  # only with rigid_soft_enable_dat, as SolverVBD after its body solve
    applied = the pose change of state_in.body_q in this iteration   # equal to body_update without DAT
    rigid_optimizer.commit(applied)

apply_body_update(body_update, body_q):                                # the pose update of rigid_vbd_kernels.py:5921-5944; one thread per body
    com = com + body_update[0:3]
    rot = normalize(exp(body_update[3:6]) * rot)

_apply_particle_update(state_in, contacts, displacement):
    particle_displacements = displacement
    _penetration_free_truncation(state_in, contacts)        # writes state_in.particle_q; a plain add when no DAT is active
    applied = state_in.particle_q - the iterate before this update
    particle_optimizer.commit(applied)                      # the truncated move
```

Names that exist today: `forward_step` (`particle_vbd_kernels.py:1408`), `update_velocity` (`particle_vbd_kernels.py:1529`), `forward_step_rigid_bodies` (`rigid_vbd_kernels.py:3952`), `update_body_velocity` (`rigid_vbd_kernels.py:6732`); the `SolverVBD` methods that `SolverNeIO` writes again under the same name with the same kernel calls: `_pre_initialization_detection` (`solver_vbd.py:4371`), `_mid_step_detection` (`solver_vbd.py:4385`), `_penetration_free_truncation` (`solver_vbd.py:2906`), `_rigid_penetration_free_truncation` (`solver_vbd.py:2824-2834`). New names: `_evaluate_forces`, `_apply_rigid_body_update`, `apply_body_update`, `_apply_particle_update`, the optimizer hooks (chapter 2).

### 1.7 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| F1 relation to `SolverNIO` | closed (Anka, 2026-11-24) | a separate solver | none |
| F2 optimizer slots | closed (Anka, 2026-11-24) | two slots, each optional | none |
| F3 order in an iteration | closed (Anka, 2026-11-24) | both from the same iterate | none |
| F4 joints | closed for now (Anka, 2026-11-24) | plain penalty; ALM later | ALM around the network, later |
| F5 start of the iterate | reserved `initialization` | stage 1: the forward step; later inertia-full, inertia-velocity-only, inertia-adaptive | later |
| F6 `iterations` default | closed (Anka, 2026-11-24) | 10 | the deformable checkpoint trained at 30 |
| F7 the two optimizer passes at the same time | reserved `concurrent_optimizers`, not implemented in stage 1 (Anka, 2026-11-25, chat: "let's try the capture; leave it as an option but not implemented just now") | in sequence (stage 1); two branches of one captured CUDA graph, each pass on its own stream, joined before the apply step | a timing test on the first coupled demo. To check first: that `wp.ScopedCapture` records two streams |

### 1.8 Open questions for Anka

1. Slot names: `rigid_optimizer` and `particle_optimizer` follow the `rigid_` and `particle_` prefixes of `SolverVBD`. The registered name of the second network is `neio_deformable`. Keep `particle_optimizer`, or name the slot `deformable_optimizer`?
2. `checkpoint` is a required optimizer option, with no default path in the code. Agree, or should the two reference files be the defaults?
3. `rigid_optimizer=None` replaces `integrate_with_external_rigid_solver`. Agree, or keep the `SolverVBD` flag name?

## Chapter 2: `NeIOOptimizer`, `NeIORigid`, `NeIODeformable`

### 2.1 Intent

The host pattern is the protocol of the hex solver: `NIOOptimizer(torch.nn.Module)` with a registry by name and the hooks `initialize`, `iterate`, `commit`, `reset`, `bind` (`nio/optimizer.py:33-92`); the solver creates the named optimizer and calls `iterate` and `commit` once per iteration (`nio/solver.py:385-406`).

`NeIOOptimizer` is that protocol under the NeIO name, with `NeIOStateData` as its input. `NeIORigid` and `NeIODeformable` are the two stage 1 optimizers. Each loads its checkpoint unchanged; nothing of the trained networks changes, not the structure, not the inputs, not the outputs (Anka, 2026-11-24, chat: "the trained network must be directly applicable").

### 2.2 Old and new

| | The sources (file:line) | New |
|---|---|---|
| Entry | deformable source `solver/solver_learned.py:173-185` (`iterate`, `accept`); rigid source `rigid/solver.py:169-202` | `iterate`, `commit` |
| Gradient | own energy kernels; torch autograd (rigid source `rigid/energy.py:236-242`) | minus the solver's forces (chapter 3) |
| Update of a body | `x += R du`, `q = q exp(dtheta)` (rigid source `rigid/lie.py:48-50`) | the optimizer returns `R du`, `R dtheta` in the world frame; the solver applies them. The same pose results |
| Group of the RMS and the step scale | one mesh; one world (rigid source `rigid/model.py:19-20`) | one deformable; one articulation (Anka: "B; and per deformable") |
| History across time steps | carried (deformable source `solver/solver_learned.py:105-106`, `solver/solver_learned.py:187-195`) | an option; default carried (Anka: "forn now do A, but leave options") |
| Value that is not finite | rigid source: the world is frozen (`rigid/solver.py:190-202`); deformable source: no guard | the solver zeroes the row; `commit` resets the history of the group (Anka: "A") |
| Network forward | torch, Triton kernels | plain torch, FP32 (Anka: "A"), compiled with `torch.compile` by default (review round 1) |

### 2.3 Argument list

```
NeIORigid.__init__(                                  # registered as "neio_rigid"
    solver: SolverNeIO,
    *,
    checkpoint: str,                                 # path of the weights file; loaded unchanged, strict
    history_at_step_start: str = "carry",            # "carry" | "clear" | "keep_scale" (2.5)
    inference: str = "compiled",                     # "compiled" = torch.compile of the network at bind | "torch" = eager
)
NeIODeformable.__init__(                             # registered as "neio_deformable"
    solver: SolverNeIO,
    *,
    checkpoint: str,
    history_at_step_start: str = "carry",
    inference: str = "compiled",
)

class NeIOOptimizer(torch.nn.Module)
    register(name)                                   # class decorator
    create(name, solver, **options) -> NeIOOptimizer # class method; SolverNeIO.__init__ calls it
    initialize(self, data: NeIOStateData)            # a new time step starts
    iterate(self, data: NeIOStateData, clear_history: bool) -> Tensor   # abstract: the update of one iteration, SI, world frame
    commit(self, applied: Tensor)                    # the update the solver applied
    reset(self, world_mask)                          # clear the history of the selected worlds
    bind(self, solver)                               # rebuild model-sized caches; never create parameters
```

`iterate` returns [B, 6] for a rigid optimizer (translation of the centre of mass [m], rotation vector [rad]) and [P, 3] for a particle optimizer [m]. `clear_history` is True for the first iteration of a step; `history_at_step_start` says what it does.

Checkpoint loading is one function, `load_neio_checkpoint(path)`: `torch.load` with `weights_only=True`; the network config is read from the file (`config["network"]` in the deformable file, `config` in the rigid file); every config value is checked against the closed list the code supports, and another value is an error; `load_state_dict` is strict. The deformable file's `contact_scale` must be 1.0.

Not arguments: width, depth, feature switches (they come from the checkpoint config); the device (the model's); the group arrays (built from the model).

### 2.4 Input types

`NeIONetwork` is new: one torch module for both optimizers. Its parameter names are the checkpoint keys.

| Member | Deformable | Rigid | Source counterpart |
|---|---|---|---|
| `input_encoder.0`, `.2` | Linear(9, 96), SiLU, Linear(96, 96) | Linear(18, 192), SiLU, Linear(192, 192) | deformable source `nn/network.py:217-236` |
| `blocks.0.norm1`, `.projection`, `.norm2`, `.mlp.0`, `.mlp.2` | LayerNorm, Linear(96, 96), LayerNorm, Linear(96, 384), GELU, Linear(384, 96) | the same with 192 and 768 | `nn/gnn.py:8-41` |
| `output_norm` | LayerNorm(96) | LayerNorm(192) | |
| `direction_head.0`, `.2` | 96 to 96 to 3 | 192 to 192 to 6 | |
| `scale_head.0`, `.2` | 96 to 96 to 1 | 192 to 192 to 6 | |

Inputs per node, in the node's frame, after `soft_clip(x) = 10 tanh(x / 10)` (`nn/features.py:8-9`): the current gradient divided by the group RMS; the last gradient divided by the same RMS; the last update divided by `exp(log_scale)` of the group. Deformable: three 3-vectors in the fitted local frame. Rigid: three 6-vectors in the body frame.

### 2.5 Data structures on the optimizers

Built by `bind` from the model; N = P or B, G = the number of groups.

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `edges` | int64 [2, E] | graph edges, both directions, plus self loops. Rigid: body-body joints; no edge for a joint to the world (rigid source `rigid/model.py:152-155`). Deformable: triangle and tet edges |
| `group` | int64 [N] | normalisation group of each node. Rigid: the articulation, from `model.joint_articulation` and `model.joint_child`; a free body is its own articulation (`sim/builder.py:5130`). Deformable: the connected component of the particle graph (triangle, tet and spring edges) |
| `kinematic` | bool [N] | nodes the optimizer does not move; they do not count in the RMS |
| `last_gradient` | float32 [N, 6] or [N, 3] | history. Rigid: body frame components. Deformable: world frame |
| `last_update` | float32 [N, 6] or [N, 3] | history: the applied update, same frames |
| `log_scale` | float32 [G, 6] or [G, 1] | history: the log step scale of each group; start `log(initial_scale)`, `initial_scale` = 1e-4 m from the checkpoint |
| `rest_edge`, `rest_frame` | float32 [E, 3], [P, 3, 3] | deformable only: rest 1-ring vectors and the rest frame `Q = [u, v, N]` from the rest normals of `model.tri_indices` and the up axis; a particle without a face gets the fixed axis (deformable source `nn/local_frame.py:29-46`) |

`history_at_step_start`:

| Value | Effect at the first iteration of a step |
|---|---|
| `"carry"` | nothing; the checkpoints trained this way |
| `"clear"` | `last_gradient = 0`, `last_update = 0`, `log_scale = log(initial_scale)` |
| `"keep_scale"` | `last_gradient = 0`, `last_update = 0`; `log_scale` kept |

### 2.6 Pseudo code

```
NeIONetwork.forward(features, edges, group, log_scale):                # port of nn/network.py:383 and nn/network.py:267
    h = input_encoder(features)
    h = h + projection(neighbour_mean(norm1(h), edges))     # scatter sum over the edges divided by the degree
    h = h + mlp(norm2(h))
    h = output_norm(h)
    direction = tanh(direction_head(h))                     # [N, 3] or [N, 6]
    c = scale_head(group_mean(h, group))                    # one row per group
    log_scale = log_scale + 2 * tanh(c / 2) - 1             # change per iteration within (-3, +1)
    return direction, log_scale

NeIORigid.iterate(data, clear_history):                                # port of rigid/solver.py:169-187
    if clear_history:
        _apply_history_option()                             # 2.5; "carry" does nothing
    R = rotation matrices of data.body_q
    g = -(R^T data.body_forces, R^T data.body_torques)      # [B, 6], body frame
    g[kinematic] = 0
    rms = group_rms(g, group, free bodies only)             # one number per group over all 6 components
    features = soft_clip(g / rms, last_gradient / rms, last_update / exp(log_scale)[group])    # [B, 18]
    direction, new_log_scale = network.forward(features, edges, group, log_scale)
    u = exp(new_log_scale)[group] * direction               # body frame
    u[kinematic] = 0
    return (R u[0:3], R u[3:6])                             # world frame

NeIODeformable.iterate(data, clear_history):                           # port of solver/solver_learned.py:108-171
    if clear_history:
        _apply_history_option()
    g = -data.particle_forces
    g[kinematic] = 0
    F = fit_local_frames(data.particle_q, rest_edge, rest_frame, edges)
    rms = group_rms(g, group, free particles only)
    features = soft_clip(F^T g / rms, F^T last_gradient / rms, F^T last_update / exp(log_scale)[group])   # [P, 9]
    direction, new_log_scale = network.forward(features, edges, group, log_scale)
    displacement = F (exp(new_log_scale)[group] * direction)
    displacement[kinematic] = 0
    return displacement

fit_local_frames(particle_q, rest_edge, rest_frame, edges):            # port of nn/local_frame.py:56; one thread per particle
    for each particle p:
        S = covariance of the current 1-ring vectors of p against rest_edge, both centred, self loop included
        U, sigma, V = svd3(S)
        R = U diag(1, 1, det(U V^T)) V^T
        F[p] = R rest_frame[p]
    return F

commit(applied):                                                       # both optimizers
    last_gradient = g; last_update = applied; log_scale = new_log_scale   # NeIORigid stores R^T applied
    for each group:                                         # one segment reduction and masked writes, no host read
        if a value of the group in g, applied or new_log_scale is not finite:
            last_gradient, last_update of its rows = 0; log_scale[group] = log(initial_scale)
```

Names that exist today, in the sources: the network forward (deformable source `nn/network.py:383`, rigid source `nn/network.py:267`), `soft_clip` (`nn/features.py:8`), `free_rms` (`nn/features.py:22`), the frame fit (`nn/local_frame.py:56`), `retract` (`rigid/lie.py:48`). New names: `NeIONetwork`, `NeIORigid`, `NeIODeformable`, `fit_local_frames`, `group_rms`, `group_mean`, `neighbour_mean`, `_apply_history_option`, `load_neio_checkpoint`.

### 2.7 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| F7 history across steps | `history_at_step_start` | carry (default, as trained), clear, keep_scale | a test of the three arms on the first demos (Anka, 2026-11-24: "leave it as an option and test them") |
| F8 normalisation group | closed (Anka, 2026-11-24) | per articulation, per deformable | the checkpoints trained per world and per mesh |
| F9 inference path | `inference` | compiled (default), torch (eager, the parity reference); a fused path later | later |
| F10 rest frame of a particle without a face | internal | the fixed axis of the source code | the tet ball demo measures it |

### 2.8 Open questions for Anka

1. A deformable is one connected piece of particles, found from triangle, tet and spring edges; two cloth pieces sewn by springs are one group. Agree?
2. The option name and values: `history_at_step_start = "carry" | "clear" | "keep_scale"`. Agree?

## Chapter 3: the objective, the force pass and the cubic contact

### 3.1 Intent

`SolverVBD` evaluates forces inside its solves: `solve_elasticity` sums the inertia force and the element forces of a particle and solves 3x3 in the same kernel (`particle_vbd_kernels.py:2585-2686`); `solve_rigid_body` does the same for a body with joints and contacts (`rigid_vbd_kernels.py:5783-5919`). The element forces are pure functions (`particle_vbd_kernels.py:178`, `particle_vbd_kernels.py:532`, `particle_vbd_kernels.py:694`, `rigid_vbd_kernels.py:2814`). The body-particle contact uses per-body lists and a per-particle linked list (`solver_vbd.py:3200-3291`).

`_evaluate_forces` computes the same sums once per iteration for all nodes and stops before the solve. It calls the `SolverVBD` element functions and drops their Hessians. It launches once over each element kind and once over each contact kind, and adds to the nodes with atomic adds; it needs neither the adjacency tables nor the contact lists that the per-colour solves of `SolverVBD` need. The normal force of every contact is the cubic law of the checkpoints; damping and friction are the `SolverVBD` terms.

### 3.2 Old and new

| Term | `SolverVBD` (file:line) | `SolverNeIO` |
|---|---|---|
| Particle inertia | `m (y - x) / dt^2` (`particle_vbd_kernels.py:2585`) | the same line |
| Tets, membrane, bending | `particle_vbd_kernels.py:178`, `particle_vbd_kernels.py:532`, `particle_vbd_kernels.py:694` | the same functions |
| Springs | `accumulate_spring_force_and_hessian`, per colour (`particle_vbd_kernels.py:1795`) | the same formula, one launch over the springs |
| Body inertia | `rigid_vbd_kernels.py:5783-5820` | the same lines |
| Joints, drives, limits, rods | `evaluate_joint_force_hessian` with ALM or AVBD state (`rigid_vbd_kernels.py:2814`) | the same function in its legacy branch with every row soft and the authored stiffness; it then zeroes the multiplier itself (`rigid_vbd_kernels.py:3099-3117`, `rigid_vbd_kernels.py:152-162`) and returns `k P C` (`rigid_vbd_kernels.py:1617-1623`) |
| Contact normal force | quadratic or log barrier (`rigid_vbd_kernels.py:1961-1989`, `particle_vbd_kernels.py:1226`) | cubic, 3.3 |
| Contact damping | `rigid_vbd_kernels.py:2016-2019`, `rigid_vbd_kernels.py:1920-1922`, `particle_vbd_kernels.py:882-894` | the same terms (Anka, 2026-11-24, chat: "B") |
| Friction | `compute_projected_isotropic_friction` (`rigid_vbd_kernels.py:2279-2314`) | the same function with the cubic load. The sources use the same law |
| Body-body contact distance | the force starts where the surfaces, moved out by their margins, touch: penetration = `-contact_surface_separation` (`rigid_vbd_kernels.py:5239-5241`) | the same start and the same penetration; the band of the cubic law is the summed `shape_margin` of the two shapes (Anka, 2026-11-25, chat: "can we be consistent with newton on this?") |

### 3.3 Argument list

```
neio_cubic_contact(
    d: float,                # signed distance of the contact [m]
    r: float,                # band width [m]: the force starts at d = r
    k: float,                # stiffness [N/m]
) -> float                   # normal load N = k p^2 / r, p = max(r - d, 0); the energy is k p^3 / (3 r)

SolverNeIO._evaluate_forces(
    state: newton.State,     # the iterate: particle_q, body_q
    contacts: newton.Contacts | None,
    dt: float,
)                            # fills particle_forces, body_forces, body_torques
```

`d`, `r` and `k` per contact kind:

| Kind | `d` | `r` | `k` |
|---|---|---|---|
| Body-particle | `n . (x - bx)` (`rigid_vbd_kernels.py:2071-2075`) | `particle_radius + shape margin`, where `SolverVBD` starts its force | mean of `model.soft_contact_ke` and `shape_material_ke` (`rigid_vbd_kernels.py:1000-1016`) |
| Body-body | `r + contact_surface_separation`, so that `p = r - d` is Newton's penetration (`rigid_vbd_kernels.py:5239-5241`) | `shape_margin` of shape 0 + `shape_margin` of shape 1, from the model | from `shape_material_ke` of the two shapes, as `SolverVBD` |
| Self-contact | the pair distance of `TriMeshCollisionDetector` | `particle_self_contact_radius` | `model.soft_contact_ke`, as `SolverVBD` |

All three bands come from the model or from a `SolverVBD` argument; NeIO adds no contact argument. For all three kinds the force starts at the distance where the `SolverVBD` force starts.

A body-body pair with zero summed margin has no band (`r = 0`), and the cubic law is not defined for it. `SolverNeIO.__init__` refuses a model in which two shapes that can collide both have `shape_margin = 0`, with a message that names the shapes. Newton's default margin is 0 (`sim/builder.py:817`), so a scene for NeIO must author margins; 2.5 mm per shape gives the 5 mm band of the rigid checkpoint's training.

Not arguments: an energy value (stage 1 computes forces only); a Hessian; a contact band (`rigid_contact_radius` of the first draft is gone).

### 3.4 Input types

No new input type. The force pass reads `newton.Contacts`: the `soft_contact_*` arrays (`contacts.py:372-405`) and the `rigid_contact_*` arrays, and the self-contact pairs of the detector the solver owns or the pipeline gives (`solver_vbd.py:982-997`).

### 3.5 Data structures

The force pass writes three arrays of 1.5 and nothing else:

| Attribute | dtype, shape | Written by |
|---|---|---|
| `particle_forces` | vec3 [P] | zeroed; the inertia kernel writes; every `accumulate_*` kernel adds (atomic) |
| `body_forces` | vec3 [B] | zeroed; the inertia kernel writes; the joint and contact kernels add (atomic) |
| `body_torques` | vec3 [B] | the same; world frame, about the centre of mass |

Constant inputs built at construction: `joint_penalty_k` float [rows] = the authored stiffness (`rigid_joint_linear_ke`, `rigid_joint_angular_ke`, the model's drive and limit values); `joint_is_hard` int32 [rows] = 0; the multiplier and `C0` arrays the evaluator's signature needs, all 0 and never written.

### 3.6 Pseudo code

```
_evaluate_forces(state, contacts, dt):
    particle_forces = 0; body_forces = 0; body_torques = 0
    evaluate_particle_inertia_force()                             # one launch over the particles
    accumulate_triangle_force()                                   # one launch over the triangles; atomic
    accumulate_bending_force()                                    # one launch over the bending edges; atomic
    accumulate_tet_force()                                        # one launch over the tets; atomic
    if model.spring_count > 0:
        accumulate_spring_force()                                 # one launch over the springs; atomic
    evaluate_body_inertia_force()                                 # one launch over the bodies
    accumulate_joint_force()                                      # one launch over the joints; atomic
    accumulate_body_particle_contact_force(contacts)              # one launch over the soft contacts; atomic
    accumulate_body_body_contact_force(contacts)                  # one launch over the rigid contacts; atomic
    if particle_enable_self_contact:
        accumulate_self_contact_force()                           # one launch over the collision pairs; atomic
    particle_forces = where(particle is kinematic, 0, particle_forces)      # one batched write
    body_forces, body_torques = where(body is kinematic, 0, ...)            # one batched write

evaluate_particle_inertia_force():                                     # the line particle_vbd_kernels.py:2585; one thread per particle
    particle_forces[p] = mass[p] * (inertia[p] - particle_q[p]) / dt^2

accumulate_triangle_force():                                           # one thread per triangle
    for v in the 3 vertices of the triangle:
        f = evaluate_neo_hookean_membrane_force_hessian(triangle, v, ...)   # the force on this vertex; the Hessian is dropped
        particle_forces[v] += f                                   # atomic

accumulate_tet_force():                                                # one thread per tet
    same steps with evaluate_volumetric_neo_hookean_force_and_hessian and the 4 vertices of the tet
    # accumulate_bending_force: the same with evaluate_dihedral_angle_based_bending_force_hessian and the 4 vertices of the edge

evaluate_body_inertia_force():                                         # the lines rigid_vbd_kernels.py:5783-5820; one thread per body
    body_forces[b] = mass[b] * (com_target - com) / dt^2
    body_torques[b] = R I (theta / dt^2)                          # theta = rotation vector of rot^-1 * rot_target

accumulate_joint_force():                                              # one thread per joint
    for b in (parent, child) of the joint:
        if b is the world:
            continue
        f, tau = evaluate_joint_force_hessian(b, joint, ...)      # legacy branch, soft rows, fixed stiffness
        body_forces[b] += f; body_torques[b] += tau               # atomic

accumulate_body_particle_contact_force(contacts):                      # geometry of rigid_vbd_kernels.py:2030; one thread per soft contact
    d, n, bx, body velocity = the contact geometry                # particle, edge or face record
    N = neio_cubic_contact(d, particle_radius + margin, k)
    f = N * n
    u = (x - x_prev) - body velocity * dt                         # relative displacement since step start
    if dot(n, u) < 0:
        f = f - (kd / dt) * n * dot(n, u)                         # damping on approach
    f = f + compute_projected_isotropic_friction(mu, N, n, u, friction_epsilon * dt)
    for v, w in the particles of the record with their barycentric weights:
        particle_forces[v] += w * f                               # atomic
    if the shape belongs to a body b:
        body_forces[b] -= f; body_torques[b] -= cross(bx - com, f)   # atomic
```

`accumulate_body_body_contact_force` has the same steps per rigid contact, with the band of 3.3 (the summed shape margins) and the damping of `rigid_vbd_kernels.py:1920-1922`, and adds to both bodies. `accumulate_self_contact_force` has the same steps per vertex-triangle and edge-edge pair, with the damping of `particle_vbd_kernels.py:882-894`.

Every kernel launches over its own elements and adds with atomic adds (Anka, PR #12 review round 1: "parallel launch and automic add?"). No kernel loops over the elements of a node, so the force pass needs no adjacency table, no colouring and no per-body contact list.

Names that exist today: `evaluate_neo_hookean_membrane_force_hessian` (`particle_vbd_kernels.py:532`), `evaluate_dihedral_angle_based_bending_force_hessian` (`particle_vbd_kernels.py:694`), `evaluate_volumetric_neo_hookean_force_and_hessian` (`particle_vbd_kernels.py:178`), `evaluate_joint_force_hessian` (`rigid_vbd_kernels.py:2814`), `compute_projected_isotropic_friction` (`rigid_vbd_kernels.py:2279`), `_eval_body_particle_contact` (`rigid_vbd_kernels.py:2030`). New names: `_evaluate_forces`, `neio_cubic_contact`, the two `evaluate_*_inertia_force` kernels and the eight `accumulate_*_force` kernels.

### 3.7 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| F11 contact law | closed (Anka, 2026-11-24) | cubic for body-body, body-particle and self-contact | none |
| F12 contact damping | closed (Anka, 2026-11-24) | the `SolverVBD` terms on top of the cubic law | the checkpoints trained without damping |
| F13 body update truncation | `rigid_soft_enable_dat` | off (default) or the `SolverVBD` rigid DAT (review round 1) | the demos with rigid-soft contact |
| F14 joint kinds | internal | the kinds `evaluate_joint_force_hessian` supports; `DISTANCE` is refused | the rigid checkpoint trained on distance joints |

### 3.8 Open questions for Anka

1. The cubic law for all three contact kinds is my reading of "stick with cubic contact law". Agree, or keep the `SolverVBD` law for one kind?
2. `DISTANCE` joints are refused in stage 1 because the `SolverVBD` joint evaluator has no row for them. Agree, or add a new penalty row for them?
