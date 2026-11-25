# NeIO port: requirements and decision log

## Requirements (Anka, task prompt of 2026-11-24)

R1. Use "Neural Intrinsic Optimizer", short "NeIO", for everything: classes, modules, files, documents and prose.

R2. Stage 1 is inference only: NeIO rigid, NeIO deformable, and their coupling in one implicit step. Design the hooks for training; do not port the training code now.

R3. The solver structure is as close to `SolverVBD` as possible: its step phases, the data it carries between phases, the detection points, how it handles bodies and particles in one step.

R4. Reuse Newton's infrastructure as much as possible, above all collision detection and the rigid-soft contact of `SolverVBD`. Say what Newton lacks.

R5. The two reference checkpoints load unchanged.

R6. Design first; no implementation before Anka's go.

## Decisions taken in the chat grill (Anka and Claude, 2026-11-24, terminal)

One row per settled decision. Anka's words are quoted.

| ID | Question | Decision | Source |
|---|---|---|---|
| D0 | Order of work | Grill first, then write `prior-work.md` and `design.md`. | Anka: "first iterate then write!!!" |
| D1 | Where does the NeIO solver live relative to `SolverNIO`? | Option C: a separate `SolverNeIO(newton.SolverBase)`. No shared base class with `SolverNIO`. | Anka: "C" |
| D2 | Names | Every new name is NeIO, never NIO: `SolverNeIO`, package `experiments/neio`. | Anka: "NeIO not NIO, I dont want to repeat my self" |
| D3 | How does `SolverNeIO` hold the optimizers? | Two optimizer slots: `rigid_optimizer` and `particle_optimizer`, each with its own options. The solver calls each in its own solve method, as `SolverVBD`. A model without bodies uses no rigid optimizer; a model without particles uses no particle optimizer. | Anka: "A" |
| D4 | In one iteration, in what order do the two optimizers act? | Both from the same iterate: one force pass on bodies and particles at the start of the iteration, each optimizer computes its update from those forces, the solver applies both. No `rigid_first` switch. | Anka: "A" |
| D5 | How do joints enter the objective of NeIO rigid? | Plain penalty energy with the authored finite stiffness, the same material as `SolverVBD`. No ALM for now: no multipliers, no `rho`, no dual update. | Anka: "A no ALM for now" |
| H1 | Hard rule on the networks | Nothing of the trained networks changes: not the structure, not the inputs, not the outputs. The trained network must be directly applicable. | Anka: "I dont want you to modify anything like the structure of the network; the trained network must be directly applicable" |
| D6 | What is one normalisation group (the set of nodes that share one gradient RMS, one step scale and the pooled mean of the scale head)? | Bodies: one group per articulation; a free body is a single-body articulation. Particles: one group per deformable (each cloth piece, each tet body). Not per world. No per-world comparison arm was asked for. | Anka: "we need to separate bodies & articulation probably"; then "B; and per deformable" |
| D7 | Does the optimizer history (last gradient, last update, step scale) survive from one time step to the next? | Default for now: carry all three across steps, as the checkpoints trained. The other arms stay as options for a test: clear all at step start; clear the two vectors and keep the step scale. | Anka: "This is counter intuitive; I thnk at least we should leave it as an option and test them"; then "forn now do A, but leave options" |
| D8 | Where does the iterate start in a time step? | Configurable. Stage 1 starts with it as it is (Claude's reading: the `SolverVBD` forward step, target and start include gravity and external forces). Future values of the option: inertia-full, inertia-velocity-only, inertia-adaptive (the adaptive initialization of the VBD paper). | Anka: "intializaton can be configuratable; we can start with as it; but in the futurre add: inertia-full, inertia-velocity-only, inertia-adaptive (VBD paper's adaptive initialization)" |
| D9 | What is an attachment in stage 1? | Kinematic particles only: an attached particle is kinematic and follows its body; the solver writes its position from `body_q` at step start. One-way. No two-way spring table in stage 1. | Anka: "A" |
| D10 | Which inference path does stage 1 use for the networks? | Plain torch in FP32 for both networks; the neighbour mean is a scatter sum divided by the degree. Forces, frame fit, truncation and state updates are Warp kernels. The optimizer has an `inference` option with one value now. No fused Triton path in stage 1. | Anka: "A" |
| D11 | Which contact law? | The cubic contact law of the original code, `E = k p^3 / (3 r)` with `p = max(r - d, 0)`, on contacts from Newton's collision detection. This replaces the quadratic and log-barrier normal laws of `SolverVBD` in NeIO. | Anka: "let's stick with cubic contact law but use newton's colision detection" |
| D12 | Where do the stiffness k and the band width r of the cubic law come from? | k from the Newton materials, chosen as `SolverVBD` chooses them. r for body-particle contact = `particle_radius + shape margin`; r for self-contact = `particle_self_contact_radius`; r for body-body contact = one new solver argument `rigid_contact_radius`, default 0.005 m, added on top of the margins. | Anka: "A" |
| D13 | What is the reference that says a stage 1 result is correct? | Comparisons to any reference are loose: the references may not be deterministic either. No tight trajectory match is required. | Anka: "we can be loose on the comparison to any reference  becuase those might not be deterministic as well" |
| D14 | Default of `iterations` | 10, as `SolverVBD`. | Anka: "10" |
| D15 | Does contact damping enter the objective in stage 1? | Yes: the `SolverVBD` damping term on top of the cubic law. | Anka: "B" |
| D16 | What happens when an optimizer returns a value that is not finite? | The solver zeroes the rows that are not finite. The optimizer, in `commit`, resets the history (last gradient, last update, step scale) of every normalisation group that holds a value that is not finite. Flat, no host read. | Anka: "A" |
| D17 | Does `SolverNeIO` change `Model` or `State`? | No. Solver specific data stays in the solver. No custom attribute, no `register_custom_attributes`. (The attach methods of the first version of this row are withdrawn by D18.) | Anka: "any chagnes to model and states? solver specific data should stay in solver" |
| D18 | How much machinery does an attachment get? | None. An attached particle is a kinematic particle, as in `SolverVBD`; the caller writes its position. No attach method, no attachment arrays, no kernel. D9 stands in its core (kinematic, one-way). | Anka: "why do you make such a big deal about attachment" |
| D19 | Can the rigid and the particle optimizer passes run at the same time? | Yes in the design, through the captured graph: the two passes are independent (D4) and become two branches of one captured CUDA graph. It is a reserved option (`concurrent_optimizers`), not implemented in stage 1. | Anka, 2026-11-25: "let's try the capture; leave it as an option but not implemented just now" |

## Readings by Claude, open to correction in review

- From D1 and D2: the optimizer protocol of the new package is named `NeIOOptimizer`, with the five hooks of the existing protocol (`initialize`, `iterate`, `commit`, `reset`, `bind`) and the registry by name. Its input record is `NeIOStateData`.
- From the task prompt, amended by D11: the objective uses Newton's energy definitions for elasticity (the `SolverVBD` membrane, bending, tet Neo-Hookean), evaluated by the `SolverVBD` `wp.func` evaluators. The contact normal law is the cubic law (D11).
- From D5: body-body contact also enters as a plain penalty with the authored contact stiffness, without multipliers.
- (Withdrawn, replaced by D6.) The normalisation group per Newton world.
- From D6: "a deformable" is one connected component of the particle graph (triangle, tet and spring edges). The group index is data of the network (`lengths`, `node_ids`), so H1 holds.
- Particle contact (the log-barrier part is withdrawn by D11): self-contact detection and the DAT truncation come from `SolverVBD` (`_penetration_free_truncation`), applied to the network's update; `commit` gets the truncated move. Anka did not object (2026-11-24).
- From D8: the option changes only the start of the iterate. The inertial target inside the objective always includes gravity and external forces.
- From D11: the cubic law applies to all three contact kinds (body-body, body-particle, particle self-contact), because both checkpoints trained on it.
- Friction, verified 2026-11-24: the original friction force is `mu N (2 s/eps - (s/eps)^2)` below `eps` and `mu N` above (`RS:rigid/energy.py:215-226`; prefixes as in `prior-work.md`), with `eps = 0.01 m/s * dt` and the load detached. `compute_projected_isotropic_friction` of `SolverVBD` (`rigid_vbd_kernels.py:2279-2314`, `:1030-1041`) is the same function with `eps_u = friction_epsilon * dt`, default `friction_epsilon = 1e-2`. NeIO reuses the `SolverVBD` function with the cubic normal load.
- What NeIO still takes from the `SolverVBD` rigid-soft contact: the `soft_contact_*` records of Newton's detection, the contact geometry, the material lookup, the damping term, the friction function, the reaction on the body (`-f`, `r x (-f)`), and the truncation kernels. Changed: the normal force law (D11) and the launch (per contact with atomic adds, R1-9, so no contact lists).
- From D15: each contact kind takes the damping term of its `SolverVBD` counterpart, with the `SolverVBD` material lookup for `kd`. Body-particle: on approach, `(kd / dt) n n^T` times the relative displacement (`VR:2016-2019`). Body-body: on approach and under load, `-kd (v . n) n` (`VR:1920-1922`). Self-contact: `damp_collision` (`VP:886-894`).
- Settled by the design proposal, Anka did not object (2026-11-24): an interior tet particle uses the fixed rest axis of the source code (O3); body updates are not truncated in stage 1 (O4); the iterate lives in `state_in` during the step, as `SolverVBD` (O5).
- Verified 2026-11-24: `evaluate_joint_force_hessian` in its legacy branch (`joint_compliant_alm = 0`) with `joint_is_hard = 0` sets the multiplier, `C0` and `alpha` to zero inside the evaluator (`VR:3098-3117`) and returns `(penalty_k, dual)` from `_material_force_terms` (`VR:152-162`), so the structural force is `penalty_k P C` (`VR:1617-1623`).
- (Withdrawn by D17.) The per-particle model attribute `neio:attachment_body`. Withdrawn again by D18: no attachment machinery.

## Decisions taken in review

### PR #12 round 1 (Anka, 2026-11-25, nine threads; review 6049296429)

- (R1-1) `rigid_contact_radius`: "CAN we reuse whatever is in model?" Chat, 2026-11-25. Facts: Newton starts the body-body force where the surfaces, moved out by their margins, touch (penetration = `-contact_surface_separation`, `rigid_vbd_kernels.py:5239-5241`); `shape_gap` is detection distance only. Options: band = summed `shape_margin`; band = summed `shape_gap`; keep the argument. Anka: "can we be consistent with newton on this?" Decision: the band is the summed `shape_margin` of the two shapes, the force starts where Newton's starts, and `rigid_contact_radius` is removed. This amends D12. Judgment call by Claude: a model in which two colliding shapes both have margin 0 is refused at construction, because the cubic law has no band there. Anka, 2026-11-25, chat: "2.5 mm per shape gives the 5 mm band that the rigid checkpoint trained with sounds good"; the stage 1 demos author `shape_margin` = 2.5 mm per shape.
- (R1-2) `collision_frequency`: "are those standard?" Yes: the three collision arguments are those of `SolverBase.__init__` (`solvers/solver.py:239-246`). No change.
- (R1-3) `_mid_step_detection`: "is this the naming of VBD? we want to be consistent". Yes (`solver_vbd.py:4385`). `SolverVBD` calls the same method inside the iteration loop (`solver_vbd.py:2425-2432`), so the new name `_iteration_detection` is removed and the loop calls `_mid_step_detection`.
- (R1-4) `_apply_rigid_body_update`: "do we do DAT here?" Now as `SolverVBD`: the argument `rigid_soft_enable_dat` (default False) and `_rigid_penetration_free_truncation` after the forward step and after the body update (`solver_vbd.py:2824-2834`, `:3467`, `:3965`). `commit` gets the truncated update. This replaces the proposal O4 (no body truncation).
- (R1-5) `write_attached_particles`: "does this exist for VBD". No. Removed before the review was read (D18).
- (R1-6, R1-7) "better batched than iterated them to maximize parallelism": the validity guard is one batched `where` on all bodies; the pose update is its own kernel `apply_body_update`, one thread per body.
- (R1-8) `inference`: "can we at least compile torch". Yes: `inference = "compiled"` (`torch.compile` of the network at bind) is the default; `"torch"` (eager) stays as the parity reference. This amends D10.
- (R1-9) element loops in the force kernels: "parallel launch and automic add?" Yes: every force kernel launches over its own elements (triangles, bending edges, tets, springs, joints, contacts) and adds with atomic adds. Judgment call by Claude, same principle: the contact kernels launch per contact too, so the per-body contact lists, the per-particle linked list, `_refresh_body_particle_contact_state` and the two contact buffer-size arguments are gone. The `SolverVBD` truncation kernels already launch per contact (`solver_vbd.py:2836-2905`).
