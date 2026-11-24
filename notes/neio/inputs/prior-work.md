# NeIO port: prior work

Date: 2026-11-24. Short study for `design.md`. Every statement has a file and line, or is marked as an inference.

Origin of the networks (the only line with the old names): the deformable network comes from the LeCO study checkout `DS:` = `/home/horde/Code/Graphics/study/leco-equivariant/leco/_src/`, the rigid network from `RS:` = `/home/horde/Code/Graphics/study/leco-rigid/leco/_src/`.

Other path prefixes, all in the worktree `/home/horde/Code/Graphics/newton-working-copies/neio-port`:

| Prefix | File |
|---|---|
| `VS:` | `newton/_src/solvers/vbd/solver_vbd.py` |
| `VP:` | `newton/_src/solvers/vbd/particle_vbd_kernels.py` |
| `VR:` | `newton/_src/solvers/vbd/rigid_vbd_kernels.py` |
| `SB:` | `newton/_src/solvers/solver.py` |
| `NS:` | `experiments/nio/solver.py` |
| `NO:` | `experiments/nio/optimizer.py` |

## 1. What `SolverNIO` and `NIOOptimizer` give today

- `SolverNIO(SolverBase)` runs three phases on hex corners: `_initialize_corners`, `iterations` times `_solve_corner_iteration`, `_finalize_corners` (`NS:239-252`).
- It is tied to the hex tables. It refuses a model without `nio:body` (`NS:167`). Every buffer is `corner_*` (`NS:187-191`).
- One iteration (`NS:385-406`): forces at the iterate, `optimizer.iterate(data, clear_history)`, zero the rows that are not finite, add the displacement in place, `optimizer.commit(applied)`.
- `step` runs under `torch.no_grad` with torch on Warp's stream, so the caller can capture it with `wp.ScopedCapture` (`NS:217-236`, `:241`).
- `NIOOptimizer(torch.nn.Module)`: a registry by name (`NO:45-64`) and five hooks: `initialize`, `iterate` (abstract), `commit`, `reset`, `bind` (`NO:73-92`).
- `NIOStateData`: `dt`, `corner_q_prev`, `corner_qd_prev`, `inertia`, `corner_q`, `corner_forces`, `contacts` (`NO:16-30`). SI, torch views.
- Rulings that still hold (nio-refactor `decisions.md`, 15 to 39): the solver is decoupled from the optimizer; everything is flat; SI at the boundary; forces at the start of every iteration; no energy in the loop; the validity guard is a zero row; a Trainer calls the phases; `step` is inference only.

Decision D1 of this task: `SolverNeIO` does not derive from `SolverNIO` and shares no base with it. The protocol is rebuilt under the NeIO name with the same five hooks.

## 2. What `SolverVBD` does per phase

`step(state_in, state_out, control, contacts, dt)` (`VS:2361-2368`), in order (`VS:2395-2437`):

| # | Phase | Particles | Bodies |
|---|---|---|---|
| 1 | `_pre_initialization_detection` (`VS:2411`, `:4371-4383`) | detection on `state_in` | same |
| 2 | `_initialize_rigid_bodies` (`VS:3345-3562`) | | body-body contact lists; `forward_step_rigid_bodies` (`VR:3952`) writes `body_inertia_q`; joint duals initialised; `_refresh_body_particle_contact_state` (`VS:3200-3291`) builds the per-body lists and the per-particle linked list |
| 3 | `_initialize_particles` (`VS:3014-3051`) | `forward_step` (`VP:1408-1435`): `particle_q_prev = x`, `inertia = x + v_new dt`; then `_penetration_free_truncation` | |
| 4 | post-init detection (`VS:2420-2423`) | optional | optional |
| 5 | iteration loop (`VS:2425-2432`) | `_solve_particle_iteration` (`VS:3564-3744`), second | `_solve_rigid_body_iteration` (`VS:3746-4081`), first |
| 6 | finalize | `_finalize_particles` (`VS:4233-4244`): `v = (x - x_prev) / dt` | `_finalize_rigid_bodies` (`VS:4246-4296`): `update_body_velocity` (`VR:6732-6794`) |

Inside one iteration:

- Bodies, Gauss-Seidel over `model.body_color_groups` (`VS:3802`). Per colour: `accumulate_body_particle_contacts_per_body` (`VS:3807`), `accumulate_body_body_contacts_per_body` (`VS:3852`), `solve_rigid_body` (`VS:3899`; kernel `VR:5672-5944`, one 6x6 solve). After the colours: the dual updates (`VS:3979`, `:4011`, `:4034`).
- Particles, Gauss-Seidel over `model.particle_color_groups` (`VS:3590`). Per colour: `gather_particle_body_contact_force_and_hessian` (`VS:3593`), springs (`VS:3630`), `accumulate_self_contact_force_and_hessian` (`VS:3650`), `solve_elasticity` (`VS:3674-3741`), `_penetration_free_truncation` (`VS:3742`).
- The particles see the body poses that the same iteration just updated (`VS:3574`).

Data carried between phases: `particle_q_prev`, `inertia` (`VS:942-945`); `particle_forces`, `particle_hessians` (`VS:1007-1008`); `particle_displacements`, `pos_prev_collision_detection`, `truncation_ts` (`VS:1017-1019`); `body_q_prev`, `body_inertia_q` (`VS:1137-1139`); `body_forces`, `body_torques`, `body_hessian_*` (`VS:1145-1154`); the per-body and per-particle contact lists (`VS:1158-1174`, `:1260-1261`); joint penalties and duals (`VS:1177-1215`).

Collision: the caller passes `contacts`, or the solver owns a `CollisionPipeline` and detects at the slots `PRE_INIT`, `PRE_POST_INIT`, `ITERATIONS` (`SB:201-227`, `:274-275`, `:381-394`).

Note: `step` changes `state_in.particle_q`, `state_in.body_q` and `state_in.body_qd` in place and copies to `state_out` (`VS:3744`, `VR:6759-6789`).

## 3. Where the rigid-soft contact of `SolverVBD` lives

- Records: `Contacts.soft_contact_count`, `soft_contact_indices`, `soft_contact_barycentric`, `soft_contact_shape`, `soft_contact_body_pos`, `soft_contact_body_vel`, `soft_contact_normal` (`newton/_src/sim/contacts.py:372-405`).
- Force law: `_compute_body_particle_contact_force` (`VR:1993-2026`), normal part `_evaluate_rigid_soft_contact_force_norm` (`VR:1961-1989`). Default `E = 0.5 k (r - d)^2`, `r = particle_radius + shape margin`, active for `r - d > 0` (`VR:2071-2075`).
- Friction: `compute_projected_isotropic_friction` (`VR:2279-2314`), ramp `_regularized_coulomb_scale` (`VR:1030-1041`). Slip since step start, fixed normal, `eps_u = friction_epsilon * dt`.
- Material: `k` and `kd` are means of `model.soft_contact_ke/kd` and `shape_material_ke/kd`; `mu` is the geometric mean (`VR:1000-1016`, `:4891-4934`).
- Particle side: `_eval_body_particle_contact` (`VR:2030-2108`), `_eval_soft_ef_contact` (`VR:2112-2218`), kernel `gather_particle_body_contact_force_and_hessian` (`VP:2202-2324`).
- Body side: `accumulate_body_particle_contacts_per_body` (`VR:5489-5668`); `f_body = -f_soft`, `tau = r x f_body` (`VR:5652-5662`). The reaction goes into `body_forces` and `body_torques`, not into `state.body_f`.
- Lists: `init_body_particle_contacts` (`VR:4891`), `build_body_particle_contact_lists` (`VR:4074`), `build_particle_body_contact_adjacency_active` (`VP:2174`).
- Truncation: `_penetration_free_truncation` (`VS:2906-3012`) with `apply_planar_truncation_parallel_by_collision` (`VP:2011`), `apply_rigid_soft_truncation` (`VR:7492`), `apply_truncation_ts` (`VP:2151`).
- Self-contact detector: `TriMeshCollisionDetector` (`newton/_src/geometry/tri_mesh_collision.py:371`).

Reuse limits:

- `solve_elasticity` joins the force evaluation with the 3x3 solve; it gives no force output (`VP:2684-2686`).
- `solve_rigid_body` joins the force evaluation with the 6x6 solve (`VR:5919`).
- The pure evaluators are reusable: `evaluate_volumetric_neo_hookean_force_and_hessian` (`VP:178`), `evaluate_neo_hookean_membrane_force_hessian` (`VP:532`), `evaluate_dihedral_angle_based_bending_force_hessian` (`VP:694`), `evaluate_joint_force_hessian` (`VR:2814`).
- The kernel modules have `enable_backward=False` (`VP:50`, `VR:43`).

## 4. What each learned optimizer needs and gives

| | Deformable | Rigid |
|---|---|---|
| Node | particle | body |
| Input per node | 9 numbers: current gradient, last gradient, last update, each a 3-vector in the fitted local frame (`DS:nn/features.py:58-80`, `DS:nn/network.py:299-308`) | 18 numbers: the same three, each a 6-vector (translation, rotation) in the body frame (`RS:nn/features.py:134-191`) |
| Normalisation | both gradients divided by the RMS of the current gradient over the free nodes of the group; the last update divided by `exp(log_scale)`; then `10 tanh(x / 10)` | the same |
| Not an input | mass, dt, material, positions | the same |
| Graph | mesh edges both ways plus self loops (`DS:solver/solver_learned.py:50-53`) | joint edges both ways plus self loops; no contact edge, no edge to the world (`RS:rigid/model.py:152-155`) |
| Network | encoder `Linear(9,96)`, SiLU, `Linear(96,96)`; one mean block; output norm; direction head to 3 with `tanh`; scale head to 1 on the group mean (`DS:nn/network.py:217-236`, `DS:nn/gnn.py:8-41`) | the same shape with width 192, 18 inputs, 6 outputs for both heads (`RS:nn/network.py:54-188`) |
| Step scale | `log_scale += 2 tanh(c / 2) - 1` per iteration, start `log(1e-4)`; one value per group, copied to 3 axes | the same, 6 values per group |
| Output | displacement = frame x (`exp(log_scale)` x direction) [m] | body update: `x += R du`, `q = q exp(dtheta)` (`RS:rigid/lie.py:48-50`) |
| History | last gradient, last update (the applied move), log scale (`DS:sim/state.py:10-24`) | the same (`RS:rigid/solver.py:65-71`) |
| Per iteration | one gradient of the summed objective; no Hessian | the same, by torch autograd (`RS:rigid/energy.py:236-242`) |
| Checkpoint keys | `config`, `network`, `step`, `contact_scale` | `config`, `network`, `step`, `optimizers` |
| State dict | 24 float32 tensors: `input_encoder.0/2`, `blocks.0.norm1/projection/norm2/mlp.0/mlp.2`, `output_norm`, `direction_head.0/2`, `scale_head.0/2` | the same names; 451,212 parameters |

Local frame of the deformable (`DS:nn/local_frame.py:29-78`): rest frame `Q = [u, v, N]` from the area-weighted rest vertex normal and the projected up axis; a vertex without a face gets a fixed axis (`:39`). Per iteration: the covariance of current against rest 1-ring vectors, `wp.svd3`, `R = U diag(1, 1, det) V^T`, frame `F = R Q`.

History across time steps, verified 2026-11-24: both sources create the history once and never clear it at a step boundary (`DS:solver/solver_learned.py:105-106`, `:183`, `:187-195`; `DS:training/batch.py:239-240`; `RS:rigid/solver.py:73-80`, `:190-202`).

Group in the sources: the deformable uses one group per mesh; the rigid uses one group per world (`RS:rigid/model.py:19-20`). A rigid training world held one chain of 1 to 8 links plus 0 to 3 free bodies, or a whole Newton scene (`RS:rigid/scenes.py:56-82`).

## 5. What the solvers compute differently

| Item | Sources | `SolverVBD` | NeIO (decision) |
|---|---|---|---|
| Method | network update from the gradient, all nodes at once | block Newton solve per node, Gauss-Seidel by colour | network update, all nodes at once |
| Inertial target | `x + dt v`; gravity is an energy term (`DS:solver/solver_learned.py:95-97`) | `x + dt v + dt^2 (g + f / m)` (`VP:1408-1435`) | as `SolverVBD` (D8). The gradient is identical in both forms |
| Membrane, bending, tets | the `SolverVBD` forms, own kernels (`DS:solver/elasticity.py`) | `VP:178`, `:532`, `:694` | the `SolverVBD` evaluators |
| Joints | plain penalty `0.5 k_lin |C_lin|^2 + 0.5 k_ang |C_ang|^2` (`RS:rigid/energy.py:163-171`) | compliant ALM or legacy AVBD with duals | plain penalty, no ALM (D5) |
| Contact normal law | cubic: `p = max(r - d, 0)`, `E = k p^3 / (3 r)` (`RS:rigid/energy.py:210-215`, `DS:solver/contact.py:7-13`) | quadratic, optional log barrier | cubic (D11) |
| Friction | `mu N (2 s/eps - (s/eps)^2)` below `eps = 0.01 m/s * dt`, load fixed (`RS:rigid/energy.py:215-226`) | the same function (`VR:2279-2314`, `:1030-1041`) | the `SolverVBD` function |
| Detection | own (deformable); Newton `CollisionPipeline` once per step (rigid, `RS:rigid/contact.py:19-69`) | Newton | Newton (D11) |
| Truncation | own DAT, a copy of Newton's separators (`DS:solver/dat.py:53-94`) | `_penetration_free_truncation` | the `SolverVBD` truncation |
| History across steps | carried | none (duals decay by `rigid_avbd_gamma`) | carried by default, options to clear (D7) |
| Group | mesh; world | none | articulation; deformable (D6) |
| Precision | deformable FP32 or FP64; rigid torch | FP32 | FP32 |

## 6. The two coupling attempts

- Cable hand (`study/` checkout of the cable-hand task, `coupled/solver.py:57-70`, `:156-181`): one summed objective, one gradient, both networks step from the same iterate. The order "bodies first, then particles" was unstable in every test; cause not examined. Stiff two-way attachments (1e5 N/m) made a body and its attached particles one stiff group that separate updates resolve slowly.
- Trash bag (`full_sim.py:366-396`): cloth network against recorded kinematic colliders and a hand-written apple solver. Lessons: pins must be exempt from truncation; one-way recorded colliders load the cloth wrongly; the trained contact stiffness of 1000 N/m was too soft there.
- Neither attempt uses the `SolverVBD` body-particle kernels. Both use their own contact code.

## 7. Stated limits of the checkpoints

- Deformable (reports of 2026-11-13, 11-16, 11-17): trained at one time step (1/300 s); fails for stiff material (`E dt^2 / (rho h^2)` of 161 fails, 16 works); drift at rest; the local frame was not tested on tets, where interior vertices have no face (inference from `DS:nn/local_frame.py:39`).
- Rigid (reports of 2026-11-19, measured on an earlier checkpoint, not on `rigid_c`): 0.1 mm joint error at 30 iterations up to 3e6 N/m, 47 mm at 1e7 N/m; stiff terms on light bodies fail at 10 iterations.
- `rigid_c` trained on: all joint kinds, drives, floating chains, Newton assets; time steps 1/120 to 1/250 s; `k_lin` 1e4 to 3e6, `k_ang` 1e2 to 3e4, contact stiffness 1e4 to 1e5, friction 0.2 to 1.0; 10, 20 or 30 iterations (`experiments/neio-reference/checkpoints/rigid_c/config.json`).
