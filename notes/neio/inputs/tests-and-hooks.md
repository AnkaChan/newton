# NeIO stage 1: tests, demos, training hooks, risks

Input of `neio.md`. These parts belong to the implementation plan that follows the agreed chapters. The task asked for them next to the design, so they are recorded here.

## 1. Hooks for training

Not built in stage 1. The design keeps these doors open:

- `step` is inference only, under `torch.no_grad`. A Trainer calls the phases of chapter 1.6 itself, as the Trainer of the hex solver does.
- `_solve_rigid_body_iteration` and `_solve_particle_iteration` return the update with its autograd graph when grad is enabled. The optimizer inputs are snapshots then, as the hex solver does (`nio/solver.py:392-399`).
- An optimizer instance can be handed to a new solver (`bind`), so the parameters outlive a model.
- `_evaluate_forces` can run at any iterate. For a loss `E(x + d)`, the gradient with respect to `d` is minus the force at `x + d`. So a Trainer needs no differentiable Warp kernel; one custom autograd function with the force pass as its backward is enough. The `SolverVBD` kernel modules have `enable_backward=False` (`particle_vbd_kernels.py:50`, `rigid_vbd_kernels.py:43`).
- An energy value (for loss scaling and a guard) needs energy kernels. They do not exist in `SolverVBD`. This is work of the training stage.
- `reset(world_mask)` clears the history per world.
- The history option and the group index of chapter 2.5 are data, so a Trainer can train any arm.

## 2. Tests and first demos

Comparisons to a reference are loose (D13): the references may not be deterministic either.

Tests:

| # | Test | Passes when |
|---|---|---|
| T1 | checkpoint load | both files load with `strict=True`; an unsupported config value raises |
| T2 | network parity | recorded input and output tensors of the source networks, stored once under `experiments/neio-reference/`, are reproduced by `NeIONetwork` within a float tolerance |
| T3 | frame equivariance | a rotated state gives the rotated update, within a tolerance, for both optimizers |
| T4 | force terms | the cubic law against its formula (sphere on plane); a ball joint gives `f = k C`; body-particle forces sum to zero over both sides; forces are zero at rest without gravity |
| T5 | kinematic rows | pinned particles and kinematic bodies do not move by the optimizer |
| T6 | validity guard | a non-finite row of an update becomes a zero row; its group gets the start history and moves again in the next iteration; other groups keep their history |
| T7 | history option | the three arms run; `"clear"` restores the start values |
| T8 | groups | two articulations and two cloth pieces in one world give four groups |
| T9 | capture | `step` records and replays under `wp.ScopedCapture` |
| T10 | reset | `reset` restores the state and clears the history of the masked worlds |

Every demo authors `shape_margin` = 2.5 mm per shape, which gives the 5 mm body-body band of the rigid checkpoint's training (Anka, 2026-11-25).

Demos, each with a video and the gradient norm left per step (after the iterations against the step start, as error left in percent):

| # | Demo | Shows |
|---|---|---|
| E1 | a rigid chain (revolute joints, one rod chain) | NeIO rigid alone |
| E2 | a cloth on a rigid body (a free box, two-way) | NeIO deformable, rigid-soft contact, self-contact |
| E3 | a tet ball on a rigid plate | NeIO deformable on tets |
| E4 | a coupled grasp (a gripper closes on a soft object and lifts it) | both optimizers, friction |

For E1 and a hanging cloth (no contact), `SolverVBD` with many iterations is a loose position reference.

## 3. Risks

Risks, each a thing to measure in the demos:

| # | Risk |
|---|---|
| R1 | The normalisation groups (D6) differ from training. A single free body is a group of one. |
| R2 | The local frame was not tested on tets. Interior particles have no face and get the fixed rest axis. |
| R3 | FP32 with stiff joint penalties (up to 3e6 N/m in training). |
| R4 | The networks move a little at zero gradient (the source reports drift at rest). |
| R5 | Newton's default joint stiffness is 1e5 for linear and angular rows; training had `k_ang` up to 3e4. |
| R6 | The deformable checkpoint trained at one time step (1/300 s) and contact stiffness 1000 N/m. |
| R7 | `DISTANCE` joints are not supported by the `SolverVBD` joint evaluator; the rigid checkpoint trained on them. Stage 1 refuses them. |
| R8 | The start of the iterate includes gravity (D8); the sources started at `x + dt v`. |
| R10 | Contact damping (D15) is a force the checkpoints did not train with. |
| R9 | The default of 10 iterations (D14): the deformable checkpoint trained at 30. |
