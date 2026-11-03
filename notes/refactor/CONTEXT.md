# NIO refactor language

The vocabulary of the NIO refactor: the Newton-native solver (`SolverNIO`) and the neural optimizers it drives.
It extends the LIDO glossary (`CONTEXT.md` of the `learned-instrinic-solver` clone) and wins where the two differ.

## Language

**Physical step**:
One implicit-Euler time step of size dt from `state_in` to `state_out`.
_Avoid_: step (alone, when an iteration is meant), frame

**Iteration**:
One update of the candidate inside a physical step; a physical step runs K iterations.
_Avoid_: query (hard rule, Anka 2026-10-23), pass, sweep

**Candidate**:
The current corner positions inside a physical step, the point the next iteration starts from.
_Avoid_: x (in prose), proposal

**Displacement**:
What one iteration returns: the change of the candidate, one vector per corner, zero on pinned corners.
_Avoid_: correction, update, delta

**Solver**:
`SolverNIO`, the Newton `SolverBase` that owns the physical state, the physical objective, the contacts and the
step loop, and is independent of any network design.
_Avoid_: step driver, wrapper, SolverLIDO

**Optimizer**:
An `NIOOptimizer` subclass, an `nn.Module` that maps the solver's physical view of a step to the displacement of
one iteration and keeps its own internal state. It may hold any parametrisation (modes, frames, fusion, graph,
none) and the solver does not know which.
_Avoid_: network (for the whole module), step, model (the Newton model is the model)

**Volumetric NIO**:
Today's hex-cell NIO as an optimizer, `VolumetricNIO` (chapter 5): the cell-graph transformer with FiLM
conditioning, the 21 mode targets per cell, the frozen cell frames, the least-squares fusion to a corner
displacement and the learned translation head of the free bodies. "Network" means the module tree (the parameters)
only; the frames, the features, the fusion and the history are the optimizer's own pipeline around it. Ported from
`experiments/lido` with the parameter names unchanged, the old behaviour kept unless it is a bug (Anka, 2026-11-03,
chat). Future cloth or rod optimizers get their own names.
_Avoid_: the network (for the whole optimizer), v8, LIDO (for the ported class)

**History**:
The volumetric optimizer's memory of the previous iteration: the projected gradient and the achieved mode update
per cell, and a valid flag per body, read by the network as six of its node blocks. Written at every `commit`;
invalid at the start of every physical step and after the perturbation (`clear_history`), cleared per world by
`reset`. The old code carried it across physical steps; Anka called that a bug (2026-11-03, chat).
_Avoid_: momentum, memory (alone), state (that is the solver's)

**State data**:
`NIOStateData`, the solver's physical view of one step handed to the optimizer: dt, step-start positions and velocities, inertial prediction, the iterate, the forces at the iterate, the contacts.
_Avoid_: context, batch, step data

**Phase**:
One of the internal methods `step` runs in order: `_pre_initialization_detection`, `_initialize_corners`,
`_solve_corner_iteration` (K times), `_finalize_corners`. `step` runs them under `torch.no_grad`; the Trainer calls
them itself so it can put its loss between two iterations (VBD's word: `solver_vbd.py:2371`, "3-phase structure").
_Avoid_: stage, sub-step

**Trainer**:
`NIOTrainer`, the training loop: it drives the solver's phases on training scenes, builds the loss from the
physical objective and updates the optimizer's parameters. The solver carries no training code (R1); scene
generation is not part of the Trainer (Anka, 2026-10-26, chat).
_Avoid_: runner, train step (for the whole loop)

**Update**:
One parameter update of the optimizer from one loss. One iteration is one update (Anka, 2026-10-26, chat: option
(a)); the candidate, the forces and the optimizer's history enter the next iteration detached, so the K iterations
of a physical step are K independent samples. Unrolling a physical step into one update is a fork (F12), not the
design.
_Avoid_: step (for an update), epoch step

**Loss**:
The training scalar of one update: the change of the physical objective from the start candidate of the iteration
(E_before, detached) to the new candidate (E_after, with graph), normalised by a scale. The energies are the flat
cell and corner sums reduced per world; the scale and the floor are per world (Anka, 2026-10-27, chat: "按 world
分开也行"); one scale for the whole system is fork F13. Never per body: contact couples the bodies of a world
(Anka, 2026-10-27, chat). E_before of iteration k is E_after of iteration k-1, detached; the Trainer evaluates the
energy once per iteration, plus once at the step start and once after a perturbation (Anka, 2026-10-31, chat).
The form is fixed to today's default branch: asinh(E_after / scale) plus `energy_increase_weight` times
asinh(relu((E_after - E_before) / scale)), scale = max(|E_before|, floor), worlds equally weighted; the five loss
switches of today are not switches any more (switch inventory of 2026-10-21; Anka, 2026-11-02, chat).
_Avoid_: energy (alone), objective, per-body loss

**Perturbation**:
The Trainer's random displacement of the start candidate of a physical step: written to `state_out.nio.corner_q`
after `_initialize_corners`, before the first iteration (`clear_history=True`). Ported from the legacy candidate
noise with its parameters (`step.py:600`, `augment.py`; Anka, 2026-10-31, chat). Not part of the solver.
_Avoid_: noise (alone), augmentation, jitter

**Guard**:
The Trainer's test of a world after an iteration: the world's energy is finite and at most `blowup_energy_factor`
times its floor. Energy only: penetration is not a failure (Anka, 2026-10-31, chat). A failed world leaves the loss
and keeps its iterate at the start of the failed iteration for the rest of the physical step (a non-finite forward
would reach the shared parameters through 0 x NaN in backward); at the end of the step it goes back to the model's
initial state through `SolverNIO.reset(state_in, world_mask)`, when the solver holds nothing physical, and keeps
training. It is not replaced, because the W worlds share one Newton model and a new scene needs a new model (Anka,
2026-10-31, chat). Keeping a failed world inactive until the batch ends is fork F14. Distinct from the solver's
validity guard (chapter 2), which zeroes non-finite displacement rows inside an iteration.
_Avoid_: reset (for the test), failure check, blow-up detector

**Batch**:
One Newton model with W worlds, one scene per world, and its two states. The Trainer runs a batch for H physical
steps of K iterations each; (K, H) is one pair per batch, because K is the Trainer's loop count and H the model's
lifetime (Anka, 2026-10-31, chat; confirmed 2026-11-02, "fine, keep it this way"). After H steps the whole batch is replaced by the next one from the scene source;
a failed world inside the batch is reset, never replaced, because the worlds share the model.
_Avoid_: scene (for the whole model), episode, job (for the model)

**Job**:
The (K, H) of one batch, drawn as today from the growth table of the epoch: H ~ U{1..H_max}, K uniform over the
powers of two at most K_max with K H at most the budget cap (`jobs.py:22-26, 55-60`).
_Avoid_: schedule, task, curriculum (for one draw)

**Scene source**:
The caller's object that yields the next batch: a finalised model built with `ModelBuilderNIO`, its seeds set, and
dt. `train(job, epoch)` gives the batch of a job, `validation()` the fixed held-out batches. Scene generation is
outside the Trainer (Anka, 2026-10-26, chat); `SceneSourceV5` (chapter 4) is the legacy-equivalent source.
_Avoid_: generator (a torch.Generator is a generator), dataset, loader

**Scene**:
The content of one world: the bodies with their shape, material, pose, velocity, pins and field seed, the static
faces, and the contact constants; today's `SceneV5` record, in SI. One scene per world, W scenes per batch.
_Avoid_: batch (for one scene), world (for the content)

**World**:
A Newton world: the slot that holds one scene. The entities of one world pair with each other and with the global
entities (the ground plane) only.
_Avoid_: scene (for the slot), environment, rank

**Static faces**:
The fixed contact quads of a scene: walls, ramps and slabs, the four walls of the well, and the quads placed near
pinned bodies; one static mesh shape per world, particles only.
_Avoid_: obstacles, colliders (alone)

**Contact constants**:
A scene's kappa (ke / (E h)), beta (kd / (ke dt)) and mu_f (the friction coefficient), drawn per scene. They live
where Newton keeps contact material: as the shape material of the world's ground plane and static faces, and, as
the means over the worlds, as the model's particle-side `soft_contact_*` (Anka, 2026-11-02, chat).
_Avoid_: contact parameters (for the solver's own options), kappa alone (for all three)

**Prescribed motion**:
Positions and velocities written into the pinned corners of a body before a physical step, from a schedule (the
translate, rotate and separate manipulations). A held pin has none: it keeps the incoming state. The scene source
writes them through `prescribe(model, state, steps, dt)` from the schedule it keeps per model; the solver and the
model carry nothing of it (Anka, 2026-11-02, chat: "manipulation should never be a part of the solver"). The clock
counts physical steps per world since its start or its last reset.
_Avoid_: animation, kinematic target

**Pre-roll**:
Inference-only physical steps a new batch runs before its training window, n ~ U{0..pre_roll_max_steps}, at the
last growth stage only, as today (`runner.py:251-259`); the same guard applies. An option of the Trainer.
_Avoid_: warm-up (that is the learning rate), burn-in

**Validation**:
The Trainer's epoch-end check on the scene source's validation batches: `SolverNIO.step` only (inference, the
deployment path) for the stage's (K_full, H_full); the selection metric is the mean final force residual of the
surviving worlds, eligible only when every world survives, as today (`report.py:375, 396-412`). Full horizon only;
the fixed-state "cheap" validation of today goes (Anka, 2026-11-02, chat). The step cap of today's network is not
the Trainer's: no callback from validation to the optimizer (Anka, 2026-11-02, chat). The set is fixed for the run,
and the scene source owns it, count and seeds (Anka, 2026-11-02, chat).
_Avoid_: test, evaluation (for the metric), benchmark (that is the offline campaign)

**Rank**:
One training process on one GPU; `rank_count` processes train together. Multi-GPU training is part of the design,
not a fork: jobs are assigned to ranks by LPT with a common update count U, gradients are averaged across ranks by
one all-reduce after backward (no DDP wrapper, so the solver and the optimizer never see the ranks), an idle rank
contributes zero gradients, rank 0 validates and writes checkpoints (Anka, 2026-11-02, chat: "the multi GPU is the
most [important] training feature"). A single process is rank_count = 1.
_Avoid_: world size (a Newton world is a scene slot), node, device (for the process)

**Physical objective**:
The incremental potential of one physical step (inertia, elasticity, damping, contact), the scalar every
iteration lowers; the solver evaluates it and its gradient.
_Avoid_: loss, energy (when the training loss is meant)

## Relationships

- A **Physical step** runs K **Iterations** on one **Candidate**.
- The **Solver** owns the **Candidate** and the **Physical objective**; the **Optimizer** owns nothing physical.
- Each **Iteration** asks the **Optimizer** for one **Displacement**, then the **Solver** evaluates the **Physical objective** at the new **Candidate** and accepts or rejects it per body.

## Flagged ambiguities

- "query" was the LIDO name for an iteration; retired (Anka, 2026-10-23: "never use query, uniformly use iteration").
- "local-global", "local frame", "fusion" are properties of one optimizer family, not of the solver (Anka, 2026-10-23:
  "要尽可能抽象，谁说就一定要是 local-global").
- "keep the old behavior" (Anka, 2026-11-03) is the porting rule of chapter 5 and has one exception, a bug: the
  history carried across physical steps, the attention backward lane race, the plain mean in the fusion gradient.
