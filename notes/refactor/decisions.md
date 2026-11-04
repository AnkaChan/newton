# NIO refactor: requirements and decision log

Extracted from the task notes of 2026-10-21 (AI-Logs/Newton/tasks/nio-design-digest/notes.md). Every row of the
decision log is pending until Anka marks it. Details and evidence: `inputs/hard_bounds.md` (section numbers in the
IDs), `inputs/switch_inventory.md`, `inputs/design_digest.md`.

## Requirements

R1. The forward path (`Step.prepare` / `query` / `advance`) is the inference path and must be clean: no training-only
    code in it. The candidate perturbation must come from the augmenter, not from `Step`. `prepare` takes an
    initialization (the step's starting candidate) as an argument; the training loop builds it with the augmenter and
    passes it in. What leaves `Step` today (bb613eab3): the `augmenter` / `noise_prob` / `noise_range` parameters
    (`step.py:153-155, 192-194`), the two noise branches in `prepare` (`step.py:571-592`), `_perturb_batched`
    (`step.py:600-620`) and the `perturb` flag of `prepare` (only `tests/test_step.py:219` passes it). Callers that
    pass generators today: `runner.py:143, 397, 488, 610`, `validation.py:115, 236`. Callers that already run without
    noise and would pass nothing: `rollout.py:235`, `newton_solver.py:343`, `equilibrium_finetune.py:490`.
    The benchmark's "noisy pass" (`docs/benchmark_design_20261008.md:73`, x_0 = Y + stored noise) is a natural user of
    the initialization argument.

R2. Translation head: a separate input `c_inertia - c_cur` (details: friction_concerns.md section 4 item 10).

R3 (Anka, 2026-10-21): the switch inventory (`switch_inventory.md`, page nio-switch-inventory-20261021) is an input of
    the refactor, not a review item now. The keep / drop / merge pass over its rows happens inside the refactor, before
    the switches are rebuilt as one schema with one default, one validation and one read site (section 12 item 6).

R4 (Anka, 2026-10-21): no hard bound on a physical quantity that has no natural bound. The audit `hard_bounds.md`
    lists every clamp, cap and cut-off (A output caps, B input clips, C detection cut-offs, D data and guard bounds);
    each one is a row of the decision log (R4-A1 to R4-D6) and the five probes of its section 8 (R4-M) run before
    the rows A5, B1, C1 and C2 are decided.

R5 (Anka, 2026-10-21): `add_hex_body` belongs on the builder. Make a `NIOBuilder(newton.ModelBuilder)` with
    `add_hex_body(...)` as a method that keeps the body registry on the builder, and override `finalize()` so the
    registry lands on the model there; that removes the free function `add_hex_body` and `attach_bodies`
    (`newton_solver.py:87-137`). Decision row added to the log: pending, to be done in the refactor.

R6 (Anka, 2026-10-21): one entry point. The forward step (prepare, iterations, advance) is built into Newton's
    infrastructure as THE single entry point, and that entry point adapts to every input: box, voxel and later tet
    bodies, every pin kind, every contact kind, Newton's own state and contacts. Today NIO is built standalone and
    pushed into Newton through the `SolverLIDO` wrapper (`newton_solver.py:316-367`); it must be built natively in
    Newton instead. State at bb613eab3: 24 files drive `Step.prepare` / `Step.advance` themselves (runner, rollout,
    validation, newton_solver, fem_accuracy, convergence_study, render_scenes, the bench and equilibrium scripts, ...),
    each with its own batch set-up; the Newton path accepts only box grids with the box pin set (R5 note, R-boxonly).
    Decision row added: pending, to be designed in the refactor together with R1 (clean forward path) and R5
    (NIOBuilder).

R7 (Anka, 2026-10-23): `SolverNIO.step` is graph-capturable by the caller (`wp.ScopedCapture`, as every Newton solver); a
    design that cannot be captured is a design error. The optimizer's capturability (static shapes, no host
    synchronisation) is the optimizer's own responsibility; the solver owns no capture of its own (today's
    `CapturedQuery`, `capture.py:86`, goes).

## Decision log

| ID | Item | Where | Decision |
|---|---|---|---|
| R1 | Forward path clean: candidate perturbation out of `Step.prepare`, into the augmenter; `prepare(candidate=None)` | `step.py:571-592, 600-620` | pending |
| R2 | Translation head input c_inertia − c_current as its own channel | `step.py:82-125`, `global_translation.py:77-78` | pending |
| R3 | Switch inventory: keep / drop / merge per row, then one schema, one default, one validation, one read site | `switch_inventory.md` | pending |
| R4-A1 | Per-cell step cap 0.05 and its ramp (capped forms) | `network.py:537`, `train.py:95-100` | pending (TODO 9 says delete) |
| R4-A2 | Squash of the correction direction | `network.py:551` | pending |
| R4-A3 | Learned translation cap 0.2 cell per iteration ("absolute") | `step.py:441-442` | pending |
| R4-A4 | "scaled" range s in (0, 2) | `step.py:431` | pending |
| R4-A5 | Newton trust region max(1 cell, 2 × inertial) ("implicit_contact", "scaled", C0) | `step.py:499-508, 287-293` | pending |
| R4-A6 | Bounded proposal check, scales 1 to 1/8 | `proposal_check.py:39` | pending |
| R4-A7 | Direction floors eps 1e-3 | `network.py:39, 43`, `step.py:54` | pending |
| R4-B1 | Feature clip ±10 body-RMS units on gradient and history blocks | `features.py:84-86` | pending |
| R4-B2 | Token mass-ratio clip ±7 | `contact.py:863` | pending |
| R4-B3 | Token radius cap 10 r | `contact.py:873` | pending |
| R4-C1 | One frozen pair list per step, margin r + |v| at X | `step.py:595`, `contact.py:271-284` | pending (collision refactor) |
| R4-C2 | M_PAIR = 4 partners per sample; overflow never read | `contact.py:69, 535` | pending (collision refactor) |
| R4-C3 | Lateral rule, offset below r | `contact.py:361-363` | pending (collision refactor) |
| R4-C4 | One-sided disc, gap ≥ −r | `contact.py:278` | pending (collision refactor) |
| R4-C5 | Normal opposition rule | `contact.py:276` | pending (collision refactor) |
| R4-D1 | Training motion ≤ 0.6 cell per step, pins ≤ 0.05 | `scenes_v5.py`, `pinning.py:45` | pending |
| R4-D2 | Penetration guard 3 r | `runner.py:620-636` | pending |
| R4-D3 | Energy blow-up guard 1e6 × floor | `runner.py:627` | pending |
| R4-D4 | kappa range (10, 1000) and stiffness floor | `scenes_v5.py:914`, `scenes.py:35-39` | pending |
| R4-D5 | Material band (wave speed ≥ 15 m/s, bands 3 and 10) | `scenes_v5.py:802-823` | pending |
| R4-D6 | Candidate noise RMS 0.01 to 0.10, probability 0.5 | `step.py:571-592` | pending (moves with R1) |
| R5 | `NIOBuilder(newton.ModelBuilder)` with `add_hex_body` as a method and `finalize()` attaching the registry; drop the free functions | `newton_solver.py:87-137` | pending |
| R6 | Forward step native in Newton as the single entry point for every input (box, voxel, tet, all pins, all contacts); retire the standalone drivers and the `SolverLIDO` wrapper | `newton_solver.py:316-367`; 24 driver files | pending |
| R7 | `step` capturable by the caller; optimizer capturability is the optimizer's job; no solver-owned capture | `capture.py:86-130`, `newton_solver.py:365-371` | decided 2026-10-23 (chapter 2, F7 closed) |
| R4-M | The five probes of `hard_bounds.md` section 8 (feature-clip saturation, trust-region hit rate, overflow share, contacts missed by the frozen list, token clips) | benchmark states | pending: run before deciding A5, B1, C1, C2 |

## Decisions taken in review

- 2026-10-21 (Anka, chat): (1) the proxy vertices go into the Newton particles, not the cell corners; (2) the cell corners
  are a separate array (`nio:corner`, state as STATE custom attributes); (3) the solver updates the proxy from the
  corners; (4) a given proxy mesh is used, without one the builder makes a proxy from the cell-mesh surface with
  duplicated corners, for compatibility. Reason: Newton is used for its collision-detection framework, which is bound
  to particles. Closes forks F1 and F2 of chapter 1.
- 2026-10-21 (Anka, PR #1 review round 1, seven comment threads; applied 2026-10-22): (5) the material arguments are
  `k_mu`, `k_lambda`, `k_damp`, the names of `add_soft_mesh`, stored per cell as `TetMesh` stores them (closes F4);
  E and nu are not arguments, `units.lame` already converts. (6) One radius, `particle_radius`: the Newton particle
  radius of the proxy particles, no per-vertex override. (7) A given collision mesh is used as given; no
  proxy-specific arguments (`proxy_radius`, `proxy_stiffness` removed). (8) The contact arguments are `contact_ke`,
  `contact_kd`, `contact_mu`, the suffixes of `model.soft_contact_*` and `ShapeConfig`; `None` = the model's value.
  (9) No `pins` argument: a pinned corner has mass 0 and `ParticleFlags.ACTIVE` cleared, the `add_cloth_grid`
  convention, applied by `ModelBuilderNIO.pin_corners(body, mask)`; the corners are not particles (decision 2), so
  the convention is mirrored on the `nio:corner` table (`mass`, `inv_mass`, `flags`). (10) `HexMesh` is written after
  `TetMesh`: constructor, material fields, surface precomputation, loaders, hash. Open question 1 of section 1.8
  is closed by (6) and (7).
- 2026-10-22 (Anka, chat, after round 1): contact stiffness, damping and friction stay global as in Newton
  (`model.soft_contact_ke/kd/kf/mu`), not per body. `contact_ke`, `contact_kd`, `contact_mu` are removed from the
  argument list and from `nio:body`; the solver reads the model values; today's per-object kappa becomes one value
  per scene. Record of the exchange: Anka asked whether collision stiffness is global; Fable: global in Newton
  (`model.py:1134-1140`, `kernels_contact.py:210, 594`), per object in today's NIO (`structs.py:55`,
  `scenes.py:91-124`, `contact.py:874`); Anka: keep it consistent with Newton.
- 2026-10-22 (Anka, PR #1 review round 2, answers to the open questions of 1.8): (12) a proxy vertex outside the hex
  volume is rejected by the builder (no nearest-cell embedding, no offset column; F6's first option is now
  "containing cell only"). (13) Pinning stays as is: a pinned corner is prescribed by the incoming state, no target
  motion at add time. (14) The proxy exists for collision detection only; the solver owns a small helper
  `update_collision_proxy()` and calls it before collision detection, not every iteration and not at step end.
  Chapter 1 has no open question left.

## Implementation of chapter 1 (PR #2, `experiments/nio/`)

Deviations from the agreed chapter, each applied to the chapter text in the same PR:
- `grid.reference_corners` runs in `finalize` (`_body_flags`), not in `add_nio_body`: the pins arrive through
  `pin_corners` after the add call, and the reference frame depends on them. A free box keeps the `Grid.build` rule
  (0, 0, 0), (nx, ny, 0), (0, ny, 0) (`grid.py:211-213`); every other body takes `reference_corners` (`grid.py:334`),
  which is what `Grid.from_voxels` does today.
- `kron` follows `fusion.py:557-559` literally: a box lattice whose pinned corners form a `grid.BOX_PINS` pattern (none,
  one lattice face, or both faces of one axis), not only "none or one face".
- The context window of `nio:edge` is a builder setting, `ModelBuilderNIO.nio_context_window` (default "ring1"),
  until fork F3 is decided; it is not an `add_nio_body` argument.
- `HexMesh` exposes `exposed_faces`, `surface_quad_cells` and `surface_quad_sides` next to `surface_quad_indices`,
  because `nio:face` needs the cell and side of every exposed face; the surface rule is "face owned by one cell"
  (`HexMesh.compute_exposed_faces`), which equals the neighbour-voxel-absent rule on a lattice.
- Table attributes are named `<table>_<field>` under the namespace `nio` (`model.nio.corner_rest`, ...); the
  `nio:proxy_tri` field is `vertices`. The body row stores the mean of a per-cell material array; the per-cell arrays
  in `nio:hex` are authoritative.
- A `custom_attributes` argument or `HexMesh.custom_attributes` entry must be registered on the builder first (the
  `add_soft_mesh` rule); its frequency is inferred from the length (1 body, P corners, C cells, S faces).
- Tests (`experiments/nio/tests/`) use today's `Grid.build`, `Grid.from_voxels` and `add_hex_body` as the oracle:
  corner, cell, edge and face tables, masses, pins, reference corners and the default proxy are compared row by row.

Review round 1 of PR #2 (Codex review 5633391656, 2026-10-23; nine findings, all applied, one test per finding in
`experiments/nio/tests/test_builder.py::TestReviewRound1`):
- `pos` keeps the `add_soft_mesh` placement (`builder.py:11185`: vertex -> pos + rot (scale x vertex)); the chapter's
  wording "world position of lattice corner (0, 0, 0)" was wrong for a mesh whose vertices do not start at (0, 0, 0).
  `nio:body_origin` now stores pos + rot (scale x `mesh.origin`), the world position of lattice corner (0, 0, 0), so
  the table keeps its meaning (judgment call, Fable; Anka asked what "mesh" meant and did not object).
- Embedding tolerance 1e-4 cells (was 1e-6): float32 vertices of an accepted `HexMesh` sit up to 1e-5 cells off
  their face; the lattice check of `HexMesh` uses the same 1e-4.
- `references` declared on every index column (`hex_corners`, `face_corners`, `proxy_tri_vertices`,
  `body_ref_corners` were missing), so `add_builder` and `replicate` offset the copied rows (`builder.py:4803-4820`).
- `grid.reference_corners` receives the pinned ids in lattice order (it assumes lattice-numbered corners); a
  renumbered mesh now gives the same frame as `Grid.build`.
- The particle ranges of the bodies no longer need to be contiguous across bodies (an ordinary particle may sit
  between two NIO bodies); the NIO tables still tile body by body.
- `custom_attributes` accepts `(array, frequency)` tuples, as `HexMesh.custom_attributes` does.
- Everything that can reject a body (proxy embedding, custom attribute checks) runs before the first row is
  written; a rejected `add_nio_body` leaves no rows.
- `free` and `kron` derive the pins from `inv_mass == 0` (the chapter's mass-based definition), not from the
  `ACTIVE` flag alone; a body of density 0 is kinematic, not free.
- `_check_nio_tables` checks lower bounds, `face_cell`, `proxy_tri_vertices`, `body_ref_corners`, the body columns
  and `particle_body`, and that every reference lies inside its own body's range; a user custom attribute may not
  name a `nio:*` table column.

## Chapter 2 design discussion (2026-10-23, Anka and Fable, chat; recorded in chapter 2)

Anka's brief: decouple the solver framework from the neural optimizer; an `nn.Module` that overrides a base
`NIOOptimizer` so that different network designs share one infrastructure; the optimizer takes the state of the
step and gives the displacement of one iteration; never "query", uniformly "iteration"; the solver takes `SolverVBD`
as its reference (both are iterative implicit-Euler solvers); the optimizer keeps its own state; the solver owns the
physical state, collision detection (DAT later) and the Newton interface; this stage is the solver and the base
optimizer class only, no optimizer implementation; detection and DAT are placeholders.

- (15) The optimizer returns the full corner displacement; fusion, frames, modes and the cell graph are properties of
  one optimizer family, not solver services ("要尽可能抽象, 谁说就一定要是 local-global, local frame").
- (16) The optimizer receives the model at construction and reads the invariants itself; `iterate` receives only
  the physical variables of the step (`StepData`).
- (17) SI at the interface; the solver's internal scaling is its own business.
- (18) The physical objective (energy and forces, Warp with the autograd bridge) and the per-body acceptance rule
  stay in the solver. The rule is today's NaN guard of `Step.commit` (`step.py:540-548`), explained and kept.
- (19) Training: no training code in the solver. The Trainer calls the internal phases, expresses augmentation by
  writing the iterate `state_out.nio.corner_q` after `_initialize_corners`, and decides `_prepare_iteration(True/False)`
  itself. No `candidate` or augmenter argument anywhere in the solver.
- (20) No implicit behaviour: `_prepare_iteration(evaluate)` says explicitly whether to evaluate; `step` passes True
  for the first iteration and False after.
- (21) Public API is `step` only; the phases are internal (underscore), as `SolverVBD`; names follow `SolverVBD`:
  `_init_corner_system`, `_pre_initialization_detection`, `_initialize_corners`, `_solve_corner_iteration`,
  `_penetration_free_truncation`, `_finalize_corners`; buffers `corner_q_prev`, `inertia`, `energy`, `corner_forces`.
- (22) The optimizer protocol: `initialize` (new step, history kept), `iterate` (abstract), `commit(accepted)`,
  `reset(world_mask)`; `StepData` as the single input object; the solver applies the displacement (DAT truncates
  it first).
- (23) `step` capturable by the caller: requirement R7, fork F7 closed.
- (24) External forces come from `state_in.particle_f` on the proxy particles, carried to the corners by the
  transpose of the embedding weights; no `corner_f` state attribute.
- (25) The solver keeps no physical state between steps; `reset` follows the `SolverVBD` signature and calls
  `optimizer.reset`.
- (26) Constructor: `SolverNIO(model, optimizer, *, iterations=8)`; no `deterministic` option ("dont care about
  determinism", F9 closed).

## Decisions taken in review (PR #3 round 1, Anka, 2026-10-23, five threads; applied the same day)

- (27) The optimizer is created by the solver from a registered name (`optimizer: str`, `optimizer_options: dict`),
  because its construction may be complex and solver dependent; `NIOOptimizer.__init__(solver, **options)`.
- (28) `StepData` is named `NIOStateData`.
- (29) No `accepted` flag: a body whose iteration is not finite gets displacement 0; `optimizer.commit` receives
  the applied displacement. The `rejected` counter goes with it (question 1 of 2.8 asks whether to bring it back).
- (30) No energy in the solving loop: `_evaluate_forces` runs per iteration, `_evaluate_energy` only on demand
  (Trainer loss, diagnostics); `NIOStateData` carries forces only; `IterationResult` is removed and
  `_solve_corner_iteration` returns the applied displacement.
- (31) The pseudo code writes the control flow out (for, if, else) with indentation; the convention line of the
  header and the skill template are updated.

## Chat round after PR #3 round 1 (Anka and Fable, 2026-10-23)

Anka: for inference only, do we need the forces at the new position? after a truncation the forces of the previous
iteration are stale anyway; `prepare_iteration` is really about whether to clear the history gradient, not about
computing the forces (those must always be computed). Fable: agreed on all three; proposal: forces at the start of
every iteration (K passes per step, VBD order), the validity guard checks the displacement only, `_prepare_iteration`
removed, `optimizer.iterate(data, clear_history)` with True for the first iteration of a step (the previous step's
history belongs to another objective; today the history is never cleared inside a scene, `runner.py:652-654`, so a
v8-compatible optimizer ignores the flag). Anka: "可以可以".
- (32) Forces at the start of every iteration; no pass after the displacement.
- (33) `_prepare_iteration` removed; `optimizer.iterate(data, clear_history: bool)`; `step` passes True for k = 0.

## Decisions taken in review (PR #3 round 2, Anka, 2026-10-23, three threads; applied the same day)

- (34) `_evaluate_forces` carries a comment on when it is called (once per iteration, at the start, at the current
  iterate) and when it is not (after the displacement, in initialize, in finalize, by `_evaluate_energy`).
- (35) No truncation in chapter 2: `_penetration_free_truncation` removed; how to truncate (DAT) is undecided.
- (36) No body granularity in the solver ("newton 的一切都是 flatten 的"): the validity guard is per corner row,
  `_evaluate_energy` returns per-cell and per-corner energies, and the caller reduces per body if it wants to.

Closing of the chapter 2 review (Anka, 2026-10-23, chat: "大概就这样了, 你写吧"): the guard zeroes the whole corner
row (`isfinite(d).all(dim=1)`); the two open questions are decided by Fable's judgment, to be overruled in PR #4 if
wrong: (37) no counter of zeroed rows in the solver; (38) gravity per body through `nio:body_world`
(`references = "world"`, filled from `ModelBuilder.current_world`), a chapter 1 amendment implemented in PR #4.

## Implementation of chapter 2 (PR #4, `experiments/nio/`)

Files: `solver.py` (`SolverNIO`), `optimizer.py` (`NIOOptimizer`, `NIOStateData`), `objective.py` (`Objective`: the SI
physical objective, Warp kernels with a torch autograd bridge), `_legacy.py` (now also `GQ` and
`INVERSION_LAMBDA_FACTOR`), `builder.py` (`nio:body_world`), `tests/test_objective.py`, `tests/test_solver.py`,
`tests/test_builder.py::TestBodyWorld`. Notes and deviations, each applied to the chapter text where it mattered:
- The SI objective reproduces today's normalised physics exactly (oracle `experiments.lido.physics` on the torch
  path, float64, pinned box, random state, an inverted Gauss point): per-cell elastic plus damping energy, per-corner
  inertia energy and the forces agree to 2e-4 relative; the autograd bridge returns minus the fused forces.
- `Objective.set_step(corner_q_prev, dt)` fixes dt and the damping anchor C_prev once per step; `forces` is the fused
  pass (one zero fill, two launches, atomics), `energy` the autograd Function returning (cell [C], corner [N]).
- Streams: inside `step`, torch runs on Warp's current stream (the one a caller captures); outside `step` (a Trainer or
  a test calling the phases), Warp runs on torch's current stream (`objective.aligned_streams`). R7 verified: a test
  captures `step` with `wp.ScopedCapture` for a Warp-only optimizer and for a torch optimizer (after one eager
  warm-up step) and the replay equals the eager result.
- `step` copies `particle_q`, `particle_qd`, `body_q`, `body_qd` from `state_in` to `state_out` when they are
  different objects (the pass-through of entities the solver does not integrate); the proxy particles are refreshed
  from the corners of `state_in` before detection only (chapter 1, decision 14), by the public helper
  `update_collision_proxy(state)`.
- `reset(state, world_mask, flags)` restores `state.nio.corner_q` / `corner_qd` from the model seeds for the selected
  worlds, honouring `StateFlags.PARTICLE_Q` / `PARTICLE_QD` (there are no corner-specific flags), then calls
  `optimizer.reset(world_mask)`.
- `NIOOptimizer.__init__(solver, **options)` stores `self.solver` and rejects options the subclass did not consume;
  `register(name)` refuses a second class under one name; `create` lists the registered names in its error.
- `_solve_corner_iteration` also forces the pinned rows of the displacement to 0 (the optimizer's contract, enforced).
- The test optimizers (`test_zero`, `test_descent`, `test_nan`, `test_learned`) live in the tests only; no optimizer
  implementation ships, as the chapter says.

Review round 1 of PR #4 (Astra review 5635492573, 2026-10-23; four findings, all applied, one regression test each):
- Under autograd the optimizer receives snapshots of `corner_q` and `corner_forces` taken at the start of the
  iteration (`_solve_corner_iteration`), so a learned optimizer whose graph saved the positions survives the
  in-place update of the iterate; under no_grad the live views, as before (section 2.4 amended).
- The energy autograd Function saves what its forward used (the cell table, the per-cell gradients, the inertia
  term `m (x - y) / dt^2`, the pinned mask) instead of reading the objective's current dt and the reusable inertia
  buffer at backward time; a deferred backward now matches an immediate one.
- `reset` uses the canonical mask returned by `SolverBase._normalize_reset_world_mask` (a deprecated local-only
  mask no longer resets global bodies) and passes it to `optimizer.reset`.
- Stream contract: outside a capture, `step` fences both handoffs with the caller's torch stream (Warp's stream
  waits for the work queued before `step`; the caller's stream waits for `step`); inside a capture the caller
  synchronises before recording, as for every Newton solver. `aligned_streams` also waits on exit.

Chat round 2 of PR #4 (Anka and Fable, 2026-10-26, differentiability):
- (39) `step` is inference only: it runs under `torch.no_grad()` (`experiments/nio/solver.py:230`) and never builds a
  graph. It returns None and `state_out` is Warp memory, so a graph would have nothing to attach to. The training
  gradient dL/dtheta is the Trainer's, built from the phases (2.6): `_solve_corner_iteration` returns the
  displacement with its graph, `_evaluate_energy` is differentiable in the positions, and the optimizer's saved
  inputs are snapshots. (Anka, 2026-10-26, chat: "step 就作为纯推理".)
- For the record, how the training gradient is supported today (explained in chat before the decision). The first
  derivative of the physical objective is analytic in the Warp kernels (`cell_kernel`, `corner_kernel`); `wp.Tape` is
  not used. The torch bridge is the `_Energy` autograd Function with a hand-written vector-Jacobian product. The
  solver's only operation on the optimizer's output inside the graph is the validity guard (`torch.where`); the
  state write and `commit` take the detached displacement. So the gradient of one iteration's loss reaches the
  parameters through that iteration's displacement only, not through the previous iterations, the force input or
  the history; that is the legacy convention (`physics.py:169` detaches the gradient input, `step.py:542` writes
  the candidate back detached).
- Tests of the training gradient today: `test_energy_autograd_through_the_optimizer_parameter` and
  `test_optimizer_may_depend_on_the_positions_under_autograd` check that the parameter gradient exists, is finite
  and non-zero; the dE/dx factor is checked numerically against the fused forces and the legacy oracle
  (`test_energy_autograd_matches_the_forces`). Not checked: the value of dL/dtheta against finite differences.
- Open, not decided: whether the iterate becomes a torch tensor chain across the iterations (no in-place update,
  graph kept, for unrolled training) with the pure-inference loop as a placeholder (Anka's direction in chat before
  the explanation, not confirmed after it), and the finite-difference check of dL/dtheta.

## Design of chapter 3, the Trainer (chat grill, Anka and Fable, 2026-10-26 to 2026-11-02)

- (40) Scope: `NIOTrainer` = one update and one physical step through the phases of 2.6, with the loop skeleton
  (loss, perturbation, guard, torch optimizer, checkpoints, (K, H) advance, validation, ranks). Scene generation is
  not part of it (Anka, 2026-10-26: "场景生成就算了").
- (41) Training unit: one iteration = one update; the candidate, the forces and the optimizer's history enter the
  next iteration detached, as today. Unrolling a physical step into one update is fork F12 and needs the
  out-of-place iterate left open on 2026-10-26 (Anka, 2026-10-26: option "a").
- (42) Loss granularity: not per body ("物体间有碰撞的时候是整个系统有一个能量, 而 body 之间是没办法分开的", 2026-10-27);
  per world by default, one scale for the whole system as fork F13 ("行吧按 world 分开也行", 2026-10-27). Both are one
  reduction of the flat energies; the cost question of the same day: one `index_add` per energy evaluation.
- (43) Candidate noise is the Trainer's `Perturbation`, ported with today's parameters (probability 0.5, RMS
  U(0.01, 0.10) h, mass-weighted mean removed on free bodies); it writes `state_out.nio.corner_q` after
  `_initialize_corners`, and the first iteration gets `clear_history=True` (Anka, 2026-10-31: "可以").
- (44) E_before of iteration k is E_after of iteration k-1, detached: one energy evaluation per iteration, plus one
  at the step start after the perturbation (Anka, 2026-10-31).
- (45) Guard per world, energy only: finite and at most `blowup_energy_factor` x floor_w; penetration is not a failure
  (Anka, 2026-10-31: "穿透不要记作失败"). A failed world leaves the loss, freezes on the start of the failed iteration
  for the rest of the step (no forward on a diverged state: 0 x NaN in backward would reach the shared parameters),
  and goes back to the model's seeds at the step end with `SolverNIO.reset(state_in, world_mask)`; it is not
  replaced. Keeping it inactive until the batch ends is fork F14.
- (46) One (K, H) per batch, drawn as today from the growth table with the budget cap; a physical step =
  perturbation, K iterations, `_finalize_corners`, state swap; after H steps the whole batch is replaced by the next
  model from the scene source; the pre-roll stays as an option at the last growth stage (Anka, 2026-10-31: "ok").
- (47) A solver never changes its model; a new batch gets a new `SolverNIO` ("solver 不应该支持换 model, 需要换就重建一个",
  2026-11-02). The `NIOOptimizer` instance outlives the model: `SolverNIO(optimizer=<instance>)` is accepted and the
  solver calls the new hook `bind(solver)`, which rebuilds the model-sized caches and never creates parameters.
  Chapter 2 amended in 2.3, 2.4 and 2.6.
- (48) AdamW, gradient clipping at 1.0, the `isfinite(gn)` gate, the checkpoint files and their contents stay as
  today; the learning rate is one function `lr(epoch, update)` (constant, or cosine from `schedule_start_epoch` over
  `schedule_epochs` to `lr_final`, times the warm-up), which also expresses today's cooldown copies (Anka,
  2026-11-02: "looks good"). Terms after two naming questions: "gradient clipping", "the `isfinite(gn)` gate".
- (49) Validation: full horizon only, through `SolverNIO.step`; the selection metric and the eligibility rule as
  today; the cheap fixed-state validation goes. The step cap is not the Trainer's: no callback from validation to
  the optimizer (Anka, 2026-11-02: "ok").
- (50) The loss form is fixed to today's default branch; the five loss switches (`loss_form`, `loss_scale`,
  `loss_floor_scale`, `loss_body_weight`, `bounded_increase`) go, per the switch inventory of 2026-10-21;
  `energy_increase_weight` (F16) and the scale unit (F13) remain (Anka, 2026-11-02: "ok").
- (51) Multi-GPU is part of the main design, "the most [important] training feature" (Anka, 2026-11-02); no DDP
  wrapper ("it's okay to not use DDP"): one all-reduce of the gradients after backward, the parameters broadcast
  once, a common U, idle ranks contribute zero gradients without a forward, rank 0 validates and saves. Fork F15
  closed.
- (52) Vocabulary: "rank" and "rank count", never "world size" (a Newton world is a scene slot); "batch" = one model
  of W worlds; "job" = its (K, H); "scene source" = the caller's iterator; "pre-roll"; the Trainer's "guard" against
  the solver's "validity guard". Recorded in `CONTEXT.md`.

Open after the grill: the five questions of 3.8 (validation set fixed or redrawn, perturbation flag per body or per
world, resume semantics, the validation survivors' guard, the run record).

## Design of chapter 4, the scene source (chat, Anka and Fable, 2026-11-02)

- (53) One (K, H) per batch stays (Anka, 2026-11-02: "fine, keep it this way"); per-world K or H would need per-world
  iteration masks or a re-seed of the same geometry, since `iterations` is fixed at construction and the model lives
  for H steps. Fork F17 closed in 3.7.
- (54) Chapter 4 is the scene source (Anka, 2026-11-02: "now create the scene generator's design"): `SceneSourceV5`
  keeps today's sampler `scenes_v5.sample_scene` (borrowed through `_legacy.py`, confirmed in (59)) and
  replaces the realisation with the chapter 1 builder: one Newton world per scene, `add_nio_body` per body from a
  cached `HexMesh`, `pin_corners` from `pinning.pin_mask`, the static faces as one static mesh shape per world, one
  global ground plane, the fields written into the seeds after `finalize`, the contact constants as the model's
  `soft_contact_*` (F18), manipulations held and hanging only (F19). Contacts move to chapter 5.
- (55) The protocol of 3.4 gains `epoch`: `train(job, epoch)`, because the scene seed and the curriculum mix are per
  epoch; the validation set is the source's (count and seeds), so `validation_batches` leaves `NIOTrainConfig`
  (confirmed in (59)). 3.3, 3.4, 3.5 and 3.6 amended in place.
- (56) Contact constants follow Newton's infrastructure (Anka, 2026-11-02: "do whatever accords with newton's infra"):
  per shape, the world's ke, kd, mu as the `ShapeConfig` of its ground plane (now one per world) and static faces;
  per model, the particle-side `soft_contact_ke`, `kd`, `mu` as the means over the worlds. No `nio:world` table.
  How the NIO solver combines the two is chapter 5, as every Newton solver does in its own kernel. F18 closed.
- (57) The moving manipulations (translate, rotate, separate) are in the main design (Anka, 2026-11-02: "那些
  manipulation也很重要吧"; v8 and the production configs draw them). The source keeps a schedule per batch
  (first drafted as two tables on the model; moved into the source by (58)) and the protocol gains
  `prescribe(model, state, steps, dt)`, one flat expression that writes the pinned rows of `state_in` before every
  physical step; the Trainer keeps the clock `steps [W]` (pre-roll included, a reset world restarts at 0) and calls
  it in the pre-roll, the training step and the validation. The pins sit at their end-of-step positions during the
  solve (today they moved at `advance`, one step later). F19 closed; 3.3 to 3.6 amended in place.
- (58) The schedule is the source's, never the solver's or the model's (Anka, 2026-11-02: "manipulation should never
  be a part of the solver"): a `Schedule` of flat tensors per model, kept by the source in a `WeakKeyDictionary`;
  no `nio:manipulation` or `nio:prescribed` frequency on the model; `prescribe` looks the schedule up by the model.

- (59) The three questions of 4.8 go as recommended (Anka, 2026-11-02: "the three problem we go as u say"): the
  sampler is borrowed through `_legacy.py`, bit for bit today's scenes; `worlds_per_batch` = 1 by default with
  `scene_cells` per world; the scene source owns the validation set (fixed held-out seeds, the final mix) and
  `validation_batches` leaves `NIOTrainConfig`, which answers question 1 of 3.8 with "fixed".

## The four questions left in 3.8 (chat, Anka and Fable, 2026-11-03, one at a time)

- (60) The perturbation's use flag stays per body, as today (`step.py:608`): a world mixes perturbed and inertial
  starts, as every campaign's data did; per world would change the distribution for nothing (Anka, 2026-11-03: "可以").
- (61) Resume replays the epoch from `latest.pt`, as today (`train.py:238, 338-342`): the checkpoint keeps no queue
  position, so no cross-rank bookkeeping; the replayed jobs repeat their scenes and perturbation streams (Anka,
  2026-11-03: "ok").
- (62) A validation world survives under the training guard: finite energy at most `blowup_energy_factor` x floor
  after every step; one failure definition for training and validation. Today's finiteness test and penetration
  bound (`validation.py:345-362`) go with decision 45 (Anka, 2026-11-03: "好").
- (63) The run record is today's `RunReport` (`report.py:458-464`): the same four files and JSON shape, built with
  `NIOTrainConfig` and `rank_count`, without the step-cap and tick fields, plus a `skipped` column (Anka, 2026-11-03:
  "ok").

Open after the chat: nothing of chapters 3 and 4. Both wait for Anka's GitHub review or merge (PR #7, PR #8); the
implementation of chapters 3 and 4 and the design of chapter 5 (contacts) have not started.

## Implementation of chapters 3 and 4 (PR #9, `experiments/nio/`, 2026-11-03)

Anka, 2026-11-03: "now go ahead implement trainer and data generator; dont forget to run thorough tests". Written
test first; 95 NIO tests green on the L40s (`python -m unittest experiments.nio.tests.<module>` with the legacy
venv, from the worktree root), ruff clean. New modules and what they implement:

- `fields.py`: the multiscale lattice fields (4.5, and the `Perturbation` of 3.4) on the chapter 1 tables; equal
  to today's `Augmenter` draws for the same generator state (tests against `_raw`, `initial_states` and
  `candidate_noise_all`); the batched tables are built with gathers over the flat rows, no loop over bodies.
- `jobs.py`: `growth_stage`, `sample_epoch_jobs`, `assign` with `batches_per_epoch` (tests: equal to the legacy
  draws and LPT for a legacy config); `Job` borrowed.
- `scenes.py`: `NIOSceneConfig`, the `SceneSource` protocol, `Schedule`, `SceneSourceV5` (4.3 to 4.6). Tests: one
  world per scene; the seeds and the pins equal to today's `realise` (positions to 2e-5 m, velocities to 2e-4 m/s)
  and the proxy particles on the deformed corners; the shape and model contact constants; determinism in (seed,
  job, epoch); fixed validation batches from the held-out stream; `prescribe` equal to today's `prescribed_pinned`
  for translate, rotate and separate; held pins without a schedule; voxel bodies; the weak schedule table.
- `trainer.py`: `NIOTrainConfig`, `learning_rate`, `world_maps`, `world_energy`, `world_floor`, `Perturbation`,
  `Batch`, `NIOTrainer` (3.3 to 3.6); `report.py`: today's `RunReport` with the chapter 3 changes (decision 63).
  Tests: the schedule values; the per-world sums; the floor equal to today's `material_from_si` floor; the
  perturbation (RMS, pinned rows zero, centroid of a free body kept, streams); one update trains the parameter and
  the counters; the guard freezes a blown world, keeps the loss finite, resets it at the step end and restarts its
  clock; a two-epoch run with the checkpoints and the four record files; resume and init_from; the in-epoch
  checkpoint replay; validation and selection; two ranks (NCCL on two L40s, gloo on CPU otherwise) ending with
  identical parameters and the common U, one rank idle at the end.
- `optimizer.py`, `solver.py`: `NIOOptimizer.bind(solver)` and `SolverNIO(optimizer=<instance>)` (decision 47);
  `_legacy.py` lists the borrowed sampler symbols.

Deviations from the chapters, to be confirmed in review:

- (I1) `bind` is called by `SolverNIO.__init__` for the optimizer it creates and for a given instance; the chapter
  said "`__init__` ends with it", which Python's construction order cannot honour for a subclass's caches. A
  subclass with model-sized caches builds them in `bind`.
- (I2) `world_floor` takes the body's exposed-face count (`nio:face` rows) as today's `sample_count`
  (`units.py:62`); the 3.5 table said "proxy count".
- (I3) The Trainer requires `batches_per_epoch >= rank_count`: every rank must build one batch to create the
  optimizer before the first all-reduce (LPT gives each rank one of the first `rank_count` jobs).
- (I4) The validation solver binds the shared optimizer; afterwards the Trainer rebinds it to the live training
  batch, if any (the loop has none at the epoch end).
- (I5) A failed world's displacement is zeroed before the energy evaluation of the later iterations of the step,
  so no forward runs on a diverged state; the iteration in which a world fails evaluates once at the blown
  candidate, and the `isfinite(gn)` gate covers a 0 x inf there, as today.
- (I6) A resume in the same run directory restores the `report.json` history (`train.py:275-281`).
- (I7) `Schedule` stores the rotation as a [3, 3] matrix (4.5 wrote `rot`, a quaternion).

## Design of chapter 5, the volumetric optimizer (chat grill, Anka and Fable, 2026-11-03)

Anka, 2026-11-03: "Let's incorporate the existing volumetric NIO into new framework as a child class of
NIOOptimizer. It would be nice if we can inherit the old checkpoints, but not absolutely necessary if that's hard or
require refactorization." Eight questions, one at a time, each with a recommendation; chapter 5 written from the
answers. Contacts become chapter 6 (chapter 5 was their number until this day).

- (64) Port, do not borrow (Anka: "b"). `network.py`, `csr_attention.py` (with the backward lane race F1 fixed),
  the two feature chains of `features.py`, `frames.py` and the hex mode constants are copied into
  `experiments/nio/` with the parameter names of `Net` unchanged, so a saved `network_state` loads by its keys;
  the fusion, the centroid completion, the history and the feature wrapper are rewritten flat on the model
  tables. Inheriting a checkpoint is a key mapping plus an exact reproduction of the inputs; the proof is the
  equivalence test against `Step.query` with contacts off and `translation="learned"`.
- (65) The switches follow R3 (Anka, 2026-11-03: "like I said I want those switches to be more structured";
  2026-10-21: "这些option switch应该更成体系一点"). One schema `VolumetricConfig`, one default per field, one
  validation, read once; a legacy config goes through an explicit migration table that refuses a dropped value
  with its reason. Kept: the sizes, `num_layers`, `context_window`, `gradient_input` (local | fusion),
  `correction_direction` (cell_norm | global_norm), `global_norm_source` (pooled | translation), the two start
  lengths, the translation sizes. Fixed: a02-lite, contact "add", mean-max pooling, the learned head always on,
  lognorm, all cells. Dropped: squash, unit and the step cap (TODO 9), absolute and scaled with their caps,
  contact cells (TODO 2), picard, PairEdge, query-slot pooling and norm source, the Step-level inference
  experiments. Consequence: the capless arms of 2026-10-14 and later convert; v8 and older do not (Anka: "ok").
- (66) Hard gates (Anka: "we have to be very careful with hard gate, what hard gates are there"): every clamp,
  cap, cut-off and binary gate on the path is listed in 5.7 with its R4 row. A1 to A4 and A6 go with their forms;
  A7 (direction eps 1e-3) and B1 (feature clip +-10) stay unchanged in the kept forms, and the two probes (the
  share of cells and bodies with |raw| below eps, the saturated share per clipped block) are the first measurement
  after the implementation (Anka: "ok"). G1 (gradient clip 1.0) stays per decision 48 and is listed.
- (67) Reference modulus per world (Anka: "a"): mu_norm of a body is the geometric mean of `k_mu` over its
  world's bodies, today's scene rule (`units.py:114-117`), computed in `bind`; positions in cells per body (h),
  velocities qd dt / h, gravity g dt^2 / h, the gradient -forces / (mu_norm h^2); the contact constants kappa,
  beta, mu_f of a body come from its world's shapes (chapter 4), 0 in a world without shapes.
- (68) The learned translation head runs as the old code runs it (Anka: "just keep old network unchanged"): on
  all cells, lognorm, with the contact terms of its kinematic inputs at zero in this chapter (contact force,
  active stiffness, token counts); c_t = c_x + t and the fusion completes the centroid to it. The alternative
  (the inertial centroid with the head idle until chapter 6) is recorded as F23 closed. No new input channel
  now: R2 waits for chapter 6.
- (69) History: the old code carries `hist_grad`, `hist_update`, `hist_valid` across physical steps (written at
  every commit, `step.py:545-547`; cleared only at batch build, a body reload or a scene reset, `batch.py:175-176`,
  `runner.py:127-129, 652-654`; `prepare` and `advance` do not touch them). Anka: "that is a wrong behavior! keep
  the old behavior unless it's a bug!": the carry is a bug. `VolumetricNIO` honours `clear_history`: the history
  is invalid at every step start and after the perturbation, `reset` clears it per world, and there is no switch
  for the old carry (F22 closed). 2.4 amended in place. The inherited checkpoints see `hist_valid` = 0 at the
  first iteration of every step, a state they met in training only at a scene's first step and after resets; a
  fine-tune adapts them.
- (70) Porting rule for the chapter (Anka, the same message): keep the old behaviour unless it is a bug. Bugs
  so far: the history carry (69), the `csr_attention` backward lane race (F1 of the correctness review, dq wrong
  when D / 4 does not divide 32), the plain mean instead of the mass-weighted mean in `project_gradient` for free
  bodies (F2; the fusion gradient form only).
- (71) Fusion solvers (Anka: "a"): the Kron chain when every body is `kron`, the cuDSS block-diagonal factor of
  all bodies otherwise, one solve per model built in `bind`; dense on CPU as the test reference. The multigrid
  (and its fixed eight V-cycles) and the per-body loop are not ported.
- (72) Legacy checkpoints enter through one conversion tool (Anka: "b"): `python -m experiments.nio.legacy_checkpoint
  old.pt new.pt` applies the migration table and the fills of `rollout.load_network` once and writes the
  chapter 3 format (parameters only, epoch 0, no AdamW state). The runtime knows one format; a legacy run cannot
  resume, only `init_from`.
- (73) Names (Anka: "ok"): class `VolumetricNIO(NIOOptimizer)`, registered name "volumetric", config
  `VolumetricConfig`; modules `experiments/nio/volumetric.py`, `network.py`, `csr_attention.py`, `features.py`,
  `frames.py`, `fusion.py`, `legacy_checkpoint.py`; glossary entry "Volumetric NIO"; chapter 5 = this optimizer,
  contacts = chapter 6; the design PR is stacked on PR #9.
- Chapter 1 amendment (2026-11-03): `ModelBuilderNIO.finalize` records `nio_context_window` on the model, so the
  optimizer can check the edges against its checkpoint's window.
- Open questions of 5.9, closed in chat (Anka, 2026-11-03, one message: "1, default 1 2, both 3, ok"):
- (74) `num_layers` defaults to 1, the legacy default (`config.py:36`), which 66 of the 100 saved configs take
  (34 set 2 or 3). The kept arms keep their depth in their own config and in their converted checkpoints; the
  default is the fresh network's depth, not a verdict on the ablation. The draft's recommendation (2) is
  withdrawn.
- (75) Both fusion solvers run under the caller's CUDA-graph capture of `step` (R7): the Kron chain and the
  cuDSS block-diagonal solve. Today's capture falls back to eager on any failure (`newton_solver.py:363-366`),
  so a captured cuDSS solve is not demonstrated anywhere yet. The implementation test captures `step` on each
  path; a failure there is a finding to report in the implementation PR, not a silent fallback.
- (76) The two probes of 5.7 (A7 direction floors, B1 feature clip) run on the `bench/` states with the first
  converted checkpoint, before chapter 6 starts. Their results go into the status rows of 5.7 and into this
  log. Anka supplies the legacy checkpoint; none is on the VM.
## Review round 1 of PR #9 (Astra, gpt-6-astra at reasoning effort ultra, 2026-11-04; review 5761452406)

Anka: "have a astra agent review your trainer & data generator give it ultra effort". Ten inline comments, five P1
and five P2, all applied in one commit with one regression test each (`experiments/nio/tests/test_trainer.py`
unless stated; 104 NIO tests). Astra's equivalence probes against the legacy code (fields, jobs, scenes, the
perturbation at three h, the checkpoint replay) all matched; its review and probe logs are in the AI-Docs task
folder.

- (R1-1, comment 4462115701, P1) A loss without a graph (every row pinned, the optimizer returns a constant)
  crashed at `backward`. Now `backward` runs only when the loss requires a gradient; the trainable parameters get
  zero gradients and the update completes (an AdamW step with zero gradients, what DDP would give). Test
  `test_an_all_pinned_batch_completes_the_update_without_a_graph`.
- (R1-2, 4462115705, P1) The first batch broadcast the parameters and every buffer of rank 0, so a non-persistent
  buffer that `bind` derives from the rank's own model (a free mask) took rank 0's values. Now the parameters only,
  as 3.5 says ("parameters broadcast from rank 0 once"); the caches of `bind` stay the rank's own. Test: the probe
  of the two-rank test with `test_relax_buffer` (rank 0 pinned, rank 1 free).
- (R1-3, 4462115713, P1) The warm-up factor was applied once per epoch. Now `learning_rate(epoch, updates_done)`
  enters the AdamW groups before every update while `updates_done <= lr_warmup_updates`, as `train.py:301-305`
  (the visit at `updates_done == warmup` restores the epoch's rate). Test
  `test_warm_up_rate_changes_at_every_update` ([0.005, 0.02, 0.035, 0.05] for learning_rate 0.05, 3 warm-up
  updates).
- (R1-4, 4462115719, P1) Parameters with `requires_grad` False received synthesised zero gradients, so AdamW
  decayed them. Now only the trainable parameters are filled, clipped and all-reduced (`_trainable_parameters`);
  a frozen parameter keeps its value, as under DDP (no gradient, AdamW skips it). Test
  `test_frozen_parameters_survive_the_update`.
- (R1-5, 4462115726, P1) `rescale` and `rescale_per_body` divided by the RMS clamped at 1e-300 in float64 and
  cast the factor to float32: infinity for a zero field, NaN after the product. A (1, 1, 1) body has no octave, so
  its initial fields and its perturbation were NaN, the use flag being multiplied afterwards. Today's
  `Augmenter._rescale` (`augment.py:98-102`) and `candidate_noise_all` (`augment.py:193-197`) overflow the same
  way; the porting rule (70) calls it a bug: a zero field now stays zero. Tests `test_fields.TestZeroField` and
  `test_perturbation_of_a_one_cell_body_is_finite`.
- (R1-6, 4462115733, P2) The solver commits the displacement before the guard sees the energy, so a failed
  world's rejected displacement stayed in the optimizer's history while the world was frozen; an optimizer with an
  exponential step length then produced a NaN gradient norm from that history and skipped the healthy world's
  update. Now `_guard` calls `optimizer.reset` with the mask of the worlds that failed in this iteration (no host
  sync; an all-false mask clears nothing); the solver's reset of the world stays at the step end (decision 45).
  Recorded as I8; 3.6 amended. Test `test_a_failed_world_drops_its_optimizer_history_at_once`.
- (R1-7, 4462115738, P2) The pre-roll ran with the optimizer in training mode. Now eval mode for the pre-roll and
  the previous mode restored, as `runner.py:583-586`. Test
  `test_pre_roll_runs_in_evaluation_mode_and_restores_training`.
- (R1-8, 4462115744, P2) The epoch record carried the run's cumulative update count in `updates` and
  `query_count`, and `log_update` ran every `log_every` updates counted over the run, so the report's
  `completed_updates` (and the best record's) could be stale at the epoch end. Now the epoch's own count, and the
  first and the last update of every epoch are logged, as `train.py:384`; `log_epoch` no longer touches
  `completed_updates` (as today). Test: `test_train_validates_checkpoints_and_reports` with `log_every` 50.
- (R1-9, 4462115750, P2) `summarize_validation` and `best_record` dropped today's keys (`final_energy_joule`,
  `final_max_penetration_r`, `samples`, the translation rest-bias keys; `sample_count`, `physical_survivors` in
  the best record) and `epochs.csv` had no `skipped` column. Now the summary takes today's sample shape (one
  record per world: the final residual and the final energy, penetration None until chapter 6), writes today's key
  set, and `skipped` is the last CSV column (decision 63). Test
  `test_validation_summary_and_best_record_have_the_legacy_shape`, against `experiments/lido/report.py`.
- (R1-10, 4462115755, P2) A resume into a fresh run directory left the report's `best_selection` None although
  the checkpoint had one. Now the checkpoint's best seeds the record (and `completed_updates`), as
  `train.py:282-283`; a same-directory resume keeps its restored history (I6). Test
  `test_resume_into_a_fresh_directory_keeps_the_best_selection_in_the_report`.
- (I8) The optimizer's history of a world that fails the guard is cleared in the same iteration (`optimizer.reset`
  with the mask of the newly failed worlds), before the step-end reset of the solver; the base hook is a no-op.
- Not a defect of the PR, for the record: Astra's two-rank NCCL run stalled on this VM with the default
  peer-to-peer transport on GPUs 2 and 3 and passed with `NCCL_P2P_DISABLE=1`; the same test passes on GPUs 0
  and 1 as it is.

## Review round 1 of PR #10 (Astra, gpt-6-astra at reasoning effort ultra, 2026-11-04; review 5761876635)

Anka: "let astra review #10 first". Seventeen inline comments on the chapter 5 design, eight P1 and nine P2, all
confirmed against the legacy code (Fable re-ran Astra's fusion probe: the draft's F2 projector is off by 1.46 from
autograd, the adjoint by 3e-15) and applied in one commit; the design changes are decisions 77 to 82, the rest are
chapter corrections. Astra's state-dict comparison of today's `Net` (L2: 133 keys, L3: 155) found no shape that
contradicts 5.5; the translation leaves were unnamed and are now listed.

- (77) F2 corrected (P10-1, comment 4462471677): `fuse` completes a free body's centroid with I - 1 w^T (w_i = m_i /
  M, `fusion.py:664-672`); the gradient projection must apply the adjoint, I - w 1^T, g_i - w_i sum_j g_j. The
  draft wrote the mass-weighted mean (the completion itself): its right-hand side does not sum to zero per body, so
  the solve depends on the gauge (Kron pseudo-inverse against the fixed reference corner by 1.50) and differs from
  autograd. Today's plain mean (`fusion.py:683-690`) is compatible but is the adjoint of a uniform-weight
  completion; the correctness review's F2 ("mass-weighted") is restated as "the adjoint". 5.2, 5.5, 5.6, 5.7, 5.8
  amended.
- (78) The translation head attends within a world (P10-2, 4462471685): today's slot layers and read-out attend
  over every body of the batch with a same-body bias only (`global_translation.py:277-286`), because today's batch
  is one scene; a batch of the new framework is one model of W independent worlds (chapter 3), so the port
  segments the slot attention and the read-out by `body_world` (masks built in `bind`) and keeps the attention
  between the bodies of one world. The parity test against `Step.query` runs one world per batch, where the two
  agree.
- (79) The head's kinematics keep today's inputs (P10-4, 4462471695): the centroids, M_tot and log M use the
  physical lumped mass of every corner, pinned ones included (`physics.py:177-196`), recomputed in `bind` from
  `hex_corners`, `nio:body_density` and h (the builder zeroes `nio:corner_mass` on pinned corners,
  `experiments/nio/builder.py:559-563`, which moved the centroids and made an all-pinned body's centroid 0 / 0);
  c_rig = c_n + cdot_n + g_w as `step.py:404` with no contact force, not centroid(Y) (Y's pinned rows are frozen,
  `step.py:560-561`).
- (80) Chapter 1 amendment (P10-8, 4462471719): `add_nio_body` rejects a hex set whose corner-incidence graph is
  not connected (`hex_mesh.py:331-359` accepts any occupancy; two components would share one `free` flag and one
  reference corner and leave a null mode in the fusion matrix); `bind` checks it again.
- (81) Chapter 2 amendment (P10-17, 4462471789): `SolverNIO.notify_model_changed` calls `optimizer.bind(self)`
  after it refreshes its own views (today `experiments/nio/solver.py:280-281` refreshes the views only), so the
  optimizer's material caches (mu_norm, force_scale, the conditioning) follow a material change; outside capture,
  parameters untouched.
- (82) The static head and the other chapter corrections: the head's `nonzero` compaction
  (`global_translation.py:262-268`, the capture blocker of TODO 29-31) goes, `bind` builds the segments and slot
  layout once and the forward is static; the capture test covers the complete iteration on both fusion paths
  (P10-6, 4462471706). `clear_history` zeroes the history buffers with the flag, and `commit` writes the gradient
  input with its non-finite cells zeroed (NaN x 0 = NaN in `features.py:85-86`; P10-7, 4462471714). `__init__`
  calls the base first and builds the modules on the model's device (P10-3, 4462471691). The conditioning's beta is
  0 where ke_w = 0 and the three contact groups are 0 without a shape (P10-5, 4462471699). The conversion tool
  expands the legacy `TrainConfig` defaults (an absent `gradient_input` is "fusion"), drops inactive cap fields
  with a report instead of refusing the kept arms, and refuses `inversion_lambda_factor` other than 10 (P10-10,
  4462471738; P10-11, 4462471745). The `init_from` handoff is documented: the caller copies the file's
  `optimizer_options`; `checkpoint` is the safe route (P10-9, 4462471731). `bind` releases the previous cuDSS
  factor and `__del__` the last (P10-12, 4462471752). The pipeline handoffs are complete: `token_offsets`, the
  `edge_features` pair with the sender modes, `c_x` computed in `iterate`, the Kron chain's lattice data, M_tot
  (P10-13, 4462471758). The translation parameter inventory lists every leaf and shape (P10-14, 4462471766). The
  numerical-gate inventory adds the mass floor, the frame kernel's thresholds, the attention sentinel and the
  LayerNorm eps (P10-15, 4462471771). The A7 and B1 probes name the states, the two history passes, the
  iterations, the checkpoint, the contact policy, the RMS-based count for global_norm and the per-class breakdown
  (P10-16, 4462471780).
- Astra's "not checked" list, carried into the implementation plan: the parity test (one world per batch,
  `translation` "learned", lognorm, all cells, contacts off, the same correction and gradient forms, explicit
  solver selection, controlled history), a trained checkpoint's first iteration with `hist_valid` 0, the A7 and B1
  rates, the CUDA-graph capture of the cuDSS solve through nvmath, the F1 numerics on the GPU.

## Implementation of chapter 5 (PR #11, 2026-11-04)

Ported into `experiments/nio/`: `hex.py` and `frames.py` (copies), `csr_attention.py` (the backward lane race of F1
fixed: the rows kernel reads dw from one buffer and lane 0 writes ds to another; the custom op is `nio::csr_attention`),
`features.py` (the node and edge chains; index_add sums), `network.py` (the module tree built on the optimizer under
the legacy names, `build` and `forward`; the A02-lite form fixed: one linear edge encoder, the refinement MLP with
hidden 96, contact "add", mean-and-max pooling; `adapt_state_dict`), `global_translation.py` (the "lognorm" head
without compaction; `translation_segments` builds the per-world masks once), `fusion.py` (`KronChain`, `BlockSparse`
through nvmath cuDSS, `Dense`; `fuse` with the centroid completion, `project_gradient` with the adjoint removal),
`volumetric.py` (`VolumetricConfig`, `VolumetricNIO`), `legacy_checkpoint.py` (`convert` and the command line),
`_streams.py`. Chapter 1: `add_nio_body` rejects a disconnected hex set (`hex_mesh.connected_hex_set`) and
`finalize` records `model.nio_context_window`. Chapter 2: `notify_model_changed` rebinds the optimizer. 48 new tests
(152 in the package), `ruff` clean. Deviations from the chapter and facts found while porting:

- (83) The `sender` block: the chapter (5.5 per-iteration table, 5.6 `iterate`) had `edge_features` return the pair
  `(edge_attr, sender)` "read by the A02 edge network". The A02 network never read it: `Step` builds it only for the
  "pair" edge module (`step.py:224`, `features.py:122`), which is not ported. `features.edge_features` returns
  `edge_attr` alone and `_forward` takes no sender; the two lines of the chapter are corrected.
- (84) Warp stream wrappers: `wp.stream_from_torch` returns a `warp.Stream` that unregisters its CUDA stream from
  Warp when it is garbage collected (`warp/_src/context.py:5312-5320`). Inside `SolverNIO.step` torch runs on Warp's
  own stream, so the legacy launch pattern (a transient wrapper of torch's current stream per launch, `frames.py:111`,
  `csr_attention.py:290-294`) unregistered Warp's stream and the next `wp.capture_begin` failed with "unknown stream".
  `_streams.warp_stream` returns Warp's own `Stream` object when the handles match and keeps any other wrapper for the
  life of the process. An implementation detail, no design change; the legacy code is unaffected because its capture
  (`capture.py`) is a torch graph on torch streams.
- (85) Completion weights in float32: the chapter 1 tables store the physical mass density h^3 n / 8 in float32 per
  corner, so the weights w_i = m_i / M carry a rounding of 1e-7 relative that the legacy exact n / 8 times one rho per
  body did not; the rigid shift of a free body differs by that much (a probe on a voxel body: 1.3e-8 cells at a
  displacement of 5 cells). No design change; the fusion unit test feeds float64 masses to compare at 1e-9.
- Verified by the tests, not decisions: the iteration equals the legacy `Step.query` within 1e-5 cells on the pinned
  box (cell_norm with the local and the fusion gradient input, global_norm pooled) and the free box (cell_norm local,
  global_norm with the translation source), over two iterations, so the history path is covered; the network tree
  loads a legacy `Net.state_dict` strictly and computes the same outputs (float64 to 1e-12); the one-world head equals
  the legacy head and two worlds equal two single-world runs (decision 78); `project_gradient` equals autograd through
  `fuse` to 1e-10 (Kron and dense; cuDSS to 1e-4 in float32) and does not depend on the solver's particular solution
  (decision 77); the completion hits the target to 1e-12; the complete `step` is captured on both fusion paths and the
  cuDSS solve replays under `wp.ScopedCapture` (decision 75 verified); a fresh optimizer keeps the inertial candidate;
  `clear_history`, `reset` per world and `commit` behave as 5.6; `checkpoint` fixes the config and a differing `config`
  is refused; the context window is checked at bind; a synthetic kept-arm file (`L2combo_cell_norm_s73.json` at the test
  sizes) converts, loads through `checkpoint` and reproduces the legacy query to 1e-6; the legacy fills, the dropped
  choices (twelve refusals) and the token padding; the F1 test has teeth (the legacy kernel at head width 24 gave a query
  gradient 0.57 off the reference and not repeatable; the ported one matches to 1e-4 and repeats to 1e-5).
- Open: the conversion smoke test on a real legacy checkpoint (none on this VM: Anka supplies one); the A7 and B1
  probes of decision 76 need the 192 bench states, which are not built on this VM; the chapter 2 items (F12 unrolling,
  the finite-difference check of dL/dtheta, the `_Energy` `pinned_torch` lifetime gap) are unchanged.

## Review round 1 of PR #11 (Astra, gpt-6-astra at reasoning effort ultra, 2026-11-04; review 5776394005)

Anka: "let astra review your implementation". Ten inline comments on c8db87238, four P1 and six P2, every one
confirmed (the failing test written first, Astra's probes re-run where the test needed its premise) and applied in one
commit with one regression test each. Astra's other checks, not findings, for the record: the real-size L2 and L3
conversions (133 and 155 keys load strictly, the forward is bitwise equal, the query within 1.2e-7 cells); a
heterogeneous two-world parity probe (four bodies, unequal h and materials, mixed pins, the global slot, three
iterations across two committed steps) within 4.8e-7 cells; non-box sparse parity against the legacy sparse factor
within 2.7e-6 cells; 5.96 ms eager and 1.22 ms captured per iterate on four 8 x 8 x 8 boxes (L40, the defaults).

- (R11-1) The translation head let one world poison another [P1]. The -1e30 score bias does not isolate the worlds:
  a non-finite key of world 1 makes the score row of every world-0 query non-finite, and a non-finite value enters the
  weighted sum (0 x NaN = NaN). Astra's probe: world 1's candidate scaled by 1e6, every healthy row of world 0
  non-finite, the row guard applies 0 instead of its 0.33 mm. Fix: the S = B x M slot tokens are laid out per world,
  [W, P] with P = M x the most bodies in one world, by the static tables of `translation_segments` (`Segments`:
  `world_count`, `slots_per_world`, `body_world`, `world_slots`, `slot_valid`, `slot_pos`, `same`, `read_same`); the
  slot layers and the read-out run as attention batched over the worlds (`world_attention`), a pad is a zero token
  masked as a key, the per-body gather of the read-out keys takes its world's row only. The parameters and the
  one-world computation are unchanged (the parity tests hold). Tests: the head with NaN and with 1e20 in world 1, the
  solver with NaN positions in world 1 (`test_a_non_finite_world_does_not_touch_the_other`): world 0 equals its run
  alone. Judgment call: the padded batched layout, not a per-world Python loop (R7) and not a `nan_to_num` on the
  inputs (a hidden gate, R4).
- (R11-2) cuDSS refused zero and one kept rows [P1]. `rhs.t().contiguous().t()` keeps row-major strides when the
  system has one row, and a model without a kept row (every corner pinned) has no system at all: both raised nvmath's
  layout error on CUDA while the dense CPU path passed. Fix: the column-major right-hand side is built explicitly
  (`torch.empty((k, n)).t()` then copy); no kept row means no factor and a zero solve. Test on CUDA: a 2 x 2 x 2 box
  with every corner pinned and with its centre corner free, forward and backward, against `Dense`.
- (R11-3) A zero-density body produced NaN features that reached the healthy bodies of its world [P1]. Decision:
  `bind` refuses density <= 0, k_mu <= 0 and k_lambda < 0 by body (`_check_materials`), instead of inventing a
  convention for a massless body: the centroid weights m_i / M, the inertia group rho h^2 / (k_mu dt^2) and its log,
  the reference modulus and the force scale are undefined for it. A kinematic body in this design is a positive-density
  body with its corners pinned (chapter 1 pins, chapter 4 manipulation); nothing in chapters 1 to 5 builds a density-0
  body, and the legacy never had one. Alternative, if Anka wants density-0 bodies through this optimizer: count-based
  centroid weights n_i / N_b (exact, density free) and a defined value of the inertia channel for a massless body.
  Judgment call for Anka. R11-8 relies on k_mu > 0, which this check guarantees.
- (R11-4) The context window stamped on the model was the builder's current option, not the rows' [P1]. An option
  changed after the first body, or rows copied with `add_builder` from a builder of another window, advertised the
  wrong window and `bind` accepted a 32-edge face graph for a "ring1" config. Fix: the window is stored per body at
  add time (`nio:body_context_window`, a new int32 column of the chapter 1 body table, the index into
  `NEIGHBOURHOODS`); `add_nio_body` refuses a window other than the rows' window before it writes a row; `finalize`
  refuses a mix and advertises the rows' window. Test: the option change, the second window, the copied rows alone
  and next to a ring1 body.
- (R11-5) A cuDSS object whose plan or factorisation raised was never freed [P2]. It was stored only after both
  succeeded, so neither `free` nor `__del__` saw it, and nvmath's `DirectSolver` has no `__del__`. Fix: freed in an
  except clause before the error propagates. Test: a counting stand-in for nvmath, failing in plan and in factorize.
- (R11-6) Constants of the model were rebuilt every iteration [P2]. `seg_rms` built a dense [B, C] comparison twice
  per iterate, `_centroid` re-summed the masses per call, the head's kinematics rebuilt the cell counts and the zero
  contact channels. Fix: `bind` keeps `cells_per_body`, `log_cells`, `centroid_weight` (m_i / M_b in float64), `zero_b`
  and `zero_c`; `initialize` keeps `log_m`; `features.seg_rms`, `node_features`, `network.segment_mean`,
  `body_rms_normalise` and `forward` take the count tensor (`forward` counts it itself when the caller gives none).
  Measured on four worlds of 8 x 8 x 8 cells (`probe_iterate_ops.py`, one iterate under the profiler): aten::arange 4
  to 0, aten::eq 2 to 0, aten::zeros 13 to 9, aten::empty_strided 17 to 12. The parity, worlds and capture tests are
  unchanged.
- (R11-7) The config accepted two combinations the network cannot run [P2]: an odd `contact_hidden_dim` (the fixed
  two-head contact encoder fails its reshape on non-empty tokens) and `global_norm_source` "translation" with
  `correction_direction` "cell_norm" (5.4 defines the source for global_norm only; the legacy `Net.__init__` and the
  conversion tool refuse it). Both refused in `__post_init__`. Tests: the two refusals, and one non-empty-token pass of
  the encoder at an even width.
- (R11-8) Two conditioning floors were neither legacy nor listed [P2]: `clamp_min(1e-30)` on E h and on ke dt.
  Removed: kappa = ke / (E h) (E > 0 by R11-3), beta = kd / (ke dt) where ke > 0 and 0 otherwise (decision 82) through
  `torch.where`, no floor. 5.7 now lists the non-finite history gate of decision 82 (`commit`) and states that the
  conditioning has no floor. Test: the channels of a world with and without a shape.
- (R11-9) The dispatch test passed with the Warp path disabled [P2]. It compared numbers only. Fix: a spy on
  `network.csr_attention_warp` asserts one call, and none with `USE_WARP` off.
- (R11-10) The capture test replayed with unchanged inputs [P2]. It now changes the positions and velocities, runs a
  fresh eager step, asserts that this reference differs from the first, and compares the replay with it, on both
  fusion paths.
- Verified after the round: 161 tests OK (152 plus 9), `ruff check` and `ruff format --check` clean.
- Open after this round: the real legacy checkpoint and the A7/B1 probes as before; Anka's decision on density-0
  bodies (R11-3).
