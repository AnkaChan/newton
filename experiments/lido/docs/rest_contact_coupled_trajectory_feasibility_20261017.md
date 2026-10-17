# Coupled trajectory feasibility implementation plan

> **For agentic workers:** Use `superpowers:executing-plans` to implement each task. Keep the running V5 source fixed.

**Goal:** Test independent two-body physical trajectories with certified joint incremental targets.

**Architecture:** Add a separate multi-body trajectory module. Build both bodies with one common unit scale. Restore captured physical fields and model inputs exactly. Reuse the existing matrix-free native solver and bounded replay comparison. Do not relax the single-body schema.

**Tech stack:** Python, PyTorch, native NIO physics, unittest. No new dependency.

**Spec:** `generated/rest_contact_fix_20261016/v5_body_contact_coverage_followup.md` and the approved 2026-10-17 scope.

## Fixed constraints

- Work only in `/tmp/nio-rest-coupled-feasibility-20261017`, branch `ankac/nio-rest-coupled-feasibility`, from V5 commit `ad3261898`.
- Keep both the main runtime and `/tmp/nio-rest-v5-development-20261017` unchanged.
- CPU preparation and tests may use two threads. No model query, GPU collection, or training is authorized yet. Native physics without a network is allowed for CPU tests.
- Keep the frozen benchmark and all prior datasets unchanged. Do not use their states, dimensions, or placements as training data.
- Fix two draws: training-source seed 901017; private-source seed 911017. Bottom grid `(7,5,5)` and top grid `(5,4,4)` come from the prior independent box family.
- Draw common h log-uniformly in 0.02–0.08 m and yaw uniformly in −pi..pi. Use native dt 1/300 s and gravity −9.81 m/s². Draw each body's E log-uniformly in 1e4–1e7 Pa, kappa log-uniformly in 10–1000, beta from [0,0.2,0.5], friction uniformly in 0.3–1.0. Use nu 0.3, rho 1000 kg/m³, eta 100. Both bodies start undeformed with zero velocity. No redraws.
- Place the lower body by its actual native plane samples. Place the upper body by the native sample support distance and shared yaw. Do not infer contact from nominal corner height alone. Record active native body-contact pairs.
- After separate approval, use primary and final V5 as fixed drivers. Capture physical steps 1,2,4,8,16,32 after native prepare, before query one. Each physical step uses eight native queries. There are 24 planned objectives.
- Proposed collection cap: 180 s on one GPU. Target cap: 10 s/objective, 240 s total. CPU setup cap: 120 s. Record every failure and missing objective. Do not replace draws.
- A target solve fixes the full X/X_prev/V/Y/C_prev, material, mass, pairs, and anchors. Use HVP-CG and at most one bounded native GMRES fallback. Require one fresh full native residual norm across both bodies, positive cells, and fixed-field hashes. Report per-body residual and float32 rounding. Do not claim stable static rest.

## Review focus

- A restored second body must keep correct geometry offsets and compact translation IDs.
- Common material units must preserve each body's SI stiffness, gravity, and contact terms.
- Query changes must not overwrite physical state, anchors, or history with a solved target.
- A whole-group certificate must reject one bad body, lost contact, or a changed physical field.
- Every rejected or missing objective must stay in the manifest and out of training records.

## Task 1: Joint construction and snapshot replay

Create `experiments/lido/equilibrium_coupled_trajectory_data.py` and `experiments/lido/tests/test_equilibrium_coupled_trajectory_data.py` in the new clone.

Interfaces: `fixed_draws() -> list[dict]`; `build_initial(draw, *, device="cpu", dtype=torch.float32) -> Batch`; `capture_observation(batch, draw, *, driver, physical_step) -> dict`; `restore_observation(record, step, *, device="cpu", dtype=torch.float32) -> Batch`.

- [ ] Write tests for fixed disjoint draws, native contact placement, two-body offsets/material units, exact snapshot fields, and altered-geometry rejection.
- [ ] Run the tests and retain their failures before adding the module.
- [ ] Implement a real two-body constructor with `Batch.build`, native SI material conversion, and a common reference modulus. Capture all physical/prepared/query/geometry/material fields.
- [ ] Run tests with CUDA hidden and CPU threads set to two. Check exact fields, forces, native features, and replay helpers without a network query.

## Task 2: Joint target solve and query builder

Interfaces: `solve_observation(record, *, max_seconds=10) -> dict`; `build_coupled_trajectory_query(record, step, *, device, dtype, query_kind, perturbation_rms=0, perturbation_mode="noise", seed=0, history=False, active_body=None) -> (Batch, target, metadata)`.

- [ ] Write tests that reject uncertified targets and changed physical fields, preserve predictor history, isolate one-body perturbation, and keep a whole-group target certificate.
- [ ] Retain failing tests, then implement the joint solve with the existing native matrix-free solver. Use a fresh full residual certificate, not a sum of separately solved bodies.
- [ ] Reuse physical snapshots for every candidate. Recompute query history from the same objective when requested. Never reset X to the target.
- [ ] Run all relevant equilibrium CPU tests. Save logs and source hashes under generated. Request a review before collection.

## Task 3: Fixed bounded collection and assembly

Interfaces: `make_plan() -> dict`; `assemble_dataset(plan, attempts, *, collection_failures=()) -> dict`. A later collection command may use only the two fixed drivers and exact planned step IDs.

- [ ] Test all 24 IDs, split separation, rejection retention, and absent-objective records.
- [ ] Implement plan and assembly helpers. Use the unchanged bounded replay rule with joint reconstruction and body-index checks. Add collection entry points only after CPU tests pass.
- [ ] Stop before GPU or model work. Root will review V5 results and give a separate collection go.

The first two tasks can proceed now. V5 midpoint and final analysis have priority. This is preparation, not a new training recipe.

## CPU milestone: 2026-10-17

Preparation is committed locally as `aca048d10621375cec8045c45b22039073897d1b`
on `ankac/nio-rest-coupled-feasibility`. The isolated clone is clean. The
main repository holds the same local branch ref. Fetching that ref did not
change the main HEAD. No push occurred.

The milestone contains only the joint data module, its tests, and an optional
restorer argument in the existing replay helper. The default single-body
replay path stays unchanged. Target bytes and the full physical snapshot
are bound to the certificate. Both body contact and plane support must
remain active. Dataset assembly checks the planned draw, split, driver,
step, and bounded replay evidence. Rejected and missing rows remain recorded.

All 31 relevant CPU tests pass with CUDA hidden. Scoped pre-commit passes.
Full pre-commit reports existing notes-file import placement, mutable class
attribute, formatting, and spelling errors. The two unrelated formatter
changes were restored before commit. Logs remain under
`generated/rest_contact_fix_20261016/coupled_trajectory_*`.

The existing single-body replay regression uses a small random untrained
CPU network. Root accepted these queries as test work. No primary or V5
checkpoint was loaded for this milestone. No GPU, collection, target dataset,
or training run was started. Joint learned replay and collection still need
a separate go. The coupled preparation stays paused while V6 runs.

Source SHA256 values:

- Joint module: `81bc942f8abc84a18dbe9d46ec64f5dfa7d98fb58b0e6776ed0961fbd46f826c`.
- Tests: `cb598f300f3b922b0648f1caa7d17fad573b220ceb653bd22d43b6aceea9cb16`.
- Replay helper module: `a741e48d1918f144a8a56b833ab641ef77046cca933855f305505cc391abf68e`.
