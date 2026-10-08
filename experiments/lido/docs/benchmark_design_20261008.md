# LIDO evaluation benchmark: design

Status: approved by Anka on 2026-10-08 with the decisions below. The design text follows (the synthesis of a
nine-agent design pass: three designs, three judges, synthesis, adversarial critique, revision).

## Decisions of 2026-10-08

1. The benchmark runs only after a training run, as its final evaluation, on the checkpoints the owner names
   (default: the last epoch and `best_validation.pt`). It is not a per-epoch metric; the in-training validation
   stays as it is.
2. Budget: about one tenth of the training time per evaluated run. The size as designed, 216 states from 32 held-out
   scenes, about 100 minutes per checkpoint on one GPU, fits a 20-hour training run.
3. Reference: LIDO's own fixed point, section 3 (the constrained stationary point with the lagged friction load).
   Not the plain minimiser of the energy.
4. Scope of the first version, about 8 days: the state set and its references, tier A with the cleared-history pass
   (A1) and the driver-history pass (A2), tier B rollouts, the statistics, the JSON and the page. The beam and speed
   tools are reused as they are and reported, not ranked. Later: the on-policy references, the noisy-candidate pass,
   the novel-shape subset.
5. Defaults taken: headline by scene with the per-body median beside it; failed and excluded states count in a
   separate failure column that also ranks; equal weight per size class; harvest drivers v8 epoch 16 and
   `best_validation.pt` alternating; 300-step rollouts; state files under `generated/benchmark_states_<date>/` with
   a copy on `ankac-dgxc-2gpu`.

---

Revised 2026-10-08 from v1 and the critic's review. Code facts re-checked in `experiments/lido/`: step.py:365-371 and 418-423, contact.py:706-712, physics.py:29, rollout.py:210, hex.py:21, fem_accuracy.py:500-513, batch.py:166, `docs/profile_20261008.md`.

## 1. Purpose and what "better" means

The benchmark ranks checkpoints of the same method by per-step accuracy. The target of one step is the converged solution of our own hex incremental potential `Phi` (`physics.energy`) for the same step start, as section 3 defines it. A checkpoint is better when its candidate after 8 queries lies closer to that target on frozen held-out states, when every held-out rollout survives, and when the difference to the other checkpoint exceeds the measured noise. Speed and the beam harness are reported, not ranked. The method is not changed.

## 2. Metrics with formulas and aggregation

Per saved state `s`: `x_0` the start candidate (`Y`, the inertial candidate with pinned rows prescribed; `Y + noise` in the noisy pass), `x_K` the float32 candidate after `K` eager queries from `x_0`, `x*` the float64 reference, "free" the unpinned corners. Metrics are evaluated in float64 on the twin of section 3.

| Metric | Formula | Role |
|---|---|---|
| Position ratio | `rho_K = RMS_free|x_K - x*| / RMS_free|x_0 - x*|` | headline |
| Unsolved energy fraction | `r_K = (Phi(x_K) - Phi*) / (Phi(x_0) - Phi*)`, `eta_K = 1 - r_K` | co-headline |
| Residual ratio | `nu_K = |g(x_K)| / |g(x_0)|`, free-corner projected gradient, floor `nu*` | secondary |
| Regression fraction | share of states with `Phi(x_8) > Phi(x_0)` | secondary |
| Wall crossing | a pair wall-active at `x*` has `d < -1e-6` at `x_8`, or `Phi(x_8) < Phi*` | flag, count shown |
| Per-body ratio | `rho_8^b` over the free corners of body `b`; skipped when `RMS_b|x_0 - x*| < 1e-3` cells | headline table |

`K` in {1, 2, 4, 8}. The build stores per state the float32 floors `rho_floor = rho(fp32(x*))` and `r_floor = r(fp32(x*))`. `rho_K` and `r_K` are clipped to `[floor, 10]`; a non-finite candidate maps to 10, sets the flag `failed` and stays in every checkpoint's row, so pairs stay aligned; the page shows the failed count per checkpoint and regime. The per-state score is `v_s = log10 rho_8` after clipping. The headline `S` is the mean of `v_s` per size class (8k, 32k, 128k), then the mean of the three classes. The page shows `G = 10^S` and the mean digits above the floor. The co-headline `S_E` uses `log10 r_8` after clipping and excludes wall-crossing states, which stay in `S`, with the count next to it (a solver that separates bodies in contact would otherwise score a perfect energy). The per-body value is the median of `rho_8^b` over the bodies of a state, then the same aggregation per body class (free, resting, pinned held, manipulated, beam, from stored flags). It stands beside `G` because the scene RMS dilutes contact errors (question 2).

## 3. The reference solver

Decision request, with a default. Decision 1 names "the minimiser of `physics.energy`", which is ill-defined at wall states: `pair_energies` multiplies `E_d` by `active = (d > 0)` (contact.py:706), so the energy jumps by `kd/2 vn^2` at `d = 0`, and `f_n` is detached (contact.py:712), so the friction gradient is not the gradient of the energy value. Default: `x*` is LIDO's own fixed point, where the float64 gradient of `physics.energy_and_grad` vanishes on the tangent space of the wall-active pairs, with the friction load `f_n` lagged as the code computes it. The owner confirms before step 2 of section 8 starts (question 1); under either answer `rho_K` is measured to the stationary point, the energy metrics use the frozen-load energy, and every state stores `wall_active_count`.

Method (float64 on the twin batch, the float32 pairs as constants):

1. Load rounds. `pair_energies(load=...)` freezes `f_n`, so energy and gradient agree. Each round refreshes the load with damping, `f_n <- (1 - w) f_n + w ke relu(d)`, `w = 0.5`, Anderson depth 3 from round 3; stop when the refresh changes `|g|` by less than 1e-10 relative, at most 20 rounds, else "reference B" (`f_n` frozen at the frictionless solution, counted).
2. Stage A: L-BFGS (strong Wolfe, history 50, 600 iterations) on the frozen-load energy.
3. Stage B: active-set Newton. `A` = pairs with `|d| < 1e-9` and `vn < 0`, constraint `d_q = 0`. PCG on the Hessian (double backward) on the tangent space, forcing tolerance 1e-3, Levenberg-Marquardt shift on negative curvature. Line search on the projected residual with a wall guard: an exact cut for plane and static-face pairs, bisection for body pairs, the same at `J = 0` (physics.py:75). A pair leaves `A` when its multiplier pulls away from the wall.
4. Preconditioner: a cuDSS float64 factor of the block-diagonal per-body Hessian (eigenvalue-clamped cell blocks from `torch.func.vmap(hessian)`, inertia diagonal, intra-body pairs), built once per state after stage A. Fallbacks, logged: `K_s^-1 (x) I_3` applied as in `Fusion.project_gradient` through `Fusion.factor(grid, torch.float64)`, inertia ignored (`K_s` is the fusion weight matrix, not the elastic Hessian); the shifted Kron eigen-decomposition for box grids; Jacobi.
5. Stop: projected residual `<= 1e-8 |g(x_0)|`, energy non-increasing within a round, `A` stable for two iterations; at most 200 iterations.

Pinned corners are eliminated; the inertia term fixes a free body's centroid; inverted Gauss points at `Y` and `x*` are counted and labelled.

Float64 twin. `scene_batch` has no dtype argument and `Pairs` holds float32 geometry, so the twin has its own builder: after `restore_state` (section 5), `Batch.build(gs, device, torch.float64)` receives the state and step-constant tensors (`X`, `V`, `X_prev`, `Y`, `x`, `m_Y`, `m_prev`, `C_prev`, `R_ref`, `c_n`, `cdot_n`), the `Material` tensors and every float field of `Pairs` by exact cast from the float32 batch, so it evaluates exactly the problem the float32 solver solved. `Y` is stored and checked bitwise. Test: `Phi64(Y)` within 1e-5 relative of the stored float32 `E` (measured 7e-7 to 2e-6).

Certificate per state: status (converged, stalled, cycling, reference B), projected and raw residual, `|A|`, `wall_active_count`, load rounds, `Phi*`, inverted counts, the floors, the float64 re-detection fraction, and a two-start check. The second solve starts from `Y` plus a seeded perturbation of 1e-3 cells RMS, not from a checkpoint's candidate, which often sits across a wall and would flag the collision regime. Two solutions are equal when they share the wall-active set, both meet the residual tolerance, and agree within `max(1e-7, 1e-3 RMS|Y - x*|)` cells; else the state is flagged "multi-minimum". The page shows the flagged fraction per regime; the pilot must bring it to at most 10 % per regime before the set is frozen. The second start runs on a 25 % stratified subsample, on every state of a regime above 5 %. Flagged states leave the headline by default and get the no-`x*` metric: the descent relative to the best compared candidate.

Cost (measured float64 energy plus gradient 8.5, 9 and 14.5 ms at 8k, 32k and 128k; HVP 12.5, 20 and 61 ms; 2.1 GB peak): 20 to 40 s per 8k state, 1 to 3 min at 32k, 2 to 6 min at 128k. The build of 216 states takes 8 to 12 GPU hours, once (up to 4 more with the second start everywhere), about 4 hours wall on three GPUs; the harvest of section 4 is another GPU hour, listed separately.

Drift guard: `run` re-checks `Phi(x*)` and the projected residual of every state in float64 (14.5 ms each at 128k) and refuses to score on a mismatch above 1e-8 relative; the manifest records device name and torch version.

## 4. The held-out state set and scene set

Scenes. 32 scenes from `sample_scene(BENCH_SEED, index, cfg_variant, validation=True)`, `BENCH_SEED = 20261008`, disjoint from the trainer's `cfg.seed = 73` scenes. Sizes 8k, 32k, 128k: 12, 12, 8 scenes. Three regimes per size (4/4/4; at 128k 3/3/2) by config overrides as in `render_scenes.build_scene`: training-like (the v8 final mix); collision-heavy (free bodies, drift 0.6 to 1.0 m/s, `mu_f` 0.5 to 1.0, `kappa` 100 to 1000, well); pinned and manipulated (pinned fraction 0.8, all manipulation kinds, pinned contact faces on). Novel shapes: 4 extra 8k scenes from a second library, `shape_library_seed = 20262`; a labelled subset outside the headline.

Harvest. 192 scene states at steps {0, 5, 20, 60, 150, 299} of each scene, rolled with 8 queries per step, no noise, own translation and the training guards. Two drivers alternate, so no checkpoint is scored only on its own trajectory: even scene indices use v8 epoch 16, odd indices `best_validation.pt` (epoch 6); the manifest records the driver per state. `compare` marks each (checkpoint, state) pair `on_own_trajectory` and prints every checkpoint's headline over all states and over the other driver's states; the two must agree within `R`. A state is skipped when `RMS|Y - x*| < 1e-3` cells or `Phi(Y) - Phi* < 100` loss floors; the next step replaces it. On a guard trip (`blowup_energy_factor`, `reset_penetration_r`) the harvested states stay, the scene is marked "truncated at step s", the missing steps come from the next scene index of the same regime stream, and `manifest.json` lists every replacement. Plus 8 beam states (`fem_accuracy` scenarios at substeps 50 and 500, driven by the reference) and 16 novel-shape states. 64 scene states (two per scene) also store a seeded candidate-noise field (RMS from `candidate_noise_range`) for the noisy pass, where `x_0 = Y + noise` enters every ratio.

Record `state_NNNN.pt`: scene index, step, driver, `X`, `V`, `X_prev`, `Y`, the history `hist_grad`, `hist_update` ([C,7,3] float32, `MODE_COUNT = 7`) and `hist_valid` as the driver left them, the manipulation time, the compact pair list (all `Pairs` fields), the `Material` tensors, the optional noise seed, `x*` in float64, `Phi*`, `Phi(Y)`, `gX(Y)`, the floors, the body-class flags and the certificate. Size: 36 MB at 128k, 9 MB at 32k, 2.6 MB at 8k; about 2.6 GB in total under `generated/lido_bench_states_v1/`. The history goes to float16 only if the node features stay bitwise equal. `C_prev` (37 MB at 128k) is not stored; the float32 `prepare` rebuilds it from `X`. `manifest.json` holds seeds, configs, both driver sha256, the code commit, device name, torch version and the sha256 of every file. A reference-settings change bumps the set version; `run` never rebuilds.

On-policy references: steps {10, 50, 150, 299} on 6 of the 8k rollout scenes, 24 per checkpoint, 20 to 40 s each, 8 to 16 GPU minutes; the on-policy `rho_8` stands beside the frozen-state `G` in the headline table. Tier B also compares its step-start residual, penetration and pair-count medians with the frozen set; a factor-2 difference calls for a new set version.

## 5. Tiers A to D

Measured costs (idle L40, v8 epoch 16, eager, learned head, no compile): 33 ms per query at 8k and 32k (launch-bound), 70 ms at 128k; pair detection 9.5 ms per step at 128k (profile section G); 25 ms per `K = 16` beam substep (recorded `step_ms_median`). The page prints the wall time the pilot measured.

| Tier | Content | Budget |
|---|---|---|
| A states | 216 states, `Step.query` + `commit` eager, `K = 8` from `x_0`; no noise, no compile, `physics.DETERMINISTIC = True`. `restore_state(batch, record)` installs the stored pairs (mismatch flag) and history, then recomputes `batch.E, batch.gX = physics.energy_and_grad(batch, batch.x)` and reruns `_check_picard`, which `prepare` computed with re-detected pairs (step.py:418-423). Four passes on one batch per state: (A1) history cleared (`hist_valid = False`, zero history tensors), own translation mode, the headline (every network trained on step-0 states without history); (A2) the driver's history, labelled "driver history"; (A3) history cleared, `implicit_contact` (the head's share); (A4) the 64 noisy candidates | about 10 min |
| B rollout | 32 scenes from placement, 300 steps of 8 queries, eager, own translation; `scene_metrics` per step (residual, penetration, inverted cells, edge ratios, rest bias); survival under `reset_penetration_r` and `blowup_energy_factor`; `momentum_drift_check` on one 8k scene; the 24 on-policy references. Three processes, one per size class, scheduled by `run` on separate GPUs; the references split 12 and 12 into the 8k and 32k processes | queries 16 + 16 + 23 min; about 25 min wall on three GPUs, 56 min serial |
| C speed | one settled scene per size plus the beam; own process with `physics.DETERMINISTIC = False` asserted (the flag costs 10 % on the beam). Two columns: the checkpoint's production path (eager learned head for v7 and v8; captured `implicit_contact` without a head, since rollout.py:210 refuses to capture the head) and captured `implicit_contact` for every checkpoint. `CapturedQuery` replay timed by `bench_query.time_blocks` (5 blocks of 20); detect plus advance per step. The profile measured the cuDSS capture at 128k: 66.1 ms eager, 64.2 ms replay (3 % saved); capture matters at the small sizes. The row records the path that ran; a busy GPU (`nvidia-smi` above 5 %) voids the row | 5 min |
| D beam | `fem_accuracy.run_scenario`, four scenarios, `K` in {4, 8, 16}. `tier_beam` sets `physics.DETERMINISTIC = True`, `rollout.COMPILE_MODE = "default"`, `RUN_RECORD` and `CONTACT_CONDITIONING` before the call, as `fem_accuracy.main` does (fem_accuracy.py:500-513) | about 12 min: 3,000 to 4,000 substeps per scenario at 25, 13 and 7 ms, plus 12 warm-ups |

Every tier loads the network through `rollout.load_network`, which restores the trained step cap; the page records the cap and its source (checkpoint key, `report.json`, ramp formula) and warns when compared checkpoints differ. Both module flags go into `benchmark.json`. Wall time per checkpoint: about 30 min on four GPUs (A, C, D on one, B on three), 50 min on two, 100 min on one. `--quick` (A, C, D, 8k rollouts): about 45 min on one GPU, 25 min on two.

## 6. Outputs

Package `experiments/lido/bench/` (files in section 8). CLI `python -m experiments.lido.bench` with four subcommands: `build-states --out <set> --drivers <ckpt> <ckpt> --devices ...`; `run --checkpoints A.pt B.pt --states <set> --out generated/lido_bench_<date> --devices ... [--tiers ...] [--translation run|learned|implicit_contact] [--rollout-steps 300] [--quick] [--repeat-first] [--solver auto|multigrid] [--publish-slug S]`; `compare --out <dir>` (paired statistics); `report --out <dir>` (rebuild the page from JSON).

One `benchmark.json` per run: `schema_version 1`, `code_commit`, the two module flags, `device`, `torch_version`, manifest hashes, drift-guard result, `R`, minimum detectable difference, ranking, eligibility, the paired matrix with CI, win rate, sign test and Holm marks; and one embedded section per checkpoint: `checkpoint` (path, sha256, epoch, step cap and source); `states` (set hash, reference settings, per-state rows with `rho`, `r`, `nu` per `K`, floors, per-body values, `failed`, `wall_crossing`, `on_own_trajectory`; a summary per pass); `onpolicy`; `rollout` (per scene: survived, final `scene_metrics`, rest bias); `speed` (both path columns, CI, GPU utilisation); `beam`. Per-checkpoint raw files stay under `<out>/<checkpoint>/` as links.

One page `index.html`, built by a 30-line table helper in `bench/site.py` with the style constant copied into the package (`fem_accuracy_site.table_html` emits the VBD comparison layout; `_STYLE` lives in the read-only old package), published through `render_scenes.publish`. Sections: the headline table (`G` with CI and cluster count, digits above the floor, per size and regime, per-body median, on-policy `rho_8`, failed and wall-crossing counts, multi-minimum fraction per regime, survivors, rest bias, ms per query in both columns, beam verdict, step cap and source, measured wall time); one compact table per tier; the excluded-states table; the compare matrix (metrics as rows, checkpoints as columns, the paired marks); links to the raw files. No inline media.

## 7. Statistics for comparing checkpoints

Resampling unit: the scene. The headline averages per size class, so the cluster bootstrap is stratified by class: each draw resamples 12, 12 and 8 scenes within their class, fixed seed, 10,000 draws. Beam states form one cluster and novel-shape scenes their own, outside the headline. Intervals are BCa, 95 %. Every CI prints its cluster count. Paired comparison over all checkpoint pairs on the same states: `Delta_s = v_s^A - v_s^B`, mean `D_AB` with the stratified cluster-bootstrap CI. Win rate and sign test run on the 32 per-scene mean differences, not on the 216 correlated states. Holm correction over the pairs against the leader at family alpha 0.05; the matrix shows raw and adjusted marks.

Repeatability floor `R`: `--repeat-first` runs tier A three times for the first checkpoint; `R` is the maximum pairwise difference of `S`. "Deterministic" means reproducible within `R` under the listed seeds, `physics.DETERMINISTIC = True` and the fixed evaluation order; cuDSS and the float32 contact scatter stay non-reproducible (physics.py:29). `--solver multigrid` removes the cuDSS part and is labelled on the page. Ranking rule: (1) eligible when every rollout scene survives with penetration below `reset_penetration_r` and the beam tier is finite, as `report.selection_better` does; eligible ranks above ineligible; (2) among eligible, ascending `S`; (3) tied with the leader when the paired CI contains 0 or `|D| < R`. Power: the pilot on v8 epochs 6, 12 and 16 estimates the between-scene variance; the page prints the minimum detectable difference (CI half width); when it exceeds the ablation effect to resolve (0.1 digits assumed), an extension set of 16 more scenes is built. Test: on synthetic clustered data with a known mean difference the 95 % CI must cover it in 93 to 97 % of 2,000 trials. Golden numbers: a frozen result on the fixture state set of section 8 (tiers A and D), stored in the tests with tolerance `R`.

## 8. Implementation plan

| Order | Files | Content and tests | Days |
|---|---|---|---|
| 1 | `cli`, `schema`, `stats`, `scene_sets` | skeleton, JSON dataclasses, stratified BCa cluster bootstrap, Holm, per-scene sign test, scene lists; tests: coverage, aggregation on hand-made data, a NaN candidate maps to 10 and sets `failed` | 1.5 |
| 2 | `reference` | twin builder, load rounds, L-BFGS, active-set Newton, preconditioner and fallbacks, certificate; tests: beam to 1e-9, dense Newton on a small frictionless scene, a wall-active frictional state against an independently coded energy and gradient, `Phi64(Y)` against the stored `E` | 4 |
| 3 | `states` | two-driver harvest with truncation handling, records, floors, cache, manifest, drift guard, `restore_state`; tests: record round trip (`physics.energy_and_grad` bitwise equal to the stored `Phi(Y)` and `gX`), `restore_state` against a fresh `prepare` on an unmodified state, manifest hash check, drift-guard trip on a modified record; the 8 to 12 h build in the background | 2.5 |
| 4 | `tier_states`, `tier_rollout` | the four passes, on-policy references, the three-process rollout; tests: `evaluate` on a 2-body CPU-sized scene against a hand-written `Step` loop, the pair-mismatch and cleared-history paths, the survival flag on a forced blow-up | 2 |
| 5 | `tier_speed`, `tier_beam` | `time_blocks` timing, both path columns, GPU gate, module flags; tests: path label, GPU gate on a mocked `nvidia-smi`, capture smoke test on a cuDSS voxel scene, flags set and restored around `run_scenario` | 1 |
| 6 | `site` | table helper, style constant, one page, `report` command, publish; test: build from a fixture `benchmark.json` with a row-count check of every table | 1.5 |
| 7 | pilot | v8 epochs 6, 12 and 16; `R` from three repeats, MDD, the multi-minimum fraction against the 10 % bound, measured wall times; a 2-scene, 1k-cell fixture state set under `tests/reference/` for the golden numbers (GPU-skipped); `docs/benchmark.md` | 2 |

Total 14.5 days. Reused unchanged: the physics, contact, scene and `Step` code, `scene_metrics`, `momentum_drift_check`, `run_scenario`, `CapturedQuery`, `time_blocks`, `load_network`, `render_scenes.publish`, `report.atomic_write`, `report.selection_better`; `pd_baseline.Residual64` is the float64 pattern. A reduced version without the active set takes 10 days but biases the collision regime toward easy states. Follow-up: a trainer hook `selection_source = "bench_states"` (new config key, round-trip test) calling the pure `tier_states.evaluate` on rank 0.

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Active-set Newton cycles, stalls or finds another stationary point | L-BFGS stage, LM shift, cycle detector, two-start certificate from a perturbed `Y`; flagged states excluded and counted per regime with the 10 % bound; no-`x*` fallback metric |
| The lagged friction load does not contract on sliding states | damped update, Anderson, round counter, "reference B" |
| Energy jumps at `d = 0` and `J = 0` | wall guards; wall crossings flagged, counted, excluded from `S_E`; the headline `rho` does not depend on the energy value |
| Harvest bias toward the driver; exploding candidates | two drivers, the `on_own_trajectory` split, the cleared-history pass, on-policy references on the headline, set-version rule; clip to 10, `failed` flag, aligned rows |
| cuDSS and scatter noise; too few clusters | `R` from three repeats in the tie rule, `DETERMINISTIC` on, `--solver multigrid`; stratified BCa, cluster counts, MDD printed, extension set |
| Busy GPU; silent eager fallback of capture; flag leakage between tiers | utilisation gate, path label, own process for tier C with the flag asserted |
| Slow 128k references; new config keys or shape libraries; another GPU or torch version; benchmark code drift | the first build times 128k before the split; full config in the manifest, a changed generator bumps the set version; device and torch version in the manifest, drift guard at 1e-8; golden numbers on the fixture set |

## 10. Open questions for the owner

1. Reference definition: confirm the default of section 3 (LIDO's own fixed point, the constrained stationary point with the lagged friction load) before step 2 starts.
2. Headline: scene RMS `rho_8` leads with the per-body median beside it, or the per-body median leads? The energy fraction `r_8` stays the co-headline.
3. Do excluded and failed states count against a checkpoint, or only appear in the tables?
4. Equal weight per size class, or weight by state count?
5. Drivers for the harvest: v8 epoch 16 and `best_validation.pt` (epoch 6) alternating, as proposed, or one driver outside every planned comparison?
6. Rollout horizon: 300 steps (about 25 min wall on three GPUs), or 450 steps (about 37 min)?
7. Novel-shape subset and noisy-candidate subset: keep both outside the headline, or drop one?
8. Tier A passes: all four, or only A1 and A2 (saves about 3 min)?
9. The smallest difference the ablation round must resolve (0.1 digits assumed)?
10. Location and backup of the 2.6 GB state set.

## 11. Rejected critique

- Copy `C_prev` into the twin from the record: `C_prev` is [C,8,3,3] float32, 37 MB at 128k, and would double the record. The float32 `prepare` rebuilds it from the stored `X`, the twin exact-casts it, and the round-trip test of step 3 checks `Phi(Y)` and `gX` bitwise.
- Bitwise runs through `--solver multigrid`: offered as a labelled variant, not claimed as bitwise. The float32 contact scatter stays non-reproducible under `DETERMINISTIC` (physics.py:29); a fixed-order scatter is a code change outside this design.
- A driver outside the comparison set: not the default. Every eligible v8 checkpoint is a possible future candidate; the alternation with the `on_own_trajectory` split gives the same protection and keeps the check visible (question 5).
- `S_E` on the frozen-load energy with one-sided `E_d`: not adopted. Excluding wall-crossing states from `S_E` is simpler, and the count is shown.
