# LIDO evaluation benchmark: overview with pilot data

Published page: https://ankachen.com/artifacts/lido-benchmark-overview-20261009/index.html

Written 2026-10-09 for Anka from the package `experiments/lido/bench/`, the approved design
`docs/benchmark_design_20261008.md`, the tests `tests/test_bench_*.py` and a pilot run on this machine
(4 L40 GPUs, raw output under `generated/benchmark_overview_20261009/`). Every number below comes from the code
or from that run. Where the code and the design text differ, this document follows the code and says so.

## 1. What the benchmark measures and why

LIDO is a learned solver. One physical step asks the network `K` times for a correction of the current
candidate positions (one ask is a "query"). The benchmark measures how close the candidate after 8 queries gets
to the exact answer of the same step. The exact answer is computed once, in double precision, by a classical
solver, and frozen. Every checkpoint is then judged on the same frozen states against the same answers.

The benchmark ranks checkpoints of the same method. It runs once, after a training run, on the checkpoints the
owner names (default: the last epoch and `best_validation.pt`). It is not a per-epoch metric. Speed and the beam
harness are reported but do not rank. The benchmark changes nothing in the method.

A checkpoint is better when, on the frozen states, its candidate after 8 queries lies closer to the reference,
when every held-out rollout survives, and when the difference to the other checkpoint is larger than the measured
noise.

## 2. The state set

A "state" is the start of one physical step of a scene: the positions `X`, velocities `V`, the previous
positions, the inertial candidate `Y`, the contact pairs the float32 solver detected, the material tensors, and
the network's history tensors. A record `state_NNNN.pt` holds all of this plus the reference `x*`.

### 2.1 Scenes

The scene set is frozen in `bench/scene_sets.py`:

| Item | Value |
|---|---|
| Scenes | 32 held-out scenes from `sample_scene(BENCH_SEED, index, variant, validation=True)` |
| `BENCH_SEED` | 20261008 (the trainer uses `seed = 73`, so the scenes are disjoint) |
| Size classes | 8k, 32k, 128k cells: 12, 12 and 8 scenes (indices 0 to 11, 12 to 23, 24 to 31) |
| Regimes | training, collision, pinned; `REGIMES[i % 3]` inside a class: 4/4/4 per class at 8k and 32k, 3/3/2 at 128k |
| Drivers | two checkpoints alternate: even scene index uses driver 0, odd uses driver 1 |

The regimes are config overrides on the run's own config:

- training: the run's final scene mix; only `scene_cells` changes.
- collision: no pinned bodies, no beams, no pinned contact faces; drift speed 0.6 to 1.0 m/s; friction `mu_f`
  0.5 to 1.0; contact stiffness `kappa` 100 to 1000; the world well on.
- pinned: pinned body fraction 0.8; every manipulation kind (held, hanging, translate, rotate, separate) with equal
  weight; pinned contact faces on every pinned body.

### 2.2 Harvest

Each scene is rolled from placement by its driver checkpoint with 8 eager queries per step, no candidate noise,
the run's own translation mode, and the training guards. At the physical steps 0, 5, 20, 60, 150 and 299 the
step start is captured. The two steps after each harvest step are also captured as spare candidates. That gives
6 slots per scene, 192 slots over the 32 scenes.

Two drivers alternate so that no checkpoint is scored only on states from its own trajectory. The manifest records
the driver of every state. `compare` splits each checkpoint's score into own-trajectory and other-driver states;
the two must agree within the repeatability floor `R` (section 6).

### 2.3 Skip rule and eligibility of a state

A captured state is useful only when the step has something left to solve. After the reference is solved, the
state is skipped when either holds (`states.skip_state`, settings `ReferenceSettings`):

| Rule | Threshold | Meaning |
|---|---|---|
| Position rule | `RMS|Y - x*| < 1e-3` cells | the start candidate already sits on the answer |
| Energy rule | `Phi(Y) - Phi* < 100 x floor` | the energy left to remove is less than 100 loss floors |

`floor` is the largest per-body loss floor of the scene (`states.scene_floor`). The design text said "loss
floors" without saying which; the first pilot on the Colossus machine summed the floors over all bodies and skipped
every 8k state, because 100 summed floors was about the whole energy drop of an 8k scene. Commit `e4ae25af2`
changed the rule to the largest body's floor. `Phi(Y)` here is the frozen-load energy at `Y` under the load of
`x*`, the same energy tier A divides by.

When a slot's harvest step is skipped, the first spare step that passes takes its place. When every candidate is
skipped, the harvest step's record stays in the set, marked `excluded` with reason `skipped`. It appears in the
tables but not in the headline.

A state is also excluded when its reference is not trusted: status `reference_b` (section 3) or the
`multi_minimum` flag (two starts disagree). The manifest records the excluded fraction per regime. The design asks
the pilot to bring the multi-minimum fraction to at most 10 % per regime before the set is frozen.

### 2.4 Guard trips and replacements

The harvest uses the training guards on every committed step: a non-finite energy, a body energy above
`blowup_energy_factor` (1e6) times its floor, or a penetration deeper than `reset_penetration_r` (3.0 sample
radii). When a guard trips at step `s`, the states before `s` stay, the scene is marked `truncated_at = s`, and
the missing steps come from the next unused scene index of the same (class, regime) stream (indices 32 and up).
The manifest lists every replacement. At most 4 replacement rounds per stream.

### 2.5 What a record stores

Scene index, step, driver, `X`, `V`, `X_prev`, `Y` (checked bitwise against a fresh `prepare`), the history
tensors as the driver left them, the manipulation time, the compact pair list, the material tensors, `x*` in
float64, the lagged friction load at `x*`, the wall-active mask, `Phi*`, `Phi(Y)`, `gX(Y)`, the float32 floors,
the body classes and the certificate. `C_prev` is not stored; the float32 `prepare` rebuilds it. The design
measured 2.6 MB per 8k record, 9 MB at 32k, 36 MB at 128k.

## 3. The reference

The reference `x*` is LIDO's own fixed point (decision 3 of 2026-10-08): the point where the float64 gradient of
the frozen-load energy vanishes on the tangent space of the wall-active contact pairs, with the friction load
lagged as the float32 code computes it. It is not the plain minimiser of `physics.energy`. That energy jumps at
contact distance `d = 0` (the damping term switches on) and its friction gradient is not the gradient of its
value, so a plain minimiser would be ill-defined at wall states.

Terms:

- Frozen load: `contact.pair_energies(load=...)` holds the normal force `f_n` of every pair fixed, so energy and
  gradient agree.
- Wall: a contact pair at `d = 0` that is approaching (`vn < 0`). The energy jumps by `kd/2 vn^2` there.
- Wall-active pair at `x*`: `|d| < 1e-9` and `vn < 0` (`active_distance`).
- Projected residual: the free-corner gradient projected onto the tangent space of the wall-active pairs. This is
  the residual the solver drives to zero.

### 3.1 Method

The solver works in float64 on a "twin" of the float32 batch: every tensor of the restored batch is cast exactly,
so the twin evaluates exactly the problem the float32 solver saw. The twin check requires `Phi64(Y)` to match the
stored float32 energy within 1e-5 relative (measured 7e-7 to 2e-6 in the design pass).

1. Load rounds (`lagged_load_rounds`). The chain starts from the frictionless solve (load 0). Each round solves the
   frozen-load problem, then refreshes the load with damping `f_n <- (1 - w) f_n + w ke relu(d)`, `w = 0.5`, with
   Anderson mixing of depth 3 from round 3. Early rounds solve loosely (relative residual 1e-3, then one tenth of
   the last load change); the round that passes the load test is polished to the full tolerance.
2. Stage A (`stage_a_lbfgs`): L-BFGS with strong Wolfe line search, history 50, at most 600 iterations, on the
   frozen-load energy.
3. Stage B (`stage_b_active_set_newton`): active-set Newton. PCG on the tangent-space Hessian (double backward),
   forcing tolerance 1e-3, at most 500 inner iterations, Levenberg-Marquardt shift on negative curvature, a line
   search on the projected residual with a wall guard (the step is cut where a pair would cross its wall or a
   Gauss point would invert). Pairs that reach a wall join the working set; a pair leaves when its multiplier pulls
   away from the wall.
4. Preconditioner: a cuDSS float64 factor of the block Hessian (eigenvalue-clamped cell blocks, inertia diagonal,
   pair blocks), built after the first stage A and rebuilt once for the first non-zero load. Fallbacks, logged in
   the certificate: the fusion weight matrix `K_s`, the Kron eigen-decomposition for box grids, Jacobi.

### 3.2 Tolerances and statuses

| Setting | Value | Role |
|---|---|---|
| `residual_tolerance` | 1e-8 | stop when the projected residual is below 1e-8 x `|g(Y)|` |
| `stable_active_iterations` | 2 | the working set must be unchanged for 2 iterations |
| `newton_iterations` | 200 | cap of stage B per round |
| `load_tolerance` | 1e-6 | a load refresh that changes `|g|` by less than this (relative to `|g(Y)|`) ends the rounds |
| `load_rounds_max` | 30 | cap of load rounds |
| `load_accept_tolerance` | 1e-4 | when the rounds run out, a last change at most this large is still accepted |
| `active_distance` | 1e-9 | wall-active rule at `x*` |
| `twin_energy_tolerance` | 1e-5 | `Phi64(Y)` against the stored float32 energy |
| `drift_tolerance` | 1e-8 | the drift guard before scoring |

The design text (section 3) states load tolerance 1e-10 and at most 20 rounds. The code now uses 1e-6, 30 rounds
and the 1e-4 acceptance. The Colossus pilot found that frictional body-contact states never reached 1e-10 in 20
rounds, so every such state fell back to `reference_b` and left the headline. Commit `e4ae25af2` set the realistic
scales: the LIDO fixed point is a float32 quantity, so 1e-6 and 1e-4 are the scales that mean something. The
module docstring of `reference.py` still quotes the old numbers; the dataclass `ReferenceSettings` is the source
of truth and is stored in every manifest.

Statuses of the certificate:

| Status | Meaning | Headline? |
|---|---|---|
| `converged` | the load rounds settled within 1e-6 and the last stage B met every stop rule | yes |
| `converged_loose` | the rounds ran out but the last load change was at most 1e-4; the final solution is kept and polished to the full residual tolerance | yes |
| `stalled` | stage B ended without meeting the stop rules: a failed line search 3 times in a row, the working set differs from the design's wall-active set at the end, or the energy rose by more than 1e-6 relative over a round | yes, as the code stands |
| `cycling` | the same active set returned 3 times without a lower residual | yes, as the code stands |
| `reference_b` | the load did not settle: the load is frozen at the frictionless solution and the solve is repeated once with it | no, excluded |

Note on `stalled` and `cycling`: `states._flag_exclusion` excludes only `reference_b` and `multi_minimum`. A state
whose stage B stalled stays in the headline with whatever residual it reached. The certificate stores the
residual, so a reader can check it, but the page does not flag it. This is worth a look (section 9).

### 3.3 Certificate and the two-start check

Per state the certificate stores: status, projected and raw residual, `|g(Y)|`, the active-set size, the
wall-active count, the load rounds, `Phi*`, the inverted Gauss points at `Y` and at `x*`, the re-detection fraction
(the share of the stored pairs that a fresh float32 detection at `X` finds again), the stage iterations, the
preconditioner and its fallbacks, the wall time, and the two-start check.

Two-start check: a second solve starts from `Y` plus a seeded perturbation of 1e-3 cells RMS. The two solutions
agree when both converged, they share the wall-active set, and they lie within `max(1e-7, 1e-3 x RMS|Y - x*|)`
cells of each other. Otherwise the state is flagged `multi_minimum` and excluded. The check runs on a 25 %
subsample stratified by class and regime; a regime whose flagged fraction exceeds 5 % gets the check on every
state.

### 3.4 Floors and the drift guard

The build stores two float32 floors per state: `rho_floor = rho(fp32(x*))` and `r_floor = r(fp32(x*))`, the
ratios a perfect float32 answer would score. Tier A clips every ratio to `[floor, 10]`.

Before any scoring, `run` verifies the sha256 of every file in the manifest and re-computes `Phi(x*)` and the
projected residual of every state in float64 on the scoring device. It refuses to score when a relative difference
exceeds 1e-8. The energy difference is relative to `max(|Phi*|, sum of the loss floors)`, the residual difference
to `|g(Y)|`.

## 4. Tier A: per-step accuracy

Tier A restores every state, runs 8 eager queries from the start candidate `x_0 = Y`, and measures the
candidates after `K` = 1, 2, 4 and 8 queries in float64 on the twin. `physics.DETERMINISTIC = True`, no noise, no
compile, the run's own translation mode.

| Metric | Formula | Clip | Role |
|---|---|---|---|
| Position ratio | `rho_K = RMS_free|x_K - x*| / RMS_free|x_0 - x*|` | `[rho_floor, 10]` | headline |
| Unsolved energy fraction | `r_K = (Phi(x_K) - Phi*) / (Phi(x_0) - Phi*)` | `[r_floor, 10]` | co-headline |
| Residual ratio | `nu_K = |P g(x_K)| / |P g(x_0)|` | floor only | secondary |
| Regression | `Phi(x_8) > Phi(x_0)` | flag | secondary |
| Wall crossing | a pair wall-active at `x*` has `d < -1e-6` at `x_8`, or `Phi(x_8) < Phi*` by more than 1e-8 relative | flag | excluded from `S_E`, kept in `S` |
| Failed | a non-finite candidate or energy | every ratio 10, flag | the row stays so pairs stay aligned |
| Per-body ratio | `rho_8^b` over the free corners of body `b` | None when `RMS_b|x_0 - x*| < 1e-3` cells | per-body table |

"RMS_free" means the root mean square over the unpinned corners. `Phi` is the frozen-load energy with the load
stored at `x*`. `P g` is the free-corner gradient projected onto the tangent space of the wall-active pairs at
`x*`. A ratio of 1 means the queries made no progress; a ratio of 0.1 means one digit of the error was removed.

Two passes run on the same restored batch per state:

- A1, "cleared history": `hist_valid = False` and zero history tensors. This is the headline pass. Every network
  trained on step-0 states without history, so this pass is fair to all.
- A2, "driver history": the history tensors as the driver left them.

The design's A3 (`implicit_contact` translation) and A4 (noisy candidates) are outside this version.

## 5. Tier B: rollouts

Tier B rolls the 32 scenes from placement for 300 steps of 8 eager queries with the run's own translation. Per
step it records `validation.scene_metrics` (residual, penetration, inverted cells, edge ratios, rest bias) and
checks survival: a non-finite energy, an energy above `blowup_energy_factor` x floor, or a penetration deeper than
`reset_penetration_r` (3.0 sample radii, from the run config) ends the scene as failed with the step number. The
momentum drift check runs on the first 8k training scene for 20 steps. One process per device, the size classes
split by measured minutes (8k 16, 32k 16, 128k 23). `--quick` rolls the 8k class only.

Per scene the step-start medians of residual, penetration and pair count are kept. The design uses them as the
set-version check: a factor-2 shift against the frozen set calls for a new set version.

## 6. Statistics

Aggregation (`stats.py`):

- Per state `v_s = log10 rho_8` after the clip. A failed state scores `log10 10 = 1`.
- Headline `S` = mean of `v_s` per size class, then the mean of the three classes (equal weight per class,
  decision 5). The page shows `G = 10^S`, the geometric mean ratio, and the digits above the floor.
- Co-headline `S_E` = the same on `log10 r_8`, without the wall-crossing states.
- Per-body value = median of `rho_8^b` over the bodies of a state, then the same class aggregation; also per body
  class (free, resting, pinned held, manipulated, beam).
- Excluded states leave every mean. The failure column counts failed plus excluded states and also ranks.

Confidence intervals:

- The resampling unit is the scene, because the 6 states of one scene are correlated. The bootstrap is stratified
  by size class: each draw resamples the scenes within their class with replacement and takes every state of a
  drawn scene. 10,000 draws, seed 20261008.
- A draw takes one scene fewer than the class holds (11, 11 and 7). Resampling all `n` clusters understates the
  variance of a mean by `(n - 1) / n`; with 8 scenes in the 128k class the coverage test measured 92 to 93 % with
  `n` and 93 to 95 % with `n - 1` (Rao, Wu and Yue 1992).
- Intervals are BCa (bias-corrected and accelerated) at 95 %. The bias correction uses the share of draws below
  the estimate; the acceleration uses the jackknife over scenes. Every interval prints its cluster count.
- The test `test_coverage_on_clustered_data` asks the 95 % interval to cover a known mean difference in 93 to 97 %
  of synthetic trials.

What the interval covers: the scene-to-scene variation of the checkpoint's score on scenes like these. It does
not cover the run-to-run noise of the solver itself (cuDSS and the float32 contact scatter are not bitwise
reproducible). That noise is the repeatability floor `R`.

Paired comparison over every pair of checkpoints on the shared states (excluded states dropped):

- `Delta_s = v_s^A - v_s^B`, mean `D_AB` with the class aggregation and the stratified cluster-bootstrap CI.
- Win rate and a two-sided exact sign test on the per-scene mean differences (32 values, not 216 correlated
  states).
- Holm step-down correction over the pairs against the leader at family alpha 0.05; the matrix shows raw and
  adjusted marks. The metrics of the matrix are `S`, `S_E`, the per-body median and the failure flags.

Repeatability floor `R`: `--repeat-first` runs tier A three times for the first checkpoint; `R` is the maximum
pairwise difference of `S`. The minimum detectable difference (MDD) is the half width of the paired CI of the
leading pair. The design assumes the ablation round must resolve 0.1 digits; when the MDD exceeds that, an
extension set of 16 scenes is built.

## 7. How a network is judged against the base

Ranking rule (`stats.rank_checkpoints`, `stats.eligible`):

1. Eligible when every tier B scene survived with maximum penetration below `reset_penetration_r` and the beam
   tier, when it ran, is finite. A checkpoint without rollout scenes is not eligible. Eligible ranks above
   ineligible.
2. Among eligible checkpoints, ascending `S` (lower is better).
3. A checkpoint is tied with the leader when the paired CI contains 0 or `|D| < R`. The tie is a mark in the
   matrix, not a change of the order.

The page also checks the driver split: `S` over the other driver's states must agree with `S` within `R`
(`driver_split_ok`); otherwise the harvest biased the comparison toward one checkpoint.

## 8. Cost of a full run

From the design (measured on an idle L40, v8 epoch 16, eager, learned head):

| Item | Cost |
|---|---|
| Query | 33 ms at 8k and 32k (launch-bound), 70 ms at 128k |
| Reference solve | 20 to 40 s per 8k state, 1 to 3 min at 32k, 2 to 6 min at 128k (design estimate) |
| Build of 216 states | 8 to 12 GPU hours once, about 4 hours wall on three GPUs; plus 1 GPU hour harvest |
| Tier A per checkpoint | about 10 min |
| Tier B per checkpoint | about 25 min wall on three GPUs, 56 min serial |
| Full run per checkpoint | about 30 min on four GPUs, 50 min on two, 100 min on one; `--quick` about 45 min on one |

The Colossus pilot (GB300 box, `docs/colossus_status.md` section 5) measured 64 to 87 s for step-0 to step-2 8k
states and 876 to 1788 s for body-contact states with the old 1e-10 load tolerance, all CPU-launch-bound. The
pilot on this machine is in section 9.

## 9. Pilot on this machine

Everything in this section ran on this machine (4 NVIDIA L40, torch 2.11.0+cu128, code commit `ca66022f3`) on
2026-10-09 and 2026-10-10. Raw output: `generated/benchmark_overview_20261009/` (`states/`, `run/`, `figures/`,
the logs and the four driver scripts). The design's 32-scene set was out of reach for one night, so the pilot
built a small set: 3 scenes of the 8k class, one per regime, with the 6 designed harvest steps each.

### 9.1 State set

| Item | Value |
|---|---|
| Scenes | 0 (training, 20 bodies, driver `epoch_0016`), 1 (collision, 21 bodies, driver `best_validation`), 2 (pinned, 24 bodies, driver `epoch_0016`) |
| Drivers | `v8/epoch_0016.pt` (epoch 16, step cap 0.05 from the checkpoint) and `v8/best_validation.pt` (epoch 6, step cap 0.0331 from the ramp formula) |
| Harvest | 18 captures per scene (6 harvest steps plus 2 spares each) in 114 to 116 s per scene, 3 GPUs in parallel |
| Reference solves | 48 candidates (the harvest step plus up to 2 spares per slot), 12,607 GPU seconds in total (3.5 GPU hours), median 62 s, maximum 1,652 s |
| Final records | 18 (one per slot), 2.64 MB each, set hash `4e683310aea0` |
| Kept in the headline | 2: state 0 (scene 0, step 0) and state 12 (scene 2, step 0) |
| Excluded | 16, all with reason `skipped` |
| Wall time of the build | 2 h 57 min on 4 GPUs (22:16 to 01:13 UTC), of which 1 h 15 min was the regime-wide second start on one GPU |

The build ran twice. The first pass (3 GPUs, default settings) died on the step-21 candidate of scene 0: the twin
check measured 1.16e-5 relative against the 1e-5 tolerance and raised inside a pool worker. The pool holds a
worker's exception until every worker finishes, so the other two workers kept solving for 25 minutes toward a
build that could not write a manifest. The second pass used a 6-line driver script
(`generated/benchmark_overview_20261009/build_states_driver.py`) that calls `states.harvest` with
`twin_energy_tolerance = 2e-5`; the manifest records that setting, and `set_version` is `pilot-20261009`. The
resume kept every finished record and skip marker of the first pass. Nothing in `bench/` changed.

Why 16 of 18 slots were skipped: the position rule passed everywhere (`RMS|Y - x*|` from 0.0045 to 0.0965 cells,
all above 1e-3), and the energy rule failed everywhere except at step 0 of the two scenes whose driver had not yet
settled them. The thresholds `100 x largest body floor` were 705, 420 and 592 energy units for the three scenes.
The energy left to remove, `Phi(Y) - Phi*`, was 2,660 and 861 units on the two kept states and 0.18 to 59 units on
the other 46 candidates, step 0 of the collision scene included (32 units). Both skip rules say "nothing left to
measure", but they disagree by two to three orders of magnitude on what "nothing" means: a state 0.01 cells away
from its answer passes the position rule by a factor 10 and fails the energy rule by a factor 100. On these 8k
scenes the drivers settle every body within 5 steps, and the later harvest steps carry only the small residual
motion of settled contact. All 16 skipped records kept their reference, so tier A still measured them; they appear
in the tables and in the figures as excluded.

Reference statuses of the 18 final records: 5 `converged`, 9 `stalled`, 3 `reference_b`, 1 `cycling`. Of the 9
`stalled`, 6 ended with a projected residual between 2.9e-12 and 4.9e-11, that is 3 to 5 orders of magnitude below
their tolerance (`1e-8 x |g(Y)|`, 1.7e-8 to 3.5e-6). The stall comes from the stop rule, not from the solve: the
polish round starts below the tolerance, the rule asks for 2 iterations with a stable working set, and the line
search cannot reduce a residual that already sits at round-off, so after 3 failed line searches the round reports
`stalled`. The other 3 `stalled` and the `cycling` record ended with residuals of 0.7 to 5.5, which are real
failures (scene 0 step 60, scene 2 steps 60, 150 and 299). The 3 `reference_b` records used all 30 load rounds
and cost 719 to 1,460 s each; the 8 `reference_b` candidate solves of the build cost 649 to 1,652 s each.

Two-start check: every state ended with `checked = True` (25 % subsample plus the regime-wide escalation). The
flagged fractions in the manifest are 0.83 (training), 0.67 (collision) and 0.67 (pinned), far above the 10 %
bound. Two causes. First, the check requires both solves to end with status exactly `converged`; a `stalled` first
or second solve fails it even when the two solutions lie within 4e-9 to 7e-7 cells (states 1, 2, 7 and 11, tolerance
about 1e-5 cells). Second, the fraction counts the skipped states, which carry the hard settled-contact solves. The
7 states whose two solutions really differ (3e-4 to 2.2e-2 cells: states 3, 4, 5, 13, 15, 16, 17) are all
`stalled`, `reference_b` or `cycling` with large residuals, so the disagreement is a symptom of a failed solve,
not of two minima. Among the 5 `converged` records the 4 that were checked agree (states 0, 6, 9, 14).

Drift guard before scoring: 18 states re-checked in 19 s, maximum energy difference 0.0, maximum residual
difference 7.3e-19 relative. The manifest hash check passed.

### 9.2 Tier A

Tier A ran on one GPU: 18 states, 2 passes, 0.4 to 0.8 s per state and pass, 22 s per checkpoint. The first
checkpoint ran three times for `R`.

| Quantity (pass A1, cleared history) | `v8/best_validation` (epoch 6) | `v8/epoch_0016` (epoch 16) |
|---|---|---|
| Rank | 1 | 2 |
| Eligible | yes | no |
| `S` (mean `log10 rho_8` over the 2 kept states) | -0.2406 | -0.1589 |
| `G = 10^S` | 0.575 | 0.694 |
| 95 % BCa interval (2 clusters) | [-0.321, -0.160] | [-0.213, -0.105] |
| Digits above the float32 floor | 4.64 | 4.72 |
| `S_E` (1 state; state 12 is a wall crossing) | -2.03 | -1.70 |
| Per-body median (log10) | -0.417 | -0.249 |
| Failed, excluded, wall-crossing | 0, 16, 1 | 0, 16, 1 |
| `S` over the other driver's states | -0.2406 (both kept states) | none (both kept states are its own) |
| `S` pass A2 (driver history) | -0.2407 | -0.1589 |

Paired comparison on `S`: `D = -0.082` digits in favour of `best_validation`, bootstrap interval [-0.216, 0.053]
over 2 clusters, win rate 0.5, sign test p = 1.0, marked tied. The minimum detectable difference is 0.134 digits,
above the 0.1 the design wants to resolve, as expected for 2 scenes. `R` from the three repeats is 6.3e-5 (the
three `S` values were -0.158946, -0.158920 and -0.158883), so the solver noise is two orders of magnitude below the
differences of interest.

What the two checkpoints did on the kept states after 8 queries: on state 0 (scene 0, step 0, no contact wall
active) `best_validation` reached `rho_8 = 0.478`, `r_8 = 0.009`, and `epoch_0016` reached `rho_8 = 0.785`,
`r_8 = 0.020`; on state 12 (scene 2, step 0, 2 wall-active pairs) `rho_8` was 0.691 and 0.612, `r_8` 0.084 and
0.059. The energy fraction falls by one to two orders of magnitude while the position ratio falls by less than one:
8 queries remove most of the energy but leave a position error of 50 to 80 % of the start error. Both kept states
are step-0 states, where the history tensors are empty, so pass A2 equals pass A1 on them to 4 digits. On the 16
excluded states the two passes differ by up to 0.1 in `rho_8`.

On the excluded states, whose references are often poor, the metrics show what a bad reference does: `rho_8`
above 1 (the candidate moves away from a wrong `x*`), `r_8` clipped at 10 where `Phi(Y) - Phi*` is nearly zero or
negative (state 3), and the wall-crossing flag on 13 of 16 states because `Phi(x_8) < Phi*`. The headline never
sees them, but a run with such references inside the headline would be wrong, and only the certificate reveals it.

### 9.3 Tier B

The 8k rollouts (`--quick`: 12 scenes, 300 steps of 8 queries) ran ahead of the state build on two idle GPUs
(`tier_b_driver.py`, one checkpoint per GPU) and were attached to the per-checkpoint files before `compare`
(`merge_tier_b.py`).

| Quantity | `v8/best_validation` | `v8/epoch_0016` |
|---|---|---|
| Survivors | 12 of 12 | 11 of 12: scene 9 (training) failed the penetration guard at step 284 |
| Maximum penetration over all scenes (sample radii) | 1.42 | 3.93 (scene 4) and 3.60 (scene 9), both above the guard 3.0 |
| Median step-start residual, range over scenes (N) | 90 to 1,480 | 65 to 4,420; higher on 10 of 12 scenes |
| Momentum drift (scene 0, 20 steps) | 4.6e-5 | 4.7e-5 |
| Wall time | 1,207 s (99 to 101 s per scene) | 1,121 s (88 to 93 s per scene) |

Scene 4 of `epoch_0016` survived although its maximum penetration was 3.93. `penetration_max_r` takes the
step-start metric too, and the survival check runs only on the step-end metric, so a step start can exceed the
guard without failing the scene. `eligible` then reads `penetration_max_r < reset_penetration_r` and marks the
checkpoint ineligible. The outcome is consistent (the checkpoint is ineligible either way here), but the two tests
look at different moments of the step.

### 9.4 Cost measured here

| Item | Measured |
|---|---|
| Harvest, 8k scene, 18 captures | 114 to 116 s |
| Reference, 8k, settled state that converges | 9 to 74 s |
| Reference, 8k, `reference_b` (30 load rounds) | 649 to 1,652 s |
| Reference, 8k, two-start second solve | about the first solve again; 48 min on state 5 |
| Drift guard, 18 states | 19 s (about 1 s per state, dominated by the batch rebuild) |
| Tier A, 18 states, 2 passes | 22 s per checkpoint |
| Tier B, 12 scenes of 8k, 300 steps | 1,121 to 1,207 s per checkpoint on one GPU |
| Compare, report, 3 repeats of tier A | 107 s |

The design's budget of 20 to 40 s per 8k reference holds for states that converge. It does not hold for frictional
contact states whose lagged load does not settle: those cost 11 to 28 min each and dominate the build. Each
skipped slot then pays that price up to three times (its harvest step and two spares): slot 1 of scene 0 cost 52,
1,199 and 1,462 s for a slot that was excluded in the end.

## 10. Figures

All figures were drawn by `experiments/lido/benchmark_overview_figures.py` from the files under
`generated/benchmark_overview_20261009/`. The PNG files are under `figures/` there.

### Figure 1: composition of the state set

![composition](figures/composition.png)

Panel (a) is the designed set as `bench/scene_sets.py` fixes it: 32 scenes in three size classes with 12, 12 and 8
scenes, each class split over the three regimes, and 6 harvest steps per scene, 192 scene states in total. The 8
beam states and the 16 novel-shape states of the design are not in this version of the package. Panel (b) is the
set this pilot built: 3 scenes of the 8k class, one per regime, with the harvest steps 0, 5, 20, 60, 150 and 299.
Blue marks the 2 states that passed the skip rule, orange the 16 that were skipped and stay excluded. The
manipulation clock of the pinned bodies equals the physical step on scenes 0 and 2; scene 1 has only free bodies.
Panel (c) counts the body classes over the 2 kept states, 44 bodies: these are the rows of the per-body table.

### Figure 2: reference convergence

![reference convergence](figures/reference_convergence.png)

Each panel re-solves one record with the solver's own stages and records the free-corner residual `|g|` after every
L-BFGS iteration of stage A (blue) and every Newton iteration of stage B (orange); the vertical lines mark the start
of each load round, and the dashed line is the stop rule `1e-8 |g(Y)|`. Left: state 0, 67 pairs, no wall active.
Stage A takes 113 iterations to bring the residual from 1e3 to 1e-1, then stage B needs 30 iterations over 7 load
rounds to reach 1e-7; the re-solve lands 6e-7 cells from the stored `x*`. Middle: the step-0 state of the collision
scene, 208 pairs. Stage A crawls for 570 iterations and flattens at 1e-2; stage B then drops the residual to 1e-9 in
5 iterations. Right: the step-5 state of scene 0, which the certificate calls `stalled`. Stage A reaches 1e-2 in 66
iterations and stage B falls to 1e-12, four orders of magnitude below the tolerance of 7.7e-8; the last round ends
`stalled` because the stop rule asks for two more stable iterations that a round-off residual cannot deliver. All
three re-solves lie within 7e-7 cells of the stored references.

### Figure 3: per-step accuracy of v8 against the query count

![tier A accuracy](figures/tier_a_accuracy.png)

Rows are the two checkpoints, columns the three tier A metrics at K = 1, 2, 4 and 8 queries (pass A1, cleared
history). Thin coloured lines are the 2 headline states, thin grey lines the 16 excluded states, the bold line the
geometric mean over the headline states, and the dashed line the median over all 18 states. On the headline states
both checkpoints remove 1 to 2 orders of magnitude of the energy fraction and 1 order of the residual in 8 queries,
while the position ratio only reaches 0.58 (`best_validation`) and 0.69 (`epoch_0016`): the network settles the
energy much faster than the positions. The grey lines spread from 0.2 to 6 because many excluded states have a
reference that did not converge; several `rho_K` lines sit above 1, which means the candidate moved away from a
wrong `x*`. The `r_K` lines pinned at 10 are the clip of states whose `Phi(Y) - Phi*` is nearly zero.

### Figure 4: tier B rollouts

![tier B](figures/tier_b_rollouts.png)

Panel (a) shows the deepest penetration over the 300 steps of each 8k scene in sample radii, one bar per
checkpoint, against the guard `reset_penetration_r = 3.0`. `best_validation` stays between 0.9 and 1.4 on every
scene. `epoch_0016` exceeds the guard on scene 4 (3.93, at a step start, so the scene survived) and on scene 9
(3.60, at a step end, so the scene failed at step 284). Panel (b) shows the median step-start residual; `epoch_0016`
is higher on 10 of the 12 scenes, by a factor 2 to 4 on the training and collision scenes. These two panels are why
`epoch_0016` is ineligible and ranks below `best_validation` whatever its tier A score.

### Figure 5: the bootstrap interval of the headline

![bootstrap](figures/bootstrap_interval.png)

The histogram holds the 10,000 stratified cluster-bootstrap draws of `S` for the leading checkpoint. With 2 scene
clusters in one class, the `n - 1` rule draws exactly one scene per draw, so every draw equals one of the two
per-scene means (triangles at -0.321 for scene 0 and -0.160 for scene 2), and the BCa interval [-0.321, -0.160] is
the span between them. This is the degenerate case of the method and shows its mechanism: the interval covers the
scene-to-scene variation of the score, nothing else. With the designed 32 scenes a draw takes 11, 11 and 7 scenes
and the histogram becomes a smooth distribution around `S`.

### Figure 6: the scorecard page

![scorecard](figures/scorecard.png)

A screenshot of the top of `run/index.html`, the page the `report` subcommand builds from `benchmark.json`. The
run record lists the commit, the device, the flags, the set hash, the manifest and drift-guard checks, the
reference statuses, `R`, the minimum detectable difference and the bootstrap settings. Two warnings sit above it:
the compared checkpoints have different step caps (0.0331 from the ramp formula against 0.05 from the checkpoint
key), and the headline over the other driver's states differs from `S` by more than `R` for `epoch_0016`. The
second warning is a false alarm: no kept state comes from the other driver, so the value is undefined (section
11). The headline table follows with the rows of section 7. The full page also holds the tier A table per pass, the
tier B table, the speed and beam notes, the excluded-states table, the compare matrix and the raw-file links.

## 11. Observations for a separate commit

These come from the pilot and from reading the code. None of them was changed here; each wants its own commit
with a test.

1. **A twin-check failure kills a whole build silently.** `check_twin` raises `ValueError` inside
   `_reference_worker`; the pool holds the exception until every worker is done, and no manifest is written. The
   first pass of this pilot lost 25 minutes of work on three GPUs to one candidate at 1.16e-5 relative. A candidate
   whose twin check fails should be recorded (for example as skipped with a reason) and the build should go on.
   Reproduce: `solve_reference` on `raw/scene_0000_step_021.pt` with the default settings.
2. **The twin tolerance is marginal on settled states.** The design measured 7e-7 to 2e-6 on step-0 states with
   energies of thousands of units; the settled step-21 state has energy 13.5 and measured 1.16e-5. The tolerance is
   relative to `max(|E|, loss floors)`, so a low-energy state has a smaller denominator.
3. **The energy skip rule removes almost every 8k state.** With the largest body floor, 16 of 18 slots were skipped
   while every one of them passed the position rule by a factor 4 to 100. Either the energy threshold is too
   high for settled scenes, or the position threshold is too low, or the harvest steps are too late for 8k scenes
   that settle within 5 steps. This is a design decision for Anka; the numbers are in section 9.1.
4. **`stalled` below the tolerance.** 6 of 9 `stalled` records have a projected residual 3 to 5 orders below the
   tolerance. The polish round starts below the tolerance and the stop rule still requires 2 stable iterations,
   which the line search cannot provide at round-off. A residual below the tolerance at exit should count as
   converged, or the stable-iteration rule should be waived when the round starts below the tolerance.
5. **The two-start check treats `stalled` and `converged_loose` as disagreement.** `both_converged` tests
   `status == "converged"` exactly. With point 4, states whose two solutions agree to 1e-6 cells are flagged
   multi-minimum, the regime fraction jumps above 5 %, and the escalation re-solves every unchecked state of the
   regime (75 minutes on one GPU here, 48 minutes for one `reference_b` state). The fraction also counts skipped
   states, which are the hardest solves and leave the headline anyway.
6. **`stalled` and `cycling` references stay in the headline.** `_flag_exclusion` excludes only `reference_b` and
   `multi_minimum`. Here every such state was also skipped, so nothing leaked, but a non-skipped `stalled` state
   with residual 0.7 would score with a wrong `x*` and only the certificate would show it. The page's run record
   counts them; the headline does not.
7. **The driver-split check reports `OUTSIDE R` when no other-driver state is in the headline.** `S_other_driver`
   is the class mean over an empty list, NaN, and `abs(NaN - S) <= R` is False, so `driver_split_ok` becomes False
   and the page warns. NaN is written as `null` in the JSON, so the table shows `n/a (OUTSIDE R)`. The value should
   stay None when there is no other-driver state.
8. **Tier B tests penetration at two different moments.** `penetration_max_r` includes the step-start metric, the
   survival check only the step-end metric, and `eligible` reads the maximum. A scene can survive and still make
   its checkpoint ineligible (scene 4 of `epoch_0016`, 3.93 at a step start).
9. **The `reference.py` module docstring quotes the old load tolerance (1e-10, 20 rounds).** The settings and the
   manifest hold 1e-6, 30 rounds and the 1e-4 acceptance since commit `e4ae25af2`.
10. **Cost of `reference_b` states.** Each costs 11 to 28 minutes at 8k because every load round repeats a full
    stage B, and a skipped slot pays it up to three times. A cheaper exit (fewer rounds once the load change stops
    falling, or no spare candidates once the harvest step is `reference_b`) would cut the build time by half here.
