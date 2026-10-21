# NIO hard bounds: every clamp, cap and cut-off that can limit an unbounded physical quantity

- Purpose: Anka (2026-10-21) does not want hard bounds on physical quantities that have no natural bound. This is the inventory of every such bound in the code, with its value, what it limits, where it binds, and what the record says about it. It is an input of the refactor, like the switch inventory.
- Code: clone `learned-instrinic-solver` at bb613eab3, package `experiments/lido/`. Every `file:line` was read in this session and checked by script. Units: cells for length (h = 1), steps for time (dt = 1), sample radius r = 0.5 cell.
- Method: grep of the core modules for clamp, clip, min, max, sigmoid, tanh, cap, bound, trust and saturate, then every hit read in context. Hits that are pure numerics (a 1e-12 floor under a square root) are listed once in section 7 so that the list is complete; they are not what Anka means.
- Classes: A = output caps on the solver's own update; B = clips on the signals the network sees; C = cut-offs inside contact detection; D = bounds of the training data and the training guards; E = one-sided terms that are the physics, not a cap; F = numerical floors; G = optimisation-side limits. Section 1 is the summary.

## 1. Summary

| # | Bound | Class | Value | Limits | Binds when | Record |
|---|---|---|---|---|---|---|
| A1 | Per-cell step cap | A | 0.05 cell per iteration (`max_step_size`), ramped from 0.005 | the length of a cell's correction in the "squash" and "unit" forms | a cell needs to move more than 0.05 cell per iteration beyond the inertial guess, so more than 0.4 cell per step at 8 iterations | capacity test 2026-10-02: a larger cap made a stiff pile collapse worse; TODO 9 (Anka, 2026-10-14): delete the caps |
| A2 | Squash of the correction direction | A | norm below 1 | the 21-vector's own length in the "squash" form | always a compression; with A1 the product is at most the cap | replaced by the unit direction and by the capless forms |
| A3 | Learned translation cap | A | 4 × A1 = 0.2 cell per iteration (`translation_cap_factor`) | the free body's learned shift per iteration in the "absolute" mode | an impact must change a body's rigid motion by more than 0.2 cell per iteration | removed in the "lognorm" mode (Anka, 2026-10-14) |
| A4 | Scale range of the "scaled" mode | A | s in (0, 2) (`translation_scale_max`) | how far the head may damp or over-relax the Newton centroid step | never binds below 2 times the Newton displacement; the Newton displacement itself is clamped by A5 | "scaled" fails 7 of 12 rollouts (benchmark 2026-10-12) |
| A5 | Trust region of the Newton centroid step | A | max(1 cell, 2 × inertial displacement) per iteration (`translation_step_max`, `translation_step_factor`) | the rigid shift from one coupled Newton solve, in "implicit_contact", in "scaled" and in the C0 physical correction | the contact Newton step asks for more than 1 cell, or more than twice the body's own motion of the step | added after v5 attempt 4 (37, 405, 5600 cells over eight iterations); Anka's review 2026-10-02: a fixed bound is arbitrary, so it follows the body's motion; "it remains a clamp" |
| A6 | Bounded proposal check | A | scales 1, 1/2, 1/4, 1/8, else no change | the whole proposal of an iteration, scene-wide | the float64 objective does not decrease at any of the four scales | S0 option of 2026-10-16, off by default, no frozen result |
| A7 | Direction floors | A | eps 1e-3 on the raw norm | the output's length near zero: direction = raw / sqrt(raw squared + eps squared) | raw norm below about 1e-3: the output fades to zero instead of pointing | output note of 2026-10-17: shrinking raw is a weak route to zero |
| B1 | Node feature clip | B | ±10 body-RMS units | the normalised gradient, previous gradient and previous update of a cell | a cell's gradient exceeds 10 times the body's root-mean-square gradient; contact spikes do this | not measured |
| B2 | Token mass-ratio clip | B | log ratio in ±7 (ratio 1100) | how much heavier the partner body is | partner more than 1100 times heavier or lighter | plane and static partners carry 0 by their one-hot |
| B3 | Token radius cap | B | r_p / r at most 10 | the static disc's radius channel | a disc wider than 10 r; static faces are set to the cap on purpose | by design |
| C1 | One pair list per step | C | detection at X with margin r + |v| | which contacts can act during the whole step | a sample moves more than r + |v_at_X| within the step toward a partner it had no pair with | design (contact note); friction concerns F2, F8 |
| C2 | Nearest partners per sample | C | M_PAIR = 4 plus the plane | the number of partners a sample can touch | a sample within reach of more than 4 points, faces or bodies | `Pairs.overflow` counts it; not reported |
| C3 | Lateral rule | C | lateral offset below r (bodies, discs) | contact with a face a sample overhangs by more than its radius | a sample past an edge | by design (disc rule) |
| C4 | One-sided disc depth | C | gap at least −r for static points | contact with a disc once a sample is deeper than r behind it | tunnelling through a disc by more than r in one step | by design |
| C5 | Normal opposition | C | n_partner · n_sample below 0 | pairs whose normals do not oppose | glancing or back-facing geometry | by design |
| D1 | Scene motion | D | drift 0.1 to 0.5 m/s, landing from at most 1 m (4.4 m/s = 0.59 cell per step), pins at most 0.05 cell per step | the per-step motion the network ever sees | any faster motion at inference | plan: nothing in the scenes moves faster than 0.6 cell per step |
| D2 | Penetration guard | D | 3 r at the step end | the training states: deeper penetration replaces the scene | recovery from deep penetration is never trained | since v5 attempt 5; the benchmark's eligibility rule reuses 3 r |
| D3 | Energy blow-up guard | D | E above 1e6 × floor | the training states | diverged states are never trained | guard, never reached in attempt 5 |
| D4 | Contact stiffness range and floor | D | kappa 10 to 1000; ke at least m g / (n_face × 0.5 r) | the contact stiffness the network sees; static penetration at most 0.5 r | softer or stiffer contact at inference | kappa range set 2026-09-29; floor binds below kappa 98 for the softest heavy beam |
| D5 | Material band | D | wave speed at least 15 m/s; one scene spans at most 3 in wave speed and 10 in density | the material contrast and the impact strain of the data | a soft dense body landing fast | after v5 attempt 3 crushed soft dense bodies |
| D6 | Candidate noise | D | RMS 0.01 to 0.10 cell, half of the steps | the start states of the iterations | the solver starts farther than 0.1 cell RMS from the inertial guess | friction concerns F5: 7 to 75 friction band widths |
| E1 | One-sided penetration, approach-only damping, Coulomb friction with a 1.33e-3 cell band | E | relu(d), relu(−vn), f ≤ mu N | nothing beyond the contact law | these are the law, not a cap | Newton's law; the band is a smoothing |
| E2 | Inversion stiffening | E | lambda = 10 × max(1, lambda) at J ≤ 0 | the energy at inverted points | inverted quadrature points | since v6; no isolated result |
| F | Numerical floors | F | 1e-12 to 1e-30 under norms and logs; TIE_EPS 1e-4 in the polar frames; multigrid at 8 iterations | round-off, ties, solve accuracy | never a physical limit, except the multigrid iteration count on non-Kron grids | section 7 |
| G1 | Gradient clipping | G | parameter gradient norm 1.0 | the optimiser step | every update whose gradient norm exceeds 1 | never compared |
| G2 | Loss compression | G | asinh of energy over scale | the loss gradient of large energies | large energy ratios | soft, no hard bound |

What is already decided: A1, A2 and A3 go with TODO 9 once the capped arms are benchmarked; A4 goes with the "scaled" mode. What stays today with no decision: A5, A6, A7, B1 to B3, C1 to C5, D1 to D6.

## 2. Class A: caps on the solver's own update

A1. Per-cell step cap. `step = step_cap × sigmoid(step_head)` (`network.py:537`) in the "squash" and "unit" forms; the cap is `max_step_size` 0.05 cell (`config.py`), held in the non-persistent buffer `Net.step_cap` (`network.py:396-398`) and ramped by the trainer from 0.1 of the cap over 8 advancing epochs (`train.step_cap`, `train.py:95-100`; gate `train.py:428`). The displacement of a cell per iteration is `step × corr` (`step.py:268`) with the corrected 21-vector of norm at most 1 (A2) or exactly 1 ("unit"). So in these forms no cell moves more than 0.05 cell per iteration beyond the inertial guess Y, and no more than 0.4 cell over a step of 8 iterations. The capless forms remove it: "cell_norm" uses `exp(step_head)` (`network.py:534`), "global_norm" one `exp(log_norm)` per body (`step.py:264-265`, `network.py:525-528`). Record: the capacity experiment of 2026-10-02 on v5 attempt-5 weights (stiff goal scene, 128 steps): cap 0.033 gave 7425 inverted cells at K 8, cap 0.05 gave 13925, K 16 gave 17780, K 32 gave 26886; the collapse began at step 44 to 49 in every case (`docs/ablation_plan_20261009.md`, "Network architecture" table). Anka's TODO 9 (2026-10-14): delete the caps and their ramp when the capped arms are benchmarked.

A2. Squash. `raw / sqrt(1 + raw squared)` (`network.py:551`) bounds the 21-vector's norm below 1 while keeping a norm of its own. "unit" replaces it by `raw / sqrt(raw squared + eps squared)` (`network.py:549-550`), length 1 away from zero. A compression of the direction's own magnitude; it matters only together with A1.

A3. Learned translation cap, "absolute" mode. `t = raw / sqrt(1 + raw squared) × cap`, cap = `translation_cap_factor` × step cap = 4 × 0.05 = 0.2 cell per iteration (`step.py:441-442`); the world shift enters the fusion as the centroid target (`step.py:443-445`, `:277`). The "lognorm" mode (`step.py:434-439`) has no cap: length `exp(raw[3])`. Record: the mode changed to lognorm on 2026-10-14 (config comment, TODO "Done" list); the ghost sliding of TODO 13 exists in both modes.

A4. "scaled" mode range. `s = translation_scale_max × sigmoid(raw)` in (0, 2) (`step.py:431`), applied to the Newton displacement `dc` of A5 (`step.py:405-406, 433`). It bounds the damping and the over-relaxation of the Newton step; the step itself is already clamped by A5. Record: the arm "scaled" survives 4 of 12 rollouts in the 2026-10-12 benchmark.

A5. Trust region of the Newton centroid step. In `_newton_centroid_target` (`step.py:499-508`): the shift `dc_t = c_t − c_x` is rescaled to the bound when its norm exceeds `max(translation_step_max, translation_step_factor × |cdot_n + g|)`, that is max(1 cell, 2 × the body's inertial displacement of the step), per body and per iteration; 0 switches it off (`step.py:183-186`). It applies to "implicit_contact" (`step.py:275`), to the `dc` of the "scaled" mode (`step.py:405-406`), and to the C0 physical correction (`step.py:287-293`), not to the "absolute" or "lognorm" head. Record: v5 attempt 4 without it: a light body squeezed between heavier ones (41 body pairs, |F_con| / M_tot of 200 cells per step squared) received a 10-cell centroid step that the next iterations amplified to 37, 405, 5600, 1e5 ... 1e9 cells (`step.py:200-205` comment; spec section 11 "fourth attempt"). Anka's review of 2026-10-02 (spec `docs/superpowers/specs/2026-09-30-lido-rewrite-design.md:1898-1904`): a fixed 1-cell bound is arbitrary at other resolutions or time steps, so the bound follows the body's own motion; "the correction an impact needs is never more than the inertial displacement"; "it remains a clamp: identity below the bound, rescaled to the bound above it". Nothing in the v5 scenes moves faster than 0.6 cell per step, so it binds only on blow-ups there; at a higher speed or a coarser grid the 2 × rule is the binding one.

A6. Bounded proposal check (S0, inference only, off by default). `check_proposal` tries the scales `_SCALES = (1.0, 0.5, 0.25, 0.125)` (`proposal_check.py:39, 186`); a trial must keep pins, be finite, keep positive cell determinants and reduce one float64 objective; a failed search preserves the state and reports nonconvergence (`docs/rest_contact_s0_status_20261016.md`). Wired at `step.py:309-326`; it needs `torch.no_grad()` (`step.py:241-242`). It can only shrink or refuse a proposal, never enlarge it. No frozen result exists.

A7. Direction floors. `UNIT_DIRECTION_EPS`, `GLOBAL_NORM_EPS`, `LOGNORM_DIRECTION_EPS`, all 1e-3 (`network.py:39, 43`; `step.py:54`), make the direction `raw / sqrt(raw squared + eps squared)` vanish when the raw norm is far below 1e-3 and keep the zero start defined. The output note of 2026-10-17 (`docs/rest_contact_output_parameterization_20261017.md`, "What the source enforces") shows the sensitivity of the normalised amplitude to the raw norm q is eps squared / (q squared + eps squared), so shrinking q is a weak route to an exact zero while the length head is finite. This is a floor on the smallest output, not a cap on the largest; it is listed because it shapes the rest behaviour.

## 3. Class B: clips on what the network sees

B1. Node feature clip. Three of the nine feature blocks are clipped to ±`CLIP` = 10 after division by the body's root-mean-square: the projected gradient `g_m / rms`, the previous gradient `hist_grad / rms`, the previous update `hist_update / rms_u` (`features.py:20, 84-86`; `seg_rms` `features.py:28-40`, floor 1e-12). The other blocks (modes, m_Y − m_c, m_c − m_prev, flags, log rms) are not clipped. What it does: a cell whose gradient is more than 10 times the body's RMS gradient looks the same as one at 10 times. A contact spike on a few cells of a large body is exactly that case: the body RMS is dominated by the many quiet cells. The magnitude survives only in the body-level `log(rms)` channel, not per cell. Not measured in any document read; a probe is in section 8.

B2. Token mass ratio. `log(M_partner / M_owner)` clipped to ±7 (`contact.py:72, 863`): a partner more than about 1100 times heavier or lighter reads as 1100. Plane and static partners carry 0 and are identified by their kind one-hot.

B3. Token radius. `r_p / r` capped at 10 (`contact.py:73, 873`); static faces are given `STATIC_RADIUS` = 10 r so that they sit exactly at the cap (`contact.py:79`, docstring `:44-46`). A static disc wider than 10 r is read as 10 r.

Not clipped: gap / r, approach rate, log1p(kappa), beta, mu_f, the partner velocity (`contact.py:866-880`); the translation head's kinematic inputs (`step.py:82-125`) use `log1p` and `log` without clips.

## 4. Class C: cut-offs inside contact detection

C1. One pair list per step, detected at X with a velocity margin. `detect(batch, X, V)` runs once in `prepare` (`step.py:595`); a static partner is kept when its surface distance minus r is below `margin = r + |v_s|`, a body partner when below `r + |v_s − v_f|` with the relative speed to the partner face (`contact.py:271-284` docstring; `static_candidates` reach `2 r + |v_s|` `contact.py:439`; `body_candidates` reach `2 r + |v_s| + max |v|` `contact.py:372-373`). The list is frozen for all iterations of the step (`contact.py:14-15`). So a contact that appears only because a sample moves farther than `r + |v at X|` within the step, in a direction its velocity at X did not predict, acts only from the next step on; the energy sees nothing in between. In the training data the per-step motion is below 0.6 cell (D1), so the margin covers it; at a higher speed the margin grows with |v| but still not with an in-step acceleration. The friction concerns list carries the related items F2 (the token is blind to the partner's in-step motion) and F8 (no anchor memory across steps).

C2. Nearest partners per sample. `k = min(M_PAIR, Npts + [F > 0] + O − 1)` with `M_PAIR = 4` (`contact.py:69, 535`); the k nearest by surface distance are kept, the plane always has its own slot (`contact.py:470-472, 538-543`). `overflow` records when more candidates passed the keep rule than slots (`contact.py:540`, `Pairs.overflow`); nothing reads it in training or in the benchmark. A sample in a corner between several bodies and faces, or near many static points, loses the farther ones.

C3. Lateral rule. A body face or a disc counts only when the closest point's lateral offset from the sample's normal line is below r (bodies: `contact.py:361-363` docstring; discs: `contact.py:278`). A sample that overhangs an edge by more than its radius does not touch the face below it.

C4. One-sided disc. A static point also needs `gap >= −r` (`contact.py:278`): a sample deeper than r behind a disc loses the pair. The plane has no depth limit; a body partner uses the signed distance of the sign-parity query, so a sample inside a body keeps its pair at any depth (`contact.py:279-281`).

C5. Normal opposition. A partner is kept only when its normal opposes the sample's face normal (`n_q · n_s < 0`, `contact.py:276`); static faces flip their normal to the sample's side first (`contact.py:37-41`).

These five are not caps on a force or a displacement; they bound which contacts exist at all during a step. They are listed because the collision refactor replaces this part and Anka asked for every bound that a physical quantity can run into.

## 5. Class D: bounds of the training data and the training guards

The network learns only inside these. At inference nothing enforces them, so they are the edge of the trained regime.

D1. Motion. Scene drift 0.1 to 0.5 m/s (`drift_speed_range`); bodies placed at most 1 m above the ground (`placement_height`), so a landing speed of at most 4.4 m/s = 0.59 cell per step at h = 0.025 m and dt = 1/300 s; prescribed pins move at most `MAX_SPEED` = 0.05 cell per step (`pinning.py:45`). The plan's own statement: nothing physical in the scenes moves faster than 0.6 cell per step (`docs/ablation_plan_20261009.md`, `translation_step_max` row). The detection margin C1 and the trust region A5 were sized against this.

D2. Penetration guard. A scene whose deepest penetration over the step's pairs exceeds `reset_penetration_r` = 3 r is failed and replaced (`runner._guard`, `runner.py:620-636`; `validation.py:347`). So the network never trains on recovering from a penetration deeper than 1.5 cells. The benchmark's eligibility rule uses the same 3 r (`docs/ablation_results_20261010.md`, "How to read").

D3. Energy guard. A body with E above `blowup_energy_factor` = 1e6 times its loss floor fails the scene (`runner.py:627`). `Step.commit` separately rejects a non-finite iteration and keeps the previous state (`step.py:540-547`), in training and at inference.

D4. Contact stiffness. kappa = ke / (E h) drawn log-uniform in (10, 1000) (`scenes_v5.py:914`); ke is floored at m g / (n_face × 0.5 r) so that a resting body penetrates at most 0.5 r (`contact_stiffness_floor`, `scenes.py:35-39`; `contact_static_penetration_max`). Record: with kappa in (0.5, 10) the softest heavy beams sank a metre; the floor binds below kappa 98 for the E 1e3, rho 1e4 beam (plan, "Contact" table).

D5. Material band. Elastic wave speed at least 15 m/s; one scene spans at most a factor 3 in wave speed and 10 in density (`scenes_v5.py:802-823`). Record: without it attempt 3 crushed soft dense bodies (plan, "Scene curriculum" table).

D6. Candidate noise. Half of the steps start from Y plus a field of RMS 0.01 to 0.10 cell (`step.py:571-592`). The solver never trains from a start farther than that from the inertial guess. The friction band (1.33e-3 cell) is 7 to 75 times smaller than this noise (friction concerns F5).

## 6. Class E: one-sided terms that are the physics

Listed so that the grep is complete; none is a cap on an unbounded quantity.

- Normal energy ke/2 relu(d) squared, damping kd/2 relu(−vn) squared only while penetrating, friction mu f_n f0(|u|) with the held load f_n = ke relu(d) and the smooth band eps (`contact.py:689-709`; Warp `contact_kernel.py:176-206`). The friction force saturates at mu f_n: Coulomb's bound, the law itself. The band `friction_epsilon` dt / h = 1.33e-3 cell is a smoothing width, not a cap (friction concerns F6 question its size).
- Inversion stiffening: lambda = `INVERSION_LAMBDA_FACTOR` × max(1, lambda) at quadrature points with J ≤ 0 (`physics.py:75`; `energy_kernel.py:86`). A floor on a material parameter at inverted points, on since v6, no isolated result.

## 7. Class F: numerical floors

`clamp_min(1e-12)` under RMS and norms (`features.py:40`, `contact.py:93`, `network.py:102`, `step.py:101`); `1e-24` under the slip norm with zero gradient below it (`contact.py:706, 761`; `contact_kernel.py:194, 203`); `1e-30` under the trust-region norm and in the mass weights (`step.py:508`, `fusion.py:669`); `1e-300` in the noise RMS (`augment.py:100, 196`); `TIE_EPS` 1e-4 and the 6-step polar iteration in the frames (`frames.py:17-19, 91-92`); the masked attention score −1e30 (`global_translation.py:79`); the multigrid solver's fixed 8 iterations (`multigrid.py:199`), which bounds the accuracy of the fusion solve on grids that are neither Kron nor cuDSS (the spec chose 8 after 6 left two orders of magnitude of residual). None of these limits a physical quantity.

## 8. What binds today, and the measurements to run

Known to bind, from the record:

- A1 bound in every capped arm by construction (the cap is reached by the sigmoid); the capacity experiment shows that loosening it did not help the stiff pile. The capless default removed it rather than resolving it.
- A5 bound on the blow-up steps of v5 attempt 4 and is the reason those runs survive; nothing records how often it binds in normal steps.
- C1 and D1 together define the regime: all training motion is below the margin.
- D2 removed 1 then 5 failed scenes per epoch in v5 attempt 3 and the training penetration stayed below 3 r afterwards; the benchmark still sees peak penetrations of 4 to 15 r in several arms (status log entries of 2026-10-16), so inference runs outside what training ever contained.

Not measured anywhere I read, and cheap to measure on the 192 shared benchmark states with a probe that loads a state and evaluates one iteration:

1. B1: fraction of cells and of contact cells whose clipped feature blocks sit at ±10, per state class; the same for the previous-gradient and previous-update blocks.
2. A5: the fraction of iterations in which the trust region rescales the Newton shift, and the ratio asked / allowed, with "implicit_contact" on the current best weights, on the 12 rollout scenes.
3. C2: the share of samples with `Pairs.overflow` set, per scene class (it is computed already and never read).
4. C1: the number of pairs that a detection at the step's end would have added, against the list detected at X, on the same rollouts (a direct count of the contacts the frozen list misses).
5. B2, B3: the share of body pairs at the mass-ratio clip and of discs at the radius cap in the training scenes (expected near zero; one pass over a scene set settles it).

## 9. Sources

`experiments/lido/network.py`, `step.py`, `features.py`, `contact.py`, `contact_kernel.py`, `physics.py`, `energy_kernel.py`, `fusion.py`, `frames.py`, `augment.py`, `global_translation.py`, `proposal_check.py`, `runner.py`, `validation.py`, `scenes.py`, `scenes_v5.py`, `pinning.py`, `multigrid.py`, `train.py`, `config.py` at bb613eab3; `docs/ablation_plan_20261009.md` ("Options tested" tables); `docs/ablation_results_20261010.md`; `docs/TODO.md` items 9, 12, 13; `docs/rest_contact_s0_status_20261016.md`; `docs/rest_contact_output_parameterization_20261017.md`; `docs/superpowers/specs/2026-09-30-lido-rewrite-design.md:1898-1904`; `docs/osmo_dispatcher_status.md` (2026-10-16 entries); the friction concerns list `nio-correctness-review/fable/friction_concerns.md` (F2, F5, F6, F8).
