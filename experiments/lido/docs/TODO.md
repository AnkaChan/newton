# LIDO to-do list

The one list of open technical items for the LIDO project (Anka, 2026-10-13: "maintain a unique to-do list").
Agents add items here when work is deferred and strike them out when done; the dispatcher's own operational list
is `osmo_dispatcher_todo.md`. Newest first. Format: date added, who asked, the item, what it depends on.

## Open

1. **2026-10-13, Anka: make training faster.** A training update (query, loss, backward, Adam) of the 2-layer
   network measured on one L40: 8k cells 28.7 ms with the GPU busy 66 percent and 1469 kernel launches (13 us each on
   average); 32k 74.6 ms, 84 percent; 128k 255 ms, 96 percent. So launch overhead is 34 / 16 / 4 percent at the three
   sizes (training runs at 32k). The largest kernel class is 88 unfused elementwise kernels (15 to 18 percent of the
   update). The training is not CUDA-graph capturable today: cell and pair counts change per scene and per step,
   autograd and the optimizer run eagerly, and only the attention layers are compiled (`net.compile_layers(dynamic=True)`).
   Plan, in order of gain for the work: (a) compile the whole forward and backward (encoders, heads, features, loss)
   with torch.compile, dynamic shapes, to fuse the elementwise chains; (b) pad scenes to a fixed cell count per size
   class and use the capacity pair layout so shapes are static, then capture the update (forward, backward, Adam) in
   a CUDA graph for the remaining launch overhead; (c) the Warp feature kernels of item 3 below.

2. **2026-10-13, Anka: delete the contact-cells read-out of the learned translation.** `translation_cells` "contact"
   (the v7 and v8 heads read only the embeddings of the cells holding a contact token) was an unapproved design
   mistake and must not be kept: remove the option, `global_translation.contact_cells`, the branch in
   `Step.learned_centroid_target`, the legacy fill in `rollout.load_network`, the resume guard and the explicit
   `"contact"` entries of the older configs; the head then always reads every cell (`all_cells`). After the
   removal the v7 and v8 checkpoints (the 2026-10-09 ablation, the loss ablation, `L2combo_s73-combo`) can no
   longer run their learned translation. Do it right after the loss ablation and the selective-token reference run
   have been benchmarked (the loss wave ends about 2026-10-15; the reference run when Anka stops it), so those
   results still exist; earlier if Anka says so.
3. **2026-10-13, from the profile: the translation module's host round trips** (4.4 ms per query at every size,
   `torch.unique` / `nonzero`): with `translation_cells` "all" the cell set has a static shape, so the remaining
   host synchronisations can go and the query becomes CUDA-graph capturable again. Depends on item 1 (one code path).
4. **2026-10-13, from the profile: edge and node features as Warp kernels** that write the feature tensors directly
   (11 ms per query at 128k cells, batched matrix products and concatenations over about 3.5 million edges).
5. **2026-10-13, from the profile: the broad phase of contact detection at 128k cells** (38 ms per step, mesh queries).
6. **2026-10-13, from the benchmark: replace the training-time validation metric.** The 4-scene, 128-step metric
   (mean over surviving samples) picked mid-training checkpoints that leave 30 to 45 percent of the start residual
   where the finals leave 10; the tier A residual ratio on shared states is the candidate.
7. **2026-10-13, from the benchmark: make the benchmark score robust to one flipping state.** Two fragile 32k states
   end in a NaN in some runs and not in others (cuDSS nondeterminism); a failed state is clipped to a ratio of 10
   and moves the mean score by 0.015. Options: `--repeat-first` on every job (zero code; shows the repeat spread),
   a class-wise median next to the mean, or excluding states that fail in any repeat.
8. **2026-10-13: variants of the loss that need new code and Anka's approval:** a force-residual term
   `asinh(|f_after| / f_scale)` (needs the force derivative through the network) and a loss over all K queries of a
   step backpropagated through the committed states.

9. **2026-10-14, Anka: delete the step caps.** The "global_norm" form and the "lognorm" translation mode have no
   cap; the capped forms ("squash", "unit", the "absolute" translation with `translation_cap_factor`) and the step
   cap's ramp (`max_step_size`, `step_cap_start`, `step_cap_ramp_epochs`, `step_cap_gate_on_validation`,
   `train.step_cap`, `rollout.checkpoint_step_cap`, the `step_cap` buffer) stay only until the running capped arms
   (comboall L2combo, L3combo, L2combo_nostatic, L2combo_unitdir; the loss2 wave; the reference run) are benchmarked.
   Then remove them. Depends on: the benchmark points of those arms.
10. **2026-10-14: report the rejected queries.** `Step.commit` now rejects a query whose energy is not finite for an
   object (the object keeps its previous state) and counts it in `batch.rejected`; nothing reads the count yet. Add
   it to the training report (per epoch) and to the benchmark (per state), where a rejection should show instead of
   the NaN failure it replaces. Note: the guard applies to every form, so a benchmark rerun of an old checkpoint
   can differ from its 2026-10-12 score on the rare states that produced a NaN there.

11. **2026-10-15, from the convergence study: a fair time axis.** The study's PD solves the bodies of a state one
   after another (10 to 24 small solvers, about 1 ms per body and iteration once every body keeps its compiled
   local step), and LIDO's queries run eager (7 to 9 ms per query at 4000 cells, mostly launch overhead). Batch the
   ADMM local and global steps over the bodies (one block-diagonal or batched matmul), and time LIDO with the
   compiled layers and a CUDA graph (item 1).

12. **2026-10-16, Anka: capless-local is the working choice; the final step-length decision waits until the arms
   settle.** The per-cell capless form (`cell_norm`, the code default since 2026-10-14; best checkpoint 12/12 and
   -1.128 raw at epoch 20, cooled 11/12 and -1.083) is what we use. Still open against it: the pooled global norm
   (-1.274 at epoch 40, 11/12, failures by magnification at 8 to 15 contact radii), the translation-source global
   norm (-1.336 at epoch 40 but 8/12 at epoch 20 and a rising force ratio on the beams). Needed before the decision:
   the per-cell epoch-40 cooled point, the global forms at epoch 60, and the GitHub situation resolved so the
   dispatcher can run those cooldowns. Options to decide then, not before (Anka): (a) an energy acceptance test at
   inference (a query whose energy went up is halved up to three times or rejected; no retraining; would remove the
   magnification failures), (b) one 4-GPU arm that separates the capless step from the capless translation (the
   capless arms also switched `translation_mode` to lognorm), (c) a second seed of the chosen form.

13. **2026-10-16, Anka: "the ghost global sliding has been a big problem... do they still exist in our newest best
   model?"** Yes, in all three newest checkpoints (globalnorm_trans e80 cooled, cell_norm e60 cooled, mission e40
   raw). Probe on the 4-GPU VM: in a static scene (four boxes at rest on the floor, zero velocity) the learned
   translation head shifts every resting body by 2e-4 to 5e-4 cells per query (2e-3 to 4e-3 cells per step, about
   the gravity increment g dt^2 = 4.4e-3 cells); the fusion completes the centroid to the shifted target exactly,
   the next step's inertial target carries the shift as velocity, and the bodies reach 1 to 4 m/s within 1 s. With
   the implicit-contact Newton step on the same weights the bodies stay at rest (2 to 6 mm/s). The friction law
   (Newton's smoothed Coulomb law with the held load, slip band friction_epsilon = 1 cm/s, anchor reset every step)
   can creep at most 1 cm/s under a load below the Coulomb bound, so it is not the cause. The benchmark missed it:
   the rest-bias diagnostic averages over bodies already at rest (a pushed body leaves that set), no failure
   criterion or headline metric sees translation; the one footprint is the free-fall momentum drift (0.006 to 0.1
   for the all-cells head against 5e-5 for the contact-cells head of L2combo_s73-combo). Page with the friction
   energy, gradient, formulas and the probe:
   https://ankachen.com/artifacts/lido-friction-ghost-sliding-20261016/index.html . Options for Anka, none
   implemented: (a) a sliding metric in the benchmark and the validation (mean horizontal speed of the floor bodies
   after N steps of a static scene; the head's shift over ALL floor bodies), (b) a translation read-out that is
   exactly zero for a body in equilibrium, (c) the benchmark's 12 rollout scenes with translation=implicit_contact
   to quantify the inference-time switch (it holds the static and random-box scenes but launches bodies in the
   stack scene with these weights).

## Done

- 2026-10-15 22:45: **VBD measured on its own tetrahedral potential** (Anka chose it over animation-only and
   keep-as-is): `convergence_vbd.tet_residual` sums Newton's own per-vertex tetrahedral force (stable Neo-Hookean +
   damping) and the inertia term at any positions; the curves carry `own_force_ratio` = |r(x_k)| / |r(Y)| (the
   bodies of a state in quadrature); `convergence_study.apply_own_force` replaces VBD's hex force curve and drops
   its energy curve, which is not comparable. On the beams VBD's own ratio falls from 0.35 (k = 1) to about 1e-4
   (k >= 128, its float32 floor); on the hex potential it had sat at 0.24 to 121.
- 2026-10-15 06:30: **query-slot source for the body norm** (Anka: "will it be better if it's also using query
   variables"): `global_norm_source` "query_slots", `global_norm_query_slots` k; arm `L2combo_globalnorm_query_slots`.
- 2026-10-14 22:40: **the capless forms are the defaults** (Anka: "can we make the capless the default", per-cell):
   `correction_direction` "cell_norm" and `translation_mode` "lognorm"; the 95 older configs carry "squash" and
   "absolute" explicitly, `rollout.load_network` fills them into old checkpoints, the trainer's resume guard covers
   both keys.
- 2026-10-14 22:30: **capless per-cell form** (Anka: "the local mode of cell-update should also have a capless
   version"): `correction_direction` "cell_norm", unit direction per cell and length exp(step head), start
   `cell_norm_start` 0.005 cells; arm `L2combo_cell_norm`.
- 2026-10-14 18:30: **learned slot queries in the contact encoder as two arms** (Anka: the translation module's
   learned query vectors "is a good idea", try it for contacts, "both 4 and 8"): `contact_pooling` "query_slots",
   `contact_query_slots` k; `network.query_slot_attention_pool`; arms `L2combo_contact_query_slots4` and `L2combo_contact_query_slots8`.
   Default "meanmax" unchanged. Follow-ups listed in `ablation_plan_20261009.md`.
- 2026-10-14 06:30: **the "global_norm" form replaced LeCO's** (Anka: "I do not want these hacks, output a plain
   global norm, no cap, it limits what the physics can do"). `correction_direction` "global_norm": the raw field
   normalised to RMS 1 over the body, ONE norm per body = exp(linear head on the body's mean embedding), no state,
   no cap, start `global_norm_start` 0.005 cells; `translation_mode` "lognorm": the translation read-out emits a
   direction and a log length, no cap; `Step.commit` rejects non-finite queries (item 10). The "body_rms" form, its
   five constants and the arm `L2combo_lecoscale` were deleted; arm `L2combo_globalnorm` (seed 73) replaces it, and
   `L2combo_globalnorm_trans` (`global_norm_source` "translation": the norm as a column of the translation module's
   read-out) is the "separated against combined" arm Anka asked for the same day.
- 2026-10-13 23:00: **LeCO's output form as an arm** (`correction_direction` "body_rms", arm `L2combo_lecoscale`): RMS-normalise the correction field over the body's free cells and keep one log step length per body across
   the queries of a step, changed multiplicatively by a pooled head with growth and shrink rates and clamped at the
   step cap (LeCO `core/model.py`; per-vertex scales caused "artificial strain" there). About a day of work.
   Superseded on 2026-10-14 (above).
