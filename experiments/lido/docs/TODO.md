# LIDO to-do list

The one list of open technical items for the LIDO project (Anka, 2026-10-13: "maintain a unique to-do list").
Agents add items here when work is deferred and strike them out when done; the dispatcher's own operational list
is `osmo_dispatcher_todo.md`. Newest first. Format: date added, who asked, the item, what it depends on.

## Open

0. **2026-10-13, Anka: LeCO's output form as an arm**, once `L2combo_unitdir` (unit direction per cell) has shown its
   effect: RMS-normalise the correction field over the body's free cells and keep one log step length per body across
   the queries of a step, changed multiplicatively by a pooled head with growth and shrink rates and clamped at the
   step cap (LeCO `core/model.py`; per-vertex scales caused "artificial strain" there). About a day of work.

1. **2026-10-13, Anka: delete the contact-cells read-out of the learned translation.** `translation_cells` "contact"
   (the v7 and v8 heads read only the embeddings of the cells holding a contact token) was an unapproved design
   mistake and must not be kept: remove the option, `global_translation.contact_cells`, the branch in
   `Step.learned_centroid_target`, the legacy fill in `rollout.load_network`, the resume guard and the explicit
   `"contact"` entries of the older configs; the head then always reads every cell (`all_cells`). After the
   removal the v7 and v8 checkpoints (the 2026-10-09 ablation, the loss ablation, `L2combo_s73-combo`) can no
   longer run their learned translation. Do it right after the loss ablation and the selective-token reference run
   have been benchmarked (the loss wave ends about 2026-10-15; the reference run when Anka stops it), so those
   results still exist; earlier if Anka says so.
2. **2026-10-13, from the profile: the translation module's host round trips** (4.4 ms per query at every size,
   `torch.unique` / `nonzero`): with `translation_cells` "all" the cell set has a static shape, so the remaining
   host synchronisations can go and the query becomes CUDA-graph capturable again. Depends on item 1 (one code path).
3. **2026-10-13, from the profile: edge and node features as Warp kernels** that write the feature tensors directly
   (11 ms per query at 128k cells, batched matrix products and concatenations over about 3.5 million edges).
4. **2026-10-13, from the profile: the broad phase of contact detection at 128k cells** (38 ms per step, mesh queries).
5. **2026-10-13, from the benchmark: replace the training-time validation metric.** The 4-scene, 128-step metric
   (mean over surviving samples) picked mid-training checkpoints that leave 30 to 45 percent of the start residual
   where the finals leave 10; the tier A residual ratio on shared states is the candidate.
6. **2026-10-13, from the benchmark: make the benchmark score robust to one flipping state.** Two fragile 32k states
   end in a NaN in some runs and not in others (cuDSS nondeterminism); a failed state is clipped to a ratio of 10
   and moves the mean score by 0.015. Options: `--repeat-first` on every job (zero code; shows the repeat spread),
   a class-wise median next to the mean, or excluding states that fail in any repeat.
7. **2026-10-13: variants of the loss that need new code and Anka's approval:** a force-residual term
   `asinh(|f_after| / f_scale)` (needs the force derivative through the network) and a loss over all K queries of a
   step backpropagated through the committed states.

## Done

(none yet)
