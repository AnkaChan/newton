# LIDO ablation results

Rebuilt 2026-10-12 15:26 UTC by `experiments/lido/ablation_results_page.py` from the run records on the report branches (plan:
`ablation_plan_20261009.md`; live view: https://ankachen.com/artifacts/lido-ablation-20261009/index.html). The
benchmark results come later and are the final judgement.

## How to read the numbers

- **Metric.** The full-horizon validation metric: the mean force residual of the hex potential, in newtons, over
  the held-out validation scenes after a 128-step rollout with 8 network queries per step. Lower is better.
- **Median of the last 5 epochs.** Single epochs swing by factors of 2 to 10, so the median over the last five
  eligible epochs is the robust end value. The min of the last five shows the lucky end.
- **Eligible.** A validation epoch counts only when its rollouts pass the guards (penetration, finite state).
- **Rollouts survived.** The share of validation rollouts, over all epochs, that reached step 128 without a
  failure. The metric averages only the survivors, so a low metric with a low survival share is not a good result.
- **GPUs.** One epoch is 96 scenes. A run on 4 GPUs makes about 9,000 updates per epoch, on 8 GPUs 4,500, on 2
  GPUs 14,000, on 1 GPU 37,000. Compare arms with the same GPU count.
- **Regime.** 32k-cell scenes, 96 scenes per epoch, warm-up up to 300 steps, cosine learning rate 1.4e-4 to 1e-6,
  seed 73. Wave 1 ran 20 epochs; wave 2 repeats every arm with 60 epochs, 4 GPUs each (8 for the two 125-cell arms).

## Wave 1: 16 arms, 20 epochs, complete

| Arm | GPUs | Epochs | Median of last 5 [N] | Min of last 5 [N] | Best eligible [N] at epoch | Rollouts survived | Training loss, last 5 |
|---|---|---|---|---|---|---|---|
| `L2ring1`: 2 layers, 27-cell window | 4 | 20/20 | 137 | 98 | 77 at 10 | 100% | 0.422 |
| `L2face`: 2 layers, 7-cell window | 2 | 20/20 | 151 | 146 | 58 at 7 | 100% | 0.391 |
| `contact_add`: collision vector added, not appended | 4 | 20/20 | 164 | 158 | 90 at 4 | 98% | 0.407 |
| `heads12`: 12 attention heads of 16 | 4 | 20/20 | 166 | 125 | 104 at 7 | 100% | 0.408 |
| `L3ring1`: 3 layers, 27-cell window | 8 | 20/20 | 168 | 123 | 77 at 8 | 99% | 0.430 |
| `base`: the v8 network: 6 attention heads of 32, 1 layer, 27-cell window, learned translation module | 4 | 20/20 | 172 | 156 | 92 at 12 | 100% | 0.408 |
| `L3face`: 3 layers, 7-cell window | 4 | 20/20 | 175 | 145 | 97 at 10 | 100% | 0.433 |
| `nopenalty`: energy-increase penalty off | 4 | 20/20 | 187 | 73 | 73 at 19 | 99% | 0.381 |
| `L2ring2`: 2 layers, 125-cell window | 8 | 20/20 | 190 | 106 | 55 at 7 | 99% | 0.447 |
| `L1face`: 7-cell window | 2 | 20/20 | 193 | 168 | 118 at 10 | 100% | 0.394 |
| `edge48`: edge code width 48 | 2 | 17/20 | 193 | 140 | 101 at 12 | 100% | 0.400 |
| `w128`: width 128, 4 heads | 4 | 20/20 | 201 | 121 | 121 at 20 | 96% | 0.431 |
| `w256`: width 256, 8 heads | 8 | 20/20 | 211 | 150 | 80 at 6 | 96% | 0.450 |
| `L1ring2`: 125-cell window | 8 | 20/20 | 304 | 105 | 85 at 7 | 98% | 0.439 |
| `scaled`: translation module in the scaled mode | 4 | 20/20 | 824 | 824 | 129 at 2 | 94% | 0.484 |
| `no_head`: no learned translation module (Newton step) | 4 | 20/20 | - | - | 183 at 2 | 56% | 0.410 |

`edge48` crashed at epoch 18 (GPU memory, see the incidents) and finished as a resumed job; its row is the resumed
record. `no_head` has no median: fewer than half of its validation rollouts survive, so none of its epochs is eligible.

### The same arms with more updates

Four arms trained their first 10 to 12 epochs on one GPU and were then migrated to the cluster, about 440,000
updates instead of 180,000:

| Arm | GPUs | Epochs | Median of last 5 [N] | Min of last 5 [N] | Best eligible [N] at epoch | Rollouts survived | Training loss, last 5 |
|---|---|---|---|---|---|---|---|
| `base-migrated` | 1 then 4 | 20/20 | 129 | 87 | 76 at 4 | 100% | 0.354 |
| `L1face-migrated` | 1 then 4 | 20/20 | 129 | 112 | 75 at 5 | 98% | 0.351 |
| `L2ring1-migrated` | 1 then 4 | 20/20 | 153 | 109 | 105 at 12 | 100% | 0.336 |
| `edge48-migrated` | 1 then 4 | 20/20 | 171 | 132 | 101 at 12 | 100% | 0.405 |
| `no_head-migrated` | 1 then 4 | 20/20 | - | - | 89 at 2 | 59% | 0.395 |

Two arms trained the full 20 epochs on one GPU, about 740,000 updates:

| Arm | GPUs | Epochs | Median of last 5 [N] | Min of last 5 [N] | Best eligible [N] at epoch | Rollouts survived | Training loss, last 5 |
|---|---|---|---|---|---|---|---|
| `heads12 (1 GPU)` | 1 | 20/20 | 166 | 124 | 114 at 4 | 100% | 0.369 |
| `scaled (1 GPU)` | 1 | 20/20 | 1390 | 364 | 146 at 2 | 94% | 0.481 |

## Wave 2: the same arms with 60 epochs (16 of 16 complete)

| Arm | GPUs | Epochs | Median of last 5 [N] | Min of last 5 [N] | Best eligible [N] at epoch | Rollouts survived | Training loss, last 5 |
|---|---|---|---|---|---|---|---|
| `L2ring1` | 4 | 60/60 | 100 | 95 | 89 at 45 | 100% | 0.384 |
| `L3ring1` | 4 | 60/60 | 110 | 65 | 65 at 59 | 100% | 0.371 |
| `contact_add` | 4 | 60/60 | 116 | 92 | 89 at 53 | 100% | 0.393 |
| `L3face` | 4 | 60/60 | 134 | 116 | 83 at 49 | 100% | 0.383 |
| `edge48` | 4 | 60/60 | 134 | 101 | 59 at 16 | 100% | 0.392 |
| `base` | 4 | 60/60 | 139 | 130 | 83 at 4 | 99% | 0.388 |
| `w256` | 4 | 60/60 | 149 | 134 | 96 at 50 | 98% | 0.391 |
| `L2ring2` | 8 | 60/60 | 172 | 141 | 69 at 23 | 98% | 0.375 |
| `L2face` | 4 | 60/60 | 172 | 145 | 98 at 37 | 100% | 0.393 |
| `w128` | 4 | 60/60 | 173 | 157 | 85 at 10 | 98% | 0.387 |
| `L1ring2` | 8 | 60/60 | 181 | 155 | 104 at 24 | 98% | 0.365 |
| `L1face` | 4 | 60/60 | 196 | 154 | 116 at 16 | 99% | 0.394 |
| `heads12` | 4 | 60/60 | 199 | 190 | 94 at 13 | 99% | 0.387 |
| `nopenalty` | 4 | 60/60 | 204 | 140 | 103 at 49 | 100% | 0.379 |
| `scaled` | 4 | 60/60 | 290 | 276 | 105 at 2 | 99% | 0.447 |
| `no_translation` | 4 | 60/60 | - | - | 234 at 2 | 53% | 0.386 |

## What the two waves say

1. **The learned translation module stays, in its absolute mode.** Without it (`no_head` / `no_translation`) about
   half of the validation rollouts fail in both waves; its low metric values are averages over the easy survivors
   and do not count. In the scaled mode (`scaled`) the residual is about 2 times worse at 60 epochs and 5 times
   worse at 20, and it swings. This is the one firm architectural result.
2. **Depth at the 27-cell window is the one change that may help; everything else is noise.** At 60 epochs the
   two deeper arms with the 27-cell window end lowest: `L2ring1` 100 N and `L3ring1` 110 N against 139 N for base,
   20 to 28 % better, and `L2ring1` was also 20 % better at 20 epochs. Two layers at the 7-cell window (`L2face`)
   did not hold: better at 20 epochs, worse at 60. `contact_add` ends at 116 N after being equal to base at 20
   epochs. The order of the other arms changes between the waves and from epoch to epoch, so a gap below about
   30 % is at the edge of what this metric resolves. The negative results stand: the 125-cell window, width 128 or
   256, 12 attention heads, edge width 48, the energy penalty, and adding the collision vector make no measurable
   difference, and the 125-cell window and width 256 cost 2 to 7 times more for nothing. A second layer at the
   27-cell window costs 1.9 times a base update.
3. **More training helps every arm.** The 60-epoch runs end 20 to 40 % below their 20-epoch twins (base 139
   against 172 N), and the swing between epochs shrinks. The budget matters more than any architecture choice
   tested here.

The validation set is 4 scenes with 128-step rollouts and cannot resolve differences below about 30 %. The
benchmark scores about 200 states against converged references with confidence intervals and resolves about 0.1
digits; it decides whether `L2ring1`, `L3ring1` or `contact_add` is really better than base. Its two
open decisions: the energy skip rule of the state set, and the five code fixes of `benchmark_overview_20261009.md`,
section 11.

## The benchmark of 2026-10-12: the 60-epoch final and best networks on shared states

Anka's reference-free design (`notes/benchmark_ideas.md`, implemented 2026-10-12): no exact answer. The measures are
the free-corner force residual in newtons after K queries on 192 shared states (32 scenes plus 11 replacements,
72 at 8k cells, 72 at 32k, 48 at 128k; the states are the step starts at steps 0, 5, 20, 60, 150 and 299 of the two
v8 driver networks' rollouts), the energy removed by the K queries as a fraction of the start energy, and 300-step
rollouts of the 8k scenes with the failure criteria magnification (edge ratio above 10), residual (above 1e6 N)
and NaN; penetration is reported, not a failure (Anka, 2026-10-13). `S` is the class mean of log10(residual after
8 queries / start residual): -1.0 means 10 percent of the start residual is left. Page:
https://ankachen.com/artifacts/lido-benchmark-20261012/index.html (tier A and tier B tables, separate rankings).
Scored on the development VM (4 GPUs) and, for the first eight finals and the best networks, on OSMO
(`osmo/README.md` section 10); the two agree to 0.03 in S.

| Arm | Final: S | Final: residual after 8 queries (N) | Final: energy removed | Best-validation: S | Best from epoch |
|---|---|---|---|---|---|
| L3ring1 | -1.080 | 125 | 0.452 | -1.100 | 59 |
| L2ring2 | -1.077 | 152 | 0.454 | -0.817 | 27 |
| L2ring1 | -1.038 | 145 | 0.451 | -0.971 | 45 |
| scaled | -1.032 | 142 | 0.452 | -0.080 | 34 |
| L3face | -1.018 | 123 | 0.449 | -1.013 | 49 |
| contact_add | -1.016 | 156 | 0.449 | -1.008 | 53 |
| L1ring2 | -1.013 | 150 | 0.449 | -0.816 | 37 |
| w128 | -1.008 | 157 | 0.448 | -0.865 | 29 |
| base | -1.001 | 153 | 0.445 | -0.348 | 29 |
| heads12 | -0.993 | 159 | 0.446 | -0.468 | 29 |
| edge48 | -0.986 | 178 | 0.448 | -0.772 | 30 |
| nopenalty | -0.982 | 177 | 0.449 | -0.914 | 49 |
| L1face | -0.956 | 192 | 0.446 | -0.797 | 30 |
| L2face | -0.897 | 230 | 0.438 | -0.826 | 37 |
| w256 | -0.870 | 272 | 0.437 | -0.881 | 50 |
| no_translation | -0.847 | 885 | -2.142 | 0.042 | 39 |

**What it says.**

- **The final networks, not the best-validation ones.** The best-validation checkpoints taken at epochs 27 to 39
  leave 30 to 45 percent of the start residual, the finals 10 percent. The 4-scene, 128-step validation metric
  (mean over the surviving samples) picked mid-training checkpoints on a lucky draw. Only L3ring1's best (epoch 59)
  is slightly better than its final. Use final checkpoints; the tier A residual ratio is the candidate for a new
  validation metric.
- **Depth helps, monotonically.** Residual left after 1, 2, 4, 8 queries: base 26.8, 16.8, 11.7, 10.0 percent;
  L2ring1 23.1, 14.9, 10.4, 9.2; L3ring1 23.6, 14.6, 10.5, 8.3. A 2- or 3-layer network reaches base's 8-query
  residual with 4 queries, and a query's cost is mostly the physics (energy, gradient, fusion solve), so fewer queries
  with more layers is cheaper at inference. Training cost per epoch (wave 2): base 2003 s on 4 GPUs, L2ring1 2487 s
  on 4 GPUs, L3ring1 2949 s on 8 GPUs (about 2.9 times base in GPU time). Two layers are the best value, three the
  best accuracy.
- **ring2 equals 3-layer ring1 at twice the GPUs; face windows are worse at every depth.**
- **w256 is clearly worse** (27 percent left) at this training budget; w128 equals base; heads12 and edge48 equal
  base; contact "add" equals "concat"; the penalty weight 0 (nopenalty) equals base within the noise.
- **The translation module stays, absolute.** no_translation leaves 885 N and its energy rises by 2.1 times the
  start energy over 8 queries; scaled is fine per step but fails 7 of 12 rollouts.
- **The energy removed by 8 queries is 45 percent for every arm**: this measure does not separate the arms.
- **Rollouts (8k scenes, 300 steps, penetration reported, not a failure).** The failures left are explosions:
  19 magnification (edge ratio above 10), 7 NaN, 4 residual above 1e6 N, concentrated on scenes 0, 1, 7, 9 and 10
  after step 130. Survival is noisy: the same network differs by up to 2 scenes of 12 between machines, and
  when the penetration stop was removed, scenes that used to stop at 4 to 7 r went on and some exploded later.
  Step-end penetration above 3 r is rare (at most 1 percent of the steps for the normal arms).

| Arm | Survived of 12 | Failures (scene: kind at step) | Median of the per-scene residual medians (N) | Largest step-end penetration (r) |
|---|---|---|---|---|
| w128 | 12 | none | 1127 | 1.9 |
| L2face | 12 | none | 1138 | 1.5 |
| w256 | 12 | none | 1144 | 0.9 |
| L2ring1 | 12 | none | 1244 | 0.7 |
| nopenalty | 12 | none | 1444 | 1.7 |
| heads12 | 12 | none | 1762 | 1.8 |
| L1ring2 | 11 | 9: magnification at 165 | 1305 | 1.6 |
| base | 11 | 9: nonfinite at 183 | 1395 | 2.6 |
| L3face | 11 | 9: magnification at 205 | 1398 | 3.3 |
| L2ring2 | 11 | 9: magnification at 262 | 1463 | 1.2 |
| edge48 | 11 | 0: magnification at 214 | 1562 | 3.9 |
| contact_add | 10 | 7: magnification at 179; 9: magnification at 253 | 1427 | 4.3 |
| L3ring1 | 9 | 0: magnification at 127; 6: magnification at 173; 10: magnification at 155 | 1894 | 3.8 |
| L1face | 8 | 0: magnification at 195; 1: magnification at 168; 7: residual at 193; 9: magnification at 218 | 1425 | 4.2 |
| no_translation | 4 | 0: magnification at 133; 1: nonfinite at 55; 3: residual at 95; 4: nonfinite at 99; 6: nonfinite at 141; 7: residual at 191; 9: nonfinite at 76; 10: nonfinite at 84 | 926 | 9.1 |
| scaled | 4 | 0: magnification at 231; 1: magnification at 230; 3: magnification at 172; 4: magnification at 224; 6: nonfinite at 174; 7: residual at 197; 9: magnification at 167; 10: magnification at 190 | 4886 | 6.3 |

The decisions taken from this benchmark: the combination runs (`docs/ablation_plan_20261009.md`, section
"Combination runs": 2 and 3 layers, ring1, contact add, local gradient, static scenes, open-ended training with
cooldown copies and a benchmark every 20 epochs) and the loss ablation (30 jobs, 3 seeds per arm).

## Where the inference time goes (profile of 2026-10-13, dedicated L40, eager network)

`experiments/lido/profile_step.py` times every stage of a query and of the step with device synchronisations
(`generated/benchmark_20261012/profile/`, pseudo-code with shares in `pseudo_code.txt`; page
https://ankachen.com/artifacts/lido-inference-profile-20261013/index.html). One scene per size
class, 3 steps of 8 queries. Milliseconds per query unless stated:

| Cells | Network | Query total (ms) | Attention layers | Features | Translation module | Fusion solve | Physics kernels | Step total (ms, 8 queries + advance) | Advance (contact detection, prepare) |
|---|---|---|---|---|---|---|---|---|---|
| 8k | base (1 layer) | 22.4 | 2.0 | 6.5 | 8.8 | 0.9 | 0.60 | 182 | 15.2 |
| 8k | L2ring1 (2 layers) | 23.7 | 4.0 | 6.5 | 8.6 | 0.9 | 0.43 | 185 | 15.4 |
| 8k | L3ring1 (3 layers) | 25.3 | 6.0 | 6.3 | 8.4 | 0.8 | 0.43 | 191 | 15.0 |
| 32k | base (1 layer) | 29.1 | 8.4 | 6.6 | 8.9 | 0.9 | 0.49 | 214 | 17.4 |
| 32k | L2ring1 (2 layers) | 37.2 | 16.7 | 6.5 | 8.7 | 0.9 | 0.45 | 286 | 17.3 |
| 32k | L3ring1 (3 layers) | 46.6 | 25.2 | 6.7 | 9.2 | 0.9 | 0.48 | 349 | 17.3 |
| 128k | base (1 layer) | 65.1 | 34.9 | 11.9 | 9.2 | 1.3 | 0.59 | 547 | 46.6 |
| 128k | L2ring1 (2 layers) | 100.2 | 69.8 | 11.9 | 9.2 | 1.3 | 0.60 | 829 | 46.6 |
| 128k | L3ring1 (3 layers) | 135.5 | 104.7 | 11.9 | 9.5 | 1.3 | 0.62 | 1113 | 46.6 |

- **The attention layer is the per-cell cost.** One layer costs 2.0 ms at 8k cells, 8.4 ms at 32k and 34.9 ms at
  128k, the same for every network, so the 3-layer network's query is 2.1 times base's at 128k (135 vs 65 ms).
  At 8k the layers are small against the fixed costs and the three networks take the same time per step.
- **The physics is cheap.** The three energy kernels (elastic plus damping over the cells, contact over the pairs,
  inertia over the corners) take 0.4 to 0.6 ms per query at every size; the fusion solve 0.9 to 1.3 ms.
- **Fixed per-query costs that do not depend on the size:** the translation module 8.5 to 9.5 ms (host-side work:
  the unique and nonzero calls that also prevent CUDA-graph capture), the feature assembly 6.5 ms (12 ms at 128k).
  At 8k these two are 70 percent of the query; at 128k the translation module is still 14 percent of base's query.
- **Per step:** contact detection 8 ms (8k) to 38 ms (128k), almost all in the broad phase (mesh queries); the
  Picard check 5.3 ms at every size.
- **Consequence for depth against queries:** on the shared states a 2-layer network reaches base's 8-query
  residual with 4 queries; at 128k that is 4 x 100 = 400 ms against 8 x 65 = 520 ms, and at 32k 149 against 233 ms.
  Two layers with fewer queries are cheaper than one layer with more, but the earlier statement that the physics
  dominates a query was wrong: the attention layers dominate from 32k cells on.
- **First fix (commit 7ea383c4d, same day).** The pair geometry of the contact tokens ran as a torch chain of about
  500 small kernels, 4 ms per call whatever the pair count, and the same chain served the translation module's
  contact stiffness and the Picard check. The Warp kernel that the capacity layout already used (0.2 ms, equal to
  float32 rounding) now serves the compact layout too. Per query: features 6.5 to 2.3 ms, translation module 8.6
  to 4.4 ms; per step: Picard check 5.2 to 1.1 ms. The 8k query went from 22 to 13 ms (base) and the step from
  182 to 108 ms; at 32k from 29 to 21 ms per query; at 128k from 65 to 60 ms (the remaining feature cost there is
  the edge and node features, real GPU work). Profiles before and after: `generated/benchmark_20261012/profile/`
  and `profile_v2/`; page https://ankachen.com/artifacts/lido-inference-profile-20261013/index.html.
- The next speed-ups, in order: the translation module's remaining host round trips (4.4 ms x 8 queries per step),
  the edge and node features at 128k (Warp kernels writing the feature tensors directly), the broad phase of
  contact detection at 128k; the network itself only through a cheaper attention layer.

## Incidents

- **GPU memory leak, fixed 2026-10-10 09:23 UTC.** The grid cache kept every voxel body's grid on the GPU with no
  eviction, about 3 GB per epoch on a 1-GPU run. It crashed `heads12` and `scaled` on the 2-GPU machine, `edge48`
  in wave 1, and `L1ring2` and `no_translation` in wave 2; every one was resumed from its last checkpoint.
- **GitHub's 100 MB file limit, 2026-10-11.** The run record grows about 3 MB per epoch; above 100 MB a job's
  report push is rejected and the job goes silent, final checkpoints included. The template now publishes large
  records compressed. All 16 wave-2 jobs were resumed on the fixed template from checkpoints pulled out of their
  pods (08:35 to 09:35 UTC); each lost less than one epoch. Their complete records are on the `-60ep-migrated`
  branches.
- The 4 migrated wave-1 runs report under `-migrated` branches; their best checkpoints from the 1-GPU phase are on
  `ankac-dgxc-4gpu`.
