# LIDO ablation results, first wave complete

Written 2026-10-10 22:07 UTC by the coordinator from the run records on the report branches (plan: `ablation_plan_20261009.md`;
live view: https://ankachen.com/artifacts/lido-ablation-20261009/index.html). This page is rebuilt when new results
arrive; the benchmark results come later and will be the final judgement.

## How to read the numbers

- **Metric.** The full-horizon validation metric: the mean force residual of the hex potential, in newtons, over
  the held-out validation scenes after a 128-step rollout with 8 network queries per step. Lower is better.
- **Median of the last 5 epochs.** Single epochs swing by factors of 2 to 10, so the median over the last five
  eligible epochs is the robust end value. The min of the last five shows the lucky end.
- **Eligible.** A validation epoch counts only when its rollouts pass the guards (penetration, finite state).
- **Rollouts survived.** The share of validation rollouts, over all epochs, that reached step 128 without a failure.
  The metric averages only the survivors, so a low metric with a low survival share is not a good result.
- **GPUs.** One epoch is 96 scenes. A run on 4 GPUs makes about 9,000 updates per epoch, on 8 GPUs 4,500, on 2 GPUs
  14,000, on 1 GPU 37,000. Compare arms with the same GPU count; the first wave used 8, 4 or 2 by the arm's cost.
- **Regime.** 32k-cell scenes, 96 scenes per epoch, warm-up up to 300 steps, cosine learning rate 1.4e-4 to 1e-6,
  seed 73. The first wave ran 20 epochs; the second wave repeats every arm with 60 epochs.

## Wave 1: 16 arms, 20 epochs, all complete

| Arm | GPUs | Epochs | Median of last 5 [N] | Min of last 5 [N] | Best eligible [N] at epoch | Rollouts survived | Training loss, last 5 |
|---|---|---|---|---|---|---|---|
| `L2ring1`: 2 layers, 27-cell window | 4 | 20/20 | 137 | 98 | 77 at 10 | 100% | 0.422 |
| `L2face`: 2 layers, 7-cell window | 2 | 20/20 | 151 | 146 | 58 at 7 | 100% | 0.391 |
| `contact_add`: collision vector added, not appended | 4 | 20/20 | 164 | 158 | 90 at 4 | 98% | 0.407 |
| `heads12`: 12 attention heads of 16 | 4 | 20/20 | 166 | 125 | 104 at 7 | 100% | 0.408 |
| `L3ring1`: 3 layers, 27-cell window | 8 | 20/20 | 168 | 123 | 77 at 8 | 99% | 0.430 |
| `edge48`: edge code width 48 | 2 | 20/20 | 171 | 132 | 101 at 12 | 100% | 0.405 |
| `base`: the v8 network: 6 attention heads of 32, 1 layer, 27-cell window, learned translation module | 4 | 20/20 | 172 | 156 | 92 at 12 | 100% | 0.408 |
| `L3face`: 3 layers, 7-cell window | 4 | 20/20 | 175 | 145 | 97 at 10 | 100% | 0.433 |
| `nopenalty`: energy-increase penalty off | 4 | 20/20 | 187 | 73 | 73 at 19 | 99% | 0.381 |
| `L2ring2`: 2 layers, 125-cell window | 8 | 20/20 | 190 | 106 | 55 at 7 | 99% | 0.447 |
| `L1face`: 7-cell window | 2 | 20/20 | 193 | 168 | 118 at 10 | 100% | 0.394 |
| `w128`: width 128, 4 heads | 4 | 20/20 | 201 | 121 | 121 at 20 | 96% | 0.431 |
| `w256`: width 256, 8 heads | 8 | 20/20 | 211 | 150 | 80 at 6 | 96% | 0.450 |
| `L1ring2`: 125-cell window | 8 | 20/20 | 304 | 105 | 85 at 7 | 98% | 0.439 |
| `scaled`: translation module in the scaled mode | 4 | 20/20 | 824 | 824 | 129 at 2 | 94% | 0.484 |
| `no_head`: no learned translation module (Newton step) | 4 | 20/20 | - | - | 183 at 2 | 56% | 0.410 |

`edge48` crashed at epoch 18 (GPU memory, see below) and finished its last three epochs as a resumed job; its row
joins both parts. `no_head` has no median: fewer than half of its validation rollouts survive, so none of its epochs
is eligible.

### The same arms with more updates

Four arms trained their first 10 to 12 epochs on one GPU of this machine and were then migrated to the cluster:
about 440,000 updates in total instead of 180,000.

| Arm | GPUs | Epochs | Median of last 5 [N] | Min of last 5 [N] | Best eligible [N] at epoch | Rollouts survived | Training loss, last 5 |
|---|---|---|---|---|---|---|---|
| `base-migrated` | 1 then 4 | 20/20 | 129 | 87 | 76 at 4 | 100% | 0.354 |
| `L1face-migrated` | 1 then 4 | 20/20 | 129 | 112 | 75 at 5 | 98% | 0.351 |
| `L2ring1-migrated` | 1 then 4 | 20/20 | 153 | 109 | 105 at 12 | 100% | 0.336 |
| `edge48-migrated` | 1 then 4 | 20/20 | 171 | 132 | 101 at 12 | 100% | 0.405 |
| `no_head-migrated` | 1 then 4 | 20/20 | - | - | 89 at 2 | 59% | 0.395 |

Two arms trained the full 20 epochs on one GPU of the 2-GPU machine, about 740,000 updates:

| Arm | GPUs | Epochs | Median of last 5 [N] | Min of last 5 [N] | Best eligible [N] at epoch | Rollouts survived | Training loss, last 5 |
|---|---|---|---|---|---|---|---|
| `heads12 (1 GPU)` | 1 | 20/20 | 166 | 124 | 114 at 4 | 100% | 0.369 |
| `scaled (1 GPU)` | 1 | 20/20 | 1390 | 364 | 146 at 2 | 94% | 0.481 |

## What the first wave says

1. **No architecture choice separates clearly from base at this budget.** The medians of the surviving arms lie
   between 137 and 211 N; the swing between epochs of one run is of the same size. More updates lower the residual
   for every arm (base: 172 N at 180,000 updates, 129 N at 440,000) and keep the ordering.
2. **The learned translation module is needed.** Without it (`no_head`), only 56 % of the validation rollouts
   survive, against 94 to 100 % for every other arm. Its low metric values are averages over the easy survivors and
   do not count. The earlier reading that this arm "wins" was wrong for this reason.
3. **The scaled mode of the translation module is unstable.** `scaled` swings into the hundreds and thousands and
   loses rollouts; its 1-GPU twin does the same. It should not be used.
4. **A second attention layer helps a little**, at 1.9 times the cost per update: `L2ring1` 137 N against base 172 N,
   `L2face` 151 N against `L1face` 193 N. A third layer adds nothing.
5. **The 125-cell window does not help at this budget** (`L1ring2` 304 N, `L2ring2` 190 N) and costs 3.5 to 7 times
   more per update.
6. **Attention heads, width, edge width, the energy penalty, and adding the collision vector instead of appending
   it** all land within the noise of base. `contact_add` has the same training loss as base to the third digit.

## Wave 2: the same arms with 60 epochs, running

| Arm | GPUs | Epochs | Median of last 5 [N] | Min of last 5 [N] | Best eligible [N] at epoch | Rollouts survived | Training loss, last 5 |
|---|---|---|---|---|---|---|---|
| `L1ring2-60ep` | 8 | 20/60 | 129 | 107 | 106 at 4 | 96% | 0.476 |
| `w256-60ep` | 4 | 18/60 | 152 | 115 | 115 at 18 | 94% | 0.425 |
| `base-60ep` | 4 | 19/60 | 159 | 127 | 83 at 4 | 100% | 0.421 |
| `edge48-60ep` | 4 | 20/60 | 183 | 59 | 59 at 16 | 99% | 0.420 |
| `L2ring2-60ep` | 8 | 15/60 | 185 | 105 | 76 at 4 | 97% | 0.460 |
| `w128-60ep` | 4 | 19/60 | 193 | 147 | 85 at 10 | 100% | 0.430 |
| `L3ring1-60ep` | 4 | 15/60 | 197 | 70 | 70 at 13 | 100% | 0.426 |
| `L3face-60ep` | 4 | 18/60 | 197 | 122 | 108 at 12 | 100% | 0.438 |
| `contact_add-60ep` | 4 | 19/60 | 203 | 136 | 125 at 9 | 99% | 0.433 |
| `nopenalty-60ep` | 4 | 20/60 | 220 | 153 | 137 at 4 | 100% | 0.406 |
| `L2ring1-60ep` | 4 | 17/60 | 230 | 130 | 121 at 8 | 99% | 0.446 |
| `L2face-60ep` | 4 | 19/60 | 269 | 122 | 106 at 7 | 100% | 0.447 |
| `L1face-60ep` | 4 | 20/60 | 287 | 116 | 116 at 16 | 99% | 0.422 |
| `heads12-60ep` | 4 | 19/60 | 324 | 149 | 94 at 13 | 97% | 0.418 |
| `scaled-60ep` | 4 | 22/60 | 665 | 362 | 105 at 2 | 99% | 0.465 |
| `no_translation-60ep` | 4 | 24/60 | - | - | 234 at 2 | 60% | 0.415 |

Same ordering so far; too early to conclude. The 4-GPU arms finish about 17 hours after their start on 2026-10-10
between 04:42 and 06:11 UTC; the 8-GPU arms later.

## Incidents

- **GPU memory leak, fixed 2026-10-10 09:23 UTC.** The grid cache kept every voxel body's grid on the GPU with no
  eviction, about 3 GB per epoch on a 1-GPU run. It crashed `heads12` (2-GPU machine, epoch 20), `scaled` (2-GPU
  machine, epoch 17) and `edge48` (cluster, epoch 18); all three were resumed from their last checkpoint and
  finished. Jobs started before the fix run the old code; the 4-GPU runs have margin to epoch 65 or more.
- The 4 migrated runs report under `-migrated` branches; their best checkpoints from the 1-GPU phase are on
  `ankac-dgxc-4gpu`.

## Next

The benchmark on the 16 pairs of checkpoints (final and best): per-step accuracy against converged references
with confidence intervals, which does not suffer from rollout failures or epoch swings. It waits for two decisions
(the energy skip rule of the state set; the five code fixes listed in `benchmark_overview_20261009.md`, section 11).
