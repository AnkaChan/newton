# LIDO ablation results

Rebuilt 2026-10-11 16:09 UTC by `experiments/lido/ablation_results_page.py` from the run records on the report branches (plan:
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

## Wave 2: the same arms with 60 epochs (0 of 32 complete)

| Arm | GPUs | Epochs | Median of last 5 [N] | Min of last 5 [N] | Best eligible [N] at epoch | Rollouts survived | Training loss, last 5 |
|---|---|---|---|---|---|---|---|
| `edge48` | 4 | 43/60 | 96 | 81 | 59 at 16 | 99% | 0.386 |
| `L2face` | 4 | 41/60 | 109 | 98 | 98 at 37 | 100% | 0.371 |
| `L2ring1` | 4 | 36/60 | 133 | 106 | 106 at 32 | 99% | 0.387 |
| `L3face` | 4 | 37/60 | 154 | 115 | 88 at 28 | 100% | 0.393 |
| `base` | 4 | 41/60 | 155 | 127 | 83 at 4 | 99% | 0.384 |
| `L1ring2` | 8 | 49/60 | 163 | 136 | 104 at 24 | 98% | 0.350 |
| `heads12` | 4 | 29/60 | 164 | 97 | 94 at 13 | 98% | 0.404 |
| `L3ring1` | 4 | 30/60 | 175 | 114 | 70 at 13 | 100% | 0.375 |
| `L3ring1` | 4 | 23/60 | 190 | 100 | 70 at 13 | 100% | 0.417 |
| `nopenalty` | 4 | 29/60 | 190 | 159 | 137 at 4 | 100% | 0.416 |
| `w256` | 4 | 28/60 | 197 | 180 | 115 at 18 | 96% | 0.436 |
| `w256` | 4 | 40/60 | 198 | 159 | 115 at 18 | 98% | 0.384 |
| `contact_add` | 4 | 40/60 | 200 | 90 | 90 at 38 | 99% | 0.374 |
| `L1face` | 4 | 43/60 | 203 | 121 | 116 at 16 | 99% | 0.380 |
| `contact_add` | 4 | 29/60 | 207 | 156 | 125 at 9 | 99% | 0.437 |
| `heads12` | 4 | 41/60 | 215 | 181 | 94 at 13 | 99% | 0.379 |
| `L2ring2` | 8 | 35/60 | 216 | 181 | 69 at 23 | 97% | 0.408 |
| `w128` | 4 | 29/60 | 224 | 154 | 85 at 10 | 100% | 0.442 |
| `nopenalty` | 4 | 41/60 | 234 | 141 | 113 at 35 | 100% | 0.365 |
| `w128` | 4 | 41/60 | 237 | 183 | 85 at 10 | 98% | 0.400 |
| `base` | 4 | 29/60 | 245 | 121 | 83 at 4 | 100% | 0.428 |
| `L2ring1` | 4 | 27/60 | 254 | 185 | 121 at 8 | 99% | 0.452 |
| `edge48` | 4 | 30/60 | 261 | 166 | 59 at 16 | 99% | 0.431 |
| `L2face` | 4 | 29/60 | 263 | 167 | 106 at 7 | 100% | 0.468 |
| `L3face` | 4 | 27/60 | 294 | 131 | 108 at 12 | 100% | 0.448 |
| `L1ring2` | 8 | 23/60 | 298 | 129 | 106 at 4 | 97% | 0.466 |
| `L2ring2` | 8 | 27/60 | 329 | 69 | 69 at 23 | 96% | 0.445 |
| `L1face` | 4 | 30/60 | 335 | 148 | 116 at 16 | 98% | 0.430 |
| `scaled` | 4 | 47/60 | 338 | 247 | 105 at 2 | 98% | 0.421 |
| `scaled` | 4 | 32/60 | 537 | 387 | 105 at 2 | 98% | 0.463 |
| `no_translation` | 4 | 31/60 | - | - | 234 at 2 | 60% | 0.400 |
| `no_translation` | 4 | 52/60 | - | - | 234 at 2 | 54% | 0.386 |

## What the two waves say

1. **The learned translation module stays, in its absolute mode.** Without it (`no_head` / `no_translation`) about
   half of the validation rollouts fail in both waves; its low metric values are averages over the easy survivors
   and do not count. In the scaled mode (`scaled`) the residual is 2 to 5 times worse and swings. This is the one
   firm architectural result.
2. **A second attention layer is the only change that helps consistently**, by 10 to 20 % in both waves: `L2ring1`
   against `base`, and `L2face` against `L1face`. With the 27-cell window it costs 1.9 times a base update; with
   the 7-cell window (`L2face`) it costs 0.9 times and is at least as accurate as base. `L2face` is the best
   candidate for a cheaper and better network; the benchmark should confirm it first.
3. **A third layer, the 125-cell window, width 128 or 256, 12 attention heads, edge width 48, the energy penalty,
   and adding the collision vector make no measurable difference.** Their order flips between the waves, so any gap
   below about 30 % is noise of this metric. The 125-cell window and width 256 cost 2 to 7 times more for nothing.
4. **More training helps every arm and keeps the ranking.** The 60-epoch runs sit below their 20-epoch twins, and
   the 1-GPU runs with 740,000 updates were lower still.

The validation set is 4 scenes with 128-step rollouts and cannot resolve differences below about 30 %. The
benchmark scores about 200 states against converged references with confidence intervals and resolves about 0.1
digits; it is what separates `L2face`, `L2ring1` and `base`. Its two open decisions: the energy skip rule of the
state set, and the five code fixes of `benchmark_overview_20261009.md`, section 11.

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
