# Segmented-sum cancellation observed during V5 review

A CPU check shows that the current deterministic segmented sum can lose
a small positive segment after a much larger segment. This is a separate
numeric issue. It is not a demonstrated cause of the frozen G01 drift.
No runtime or benchmark code changed during this check.

`physics.seg_sum_sorted` converts values to float64, forms one prefix sum,
then subtracts adjacent segment boundaries. The following float32 values
use one value per segment, with offsets `[0, 1, 2, 3]`:

```text
input:                  [25323036.0, 8.938216278231437e-10, 1.0]
seg_sum_sorted:         [25323036.0, 0.0,                   1.0]
direct sum per segment: [25323036.0, 8.938216278231437e-10, 1.0]
```

The small segment has 100% relative error. Float64 prefix sums do not
guarantee relative accuracy with respect to each segment's own sum.
Thus the current source comment's approximate per-segment error bound
does not hold for arbitrary differences in segment scale. This fixture
reproduces zero from positive data. It does not reproduce a negative sum
or a NaN on the CPU.

The deterministic path uses this reduction in several places:

- `physics.residual`: sum of squared free-corner gradients, then square root.
- `features.seg_rms`: per-body squared mode or history values, then RMS.
- `physics.total_mass`: per-body corner mass.
- `physics.centroid`: weighted position and mass sums.
- Fusion's scalar and batched centroid paths, through `physics.centroid`.

The feature RMS floor is applied after the square root. The shared reduction
therefore needs review beyond the residual diagnostic. Any future fix must
check these call sites and unequal body scales. This note does not change
their arithmetic, inputs, or acceptance rules.

The saved V5 training record has one related but unproved observation.
At update 5292, scene 124, query 1, body 4, both teacher and student report
NaN from `physics.residual`. Both report finite proposals, zero rejected
proposals, and positive center and Gauss determinants. The saved physical
gradient L2 is 0.0022669805 N. Net gradient, work, loss, and optimizer
gradient norm are finite. This body is active, free, unpinned, and has
72 voxels. It is not an empty active-node body.

`physics.residual` has no denominator or mass term. It masks pinned
gradients, sums their squares per body, then takes a square root. From the
saved force scale, this body's squared normalized gradient norm is about
8.94e-10. The preceding squared-gradient prefix is about 2.5323e7. Its
float64 spacing is about 3.73e-9. Cancellation in the prefix difference is
a plausible cause of the NaN, but the saved record does not contain the
intermediate sum. The CPU fixture does not prove that cause. The NaN
remains a recorded diagnostic failure. It is not classified as a nonfinite
proposal or a zero denominator.

The example depends on a large difference between neighboring body sums.
It does not by itself explain drift in homogeneous G01 bodies. The learned
nonzero proposals at rest and their physical accumulation remain separate
evidence. The frozen input hashes, checkpoint bytes, thresholds, and
protocol stay unchanged.

Evidence is under `generated/rest_contact_fix_20261016/`:

- `v5_segment_cancellation_cpu.json`: exact fixture, output, and source hash.
- `v5_active_preservation_analysis.json`: all residual bins and the retained
  nonfinite row.
- `finetune_pilot_v5/updates.jsonl`: original teacher and student records.

The check used two CPU threads and no model or native physics query.
The `physics.py` SHA256 stayed
`801e203232174d961ec97664d2762a8892bbac3d8d4aed14abaead319b094fbf`.
