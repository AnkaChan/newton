# V6 reference-free accuracy and speed

Both V6 candidates fail both literal 4.5% force limits. Both are ineligible.
V6A survives all 12 rollouts but fails penetration eligibility. V6B loses
one rollout. Both complete the fixed evaluation protocol. No input, scene,
threshold, query count, or scoring rule changed.

| Measure | Primary with fusion fix | V6A | V6B |
| --- | ---: | ---: | ---: |
| A1 force error after eight queries | 4.5350482191% | 4.7738145728% | 4.7330549959% |
| A1 at or below 4.5% | No | No | No |
| A2 force error after eight queries | 4.4811063549% | 4.5114426176% | 4.6986596669% |
| A2 at or below 4.5% | Yes | No | No |
| Surviving rollouts | 12/12 | 12/12 | 11/12 |
| Completed physical steps | 3600 | 3600 | 3535 |
| Official eligibility | True | False | False |
| Runtime per completed physical step | 129.063538 ms | 128.072334 ms | 127.113304 ms |

Each force pass completes all 192 fixed states. Each has zero failed,
excluded, or wall-crossing states. Each retains 25 pair-mismatch flags.
Their exact state indices match the primary-with-fusion baseline.

The following diagnostic uses the existing `stats.paired_difference`
function and its defaults. The difference is candidate minus primary in
log10 remaining force. It uses 35 scene clusters, size-class stratification,
and 10000 BCa draws. Positive values mean more remaining force.

| Candidate and pass | Mean difference | 95% BCa interval | Scene sign-test p |
| --- | ---: | --- | ---: |
| V6A A1 | +0.02228364 | [+0.00027588, +0.05766943] | 1.000000 |
| V6A A2 | +0.00293019 | [-0.01903720, +0.02699152] | 0.499560 |
| V6B A1 | +0.01855964 | [+0.00088655, +0.05334176] | 0.499560 |
| V6B A2 | +0.02058874 | [-0.00424505, +0.05122074] | 0.016674 |

Both A1 intervals are above zero. Their sign tests do not reject at 0.05.
Both A2 intervals contain zero; V6B's sign test rejects at 0.05. These
statistics measure different aspects of the paired data. No repeatability
floor or multiple-comparison adjustment was added. The literal force
failures and rollout faults do not depend on this diagnostic.

Tier B attempts all 12 fixed scenes. Each plans 300 physical steps and
eight queries per step. Eligibility requires every peak penetration to be
finite and strictly below 3.0 sample radii. These rows fail that rule:

| Candidate | Scene | Survival | Peak penetration, radii | Maximum committed penetration, radii | Final inverted cells |
| --- | ---: | --- | ---: | ---: | ---: |
| V6A | 6 | 300 steps | 4.684704781 | 2.298166275 | 244 |
| V6A | 10 | 300 steps | 5.648295403 | 1.914318085 | 0 |
| V6B | 0 | Magnification failure at step 235 | 6.721464634 | 5.668792725 | 660 |
| V6B | 10 | 300 steps | 5.177081108 | 3.716740608 | 443 |

V6B scene 0 ends with maximum edge ratio 10.346530914. Its native residual
is finite at 151756.484375 N. All other scene rows survive and meet the
peak-penetration eligibility check. Full scene records retain all metrics.

V6A uses 461.060401 seconds of scene wall time over 3600 steps. V6B uses
449.345531 seconds over 3535 steps. Their raw time ratios are 0.76800% and
1.51106% below the baseline. These values do not establish a speed gain or
cost. Both runs share the same CPU host, with four threads each. V6B also
has a shorter rollout. The baseline CPU isolation was not established.
All 168 V6A and 165 V6B five-second GPU samples show no outside process on
their assigned GPUs. No monitor error occurs. Sampling can miss short
jobs and does not measure CPU contention.

Runtime includes prepare, queries, commit, advance, metrics, and first-use
work. It excludes scene construction and the separate momentum check.
V6A passes the extractor's recorded timing checks because it completes all
3600 steps with clear GPU samples. Its separate `timing_context.json`
records the known CPU overlap and denies a causal speed or acceptance claim.
V6B fails those timing checks because its rollout workload is shorter.

Both raw benchmark allocations passed their audits and released before
these runs started. V6A starts at 04:13:31 UTC on GPU 0. V6B starts at
04:13:34 UTC on GPU 1. Their owners finish and confirm release by 04:28:05
and 04:27:53 UTC. The whole owned intervals are 873.664 and 858.664 seconds.
Both are below the fixed 1200-second cap. Both sessions exit zero, without
timeout or audit failure. No owned work remains.

Input checks pass before and after. Candidate and source bytes stay fixed.
Main HEAD remains `f5faf715a943101be5dd060e3391c8017754c159`.

- Primary checkpoint: `46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
- V6A checkpoint: `9220ff98e56348159319d9e47bb301084cc2d8b34cb062383b011a220ee71e2e`.
- V6B checkpoint: `f4e6ec8c9a73f097afa1914aa3cb8e8f27eacfed9934e0cbe0f9b1f1e5549f30`.
- Runtime source: `b544594fdfc2764f5719e385a66169b5e3469843f872287865041491a086afc6`.
- Frozen rest manifest: `8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e`.
- Reference-free manifest: `66cde45f3c56903afe0f333307d7bba83abf0c9280cbf22b793c6d76b670c2c8`.
- Reference-free state set: `300d4aa178e1f21aedb0e5b7d891ea8f5784e0a2725f03345b43b572e1f5a193`.

Evidence is under `generated/rest_contact_fix_20261016/accuracy/`, in
`pilot_v6a_20261017` and `pilot_v6b_20261017`. Each has the complete
`measured_summary.json`, paired comparison, timing context, all state and
scene rows, input and source checks, and GPU load samples. The sibling
`_claim` directories record cleanup and release. The combined campaign
table records each candidate beside its corresponding baseline.

The separate frozen quick-rest runs also reject both candidates: all 12
settling gates fail for each. This A/B result does not award a formal
frozen rest-on-contact pass. Neither V6 candidate is an accepted fix.
