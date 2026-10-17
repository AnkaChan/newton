# V5 reference-free accuracy and speed

V5 fails both literal 4.5% force limits and the 12-of-12 survival requirement.
The benchmark reports it as ineligible. The full fixed protocol completed.
No input, scene, threshold, query count, or scoring rule changed.

| Measure | Primary with fusion fix | V5 |
| --- | ---: | ---: |
| A1 remaining force error after eight queries | 4.5350482191% | 4.6908137163% |
| A1 at or below 4.5% | No | No |
| A2 remaining force error after eight queries | 4.4811063549% | 4.5784390779% |
| A2 at or below 4.5% | Yes | No |
| Surviving rollouts | 12/12 | 11/12 |
| Completed physical steps | 3600 | 3545 |
| Official eligibility | True | False |
| Runtime per completed physical step | 129.063538 ms | 128.058014 ms |

Each force pass completed all 192 states. Each had zero failed, excluded,
or wall-crossing states. Each retained 25 pair-mismatch flags. Their exact
state indices match the primary-with-fusion baseline.

The paired analysis uses the existing `stats.paired_difference` function
and its fixed defaults. It compares log10 residual on all shared states,
with 35 scene clusters, size-class stratification, and 10000 BCa draws.
For V5 minus primary, A1's mean difference is +0.0146663, with a 95% interval
of [-0.0051366, +0.0475955]. A2's difference is +0.0093322, with an interval
of [-0.0133690, +0.0368054]. Both intervals contain zero. These samples do
not establish a significant paired change. This does not remove either
literal force-gate failure. No repeatability floor or multiple-comparison
adjustment was added to this diagnostic.

Tier B attempted all 12 fixed scenes. Each planned 300 physical steps and
eight queries per step. Scene 6 stopped at step 245 under the residual
rule. Its final mean physical residual was 1039359.125 N and was finite.
It ended with 251 inverted cells. Its peak candidate penetration was
5.548192978 sample radii, and maximum committed penetration was
2.513955116 radii. The unchanged official eligibility rule requires every
peak to be finite and strictly below 3.0 radii. Scene 6 therefore fails
survival and penetration eligibility. All other scenes survived and met
that penetration eligibility check. This finite residual failure is
separate from the saved training diagnostic NaN described in the
[segmented-sum note](rest_contact_segmented_sum_numeric_note_20261017.md).

V5 used 453.965658 seconds of scene wall time. Dividing by 3545 completed
steps gives 128.058014 ms per step. The raw ratio is 0.77909% below the
baseline. This does not establish a speed gain or cost. One rollout ended
early. V6A and V6B training also shared the CPU from 03:40:31 UTC, with
four threads each. All 166 five-second samples saw no outside process on
GPU 0, and no monitor error occurred. Clean GPU samples do not exclude
CPU contention. They can also miss short GPU jobs.

The timing includes prepare, queries, commit, advance, metrics, and
first-use work. It excludes scene construction and the separate momentum
check. `timing_context.json` records the known CPU overlap beside the full
measurements.

The launch started at 03:37:12 UTC on October 17. Its wrapper completed
without timeout or audit failure. The outer supervisor released GPU 0 at
03:51:38 UTC. Its whole owned interval was 866.531 seconds, within the
1200-second cap. No owned work remained.

Input checks passed before and after. Candidate and runtime source hashes
stayed unchanged. The runtime source matches the primary-with-fusion baseline:

- Primary checkpoint: `46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
- V5 checkpoint: `cda324ef9e08f3ab170959a14e8cc95a2594f2a63908474f7823328bdc6eb071`.
- Runtime source: `b544594fdfc2764f5719e385a66169b5e3469843f872287865041491a086afc6`.
- Frozen rest manifest: `8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e`.
- Reference-free manifest: `66cde45f3c56903afe0f333307d7bba83abf0c9280cbf22b793c6d76b670c2c8`.
- Reference-free state set: `300d4aa178e1f21aedb0e5b7d891ea8f5784e0a2725f03345b43b572e1f5a193`.

Evidence is under
`generated/rest_contact_fix_20261016/accuracy/pilot_v5_20261017/`.
It includes `measured_summary.json`, `tier_a_paired_comparison.json`, full
scene and state records, source and input audits, and GPU load samples.
The sibling `_claim` directory records cleanup and release.

The separate [frozen quick-rest report](rest_contact_pilot_v5_raw_evaluation_20261017.md)
also rejects V5. Better private target and physical-pair results do not
overcome these failures. This A/B result does not award a formal frozen
rest-on-contact pass.
