# V4 reference-free accuracy and speed

V4 fails the reference-free accuracy requirements. A1 exceeds the literal
4.5% limit. One of 12 rollouts failed. The benchmark also reports V4 as
ineligible. This run used the full fixed protocol. No input, scene,
threshold, query count, or scoring rule changed.

| Measure | Primary with fusion fix | V4 |
| --- | ---: | ---: |
| A1 remaining force error after eight queries | 4.5350482191% | 4.5381918261% |
| A1 at or below 4.5% | No | No |
| A2 remaining force error after eight queries | 4.4811063549% | 4.4077256917% |
| A2 at or below 4.5% | Yes | Yes |
| Surviving rollouts | 12/12 | 11/12 |
| Completed physical steps | 3600 | 3470 |
| Official eligibility | True | False |
| Runtime per completed physical step | 129.063538 ms | 131.112886 ms |

Each A pass completed all 192 states. Each had zero failed, excluded, or
wall-crossing states. Each had 25 pair-mismatch flags. Their state indices
match the primary-with-fusion baseline. The flags remain in the result.
The small A1 change does not establish a significant difference. The A2
aggregate improved, but the rollout regression prevents acceptance.

Tier B attempted all 12 fixed scenes. Each planned 300 physical steps and
eight queries per step. Scene 9 stopped at step 170 with a magnification
failure. Its maximum edge ratio was 10.2738695. Scene 4 survived, but its
peak candidate penetration was 5.0729389 sample radii. This exceeds the
unchanged eligibility rule: each peak must be finite and strictly below
3.0 radii. Scene 4 ended with 786 inverted cells. The maximum committed
penetration across all scenes was 2.5474246 radii. All raw rows remain.

V4 used 454.961715 seconds of scene wall time. Dividing by 3470 completed
steps gives 131.112886 ms per step. This is 1.58786% above the baseline.
It is not a full speed comparison because one rollout stopped early.
The measurement includes prepare, queries, commit, advance, metrics, and
first-use work. It excludes scene construction and the separate momentum
check. All 166 five-second GPU samples saw no outside process on GPU 0.
No monitor error occurred. The samples can miss short jobs. They do not
measure CPU contention.

The run started at 03:08 UTC on October 17. Its wrapper completed without
timeout or audit failure. The outer supervisor released GPU 0 at
03:22:28 UTC. The whole owned interval was 867.892 seconds, within the
1200-second cap. No owned work remained after release.

Input checks passed before and after. The candidate and runtime source
hashes stayed unchanged. The runtime source matches the primary-with-fusion
baseline. The identities are:

- Primary checkpoint: `46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
- V4 checkpoint: `fd66517d5ec193d0adaf6adf26b93caa55d534fd03adf6d2d93bca72e0a3e21a`.
- Runtime source: `b544594fdfc2764f5719e385a66169b5e3469843f872287865041491a086afc6`.
- Frozen rest manifest: `8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e`.
- Reference-free manifest: `66cde45f3c56903afe0f333307d7bba83abf0c9280cbf22b793c6d76b670c2c8`.
- Reference-free state set: `300d4aa178e1f21aedb0e5b7d891ea8f5784e0a2725f03345b43b572e1f5a193`.

The evidence is in
`generated/rest_contact_fix_20261016/accuracy/pilot_v4_20261017/`.
`measured_summary.json` preserves the scores, all fault rows, all scene
records, and before/after identities. The sibling directory
`pilot_v4_20261017_claim/` records cleanup and claim release.
This A/B run does not award a frozen rest-on-contact pass.
