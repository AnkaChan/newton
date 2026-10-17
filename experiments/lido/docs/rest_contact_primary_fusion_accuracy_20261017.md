# Primary accuracy after the fusion identity fix

The primary checkpoint completed all 12 reference-free rollouts. Each ran
300 physical steps with eight queries per step. The run used the fusion
identity fix at commit `a92cf9eee6ddf8e5272e68a5200e46a95df8a06a`.
The checkpoint bytes did not change.

| Measure | Primary before fix | Primary with fusion fix |
| --- | ---: | ---: |
| A1 remaining force error, eight queries | 4.546847% | 4.535048% |
| A2 remaining force error, eight queries | 4.505779% | 4.481106% |
| Surviving rollouts | 12/12 | 12/12 |
| Completed physical steps | 3600 | 3600 |
| Runtime per physical step | 142.083 ms, shared GPU | 129.064 ms |
| Reference-free eligibility | False | True |

Each A pass used all 192 states. Neither pass had a failed or excluded
state. A1 remains above the literal 4.5% gate. A2 is below it. The paired
aggregate force errors show no regression. The A1 paired confidence
interval crosses zero. The A2 paired sign-test result is not adjusted
for multiple comparisons. This report makes no formal claim of a
significant improvement.

The fixed-source run had a maximum candidate penetration of 1.902755
contact radii. Its maximum committed penetration was 1.033374 radii.
The benchmark reports this run as eligible. Survival and eligibility
are distinct checks.

Runtime is the sum of scene wall times divided by completed physical
steps. It includes prepare, queries, commit, advance, metrics, and
first-use work. It excludes scene construction and the separate momentum
check. The run held an exclusive claim on physical GPU 0. All 168 load
samples saw no outside process on that GPU. Samples were about five
seconds apart and can miss shorter jobs. The earlier baseline had shared
GPU load. This pair cannot establish the speed cost of the fix.

Input checks passed before and after the run. The runtime source hashes
also stayed unchanged. The checked identities are:

- Primary checkpoint: `46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
- Frozen rest manifest: `8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e`.
- Reference-free manifest: `66cde45f3c56903afe0f333307d7bba83abf0c9280cbf22b793c6d76b670c2c8`.
- Reference-free state set: `300d4aa178e1f21aedb0e5b7d891ea8f5784e0a2725f03345b43b572e1f5a193`.

The full evidence is under
`generated/rest_contact_fix_20261016/accuracy/primary_fusion_20261017/`.
It includes `measured_summary.json`, the raw benchmark output, command,
input checks, source hashes, and GPU load samples.

This A/B run does not measure the frozen rest-on-contact gate. A separate
G01 diagnostic completed all 600 physical steps and 4800 queries. It used
the unchanged B0 quick protocol. Worst COM travel was 1.198540 mm against
the 0.125 mm limit. Worst support loss was 1.0 s against the 0.01 s limit.
Both raw gates failed. There were no query faults, invalid events,
unresolved events, or confirmed falls. Runtime was 138.882 ms per physical
step, including scoring and trace writes. Before and after input checks
passed. Source hashes stayed unchanged. All 17 load samples saw no outside
process on GPU 0.

G01 evidence is under
`generated/rest_contact_fix_20261016/primary_fusion_G01_diagnostic_20261017/`.
This is one scene, not the full frozen suite. Its formal status remains
`inputs_not_ready`, because reference qualification is still pending.
The fusion fix does not solve ghost sliding. The full frozen rest
comparison remains pending.
