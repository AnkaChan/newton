# Accuracy and runtime across the equilibrium pilots

V1 through V6B have complete reference-free results. No pilot is an
accepted contact-stability fix. All planned state and rollout rows remain
in the record, including failures.

Every completed force pass uses all 192 fixed states and eight queries.
Each rollout set attempts the same 12 scenes, with 300 physical steps and
eight queries per step. The literal force limit stays 4.5% for each pass.
Survival and official eligibility are separate. Eligibility also requires
finite peak penetration strictly below 3.0 sample radii in every scene.

| Model | A1 force error | A2 force error | Survive | Eligible | Measured / baseline ms per completed step | Timing limit |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Primary before fusion fix | 4.546847% | 4.505779% | 12/12 | No | 142.083 / 142.083 | Shared GPU |
| V1 | 4.363061% | 4.310696% | 12/12 | Yes | 138.788 / 142.083 | No continuous isolation log; baseline shared |
| V2 | 4.438329% | 4.348766% | 12/12 | No | 171.375 / 142.083 | Shared GPU |
| Primary with fusion fix | 4.535048% | 4.481106% | 12/12 | Yes | 129.064 / 129.064 | GPU samples clear; CPU isolation not established |
| V3 | 4.706653% | 4.681833% | 11/12 | No | 171.087 / 129.064 | Shared GPU; one short rollout |
| V4 | 4.538192% | 4.407726% | 11/12 | No | 131.113 / 129.064 | One short rollout |
| V5 | 4.690814% | 4.578439% | 11/12 | No | 128.058 / 129.064 | One short rollout; known shared CPU |
| V6A | 4.773815% | 4.511443% | 12/12 | No | 128.072 / 129.064 | Known shared CPU |
| V6B | 4.733055% | 4.698660% | 11/12 | No | 127.113 / 129.064 | One short rollout; known shared CPU |

V1 and V2 meet both force limits. Only V1 also meets survival and official
eligibility. Its rest test still failed. V2 survives all rollouts but fails
penetration eligibility. V3 and V5 exceed both force limits. V4 exceeds A1.
All three lose one rollout. The primary-with-fusion baseline also exceeds
the literal A1 limit. No threshold was changed to hide that fact.
Both V6 candidates exceed both force limits. V6A survives all scenes but
fails penetration eligibility in scenes 6 and 10. V6B loses scene 0 at step
235 under the magnification rule. Scenes 0 and 10 fail penetration
eligibility. The [V6 accuracy report](rest_contact_v6_accuracy_20261017.md)
records the exact faults and paired state comparisons.

V1 and V2 use the pre-fusion-fix comparator. V3 through V6 use the fusion
identity fix. Do not treat the two source groups as one paired speed test.
The table puts each candidate beside its corresponding measured baseline.
It does not claim a causal speed gain or regression.

Runtime is total Tier B scene wall time divided by completed physical steps.
It includes prepare, queries, commit, advance, metrics, and first-use work.
It excludes scene construction and the separate momentum check. Completed
steps are 3600 for V1 and V2, 3583 for V3, 3470 for V4, 3545 for V5,
3600 for V6A, and 3535 for V6B.
Early failures change the timing workload. Five-second GPU samples can miss
short jobs and do not measure CPU contention. V5 overlapped V6 training on
the CPU from 03:40:31 UTC, with four threads per training job.
The two V6 accuracy runs overlapped on the same CPU host from 04:13 UTC.
Each used four threads. Their assigned GPUs had no outside process in
168 and 165 load samples. This does not remove the CPU timing limit.

The final V6 checkpoint identities are verified from file bytes and their
successful training summaries:

- V6A: `9220ff98e56348159319d9e47bb301084cc2d8b34cb062383b011a220ee71e2e`.
- V6B: `f4e6ec8c9a73f097afa1914aa3cb8e8f27eacfed9934e0cbe0f9b1f1e5549f30`.

Each training completed 16384 supervised queries and 6144 active queries.
Both training wrappers passed input and source audits. Both supervisors
released their claims with no owned work left. The full training source
SHA256 is `0318d42c37546e0888ed0e30ed4e0c7a29dbb34031d45d3241aa840e61366b11`.
Main stayed at `f5faf715a943101be5dd060e3391c8017754c159` during evaluation. The shared
inference SHA256 is
`b544594fdfc2764f5719e385a66169b5e3469843f872287865041491a086afc6`.

Both V6 raw allocations passed their audits and released before accuracy
started. V6A used GPU 0 from 04:13:31 UTC. V6B used GPU 1 from 04:13:34 UTC.
Their owners confirmed release by 04:28:05 and 04:27:53 UTC. Both completed
within the unchanged 1200-second whole-claim cap and before 04:50 UTC.
No owned work remained. Input, checkpoint, source, and HEAD checks passed.
Each final checkpoint received the complete fixed protocol. No intermediate
checkpoint or replacement scene was selected.

The exact values and source report hashes are saved in
`generated/rest_contact_fix_20261016/accuracy_v1_v6_combined_20261017.json`.
The earlier pending table remains unchanged as a preparation record.
`v6_final_candidate_identities.json` records the final weight, training,
source, and cleanup checks. The original reports remain under
`generated/rest_contact_fix_20261016/accuracy/` in these directories:

- `baseline_20261017` and `primary_fusion_20261017`.
- `pilot_v1_20261017` and `pilot_v2_old_source_20261017`.
- `pilot_v3_combined_20261017`.
- `pilot_v4_20261017` and `pilot_v5_20261017`.
- `pilot_v6a_20261017` and `pilot_v6b_20261017`.

The primary bytes still have SHA256
`46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
This table does not award a frozen rest-on-contact pass.
