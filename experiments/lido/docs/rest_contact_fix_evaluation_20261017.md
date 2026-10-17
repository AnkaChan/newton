# Raw rest evaluation for the fine-tuning campaign

Date: 2026-10-17. The new user instruction permits fine-tuning and OSMO.
This record covers evaluation only. It does not authorize a push.

The maintained development entry point is
`experiments.lido.bench.rest_contact_development`. It uses the unchanged
frozen scene files, construction wrapper, scorer, and committed-state runner.
It supplies `Fusion(solver="auto", batched=True)` from the frozen protocol.
This avoids the previously documented default-backend mismatch in the formal
runner. The formal runner remains unchanged.

Every result retains `status: inputs_not_ready`,
`benchmark_qualified: false`, and `reference_qualification_pending`.
Per-scene `metrics_status` contains the raw scorer decision. Reference mapping,
physical qualification, convergence and the complete certificate remain
separate prerequisites for a formal pass.

## Checkpoint and input identity

`--baseline-checkpoint` must have the frozen primary SHA256:
`46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
The input audit checks that file and the frozen bundle before and after each
invocation. A candidate uses `--checkpoint` and its explicit
`--checkpoint-sha256`. Its hash is checked independently before and after.
A candidate never replaces the baseline identity in the frozen audit.

The candidate configuration must match the primary configuration except for
the explicit training-metadata allowlist in the development runner. Changed
learning rates, schedule metadata and checkpoint cadence can be accepted.
Unknown fields and changes outside that list fail visibly. The scene builder
always receives the primary configuration. The network loader must emit no
missing-parameter warning. No architecture override is applied.

The exact initial-state check remains active. A short G01 GPU construction
check matched the frozen CPU tensor hashes on 2026-10-17. Input audits before
and after that check passed. It advanced no physical step. Other scenes still
need their normal initial-state checks during execution.

## Local commands

Before and after each evaluation, save the input audit:

```bash
uv run --no-sync -m experiments.lido.bench.rest_contact_inputs \
  --bundle generated/rest_contact_benchmark_v1_freeze_20261016 \
  --checkpoint generated/rest_contact_preview_20261016/checkpoints/globalnorm_trans_cool80.pt
```

For a complete quick raw comparison, wait for four idle local GPUs. Check
`nvidia-smi` and other agents' claims first. The wrapper checks active compute
jobs again, then sources the VM claim script in `occupy` mode for each worker.
Each worker uses the required claim name `nio-rest-fix-astra`.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-sync \
  -m experiments.lido.bench.rest_contact_development \
  --workers --claim-gpus --variant B0 --mode quick --label primary \
  --out generated/rest_contact_fix_20261016/primary_quick_20261017
```

Run the candidate in a fresh directory after recording its exact hash:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-sync \
  -m experiments.lido.bench.rest_contact_development \
  --workers --claim-gpus --variant B0 --mode quick --label candidate \
  --checkpoint PATH_TO_CANDIDATE --checkpoint-sha256 CANDIDATE_SHA256 \
  --out generated/rest_contact_fix_20261016/candidate_quick_20261017
```

`B0` means unchanged inference options. Candidate weights remain distinct.
The existing C0, S0 and CS switches are also available for named controls.
The wrapper runs these fixed scene groups:

| Worker | Scenes |
|---|---|
| 0 | G01, G05, O03 |
| 1 | G02, G06, O04 |
| 2 | G03, O01, O05 |
| 3 | G04, O02, O06 |

All workers share the original 1,200-second quick or 3,540-second full clock.
The existing process-group supervisor reserves the last 20 seconds for output.
An independent watchdog enforces the final deadline. Setup and output count
inside that clock. Every worker runs each assigned scene once. Missing output,
timeouts, changed source, and failed workers remain visible in the all-12-scene
summary. A successful exit means acquisition completed; it does not mean the
raw metrics passed or the reference qualification exists.

For a single named diagnostic, claim one GPU in the calling shell and use
`--scenes G01 --device cuda:0` with a fresh output directory. Supply an external
hard timeout. This is a partial result. `--shard` selects one fixed group;
`--started-monotonic-s` accepts an earlier clock shared by a caller on the same
node. Neither option extends a budget.

## Timing and evidence

The result records per-scene seconds per physical step and completion counts.
CUDA synchronization bounds the full trace timing. The existing query cost
includes query validity checks. Wall time also includes scoring and trace
writes. Keep these scopes visible beside the baseline. The aggregate step time
is the sum of scene times divided by completed physical steps. It is separate
from the four-worker invocation wall time.

Keep source files fixed during an invocation. The runtime source check includes
the experiment package and locked dependencies. A concurrent source change
invalidates the identity record even if that file was not used by a query.
Raw output and logs stay under `generated/rest_contact_fix_20261016/`.

## Preliminary G01 comparison

Both runs completed 600 steps and 4,800 queries on an exclusively claimed L40
(physical GPU 2). Each kept the frozen one-second scoring window. The baseline
and candidate shared solver SHA256
`814d690e35b5a394230651efb15d5a677050c00226833de4817e3f0b26d332a6`.
All input, candidate, scorer and runtime identity checks passed. No invalid
state event was recorded. Both raw results are `quick_fail`; their formal
status remains `inputs_not_ready`.

| G01 measurement | Primary | Fine-tuning pilot v1 | Frozen limit |
|---|---:|---:|---:|
| Largest world COM travel in the scored second [mm] | 1.2013 | 5.6300 | 0.125 |
| Largest support loss [ms] | 1,000.0 | 163.3 | 10 |
| Wall time per physical step, with scoring [ms] | 144.84 | 134.91 | Report cost |

The pilot reduces support loss but increases COM travel by about 4.7 times.
It fails both physical limits. The candidate checkpoint SHA256 is
`84564d7bf981f636356c713e73da64bf4b2d819e64c68a41999cda4c4b501fd0`.
Other GPUs ran accuracy or training work during these diagnostics. Treat the
timing comparison as preliminary. It does not establish a speed improvement.
Only G01 ran. The other eleven scene rows remain `not_requested`.

Evidence is stored in
`generated/rest_contact_fix_20261016/G01_primary_vs_pilot_v1_diagnostic.json`
and that folder's `primary_G01_diagnostic_20261017/` and
`pilot_v1_G01_diagnostic_20261017/` directories. A later timeout-reporting
fix preserves pending scene rows as explicit timeouts and keeps missing timing
as unavailable. It changes no simulation or score calculation. A focused test
first reproduced the pending-row defect, then passed after the fix.

## OSMO compatibility

The existing `rest_contact.yaml.j2` and `rest_contact_campaign.JobPlan` enforce
the frozen primary checkpoint hash and require a qualified suite certificate.
They cannot execute this raw candidate comparison unchanged. The original
workflow also requires a pinned image and source, verified initialization and
teardown bounds, input staging, a durable output mount, and its budget ledger.
Do not invent a certificate or substitute a candidate for its primary asset.

A separate approved raw-evaluation OSMO wrapper would invoke the same command
inside one four-GPU allocation with `--workers --devices cuda:0 cuda:1 cuda:2
cuda:3`, an exact candidate hash, and the allocation's original
`--started-monotonic-s`. It would omit local VM claims. Input setup and durable
output must remain inside the original deadline. Preserve the raw status and
all failure rows. No compatible raw OSMO submission command or job has been
created by this evaluation preparation.

## Complete primary raw quick run

The primary run completed all 12 frozen scenes. Each scene has 600 physical
steps and 4,800 queries. All 12 raw results are `quick_fail`. The formal status
is still `inputs_not_ready`. Input hashes, primary checkpoint bytes, scorer
identity, and runtime source identity passed before and after the run.
The invocation took 331.22 seconds. Its runtime source SHA256 is
`4b935c7a9e0625406191cd420acebfb745933336b9c089adb9fdb7e5aeb59d14`.

| Scene | Largest scored COM travel [mm] | Largest support loss [ms] | Wall time per step [ms] | Confirmed fallen bodies | Committed query inversion records |
|---|---:|---:|---:|---:|---:|
| G01 | 1.216 | 1,000.0 | 240.51 | 0 | 0 |
| G02 | 2.069 | 586.7 | 138.99 | 0 | 0 |
| G03 | 10.446 | 0.0 | 178.34 | 0 | 0 |
| G04 | 3.924 | 30.0 | 127.24 | 0 | 0 |
| G05 | 3.171 | 0.0 | 129.83 | 0 | 0 |
| G06 | 4.188 | 6.7 | 130.71 | 0 | 0 |
| O01 | 8,465.287 | 1,000.0 | 115.99 | 1 | 0 |
| O02 | 10,174.500 | 1,000.0 | 107.85 | 1 | 0 |
| O03 | 12,040.933 | 1,000.0 | 169.98 | 1 | 130 |
| O04 | 56,545.268 | 1,000.0 | 147.35 | 3 | 3,246 |
| O05 | 294.761 | 886.7 | 149.14 | 1 | 0 |
| O06 | 227,077.152 | 1,000.0 | 197.62 | 3 | 3,984 |

The mean measured cost is 152.80 ms per physical step. This is the sum of
scene wall times divided by 7,200 steps. It includes scoring and trace writes.
Thirteen outside GPU process IDs appeared during 66 process samples. The
samples were taken every five seconds. This load makes the timing comparison
unqualified. A clear GPU check and four exclusive claims did not prevent
outside jobs from entering later. The records retain those observations.

All six object-contact scenes contain confirmed falls. Three also contain
committed query inversions. Acquisition completion does not mean survival. No
failed query, committed state, or scene was replaced or removed. Evidence is
under `generated/rest_contact_fix_20261016/primary_quick_20261017/`. The sibling
`primary_quick_20261017_inputs_before.json` and `_inputs_after.json` files hold
the explicit input audits. The `_gpu_load.jsonl` and `_timing_observation.json`
files hold the timing evidence.

## Saved G01 motion analysis

This analysis uses the saved primary and pilot-v1 G01 traces. It does not
change any benchmark metric. The scored window is still steps 301 through
600, with step 300 as the anchor. World y is vertical. World x and z are
horizontal. The supplementary 3D path calculation matches the saved scorer
travel for every body.

The primary horizontal path is 1.06 to 1.17 mm per body. Pilot v1 increases it
to 5.45 to 5.47 mm. In each block's initial local frame, the pilot's net
displacement is 5.23 to 5.25 mm along x and -1.47 to -1.49 mm along z. The four
different headings give almost the same local displacement. This supports a
body-frame direction bias. It does not prove its source.

Pilot-v1 vertical total variation is 0.87 to 1.03 mm, but net vertical shift
is only -0.009 to -0.033 mm. Its horizontal paths are more than 99.7 percent
straight. It worsens mainly sideways sliding. It moves about 5.48 to 5.55 mm/s
while the unchanged scorer marks support valid.

Primary bodies 0, 2 and 3 have positive minimum native contact clearance in
300, 281 and 298 of the 300 scored endpoints. Their mean minimum clearance
is 2.60 to 2.87 micrometers. Body 0 has zero recorded elastic ground load
throughout that window, but its COM height spans only 9.10 micrometers.
Pilot v1 reduces full native-contact separation to 7, 9, 3 and 1 endpoints.
All invalid support reasons are `support_union_degenerate`. That reason can
also mean too few loaded locations; it does not by itself mean a body is
airborne. No residual tensors were saved. These records cannot establish
physical force balance. The full supplementary data is in
`generated/rest_contact_fix_20261016/G01_primary_vs_pilot_v1_motion_analysis.json`.

## Fixed source for the pilot-v2 comparison

The candidate uses `/tmp/nio-rest-finetune-validation-20261017`. Its full
runtime source identity matches the completed primary run. Its imported
evaluation module resolves inside that copy. The shared virtual environment
is selected with `UV_PROJECT_ENVIRONMENT`; the working directory and `--repo`
both select the fixed copy.

A symlink for the whole `generated` directory failed the unchanged origin
containment audit. The fixed copy now contains real copies of the frozen
bundle, preview scenes, and primary checkpoint. Their strict input audit
passes. Only the output subtree links to the shared result directory. The
readiness record is `generated/rest_contact_fix_20261016/pilot_v2_snapshot_readiness.json`.
Main source may change after that readiness check. The fixed evaluation copy
must remain unchanged through the candidate run.

## Complete pilot-v2 raw comparison

Pilot v2 also completed all 12 scenes, with 600 steps and 4,800 queries each.
All 12 raw results are `quick_fail`. All identity checks passed. Its candidate
SHA256 is `513828f0a679756607aad7460f6a95ac4c5ed8cbaaed2b53301b74861f38e8f3`.
Its runtime source and scorer identities exactly match the primary run.
Both runs retain `inputs_not_ready` and `benchmark_qualified: false`.

| Scene | Primary COM travel [mm] | Pilot-v2 COM travel [mm] | Pilot-v2 support loss [ms] | Primary wall per step [ms] | Pilot-v2 wall per step [ms] |
|---|---:|---:|---:|---:|---:|
| G01 | 1.216 | 10.815 | 0.0 | 240.51 | 150.69 |
| G02 | 2.069 | 480.646 | 0.0 | 138.99 | 139.97 |
| G03 | 10.446 | 365.416 | 0.0 | 178.34 | 363.69 |
| G04 | 3.924 | 345.490 | 0.0 | 127.24 | 134.69 |
| G05 | 3.171 | 201.799 | 0.0 | 129.83 | 159.56 |
| G06 | 4.188 | 265.611 | 0.0 | 130.71 | 127.72 |
| O01 | 8,465.287 | 9,539.387 | 1,000.0 | 115.99 | 121.35 |
| O02 | 10,174.500 | 10,019.656 | 1,000.0 | 107.85 | 109.54 |
| O03 | 12,040.933 | 11,305.109 | 1,000.0 | 169.98 | 135.95 |
| O04 | 56,545.268 | 120,282.880 | 1,000.0 | 147.35 | 160.59 |
| O05 | 294.761 | 648.623 | 1,000.0 | 149.14 | 150.84 |
| O06 | 227,077.152 | 38,922.867 | 1,000.0 | 197.62 | 177.61 |

COM travel and support loss are the largest values across the scored traces
and expected interfaces of each scene. The frozen quick limits remain
0.125 mm and 10 ms. Pilot v2 increases COM travel in every ground scene,
although the scorer marks support valid at all scored endpoints in those
scenes. All six object-contact scenes still contain confirmed falls. O04
contains 2,931 committed query inversions. O06 contains 4,438 committed query
inversions and 1,273 rejected nonfinite query records. A query can have more
than one fault record. No failed scene or trace was discarded or rerun.

The pilot invocation took 388.86 seconds. Mean measured cost is 161.02 ms per
physical step, beside the primary's 152.80 ms. This does not establish the
speed cost. Outside GPU jobs appeared in 44 of 66 primary samples and 71 of
77 pilot samples. The sample interval was five seconds. Timing remains
unqualified for both runs.

The pilot waited for an idle allocation first. Outside jobs kept arriving.
The coordinator then approved measured shared load. The existing local
`--claim-gpus` mode rejects any active GPU compute job. That check was reported
and left unchanged. Four external shells used the required claim script to
hold exclusive campaign locks. The existing `--workers --devices` mode then
ran the fixed four shards inside that allocation. The source, inputs, query
count, scoring limits, and deadline stayed unchanged. Outside jobs were not
stopped. The locks were released after final output and the post-run audit.
The allocation record states that speed is unqualified.

The saved G01 trace again shows mostly sideways motion. Horizontal travel is
10.72 to 10.75 mm per body. Vertical total variation is 0.588 to 0.611 mm, and
net vertical shift is 0.023 to 0.029 mm. This analysis does not alter the score.
It is stored in `generated/rest_contact_fix_20261016/G01_pilot_v2_motion_analysis.json`.

The complete paired record is
`generated/rest_contact_fix_20261016/primary_vs_pilot_v2_raw_quick_comparison.json`.
It includes all 12 rows, runtime components, checkpoint hashes, shared source
identities, fall counts, and query fault reasons. Full pilot traces are under
`generated/rest_contact_fix_20261016/pilot_v2_quick_20261017/`. Its sibling
input-audit, GPU-load, timing-observation, and allocation files record the
checks and limitations. Neither fine-tuning pilot fixes the observed rest
motion. Reference qualification and a clean speed comparison remain pending.

## Complete primary-plus-fusion and pilot-v3 raw comparison

Both runs completed all 12 scenes. Each scene used 600 physical steps and
4,800 queries. Both runs passed zero raw settling checks. Pilot v3 increases
COM travel in all six ground scenes. It does not fix rest motion.

The primary checkpoint bytes stayed unchanged. Pilot v3 used SHA256
`2783f99dbbf04ba85c50da9fb034dd0287788e09e5545970107a2cd437f2560c`.
Both runs used the fusion identity fix and the same runtime source. The full
runtime source SHA256 was
`98e9d16265bb6ea6db550ab5a3fdc745760d61c020b3f0875e9825a466595aab`.
The scorer SHA256 stayed
`a6fae9097b401dfdaa25093414680bcce4696bbe238f60b8adea42d439c4a28a`.
The source HEAD was `eb4404eb835559ccf77c2e2938e932267a01f17d`.
All input checks and before/after identity checks passed. Neither run reported
an integrity error. Formal status remains `inputs_not_ready`, with
`benchmark_qualified: false`. Reference qualification is still pending.

| Scene | Primary COM travel [mm] | Pilot-v3 COM travel [mm] | Primary support loss [ms] | Pilot-v3 support loss [ms] | Primary wall per step [ms] | Pilot-v3 wall per step [ms] |
|---|---:|---:|---:|---:|---:|---:|
| G01 | 1.205 | 1,953.599 | 1,000.0 | 160.0 | 143.54 | 145.65 |
| G02 | 2.212 | 1,619.658 | 633.3 | 516.7 | 133.97 | 138.30 |
| G03 | 10.426 | 985.337 | 0.0 | 173.3 | 135.40 | 140.50 |
| G04 | 3.939 | 930.891 | 43.3 | 180.0 | 131.19 | 142.52 |
| G05 | 3.171 | 1,632.616 | 0.0 | 500.0 | 204.38 | 132.84 |
| G06 | 4.129 | 1,293.682 | 10.0 | 966.7 | 127.61 | 154.90 |
| O01 | 8,421.408 | 10,637.512 | 1,000.0 | 1,000.0 | 114.45 | 110.83 |
| O02 | 9,789.344 | 10,384.068 | 1,000.0 | 1,000.0 | 113.28 | 114.94 |
| O03 | 6,470.345 | 10,696.641 | 1,000.0 | 1,000.0 | 268.66 | 111.83 |
| O04 | 248,741.463 | 21,878.024 | 1,000.0 | 1,000.0 | 163.67 | 163.10 |
| O05 | 280.202 | 4,367.736 | 700.0 | 1,000.0 | 151.14 | 146.10 |
| O06 | 289,918.549 | 11,723.497 | 1,000.0 | 1,000.0 | 204.01 | 215.27 |

COM travel is cumulative path length, not net displacement. Each table value
is the largest value across the scorer's world and relative COM traces.
Support loss is the largest value across expected interfaces. The frozen
limits remain 0.125 mm and 10 ms over intervals 301 through 600, with anchor
300. All 24 scene results are `quick_fail`.

The primary records confirmed falls in all six object-contact scenes. Pilot
v3 records them in O01, O02, O03, O04, and O06. Both runs record committed
query inversions in O03, O04, and O06. Primary counts are 64, 4,342, and 3,656.
Pilot-v3 counts are 296, 4,351, and 4,480. No failed scene, fault record, or
trace was discarded. No scene was rerun.

Mean measured scene wall cost is 157.607 ms per physical step for the primary
and 143.066 ms for pilot v3. The invocation wall times are 377.686 and 291.875
seconds. Scene wall cost includes queries, validity checks, scoring, trace
capture, state advance, and scene overhead. It is not pure solver time.
Outside GPU jobs appeared in 53 of 74 primary samples and 8 of 57 pilot
samples. Five-second samples can miss shorter jobs. Both speed measurements
are unqualified. These numbers do not establish a speed improvement.

Before the primary run, an idle check stopped one allocation attempt before
any scene or query ran. The next allocation ran the primary. Another idle
check stopped the controller before the candidate invocation. The coordinator
then approved measured shared load. Four external shells used the required
claim script to hold all four campaign locks. The unchanged `--workers
--devices` mode ran the candidate's four fixed shards. The shared 1,200-second
clock started before the first claim. All four locks were released after the
candidate run and post-run audits. No outside process was stopped.

Earlier runs and this primary invocation did not have a prospective campaign
reservation ledger. Existing logs do not establish every earlier claim
interval. The budget record therefore charges all four GPUs continuously
from 2026-10-16 23:50 UTC. This is a conservative upper bound, including idle
time and outside jobs. It does not claim that an earlier reservation existed.
The record sets a 20-GPU-hour cap and a hard stop at 2026-10-17 04:50 UTC unless
actual allocation intervals are reconciled. It reserved four times 1,200
GPU-seconds for pilot v3 before launch. The candidate allocation record was
also written before the first claim. Its recorded wall upper bound is
291.749 seconds. This local record is not a formal OSMO campaign ledger.

The complete result is
`generated/rest_contact_fix_20261016/primary_fusion_vs_pilot_v3_raw_quick_comparison.json`.
It preserves all 12 rows per run, fault counts, runtime components, hashes,
and load limits. The trace directories are
`primary_fusion_paired_raw_quick_20261017/` and
`pilot_v3_paired_raw_quick_20261017/` under the same generated root. Their
sibling audit and timing files retain the checks and GPU samples. Allocation
and budget records are `pilot_v3_paired_raw_quick_20261017_allocation.json`
and `local_gpu_budget_upper_bound_20261017.json`.
