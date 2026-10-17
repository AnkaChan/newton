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
