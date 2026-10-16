# Inactive campaign controller review

Date: 2026-10-16. Base commit: `a4d1e8bbe`.
Scope: the new controller, CPU tests, inactive OSMO template, setup script,
and execution notes at the hashes below. The reviewer did not write them.
The review follows the repository's Fit, Requirements, and Standards rules.

## Result

Fit: **Fits** as a bounded experiment tool. It does not enter the training
dispatcher or add a public Newton API. It has no submission, push, retry,
training, or follow-up operation. Its explicit job records are runtime
experiment settings, not authorable USD scene settings.

No demonstrated code defect remains in the examined scope after the fixes
below. This verdict does not approve a launch. The target OSMO schema,
storage, image, and allocation-time bounds still need operational review.
The documented L40 storage limit remains a launch gate.

The controller pins the code commit, asset commit and archive hash, image
digest, injected scripts, scorer, frozen manifest, and unchanged checkpoint.
NIO plans also pin one reference certificate. The archive may include prior
reference evidence, but cannot include the current job's result directory.

Each job assigns the 12 frozen scenes to four workers. The exact per-scene
body and interface IDs match the frozen protocol. Passing rows must retain
the fixed sample rate, physical-step count, and eight-query count. The merge
also requires successful setup and all four current workers. Missing,
failed, or timed-out scenes stay in the result.

Candidate selection needs all four quick reports and their explicit scene
and process outcomes. A passing candidate must pass every scene. Full runs
are limited to B0 and that selected candidate, with matching source, scorer,
input, and reference identities. A failed complete measurement differs from
missing evidence or unresolved input prerequisites.

The supervisor uses one clock for setup, workers, and final output. It
subtracts reviewed initialization and teardown bounds. It reserves output
time and kills process groups at the compute deadline. A separate watchdog
can stop a blocked controller. A final output check prevents an overdue
summary from retaining a pass. The OSMO template has no reschedule action.

The ledger reserves four times the full allocation limit for each job. It
counts all open reservations against the 20 GPU-hour cap. Closing a record
needs scheduler allocation intervals and evidence. Unknown costs retain the
full reservation. An observed overrun blocks new reservations. These checks
depend on accurate scheduler evidence and verified overhead bounds; the
controller cannot establish those external facts itself.

## Findings fixed during review

- **P1: staged old results could pass.** An independent CPU probe staged all
  12 old scene rows under the current job ID. The original merge returned a
  pass without any current worker output. The extractor now rejects that
  path. The final merge also requires successful current processes.
- **P1: total counts did not establish the fixed cohort.** Synthetic rows
  with wrong per-scene counts could satisfy the old total-only check. The
  merge now checks exact scene, body, and interface IDs, complete step and
  query counts, and the run identities. Quick and full comparisons bind the
  same reference certificate.
- **P1: an absent baseline outcome did not block selection.** The selector
  originally checked full evidence only for passing candidates. It could
  select C0 while B0 had no scene table or had empty process records. Every
  quick report now needs explicit outcomes. Regression tests cover both
  missing fields and empty process records.
- **P1: final output lacked a clock check.** The controller could release
  its watchdog after a late write without changing the saved pass. It now
  checks time after the write and records `timeout_final_output`. A delayed
  write test checks the returned and saved failure.
- **P2: a fresh output mount lacked the campaign parent directory.** The
  bootstrap now checks the mount parent and creates the campaign directory
  before creating the unique job directory.

## Evidence and limits

All 18 CPU controller tests passed:

```text
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python -m unittest \
  experiments.lido.tests.test_rest_contact_campaign
```

These tests use small child processes and synthetic result records. They
cover group cleanup, a stalled controller, expired setup, budget accounting,
archive boundaries, missing outcomes, full-selection gates, and final output.
Ruff checks, format checks, and Bash syntax checks passed.

An independent read compared all 12 cohort entries with the frozen protocol.
A local Jinja/YAML render retained four GPUs, an 870-second execution limit
for a synthetic `1200 - 300 - 30` plan, and failure for all nonzero exit codes.
This is a syntax and field check, not OSMO server validation.

No frozen trajectory, GPU allocation, OSMO submission, remote write, or
training was used. The actual mount, target client/server, pinned image,
initialization bound, teardown bound, and GPU release accounting remain
unverified. Anka's explicit go is still required before a job or GPU spend.
The complete reference certificate has its own review and qualification gate.

## Examined SHA256

Paths are relative to `experiments/lido/`. Later edits need a new check.

| File | SHA256 |
|---|---|
| `bench/rest_contact_campaign.py` | `ab794cad832208610c7ddc961c18317730b30b198a1c4afdb8959242482dca1e` |
| `tests/test_rest_contact_campaign.py` | `346f32d09ccbb37948ab658085f1058b52f348509653f62a474a6d45ca9ffd0f` |
| `osmo/rest_contact.yaml.j2` | `9926d4cb6421f71354f30b893cd9c49907e35997d501c3fe62a094850fd1425e` |
| `osmo/rest_contact_job.sh` | `1912bfa21a21b6db6d1edf487edc4ab300aa5e1876843a3e104388967c5293e8` |
| `docs/rest_contact_execution_v1.md` | `865598482c624fd9df200be726e572caa6875297b1d475f23f6c68ee6eb306cd` |
