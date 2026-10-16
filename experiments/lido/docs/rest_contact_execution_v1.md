# Frozen rest-contact campaign execution

Status: prepared code, not a launch approval. No OSMO job has been submitted.
No GPU budget has been spent by this preparation. The OSMO client is not
installed here. Local template parsing cannot replace server validation.

The frozen plan is [the published six-section plan](https://ankachen.com/artifacts/nio-rest-contact-benchmark-v1-freeze-20261016/index.html).
The input contract is [the freeze record](rest_on_contact_benchmark_freeze_v1.md).
The new entry point is `bench/rest_contact_campaign.py`. The inactive workflow
is `osmo/rest_contact.yaml.j2`. It does not call the training template,
`bench_job.sh`, `order.sh`, or a follow-up script.

## Fixed work and order

Each job requests four GPUs. Each worker uses one GPU and runs three scenes
in order. It never retries or replaces a scene.

| Worker | Frozen scenes |
| --- | --- |
| 0 | G01, G05, O03 |
| 1 | G02, G06, O04 |
| 2 | G03, O01, O05 |
| 3 | G04, O02, O06 |

The first job prepares the Newton reference and the scorer qualification.
It uses the explicit reviewed mapping and qualification records. The suite
assembler checks all 12 scene records. A reference measurement alone does
not create a qualified suite certificate.

After qualification, run B0, C0, S0, and CS as four separate quick jobs.
Each uses the same saved weights, source revision, scorer, and frozen inputs.
The NIO runner checks the full suite certificate before it loads the network.
The wrapper does not bypass this check.

After all four quick reports exist, select a passing change. All 12 scenes
and all validity checks must pass. C0 and S0 each add one switch. Prefer
either of them to CS. Between changes with the same switch count, prefer
the lower job runtime. Run the full suite only for B0 and the selected
change. If no change passes the quick screen, stop this campaign.
Every quick report must retain all 12 outcome rows and the setup/worker
outcomes. A timeout is an explicit failure. Missing measurements,
unreadable output, or unresolved input prerequisites block selection.

A failed Newton run does not excuse a failed NIO run. Physical feasibility,
Newton convergence, and NIO success remain separate facts.

## Identity and input staging

Every `JobPlan` records these immutable identities:

- Full 40-character code commit and assets commit.
- The exact asset archive path and SHA256.
- The reviewed scorer SHA256.
- The qualified reference certificate SHA256 for each NIO job. It must
  match across the four quick jobs and the later full comparison.
- The frozen manifest SHA256 and primary checkpoint SHA256.
- A container image digest, supervisor hash, and setup-script hash.
- The launch approval record and the review of allocation-time bounds.

The fixed manifest hash is
`8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e`.
The fixed checkpoint hash is
`46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
The current scorer identity is in `docs/rest_contact_scorer_identity_v1.json`.
The plan must use that reviewed identity, not an automatically refreshed hash.

Stage one archive on the `assets` branch of `newton-nio`. The archive must
contain the needed files at these repository-relative paths:

| Path | Content |
| --- | --- |
| `generated/rest_contact_benchmark_v1_freeze_20261016/` | Complete unchanged bundle, including archive, manifest, and SHA256SUMS |
| `generated/rest_contact_preview_20261016/scenes/` | The original scene files and frozen constructor referenced by origin_files.json |
| `generated/rest_contact_campaign_inputs/checkpoint.pt` | The unchanged primary checkpoint |
| `generated/rest_contact_campaign_inputs/mapping.json` | Explicit reviewed Newton mapping for the reference job |
| `generated/rest_contact_campaign_inputs/qualification.json` | Explicit reviewed feasibility and repeat policy for the reference job |
| `generated/rest_contact_campaign_inputs/reference_suite.json` | Qualified suite certificate for NIO jobs |
| `generated/rest_contact_campaign_inputs/quick_reports/{B0,C0,S0,CS}.json` | All four complete quick job reports for full jobs |
| `generated/rest_contact_results/<reference-job>/` | Evidence at the exact relative paths named by the suite certificate |

Later archives include prior evidence when the certificate requires it.
They do not change the frozen bundle or weights. The extractor rejects
links, path traversal, and files outside these generated directories.
The worker checks the bundle, origin hashes, checkpoint, and scorer before
it runs. It checks the exact per-scene cohort table against the verified
frozen protocol. The merger checks each row's scene, body, interface,
variant, sampling coverage, and certificate identities. It also requires
successful setup and all four current workers. The archive cannot contain
the current job's output directory. The setup script fetches exact commit IDs from
`git@github.com:AnkaChan/newton-nio.git`. It has no report-branch fallback.

Staging an assets commit is still a push. Ask Anka before that push. Apply
repository rule 8. Ask before adding an assets file over 100 MB. Do not put
checkpoints, raw traces, or large logs on the code branch.

## Hard deadline

Quick jobs have a fixed 1,200-second allocation limit. Reference and full
jobs have a fixed 3,540-second allocation limit. These limits include
initialization, environment setup, computation, output, and teardown.

OSMO's execution clock starts at `RUNNING`. It excludes `INITIALIZING`.
Therefore each plan must name verified upper bounds `I` for initialization
and `T` for teardown. The operator must verify these bounds against the
target pool. A guessed bound does not meet this launch gate.
[OSMO timeout specification](https://nvidia.github.io/OSMO/main/user_guide/workflows/specification/timeouts.html).

At the first Python instruction, the supervisor records the monotonic clock
`b`. It passes `b - I` to every solver budget. Environment setup and all
four workers use that same clock. Compute stops at `b + L - I - T - 20`.
The last 20 seconds are for result merge and certificate output. An
independent watchdog kills all registered process groups and the supervisor
at `b + L - I - T`. OSMO `exec_timeout` is also `L - I - T` seconds.
The remaining `T` seconds are reserved for GPU release. Physics durations,
query counts, and scoring windows stay fixed. An unfinished trace times out.

The watchdog starts before clone or `uv sync`. It runs outside the solver
processes. The controller also kills process groups when a worker ends, so
an orphan child cannot continue the job. CPU tests cover a stalled worker,
its grandchild, and a controller that stops polling.

OSMO normally reschedules a preempted task. The template maps all nonzero
codes through 65535 to `FAIL`, including the reserved preemption code 3006.
It defines no `RESCHEDULE` action.
[Exit actions](https://nvidia.github.io/OSMO/main/user_guide/workflows/specification/exit_actions.html),
[exit codes](https://nvidia.github.io/OSMO/main/user_guide/workflows/exit_codes.html).

## Output and accounting

The job requires a verified durable mount. There is no container-disk
fallback. Output goes to a fresh `<mount>/nio-rest-campaign/<job-id>/`
directory. The code checkout and traces stay there. It writes an initial
12-scene missing-result table before setup. The final merge retains all
scene rows, including timeout, failed, unreadable, and missing rows.
It never reports a partial suite as a pass.

The template has no post-exit upload. Output writes occur inside the
deadline. A durable mount must be allowed by the pool and remain available
after allocation release. The operator must validate that behavior.
[OSMO host mounts](https://nvidia.github.io/OSMO/main/user_guide/workflows/specification/host_mounts.html).

This is an unresolved infrastructure gate. The existing OSMO README says
the checked L40 pools had no shared filesystem on 9 October 2026. This
template cannot run there as written until a durable mount is available
and verified. An OSMO dataset or object-store upload path is not configured
or budget-qualified by this change. Do not use a local-disk fallback.

Reserve each job in one shared ledger before submission. A reservation is
exactly `4 × L` GPU-seconds. The ledger includes completed allocation costs
plus the whole reservation of every unfinished job. It refuses a sum above
72,000 GPU-seconds. A closed entry needs scheduler evidence from allocation
through GPU release, including initialization, output, failed attempts,
and any manual restart. Queue time is separate. Unknown costs keep the full
reservation. An allocation overrun remains visible and blocks new work.

| Stage | Jobs | Reservation per job | Total GPU-hours |
| --- | ---: | ---: | ---: |
| Reference qualification | 1 | 4 × 3540 seconds | 3.9333 |
| Quick comparison | 4 | 4 × 1200 seconds | 5.3333 |
| Full comparison | 2 | 4 × 3540 seconds | 7.8667 |
| Planned total | 7 | | 17.1333 |

The 2.8667-hour remainder covers failed attempts and overhead within the
20-hour cap. It does not authorize another experiment. There are no
automatic reservations, submissions, retries, follow-ups, or pushes.

## Review and launch gates

The following items are still required before any launch:

1. Anka's explicit go for GPU work and approval of any required push.
2. A committed and reviewed code revision, exact input archive, and pinned
   image. The image must contain Python 3.12 or newer, `uv`, Git, SSH, and a
   C compiler. The environment uses `uv.lock`; there is no unpinned install
   fallback. Check the target CUDA solver dependencies before approval.
3. A reviewed Newton mapping and qualification policy for preparation.
   NIO jobs also need the qualified suite certificate and its evidence.
4. Verified initialization and teardown bounds, plus a durable output mount.
5. Local template render and server validation with the installed target
   OSMO client. Confirm timeout and exit-action behavior on that version.
   This server validation has not been done here.
6. A plan whose source and script hashes match the injected files, and a
   matching budget reservation. Review the GitHub repository size before
   submission, as rule 8 requires.

## Draft operator commands after approval

This is a draft in documentation. It is not a dispatcher inbox entry.
Create `generated/rest_contact_orders/<job-id>/plan.json` from the exact
`JobPlan` fields. Fill the reviewed commits, archive, image, bounds, hashes,
and approval records. Set `stage` to `reference`, `quick`, or `full`.
Use JSON `null` for the reference variant. Other variants are B0, C0, S0,
and CS. Do not copy the synthetic identities used by the CPU tests.

Validate and reserve the plan on the control host:

```bash
uv run --no-sync -m experiments.lido.bench.rest_contact_campaign validate-plan generated/rest_contact_orders/JOB/plan.json
uv run --no-sync -m experiments.lido.bench.rest_contact_campaign reserve generated/rest_contact_orders/JOB/plan.json generated/rest_contact_campaign_ledger.json > generated/rest_contact_orders/JOB/reservation.json
```

After all launch gates pass, the operator or existing dispatcher can use
this reviewed evaluation command. Replace each uppercase placeholder with
the plan's exact value. Local file paths are relative to the template.
The command is not executed by this document or by the new Python module.

```bash
osmo workflow submit experiments/lido/osmo/rest_contact.yaml.j2 --pool POOL \
  --set job_id=JOB stage=STAGE image=PINNED_IMAGE durable_mount=VERIFIED_MOUNT \
  initialization_limit_s=VERIFIED_INIT_SECONDS teardown_limit_s=VERIFIED_TEARDOWN_SECONDS \
  plan_file=../../../generated/rest_contact_orders/JOB/plan.json \
  reservation_file=../../../generated/rest_contact_orders/JOB/reservation.json \
  known_hosts_file=../../../generated/rest_contact_orders/known_hosts
```

Use the existing `nio_deploy_key` credential. The setup script keeps its
decoded key in ephemeral `/tmp`, outside the durable output tree. Use a
verified GitHub host-key file. Do not disable host-key checking.

After all GPUs have been released, reconcile the reservation:

```bash
uv run --no-sync -m experiments.lido.bench.rest_contact_campaign close generated/rest_contact_campaign_ledger.json JOB --allocation-seconds MEASURED_SECONDS --evidence SCHEDULER_RECORD
```

Pass every allocation interval if an operator made a manual restart. Do
not record zero for an unknown interval. Keep the reservation open until
the scheduler evidence is available.
