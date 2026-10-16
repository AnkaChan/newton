# Rest-contact benchmark handoff

Date: 2026-10-16. Anka requested handoff and removal of the separate CPU
experiment work. Solver work stopped. This record is the starting point
for the next owner. No complete benchmark result or verified fix exists.

## Workspace and preserved inputs

- Worktree: `/home/horde/Code/Graphics/newton-working-copies/learned-instrinic-solver`.
- Branch: `ankac/learned-instrinic-solver`.
- Live remote: `lido`, repository `newton-nio`. Never push to `lido-old`.
- Last source milestone before cleanup: `567425b5059fe4157087502895bdae0e174a9683`.
- Frozen bundle: `generated/rest_contact_benchmark_v1_freeze_20261016/`.
- Original inputs: `generated/rest_contact_preview_20261016/scenes/`.
- Primary weights: `generated/rest_contact_preview_20261016/checkpoints/globalnorm_trans_cool80.pt`.
- Staged input archive: `generated/rest_contact_staging_20261016/inputs.tar`.

Read [the freeze contract](rest_on_contact_benchmark_freeze_v1.md) first,
then [the published freeze page](https://ankachen.com/artifacts/nio-rest-contact-benchmark-v1-freeze-20261016/index.html),
[the original specification](rest_on_contact_benchmark_plan.md), and
[the manifest](rest_on_contact_benchmark_v1_manifest.json).
The freeze supersedes older scene selection and replacement rules.

The fixed suite has 12 scenes, 23 free bodies, 24 support interfaces, and
10 support-relative traces. It uses eight network queries per physical
step, 600 quick steps, and 3,600 full steps. All input values, scoring
windows, thresholds, and failure rules stay fixed. Do not change them to
improve a result. Preserve the old bundle and record any proven bug fix
before relying on corrected results.

| Identity | SHA256 |
|---|---|
| Frozen manifest | `8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e` |
| Frozen zip | `b2dd2385c65ddacc2d7a7d8b8c37b425542addfe0218590689af9b70d7a4c4de` |
| Primary checkpoint | `46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b` |
| Scorer source identity | `a6fae9097b401dfdaa25093414680bcce4696bbe238f60b8adea42d439c4a28a` |
| Approved support patches | `48ee564a821cf7add4a955a13d5df4f04ff5b86e17d6f3629f2bff0f38097a22` |

Fresh handoff checks verify the frozen payload, local manifest, source
inputs, checkpoint, and scorer identity. `SHA256SUMS` covers 54 payload
files plus `MANIFEST.json`. These checks prove byte identity only.

Run the existing input check before and after future execution:

```bash
uv run --no-sync -m experiments.lido.bench.rest_contact_inputs \
  --bundle generated/rest_contact_benchmark_v1_freeze_20261016 \
  --checkpoint generated/rest_contact_preview_20261016/checkpoints/globalnorm_trans_cool80.pt
```

## Scorer and reference status

The scorer implements float64 COM travel, support-relative travel, support
loss, validity, and missing-data handling. Its approved semantics are in
[the proposal](rest_contact_scorer_proposal_v1.md) and
[the approval record](rest_contact_scorer_approval_v1.json).
Anka approved the scorer choices. She delegated the fall-event choice;
[the fall rule](rest_contact_fall_rule_v1.md) records that decision.
The proposal's old status text does not revoke that approval.

The following remain unresolved:

- [Newton mapping](rest_contact_reference_mapping_v1.md): not approved.
  Anka asked for an explanation; that was not approval.
- [Physical qualification and repeat policy](rest_contact_reference_qualification_proposal_v1.md):
  not approved for frozen use.
- Reference convergence and the complete suite certificate: not obtained.
- Complete frozen NIO measurements: not run.

Physical feasibility is independent of Newton. A Newton failure cannot
excuse a NIO failure. Keep all scenes visible when qualification fails.
The campaign remains `inputs_not_ready` until qualification is complete.

The maintained modules under `experiments/lido/bench/` are:

- `rest_contact_inputs.py`: byte identity.
- `rest_contact_scene.py` and `rest_contact_observations.py`: scene
  construction and committed-state observations.
- `rest_contact_metrics.py`, `rest_contact_support.py`, and
  `rest_contact_fall.py`: scoring.
- `rest_contact_reference.py`, `rest_contact_reference_run.py`,
  `rest_contact_reference_qualification.py`, and `rest_contact_certificate.py`:
  native reference mapping and qualification.
- `rest_contact_run.py` and `rest_contact_campaign.py`: NIO execution,
  output merge, deadlines, and budget records.

## GPU execution status

[The execution document](rest_contact_execution_v1.md) and
`experiments/lido/osmo/rest_contact.yaml.j2` are prepared, inactive files.
No OSMO job was submitted. This task spent no GPU allocation, ran no
training or fine-tuning, and pushed no commit.

The existing plan compares B0, C0, S0, and CS. C0 and S0 remain optional,
default-off solver prototypes. They are not a verified fix. Their ordinary
verification tests remain with the benchmark code. No separate CPU
experiment runner is needed to use the GPU framework.

Before launch, the next owner must resolve mapping and qualification,
verify OSMO access, pin the image and source, validate allocation-time
bounds, and provide durable output storage. The staged archive is an input
package, not a launch approval. Obtain Anka's explicit go before any GPU
job and her approval before any push. The campaign cap remains 20 allocated
GPU-hours. No training belongs in this campaign.

## Cleanup and ownership

Removed the separate CPU development probes, equilibrium scripts, timing
scripts, traces, generated data, generated reports, published copies, and
temporary validation clones. Removed the three CPU experiment summary
documents from the current tree. Git history was not rewritten.

Preserved the frozen bundle and preview evidence, primary checkpoint,
benchmark implementation and tests, reviewed scorer records, native
reference work, GPU execution files, and other agents' changes. The
proposed new CPU dataset was never generated. No replacement framework
was added.

`generated/rest_contact_handoff_20261016/` holds fresh verification and a
cleanup inventory. It contains handoff records, not solver experiments.
The next owner should use the verified benchmark and the user’s
instructions. Do not resume the removed CPU experiments or obsolete L1
proposal.
