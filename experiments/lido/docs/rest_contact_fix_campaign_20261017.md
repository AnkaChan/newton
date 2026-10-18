# NIO rest-contact fine-tuning campaign

Date: 2026-10-17. Status: seven fine-tuning variants evaluated. No accepted fix.

Anka authorized fine-tuning and autonomous work. OSMO was unavailable from
this session, so the runs used claimed local GPUs. No push occurred. The
primary checkpoint and frozen benchmark inputs remain unchanged.

## Findings

The network can propose motion at a balanced state. Both learned outputs
need attention: the shape field and the body translation. A zero net body
force does not prove that every node is balanced. Opposite nodal forces can
cancel in the sum. The training targets therefore check the full native
residual of each fixed query objective, with the existing pinned constraints.
The later captured-state targets certify the stored fields in float64 and
report the fresh float32 residual separately. A residual certificate does
not by itself prove stable static rest. In particular, the coupled query
targets carry an explicit failed static-stability label. These targets do
not convert force size into a displacement limit. This matters for stiff
materials.

At the measured norms, normalization makes radial shrinkage a weak route
to zero. Each head normalizes a raw direction and uses a positive
exponential length. The learned length can still reduce motion. Reducing
a large raw norm has almost no effect on the normalized direction. The
network can represent zero shape and translation through zero in both raw vectors,
with the matching centroid used in fusion. The architecture does not
require those vectors at balance. V5 private raw norms remain hundreds to
thousands of times above the normalization epsilon. Its better private
target errors did not produce stable rest.

Physical rest is also more than a zero update at one query. Each physical
step at static gravity balance starts at the gravity predictor. The network
must return to the balanced position in eight queries, with the physical
contact history kept consistent. A small persistent error becomes
velocity and changes the next step. V3 showed a coherent sideways bias in
G01. Its first query added about 24 micrometers in one local direction even
though the net native lateral gradient was below 1e-10 N. Later queries did
not remove that bias.

The existing training path did not certify its resting placements as
balanced states. This campaign added native solved targets, nearby states,
gravity predictors, mixed bodies, coupled contacts, and physical trajectory
samples. These improved private errors in several trials. Coverage remains
limited. Active training uses only four physical steps per draw. The frozen
accuracy rollouts use 300 steps. The coupled solved pool has nine training
groups and one private group. These gaps are risks, not proven sole causes.

One small runtime defect is fixed. Fusion used a different centroid
calculation from the learned target. Rounding could move a body even when
both proposed updates were exactly zero. Both paths now use the same
centroid. Focused CPU and GPU tests preserve exact zero. This repair alone
does not stop learned motion. See the
[fusion record](rest_contact_fusion_identity_20261017.md).

## Trials

All candidates restart from the unchanged primary weights. Each candidate
has its own saved checkpoint. No intermediate checkpoint was selected by
benchmark score. No frozen scene or accuracy state was used for training.

| Trial | Main change | Rest result | Decision |
|---|---|---|---|
| V1 | Explicit equilibrium and nearby-query targets | G01 travel grew to 5.630 mm; no full suite | Reject |
| V2 | Mixed-body supervision | 0/12 quick scenes passed | Reject |
| V3 | Four-query supervision with coupled and incremental targets | 0/12; G01 travel reached 1953.599 mm | Reject |
| V4 | Head-only tuning and larger physical trajectory data | 0/12; all six ground paths worsened | Reject |
| V5 | All-parameter tuning with explicit raw-zero loss | 0/12; G01 travel reached 42.822 mm | Reject |
| V6A | Persistent radial zero-loss signal | 0/12; G01 travel reached 22.507 mm | Reject |
| V6B | V6A plus normalized active-output preservation | 0/12; G01 travel reached 25.300 mm | Reject |

The rest rows use the unchanged quick scorer. Its COM travel allowance is
0.125 mm over the scoring second. The primary-plus-fusion G01 comparison
measured 1.205 mm. The primary and all six candidates with a complete rest
suite failed all 12 raw quick scenes. V1 has only the separate failed G01
diagnostic.

Private query-chain evaluation uses eight queries. V4, V5, and V6 also train
with eight-query chains.

The V6 saved traces still show a shared local sideways bias across all four
G01 headings. Over the full two seconds, local-x displacement is
1.874--2.242 mm for the primary, 54.695--54.958 mm for V5,
27.250--27.492 mm for V6A, and 34.016--34.421 mm for V6B. These are endpoint
displacements, not the scorer's cumulative travel in its one-second window.
The [saved-trace plot](../../../generated/rest_contact_fix_20261016/G01_v6_saved_trace_final.png)
keeps all four headings and every time step. The traces support coherent
drift, but they cannot assign it to one network head. Later corrections
change sign, so constant acceleration would be an incorrect model.

V6 did not reach the small-norm range of its output normalization. Across
the private pools, shape norms remain at least 932 times above epsilon.
Translation direction norms remain at least 118 times above epsilon.
The corresponding attenuation factors remain above 0.9999994 and
0.9999641. Mean learned log lengths also increase against V5. All 777
equilibrium updates in each V6 run hit the gradient clip. These observations
do not prove that the model cannot learn zero. They give little support
for another loss-weight change within the same short training recipe.
See the [paired final analysis](../../../generated/rest_contact_fix_20261016/pilot_v6_final_findings.md).

## Accuracy and speed

The [accuracy table](rest_contact_accuracy_campaign_table_20261017.md)
records every trial's force score and runtime beside its source-matched
baseline. Both V6 force passes exceed the 4.5% limit in both variants.
V6A scores 4.77381% / 4.51144%. V6B scores 4.73305% / 4.69866%.
All 192 states are present in each pass. V6A survives 12/12 rollouts but
fails penetration eligibility in scenes 6 and 10. V6B survives 11/12 and
fails eligibility. Its scene 0 ends at step 235; scene 10 also exceeds the
penetration limit. All failed rows remain in the result set.

V6A measures 128.072 ms per completed step. V6B measures 127.113 ms.
The paired runs share host CPU resources. V6B has only 3535 completed
steps, versus 3600 for V6A and the baseline. These values do not establish
a speed gain. Both runs pass the input, source, and checkpoint audits.
Both owners release their GPUs with no remaining work, by 04:28:05 UTC.
The unchanged gate is 4.5% remaining force after eight queries and 12/12
rollouts surviving. Official rollout eligibility also remains required.
The fresh primary-plus-fusion scores are 4.53505% for A1 and 4.48111% for
A2. The first score is above the literal 4.5% gate. Do not round it into a
pass. All 12 primary-plus-fusion rollouts survive and remain eligible.
Their mean runtime is 129.064 ms per step.

Runtime comparisons must keep their limits. Several earlier runs shared
GPUs. Later runs used separate GPUs but sometimes overlapped on the host
CPU. A failed rollout also changes the set of timed steps. Raw differences
under these conditions do not prove a speed gain or a small regression.

## Code checks

The pinned V6 source passes all 81 equilibrium CPU tests. Its eight new
loss-form tests failed before the change. Scoped source hooks pass.
Eight GPU fusion cases preserve exact zero for mixed boxes and voxels,
both float32 and float64, and both loop and batched solves. This verifies
zero-proposal fusion. It does not verify learned zero outputs at balance.

The final full `uvx pre-commit run -a` check ran in an isolated clone.
It still fails on existing note-file lint and formatting, plus spelling
findings in old notes and `osmo_dispatcher_status.md`. No changed report
caused those failures. Hook edits stayed in the isolated clone. Other
agents' files in the shared workspace remain untouched. The full log is
`generated/rest_contact_fix_20261016/final_reports_precommit_all.txt`.
All scoped hooks pass for the five final reports. Their local links resolve.
The scoped log is `generated/rest_contact_fix_20261016/final_reports_precommit_scoped.txt`.

## Frozen benchmark status

The frozen manifest SHA256 is
`8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e`.
The primary checkpoint SHA256 is
`46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
The approved scorer SHA256 is
`a6fae9097b401dfdaa25093414680bcce4696bbe238f60b8adea42d439c4a28a`.
Before-and-after audits use `rest_contact_inputs`. All reported final
candidate evaluations pass these audits. The final campaign audit also
passes, with all 12 scenes, 23 free bodies, and 24 interfaces unchanged.
Its record is `generated/rest_contact_fix_20261016/final_frozen_inputs_20261017.json`.

Formal status remains `inputs_not_ready`. The reference mapping, physical
feasibility review, convergence evidence, repeat policy, and complete suite
certificate are still missing. The initial O-scene audit explicitly does
not certify mechanical stability. O-scene falls are raw observed failures.
They alone do not prove a network-only cause. The ground-scene drift and
accuracy failures already reject the current candidates.

No raw report awards a formal pass. The benchmark scenes, inputs,
thresholds, timing, and score windows stay frozen.

## Records and next decision

Code and small reports are committed locally on
`ankac/learned-instrinic-solver`. Checkpoints, data, traces, and logs stay
under `generated/rest_contact_fix_20261016/`. The run sources are pinned in
separate local branches. Other agents' note changes stay untouched.

The conservative budget charges all four GPUs continuously from 23:50 UTC
on 16 October. It reaches 20 GPU-hours at 04:50 UTC on 17 October. Every new
job must fit its whole cap before that stop. This is an upper bound, not a
claim of measured use or of retroactive allocation reservations.

The last GPU owner released at 04:28:05.004595 UTC. Charging all four GPUs
through that release gives an upper bound of 18.539 GPU-hours. All campaign
GPU work has stopped. The final process check found no active GPU compute
process. The budget and claim records remain under the generated directory.

The V6 comparison tests a specific loss mechanism. It does not add a force
gate or establish a universal zero-update guarantee. Both final candidates
fail rest and accuracy requirements. No candidate replaces the primary.
No full rest run is justified by the failed quick results.

The remaining budget does not fit another complete training and evaluation
cycle. This campaign stops with the failure evidence preserved. The next
structural study is documented below. It has not been implemented or run.

One proposed next direction is a
[residual-conditioned learned operator](rest_contact_residual_operator_study_20261017.md).
It would make a whole contact group's zero native free-DOF residual give
zero correction. It would not imply independent body zero while a contact
neighbor is active, or a fixed point of the full physical step. This study
is not implemented or run. Its accuracy, stability, and cost remain open.

Detailed records:

- [Initial plan and cause audit](rest_contact_fix_plan_20261016.md).
- [V1--V3 evaluation](rest_contact_fix_evaluation_20261017.md).
- [Primary-plus-fusion accuracy](rest_contact_primary_fusion_accuracy_20261017.md).
- [V4 rest](rest_contact_pilot_v4_raw_evaluation_20261017.md) and
  [V4 accuracy](rest_contact_v4_accuracy_20261017.md).
- [V5 rest](rest_contact_pilot_v5_raw_evaluation_20261017.md) and
  [V5 accuracy](rest_contact_v5_accuracy_20261017.md).
- [V6 fixed recipe](rest_contact_finetune_pilot_v6_20261017.md).
- [V6 rest and physical results](rest_contact_pilot_v6_raw_evaluation_20261017.md).
- [V6 accuracy and speed](rest_contact_v6_accuracy_20261017.md).
- [Separate segmented-sum issue](rest_contact_segmented_sum_numeric_note_20261017.md).

The segmented-sum issue has a CPU reproducer. It has no runtime change in
this campaign. It is a possible source of small-body diagnostic errors.
It does not explain the homogeneous G01 drift by itself.

Follow-up on 18 October: the
[equilibrium data and error audit](rest_contact_equilibrium_error_audit_20261018.md)
compares the same held-out targets before and after each pilot. Most trials
reduce those errors, sometimes by more than 99%, despite failed physical
rest. The short pilots have no intermediate held-out convergence curve.
Their failures do not establish that longer fine-tuning cannot work.
