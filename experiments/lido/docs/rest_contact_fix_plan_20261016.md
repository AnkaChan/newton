# NIO rest-contact fix plan

Date: 2026-10-16. Revised: 2026-10-17 after Anka's feedback.
Status: **fine-tuning pilot approved on 2026-10-17**.

Anka first requested a plan before implementation. After review, she asked:
“yes, that sounds much better; can you try by fine tuning?” She then approved
OSMO to speed up fine-tuning. These instructions authorize
the fine-tuning pilot, its data generation, implementation, and evaluation.
They also authorize OSMO for this work. No mechanism below is a verified fix.

The main question is now whether the network learns equilibrium from its
training states and objective. Anka wants the network itself to produce
near-zero updates at balance. An external residual gate can be a diagnostic
or safeguard. Passing with that gate alone would not satisfy this requirement.

First audit the training exposure, loss, and output parameterization. Develop
a separate proposal for verified equilibrium and near-equilibrium data and
explicit supervision of both learned outputs. Force magnitude alone is not a
displacement scale. Preserve the inference-time ideas below as optional
controls, with their stiffness and coupling limits stated explicitly.

## 1. Scope and present state

Use the assigned branch `ankac/learned-instrinic-solver`. Preserve other
agents' changes. Follow [repository rules, section 8](repository_content_rules.md).
The live remote is `lido` (`newton-nio`). Never push to `lido-old`.
Local fine-tuning and OSMO are now authorized. Any push still needs Anka's
explicit approval. OSMO jobs must not push reports or checkpoints to Git.
Use a pinned source archive and separate output storage for this pilot.

Read the [handoff](rest_contact_benchmark_handoff_20261016.md),
[execution record](rest_contact_execution_v1.md),
[freeze contract](rest_on_contact_benchmark_freeze_v1.md), approved scorer
records, reference proposals, and the maintained `bench/rest_contact_*.py`
paths. The frozen definition takes precedence over older selection rules.

Preserve these identities:

| Item | SHA256 |
|---|---|
| Frozen manifest | `8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e` |
| Primary checkpoint | `46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b` |
| Approved scorer source | `a6fae9097b401dfdaa25093414680bcce4696bbe238f60b8adea42d439c4a28a` |

Checkpoint path:
`generated/rest_contact_preview_20261016/checkpoints/globalnorm_trans_cool80.pt`.
Keep its bytes and saved configuration unchanged.

Before the change of order, the initial input audit passed. It also passed
after one small primary-weight GPU probe. That probe used an independent
force-free fixture, not a frozen benchmark scene. A CPU regression check
also reproduced the defect with a deliberately biased test network.
No frozen rest run or fresh reference-free accuracy run was started.

Two draft evaluation wrappers and a draft test file were created before the
change of order. They have been withdrawn from the source tree. They and
their two draft notes remain in ignored storage at
`generated/rest_contact_fix_20261016/withdrawn_drafts/`. No solver code,
scorer, frozen input, or checkpoint changed. No commit, push, OSMO job, or
training run occurred. The claimed local GPU was released.

## 2. Cause hypotheses and evidence

### H1. The shape proposal has no equilibrium invariant — confirmed in code

The primary checkpoint uses `gradient_input=local`,
`correction_direction=global_norm`, `global_norm_source=translation`,
`translation_mode=lognorm`, and `translation_cells=all`.

[`features.node_features`](../features.py) keeps shape, inertial offsets,
material and contact data, and query history when the physical residual is
zero. It normalizes gradient and history channels. Residual magnitude is
also an input, but it is not a compulsory output scale.

[`Net._forward`](../network.py) normalizes the shape field by its body RMS.
[`Step.query`](../step.py) multiplies that field by `exp(log_norm)`. A finite
log norm gives a positive scale. Learned biases, geometry, and history can
therefore produce shape motion at zero or very small residual. A zero raw
direction can give zero motion, but the architecture does not require it.
The direction normalization has a nonzero epsilon. It is continuous and
returns zero at a zero raw direction. Thus exact zero output is representable;
the positive exponential length does not make it impossible. Whether the
parameterization makes near-zero outputs difficult to learn remains open.

### H2. The translation head can add its own drift — confirmed in code

`Step.learned_centroid_target` uses a learned direction and exponential
length. It does not multiply the primary checkpoint's translation by the
physical translation residual. [`Fusion.fuse`](../fusion.py) enforces the
requested centroid and fits the shape proposal. Fusion does not test force
balance. Its linear solve can return zero for zero inputs; the learned
inputs are the issue identified so far.

C0 replaces the rigid shift after shape fusion. It still runs the head that
supplies the shape norm. C0 therefore cannot, by itself, make the full
equilibrium state invariant. See the [C0 record](rest_contact_c0_status_20261016.md).

### H3. History and physical time integration can sustain the error — supported

`Step.commit` stores the accepted update as query history. `Step.advance`
turns the physical position change into velocity. Biased updates can thus
affect later features and the next inertial target. The global translation
module also mixes body slots. A check only on one head or one scene-wide
residual is insufficient for an individual balanced body.

The separate effects of history, normalization, and contact coupling have
not yet been measured. The code establishes possible feedback paths, not
their relative contribution on each frozen scene.

### H4. Balanced training queries may be underrepresented — plausible, unmeasured

The current [`scenes_v5.py`](../scenes_v5.py) sampler uses “resting” to mean
a flat placement with zero initial motion and deformation. At ground contact
clearance, an undeformed body's normal penalty load is initially zero while
gravity remains active. The placement must settle; it is not a verified
nodal equilibrium. Static scenes also use placements rather than a solve to
force balance.

[`SceneRunner._pre_roll`](../runner.py) advances the current learned solver
for a random number of steps. Its guards detect failures; they do not certify
equilibrium. `Step.prepare` starts each step at the inertial target and can
apply candidate noise, including in static scenes. No separate pool of
verified equilibrium queries appears in the inspected training path.

[`train.py`](../train.py) optimizes
[`validation.local_objective`](../validation.py) for one query at a time.
That objective uses scaled energy and an energy-increase penalty. It can
penalize a spurious equilibrium update when that state is sampled. It has no
explicit zero-update term for verified equilibrium, and the commits detach
the trajectory. The current training path does not backpropagate a rest-drift
loss through several physical steps. Logged rest bias is a diagnostic.

The loss divides energy by `max(abs(E_before), floor)` under its default
scale mode. The floor includes material and contact terms and, when enabled,
a body-weight work scale. Small drift can therefore have a small normalized
cost. This is a weighting hypothesis to measure, not proof that the energy
objective cannot teach equilibrium.

The source supports a possible coverage or weighting gap. It does not show
the actual fraction of balanced training queries, the effect of inherited
weights, or which cause dominates. Sampling percentages are not equilibrium
exposure measurements. Historical removed probes are not new evidence here.

Material information already enters the network through dimensionless
conditioning channels in [`units.conditioning`](../units.py), including
elastic, inertial, damping, and contact groups. Do not assume that stiffness
is absent. Audit whether the network uses that information correctly.

### Existing empirical evidence

The primary-weight GPU probe used a small undeformed body with zero gravity,
zero velocity, and no contact. Float32 evaluation left a residual of about
`5.28e-7` in solver units. This is a near-equilibrium check, not an exact
zero-residual proof or a contact benchmark result.

| Path | Residual before query 1 | Residual after query 8 | Shape update RMS at query 8 [cells] |
|---|---:|---:|---:|
| B0 | `5.28e-7` | `0.10914` | `0.005297` |
| C0 | `5.28e-7` | `0.11106` | `0.005355` |

C0 kept the stored centre of mass fixed in this probe. It did not stop the
shape error. The first B0 query also produced a learned rigid shift of about
`7.30e-6` cells in length.

Evidence: [probe data](../../../generated/rest_contact_fix_20261016/equilibrium_probe.json),
[initial input check](../../../generated/rest_contact_fix_20261016/input_check_initial.json),
and [post-probe input check](../../../generated/rest_contact_fix_20261016/input_check_after_probe.json).

The separate CPU regression used known nonzero heads and stale history.
At physical residual below `1e-10`, the maximum corner change was `0.15830`
cells for B0 and `0.019799` cells for C0. The new invariant assertions failed
before any solver implementation. Algebraic contact tests also failed when
the stored residual was set to zero. Those manufactured tests do not prove
that their contact geometry was in physical equilibrium. See
[the saved log](../../../generated/rest_contact_fix_20261016/tests_before.txt).

## 3. Required invariant

Let `g_b` be the solver's full native physical residual at the current
candidate on body `b`, with pinned corner rows removed. This includes
inertia, elasticity, damping, and contact. It agrees with the consistent
query-local objective's gradient at its base. Refreshed contact loads and
weights do not imply one fixed scalar objective across all candidates.
Let `d_b` be the full proposed corner
displacement after fusion and any physical translation correction.

For finite, valid inputs, require:

```text
g_b = 0  =>  committed_query_displacement_b = 0
```

Apply this per body, including pinned and free bodies, ground contact,
body contact, and mixed scenes. Other bodies and stale query history must
not defeat it. Also require the displacement to tend to zero as the residual
tends to zero. An exact-zero branch alone gives no useful near-zero bound.

Zero net force or torque is not enough: internal shape forces can remain.
Low velocity is not enough: a stationary body can need a physical response.
Do not use a speed mask, the frozen motion threshold, or a learned rest label
to decide that a body is balanced.

This is a query invariant. It does not freeze physical time. `prepare` starts
at the inertial target `Y`, which can differ from a supported equilibrium
position under gravity. Eight queries must still return a stable physical
state. Conversely, a body in valid free motion can have zero query residual
at `Y`; leaving that candidate fixed must preserve its physical motion.

Invalid proposals must remain visible. Do not hide NaNs or inversions with
a zero multiplier. Refresh derivatives at the actual accepted coordinates.
History must record the actual committed update.

## 4. Main investigation: learn equilibrium and the needed correction

Near a stable equilibrium, the local correction satisfies approximately

```text
H_eff delta_x = -r
H_eff = inertia + elastic + damping + contact curvature
```

This is a local model, not a claim that one Hessian describes all contact
changes. The same residual can need very different corrections in a soft
direction and a stiff direction. Large balanced loads also need no update.
The network should learn the material- and contact-dependent correction,
including its zero value at balance.

The mass-only denominator in the original gate does not represent elastic
or contact curvature. Since its scale is clamped to `[0, 1]`, it cannot
directly enlarge a learned step. It can still leave an excessive step
unchanged, suppress a useful step, or stall. Separate shape/translation scales
can also disturb their coupled response and interbody momentum cancellation.
These are reasons to keep the gate as a controlled diagnostic, not to claim
it teaches equilibrium.

Proposed order, after the required approvals:

1. **Measure training exposure.** Distinguish static placement, low speed,
   and verified full nodal balance. Count the actual query inputs, not just
   scene labels. Break coverage down by stiffness, contact type, pinning,
   candidate noise, and history. This measurement has not been run.
2. **Construct independent balanced and near-balanced data.** Verify balance
   against NIO's native equations, with consistent positions, inertia,
   velocities, contact pairs, loads, and slip anchors. Include ground contact,
   stacks, unequal masses, mixed held/free bodies, and a wide stiffness range.
   A Newton state under a different contact law is not automatically a valid
   zero-update target for NIO. Use no frozen benchmark scene or trajectory.
3. **Cover the neighborhood of balance.** Preserve a subset of verified
   equilibrium candidates without added noise. Add separate perturbations
   across small displacement scales. Include stiff cases with substantial
   residual but small required correction, and soft cases with comparable
   residual but larger correction. Check these targets with mechanics rather
   than a raw-force threshold or the learned model's own resting trajectory.
4. **Train the actual outputs to vanish at balance.** Propose an explicit
   displacement-space penalty on the emitted shape-mode correction and the
   learned centroid shift for verified equilibrium examples. Check the fused
   nodal update as well. This prevents fusion or an external gate from hiding
   a nonzero learned proposal. A zero target must not require taking `log(0)`.
   On perturbed examples, retain a physics-consistent energy objective or
   verified correction targets; do not demand zero merely because speed is low.
   Use outputs that retain their derivative graph. `out.residual` describes
   the input query, while returned force gradients, update history, and
   `batch.last_translation` are detached diagnostics. Adding these values to
   a loss would not train the intended update. `out.cand_after - batch.x.detach()`
   retains a displacement graph; direct head terms would need their graph
   preserved explicitly. A force-based training loss needs separate derivative
   work and a measured training cost.
5. **Retain active-state training.** Keep impacts, deformation, free motion,
   and existing dynamic cases in the mix. Compare balanced-state bias and
   response to a real small load. A general tendency to emit zero is a failure.
   Assess several-query and physical-step persistence with both clean and
   valid nonzero histories. Decide separately whether a short differentiable
   rollout objective is needed; the current code trains one query at a time.
6. **Separate the causes in later ablations.** Compare data-only changes,
   objective-only changes, and their combination with the same architecture.
   Keep the current head as the first control, since it can represent zero.
   Consider an architecture change only if these results justify it. A
   learned bounded compliance operator could provide a structural zero at
   zero residual while accounting for stiffness; a scalar force multiplier
   cannot replace that material-dependent map.

This is a training-design direction, not a launch specification. Mixture
weights, equilibrium certification tolerances, target generation cost,
training budget, and stopping rules need a concrete reviewed proposal before
execution. Do not generate data, alter the trainer, or train weights yet.
The original primary checkpoint remains an unchanged baseline. Any approved
new model must have separate files and a separate identity.

Near-zero predictions on held-out equilibria would be evidence of learned
behavior. They would not prove a universal exact-zero theorem. If an exact
structural guarantee is required in addition, state and test it separately.
For a training-based fix, run the learned proposal with C0, S0, and any new
external gate disabled when claiming the network has learned equilibrium.
Use the same frozen rest, accuracy, rollout, and speed gates below.

## 5. Optional inference-time controls

This ranking compares the cost and invariant of the original inference-time
ideas. It no longer sets the main research priority. None establishes that
the network has learned equilibrium. All new switches would start off by
default. They would not change the saved architecture.

| Rank | Candidate | Zero-residual guarantee | Main cost and risk |
|---|---|---|---|
| 1 | Per-body residual-work scale on the full proposal, alone and after C0 | Algebraic zero for every finite proposal; also bounds the update by the physical residual | Two body reductions and scaling. A poor learned direction can stall. Mass gives weak curvature information for stiff contact. |
| 2 | Per-body residual-norm cap on the full proposal, alone and after C0 | Algebraic zero and a continuous residual bound | Similar low cost. It keeps uphill directions and does not prove energy decrease. |
| 3 | Physical residual correction with a symmetric positive-definite approximate inverse; use the learned proposal to help choose the direction | An update of the form `-P g`, with `P` uniformly bounded near zero residual, vanishes with the residual | Needs a local invariant for each body and protection against vanishing corrections. Assembly, solve, or step control can hurt speed and eight-query accuracy. |
| 4 | Residual-controlled proposal plus a bounded consistent-objective check | The residual control supplies the invariant; a stationary query needs an explicit success path | Extra physics/objective work. Contact coupling and failed searches need honest failure records. |
| Later only | Subtract a second proposal evaluated with neutral residual channels | Identical full proposals cancel at exact zero if every input and state mutation is matched | About one extra network evaluation; likely too costly. Neutral-input consistency and numerical cancellation need proof. |

### Rank 1: residual-work scale

Use normalized corner masses as a positive diagonal matrix `M_b`. Solver
time units have `dt = 1`. Exclude pinned rows. Define:

```text
w_b = -g_b^T d_b
q_b = d_b^T M_b d_b
a_b = clamp(w_b / q_b, 0, 1), with a_b = 0 when q_b = 0
accepted displacement_b = a_b d_b
```

For finite values, Cauchy-Schwarz gives:

```text
||a_b d_b||_(M_b) <= ||g_b||_(M_b^-1)
```

Thus exact zero residual gives exact zero mathematical displacement. Small
residual bounds the displacement. A useful proposal can retain scale one.
The implementation would act after the full C0 correction, if enabled, and
before the final energy/gradient pass. No later correction may add motion
to a body held by this invariant.

This is not a full Newton step or a proof of finite-step energy descent.
An uphill or orthogonal proposal gets scale zero even when `g_b != 0`.
Record that case and its residual. Persistent nonzero-residual stalling
disqualifies the mechanism as a fundamental fix, even if COM travel is small.
Do not rename this case equilibrium or omit it from the evidence.

### Rank 2: residual-norm cap

Use `a_b = min(1, ||g_b||_(M_b^-1) / ||d_b||_(M_b))`, with a defined zero
case. Apply it to the same full displacement. It has the same norm bound
without rejecting a direction solely from its work sign. It may preserve
more of the trained solver away from equilibrium. It can also let a biased
or uphill update continue. This needs the same full evaluation as rank 1.

### Ranks 3 and 4: physical correction and proposal checks

A symmetric positive-definite residual operator offers a descent direction
for nonzero residual. Its upper eigenvalue bound must remain finite as the
residual tends to zero. A lower bound or an explicit stagnation check must
prevent false rest at nonzero residual. It must include shape degrees of
freedom. Translation alone cannot meet the requirement.

Use a body-local operator or retain the final per-body residual gate. A
coupled inverse can move a zero-residual body in response to another body;
it does not by itself satisfy the stronger per-body invariant in this plan.
Keep pins exact and use the scene's common physical units. Any approximate
stiffness must have a justified positive bound and must not be tuned to a
frozen-scene result.

A secant scale from a trial residual is another option. It adds at least one
force evaluation. A per-body secant denominator can be negative due to
cross-body coupling, even for a positive-definite whole-scene Hessian.
Refreshed contact weights and friction loads also change the comparison.
Do not use a negative denominator to turn an uphill proposal into a step.

The current S0 uses a consistent lagged objective and tries scales
`1, 1/2, 1/4, 1/8`. It requires strict decrease. At exact zero motion it
reports search failure. Retaining the base state through this failure is
**not** a successful equilibrium solve. A later variant would need a genuine
residual-based stationary success path and a physical fallback or explicit
failure for nonzero-residual stalls. Keep the current S0 unchanged as a
control. See [its objective contract](rest_contact_s0_objective_v1.md).

C0 and S0 remain useful comparison controls, but neither guarantees a
successful full equilibrium step on its own. CS has both limits. Projection
onto the residual direction alone also needs an amplitude bound: direction
alignment by itself does not make the update vanish as the residual shrinks.

## 6. Evaluation after approval

### A. Establish identity and a valid run path

Check `nvidia-smi` before each local allocation. Use the requested claim:

```bash
source /home/horde/Code/AI-Docs/Envs/scripts/gpu-claim.sh nio-rest-fix-astra
```

Use an exclusive claim for timing. Do not displace other users' jobs. Formal
four-worker timings require four available GPUs. A serial or partial local
diagnostic cannot establish the frozen four-GPU wall-time result.

Before and after every execution, save this check under
`generated/rest_contact_fix_20261016/`:

```bash
uv run --no-sync -m experiments.lido.bench.rest_contact_inputs \
  --bundle generated/rest_contact_benchmark_v1_freeze_20261016 \
  --checkpoint generated/rest_contact_preview_20261016/checkpoints/globalnorm_trans_cool80.pt
```

Also pin the solver revision, runtime source, dependencies, approved scorer,
checkpoint configuration, device, and initial-state identities. Keep source
fixed during each paired comparison. Input hashes alone do not prove the
correct execution path or physical qualification.

**Runner defect found during reading:** frozen `protocol.json` requires
`fusion_solver: auto` and `fusion_batched: true`. `run_frozen_scene` currently
constructs `Step(net, **options)`, whose default is `Fusion(batched=False)`.
CUDA multi-group batches can therefore use a different factorization path,
rounding, and runtime. No complete qualified result from this runner exists
in the handoff. No correction has been made here.

After approval, isolate this correction from solver changes. Record the
exact diff and source hashes, preserve v1, and notify Anka after the correction
and before using its results. Then run B0 and candidates through the same
explicit frozen backend. Do not change the frozen bundle or silently relax
an initial-state mismatch on GPU.

### B. Check the invariant before expensive comparisons

Add focused regression tests that fail with B0 and pass with the candidate.
Use independent small fixtures. Cover exact zero, shrinking residual,
stale history, mixed balanced/unbalanced bodies, exact pins, loaded contact,
coupled unequal masses, and nonfinite attempted proposals. Include supported
equilibria whose full nodal residual is independently checked.

Separate manufactured zero-gradient contract tests from physical equilibrium
tests. Test free fall, real frictionless sliding, and a small applied load so
that suppression of valid motion cannot pass as stability. Check repeat query
and physical-step behavior. Check both CPU and CUDA paths. Do not use a
COM-only assertion to certify shape invariance.

If Anka approves the optional gate experiment, compare B0, C0, S0, and CS as
controls where relevant. Test rank 1 with and without C0. Record residuals,
proposed and committed shape/translation, scales, and stalls. A failed gate
does not automatically authorize a more costly mechanism. Report the reason
and return to the cause evidence. Do not run a broad parameter search on
frozen trajectories. Do not add a tolerance derived from the pass limits.

### C. Frozen rest measurements

Keep all 12 scenes, 23 free bodies, 24 support interfaces, and 10
support-relative traces. Preserve geometry, initial state, contact data,
materials, pins, seeds, compact pairs, eager float32 inference, deterministic
physics, and the approved float64 measurements.

| Requirement | Frozen value |
|---|---|
| Physical time step | `1/300 s` |
| Network queries per physical step | 8 |
| Quick duration | 600 steps |
| Quick scoring window | Steps 301–600; anchor at 300 |
| Full duration | 3,600 steps |
| Full settling gate | Steps 301–600; anchor at 300 |
| Full scoring window | Steps 601–3,600; anchor at 600 |
| Cumulative 3D COM travel | At most 0.125 mm in 1 s; 1.25 mm in 10 s |
| Missing support | At most 10 ms per expected interface in each window |
| Quick wall time | Target 600 s; hard cap 1,200 s |
| Full wall time | Hard cap 3,540 s |

Measure world COM travel and travel relative to each expected object support.
Use every committed state. Do not smooth, add a dead band, reset a trajectory,
select only quiet bodies, remove a failure, or replace a scene. Preserve all
invalid-query and committed-state rules, including nonconvergence. A timeout
or missing output remains visible. Keep the existing fixed worker assignment
and shared deadlines for a complete four-GPU invocation. Retain the 20
allocated GPU-hour campaign cap from the execution record. Count local GPU
development toward that cap, with separate local-use rows. Record the earlier
probe honestly; do not claim zero usage or infer an extra uncapped budget.

Run complete quick comparisons for each candidate that survives the invariant
screen. Select a candidate only when all scene metrics and validity checks
pass, and the separate accuracy and speed evidence is acceptable. Then run
full B0 and the selected candidate. If none passes, report failure and the
next supported hypothesis. Do not call a partial or quick result a full fix.

**Qualification remains pending.** The scorer choices and support patches are
approved. The Newton mapping and physical qualification/repeat policy are not.
Reference convergence and the full suite certificate are absent. Review
[the mapping](rest_contact_reference_mapping_v1.md) and
[qualification proposal](rest_contact_reference_qualification_proposal_v1.md)
as separate decisions; this plan does not silently approve their values.

After plan approval, raw diagnostic measurements can reuse
`FrozenNioSceneScorer` and `run_committed_trace`. They must retain
`status: inputs_not_ready` and `reference_qualification_pending` while showing
the raw `metrics_status`. Do not fabricate a certificate or bypass the formal
runner's check. A formal benchmark pass needs the complete qualified
certificate. Physical feasibility, Newton convergence, and NIO performance
remain separate facts. A Newton failure cannot excuse an NIO failure.

### D. Existing accuracy and rollout gates

Reuse `generated/benchmark_20261012/states` without changes. It has 192
reference-free states: 72/72/48 in the 8k/32k/128k classes. Its set hash is
`300d4aa178e1f21aedb0e5b7d891ea8f5784e0a2725f03345b43b572e1f5a193`.
Its manifest SHA256 is
`66cde45f3c56903afe0f333307d7bba83abf0c9280cbf22b793c6d76b670c2c8`.

Use the existing Tier A and Tier B code. Keep eight queries. A1 clears query
history; A2 retains driver history. Preserve both and all failure rows. Use
the existing equal-class mean of log force ratios, then exponentiate. An
arithmetic mean is a different metric. Keep existing eligibility checks and
paired scene-level statistics.

The historical primary result is stored at
`generated/benchmark_20261012/combo_curve/L2combo_globalnorm_trans_s73-comboall-e80/`.
Its exact A1 remaining force is `4.540699671%`; A2 is `4.495265890%`.
Thus the quoted **4.5%** is rounded. Report the exact value beside the new
result. Use 4.5% as the candidate target and also compare with a fresh B0.
Report a literal 4.5000% comparison and the historical/fresh baseline
comparison separately. Do not silently loosen the target because B0 rounds
to 4.5%. Flag a material regression under the existing paired statistics.

Require **12/12 rollouts to survive** in the existing quick Tier B cohort:
12 8k scenes, 300 physical steps each, eight queries per step. Keep its
survival, residual, deformation, and other eligibility rules unchanged.
Report penetration and momentum diagnostics too. This is a different scene
set from the 12 frozen rest scenes. Passing one does not replace the other.

### E. Speed and selection

Run fresh B0 and every measured variant on the same hardware and execution
settings. Report per-scene and aggregate seconds per physical step next to
B0. Report attempted and completed step counts, total wall time, and the
relative cost. Retain the cost of a failed attempt; early failure is not a
speed improvement. Keep setup separate from steady execution. Include
prepare/advance and required
validity checks; name the timing scope. Also show rest scorer/trace overhead
separately. A rejected query still costs time.

Use device synchronization or CUDA events at timing boundaries. Warm up on
separate state copies, without adding queries or steps to the scored runs.
Setup, warm-up, trace output, and teardown still count inside the original
invocation's wall-time and allocation budget. They do not get a new clock.
Do not compare an eager candidate with a compiled B0. Record concurrent GPU
load; a contaminated timing is unresolved evidence.

The historical Tier B value is about `128.49 ms/step` on an L40. It is the
sum of scene wall times divided by 3,600 steps. It includes `prepare`, metrics,
and first-use work. Label it rollout wall time. Label any new solver-only
timing separately and use the same scope for B0 and candidates. The historical
value is context only, not a fresh paired baseline.
No fresh speed value is available from this investigation.

Proposed engineering review trigger: a repeatable increase above 5% in
complete-run time per step. This is a proposed interpretation of “no
significant regression,” not a frozen benchmark threshold. Also show each
scene so that an aggregate cannot hide a large cost on contact-heavy scenes.
A candidate above this trigger needs Anka's decision; do not claim that it
meets the speed requirement. The rank-1 control adds no network or force pass,
but its cost still needs measurement. Data or loss changes that retain the
architecture need no extra inference pass; any trained candidate still needs
fresh timing because its trajectories and contact counts can change.

## 7. Risks and stop conditions

- A full-residual invariant is necessary but does not prove convergence in
  eight queries or rest over 3,600 steps.
- An external gate does not establish that the network learned equilibrium.
  Report the raw learned shape and translation outputs separately.
- Force magnitude alone does not set displacement. A mass-only scale omits
  elastic and contact curvature, even though the inputs use normalized units.
- More static placements do not guarantee more balanced training queries.
  The coverage gap and effect of loss weighting still need measurement.
- An explicit equilibrium loss can bias the network toward zero everywhere.
  Keep active-state accuracy and true load-response checks mandatory.
- The frozen COM metric does not detect all pure rotation or internal shape
  motion. Keep separate shape and residual diagnostics for Anka's requirement.
- Small float32 residuals can reflect rounding. Any numerical stationary
  allowance needs an independent error argument, not a fit to quiet scenes.
- C0 can improve COM drift while shape bias remains. A full-update scale can
  also weaken a useful C0 correction. Measure them both separately and together.
- A zero scale at nonzero residual can hide poor convergence in a motion-only
  view. Keep stall counts and full residual traces. Do not accept false rest.
- Per-body reductions preserve the local invariant, but contacts couple the
  bodies. Per-body acceptance is not a proof of whole-scene energy descent.
- The current fixed pair list can miss new contacts within a query sequence.
  None of these proposals changes detection, slip anchors, or contact law.
- S0's strict decrease rule rejects stationary queries. Its float64 trials
  may also exceed the speed budget. Do not weaken its failure report to win.
- Missing reference approval or a failed initial-state identity keeps the
  formal benchmark unresolved. It does not permit a scene or threshold change.

Any optional inference test must report its exact accuracy, rest, stall, and
speed evidence. Anka subsequently approved the revised data/training pilot.
Its concrete first run is recorded in
[the pilot record](rest_contact_finetune_pilot_20261017.md).
Do not train on the frozen scenes or their trajectories.

## 8. Deliverables and approval boundary

After approval, keep small cause notes, exact solver changes, regression
tests, and result tables under `experiments/lido/`. Keep logs, traces,
withdrawn drafts, and large artifacts under
`generated/rest_contact_fix_20261016/`. Preserve other agents' files. Commit
only this task's files at local milestones. Before each later code commit,
prove the regression fails without the fix and run the required checks,
including `uvx pre-commit run -a`, without overwriting shared work.

Each short status note will give: cause finding, mechanism, frozen rest
status and coverage, A1/A2 force result, rollout survival, and milliseconds
per step beside B0. Use **not measured** where evidence is absent.

Current status: cause evidence exists. Anka approved fine-tuning and OSMO.
Implementation and evaluation are now in progress. No fix is verified yet.
See the pilot record for fresh results and remaining limits.
