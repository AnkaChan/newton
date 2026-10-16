# Equilibrium coverage in the saved training setup

Date: 2026-10-16. Source audit at `74a74583c`.
This note records findings, not an approved training or architecture plan.
No training, new model, frozen run, or GPU job was used for this audit.

## Answer

The saved setup has many opportunities to see bodies placed at rest. It
does not explicitly supply or count verified equilibrium states. The
available evidence cannot tell us how many training queries were actually
near equilibrium. This is a credible data gap, not proof of the sole cause.

The primary checkpoint records these settings:

| Setting | Saved value | Meaning |
|---|---:|---|
| `static_scene_fraction` | 0.10 | Probability of a scene with zero initial motion, undeformed bodies, and held pins. |
| `resting_body_fraction` | 0.30 | Target probability that a free body starts in a resting placement in an ordinary scene. |
| `pre_roll_max_steps` | 300 | Maximum random number of physical steps before a training window. |
| `pre_roll_queries` | 4 | Learned solver queries per pre-roll step. |
| `candidate_noise_prob` | 0.50 | Probability of perturbing a body's initial query candidate. |

These are sampling settings, not measured training-query proportions. A
static scene overrides the ordinary resting fraction. Body counts, the
curriculum, scene replacement, and query budgets also affect exposure.
The saved settings do not establish the complete history of inherited
weights.

## Resting placement does not establish force balance

`scenes_v5.py` places an undeformed resting body at the contact clearance.
Its bottom contact samples start at zero penetration. On the ground, the
normal penalty force is then zero, while gravity is not zero. The sampler
expects the body to settle through a small compression. Static scenes
remove initial velocity and deformation fields; they do not solve this
force balance.

`runner.py` advances each eligible scene for a random pre-roll length with
the current learned solver. This is not a solve to a residual tolerance.
The guards check failure, not equilibrium. A pre-roll may reach a nearly
balanced state, but the recorded summaries do not count such states.

`train.py` uses the energy objective in `validation.local_objective`, with
an energy-increase penalty. The inspected path has no separate verified
equilibrium pool or explicit zero-correction target. Residual logging does
not establish equilibrium coverage. Training differentiates one query at
a time. It does not backpropagate a rest-drift loss through the full physical
rollout. The saved candidate-noise range is 0.01 to 0.10 cells RMS.

## Why the supported control matters

The separate [supported control](rest_contact_equilibrium_audit_20261016.md)
has verified nodal balance. Its contact force balances the 14.715 N weight.
Its normalized nodal residual is 2.85e-15. The unchanged model still proposes
a shape change there. This gives a concrete example where no correction is
the right answer.

The current network also has no structural zero-output rule at zero
residual. It retains shape, contact, material, and history inputs. Its
learned correction size need not shrink with the physical residual. The raw
direction can be zero, so this is not a claim that zero output is impossible.
Better data may reduce the bias; the current architecture does not guarantee
that it disappears.

## Direction for the next design

Prioritize verified equilibrium coverage before choosing a repair. Useful
data would include the loaded support state, small perturbations around it,
and controls with real motion. Vary support geometry, material, and load on
separate development scenes. Keep all frozen benchmark scenes out of training.

Cover two distinct query states: the balanced candidate itself, and the
normal gravity predictor that must return to that balance. Zero velocity
alone must never become the label for zero correction. A moving body can
also have a solved incremental state that needs no further solver correction.

The user's network-level direction supersedes the pending L1 step-size
probe as the next focus. No L1 probe ran. A training change still needs a
separate proposal because this campaign excludes training and fine-tuning.
No new equilibrium tolerance or benchmark criterion is introduced here.

## Evidence

- Checkpoint: `globalnorm_trans_cool80.pt`, saved epoch 85, source
  `c5266b1cf4625e0af9b70b1e5cf007a8a4ec9f2d`.
- Checkpoint SHA256:
  `46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
- Sampler: `scenes_v5.py`, resting-placement and static-scene construction.
- Pre-roll: `runner.py`, `_pre_roll_length` and `_pre_roll`.
- Objective: `train.py` and `validation.py`, `local_objective`.
- Output rule: `features.py`, `network.py`, `global_translation.py`, `step.py`.
- Detailed source audits: `generated/rest_contact_equilibrium_design_20261016/`.
