# Saved rest-benchmark video comparison

Date: 2026-10-18. No new model query, solver run, or training run.
The videos replay the saved two-second quick benchmark states on the CPU.
No candidate is an accepted fix.

Open the [video comparison](https://ankachen.com/artifacts/nio-rest-contact-comparison-20261018/index.html).

## What the comparison shows

There is no overall best fine-tuned model. All six candidates with full
quick results failed all 12 scenes. The page therefore offers three named
comparisons. These choices do not change the frozen benchmark or define
a new official rank.

| Candidate | Reason to show it | Saved rest coverage |
|---|---|---|
| V4 | Lowest mean, median, and worst ground travel among the six full candidates | All 12 scenes |
| V6B | Lowest mean and worst travel across all 12 scenes among those candidates | All 12 scenes |
| V1 | Only fine-tuned candidate to pass both accuracy limits, survival, and eligibility | G01 only |

V4 still worsens every ground scene against its baseline. V6B's lower
all-scene travel reflects less severe object-scene motion. It does not
mean that V6B has the lowest ground drift. V1 has no full rest result.

The V4 and V6B pairs use primary weights with the fusion repair on the
left. Their inference source matches their candidate. The V1 pair uses
the older inference source on both sides. Every baseline uses the same
unchanged primary checkpoint bytes.

The page contains 25 paired videos. Both sides use the same physical
time and camera. Positions have their actual metre scale. Playback is
half speed. Each video samples 121 saved states, including both endpoints.
A fixed wide view covers the full recorded motion. Where needed, a
second fixed view shows the initial contact area. Object-only scenes
have no added floor. The render does not smooth or extrapolate motion.

Small drift is easier to see in the separate plots. These show cumulative
world COM travel from step 300 to step 600. They include every body.
Each plotted endpoint matches the corresponding saved score to less
than 1e-11 metres. The table also includes support-relative travel.
The plots do not replace the frozen score.

The page retains score failures, falls, support loss, and runtime.
The full-suite baseline shared GPU resources during the original runs.
The G01-only timing is also preliminary. These timings do not establish
a speed gain or a small regression. Formal qualification remains
`inputs_not_ready`; the object-scene falls alone do not prove a
network-only cause.

## Data and convergence clarification

V5, V6A, and V6B used five target pools. Their accepted training counts
were 48 single bodies, 48 separated groups, 92 moving-state query
objectives, 9 coupled groups, and 98 trajectory query objectives.
The coupled and trajectory targets do not certify stable physical rest.

Each run also used 192 fresh active scenes from the original procedural
generator. These contributed 6144 of 8192 optimizer updates. The other
2048 updates used the new target pools. Only 777 updates began at a
solved target and applied the direct zero-output loss.

This reused the original scene families. It did not repeat the full
original training procedure. Active replay used smaller scenes and
reset after four physical steps. Its loss matched the primary model's
proposals. The original energy-loss term had zero weight in V5 and V6.
See the [data audit](rest_contact_equilibrium_error_audit_20261018.md).

The next training run should measure fixed training and held-out subsets
at regular checkpoints. It should include long physical trajectories.
The existing pilots did not establish convergence. A plateau above the
required level means the method has stalled, not that the task is fixed.
Periodic long-horizon monitoring is still a proposal. See the
[criteria](rest_contact_long_horizon_criteria_20261018.md).

## Records

Generated files are under
`generated/rest_contact_fix_20261016/render_comparison_20261018/`.
The browser page is `index.html`. It links the videos, scores, data mix,
input checks, topology checks, and source hashes.

- `comparison_data.json`: 25 pairs, saved scores, and accuracy records.
- `training_data.json`: pool counts, sampling, and original-data limits.
- `render_records.json`: trace identity, geometry, camera, and video checks.
- `render_verification.json`: all 25 clips decode; all input identities match.
- `curve_records.json`: plot sources and score endpoint checks.
- `input_checks.json`: frozen input checks before and after rendering.
- `artifact_manifest.json`: published file identities.

Large files remain generated artifacts. No checkpoint or benchmark
input is edited. No push or OSMO job is part of this render task.

All 25 clips decode to 121 frames at 30 frames per second. No full-run
overview clips a recorded node. The paired initial geometry pixels match.
The page controls pass desktop and phone checks, with no horizontal page
overflow. Browser playback is checked. Frozen inputs pass before and
after rendering. Five focused renderer checks pass.

Scoped hooks pass for both changed documents. The full hook run still
fails on existing note-file lint, formatting, and spelling findings.
Those files remain unchanged in the shared clone. The full and scoped
logs are `render_precommit_all_20261018.txt` and
`render_precommit_scoped_20261018.txt` in the generated campaign directory.
