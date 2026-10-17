# NIO equilibrium pilot v2

Date: 2026-10-17. Status: preparing the second fixed pilot.

The first pilot reduced mean held-out equilibrium motion by 7.8 times. It
did not learn a stable fixed point. Its mean eight-query error was still
`0.001259` cells. For small input changes, error grew from `9.11e-5` to
`7.65e-4` cells after eight queries. These independent checks justify stronger
near-equilibrium supervision.

The first frozen G01 diagnostic also failed. Travel rose from 1.177–1.201 mm
with the primary to 5.573–5.630 mm with pilot v1. Support loss fell, but it
still exceeded the limit. This is not a successful fix. The complete accuracy
and rollout checks remain in progress. Keep this failed candidate and its
results.

## Changes fixed before the second run

Start again from the unchanged primary checkpoint. Keep the same architecture
and inference path. Select the final checkpoint after 8192 updates. Keep
AdamW, the `3e-6` initial learning rate, cosine decay, and active replay from
pilot v1. Reduce the rest displacement floor from `1e-3` to `1e-5` cells.
This makes the remaining small bias costly. It does not convert force into
displacement.

For each supervised query, choose the original single-body pool or the new
mixed-body pool with equal probability. Keep the equal split between
supervised queries and active replay queries. Thus half of all updates still
preserve active behavior. Do not train on benchmark scenes or states.

Each mixed group has 2, 4, or 8 independent bodies. Use common cell size,
time step, and energy units. Rebuild real contact and certify each body's
residual in the combined batch. Place bodies far enough apart to prevent
body contact. Include all-balanced queries and queries with only one body
perturbed. This tests whether global attention can leave balanced neighbors
still. Keep separate training and held-out seed namespaces.

Add larger independent boxes and vary contact damping. The original small
pool has 1–8 cells and zero contact damping. It cannot establish coverage for
larger supported bodies. Record the exact new size and material distribution
in the generated dataset manifest before training.

This second pool still lacks coupled body-contact equilibria. It does not
prove the requirement for every contact. Building a supported stack needs a
joint native solve and a separate stability certificate.

## Gates

Use the same frozen and reference-free gates as pilot v1. Report runtime per
physical step beside the primary. Keep all failure rows. Do not accept quiet
motion if nearby queries stall or active accuracy falls. Report per-body
motion in mixed checks so scene averages cannot hide a moving neighbor.

The primary's fresh A1 force result is 4.54684677%, and A2 is 4.50577860%.
Both differ slightly from the historical values. The stated 4.5% target and
the fresh baseline comparison remain separate. No threshold has changed.

## Prepared data and execution

The new pool contains 224 training bodies and 56 held-out bodies in 48 and
12 groups. No source seed crosses the split. All groups passed float64
certification. No target was rejected or replaced. Body sizes reach 64 cells.
Contact damping ratios are 0, 0.05, 0.2, and 0.5. The data hash is
`e96b85321d16c1c96e089cf909fd491de4e0e3ae20e7232de6712678c7ed4cad`.

The maximum native per-body residual is `7.69e-10` in float64. After float32
conversion it is `2.58e-4` in the common force unit. These are approximate
float32 equilibria. A large force error in a stiff material does not imply
a large position error. The loss still uses the independently solved
position target.

A four-update integration check completed on local GPU 2. The full run then
started from the primary weights with the settings above. Keep its output
under `generated/rest_contact_fix_20261016/finetune_pilot_v2/`.

Other local jobs briefly shared claimed GPUs during the accuracy checks and
training. Do not kill those jobs. Repeat speed checks on idle GPUs before
making a speed acceptance claim. The first complete primary rollout check
survived 12/12 scenes but failed the full eligibility check: maximum predictor
penetration was 4.958885 radii; maximum committed penetration was 2.926675
radii. Keep both values and the original gate.
