# NeIO: the Neural Intrinsic Optimizer on Newton

Stage 1: NeIO rigid, NeIO deformable and their coupling, inference only. Design: `notes/neio/neio.md`.

**How to run the demos and Newton's examples with NeIO: see the manual, [`demos/README.md`](demos/README.md).**

`SolverNeIO` runs the step of `SolverVBD`. The block solves of an iteration are replaced by one force pass and two
trained networks: `NeIORigid` for articulated rigid bodies and `NeIODeformable` for particles (cloth and tets). Both
checkpoints load unchanged.

## Use

```python
import newton
from experiments.neio import SolverNeIO

builder = newton.ModelBuilder()
# bodies, joints, shapes, cloth and tets as for SolverVBD; a scene made for SolverVBD needs no change
builder.color()  # needed by the inherited SolverVBD setup; NeIO does not read the colours
model = builder.finalize()

solver = SolverNeIO(
    model,
    iterations=10,
    rigid_optimizer_options={"checkpoint": "experiments/neio-reference/checkpoints/rigid_c/weights_80000.pt"},
    particle_optimizer_options={
        "checkpoint": "experiments/neio-reference/checkpoints/particle_local_iso_500k/weights_500000.pt"
    },
    collision_pipeline=newton.CollisionPipeline(model, soft_contact_gap=0.01),
)
state_0, state_1, control = model.state(), model.state(), model.control()
solver.step(state_0, state_1, control, None, dt)
```

`step` can be captured with `wp.ScopedCapture` to reduce Python launch overhead. The benefit depends on the scene
and inference mode.

## Options

| Where | Option | Values |
|---|---|---|
| solver | `initialization` | `"inertia-full"` (default: start at the inertial target, as `SolverVBD`), `"inertia-velocity-only"` (start at `x + dt v`, as the checkpoints trained) |
| solver | `contact_law` | `"cubic"` (default): `N = k p^2 / r`, the law the checkpoints trained with. `"quadratic"`: `N = k p`, the penalty of Newton's solvers. `k` is the stiffness of the model in both |
| solver | `rigid_contact_band` | band length of the cubic law for body-body contact [m], default `5e-3`; not a scene parameter |
| optimizer | `group_by` | NeIO rigid: `"articulation"` (default), `"world"`. NeIO deformable: `"deformable"` (default), `"world"`. The checkpoints trained with one group per world; on free bodies in contact that value is the robust one |
| optimizer | `history_at_step_start` | `"carry"` (default, as trained), `"clear"`, `"keep_scale"` |
| optimizer | `inference` | `"compiled"` (default, `torch.compile`), `"torch"` (eager), `"warp"` (experimental Warp FP32 CUDA inference) |

The opt-in `"warp"` mode uses the existing Warp installation for the network, feature construction, update guards,
and history. It adds no dependency. Torch loads the original checkpoint and builds topology and parameter views
once when the optimizer binds. The normal step keeps the optimizer computation in Warp. Explicit world resets
and optional convergence diagnostics still use Torch. Parameters and topology must remain fixed until the next
`bind`. Set `inference="warp"` in **both** optimizer option dictionaries for a coupled scene.

All arithmetic remains FP32. Reduction order differs from Torch, so the result is not bitwise identical. Small
pose differences can grow across steps, especially with stiff joint forces and persistent history. The default
mode is unchanged. The acceleration tests check checkpoint heads, applied updates, history windows and resets,
poses, convergence, active rigid-cloth contact, and captured steps.

Measure both paths on the same GPU with the same checkpoints and ten iterations:

```bash
uv run --no-sync -m experiments.neio.benchmark --inference torch --repeats 10 --samples 7
uv run --no-sync -m experiments.neio.benchmark --inference warp --repeats 10 --samples 7
uv run --no-sync -m unittest experiments.neio.tests.test_neio experiments.neio.tests.test_warp
```

The benchmark uses six dynamic articulated bodies and 1089 cloth particles. It reports median whole-step times
for eager execution and captured two-step replay, plus captured phase times. Both modes record convergence.
For a scene with both kinds of entity, the standalone optimizer phase times refer to the rigid optimizer.
Setup and first execution are reported separately from warmed timing; setup includes any uncached Warp JIT work.
Shared GPU or CPU load can change these measurements.

In the first acceleration pass on the shared L40 VM, two alternating Torch/Warp runs gave the following whole-step
medians (milliseconds):

| Scene | Torch eager | Warp eager | Torch captured | Warp captured | Captured speedup |
|---|---:|---:|---:|---:|---:|
| Six-body rigid chain | 23.103 | 5.648 | 2.303 | 0.749 | 3.07x |
| 1089-particle hanging cloth | 18.595 | 5.488 | 2.547 | 1.472 | 1.73x |

The caches were warm; these are not cold-start numbers. See [`acceleration_results.json`](acceleration_results.json)
for raw runs, commands, checkpoint hashes, setup times and limits. After 20 rigid steps at ten iterations, the
largest position-component difference from Torch was 0.59 mm and the largest rotation difference was 0.0020 rad.
Long trajectories are not guaranteed to track the Torch trajectory. A repeated Torch cloth run also differs due
to atomic force accumulation. Keep the reference mode when exact reproduction of its trajectory is required.

A separate run of the unchanged default `"compiled"` mode gave captured times of 2.138 ms (rigid) and 2.276 ms
(cloth). Warp is 2.85x and 1.55x faster than those results, respectively.

The second pass reuses recorded Warp launches for optimizer and force kernels. It updates changed arguments and
launch dimensions, including ping-pong states, controls and contact structures. It also combines rigid gradient
normalization and feature construction for up to 32 bodies, and uses tuned FP32 matrix tiles for particle batches
of at least 256 nodes. Larger rigid models and smaller particle batches retain their existing kernel paths.

Fresh alternating runs compare the first Warp implementation (`e812de1cb`) with the current implementation:

| Scene | Previous eager | Current eager | Previous captured | Current captured |
|---|---:|---:|---:|---:|
| Six-body rigid chain | 5.512 ms | 2.836 ms | 0.749 ms | 0.686 ms |
| 1089-particle hanging cloth | 5.433 ms | 3.302 ms | 1.472 ms | 1.411 ms |

This reduces eager time by 49% and 39%, and captured time by 8.4% and 4.1%, respectively. Checkpoints, FP32,
physics, ten iterations and convergence recording are unchanged. The second 20-step rigid comparison against
Torch measured 0.26 mm maximum position-component difference and 0.0018 rad maximum rotation difference. These
short-rollout measurements do not guarantee long-trajectory agreement. See
[`acceleration_round2_results.json`](acceleration_round2_results.json) for the raw runs and reproduction details.

Contact stiffness, damping and friction come from the model (`shape_material_*`, `soft_contact_*`). The contact force
starts where Newton's starts: at the contact surfaces as the model defines them (`shape_margin`, `particle_radius`,
`particle_self_contact_margin`). The cubic contact law `N = k p^2 / r` needs a band length `r`:

| Contact | Band length `r` |
|---|---|
| body-body | `rigid_contact_band`, a solver default of 5 mm (the value of the rigid checkpoint's training) |
| body-particle | `particle_radius + shape_margin` |
| self-contact | `particle_self_contact_margin` |

## Files

| File | Content |
|---|---|
| `solver.py` | `SolverNeIO`: the step, the force pass, the options |
| `optimizer.py` | `NeIOOptimizer` (registry and the five hooks), `NeIOStateData` |
| `network.py` | `NeIONetwork`, the group operations, `load_neio_checkpoint` |
| `learned.py` | what both optimizers share: graph, groups, history |
| `rigid.py`, `deformable.py` | `NeIORigid`, `NeIODeformable` |
| `kernels.py` | Warp kernels: element forces, cubic contact, body update, frame fit |
| `warp_network.py`, `warp_optimizer.py` | Opt-in FP32 tiled network and optimizer kernels |
| `benchmark.py`, `acceleration_results.json`, `acceleration_round2_results.json` | Reproducible timing harness and recorded measurements |
| `demos/` | nine demo scenes, the recorder, the runner for Newton's examples, batch scripts, the page builder; manual in `demos/README.md` |
| `tests/test_neio.py`, `tests/test_warp.py` | 20 reference tests and six acceleration tests |

## Tests and demos

```bash
uv run --extra dev --extra torch-cu12 -m unittest experiments.neio.tests.test_neio
uv run --extra dev --extra torch-cu12 -m experiments.neio.demos.record cloth_sphere neio10 <out_dir>
uv run --extra dev --extra torch-cu12 -m experiments.neio.demos.newton_examples cloth_hanging neio <out_dir>
uv run --extra dev --extra torch-cu12 -m experiments.neio.demos.site <results_dir> <page_dir>
```

The rigid checkpoints: `rigid_c` (80,000 steps) reads the last iteration; `rigid_e` (270,000 steps) reads the last
three iterations (`history_window` 3 in its config). `NeIORigid` takes the window from the checkpoint.
`rigid_two_scales` (40,000 steps of a training with a wider stiffness range and with damping) also has `rotation_unit`
"arc", `initial_scale_unit` "body" and `scale_split` in its config. `NeIORigid` then gives the network the torque
divided by the lever of the body (its radius of gyration) and takes the rotation step as an arc length at that lever;
the start step scale of a normalisation group is the config value times the mean radius of gyration of its bodies;
the scale head gives two values per group, one for the translation and one for the rotation.

The parity tensors under `experiments/neio-reference/parity/` were recorded once from the two source checkouts with
`experiments/neio-reference/make_parity_reference.py`.
