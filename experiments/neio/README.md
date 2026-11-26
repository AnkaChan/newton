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

`step` can be captured with `wp.ScopedCapture`; a captured step is 15 to 30 times faster than an eager one.

## Options

| Where | Option | Values |
|---|---|---|
| solver | `initialization` | `"inertia-full"` (default: start at the inertial target, as `SolverVBD`), `"inertia-velocity-only"` (start at `x + dt v`, as the checkpoints trained) |
| solver | `contact_law` | `"cubic"` (default): `N = k p^2 / r`, the law the checkpoints trained with. `"quadratic"`: `N = k p`, the penalty of Newton's solvers. `k` is the stiffness of the model in both |
| solver | `rigid_contact_band` | band length of the cubic law for body-body contact [m], default `5e-3`; not a scene parameter |
| optimizer | `group_by` | NeIO rigid: `"articulation"` (default), `"world"`. NeIO deformable: `"deformable"` (default), `"world"`. The checkpoints trained with one group per world; on free bodies in contact that value is the robust one |
| optimizer | `history_at_step_start` | `"carry"` (default, as trained), `"clear"`, `"keep_scale"` |
| optimizer | `inference` | `"compiled"` (default, `torch.compile`), `"torch"` (eager) |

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
| `demos/` | nine demo scenes, the recorder, the runner for Newton's examples, batch scripts, the page builder; manual in `demos/README.md` |
| `tests/test_neio.py` | 19 tests |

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
