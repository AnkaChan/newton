# Manual: how to run the NeIO demos

This manual covers two sets of runs:

- **The nine NeIO scenes** (`scenes.py`): rigid bodies, deformables and their coupling, made for NeIO.
- **Newton's examples** (`python -m newton.examples ...`): the example runs unchanged; only its solver is replaced by
  `SolverNeIO`.

Each run can open a viewer window, or write a video with its numbers. All commands run from the repository root.

## 1. Setup

You need Linux, an NVIDIA GPU with CUDA, and `uv`. The demos were tested on CUDA only.

```bash
git clone git@github.com:AnkaChan/newton-neio.git
cd newton-neio
git checkout ankac/neio-port-impl
uv sync --extra dev --extra torch-cu12
uv pip install imageio-ffmpeg        # only for videos; it brings its own ffmpeg
```

- The three checkpoints are in the branch, under `experiments/neio-reference/checkpoints/`. No download is necessary.
- A video run on a machine without a display needs `Xvfb` on the path. The runner starts it by itself.
- Do not run `uv sync` again after the `uv pip install` line: it removes `imageio-ffmpeg`. `uv run` keeps it.

Check the installation (19 tests, about one minute):

```bash
uv run --extra dev --extra torch-cu12 -m unittest experiments.neio.tests.test_neio
```

The commands below start with `python -m`. Write `uv run --extra dev --extra torch-cu12 -m` or `.venv/bin/python -m`
in its place.

## 2. The nine NeIO scenes

| Scene | Kind | Content |
|---|---|---|
| `rigid_chain` | rigid | Six links on revolute joints with alternating axes. No contact. |
| `box_stack` | rigid | Five free boxes fall onto each other and come to rest. |
| `chain_on_ground` | rigid | A chain of six capsules on ball joints falls on the ground. |
| `cloth_hang` | deformable | A cloth of 1089 particles, held along one edge, swings down. No contact. |
| `cloth_sphere` | deformable | A cloth of 2401 particles drapes over a fixed sphere. Self-contact is on. |
| `tet_drop` | deformable | Two tet blocks fall on the ground: 30 kPa and 600 kPa. |
| `cloth_on_boxes` | coupling | A cloth falls over two free boxes and a free ball. |
| `box_on_soft` | coupling | A rigid box of 0.8 kg falls on a soft tet block. |
| `grasp` | coupling | A driven gripper closes on a soft tet cube and lifts it. |

Open a window (runs until you close it; writes no files):

```bash
python -m experiments.neio.demos.record box_stack neio30 --show
```

Write a video, the trajectory and the numbers into a folder:

```bash
python -m experiments.neio.demos.record box_stack neio30 out/scenes
```

The second argument is the arm:

| Arm | Solver |
|---|---|
| `neio10`, `neio30` | `SolverNeIO` with 10 or 30 iterations |
| `vbd` | `SolverVBD` with 30 iterations (compliant ALM). A reference for the look |
| `neio30_split` | NeIO, 30 iterations, one normalisation group per articulation and per deformable |
| `neio30_velocity` | NeIO, 30 iterations, the iterate starts at `x + dt v` |
| `neio30_clear`, `neio30_keepscale` | NeIO, 30 iterations, another history option at the start of a step |

Options:

| Option | Effect |
|---|---|
| `--show` | Open the viewer window. No output folder, no files |
| `--seconds=S` | Length of the run. Default: the length of the scene (3 or 4 s) |
| `--no-video` | Write the numbers and the trajectory only |
| `--eager` | No graph capture. Slower; use it to debug |
| `--rigid=rigid_e`, `--rigid=rigid_c` or `--rigid=rigid_two_scales` | Checkpoint of NeIO rigid. Default `rigid_e` (270,000 steps, reads the last three iterations). `rigid_c` (80,000 steps) is the checkpoint of the first results page. `rigid_two_scales` (40,000 steps) comes from a training with a wider stiffness range and with damping |

All 27 main runs, or the 28 ablation runs, in one call (a run that has a result is skipped):

```bash
experiments/neio/demos/run_scenes.sh out/scenes main        # or: ablation
```

## 3. Newton's examples with NeIO

The runner takes an example of `newton.examples` as it is. Where the example constructs `SolverVBD`, it gets a
`SolverNeIO` with the same iteration count. The scene, the time step, the substeps, the controls and the camera are the
example's own. An example that has no `SolverVBD` path cannot run with NeIO.

Open a window:

```bash
python -m experiments.neio.demos.newton_examples cloth_hanging neio --show
python -m experiments.neio.demos.newton_examples cloth_hanging newton --show      # the example as it ships
```

Write a video and the numbers:

```bash
python -m experiments.neio.demos.newton_examples cloth_hanging neio out/examples --frames=300
```

The second argument is the arm: `newton` (nothing is changed) or `neio`.

Some examples select their solver with an argument. Arguments of the example go after `--`:

```bash
python -m experiments.neio.demos.newton_examples basic_joints neio --show -- --solver vbd
```

Options:

| Option | Effect |
|---|---|
| `--show` | Open the viewer window. No output folder, no files |
| `--frames=N` | Number of frames at 60 per second. Default 240; with `--show`: until the window is closed |
| `--iterations=N` | Iterations of `SolverNeIO`. Default: the iteration count of the example |
| `--tag=NAME` | Name of the result files. Default: the arm. Use it with `--iterations` to keep both results |
| `--no-video` | Write the numbers and the trajectory only |
| `--rigid=rigid_e`, `--rigid=rigid_c` or `--rigid=rigid_two_scales` | Checkpoint of NeIO rigid, as above |
| `--contact-law=cubic` or `quadratic` | Contact law of `SolverNeIO`. Default `cubic` |
| `--initialization=inertia-full` or `inertia-velocity-only` | Start of the iterate. Default `inertia-full` (as `SolverVBD`); `inertia-velocity-only` is `x + dt v`, as the checkpoints trained |
| `--group-by=world` or `split` | Normalisation group. Default `world`; `split` is one group per articulation and per deformable |
| `--history=carry`, `clear` or `keep_scale` | Optimizer history at the start of a step. Default `carry` |

The `neio` arm does not change the scene of the example. Every model parameter stays as Newton ships it: margins,
contact stiffness, friction, materials, masses, time step. What differs is on the solver side:

- Options of `SolverVBD` that `SolverNeIO` does not have are dropped. The result file lists them under
  `dropped_options`.
- NeIO runs with one normalisation group per world.
- Joints are a plain penalty with the stiffness values that the example gives `SolverVBD`; `SolverVBD` treats them as
  hard joints.

The examples of the batch are listed in `newton_examples.txt`, one per line with its frame count and its arguments:

| Kind | Examples |
|---|---|
| Rigid | `basic_joints`, `basic_shapes`, `basic_urdf`, `basic_conveyor`, `newton_cradle`, `balance_bird`, `domino_spiral` (all with `-- --solver vbd`), `vbd_rigid_rigid_contact` |
| Cables (rigid) | `cable_twist`, `cable_pile`, `cable_y_junction`, `cable_bundle_hysteresis`, `cable_plectoneme`, `cable_twist_buckling`, `cable_cross_slide_table` |
| Deformable | `cloth_hanging`, `cloth_bending`, `cloth_twist`, `cloth_rollers`, `cloth_stiff_material_hanging`, `cloth_stiff_material_stretch`, `softbody_hanging`, `softbody_gift`, `softbody_dropping_to_cloth` |
| Coupling | `rigid_soft_contact` (with `-- --solver vbd`), `vbd_dat_rigid_soft`, `vbd_soft_rigid_contact`, `vbd_soft_rigid_mix_contact`, `vbd_gripper_soft_grid`, `proxy_joint_gripper`, `cloth_franka`, `softbody_franka`, `cloth_poker_cards` |

The whole batch: three runs per example (`newton`, `neio` with the example's iterations, `neio30` with 30
iterations). A run that has a result is skipped.

```bash
experiments/neio/demos/run_newton_examples.sh out/examples                       # all examples of the list
experiments/neio/demos/run_newton_examples.sh out/examples my_jobs.txt 2         # your list, 2 runs at a time
```

Status of each example: see section 6.

## 4. What a run writes

For a run `<name>` with arm `<arm>`, the output folder gets:

| File | Content |
|---|---|
| `<name>_<arm>.mp4` | The video, 960 x 540, 60 frames per second |
| `<name>_<arm>.json` | The numbers of the run |
| `<name>_<arm>.npz` | `particle_q` and `body_q` of every frame |
| `<name>_<arm>.log` | Console output (batch scripts only) |

Numbers in the `.json` file:

| Key | Meaning |
|---|---|
| `failed_at_frame` | `null`: the run reached the end. A number: the first frame with a value that is not finite or is above 1 km |
| `particle_error_left_percent_median`, `body_error_left_percent_median` | NeIO only. For every time step: gradient norm at the final iterate, divided by the gradient norm at the first iteration, in percent. Median over the steps. 100 means no progress. Lower is better |
| `..._p90` | The same, 90th percentile |
| `particle_gradient_end_median`, `body_gradient_end_median` | The final gradient norm [N], median over the steps |
| `ms_per_step` (scenes), `ms_per_frame` (Newton examples) | Wall time. The first frame is excluded |
| `captured` | The steps ran as a replayed CUDA graph |
| `rigid_checkpoint` | The checkpoint of NeIO rigid, when the model has bodies that NeIO integrates |

## 5. Build the results page

```bash
python -m experiments.neio.demos.site out/scenes page/
```

The page builder reads the results of the nine scenes and writes `page/index.html` with one combined video per scene.

The page of the Newton examples, one combined video per example (as shipped, NeIO with the example's iterations, NeIO
with 30 iterations):

```bash
python -m experiments.neio.demos.site_examples out/examples page_examples/
```

## 6. Status of the Newton examples

<!-- STATUS -->
Recorded on 2026-11-25 with `run_newton_examples.sh`, NeIO rigid checkpoint `rigid_e`, the scenes of the examples
unchanged. "Ran to the end" means no value left the finite range; it does not mean a correct motion. Read the last
column. The notes come from the end frames of the videos.

| Example | NeIO, the example's iterations | NeIO, 30 iterations | What the videos show |
|---|---|---|---|
| `basic_joints` | ran to the end (2 it) | ran to the end (30 it) | 2 iterations: one link hangs off its joint. 30 iterations: as the shipped run. |
| `basic_shapes` | ran to the end (5 it) | ran to the end (30 it) | Both NeIO runs throw the shapes around; the shipped run keeps them where they land. |
| `basic_urdf` | blow-up at 0.47 s (2 it) | ran to the end (30 it) | 2 iterations: blow-up. 30 iterations: the quadrupeds stand as in the shipped run. |
| `basic_conveyor` | blow-up at 0.10 s (1 it) | ran to the end (30 it) | 1 iteration: blow-up. 30 iterations: the belt carries the bodies as in the shipped run. |
| `newton_cradle` | ran to the end (10 it) | ran to the end (30 it) | Both NeIO runs swing as the shipped run. |
| `balance_bird` | ran to the end (10 it) | ran to the end (30 it) | Both NeIO runs balance the bird. With 10 iterations it has turned on the cone at the end. |
| `domino_spiral` | ran to the end (10 it) | ran to the end (30 it) | Both NeIO runs topple the spiral as the shipped run. |
| `vbd_rigid_rigid_contact` | ran to the end (15 it) | ran to the end (30 it) | Both NeIO runs keep the bodies in the box; the capsule ends at another place. |
| `cable_twist` | ran to the end (5 it) | ran to the end (30 it) | Both NeIO runs are close to the shipped run. |
| `cable_pile` | ran to the end (5 it) | ran to the end (30 it) | Both NeIO runs throw the pile out of view. |
| `cable_y_junction` | ran to the end (5 it) | ran to the end (30 it) | Both NeIO runs let the junction sag flat; the shipped run holds its shape. |
| `cable_bundle_hysteresis` | ran to the end (5 it) | ran to the end (30 it) | Both NeIO runs are close to the shipped run. |
| `cable_plectoneme` | ran to the end (20 it) | ran to the end (30 it) | Both NeIO runs form the loop; it is larger than in the shipped run. |
| `cable_twist_buckling` | ran to the end (10 it) | ran to the end (30 it) | Both NeIO runs are close to the shipped run. |
| `cable_cross_slide_table` | blow-up at 0.08 s (5 it) | ran to the end (30 it) | 5 iterations: blow-up. 30 iterations: as the shipped run. |
| `cloth_hanging` | ran to the end (10 it) | ran to the end (30 it) | 10 iterations: the cloth is thrown up and twists. 30 iterations: it hangs, crumpled at the ground. |
| `cloth_bending` | ran to the end (10 it) | ran to the end (30 it) | Both NeIO runs keep the folds; the sheet comes to rest in another pose. |
| `cloth_twist` | ran to the end (4 it) | ran to the end (30 it) | Both NeIO runs twist the cloth; 4 iterations leave a rough surface. |
| `cloth_rollers` | ran to the end (12 it) | ran to the end (30 it) | Both NeIO runs keep the cloth on the rollers. |
| `cloth_stiff_material_hanging` | ran to the end (10 it) | ran to the end (30 it) | Both NeIO runs crumple the stiff cloth; the shipped run hangs flat. |
| `cloth_stiff_material_stretch` | ran to the end (20 it) | ran to the end (30 it) | Both NeIO runs match the shipped run. |
| `softbody_hanging` | ran to the end (10 it) | ran to the end (30 it) | Both NeIO runs match the shipped run. |
| `softbody_gift` | ran to the end (15 it) | ran to the end (30 it) | Both NeIO runs keep the stack; it rests in another pose. |
| `softbody_dropping_to_cloth` | ran to the end (10 it) | ran to the end (30 it) | The block bounces off the cloth to another place in each run. |
| `rigid_soft_contact` | ran to the end (10 it) | ran to the end (30 it) | Both NeIO runs are close to the shipped run. |
| `vbd_dat_rigid_soft` | ran to the end (8 it) | ran to the end (30 it) | 8 iterations: only the ball stays on the cloth. 30 iterations: the cloth holds the bodies. |
| `vbd_soft_rigid_contact` | blow-up at 0.25 s (15 it) | blow-up at 0.27 s (30 it) | Both NeIO runs blow up. |
| `vbd_soft_rigid_mix_contact` | ran to the end (15 it) | ran to the end (30 it) | Both NeIO runs are close to the shipped run. |
| `vbd_gripper_soft_grid` | ran to the end (5 it) | ran to the end (30 it) | 5 iterations: the sheet leaves the view. 30 iterations: the sheet stays flat. |
| `proxy_joint_gripper` | ran to the end (30 it) | ran to the end (30 it) | Both NeIO runs hold the soft body between the fingers. |
| `cloth_franka` | ran to the end (5 it) | ran to the end (30 it) | The robot is not integrated by NeIO here. The cloth folds in both NeIO runs. |
| `softbody_franka` | ran to the end (5 it) | ran to the end (30 it) | The robot is not integrated by NeIO here. The soft body is moved in both NeIO runs. |
| `cloth_poker_cards` | ran to the end (10 it) | ran to the end (30 it) | 10 iterations: the cards stay in a pile at the block. 30 iterations: the cards scatter. |

Counts: 29 of 33 runs reach the end with the example's iteration count, 32 of 33 with 30 iterations.

Make this table again from a results folder:

```bash
python -m experiments.neio.demos.site_examples out/examples --status-table
```
<!-- /STATUS -->

## 7. Use NeIO in your own script

See `experiments/neio/README.md` for the constructor call and the options of `SolverNeIO`.

## 8. Limits to know before you run

- The band length of the cubic contact law for body-body contact is a solver default (`rigid_contact_band`, 5 mm in
  metres). A scene in another length unit needs that argument in its own unit.
- A model must be coloured (`builder.color()`), as for `SolverVBD`. NeIO does not read the colours.
- Scenes must start without deep overlap: the cubic contact force grows with the square of the overlap.
- A captured step is 15 to 30 times faster than an eager one. An example that does not capture its step runs slowly.
- Timing numbers from a shared GPU are noisy.
