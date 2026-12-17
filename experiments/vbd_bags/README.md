# Bag pickup and paper folding with Newton VBD

These two standalone scripts use generated bags and the Newton solver in this checkout.
They print measurements and run without a viewer. The images below show a recorded run.

## Run both checks

Use [uv](https://docs.astral.sh/uv/) and a CUDA-capable GPU. Run from the repository root.

```bash
uv run --frozen python experiments/vbd_bags/pickup.py --all --check
uv run --frozen python experiments/vbd_bags/paper.py --check
```

## Lift a bag by its handles

![The original bag fell. The bag with finer handles and full-surface contact stayed in the grip.](pickup.jpg)

[The pickup script](pickup.py) adds 100 g across the bottom vertices of
[the carrier mesh](carrier.obj). Two pairs of 10 mm pads close to a 4 mm gap,
lift 100 mm, hold, lower the bag, then open and withdraw. All bag vertices move freely.

Only the combination of both changes kept the bag off the floor in this test.

1. Split edges in the grip region once. See `refine()` for how to share each new
   midpoint across neighboring triangles. The 330 mm height cutoff is specific to this bag.
2. Set `enable_rigid_soft_full_surface_contact=True` on `newton.CollisionPipeline`.
   Use that pipeline to create contacts and call `pipeline.collide()` before each solver step.

| Handle mesh | Contact | Mean rise of the base at 1 s |
| --- | --- | ---: |
| Original | Vertex | 1.9 mm |
| Original | Full surface | 3.0 mm |
| Finer | Vertex | 2.0 mm |
| Finer | Full surface | 68.2 mm |

These measurements come from one NVIDIA L40 run. Results vary slightly between runs.
The check first confirms that the original bag lost contact with the pads and touched
the ground. With both changes, the lowest point of the base must rise more than 25 mm
throughout the sampled hold (0.55–1 s). The mean rise must exceed 50 mm at 1 s.
All pads must be clear for the last six samples after release.

![Side view of the left handle at the end of the hold. The handle folds over one pad.](handle.jpg)

The handle folds over a pad during the lift. The test measures whether the bag stays
up and releases. It does not model tearing or a separate rigid package inside the bag.
For a different bag, check the pad positions, load and handle mesh against that scene.
For example, try a different added mass and move the pads 3 mm higher.

```bash
uv run --frozen python experiments/vbd_bags/pickup.py --load-g 200 --shift-mm 3
```

Use `--save-dir <directory>` to save a NumPy archive per case with vertex positions
at 60 Hz, triangle indices and measurements.

## Keep a bend after releasing a paper bag

![After three seconds, the elastic bag has straightened and the other bag still bends near the rim.](paper.jpg)

[The paper script](paper.py) starts with a 60° bend spread over a 48 mm band.
It holds the lower 235 mm fixed and releases the top in zero gravity.
The rim starts 45.43 mm from its unbent position.

| Rest shape update at release | Mean rim offset after 3 s |
| --- | ---: |
| None (elastic) | 0.60 mm |
| Edge angles only | 0.60 mm |
| Triangle stretch only | 23.93 mm |
| Both | 23.93 mm |
| Unbent control | 0.00 mm |

For this fold, changing the triangle rest shapes made the difference.
Before building the model, `set_fold()` updates `builder.tri_poses` for stretch
beyond a log strain limit of 0.05. It can also update `builder.edge_rest_angle`
for angle changes beyond 15° per edge. These limits are example values.

This approach requires a known folded shape. It changes the rest shape once.
It does not accumulate new creases as the bag moves. The rim offset measures
how far the top stays bent, not the sharpness of a crease.
