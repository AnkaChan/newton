# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Build the page of Newton's examples with NeIO from the output of ``run_newton_examples.sh``.

    python -m experiments.neio.demos.site_examples <results_dir> <page_dir> [--status-table]

Each example gets one video with three panels that play in step: the example as it ships, NeIO with the example's
iteration count, NeIO with 30 iterations. ``--status-table`` prints the status of every example as a Markdown table
(for the manual) and writes no page.
"""

from __future__ import annotations

import html
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from .site import CSS, encode, number, panel_row

HERE = Path(__file__).resolve().parent
ARMS = ("newton", "neio", "neio30")
KINDS = (
    ("Rigid bodies", ("basic_", "newton_cradle", "balance_bird", "domino_spiral", "vbd_rigid_rigid_contact")),
    ("Cables (rigid bodies on cable joints)", ("cable_",)),
    ("Deformables", ("cloth_hanging", "cloth_bending", "cloth_twist", "cloth_rollers", "cloth_stiff", "softbody_")),
    ("Coupling", ("",)),
)
# What the end of each video shows. Written from the end frames of the recordings of 2026-11-25 with the scenes
# unchanged (rigid checkpoint rigid_e).
NOTES = {
    "basic_joints": "2 iterations: one link hangs off its joint. 30 iterations: as the shipped run.",
    "basic_shapes": "Both NeIO runs throw the shapes around; the shipped run keeps them where they land.",
    "basic_urdf": "2 iterations: blow-up. 30 iterations: the quadrupeds stand as in the shipped run.",
    "basic_conveyor": "1 iteration: blow-up. 30 iterations: the belt carries the bodies as in the shipped run.",
    "newton_cradle": "Both NeIO runs swing as the shipped run.",
    "balance_bird": "Both NeIO runs balance the bird. With 10 iterations it has turned on the cone at the end.",
    "domino_spiral": "Both NeIO runs topple the spiral as the shipped run.",
    "vbd_rigid_rigid_contact": "Both NeIO runs keep the bodies in the box; the capsule ends at another place.",
    "cable_twist": "Both NeIO runs are close to the shipped run.",
    "cable_pile": "Both NeIO runs throw the pile out of view.",
    "cable_y_junction": "Both NeIO runs let the junction sag flat; the shipped run holds its shape.",
    "cable_bundle_hysteresis": "Both NeIO runs are close to the shipped run.",
    "cable_plectoneme": "Both NeIO runs form the loop; it is larger than in the shipped run.",
    "cable_twist_buckling": "Both NeIO runs are close to the shipped run.",
    "cable_cross_slide_table": "5 iterations: blow-up. 30 iterations: as the shipped run.",
    "cloth_hanging": "10 iterations: the cloth is thrown up and twists. 30 iterations: it hangs, crumpled at the ground.",
    "cloth_bending": "Both NeIO runs keep the folds; the sheet comes to rest in another pose.",
    "cloth_twist": "Both NeIO runs twist the cloth; 4 iterations leave a rough surface.",
    "cloth_rollers": "Both NeIO runs keep the cloth on the rollers.",
    "cloth_stiff_material_hanging": "Both NeIO runs crumple the stiff cloth; the shipped run hangs flat.",
    "cloth_stiff_material_stretch": "Both NeIO runs match the shipped run.",
    "softbody_hanging": "Both NeIO runs match the shipped run.",
    "softbody_gift": "Both NeIO runs keep the stack; it rests in another pose.",
    "softbody_dropping_to_cloth": "The block bounces off the cloth to another place in each run.",
    "rigid_soft_contact": "Both NeIO runs are close to the shipped run.",
    "vbd_dat_rigid_soft": "8 iterations: only the ball stays on the cloth. 30 iterations: the cloth holds the bodies.",
    "vbd_soft_rigid_contact": "Both NeIO runs blow up.",
    "vbd_soft_rigid_mix_contact": "Both NeIO runs are close to the shipped run.",
    "vbd_gripper_soft_grid": "5 iterations: the sheet leaves the view. 30 iterations: the sheet stays flat.",
    "proxy_joint_gripper": "Both NeIO runs hold the soft body between the fingers.",
    "cloth_franka": "The robot is not integrated by NeIO here. The cloth folds in both NeIO runs.",
    "softbody_franka": "The robot is not integrated by NeIO here. The soft body is moved in both NeIO runs.",
    "cloth_poker_cards": "10 iterations: the cards stay in a pile at the block. 30 iterations: the cards scatter.",
}


def jobs() -> list[str]:
    lines = (HERE / "newton_examples.txt").read_text().splitlines()
    return [line.split()[0] for line in lines if line.strip() and not line.startswith("#")]


def kind_of(name: str) -> str:
    return next(title for title, prefixes in KINDS if name.startswith(prefixes))


def load(results: Path, name: str) -> dict:
    runs = {}
    for arm in ARMS:
        path = results / f"{name}_{arm}.json"
        if path.exists():
            runs[arm] = json.loads(path.read_text())
    return runs


def scene_size(results: Path, name: str) -> float | None:
    """Diagonal of the bounding box of all particles and bodies at the first frame of the shipped run, in the
    length unit of the example (some examples use metres, some centimetres)."""
    path = results / f"{name}_newton.npz"
    if not path.exists():
        return None
    ref = np.load(path)
    points = [ref[key][0][:, :3] for key in ("particle_q", "body_q") if ref[key].size]
    points = np.concatenate(points) if points else np.zeros((0, 3))
    return float(np.linalg.norm(points.max(0) - points.min(0))) if len(points) > 1 else None


def distance(results: Path, name: str, arm: str) -> float | None:
    """Mean distance to the shipped run over the frames both runs have (particles, else bodies), in the length
    unit of the example."""
    a, b = results / f"{name}_{arm}.npz", results / f"{name}_newton.npz"
    if not (a.exists() and b.exists()):
        return None
    run, ref = np.load(a), np.load(b)
    key = "particle_q" if run["particle_q"].size and ref["particle_q"].size else "body_q"
    frames = min(len(run[key]), len(ref[key]))
    if frames == 0 or run[key].shape[1:] != ref[key].shape[1:]:
        return None
    return float(np.linalg.norm(run[key][:frames, :, :3] - ref[key][:frames, :, :3], axis=-1).mean())


def status(run: dict | None) -> str:
    if run is None:
        return "not run"
    if run["failed_at_frame"] is not None:
        return f"blow-up at {run['failed_at_frame'] / 60.0:.2f} s"
    return "ran to the end"


def label(arm: str, run: dict) -> str:
    if arm == "newton":
        return "Newton example as shipped"
    text = f"NeIO, {run['iterations']} iterations"
    return text + (" (blow-up)" if run["failed_at_frame"] is not None else "")


def error_left(run: dict) -> str:
    parts = []
    for key, name in (("particle", "particles"), ("body", "bodies")):
        value = run.get(f"{key}_error_left_percent_median")
        if value is not None:
            parts.append(f"{name} {number(value)} %")
    return ", ".join(parts) if parts else "n/a"


def example_block(results: Path, page: Path, name: str) -> str:
    runs = load(results, name)
    if "newton" not in runs:
        return ""
    sources = [results / f"{name}_{arm}.mp4" for arm in ARMS if arm in runs]
    sources = [source for source in sources if source.exists() and source.stat().st_size > 2000]
    labels = [label(arm, runs[arm]) for arm in ARMS if arm in runs][: len(sources)]
    first = runs["newton"]
    counts = []
    if first["bodies"]:
        counts.append(f"{first['bodies']} bodies")
    if first["particles"]:
        counts.append(f"{first['particles']} particles")
    size = scene_size(results, name)
    if size is not None:
        counts.append(f"scene size {size:.3g} length units")
    out = [
        f'<h3 id="{name}"><code>{name}</code></h3>',
        f'<p>{html.escape(NOTES.get(name, ""))} <span class="muted">({", ".join(counts)}; '
        f"{first['substeps']} steps per frame of 1/60 s)</span></p>",
    ]
    if len(sources) == len(labels) and sources:
        with tempfile.TemporaryDirectory() as scratch:
            video = encode(sources, panel_row(Path(scratch), 0, labels, None, "v"), "v", page, f"{name}_combined")
        out.append(
            f'<figure class="video"><video src="{video}" controls loop muted playsinline preload="metadata"></video>'
            "<figcaption>Left to right: "
            + "; ".join(f"{label(arm, runs[arm])}: {status(runs[arm])}" for arm in ARMS if arm in runs)
            + "</figcaption></figure>"
        )
    rows = []
    for arm in ARMS[1:]:
        run = runs.get(arm)
        if run is None:
            continue
        far = distance(results, name, arm)
        rows.append(
            f"<tr><td>NeIO, {run['iterations']} iterations</td><td>{status(run)}</td><td>{error_left(run)}</td>"
            f"<td>{'n/a' if far is None else f'{far:.3g}'}</td><td>{number(run['ms_per_frame'], 0)}</td></tr>"
        )
    rows.append(
        f"<tr><td>Newton example as shipped</td><td>{status(first)}</td><td>n/a</td><td>0</td>"
        f"<td>{number(first['ms_per_frame'], 0)}</td></tr>"
    )
    out.append(
        '<div class="scroll"><table><tr><th>Run</th><th>Result</th><th>Error left, median</th>'
        "<th>Mean distance to the shipped run [length units]</th><th>Time per frame [ms]</th></tr>"
        + "".join(rows)
        + "</table></div>"
    )
    return "\n".join(out)


def status_table(results: Path) -> str:
    lines = [
        "| Example | NeIO, the example's iterations | NeIO, 30 iterations | What the videos show |",
        "|---|---|---|---|",
    ]
    for name in jobs():
        runs = load(results, name)
        cells = []
        for arm in ARMS[1:]:
            run = runs.get(arm)
            cells.append("not run" if run is None else f"{status(run)} ({run['iterations']} it)")
        lines.append(f"| `{name}` | {cells[0]} | {cells[1]} | {NOTES.get(name, '')} |")
    counts = {arm: [0, 0] for arm in ARMS[1:]}
    for name in jobs():
        for arm, run in load(results, name).items():
            if arm in counts:
                counts[arm][run["failed_at_frame"] is None] += 1
    lines.append("")
    lines.append(
        f"Counts: {counts['neio'][1]} of {sum(counts['neio'])} runs reach the end with the example's iteration "
        f"count, {counts['neio30'][1]} of {sum(counts['neio30'])} with 30 iterations."
    )
    return "\n".join(lines)


INTRO = """
<h2 id="summary">Summary</h2>
<ul>
<li><b>What this is.</b> 33 examples of <code>python -m newton.examples</code> that have a <code>SolverVBD</code> path.
Each example runs unchanged; where it constructs <code>SolverVBD</code>, it gets a <code>SolverNeIO</code>. The scene,
the time step, the substeps, the controls and the camera are the example's own.</li>
<li><b>Three runs per example.</b> The example as it ships; NeIO with the iteration count of the example; NeIO with 30
iterations.</li>
<li><b>Networks.</b> NeIO rigid uses the checkpoint <code>rigid_e</code> at 270,000 steps (it reads the last three
iterations). NeIO deformable uses the cloth checkpoint of stage 1, also for tets.</li>
<li><b>These examples are outside the training of the networks in several ways</b>: the time step (often 1/600 s),
the iteration counts (1 to 20), the materials and the masses. The page shows what happens; it is not a tuned result.</li>
</ul>
<h2 id="read">How to read the page</h2>
<ul>
<li><b>The scene of an example is not changed.</b> Margins, contact stiffness, friction, materials, masses and the time
step are the example's. On the solver side: joints are a plain penalty with the stiffness the example gives
<code>SolverVBD</code> (which treats them as hard joints); options that only <code>SolverVBD</code> has are dropped;
one normalisation group per world; the cubic contact law has a band length of 5 mm for body-body contact, a default
of <code>SolverNeIO</code>.</li>
<li><b>Error left</b>: for every time step, the gradient norm at the final iterate divided by the gradient norm at the
first iteration; the median over the steps, in percent. 100 % means no progress.</li>
<li><b>Mean distance to the shipped run</b>: over all frames and all particles (or bodies), in the length unit of
the example. Some examples use metres, some centimetres; compare the distance with the scene size given under the
example name. The shipped run is not a converged reference, and it uses another contact law, so a distance is not an
error. A distance that is large against the scene size means another motion.</li>

<li><b>Time per frame</b> is the wall time of one frame of 1/60 s on a shared GPU. An example that does not capture
its step runs NeIO eagerly and is slow.</li>
</ul>
"""


def build(results_dir: str, page_dir: str) -> None:
    results, page = Path(results_dir), Path(page_dir)
    page.mkdir(parents=True, exist_ok=True)
    names = jobs()
    counts = {arm: [0, 0] for arm in ARMS[1:]}
    for name in names:
        runs = load(results, name)
        for arm in ARMS[1:]:
            if arm in runs:
                counts[arm][runs[arm]["failed_at_frame"] is None] += 1
    tally = (
        f"<p><b>Runs that reached the end:</b> {counts['neio'][1]} of {sum(counts['neio'])} with the example's "
        f"iteration count, {counts['neio30'][1]} of {sum(counts['neio30'])} with 30 iterations. A run that reaches "
        "the end is not always a correct motion: see the note of each example.</p>"
    )
    parts = [
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow"><title>NeIO on Newton's examples</title><style>{CSS}</style></head><body><main>
<h1>NeIO on Newton's examples</h1>
<p class="muted">Neural Intrinsic Optimizer in place of SolverVBD inside Newton's own examples. 2026-11-25 (Pacific time).</p>
{INTRO}{tally}"""
    ]
    for title, _ in KINDS:
        members = [name for name in names if kind_of(name) == title]
        if members:
            parts.append(f"<h2>{html.escape(title)}</h2>")
            parts += [example_block(results, page, name) for name in members]
    parts.append("</main></body></html>")
    (page / "index.html").write_text("\n".join(parts))
    print("page:", page / "index.html", "examples:", len(names))


if __name__ == "__main__":
    if "--status-table" in sys.argv:
        print(status_table(Path(sys.argv[1])))
    else:
        build(sys.argv[1], sys.argv[2])
