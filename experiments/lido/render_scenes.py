# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render fixed demo sequences of a LIDO checkpoint as GIFs, now and every N epochs (Anka, board, 2026-10-04).

    python -m experiments.lido.render_scenes --run generated/lido_v6_20261002 --now --publish-slug lido-v6-renders
    python -m experiments.lido.render_scenes --run generated/lido_v6_20261002 --watch --every 5 --publish-slug ...

Each rendered epoch goes to <run>/renders/epoch_XXXX/: one GIF per sequence, five key-frame PNGs, stats.json and
manifest.json. <run>/renders/index.json and index.html summarise every rendered epoch; the dashboard publisher
(`publish_mixed_report`) reads index.json and lists every sequence on the monitoring page, and the renders
directory is published as one artifact (slug `--publish-slug`). The sequences are fixed (same scenes, same seeds)
so epochs are comparable: the v5 demo stack (three cuboids, two dropped on it, three bars thrown at it), random
cuboids on the open floor, random voxel bodies in the well at soft and at stiff contact, and one training-style
scene with pinned bodies and contact faces. Inference only: `QUERIES_PER_STEP` network queries per physical step,
no candidate noise, no gradients; the rollout stops at the first non-finite energy.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

QUERIES_PER_STEP = 8
FRAME_EVERY = 5  # physical steps per frame; the GIF plays 20 frames/s, one third of real time at dt = 1/300 s
GIF_FRAME_MS = 50
MASTER_SEED = 7
FACE_CORNERS = ([0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5])
PUBLISHER = Path.home() / ".codex/skills/publish-artifact/scripts/publish_artifact.py"
BASE_URL = "https://ankachen.com/artifacts"


@dataclasses.dataclass(frozen=True)
class Sequence:
    """One fixed demo sequence. `build` is "stack" (the hand-built v5 demo) or "generator" (`scenes_v5.sample_scene`
    with the overrides below); `training_mix` keeps the run's own mix (pinned bodies, contact faces) instead of the
    demo overrides (free bodies of 5-9 cells per side, 35 % resting, drift 0.4-0.8 m/s)."""

    name: str
    title: str
    description: str
    steps: int
    build: str
    seed: int = 0
    cells: int = 1500
    shapes: str = "box"
    well: bool = False
    kappa: tuple = (10.0, 50.0)
    training_mix: bool = False


SEQUENCES = (
    Sequence(
        "stack_collide",
        "Stack of three cuboids, two dropped on it, three bars thrown at it",
        "The v5 demo scene: a stack of 14x5x8, 10x5x7 and 8x4x6 cells; a 12x4x4 bar (tilted 10 deg) and a 9x4x6 "
        "block dropped from 0.25 m above the stack; a 12x4x5 bar, a 10x4x4 bar and a 14x4x4 bar thrown at 0.85 m/s. "
        "E = 3-4e5 Pa, kappa 30, friction 0.5, open floor, 2 s.",
        600,
        "stack",
    ),
    Sequence(
        "random_boxes",
        "Random cuboids on the open floor (kappa 10-50)",
        "The v5 generator: free cuboids of 5-9 cells per side with random pose and material, 35 % placed at rest, "
        "a shared drift of 0.4-0.8 m/s, no walls, 1.5 s.",
        450,
        "generator",
        seed=4,
        cells=1500,
    ),
    Sequence(
        "voxel_well_soft",
        "Random voxel bodies in the well, soft contact (kappa 10-100)",
        "The v6 generator: free voxel bodies from the run's shape library inside the four-wall well, 35 % placed "
        "at rest, drift 0.4-0.8 m/s, 1.5 s.",
        450,
        "generator",
        seed=3,
        cells=3000,
        shapes="voxel",
        well=True,
        kappa=(10.0, 100.0),
    ),
    Sequence(
        "voxel_well_stiff",
        "Random voxel bodies in the well, stiff contact (kappa 100-1000)",
        "As the soft scene with a stiff contact draw: the regime where the pile can collapse by inversion.",
        450,
        "generator",
        seed=5,
        cells=3000,
        shapes="voxel",
        well=True,
        kappa=(100.0, 1000.0),
    ),
    Sequence(
        "training_scene",
        "Training-style scene: pinned bodies, contact faces, well",
        "The run's own scene mix at 3000 cells: pinned bodies held at their pose, static contact faces, the well, "
        "the run's material band and drift, 1 s.",
        300,
        "generator",
        seed=6,
        cells=3000,
        shapes="voxel",
        well=True,
        kappa=(10.0, 1000.0),
        training_mix=True,
    ),
)


# ----------------------------------------------------------------------------------------------- scenes


def _quat(axis, deg: float) -> tuple:
    a = np.asarray(axis, dtype=float)
    a /= np.linalg.norm(a)
    t = math.radians(deg)
    return tuple(float(v) for v in (*(a * math.sin(t / 2)), math.cos(t / 2)))


def stack_scene(cfg):
    """The v5 demo stack (2026-10-02): three flat elongated cuboids stacked half a cell apart, two bodies dropped on
    the stack and three bars thrown at it; kappa 30, beta 0.5, friction 0.5, no walls."""
    from . import scenes_v5

    h, dt = float(cfg.cell_size), float(cfg.time_step)
    drop, throw = 0.25, 0.85

    def body(cells, pos, q, vel, E, rho, seed, scale=0.3):
        return scenes_v5.BodySpec(
            cell_counts=tuple(cells),
            material={"E": E, "nu": 0.35, "rho": rho, "eta": 50.0},
            position=tuple(pos),
            quaternion=q,
            velocity=tuple(vel),
            strength=0.03,
            velocity_dt=0.02,
            perturbation_scale=scale,
            seed=seed,
        )

    gap = 0.5 * h  # resting gap: the sample radius
    stack, y = [], gap
    for i, (cells, dx, dz, yaw) in enumerate(
        [((14, 5, 8), 0.0, 0.0, 0), ((10, 5, 7), 0.02, -0.01, 12), ((8, 4, 6), -0.01, 0.02, -8)]
    ):
        stack.append(
            body(cells, (dx, y + 0.5 * cells[1] * h, dz), _quat((0, 1, 0), yaw), (0, 0, 0), 3e5, 700.0, 100 + i, 0.15)
        )
        y += cells[1] * h + gap
    flyers = [
        body((12, 4, 5), (0.80, 0.30, 0.05), _quat((0, 1, 0), 5), (-throw, 0.0, 0.0), 4e5, 900.0, 201),
        body((10, 4, 4), (-0.05, 0.16, -0.75), _quat((0, 1, 0), 85), (0.0, 0.0, throw), 4e5, 900.0, 202),
        body((12, 4, 4), (0.06, y + drop + 0.05, 0.0), _quat((0, 0, 1), 10), (0.0, 0.0, 0.0), 3.5e5, 800.0, 203),
        body((9, 4, 6), (-0.16, y + drop + 0.30, 0.16), _quat((1, 0, 0), -15), (0.2, 0.0, -0.2), 3.5e5, 800.0, 204),
        body((14, 4, 4), (-0.80, 0.12, 0.12), _quat((0, 1, 0), -8), (throw, 0.25, -0.1), 4e5, 900.0, 205),
    ]
    template = scenes_v5.sample_scene(
        MASTER_SEED,
        4,
        dataclasses.replace(
            cfg,
            scene_cells=600,
            body_shapes="box",
            world_well=False,
            pinned_body_fraction=0.0,
            static_face_count_range=(0, 0),
            pinned_contact_face_fraction=0.0,
        ),
    )
    contact_spec = {
        **template.contact,
        "kappa": 30.0,
        "kappa_drawn": 30.0,
        "floor_bound": False,
        "beta": 0.5,
        "mu_f": 0.5,
    }
    return scenes_v5.SceneV5(
        seed=0,
        validation=False,
        h=h,
        dt=dt,
        gravity=(0.0, -9.81, 0.0),
        bodies=stack + flyers,
        plane_height=0.0,
        drift=(0.0, 0.0, 0.0),
        contact=contact_spec,
        placement={},
        static_faces=[],
    )


def build_scene(seq: Sequence, cfg):
    from . import scenes_v5

    if seq.build == "stack":
        return stack_scene(cfg)
    over = {
        "scene_cells": seq.cells,
        "body_shapes": seq.shapes,
        "world_well": seq.well,
        "contact_kappa_range": seq.kappa,
    }
    if not seq.training_mix:
        over.update(
            body_sides=(5, 9),
            pinned_body_fraction=0.0,
            resting_body_fraction=0.35,
            static_face_count_range=(0, 0),
            pinned_contact_face_fraction=0.0,
            placement_height=0.5,
            drift_speed_range=(0.4, 0.8),
            placement_gap_cells=(1, 2),
        )
    return scenes_v5.sample_scene(MASTER_SEED, seq.seed, dataclasses.replace(cfg, **over))


# ----------------------------------------------------------------------------------------------- simulation


def load_step(cfg, checkpoint: Path, device: str, translation: str | None = None):
    """`translation` overrides the run's centroid update for the free bodies: "learned" or "implicit_contact"
    (2026-10-07: the learned head of v7/v8 drives resting bodies along the floor; the implicit-contact Newton step
    lets friction stop them). None keeps the run's configuration."""
    from .augment import Augmenter
    from .fusion import Fusion
    from .grid import GridCache
    from .rollout import load_network
    from .step import Step

    net, _cfg = load_network(str(checkpoint), cfg=cfg, device=device)  # restores the trained step cap
    grids, aug = GridCache(device), Augmenter(device)
    step = Step(
        net,
        Fusion(batched=True),
        aug,
        noise_prob=getattr(cfg, "candidate_noise_prob", 0.5),
        noise_range=cfg.candidate_noise_range,
        translation=translation or ("learned" if getattr(cfg, "learned_translation", False) else "implicit_contact"),
        translation_step_max=getattr(cfg, "translation_step_max", 1.0),
        translation_step_factor=getattr(cfg, "translation_step_factor", 2.0),
        translation_cap_factor=getattr(cfg, "translation_cap_factor", 4.0),
    )
    return step, grids, aug


def surface_quads(batch):
    """Exposed cell faces of every body as global corner quads [Q,4] with one colour per body."""
    import torch

    quads, colours = [], []
    for o, g in enumerate(batch.grids):
        cells = batch.cells[batch.cell_off[o] : batch.cell_off[o + 1]]
        for f in range(6):
            q = cells[g.exposed[:, f]][:, FACE_CORNERS[f]]
            quads.append(q)
            colours += [o] * int(q.shape[0])
    return torch.cat(quads).cpu().numpy(), np.asarray(colours)


def simulate(step, batch, steps: int, h: float):
    """Roll `steps` physical steps of `QUERIES_PER_STEP` queries each without noise or gradients. Returns the frames
    (positions in metres every `FRAME_EVERY` steps), per-frame stats (step, max penetration r, inverted cells,
    contact pairs, body-body pairs, the worst body's P99 and max lattice edge-length ratio:
    `physics.edge_ratio_stats`), the steps completed and the first step with a non-finite energy (or None)."""
    import torch

    from . import contact, physics

    frames, stats, nan_step, done = [], [], None, 0
    with torch.no_grad():
        step.prepare(batch, batch.active, None)
        for i in range(steps):
            for _ in range(QUERIES_PER_STEP):
                step.commit(batch, step.query(batch))
            if not bool(torch.isfinite(batch.E).all()):
                nan_step = i
                break
            if i % FRAME_EVERY == 0:
                frames.append((batch.x.detach().cpu().numpy() * h).copy())
                _, F_center = physics.modes_and_center(batch.x, batch)
                pairs = batch.pairs
                edge_p99, edge_max = physics.edge_ratio_stats(batch, batch.x)
                stats.append(
                    (
                        i,
                        float(contact.penetration(batch, batch.x).max()),
                        int(physics.inverted_cells(F_center, batch).sum()),
                        int(pairs.count) if pairs is not None else 0,
                        int((pairs.kind == 2).sum()) if pairs is not None and pairs.count else 0,
                        float(edge_p99.max()),
                        float(edge_max.max()),
                    )
                )
            X_p, V_p = batch.advance_prescribed(batch.active)  # manipulated pins of a training-mix scene
            step.advance(batch, batch.active, None, prescribed=X_p, prescribed_velocity=V_p)
            done = i + 1
    return frames, stats, done, nan_step


# ----------------------------------------------------------------------------------------------- rendering


def tile_quad(corners: np.ndarray, n: int) -> np.ndarray:
    """Split a planar quad (corners in order around it) into n x n bilinear tiles [n*n,4,3], so that one depth-sorted
    polygon collection can interleave it with the bodies' faces (a single large floor polygon would sort as one
    depth and hide bodies resting on it)."""
    c0, c1, c2, c3 = (np.asarray(c, dtype=float) for c in corners)
    u = np.linspace(0.0, 1.0, n + 1)
    tiles = []
    for i in range(n):
        for j in range(n):
            tiles.append(
                np.stack(
                    [
                        _bilinear(c0, c1, c2, c3, u[i], u[j]),
                        _bilinear(c0, c1, c2, c3, u[i + 1], u[j]),
                        _bilinear(c0, c1, c2, c3, u[i + 1], u[j + 1]),
                        _bilinear(c0, c1, c2, c3, u[i], u[j + 1]),
                    ]
                )
            )
    return np.asarray(tiles)


def _bilinear(c0, c1, c2, c3, s: float, t: float) -> np.ndarray:
    return (1 - s) * (1 - t) * c0 + s * (1 - t) * c1 + s * t * c2 + (1 - s) * t * c3


def render_frames(
    frames,
    stats,
    quads,
    body_ids,
    static_faces,
    plane_height: float,
    dt: float,
    title: str,
    n_bodies: int,
    caption=None,
    bounds=None,
):
    """One image per frame: the floor at `plane_height` (tiled), the static faces (walls, contact faces; tiled,
    translucent) and the bodies' exposed faces coloured per body, all in one depth-sorted collection so the floor
    never hides a body (the v5 ground fix); camera fixed on the initial scene (matplotlib: world y is up), or on
    `bounds` = (lo [3], hi [3]) in metres when given. `caption(i, stats[i])` replaces the default per-frame title
    text (the pinning gallery shows its own metrics); `body_ids` index the tab10 colours of the quads."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image

    cmap = plt.get_cmap("tab10")
    body_colours = np.asarray([cmap(int(o) % 10) for o in body_ids])
    X0 = frames[0]
    lo, hi = (X0.min(0), X0.max(0)) if bounds is None else (np.asarray(bounds[0]), np.asarray(bounds[1]))
    cx, cz = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2])
    span = max(hi[0] - lo[0], hi[2] - lo[2], hi[1] - plane_height) * 0.65 + 0.05
    y_top = plane_height + 1.3 * span  # the box aspect below keeps the units equal on all axes
    ground = np.array(
        [
            [cx - span, plane_height, cz - span],
            [cx + span, plane_height, cz - span],
            [cx + span, plane_height, cz + span],
            [cx - span, plane_height, cz + span],
        ]
    )
    fixed = [tile_quad(ground, 12)]
    fixed_face = [np.tile((0.85, 0.85, 0.85, 1.0), (144, 1))]
    fixed_edge = [np.tile((0.78, 0.78, 0.78, 0.5), (144, 1))]
    for face in static_faces:
        c = np.asarray(face, dtype=float)
        c[:, 1] = np.clip(c[:, 1], plane_height, y_top)
        tiles = tile_quad(c, 6)
        fixed.append(tiles)
        fixed_face.append(np.tile((0.55, 0.6, 0.7, 0.18), (len(tiles), 1)))
        fixed_edge.append(np.tile((0.35, 0.4, 0.5, 0.35), (len(tiles), 1)))
    fixed = np.concatenate(fixed)[:, :, [0, 2, 1]]  # matplotlib: z is up -> (x, z, y)
    fixed_face, fixed_edge = np.concatenate(fixed_face), np.concatenate(fixed_edge)
    body_edge = np.tile((0.0, 0.0, 0.0, 0.25), (len(quads), 1))
    images = []
    for i, X in enumerate(frames):
        fig = plt.figure(figsize=(8, 6), dpi=100)
        ax = fig.add_subplot(111, projection="3d")
        verts = X[quads][:, :, [0, 2, 1]]
        # faces that left the camera box by more than a span (exploded or escaped cells) would cover the picture
        keep = (
            (np.abs(verts[:, :, 0] - cx) <= 2 * span)
            & (np.abs(verts[:, :, 1] - cz) <= 2 * span)
            & (verts[:, :, 2] <= y_top + span)
        ).all(axis=1)
        polys = np.concatenate([fixed, verts[keep]])
        ax.add_collection3d(
            Poly3DCollection(
                polys,
                facecolors=np.concatenate([fixed_face, body_colours[keep]]),
                edgecolors=np.concatenate([fixed_edge, body_edge[keep]]),
                linewidths=0.3,
                zsort="average",
            )
        )
        ax.set_xlim(cx - span, cx + span)
        ax.set_ylim(cz - span, cz + span)
        ax.set_zlim(plane_height, y_top)
        ax.set_box_aspect((1, 1, 0.65))
        ax.view_init(elev=22, azim=-58)
        ax.set_axis_off()
        s = stats[i]
        dropped = int((~keep).sum())
        text = (
            caption(i, s)
            if caption is not None
            else f"{title}: {n_bodies} bodies, t = {s[0] * dt:.2f} s (step {s[0]})\n"
            f"max penetration {s[1]:.2f} r, inverted cells {s[2]}, contact pairs {s[3]}"
        )
        ax.set_title(text + (f", {dropped} faces outside the view" if dropped else ""), fontsize=9)
        fig.tight_layout(pad=0)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
        plt.close(fig)
    return images


def key_frame_indices(n: int) -> list:
    if n <= 0:
        return []
    return sorted({0, n // 4, n // 2, 3 * n // 4, n - 1})


def render_sequence(seq: Sequence, cfg, step, grids, aug, device: str, out: Path, title: str) -> dict:
    import gc

    import torch

    from .runner import scene_batch

    t0 = time.time()
    scene = build_scene(seq, cfg)
    batch = scene_batch(scene, grids, aug, device, physical_floor=cfg.physical_floor)
    quads, body_ids = surface_quads(batch)
    frames, stats, done, nan_step = simulate(step, batch, seq.steps, scene.h)
    sim_seconds = time.time() - t0
    entry = {
        "name": seq.name,
        "title": seq.title,
        "description": seq.description,
        "bodies": len(scene.bodies),
        "cells": int(scene.cells),
        "kappa": float(scene.contact.get("kappa", float("nan"))),
        "mu_f": float(scene.contact.get("mu_f", float("nan"))),
        "static_faces": len(scene.static_faces),
        "h": float(scene.h),
        "dt": float(scene.dt),
        "steps": seq.steps,
        "steps_done": done,
        "nan_step": nan_step,
        "queries_per_step": QUERIES_PER_STEP,
        "frame_every": FRAME_EVERY,
        "gif": None,
        "frames": [],
        "key_frame": None,
        "max_penetration_r": max((s[1] for s in stats), default=None),
        "final_penetration_r": stats[-1][1] if stats else None,
        "max_inverted_cells": max((s[2] for s in stats), default=None),
        "final_inverted_cells": stats[-1][2] if stats else None,
        # lattice edge-length ratio of the worst body (current / rest length; 1 at rest), over the frames and at the end
        "max_edge_ratio_p99": max((s[5] for s in stats), default=None),
        "max_edge_ratio": max((s[6] for s in stats), default=None),
        "final_edge_ratio_p99": stats[-1][5] if stats else None,
        "final_edge_ratio": stats[-1][6] if stats else None,
        "simulate_seconds": round(sim_seconds, 1),
    }
    if frames:
        images = render_frames(
            frames, stats, quads, body_ids, scene.static_faces, scene.plane_height, scene.dt, title, len(scene.bodies)
        )
        keys = key_frame_indices(len(images))
        for k in keys:
            name = f"{seq.name}_f{stats[k][0]:04d}.png"
            images[k].save(out / name)
            entry["frames"].append(name)
        entry["key_frame"] = entry["frames"][len(keys) // 2]
        gif = f"{seq.name}.gif"
        images[0].save(
            out / gif, save_all=True, append_images=images[1:], duration=GIF_FRAME_MS, loop=0, optimize=False
        )
        entry["gif"] = gif
    entry["stats"] = stats
    (out / f"{seq.name}_stats.json").write_text(json.dumps(entry, indent=1) + "\n")
    del entry["stats"]
    entry["seconds"] = round(time.time() - t0, 1)
    batch.release()
    del batch
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    print(
        f"{seq.name}: {entry['bodies']} bodies, {entry['cells']} cells, kappa {entry['kappa']:.0f}, {done}/{seq.steps} steps"
        + (f", NaN at step {nan_step}" if nan_step is not None else "")
        + f", max penetration {entry['max_penetration_r']} r, inverted at end {entry['final_inverted_cells']}, {entry['seconds']} s",
        flush=True,
    )
    return entry


def run_label(name: str) -> str:
    """ "lido_v6_20261002" -> "LIDO v6"; other run names unchanged."""
    parts = name.split("_")
    if len(parts) >= 2 and parts[0] == "lido":
        return f"LIDO {parts[1]}"
    return name


def render_epoch(run: Path, epoch: int, checkpoint: Path, device: str, translation: str | None = None) -> dict:
    """Render every sequence of `SEQUENCES` with the checkpoint into <run>/renders/epoch_XXXX/ and write its manifest."""
    from .config import TrainConfig

    out = run / "renders" / f"epoch_{epoch:04d}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig.load(str(run / "config.json"))
    step, grids, aug = load_step(cfg, checkpoint, device, translation)
    title = f"{run_label(run.name)} epoch {epoch}"
    sequences = [render_sequence(seq, cfg, step, grids, aug, device, out, title) for seq in SEQUENCES]
    manifest = {
        "epoch": epoch,
        "checkpoint": checkpoint.name,
        "rendered_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "device": device,
        "queries_per_step": QUERIES_PER_STEP,
        "frame_every": FRAME_EVERY,
        "sequences": sequences,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


# ----------------------------------------------------------------------------------------------- index + schedule


def rendered_epochs(renders: Path) -> dict:
    """{epoch: manifest} of every finished render directory."""
    out = {}
    for path in sorted(renders.glob("epoch_*/manifest.json")):
        try:
            m = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(m, dict) and isinstance(m.get("epoch"), int):
            out[m["epoch"]] = m
    return out


def completed_epochs(run: Path) -> list:
    report = run / "report.json"
    if not report.is_file():
        return []
    try:
        rows = json.loads(report.read_text()).get("epochs", [])
    except (OSError, json.JSONDecodeError):
        return []
    return sorted(int(r["epoch"]) for r in rows if isinstance(r, dict) and isinstance(r.get("epoch"), int))


def pending_epochs(completed, every: int, rendered, latest: bool = False, explicit=()) -> list:
    """Epochs still to render: every `every`-th completed epoch, the latest completed one when `latest`, and the
    explicit ones, minus those already rendered; newest first so the current checkpoint is shown soonest."""
    targets = {e for e in completed if every > 0 and e % every == 0}
    if latest and completed:
        targets.add(max(completed))
    targets.update(int(e) for e in explicit)
    return sorted((e for e in targets if e not in set(rendered)), reverse=True)  # newest first


def build_index(renders: Path, slug: str | None, every: int) -> dict:
    epochs = [rendered_epochs(renders)[e] for e in sorted(rendered_epochs(renders))]
    return {
        "slug": slug,
        "url": f"{BASE_URL}/{slug}/index.html" if slug else None,
        "every": every,
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "epochs": epochs,
    }


def _esc(value) -> str:
    import html

    return html.escape(str(value if value is not None else "—"))


def sequence_caption(s: dict) -> str:
    text = f"{_esc(s.get('bodies'))} bodies, {_esc(s.get('cells'))} cells, kappa {float(s.get('kappa') or 0):.0f}, {_esc(s.get('steps_done'))}/{_esc(s.get('steps'))} steps"
    if s.get("nan_step") is not None:
        text += f", non-finite energy at step {_esc(s['nan_step'])}"
    pen = s.get("max_penetration_r")
    text += f", max penetration {pen:.2f} r" if isinstance(pen, (int, float)) else ", max penetration —"
    text += f", inverted cells at the end {_esc(s.get('final_inverted_cells'))}"
    ratio, p99 = s.get("max_edge_ratio"), s.get("max_edge_ratio_p99")
    if isinstance(ratio, (int, float)) and isinstance(p99, (int, float)):
        text += f", edge length ratio P99 {p99:.2f} / max {ratio:.2f}"
    return text


def gallery_html(index: dict, title: str) -> str:
    """The renders artifact's own page: every epoch, newest first, GIFs inline for the newest epoch and key frames
    linking to the GIFs for the earlier ones."""
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_esc(title)}</title>",
        "<style>body{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#222}"
        "img{max-width:100%;border:1px solid #ddd;border-radius:6px;display:block}figure{margin:0}figcaption{font-size:13px;color:#445}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px}.wide{grid-template-columns:repeat(auto-fill,minmax(480px,1fr))}"
        "h2{margin-top:2em}.muted{color:#667}</style></head><body>",
        f"<h1>{_esc(title)}</h1>",
        f'<p class="muted">Inference-only rollouts of the saved checkpoints, {_esc(index.get("every"))} epochs apart plus the latest epoch when requested; '
        f"{QUERIES_PER_STEP} network queries per physical step, one frame per {FRAME_EVERY} steps (the GIFs play at one third of real time). Updated {_esc(index.get('updated_at'))}.</p>",
    ]
    for i, ep in enumerate(sorted(index.get("epochs", []), key=lambda m: -int(m["epoch"]))):
        d = f"epoch_{int(ep['epoch']):04d}/"
        parts.append(
            f'<h2><a href="{_esc(d)}index.html">Epoch {_esc(ep["epoch"])}</a> <span class="muted">({_esc(ep.get("checkpoint"))}, rendered {_esc(ep.get("rendered_at"))})</span></h2>'
        )
        parts.append('<div class="grid wide">' if i == 0 else '<div class="grid">')
        for s in ep.get("sequences", []):
            if not s.get("gif"):
                parts.append(
                    f"<figure><figcaption><strong>{_esc(s.get('title'))}</strong><br>{sequence_caption(s)}</figcaption></figure>"
                )
                continue
            gif, key = d + s["gif"], d + (s.get("key_frame") or s["gif"])
            links = " ".join(
                f'<a href="{_esc(d + f)}">{_esc(f.rsplit("_f", 1)[-1][:-4].lstrip("0") or "0")}</a>'
                for f in s.get("frames", [])
            )
            parts.append(
                f'<figure><a href="{_esc(gif)}"><img src="{_esc(gif if i == 0 else key)}" alt="{_esc(s.get("title"))}" loading="lazy"></a>'
                f"<figcaption><strong>{_esc(s.get('title'))}</strong><br>{_esc(s.get('description'))}<br>{sequence_caption(s)}"
                f' · <a href="{_esc(gif)}">GIF</a> · key frames (step): {links}</figcaption></figure>'
            )
        parts.append("</div>")
    parts.append("</body></html>")
    return "\n".join(parts)


def epoch_gallery_html(manifest: dict, title: str) -> str:
    """One epoch's page: every sequence of that checkpoint as a GIF with its description, outcome and key frames
    (the dashboard links one such page per epoch)."""
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_esc(title)}</title>",
        "<style>body{font:16px/1.5 system-ui,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em;color:#222}"
        "img{max-width:100%;border:1px solid #ddd;border-radius:6px;display:block}figure{margin:0 0 2em 0}figcaption{font-size:14px;color:#445}"
        "h2{margin-top:1.5em}.muted{color:#667}</style></head><body>",
        f'<p><a href="../index.html">All rendered epochs</a></p><h1>{_esc(title)}</h1>',
        f'<p class="muted">Checkpoint {_esc(manifest.get("checkpoint"))}, rendered {_esc(manifest.get("rendered_at"))}; inference only, '
        f"{_esc(manifest.get('queries_per_step', QUERIES_PER_STEP))} network queries per physical step, one frame per "
        f"{_esc(manifest.get('frame_every', FRAME_EVERY))} steps (the GIFs play at one third of real time).</p>",
    ]
    for s in manifest.get("sequences", []):
        parts.append(f'<h2>{_esc(s.get("title"))}</h2><p class="muted">{_esc(s.get("description"))}</p>')
        if not s.get("gif"):
            parts.append(f"<p>{sequence_caption(s)}</p>")
            continue
        links = " ".join(
            f'<a href="{_esc(f)}">{_esc(f.rsplit("_f", 1)[-1][:-4].lstrip("0") or "0")}</a>'
            for f in s.get("frames", [])
        )
        parts.append(
            f'<figure><a href="{_esc(s["gif"])}"><img src="{_esc(s["gif"])}" alt="{_esc(s.get("title"))}" loading="lazy"></a>'
            f'<figcaption>{sequence_caption(s)} · <a href="{_esc(s["gif"])}">GIF</a> · key frames (step): {links}</figcaption></figure>'
        )
    parts.append("</body></html>")
    return "\n".join(parts)


def write_index(run: Path, slug: str | None, every: int) -> dict:
    renders = run / "renders"
    renders.mkdir(parents=True, exist_ok=True)
    index = build_index(renders, slug, every)
    (renders / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    (renders / "index.html").write_text(gallery_html(index, f"LIDO {run.name}: rendered sequences"))
    for manifest in index["epochs"]:
        page = renders / f"epoch_{int(manifest['epoch']):04d}" / "index.html"
        page.write_text(
            epoch_gallery_html(manifest, f"{run_label(run.name)} epoch {manifest['epoch']}: rendered sequences")
        )
    return index


def publish(renders: Path, slug: str) -> str | None:
    cmd = [sys.executable, str(PUBLISHER), "--source", str(renders), "--slug", slug, "--index", "index.html"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    url = next((line.split(":", 1)[1].strip() for line in result.stdout.splitlines() if line.startswith("url:")), None)
    if result.returncode != 0:
        print(f"publish failed ({result.returncode}): {result.stderr.strip()[-400:]}", flush=True)
    else:
        print(f"published {slug}: {url}", flush=True)
    return url


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="training run directory (config.json, report.json, checkpoints/)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--every", type=int, default=5, help="render every N-th completed epoch (0: only --now/--epoch)")
    p.add_argument("--now", action="store_true", help="also render the latest completed epoch immediately")
    p.add_argument("--epoch", type=int, action="append", default=[], help="render this epoch (repeatable)")
    p.add_argument("--watch", action="store_true", help="keep polling report.json for new epochs to render")
    p.add_argument("--interval", type=float, default=600.0, help="seconds between polls in --watch mode")
    p.add_argument("--publish-slug", default=None, help="publish <run>/renders as this artifact after each render")
    p.add_argument(
        "--translation",
        choices=("learned", "implicit_contact"),
        default=None,
        help="override the run's centroid update of the free bodies (default: the run's configuration)",
    )
    args = p.parse_args(argv)
    run = Path(args.run)
    renders = run / "renders"
    first = True
    while True:
        done = completed_epochs(run)
        todo = pending_epochs(
            done, args.every, rendered_epochs(renders), latest=args.now and first, explicit=args.epoch if first else ()
        )
        for epoch in todo:
            checkpoint = run / "checkpoints" / f"epoch_{epoch:04d}.pt"
            if not checkpoint.is_file():
                print(f"epoch {epoch}: no checkpoint {checkpoint.name}, skipped", flush=True)
                continue
            print(f"rendering epoch {epoch} from {checkpoint.name} on {args.device}", flush=True)
            render_epoch(run, epoch, checkpoint, args.device, translation=args.translation)
            write_index(run, args.publish_slug, args.every)
            if args.publish_slug:
                publish(renders, args.publish_slug)
        first = False
        if not args.watch:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
