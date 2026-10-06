# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Gallery of every pin selection mode and pinning mode under Newton's VBD solver, the reference physics (Anka,
2026-10-06: "use vbd to sim a visualisation of each mode and put them on a web page").

    CUDA_VISIBLE_DEVICES=3 python -m experiments.lido.pinning_gallery --publish-slug lido-pinning-modes-20261006

Two bodies, a 6 x 6 x 24-cell box and an L-shaped trim of the same lattice (h = 0.025 m, E 1e5 Pa, nu 0.3,
rho 1000, eta 100), each under every case of `CASES`: the five pin modes held under gravity, hanging from a small
top patch, a translated patch, a rotated patch and a rotated strip, two opposite patches separated to 1.8 x
(stretch) and 0.5 x (compression) of their rest distance. The pin and manipulation specs are `pinning.py` draws
from a fixed seed (`SEED`, one draw per case shared by both bodies), with the case's stated constraint enforced
by redrawing (a patch of at most 3 x 3 corners for `hanging`, the body's long axis for `separate`).

Each case runs `SECONDS` of VBD at dt 1/300 s and 10 iterations on the five-tetrahedra-per-cell mesh of the
lattice (`lattice_tets`: the `ModelBuilder.add_soft_grid` decomposition generalised to a voxel occupancy), volume-
lumped masses, pinned corners kinematic by zero mass and inverse mass, prescribed positions and velocities
assigned every substep as in the 2026-09-30 VBD harness (`fem_accuracy_vbd`). `pinning.prescribed_pinned` and
`prescribed_velocity` speak the body lattice frame (cells, steps); `prescribed_world` converts to metres and
seconds and maps to the world by the body pose of `body_pose` (hanging: pin face normal up; else lying with the
long axis horizontal, high enough above the reference floor to swing). Gravity is on in every case; there is no
ground contact (the floor in the pictures is a reference plane drawn just under the lowest excursion).

Frames at 30 fps go through `render_scenes.render_frames` (the hex surface quads of the lattice body; quads whose
corners are all pinned in red (group 0) or purple (the moving group 1 of two_patches), quads touching a pinned
corner in orange / pink) into one GIF per case plus a first and a last PNG under <out>/<body>_<case>/, and
<out>/index.html lists every case: the specs, the GIF, the maximum displacement, the minimum cell Jacobian over
the run and whether any tetrahedron inverted (both at frame granularity). A VBD failure is recorded on the page
instead of stopping the run. `--publish-slug` publishes <out> as that artifact (`render_scenes.publish`).

A second section, "FEM correctness tests (Newton VBD reference)", shows the four clamped-beam scenarios of
`fem_accuracy.SCENARIOS` (hanging under gravity along the axis, stretched to twice the length, twisted a full
turn, compressed to half the length then released) from the converged VBD trajectories a `--fem-tests` directory
holds (<dir>/<scenario>/trajectory.npz and metrics.json in the 2026-09-30 harness layout; nothing is
re-simulated): the clamp in the pinned colours, the driven far face as the moving group, the gallery's
displacement / Jacobian / inversion stats over the run and the scenario's headline metric copied from
metrics.json next to its reference (`FEM_TESTS`), under <out>/fem_<scenario>/. `--index-only` rebuilds both
sections from the saved stats; the FEM section is then re-rendered only when `--fem-tests` is given.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from . import fem_accuracy, pinning, render_scenes, shapes
from . import hex as hx

CELL_SIZE = 0.025
MATERIAL = {"E": 1.0e5, "nu": 0.3, "rho": 1000.0, "eta": 100.0}
TIME_STEP = 1.0 / 300.0
ITERATIONS = 10
FPS = 30
SUBSTEPS = 10  # physical steps per frame: 300 per second
SECONDS = 3.0
SEED = 20261006
DURATION_RANGE = (300, 600)  # ramp steps drawn before the speed bound stretches them: 1-2 s, inside the run
BOX_COUNTS = (6, 6, 24)
GRAVITY = -9.81
OUT_DIR = Path("generated/pinning_modes_20261006")
SLUG = "lido-pinning-modes-20261006"
LYING = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # lattice z -> world x, lattice x -> world -z
BODY_COLOUR = 0  # tab10 ids of `render_scenes.render_frames`: blue body
PIN_COLOURS = {0: (3, 1), 1: (4, 6)}  # group -> (quad fully pinned, quad touching a pinned corner)

# The FEM section: the converged VBD reference of the 2026-10-05 study (100 iterations per substep), one directory
# per `fem_accuracy.SCENARIOS` scenario with trajectory.npz and metrics.json.
FEM_TESTS_DIR = Path("generated/fem_accuracy_v6_20261005/vbd_iter100_all")
FEM_MATERIAL = {
    "E": fem_accuracy.YOUNG_MODULUS,
    "nu": fem_accuracy.POISSON_RATIO,
    "rho": fem_accuracy.DENSITY,
    "eta": fem_accuracy.DAMPING,
}
FEM_GIF_MAX_BYTES = 8_000_000  # a FEM GIF over this drops to every second recorded frame (15 fps, still real time)
FEM_SECTION_TITLE = "FEM correctness tests (Newton VBD reference)"

# add_soft_grid's cell corners v0..v7 as `hex.CORNER_OFFSETS` local ids (k = 4 i + 2 j + l for the offset (i, j, l)),
# and its two five-tetrahedra decompositions, alternating with the cell parity so that neighbours share diagonals.
_V = (0, 4, 5, 1, 2, 6, 7, 3)
_TETS_ODD = ((0, 1, 4, 3), (2, 3, 6, 1), (5, 4, 1, 6), (7, 6, 3, 4), (4, 1, 6, 3))
_TETS_EVEN = ((1, 2, 5, 0), (3, 0, 7, 2), (4, 7, 0, 5), (6, 5, 2, 7), (5, 2, 7, 0))
_G_CENTRE = hx.shape_gradients(torch.zeros(1, 3))[0].numpy()  # [8,3]: F = sum_k x_k (x) G_k, x in cells


@dataclasses.dataclass(frozen=True)
class Case:
    """One gallery case: a pin mode and a pinning mode, with the constraint the task states for it (`accepts`)."""

    name: str
    title: str
    pin_mode: str
    manipulation: str
    factor: float | None = None  # separate: the exact factor of the rest distance
    max_patch: int | None = None  # hanging: patch sides of at most this many corners
    end_face: bool = False  # face pins: one of the two faces across the body's long axis (the clamped-beam picture)
    min_strip: int = 1  # strip pins: at least this many corners along the edge

    def accepts(self, spec: dict, counts) -> bool:
        if self.max_patch is not None and spec["mode"] == "patch":
            u0, v0, u1, v1 = spec["rect"]
            if u1 - u0 + 1 > self.max_patch or v1 - v0 + 1 > self.max_patch:
                return False
        if self.end_face and spec["mode"] == "face" and int(spec["face"]) // 2 != int(np.argmax(counts)):
            return False
        if spec["mode"] == "strip":
            i0, i1 = spec["range"]
            if i1 - i0 + 1 < self.min_strip:
                return False
        if self.manipulation == "separate" and int(spec["axis"]) != int(np.argmax(counts)):
            return False
        return True


CASES = (
    Case("held_face", "Held: one whole end face (the clamped beam)", "face", "held", end_face=True),
    Case("held_patch", "Held: a patch on one face", "patch", "held"),
    Case("held_strip", "Held: a strip along one edge", "strip", "held", min_strip=4),
    Case("held_points", "Held: 1-4 surface corners", "points", "held"),
    Case("held_two_patches", "Held: a patch on each of two opposite faces", "two_patches", "held"),
    Case("hanging_patch", "Hanging from a small top patch", "patch", "hanging", max_patch=3),
    Case("translate_patch", "Translate: a patch moves rigidly", "patch", "translate"),
    Case("rotate_patch", "Rotate: a patch turns about its centroid", "patch", "rotate"),
    Case("rotate_strip", "Rotate: a strip turns about its centroid", "strip", "rotate", min_strip=4),
    Case("separate_stretch", "Separate: two patches to 1.8 x the rest distance", "two_patches", "separate", 1.8),
    Case("separate_compress", "Separate: two patches to 0.5 x the rest distance", "two_patches", "separate", 0.5),
)


@dataclasses.dataclass(frozen=True)
class FemTest:
    """One beam scenario of `fem_accuracy.SCENARIOS` on the page: its prescribed schedule in a line, and the headline
    metric of its metrics.json with the reference it is read against (`scale` and `unit` for display, metres to mm
    for the tip displacement; a `reference` of None shows the `reference_label` alone)."""

    name: str
    title: str
    schedule: str
    metric: str
    label: str
    reference: float | None
    reference_label: str
    scale: float = 1.0
    unit: str = ""
    digits: int = 3

    @property
    def scenario(self) -> fem_accuracy.Scenario:
        return fem_accuracy.SCENARIOS[self.name]


FEM_TESTS = (
    FemTest(
        "extension",
        "Extension: hanging beam under gravity along its axis",
        "Clamped at one end and hanging under gravity along its axis (g = 9.81 m/s^2 towards the free end), no "
        "prescribed motion, 300 frames (10 s); the tip extension is read against the analytic rho g L^2 / 2E.",
        "tip_displacement_final",
        "tip displacement",
        round(1000.0 * fem_accuracy.analytic_extension_tip(), 6),  # rho g L^2 / 2E = 9.81 mm
        "analytic",
        scale=1000.0,
        unit="mm",
        digits=2,
    ),
    FemTest(
        "stretch",
        "Stretch: far face pulled to twice the length",
        "Far face translated along the axis to twice the rest length over 200 frames (6.67 s), then held to frame "
        "400 (13.3 s), no gravity; lateral contraction of the mid section at the end.",
        "lateral_contraction",
        "lateral contraction",
        0.770,
        "study reference",
    ),
    FemTest(
        "twist",
        "Twist: far face turned one full turn",
        "Far face turned one full turn about the axis over 200 frames (6.67 s), then held to frame 300 (10 s), no "
        "gravity; minimum centre Jacobian ratio at the peak (frame 200).",
        "min_centre_jacobian_ratio_peak",
        "min centre J ratio at the peak",
        None,
        "> 0: no cell inverted at the peak",
    ),
    FemTest(
        "compression_release",
        "Compression and release: far face pushed to half the length, then released",
        "Far face pushed along the axis to half the rest length over 100 frames (3.33 s), held to frame 150 (5 s), "
        "then released, no gravity; length recovery ratio at frame 400 (13.3 s).",
        "length_recovery_ratio",
        "length recovery ratio",
        1.0,
        "full recovery",
    ),
)


# ----------------------------------------------------------------------------------------------- bodies


def box_occupancy(counts=BOX_COUNTS) -> np.ndarray:
    return np.ones(tuple(counts), dtype=bool)


def l_occupancy(counts=BOX_COUNTS) -> np.ndarray:
    """An L of the lattice: the box with the +x half of its far half (z >= nz / 2) removed, a 6 x 6 x 12 foot and
    a 3 x 6 x 12 leg for the default counts."""
    occ = np.ones(tuple(counts), dtype=bool)
    occ[counts[0] // 2 :, :, counts[2] // 2 :] = False
    return occ


BODIES = (("box", box_occupancy), ("lshape", l_occupancy))


def lattice_tets(occupancy) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The tetrahedral mesh of a voxel occupancy [nx, ny, nz] with `add_soft_grid`'s decomposition (five
    positively oriented tetrahedra per cell, alternating with the cell parity). Returns the present lattice
    corners [N,3] (int, lexicographic order), corner_id [nx+1, ny+1, nz+1] (-1 where absent), the cells' corner
    ids [C,8] in `hex.CORNER_OFFSETS` order and the tetrahedra [T,4]."""
    occ = np.asarray(occupancy, dtype=bool)
    present = pinning.present_corners(torch.as_tensor(occ), occ.shape).numpy()
    corners = np.argwhere(present)
    corner_id = np.full(present.shape, -1, dtype=np.int64)
    corner_id[present] = np.arange(len(corners))
    voxels = np.argwhere(occ)  # [C,3]
    offsets = hx.CORNER_OFFSETS.numpy()
    cells = corner_id[tuple((voxels[:, None, :] + offsets[None, :, :]).reshape(-1, 3).T)].reshape(-1, 8)
    odd = np.array([[_V[v] for v in tet] for tet in _TETS_ODD])
    even = np.array([[_V[v] for v in tet] for tet in _TETS_EVEN])
    parity = (voxels[:, 0] & 1) ^ (voxels[:, 1] & 1) ^ (voxels[:, 2] & 1)
    local = np.where(parity[:, None, None] == 1, odd[None], even[None])  # [C,5,4]
    tets = cells[np.arange(len(voxels))[:, None, None], local].reshape(-1, 4)
    return corners, corner_id, cells, tets


def exposed_quads(occupancy, cells: np.ndarray) -> np.ndarray:
    """Exposed voxel faces as corner-id quads [Q,4] (the renderer's `FACE_CORNERS` order per face)."""
    occ = np.asarray(occupancy, dtype=bool)
    padded = np.pad(occ, 1)
    voxels = np.argwhere(occ)
    quads = []
    for f, d in enumerate(shapes.FACE_NEIGHBOURS):  # -x, +x, -y, +y, -z, +z: the hex face order
        nb = padded[
            1 + d[0] : 1 + d[0] + occ.shape[0], 1 + d[1] : 1 + d[1] + occ.shape[1], 1 + d[2] : 1 + d[2] + occ.shape[2]
        ]
        exposed = ~nb[tuple(voxels.T)]
        quads.append(cells[exposed][:, list(render_scenes.FACE_CORNERS[f])])
    return np.concatenate(quads)


def tet_determinants(positions: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """det [T] of the edge matrix of every tetrahedron (six times its signed volume)."""
    v = positions[tets]
    return np.linalg.det(np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], axis=-1))


def cell_jacobians(positions_cells: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """det F [C] of the trilinear deformation gradient at every cell centre, positions in cells (1 at rest)."""
    x = positions_cells[cells]  # [C,8,3]
    F = np.einsum("cka,kb->cab", x, _G_CENTRE)
    return np.linalg.det(F)


# ----------------------------------------------------------------------------------------------- specs and pose


def case_seed(case_index: int) -> int:
    return SEED * 100 + int(case_index)


def draw_case(case: Case, counts, seed: int, tries: int = 10_000) -> tuple[dict, dict]:
    """The (pin spec, manipulation spec) of `case` for a body of `counts` cells from `np.random.default_rng(seed)`:
    the pin spec is redrawn until `case.accepts` it; `separate` cases get their exact factor."""
    rng = np.random.default_rng(seed)
    for _ in range(tries):
        spec = pinning.sample_pin_spec(rng, counts, case.pin_mode)
        if case.accepts(spec, counts):
            break
    else:
        raise RuntimeError(f"{case.name}: no acceptable pin spec in {tries} draws")
    extra = {"separate_factor": (case.factor, case.factor)} if case.factor is not None else {}
    manip = pinning.sample_manipulation(rng, case.manipulation, counts, spec, duration_range=DURATION_RANGE, **extra)
    return spec, manip


def rotation_to_up(normal) -> np.ndarray:
    """The proper rotation taking `normal` to world +y (up) by the shortest turn; a half turn about x for -y."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    up = np.array([0.0, 1.0, 0.0])
    c = float(n @ up)
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(n, up)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K * ((1.0 - c) / float(v @ v))


def clearance(counts, h: float) -> float:
    """Height of the body's lowest rest corner above the reference floor: its longest extent plus two cells, so a
    body swinging or drooping about its pins stays above the floor of the pictures."""
    return float(max(counts)) * h + 2.0 * h


def body_pose(spec: dict, manip: dict, counts, h: float) -> tuple[np.ndarray, np.ndarray]:
    """(R [3,3], t [3]) with X_world = R @ (X_cells * h) + t: `hanging` turns the pin's face normal
    (`pinning.hanging_face`) up, every other mode lies the body with its long axis horizontal (`LYING`); the body
    is centred horizontally on the origin with its lowest rest corner at `clearance`."""
    R = LYING
    if manip.get("kind") == "hanging":
        face = pinning.hanging_face(spec)
        if face is not None:
            R = rotation_to_up(hx.FACE_NORMALS[face].numpy())
    extent = np.asarray(counts, dtype=float) * h
    box = (hx.CORNER_OFFSETS.numpy() * extent) @ R.T
    lo, hi = box.min(0), box.max(0)
    t = np.array([-0.5 * (lo[0] + hi[0]), clearance(counts, h) - lo[1], -0.5 * (lo[2] + hi[2])])
    return R, t


def prescribed_world(manip, rest_cells, groups, step: float, R, t, h: float, dt: float):
    """World positions [P,3] (m) and velocities [P,3] (m/s) of the pinned corners at physical step `step`: the
    lattice-frame `pinning.prescribed_pinned` / `prescribed_velocity` in metres and seconds, mapped by the pose."""
    p = pinning.prescribed_pinned(manip, rest_cells, groups, step).numpy()
    v = pinning.prescribed_velocity(manip, rest_cells, groups, step).numpy()
    return (p * h) @ R.T + t, (v * h / dt) @ R.T


def quad_colours(quads: np.ndarray, corner_groups: np.ndarray) -> np.ndarray:
    """tab10 colour id per quad: the body colour, the group's pin colour when all four corners are pinned in that
    group, its lighter partner when the quad only touches a pinned corner (single-corner pins stay visible)."""
    g = corner_groups[quads]  # [Q,4]
    ids = np.full(len(quads), BODY_COLOUR, dtype=np.int64)
    for group, (_full, part) in PIN_COLOURS.items():
        ids[(g == group).any(1)] = part
    for group, (full, _part) in PIN_COLOURS.items():
        ids[(g == group).all(1)] = full
    return ids


def far_face(rest: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Corner ids of a beam's far face: the corners at the maximum rest coordinate along the beam axis (the axis of
    the longest rest extent unless given)."""
    rest = np.asarray(rest, dtype=np.float64)
    if axis is None:
        axis = int(np.argmax(np.ptp(rest, axis=0)))
    return np.nonzero(np.isclose(rest[:, axis], rest[:, axis].max()))[0]


def fem_corner_groups(count: int, fixed, far=None) -> np.ndarray:
    """Pin group per corner for `quad_colours`: the clamp `fixed` is group 0, the driven far face (when given) the
    moving group 1, -1 elsewhere."""
    groups = np.full(int(count), -1, dtype=np.int64)
    groups[np.asarray(fixed, dtype=np.int64)] = 0
    if far is not None:
        groups[np.asarray(far, dtype=np.int64)] = 1
    return groups


# ----------------------------------------------------------------------------------------------- simulation


def frame_metrics(X: np.ndarray, X0: np.ndarray, cells, tets, det0, h: float) -> dict:
    ratios = tet_determinants(X, tets) / det0
    return {
        "max_displacement_m": float(np.linalg.norm(X - X0, axis=1).max()),
        "min_cell_jacobian": float(cell_jacobians(X / h, cells).min()),
        "min_tet_volume_ratio": float(ratios.min()),
        "inverted_tets": int((ratios <= 0.0).sum()),
    }


def summarise_rows(rows: list) -> dict:
    """The run summary of per-frame `frame_metrics` rows as the page shows it: the maximum displacement and the
    minimum Jacobian / tetrahedron volume ratio over the run, whether any tetrahedron inverted."""
    return {
        "frames_done": len(rows) - 1,
        "max_displacement_m": max(r["max_displacement_m"] for r in rows),
        "final_displacement_m": rows[-1]["max_displacement_m"],
        "min_cell_jacobian": min(r["min_cell_jacobian"] for r in rows),
        "min_tet_volume_ratio": min(r["min_tet_volume_ratio"] for r in rows),
        "inverted_tets_max": max(r["inverted_tets"] for r in rows),
        "any_inverted": any(r["inverted_tets"] > 0 for r in rows),
    }


def trajectory_stats(positions, rest, cells, tets, h: float) -> tuple[list, dict]:
    """Per-frame `frame_metrics` rows of a recorded trajectory [F+1,N,3] (metres) against its rest positions, and
    their `summarise_rows` summary."""
    rest = np.asarray(rest, dtype=np.float64)
    det0 = tet_determinants(rest, tets)
    rows = [frame_metrics(np.asarray(X, dtype=np.float64), rest, cells, tets, det0, h) for X in positions]
    return rows, summarise_rows(rows)


def simulate_case(occupancy, spec: dict, manip: dict, device: str, seconds: float = SECONDS) -> dict:
    """Run one case with Newton's VBD. Returns frames (world positions [N,3] in metres at 30 fps, the rest first),
    the per-frame metrics, the surface quads with their colour ids, the pose and the error text of a non-finite
    state (None when the run completed)."""
    import warp as wp

    import newton
    import newton.solvers

    h, dt = CELL_SIZE, TIME_STEP
    occ = np.asarray(occupancy, dtype=bool)
    counts = occ.shape
    corners, corner_id, cells, tets = lattice_tets(occ)
    quads = exposed_quads(occ, cells)
    mask, groups = pinning.pin_mask(spec, counts, torch.as_tensor(occ))
    mask_np, groups_np = mask.numpy(), groups.numpy()
    pinned = corner_id[mask_np]  # [P] corner ids, lexicographic like mask.nonzero()
    rest_cells = torch.as_tensor(np.argwhere(mask_np), dtype=torch.float64)
    pin_groups = torch.as_tensor(groups_np[mask_np], dtype=torch.long)
    corner_groups = groups_np[tuple(corners.T)]  # [N]
    R, t = body_pose(spec, manip, counts, h)
    X0 = (corners.astype(np.float64) * h) @ R.T + t
    det0 = tet_determinants(X0, tets)
    if not np.all(det0 > 0.0):
        raise RuntimeError("rest tetrahedra are not positively oriented")

    E, nu, rho, eta = (float(MATERIAL[k]) for k in ("E", "nu", "rho", "eta"))
    k_mu, k_lambda = E / (2.0 * (1.0 + nu)), E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, GRAVITY, 0.0))  # world y up
    for x in X0:
        builder.add_particle(wp.vec3(*(float(c) for c in x)), wp.vec3(0.0), 1.0)
    for i, j, k, m in tets.tolist():
        builder.add_tetrahedron(i, j, k, m, k_mu, k_lambda, eta)
    if len(builder.tet_indices) != len(tets):
        raise RuntimeError("the builder rejected tetrahedra of the lattice")
    mass = np.zeros(len(X0))
    for c in range(4):
        np.add.at(mass, tets[:, c], rho * det0 / 24.0)  # tetrahedral rest-volume lumping, rho V / 4 per vertex
    mass[pinned] = 0.0  # kinematic: zero mass and inverse mass
    builder.particle_mass = mass.tolist()
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(
        model, iterations=ITERATIONS, particle_enable_self_contact=False, particle_enable_tile_solve=True
    )
    states = [model.state(), model.state()]
    control = model.control()
    idx = wp.array(pinned.astype(np.int32), dtype=wp.int32, device=model.device)
    pos_buf = wp.empty(len(pinned), dtype=wp.vec3, device=model.device)
    vel_buf = wp.empty(len(pinned), dtype=wp.vec3, device=model.device)
    views = [(wp.indexedarray(s.particle_q, [idx]), wp.indexedarray(s.particle_qd, [idx])) for s in states]

    frames, rows, error = [X0.copy()], [dict(frame_metrics(X0, X0, cells, tets, det0, h), pin_drift_m=0.0)], None
    for f in range(int(round(seconds * FPS))):
        for s in range(SUBSTEPS):
            step = f * SUBSTEPS + s + 1  # the physical step this substep ends at
            p, v = prescribed_world(manip, rest_cells, pin_groups, float(step), R, t, h, dt)
            pos_buf.assign(p.astype(np.float32))
            vel_buf.assign(v.astype(np.float32))
            wp.copy(views[0][0], pos_buf)
            wp.copy(views[0][1], vel_buf)
            states[0].clear_forces()
            solver.step(states[0], states[1], control, None, dt)
            states.reverse()
            views.reverse()
        X = states[0].particle_q.numpy().astype(np.float64)
        if not np.isfinite(X).all():
            error = f"non-finite particle positions at frame {f + 1} (t = {(f + 1) / FPS:.2f} s)"
            break
        frames.append(X)
        rows.append(dict(frame_metrics(X, X0, cells, tets, det0, h), pin_drift_m=float(np.abs(X[pinned] - p).max())))
    return {
        "frames": frames,
        "rows": rows,
        "quads": quads,
        "quad_ids": quad_colours(quads, corner_groups),
        "pinned": int(len(pinned)),
        "particles": int(len(X0)),
        "tets": int(len(tets)),
        "R": R.tolist(),
        "t": t.tolist(),
        "error": error,
    }


# ----------------------------------------------------------------------------------------------- rendering


def _save_gif(images: list, path: Path, stride: int) -> None:
    """A real-time GIF of every `stride`-th 30 fps frame."""
    images[0].save(path, save_all=True, append_images=images[1:], duration=round(stride * 1000 / FPS), loop=0)


def render_case(result: dict, title: str, out: Path, name: str, stride: int = 1, max_gif_bytes=None) -> dict:
    """GIF in real time (every `stride`-th 30 fps frame) plus first / last PNG of a simulated case; the camera frames
    the whole run and the reference floor sits just under its lowest excursion. A GIF over `max_gif_bytes` is saved
    again from every second rendered frame (the captions stay with their frames). Returns the file names, the GIF's
    frame count and stride."""
    every = np.concatenate(result["frames"])
    lo, hi = every.min(0), every.max(0)
    plane = float(lo[1]) - 0.5 * CELL_SIZE
    frames, rows = result["frames"][::stride], result["rows"][::stride]
    stats = [(i * stride * SUBSTEPS, 0.0, r["inverted_tets"], 0, 0) for i, r in enumerate(rows)]

    def caption(i, _s):
        r = rows[i]
        return (
            f"{title}\nt = {i * stride / FPS:.2f} s, max displacement {r['max_displacement_m']:.3f} m, "
            f"min cell J {r['min_cell_jacobian']:.2f}, inverted tets {r['inverted_tets']}"
        )

    images = render_scenes.render_frames(
        frames, stats, result["quads"], result["quad_ids"], [], plane, TIME_STEP, title, 1, caption, (lo, hi)
    )
    gif, first, last = f"{name}.gif", f"{name}_first.png", f"{name}_last.png"
    _save_gif(images, out / gif, stride)
    images[0].save(out / first)
    images[-1].save(out / last)
    kept = images
    if max_gif_bytes is not None and (out / gif).stat().st_size > max_gif_bytes:
        kept, stride = images[::2], 2 * stride
        _save_gif(kept, out / gif, stride)
    return {"gif": gif, "first": first, "last": last, "frames": len(kept), "frame_stride": stride}


def _round(value):
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, list):
        return [_round(v) for v in value]
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    return value


def run_case(case: Case, body: str, occupancy, case_index: int, out_root: Path, device: str, seconds: float) -> dict:
    """Simulate, render and record one (body, case); any exception becomes the entry's `error`."""
    name = f"{body}_{case.name}"
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    counts = tuple(int(n) for n in np.asarray(occupancy).shape)
    spec, manip = draw_case(case, counts, case_seed(case_index))
    entry = {
        "name": name,
        "case": case.name,
        "title": case.title,
        "body": body,
        "cell_counts": list(counts),
        "cells": int(np.asarray(occupancy).sum()),
        "pin_spec": spec,
        "manipulation": _round(manip),
        "seed": case_seed(case_index),
        "seconds": seconds,
        "error": None,
    }
    t0 = time.time()
    try:
        result = simulate_case(occupancy, spec, manip, device, seconds)
        rows = result["rows"]
        entry.update(
            {
                "particles": result["particles"],
                "tets": result["tets"],
                "pinned": result["pinned"],
                "pose_R": _round(result["R"]),
                "pose_t": _round(result["t"]),
                **summarise_rows(rows),
                "pin_drift_m": max(r["pin_drift_m"] for r in rows),
                "error": result["error"],
            }
        )
        entry.update(render_case(result, f"{body}: {case.title}", out, name))
        (out / "frames.json").write_text(json.dumps([_round(r) for r in rows]) + "\n")
    except Exception as exc:  # a VBD failure is recorded on the page rather than stopping the run
        entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["traceback"] = traceback.format_exc()
    entry["wall_seconds"] = round(time.time() - t0, 1)
    (out / "stats.json").write_text(json.dumps(entry, indent=1) + "\n")
    print(
        f"{name}: "
        + (
            f"max displacement {entry['max_displacement_m']:.3f} m, min J {entry['min_cell_jacobian']:.3f}, "
            f"inverted {entry['inverted_tets_max']}, pin drift {entry['pin_drift_m']:.1e} m"
            if "max_displacement_m" in entry
            else "no result"
        )
        + (f", ERROR {entry['error']}" if entry["error"] else "")
        + f", {entry['wall_seconds']} s",
        flush=True,
    )
    return entry


# ----------------------------------------------------------------------------------------------- FEM tests


def load_fem_trajectory(path: Path, h: float = fem_accuracy.CELL_SIZE) -> dict:
    """A trajectory.npz of the 2026-09-30 harness as the gallery needs it: positions [F+1,N,3] (metres, frame 0 the
    rest), times, rest, the clamp's corner ids (`fixed`), the far face, the cell counts, the cells [C,8], and the
    lattice's tetrahedra and exposed quads. The corners must be the full box lattice in lexicographic order with the
    cells in `hex.CORNER_OFFSETS` order (checked), so `lattice_tets` and `exposed_quads` index them directly."""
    with np.load(path) as z:
        positions = z["positions"].astype(np.float64)
        times = z["times"].astype(np.float64)
        rest = z["rest_positions"].astype(np.float64)
        fixed = z["fixed_indices"].astype(np.int64)
        cells = z["cell_corner_indices"].astype(np.int64)
    counts = tuple(int(round(float(v))) for v in np.ptp(rest, axis=0) / h)
    occupancy = box_occupancy(counts)
    corners, _corner_id, lattice_cells, tets = lattice_tets(occupancy)
    if len(corners) != len(rest) or not np.allclose(corners * h + rest.min(0), rest, atol=1e-6 * h):
        raise ValueError(f"{path}: the corners are not the {counts} lattice in lexicographic order")
    if lattice_cells.shape != cells.shape or not np.array_equal(lattice_cells, cells):
        raise ValueError(f"{path}: the cells are not in hex.CORNER_OFFSETS order")
    return {
        "positions": positions,
        "times": times,
        "rest": rest,
        "fixed": fixed,
        "far": far_face(rest),
        "counts": counts,
        "cells": cells,
        "tets": tets,
        "quads": exposed_quads(occupancy, cells),
    }


def fem_pose(scenario: fem_accuracy.Scenario, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(R [3,3], t [3]) with X_world = R @ X + t of a beam trajectory in the pictures: a scenario under gravity hangs
    with gravity down (the clamp on top), the driven ones lie with the axis horizontal (`LYING`); the whole run is
    centred horizontally on the origin with its lowest excursion at y = 0."""
    g = np.asarray(scenario.gravity, dtype=np.float64)
    R = rotation_to_up(-g) if np.linalg.norm(g) > 0.0 else LYING
    every = np.asarray(positions, dtype=np.float64).reshape(-1, 3) @ R.T
    lo, hi = every.min(0), every.max(0)
    return R, np.array([-0.5 * (lo[0] + hi[0]), -lo[1], -0.5 * (lo[2] + hi[2])])


def fem_headline(test: FemTest, metrics: dict) -> dict:
    """The scenario's headline metric from its metrics.json in display units next to its reference."""
    value = metrics.get(test.metric)
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return {
        "key": test.metric,
        "label": test.label,
        "value": value if number else None,
        "shown": float(value) * test.scale if number else None,
        "unit": test.unit,
        "digits": test.digits,
        "reference": test.reference,
        "reference_label": test.reference_label,
    }


def render_fem_test(test: FemTest, source: Path, out_root: Path, max_gif_bytes=FEM_GIF_MAX_BYTES) -> dict:
    """Render and record one scenario from <source>/<scenario>/{trajectory.npz, metrics.json} under
    <out>/fem_<scenario>/ (nothing is simulated; every recorded frame at 30 fps, every second one when the GIF
    outgrows `max_gif_bytes`); any exception becomes the entry's `error`."""
    name = f"fem_{test.name}"
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    scenario = test.scenario
    entry = {
        "name": name,
        "scenario": test.name,
        "title": test.title,
        "schedule": test.schedule,
        "source": str(source / test.name),
        "error": None,
    }
    t0 = time.time()
    try:
        beam = load_fem_trajectory(source / test.name / "trajectory.npz")
        metrics = json.loads((source / test.name / "metrics.json").read_text())
        run_file = source / test.name / "run.json"
        solver = json.loads(run_file.read_text()).get("solver", {}) if run_file.is_file() else {}
        rows, summary = trajectory_stats(
            beam["positions"], beam["rest"], beam["cells"], beam["tets"], fem_accuracy.CELL_SIZE
        )
        driven = scenario.motion != "none"
        groups = fem_corner_groups(len(beam["rest"]), beam["fixed"], beam["far"] if driven else None)
        R, t = fem_pose(scenario, beam["positions"])
        result = {
            "frames": [X @ R.T + t for X in beam["positions"]],
            "rows": rows,
            "quads": beam["quads"],
            "quad_ids": quad_colours(beam["quads"], groups),
        }
        entry.update(
            {
                "cell_counts": list(beam["counts"]),
                "cells": int(len(beam["cells"])),
                "particles": int(len(beam["rest"])),
                "tets": int(len(beam["tets"])),
                "pinned": int(len(beam["fixed"])),
                "far_face": int(len(beam["far"])) if driven else 0,
                "seconds": float(beam["times"][-1]),
                "vbd_iterations": solver.get("iterations_per_substep"),
                "pose_R": _round(R.tolist()),
                "pose_t": _round(t.tolist()),
                **summary,
                "headline": fem_headline(test, metrics),
                "metrics": {k: v for k, v in metrics.items() if not isinstance(v, (list, dict))},
            }
        )
        entry.update(render_case(result, test.title, out, name, max_gif_bytes=max_gif_bytes))
        (out / "frames.json").write_text(json.dumps([_round(r) for r in rows]) + "\n")
    except Exception as exc:  # a missing or malformed reference is recorded on the page rather than stopping the run
        entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["traceback"] = traceback.format_exc()
    entry["wall_seconds"] = round(time.time() - t0, 1)
    (out / "stats.json").write_text(json.dumps(entry, indent=1) + "\n")
    head = entry.get("headline") or {}
    unit = f" {head['unit']}" if head.get("unit") else ""
    print(
        f"{name}: "
        + (
            f"{head['label']} {_num(head['shown'], head['digits'])}{unit}, "
            f"max displacement {entry['max_displacement_m']:.3f} m, min J {entry['min_cell_jacobian']:.3f}, "
            f"inverted {entry['inverted_tets_max']}"
            if "max_displacement_m" in entry
            else "no result"
        )
        + (f", ERROR {entry['error']}" if entry["error"] else "")
        + f", {entry['wall_seconds']} s",
        flush=True,
    )
    return entry


# ----------------------------------------------------------------------------------------------- page


def _esc(value) -> str:
    return render_scenes._esc(value)


def _num(value, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"


def _media_html(e: dict) -> str:
    """The GIF with its first / last / stats links, or the no-frames note of a failed entry."""
    name = _esc(e.get("name"))
    if not e.get("gif"):
        return f"<span class='muted'>no frames</span> · <a href='{name}/stats.json'>stats</a>"
    return (
        f"<a href='{name}/{_esc(e['gif'])}'><img src='{name}/{_esc(e['gif'])}' alt='{name}' loading='lazy'></a>"
        f"<span class='small'><a href='{name}/{_esc(e['first'])}'>first</a> · <a href='{name}/{_esc(e['last'])}'>last</a>"
        f" · <a href='{name}/stats.json'>stats</a></span>"
    )


def _outcome_html(e: dict) -> str:
    """The run stats of an entry: displacement, Jacobian / volume minima, the inversion check and the mesh line."""
    if "max_displacement_m" not in e:
        return "<span class='muted'>—</span>"
    inverted = (
        f"<span class='bad'>yes, up to {_esc(e.get('inverted_tets_max'))} tets</span>"
        if e.get("any_inverted")
        else "<span class='ok'>no</span>"
    )
    details = [f"{_esc(e.get('frames_done'))} frames"]
    if "pin_drift_m" in e:
        details.append(f"pin drift {e['pin_drift_m']:.1e} m")
    details += [
        f"{_esc(e.get('particles'))} particles",
        f"{_esc(e.get('tets'))} tets",
        f"{_esc(e.get('pinned'))} pinned",
        f"{_esc(e.get('wall_seconds'))} s",
    ]
    return (
        f"max displacement {_num(e.get('max_displacement_m'))} m (final {_num(e.get('final_displacement_m'))} m)<br>"
        f"min cell J {_num(e.get('min_cell_jacobian'))}, min tet V/V0 {_num(e.get('min_tet_volume_ratio'))}<br>"
        f"element inverted: {inverted}<br>"
        f"<span class='small muted'>{', '.join(details)}</span>"
    )


def _headline_html(head: dict | None) -> str:
    """The headline metric of a FEM row in display units with its reference and the relative deviation."""
    if not head:
        return "<span class='muted'>—</span>"
    unit = f" {_esc(head['unit'])}" if head.get("unit") else ""
    shown, reference = head.get("shown"), head.get("reference")
    text = f"{_esc(head.get('label'))}: <strong>{_num(shown, head.get('digits', 3))}{unit}</strong>"
    if reference is None:
        return f"{text}<br><span class='small muted'>{_esc(head.get('reference_label'))}</span>"
    deviation = ""
    if shown is not None and reference:
        percent = round((shown / reference - 1.0) * 100.0, 1) + 0.0  # no "-0.0"
        deviation = f" ({percent:+.1f} %)"
    return (
        f"{text}<br><span class='small muted'>{_esc(head.get('reference_label'))} "
        f"{_num(reference, head.get('digits', 3))}{unit}{deviation}</span>"
    )


def fem_section_html(manifest: dict) -> list:
    """The FEM section: the beam and its reference solver, then one row per scenario with its schedule, GIF,
    headline metric and the gallery's run stats. Empty without FEM rows."""
    tests = manifest.get("fem_tests") or []
    if not tests:
        return []
    s = manifest.get("fem_settings", {})
    m = s.get("material", {})
    dt, h = s.get("dt"), s.get("h")
    iterations = sorted({e["vbd_iterations"] for e in tests if e.get("vbd_iterations") is not None})
    sources = sorted({str(Path(e["source"]).parent) for e in tests if e.get("source")})
    parts = [
        f"<h2 id='fem'>{_esc(FEM_SECTION_TITLE)}</h2>",
        f"<p class='muted'>The four clamped-beam scenarios of <code>fem_accuracy.SCENARIOS</code>: a beam of "
        f"{_esc(s.get('cell_counts'))} cells of {(h or 0.0) * 1000.0:g} mm, E {m.get('E', 0.0):g} Pa, "
        f"nu {_esc(m.get('nu'))}, rho {m.get('rho', 0.0):g} kg/m^3, eta {m.get('eta', 0.0):g} Pa s, dt 1/"
        f"{_esc(round(1 / dt) if dt else None)} s, {_esc(s.get('fps'))} recorded frames per second, the clamp kinematic "
        "and the far face driven as the scenario prescribes. The trajectories are the converged Newton SolverVBD "
        f"reference ({', '.join(str(i) for i in iterations) or '?'} iterations per substep) read from "
        f"<code>{_esc(', '.join(sources))}</code>; nothing is re-simulated here. The clamp is red / orange, the driven "
        "far face purple / pink. The headline metric is copied from each scenario's metrics.json; max displacement, "
        "min cell J (the trilinear centre Jacobian) and the inverted-tetrahedron check are the gallery's, at frame "
        "granularity.</p>",
        "<table><thead><tr><th>Scenario</th><th>VBD reference</th><th>Headline metric</th><th>Outcome</th></tr></thead><tbody>",
    ]
    for e in tests:
        err = e.get("error")
        status = f"<span class='bad'>FAILED: {_esc(err)}</span>" if err else "<span class='ok'>completed</span>"
        parts.append(
            f"<tr><td><strong>{_esc(e.get('name'))}</strong><br>{_esc(e.get('title'))}<br>"
            f"<span class='small muted'>{_esc(e.get('schedule'))}</span><br>{status}</td>"
            f"<td>{_media_html(e)}</td><td>{_headline_html(e.get('headline'))}</td><td>{_outcome_html(e)}</td></tr>"
        )
    parts.append("</tbody></table>")
    return parts


def gallery_html(manifest: dict) -> str:
    """The gallery page: the setup, then one row per case with its specs, GIF and outcome."""
    s = manifest.get("settings", {})
    m = s.get("material", {})
    dt = s.get("dt")
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_esc(manifest.get('title'))}</title>",
        "<style>body{font:15px/1.45 system-ui,sans-serif;max-width:1400px;margin:2em auto;padding:0 1em;color:#222}"
        "table{border-collapse:collapse;width:100%}td,th{border-top:1px solid #ddd;padding:8px 6px;vertical-align:top;text-align:left}"
        "th{background:#f4f5f7}img{max-width:420px;width:100%;border:1px solid #ddd;border-radius:6px;display:block}"
        "pre{font-size:12px;white-space:pre-wrap;margin:0;max-width:320px}.muted{color:#667}.bad{color:#a00;font-weight:600}"
        ".ok{color:#070}.small{font-size:12px}</style></head><body>",
        f"<h1>{_esc(manifest.get('title'))}</h1>",
        f"<p class='muted'>Newton SolverVBD, {_esc(s.get('iterations'))} iterations, dt 1/{_esc(round(1 / dt) if dt else None)} s, "
        f"{_esc(s.get('seconds'))} s per case; bodies of {_esc(s.get('cell_counts'))} cells (h = {_esc(s.get('h'))} m), "
        f"E {_esc(m.get('E'))} Pa, nu {_esc(m.get('nu'))}, rho {_esc(m.get('rho'))}, eta {_esc(m.get('eta'))} Pa s; five "
        "tetrahedra per cell, volume-lumped masses, gravity on, no ground contact (the floor is a reference plane under the "
        "lowest excursion). Pinned corners are kinematic (zero mass); prescribed positions and velocities "
        "(<code>pinning.prescribed_pinned</code> / <code>prescribed_velocity</code>, lattice frame) are assigned every "
        "substep. Quads fully pinned are red (group 0) or purple (the moving group 1 of two_patches); quads touching a "
        f"pinned corner orange / pink. Specs are <code>pinning.py</code> draws from seed {_esc(s.get('seed'))} (one draw per "
        "case, shared by both bodies). Min cell J is the trilinear centre Jacobian; it and the inverted-tetrahedron check "
        f"are taken at frame granularity (30 fps). Rendered {_esc(manifest.get('rendered_at'))}"
        + (f"; device {_esc(manifest.get('device'))}" if manifest.get("device") else "")
        + ".</p>",
        "<table><thead><tr><th>Case</th><th>Pin spec</th><th>Manipulation</th><th>VBD</th><th>Outcome</th></tr></thead><tbody>",
    ]
    for e in manifest.get("cases", []):
        err = e.get("error")
        status = f"<span class='bad'>FAILED: {_esc(err)}</span>" if err else "<span class='ok'>completed</span>"
        manip = dict(e.get("manipulation") or {})
        duration = manip.get("duration")
        ramp = (
            f"<br><span class='small muted'>ramp {_esc(duration)} steps = {duration * dt:.2f} s</span>"
            if duration and dt
            else ""
        )
        name = _esc(e.get("name"))
        parts.append(
            f"<tr><td><strong>{name}</strong><br>{_esc(e.get('title'))}<br><span class='small muted'>{_esc(e.get('body'))}, "
            f"{_esc(e.get('cells'))} cells of {_esc(e.get('cell_counts'))}</span><br>{status}</td>"
            f"<td><pre>{_esc(json.dumps(e.get('pin_spec'), indent=1))}</pre></td>"
            f"<td><pre>{_esc(json.dumps(manip, indent=1))}</pre>{ramp}</td>"
            f"<td>{_media_html(e)}</td><td>{_outcome_html(e)}</td></tr>"
        )
    parts.append("</tbody></table>")
    parts.extend(fem_section_html(manifest))
    parts.append("</body></html>")
    return "\n".join(parts)


def write_index(
    out_root: Path, entries: list, device: str, seconds: float, slug: str | None, fem_entries: list = ()
) -> dict:
    """manifest.json and index.html of <out>: the pinning cases first, then the FEM rows (`fem_tests`)."""
    manifest = {
        "title": "LIDO pinning modes under Newton VBD (2026-10-06)",
        "slug": slug,
        "url": f"{render_scenes.BASE_URL}/{slug}/index.html" if slug else None,
        "rendered_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "device": device,
        "settings": {
            "h": CELL_SIZE,
            "dt": TIME_STEP,
            "iterations": ITERATIONS,
            "fps": FPS,
            "seconds": seconds,
            "seed": SEED,
            "cell_counts": list(BOX_COUNTS),
            "material": MATERIAL,
            "duration_range": list(DURATION_RANGE),
        },
        "cases": [{k: v for k, v in e.items() if k != "traceback"} for e in entries],
        "fem_settings": {
            "h": fem_accuracy.CELL_SIZE,
            "dt": fem_accuracy.TIME_STEP,
            "fps": fem_accuracy.FPS,
            "cell_counts": list(fem_accuracy.CELL_COUNTS),
            "material": FEM_MATERIAL,
            "gif_max_bytes": FEM_GIF_MAX_BYTES,
        },
        "fem_tests": [{k: v for k, v in e.items() if k != "traceback"} for e in fem_entries],
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out_root / "index.html").write_text(gallery_html(manifest))
    return manifest


def saved_entries(out_root: Path) -> list:
    """The recorded cases of an earlier run (<out>/<body>_<case>/stats.json) in `BODIES` x `CASES` order."""
    entries = []
    for body, _make in BODIES:
        for case in CASES:
            path = out_root / f"{body}_{case.name}" / "stats.json"
            if path.is_file():
                entries.append(json.loads(path.read_text()))
    return entries


def saved_fem_entries(out_root: Path) -> list:
    """The recorded FEM rows of an earlier run (<out>/fem_<scenario>/stats.json) in `FEM_TESTS` order."""
    entries = []
    for test in FEM_TESTS:
        path = out_root / f"fem_{test.name}" / "stats.json"
        if path.is_file():
            entries.append(json.loads(path.read_text()))
    return entries


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--device", default="cuda:0", help="warp device of the VBD model")
    p.add_argument("--seconds", type=float, default=SECONDS)
    p.add_argument("--cases", nargs="+", default=[c.name for c in CASES], choices=[c.name for c in CASES])
    p.add_argument("--bodies", nargs="+", default=[b for b, _ in BODIES], choices=[b for b, _ in BODIES])
    p.add_argument("--publish-slug", default=None, help=f"publish <out> as this artifact (e.g. {SLUG})")
    p.add_argument(
        "--index-only",
        action="store_true",
        help="rebuild index.html from the saved rows, no simulation (the FEM rows are re-rendered only with --fem-tests)",
    )
    p.add_argument(
        "--fem-tests",
        type=Path,
        default=None,
        metavar="DIR",
        help="render the FEM section from this VBD reference (<DIR>/<scenario>/trajectory.npz and metrics.json); "
        f"a full run defaults to {FEM_TESTS_DIR} when it exists, --index-only keeps the saved rows unless given",
    )
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    entries = []
    if not args.index_only:
        for body, make in BODIES:
            if body not in args.bodies:
                continue
            occupancy = make()
            for i, case in enumerate(CASES):
                if case.name in args.cases:
                    entries.append(run_case(case, body, occupancy, i, args.out, args.device, args.seconds))
    entries = saved_entries(args.out) or entries
    fem_dir = args.fem_tests
    if fem_dir is None and not args.index_only and FEM_TESTS_DIR.is_dir():
        fem_dir = FEM_TESTS_DIR
    fem_entries = [render_fem_test(test, fem_dir, args.out) for test in FEM_TESTS] if fem_dir is not None else []
    fem_entries = saved_fem_entries(args.out) or fem_entries
    manifest = write_index(args.out, entries, args.device, args.seconds, args.publish_slug, fem_entries)
    failed = [e["name"] for e in entries + fem_entries if e.get("error")]
    print(
        f"{len(entries)} cases, {len(fem_entries)} FEM tests, {len(failed)} failed"
        + (f": {', '.join(failed)}" if failed else ""),
        flush=True,
    )
    if args.publish_slug:
        url = render_scenes.publish(args.out, args.publish_slug)
        print(f"gallery: {manifest['url']}" + (f" (publisher: {url})" if url else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
