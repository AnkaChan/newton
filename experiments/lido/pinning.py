# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pin selection and pinning modes of the training bodies (Anka, 2026-10-06: "more subtle pinning point selection
and pinning", after the beam-test regression traced to the data).

Everything here is in the BODY LATTICE FRAME and in normalised units: positions in cells (lattice corner (ix, iy, iz)
sits at (ix, iy, iz)), time in physical steps. The scene generator draws a pin spec and a manipulation spec per
clamped body (`sample_pin_spec`, `sample_manipulation`); the grid takes the corner mask (`pin_mask`); the runner asks
`prescribed_pinned` for the pinned corners' positions and velocities at every physical step and hands them to
`Step.advance(prescribed=..., prescribed_velocity=...)`. Specs are plain dicts of ints/floats/lists so they serialise
with the scene (JSON) and key the grid cache (`pin_key`).

Pin selection (`PIN_MODES`):
  face         every corner of one bounding-lattice face (the v5/v6 clamp).
  patch        a rectangle of corners on one face, 1 x 1 (a single corner) up to the whole face.
  strip        a run of corners along one lattice edge of the body (full or partial length).
  points       1-4 surface corners drawn anywhere on the surface.
  two_patches  a patch on each of two opposite faces (the stretch / twist / compression configuration).

Pinning modes (`MANIPULATIONS`):
  held      the pinned corners stay at their initial positions (the v5/v6 behaviour).
  hanging   held, with the body posed so that the pinned set is on top (the scene generator's pose choice).
  translate the pinned set moves rigidly along a drawn direction by a fraction of the body length.
  rotate    the pinned set turns rigidly about a drawn axis through its centroid (a bend or twist of the body).
  separate  two patches: the max-face patch moves along the body axis to a factor of the rest distance (stretch > 1,
            compression < 1); the min-face patch stays.
Motions ramp with a smoothstep over `duration` steps and then hold; `duration` is stretched so that no prescribed
corner moves faster than `MAX_SPEED` cells per step (the learned solver's per-query step cap).
"""

from __future__ import annotations

import math

import numpy as np
import torch

Tensor = torch.Tensor

PIN_MODES = ("face", "patch", "strip", "points", "two_patches")
PIN_MODE_WEIGHTS = (0.25, 0.30, 0.15, 0.15, 0.15)  # Anka's proposal of 2026-10-06
MANIPULATIONS = ("held", "hanging", "translate", "rotate", "separate")
MANIPULATION_WEIGHTS = (0.50, 0.20, 0.10, 0.10, 0.10)  # held 50 %, hanging 20 %, manipulated 30 %
MAX_SPEED = 0.05  # cells per physical step of any prescribed corner
DURATION_RANGE = (300, 900)  # physical steps of a manipulation ramp before the speed bound stretches it
FACES = ("xmin_face", "xmax_face", "ymin_face", "ymax_face", "zmin_face", "zmax_face")  # grid.FACE_PINS order


def face_axis_side(face: int) -> tuple[int, int]:
    """Lattice axis and side (0 = min, 1 = max) of face index 0..5 in `FACES` order."""
    return face // 2, face % 2


def _face_coordinate(face: int, counts) -> int:
    axis, side = face_axis_side(face)
    return 0 if side == 0 else int(counts[axis])


def _others(axis: int) -> tuple[int, int]:
    return tuple(a for a in range(3) if a != axis)  # type: ignore[return-value]


def _draw_rect(rng: np.random.Generator, n_u: int, n_v: int) -> list[int]:
    """Inclusive corner rectangle [u0, v0, u1, v1] on an (n_u + 1) x (n_v + 1) corner grid; the side lengths are
    drawn so that single corners, lines and large patches all occur (uniform over the log of the size)."""

    def side(n: int) -> int:
        return int(round(math.exp(rng.uniform(0.0, math.log(n + 1)))))  # 1 .. n+1 corners

    su, sv = min(side(n_u), n_u + 1), min(side(n_v), n_v + 1)
    u0 = int(rng.integers(0, n_u + 2 - su))
    v0 = int(rng.integers(0, n_v + 2 - sv))
    return [u0, v0, u0 + su - 1, v0 + sv - 1]


def sample_pin_spec(rng: np.random.Generator, cell_counts, mode: str | None = None, weights=PIN_MODE_WEIGHTS) -> dict:
    """A pin spec for a body of `cell_counts` cells; `mode` fixes the mode, else it is drawn with `weights`."""
    counts = tuple(int(v) for v in cell_counts)
    if mode is None:
        mode = PIN_MODES[int(rng.choice(len(PIN_MODES), p=np.asarray(weights) / np.sum(weights)))]
    if mode not in PIN_MODES:
        raise ValueError(f"unknown pin mode {mode!r}")
    if mode == "face":
        return {"mode": "face", "face": int(rng.integers(0, 6))}
    if mode == "patch":
        face = int(rng.integers(0, 6))
        u, v = _others(face_axis_side(face)[0])
        return {"mode": "patch", "face": face, "rect": _draw_rect(rng, counts[u], counts[v])}
    if mode == "strip":
        axis = int(rng.integers(0, 3))
        n = counts[axis]
        length = int(round(math.exp(rng.uniform(math.log(2.0), math.log(n + 1)))))  # 2 .. n+1 corners
        length = min(length, n + 1)
        i0 = int(rng.integers(0, n + 2 - length))
        return {
            "mode": "strip",
            "axis": axis,
            "side_b": int(rng.integers(0, 2)),
            "side_c": int(rng.integers(0, 2)),
            "range": [i0, i0 + length - 1],
        }
    if mode == "points":
        k = int(rng.integers(1, 5))
        corners = []
        for _ in range(k):
            face = int(rng.integers(0, 6))
            axis, _side = face_axis_side(face)
            corner = [int(rng.integers(0, counts[a] + 1)) for a in range(3)]
            corner[axis] = _face_coordinate(face, counts)
            corners.append(corner)
        return {"mode": "points", "corners": corners}
    axis = int(rng.integers(0, 3))
    u, v = _others(axis)
    return {
        "mode": "two_patches",
        "axis": axis,
        "rect_min": _draw_rect(rng, counts[u], counts[v]),
        "rect_max": _draw_rect(rng, counts[u], counts[v]),
    }


def face_spec(face_name: str) -> dict:
    """The pin spec of a whole lattice face by its `grid.FACE_PINS` name (the v5/v6 clamp)."""
    return {"mode": "face", "face": FACES.index(face_name)}


def pin_key(spec: dict | None) -> str:
    """Canonical string of a pin spec (grid-cache key; "none" for no pins)."""
    if spec is None:
        return "none"
    items = sorted(spec.items())
    return ";".join(f"{k}={v}" for k, v in items)


def _rect_mask(mask: Tensor, face: int, rect, counts) -> None:
    axis, _side = face_axis_side(face)
    u, v = _others(axis)
    index: list = [slice(None)] * 3
    index[axis] = _face_coordinate(face, counts)
    u0, v0, u1, v1 = (int(x) for x in rect)
    index[u] = slice(max(u0, 0), min(u1, counts[u]) + 1)
    index[v] = slice(max(v0, 0), min(v1, counts[v]) + 1)
    mask[tuple(index)] = True


def pin_groups(spec: dict, cell_counts) -> Tensor:
    """[nx+1, ny+1, nz+1] int8: -1 outside the pin set, 0 for the pinned set (the min-face patch of two_patches),
    1 for the max-face patch of two_patches (the moving one of `separate`)."""
    counts = tuple(int(v) for v in cell_counts)
    groups = torch.full((counts[0] + 1, counts[1] + 1, counts[2] + 1), -1, dtype=torch.int8)
    mode = spec["mode"]
    if mode == "face":
        m = torch.zeros_like(groups, dtype=torch.bool)
        _rect_mask(m, int(spec["face"]), [0, 0, 10**6, 10**6], counts)
        groups[m] = 0
    elif mode == "patch":
        m = torch.zeros_like(groups, dtype=torch.bool)
        _rect_mask(m, int(spec["face"]), spec["rect"], counts)
        groups[m] = 0
    elif mode == "strip":
        axis = int(spec["axis"])
        b, c = _others(axis)
        index: list = [slice(None)] * 3
        index[b] = 0 if int(spec["side_b"]) == 0 else counts[b]
        index[c] = 0 if int(spec["side_c"]) == 0 else counts[c]
        i0, i1 = (int(x) for x in spec["range"])
        index[axis] = slice(max(i0, 0), min(i1, counts[axis]) + 1)
        groups[tuple(index)] = 0
    elif mode == "points":
        for ix, iy, iz in spec["corners"]:
            groups[min(int(ix), counts[0]), min(int(iy), counts[1]), min(int(iz), counts[2])] = 0
    elif mode == "two_patches":
        axis = int(spec["axis"])
        m0 = torch.zeros_like(groups, dtype=torch.bool)
        m1 = torch.zeros_like(groups, dtype=torch.bool)
        _rect_mask(m0, 2 * axis, spec["rect_min"], counts)
        _rect_mask(m1, 2 * axis + 1, spec["rect_max"], counts)
        groups[m0] = 0
        groups[m1] = 1
    else:
        raise ValueError(f"unknown pin mode {mode!r}")
    return groups


def present_corners(occupancy: Tensor | None, cell_counts) -> Tensor:
    """[nx+1, ny+1, nz+1] bool: lattice corners touched by an occupied voxel (all corners for a full box)."""
    counts = tuple(int(v) for v in cell_counts)
    present = torch.zeros(counts[0] + 1, counts[1] + 1, counts[2] + 1, dtype=torch.bool)
    if occupancy is None:
        present[:] = True
        return present
    occ = torch.as_tensor(occupancy).to("cpu", torch.bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                present[dx : counts[0] + dx, dy : counts[1] + dy, dz : counts[2] + dz] |= occ
    return present


def pin_mask(spec: dict, cell_counts, occupancy: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """(mask [nx+1, ny+1, nz+1] bool, groups [nx+1, ny+1, nz+1] int8) of the pinned corners of a body. With an
    occupancy the mask keeps present corners only; a requested corner that is absent (a trimmed voxel shape) is
    moved to the nearest present corner, so the mask is never empty and every group keeps at least one corner."""
    counts = tuple(int(v) for v in cell_counts)
    groups = pin_groups(spec, counts)
    present = present_corners(occupancy, counts)
    wanted = groups >= 0
    kept = wanted & present
    if occupancy is not None and bool((wanted & ~present).any()):
        pres_idx = present.nonzero().to(torch.float64)  # [P,3]
        for g in (0, 1):
            miss = ((groups == g) & ~present).nonzero()
            if miss.numel() == 0 or bool(((groups == g) & present).any()):
                continue  # the group keeps corners: drop the absent ones (unless it would empty the group)
            d = torch.cdist(miss.to(torch.float64), pres_idx)
            near = pres_idx[d.argmin(1)].to(torch.long)
            for ix, iy, iz in near.tolist():
                kept[ix, iy, iz] = True
                groups[ix, iy, iz] = g
    groups = torch.where(kept, groups, torch.full_like(groups, -1))
    return kept, groups


def _smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def _unit(rng: np.random.Generator) -> list[float]:
    v = rng.normal(size=3)
    return [float(x) for x in v / (np.linalg.norm(v) + 1e-12)]


def sample_manipulation(
    rng: np.random.Generator,
    kind: str,
    cell_counts,
    spec: dict,
    duration_range=DURATION_RANGE,
    translate_fraction=(0.25, 1.0),
    rotate_angle=(0.5 * math.pi, 2.0 * math.pi),
    separate_factor=(0.5, 2.0),
) -> dict:
    """A manipulation spec of `kind` (`MANIPULATIONS`) for a body of `cell_counts` with pin spec `spec`. `separate`
    needs the two_patches pin mode (any other spec gets `translate` along the body's long axis instead). The
    duration is stretched so that the fastest prescribed corner stays within `MAX_SPEED` cells per step."""
    counts = tuple(int(v) for v in cell_counts)
    length = float(max(counts))
    duration = int(rng.integers(int(duration_range[0]), int(duration_range[1]) + 1))
    if kind in ("held", "hanging"):
        return {"kind": kind}
    if kind == "separate" and spec.get("mode") != "two_patches":
        kind = "translate"
    if kind == "translate":
        d = _unit(rng)
        amplitude = float(rng.uniform(*translate_fraction)) * length
        duration = max(duration, int(math.ceil(1.5 * amplitude / MAX_SPEED)))  # smoothstep peak speed = 1.5 x mean
        return {"kind": "translate", "direction": d, "amplitude": amplitude, "duration": duration}
    if kind == "rotate":
        axis = _unit(rng)
        angle = float(rng.uniform(*rotate_angle))
        mask, _groups = pin_mask(spec, counts)
        rest = mask.nonzero().to(torch.float64)
        radius = float((rest - rest.mean(0)).norm(dim=1).max()) if rest.shape[0] > 1 else 0.0  # farthest pinned corner
        duration = max(duration, int(math.ceil(1.5 * angle * radius / MAX_SPEED)) if radius > 0 else duration)
        return {"kind": "rotate", "axis": axis, "angle": angle, "duration": duration}
    if kind == "separate":
        factor = float(rng.uniform(*separate_factor))
        axis = int(spec["axis"])
        travel = abs(factor - 1.0) * float(counts[axis])
        duration = max(duration, int(math.ceil(1.5 * travel / MAX_SPEED)))
        return {"kind": "separate", "axis": axis, "factor": factor, "duration": duration}
    raise ValueError(f"unknown manipulation {kind!r}")


def _rotation(axis, angle: float) -> Tensor:
    a = torch.tensor(axis, dtype=torch.float64)
    a = a / a.norm()
    K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def prescribed_pinned(manip: dict, rest: Tensor, groups: Tensor, t: float) -> Tensor:
    """Positions [P,3] (body lattice frame, cells) of the pinned corners at physical step `t` under `manip`;
    `rest` [P,3] their rest positions, `groups` [P] int (0 / 1 as in `pin_groups`). `held` / `hanging` return the
    rest positions. Velocities are the difference of two calls one step apart."""
    rest = rest.to(torch.float64)
    kind = manip["kind"]
    if kind in ("held", "hanging"):
        return rest.clone()
    s = _smoothstep(float(t) / float(manip["duration"]))
    if kind == "translate":
        d = torch.tensor(manip["direction"], dtype=torch.float64)
        return rest + s * float(manip["amplitude"]) * d
    if kind == "rotate":
        c = rest.mean(0)
        R = _rotation(manip["axis"], s * float(manip["angle"]))
        return c + (rest - c) @ R.T
    if kind == "separate":
        axis = int(manip["axis"])
        moving = groups.to(torch.long) == 1
        if not bool(moving.any()):
            return rest.clone()
        c0 = rest[~moving].mean(0) if bool((~moving).any()) else rest.mean(0)
        c1 = rest[moving].mean(0)
        travel = (float(manip["factor"]) - 1.0) * float(c1[axis] - c0[axis])
        shift = torch.zeros(3, dtype=torch.float64)
        shift[axis] = s * travel
        return torch.where(moving[:, None], rest + shift, rest)
    raise ValueError(f"unknown manipulation {kind!r}")


def prescribed_velocity(manip: dict, rest: Tensor, groups: Tensor, t: float) -> Tensor:
    """Velocity [P,3] in cells per step at step `t`: position(t) - position(t - 1)."""
    return prescribed_pinned(manip, rest, groups, t) - prescribed_pinned(manip, rest, groups, t - 1.0)


def hanging_face(spec: dict) -> int | None:
    """The face whose outward normal the scene points upward for a `hanging` body: the pin's face for face / patch
    pins, the two_patches max face, the strip's side_b face, the first point's face; None if undetermined."""
    mode = spec["mode"]
    if mode in ("face", "patch"):
        return int(spec["face"])
    if mode == "two_patches":
        return 2 * int(spec["axis"]) + 1
    if mode == "strip":
        b = _others(int(spec["axis"]))[0]
        return 2 * b + int(spec["side_b"])
    return None
