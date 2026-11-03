# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The scene source of the Trainer (design chapter 4): :class:`SceneSourceV5` samples today's v5 scenes and builds
them on the chapter 1 builder, one Newton world per scene.

The sampler is today's ``scenes_v5.sample_scene`` (``experiments/lido``), borrowed unchanged through ``_legacy``
(decision 59), so the scenes are bit for bit the campaign's. What this module replaces is the realisation
(``scenes_v5.realise``, ``runner.scene_batch``): per batch it opens a world per scene, adds every body with
``ModelBuilderNIO.add_nio_body`` from a cached :class:`HexMesh`, pins the corners with ``pin_corners`` from
``pinning.pin_mask``, adds the scene's static faces as one static mesh shape and the ground plane with the scene's
contact constants as their shape material, finalises, writes the initial deformation and velocity fields into the
corner seeds (``fields.py``), sets the model's particle-side contact values, and keeps the prescribed-motion
schedule of the manipulated bodies for :meth:`SceneSourceV5.prescribe`. Everything is SI.

The schedule is the source's, never the solver's or the model's (decision 58): :meth:`SceneSourceV5.prescribe`
writes the pinned rows of a state before a physical step, as a Newton example drives its kinematic particles.
"""

from __future__ import annotations

import dataclasses
import math
import weakref
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import torch
import warp as wp

import newton

from . import fields
from ._legacy import (
    DISPLACEMENT_SCALE,
    contact_stiffness_floor,
    epoch_scene_seed,
    face_counts,
    face_spec,
    held_out_scene,
    lame,
    pin_mask,
    rotation_matrix,
    sample_scene,
    scene_mix,
    shape_library,
)
from .builder import ModelBuilderNIO
from .hex_mesh import HexMesh
from .jobs import Job

Tensor = torch.Tensor

TRANSLATE, ROTATE, SEPARATE = 0, 1, 2
_MOVING_KINDS = {"translate": TRANSLATE, "rotate": ROTATE, "separate": SEPARATE}

__all__ = ["NIOSceneConfig", "SceneSource", "SceneSourceV5", "Schedule"]


@runtime_checkable
class SceneSource(Protocol):
    """What the Trainer asks of a scene source (chapter 3, 3.4; chapter 4)."""

    def train(self, job: Job, epoch: int) -> tuple[newton.Model, float]:
        """The batch of ``job`` in ``epoch``: a finalised model of W worlds with its seeds set, and dt [s]."""
        ...

    def validation(self) -> list[tuple[newton.Model, float]]:
        """The fixed held-out batches; the source decides how many."""
        ...

    def prescribe(self, model: newton.Model, state: newton.State, steps: Tensor, dt: float) -> None:
        """Write the pinned rows of ``state`` for the manipulation times ``steps`` [W] (physical steps per world)."""
        ...


def _tuples(value):
    """Lists back to tuples, recursively (a config read from JSON)."""
    if isinstance(value, list):
        return tuple(_tuples(v) for v in value)
    return value


@dataclass
class NIOSceneConfig:
    """The part of today's ``TrainConfig`` that ``sample_scene`` reads, with today's names and defaults
    (``config.py`` of ``experiments/lido``), plus the two batch fields of chapter 4 (4.4)."""

    cell_size: float = 0.025  # h [m]
    time_step: float = 1.0 / 300.0  # dt [s]
    gravity: tuple = (0.0, -9.81, 0.0)  # the builder's gravity vector [m/s^2]; y is up
    scene_cells: int = 64000  # bodies are added until the scene reaches this many cells
    body_sides: tuple = (3, 12)  # cells per axis of a box body, drawn independently per axis
    drift_speed_range: tuple = (0.1, 0.5)  # m/s scene-wide drift speed
    placement_height: float = 1.0  # m: a body's lowest point lies between 2 cells and this above the ground
    placement_gap_cells: tuple = (1, 3)  # cells between the bounding boxes of placed bodies
    pinned_body_fraction: float = 0.25
    resting_body_fraction: float = 0.3
    static_scene_fraction: float = 0.0
    static_face_count_range: tuple = (0, 8)
    static_face_size_cells: tuple = (2, 10)
    scene_curriculum: bool = True
    scene_curriculum_epochs: tuple = (4, 20)
    scene_wave_speed_min: float = 15.0
    scene_wave_speed_band: float = 3.0
    scene_density_band: float = 10.0
    pinned_contact_face_fraction: float = 0.5
    body_shapes: str = "box"  # "box" or "voxel"
    shape_library_size: int = 2048
    shape_library_seed: int = 2026
    shape_cell_range: tuple = (27, 1728)
    shape_kind_weights: dict = field(default_factory=lambda: {"blob": 1.0})
    world_well: bool = True
    well_margin_cells: float = 2.0
    well_height_m: float = 1.5
    beam_fraction: float = 0.0
    beam_sides: tuple = ((4, 10), (4, 10), (20, 40))
    beam_pin: str = "end"
    pin_mode_weights: tuple = (1.0, 0.0, 0.0, 0.0, 0.0)  # over pinning.PIN_MODES
    manipulation_weights: tuple = (1.0, 0.0, 0.0, 0.0, 0.0)  # over pinning.MANIPULATIONS
    youngs_modulus_range: tuple = (1e3, 1e6)  # Pa
    poissons_ratio_range: tuple = (0.25, 0.49)
    density_range: tuple = (100.0, 1e4)  # kg/m^3
    damping_range: tuple = (10.0, 1000.0)
    strength_range: tuple = (0.02, 0.1)
    velocity_dt_range: tuple = (0.0, 0.1)
    perturbation_scale_range: tuple = (0.0, 1.0)
    contact_kappa_range: tuple = (10.0, 1000.0)  # kappa = ke / (E h)
    contact_static_penetration_max: float = 0.5  # the load floor's d_max in sample radii
    contact_beta_range: tuple = (0.0, 1.0)  # beta = kd / (ke dt)
    contact_mu_range: tuple = (0.0, 1.0)
    contact_friction_epsilon: float = 0.01  # carried for the scene record only; the solver's epsilon is chapter 5
    energy_floor_scale: float = 1.0  # carried for the scene record only; the floor is the Trainer's
    worlds_per_batch: int = 1  # W; the cell budget scene_cells is per world
    validation_batches: int = 2  # fixed held-out batches of W scenes

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> NIOSceneConfig:
        values = {k: (dict(v) if k == "shape_kind_weights" else _tuples(v)) for k, v in dict(d).items()}
        return cls(**values)


@dataclass
class Schedule:
    """The prescribed motion of one model's manipulated bodies (chapter 4, 4.5), flat float64 tensors on the
    model's device: part one per manipulated body (M rows), part two per pinned corner of one (P_m rows)."""

    world: Tensor  # [M] int64
    kind: Tensor  # [M] int64: TRANSLATE, ROTATE, SEPARATE
    origin: Tensor  # [M, 3] m: the body's lattice corner (0, 0, 0) in the world
    rotation: Tensor  # [M, 3, 3]: world = origin + rotation x
    translation: Tensor  # [M, 3] m: translate: amplitude x direction; separate: the travel of group 1; rotate: 0
    axis: Tensor  # [M, 3]: rotate: the unit axis
    angle: Tensor  # [M] rad: rotate: the full angle
    centre: Tensor  # [M, 3] m: rotate: the mean of the pinned rest positions
    duration: Tensor  # [M] steps of the ramp
    pin_corner: Tensor  # [P_m] int64: the nio:corner row
    pin_rest: Tensor  # [P_m, 3] m: rest position in the body frame
    pin_group: Tensor  # [P_m] int64: 0 or 1 of pinning.pin_groups
    pin_manipulation: Tensor  # [P_m] int64: the row of part one

    @property
    def empty(self) -> bool:
        return int(self.kind.shape[0]) == 0

    @staticmethod
    def none(device) -> Schedule:
        z = lambda *shape, dt=torch.float64: torch.zeros(*shape, dtype=dt, device=device)  # noqa: E731
        return Schedule(
            world=z(0, dt=torch.int64),
            kind=z(0, dt=torch.int64),
            origin=z(0, 3),
            rotation=z(0, 3, 3),
            translation=z(0, 3),
            axis=z(0, 3),
            angle=z(0),
            centre=z(0, 3),
            duration=z(0),
            pin_corner=z(0, dt=torch.int64),
            pin_rest=z(0, 3),
            pin_group=z(0, dt=torch.int64),
            pin_manipulation=z(0, dt=torch.int64),
        )


@dataclass
class _BodyRow:
    """What ``_build`` keeps per body between ``add_nio_body`` and the seeds."""

    world: int
    body: object  # BodySpec
    mesh: HexMesh
    corner_start: int
    rotation: np.ndarray  # [3, 3]
    origin: np.ndarray  # [3] m
    pin: np.ndarray | None  # bool [P], None for a free body
    groups: np.ndarray | None  # int [P], -1 outside the pinned set


def _smoothstep(u: Tensor) -> Tensor:
    u = u.clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-300)


def _face_mesh(faces) -> newton.Mesh:
    """The static quads of a scene as one triangle mesh: two triangles per quad, counter-clockwise seen from the
    quad normal (c2 - c0) x (c3 - c1), the winding Newton's mesh contact expects."""
    quads = np.asarray(faces, dtype=np.float64).reshape(-1, 4, 3)
    vertices = quads.reshape(-1, 3).astype(np.float32)
    base = 4 * np.arange(quads.shape[0], dtype=np.int32)[:, None]
    indices = np.concatenate(
        [base + np.array([[0, 1, 2]], dtype=np.int32), base + np.array([[0, 2, 3]], dtype=np.int32)], axis=1
    )
    return newton.Mesh(vertices, indices.reshape(-1), compute_inertia=False)


class SceneSourceV5:
    """Today's v5 scenes as batches of W Newton worlds (design chapter 4).

    Args:
        config: The scene configuration (4.4): the fields ``sample_scene`` reads plus ``worlds_per_batch`` and
            ``validation_batches``.
        seed: Master seed of the scene streams; the caller passes the training run's seed.
        device: Where the models are finalised and the fields drawn.
    """

    def __init__(self, *, config: NIOSceneConfig, seed: int, device):
        self.config = config
        self.seed = int(seed)
        self.device = torch.device(device)
        if config.body_shapes not in ("box", "voxel"):
            raise ValueError(f"body_shapes must be 'box' or 'voxel', got {config.body_shapes!r}")
        self.library = (
            shape_library(
                config.shape_library_size, config.shape_library_seed, config.shape_cell_range, config.shape_kind_weights
            )
            if config.body_shapes == "voxel"
            else None
        )
        self.meshes: dict[tuple, HexMesh] = {}
        self.scenes: list = []
        self.schedules: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    # ------------------------------------------------------------------------------------------ the protocol
    def train(self, job: Job, epoch: int) -> tuple[newton.Model, float]:
        W = int(self.config.worlds_per_batch)
        mix = scene_mix(self.config, int(epoch))
        scenes = [
            sample_scene(
                self.seed, epoch_scene_seed(int(epoch), int(job.seed) * W + w), self.config, validation=False, mix=mix
            )
            for w in range(W)
        ]
        return self._build(scenes)

    def validation(self) -> list[tuple[newton.Model, float]]:
        W = int(self.config.worlds_per_batch)
        batches = []
        for b in range(int(self.config.validation_batches)):
            scenes = [held_out_scene(self.seed, b * W + w, self.config) for w in range(W)]
            batches.append(self._build(scenes))
        return batches

    def prescribe(self, model: newton.Model, state: newton.State, steps: Tensor, dt: float) -> None:
        schedule = self.schedules.get(model)
        if schedule is None or schedule.empty:
            return
        device = schedule.pin_rest.device
        steps = torch.as_tensor(steps, device=device).to(torch.float64)
        m = schedule.pin_manipulation
        t = steps[schedule.world[m]]
        duration = schedule.duration[m]
        s = _smoothstep(t / duration)
        s_prev = _smoothstep((t - 1.0) / duration)
        x = self._prescribed_positions(schedule, m, s)
        x_prev = self._prescribed_positions(schedule, m, s_prev)
        rotation = schedule.rotation[m]
        q = schedule.origin[m] + torch.einsum("pij,pj->pi", rotation, x)
        qd = torch.einsum("pij,pj->pi", rotation, x - x_prev) / float(dt)
        corner_q = wp.to_torch(state.nio.corner_q)
        corner_qd = wp.to_torch(state.nio.corner_qd)
        corner_q[schedule.pin_corner] = q.to(corner_q.dtype)
        corner_qd[schedule.pin_corner] = qd.to(corner_qd.dtype)

    @staticmethod
    def _prescribed_positions(schedule: Schedule, m: Tensor, s: Tensor) -> Tensor:
        """x(s) [P_m, 3] in the body frame: today's ``pinning.prescribed_pinned`` for every row at once."""
        rest, group = schedule.pin_rest, schedule.pin_group
        kind = schedule.kind[m]
        moving = torch.where(kind == SEPARATE, group == 1, torch.ones_like(group, dtype=torch.bool))
        x_linear = rest + (s * moving.to(rest.dtype))[:, None] * schedule.translation[m]
        k = schedule.axis[m]
        theta = (s * schedule.angle[m])[:, None]
        v = rest - schedule.centre[m]
        cos, sin = torch.cos(theta), torch.sin(theta)
        x_rotated = (
            schedule.centre[m] + v * cos + torch.cross(k, v, dim=1) * sin + k * (k * v).sum(1, keepdim=True) * (1 - cos)
        )
        return torch.where((kind == ROTATE)[:, None], x_rotated, x_linear)

    # ----------------------------------------------------------------------------------------------- building
    def _mesh(self, body) -> HexMesh:
        h = float(self.config.cell_size)
        if body.shape is not None:
            key = ("voxel", int(body.shape))
            if key not in self.meshes:
                self.meshes[key] = HexMesh.create_from_voxels(self.library[body.shape], h)
        else:
            key = ("box", tuple(int(v) for v in body.cell_counts))
            if key not in self.meshes:
                self.meshes[key] = HexMesh.create_box(body.cell_counts, h)
        return self.meshes[key]

    def _pins(self, body, mesh: HexMesh) -> tuple[np.ndarray | None, np.ndarray | None]:
        """(pinned mask [P] bool, pin groups [P] int, -1 outside) of a pinned body at the mesh corners, from today's
        ``pinning.pin_mask`` on the body's lattice (and occupancy for a voxel body); (None, None) for a free body."""
        if not body.pinned:
            return None, None
        spec = body.pin_spec if body.pin_spec is not None else face_spec(body.pins)
        occupancy = torch.as_tensor(self.library[body.shape]) if body.shape is not None else None
        mask, groups = pin_mask(spec, body.cell_counts, occupancy)
        lattice = mesh.corner_lattice
        lx, ly, lz = lattice[:, 0], lattice[:, 1], lattice[:, 2]
        return mask.numpy()[lx, ly, lz], groups.numpy().astype(np.int64)[lx, ly, lz]

    def _contact_constants(self, scene, dt: float) -> tuple[float, float, float]:
        """(ke [N/m], kd [N s/m], mu) of one scene (4.5): kappa_drawn x E_ref x h floored by the load rule over the
        scene's bodies, beta ke dt, mu_f."""
        c, h = scene.contact, float(scene.h)
        g = math.sqrt(sum(float(v) * float(v) for v in scene.gravity))
        E_ref = math.exp(sum(math.log(float(b.material["E"])) for b in scene.bodies) / len(scene.bodies))
        floor = 0.0
        for b in scene.bodies:
            if b.shape is not None:
                n_face = int(face_counts(self.library[b.shape]).max())
            else:
                nx, ny, nz = b.cell_counts
                n_face = max(ny * nz, nx * nz, nx * ny)
            floor = max(
                floor,
                contact_stiffness_floor(
                    float(b.material["rho"]), g, h, b.cells, n_face, self.config.contact_static_penetration_max
                ),
            )
        ke = max(float(c["kappa_drawn"]) * E_ref * h, floor)
        return ke, float(c["beta"]) * ke * dt, float(c["mu_f"])

    def _build(self, scenes: list) -> tuple[newton.Model, float]:
        config = self.config
        h, dt = float(config.cell_size), float(config.time_step)
        builder = ModelBuilderNIO(up_axis=newton.Axis.Y, gravity=tuple(float(v) for v in config.gravity))
        rows: list[_BodyRow] = []
        constants = [self._contact_constants(scene, dt) for scene in scenes]
        corner_start = 0
        for w, scene in enumerate(scenes):
            builder.begin_world()
            for body in scene.bodies:
                mesh = self._mesh(body)
                rotation = rotation_matrix(body.quaternion)
                centre = 0.5 * h * np.asarray(body.cell_counts, dtype=np.float64)
                origin = np.asarray(body.position, dtype=np.float64) - rotation @ centre
                k_mu, k_lambda = lame(float(body.material["E"]), float(body.material["nu"]))
                vel = (0.0, 0.0, 0.0) if body.pinned else tuple(float(v) for v in body.velocity)
                index = builder.add_nio_body(
                    pos=origin,
                    rot=body.quaternion,
                    scale=1.0,
                    vel=vel,
                    mesh=mesh,
                    density=float(body.material["rho"]),
                    k_mu=k_mu,
                    k_lambda=k_lambda,
                    k_damp=float(body.material["eta"]),
                )
                pin, groups = self._pins(body, mesh)
                if pin is not None:
                    builder.pin_corners(index, pin)
                rows.append(_BodyRow(w, body, mesh, corner_start, rotation, origin, pin, groups))
                corner_start += mesh.vertex_count
            ke, kd, mu = constants[w]
            cfg = newton.ModelBuilder.ShapeConfig(ke=ke, kd=kd, mu=mu, has_shape_collision=False)
            if scene.static_faces:
                builder.add_shape_mesh(-1, mesh=_face_mesh(scene.static_faces), cfg=cfg, label=f"static_faces_w{w}")
            builder.add_ground_plane(cfg=cfg, label=f"ground_plane_w{w}")
            builder.end_world()
        model = builder.finalize(device=wp.device_from_torch(self.device))
        self._seed_states(model, rows, h, dt)
        model.soft_contact_ke = math.exp(sum(math.log(c[0]) for c in constants) / len(constants))
        model.soft_contact_kd = (
            math.exp(sum(math.log(c[1]) for c in constants) / len(constants))
            if all(c[1] > 0 for c in constants)
            else 0.0
        )
        model.soft_contact_mu = sum(c[2] for c in constants) / len(constants)
        self.schedules[model] = self._schedule(rows, h)
        self.scenes = list(scenes)
        return model, dt

    def _seed_states(self, model: newton.Model, rows: list[_BodyRow], h: float, dt: float) -> None:
        """The initial deformation and velocity fields into the corner seeds (4.5), then the proxy particles."""
        q = wp.to_torch(model.nio.corner_q)
        qd = wp.to_torch(model.nio.corner_qd)
        for row in rows:
            body, mesh = row.body, row.mesh
            sl = slice(row.corner_start, row.corner_start + mesh.vertex_count)
            lattice = torch.as_tensor(mesh.corner_lattice, device=self.device)
            generator = torch.Generator(device=self.device).manual_seed(int(body.seed))
            d = fields.multiscale_field(lattice, mesh.lattice_shape, generator, self.device)
            d = fields.rescale(d, float(body.perturbation_scale) * float(body.strength) * DISPLACEMENT_SCALE)
            v = fields.multiscale_field(lattice, mesh.lattice_shape, generator, self.device)
            v = fields.rescale(v, float(body.perturbation_scale) * float(body.velocity_dt))
            if row.pin is not None:
                pinned = torch.as_tensor(row.pin, device=self.device)
                d[pinned] = 0.0
                v[pinned] = 0.0
            rotation = torch.tensor(row.rotation, dtype=torch.float32, device=self.device)
            q[sl] += (d * h) @ rotation.T
            qd[sl] += (v * (h / dt)) @ rotation.T
        nio = model.nio
        if int(model.custom_frequency_counts.get("nio:proxy", 0)):
            corners = wp.to_torch(nio.hex_corners).long()[wp.to_torch(nio.proxy_cell).long()]  # [Vc, 8]
            weights = wp.to_torch(nio.proxy_weights)
            particle = wp.to_torch(nio.proxy_particle).long()
            particle_q = wp.to_torch(model.particle_q)
            particle_qd = wp.to_torch(model.particle_qd)
            particle_q[particle] = (q[corners] * weights[:, :, None]).sum(1)
            particle_qd[particle] = (qd[corners] * weights[:, :, None]).sum(1)

    def _schedule(self, rows: list[_BodyRow], h: float) -> Schedule:
        """The :class:`Schedule` of the manipulated bodies: today's ``body_pinning`` and ``sample_manipulation``
        specs as flat tensors, in metres."""
        manips, pins = [], []
        for row in rows:
            manip = row.body.manipulation
            if row.pin is None or manip is None or manip.get("kind") not in _MOVING_KINDS:
                continue
            m = len(manips)
            local = np.nonzero(row.pin)[0]
            rest = row.mesh.corner_lattice[local].astype(np.float64)  # cells, body lattice frame
            groups = np.clip(row.groups[local], 0, None).astype(np.int64)
            kind = _MOVING_KINDS[manip["kind"]]
            translation, axis, angle, centre = np.zeros(3), np.zeros(3), 0.0, np.zeros(3)
            if kind == TRANSLATE:
                translation = float(manip["amplitude"]) * np.asarray(manip["direction"], dtype=np.float64) * h
            elif kind == ROTATE:
                axis = _unit(np.asarray(manip["axis"], dtype=np.float64))
                angle = float(manip["angle"])
                centre = rest.mean(0) * h
            else:
                ax = int(manip["axis"])
                moving = groups == 1
                if moving.any():
                    c0 = rest[~moving].mean(0) if (~moving).any() else rest.mean(0)
                    c1 = rest[moving].mean(0)
                    translation[ax] = (float(manip["factor"]) - 1.0) * float(c1[ax] - c0[ax]) * h
            manips.append(
                (row.world, kind, row.origin, row.rotation, translation, axis, angle, centre, float(manip["duration"]))
            )
            pins.append((row.corner_start + local, rest * h, groups, np.full(len(local), m, dtype=np.int64)))
        if not manips:
            return Schedule.none(self.device)

        def t(values, dtype=torch.float64):
            return torch.as_tensor(np.asarray(values), dtype=dtype, device=self.device)

        return Schedule(
            world=t([m[0] for m in manips], torch.int64),
            kind=t([m[1] for m in manips], torch.int64),
            origin=t(np.stack([m[2] for m in manips])),
            rotation=t(np.stack([m[3] for m in manips])),
            translation=t(np.stack([m[4] for m in manips])),
            axis=t(np.stack([m[5] for m in manips])),
            angle=t([m[6] for m in manips]),
            centre=t(np.stack([m[7] for m in manips])),
            duration=t([m[8] for m in manips]),
            pin_corner=t(np.concatenate([p[0] for p in pins]), torch.int64),
            pin_rest=t(np.concatenate([p[1] for p in pins])),
            pin_group=t(np.concatenate([p[2] for p in pins]), torch.int64),
            pin_manipulation=t(np.concatenate([p[3] for p in pins]), torch.int64),
        )
