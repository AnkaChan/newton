# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The stage 1 demo scenes of NeIO: rigid bodies, deformables (cloth and tets) and their coupling.

Every scene is a function that returns a :class:`Scene`: a coloured Newton model, the time step, the camera and the
solver options that the scene needs (self-contact, collision). Contact scenes author ``shape_margin`` = 2.5 mm per
shape, which gives the 5 mm body-body band of the rigid checkpoint's training.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton

MARGIN = 0.0025  # shape margin [m]: two shapes give the 5 mm band of the cubic contact law
CLOTH = dict(tri_ke=10.0, tri_ka=20.0, tri_kd=0.0, edge_ke=1.0e-3, edge_kd=0.0)  # the cloth material of the training
CLOTH_DENSITY = 0.2  # [kg/m^2]


@dataclass
class Scene:
    name: str
    title: str
    kind: str  # "rigid", "deformable" or "coupling"
    description: str
    model: newton.Model
    dt: float
    seconds: float
    camera: tuple  # (position, pitch [deg], yaw [deg])
    contact: bool = True
    solver: dict = field(default_factory=dict)  # options shared by SolverNeIO and SolverVBD
    pipeline: dict = field(default_factory=dict)  # CollisionPipeline options
    drive: Callable | None = None  # drive(time, control): scripted joint targets


def look_at(position, target) -> tuple:
    """Camera tuple (position, pitch [deg], yaw [deg]) that looks from ``position`` at ``target``."""
    d = np.asarray(target, dtype=float) - np.asarray(position, dtype=float)
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pitch = math.degrees(math.asin(d[2] / np.linalg.norm(d)))
    return (tuple(float(v) for v in position), pitch, yaw)


def shape_cfg(ke: float = 3.0e4, kd: float = 0.0, mu: float = 0.6) -> newton.ModelBuilder.ShapeConfig:
    cfg = newton.ModelBuilder.ShapeConfig()
    cfg.ke, cfg.kd, cfg.mu, cfg.margin = ke, kd, mu, MARGIN
    return cfg


def _finish(builder: newton.ModelBuilder, soft_ke: float = 1.0e3, soft_mu: float = 0.6) -> newton.Model:
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    builder.color()
    model = builder.finalize()
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = soft_ke, 0.0, soft_mu
    return model


def _xf(x, y, z, q=None) -> wp.transform:
    return wp.transform(wp.vec3(x, y, z), wp.quat_identity() if q is None else q)


# ------------------------------------------------------------------------------------------------------ rigid
def rigid_chain() -> Scene:
    """A chain of six links on revolute joints with alternating axes, released from the horizontal."""
    b = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(b)
    hx, hy = 0.10, 0.025
    joints, prev = [], -1
    for i in range(6):
        link = b.add_link(xform=_xf(hx + 2 * hx * i, 0.0, 1.6))
        b.add_shape_box(link, hx=hx, hy=hy, hz=hy, cfg=shape_cfg())
        axis = wp.vec3(0.0, 1.0, 0.0) if i % 2 == 0 else wp.vec3(0.0, 0.7071, 0.7071)
        parent_xform = _xf(0.0, 0.0, 1.6) if prev < 0 else _xf(hx, 0.0, 0.0)
        joints.append(
            b.add_joint_revolute(
                parent=prev,
                child=link,
                axis=axis,
                parent_xform=parent_xform,
                child_xform=_xf(-hx, 0.0, 0.0),
                custom_attributes={"vbd:joint_is_hard": 0},
            )
        )
        prev = link
    b.add_articulation(joints)
    return Scene(
        "rigid_chain",
        "Rigid chain",
        "rigid",
        "Six links on revolute joints with alternating axes, released from the horizontal. No contact.",
        _finish(b),
        1.0 / 240.0,
        4.0,
        look_at((0.95, -2.3, 1.3), (0.25, 0.0, 1.05)),
        contact=False,
    )


def box_stack() -> Scene:
    """Five free boxes dropped onto each other on the ground."""
    b = newton.ModelBuilder()
    b.add_ground_plane(cfg=shape_cfg())
    for i in range(5):
        body = b.add_body(
            xform=_xf(0.012 * i, -0.008 * i, 0.07 + 0.125 * i, wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.25 * i))
        )
        b.add_shape_box(body, hx=0.07 - 0.006 * i, hy=0.07 - 0.006 * i, hz=0.05, cfg=shape_cfg())
    return Scene(
        "box_stack",
        "Box stack",
        "rigid",
        "Five free boxes fall onto each other and come to rest. Body-body contact with friction.",
        _finish(b),
        1.0 / 240.0,
        4.0,
        look_at((0.85, -0.85, 0.6), (0.0, 0.0, 0.24)),
    )


def chain_on_ground() -> Scene:
    """A free chain on ball joints falls on the ground and folds."""
    b = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(b)
    b.add_ground_plane(cfg=shape_cfg())
    radius, half = 0.03, 0.07
    reach = half + radius  # from the centre of a link to its joint
    joints, prev = [], -1
    start = wp.vec3(-0.42, 0.0, 0.34)
    for i in range(6):
        # a zig-zag in the air: the links alternate between two pitch angles and a small yaw
        pitch = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.55 if i % 2 == 0 else -0.55)
        yaw = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.25 * (i - 2.5))
        rotation = wp.mul(yaw, pitch)
        along = wp.quat_rotate(rotation, wp.vec3(reach, 0.0, 0.0))
        link = b.add_link(xform=wp.transform(start + along, rotation))
        # the capsule's length is its local Z: turn it to the link's X
        along_x = wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * math.pi))
        b.add_shape_capsule(link, xform=along_x, radius=radius, half_height=half, cfg=shape_cfg())
        if prev < 0:
            joints.append(b.add_joint_free(child=link))
        else:
            joints.append(
                b.add_joint_ball(
                    parent=prev,
                    child=link,
                    parent_xform=_xf(reach, 0.0, 0.0),
                    child_xform=_xf(-reach, 0.0, 0.0),
                    custom_attributes={"vbd:joint_is_hard": 0},
                )
            )
        prev = link
        start = start + along * 2.0
    b.add_articulation(joints)
    return Scene(
        "chain_on_ground",
        "Chain on the ground",
        "rigid",
        "A free chain of six capsules on ball joints starts as a zig-zag in the air, falls on the ground and settles. One articulation with contact and friction.",
        _finish(b),
        1.0 / 240.0,
        4.0,
        look_at((0.25, -1.25, 0.6), (0.0, 0.05, 0.1)),
    )


# ------------------------------------------------------------------------------------------------ deformable
def cloth_hang() -> Scene:
    """A cloth held along one edge swings down."""
    b = newton.ModelBuilder()
    n, cell = 32, 0.02
    b.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 1.2),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        cell_x=cell,
        cell_y=cell,
        mass=CLOTH_DENSITY * cell * cell,
        fix_left=True,
        particle_radius=0.004,
        **CLOTH,
    )
    return Scene(
        "cloth_hang",
        "Hanging cloth",
        "deformable",
        "A cloth of 1089 particles held along one edge swings down. Membrane and bending, no contact.",
        _finish(b),
        1.0 / 300.0,
        4.0,
        look_at((1.55, -0.95, 1.2), (0.3, 0.32, 0.85)),
        contact=False,
    )


def cloth_sphere() -> Scene:
    """A cloth falls on a sphere and on the ground, with self-contact."""
    b = newton.ModelBuilder()
    b.add_ground_plane(cfg=shape_cfg(ke=1.0e3))
    b.add_shape_sphere(-1, xform=_xf(0.0, 0.0, 0.22), radius=0.18, cfg=shape_cfg(ke=1.0e3))
    n, cell = 48, 0.0125
    half = 0.5 * n * cell
    b.add_cloth_grid(
        pos=wp.vec3(-half, -half, 0.50),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        cell_x=cell,
        cell_y=cell,
        mass=CLOTH_DENSITY * cell * cell,
        particle_radius=0.003,
        **CLOTH,
    )
    return Scene(
        "cloth_sphere",
        "Cloth on a sphere",
        "deformable",
        "A cloth of 2401 particles falls on a fixed sphere and drapes. Body-particle contact and self-contact.",
        _finish(b, soft_ke=1.0e3, soft_mu=0.5),
        1.0 / 300.0,
        4.0,
        look_at((0.66, -0.66, 0.52), (0.0, 0.0, 0.17)),
        solver=dict(
            particle_enable_self_contact=True, particle_self_contact_margin=0.005, particle_self_contact_gap=0.005
        ),
        pipeline=dict(soft_contact_gap=0.01),
    )


def tet_drop() -> Scene:
    """Two tet blocks of different stiffness fall on the ground."""
    b = newton.ModelBuilder()
    b.add_ground_plane(cfg=shape_cfg(ke=1.0e4))
    n, cell = 6, 0.025
    half = wp.vec3(0.5 * n * cell)
    for k, (x, young) in enumerate(((-0.2, 3.0e4), (0.2, 6.0e5))):
        nu = 0.3
        tilt = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 0.4, 0.0)), 0.5 + 0.3 * k)
        corner = wp.vec3(x, 0.0, 0.3) - wp.quat_rotate(tilt, half)  # the grid turns about its corner: place its centre
        b.add_soft_grid(
            pos=corner,
            rot=tilt,
            vel=wp.vec3(0.0),
            dim_x=n,
            dim_y=n,
            dim_z=n,
            cell_x=cell,
            cell_y=cell,
            cell_z=cell,
            density=600.0,
            k_mu=young / (2 * (1 + nu)),
            k_lambda=young * nu / ((1 + nu) * (1 - 2 * nu)),
            k_damp=0.0,
            particle_radius=0.004,
        )
    return Scene(
        "tet_drop",
        "Tet blocks",
        "deformable",
        "Two tet blocks of 343 particles each fall on the ground: a soft one (30 kPa) and a stiff one (600 kPa).",
        _finish(b, soft_ke=1.0e4, soft_mu=0.6),
        1.0 / 300.0,
        3.0,
        look_at((0.0, -1.05, 0.45), (0.0, 0.0, 0.12)),
        pipeline=dict(soft_contact_gap=0.01),
    )


# -------------------------------------------------------------------------------------------------- coupling
def cloth_on_boxes() -> Scene:
    """A cloth falls over free rigid boxes; the boxes feel the cloth."""
    b = newton.ModelBuilder()
    b.add_ground_plane(cfg=shape_cfg(ke=1.0e4))
    for x, y, h in ((-0.12, -0.05, 0.06), (0.12, 0.06, 0.09), (0.0, 0.0, 0.26)):
        body = b.add_body(xform=_xf(x, y, h + 0.005 if h < 0.2 else h))
        if h < 0.2:
            b.add_shape_box(body, hx=0.07, hy=0.07, hz=h, cfg=shape_cfg(ke=1.0e4))
        else:
            b.add_shape_sphere(body, radius=0.05, cfg=shape_cfg(ke=1.0e4))
    n, cell = 44, 0.0125
    half = 0.5 * n * cell
    b.add_cloth_grid(
        pos=wp.vec3(-half, -half, 0.42),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        cell_x=cell,
        cell_y=cell,
        mass=CLOTH_DENSITY * cell * cell,
        particle_radius=0.003,
        **CLOTH,
    )
    return Scene(
        "cloth_on_boxes",
        "Cloth over free bodies",
        "coupling",
        "A cloth falls over two free boxes and a free ball. Rigid and deformable are solved in the same step; the "
        "contact acts on both sides.",
        _finish(b, soft_ke=1.0e3, soft_mu=0.5),
        1.0 / 300.0,
        4.0,
        look_at((0.8, -0.8, 0.55), (0.0, 0.0, 0.12)),
        solver=dict(
            particle_enable_self_contact=True, particle_self_contact_margin=0.005, particle_self_contact_gap=0.005
        ),
        pipeline=dict(soft_contact_gap=0.01),
    )


def box_on_soft() -> Scene:
    """A rigid box falls on a soft tet block."""
    b = newton.ModelBuilder()
    b.add_ground_plane(cfg=shape_cfg(ke=1.0e4))
    n, cell, young, nu = 10, 0.02, 5.0e4, 0.3
    b.add_soft_grid(
        pos=wp.vec3(-0.1, -0.1, 0.008),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        dim_z=4,
        cell_x=cell,
        cell_y=cell,
        cell_z=cell,
        density=400.0,
        k_mu=young / (2 * (1 + nu)),
        k_lambda=young * nu / ((1 + nu) * (1 - 2 * nu)),
        k_damp=0.0,
        particle_radius=0.004,
    )
    # the box lands flat: its bottom face meets the surface particles of the block
    body = b.add_body(xform=_xf(0.015, -0.01, 0.20, wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.4)))
    b.add_shape_box(body, hx=0.05, hy=0.05, hz=0.04, cfg=shape_cfg(ke=1.0e4))
    return Scene(
        "box_on_soft",
        "Rigid box on a soft block",
        "coupling",
        "A rigid box of 0.8 kg falls flat on a soft tet block (50 kPa), sinks in and comes to rest on it. Two-way rigid-soft contact.",
        _finish(b, soft_ke=1.0e4, soft_mu=0.6),
        1.0 / 300.0,
        3.0,
        look_at((0.62, -0.62, 0.4), (0.0, 0.0, 0.1)),
        pipeline=dict(soft_contact_gap=0.01),
    )


def grasp() -> Scene:
    """A driven gripper closes on a soft tet cube and lifts it."""
    b = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(b)
    b.add_ground_plane(cfg=shape_cfg(ke=1.0e4))
    n, cell, young, nu = 5, 0.02, 1.5e5, 0.3
    b.add_soft_grid(
        pos=wp.vec3(-0.05, -0.05, 0.008),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        dim_z=n,
        cell_x=cell,
        cell_y=cell,
        cell_z=cell,
        density=300.0,
        k_mu=young / (2 * (1 + nu)),
        k_lambda=young * nu / ((1 + nu) * (1 - 2 * nu)),
        k_damp=0.0,
        particle_radius=0.004,
    )
    soft = dict(custom_attributes={"vbd:joint_is_hard": 0})
    palm = b.add_link(xform=_xf(0.0, 0.0, 0.30))
    b.add_shape_box(palm, hx=0.13, hy=0.03, hz=0.015, cfg=shape_cfg(ke=1.0e4))
    lift = b.add_joint_prismatic(
        parent=-1,
        child=palm,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=_xf(0.0, 0.0, 0.30),
        child_xform=_xf(0.0, 0.0, 0.0),
        target_pos=0.0,
        target_ke=4.0e3,
        target_kd=40.0,
        limit_lower=-0.3,
        limit_upper=0.5,
        **soft,
    )
    joints = [lift]
    for side in (-1.0, 1.0):
        finger = b.add_link(xform=_xf(side * 0.10, 0.0, 0.20))
        b.add_shape_box(finger, hx=0.012, hy=0.03, hz=0.085, cfg=shape_cfg(ke=1.0e4, mu=1.0))
        joints.append(
            b.add_joint_prismatic(
                parent=palm,
                child=finger,
                axis=wp.vec3(1.0, 0.0, 0.0),
                parent_xform=_xf(side * 0.10, 0.0, -0.10),
                child_xform=_xf(0.0, 0.0, 0.0),
                target_pos=0.0,
                target_ke=3.0e3,
                target_kd=30.0,
                limit_lower=-0.09,
                limit_upper=0.09,
                **soft,
            )
        )
    b.add_articulation(joints)
    model = _finish(b, soft_ke=1.0e4, soft_mu=1.0)

    def drive(time: float, control) -> None:
        # lower, close, lift
        down = -0.135 * min(time / 0.8, 1.0)
        close = 0.042 * min(max((time - 0.9) / 0.7, 0.0), 1.0)
        up = 0.22 * min(max((time - 1.9) / 1.4, 0.0), 1.0)
        control.joint_target_q.assign(np.array([down + up, close, -close], dtype=np.float32))

    return Scene(
        "grasp",
        "Coupled grasp",
        "coupling",
        "A gripper on three driven prismatic joints lowers, closes on a soft tet cube and lifts it. Drives, friction "
        "and two-way rigid-soft contact in one step.",
        model,
        1.0 / 300.0,
        4.0,
        look_at((0.68, -0.68, 0.45), (0.0, 0.0, 0.17)),
        pipeline=dict(soft_contact_gap=0.01),
        drive=drive,
    )


SCENES: dict[str, Callable[[], Scene]] = {
    f.__name__: f
    for f in (
        rigid_chain,
        box_stack,
        chain_on_ground,
        cloth_hang,
        cloth_sphere,
        tet_drop,
        cloth_on_boxes,
        box_on_soft,
        grasp,
    )
}
