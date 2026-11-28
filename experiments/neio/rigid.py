# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``NeIORigid``: the learned optimizer of articulated rigid bodies (design chapter 2).

One node per body, one edge per body-body joint. The inputs of a body are the current gradient and the (gradient,
update) pairs of the last ``history_window`` iterations, each a 6-vector (translation, rotation) in the body frame.
The output is a body-frame step; ``iterate`` returns it in the world frame, and the solver applies it.

A network with ``rotation_unit`` "arc" works with the rotation as an arc length at the lever of the body (its radius
of gyration): its gradient is the torque divided by the lever, and its step is the rotation vector times the lever.
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp

from newton import JointType

from .learned import LearnedNeIOOptimizer
from .network import history_features
from .optimizer import NeIOOptimizer, NeIOStateData

Tensor = torch.Tensor


def quat_rotate(q: Tensor, v: Tensor) -> Tensor:
    """Rotate ``v`` [N, 3] by the quaternions ``q`` [N, 4] (x, y, z, w)."""
    u, w = q[:, :3], q[:, 3:4]
    t = 2.0 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def quat_rotate_inv(q: Tensor, v: Tensor) -> Tensor:
    """Rotate ``v`` by the inverse of ``q``."""
    u, w = q[:, :3], q[:, 3:4]
    t = 2.0 * torch.linalg.cross(u, v)
    return v - w * t + torch.linalg.cross(u, t)


def body_groups(model) -> np.ndarray:
    """Normalisation group of each body (decision D6): its articulation; a body that no articulation joint has as
    its child is a group of its own."""
    body_count = int(model.body_count)
    group = np.full(body_count, -1, dtype=np.int64)
    if int(model.joint_count):
        child = model.joint_child.numpy()
        articulation = model.joint_articulation.numpy()
        for j in range(len(child)):
            if articulation[j] >= 0 and 0 <= child[j] < body_count:
                group[child[j]] = articulation[j]
    alone = group < 0
    group[alone] = (group.max() + 1 if body_count and group.max() >= 0 else 0) + np.arange(int(alone.sum()))
    _, compact = np.unique(group, return_inverse=True)
    return compact.astype(np.int64)


def body_lengths(
    mass: Tensor, inertia: Tensor, moving: Tensor, group: Tensor, group_count: int, rotation_unit: str
) -> tuple[Tensor, Tensor]:
    """(lever of each body [N, 1], body size of each group [G]), both [m], as the source solver defines them.

    The radius of gyration of a body is ``sqrt(trace(inertia) / (3 mass))``; a principal moment below 1 % of the
    largest moment of the body counts as 1 % (the source model raises it). The body size of a group is the mean
    radius of gyration of its moving bodies (1 for a group with none). With ``rotation_unit`` "arc" the lever is the
    radius of gyration, at least 1 % of the body size of the group; with "radian" it is 1.

    Args:
        mass: Body mass [N] [kg].
        inertia: Body inertia about the centre of mass, body frame [N, 3, 3] [kg m^2].
        moving: True for a body that the solver moves [N].
        group: Normalisation group of each body [N].
        group_count: Number of groups G.
        rotation_unit: "radian" or "arc".
    """
    moments = torch.linalg.eigvalsh(inertia.double())
    floor = (0.01 * moments.amax(-1, keepdim=True)).clamp_min(1.0e-9)
    trace = torch.maximum(moments, floor).sum(-1).to(torch.float32)
    moving = moving & (mass > 0.0)
    gyration = (trace / (3.0 * mass.to(torch.float32).clamp_min(1.0e-30))).sqrt()
    gyration = torch.where(moving, gyration, torch.ones_like(gyration))
    count = torch.zeros(group_count, dtype=torch.float32, device=mass.device).index_add_(0, group, moving.float())
    total = torch.zeros_like(count).index_add_(0, group, gyration * moving)
    size = torch.where(count > 0, total / count.clamp_min(1.0), torch.ones_like(total))
    if rotation_unit == "arc":
        return torch.maximum(gyration, 0.01 * size[group])[:, None], size
    return torch.ones_like(gyration)[:, None], size


@NeIOOptimizer.register("neio_rigid")
class NeIORigid(LearnedNeIOOptimizer):
    """NeIO rigid. Options: see :class:`LearnedNeIOOptimizer`."""

    kind = "rigid"
    group_by_values = ("articulation", "world")

    def bind(self, solver) -> None:
        NeIOOptimizer.bind(self, solver)
        model = solver.model
        device = torch.device(wp.device_to_torch(model.device))
        body_count = int(model.body_count)
        pairs = np.zeros((0, 2), dtype=np.int64)
        if int(model.joint_count):
            parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
            kind = model.joint_type.numpy()
            enabled = model.joint_enabled.numpy().astype(bool)
            keep = (parent >= 0) & (child >= 0) & enabled & (kind != int(JointType.FREE))
            pairs = np.stack((parent[keep], child[keep]), -1).astype(np.int64)
        free = wp.to_torch(solver.body_inv_mass_effective) > 0.0
        world = (
            wp.to_torch(model.body_world) if model.body_world is not None else torch.zeros(body_count, device=device)
        )
        if self.group_by == "world":
            _, compact = np.unique(world.cpu().numpy(), return_inverse=True)
            group = torch.as_tensor(compact.astype(np.int64), device=device)
        else:
            group = torch.as_tensor(body_groups(model), device=device)
        network = self.network
        self.lever, size = body_lengths(
            wp.to_torch(model.body_mass),
            wp.to_torch(model.body_inertia).reshape(-1, 3, 3),
            free,
            group,
            int(group.max()) + 1 if body_count else 0,
            network.rotation_unit,
        )
        group_length = size if network.initial_scale_unit == "body" else None
        self._set_graph(torch.as_tensor(pairs, device=device), body_count, group, free, world, group_length)

    def iterate(self, data: NeIOStateData, clear_history: bool) -> Tensor:
        if clear_history:
            self._apply_history_option()
        if self.inference == "warp":
            return self._warp.iterate(data)
        graph = self.graph
        rotation = data.body_q[:, 3:7]
        lever = self.lever
        gradient = -torch.cat(
            (quat_rotate_inv(rotation, data.body_forces), quat_rotate_inv(rotation, data.body_torques) / lever), -1
        )
        gradient = gradient.masked_fill(self.kinematic[:, None], 0.0)  # +gradient with respect to a body-frame step
        rms = self._gradient_rms(gradient)
        scale = self.log_scale.exp()[graph.group]
        features = history_features(gradient, self.last_gradient, self.last_update, self.older, rms, scale)
        direction, self._new_log_scale = self._network(features)
        step = (self._new_log_scale.exp()[graph.group] * direction).masked_fill(self.kinematic[:, None], 0.0)
        self._gradient = gradient
        self._rotation = rotation.clone()
        self._step = step  # body frame: the history keeps it exactly, with no round trip through the world frame
        self._proposed = torch.cat((quat_rotate(rotation, step[:, :3]), quat_rotate(rotation, step[:, 3:] / lever)), -1)
        return self._proposed

    def commit(self, applied: Tensor) -> None:
        if self.inference == "warp":
            self._warp.commit(applied)
            return
        # A body whose update the solver applied unchanged keeps the exact body-frame step of the network. A
        # round trip through the world frame would add rounding noise of the large components to the small ones;
        # divided by a collapsed step scale, that noise would saturate the "last update" input.
        rotation = self._rotation
        changed = (applied != self._proposed).any(dim=1, keepdim=True)
        converted = torch.cat(
            (quat_rotate_inv(rotation, applied[:, :3]), quat_rotate_inv(rotation, applied[:, 3:]) * self.lever), -1
        )
        self._store_history(self._gradient, torch.where(changed, converted, self._step), self._proposed)
