# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``NeIORigid``: the learned optimizer of articulated rigid bodies (design chapter 2).

One node per body, one edge per body-body joint. The 18 inputs of a body are the current gradient, the last gradient
and the last update, each a 6-vector (translation, rotation) in the body frame. The output is a body-frame step;
``iterate`` returns it in the world frame, and the solver applies it.
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp

from newton import JointType

from .learned import LearnedNeIOOptimizer
from .network import soft_clip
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
        self._set_graph(torch.as_tensor(pairs, device=device), body_count, group, free, world)

    def iterate(self, data: NeIOStateData, clear_history: bool) -> Tensor:
        if clear_history:
            self._apply_history_option()
        graph = self.graph
        rotation = data.body_q[:, 3:7]
        gradient = -torch.cat(
            (quat_rotate_inv(rotation, data.body_forces), quat_rotate_inv(rotation, data.body_torques)), -1
        )
        gradient = gradient.masked_fill(self.kinematic[:, None], 0.0)  # +gradient with respect to a body-frame step
        rms = self._gradient_rms(gradient)
        scale = self.log_scale.exp()[graph.group]
        features = torch.cat(
            (soft_clip(gradient / rms), soft_clip(self.last_gradient / rms), soft_clip(self.last_update / scale)), -1
        )
        direction, self._new_log_scale = self._network(features)
        step = (self._new_log_scale.exp()[graph.group] * direction).masked_fill(self.kinematic[:, None], 0.0)
        self._gradient = gradient
        self._rotation = rotation.clone()
        self._step = step  # body frame: the history keeps it exactly, with no round trip through the world frame
        self._proposed = torch.cat((quat_rotate(rotation, step[:, :3]), quat_rotate(rotation, step[:, 3:])), -1)
        return self._proposed

    def commit(self, applied: Tensor) -> None:
        # A body whose update the solver applied unchanged keeps the exact body-frame step of the network. A
        # round trip through the world frame would add rounding noise of the large components to the small ones;
        # divided by a collapsed step scale, that noise would saturate the "last update" input.
        rotation = self._rotation
        changed = (applied != self._proposed).any(dim=1, keepdim=True)
        converted = torch.cat(
            (quat_rotate_inv(rotation, applied[:, :3]), quat_rotate_inv(rotation, applied[:, 3:])), -1
        )
        self._store_history(self._gradient, torch.where(changed, converted, self._step), self._proposed)
