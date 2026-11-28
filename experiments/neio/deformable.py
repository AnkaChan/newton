# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``NeIODeformable``: the learned optimizer of particles, cloth and tets (design chapter 2).

One node per particle, one edge per mesh edge. The 9 inputs of a particle are the current gradient, the last gradient
and the last update, each a 3-vector in the particle's local frame. The frame is the particle's rest frame carried by
the best rotation of its rest 1-ring onto the current one; it is fitted again at every iteration.
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp

from newton import ParticleFlags

from .kernels import fit_local_frames
from .learned import LearnedNeIOOptimizer
from .network import soft_clip
from .optimizer import NeIOOptimizer, NeIOStateData

Tensor = torch.Tensor

REFERENCE_TILT = 0.1  # share of the side axis in the reference direction of the rest tangent


def rest_frames(rest: Tensor, faces: Tensor, up_axis: int) -> Tensor:
    """Rest frames ``Q`` [P, 3, 3] with the columns u, v, N: N is the area-weighted rest normal of the particle's
    faces, u the reference direction (up plus a small share of the side axis) projected into the tangent plane,
    v = N x u. A particle without a face gets a fixed axis as its normal."""
    points = rest.double()
    normal = torch.zeros_like(points)
    if faces.numel():
        a, b, c = points[faces].unbind(1)
        face_normal = torch.linalg.cross(b - a, c - a)
        normal = normal.index_add_(0, faces.flatten(), face_normal.repeat_interleave(3, 0))
    axes = torch.eye(3, dtype=points.dtype, device=points.device)
    up, side, other = axes[up_axis], axes[(up_axis + 1) % 3], axes[(up_axis + 2) % 3]
    length = normal.norm(dim=-1, keepdim=True)
    normal = torch.where(length > 0, normal / length.clamp_min(1e-300), other)
    reference = up + REFERENCE_TILT * side
    tangent = reference - (normal @ reference)[:, None] * normal
    fallback = side - (normal @ side)[:, None] * normal
    tangent = torch.where(tangent.norm(dim=-1, keepdim=True) > 1e-3, tangent, fallback)
    u = torch.nn.functional.normalize(tangent, dim=-1)
    return torch.stack((u, torch.linalg.cross(normal, u), normal), -1).to(torch.float32)


def element_edges(model) -> np.ndarray:
    """Unique undirected particle pairs [M, 2] of the triangle and tet edges."""
    pairs = []
    if int(model.tri_count):
        tri = model.tri_indices.numpy()
        pairs += [tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]
    if int(model.tet_count):
        tet = model.tet_indices.numpy()
        pairs += [tet[:, [a, b]] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))]
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.sort(np.concatenate(pairs).astype(np.int64), axis=1), axis=0)


def connected_components(pairs: np.ndarray, node_count: int) -> np.ndarray:
    """Component index of each node of an undirected graph (union-find with path halving)."""
    parent = np.arange(node_count, dtype=np.int64)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(node_count)], dtype=np.int64)
    _, compact = np.unique(roots, return_inverse=True)
    return compact.astype(np.int64)


@NeIOOptimizer.register("neio_deformable")
class NeIODeformable(LearnedNeIOOptimizer):
    """NeIO deformable. Options: see :class:`LearnedNeIOOptimizer`."""

    kind = "deformable"
    group_by_values = ("deformable", "world")

    def bind(self, solver) -> None:
        NeIOOptimizer.bind(self, solver)
        model = solver.model
        device = torch.device(wp.device_to_torch(model.device))
        count = int(model.particle_count)
        pairs = element_edges(model)
        # a deformable = one connected piece of particles over triangle, tet and spring edges (decision D6)
        links = pairs
        if int(model.spring_count):
            links = np.concatenate((pairs, model.spring_indices.numpy().reshape(-1, 2).astype(np.int64)))
        flags = wp.to_torch(model.particle_flags)
        free = ((flags & int(ParticleFlags.ACTIVE)) != 0) & (wp.to_torch(model.particle_mass) > 0.0)
        world = (
            wp.to_torch(model.particle_world) if model.particle_world is not None else torch.zeros(count, device=device)
        )
        if self.group_by == "world":
            _, compact = np.unique(world.cpu().numpy(), return_inverse=True)
            group = torch.as_tensor(compact.astype(np.int64), device=device)
        else:
            group = torch.as_tensor(connected_components(links, count), device=device)
        self._set_graph(torch.as_tensor(pairs, device=device), count, group, free, world)
        graph = self.graph
        rest = wp.to_torch(model.particle_q).clone()
        faces = (
            wp.to_torch(model.tri_indices).long()
            if int(model.tri_count)
            else torch.zeros((0, 3), dtype=torch.long, device=device)
        )
        up_axis = int(model.up_axis)
        self.rest_frame = rest_frames(rest, faces, up_axis).contiguous()
        self.rest_edge = (rest[graph.source] - rest[graph.target]).contiguous()
        self.frames = torch.zeros(count, 3, 3, dtype=torch.float32, device=device)
        # Warp views of the frame fit
        self._wp_source = wp.from_torch(graph.source.to(torch.int32).contiguous(), dtype=wp.int32)
        self._wp_row_ptr = wp.from_torch(graph.row_ptr.to(torch.int32).contiguous(), dtype=wp.int32)
        self._wp_rest_edge = wp.from_torch(self.rest_edge, dtype=wp.vec3)
        self._wp_rest_frame = wp.from_torch(self.rest_frame, dtype=wp.mat33)
        self._wp_frames = wp.from_torch(self.frames, dtype=wp.mat33)

    def fit_frames(self, particle_q: wp.array) -> Tensor:
        """Frames ``F`` [P, 3, 3] (columns: two tangents, normal) at the positions ``particle_q``."""
        wp.launch(
            fit_local_frames,
            dim=self.graph.node_count,
            inputs=[particle_q, self._wp_source, self._wp_row_ptr, self._wp_rest_edge, self._wp_rest_frame],
            outputs=[self._wp_frames],
            device=self.solver.model.device,
        )
        return self.frames

    def initialize(self, data: NeIOStateData) -> None:
        self._wp_particle_q = wp.from_torch(data.particle_q, dtype=wp.vec3)  # the iterate of this step

    def iterate(self, data: NeIOStateData, clear_history: bool) -> Tensor:
        if clear_history:
            self._apply_history_option()
        if self.inference == "warp":
            return self._warp.iterate(data)
        graph = self.graph
        gradient = (-data.particle_forces).masked_fill(self.kinematic[:, None], 0.0)
        frames = self.fit_frames(self._wp_particle_q)
        rms = self._gradient_rms(gradient)
        scale = self.log_scale.exp()[graph.group]  # [P, 1]: one step scale per deformable
        world = torch.stack((gradient / rms, self.last_gradient / rms, self.last_update), 1)  # [P, 3 vectors, 3]
        local = torch.einsum("nij,nki->nkj", frames, world)  # F^T v
        local = torch.cat((local[:, :2], local[:, 2:] / scale[:, None, :]), 1)
        features = soft_clip(local).flatten(1)
        direction, self._new_log_scale = self._network(features)
        step = self._new_log_scale.exp()[graph.group] * direction
        self._gradient = gradient
        self._proposed = torch.einsum("nij,nj->ni", frames, step).masked_fill(self.kinematic[:, None], 0.0)
        return self._proposed

    def commit(self, applied: Tensor) -> None:
        if self.inference == "warp":
            self._warp.commit(applied)
            return
        self._store_history(self._gradient, applied.masked_fill(self.kinematic[:, None], 0.0), self._proposed)
