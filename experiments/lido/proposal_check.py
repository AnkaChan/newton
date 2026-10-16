# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental S0 safeguard for one coupled NIO scene.

This is an eager inference check. It does not change the learned proposal or
the physical step. It tries scales 1, 1/2, 1/4, and 1/8. A trial must keep pins
fixed, have positive centre and Gauss determinants, and strictly reduce one
float64 incremental objective. A zero proposal therefore fails this search.

The objective fixes the query's pair list, physical slip anchors, friction
loads, and closest-point correspondences. Body partner points move with their
fixed material weights. Body normals follow the current corners. Static-face
points stay at their base closest points. These choices give one scalar whose
derivative at the base matches the native detached-load, detached-weight
gradient. Recomputing weights inside this comparison would break that match
on deforming supports. Freezing body normals would also break it.

The caller refreshes native energy, derivatives, and history after acceptance.
The caller must retain every trial diagnostic. A nonfinite attempted trial
remains a benchmark fault even if a later scale succeeds. A finite inverted
trial is diagnostic if a later valid trial repairs it. Failure retains the
whole base state and reports nonconvergence; it does not establish rest.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, fields, replace

import torch

from . import contact, physics
from . import hex as hx

__all__ = ["ProposalCheckResult", "ProposalObjective", "ProposalTrial", "check_proposal"]

Tensor = torch.Tensor
_SCALES = (1.0, 0.5, 0.25, 0.125)


@dataclass(frozen=True)
class ProposalTrial:
    """One attempted scale, including failed states. Experimental API."""

    scale: float
    objective: float | None
    reasons: tuple[str, ...]
    inverted_gauss_count: int = 0
    inverted_center_count: int = 0


@dataclass(frozen=True)
class ProposalCheckResult:
    """Joint acceptance or failure of one scene. Experimental API."""

    candidate: Tensor
    accepted: bool
    accepted_scale: float | None
    objective_before: float | None
    objective_after: float | None
    trials: tuple[ProposalTrial, ...]
    failure_reason: str | None


def _double_copy(value):
    """Copy dataclass tensors without rebuilding or detecting contact."""
    tensors = {}
    for field in fields(value):
        tensor = getattr(value, field.name)
        if isinstance(tensor, Tensor):
            tensors[field.name] = (
                tensor.detach().to(torch.float64).clone() if tensor.is_floating_point() else tensor.clone()
            )
    return replace(value, **tensors)


class ProposalObjective:
    """One differentiable float64 objective with base correspondences fixed.

    Experimental API. The batch must describe one scene in a common length,
    time, and energy unit. Pair selection and all physical-step anchors stay
    fixed. Construction and evaluation do not write to the batch.
    """

    def __init__(self, batch, base_x: Tensor):
        self._batch = twin = copy.copy(batch)
        twin.hc = hx.HexConstants.get(base_x.device, torch.float64)
        twin.material = _double_copy(batch.material)
        twin.scene = _double_copy(batch.scene)
        twin.pairs = None if batch.pairs is None else _double_copy(batch.pairs)
        for name in ("X", "Y", "C_prev", "mass"):
            setattr(twin, name, getattr(batch, name).detach().to(torch.float64).clone())
        for name in ("h", "dt", "mu_norm"):
            values = getattr(twin.material, name)
            if not bool((values == values[0]).all()):
                raise ValueError(f"S0 requires one common scene unit: material.{name}")
        self._has_pairs = twin.pairs is not None and twin.pairs.count > 0
        if not self._has_pairs:
            return
        pairs = twin.pairs
        base = base_x.detach().to(torch.float64)
        with torch.no_grad():
            xs, point, normal, gap, radius, _ = contact._geometry(twin, base, pairs)
            self._point, self._normal = point.clone(), normal.clone()
            self._load = twin.material.ke[pairs.obj] * torch.relu(radius - gap)
            self._body = pairs.partner_body >= 0
            face = pairs.partner_face.masked_fill(~self._body, 0)
            self._corners = twin.sample_corners[face]
            self._rest_normal = twin.hc.face_normals[twin.sample_face[face]]
            corners = base[self._corners]
            _, self._weights = contact.closest_point_on_quad(xs, *(corners[:, i] for i in range(4)))

    def _geometry(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Current gap, normal, and physical slip at fixed material points."""
        batch, pairs = self._batch, self._batch.pairs
        sample = x[batch.sample_corners[pairs.sample]].mean(1)
        corners = x[self._corners]
        body_point = (self._weights[..., None] * corners).sum(1)
        body_normal = contact.quad_normals(corners, self._rest_normal)
        point = torch.where(self._body[:, None], body_point, self._point)
        normal = torch.where(self._body[:, None], body_normal, self._normal)
        moved = (self._weights[..., None] * (corners - batch.X[self._corners])).sum(1)
        slip = sample - pairs.anchor - torch.where(self._body[:, None], moved, 0.0)
        gap = ((sample - point) * normal).sum(-1)
        return gap, normal, slip

    def geometry_is_finite(self, x: Tensor) -> bool:
        """Check the geometry of valid rows without changing contact selection."""
        if not self._has_pairs:
            return True
        valid = self._batch.pairs.valid
        return all(bool(torch.isfinite(value[valid]).all()) for value in self._geometry(x.to(torch.float64)))

    def value(self, x: Tensor) -> Tensor:
        """Return the scalar incremental objective in the common scene unit."""
        x = x.to(torch.float64)
        batch = self._batch
        value = physics.elastic_damping_total(batch, x).sum() + physics.inertia(batch, x).sum()
        if not self._has_pairs:
            return value
        pairs, material = batch.pairs, batch.material
        obj = pairs.obj
        gap, normal, slip = self._geometry(x)
        depth = contact.R_SAMPLE - gap
        vn = (normal * slip).sum(-1)
        tangent = slip - vn[:, None] * normal
        length = tangent.square().sum(-1).clamp_min(1e-24).sqrt()
        pair = 0.5 * material.ke[obj] * torch.relu(depth).square()
        pair = pair + 0.5 * material.kd[obj] * torch.relu(-vn).square() * (depth > 0)
        pair = pair + material.mu_f[obj] * self._load * contact._f0(length, material.friction_eps[obj])
        return value + pair.masked_fill(~pairs.valid, 0.0).sum()


@torch.no_grad()
def check_proposal(batch, base_x: Tensor, proposed_x: Tensor) -> ProposalCheckResult:
    """Check four scales without mutating a batch, its anchors, or its meshes.

    Experimental API. The candidate retains the input dtype and device. The
    validity checks and objective use float64. An accepted result covers all
    bodies. On failure, candidate is a detached copy of base_x. The caller must
    propagate failure_reason as nonconvergence and preserve trial diagnostics.
    """
    if base_x.shape != (batch.N, 3) or proposed_x.shape != base_x.shape:
        raise ValueError("S0 positions must have shape (batch.N, 3)")
    if proposed_x.dtype != base_x.dtype or proposed_x.device != base_x.device:
        raise ValueError("S0 base and proposal must use the same dtype and device")
    if not base_x.is_floating_point():
        raise ValueError("S0 positions must be floating point")
    objective = None
    before = None
    base_reasons = []
    if not bool(torch.isfinite(base_x).all()):
        base_reasons.append("nonfinite_base")
    else:
        objective = ProposalObjective(batch, base_x)
        if not objective.geometry_is_finite(base_x):
            base_reasons.append("nonfinite_base_geometry")
        base_value = objective.value(base_x)
        if not bool(torch.isfinite(base_value)):
            base_reasons.append("nonfinite_base_objective")
        else:
            before = float(base_value)
    trials = []
    hc = hx.HexConstants.get(base_x.device, torch.float64)
    for scale in _SCALES:
        candidate = (
            proposed_x.detach().clone()
            if scale == 1.0
            else base_x.detach() + scale * (proposed_x.detach() - base_x.detach())
        )
        reasons = list(base_reasons)
        gauss_count = center_count = 0
        after = None
        if not bool(torch.isfinite(candidate).all()):
            reasons.append("nonfinite_candidate")
        else:
            if not bool(torch.equal(candidate[batch.pinned], base_x[batch.pinned])):
                reasons.append("pinned_corner_moved")
            corners = candidate.to(torch.float64)[batch.cells]
            gauss = torch.linalg.det(hx.gauss_deformation(corners, hc))
            center = torch.linalg.det(hx.center_deformation(hx.modes(corners, hc)))
            if not bool(torch.isfinite(gauss).all() and torch.isfinite(center).all()):
                reasons.append("nonfinite_deformation")
            gauss_count, center_count = int((gauss <= 0).sum()), int((center <= 0).sum())
            if gauss_count or center_count:
                reasons.append("candidate_inversion")
        if not reasons:
            if not objective.geometry_is_finite(candidate):
                reasons.append("nonfinite_geometry")
            value = objective.value(candidate)
            if not bool(torch.isfinite(value)):
                reasons.append("nonfinite_objective")
            else:
                after = float(value)
                if not after < before:
                    reasons.append("no_descent")
        trial = ProposalTrial(scale, after, tuple(reasons), gauss_count, center_count)
        trials.append(trial)
        if not reasons:
            return ProposalCheckResult(candidate, True, scale, before, after, tuple(trials), None)
    return ProposalCheckResult(
        base_x.detach().clone(), False, None, before, None, tuple(trials), "proposal_search_nonconverged"
    )
