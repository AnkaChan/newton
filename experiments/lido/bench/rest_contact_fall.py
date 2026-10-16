# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Detect confirmed downward falls without adding a motion threshold.

Anka delegated this remaining semantic decision on 2026-10-16. The rule is
documented in ``docs/rest_contact_fall_rule_v1.md``. It does not replace total
support-loss time. It labels confirmed downward passage, not detachment onset.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .rest_contact_metrics import RestInterface, mass_center

__all__ = ["RestFallDecision", "RestGroundPlane", "classify_falls"]


@dataclass(frozen=True)
class RestGroundPlane:
    """Supply an upward ground plane with equation normal dot position = offset."""

    normal: tuple[float, float, float]
    """Upward normal; its length need not equal one."""
    offset_m: float
    """Plane equation offset [m], scaled by the normal's length."""


@dataclass(frozen=True)
class RestFallDecision:
    """Report each measured body's confirmed fall or unavailable evidence."""

    fallen: dict[str, bool | None]
    """True means confirmed fall; False means not confirmed; None is unresolved."""
    clearance_m: dict[str, float | None]
    """COM clearance above each expected support level [m], when evaluated."""
    reasons: dict[str, str]
    """Decision reason for each measured body."""


def _support_clearance(edge, center, positions, frame_available, ground_planes, up):
    if edge.support_id is None:
        plane = ground_planes.get(edge.interface_id)
        if not isinstance(plane, RestGroundPlane):
            return None
        normal = np.asarray(plane.normal, dtype=np.float64)
        if normal.shape != (3,) or not np.isfinite(normal).all() or not np.isfinite(plane.offset_m):
            return None
        length = np.linalg.norm(normal)
        if not np.isfinite(length) or length <= 0.0 or normal @ up <= 0.0:
            return None
        return float((normal @ center - plane.offset_m) / length)
    frame = frame_available.get(edge.interface_id)
    if frame is None or not bool(frame):
        return None
    points = np.asarray(positions.get(edge.support_id), dtype=np.float64)
    ids = edge.patch_vertex_ids
    if points.ndim != 2 or points.shape[1] != 3 or len(ids) < 3:
        return None
    if any(not isinstance(index, (int, np.integer)) or index < 0 or index >= len(points) for index in ids):
        return None
    patch = points[list(ids)]
    if not np.isfinite(patch).all():
        return None
    return float(center @ up - np.min(patch @ up))


def classify_falls(
    positions_m: Mapping[str, np.ndarray],
    masses_kg: Mapping[str, np.ndarray],
    interfaces: Sequence[RestInterface],
    *,
    support_valid: Mapping[str, bool | None],
    frame_available: Mapping[str, bool | None],
    ground_planes: Mapping[str, RestGroundPlane],
    gravity_m_s2: tuple[float, float, float],
) -> RestFallDecision:
    """Classify every committed state, starting at physical step one.

    Confirm a fall only when all expected interfaces are known invalid and
    the mass COM is strictly below every expected support. Object supports use
    the minimum upward projection of their current fixed material patch.
    Ground uses signed plane distance. Any known valid expected support
    prevents a fall. Unavailable contact, frame, or position data stays unknown.
    The caller records a True decision as an invalid-run event.
    """
    gravity = np.asarray(gravity_m_s2, dtype=np.float64)
    if gravity.shape != (3,) or not np.isfinite(gravity).all():
        raise ValueError("fall detection requires finite three-dimensional gravity")
    length = np.linalg.norm(gravity)
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("fall detection requires nonzero gravity")
    up = -gravity / length
    if not masses_kg or set(masses_kg) != {edge.body_id for edge in interfaces}:
        raise ValueError("every measured body needs its fixed expected supports")
    if len({edge.interface_id for edge in interfaces}) != len(interfaces):
        raise ValueError("expected interface IDs must be unique")
    for decisions in (support_valid, frame_available):
        if any(value is not None and not isinstance(value, (bool, np.bool_)) for value in decisions.values()):
            raise TypeError("support and frame evidence must be bool or None")
    fallen = dict.fromkeys(masses_kg, None)
    clearances = dict.fromkeys((edge.interface_id for edge in interfaces), None)
    reasons = {}
    for body, masses in masses_kg.items():
        edges = [edge for edge in interfaces if edge.body_id == body]
        states = [support_valid.get(edge.interface_id) for edge in edges]
        if any(value is not None and bool(value) for value in states):
            fallen[body] = False
            reasons[body] = "valid_expected_support"
            continue
        if any(value is None for value in states):
            reasons[body] = "support_evidence_unavailable"
            continue
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                center = mass_center(positions_m.get(body), masses)
        except (TypeError, ValueError):
            reasons[body] = "body_com_unavailable"
            continue
        if not np.isfinite(center).all():
            reasons[body] = "body_com_unavailable"
            continue
        for edge in edges:
            with np.errstate(over="ignore", invalid="ignore"):
                clearance = _support_clearance(edge, center, positions_m, frame_available, ground_planes, up)
            if clearance is not None and np.isfinite(clearance):
                clearances[edge.interface_id] = clearance
        if any(clearances[edge.interface_id] is None for edge in edges):
            reasons[body] = "support_geometry_unavailable"
            continue
        fallen[body] = all(clearances[edge.interface_id] < 0.0 for edge in edges)
        reasons[body] = "confirmed_downward_fall" if fallen[body] else "support_levels_not_all_crossed"
    return RestFallDecision(fallen, clearances, reasons)
