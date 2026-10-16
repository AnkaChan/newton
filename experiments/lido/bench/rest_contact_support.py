# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Proposed support validity rules, separate from frozen input data.

The explicit policy and reciprocal-row semantics require Anka's review before
use on frozen trajectories. Tests use analytical development contacts only.
No default tolerance or implicit approval is supplied here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rest_contact_metrics import RestInterface
from .rest_contact_observations import NioRestObservation


@dataclass(frozen=True)
class RestSupportPolicy:
    """Name every proposed numerical choice for support classification."""

    name: str
    """Policy identity; this field is not an approval record."""
    duplicate_distance_m: float
    """Maximum distance to an existing representative for deduplication [m]."""
    rank_absolute_tolerance_m2: float
    """Absolute cutoff on the second mean-covariance singular value [m²]."""
    rank_relative_tolerance: float
    """Relative cutoff on the second covariance singular value."""
    quad_cross_tolerance_m2: float
    """Minimum diagonal cross-product norm for a valid support quad [m²]."""
    upward_dot_minimum: float
    """Minimum dot product of the child-force normal and upward direction."""

    def __post_init__(self):
        values = (
            self.duplicate_distance_m,
            self.rank_absolute_tolerance_m2,
            self.rank_relative_tolerance,
            self.quad_cross_tolerance_m2,
            self.upward_dot_minimum,
        )
        if not self.name or not all(np.isfinite(value) and value >= 0 for value in values):
            raise ValueError("support policy needs a name and finite nonnegative tolerances")
        if self.rank_relative_tolerance >= 1 or self.upward_dot_minimum >= 1:
            raise ValueError("relative rank and upward cutoffs must be less than one")


@dataclass(frozen=True)
class RestSupportDecision:
    """Keep physical absence separate from unavailable observation data."""

    valid: dict[str, bool | None]
    """Expected interface decisions; None means unavailable evidence."""
    reasons: dict[str, str]
    """Explanation for each invalid or unavailable interface."""
    location_counts: dict[str, int]
    """Deduplicated loaded locations on each expected support."""


def _unique_points(points: np.ndarray, tolerance: float) -> np.ndarray:
    # Stable order resolves duplicate representatives without transitive merging.
    order = np.lexsort((np.arange(len(points)), points[:, 2], points[:, 1], points[:, 0]))
    kept = []
    for index in order:
        point = points[index]
        if not kept or np.all(np.linalg.norm(np.asarray(kept) - point, axis=1) > tolerance):
            kept.append(point)
    return np.asarray(kept, dtype=np.float64).reshape(-1, 3)


def _rank_two(points: np.ndarray, policy: RestSupportPolicy) -> bool:
    if len(points) < 3:
        return False
    centered = points - np.mean(points, axis=0, dtype=np.float64)
    singular = np.linalg.svd(centered.T @ centered / len(points), compute_uv=False)
    return bool(singular[1] > max(policy.rank_absolute_tolerance_m2, policy.rank_relative_tolerance * singular[0]))


def classify_support(
    observation: NioRestObservation,
    interfaces: list[RestInterface],
    *,
    policy: RestSupportPolicy,
    h_m: float,
    gravity_m_s2: tuple[float, float, float],
) -> RestSupportDecision:
    """Apply frozen physical limits and explicit proposed geometry semantics.

    Include both native directions on each expected body pair. Orient each row
    as a force on the child. Require one loaded location per interface and a
    noncollinear union of at least three locations over that child's supports.
    Newton supplies an explicit ``support_geometry_valid`` mask for its native
    feature types. That mask needs separate mapping review. NIO supplies quad
    areas and uses the approved cross-product rule here.
    """
    ids = [edge.interface_id for edge in interfaces]
    if len(ids) != len(set(ids)):
        raise ValueError("expected interfaces must have unique IDs")
    gravity = np.asarray(gravity_m_s2, dtype=np.float64)
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or np.linalg.norm(gravity) == 0:
        raise ValueError("support requires a finite nonzero gravity vector")
    if not np.isfinite(h_m) or h_m <= 0:
        raise ValueError("h_m must be finite and positive")
    up = -gravity / np.linalg.norm(gravity)
    valid = dict.fromkeys(ids, None)
    counts = dict.fromkeys(ids, 0)
    if not observation.contact_data_complete:
        return RestSupportDecision(valid, dict.fromkeys(ids, "contact_data_incomplete"), counts)
    rows = observation.contacts
    required = {
        "owner": (),
        "partner_body": (),
        "kind": (),
        "valid": (),
        "sample_m": (3,),
        "partner_m": (3,),
        "normal": (3,),
        "gap_m": (),
        "radius_m": (),
        "elastic_load_n": (),
    }
    native_geometry = "support_geometry_valid" in rows
    if native_geometry:
        required["support_geometry_valid"] = ()
    else:
        required.update({"owner_face_area_m2": (), "partner_face_area_m2": ()})
    count = len(rows.get("owner", []))
    if any(name not in rows or np.shape(rows[name]) != (count, *shape) for name, shape in required.items()):
        return RestSupportDecision(valid, dict.fromkeys(ids, "contact_channels_unavailable"), counts)
    if native_geometry and np.asarray(rows["support_geometry_valid"]).dtype != np.bool_:
        return RestSupportDecision(valid, dict.fromkeys(ids, "native_geometry_mask_invalid"), counts)
    reasons, locations = {}, {}
    for edge in interfaces:
        child = int(edge.body_id)
        if edge.support_id is None:
            forward = (rows["owner"] == child) & (rows["kind"] == 0)
            reverse = np.zeros(count, dtype=bool)
        else:
            support = int(edge.support_id)
            forward = (rows["owner"] == child) & (rows["partner_body"] == support) & (rows["kind"] == 2)
            reverse = (rows["owner"] == support) & (rows["partner_body"] == child) & (rows["kind"] == 2)
        relevant = (forward | reverse) & rows["valid"]
        normal = np.where(reverse[:, None], -rows["normal"], rows["normal"])
        point = np.where(reverse[:, None], rows["sample_m"], rows["partner_m"])
        area = None if native_geometry else np.where(reverse, rows["owner_face_area_m2"], rows["partner_face_area_m2"])
        finite = np.isfinite(normal).all(axis=1) & np.isfinite(point).all(axis=1)
        for name in ("gap_m", "radius_m", "elastic_load_n"):
            finite &= np.isfinite(rows[name])
        if edge.support_id is not None and not native_geometry:
            finite &= np.isfinite(area)
        if np.any(relevant & ~finite):
            reasons[edge.interface_id] = "nonfinite_contact_geometry"
            continue
        selected = relevant & finite & (normal @ up > policy.upward_dot_minimum)
        selected &= rows["elastic_load_n"] > 0
        selected &= rows["gap_m"] <= rows["radius_m"] + 0.01 * h_m
        selected &= np.maximum(rows["radius_m"] - rows["gap_m"], 0.0) <= 0.25 * h_m
        if native_geometry:
            selected &= rows["support_geometry_valid"]
        elif edge.support_id is not None:
            selected &= 2 * area > policy.quad_cross_tolerance_m2
        locations[edge.interface_id] = _unique_points(point[selected], policy.duplicate_distance_m)
        counts[edge.interface_id] = len(locations[edge.interface_id])
        valid[edge.interface_id] = bool(counts[edge.interface_id])
        if not valid[edge.interface_id]:
            reasons[edge.interface_id] = "no_loaded_valid_location"
    for child in sorted({edge.body_id for edge in interfaces}):
        edges = [edge.interface_id for edge in interfaces if edge.body_id == child]
        if any(valid[key] is None for key in edges):
            for key in edges:
                # An observed empty interface is still known to be absent.
                if valid[key] is not False:
                    valid[key] = None
                    reasons.setdefault(key, "support_union_unavailable")
            continue
        points = _unique_points(np.concatenate([locations[key] for key in edges]), policy.duplicate_distance_m)
        if not _rank_two(points, policy):
            for key in edges:
                valid[key] = False
                reasons[key] = "support_union_degenerate"
    return RestSupportDecision(valid, reasons, counts)
