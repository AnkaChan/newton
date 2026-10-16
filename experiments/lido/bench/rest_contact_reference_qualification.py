# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Small, explicit geometry and repeat checks for reference preparation.

These helpers do not approve a mapping or qualify the suite. Frozen use needs
the separate reviewed qualification proposal. Inputs must come from actual
exposed contact geometry. A force-feasibility witness is hypothetical; it is
never substituted for the native measured contact loads in the rest scorer.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError

from .rest_contact_metrics import RestInterface, mass_center
from .rest_contact_observations import NioRestObservation
from .rest_contact_support import RestSupportPolicy, _rank_two, _unique_points

__all__ = [
    "ReferenceLoadLocation",
    "body_bounds_nonoverlap",
    "compare_repeat_metrics",
    "nonnegative_load_balance",
    "physical_geometry",
    "support_hull",
]


@dataclass(frozen=True)
class ReferenceLoadLocation:
    """One shared normal-load variable on an actual contact feature pair."""

    body_id: str
    """Body receiving the positive normal force."""
    support_id: str | None
    """Body receiving the opposite force, or None for the fixed ground."""
    body_point_m: tuple[float, float, float]
    """Application point on the first body [m]."""
    support_point_m: tuple[float, float, float]
    """Application point on the support [m]."""
    normal: tuple[float, float, float]
    """Normal direction of force on the first body; normalized before use."""


def support_hull(points_m: np.ndarray, center_m: np.ndarray, *, h_m: float, policy: RestSupportPolicy) -> dict:
    """Measure the horizontal support hull with the frozen half-cell margin.

    The caller must establish that these are actual intended support points.
    The margin result applies only to one fixed horizontal support. Stacks and
    bridges need the coupled load-balance check. The frozen upward axis is +Y.
    """
    points, center = np.asarray(points_m, dtype=np.float64), np.asarray(center_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or center.shape != (3,):
        raise ValueError("support hull needs [N,3] locations and one COM")
    if not np.isfinite(points).all() or not np.isfinite(center).all() or not np.isfinite(h_m) or h_m <= 0:
        raise ValueError("support hull inputs must be finite and h positive")
    points = _unique_points(points, policy.duplicate_distance_m)
    result = {
        "location_count": len(points),
        "nonzero_support_area": False,
        "horizontal_area_m2": None,
        "projected_com_margin_m": None,
        "required_fixed_support_margin_m": 0.5 * h_m,
        "fixed_horizontal_support_margin_passed": False,
    }
    if not _rank_two(points, policy):
        return result
    try:
        hull = ConvexHull(points[:, [0, 2]])
    except QhullError:
        return result
    margin = float(np.min(-(hull.equations[:, :2] @ center[[0, 2]] + hull.equations[:, 2])))
    result.update(
        nonzero_support_area=bool(hull.volume > 0),
        horizontal_area_m2=float(hull.volume),
        projected_com_margin_m=margin,
        fixed_horizontal_support_margin_passed=bool(margin >= 0.5 * h_m),
    )
    return result


def body_bounds_nonoverlap(positions_m: dict[str, np.ndarray]) -> dict:
    """Prove disjoint material bounds, or report an unresolved exact-mesh test.

    Touching bounds have no positive-volume overlap. Overlapping bounds alone
    do not prove mesh overlap. This conservative check never rejects a mesh
    merely because its axis-aligned bounds overlap.
    """
    bounds = {}
    for body, values in positions_m.items():
        points = np.asarray(values, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError("body bounds require finite nonempty [N,3] positions")
        bounds[body] = (points.min(axis=0), points.max(axis=0))
    unresolved = []
    for first, second in combinations(bounds, 2):
        lo = np.maximum(bounds[first][0], bounds[second][0])
        hi = np.minimum(bounds[first][1], bounds[second][1])
        if np.all(hi > lo):
            unresolved.append([first, second])
    return {"status": "unresolved" if unresolved else "proven", "pairs_needing_exact_mesh_test": unresolved}


def nonnegative_load_balance(
    free_bodies: dict[str, tuple[float, tuple[float, float, float]]],
    contacts: list[ReferenceLoadLocation],
    *,
    gravity_m_s2: tuple[float, float, float],
    force_tolerance_n: float,
    torque_tolerance_nm: float,
    optimizer_feasibility_tolerance: float,
    time_limit_s: float,
) -> dict:
    """Find coupled nonnegative normal loads and check raw SI residuals.

    Each free body supplies its actual mass and mass COM. Every body pair has
    one shared load variable with opposite forces. Torques use each body's
    own application point and COM. This normal-only witness adds no friction
    capacity. All numerical tolerances and the remaining wall budget are
    explicit inputs. Failure is unresolved, not permission to change a scene.
    """
    tolerances = (force_tolerance_n, torque_tolerance_nm, optimizer_feasibility_tolerance, time_limit_s)
    if not all(np.isfinite(value) and value > 0 for value in tolerances):
        raise ValueError("load-balance tolerances and time limit must be finite and positive")
    if optimizer_feasibility_tolerance < 1e-10:
        raise ValueError("HiGHS rejects feasibility tolerances below 1e-10")
    gravity = np.asarray(gravity_m_s2, dtype=np.float64)
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or np.linalg.norm(gravity) == 0:
        raise ValueError("load balance requires finite nonzero gravity")
    ids, centers, masses = list(free_bodies), {}, {}
    if not ids:
        raise ValueError("load balance requires the complete free-body cohort")
    matrix, rhs = np.zeros((6 * len(ids), len(contacts))), np.zeros(6 * len(ids))
    for index, body in enumerate(ids):
        mass, center = free_bodies[body]
        center = np.asarray(center, dtype=np.float64)
        if not np.isfinite(mass) or mass <= 0 or center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("load balance requires positive masses and finite COMs")
        centers[body], masses[body] = center, mass
        rhs[6 * index : 6 * index + 3] = -mass * gravity
    for column, contact in enumerate(contacts):
        if contact.body_id not in ids or contact.body_id == contact.support_id:
            raise ValueError("each load must connect a free body to a different support")
        normal = np.asarray(contact.normal, dtype=np.float64)
        length = np.linalg.norm(normal)
        if normal.shape != (3,) or not np.isfinite(normal).all() or length <= 0:
            raise ValueError("contact direction must be finite and nonzero")
        normal = normal / length
        for body, point, sign in (
            (contact.body_id, contact.body_point_m, 1.0),
            (contact.support_id, contact.support_point_m, -1.0),
        ):
            if body not in centers:
                continue
            application = np.asarray(point, dtype=np.float64)
            if application.shape != (3,) or not np.isfinite(application).all():
                raise ValueError("contact application point must be finite")
            row = 6 * ids.index(body)
            matrix[row : row + 3, column] = sign * normal
            matrix[row + 3 : row + 6, column] = np.cross(application - centers[body], sign * normal)
    result = {
        "status": "unresolved",
        "force_tolerance_n": force_tolerance_n,
        "torque_tolerance_nm": torque_tolerance_nm,
        "optimizer_feasibility_tolerance": optimizer_feasibility_tolerance,
        "hypothetical_normal_loads_n": None,
        "body_residuals": {},
    }
    if not contacts:
        result["reason"] = "no_contact_locations"
        return result
    solve = linprog(
        np.zeros(len(contacts)),
        A_eq=matrix,
        b_eq=rhs,
        bounds=(0.0, None),
        method="highs",
        options={
            "primal_feasibility_tolerance": optimizer_feasibility_tolerance,
            "dual_feasibility_tolerance": optimizer_feasibility_tolerance,
            "time_limit": time_limit_s,
        },
    )
    result.update(optimizer_status=int(solve.status), optimizer_message=solve.message)
    if not solve.success or solve.x is None or not np.isfinite(solve.x).all():
        return result
    residual = (matrix @ solve.x - rhs).reshape(-1, 6)
    result["hypothetical_normal_loads_n"] = solve.x.tolist()
    okay = bool(np.all(solve.x >= 0.0))
    for index, body in enumerate(ids):
        force, torque = float(np.linalg.norm(residual[index, :3])), float(np.linalg.norm(residual[index, 3:]))
        result["body_residuals"][body] = {"force_n": force, "torque_nm": torque}
        okay &= force <= force_tolerance_n and torque <= torque_tolerance_nm
    result["status"] = "feasible" if okay else "unresolved"
    return result


def physical_geometry(
    observation: NioRestObservation,
    interfaces: list[RestInterface],
    free_masses_kg: dict[str, np.ndarray],
    *,
    support_policy: RestSupportPolicy,
    initial_clearance_tolerance_m: float,
    force_tolerance_n: float,
    torque_tolerance_nm: float,
    optimizer_feasibility_tolerance: float,
    time_limit_s: float,
) -> dict:
    """Check frozen source geometry without a Newton solve or learned query.

    Supply initial NIO exposed-face observations and source hex masses. Zero
    elastic load is expected at tangent start and is not a geometry failure.
    This conservative witness uses observed locations. If it cannot prove
    feasibility, the physics remains unresolved; no solver failure is excused.
    Pin identity is checked separately against the frozen initial-state hashes.
    """
    if not np.isfinite(initial_clearance_tolerance_m) or initial_clearance_tolerance_m < 0:
        raise ValueError("initial clearance tolerance must be explicit, finite, and nonnegative")
    if set(free_masses_kg) != {edge.body_id for edge in interfaces}:
        raise ValueError("physical geometry requires the complete frozen free-body cohort")
    result = {"status": "unresolved", "solver_independent": True, "reasons": [], "support_hulls": {}}
    if not observation.contact_data_complete or observation.invalid_reasons:
        result["reasons"].append("initial_contact_or_state_evidence_unavailable")
        return result
    rows = observation.contacts
    count = len(rows.get("owner", []))
    shapes = dict.fromkeys(
        ("owner", "partner_body", "kind", "valid", "gap_m", "radius_m", "owner_face_area_m2", "partner_face_area_m2"),
        (),
    )
    shapes.update(dict.fromkeys(("sample_m", "partner_m", "normal"), (3,)))
    if any(name not in rows or np.shape(rows[name]) != (count, *shape) for name, shape in shapes.items()):
        result["reasons"].append("source_exposed_face_channels_unavailable")
        return result
    geometry = [rows[name] for name in ("sample_m", "partner_m", "normal", "gap_m", "radius_m", "owner_face_area_m2")]
    if any(not np.isfinite(values).all() for values in geometry):
        result["reasons"].append("nonfinite_initial_contact_geometry")
        return result
    near = rows["valid"] & (rows["gap_m"] <= rows["radius_m"] + initial_clearance_tolerance_m)
    if np.any(near & (rows["gap_m"] < rows["radius_m"] - initial_clearance_tolerance_m)):
        result["reasons"].append("initial_contact_clearance_violation")
    used, contacts = np.zeros(count, dtype=bool), []
    locations = {body: [] for body in free_masses_kg}
    for edge in interfaces:
        child, support = int(edge.body_id), -1 if edge.support_id is None else int(edge.support_id)
        forward = (rows["owner"] == child) & (rows["partner_body"] == support)
        reverse = (
            np.zeros(count, dtype=bool) if support < 0 else (rows["owner"] == support) & (rows["partner_body"] == child)
        )
        expected = forward | reverse
        used |= expected
        normal = np.where(reverse[:, None], -rows["normal"], rows["normal"])
        support_area = np.where(reverse, rows["owner_face_area_m2"], rows["partner_face_area_m2"])
        selected = expected & near & (normal[:, 1] > support_policy.upward_dot_minimum)
        selected &= 2 * rows["owner_face_area_m2"] > support_policy.quad_cross_tolerance_m2
        if support >= 0:
            selected &= np.isfinite(support_area) & (2 * support_area > support_policy.quad_cross_tolerance_m2)
        if not np.any(selected):
            result["reasons"].append(f"missing_occupied_support:{edge.interface_id}")
        for index in np.flatnonzero(selected):
            body_point = rows["partner_m"][index] if reverse[index] else rows["sample_m"][index]
            support_point = rows["sample_m"][index] if reverse[index] else rows["partner_m"][index]
            locations[edge.body_id].append(support_point)
            contacts.append(
                ReferenceLoadLocation(
                    edge.body_id, edge.support_id, tuple(body_point), tuple(support_point), tuple(normal[index])
                )
            )
    if np.any(near & ~used):
        result["reasons"].append("unintended_initial_contact")
    bounds = body_bounds_nonoverlap(observation.positions_m)
    result["material_overlap"] = bounds
    if bounds["status"] != "proven":
        result["reasons"].append("exact_mesh_overlap_check_unresolved")
    bodies = {}
    for body, masses in free_masses_kg.items():
        center = mass_center(observation.positions_m[body], masses)
        bodies[body] = (float(np.sum(masses, dtype=np.float64)), tuple(center))
        hull = support_hull(np.asarray(locations[body]).reshape(-1, 3), center, h_m=0.025, policy=support_policy)
        result["support_hulls"][body] = hull
        if not hull["nonzero_support_area"]:
            result["reasons"].append(f"support_union_degenerate:{body}")
        edges = [edge for edge in interfaces if edge.body_id == body]
        if (
            len(edges) == 1
            and edges[0].support_id not in free_masses_kg
            and not hull["fixed_horizontal_support_margin_passed"]
        ):
            result["reasons"].append(f"fixed_support_hull_margin:{body}")
    result["normal_load_feasibility"] = nonnegative_load_balance(
        bodies,
        contacts,
        gravity_m_s2=(0.0, -9.81, 0.0),
        force_tolerance_n=force_tolerance_n,
        torque_tolerance_nm=torque_tolerance_nm,
        optimizer_feasibility_tolerance=optimizer_feasibility_tolerance,
        time_limit_s=time_limit_s,
    )
    result["contact_locations"] = [dataclasses.asdict(contact) for contact in contacts]
    result["source_body_mass_com"] = {
        body: {"mass_kg": mass, "center_m": center} for body, (mass, center) in bodies.items()
    }
    if result["normal_load_feasibility"]["status"] != "feasible":
        result["reasons"].append("normal_load_balance_unresolved")
    result["status"] = "feasible" if not result["reasons"] else "unresolved"
    return result


def compare_repeat_metrics(first: dict, repeat: dict, *, material_budget_fraction: float | None) -> dict:
    """Compare exact 1-2 s prefix metrics without smoothing or a default cutoff.

    The caller must verify identical inputs, code, selected solver setting,
    and 600 complete 300 Hz steps. Both absolute reference travel and its
    repeat difference are reported against the frozen 0.125 mm budget.
    """
    if material_budget_fraction is not None and (
        not np.isfinite(material_budget_fraction) or not 0 < material_budget_fraction <= 1
    ):
        raise ValueError("material budget fraction must be explicitly reviewed in (0,1]")
    result = {"status": "inputs_not_ready", "material_budget_fraction": material_budget_fraction}
    for key in ("travel_m", "support_loss_s"):
        if (
            not first.get("complete")
            or not repeat.get("complete")
            or not first.get(key)
            or first[key].keys() != repeat.get(key, {}).keys()
        ):
            return result
        if any(
            value is None or not np.isfinite(value)
            for metrics in (first[key], repeat[key])
            for value in metrics.values()
        ):
            return result
    difference = {key: abs(first["travel_m"][key] - value) for key, value in repeat["travel_m"].items()}
    absolute = {key: max(first["travel_m"][key], value) for key, value in repeat["travel_m"].items()}
    result.update(
        travel_difference_m=difference,
        absolute_travel_m=absolute,
        support_loss_difference_s={
            key: abs(first["support_loss_s"][key] - value) for key, value in repeat["support_loss_s"].items()
        },
        max_absolute_travel_budget_fraction=max(absolute.values()) / 0.000125,
        max_travel_difference_budget_fraction=max(difference.values()) / 0.000125,
    )
    if material_budget_fraction is None:
        result["status"] = "criterion_awaits_review"
    else:
        okay = first["passed"] and repeat["passed"]
        okay &= result["max_absolute_travel_budget_fraction"] <= material_budget_fraction
        okay &= result["max_travel_difference_budget_fraction"] <= material_budget_fraction
        result["status"] = "passed" if okay else "unresolved"
    return result
