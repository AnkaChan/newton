# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact-enabled Newton reference preparation, separate from NIO solver changes.

This is preparation code. It does not qualify the frozen benchmark on import,
fetch assets, start jobs, or assign unreviewed contact constants. The mapping
document lists the open choices. No frozen reference has been computed.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import time
from dataclasses import dataclass

import numpy as np

__all__ = [
    "PreparationBudget",
    "ReferenceBody",
    "ReferenceContactMapping",
    "ReferenceObservation",
    "ReferenceSession",
    "build_reference",
    "certify_convergence",
]


@dataclass(frozen=True)
class PreparationBudget:
    """One preparation allocation, including setup and final output [s].

    The caller supplies the allocation's original monotonic start time. Pass
    the same object to every scene and refinement. A job supervisor must also
    enforce a hard stop; a Python check cannot interrupt an active kernel.
    """

    started_monotonic_s: float
    """Original allocation start from time.monotonic(), including setup."""

    def remaining_s(self, *, now_s: float | None = None) -> float:
        """Return time remaining before the fixed 59-minute deadline [s]."""
        now = time.monotonic() if now_s is None else now_s
        if not np.isfinite(self.started_monotonic_s) or not np.isfinite(now):
            raise ValueError("budget times must be finite")
        if now < self.started_monotonic_s:
            raise ValueError("current time precedes allocation start")
        return max(0.0, 3540.0 - (now - self.started_monotonic_s))

    def check(self, *, now_s: float | None = None) -> None:
        """Stop preparation at its deadline without granting more time."""
        if self.remaining_s(now_s=now_s) <= 0.0:
            raise TimeoutError("inputs_not_ready: the single 59-minute preparation budget expired")


@dataclass
class ReferenceObservation:
    """A complete scorer result for one refinement and one physical window."""

    iterations: int
    """VBD iterations per physical step."""
    dt_s: float
    """Physical step size [s]."""
    window_start_s: float
    """Scored physical window start [s]."""
    window_duration_s: float
    """Scored physical window length [s]."""
    travel_m: dict[str, float | None]
    """Every world and support-relative trace, with fixed identity [m]."""
    support_loss_s: dict[str, float | None]
    """Every expected support interface, with fixed identity [s]."""
    passed: bool
    """The unchanged physical scorer's joint pass result."""
    complete: bool
    """Whether the whole window and all expected traces were measured."""
    invalid_reasons: tuple[str, ...]
    """Invalid state, pin drift, missing support evidence, or overflow reasons."""


def certify_convergence(observations: list[ReferenceObservation], *, mapping_reviewed: bool) -> dict:
    """Check section 7's four refinements without rounding missing evidence.

    Call separately for every physical window. The input adapter must check
    metric identities against the frozen cohort, before setting ``complete``.
    Compare the frozen discrete endpoint sums directly in seconds. Do not
    round differences to a time-step count or infer continuous-time guarantees.
    A separately unresolved check belongs in the run's invalid reasons.
    """
    unresolved = []
    if not mapping_reviewed:
        unresolved.append("contact_mapping_not_reviewed")
    expected = ((50, 1 / 300), (100, 1 / 300), (200, 1 / 300), (200, 1 / 600))
    runs = {(r.iterations, r.dt_s): r for r in observations}
    if len(runs) != len(observations) or set(runs) != set(expected):
        unresolved.append("missing_duplicate_or_unplanned_refinement")
    if unresolved:
        return {"status": "inputs_not_ready", "unresolved": unresolved, "selected_iterations": None}
    ordered = [runs[key] for key in expected]
    first = ordered[0]
    for run in ordered:
        if not run.complete or run.invalid_reasons:
            unresolved.append(f"invalid_or_incomplete:{run.iterations}:{run.dt_s}")
        if (run.window_start_s, run.window_duration_s) != (first.window_start_s, first.window_duration_s):
            unresolved.append("physical_window_mismatch")
        if not run.travel_m or not run.support_loss_s:
            unresolved.append("empty_metric_cohort")
        if set(run.travel_m) != set(first.travel_m) or set(run.support_loss_s) != set(first.support_loss_s):
            unresolved.append("metric_cohort_mismatch")
        values = (*run.travel_m.values(), *run.support_loss_s.values())
        if any(not isinstance(v, (int, float, np.number)) or not np.isfinite(v) or v < 0.0 for v in values):
            unresolved.append("invalid_metric_value")
    if (
        not np.isfinite(first.window_start_s)
        or first.window_start_s < 0.0
        or not np.isfinite(first.window_duration_s)
        or first.window_duration_s <= 0.0
    ):
        unresolved.append("invalid_physical_window")
    if (first.window_start_s, first.window_duration_s) not in ((1.0, 1.0), (2.0, 10.0)):
        unresolved.append("window_outside_frozen_protocol")
    if unresolved:
        return {"status": "inputs_not_ready", "unresolved": unresolved, "selected_iterations": None}
    # Write the frozen decimal allowances directly; a multiply chain adds an
    # extra representable float above the specified convergence boundary.
    travel_allowance_m = 0.0000125 if first.window_duration_s == 1.0 else 0.000125
    loss_allowance_s = 0.001
    comparisons = []
    for index, candidate in enumerate(ordered[:-1]):
        reasons = []
        targets = [ordered[index + 1]]
        if index < 2:
            targets.append(ordered[-1])
        for tighter in targets:
            if candidate.passed != tighter.passed:
                reasons.append("pass_fail_mismatch")
            for key, value in candidate.travel_m.items():
                if abs(value - tighter.travel_m[key]) > travel_allowance_m:
                    reasons.append(f"travel_not_converged:{key}")
            for key, value in candidate.support_loss_s.items():
                if abs(value - tighter.support_loss_s[key]) > loss_allowance_s:
                    reasons.append(f"support_loss_not_converged:{key}")
        comparisons.append({"iterations": candidate.iterations, "unresolved": reasons})
        if not reasons:
            return {
                "status": "qualified" if candidate.passed else "inputs_not_ready",
                "selected_iterations": candidate.iterations,
                "selected_dt_s": candidate.dt_s,
                "unresolved": [] if candidate.passed else ["converged_reference_fails_rest_criteria"],
                "comparisons": comparisons,
                "travel_convergence_allowance_m": travel_allowance_m,
                "support_loss_convergence_allowance_s": loss_allowance_s,
                "refinement_dt_s": [run.dt_s for run in ordered],
                "support_loss_s": [run.support_loss_s for run in ordered],
            }
    return {
        "status": "inputs_not_ready",
        "selected_iterations": None,
        "unresolved": [reason for item in comparisons for reason in item["unresolved"]],
        "comparisons": comparisons,
    }


@dataclass(frozen=True)
class ReferenceBody:
    """One body in original node order, with rest and posed coordinates in SI."""

    body_id: str
    """Frozen body identity, including held supports."""
    rest_m: np.ndarray
    """Material rest coordinates [m], shape [N, 3]."""
    positions_m: np.ndarray
    """Exact common-geometry source positions [m], shape [N, 3]."""
    velocities_m_s: np.ndarray
    """Source velocities [m/s], shape [N, 3]."""
    cells: np.ndarray
    """Hex cells in NIO corner order, shape [C, 8]."""
    cell_ijk: np.ndarray
    """Original integer lattice indices, shape [C, 3]."""
    pinned: np.ndarray
    """Realized pin mask, shape [N]."""
    young_pa: float
    """Young's modulus [Pa]."""
    poisson: float
    """Poisson ratio."""
    density_kg_m3: float
    """Mass density [kg/m^3]."""
    damping_pa_s: float
    """Tetrahedral material damping [Pa s]."""


@dataclass(frozen=True)
class ReferenceContactMapping:
    """Explicit contact choices; no values are implied by this type.

    Development values exercise mechanics only. Production needs a separately
    reviewed, hashed record. A record does not imply that two contact laws are
    equivalent. Every field must be included in the reference identity.
    """

    particle_radius_m: float
    """Newton particle radius for contact with the plane [m]."""
    ground_margin_m: float
    """Newton ground-shape surface margin [m]."""
    soft_contact_gap_m: float
    """Extra ground contact detection distance [m]."""
    self_contact_margin_m: float
    """Deformable contact interaction distance [m]."""
    self_contact_gap_m: float
    """Extra deformable contact detection distance [m]."""
    contact_stiffness_n_m: float
    """Explicit Newton soft and ground normal stiffness parameter [N/m]."""
    contact_damping_n_s_m: float
    """Explicit Newton soft and ground damping parameter [N s/m]."""
    friction_coefficient: float
    """Newton soft and ground friction coefficient."""
    friction_epsilon_m_s: float
    """Newton friction smoothing speed [m/s]."""
    topological_filter_rings: int
    """Adjacency exclusion distance in surface graph rings."""
    edge_parallel_epsilon: float
    """Newton edge degeneracy parameter; reviewed independently of the scorer."""
    dat_relaxation: float
    """Newton contact displacement bound relaxation factor."""
    vertex_contact_capacity: int
    """Per-vertex candidate contact capacity."""
    edge_contact_capacity: int
    """Per-edge candidate contact capacity."""
    ground_contact_capacity: int
    """Ground candidate contact capacity."""
    ground_full_surface: bool
    """Whether the plane also detects edge and face interior contacts."""
    ground_log_barrier: bool
    """Whether Newton uses its soft-contact log barrier for the ground."""
    review_record: str
    """Approval record location; empty means not reviewed."""
    unresolved: tuple[str, ...]
    """Remaining mapping or native support measurement questions."""

    def identity(self) -> str:
        """Return a SHA256 over the full explicit mapping record."""
        raw = json.dumps(dataclasses.asdict(self), sort_keys=True, allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()


@dataclass
class ReferenceSession:
    """One initialized Newton model with fixed node/body correspondence."""

    model: object
    """Newton model; its mass array is the scoring mass source."""
    solver: object
    """Contact-enabled Newton SolverVBD."""
    pipeline: object
    """Collision pipeline owned by the solver."""
    contacts: object
    """Native contact records from the collision pipeline."""
    state: object
    """Current committed physical state."""
    next_state: object
    """Next-state storage."""
    control: object
    """Newton control buffer."""
    body_slices: dict[str, slice]
    """Original body node slices in the combined model."""
    source_positions_m: np.ndarray
    """Unmodified float64 source positions before Newton storage conversion."""
    pinned: np.ndarray
    """Fixed source pin mask in combined node order."""
    mapping: ReferenceContactMapping
    """Full mapping record."""
    budget: PreparationBudget
    """Shared original preparation allocation deadline."""

    def positions_m(self) -> dict[str, np.ndarray]:
        """Return every body's positions as float64 [m], without pin repair."""
        q = self.state.particle_q.numpy().astype(np.float64)
        return {key: q[value].copy() for key, value in self.body_slices.items()}

    def masses_kg(self) -> dict[str, np.ndarray]:
        """Return actual Newton masses as float64 [kg], including zero pin masses."""
        mass = self.model.particle_mass.numpy().astype(np.float64)
        return {key: mass[value].copy() for key, value in self.body_slices.items()}

    def step(self, dt_s: float) -> dict:
        """Commit one step, then expose native contacts at the committed state.

        The returned candidate lists are evidence, not support booleans. Native
        force/load and support-patch classification still require review.
        """
        self.budget.check()
        if not np.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dt_s must be finite and positive")
        if not np.isfinite(self.state.particle_qd.numpy()).all():
            raise ValueError("nonfinite_initial_reference_velocity")
        self.state.clear_forces()
        self.next_state.clear_forces()
        anchor_m = self.state.particle_q.numpy().copy()
        self.solver.step(self.state, self.next_state, self.control, None, dt_s)
        self.state, self.next_state = self.next_state, self.state
        self.pipeline.collide(self.state, self.contacts, soft_self_contact=True)
        snapshot = self.contact_snapshot(dt_s=dt_s, anchor_m=anchor_m)
        q = self.state.particle_q.numpy()
        reasons = list(snapshot["invalid_reasons"])
        if not np.isfinite(q).all():
            reasons.append("nonfinite_reference_state")
        if not np.isfinite(self.state.particle_qd.numpy()).all():
            reasons.append("nonfinite_reference_velocity")
        if not np.array_equal(q[self.pinned], self.source_positions_m.astype(np.float32)[self.pinned]):
            reasons.append("held_pin_moved")
        tet_q = q.astype(np.float64)[self.model.tet_indices.numpy()]
        determinant = np.linalg.det(np.stack([tet_q[:, i] - tet_q[:, 0] for i in (1, 2, 3)], axis=-1))
        if np.any(determinant <= 0.0):
            reasons.append("inverted_reference_tetrahedron")
        try:
            self.budget.check()
        except TimeoutError:
            # The state is already committed. Return its evidence before the
            # recorder stops. The next step still rejects an expired budget.
            reasons.append("reference_allocation_deadline_exceeded_after_commit")
        snapshot["invalid_reasons"] = tuple(reasons)
        return snapshot

    def contact_snapshot(self, *, dt_s: float | None = None, anchor_m: np.ndarray | None = None) -> dict:
        """Copy native contact lists and report buffer overflow explicitly."""
        count = int(self.contacts.soft_contact_count.numpy()[0])
        capacity = self.contacts.soft_contact_max
        reasons = ["ground_contact_overflow"] if count > capacity else []
        ground = {
            name: getattr(self.contacts, name).numpy()[: min(count, capacity)].copy()
            for name in (
                "soft_contact_indices",
                "soft_contact_barycentric",
                "soft_contact_shape",
                "soft_contact_body_pos",
                "soft_contact_normal",
            )
        }
        native = self.contacts.soft_self_contact_data
        deformable = {}
        if native is None:
            reasons.append("deformable_contact_data_missing")
        else:
            for prefix in ("vertex_colliding_triangles", "edge_colliding_edges"):
                for suffix in ("", "_offsets", "_buffer_sizes", "_count", "_min_dist"):
                    name = prefix + suffix
                    deformable[name] = getattr(native, name).numpy().copy()
                if np.any(deformable[prefix + "_count"] > deformable[prefix + "_buffer_sizes"]):
                    reasons.append(prefix + "_overflow")
        snapshot = {
            "ground": ground,
            "ground_count": count,
            "deformable": deformable,
            "invalid_reasons": tuple(reasons),
            "support_valid": None,
            "support_status": "inputs_not_ready:support_semantics_require_review",
        }
        if dt_s is not None and anchor_m is not None:
            observations, observation_reasons = _observe_contacts(self, snapshot, dt_s, anchor_m)
            snapshot["observations"] = observations
            snapshot["invalid_reasons"] += tuple(observation_reasons)
        return snapshot


@functools.lru_cache(maxsize=1)
def _observation_kernel():
    """Reuse the exact native geometry and force functions without solver edits.

    These internal functions are version-bound to the recorded Newton source.
    The existing convergence_vbd reference also uses native internal forces.
    They are not exposed as a new Newton public API.
    """
    import warp as wp

    from newton._src.geometry.kernels import triangle_closest_point
    from newton._src.solvers.vbd.particle_vbd_kernels import damp_collision, evaluate_self_contact_force_norm
    from newton._src.solvers.vbd.rigid_vbd_kernels import (
        _compute_body_particle_contact_force,
        _evaluate_rigid_soft_contact_force_norm,
    )

    @wp.kernel
    def observe(
        kinds: wp.array[int],
        features: wp.array[wp.vec4i],
        ground_bary: wp.array[wp.vec3],
        ground_points: wp.array[wp.vec3],
        ground_normals: wp.array[wp.vec3],
        pos: wp.array[wp.vec3],
        anchor: wp.array[wp.vec3],
        ground_radius: float,
        self_radius: float,
        ke: float,
        kd: float,
        friction_epsilon: float,
        parallel_epsilon: float,
        dt: float,
        ground_log_barrier: bool,
        point_a: wp.array[wp.vec3],
        point_b: wp.array[wp.vec3],
        normals: wp.array[wp.vec3],
        distances: wp.array[float],
        elastic_loads: wp.array[float],
        loads: wp.array[float],
        valid: wp.array[int],
        geometry_valid: wp.array[int],
    ):
        row = wp.tid()
        ids = features[row]
        a = wp.vec3(0.0)
        b = wp.vec3(0.0)
        prev_a = wp.vec3(0.0)
        prev_b = wp.vec3(0.0)
        normal = wp.vec3(0.0)
        distance = float(0.0)
        radius = self_radius
        geometry_valid[row] = 1
        if kinds[row] == 0:
            bary = ground_bary[row]
            for j in range(3):
                if ids[j] >= 0:
                    a += bary[j] * pos[ids[j]]
                    prev_a += bary[j] * anchor[ids[j]]
            b = ground_points[row]
            prev_b = b
            normal = ground_normals[row]
            distance = wp.dot(a - b, normal)
            radius = ground_radius
        elif kinds[row] == 1:
            a = pos[ids[0]]
            prev_a = anchor[ids[0]]
            b, bary, _feature_type = triangle_closest_point(pos[ids[1]], pos[ids[2]], pos[ids[3]], a)
            triangle_cross = wp.cross(pos[ids[2]] - pos[ids[1]], pos[ids[3]] - pos[ids[1]])
            geometry_valid[row] = int(wp.length(triangle_cross) > 0.0)
            for j in range(3):
                prev_b += bary[j] * anchor[ids[j + 1]]
            distance = wp.length(a - b)
            if distance > 0.0:
                normal = (a - b) / distance
        else:
            edge_a = pos[ids[1]] - pos[ids[0]]
            edge_b = pos[ids[3]] - pos[ids[2]]
            geometry_valid[row] = int(
                wp.dot(edge_a, edge_a) > parallel_epsilon and wp.dot(edge_b, edge_b) > parallel_epsilon
            )
            st = wp.closest_point_edge_edge(pos[ids[0]], pos[ids[1]], pos[ids[2]], pos[ids[3]], parallel_epsilon)
            a = pos[ids[0]] + st[0] * (pos[ids[1]] - pos[ids[0]])
            b = pos[ids[2]] + st[1] * (pos[ids[3]] - pos[ids[2]])
            prev_a = anchor[ids[0]] + st[0] * (anchor[ids[1]] - anchor[ids[0]])
            prev_b = anchor[ids[2]] + st[1] * (anchor[ids[3]] - anchor[ids[2]])
            distance = st[2]
            if distance > 0.0:
                normal = (a - b) / distance
        point_a[row] = a
        point_b[row] = b
        normals[row] = normal
        distances[row] = distance
        valid[row] = int(kinds[row] == 0 or distance > 0.0)
        load = float(0.0)
        elastic_load = float(0.0)
        if distance < radius and valid[row] == 1:
            dx = (a - prev_a) - (b - prev_b)
            if kinds[row] == 0:
                force, _hessian = _compute_body_particle_contact_force(
                    distance, radius, normal, dx, ke, kd, 0.0, friction_epsilon, dt, ground_log_barrier
                )
                load = wp.dot(normal, force)
                derivative, _normal_hessian = _evaluate_rigid_soft_contact_force_norm(
                    distance, radius, ke, ground_log_barrier
                )
                elastic_load = -derivative
            else:
                derivative, _hessian_scalar = evaluate_self_contact_force_norm(distance, radius, ke)
                damping, _damping_hessian = damp_collision(wp.dot(normal, dx) / dt, 1.0, normal, kd, dt)
                load = -derivative + wp.dot(normal, damping)
                elastic_load = -derivative
        elastic_loads[row] = elastic_load
        loads[row] = load

    return observe


def _observe_contacts(session: ReferenceSession, snapshot: dict, dt_s: float, anchor_m: np.ndarray) -> tuple:
    """Return native normal loads at committed positions and fixed slip anchors."""
    import warp as wp

    model = session.model
    mapping = session.mapping
    kinds, features, owner_partner = [], [], []
    ground_bary, ground_points, ground_normals = [], [], []
    owner = np.empty(model.particle_count, dtype=np.int32)
    body_ids = list(session.body_slices)
    for index, body_id in enumerate(body_ids):
        owner[session.body_slices[body_id]] = index
    ground = snapshot["ground"]
    for row, nodes in enumerate(ground["soft_contact_indices"]):
        kinds.append(0)
        features.append([*nodes, -1])
        owner_partner.append((int(owner[nodes[0]]), -1))
        ground_bary.append(ground["soft_contact_barycentric"][row])
        ground_points.append(ground["soft_contact_body_pos"][row])
        ground_normals.append(ground["soft_contact_normal"][row])
    native = snapshot["deformable"]
    triangles = model.tri_indices.numpy()
    edges = model.edge_indices.numpy()
    for kind, prefix in ((1, "vertex_colliding_triangles"), (2, "edge_colliding_edges")):
        if prefix not in native:
            continue
        pairs = native[prefix].reshape(-1, 2)
        seen = set()
        for row, detected in enumerate(native[prefix + "_count"]):
            offset = native[prefix + "_offsets"][row]
            capacity = native[prefix + "_buffer_sizes"][row]
            for first, second in pairs[offset : offset + min(detected, capacity)]:
                key = (int(first), int(second)) if kind == 1 else tuple(sorted((int(first), int(second))))
                if key in seen:
                    continue
                seen.add(key)
                nodes = [first, *triangles[second]] if kind == 1 else [*edges[first, 2:4], *edges[second, 2:4]]
                partners = (int(owner[nodes[0]]), int(owner[nodes[-1]]))
                if partners[0] == partners[1]:
                    continue
                kinds.append(kind)
                features.append(nodes)
                owner_partner.append(partners)
                ground_bary.append((0.0, 0.0, 0.0))
                ground_points.append((0.0, 0.0, 0.0))
                ground_normals.append((0.0, 0.0, 0.0))
    if not kinds:
        return [], []
    device = model.device
    vec = lambda values: wp.array(np.asarray(values, dtype=np.float32), dtype=wp.vec3, device=device)  # noqa: E731
    a, b, normals = [wp.empty(len(kinds), dtype=wp.vec3, device=device) for _ in range(3)]
    distance, elastic_loads, loads = [wp.empty(len(kinds), dtype=float, device=device) for _ in range(3)]
    valid = wp.empty(len(kinds), dtype=int, device=device)
    geometry_valid = wp.empty(len(kinds), dtype=int, device=device)
    wp.launch(
        _observation_kernel(),
        dim=len(kinds),
        inputs=[
            wp.array(kinds, dtype=int, device=device),
            wp.array(np.asarray(features, dtype=np.int32), dtype=wp.vec4i, device=device),
            vec(ground_bary),
            vec(ground_points),
            vec(ground_normals),
            session.state.particle_q,
            vec(anchor_m),
            mapping.particle_radius_m + mapping.ground_margin_m,
            mapping.self_contact_margin_m,
            model.soft_contact_ke,
            model.soft_contact_kd,
            mapping.friction_epsilon_m_s,
            mapping.edge_parallel_epsilon,
            dt_s,
            mapping.ground_log_barrier,
        ],
        outputs=[a, b, normals, distance, elastic_loads, loads, valid, geometry_valid],
        device=device,
    )
    a, b, normals, distance, elastic_loads, loads = [
        array.numpy().astype(np.float64) for array in (a, b, normals, distance, elastic_loads, loads)
    ]
    validity = valid.numpy()
    geometry_validity = geometry_valid.numpy()
    observations, reasons = [], []
    for row, (first, second) in enumerate(owner_partner):
        if not validity[row] or not np.isfinite(np.r_[a[row], b[row], normals[row], distance[row], loads[row]]).all():
            reasons.append(f"invalid_native_contact_geometry:{row}")
            continue
        radius = (
            mapping.particle_radius_m + mapping.ground_margin_m if kinds[row] == 0 else mapping.self_contact_margin_m
        )
        for reverse in range(1 if second < 0 else 2):
            observations.append(
                {
                    "owner": body_ids[second if reverse else first],
                    "partner": None if second < 0 else body_ids[first if reverse else second],
                    "point_m": (b[row] if reverse else a[row]).tolist(),
                    "partner_point_m": (a[row] if reverse else b[row]).tolist(),
                    "normal": (-normals[row] if reverse else normals[row]).tolist(),
                    "gap_m": float(distance[row]),
                    "surface_gap_m": float(distance[row] - radius),
                    "radius_m": float(radius),
                    "compressive_load_n": float(loads[row]),
                    "elastic_load_n": float(elastic_loads[row]),
                    "support_geometry_valid": bool(geometry_validity[row]),
                    "native_kind": ("ground", "vertex_triangle", "edge_edge")[kinds[row]],
                    "native_row": row,
                }
            )
    return observations, reasons


def build_reference(
    bodies: list[ReferenceBody],
    mapping: ReferenceContactMapping,
    *,
    gravity_m_s2: tuple[float, float, float],
    ground_height_m: float | None,
    iterations: int,
    budget: PreparationBudget,
    device: str,
    development_fixture: bool = False,
) -> ReferenceSession:
    """Build actual ground and deformable contact without moving source nodes.

    CPU fixtures may use unreviewed constants only with the explicit development
    flag. Production requires a reviewed mapping without unresolved choices.
    This function never submits a job or creates a new preparation budget.
    ``ground_height_m=None`` preserves an absent source ground plane.
    """
    budget.check()
    if not development_fixture and (not mapping.review_record or mapping.unresolved):
        raise ValueError("inputs_not_ready: contact and native support mapping require approval")
    if development_fixture and device != "cpu":
        raise ValueError("only CPU development fixtures are enabled before preparation approval")
    if not bodies or len({body.body_id for body in bodies}) != len(bodies):
        raise ValueError("nonempty unique body IDs are required")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    mapping.identity()  # Reject nonfinite JSON before device initialization.
    for name in (
        "particle_radius_m",
        "ground_margin_m",
        "soft_contact_gap_m",
        "self_contact_gap_m",
        "contact_damping_n_s_m",
        "friction_coefficient",
    ):
        if getattr(mapping, name) < 0.0:
            raise ValueError(f"{name} must be nonnegative")
    for name in (
        "self_contact_margin_m",
        "contact_stiffness_n_m",
        "friction_epsilon_m_s",
        "edge_parallel_epsilon",
    ):
        if getattr(mapping, name) <= 0.0:
            raise ValueError(f"{name} must be positive")
    for name in ("vertex_contact_capacity", "edge_contact_capacity", "ground_contact_capacity"):
        if type(getattr(mapping, name)) is not int or getattr(mapping, name) < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not 0.0 < mapping.dat_relaxation < 1.0:
        raise ValueError("dat_relaxation must be in (0,1)")
    if type(mapping.topological_filter_rings) is not int or mapping.topological_filter_rings < 1:
        raise ValueError("topological_filter_rings must be a positive integer")
    import warp as wp

    import newton
    from newton.solvers import SolverBase, SolverVBD

    from ..convergence_vbd import voxel_tetrahedra

    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=gravity_m_s2)
    slices = {}
    for body in bodies:
        rest = np.asarray(body.rest_m, dtype=np.float64)
        current = np.asarray(body.positions_m, dtype=np.float64)
        velocity = np.asarray(body.velocities_m_s, dtype=np.float64)
        pins = np.asarray(body.pinned, dtype=bool)
        if rest.ndim != 2 or rest.shape[1] != 3 or current.shape != rest.shape or velocity.shape != rest.shape:
            raise ValueError("body rest, positions, and velocity must have matching [N,3] shapes")
        if pins.shape != (len(rest),) or not all(np.isfinite(a).all() for a in (rest, current, velocity)):
            raise ValueError("invalid pin shape or nonfinite body coordinates")
        if not 0.0 <= body.poisson < 0.5 or body.young_pa <= 0.0 or body.density_kg_m3 <= 0.0:
            raise ValueError("invalid body material")
        if np.any(velocity[pins] != 0.0):
            raise ValueError("held pins must have zero source velocity")
        tets = voxel_tetrahedra(body.cells, body.cell_ijk)
        vertices = rest[tets]
        determinants = np.linalg.det(np.stack([vertices[:, i] - vertices[:, 0] for i in (1, 2, 3)], axis=-1))
        if not np.all(determinants > 0.0):
            raise ValueError("reference rest tetrahedra must have positive volume")
        start = builder.particle_count
        mu = body.young_pa / (2.0 * (1.0 + body.poisson))
        lam = body.young_pa * body.poisson / ((1.0 + body.poisson) * (1.0 - 2.0 * body.poisson))
        builder.add_soft_mesh(
            pos=wp.vec3(0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0),
            vertices=rest.tolist(),
            indices=tets.reshape(-1).tolist(),
            density=body.density_kg_m3,
            k_mu=mu,
            k_lambda=lam,
            k_damp=body.damping_pa_s,
            particle_radius=mapping.particle_radius_m,
            add_surface_mesh_edges=True,
        )
        stop = builder.particle_count
        slices[body.body_id] = slice(start, stop)
        for local, fixed in enumerate(pins):
            if fixed:
                builder.particle_mass[start + local] = 0.0
        # Rest matrices have been made. Initial geometry must also drive contact
        # filtering, so install it before finalization and solver construction.
        builder.particle_q[start:stop] = [wp.vec3(*p) for p in current]
        builder.particle_qd[start:stop] = [wp.vec3(*v) for v in velocity]
    cfg = newton.ModelBuilder.ShapeConfig(
        ke=mapping.contact_stiffness_n_m,
        kd=mapping.contact_damping_n_s_m,
        mu=mapping.friction_coefficient,
        margin=mapping.ground_margin_m,
        gap=0.0,
        has_particle_collision=True,
    )
    if ground_height_m is not None:
        builder.add_ground_plane(height=ground_height_m, cfg=cfg)
    builder.color()
    model = builder.finalize(device=device)
    pins = np.concatenate([body.pinned for body in bodies]).astype(bool)
    mass = model.particle_mass.numpy()
    inv_mass = model.particle_inv_mass.numpy()
    mass[pins] = 0.0
    inv_mass[pins] = 0.0
    if np.any(mass[~pins] <= 0.0):
        raise ValueError("free particles must have positive tetrahedral mass")
    model.particle_mass.assign(mass)
    model.particle_inv_mass.assign(inv_mass)
    model.soft_contact_ke = mapping.contact_stiffness_n_m
    model.soft_contact_kd = mapping.contact_damping_n_s_m
    model.soft_contact_mu = mapping.friction_coefficient
    pipeline = newton.CollisionPipeline(
        model,
        soft_contact_max=mapping.ground_contact_capacity,
        soft_contact_gap=mapping.soft_contact_gap_m,
        enable_rigid_soft_full_surface_contact=mapping.ground_full_surface,
        contact_matching="latest",
    )
    solver = SolverVBD(
        model,
        iterations=iterations,
        friction_epsilon=mapping.friction_epsilon_m_s,
        particle_enable_self_contact=True,
        particle_enable_tile_solve=False,
        particle_self_contact_margin=mapping.self_contact_margin_m,
        particle_self_contact_gap=mapping.self_contact_gap_m,
        particle_topological_contact_filter_threshold=mapping.topological_filter_rings,
        particle_rest_shape_contact_exclusion_radius=0.0,
        particle_edge_parallel_epsilon=mapping.edge_parallel_epsilon,
        dat_conservative_bound_relaxation=mapping.dat_relaxation,
        rigid_avbd_linear_beta=0.0,
        particle_vertex_contact_buffer_size=mapping.vertex_contact_capacity,
        particle_edge_contact_buffer_size=mapping.edge_contact_capacity,
        rigid_soft_contact_use_log_barrier=mapping.ground_log_barrier,
        collision_pipeline=pipeline,
        collision_frequency={
            SolverBase.CollisionSlot.RIGID: 1,
            SolverBase.CollisionSlot.SOFT_SELF_CONTACT: 1,
        },
        collision_frequency_type={
            SolverBase.CollisionSlot.RIGID: SolverBase.CollisionFrequencyType.ITERATIONS,
            SolverBase.CollisionSlot.SOFT_SELF_CONTACT: SolverBase.CollisionFrequencyType.ITERATIONS,
        },
    )
    session = ReferenceSession(
        model=model,
        solver=solver,
        pipeline=pipeline,
        contacts=solver.contacts,
        state=model.state(),
        next_state=model.state(),
        control=model.control(),
        body_slices=slices,
        source_positions_m=np.concatenate([body.positions_m for body in bodies]).astype(np.float64),
        pinned=pins,
        mapping=mapping,
        budget=budget,
    )
    pipeline.collide(session.state, session.contacts, soft_self_contact=True)
    budget.check()
    return session
