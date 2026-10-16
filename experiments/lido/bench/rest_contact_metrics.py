# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental, backend-neutral scorer for the frozen rest-contact protocol.

The caller supplies SI positions, actual fixed nodal masses, fixed support-local
patch IDs, and fresh support-validity decisions. This module does not infer
contact from distance. ``None`` means unavailable contact evidence; ``False``
means a measured loss of the expected support. Geometry adapters must preserve
that distinction.

Patch IDs and degeneracy tolerances still require Anka's approval before frozen
scene scoring. ``RestFramePolicy`` has no tolerance defaults. A named policy is
an identity, not proof of approval. Development tests use synthetic data only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

__all__ = [
    "RestBody",
    "RestFramePolicy",
    "RestInterface",
    "RestMode",
    "RestScorer",
    "fit_support_frame",
    "mass_center",
    "summarize_rest_suite",
]


class RestMode(str, Enum):
    """Select one frozen physical-step protocol."""

    QUICK = "quick"
    FULL = "full"


@dataclass(frozen=True)
class RestBody:
    """Identify one permanently measured free body with fixed nodal masses."""

    body_id: str
    """Stable body identifier; adapters convert native indices to strings."""
    masses_kg: np.ndarray
    """Actual nodal masses [kg], in the supplied position array's local order."""


@dataclass(frozen=True)
class RestInterface:
    """Identify one expected support and its fixed material patch."""

    interface_id: str
    """Stable interface identifier, distinct from transient contact-pair IDs."""
    body_id: str
    """Identifier of the measured supported body."""
    support_id: str | None
    """Support body identifier, or None for the fixed ground plane."""
    patch_vertex_ids: tuple[int, ...]
    """Fixed, unique support-local vertex indices; empty for ground."""


@dataclass(frozen=True)
class RestFramePolicy:
    """Declare numerical frame semantics without implicit tolerances.

    Rank is measured from each centered patch's mean covariance. Its second
    singular value must exceed both the absolute tolerance [m²] and the
    relative tolerance times its first singular value. The cross covariance
    uses the same rule. A reflected fit is undefined when its second and third
    singular values differ by no more than that covariance cutoff. Equal patch
    weights remain fixed. These choices require review before benchmark use.
    """

    name: str
    """Policy identity recorded in every result."""
    rank_absolute_tolerance_m2: float
    """Absolute lower bound on the second covariance singular value [m²]."""
    rank_relative_tolerance: float
    """Relative lower bound on the second singular value, in [0, 1)."""

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Frame policy needs a nonempty identity")
        if not np.isfinite(self.rank_absolute_tolerance_m2) or self.rank_absolute_tolerance_m2 < 0.0:
            raise ValueError("Absolute rank tolerance must be finite and nonnegative")
        if not np.isfinite(self.rank_relative_tolerance) or not 0.0 <= self.rank_relative_tolerance < 1.0:
            raise ValueError("Relative rank tolerance must be finite and in [0, 1)")


def _points(values) -> np.ndarray:
    points = np.asarray(values, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError("Positions must have shape [nonzero vertex count, 3]")
    return points


def mass_center(positions_m: np.ndarray, masses_kg: np.ndarray) -> np.ndarray:
    """Compute a fixed-mass COM [m] with float64 multiplication and reduction."""
    points = _points(positions_m)
    masses = np.asarray(masses_kg, dtype=np.float64)
    if masses.shape != (len(points),) or not np.isfinite(masses).all() or (masses < 0.0).any():
        raise ValueError("Nodal masses must be finite, nonnegative, and match the vertex count")
    total = np.sum(masses, dtype=np.float64)
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Body mass must be finite and positive")
    return np.sum(points * masses[:, None], axis=0, dtype=np.float64) / total


def _rank_two(singular: np.ndarray, absolute: float, relative: float) -> bool:
    return bool(len(singular) >= 2 and singular[1] > max(absolute, relative * singular[0]))


def fit_support_frame(
    reference_points_m: np.ndarray,
    current_points_m: np.ndarray,
    *,
    policy: RestFramePolicy,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the equal-weight patch center [m] and proper reference-to-world rotation.

    A planar rank-two patch is valid. Collinear, collapsed, nonfinite, or
    rank-deficient correspondence data raises ValueError. The caller must mark
    that frame unavailable; it must not replace its motion with zero.
    """
    reference = _points(reference_points_m)
    current = _points(current_points_m)
    if reference.shape != current.shape or len(reference) < 3:
        raise ValueError("A patch needs at least three fixed matching vertices")
    if not np.isfinite(reference).all() or not np.isfinite(current).all():
        raise ValueError("A support patch contains nonfinite coordinates")
    center = np.mean(current, axis=0, dtype=np.float64)
    reference_centered = (reference - np.mean(reference, axis=0, dtype=np.float64)) / np.sqrt(len(reference))
    current_centered = (current - center) / np.sqrt(len(current))
    absolute = policy.rank_absolute_tolerance_m2
    relative = policy.rank_relative_tolerance
    for patch in (reference_centered, current_centered):
        if not _rank_two(np.linalg.svd(patch.T @ patch, compute_uv=False), absolute, relative):
            raise ValueError("A support patch is collinear or collapsed under the explicit frame policy")
    u, singular, vt = np.linalg.svd(reference_centered.T @ current_centered)
    if not _rank_two(singular, absolute, relative):
        raise ValueError("Patch correspondence has a degenerate rigid fit under the explicit frame policy")
    orientation = np.eye(3, dtype=np.float64)
    orientation[2, 2] = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    if orientation[2, 2] < 0.0 and singular[1] - singular[2] <= max(absolute, relative * singular[0]):
        raise ValueError("Patch correspondence has a nonunique reflected proper rigid fit")
    rotation = vt.T @ orientation @ u.T
    return center, rotation


class _Window:
    def __init__(self, anchor: int, end: int, traces: Sequence[str], interfaces: Sequence[str], *, sample_rate_hz: int):
        self.anchor = anchor
        self.end = end
        self.sample_rate_hz = sample_rate_hz
        self.intervals = 0
        self.travel = dict.fromkeys(traces, 0.0)
        self.travel_unknown = dict.fromkeys(traces, 0)
        self.lost = dict.fromkeys(interfaces, 0)
        self.support_unknown = dict.fromkeys(interfaces, 0)
        self.failures = {}

    @property
    def movement_limit(self) -> float:
        return 0.000125 * ((self.end - self.anchor) / self.sample_rate_hz)

    def sample(self, step, previous, current, support_valid):
        if not self.anchor < step <= self.end:
            return
        self.intervals += 1
        for trace_id in self.travel:
            before, after = previous[trace_id], current[trace_id]
            if before is None or after is None:
                self.travel_unknown[trace_id] += 1
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    travel = self.travel[trace_id] + float(np.linalg.norm(after - before))
                if not np.isfinite(travel):
                    self.travel_unknown[trace_id] += 1
                    self.failures.setdefault(
                        ("nonfinite_com_travel", trace_id),
                        {
                            "reason": "nonfinite_com_travel",
                            "id": trace_id,
                            "first_step": step,
                            "first_time_s": step / self.sample_rate_hz,
                        },
                    )
                    continue
                self.travel[trace_id] = travel
                if self.travel[trace_id] > self.movement_limit:
                    self.failures.setdefault(
                        ("com_travel", trace_id),
                        {
                            "reason": "com_travel",
                            "id": trace_id,
                            "first_step": step,
                            "first_time_s": step / self.sample_rate_hz,
                        },
                    )
        for interface_id in self.lost:
            valid = support_valid.get(interface_id)
            if valid is None:
                self.support_unknown[interface_id] += 1
            elif not valid:
                self.lost[interface_id] += 1
                # The 10 ms allowance is exactly three base or six refined reference intervals.
                if self.lost[interface_id] > self.sample_rate_hz // 100:
                    self.failures.setdefault(
                        ("support_loss", interface_id),
                        {
                            "reason": "support_loss",
                            "id": interface_id,
                            "first_step": step,
                            "first_time_s": step / self.sample_rate_hz,
                        },
                    )

    def summarize(self):
        complete = self.intervals == self.end - self.anchor
        unknown = any(self.travel_unknown.values()) or any(self.support_unknown.values())
        return {
            "anchor_step": self.anchor,
            "first_interval_step": self.anchor + 1,
            "end_step": self.end,
            "required_intervals": self.end - self.anchor,
            "completed_intervals": self.intervals,
            "complete": complete,
            "movement_limit_m": self.movement_limit,
            "support_loss_limit_s": 0.010,
            "travel_m": {
                key: value if complete and not self.travel_unknown[key] else None for key, value in self.travel.items()
            },
            "travel_lower_bound_m": dict(self.travel),
            "travel_unknown_intervals": dict(self.travel_unknown),
            "support_loss_s": {
                key: value / self.sample_rate_hz if complete and not self.support_unknown[key] else None
                for key, value in self.lost.items()
            },
            "support_loss_lower_bound_s": {key: value / self.sample_rate_hz for key, value in self.lost.items()},
            "support_loss_intervals": dict(self.lost),
            "support_unknown_intervals": dict(self.support_unknown),
            "failures": list(self.failures.values()),
            "passed": complete and not unknown and not self.failures,
        }


class RestScorer:
    """Accumulate fixed-cohort metrics at every committed physical step.

    This experimental API uses stable string IDs. Initial positions are step 0.
    ``add_step`` requires consecutive physical steps, starting at 1. Held
    support positions must be present even though their bodies are outside the
    measured free-body cohort. The caller supplies invalid-state reasons such
    as inversions, rejected nonfinite queries, and reference nonconvergence.
    The scorer itself detects missing and nonfinite required positions.

    A result cannot pass with incomplete windows, undefined data, invalid
    states, or any failed trace. Partial metrics remain explicit lower bounds.
    Instances copy fixed masses, initial material patches, and sampled COMs.
    This constructor always uses the frozen NIO rate of 300 Hz. The dedicated
    ``for_reference`` constructor supports the independent reference's 600 Hz
    convergence check while preserving the same physical-time windows.
    """

    def __init__(
        self,
        bodies: Sequence[RestBody],
        interfaces: Sequence[RestInterface],
        initial_positions_m: Mapping[str, np.ndarray],
        *,
        frame_policy: RestFramePolicy,
        mode: RestMode,
    ):
        self.mode = RestMode(mode)
        self.frame_policy = frame_policy
        if not isinstance(frame_policy, RestFramePolicy):
            raise TypeError("An explicit RestFramePolicy is required")
        self._bodies = {body.body_id: np.array(body.masses_kg, dtype=np.float64, copy=True) for body in bodies}
        self._interfaces = tuple(
            RestInterface(item.interface_id, item.body_id, item.support_id, tuple(item.patch_vertex_ids))
            for item in interfaces
        )
        if not bodies or len(self._bodies) != len(bodies):
            raise ValueError("Measured body IDs must be nonempty and unique")
        interface_ids = [interface.interface_id for interface in interfaces]
        if not interfaces or len(set(interface_ids)) != len(interface_ids):
            raise ValueError("Expected interface IDs must be nonempty and unique")
        if any(not isinstance(key, str) or not key for key in (*self._bodies, *interface_ids)):
            raise ValueError("Body and interface IDs must be nonempty strings")
        required = set(self._bodies)
        self._reference_patches = {}
        for interface in interfaces:
            if interface.body_id not in self._bodies:
                raise ValueError("Each interface must support a measured body")
            if interface.support_id is None:
                if interface.patch_vertex_ids:
                    raise ValueError("The ground plane has no material patch vertices")
                continue
            if not isinstance(interface.support_id, str) or not interface.support_id:
                raise ValueError("Support body IDs must be nonempty strings")
            if interface.support_id == interface.body_id:
                raise ValueError("A body cannot be its own expected support")
            required.add(interface.support_id)
            patch_ids = interface.patch_vertex_ids
            if len(patch_ids) < 3 or len(set(patch_ids)) != len(patch_ids):
                raise ValueError("Object support patches need at least three unique fixed vertex IDs")
            if any(not isinstance(index, (int, np.integer)) or index < 0 for index in patch_ids):
                raise ValueError("Patch vertex IDs must be nonnegative integer indices")
            if interface.support_id not in initial_positions_m:
                raise ValueError("Initial support positions are required")
            support = _points(initial_positions_m[interface.support_id])
            if max(patch_ids) >= len(support):
                raise ValueError("Patch vertex ID is outside the fixed support topology")
            self._reference_patches[interface.interface_id] = support[list(patch_ids)].copy()
        if set(self._bodies) != {interface.body_id for interface in interfaces}:
            raise ValueError("Every measured body needs its fixed expected support interfaces")
        if not required <= set(initial_positions_m):
            raise ValueError("Initial positions must contain all measured bodies and their supports")
        self._position_shapes = {key: _points(initial_positions_m[key]).shape for key in sorted(required)}
        for body_id, masses in self._bodies.items():
            mass_center(initial_positions_m[body_id], masses)
            masses.setflags(write=False)
        self._step = 0
        self._invalid = {}
        self._unresolved = {}
        self._sample_rate_hz = 300
        self._protocol_kind = "nio"
        self._make_windows()
        self._previous = self._coordinates(initial_positions_m, step=0)

    @classmethod
    def for_reference(
        cls,
        bodies: Sequence[RestBody],
        interfaces: Sequence[RestInterface],
        initial_positions_m: Mapping[str, np.ndarray],
        *,
        frame_policy: RestFramePolicy,
        mode: RestMode,
        sample_rate_hz: int,
    ) -> RestScorer:
        """Build a scorer for native reference samples at 300 or 600 Hz.

        The 600 Hz rate is solely the independent reference's dt/2 convergence
        check. It does not change the NIO protocol. Supply every committed
        reference step, without downsampling. Settling remains 0 to 2 s; its
        gate remains 1 to 2 s; full rest remains 2 to 12 s. Motion budgets and the 10 ms
        support-loss allowance remain unchanged. This constructor does not
        establish contact-mapping readiness or reference convergence.
        """
        if not isinstance(sample_rate_hz, int) or sample_rate_hz not in (300, 600):
            raise ValueError("The reference sample rate must be 300 or 600 Hz")
        scorer = cls(bodies, interfaces, initial_positions_m, frame_policy=frame_policy, mode=mode)
        scorer._sample_rate_hz = sample_rate_hz
        scorer._protocol_kind = "reference"
        scorer._make_windows()
        return scorer

    def _make_windows(self):
        rate = self._sample_rate_hz
        trace_ids = [f"world:{key}" for key in self._bodies]
        trace_ids += [f"relative:{item.interface_id}" for item in self._interfaces if item.support_id is not None]
        interface_ids = [item.interface_id for item in self._interfaces]
        self._windows = {"settling_gate": _Window(rate, 2 * rate, trace_ids, interface_ids, sample_rate_hz=rate)}
        if self.mode == RestMode.FULL:
            self._windows["rest"] = _Window(2 * rate, 12 * rate, trace_ids, interface_ids, sample_rate_hz=rate)

    @property
    def required_steps(self) -> int:
        """Return the fixed physical-step horizon for this mode."""
        return self._sample_rate_hz * (2 if self.mode == RestMode.QUICK else 12)

    @staticmethod
    def _record(events, reason, identifier, step):
        event = events.setdefault(
            (reason, identifier),
            {"reason": reason, "id": identifier, "first_step": step, "last_step": step, "count": 0},
        )
        event["last_step"] = step
        event["count"] += 1

    def _coordinates(self, positions, *, step):
        points = {}
        for body_id, shape in self._position_shapes.items():
            if body_id not in positions:
                self._record(self._unresolved, "missing_body", body_id, step)
                continue
            try:
                value = _points(positions[body_id])
            except (TypeError, ValueError):
                self._record(self._unresolved, "invalid_position_shape", body_id, step)
                continue
            if value.shape != shape:
                self._record(self._unresolved, "changed_body_topology", body_id, step)
            elif not np.isfinite(value).all():
                self._record(self._invalid, "nonfinite_positions", body_id, step)
            else:
                points[body_id] = value
        centers = {}
        for body_id, masses in self._bodies.items():
            centers[body_id] = None
            if body_id in points:
                with np.errstate(over="ignore", invalid="ignore"):
                    center = mass_center(points[body_id], masses)
                if np.isfinite(center).all():
                    centers[body_id] = center
                else:
                    self._record(self._invalid, "nonfinite_com", body_id, step)
        coordinates = {f"world:{key}": value for key, value in centers.items()}
        for interface in self._interfaces:
            if interface.support_id is None:
                continue
            trace_id = f"relative:{interface.interface_id}"
            coordinates[trace_id] = None
            if interface.support_id not in points or centers[interface.body_id] is None:
                continue
            patch = points[interface.support_id][list(interface.patch_vertex_ids)]
            try:
                center, rotation = fit_support_frame(
                    self._reference_patches[interface.interface_id], patch, policy=self.frame_policy
                )
            except (ValueError, np.linalg.LinAlgError):
                self._record(self._unresolved, "undefined_support_frame", interface.interface_id, step)
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                relative = rotation.T @ (centers[interface.body_id] - center)
            if np.isfinite(relative).all():
                coordinates[trace_id] = relative
            else:
                self._record(self._invalid, "nonfinite_relative_com", interface.interface_id, step)
        return coordinates

    def add_step(
        self,
        step_index: int,
        positions_m: Mapping[str, np.ndarray],
        support_valid: Mapping[str, bool | None],
        *,
        invalid_reasons: Sequence[str] = (),
    ) -> None:
        """Record a committed state and fresh per-interface support decisions.

        Args:
            step_index: Consecutive physical step, starting at 1.
            positions_m: Required body positions [m] in fixed local node order.
            support_valid: Expected-interface validity; None means unavailable.
            invalid_reasons: Invalid-run reasons detected by the backend.
        """
        if not isinstance(step_index, int) or step_index != self._step + 1:
            raise ValueError("Physical step indices must be consecutive, starting at 1")
        if step_index > self.required_steps:
            raise ValueError("Physical step exceeds the selected frozen protocol")
        for interface in self._interfaces:
            valid = support_valid.get(interface.interface_id)
            if valid is not None and not isinstance(valid, (bool, np.bool_)):
                raise TypeError("Support decisions must be bool or None")
        for reason in invalid_reasons:
            if not isinstance(reason, str) or not reason:
                raise ValueError("Invalid-run reasons must be nonempty strings")
        current = self._coordinates(positions_m, step=step_index)
        for reason in invalid_reasons:
            self._record(self._invalid, reason, "run", step_index)
        for interface in self._interfaces:
            if support_valid.get(interface.interface_id) is None:
                self._record(self._unresolved, "missing_support_evidence", interface.interface_id, step_index)
        for window in self._windows.values():
            window.sample(step_index, self._previous, current, support_valid)
        self._previous = current
        self._step = step_index

    def summarize(self) -> dict:
        """Return JSON-safe metrics, coverage, failure times, and fixed cohorts."""
        windows = {name: window.summarize() for name, window in self._windows.items()}
        complete = self._step == self.required_steps
        failed = bool(self._invalid) or any(window["failures"] for window in windows.values())
        if failed:
            status = f"{self.mode.value}_fail"
        elif self._unresolved:
            status = "unresolved"
        elif not complete:
            status = "incomplete"
        else:
            status = f"{self.mode.value}_pass"
        relative_ids = [item.interface_id for item in self._interfaces if item.support_id is not None]
        return {
            "mode": self.mode.value,
            "protocol_kind": self._protocol_kind,
            "sample_rate_hz": self._sample_rate_hz,
            "status": status,
            "complete": complete,
            "completed_steps": self._step,
            "required_steps": self.required_steps,
            "completed_time_s": self._step / self._sample_rate_hz,
            "body_count": len(self._bodies),
            "interface_count": len(self._interfaces),
            "relative_trace_count": len(relative_ids),
            "body_ids": list(self._bodies),
            "interface_ids": [item.interface_id for item in self._interfaces],
            "relative_interface_ids": relative_ids,
            "frame_policy": {
                "name": self.frame_policy.name,
                "rank_absolute_tolerance_m2": self.frame_policy.rank_absolute_tolerance_m2,
                "rank_relative_tolerance": self.frame_policy.rank_relative_tolerance,
            },
            "windows": windows,
            "invalid_events": list(self._invalid.values()),
            "unresolved_events": list(self._unresolved.values()),
            "did_not_settle": bool(windows["settling_gate"]["failures"]),
        }


def summarize_rest_suite(scene_results: Mapping[str, dict], *, mode: RestMode) -> dict:
    """Require all 12 frozen scenes and all 23/24/10 measured cohort entries.

    The input adapter must also verify exact per-scene identities against the
    frozen manifest. Counts alone do not establish input integrity.
    """
    mode = RestMode(mode)
    expected = [f"{kind}{index:02d}" for kind in ("G", "O") for index in range(1, 7)]
    missing = sorted(set(expected) - set(scene_results))
    unexpected = sorted(set(scene_results) - set(expected))
    totals = {
        key: sum(result.get(key, 0) for result in scene_results.values())
        for key in ("body_count", "interface_count", "relative_trace_count")
    }
    cohort_ok = totals == {"body_count": 23, "interface_count": 24, "relative_trace_count": 10}
    modes_ok = all(result.get("mode") == mode.value for result in scene_results.values())
    protocols = {(result.get("protocol_kind"), result.get("sample_rate_hz")) for result in scene_results.values()}
    protocols_ok = len(protocols) == 1 and protocols <= {("nio", 300), ("reference", 300), ("reference", 600)}
    if missing or unexpected or not cohort_ok or not modes_ok or not protocols_ok:
        status = "inputs_not_ready"
    elif all(
        result.get("status") == f"{mode.value}_pass" and result.get("complete") for result in scene_results.values()
    ):
        status = f"{mode.value}_pass"
    elif any(result.get("status") == f"{mode.value}_fail" for result in scene_results.values()):
        status = f"{mode.value}_fail"
    elif any(result.get("status") == "unresolved" for result in scene_results.values()):
        status = "unresolved"
    else:
        status = "incomplete"
    return {
        "mode": mode.value,
        "status": status,
        "missing_scene_ids": missing,
        "unexpected_scene_ids": unexpected,
        "cohort_counts_match": cohort_ok,
        "modes_match": modes_ok,
        "protocols_match": protocols_ok,
        **totals,
        "scene_statuses": {key: result.get("status") for key, result in scene_results.items()},
    }
