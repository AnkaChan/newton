# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bind and record the frozen Newton reference without submitting jobs.

Production entry requires an explicit reviewed mapping file. Each caller must
pass the same allocation budget across all scenes. A separate job supervisor
must enforce the hard deadline; this module never starts or extends an allocation.
"""

from __future__ import annotations

import dataclasses
import gzip
import importlib.util
import json
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .rest_contact_fall import RestGroundPlane, classify_falls
from .rest_contact_inputs import MANIFEST_SHA256, source_identity, verify_inventory, verify_origins
from .rest_contact_metrics import RestBody, RestFramePolicy, RestInterface, RestMode, RestScorer, fit_support_frame
from .rest_contact_observations import NioRestObservation, NioRestObserver
from .rest_contact_reference import (
    PreparationBudget,
    ReferenceBody,
    ReferenceContactMapping,
    ReferenceObservation,
    ReferenceSession,
    build_reference,
    certify_convergence,
)
from .rest_contact_reference_qualification import compare_repeat_metrics, physical_geometry
from .rest_contact_scene import APPROVED_PATCH_SHA256, approved_policy, verify_initial_batch
from .rest_contact_support import RestSupportPolicy, classify_support
from .schema import file_sha256

__all__ = [
    "ReferenceScene",
    "bodies_from_batch",
    "load_frozen_reference_scene",
    "normalize_reference_observation",
    "prepare_frozen_physical_geometry",
    "prepare_frozen_scene_reference",
    "sample_reference_run",
]

_REFINEMENTS = ((50, 300), (100, 300), (200, 300), (200, 600))
_SCORER_SOURCE_PATHS = (
    "experiments/lido/bench/rest_contact_metrics.py",
    "experiments/lido/bench/rest_contact_support.py",
    "experiments/lido/bench/rest_contact_fall.py",
    "experiments/lido/bench/rest_contact_observations.py",
)


def _reference_source_paths(repo: Path) -> list[str]:
    """Hash complete runtime trees, including contact and topology helpers."""
    paths = {"uv.lock", "pyproject.toml"}
    excluded = {"tests", "docs", "examples", "generated", "__pycache__"}
    for package in ("experiments/lido", "experiments/learned_intrinsic_solver", "newton"):
        for path in (repo / package).rglob("*.py"):
            relative = path.relative_to(repo)
            if not excluded.intersection(relative.parts):
                paths.add(relative.as_posix())
    return sorted(paths)


@dataclass
class ReferenceScene:
    """Hold fixed source geometry, cohort, and reviewed scoring policies."""

    scene_id: str
    """Frozen scene ID or an explicit separate development fixture ID."""
    bodies: list[ReferenceBody]
    """All free and held bodies in source node order."""
    free_body_ids: tuple[str, ...]
    """Permanent measured cohort."""
    interfaces: list[RestInterface]
    """Permanent expected support graph and material patches."""
    frame_policy: RestFramePolicy
    """Reviewed support-frame numerical policy."""
    support_policy: RestSupportPolicy
    """Reviewed support classification policy."""
    gravity_m_s2: tuple[float, float, float]
    """Unmodified source gravity [m/s²]."""
    ground_height_m: float | None
    """Source plane height [m]; None preserves an absent plane."""
    input_identity: dict
    """Frozen input and source hashes, independent of solver settings."""
    source_observation: NioRestObservation | None = None
    """Initial exposed-face evidence, independent of Newton and learned queries."""
    source_masses_kg: dict[str, np.ndarray] | None = None
    """Actual source hex masses for physical feasibility, separate from tet masses."""
    initial_pins_verified: bool = False
    """True only after the complete source state matches the frozen hashes."""


def _numpy(value) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


def bodies_from_batch(batch) -> list[ReferenceBody]:
    """Convert a realized batch, preserving holes, order, pins, and SI units."""
    bodies = []
    offsets = [int(value) for value in batch.corner_off]
    if len(offsets) != batch.O + 1 or len(batch.grids) != batch.O:
        raise ValueError("batch body layout is inconsistent")
    for body_id, grid in enumerate(batch.grids):
        begin, end = offsets[body_id : body_id + 2]
        material = batch.material.si[body_id]
        h, dt = float(material["h"]), float(material["dt"])
        if not np.isfinite(h) or not np.isfinite(dt) or h <= 0.0 or dt <= 0.0:
            raise ValueError("body source units must be positive and finite")
        bodies.append(
            ReferenceBody(
                body_id=str(body_id),
                rest_m=_numpy(grid.corner_lattice).astype(np.float64) * h,
                positions_m=_numpy(batch.X[begin:end]).astype(np.float64) * h,
                velocities_m_s=_numpy(batch.V[begin:end]).astype(np.float64) * h / dt,
                cells=_numpy(grid.cells).astype(np.int64),
                cell_ijk=_numpy(grid.voxel_index).astype(np.int64),
                pinned=_numpy(batch.pinned[begin:end]).astype(bool),
                young_pa=float(material["E"]),
                poisson=float(material["nu"]),
                density_kg_m3=float(material["rho"]),
                damping_pa_s=float(material["eta"]),
            )
        )
    return bodies


def _verify_sources(bundle: Path, repo: Path) -> None:
    errors = verify_inventory(bundle, expected_manifest_sha256=MANIFEST_SHA256)
    if not errors:
        errors.extend(verify_origins(repo, json.loads((bundle / "origin_files.json").read_text())))
    if errors:
        raise ValueError(f"inputs_not_ready: frozen input mismatch: {errors}")


def load_frozen_reference_scene(*, bundle: Path, docs: Path, repo: Path, scene_id: str) -> ReferenceScene:
    """Use the verified frozen wrapper and check every initial-state tensor.

    This only builds the CPU initial state. It never runs Newton or NIO.
    Generic SceneV5 reconstruction is insufficient for these occupied grids.
    """
    bundle, docs, repo = Path(bundle), Path(docs), Path(repo)
    _verify_sources(bundle, repo)
    protocol = json.loads((bundle / "protocol.json").read_text())
    scene = next((item for item in protocol["scenes"] if item["id"] == scene_id), None)
    if scene is None:
        raise ValueError(f"scene is outside the frozen cohort: {scene_id}")
    baseline = json.loads((bundle / "baseline/realized_initial_states.json").read_text())
    initial = next(item for item in baseline["scenes"] if item["id"] == scene_id)
    patch_data, frame, support = approved_policy(docs)
    patches = {
        (item["body"], item["support"]): tuple(item["support_vertex_ids_local"])
        for item in patch_data["interfaces"]
        if item["scene"] == scene_id
    }
    spec = importlib.util.spec_from_file_location("frozen_reference_scene_factory", bundle / "scenes/scene_factory.py")
    factory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(factory)
    source_scene, batch, metadata = factory.build_preview_batch(
        bundle / "scenes" / f"{scene_id}.json", SimpleNamespace(context_window="ring1", physical_floor=True), "cpu"
    )
    try:
        verify_initial_batch(batch, initial)
        bodies = bodies_from_batch(batch)
        observer = NioRestObserver(batch)
        source_observation = observer.observe(batch)
        source_masses = observer.masses_kg
    finally:
        batch.release()
    interfaces = [
        RestInterface(
            f"{edge['body']}/{edge['support']}",
            str(edge["body"]),
            None if edge["support"] == "ground" else str(edge["support"]),
            () if edge["support"] == "ground" else patches[(edge["body"], edge["support"])],
        )
        for edge in scene["expected_supports"]
    ]
    _verify_sources(bundle, repo)
    return ReferenceScene(
        scene_id=scene_id,
        bodies=bodies,
        free_body_ids=tuple(str(body) for body in scene["free_body_ids"]),
        interfaces=interfaces,
        frame_policy=frame,
        support_policy=support,
        gravity_m_s2=tuple(float(value) for value in source_scene.gravity),
        ground_height_m=float(source_scene.plane_height) if metadata["plane"] else None,
        input_identity={
            "manifest_sha256": MANIFEST_SHA256,
            "approved_patch_sha256": APPROVED_PATCH_SHA256,
            "scene_sha256": file_sha256(bundle / "scenes" / f"{scene_id}.json"),
        },
        source_observation=source_observation,
        source_masses_kg=source_masses,
        initial_pins_verified=True,
    )


def normalize_reference_observation(session: ReferenceSession, snapshot: dict) -> NioRestObservation:
    """Expose native reference channels to the common support classifier."""
    rows = snapshot.get("observations", [])
    vectors = {name: np.empty((len(rows), 3), dtype=np.float64) for name in ("sample_m", "partner_m", "normal")}
    scalars = {
        name: np.empty(len(rows), dtype=np.float64)
        for name in ("gap_m", "radius_m", "elastic_load_n", "compressive_load_n")
    }
    integers = {name: np.empty(len(rows), dtype=np.int64) for name in ("owner", "partner_body", "kind")}
    valid = np.ones(len(rows), dtype=bool)
    geometry = np.empty(len(rows), dtype=bool)
    for index, row in enumerate(rows):
        integers["owner"][index] = int(row["owner"])
        integers["partner_body"][index] = -1 if row["partner"] is None else int(row["partner"])
        integers["kind"][index] = 0 if row["native_kind"] == "ground" else 2
        vectors["sample_m"][index], vectors["partner_m"][index] = row["point_m"], row["partner_point_m"]
        vectors["normal"][index] = row["normal"]
        for name, values in scalars.items():
            values[index] = row[name]
        if not isinstance(row["support_geometry_valid"], (bool, np.bool_)):
            raise ValueError("native support geometry mask must be Boolean")
        geometry[index] = row["support_geometry_valid"]
    reasons = tuple(snapshot.get("invalid_reasons", ()))
    complete = "observations" in snapshot and not reasons
    return NioRestObservation(
        positions_m=session.positions_m(),
        contacts={**vectors, **scalars, **integers, "valid": valid, "support_geometry_valid": geometry},
        contact_data_complete=complete,
        invalid_reasons=reasons,
    )


class _ReferenceMeasurement:
    def __init__(self, scene, session, mode, sample_rate_hz):
        self.scene = scene
        positions = session.positions_m()
        masses = session.masses_kg()
        self.free_masses = {body: masses[body] for body in scene.free_body_ids}
        self.scorer = RestScorer.for_reference(
            [RestBody(body, mass) for body, mass in self.free_masses.items()],
            scene.interfaces,
            positions,
            frame_policy=scene.frame_policy,
            mode=mode,
            sample_rate_hz=sample_rate_hz,
        )
        self.reference_patches = {
            edge.interface_id: positions[edge.support_id][list(edge.patch_vertex_ids)]
            for edge in scene.interfaces
            if edge.support_id is not None
        }
        self.ground_planes = {
            edge.interface_id: RestGroundPlane((0.0, 1.0, 0.0), scene.ground_height_m)
            for edge in scene.interfaces
            if edge.support_id is None and scene.ground_height_m is not None
        }
        self.confirmed_falls, self.unresolved_falls, self.support_diagnostics = {}, {}, {}

    def sample(self, observation, step):
        scene = self.scene
        support = classify_support(
            observation,
            scene.interfaces,
            policy=scene.support_policy,
            h_m=0.025,
            gravity_m_s2=scene.gravity_m_s2,
        )
        frames = {}
        for edge in scene.interfaces:
            if edge.support_id is None:
                continue
            try:
                fit_support_frame(
                    self.reference_patches[edge.interface_id],
                    observation.positions_m[edge.support_id][list(edge.patch_vertex_ids)],
                    policy=scene.frame_policy,
                )
                frames[edge.interface_id] = True
            except (KeyError, ValueError, np.linalg.LinAlgError):
                frames[edge.interface_id] = None
        falls = classify_falls(
            observation.positions_m,
            self.free_masses,
            scene.interfaces,
            support_valid=support.valid,
            frame_available=frames,
            ground_planes=self.ground_planes,
            gravity_m_s2=scene.gravity_m_s2,
        )
        invalid = list(observation.invalid_reasons)
        for body, fallen in falls.fallen.items():
            if fallen:
                self.confirmed_falls.setdefault(body, step)
                invalid.append(f"confirmed_fall:{body}")
            elif fallen is None:
                self.unresolved_falls.setdefault((body, falls.reasons[body]), step)
        for key, reason in support.reasons.items():
            self.support_diagnostics.setdefault((key, reason), step)
        self.scorer.add_step(step, observation.positions_m, support.valid, invalid_reasons=invalid)
        return {
            "support_valid": support.valid,
            "support_reasons": support.reasons,
            "support_location_counts": support.location_counts,
            "falls": dataclasses.asdict(falls),
            "invalid_reasons": invalid,
        }


def _check_work_budget(budget: PreparationBudget) -> None:
    budget.check()
    if budget.remaining_s() <= 20.0:
        raise TimeoutError("inputs_not_ready: final_output_reserve (20 seconds within original allocation)")


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _finalize_result(path: Path, result: dict, budget: PreparationBudget) -> dict:
    _write_json(path, result)
    if budget.remaining_s() <= 0.0:
        result["complete"] = False
        result["status"] = "inputs_not_ready"
        result["unfinished_reason"] = "allocation_deadline_exceeded_during_final_output"
        _write_json(path, result)
    return result


def _evidence_files(output_dir: Path, budget: PreparationBudget) -> list[dict]:
    records = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file():
            continue
        _check_work_budget(budget)
        records.append(
            {"path": path.relative_to(output_dir).as_posix(), "bytes": path.stat().st_size, "sha256": file_sha256(path)}
        )
        _check_work_budget(budget)
    return records


def sample_reference_run(
    scene: ReferenceScene,
    session: ReferenceSession,
    *,
    iterations: int,
    sample_rate_hz: int,
    mode: RestMode,
    budget: PreparationBudget,
    output_dir: Path,
) -> dict:
    """Record every physical state and native contact row, with a fixed reserve.

    Preallocated arrays may contain an unused tail after interruption. Only
    ``trace.committed_states`` rows are valid. Never score the unused tail.
    The output directory must be fresh; previous results are never replaced.
    """
    started = time.monotonic()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("reference output directory must be empty")
    measurement = _ReferenceMeasurement(scene, session, mode, sample_rate_hz)
    positions = np.concatenate(list(session.positions_m().values()))
    expected = measurement.scorer.required_steps
    position_trace = np.lib.format.open_memmap(
        output_dir / "positions_m.npy", mode="w+", dtype=np.float64, shape=(expected + 1, *positions.shape)
    )
    velocity_trace = np.lib.format.open_memmap(
        output_dir / "velocities_m_s.npy", mode="w+", dtype=np.float64, shape=(expected + 1, *positions.shape)
    )
    position_trace[0] = positions
    velocity_trace[0] = session.state.particle_qd.numpy().astype(np.float64)
    completed, unfinished = 0, None
    initial_invalid = [] if np.isfinite(velocity_trace[0]).all() else ["nonfinite_initial_reference_velocity"]
    with gzip.open(output_dir / "native_contacts.jsonl.gz", "wt", encoding="utf-8") as contacts:
        try:
            if initial_invalid:
                raise ValueError(initial_invalid[0])
            for step in range(1, expected + 1):
                _check_work_budget(budget)
                snapshot = session.step(1.0 / sample_rate_hz)
                observation = normalize_reference_observation(session, snapshot)
                velocity = session.state.particle_qd.numpy().astype(np.float64)
                velocity_invalid = not np.isfinite(velocity).all()
                if velocity_invalid and "nonfinite_reference_velocity" not in observation.invalid_reasons:
                    observation = dataclasses.replace(
                        observation, invalid_reasons=(*observation.invalid_reasons, "nonfinite_reference_velocity")
                    )
                diagnostics = measurement.sample(observation, step)
                position_trace[step] = np.concatenate(list(observation.positions_m.values()))
                velocity_trace[step] = velocity
                completed = step
                contacts.write(
                    json.dumps(
                        {"step": step, "native_rows": snapshot.get("observations"), **diagnostics}, allow_nan=False
                    )
                    + "\n"
                )
                if velocity_invalid:
                    raise ValueError("nonfinite_reference_velocity")
                _check_work_budget(budget)
        except (TimeoutError, ValueError, RuntimeError, KeyError, np.linalg.LinAlgError) as exc:
            unfinished = str(exc)
    position_trace.flush()
    velocity_trace.flush()
    summary = measurement.scorer.summarize()
    if budget.remaining_s() <= 0.0:
        unfinished = "inputs_not_ready: allocation_deadline_exceeded_during_output"
    result = {
        "scene_id": scene.scene_id,
        "iterations": iterations,
        "sample_rate_hz": sample_rate_hz,
        "dt_s": 1.0 / sample_rate_hz,
        "metrics": summary,
        "complete": summary["complete"] and unfinished is None,
        "status": "measured" if summary["complete"] and unfinished is None else "inputs_not_ready",
        "unfinished_reason": unfinished,
        "initial_invalid_reasons": initial_invalid,
        "wall_seconds": time.monotonic() - started,
        "input_identity": scene.input_identity,
        "trace": {
            "committed_states": completed + 1,
            "allocated_states": expected + 1,
            "body_slices": {key: [value.start, value.stop] for key, value in session.body_slices.items()},
            "positions": "positions_m.npy",
            "velocities": "velocities_m_s.npy",
            "contacts": "native_contacts.jsonl.gz",
        },
        "native_masses_kg": {key: value.tolist() for key, value in session.masses_kg().items()},
        "source_position_rounding_max_m": float(np.max(np.abs(positions - session.source_positions_m))),
        "confirmed_falls": [{"body": body, "first_step": step} for body, step in measurement.confirmed_falls.items()],
        "unresolved_fall_observations": [
            {"body": body, "reason": reason, "first_step": step}
            for (body, reason), step in measurement.unresolved_falls.items()
        ],
        "support_diagnostics": [
            {"interface": edge, "reason": reason, "first_step": step}
            for (edge, reason), step in measurement.support_diagnostics.items()
        ],
    }
    return _finalize_result(output_dir / "summary.json", result, budget)


def _certificate(runs: list[dict], *, mapping_reviewed: bool) -> dict:
    certificates, observations_by_window = {}, {}
    for window_name, start, duration in (("settling_gate", 1.0, 1.0), ("rest", 2.0, 10.0)):
        observations = []
        for run in runs:
            metrics = run["metrics"]
            window = metrics["windows"][window_name]
            invalid = tuple(event["reason"] for event in metrics["invalid_events"])
            invalid += tuple(event["reason"] for event in metrics["unresolved_events"])
            if run["unfinished_reason"]:
                invalid += (run["unfinished_reason"],)
            observations.append(
                ReferenceObservation(
                    iterations=run["iterations"],
                    dt_s=run["dt_s"],
                    window_start_s=start,
                    window_duration_s=duration,
                    travel_m=window["travel_m"],
                    support_loss_s=window["support_loss_s"],
                    passed=window["passed"] and not invalid,
                    complete=metrics["complete"] and window["complete"],
                    invalid_reasons=invalid,
                )
            )
        observations_by_window[window_name] = observations
        certificates[window_name] = certify_convergence(observations, mapping_reviewed=mapping_reviewed)
    selected = None
    if all(value["status"] == "qualified" for value in certificates.values()):
        for index, (iterations, _) in enumerate(_REFINEMENTS[:-1]):
            agrees = True
            for name, observations in observations_by_window.items():
                candidate = observations[index]
                allowance = certificates[name]["travel_convergence_allowance_m"]
                for target in {index + 1, 3}:
                    tighter = observations[target]
                    agrees &= candidate.passed == tighter.passed
                    agrees &= all(abs(v - tighter.travel_m[k]) <= allowance for k, v in candidate.travel_m.items())
                    agrees &= all(
                        abs(v - tighter.support_loss_s[k]) <= 0.001 for k, v in candidate.support_loss_s.items()
                    )
            if agrees:
                selected = iterations
                break
    return {
        "kind": "numerical_convergence_only",
        "status": "qualified" if selected is not None else "inputs_not_ready",
        "selected_iterations": selected,
        "selected_dt_s": 1 / 300 if selected is not None else None,
        "windows": certificates,
    }


def _qualification_gates(
    scene_id: str,
    certificate: dict,
    *,
    geometry: dict | None = None,
    repeat: dict | None = None,
    mapping_reviewed: bool = False,
) -> dict:
    """Keep numerical agreement separate from all preparation requirements."""
    physical = "qualified" if geometry is not None and geometry["status"] == "feasible" else "not_measured"
    if geometry is not None and geometry["status"] != "feasible":
        physical = "unresolved"
    repeat_required = scene_id in {"G01", "O04"}
    repeat_ready = not repeat_required or (repeat is not None and repeat["status"] == "passed")
    ready = physical == "qualified" and certificate["status"] == "qualified" and repeat_ready and mapping_reviewed
    return {
        "status": "qualified" if ready else "inputs_not_ready",
        "numerical_convergence": certificate["status"],
        "physical_feasibility": physical,
        "geometry_and_load_balance": physical,
        "repeat_check": {
            "status": repeat["status"]
            if repeat is not None
            else ("protocol_awaits_review" if repeat_required else "not_required_for_this_scene"),
            "required_scene_ids": ["G01", "O04"],
            "repeat_required_for_this_scene": repeat_required,
            "prefix_steps": 600 if repeat is not None else None,
            "material_budget_fraction": repeat.get("material_budget_fraction") if repeat is not None else None,
        },
        "suite_qualification": "not_assessed_by_per_scene_runner",
        "mapping": "qualified" if mapping_reviewed else "unresolved",
    }


def _qualification_record(path: Path) -> dict:
    record = json.loads(Path(path).read_text())
    if not record.get("review_record"):
        raise ValueError("inputs_not_ready: qualification semantics require explicit review")
    if record.get("repeat_prefix_steps") != 600:
        raise ValueError("only the proposed 600-step repeat prefix is implemented; it needs review before use")
    return record


def _scorer_policy_identity(repo: Path, docs: Path) -> dict:
    expected = json.loads((docs / "rest_contact_scorer_identity_v1.json").read_text())["source"]
    if source_identity(repo, list(expected["files"])) != expected:
        raise ValueError("full scorer source differs from its reviewed identity")
    return expected


def _save_source_geometry(path: Path, scene: ReferenceScene) -> None:
    if scene.source_observation is None or scene.source_masses_kg is None:
        return
    np.savez(path / "source_contact_geometry.npz", **scene.source_observation.contacts)
    np.savez(path / "source_hex_masses_kg.npz", **scene.source_masses_kg)


def _compare_repeated_run(baseline: dict, repeated: dict, *, material_budget_fraction: float | None) -> dict:
    metrics = repeated["metrics"]
    if (
        repeated["unfinished_reason"] is not None
        or not metrics["complete"]
        or metrics["required_steps"] != 600
        or metrics["invalid_events"]
        or metrics["unresolved_events"]
        or repeated["sample_rate_hz"] != 300
        or baseline["sample_rate_hz"] != 300
        or repeated["iterations"] != baseline["iterations"]
        or repeated["input_identity"] != baseline["input_identity"]
    ):
        return {"status": "inputs_not_ready", "reason": "repeat_input_protocol_or_state_invalid"}
    return compare_repeat_metrics(
        baseline["metrics"]["windows"]["settling_gate"],
        metrics["windows"]["settling_gate"],
        material_budget_fraction=material_budget_fraction,
    )


def _measure_physics(scene: ReferenceScene, record: dict, budget: PreparationBudget) -> dict:
    _check_work_budget(budget)
    if not scene.initial_pins_verified or scene.source_observation is None or scene.source_masses_kg is None:
        return {"status": "unresolved", "reasons": ["frozen_source_state_or_pin_identity_unverified"]}
    result = physical_geometry(
        scene.source_observation,
        scene.interfaces,
        {key: scene.source_masses_kg[key] for key in scene.free_body_ids},
        support_policy=scene.support_policy,
        initial_clearance_tolerance_m=record["initial_clearance_tolerance_m"],
        force_tolerance_n=record["force_tolerance_n"],
        torque_tolerance_nm=record["torque_tolerance_nm"],
        optimizer_feasibility_tolerance=record["optimizer_feasibility_tolerance"],
        time_limit_s=budget.remaining_s() - 20.0,
    )
    result["pin_masks"] = "matched_frozen_initial_state_hashes"
    result["source_mass_kg"] = {
        key: float(np.sum(scene.source_masses_kg[key], dtype=np.float64)) for key in scene.free_body_ids
    }
    _check_work_budget(budget)
    return result


def prepare_frozen_physical_geometry(
    *,
    bundle: Path,
    docs: Path,
    repo: Path,
    scene_id: str,
    qualification_record: Path,
    budget: PreparationBudget,
    output_dir: Path,
) -> dict:
    """Check source physics on CPU without a Newton mapping or any rollout.

    The original preparation deadline applies. The reviewed record is required
    because contact-recognition and equilibrium residual tolerances are new
    numerical semantics. This function never submits a job.
    """
    _check_work_budget(budget)
    if not Path(output_dir).resolve().is_relative_to((Path(repo) / "generated").resolve()):
        raise ValueError("physical geometry output must be inside ignored generated storage")
    review_sha256 = file_sha256(qualification_record)
    record = _qualification_record(qualification_record)
    source_before = source_identity(Path(repo), _reference_source_paths(Path(repo)))
    policy_before = _scorer_policy_identity(Path(repo), Path(docs))
    scene = load_frozen_reference_scene(bundle=bundle, docs=docs, repo=repo, scene_id=scene_id)
    result = {
        "scene_id": scene_id,
        "status": "measured",
        "complete": True,
        "physical_feasibility": _measure_physics(scene, record, budget),
        "input_identity": scene.input_identity,
        "review_record_sha256": review_sha256,
        "scorer_policy_source": policy_before,
        "source": source_before,
    }
    _verify_sources(Path(bundle), Path(repo))
    if (
        source_identity(Path(repo), _reference_source_paths(Path(repo))) != source_before
        or _scorer_policy_identity(Path(repo), Path(docs)) != policy_before
        or file_sha256(qualification_record) != review_sha256
    ):
        raise ValueError("physical geometry source or reviewed policy changed during measurement")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    if any(Path(output_dir).iterdir()):
        raise ValueError("physical geometry output directory must be fresh")
    _save_source_geometry(Path(output_dir), scene)
    return _finalize_result(Path(output_dir) / "physical_geometry.json", result, budget)


def prepare_frozen_scene_reference(
    *,
    bundle: Path,
    docs: Path,
    repo: Path,
    scene_id: str,
    mapping_record: Path,
    budget: PreparationBudget,
    device: str,
    output_dir: Path,
    qualification_record: Path | None = None,
) -> dict:
    """Run the four full refinements only from an explicit reviewed mapping.

    The record is JSON with a ``mapping_by_scene`` object. Each scene entry
    contains every ReferenceContactMapping field, including its approval record.
    Outputs must stay below the repository's ignored generated directory.
    All four refinements share the caller's original allocation deadline.
    There are no retries, replacements, calibration runs, or extra baselines.
    """
    bundle, docs, repo, output_dir = Path(bundle), Path(docs), Path(repo), Path(output_dir)
    scene_started = time.monotonic()
    _check_work_budget(budget)
    if not output_dir.resolve().is_relative_to((repo / "generated").resolve()):
        raise ValueError("reference output must be inside ignored generated storage")
    mapping_record_relative = Path(mapping_record).resolve().relative_to(repo.resolve()).as_posix()
    qualification_record_relative = (
        None
        if qualification_record is None
        else Path(qualification_record).resolve().relative_to(repo.resolve()).as_posix()
    )
    mapping_file_sha256 = file_sha256(mapping_record)
    record = json.loads(Path(mapping_record).read_text())
    raw_mapping = record["mapping_by_scene"][scene_id]
    mapping = ReferenceContactMapping(**{**raw_mapping, "unresolved": tuple(raw_mapping["unresolved"])})
    if not mapping.review_record or mapping.unresolved:
        raise ValueError("inputs_not_ready: explicit mapping approval is missing or unresolved")
    identity = source_identity(repo, _reference_source_paths(repo))
    scorer_identity = source_identity(repo, list(_SCORER_SOURCE_PATHS))
    solver_identity = source_identity(repo, sorted(set(_reference_source_paths(repo)) - set(_SCORER_SOURCE_PATHS)))
    scorer_policy_source = _scorer_policy_identity(repo, docs)
    scene = load_frozen_reference_scene(bundle=bundle, docs=docs, repo=repo, scene_id=scene_id)
    qualification_sha256 = None if qualification_record is None else file_sha256(qualification_record)
    qualification_policy = None if qualification_record is None else _qualification_record(qualification_record)
    geometry = None if qualification_policy is None else _measure_physics(scene, qualification_policy, budget)
    import warp as wp

    warp_identity = {
        "version": wp.__version__,
        "closest_point_header_sha256": file_sha256(Path(wp.__file__).parent / "native/intersect.h"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("reference scene output must be fresh")
    _write_json(
        output_dir / "inputs.json",
        {
            "scene": scene_id,
            "inputs": scene.input_identity,
            "source": identity,
            "scorer_source": scorer_identity,
            "solver_source": solver_identity,
            "scorer_policy_source": scorer_policy_source,
            "mapping": dataclasses.asdict(mapping),
            "mapping_sha256": mapping.identity(),
            "mapping_record_sha256": mapping_file_sha256,
            "qualification_record_sha256": qualification_sha256,
            "qualification_policy": qualification_policy,
            "physical_feasibility": geometry,
            "warp": warp_identity,
            "device": device,
            "gravity_m_s2": list(scene.gravity_m_s2),
            "ground_height_m": scene.ground_height_m,
            "source_bodies": [
                {
                    "body_id": body.body_id,
                    "vertex_count": len(body.positions_m),
                    "cell_count": len(body.cells),
                    "pin_ids": np.flatnonzero(body.pinned).tolist(),
                    "young_pa": body.young_pa,
                    "poisson": body.poisson,
                    "density_kg_m3": body.density_kg_m3,
                    "damping_pa_s": body.damping_pa_s,
                }
                for body in scene.bodies
            ],
            "allocation_start_monotonic_s": budget.started_monotonic_s,
            "allocation_limit_s": 3540,
            "final_output_reserve_s": 20,
        },
    )
    np.save(output_dir / "source_positions_m.npy", np.concatenate([body.positions_m for body in scene.bodies]))
    np.save(output_dir / "source_velocities_m_s.npy", np.concatenate([body.velocities_m_s for body in scene.bodies]))
    _save_source_geometry(output_dir, scene)
    runs, unfinished = [], None
    for iterations, rate in _REFINEMENTS:
        try:
            _check_work_budget(budget)
            refinement_started = time.monotonic()
            _verify_sources(bundle, repo)
            if source_identity(repo, _reference_source_paths(repo)) != identity:
                raise ValueError("reference or scorer source changed during preparation")
            session = build_reference(
                scene.bodies,
                mapping,
                gravity_m_s2=scene.gravity_m_s2,
                ground_height_m=scene.ground_height_m,
                iterations=iterations,
                budget=budget,
                device=device,
            )
            build_seconds = time.monotonic() - refinement_started
            result = sample_reference_run(
                scene,
                session,
                iterations=iterations,
                sample_rate_hz=rate,
                mode=RestMode.FULL,
                budget=budget,
                output_dir=output_dir / f"iterations_{iterations}_hz_{rate}",
            )
            runs.append(result)
            result["build_seconds"] = build_seconds
            result["refinement_wall_seconds"] = time.monotonic() - refinement_started
            result["output_directory"] = f"iterations_{iterations}_hz_{rate}"
            _write_json(output_dir / f"iterations_{iterations}_hz_{rate}" / "summary.json", result)
            del session
            _verify_sources(bundle, repo)
            if (
                source_identity(repo, _reference_source_paths(repo)) != identity
                or file_sha256(mapping_record) != mapping_file_sha256
            ):
                raise ValueError("reference source or mapping record changed during preparation")
            if (
                file_sha256(Path(wp.__file__).parent / "native/intersect.h")
                != warp_identity["closest_point_header_sha256"]
            ):
                raise ValueError("Warp closest-point implementation changed during preparation")
            if result["unfinished_reason"] is not None:
                unfinished = result["unfinished_reason"]
                break
        except (TimeoutError, ValueError, RuntimeError) as exc:
            unfinished = str(exc)
            break
    if budget.remaining_s() <= 0.0:
        unfinished = "inputs_not_ready: allocation_deadline_exceeded_during_verification"
    certificate = _certificate(runs, mapping_reviewed=True)
    if unfinished is not None:
        certificate["status"] = "inputs_not_ready"
    repeat = None
    if scene_id in {"G01", "O04"} and qualification_policy is not None and certificate["status"] == "qualified":
        try:
            _check_work_budget(budget)
            iterations = certificate["selected_iterations"]
            session = build_reference(
                scene.bodies,
                mapping,
                gravity_m_s2=scene.gravity_m_s2,
                ground_height_m=scene.ground_height_m,
                iterations=iterations,
                budget=budget,
                device=device,
            )
            repeated = sample_reference_run(
                scene,
                session,
                iterations=iterations,
                sample_rate_hz=300,
                mode=RestMode.QUICK,
                budget=budget,
                output_dir=output_dir / "repeat_prefix",
            )
            del session
            repeated["output_directory"] = "repeat_prefix"
            _write_json(output_dir / "repeat_prefix" / "summary.json", repeated)
            baseline = next(run for run in runs if run["iterations"] == iterations and run["sample_rate_hz"] == 300)
            repeat = _compare_repeated_run(
                baseline,
                repeated,
                material_budget_fraction=qualification_policy["material_budget_fraction"],
            )
            repeat["trace"] = repeated
            if repeated["unfinished_reason"] is not None:
                repeat["status"] = "inputs_not_ready"
                unfinished = repeated["unfinished_reason"]
        except (TimeoutError, ValueError, RuntimeError) as exc:
            unfinished = str(exc)
    try:
        budget.check()
        _verify_sources(bundle, repo)
        if (
            source_identity(repo, _reference_source_paths(repo)) != identity
            or file_sha256(mapping_record) != mapping_file_sha256
        ):
            raise ValueError("reference source or mapping record changed before final output")
        if _scorer_policy_identity(repo, docs) != scorer_policy_source:
            raise ValueError("full scorer policy identity changed before final output")
        if qualification_record is not None and file_sha256(qualification_record) != qualification_sha256:
            raise ValueError("qualification record changed before final output")
        if file_sha256(Path(wp.__file__).parent / "native/intersect.h") != warp_identity["closest_point_header_sha256"]:
            raise ValueError("Warp closest-point implementation changed before final output")
    except (TimeoutError, ValueError, RuntimeError) as exc:
        unfinished = str(exc)
    qualification = _qualification_gates(scene_id, certificate, geometry=geometry, repeat=repeat, mapping_reviewed=True)
    evidence = []
    try:
        evidence = _evidence_files(output_dir, budget)
    except TimeoutError as exc:
        unfinished = str(exc)
    if unfinished is not None:
        qualification["status"] = "inputs_not_ready"
    result = {
        "scene_id": scene_id,
        "status": qualification["status"],
        "complete": len(runs) == len(_REFINEMENTS)
        and all(run["metrics"]["complete"] for run in runs)
        and unfinished is None,
        "certificate": certificate,
        "qualification": qualification,
        "physical_feasibility": geometry,
        "repeat_check": repeat,
        "runs": runs,
        "evidence_files": evidence,
        "unfinished_reason": unfinished,
        "unrun_refinements": [list(item) for item in _REFINEMENTS[len(runs) :]],
        "reference_identity": {
            "input": scene.input_identity,
            "source": identity,
            "scorer_source": scorer_identity,
            "solver_source": solver_identity,
            "scorer_policy_source": scorer_policy_source,
            "mapping_sha256": mapping.identity(),
            "mapping_record": {"path": mapping_record_relative, "sha256": mapping_file_sha256},
            "qualification_record": None
            if qualification_record is None
            else {
                "path": qualification_record_relative,
                "sha256": qualification_sha256,
            },
            "warp": warp_identity,
        },
        "scene_wall_seconds": time.monotonic() - scene_started,
        "allocation_elapsed_seconds": time.monotonic() - budget.started_monotonic_s,
        "remaining_allocation_seconds": budget.remaining_s(),
    }
    return _finalize_result(output_dir / "reference.json", result, budget)
