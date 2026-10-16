# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bind a complete reference certificate to its source and saved evidence.

Physical feasibility, Newton convergence, and NIO performance remain distinct.
This module assembles existing evidence. It runs no simulation or job.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .rest_contact_inputs import MANIFEST_SHA256, SCENE_IDS, source_identity, verify_inventory, verify_origins
from .rest_contact_scene import APPROVED_PATCH_SHA256
from .schema import file_sha256

_BUNDLE = "generated/rest_contact_benchmark_v1_freeze_20261016"
_REFINEMENTS = ((50, 300), (100, 300), (200, 300), (200, 600))


def _inside(root: Path, name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("evidence paths must be relative and contained")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("evidence path leaves its root")
    return resolved


def _identity(repo, value):
    if not isinstance(value, dict) or source_identity(repo, list(value.get("files", {}))) != value:
        raise ValueError("source identity changed or is missing")


def _review_record(repo, value):
    if not isinstance(value, dict) or file_sha256(_inside(repo, value["path"])) != value["sha256"]:
        raise ValueError("review record changed or is missing")


def _reference_sources(repo):
    from .rest_contact_reference_run import _SCORER_SOURCE_PATHS, _reference_source_paths

    return {
        "source": source_identity(repo, _reference_source_paths(repo)),
        "scorer_source": source_identity(repo, list(_SCORER_SOURCE_PATHS)),
        "solver_source": source_identity(repo, sorted(set(_reference_source_paths(repo)) - set(_SCORER_SOURCE_PATHS))),
    }


def _validate_run(run, *, expected, rate, mode, input_identity):
    bodies = [str(body) for body in expected["free_body_ids"]]
    interfaces = [f"{edge['body']}/{edge['support']}" for edge in expected["expected_supports"]]
    relative = [
        f"{edge['body']}/{edge['support']}" for edge in expected["expected_supports"] if edge["support"] != "ground"
    ]
    travel_ids = {f"world:{body}" for body in bodies} | {f"relative:{edge}" for edge in relative}
    steps = (2 if mode == "quick" else 12) * rate
    metrics, trace = run["metrics"], run["trace"]
    if (
        run.get("scene_id") != expected["id"]
        or run.get("input_identity") != input_identity
        or run.get("unfinished_reason")
        or run.get("initial_invalid_reasons")
        or run.get("complete") is not True
        or run.get("status") != "measured"
        or run.get("sample_rate_hz") != rate
        or run.get("dt_s") != 1 / rate
        or metrics.get("complete") is not True
        or metrics.get("completed_steps") != steps
        or metrics.get("required_steps") != steps
        or metrics.get("sample_rate_hz") != rate
        or metrics.get("protocol_kind") != "reference"
        or metrics.get("mode") != mode
        or metrics.get("invalid_events")
        or metrics.get("unresolved_events")
        or metrics.get("body_ids") != bodies
        or metrics.get("interface_ids") != interfaces
        or metrics.get("relative_interface_ids") != relative
        or trace.get("committed_states") != steps + 1
        or trace.get("allocated_states") != steps + 1
    ):
        raise ValueError("reference metric coverage or validity is incomplete")
    windows = {"settling_gate"} if mode == "quick" else {"settling_gate", "rest"}
    if set(metrics.get("windows", {})) != windows:
        raise ValueError("reference metric windows differ from the frozen protocol")
    for window in metrics["windows"].values():
        travel, loss = window.get("travel_m", {}), window.get("support_loss_s", {})
        if (
            window.get("complete") is not True
            or set(travel) != travel_ids
            or set(loss) != set(interfaces)
            or any(
                value is None or not math.isfinite(value) or value < 0 for value in (*travel.values(), *loss.values())
            )
        ):
            raise ValueError("reference window metric coverage or validity is incomplete")


def validate_scene_reference(repo: Path, path: Path, expected: dict, scorer_source: dict) -> dict:
    """Require complete native traces, exact cohorts, gates, and current code."""
    repo, path = Path(repo), Path(path)
    result = json.loads(path.read_text())
    scene_id = expected["id"]
    if (
        result.get("scene_id") != scene_id
        or result.get("status") != "qualified"
        or result.get("complete") is not True
        or result.get("unfinished_reason")
    ):
        raise ValueError("reference scene is incomplete or unqualified")
    identity = result["reference_identity"]
    if identity["input"]["manifest_sha256"] != MANIFEST_SHA256:
        raise ValueError("reference uses another frozen manifest")
    if identity["input"].get("approved_patch_sha256") != APPROVED_PATCH_SHA256:
        raise ValueError("reference uses another support patch policy")
    if identity["input"].get("scene_sha256") != file_sha256(repo / _BUNDLE / "scenes" / f"{scene_id}.json"):
        raise ValueError("reference initial scene identity differs")
    for name, current in _reference_sources(repo).items():
        if identity.get(name) != current:
            raise ValueError("complete reference source identity changed or is missing")
    import warp as wp

    installed_warp = {
        "version": wp.__version__,
        "closest_point_header_sha256": file_sha256(Path(wp.__file__).parent / "native/intersect.h"),
    }
    if identity.get("warp") != installed_warp:
        raise ValueError("installed Warp version or native header differs")
    if identity.get("scorer_policy_source") != scorer_source:
        raise ValueError("reference scorer policy differs from the reviewed full identity")
    _review_record(repo, identity.get("mapping_record"))
    _review_record(repo, identity.get("qualification_record"))
    gates = result["qualification"]
    if any(gates.get(name) != "qualified" for name in ("physical_feasibility", "numerical_convergence", "mapping")):
        raise ValueError("reference qualification gate is unresolved")
    if result.get("physical_feasibility", {}).get("status") != "feasible":
        raise ValueError("physical feasibility is unproved")
    repeat = gates["repeat_check"]
    if scene_id in ("G01", "O04"):
        if repeat.get("status") != "passed" or repeat.get("prefix_steps") != 600:
            raise ValueError("required repeat is missing")
        repeated = result.get("repeat_check", {}).get("trace", {})
        if (
            repeated.get("unfinished_reason")
            or repeated.get("sample_rate_hz") != 300
            or repeated.get("metrics", {}).get("completed_steps") != 600
            or repeated.get("metrics", {}).get("status") != "quick_pass"
        ):
            raise ValueError("repeat evidence is incomplete")
    elif repeat.get("status") != "not_required_for_this_scene":
        raise ValueError("unexpected reference repeat")
    runs = result["runs"]
    if tuple((run["iterations"], run["sample_rate_hz"]) for run in runs) != _REFINEMENTS:
        raise ValueError("reference refinement coverage differs from the frozen protocol")
    required_files = {
        "inputs.json",
        "source_positions_m.npy",
        "source_velocities_m_s.npy",
        "source_contact_geometry.npz",
        "source_hex_masses_kg.npz",
    }
    for run in runs:
        rate, trace = run["sample_rate_hz"], run["trace"]
        _validate_run(run, expected=expected, rate=rate, mode="full", input_identity=identity["input"])
        directory = f"iterations_{run['iterations']}_hz_{rate}"
        required_files.update(f"{directory}/{trace[key]}" for key in ("positions", "velocities", "contacts"))
        required_files.add(f"{directory}/summary.json")
    if scene_id in ("G01", "O04"):
        trace = result["repeat_check"]["trace"]["trace"]
        required_files.update(f"repeat_prefix/{trace[key]}" for key in ("positions", "velocities", "contacts"))
        required_files.add("repeat_prefix/summary.json")
    records = result.get("evidence_files", [])
    evidence = {record["path"]: record for record in records}
    if len(evidence) != len(records):
        raise ValueError("duplicate reference evidence path")
    if not required_files <= set(evidence):
        raise ValueError("reference trace evidence is missing")
    for name, record in evidence.items():
        evidence_path = _inside(path.parent, name)
        if evidence_path.stat().st_size != record["bytes"] or file_sha256(evidence_path) != record["sha256"]:
            raise ValueError(f"reference evidence changed: {name}")
    from .rest_contact_reference_run import _certificate, _compare_repeated_run, _qualification_record

    computed = _certificate(runs, mapping_reviewed=True)
    if computed["status"] != "qualified" or computed != result["certificate"]:
        raise ValueError("reference convergence certificate differs from its measurements")
    saved_inputs = json.loads((path.parent / "inputs.json").read_text())
    expected_inputs = {
        "scene": scene_id,
        "inputs": identity["input"],
        **{
            name: identity[name]
            for name in ("source", "solver_source", "scorer_source", "scorer_policy_source", "warp", "mapping_sha256")
        },
        "mapping_record_sha256": identity["mapping_record"]["sha256"],
        "qualification_record_sha256": identity["qualification_record"]["sha256"],
        "physical_feasibility": result["physical_feasibility"],
    }
    if any(saved_inputs.get(name) != value for name, value in expected_inputs.items()):
        raise ValueError("saved inputs differ from the reference identities")
    mapping_record = json.loads(_inside(repo, identity["mapping_record"]["path"]).read_text())
    qualification_record = _qualification_record(_inside(repo, identity["qualification_record"]["path"]))
    if saved_inputs.get("mapping") != mapping_record["mapping_by_scene"][scene_id]:
        raise ValueError("saved mapping differs from its reviewed record")
    if saved_inputs.get("qualification_policy") != qualification_record:
        raise ValueError("saved qualification choices differ from their reviewed record")
    for run in runs:
        summary_path = path.parent / f"iterations_{run['iterations']}_hz_{run['sample_rate_hz']}" / "summary.json"
        if json.loads(summary_path.read_text()) != run:
            raise ValueError("saved refinement summary differs from the embedded result")
    if scene_id in ("G01", "O04"):
        repeated = result["repeat_check"]["trace"]
        _validate_run(repeated, expected=expected, rate=300, mode="quick", input_identity=identity["input"])
        if repeated["iterations"] != computed["selected_iterations"]:
            raise ValueError("repeat did not use the selected reference setting")
        if json.loads((path.parent / "repeat_prefix/summary.json").read_text()) != repeated:
            raise ValueError("saved repeat summary differs from the embedded result")
        policy = _qualification_record(_inside(repo, identity["qualification_record"]["path"]))
        baseline = next(
            run for run in runs if run["iterations"] == computed["selected_iterations"] and run["sample_rate_hz"] == 300
        )
        check = _compare_repeated_run(baseline, repeated, material_budget_fraction=policy["material_budget_fraction"])
        if (
            check["status"] != "passed"
            or any(result["repeat_check"].get(key) != value for key, value in check.items())
            or repeat.get("material_budget_fraction") != policy["material_budget_fraction"]
        ):
            raise ValueError("repeat measurements differ from the reviewed qualification")
    return result


def _context(repo):
    bundle = repo / _BUNDLE
    errors = verify_inventory(bundle, expected_manifest_sha256=MANIFEST_SHA256)
    if errors:
        raise ValueError(f"frozen reference inputs changed: {errors}")
    errors = verify_origins(repo, json.loads((bundle / "origin_files.json").read_text()))
    if errors:
        raise ValueError(f"frozen reference constructors changed: {errors}")
    protocol = json.loads((bundle / "protocol.json").read_text())
    scorer = json.loads((repo / "experiments/lido/docs/rest_contact_scorer_identity_v1.json").read_text())["source"]
    _identity(repo, scorer)
    return {scene["id"]: scene for scene in protocol["scenes"]}, scorer


def assemble_reference_certificate(*, repo: Path, scene_paths: dict[str, Path], output_path: Path) -> dict:
    """Assemble all twelve results. Keep every failure and never fill a gap."""
    repo, output_path = Path(repo), Path(output_path)
    scenes, errors = {}, []
    expected, scorer = _context(repo)
    if set(scene_paths) != set(SCENE_IDS):
        errors.append("reference_scene_coverage_mismatch")
    for scene_id in SCENE_IDS:
        try:
            path = Path(scene_paths[scene_id]).resolve()
            relative_path = path.relative_to(repo.resolve()).as_posix()
            result = validate_scene_reference(repo, path, expected[scene_id], scorer)
            scenes[scene_id] = {
                "status": "qualified",
                "complete": True,
                "evidence": {"path": relative_path, "sha256": file_sha256(path)},
                "reference_identity": result["reference_identity"],
            }
        except (OSError, ValueError, KeyError, TypeError) as exc:
            scenes[scene_id] = {"status": "inputs_not_ready", "complete": False, "reason": str(exc)}
            errors.append(f"unqualified_reference:{scene_id}")
    status = "qualified" if not errors else "inputs_not_ready"
    certificate = {
        "format": "nio-rest-contact-reference-certificate-v1",
        "status": status,
        "manifest_sha256": MANIFEST_SHA256,
        "scorer_sha256": scorer["sha256"],
        "scene_ids": list(SCENE_IDS),
        "scenes": scenes,
        "gates": dict.fromkeys(("geometry", "convergence", "repeat_check", "mapping"), status),
        "unresolved": errors,
        "meaning": "Physical feasibility and Newton comparison qualification are distinct. Neither excuses NIO failure.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(certificate, indent=2, allow_nan=False) + "\n")
    return certificate


def validate_reference_certificate(certificate: dict, *, repo: Path) -> None:
    """Recheck cached evidence and identities before any learned comparison."""
    repo = Path(repo)
    expected, scorer = _context(repo)
    if (
        certificate.get("format") != "nio-rest-contact-reference-certificate-v1"
        or certificate.get("status") != "qualified"
        or certificate.get("manifest_sha256") != MANIFEST_SHA256
        or certificate.get("scorer_sha256") != scorer["sha256"]
        or certificate.get("scene_ids") != list(SCENE_IDS)
        or set(certificate.get("scenes", {})) != set(SCENE_IDS)
        or any(
            certificate.get("gates", {}).get(name) != "qualified"
            for name in ("geometry", "convergence", "repeat_check", "mapping")
        )
    ):
        raise ValueError("inputs_not_ready: reference suite certificate is incomplete or stale")
    for scene_id, scene in certificate["scenes"].items():
        if scene.get("status") != "qualified" or scene.get("complete") is not True:
            raise ValueError("inputs_not_ready: unqualified reference scene")
        evidence = scene["evidence"]
        path = _inside(repo, evidence["path"])
        if file_sha256(path) != evidence["sha256"]:
            raise ValueError("inputs_not_ready: reference scene record changed")
        result = validate_scene_reference(repo, path, expected[scene_id], scorer)
        if result["reference_identity"] != scene["reference_identity"]:
            raise ValueError("inputs_not_ready: reference identity changed")
