# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run one frozen NIO scene after the separate reference gates pass.

This module submits no jobs. The caller supplies the original allocation
clock, including setup. An external supervisor must enforce the hard stop.
"""

from __future__ import annotations

import dataclasses
import gzip
import importlib.util
import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .. import hex as hx
from .. import physics
from ..rollout import load_network
from ..step import Step, translation_options
from .rest_contact_inputs import CHECKPOINT_SHA256, MANIFEST_SHA256, SCENE_IDS, source_identity, verify_frozen_inputs
from .rest_contact_metrics import RestMode
from .rest_contact_scene import FrozenNioSceneScorer
from .schema import _encode, file_sha256
from .states import driver_info


@dataclass(frozen=True)
class RunBudget:
    """Use one allocation clock for setup, all scene shards, and final output."""

    started_monotonic_s: float
    """Original allocation start on this node, before environment setup [s]."""
    limit_s: int
    """Exactly 1,200 seconds for quick or 3,540 seconds for full/preparation."""

    def __post_init__(self):
        if not math.isfinite(self.started_monotonic_s) or self.limit_s not in (1200, 3540):
            raise ValueError("invalid allocation start or frozen deadline")

    def remaining_s(self):
        """Return time left without extending the allocation."""
        elapsed = time.monotonic() - self.started_monotonic_s
        if elapsed < 0:
            raise ValueError("allocation clock starts in the future")
        return max(0.0, self.limit_s - elapsed)

    def check(self):
        """Reserve the final 20 seconds for output within the original limit."""
        if self.remaining_s() <= 20:
            raise TimeoutError("allocation_deadline_or_final_output_reserve")


def variant_options(variant: str) -> dict:
    """Keep model architecture fixed and switch the two inference changes."""
    if variant not in ("B0", "C0", "S0", "CS"):
        raise ValueError(f"unknown frozen campaign variant: {variant}")
    return {
        "physical_translation_correction": variant in ("C0", "CS"),
        "bounded_proposal_check": variant in ("S0", "CS"),
    }


def _write_json(path, value):
    Path(path).write_text(json.dumps(_encode(value), indent=2, allow_nan=False) + "\n")


def _finalize(path, result, budget):
    """Include final output in the limit and never return an overdue pass."""
    _write_json(path, result)
    if budget.remaining_s() == 0:
        result["complete"] = False
        result["status"] = "inputs_not_ready"
        result["unfinished_reason"] = "allocation_deadline_exceeded_during_finalization"
        result["budget_exceeded"] = True
        _write_json(path, result)
    return result


def runtime_source_identity(repo: Path) -> dict:
    """Pin NIO runtime code and locked dependencies separately from the scorer."""
    repo = Path(repo)
    scorer = json.loads((repo / "experiments/lido/docs/rest_contact_scorer_identity_v1.json").read_text())["source"]
    paths = [
        str(path.relative_to(repo))
        for path in (repo / "experiments/lido").rglob("*.py")
        if "tests" not in path.parts and "docs" not in path.parts and str(path.relative_to(repo)) not in scorer["files"]
    ]
    paths += ["uv.lock", "pyproject.toml"]
    return source_identity(repo, paths)


def _committed_faults(batch) -> tuple[str, ...]:
    """Inspect each committed query, including transient repaired inversions."""
    x = batch.x.detach().double()
    if not bool(torch.isfinite(x).all()):
        return ("committed_query_nonfinite",)
    hc = hx.HexConstants.get(x.device, torch.float64)
    gauss = torch.linalg.det(hx.gauss_deformation(x[batch.cells], hc))
    center = torch.linalg.det(hx.center_deformation(hx.modes(x[batch.cells], hc)))
    reasons = []
    # Match the native subtraction that will produce the next velocity.
    # Finite positions alone do not guarantee a finite committed state.
    if not bool(torch.isfinite(batch.V).all() & torch.isfinite(batch.x - batch.X).all()):
        reasons.append("committed_query_nonfinite_velocity")
    if not bool(torch.isfinite(gauss).all() & torch.isfinite(center).all()):
        reasons.append("committed_query_nonfinite_deformation")
    if bool((gauss <= 0).any() | (center <= 0).any()):
        reasons.append("committed_query_inversion")
    return tuple(reasons)


def _query_records(step, out, query_index):
    diagnostics = _encode(step.last_diagnostics) if hasattr(step, "last_diagnostics") else {}
    faults, attempts = [], []
    if not bool(torch.isfinite(out.E_after).all()):
        faults.append("rejected_nonfinite_query")
    search = diagnostics.get("proposal_check")
    if search:
        if not search["accepted"]:
            faults.append(search["failure_reason"] or "proposal_search_nonconverged")
        for trial in search.get("trials", []):
            reasons = trial.get("reasons", [])
            if reasons:
                attempts.append({**trial, "query": query_index})
            if any("nonfinite" in reason for reason in reasons):
                faults.append("rejected_nonfinite_query")
    return diagnostics, faults, attempts


@torch.no_grad()
def run_committed_trace(step, batch, bound, *, budget: RunBudget, output_dir: Path) -> dict:
    """Use tier_rollout's query/advance order and sample every physical commit.

    The fixed scorer chooses 600 or 3,600 steps. Development tests can supply
    a small independent sampler. No rest mask, smoothing, reset, or scene
    replacement occurs. Traces retain an explicit valid row count on failure.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("run output must be a fresh directory")
    required = bound.scorer.required_steps
    h = float(batch.material.si[0]["h"])
    dt = float(batch.material.si[0]["dt"])
    position = np.lib.format.open_memmap(
        output_dir / "positions_m.npy", mode="w+", dtype=np.float64, shape=(required + 1, *batch.X.shape)
    )
    velocity = np.lib.format.open_memmap(
        output_dir / "velocities_m_s.npy", mode="w+", dtype=np.float64, shape=(required + 1, *batch.X.shape)
    )
    position[0] = batch.X.double().cpu().numpy() * h
    velocity[0] = batch.V.double().cpu().numpy() * (h / dt)
    completed = queries = 0
    unfinished = None
    all_query_faults, all_query_attempts = [], []
    started = time.monotonic()
    query_seconds = scoring_seconds = advance_seconds = 0.0
    with (
        gzip.open(output_dir / "queries.jsonl.gz", "wt", encoding="utf-8") as log,
        gzip.open(output_dir / "committed_metrics.jsonl.gz", "wt", encoding="utf-8") as metrics_log,
    ):
        try:
            budget.check()
            step.prepare(batch, batch.active, None)
            for physical_step in range(1, required + 1):
                faults, attempts = [], []
                for query_index in range(1, 9):
                    budget.check()
                    tick = time.monotonic()
                    out = step.query(batch)
                    step.commit(batch, out)
                    diagnostics, query_faults, query_attempts = _query_records(step, out, query_index)
                    query_faults.extend(_committed_faults(batch))
                    query_seconds += time.monotonic() - tick
                    faults.extend(query_faults)
                    attempts.extend(query_attempts)
                    all_query_faults.extend(
                        {"physical_step": physical_step, "query": query_index, "reason": reason}
                        for reason in query_faults
                    )
                    all_query_attempts.extend({**record, "physical_step": physical_step} for record in query_attempts)
                    log.write(
                        json.dumps(
                            {
                                "physical_step": physical_step,
                                "query": query_index,
                                "faults": query_faults,
                                "diagnostics": diagnostics,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    queries += 1
                # Query eight has committed a physical state. Record it even
                # when that query consumed the final available time.
                tick = time.monotonic()
                sample = bound.sample_committed(
                    batch,
                    physical_step,
                    query_count=8,
                    fatal_query_reasons=tuple(dict.fromkeys(faults)),
                    attempted_invalid_records=tuple(attempts),
                )
                metrics_log.write(json.dumps(_encode(sample), allow_nan=False) + "\n")
                position[physical_step] = batch.x.double().cpu().numpy() * h
                velocity[physical_step] = (batch.x - batch.X).double().cpu().numpy() * (h / dt)
                completed = physical_step
                scoring_seconds += time.monotonic() - tick
                if physical_step < required:
                    budget.check()
                    tick = time.monotonic()
                    prescribed, prescribed_velocity = batch.advance_prescribed(batch.active)
                    step.advance(
                        batch, batch.active, None, prescribed=prescribed, prescribed_velocity=prescribed_velocity
                    )
                    advance_seconds += time.monotonic() - tick
        except (TimeoutError, RuntimeError, ValueError, FloatingPointError) as exc:
            unfinished = f"{type(exc).__name__}:{exc}"
    position.flush()
    velocity.flush()
    result = bound.summarize()
    if budget.remaining_s() == 0:
        unfinished = "allocation_deadline_exceeded_during_output"
    result.update(
        {
            "complete": bool(result["complete"] and unfinished is None),
            "completed_physical_steps": completed,
            "completed_queries": queries,
            "unfinished_reason": unfinished,
            "query_faults": all_query_faults,
            "query_attempt_records": all_query_attempts,
            "wall_seconds": time.monotonic() - started,
            "cost_seconds": {
                "queries_and_validity": query_seconds,
                "scoring_and_trace": scoring_seconds,
                "advance": advance_seconds,
            },
            "trace": {
                "positions": "positions_m.npy",
                "velocities": "velocities_m_s.npy",
                "queries": "queries.jsonl.gz",
                "committed_metrics": "committed_metrics.jsonl.gz",
                "committed_states": completed + 1,
                "allocated_states": required + 1,
                "body_offsets": [int(value) for value in batch.corner_off],
            },
        }
    )
    if unfinished is not None:
        result["status"] = "inputs_not_ready"
    return _finalize(output_dir / "summary.json", result, budget)


def require_reference(certificate: dict, *, scene_id: str, scorer_sha256: str) -> None:
    """Reject absent or stale qualification before loading a network."""
    if (
        certificate.get("status") != "qualified"
        or certificate.get("manifest_sha256") != MANIFEST_SHA256
        or certificate.get("scorer_sha256") != scorer_sha256
        or tuple(certificate.get("scene_ids", ())) != SCENE_IDS
    ):
        raise ValueError("inputs_not_ready: missing or stale complete reference certificate")
    for name in ("geometry", "convergence", "repeat_check", "mapping"):
        if certificate.get("gates", {}).get(name) != "qualified":
            raise ValueError(f"inputs_not_ready: reference gate {name}")
    scenes = certificate.get("scenes", {})
    if set(scenes) != set(SCENE_IDS) or scene_id not in scenes:
        raise ValueError("inputs_not_ready: reference scene entries differ from the fixed cohort")
    if any(value.get("status") != "qualified" or value.get("complete") is not True for value in scenes.values()):
        raise ValueError("inputs_not_ready: incomplete or unqualified reference scene")


def run_frozen_scene(
    *,
    repo: Path,
    bundle: Path,
    checkpoint: Path,
    certificate_path: Path,
    scene_id: str,
    variant: str,
    mode: RestMode,
    device: str,
    budget: RunBudget,
    output_dir: Path,
) -> dict:
    """Run exactly one verified scene with unchanged saved weights and history."""
    repo, bundle, checkpoint, output_dir = map(Path, (repo, bundle, checkpoint, output_dir))
    budget.check()
    if scene_id not in SCENE_IDS or not output_dir.resolve().is_relative_to((repo / "generated").resolve()):
        raise ValueError("unknown scene or output outside generated storage")
    if budget.limit_s != (1200 if mode is RestMode.QUICK else 3540):
        raise ValueError("allocation limit differs from the frozen mode")
    verified = verify_frozen_inputs(bundle, repo=repo, checkpoint=checkpoint)
    if verified["errors"]:
        raise ValueError(f"inputs_not_ready: {verified['errors']}")
    docs = repo / "experiments/lido/docs"
    scorer_record = json.loads((docs / "rest_contact_scorer_identity_v1.json").read_text())["source"]
    if source_identity(repo, list(scorer_record["files"])) != scorer_record:
        raise ValueError("inputs_not_ready: scorer source changed after review")
    certificate = json.loads(Path(certificate_path).read_text())
    require_reference(certificate, scene_id=scene_id, scorer_sha256=scorer_record["sha256"])
    from .rest_contact_certificate import validate_reference_certificate

    validate_reference_certificate(certificate, repo=repo)
    certificate_hash = file_sha256(certificate_path)
    solver_record = runtime_source_identity(repo)
    checkpoint_info = dataclasses.asdict(driver_info(str(checkpoint), device="cpu"))
    budget.check()
    with warnings.catch_warnings(record=True) as caught:
        net, cfg = load_network(str(checkpoint), device=device)
    if caught:
        raise ValueError(f"checkpoint load warnings: {[str(item.message) for item in caught]}")
    if cfg.translation_mode != "lognorm" or cfg.global_norm_source != "translation":
        raise ValueError("primary checkpoint architecture differs from the frozen campaign")
    options = translation_options(cfg)
    options.update(variant_options(variant))
    step = Step(net, **options)
    spec = importlib.util.spec_from_file_location("frozen_nio_run_factory", bundle / "scenes/scene_factory.py")
    factory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(factory)
    _, batch, _ = factory.build_preview_batch(bundle / "scenes" / f"{scene_id}.json", cfg, device)
    previous_deterministic = physics.DETERMINISTIC
    try:
        bound = FrozenNioSceneScorer(batch, bundle=bundle, docs=docs, scene_id=scene_id, mode=mode)
        physics.DETERMINISTIC = True
        result = run_committed_trace(step, batch, bound, budget=budget, output_dir=output_dir)
    finally:
        physics.DETERMINISTIC = previous_deterministic
        batch.release()
    after = verify_frozen_inputs(bundle, repo=repo, checkpoint=checkpoint)
    stale = source_identity(repo, list(scorer_record["files"])) != scorer_record
    stale |= file_sha256(certificate_path) != certificate_hash
    solver_changed = runtime_source_identity(repo) != solver_record
    result.update(
        {
            "variant": variant,
            "options": options,
            "checkpoint": checkpoint_info,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "scorer_sha256": scorer_record["sha256"],
            "solver_source": solver_record,
            "solver_source_changed": solver_changed,
            "reference_certificate_sha256": certificate_hash,
            "input_verification_after": after,
        }
    )
    if after["errors"] or stale or solver_changed:
        result["status"] = "inputs_not_ready"
        result["unresolved_prerequisites"] = ["inputs_or_solver_or_scorer_or_reference_changed_during_run"]
    elif result["complete"]:
        result["status"] = result["metrics_status"]
        result["unresolved_prerequisites"] = []
    return _finalize(output_dir / "summary.json", result, budget)
