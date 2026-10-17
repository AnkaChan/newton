# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent held-out physical rollouts. Experimental diagnostic, without a pass threshold.

The fixed CLI protocol uses four held-out source draws and 120 physical
steps with eight native queries per step. It compares the primary and final
candidate from the primary driver's exact saved step-one observations.
Balanced starts and undeformed settling starts are reported separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from . import contact, physics
from .bench.schema import _encode
from .bench.tier_states import load_checkpoint_network
from .equilibrium_finetune import PRIMARY_SHA256, proposal_diagnostics, sha256
from .equilibrium_trajectory_data import QUERY_FIELDS, _fixed_digest, _restore
from .units import force_scale


def select_initial_observations(source):
    """Keep one planned row per held-out draw, including absent observations."""
    plan = source.get("plan", source.get("manifest", {}).get("plan", {}))
    records = source.get("observations", [*source.get("heldout", []), *source.get("rejected", [])])
    selected = []
    for draw in plan["draws"]:
        if draw["split"] != "heldout":
            continue
        state_id = f"heldout:{draw['spec']['seed']}:primary:1"
        matches = [record for record in records if record["id"] == state_id and "physical_fields" in record]
        if len(matches) > 1:
            raise ValueError(f"duplicate initial observation: {state_id}")
        selected.append({"id": state_id, "spec": draw["spec"], "record": matches[0] if matches else None})
    return selected


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _initial_digest(batch):
    digest = hashlib.sha256(_fixed_digest(batch).encode())
    for name in (*QUERY_FIELDS, "E", "gX"):
        value = getattr(batch, name)
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _body_sum(batch, value):
    result = torch.zeros((batch.O, *value.shape[1:]), device=value.device, dtype=value.dtype)
    return result.index_add(0, batch.corner_obj, value)


def _center(batch, coordinates):
    mass = batch.mass.double()
    return _body_sum(batch, mass[:, None] * coordinates.double()) / _body_sum(batch, mass)[:, None]


@torch.no_grad()
def _physical_row(batch, step_index):
    gradient = physics.energy_and_grad(batch, batch.X)[1]
    gradient_n = gradient * force_scale(batch.material)[batch.corner_obj, None]
    _, _, _, gap, radius, _ = contact._geometry(batch, batch.X, batch.pairs)
    active = batch.pairs.valid & (gap < radius)
    objects = batch.sample_obj[batch.pairs.sample]
    active_count = torch.bincount(objects[active], minlength=batch.O)
    return {
        "step": step_index,
        "native_gradient_sample": "committed physical positions in the freshly prepared objective",
        "time_s_by_body": (batch.material.dt.double() * step_index).tolist(),
        "com_m": (_center(batch, batch.X) * batch.material.h.double()[:, None]).tolist(),
        "velocity_com_m_s": (
            _center(batch, batch.V) * (batch.material.h / batch.material.dt).double()[:, None]
        ).tolist(),
        "velocity_rms_m_s": (
            _body_sum(batch, batch.V.double().square().sum(-1)) / torch.bincount(batch.corner_obj, minlength=batch.O)
        )
        .sqrt()
        .mul((batch.material.h / batch.material.dt).double())
        .tolist(),
        "native_gradient_l2_n_by_body": _body_sum(batch, gradient_n.square().sum(-1)).sqrt().tolist(),
        "net_native_gradient_n_by_body": _body_sum(batch, gradient_n).tolist(),
        "active_contacts_by_body": active_count.tolist(),
        "finite": bool(torch.isfinite(batch.X).all() & torch.isfinite(batch.V).all() & torch.isfinite(gradient).all()),
    }


@torch.no_grad()
def run_rollout(step, record, *, steps=120, queries=8, device="cpu", emit=None):
    """Run all planned queries unless a nonfinite proposal or state occurs.

    The shorter options exist for CPU regression tests. The CLI fixes the
    physical protocol. Timing includes native query, commit, and advance;
    it excludes diagnostic reductions and file writes.
    """
    if steps < 1 or queries < 1:
        raise ValueError("positive physical-step and query counts are required")
    batch = _restore(record, step, device, torch.float32)
    result = None
    try:
        # Restore the actual observed query derivatives. A fresh check is
        # recorded separately, so it cannot change the first network input.
        batch.E = record["observed_native"]["energy"].to(device=device, dtype=torch.float32).clone()
        batch.gX = record["observed_native"]["gradient"].to(device=device, dtype=torch.float32).clone()
        fresh_energy, fresh_gradient = physics.energy_and_grad(batch, batch.x)
        result = {
            "id": record["id"],
            "start": record["spec"]["start"],
            "status": "complete",
            "planned_steps": steps,
            "planned_queries": steps * queries,
            "initial_sha256": _initial_digest(batch),
            "initial": _physical_row(batch, 0),
            "initial_energy_refresh_max_abs_difference": float((fresh_energy - batch.E).abs().max()),
            "initial_gradient_refresh_max_abs_difference": float((fresh_gradient - batch.gX).abs().max()),
            "queries": [],
            "steps": [],
            "solver_seconds": 0.0,
            "interpretation": (
                "balanced start; compare drift from the initial physical state"
                if record["spec"]["start"] == "balanced"
                else "undeformed start; settling motion is expected; no static-zero claim"
            ),
        }
        origin = torch.tensor(result["initial"]["com_m"], dtype=torch.float64)
        previous, path = origin.clone(), torch.zeros(batch.O, dtype=torch.float64)
        if emit is not None:
            emit({"kind": "initial", "row": result["initial"], "sha256": result["initial_sha256"]})
        if not result["initial"]["finite"]:
            result["status"] = "nonfinite_initial_state"
        for physical_step in range(1, steps + 1):
            if result["status"] != "complete":
                break
            step_seconds_before = result["solver_seconds"]
            for query in range(1, queries + 1):
                rejected = batch.rejected.clone()
                _sync(device)
                started = time.perf_counter()
                output = step.query(batch)
                _sync(device)
                result["solver_seconds"] += time.perf_counter() - started
                diagnostic = proposal_diagnostics(batch, output)
                _sync(device)
                started = time.perf_counter()
                step.commit(batch, output)
                _sync(device)
                result["solver_seconds"] += time.perf_counter() - started
                result["queries"].append(
                    {
                        "step": physical_step,
                        "query": query,
                        "proposal": diagnostic,
                        "committed_rejections_by_body": (batch.rejected - rejected).tolist(),
                    }
                )
                if emit is not None:
                    emit({"kind": "query", "row": result["queries"][-1]})
                if not diagnostic["finite"]:
                    result["status"] = "nonfinite_proposal"
                    break
            if result["status"] != "complete":
                break
            # Measure the final query residual before advance changes its objective.
            final_gradient = batch.gX.clone()
            _sync(device)
            started = time.perf_counter()
            positions, velocities = batch.advance_prescribed(batch.active)
            step.advance(batch, batch.active, prescribed=positions, prescribed_velocity=velocities)
            _sync(device)
            result["solver_seconds"] += time.perf_counter() - started
            row = _physical_row(batch, physical_step)
            row["solver_ms"] = 1000 * (result["solver_seconds"] - step_seconds_before)
            row["previous_objective_final_gradient_l2_n_by_body"] = (
                _body_sum(
                    batch, (final_gradient * force_scale(batch.material)[batch.corner_obj, None]).square().sum(-1)
                )
                .sqrt()
                .tolist()
            )
            center = torch.tensor(row["com_m"], dtype=torch.float64)
            path += (center - previous).norm(dim=-1)
            row["com_path_m_by_body"] = path.tolist()
            row["com_displacement_m_by_body"] = (center - origin).norm(dim=-1).tolist()
            previous = center
            result["steps"].append(row)
            if emit is not None:
                emit({"kind": "physical_step", "row": row})
            if not row["finite"]:
                result["status"] = "nonfinite_physical_state"
                break
        return _finish(result)
    except Exception as error:
        if result is None:
            raise
        result["status"] = "diagnostic_error"
        result["error"] = f"{type(error).__name__}: {error}"
        return _finish(result)
    finally:
        batch.release()


def _finish(result):
    result.update(
        completed_steps=len(result["steps"]),
        completed_queries=len(result["queries"]),
        missing_steps=result["planned_steps"] - len(result["steps"]),
        missing_queries=result["planned_queries"] - len(result["queries"]),
        runtime_ms_per_completed_step=(1000 * result["solver_seconds"] / len(result["steps"]))
        if result["steps"]
        else None,
    )
    return result


def _write(path, value):
    path.write_text(json.dumps(_encode(value), indent=2, allow_nan=False) + "\n")


def _sources():
    root = Path(__file__).parent
    return {
        str(path.relative_to(root)): sha256(path) for path in sorted(root.rglob("*.py")) if "tests" not in path.parts
    }


def _report(paired):
    lines = [
        "# Independent held-out closed-loop comparison",
        "",
        "Each model starts from the same primary-driver observation. The protocol is 120 physical steps and eight queries per step.",
        "Balanced starts measure drift. Undeformed starts need settling. This report has no pass threshold.",
        "Solver time includes query, commit, and advance. It includes first-call costs. GPU isolation is not certified by this report.",
        "",
        "| Draw | Start | Model | Status | Steps | COM path (mm) | Final displacement (mm) | Runtime (ms/step) |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for state_id, entry in paired.items():
        for label in ("primary", "candidate"):
            row = entry[label]
            final = row.get("last_step", {})
            path = max(final.get("com_path_m_by_body", [float("nan")])) * 1000
            displacement = max(final.get("com_displacement_m_by_body", [float("nan")])) * 1000
            runtime = row.get("runtime_ms_per_completed_step")
            timing = "missing" if runtime is None else f"{runtime:.6f}"
            lines.append(
                f"| {state_id} | {entry['start']} | {label} | {row['status']} | {row['completed_steps']}/120 | {path:.6f} | {displacement:.6f} | {timing} |"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--candidate-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    expected = {
        str(args.primary): PRIMARY_SHA256,
        str(args.candidate): args.candidate_sha256,
        str(args.observations): sha256(args.observations),
    }
    if any(sha256(Path(path)) != digest for path, digest in expected.items()):
        raise ValueError("checkpoint identity mismatch")
    source = torch.load(args.observations, map_location="cpu", weights_only=False)
    starts = select_initial_observations(source)
    if len(starts) != 4:
        raise ValueError("the fixed protocol needs exactly four planned held-out source draws")
    args.out.mkdir(parents=True, exist_ok=False)
    sources_before = _sources()
    _write(
        args.out / "plan.json",
        {
            "steps": 120,
            "queries_per_step": 8,
            "inputs": expected,
            "sources": sources_before,
            "starts": [{key: value for key, value in entry.items() if key != "record"} for entry in starts],
            "pass_threshold": None,
            "device": args.device,
            "cpu_threads": args.cpu_threads,
            "timing_scope": "query plus commit plus physical advance; synchronized; diagnostics excluded",
        },
    )
    paired = {entry["id"]: {"start": entry["spec"]["start"]} for entry in starts}
    for label, checkpoint in (("primary", args.primary), ("candidate", args.candidate)):
        net, cfg, step, _ = load_checkpoint_network(checkpoint, args.device)
        net.eval()
        physics.DETERMINISTIC = True
        physics.INVERSION_LAMBDA_FACTOR = cfg.inversion_lambda_factor
        for index, entry in enumerate(starts):
            if entry["record"] is None:
                result = {
                    "id": entry["id"],
                    "start": entry["spec"]["start"],
                    "status": "missing_initial_observation",
                    "planned_steps": 120,
                    "planned_queries": 960,
                    "completed_steps": 0,
                    "completed_queries": 0,
                    "missing_steps": 120,
                    "missing_queries": 960,
                }
            else:
                try:
                    with (args.out / f"{label}_{index}.jsonl").open("w", buffering=1) as log:

                        def emit(row):
                            log.write(json.dumps(_encode(row), allow_nan=False) + "\n")

                        result = run_rollout(step, entry["record"], device=args.device, emit=emit)
                except Exception as error:
                    result = {
                        "id": entry["id"],
                        "start": entry["spec"]["start"],
                        "status": "diagnostic_error",
                        "error": f"{type(error).__name__}: {error}",
                        "planned_steps": 120,
                        "planned_queries": 960,
                        "completed_steps": 0,
                        "completed_queries": 0,
                        "missing_steps": 120,
                        "missing_queries": 960,
                    }
            _write(args.out / f"{label}_{index}.json", result)
            paired[entry["id"]][label] = {
                key: value for key, value in result.items() if key not in ("queries", "steps")
            }
            if result.get("steps"):
                paired[entry["id"]][label]["last_step"] = result["steps"][-1]
            print(
                json.dumps(
                    {
                        "model": label,
                        "id": entry["id"],
                        "status": result["status"],
                        "completed_steps": result["completed_steps"],
                    }
                ),
                flush=True,
            )
        del step, net
    for entry in paired.values():
        first, second = entry["primary"].get("initial_sha256"), entry["candidate"].get("initial_sha256")
        entry["initial_tensors_identical"] = first == second if first is not None and second is not None else None
        if first is not None and second is not None and first != second:
            raise RuntimeError("paired initial states differ")
    after = {path: sha256(Path(path)) for path in expected}
    sources_after = _sources()
    _write(
        args.out / "summary.json",
        {
            "paired": paired,
            "inputs_before": expected,
            "inputs_after": after,
            "sources_unchanged": sources_before == sources_after,
            "pass_threshold": None,
        },
    )
    (args.out / "comparison.md").write_text(_report(paired))
    if expected != after or sources_before != sources_after:
        raise RuntimeError("a closed-loop input or source file changed during evaluation")


if __name__ == "__main__":
    main()
