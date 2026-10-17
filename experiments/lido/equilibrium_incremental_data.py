# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Generate certified near-rest physical states for NIO fine-tuning.

Experimental API. Source pools must be independent of the benchmark. Each
state keeps its physical X, X_prev, V, and solved incremental target separate.
Native prepare creates inertia, contact anchors, and strain history. Targets
pass a fresh native residual check, including damping and regularized friction.
Float32 reconstruction reports its rounding residual without an exact label.

This generator covers single bodies and separated groups. It does not model
coupled body contact. Its dense solves are intended for small pilot states.
It does not train a model or modify input datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch

from . import contact, equilibrium_data, physics
from . import hex as hx
from .equilibrium_mixed_data import build_mixed_query
from .proposal_check import ProposalObjective
from .step import Step
from .units import force_scale, lame

__all__ = ["build_incremental_query", "force_components", "generate_split", "solve_incremental"]

# Keep compatibility with the independently generated and hashed v3 records.
SCHEMA = "nio_incremental_state_prototype_v3"


def solve_incremental(batch, *, tolerance, max_iterations=30):
    """Solve a fixed native physical step. Experimental API.

    Positions use cell units. The tolerance bounds the full free-node force
    norm in native normalized units. Each Newton model freezes the current
    friction load. Acceptance always checks the fresh native residual.
    This dense solver is intended for float64 CPU pilot data.
    """
    candidate = batch.Y.detach().clone()
    free = (~batch.pinned).nonzero().flatten()
    iterations = []
    report = {"success": False, "tolerance": tolerance, "iterations": iterations}
    for iteration in range(max_iterations + 1):
        _, native = physics.energy_and_grad(batch, candidate)
        residual = float(native.norm())
        row = {"iteration": iteration, "residual": residual}
        iterations.append(row)
        if math.isfinite(residual) and residual <= tolerance:
            report.update(success=True, residual=residual, reason="native_residual_certified")
            return candidate, report
        if iteration == max_iterations or not math.isfinite(residual):
            report.update(residual=residual, reason="native_residual_not_converged")
            return candidate, report
        # This scalar holds only this iteration's load and correspondence.
        # Its base gradient must match the true native residual. It does not
        # supply acceptance values across different candidates.
        lagged = ProposalObjective(batch, candidate)
        coordinates = candidate[free].reshape(-1)

        def objective(values, objective_at_base=lagged, base=candidate):
            return objective_at_base.value(base.index_copy(0, free, values.reshape(-1, 3)))

        values = coordinates.detach().requires_grad_(True)
        gradient = torch.autograd.grad(objective(values), values)[0]
        mismatch = float((gradient - native[free].reshape(-1)).abs().max())
        row["lagged_base_gradient_max_error"] = mismatch
        if mismatch > 1e-10 * max(1.0, residual):
            report.update(residual=residual, reason="lagged_gradient_mismatch")
            return candidate, report
        hessian = torch.autograd.functional.hessian(objective, coordinates, vectorize=True)
        eigenvalues, vectors = torch.linalg.eigh(0.5 * (hessian + hessian.T))
        floor = max(float(eigenvalues.abs().max()) * 1e-10, 1e-12)
        direction = -(vectors @ ((vectors.T @ gradient) / eigenvalues.clamp_min(floor)))
        largest = float(direction.reshape(-1, 3).norm(dim=-1).max())
        if largest > 0.1:
            direction *= 0.1 / largest
        row["minimum_local_eigenvalue"] = float(eigenvalues.min())
        row["trials"] = []
        for backtrack in range(20):
            alpha = 0.5**backtrack
            trial = candidate.index_copy(0, free, (coordinates + alpha * direction).reshape(-1, 3))
            positive = equilibrium_data._positive_deformation(batch, trial)
            if not positive:
                row["trials"].append({"alpha": alpha, "reason": "nonpositive_deformation"})
                continue
            _, trial_gradient = physics.energy_and_grad(batch, trial)
            trial_residual = float(trial_gradient.norm())
            row["trials"].append({"alpha": alpha, "residual": trial_residual})
            if math.isfinite(trial_residual) and (
                trial_residual <= tolerance or trial_residual < residual * (1.0 - 1e-4 * alpha)
            ):
                candidate = trial.detach()
                break
        else:
            report.update(residual=residual, reason="fresh_residual_line_search_failed")
            return candidate, report
    raise AssertionError("unreachable")


def force_components(batch, target):
    """Report native damping and friction force norms. Experimental API.

    Values use the batch's normalized force units. They measure coverage of
    the stored physical objective; they are not acceptance tolerances.
    """
    x = target.detach().requires_grad_(True)
    _, viscous = physics.elastic_damping(batch, x)
    gv = torch.autograd.grad(viscous.sum(), x)[0]
    result = {"viscous_force_norm": float(gv.masked_fill(batch.pinned[:, None], 0).norm())}
    if batch.pairs.count:
        _, damping, friction = contact.pair_energies(batch, x, batch.pairs)
        gd = torch.autograd.grad(damping.sum(), x, retain_graph=True)[0]
        gf = torch.autograd.grad(friction.sum(), x)[0]
        result.update(contact_damping_force_norm=float(gd.norm()), friction_force_norm=float(gf.norm()))
    return result


def _vector_rms(values, free):
    return values[free].square().sum(-1).mean().sqrt()


def _field(x, pinned, mode, amplitude, seed, sign=1):
    """Return a coherent or random field with known free-node RMS."""
    generator = torch.Generator().manual_seed(seed)
    free = ~pinned
    if mode == "noise":
        value = torch.randn(x.shape, generator=generator, dtype=torch.float64).to(x)
        parameters = {"mode": mode, "seed": seed}
    else:
        axis = torch.randn(3, generator=generator, dtype=torch.float64).to(x)
        if mode == "tangent":
            axis[1] = 0
        axis /= axis.norm()
        parameters = {"mode": mode, "seed": seed, "axis": axis.tolist()}
        if mode == "tangent":
            value = axis.expand_as(x).clone()
        elif mode == "rotation":
            center = x.mean(0)
            radius = x - center
            tangent = torch.linalg.cross(axis.expand_as(radius), radius)
            rms = _vector_rms(tangent.masked_fill(pinned[:, None], 0), free)
            angle = sign * 2 * torch.asin(torch.as_tensor(amplitude, device=x.device, dtype=x.dtype) / (2 * rms))
            rotated = radius * angle.cos() + tangent * angle.sin()
            rotated += (radius * axis).sum(-1)[:, None] * axis * (1 - angle.cos())
            value = (rotated - radius).masked_fill(pinned[:, None], 0)
            parameters["angle_radians"] = float(angle)
            return value, parameters
        else:
            raise ValueError("mode must be tangent, rotation, or noise")
    value = value.masked_fill(pinned[:, None], 0)
    value *= sign * amplitude / _vector_rms(value, free)
    return value, parameters


def build_incremental_query(
    state,
    step,
    *,
    device="cpu",
    dtype=torch.float32,
    query_kind="equilibrium",
    perturbation_mode="noise",
    perturbation_rms=0.001,
    active_body=None,
    seed=0,
    history=False,
):
    """Rebuild a native physical objective and query. Experimental API.

    An equilibrium query starts at the solved incremental target. It does
    not mean the physical state is static. Predictors activate every body
    unless active_body selects one. Optional history uses a valid prior
    candidate; on-policy training should instead commit real model queries.
    Positions and perturbation_rms use cell units. Velocities use cells per
    physical step. Rotation preserves distances for unpinned bodies. Pinned
    bodies apply that field to free nodes only, so the field is not rigid.
    """
    if state.get("schema") != SCHEMA or query_kind not in ("equilibrium", "predictor", "perturbed"):
        raise ValueError("invalid incremental state or query kind")
    records, bodies = state["records"], state["bodies"]
    if len(records) != len(bodies) or not records:
        raise ValueError("every body needs a source and stored physical state")
    if active_body is not None and not 0 <= active_body < len(records):
        raise ValueError("active body is out of range")
    if not math.isfinite(perturbation_rms) or perturbation_rms < 0:
        raise ValueError("query RMS must be finite and nonnegative")
    if len(records) == 1:
        batch, _, _ = equilibrium_data.build_query(records[0], step, device=device, dtype=dtype)
        offsets = torch.zeros(1, 3, dtype=torch.float64)
    else:
        batch, _, base_meta = build_mixed_query(records, step, device=device, dtype=dtype)
        offsets = torch.tensor(base_meta["placements"], dtype=torch.float64)
    try:

        def combined(name, position=True):
            return torch.cat(
                [body[name].double() + (offsets[index] if position else 0) for index, body in enumerate(bodies)]
            ).to(device=device, dtype=dtype)

        batch.X, batch.X_prev, batch.V = combined("X"), combined("X_prev"), combined("V", False)
        target = combined("target")
        step.prepare(batch, batch.active)
        if bool(((batch.pairs.kind == 2) & batch.pairs.valid).any()):
            raise ValueError("separated incremental bodies acquired a body-contact pair")
        if not equilibrium_data._positive_deformation(batch, target):
            raise ValueError("the incremental target inverted a cell")
        _, gradient = physics.energy_and_grad(batch, target)
        residual = physics.residual(gradient, batch)
        tolerances = torch.tensor(
            [
                body["certificate"]["tolerance"]
                * lame(r["spec"]["E"], r["spec"]["nu"])[0]
                / float(batch.material.mu_norm[index])
                for index, (r, body) in enumerate(zip(records, bodies, strict=True))
            ],
            dtype=dtype,
            device=device,
        )
        certified = bool(torch.isfinite(residual).all() and (residual <= tolerances).all())
        metadata = {
            "schema": SCHEMA,
            "state_id": state.get("id"),
            "query_kind": query_kind,
            "body_count": batch.O,
            "target_dtype": str(dtype),
            "placements": offsets.tolist(),
            "target_native_residual": residual.tolist(),
            "target_native_residual_n": (residual * force_scale(batch.material)).tolist(),
            "target_residual_tolerances": tolerances.tolist(),
            "certified_float64": certified if dtype == torch.float64 else None,
            "pairs": int(batch.pairs.valid.sum()),
            "physical_state_is_static": all(float(body["V"].norm()) == 0 for body in bodies),
        }
        if not bool(torch.isfinite(residual).all()) or (dtype == torch.float64 and not certified):
            raise equilibrium_data.EquilibriumSolveError("combined_incremental_certificate_failed", metadata)
        selected = list(range(batch.O)) if active_body is None else [active_body]
        batch.x = target.clone()
        for body in selected:
            rows = slice(int(batch.corner_off[body]), int(batch.corner_off[body + 1]))
            if query_kind == "predictor":
                batch.x[rows] = batch.Y[rows]
            elif query_kind == "perturbed":
                field, _ = _field(target[rows], batch.pinned[rows], perturbation_mode, perturbation_rms, seed + body)
                batch.x[rows] += field
        if not equilibrium_data._positive_deformation(batch, batch.x):
            raise ValueError("the incremental query inverted a cell")
        if history:
            prior = batch.x.clone()
            for body in selected:
                rows = slice(int(batch.corner_off[body]), int(batch.corner_off[body + 1]))
                field, _ = _field(
                    prior[rows], batch.pinned[rows], perturbation_mode, max(perturbation_rms, 1e-4), seed + 100 + body
                )
                prior[rows] += field
            if not equilibrium_data._positive_deformation(batch, prior):
                raise ValueError("the incremental history inverted a cell")
            _, prior_gradient = physics.energy_and_grad(batch, prior)
            batch.hist_grad = (
                2 * hx.modes(prior_gradient[batch.cells], batch.hc)
                if step.gradient_input == "local"
                else step.fusion.project_gradient(batch, prior_gradient)
            )
            batch.hist_update = hx.modes((batch.x - prior)[batch.cells], batch.hc)
            batch.hist_valid.fill_(True)
            metadata["history_candidate"] = prior
        batch.E, batch.gX = physics.energy_and_grad(batch, batch.x)
        return batch, target, metadata
    except Exception:
        batch.release()
        raise


def _physical_body(record, *, active, mode, scale, sign, seed, max_iterations=30):
    batch, rest, _ = equilibrium_data.build_query(record, Step(None), dtype=torch.float64)
    try:
        parameters = {"active": active, "mode": mode, "scale": scale, "sign": sign, "seed": seed}
        if active:
            dx, x_params = _field(rest, batch.pinned, mode, 0.1 * scale, seed, sign)
            if mode == "rotation":
                axis = torch.tensor(x_params["axis"], dtype=torch.float64)
                velocity = torch.linalg.cross(axis.expand_as(rest), rest - rest.mean(0))
                velocity.masked_fill_(batch.pinned[:, None], 0)
                velocity *= sign * scale / _vector_rms(velocity, ~batch.pinned)
            else:
                velocity, _ = _field(rest, batch.pinned, mode, scale, seed + 20, sign)
            batch.X, batch.V = rest + dx, velocity
            batch.X_prev = batch.X - batch.V
            Step(None).prepare(batch, batch.active)
            _, initial_gradient = physics.energy_and_grad(batch, batch.Y)
            tolerance = 1e-10 + 1e-8 * float(initial_gradient.norm())
            target, certificate = solve_incremental(batch, tolerance=tolerance, max_iterations=max_iterations)
            parameters["field"] = x_params
        else:
            target = rest
            certificate = {
                "success": True,
                "reason": "unchanged_certified_static_target",
                "tolerance": record["certificate"]["residual_tolerance"],
                "residual": record["certificate"]["native_residual"],
                "iterations": [],
            }
        certificate.update(force_components(batch, target))
        certificate["position_error_rms_cells"] = float(_vector_rms(batch.X - rest, ~batch.pinned))
        certificate["velocity_rms_cells_per_step"] = float(_vector_rms(batch.V, ~batch.pinned))
        certificate["native_pair_count"] = int(batch.pairs.valid.sum())
        certificate["physical_state_fixed"] = True
        return {
            "X": batch.X.clone(),
            "V": batch.V.clone(),
            "X_prev": batch.X_prev.clone(),
            "target": target,
            "certificate": certificate,
            "parameters": parameters,
        }
    finally:
        batch.release()


def _state_summary(state):
    return {key: value for key, value in state.items() if key not in ("records", "bodies")} | {
        "source_specs": [r["spec"] for r in state["records"]],
        "body_certificates": [body["certificate"] for body in state["bodies"]],
        "physical_parameters": [body["parameters"] for body in state["bodies"]],
    }


def generate_split(single_pool, mixed_pool, *, split, count, seed, max_iterations=30):
    """Generate paired states from one independent split. Experimental API.

    Positions use cell units. Velocities use cells per physical step. Each
    failed attempt remains in the manifest. No failed state is replaced.
    """
    if count < 4 or count % 4:
        raise ValueError("each split count must be a positive multiple of four")
    rng = random.Random(seed)
    accepted, rejected, attempts = [], [], []
    modes, kinds = ("tangent", "rotation", "noise"), ("free", "plane", "pinned")
    single_kinds = {kind: [r for r in single_pool if r["spec"]["kind"] == kind] for kind in kinds}
    # Include the small damped supported sources already in this split.
    single_kinds["plane"] += [
        r
        for group in mixed_pool
        for r in group["records"]
        if r["spec"]["kind"] == "plane" and math.prod(r["spec"]["cell_counts"]) <= 8
    ]
    mixed_counts = {number: [g for g in mixed_pool if len(g["records"]) == number] for number in (2, 4, 8)}
    for cohort in ("single", "mixed"):
        for pair in range(count // 4):
            pair_index = pair + (count // 4 if cohort == "mixed" else 0)
            source_kind = kinds[(pair // 3 + pair) % 3]
            records = (
                [rng.choice(single_kinds[source_kind])]
                if cohort == "single"
                else rng.choice(mixed_counts[(2, 4, 8)[(pair // 3 + pair) % 3]])["records"]
            )
            active = list(range(len(records))) if cohort == "single" or pair % 2 else [rng.randrange(len(records))]
            mode, scale = modes[pair % 3], 10.0 ** (-6 + pair % 4)
            for sign in (1, -1):
                state = {
                    "schema": SCHEMA,
                    "id": f"{split}:{pair_index}:{sign:+d}",
                    "split": split,
                    "pair_id": f"{split}:{pair_index}",
                    "cohort": cohort,
                    "physical_mode": mode,
                    "sign": sign,
                    "velocity_scale": scale,
                    "active_bodies": active,
                    "records": records,
                    "bodies": [],
                }
                started = time.perf_counter()
                try:
                    for body, record in enumerate(records):
                        state["bodies"].append(
                            _physical_body(
                                record,
                                active=body in active,
                                mode=mode,
                                scale=scale,
                                sign=sign,
                                seed=seed * 1000000 + pair_index * 100 + body,
                                max_iterations=max_iterations,
                            )
                        )
                    if not all(body["certificate"]["success"] for body in state["bodies"]):
                        raise equilibrium_data.EquilibriumSolveError("a_body_incremental_solve_failed", {})
                    batch, _, certificate = build_incremental_query(state, Step(None), dtype=torch.float64)
                    batch.release()
                    batch, _, rounded = build_incremental_query(state, Step(None), dtype=torch.float32)
                    batch.release()
                    certificate["target_native_residual_float32"] = rounded["target_native_residual"]
                    certificate["target_native_residual_float32_n"] = rounded["target_native_residual_n"]
                    state["certificate"] = certificate
                    accepted.append(state)
                    status = "certified"
                except (equilibrium_data.EquilibriumSolveError, ValueError, RuntimeError) as error:
                    state["failure"] = {"reason": str(error), "diagnostics": getattr(error, "diagnostics", {})}
                    rejected.append(_state_summary(state))
                    status = "rejected"
                attempts.append({"id": state["id"], "status": status, "seconds": time.perf_counter() - started})
                print(json.dumps({"split": split, **attempts[-1]}), flush=True)
    manifest = {
        "split": split,
        "requested": count,
        "seed": seed,
        "attempts": attempts,
        "certified": [_state_summary(state) for state in accepted],
        "rejected": rejected,
    }
    return accepted, manifest


def _generate(args):
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError("choose a new output path; existing datasets stay unchanged")
    files = [args.single_data, args.mixed_data]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    single, mixed = [torch.load(path, map_location="cpu", weights_only=True) for path in files]
    source_sets = {
        split: {r["spec"]["seed"] for r in single[split]}
        | {r["spec"]["seed"] for group in mixed[split] for r in group["records"]}
        for split in ("train", "heldout")
    }
    if source_sets["train"] & source_sets["heldout"]:
        raise ValueError("source split overlap")
    data, manifest = {}, {"schema": SCHEMA, "input_sha256": hashes, "cpu_threads": torch.get_num_threads()}
    for split, count, seed in (
        ("train", args.train_count, args.train_seed),
        ("heldout", args.heldout_count, args.heldout_seed),
    ):
        data[split], manifest[split] = generate_split(
            single[split], mixed[split], split=split, count=count, seed=seed, max_iterations=args.max_iterations
        )
    transform_seeds = {
        split: {body["parameters"]["seed"] for state in data[split] for body in state["bodies"]}
        for split in ("train", "heldout")
    }
    if transform_seeds["train"] & transform_seeds["heldout"]:
        raise ValueError("derived transform seed overlap")
    if hashes != {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}:
        raise RuntimeError("an input dataset changed")
    manifest["source_splits_disjoint"] = True
    manifest["transform_seed_splits_disjoint"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**data, "manifest": manifest}, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "summary": {
                    split: {"certified": len(data[split]), "rejected": len(manifest[split]["rejected"])}
                    for split in data
                },
            }
        ),
        flush=True,
    )
    if any(len(data[split]) < 0.8 * manifest[split]["requested"] for split in data):
        raise RuntimeError("fewer than 80% of planned states certified; all failures were saved")


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-data", type=Path, required=True)
    parser.add_argument("--mixed-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=96)
    parser.add_argument("--heldout-count", type=int, default=24)
    parser.add_argument("--train-seed", type=int, default=590017)
    parser.add_argument("--heldout-seed", type=int, default=591017)
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    _generate(args)


if __name__ == "__main__":
    _main()
