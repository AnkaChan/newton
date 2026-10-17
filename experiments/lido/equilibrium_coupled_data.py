# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent coupled targets for NIO equilibrium fine-tuning.

The native joint static solve includes body contact. Fresh prepare then
certifies the full incremental residual at zero velocity. Candidate and
history perturbations never change the physical target or contact anchors.
Failed draws remain in the manifest. No benchmark input is read.

Static-rest mode also requires a stable static tangent. The separate
incremental-stationary mode requires an exact native base-gradient match
and a positive full-DOF lagged-objective Hessian. These autograd tangents
hold contact correspondences fixed. The incremental objective also holds
normal loads fixed. They do not certify the Jacobian of refreshed native
residuals nearby. Incremental-stationary mode does not certify stable rest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from . import contact, equilibrium_data, physics
from . import hex as hx
from .equilibrium_data import EquilibriumSolveError, EquilibriumSpec
from .equilibrium_incremental_data import _field
from .equilibrium_mixed_data import build_mixed_query
from .proposal_check import ProposalObjective
from .step import Step
from .units import force_scale

__all__ = ["build_coupled_query", "generate_coupled_equilibrium", "generate_split"]

SCHEMA = "nio_independent_coupled_equilibrium_v1"
INCREMENTAL_SCHEMA = "nio_coupled_incremental_stationary_v1"


def _physical_at(batch, target, step):
    batch.X, batch.X_prev = target.clone(), target.clone()
    batch.V.zero_()
    step.prepare(batch, batch.active)


def _certificate(batch, target, tolerance):
    energy, gradient = physics.energy_and_grad(batch, target)
    residual = physics.residual(gradient, batch)
    determinant = torch.linalg.det(hx.gauss_deformation(target[batch.cells], batch.hc))
    pairs = int(((batch.pairs.kind == 2) & batch.pairs.valid).sum())
    full_residual = float(gradient.norm())
    positive = equilibrium_data._positive_deformation(batch, target)
    return {
        "certified": math.isfinite(full_residual) and full_residual <= tolerance and positive and pairs > 0,
        "native_residual": full_residual,
        "native_residual_by_body": residual.tolist(),
        "native_residual_n_by_body": (residual * force_scale(batch.material)).tolist(),
        "residual_tolerance": tolerance,
        "native_energy": float(energy.sum()),
        "body_contact_pairs": pairs,
        "valid_pairs": int(batch.pairs.valid.sum()),
        "minimum_gauss_determinant": float(determinant.min()),
    }


def _static_stability(batch, target):
    """Audit the static autograd tangent with contact weights held fixed."""

    def objective(values):
        return equilibrium_data._static_energy(batch, values.reshape_as(target), target)

    hessian = torch.autograd.functional.hessian(objective, target.reshape(-1), vectorize=True)
    spectrum, vectors = torch.linalg.eigh(0.5 * (hessian + hessian.T))
    roundoff = 256 * torch.finfo(torch.float64).eps * hessian.shape[0] * max(1.0, float(spectrum.abs().max()))
    null = vectors[:, spectrum.abs() <= roundoff]
    # Every accepted numerical null must lie in the per-body rigid-motion
    # space. This admits physical sliding modes but rejects soft shape modes.
    rigid = torch.zeros(target.numel(), 6 * batch.O, dtype=target.dtype, device=target.device)
    axes = torch.eye(3, dtype=target.dtype, device=target.device)
    for body in range(batch.O):
        first, last = int(batch.corner_off[body]), int(batch.corner_off[body + 1])
        radius = target[first:last] - target[first:last].mean(0)
        for axis in range(3):
            rigid[3 * first : 3 * last, 6 * body + axis] = axes[axis].expand_as(radius).reshape(-1)
            rigid[3 * first : 3 * last, 6 * body + 3 + axis] = torch.linalg.cross(
                axes[axis].expand_as(radius), radius
            ).reshape(-1)
    basis = torch.linalg.qr(rigid, mode="reduced").Q
    nonrigid = float((null - basis @ (basis.T @ null)).norm(dim=0).max()) if null.shape[1] else 0.0
    null_tolerance = 64 * math.sqrt(torch.finfo(torch.float64).eps * target.numel())
    return {
        "static_tangent_minimum_eigenvalue": float(spectrum.min()),
        "static_tangent_roundoff": roundoff,
        "static_tangent_nullity": null.shape[1],
        "static_null_nonrigid_norm": nonrigid,
        "static_null_nonrigid_tolerance": null_tolerance,
        "static_tangent_stable": float(spectrum.min()) >= -roundoff and nonrigid <= null_tolerance,
    }


def _incremental_stability(batch, target):
    """Audit ProposalObjective at fixed weights and loads over all DOFs.

    Base-gradient agreement is exact. Positive curvature applies to this
    lagged scalar, not to the full refreshed native residual Jacobian.
    """
    _, native = physics.energy_and_grad(batch, target)
    lagged = ProposalObjective(batch, target)

    def objective(values):
        return lagged.value(values.reshape_as(target))

    values = target.reshape(-1).detach().requires_grad_(True)
    gradient = torch.autograd.grad(objective(values), values)[0]
    hessian = torch.autograd.functional.hessian(objective, target.reshape(-1), vectorize=True)
    spectrum = torch.linalg.eigvalsh(0.5 * (hessian + hessian.T))
    roundoff = 256 * torch.finfo(torch.float64).eps * hessian.shape[0] * max(1.0, float(spectrum.abs().max()))
    mismatch = gradient - native.reshape(-1)
    return {
        "lagged_base_gradient_match": torch.equal(gradient, native.reshape(-1)),
        "lagged_base_gradient_max_error": float(mismatch.abs().max()),
        "lagged_base_gradient_l2_error": float(mismatch.norm()),
        "incremental_tangent_minimum_eigenvalue": float(spectrum.min()),
        "incremental_tangent_maximum_eigenvalue": float(spectrum.max()),
        "incremental_tangent_roundoff": roundoff,
        "incremental_tangent_positive": bool(torch.isfinite(spectrum).all() and spectrum.min() > roundoff),
    }


def generate_coupled_equilibrium(
    specs: list[EquilibriumSpec],
    *,
    max_iterations: int = 40,
    max_rebuilds: int = 5,
    absolute_tolerance: float = 1e-10,
    relative_tolerance: float = 1e-8,
    target_mode: str = "static_rest",
) -> dict:
    """Solve one two- or three-body stack with native forces on CPU."""
    if target_mode not in ("static_rest", "incremental_stationary"):
        raise ValueError("invalid coupled target mode")
    if len(specs) not in (2, 3) or any(spec.kind != "plane" for spec in specs):
        raise ValueError("a coupled stack needs two or three plane-supported source bodies")
    if len({(spec.h, spec.dt, spec.yaw) for spec in specs}) != 1:
        raise ValueError("coupled bodies need the same h, dt, and yaw")
    if max_iterations < 0 or max_rebuilds < 1 or absolute_tolerance <= 0 or relative_tolerance < 0:
        raise ValueError("invalid coupled solve limits")
    sources = []
    for body, spec in enumerate(specs):
        try:
            sources.append(equilibrium_data.generate_equilibrium(spec, max_iterations=max_iterations))
        except EquilibriumSolveError as error:
            raise EquilibriumSolveError(
                "independent_source_failed", {"body": body, "reason": str(error), "diagnostics": error.diagnostics}
            ) from error
    step = Step(None)
    batch, _, _ = build_mixed_query(sources, step, dtype=torch.float64)
    try:
        posed = []
        for source in sources:
            x = source["target_positions"].clone()
            center = 0.5 * (x.max(0).values + x.min(0).values)
            x[:, 0] -= center[0]
            x[:, 2] -= center[2]
            if posed:
                x[:, 1] += posed[-1][:, 1].max() + contact.R_SAMPLE - 1e-4 - x[:, 1].min()
            posed.append(x)
        initial = torch.cat(posed)
        _physical_at(batch, initial, step)
        load_norm = float((physics.corner_mass(batch)[:, None] * batch.material.g[batch.corner_obj]).norm())
        tolerance = absolute_tolerance + relative_tolerance * load_norm
        attempts = []
        for rebuild in range(max_rebuilds):
            target, iterations = equilibrium_data._static_solve(
                batch, max_iterations=max_iterations, tolerance=tolerance
            )
            _physical_at(batch, target, step)
            certificate = _certificate(batch, target, tolerance)
            attempts.append({"rebuild": rebuild, "iterations": iterations, **certificate})
            if certificate["certified"]:
                break
        else:
            raise EquilibriumSolveError("fresh_joint_certificate_failed", {"attempts": attempts})
        certificate.update(_static_stability(batch, target))
        certificate.update(
            solver="native_joint_static_dense_newton_float64",
            load_norm=load_norm,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            attempts=attempts,
            target_mode=target_mode,
            stable_rest_qualified=target_mode == "static_rest" and certificate["static_tangent_stable"],
        )
        if target_mode == "static_rest" and not certificate["static_tangent_stable"]:
            certificate["certified"] = False
            raise EquilibriumSolveError("joint_static_tangent_not_stable", certificate)
        if target_mode == "incremental_stationary":
            certificate.update(_incremental_stability(batch, target))
            if not (certificate["lagged_base_gradient_match"] and certificate["incremental_tangent_positive"]):
                certificate["certified"] = False
                raise EquilibriumSolveError("joint_incremental_certificate_failed", certificate)
        record = {
            "schema": SCHEMA if target_mode == "static_rest" else INCREMENTAL_SCHEMA,
            "records": sources,
            "initial_positions": initial,
            "target_positions": target,
            "certificate": certificate,
            "physical_state": {name: getattr(batch, name).clone() for name in ("X", "X_prev", "V")},
        }
    finally:
        batch.release()
    rounded, _, rounded_meta = build_coupled_query(record, step, dtype=torch.float32)
    rounded.release()
    certificate["native_residual_float32_by_body"] = rounded_meta["target_native_residual"]
    certificate["native_residual_float32_n_by_body"] = rounded_meta["target_native_residual_n"]
    return record


def build_coupled_query(
    record,
    step,
    *,
    device="cpu",
    dtype=torch.float32,
    query_kind="equilibrium",
    perturbation_rms=0.001,
    seed=0,
    history=False,
    active_body=None,
    perturbation_mode="noise",
):
    """Choose a candidate while retaining the separately stored physical state."""
    schema, stored_certificate = record.get("schema"), record.get("certificate", {})
    if (
        schema not in (SCHEMA, INCREMENTAL_SCHEMA)
        or not stored_certificate.get("certified")
        or (schema == SCHEMA and not stored_certificate.get("static_tangent_stable"))
        or (
            schema == INCREMENTAL_SCHEMA
            and not (
                stored_certificate.get("lagged_base_gradient_match")
                and stored_certificate.get("incremental_tangent_positive")
            )
        )
    ):
        raise ValueError("a coupled query needs a certified coupled record")
    if query_kind not in ("equilibrium", "predictor", "perturbed"):
        raise ValueError("invalid coupled query kind")
    if perturbation_mode not in ("tangent", "rotation", "noise"):
        raise ValueError("invalid perturbation mode")
    if not math.isfinite(perturbation_rms) or perturbation_rms < 0:
        raise ValueError("query RMS must be finite and nonnegative")
    sources = record["records"]
    if active_body is not None and not 0 <= active_body < len(sources):
        raise ValueError("active body is out of range")
    batch, _, _ = build_mixed_query(sources, step, device=device, dtype=dtype)
    try:
        target = record["target_positions"].to(device=device, dtype=dtype).clone()
        if target.shape != batch.X.shape or not equilibrium_data._positive_deformation(batch, target):
            raise ValueError("invalid coupled target positions")
        if schema == INCREMENTAL_SCHEMA:
            for name in ("X", "X_prev", "V"):
                value = record["physical_state"][name].to(device=device, dtype=dtype).clone()
                if value.shape != target.shape or not bool(torch.isfinite(value).all()):
                    raise ValueError("invalid coupled physical state")
                setattr(batch, name, value)
            step.prepare(batch, batch.active)
        else:
            _physical_at(batch, target, step)
        certificate = _certificate(batch, target, record["certificate"]["residual_tolerance"])
        metadata = {
            "schema": schema,
            "target_mode": stored_certificate["target_mode"],
            "stable_rest_qualified": stored_certificate["stable_rest_qualified"],
            "static_tangent_stable": stored_certificate["static_tangent_stable"],
            "state_id": record.get("id"),
            "source_seeds": [source["spec"]["seed"] for source in sources],
            "body_count": batch.O,
            "query_kind": query_kind,
            "active_body": active_body,
            "perturbation_mode": perturbation_mode,
            "target_dtype": str(dtype),
            "target_native_residual": certificate["native_residual_by_body"],
            "target_native_residual_n": certificate["native_residual_n_by_body"],
            "target_native_residual_full": certificate["native_residual"],
            "residual_tolerance": certificate["residual_tolerance"],
            "certified_float64": certificate["certified"] if dtype == torch.float64 else None,
            "body_contact_pairs": certificate["body_contact_pairs"],
            "physical_state_is_static": bool((batch.V == 0).all() and torch.equal(batch.X, batch.X_prev)),
        }
        if (
            not math.isfinite(certificate["native_residual"])
            or certificate["body_contact_pairs"] == 0
            or (dtype == torch.float64 and not certificate["certified"])
        ):
            raise EquilibriumSolveError("coupled_native_certificate_failed", metadata)
        selected = range(batch.O) if active_body is None else [active_body]
        batch.x = target.clone()
        for body in selected:
            rows = slice(int(batch.corner_off[body]), int(batch.corner_off[body + 1]))
            if query_kind == "predictor":
                batch.x[rows] = batch.Y[rows]
            elif query_kind == "perturbed":
                field, _ = _field(target[rows], batch.pinned[rows], perturbation_mode, perturbation_rms, seed + body)
                batch.x[rows] += field
        if not equilibrium_data._positive_deformation(batch, batch.x):
            raise ValueError("the coupled query inverted a cell")
        if history:
            prior = batch.x.clone()
            for body in selected:
                rows = slice(int(batch.corner_off[body]), int(batch.corner_off[body + 1]))
                field, _ = _field(
                    prior[rows], batch.pinned[rows], perturbation_mode, max(perturbation_rms, 1e-4), seed + 100 + body
                )
                prior[rows] += field
            if not equilibrium_data._positive_deformation(batch, prior):
                raise ValueError("the coupled history inverted a cell")
            _, gradient = physics.energy_and_grad(batch, prior)
            batch.hist_grad = (
                2 * hx.modes(gradient[batch.cells], batch.hc)
                if step.gradient_input == "local"
                else step.fusion.project_gradient(batch, gradient)
            )
            batch.hist_update = hx.modes((batch.x - prior)[batch.cells], batch.hc)
            batch.hist_valid.fill_(True)
            metadata["history_candidate"] = prior
        batch.E, batch.gX = physics.energy_and_grad(batch, batch.x)
        return batch, target, metadata
    except Exception:
        batch.release()
        raise


def _draw_specs(rng, seed, index):
    h, dt, yaw = rng.uniform(0.025, 0.08), 1 / rng.uniform(200, 500), rng.uniform(-math.pi, math.pi)
    return [
        EquilibriumSpec(
            seed=(seed * 100 + index) * 10 + body,
            kind="plane",
            cell_counts=rng.choice(((2, 2, 2), (3, 1, 3))) if body == 0 else rng.choice(((2, 1, 2), (2, 2, 2))),
            E=10 ** rng.uniform(4, 7),
            nu=rng.uniform(0.25, 0.45),
            rho=rng.uniform(500, 2000),
            eta=10 ** rng.uniform(1, 2),
            beta=(0.0, 0.2, 0.5)[(index + body) % 3],
            kappa=rng.uniform(10, 60),
            mu_f=rng.uniform(0.1, 0.8),
            h=h,
            dt=dt,
            yaw=yaw,
        )
        for body in range(2 + index % 2)
    ]


def generate_split(*, count, seed, split, max_iterations=40, target_mode="static_rest"):
    """Keep all fixed draws, including rejected or unstable static solves."""
    if count < 1 or not 0 <= seed < 2**42:
        raise ValueError("count must be positive and seed must be in [0, 2**42)")
    rng = random.Random(seed)
    accepted, attempts, rejected = [], [], []
    for index in range(count):
        started = time.perf_counter()
        specs = _draw_specs(rng, seed, index)
        entry = {"id": f"{split}:{index}", "source_specs": [asdict(spec) for spec in specs]}
        try:
            record = generate_coupled_equilibrium(specs, max_iterations=max_iterations, target_mode=target_mode)
            record.update(id=entry["id"], split=split)
            accepted.append(record)
            entry.update(status="certified", certificate=record["certificate"])
        except (EquilibriumSolveError, ValueError, RuntimeError) as error:
            entry.update(status="rejected", reason=str(error), diagnostics=getattr(error, "diagnostics", {}))
            rejected.append(entry)
        entry["seconds"] = time.perf_counter() - started
        attempts.append(entry)
        print(json.dumps({key: entry[key] for key in ("id", "status", "seconds")}), flush=True)
    return accepted, {
        "split": split,
        "requested": count,
        "seed": seed,
        "target_mode": target_mode,
        "attempts": attempts,
        "rejected": rejected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=24)
    parser.add_argument("--heldout-count", type=int, default=6)
    parser.add_argument("--train-seed", type=int, default=571017)
    parser.add_argument("--heldout-seed", type=int, default=572017)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--max-iterations", type=int, default=40)
    parser.add_argument("--target-mode", choices=("static_rest", "incremental_stationary"), default="static_rest")
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix(".manifest.json").exists():
        raise FileExistsError("coupled data output must be fresh")
    if args.train_seed == args.heldout_seed:
        raise ValueError("training and held-out seeds must differ")
    torch.set_num_threads(args.cpu_threads)
    base = Path(__file__).parent
    files = [
        Path(__file__),
        base / "equilibrium_data.py",
        base / "equilibrium_mixed_data.py",
        base / "equilibrium_incremental_data.py",
        base / "physics.py",
        base / "contact.py",
        base / "step.py",
        base / "units.py",
        base / "proposal_check.py",
    ]
    source_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    train, train_manifest = generate_split(
        count=args.train_count,
        seed=args.train_seed,
        split="train",
        max_iterations=args.max_iterations,
        target_mode=args.target_mode,
    )
    heldout, heldout_manifest = generate_split(
        count=args.heldout_count,
        seed=args.heldout_seed,
        split="heldout",
        max_iterations=args.max_iterations,
        target_mode=args.target_mode,
    )
    schema = SCHEMA if args.target_mode == "static_rest" else INCREMENTAL_SCHEMA
    manifest = {
        "schema": schema,
        "source_sha256": source_hashes,
        "train": train_manifest,
        "heldout": heldout_manifest,
    }
    changed = [path.name for path in files if hashlib.sha256(path.read_bytes()).hexdigest() != source_hashes[path.name]]
    manifest["source_changed_during_generation"] = changed
    dataset = {"schema": schema, "train": train, "heldout": heldout, "manifest": manifest}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        torch.save(dataset, stream)
    with args.out.with_suffix(".manifest.json").open("x") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"train": len(train), "heldout": len(heldout), "out": str(args.out), "source_changed": changed}))
    if changed:
        raise RuntimeError("source changed during coupled generation; keep the run record and regenerate")


if __name__ == "__main__":
    main()
