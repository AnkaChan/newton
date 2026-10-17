# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Certified targets for independent physical trajectories.

Experimental API. The observed physical objective stays fixed during each
solve. A fresh native force check decides acceptance. Failed draws and failed
targets remain in the manifest. This module does not use evaluation states.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from pathlib import Path

import torch

from . import contact, equilibrium_data, physics
from . import hex as hx
from .equilibrium_incremental_data import _field
from .step import Step
from .units import force_scale

SCHEMA = "nio_independent_physical_trajectory_v1"
PHYSICAL_FIELDS = ("X", "X_prev", "V", "Y", "C_prev", "mass")
QUERY_FIELDS = ("x", "hist_grad", "hist_update", "hist_valid")
PREPARED_FIELDS = ("m_Y", "m_prev", "R_ref", "c_n", "cdot_n")
GEOMETRY_FIELDS = (
    "corner_off",
    "cell_off",
    "edge_off",
    "sample_off",
    "cells",
    "edges",
    "edge_offsets",
    "corner_obj",
    "cell_obj",
    "pinned",
    "flags",
    "edge_rest",
    "rest",
    "sample_cell",
    "sample_face",
    "sample_corners",
    "sample_obj",
    "ref_corners",
    "free_objects",
    "origin",
    "active",
)
REPLAY_RULE = {
    "name": "bounded_same_batch_repeat_v1",
    "repeat_queries": 3,
    "exact": "physical, prepared, query, geometry, material, contacts, direct network Features and topology",
    "scale": "position: 1 cell; derived: max(1e-3, maxabs(reference)); native: max(1, maxabs(reference))",
    "bound": "error <= min(8*eps*scale, repeat_max_error + 2*eps*scale); repeat_max_error <= 8*eps*scale",
    "relative_error": "report only; denominator max(abs(reference), eps*scale)",
    "post_query_native": "raw different-candidate differences reported; gate fresh native E/g at the same reconstructed candidate",
    "evidence": "trajectory_replay_repeat_probe.json: 72 queries on six fixed saved failed records",
    "qualification": "training data only; does not change any benchmark protocol or threshold",
}
CAPTURE_STEPS = (1, 2, 4, 8, 16, 32)
# Independent complete boxes. No frozen scene's lattice dimensions occur here.
BOXES = ((5, 4, 4), (7, 5, 5), (8, 4, 7), (9, 5, 6), (10, 5, 7), (9, 7, 6))


def _physics_policy():
    return {
        "deterministic": physics.DETERMINISTIC,
        "physics_use_warp": physics.USE_WARP,
        "contact_use_warp": contact.USE_WARP,
        "contact_use_warp_geometry": contact.USE_WARP_GEOMETRY,
        "inversion_lambda_factor": physics.INVERSION_LAMBDA_FACTOR,
    }


@dataclass(frozen=True)
class TrajectorySpec:
    """Own the resource limits of this matrix-free solver. Experimental API."""

    seed: int
    kind: str = "plane"
    cell_counts: tuple[int, int, int] = (5, 4, 4)
    E: float = 1e5
    nu: float = 0.3
    rho: float = 1000.0
    eta: float = 100.0
    kappa: float = 100.0
    beta: float = 0.2
    mu_f: float = 0.6
    yaw: float = 0.0
    h: float = 0.04
    dt: float = 1 / 300
    start: str = "undeformed"
    roll: float = 0.0
    pitch: float = 0.0

    def __post_init__(self):
        if self.kind != "plane" or self.start not in ("balanced", "undeformed"):
            raise ValueError("trajectory data requires a plane and a known initial state")
        if len(self.cell_counts) != 3 or any(int(n) != n or n < 1 for n in self.cell_counts):
            raise ValueError("cell counts must be three positive integers")
        if math.prod(self.cell_counts) > 400:
            raise ValueError("this trajectory solver is limited to 400 cells per body")
        values = (
            self.E,
            self.nu,
            self.rho,
            self.eta,
            self.kappa,
            self.beta,
            self.mu_f,
            self.yaw,
            self.h,
            self.dt,
            self.roll,
            self.pitch,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("all material and pose values must be finite")
        if min(self.E, self.rho, self.kappa, self.h, self.dt) <= 0 or not 0 <= self.nu < 0.5:
            raise ValueError("invalid positive material scale or Poisson ratio")
        if min(self.eta, self.beta, self.mu_f) < 0:
            raise ValueError("damping and friction must be nonnegative")
        if self.start == "balanced" and (self.roll != 0 or self.pitch != 0):
            raise ValueError("balanced boxes require a flat support face")


def _move(value, *, device="cpu", dtype=None):
    if isinstance(value, torch.Tensor):
        kind = dtype if dtype is not None and value.is_floating_point() else value.dtype
        return value.detach().to(device=device, dtype=kind).clone()
    if is_dataclass(value):
        return replace(
            value, **{f.name: _move(getattr(value, f.name), device=device, dtype=dtype) for f in fields(value)}
        )
    return copy.deepcopy(value)


def _fixed_digest(batch):
    digest = hashlib.sha256()
    for name in PHYSICAL_FIELDS + PREPARED_FIELDS + GEOMETRY_FIELDS:
        digest.update(getattr(batch, name).detach().cpu().contiguous().numpy().tobytes())
    for name in ("material", "scene", "pairs"):
        for field in fields(getattr(batch, name)):
            value = getattr(getattr(batch, name), field.name)
            if isinstance(value, torch.Tensor):
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    for value in vars(batch.hc).values():
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _native_certificate(batch, target):
    energy, gradient = physics.energy_and_grad(batch, target)
    determinant = torch.linalg.det(hx.gauss_deformation(target[batch.cells], batch.hc))
    return {
        "residual": float(gradient.norm()),
        "residual_n": float(gradient.norm() * force_scale(batch.material)[0]),
        "max_abs_gradient": float(gradient.abs().max()),
        "minimum_gauss_determinant": float(determinant.min()),
        "positive_cells": bool((determinant > 0).all()),
        "finite": bool(torch.isfinite(gradient).all() and torch.isfinite(target).all()),
        "energy": float(energy.sum()),
    }


def _cg(gradient, coordinates, rhs, tolerance, check_time):
    direction = torch.zeros_like(rhs)
    residual = rhs.clone()
    search = residual.clone()
    square = (residual * residual).sum()
    reason = "iteration_limit"
    for _iteration in range(240):
        check_time()
        (product,) = torch.autograd.grad(gradient, coordinates, search, retain_graph=True)
        product = product + 1e-10 * search
        curvature = (search * product).sum()
        if not bool(torch.isfinite(curvature)) or float(curvature) <= 0:
            reason = "nonpositive_curvature"
            break
        alpha = square / curvature
        direction += alpha * search
        residual -= alpha * product
        updated = (residual * residual).sum()
        if float(updated.sqrt()) <= tolerance:
            reason = "linear_residual"
            break
        search = residual + updated / square * search
        square = updated
    return direction, {"iterations": _iteration + 1, "reason": reason, "residual": float(residual.norm())}


def solve_native(batch, *, tolerance, max_seconds=10.0, max_iterations=24, allow_gmres=True, static=False):
    """Solve one fixed CPU float64 objective without a dense Hessian.

    HVP-CG uses a held-load local model. One optional GMRES stage uses central
    differences of fresh native forces. Both accept only fresh residual
    decrease. Static mode is used only to construct an initial balanced body;
    its caller must rebuild and certify the full native physical objective.
    """
    if batch.x.device.type != "cpu" or batch.x.dtype != torch.float64:
        raise ValueError("the target solver requires CPU float64")
    if tolerance <= 0 or max_seconds <= 0 or max_iterations < 0:
        raise ValueError("invalid solve limits")
    start = time.perf_counter()
    deadline = start + max_seconds
    cg_deadline = start + (0.7 if allow_gmres and not static else 1.0) * max_seconds
    origin = batch.X.clone()
    candidate = (origin if static else batch.Y).clone()
    fixed = _fixed_digest(batch)
    report = {
        "certified": False,
        "tolerance": tolerance,
        "iterations": [],
        "attempts": [],
        "objective": "static_initialization" if static else "fixed_native_incremental",
    }

    def check_time(limit=deadline):
        if time.perf_counter() >= limit:
            raise TimeoutError("solve_time_limit")

    def gradient_at(position):
        check_time()
        if static:
            values = position.detach().requires_grad_(True)
            energy = equilibrium_data._static_energy(batch, values, origin)
            return torch.autograd.grad(energy, values)[0].detach()
        return physics.energy_and_grad(batch, position)[1]

    def accept(direction, gradient_norm, row):
        nonlocal candidate
        largest = float(direction.norm(dim=-1).max())
        if largest > 0.2:
            direction = direction * (0.2 / largest)
        row["trial_residuals"] = []
        for exponent in range(18):
            scale = 2.0**-exponent
            trial = candidate + scale * direction
            if not equilibrium_data._positive_deformation(batch, trial):
                continue
            residual = float(gradient_at(trial).norm())
            row["trial_residuals"].append(residual)
            if math.isfinite(residual) and (residual <= tolerance or residual < gradient_norm * (1 - 1e-4 * scale)):
                candidate = trial.detach()
                return True
        return False

    try:
        if static and max_iterations:
            load = physics.corner_mass(batch)[:, None] * batch.material.g[batch.corner_obj]
            stiffness = batch.material.ke[batch.pairs.obj][batch.pairs.valid].sum()
            candidate[:, 1] -= -load.sum(0)[1] / stiffness
            values = candidate.clone().requires_grad_(True)
            optimizer = torch.optim.LBFGS(
                [values],
                max_iter=160,
                max_eval=220,
                tolerance_grad=1e-13,
                tolerance_change=1e-20,
                history_size=40,
                line_search_fn="strong_wolfe",
            )
            closures = 0

            def closure():
                nonlocal closures
                check_time()
                optimizer.zero_grad()
                energy = equilibrium_data._static_energy(batch, values, origin)
                energy.backward()
                closures += 1
                return energy

            optimizer.step(closure)
            report["lbfgs_closures"] = closures
            candidate = values.detach().clone()
        for iteration in range(max_iterations):
            check_time(cg_deadline)
            native = gradient_at(candidate)
            norm = float(native.norm())
            row = {"stage": "hvp_cg", "iteration": iteration, "residual": norm}
            report["iterations"].append(row)
            if norm <= tolerance:
                break
            coordinates = candidate.detach().requires_grad_(True)
            # Native autograd detaches the friction load and contact weights.
            # Its local HVP uses this pass's constants, including captured Gq.
            energy = (
                equilibrium_data._static_energy(batch, coordinates, origin)
                if static
                else physics.energy(batch, coordinates).sum()
            )
            (gradient,) = torch.autograd.grad(energy, coordinates, create_graph=True)
            mismatch = float((gradient.detach() - native).abs().max())
            row["base_gradient_max_error"] = mismatch
            if mismatch > 1e-10 * max(1.0, norm):
                report["attempts"].append({"stage": "hvp_cg", "reason": "base_gradient_mismatch"})
                break
            direction, row["linear"] = _cg(
                gradient, coordinates, -native, max(tolerance * 0.1, norm * 1e-5), lambda: check_time(cg_deadline)
            )
            if not accept(direction, norm, row):
                report["attempts"].append({"stage": "hvp_cg", "reason": "fresh_residual_line_search_failed"})
                break
    except TimeoutError as error:
        report["attempts"].append({"stage": "hvp_cg", "reason": str(error)})

    residual = float(
        (
            gradient_at(candidate) if time.perf_counter() < deadline else physics.energy_and_grad(batch, candidate)[1]
        ).norm()
    )
    if residual > tolerance and allow_gmres and not static and max_iterations and time.perf_counter() < deadline:
        import numpy as np
        from scipy.sparse.linalg import LinearOperator, gmres

        try:
            for iteration in range(14):
                native = gradient_at(candidate)
                norm = float(native.norm())
                row = {"stage": "native_gmres", "iteration": iteration, "residual": norm}
                report["iterations"].append(row)
                if norm <= tolerance:
                    break

                def product(array):
                    direction = torch.from_numpy(np.asarray(array).copy()).reshape_as(candidate)
                    length = float(direction.norm(dim=-1).max())
                    if length == 0:
                        return np.zeros_like(array)
                    delta = 1e-6 / length
                    return (
                        (
                            (gradient_at(candidate + delta * direction) - gradient_at(candidate - delta * direction))
                            / (2 * delta)
                        )
                        .reshape(-1)
                        .numpy()
                    )

                operator = LinearOperator((candidate.numel(), candidate.numel()), matvec=product, dtype=np.float64)
                solution, info = gmres(
                    operator, -native.reshape(-1).numpy(), rtol=1e-5, atol=tolerance * 0.1, restart=40, maxiter=3
                )
                row["gmres_info"] = int(info)
                if not accept(torch.from_numpy(solution).reshape_as(candidate), norm, row):
                    report["attempts"].append({"stage": "native_gmres", "reason": "fresh_residual_line_search_failed"})
                    break
        except TimeoutError as error:
            report["attempts"].append({"stage": "native_gmres", "reason": str(error)})
    # The final check runs even after the solve deadline. It is one native pass.
    if static:
        values = candidate.detach().requires_grad_(True)
        energy = equilibrium_data._static_energy(batch, values, origin)
        residual = float(torch.autograd.grad(energy, values)[0].norm())
    else:
        residual = float(physics.energy_and_grad(batch, candidate)[1].norm())
    report.update(
        residual=residual,
        physical_fields_unchanged=fixed == _fixed_digest(batch),
        positive_cells=equilibrium_data._positive_deformation(batch, candidate),
        seconds=time.perf_counter() - start,
    )
    report["certified"] = (
        math.isfinite(residual)
        and residual <= tolerance
        and report["positive_cells"]
        and report["physical_fields_unchanged"]
    )
    report["reason"] = "fresh_residual_certified" if report["certified"] else "native_residual_not_converged"
    return candidate.detach(), report


def build_initial(spec, *, device="cpu", dtype=torch.float32, max_seconds=10):
    """Build one independent supported start, including native face placement."""
    spec = TrajectorySpec(**spec) if isinstance(spec, dict) else spec
    batch = equilibrium_data._batch(spec, dtype=torch.float64)
    report = {"start": spec.start, "static_stability_qualified": False, "physics_policy": _physics_policy()}
    try:
        if spec.start == "balanced":
            load = physics.corner_mass(batch)[:, None] * batch.material.g[batch.corner_obj]
            tolerance = 1e-10 + 1e-8 * float(load.norm())
            position, solve = solve_native(
                batch, tolerance=tolerance, max_seconds=max_seconds, static=True, allow_gmres=False
            )
            report["solve"] = solve
            batch.X, batch.X_prev = position.clone(), position.clone()
            batch.V.zero_()
            Step(None).prepare(batch, batch.active)
            report["native_float64"] = _native_certificate(batch, position)
            if not solve["certified"] or report["native_float64"]["residual"] > tolerance:
                raise equilibrium_data.EquilibriumSolveError("initial_static_solve_failed", report)
        else:
            cr, sr, cp, sp = math.cos(spec.roll), math.sin(spec.roll), math.cos(spec.pitch), math.sin(spec.pitch)
            roll = torch.tensor([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=torch.float64)
            pitch = torch.tensor([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
            position = batch.X @ (pitch @ roll).T
            position[:, 1] += 0.5 - 1e-4 - position[batch.sample_corners].mean(1)[:, 1].min()
        result = equilibrium_data._batch(spec, device=device, dtype=dtype)
        result.X = position.to(device=device, dtype=dtype).clone()
        result.X_prev = result.X.clone()
        result.V.zero_()
        Step(None).prepare(result, result.active)
        gap = contact._geometry(result, result.X, result.pairs)[3]
        report["active_initial_contacts"] = int(((gap < 0.5) & result.pairs.valid).sum())
        if report["active_initial_contacts"] == 0:
            result.release()
            raise equilibrium_data.EquilibriumSolveError("initial_support_missing", report)
        return result, report
    finally:
        batch.release()


def capture_observation(batch, spec, *, split, driver, physical_step):
    """Copy one observed objective and actual query history to CPU storage."""
    spec = asdict(spec) if is_dataclass(spec) else copy.deepcopy(spec)
    return {
        "schema": SCHEMA,
        "id": f"{split}:{spec['seed']}:{driver}:{physical_step}",
        "split": split,
        "physics_policy": _physics_policy(),
        "snapshot_revision": 2,
        "source_draw_id": f"{split}:{spec['seed']}",
        "spec": spec,
        "driver": driver,
        "physical_step": physical_step,
        "physical_time_s": (physical_step - 1) * spec["dt"],
        "body_count": batch.O,
        "physical_fields": {name: _move(getattr(batch, name)) for name in PHYSICAL_FIELDS},
        "prepared_fields": {name: _move(getattr(batch, name)) for name in PREPARED_FIELDS},
        "hex_constants": {name: _move(value) for name, value in vars(batch.hc).items()},
        "geometry_fields": {name: _move(getattr(batch, name)) for name in GEOMETRY_FIELDS},
        "observed_query": {name: _move(getattr(batch, name)) for name in QUERY_FIELDS},
        "observed_native": {"energy": _move(batch.E), "gradient": _move(batch.gX)},
        "material": _move(batch.material),
        "scene": _move(batch.scene),
        "pairs": _move(batch.pairs),
        "velocity_rms_cells_step": float(batch.V.square().sum(-1).mean().sqrt()),
    }


def _restore(record, step, device, dtype):
    if record.get("schema") != SCHEMA or record.get("body_count") != 1:
        raise ValueError("expected one independent trajectory body")
    if record.get("physics_policy") != _physics_policy():
        raise ValueError("recorded physics policy differs from the active policy")
    batch = equilibrium_data._batch(TrajectorySpec(**record["spec"]), device=device, dtype=dtype)
    for name, value in record.get("geometry_fields", {}).items():
        expected = _move(value, device=device, dtype=dtype)
        if not torch.equal(getattr(batch, name), expected):
            batch.release()
            raise ValueError(f"captured geometry differs from its fixed source spec: {name}")
    batch.hc = copy.copy(batch.hc)
    for name, value in record["hex_constants"].items():
        setattr(batch.hc, name, _move(value, device=device, dtype=dtype))
    for name in ("material", "scene"):
        setattr(batch, name, _move(record[name], device=device, dtype=dtype))
    for name in ("X", "X_prev", "V"):
        setattr(batch, name, _move(record["physical_fields"][name], device=device, dtype=dtype))
    step.prepare(batch, batch.active)
    for name, value in record["physical_fields"].items():
        setattr(batch, name, _move(value, device=device, dtype=dtype))
    batch.pairs = _move(record["pairs"], device=device, dtype=dtype)
    for name, value in record["prepared_fields"].items():
        setattr(batch, name, _move(value, device=device, dtype=dtype))
    for name, value in record["observed_query"].items():
        setattr(batch, name, _move(value, device=device, dtype=dtype))
    batch.E = _move(record["observed_native"]["energy"], device=device, dtype=dtype)
    batch.gX = _move(record["observed_native"]["gradient"], device=device, dtype=dtype)
    return batch


def solve_observation(record, *, max_seconds=10):
    """Return a target attempt, including every failed solver certificate."""
    batch = _restore(record, Step(None), "cpu", torch.float64)
    try:
        initial = float(physics.energy_and_grad(batch, batch.Y)[1].norm())
        target, report = solve_native(batch, tolerance=1e-10 + 1e-8 * initial, max_seconds=max_seconds)
        report["native_float64"] = _native_certificate(batch, target)
        rounded = _restore(record, Step(None), "cpu", torch.float32)
        try:
            report["native_float32"] = _native_certificate(rounded, target.float())
        finally:
            rounded.release()
        gap = contact._geometry(batch, target, batch.pairs)[3]
        report["nearest_contact_boundary_cells"] = (
            float((gap[batch.pairs.valid] - 0.5).abs().min()) if bool(batch.pairs.valid.any()) else None
        )
        report["static_stability_qualified"] = False
        report["physics_policy"] = _physics_policy()
        report["native_float64"]["field_precision"] = "captured float32 tensors promoted without recomputation"
        return record | {"target_positions": target, "certificate": report}
    finally:
        batch.release()


def build_trajectory_query(
    record,
    step,
    *,
    device="cpu",
    dtype=torch.float32,
    query_kind="predictor",
    perturbation_rms=0.001,
    perturbation_mode="noise",
    seed=0,
    history=False,
    active_body=None,
):
    """Restore the observed objective and build one supervised query.

    Predictor uses the captured native history exactly. Other candidates can
    start without history or use a consistent prior query at the captured
    candidate. Physical fields and contact anchors never follow the target.
    """
    if not record.get("certificate", {}).get("certified", False):
        raise ValueError("an uncertified trajectory target cannot enter training")
    if query_kind not in ("predictor", "equilibrium", "perturbed") or active_body not in (None, 0):
        raise ValueError("invalid trajectory query selection")
    if (
        perturbation_mode not in ("tangent", "rotation", "noise")
        or not math.isfinite(perturbation_rms)
        or perturbation_rms < 0
    ):
        raise ValueError("invalid candidate perturbation")
    batch = _restore(record, step, device, dtype)
    try:
        target = record["target_positions"].to(device=device, dtype=dtype).clone()
        certificate = _native_certificate(batch, target)
        if not certificate["finite"] or not certificate["positive_cells"]:
            raise ValueError("the trajectory target is invalid")
        exact = certificate["residual"] <= record["certificate"]["tolerance"]
        if dtype == torch.float64 and not exact:
            raise ValueError("the trajectory target failed its fresh native certificate")
        metadata = {
            "schema": SCHEMA,
            "state_id": record["id"],
            "body_count": 1,
            "query_kind": query_kind,
            "driver": record["driver"],
            "physical_step": record["physical_step"],
            "target_native_residual": [certificate["residual"]],
            "target_native_residual_n": [certificate["residual_n"]],
            "certified_float64": exact if dtype == torch.float64 else None,
            "history_source": "observed_native_history" if query_kind == "predictor" else "none",
        }
        if query_kind != "predictor":
            prior = batch.x.clone()
            batch.x = target.clone()
            if query_kind == "perturbed":
                noise, _ = _field(target, batch.pinned, perturbation_mode, perturbation_rms, seed)
                batch.x += noise
            batch.hist_valid.zero_()
            batch.hist_grad.zero_()
            batch.hist_update.zero_()
            if history:
                _, gradient = physics.energy_and_grad(batch, prior)
                batch.hist_grad = (
                    2 * hx.modes(gradient[batch.cells], batch.hc)
                    if step.gradient_input == "local"
                    else step.fusion.project_gradient(batch, gradient)
                )
                batch.hist_update = hx.modes((batch.x - prior)[batch.cells], batch.hc)
                batch.hist_valid.fill_(True)
                metadata.update(history_source="recomputed_observed_candidate", history_candidate=prior)
        if not equilibrium_data._positive_deformation(batch, batch.x):
            raise ValueError("the candidate perturbation inverted a cell")
        batch.E, batch.gX = physics.energy_and_grad(batch, batch.x)
        if query_kind == "predictor":
            expected_energy = record["observed_native"]["energy"].to(batch.E)
            expected_gradient = record["observed_native"]["gradient"].to(batch.gX)
            metadata["replay_native_energy_max_abs_error"] = float((batch.E - expected_energy).abs().max())
            metadata["replay_native_gradient_max_abs_error"] = float((batch.gX - expected_gradient).abs().max())
            batch.E, batch.gX = expected_energy.clone(), expected_gradient.clone()
            metadata["query_derivative_source"] = "captured_native_driver_input; fresh native audit reported separately"
        return batch, target, metadata
    except Exception:
        batch.release()
        raise


def draw_specs(count, *, seed, split):
    """Fix independent source draws before collection or target solving."""
    if count <= 0 or count % 2 or split not in ("train", "heldout"):
        raise ValueError("each split needs a positive even draw count")
    rng = random.Random(seed)
    result = []
    for index in range(count):
        start = "balanced" if index % 2 == 0 else "undeformed"
        spec = TrajectorySpec(
            seed=seed * 10000 + index,
            cell_counts=rng.choice(BOXES),
            E=10 ** rng.uniform(4, 7),
            nu=rng.uniform(0.25, 0.45),
            rho=rng.uniform(700, 1400),
            eta=10 ** rng.uniform(math.log10(30), math.log10(200)),
            kappa=10 ** rng.uniform(1, 3),
            beta=(0.0, 0.2, 0.5)[index % 3],
            mu_f=rng.uniform(0.3, 1.0),
            yaw=rng.uniform(-math.pi, math.pi),
            h=rng.uniform(0.02, 0.08),
            start=start,
            roll=(0.0, 0.08, -0.12)[(index // 2) % 3] if start == "undeformed" else 0.0,
            pitch=(0.0, -0.06, 0.04)[(index // 2) % 3] if start == "undeformed" else 0.0,
        )
        result.append(asdict(spec))
    return result


def assemble_dataset(plan, attempts, *, collection_failures=()):
    """Keep every planned objective while exposing only certified targets."""
    by_id = {record["id"]: record for record in attempts}
    failures = {record["id"]: record for record in collection_failures}
    result = {"schema": SCHEMA, "train": [], "heldout": [], "rejected": []}
    certificates = []
    for expected in plan["planned_objectives"]:
        record = by_id.get(expected["id"])
        if record is not None and record.get("certificate", {}).get("certified", False):
            result[expected["split"]].append(record)
            certificates.append({"id": record["id"], "certificate": record["certificate"]})
        else:
            rejected = (
                record if record is not None else failures.get(expected["id"], expected | {"reason": "unobserved"})
            )
            result["rejected"].append(rejected)
    result["manifest"] = {
        "plan": plan,
        "planned_count": len(plan["planned_objectives"]),
        "accepted_count": len(result["train"]) + len(result["heldout"]),
        "rejected_count": len(result["rejected"]),
        "certificates": certificates,
        "rejections": [
            {"id": r["id"], "reason": r.get("reason", r.get("certificate", {}).get("reason"))}
            for r in result["rejected"]
        ],
    }
    return result


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_snapshot():
    from .bench.rest_contact_inputs import source_identity

    root = Path(__file__).resolve().parents[2]
    paths = [str(path.relative_to(root)) for path in sorted((root / "experiments/lido").rglob("*.py"))]
    return source_identity(root, paths)


def _write_json(path, value):
    from .bench.schema import _encode

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_encode(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _make_plan(args):
    if args.train_seed == args.heldout_seed:
        raise ValueError("training and held-out source seeds must differ")
    if not 0 < args.max_solve_seconds <= 10:
        raise ValueError("each target solve must have a positive limit of at most 10 seconds")
    draws = [
        {"split": split, "spec": spec}
        for split, count, seed in (
            ("train", args.train_count, args.train_seed),
            ("heldout", args.heldout_count, args.heldout_seed),
        )
        for spec in draw_specs(count, seed=seed, split=split)
    ]
    drivers = {
        name: {"path": str(path.resolve()), "sha256": _sha256(path)}
        for name, path in (("primary", args.primary), ("v3", args.v3))
    }
    planned = [
        {
            "id": f"{draw['split']}:{draw['spec']['seed']}:{driver}:{step}",
            "split": draw["split"],
            "seed": draw["spec"]["seed"],
            "driver": driver,
            "physical_step": step,
        }
        for draw in draws
        for driver in drivers
        for step in CAPTURE_STEPS
    ]
    plan = {
        "schema": SCHEMA,
        "draws": draws,
        "drivers": drivers,
        "queries_per_step": 8,
        "capture_steps": list(CAPTURE_STEPS),
        "planned_objectives": planned,
        "source_sha256": _sha256(Path(__file__)),
        "source_snapshot": _source_snapshot(),
        "train_seed": args.train_seed,
        "heldout_seed": args.heldout_seed,
        "max_solve_seconds": args.max_solve_seconds,
        "global_solve_seconds": 1200,
        "cpu_workers": args.workers,
        "cpu_threads_per_worker": 2,
        "physics_policy": _physics_policy() | {"deterministic": True},
        "replay_rule": REPLAY_RULE,
        "selection": "fixed before collection; no replacement draws",
        "objective": "all captured physical, material, hex, prepared and contact tensors promoted to float64",
    }
    args.out.mkdir(parents=True, exist_ok=False)
    _write_json(args.out / "plan.json", plan)
    print(json.dumps({"draws": len(draws), "planned_objectives": len(planned)}), flush=True)


def _query_with_inputs(step, batch):
    """Capture both learned modules' tensor inputs for an exact replay check."""
    inputs = {}

    def collect(name, value):
        if isinstance(value, torch.Tensor):
            inputs[name] = value.detach().clone()
        elif is_dataclass(value):
            for field in fields(value):
                collect(f"{name}.{field.name}", getattr(value, field.name))
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                collect(f"{name}.{index}", item)

    hooks = [step.net.register_forward_pre_hook(lambda _module, args: collect("network", args))]
    translation = getattr(step.net, "translation", None)
    if translation is not None:
        hooks.append(translation.register_forward_pre_hook(lambda _module, args: collect("translation", args)))
    try:
        return step.query(batch), inputs
    finally:
        for hook in hooks:
            hook.remove()


def _bounded_difference(reference, actual, repeats, *, kind):
    """Bound replay error by measured repeats and a fixed dtype-scaled cap."""
    eps = torch.finfo(reference.dtype).eps
    magnitude = float(reference.abs().max()) if reference.numel() else 0.0
    scale = 1.0 if kind == "position" else max(1.0 if kind == "native" else 1e-3, magnitude)
    denominator = reference.abs().clamp_min(eps * scale)

    def errors(value):
        delta = (value - reference).abs()
        return (float(delta.max()), float((delta / denominator).max())) if delta.numel() else (0.0, 0.0)

    absolute, relative = errors(actual)
    repeated = [errors(value) for value in repeats]
    repeat_max = max(pair[0] for pair in repeated)
    hard_cap = 8 * eps * scale
    bound = min(hard_cap, repeat_max + 2 * eps * scale)
    finite = all(math.isfinite(value) for value in (absolute, relative, repeat_max))
    return {
        "max_abs_error": absolute,
        "max_relative_error": relative,
        "repeat_max_abs_error": repeat_max,
        "repeat_max_relative_error": max(pair[1] for pair in repeated),
        "eps": eps,
        "scale": scale,
        "hard_cap": hard_cap,
        "bound": bound,
        "accepted": finite and repeat_max <= hard_cap and absolute <= bound,
    }


def _replay_check(step, original, observed, output, inputs=None):
    restored = _restore(observed, step, original.device, original.x.dtype)
    try:
        fresh_energy, fresh_gradient = physics.energy_and_grad(restored, restored.x)
        repeated = [_query_with_inputs(step, original) for _ in range(REPLAY_RULE["repeat_queries"])]
        original_repeat, original_inputs = repeated[0]
        if inputs is None:
            inputs = original_inputs
        replay, replay_inputs = _query_with_inputs(step, restored)
        same_native = [physics.energy_and_grad(original, original.x) for _ in repeated]
        after_native = [physics.energy_and_grad(original, replay.cand_after) for _ in repeated]
        check = {
            "native_energy_max_abs_error": float((fresh_energy - original.E).abs().max()),
            "native_gradient_max_abs_error": float((fresh_gradient - original.gX).abs().max()),
            "query_max_abs_error": {},
            "query_equal": True,
            "same_batch_repeat_equal": True,
            "physical_fields_equal": _fixed_digest(restored) == _fixed_digest(original),
            "query_fields_equal": all(
                torch.equal(getattr(restored, name), getattr(original, name)) for name in QUERY_FIELDS
            ),
            "features_equal": inputs.keys() == replay_inputs.keys()
            and all(torch.equal(value, replay_inputs[name]) for name, value in inputs.items()),
            "native_equal": torch.equal(restored.E, original.E) and torch.equal(restored.gX, original.gX),
            "stored_native_equal": torch.equal(restored.E, observed["observed_native"]["energy"].to(restored.E))
            and torch.equal(restored.gX, observed["observed_native"]["gradient"].to(restored.gX)),
            "atol": 0.0,
            "rtol": 0.0,
        }
        for name in ("proposed_modes", "centroid_target", "cand_after", "E_after", "gX_after"):
            expected, actual = getattr(output, name), getattr(replay, name)
            check["query_max_abs_error"][name] = float((actual - expected).abs().max())
            check["query_equal"] &= torch.equal(actual, expected)
            check["same_batch_repeat_equal"] &= torch.equal(getattr(original_repeat, name), expected)
        direct = [
            name for name, value in inputs.items() if name.startswith("network.") or not value.is_floating_point()
        ]
        check["direct_features_equal"] = inputs.keys() == replay_inputs.keys() and all(
            torch.equal(inputs[name], replay_inputs[name])
            and all(torch.equal(inputs[name], values[name]) for _, values in repeated)
            for name in direct
        )
        evidence = {}
        for name in inputs.keys() - set(direct):
            evidence["inputs." + name] = _bounded_difference(
                inputs[name], replay_inputs[name], [values[name] for _, values in repeated], kind="derived"
            )
        for name in ("proposed_modes", "centroid_target", "cand_after"):
            evidence["output." + name] = _bounded_difference(
                getattr(output, name),
                getattr(replay, name),
                [getattr(result, name) for result, _ in repeated],
                kind="derived" if name == "proposed_modes" else "position",
            )
        for index, name in enumerate(("energy", "gradient")):
            reference = observed["observed_native"][name].to(restored.E if index == 0 else restored.gX)
            evidence["native_before." + name] = _bounded_difference(
                reference,
                fresh_energy if index == 0 else fresh_gradient,
                [pair[index] for pair in same_native],
                kind="native",
            )
            evidence["native_after_same_candidate." + name] = _bounded_difference(
                after_native[0][index],
                replay.E_after if index == 0 else replay.gX_after,
                [pair[index] for pair in after_native],
                kind="native",
            )
        check["numerical_evidence"] = evidence
        check["qualified_replay"] = (
            check["physical_fields_equal"]
            and check["query_fields_equal"]
            and check["direct_features_equal"]
            and all(value["accepted"] for value in evidence.values())
        )
        check["rule"] = REPLAY_RULE["name"]
        check["exact_replay"] = all(
            check[name]
            for name in (
                "query_equal",
                "same_batch_repeat_equal",
                "physical_fields_equal",
                "query_fields_equal",
                "features_equal",
                "native_equal",
                "stored_native_equal",
            )
        )
        return check
    finally:
        restored.release()


def _commit_trace(step, batch, output):
    """Record the raw proposal and the native commit decision without filtering."""
    before = batch.x.clone()
    rejected = int(batch.rejected.sum())
    determinant = torch.linalg.det(hx.gauss_deformation(output.cand_after[batch.cells], batch.hc))
    row = {
        "proposal_finite": all(
            bool(torch.isfinite(value).all())
            for value in (
                output.cand_after,
                output.E_after,
                output.gX_after,
                output.proposed_modes,
                output.centroid_target,
            )
        ),
        "raw_minimum_gauss_determinant": float(determinant.min()),
        "raw_inverted_gauss_points": int((determinant <= 0).sum()),
        "raw_positive_cells": bool((determinant > 0).all()),
        "input_inverted_cells": int(output.inverted.sum()),
        "scene_accepted": output.scene_accepted,
        "rejected_nonfinite": bool(output.rejected_nonfinite),
    }
    step.commit(batch, output)
    row.update(
        native_rejected_delta=int(batch.rejected.sum()) - rejected,
        committed_unchanged=torch.equal(batch.x, before),
        committed_proposal=torch.equal(batch.x, output.cand_after),
        committed_finite=bool(
            torch.isfinite(batch.x).all() and torch.isfinite(batch.gX).all() and torch.isfinite(batch.E).all()
        ),
    )
    return row


def _initial_states(args):
    """Build all fixed starts on CPU before reserving a collection GPU."""
    plan = json.loads((args.out / "plan.json").read_text())
    if plan["source_sha256"] != _sha256(Path(__file__)):
        raise ValueError("trajectory source changed after the fixed plan")
    if (args.out / "initial.pt").exists():
        raise ValueError("initial states already exist")
    started = time.perf_counter()
    initial, failures = {}, []
    previous_deterministic = physics.DETERMINISTIC
    physics.DETERMINISTIC = True
    try:
        if _physics_policy() != plan["physics_policy"]:
            raise ValueError("initial-state physics policy differs from the plan")
        for draw in plan["draws"]:
            spec = draw["spec"]
            key = spec["seed"]
            try:
                batch, report = build_initial(spec, dtype=torch.float64, max_seconds=plan["max_solve_seconds"])
                initial[key] = {"position": batch.X.clone(), "report": report}
                batch.release()
            except (equilibrium_data.EquilibriumSolveError, RuntimeError, ValueError) as error:
                initial[key] = {"failure": str(error), "diagnostics": getattr(error, "diagnostics", {})}
                failures.extend(
                    expected | {"reason": "initial_state_failed", "error": str(error)}
                    for expected in plan["planned_objectives"]
                    if expected["seed"] == key
                )
            print(json.dumps({"initial_seed": key, "success": "failure" not in initial[key]}), flush=True)
    finally:
        physics.DETERMINISTIC = previous_deterministic
    torch.save(
        {
            "initial": initial,
            "failures": failures,
            "seconds": time.perf_counter() - started,
            "plan_sha256": _sha256(args.out / "plan.json"),
        },
        args.out / "initial.pt",
    )


def _collect(args):
    from .bench.tier_states import load_checkpoint_network

    plan = json.loads((args.out / "plan.json").read_text())
    if plan["source_sha256"] != _sha256(Path(__file__)):
        raise ValueError("trajectory source changed after the fixed plan")
    if (args.out / "observed.pt").exists():
        raise ValueError("observation output already exists")
    prepared = torch.load(args.out / "initial.pt", map_location="cpu", weights_only=False)
    if prepared["plan_sha256"] != _sha256(args.out / "plan.json"):
        raise ValueError("the plan changed after the initial states")
    initial, failures = prepared["initial"], prepared["failures"]
    observations, traces, query_traces, failed_queries = [], [], [], []
    started = time.perf_counter()
    previous_deterministic = physics.DETERMINISTIC
    physics.DETERMINISTIC = True
    try:
        if _physics_policy() != plan["physics_policy"]:
            raise ValueError("collection physics policy differs from the plan")
        for driver, checkpoint in plan["drivers"].items():
            if _sha256(checkpoint["path"]) != checkpoint["sha256"]:
                raise ValueError("driver checkpoint changed after plan")
            net, cfg, step, _ = load_checkpoint_network(checkpoint["path"], args.device)
            net.eval()
            if cfg.inversion_lambda_factor != physics.INVERSION_LAMBDA_FACTOR:
                raise ValueError("driver inversion factor differs from native target solver")
            for draw in plan["draws"]:
                spec, split = draw["spec"], draw["split"]
                if "failure" in initial[spec["seed"]]:
                    continue
                batch = equilibrium_data._batch(TrajectorySpec(**spec), device=args.device, dtype=torch.float32)
                batch.X = initial[spec["seed"]]["position"].to(batch.X).clone()
                batch.X_prev = batch.X.clone()
                batch.V.zero_()
                step.prepare(batch, batch.active)
                completed = set()
                try:
                    for physical_step in range(1, max(plan["capture_steps"]) + 1):
                        record = (
                            capture_observation(batch, spec, split=split, driver=driver, physical_step=physical_step)
                            if physical_step in plan["capture_steps"]
                            else None
                        )
                        with torch.no_grad():
                            for query in range(plan["queries_per_step"]):
                                if query == 0 and record is not None:
                                    output, inputs = _query_with_inputs(step, batch)
                                    record["reconstruction"] = _replay_check(step, batch, record, output, inputs)
                                    if not record["reconstruction"]["qualified_replay"]:
                                        failed_queries.append(
                                            {"reason": "qualified_replay_failed", "observation": record}
                                        )
                                        raise ValueError("captured native query failed the fixed replay qualification")
                                    observations.append(record)
                                    completed.add(record["id"])
                                else:
                                    output = step.query(batch)
                                query_row = {
                                    "split": split,
                                    "seed": spec["seed"],
                                    "driver": driver,
                                    "physical_step": physical_step,
                                    "query": query + 1,
                                    **_commit_trace(step, batch, output),
                                }
                                query_traces.append(query_row)
                                if not query_row["raw_positive_cells"] or not query_row["proposal_finite"]:
                                    failed_queries.append({"trace": query_row, "proposal": _move(output.cand_after)})
                                if not query_row["proposal_finite"] or not query_row["committed_finite"]:
                                    raise ValueError(
                                        f"nonfinite physical rollout at step {physical_step}, query {query + 1}"
                                    )
                            traces.append(
                                {
                                    "split": split,
                                    "seed": spec["seed"],
                                    "driver": driver,
                                    "physical_step": physical_step,
                                    "residual_after8": float(batch.gX.norm()),
                                    "correction_rms_cells": float((batch.x - batch.Y).square().sum(-1).mean().sqrt()),
                                }
                            )
                            step.advance(batch, batch.active)
                except (RuntimeError, ValueError) as error:
                    failures.extend(
                        expected | {"reason": "physical_rollout_failed", "error": str(error)}
                        for expected in plan["planned_objectives"]
                        if expected["seed"] == spec["seed"]
                        and expected["driver"] == driver
                        and expected["id"] not in completed
                    )
                finally:
                    batch.release()
                torch.save(
                    {
                        "plan": plan,
                        "observations": observations,
                        "collection_failures": failures,
                        "initial": initial,
                        "traces": traces,
                        "query_traces": query_traces,
                        "failed_queries": failed_queries,
                    },
                    args.out / "observed.partial.pt",
                )
            if _sha256(checkpoint["path"]) != checkpoint["sha256"]:
                raise ValueError("driver checkpoint changed during collection")
            del step, net
            if torch.device(args.device).type == "cuda":
                torch.cuda.empty_cache()
    finally:
        physics.DETERMINISTIC = previous_deterministic
    data = {
        "plan": plan,
        "observations": observations,
        "collection_failures": failures,
        "initial": initial,
        "traces": traces,
        "query_traces": query_traces,
        "failed_queries": failed_queries,
        "seconds": time.perf_counter() - started,
        "initial_cpu_seconds": prepared["seconds"],
        "source_snapshot_after_collection": _source_snapshot(),
    }
    torch.save(data, args.out / "observed.pt")
    _write_json(
        args.out / "collection.json",
        {
            "observed_count": len(observations),
            "failures": failures,
            "seconds": data["seconds"],
            "query_count": len(query_traces),
            "raw_invalid_query_count": len(failed_queries),
            "native_rejected_queries": sum(r["native_rejected_delta"] for r in query_traces),
            "reconstruction": [{"id": r["id"], **r["reconstruction"]} for r in observations],
        },
    )
    print(json.dumps({"observed": len(observations), "failed": len(failures), "seconds": data["seconds"]}), flush=True)


def _solve_task(record, seconds):
    torch.set_num_threads(2)
    # Each worker owns its physics globals. The public builder never changes them.
    policy = record["physics_policy"]
    physics.DETERMINISTIC = policy["deterministic"]
    physics.USE_WARP = policy["physics_use_warp"]
    physics.INVERSION_LAMBDA_FACTOR = policy["inversion_lambda_factor"]
    contact.USE_WARP = policy["contact_use_warp"]
    contact.USE_WARP_GEOMETRY = policy["contact_use_warp_geometry"]
    try:
        return solve_observation(record, max_seconds=seconds)
    except (RuntimeError, ValueError) as error:
        return record | {"certificate": {"certified": False, "reason": "solver_exception", "error": str(error)}}


def _solve_collected(args):
    import concurrent.futures
    import multiprocessing

    source = torch.load(args.out / "observed.pt", map_location="cpu", weights_only=False)
    plan, attempts = source["plan"], []
    if plan["source_sha256"] != _sha256(Path(__file__)):
        raise ValueError("trajectory source changed after the fixed plan")
    if (args.out / "dataset.pt").exists():
        raise ValueError("the finalized dataset already exists")
    started = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=plan["cpu_workers"], mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        pending = iter(source["observations"])
        futures = {}

        def submit():
            if time.perf_counter() - started + source["initial_cpu_seconds"] >= plan["global_solve_seconds"]:
                return False
            record = next(pending, None)
            if record is None:
                return False
            futures[executor.submit(_solve_task, record, plan["max_solve_seconds"])] = record["id"]
            return True

        for _ in range(plan["cpu_workers"]):
            submit()
        while futures:
            done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                expected = futures.pop(future)
                result = future.result()
                if result["id"] != expected:
                    raise RuntimeError("worker returned a different observation")
                attempts.append(result)
                dataset = assemble_dataset(plan, attempts, collection_failures=source["collection_failures"])
                dataset["manifest"]["seconds"] = time.perf_counter() - started
                torch.save(dataset, args.out / "dataset.partial.pt")
                _write_json(args.out / "progress.json", dataset["manifest"])
                print(
                    json.dumps(
                        {"attempts": len(attempts), "id": expected, "certified": result["certificate"]["certified"]}
                    ),
                    flush=True,
                )
                submit()
    dataset = assemble_dataset(plan, attempts, collection_failures=source["collection_failures"])
    dataset["manifest"].update(
        seconds=time.perf_counter() - started,
        source_observations_sha256=_sha256(args.out / "observed.pt"),
        attempted_count=len(attempts),
        unfinished_count=len(source["observations"]) - len(attempts),
    )
    torch.save(dataset, args.out / "dataset.pt")
    _write_json(args.out / "manifest.json", dataset["manifest"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "initial", "collect", "solve"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--primary", type=Path)
    parser.add_argument("--v3", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--train-count", type=int, default=16)
    parser.add_argument("--heldout-count", type=int, default=4)
    parser.add_argument("--train-seed", type=int, default=791017)
    parser.add_argument("--heldout-seed", type=int, default=801017)
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    parser.add_argument("--max-solve-seconds", type=float, default=10)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "plan":
        if args.primary is None or args.v3 is None:
            parser.error("plan requires the two fixed driver checkpoint paths")
        _make_plan(args)
    elif args.stage == "initial":
        _initial_states(args)
    elif args.stage == "collect":
        _collect(args)
    else:
        _solve_collected(args)


if __name__ == "__main__":
    main()
