# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Generate independent small equilibria for NIO fine-tuning.

Experimental API. Targets use native elasticity, gravity, and plane contact.
The static solve excludes viscosity; it vanishes when the physical step is
rebuilt at the static state. Certification then evaluates the full native
incremental residual with zero velocity, natural inertia, and fresh anchors.
No benchmark state, learned solver trajectory, or artificial force is used.

The initial pilot covers one free, floor-supported, or face-pinned box per
record. It does not cover stacks, ramps, or moving supports.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from . import contact, physics
from . import hex as hx
from .batch import Batch
from .grid import Grid
from .step import Step
from .structs import ContactScene
from .units import force_scale, material_from_si

__all__ = [
    "EquilibriumSolveError",
    "EquilibriumSpec",
    "build_query",
    "generate_dataset",
    "generate_equilibrium",
    "load_records",
    "pilot_specs",
    "save_dataset",
]

Tensor = torch.Tensor
SCHEMA = "nio_independent_equilibrium_v1"


@dataclass(frozen=True)
class EquilibriumSpec:
    """Define one small independent body in SI units. Experimental API."""

    seed: int
    kind: str = "plane"
    cell_counts: tuple[int, int, int] = (2, 1, 2)
    E: float = 1.0e5
    nu: float = 0.3
    rho: float = 1000.0
    eta: float = 50.0
    kappa: float = 30.0
    beta: float = 0.0
    mu_f: float = 0.5
    yaw: float = 0.0
    h: float = 0.04
    dt: float = 1.0 / 300.0

    def __post_init__(self):
        if self.kind not in ("free", "plane", "pinned"):
            raise ValueError("kind must be free, plane, or pinned")
        if len(self.cell_counts) != 3 or any(int(n) != n or n < 1 for n in self.cell_counts):
            raise ValueError("cell_counts must contain three positive integers")
        if math.prod(n + 1 for n in self.cell_counts) > 200:
            raise ValueError("the dense pilot solve supports at most 200 corners")
        values = (self.E, self.nu, self.rho, self.eta, self.kappa, self.beta, self.mu_f, self.yaw, self.h, self.dt)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("material and geometry values must be finite")
        if min(self.E, self.rho, self.h, self.dt) <= 0 or not 0.0 <= self.nu < 0.5:
            raise ValueError("E, rho, h, dt must be positive and nu must be in [0, 0.5)")
        if min(self.eta, self.kappa, self.beta, self.mu_f) < 0 or (self.kind == "plane" and self.kappa == 0):
            raise ValueError("damping and friction must be nonnegative; a plane needs positive contact stiffness")


class EquilibriumSolveError(RuntimeError):
    """Retain the reason and measured residual of a rejected target."""

    def __init__(self, reason: str, diagnostics: dict):
        super().__init__(reason)
        self.diagnostics = diagnostics


def _batch(spec: EquilibriumSpec, *, device="cpu", dtype=torch.float64) -> Batch:
    grid = Grid.build(tuple(spec.cell_counts), pins="zmin_face" if spec.kind == "pinned" else "none", device=device)
    batch = Batch.build([grid], device, dtype)
    batch.material = material_from_si(
        E=spec.E,
        nu=spec.nu,
        rho=spec.rho,
        eta=spec.eta,
        gravity=(0.0, 0.0 if spec.kind == "free" else -9.81, 0.0),
        h=spec.h,
        dt=spec.dt,
        kappa=spec.kappa if spec.kind == "plane" else 0.0,
        beta=spec.beta,
        mu_f=spec.mu_f,
        cell_count=grid.C,
        sample_count=grid.S,
        device=device,
        dtype=dtype,
    )
    zeros = lambda *shape: torch.zeros(*shape, device=device, dtype=dtype)  # noqa: E731
    batch.scene = ContactScene(
        plane_n=torch.tensor([[0.0, 1.0, 0.0]], device=device, dtype=dtype),
        plane_d=zeros(1),
        plane_present=torch.tensor([spec.kind == "plane"], device=device),
        points=zeros(0, 3),
        normals=zeros(0, 3),
        radii=zeros(0),
        point_offsets=torch.zeros(2, device=device, dtype=torch.long),
    )
    c, s = math.cos(spec.yaw), math.sin(spec.yaw)
    rotation = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=device, dtype=dtype)
    position = grid.rest.to(dtype).clone()
    position[:, 0] -= spec.cell_counts[0] / 2
    position[:, 2] -= spec.cell_counts[2] / 2
    position = position @ rotation.T
    position[:, 1] += 0.5 if spec.kind == "plane" else 1.0
    batch.X = position
    batch.X_prev = position.clone()
    batch.V.zero_()
    Step(None).prepare(batch, batch.active)
    return batch


def _static_energy(batch: Batch, x: Tensor, origin: Tensor) -> Tensor:
    elastic, _ = physics.elastic_damping(batch, x)
    load = physics.corner_mass(batch)[:, None] * batch.material.g[batch.corner_obj]
    value = elastic.sum() - (load * (x - origin)).sum()
    if batch.pairs.count:
        normal, _, _ = contact.pair_energies(batch, x, batch.pairs)
        value = value + normal.masked_fill(~batch.pairs.valid, 0.0).sum()
    return value


def _positive_deformation(batch: Batch, x: Tensor) -> bool:
    gauss = torch.linalg.det(hx.gauss_deformation(x[batch.cells], batch.hc))
    return bool(torch.isfinite(x).all() and torch.isfinite(gauss).all() and (gauss > 0).all())


def _static_solve(batch: Batch, *, max_iterations: int, tolerance: float) -> tuple[Tensor, int]:
    origin = batch.X.detach().clone()
    free = (~batch.pinned).nonzero().flatten()
    coordinates = origin[free].reshape(-1).clone()
    if max_iterations > 0 and batch.pairs.count and not bool(batch.pinned.any()):
        # Start inside the active normal-contact branch. The exact-touch state
        # has zero contact curvature, leaving unsupported rigid modes in Newton.
        weight = -(physics.corner_mass(batch)[:, None] * batch.material.g[batch.corner_obj]).sum(0)[1]
        stiffness = batch.material.ke[batch.pairs.obj][batch.pairs.valid].sum()
        coordinates = coordinates.reshape(-1, 3)
        coordinates[:, 1] -= weight / stiffness
        coordinates = coordinates.reshape(-1)

    def expand(values):
        return origin.index_copy(0, free, values.reshape(-1, 3))

    def objective(values):
        return _static_energy(batch, expand(values), origin)

    for iteration in range(max_iterations + 1):
        current = coordinates.detach().requires_grad_(True)
        value = objective(current)
        (gradient,) = torch.autograd.grad(value, current)
        residual = float(gradient.norm())
        if math.isfinite(residual) and residual <= tolerance:
            return expand(coordinates).detach(), iteration
        if iteration == max_iterations or not math.isfinite(residual):
            raise EquilibriumSolveError(
                "static_residual_not_converged", {"iterations": iteration, "residual": residual}
            )
        hessian = torch.autograd.functional.hessian(objective, coordinates, vectorize=True)
        eigenvalues, vectors = torch.linalg.eigh(0.5 * (hessian + hessian.T))
        floor = max(float(eigenvalues.abs().max()) * 1.0e-10, 1.0e-12)
        inverse = torch.where(eigenvalues.abs() > floor, eigenvalues.reciprocal(), 0.0)
        direction = -(vectors @ ((vectors.T @ gradient) * inverse))
        largest = float(direction.reshape(-1, 3).norm(dim=-1).max())
        if largest > 0.25:
            direction = direction * (0.25 / largest)
        accepted = False
        for exponent in range(24):
            scale = 0.5**exponent
            trial = coordinates + scale * direction
            if not _positive_deformation(batch, expand(trial)):
                continue
            if batch.pairs.count and float(expand(trial)[:, 1].min()) < 0.0:
                continue
            trial_input = trial.detach().requires_grad_(True)
            trial_value = objective(trial_input)
            (trial_gradient,) = torch.autograd.grad(trial_value, trial_input)
            trial_residual = float(trial_gradient.norm())
            # Solve native force balance directly. A contact-clearance fixture
            # may have neutral rigid modes, so an SPD clamp is not a root solve.
            if math.isfinite(trial_residual) and trial_residual < residual:
                coordinates = trial.detach()
                accepted = True
                break
        if not accepted:
            raise EquilibriumSolveError("static_line_search_failed", {"iterations": iteration, "residual": residual})
    raise AssertionError("unreachable")


def generate_equilibrium(
    spec: EquilibriumSpec,
    *,
    max_iterations: int = 40,
    absolute_tolerance: float = 1.0e-10,
    relative_tolerance: float = 1.0e-8,
) -> dict:
    """Solve and certify one static body with natural physical-step data.

    The CPU float64 solve is independent of all network weights. Failure
    raises EquilibriumSolveError and never produces an accepted record.
    Residual norms use normalized force units; SI values are also recorded.
    """
    if max_iterations < 0 or absolute_tolerance <= 0 or relative_tolerance < 0:
        raise ValueError("invalid iteration or residual tolerance")
    batch = _batch(spec)
    try:
        initial = batch.X.clone()
        load = physics.corner_mass(batch)[:, None] * batch.material.g[batch.corner_obj]
        load_norm = float(load.masked_fill(batch.pinned[:, None], 0.0).norm())
        tolerance = absolute_tolerance + relative_tolerance * load_norm
        target, iterations = _static_solve(batch, max_iterations=max_iterations, tolerance=tolerance)
        batch.X = target.clone()
        batch.X_prev = target.clone()
        batch.V.zero_()
        Step(None).prepare(batch, batch.active)
        energy, gradient = physics.energy_and_grad(batch, target)
        residual = float(gradient.norm())
        certified = math.isfinite(residual) and residual <= tolerance and _positive_deformation(batch, target)
        certificate = {
            "certified": certified,
            "solver": "native_static_dense_newton_float64",
            "iterations": iterations,
            "native_residual": residual,
            "native_residual_n": residual * float(force_scale(batch.material)[0]),
            "load_norm": load_norm,
            "residual_tolerance": tolerance,
            "absolute_tolerance": absolute_tolerance,
            "relative_tolerance": relative_tolerance,
            "native_energy": float(energy.sum()),
            "contact_pairs": batch.pairs.count,
            "minimum_gauss_determinant": float(
                torch.linalg.det(hx.gauss_deformation(target[batch.cells], batch.hc)).min()
            ),
        }
        if not certified:
            raise EquilibriumSolveError("native_equilibrium_certificate_failed", certificate)
        free = (~batch.pinned).nonzero().flatten()

        def static_free_energy(values):
            return _static_energy(batch, target.index_copy(0, free, values.reshape(-1, 3)), target)

        hessian = torch.autograd.functional.hessian(static_free_energy, target[free].reshape(-1), vectorize=True)
        spectrum = torch.linalg.eigvalsh(0.5 * (hessian + hessian.T))
        # Backward-error allowance for this dense symmetric eigensolve. It
        # scales with dimension and matrix norm, not with a scene pass limit.
        tangent_roundoff = (
            256 * torch.finfo(torch.float64).eps * hessian.shape[0] * max(1.0, float(spectrum.abs().max()))
        )
        certificate.update(
            {
                "static_tangent_minimum_eigenvalue": float(spectrum.min()),
                "static_tangent_roundoff": tangent_roundoff,
                "static_tangent_nullity": int((spectrum.abs() <= tangent_roundoff).sum()),
            }
        )
        if float(spectrum.min()) < -tangent_roundoff:
            certificate["certified"] = False
            raise EquilibriumSolveError("static_tangent_not_stable", certificate)
        return {
            "schema": SCHEMA,
            "spec": asdict(spec),
            "initial_positions": initial,
            "target_positions": target,
            "certificate": certificate,
        }
    finally:
        batch.release()


def _noise(batch: Batch, rms: float, generator: torch.Generator) -> Tensor:
    values = torch.randn(batch.x.shape, generator=generator, dtype=torch.float64).to(batch.x)
    values = values.masked_fill(batch.pinned[:, None], 0.0)
    norm = values.square().sum(-1)[~batch.pinned].mean().sqrt()
    return values * (rms / norm.clamp_min(torch.finfo(values.dtype).tiny))


def build_query(
    record: dict,
    step: Step,
    *,
    device="cpu",
    dtype=torch.float32,
    query_kind: str = "equilibrium",
    perturbation_rms: float = 0.001,
    seed: int | None = None,
    history: bool = False,
) -> tuple[Batch, Tensor, dict]:
    """Rebuild a query and target without changing its physical objective.

    ``equilibrium`` starts at the certified target. ``predictor`` starts at
    the natural inertial target. ``perturbed`` adds seeded corner noise to
    the query alone. A true history describes a previous valid candidate's
    native residual and the transition from it to the current candidate.
    Target residuals are recomputed and reported in the requested dtype.
    """
    if record.get("schema") != SCHEMA or not record.get("certificate", {}).get("certified", False):
        raise ValueError("a certified independent equilibrium record is required")
    if query_kind not in ("equilibrium", "perturbed", "predictor") or perturbation_rms < 0:
        raise ValueError("invalid query kind or perturbation RMS")
    spec = EquilibriumSpec(**record["spec"])
    batch = _batch(spec, device=device, dtype=dtype)
    try:
        target = record["target_positions"].to(device=device, dtype=dtype).clone()
        if target.shape != batch.X.shape or not _positive_deformation(batch, target):
            raise ValueError("invalid target positions")
        batch.X = target.clone()
        batch.X_prev = target.clone()
        batch.V.zero_()
        # No generator is supplied: the training Step's optional augmenter
        # cannot replace the requested equilibrium or predictor candidate.
        step.prepare(batch, batch.active)
        _, target_gradient = physics.energy_and_grad(batch, target)
        generator = torch.Generator().manual_seed(spec.seed if seed is None else seed)
        candidate = batch.Y.clone() if query_kind == "predictor" else target.clone()
        if query_kind == "perturbed":
            candidate = candidate + _noise(batch, perturbation_rms, generator)
        if not _positive_deformation(batch, candidate):
            raise ValueError("the query perturbation inverted a cell")
        batch.x = candidate
        metadata = {
            "seed": spec.seed,
            "kind": spec.kind,
            "query_kind": query_kind,
            "target_dtype": str(dtype),
            "target_native_residual": float(target_gradient.norm()),
            "target_native_residual_n": float(target_gradient.norm()) * float(force_scale(batch.material)[0]),
            "source_certificate": dict(record["certificate"]),
        }
        if history:
            prior = candidate + _noise(batch, max(perturbation_rms, 1.0e-4), generator)
            if not _positive_deformation(batch, prior):
                raise ValueError("the history perturbation inverted a cell")
            _, prior_gradient = physics.energy_and_grad(batch, prior)
            if step.gradient_input == "local":
                batch.hist_grad = 2.0 * hx.modes(prior_gradient[batch.cells], batch.hc)
            else:
                batch.hist_grad = step.fusion.project_gradient(batch, prior_gradient)
            batch.hist_update = hx.modes((candidate - prior)[batch.cells], batch.hc)
            batch.hist_valid.fill_(True)
            metadata["history_candidate"] = prior.detach().clone()
        batch.E, batch.gX = physics.energy_and_grad(batch, candidate)
        return batch, target, metadata
    except Exception:
        batch.release()
        raise


def generate_dataset(specs: list[EquilibriumSpec], **solve_options) -> dict:
    """Keep every certified target and every failed solve in a separate row."""
    records, rejected = [], []
    for spec in specs:
        try:
            records.append(generate_equilibrium(spec, **solve_options))
        except EquilibriumSolveError as error:
            rejected.append({"spec": asdict(spec), "reason": str(error), "diagnostics": error.diagnostics})
    return {"schema": SCHEMA, "records": records, "rejected": rejected, "requested": len(specs)}


def save_dataset(dataset: dict, path: str | Path) -> None:
    """Save tensors separately from a small human-readable certificate manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, path)
    manifest = {
        **dataset,
        "records": [{"spec": r["spec"], "certificate": r["certificate"]} for r in dataset["records"]],
    }
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_records(path: str | Path) -> list[dict]:
    """Read certified records without loading executable Python objects."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("schema") != SCHEMA or any(not r["certificate"]["certified"] for r in data["records"]):
        raise ValueError("dataset contains an unsupported or uncertified record")
    return data["records"]


def pilot_specs(count: int, *, seed: int) -> list[EquilibriumSpec]:
    """Draw independent small boxes over three decades of elastic stiffness."""
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    specs = []
    for index in range(count):
        kind = ("free", "plane", "pinned")[index % 3]
        specs.append(
            EquilibriumSpec(
                seed=seed + index,
                kind=kind,
                cell_counts=rng.choice(((2, 1, 2), (2, 2, 2)))
                if kind == "plane"
                else rng.choice(((1, 1, 1), (1, 2, 1), (2, 1, 1), (1, 1, 2))),
                E=10 ** (4.0 + 3.0 * (index + rng.random()) / count),
                nu=rng.uniform(0.25, 0.45),
                rho=10 ** rng.uniform(2.7, 3.3),
                eta=10 ** rng.uniform(1.0, 2.5),
                kappa=10 ** rng.uniform(1.0, 2.0),
                mu_f=rng.uniform(0.1, 0.8),
                yaw=rng.uniform(-math.pi, math.pi),
                h=rng.uniform(0.025, 0.06),
            )
        )
    return specs


def main() -> None:
    """Generate a recorded CPU pilot from a spec list or independent seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--specs", type=Path)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--seed", type=int, default=171000)
    parser.add_argument("--max-iterations", type=int, default=40)
    args = parser.parse_args()
    specs = (
        [EquilibriumSpec(**value) for value in json.loads(args.specs.read_text())]
        if args.specs is not None
        else pilot_specs(args.count, seed=args.seed)
    )
    dataset = generate_dataset(specs, max_iterations=args.max_iterations)
    save_dataset(dataset, args.output)
    print(
        json.dumps(
            {"requested": len(specs), "certified": len(dataset["records"]), "rejected": len(dataset["rejected"])}
        )
    )


if __name__ == "__main__":
    main()
