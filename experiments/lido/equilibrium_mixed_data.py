# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent separated equilibria in one shared NIO attention scene.

Every body uses the same cell size, time step, gravity regime, and energy
unit. Native contact detection remains enabled. The bodies are separated,
so their independent certified targets remain valid together. This data
tests global attention coupling. It does not cover body-contact support.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, replace
from pathlib import Path

import torch

from . import equilibrium_data, physics
from . import hex as hx
from .batch import Batch
from .equilibrium_data import EquilibriumSolveError, EquilibriumSpec
from .grid import Grid
from .step import Step
from .structs import ContactScene, Material
from .units import force_scale, lame, material_from_si, reference_modulus

__all__ = ["build_mixed_query", "generate_mixed_dataset"]

SCHEMA = "nio_independent_mixed_equilibrium_v2"


def _body_noise(batch, body, rms, generator):
    selected = (batch.corner_obj == body) & ~batch.pinned
    noise = torch.zeros_like(batch.x)
    values = torch.randn((int(selected.sum()), 3), generator=generator, dtype=torch.float64).to(batch.x)
    values = values * (rms / values.square().sum(-1).mean().sqrt().clamp_min(torch.finfo(values.dtype).tiny))
    noise[selected] = values
    return noise


def build_mixed_query(
    records: list[dict],
    step: Step,
    *,
    device="cpu",
    dtype=torch.float32,
    query_kind: str = "equilibrium",
    active_body: int = 0,
    perturbation_rms: float = 0.001,
    seed: int = 0,
    history: bool = False,
) -> tuple[Batch, torch.Tensor, dict]:
    """Build one shared scene and alter at most one body's query candidate.

    The caller owns the returned batch and must release it. Records must
    share h and dt. A float64 rebuild certifies each body's native residual
    in the common unit. Float32 rebuilds report their measured residuals;
    they do not claim exact equilibrium. History uses true native residuals
    at prior candidates with the same physical objective and anchors.
    """
    if len(records) < 2:
        raise ValueError("a mixed query needs at least two certified bodies")
    if any(
        r.get("schema") != equilibrium_data.SCHEMA or not r.get("certificate", {}).get("certified") for r in records
    ):
        raise ValueError("every mixed-body source must be a certified independent record")
    specs = [EquilibriumSpec(**r["spec"]) for r in records]
    if len({(s.h, s.dt) for s in specs}) != 1:
        raise ValueError("mixed bodies need the same h and dt; regenerate their equilibria")
    if len({s.kind == "free" for s in specs}) != 1:
        raise ValueError("mixed bodies must use one gravity regime")
    if query_kind not in ("equilibrium", "perturbed", "predictor") or not 0 <= active_body < len(records):
        raise ValueError("invalid mixed query kind or active body")
    if not math.isfinite(perturbation_rms) or perturbation_rms < 0:
        raise ValueError("perturbation RMS must be finite and nonnegative")
    grids = [
        Grid.build(tuple(s.cell_counts), pins="zmin_face" if s.kind == "pinned" else "none", device=device)
        for s in specs
    ]
    batch = Batch.build(grids, device, dtype)
    try:
        common_mu = reference_modulus([r["spec"] for r in records])
        batch.material = Material.cat(
            [
                material_from_si(
                    E=s.E,
                    nu=s.nu,
                    rho=s.rho,
                    eta=s.eta,
                    gravity=(0.0, 0.0 if s.kind == "free" else -9.81, 0.0),
                    h=s.h,
                    dt=s.dt,
                    kappa=s.kappa if s.kind == "plane" else 0.0,
                    beta=s.beta,
                    mu_f=s.mu_f,
                    cell_count=grid.C,
                    sample_count=grid.S,
                    device=device,
                    dtype=dtype,
                    mu_ref=common_mu,
                )
                for s, grid in zip(specs, grids, strict=True)
            ]
        )
        zero = lambda *shape: torch.zeros(*shape, dtype=dtype, device=device)  # noqa: E731
        batch.scene = ContactScene(
            plane_n=torch.tensor([[0.0, 1.0, 0.0]] * batch.O, dtype=dtype, device=device),
            plane_d=zero(batch.O),
            plane_present=torch.tensor([s.kind == "plane" for s in specs], device=device),
            points=zero(0, 3),
            normals=zero(0, 3),
            radii=zero(0),
            point_offsets=torch.zeros(batch.O + 1, dtype=torch.long, device=device),
        )
        # A square layout limits float32 roundoff at distant world positions.
        source = [r["target_positions"].detach().to(device="cpu", dtype=torch.float64) for r in records]
        side = math.ceil(math.sqrt(batch.O))
        pitch = max(float((x.max(0).values - x.min(0).values)[[0, 2]].max()) for x in source) + 4.0
        placements, posed = [], []
        for body, coordinates in enumerate(source):
            center = 0.5 * (coordinates.max(0).values + coordinates.min(0).values)
            shift = torch.tensor(
                [
                    (body % side - (side - 1) / 2) * pitch - float(center[0]),
                    0.0,
                    (body // side - (side - 1) / 2) * pitch - float(center[2]),
                ],
                dtype=torch.float64,
            )
            placements.append(shift.tolist())
            posed.append(coordinates + shift)
        target = torch.cat(posed).to(device=device, dtype=dtype)
        if target.shape != batch.X.shape or not equilibrium_data._positive_deformation(batch, target):
            raise ValueError("invalid mixed target positions")
        batch.body_contact = True
        batch.X, batch.X_prev = target.clone(), target.clone()
        batch.V.zero_()
        step.prepare(batch, batch.active)
        body_pairs = int(((batch.pairs.kind == 2) & batch.pairs.valid).sum())
        if body_pairs:
            raise EquilibriumSolveError("separated_bodies_have_contact", {"body_contact_pairs": body_pairs})
        _, target_gradient = physics.energy_and_grad(batch, target)
        residual = physics.residual(target_gradient, batch)
        tolerances = torch.tensor(
            [
                r["certificate"]["residual_tolerance"] * lame(s.E, s.nu)[0] / common_mu
                for r, s in zip(records, specs, strict=True)
            ],
            dtype=dtype,
            device=device,
        )
        certified = bool(torch.isfinite(residual).all() and (residual <= tolerances).all())
        metadata = {
            "schema": SCHEMA,
            "source_seeds": [s.seed for s in specs],
            "body_count": batch.O,
            "query_kind": query_kind,
            "active_body": active_body,
            "placements": placements,
            "common_mu_ref": common_mu,
            "target_dtype": str(dtype),
            "target_native_residual": residual.tolist(),
            "target_native_residual_n": (residual * force_scale(batch.material)).tolist(),
            "native_residual_tolerance": tolerances.tolist(),
            "body_contact_pairs": body_pairs,
            "certified_float64": certified if dtype == torch.float64 else None,
        }
        if not bool(torch.isfinite(residual).all()) or (dtype == torch.float64 and not certified):
            raise EquilibriumSolveError("mixed_native_certificate_failed", metadata)
        generator = torch.Generator().manual_seed(seed)
        batch.x = target.clone()
        selected = batch.corner_obj == active_body
        if query_kind == "predictor":
            batch.x[selected] = batch.Y[selected]
        elif query_kind == "perturbed":
            batch.x += _body_noise(batch, active_body, perturbation_rms, generator)
        if not equilibrium_data._positive_deformation(batch, batch.x):
            raise ValueError("the mixed query perturbation inverted a cell")
        if history:
            prior = batch.x.clone()
            for body in range(batch.O):
                prior += _body_noise(batch, body, max(perturbation_rms, 1.0e-4), generator)
            if not equilibrium_data._positive_deformation(batch, prior):
                raise ValueError("the mixed history perturbation inverted a cell")
            _, gradient = physics.energy_and_grad(batch, prior)
            batch.hist_grad = (
                2.0 * hx.modes(gradient[batch.cells], batch.hc)
                if step.gradient_input == "local"
                else step.fusion.project_gradient(batch, gradient)
            )
            batch.hist_update = hx.modes((batch.x - prior)[batch.cells], batch.hc)
            batch.hist_valid.fill_(True)
            metadata["history_candidate"] = prior.detach().clone()
        batch.E, batch.gX = physics.energy_and_grad(batch, batch.x)
        return batch, target, metadata
    except Exception:
        batch.release()
        raise


def generate_mixed_dataset(count: int, *, seed: int, max_iterations: int = 40) -> dict:
    """Generate 2/4/8-body groups with independent native target solves.

    Failed bodies or group certificates reject the complete group. Every
    rejection is retained. The generator never replaces a rejected draw.
    """
    if not 1 <= count <= 10000 or not 0 <= seed < 2**42:
        raise ValueError("count must be in [1, 10000] and seed must be in [0, 2**42)")
    rng = random.Random(seed)
    groups, rejected = [], []
    for index in range(count):
        bodies = (2, 4, 8)[index % 3]
        group_seed = (seed * 10000 + index) * 100
        h = rng.uniform(0.025, 0.06)
        specs = [
            replace(
                s,
                kind="plane" if body % 2 == 0 else "pinned",
                h=h,
                beta=(0.0, 0.05, 0.2, 0.5)[(index + body) % 4],
                cell_counts=((3, 2, 3), (4, 4, 4), (5, 3, 4))[index % 3]
                if body == 0
                else rng.choice(((2, 1, 2), (2, 2, 2), (3, 2, 2)))
                if body % 2 == 0
                else rng.choice(((1, 1, 2), (2, 2, 2), (3, 2, 2))),
            )
            for body, s in enumerate(equilibrium_data.pilot_specs(bodies, seed=group_seed))
        ]
        rng.shuffle(specs)
        solved = equilibrium_data.generate_dataset(specs, max_iterations=max_iterations)
        if solved["rejected"]:
            rejected.append(
                {
                    "index": index,
                    "seed": group_seed,
                    "specs": [asdict(s) for s in specs],
                    "body_rejected": solved["rejected"],
                }
            )
            continue
        records = solved["records"]
        try:
            batch, _, certificate = build_mixed_query(records, Step(None), dtype=torch.float64)
            batch.release()
            batch, _, rounded = build_mixed_query(records, Step(None), dtype=torch.float32)
            batch.release()
        except EquilibriumSolveError as error:
            rejected.append(
                {
                    "index": index,
                    "seed": group_seed,
                    "specs": [asdict(s) for s in specs],
                    "reason": str(error),
                    "diagnostics": error.diagnostics,
                }
            )
            continue
        certificate["native_residual_float32_cpu"] = rounded["target_native_residual"]
        certificate["native_residual_float32_cpu_n"] = rounded["target_native_residual_n"]
        groups.append({"schema": SCHEMA, "seed": group_seed, "records": records, "certificate": certificate})
    return {"schema": SCHEMA, "groups": groups, "rejected": rejected, "requested": count, "seed": seed}


def main() -> None:
    """Write a separate mixed-body dataset and a tensor-free manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=48)
    parser.add_argument("--heldout-count", type=int, default=12)
    parser.add_argument("--train-seed", type=int, default=361017)
    parser.add_argument("--heldout-seed", type=int, default=362017)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError("choose a new output path; existing datasets stay unchanged")
    splits = {
        "train": generate_mixed_dataset(args.train_count, seed=args.train_seed),
        "heldout": generate_mixed_dataset(args.heldout_count, seed=args.heldout_seed),
    }
    manifest = {
        split: {
            **data,
            "groups": [
                {
                    "seed": group["seed"],
                    "specs": [r["spec"] for r in group["records"]],
                    "certificate": group["certificate"],
                }
                for group in data["groups"]
            ],
        }
        for split, data in splits.items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**{split: data["groups"] for split, data in splits.items()}, "manifest": manifest}, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    if any(len(data["groups"]) < 0.8 * data["requested"] for data in splits.values()):
        raise RuntimeError("fewer than 80% of requested groups certified; all failures were recorded")
    print(
        json.dumps(
            {
                split: {"certified": len(data["groups"]), "rejected": len(data["rejected"])}
                for split, data in splits.items()
            }
        )
    )


if __name__ == "__main__":
    main()
