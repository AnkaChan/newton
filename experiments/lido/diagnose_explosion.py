# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Replay one demo sequence step by step and locate the onset of an explosion (Anka, board, 2026-10-04).

    python -m experiments.lido.diagnose_explosion --run generated/lido_v6_20261002 --checkpoint epoch_0018.pt \\
        --sequence voxel_well_stiff --device cuda:3 --out diag.json
    ... --iterations 32            # more learned iterations per step
    ... --kappa 10                 # override the scene's contact stiffness ratio
    ... --nu 0.45                  # override every body's Poisson ratio (lambda / mu = 2 nu / (1 - 2 nu))
    ... --reference                # replace the learned solver by L-BFGS on the same incremental potential

Every physical step records, per body: the deepest penetration, the number of inverted cells and the minimum cell
Jacobian, elastic, damping, inertia and contact energies, the free-corner force residual, the largest corner
displacement of the step and the centroid speed, and the contact pairs by kind (plane, static face, other body)
with the partner bodies. The first step with an inverted cell is dumped in detail: the cell, its body, the body's
SI material (E, nu, lambda / mu, rho, eta), its contact stiffness, the pairs its cells hold and their partners, so
that the explosion can be traced to a parameter combination or to a contact configuration. Nothing in the method
is changed by this module; it only observes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import contact, physics, render_scenes
from .config import TrainConfig
from .runner import scene_batch

KINDS = ("plane", "static", "body")


def _seg_min(values, seg, count):
    out = torch.full((count,), float("inf"), dtype=values.dtype, device=values.device)
    return out.scatter_reduce(0, seg, values, reduce="amin", include_self=True)


def _seg_max(values, seg, count):
    out = torch.zeros(count, dtype=values.dtype, device=values.device)
    return out.scatter_reduce(0, seg, values, reduce="amax", include_self=True)


def body_records(scene, batch) -> list:
    """Static per-body facts: SI material, lambda / mu, contact stiffness, size, pins, resting flag."""
    m = batch.material
    out = []
    for o, b in enumerate(scene.bodies):
        si = m.si[o] if isinstance(m.si, list) and o < len(m.si) else {}
        nu = float(b.material["nu"])
        out.append(
            {
                "body": o,
                "cell_counts": list(b.cell_counts),
                "cells": int(b.cells),
                "voxels": b.voxels,
                "pins": b.pins,
                "resting": bool(b.resting),
                "E": float(b.material["E"]),
                "nu": nu,
                "rho": float(b.material["rho"]),
                "eta": float(b.material["eta"]),
                "lambda_over_mu": float(2 * nu / (1 - 2 * nu)),
                "lam_norm": float(m.lam[o]),
                "kappa": float(m.kappa[o]) if m.kappa.numel() > o else None,
                "ke_norm": float(m.ke[o]) if m.ke.numel() > o else None,
                "mu_scale": float(m.mu_scale[o]) if m.mu_scale is not None else None,
                "velocity": list(map(float, b.velocity)),
                "si": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in si.items()}
                if isinstance(si, dict)
                else None,
            }
        )
    return out


def pair_table(batch) -> dict:
    """Per body: valid pairs by kind and the partner bodies of the body pairs."""
    pairs = batch.pairs
    O = batch.O
    counts = torch.zeros((O, 3), dtype=torch.long, device=batch.device)
    partners: dict[int, set] = {o: set() for o in range(O)}
    if pairs is not None and pairs.count:
        valid = pairs.valid
        obj = pairs.obj[valid]
        kind = pairs.kind[valid].clamp(0, 2)
        counts.index_put_((obj, kind), torch.ones_like(obj), accumulate=True)
        body_mask = kind == 2
        if body_mask.any() and pairs.partner_body is not None:
            po = obj[body_mask].tolist()
            pb = pairs.partner_body[valid][body_mask].tolist()
            for a, b in zip(po, pb, strict=True):
                partners[a].add(int(b))
    return {"counts": counts.tolist(), "partners": {o: sorted(s) for o, s in partners.items()}}


def step_diagnostics(batch) -> dict:
    """Per-body state at the end of a physical step (before advance)."""
    x = batch.x.detach()
    O = batch.O
    _m, F_c = physics.modes_and_center(x, batch)
    J = torch.linalg.det(F_c)
    inverted = physics.seg_sum((J <= 0).to(J.dtype), batch.cell_obj, O)
    min_J = _seg_min(J, batch.cell_obj, O)
    E_el, E_damp = physics.elastic_damping(batch, x)
    E_in = physics.inertia(batch, x)
    E_c = contact.contact_energy(batch, x)
    E_total, gX = physics.energy_and_grad(batch, x)
    disp = (x - batch.X).norm(dim=1)
    cen_x = physics.centroid(batch, x)
    cen_X = physics.centroid(batch, batch.X)
    return {
        "inverted": inverted.tolist(),
        "min_J": min_J.tolist(),
        "penetration_r": contact.penetration(batch, x).tolist(),
        "E_elastic": physics.seg_sum(E_el, batch.cell_obj, O).tolist(),
        "E_damping": physics.seg_sum(E_damp, batch.cell_obj, O).tolist(),
        "E_inertia": physics.seg_sum(E_in, batch.corner_obj, O).tolist(),
        "E_contact": E_c.tolist(),
        "E_total": E_total.tolist(),
        "residual": physics.residual(gX, batch).tolist(),
        "max_corner_step_cells": _seg_max(disp, batch.corner_obj, O).tolist(),
        "centroid_step_cells": (cen_x - cen_X).norm(dim=1).tolist(),
        "pairs": pair_table(batch),
        "finite": bool(torch.isfinite(batch.E).all()),
    }


def inversion_dump(batch, scene) -> list:
    """Every inverted cell at the current candidate: body, local cell, exposed faces, Jacobian, corner steps and
    the pairs the cell holds (kind, partner body)."""
    x = batch.x.detach()
    _m, F_c = physics.modes_and_center(x, batch)
    J = torch.linalg.det(F_c)
    idx = (J <= 0).nonzero().flatten().tolist()
    pairs = batch.pairs
    out = []
    for c in idx[:64]:
        o = int(batch.cell_obj[c])
        local = c - int(batch.cell_off[o])
        g = batch.grids[o]
        corners = batch.cells[c]
        held = []
        if pairs is not None and pairs.count:
            sel = (pairs.cell == c) & pairs.valid
            if sel.any():
                kinds = pairs.kind[sel].tolist()
                pb = pairs.partner_body[sel].tolist() if pairs.partner_body is not None else [None] * len(kinds)
                held = [{"kind": KINDS[min(k, 2)], "partner_body": b} for k, b in zip(kinds, pb, strict=True)]
        out.append(
            {
                "cell": c,
                "body": o,
                "local_cell": local,
                "exposed_faces": int(g.exposed[local].sum()),
                "J": float(J[c]),
                "corner_step_cells": (x[corners] - batch.X[corners]).norm(dim=1).tolist(),
                "centre_height_cells": float(x[corners].mean(0)[1]),
                "pairs_held": held,
            }
        )
    return out


def reference_solve(batch, iterations: int) -> None:
    """L-BFGS on the incremental potential over the free corners from the current candidate (the exact-solver
    reference: same energy, same frozen contact pairs, no learned update, no translation step)."""
    free = ~batch.pinned
    x0 = batch.x.detach().clone()
    p = x0[free].clone().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [p],
        max_iter=iterations,
        tolerance_grad=1e-7,
        tolerance_change=1e-10,
        history_size=30,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        xx = x0.clone()
        xx[free] = p
        E = physics.energy(batch, xx).sum()
        E.backward()
        return E

    with torch.enable_grad():
        opt.step(closure)
    x = x0.clone()
    x[free] = p.detach()
    E, gX = physics.energy_and_grad(batch, x)
    batch.x.copy_(x)
    batch.E.copy_(E)
    batch.gX.copy_(gX)


def run(args) -> dict:
    run_dir = Path(args.run)
    cfg = TrainConfig.load(str(run_dir / "config.json"))
    seq = next(s for s in render_scenes.SEQUENCES if s.name == args.sequence)
    scene = render_scenes.build_scene(seq, cfg)
    if args.kappa is not None:
        scene.contact["kappa"] = float(args.kappa)
        scene.contact["kappa_drawn"] = float(args.kappa)
    if args.nu is not None:
        for b in scene.bodies:
            b.material["nu"] = float(args.nu)
    if args.eta is not None:
        for b in scene.bodies:
            b.material["eta"] = float(args.eta)
    device = args.device
    step, grids, aug = render_scenes.load_step(cfg, run_dir / "checkpoints" / args.checkpoint, device)
    batch = scene_batch(scene, grids, aug, device, physical_floor=cfg.physical_floor)
    bodies = body_records(scene, batch)
    print(
        f"{seq.name}: {len(scene.bodies)} bodies, {scene.cells} cells, kappa {scene.contact['kappa']:.1f}, "
        f"mu_f {scene.contact.get('mu_f', 0):.2f}, static faces {len(scene.static_faces)}, "
        f"{'L-BFGS reference' if args.reference else f'K = {args.iterations} learned iterations'}",
        flush=True,
    )
    for b in bodies:
        print(
            f"  body {b['body']}: {b['cells']} cells {tuple(b['cell_counts'])} E {b['E']:.3g} nu {b['nu']:.3f} "
            f"lambda/mu {b['lambda_over_mu']:.2f} rho {b['rho']:.0f} eta {b['eta']:.0f} pins {b['pins']} resting {b['resting']}",
            flush=True,
        )
    steps = args.steps or seq.steps
    rows, events = (
        [],
        {"first_inverted": None, "first_penetration_gt_1r": None, "first_big_step": None, "nan_step": None},
    )
    dump = None
    t0 = time.time()
    with torch.no_grad():
        step.prepare(batch, batch.active, None)
        for i in range(steps):
            if args.reference:
                reference_solve(batch, args.iterations)
            else:
                for _ in range(args.iterations):
                    step.commit(batch, step.query(batch))
            d = step_diagnostics(batch)
            d["step"] = i
            rows.append(d)
            if not d["finite"]:
                events["nan_step"] = i
                print(f"step {i}: non-finite energy", flush=True)
                break
            if events["first_inverted"] is None and any(v > 0 for v in d["inverted"]):
                events["first_inverted"] = i
                dump = inversion_dump(batch, scene)
                bad = [o for o, v in enumerate(d["inverted"]) if v > 0]
                print(
                    f"step {i}: first inverted cells in bodies {bad}: {[(c['body'], c['local_cell'], round(c['J'], 3), c['exposed_faces'], c['pairs_held']) for c in dump[:8]]}",
                    flush=True,
                )
            if events["first_penetration_gt_1r"] is None and max(d["penetration_r"]) > 1.0:
                events["first_penetration_gt_1r"] = i
                print(f"step {i}: penetration above 1 r: {[round(v, 2) for v in d['penetration_r']]}", flush=True)
            if events["first_big_step"] is None and max(d["max_corner_step_cells"]) > 1.0:
                events["first_big_step"] = i
                print(
                    f"step {i}: a corner moved more than one cell in one step: {[round(v, 2) for v in d['max_corner_step_cells']]}",
                    flush=True,
                )
            if i % 25 == 0:
                print(
                    f"step {i}: pen {max(d['penetration_r']):.2f} r, inverted {sum(d['inverted']):.0f}, min J {min(d['min_J']):.3f}, "
                    f"max corner step {max(d['max_corner_step_cells']):.3f} cells, residual max {max(d['residual']):.3g}, "
                    f"pairs {np.array(d['pairs']['counts']).sum(0).tolist()}",
                    flush=True,
                )
            step.advance(batch, batch.active, None)
    result = {
        "sequence": seq.name,
        "checkpoint": args.checkpoint,
        "iterations": args.iterations,
        "reference": args.reference,
        "overrides": {"kappa": args.kappa, "nu": args.nu, "eta": args.eta},
        "scene": {
            "kappa": scene.contact["kappa"],
            "mu_f": scene.contact.get("mu_f"),
            "beta": scene.contact.get("beta"),
            "h": scene.h,
            "dt": scene.dt,
            "static_faces": len(scene.static_faces),
            "cells": scene.cells,
        },
        "bodies": bodies,
        "events": events,
        "first_inversion_dump": dump,
        "steps": rows,
        "seconds": round(time.time() - t0, 1),
    }
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(f"events {events}; {len(rows)} steps in {result['seconds']} s", flush=True)
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", required=True, help="file name under <run>/checkpoints")
    p.add_argument("--sequence", default="voxel_well_stiff", choices=[s.name for s in render_scenes.SEQUENCES])
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--iterations",
        type=int,
        default=render_scenes.QUERIES_PER_STEP,
        help="learned queries per step, or L-BFGS iterations with --reference",
    )
    p.add_argument("--steps", type=int, default=0, help="physical steps (0: the sequence's own length)")
    p.add_argument("--kappa", type=float, default=None)
    p.add_argument("--nu", type=float, default=None)
    p.add_argument("--eta", type=float, default=None)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
