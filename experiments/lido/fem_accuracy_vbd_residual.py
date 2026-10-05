# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-substep force residual of Newton's VBD on the beam scenarios, measured on the hex incremental potential.

For each substep of a scenario (`fem_accuracy.SCENARIOS`, same beam, material, schedules and dt) VBD advances its
own tetrahedral state; the free-corner gradient norm of OUR hex incremental potential (inertia + stable
Neo-Hookean + damping, `physics.energy_and_grad`) is then evaluated at VBD's end-of-substep positions, with the
step start taken from VBD's previous two states, exactly as `fem_accuracy` records it for the learned solver after
its K queries. This is the quantity the learned solver is trained to reduce; for VBD it has a floor set by the
discretisation difference (five tetrahedra per hex cell against the trilinear hex), visible as the residual of a
fully converged VBD run.

    python -m experiments.lido.fem_accuracy_vbd_residual --iterations 10 20 100 --out generated/fem_accuracy_v5_20261005_res/vbd_residual --device cuda:1

Writes <out>/vbd_iter<K>/<scenario>/residuals.npz (substep_times, residual_before_n, residual_after_n) and a
summary.json. Uses the beam builder of the 2026-09-30 VBD harness (`fem_accuracy_vbd.add_beam`) so the tet mesh,
masses and damping match that study.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from . import fem_accuracy as fa
from . import physics
from .fusion import Fusion
from .network import Net
from .step import Step
from .units import force_scale


def residual_evaluator(cfg, device, both_faces: bool, scenario):
    """A (batch, step) pair on the lido beam used only to evaluate the hex incremental potential's gradient."""
    grid, batch = fa.build_beam(device, both_faces, cfg)
    fa.set_material(batch, grid, scenario, cfg, device)
    rest = grid.rest.clone()
    batch.X, batch.V, batch.X_prev, batch.x = rest.clone(), torch.zeros_like(rest), rest.clone(), rest.clone()
    net = Net.from_config(cfg).to(device).eval()  # untrained; `Step.prepare` only needs the step constants path
    step = Step(net, Fusion())
    return grid, batch, step, float(force_scale(batch.material))


def run(args) -> dict:
    import warp as wp

    import newton
    import newton.solvers
    from experiments.learned_intrinsic_solver import fem_accuracy_scenarios as old
    from experiments.learned_intrinsic_solver.fem_accuracy_vbd import _ordering_map, add_beam

    from .config import TrainConfig

    device = torch.device(args.device)
    cfg = TrainConfig.load(str(Path(args.run) / "config.json")) if args.run else TrainConfig()
    fa.CONTACT_CONDITIONING.update(kappa=args.kappa, beta=args.beta, mu_f=args.mu_f)
    out_root = Path(args.out)
    summary = {}
    rest_old = old.beam_rest()
    mapping = _ordering_map(rest_old.cell_counts)  # hex corner index -> VBD particle index
    clamp_p = mapping[old.clamp_indices(rest_old)]
    far_p = mapping[old.far_face_indices(rest_old)]
    for iterations in args.iterations:
        for name in args.scenarios:
            scenario = fa.SCENARIOS[name]
            driven = scenario.motion != "none"
            # --- VBD model (the 2026-09-30 harness's beam) ---
            fixed = np.zeros(len(mapping), dtype=bool)
            fixed[clamp_p] = True
            builder = newton.ModelBuilder(gravity=scenario.gravity)
            add_beam(builder, fixed, pos=wp.vec3(0.0), rot=wp.quat_identity())
            builder.color()
            model = builder.finalize(device=str(device))
            solver = newton.solvers.SolverVBD(
                model, iterations=iterations, particle_enable_self_contact=False, particle_enable_tile_solve=True
            )
            states = [model.state(), model.state()]
            control = model.control()
            dyn_mass = model.particle_mass.numpy().copy()
            dyn_inv = model.particle_inv_mass.numpy().copy()
            if driven:
                m, im = dyn_mass.copy(), dyn_inv.copy()
                m[far_p] = 0.0
                im[far_p] = 0.0
                model.particle_mass.assign(m)
                model.particle_inv_mass.assign(im)
                far_idx = wp.array(far_p.astype(np.int32), dtype=wp.int32, device=model.device)
                far_pos = wp.empty(len(far_p), dtype=wp.vec3, device=model.device)
                far_vel = wp.empty(len(far_p), dtype=wp.vec3, device=model.device)
                views = [
                    (wp.indexedarray(s.particle_q, [far_idx]), wp.indexedarray(s.particle_qd, [far_idx]))
                    for s in states
                ]
            face_rest = old._rest_positions(rest_old)[old.far_face_indices(rest_old)]
            # --- hex evaluator ---
            _grid, batch, step, f_scale = residual_evaluator(cfg, device, driven, scenario)
            sel = torch.ones(1, dtype=torch.bool, device=device)
            steps = scenario.frame_count * fa.SUBSTEPS
            res_before, res_after = [], []
            prev = states[0].particle_q.numpy()[mapping].astype(np.float64)  # hex order, m
            cur = prev.copy()
            released = False
            with torch.no_grad():
                for s in range(steps):
                    t = s * fa.TIME_STEP
                    d, fp, fv = scenario.prescribed_far_face(face_rest, t) if driven else (False, None, None)
                    if driven and d:
                        far_pos.assign(fp.astype(np.float32))
                        far_vel.assign(fv.astype(np.float32))
                        wp.copy(views[0][0], far_pos)
                        wp.copy(views[0][1], far_vel)
                    elif driven and not released:
                        model.particle_mass.assign(dyn_mass)
                        model.particle_inv_mass.assign(dyn_inv)
                        released = True
                        _grid, batch, step, f_scale = residual_evaluator(cfg, device, False, scenario)
                    states[0].clear_forces()
                    solver.step(states[0], states[1], control, None, fa.TIME_STEP)
                    states.reverse()
                    if driven:
                        views.reverse()
                    nxt = states[0].particle_q.numpy()[mapping].astype(np.float64)
                    # hex potential of this substep: start X = cur, V = cur - prev, candidate x = nxt (cells)
                    X = torch.as_tensor(cur / fa.CELL_SIZE, dtype=torch.float32, device=device)
                    V = torch.as_tensor((cur - prev) / fa.CELL_SIZE, dtype=torch.float32, device=device)
                    batch.X, batch.V, batch.X_prev = (
                        X,
                        V,
                        torch.as_tensor(prev / fa.CELL_SIZE, dtype=torch.float32, device=device),
                    )
                    batch.x = X.clone()
                    step.prepare(batch, sel)  # Y, damping anchor, frames; energy and gradient at x = Y
                    res_before.append(float(physics.residual(batch.gX, batch)[0]) * f_scale)
                    xn = torch.as_tensor(nxt / fa.CELL_SIZE, dtype=torch.float32, device=device)
                    _E, gX = physics.energy_and_grad(batch, xn)
                    res_after.append(float(physics.residual(gX, batch)[0]) * f_scale)
                    prev, cur = cur, nxt
                    if not np.isfinite(nxt).all():
                        print(f"vbd {iterations} {name}: non-finite at substep {s}", flush=True)
                        break
            out = out_root / f"vbd_iter{iterations}" / name
            out.mkdir(parents=True, exist_ok=True)
            res_a, res_b = np.asarray(res_after), np.asarray(res_before)
            np.savez(
                out / "residuals.npz",
                substep_times=fa.TIME_STEP * (1 + np.arange(len(res_a))),
                residual_before_n=res_b,
                residual_after_n=res_a,
            )
            summary[f"vbd_iter{iterations}/{name}"] = {
                "median_after_n": float(np.median(res_a)),
                "final_after_n": float(res_a[-1]),
                "median_before_n": float(np.median(res_b)),
                "substeps": int(len(res_a)),
            }
            print(
                f"vbd {iterations:3d} it {name:20s}: residual after median {np.median(res_a):.3g} N, final {res_a[-1]:.3g} N "
                f"(before median {np.median(res_b):.3g} N)",
                flush=True,
            )
            (out_root / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iterations", type=int, nargs="+", default=[10, 20, 100])
    p.add_argument("--scenarios", nargs="+", default=list(fa.SCENARIOS), choices=list(fa.SCENARIOS))
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--run",
        default=None,
        help="training run directory whose config.json sets the material normalisation (default: TrainConfig())",
    )
    p.add_argument("--kappa", type=float, default=100.0)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--mu-f", type=float, default=0.5)
    args = p.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
