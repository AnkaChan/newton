# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Convergence of the solvers on contact-free one-step problems: relative error against iterations and time.

Anka, 2026-10-15: "I want to see how different solvers converge with iterations and time ... a few initial scenes,
probably no collisions ... our best trained solvers with the fuser filter and the best trained solver with the unet
fuser ... VBD and projective dynamics as a reference".

Problems. The four beam scenarios of `fem_accuracy` (10 x 10 x 40 hexes, no contact), each rolled with a network to
a few substeps where the far face is static or released; the state at the start of that substep (X, V, X_prev, the
pin set) is one problem: minimise the incremental potential of that step from the inertial start Y. Every solver
starts from the same Y. The exact solution x* is the float64 reference of the benchmark (`bench.reference`).

Error. rho_k = RMS over the free corners of |x_k - x*| divided by the same RMS at the start (x_0 = Y), so rho_0 = 1
and 0 is exact; r_k = (Phi(x_k) - Phi*) / (Phi(Y) - Phi*), the remaining energy gap, with Phi the float64 energy.
VBD runs on the tetrahedral split of the same mesh (Newton has no hex elements), so its error is measured against
its own converged solution (2000 iterations); its curve compares convergence rates, not the same problem.

Solvers. "lido": a LIDO checkpoint, K queries, eager inference (one query = one iteration); "pd": the ADMM
projective-dynamics baseline on the same hex mesh (`pd_baseline`), one local + global sweep per iteration; "vbd":
Newton's vertex block descent on the tet beam (`convergence_vbd`), one iteration per iteration. Times are wall
clock on the given GPU with device synchronisation, the first pass excluded as warm-up.

    python -m experiments.lido.convergence_study problems --out <dir> --checkpoint <base.pt> --device cuda:0
    python -m experiments.lido.convergence_study reference --out <dir> --device cuda:0
    python -m experiments.lido.convergence_study lido --out <dir> --label L2ring1 --checkpoint <path> --kmax 64
    python -m experiments.lido.convergence_study pd --out <dir> --kmax 64
    python -m experiments.lido.convergence_study vbd --out <dir> --iterations 1 2 4 8 16 32 64 128 256 512 1000
    python -m experiments.lido.convergence_study page --out <dir> [--publish-slug <slug>]

Layout: <out>/problems/<name>.pt, <out>/reference/<name>.pt, <out>/solvers/<label>/<name>.pt (positions and seconds
per iteration count), <out>/results.json, <out>/site/index.html. The "lido" command only needs `problems/`, so a
checkpoint whose code lives on another branch (the U-Net fuser) runs it from that branch's worktree and writes into
the same directory.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .bench import reference
from .fem_accuracy import (
    CELL_COUNTS,
    CELL_SIZE,
    DAMPING,
    DENSITY,
    POISSON_RATIO,
    SCENARIOS,
    TIME_STEP,
    YOUNG_MODULUS,
    Scenario,
    build_beam,
    set_material,
)
from .fusion import Fusion
from .rollout import load_network
from .step import Step, translation_options

DEFAULT_SUBSTEPS = {
    "extension": (30, 150),  # the beam falls under gravity along its axis; clamp only
    "stretch": (2050, 2400),  # after the 200-frame ramp: the far face is held at twice the length
    "twist": (2050, 2400),  # after the full turn: the far face is held
    "compression_release": (1520, 1800),  # after the release at frame 150: the far face is free, the beam springs back
}
DEFAULT_KMAX = 64
DEFAULT_VBD_ITERATIONS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000)
ROLL_QUERIES = 8  # queries per substep when a network rolls a scenario to the problem's substep


@dataclass
class Problem:
    """The start of one physical step of a beam scenario (normalised units: cells, steps)."""

    name: str
    scenario: str
    substep: int
    both_faces: bool  # the far face is pinned (held) as well as the clamp
    X: torch.Tensor  # [N,3] float32, cpu
    V: torch.Tensor
    X_prev: torch.Tensor

    def meta(self) -> dict:
        d = asdict(self)
        for k in ("X", "V", "X_prev"):
            d.pop(k)
        return d


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cfg_for(checkpoint: str | None, device):
    """The network and config of a checkpoint, or a default config when no network is needed."""
    if checkpoint is None:
        from .config import TrainConfig

        return None, TrainConfig()
    net, cfg = load_network(checkpoint, device=device)
    net.eval()
    return net, cfg


def problem_batch(problem: Problem, cfg, device):
    """The prepared batch of a problem: X, V, X_prev restored, `Step.prepare` run (Y, energy at Y)."""
    scenario = SCENARIOS[problem.scenario]
    grid, batch = build_beam(device, problem.both_faces, cfg)
    set_material(batch, grid, scenario, cfg, device)
    batch.X = problem.X.to(device).clone()
    batch.V = problem.V.to(device).clone()
    batch.X_prev = problem.X_prev.to(device).clone()
    batch.x = batch.X.clone()
    return grid, batch


def make_step(net, cfg) -> Step:
    opts = translation_options(cfg)
    if inspect.signature(Step.__init__).parameters["translation_mode"].default is None:
        opts["translation_mode"] = None  # the network's own read-out mode (Step infers it since 2026-10-14)
    return Step(net, Fusion(), **opts)


# ------------------------------------------------------------------------------------------------ problems


def roll_problems(scenario: Scenario, substeps: list[int], net, cfg, device) -> list[Problem]:
    """Roll the scenario with `net` (ROLL_QUERIES queries per substep) and capture the step start at each substep
    in `substeps` (sorted). Mirrors `fem_accuracy.run_scenario`: the far face is driven through the pinned path and
    the beam is rebuilt clamp-only at the release."""
    driven = scenario.motion != "none"
    grid, batch = build_beam(device, driven, cfg)
    set_material(batch, grid, scenario, cfg, device)
    rest = grid.rest.clone()
    batch.X, batch.V, batch.X_prev, batch.x = rest.clone(), torch.zeros_like(rest), rest.clone(), rest.clone()
    far = torch.nonzero(torch.isclose(rest[:, 2], torch.tensor(float(CELL_COUNTS[2]), device=device))).flatten()
    face_rest = (rest[far] * CELL_SIZE).double().cpu().numpy()
    step = make_step(net, cfg)
    sel = torch.ones(1, dtype=torch.bool, device=device)
    released = False
    out: list[Problem] = []
    targets = sorted(substeps)

    def prescribed(t_next: float):
        is_driven, pos, vel = scenario.prescribed_far_face(face_rest, t_next)
        if not is_driven:
            return None, None
        X_p, V_p = batch.X.clone(), torch.zeros_like(batch.V)
        X_p[far] = torch.as_tensor(pos / CELL_SIZE, dtype=X_p.dtype, device=device)
        V_p[far] = torch.as_tensor(vel * TIME_STEP / CELL_SIZE, dtype=V_p.dtype, device=device)
        return X_p, V_p

    with torch.no_grad():
        step.prepare(batch, sel)
        for s in range(targets[-1] + 1):
            if s in targets:
                out.append(
                    Problem(
                        name=f"{scenario.name}_s{s:04d}",
                        scenario=scenario.name,
                        substep=s,
                        both_faces=driven and not released,
                        X=batch.X.detach().cpu().clone(),
                        V=batch.V.detach().cpu().clone(),
                        X_prev=batch.X_prev.detach().cpu().clone(),
                    )
                )
                if s == targets[-1]:
                    break
            t_next = (s + 1) * TIME_STEP
            for _ in range(ROLL_QUERIES):
                step.commit(batch, step.query(batch))
            if not bool(torch.isfinite(batch.E).all()):
                raise RuntimeError(f"{scenario.name}: non-finite energy at substep {s}")
            if driven and not released and not scenario.is_driven(t_next) and scenario.release_frame is not None:
                X, V, X_prev = batch.x.clone(), batch.V.clone(), batch.X.clone()
                grid, batch = build_beam(device, False, cfg)
                set_material(batch, grid, scenario, cfg, device)
                batch.X, batch.X_prev, batch.V, batch.x = X.clone(), X_prev, V.clone(), X.clone()
                batch.V[far] = 0.0
                step = make_step(net, cfg)
                step.prepare(batch, sel)
                released = True
            else:
                X_p, V_p = prescribed(t_next + TIME_STEP) if driven else (None, None)
                step.advance(batch, sel, None, prescribed=X_p, prescribed_velocity=V_p)
    return out


def save_problem(problem: Problem, out: Path) -> Path:
    path = out / "problems" / f"{problem.name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**problem.meta(), "X": problem.X, "V": problem.V, "X_prev": problem.X_prev}, path)
    return path


def load_problems(out: Path) -> list[Problem]:
    files = sorted((out / "problems").glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"no problems in {out / 'problems'}; run the problems command first")
    return [Problem(**torch.load(f, map_location="cpu", weights_only=False)) for f in files]


# ------------------------------------------------------------------------------------------------ reference


def solve_problem_reference(problem: Problem, cfg, device) -> dict:
    """x* and the energies of the problem (float64), plus the start Y and the free-corner mask (cpu tensors)."""
    grid, batch = problem_batch(problem, cfg, device)
    step = Step(_placeholder_net(cfg, device), Fusion())
    with torch.no_grad():
        step.prepare(batch, torch.ones(1, dtype=torch.bool, device=device))
        Y = batch.Y.detach().clone()
        sol = reference.solve_reference(batch)
    return {
        "x_star": sol.x_star.detach().cpu(),
        "Y": Y.cpu(),
        "load": sol.load.detach().cpu(),
        "Phi_star": float(sol.Phi_star),
        "Phi_Y": float(sol.Phi_Y),
        "residual_start": float(sol.residual_start),
        "rho_floor": float(sol.rho_floor),
        "r_floor": float(sol.r_floor),
        "free": (~grid.pinned_mask).cpu(),
    }


def _placeholder_net(cfg, device):
    """A fresh network: `Step.prepare` needs a network object only for its options, not for a query."""
    from .network import Net

    return Net.from_config(cfg).to(device).eval()


def twin_energy(problem: Problem, cfg, device, x_list: list[torch.Tensor], load: torch.Tensor) -> list[float]:
    """Phi64 at every position set in `x_list` ([N,3] tensors), under the frozen load of the reference."""
    _grid, batch = problem_batch(problem, cfg, device)
    step = Step(_placeholder_net(cfg, device), Fusion())
    with torch.no_grad():
        step.prepare(batch, torch.ones(1, dtype=torch.bool, device=device))
        twin = reference.build_twin(batch)
        load64 = load.to(device=device, dtype=torch.float64)
        values = [
            float(reference.frozen_load_energy(twin, x.to(device=device, dtype=torch.float64), load64).sum())
            for x in x_list
        ]
        if hasattr(reference, "release_twin"):
            reference.release_twin(twin)
    return values


# ------------------------------------------------------------------------------------------------ solvers


def lido_curve(problem: Problem, net, cfg, kmax: int, device) -> dict:
    """Positions after k = 1..kmax queries and the cumulative wall time; the first pass is the warm-up."""
    sel = torch.ones(1, dtype=torch.bool, device=device)
    result = {}
    with torch.no_grad():
        for timed in (False, True):
            _grid, batch = problem_batch(problem, cfg, device)
            step = make_step(net, cfg)
            step.prepare(batch, sel)
            positions, seconds = {}, {}
            _sync(device)
            t0 = time.perf_counter()
            for k in range(1, kmax + 1):
                out = step.query(batch)
                step.commit(batch, out)
                _sync(device)
                seconds[k] = time.perf_counter() - t0
                positions[k] = batch.x.detach().cpu().clone()
            if timed:
                result = {"positions": positions, "seconds": seconds, "finite": bool(torch.isfinite(batch.E).all())}
    return result


def pd_curve(problem: Problem, cfg, kmax: int, device) -> dict:
    """ADMM projective dynamics on the hex mesh: positions after k = 1..kmax sweeps, cumulative wall time."""
    from .pd_baseline import ADMMSolver

    grid, batch = problem_batch(problem, cfg, device)
    solver = ADMMSolver(grid, batch.material)
    result = {}
    with torch.no_grad():
        for timed in (False, True):
            solver.set_state(batch.X, batch.V)
            solver.set_pinned(batch.X[grid.pinned])
            solver.begin_substep()
            positions, seconds = {}, {}
            _sync(device)
            t0 = time.perf_counter()
            for k in range(1, kmax + 1):
                solver.iteration()
                _sync(device)
                seconds[k] = time.perf_counter() - t0
                positions[k] = solver.positions().detach().cpu().clone()
            if timed:
                result = {
                    "positions": positions,
                    "seconds": seconds,
                    "finite": bool(torch.isfinite(solver.positions()).all()),
                    "factor_seconds": float(solver.factor_seconds),
                }
    return result


def vbd_curve(problem: Problem, cfg, iterations: list[int], device) -> dict:
    """Newton's VBD on the tetrahedral split of the beam, from the same start; positions in cells."""
    from .convergence_vbd import vbd_step_positions

    scenario = SCENARIOS[problem.scenario]
    grid, _batch = problem_batch(problem, cfg, device)
    state = {
        "X": (problem.X.double() * CELL_SIZE).numpy(),
        "V": (problem.V.double() * CELL_SIZE / TIME_STEP).numpy(),
        "pinned": grid.pinned_mask.cpu().numpy(),
        "gravity": np.asarray(scenario.gravity, dtype=np.float64),
        "dt": TIME_STEP,
        "E": YOUNG_MODULUS,
        "nu": POISSON_RATIO,
        "rho": DENSITY,
        "eta": DAMPING,
        "cell_counts": CELL_COUNTS,
        "cell_size": CELL_SIZE,
    }
    res = vbd_step_positions(state, list(iterations), device=str(device))
    to_cells = lambda a: torch.as_tensor(np.asarray(a) / CELL_SIZE, dtype=torch.float64)  # noqa: E731
    return {
        "positions": {int(k): to_cells(v) for k, v in res["positions"].items()},
        "seconds": {int(k): float(v) for k, v in res["seconds"].items()},
        "reference": to_cells(res["reference"]),
        "reference_seconds": float(res["reference_seconds"]),
        "iteration_seconds": float(res["iteration_seconds"]),
        "finite": all(bool(np.isfinite(np.asarray(v)).all()) for v in res["positions"].values()),
    }


def save_curve(out: Path, label: str, problem: Problem, curve: dict) -> Path:
    path = out / "solvers" / label / f"{problem.name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(curve, path)
    return path


# ------------------------------------------------------------------------------------------------ ratios and page


def _rms(v: torch.Tensor, free: torch.Tensor) -> float:
    return float(v[free].double().norm() / math.sqrt(max(1, int(free.sum()))))


def ratios(curve: dict, ref: dict, own_reference: bool) -> dict:
    """rho_k per iteration count; r_k when `energies` were attached by the assembler."""
    x_star = curve["reference"].double() if own_reference else ref["x_star"].double()
    Y = ref["Y"].double()
    free = ref["free"]
    start = _rms(Y - x_star, free)
    rho = {
        int(k): (_rms(x.double() - x_star, free) / start if start > 0 else 0.0) for k, x in curve["positions"].items()
    }
    return {"rho": rho, "seconds": {int(k): float(v) for k, v in curve["seconds"].items()}}


def assemble(out: Path, cfg, device) -> dict:
    problems = load_problems(out)
    results = {"problems": [p.meta() for p in problems], "solvers": {}}
    refs = {
        p.name: torch.load(out / "reference" / f"{p.name}.pt", map_location="cpu", weights_only=False) for p in problems
    }
    for solver_dir in sorted((out / "solvers").glob("*")):
        label = solver_dir.name
        per_problem = {}
        for p in problems:
            f = solver_dir / f"{p.name}.pt"
            if not f.is_file():
                continue
            curve = torch.load(f, map_location="cpu", weights_only=False)
            own = "reference" in curve  # VBD: its own converged tet solution
            rat = ratios(curve, refs[p.name], own)
            if not own:
                ks = sorted(curve["positions"])
                energies = twin_energy(p, cfg, device, [curve["positions"][k] for k in ks], refs[p.name]["load"])
                gap0 = refs[p.name]["Phi_Y"] - refs[p.name]["Phi_star"]
                rat["r"] = {
                    int(k): ((e - refs[p.name]["Phi_star"]) / gap0 if gap0 > 0 else float("nan"))
                    for k, e in zip(ks, energies, strict=True)
                }
            rat["finite"] = bool(curve.get("finite", True))
            per_problem[p.name] = rat
        if per_problem:
            results["solvers"][label] = per_problem
    # a hex solver that ends with less energy than the reference proves that the reference is not the minimum of
    # that problem (the compressed beam buckles: several minima); such a problem cannot be scored and is excluded
    excluded = {}
    for p in problems:
        below = [
            label
            for label, per in results["solvers"].items()
            if p.name in per and per[p.name].get("r") and min(per[p.name]["r"].values()) < -1e-3
        ]
        if below:
            excluded[p.name] = f"reference is not the minimum: {', '.join(below)} end below Phi*"
    results["excluded"] = excluded
    results["problems"] = [m for m in results["problems"] if m["name"] not in excluded]
    (out / "results.json").write_text(json.dumps(results, indent=1))
    return results


def page(results: dict, out: Path, title: str = "LIDO Convergence Study") -> Path:
    problems = [p["name"] for p in results["problems"]]
    solvers = list(results["solvers"])
    excluded = results.get("excluded", {})
    data = json.dumps(results)
    excluded_html = (
        "<p class='sub'>Excluded: " + "; ".join(f"<b>{k}</b> ({v})" for k, v in excluded.items()) + "</p>"
        if excluded
        else ""
    )
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly.min.js"></script>
<style>body{{font-family:system-ui,sans-serif;margin:0;padding:28px 20px 48px;background:#FBFAF7;color:#1E232A}}main{{max-width:1180px;margin:0 auto}}
h1{{font-size:1.5rem;margin:0 0 6px}}h2{{font-size:1.1rem;margin:28px 0 6px}}h3{{font-size:1rem;margin:18px 0 4px}}.sub{{color:#5B6570;margin:0 0 14px;font-size:.95rem}}
.row{{display:flex;flex-wrap:wrap;gap:12px}}.plot{{flex:1 1 520px;min-width:360px;height:360px}}table{{border-collapse:collapse;font-size:.9rem}}
th,td{{padding:4px 9px;border-bottom:1px solid #DDD9D0;text-align:right}}th:first-child,td:first-child{{text-align:left}}</style></head><body><main>
<h1>{title}</h1>
<p class="sub">One physical step of the contact-free beam scenarios, solved from the same inertial start Y by every solver. Two errors, both relative to the start (1 = no progress, 0 = exact): <b>rho</b> = RMS position error of the free corners against the float64 reference solution x*; <b>r</b> = remaining energy gap (Phi(x_k) - Phi*) / (Phi(Y) - Phi*), the quantity the learned solvers are trained to reduce. VBD runs on the tetrahedral split of the same mesh and is measured against its own converged solution (2000 iterations), position error only. Time = wall clock on one GPU, device synchronised, warm-up pass excluded; learned solvers in eager mode.</p>
{excluded_html}
<h2>Mean over the problems (geometric mean), position error rho</h2><div class="row"><div id="mean_rho_iter" class="plot"></div><div id="mean_rho_time" class="plot"></div></div>
<h2>Mean over the problems (geometric mean), energy gap r</h2><div class="row"><div id="mean_r_iter" class="plot"></div><div id="mean_r_time" class="plot"></div></div>
<h2>Per problem</h2><div id="per_problem"></div>
<h2>Geometric means at selected iteration counts</h2><div id="table"></div>
<script>
const R = {data};
const problems = {json.dumps(problems)}; const solvers = {json.dumps(solvers)};
const colors = ["#2F6FB0","#C0702A","#5B8F5B","#8E5BA5","#B04A4A","#3D8F8F","#9AA4AE","#D4A017"];
const color = s => colors[solvers.indexOf(s) % colors.length];
function series(label, metric) {{ const per = R.solvers[label]; const out = {{}}; for (const p of problems) {{ const d = per[p]; if (!d || !d[metric]) continue; for (const k of Object.keys(d[metric])) {{ (out[k] = out[k] || {{lv: [], t: []}}); out[k].lv.push(Math.log10(Math.max(d[metric][k], 1e-12))); out[k].t.push(d.seconds[k]); }} }}
  const ks = Object.keys(out).map(Number).sort((a,b)=>a-b); return {{ k: ks, v: ks.map(k => Math.pow(10, out[k].lv.reduce((a,b)=>a+b,0)/out[k].lv.length)), t: ks.map(k => 1000*out[k].t.reduce((a,b)=>a+b,0)/out[k].t.length) }}; }}
const lay = (xt, yt) => ({{ margin: {{l:60,r:10,t:10,b:45}}, xaxis: {{title: xt, type: "log"}}, yaxis: {{title: yt, type: "log"}}, legend: {{orientation: "h", y: -0.28}}, paper_bgcolor: "#FBFAF7", plot_bgcolor: "#FFFFFF" }});
function meanPlots(metric, idIter, idTime, yt) {{ const m = solvers.map(s => [s, series(s, metric)]).filter(([s,d]) => d.k.length);
  Plotly.newPlot(idIter, m.map(([s,d]) => ({{x: d.k, y: d.v, name: s, mode: "lines+markers", line: {{color: color(s)}}}})), lay("iterations", yt), {{responsive: true}});
  Plotly.newPlot(idTime, m.map(([s,d]) => ({{x: d.t, y: d.v, name: s, mode: "lines+markers", line: {{color: color(s)}}}})), lay("wall-clock time (ms)", yt), {{responsive: true}}); return m; }}
const meanRho = meanPlots("rho", "mean_rho_iter", "mean_rho_time", "position error rho");
const meanR = meanPlots("r", "mean_r_iter", "mean_r_time", "energy gap r");
const holder = document.getElementById("per_problem");
function plotPair(p, metric, yt) {{ const row = document.createElement("div"); row.className = "row"; const a = document.createElement("div"); a.className = "plot"; const b = document.createElement("div"); b.className = "plot"; row.appendChild(a); row.appendChild(b); holder.appendChild(row);
  const tr = solvers.filter(s => R.solvers[s][p] && R.solvers[s][p][metric]).map(s => {{ const d = R.solvers[s][p]; const ks = Object.keys(d[metric]).map(Number).sort((x,y)=>x-y); return [s, ks, ks.map(k => Math.max(d[metric][k], 1e-12)), ks.map(k => 1000*d.seconds[k])]; }});
  Plotly.newPlot(a, tr.map(([s,ks,v,t]) => ({{x: ks, y: v, name: s, mode: "lines+markers", line: {{color: color(s)}}}})), lay("iterations", yt), {{responsive: true}});
  Plotly.newPlot(b, tr.map(([s,ks,v,t]) => ({{x: t, y: v, name: s, mode: "lines+markers", line: {{color: color(s)}}}})), lay("wall-clock time (ms)", yt), {{responsive: true}}); }}
for (const p of problems) {{ const h = document.createElement("h3"); h.textContent = p + " - position error rho"; holder.appendChild(h); plotPair(p, "rho", "rho"); const h2 = document.createElement("h3"); h2.textContent = p + " - energy gap r (hex solvers)"; holder.appendChild(h2); plotPair(p, "r", "r"); }}
const picks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000];
function tableFor(m, name) {{ let tbl = `<h3>${{name}}</h3><table><tr><th>solver</th>` + picks.map(k => `<th>k=${{k}}</th>`).join("") + "<th>ms / iteration</th></tr>";
  for (const [s,d] of m) {{ const idx = Object.fromEntries(d.k.map((k,i) => [k,i])); const msit = d.k.length > 1 ? (d.t[d.k.length-1]-d.t[0])/(d.k[d.k.length-1]-d.k[0]) : d.t[0]; tbl += `<tr><td>${{s}}</td>` + picks.map(k => idx[k] === undefined ? "<td>-</td>" : `<td>${{d.v[idx[k]].toExponential(2)}}</td>`).join("") + `<td>${{msit.toFixed(2)}}</td></tr>`; }} return tbl + "</table>"; }}
document.getElementById("table").innerHTML = tableFor(meanRho, "position error rho") + tableFor(meanR, "energy gap r");
</script></main></body></html>
"""
    site = out / "site"
    site.mkdir(parents=True, exist_ok=True)
    (site / "index.html").write_text(html)
    return site / "index.html"


# ------------------------------------------------------------------------------------------------ main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("problems", "reference", "lido", "pd", "vbd", "page"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--checkpoint", default=None, help="problems: the network that rolls the scenarios; lido: the network"
    )
    ap.add_argument("--label", default=None, help="lido: the solver label in the results (default: checkpoint stem)")
    ap.add_argument("--scenarios", nargs="*", default=list(DEFAULT_SUBSTEPS))
    ap.add_argument("--substeps", nargs="*", type=int, default=None, help="problems: the substeps for every scenario")
    ap.add_argument("--kmax", type=int, default=DEFAULT_KMAX)
    ap.add_argument("--iterations", nargs="*", type=int, default=list(DEFAULT_VBD_ITERATIONS))
    ap.add_argument("--publish-slug", default=None)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_grad_enabled(False)

    if args.command == "problems":
        if args.checkpoint is None:
            ap.error("problems needs --checkpoint (the network that rolls the scenarios)")
        net, cfg = _cfg_for(args.checkpoint, device)
        for name in args.scenarios:
            subs = args.substeps or list(DEFAULT_SUBSTEPS[name])
            t0 = time.perf_counter()
            for p in roll_problems(SCENARIOS[name], subs, net, cfg, device):
                print(f"problem {save_problem(p, out).name}: both_faces={p.both_faces}", flush=True)
            print(f"{name}: rolled to substep {max(subs)} in {time.perf_counter() - t0:.0f} s", flush=True)
        return 0

    if args.command == "reference":
        _, cfg = _cfg_for(None, device)
        (out / "reference").mkdir(exist_ok=True)
        for p in load_problems(out):
            t0 = time.perf_counter()
            ref = solve_problem_reference(p, cfg, device)
            torch.save(ref, out / "reference" / f"{p.name}.pt")
            rms0 = _rms(ref["Y"].double() - ref["x_star"].double(), ref["free"])
            print(
                f"reference {p.name}: {time.perf_counter() - t0:.1f} s, RMS|Y - x*| = {rms0:.3e} cells, "
                f"Phi(Y) - Phi* = {ref['Phi_Y'] - ref['Phi_star']:.3e}, rho_floor {ref['rho_floor']:.1e}",
                flush=True,
            )
        return 0

    if args.command in ("lido", "pd", "vbd"):
        if args.command == "lido":
            if args.checkpoint is None:
                ap.error("lido needs --checkpoint")
            net, cfg = _cfg_for(args.checkpoint, device)
            label = args.label or Path(args.checkpoint).parent.name
        else:
            net, cfg = _cfg_for(None, device)
            label = args.command
        for p in load_problems(out):
            t0 = time.perf_counter()
            if args.command == "lido":
                curve = lido_curve(p, net, cfg, args.kmax, device)
            elif args.command == "pd":
                curve = pd_curve(p, cfg, args.kmax, device)
            else:
                curve = vbd_curve(p, cfg, args.iterations, device)
            save_curve(out, label, p, curve)
            last = max(curve["seconds"])
            print(
                f"{label} {p.name}: {len(curve['positions'])} points, {1000 * curve['seconds'][last] / last:.2f} ms per "
                f"iteration, finite={curve['finite']}, {time.perf_counter() - t0:.0f} s",
                flush=True,
            )
        return 0

    _, cfg = _cfg_for(None, device)
    results = assemble(out, cfg, device)
    html = page(results, out)
    print(f"page written: {html}")
    for label, per in results["solvers"].items():
        ks = sorted({k for r in per.values() for k in r["rho"]})
        pick = [k for k in (1, 8, 64, 1000) if k in ks]
        gm = {
            k: math.exp(
                sum(math.log(max(r["rho"][k], 1e-12)) for r in per.values() if k in r["rho"])
                / max(1, sum(1 for r in per.values() if k in r["rho"]))
            )
            for k in pick
        }
        print(f"  {label:28s} " + "  ".join(f"k={k}: {v:.3e}" for k, v in gm.items()))
    if args.publish_slug:
        from .render_scenes import publish

        publish(out / "site", args.publish_slug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
