# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Figures of `docs/benchmark_overview_20261009.md`, drawn from a built state set and a finished `bench run`.

    python -m experiments.lido.benchmark_overview_figures --states <set> --run <run dir> --out <figures dir>
        [--convergence-record state_NNNN.pt ...] [--device cuda:3] [--page <markdown> <html dir>]

Figures (PNG under `--out`):

- `composition.png`: the designed set (`bench.scene_sets`, 192 scene states) next to the built set (manifest).
- `reference_convergence.png`: the free-corner residual of the reference solver against its evaluations for the
  records of `--convergence-record`, re-solved here with a recorder (stage A per L-BFGS iteration, stage B per Newton
  iteration, the load rounds marked). The re-solve calls the solver's own stages; nothing in `bench/` changes.
- `tier_a_accuracy.png`: `rho_K`, `r_K`, `nu_K` of every state against `K` for every evaluated checkpoint (pass A1,
  with the A2 median dashed).
- `tier_b_rollouts.png`: per rollout scene the deepest penetration against the guard and the median step-start
  residual, one bar per checkpoint.
- `bootstrap_interval.png`: the stratified cluster-bootstrap draws of the headline `S` of the leading checkpoint
  with the BCa interval the run reported.
- `scorecard.png`: a headless Chrome screenshot of the run's `index.html`.

`--page` converts the overview markdown to `index.html` next to a copy of the figures (the `markdown` package
through `uvx` when it is not importable). This is a reporting script; it reads the benchmark's files and writes
images only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .bench import scene_sets
from .bench.schema import BODY_CLASSES, K_VALUES, REGIMES, SIZE_CLASSES, BenchmarkResult, Manifest

# The reference palette of the dataviz skill (categorical slots in fixed order; sequential blue steps).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
BLUE_STEPS = ("#86b6ef", "#2a78d6", "#104281")
"""Ordinal blue ramp for the three size classes (steps 250, 450, 650)."""
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e3e1dc"
SURFACE = "#fcfcfb"
REGIME_COLOR = dict(zip(REGIMES, SERIES[:3], strict=True))
STATUS_COLOR = {
    "kept": SERIES[0],
    "skipped": SERIES[3],
    "reference_b": SERIES[7],
    "multi_minimum": SERIES[6],
}


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "600",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "font.size": 10,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )
    return plt


# ----------------------------------------------------------------------------------------------- composition


def designed_counts() -> dict[tuple[str, str], int]:
    """States per (size class, regime) of the designed set: scenes x harvest steps."""
    counts: Counter = Counter()
    for scene in scene_sets.scene_table():
        counts[(scene.size_class, scene.regime)] += len(scene_sets.HARVEST_STEPS)
    return dict(counts)


def state_status(meta) -> str:
    """ "kept", or the exclusion reason of a manifest state ("skipped", "reference_b", "multi_minimum")."""
    if not meta.excluded:
        return "kept"
    return meta.exclusion_reason or "excluded"


def fig_composition(manifest: Manifest, out: Path) -> Path:
    plt = _style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.0, 1.5, 1.0]})

    # (a) the designed set
    ax = axes[0]
    counts = designed_counts()
    x = np.arange(len(SIZE_CLASSES))
    bottom = np.zeros(len(SIZE_CLASSES))
    for regime in REGIMES:
        vals = np.array([counts.get((c, regime), 0) for c in SIZE_CLASSES], dtype=float)
        ax.bar(x, vals, 0.6, bottom=bottom, color=REGIME_COLOR[regime], label=regime, edgecolor=SURFACE, linewidth=2)
        for xi, (b, v) in enumerate(zip(bottom, vals, strict=True)):
            if v > 0:
                ax.text(xi, b + v / 2, f"{int(v)}", ha="center", va="center", color="white", fontsize=9)
        bottom += vals
    scenes = [scene_sets.SCENES_PER_CLASS[c] for c in SIZE_CLASSES]
    ax.set_xticks(x, [f"{c}\n{n} scenes" for c, n in zip(SIZE_CLASSES, scenes, strict=True)])
    ax.set_ylabel("scene states (6 harvest steps per scene)")
    ax.set_title(f"(a) Designed set: {sum(counts.values())} scene states, 32 scenes")
    ax.legend(title="regime", loc="upper right")
    ax.grid(axis="x", visible=False)

    # (b) the built set: harvest step (categorical) against scene, marker by status
    ax = axes[1]
    status_seen: list[str] = []
    scene_rows = {s.scene_index: i for i, s in enumerate(manifest.scenes)}
    step_pos = {step: i for i, step in enumerate(manifest.harvest_steps)}
    for meta in manifest.states:
        status = state_status(meta)
        color = STATUS_COLOR.get(status, INK_2)
        label = status if status not in status_seen else None
        status_seen.append(status)
        ax.scatter(
            step_pos[meta.step],
            scene_rows[meta.scene_index],
            s=110,
            color=color,
            label=label,
            edgecolor=SURFACE,
            linewidth=1.5,
            zorder=3,
        )
    for s in manifest.scenes:
        manip = sorted({m.manipulation_step for m in manifest.states if m.scene_index == s.scene_index})
        clock = "no manipulation (free bodies)" if manip == [0] else "manipulation time = step"
        ax.text(
            -0.6,
            scene_rows[s.scene_index],
            f"scene {s.scene_index}  {s.size_class} {s.regime}\n{s.bodies} bodies, driver {s.driver.split('/')[-1]}\n{clock}",
            ha="right",
            va="center",
            fontsize=8,
            color=INK_2,
        )
    ax.set_xticks(list(step_pos.values()), [str(k) for k in step_pos])
    ax.set_xlim(-0.7, len(step_pos) - 0.3)
    ax.set_yticks([])
    ax.set_ylim(-0.7, len(manifest.scenes) - 0.3)
    ax.set_xlabel("harvest step of the scene (physical steps)")
    kept = sum(1 for m in manifest.states if not m.excluded)
    ax.set_title(f"(b) Built set {manifest.set_version}: {len(manifest.states)} states, {kept} kept")
    ax.legend(title="state status", loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)

    # (c) body classes and manipulation time of the built set
    ax = axes[2]
    body_counts = Counter(c for m in manifest.states if not m.excluded for c in m.body_class)
    vals = [body_counts.get(c, 0) for c in BODY_CLASSES]
    bars = ax.barh(range(len(BODY_CLASSES)), vals, color=SERIES[0], height=0.6)
    for bar, v in zip(bars, vals, strict=True):
        ax.text(bar.get_width() + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2, str(v), va="center", fontsize=9)
    ax.set_yticks(range(len(BODY_CLASSES)), BODY_CLASSES)
    ax.invert_yaxis()
    ax.set_xlabel("bodies over the kept states (per-body table rows)")
    ax.set_title("(c) Body classes of the kept states")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    path = out / "composition.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------- reference convergence


def resolve_with_trace(record_path: Path, device: str, settings=None) -> dict:
    """Re-solve the reference of the record at `record_path` (a final `state_NNNN.pt` or a raw capture with a
    reference attached) with a recorder: the free-corner residual after every stage A iteration and every stage B
    Newton iteration, the load-round boundaries, the final distance to the stored `x*`. Uses `bench.reference`'s
    own stages. Stage A reruns the same `torch.optim.LBFGS` loop with `max_iter=1` steps, which keeps the
    optimizer history between steps as one long run does. `settings` default to `ReferenceSettings()`, the values
    every build so far used."""
    import torch

    from .augment import Augmenter
    from .bench import reference, states
    from .bench.schema import ReferenceSettings
    from .config import TrainConfig
    from .grid import GridCache

    settings = settings or ReferenceSettings()
    record = states.load_record(record_path)
    meta = record.meta
    cfg = TrainConfig.from_dict(record.config)
    index = int(meta.index)
    dev = torch.device(device)
    grids, aug = GridCache(dev, getattr(cfg, "context_window", "ring1")), Augmenter(dev)
    step = states._restore_step(cfg, dev)
    batch = states.batch_from_record(record, grids, aug, dev)
    trace: list[tuple[int, float, str]] = []  # (evaluation count, residual, phase)
    rounds: list[dict] = []
    evals = {"n": 0}
    try:
        states.restore_state(step, batch, record)
        twin = reference.build_twin(batch, dev)
        try:
            Y = twin.Y
            load0 = reference.contact_load(twin, Y)
            _, g0 = reference.frozen_load_energy_and_grad(twin, Y, load0)
            residual_start = reference._free_norm(twin, g0)
            state = {"pre": None, "builds": 0, "run_a": True, "round": 0}

            def stage_a_traced(x, load, round_settings):
                pinned = twin.pinned[:, None]
                n_free = max(int((~twin.pinned).sum()) * 3, 1)
                tol_grad = round_settings.residual_tolerance * residual_start / math.sqrt(n_free)
                xp = x.detach().clone().requires_grad_(True)
                opt = torch.optim.LBFGS(
                    [xp],
                    lr=1.0,
                    max_iter=1,
                    max_eval=2,
                    tolerance_grad=tol_grad,
                    tolerance_change=0.0,
                    history_size=round_settings.lbfgs_history,
                    line_search_fn="strong_wolfe",
                )

                def closure():
                    opt.zero_grad()
                    E = reference.frozen_load_energy(twin, xp, load).sum()
                    E.backward()
                    xp.grad.masked_fill_(pinned, 0.0)
                    evals["n"] += 1
                    return E

                for _ in range(round_settings.lbfgs_iterations):
                    before = xp.detach().clone()
                    opt.step(closure)
                    _, g = reference.frozen_load_energy_and_grad(twin, xp.detach(), load)
                    res = reference._free_norm(twin, g)
                    trace.append((evals["n"], res, "stage A"))
                    # the one-run L-BFGS stops at a zero step (`tolerance_change = 0`) or at the gradient tolerance
                    if torch.equal(before, xp.detach()) or float(xp.grad.abs().max()) <= tol_grad:
                        break
                return xp.detach()

            def solve(twin_, x, load, tolerance=None):
                round_settings = reference._with_tolerance(settings, tolerance)
                state["round"] += 1
                rounds.append(
                    {"round": state["round"], "start": evals["n"], "tolerance": round_settings.residual_tolerance}
                )
                if state["run_a"]:
                    x = stage_a_traced(x, load, round_settings)
                if state["pre"] is None or (state["builds"] == 1 and bool((load != 0).any())):
                    if state["pre"] is not None:
                        state["pre"].release()
                    state["pre"], _fb = reference.build_preconditioner(twin_, x, load, settings)
                    state["builds"] += 1
                log: list[str] = []
                x, info = reference.stage_b_active_set_newton(
                    twin_, x, load, round_settings, state["pre"], residual_start=residual_start, log=log
                )
                for line in log:
                    m = re.match(r"newton (\d+): residual ([0-9.e+-]+)", line.strip())
                    if m:
                        evals["n"] += 1
                        trace.append((evals["n"], float(m.group(2)), "stage B"))
                rounds[-1].update(status=info["status"], iterations=info["iterations"], end=evals["n"])
                rounds[-1]["log"] = [line for line in log if not line.strip().startswith("try alpha")]
                state["run_a"] = info["status"] != "converged"
                return x

            x, _load, n_rounds, status = reference.lagged_load_rounds(
                twin, Y, settings, solve=solve, residual_start=residual_start
            )
            if state["pre"] is not None:
                state["pre"].release()
            if status == "converged" and rounds and rounds[-1].get("status") != "converged":
                status = str(rounds[-1]["status"])  # as `_solve_from` combines the chain and the last stage B
            distance = reference._free_rms(twin, x - record.x_star.to(dev, torch.float64))
        finally:
            reference.release_twin(twin)
    finally:
        batch.release()
    cert = meta.certificate
    return {
        "index": index,
        "scene_index": meta.scene_index,
        "step": meta.step,
        "regime": meta.regime,
        "pair_count": meta.pair_count,
        "residual_start": residual_start,
        "tolerance": settings.residual_tolerance * residual_start,
        "trace": trace,
        "rounds": rounds,
        "status": status,
        "load_rounds": n_rounds,
        "distance_to_stored_cells": distance,
        "stored_status": cert.status if cert else None,
        "stored_load_rounds": cert.load_rounds if cert else None,
        "stored_seconds": cert.seconds if cert else None,
    }


def fig_reference_convergence(traces: list[dict], out: Path) -> Path:
    plt = _style()
    fig, axes = plt.subplots(1, len(traces), figsize=(7.2 * len(traces), 4.8), squeeze=False)
    for ax, tr in zip(axes[0], traces, strict=True):
        pts = tr["trace"]
        for phase, color in (("stage A", SERIES[0]), ("stage B", SERIES[1])):
            xs = [p[0] for p in pts if p[2] == phase]
            ys = [p[1] for p in pts if p[2] == phase]
            if xs:
                ax.plot(xs, ys, ".", ms=5, color=color, label=f"{phase} ({len(xs)} iterations)")
        span = max(p[0] for p in pts) if pts else 1
        last_label = -1e9
        for r in tr["rounds"]:
            ax.axvline(r["start"], color=GRID, linewidth=1)
            if r["start"] - last_label > 0.04 * span:
                ax.text(
                    r["start"],
                    0.98,
                    f"round {r['round']}",
                    fontsize=7,
                    color=INK_2,
                    rotation=90,
                    va="top",
                    ha="right",
                    transform=ax.get_xaxis_transform(),
                )
                last_label = r["start"]
        ax.axhline(tr["tolerance"], color=SERIES[7], linewidth=1.2, linestyle="--", label="stop: 1e-8 |g(Y)|")
        ax.set_yscale("log")
        ax.set_xlabel("energy evaluations (stage A) plus Newton iterations (stage B), cumulative")
        ax.set_ylabel("free-corner residual |g| (normalised units)")
        name = f"State {tr['index']}" if tr["index"] >= 0 else "Raw capture"
        ax.set_title(
            f"{name}: scene {tr['scene_index']}, step {tr['step']}, {tr['regime']}, "
            f"{tr['pair_count']} pairs\n{tr['load_rounds']} load rounds, status {tr['status']}, "
            f"re-solve to stored x*: {tr['distance_to_stored_cells']:.1e} cells"
        )
        ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    path = out / "reference_convergence.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------- tier A


def load_run(run_dir: Path) -> BenchmarkResult:
    return BenchmarkResult.load(run_dir / "benchmark.json")


def fig_tier_a(result: BenchmarkResult, out: Path) -> Path:
    """One row per checkpoint, one panel per metric: every state of pass A1 as a thin line (headline states in the
    checkpoint's colour, excluded states grey), the geometric mean over the headline states bold, the median over
    all states with a reference dashed."""
    plt = _style()
    metrics = (("rho", "position ratio rho_K"), ("r", "unsolved energy fraction r_K"), ("nu", "residual ratio nu_K"))
    labels = list(result.ranking)
    fig, axes = plt.subplots(len(labels), 3, figsize=(15, 4.4 * len(labels)), squeeze=False, sharey="col")
    for ri, label in enumerate(labels):
        ck = result.checkpoints[label]
        color = SERIES[ri % len(SERIES)]
        p = ck.passes.get(result.headline_pass)
        if p is None:
            continue
        for ax, (key, title) in zip(axes[ri], metrics, strict=True):
            kept = [s for s in p.states if not s.excluded]
            excluded = [s for s in p.states if s.excluded]
            for s_, style in ((excluded, {"color": INK_2, "alpha": 0.3}), (kept, {"color": color, "alpha": 0.55})):
                for st in s_:
                    ax.plot(K_VALUES, [getattr(st, key)[K] for K in K_VALUES], linewidth=1, **style)
            if kept:
                table = np.array([[getattr(st, key)[K] for K in K_VALUES] for st in kept], dtype=float)
                gmean = np.exp(np.mean(np.log(np.clip(table, 1e-15, None)), axis=0))
                ax.plot(
                    K_VALUES,
                    gmean,
                    "-",
                    color=color,
                    linewidth=2.6,
                    marker="o",
                    ms=6,
                    markeredgecolor=SURFACE,
                    label=f"geometric mean of the {len(kept)} headline states",
                )
            table_all = np.array([[getattr(st, key)[K] for K in K_VALUES] for st in p.states], dtype=float)
            ax.plot(
                K_VALUES,
                np.median(table_all, axis=0),
                "--",
                color=INK,
                linewidth=1.6,
                label=f"median of all {len(p.states)} states (excluded ones in grey)",
            )
            ax.axhline(1.0, color=INK_2, linewidth=1, linestyle=":")
            ax.set_xscale("log", base=2)
            ax.set_xticks(K_VALUES, [str(k) for k in K_VALUES])
            ax.set_yscale("log")
            ax.set_title(title if ri == 0 else "")
            if ri == len(labels) - 1:
                ax.set_xlabel("queries K")
        axes[ri][0].set_ylabel(
            f"{label.split('/')[-1]} (epoch {ck.checkpoint.epoch})\nratio to the start candidate (1 = no progress)"
        )
        axes[ri][0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    path = out / "tier_a_accuracy.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------- tier B


def fig_tier_b(result: BenchmarkResult, out: Path, reset_penetration_r: float) -> Path | None:
    """Per rollout scene the maximum penetration (sample radii) and the step-start residual median, one bar per
    checkpoint; failed scenes marked. Returns None when no checkpoint has rollouts."""
    plt = _style()
    labels = [lab for lab in result.ranking if result.checkpoints[lab].rollout is not None]
    if not labels:
        return None
    scenes = sorted({s.scene_index for lab in labels for s in result.checkpoints[lab].rollout.scenes})
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    width = 0.8 / len(labels)
    for ci, lab in enumerate(labels):
        rollout = result.checkpoints[lab].rollout
        by_scene = {s.scene_index: s for s in rollout.scenes}
        color = SERIES[ci % len(SERIES)]
        xs = np.arange(len(scenes)) + (ci - (len(labels) - 1) / 2) * width
        pen = [by_scene[i].penetration_max_r if i in by_scene else np.nan for i in scenes]
        res = [by_scene[i].residual_n_median if i in by_scene else np.nan for i in scenes]
        name = f"{lab.split('/')[-1]} ({rollout.survivors}/{len(rollout.scenes)} survived)"
        axes[0].bar(xs, pen, width * 0.9, color=color, label=name)
        axes[1].bar(xs, res, width * 0.9, color=color, label=name)
        for x, i in zip(xs, scenes, strict=True):
            sc = by_scene.get(i)
            if sc is not None and not sc.survived:
                axes[0].annotate(
                    f"failed\n{sc.failure_kind}\nstep {sc.failure_step}",
                    (x, sc.penetration_max_r),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=7,
                    color=SERIES[7],
                )
    ticks = [f"{i}\n{scene_sets.scene_regime(i)}" for i in scenes]
    for ax in axes:
        ax.set_xticks(np.arange(len(scenes)), ticks, fontsize=8)
        ax.set_xlabel("rollout scene (8k class)")
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].axhline(reset_penetration_r, color=SERIES[7], linestyle="--", linewidth=1.2)
    axes[0].text(
        len(scenes) - 0.5,
        reset_penetration_r,
        f" guard {reset_penetration_r:g}",
        color=SERIES[7],
        fontsize=8,
        va="bottom",
        ha="right",
    )
    axes[0].set_ylabel("maximum penetration over the rollout (sample radii)")
    axes[0].set_title("(a) Tier B: deepest penetration per scene, 300 steps of 8 queries")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("median step-start residual (N)")
    axes[1].set_title("(b) Tier B: median residual at the step start")
    fig.tight_layout()
    path = out / "tier_b_rollouts.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------- bootstrap


def fig_bootstrap(result: BenchmarkResult, out: Path, draws: int = 10_000, seed: int = 20261008) -> Path:
    from .bench.stats import HEADLINE_K, class_mean, state_score

    plt = _style()
    leader = result.ranking[0]
    ck = result.checkpoints[leader]
    p = ck.passes[result.headline_pass]
    rows = [s for s in p.states if not s.excluded]
    values = [state_score(s.rho[HEADLINE_K]) for s in rows]
    scenes = [s.scene_index for s in rows]
    classes = [s.size_class for s in rows]
    estimate = class_mean(values, classes)
    rng = np.random.default_rng(seed)
    by_class: dict[str, list[int]] = {}
    for sc, c in zip(scenes, classes, strict=True):
        by_class.setdefault(c, [])
        if sc not in by_class[c]:
            by_class[c].append(sc)
    rows_of = {}
    for i, sc in enumerate(scenes):
        rows_of.setdefault(sc, []).append(i)
    draw_values = np.empty(draws)
    for d in range(draws):
        idx = []
        for members in by_class.values():
            width = len(members) - 1 if len(members) > 1 else 1
            for k in rng.integers(0, len(members), size=width):
                idx += rows_of[members[k]]
        draw_values[d] = class_mean([values[i] for i in idx], [classes[i] for i in idx])
    ci = p.summary.S_ci
    scene_means = {sc: float(np.mean([values[i] for i in rows_of[sc]])) for sc in rows_of}

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.hist(draw_values, bins=60, color=SERIES[0], alpha=0.85, edgecolor=SURFACE)
    ax.axvline(estimate, color=INK, linewidth=2, label=f"S = {estimate:.3f} (G = {10**estimate:.3f})")
    if ci is not None and math.isfinite(ci.lo):
        ax.axvspan(ci.lo, ci.hi, color=SERIES[1], alpha=0.18, label=f"95 % BCa interval [{ci.lo:.3f}, {ci.hi:.3f}]")
    for i, (sc, m) in enumerate(sorted(scene_means.items())):
        ax.plot(m, 0, marker="^", ms=11, color=SERIES[2], markeredgecolor=SURFACE, clip_on=False, zorder=5)
        ax.annotate(
            f"scene {sc}", (m, 0), textcoords="offset points", xytext=(0, -22 - 10 * (i % 2)), ha="center", fontsize=8
        )
    ax.set_xlabel("headline S = class mean of log10 rho_8 (lower is better)")
    ax.set_ylabel(f"bootstrap draws (of {draws})")
    ax.set_title(
        f"Stratified cluster bootstrap of S, {leader.split('/')[-1]}: {len(rows_of)} scene clusters, "
        f"{len(rows)} states\n(per-scene means as triangles; a draw takes n - 1 scenes of a class of n)"
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = out / "bootstrap_interval.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------- scorecard


def fig_scorecard(run_dir: Path, out: Path) -> Path | None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome is None:
        print("scorecard: no headless browser found", flush=True)
        return None
    page = (run_dir / "index.html").resolve()
    path = out / "scorecard.png"
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        "--window-size=1300,2600",
        f"--screenshot={path}",
        page.as_uri(),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if r.returncode != 0 or not path.is_file():
        print(f"scorecard: chrome failed ({r.returncode}): {r.stderr[-400:]}", flush=True)
        return None
    return path


# ----------------------------------------------------------------------------------------------- page


def build_page(markdown_path: Path, html_dir: Path, figures: Path) -> Path:
    """`<html_dir>/index.html` from the markdown (python-markdown with tables and fenced code), the figures copied
    to `<html_dir>/figures/`."""
    text = markdown_path.read_text(encoding="utf-8")
    try:
        import markdown as md

        body = md.markdown(text, extensions=["tables", "fenced_code", "toc"])
    except ImportError:
        r = subprocess.run(
            ["uvx", "--from", "markdown", "python", "-m", "markdown", "-x", "tables", "-x", "fenced_code", "-x", "toc"],
            input=text,
            capture_output=True,
            text=True,
            check=True,
        )
        body = r.stdout
    html_dir.mkdir(parents=True, exist_ok=True)
    fig_out = html_dir / "figures"
    fig_out.mkdir(exist_ok=True)
    for png in figures.glob("*.png"):
        shutil.copy2(png, fig_out / png.name)
    style = (
        "body{font:17px/1.55 system-ui,sans-serif;max-width:1000px;margin:28px auto;padding:0 18px;color:#223844;"
        "background:#f5f8fa} h1,h2,h3{line-height:1.25} img{max-width:100%;background:white;border-radius:8px;"
        "box-shadow:0 2px 14px #d8e2e8;margin:8px 0} table{border-collapse:collapse;margin:14px 0;"
        "font-variant-numeric:tabular-nums;font-size:.95em} th,td{padding:6px 10px;text-align:left;"
        "border-bottom:1px solid #e3ebf0;vertical-align:top} thead th{color:#526976;font-weight:600}"
        " code{background:#eef3f6;padding:1px 4px;border-radius:4px;font-size:.9em} pre{background:#eef3f6;"
        "padding:12px;border-radius:8px;overflow-x:auto} a{color:#087b91}"
    )
    page = (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex">'
        f"<title>LIDO benchmark overview</title><style>{style}</style></head><body>\n{body}\n</body></html>\n"
    )
    path = html_dir / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


# ----------------------------------------------------------------------------------------------- main


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--states", required=True)
    p.add_argument("--run", default=None, help="bench run directory (benchmark.json); tier A and bootstrap figures")
    p.add_argument("--out", required=True, help="figures directory")
    p.add_argument("--convergence-record", nargs="*", default=[], help="record files to re-solve with a recorder")
    p.add_argument("--device", default="cuda")
    p.add_argument("--trace-json", default=None, help="reuse saved traces instead of re-solving")
    p.add_argument("--page", nargs=2, metavar=("MARKDOWN", "HTML_DIR"), default=None)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_dir = Path(args.states)
    manifest_file = set_dir / "manifest.json"
    manifest = Manifest.load(manifest_file) if manifest_file.is_file() else Manifest()
    if manifest.states:
        print(fig_composition(manifest, out), flush=True)
    else:
        print(f"no manifest under {set_dir} yet: composition figure skipped", flush=True)
    traces = []
    if args.trace_json and Path(args.trace_json).is_file():
        traces = json.loads(Path(args.trace_json).read_text())
    elif args.convergence_record:
        for path in args.convergence_record:
            traces.append(resolve_with_trace(Path(path), args.device, manifest.reference_settings))
            print(f"re-solved {path}: {traces[-1]['status']} in {traces[-1]['load_rounds']} rounds", flush=True)
        (out / "reference_traces.json").write_text(json.dumps(traces, indent=1))
    if traces:
        print(fig_reference_convergence(traces, out), flush=True)
    if args.run:
        run_dir = Path(args.run)
        result = load_run(run_dir)
        print(fig_tier_a(result, out), flush=True)
        from .config import TrainConfig

        cfg = TrainConfig.from_dict(manifest.config) if manifest.config else None
        guard = float(cfg.reset_penetration_r) if cfg is not None else 3.0
        print(fig_tier_b(result, out, guard), flush=True)
        print(fig_bootstrap(result, out, draws=int(result.bootstrap.get("draws", 10_000))), flush=True)
        print(fig_scorecard(run_dir, out), flush=True)
    if args.page:
        print(build_page(Path(args.page[0]), Path(args.page[1]), out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
