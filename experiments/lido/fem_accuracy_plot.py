# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-substep force residual curves of the beam scenarios: the learned solver at every iteration count against VBD
(and, with `--pd-res`, the ADMM-PD baseline of `pd_baseline`).

    python -m experiments.lido.fem_accuracy_plot --res generated/fem_accuracy_v5_20261005_res --out <dir>
    python -m experiments.lido.fem_accuracy_plot --res generated/fem_accuracy_parity_20261005 \
        --pd-res generated/pd_baseline_20261007 --pd-iterations 1 4 16 64 --out <dir>

Reads <res>/lido_K<K>/<scenario>/residuals.npz (`fem_accuracy`), <res>/vbd_residual/vbd_iter<K>/<scenario>/
residuals.npz (`fem_accuracy_vbd_residual`) and <pd-res>/pd_K<K>/<scenario>/residuals.npz (`pd_baseline`) and
writes one PNG per scenario: the free-corner force residual of the hex incremental potential at the end of each
substep [N], log axis, against time [s]; a running median over one frame (10 substeps) smooths the per-substep
noise. The residual at the inertial guess, before any iteration, is drawn as the grey band's upper line for
reference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def running_median(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values
    pad = window // 2
    padded = np.pad(values, (pad, window - 1 - pad), mode="edge")
    return np.array([np.median(padded[i : i + window]) for i in range(len(values))])


def coincide(vbd: dict, tolerance: float = 0.02) -> bool:
    """True when the VBD curves lie within `tolerance` of each other relative to the median (the discretisation
    floor of the hex potential at VBD's positions: more VBD iterations change nothing there)."""
    if len(vbd) < 2:
        return False
    curves = [np.asarray(vbd[k][1], dtype=float) for k in sorted(vbd)]
    n = min(len(c) for c in curves)
    base = curves[-1][:n]
    scale = float(np.median(np.abs(base))) or 1.0
    return all(float(np.max(np.abs(c[:n] - base))) / scale <= tolerance for c in curves[:-1])


def load_runs(res: Path, scenario: str) -> tuple[dict, dict, np.ndarray | None]:
    lido, vbd, before = {}, {}, None
    for d in sorted(res.glob("lido_K*")):
        f = d / scenario / "residuals.npz"
        if f.is_file():
            z = np.load(f)
            lido[int(d.name[6:])] = (z["substep_times"], z["residual_after_n"])
            if before is None or int(d.name[6:]) == 8:
                before = (z["substep_times"], z["residual_before_n"])
    for d in sorted((res / "vbd_residual").glob("vbd_iter*")):
        f = d / scenario / "residuals.npz"
        if f.is_file():
            z = np.load(f)
            vbd[int(d.name[8:])] = (z["substep_times"], z["residual_after_n"])
    return lido, vbd, before


def load_pd(pd_res: Path | None, scenario: str, iterations=None) -> dict:
    """{K: (times, residual_after_n)} of the ADMM-PD runs under <pd_res>/pd_K<K>/<scenario>/ (all K, or `iterations`)."""
    pd = {}
    if pd_res is None:
        return pd
    for d in sorted(pd_res.glob("pd_K*")):
        f = d / scenario / "residuals.npz"
        k = int(d.name[4:])
        if f.is_file() and (iterations is None or k in iterations):
            z = np.load(f)
            pd[k] = (z["substep_times"], z["residual_after_n"])
    return pd


def plot_scenario(
    res: Path, scenario: str, out: Path, window: int, title: str, pd_res: Path | None = None, pd_iterations=None
) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lido, vbd, before = load_runs(res, scenario)
    pd = load_pd(pd_res, scenario, pd_iterations)
    if not lido and not vbd and not pd:
        return None
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=120)
    if before is not None:
        t, r = before
        ax.plot(
            t, running_median(r, window), color="0.6", lw=1.0, ls=":", label="before any iteration (inertial guess)"
        )
    colours = plt.get_cmap("viridis")(np.linspace(0.15, 0.9, max(len(lido), 1)))
    for c, k in zip(colours, sorted(lido), strict=False):
        t, r = lido[k]
        ax.plot(t, running_median(r, window), color=c, lw=1.6, label=f"learned solver, K = {k}")
    greys = ["0.0", "0.35", "0.6"]
    if coincide(vbd):  # identical curves: the discretisation floor, drawn once (Anka, 2026-10-06)
        k = sorted(vbd)[-1]
        t, r = vbd[k]
        label = f"Newton VBD, {' / '.join(str(n) for n in sorted(vbd))} it. (one curve: floor of the hex potential at the tet positions)"
        ax.plot(t, running_median(r, window), color="0.0", lw=1.3, ls="--", label=label)
    else:
        for g, k in zip(greys, sorted(vbd), strict=False):
            t, r = vbd[k]
            ax.plot(t, running_median(r, window), color=g, lw=1.3, ls="--", label=f"Newton VBD, {k} iterations")
    reds = plt.get_cmap("autumn")(np.linspace(0.0, 0.75, max(len(pd), 1)))
    for c, k in zip(reds, sorted(pd), strict=False):
        t, r = pd[k]
        ax.plot(t, running_median(r, window), color=c, lw=1.4, ls="-.", label=f"ADMM-PD (exact local step), K = {k}")
    ax.set_yscale("log")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("free-corner force residual of the hex incremental potential [N]")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    path = out / f"residual_{scenario}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


TITLES = {
    "extension": "Hanging beam under gravity (extension): per-substep force residual",
    "stretch": "Stretch to twice the length: per-substep force residual",
    "twist": "One-turn twist: per-substep force residual",
    "compression_release": "Compression to half the length and release: per-substep force residual",
}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--res", required=True)
    p.add_argument("--out", default=None, help="output directory (default <res>/plots)")
    p.add_argument("--window", type=int, default=10, help="running-median window in substeps (10 = one frame)")
    p.add_argument("--scenarios", nargs="+", default=list(TITLES))
    p.add_argument(
        "--pd-res", default=None, help="root of the ADMM-PD runs (<pd-res>/pd_K<K>/<scenario>/residuals.npz)"
    )
    p.add_argument(
        "--pd-iterations", type=int, nargs="+", default=None, help="PD iteration counts to draw (default all)"
    )
    args = p.parse_args(argv)
    res = Path(args.res)
    out = Path(args.out) if args.out else res / "plots"
    out.mkdir(parents=True, exist_ok=True)
    pd_res = Path(args.pd_res) if args.pd_res else None
    for name in args.scenarios:
        path = plot_scenario(res, name, out, args.window, TITLES.get(name, name), pd_res, args.pd_iterations)
        print(f"{name}: {path if path else 'no data'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
