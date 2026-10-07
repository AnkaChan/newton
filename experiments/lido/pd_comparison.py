# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Markdown tables comparing the ADMM-PD baseline (`pd_baseline`), the learned solver (`fem_accuracy`) and Newton's
VBD on the four beam tests: metrics at every iteration count, time per iteration and per substep, and the
equal-wall-time comparison (the configuration of each solver that fits a budget per substep, with its metric errors).

    python -m experiments.lido.pd_comparison --pd generated/pd_baseline_20261007 \\
        --lido generated/fem_accuracy_parity_20261005 --vbd generated/fem_accuracy_parity_20261006 \\
        --vbd-residuals generated/fem_accuracy_v5_20261005_res/vbd_residual \\
        --lido-timing generated/fem_timing_idle_20261006/v8_ep8 --out <file.md>

The VBD step times (3.17 / 6.31 / 31.1 ms for 10 / 20 / 100 iterations, idle L40) and the LIDO per-substep physics
overhead are taken from the 2026-10-06 timing study; `--vbd-times` and the LIDO run.json files override them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCENARIOS = ("extension", "stretch", "twist", "compression_release")
VBD_TIMES_MS = {10: 3.17, 20: 6.31, 100: 31.1}
VBD_DIRS = {10: "vbd_iter10", 20: "vbd_iter20", 100: "vbd"}
BUDGETS_MS = (5.0, 10.0, 15.0, 25.0)

# metric rows per scenario: (label, key, format, reference text)
ROWS = {
    "extension": [
        ("tip displacement, final [mm]", "tip_displacement_final", lambda v: f"{1000 * v:.2f}", "9.81 (analytic)"),
        (
            "tip displacement, mean of last 100 frames [mm]",
            "tip_last100_mean",
            lambda v: f"{1000 * v:.2f}",
            "9.81 (analytic)",
        ),
        (
            "tip, peak-to-peak of last 100 frames [mm]",
            "tip_last100_peak_to_peak",
            lambda v: f"{1000 * v:.2f}",
            "0 (settled)",
        ),
        ("volume ratio", "bulk_volume_ratio", lambda v: f"{v:.4f}", "slightly > 1"),
        ("min centre Jacobian ratio", "min_centre_jacobian_ratio", lambda v: f"{v:.3f}", "> 0"),
    ],
    "stretch": [
        (
            "lateral contraction",
            "lateral_contraction",
            lambda v: f"{v:.4f}",
            "hex-converged (PD K=64); VBD 100 it 0.770",
        ),
        ("volume ratio", "bulk_volume_ratio", lambda v: f"{v:.4f}", "hex-converged (PD K=64); VBD 1.223"),
        ("min centre Jacobian ratio", "min_centre_jacobian_ratio", lambda v: f"{v:.3f}", "> 0"),
    ],
    "twist": [
        (
            "volume ratio at the peak",
            "bulk_volume_ratio_peak",
            lambda v: f"{v:.4f}",
            "hex-converged (PD K=64); VBD 0.934",
        ),
        (
            "min centre Jacobian ratio at the peak",
            "min_centre_jacobian_ratio_peak",
            lambda v: f"{v:.3f}",
            "hex-converged; VBD 0.862",
        ),
        (
            "min centre Jacobian ratio at the end",
            "min_centre_jacobian_ratio_final",
            lambda v: f"{v:.3f}",
            "hex-converged; VBD 0.862",
        ),
    ],
    "compression_release": [
        ("length recovery ratio", "length_recovery_ratio", lambda v: f"{v:.4f}", "1.0 (full recovery)"),
        (
            "min centre Jacobian during compression",
            "min_centre_jacobian_ratio_compression",
            lambda v: f"{v:.3f}",
            "> 0 (no inversion)",
        ),
        ("volume ratio at the end", "bulk_volume_ratio_final", lambda v: f"{v:.4f}", "1.0"),
    ],
}

# the metric whose error the equal-wall-time table reports, per scenario: (label, key, scale, reference kind)
KEY_METRIC = {
    "extension": ("|tip - 9.81 mm| [mm]", "tip_displacement_final", 1000.0, "analytic"),
    "stretch": ("|lateral contraction - hex-converged|", "lateral_contraction", 1.0, "pd64"),
    "twist": ("|min centre Jacobian at peak - hex-converged|", "min_centre_jacobian_ratio_peak", 1.0, "pd64"),
    "compression_release": ("|length recovery - hex-converged|", "length_recovery_ratio", 1.0, "pd64"),
}
REFERENCE_VALUES = {"analytic": 0.00981, "one": 1.0}


def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def load_metrics(root: Path, prefix: str, ks, scenario: str) -> dict:
    out = {}
    for k in ks:
        m = load_json(root / f"{prefix}{k}" / scenario / "metrics.json")
        if m is not None:
            out[k] = m
    return out


def load_vbd(root: Path, scenario: str) -> dict:
    out = {}
    for k, d in VBD_DIRS.items():
        m = load_json(root / d / scenario / "metrics.json")
        if m is not None:
            out[k] = m
    return out


def vbd_residual_median(res_root: Path | None, k: int, scenario: str) -> float | None:
    if res_root is None:
        return None
    f = res_root / f"vbd_iter{k}" / scenario / "residuals.npz"
    if not f.is_file():
        return None
    return float(np.median(np.load(f)["residual_after_n"]))


def fmt(v, f) -> str:
    if v is None:
        return "—"
    try:
        return f(v)
    except (TypeError, ValueError):
        return "—"


def residual_text(m: dict | None, key="residual_after_n") -> str:
    if m is None or key not in m or m[key].get("median") is None:
        return "—"
    return f"{m[key]['median']:.3g}"


def metrics_table(scenario: str, pd: dict, lido: dict, vbd: dict, vbd_res: Path | None) -> str:
    pd_ks, lido_ks, vbd_ks = sorted(pd), sorted(lido), sorted(vbd)
    head = (
        ["metric"]
        + [f"PD K={k}" for k in pd_ks]
        + [f"learned K={k}" for k in lido_ks]
        + [f"VBD {k} it" for k in vbd_ks]
        + ["reference"]
    )
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, key, f, ref in ROWS[scenario]:
        cells = [label]
        cells += [fmt(pd[k].get(key), f) for k in pd_ks]
        cells += [fmt(lido[k].get(key), f) for k in lido_ks]
        cells += [fmt(vbd[k].get(key), f) for k in vbd_ks]
        cells.append(ref)
        lines.append("| " + " | ".join(cells) + " |")
    cells = ["force residual after the iterations, median [N] (float32 path)"]
    cells += [residual_text(pd[k]) for k in pd_ks]
    cells += [residual_text(lido[k]) for k in lido_ks]
    cells += [fmt(vbd_residual_median(vbd_res, k, scenario), lambda v: f"{v:.3g}") for k in vbd_ks]
    cells.append("0 (hex potential)")
    lines.append("| " + " | ".join(cells) + " |")
    cells = ["force residual, median [N], float64 evaluation"]
    cells += [residual_text(pd[k], "residual_after_n_f64") for k in pd_ks]
    cells += ["—"] * (len(lido_ks) + len(vbd_ks)) + ["0"]
    lines.append("| " + " | ".join(cells) + " |")
    cells = ["step time per substep [ms]"]
    cells += [fmt(pd[k].get("timing", {}).get("step_ms_median"), lambda v: f"{v:.2f}") for k in pd_ks]
    cells += ["(see timing table)"] * len(lido_ks)
    cells += [fmt(VBD_TIMES_MS.get(k), lambda v: f"{v:.2f}") for k in vbd_ks]
    cells.append("")
    lines.append("| " + " | ".join(cells) + " |")
    cells = ["failure"]
    cells += [str(pd[k].get("failure") or "none") for k in pd_ks]
    cells += [str(lido[k].get("failure") or "none") for k in lido_ks]
    cells += ["none" if vbd[k].get("completed", True) else "incomplete" for k in vbd_ks]
    cells.append("")
    lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def lido_times(timing_root: Path | None, ks) -> dict:
    """{K: (step_ms, per_query_ms)} of the learned solver from <timing_root>/lido_K<K>/extension/run.json."""
    out = {}
    if timing_root is None:
        return out
    for k in ks:
        r = load_json(timing_root / f"lido_K{k}" / "extension" / "run.json")
        if r is not None:
            t = r["timing"]
            out[k] = (t["step_ms_median"], t["per_query_ms_median"])
    return out


def pd_times(pd_all: dict) -> dict:
    """{K: dict(step_ms, iteration_ms, local_ms, global_ms, begin_ms)} medians over the scenarios."""
    out = {}
    ks = sorted({k for sc in pd_all.values() for k in sc})
    for k in ks:
        runs = [pd_all[sc][k] for sc in pd_all if k in pd_all[sc]]
        step = np.median([r["timing"]["step_ms_median"] for r in runs if r["timing"]["step_ms_median"] is not None])
        parts = [r["timing"]["parts_ms"] for r in runs if r["timing"].get("parts_ms")]
        agg = (
            {name: float(np.median([p[name] for p in parts])) for name in ("begin", "local", "global", "iteration")}
            if parts
            else {}
        )
        out[k] = {"step_ms": float(step), **{f"{n}_ms": v for n, v in agg.items()}}
    return out


def timing_table(pd_all: dict, lido_t: dict, factor_seconds) -> str:
    pdt = pd_times(pd_all)
    lines = [
        "| solver | per iteration [ms] | per-substep overhead [ms] | "
        + " | ".join(f"{k} it" for k in sorted(pdt))
        + " |"
    ]
    lines.append("|---|---|---|" + "---|" * len(pdt))
    if pdt:
        k0 = sorted(pdt)[0]
        local, glob, it, begin = (pdt[k0].get(n) for n in ("local_ms", "global_ms", "iteration_ms", "begin_ms"))
        per_it = f"{it:.2f} (local {local:.2f} + global {glob:.2f})" if it is not None else "—"
        lines.append(
            f"| ADMM-PD, exact local step (this work) | {per_it} | {begin:.2f} (inertial target, damping anchor, ADMM reset) | "
            + " | ".join(f"{pdt[k]['step_ms']:.2f}" for k in sorted(pdt))
            + " |"
        )
    if lido_t:
        ks = sorted(lido_t)
        per_it = np.mean([lido_t[k][1] for k in ks])
        overhead = np.mean([lido_t[k][0] - lido_t[k][1] * k for k in ks])
        cells = {k: f"{lido_t[k][0]:.2f}" for k in ks}
        lines.append(
            f"| learned (LIDO v8 epoch 8, A02-lite edge network) | {per_it:.2f} | {overhead:.2f} (physics: prepare, detection, energy) | "
            + " | ".join(cells.get(k, "—") for k in sorted(pdt))
            + " |"
        )
    lines.append("")
    lines.append("| Newton VBD (5-tet mesh of the same lattice) | 10 it | 20 it | 100 it |")
    lines.append("|---|---|---|---|")
    lines.append("| step time per substep [ms] | " + " | ".join(f"{VBD_TIMES_MS[k]:.2f}" for k in (10, 20, 100)) + " |")
    if factor_seconds:
        lines.append("")
        lines.append(
            f"One-off cost of the PD global matrix (float64 Cholesky and inverse of the free block, 4840 or 4719 corners): "
            f"{np.median(factor_seconds):.2f} s per pin set (median over the runs; the release rebuilds it once)."
        )
    return "\n".join(lines)


def key_error(scenario: str, m: dict | None, pd64: dict | None) -> float | None:
    _label, key, scale, kind = KEY_METRIC[scenario]
    if m is None or m.get(key) is None:
        return None
    ref = REFERENCE_VALUES.get(kind)
    if kind == "pd64":
        if pd64 is None or pd64.get(key) is None:
            return None
        ref = pd64[key]
    return abs(m[key] - ref) * scale


def equal_time_table(pd_all: dict, lido_all: dict, vbd_all: dict, lido_t: dict, vbd_res: Path | None) -> str:
    pdt = pd_times(pd_all)
    lines = []
    for budget in BUDGETS_MS:
        pd_k = max((k for k in pdt if pdt[k]["step_ms"] <= budget), default=None)
        lido_k = max((k for k in lido_t if lido_t[k][0] <= budget), default=None)
        vbd_k = max((k for k in VBD_TIMES_MS if VBD_TIMES_MS[k] <= budget), default=None)
        lines.append(
            f"**Budget {budget:g} ms per substep**: ADMM-PD K={pd_k} ({pdt[pd_k]['step_ms']:.1f} ms)"
            if pd_k
            else f"**Budget {budget:g} ms per substep**: ADMM-PD —"
        )
        lines[-1] += f", learned K={lido_k} ({lido_t[lido_k][0]:.1f} ms)" if lido_k else ", learned —"
        lines[-1] += f", VBD {vbd_k} it ({VBD_TIMES_MS[vbd_k]:.1f} ms)" if vbd_k else ", VBD —"
        lines.append("")
        lines.append("| scenario | metric error | ADMM-PD | learned | VBD | residual median [N]: PD / learned / VBD |")
        lines.append("|---|---|---|---|---|---|")
        for sc in SCENARIOS:
            pd64 = pd_all.get(sc, {}).get(64)
            m_pd = pd_all.get(sc, {}).get(pd_k) if pd_k else None
            m_li = lido_all.get(sc, {}).get(lido_k) if lido_k else None
            m_vb = vbd_all.get(sc, {}).get(vbd_k) if vbd_k else None
            label = KEY_METRIC[sc][0]
            errs = [key_error(sc, m, pd64) for m in (m_pd, m_li, m_vb)]
            res = [
                residual_text(m_pd),
                residual_text(m_li),
                fmt(vbd_residual_median(vbd_res, vbd_k, sc) if vbd_k else None, lambda v: f"{v:.3g}"),
            ]
            lines.append(
                f"| {sc} | {label} | "
                + " | ".join(fmt(e, lambda v: f"{v:.4f}") for e in errs)
                + " | "
                + " / ".join(res)
                + " |"
            )
        lines.append("")
    return "\n".join(lines)


def sensitivity_table(sens_root: Path | None, scenario: str) -> str:
    """Rows per variant directory <sens_root>/<variant>/pd_K<K>/<scenario>/metrics.json."""
    if sens_root is None or not sens_root.is_dir():
        return ""
    lines = [
        "| variant | rho (normalised) | Newton it. per Gauss point | K | tip final [mm] | tip last-100 mean [mm] | residual median [N] | residual f64 median [N] | local step [ms] | step [ms] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for variant in sorted(sens_root.iterdir()):
        for d in sorted(variant.glob("pd_K*"), key=lambda p: int(p.name[4:])):
            m = load_json(d / scenario / "metrics.json")
            if m is None:
                continue
            t, a = m["timing"], m["admm"]
            parts = t.get("parts_ms") or {}
            lines.append(
                f"| {variant.name} | {a['rho_normalised']:.2f} | {a['newton_iters']} | {t['iterations_per_substep']} | "
                f"{fmt(m.get('tip_displacement_final'), lambda v: f'{1000 * v:.2f}')} | {fmt(m.get('tip_last100_mean'), lambda v: f'{1000 * v:.2f}')} | "
                f"{residual_text(m)} | {residual_text(m, 'residual_after_n_f64')} | {fmt(parts.get('local'), lambda v: f'{v:.2f}')} | {fmt(t.get('step_ms_median'), lambda v: f'{v:.2f}')} |"
            )
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pd", required=True)
    p.add_argument("--lido", required=True)
    p.add_argument("--vbd", required=True)
    p.add_argument("--vbd-residuals", default=None)
    p.add_argument("--lido-timing", default=None)
    p.add_argument(
        "--sensitivity", default=None, help="root of the sensitivity variants (<root>/<variant>/pd_K<K>/...)"
    )
    p.add_argument("--sensitivity-scenario", default="extension")
    p.add_argument("--pd-iterations", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--lido-iterations", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    pd_root, lido_root, vbd_root = Path(args.pd), Path(args.lido), Path(args.vbd)
    vbd_res = Path(args.vbd_residuals) if args.vbd_residuals else None
    lido_t = lido_times(Path(args.lido_timing) if args.lido_timing else None, args.lido_iterations)
    pd_all = {sc: load_metrics(pd_root, "pd_K", args.pd_iterations, sc) for sc in SCENARIOS}
    lido_all = {sc: load_metrics(lido_root, "lido_K", args.lido_iterations, sc) for sc in SCENARIOS}
    vbd_all = {sc: load_vbd(vbd_root, sc) for sc in SCENARIOS}
    factor_seconds = [
        s for sc in pd_all.values() for m in sc.values() for s in m["timing"].get("factorisation_seconds", [])
    ]
    parts = []
    for sc in SCENARIOS:
        parts.append(f"### {sc}\n\n" + metrics_table(sc, pd_all[sc], lido_all[sc], vbd_all[sc], vbd_res) + "\n")
    parts.append(
        "### Time per iteration and per substep (idle L40)\n\n" + timing_table(pd_all, lido_t, factor_seconds) + "\n"
    )
    parts.append("### Equal wall time\n\n" + equal_time_table(pd_all, lido_all, vbd_all, lido_t, vbd_res) + "\n")
    sens = sensitivity_table(Path(args.sensitivity) if args.sensitivity else None, args.sensitivity_scenario)
    if sens:
        parts.append(
            f"### Sensitivity to the ADMM weight and the inner Newton iterations ({args.sensitivity_scenario})\n\n"
            + sens
            + "\n"
        )
    Path(args.out).write_text("\n".join(parts))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
