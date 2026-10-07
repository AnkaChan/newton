# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The FEM accuracy page with iteration-count columns and per-scenario residual plots.

Same page as :mod:`experiments.learned_intrinsic_solver.fem_accuracy_report` (clips, posters, schedule text, verdicts,
summary, colours), with two additions per scenario: the metrics table carries one column per learned iteration
count (K = 2, 4, 8, 16 queries per substep) and per Newton VBD iteration count (10, 20, 100 and 400 where a run
exists) next to the analytic value, and a plot of the free-corner force residual of the hex incremental potential
against time, one curve per variant (`fem_accuracy_plot` style). A variant without a run on disk shows "—".
A step-timing table is added only when ``--timing`` points at a benchmark taken on an idle GPU; the timings
recorded inside the variant runs were measured on a GPU shared with training and are never shown.

    python -m experiments.lido.fem_accuracy_site --root generated/fem_accuracy_parity_20261006 \\
        --variants-root generated/fem_accuracy_parity_20261005 \\
        --vbd-residuals generated/fem_accuracy_v5_20261005_res/vbd_residual \\
        --timing generated/fem_timing_idle_20261006 --vbd-timing generated/fem_accuracy_v6_20261005/vbd_timing.json \\
        --out generated/fem_accuracy_parity_20261006/site

Input layout::

    <root>/learned/<scenario>/{metrics.json,run.json}            tabulated learned run (K = 8), clips, verdict
    <root>/vbd/<scenario>/{metrics.json,run.json}                tabulated Newton VBD run (100 iterations)
    <root>/vbd_iter<N>/<scenario>/metrics.json                   Newton VBD at N iterations per substep
    <root>/renders/...                                           existing clips and posters (not re-rendered)
    <variants-root>/lido_K<K>/<scenario>/{metrics.json,residuals.npz}
    <vbd-residuals>/vbd_iter<N>/<scenario>/residuals.npz         fem_accuracy_vbd_residual output
    <timing>[/parity]/lido_K<K>/extension/run.json               "timing" dict of the idle-GPU benchmark
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.learned_intrinsic_solver import fem_accuracy_report as report
from experiments.learned_intrinsic_solver import fem_accuracy_scenarios as scenarios

from .fem_accuracy_plot import TITLES as RESIDUAL_TITLES
from .fem_accuracy_plot import running_median

__all__ = [
    "LEARNED_ITERATIONS",
    "VBD_ITERATIONS",
    "assemble_rows",
    "build_site",
    "load_residuals",
    "load_timing",
    "plot_residuals",
    "table_html",
    "timing_html",
    "variant_metrics",
]

LEARNED_ITERATIONS = (2, 4, 8, 16)
"""Learned iteration counts (queries per substep) shown as table columns, in order."""

VBD_ITERATIONS = (10, 20, 100, 400)
"""Newton VBD iteration counts shown as table columns, in order; 400 only where a run exists."""

ALWAYS_SHOWN_VBD = (10, 20, 100)
"""VBD columns present in every table even without a run; the others appear only with a run on disk."""

MISSING = "—"
"""Cell text of a variant without a run on disk."""

LEARNED_COLOURS = {2: "#86b6ef", 4: "#5598e7", 8: "#2a78d6", 16: "#184f95"}
"""Blue ordinal ramp, light to dark with K (dataviz reference palette steps 250, 350, 450, 600; validated)."""

VBD_COLOURS = {10: "#f3a07a", 20: "#eb6834", 100: "#b84818", 400: "#7a2e0d"}
"""Orange ordinal ramp, light to dark with the iteration count (validated against the light surface)."""

_EXTRA_STYLE = """
table.variants{font-size:.86em} table.variants th,table.variants td{padding:6px 7px}
table.variants thead th.group{text-align:center;border-bottom:none;padding-bottom:2px}
table.variants th.baseline,table.variants td.baseline{background:#f4f8fb}
table.variants th,table.variants td{border-left:1px solid #d0d7de}
table.variants tr>:first-child{border-left:none}
table.variants th.divider,table.variants td.divider{border-left:3px solid #4a5560}
table.variants td.missing{color:#8a9aa4;text-align:center}
table.variants tr.timing td{border-top:2px solid #4a5560;color:#333;font-style:italic}
.timing table{max-width:720px}
"""


def learned_key(iterations: int) -> str:
    return f"lido_K{iterations}"


def vbd_key(iterations: int) -> str:
    return f"vbd_iter{iterations}"


def _run_iterations(run, nested: bool) -> int | None:
    if not run:
        return None
    value = (run.get("solver") or {}).get("iterations_per_substep") if nested else run.get("iterations_per_substep")
    return int(value) if value is not None else None


def baseline_iterations(root: Path, names) -> tuple[int | None, int | None]:
    """Return ``(learned K, VBD iterations)`` of the tabulated runs under ``<root>/learned`` and ``<root>/vbd``."""
    root = Path(root)
    learned = vbd = None
    for name in names:
        learned = learned or _run_iterations(report._read_json(root / "learned" / name / "run.json"), nested=False)
        vbd = vbd or _run_iterations(report._read_json(root / "vbd" / name / "run.json"), nested=True)
    return learned, vbd


def variant_metrics(
    root: Path,
    variants_root: Path | None,
    name: str,
    *,
    learned_iterations=LEARNED_ITERATIONS,
    vbd_iterations=VBD_ITERATIONS,
    baseline: tuple[int | None, int | None] = (None, None),
) -> dict[str, dict | None]:
    """Return ``metrics.json`` per variant key (``lido_K<K>``, ``vbd_iter<N>``), ``None`` when no run exists.

    Learned variants come from ``<variants-root>/lido_K<K>/<scenario>``; the tabulated ``<root>/learned`` run
    stands in for its own K when the variant directory is absent. VBD variants come from
    ``<root>/vbd_iter<N>/<scenario>``, with ``<root>/vbd`` standing in for the tabulated iteration count.
    """
    root = Path(root)
    found: dict[str, dict | None] = {}
    for iterations in learned_iterations:
        metrics = None
        if variants_root is not None:
            metrics = report._read_json(Path(variants_root) / learned_key(iterations) / name / "metrics.json")
        if metrics is None and iterations == baseline[0]:
            metrics = report._read_json(root / "learned" / name / "metrics.json")
        found[learned_key(iterations)] = metrics
    for iterations in vbd_iterations:
        metrics = report._read_json(root / vbd_key(iterations) / name / "metrics.json")
        if metrics is None and iterations == baseline[1]:
            metrics = report._read_json(root / "vbd" / name / "metrics.json")
        found[vbd_key(iterations)] = metrics
    return found


def assemble_rows(
    name: str,
    variants: dict[str, dict | None],
    *,
    baseline: tuple[int | None, int | None],
    learned_metrics: dict | None = None,
    vbd_metrics: dict | None = None,
) -> list[dict]:
    """Return the table rows of scenario ``name`` from the per-variant metrics.

    Each row keeps the fields the old builder's verdict logic reads (``values``/``display`` for the tabulated
    ``learned`` and ``vbd`` runs, ``relative``, ``both_negative``) and adds ``variants`` (value or ``None`` per
    variant key) and ``display["variants"]`` (formatted text, ``MISSING`` without a run, ``not reached`` when the
    run never produced the metric). ``learned_metrics``/``vbd_metrics`` default to the baseline variants.
    """
    if learned_metrics is None and baseline[0] is not None:
        learned_metrics = variants.get(learned_key(baseline[0]))
    if vbd_metrics is None and baseline[1] is not None:
        vbd_metrics = variants.get(vbd_key(baseline[1]))
    tabulated = {"learned": learned_metrics, "vbd": vbd_metrics}
    rows = []
    for metric in report._metric_rows(name):
        values = {solver: (entry or {}).get(metric.key) for solver, entry in tabulated.items()}
        difference, relative = report._difference(values["learned"], values["vbd"], metric)
        both_negative = all(value is not None and float(value) < 0 for value in values.values())
        variant_values = {
            key: (None if entry is None or entry.get(metric.key) is None else float(entry[metric.key]))
            for key, entry in variants.items()
        }
        rows.append(
            {
                "key": metric.key,
                "label": metric.label,
                "scale": metric.scale,
                "unit": metric.unit,
                "digits": metric.digits,
                "jacobian": metric.jacobian,
                "values": {solver: (None if value is None else float(value)) for solver, value in values.items()},
                "variants": variant_values,
                "analytic": metric.analytic,
                "analytic_note": metric.analytic_note,
                "display": {
                    **{
                        solver: ("no run" if tabulated[solver] is None else report._format(value, metric))
                        for solver, value in values.items()
                    },
                    "variants": {
                        key: (MISSING if entry is None else report._format(entry.get(metric.key), metric))
                        for key, entry in variants.items()
                    },
                    "analytic": (
                        ""
                        if metric.analytic is None
                        else f"{metric.analytic:.{metric.digits}f}{' ' + metric.unit if metric.unit else ''}"
                    ),
                    "difference": difference,
                },
                "relative": relative,
                "both_negative": both_negative,
            }
        )
    return rows


def shown_vbd_columns(variants: dict[str, dict | None], vbd_iterations=VBD_ITERATIONS) -> list[int]:
    """Return the VBD iteration counts that get a column: the always-shown ones plus any other with a run."""
    return [n for n in vbd_iterations if n in ALWAYS_SHOWN_VBD or variants.get(vbd_key(n)) is not None]


def _cell(tag: str, text: str, classes: list[str]) -> str:
    attribute = f' class="{" ".join(classes)}"' if classes else ""
    return f"<{tag}{attribute}>{html.escape(text)}</{tag}>"


def table_html(
    rows: list[dict],
    *,
    learned_iterations=LEARNED_ITERATIONS,
    vbd_columns=ALWAYS_SHOWN_VBD,
    baseline: tuple[int | None, int | None] = (None, None),
    step_times: dict | None = None,
) -> str:
    """Return the metrics table with grouped learned and Newton VBD iteration columns; with ``step_times`` (variant key
    -> ms per substep, idle GPU) a last row gives the step time of every column (Anka, 2026-10-07)."""
    learned_iterations, vbd_columns = list(learned_iterations), list(vbd_columns)
    difference_label = (
        f"K = {baseline[0]} minus VBD {baseline[1]}"
        if baseline[0] is not None and baseline[1] is not None
        else "Difference (learned minus VBD)"
    )
    groups = (
        '<tr><th rowspan="2">Metric</th>'
        f'<th colspan="{len(learned_iterations)}" class="group">Learned intrinsic solver, K queries per substep</th>'
        f'<th colspan="{len(vbd_columns)}" class="group divider">Newton VBD, iterations per substep</th>'
        f'<th rowspan="2">Analytic</th><th rowspan="2">{html.escape(difference_label)}</th></tr>'
    )
    columns = [(learned_key(k), str(k), k == baseline[0]) for k in learned_iterations] + [
        (vbd_key(n), str(n), n == baseline[1]) for n in vbd_columns
    ]
    first_vbd = vbd_key(vbd_columns[0]) if vbd_columns else None  # a thicker divider separates LIDO from VBD (Anka)
    counts = (
        "<tr>"
        + "".join(
            _cell("th", text, (["baseline"] if base else []) + (["divider"] if key == first_vbd else []))
            for key, text, base in columns
        )
        + "</tr>"
    )
    body = []
    for row in rows:
        cells = []
        for key, _, base in columns:
            text = row["display"]["variants"].get(key, MISSING)
            classes = [
                name
                for name, on in (("baseline", base), ("missing", text == MISSING), ("divider", key == first_vbd))
                if on
            ]
            cells.append(_cell("td", text, classes))
        analytic = row["display"]["analytic"]
        if analytic and row["analytic_note"]:
            analytic = f"{html.escape(analytic)}<br><small>{html.escape(row['analytic_note'])}</small>"
        elif analytic:
            analytic = html.escape(analytic)
        body.append(
            f"<tr><td>{html.escape(row['label'])}</td>{''.join(cells)}<td>{analytic or '<small>none</small>'}</td>"
            f"<td>{html.escape(row['display']['difference'])}</td></tr>"
        )
    if step_times:
        cells = []
        for key, _, base in columns:
            ms = step_times.get(key)
            text = MISSING if ms is None else f"{ms:.1f} ms"
            classes = (
                ["timing"]
                + (["baseline"] if base else [])
                + (["missing"] if ms is None else [])
                + (["divider"] if key == first_vbd else [])
            )
            cells.append(_cell("td", text, classes))
        body.append(
            f'<tr class="timing"><td>step time per substep (idle GPU)</td>{"".join(cells)}<td></td><td></td></tr>'
        )
    missing = sorted({text for row in rows for text in row["display"]["variants"].values() if text == MISSING})
    caption = (
        "Shaded columns are the two runs in the clip above. "
        + (
            "The last row is the median wall time of one substep on an idle GPU, measured on the extension beam. "
            if step_times
            else ""
        )
        + (f"{MISSING}: no run of that variant on disk yet. " if missing else "")
        + "Learned variants differ only in the number of network queries per substep; VBD variants only in the "
        "Gauss-Seidel iterations per substep."
    )
    return (
        f'<table class="variants"><thead>{groups}{counts}</thead><tbody>{"".join(body)}</tbody></table>'
        f'<p class="caption">{html.escape(caption)}</p>'
    )


def load_residuals(
    variants_root: Path | None,
    vbd_residuals: Path | None,
    name: str,
    *,
    learned_iterations=LEARNED_ITERATIONS,
    vbd_iterations=VBD_ITERATIONS,
    before_iterations: int | None = 8,
) -> tuple[dict, dict, tuple | None]:
    """Return ``(learned, vbd, before)`` residual series of scenario ``name``.

    ``learned[K]`` and ``vbd[N]`` are ``(substep_times, residual_after_n)`` arrays from the ``residuals.npz`` of
    each variant that exists; ``before`` is ``(substep_times, residual_before_n)`` of the learned run at
    ``before_iterations`` (or the first learned run found) and ``None`` without any learned run.
    """
    learned, vbd, before = {}, {}, None
    if variants_root is not None:
        for iterations in learned_iterations:
            path = Path(variants_root) / learned_key(iterations) / name / "residuals.npz"
            if not path.is_file():
                continue
            with np.load(path) as data:
                learned[iterations] = (np.asarray(data["substep_times"]), np.asarray(data["residual_after_n"]))
                if before is None or iterations == before_iterations:
                    before = (np.asarray(data["substep_times"]), np.asarray(data["residual_before_n"]))
    if vbd_residuals is not None:
        for iterations in vbd_iterations:
            path = Path(vbd_residuals) / vbd_key(iterations) / name / "residuals.npz"
            if path.is_file():
                with np.load(path) as data:
                    vbd[iterations] = (np.asarray(data["substep_times"]), np.asarray(data["residual_after_n"]))
    return learned, vbd, before


COINCIDE_TOLERANCE = 0.02  # relative spread below which the VBD curves count as one curve


def vbd_coincide(vbd: dict, tolerance: float = COINCIDE_TOLERANCE) -> bool:
    """True when every VBD curve lies within `tolerance` (relative to its median) of every other one: the residual
    then sits on the floor that the tetrahedral discretisation sets for the hex potential, and more VBD iterations
    change nothing (Anka, 2026-10-06: three identical lines must not look like three results)."""
    if len(vbd) < 2:
        return False
    curves = [np.asarray(values, dtype=float) for _, values in (vbd[k] for k in sorted(vbd))]
    n = min(len(c) for c in curves)
    base = curves[-1][:n]
    scale = float(np.median(np.abs(base))) or 1.0
    return all(float(np.max(np.abs(c[:n] - base))) / scale <= tolerance for c in curves[:-1])


def plot_residuals(learned: dict, vbd: dict, before, output: Path, *, window: int = 10, title: str = "") -> Path:
    """Write the per-substep residual plot: solid blue learned curves, dashed orange VBD curves, log axis. VBD
    curves that coincide (`vbd_coincide`) are drawn once and labelled as the discretisation floor."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, surface = report._INK, report._SURFACE
    figure, axis = plt.subplots(figsize=(11, 5.2), dpi=150)
    figure.patch.set_facecolor(surface)
    axis.set_facecolor(surface)
    if before is not None:
        times, values = before
        axis.plot(
            times,
            running_median(values, window),
            color=ink["muted"],
            linewidth=1.2,
            linestyle=":",
            label="before any iteration (inertial guess)",
        )
    for iterations in sorted(learned):
        times, values = learned[iterations]
        axis.plot(
            times,
            running_median(values, window),
            color=LEARNED_COLOURS.get(iterations, report._SERIES_COLORS["learned"]),
            linewidth=2.0,
            solid_joinstyle="round",
            solid_capstyle="round",
            label=f"learned solver, K = {iterations}",
        )
    if vbd_coincide(vbd):
        iterations = sorted(vbd)
        times, values = vbd[iterations[-1]]
        axis.plot(
            times,
            running_median(values, window),
            color=VBD_COLOURS.get(iterations[-1], report._SERIES_COLORS["vbd"]),
            linewidth=1.8,
            linestyle="--",
            label=f"Newton VBD, {' / '.join(str(n) for n in iterations)} iterations (one curve: floor of the hex potential at the tet positions)",
        )
    else:
        for iterations in sorted(vbd):
            times, values = vbd[iterations]
            axis.plot(
                times,
                running_median(values, window),
                color=VBD_COLOURS.get(iterations, report._SERIES_COLORS["vbd"]),
                linewidth=1.8,
                linestyle="--",
                label=f"Newton VBD, {iterations} iterations",
            )
    axis.set_yscale("log")
    axis.set_xlabel("Physical time [s]", color=ink["secondary"])
    axis.set_ylabel("Free-corner force residual [N]", color=ink["secondary"])
    axis.set_title(title, color=ink["primary"], loc="left")
    axis.grid(axis="y", which="major", color=ink["grid"], linewidth=1.0)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(ink["axis"])
    axis.tick_params(colors=ink["muted"], labelsize=9, which="both")
    axis.set_xlim(left=0.0)
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, labelcolor=ink["secondary"])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, facecolor=surface, bbox_inches="tight")
    plt.close(figure)
    return output


def _residual_caption(learned: dict, vbd: dict, before, window: int) -> str:
    parts = [
        "Free-corner force residual of the hex incremental potential (inertia, stable Neo-Hookean, damping) at the "
        f"end of each substep, log axis, running median over {window} substeps"
        + (" (one frame)" if window == scenarios.SUBSTEPS else "")
        + "."
    ]
    if learned:
        parts.append(
            "Solid blue, light to dark: the learned solver after K = "
            + ", ".join(str(k) for k in sorted(learned))
            + " queries per substep."
        )
    if vbd:
        parts.append(
            "Dashed orange, light to dark: Newton VBD after "
            + ", ".join(str(n) for n in sorted(vbd))
            + " iterations per substep, evaluated with the same hex potential at VBD's end-of-substep positions; its "
            "floor comes from the tetrahedral discretisation."
        )
    if vbd and vbd_coincide(vbd):
        parts.append(
            "The VBD curves coincide within 2 % and are drawn once: at these strains the 5-tetrahedra mesh and the "
            "trilinear hex disagree, which sets a floor that VBD reaches with the fewest iterations shown. Here the "
            "metric measures VBD's distance from the hex model, not VBD's convergence; a comparison on VBD's own "
            "tetrahedral energy is pending."
        )
    if before is not None:
        parts.append("Dotted grey: the residual at the inertial guess before any iteration.")
    return " ".join(parts)


# references of the four headline metrics for the "average error" column (Anka, 2026-10-07): the analytic tip of the
# extension; the converged VBD (100 iterations) for the other three
ERROR_REFERENCES = {
    "extension": ("tip_displacement_final", 0.00981),
    "stretch": ("lateral_contraction", 0.770),
    "twist": ("min_centre_jacobian_ratio_peak", 0.862),
    "compression_release": ("length_recovery_ratio", 0.981),
}


def average_error(variant_dir) -> float | None:
    """Mean over the four scenarios of |value - reference| / |reference| from ``<variant_dir>/<scenario>/metrics.json``
    (``ERROR_REFERENCES``); None when the directory is missing or any scenario lacks its metric."""
    if variant_dir is None:
        return None
    errors = []
    for scenario, (key, reference) in ERROR_REFERENCES.items():
        metrics = report._read_json(Path(variant_dir) / scenario / "metrics.json")
        value = (metrics or {}).get(key)
        if value is None:
            return None
        errors.append(abs(float(value) - reference) / abs(reference))
    return float(sum(errors) / len(errors))


def load_timing(
    timing_dir: Path | None,
    vbd_timing: Path | None,
    *,
    learned_iterations=LEARNED_ITERATIONS,
    accuracy_roots: dict | None = None,
    vbd_roots: dict | None = None,
) -> dict | None:
    """Return the timing table data, or ``None`` when ``timing_dir`` is absent or holds no benchmark.

    Learned rows read ``<timing_dir>/lido_K<K>/extension/run.json`` and every sub-directory of ``timing_dir`` with
    such runs (one network each, named by the sub-directory, the run's ``solver`` label in the row); VBD rows read
    the ``vbd<N>_clamp_only`` (or ``vbd<N>``) entries of ``vbd_timing`` for N in 10, 20, 100, 400 when present.
    ``accuracy_roots`` maps a sub-directory name to a directory of ``lido_K<K>/<scenario>/metrics.json`` runs and
    ``vbd_roots`` an iteration count to a ``<scenario>/metrics.json`` directory: they fill the average-error column.
    """
    if timing_dir is None:
        return None
    timing_dir = Path(timing_dir)
    if not timing_dir.is_dir():
        return None
    bases = [
        d
        for d in (timing_dir, *sorted(c for c in timing_dir.iterdir() if c.is_dir()))
        if any(d.glob("lido_K*/extension/run.json"))
    ]
    if not bases:
        return None
    accuracy_roots = accuracy_roots or {}
    rows = []
    for base in bases:
        name = base.name if base != timing_dir else "parity"
        solver = None
        for iterations in learned_iterations:
            run = report._read_json(base / learned_key(iterations) / "extension" / "run.json")
            timing = (run or {}).get("timing") or {}
            if timing.get("step_ms_median") is None:
                continue
            solver = solver or str((run or {}).get("solver") or "Learned intrinsic solver")
            acc_root = accuracy_roots.get(name)
            rows.append(
                {
                    "variant": learned_key(iterations) if name == "parity" else f"{name}:{learned_key(iterations)}",
                    "label": f"{solver}, K = {iterations}",
                    "average_error": average_error(Path(acc_root) / learned_key(iterations)) if acc_root else None,
                    "step_ms": float(timing["step_ms_median"]),
                    "per_query_ms": (
                        None if timing.get("per_query_ms_median") is None else float(timing["per_query_ms_median"])
                    ),
                    "substeps_timed": timing.get("substeps_timed"),
                }
            )
    if not rows:
        return None
    vbd_source = None
    if vbd_timing is not None and Path(vbd_timing).is_file():
        entries = report._read_json(Path(vbd_timing)) or {}
        for iterations in (10, 20, 100, 400):  # the rows present in the timing file (Anka: VBD 10 / 20 / 100)
            entry = entries.get(f"vbd{iterations}_clamp_only") or entries.get(f"vbd{iterations}")
            if entry and entry.get("step_ms_median") is not None:
                rows.append(
                    {
                        "variant": vbd_key(iterations),
                        "label": f"Newton VBD, {iterations} iterations",
                        "average_error": average_error((vbd_roots or {}).get(iterations)),
                        "step_ms": float(entry["step_ms_median"]),
                        "per_query_ms": None,
                        "substeps_timed": entry.get("substeps_timed"),
                    }
                )
                vbd_source = str(vbd_timing)
    return {"rows": rows, "learned_source": ", ".join(str(b) for b in bases), "vbd_source": vbd_source}


TIMING_LAYOUTS = ("rows", "combined")


def combined_timing_rows(rows: list, error_from: str | None = None) -> tuple[dict, list]:
    """Per iteration count K, the best step time and the best per-query time over every learned network of the
    timing rows (Anka, 2026-10-07: one "learned solver" in the table), and the VBD rows. The average error comes
    from the network `error_from` ("parity" for the rows without a prefix, else the timing sub-directory name);
    without it, the best error over the networks."""
    learned: dict = {}
    vbd = []
    for row in rows:
        m = re.search(r"^(?:([^:]+):)?lido_K(\d+)$", row["variant"])
        if m is None:
            vbd.append(row)
            continue
        network, k = m.group(1) or "parity", int(m.group(2))
        best = learned.setdefault(k, {"step_ms": None, "per_query_ms": None, "average_error": None})
        for key in ("step_ms", "per_query_ms"):
            value = row.get(key)
            if value is not None and (best[key] is None or value < best[key]):
                best[key] = value
        error = row.get("average_error")
        if error is not None:
            if error_from is None:
                if best["average_error"] is None or error < best["average_error"]:
                    best["average_error"] = error
            elif network == error_from:
                best["average_error"] = error
    return dict(sorted(learned.items())), vbd


def _combined_timing_table(rows: list, error_from: str | None = None) -> str:
    """Metrics as rows, solvers as columns: the learned solver per K (best time of the measured networks, the error
    of `error_from` or the best), then VBD."""
    learned, vbd = combined_timing_rows(rows, error_from)
    head = ['<th class="metric"></th>']
    head += [_cell("th", f"K = {k}", ["divider"] if i == 0 else []) for i, k in enumerate(learned)]
    head += [
        _cell("th", f"{html.escape(r['label']).replace('Newton VBD, ', '')}", ["divider"] if i == 0 else [])
        for i, r in enumerate(vbd)
    ]
    groups = (
        f'<tr><th class="metric"></th><th colspan="{len(learned)}" class="group divider">Learned solver, iterations per substep</th>'
        + (f'<th colspan="{len(vbd)}" class="group divider">Newton VBD, iterations per substep</th>' if vbd else "")
        + "</tr>"
    )

    def fmt(value, kind):
        if value is None:
            return MISSING
        return f"{100 * value:.1f} %" if kind == "error" else f"{value:.2f} ms"

    lines = []
    for label, key, kind in (
        ("Step time per substep (median)", "step_ms", "ms"),
        ("Time per iteration (median)", "per_query_ms", "ms"),
        ("Average error over the four tests", "average_error", "error"),
    ):
        cells = [f'<th class="metric">{label}</th>']
        cells += [_cell("td", fmt(b[key], kind), ["divider"] if i == 0 else []) for i, b in enumerate(learned.values())]
        cells += [_cell("td", fmt(r.get(key), kind), ["divider"] if i == 0 else []) for i, r in enumerate(vbd)]
        lines.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="variants timing-combined"><thead>{groups}<tr>{"".join(head)}</tr></thead><tbody>{"".join(lines)}</tbody></table>'


def timing_html(timing: dict | None, layout: str = "rows", error_from: str | None = None) -> str:
    """Return the timing card, or an empty string without timing data. `layout` "rows": one row per measured
    network and K; "combined" (Anka, 2026-10-07): metrics as rows and one learned-solver column per K that shows
    the best step time and the best average error over the measured networks, then the VBD columns."""
    if not timing or not timing.get("rows"):
        return ""
    if layout == "combined":
        return (
            '<article class="card timing" id="timing"><h2>Step timing on an idle GPU</h2>'
            "<p>Median wall time of one substep of the extension scenario (dt = 1/300 s, 4961 corners), measured on an "
            "otherwise idle GPU after warm-up. The learned solver's time per iteration is the step time divided by K; "
            "Newton VBD comes from its own benchmark of the same beam with the clamp only. The average error is the "
            "mean over the four tests of |value - reference| / |reference| for the headline metric of each test: tip "
            "displacement against the analytic 9.81 mm, lateral contraction against 0.770, min centre Jacobian at the "
            "twist peak against 0.862, length recovery against 0.981 (the last three from VBD with 100 iterations). "
            + (
                "Each learned-solver column shows the best time measured at that iteration count."
                if error_from
                else "Each learned-solver column shows the best time and the best error measured at that iteration count."
            )
            + f"</p>{_combined_timing_table(timing['rows'], error_from)}</article>"
        )
    body = []
    for row in timing["rows"]:
        per_query = MISSING if row["per_query_ms"] is None else f"{row['per_query_ms']:.2f} ms"
        error = row.get("average_error")
        error_text = MISSING if error is None else f"{100 * error:.1f} %"
        body.append(
            f"<tr><td>{html.escape(row['label'])}</td><td>{row['step_ms']:.2f} ms</td><td>{html.escape(per_query)}</td>"
            f"<td>{html.escape(error_text)}</td></tr>"
        )
    return (
        '<article class="card timing" id="timing"><h2>Step timing on an idle GPU</h2>'
        "<p>Median wall time of one substep of the extension scenario (dt = 1/300 s, 4961 corners), measured on an "
        "otherwise idle GPU after warm-up. The learned solver's per-query time is the step time divided by K; "
        "Newton VBD rows come from its own benchmark of the same beam with the clamp only. The average error is the "
        "mean over the four tests of |value - reference| / |reference| for the headline metric of each test: tip "
        "displacement against the analytic 9.81 mm, lateral contraction against 0.770, min centre Jacobian at the "
        "twist peak against 0.862, length recovery against 0.981 (the last three from VBD with 100 iterations).</p>"
        "<table><thead><tr><th>Variant</th><th>Step time (median)</th><th>Per query (median)</th>"
        "<th>Average error over the four tests</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></article>"
    )


def _variants_note(present: dict, learned_iterations, vbd_iterations) -> str:
    learned_present = [k for k in learned_iterations if any(p.get(learned_key(k)) for p in present.values())]
    vbd_present = [n for n in vbd_iterations if any(p.get(vbd_key(n)) for p in present.values())]
    return (
        "<p>Each metrics table lists the learned solver at K = "
        + ", ".join(str(k) for k in learned_iterations)
        + " network queries per substep (runs on disk: "
        + (", ".join(str(k) for k in learned_present) or "none")
        + ") and Newton VBD at "
        + ", ".join(str(n) for n in vbd_iterations)
        + " Gauss-Seidel iterations per substep (runs on disk: "
        + (", ".join(str(n) for n in vbd_present) or "none")
        + f"), next to the analytic value where one exists; {MISSING} marks a variant without a run. The clips and the "
        "verdicts use the two tabulated runs as before. Below each table a plot follows the free-corner force residual "
        "of the hex incremental potential over time for every variant.</p>"
    )


def _extension_series(metrics: dict, references: dict, checkpoint: dict, vbd_settings: dict) -> list[dict]:
    """Return the tip-displacement series of the old extension plot, unchanged."""
    series = []
    for solver, label in report.SOLVERS:
        entry = metrics[solver]
        if entry and entry.get("tip_displacement_series") and entry.get("series_times"):
            iterations = (
                checkpoint["iterations_per_substep"] if solver == "learned" else vbd_settings["iterations_per_substep"]
            )
            suffix = f" ({iterations} iterations)" if iterations is not None else ""
            series.append(
                {
                    "label": label + suffix,
                    "times": [float(value) for value in entry["series_times"]],
                    "values_mm": [1e3 * float(value) for value in entry["tip_displacement_series"]],
                    "color": report._SERIES_COLORS[solver],
                }
            )
    for iterations, entry in sorted(references.items()):
        color = report._SERIES_COLORS.get(f"vbd_iter{iterations}")
        if color and entry.get("tip_displacement_series") and entry.get("series_times"):
            series.append(
                {
                    "label": f"Newton VBD ({iterations} iterations)",
                    "times": [float(value) for value in entry["series_times"]],
                    "values_mm": [1e3 * float(value) for value in entry["tip_displacement_series"]],
                    "color": color,
                }
            )
    return series


def _section_html(
    scenario,
    rows,
    states,
    verdict,
    videos,
    data_links,
    plot,
    residual_plot,
    residual_caption,
    table,
    checkpoint,
    vbd_settings,
) -> str:
    title = scenario.name.replace("_", " and ") if scenario.name == "compression_release" else scenario.name
    state_lines = "".join(
        f"<li>{html.escape(name)}: {html.escape(states[solver]['text'])}.</li>" for solver, name in report.SOLVERS
    )
    plot_html = (
        f'<div class="plot"><img src="{html.escape(plot, quote=True)}" alt="Tip displacement per frame for the extension scenario">'
        f'<p class="caption">Mean z displacement of the far face per recorded frame. The grey line is the small-strain analytic '
        f"value; additional Newton VBD series, when present, rerun the same scenario with more iterations per substep.</p></div>"
        if plot
        else ""
    )
    residual_html = (
        f'<div class="plot"><img src="{html.escape(residual_plot, quote=True)}" '
        f'alt="Force residual against time for the {html.escape(title)} scenario, one curve per variant">'
        f'<p class="caption">{html.escape(residual_caption)}</p></div>'
        if residual_plot
        else ""
    )
    links = " · ".join(
        f'<a href="{html.escape(href, quote=True)}">{html.escape(label)}</a>' for label, href in data_links
    )
    clip_links = " · ".join(
        f'<a href="{html.escape(videos[solver], quote=True)}">{html.escape(label)} clip</a>'
        for solver, label in report.SOLVERS
        if solver in videos
    )
    downloads = " · ".join(part for part in (clip_links, links) if part)
    return (
        f'<article class="card" id="{html.escape(scenario.name)}"><h2>{html.escape(title.capitalize())} '
        f'<span class="badge {html.escape(verdict["status"])}">{html.escape(verdict["label"])}</span></h2>'
        f"<p>{html.escape(report._schedule_text(scenario))}</p>"
        f"{report._video_html(videos, scenario.name, checkpoint, vbd_settings)}"
        f"{table}"
        f"<ul>{state_lines}</ul>{plot_html}{residual_html}"
        f'<p class="note">{" ".join(html.escape(sentence) for sentence in verdict["sentences"])}</p>'
        + (f"<p>{downloads}</p>" if downloads else "")
        + "</article>"
    )


def _variant_label(key: str) -> str:
    return (
        f"Learned K = {key.removeprefix('lido_K')}"
        if key.startswith("lido_K")
        else f"Newton VBD {key.removeprefix('vbd_iter')} iterations"
    )


def build_site(
    root: Path,
    *,
    variants_root: Path | None = None,
    vbd_residuals: Path | None = None,
    timing: Path | None = None,
    vbd_timing: Path | None = None,
    site: Path | None = None,
    names=None,
    campaign: str = "v4",
    window: int = 10,
    learned_iterations=LEARNED_ITERATIONS,
    vbd_iterations=VBD_ITERATIONS,
    accuracy_roots: dict | None = None,
    timing_layout: str = "rows",
    timing_error_from: str | None = None,
) -> dict:
    """Write ``index.html``, ``report.json`` and ``plots/residual_<scenario>.png`` into ``site``; return the report."""
    root = Path(root)
    site = root / "site" if site is None else Path(site)
    names = list(names or scenarios.SCENARIOS)
    learned_iterations, vbd_iterations = tuple(learned_iterations), tuple(vbd_iterations)
    site.mkdir(parents=True, exist_ok=True)
    staged = report.stage_renders(root, names)
    references = report._reference_runs(root)
    vbd_roots = {10: root / "vbd_iter10", 20: root / "vbd_iter20", 100: root / "vbd", 400: root / "vbd_iter400"}
    accuracy = dict(accuracy_roots or {})
    if variants_root is not None:
        accuracy.setdefault("parity", Path(variants_root))
    timing_data = load_timing(
        timing, vbd_timing, learned_iterations=learned_iterations, accuracy_roots=accuracy, vbd_roots=vbd_roots
    )
    step_times = {row["variant"]: row["step_ms"] for row in (timing_data or {}).get("rows", [])}
    learned_runs = [report._read_json(root / "learned" / name / "run.json") for name in names]
    vbd_runs = [report._read_json(root / "vbd" / name / "run.json") for name in names]
    learned_run = next((run for run in learned_runs if run), None) or {}
    vbd_run = next((run for run in vbd_runs if run), None) or {}
    checkpoint = {
        "campaign": campaign,
        "epoch": learned_run.get("checkpoint_epoch"),
        "path": learned_run.get("checkpoint"),
        "sha256": learned_run.get("checkpoint_sha256"),
        "iterations_per_substep": learned_run.get("iterations_per_substep"),
    }
    vbd_settings = {
        "iterations_per_substep": (vbd_run.get("solver") or {}).get("iterations_per_substep"),
        "newton_version": (vbd_run.get("environment") or {}).get("newton_version"),
        "newton_git_revision": (vbd_run.get("environment") or {}).get("newton_git_revision"),
    }
    baseline = (checkpoint["iterations_per_substep"], vbd_settings["iterations_per_substep"])
    sections, report_scenarios, verdict_items, present = [], [], [], {}
    for index, name in enumerate(names):
        scenario = scenarios.SCENARIOS[name]
        metrics = {solver: report._read_json(root / solver / name / "metrics.json") for solver, _ in report.SOLVERS}
        runs = {"learned": learned_runs[index], "vbd": vbd_runs[index]}
        states = {solver: report._solver_state(metrics[solver], runs[solver]) for solver, _ in report.SOLVERS}
        variants = variant_metrics(
            root,
            variants_root,
            name,
            learned_iterations=learned_iterations,
            vbd_iterations=vbd_iterations,
            baseline=baseline,
        )
        present[name] = {key: entry is not None for key, entry in variants.items()}
        rows = assemble_rows(
            name, variants, baseline=baseline, learned_metrics=metrics["learned"], vbd_metrics=metrics["vbd"]
        )
        verdict = report._verdict(scenario, rows, states, references, vbd_settings["iterations_per_substep"])
        videos = {}
        for solver, _ in report.SOLVERS:
            clip = staged.get((solver, name))
            if clip is not None:
                target = site / "videos" / f"{solver}_{name}.mp4"
                report._copy(clip, target)
                videos[solver] = target.relative_to(site).as_posix()
                poster = root / "renders" / f"{solver}_{name}" / "initial.png"
                if poster.is_file():
                    report._copy(poster, site / "posters" / f"{solver}_{name}.png")
                    videos[f"{solver}_poster"] = f"posters/{solver}_{name}.png"
        composite = root / "renders" / f"side_by_side_{name}.mp4"
        if composite.is_file() and len([solver for solver, _ in report.SOLVERS if solver in videos]) == 2:
            report._copy(composite, site / "videos" / composite.name)
            videos["side_by_side"] = f"videos/{composite.name}"
        data_links = []
        for solver, label in report.SOLVERS:
            for kind in ("metrics", "run"):
                source = root / solver / name / f"{kind}.json"
                if source.is_file():
                    target = site / "data" / f"{solver}_{name}_{kind}.json"
                    report._copy(source, target)
                    data_links.append((f"{label} {kind}", target.relative_to(site).as_posix()))
        tabulated_keys = {learned_key(baseline[0]), vbd_key(baseline[1])}
        for key, entry in variants.items():
            if entry is not None and key not in tabulated_keys:
                target = site / "data" / f"{key}_{name}_metrics.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(entry, indent=1, allow_nan=False) + "\n")
                data_links.append((f"{_variant_label(key)} metrics", target.relative_to(site).as_posix()))
        plot = None
        if name == "extension":
            series = _extension_series(metrics, references, checkpoint, vbd_settings)
            if series:
                plot = "plots/extension_tip_displacement.png"
                report._plot_extension(series, 1e3 * scenarios.analytic_extension_tip_displacement(), site / plot)
        learned_residuals, vbd_residual_series, before = load_residuals(
            variants_root,
            vbd_residuals,
            name,
            learned_iterations=learned_iterations,
            vbd_iterations=vbd_iterations,
            before_iterations=baseline[0],
        )
        residual_plot = residual_caption = None
        if learned_residuals or vbd_residual_series:
            residual_plot = f"plots/residual_{name}.png"
            plot_residuals(
                learned_residuals,
                vbd_residual_series,
                before,
                site / residual_plot,
                window=window,
                title=RESIDUAL_TITLES.get(name, name),
            )
            residual_caption = _residual_caption(learned_residuals, vbd_residual_series, before, window)
        table = table_html(
            rows,
            learned_iterations=learned_iterations,
            vbd_columns=shown_vbd_columns(variants, vbd_iterations),
            baseline=baseline,
            step_times=step_times,
        )
        sections.append(
            _section_html(
                scenario,
                rows,
                states,
                verdict,
                videos,
                data_links,
                plot,
                residual_plot,
                residual_caption,
                table,
                checkpoint,
                vbd_settings,
            )
        )
        report_scenarios.append(
            {
                "name": name,
                "status": verdict["status"],
                "verdict": verdict["sentences"],
                "states": states,
                "variants_present": present[name],
                "rows": [
                    {
                        key: row[key]
                        for key in (
                            "key",
                            "label",
                            "values",
                            "variants",
                            "analytic",
                            "analytic_note",
                            "display",
                            "relative",
                        )
                    }
                    for row in rows
                ],
                "videos": videos,
                "plot": plot,
                "residual_plot": residual_plot,
                "residual_variants": {
                    "learned": sorted(learned_residuals),
                    "vbd": sorted(vbd_residual_series),
                },
            }
        )
        verdict_items.append((scenario, verdict))
    counts = {}
    for _, verdict in verdict_items:
        counts[verdict["status"]] = counts.get(verdict["status"], 0) + 1
    summary = {
        "title": report.TITLE,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pull_request": report.PULL_REQUEST_URL,
        "checkpoint": checkpoint,
        "vbd": vbd_settings,
        "reference_iterations": sorted(references),
        "variants": {
            "learned_iterations": list(learned_iterations),
            "vbd_iterations": list(vbd_iterations),
            "variants_root": None if variants_root is None else str(variants_root),
            "vbd_residuals": None if vbd_residuals is None else str(vbd_residuals),
            "present": present,
        },
        "timing": timing_data,
        "scenarios": report_scenarios,
        "verdict_counts": counts,
    }
    page_sections = [_variants_note(present, learned_iterations, vbd_iterations), *sections]
    page = report._page_html(page_sections, verdict_items, checkpoint, vbd_settings, references)
    page = page.replace("</style>", _EXTRA_STYLE + "</style>", 1)
    # the speed and average-error table is the last thing on the page (Anka, 2026-10-07)
    tail = '<p><a href="report.json">'
    card = timing_html(timing_data, timing_layout, timing_error_from)
    page = page.replace(tail, card + tail, 1) if tail in page else page.replace("</body>", card + "</body>", 1)
    temporary = site / "report.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temporary.replace(site / "report.json")
    temporary = site / "index.html.tmp"
    temporary.write_text(page)
    temporary.replace(site / "index.html")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--root", type=Path, required=True, help="report root with learned/, vbd/, vbd_iter*/, renders/"
    )
    parser.add_argument("--variants-root", type=Path, help="directory with lido_K<K>/<scenario>/ learned variant runs")
    parser.add_argument("--vbd-residuals", type=Path, help="directory with vbd_iter<N>/<scenario>/residuals.npz")
    parser.add_argument(
        "--timing", type=Path, help="idle-GPU timing benchmark root (omit to leave out the timing table)"
    )
    parser.add_argument(
        "--timing-layout",
        choices=TIMING_LAYOUTS,
        default="rows",
        help="'rows': one row per network and K; 'combined': metrics as rows, one learned-solver column per K with "
        "the best time and error over the measured networks, then VBD (Anka, 2026-10-07)",
    )
    parser.add_argument(
        "--timing-error-from",
        default=None,
        metavar="NAME",
        help="combined layout: take the average-error row from this network ('parity' or a timing sub-directory "
        "name) instead of the best over the networks",
    )
    parser.add_argument("--vbd-timing", type=Path, help="vbd_timing.json of the VBD step benchmark")
    parser.add_argument(
        "--accuracy",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="accuracy runs (lido_K<K>/<scenario>/metrics.json) of a timing sub-directory NAME, for the average-error column",
    )
    parser.add_argument("--out", type=Path, help="site output directory (default <root>/site)")
    parser.add_argument(
        "--scenarios", nargs="+", choices=sorted(scenarios.SCENARIOS), help="scenario subset in page order"
    )
    parser.add_argument("--campaign", default="v4")
    parser.add_argument("--window", type=int, default=10, help="running-median window in substeps (10 = one frame)")
    parser.add_argument("--learned-iterations", nargs="+", type=int, default=list(LEARNED_ITERATIONS))
    parser.add_argument("--vbd-iterations", nargs="+", type=int, default=list(VBD_ITERATIONS))
    args = parser.parse_args(argv)
    summary = build_site(
        args.root,
        variants_root=args.variants_root,
        vbd_residuals=args.vbd_residuals,
        timing=args.timing,
        vbd_timing=args.vbd_timing,
        timing_layout=args.timing_layout,
        timing_error_from=args.timing_error_from,
        site=args.out,
        names=args.scenarios,
        campaign=args.campaign,
        window=args.window,
        learned_iterations=args.learned_iterations,
        vbd_iterations=args.vbd_iterations,
        accuracy_roots={a.split("=", 1)[0]: Path(a.split("=", 1)[1]) for a in args.accuracy if "=" in a},
    )
    site = args.root / "site" if args.out is None else args.out
    print(
        json.dumps(
            {
                "site": str(site),
                "verdicts": {entry["name"]: entry["status"] for entry in summary["scenarios"]},
                "variants_present": {
                    name: sorted(key for key, on in flags.items() if on)
                    for name, flags in summary["variants"]["present"].items()
                },
                "residual_plots": {entry["name"]: entry["residual_plot"] for entry in summary["scenarios"]},
                "timing_table": summary["timing"] is not None,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
