# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The benchmark page (design section 6): one `index.html` built from `benchmark.json`.

Sections: the headline table (`G` with CI and cluster count, digits above the floor, per size and regime, the
per-body median, failed and wall-crossing counts, the multi-minimum fraction per regime, survivors, rest bias, ms
per query in both speed columns, the beam verdict, the step cap and its source, the measured wall time); one compact
table per tier; the excluded-states table; the compare matrix (metrics as rows, checkpoints as columns, the paired
marks); links to the raw files. No inline media. The table helper is about 30 lines; `STYLE` is the style constant
of the old package's `fem_accuracy_report._STYLE`, copied here because that package is read-only. Published
through `render_scenes.publish`.
"""

from __future__ import annotations

import html
import math
from pathlib import Path

from .schema import PASSES, REGIMES, SIZE_CLASSES, BenchmarkResult, CheckpointResult, Manifest

STYLE = """
body{font:17px/1.5 system-ui,sans-serif;max-width:1200px;margin:28px auto;padding:0 18px;color:#223844;background:#f5f8fa}
h1{line-height:1.2} .lead{max-width:85ch} .card{background:white;padding:22px;margin:24px 0;border-radius:12px;box-shadow:0 2px 14px #d8e2e8}
.badge{font-size:.7em;color:#85501e;margin-left:1em} .badge.agreement{color:#1f6f43} .badge.failure,.badge.inversion,.badge.disagreement{color:#a13a2f} .badge.missing{color:#526976}
table{border-collapse:collapse;width:100%;margin:14px 0;font-variant-numeric:tabular-nums}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid #e3ebf0;vertical-align:top} th:first-child,td:first-child{text-align:left}
thead th{color:#526976;font-weight:600;font-size:.85em} td small{color:#526976}
.note{background:#f2f6f8;padding:12px 14px;border-radius:8px;font-size:.95em}
.failure{background:#fff0df;padding:12px;overflow-wrap:anywhere} a{color:#087b91} .verdicts li{margin:10px 0}
"""
"""Copied from `experiments/learned_intrinsic_solver/fem_accuracy_report._STYLE` (video rules dropped)."""

PAGE_NAME = "index.html"
MISSING = "n/a"
SPEED_COMMAND = "python -m experiments.lido.bench_query --plane"
BEAM_COMMAND = (
    "python -m experiments.lido.fem_accuracy --checkpoint <ckpt> --iterations 4 8 16 --deterministic --out <dir>"
)


def table_html(
    headers: list[str], rows: list[list[str]], *, caption: str | None = None, classes: list[list[str]] | None = None
) -> str:
    """One HTML table: escaped header and cell text, an optional caption, optional per-cell class lists (aligned
    with `rows`). The only table builder of the page."""
    parts = ["<table>"]
    if caption:
        parts.append(f"<caption>{html.escape(caption)}</caption>")
    parts.append("<thead><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in headers) + "</tr></thead>")
    parts.append("<tbody>")
    for i, row in enumerate(rows):
        row_classes = classes[i] if classes is not None and i < len(classes) else []
        cells = []
        for j, cell in enumerate(row):
            cls = row_classes[j] if j < len(row_classes) and row_classes[j] else ""
            attr = f' class="{html.escape(cls)}"' if cls else ""
            cells.append(f"<td{attr}>{html.escape(str(cell))}</td>")
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.append("</tbody></table>")
    return "\n".join(parts)


def pct(S) -> float | None:
    """Error left after 8 queries in percent, 100 * 10^S, for a log10 ratio S (Anka, 2026-10-16: pages show this,
    never S itself); None stays None, non-finite stays non-finite."""
    if S is None:
        return None
    try:
        return 100.0 * 10.0 ** float(S)
    except (TypeError, ValueError):
        return None


def pct_ci_text(interval) -> str:
    if interval is None:
        return MISSING
    return f"[{fmt(pct(interval.lo), 1)}, {fmt(pct(interval.hi), 1)}] % (n = {interval.cluster_count})"


def fmt(value, digits: int = 3) -> str:
    """Cell text of a number: fixed digits, `MISSING` for None or non-finite, integers as they are."""
    if value is None:
        return MISSING
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return MISSING
        if value != 0.0 and (abs(value) < 10.0 ** (-digits) or abs(value) >= 10.0**6):
            return f"{value:.{digits}g}"
        return f"{value:.{digits}f}"
    return str(value)


def _ranked(result: BenchmarkResult) -> list[str]:
    labels = [label for label in result.ranking if label in result.checkpoints]
    return labels + sorted(label for label in result.checkpoints if label not in labels)


def _summary(ck: CheckpointResult, pass_name: str):
    pass_result = ck.passes.get(pass_name)
    return None if pass_result is None else pass_result.summary


def _ci_text(interval) -> str:
    if interval is None:
        return MISSING
    return f"[{fmt(interval.lo)}, {fmt(interval.hi)}] (n = {interval.cluster_count})"


def _leader_mark(result: BenchmarkResult, label: str, metric: str = "S") -> str:
    """The paired marks of `label` against the leader on `metric`: "leader", "tied", "worse*" (raw), "worse**"
    (Holm), or "worse" without a significant mark."""
    ranked = _ranked(result)
    if not ranked or label == ranked[0]:
        return "leader"
    for c in result.paired:
        if c.a == ranked[0] and c.b == label and c.metric == metric:
            if c.tied:
                return "tied with leader"
            marks = ("*" if c.significant_raw else "") + ("*" if c.significant_holm else "")
            return f"worse{marks}" if marks else "worse (not significant)"
    return MISSING


def headline_table(result: BenchmarkResult, manifest: Manifest | None = None) -> str:
    """The headline table: one column per checkpoint in ranking order."""
    labels = _ranked(result)
    pass_name = result.headline_pass
    rows: list[list[str]] = []

    def row(name: str, cell) -> None:
        rows.append([name] + [cell(result.checkpoints[label]) for label in labels])

    def from_summary(attr, digits=3):
        def cell(ck):
            s = _summary(ck, pass_name)
            return MISSING if s is None else fmt(getattr(s, attr), digits)

        return cell

    reference_free = bool(getattr(manifest, "reference_free", False)) if manifest is not None else False
    ratio_name = "residual_8 / residual_0" if reference_free else "rho_8"
    row("Rank", lambda ck: str(labels.index(ck.checkpoint.label) + 1))
    row("Eligible", lambda ck: fmt(ck.eligible))
    row(
        f"Error left after 8 queries, % of the start ({pass_name}, {PASSES.get(pass_name, pass_name)}; 100 x the class mean of {ratio_name} in log10)",
        lambda ck: fmt(pct(getattr(_summary(ck, pass_name), "S", None)), 1),
    )
    row("Error left, 95 % CI (clusters)", lambda ck: pct_ci_text(getattr(_summary(ck, pass_name), "S_ci", None)))
    row("Residual after 8 queries, class mean (N)", from_summary("residual_n_8"))
    row("Energy removed by 8 queries, fraction of the start energy", from_summary("energy_change_8", 4))
    row("Against the leader (error left)", lambda ck: _leader_mark(result, ck.checkpoint.label))
    row("Digits above the floor", from_summary("digits_above_floor"))
    row(
        "Error left against the reference solution, % (r_8, no wall crossings)",
        lambda ck: fmt(pct(getattr(_summary(ck, pass_name), "S_E", None)), 1),
    )
    row("Per-body median error left, %", lambda ck: fmt(pct(getattr(_summary(ck, pass_name), "body_median", None)), 1))
    for c in SIZE_CLASSES:
        row(
            f"Error left per class, %: {c}",
            lambda ck, c=c: fmt(pct((getattr(_summary(ck, pass_name), "class_means", None) or {}).get(c)), 1),
        )
    for r in REGIMES:
        row(
            f"Error left per regime, %: {r}",
            lambda ck, r=r: fmt(pct((getattr(_summary(ck, pass_name), "regime_means", None) or {}).get(r)), 1),
        )
    row("Error left over the other driver's states, %", _other_driver_cell(pass_name))
    row(
        "Error left over own-trajectory states, %",
        lambda ck: fmt(pct(getattr(_summary(ck, pass_name), "S_own_driver", None)), 1),
    )
    row("Failed states", from_summary("failed_count"))
    row("Excluded states", from_summary("excluded_count"))
    row("Failure column (failed + excluded)", from_summary("failure_count"))
    row("Wall-crossing states", from_summary("wall_crossing_count"))
    row("Regression fraction", from_summary("regression_fraction"))
    for other in PASSES:
        if other != pass_name:
            row(
                f"Error left, % ({other}, {PASSES[other]})",
                lambda ck, other=other: fmt(pct(getattr(_summary(ck, other), "S", None)), 1),
            )
    if manifest is not None:
        for r in REGIMES:
            rows.append([f"Multi-minimum fraction: {r}"] + [fmt(manifest.multi_minimum_fraction.get(r))] * len(labels))
    row(
        "Rollout survivors",
        lambda ck: MISSING if ck.rollout is None else f"{ck.rollout.survivors} / {len(ck.rollout.scenes)}",
    )
    row("Momentum drift", lambda ck: MISSING if ck.rollout is None else fmt(ck.rollout.momentum_drift, 4))
    row("Rest bias, mean (cells per query)", lambda ck: fmt(_rest_bias(ck)))
    row("Speed tool (ms per query)", _speed_cell)
    row("Beam tool verdict", _beam_cell)
    row("Step cap", lambda ck: fmt(ck.checkpoint.step_cap, 4))
    row("Step cap source", lambda ck: ck.checkpoint.step_cap_source or MISSING)
    row("Epoch", lambda ck: fmt(ck.checkpoint.epoch))
    row("Wall time (s)", lambda ck: ", ".join(f"{k} {fmt(v, 0)}" for k, v in ck.wall_seconds.items()) or MISSING)
    return table_html(["Quantity", *labels], rows, caption="Headline")


def _other_driver_cell(pass_name: str):
    """The cell of `S_other_driver` with the design's check against `R` (section 4): "within R" or "OUTSIDE R"
    after the value when `driver_split_ok` is known."""

    def cell(ck):
        s = _summary(ck, pass_name)
        if s is None:
            return MISSING
        text = fmt(pct(s.S_other_driver), 1) + " %"
        if s.driver_split_ok is None:
            return text
        return f"{text} ({'within R' if s.driver_split_ok else 'OUTSIDE R'})"

    return cell


def _rest_bias(ck: CheckpointResult) -> float | None:
    if ck.rollout is None:
        return None
    values = [s.rest_bias_mean for s in ck.rollout.scenes if s.rest_bias_mean is not None]
    return sum(values) / len(values) if values else None


def _speed_cell(ck: CheckpointResult) -> str:
    """The speed dict as recorded (this version runs no speed tool, so it is "not run" unless a run was stored)."""
    speed = ck.speed
    if not speed:
        return "not run"
    if speed.get("skipped"):
        return f"skipped: {speed['skipped']}"
    return ", ".join(f"{k} {fmt(v)}" for k, v in speed.items() if not isinstance(v, (dict, list))) or MISSING


def _beam_cell(ck: CheckpointResult) -> str:
    beam = ck.beam
    if not beam:
        return "not run"
    if beam.get("skipped"):
        return f"skipped: {beam['skipped']}"
    runs = beam.get("runs") or []
    bad = [r for r in runs if r.get("failure")]
    return f"{len(runs) - len(bad)} of {len(runs)} runs finite" if runs else MISSING


def tier_a_table(result: BenchmarkResult, pass_name: str) -> str:
    """Compact tier A table of one pass: per size class and regime the error left (percent), the error left against the
    reference, failed and wall-crossing counts,
    through `stats.group_summary` (the headline's own aggregation, so the "all" row equals the headline)."""
    from .stats import group_summary

    labels = _ranked(result)
    headers = ["Group"] + [f"{label}: error left % | vs reference % | failed | wall" for label in labels]
    rows: list[list[str]] = []
    groups = [("all", lambda s: True)]
    groups += [(f"class {c}", lambda s, c=c: s.size_class == c) for c in SIZE_CLASSES]
    groups += [(f"regime {r}", lambda s, r=r: s.regime == r) for r in REGIMES]
    for name, keep in groups:
        row = [name]
        for label in labels:
            pass_result = result.checkpoints[label].passes.get(pass_name)
            if pass_result is None:
                row.append(MISSING)
                continue
            states = [s for s in pass_result.states if keep(s) and not s.excluded]
            if not states:
                row.append(MISSING)
                continue
            S, S_E, failed, wall = group_summary(states)
            row.append(f"{fmt(pct(S), 1)} | {fmt(pct(S_E), 1)} | {failed} | {wall}")
        rows.append(row)
    return table_html(headers, rows, caption=f"Tier A, pass {pass_name} ({PASSES.get(pass_name, pass_name)})")


def ranked_tier_b(result: BenchmarkResult) -> list[str]:
    """The tier B order (2026-10-12): the checkpoints with rollouts by survivors (more first), then by the mean
    over their scenes of the step-mean residual (less first), ties in tier A order; checkpoints without rollouts
    follow in tier A order. Tier A and tier B are summarised separately, so each table ranks by its own numbers."""
    tier_a = _ranked(result)
    with_rollout = [label for label in tier_a if result.checkpoints[label].rollout is not None]

    def key(label: str):
        b = result.checkpoints[label].rollout
        res = [s.residual_n_mean for s in b.scenes if math.isfinite(s.residual_n_mean)]
        return (-int(b.survivors), sum(res) / len(res) if res else float("inf"), tier_a.index(label))

    return sorted(with_rollout, key=key) + [label for label in tier_a if label not in with_rollout]


def tier_b_table(result: BenchmarkResult) -> str:
    """Compact tier B table: survivors, failure kinds and steps, penetration, inverted cells, edge ratios, rest bias."""
    headers = [
        "Rank",
        "Checkpoint",
        "Survivors",
        "Failures (scene: kind at step)",
        "Steps",
        "Max penetration (r)",
        "Penetration at step end, max (r)",
        "Steps above the penetration limit",
        "Inverted cells (final, sum)",
        "Edge ratio P99 (worst)",
        "Edge ratio max (worst)",
        "Rest bias mean / max",
        "Momentum drift",
        "Residual median (N)",
        "Residual mean (N)",
        "Energy change median",
        "Pair count median",
        "Seconds",
    ]
    rows = []
    for rank, label in enumerate(ranked_tier_b(result), start=1):
        ck = result.checkpoints[label]
        b = ck.rollout
        if b is None:
            rows.append([str(rank), label] + ["not run"] + [MISSING] * (len(headers) - 3))
            continue
        failures = [f"{s.scene_index}: {s.failure_kind} at {s.failure_step}" for s in b.scenes if not s.survived]
        pen = [s.penetration_max_r for s in b.scenes]
        pen_end = [s.penetration_end_max_r for s in b.scenes if math.isfinite(s.penetration_end_max_r)]
        over = [s.penetration_over_fraction for s in b.scenes if math.isfinite(s.penetration_over_fraction)]
        p99 = [s.edge_ratio_p99 for s in b.scenes if math.isfinite(s.edge_ratio_p99)]
        pmax = [s.edge_ratio_max for s in b.scenes if math.isfinite(s.edge_ratio_max)]
        bias = [s.rest_bias_mean for s in b.scenes if s.rest_bias_mean is not None]
        bias_max = [s.rest_bias_max for s in b.scenes if s.rest_bias_max is not None]
        res = [s.residual_n_median for s in b.scenes if math.isfinite(s.residual_n_median)]
        res_mean = [s.residual_n_mean for s in b.scenes if math.isfinite(s.residual_n_mean)]
        ec = [s.energy_change_median for s in b.scenes if math.isfinite(s.energy_change_median)]
        pairs = [s.pair_count_median for s in b.scenes if math.isfinite(s.pair_count_median)]
        rows.append(
            [
                str(rank),
                label,
                f"{b.survivors} / {len(b.scenes)}",
                "; ".join(failures) or "none",
                str(b.steps),
                fmt(max(pen) if pen else None),
                fmt(max(pen_end) if pen_end else None),
                fmt(sum(over) / len(over) if over else None, 3),
                str(sum(s.inverted_cells for s in b.scenes)),
                fmt(max(p99) if p99 else None),
                fmt(max(pmax) if pmax else None),
                f"{fmt(sum(bias) / len(bias) if bias else None, 4)} / {fmt(max(bias_max) if bias_max else None, 4)}",
                fmt(b.momentum_drift, 4),
                fmt(sum(res) / len(res) if res else None),
                fmt(sum(res_mean) / len(res_mean) if res_mean else None),
                fmt(sum(ec) / len(ec) if ec else None, 4),
                fmt(sum(pairs) / len(pairs) if pairs else None, 0),
                fmt(b.seconds, 0),
            ]
        )
    return table_html(headers, rows, caption="Tier B rollouts (ranked by survivors, then the residual mean)")


def speed_table(result: BenchmarkResult) -> str:
    """The speed tool as recorded: this version runs no speed tool (`tools.speed_tool_note`), so the table lists
    the command and shows a run only when a `speed` dict was stored; its scalar entries are printed as they are."""
    rows = []
    for label in _ranked(result):
        rows.append([label, _speed_cell(result.checkpoints[label])])
    note = f"Reported, not ranked. The stand-alone tool: `{SPEED_COMMAND}`."
    return table_html(["Checkpoint", "Recorded run"], rows, caption=f"Speed tool. {note}")


def beam_table(result: BenchmarkResult) -> str:
    """The beam tool's verdicts as reported."""
    rows = []
    for label in _ranked(result):
        beam = result.checkpoints[label].beam
        if not beam:
            rows.append([label, "not run", MISSING, MISSING, MISSING])
            continue
        if beam.get("skipped"):
            rows.append([label, f"skipped: {beam['skipped']}", MISSING, MISSING, MISSING])
            continue
        for run in beam.get("runs") or []:
            rows.append(
                [
                    label,
                    str(run.get("scenario", MISSING)),
                    fmt(run.get("iterations")),
                    "failure: " + str(run["failure"]) if run.get("failure") else "finite",
                    fmt(run.get("step_ms_median")),
                ]
            )
    return table_html(
        ["Checkpoint", "Scenario", "K", "Verdict", "ms per substep"],
        rows,
        caption=f"Beam tool (fem_accuracy). Reported, not ranked. The stand-alone tool: `{BEAM_COMMAND}`.",
    )


def excluded_table(result: BenchmarkResult, manifest: Manifest | None = None) -> str:
    """Every excluded or failed state with its reason and the no-`x*` metric: the descent `(Phi_0 - Phi_8)` of a
    checkpoint relative to the largest descent among the compared checkpoints (1 for the best)."""
    labels = _ranked(result)
    pass_name = result.headline_pass
    reasons = {m.index: m.exclusion_reason for m in manifest.states} if manifest is not None else {}
    by_index: dict[int, dict[str, object]] = {}
    for label in labels:
        pass_result = result.checkpoints[label].passes.get(pass_name)
        for s in pass_result.states if pass_result is not None else []:
            if s.excluded or s.failed:
                by_index.setdefault(s.index, {})[label] = s
    rows = []
    for index in sorted(by_index):
        states = by_index[index]
        first = next(iter(states.values()))
        descents = {
            label: (s.Phi_0 - s.Phi_8) if (math.isfinite(s.Phi_0) and math.isfinite(s.Phi_8)) else float("nan")
            for label, s in states.items()
        }
        finite = [d for d in descents.values() if math.isfinite(d)]
        best = max(finite) if finite else float("nan")
        reason = reasons.get(index) or ("excluded" if first.excluded else "")
        failed = [label for label, s in states.items() if s.failed]
        if failed:
            reason = (reason + "; " if reason else "") + "failed: " + ", ".join(failed)
        row = [str(index), str(first.scene_index), first.size_class, first.regime, reason]
        for label in labels:
            s = states.get(label)
            if s is None:
                row.append(MISSING)
            else:
                d = descents[label]
                row.append(fmt(d / best if (math.isfinite(d) and best > 0) else float("nan")))
        rows.append(row)
    return table_html(
        ["State", "Scene", "Class", "Regime", "Reason"] + [f"{label}: relative descent" for label in labels],
        rows,
        caption="Excluded and failed states (the no-x* metric: descent relative to the best compared candidate)",
    )


def compare_matrix(result: BenchmarkResult) -> str:
    """Metrics as rows, checkpoints as columns: `D`, the CI, the win rate, the sign test, the raw and Holm marks
    against the leader."""
    labels = _ranked(result)
    if not labels:
        return table_html(["Metric"], [], caption="Compare matrix")
    leader = labels[0]
    others = labels[1:]
    metrics = []
    for c in result.paired:
        if c.metric not in metrics:
            metrics.append(c.metric)
    rows = []
    for metric in metrics:
        row = [metric]
        for label in others:
            c = next((p for p in result.paired if p.a == leader and p.b == label and p.metric == metric), None)
            if c is None:
                row.append(MISSING)
                continue
            marks = ("*" if c.significant_raw else "") + ("*" if c.significant_holm else "")
            row.append(
                f"D {fmt(c.D, 4)}{marks} CI {_ci_text(c.ci)}; win {fmt(c.win_rate)}; p {fmt(c.sign_p)}"
                + (f" (Holm {fmt(c.p_holm)})" if c.p_holm is not None else "")
                + ("; tied" if c.tied else "")
            )
        rows.append(row)
    return table_html(
        ["Metric"] + [f"{leader} vs {label}" for label in others],
        rows,
        caption="Compare matrix: the leader against every other checkpoint (* raw sign test, ** Holm; R and the CI set the tie)",
    )


def links_section(result: BenchmarkResult, out: Path) -> str:
    """Links to `benchmark.json` and the raw per-checkpoint files under `<out>/<checkpoint>/`."""
    out = Path(out)
    items = ['<li><a href="benchmark.json">benchmark.json</a></li>']
    for label in _ranked(result):
        ck = result.checkpoints[label]
        raw = Path(ck.raw_dir) if ck.raw_dir else out / label
        try:
            rel = raw.resolve().relative_to(out.resolve())
        except ValueError:
            rel = Path(label)
        files = ["checkpoint.json"] + [f"tier_a_{p}.json" for p in ck.passes] + (["tier_b.json"] if ck.rollout else [])
        for repeat in sorted(raw.glob("repeat_*/checkpoint.json")) if raw.is_dir() else []:
            files.append(f"{repeat.parent.name}/{repeat.name}")  # the tier A repeats of --repeat-first
        links = ", ".join(
            f'<a href="{html.escape((rel / f).as_posix())}">{html.escape(f)}</a>' for f in files if (raw / f).is_file()
        )
        items.append(f"<li>{html.escape(label)}: {links or 'no raw files'}</li>")
    return "<ul>" + "\n".join(items) + "</ul>"


def _reference_counts(manifest: Manifest | None) -> list[list[str]]:
    """Rows of the run record from the set's certificates: how many references ended a stage B round with an
    energy increase, how many have a working set that differs from the design's active set, how many are
    reference B, and how many of those stalled in their last stage B."""
    if manifest is None:
        return []
    certs = [m.certificate for m in manifest.states if m.certificate is not None]
    if not certs:
        return []
    reference_b = [c for c in certs if c.status == "reference_b"]
    return [
        [
            "References with an energy increase (stage B)",
            f"{sum(1 for c in certs if c.energy_increased)} of {len(certs)}",
        ],
        ["References with an inconsistent active set", f"{sum(1 for c in certs if not c.active_set_consistent)}"],
        [
            "Reference B states (last stage B not converged)",
            f"{len(reference_b)} ({sum(1 for c in reference_b if c.stage_b_status not in ('', 'converged'))})",
        ],
    ]


def _flags_html(result: BenchmarkResult, manifest: Manifest | None) -> str:
    """The run record table with its warnings: different step caps, a skipped drift guard, a failed guard, a
    driver split outside `R`."""
    guard = result.drift_guard
    skipped = bool(result.flags.get("drift_guard_skipped"))
    if guard is None:
        guard_text = "SKIPPED on purpose (--skip-drift-guard)" if skipped else MISSING
    else:
        guard_text = (
            f"{'passed' if guard.passed else 'FAILED'} on {guard.checked} states (max Phi {fmt(guard.max_Phi_rel, 2)} "
            f"of {guard.energy_scale}, max residual {fmt(guard.max_residual_rel, 2)}, tolerance {guard.tolerance:g}, "
            f"{fmt(guard.seconds, 0)} s)"
        )
    manifest_check = result.flags.get("manifest_verified")
    if guard is not None and guard.manifest_verified is not None:
        manifest_check = guard.manifest_verified
    caps = {label: ck.checkpoint.step_cap for label, ck in result.checkpoints.items()}
    cap_values = {round(v, 6) for v in caps.values() if v is not None}
    warning = (
        '<p class="failure">Warning: the compared checkpoints have different step caps: '
        + html.escape(", ".join(f"{k} {fmt(v, 4)}" for k, v in caps.items()))
        + "</p>"
        if len(cap_values) > 1
        else ""
    )
    if guard is None and skipped:
        warning += '<p class="failure">Warning: the drift guard was skipped; the references were not re-checked.</p>'
    split_bad = [
        label
        for label, ck in result.checkpoints.items()
        if (s := _summary(ck, result.headline_pass)) is not None and s.driver_split_ok is False
    ]
    if split_bad:
        warning += (
            '<p class="failure">Warning: the headline over the other driver\'s states differs from the headline by more than R '
            "for: " + html.escape(", ".join(split_bad)) + "</p>"
        )
    rows = [
        ["Created", result.created_at or MISSING],
        ["Code commit", result.code_commit or MISSING],
        ["Device", result.device or MISSING],
        ["torch", result.torch_version or MISSING],
        ["Flags", ", ".join(f"{k} = {v}" for k, v in result.flags.items()) or MISSING],
        ["State set", (manifest.set_version if manifest is not None else "") + f" hash {result.set_hash or MISSING}"],
        ["Manifest sha256", result.manifest_sha256 or MISSING],
        ["Manifest hash check", MISSING if manifest_check is None else ("passed" if manifest_check else "FAILED")],
        ["Drift guard", guard_text],
        *_reference_counts(manifest),
        ["Headline pass", f"{result.headline_pass} ({PASSES.get(result.headline_pass, '')})"],
        [
            "Repeatability R",
            fmt(result.R, 4) + (f" from {len(result.R_values)} repeats" if result.R_values else " (no repeats)"),
        ],
        ["Minimum detectable difference (digits)", fmt(result.minimum_detectable_difference, 4)],
        ["Bootstrap", ", ".join(f"{k} = {v}" for k, v in result.bootstrap.items()) or MISSING],
        ["Wall time (s)", fmt(result.wall_seconds, 0)],
    ]
    return warning + table_html(["Run", "Value"], rows, caption="Run record")


def build_page(result: BenchmarkResult, out: str | Path, manifest: Manifest | None = None) -> Path:
    """Write `<out>/index.html` from the result (`report.atomic_write`); returns the page path. `manifest` adds the
    multi-minimum fractions and the exclusion reasons when the state set is at hand."""
    from ..report import atomic_write

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ranking = ", ".join(f"{i + 1}. {html.escape(label)}" for i, label in enumerate(_ranked(result))) or MISSING
    sections = [
        "<h1>LIDO evaluation benchmark</h1>",
        f'<p class="lead">Ranking (eligible first, least error left first, ties by R and the paired CI): {ranking}</p>',
        '<div class="card">' + _flags_html(result, manifest) + "</div>",
        '<div class="card">' + headline_table(result, manifest) + "</div>",
    ]
    for pass_name in PASSES:
        if any(pass_name in ck.passes for ck in result.checkpoints.values()):
            sections.append('<div class="card">' + tier_a_table(result, pass_name) + "</div>")
    sections.append('<div class="card">' + tier_b_table(result) + "</div>")
    sections.append('<div class="card">' + speed_table(result) + speed_note() + "</div>")
    sections.append('<div class="card">' + beam_table(result) + "</div>")
    sections.append('<div class="card">' + excluded_table(result, manifest) + "</div>")
    sections.append('<div class="card">' + compare_matrix(result) + "</div>")
    sections.append('<div class="card"><h2>Raw files</h2>' + links_section(result, out) + "</div>")
    page = (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><title>LIDO benchmark</title>'
        f"<style>{STYLE}</style></head><body>\n" + "\n".join(sections) + "\n</body></html>\n"
    )
    path = out / PAGE_NAME
    atomic_write(path, page)
    return path


def speed_note() -> str:
    """The note under the speed table: the tool measures a fresh network on the canonical beam, so this version
    reports it only when a wrapper ran; the command is listed."""
    return (
        '<p class="note">The speed tool (`bench_query`) times a fresh random network on the canonical beam and takes '
        "no checkpoint; this version lists the command and reports a run only when one was recorded.</p>"
    )


def publish(out: str | Path, slug: str) -> str | None:
    """`render_scenes.publish(out, slug)`: the page and the JSON as one artifact; returns the URL or None."""
    from ..render_scenes import publish as render_publish

    return render_publish(Path(out), slug)


__all__ = [
    "MISSING",
    "PAGE_NAME",
    "STYLE",
    "beam_table",
    "build_page",
    "compare_matrix",
    "excluded_table",
    "fmt",
    "headline_table",
    "links_section",
    "publish",
    "speed_table",
    "table_html",
    "tier_a_table",
    "tier_b_table",
]
