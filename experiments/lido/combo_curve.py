# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The training curve of the open-ended runs on the benchmark (Anka, 2026-10-13: a cooldown copy and a benchmark
every 20 epochs). Every follow-up benchmark job pushes its results to `osmo/bench-<run>-e<N>` (bench_job.sh); this
script fetches those branches, reads the headline numbers of the raw epoch-N network and of its cooled copy, and
writes one table per arm (epoch, error left after 8 queries in percent for the raw and the cooled network, residual
after 8 queries, rollout survivors) plus a page. Anka, 2026-10-16: never show S; show 100 * 10^S, the share of the
starting error that is left after 8 queries.

    python -m experiments.lido.combo_curve --out generated/benchmark_20261012/combo_curve [--publish-slug S]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

REPO = "https://github.com/AnkaChan/newton-lido.git"
# <run> is <arm>_s<seed> with an optional job tag, e.g. L2combo_s73 (the reference run) or L3combo_s73-comboall
BRANCH_RE = re.compile(r"refs/heads/osmo/bench-(?P<run>[A-Za-z0-9_]+_s\d+(?:-[A-Za-z0-9_]+)?)-e(?P<epoch>\d+)$")


def result_branches(repo: str = REPO) -> list[tuple[str, int, str]]:
    """(run, epoch, branch) of every pushed follow-up benchmark."""
    out = subprocess.run(
        ["git", "ls-remote", "--heads", repo, "refs/heads/osmo/bench-*"], capture_output=True, text=True, check=True
    )
    found = []
    for line in out.stdout.splitlines():
        ref = line.split()[-1]
        m = BRANCH_RE.match(ref)
        if m:
            found.append((m.group("run"), int(m.group("epoch")), ref[len("refs/heads/") :]))
    return sorted(found, key=lambda t: (t[0], t[1]))


def fetch(run: str, epoch: int, out: Path, repo: str = REPO) -> Path:
    """`fetch_bench.sh` of one result branch into `<out>/<run>-e<epoch>` (skipped when benchmark.json is there)."""
    dst = out / f"{run}-e{epoch}"
    if (dst / "benchmark.json").is_file():
        return dst
    subprocess.run(
        ["bash", "experiments/lido/osmo/fetch_bench.sh", f"{run}-e{epoch}", str(dst), repo],
        check=True,
        capture_output=True,
    )
    return dst


def point(dst: Path, run: str, epoch: int) -> dict:
    """The headline numbers of the raw and the cooled network of one benchmark result."""
    b = json.load(open(dst / "benchmark.json"))["checkpoints"]
    # labels: "<run>/epoch_00NN" for the raw checkpoint (the run's tag may follow the seed, "L3combo_s73-comboall"),
    # "<arm>_s<seed>-cool<N>[-<tag>]/latest" for the cooled copy
    raw = next((v for k, v in b.items() if "cool" not in k), None)
    cool = next((v for k, v in b.items() if f"cool{epoch}" in k), None)

    def head(ck):
        if ck is None:
            return None
        a = ck["passes"]["A1"]["summary"]
        r = ck.get("rollout")
        return {
            "S": a["S"],
            "error_left": 100.0 * 10.0 ** a["S"],  # percent of the starting error left after 8 queries
            "residual_8": a.get("residual_n_8"),
            "energy_change_8": a.get("energy_change_8"),
            "survivors": (r["survivors"], len(r["scenes"])) if r else None,
        }

    return {"run": run, "epoch": epoch, "raw": head(raw), "cooled": head(cool)}


def table(points: list[dict]) -> str:
    rows = [
        "| Run | Epoch | Raw: error left (%) | Raw: residual (N) | Raw: survivors | Cooled: error left (%) | Cooled: residual (N) | Cooled: survivors |",
        "|---|---|---|---|---|---|---|---|",
    ]
    by_run = defaultdict(list)
    for p in points:
        by_run[p["run"]].append(p)
    for run in sorted(by_run):
        for p in sorted(by_run[run], key=lambda q: q["epoch"]):

            def cell(h, key):
                if h is None or h.get(key) is None:
                    return "-"
                v = h[key]
                if key == "survivors":
                    return f"{v[0]}/{v[1]}"
                return f"{v:.1f}" if key == "error_left" else f"{v:.0f}"

            rows.append(
                f"| {run} | {p['epoch']} | {cell(p['raw'], 'error_left')} | {cell(p['raw'], 'residual_8')} | {cell(p['raw'], 'survivors')} | "
                f"{cell(p['cooled'], 'error_left')} | {cell(p['cooled'], 'residual_8')} | {cell(p['cooled'], 'survivors')} |"
            )
    return "\n".join(rows)


def page(points: list[dict]) -> str:
    md = table(points)
    html_rows = md.split("\n")
    head = html_rows[0].strip("|").split("|")
    body = [r.strip("|").split("|") for r in html_rows[2:]]
    th = "".join(f"<th>{h.strip()}</th>" for h in head)
    trs = "\n".join("<tr>" + "".join(f"<td>{c.strip()}</td>" for c in r) + "</tr>" for r in body)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LIDO Open-Ended Runs</title>
<style>body{{font-family:system-ui,sans-serif;margin:0;padding:32px 20px;background:#FBFAF7;color:#1E232A}}main{{max-width:1100px;margin:0 auto}}
table{{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.92rem}}th,td{{padding:5px 10px;border-bottom:1px solid #DDD9D0;text-align:right}}
th:first-child,td:first-child{{text-align:left}}th{{color:#5B6570}}.sub{{color:#5B6570}}</style></head><body><main>
<h1>LIDO Open-Ended Runs</h1>
<p class="sub">Every 20 epochs: the raw checkpoint and its 5-epoch cooldown copy on the shared benchmark states (192 states, 8k rollouts). Error left = the share of the starting force residual that remains after 8 queries, in percent (the mean of log10 of the ratio per size class, then over the classes, as 100 x 10^S); lower is better. The one-seed noise is about 5 percent of the value.</p>
<div style="overflow-x:auto"><table><tr>{th}</tr>{trs}</table></div>
<p class="sub">Source: the branches <code>osmo/bench-&lt;run&gt;-e&lt;N&gt;</code>; tool <code>experiments/lido/combo_curve.py</code>.</p>
</main></body></html>
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--publish-slug", default=None)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    points = []
    for run, epoch, _branch in result_branches(args.repo):
        dst = fetch(run, epoch, out, args.repo)
        points.append(point(dst, run, epoch))
    md = table(points)
    print(md)
    (out / "curve.md").write_text(md + "\n")
    (out / "points.json").write_text(json.dumps(points, indent=2))
    site = out / "site"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(page(points))
    if args.publish_slug:
        from .render_scenes import publish

        publish(site, args.publish_slug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
