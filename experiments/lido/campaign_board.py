# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""One overview page of a training campaign: every run with its machine, epoch, loss, validation metric, failures,
an estimated finish time and a link to its own dashboard; the arms still queued; the latest status of agents on
other machines. Compact tables and links, no media (the dashboard rule of 2026-10-06).

    python -m experiments.lido.campaign_board --spec generated/ablation_20261009/board.json --out <dir>

The spec is a JSON file: {"title": ..., "runs": [{"name", "run_dir", "machine", "dashboard"}], "queued": [names],
"notes": [lines], "status_files": [paths of markdown status files to show]}. `--publish-slug` publishes <dir> with
the artifact publisher; `--interval` repeats. `--runs-dir <dir> --runs-label <text>` adds a row for every run
directory under <dir> that holds a progress.json and is not in the spec yet, named "<directory> (<text>)": the
local copies of the OSMO jobs' reports that `osmo/fetch_reports.sh` writes.
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PUBLISHER = Path.home() / ".codex/skills/publish-artifact/scripts/publish_artifact.py"


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _fmt(v, digits=3):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return html.escape(str(v))


def run_row(spec: dict) -> dict:
    run = Path(spec["run_dir"])
    progress = _load(run / "progress.json") or {}
    report = _load(run / "report.json") or {}
    epochs = report.get("epochs") or []
    last = epochs[-1] if epochs else {}
    full = (last.get("full_horizon_validation") or {}) if last else {}
    sel = full.get("selection") or {}
    cheap = (last.get("validation") or {}) if last else {}
    cfg = _load(run / "config.json") or {}
    max_epochs = int(progress.get("max_epochs") or cfg.get("max_epochs") or 0)
    done = int(progress.get("completed_epochs") or 0)
    # a resumed run writes epoch 0 until its first new epoch ends; the completed count is the honest number
    epoch_now = max(int(progress.get("epoch") or 0), done)
    seconds_last = float(last.get("seconds") or 0.0)
    eta = ""
    if seconds_last and max_epochs and done:
        remaining = max_epochs - done
        eta_s = remaining * seconds_last
        eta = f"{eta_s / 3600:.1f} h" if eta_s < 48 * 3600 else f"{eta_s / 86400:.1f} d"
    updated = progress.get("updated_at") or report.get("updated_at") or ""
    stale = ""
    if updated:
        try:
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(updated)).total_seconds()
            stale = "" if age < 900 else f"no update for {age / 3600:.1f} h"
        except ValueError:
            pass
    return {
        "name": spec["name"],
        "machine": spec.get("machine", ""),
        "status": progress.get("status", "no files yet") + (f" ({stale})" if stale else ""),
        "epoch": f"{epoch_now}/{max_epochs}" if max_epochs else str(progress.get("epoch", "")),
        "updates": progress.get("completed_updates"),
        "loss": progress.get("latest_batch_loss"),
        "epoch_loss": last.get("loss"),
        "failures": last.get("resets"),
        "cheap": cheap.get("mean_normalized_loss"),
        "full_n": sel.get("metric"),
        "eligible": sel.get("eligible"),
        "stage": (last.get("regime") or {}).get("stage"),
        "epoch_seconds": seconds_last,
        "eta": eta,
        "updated": updated[:16].replace("T", " "),
        "dashboard": spec.get("dashboard", ""),
    }


COLUMNS = (
    ("name", "run"),
    ("machine", "machine"),
    ("status", "status"),
    ("epoch", "epoch"),
    ("updates", "updates"),
    ("loss", "latest loss"),
    ("epoch_loss", "last epoch loss"),
    ("cheap", "cheap validation"),
    ("full_n", "full-horizon residual [N]"),
    ("eligible", "eligible"),
    ("failures", "failed scenes"),
    ("stage", "stage"),
    ("epoch_seconds", "last epoch [s]"),
    ("eta", "time left"),
    ("updated", "updated (UTC)"),
)


def discover_runs(spec: dict, runs_dir: Path, label: str, machine: str = "") -> list[dict]:
    """Append a run row for every directory of `runs_dir` with a progress.json that the spec does not name yet; the
    row is named "<directory> (<label>)" and gets `machine` (default: the label). Returns the rows added."""
    runs = spec.setdefault("runs", [])
    names = {r["name"] for r in runs}
    added = []
    for d in sorted(runs_dir.glob("*")) if runs_dir.is_dir() else []:
        name = f"{d.name} ({label})"
        if d.is_dir() and (d / "progress.json").is_file() and name not in names:
            row = {"name": name, "run_dir": str(d), "machine": machine or label, "dashboard": ""}
            runs.append(row)
            added.append(row)
    return added


def build(spec: dict, out: Path) -> None:
    rows = [run_row(r) for r in spec.get("runs", [])]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>",
        html.escape(spec.get("title", "campaign")),
        "</title><style>body{font-family:system-ui,sans-serif;margin:24px;max-width:1400px}table{border-collapse:collapse;"
        "font-size:13px}th,td{border:1px solid #ccc;padding:4px 8px;text-align:left;white-space:nowrap}th{background:#f0f0f0}"
        "pre{background:#f7f7f7;padding:8px;font-size:12px;white-space:pre-wrap}</style></head><body>",
        f"<h1>{html.escape(spec.get('title', 'campaign'))}</h1><p>Updated {now}. ",
        html.escape(spec.get("subtitle", "")),
        "</p>",
        "<h2>Runs</h2><table><tr>",
        "".join(f"<th>{h}</th>" for _, h in COLUMNS),
        "<th>dashboard</th></tr>",
    ]
    for r in rows:
        parts.append("<tr>" + "".join(f"<td>{_fmt(r[k])}</td>" for k, _ in COLUMNS))
        link = r["dashboard"]
        parts.append(f"<td><a href='{html.escape(link)}'>page</a></td></tr>" if link else "<td></td></tr>")
    parts.append("</table>")
    if spec.get("queued"):
        parts.append("<h2>Queued for the cluster</h2><p>" + html.escape(", ".join(spec["queued"])) + "</p>")
    for note in spec.get("notes", []):
        parts.append(f"<p>{html.escape(note)}</p>")
    for path in spec.get("status_files", []):
        p = Path(path)
        if p.is_file():
            text = p.read_text()[-6000:]
            parts.append(f"<h2>{html.escape(p.name)}</h2><pre>{html.escape(text)}</pre>")
    parts.append("</body></html>")
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text("".join(parts))
    (out / "board.json").write_text(json.dumps({"updated": now, "runs": rows}, indent=1, default=str) + "\n")


def publish(out: Path, slug: str) -> str:
    res = subprocess.run(
        [sys.executable, str(PUBLISHER), "--source", str(out), "--slug", slug, "--base-url", "https://ankachen.com"],
        capture_output=True,
        text=True,
        check=False,
    )
    return (res.stdout + res.stderr).strip().splitlines()[-1] if (res.stdout or res.stderr) else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--publish-slug", default=None)
    ap.add_argument("--interval", type=float, default=0.0, help="seconds between rebuilds (0 = once)")
    ap.add_argument("--runs-dir", default=None, help="add a row for every run directory under this path")
    ap.add_argument("--runs-label", default="OSMO", help="suffix and machine label of the rows added from --runs-dir")
    args = ap.parse_args(argv)
    while True:
        spec = _load(Path(args.spec)) or {}
        if args.runs_dir:
            discover_runs(spec, Path(args.runs_dir), args.runs_label)
        build(spec, Path(args.out))
        msg = publish(Path(args.out), args.publish_slug) if args.publish_slug else "built"
        print(f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {msg}", flush=True)
        if args.interval <= 0:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
