# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The results document and page of the 2026-10-09 ablation, rebuilt from the fetched run records.

    bash experiments/lido/osmo/fetch_reports.sh generated/ablation_20261009/osmo
    python -m experiments.lido.ablation_results_page --runs generated/ablation_20261009/osmo \\
        --extra "heads12 (1 GPU)=generated/ablation_heads_20261008/heads12" \\
        --extra "scaled (1 GPU)=generated/ablation_20261009/scaled_s73" \\
        --doc experiments/lido/docs/ablation_results_20261010.md --out generated/ablation_20261009/results \\
        [--publish-slug lido-ablation-results-20261010]

Per run: the median and minimum of the full-horizon validation metric over the last five eligible epochs (the mean
force residual in newtons after a 128-step rollout on held-out scenes; lower is better), the best eligible epoch,
the share of validation rollouts that survived, and the mean training loss of the last five epochs. Wave 1 is the
20-epoch runs (`<arm>_s73`), wave 2 the 60-epoch runs (`<arm>_s73-60ep[-migrated]`, the resumed record holds every
epoch). The conclusions text below is written by hand; the tables come from the records."""

from __future__ import annotations

import argparse
import datetime
import html
import json
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

PUBLISHER = Path.home() / ".codex/skills/publish-artifact/scripts/publish_artifact.py"
GPUS_W1 = {"L2ring2": 8, "L1ring2": 8, "L3ring1": 8, "w256": 8, "L2face": 2, "edge48": 2, "L1face": 2}
GPUS_W2 = {"L1ring2": 8, "L2ring2": 8}
DESC = {
    "base": "the v8 network: 6 attention heads of 32, 1 layer, 27-cell window, learned translation module",
    "heads12": "12 attention heads of 16",
    "L1face": "7-cell window",
    "L2face": "2 layers, 7-cell window",
    "L3face": "3 layers, 7-cell window",
    "L2ring1": "2 layers, 27-cell window",
    "L3ring1": "3 layers, 27-cell window",
    "L1ring2": "125-cell window",
    "L2ring2": "2 layers, 125-cell window",
    "scaled": "translation module in the scaled mode",
    "nopenalty": "energy-increase penalty off",
    "no_head": "no learned translation module (Newton step)",
    "no_translation": "no learned translation module (Newton step)",
    "edge48": "edge code width 48",
    "w128": "width 128, 4 heads",
    "w256": "width 256, 8 heads",
    "contact_add": "collision vector added, not appended",
}


def stats(run_dir: Path) -> dict | None:
    try:
        rep = json.loads((run_dir / "report.json").read_text())
        pr = json.loads((run_dir / "progress.json").read_text())
    except (OSError, ValueError):
        return None
    recs = []
    for e in rep.get("epochs") or []:
        fh = e.get("full_horizon_validation") or {}
        sel = fh.get("selection") or {}
        if sel.get("metric") is None:
            continue
        recs.append(
            (
                e.get("epoch"),
                sel["metric"],
                sel.get("eligible"),
                fh.get("physical_survivors"),
                fh.get("sample_count"),
                e.get("loss"),
            )
        )
    if not recs:
        return None
    elig = [r for r in recs if r[2] in (None, True)]
    last5 = recs[-5:]
    l5e = [r for r in last5 if r[2] in (None, True)]
    return {
        "status": pr.get("status"),
        "done": pr.get("completed_epochs"),
        "max": pr.get("max_epochs"),
        "med": st.median([r[1] for r in l5e]) if l5e else None,
        "min": min(r[1] for r in l5e) if l5e else None,
        "best": min(elig, key=lambda r: r[1]) if elig else None,
        "surv": sum(r[3] or 0 for r in recs) / max(sum(r[4] or 0 for r in recs), 1),
        "loss": st.mean([r[5] for r in last5 if r[5] is not None]) if any(r[5] is not None for r in last5) else None,
    }


HEADER = (
    "| Arm | GPUs | Epochs | Median of last 5 [N] | Min of last 5 [N] | Best eligible [N] at epoch | Rollouts survived | Training loss, last 5 |\n"
    "|---|---|---|---|---|---|---|---|"
)


def _f(v, digits=0):
    return "-" if v is None else f"{v:.{digits}f}"


def row(label: str, gpus, s: dict) -> str:
    best = f"{s['best'][1]:.0f} at {s['best'][0]}" if s.get("best") else "-"
    loss = _f(s["loss"], 3)
    return f"| {label} | {gpus} | {s['done']}/{s['max']} | {_f(s['med'])} | {_f(s['min'])} | {best} | {s['surv'] * 100:.0f}% | {loss} |"


def table(entries: list[tuple[str, object, dict]]) -> str:
    entries = sorted(entries, key=lambda e: (e[2]["med"] is None, e[2]["med"] or 0))
    return "\n".join([HEADER] + [row(label, gpus, s) for label, gpus, s in entries])


def collect(runs: Path, extra: list[str]):
    w1, mig, one = [], [], []
    w2_by_arm: dict[
        str, tuple
    ] = {}  # a resumed run's record (-60ep-migrated) holds every epoch; it replaces the first part
    for d in sorted(runs.glob("*_s73*")):
        s = stats(d)
        if not s:
            continue
        name = d.name.replace("_s73", "")
        arm = name.split("-")[0]
        if "-60ep" in name:
            prev = w2_by_arm.get(arm)
            if prev is None or (s["done"] or 0) >= (prev[2]["done"] or 0):
                w2_by_arm[arm] = (f"`{arm}`", GPUS_W2.get(arm, 4), s)
        elif name.endswith("-migrated"):
            mig.append((f"`{name}`", "1 then 4", s))
        elif "-" not in name:
            w1.append((f"`{arm}`: {DESC.get(arm, '')}", GPUS_W1.get(arm, 4), s))
    for spec in extra:
        label, _, path = spec.partition("=")
        s = stats(Path(path))
        if s:
            one.append((f"`{label}`", 1, s))
    return w1, mig, list(w2_by_arm.values()), one


CONCLUSIONS = """## What the two waves say

1. **The learned translation module stays, in its absolute mode.** Without it (`no_head` / `no_translation`) about
   half of the validation rollouts fail in both waves; its low metric values are averages over the easy survivors
   and do not count. In the scaled mode (`scaled`) the residual is about 2 times worse at 60 epochs and 5 times
   worse at 20, and it swings. This is the one firm architectural result.
2. **Depth at the 27-cell window is the one change that may help; everything else is noise.** At 60 epochs the
   two deeper arms with the 27-cell window end lowest: `L2ring1` 100 N and `L3ring1` 110 N against 139 N for base,
   20 to 28 % better, and `L2ring1` was also 20 % better at 20 epochs. Two layers at the 7-cell window (`L2face`)
   did not hold: better at 20 epochs, worse at 60. `contact_add` ends at 116 N after being equal to base at 20
   epochs. The order of the other arms changes between the waves and from epoch to epoch, so a gap below about
   30 % is at the edge of what this metric resolves. The negative results stand: the 125-cell window, width 128 or
   256, 12 attention heads, edge width 48, the energy penalty, and adding the collision vector make no measurable
   difference, and the 125-cell window and width 256 cost 2 to 7 times more for nothing. A second layer at the
   27-cell window costs 1.9 times a base update.
3. **More training helps every arm.** The 60-epoch runs end 20 to 40 % below their 20-epoch twins (base 139
   against 172 N), and the swing between epochs shrinks. The budget matters more than any architecture choice
   tested here.

The validation set is 4 scenes with 128-step rollouts and cannot resolve differences below about 30 %. The
benchmark scores about 200 states against converged references with confidence intervals and resolves about 0.1
digits; it decides whether `L2ring1`, `L3ring1` or `contact_add` is really better than base. Its two
open decisions: the energy skip rule of the state set, and the five code fixes of `benchmark_overview_20261009.md`,
section 11.
"""

INCIDENTS = """## Incidents

- **GPU memory leak, fixed 2026-10-10 09:23 UTC.** The grid cache kept every voxel body's grid on the GPU with no
  eviction, about 3 GB per epoch on a 1-GPU run. It crashed `heads12` and `scaled` on the 2-GPU machine, `edge48`
  in wave 1, and `L1ring2` and `no_translation` in wave 2; every one was resumed from its last checkpoint.
- **GitHub's 100 MB file limit, 2026-10-11.** The run record grows about 3 MB per epoch; above 100 MB a job's
  report push is rejected and the job goes silent, final checkpoints included. The template now publishes large
  records compressed. All 16 wave-2 jobs were resumed on the fixed template from checkpoints pulled out of their
  pods (08:35 to 09:35 UTC); each lost less than one epoch. Their complete records are on the `-60ep-migrated`
  branches.
- The 4 migrated wave-1 runs report under `-migrated` branches; their best checkpoints from the 1-GPU phase are on
  `ankac-dgxc-4gpu`.
"""


def build(runs: Path, extra: list[str]) -> str:
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    w1, mig, w2, one = collect(runs, extra)
    w2_done = sum(1 for _, _, s in w2 if s["status"] == "completed")
    return f"""# LIDO ablation results

Rebuilt {now} by `experiments/lido/ablation_results_page.py` from the run records on the report branches (plan:
`ablation_plan_20261009.md`; live view: https://ankachen.com/artifacts/lido-ablation-20261009/index.html). The
benchmark results come later and are the final judgement.

## How to read the numbers

- **Metric.** The full-horizon validation metric: the mean force residual of the hex potential, in newtons, over
  the held-out validation scenes after a 128-step rollout with 8 network queries per step. Lower is better.
- **Median of the last 5 epochs.** Single epochs swing by factors of 2 to 10, so the median over the last five
  eligible epochs is the robust end value. The min of the last five shows the lucky end.
- **Eligible.** A validation epoch counts only when its rollouts pass the guards (penetration, finite state).
- **Rollouts survived.** The share of validation rollouts, over all epochs, that reached step 128 without a
  failure. The metric averages only the survivors, so a low metric with a low survival share is not a good result.
- **GPUs.** One epoch is 96 scenes. A run on 4 GPUs makes about 9,000 updates per epoch, on 8 GPUs 4,500, on 2
  GPUs 14,000, on 1 GPU 37,000. Compare arms with the same GPU count.
- **Regime.** 32k-cell scenes, 96 scenes per epoch, warm-up up to 300 steps, cosine learning rate 1.4e-4 to 1e-6,
  seed 73. Wave 1 ran 20 epochs; wave 2 repeats every arm with 60 epochs, 4 GPUs each (8 for the two 125-cell arms).

## Wave 1: 16 arms, 20 epochs, complete

{table(w1)}

`edge48` crashed at epoch 18 (GPU memory, see the incidents) and finished as a resumed job; its row is the resumed
record. `no_head` has no median: fewer than half of its validation rollouts survive, so none of its epochs is eligible.

### The same arms with more updates

Four arms trained their first 10 to 12 epochs on one GPU and were then migrated to the cluster, about 440,000
updates instead of 180,000:

{table(mig)}

Two arms trained the full 20 epochs on one GPU, about 740,000 updates:

{table(one)}

## Wave 2: the same arms with 60 epochs ({w2_done} of {len(w2)} complete)

{table(w2)}

{CONCLUSIONS}
{INCIDENTS}"""


def to_html(md: str) -> str:
    def inline(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
        return re.sub(r"(https?://[^\s)]+)", r'<a href="\1">\1</a>', s)

    out, in_table, in_list = [], False, False
    for line in md.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            tag = "td" if in_table else "th"
            if not in_table:
                out.append("<table>")
                in_table = True
            out.append("<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if re.match(r"^\s*(-|\d+\.)\s", line):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append("<li>" + inline(re.sub(r"^\s*(-|\d+\.)\s", "", line)) + "</li>")
            continue
        if in_list and (line.strip() == "" or line.startswith("#")):
            out.append("</ul>")
            in_list = False
        if in_list:
            out[-1] = out[-1][:-5] + " " + inline(line.strip()) + "</li>"
            continue
        m = re.match(r"^(#+)\s*(.*)", line)
        if m:
            out.append(f"<h{len(m.group(1))}>{inline(m.group(2))}</h{len(m.group(1))}>")
        elif line.strip():
            out.append(f"<p>{inline(line)}</p>")
    if in_table:
        out.append("</table>")
    if in_list:
        out.append("</ul>")
    style = (
        "body{font-family:system-ui,sans-serif;margin:24px;max-width:1200px;line-height:1.4}"
        "table{border-collapse:collapse;font-size:13px;margin:8px 0}th,td{border:1px solid #ccc;padding:4px 8px;text-align:left}"
        "th{background:#f0f0f0}code{background:#f4f4f4;padding:1px 3px}"
    )
    return f"<!doctype html><html><head><meta charset='utf-8'><title>LIDO ablation results</title><style>{style}</style></head><body>{''.join(out)}</body></html>"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="directory of fetched run records (fetch_reports.sh output)")
    ap.add_argument("--extra", action="append", default=[], help='"label=run-dir" of a run outside --runs')
    ap.add_argument("--doc", required=True, help="markdown document to write")
    ap.add_argument("--out", required=True, help="directory for index.html")
    ap.add_argument("--publish-slug", default=None)
    args = ap.parse_args(argv)
    md = build(Path(args.runs), args.extra)
    Path(args.doc).write_text(md)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(to_html(md))
    print(f"wrote {args.doc} and {out / 'index.html'}")
    if args.publish_slug:
        res = subprocess.run(
            [
                sys.executable,
                str(PUBLISHER),
                "--source",
                str(out),
                "--slug",
                args.publish_slug,
                "--base-url",
                "https://ankachen.com",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        print((res.stdout + res.stderr).strip().splitlines()[-1] if (res.stdout or res.stderr) else "published")
    return 0


if __name__ == "__main__":
    sys.exit(main())
