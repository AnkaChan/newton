# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Build the results page of the NeIO stage 1 demos from the recorder's output.

    python -m experiments.neio.demos.site <results_dir> <page_dir>

The page is one self-contained ``index.html`` next to its videos. The runs of one scene are combined into one video
with one labelled panel per solver, so that they play in step. One more video shows all scenes in sequence. Every
video gets a content hash in its file name, so a replaced video is never served from a cache under the old name.
"""

from __future__ import annotations

import hashlib
import html
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SCENE_ORDER = (
    "rigid_chain",
    "box_stack",
    "chain_on_ground",
    "cloth_hang",
    "cloth_sphere",
    "tet_drop",
    "cloth_on_boxes",
    "box_on_soft",
    "grasp",
)
KIND_TITLE = {
    "rigid": "Rigid bodies (NeIO rigid)",
    "deformable": "Deformables (NeIO deformable)",
    "coupling": "Coupling: both in one step",
}
MAIN_ARMS = (("vbd", "SolverVBD, 30 iterations"), ("neio10", "NeIO, 10 iterations"), ("neio30", "NeIO, 30 iterations"))
ABLATION_ARMS = (
    ("neio30", "page configuration"),
    ("neio30_split", "group per articulation and per deformable"),
    ("neio30_velocity", "start at x + dt v"),
    ("neio30_clear", "history cleared each step"),
    ("neio30_keepscale", "vectors cleared, scale kept"),
)

CSS = """
:root { --bg:#fbfbfa; --fg:#1d1d1f; --muted:#5f6368; --line:#d9d9de; --card:#ffffff; --accent:#0b62d6; --bad:#b3261e; --good:#1b7f3b; }
@media (prefers-color-scheme: dark) { :root { --bg:#131416; --fg:#e8e8ea; --muted:#a0a4ab; --line:#33363b; --card:#1b1d20; --accent:#7ab0ff; --bad:#ff8a80; --good:#7bd88f; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
main { max-width:1120px; margin:0 auto; padding:28px 16px 64px; }
h1 { font-size:1.9rem; margin:0 0 4px; } h2 { font-size:1.35rem; margin:42px 0 10px; padding-top:14px; border-top:1px solid var(--line); }
h3 { font-size:1.08rem; margin:26px 0 6px; } p, li { max-width:78ch; } .muted { color:var(--muted); }
code { font:0.9em ui-monospace,SFMono-Regular,Menlo,monospace; background:color-mix(in srgb,var(--fg) 8%,transparent); padding:1px 5px; border-radius:4px; }
figure.video { margin:10px 0 6px; background:var(--card); border:1px solid var(--line); border-radius:8px; overflow:hidden; }
figure.video video { width:100%; display:block; background:#000; } figure.video figcaption { padding:6px 10px; font-size:0.86rem; color:var(--muted); }
.failed { color:var(--bad); font-weight:600; } .ok { color:var(--good); }
.scroll { overflow-x:auto; } table { border-collapse:collapse; font-size:0.9rem; margin:8px 0 4px; }
th, td { border-bottom:1px solid var(--line); padding:6px 10px; text-align:right; white-space:nowrap; font-variant-numeric:tabular-nums; }
th:first-child, td:first-child { text-align:left; } th { color:var(--muted); font-weight:600; }
"""


def load(results: Path) -> dict:
    runs = {}
    for path in sorted(results.glob("*.json")):
        run = json.loads(path.read_text())
        runs[(run["scene"], run["arm"])] = run
    return runs


def number(value, digits=1, unit="") -> str:
    if value is None:
        return "n/a"
    if abs(value) >= 100:
        return f"{value:.0f}{unit}"
    return f"{value:.{digits}f}{unit}"


def status(run) -> str:
    if run is None:
        return '<span class="muted">not run</span>'
    if run["failed_at_frame"] is not None:
        return f'<span class="failed">blow-up at {run["failed_at_frame"] / 60.0:.2f} s</span>'
    return '<span class="ok">ran to the end</span>'


FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def video_source(results: Path, scene: str, arm: str) -> Path | None:
    source = results / f"{scene}_{arm}.mp4"
    return source if source.exists() and source.stat().st_size >= 2000 else None


def panel_row(scratch: Path, first_input: int, labels: list[str], title: str | None, out: str) -> str:
    """Filter chain for one scene: a label on each input, the inputs side by side, optionally a title bar on top."""

    def text(name: str, value: str, options: str) -> str:
        path = scratch / f"{name}.txt"
        path.write_text(value)  # a text file avoids the escaping rules of the filter graph
        return f"drawtext=fontfile={FONT}:textfile={path}:fontcolor=white:{options}"

    chains, panels = [], ""
    for k, label in enumerate(labels):
        chains.append(
            f"[{first_input + k}:v]{text(f'{out}_{k}', label, 'x=16:y=14:fontsize=30:box=1:boxcolor=black@0.55:boxborderw=10')}[{out}p{k}]"
        )
        panels += f"[{out}p{k}]"
    row = f"hstack=inputs={len(labels)}" if len(labels) > 1 else "null"
    if title is not None:
        row += f",pad=iw:ih+64:0:64:color=0x16181b,{text(f'{out}_title', title, 'x=20:y=16:fontsize=34')}"
    chains.append(f"{panels}{row}[{out}]")
    return ";".join(chains)


def encode(sources: list[Path], filter_graph: str, output: str, page: Path, stem: str) -> str:
    """Run ffmpeg and store the result in the page folder under a name with a content hash."""
    import imageio_ffmpeg

    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
    for source in sources:
        command += ["-i", str(source)]
    target = page / f"{stem}.tmp.mp4"
    command += ["-filter_complex", filter_graph, "-map", f"[{output}]", "-an", "-c:v", "libx264", "-preset", "slow"]
    command += ["-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    subprocess.run(command, check=True)
    name = f"{stem}.{hashlib.sha256(target.read_bytes()).hexdigest()[:8]}.mp4"
    target.replace(page / name)
    return name


def main_videos(results: Path, runs: dict, scene: str) -> tuple[list[Path], list[str]]:
    """The videos of the main arms of one scene that exist, with their panel labels."""
    sources, labels = [], []
    for arm, label in MAIN_ARMS:
        source = video_source(results, scene, arm) if (scene, arm) in runs else None
        if source is not None:
            sources.append(source)
            failed = runs[(scene, arm)]["failed_at_frame"] is not None
            labels.append(label + (" (blow-up)" if failed else ""))
    return sources, labels


def combined_video(results: Path, page: Path, runs: dict, scene: str) -> str | None:
    """One video per scene: the main arms side by side, in step."""
    sources, labels = main_videos(results, runs, scene)
    if not sources:
        return None
    with tempfile.TemporaryDirectory() as scratch:
        return encode(sources, panel_row(Path(scratch), 0, labels, None, "v"), "v", page, f"{scene}_combined")


def reel_video(results: Path, page: Path, runs: dict, scenes: list[str]) -> str | None:
    """One video for the page: every scene that has all main arms, one after the other, with its title."""
    sources, chains, outputs = [], [], ""
    with tempfile.TemporaryDirectory() as scratch:
        for scene in scenes:
            scene_sources, labels = main_videos(results, runs, scene)
            if len(scene_sources) != len(MAIN_ARMS):
                continue
            out = f"s{len(chains)}"
            chains.append(panel_row(Path(scratch), len(sources), labels, runs[(scene, MAIN_ARMS[0][0])]["title"], out))
            sources += scene_sources
            outputs += f"[{out}]"
        if not chains:
            return None
        chains.append(f"{outputs}concat=n={len(chains)}:v=1:a=0[v]")
        return encode(sources, ";".join(chains), "v", page, "all_scenes")


def trajectory_difference(results: Path, scene: str, arm: str) -> tuple[float, float] | None:
    """(mean, max) position difference [mm] to the SolverVBD run over the whole recording."""
    a, b = results / f"{scene}_{arm}.npz", results / f"{scene}_vbd.npz"
    if not (a.exists() and b.exists()):
        return None
    run, ref = np.load(a), np.load(b)
    key = "particle_q" if run["particle_q"].size else "body_q"
    frames = min(len(run[key]), len(ref[key]))
    if frames == 0:
        return None
    difference = np.linalg.norm(run[key][:frames, :, :3] - ref[key][:frames, :, :3], axis=-1)
    return float(1000.0 * difference.mean()), float(1000.0 * difference.max())


def scene_block(results: Path, page: Path, runs: dict, scene: str) -> str:
    first = next((runs[(scene, arm)] for arm, _ in MAIN_ARMS if (scene, arm) in runs), None)
    if first is None:
        return ""
    counts = []
    if first["bodies"]:
        counts.append(f"{first['bodies']} bodies, {first['joints']} joints")
    if first["particles"]:
        what = "tets" if first["tets"] else "triangles"
        counts.append(f"{first['particles']} particles, {first['tets'] or first['triangles']} {what}")
    out = [
        f'<h3 id="{scene}">{html.escape(first["title"])}</h3>',
        f'<p>{html.escape(first["description"])} <span class="muted">({"; ".join(counts)}; time step 1/{round(1 / first["dt"])} s)</span></p>',
    ]
    video = combined_video(results, page, runs, scene)
    media = (
        f'<video src="{video}" controls loop muted playsinline preload="metadata"></video>'
        if video
        else '<div style="padding:40px 10px;text-align:center" class="muted">no video</div>'
    )
    caption = "; ".join(f"{label}: {status(runs.get((scene, arm)))}" for arm, label in MAIN_ARMS)
    out.append(f'<figure class="video">{media}<figcaption>Left to right. {caption}</figcaption></figure>')
    rows = []
    for arm, label in MAIN_ARMS[1:]:
        run = runs.get((scene, arm))
        if run is None:
            continue
        rows.append(
            f"<tr><td>{label}</td><td>{number(run.get('particle_error_left_percent_median'))}</td>"
            f"<td>{number(run.get('particle_error_left_percent_p90'))}</td><td>{number(run.get('body_error_left_percent_median'))}</td>"
            f"<td>{number(run.get('body_error_left_percent_p90'))}</td><td>{number(run['ms_per_step'])}</td></tr>"
        )
    if rows:
        out.append(
            '<div class="scroll"><table><tr><th>Run</th><th>Particles: error left, median [%]</th><th>90th percentile [%]</th>'
            "<th>Bodies: error left, median [%]</th><th>90th percentile [%]</th><th>Time per step [ms]</th></tr>"
            + "".join(rows)
            + "</table></div>"
        )
    return "\n".join(out)


def build(results_dir: str, page_dir: str) -> None:
    results, page = Path(results_dir), Path(page_dir)
    page.mkdir(parents=True, exist_ok=True)
    runs = load(results)
    parts = [
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow"><title>NeIO stage 1: first results</title><style>{CSS}</style></head><body><main>
<h1>NeIO stage 1: first results</h1>
<p class="muted">Neural Intrinsic Optimizer on Newton. Rigid bodies, deformables and their coupling, inference only. 2026-11-24 (Pacific time).</p>
{INTRO}"""
    ]
    by_kind = {}
    for scene in SCENE_ORDER:
        run = next((runs[(scene, arm)] for arm, _ in MAIN_ARMS if (scene, arm) in runs), None)
        if run:
            by_kind.setdefault(run["kind"], []).append(scene)
    reel = reel_video(
        results, page, runs, [scene for scene in SCENE_ORDER if any(scene in v for v in by_kind.values())]
    )
    if reel:
        parts.append(
            '<h2 id="all">All scenes in one video</h2>'
            f'<figure class="video"><video src="{reel}" controls loop muted playsinline preload="metadata"></video>'
            "<figcaption>All scenes in sequence. Left to right: "
            + ", ".join(label for _, label in MAIN_ARMS)
            + ".</figcaption></figure>"
        )
    for kind in ("rigid", "deformable", "coupling"):
        if kind in by_kind:
            parts.append(f'<h2 id="{kind}">{KIND_TITLE[kind]}</h2>')
            parts += [scene_block(results, page, runs, scene) for scene in by_kind[kind]]

    # difference to SolverVBD where both solve the same objective (no contact)
    rows = []
    for scene in ("rigid_chain", "cloth_hang"):
        for arm, label in MAIN_ARMS[1:]:
            difference = trajectory_difference(results, scene, arm)
            if difference and (scene, arm) in runs:
                rows.append(
                    f"<tr><td>{html.escape(runs[(scene, arm)]['title'])}</td><td>{label}</td>"
                    f"<td>{difference[0]:.2f}</td><td>{difference[1]:.2f}</td></tr>"
                )
    if rows:
        parts.append(
            DIFFERENCE_TEXT + '<div class="scroll"><table><tr><th>Scene</th><th>Run</th><th>Mean difference [mm]</th>'
            "<th>Largest difference [mm]</th></tr>" + "".join(rows) + "</table></div>"
        )

    # ablations
    rows = []
    for scene in SCENE_ORDER:
        if not any((scene, arm) in runs for arm, _ in ABLATION_ARMS[1:]):
            continue
        for arm, label in ABLATION_ARMS:
            run = runs.get((scene, arm))
            if run is None:
                continue
            rows.append(
                f"<tr><td>{html.escape(run['title'])}</td><td>{label}</td><td>{status(run)}</td>"
                f"<td>{number(run.get('particle_gradient_end_median'), 3)}</td>"
                f"<td>{number(run.get('body_gradient_end_median'), 3)}</td>"
                f"<td>{number(run.get('particle_error_left_percent_median'))}</td>"
                f"<td>{number(run.get('body_error_left_percent_median'))}</td></tr>"
            )
    if rows:
        parts.append(
            ABLATION_TEXT + '<div class="scroll"><table><tr><th>Scene</th><th>Arm (30 iterations)</th><th>Result</th>'
            "<th>Particles: gradient left, median [N]</th><th>Bodies: gradient left, median [N]</th>"
            "<th>Particles: error left, median [%]</th><th>Bodies: error left, median [%]</th></tr>"
            + "".join(rows)
            + "</table></div>"
        )
    parts.append(CLOSING + "</main></body></html>")
    (page / "index.html").write_text("\n".join(parts))
    print("page:", page / "index.html", "runs:", len(runs))


INTRO = ""
DIFFERENCE_TEXT = ""
ABLATION_TEXT = ""
CLOSING = ""

if __name__ == "__main__":
    from . import site_text

    INTRO, DIFFERENCE_TEXT, ABLATION_TEXT, CLOSING = (
        site_text.INTRO,
        site_text.DIFFERENCE,
        site_text.ABLATION,
        site_text.CLOSING,
    )
    build(sys.argv[1], sys.argv[2])
