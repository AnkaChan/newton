# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-stage timing of one query and one physical step (Anka, 2026-10-13: "profiling with more granularity using
the L2 and L3 configurations; the time consumption of each step of the physics computation; the pseudo-code of the
inference step with the running time and percentage of each step").

For every checkpoint and every size class it builds one benchmark scene (`bench.scene_sets`, the same scenes as
tier B), prepares it, warms up, then runs `steps` physical steps of `queries` eager queries each and times every
stage with a device synchronisation before and after the stage. Stages nest: the energy pass is timed as a whole
and its three kernel launches (elastic + damping over the cells, contact over the pairs, inertia over the corners)
inside it; the advance is timed as a whole with its prepare, contact detection and start energy inside.

The synchronisations serialise the GPU, so the stage times add up to a little more than the uninstrumented time,
which is measured separately (`step_total_ms`). Eager network, no CUDA graphs, a batch of one scene, one GPU.

    python -m experiments.lido.profile_step --checkpoints <ckpt>... --classes 8k 32k 128k --out <dir>
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from . import contact, energy_kernel, physics
from . import hex as hx
from . import step as step_module
from .bench import scene_sets
from .bench.cli import checkpoint_label
from .bench.tier_states import load_checkpoint_network
from .config import TrainConfig


class Stopwatch:
    """Accumulates seconds per label; `wrap(label, fn)` returns `fn` timed with a synchronisation around it. Labels
    nest: a stage timed inside another stage is recorded under "outer/inner", so the same function (the energy
    pass, say) is told apart by where it ran (the query, or the prepare of the advance)."""

    def __init__(self, device):
        self.device = device
        self.times: dict[str, list[float]] = defaultdict(list)
        self.enabled = True
        self.stack: list[str] = []

    def wrap(self, label: str, fn):
        def timed(*args, **kwargs):
            if not self.enabled:
                return fn(*args, **kwargs)
            self.stack.append(label)
            key = "/".join(self.stack)
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                torch.cuda.synchronize(self.device)
                self.times[key].append(time.perf_counter() - t0)
                self.stack.pop()

        return timed

    def summary(self, divisor: int) -> dict[str, float]:
        """Mean milliseconds per `divisor` units (queries or steps) of every label: total time / divisor."""
        return {k: 1000.0 * sum(v) / max(divisor, 1) for k, v in self.times.items()}


@contextlib.contextmanager
def instrumented(step, sw: Stopwatch):
    """Patches the stages of `step.query`, `step.commit` and `step.advance` with timed wrappers; restores them."""
    net = step.net
    saved = []

    def patch(obj, name, label):
        fn = getattr(obj, name)
        saved.append((obj, name, fn))
        setattr(obj, name, sw.wrap(label, fn))

    # the query
    patch(physics, "modes_and_center", "geometry: modes and centre")
    patch(step_module, "frames", "geometry: frames")
    patch(hx, "modes", "mode projections (input gradient, achieved)")
    patch(hx, "modes_to_gauss", "mode projections (to Gauss)")
    patch(step.fusion, "project_gradient", "input gradient: fusion projection")
    patch(step_module, "features", "features")
    patch(net.contact_encoder, "forward", "network: contact encoder")
    patch(net.node_encoder, "forward", "network: node encoder")
    if getattr(net, "contact_projection", None) is not None:
        patch(net.contact_projection, "forward", "network: contact projection")
    patch(net, "edge_code", "network: edge code")
    patch(net.condition_encoder, "forward", "network: condition encoder")
    for i, layer in enumerate(net.layers):
        patch(layer, "forward", f"network: layer {i + 1}")
    patch(net.output_norm, "forward", "network: read-out")
    patch(net.correction_head, "forward", "network: read-out")
    if getattr(net, "step_head", None) is not None:  # absent in the global_norm form
        patch(net.step_head, "forward", "network: read-out")
    patch(step, "centroid_target", "translation module")
    patch(step, "learned_centroid_target", "translation module")
    patch(step.fusion, "fuse", "fusion solve")
    patch(physics, "energy_and_grad", "energy and gradient")
    patch(physics, "residual", "diagnostics")
    patch(physics, "inverted_cells", "diagnostics")
    patch(step, "commit", "commit")
    # the physics inside the energy pass: the three launches
    patch(energy_kernel, "_launch_cells", "elastic + damping (cells kernel)")
    patch(energy_kernel, "launch_contact", "contact energy (pairs kernel)")
    patch(energy_kernel, "_launch_corners", "inertia (corners kernel)")
    # the step: advance, its prepare, contact detection and its broad phase
    patch(step, "advance", "advance")
    patch(step, "prepare", "prepare")
    patch(contact, "detect", "contact detection")
    patch(contact, "_candidates", "candidates (broad phase, mesh queries)")
    patch(hx, "gauss_deformation", "geometry: Gauss deformation")
    patch(step_module, "reference_rotation", "geometry: reference rotation")
    patch(physics, "centroid", "centroids")
    patch(step, "_check_picard", "Picard check")
    try:
        yield
    finally:
        for obj, name, fn in reversed(saved):
            setattr(obj, name, fn)


def one_scene(cfg: TrainConfig, size_class: str, device, cells: int | None = None):
    from .augment import Augmenter
    from .grid import GridCache
    from .runner import scene_batch

    index = next(i for i in range(scene_sets.SCENE_COUNT) if scene_sets.scene_class(i) == size_class)
    variant = scene_sets.scene_config(cfg, index, cells=cells)
    scene = scene_sets.sample_bench_scene(cfg, index, cells=cells)
    grids, aug = GridCache(device, getattr(cfg, "context_window", "ring1")), Augmenter(device)
    batch = scene_batch(scene, grids, aug, device, physical_floor=variant.physical_floor)
    return batch, index


def run_steps(step, batch, steps: int, queries: int) -> None:
    with torch.no_grad():
        for _ in range(steps):
            for _ in range(queries):
                step.commit(batch, step.query(batch))
            X_p, V_p = batch.advance_prescribed(batch.active)
            step.advance(batch, batch.active, None, prescribed=X_p, prescribed_velocity=V_p)


def profile(checkpoint: str, size_class: str, device, *, steps: int, queries: int, cells: int | None) -> dict:
    _net, cfg, step, _info = load_checkpoint_network(checkpoint, device)
    batch, index = one_scene(cfg, size_class, device, cells)
    with torch.no_grad():
        step.prepare(batch, batch.active, None)
    run_steps(step, batch, 1, max(2, queries))  # warm-up: kernels compiled, caches filled
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    run_steps(step, batch, steps, queries)  # uninstrumented
    torch.cuda.synchronize(device)
    total = time.perf_counter() - t0
    sw = Stopwatch(device)
    with instrumented(step, sw):
        run_steps(step, batch, steps, queries)
    n_q = steps * queries
    per_query = {k: v for k, v in sw.summary(n_q).items() if not k.startswith("advance")}
    per_step = {k: v for k, v in sw.summary(steps).items() if k.startswith("advance")}
    # the top-level stages (no "/") add up; nested ones are shown indented and not summed
    top_q = sum(v for k, v in per_query.items() if "/" not in k)
    top_s = sum(v for k, v in per_step.items() if "/" not in k)
    return {
        "checkpoint": checkpoint,
        "label": checkpoint_label(checkpoint),
        "num_layers": int(getattr(cfg, "num_layers", 1)),
        "context_window": getattr(cfg, "context_window", "ring1"),
        "gradient_input": getattr(cfg, "gradient_input", "fusion"),
        "size_class": size_class,
        "scene_index": index,
        "cells": int(batch.cells.shape[0]),
        "objects": int(batch.O),
        "steps": steps,
        "queries_per_step": queries,
        "step_total_ms": 1000.0 * total / steps,
        "stage_ms_per_query": per_query,
        "stage_ms_per_step": per_step,
        "instrumented_sum_ms_per_step": top_q * queries + top_s,
        "device": torch.cuda.get_device_name(device) if torch.cuda.is_available() else str(device),
    }


def pseudo_code(r: dict) -> str:
    """The inference step as pseudo-code, every line with its measured time and its share of the instrumented step."""
    q, st = r["stage_ms_per_query"], r["stage_ms_per_step"]
    K = r["queries_per_step"]
    total = sum(v for k, v in q.items() if "/" not in k) * K + sum(v for k, v in st.items() if "/" not in k)

    def line(indent: int, text: str, ms: float, per_step: bool) -> str:
        share = 100.0 * ms * (1 if per_step else K) / total
        unit = "per step " if per_step else "per query"
        return f"{'    ' * indent}{text:<60s} {ms:8.2f} ms {unit} {share:5.1f} %"

    def get(d: dict, key: str) -> float:
        return float(d.get(key, 0.0))

    L = r["num_layers"]
    q_total = sum(v for k, v in q.items() if "/" not in k)
    out = [
        f"# {r['label']}: {L} layer(s), {r['context_window']} window, {r['gradient_input']} gradient; "
        f"{r['size_class']} class ({r['cells']} cells, {r['objects']} bodies); {K} queries per step; {r['device']}",
        f"# instrumented step total {total:.1f} ms (uninstrumented {r['step_total_ms']:.1f} ms); "
        "shares are of the instrumented total",
        "",
        f"{'for each physical step:':<64s} {total:8.1f} ms per step  100.0 %",
        f"{'    for k in 1..' + str(K) + ':':<64s} {q_total:8.2f} ms per query {100.0 * q_total * K / total:5.1f} %",
    ]
    out.append(
        line(
            2,
            "m, c, F = modes_and_center(x); R = frames(F)",
            get(q, "geometry: modes and centre") + get(q, "geometry: frames"),
            False,
        )
    )
    grad = get(q, "mode projections (input gradient, achieved)") + get(q, "input gradient: fusion projection")
    out.append(line(2, "g_m = input gradient (mode projection / fusion projection)", grad, False))
    out.append(line(2, "feats = features(batch, x, R, m, F, g_m)", get(q, "features"), False))
    net = sum(v for k, v in q.items() if k.startswith("network") and "/" not in k)
    out.append(line(2, "out = net(feats):", net, False))
    for k in (
        "network: contact encoder",
        "network: node encoder",
        "network: contact projection",
        "network: edge code",
        "network: condition encoder",
    ):
        if k in q:
            out.append(line(3, k.split(": ")[1], q[k], False))
    for i in range(L):
        k = f"network: layer {i + 1}"
        if k in q:
            out.append(line(3, f"attention layer {i + 1}", q[k], False))
    if "network: read-out" in q:
        out.append(line(3, "read-out (norm, correction head, step head)", q["network: read-out"], False))
    out.append(line(2, "c_t = translation module (centroid target)", get(q, "translation module"), False))
    out.append(
        line(
            2,
            "d = fusion.fuse(modes_to_gauss(dm_world), c_t)   [sparse solve]",
            get(q, "fusion solve") + get(q, "mode projections (to Gauss)"),
            False,
        )
    )
    out.append(line(2, "E_after, gX_after = energy_and_grad(x + d):", get(q, "energy and gradient"), False))
    for k, text in (
        ("elastic + damping (cells kernel)", "elastic + damping kernel over the cells"),
        ("contact energy (pairs kernel)", "contact energy kernel over the pairs"),
        ("inertia (corners kernel)", "inertia kernel over the corners"),
    ):
        kk = f"energy and gradient/{k}"
        if kk in q:
            out.append(line(3, text, q[kk], False))
    out.append(line(2, "residual, inverted cells (diagnostics)", get(q, "diagnostics"), False))
    out.append(line(2, "commit: x, E, gX, history <- candidate", get(q, "commit"), False))
    out.append(line(1, "X, V <- candidate; prescribed pins; prepare():", get(st, "advance"), True))
    for k, text in (
        ("advance/prepare", "prepare:"),
        ("advance/prepare/geometry: Gauss deformation", "    C_prev = F_prev^T F_prev (Gauss deformation)"),
        ("advance/prepare/geometry: reference rotation", "    reference rotation"),
        ("advance/prepare/geometry: modes and centre", "    m_prev (modes and centre)"),
        ("advance/prepare/centroids", "    centroids c_n, cdot_n"),
        ("advance/prepare/contact detection", "    pairs = contact.detect(X, V):"),
        (
            "advance/prepare/contact detection/candidates (broad phase, mesh queries)",
            "        candidates (broad phase, mesh queries)",
        ),
        ("advance/prepare/energy and gradient", "    E, gX = energy_and_grad(x) at the new step start:"),
        ("advance/prepare/energy and gradient/elastic + damping (cells kernel)", "        elastic + damping kernel"),
        ("advance/prepare/energy and gradient/contact energy (pairs kernel)", "        contact energy kernel"),
        ("advance/prepare/energy and gradient/inertia (corners kernel)", "        inertia kernel"),
        ("advance/prepare/Picard check", "    Picard check"),
    ):
        if k in st:
            out.append(line(2, text, st[k], True))
    return "\n".join(out)


def table(rows: list[dict]) -> str:
    """Markdown: one table per size class, stages as rows (nested ones indented), checkpoints as columns."""
    out = []
    for size_class in sorted({r["size_class"] for r in rows}, key=lambda c: int(c.rstrip("k"))):
        sub = [r for r in rows if r["size_class"] == size_class]
        labels = [r["label"] for r in sub]
        stages: list[str] = []
        for r in sub:
            for k in list(r["stage_ms_per_query"]) + list(r["stage_ms_per_step"]):
                if k not in stages:
                    stages.append(k)
        out.append(
            f"### {size_class} cells (scene {sub[0]['scene_index']}, {sub[0]['cells']} cells, {sub[0]['objects']} bodies)\n"
        )
        out.append("| Stage (ms) | " + " | ".join(labels) + " |")
        out.append("|---|" + "---|" * len(labels))
        for k in stages:
            vals = []
            for r in sub:
                v = r["stage_ms_per_query"].get(k, r["stage_ms_per_step"].get(k))
                vals.append("-" if v is None else f"{v:.2f}")
            depth = k.count("/")
            name = ("&nbsp;&nbsp;&nbsp;&nbsp;" * depth) + ("↳ " if depth else "") + k.split("/")[-1]
            unit = " (per step)" if k.startswith("advance") else " (per query)"
            out.append(f"| {name}{unit} | " + " | ".join(vals) + " |")
        out.append(
            "| **sum of top-level stages per query** | "
            + " | ".join(f"{sum(v for k, v in r['stage_ms_per_query'].items() if '/' not in k):.2f}" for r in sub)
            + " |"
        )
        out.append(
            f"| **step total, uninstrumented ({sub[0]['queries_per_step']} queries + advance)** | "
            + " | ".join(f"{r['step_total_ms']:.1f}" for r in sub)
            + " |"
        )
        out.append(
            "| **step total, sum of stages** | "
            + " | ".join(f"{r['instrumented_sum_ms_per_step']:.1f}" for r in sub)
            + " |"
        )
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--classes", nargs="+", default=["8k", "32k", "128k"])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--queries", type=int, default=8)
    ap.add_argument("--cells", type=int, default=None, help="override of the class cell budget (tests)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    device = torch.device(args.device)
    rows = []
    for size_class in args.classes:
        for ck in args.checkpoints:
            r = profile(ck, size_class, device, steps=args.steps, queries=args.queries, cells=args.cells)
            rows.append(r)
            print(
                f"{r['label']} {size_class}: step {r['step_total_ms']:.1f} ms uninstrumented, "
                f"stages sum {r['instrumented_sum_ms_per_step']:.1f} ms",
                flush=True,
            )
    md = table(rows)
    codes = "\n\n".join(pseudo_code(r) for r in rows)
    print(md)
    print(codes)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "profile.json").write_text(json.dumps(rows, indent=2))
        (out / "profile.md").write_text(md + "\n")
        (out / "pseudo_code.txt").write_text(codes + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
