# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure warmed NeIO CUDA graph replay and eager steps on the stage-one scenes."""

import argparse
import json
import statistics
import time

import torch
import warp as wp

import newton
from experiments.neio import SolverNeIO
from experiments.neio.demos.record import DEFORMABLE, RIGID_CHECKPOINTS
from experiments.neio.demos.scenes import SCENES


def make_solver(scene, inference, iterations):
    model = scene.model

    def options(checkpoint):
        return dict(checkpoint=checkpoint, inference=inference, group_by="world")

    return SolverNeIO(
        model,
        iterations=iterations,
        rigid_optimizer_options=options(RIGID_CHECKPOINTS["rigid_two_scales"]) if model.body_count else None,
        particle_optimizer_options=options(DEFORMABLE) if model.particle_count else None,
        collision_pipeline=newton.CollisionPipeline(model, **scene.pipeline) if scene.contact else None,
        **scene.solver,
    )


def measure(action, *, repeats, samples, graph=False):
    wp.synchronize_device()
    if graph:
        with wp.ScopedCapture() as capture:
            action()

        def action():
            return wp.capture_launch(capture.graph)

    action()
    wp.synchronize_device()
    elapsed = []
    for _ in range(samples):
        start = time.perf_counter()
        for _ in range(repeats):
            action()
        wp.synchronize_device()
        elapsed.append((time.perf_counter() - start) * 1000 / repeats)
    return round(statistics.median(elapsed), 4)


def benchmark(scene_name, inference, iterations, repeats, samples):
    setup_start = time.perf_counter()
    scene = SCENES[scene_name]()
    solver = make_solver(scene, inference, iterations)
    solver.record_convergence = True
    model = scene.model
    a, b, control = model.state(), model.state(), model.control()
    wp.synchronize_device()
    setup_seconds = time.perf_counter() - setup_start

    def step(a, b):
        a.clear_forces()
        solver.step(a, b, control, None, scene.dt)

    def pair():
        step(a, b)
        step(b, a)

    start = time.perf_counter()
    pair()
    wp.synchronize_device()
    first_pair_seconds = round(time.perf_counter() - start, 3)
    result = dict(
        scene=scene_name,
        inference=inference,
        iterations=iterations,
        nodes=[model.body_count, model.particle_count],
        first_pair_seconds=first_pair_seconds,
        setup_seconds=round(setup_seconds, 3),
        gpu=torch.cuda.get_device_name(),
        warp=wp.__version__,
        torch=torch.__version__,
        repeats=repeats,
        samples=samples,
    )
    result["initial_pair_convergence"] = solver.convergence_buffer[:2].cpu().tolist()
    # Compilation and allocator initialization finish before either timed path.
    for _ in range(3):
        pair()
    wp.synchronize_device()

    def timed(action, graph):
        return measure(action, repeats=repeats, samples=samples, graph=graph)

    result["eager_step_ms"] = timed(pair, False) / 2
    result["graph_step_ms"] = timed(pair, True) / 2
    # Standalone captured phases use the buffers of a warmed iteration.
    opt = solver.rigid_optimizer or solver.particle_optimizer
    features = torch.zeros(model.body_count or model.particle_count, opt.network.input_size, device="cuda")
    with solver._torch_on_warp_stream(), torch.no_grad():
        phases = {
            "force": lambda: solver._evaluate_forces(a, b, control, solver._data.contacts, scene.dt),
            "iterate": lambda: opt.iterate(solver._data, False),
            "network": lambda: opt._network(features),
            "history": lambda: opt.commit(opt._proposed),
        }
        for name, action in phases.items():
            result[name + "_ms"] = timed(action, True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=["rigid_chain", "cloth_hang"])
    parser.add_argument("--inference", choices=["torch", "compiled", "warp"], default="warp")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    for scene_name in args.scenes:
        print(
            json.dumps(benchmark(scene_name, args.inference, args.iterations, args.repeats, args.samples)), flush=True
        )
