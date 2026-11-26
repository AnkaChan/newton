# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run one demo scene with one solver arm; write a video, the trajectory and the convergence numbers.

    python -m experiments.neio.demos.record <scene> <arm> <out_dir> [--seconds=S] [--no-video] [--eager]
        [--rigid=rigid_e|rigid_c|rigid_two_scales]
    python -m experiments.neio.demos.record <scene> <arm> --show [--eager] [--rigid=rigid_e|rigid_c|rigid_two_scales]

``--show`` opens the viewer window and runs until the window is closed; it writes no files. ``--eager`` runs
without graph capture. ``--rigid`` selects the checkpoint of NeIO rigid: ``rigid_e`` (default; 270,000 steps,
history window 3), ``rigid_c`` (80,000 steps, history window 1; the checkpoint of the first results page) or
``rigid_two_scales`` (40,000 steps of a training with a wider stiffness range and with damping).

Arms: ``neio10``, ``neio30`` (SolverNeIO with 10 or 30 iterations, one normalisation group per world), ``vbd``
(SolverVBD, the look reference), and the ablation arms ``neio30_split`` (one group per articulation and per
deformable), ``neio30_velocity`` (the iterate starts at ``x + dt v``), ``neio30_clear`` and ``neio30_keepscale``
(history option).
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WIDTH, HEIGHT, FPS = 960, 540, 60
FOV = 30.0  # degrees
CHECKPOINTS = Path(__file__).resolve().parents[2] / "neio-reference" / "checkpoints"
RIGID_CHECKPOINTS = {
    "rigid_e": str(CHECKPOINTS / "rigid_e" / "weights_270000.pt"),  # history window 3
    "rigid_c": str(CHECKPOINTS / "rigid_c" / "weights_80000.pt"),  # history window 1
    # trained with a wider stiffness range and with damping; rotation as an arc length, two step scales
    "rigid_two_scales": str(CHECKPOINTS / "rigid_two_scales" / "weights_40000.pt"),
}
RIGID_DEFAULT = "rigid_e"
DEFORMABLE = str(CHECKPOINTS / "particle_local_iso_500k" / "weights_500000.pt")

# The main arms use one normalisation group per world, the grouping the checkpoints trained with: on free bodies in
# contact it is the robust choice (see the ablation). "neio30_split" is decision D6: one group per articulation and
# per deformable.
ARMS = {
    "neio10": dict(iterations=10),
    "neio30": dict(iterations=30),
    "neio30_split": dict(iterations=30, group_by="split"),
    "neio30_velocity": dict(iterations=30, initialization="inertia-velocity-only"),
    "neio30_clear": dict(iterations=30, history="clear"),
    "neio30_keepscale": dict(iterations=30, history="keep_scale"),
    "vbd": dict(iterations=30),
}


def start_xvfb():
    if os.environ.get("DISPLAY"):
        return None
    read_fd, write_fd = os.pipe()
    process = subprocess.Popen(
        [
            shutil.which("Xvfb"),
            "-displayfd",
            str(write_fd),
            "-screen",
            "0",
            f"{WIDTH}x{HEIGHT}x24",
            "-ac",
            "+extension",
            "GLX",
            "-nolisten",
            "tcp",
        ],
        pass_fds=(write_fd,),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.close(write_fd)
    with os.fdopen(read_fd) as pipe:
        os.environ["DISPLAY"] = f":{pipe.readline().strip()}"
    return process


def make_solver(scene, arm: str, pipeline, rigid_checkpoint: str = RIGID_DEFAULT):
    import newton

    from .. import SolverNeIO

    options = dict(ARMS[arm])
    iterations = options.pop("iterations")
    model = scene.model
    if arm == "vbd":
        # the recommended mode of SolverVBD: compliant ALM with the stiffness of the model
        return newton.solvers.SolverVBD(
            model, iterations=iterations, rigid_compliant_alm=True, collision_pipeline=pipeline, **scene.solver
        )
    history = options.pop("history", "carry")
    world = options.pop("group_by", "world") == "world"
    rigid = dict(
        checkpoint=RIGID_CHECKPOINTS[rigid_checkpoint],
        inference="torch",
        history_at_step_start=history,
        group_by="world" if world else "articulation",
    )
    particle = dict(
        checkpoint=DEFORMABLE,
        inference="torch",
        history_at_step_start=history,
        group_by="world" if world else "deformable",
    )
    return SolverNeIO(
        model,
        iterations=iterations,
        collision_pipeline=pipeline,
        rigid_optimizer_options=rigid if model.body_count else None,
        particle_optimizer_options=particle if model.particle_count else None,
        **options,
        **scene.solver,
    )


def record(
    scene_name: str,
    arm: str,
    out_dir: str | None,
    video: bool = True,
    seconds: float | None = None,
    capture: bool = True,
    show: bool = False,
    rigid: str = RIGID_DEFAULT,
) -> dict:
    video = video and not show
    xvfb = start_xvfb() if video else None
    import imageio_ffmpeg
    import warp as wp

    import newton

    from .scenes import SCENES

    wp.config.log_level = 30
    scene = SCENES[scene_name]()
    model = scene.model
    if not show:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
    pipeline = newton.CollisionPipeline(model, **scene.pipeline) if scene.contact else None
    solver = make_solver(scene, arm, pipeline, rigid)
    neio = arm != "vbd"
    if neio:
        solver.record_convergence = True
    state_0, state_1, control = model.state(), model.state(), model.control()
    # the states start from the body poses of the builder (no eval_fk: a scene may give its links relative rotations)

    substeps = max(1, round(1.0 / (FPS * scene.dt)))
    frames = round((scene.seconds if seconds is None else seconds) * FPS)
    if show and seconds is None:
        frames = None  # until the window is closed
    encoder = viewer = None
    if video or show:
        viewer = newton.viewer.ViewerGL(width=WIDTH, height=HEIGHT, headless=not show)
        viewer.set_model(model)
        position, pitch, yaw = scene.camera
        viewer.set_camera(wp.vec3(*position), pitch, yaw)
        viewer.camera.fov = FOV
    if video:
        encoder = subprocess.Popen(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{WIDTH}x{HEIGHT}",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "23",
                "-movflags",
                "+faststart",
                str(out / f"{scene_name}_{arm}.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    particle_traj, body_traj, convergence = [], [], []
    failed_at = None
    wall = 0.0
    sim_time = 0.0
    graph = None
    arrays = [
        name for name in ("particle_q", "particle_qd", "body_q", "body_qd") if getattr(state_0, name, None) is not None
    ]

    def frame_steps():
        """One video frame: ``substeps`` solver steps; the result is always in ``state_0``."""
        a, b = state_0, state_1
        for _ in range(substeps):
            a.clear_forces()
            solver.step(a, b, control, None, scene.dt)
            a, b = b, a
        if substeps % 2:
            for name in arrays:
                wp.copy(getattr(state_0, name), getattr(state_1, name))

    frame = -1
    for frame in itertools.count() if frames is None else range(frames):
        if show and not viewer.is_running():
            break
        if scene.drive is not None:
            scene.drive(sim_time, control)
        if neio:
            solver.convergence_slot = 0
        wp.synchronize()
        t0 = time.perf_counter()
        if frame == 0 or not capture:
            frame_steps()  # the first frame runs eagerly: it loads the kernels and sizes the buffers
        else:
            if graph is None:
                with wp.ScopedCapture() as scope:
                    frame_steps()
                graph = scope.graph
                wall, t0 = 0.0, time.perf_counter()
            wp.capture_launch(graph)
        wp.synchronize()
        wall += time.perf_counter() - t0
        sim_time += scene.dt * substeps
        if neio:
            convergence.append(solver.convergence_buffer[:substeps].cpu().numpy().copy())
        if model.particle_count:
            particle_traj.append(state_0.particle_q.numpy().copy())
        if model.body_count:
            body_traj.append(state_0.body_q.numpy().copy())
        values = np.concatenate([a[-1].ravel() for a in (particle_traj, body_traj) if a])
        if failed_at is None and (not np.isfinite(values).all() or np.abs(values).max() > 1.0e3):
            failed_at = frame
        if viewer is not None and failed_at is None:
            viewer.begin_frame(sim_time)
            viewer.log_state(state_0)
            viewer.end_frame()
            if encoder is not None:
                encoder.stdin.write(viewer.get_frame().numpy().tobytes())
        if failed_at is not None:
            break
        if show:  # a window run has no end: keep only what the summary needs
            del particle_traj[:-1], body_traj[:-1], convergence[:-600]
    if encoder is not None:
        encoder.stdin.close()
        encoder.wait()
    if viewer is not None:
        viewer.close()
    if xvfb is not None:
        xvfb.terminate()

    frames = frame + 1 if frames is None else frames
    timed_frames = max(1, (failed_at if failed_at is not None else frames) - (1 if capture else 0))
    result = dict(
        scene=scene_name,
        arm=arm,
        kind=scene.kind,
        title=scene.title,
        description=scene.description,
        particles=int(model.particle_count),
        bodies=int(model.body_count),
        joints=int(model.joint_count),
        tets=int(model.tet_count),
        triangles=int(model.tri_count),
        dt=scene.dt,
        seconds=scene.seconds,
        frames=frames,
        substeps=substeps,
        failed_at_frame=failed_at,
        captured=bool(capture),
        rigid_checkpoint=rigid if neio and model.body_count else None,
        ms_per_step=1000.0 * wall / (timed_frames * substeps),
    )
    if neio and convergence:
        numbers = np.concatenate(convergence)  # [steps, 4]: particle start, particle end, body start, body end
        for key, column in (("particle", 0), ("body", 2)):
            start, end = numbers[:, column], numbers[:, column + 1]
            keep = (start > 0) & np.isfinite(end)
            if keep.any():
                left = 100.0 * end[keep] / start[keep]
                result[f"{key}_error_left_percent_median"] = float(np.median(left))
                result[f"{key}_error_left_percent_p90"] = float(np.percentile(left, 90))
                # absolute norms [N]: comparable between arms that start a step at different points
                result[f"{key}_gradient_start_median"] = float(np.median(start[keep]))
                result[f"{key}_gradient_end_median"] = float(np.median(end[keep]))
    if show:
        return result
    np.savez_compressed(
        out / f"{scene_name}_{arm}.npz",
        particle_q=np.array(particle_traj, dtype=np.float32),
        body_q=np.array(body_traj, dtype=np.float32),
    )
    (out / f"{scene_name}_{arm}.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    limit = [float(a.split("=")[1]) for a in sys.argv if a.startswith("--seconds=")]
    positional = [a for a in sys.argv[1:] if not a.startswith("--")]
    show = "--show" in sys.argv
    rigid = [a.split("=")[1] for a in sys.argv if a.startswith("--rigid=")]
    print(
        json.dumps(
            record(
                positional[0],
                positional[1],
                None if show else positional[2],
                video="--no-video" not in sys.argv,
                seconds=limit[0] if limit else None,
                capture="--eager" not in sys.argv,
                show=show,
                rigid=rigid[0] if rigid else RIGID_DEFAULT,
            ),
            indent=1,
        )
    )
