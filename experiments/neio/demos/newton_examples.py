# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run one of Newton's examples with its own solver or with ``SolverNeIO``; write a video and the numbers.

    python -m experiments.neio.demos.newton_examples <example> <arm> <out_dir> [--frames=N] [--no-video]
        [--iterations=N] [--tag=NAME] [--rigid=rigid_e|rigid_c|rigid_two_scales] [--contact-law=cubic|quadratic]
        [--initialization=inertia-full|inertia-velocity-only] [--group-by=world|split]
        [--history=carry|clear|keep_scale] [-- <arguments of the example>]
    python -m experiments.neio.demos.newton_examples <example> <arm> --show [--iterations=N] [-- <arguments>]

``--show`` opens the viewer window and runs until the window is closed; it writes no files.

``<example>`` is a name of ``python -m newton.examples`` (for example ``cloth_hanging``). Arms:

- ``newton``: the example as it ships. Nothing is changed.
- ``neio``: the same example object. Only the solver differs: where the example constructs ``SolverVBD``, it gets a
  ``SolverNeIO`` with the same iteration count and the options that both solvers have. The scene, the time step, the
  substeps, the controls and the camera are the example's own. ``--iterations=N`` overrides the iteration count;
  ``--tag=NAME`` then names the result files (default: the arm).

The scene of the example is never changed: every parameter of its model stays as Newton ships it. The options of
``SolverVBD`` that ``SolverNeIO`` does not have are dropped; the result file records their names.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .record import DEFORMABLE, FPS, HEIGHT, RIGID_CHECKPOINTS, RIGID_DEFAULT, WIDTH, start_xvfb


def make_neio_factory(
    log: dict,
    iterations: int | None,
    rigid_checkpoint: str = RIGID_DEFAULT,
    contact_law: str = "cubic",
    initialization: str = "inertia-full",
    group_by: str = "world",
    history: str = "carry",
):
    """A stand-in for ``SolverVBD`` inside an example: same call, returns a ``SolverNeIO``."""
    import torch

    from .. import SolverNeIO

    accepted = set(inspect.signature(SolverNeIO.__init__).parameters) - {"self", "model"}

    def factory(model, **options):
        external = bool(options.pop("integrate_with_external_rigid_solver", False))
        kept = {key: value for key, value in options.items() if key in accepted}
        log["dropped_options"] = sorted(set(options) - set(kept))
        log["kept_options"] = sorted(key for key in kept if key != "collision_pipeline")
        if iterations is not None:
            kept["iterations"] = iterations
        # "world": one normalisation group per world; "split": one per articulation and one per deformable
        world = group_by == "world"
        rigid = dict(
            checkpoint=RIGID_CHECKPOINTS[rigid_checkpoint],
            inference="torch",
            group_by="world" if world else "articulation",
            history_at_step_start=history,
        )
        particle = dict(
            checkpoint=DEFORMABLE,
            inference="torch",
            group_by="world" if world else "deformable",
            history_at_step_start=history,
        )
        bodies = bool(model.body_count) and not external
        solver = SolverNeIO(
            model,
            rigid_optimizer=None if external else "neio_rigid",
            rigid_optimizer_options=rigid if bodies else None,
            particle_optimizer_options=particle if model.particle_count else None,
            contact_law=contact_law,
            initialization=initialization,
            **kept,
        )
        solver.record_convergence = True
        solver.convergence_buffer = torch.zeros(512, 4, dtype=torch.float32, device=solver.convergence_buffer.device)
        log["solver"] = solver
        log["iterations"] = int(solver.iterations)
        log["rigid_checkpoint"] = rigid_checkpoint if bodies else None
        log["contact_law"] = contact_law
        log["initialization"] = initialization
        log["group_by"] = group_by
        log["history_at_step_start"] = history
        return solver

    factory.register_custom_attributes = lambda builder: _vbd().register_custom_attributes(builder)
    return factory


def _vbd():
    from newton._src.solvers.vbd.solver_vbd import SolverVBD

    return SolverVBD


@contextlib.contextmanager
def neio_in_place_of_vbd(
    module,
    log: dict,
    iterations: int | None,
    rigid_checkpoint: str = RIGID_DEFAULT,
    contact_law: str = "cubic",
    initialization: str = "inertia-full",
    group_by: str = "world",
    history: str = "carry",
):
    """While an example is constructed: ``SolverVBD`` (of ``newton.solvers`` and of the example ``module``) builds
    a ``SolverNeIO``. Nothing else of the example changes."""
    import newton

    original_solver = newton.solvers.SolverVBD
    factory = make_neio_factory(log, iterations, rigid_checkpoint, contact_law, initialization, group_by, history)
    imported = hasattr(module, "SolverVBD")  # the example did ``from newton.solvers import SolverVBD``
    newton.solvers.SolverVBD = factory
    if imported:
        module.SolverVBD = factory
    try:
        yield
    finally:
        newton.solvers.SolverVBD = original_solver
        if imported:
            module.SolverVBD = original_solver


def run(
    name: str,
    arm: str,
    out_dir: str | None,
    frames: int | None = 240,
    video: bool = True,
    iterations: int | None = None,
    extra=(),
    tag: str | None = None,
    show: bool = False,
    rigid: str = RIGID_DEFAULT,
    contact_law: str = "cubic",
    initialization: str = "inertia-full",
    group_by: str = "world",
    history: str = "carry",
) -> dict:
    tag = tag or arm
    video = video and not show
    xvfb = start_xvfb() if video else None
    import imageio_ffmpeg
    import warp as wp

    import newton
    import newton.examples
    import newton.viewer

    wp.config.log_level = 30
    module = importlib.import_module(newton.examples.get_examples()[name])
    example_class = module.Example
    parser = (
        example_class.create_parser() if hasattr(example_class, "create_parser") else newton.examples.create_parser()
    )
    args, unknown = parser.parse_known_args(["--viewer", "gl" if video or show else "null", "--headless", *extra])
    # an example that adds its options under ``__main__`` (for example ``--solver``) reads them from ``args`` by name
    for key, value in zip(unknown[::2], unknown[1::2], strict=True):
        setattr(args, key.lstrip("-").replace("-", "_"), value)
    if video or show:
        viewer = newton.viewer.ViewerGL(width=WIDTH, height=HEIGHT, headless=not show)
    else:
        viewer = newton.viewer.ViewerNull(num_frames=10**9)
    if not show:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

    log: dict = {}
    neio = arm == "neio"
    deferred_capture = neio and hasattr(example_class, "capture")
    if neio:
        # The first frame of the NeIO arm runs eagerly (it loads the kernels and sizes the buffers); the example's
        # own capture runs after it.
        original_capture = getattr(example_class, "capture", None)
        if deferred_capture:
            example_class.capture = lambda self: setattr(self, "graph", None)
        try:
            with neio_in_place_of_vbd(module, log, iterations, rigid, contact_law, initialization, group_by, history):
                example = example_class(viewer, args)
        finally:
            if deferred_capture:
                example_class.capture = original_capture
        if "solver" not in log:
            raise RuntimeError(f"{name}: the example did not construct SolverVBD, so there is nothing to replace")
    else:
        example = example_class(viewer, args)
    solver = log.pop("solver", None)
    model = example.model

    encoder = None
    if video:
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        command += ["-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p"]
        command += ["-crf", "23", "-movflags", "+faststart", str(out / f"{name}_{tag}.mp4")]
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)

    particle_traj, body_traj, convergence = [], [], []
    failed_at, error = None, None
    wall, timed = 0.0, 0
    captured = False
    frame = -1
    for frame in itertools.count() if frames is None else range(frames):
        if show and not viewer.is_running():
            break
        if neio:
            solver.convergence_slot = 0
        wp.synchronize()
        t0 = time.perf_counter()
        try:
            example.step()
        except Exception as exception:  # a run that stops is a result, not a crash of the recorder
            failed_at, error = frame, f"{type(exception).__name__}: {exception}"
            break
        wp.synchronize()
        if frame > 0:
            wall += time.perf_counter() - t0
            timed += 1
        if neio:
            if frame == 0 and deferred_capture:
                solver.convergence_slot = 0
                example.capture()
                captured = getattr(example, "graph", None) is not None
                steps_per_frame = int(solver.convergence_slot)
            elif frame == 0:
                steps_per_frame = int(solver.convergence_slot)
            convergence.append(solver.convergence_buffer[:steps_per_frame].cpu().numpy().copy())
        state = example.state_0
        if model.particle_count:
            particle_traj.append(state.particle_q.numpy().copy())
        if model.body_count:
            body_traj.append(state.body_q.numpy().copy())
        values = np.concatenate([a[-1].ravel() for a in (particle_traj, body_traj) if a])
        if not np.isfinite(values).all() or np.abs(values).max() > 1.0e3:
            failed_at = frame
            break
        if encoder is not None or show:
            example.render()
        if encoder is not None:
            encoder.stdin.write(viewer.get_frame().numpy().tobytes())
        if show:  # a window run has no end: keep only what the summary needs
            del particle_traj[:-1], body_traj[:-1], convergence[:-600]
    if encoder is not None:
        encoder.stdin.close()
        encoder.wait()
    if xvfb is not None:
        xvfb.terminate()

    substeps = int(getattr(example, "sim_substeps", 1))
    result = dict(
        example=name,
        arm=tag,
        solver=type(solver).__name__ if neio else type(getattr(example, "solver", None)).__name__,
        particles=int(model.particle_count),
        bodies=int(model.body_count),
        joints=int(model.joint_count),
        tets=int(model.tet_count),
        triangles=int(model.tri_count),
        frame_dt=float(getattr(example, "frame_dt", 1.0 / FPS)),
        substeps=substeps,
        frames=frame + 1 if frames is None else frames,
        failed_at_frame=failed_at,
        error=error,
        captured=captured if neio else getattr(example, "graph", None) is not None,
        ms_per_frame=1000.0 * wall / max(timed, 1),
        **log,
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
                result[f"{key}_gradient_end_median"] = float(np.median(end[keep]))
    if show:
        return result
    np.savez_compressed(
        out / f"{name}_{tag}.npz",
        particle_q=np.array(particle_traj, dtype=np.float32),
        body_q=np.array(body_traj, dtype=np.float32),
    )
    (out / f"{name}_{tag}.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv
    options = {a.split("=")[0]: a.split("=")[1] for a in argv if a.startswith("--") and "=" in a}
    show = "--show" in argv
    positional = [a for a in argv if not a.startswith("--")]
    print(
        json.dumps(
            run(
                positional[0],
                positional[1],
                None if show else positional[2],
                frames=int(options["--frames"]) if "--frames" in options else (None if show else 240),
                video="--no-video" not in argv,
                show=show,
                rigid=options.get("--rigid", RIGID_DEFAULT),
                contact_law=options.get("--contact-law", "cubic"),
                initialization=options.get("--initialization", "inertia-full"),
                group_by=options.get("--group-by", "world"),
                history=options.get("--history", "carry"),
                iterations=int(options["--iterations"]) if "--iterations" in options else None,
                extra=extra,
                tag=options.get("--tag"),
            ),
            indent=1,
        )
    )
