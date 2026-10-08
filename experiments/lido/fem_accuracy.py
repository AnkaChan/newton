# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Volumetric correctness scenarios through the `experiments.lido` solver, with per-step timing.

The four beam scenarios of the 2026-09-30 study (`experiments.learned_intrinsic_solver.fem_accuracy_scenarios`,
after the beam material tests of Newton PR #2901): the clamped 10 x 10 x 40 beam (2.5 cm cells, E 5e5 Pa, nu 0.3,
rho 1000 kg/m^3, damping 100 Pa s) under gravity along its axis (extension), stretched to twice its length,
twisted by a full turn, and compressed to half its length then released. 30 recorded frames per second, 10 solver
substeps per frame (dt = 1/300 s), the far face driven kinematically through the pinned-corner path of `Step`.
Scenario definitions, schedules and metrics are reproduced here so the old VBD references (same material, same
schedules, same metric code) stay comparable; the recorded `trajectory.npz` keeps the old layout.

    python -m experiments.lido.fem_accuracy --checkpoint generated/lido_v6_20261002/checkpoints/latest.pt \\
        --iterations 2 4 8 16 --out generated/fem_accuracy_v6_20261005 --device cuda:3

Fastest inference path by default: one CUDA-graph-captured query replayed K times per step and torch.compile of
the static-shape chains (`rollout.compile_inference`); `--no-capture` / `--no-compile` fall back to eager.
Timing per physical step (K queries, and the step including `advance`) is the median over the steady state,
the first `WARMUP_STEPS` substeps excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import hex as hx
from . import physics, rollout, scenes
from .batch import Batch
from .capture import CapturedQuery
from .fusion import Fusion
from .grid import Grid
from .rollout import compile_inference, load_network
from .step import Step
from .units import force_scale, material_from_si

CELL_COUNTS = (10, 10, 40)
CELL_SIZE = 0.025
BEAM_LENGTH = CELL_COUNTS[2] * CELL_SIZE
YOUNG_MODULUS = 5.0e5
POISSON_RATIO = 0.3
DENSITY = 1000.0
DAMPING = 100.0
GRAVITY_MAGNITUDE = 9.81
FPS = 30
SUBSTEPS = 10
TIME_STEP = 1.0 / (FPS * SUBSTEPS)
WARMUP_STEPS = 30
_TIME_TOLERANCE = 0.5 * TIME_STEP


@dataclass(frozen=True)
class Scenario:
    """One scenario: frame k is recorded at k / FPS s; the far face follows a rigid motion over `ramp_frames`
    frames, is held `hold_frames` frames (None: for ever) and is then released; `motion` "none" never drives."""

    name: str
    gravity: tuple
    frame_count: int
    ramp_frames: int
    hold_frames: int | None
    motion: str
    amplitude: float

    @property
    def release_frame(self) -> int | None:
        if self.motion == "none" or self.hold_frames is None:
            return None
        return self.ramp_frames + self.hold_frames

    def is_driven(self, t: float) -> bool:
        if self.motion == "none":
            return False
        if self.release_frame is None:
            return True
        return t <= self.release_frame / FPS + _TIME_TOLERANCE

    def ramp_fraction(self, t: float) -> float:
        return min(max(t, 0.0) / (self.ramp_frames / FPS), 1.0)

    def ramp_rate(self, t: float) -> float:
        return FPS / self.ramp_frames if t < self.ramp_frames / FPS else 0.0

    def prescribed_far_face(self, face_rest: np.ndarray, t: float):
        """(driven, positions [K,3] m, velocities [K,3] m/s) of the far-face corners at time t."""
        if not self.is_driven(t):
            return False, None, None
        fraction, rate = self.ramp_fraction(t), self.ramp_rate(t)
        if self.motion == "translation":
            offset = np.array([0.0, 0.0, self.amplitude * fraction])
            vel = np.broadcast_to(np.array([0.0, 0.0, self.amplitude * rate]), face_rest.shape).copy()
            return True, face_rest + offset, vel
        theta, omega = self.amplitude * fraction, self.amplitude * rate
        centroid = face_rest.mean(axis=0)
        c, s = math.cos(theta), math.sin(theta)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        radial = (face_rest - centroid) @ rotation.T
        vel = omega * np.stack([-radial[:, 1], radial[:, 0], np.zeros(len(radial))], axis=1)
        return True, centroid + radial, vel


SCENARIOS = {
    s.name: s
    for s in (
        Scenario("extension", (0.0, 0.0, GRAVITY_MAGNITUDE), 300, 0, None, "none", 0.0),
        Scenario("stretch", (0.0, 0.0, 0.0), 400, 200, None, "translation", BEAM_LENGTH),
        Scenario("twist", (0.0, 0.0, 0.0), 300, 200, None, "rotation", 2.0 * math.pi),
        Scenario("compression_release", (0.0, 0.0, 0.0), 400, 100, 50, "translation", -0.5 * BEAM_LENGTH),
    )
}


# ----------------------------------------------------------------------------------------------- metrics (numpy)


def _signs(cells_offsets: np.ndarray) -> np.ndarray:
    return 2.0 * np.asarray(cells_offsets, dtype=np.float64) - 1.0


def _shape_gradients(points: np.ndarray, signs: np.ndarray) -> np.ndarray:
    factors = 1.0 + points[:, None, :] * signs[None, :, :]
    out = np.empty((len(points), 8, 3))
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        out[:, :, axis] = signs[None, :, axis] * np.prod(factors[:, :, other], axis=-1) / 8.0
    return out


def _jacobians(positions: np.ndarray, cells: np.ndarray, points: np.ndarray, signs: np.ndarray) -> np.ndarray:
    corners = np.asarray(positions, dtype=np.float64)[cells]  # [C,8,3]
    return np.einsum("cai,paj->cpij", corners, _shape_gradients(points, signs))


def cell_volumes(positions, cells, signs) -> np.ndarray:
    """Exact trilinear hexahedron volumes [C] (2 x 2 x 2 Gauss); negative for inverted cells."""
    return np.linalg.det(_jacobians(positions, cells, signs / math.sqrt(3.0), signs)).sum(axis=1)


def centre_jacobian_ratios(positions, rest, cells, signs) -> np.ndarray:
    centre = np.zeros((1, 3))
    deformed = np.linalg.det(_jacobians(positions, cells, centre, signs))[:, 0]
    at_rest = np.linalg.det(_jacobians(rest, cells, centre, signs))[:, 0]
    return deformed / at_rest


def bulk_volume_ratio(positions, rest, cells, signs) -> float:
    return float(cell_volumes(positions, cells, signs).sum() / cell_volumes(rest, cells, signs).sum())


def tip_displacement(positions, rest, far) -> np.ndarray | float:
    positions = np.asarray(positions, dtype=np.float64)
    d = positions[..., far, 2].mean(axis=-1) - rest[far, 2].mean()
    return float(d) if d.ndim == 0 else d


def lateral_contraction(positions, rest, mid) -> float:
    section, rest_section = np.asarray(positions, dtype=np.float64)[mid, :2], rest[mid, :2]
    return float((section.max(0) - section.min(0)).mean() / (rest_section.max(0) - rest_section.min(0)).mean())


def analytic_extension_tip() -> float:
    return DENSITY * GRAVITY_MAGNITUDE * BEAM_LENGTH**2 / (2.0 * YOUNG_MODULUS)


def compute_metrics(scenario: Scenario, positions, rest, cells, far, mid, times, signs) -> dict:
    """The metrics of the 2026-09-30 study for one recorded trajectory [F+1,N,3] (frame 0 = rest)."""
    positions = np.asarray(positions, dtype=np.float64)
    recorded = len(positions) - 1
    final = positions[-1]

    def min_ratio(frame) -> float:
        return float(centre_jacobian_ratios(frame, rest, cells, signs).min())

    m = {
        "scenario": scenario.name,
        "frame_count": recorded,
        "completed": recorded >= scenario.frame_count,
        "final_time_seconds": float(times[-1]),
    }
    if scenario.name == "extension":
        series = tip_displacement(positions, rest, far)
        m.update(
            tip_displacement_final=float(series[-1]),
            tip_displacement_series=[float(v) for v in series],
            series_times=[float(v) for v in times],
            analytic_tip_displacement=analytic_extension_tip(),
            tip_last100_mean=float(np.mean(series[-100:])),
            tip_last100_peak_to_peak=float(np.ptp(series[-100:])),
            bulk_volume_ratio=bulk_volume_ratio(final, rest, cells, signs),
            min_centre_jacobian_ratio=min_ratio(final),
        )
    elif scenario.name == "stretch":
        m.update(
            bulk_volume_ratio=bulk_volume_ratio(final, rest, cells, signs),
            lateral_contraction=lateral_contraction(final, rest, mid),
            min_centre_jacobian_ratio=min_ratio(final),
        )
    elif scenario.name == "twist":
        peak = scenario.ramp_frames
        reached = recorded >= peak
        m.update(
            peak_frame=peak,
            bulk_volume_ratio_peak=bulk_volume_ratio(positions[peak], rest, cells, signs) if reached else None,
            min_centre_jacobian_ratio_peak=min_ratio(positions[peak]) if reached else None,
            bulk_volume_ratio_final=bulk_volume_ratio(final, rest, cells, signs),
            min_centre_jacobian_ratio_final=min_ratio(final),
        )
    elif scenario.name == "compression_release":
        last_driven = min(scenario.release_frame, recorded)
        m.update(
            release_frame=scenario.release_frame,
            min_centre_jacobian_ratio_compression=min(min_ratio(f) for f in positions[: last_driven + 1]),
            length_recovery_ratio=float(final[far, 2].mean() / rest[far, 2].mean()),
            bulk_volume_ratio_final=bulk_volume_ratio(final, rest, cells, signs),
        )
    return m


# ----------------------------------------------------------------------------------------------- the beam


def pin_mask(both_faces: bool) -> torch.Tensor:
    nx, ny, nz = CELL_COUNTS
    mask = torch.zeros(nx + 1, ny + 1, nz + 1, dtype=torch.bool)
    mask[:, :, 0] = True
    if both_faces:
        mask[:, :, nz] = True
    return mask


def build_beam(device, both_faces: bool, cfg) -> tuple[Grid, Batch]:
    """The 10 x 10 x 40 beam as a box grid with the clamp face pinned, and the far face too when `both_faces`
    (the "z_faces" pattern), so the fusion runs on the Kronecker solve: exact and bitwise reproducible, where the
    sparse direct solve of the voxel grid used until 2026-10-07 gave different bits on every call. The corner
    numbering is the lattice order either way (`pin_mask` is the same clamp as a lattice mask)."""
    grid = Grid.build(
        CELL_COUNTS,
        "z_faces" if both_faces else "zmin_face",
        device=device,
        neighbourhood=getattr(cfg, "context_window", "ring1"),
    )
    batch = Batch.build([grid], device)
    return grid, batch


CONTACT_CONDITIONING = {
    "kappa": 0.0,
    "beta": 0.0,
    "mu_f": 0.0,
}  # no partners exist; only the network's conditioning sees these
RUN_RECORD: dict = {"solver": "lido", "checkpoint": None, "checkpoint_epoch": None, "checkpoint_sha256": None}


def set_material(batch: Batch, grid: Grid, scenario: Scenario, cfg, device) -> None:
    batch.material = material_from_si(
        kappa=CONTACT_CONDITIONING["kappa"],
        beta=CONTACT_CONDITIONING["beta"],
        mu_f=CONTACT_CONDITIONING["mu_f"],
        E=YOUNG_MODULUS,
        nu=POISSON_RATIO,
        rho=DENSITY,
        eta=DAMPING,
        gravity=scenario.gravity,
        h=CELL_SIZE,
        dt=TIME_STEP,
        cell_count=grid.C,
        sample_count=grid.S,
        friction_epsilon=cfg.contact_friction_epsilon,
        floor_scale=cfg.energy_floor_scale,
        physical_floor=getattr(cfg, "physical_floor", True),
        device=device,
    )
    batch.scene = scenes.scene_from_spec({}, CELL_SIZE, device)
    batch.origin = torch.zeros(1, 3, dtype=torch.float32, device=device)


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_scenario(
    scenario: Scenario, net, cfg, iterations: int, device, out: Path, capture: bool, compile_net: bool
) -> dict:
    """Roll the scenario with K = `iterations` queries per substep; write trajectory.npz, metrics.json, run.json."""
    out.mkdir(parents=True, exist_ok=True)
    driven_scenario = scenario.motion != "none"
    grid, batch = build_beam(device, driven_scenario, cfg)
    set_material(batch, grid, scenario, cfg, device)
    rest_cells = grid.rest.clone()
    batch.X, batch.V = rest_cells.clone(), torch.zeros_like(rest_cells)
    batch.X_prev, batch.x = rest_cells.clone(), rest_cells.clone()
    rest_si = (rest_cells * CELL_SIZE).cpu().numpy().astype(np.float64)
    cells = grid.cells.cpu().numpy() if hasattr(grid, "cells") else batch.cells.cpu().numpy()
    signs = _signs(hx.CORNER_OFFSETS.cpu().numpy() if torch.is_tensor(hx.CORNER_OFFSETS) else hx.CORNER_OFFSETS)
    nz = CELL_COUNTS[2]
    far = np.nonzero(np.isclose(rest_cells[:, 2].cpu().numpy(), nz))[0]
    mid = np.nonzero(np.isclose(rest_cells[:, 2].cpu().numpy(), nz / 2))[0]
    clamp = np.nonzero(np.isclose(rest_cells[:, 2].cpu().numpy(), 0.0))[0]
    far_t = torch.as_tensor(far, device=device)
    face_rest = rest_si[far]

    capture = capture and device.type == "cuda"
    step = Step(net, Fusion(), pair_capacity=capture)
    if compile_net:
        compile_inference(net, step)
    sel = torch.ones(1, dtype=torch.bool, device=device)
    steps = scenario.frame_count * SUBSTEPS
    warmup = min(WARMUP_STEPS, steps // 3)
    frames = np.empty((scenario.frame_count + 1, grid.P, 3), dtype=np.float32)
    frames[0] = rest_si
    times = np.arange(scenario.frame_count + 1) / FPS
    step_seconds, query_seconds = [], []
    residual_before, residual_after = [], []  # free-corner force residual [N] at the inertial guess and after K queries
    f_scale = float(force_scale(batch.material))
    released_at = None
    non_finite_step = None
    t_total0 = time.perf_counter()

    def prescribed_tensors(t_next: float):
        driven, pos, vel = scenario.prescribed_far_face(face_rest, t_next)
        if not driven:
            return None, None
        X_p = batch.X.clone()
        V_p = torch.zeros_like(batch.V)
        X_p[far_t] = torch.as_tensor(pos / CELL_SIZE, dtype=X_p.dtype, device=device)
        V_p[far_t] = torch.as_tensor(vel * TIME_STEP / CELL_SIZE, dtype=V_p.dtype, device=device)
        return X_p, V_p

    captured = None
    with torch.no_grad():
        step.prepare(batch, sel)
        if capture:
            try:
                captured = CapturedQuery(step, batch)
            except Exception as e:
                warnings.warn(f"CUDA-graph capture failed ({e!r}); running eagerly", stacklevel=2)
                captured = None
        for s in range(steps):
            t_next = (s + 1) * TIME_STEP
            residual_before.append(float(physics.residual(batch.gX, batch)[0]) * f_scale)
            _sync(device)
            t0 = time.perf_counter()
            if captured is not None:
                captured.sync()
            for _ in range(iterations):
                if captured is not None:
                    captured.replay()
                else:
                    step.commit(batch, step.query(batch))
            _sync(device)
            t1 = time.perf_counter()
            if not bool(torch.isfinite(batch.E).all()):
                non_finite_step = s
                break
            residual_after.append(float(physics.residual(batch.gX, batch)[0]) * f_scale)
            _sync(device)
            t_adv = time.perf_counter()
            # release: the far face becomes free -> a grid with the clamp only, same corner numbering
            if (
                driven_scenario
                and released_at is None
                and not scenario.is_driven(t_next)
                and scenario.release_frame is not None
            ):
                X, V, X_prev = batch.x.clone(), batch.V.clone(), batch.X.clone()
                grid, batch2 = build_beam(device, False, cfg)
                set_material(batch2, grid, scenario, cfg, device)
                batch2.X, batch2.X_prev, batch2.V, batch2.x = X.clone(), X_prev, V.clone(), X.clone()
                batch2.V[far_t] = 0.0
                batch = batch2
                step = Step(net, Fusion(), pair_capacity=capture)
                step.prepare(batch, sel)
                captured = CapturedQuery(step, batch) if capture else None
                released_at = s + 1
            else:
                X_p, V_p = prescribed_tensors(t_next + TIME_STEP) if driven_scenario else (None, None)
                step.advance(batch, sel, None, prescribed=X_p, prescribed_velocity=V_p)
            _sync(device)
            t2 = time.perf_counter()
            if s >= warmup:
                query_seconds.append(t1 - t0)
                step_seconds.append((t1 - t0) + (t2 - t_adv))
            if (s + 1) % SUBSTEPS == 0:
                frames[(s + 1) // SUBSTEPS] = (batch.X * CELL_SIZE).cpu().numpy()
    total_seconds = time.perf_counter() - t_total0
    recorded = steps // SUBSTEPS if non_finite_step is None else non_finite_step // SUBSTEPS
    frames = frames[: recorded + 1]
    times = times[: recorded + 1]
    metrics = compute_metrics(scenario, frames, rest_si, cells, far, mid, times, signs)
    timing = {
        "iterations_per_substep": iterations,
        "time_step_seconds": TIME_STEP,
        "substeps_timed": len(step_seconds),
        "query_block_ms_median": 1000 * float(np.median(query_seconds)) if query_seconds else None,
        "query_block_ms_mean": 1000 * float(np.mean(query_seconds)) if query_seconds else None,
        "step_ms_median": 1000 * float(np.median(step_seconds)) if step_seconds else None,
        "step_ms_mean": 1000 * float(np.mean(step_seconds)) if step_seconds else None,
        "per_query_ms_median": 1000 * float(np.median(query_seconds)) / iterations if query_seconds else None,
        "total_seconds": total_seconds,
        "capture": captured is not None,
        "compile": compile_net,
        "warmup_steps_excluded": warmup,
    }
    metrics.update(
        solver="lido",
        failure=None if non_finite_step is None else f"non-finite energy at substep {non_finite_step}",
        timing=timing,
    )
    np.savez(
        out / "trajectory.npz",
        positions=frames,
        times=times,
        rest_positions=rest_si,
        fixed_indices=clamp.astype(np.int64),
        cell_corner_indices=cells.astype(np.int64),
    )
    res_b, res_a = np.asarray(residual_before), np.asarray(residual_after)
    np.savez(
        out / "residuals.npz",
        substep_times=TIME_STEP * (1 + np.arange(len(res_a))),
        residual_before_n=res_b[: len(res_a)],
        residual_after_n=res_a,
    )
    metrics["residual_after_n"] = {
        "median": float(np.median(res_a)) if len(res_a) else None,
        "mean": float(np.mean(res_a)) if len(res_a) else None,
        "max": float(res_a.max()) if len(res_a) else None,
        "final": float(res_a[-1]) if len(res_a) else None,
    }
    metrics["residual_before_n_median"] = float(np.median(res_b)) if len(res_b) else None
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    (out / "run.json").write_text(
        json.dumps(
            {
                **RUN_RECORD,
                "iterations_per_substep": iterations,
                "wall_seconds": total_seconds,
                "scenario": {
                    **asdict(scenario),
                    "fps": FPS,
                    "substeps": SUBSTEPS,
                    "release_frame": scenario.release_frame,
                },
                "material": {"E": YOUNG_MODULUS, "nu": POISSON_RATIO, "rho": DENSITY, "eta": DAMPING, "h": CELL_SIZE},
                "released_at_substep": released_at,
                "timing": timing,
            },
            indent=1,
        )
        + "\n"
    )

    def ms(v) -> str:
        return f"{v:.2f} ms" if isinstance(v, (int, float)) else "n/a"

    print(
        f"{scenario.name} K={iterations}: {recorded}/{scenario.frame_count} frames, step {ms(timing['step_ms_median'])} "
        f"(queries {ms(timing['query_block_ms_median'])}, {ms(timing['per_query_ms_median'])}/query), total {total_seconds:.0f} s"
        + (f", FAILURE {metrics['failure']}" if metrics["failure"] else ""),
        flush=True,
    )
    return metrics


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--iterations", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-capture", action="store_true")
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="bitwise reproducible runs (2026-10-07): physics.DETERMINISTIC (object sums as float64 cumulative sums, "
        "the corner gradient gathered in a fixed order) and torch.compile mode 'default' instead of max-autotune; "
        "about 1.40 instead of 1.11 ms per query on the beam",
    )
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--frames", type=int, default=0, help="override the frame count (smoke tests)")
    p.add_argument("--solver-label", default="lido", help="solver name written to run.json (e.g. 'lido v5')")
    p.add_argument(
        "--kappa",
        type=float,
        default=0.0,
        help="contact stiffness ratio fed to the network conditioning (no partners exist)",
    )
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--mu-f", type=float, default=0.0)
    args = p.parse_args(argv)
    device = torch.device(args.device)
    if args.deterministic:
        physics.DETERMINISTIC = True
        rollout.COMPILE_MODE = "default"  # max-autotune picks kernels per process and so differs between runs
    net, cfg = load_network(args.checkpoint, device=device)
    CONTACT_CONDITIONING.update(kappa=args.kappa, beta=args.beta, mu_f=args.mu_f)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    RUN_RECORD.update(
        checkpoint=str(args.checkpoint),
        checkpoint_epoch=ck.get("epoch"),
        checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        solver=args.solver_label,
        step_cap=float(net.step_cap),
        deterministic=bool(args.deterministic),
        compile_mode=None if args.no_compile else rollout.COMPILE_MODE,
    )
    del ck
    out = Path(args.out)
    summary = {
        "checkpoint": args.checkpoint,
        "step_cap": float(net.step_cap),
        "deterministic": bool(args.deterministic),
        "compile_mode": None if args.no_compile else rollout.COMPILE_MODE,
        "runs": [],
    }
    for K in args.iterations:
        for name in args.scenarios:
            sc = SCENARIOS[name]
            if args.frames:
                sc = Scenario(
                    sc.name,
                    sc.gravity,
                    args.frames,
                    min(sc.ramp_frames, args.frames) if sc.ramp_frames else 0,
                    sc.hold_frames,
                    sc.motion,
                    sc.amplitude,
                )
            m = run_scenario(
                sc, net, cfg, K, device, out / f"lido_K{K}" / name, not args.no_capture, not args.no_compile
            )
            summary["runs"].append({k: v for k, v in m.items() if k not in ("tip_displacement_series", "series_times")})
            (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
