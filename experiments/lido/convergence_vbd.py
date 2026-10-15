# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Newton's VBD solver on the tetrahedral LIDO beam: positions after k iterations of ONE step, with wall time.

One solver of the convergence study (error against iterations and wall-clock time). The beam is the tetrahedral
version of the LIDO beam built as in the 2026-09-30 harness
(`experiments.learned_intrinsic_solver.fem_accuracy_vbd.run_scenario`): `ModelBuilder.add_soft_grid` with five
tetrahedra per hex cell, tetrahedral rest-volume mass lumping (rho V / 4 per vertex), zero mass and inverse mass
on the pinned particles, and `SolverVBD(particle_enable_self_contact=False, particle_enable_tile_solve=True)`.
The particles of that grid coincide with the hex corners; `_ordering_map` carries the hex-corner (lattice,
z-fastest) order of the LIDO state into Newton's x-fastest particle order and back.
"""

from __future__ import annotations

import time

import numpy as np

from experiments.learned_intrinsic_solver.vbd_samples import _ordering_map, _tet_determinants

__all__ = ["lattice_rest_positions", "vbd_step_positions"]

_PINNED_DRIFT_RELATIVE_TOLERANCE = 1e-6
"""Largest accepted motion of a pinned particle, relative to max(1 m, the largest |coordinate|); float32 round-off is ~6e-8."""

_REST_MATCH_TOLERANCE = 1e-6
"""Absolute tolerance [m] when checking that the soft-grid particles coincide with the hex corners."""


def lattice_rest_positions(cell_counts, cell_size: float) -> np.ndarray:
    """Return the rest corner positions [N, 3] (float64, m) of the beam in hex-corner order (x slowest, z fastest)."""
    corner_counts = tuple(int(count) + 1 for count in cell_counts)
    corners = np.indices(corner_counts, dtype=np.int64).reshape(3, -1).T
    return corners.astype(np.float64) * float(cell_size)


def _add_beam(builder, fixed: np.ndarray, cell_counts, cell_size: float, E: float, nu: float, rho: float, eta: float):
    """Add the tetrahedral beam to an empty builder as `vbd_samples.add_beam` does, with the given material.

    Lame parameters follow `fem_accuracy_scenarios` (mu = E / (2 (1 + nu)), lambda = E nu / ((1 + nu) (1 - 2 nu))),
    the soft-grid damping is `eta`, the vertex masses are the tetrahedral rest-volume lumping rho V / 4 and the
    `fixed` particles (Newton order) get zero mass, which Newton's solvers treat as kinematic.
    """
    import warp as wp  # local import: keep CPU imports of this module free of device initialization

    if builder.particle_count != 0:
        raise ValueError("_add_beam expects an empty builder")
    if not 0.0 <= nu < 0.5:
        raise ValueError("nu must lie in [0, 0.5)")
    builder.add_soft_grid(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=cell_counts[0],
        dim_y=cell_counts[1],
        dim_z=cell_counts[2],
        cell_x=cell_size,
        cell_y=cell_size,
        cell_z=cell_size,
        density=rho,
        k_mu=E / (2.0 * (1.0 + nu)),
        k_lambda=E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
        k_damp=eta,
        add_surface_mesh_edges=False,
    )
    canonical = np.asarray(builder.particle_q, dtype=np.float64)
    tets = np.asarray(builder.tet_indices, dtype=np.int64)
    rest_determinants = _tet_determinants(canonical, tets)
    if not np.all(rest_determinants > 0):
        raise RuntimeError("canonical tetrahedra have invalid orientations")
    mass = np.zeros(len(canonical))
    for corner in range(4):
        np.add.at(mass, tets[:, corner], rho * rest_determinants / 24.0)
    mass[fixed] = 0.0
    builder.particle_mass = mass.tolist()


def _iteration_seconds(seconds: dict, reference_iterations: int, reference_seconds: float) -> float:
    """Slope of wall time over iterations through the two largest k (the reference stands in when only one k ran)."""
    points = sorted(seconds.items())
    if len(points) >= 2:
        (k_low, s_low), (k_high, s_high) = points[-2], points[-1]
    elif reference_iterations != points[0][0]:
        (k_low, s_low), (k_high, s_high) = points[0], (reference_iterations, reference_seconds)
    else:
        return points[0][1] / points[0][0]
    return (s_high - s_low) / (k_high - k_low)


def vbd_step_positions(
    state: dict, iterations: list[int], device: str = "cuda:0", reference_iterations: int = 2000
) -> dict:
    """Run ONE physical step of Newton's VBD on the tetrahedral LIDO beam and return the positions after k iterations.

    The solver is built once. For every k in `iterations`, and once more for `reference_iterations`, the start
    state is copied into fresh solver states, `solver.iterations` is set to k and `step(state_in, state_out,
    control, None, dt)` is called once. The device is synchronised before and after the call, and only the call
    is timed. One untimed warm-up step (kernel compilation and module load) runs first. Duplicate k are run once.

    Args:
        state: Start state in SI units and hex-corner order (x slowest, z fastest): `X` [N, 3] float64 positions,
            `V` [N, 3] velocities, `pinned` [N] bool (these particles get zero mass and inverse mass in the model
            and keep their start positions), `gravity` [3], `dt`, `E`, `nu`, `rho`, `eta` (Young's modulus,
            Poisson ratio, density, damping), `cell_counts` (10, 10, 40) and `cell_size` 0.025.
        iterations: VBD iteration counts k, each at least 1.
        device: Warp device for the model and solver.
        reference_iterations: Iteration count of the reference solution.

    Returns:
        `{"positions": {k: [N, 3] float64 hex-corner order}, "seconds": {k: float}, "reference": [N, 3] positions
        after `reference_iterations`, "reference_seconds": float, "iteration_seconds": float}` where
        `iteration_seconds` is the wall-time slope through the two largest k (the reference stands in when only
        one k ran).

    Raises:
        ValueError: If the state arrays do not match `cell_counts`, or an iteration count or `dt` is not positive.
        RuntimeError: If the soft-grid particles do not coincide with the hex corners, a step returns nonfinite
            positions, or a pinned particle moves.
    """
    import warp as wp  # local import: keep CPU imports of this module free of device initialization

    import newton  # local import, see above
    import newton.solvers  # local import, see above

    cell_counts = tuple(int(count) for count in state["cell_counts"])
    cell_size = float(state["cell_size"])
    X = np.asarray(state["X"], dtype=np.float64)
    V = np.asarray(state["V"], dtype=np.float64)
    pinned = np.asarray(state["pinned"], dtype=bool)
    gravity = tuple(float(component) for component in np.asarray(state["gravity"], dtype=np.float64).reshape(3))
    dt = float(state["dt"])
    rest = lattice_rest_positions(cell_counts, cell_size)
    particle_count = len(rest)
    if X.shape != (particle_count, 3) or V.shape != (particle_count, 3) or pinned.shape != (particle_count,):
        raise ValueError(f"X, V and pinned must have {particle_count} entries for cell_counts {cell_counts}")
    counts = [int(k) for k in iterations]
    reference_iterations = int(reference_iterations)
    if not counts or min(counts) < 1 or reference_iterations < 1:
        raise ValueError("iterations and reference_iterations must be positive")
    if not dt > 0.0:
        raise ValueError("dt must be positive")

    mapping = _ordering_map(cell_counts)  # hex-corner index -> Newton particle index
    fixed = np.zeros(particle_count, dtype=bool)
    fixed[mapping] = pinned

    builder = newton.ModelBuilder(gravity=gravity)
    _add_beam(
        builder,
        fixed,
        cell_counts,
        cell_size,
        float(state["E"]),
        float(state["nu"]),
        float(state["rho"]),
        float(state["eta"]),
    )
    canonical = np.asarray(builder.particle_q, dtype=np.float64)
    if not np.allclose(canonical[mapping], rest, rtol=0.0, atol=_REST_MATCH_TOLERANCE):
        raise RuntimeError("add_soft_grid particles do not coincide with the hex corners")
    builder.color()
    model = builder.finalize(device=device)
    # Zero both mass arrays the VBD kernels read (forward step: particle_inv_mass; solve kernels: particle_mass).
    mass = model.particle_mass.numpy()
    inv_mass = model.particle_inv_mass.numpy()
    mass[fixed] = 0.0
    inv_mass[fixed] = 0.0
    model.particle_mass.assign(mass)
    model.particle_inv_mass.assign(inv_mass)

    solver = newton.solvers.SolverVBD(
        model,
        iterations=counts[0],
        particle_enable_self_contact=False,
        particle_enable_tile_solve=True,
    )
    state_in, state_out = model.state(), model.state()
    control = model.control()
    start_q = np.empty((particle_count, 3), dtype=np.float32)
    start_qd = np.empty((particle_count, 3), dtype=np.float32)
    start_q[mapping] = X
    start_qd[mapping] = V
    drift_tolerance = _PINNED_DRIFT_RELATIVE_TOLERANCE * max(1.0, float(np.abs(X).max()))

    def run(k: int) -> tuple[np.ndarray, float]:
        for solver_state in (state_in, state_out):
            solver_state.particle_q.assign(start_q)
            solver_state.particle_qd.assign(start_qd)
        state_in.clear_forces()
        solver.iterations = k
        wp.synchronize_device(device)
        start = time.perf_counter()
        solver.step(state_in, state_out, control, None, dt)
        wp.synchronize_device(device)
        seconds = time.perf_counter() - start
        positions = state_out.particle_q.numpy().astype(np.float64)[mapping]
        if not np.isfinite(positions).all():
            raise RuntimeError(f"nonfinite positions after {k} VBD iterations")
        if pinned.any():
            drift = float(np.abs(positions[pinned] - X[pinned]).max())
            if drift > drift_tolerance:
                raise RuntimeError(f"a pinned particle moved by {drift:.3e} m after {k} VBD iterations")
            positions[pinned] = X[pinned]
        return positions, seconds

    run(counts[0])  # warm-up: kernel compilation and module load, not timed
    positions, seconds = {}, {}
    for k in dict.fromkeys(counts):
        positions[k], seconds[k] = run(k)
    reference, reference_seconds = run(reference_iterations)
    return {
        "positions": positions,
        "seconds": seconds,
        "reference": reference,
        "reference_seconds": reference_seconds,
        "iteration_seconds": _iteration_seconds(seconds, reference_iterations, reference_seconds),
    }
