# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Newton's VBD solver on tetrahedral LIDO bodies: positions after k iterations of ONE step, with wall time.

One solver of the convergence study (error against iterations and wall-clock time). Two bodies:

* `vbd_step_positions`: the box beam, the tetrahedral version of the LIDO beam built as in the 2026-09-30 harness
  (`experiments.learned_intrinsic_solver.fem_accuracy_vbd.run_scenario`): `ModelBuilder.add_soft_grid` with five
  tetrahedra per hex cell. The particles of that grid coincide with the hex corners; `_ordering_map` carries the
  hex-corner (lattice, z-fastest) order of the LIDO state into Newton's x-fastest particle order and back.
* `vbd_voxel_step_positions`: an arbitrary voxel body given by its hex cells (corner indices in the LIDO corner
  order of `hex.CORNER_OFFSETS`). One particle per corner is added in the input order, and every cell gets the five
  tetrahedra of `add_soft_grid`, alternating with the parity of the cell's lattice index so that adjacent cells
  share conforming faces.

Both use tetrahedral rest-volume mass lumping (rho V / 4 per vertex), zero mass and inverse mass on the pinned
particles, and `SolverVBD(particle_enable_self_contact=False, particle_enable_tile_solve=True)`.
"""

from __future__ import annotations

import functools
import time

import numpy as np

from experiments.learned_intrinsic_solver.vbd_samples import _ordering_map, _tet_determinants

__all__ = ["lattice_rest_positions", "vbd_step_positions", "vbd_voxel_step_positions", "voxel_tetrahedra"]

_PINNED_DRIFT_RELATIVE_TOLERANCE = 1e-6
"""Largest accepted motion of a pinned particle, relative to max(1 m, the largest |coordinate|); float32 round-off is ~6e-8."""

_REST_MATCH_TOLERANCE = 1e-6
"""Absolute tolerance [m] when checking that the builder's particles coincide with the hex corners."""

_LATTICE_TOLERANCE = 1e-3
"""Largest accepted distance, in cells, of a rest cell corner from the lattice when the cell indices are derived."""

_SOFT_GRID_CORNERS = (0, 4, 5, 1, 2, 6, 7, 3)
"""`add_soft_grid`'s cell vertices v0..v7 ((x, y, z), (x+1, y, z), (x+1, y, z+1), (x, y, z+1), then the same four at
y+1) as LIDO local corners, whose order is `hex.CORNER_OFFSETS`: (0,0,0), (0,0,1), (0,1,0), ..., (1,1,1), z fastest."""

_SOFT_GRID_TETS = (
    # even i + j + k: the `else` branch of `add_soft_grid`
    ((1, 2, 5, 0), (3, 0, 7, 2), (4, 7, 0, 5), (6, 5, 2, 7), (5, 2, 7, 0)),
    # odd i + j + k: the `(x & 1) ^ (y & 1) ^ (z & 1)` branch
    ((0, 1, 4, 3), (2, 3, 6, 1), (5, 4, 1, 6), (7, 6, 3, 4), (4, 1, 6, 3)),
)
"""The five tetrahedra of a cell in `add_soft_grid`'s vertex labels v0..v7, by the parity of the cell index i + j + k."""

_LOCAL_TETS = np.array(
    [[[_SOFT_GRID_CORNERS[vertex] for vertex in tet] for tet in table] for table in _SOFT_GRID_TETS], dtype=np.int64
)
"""[2, 5, 4]: `_SOFT_GRID_TETS` as LIDO local corner ids, indexed by the cell parity (0 even, 1 odd)."""


def lattice_rest_positions(cell_counts, cell_size: float) -> np.ndarray:
    """Return the rest corner positions [N, 3] (float64, m) of the beam in hex-corner order (x slowest, z fastest)."""
    corner_counts = tuple(int(count) + 1 for count in cell_counts)
    corners = np.indices(corner_counts, dtype=np.int64).reshape(3, -1).T
    return corners.astype(np.float64) * float(cell_size)


def voxel_tetrahedra(cells: np.ndarray, cell_ijk: np.ndarray) -> np.ndarray:
    """Return the five tetrahedra per hex cell [5 C, 4] with `add_soft_grid`'s split, in the cells' corner indices.

    Args:
        cells: [C, 8] corner indices of the hex cells in the LIDO corner order (`hex.CORNER_OFFSETS`).
        cell_ijk: [C, 3] integer lattice index of every cell; the split alternates with the parity of i + j + k, as
            `add_soft_grid` does, so adjacent cells share conforming faces.

    The tetrahedra of cell c are rows 5 c .. 5 c + 4, in `add_soft_grid`'s order and vertex order (positively
    oriented on a right-handed lattice).
    """
    cells = np.asarray(cells, dtype=np.int64)
    cell_ijk = np.asarray(cell_ijk, dtype=np.int64)
    if cells.ndim != 2 or cells.shape[1] != 8 or cell_ijk.shape != (len(cells), 3):
        raise ValueError("cells must be [C, 8] and cell_ijk [C, 3]")
    parity = cell_ijk.sum(axis=1) & 1
    local = _LOCAL_TETS[parity]  # [C, 5, 4]
    return cells[np.arange(len(cells))[:, None, None], local].reshape(-1, 4)


def _cell_lattice_indices(rest: np.ndarray, cells: np.ndarray, cell_size: float) -> np.ndarray:
    """Lattice index (i, j, k) [C, 3] of every cell: its corner 0 relative to the smallest rest corner, in cells."""
    scaled = (rest[cells[:, 0]] - rest.min(axis=0)) / cell_size
    rounded = np.rint(scaled)
    if not np.allclose(scaled, rounded, rtol=0.0, atol=_LATTICE_TOLERANCE):
        raise ValueError("the rest cell corners do not lie on a lattice of cell_size; pass cell_ijk")
    return rounded.astype(np.int64)


def _add_beam(builder, fixed: np.ndarray, cell_counts, cell_size: float, E: float, nu: float, rho: float, eta: float):
    """Add the tetrahedral beam to an empty builder as `vbd_samples.add_beam` does, with the given material.

    Lame parameters follow `fem_accuracy_scenarios` (mu = E / (2 (1 + nu)), lambda = E nu / ((1 + nu) (1 - 2 nu))),
    the soft-grid damping is `eta`, the vertex masses are the tetrahedral rest-volume lumping rho V / 4 and the
    `fixed` particles (Newton order) get zero mass, which Newton's solvers treat as kinematic.
    """
    import warp as wp  # local import: keep CPU imports of this module free of device initialization

    if builder.particle_count != 0:
        raise ValueError("_add_beam expects an empty builder")
    k_mu, k_lambda = _lame_parameters(E, nu)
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
        k_mu=k_mu,
        k_lambda=k_lambda,
        k_damp=eta,
        add_surface_mesh_edges=False,
    )
    canonical = np.asarray(builder.particle_q, dtype=np.float64)
    tets = np.asarray(builder.tet_indices, dtype=np.int64)
    rest_determinants = _tet_determinants(canonical, tets)
    if not np.all(rest_determinants > 0):
        raise RuntimeError("canonical tetrahedra have invalid orientations")
    builder.particle_mass = _lumped_masses(len(canonical), tets, rest_determinants, rho, fixed).tolist()


def _add_voxel_body(
    builder, rest: np.ndarray, tets: np.ndarray, pinned: np.ndarray, E: float, nu: float, rho: float, eta: float
):
    """Add one particle per row of `rest` (input order) and the tetrahedra `tets` to an empty builder.

    Material, mass lumping and the kinematic (zero-mass) `pinned` particles as in `_add_beam`.

    Raises:
        ValueError: If a rest tetrahedron is not positively oriented, or an unpinned particle belongs to no tetrahedron.
        RuntimeError: If the builder rejected a tetrahedron.
    """
    if builder.particle_count != 0:
        raise ValueError("_add_voxel_body expects an empty builder")
    rest_determinants = _tet_determinants(rest, tets)
    if not np.all(rest_determinants > 0.0):
        raise ValueError("every rest tetrahedron must have positive volume")
    mass = _lumped_masses(len(rest), tets, rest_determinants, rho, pinned)
    if np.any((mass <= 0.0) & ~pinned):
        raise ValueError("every unpinned particle must be a corner of a cell")
    k_mu, k_lambda = _lame_parameters(E, nu)
    builder.add_particles(pos=rest.tolist(), vel=np.zeros_like(rest).tolist(), mass=mass.tolist())
    for i, j, k, l in tets.tolist():
        builder.add_tetrahedron(i, j, k, l, k_mu, k_lambda, eta)
    if len(builder.tet_indices) != len(tets):
        raise RuntimeError("the builder rejected tetrahedra of the voxel body")


def _lame_parameters(E: float, nu: float) -> tuple[float, float]:
    """(mu, lambda) of `fem_accuracy_scenarios` from Young's modulus and the Poisson ratio."""
    if not 0.0 <= nu < 0.5:
        raise ValueError("nu must lie in [0, 0.5)")
    return E / (2.0 * (1.0 + nu)), E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))


def _lumped_masses(
    particle_count: int, tets: np.ndarray, rest_determinants: np.ndarray, rho: float, fixed: np.ndarray
) -> np.ndarray:
    """Tetrahedral rest-volume lumping rho V / 4 per vertex (V = det / 6), zero on the `fixed` particles."""
    mass = np.zeros(particle_count)
    for corner in range(4):
        np.add.at(mass, tets[:, corner], rho * rest_determinants / 24.0)
    mass[fixed] = 0.0
    return mass


def _iteration_counts(iterations, reference_iterations, dt: float) -> tuple[list[int], int]:
    """Validate and return the integer iteration counts and the reference count."""
    counts = [int(k) for k in iterations]
    reference_iterations = int(reference_iterations)
    if not counts or min(counts) < 1 or reference_iterations < 1:
        raise ValueError("iterations and reference_iterations must be positive")
    if not dt > 0.0:
        raise ValueError("dt must be positive")
    return counts, reference_iterations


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


def _finalize_with_kinematic(builder, device: str, fixed: np.ndarray):
    """Colour and finalize the builder; zero both mass arrays of the `fixed` particles (Newton order).

    The VBD forward step reads `particle_inv_mass` and the solve kernels read `particle_mass`, so both are zeroed.
    """
    builder.color()
    model = builder.finalize(device=device)
    mass = model.particle_mass.numpy()
    inv_mass = model.particle_inv_mass.numpy()
    mass[fixed] = 0.0
    inv_mass[fixed] = 0.0
    model.particle_mass.assign(mass)
    model.particle_inv_mass.assign(inv_mass)
    return model


@functools.lru_cache(maxsize=1)
def _tet_forces_kernel():
    """The Warp kernel summing Newton's own per-vertex tetrahedral forces (stable Neo-Hookean + damping) at given
    positions, built on first use (the newton import stays out of the module import)."""
    import warp as wp

    from newton._src.solvers.vbd.particle_vbd_kernels import evaluate_volumetric_neo_hookean_force_and_hessian

    @wp.kernel
    def tet_forces(
        pos_prev: wp.array[wp.vec3],
        pos: wp.array[wp.vec3],
        tet_indices: wp.array2d[wp.int32],
        tet_poses: wp.array[wp.mat33],
        tet_materials: wp.array2d[float],
        dt: float,
        forces: wp.array[wp.vec3],
    ):
        tet = wp.tid()
        for v in range(4):
            f, _h = evaluate_volumetric_neo_hookean_force_and_hessian(
                tet,
                v,
                pos_prev,
                pos,
                tet_indices,
                tet_poses[tet],
                tet_materials[tet, 0],
                tet_materials[tet, 1],
                tet_materials[tet, 2],
                dt,
            )
            wp.atomic_add(forces, tet_indices[tet, v], f)

    return tet_forces


def tet_residual(model, device: str, dt: float, start_q: np.ndarray, start_qd: np.ndarray):
    """VBD's own residual for the step from (`start_q`, `start_qd`) (Newton particle order, SI units).

    Returns `(norm, inertia)`: `norm(pos)` is the L2 norm over the free particles of r_i = m_i (y_i - x_i) / dt^2 +
    (sum of the tetrahedral forces on i at `pos`, Newton's `evaluate_volumetric_neo_hookean_force_and_hessian`
    with pos_prev = `start_q`: stable Neo-Hookean + damping), y_i = q_i + dt (v_i + dt g) the inertial target
    (`inertia` [N, 3]; pinned particles keep q_i). r is the negative gradient of the tetrahedral incremental
    potential that VBD minimises (one VBD vertex update is h_i^-1 r_i), so |r(x_k)| / |r(y)| measures VBD's
    convergence on its own discretisation (Anka, 2026-10-15). Pinned particles (inverse mass 0) contribute 0.
    `pos` is a Warp vec3 array or an [N, 3] array."""
    import warp as wp

    kernel = _tet_forces_kernel()
    mass = model.particle_mass.numpy().astype(np.float64)
    free = model.particle_inv_mass.numpy() > 0.0
    gravity = model.gravity.numpy()[0] if hasattr(model.gravity, "numpy") else model.gravity
    gravity = np.asarray(gravity, dtype=np.float64).reshape(3)
    q = np.asarray(start_q, dtype=np.float64)
    inertia = np.where(free[:, None], q + dt * (np.asarray(start_qd, dtype=np.float64) + dt * gravity), q)
    pos_prev = wp.array(q.astype(np.float32), dtype=wp.vec3, device=device)
    forces = wp.zeros(len(q), dtype=wp.vec3, device=device)
    tet_count = model.tet_indices.shape[0]

    def norm(pos) -> float:
        pos_wp = (
            pos
            if isinstance(pos, wp.array)
            else wp.array(np.asarray(pos, dtype=np.float32), dtype=wp.vec3, device=device)
        )
        forces.zero_()
        wp.launch(
            kernel,
            dim=tet_count,
            inputs=[pos_prev, pos_wp, model.tet_indices, model.tet_poses, model.tet_materials, float(dt), forces],
            device=device,
        )
        x = pos_wp.numpy().astype(np.float64)
        total = mass[:, None] * (inertia - x) / dt**2 + forces.numpy().astype(np.float64)
        total[~free] = 0.0
        return float(np.sqrt((total * total).sum()))

    return norm, inertia


def _timed_steps(
    model,
    device: str,
    dt: float,
    counts: list[int],
    reference_iterations: int,
    X: np.ndarray,
    V: np.ndarray,
    pinned: np.ndarray,
    mapping: np.ndarray,
) -> dict:
    """The timing protocol of both bodies: one solver, one timed step per k, the reference last.

    For every k in `counts`, and once more for `reference_iterations`, the start state (`X`, `V` in input order;
    `mapping` [N] is the Newton particle index of every input row) is copied into fresh solver states,
    `solver.iterations` is set to k and `step(state_in, state_out, control, None, dt)` is called once. The device
    is synchronised before and after the call, and only the call is timed. One untimed warm-up step (kernel
    compilation and module load) runs first. Duplicate k are run once. Positions come back in input order.

    Raises:
        RuntimeError: If a step returns nonfinite positions, or a pinned particle moves.
    """
    import warp as wp  # local import: keep CPU imports of this module free of device initialization

    import newton.solvers  # local import, see above

    solver = newton.solvers.SolverVBD(
        model,
        iterations=counts[0],
        particle_enable_self_contact=False,
        particle_enable_tile_solve=True,
    )
    state_in, state_out = model.state(), model.state()
    control = model.control()
    particle_count = len(X)
    start_q = np.empty((particle_count, 3), dtype=np.float32)
    start_qd = np.empty((particle_count, 3), dtype=np.float32)
    start_q[mapping] = X
    start_qd[mapping] = V
    drift_tolerance = _PINNED_DRIFT_RELATIVE_TOLERANCE * max(1.0, float(np.abs(X).max()))

    residual, inertia = tet_residual(model, device, dt, start_q, start_qd)

    def run(k: int) -> tuple[np.ndarray, float, float]:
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
        own_force = residual(state_out.particle_q)  # VBD's own residual norm, not timed
        positions = state_out.particle_q.numpy().astype(np.float64)[mapping]
        if not np.isfinite(positions).all():
            raise RuntimeError(f"nonfinite positions after {k} VBD iterations")
        if pinned.any():
            drift = float(np.abs(positions[pinned] - X[pinned]).max())
            if drift > drift_tolerance:
                raise RuntimeError(f"a pinned particle moved by {drift:.3e} m after {k} VBD iterations")
            positions[pinned] = X[pinned]
        return positions, seconds, own_force

    run(counts[0])  # warm-up: kernel compilation and module load, not timed
    positions, seconds, own_force = {}, {}, {}
    for k in dict.fromkeys(counts):
        positions[k], seconds[k], own_force[k] = run(k)
    reference, reference_seconds, own_reference = run(reference_iterations)
    return {
        "positions": positions,
        "seconds": seconds,
        "reference": reference,
        "reference_seconds": reference_seconds,
        "iteration_seconds": _iteration_seconds(seconds, reference_iterations, reference_seconds),
        "own_force": own_force,
        "own_force_start": residual(inertia),
        "own_force_reference": own_reference,
    }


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
        after `reference_iterations`, "reference_seconds": float, "iteration_seconds": float, "own_force":
        {k: float}, "own_force_start": float, "own_force_reference": float}` where `iteration_seconds` is the
        wall-time slope through the two largest k (the reference stands in when only one k ran) and the
        `own_force` entries are VBD's own residual norms (`tet_residual`) after k iterations, at the inertial
        start and at the reference.

    Raises:
        ValueError: If the state arrays do not match `cell_counts`, or an iteration count or `dt` is not positive.
        RuntimeError: If the soft-grid particles do not coincide with the hex corners, a step returns nonfinite
            positions, or a pinned particle moves.
    """
    import newton  # local import: keep CPU imports of this module free of device initialization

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
    counts, reference_iterations = _iteration_counts(iterations, reference_iterations, dt)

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
    model = _finalize_with_kinematic(builder, device, fixed)
    return _timed_steps(model, device, dt, counts, reference_iterations, X, V, pinned, mapping)


def vbd_voxel_step_positions(
    state: dict, iterations: list[int], device: str = "cuda:0", reference_iterations: int = 2000
) -> dict:
    """Run ONE physical step of Newton's VBD on a tetrahedral voxel body and return the positions after k iterations.

    The body is the set of hex cells `cells`, each split into the five tetrahedra of `add_soft_grid` with the
    split alternating with the parity of the cell's lattice index (adjacent cells share conforming faces). One
    particle per corner is added in the input order, so no reordering is needed. The protocol is that of
    `vbd_step_positions`: one solver, one untimed warm-up, one timed step per distinct k, the reference last.

    Args:
        state: Start state in SI units: `X` [N, 3] float64 positions, `V` [N, 3] velocities, `pinned` [N] bool
            (zero mass and inverse mass in the model; these particles keep their start positions), `cells` [C, 8]
            int64 corner indices in the LIDO corner order (`hex.CORNER_OFFSETS`: (0,0,0), (0,0,1), (0,1,0), ...,
            z fastest), `rest` [N, 3] rest positions (the undeformed lattice), `gravity` [3], `dt`, `E`, `nu`,
            `rho`, `eta`. Optional: `cell_ijk` [C, 3] int64 lattice index of every cell (only its parity i + j + k
            matters); without it the index is derived as (rest corner 0 of the cell - smallest rest corner) /
            cell size, with `cell_size` from the state or, failing that, the median rest x edge of the cells. The
            derived index reproduces `add_soft_grid`'s split when the lattice starts at the smallest rest corner.
        iterations: VBD iteration counts k, each at least 1.
        device: Warp device for the model and solver.
        reference_iterations: Iteration count of the reference solution.

    Returns:
        `{"positions": {k: [N, 3] float64 input order}, "seconds": {k: float}, "reference": [N, 3] positions
        after `reference_iterations`, "reference_seconds": float, "iteration_seconds": float}` as
        `vbd_step_positions`.

    Raises:
        ValueError: If the state arrays are inconsistent, a cell indexes a missing particle, the rest cell corners
            are off the lattice (and `cell_ijk` is absent), a rest tetrahedron is not positively oriented, an
            unpinned particle belongs to no cell, or an iteration count or `dt` is not positive.
        RuntimeError: If the builder's particles do not coincide with `rest`, the builder rejected a tetrahedron,
            a step returns nonfinite positions, or a pinned particle moves.
    """
    import newton  # local import: keep CPU imports of this module free of device initialization

    X = np.asarray(state["X"], dtype=np.float64)
    V = np.asarray(state["V"], dtype=np.float64)
    pinned = np.asarray(state["pinned"], dtype=bool)
    rest = np.asarray(state["rest"], dtype=np.float64)
    cells = np.asarray(state["cells"], dtype=np.int64)
    gravity = tuple(float(component) for component in np.asarray(state["gravity"], dtype=np.float64).reshape(3))
    dt = float(state["dt"])
    particle_count = len(X)
    if X.ndim != 2 or X.shape[1] != 3 or V.shape != X.shape or rest.shape != X.shape:
        raise ValueError("X, V and rest must be [N, 3] arrays of the same N")
    if pinned.shape != (particle_count,):
        raise ValueError("pinned must be [N]")
    if cells.ndim != 2 or cells.shape[1] != 8 or len(cells) == 0:
        raise ValueError("cells must be [C, 8] with at least one cell")
    if cells.min() < 0 or cells.max() >= particle_count:
        raise ValueError("cells index particles outside X")
    counts, reference_iterations = _iteration_counts(iterations, reference_iterations, dt)

    if state.get("cell_ijk") is not None:
        cell_ijk = np.asarray(state["cell_ijk"], dtype=np.int64)
        if cell_ijk.shape != (len(cells), 3):
            raise ValueError("cell_ijk must be [C, 3]")
    else:
        if state.get("cell_size") is not None:
            cell_size = float(state["cell_size"])
        else:
            cell_size = float(np.median(np.linalg.norm(rest[cells[:, 4]] - rest[cells[:, 0]], axis=1)))
        if not cell_size > 0.0:
            raise ValueError("cell_size must be positive")
        cell_ijk = _cell_lattice_indices(rest, cells, cell_size)
    tets = voxel_tetrahedra(cells, cell_ijk)
    inverted = _tet_determinants(rest, tets) < 0.0  # a left-handed rest lattice: swap two vertices
    tets[inverted] = tets[inverted][:, [0, 2, 1, 3]]

    builder = newton.ModelBuilder(gravity=gravity)
    _add_voxel_body(
        builder, rest, tets, pinned, float(state["E"]), float(state["nu"]), float(state["rho"]), float(state["eta"])
    )
    added = np.asarray(builder.particle_q, dtype=np.float64)
    if added.shape != X.shape or not np.allclose(added, rest, rtol=0.0, atol=_REST_MATCH_TOLERANCE):
        raise RuntimeError("the builder's particles do not coincide with the rest corners")
    model = _finalize_with_kinematic(builder, device, pinned)
    mapping = np.arange(particle_count)  # particles were added in input order
    return _timed_steps(model, device, dt, counts, reference_iterations, X, V, pinned, mapping)
