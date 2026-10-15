# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""`convergence_vbd.vbd_step_positions` on the rest beam and `vbd_voxel_step_positions` on an L-shaped voxel body,
both under gravity: shapes, finite positions, fixed pins, error that falls with the iteration count, wall time that
grows with it; and the voxel path reproducing the box path on the full beam (the tetrahedral split)."""

import unittest

import numpy as np
import torch

from experiments.learned_intrinsic_solver.vbd_samples import _ordering_map
from experiments.lido.convergence_vbd import (
    _cell_lattice_indices,
    lattice_rest_positions,
    vbd_step_positions,
    vbd_voxel_step_positions,
    voxel_tetrahedra,
)
from experiments.lido.grid import Grid

try:
    import warp as wp

    HAS_CUDA = wp.get_cuda_device_count() > 0
except Exception:  # any import or driver failure means no CUDA
    HAS_CUDA = False

CELL_COUNTS = (10, 10, 40)
CELL_SIZE = 0.025
ITERATIONS = [1, 4, 16]
REFERENCE_ITERATIONS = 200
MATERIAL = {
    "gravity": np.array([0.0, 0.0, -9.81]),
    "dt": 1.0 / 300.0,
    "E": 5.0e5,
    "nu": 0.3,
    "rho": 1000.0,
    "eta": 100.0,
}


def rest_state() -> dict:
    """The beam at rest under gravity with its z = 0 face pinned, in hex-corner order and SI units."""
    X = lattice_rest_positions(CELL_COUNTS, CELL_SIZE)
    return {
        "X": X,
        "V": np.zeros_like(X),
        "pinned": np.isclose(X[:, 2], 0.0),
        "cell_counts": CELL_COUNTS,
        "cell_size": CELL_SIZE,
        **MATERIAL,
    }


def l_occupancy() -> np.ndarray:
    """A 4 x 2 x 2 foot and a 2 x 2 x 4 leg sharing their 2 x 2 x 2 corner block: 24 cells on a 4 x 2 x 4 lattice."""
    occupancy = np.zeros((4, 2, 4), dtype=bool)
    occupancy[:, :, :2] = True  # the foot
    occupancy[:2, :, :] = True  # the leg
    return occupancy


def voxel_rest_state(occupancy: np.ndarray) -> tuple[dict, Grid]:
    """The voxel body of `occupancy` at rest under gravity with its z = 0 corners pinned, built by `Grid.from_voxels`."""
    grid = Grid.from_voxels(torch.as_tensor(occupancy), pins="zmin_face")
    rest = grid.corner_lattice.numpy().astype(np.float64) * CELL_SIZE
    state = {
        "X": rest.copy(),
        "V": np.zeros_like(rest),
        "pinned": grid.pinned_mask.numpy(),
        "cells": grid.cells.numpy(),
        "rest": rest,
        "cell_size": CELL_SIZE,
        **MATERIAL,
    }
    return state, grid


def rms_error(result: dict, k: int) -> float:
    return float(np.sqrt(np.mean(np.sum((result["positions"][k] - result["reference"]) ** 2, axis=1))))


@unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
class TestVBDStepPositions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = rest_state()
        cls.result = vbd_step_positions(
            cls.state, ITERATIONS, device="cuda:0", reference_iterations=REFERENCE_ITERATIONS
        )

    def test_shapes_and_finite(self):
        particle_count = len(self.state["X"])
        self.assertEqual(sorted(self.result["positions"]), ITERATIONS)
        self.assertEqual(sorted(self.result["seconds"]), ITERATIONS)
        for k in ITERATIONS:
            self.assertEqual(self.result["positions"][k].shape, (particle_count, 3))
            self.assertEqual(self.result["positions"][k].dtype, np.float64)
            self.assertTrue(np.isfinite(self.result["positions"][k]).all())
        self.assertEqual(self.result["reference"].shape, (particle_count, 3))
        self.assertTrue(np.isfinite(self.result["reference"]).all())
        self.assertIsInstance(self.result["reference_seconds"], float)
        self.assertIsInstance(self.result["iteration_seconds"], float)

    def test_pinned_particles_did_not_move(self):
        pinned = self.state["pinned"]
        self.assertEqual(int(pinned.sum()), (CELL_COUNTS[0] + 1) * (CELL_COUNTS[1] + 1))
        for positions in (*self.result["positions"].values(), self.result["reference"]):
            np.testing.assert_array_equal(positions[pinned], self.state["X"][pinned])

    def test_free_particles_moved_under_gravity(self):
        free = ~self.state["pinned"]
        self.assertGreater(float(np.abs(self.result["reference"][free] - self.state["X"][free]).max()), 1e-7)

    def test_error_decreases_with_iterations(self):
        self.assertGreater(rms_error(self.result, 1), 0.0)
        self.assertLess(rms_error(self.result, 16), rms_error(self.result, 1))

    def test_own_force_falls_with_iterations(self):
        r = self.result
        self.assertGreater(r["own_force_start"], 0.0)
        self.assertEqual(sorted(r["own_force"]), ITERATIONS)
        self.assertLess(r["own_force"][ITERATIONS[0]], r["own_force_start"])
        self.assertLess(r["own_force"][ITERATIONS[-1]], r["own_force"][ITERATIONS[0]])
        self.assertLess(r["own_force_reference"], 0.5 * r["own_force"][ITERATIONS[-1]])

    def test_seconds_increase_with_iterations(self):
        seconds = self.result["seconds"]
        self.assertLess(seconds[1], seconds[4])
        self.assertLess(seconds[4], seconds[16])
        self.assertLess(seconds[16], self.result["reference_seconds"])
        self.assertGreater(self.result["iteration_seconds"], 0.0)


@unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
class TestVBDVoxelStepPositions(unittest.TestCase):
    """The L-shaped body: 24 cells, 63 corners, the 5 x 3 corners of the foot's z = 0 face pinned."""

    @classmethod
    def setUpClass(cls):
        cls.state, cls.grid = voxel_rest_state(l_occupancy())
        cls.result = vbd_voxel_step_positions(
            cls.state, ITERATIONS, device="cuda:0", reference_iterations=REFERENCE_ITERATIONS
        )

    def test_body(self):
        self.assertEqual(self.state["cells"].shape, (24, 8))
        self.assertEqual(self.state["X"].shape, (63, 3))
        self.assertEqual(int(self.state["pinned"].sum()), 15)
        np.testing.assert_array_equal(
            _cell_lattice_indices(self.state["rest"], self.state["cells"], CELL_SIZE), self.grid.voxel_index.numpy()
        )

    def test_shapes_and_finite(self):
        particle_count = len(self.state["X"])
        self.assertEqual(sorted(self.result["positions"]), ITERATIONS)
        self.assertEqual(sorted(self.result["seconds"]), ITERATIONS)
        for k in ITERATIONS:
            self.assertEqual(self.result["positions"][k].shape, (particle_count, 3))
            self.assertEqual(self.result["positions"][k].dtype, np.float64)
            self.assertTrue(np.isfinite(self.result["positions"][k]).all())
        self.assertEqual(self.result["reference"].shape, (particle_count, 3))
        self.assertTrue(np.isfinite(self.result["reference"]).all())
        self.assertIsInstance(self.result["reference_seconds"], float)
        self.assertIsInstance(self.result["iteration_seconds"], float)

    def test_pinned_particles_did_not_move(self):
        pinned = self.state["pinned"]
        for positions in (*self.result["positions"].values(), self.result["reference"]):
            np.testing.assert_array_equal(positions[pinned], self.state["X"][pinned])

    def test_free_particles_moved_under_gravity(self):
        free = ~self.state["pinned"]
        self.assertGreater(float(np.abs(self.result["reference"][free] - self.state["X"][free]).max()), 1e-7)

    def test_error_decreases_with_iterations(self):
        self.assertGreater(rms_error(self.result, 16), 0.0)
        self.assertLess(rms_error(self.result, 16), rms_error(self.result, 4))
        self.assertLess(rms_error(self.result, 4), rms_error(self.result, 1))

    def test_own_force_falls_with_iterations(self):
        r = self.result
        self.assertGreater(r["own_force_start"], 0.0)
        self.assertEqual(sorted(r["own_force"]), ITERATIONS)
        self.assertLess(r["own_force"][ITERATIONS[0]], r["own_force_start"])
        self.assertLess(r["own_force"][ITERATIONS[-1]], r["own_force"][ITERATIONS[0]])
        self.assertLess(r["own_force_reference"], 0.5 * r["own_force"][ITERATIONS[-1]])

    def test_seconds_increase_with_iterations(self):
        seconds = self.result["seconds"]
        self.assertLess(seconds[1], seconds[4])
        self.assertLess(seconds[4], seconds[16])
        self.assertLess(seconds[16], self.result["reference_seconds"])
        self.assertGreater(self.result["iteration_seconds"], 0.0)

    def test_mirrored_rest_lattice_is_reoriented(self):
        """A left-handed rest lattice (x negated) gets its tetrahedra re-oriented and mirrors the positions."""
        mirror = np.array([-1.0, 1.0, 1.0])
        state = dict(self.state, X=self.state["X"] * mirror, rest=self.state["rest"] * mirror)
        result = vbd_voxel_step_positions(state, [16], device="cuda:0", reference_iterations=1)
        np.testing.assert_allclose(result["positions"][16], self.result["positions"][16] * mirror, rtol=0.0, atol=1e-6)


@unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
class TestVBDVoxelMatchesBox(unittest.TestCase):
    """On the full beam the voxel path must reproduce the `add_soft_grid` path: the same tetrahedral split."""

    @classmethod
    def setUpClass(cls):
        cls.box_state = rest_state()
        cls.voxel_state, cls.grid = voxel_rest_state(np.ones(CELL_COUNTS, dtype=bool))
        cls.box = vbd_step_positions(cls.box_state, [16], device="cuda:0", reference_iterations=1)
        cls.voxel = vbd_voxel_step_positions(cls.voxel_state, [16], device="cuda:0", reference_iterations=1)

    def test_states_describe_the_same_body(self):
        np.testing.assert_allclose(self.voxel_state["rest"], self.box_state["X"], rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(self.voxel_state["pinned"], self.box_state["pinned"])
        np.testing.assert_array_equal(
            _cell_lattice_indices(self.voxel_state["rest"], self.voxel_state["cells"], CELL_SIZE),
            self.grid.voxel_index.numpy(),
        )

    def test_tetrahedra_match_add_soft_grid(self):
        import newton

        builder = newton.ModelBuilder()
        builder.add_soft_grid(
            pos=wp.vec3(0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=CELL_COUNTS[0],
            dim_y=CELL_COUNTS[1],
            dim_z=CELL_COUNTS[2],
            cell_x=CELL_SIZE,
            cell_y=CELL_SIZE,
            cell_z=CELL_SIZE,
            density=MATERIAL["rho"],
            k_mu=1.0,
            k_lambda=1.0,
            k_damp=0.0,
            add_surface_mesh_edges=False,
        )
        expected = {tuple(tet) for tet in np.asarray(builder.tet_indices, dtype=np.int64).tolist()}
        tets = voxel_tetrahedra(self.voxel_state["cells"], self.grid.voxel_index.numpy())
        self.assertEqual(tets.shape, (5 * len(self.voxel_state["cells"]), 4))
        actual = {tuple(tet) for tet in _ordering_map(CELL_COUNTS)[tets].tolist()}  # hex-corner -> Newton indices
        self.assertEqual(len(actual), len(tets))
        self.assertEqual(actual, expected)

    def test_positions_match_at_16_iterations(self):
        np.testing.assert_allclose(self.voxel["positions"][16], self.box["positions"][16], rtol=0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
