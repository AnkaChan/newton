# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""`convergence_vbd.vbd_step_positions` on the rest beam under gravity: shapes, finite positions, fixed pins,
error that falls with the iteration count, and wall time that grows with it."""

import unittest

import numpy as np

from experiments.lido.convergence_vbd import lattice_rest_positions, vbd_step_positions

try:
    import warp as wp

    HAS_CUDA = wp.get_cuda_device_count() > 0
except Exception:  # any import or driver failure means no CUDA
    HAS_CUDA = False

CELL_COUNTS = (10, 10, 40)
CELL_SIZE = 0.025
ITERATIONS = [1, 4, 16]
REFERENCE_ITERATIONS = 200


def rest_state() -> dict:
    """The beam at rest under gravity with its z = 0 face pinned, in hex-corner order and SI units."""
    X = lattice_rest_positions(CELL_COUNTS, CELL_SIZE)
    return {
        "X": X,
        "V": np.zeros_like(X),
        "pinned": np.isclose(X[:, 2], 0.0),
        "gravity": np.array([0.0, 0.0, -9.81]),
        "dt": 1.0 / 300.0,
        "E": 5.0e5,
        "nu": 0.3,
        "rho": 1000.0,
        "eta": 100.0,
        "cell_counts": CELL_COUNTS,
        "cell_size": CELL_SIZE,
    }


@unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
class TestVBDStepPositions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = rest_state()
        cls.result = vbd_step_positions(
            cls.state, ITERATIONS, device="cuda:0", reference_iterations=REFERENCE_ITERATIONS
        )

    def rms_error(self, k: int) -> float:
        return float(np.sqrt(np.mean(np.sum((self.result["positions"][k] - self.result["reference"]) ** 2, axis=1))))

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
        self.assertGreater(self.rms_error(1), 0.0)
        self.assertLess(self.rms_error(16), self.rms_error(1))

    def test_seconds_increase_with_iterations(self):
        seconds = self.result["seconds"]
        self.assertLess(seconds[1], seconds[4])
        self.assertLess(seconds[4], seconds[16])
        self.assertLess(seconds[16], self.result["reference_seconds"])
        self.assertGreater(self.result["iteration_seconds"], 0.0)


if __name__ == "__main__":
    unittest.main()
