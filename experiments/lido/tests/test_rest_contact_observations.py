# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check committed-state measurement without changing solver state."""

import unittest

import numpy as np
import torch

from experiments.lido import contact
from experiments.lido.bench.rest_contact_observations import NioRestObserver
from experiments.lido.tests.test_free_body import free_batch


class TestRestContactObservations(unittest.TestCase):
    """Use a small development box, independent of the frozen scenes."""

    def test_fresh_geometry_preserves_solver_state(self):
        """Detect committed contact without replacing solver pairs or anchors."""
        _, batch = free_batch(kappa=50, plane_d=0.0, y0=0.7)
        batch.pairs = contact.detect(batch, batch.X, batch.V)
        pairs = batch.pairs
        anchors = pairs.anchor.clone()
        previous = batch.X.clone()
        batch.x[:, 1] -= 0.3
        observer = NioRestObserver(batch)
        observation = observer.observe(batch)
        self.assertIs(batch.pairs, pairs)
        self.assertTrue(torch.equal(pairs.anchor, anchors))
        self.assertTrue(torch.equal(batch.X, previous))
        self.assertEqual(observation.positions_m["0"].dtype, np.float64)
        self.assertAlmostEqual(float(observation.contacts["gap_m"].min()), 0.4 * 0.05, places=12)
        self.assertTrue(np.any(observation.contacts["elastic_load_n"] > 0))
        self.assertFalse(observation.invalid_reasons)

    def test_fixed_mass_and_current_positions(self):
        """Use actual lumped masses and the final candidate at each sample."""
        grid, batch = free_batch(kappa=0, plane_d=None)
        observer = NioRestObserver(batch)
        self.assertAlmostEqual(observer.masses_kg["0"].sum(), grid.C * 1000 * 0.05**3)
        batch.x[:, 0] += 2
        observed = observer.observe(batch)
        np.testing.assert_array_equal(observed.positions_m["0"], batch.x.double().numpy() * 0.05)
        self.assertEqual(len(observed.contacts["gap_m"]), 0)

    def test_nonfinite_candidate(self):
        """Report nonfinite committed positions without calling contact detection."""
        _, batch = free_batch(kappa=0, plane_d=None)
        observer = NioRestObserver(batch)
        batch.x[0, 0] = float("nan")
        result = observer.observe(batch)
        self.assertIn("nonfinite_state", result.invalid_reasons)
        self.assertFalse(result.contact_data_complete)

    def test_float32_inference_uses_float64_measurement(self):
        """Promote both coordinates and deformation constants for measurement."""
        _, batch = free_batch(kappa=50, plane_d=0, y0=0.4, dtype=torch.float32)
        observed = NioRestObserver(batch).observe(batch)
        self.assertEqual(observed.contacts["gap_m"].dtype, np.float64)
        self.assertEqual(observed.contacts["elastic_load_n"].dtype, np.float64)
        self.assertFalse(observed.invalid_reasons)

    def test_inverted_candidate(self):
        """Check the committed cells instead of the previous query's flags."""
        _, batch = free_batch(kappa=0, plane_d=None)
        observer = NioRestObserver(batch)
        batch.x[:, 0] *= -1
        result = observer.observe(batch)
        self.assertIn("inverted_cells", result.invalid_reasons)


if __name__ == "__main__":
    unittest.main()
