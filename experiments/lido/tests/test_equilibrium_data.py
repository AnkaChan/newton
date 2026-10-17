# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check independent equilibrium targets against the native equations."""

import tempfile
import unittest
from pathlib import Path

import torch

from experiments.lido import equilibrium_data, physics
from experiments.lido import hex as hx
from experiments.lido.step import Step


class TestEquilibriumData(unittest.TestCase):
    def test_plane_target_balances_real_gravity(self):
        """Balance nodal gravity through elastic stress and native plane contact."""
        spec = equilibrium_data.EquilibriumSpec(seed=31, kind="plane", E=2.0e4, cell_counts=(2, 2, 2), yaw=0.3)
        record = equilibrium_data.generate_equilibrium(spec)
        batch, target, metadata = equilibrium_data.build_query(record, Step(None), dtype=torch.float64)
        self.addCleanup(batch.release)
        self.assertTrue(record["certificate"]["certified"])
        self.assertGreater(batch.pairs.count, 0)
        self.assertGreater(float(batch.material.g.norm()), 0.0)
        self.assertTrue(torch.equal(batch.X, target))
        self.assertTrue(torch.equal(batch.X_prev, target))
        self.assertEqual(float(batch.V.norm()), 0.0)
        torch.testing.assert_close(batch.Y, batch.X + batch.material.g[batch.corner_obj], rtol=0.0, atol=0.0)
        _, residual = physics.energy_and_grad(batch, target)
        self.assertLess(float(residual.norm()), 1.0e-8)
        self.assertLess(metadata["target_native_residual"], 1.0e-8)
        weight = (physics.corner_mass(batch)[:, None] * batch.material.g[batch.corner_obj]).sum(0)
        from experiments.lido import contact

        force = contact.contact_force(batch, target).sum(0)
        torch.testing.assert_close(force, -weight, rtol=1.0e-6, atol=1.0e-8)
        self.assertLess(float(target[:, 1].min()), 0.5)

    def test_free_rest_and_float32_recomputation(self):
        """Certify free rest and report the target residual after float32 conversion."""
        record = equilibrium_data.generate_equilibrium(equilibrium_data.EquilibriumSpec(seed=7, kind="free"))
        batch, target, metadata = equilibrium_data.build_query(record, Step(None), dtype=torch.float32)
        self.addCleanup(batch.release)
        self.assertEqual(float(batch.material.g.norm()), 0.0)
        self.assertTrue(torch.equal(batch.x, target))
        self.assertEqual(target.dtype, torch.float32)
        _, residual = physics.energy_and_grad(batch, target)
        self.assertAlmostEqual(metadata["target_native_residual"], float(residual.norm()), places=10)
        self.assertIn("target_dtype", metadata)

    def test_perturbation_keeps_the_physical_step_and_target(self):
        """Perturb only the query candidate while keeping its certified target."""
        record = equilibrium_data.generate_equilibrium(equilibrium_data.EquilibriumSpec(seed=4, kind="plane"))
        step = Step(None)
        clean, target, _ = equilibrium_data.build_query(record, step, dtype=torch.float64)
        noisy, noisy_target, metadata = equilibrium_data.build_query(
            record, step, dtype=torch.float64, query_kind="perturbed", perturbation_rms=0.002, seed=73, history=True
        )
        self.addCleanup(clean.release)
        self.addCleanup(noisy.release)
        for name in ("X", "X_prev", "V", "Y", "C_prev"):
            self.assertTrue(torch.equal(getattr(clean, name), getattr(noisy, name)), name)
        self.assertTrue(torch.equal(clean.pairs.anchor, noisy.pairs.anchor))
        self.assertTrue(torch.equal(noisy_target, target))
        self.assertGreater(float((noisy.x - target).norm()), 0.0)
        self.assertTrue(bool(noisy.hist_valid.all()))
        prior = metadata["history_candidate"]
        _, prior_gradient = physics.energy_and_grad(noisy, prior)
        expected_gradient = step.fusion.project_gradient(noisy, prior_gradient)
        torch.testing.assert_close(noisy.hist_grad, expected_gradient)
        torch.testing.assert_close(noisy.hist_update, hx.modes((noisy.x - prior)[noisy.cells], noisy.hc))
        _, residual = physics.energy_and_grad(noisy, noisy.x)
        torch.testing.assert_close(noisy.gX, residual)

    def test_predictor_needs_a_nonzero_correction(self):
        """Keep the gravity predictor distinct from the balanced candidate."""
        record = equilibrium_data.generate_equilibrium(equilibrium_data.EquilibriumSpec(seed=9, kind="plane"))
        batch, target, metadata = equilibrium_data.build_query(
            record, Step(None), dtype=torch.float64, query_kind="predictor"
        )
        self.addCleanup(batch.release)
        self.assertTrue(torch.equal(batch.x, batch.Y))
        self.assertGreater(float((target - batch.x).norm()), 0.0)
        self.assertGreater(float(batch.gX.norm()), 1.0e-6)
        self.assertEqual(metadata["query_kind"], "predictor")

    def test_pinned_target_keeps_prescribed_coordinates(self):
        """Solve the free corners of a held body under real gravity."""
        spec = equilibrium_data.EquilibriumSpec(seed=13, kind="pinned", E=2.0e4, cell_counts=(1, 1, 2))
        record = equilibrium_data.generate_equilibrium(spec)
        batch, target, _ = equilibrium_data.build_query(record, Step(None), dtype=torch.float64)
        self.addCleanup(batch.release)
        self.assertTrue(bool(batch.pinned.any()))
        self.assertTrue(torch.equal(target[batch.pinned], record["initial_positions"][batch.pinned]))
        self.assertLess(float(batch.gX.norm()), 1.0e-8)
        self.assertGreater(float((target - record["initial_positions"]).norm()), 0.0)

    def test_failed_solves_are_recorded_and_storage_round_trips(self):
        """Keep rejected solve records separate from certified training targets."""
        specs = [equilibrium_data.EquilibriumSpec(seed=17, kind="plane")]
        failed = equilibrium_data.generate_dataset(specs, max_iterations=0)
        self.assertEqual(len(failed["records"]), 0)
        self.assertEqual(len(failed["rejected"]), 1)
        self.assertEqual(failed["rejected"][0]["spec"]["seed"], 17)
        valid = equilibrium_data.generate_dataset([equilibrium_data.EquilibriumSpec(seed=18, kind="free")])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.pt"
            equilibrium_data.save_dataset(valid, path)
            records = equilibrium_data.load_records(path)
        self.assertEqual(len(records), 1)
        self.assertTrue(torch.equal(records[0]["target_positions"], valid["records"][0]["target_positions"]))

    def test_unstable_point_support_is_not_a_stable_target(self):
        """Reject a balanced saddle supported by only one bottom-face sample."""
        spec = equilibrium_data.EquilibriumSpec(seed=41, kind="plane", cell_counts=(1, 2, 1))
        with self.assertRaises(equilibrium_data.EquilibriumSolveError) as caught:
            equilibrium_data.generate_equilibrium(spec)
        self.assertEqual(str(caught.exception), "static_tangent_not_stable")


if __name__ == "__main__":
    unittest.main()
