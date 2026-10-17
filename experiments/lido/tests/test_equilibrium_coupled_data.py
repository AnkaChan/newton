# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Coupled targets must balance native contact and keep one physical state."""

import importlib
import json
import unittest
from dataclasses import replace

import torch

from experiments.lido import equilibrium_data, physics
from experiments.lido import hex as hx
from experiments.lido.step import Step


class TestCoupledEquilibriumData(unittest.TestCase):
    def module(self):
        try:
            return importlib.import_module("experiments.lido.equilibrium_coupled_data")
        except ModuleNotFoundError:
            self.fail("The coupled native equilibrium query builder is missing")

    def record(self):
        """Use a certified incremental target that is not stable static rest."""
        module = self.module()
        spec = equilibrium_data.EquilibriumSpec(seed=771001, kind="plane", cell_counts=(2, 2, 2), beta=0.2)
        return module.generate_coupled_equilibrium(
            [spec, replace(spec, seed=771002)], target_mode="incremental_stationary"
        )

    def test_native_force_balance_and_natural_physical_step_are_preserved(self):
        module = self.module()
        record = self.record()
        batch, target, metadata = module.build_coupled_query(record, Step(None), dtype=torch.float64)
        self.addCleanup(batch.release)
        certificate = record["certificate"]
        self.assertTrue(certificate["certified"])
        self.assertFalse(certificate["static_tangent_stable"])
        self.assertFalse(certificate["stable_rest_qualified"])
        self.assertTrue(certificate["incremental_tangent_positive"])
        self.assertEqual(certificate["lagged_base_gradient_max_error"], 0.0)
        self.assertEqual(record["schema"], module.INCREMENTAL_SCHEMA)
        self.assertGreater(certificate["body_contact_pairs"], 0)
        self.assertGreater(certificate["minimum_gauss_determinant"], 0)
        self.assertTrue(torch.equal(batch.X, target))
        self.assertTrue(torch.equal(batch.X_prev, target))
        self.assertEqual(torch.count_nonzero(batch.V).item(), 0)
        torch.testing.assert_close(batch.Y, target + batch.material.g[batch.corner_obj], rtol=0, atol=0)
        _, gradient = physics.energy_and_grad(batch, target)
        self.assertLessEqual(float(gradient.norm()), certificate["residual_tolerance"])
        self.assertTrue(metadata["certified_float64"])
        self.assertEqual(len(metadata["target_native_residual"]), 2)
        json.dumps(metadata)

    def test_incremental_query_rebuild_uses_stored_physical_fields(self):
        module = self.module()
        record = self.record()
        batch, target, _ = module.build_coupled_query(record, Step(None), dtype=torch.float64)
        self.addCleanup(batch.release)
        for name in ("X", "X_prev", "V"):
            self.assertTrue(torch.equal(getattr(batch, name), record["physical_state"][name]))
        self.assertNotEqual(record["physical_state"]["X"].data_ptr(), record["target_positions"].data_ptr())
        self.assertTrue(torch.equal(target, record["target_positions"]))
        changed = {**record, "physical_state": {key: value.clone() for key, value in record["physical_state"].items()}}
        changed["physical_state"]["V"][:, 0] += 1e-4
        with self.assertRaisesRegex(equilibrium_data.EquilibriumSolveError, "coupled_native_certificate_failed"):
            module.build_coupled_query(changed, Step(None), dtype=torch.float64)

    def test_force_balanced_negative_static_tangent_is_rejected(self):
        module = self.module()
        spec = equilibrium_data.EquilibriumSpec(seed=771001, kind="plane", cell_counts=(2, 2, 2), beta=0.2)
        with self.assertRaisesRegex(
            equilibrium_data.EquilibriumSolveError, "joint_static_tangent_not_stable"
        ) as caught:
            module.generate_coupled_equilibrium([spec, replace(spec, seed=771002)])
        certificate = caught.exception.diagnostics
        self.assertLessEqual(certificate["native_residual"], certificate["residual_tolerance"])
        self.assertLess(certificate["static_tangent_minimum_eigenvalue"], -certificate["static_tangent_roundoff"])
        self.assertFalse(certificate["certified"])

    def test_selected_candidate_and_history_keep_coupled_physical_data(self):
        module = self.module()
        record = self.record()
        step = Step(None)
        clean, target, _ = module.build_coupled_query(record, step, dtype=torch.float64)
        noisy, target2, metadata = module.build_coupled_query(
            record,
            step,
            dtype=torch.float64,
            query_kind="perturbed",
            perturbation_mode="tangent",
            perturbation_rms=1e-4,
            active_body=1,
            history=True,
            seed=771011,
        )
        self.addCleanup(clean.release)
        self.addCleanup(noisy.release)
        torch.testing.assert_close(target, target2, rtol=0, atol=0)
        for name in ("X", "X_prev", "V", "Y", "C_prev"):
            self.assertTrue(torch.equal(getattr(clean, name), getattr(noisy, name)), name)
        self.assertTrue(torch.equal(clean.pairs.anchor, noisy.pairs.anchor))
        untouched = noisy.corner_obj == 0
        self.assertTrue(torch.equal(noisy.x[untouched], target[untouched]))
        delta = noisy.x[~untouched] - target[~untouched]
        self.assertAlmostEqual(float(delta.square().sum(-1).mean().sqrt()), 1e-4, places=12)
        self.assertLess(float(hx.modes((noisy.x - target)[noisy.cells], noisy.hc).abs().max()), 1e-14)
        prior = metadata["history_candidate"]
        _, gradient = physics.energy_and_grad(noisy, prior)
        expected = (
            2 * hx.modes(gradient[noisy.cells], noisy.hc)
            if step.gradient_input == "local"
            else step.fusion.project_gradient(noisy, gradient)
        )
        torch.testing.assert_close(noisy.hist_grad, expected)
        torch.testing.assert_close(noisy.hist_update, hx.modes((noisy.x - prior)[noisy.cells], noisy.hc))

    def test_predictor_selection_and_float32_rounding_are_explicit(self):
        module = self.module()
        record = self.record()
        batch, target, metadata = module.build_coupled_query(
            record, Step(None), dtype=torch.float32, query_kind="predictor", active_body=0
        )
        self.addCleanup(batch.release)
        selected = batch.corner_obj == 0
        self.assertTrue(torch.equal(batch.x[selected], batch.Y[selected]))
        self.assertTrue(torch.equal(batch.x[~selected], target[~selected]))
        self.assertIsNone(metadata["certified_float64"])
        self.assertEqual(metadata["target_dtype"], "torch.float32")
        self.assertGreater(metadata["body_contact_pairs"], 0)

    def test_invalid_units_and_failed_draws_are_rejected_without_replacement(self):
        module = self.module()
        spec = equilibrium_data.EquilibriumSpec(seed=771020, kind="plane")
        with self.assertRaisesRegex(ValueError, "same h, dt, and yaw"):
            module.generate_coupled_equilibrium([spec, replace(spec, seed=771021, h=0.05)])
        records, manifest = module.generate_split(count=2, seed=771030, split="test", max_iterations=0)
        self.assertEqual(records, [])
        self.assertEqual(len(manifest["attempts"]), 2)
        self.assertEqual(len(manifest["rejected"]), 2)
        self.assertEqual([row["id"] for row in manifest["attempts"]], ["test:0", "test:1"])
        json.dumps(manifest)


if __name__ == "__main__":
    unittest.main()
