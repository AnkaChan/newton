# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Mixed queries must preserve real per-body equilibrium and units."""

import importlib
import math
import unittest
from dataclasses import replace

import torch

from experiments.lido import equilibrium_data, physics
from experiments.lido import hex as hx
from experiments.lido.step import Step
from experiments.lido.units import reference_modulus


class TestMixedEquilibriumData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = [
            equilibrium_data.EquilibriumSpec(seed=71, kind="plane", E=1.0e4, h=0.04),
            equilibrium_data.EquilibriumSpec(seed=72, kind="pinned", E=1.0e7, h=0.04),
        ]
        cls.records = [equilibrium_data.generate_equilibrium(spec) for spec in cls.specs]

    def module(self):
        try:
            return importlib.import_module("experiments.lido.equilibrium_mixed_data")
        except ModuleNotFoundError:
            self.fail("The certified mixed-body query builder is missing")

    def test_common_units_preserve_both_body_equilibria(self):
        mixed = self.module()
        batch, target, metadata = mixed.build_mixed_query(self.records, Step(None), dtype=torch.float64)
        self.addCleanup(batch.release)
        expected_mu = reference_modulus([record["spec"] for record in self.records])
        torch.testing.assert_close(batch.material.mu_norm, torch.full((2,), expected_mu, dtype=torch.float64))
        self.assertNotEqual(float(batch.material.mu_scale[0]), float(batch.material.mu_scale[1]))
        self.assertTrue(batch.body_contact)
        self.assertFalse(bool(((batch.pairs.kind == 2) & batch.pairs.valid).any()))
        self.assertTrue(torch.equal(batch.x, target))
        self.assertTrue(torch.equal(batch.X_prev, target))
        expected_y = torch.where(batch.pinned[:, None], target, target + batch.material.g[batch.corner_obj])
        torch.testing.assert_close(batch.Y, expected_y, rtol=0, atol=0)
        self.assertLess(float(physics.residual(batch.gX, batch).max()), 1.0e-8)
        self.assertEqual(len(metadata["target_native_residual"]), 2)
        self.assertTrue(metadata["certified_float64"])

    def test_only_one_query_body_is_perturbed(self):
        mixed = self.module()
        clean, target, _ = mixed.build_mixed_query(self.records, Step(None), dtype=torch.float64)
        noisy, target2, _ = mixed.build_mixed_query(
            self.records,
            Step(None),
            dtype=torch.float64,
            query_kind="perturbed",
            active_body=1,
            perturbation_rms=0.002,
            seed=201,
        )
        self.addCleanup(clean.release)
        self.addCleanup(noisy.release)
        self.assertTrue(torch.equal(target, target2))
        for name in ("X", "X_prev", "V", "Y", "C_prev"):
            self.assertTrue(torch.equal(getattr(clean, name), getattr(noisy, name)), name)
        self.assertTrue(torch.equal(clean.pairs.anchor, noisy.pairs.anchor))
        unchanged = noisy.corner_obj == 0
        self.assertTrue(torch.equal(noisy.x[unchanged], target[unchanged]))
        selected = (noisy.corner_obj == 1) & ~noisy.pinned
        self.assertAlmostEqual(float((noisy.x[selected] - target[selected]).square().sum(-1).mean().sqrt()), 0.002)
        self.assertTrue(torch.equal(noisy.x[noisy.pinned], target[noisy.pinned]))

    def test_predictor_and_history_keep_native_physical_data(self):
        mixed = self.module()
        step = Step(None)
        step.gradient_input = "local"
        batch, target, metadata = mixed.build_mixed_query(
            self.records,
            step,
            dtype=torch.float64,
            query_kind="predictor",
            active_body=0,
            history=True,
            seed=202,
        )
        self.addCleanup(batch.release)
        selected = batch.corner_obj == 0
        self.assertTrue(torch.equal(batch.x[selected], batch.Y[selected]))
        self.assertTrue(torch.equal(batch.x[~selected], target[~selected]))
        prior = metadata["history_candidate"]
        _, gradient = physics.energy_and_grad(batch, prior)
        torch.testing.assert_close(batch.hist_grad, 2.0 * hx.modes(gradient[batch.cells], batch.hc))
        torch.testing.assert_close(batch.hist_update, hx.modes((batch.x - prior)[batch.cells], batch.hc))
        self.assertTrue(bool(batch.hist_valid.all()))

    def test_different_cell_sizes_need_new_equilibria(self):
        mixed = self.module()
        other = equilibrium_data.generate_equilibrium(replace(self.specs[1], h=0.05))
        with self.assertRaisesRegex(ValueError, "same h and dt"):
            mixed.build_mixed_query([self.records[0], other], Step(None))

    def test_group_generation_covers_body_counts_and_keeps_rejections(self):
        mixed = self.module()
        result = mixed.generate_mixed_dataset(3, seed=303)
        self.assertEqual(result["requested"], 3)
        self.assertEqual(result["rejected"], [])
        self.assertEqual([len(group["records"]) for group in result["groups"]], [2, 4, 8])
        records = [record for group in result["groups"] for record in group["records"]]
        self.assertGreaterEqual(max(math.prod(record["spec"]["cell_counts"]) for record in records), 64)
        self.assertGreaterEqual(max(record["spec"].get("beta", 0) for record in records), 0.5)
        for group in result["groups"]:
            self.assertTrue(group["certificate"]["certified_float64"])
            self.assertEqual(len({record["spec"]["h"] for record in group["records"]}), 1)
        rejected = mixed.generate_mixed_dataset(1, seed=303, max_iterations=0)
        self.assertEqual(rejected["groups"], [])
        self.assertEqual(len(rejected["rejected"]), 1)
        self.assertIn("body_rejected", rejected["rejected"][0])

    def test_split_seed_namespaces_do_not_share_source_states(self):
        mixed = self.module()
        first = mixed.generate_mixed_dataset(2, seed=303)
        second = mixed.generate_mixed_dataset(1, seed=403)

        def seeds(data):
            return {record["spec"]["seed"] for group in data["groups"] for record in group["records"]}

        self.assertFalse(seeds(first) & seeds(second))

    def test_contact_damping_keeps_static_target_and_enters_perturbed_residual(self):
        mixed = self.module()
        damped = equilibrium_data.generate_equilibrium(replace(self.specs[0], beta=0.5))
        clean, target, _ = mixed.build_mixed_query([damped, self.records[1]], Step(None), dtype=torch.float64)
        self.addCleanup(clean.release)
        self.assertAlmostEqual(float(clean.material.beta[0]), 0.5)
        self.assertGreater(float(clean.material.kd[0]), 0)
        self.assertLess(float(physics.residual(clean.gX, clean).max()), 1.0e-8)
        undamped, _, _ = mixed.build_mixed_query(self.records, Step(None), dtype=torch.float64)
        self.addCleanup(undamped.release)
        shifted = target.clone()
        shifted[clean.corner_obj == 0, 1] -= 0.001
        _, g_damped = physics.energy_and_grad(clean, shifted)
        _, g_undamped = physics.energy_and_grad(undamped, shifted)
        self.assertGreater(float((g_damped - g_undamped).norm()), 1.0e-7)


if __name__ == "__main__":
    unittest.main()
