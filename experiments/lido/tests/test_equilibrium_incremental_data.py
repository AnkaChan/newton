# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check native incremental targets and their fixed physical objectives."""

import importlib
import json
import unittest

import torch

from experiments.lido import equilibrium_data, physics
from experiments.lido import hex as hx
from experiments.lido.step import Step


class TestIncrementalEquilibriumData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = [
            equilibrium_data.generate_equilibrium(
                equilibrium_data.EquilibriumSpec(seed=601001 + index, kind=kind, beta=0.2)
            )
            for index, kind in enumerate(("free", "plane", "pinned"))
        ]

    def module(self):
        try:
            return importlib.import_module("experiments.lido.equilibrium_incremental_data")
        except ModuleNotFoundError:
            self.fail("The native incremental query builder is missing")

    def state(self, records=None):
        module = self.module()
        records = self.records[1:] if records is None else records
        bodies = []
        for record in records:
            batch, _, _ = equilibrium_data.build_query(record, Step(None), dtype=torch.float64)
            try:
                batch.X[~batch.pinned, 0] += 1e-5
                batch.V[~batch.pinned, 0] = 1e-4
                batch.V[~batch.pinned, 1] = -2e-5
                batch.X_prev = batch.X - batch.V
                Step(None).prepare(batch, batch.active)
                target, certificate = module.solve_incremental(batch, tolerance=1e-9)
                self.assertTrue(certificate["success"], certificate)
                bodies.append(
                    {
                        "X": batch.X.clone(),
                        "X_prev": batch.X_prev.clone(),
                        "V": batch.V.clone(),
                        "target": target,
                        "certificate": certificate,
                    }
                )
            finally:
                batch.release()
        return {"schema": module.SCHEMA, "records": records, "bodies": bodies}

    def test_rebuild_preserves_nonzero_physical_state_and_certified_target(self):
        """Keep physical X and V separate from the solved target."""
        module = self.module()
        state = self.state([self.records[1]])
        body = state["bodies"][0]
        batch, target, metadata = module.build_incremental_query(state, Step(None), dtype=torch.float64)
        self.addCleanup(batch.release)
        for name in ("X", "X_prev", "V"):
            self.assertTrue(torch.equal(getattr(batch, name), body[name]), name)
        self.assertFalse(torch.equal(batch.X, target))
        expected_y = batch.X + batch.V + batch.material.g[batch.corner_obj]
        torch.testing.assert_close(batch.Y, expected_y, rtol=0, atol=0)
        _, gradient = physics.energy_and_grad(batch, target)
        self.assertLess(float(gradient.norm()), 1e-9)
        self.assertTrue(metadata["certified_float64"])
        self.assertFalse(metadata["physical_state_is_static"])
        components = module.force_components(batch, target)
        self.assertGreater(components["friction_force_norm"], 1e-7)
        self.assertGreater(components["contact_damping_force_norm"], 1e-7)

    def test_solve_certifies_fresh_residual_without_changing_physical_data(self):
        """Use the native residual and retain each physical contact anchor."""
        module = self.module()
        batch, _, _ = equilibrium_data.build_query(self.records[1], Step(None), dtype=torch.float64)
        self.addCleanup(batch.release)
        batch.V[:, 0] = 1e-4
        batch.X_prev = batch.X - batch.V
        Step(None).prepare(batch, batch.active)
        fixed = {name: getattr(batch, name).clone() for name in ("X", "X_prev", "V", "Y", "C_prev")}
        anchors = batch.pairs.anchor.clone()
        target, report = module.solve_incremental(batch, tolerance=1e-9)
        self.assertTrue(report["success"], report)
        _, gradient = physics.energy_and_grad(batch, target)
        self.assertLess(float(gradient.norm()), 1e-9)
        self.assertGreater(float((target - batch.Y).norm()), 1e-6)
        for name, expected in fixed.items():
            self.assertTrue(torch.equal(getattr(batch, name), expected), name)
        self.assertTrue(torch.equal(batch.pairs.anchor, anchors))
        _, rejected = module.solve_incremental(batch, tolerance=1e-9, max_iterations=0)
        self.assertFalse(rejected["success"])
        self.assertGreater(rejected["residual"], rejected["tolerance"])

    def test_all_body_and_single_body_predictors_share_one_objective(self):
        """Activate all predictors by default and keep pins fixed."""
        module = self.module()
        state = self.state()
        all_batch, target, _ = module.build_incremental_query(
            state, Step(None), dtype=torch.float64, query_kind="predictor"
        )
        one, target_one, _ = module.build_incremental_query(
            state, Step(None), dtype=torch.float64, query_kind="predictor", active_body=0
        )
        self.addCleanup(all_batch.release)
        self.addCleanup(one.release)
        self.assertTrue(torch.equal(all_batch.x, all_batch.Y))
        self.assertTrue(torch.equal(target, target_one))
        selected = one.corner_obj == 0
        self.assertTrue(torch.equal(one.x[selected], one.Y[selected]))
        self.assertTrue(torch.equal(one.x[~selected], target[~selected]))
        self.assertTrue(torch.equal(one.x[one.pinned], one.X[one.pinned]))
        for name in ("X", "X_prev", "V", "Y", "C_prev"):
            self.assertTrue(torch.equal(getattr(all_batch, name), getattr(one, name)), name)
        self.assertTrue(torch.equal(all_batch.pairs.anchor, one.pairs.anchor))

    def test_coherent_queries_preserve_translation_and_rotation_geometry(self):
        """Keep tangent modes zero and rigid rotation distances unchanged."""
        module = self.module()
        state = self.state([self.records[1]])
        for mode in ("tangent", "rotation"):
            batch, target, _ = module.build_incremental_query(
                state,
                Step(None),
                dtype=torch.float64,
                query_kind="perturbed",
                perturbation_mode=mode,
                perturbation_rms=1e-4,
                seed=601100,
            )
            self.addCleanup(batch.release)
            displacement = batch.x - target
            self.assertAlmostEqual(float(displacement.square().sum(-1).mean().sqrt()), 1e-4, places=12)
            if mode == "tangent":
                self.assertLess(float(hx.modes(displacement[batch.cells], batch.hc).abs().max()), 1e-14)
                self.assertLess(float(displacement[:, 1].abs().max()), 1e-14)
            else:
                before = (target[:, None] - target[None, :]).norm(dim=-1)
                after = (batch.x[:, None] - batch.x[None, :]).norm(dim=-1)
                torch.testing.assert_close(after, before, rtol=1e-12, atol=1e-12)

    def test_history_uses_native_gradient_at_prior_candidate(self):
        """Build history from a valid prior query of the same objective."""
        module = self.module()
        step = Step(None)
        step.gradient_input = "local"
        batch, _, metadata = module.build_incremental_query(
            self.state(), step, dtype=torch.float64, query_kind="predictor", history=True
        )
        self.addCleanup(batch.release)
        prior = metadata["history_candidate"]
        _, gradient = physics.energy_and_grad(batch, prior)
        torch.testing.assert_close(batch.hist_grad, 2 * hx.modes(gradient[batch.cells], batch.hc))
        torch.testing.assert_close(batch.hist_update, hx.modes((batch.x - prior)[batch.cells], batch.hc))
        self.assertTrue(bool(batch.hist_valid.all()))

    def test_corrupt_target_fails_native_certification(self):
        """Reject a stored target that no longer solves its physical state."""
        module = self.module()
        state = self.state([self.records[1]])
        state["bodies"][0]["target"][0, 1] += 0.001
        with self.assertRaises(equilibrium_data.EquilibriumSolveError):
            module.build_incremental_query(state, Step(None), dtype=torch.float64)

    def test_float32_reports_rounding_without_exact_certification(self):
        """Report the fresh rounded residual without labeling it exact."""
        module = self.module()
        batch, target, metadata = module.build_incremental_query(self.state(), Step(None), dtype=torch.float32)
        self.addCleanup(batch.release)
        _, gradient = physics.energy_and_grad(batch, target)
        self.assertIsNone(metadata["certified_float64"])
        torch.testing.assert_close(torch.tensor(metadata["target_native_residual"]), physics.residual(gradient, batch))

    def test_generation_retains_rejections_without_replacement(self):
        """Keep rejected attempts and paired sources in the manifest."""
        module = self.module()
        groups = [{"records": self.records[1:] * (count // 2)} for count in (2, 4, 8)]
        states, manifest = module.generate_split(
            self.records, groups, split="train", count=4, seed=601200, max_iterations=0
        )
        self.assertEqual(len(manifest["attempts"]), 4)
        self.assertEqual(len(states), 2)
        self.assertEqual(len(manifest["rejected"]), 2)
        json.dumps(manifest)
        self.assertEqual(states[0]["pair_id"], states[1]["pair_id"])
        self.assertEqual(states[0]["records"], states[1]["records"])
        torch.testing.assert_close(states[0]["bodies"][0]["V"], -states[1]["bodies"][0]["V"], rtol=0, atol=0)
        self.assertEqual(
            {row["id"] for row in manifest["attempts"]}, {"train:0:+1", "train:0:-1", "train:1:+1", "train:1:-1"}
        )
        for rejected in manifest["rejected"]:
            self.assertTrue(any(not certificate["success"] for certificate in rejected["body_certificates"]))


if __name__ == "__main__":
    unittest.main()
