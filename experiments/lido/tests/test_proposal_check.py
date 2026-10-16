# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU development checks for the optional S0 proposal safeguard."""

import unittest

import torch

from experiments.lido import contact, contact_kernel, physics, proposal_check
from experiments.lido.tests.test_body_contact import two_boxes


class TestProposalCheck(unittest.TestCase):
    def setUp(self):
        self.module = proposal_check
        torch.set_num_threads(1)

    def separated(self):
        batch = two_boxes(dtype=torch.float64, gap=2.0, beta=0.0, mu_f=0.0)
        self.addCleanup(batch.release)
        batch.pairs = None
        return batch

    def deformed(self, dtype=torch.float64):
        batch = two_boxes(dtype=dtype, gap=0.4, beta=0.3, mu_f=0.6)
        self.addCleanup(batch.release)
        batch.pairs = contact.detect(batch, batch.X, batch.V)
        x = batch.X.clone()
        lower, upper = batch.corner_obj == 0, batch.corner_obj == 1
        x[lower, 0] *= 1.2
        x[lower, 1] += 0.012 * x[lower, 0] * x[lower, 2]
        x[upper, 0] += 0.25
        x[upper, 1] -= 0.03
        return batch, x

    def test_halves_overshoot_and_uses_one_scale_for_all_bodies(self):
        batch = self.separated()
        base = batch.X + torch.tensor([1.0, 0.0, 0.0])
        proposed = batch.X - torch.tensor([2.0, 0.0, 0.0])
        result = self.module.check_proposal(batch, base, proposed)
        self.assertTrue(result.accepted)
        self.assertEqual(result.accepted_scale, 0.5)
        self.assertEqual([trial.scale for trial in result.trials], [1.0, 0.5])
        self.assertEqual(result.trials[0].reasons, ("no_descent",))
        torch.testing.assert_close(result.candidate, base + 0.5 * (proposed - base), rtol=0, atol=0)
        self.assertLess(result.objective_after, result.objective_before)
        self.assertEqual(result.candidate.dtype, base.dtype)

    def test_joint_descent_can_include_one_body_energy_increase(self):
        batch = self.separated()
        base = batch.X.clone()
        base[batch.corner_obj == 0, 0] += 2.0
        base[batch.corner_obj == 1, 0] += 0.25
        proposed = batch.X.clone()
        proposed[batch.corner_obj == 1, 0] += 0.5
        result = self.module.check_proposal(batch, base, proposed)
        self.assertTrue(result.accepted)
        self.assertEqual(result.accepted_scale, 1.0)
        torch.testing.assert_close(result.candidate, proposed, rtol=0, atol=0)
        self.assertGreater(float(physics.energy(batch, proposed)[1]), float(physics.energy(batch, base)[1]))

    def test_failed_search_preserves_state_and_reports_nonconvergence(self):
        batch = self.separated()
        base = batch.X.clone()
        proposed = base + torch.tensor([0.2, 0.0, 0.0])
        before = {
            name: getattr(batch, name).clone()
            for name in ("x", "X", "Y", "V", "C_prev", "hist_grad", "hist_update", "hist_valid")
        }
        result = self.module.check_proposal(batch, base, proposed)
        self.assertFalse(result.accepted)
        self.assertEqual(result.failure_reason, "proposal_search_nonconverged")
        self.assertIsNone(result.accepted_scale)
        self.assertEqual([trial.scale for trial in result.trials], [1.0, 0.5, 0.25, 0.125])
        self.assertTrue(all("no_descent" in trial.reasons for trial in result.trials))
        torch.testing.assert_close(result.candidate, base, rtol=0, atol=0)
        self.assertNotEqual(result.candidate.data_ptr(), base.data_ptr())
        for name, expected in before.items():
            torch.testing.assert_close(getattr(batch, name), expected, rtol=0, atol=0)

    def test_zero_proposal_does_not_claim_convergence(self):
        batch = self.separated()
        result = self.module.check_proposal(batch, batch.X, batch.X)
        self.assertFalse(result.accepted)
        self.assertEqual(len(result.trials), 4)
        self.assertEqual(result.failure_reason, "proposal_search_nonconverged")

    def test_repaired_inversion_keeps_invalid_trial_diagnostic(self):
        batch = self.separated()
        base = batch.X + torch.tensor([3.0, 0.0, 0.0])
        proposed = batch.X.clone()
        lower = batch.corner_obj == 0
        proposed[lower, 0] = 3.0 - proposed[lower, 0]
        result = self.module.check_proposal(batch, base, proposed)
        self.assertTrue(result.accepted)
        self.assertEqual(result.accepted_scale, 0.25)
        self.assertIn("candidate_inversion", result.trials[0].reasons)
        self.assertGreater(result.trials[0].inverted_gauss_count, 0)
        self.assertGreater(result.trials[0].inverted_center_count, 0)
        self.assertNotIn("nonfinite_candidate", result.trials[0].reasons)
        torch.testing.assert_close(result.candidate, base + 0.25 * (proposed - base), rtol=0, atol=0)

    def test_nonfinite_trials_are_preserved(self):
        batch = self.separated()
        proposed = batch.X.clone()
        proposed[0, 0] = float("nan")
        result = self.module.check_proposal(batch, batch.X, proposed)
        self.assertFalse(result.accepted)
        self.assertEqual(len(result.trials), 4)
        self.assertTrue(all("nonfinite_candidate" in trial.reasons for trial in result.trials))

    def test_gauss_inversion_is_rejected_when_cell_center_is_positive(self):
        batch = self.separated()
        base = batch.X + torch.tensor([3.0, 0.0, 0.0])
        proposed = batch.X.clone()
        proposed[0, 0] += 3.0
        result = self.module.check_proposal(batch, base, proposed)
        self.assertTrue(result.accepted)
        self.assertEqual(result.accepted_scale, 0.5)
        self.assertEqual(result.trials[0].inverted_center_count, 0)
        self.assertGreater(result.trials[0].inverted_gauss_count, 0)
        self.assertIn("candidate_inversion", result.trials[0].reasons)

    def test_computed_nonfinite_deformation_cannot_pass(self):
        batch = self.separated()
        proposed = batch.X * 1e150
        result = self.module.check_proposal(batch, batch.X, proposed)
        self.assertFalse(result.accepted)
        self.assertTrue(all("nonfinite_deformation" in trial.reasons for trial in result.trials))

    def test_nonfinite_base_is_reported_with_all_attempts(self):
        batch = self.separated()
        base = batch.X.clone()
        base[0, 0] = float("inf")
        result = self.module.check_proposal(batch, base, batch.X)
        self.assertFalse(result.accepted)
        self.assertEqual(len(result.trials), 4)
        self.assertTrue(all("nonfinite_base" in trial.reasons for trial in result.trials))

    def test_nonfinite_material_objective_cannot_pass(self):
        batch = self.separated()
        batch.material.ke[0] = float("inf")
        batch.scene.plane_present[:] = True
        batch.scene.plane_d[:] = -0.4
        batch.pairs = contact.detect(batch, batch.X, batch.V)
        result = self.module.check_proposal(batch, batch.X, batch.X + 0.01)
        self.assertFalse(result.accepted)
        self.assertTrue(all("nonfinite_base_objective" in trial.reasons for trial in result.trials))

    def test_rejects_mixed_scene_energy_units(self):
        batch = self.separated()
        batch.material.mu_norm[1] *= 2
        with self.assertRaisesRegex(ValueError, "common scene unit"):
            self.module.check_proposal(batch, batch.X, batch.X + 0.1)

    def test_pin_motion_is_rejected_for_the_whole_scene(self):
        batch = self.separated()
        batch.pinned[0] = True
        base = batch.X + torch.tensor([1.0, 0.0, 0.0])
        base[0] = batch.X[0]
        proposed = batch.X.clone()
        proposed[0, 0] += 0.1
        result = self.module.check_proposal(batch, base, proposed)
        self.assertFalse(result.accepted)
        self.assertTrue(all("pinned_corner_moved" in trial.reasons for trial in result.trials))
        torch.testing.assert_close(result.candidate, base, rtol=0, atol=0)

    def test_objective_matches_native_gradient_and_finite_differences(self):
        batch, base = self.deformed()
        objective = self.module.ProposalObjective(batch, base)
        x = base.detach().requires_grad_(True)
        value = objective.value(x)
        (actual,) = torch.autograd.grad(value, x)
        expected_value, expected_gradient = physics.energy_and_grad(batch, base)
        self.assertEqual(value.dtype, torch.float64)
        torch.testing.assert_close(value, expected_value.sum(), rtol=2e-14, atol=2e-14)
        torch.testing.assert_close(actual, expected_gradient, rtol=2e-13, atol=2e-13)
        directions = [
            torch.zeros_like(base),
            torch.randn(base.shape, dtype=base.dtype, generator=torch.Generator().manual_seed(73)),
        ]
        directions[0][batch.corner_obj == 1, 0] = 1.0
        for direction in directions:
            epsilon = 1e-5
            difference = (objective.value(base + epsilon * direction) - objective.value(base - epsilon * direction)) / (
                2 * epsilon
            )
            derivative = (expected_gradient * direction).sum()
            torch.testing.assert_close(difference, derivative, rtol=2e-7, atol=2e-7)

    def test_objective_matches_warp_contact_gradient_on_cpu(self):
        batch, base = self.deformed(dtype=torch.float32)
        objective = self.module.ProposalObjective(batch, base)
        x = base.detach().requires_grad_(True)
        (actual,) = torch.autograd.grad(objective.value(x), x)
        noncontact = physics.elastic_damping_total(batch, x).sum() + physics.inertia(batch, x).sum()
        (expected,) = torch.autograd.grad(noncontact, x)
        contact_gradient = torch.zeros_like(base)
        energy = torch.zeros(batch.O, dtype=base.dtype)
        contact_kernel.launch_contact(batch, base, batch.pairs, contact.R_SAMPLE, energy, None, contact_gradient)
        expected += contact_gradient
        self.assertLess(float((actual - expected).norm() / expected.norm()), 2e-6)

    def test_static_face_objective_matches_detached_point_gradient(self):
        batch = self.separated()
        batch.body_contact = False
        batch.material.mu_f[:] = 0.6
        batch.X[:, 1] += 0.4
        batch.Y.copy_(batch.X)
        batch.scene.faces = torch.tensor(
            [[[-1.0, 0.0, -1.0], [-1.0, 0.0, 4.0], [4.0, 0.15, 4.0], [4.0, 0.0, -1.0]]],
            dtype=torch.float64,
        )
        batch.pairs = contact.detect(batch, batch.X, batch.V)
        self.assertGreater(int((batch.pairs.partner_body == contact.PARTNER_STATIC).sum()), 0)
        base = batch.X + torch.tensor([0.25, -0.02, 0.0])
        objective = self.module.ProposalObjective(batch, base)
        x = base.detach().requires_grad_(True)
        (gradient,) = torch.autograd.grad(objective.value(x), x)
        _, native = physics.energy_and_grad(batch, base)
        torch.testing.assert_close(gradient, native, rtol=2e-13, atol=2e-13)
        direction = torch.randn(base.shape, dtype=base.dtype, generator=torch.Generator().manual_seed(73))
        epsilon = 1e-5
        difference = (objective.value(base + epsilon * direction) - objective.value(base - epsilon * direction)) / (
            2 * epsilon
        )
        torch.testing.assert_close(difference, (gradient * direction).sum(), rtol=2e-7, atol=2e-7)

    def test_search_preserves_pair_and_physical_step_anchors(self):
        batch, base = self.deformed()
        pairs = batch.pairs
        anchors = pairs.anchor.clone()
        physical_start = batch.X.clone()
        faces = pairs.partner_face.clone()
        validity = pairs.valid.clone()
        mesh_points = batch.meshes.points.clone()
        self.module.check_proposal(batch, base, batch.Y)
        self.assertIs(batch.pairs, pairs)
        for actual, expected in (
            (pairs.anchor, anchors),
            (batch.X, physical_start),
            (pairs.partner_face, faces),
            (pairs.valid, validity),
            (batch.meshes.points, mesh_points),
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
