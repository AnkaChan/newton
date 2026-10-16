# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check S0 query integration on independent CPU development bodies."""

import unittest
from unittest.mock import patch

import torch

from experiments.lido import hex as hx
from experiments.lido import physics
from experiments.lido.step import Step, translation_options
from experiments.lido.tests.test_body_contact import two_boxes
from experiments.lido.tests.test_free_body import free_batch
from experiments.lido.tests.test_rest_contact_translation import learned_net


class TestProposalStep(unittest.TestCase):
    def make(self, coupled=False, physical=False):
        net, cfg = learned_net()
        if coupled:
            batch = two_boxes(gap=0.4)
        else:
            _, batch = free_batch(0, None)
        self.addCleanup(batch.release)
        step = Step(
            net, **translation_options(cfg), bounded_proposal_check=True, physical_translation_correction=physical
        )
        step.prepare(batch, batch.active)
        return step, batch

    def test_acceptance_refreshes_state_and_records_actual_history(self):
        step, batch = self.make()
        batch.x[:, 0] -= 0.3
        batch.E, batch.gX = physics.energy_and_grad(batch, batch.x)
        energy_before = batch.E.clone()
        input_gradient = step.fusion.project_gradient(batch, batch.gX).clone()
        initial, anchors = batch.x.clone(), batch.pairs.anchor.clone()
        with torch.no_grad():
            result = step.query(batch)
            step.commit(batch, result)
        self.assertTrue(result.scene_accepted)
        self.assertTrue(step.last_diagnostics["proposal_check"]["accepted"])
        torch.testing.assert_close(batch.hist_update, hx.modes((batch.x - initial)[batch.cells], batch.hc))
        torch.testing.assert_close(batch.hist_grad, input_gradient)
        energy, gradient = physics.energy_and_grad(batch, batch.x)
        torch.testing.assert_close(batch.E, energy)
        torch.testing.assert_close(batch.gX, gradient)
        self.assertTrue(torch.equal(batch.pairs.anchor, anchors))
        self.assertLess(float(batch.E.sum()), float(energy_before.sum()))

    def test_failed_search_preserves_whole_scene_and_history(self):
        step, batch = self.make(coupled=True)
        # A forced all-fail result tests commit behavior after the helper's
        # separately checked search. Both coupled bodies must retain history.
        from experiments.lido.proposal_check import ProposalCheckResult

        before = {
            name: getattr(batch, name).clone() for name in ("x", "E", "gX", "hist_update", "hist_grad", "hist_valid")
        }
        failure = ProposalCheckResult(batch.x.clone(), False, None, 1.0, None, (), "proposal_search_nonconverged")
        with patch("experiments.lido.step.check_proposal", return_value=failure), torch.no_grad():
            result = step.query(batch)
            step.commit(batch, result)
        self.assertFalse(result.scene_accepted)
        self.assertEqual(step.last_diagnostics["proposal_check"]["failure_reason"], "proposal_search_nonconverged")
        for name, value in before.items():
            self.assertTrue(torch.equal(getattr(batch, name), value), name)

    def test_nonfinite_native_gradient_rejects_accepted_scene(self):
        step, batch = self.make()
        batch.x[:, 0] -= 0.3
        batch.E, batch.gX = physics.energy_and_grad(batch, batch.x)
        before = batch.x.clone()
        native = physics.energy_and_grad

        def nonfinite_gradient(batch, candidate):
            energy, gradient = native(batch, candidate)
            gradient[0, 0] = float("nan")
            return energy, gradient

        with patch("experiments.lido.step.physics.energy_and_grad", side_effect=nonfinite_gradient), torch.no_grad():
            result = step.query(batch)
            step.commit(batch, result)
        self.assertFalse(result.scene_accepted)
        self.assertTrue(torch.equal(batch.x, before))
        self.assertIn("nonfinite", step.last_diagnostics["proposal_check"]["failure_reason"])

    def test_both_switches_keep_the_same_learned_head(self):
        step, batch = self.make(physical=True)
        batch.x[:, 0] -= 0.3
        batch.E, batch.gX = physics.energy_and_grad(batch, batch.x)
        with torch.no_grad():
            result = step.query(batch)
        self.assertTrue(result.scene_accepted)
        self.assertIn("physical_correction", step.last_diagnostics)
        self.assertIn("proposal_check", step.last_diagnostics)
        self.assertEqual(step.translation_mode, "lognorm")
        self.assertEqual(step.net.global_norm_source, "translation")

    def test_repaired_nonfinite_attempt_remains_a_benchmark_fault(self):
        from experiments.lido.bench.rest_contact_run import _query_records
        from experiments.lido.proposal_check import ProposalCheckResult, ProposalTrial

        step, batch = self.make(coupled=True)
        checked = ProposalCheckResult(
            batch.x.clone(),
            True,
            0.5,
            2.0,
            1.0,
            (ProposalTrial(1.0, None, ("nonfinite_candidate",)), ProposalTrial(0.5, 1.0, ())),
            None,
        )
        with patch("experiments.lido.step.check_proposal", return_value=checked), torch.no_grad():
            result = step.query(batch)
            step.commit(batch, result)
        self.assertTrue(result.scene_accepted)
        self.assertTrue(result.rejected_nonfinite)
        self.assertTrue(bool((batch.rejected == 1).all()))
        _, faults, attempts = _query_records(step, result, 1)
        self.assertIn("rejected_nonfinite_query", faults)
        self.assertIn("nonfinite_candidate", attempts[0]["reasons"])


if __name__ == "__main__":
    unittest.main()
