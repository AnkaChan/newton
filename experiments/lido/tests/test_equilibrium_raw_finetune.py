# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify raw-output supervision before direction normalization."""

import copy
import unittest
from types import SimpleNamespace

import torch

from experiments.lido import equilibrium_finetune as ft
from experiments.lido.step import Step
from experiments.lido.tests import test_equilibrium_head_finetune as head_tests


class TestRawProposalLoss(unittest.TestCase):
    def setUp(self):
        self.assertTrue(callable(getattr(ft, "raw_proposal_terms", None)), "raw output loss is missing")
        self.batch = SimpleNamespace(
            O=3,
            cell_obj=torch.tensor([0, 0, 1, 2]),
            active=torch.tensor([True, True, False]),
            free_objects=torch.tensor([True, False, True]),
            x=torch.zeros(4, 3),
        )

    def raw(self, shape=1.0, direction=1.0):
        return {
            "shape": torch.full((4, 21), shape, dtype=torch.float64, requires_grad=True),
            "translation": torch.tensor([[direction, 0, 0, 2, 3]] * 3, dtype=torch.float64, requires_grad=True),
            "translation_bodies": torch.arange(3),
        }

    def test_zero_loss_has_radial_gradient_and_fixed_teacher_scale(self):
        """Keep a radial gradient that direction normalization removes."""
        student, teacher = self.raw(2, 2), self.raw(1, 1)
        terms = ft.raw_proposal_terms(self.batch, student, teacher, zero=True)
        self.assertEqual(set(terms), {"raw_shape", "raw_direction"})
        self.assertAlmostEqual(float(terms["raw_shape"]), 4)
        self.assertAlmostEqual(float(terms["raw_direction"]), 4)
        sum(terms.values()).backward()
        self.assertGreater(float((student["shape"].grad * student["shape"]).sum()), 0)
        self.assertIsNone(teacher["shape"].grad)
        self.assertIsNone(teacher["translation"].grad)
        self.assertEqual(float(student["translation"].grad[:, 3:].abs().sum()), 0)

    def test_body_means_and_inactive_pinned_masks(self):
        """Give each active body equal weight and exclude pinned translation."""
        student, teacher = self.raw(1, 1), self.raw(1, 1)
        with torch.no_grad():
            student["shape"][2].mul_(3)
            student["shape"][3].mul_(100)
            student["translation"][1:, :3].fill_(100)
        terms = ft.raw_proposal_terms(self.batch, student, teacher, zero=True)
        self.assertAlmostEqual(float(terms["raw_shape"]), 5)
        self.assertAlmostEqual(float(terms["raw_direction"]), 1)
        sum(terms.values()).backward()
        self.assertEqual(float(student["shape"].grad[3].abs().sum()), 0)
        self.assertEqual(float(student["translation"].grad[1:].abs().sum()), 0)

    def test_active_exact_match_and_raw_magnitude_error(self):
        """Penalize raw magnitude changes even when normalized direction agrees."""
        student, teacher = self.raw(1, 1), self.raw(1, 1)
        terms = ft.raw_proposal_terms(self.batch, student, teacher)
        self.assertEqual(float(sum(terms.values())), 0)
        with torch.no_grad():
            student["shape"].mul_(2)
            student["translation"][:, :3].mul_(2)
            student["translation"][:, 3].add_(2)
            student["translation"][:, 4].add_(3)
        terms = ft.raw_proposal_terms(self.batch, student, teacher)
        self.assertAlmostEqual(float(terms["raw_shape"]), 1)
        self.assertAlmostEqual(float(terms["raw_direction"]), 1)
        self.assertAlmostEqual(float(terms["raw_translation_log_length"]), 4)
        self.assertAlmostEqual(float(terms["raw_shape_log_length"]), 9)

    def test_teacher_zero_uses_fixed_epsilon_floor(self):
        """Keep a finite nonzero penalty when the teacher raw direction is zero."""
        student, teacher = self.raw(1e-3, 1e-3), self.raw(0, 0)
        terms = ft.raw_proposal_terms(self.batch, student, teacher, zero=True)
        self.assertAlmostEqual(float(terms["raw_shape"]), 21)
        self.assertAlmostEqual(float(terms["raw_direction"]), 1)

    def test_nonfinite_raw_values_fail_even_when_masked(self):
        """Expose a nonfinite inactive row rather than hide it behind a mask."""
        student, teacher = self.raw(), self.raw()
        with torch.no_grad():
            student["shape"][3, 0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            ft.raw_proposal_terms(self.batch, student, teacher, zero=True)

    def test_overflowing_teacher_scale_fails_before_division(self):
        """Reject a finite teacher whose squared raw norm overflows."""
        student, teacher = self.raw(), self.raw()
        teacher["shape"] = torch.full((4, 21), 1e200, dtype=torch.float64)
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            ft.raw_proposal_terms(self.batch, student, teacher, zero=True)

    def test_zero_eligibility_requires_certified_exact_first_query(self):
        """Reject later, unproved, perturbed, and partly matched groups."""
        target = self.batch.x.clone()
        good = {"query_kind": "equilibrium", "source_certified": True}
        self.assertTrue(ft.raw_zero_eligibility(self.batch, target, good, query=0)["eligible"])
        for meta, query in (
            (good, 1),
            ({**good, "source_certified": False}, 0),
            ({**good, "query_kind": "predictor"}, 0),
            ({**good, "query_kind": "perturbed"}, 0),
        ):
            self.assertFalse(ft.raw_zero_eligibility(self.batch, target, meta, query=query)["eligible"])
        self.batch.x[3, 0] = 1e-12
        self.assertFalse(ft.raw_zero_eligibility(self.batch, target, good, query=0)["eligible"])

    def test_source_certification_requires_every_body(self):
        """Reject a mixed or incremental group with one uncertified target."""
        self.assertTrue(ft.source_target_certified({"certificate": {"certified": True}}, "single"))
        self.assertFalse(ft.source_target_certified({"certificate": {"certified": False}}, "trajectory"))
        group = [{"certificate": {"certified": True}}, {"certificate": {"certified": False}}]
        self.assertFalse(ft.source_target_certified(group, "mixed"))
        record = {
            "certificate": {"certified_float64": True},
            "bodies": [{"certificate": {"success": True}}, {"certificate": {"success": False}}],
        }
        self.assertFalse(ft.source_target_certified(record, "incremental"))


class TestRawQueryIntegration(unittest.TestCase):
    setUp = head_tests.TestEquilibriumHeadFinetune.setUp
    network = head_tests.TestEquilibriumHeadFinetune.network
    query = head_tests.TestEquilibriumHeadFinetune.query

    def test_capture_remains_differentiable_and_cleans_up_on_exception(self):
        """Remove temporary hooks after success and an in-query exception."""
        self.assertTrue(callable(getattr(ft, "query_with_raw", None)))
        net = self.network()
        step, batch, _ = self.query(net)
        _, raw = ft.query_with_raw(step, batch)
        raw["shape"].sum().backward()
        self.assertGreater(float(net.correction_head.weight.grad.abs().sum()), 0)
        self.assertEqual(len(net.correction_head._forward_hooks), 0)
        self.assertEqual(len(net.translation.head._forward_hooks), 0)
        self.assertEqual(len(net.translation._forward_pre_hooks), 0)

        def fail(_module, _args, _output):
            raise RuntimeError("controlled query failure")

        handle = net.translation.head.register_forward_hook(fail)
        try:
            with self.assertRaisesRegex(RuntimeError, "controlled query failure"):
                ft.query_with_raw(step, batch)
            self.assertEqual(len(net.correction_head._forward_hooks), 0)
            self.assertEqual(len(net.translation.head._forward_hooks), 1)
            self.assertEqual(len(net.translation._forward_pre_hooks), 0)
        finally:
            handle.remove()

    def test_empty_translation_tokens_do_not_invent_body_rows(self):
        """Preserve an empty compact readout for a free noncontact body."""
        net = self.network()
        original, batch, _ = self.query(net)
        step = Step(net, fusion=original.fusion, translation="learned", translation_cells="contact", noise_prob=0)
        _, raw = ft.query_with_raw(step, batch)
        self.assertEqual(raw["translation"].shape, (0, 5))
        self.assertEqual(raw["translation_bodies"].numel(), 0)
        self.assertEqual(len(net.translation._forward_pre_hooks), 0)

    def test_zero_auxiliary_is_once_and_not_divided_by_chain_length(self):
        """Keep the first raw gradient at full weight for an eight-query chain."""
        self.assertTrue(callable(getattr(ft, "query_with_raw", None)))
        net = self.network()
        step, batch, target = self.query(net)
        teacher = Step(copy.deepcopy(net), translation="learned", translation_cells="all", noise_prob=0)
        _, raw = ft.query_with_raw(step, batch)
        with torch.no_grad():
            _, reference = ft.query_with_raw(teacher, batch)
        expected = torch.autograd.grad(
            10 * sum(ft.raw_proposal_terms(batch, raw, reference, zero=True).values()), net.correction_head.weight
        )[0]
        _, terms, rows = ft.train_supervised_chain(
            step,
            batch,
            target,
            floor=1e-6,
            queries=8,
            weight=0,
            source_metadata={"query_kind": "equilibrium", "source_certified": True},
            raw_zero_weight=10,
            teacher=teacher,
        )
        torch.testing.assert_close(net.correction_head.weight.grad, expected, rtol=1e-5, atol=1e-5)
        self.assertTrue(rows[0]["raw_zero"]["eligible"])
        self.assertTrue(all(not row["raw_zero"]["eligible"] for row in rows[1:]))
        self.assertIn("raw_zero_shape", terms)

    def test_nonfinite_raw_chain_retains_completed_prefix(self):
        """Keep prior chain rows when a later raw head becomes nonfinite."""

        class FailsSecondQuery(Step):
            calls = 0

            def query(self, batch):
                self.calls += 1
                if self.calls == 2:
                    with torch.no_grad():
                        self.net.correction_head.weight.fill_(float("nan"))
                return super().query(batch)

        net = self.network()
        original, batch, target = self.query(net)
        teacher = Step(copy.deepcopy(net), translation="learned", translation_cells="all", noise_prob=0)
        step = FailsSecondQuery(
            net, fusion=original.fusion, translation="learned", translation_cells="all", noise_prob=0
        )
        with self.assertRaises(ft.SupervisedChainFailure) as caught:
            ft.train_supervised_chain(
                step,
                batch,
                target,
                floor=1e-6,
                queries=3,
                raw_zero_weight=10,
                teacher=teacher,
                source_metadata={"query_kind": "equilibrium", "source_certified": True},
            )
        self.assertEqual(len(caught.exception.details["completed_prefix"]), 1)
        self.assertEqual(caught.exception.details["failed_query"]["query"], 2)
        self.assertEqual(len(net.correction_head._forward_hooks), 0)

    def test_nonfinite_weighted_auxiliary_fails_before_commit(self):
        """Reject overflow in the weighted loss before backward or commit."""
        net = self.network()
        step, batch, target = self.query(net)
        teacher = Step(copy.deepcopy(net), translation="learned", translation_cells="all", noise_prob=0)
        with self.assertRaises(ft.SupervisedChainFailure):
            ft.train_supervised_chain(
                step,
                batch,
                target,
                floor=1e-6,
                queries=1,
                raw_zero_weight=1e308,
                teacher=teacher,
                source_metadata={"query_kind": "equilibrium", "source_certified": True},
            )
        self.assertTrue(torch.equal(batch.x, target))

    def test_heldout_raw_capture_is_optional_and_has_no_training_gradient(self):
        """Report raw first-query norms only when the evaluator opts in."""
        from experiments.lido.equilibrium_data import EquilibriumSpec, generate_equilibrium

        record = generate_equilibrium(EquilibriumSpec(seed=711, kind="free", cell_counts=(1, 1, 1)))
        step = Step(self.network(), translation="learned", translation_cells="all", noise_prob=0)
        before = ft.evaluate_equilibria(step, [record], "cpu")
        self.assertTrue(all("raw_outputs" not in row for row in before["rows"]))
        after = ft.evaluate_equilibria(step, [record], "cpu", capture_raw=True)
        self.assertTrue(all("raw_outputs" in row for row in after["rows"]))
        self.assertTrue(all(parameter.grad is None for parameter in step.net.parameters()))
        self.assertEqual(len(step.net.correction_head._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
