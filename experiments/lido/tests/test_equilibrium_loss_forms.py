# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the fixed V6 training losses without changing inference behavior."""

import copy
import inspect
import math
import unittest
from types import SimpleNamespace

import torch

from experiments.lido import equilibrium_finetune as ft
from experiments.lido.network import GLOBAL_NORM_EPS, body_rms_normalise
from experiments.lido.step import LOGNORM_DIRECTION_EPS, Step
from experiments.lido.tests import test_equilibrium_head_finetune as head_tests


class TestRawLossForms(unittest.TestCase):
    def setUp(self):
        self.assertIn(
            "zero_loss", inspect.signature(ft.raw_proposal_terms).parameters, "the raw-zero loss form option is missing"
        )
        self.assertIn(
            "active_loss",
            inspect.signature(ft.raw_proposal_terms).parameters,
            "the active raw loss form option is missing",
        )
        self.batch = SimpleNamespace(
            O=3,
            cell_obj=torch.tensor([0, 0, 1, 2]),
            active=torch.tensor([True, True, False]),
            free_objects=torch.tensor([True, False, True]),
            x=torch.zeros(4, 3),
        )

    def raw(self, q=1.0):
        return {
            "shape": torch.full((4, 21), q / math.sqrt(21), dtype=torch.float64, requires_grad=True),
            "translation": torch.tensor([[q, 0, 0, 2, 3]] * 3, dtype=torch.float64, requires_grad=True),
            "translation_bodies": torch.arange(3),
        }

    def test_defaults_retain_teacher_scaled_mse_and_raw_preservation(self):
        """Keep old callers on the V5 loss forms."""
        signature = inspect.signature(ft.raw_proposal_terms)
        self.assertEqual(signature.parameters["zero_loss"].default, "teacher_mse")
        self.assertEqual(signature.parameters["active_loss"].default, "raw")
        student, teacher = self.raw(2), self.raw(1)
        zero = ft.raw_proposal_terms(self.batch, student, teacher, zero=True)
        active = ft.raw_proposal_terms(self.batch, student, teacher)
        self.assertAlmostEqual(float(zero["raw_shape"].detach()), 4)
        self.assertAlmostEqual(float(zero["raw_direction"].detach()), 4)
        self.assertAlmostEqual(float(active["raw_shape"].detach()), 1)
        self.assertAlmostEqual(float(active["raw_direction"].detach()), 1)

    def test_epsilon_log_has_persistent_radial_gradient_and_exact_zero(self):
        """Keep radial pressure above epsilon and a finite zero gradient at zero."""
        for q in (1.0, 1e-3, 1e-5, 0.0):
            with self.subTest(q=q):
                student, teacher = self.raw(q), self.raw(10)
                terms = ft.raw_proposal_terms(self.batch, student, teacher, zero=True, zero_loss="epsilon_log")
                self.assertEqual(set(terms), {"raw_shape", "raw_direction"})
                for name, eps in (("raw_shape", GLOBAL_NORM_EPS), ("raw_direction", LOGNORM_DIRECTION_EPS)):
                    self.assertAlmostEqual(float(terms[name].detach()), math.log1p(q * q / eps**2), places=12)
                sum(terms.values()).backward()
                for name, eps in (("shape", GLOBAL_NORM_EPS), ("translation", LOGNORM_DIRECTION_EPS)):
                    radial = (student[name].grad * student[name]).sum()
                    self.assertAlmostEqual(float(radial.detach()), 2 * q * q / (q * q + eps**2), places=12)
                    self.assertTrue(torch.isfinite(student[name].grad).all())
                self.assertIsNone(teacher["shape"].grad)
                self.assertIsNone(teacher["translation"].grad)
                self.assertEqual(float(student["translation"].grad[:, 3:].abs().sum()), 0)

    def test_epsilon_log_body_means_masks_and_teacher_independence(self):
        """Use equal body means, include pinned shape, and exclude inactive bodies."""
        student, teacher = self.raw(), self.raw(2)
        with torch.no_grad():
            student["shape"][2] *= 3
            student["shape"][3] *= 100
            student["translation"][1:, :3] *= 100
        terms = ft.raw_proposal_terms(self.batch, student, teacher, zero=True, zero_loss="epsilon_log")
        expected = (math.log1p(1 / GLOBAL_NORM_EPS**2) + math.log1p(9 / GLOBAL_NORM_EPS**2)) / 2
        self.assertAlmostEqual(float(terms["raw_shape"].detach()), expected)
        other = ft.raw_proposal_terms(self.batch, student, self.raw(7), zero=True, zero_loss="epsilon_log")
        for name in terms:
            torch.testing.assert_close(terms[name], other[name], rtol=0, atol=0)
        sum(terms.values()).backward()
        self.assertEqual(float(student["shape"].grad[3].abs().sum()), 0)
        self.assertEqual(float(student["translation"].grad[1:].abs().sum()), 0)

    def test_normalized_active_uses_exact_body_rms_without_component_mean(self):
        """Match the existing normalization and sum all 21 shape components."""
        student, teacher = self.raw(), self.raw()
        with torch.no_grad():
            student["shape"][0] *= 2
            student["shape"][1] *= -1
            student["shape"][2] *= -1
            student["shape"][3] *= 100
            student["translation"][0, :3] *= -1
            student["translation"][1:, :3] *= 100
        terms = ft.raw_proposal_terms(self.batch, student, teacher, active_loss="normalized")
        normalized = [
            body_rms_normalise(raw["shape"], self.batch.cell_obj, 3, GLOBAL_NORM_EPS) for raw in (student, teacher)
        ]
        squared = (normalized[0] - normalized[1]).square().sum(-1)
        expected = (squared[:2].mean() + squared[2]) / 2
        torch.testing.assert_close(terms["raw_shape"], expected, rtol=0, atol=0)
        self.assertAlmostEqual(float(terms["raw_direction"].detach()), 4 / (1 + LOGNORM_DIRECTION_EPS**2))
        sum(terms.values()).backward()
        self.assertIsNone(teacher["shape"].grad)
        self.assertIsNone(teacher["translation"].grad)
        self.assertEqual(float(student["shape"].grad[3].abs().sum()), 0)
        self.assertEqual(float(student["translation"].grad[1:].abs().sum()), 0)

    def test_normalized_active_allows_large_radial_scaling_but_detects_collapse(self):
        """Distinguish harmless large-norm scaling from loss of a correction."""
        student, teacher = self.raw(3), self.raw(1)
        terms = ft.raw_proposal_terms(self.batch, student, teacher, active_loss="normalized")
        self.assertLess(float(terms["raw_shape"].detach()), 1e-10)
        self.assertLess(float(terms["raw_direction"].detach()), 1e-10)
        for q in (1.0, 1e-3):
            terms = ft.raw_proposal_terms(self.batch, self.raw(0), self.raw(q), active_loss="normalized")
            self.assertAlmostEqual(float(terms["raw_shape"].detach()), q * q / (q * q + GLOBAL_NORM_EPS**2))
            self.assertAlmostEqual(float(terms["raw_direction"].detach()), q * q / (q * q + LOGNORM_DIRECTION_EPS**2))

    def test_normalized_active_preserves_separate_log_lengths(self):
        """Keep pinned shape length while excluding pinned translation length."""
        student, teacher = self.raw(), self.raw()
        exact = ft.raw_proposal_terms(self.batch, student, teacher, active_loss="normalized")
        self.assertEqual(float(sum(exact.values()).detach()), 0)
        with torch.no_grad():
            student["translation"][0, 3] += 2
            student["translation"][1, 3] += 100
            student["translation"][:2, 4] += torch.tensor([3.0, 5.0])
            student["translation"][2, 3:] += 100
        raw = ft.raw_proposal_terms(self.batch, student, teacher)
        normalized = ft.raw_proposal_terms(self.batch, student, teacher, active_loss="normalized")
        for name, expected in (("raw_translation_log_length", 4), ("raw_shape_log_length", 17)):
            self.assertAlmostEqual(float(normalized[name].detach()), expected)
            torch.testing.assert_close(normalized[name], raw[name], rtol=0, atol=0)

    def test_new_forms_reject_nonfinite_squared_norms_and_invalid_names(self):
        """Do not hide overflow or a misspelled form behind normalization."""
        for options in ({"zero": True, "zero_loss": "epsilon_log"}, {"active_loss": "normalized"}):
            for who in ("student", "teacher"):
                with self.subTest(options=options, who=who):
                    student, teacher = self.raw(), self.raw()
                    with torch.no_grad():
                        (student if who == "student" else teacher)["shape"][3] = 1e200
                    with self.assertRaisesRegex(RuntimeError, "nonfinite"):
                        ft.raw_proposal_terms(self.batch, student, teacher, **options)
        for options in ({"zero_loss": "unknown"}, {"active_loss": "unknown"}):
            with self.assertRaises(ValueError):
                ft.raw_proposal_terms(self.batch, self.raw(), self.raw(), **options)


class TestEpsilonLogChain(unittest.TestCase):
    setUp = head_tests.TestEquilibriumHeadFinetune.setUp
    network = head_tests.TestEquilibriumHeadFinetune.network
    query = head_tests.TestEquilibriumHeadFinetune.query

    def test_chain_uses_selected_zero_form_only_once_at_full_weight(self):
        """Forward the selected loss without diluting it by eight queries."""
        self.assertIn(
            "raw_zero_loss",
            inspect.signature(ft.train_supervised_chain).parameters,
            "the chain loss form option is missing",
        )
        net = self.network()
        step, batch, target = self.query(net)
        teacher = Step(copy.deepcopy(net), translation="learned", translation_cells="all", noise_prob=0)
        _, raw = ft.query_with_raw(step, batch)
        with torch.no_grad():
            _, reference = ft.query_with_raw(teacher, batch)
        expected = torch.autograd.grad(
            10 * sum(ft.raw_proposal_terms(batch, raw, reference, zero=True, zero_loss="epsilon_log").values()),
            net.correction_head.weight,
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
            raw_zero_loss="epsilon_log",
            teacher=teacher,
        )
        torch.testing.assert_close(net.correction_head.weight.grad, expected, rtol=1e-5, atol=1e-5)
        self.assertTrue(rows[0]["raw_zero"]["eligible"])
        self.assertTrue(all(not row["raw_zero"]["eligible"] for row in rows[1:]))
        self.assertTrue(all(row["raw_zero_loss"] == "epsilon_log" for row in rows))
        self.assertIn("raw_zero_shape", terms)


if __name__ == "__main__":
    unittest.main()
