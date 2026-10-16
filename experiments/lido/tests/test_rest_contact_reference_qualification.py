# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Analytical CPU checks for proposed reference qualification helpers."""

import importlib
import unittest

import numpy as np

from experiments.lido.bench.rest_contact_metrics import RestInterface
from experiments.lido.bench.rest_contact_observations import NioRestObservation
from experiments.lido.bench.rest_contact_support import RestSupportPolicy


class TestReferenceGeometry(unittest.TestCase):
    """Check known support hulls and coupled static balance."""

    def setUp(self):
        """Load the helpers and an explicit development policy."""
        self.q = importlib.import_module("experiments.lido.bench.rest_contact_reference_qualification")
        self.policy = RestSupportPolicy("development", 1e-10, 1e-20, 1e-10, 1e-20, 1e-8)

    def test_fixed_support_margin_uses_half_a_cell(self):
        """Accept the frozen margin boundary and reject a smaller margin."""
        points = np.array([[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
        result = self.q.support_hull(points, np.array([0.0, 2.0, 0.0]), h_m=2.0, policy=self.policy)
        self.assertTrue(result["nonzero_support_area"])
        self.assertTrue(result["fixed_horizontal_support_margin_passed"])
        result = self.q.support_hull(points, np.array([0.01, 2.0, 0.0]), h_m=2.0, policy=self.policy)
        self.assertFalse(result["fixed_horizontal_support_margin_passed"])

    def test_collinear_locations_do_not_supply_support_area(self):
        """Reject three points on a line."""
        result = self.q.support_hull(
            np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), np.zeros(3), h_m=0.025, policy=self.policy
        )
        self.assertFalse(result["nonzero_support_area"])

    def test_coupled_stack_loads_include_weight_above_each_foundation(self):
        """Require the bottom contact to carry both bodies, not its own weight."""
        contacts = [
            self.q.ReferenceLoadLocation("top", "bottom", (0, 1, 0), (0, 1, 0), (0, 1, 0)),
            self.q.ReferenceLoadLocation("bottom", None, (0, 0, 0), (0, 0, 0), (0, 1, 0)),
        ]
        result = self.q.nonnegative_load_balance(
            {"top": (2.0, (0, 2, 0)), "bottom": (3.0, (0, 0.5, 0))},
            contacts,
            gravity_m_s2=(0, -10, 0),
            force_tolerance_n=1e-8,
            torque_tolerance_nm=1e-8,
            optimizer_feasibility_tolerance=1e-9,
            time_limit_s=1.0,
        )
        self.assertEqual(result["status"], "feasible")
        np.testing.assert_allclose(result["hypothetical_normal_loads_n"], [20, 50])

    def test_off_center_single_contact_cannot_balance_torque(self):
        """Reject normal forces that balance gravity but leave torque."""
        result = self.q.nonnegative_load_balance(
            {"body": (1.0, (1, 1, 0))},
            [self.q.ReferenceLoadLocation("body", None, (0, 0, 0), (0, 0, 0), (0, 1, 0))],
            gravity_m_s2=(0, -10, 0),
            force_tolerance_n=1e-8,
            torque_tolerance_nm=1e-8,
            optimizer_feasibility_tolerance=1e-9,
            time_limit_s=1.0,
        )
        self.assertEqual(result["status"], "unresolved")

    def test_disjoint_bounds_prove_no_body_overlap(self):
        """Overlapping bounds stay unresolved; they do not prove mesh overlap."""
        a = np.array([[0, 0, 0], [1, 1, 1]])
        self.assertEqual(self.q.body_bounds_nonoverlap({"a": a, "b": a + np.array([0, 2, 0])})["status"], "proven")
        self.assertEqual(
            self.q.body_bounds_nonoverlap({"a": a, "b": a + np.array([0, 0.5, 0])})["status"], "unresolved"
        )

    def test_physical_feasibility_needs_no_newton_or_positive_initial_load(self):
        """Prove static gravity support from source face locations at tangency."""
        points = np.array([[-1, 0.0125, -1], [1, 0.0125, -1], [1, 0.0125, 1], [-1, 0.0125, 1]])
        rows = {
            "owner": np.zeros(4, dtype=int),
            "partner_body": np.full(4, -1),
            "kind": np.zeros(4, dtype=int),
            "valid": np.ones(4, dtype=bool),
            "gap_m": np.full(4, 0.0125),
            "radius_m": np.full(4, 0.0125),
            "sample_m": points,
            "partner_m": points - np.array([0, 0.0125, 0]),
            "normal": np.tile([0, 1, 0], (4, 1)),
            "elastic_load_n": np.zeros(4),
            "owner_face_area_m2": np.ones(4),
            "partner_face_area_m2": np.full(4, np.inf),
        }
        observation = NioRestObservation({"0": points}, rows, True, ())
        result = self.q.physical_geometry(
            observation,
            [RestInterface("0/ground", "0", None, ())],
            {"0": np.full(4, 0.25)},
            support_policy=self.policy,
            initial_clearance_tolerance_m=1e-8,
            force_tolerance_n=1e-8,
            torque_tolerance_nm=1e-8,
            optimizer_feasibility_tolerance=1e-9,
            time_limit_s=1.0,
        )
        self.assertEqual(result["status"], "feasible")
        self.assertTrue(result["solver_independent"])
        self.assertEqual(result["normal_load_feasibility"]["status"], "feasible")


class TestReferenceRepeat(unittest.TestCase):
    """Measure repeat variability without selecting a noise threshold."""

    def test_repeat_does_not_select_its_own_material_fraction(self):
        """Report unrounded differences and budget fractions; await review."""
        q = importlib.import_module("experiments.lido.bench.rest_contact_reference_qualification")

        def metric(value):
            return {
                "complete": True,
                "passed": True,
                "travel_m": {"world:0": value},
                "support_loss_s": {"0/ground": 0.0},
            }

        result = q.compare_repeat_metrics(metric(0.00001), metric(0.00002), material_budget_fraction=None)
        self.assertEqual(result["status"], "criterion_awaits_review")
        self.assertEqual(result["travel_difference_m"]["world:0"], 0.00001)
        self.assertEqual(result["max_absolute_travel_budget_fraction"], 0.16)


if __name__ == "__main__":
    unittest.main()
