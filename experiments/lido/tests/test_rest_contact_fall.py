# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the delegated confirmed-fall rule on development geometry only."""

import unittest

import numpy as np

from experiments.lido.bench.rest_contact_fall import RestGroundPlane, classify_falls
from experiments.lido.bench.rest_contact_metrics import RestInterface


class TestRestContactFall(unittest.TestCase):
    """Use a fixed material triangle and an independently placed body."""

    def setUp(self):
        """Create one free body above a horizontal expected support."""
        self.positions = {
            "child": np.array([[0.0, 0.1, 0.0]]),
            "base": np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.1]]),
        }
        self.masses = {"child": np.ones(1)}
        self.interfaces = [RestInterface("on_base", "child", "base", (0, 1, 2))]
        self.support_valid = {"on_base": False}
        self.frame_available = {"on_base": True}
        self.ground_planes = {}

    def classify(self):
        """Apply the rule with explicit support, frame, and ground evidence."""
        return classify_falls(
            self.positions,
            self.masses,
            self.interfaces,
            support_valid=self.support_valid,
            frame_available=self.frame_available,
            ground_planes=self.ground_planes,
            gravity_m_s2=(0.0, -9.81, 0.0),
        )

    def test_detached_above_support_is_not_confirmed_fall(self):
        """Leave early detachment to the existing support-loss measurement."""
        result = self.classify()
        self.assertFalse(result.fallen["child"])
        self.assertEqual(result.clearance_m["on_base"], 0.1)

    def test_strict_crossing_without_support_is_fall(self):
        """Require a strictly negative COM clearance, without a distance floor."""
        for height, expected in ((0.0, False), (-1.0e-12, True)):
            with self.subTest(height=height):
                self.positions["child"][0, 1] = height
                self.assertEqual(self.classify().fallen["child"], expected)

    def test_known_valid_support_prevents_fall(self):
        """Retain a valid expected support even below another support level."""
        self.positions["child"][0, 1] = -0.1
        self.support_valid["on_base"] = True
        self.assertFalse(self.classify().fallen["child"])

    def test_bridge_must_cross_every_expected_support(self):
        """Confirm a fall only after crossing both bridge supports."""
        self.positions["right"] = self.positions["base"] + [0.3, -0.2, 0.0]
        self.interfaces.append(RestInterface("on_right", "child", "right", (0, 1, 2)))
        self.support_valid["on_right"] = False
        self.frame_available["on_right"] = True
        self.positions["child"][0, 1] = -0.1
        self.assertFalse(self.classify().fallen["child"])
        self.positions["child"][0, 1] = -0.3
        self.assertTrue(self.classify().fallen["child"])

    def test_current_patch_minimum_defines_level(self):
        """Use the lowest current material point rather than the patch mean."""
        self.positions["base"][0, 1] = -0.2
        self.positions["child"][0, 1] = -0.1
        result = self.classify()
        self.assertFalse(result.fallen["child"])
        self.assertAlmostEqual(result.clearance_m["on_base"], 0.1)

    def test_actual_nodal_masses_define_com(self):
        """Use actual mass weighting to decide the side of the support."""
        self.positions["child"] = np.array([[0.0, -0.1, 0.0], [0.0, 0.1, 0.0]])
        self.masses["child"] = np.array([3.0, 1.0])
        result = self.classify()
        self.assertTrue(result.fallen["child"])
        self.assertAlmostEqual(result.clearance_m["on_base"], -0.05)

    def test_unknown_contact_or_frame_cannot_confirm_fall(self):
        """Keep missing contact and undefined frame evidence unresolved."""
        self.positions["child"][0, 1] = -0.1
        self.support_valid["on_base"] = None
        self.assertIsNone(self.classify().fallen["child"])
        self.support_valid["on_base"] = False
        self.frame_available["on_base"] = False
        self.assertIsNone(self.classify().fallen["child"])

    def test_missing_positions_cannot_confirm_fall(self):
        """Keep absent child or support coordinates unresolved."""
        for key in ("child", "base"):
            with self.subTest(key=key):
                saved = self.positions.pop(key)
                self.assertIsNone(self.classify().fallen["child"])
                self.positions[key] = saved

    def test_ground_uses_signed_plane_distance(self):
        """Use the supplied ground plane without a sample-radius offset."""
        self.interfaces = [RestInterface("ground", "child", None, ())]
        self.support_valid = {"ground": False}
        self.frame_available = {}
        self.ground_planes = {"ground": RestGroundPlane((0.0, 1.0, 0.0), 0.2)}
        result = self.classify()
        self.assertTrue(result.fallen["child"])
        self.assertAlmostEqual(result.clearance_m["ground"], -0.1)

    def test_known_support_wins_over_unknown_second_interface(self):
        """Avoid a fall label when any expected interface is known valid."""
        self.interfaces.append(RestInterface("unknown", "child", "missing", (0, 1, 2)))
        self.support_valid = {"on_base": True, "unknown": None}
        self.assertFalse(self.classify().fallen["child"])

    def test_numpy_boolean_frame_evidence(self):
        """Accept NumPy boolean evidence from geometric array operations."""
        self.frame_available["on_base"] = np.bool_(True)
        self.positions["child"][0, 1] = -0.1
        self.assertTrue(self.classify().fallen["child"])

    def test_missing_ground_plane_stays_unresolved(self):
        """Require explicit ground geometry before a below-ground decision."""
        self.interfaces = [RestInterface("ground", "child", None, ())]
        self.support_valid = {"ground": False}
        self.assertIsNone(self.classify().fallen["child"])


if __name__ == "__main__":
    unittest.main()
