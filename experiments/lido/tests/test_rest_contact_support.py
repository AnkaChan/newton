# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise proposed support semantics on analytical development contacts."""

import unittest

import numpy as np

from experiments.lido.bench.rest_contact_metrics import RestInterface
from experiments.lido.bench.rest_contact_observations import NioRestObservation
from experiments.lido.bench.rest_contact_support import RestSupportPolicy, classify_support

POLICY = RestSupportPolicy("synthetic_only", 1e-9, 1e-18, 1e-10, 1e-14, 1e-8)


def observation(points, *, owners=None, partners=None):
    """Create finite, loaded development rows at distinct locations."""
    points = np.asarray(points, dtype=np.float64)
    count = len(points)
    rows = {
        "owner": np.ones(count, dtype=int) if owners is None else np.asarray(owners),
        "partner_body": np.zeros(count, dtype=int) if partners is None else np.asarray(partners),
        "kind": np.full(count, 2),
        "sample": np.arange(count),
        "partner_face": np.arange(count),
        "valid": np.ones(count, dtype=bool),
        "sample_m": points.copy(),
        "partner_m": points.copy(),
        "normal": np.tile([0.0, 1.0, 0.0], (count, 1)),
        "gap_m": np.full(count, 0.01),
        "radius_m": np.full(count, 0.0125),
        "elastic_load_n": np.ones(count),
        "owner_face_area_m2": np.full(count, 0.01),
        "partner_face_area_m2": np.full(count, 0.01),
    }
    return NioRestObservation({}, rows, True, ())


class TestRestContactSupport(unittest.TestCase):
    """Keep geometric evidence separate from temporal scoring."""

    def setUp(self):
        """Use a triangle of loaded points on one expected body."""
        self.interfaces = [RestInterface("top/base", "1", "0", (0, 1, 2))]
        self.obs = observation([[0, 0, 0], [0.1, 0, 0], [0, 0, 0.1]])

    def classify(self, obs=None, interfaces=None):
        """Apply explicit synthetic geometry tolerances."""
        return classify_support(
            obs or self.obs,
            self.interfaces if interfaces is None else interfaces,
            policy=POLICY,
            h_m=0.025,
            gravity_m_s2=(0.0, -9.81, 0.0),
        )

    def test_loaded_noncollinear_locations(self):
        """Accept three distinct loaded locations on the expected support."""
        self.assertEqual(self.classify().valid, {"top/base": True})

    def test_other_body_cannot_replace_support(self):
        """Reject contacts on a different body even with identical geometry."""
        self.obs.contacts["partner_body"][:] = 2
        self.assertEqual(self.classify().valid, {"top/base": False})

    def test_reciprocal_rows(self):
        """Orient native reaction rows toward the supported child."""
        self.obs.contacts["owner"][:] = 0
        self.obs.contacts["partner_body"][:] = 1
        self.obs.contacts["normal"] *= -1
        self.assertEqual(self.classify().valid, {"top/base": True})

    def test_union_across_bridge_supports(self):
        """Apply rank to the union while requiring a location on each support."""
        self.obs.contacts["owner"][:] = 2
        self.obs.contacts["partner_body"][:] = [0, 0, 1]
        interfaces = [RestInterface("left", "2", "0", (0, 1, 2)), RestInterface("right", "2", "1", (0, 1, 2))]
        self.assertEqual(self.classify(interfaces=interfaces).valid, {"left": True, "right": True})
        self.obs.contacts["partner_body"][-1] = 0
        self.assertEqual(self.classify(interfaces=interfaces).valid, {"left": True, "right": False})

    def test_duplicate_and_collinear_points(self):
        """Reject repeated locations and collinear support unions."""
        self.obs.contacts["partner_m"][-1] = [0.05, 0, 0]
        self.assertFalse(self.classify().valid["top/base"])
        self.obs.contacts["partner_m"][-1] = [0, 0, 0]
        self.assertFalse(self.classify().valid["top/base"])

    def test_zero_load_and_excess_penetration(self):
        """Use strict positive compression and the frozen penetration limit."""
        self.obs.contacts["elastic_load_n"][:] = 0
        self.assertFalse(self.classify().valid["top/base"])
        self.obs.contacts["elastic_load_n"][:] = 1
        self.obs.contacts["gap_m"][:] = 0.0
        self.assertFalse(self.classify().valid["top/base"])

    def test_incomplete_contact_data(self):
        """Keep overflow and malformed rows unresolved instead of absent."""
        obs = NioRestObservation({}, self.obs.contacts, False, ())
        self.assertIsNone(self.classify(obs).valid["top/base"])
        self.obs.contacts.pop("elastic_load_n")
        self.assertIsNone(self.classify().valid["top/base"])

    def test_explicit_native_feature_geometry(self):
        """Use a declared native feature mask without fabricated quad areas."""
        self.obs.contacts.pop("owner_face_area_m2")
        self.obs.contacts.pop("partner_face_area_m2")
        self.obs.contacts["support_geometry_valid"] = np.ones(3, dtype=bool)
        self.assertTrue(self.classify().valid["top/base"])
        self.obs.contacts["support_geometry_valid"][0] = False
        self.assertFalse(self.classify().valid["top/base"])


if __name__ == "__main__":
    unittest.main()
