# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import torch

from experiments.lido import pinning as P


class TestPinSelection(unittest.TestCase):
    def test_every_mode_gives_a_surface_mask(self):
        rng = np.random.default_rng(0)
        counts = (6, 4, 9)
        for mode in P.PIN_MODES:
            for _ in range(20):
                spec = P.sample_pin_spec(rng, counts, mode)
                mask, groups = P.pin_mask(spec, counts)
                self.assertTrue(bool(mask.any()), mode)
                idx = mask.nonzero()
                on_surface = (idx == 0).any(1) | (idx == torch.tensor(counts)).any(1)
                self.assertTrue(bool(on_surface.all()), mode)
                self.assertTrue(bool((groups[mask] >= 0).all()))
                self.assertTrue(bool((groups[~mask] == -1).all()))
                if mode == "two_patches":
                    self.assertTrue(bool((groups == 0).any()) and bool((groups == 1).any()))
                else:
                    self.assertFalse(bool((groups == 1).any()))

    def test_face_spec_matches_whole_face(self):
        counts = (3, 5, 7)
        mask, _ = P.pin_mask(P.face_spec("zmax_face"), counts)
        self.assertEqual(int(mask.sum()), 4 * 6)
        self.assertTrue(bool(mask[:, :, 7].all()))

    def test_trimmed_shape_keeps_present_corners_and_never_empties(self):
        rng = np.random.default_rng(1)
        counts = (4, 4, 4)
        occ = torch.zeros(counts, dtype=torch.bool)
        occ[0, 0, 0] = True  # a single voxel in one corner of the lattice
        for mode in P.PIN_MODES:
            for _ in range(10):
                spec = P.sample_pin_spec(rng, counts, mode)
                mask, groups = P.pin_mask(spec, counts, occ)
                self.assertTrue(bool(mask.any()), mode)
                self.assertTrue(bool((mask <= P.present_corners(occ, counts)).all()))
                if mode == "two_patches":
                    self.assertTrue(bool((groups == 0).any()) and bool((groups == 1).any()))

    def test_mode_weights(self):
        rng = np.random.default_rng(2)
        modes = [P.sample_pin_spec(rng, (5, 5, 5))["mode"] for _ in range(4000)]
        for mode, w in zip(P.PIN_MODES, P.PIN_MODE_WEIGHTS, strict=True):
            self.assertAlmostEqual(modes.count(mode) / 4000, w, delta=0.03)

    def test_pin_key_is_deterministic(self):
        rng = np.random.default_rng(3)
        spec = P.sample_pin_spec(rng, (4, 4, 10), "patch")
        self.assertEqual(P.pin_key(spec), P.pin_key(dict(spec)))
        self.assertEqual(P.pin_key(None), "none")


class TestManipulation(unittest.TestCase):
    def _rest(self, spec, counts):
        mask, groups = P.pin_mask(spec, counts)
        idx = mask.nonzero()
        return idx.to(torch.float64), groups[mask].to(torch.long)

    def test_speed_bound_and_hold(self):
        rng = np.random.default_rng(4)
        counts = (4, 4, 40)
        for kind in ("translate", "rotate", "separate"):
            for _ in range(20):
                spec = P.sample_pin_spec(rng, counts, "two_patches" if kind == "separate" else None)
                manip = P.sample_manipulation(rng, kind, counts, spec)
                rest, groups = self._rest(spec, counts)
                peak = 0.0
                for t in range(1, int(manip["duration"]) + 50):
                    v = P.prescribed_velocity(manip, rest, groups, float(t))
                    peak = max(peak, float(v.norm(dim=1).max()))
                self.assertLessEqual(peak, P.MAX_SPEED * 1.02, (kind, manip))
                # held after the ramp
                a = P.prescribed_pinned(manip, rest, groups, float(manip["duration"]))
                b = P.prescribed_pinned(manip, rest, groups, float(manip["duration"]) + 100.0)
                torch.testing.assert_close(a, b)

    def test_rotation_is_rigid_and_separate_moves_one_patch(self):
        rng = np.random.default_rng(5)
        counts = (6, 6, 20)
        spec = P.sample_pin_spec(rng, counts, "patch")
        manip = P.sample_manipulation(rng, "rotate", counts, spec)
        rest, groups = self._rest(spec, counts)
        if rest.shape[0] > 1:
            d0 = torch.cdist(rest, rest)
            x = P.prescribed_pinned(manip, rest, groups, 0.5 * manip["duration"])
            torch.testing.assert_close(torch.cdist(x, x), d0, atol=1e-9, rtol=0)
        spec2 = P.sample_pin_spec(rng, counts, "two_patches")
        manip2 = P.sample_manipulation(rng, "separate", counts, spec2)
        rest2, groups2 = self._rest(spec2, counts)
        x2 = P.prescribed_pinned(manip2, rest2, groups2, float(manip2["duration"]))
        torch.testing.assert_close(x2[groups2 == 0], rest2[groups2 == 0])
        axis = int(spec2["axis"])
        c0 = rest2[groups2 == 0].mean(0)[axis]
        c1_rest = rest2[groups2 == 1].mean(0)[axis]
        c1_end = x2[groups2 == 1].mean(0)[axis]
        self.assertAlmostEqual(float((c1_end - c0) / (c1_rest - c0)), manip2["factor"], places=6)

    def test_held_and_hanging_return_rest(self):
        rng = np.random.default_rng(6)
        counts = (5, 5, 5)
        spec = P.sample_pin_spec(rng, counts, "strip")
        rest, groups = self._rest(spec, counts)
        for kind in ("held", "hanging"):
            manip = P.sample_manipulation(rng, kind, counts, spec)
            torch.testing.assert_close(P.prescribed_pinned(manip, rest, groups, 123.0), rest)
        self.assertIsNotNone(P.hanging_face(spec))


if __name__ == "__main__":
    unittest.main()
