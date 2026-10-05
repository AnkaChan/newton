# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ported scenario schedules and metrics of `fem_accuracy` against the 2026-09-30 harness (CPU, no GPU)."""

import math
import unittest

import numpy as np
import torch

from experiments.learned_intrinsic_solver import fem_accuracy_scenarios as old
from experiments.lido import fem_accuracy as new
from experiments.lido import hex as hx
from experiments.lido.grid import Grid


class TestFemAccuracyPort(unittest.TestCase):
    def _beam(self):
        grid = Grid.build(new.CELL_COUNTS, "zmin_face", "cpu")
        rest = (grid.rest * new.CELL_SIZE).numpy().astype(np.float64)
        cells = grid.cells.numpy()
        offsets = hx.CORNER_OFFSETS.numpy() if torch.is_tensor(hx.CORNER_OFFSETS) else np.asarray(hx.CORNER_OFFSETS)
        return rest, cells, new._signs(offsets)

    def test_schedules_match_the_old_harness(self):
        rest_old = old.beam_rest()
        face_rest = old._rest_positions(rest_old)[old.far_face_indices(rest_old)]
        for name, sc in new.SCENARIOS.items():
            so = old.SCENARIOS[name]
            self.assertEqual(
                (sc.frame_count, sc.ramp_frames, sc.hold_frames, sc.motion),
                (so.frame_count, so.ramp_frames, so.hold_frames, so.motion),
            )
            self.assertEqual(sc.release_frame, so.release_frame)
            for t in (0.0, 0.5, 2.0, 5.0, 6.7, 13.0):
                d_new, p_new, v_new = sc.prescribed_far_face(face_rest, t)
                d_old, p_old, v_old = so.prescribed_far_face(rest_old, t)
                self.assertEqual(d_new, d_old, (name, t))
                if d_new:
                    np.testing.assert_allclose(p_new, p_old, atol=1e-12)
                    np.testing.assert_allclose(v_new, v_old, atol=1e-12)

    def test_metrics_match_the_old_harness_on_a_random_deformation(self):
        rest, cells, signs = self._beam()
        rng = np.random.default_rng(3)
        deformed = rest * np.array([0.9, 1.1, 1.3]) + 0.002 * rng.standard_normal(rest.shape)
        np.testing.assert_allclose(
            new.cell_volumes(deformed, cells, signs), old.cell_volumes(deformed, cells), rtol=1e-10
        )
        np.testing.assert_allclose(
            new.centre_jacobian_ratios(deformed, rest, cells, signs),
            old.centre_jacobian_ratios(deformed, rest, cells),
            rtol=1e-10,
        )
        self.assertAlmostEqual(
            new.bulk_volume_ratio(deformed, rest, cells, signs), old.bulk_volume_ratio(deformed, rest, cells), places=12
        )
        far = np.nonzero(np.isclose(rest[:, 2], new.BEAM_LENGTH))[0]
        mid = np.nonzero(np.isclose(rest[:, 2], new.BEAM_LENGTH / 2))[0]
        self.assertAlmostEqual(
            new.tip_displacement(deformed, rest, far), old.tip_displacement(deformed, rest, far), places=12
        )
        self.assertAlmostEqual(
            new.lateral_contraction(deformed, rest, mid), old.lateral_contraction(deformed, rest, mid), places=12
        )
        self.assertAlmostEqual(new.analytic_extension_tip(), old.analytic_extension_tip_displacement(), places=15)

    def test_rest_volume_and_pins(self):
        rest, cells, signs = self._beam()
        self.assertAlmostEqual(
            new.cell_volumes(rest, cells, signs).sum(), math.prod(new.CELL_COUNTS) * new.CELL_SIZE**3, places=12
        )
        mask = new.pin_mask(both_faces=True)
        self.assertEqual(int(mask.sum()), 2 * 11 * 11)
        self.assertEqual(int(new.pin_mask(both_faces=False).sum()), 11 * 11)


if __name__ == "__main__":
    unittest.main()
