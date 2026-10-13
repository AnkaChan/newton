# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""`correction_direction` (Anka, 2026-10-13, option 1): the unit direction per cell against the squashed one."""

import math
import unittest

import torch

from experiments.lido.config import TrainConfig
from experiments.lido.network import UNIT_DIRECTION_STEP_BIAS, Net, body_rms_normalise, segment_mean


def small(**over) -> TrainConfig:
    return TrainConfig(hidden_dim=24, edge_hidden_dim=12, num_heads=2, contact_hidden_dim=8, **over)


class TestCorrectionDirection(unittest.TestCase):
    def test_unit_has_length_one_and_squash_keeps_its_norm(self):
        raw = torch.randn(50, 21) * torch.logspace(-2, 1, 50)[:, None]
        unit = Net.from_config(small(correction_direction="unit"))
        squash = Net.from_config(small())
        n_unit = unit.correction(raw).norm(dim=-1)
        n_squash = squash.correction(raw).norm(dim=-1)
        self.assertTrue(bool((n_unit[raw.norm(dim=-1) > 0.1] > 0.999).all()), n_unit)
        self.assertTrue(bool((n_unit <= 1.0 + 1e-6).all()))
        self.assertTrue(bool((n_squash < 1.0).all()) and float(n_squash.min()) < 0.05)  # the squash carries magnitude
        torch.testing.assert_close(unit.correction(torch.zeros(3, 21)), torch.zeros(3, 21))  # defined at the zero start

    def test_fresh_unit_network_barely_moves(self):
        unit = Net.from_config(small(correction_direction="unit"))
        self.assertAlmostEqual(float(unit.step_head.bias), UNIT_DIRECTION_STEP_BIAS, places=5)
        y = torch.randn(10, 24)
        step = unit.step_cap * torch.sigmoid(unit.step_head(y)).squeeze(-1)
        self.assertTrue(bool((step < 0.01 * unit.step_cap).all()), step)
        squash = Net.from_config(small())
        self.assertEqual(float(squash.step_head.bias), 0.0)  # unchanged default

    def test_config_round_trip_and_default(self):
        self.assertEqual(TrainConfig().correction_direction, "squash")
        self.assertEqual(Net.from_config(small()).correction_direction, "squash")
        again = TrainConfig.from_dict({**small().to_dict(), "correction_direction": "unit"})
        self.assertEqual(Net.from_config(again).correction_direction, "unit")
        with self.assertRaises(ValueError):
            Net.from_config(small(correction_direction="raw"))


class TestBodyRms(unittest.TestCase):
    """`correction_direction` "body_rms" (LeCO's form, Anka 2026-10-13): the field of every body has RMS 1 and one
    log step length per body moves multiplicatively within its clamp."""

    def test_field_rms_is_one_per_body_and_relative_lengths_stay(self):
        cell_obj = torch.tensor([0] * 5 + [1] * 3)
        corr = torch.randn(8, 21) * torch.tensor([0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 0.3, 0.6])[:, None]
        out = body_rms_normalise(corr, cell_obj, 2, eps=1e-6)
        for b in (0, 1):
            rms = out[cell_obj == b].norm(dim=-1).square().mean().sqrt()
            self.assertAlmostEqual(float(rms), 1.0, places=4)
        ratio = out[1].norm() / out[0].norm()
        self.assertAlmostEqual(float(ratio), float(corr[1].norm() / corr[0].norm()), places=4)  # relative lengths kept
        torch.testing.assert_close(body_rms_normalise(torch.zeros(8, 21), cell_obj, 2, eps=1e-2), torch.zeros(8, 21))
        torch.testing.assert_close(segment_mean(torch.arange(8.0)[:, None], cell_obj, 2), torch.tensor([[2.0], [6.0]]))

    def test_scale_update_grows_shrinks_and_clamps(self):
        dyn = (0.25, 0.25, 0.5, 1e-3, 1e-2)
        cap = 0.05
        start = torch.full((3,), math.log(0.25 * cap))
        control = torch.tensor([1.0, -1.0, 0.0])
        out = Net.scale_update(start, control, cap, dyn)
        torch.testing.assert_close(out, start + torch.tensor([0.25, -0.5, 0.0]))  # growth rate, shrink rate, no change
        high = Net.scale_update(torch.full((1,), math.log(cap)), torch.tensor([1.0]), cap, dyn)
        self.assertAlmostEqual(float(high), math.log(cap), places=6)  # never above the cap
        low = Net.scale_update(torch.full((1,), math.log(1e-3 * cap)), torch.tensor([-1.0]), cap, dyn)
        self.assertAlmostEqual(float(low), math.log(1e-3 * cap), places=6)  # never below the floor
        state = torch.full((1,), math.log(0.25 * cap), requires_grad=True)
        self.assertFalse(Net.scale_update(state, torch.tensor([0.5]), cap, dyn).requires_grad)  # the state is detached

    def test_network_has_the_scale_head_only_in_body_rms(self):
        net = Net.from_config(small(correction_direction="body_rms", scale_growth_rate=0.3, scale_shrink_rate=0.6))
        self.assertIsNotNone(net.scale_head)
        self.assertEqual(net.scale_dynamics[1:3], (0.3, 0.6))
        self.assertIsNone(Net.from_config(small()).scale_head)


if __name__ == "__main__":
    unittest.main()
