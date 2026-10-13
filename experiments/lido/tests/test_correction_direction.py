# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""`correction_direction` (Anka, 2026-10-13, option 1): the unit direction per cell against the squashed one."""

import unittest

import torch

from experiments.lido.config import TrainConfig
from experiments.lido.network import UNIT_DIRECTION_STEP_BIAS, Net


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


if __name__ == "__main__":
    unittest.main()
