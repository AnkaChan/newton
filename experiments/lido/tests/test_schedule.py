# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The learning-rate paths of TrainConfig (Anka, 2026-10-13): constant by default, cosine on request, and the
cooldown copy that lowers the rate from a kept checkpoint."""

import unittest

from experiments.lido.config import TrainConfig
from experiments.lido.train import effective_config, schedule_lr


class TestSchedule(unittest.TestCase):
    def test_defaults_are_the_open_ended_path(self):
        cfg = TrainConfig()
        self.assertEqual(
            (cfg.lr_schedule, cfg.max_epochs, cfg.checkpoint_interval, cfg.cooldown_epochs), ("constant", 400, 20, 5)
        )
        for epoch in (1, 60, 150, 400):
            self.assertEqual(schedule_lr(epoch, cfg), cfg.learning_rate)

    def test_cosine_on_request(self):
        cfg = TrainConfig(lr_schedule="cosine", max_epochs=60, learning_rate=1.4e-4, lr_final=1e-6)
        self.assertAlmostEqual(schedule_lr(1, cfg), 1.4e-4)
        self.assertAlmostEqual(schedule_lr(60, cfg), 1e-6)
        self.assertLess(schedule_lr(30, cfg), schedule_lr(20, cfg))

    def test_cooldown_copy(self):
        cfg = TrainConfig(learning_rate=1.4e-4, lr_final=1e-6, cooldown_from_epoch=40, cooldown_epochs=5)
        eff = effective_config(cfg)
        self.assertEqual(eff.max_epochs, 45)
        self.assertAlmostEqual(schedule_lr(40, cfg), 1.4e-4)  # the full rate at the kept checkpoint's epoch
        self.assertAlmostEqual(schedule_lr(45, cfg), 1e-6)  # the floor at the end
        mid = schedule_lr(42, cfg)
        self.assertTrue(1e-6 < mid < 1.4e-4)
        self.assertEqual(effective_config(TrainConfig()).max_epochs, 400)  # no cooldown: unchanged

    def test_validation(self):
        with self.assertRaises(ValueError):
            TrainConfig(lr_schedule="linear")
        with self.assertRaises(ValueError):
            TrainConfig(cooldown_epochs=0)


if __name__ == "__main__":
    unittest.main()
