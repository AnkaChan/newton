# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Learning-rate warm-up (2026-10-07): `train.learning_rate` rises linearly from 0.1 x the epoch's cosine rate to
that rate over the run's first `lr_warmup_updates` updates; the default 0 is the cosine schedule alone."""

import itertools
import json
import math
import unittest

from experiments.lido.config import TrainConfig
from experiments.lido.train import cosine_lr, learning_rate, warmup_factor


class TestWarmup(unittest.TestCase):
    def test_off_by_default_is_the_cosine_schedule(self):
        cfg = TrainConfig(max_epochs=10)
        self.assertEqual(cfg.lr_warmup_updates, 0)
        for epoch in (1, 3, 10, 12):
            for updates in (0, 1, 500):
                self.assertEqual(warmup_factor(updates, cfg), 1.0)
                self.assertEqual(learning_rate(epoch, updates, cfg), cosine_lr(epoch, cfg))

    def test_linear_rise_then_the_cosine_value(self):
        cfg = TrainConfig(max_epochs=10, lr_warmup_updates=200, learning_rate=1e-4, lr_final=2.5e-5)
        lr1 = cosine_lr(1, cfg)
        self.assertAlmostEqual(learning_rate(1, 0, cfg), 0.1 * lr1)  # update 0
        self.assertAlmostEqual(learning_rate(1, 100, cfg), 0.55 * lr1)
        self.assertEqual(learning_rate(1, 200, cfg), lr1)  # the end of the warm-up
        self.assertEqual(learning_rate(1, 201, cfg), lr1)
        values = [learning_rate(1, u, cfg) for u in range(201)]
        self.assertTrue(all(b > a for a, b in itertools.pairwise(values)))
        # the warm-up counts the run's updates, so it can span epochs; afterwards the epoch's cosine value
        self.assertAlmostEqual(learning_rate(2, 50, cfg), 0.325 * cosine_lr(2, cfg))
        self.assertEqual(learning_rate(2, 200, cfg), cosine_lr(2, cfg))
        self.assertEqual(learning_rate(5, 10_000, cfg), cosine_lr(5, cfg))
        self.assertLess(cosine_lr(5, cfg), cosine_lr(2, cfg))

    def test_schedule_start_epoch_anchors_the_cosine(self):
        """`schedule_start_epoch` (2026-10-07): the rate stays at learning_rate before the start, the cosine begins
        there without a jump and reaches lr_final at start + schedule_epochs - 1; the default 1 is the old schedule."""
        base = TrainConfig(max_epochs=100_000, learning_rate=1.4e-4, lr_final=2.5e-5)
        self.assertEqual(base.schedule_start_epoch, 1)
        self.assertAlmostEqual(cosine_lr(12, base), 1.4e-4, places=7)  # the v8 schedule before the switch
        cfg = TrainConfig(
            max_epochs=100_000, learning_rate=1.4e-4, lr_final=1e-6, schedule_epochs=30, schedule_start_epoch=13
        )
        for epoch in (1, 12, 13):
            self.assertEqual(cosine_lr(epoch, cfg), 1.4e-4)
        self.assertLess(cosine_lr(14, cfg), 1.4e-4)
        t = 14 / 29  # epoch 27 of the 29 intervals between the start (13) and the end (42)
        self.assertAlmostEqual(
            cosine_lr(27, cfg), 1e-6 + 0.5 * (1.4e-4 - 1e-6) * (1 + math.cos(math.pi * t)), places=12
        )
        self.assertAlmostEqual(cosine_lr(42, cfg), 1e-6)
        self.assertAlmostEqual(cosine_lr(60, cfg), 1e-6)
        values = [cosine_lr(e, cfg) for e in range(13, 43)]
        self.assertTrue(all(b < a for a, b in itertools.pairwise(values)))
        old = TrainConfig(max_epochs=10, learning_rate=1e-4, lr_final=2.5e-5)
        anchored = TrainConfig(max_epochs=10, learning_rate=1e-4, lr_final=2.5e-5, schedule_start_epoch=1)
        for e in range(1, 12):
            self.assertEqual(cosine_lr(e, old), cosine_lr(e, anchored))

    def test_config_round_trip(self):
        d = json.loads(json.dumps(TrainConfig(lr_warmup_updates=300).to_dict()))
        self.assertEqual(TrainConfig.from_dict(d).lr_warmup_updates, 300)


if __name__ == "__main__":
    unittest.main()
