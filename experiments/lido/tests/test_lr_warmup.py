# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Learning-rate warm-up (2026-10-07): `train.learning_rate` rises linearly from 0.1 x the epoch's cosine rate to
that rate over the run's first `lr_warmup_updates` updates; the default 0 is the cosine schedule alone."""

import itertools
import json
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

    def test_config_round_trip(self):
        d = json.loads(json.dumps(TrainConfig(lr_warmup_updates=300).to_dict()))
        self.assertEqual(TrainConfig.from_dict(d).lr_warmup_updates, 300)


if __name__ == "__main__":
    unittest.main()
