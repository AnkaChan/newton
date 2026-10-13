# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""`train.apply_overrides`: key=value overrides on a loaded config (the cooldown jobs of 2026-10-13)."""

import unittest

from experiments.lido.config import TrainConfig
from experiments.lido.train import apply_overrides


class TestApplyOverrides(unittest.TestCase):
    def test_types_and_errors(self):
        cfg = TrainConfig()
        out = apply_overrides(cfg, ["schedule_start_epoch=20", "schedule_epochs=6", "max_epochs=25", "lr_final=1e-6"])
        self.assertEqual((out.schedule_start_epoch, out.schedule_epochs, out.max_epochs), (20, 6, 25))
        self.assertEqual(out.lr_final, 1e-6)
        self.assertEqual(cfg.max_epochs, TrainConfig().max_epochs)  # the input is untouched
        self.assertEqual(apply_overrides(cfg, ['gradient_input="fusion"']).gradient_input, "fusion")
        self.assertEqual(apply_overrides(cfg, ["gradient_input=fusion"]).gradient_input, "fusion")  # bare string
        self.assertEqual(apply_overrides(cfg, ["scene_curriculum=false"]).scene_curriculum, False)
        self.assertIs(apply_overrides(cfg, []), cfg)
        with self.assertRaises(KeyError):
            apply_overrides(cfg, ["no_such_key=1"])
        with self.assertRaises(ValueError):
            apply_overrides(cfg, ["max_epochs"])


if __name__ == "__main__":
    unittest.main()
