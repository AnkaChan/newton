# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The loss switches of the loss ablation (Anka, 2026-10-12): the form of the main term, the divisor, the floor
multiplier inside the loss and the body weighting."""

import unittest
from types import SimpleNamespace

import torch

from experiments.lido.config import TrainConfig
from experiments.lido.validation import (
    BODY_WEIGHTS,
    LOSS_FORMS,
    LOSS_SCALES,
    body_loss_weights,
    local_objective,
    object_cell_counts,
)


class TestLossOptions(unittest.TestCase):
    def setUp(self):
        self.E_before = torch.tensor([10.0, 0.5, 100.0])
        self.E_after = torch.tensor([8.0, 0.4, 130.0])
        self.floor = torch.tensor([1.0, 1.0, 1.0])

    def test_defaults_are_the_current_loss(self):
        """Without the new arguments the value is the loss every run so far used."""
        scale = torch.maximum(self.E_before.abs(), self.floor)
        expected = torch.asinh(self.E_after / scale) + torch.asinh(torch.relu((self.E_after - self.E_before) / scale))
        torch.testing.assert_close(local_objective(self.E_after, self.E_before, self.floor), expected)

    def test_change_form(self):
        """The "change" form is zero when the energy does not move and negative when it falls; the increase penalty
        still applies when it rises."""
        same = local_objective(self.E_before, self.E_before, self.floor, form="change")
        torch.testing.assert_close(same, torch.zeros(3))
        moved = local_objective(self.E_after, self.E_before, self.floor, form="change")
        self.assertLess(float(moved[0]), 0.0)
        self.assertLess(float(moved[1]), 0.0)
        scale = 100.0
        expected_up = torch.asinh(torch.tensor(30.0 / scale)) * 2  # main term plus the bounded penalty, same argument
        torch.testing.assert_close(moved[2], expected_up)

    def test_floor_scale_mode(self):
        """With `scale_mode="floor"` the divisor ignores the start energy: a large-energy body gets a large value."""
        by_floor = local_objective(self.E_after, self.E_before, self.floor, scale_mode="floor")
        torch.testing.assert_close(
            by_floor, torch.asinh(self.E_after) + torch.asinh(torch.relu(self.E_after - self.E_before))
        )
        by_before = local_objective(self.E_after, self.E_before, self.floor)
        self.assertGreater(float(by_floor[2]), float(by_before[2]))

    def test_floor_multiplier(self):
        """`floor_scale` multiplies the floor inside the loss: a body below the scaled floor is divided by it."""
        small_after, small_before = torch.tensor([0.4]), torch.tensor([0.5])
        floor = torch.tensor([1.0])
        scaled = local_objective(small_after, small_before, floor, floor_scale=10.0)
        torch.testing.assert_close(scaled, torch.asinh(small_after / 10.0))
        unscaled = local_objective(small_after, small_before, floor)
        torch.testing.assert_close(unscaled, torch.asinh(small_after / 1.0))

    def test_invalid_options_raise(self):
        with self.assertRaises(ValueError):
            local_objective(self.E_after, self.E_before, self.floor, form="log")
        with self.assertRaises(ValueError):
            local_objective(self.E_after, self.E_before, self.floor, scale_mode="after")
        with self.assertRaises(ValueError):
            body_loss_weights(torch.ones(1), torch.ones(1, dtype=torch.bool), "volume")
        self.assertEqual(LOSS_FORMS, ("energy", "change"))
        self.assertEqual(LOSS_SCALES, ("before", "floor"))
        self.assertEqual(BODY_WEIGHTS, ("mean", "cells"))

    def test_body_weights(self):
        """ "mean": equal weights over the masked bodies; "cells": by cell count; masked-out bodies weigh 0; both sum
        to one, so the plain mean of before is the "mean" case."""
        counts = torch.tensor([3.0, 1.0, 6.0])
        mask = torch.tensor([True, True, True])
        torch.testing.assert_close(body_loss_weights(counts, mask, "mean"), torch.full((3,), 1.0 / 3))
        torch.testing.assert_close(body_loss_weights(counts, mask, "cells"), torch.tensor([0.3, 0.1, 0.6]))
        mask = torch.tensor([True, False, True])
        torch.testing.assert_close(body_loss_weights(counts, mask, "mean"), torch.tensor([0.5, 0.0, 0.5]))
        torch.testing.assert_close(body_loss_weights(counts, mask, "cells"), torch.tensor([3 / 9, 0.0, 6 / 9]))
        loss_vec = torch.tensor([1.0, 100.0, 3.0])
        plain = loss_vec[mask].mean()
        torch.testing.assert_close(
            (loss_vec.masked_fill(~mask, 0.0) * body_loss_weights(counts, mask, "mean")).sum(), plain
        )

    def test_object_cell_counts(self):
        """Every object gets the cell count of its group's grid."""
        batch = SimpleNamespace(
            O=4,
            active=torch.ones(4, dtype=torch.bool),
            groups=[
                SimpleNamespace(grid=SimpleNamespace(C=27), objects=torch.tensor([0, 2])),
                SimpleNamespace(grid=SimpleNamespace(C=64), objects=torch.tensor([1, 3])),
            ],
        )
        torch.testing.assert_close(object_cell_counts(batch), torch.tensor([27.0, 64.0, 27.0, 64.0]))

    def test_config_fields(self):
        cfg = TrainConfig()
        self.assertEqual(
            (cfg.loss_form, cfg.loss_scale, cfg.loss_floor_scale, cfg.loss_body_weight),
            ("energy", "before", 1.0, "mean"),
        )
        again = TrainConfig.from_dict({**cfg.to_dict(), "loss_form": "change", "loss_body_weight": "cells"})
        self.assertEqual((again.loss_form, again.loss_body_weight), ("change", "cells"))


if __name__ == "__main__":
    unittest.main()
