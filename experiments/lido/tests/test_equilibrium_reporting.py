# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Held-out pilot results must survive the JSON write before training starts."""

import json
import unittest

import torch

from experiments.lido.equilibrium_data import EquilibriumSpec, generate_equilibrium
from experiments.lido.equilibrium_finetune import evaluate_equilibria
from experiments.lido.network import Net
from experiments.lido.step import Step


class TestEquilibriumReporting(unittest.TestCase):
    def test_heldout_history_results_are_json_serializable(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        record = generate_equilibrium(EquilibriumSpec(seed=613, kind="free", cell_counts=(1, 1, 1)))
        net = Net(
            learned_translation=True,
            translation_mode="lognorm",
            global_norm_source="translation",
            correction_direction="global_norm",
        )
        step = Step(net, translation="learned", translation_cells="all", noise_prob=0.0)
        result = evaluate_equilibria(step, [record], "cpu")
        restored = json.loads(json.dumps(result))
        self.assertEqual(len(restored["rows"]), 6)
        self.assertEqual(sum(row["history"] for row in restored["rows"]), 3)
        self.assertTrue(net.training)


if __name__ == "__main__":
    unittest.main()
