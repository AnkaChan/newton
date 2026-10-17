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
    def test_rejected_nonfinite_proposals_cannot_pass_heldout(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        record = generate_equilibrium(EquilibriumSpec(seed=618, kind="free", cell_counts=(1, 1, 1)))
        net = Net()
        with torch.no_grad():
            net.correction_head.weight.fill_(float("nan"))
        step = Step(net, noise_prob=0.0)
        result = evaluate_equilibria(step, [record], "cpu")
        self.assertFalse(result["all_finite"])
        for row in result["rows"]:
            self.assertFalse(row["finite"])
            self.assertEqual(row["nonfinite_query_count"], 8)
            self.assertGreater(row["rejected_queries_by_body"][0], 0)

    def test_mixed_heldout_history_results_are_json_serializable(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        records = [
            generate_equilibrium(EquilibriumSpec(seed=seed, kind="free", cell_counts=(1, 1, 1), h=0.04))
            for seed in (614, 615)
        ]
        net = Net(
            learned_translation=True,
            translation_mode="lognorm",
            global_norm_source="translation",
            correction_direction="global_norm",
        )
        step = Step(net, translation="learned", translation_cells="all", noise_prob=0.0)
        result = evaluate_equilibria(step, [records], "cpu", mixed=True)
        restored = json.loads(json.dumps(result))
        self.assertEqual(len(restored["rows"]), 6)
        self.assertEqual(sum(row["history"] for row in restored["rows"]), 3)
        for row in restored["rows"]:
            self.assertEqual(row["certificate"]["body_count"], 2)
            self.assertEqual(len(row["certificate"]["target_native_residual"]), 2)
            self.assertEqual(len(row["first_update_rms_cells_by_body"]), 2)
            self.assertEqual(len(row["error_after_8_rms_cells_by_body"]), 2)
        self.assertTrue(net.training)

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
