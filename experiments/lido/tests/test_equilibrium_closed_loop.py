# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent closed-loop checks must expose motion and failed proposals."""

import copy
import importlib
import unittest

import torch

from experiments.lido import equilibrium_trajectory_data as data
from experiments.lido import physics
from experiments.lido.network import Net
from experiments.lido.step import Step


class TestEquilibriumClosedLoop(unittest.TestCase):
    def setUp(self):
        previous = physics.DETERMINISTIC
        threads = torch.get_num_threads()
        physics.DETERMINISTIC = True
        torch.set_num_threads(1)
        self.addCleanup(setattr, physics, "DETERMINISTIC", previous)
        self.addCleanup(torch.set_num_threads, threads)
        torch.manual_seed(901017)

    def module(self):
        return importlib.import_module("experiments.lido.equilibrium_closed_loop")

    def fixture(self):
        spec = data.TrajectorySpec(seed=901017, cell_counts=(1, 1, 1), start="undeformed")
        batch, _ = data.build_initial(spec, dtype=torch.float32)
        self.addCleanup(batch.release)
        batch.V[:, 0] = 0.01
        batch.X_prev = batch.X - batch.V
        Step(None).prepare(batch, batch.active)
        record = data.capture_observation(batch, spec, split="heldout", driver="primary", physical_step=1)
        net = Net(width=24, heads=2, edge_hidden=8, contact_width=8)
        step = Step(net, noise_prob=0)
        return step, record

    def test_same_start_and_native_physical_advance(self):
        module = self.module()
        step, record = self.fixture()
        first = module.run_rollout(step, record, steps=2, queries=2)
        second = module.run_rollout(Step(copy.deepcopy(step.net), noise_prob=0), record, steps=2, queries=2)
        self.assertEqual(first["initial_sha256"], second["initial_sha256"])
        self.assertEqual(first["initial"], second["initial"])
        self.assertEqual(
            [{key: value for key, value in row.items() if key != "solver_ms"} for row in first["steps"]],
            [{key: value for key, value in row.items() if key != "solver_ms"} for row in second["steps"]],
        )
        self.assertEqual(first["completed_steps"], 2)
        self.assertEqual(len(first["queries"]), 4)
        self.assertGreater(first["steps"][0]["com_m"][0][0], first["initial"]["com_m"][0][0])
        for prior, current in zip([first["initial"], *first["steps"][:-1]], first["steps"], strict=True):
            expected = [
                (b - a) / record["spec"]["dt"] for a, b in zip(prior["com_m"][0], current["com_m"][0], strict=True)
            ]
            torch.testing.assert_close(
                torch.tensor(current["velocity_com_m_s"][0]), torch.tensor(expected), atol=2e-6, rtol=2e-5
            )

    def test_nonfinite_proposal_retains_rejection_and_missing_plan(self):
        module = self.module()
        step, record = self.fixture()
        with torch.no_grad():
            step.net.correction_head.weight.fill_(float("nan"))
        result = module.run_rollout(step, record, steps=2, queries=2)
        self.assertEqual(result["status"], "nonfinite_proposal")
        self.assertEqual(result["completed_steps"], 0)
        self.assertEqual(len(result["queries"]), 1)
        self.assertFalse(result["queries"][0]["proposal"]["finite"])
        self.assertGreater(sum(result["queries"][0]["committed_rejections_by_body"]), 0)
        self.assertEqual(result["missing_queries"], 3)
        self.assertEqual(result["missing_steps"], 2)

    def test_planned_missing_start_is_not_dropped(self):
        module = self.module()
        _, record = self.fixture()
        missing = copy.deepcopy(record["spec"])
        missing["seed"] += 1
        dataset = {
            "heldout": [],
            "rejected": [record],
            "manifest": {
                "plan": {
                    "draws": [
                        {"split": "heldout", "spec": record["spec"]},
                        {"split": "heldout", "spec": missing},
                    ]
                }
            },
        }
        starts = module.select_initial_observations(dataset)
        self.assertEqual(len(starts), 2)
        self.assertIs(starts[0]["record"], record)
        self.assertIsNone(starts[1]["record"])


if __name__ == "__main__":
    unittest.main()
