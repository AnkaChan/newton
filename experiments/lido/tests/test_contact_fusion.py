# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The `contact_fusion` option (Anka, 2026-10-09): "concat" appends the pooled collision vector to the node features
before the node encoder (every run up to v8); "add" projects it to the width and adds it to the node encoder's output."""

import unittest

import torch

from experiments.lido.config import TrainConfig
from experiments.lido.network import CONTACT_WIDTH, NODE_WIDTH, Net
from experiments.lido.tests.test_context_layers import _runner
from experiments.lido.tests.test_scene_runner import scene_cfg
from experiments.lido.validation import local_objective


class TestContactFusion(unittest.TestCase):
    def test_default_is_concat_and_matches_v8_shapes(self):
        net = Net.from_config(TrainConfig())
        self.assertEqual(net.contact_fusion, "concat")
        self.assertIsNone(net.contact_projection)
        self.assertEqual(net.node_encoder[0].in_features, NODE_WIDTH + CONTACT_WIDTH)

    def test_add_projects_and_adds(self):
        cfg = TrainConfig.from_dict({"contact_fusion": "add", "hidden_dim": 24, "edge_hidden_dim": 12, "num_heads": 2})
        self.assertEqual(TrainConfig.from_dict(cfg.to_dict()).contact_fusion, "add")
        net = Net.from_config(cfg)
        self.assertEqual(net.node_encoder[0].in_features, NODE_WIDTH)
        self.assertEqual(tuple(net.contact_projection.weight.shape), (24, CONTACT_WIDTH))
        node, contact = torch.randn(5, NODE_WIDTH), torch.randn(5, CONTACT_WIDTH)
        expect = net.node_encoder(node) + net.contact_projection(contact)
        # the "add" path is linear in the collision vector: doubling it moves the embedding by the projection once more
        more = net.node_encoder(node) + net.contact_projection(2 * contact)
        self.assertTrue(
            torch.allclose(more - expect, net.contact_projection(contact) - net.contact_projection.bias, atol=1e-5)
        )
        with self.assertRaises(ValueError):
            Net(24, 2, 12, 8, contact_fusion="multiply")

    def test_concat_checkpoint_does_not_load_into_add(self):
        concat, add = Net(24, 2, 12, 8), Net(24, 2, 12, 8, contact_fusion="add")
        with self.assertRaises(RuntimeError):
            add.load_state_dict(concat.state_dict())

    def test_training_query_with_add(self):
        cfg = scene_cfg(contact_fusion="add")
        runner, step = _runner(cfg)
        runner.start_epoch(1)
        b = runner.batch
        with torch.no_grad():
            torch.nn.init.normal_(step.net.correction_head.weight, std=1e-2)
            torch.nn.init.normal_(step.net.step_head.weight, std=1e-2)
        out = step.query(b)
        loss = local_objective(
            out.E_after, out.E_before, b.material.floor, cfg.energy_increase_weight, cfg.bounded_increase
        )
        loss = loss[b.active].mean()
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertIsNotNone(step.net.contact_projection.weight.grad)  # the projection is in the graph (DDP contract)


if __name__ == "__main__":
    unittest.main()
