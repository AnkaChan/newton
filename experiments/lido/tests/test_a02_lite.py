# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A02 edge network with a one-linear geometry encoder and a narrow refinement MLP (Anka, 2026-10-06)."""

import copy
import unittest

import torch
from torch import nn

from experiments.lido.network import Net, adapt_state_dict
from experiments.lido.tests.test_step import make
from experiments.lido.validation import local_objective

LITE = {"edge_module": "a02", "edge_encoder_layers": 1, "edge_update_hidden": 96}


class TestA02Lite(unittest.TestCase):
    def test_modules_and_parameter_count(self):
        lite = Net(**LITE)
        full = Net(edge_module="a02")
        pair = Net(edge_module="pair")
        self.assertIsInstance(lite.edge_encoder, nn.Linear)
        self.assertEqual(lite.layers[0].edge_update[0].out_features, 96)
        self.assertEqual(full.layers[0].edge_update[0].out_features, 192)

        def n(m):
            return sum(p.numel() for p in m.parameters())

        self.assertLess(n(lite), n(full))
        # the lite edge path: 24 x 96 + 96 (encoder) + (480 x 96 + 96) + (96 x 96 + 96) (refinement)
        self.assertEqual(n(lite) - n(pair) + n(pair.pair_edge), 24 * 96 + 96 + 480 * 96 + 96 + 96 * 96 + 96)

    def test_query_runs_and_refinement_starts_as_identity(self):
        _g, b, step, _gens = make(net_kwargs=LITE, randomize=False)
        net = step.net
        upd = net.layers[0].edge_update
        self.assertEqual(float(upd[2].weight.abs().max()), 0.0)
        self.assertEqual(float(upd[2].bias.abs().max()), 0.0)
        out = step.query(b)
        self.assertTrue(torch.isfinite(out.E_after).all())
        # without the refinement the same network gives the same answer (the residual update adds zero at init)
        bare = copy.deepcopy(net)
        bare.layers[0].edge_update = None
        step.net = bare
        out2 = step.query(b)
        torch.testing.assert_close(out2.E_after, out.E_after)
        step.net = net
        loss = local_objective(out.E_after, out.E_before, b.material.floor).mean()
        loss.backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in net.parameters() if p.grad is not None), 0.0)

    def test_adapter_switches_pair_checkpoint_to_a02_lite(self):
        pair = Net(edge_module="pair")
        with torch.no_grad():
            for p in pair.parameters():
                p.add_(0.1)
        lite = Net(**LITE)
        state, missing = adapt_state_dict(pair.state_dict(), lite)
        lite.load_state_dict(state)  # strict
        self.assertFalse(any(k.startswith("pair_edge.") for k in state))
        self.assertTrue(any(k.startswith("edge_encoder.") for k in missing))
        self.assertTrue(any(".edge_update." in k for k in missing))
        # shared parameters are the checkpoint's, the edge path keeps the model's init
        torch.testing.assert_close(lite.node_encoder[0].weight, pair.node_encoder[0].weight)

    def test_adapter_narrows_a02_refinement(self):
        full = Net(edge_module="a02")
        lite = Net(**LITE)
        state, missing = adapt_state_dict(full.state_dict(), lite)
        lite.load_state_dict(state)
        self.assertTrue(any(".edge_update." in k for k in missing))  # other shape: dropped, fresh init kept
        self.assertTrue(any(k.startswith("edge_encoder.") for k in missing))  # 2-layer names vs one linear


if __name__ == "__main__":
    unittest.main()
