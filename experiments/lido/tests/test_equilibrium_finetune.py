# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Equilibrium supervision must reach both learned heads before fusion."""

import unittest

import torch

from experiments.lido.network import Net
from experiments.lido.step import Step
from experiments.lido.tests.test_free_body import free_batch


class TestEquilibriumProposalGraph(unittest.TestCase):
    def test_committed_chain_keeps_physical_state_and_trains_both_heads(self):
        from experiments.lido.equilibrium_finetune import train_supervised_chain

        torch.manual_seed(617)
        _, batch = free_batch(1.0, 0.0, dtype=torch.float32, y0=0.49)
        self.addCleanup(batch.release)
        net = Net(
            learned_translation=True,
            translation_mode="lognorm",
            global_norm_source="translation",
            correction_direction="global_norm",
        )
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.add_(0.02 * torch.randn_like(parameter))
        step = Step(net, translation="learned", translation_cells="all", noise_prob=0.0)
        step.prepare(batch, batch.active)
        fixed = {name: getattr(batch, name).clone() for name in ("X", "X_prev", "V", "Y", "C_prev")}
        anchors = batch.pairs.anchor.clone()
        target = batch.x.clone()
        backward_calls = []
        handle = net.translation.head.weight.register_hook(lambda gradient: backward_calls.append(gradient.clone()))
        self.addCleanup(handle.remove)
        loss, terms, rows = train_supervised_chain(step, batch, target, floor=1e-6, queries=4)
        self.assertEqual(len(backward_calls), 4)
        self.assertEqual(len(rows), 4)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(all(bool(torch.isfinite(value)) for value in terms.values()))
        self.assertGreater(float(net.correction_head.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(net.translation.head.weight.grad.abs().sum()), 0.0)
        self.assertTrue(bool(batch.hist_valid.all()))
        self.assertFalse(torch.equal(batch.x, target))
        for name, value in fixed.items():
            torch.testing.assert_close(getattr(batch, name), value, rtol=0, atol=0)
        torch.testing.assert_close(batch.pairs.anchor, anchors, rtol=0, atol=0)

    def test_identity_loss_teaches_nonzero_heads_to_stop(self):
        from experiments.lido.equilibrium_finetune import supervised_loss

        _, batch = free_batch(1.0, 0.0, dtype=torch.float32, y0=0.49)
        net = Net(
            learned_translation=True,
            translation_mode="lognorm",
            global_norm_source="translation",
            correction_direction="global_norm",
        )
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.add_(0.02 * torch.randn_like(parameter))
        step = Step(net, translation="learned", translation_cells="all", noise_prob=0.0)
        step.prepare(batch, batch.active)
        output = step.query(batch)
        terms = supervised_loss(batch, output, batch.x.detach(), floor=0.001)
        self.assertGreater(float(terms["shape"]), 0.0)
        self.assertGreater(float(terms["translation"]), 0.0)
        sum(terms.values()).backward()
        self.assertGreater(float(net.translation.head.weight.grad.abs().sum()), 0.0)

    def test_shape_and_translation_targets_keep_gradients(self):
        _, batch = free_batch(1.0, 0.0, dtype=torch.float32, y0=0.49)
        net = Net(
            **{
                "learned_translation": True,
                "translation_mode": "lognorm",
                "correction_direction": "global_norm",
                "global_norm_source": "translation",
            }
        )
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.add_(0.02 * torch.randn_like(parameter))
        step = Step(net, translation="learned", translation_cells="all", noise_prob=0.0)
        step.prepare(batch, batch.active)
        output = step.query(batch)
        self.assertIsNotNone(output.proposed_modes)
        self.assertIsNotNone(output.centroid_target)
        for value in (output.proposed_modes, output.centroid_target):
            self.assertTrue(value.requires_grad)
            grad = torch.autograd.grad(
                value.square().sum(), tuple(step.net.parameters()), retain_graph=True, allow_unused=True
            )
            self.assertGreater(sum(float(g.abs().sum()) for g in grad if g is not None), 0.0)


if __name__ == "__main__":
    unittest.main()
