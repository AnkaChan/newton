# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ported network (chapter 5, 5.5): the module tree built on an owner module carries the legacy parameter
names, loads a legacy state dict and computes what the legacy ``Net`` computes, in every kept output form; the
feature chains equal the legacy ones; ``adapt_state_dict`` pads and drops as the legacy function did."""

import types
import unittest

import torch
from torch import nn

from experiments.lido import features as legacy_features
from experiments.lido import grid as legacy_grid
from experiments.lido.network import Net as LegacyNet
from experiments.lido.structs import Features as LegacyFeatures
from experiments.nio import features, network

TOKENS = 23


def small_config(**overrides):
    base = {
        "hidden_dim": 24,
        "num_heads": 2,
        "edge_hidden_dim": 12,
        "contact_hidden_dim": 8,
        "num_layers": 2,
        "gradient_input": "local",
        "correction_direction": "cell_norm",
        "global_norm_source": "pooled",
        "cell_norm_start": 0.005,
        "global_norm_start": 0.005,
        "translation_slots": 3,
        "translation_layers": 1,
        "contact_tokens_per_cell": 24,
    }
    base.update(overrides)
    return types.SimpleNamespace(**base)


def legacy_net(config) -> LegacyNet:
    return LegacyNet(
        width=config.hidden_dim,
        heads=config.num_heads,
        edge_hidden=config.edge_hidden_dim,
        contact_width=config.contact_hidden_dim,
        edge_network=True,
        tokens_per_cell=config.contact_tokens_per_cell,
        edge_module="a02",
        edge_encoder_layers=1,
        edge_update_hidden=96,
        num_layers=config.num_layers,
        learned_translation=True,
        translation_slots=config.translation_slots,
        translation_layers=config.translation_layers,
        translation_mode="lognorm",
        contact_fusion="add",
        gradient_input=config.gradient_input,
        correction_direction=config.correction_direction,
        global_norm_start=config.global_norm_start,
        global_norm_source=config.global_norm_source,
        cell_norm_start=config.cell_norm_start,
    )


def graph(gen, bodies=2, cells=(2, 2, 3)):
    """A cell graph of `bodies` boxes (legacy cell_graph), their body ids and random inputs."""
    edges, offsets, _rest = legacy_grid.cell_graph(
        torch.tensor([(i, j, k) for i in range(cells[0]) for j in range(cells[1]) for k in range(cells[2])]),
        cells,
        "ring1",
    )
    C = int(offsets.numel() - 1)
    all_edges, all_offsets, body = [], [torch.zeros(1, dtype=torch.long)], []
    for b in range(bodies):
        all_edges.append(edges + b * C)
        all_offsets.append(offsets[1:] + b * int(edges.shape[1]))
        body.append(torch.full((C,), b, dtype=torch.long))
    return torch.cat(all_edges, 1), torch.cat(all_offsets), torch.cat(body)


def random_inputs(gen, C, E, B, dtype=torch.float32):
    node = torch.randn(C, 142, generator=gen).to(dtype)
    edge_attr = torch.randn(E, 24, generator=gen).to(dtype)
    cond = torch.randn(B, 7, generator=gen).to(dtype)
    tokens = torch.zeros(0, TOKENS, dtype=dtype)
    token_offsets = torch.zeros(C + 1, dtype=torch.long)
    return node, edge_attr, cond, tokens, token_offsets


def randomise(module, gen, scale=0.05):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale * torch.randn(p.shape, generator=gen).to(p.dtype))


class TestNetworkTree(unittest.TestCase):
    def test_parameter_names_and_shapes_equal_the_legacy_net(self):
        for direction, source in (("cell_norm", "pooled"), ("global_norm", "pooled"), ("global_norm", "translation")):
            with self.subTest(direction=direction, source=source):
                config = small_config(correction_direction=direction, global_norm_source=source)
                owner = nn.Module()
                network.build(owner, config)
                ours = {k: tuple(v.shape) for k, v in owner.state_dict().items()}
                theirs = {k: tuple(v.shape) for k, v in legacy_net(config).state_dict().items()}
                self.assertEqual(ours, theirs)

    def test_forward_equals_the_legacy_net(self):
        gen = torch.Generator().manual_seed(0)
        for direction, source in (("cell_norm", "pooled"), ("global_norm", "pooled"), ("global_norm", "translation")):
            for dtype in (torch.float32, torch.float64):
                with self.subTest(direction=direction, source=source, dtype=dtype):
                    config = small_config(correction_direction=direction, global_norm_source=source)
                    legacy = legacy_net(config).to(dtype)
                    randomise(legacy, gen)
                    owner = nn.Module()
                    network.build(owner, config)
                    owner.to(dtype)
                    owner.load_state_dict(legacy.state_dict(), strict=True)
                    edges, offsets, body = graph(gen)
                    C, E, B = body.numel(), edges.shape[1], 2
                    node, edge_attr, cond, tokens, token_offsets = random_inputs(gen, C, E, B, dtype)
                    out = network.forward(owner, node, edge_attr, cond, tokens, token_offsets, edges, offsets, body)
                    ref = legacy(LegacyFeatures(node, edge_attr, cond, tokens, token_offsets), edges, offsets, body)
                    tol = 1e-5 if dtype == torch.float32 else 1e-12
                    self.assertLess((out.corr - ref.corr).abs().max().item(), tol)
                    self.assertLess((out.hidden - ref.hidden).abs().max().item(), tol)
                    if direction == "cell_norm":
                        self.assertLess((out.step - ref.step).abs().max().item(), tol)
                        self.assertIsNone(out.log_norm)
                    elif source == "pooled":
                        self.assertLess((out.log_norm - ref.log_norm).abs().max().item(), tol)
                    else:
                        self.assertIsNone(out.log_norm)  # the translation head fills it (5.6)

    def test_fresh_network_is_the_zero_proposal(self):
        config = small_config()
        owner = nn.Module()
        network.build(owner, config)
        gen = torch.Generator().manual_seed(1)
        edges, offsets, body = graph(gen)
        node, edge_attr, cond, tokens, token_offsets = random_inputs(gen, body.numel(), edges.shape[1], 2)
        out = network.forward(owner, node, edge_attr, cond, tokens, token_offsets, edges, offsets, body)
        self.assertEqual(out.corr.abs().max().item(), 0.0)
        self.assertTrue(torch.allclose(out.step, torch.full_like(out.step, config.cell_norm_start)))

    def test_every_parameter_receives_a_gradient_without_tokens(self):
        """DDP needs a gradient for every parameter: the contact encoder's parameters enter through 0 x their sum."""
        config = small_config()
        owner = nn.Module()
        network.build(owner, config)
        gen = torch.Generator().manual_seed(2)
        randomise(owner, gen)
        edges, offsets, body = graph(gen)
        node, edge_attr, cond, tokens, token_offsets = random_inputs(gen, body.numel(), edges.shape[1], 2)
        out = network.forward(owner, node, edge_attr, cond, tokens, token_offsets, edges, offsets, body)
        (out.corr.square().sum() + out.step.sum()).backward()
        missing = [n for n, p in owner.named_parameters() if p.grad is None and not n.startswith("translation.")]
        self.assertEqual(missing, [])

    def test_contact_encoder_pools_tokens_with_its_two_heads(self):
        """Tokens through the fixed two-head encoder (an even width): finite [C, 17], a zero row for a cell without
        tokens and the token count over `tokens_per_cell` in the last column (review round 1 of PR #11)."""
        encoder = network.ContactEncoder(8, tokens_per_cell=24)
        gen = torch.Generator().manual_seed(5)
        tokens = torch.randn(5, TOKENS, generator=gen)
        offsets = torch.tensor([0, 2, 2, 5])  # cell 0: two tokens, cell 1: none, cell 2: three
        out = encoder(tokens, offsets)
        self.assertEqual(tuple(out.shape), (3, 17))
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertEqual(out[1].abs().max().item(), 0.0)
        self.assertTrue(torch.allclose(out[:, 16], torch.tensor([2.0 / 24.0, 0.0, 3.0 / 24.0])))


class TestFeatures(unittest.TestCase):
    def test_node_and_edge_chains_equal_the_legacy_ones(self):
        gen = torch.Generator().manual_seed(3)
        edges, _offsets, body = graph(gen)
        C, E, B = body.numel(), edges.shape[1], 2
        R = torch.linalg.qr(torch.randn(C, 3, 3, generator=gen))[0]
        m_c, m_Y, m_prev, g_m, hist_grad, hist_update = (torch.randn(C, 7, 3, generator=gen) for _ in range(6))
        hist_valid = torch.tensor([True, False])
        flags = (torch.rand(C, 14, generator=gen) < 0.3).float()
        cells = torch.bincount(body, minlength=B).to(torch.float32)
        ours = features.node_features(R, m_c, m_Y, m_prev, g_m, hist_grad, hist_update, hist_valid, flags, body, cells)
        theirs = legacy_features.node_features(
            R, m_c, m_Y, m_prev, g_m, hist_grad, hist_update, hist_valid, flags, body, B
        )
        self.assertEqual(tuple(ours.shape), (C, 142))
        self.assertLess((ours - theirs).abs().max().item(), 1e-6)
        edge_rest = torch.randn(E, 3, generator=gen)
        F_c = torch.randn(C, 3, 3, generator=gen)
        centre = torch.randn(C, 3, generator=gen)
        edge_attr = features.edge_features(edges, edge_rest, R, F_c, centre)
        ref, sender = legacy_features.edge_features(edges, edge_rest, R, F_c, centre)
        self.assertIsNone(sender)
        self.assertEqual(tuple(edge_attr.shape), (E, 24))
        self.assertLess((edge_attr - ref).abs().max().item(), 1e-6)

    def test_cleared_history_gives_zero_history_blocks(self):
        gen = torch.Generator().manual_seed(4)
        _edges, _offsets, body = graph(gen, bodies=1)
        C = body.numel()
        R = torch.eye(3).expand(C, 3, 3)
        m = torch.randn(C, 7, 3, generator=gen)
        zeros = torch.zeros(C, 7, 3)
        cells = torch.tensor([float(C)])
        node = features.node_features(
            R, m, m, m, m, zeros, zeros, torch.tensor([False]), torch.zeros(C, 14), body, cells
        )
        self.assertEqual(node[:, 84:126].abs().max().item(), 0.0)
        self.assertEqual(node[:, 141].max().item(), 0.0)
        self.assertTrue(torch.isfinite(node).all())


class TestAdaptStateDict(unittest.TestCase):
    def test_pads_old_token_columns_and_drops_a_readout_of_another_width(self):
        config = small_config()
        owner = nn.Module()
        network.build(owner, config)
        saved = {k: v.clone() for k, v in owner.state_dict().items()}
        key = "contact_encoder.token_encoder.0.weight"
        saved[key] = saved[key][:, :19] + 1.0
        saved["translation.head.weight"] = torch.zeros(3, config.hidden_dim)  # an "absolute" read-out
        saved["translation.head.bias"] = torch.zeros(3)
        state, missing = network.adapt_state_dict(saved, owner)
        self.assertEqual(tuple(state[key].shape), (config.contact_hidden_dim, TOKENS))
        self.assertEqual(state[key][:, 19:].abs().max().item(), 0.0)
        self.assertEqual(missing, ["translation.head.bias", "translation.head.weight"])
        owner.load_state_dict(state, strict=True)

    def test_more_saved_token_columns_than_the_model_is_an_error(self):
        owner = nn.Module()
        network.build(owner, small_config())
        saved = dict(owner.state_dict())
        key = "contact_encoder.token_encoder.0.weight"
        saved[key] = torch.zeros(saved[key].shape[0], TOKENS + 1)
        with self.assertRaises(ValueError):
            network.adapt_state_dict(saved, owner)


if __name__ == "__main__":
    unittest.main()
