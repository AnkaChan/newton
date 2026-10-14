# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""`contact_pooling` "query_slots" (Anka, 2026-10-14): k learned slot queries per cell attend to the cell's contact tokens
instead of the mean and the max. The padded (capacity) layout gives the compacted result, a fresh network's contact
vector is zero, every parameter receives a gradient with and without tokens, and the config reaches the network."""

import unittest

import torch
from torch import nn

from experiments.lido.config import TrainConfig
from experiments.lido.features import CONTACT_WIDTH, TOKEN_WIDTH
from experiments.lido.network import (
    CONTACT_POOLINGS,
    ContactEncoder,
    Net,
    query_slot_attention_pool,
    within_range_pairs,
)

torch.manual_seed(0)


def compact_tokens(lengths: list[int], seed: int = 0):
    """Random tokens for cells with the given token counts (0 allowed): (tokens [Q,23], offsets [C+1])."""
    g = torch.Generator().manual_seed(seed)
    Q = sum(lengths)
    tokens = torch.randn(Q, TOKEN_WIDTH, generator=g, dtype=torch.float64)
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.long)
    return tokens, offsets


def padded_layout(tokens, offsets, capacity: int):
    """The same tokens in the capacity layout: `capacity` rows per cell, the real ones first, padded rows zero."""
    C = offsets.numel() - 1
    lengths = offsets[1:] - offsets[:-1]
    padded = torch.zeros(C * capacity, tokens.shape[1], dtype=tokens.dtype)
    valid = torch.zeros(C * capacity, dtype=torch.bool)
    for c in range(C):
        n = int(lengths[c])
        padded[c * capacity : c * capacity + n] = tokens[offsets[c] : offsets[c] + n]
        valid[c * capacity : c * capacity + n] = True
    cell = torch.arange(C).repeat_interleave(capacity)
    pad_offsets = torch.arange(0, C * capacity + 1, capacity)
    return padded, pad_offsets, valid, cell, within_range_pairs(pad_offsets)


def random_encoder(pooling="query_slots", query_slots=4, seed=1) -> ContactEncoder:
    torch.manual_seed(seed)
    enc = ContactEncoder(16, 2, tokens_per_cell=6, pooling=pooling, query_slots=query_slots).double()
    nn.init.normal_(enc.pool_projection.weight, std=0.5)  # a non-zero read-out, so the pooling is visible
    return enc


class TestSeedAttentionPool(unittest.TestCase):
    def test_matches_a_dense_softmax_per_segment_and_masks_padded_keys(self):
        S, H, D = 3, 2, 4
        slots = torch.randn(S, H, D, dtype=torch.float64)
        k = torch.randn(7, H, D, dtype=torch.float64)
        v = torch.randn(7, H, D, dtype=torch.float64)
        seg = torch.tensor([0, 0, 0, 1, 1, 2, 2])
        out = query_slot_attention_pool(slots, k, v, seg, 3)
        self.assertEqual(tuple(out.shape), (3, S, H, D))
        for c in range(3):
            rows = (seg == c).nonzero().flatten()
            for s in range(S):
                for h in range(H):
                    sc = (k[rows, h] @ slots[s, h]) / D**0.5
                    ref = torch.softmax(sc, 0) @ v[rows, h]
                    torch.testing.assert_close(out[c, s, h], ref)
        # a masked key is excluded exactly: the same as if it were not there
        mask = torch.tensor([True, False, True, True, True, True, True])
        masked = query_slot_attention_pool(slots, k, v, seg, 3, mask=mask)
        keep = mask.nonzero().flatten()
        ref = query_slot_attention_pool(slots, k[keep], v[keep], seg[keep], 3)
        torch.testing.assert_close(masked, ref)


class TestContactEncoderSeedPooling(unittest.TestCase):
    def test_padded_layout_equals_the_compacted_one(self):
        for slots in (1, 4, 8):
            enc = random_encoder(query_slots=slots)
            tokens, offsets = compact_tokens([3, 0, 6, 1, 2])
            out = enc(tokens, offsets)
            self.assertEqual(tuple(out.shape), (5, CONTACT_WIDTH))
            padded, pad_offsets, valid, cell, attn = padded_layout(tokens, offsets, capacity=6)
            out_padded = enc(padded, pad_offsets, valid=valid, cell=cell, attn=attn)
            torch.testing.assert_close(out_padded, out, rtol=1e-10, atol=1e-10)
            self.assertTrue(torch.equal(out[1], torch.zeros(CONTACT_WIDTH, dtype=torch.float64)))  # no tokens: zero
            self.assertAlmostEqual(float(out[2, -1]), 1.0)  # count / tokens_per_cell
            self.assertFalse(torch.allclose(out[0, :-1], out[2, :-1]))

    def test_fresh_network_gives_a_zero_contact_vector(self):
        torch.manual_seed(2)
        enc = ContactEncoder(16, 2, tokens_per_cell=6, pooling="query_slots", query_slots=4).double()
        tokens, offsets = compact_tokens([3, 2])
        out = enc(tokens, offsets)
        self.assertTrue(torch.equal(out[:, :-1], torch.zeros(2, CONTACT_WIDTH - 1, dtype=torch.float64)))
        torch.testing.assert_close(out[:, -1], torch.tensor([0.5, 2 / 6], dtype=torch.float64))

    def test_slot_pooling_differs_from_mean_and_max(self):
        tokens, offsets = compact_tokens([4, 5])
        a = random_encoder("query_slots")(tokens, offsets)
        b = random_encoder("meanmax")(tokens, offsets)
        self.assertFalse(torch.allclose(a[:, :-1], b[:, :-1]))
        self.assertTrue(torch.equal(a[:, -1], b[:, -1]))  # the count channel is the same

    def test_every_parameter_receives_a_gradient_with_and_without_tokens(self):
        enc = random_encoder("query_slots")
        names = [n for n, _ in enc.named_parameters()]
        self.assertIn("query_slot_vectors", names)
        self.assertIn("query_slot_kv.weight", names)
        for lengths in ([3, 0, 2], [0, 0]):
            tokens, offsets = compact_tokens(lengths)
            enc.zero_grad()
            enc(tokens, offsets).sum().backward()
            for n, p in enc.named_parameters():
                self.assertIsNotNone(p.grad, n)
                self.assertTrue(torch.isfinite(p.grad).all(), n)

    def test_config_reaches_the_network_and_the_default_is_unchanged(self):
        self.assertEqual(TrainConfig().contact_pooling, "meanmax")
        self.assertEqual(CONTACT_POOLINGS, ("meanmax", "query_slots"))
        small = TrainConfig(hidden_dim=24, edge_hidden_dim=12, num_heads=2, contact_hidden_dim=8)
        self.assertEqual(Net.from_config(small).contact_encoder.pooling, "meanmax")
        self.assertFalse(hasattr(Net.from_config(small).contact_encoder, "query_slot_vectors"))
        cfg = TrainConfig.from_dict({**small.to_dict(), "contact_pooling": "query_slots", "contact_query_slots": 8})
        net = Net.from_config(cfg)
        self.assertEqual(net.contact_encoder.pooling, "query_slots")
        self.assertEqual(tuple(net.contact_encoder.query_slot_vectors.shape), (8, 8))
        self.assertEqual(net.contact_encoder.pool_projection.in_features, 8 * 8)
        for bad in ({"contact_pooling": "mean"}, {"contact_query_slots": 0}):
            with self.assertRaises(ValueError):
                TrainConfig(**{**small.to_dict(), **bad})


if __name__ == "__main__":
    unittest.main()
