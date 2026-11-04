# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ported translation head (chapter 5, decisions 78 and 82): the legacy parameter names and read-out on one
world, static shapes without compaction, and attention that stays inside a world."""

import unittest

import torch

from experiments.lido.global_translation import GlobalTranslation as LegacyHead
from experiments.nio import global_translation as gt

W, H, SLOTS, LAYERS = 24, 2, 3, 2


def randomise(module, gen, scale=0.1):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale * torch.randn(p.shape, generator=gen).to(p.dtype))


def inputs(gen, bodies, cells_per_body=4, dtype=torch.float32):
    C = bodies * cells_per_body
    hidden = torch.randn(C, W, generator=gen).to(dtype)
    kin = torch.randn(C, gt.KIN_WIDTH, generator=gen).to(dtype)
    body_kin = torch.randn(bodies, gt.BODY_KIN_WIDTH, generator=gen).to(dtype)
    hex_body = torch.arange(bodies).repeat_interleave(cells_per_body)
    return hidden, kin, hex_body, body_kin


class TestGlobalTranslation(unittest.TestCase):
    def test_parameters_and_one_world_output_equal_the_legacy_head(self):
        gen = torch.Generator().manual_seed(0)
        for norm_column in (False, True):
            with self.subTest(norm_column=norm_column):
                legacy = LegacyHead(W, H, SLOTS, LAYERS, mode="lognorm", log_norm_start=0.005, norm_column=norm_column)
                randomise(legacy, gen)
                head = gt.GlobalTranslation(W, H, SLOTS, LAYERS, log_norm_start=0.005, norm_column=norm_column)
                self.assertEqual(
                    {k: tuple(v.shape) for k, v in head.state_dict().items()},
                    {k: tuple(v.shape) for k, v in legacy.state_dict().items()},
                )
                head.load_state_dict(legacy.state_dict(), strict=True)
                hidden, kin, hex_body, body_kin = inputs(gen, bodies=3)
                free = torch.tensor([True, False, True])
                segments = gt.translation_segments(torch.zeros(3, dtype=torch.long), SLOTS)
                out = head(hidden, kin, hex_body, body_kin, free, segments)
                ref = legacy(hidden, kin, hex_body, body_kin, free)
                self.assertEqual(tuple(out.shape), (3, 4 + int(norm_column)))
                self.assertLess((out - ref).abs().max().item(), 1e-5)
                self.assertEqual(out[1, :3].abs().max().item(), 0.0)  # a pinned body: no translation

    def test_fresh_head_returns_the_zero_increment_with_the_start_length(self):
        head = gt.GlobalTranslation(W, H, SLOTS, LAYERS, log_norm_start=0.005, norm_column=True)
        gen = torch.Generator().manual_seed(1)
        hidden, kin, hex_body, body_kin = inputs(gen, bodies=2)
        out = head(
            hidden,
            kin,
            hex_body,
            body_kin,
            torch.tensor([True, True]),
            gt.translation_segments(torch.tensor([0, 1]), SLOTS),
        )
        self.assertEqual(out[:, :3].abs().max().item(), 0.0)
        self.assertTrue(torch.allclose(out[:, 3], torch.full((2,), float(torch.log(torch.tensor(0.005))))))
        self.assertTrue(torch.allclose(out[:, 4], torch.full((2,), float(torch.log(torch.tensor(0.005))))))

    def test_attention_stays_inside_a_world(self):
        """Two worlds of two bodies: every world's output equals the output of that world alone (decision 78)."""
        gen = torch.Generator().manual_seed(2)
        head = gt.GlobalTranslation(W, H, SLOTS, LAYERS, log_norm_start=0.005, norm_column=True)
        randomise(head, gen)
        hidden, kin, hex_body, body_kin = inputs(gen, bodies=4)
        free = torch.tensor([True, True, False, True])
        body_world = torch.tensor([0, 0, 1, 1])
        out = head(hidden, kin, hex_body, body_kin, free, gt.translation_segments(body_world, SLOTS))
        for world, bodies in ((0, [0, 1]), (1, [2, 3])):
            cells = torch.isin(hex_body, torch.tensor(bodies))
            local_body = hex_body[cells] - bodies[0]
            alone = head(
                hidden[cells],
                kin[cells],
                local_body,
                body_kin[bodies],
                free[bodies],
                gt.translation_segments(torch.zeros(2, dtype=torch.long), SLOTS),
            )
            self.assertLess((out[bodies] - alone).abs().max().item(), 1e-5, f"world {world}")
        # a change in world 1 leaves world 0 untouched
        hidden2 = hidden.clone()
        hidden2[hex_body >= 2] += 1.0
        out2 = head(hidden2, kin, hex_body, body_kin, free, gt.translation_segments(body_world, SLOTS))
        self.assertLess((out2[:2] - out[:2]).abs().max().item(), 1e-6)
        self.assertGreater((out2[2:] - out[2:]).abs().max().item(), 1e-4)

    def test_segment_tables_are_static_per_world(self):
        """The tables carry every shape of the forward (no nonzero): the worlds that have bodies, padded to the
        largest slot count, the flat position of every slot, the same-body and read-out masks per world."""
        segments = gt.translation_segments(torch.tensor([0, 1, 1]), SLOTS)
        self.assertEqual((segments.world_count, segments.slots_per_world), (2, 6))
        self.assertEqual(segments.body_world.tolist(), [0, 1, 1])
        self.assertEqual(tuple(segments.world_slots.shape), (2, 6))
        self.assertEqual(segments.slot_valid.sum(1).tolist(), [3, 6])
        self.assertEqual(segments.slot_pos.tolist(), [0, 1, 2, 6, 7, 8, 9, 10, 11])
        self.assertEqual(tuple(segments.same.shape), (2, 6, 6))
        self.assertTrue(bool(segments.same[1, 0, 1]) and not bool(segments.same[1, 0, 3]))
        self.assertFalse(bool(segments.same[0, 3, 3]))  # a pad belongs to no body
        self.assertEqual(tuple(segments.read_same.shape), (3, 6))
        self.assertEqual(segments.read_same.sum(1).tolist(), [3, 3, 3])
        # a world that has no body takes no row
        sparse = gt.translation_segments(torch.tensor([0, 3, 3]), SLOTS)
        self.assertEqual((sparse.world_count, sparse.slots_per_world), (2, 6))
        self.assertEqual(sparse.body_world.tolist(), [0, 1, 1])

    def test_a_non_finite_world_leaves_the_other_world_unchanged(self):
        """World 1's embeddings NaN, or so large that its tokens overflow: world 0's read-out equals its run alone
        and stays finite (decision 78; review round 1 of PR #11, Astra's probe)."""
        gen = torch.Generator().manual_seed(3)
        head = gt.GlobalTranslation(W, H, SLOTS, LAYERS, log_norm_start=0.005, norm_column=True)
        randomise(head, gen)
        hidden, kin, hex_body, body_kin = inputs(gen, bodies=4)
        free = torch.tensor([True, True, True, True])
        body_world = torch.tensor([0, 0, 1, 1])
        cells0 = hex_body < 2
        alone = head(
            hidden[cells0],
            kin[cells0],
            hex_body[cells0],
            body_kin[:2],
            free[:2],
            gt.translation_segments(torch.zeros(2, dtype=torch.long), SLOTS),
        )
        for bad in (float("nan"), 1e20):
            with self.subTest(bad=bad):
                poisoned = hidden.clone()
                poisoned[~cells0] = bad
                out = head(poisoned, kin, hex_body, body_kin, free, gt.translation_segments(body_world, SLOTS))
                self.assertTrue(bool(torch.isfinite(out[:2]).all()))
                self.assertLess((out[:2] - alone).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
