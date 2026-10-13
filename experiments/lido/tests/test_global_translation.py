# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Global translation module (design spec section 13): contact cell selection, the segment attention pooling
against a dense reference, output shapes and the zero-init no-op, zeros for bodies without contact and for pinned
bodies, permutation equivariance over bodies, gradient flow (with and without contact), determinism, a toy fit."""

import unittest

import torch
from torch import nn

from experiments.lido.global_translation import (
    BODY_KIN_WIDTH,
    KIN_WIDTH,
    GlobalTranslation,
    all_cells,
    contact_cells,
    segment_attention_pool,
)
from experiments.lido.structs import Pairs


def make_pairs(cell, valid) -> Pairs:
    """A Pairs with only the fields contact_cells reads (cell and valid); the other required fields are None."""
    return Pairs(None, None, torch.as_tensor(cell), None, None, None, None, None, None, torch.as_tensor(valid))


def make_scene(cells_per_body, width, seed, kin_width=KIN_WIDTH, body_kin_width=BODY_KIN_WIDTH, dtype=torch.float32):
    """Random inputs of a scene: body o owns cells_per_body[o] contact cells (0 allowed)."""
    g = torch.Generator().manual_seed(seed)
    O = len(cells_per_body)
    cell_obj = torch.repeat_interleave(torch.arange(O), torch.tensor(cells_per_body))
    Cc = int(cell_obj.numel())
    hidden = torch.randn(Cc, width, generator=g, dtype=dtype)
    kin = torch.randn(Cc, kin_width, generator=g, dtype=dtype)
    body_kin = torch.randn(O, body_kin_width, generator=g, dtype=dtype)
    return hidden, kin, cell_obj, body_kin


def small_module(seed=0, width=24, heads=3, slots=2, layers=1, randomise_head=True, dtype=torch.float32):
    torch.manual_seed(seed)
    m = GlobalTranslation(width, heads, slots, layers).to(dtype)
    if randomise_head:
        # the output head is zero-initialised; a random head gives non-trivial outputs and gradients for the tests
        nn.init.normal_(m.head.weight)
        nn.init.normal_(m.head.bias)
    return m


class TestAllCells(unittest.TestCase):
    """`all_cells` (Anka, 2026-10-13): every cell feeds the read-out; the token counts agree with `contact_cells`."""

    def test_every_cell_with_matching_counts(self):
        cell_obj = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2])
        pairs = make_pairs(
            torch.tensor([1, 1, 4, 6, 6, 6, 2]), torch.tensor([True, True, True, True, False, True, True])
        )
        cells, bodies, counts = all_cells(pairs, cell_obj)
        self.assertEqual(cells.tolist(), list(range(8)))
        self.assertEqual(bodies.tolist(), cell_obj.tolist())
        self.assertEqual(counts.tolist(), [0, 2, 1, 0, 1, 0, 2, 0])
        c_cells, c_bodies, c_counts = contact_cells(pairs, cell_obj)
        self.assertEqual(counts[c_cells].tolist(), c_counts.tolist())
        self.assertEqual(bodies[c_cells].tolist(), c_bodies.tolist())

    def test_without_pairs(self):
        cell_obj = torch.tensor([0, 0, 1])
        for pairs in (None, make_pairs(torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.bool))):
            cells, bodies, counts = all_cells(pairs, cell_obj)
            self.assertEqual((cells.tolist(), bodies.tolist(), counts.tolist()), ([0, 1, 2], [0, 0, 1], [0, 0, 0]))


class TestContactCells(unittest.TestCase):
    def test_unique_cells_bodies_counts(self):
        pairs = make_pairs([7, 7, 2, 9, 2, 2, 5], [True, True, False, True, True, True, False])
        cell_obj_all = torch.tensor([3, 3, 1, 1, 0, 0, 0, 2, 2, 4])
        cells, bodies, counts = contact_cells(pairs, cell_obj_all)
        self.assertEqual(cells.tolist(), [2, 7, 9])  # cell 5's only token is invalid
        self.assertEqual(bodies.tolist(), [1, 2, 4])
        self.assertEqual(counts.tolist(), [2, 2, 1])

    def test_no_valid_token(self):
        pairs = make_pairs([3, 4], [False, False])
        cells, bodies, counts = contact_cells(pairs, torch.tensor([0, 0, 1, 1, 1]))
        self.assertEqual(cells.numel(), 0)
        self.assertEqual(bodies.numel(), 0)
        self.assertEqual(counts.numel(), 0)


class TestSegmentAttentionPool(unittest.TestCase):
    def test_matches_dense_per_segment(self):
        torch.manual_seed(0)
        B, M, H, D = 3, 2, 2, 4
        seg = torch.tensor([0, 0, 2, 2, 2, 0, 2])  # body 1 has no key
        N = seg.numel()
        q = torch.randn(B, M, H, D, dtype=torch.float64, requires_grad=True)
        k = torch.randn(N, H, D, dtype=torch.float64)
        v = torch.randn(N, H, D, dtype=torch.float64, requires_grad=True)
        out = segment_attention_pool(q, k, v, seg)
        self.assertEqual(tuple(out.shape), (B, M, H, D))
        for b in range(B):
            sel = (seg == b).nonzero().squeeze(1)
            if sel.numel() == 0:
                self.assertTrue(torch.equal(out[b], torch.zeros(M, H, D, dtype=torch.float64)))
                continue
            s = torch.einsum("mhd,nhd->mhn", q[b], k[sel]) / D**0.5
            ref = torch.einsum("mhn,nhd->mhd", s.softmax(-1), v[sel])
            self.assertLess((out[b] - ref).abs().max().item(), 1e-12)
        out.sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertTrue(torch.isfinite(v.grad).all())

    def test_shift_invariance(self):
        # one vector c_b added to every key of segment b shifts each (query, head) score row by the constant
        # q . c_b / sqrt(D): the softmax, hence the pooled values, must not change (and the large shift exercises
        # the detached max subtraction)
        torch.manual_seed(1)
        B, H, D = 2, 1, 4
        q = torch.randn(B, 3, H, D, dtype=torch.float64)
        k = torch.randn(5, H, D, dtype=torch.float64)
        v = torch.randn(5, H, D, dtype=torch.float64)
        seg = torch.tensor([1, 0, 1, 0, 1])
        c = 40.0 * torch.randn(B, H, D, dtype=torch.float64)
        out = segment_attention_pool(q, k, v, seg)
        out2 = segment_attention_pool(q, k + c[seg], v, seg)
        self.assertLess((out - out2).abs().max().item(), 1e-9)


class TestGlobalTranslation(unittest.TestCase):
    def test_shapes_and_zero_init(self):
        m = small_module(randomise_head=False)
        hidden, kin, cell_obj, body_kin = make_scene([3, 0, 5, 2], 24, seed=0)
        free = torch.tensor([True, True, False, True])
        out = m(hidden, kin, cell_obj, body_kin, free)
        self.assertEqual(tuple(out.shape), (4, 3))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.equal(out, torch.zeros(4, 3)))  # zero-initialised head: a fresh module is a no-op
        self.assertTrue(out.requires_grad)

    def test_default_configuration(self):
        torch.manual_seed(0)
        m = GlobalTranslation()
        self.assertEqual(m.slot_query.shape, (8, 192))
        self.assertEqual(len(m.layers), 2)
        hidden, kin, cell_obj, body_kin = make_scene([4, 6], 192, seed=0)
        out = m(hidden, kin, cell_obj, body_kin, torch.tensor([True, True]))
        self.assertEqual(tuple(out.shape), (2, 3))

    def test_zero_for_bodies_without_contact_and_for_pinned(self):
        m = small_module()
        hidden, kin, cell_obj, body_kin = make_scene([3, 0, 5, 2, 0], 24, seed=1)
        free = torch.tensor([True, True, False, True, False])
        out = m(hidden, kin, cell_obj, body_kin, free)
        self.assertTrue(torch.equal(out[1], torch.zeros(3)))  # free, no contact cells
        self.assertTrue(torch.equal(out[4], torch.zeros(3)))  # pinned, no contact cells
        self.assertTrue(torch.equal(out[2], torch.zeros(3)))  # pinned with contact cells
        self.assertGreater(out[0].abs().max().item(), 0.0)
        self.assertGreater(out[3].abs().max().item(), 0.0)

    def test_pinned_bodies_still_serve_as_context(self):
        # a pinned body in contact is a key of the global attention: changing its cells changes the free bodies
        m = small_module()
        hidden, kin, cell_obj, body_kin = make_scene([3, 4], 24, seed=2)
        free = torch.tensor([True, False])
        out = m(hidden, kin, cell_obj, body_kin, free)
        kin2 = kin.clone()
        kin2[cell_obj == 1] += 1.0
        out2 = m(hidden, kin2, cell_obj, body_kin, free)
        self.assertGreater((out[0] - out2[0]).abs().max().item(), 1e-4)

    def test_permutation_equivariance(self):
        m = small_module(dtype=torch.float64)
        counts = [3, 0, 5, 2, 4]
        hidden, kin, cell_obj, body_kin = make_scene(counts, 24, seed=3, dtype=torch.float64)
        free = torch.tensor([True, True, False, True, True])
        out = m(hidden, kin, cell_obj, body_kin, free)
        # new body j is old body p[j]; cell order is permuted too so the test does not rely on body-major cells
        p = torch.tensor([4, 2, 0, 1, 3])
        inv = torch.empty_like(p)
        inv[p] = torch.arange(5)
        cell_perm = torch.randperm(cell_obj.numel(), generator=torch.Generator().manual_seed(0))
        out_p = m(hidden[cell_perm], kin[cell_perm], inv[cell_obj][cell_perm], body_kin[p], free[p])
        self.assertLess((out_p - out[p]).abs().max().item(), 1e-10)

    def test_gradient_flows_to_all_parameters(self):
        m = small_module(layers=2)
        hidden, kin, cell_obj, body_kin = make_scene([3, 0, 5, 2], 24, seed=4)
        free = torch.tensor([True, True, True, True])
        out = m(hidden, kin, cell_obj, body_kin, free)
        (out * torch.randn(4, 3, generator=torch.Generator().manual_seed(0))).sum().backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(p.grad.abs().max().item(), 0.0, name)

    def test_no_contact_returns_zeros_with_every_parameter_in_graph(self):
        m = small_module()
        hidden, kin, cell_obj, body_kin = make_scene([0, 0, 0], 24, seed=5)
        self.assertEqual(hidden.shape[0], 0)
        out = m(hidden, kin, cell_obj, body_kin, torch.tensor([True, False, True]))
        self.assertEqual(tuple(out.shape), (3, 3))
        self.assertTrue(torch.equal(out, torch.zeros(3, 3)))
        self.assertTrue(out.requires_grad)
        out.sum().backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.equal(p.grad, torch.zeros_like(p)), name)

    def test_deterministic_for_fixed_seed(self):
        hidden, kin, cell_obj, body_kin = make_scene([3, 5, 2], 24, seed=6)
        free = torch.tensor([True, True, True])
        out1 = small_module(seed=11)(hidden, kin, cell_obj, body_kin, free)
        out2 = small_module(seed=11)(hidden, kin, cell_obj, body_kin, free)
        self.assertTrue(torch.equal(out1, out2))
        m = small_module(seed=11)
        self.assertTrue(torch.equal(m(hidden, kin, cell_obj, body_kin, free), out1))  # the same module twice
        out3 = small_module(seed=12)(hidden, kin, cell_obj, body_kin, free)
        self.assertGreater((out3 - out1).abs().max().item(), 1e-6)

    def test_toy_fit(self):
        # two bodies in contact; the target increment of a body is a known function of its cells' kin rows and of
        # body_kin: the mean inertial residual of its contact cells minus half of c_rig - c_x
        torch.manual_seed(0)
        m = GlobalTranslation(width=32, heads=2, slots_per_body=2, layers=1)
        scenes = []
        for seed in range(6):
            hidden, kin, cell_obj, body_kin = make_scene([5, 8], 32, seed=100 + seed)
            target = torch.stack([kin[cell_obj == o, 6:9].mean(0) for o in range(2)]) - 0.5 * body_kin[:, 3:6]
            scenes.append((hidden, kin, cell_obj, body_kin, target))
        free = torch.tensor([True, True])

        def loss_fn():
            return sum(
                ((m(hidden, kin, cell_obj, body_kin, free) - target) ** 2).mean()
                for hidden, kin, cell_obj, body_kin, target in scenes
            ) / len(scenes)

        with torch.no_grad():
            initial = loss_fn().item()
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        for _ in range(300):
            opt.zero_grad()
            loss = loss_fn()
            loss.backward()
            opt.step()
        with torch.no_grad():
            final = loss_fn().item()
        self.assertLess(final, 0.02 * initial, f"initial {initial:.4f}, final {final:.4f}")


if __name__ == "__main__":
    unittest.main()
