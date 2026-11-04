# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The multiscale lattice fields of ``fields.py`` reproduce today's ``Augmenter`` draws (chapters 3 and 4)."""

import unittest
from types import SimpleNamespace

import torch
import warp as wp

from experiments.lido.augment import DISPLACEMENT_SCALE, Augmenter
from experiments.lido.batch import Batch
from experiments.lido.grid import GridCache
from experiments.nio import fields


def device():
    return "cuda:0" if wp.get_cuda_device_count() > 0 else "cpu"


def lattice_of(grid):
    return grid.rest.round().to(torch.int64)


class TestFields(unittest.TestCase):
    def setUp(self):
        self.dev = torch.device(device())
        self.grids = GridCache(self.dev)
        self.aug = Augmenter(self.dev)

    def generator(self, seed):
        return torch.Generator(device=self.dev).manual_seed(seed)

    def test_wavelengths_are_the_powers_of_two_up_to_the_longest_side(self):
        self.assertEqual(fields.wavelengths((2, 3, 4)), [2, 4])
        self.assertEqual(fields.wavelengths((1, 1, 1)), [])
        self.assertEqual(fields.wavelengths((8, 2, 2)), [2, 4, 8])
        self.assertEqual(fields.wavelengths((9, 1, 1)), [2, 4, 8])

    def test_one_body_field_equals_the_legacy_raw_field(self):
        grid = self.grids.get((3, 5, 2), "none")
        for seed in (1, 2, 3):
            new = fields.multiscale_field(lattice_of(grid), (3, 5, 2), self.generator(seed), self.dev)
            old = self.aug._raw(grid, [self.generator(seed)])[0]
            self.assertEqual(new.shape, (grid.P, 3))
            torch.testing.assert_close(new, old, rtol=1e-5, atol=1e-6)
            scaled_new = fields.rescale(new, 0.3)
            scaled_old = self.aug._rescale(old[None], torch.tensor([0.3], device=self.dev))[0]
            torch.testing.assert_close(scaled_new, scaled_old, rtol=1e-5, atol=1e-6)
            rms = scaled_new.double().pow(2).sum(-1).mean().sqrt()
            self.assertAlmostEqual(float(rms), 0.3, places=5)

    def test_displacement_then_velocity_follow_the_initial_states_draw_order(self):
        grid = self.grids.get((4, 2, 3), "none")
        spec = SimpleNamespace(perturbation_scale=0.7, strength=0.05, velocity_dt=0.04)
        X, V = self.aug.initial_states([grid], [spec], [self.generator(11)])
        gen = self.generator(11)
        d = fields.rescale(
            fields.multiscale_field(lattice_of(grid), (4, 2, 3), gen, self.dev), 0.7 * 0.05 * DISPLACEMENT_SCALE
        )
        v = fields.rescale(fields.multiscale_field(lattice_of(grid), (4, 2, 3), gen, self.dev), 0.7 * 0.04)
        torch.testing.assert_close(grid.rest + d, X[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(v, V[0], rtol=1e-5, atol=1e-6)

    def test_batched_field_equals_candidate_noise_all(self):
        grids = [
            self.grids.get((2, 3, 4), "zmin_face"),
            self.grids.get((5, 2, 2), "none"),
            self.grids.get((3, 3, 3), "none"),
        ]
        batch = Batch.build(grids, self.dev)
        rms = torch.tensor([0.05, 0.02, 0.1], device=self.dev)
        old = self.aug.candidate_noise_all(batch, self.generator(5), rms)
        lattice = torch.cat([lattice_of(g) for g in grids])
        shapes = torch.tensor([g.cell_counts for g in grids], dtype=torch.int64, device=self.dev)
        raw = fields.batched_multiscale_field(lattice, batch.corner_obj, shapes, self.generator(5), self.dev)
        new = fields.rescale_per_body(raw, batch.corner_obj, rms, len(grids)).masked_fill(batch.pinned[:, None], 0.0)
        torch.testing.assert_close(new, old, rtol=1e-5, atol=1e-6)
        # the tables are reusable: the same generator state gives the same field again
        tables = fields.batched_tables(lattice, batch.corner_obj, shapes, self.dev)
        again = fields.batched_multiscale_field(
            lattice, batch.corner_obj, shapes, self.generator(5), self.dev, tables=tables
        )
        torch.testing.assert_close(again, raw)

    def test_a_body_shorter_than_the_wavelength_gets_no_octave(self):
        # the second body has sides 1, 1, 1: no octave at all, its rows stay zero before the rescale
        grids = [self.grids.get((4, 4, 4), "none"), self.grids.get((1, 1, 1), "none")]
        lattice = torch.cat([lattice_of(g) for g in grids])
        body = torch.cat([torch.zeros(grids[0].P, dtype=torch.int64), torch.ones(grids[1].P, dtype=torch.int64)]).to(
            self.dev
        )
        shapes = torch.tensor([(4, 4, 4), (1, 1, 1)], dtype=torch.int64, device=self.dev)
        raw = fields.batched_multiscale_field(lattice, body, shapes, self.generator(2), self.dev)
        self.assertTrue(bool((raw[body == 1] == 0).all()))
        self.assertTrue(bool((raw[body == 0] != 0).any()))


class TestZeroField(unittest.TestCase):
    def test_a_field_without_octaves_rescales_to_zero_not_nan(self):
        # Astra, PR #9 (4462115726): rms / 1e-300 overflows float32; a zero field stays zero
        dev = torch.device(device())
        zero = torch.zeros(8, 3, device=dev)
        out = fields.rescale(zero, 0.1)
        self.assertTrue(bool(torch.isfinite(out).all()))
        torch.testing.assert_close(out, zero)
        body = torch.tensor([0] * 8 + [1] * 8, device=dev)
        other = torch.randn(8, 3, generator=torch.Generator(device=dev).manual_seed(1), device=dev)
        out = fields.rescale_per_body(torch.cat([zero, other]), body, torch.tensor([0.1, 0.2], device=dev), 2)
        self.assertTrue(bool(torch.isfinite(out).all()))
        torch.testing.assert_close(out[:8], zero)
        self.assertAlmostEqual(float(out[8:].double().pow(2).sum(-1).mean().sqrt()), 0.2, places=5)


if __name__ == "__main__":
    unittest.main()
