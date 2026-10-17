# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Zero learned modes and the current centroid must preserve positions."""

import unittest

import torch

from experiments.lido import hex as hx
from experiments.lido import physics
from experiments.lido.batch import Batch
from experiments.lido.fusion import Fusion
from experiments.lido.grid import Grid
from experiments.lido.structs import Material
from experiments.lido.units import material_from_si


class TestZeroProposalIdentity(unittest.TestCase):
    def test_free_voxel_zero_proposal_preserves_float32_candidate(self):
        old_threads, old_deterministic = torch.get_num_threads(), physics.DETERMINISTIC
        torch.set_num_threads(1)
        physics.DETERMINISTIC = True
        self.addCleanup(torch.set_num_threads, old_threads)
        self.addCleanup(setattr, physics, "DETERMINISTIC", old_deterministic)
        occupancy = torch.ones(3, 3, 3, dtype=torch.bool)
        occupancy[0, 0, 0] = False
        occupancy[1, 1, 1] = False
        grid = Grid.from_voxels(occupancy, pins="none")
        batch = Batch.build([grid], "cpu", torch.float32)
        self.addCleanup(batch.release)
        batch.material = material_from_si(
            E=123456.7,
            nu=0.31,
            rho=1234.567,
            eta=50.0,
            gravity=(0.0, 0.0, 0.0),
            h=0.04,
            dt=1 / 300,
            kappa=30.0,
            beta=0.0,
            mu_f=0.5,
            cell_count=grid.C,
            sample_count=grid.S,
            device="cpu",
            dtype=torch.float32,
        )
        generator = torch.Generator().manual_seed(191)
        batch.x = grid.rest - grid.rest.mean(0) + torch.randn(grid.rest.shape, generator=generator) * 0.03 + 8.0
        before = batch.x.clone()
        modes = torch.zeros(grid.C, 7, 3)
        displacement = Fusion(batched=True).fuse(
            batch,
            hx.modes_to_gauss(modes, batch.hc),
            centroid_target=physics.centroid(batch, before),
        )
        # Step.commit copies this candidate. No tolerance hides a one-ULP shift.
        torch.testing.assert_close(before + displacement, before, rtol=0.0, atol=0.0)
        self.assertEqual(torch.count_nonzero(displacement).item(), 0)

    def test_mixed_boxes_preserve_zero_proposal_in_loop_and_batched_paths(self):
        old_threads, old_deterministic = torch.get_num_threads(), physics.DETERMINISTIC
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        self.addCleanup(setattr, physics, "DETERMINISTIC", old_deterministic)
        grids = [
            Grid.build((2, 3, 2), pins="none"),
            Grid.build((2, 2, 3), pins="zmin_face"),
            Grid.build((4, 2, 2), pins="none"),
        ]
        for dtype in (torch.float32, torch.float64):
            batch = Batch.build(grids, "cpu", dtype)
            self.addCleanup(batch.release)
            batch.material = Material.cat(
                [
                    material_from_si(
                        E=123456.7,
                        nu=0.31,
                        rho=1234.567,
                        eta=50.0,
                        gravity=(0.0, 0.0, 0.0),
                        h=0.04,
                        dt=1 / 300,
                        kappa=30.0,
                        beta=0.0,
                        mu_f=0.5,
                        cell_count=grid.C,
                        sample_count=grid.S,
                        device="cpu",
                        dtype=dtype,
                    )
                    for grid in grids
                ]
            )
            generator = torch.Generator().manual_seed(191)
            batch.x = batch.rest.to(dtype) + torch.randn(batch.N, 3, generator=generator, dtype=dtype) * 0.03 + 60.0
            before = batch.x.clone()
            dF = hx.modes_to_gauss(torch.zeros(batch.C, 7, 3, dtype=dtype), batch.hc)
            for deterministic in (False, True):
                physics.DETERMINISTIC = deterministic
                target = physics.centroid(batch, before)
                for batched in (False, True):
                    with self.subTest(dtype=dtype, deterministic=deterministic, batched=batched):
                        fusion = Fusion(batched=batched)
                        if batched:
                            self.assertIsNotNone(fusion.batched_solver(batch, dtype))
                        displacement = fusion.fuse(batch, dF, centroid_target=target)
                        torch.testing.assert_close(before + displacement, before, rtol=0.0, atol=0.0)
                        self.assertEqual(torch.count_nonzero(displacement).item(), 0)


if __name__ == "__main__":
    unittest.main()
