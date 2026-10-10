# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A04 x A05 options (Anka, 2026-10-08): the attention layer count `num_layers` and the cell-graph context window
`context_window` ("face" 7, "ring1" 27, "ring2" 125 edges per interior cell). The defaults reproduce the v8 graph
and network."""

import unittest

import torch

from experiments.lido import grid as G
from experiments.lido.augment import Augmenter
from experiments.lido.config import TrainConfig
from experiments.lido.fusion import Fusion
from experiments.lido.network import Net, adapt_state_dict
from experiments.lido.runner import SceneRunner
from experiments.lido.step import Step
from experiments.lido.tests.test_scene_runner import MASTER, scene_cfg
from experiments.lido.validation import local_objective


def _runner(cfg):
    grids, aug = G.GridCache("cpu", cfg.context_window), Augmenter("cpu")
    step = Step(Net.from_config(cfg), Fusion(), aug)
    return SceneRunner(cfg, step, aug, grids, 0, 1, "cpu", MASTER), step


class TestNeighbourhoods(unittest.TestCase):
    def test_offsets(self):
        for name, n in (("face", 7), ("ring1", 27), ("ring2", 125)):
            off = G.neighbourhood_offsets(name)
            self.assertEqual(tuple(off.shape), (n, 3))
            self.assertIn([0, 0, 0], off.tolist())
            self.assertEqual(off.tolist(), sorted(off.tolist()))  # lexicographic, as the earlier fixed list
        old = torch.tensor([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
        self.assertTrue(torch.equal(G.neighbourhood_offsets("ring1"), old))
        with self.assertRaises(ValueError):
            G.neighbourhood_offsets("ring3")
        with self.assertRaises(ValueError):
            G.GridCache("cpu", "ring3")

    def test_box_degrees_counts_and_order(self):
        # (5,5,5) box: in-range offsets per axis sum to 2+3+3+3+2 = 13 (ring1) and 3+4+5+4+3 = 19 (ring2);
        # face: 125 self edges + 3 axes x 2 directions x 4 x 25 adjacent pairs = 725
        for name, centre, corner, total in (("face", 7, 4, 725), ("ring1", 27, 8, 13**3), ("ring2", 125, 27, 19**3)):
            g = G.Grid.build((5, 5, 5), "none", neighbourhood=name)
            self.assertEqual(g.neighbourhood, name)
            self.assertEqual(g.E, total)
            deg = g.edge_offsets[1:] - g.edge_offsets[:-1]
            self.assertEqual(int(deg[2 * 25 + 2 * 5 + 2]), centre)  # the centre cell (lattice order, z fastest)
            self.assertEqual(int(deg[0]), corner)
            src, dst = g.edges
            self.assertTrue(bool((dst[1:] >= dst[:-1]).all()))  # grouped by destination
            self.assertTrue(torch.equal(g.edge_rest, (g.voxel_index[src] - g.voxel_index[dst]).float()))
            self.assertLessEqual(float(g.edge_rest.abs().max()), 2.0 if name == "ring2" else 1.0)
            if name == "face":
                self.assertLessEqual(float(g.edge_rest.abs().sum(1).max()), 1.0)
        default = G.Grid.build((5, 5, 5), "none")
        ring1 = G.Grid.build((5, 5, 5), "none", neighbourhood="ring1")
        self.assertTrue(torch.equal(default.edges, ring1.edges))
        self.assertTrue(torch.equal(default.edge_offsets, ring1.edge_offsets))
        self.assertEqual(default.neighbourhood, "ring1")

    def test_voxels_match_the_box_and_the_cache_keys_by_window(self):
        occ = torch.ones(4, 3, 5, dtype=torch.bool)
        for name in G.NEIGHBOURHOODS:
            a = G.Grid.build((4, 3, 5), "zmin_face", neighbourhood=name)
            b = G.Grid.from_voxels(occ, "zmin_face", neighbourhood=name)
            self.assertTrue(torch.equal(a.edges, b.edges))
            self.assertTrue(torch.equal(a.edge_rest, b.edge_rest))
        occ[1, 1, 2] = False  # a hole: the missing voxel's edges disappear, every other pair within reach stays
        full = G.Grid.from_voxels(torch.ones(4, 3, 5, dtype=torch.bool), "zmin_face", neighbourhood="ring2")
        g = G.Grid.from_voxels(occ, "zmin_face", neighbourhood="ring2")
        self.assertEqual(g.C, 59)
        hole_edges = int((full.voxel_index[full.edges] == torch.tensor([1, 1, 2])).all(-1).any(0).sum())
        self.assertEqual(g.E, full.E - hole_edges)
        cache = G.GridCache("cpu", "face")
        self.assertEqual(cache.get((3, 3, 3), "none").neighbourhood, "face")
        self.assertEqual(cache.get_voxel(7, occ, "none").neighbourhood, "face")
        self.assertEqual(G.GridCache("cpu").get((3, 3, 3), "none").neighbourhood, "ring1")


class TestLayers(unittest.TestCase):
    def test_config_round_trip_and_from_config(self):
        cfg = TrainConfig.from_dict(
            {"num_layers": 3, "context_window": "face", "hidden_dim": 24, "edge_hidden_dim": 12, "num_heads": 2}
        )
        self.assertEqual(TrainConfig.from_dict(cfg.to_dict()).context_window, "face")
        net = Net.from_config(cfg)
        self.assertEqual(len(net.layers), 3)
        self.assertTrue(any(k.startswith("layers.2.") for k in net.state_dict()))
        self.assertEqual(len(Net.from_config(TrainConfig()).layers), 1)  # the default: one layer, as v8
        with self.assertRaises(ValueError):
            Net(24, 2, 12, 8, num_layers=0)

    def test_one_layer_checkpoint_starts_a_two_layer_network(self):
        one, two = Net(24, 2, 12, 8, num_layers=1), Net(24, 2, 12, 8, num_layers=2)
        state, missing = adapt_state_dict(one.state_dict(), two)
        self.assertTrue(missing)
        self.assertTrue(all(k.startswith("layers.1.") for k in missing), missing)
        two.load_state_dict(state)
        for k, v in one.state_dict().items():
            self.assertTrue(torch.equal(two.state_dict()[k], v), k)

    def test_training_query_with_two_layers_on_face_and_ring2(self):
        for window, bound in (("face", 7), ("ring2", 125)):
            cfg = scene_cfg(num_layers=2, context_window=window)
            runner, step = _runner(cfg)
            runner.start_epoch(1)
            b = runner.batch
            deg = b.edge_offsets[1:] - b.edge_offsets[:-1]
            self.assertLessEqual(int(deg.max()), bound)
            if window == "ring2":
                self.assertGreater(int(deg.max()), 27)
            # the output heads start at zero, so no gradient reaches any layer until they move: give them values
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
            second = [p.grad for p in step.net.layers[1].parameters() if p.grad is not None]
            self.assertTrue(second and any(float(g.abs().sum()) > 0 for g in second))


if __name__ == "__main__":
    unittest.main()


class TestGridCacheBound(unittest.TestCase):
    def test_least_recently_used_eviction(self):
        cache = G.GridCache("cpu", "ring1", max_grids=3)
        occ = torch.ones(2, 2, 2, dtype=torch.bool)
        first = cache.get_voxel(0, occ)
        cache.get_voxel(1, occ)
        cache.get_voxel(2, occ)
        self.assertIs(cache.get_voxel(0, occ), first)  # a hit refreshes shape 0
        cache.get_voxel(3, occ)  # the fourth grid evicts the least recently used one: shape 1
        self.assertEqual(len(cache.grids), 3)
        self.assertEqual(cache.evictions, 1)
        self.assertIn((0, "none", "ring1"), cache.grids)
        self.assertNotIn((1, "none", "ring1"), cache.grids)
        self.assertIs(cache.get_voxel(0, occ), first)  # still the same object
        rebuilt = cache.get_voxel(1, occ)  # evicted entries are rebuilt on demand
        self.assertTrue(torch.equal(rebuilt.cells, first.cells))
        self.assertEqual(cache.evictions, 2)
        with self.assertRaises(ValueError):
            G.GridCache("cpu", "ring1", max_grids=0)
        self.assertEqual(G.GridCache("cpu").max_grids, G.DEFAULT_MAX_GRIDS)
