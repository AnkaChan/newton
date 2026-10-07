# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shape kinds of the library (2026-10-07): the default blob-only library is the v6 one shape for shape (no draw for
the kind, the v6 key and record), plates, rings and L shapes are face-connected, trimmed, inside the cell range and
of their kind, the weights set the mix, and a scene with a weighted library records the weights, round-trips through
JSON and realises on the CPU."""

import dataclasses
import hashlib
import json
import math
import unittest

import numpy as np

from experiments.lido import scenes_v5 as S
from experiments.lido import shapes
from experiments.lido.augment import Augmenter
from experiments.lido.config import TrainConfig
from experiments.lido.grid import GridCache
from experiments.lido.tests.test_scenes_v6 import CFG, MASTER, library

RANGE = (27, 300)
# lattice, cells and sha1 (first 16 hex digits) of the occupancy bytes of three shapes of the (12, 7, (27, 300))
# library, recorded on 2026-10-07 with the v6 code (before the kinds existed)
V6_SHAPES = {
    0: ((4, 4, 4), 61, "1af23208019418c9"),
    5: ((3, 8, 6), 82, "6e6d0277a81ce1d2"),
    11: ((5, 6, 4), 69, "9b01ea845c8650ea"),
}


def digest(occ: np.ndarray) -> str:
    data = np.ascontiguousarray(occ, dtype=np.uint8).tobytes() + repr(tuple(occ.shape)).encode()
    return hashlib.sha1(data).hexdigest()[:16]


def extrusion_axes(occ: np.ndarray) -> list:
    """Axes along which every slice of the occupancy is the same (a ring is extruded along one)."""
    return [a for a in range(3) if np.all(occ == np.take(occ, 0, axis=a)[(slice(None),) * a + (None,)])]


class TestDefaultLibraryUnchanged(unittest.TestCase):
    def test_default_weights_give_the_v6_library(self):
        lib = library()
        self.assertEqual(lib.key, (12, 7, RANGE))
        self.assertEqual(lib.record, {"size": 12, "seed": 7, "cell_range": RANGE})
        self.assertEqual(lib.kind_weights, {"blob": 1.0})
        self.assertEqual(set(lib.kinds), {"blob"})
        for i, (lattice, cells, d) in V6_SHAPES.items():
            self.assertEqual((tuple(lib[i].shape), int(lib.cells[i]), digest(lib[i])), (lattice, cells, d), i)
        # the kind consumes no draw: the shapes are a plain loop of sample_voxel_shape on the seed
        rng = np.random.default_rng(7)
        for i in range(12):
            self.assertTrue(np.array_equal(lib[i], shapes.sample_voxel_shape(rng, cell_range=RANGE)), i)
        # explicit blob-only weights name the same cached library
        self.assertIs(shapes.shape_library(12, 7, RANGE, {"blob": 1.0}), lib)
        self.assertIs(shapes.shape_library(12, 7, RANGE, {"blob": 2.5, "plate": 0.0}), lib)
        self.assertIs(shapes.shape_library(**lib.record), lib)
        self.assertEqual(TrainConfig().shape_kind_weights, {"blob": 1.0})
        self.assertEqual(S.sample_scene(MASTER, 0, CFG).shape_library, {"size": 12, "seed": 7, "cell_range": RANGE})


class TestKinds(unittest.TestCase):
    def test_each_kind_is_connected_trimmed_and_inside_the_range(self):
        for kind in ("plate", "ring", "lshape"):
            seen = set()
            for seed in range(20):
                occ = shapes.sample_shape(np.random.default_rng(seed), kind, RANGE)
                cells = int(occ.sum())
                self.assertEqual(occ.dtype, np.bool_)
                self.assertTrue(RANGE[0] <= cells <= RANGE[1], (kind, seed, cells))
                self.assertEqual(int(shapes.largest_component(occ).sum()), cells, (kind, seed))
                for axis in range(3):
                    self.assertTrue(np.take(occ, 0, axis=axis).any() and np.take(occ, -1, axis=axis).any())
                if kind == "plate":
                    self.assertLessEqual(min(occ.shape), 3)  # thin
                elif kind == "ring":
                    axes = extrusion_axes(occ)
                    self.assertTrue(axes, (seed, occ.shape))
                    self.assertLessEqual(occ.shape[axes[0]], 3)
                    self.assertGreater(shapes.enclosed_cells(np.take(occ, 0, axis=axes[0])), 0)  # a closed loop
                else:
                    self.assertLess(cells, math.prod(occ.shape))  # not a box
                    self.assertEqual(int(shapes.largest_component(~occ).sum()), int((~occ).sum()))  # one notch
                seen.add(digest(occ))
            self.assertGreater(len(seen), 15, kind)  # the draws differ

    def test_hole_detection(self):
        frame = np.ones((5, 6), dtype=bool)
        frame[1:-1, 1:-1] = False
        self.assertEqual(shapes.enclosed_cells(frame), 12)
        frame[0, 2] = False  # an opening joins the hole to the outside
        self.assertEqual(shapes.enclosed_cells(frame), 0)
        self.assertEqual(shapes.enclosed_cells(np.ones((3, 3), dtype=bool)), 0)

    def test_unknown_kind_and_bad_weights_raise(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            shapes.sample_shape(rng, "sphere", RANGE)
        for bad in ({"sphere": 1.0}, {"blob": -1.0, "plate": 2.0}, {"blob": 0.0}, {"blob": 0.0, "ring": 0.0}):
            with self.assertRaises(ValueError):
                shapes.normalise_kind_weights(bad)
        self.assertEqual(shapes.normalise_kind_weights(None), {"blob": 1.0})
        self.assertEqual(shapes.normalise_kind_weights({}), {"blob": 1.0})
        self.assertEqual(
            shapes.normalise_kind_weights({"ring": 1.0, "blob": 3.0, "lshape": 0.0}), {"blob": 0.75, "ring": 0.25}
        )

    def test_weights_set_the_mix(self):
        weights = {"blob": 0.5, "plate": 0.25, "ring": 0.25}
        lib = shapes.shape_library(200, 11, RANGE, weights)
        counts = {k: lib.kinds.count(k) for k in shapes.SHAPE_KINDS}
        self.assertEqual(counts["lshape"], 0)
        for kind, w in weights.items():  # within four standard deviations of the binomial count
            self.assertLess(abs(counts[kind] - 200 * w), 4.0 * math.sqrt(200 * w * (1 - w)), counts)
        self.assertEqual(lib.key, (200, 11, RANGE, (("blob", 0.5), ("plate", 0.25), ("ring", 0.25))))
        self.assertEqual(lib.record, {"size": 200, "seed": 11, "cell_range": RANGE, "kind_weights": weights})
        self.assertIs(shapes.shape_library(**lib.record), lib)
        self.assertIs(shapes.shape_library(200, 11, RANGE, {"blob": 2.0, "plate": 1.0, "ring": 1.0}), lib)
        self.assertIsNot(shapes.shape_library(200, 11, RANGE), lib)
        fresh = shapes.ShapeLibrary(200, 11, RANGE, weights)  # deterministic
        self.assertEqual(fresh.kinds, lib.kinds)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(fresh.shapes, lib.shapes, strict=True)))
        for kind, occ in zip(lib.kinds, lib.shapes, strict=True):
            self.assertTrue(RANGE[0] <= int(occ.sum()) <= RANGE[1])
            if kind == "plate":
                self.assertLessEqual(min(occ.shape), 3)


class TestScenesWithKinds(unittest.TestCase):
    def test_scene_records_and_rebuilds_a_weighted_library(self):
        weights = dict.fromkeys(shapes.SHAPE_KINDS, 1.0)
        cfg = dataclasses.replace(CFG, shape_kind_weights=weights)
        d = json.loads(json.dumps(cfg.to_dict()))  # the run config JSON
        self.assertEqual(TrainConfig.from_dict(d).shape_kind_weights, weights)
        scene = S.sample_scene(MASTER, 0, cfg)
        record = {"size": 12, "seed": 7, "cell_range": RANGE, "kind_weights": dict.fromkeys(shapes.SHAPE_KINDS, 0.25)}
        self.assertEqual(scene.shape_library, record)
        lib = shapes.shape_library(**scene.shape_library)
        self.assertGreaterEqual(len(set(lib.kinds)), 2)  # 12 shapes over four kinds: mixed, not every kind for sure
        for b in scene.bodies:
            self.assertEqual(b.cell_counts, tuple(int(v) for v in lib[b.shape].shape))
            self.assertEqual(b.voxels, int(lib[b.shape].sum()))
        back = S.SceneV5.from_dict(json.loads(json.dumps(dataclasses.asdict(scene))))
        self.assertEqual(back, scene)
        self.assertIs(shapes.shape_library(**back.shape_library), lib)
        gs, X, _V, _mat, _ = S.realise(scene, GridCache("cpu"), Augmenter("cpu"), "cpu")
        self.assertEqual([g.C for g in gs], [b.cells for b in scene.bodies])
        self.assertTrue(bool(X.isfinite().all()))


if __name__ == "__main__":
    unittest.main()
