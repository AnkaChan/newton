# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""`bench.scene_sets`: the 32-scene specification of design section 4, the regime overrides, the regime streams and
small CPU draws of one scene per regime."""

import dataclasses
import unittest
from collections import Counter

from experiments.lido import scenes_v5
from experiments.lido.bench import scene_sets as SS
from experiments.lido.bench.schema import BODY_CLASSES, REGIMES, SIZE_CLASSES
from experiments.lido.config import TrainConfig


def small_cfg(**kw) -> TrainConfig:
    """A fast CPU base config: box bodies (no voxel library), the v5 world without the well, the final mix."""
    d = {
        "scene_mode": "v5",
        "scene_curriculum": False,
        "world_well": False,
        "body_shapes": "box",
        "scene_cells": 1500,
        "device": "cpu",
        "pinned_body_fraction": 1 / 3,
        "resting_body_fraction": 0.3,
        "beam_fraction": 0.1,
        "pin_mode_weights": (0.25, 0.3, 0.15, 0.15, 0.15),
        "manipulation_weights": (0.5, 0.2, 0.1, 0.1, 0.1),
    }
    d.update(kw)
    return TrainConfig.from_dict(d)


class TestSpecification(unittest.TestCase):
    def test_table_counts(self):
        """32 scenes: 12, 12 and 8 per class at 8k, 32k and 128k cells; regimes 4/4/4 and 3/3/2; drivers alternate."""
        table = SS.scene_table()
        self.assertEqual(len(table), SS.SCENE_COUNT)
        self.assertEqual([s.index for s in table], list(range(32)))
        self.assertEqual(Counter(s.size_class for s in table), {"8k": 12, "32k": 12, "128k": 8})
        self.assertEqual(SS.class_indices("8k"), list(range(0, 12)))
        self.assertEqual(SS.class_indices("32k"), list(range(12, 24)))
        self.assertEqual(SS.class_indices("128k"), list(range(24, 32)))
        for c in SIZE_CLASSES:
            regimes = Counter(s.regime for s in table if s.size_class == c)
            expected = {"training": 3, "collision": 3, "pinned": 2} if c == "128k" else dict.fromkeys(REGIMES, 4)
            self.assertEqual(regimes, expected, c)
            self.assertTrue(all(s.cells == SS.SIZE_CELLS[c] for s in table if s.size_class == c))
            for r in REGIMES:  # both drivers inside every (class, regime) stream
                drivers = {s.driver for s in table if s.size_class == c and s.regime == r}
                self.assertEqual(drivers, {0, 1}, (c, r))
        self.assertTrue(all(s.driver == s.index % 2 == SS.driver_slot(s.index) for s in table))
        self.assertTrue(all(s.seed == s.index for s in table))
        self.assertEqual(SS.scene_class(13), "32k")
        self.assertEqual(SS.scene_regime(13), "collision")
        self.assertEqual(SS.HARVEST_STEPS, (0, 5, 20, 60, 150, 299))
        self.assertEqual(len(SS.HARVEST_STEPS) * SS.SCENE_COUNT, 192)
        self.assertEqual(SS.BENCH_SEED, 20261008)

    def test_regime_streams_and_replacements(self):
        """A regime stream lists its main scenes, then continuation indices from 32 on that decode to the same
        class and regime; `next_in_stream` gives the replacement of a truncated scene."""
        stream = SS.regime_stream("8k", "training")
        first = [next(stream) for _ in range(6)]
        self.assertEqual(first[:4], [0, 3, 6, 9])
        self.assertTrue(all(i >= SS.SCENE_COUNT for i in first[4:]))
        for i in first[4:]:
            spec = SS.scene_spec(i)
            self.assertEqual((spec.size_class, spec.regime), ("8k", "training"))
        self.assertEqual(SS.next_in_stream(0), 3)
        self.assertEqual(SS.next_in_stream(9), first[4])
        self.assertEqual(SS.next_in_stream(first[4]), first[5])
        self.assertEqual(SS.next_in_stream(29), next(i for i in SS.regime_stream("128k", "pinned") if i >= 32))
        # the nine continuation indices 32..40 cover every (class, regime) once
        streams = {(SS.scene_spec(i).size_class, SS.scene_spec(i).regime) for i in range(32, 41)}
        self.assertEqual(len(streams), 9)
        with self.assertRaises(ValueError):
            SS.scene_spec(-1)
        with self.assertRaises(ValueError):
            SS.regime_overrides("noisy")

    def test_scene_config_overrides(self):
        """The regime variants replace exactly the design's fields on the base config."""
        base = small_cfg()
        training = SS.scene_config(base, 0)
        self.assertEqual(training.scene_cells, 8000)
        self.assertEqual(dataclasses.replace(training, scene_cells=base.scene_cells), base)
        collision = SS.scene_config(base, 13)
        self.assertEqual(collision.scene_cells, 32000)
        self.assertEqual(collision.pinned_body_fraction, 0.0)
        self.assertEqual(collision.beam_fraction, 0.0)
        self.assertEqual(collision.drift_speed_range, (0.6, 1.0))
        self.assertEqual(collision.contact_mu_range, (0.5, 1.0))
        self.assertEqual(collision.contact_kappa_range, (100.0, 1000.0))
        self.assertTrue(collision.world_well)
        pinned = SS.scene_config(base, 26, cells=1500)
        self.assertEqual(pinned.scene_cells, 1500)
        self.assertEqual(pinned.pinned_body_fraction, 0.8)
        self.assertEqual(len(pinned.manipulation_weights), 5)
        self.assertTrue(all(abs(w - 0.2) < 1e-12 for w in pinned.manipulation_weights))
        self.assertEqual(pinned.pinned_contact_face_fraction, 1.0)
        self.assertEqual(pinned.pin_mode_weights, base.pin_mode_weights)  # untouched: the run's own pin modes


class TestSmallScenes(unittest.TestCase):
    def test_sample_one_scene_per_regime(self):
        """Small CPU draws of scenes 0, 1 and 2 (training, collision, pinned at 1500 cells): the held-out seed
        stream, the regime's body mix and valid body classes; the draw is deterministic."""
        base = small_cfg()
        for index in (0, 1, 2):
            scene = SS.sample_bench_scene(base, index, cells=1500)
            self.assertTrue(scene.validation)
            self.assertEqual(scene.seed, index)
            self.assertGreaterEqual(scene.cells, 1500)
            classes = SS.body_classes(scene)
            self.assertEqual(len(classes), len(scene.bodies))
            self.assertTrue(set(classes) <= set(BODY_CLASSES), classes)
            again = SS.sample_bench_scene(base, index, cells=1500)
            self.assertEqual(dataclasses.asdict(again), dataclasses.asdict(scene))
        collision = SS.sample_bench_scene(base, 1, cells=1500)
        self.assertTrue(all(not b.pinned for b in collision.bodies))
        self.assertTrue(set(SS.body_classes(collision)) <= {"free", "resting"})
        self.assertGreaterEqual(collision.contact["kappa_drawn"], 100.0)
        self.assertGreaterEqual(collision.contact["mu_f"], 0.5)
        self.assertGreater(sum(v * v for v in collision.drift) ** 0.5, 0.6 - 1e-9)
        pinned = SS.sample_bench_scene(base, 2, cells=1500)
        self.assertTrue(any(b.pinned for b in pinned.bodies))
        self.assertTrue(any(c in ("pinned_held", "manipulated", "beam") for c in SS.body_classes(pinned)))

    def test_disjoint_from_training_scenes(self):
        """The bench scene of index 0 is not the trainer's scene 0 of seed 73 (validation stream, other master seed)."""
        base = small_cfg()
        bench = SS.sample_bench_scene(base, 0, cells=1500)
        train = scenes_v5.sample_scene(73, 0, SS.scene_config(base, 0, cells=1500))
        self.assertNotEqual(dataclasses.asdict(bench), dataclasses.asdict(train))

    def test_body_classes_from_flags(self):
        """Body classes follow the stored flags: beam, held or hanging pins, other manipulations, resting, free."""
        body = {
            "cell_counts": (2, 2, 2),
            "material": {},
            "position": (0, 0, 0),
            "quaternion": (0, 0, 0, 1),
            "velocity": (0, 0, 0),
            "strength": 0.0,
            "velocity_dt": 0.0,
            "perturbation_scale": 0.0,
            "seed": 0,
        }
        bodies = [
            scenes_v5.BodySpec(
                **body, beam=True, pins="zmin_face", pin_spec={"mode": "face", "face": 4}, manipulation={"kind": "held"}
            ),
            scenes_v5.BodySpec(**body, pins="spec", pin_spec={"mode": "patch"}, manipulation={"kind": "hanging"}),
            scenes_v5.BodySpec(**body, pins="spec", pin_spec={"mode": "strip"}, manipulation={"kind": "rotate"}),
            scenes_v5.BodySpec(**body, resting=True),
            scenes_v5.BodySpec(**body),
            scenes_v5.BodySpec(**body, pins="xmin_face"),  # a face pin of the earlier records: no spec, held
        ]
        scene = scenes_v5.SceneV5(0, True, 0.025, 1 / 300, (0, -9.81, 0), bodies, 0.0, (0, 0, 0), {})
        self.assertEqual(
            SS.body_classes(scene), ["beam", "pinned_held", "manipulated", "resting", "free", "pinned_held"]
        )


if __name__ == "__main__":
    unittest.main()
