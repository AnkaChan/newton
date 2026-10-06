# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pin specs and manipulations in the v5 scene generator (Anka 2026-10-06, "more subtle pinning point selection and
pinning"; `pinning.py`, module docstring of `scenes_v5`): the default weights reproduce the v7 campaign's scenes
(generated/lido_v7_20261005/config.json) bit for bit apart from the two new body fields, the two streams are the
ninth and tenth children and move no other draw, uniform weights give every pin mode and manipulation kind over 50
bodies with grids whose pinned corner set is the spec's mask, the JSON round trip (old records included), the upward
face of the hanging bodies and the contact quads of the non-face pins, and a one- or two-corner pin realises."""

import collections
import dataclasses
import hashlib
import json
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch

from experiments.lido import pinning as P
from experiments.lido import scenes_v5 as S
from experiments.lido.augment import Augmenter
from experiments.lido.batch import Batch
from experiments.lido.config import TrainConfig
from experiments.lido.grid import FACE_PINS, GridCache
from experiments.lido.shapes import shape_library

# generated/lido_v7_20261005/config.json: the keys that differ from the TrainConfig defaults, so TrainConfig(**V7) is
# the campaign's config (checked against the file when it is present); the pin weights are absent = the defaults
V7 = {
    "beam_fraction": 0.1,
    "body_shapes": "voxel",
    "checkpoint_interval": 1,
    "checkpoint_minutes": 30.0,
    "drift_speed_range": (0.1, 1.0),
    "growth_stage_epochs": 1,
    "learned_translation": True,
    "learning_rate": 0.00014,
    "max_epochs": 100000,
    "pinned_body_fraction": 0.35,
    "pre_roll_max_steps": 900,
    "pre_roll_queries": 4,
    "scene_cells": 128000,
    "scene_count": 192,
    "scene_curriculum_epochs": (1, 6),
    "scene_mode": "v5",
    "schedule_epochs": 30,
    "static_face_count_range": (4, 12),
    "static_face_size_cells": (6, 24),
    "tick_updates": 4000,
    "validation_full_scene_count": 4,
    "validation_iterations": 32,
}
V7_FILE = Path(__file__).parents[3] / "generated" / "lido_v7_20261005" / "config.json"
# Recorded on 2026-10-06 from the generator BEFORE the pin-spec and manipulation streams existed:
# sample_scene(cfg.seed, seed, cfg) with cfg = TrainConfig(**V7): the SHA-256 of json.dumps(sort_keys=True) of the body
# list and of the whole scene (dataclasses.asdict), then bodies, cells, pinned_bodies, resting_bodies, static_faces
# and beam_count of scene_summary
RECORDED = {
    1: (
        "1d9474f18b51d920e1bcfe5be8a33eca275d74bac95b68161326f33ca97ced5e",
        "a5c1694f68f2058373d72f1b4e0656e5648ce10e3976b4d403288d23a8b53395",
        (282, 130278, 118, 47, 71, 29),
    ),
    2: (
        "fe0840e136f88bb7bbcaada402044d5713ced1ac093cf1d7219c647b1dc02522",
        "af251faf961cfe5ea298864732803c5b8aaee24d42b471b67ec61f92bbd74320",
        (268, 129034, 110, 47, 76, 24),
    ),
    3: (
        "33da0394e1ee3ebe95ee9199fb8ceaec51fcb8bdbf62c0a46fd27b25c94a80b0",
        "f60fadd2bb50b1d55f823f3a25c5bd3de6712c9784e20cdd43e0087c5500569d",
        (312, 128262, 119, 70, 82, 22),
    ),
}
COUNT_KEYS = ("bodies", "cells", "pinned_bodies", "resting_bodies", "static_faces", "beam_count")
NEW_FIELDS = ("pin_spec", "manipulation")  # the body fields the pin specs added
MASTER = 73
UNIFORM = {  # the v5 box world, every body pinned, every mode and kind equally likely, a few beams
    "scene_cells": 3000,
    "world_well": False,
    "pinned_body_fraction": 1.0,
    "pin_mode_weights": (1.0, 1.0, 1.0, 1.0, 1.0),
    "manipulation_weights": (1.0, 1.0, 1.0, 1.0, 1.0),
    "beam_fraction": 0.2,
}
VOXEL = {  # the v6 world with the small library of test_scenes_v6
    "body_shapes": "voxel",
    "shape_library_size": 12,
    "shape_library_seed": 7,
    "shape_cell_range": (27, 300),
}


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def quad_normal(corners) -> np.ndarray:
    c = np.asarray(corners, dtype=float)
    n = np.cross(c[2] - c[0], c[3] - c[1])
    return n / np.linalg.norm(n)


def expected_mask(body: S.BodySpec, grid, occupancy=None) -> torch.Tensor:
    """[P] bool: `pinning.pin_mask` of the body's spec at the grid's corners."""
    mask = P.pin_mask(body.pin_spec, body.cell_counts, occupancy)[0]
    lat = grid.corner_lattice
    return mask[lat[:, 0], lat[:, 1], lat[:, 2]]


class TestDefaultWeightsReproduceTheV7Scenes(unittest.TestCase):
    def test_config_is_the_campaigns(self):
        cfg = TrainConfig(**V7)
        self.assertEqual(cfg.pin_mode_weights, (1.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(cfg.manipulation_weights, (1.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(cfg.seed, MASTER)
        if not V7_FILE.exists():
            self.skipTest(f"{V7_FILE} is not present in this checkout")
        self.assertEqual(TrainConfig.load(V7_FILE).to_dict(), cfg.to_dict())

    def test_recorded_scenes(self):
        """The default weights: every body of the recorded scenes as before, the pinned bodies with the face spec of
        their face and the held manipulation, the free bodies with neither."""
        cfg = TrainConfig(**V7)
        for seed, (bodies_sha, scene_sha, counts) in RECORDED.items():
            scene = S.sample_scene(cfg.seed, seed, cfg)
            d = dataclasses.asdict(scene)
            for b, body in zip(d["bodies"], scene.bodies, strict=True):
                spec, manip = (b.pop(k) for k in NEW_FIELDS)
                if body.pinned:
                    self.assertEqual(spec, P.face_spec(body.pins), body)
                    self.assertEqual(manip, {"kind": "held"})
                else:
                    self.assertEqual((spec, manip), (None, None))
            summary = S.scene_summary(scene)
            self.assertEqual(tuple(summary[k] for k in COUNT_KEYS), counts, seed)
            self.assertEqual(summary["pin_modes"], {"face": counts[2], **dict.fromkeys(P.PIN_MODES[1:], 0)})
            self.assertEqual(summary["manipulations"], {"held": counts[2], **dict.fromkeys(P.MANIPULATIONS[1:], 0)})
            self.assertEqual(_sha(d["bodies"]), bodies_sha, seed)
            self.assertEqual(_sha(d), scene_sha, seed)

    def test_the_new_streams_are_the_ninth_and_tenth_children(self):
        ss = np.random.SeedSequence([MASTER, 1, 0, S.STREAM_TAG])
        before = [c.generate_state(4).tolist() for c in ss.spawn(8)]
        ss = np.random.SeedSequence([MASTER, 1, 0, S.STREAM_TAG])
        after = [c.generate_state(4).tolist() for c in ss.spawn(10)]
        self.assertEqual(after[:8], before)
        self.assertEqual(len({tuple(a) for a in after}), 10)

    def test_the_pin_spec_stream_moves_no_other_draw(self):
        """Uniform pin modes with the held manipulation: the same bodies are pinned, with the same sizes, materials,
        poses and positions (the placement is untouched); only the pin spec, the pin name and the pinned contact
        faces (which stand off another face) change. The mix pins a superset as before."""
        base = TrainConfig(scene_cells=3000, world_well=False)
        modes = dataclasses.replace(base, pin_mode_weights=(1.0, 1.0, 1.0, 1.0, 1.0))
        strip = lambda b: dataclasses.replace(b, pins="none", pin_spec=None, manipulation=None)  # noqa: E731
        non_face = 0
        for seed in range(3):
            a, b = S.sample_scene(MASTER, seed, base), S.sample_scene(MASTER, seed, modes)
            self.assertEqual([x.pinned for x in a.bodies], [x.pinned for x in b.bodies])
            self.assertEqual([strip(x) for x in a.bodies], [strip(x) for x in b.bodies])
            self.assertEqual(a.contact, b.contact)
            regular = lambda sc: sc.static_faces[: len(sc.static_faces) - sc.placement["pinned_contact_faces"]]  # noqa: E731
            self.assertEqual(regular(a), regular(b))
            non_face += sum(1 for x in b.bodies if x.pinned and x.pin_spec["mode"] != "face")
        self.assertGreater(non_face, 0)
        every = S.sample_scene(MASTER, 0, modes, mix=S.SceneMix(1.0, 0.0))
        self.assertTrue(all(x.pinned for x in every.bodies))
        default = S.sample_scene(MASTER, 0, modes)
        for x, y in zip(default.bodies, every.bodies, strict=True):
            if x.pinned:
                self.assertEqual((x.pin_spec, x.manipulation), (y.pin_spec, y.manipulation))

    def test_invalid_weights(self):
        for bad in ((1.0, 1.0), (0.0,) * 5, (1.0, -1.0, 0.0, 0.0, 0.0)):
            with self.assertRaises(ValueError):
                S.sample_scene(MASTER, 0, TrainConfig(scene_cells=300, pin_mode_weights=bad))
            with self.assertRaises(ValueError):
                S.sample_scene(MASTER, 0, TrainConfig(scene_cells=300, manipulation_weights=bad))


class TestUniformWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = TrainConfig(**UNIFORM)
        cls.voxel_cfg = TrainConfig(**{**UNIFORM, **VOXEL, "beam_fraction": 0.0})
        cls.scenes = [S.sample_scene(MASTER, seed, cls.cfg) for seed in range(8)]
        cls.voxel_scenes = [S.sample_scene(MASTER, seed, cls.voxel_cfg) for seed in range(2)]
        cls.bodies = [b for sc in cls.scenes + cls.voxel_scenes for b in sc.bodies]
        cls.grids = GridCache("cpu")
        cls.aug = Augmenter("cpu")

    def test_every_mode_and_kind_appears(self):
        self.assertGreaterEqual(len(self.bodies), 50)
        modes = collections.Counter(b.pin_spec["mode"] for b in self.bodies)
        kinds = collections.Counter(b.manipulation["kind"] for b in self.bodies)
        self.assertEqual(set(modes), set(P.PIN_MODES))
        self.assertEqual(set(kinds), set(P.MANIPULATIONS))
        for b in self.bodies:
            self.assertTrue(b.pinned)
            self.assertEqual(b.velocity, (0.0, 0.0, 0.0))
            self.assertFalse(b.resting)
            spec = b.pin_spec
            if spec["mode"] == "face":
                self.assertEqual(b.pins, FACE_PINS[spec["face"]])
                if b.beam:
                    self.assertIn(b.pins, S.BEAM_END_FACES)  # a beam's face pin is one of its end faces
            else:
                self.assertEqual(b.pins, "spec")
            if spec["mode"] == "points":
                self.assertNotEqual(b.manipulation["kind"], "hanging")  # no face to turn upward: held instead
            if b.manipulation["kind"] == "separate":
                self.assertEqual(spec["mode"], "two_patches")
        for sc in self.scenes + self.voxel_scenes:
            summary = S.scene_summary(sc)
            self.assertEqual(sum(summary["pin_modes"].values()), summary["pinned_bodies"])
            self.assertEqual(sum(summary["manipulations"].values()), summary["pinned_bodies"])
            self.assertEqual(
                summary["pin_modes"], {m: sum(1 for b in sc.bodies if b.pin_spec["mode"] == m) for m in P.PIN_MODES}
            )
            json.dumps(summary)

    def test_realised_pins_equal_the_mask(self):
        """Every grid's pinned corner set is `pinning.pin_mask` of the body's spec (the present corners of a voxel
        shape), the pinned corners sit at the rigid pose with zero velocity, and the batch builds."""
        seen_small = 0
        for sc, library in [(s, None) for s in self.scenes] + [
            (s, shape_library(**s.shape_library)) for s in self.voxel_scenes
        ]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # one or two pinned corners: the reference-frame fallback
                gs, X, V, _, _ = S.realise(sc, self.grids, self.aug, "cpu", torch.float64)
            off = 0
            for g, b in zip(gs, sc.bodies, strict=True):
                occ = None if b.shape is None else library[b.shape]
                expect = expected_mask(b, g, occ)
                self.assertTrue(torch.equal(g.pinned_mask, expect), (b.pin_spec, b.shape))
                self.assertGreater(g.pinned.numel(), 0)
                seen_small += int(g.pinned.numel() < 3)
                Xb, Vb = X[off : off + g.P], V[off : off + g.P]
                off += g.P
                pose = S.rigid_pose(b, g.rest, sc.h)
                self.assertLess((Xb[g.pinned] - pose[g.pinned]).abs().max().item(), 1e-9)
                self.assertEqual(Vb[g.pinned].abs().max().item(), 0.0)
            batch = Batch.build(gs, "cpu")
            self.assertEqual(batch.free_objects.tolist(), [False] * len(gs))
            self.assertEqual(int(batch.pinned.sum()), sum(int(g.pinned.numel()) for g in gs))
        self.assertGreater(seen_small, 0)  # the points mode gives pins of one or two corners

    def test_json_round_trip(self):
        for sc in self.scenes[:3] + self.voxel_scenes[:1]:
            back = S.SceneV5.from_dict(json.loads(json.dumps(dataclasses.asdict(sc))))
            self.assertEqual(back, sc)
            self.assertEqual(dataclasses.asdict(back), dataclasses.asdict(sc))
            for a, b in zip(back.bodies, sc.bodies, strict=True):
                self.assertEqual(P.pin_key(a.pin_spec), P.pin_key(b.pin_spec))
        # a record written before the pin specs existed: a face pin reads as its face spec held at its pose, so the
        # recorded scenes compare equal to fresh ones; a free body stays free
        d = dataclasses.asdict(S.sample_scene(MASTER, 0, TrainConfig(scene_cells=1500, world_well=False)))
        for b in d["bodies"]:
            for k in NEW_FIELDS:
                b.pop(k)
        old = S.SceneV5.from_dict(d)
        self.assertTrue(any(b.pinned for b in old.bodies) and any(not b.pinned for b in old.bodies))
        for b in old.bodies:
            if b.pinned:
                self.assertEqual((b.pin_spec, b.manipulation), (P.face_spec(b.pins), {"kind": "held"}))
            else:
                self.assertEqual((b.pin_spec, b.manipulation), (None, None))
        self.assertEqual(old, S.sample_scene(MASTER, 0, TrainConfig(scene_cells=1500, world_well=False)))

    def test_hanging_bodies_face_up(self):
        """A hanging body's `pinning.hanging_face` has its outward normal along +y, and its lowest point keeps the
        usual height above the ground."""
        seen = 0
        for sc in self.scenes + self.voxel_scenes:
            for i, b in enumerate(sc.bodies):
                lowest = b.position[1] - S.half_extents(b.cell_counts, b.quaternion, sc.h)[1]
                self.assertGreaterEqual(lowest / sc.h, (S.FIRST_BODY_CELLS[0] if i == 0 else S.GROUND_CELLS) - 1e-9)
                if b.manipulation["kind"] != "hanging":
                    continue
                seen += 1
                face = P.hanging_face(b.pin_spec)
                self.assertIsNotNone(face)
                n = S.rotation_matrix(b.quaternion) @ np.asarray(S.FACE_NORMALS[face], dtype=float)
                self.assertTrue(np.allclose(n, [0.0, 1.0, 0.0], atol=1e-9), (b.pin_spec, n))
                self.assertLessEqual(lowest, self.cfg.placement_height + 1e-9)
        self.assertGreater(seen, 5)
        # the pose helper: face up is face down of the opposite face, every face, any yaw
        for face in range(6):
            q = S.face_up_quaternion(face, 0.7)
            n = S.rotation_matrix(q) @ np.asarray(S.FACE_NORMALS[face], dtype=float)
            self.assertTrue(np.allclose(n, [0.0, 1.0, 0.0], atol=1e-12))
            self.assertEqual(q, S.face_down_quaternion(face ^ 1, 0.7))

    def test_pinned_contact_faces_of_the_non_face_pins(self):
        """Every pinned body but the points pins is a candidate: its quad is never parallel to the pinned face of a
        face pin or to the upward face (`pinning.hanging_face`) of a patch, strip or two_patches pin."""
        cfg = dataclasses.replace(self.cfg, pinned_contact_face_fraction=1.0, static_face_count_range=(0, 0))
        checked = 0
        for seed in range(4):
            scene = S.sample_scene(MASTER, seed, cfg)
            p = scene.placement
            points = sum(1 for b in scene.bodies if b.pin_spec["mode"] == "points")
            self.assertEqual(p["pinned_contact_candidates"], len(scene.bodies) - points)
            self.assertEqual(p["pinned_contact_faces"] + p["pinned_contact_faces_dropped"], len(scene.bodies) - points)
            faces = scene.static_faces[len(scene.static_faces) - p["pinned_contact_faces"] :]
            for corners, owner in zip(faces, p["pinned_contact_face_owners"], strict=True):
                b = scene.bodies[owner]
                self.assertNotEqual(b.pin_spec["mode"], "points")
                avoid = b.pin_spec["face"] if b.pin_spec["mode"] == "face" else P.hanging_face(b.pin_spec)
                R = S.rotation_matrix(b.quaternion)
                local = R.T @ quad_normal(corners)  # along the face's axis (the diagonal cross product: +axis)
                axis = int(np.argmax(np.abs(local)))
                self.assertAlmostEqual(abs(local[axis]), 1.0, places=9)
                offset = R.T @ (np.asarray(corners, dtype=float).mean(0) - np.asarray(b.position))  # which side
                self.assertNotEqual(2 * axis + int(offset[axis] > 0), avoid, (b.pin_spec, local, offset))
                checked += 1
        self.assertGreater(checked, 10)


class TestOneCornerPin(unittest.TestCase):
    def test_one_and_two_corner_pins_realise(self):
        """A points pin of one corner (and of two) builds its grid with the reference-frame fallback (warned) and
        realises with exactly that corner pinned; the batch builds."""
        scene = S.sample_scene(MASTER, 0, TrainConfig(scene_cells=300, world_well=False, pinned_body_fraction=1.0))
        nx, ny, nz = scene.bodies[0].cell_counts
        for corners in ([[0, 0, 0]], [[nx, 0, nz], [nx, ny, nz]]):
            spec = {"mode": "points", "corners": corners}
            body = dataclasses.replace(scene.bodies[0], pins="spec", pin_spec=spec, manipulation={"kind": "held"})
            one = dataclasses.replace(scene, bodies=[body, *scene.bodies[1:]])
            grids, aug = GridCache("cpu"), Augmenter("cpu")
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                gs, _X, _V, _, _ = S.realise(one, grids, aug, "cpu")
            self.assertTrue(any("fewer than three" in str(x.message) for x in w))
            g = gs[0]
            self.assertEqual(g.pinned.numel(), len(corners))
            self.assertEqual(sorted(g.corner_lattice[g.pinned].tolist()), sorted(corners))
            self.assertTrue(torch.equal(g.pinned_mask, expected_mask(body, g)))
            self.assertIs(grids.get(body.cell_counts, spec), g)  # cached by the spec's key
            self.assertEqual(grids.get(body.cell_counts, spec).key[2], "mask")
            Batch.build(gs, "cpu")
        # a face spec shares the grid of its face name; a different spec is a different grid
        grids = GridCache("cpu")
        self.assertIs(grids.get((3, 4, 5), {"mode": "face", "face": 4}), grids.get((3, 4, 5), "zmin_face"))
        self.assertEqual(grids.get((3, 4, 5), "zmin_face").pins, "zmin_face")
        patch = grids.get((3, 4, 5), {"mode": "patch", "face": 4, "rect": [0, 0, 1, 1]})
        self.assertEqual(patch.pinned.numel(), 4)
        self.assertEqual(len(grids.grids), 2)


if __name__ == "__main__":
    unittest.main()
