# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pinned beams in the v5/v6 scene generator (v7, Anka 2026-10-05: "add a bit of pinned example to the training set";
design spec section 13, module docstring of `scenes_v5`): beam_fraction 0 reproduces the recorded generator bit for
bit, fraction 1 makes every body a pinned beam within `beam_sides` clamped at an end face, fraction 0.5 gives a
plausible count that the pinned statistics include, the beam stream leaves the body stream's draws in place, the
config validation and the JSON round trip, and a mixed voxel-and-beam scene through `runner.scene_batch` on the CPU
(with the step's preparation) and, when a GPU is available, on CUDA."""

import dataclasses
import hashlib
import json
import math
import unittest

import numpy as np
import torch

from experiments.lido import scenes_v5 as S
from experiments.lido.augment import Augmenter
from experiments.lido.config import TrainConfig
from experiments.lido.fusion import Fusion
from experiments.lido.grid import FACE_PINS, GridCache
from experiments.lido.network import Net
from experiments.lido.runner import scene_batch
from experiments.lido.step import Step
from experiments.lido.tests.test_scene_runner import scene_cfg

MASTER = 73
SEEDS = range(1, 6)
BOX = {"scene_cells": 3000, "world_well": False}  # the v5 world, about 5-11 bodies
VOXEL = {  # the v6 world with the small library of test_scenes_v6, about 30 bodies
    "scene_cells": 3000,
    "body_shapes": "voxel",
    "shape_library_size": 12,
    "shape_library_seed": 7,
    "shape_cell_range": (27, 300),
}
CONFIGS = {"box": BOX, "voxel": VOXEL}
# Recorded on 2026-10-05 from the generator BEFORE the beam stream existed (sample_scene(MASTER, seed, cfg) of the two
# configs above): the SHA-256 of json.dumps(sort_keys=True) of the body list, of the whole scene (dataclasses.asdict)
# and of scene_summary, then bodies, cells, pinned_bodies, resting_bodies and static_faces of the summary.
RECORDED = {
    ("box", 1): (
        "e3c9123599a099a9a91642e9a8f27a01ab22b73e2601ada35f2923092e234f8f",
        "b720d6cbee07f51843955e4725a7c4541f2e65b64b9e18469d8d88bbbae09a0e",
        "3f01d10ed8e86a8a471d7a20504c890c9f99e6aae174e81d31ecbc52c7bd2710",
        (11, 3006, 2, 4, 4),
    ),
    ("box", 2): (
        "ce250f22e6de747599122818170be2563a065e1d95c4d2f5381b5eec79f75208",
        "e303e02f5944ea810a6390e6bcdd233de00f47e873732c4f3756f4237dc84386",
        "f349a68d2197a9626ae53f91e7ed045ad734967f9dbbc34d360796229dfc6067",
        (5, 3570, 1, 1, 8),
    ),
    ("box", 3): (
        "c1740f2c2b69224db2d92b02ebe9fc851b5823969b3bd560aa6d28b2ecac8c2a",
        "8674036d57318748b99d488c50b5562e9a53b278bfb9ad6ffb03bff4813b573c",
        "d064c882b8a03763d7b1b5f5c8de006760b6ecd74bc1ca4269010c149ee09563",
        (8, 3060, 3, 3, 9),
    ),
    ("box", 4): (
        "00848cd5c7a4abbd9228490022e292ac530a66443b0c2c7fd67219201b9eeda5",
        "dac6d4d2090f329b1a66f736a34aa6b30cccd0e3aa38581ac47f6a104fc55ba3",
        "c35d11b13960a577b2147db3efd1dd9dfd49142b084928ccd35e3addb6369059",
        (9, 3099, 2, 1, 4),
    ),
    ("box", 5): (
        "58542840c83dd206a3949f3aaa5877765f33f98b91ff3b52039ac4a8d956b6c1",
        "aa99c235f7346119bd132e0230c54185d493b0bdcf09f58e22d4ba513b50d808",
        "9a9d775fd633346eae7e3dff2aa0335c41e9bee6e7c3e74daa7e6b74ce593db1",
        (8, 3701, 3, 1, 7),
    ),
    ("voxel", 1): (
        "29016d74f5a561e12ceb25c60fda925bcbee90af367977e43f68870661af3942",
        "f5d11773fec2fc78f4f8269c3005ac415e0bedb21c0c9bfda89fee5c984832f1",
        "74dc5618755c5733ffafae62dc2ea0af4ed5a1a7a39896518678303557353218",
        (37, 3014, 4, 10, 9),
    ),
    ("voxel", 2): (
        "a702435c8f7ce865eb8e6b89274b7f89e9a2cbfb03a91c670b382500a32842e7",
        "3648bf18b5dfe26e052a89f55fb3d86a455e057c51faa18857d8985e74b473eb",
        "9dee2d02cbe956272a860c5a31b1b9fac8318f2112a9e79b91002b439850f61a",
        (30, 3008, 4, 8, 14),
    ),
    ("voxel", 3): (
        "61710b3dcfee55ca11ac02dd6d1127c6acc0d69b4c9bfc5075d44636ba8c6517",
        "808a1683bb5bf2a2cdfa479abe8e5ae869e5320125f53df1836000a6faf248ca",
        "e92677d9c933e1d2a69fe37b4efebb2d1a760ff13a31b286ff6b2a7a4e77be96",
        (28, 3006, 6, 6, 14),
    ),
    ("voxel", 4): (
        "c512dce5fe1f9ba19eb03c44d126b8a1b11c2a1c11b871ae6bd99bf7c8a73f05",
        "02e71f5dbb310ea5589c48402ae5934fcbf22901e250b6ed5f15e2cbb1f95cba",
        "7de72f5f12a7b8811f1d16a944e37bafba7869734b667e3702ee9e43fc9ddc7a",
        (33, 3093, 11, 5, 15),
    ),
    ("voxel", 5): (
        "148e7ce1da9cfc9978b97bcea8aa54a42029823c396dfd1d0b4b9f79c47586e3",
        "3119232f0428fd7a77cd0be41293e0297ddf249c4d18dcccb7b66e077d80b3b3",
        "42e3b2fa6419eb43375f95bdb773eb8179fc92126f46305cbb068c722a04d9aa",
        (27, 3065, 7, 8, 12),
    ),
}
SUMMARY_KEYS = ("bodies", "cells", "pinned_bodies", "resting_bodies", "static_faces")
BEAM_KEYS = ("beam_count", "beam_cells")  # the summary keys the beams added
PIN_KEYS = ("pin_modes", "manipulations")  # the summary keys the pin specs added (2026-10-06)
PIN_FIELDS = ("pin_spec", "manipulation")  # the body fields the pin specs added
UNTOUCHED = ("material", "seed", "strength", "velocity_dt")  # body-stream draws no pin or rest state rewrites


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def recorded_view(scene: S.SceneV5) -> tuple[str, str, str, dict]:
    """The scene as the recorded generator would have serialised it: the body `beam` flags (all False), the body
    pin spec and manipulation (a face spec held, or None) and the summary's beam and pin keys removed. Returns the
    three digests and the stripped summary."""
    d = dataclasses.asdict(scene)
    for b in d["bodies"]:
        assert b.pop("beam") is False
        for k in PIN_FIELDS:
            b.pop(k)
    summary = S.scene_summary(scene)
    for k in BEAM_KEYS + PIN_KEYS:
        summary.pop(k)
    return _sha(d["bodies"]), _sha(d), _sha(summary), summary


def cfg_of(base: dict, **kw) -> TrainConfig:
    return TrainConfig(**{**base, **kw})


def within_sides(cell_counts, sides) -> bool:
    return all(lo <= n <= hi for n, (lo, hi) in zip(cell_counts, sides, strict=True))


class TestFractionZeroReproducesTheGenerator(unittest.TestCase):
    def test_recorded_scenes(self):
        """beam_fraction 0 (the default): the body lists, the scenes and the summaries of seeds 1..5 of the box and
        the voxel configuration are the recorded ones, bit for bit."""
        for (name, seed), (bodies_sha, scene_sha, summary_sha, counts) in RECORDED.items():
            cfg = cfg_of(CONFIGS[name])
            self.assertEqual(cfg.beam_fraction, 0.0)
            scene = S.sample_scene(MASTER, seed, cfg)
            self.assertFalse(any(b.beam for b in scene.bodies))
            full = S.scene_summary(scene)
            self.assertEqual((full["beam_count"], full["beam_cells"]), (0, 0))
            b_sha, s_sha, m_sha, summary = recorded_view(scene)
            self.assertEqual(tuple(summary[k] for k in SUMMARY_KEYS), counts, (name, seed))
            self.assertEqual(m_sha, summary_sha, (name, seed, summary))
            self.assertEqual(b_sha, bodies_sha, (name, seed))
            self.assertEqual(s_sha, scene_sha, (name, seed))

    def test_the_beam_stream_is_the_eighth_child(self):
        """The first seven children of the SeedSequence are those the generator spawned before: the beam stream
        changes none of the earlier streams."""
        ss = np.random.SeedSequence([MASTER, 1, 0, S.STREAM_TAG])
        before = [c.generate_state(4).tolist() for c in ss.spawn(7)]
        ss = np.random.SeedSequence([MASTER, 1, 0, S.STREAM_TAG])
        after = [c.generate_state(4).tolist() for c in ss.spawn(8)]
        self.assertEqual(after[:7], before)
        self.assertNotIn(after[7], before)


class TestEveryBodyABeam(unittest.TestCase):
    def check_all_beams(self, cfg: TrainConfig, mix: S.SceneMix | None = None) -> set:
        ends = set()
        for seed in SEEDS:
            scene = S.sample_scene(MASTER, seed, cfg, mix=mix)
            self.assertGreater(len(scene.bodies), 0)
            for b in scene.bodies:
                self.assertTrue(b.beam)
                self.assertIsNone(b.shape)
                self.assertIsNone(b.voxels)
                self.assertIn(b.pins, S.BEAM_END_FACES)
                self.assertTrue(b.pinned)
                self.assertFalse(b.resting)
                self.assertTrue(within_sides(b.cell_counts, cfg.beam_sides), b.cell_counts)
                self.assertEqual(b.cells, math.prod(b.cell_counts))
                self.assertEqual(b.velocity, (0.0, 0.0, 0.0))  # a pinned body: no rigid velocity
                self.assertGreater(b.perturbation_scale, 0.0)  # the deformation field of any body
                ends.add(b.pins)
            # the cell budget: the beams count their full cell counts, the last one may exceed the budget
            self.assertGreaterEqual(scene.cells, cfg.scene_cells)
            self.assertLess(scene.cells - scene.bodies[-1].cells, cfg.scene_cells)
            summary = S.scene_summary(scene)
            self.assertEqual(summary["beam_count"], len(scene.bodies))
            self.assertEqual(summary["pinned_bodies"], len(scene.bodies))  # the pinned statistics count the beams
            self.assertEqual(summary["beam_cells"], scene.cells)
            self.assertEqual(summary["resting_bodies"], 0)
            self.assertEqual(summary["voxel_bodies"], 0)
        return ends

    def test_box_world(self):
        cfg = cfg_of(BOX, beam_fraction=1.0)
        self.assertEqual(self.check_all_beams(cfg), set(S.BEAM_END_FACES))

    def test_voxel_world(self):
        """With voxel shapes a beam is still a box (shape None), and the library draw it replaces is still made."""
        cfg = cfg_of(VOXEL, beam_fraction=1.0)
        self.assertEqual(self.check_all_beams(cfg), set(S.BEAM_END_FACES))

    def test_pinned_whatever_the_mix(self):
        """A mix with no pinned bodies (the final curriculum state of an all-free run) keeps every beam clamped."""
        cfg = cfg_of(BOX, beam_fraction=1.0, pinned_body_fraction=0.0, resting_body_fraction=1.0)
        self.check_all_beams(cfg, mix=S.SceneMix(0.0, 1.0))

    def test_named_end_face(self):
        """beam_pin naming a face clamps every beam there; the beam stream still draws the end, so the beams are
        otherwise those of beam_pin "end" (sides, pose and material)."""
        base = S.sample_scene(MASTER, 1, cfg_of(BOX, beam_fraction=1.0))
        for face in S.BEAM_END_FACES:
            scene = S.sample_scene(MASTER, 1, cfg_of(BOX, beam_fraction=1.0, beam_pin=face))
            self.assertTrue(all(b.pins == face for b in scene.bodies))
            self.assertEqual(
                [dataclasses.replace(b, pins="none", pin_spec=None) for b in scene.bodies],
                [dataclasses.replace(b, pins="none", pin_spec=None) for b in base.bodies],
            )

    def test_material_band_applies(self):
        cfg = cfg_of(BOX, beam_fraction=1.0)
        self.assertGreater(cfg.scene_wave_speed_min, 0.0)
        for seed in SEEDS:
            scene = S.sample_scene(MASTER, seed, cfg)
            (rho_lo, rho_hi), (c2_lo, c2_hi) = (scene.placement["material_band"][k] for k in ("rho", "c2"))
            for b in scene.bodies:
                m = b.material
                self.assertTrue(rho_lo - 1e-9 <= m["rho"] <= rho_hi + 1e-9)
                self.assertTrue(c2_lo * (1 - 1e-9) <= m["E"] / m["rho"] <= c2_hi * (1 + 1e-9))

    def test_pinned_contact_faces_reach_the_beams(self):
        """Every beam is a candidate for a pinned contact face (the existing code path): a quad parallel to one of
        its five unpinned faces, so never parallel to the clamped end."""
        cfg = cfg_of(
            BOX, beam_fraction=1.0, pinned_contact_face_fraction=1.0, static_face_count_range=(0, 0), scene_cells=1500
        )
        placed = 0
        for seed in SEEDS:
            scene = S.sample_scene(MASTER, seed, cfg)
            p = scene.placement
            self.assertEqual(p["pinned_contact_candidates"], len(scene.bodies))
            self.assertEqual(p["pinned_contact_faces"] + p["pinned_contact_faces_dropped"], len(scene.bodies))
            faces = scene.static_faces[len(scene.static_faces) - p["pinned_contact_faces"] :]
            for corners, owner in zip(faces, p["pinned_contact_face_owners"], strict=True):
                body = scene.bodies[owner]
                R = S.rotation_matrix(body.quaternion)
                c = np.asarray(corners)
                n = np.cross(c[2] - c[0], c[3] - c[1])
                n /= np.linalg.norm(n)
                local = R.T @ n  # the quad normal in the beam's lattice frame: along the face's axis
                axis = int(np.argmax(np.abs(local)))
                self.assertAlmostEqual(abs(local[axis]), 1.0, places=9)
                # the side of the body the quad lies on (the quad normal's sign comes from the in-plane frame)
                offset = R.T @ (c.mean(0) - np.asarray(body.position))
                half = 0.5 * scene.h * body.cell_counts[axis]
                self.assertGreater(abs(offset[axis]), half)
                self.assertNotEqual(FACE_PINS[2 * axis + (offset[axis] > 0)], body.pins)
                placed += 1
        self.assertGreater(placed, 0)


class TestFractionHalf(unittest.TestCase):
    CFG = cfg_of(BOX, beam_fraction=0.5)

    def test_plausible_count_and_pinned_statistics(self):
        beams = bodies = 0
        for seed in range(1, 17):
            scene = S.sample_scene(MASTER, seed, self.CFG)
            summary = S.scene_summary(scene)
            n_beam = sum(1 for b in scene.bodies if b.beam)
            self.assertEqual(summary["beam_count"], n_beam)
            self.assertEqual(summary["beam_cells"], sum(b.cells for b in scene.bodies if b.beam))
            self.assertGreaterEqual(summary["pinned_bodies"], n_beam)  # the beams plus the mix's pinned bodies
            self.assertEqual(summary["pinned_bodies"], sum(1 for b in scene.bodies if b.pinned and not b.beam) + n_beam)
            for b in scene.bodies:
                if b.beam:
                    self.assertIn(b.pins, S.BEAM_END_FACES)
                    self.assertFalse(b.resting)
                    self.assertTrue(within_sides(b.cell_counts, self.CFG.beam_sides))
                else:
                    self.assertTrue(b.pins == "none" or b.pins in FACE_PINS)
            # with no pinned bodies in the mix the pinned count is the beam count exactly
            only_beams = S.sample_scene(MASTER, seed, self.CFG, mix=S.SceneMix(0.0, 0.3))
            self.assertEqual(S.scene_summary(only_beams)["pinned_bodies"], sum(1 for b in only_beams.bodies if b.beam))
            beams += n_beam
            bodies += len(scene.bodies)
        self.assertGreater(bodies, 30)
        self.assertTrue(0.3 < beams / bodies < 0.7, (beams, bodies))

    def test_body_stream_draws_are_untouched(self):
        """Body k keeps the material, field seed, strength and velocity_dt it draws at beam_fraction 0: the beam
        stream decides the geometry and the clamp only (the body count differs, so over the common prefix)."""
        for seed in SEEDS:
            plain = S.sample_scene(MASTER, seed, cfg_of(BOX)).bodies
            mixed = S.sample_scene(MASTER, seed, self.CFG).bodies
            n = min(len(plain), len(mixed))
            self.assertGreater(n, 0)
            for a, b in zip(plain[:n], mixed[:n], strict=True):
                for k in UNTOUCHED:
                    self.assertEqual(getattr(a, k), getattr(b, k), (seed, k))
                if not b.beam:
                    self.assertEqual(a.cell_counts, b.cell_counts)

    def test_higher_fraction_draws_a_superset(self):
        """The same seed with a higher beam fraction makes beams of a superset of the body indices, with the same
        sides and clamp (one draw set per body whatever the fraction)."""
        for seed in SEEDS:
            low = S.sample_scene(MASTER, seed, cfg_of(BOX, beam_fraction=0.3)).bodies
            high = S.sample_scene(MASTER, seed, cfg_of(BOX, beam_fraction=0.7)).bodies
            n = min(len(low), len(high))
            for a, b in zip(low[:n], high[:n], strict=True):
                if a.beam:
                    self.assertTrue(b.beam)
                    self.assertEqual((a.cell_counts, a.pins), (b.cell_counts, b.pins))

    def test_placement_uses_the_beam_box(self):
        """A beam is placed like any pinned body: its bounding box stands above the ground inside the footprint and
        clear of every other body's box (the resting bodies' supports excepted, which `_place` verifies exactly)."""
        for seed in SEEDS:
            scene = S.sample_scene(MASTER, seed, self.CFG)
            h = scene.h
            ext = np.stack([S.half_extents(b.cell_counts, b.quaternion, h) for b in scene.bodies])
            pos = np.array([b.position for b in scene.bodies])
            lo, hi = pos - ext, pos + ext
            half = 0.5 * scene.placement["footprint"]
            for i, b in enumerate(scene.bodies):
                if not b.beam:
                    continue
                self.assertGreaterEqual(lo[i, 1], S.FIRST_BODY_CELLS[0] * h - 1e-9)
                self.assertTrue(
                    (np.abs(lo[i, [0, 2]]) <= half + 1e-9).all() and (np.abs(hi[i, [0, 2]]) <= half + 1e-9).all()
                )
                for j, other in enumerate(scene.bodies):
                    if j == i or other.resting:
                        continue
                    self.assertFalse(((lo[i] < hi[j]) & (lo[j] < hi[i])).all(), (seed, i, j))


class TestConfigAndJson(unittest.TestCase):
    def test_defaults_and_keys(self):
        cfg = TrainConfig()
        self.assertEqual((cfg.beam_fraction, cfg.beam_pin), (0.0, "end"))
        self.assertEqual(cfg.beam_sides, ((4, 10), (4, 10), (20, 40)))
        loaded = TrainConfig.from_dict({"beam_fraction": 0.3, "beam_sides": [[4, 10], [4, 10], [20, 40]]})
        self.assertEqual((loaded.beam_fraction, loaded.beam_sides), (0.3, ((4, 10), (4, 10), (20, 40))))
        self.assertEqual(TrainConfig.from_dict(loaded.to_dict()), loaded)

    def test_validation(self):
        for bad in (
            {"beam_pin": "xmin_face"},
            {"beam_pin": "both"},
            {"beam_sides": ((4, 10), (20, 40))},
            {"beam_sides": ((0, 10), (4, 10), (20, 40))},
            {"beam_sides": ((10, 4), (4, 10), (20, 40))},
            {"beam_fraction": 1.5},
        ):
            with self.assertRaises(ValueError, msg=bad):
                S.sample_scene(MASTER, 1, cfg_of(BOX, **bad))
        # a config without the keys draws no beams
        plain = S.sample_scene(MASTER, 1, cfg_of(BOX))
        self.assertEqual(S.sample_scene(MASTER, 1, _WithoutBeamKeys(cfg_of(BOX))), plain)

    def test_json_round_trip(self):
        scene = S.sample_scene(MASTER, 1, cfg_of(VOXEL, beam_fraction=0.5))
        self.assertTrue(any(b.beam for b in scene.bodies))
        back = S.SceneV5.from_dict(json.loads(json.dumps(dataclasses.asdict(scene))))
        self.assertEqual(back, scene)
        # a record without the flag (the reference scenes of test_scenes_v5) is a scene without beams
        d = dataclasses.asdict(scene)
        for b in d["bodies"]:
            b.pop("beam")
        self.assertFalse(any(b.beam for b in S.SceneV5.from_dict(d).bodies))


class _WithoutBeamKeys:
    """A config view hiding the beam keys (an older run record)."""

    def __init__(self, cfg):
        self._cfg = cfg

    def __getattr__(self, name):
        if name in ("beam_fraction", "beam_sides", "beam_pin"):
            raise AttributeError(name)
        return getattr(self._cfg, name)


def mixed_scene(cfg: TrainConfig) -> S.SceneV5:
    """The first seed whose scene has both beams and voxel bodies."""
    for seed in range(1, 20):
        scene = S.sample_scene(MASTER, seed, cfg)
        if any(b.beam for b in scene.bodies) and any(b.shape is not None for b in scene.bodies):
            return scene
    raise AssertionError("no mixed scene among the first seeds")


class TestRealiseMixedScene(unittest.TestCase):
    """A voxel-shape configuration with beam_fraction 0.3 (the well on, the v6 default): boxes and voxel shapes mix,
    the beam grids are box grids with the end face clamped."""

    CFG = cfg_of(VOXEL, beam_fraction=0.3)

    @classmethod
    def setUpClass(cls):
        cls.scene = mixed_scene(cls.CFG)

    def check_batch(self, batch, gs, device):
        scene = self.scene
        self.assertEqual(batch.C, scene.cells)
        self.assertTrue(torch.isfinite(batch.X).all() and torch.isfinite(batch.V).all())
        self.assertEqual(tuple(batch.scene.faces.shape), (len(scene.static_faces), 4, 3))
        self.assertEqual(len(gs), len(scene.bodies))
        off = 0
        for g, b in zip(gs, scene.bodies, strict=True):
            X_b, V_b = batch.X[off : off + g.P], batch.V[off : off + g.P]
            off += g.P
            self.assertEqual(g.cell_counts, b.cell_counts)
            if b.beam:
                self.assertEqual(g.kind, "box")
                self.assertEqual(g.pins, b.pins)
                self.assertIn(g.pins, S.BEAM_END_FACES)
                self.assertEqual(g.C, math.prod(b.cell_counts))
                nx, ny, _ = b.cell_counts
                self.assertEqual(g.pinned.numel(), (nx + 1) * (ny + 1))  # the corners of the clamped end face
                # the clamped corners sit at the rigid pose with zero velocity (the field is zero there)
                rigid = S.rigid_pose(b, g.rest, scene.h).to(X_b.dtype)
                self.assertLess((X_b[g.pinned] - rigid[g.pinned]).abs().max().item(), 1e-5)
                self.assertEqual(V_b[g.pinned].abs().max().item(), 0.0)
            else:
                self.assertEqual(g.kind, "voxel")
                self.assertEqual(g.C, b.voxels)
        self.assertEqual(off, batch.X.shape[0])

    def test_cpu_scene_batch_and_step_preparation(self):
        grids, aug = GridCache("cpu"), Augmenter("cpu")
        batch = scene_batch(self.scene, grids, aug, "cpu")
        self.check_batch(batch, batch.grids, "cpu")
        summary = S.scene_summary(self.scene)
        self.assertGreater(summary["beam_count"], 0)
        self.assertGreater(summary["voxel_bodies"], 0)
        self.assertEqual(summary["beam_count"] + summary["voxel_bodies"], summary["bodies"])
        step = Step(Net.from_config(scene_cfg()), Fusion(), aug)
        step.prepare(batch, batch.active, None)
        self.assertTrue(torch.isfinite(batch.E).all() and torch.isfinite(batch.gX).all())

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU (CUDA_VISIBLE_DEVICES=2)")
    def test_gpu_scene_batch(self):
        device = torch.device("cuda")
        grids, aug = GridCache(device), Augmenter(device)
        batch = scene_batch(self.scene, grids, aug, device)
        self.assertEqual(batch.X.device.type, "cuda")
        self.check_batch(batch, batch.grids, device)


if __name__ == "__main__":
    unittest.main()
