# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SceneSourceV5 (design chapter 4): today's scenes on the chapter 1 builder, one Newton world per scene."""

import gc
import math
import unittest

import numpy as np
import torch
import warp as wp

import newton
from experiments.lido import pinning, scenes_v5
from experiments.lido.augment import Augmenter
from experiments.lido.grid import GridCache
from experiments.lido.scenes import contact_stiffness_floor
from experiments.lido.units import lame
from experiments.nio.jobs import Job
from experiments.nio.scenes import NIOSceneConfig, SceneSource, SceneSourceV5


def device():
    return "cuda:0" if wp.get_cuda_device_count() > 0 else "cpu"


def np_of(a):
    return a.numpy() if hasattr(a, "numpy") else np.asarray(a)


def tiny_config(**over) -> NIOSceneConfig:
    """A few bodies of 2 to 3 cells per side in a small column, every scene feature on."""
    base = {
        "scene_cells": 48,
        "body_sides": (2, 3),
        "placement_height": 0.2,
        "placement_gap_cells": (1, 2),
        "pinned_body_fraction": 0.5,
        "resting_body_fraction": 0.3,
        "static_face_count_range": (1, 2),
        "static_face_size_cells": (2, 4),
        "scene_curriculum": False,
        "pinned_contact_face_fraction": 0.5,
        "world_well": True,
        "beam_fraction": 0.2,
        "beam_sides": ((2, 3), (2, 3), (4, 6)),
        "pin_mode_weights": (0.4, 0.2, 0.2, 0.1, 0.1),
        "manipulation_weights": (0.4, 0.2, 0.2, 0.1, 0.1),
        "worlds_per_batch": 2,
        "validation_batches": 2,
    }
    base.update(over)
    return NIOSceneConfig(**base)


def body_rows(model):
    """(corner_start [B], corner_count [B], body_world [B]) as numpy."""
    nio = model.nio
    return np_of(nio.body_corner_start), np_of(nio.body_corner_count), np_of(nio.body_world)


def legacy_world_positions(scene, body, grid, h, t):
    """Pinned corners of a manipulated body at manipulation time ``t`` in the world frame, metres, in the order of
    ``grid.pinned``: today's ``body_pinning`` and ``pinning.prescribed_pinned`` (`scenes_v5.py:1262-1285`)."""
    manip, groups, R, offset = scenes_v5.body_pinning(body, grid, h)
    rest = grid.rest[grid.pinned].detach().to("cpu", torch.float64)
    pos = pinning.prescribed_pinned(manip, rest, groups, t)
    return (pos @ torch.tensor(R).T + torch.tensor(offset)).numpy() * h, rest.numpy()


class TestSceneSourceV5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = torch.device(device())

    def source(self, config=None, seed=7):
        return SceneSourceV5(config=config or tiny_config(), seed=seed, device=self.dev)

    def test_train_builds_one_world_per_scene(self):
        config = tiny_config()
        src = self.source(config)
        self.assertIsInstance(src, SceneSource)
        model, dt = src.train(Job(seed=0, K=2, H=3), epoch=1)
        self.assertEqual(dt, config.time_step)
        self.assertEqual(model.world_count, 2)
        self.assertEqual(len(src.scenes), 2)
        self.assertEqual(model.up_axis, newton.Axis.Y)
        starts, _counts, worlds = body_rows(model)
        bodies = [len(s.bodies) for s in src.scenes]
        self.assertEqual(len(starts), sum(bodies))
        self.assertEqual(worlds.tolist(), [0] * bodies[0] + [1] * bodies[1])
        np.testing.assert_allclose(np_of(model.gravity)[:2], [[0.0, -9.81, 0.0]] * 2)  # [W + 1]: the global slot last
        for scene in src.scenes:
            self.assertFalse(scene.validation)
            self.assertGreater(len(scene.bodies), 1)
        # one hex per cell of the scene, one corner table row per lattice corner
        hex_body = np_of(model.nio.hex_body)
        for b, spec in enumerate([body for s in src.scenes for body in s.bodies]):
            self.assertEqual(int((hex_body == b).sum()), spec.cells)

    def test_shapes_carry_the_contact_constants_and_the_model_their_means(self):
        config = tiny_config()
        src = self.source(config)
        model, dt = src.train(Job(seed=1, K=1, H=1), epoch=1)
        shape_world = np_of(model.shape_world)
        ke = np_of(model.shape_material_ke)
        kd = np_of(model.shape_material_kd)
        mu = np_of(model.shape_material_mu)
        flags = np_of(model.shape_flags)
        self.assertEqual(
            len(shape_world), 2 * 2
        )  # a ground plane and one static mesh per world (the well guarantees faces)
        self.assertEqual(int((flags & int(newton.ShapeFlags.COLLIDE_SHAPES)).sum()), 0)
        self.assertEqual(int(((flags & int(newton.ShapeFlags.COLLIDE_PARTICLES)) > 0).sum()), 4)
        expected = []
        g = math.sqrt(sum(v * v for v in config.gravity))
        for w, scene in enumerate(src.scenes):
            c = scene.contact
            E_ref = math.exp(sum(math.log(b.material["E"]) for b in scene.bodies) / len(scene.bodies))
            floor = 0.0
            for b in scene.bodies:
                nx, ny, nz = b.cell_counts
                n_face = max(ny * nz, nx * nz, nx * ny)
                floor = max(
                    floor,
                    contact_stiffness_floor(
                        b.material["rho"], g, scene.h, b.cells, n_face, config.contact_static_penetration_max
                    ),
                )
            ke_w = max(c["kappa_drawn"] * E_ref * scene.h, floor)
            expected.append((ke_w, c["beta"] * ke_w * dt, c["mu_f"]))
            rows = shape_world == w
            self.assertEqual(int(rows.sum()), 2)
            np.testing.assert_allclose(ke[rows], ke_w, rtol=1e-5)
            np.testing.assert_allclose(kd[rows], c["beta"] * ke_w * dt, rtol=1e-5)
            np.testing.assert_allclose(mu[rows], c["mu_f"], rtol=1e-6)
        self.assertAlmostEqual(model.soft_contact_ke, math.exp(sum(math.log(e[0]) for e in expected) / 2), places=3)
        self.assertAlmostEqual(model.soft_contact_kd, math.exp(sum(math.log(e[1]) for e in expected) / 2), places=6)
        self.assertAlmostEqual(model.soft_contact_mu, sum(e[2] for e in expected) / 2, places=6)
        self.assertNotAlmostEqual(expected[0][0], expected[1][0])

    def test_seeds_and_pins_match_the_legacy_realise(self):
        config = tiny_config(worlds_per_batch=1)
        src = self.source(config)
        model, dt = src.train(Job(seed=2, K=1, H=1), epoch=3)
        scene = src.scenes[0]
        grids, aug = GridCache(self.dev), Augmenter(self.dev)
        gs, X, V, _material, _contact = scenes_v5.realise(scene, grids, aug, self.dev)
        h = scene.h
        q = np_of(model.nio.corner_q)
        qd = np_of(model.nio.corner_qd)
        inv_mass = np_of(model.nio.corner_inv_mass)
        lattice = np_of(model.nio.corner_lattice)
        starts, counts, _ = body_rows(model)
        X, V = X.cpu().numpy(), V.cpu().numpy()
        offset = 0
        for b, grid in enumerate(gs):
            rows = slice(int(starts[b]), int(starts[b] + counts[b]))
            self.assertEqual(counts[b], grid.P)
            legacy_lattice = grid.rest.round().to(torch.int64).cpu().numpy()
            order = {tuple(v): i for i, v in enumerate(legacy_lattice.tolist())}
            take = np.array([order[tuple(v)] for v in lattice[rows].tolist()]) + offset
            np.testing.assert_allclose(q[rows], X[take] * h, atol=2e-5)
            np.testing.assert_allclose(qd[rows], V[take] * h / dt, atol=2e-4)
            pinned_new = {tuple(v) for v in lattice[rows][inv_mass[rows] == 0.0].tolist()}
            pinned_old = {tuple(v) for v in legacy_lattice[grid.pinned.cpu().numpy()].tolist()}
            self.assertEqual(pinned_new, pinned_old)
            offset += grid.P
        # the proxy particles sit on the deformed corners
        nio = model.nio
        corners = np_of(nio.hex_corners)[np_of(nio.proxy_cell)]  # [Vc, 8]
        weights = np_of(nio.proxy_weights)
        expected = (q[corners] * weights[:, :, None]).sum(1)
        np.testing.assert_allclose(np_of(model.particle_q)[np_of(nio.proxy_particle)], expected, atol=1e-5)

    def test_train_is_deterministic_in_seed_job_and_epoch(self):
        src = self.source()
        job = Job(seed=3, K=1, H=1)
        a, _ = src.train(job, epoch=2)
        seeds_a = [s.seed for s in src.scenes]
        b, _ = src.train(job, epoch=2)
        np.testing.assert_array_equal(np_of(a.nio.corner_q), np_of(b.nio.corner_q))
        self.assertEqual([s.seed for s in src.scenes], seeds_a)
        c, _ = src.train(job, epoch=5)
        self.assertNotEqual([s.seed for s in src.scenes], seeds_a)
        self.assertEqual([s.seed for s in src.scenes], [scenes_v5.epoch_scene_seed(5, 3 * 2 + w) for w in range(2)])
        d, _ = src.train(Job(seed=4, K=1, H=1), epoch=2)
        self.assertEqual([s.seed for s in src.scenes], [scenes_v5.epoch_scene_seed(2, 4 * 2 + w) for w in range(2)])
        self.assertIsNot(c, d)

    def test_validation_batches_are_fixed_held_out_scenes(self):
        config = tiny_config()
        src = self.source(config)
        batches = src.validation()
        self.assertEqual(len(batches), config.validation_batches)
        seeds = []
        for model, dt in batches:
            self.assertEqual(model.world_count, 2)
            self.assertEqual(dt, config.time_step)
        held = [scenes_v5.held_out_scene(7, i, config) for i in range(4)]
        again = src.validation()
        for (m1, _), (m2, _) in zip(batches, again, strict=True):
            np.testing.assert_array_equal(np_of(m1.nio.corner_q), np_of(m2.nio.corner_q))
        for scene in src.scenes:  # the scenes of the last batch built
            self.assertTrue(scene.validation)
            seeds.append(scene.seed)
        self.assertEqual(seeds, [2, 3])
        self.assertEqual([b.cell_counts for b in held[2].bodies], [b.cell_counts for b in src.scenes[0].bodies])

    def test_prescribe_moves_the_manipulated_pins_as_today(self):
        kinds = {
            "translate": ((1.0, 0.0, 0.0, 0.0, 0.0), 2),
            "rotate": ((1.0, 0.0, 0.0, 0.0, 0.0), 3),
            "separate": ((0.0, 0.0, 0.0, 0.0, 1.0), 4),
        }
        for kind, (pin_weights, index) in kinds.items():
            with self.subTest(kind=kind):
                weights = tuple(1.0 if name == kind else 0.0 for name in pinning.MANIPULATIONS)
                config = tiny_config(
                    pinned_body_fraction=1.0,
                    resting_body_fraction=0.0,
                    beam_fraction=0.0,
                    pin_mode_weights=pin_weights,
                    manipulation_weights=weights,
                    worlds_per_batch=2,
                )
                src = self.source(config)
                model, dt = src.train(Job(seed=index, K=1, H=1), epoch=1)
                grids = GridCache("cpu")
                state = model.state()
                before = np_of(state.nio.corner_q).copy()
                steps = torch.tensor([3, 7], dtype=torch.int64, device=self.dev)
                src.prescribe(model, state, steps, dt)
                q, qd = np_of(state.nio.corner_q), np_of(state.nio.corner_qd)
                starts, counts, _worlds = body_rows(model)
                lattice = np_of(model.nio.corner_lattice)
                inv_mass = np_of(model.nio.corner_inv_mass)
                moved = 0
                b = 0
                for w, scene in enumerate(src.scenes):
                    for body in scene.bodies:
                        rows = slice(int(starts[b]), int(starts[b] + counts[b]))
                        grid = grids.get(body.cell_counts, body.grid_pins)
                        t = float(steps[w])
                        expected, rest = legacy_world_positions(scene, body, grid, scene.h, t)
                        previous, _ = legacy_world_positions(scene, body, grid, scene.h, t - 1.0)
                        order = {tuple(v): i for i, v in enumerate(rest.round().astype(int).tolist())}
                        pinned_rows = np.nonzero(inv_mass[rows] == 0.0)[0]
                        take = np.array([order[tuple(v)] for v in lattice[rows][pinned_rows].tolist()])
                        np.testing.assert_allclose(q[rows][pinned_rows], expected[take], atol=2e-5)
                        np.testing.assert_allclose(
                            qd[rows][pinned_rows], (expected[take] - previous[take]) / dt, atol=2e-3
                        )
                        free_rows = np.nonzero(inv_mass[rows] > 0.0)[0]
                        np.testing.assert_array_equal(q[rows][free_rows], before[rows][free_rows])
                        moved += int(np.abs(q[rows][pinned_rows] - before[rows][pinned_rows]).max() > 1e-6)
                        b += 1
                self.assertGreater(moved, 0)

    def test_held_pins_have_no_schedule(self):
        config = tiny_config(pinned_body_fraction=1.0, manipulation_weights=(1.0, 0.0, 0.0, 0.0, 0.0))
        src = self.source(config)
        model, dt = src.train(Job(seed=0, K=1, H=1), epoch=1)
        self.assertTrue(src.schedules[model].empty)
        state = model.state()
        before = np_of(state.nio.corner_q).copy()
        src.prescribe(model, state, torch.tensor([4, 4], device=self.dev), dt)
        np.testing.assert_array_equal(np_of(state.nio.corner_q), before)
        # a released model takes its schedule with it
        del model, state
        gc.collect()
        self.assertEqual(len(src.schedules), 0)

    def test_voxel_bodies_build_from_the_library(self):
        config = tiny_config(
            body_shapes="voxel", shape_library_size=3, shape_cell_range=(8, 40), scene_cells=40, beam_fraction=0.0
        )
        src = self.source(config)
        model, _ = src.train(Job(seed=0, K=1, H=1), epoch=1)
        hex_body = np_of(model.nio.hex_body)
        bodies = [body for s in src.scenes for body in s.bodies]
        self.assertTrue(any(body.shape is not None for body in bodies))
        for b, spec in enumerate(bodies):
            self.assertEqual(int((hex_body == b).sum()), spec.cells)

    def test_config_round_trips_through_a_dict(self):
        config = tiny_config()
        self.assertEqual(NIOSceneConfig.from_dict(config.to_dict()), config)
        with self.assertRaises(TypeError):
            NIOSceneConfig(no_such_field=1)


class TestLameHelper(unittest.TestCase):
    def test_material_arguments_are_the_lame_parameters(self):
        mu, lam = lame(1.0e5, 0.3)
        self.assertAlmostEqual(mu, 1.0e5 / (2 * 1.3))
        self.assertAlmostEqual(lam, 1.0e5 * 0.3 / (1.3 * 0.4))


if __name__ == "__main__":
    unittest.main()
