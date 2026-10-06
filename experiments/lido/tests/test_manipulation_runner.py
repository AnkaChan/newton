# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pinned manipulation through the runner's advance path (pinning.py, 2026-10-06): a two_patches body under
`separate` follows `pinning.prescribed_pinned` mapped to the world frame step by step while its free corners move;
held pins run bitwise as before the manipulation existed; a scene batch takes the manipulation from the body
fields; with `pre_roll_exempt_manipulated` a scene with hanging or manipulated pins skips the pre-roll (CPU)."""

import math
import unittest
from unittest import mock

import numpy as np
import torch

from experiments.lido import pinning as P
from experiments.lido import runner as RN
from experiments.lido import scenes_v5
from experiments.lido.batch import Batch
from experiments.lido.config import TrainConfig
from experiments.lido.fusion import Fusion
from experiments.lido.grid import Grid
from experiments.lido.network import Net
from experiments.lido.step import Step
from experiments.lido.structs import Material
from experiments.lido.tests import test_scene_runner as TSR
from experiments.lido.tests.test_pinned_bodies_v5 import mixed_scene
from experiments.lido.tests.test_scene_runner import MASTER, make_runner_cpu, scene_cfg
from experiments.lido.units import material_from_si

SMALL = TrainConfig(hidden_dim=24, edge_hidden_dim=12, num_heads=2, contact_hidden_dim=8)
COUNTS = (2, 2, 6)
SPEC = {"mode": "two_patches", "axis": 2, "rect_min": [0, 0, 2, 2], "rect_max": [0, 0, 2, 2]}  # both whole end faces
SEPARATE = {"kind": "separate", "axis": 2, "factor": 1.5, "duration": 100}  # 3 cells of travel: peak 0.045 <= MAX_SPEED
HELD = {"kind": "held"}
QUAT = (0.0, math.sin(math.pi / 12), 0.0, math.cos(math.pi / 12))  # 30 degrees about y
OFFSET = (3.0, 10.0, -2.0)
SI = {"E": 1e5, "nu": 0.3, "rho": 1000.0, "eta": 100.0, "gravity": (0.0, -9.81, 0.0), "h": 0.025, "dt": 1 / 300}


def pinned_grid(spec: dict = SPEC):
    """The box grid of COUNTS with the pin mask of `spec` and the pin groups of its pinned corners (grid order)."""
    mask, groups = P.pin_mask(spec, COUNTS)
    g = Grid.from_voxels(torch.ones(*COUNTS, dtype=torch.bool), mask)
    lattice = g.rest[g.pinned].long()
    return g, groups[lattice[:, 0], lattice[:, 1], lattice[:, 2]].long()


def make(manipulations: list, seed: int = 0):
    """A batch of one two_patches body per manipulation spec (None = held), 20 cells apart along x, each posed by
    QUAT / OFFSET as `scenes_v5.realise` poses a body (X = rest @ R^T + offset), no plane, no body contact; a small
    randomised network, no candidate noise, prepared. Returns (batch, step, grid, groups, R)."""
    torch.manual_seed(seed)
    g, groups = pinned_grid()
    O = len(manipulations)
    b = Batch.build([g] * O, "cpu")
    b.material = Material.cat([material_from_si(cell_count=g.C, sample_count=g.S, **SI) for _ in range(O)])
    R = scenes_v5.rotation_matrix(QUAT)
    parts = []
    for o, manip in enumerate(manipulations):
        offset = np.asarray(OFFSET) + np.array([20.0 * o, 0.0, 0.0])
        parts.append((g.rest.double() @ torch.tensor(R).T + torch.tensor(offset)).float())
        b.set_pinning(o, manip, groups, R, offset)
    b.X = torch.cat(parts)
    b.V = torch.zeros_like(b.X)
    b.X_prev, b.x = b.X.clone(), b.X.clone()
    net = Net.from_config(SMALL)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    step = Step(net, Fusion(), noise_prob=0.0)
    step.prepare(b, b.active)
    return b, step, g, groups, R


def roll(b, step, steps: int, K: int = 2, prescribed: bool = True) -> None:
    """`steps` physical steps of K queries through the runner's advance call (or today's bare one)."""
    for _ in range(steps):
        for _ in range(K):
            step.commit(b, step.query(b))
        if prescribed:
            X_p, V_p = b.advance_prescribed(b.active)
            step.advance(b, b.active, prescribed=X_p, prescribed_velocity=V_p)
        else:
            step.advance(b, b.active)


def world(pos: torch.Tensor, R: np.ndarray, offset) -> torch.Tensor:
    return (pos.double() @ torch.tensor(R).T + torch.as_tensor(np.asarray(offset), dtype=torch.float64)).float()


class TestSeparate(unittest.TestCase):
    def test_pinned_rows_follow_the_prescription_and_free_rows_move(self):
        b, step, g, groups, R = make([SEPARATE])
        X0 = b.X.clone()
        rest = g.rest[g.pinned].double()
        pin = b.pinned
        self.assertEqual(b.manipulated_objects, [0])
        self.assertTrue(torch.equal(b.manip_step, torch.zeros(1, dtype=torch.int64)))
        for n in range(1, 6):
            roll(b, step, 1)
            self.assertEqual(b.manip_step.tolist(), [n])
            X_exp = world(P.prescribed_pinned(SEPARATE, rest, groups, float(n)), R, OFFSET)
            V_exp = (P.prescribed_velocity(SEPARATE, rest, groups, float(n)).double() @ torch.tensor(R).T).float()
            torch.testing.assert_close(b.X[pin], X_exp, atol=1e-6, rtol=0.0)
            torch.testing.assert_close(b.V[pin], V_exp, atol=1e-7, rtol=0.0)
            self.assertTrue(torch.equal(b.x[pin], b.X[pin]))  # the candidate starts the step at the pins
            self.assertLessEqual(float(b.V[pin].norm(dim=1).max()), P.MAX_SPEED * 1.01)
            self.assertTrue(torch.isfinite(b.E).all() and torch.isfinite(b.X).all())
        # the max-face patch moved along the body's z axis (in the world: R e_z) by travel x smoothstep(5 / 100),
        # the min-face patch stayed exactly, the free corners moved
        moving = torch.zeros_like(pin)
        moving[g.pinned[groups == 1]] = True
        staying = pin & ~moving
        s = (5 / 100) ** 2 * (3 - 2 * 5 / 100)
        d = b.X[moving] - X0[moving]
        expected = torch.tensor(R[:, 2], dtype=torch.float32) * (0.5 * COUNTS[2] * s)
        torch.testing.assert_close(d, expected.expand_as(d), atol=1e-6, rtol=0.0)
        self.assertTrue(torch.equal(b.X[staying], X0[staying]))
        self.assertGreater(float((b.X[~pin] - X0[~pin]).abs().max()), 1e-3)

    def test_prescribed_rows_of_other_bodies_carry_X_and_zero_velocity(self):
        b, _step, g, _groups, _R = make([SEPARATE, HELD, None])
        out = b.prescribed(3.0)
        self.assertIsNotNone(out)
        X_p, V_p = out
        rows0 = b.corner_obj == 0
        others = ~rows0
        self.assertTrue(torch.equal(X_p[others], b.X[others]))
        self.assertTrue(torch.equal(V_p[others], torch.zeros_like(V_p[others])))
        self.assertTrue(torch.equal(X_p[rows0 & ~b.pinned], b.X[rows0 & ~b.pinned]))  # free rows: ignored, at X
        moving = torch.zeros_like(b.pinned)
        moving[g.pinned[_groups == 1]] = True
        self.assertFalse(torch.equal(X_p[moving], b.X[moving]))
        self.assertGreater(float(V_p[moving].norm(dim=1).min()), 0.0)
        self.assertEqual(b.manipulated_objects, [0])

    def test_no_manipulation_gives_none_and_counts_nothing(self):
        b, _step, _g, _groups, _R = make([HELD, {"kind": "hanging"}, None])
        self.assertFalse(b.manipulated)
        self.assertIsNone(b.prescribed(5))
        self.assertEqual(b.advance_prescribed(b.active), (None, None))
        self.assertTrue(torch.equal(b.manip_step, torch.zeros(3, dtype=torch.int64)))

    def test_selection_counts_per_body(self):
        b, _step, _g, _groups, _R = make([SEPARATE, SEPARATE])
        sel = torch.tensor([True, False])
        X_p, V_p = b.advance_prescribed(sel)
        self.assertEqual(b.manip_step.tolist(), [1, 0])
        rows1 = b.corner_obj == 1
        self.assertTrue(torch.equal(X_p[rows1], b.X[rows1]))  # at its time 0 the second body's pins are at rest
        self.assertTrue(torch.equal(V_p[rows1], torch.zeros_like(V_p[rows1])))
        self.assertFalse(torch.equal(X_p[(b.corner_obj == 0) & b.pinned], b.X[(b.corner_obj == 0) & b.pinned]))
        b.advance_prescribed()  # None: every body
        self.assertEqual(b.manip_step.tolist(), [2, 1])
        with self.assertRaises(ValueError):
            b.prescribed([1.0, 2.0, 3.0])

    def test_relayout_resets_the_changed_objects(self):
        b, _step, g, _groups, _R = make([SEPARATE, SEPARATE])
        b.manip_step[:] = 4
        other, _ = pinned_grid({"mode": "face", "face": 4})
        b.relayout([g, other])
        self.assertEqual(b.manipulated_objects, [0])
        self.assertEqual(b.manip_step.tolist(), [4, 0])
        self.assertIsNone(b.manipulation[1])
        self.assertTrue(torch.equal(b.body_R[1], torch.eye(3, dtype=torch.float64)))


class TestHeld(unittest.TestCase):
    def test_held_runs_bitwise_as_the_bare_advance(self):
        """A batch whose pins are all held: the runner's call (`advance_prescribed` -> (None, None)) and today's bare
        `step.advance` give bitwise the same trajectory."""
        a, step_a, _g, _groups, _R = make([HELD, None], seed=1)
        c, step_c, _g, _groups, _R = make([HELD, None], seed=1)
        self.assertTrue(torch.equal(a.X, c.X) and torch.equal(a.x, c.x))
        roll(a, step_a, 4, prescribed=True)
        roll(c, step_c, 4, prescribed=False)
        for name in ("X", "V", "X_prev", "x", "E"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(c, name)), name)
        self.assertTrue(torch.equal(a.manip_step, torch.zeros(2, dtype=torch.int64)))

    def test_held_pins_next_to_a_manipulated_body_stay_exactly(self):
        b, step, _g, _groups, _R = make([SEPARATE, HELD, None])
        X0 = b.X.clone()
        roll(b, step, 4)
        held = (b.corner_obj > 0) & b.pinned
        self.assertTrue(torch.equal(b.X[held], X0[held]))
        self.assertEqual(float(b.V[held].abs().max()), 0.0)
        self.assertTrue(torch.equal(b.x[held], X0[held]))
        self.assertFalse(torch.equal(b.X[(b.corner_obj == 0) & b.pinned], X0[(b.corner_obj == 0) & b.pinned]))
        self.assertEqual(b.manip_step.tolist(), [4, 4, 4])
        self.assertTrue(torch.isfinite(b.E).all())


def _inject(scene, index: int, **fields):
    """Set the (not yet generated) pinning fields on one body of a sampled scene: BodySpec is a plain dataclass."""
    for name, value in fields.items():
        setattr(scene.bodies[index], name, value)
    return scene


class TestSceneBatch(unittest.TestCase):
    """`scene_batch` records a body's `pin_spec` / `manipulation` through `scenes_v5.apply_pinning`: the pinned corners
    of a translated body follow the prescription in the world frame of `realise`."""

    def test_apply_pinning_from_body_fields(self):
        cfg = scene_cfg(pinned_body_fraction=0.5)
        runner, step = make_runner_cpu(cfg)
        scene = mixed_scene(cfg)
        o = next(i for i, body in enumerate(scene.bodies) if body.pinned)
        translate = {"kind": "translate", "direction": [0.0, 1.0, 0.0], "amplitude": 1.0, "duration": 100}
        _inject(scene, o, pin_spec=P.face_spec(scene.bodies[o].pins), manipulation=translate)
        b = RN.scene_batch(scene, runner.grids, runner.aug, "cpu")
        self.assertEqual(b.manipulated_objects, [o])
        self.assertEqual(b.pin_group[o].tolist(), [0] * int(b.grids[o].pinned.numel()))
        np.testing.assert_allclose(b.body_R[o].numpy(), scenes_v5.rotation_matrix(scene.bodies[o].quaternion))
        for i, body in enumerate(scene.bodies):  # every other pinned body is held, every free body untouched
            if i != o:
                # the generator records {"kind": "held"} on pinned bodies (scenes patch); None on free bodies
                self.assertIn(b.manipulation[i], (None, {"kind": "held"}))
                self.assertEqual(b.pin_rest[i] is None, not body.pinned)
        rows = (b.corner_obj == o) & b.pinned
        X_p, V_p = b.prescribed(0)
        torch.testing.assert_close(X_p[rows], b.X[rows], atol=1e-5, rtol=0.0)  # the pose of realise
        self.assertEqual(float(V_p[rows].abs().max()), 0.0)
        X0 = b.X.clone()
        step.prepare(b, b.active, None)
        roll(b, step, 2, K=1)
        R = torch.tensor(scenes_v5.rotation_matrix(scene.bodies[o].quaternion), dtype=torch.float32)
        s = (2 / 100) ** 2 * (3 - 2 * 2 / 100)
        d = b.X[rows] - X0[rows]
        torch.testing.assert_close(d, (R @ torch.tensor([0.0, s, 0.0])).expand_as(d), atol=1e-5, rtol=0.0)
        other_pins = (b.corner_obj != o) & b.pinned
        self.assertTrue(torch.equal(b.X[other_pins], X0[other_pins]))
        self.assertTrue(torch.isfinite(b.E).all())


class TestPreRollExemption(unittest.TestCase):
    def test_rule(self):
        cfg = scene_cfg(pre_roll_exempt_manipulated=True)
        scene = scenes_v5.sample_scene(MASTER, 0, cfg)
        self.assertFalse(RN.pre_roll_exempt(scene, cfg))  # bodies without the field
        _inject(scene, 0, manipulation=None)
        self.assertFalse(RN.pre_roll_exempt(scene, cfg))
        _inject(scene, 0, manipulation={"kind": "held"})
        self.assertFalse(RN.pre_roll_exempt(scene, cfg))
        for kind in ("hanging", "translate", "rotate", "separate"):
            _inject(scene, 0, manipulation={"kind": kind})
            self.assertTrue(RN.pre_roll_exempt(scene, cfg), kind)
        _inject(scene, 0, manipulation={"kind": "held"})
        _inject(scene, len(scene.bodies) - 1, manipulation={"kind": "rotate"})
        self.assertTrue(RN.pre_roll_exempt(scene, cfg))
        # the default (Anka, 2026-10-06): every scene is pre-rolled whatever its pins
        self.assertFalse(RN.pre_roll_exempt(scene, scene_cfg()))
        self.assertFalse(RN.pre_roll_exempt(scene))

    def test_exempt_scenes_skip_the_pre_roll(self):
        """Epoch 2 of `scene_cfg` is the growth table's last stage, where the scenes draw pre-rolls of 3, 0 and 3
        steps (TestPreRoll); with a hanging body in every scene none is pre-rolled, up front or in `load`, and the
        summaries say so."""
        cfg = scene_cfg(pre_roll_max_steps=3, pre_roll_queries=2, pre_roll_exempt_manipulated=True)
        sample = scenes_v5.sample_scene

        def hanging_scene(*args, **kwargs):
            return _inject(sample(*args, **kwargs), 0, manipulation={"kind": "hanging"})

        runner, step = make_runner_cpu(cfg)
        with mock.patch.object(scenes_v5, "sample_scene", side_effect=hanging_scene):
            runner.start_epoch(2)
            self.assertEqual(runner.pre_roll_max, 3)
            self.assertEqual(runner.pre_rolled, {})  # nothing pre-rolled up front
            self.assertEqual(runner._pre_roll_length(runner.scene), 0)
            served, moved = TSR.TestPreRoll._serve_epoch(runner, step)
        self.assertEqual(served, runner.U)
        self.assertEqual(runner.failures, [])
        self.assertEqual(len(runner.scene_summaries), cfg.scene_count)
        self.assertEqual(
            [s["pre_roll"] for s in runner.scene_summaries],
            [{"steps": 0, "drawn": 0, "seconds": 0.0, "truncated": None, "exempt": True}] * cfg.scene_count,
        )
        self.assertEqual(set(moved.values()), {False})  # every window started from the placement
        self.assertEqual(runner.epoch_summary()["pre_roll_steps_mean"], 0.0)
        # the same epoch without the hanging body pre-rolls as before
        plain, step_plain = make_runner_cpu(cfg)
        plain.start_epoch(2)
        TSR.TestPreRoll._serve_epoch(plain, step_plain)
        rolls = [s["pre_roll"] for s in plain.scene_summaries]
        self.assertTrue(any(r["drawn"] > 0 for r in rolls), rolls)
        self.assertTrue(all(r["exempt"] is False for r in rolls))


class TestManipulationClockInPreRoll(unittest.TestCase):
    def test_clock_runs_during_the_pre_roll_and_continues_at_load(self):
        """Anka, 2026-10-06: the manipulation clock runs from the scene's step 0, pre-roll included. After the
        up-front pre-roll of epoch 2 (`scene_cfg`'s last growth stage; pre-rolls of 3, 0 and 3 steps) the loaded
        scene's clock equals its pre-roll steps and its manipulated pins sit at the prescription of that time."""
        cfg = scene_cfg(pre_roll_max_steps=3, pre_roll_queries=1, pinned_body_fraction=1.0)
        sample = scenes_v5.sample_scene
        translate = {"kind": "translate", "direction": [0.0, 1.0, 0.0], "amplitude": 2.0, "duration": 8}

        def manipulated_scene(*args, **kwargs):
            scene = sample(*args, **kwargs)
            o = next(i for i, body in enumerate(scene.bodies) if body.pinned)
            return _inject(scene, o, pin_spec=P.face_spec(scene.bodies[o].pins), manipulation=translate)

        runner, _step = make_runner_cpu(cfg)
        with mock.patch.object(scenes_v5, "sample_scene", side_effect=manipulated_scene):
            runner.start_epoch(2)
            b = runner.batch
            steps = runner.scene_summaries[-1]["pre_roll"]["steps"]
            self.assertFalse(runner.scene_summaries[-1]["pre_roll"]["exempt"])
            self.assertEqual(
                b.manipulated_objects, [next(i for i, body in enumerate(runner.scene.bodies) if body.pinned)]
            )
            self.assertEqual(set(b.manip_step.tolist()), {steps})
            if steps > 0:  # the pins moved during the pre-roll: they sit at the prescription of time `steps`
                o = b.manipulated_objects[0]
                rows = b.pinned & (b.corner_obj == o)
                X_p, _V_p = b.prescribed(b.manip_step)
                torch.testing.assert_close(b.X[rows], X_p[rows], atol=1e-5, rtol=0)
                self.assertGreater(
                    float((b.X[rows] - b.prescribed(torch.zeros_like(b.manip_step))[0][rows]).abs().max()), 0.0
                )


if __name__ == "__main__":
    unittest.main()
