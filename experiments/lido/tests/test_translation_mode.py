# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Translation modes of the learned head (Anka, 2026-10-08; `Step.learned_centroid_target`). "absolute" is
unchanged: c_t = c(x) + t by construction. "scaled": a zero read-out gives the Newton target of `centroid_target`
bitwise (also through a full query), the scale s lies in (0, translation_scale_max) and is one scalar per body, a
body at rest (dc = 0) is not moved for any raw value, pinned bodies and bodies without contact cells get the Newton
target exactly, every head parameter receives a gradient with and without contact. Also the read-out reset, the
config round trip, the width of the read-out per mode, the state-dict adaptation across modes and the resume
switch helper of train.py. CPU, float64, two small boxes with body pairs on a plane."""

import contextlib
import io
import json
import math
import types
import unittest

import torch
from torch import nn

from experiments.lido import contact, physics
from experiments.lido.config import TrainConfig
from experiments.lido.fusion import Fusion
from experiments.lido.global_translation import READOUT_WIDTHS, GlobalTranslation, all_cells, contact_cells
from experiments.lido.network import Net, adapt_state_dict
from experiments.lido.step import TRANSLATION_MODES, Step, translation_features, translation_options
from experiments.lido.tests.test_body_contact import two_boxes
from experiments.lido.tests.test_pinned_bodies_v5 import hanging_and_falling
from experiments.lido.train import reset_readout_on_mode_switch

R = contact.R_SAMPLE
WIDTH = 24


def config(mode="absolute", **over) -> TrainConfig:
    return TrainConfig(
        hidden_dim=WIDTH,
        edge_hidden_dim=12,
        num_heads=2,
        contact_hidden_dim=8,
        learned_translation=True,
        translation_slots=2,
        translation_layers=1,
        translation_mode=mode,
        **over,
    )


def network(mode="absolute", seed=0, random_head=True) -> Net:
    """A small learned-translation network in float64; `random_head` gives the read-out large random weights so
    that the raw output is far from zero (the zero init is the no-op the tests compare against)."""
    torch.manual_seed(seed)
    net = Net.from_config(config(mode)).double().eval()
    if random_head:
        nn.init.normal_(net.translation.head.weight, std=3.0)
        nn.init.normal_(net.translation.head.bias, std=3.0)
    return net


def stacked_scene(seed=0, gap=R, plane_d=-R):
    """A 2x2x2 box on a 3x3x3 box on the plane (body pairs and plane contact; friction on), the step-start shapes
    perturbed a little so that no component of the Newton displacement is zero by symmetry."""
    return two_boxes(
        sides=((3, 3, 3), (2, 2, 2)),
        gap=gap,
        shift=(0.4, 0.6),
        plane_d=plane_d,
        kappa=20.0,
        beta=0.3,
        mu_f=0.3,
        noise=0.02,
        seed=seed,
    )


def hidden_for(b, seed=0):
    """A stand-in for the network output: `learned_centroid_target` reads only `out.hidden` [C, W]."""
    g = torch.Generator().manual_seed(seed)
    return types.SimpleNamespace(hidden=torch.randn(b.C, WIDTH, generator=g, dtype=torch.float64))


def learned_step(net, mode, **kw) -> Step:
    return Step(net, Fusion(), translation="learned", translation_mode=mode, **kw)


def prepared(step, b):
    step.prepare(b, torch.ones(b.O, dtype=torch.bool))
    return b


def head_inputs(b, net, out):
    """The head's inputs as `learned_centroid_target` builds them (its kinematics are mode independent) and the
    quantities the reference targets need: (raw, c_x, c_rig, picard of active_stiffness)."""
    xd = b.x.detach()
    F_con = contact.contact_force(b, xd)
    ke_sum, _ = contact.active_stiffness(b, xd)
    M = physics.total_mass(b)
    c_x = physics.centroid(b, xd)
    c_rig = b.c_n + b.cdot_n + b.material.g + F_con / M[:, None]
    picard = (ke_sum / M).masked_fill(~b.free_objects, 0.0)
    cells, cell_body, counts = contact_cells(b.pairs, b.cell_obj)
    kin, body_kin = translation_features(b, xd, cells, cell_body, counts, c_x, c_rig, picard, M)
    raw = net.translation(out.hidden[cells], kin, cell_body, body_kin, b.free_objects)
    return raw, c_x, c_rig, picard


class TestTranslationCells(unittest.TestCase):
    """`translation_cells` (Anka, 2026-10-13): "all" feeds every cell to the read-out instead of the contact cells."""

    def test_option_reaches_the_step(self):
        opts = translation_options(config(translation_cells="all"))
        self.assertEqual(opts["translation_cells"], "all")
        self.assertEqual(translation_options(config())["translation_cells"], "all")  # the default is the new behaviour
        with self.assertRaises(ValueError):
            Step(network(), Fusion(), translation="learned", translation_cells="some")

    def test_all_cells_read_out_runs_and_differs_from_the_contact_one(self):
        net = network("absolute", random_head=True)
        b = prepared(learned_step(net, "absolute", translation_cells="all"), stacked_scene())
        out = hidden_for(b)
        step_all = learned_step(net, "absolute", translation_cells="all")
        step_contact = learned_step(net, "absolute", translation_cells="contact")
        c_all, pic_all = step_all.learned_centroid_target(b, b.x, out)
        c_contact, pic_contact = step_contact.learned_centroid_target(b, b.x, out)
        self.assertTrue(torch.isfinite(c_all).all())
        torch.testing.assert_close(pic_all, pic_contact)  # the Picard constant does not depend on the cell set
        cells, _bodies, counts = all_cells(b.pairs, b.cell_obj)
        self.assertEqual(cells.numel(), b.C)
        self.assertGreater(int((counts > 0).sum()), 0)
        self.assertLess(int((counts > 0).sum()), b.C)  # some cells hold no token: the two read-outs see different sets
        shift_all, shift_contact = c_all - physics.centroid(b, b.x), c_contact - physics.centroid(b, b.x)
        self.assertFalse(torch.allclose(shift_all, shift_contact))
        cap = step_all.translation_cap_factor * float(net.step_cap)
        self.assertTrue(bool((shift_all.norm(dim=-1) <= cap * (1 + 1e-6)).all()))
        pinned = ~b.free_objects
        if bool(pinned.any()):
            self.assertTrue(torch.allclose(shift_all[pinned], torch.zeros_like(shift_all[pinned])))


class TestLegacyCheckpoints(unittest.TestCase):
    def test_saved_config_without_the_key_reads_the_contact_cells(self):
        """A checkpoint from before 2026-10-13 has no translation_cells: rollout.load_network fills in "contact"."""
        from experiments.lido.rollout import load_network

        net = network("absolute", random_head=False).float()
        saved = config().to_dict()
        saved.pop("translation_cells")
        ck = {"config": saved, "network_state": net.state_dict()}
        _, cfg = load_network(ck)
        self.assertEqual(cfg.translation_cells, "contact")
        self.assertEqual(TrainConfig().translation_cells, "all")

    def test_saved_config_without_the_form_keys_reads_the_capped_forms(self):
        """A checkpoint from before 2026-10-14 22:40 UTC has no correction_direction and no translation_mode: it
        trained with the capped forms, which rollout.load_network fills in; the defaults are the capless ones."""
        from experiments.lido.rollout import load_network

        net = network("absolute", random_head=False).float()
        saved = config("absolute", correction_direction="squash").to_dict()
        saved.pop("correction_direction")
        saved.pop("translation_mode")
        ck = {"config": saved, "network_state": net.state_dict()}
        loaded, cfg = load_network(ck)
        self.assertEqual((cfg.correction_direction, cfg.translation_mode), ("squash", "absolute"))
        self.assertEqual(loaded.translation.head.out_features, 3)
        self.assertEqual((TrainConfig().correction_direction, TrainConfig().translation_mode), ("cell_norm", "lognorm"))


class TestAbsoluteUnchanged(unittest.TestCase):
    def test_target_is_centroid_plus_bounded_increment(self):
        net = network("absolute")
        step = Step(net, Fusion(), translation="learned")  # the default mode
        self.assertEqual(step.translation_mode, "absolute")
        b = prepared(step, stacked_scene())
        out = hidden_for(b)
        c_t, picard = step.learned_centroid_target(b, b.x, out)
        raw, c_x, _c_rig, picard_ref = head_inputs(b, net, out)
        self.assertEqual(tuple(raw.shape), (2, 3))
        cap = step.translation_cap_factor * net.step_cap.to(raw.dtype)
        t_body = raw / torch.sqrt(1.0 + (raw * raw).sum(-1, keepdim=True)) * cap
        t_world = torch.einsum("oab,ob->oa", b.R_ref.to(raw.dtype), t_body)
        expected = c_x + t_world.masked_fill(~b.free_objects[:, None], 0.0)
        self.assertTrue(torch.equal(c_t, expected))
        self.assertTrue(torch.equal(picard, picard_ref))
        self.assertTrue(torch.equal(b.picard_constant, picard_ref))
        shift = (c_t - c_x).norm(dim=-1)
        self.assertTrue(bool((shift > 1e-3).all()))  # the random head moves both bodies ...
        self.assertTrue(bool((shift <= cap * (1 + 1e-12)).all()))  # ... within the cap


class TestScaled(unittest.TestCase):
    def test_zero_readout_is_the_newton_step(self):
        net = network("scaled", random_head=False)
        self.assertTrue(torch.equal(net.translation.head.weight, torch.zeros_like(net.translation.head.weight)))
        step = learned_step(net, "scaled")
        exact = Step(net, Fusion(), translation="implicit_contact")
        b = prepared(step, stacked_scene())
        c_ref, picard_ref = exact.centroid_target(b, b.x)
        b.picard_constant.zero_()
        c_t, picard = step.learned_centroid_target(b, b.x, hidden_for(b))
        self.assertTrue(torch.equal(c_t, c_ref))
        self.assertTrue(torch.equal(picard, picard_ref))
        self.assertTrue(torch.equal(b.picard_constant, picard_ref))
        self.assertTrue(c_t.requires_grad)  # the head stays in the graph
        # the diagnostic shift (physics.resting_translation_bias) is the applied one, s dc = dc at s = 1
        self.assertTrue(torch.equal(b.last_translation, c_ref - physics.centroid(b, b.x)))
        self.assertFalse(b.last_translation.requires_grad)
        # and a full query fuses the same candidate as the exact path: the two steps share the (zero-headed) net
        b1, b2 = prepared(step, stacked_scene(seed=1)), prepared(exact, stacked_scene(seed=1))
        for _ in range(3):
            step.commit(b1, step.query(b1))
            exact.commit(b2, exact.query(b2))
            self.assertTrue(torch.equal(b1.x, b2.x))
            self.assertTrue(torch.equal(b1.picard_constant, b2.picard_constant))

    def test_scale_is_one_scalar_per_body_in_range(self):
        for scale_max in (2.0, 4.0):
            net = network("scaled", seed=1)
            step = learned_step(net, "scaled", translation_scale_max=scale_max)
            b = prepared(step, stacked_scene())
            out = hidden_for(b)
            c_newton, _ = Step(net, Fusion(), translation="implicit_contact").centroid_target(b, b.x)
            c_t, _ = step.learned_centroid_target(b, b.x, out)
            raw, c_x, _, _ = head_inputs(b, net, out)
            self.assertEqual(tuple(raw.shape), (2, 1))
            s = scale_max * torch.sigmoid(raw)
            self.assertTrue(bool(((s > 0.0) & (s < scale_max)).all()))
            self.assertTrue(bool(((s - 1.0).abs() > 1e-3).all()))  # the random head is not the Newton step
            dc = c_newton - c_x
            self.assertTrue(bool((dc.abs() > 1e-9).all()))  # every component of dc is in play
            self.assertTrue(torch.allclose(c_t, c_newton + (s - 1.0) * dc, rtol=0.0, atol=1e-14))
            ratio = (c_t - c_newton) / dc  # = s - 1 on all three components of a body
            self.assertTrue(torch.allclose(ratio, ratio[:, :1].expand_as(ratio), rtol=1e-8, atol=1e-10))
            self.assertTrue(bool(((ratio > -1.0) & (ratio < scale_max - 1.0)).all()))
            self.assertTrue(torch.equal(b.last_translation, (s * dc).detach()))  # the applied shift, for the diagnostic

    def test_body_at_rest_is_not_moved_for_any_raw(self):
        class RestStep(Step):
            """A step whose Newton displacement is zero: every body already satisfies the translation equation."""

            def _newton_centroid_target(self, batch, x, c_x, c_rig, M_tot):
                _c, picard = super()._newton_centroid_target(batch, x, c_x, c_rig, M_tot)
                return c_x.clone(), picard

        for seed in range(3):
            net = network("scaled", seed=seed)
            step = RestStep(net, Fusion(), translation="learned", translation_mode="scaled")
            b = prepared(step, stacked_scene(seed=seed))
            out = hidden_for(b, seed)
            raw, c_x, _, _ = head_inputs(b, net, out)
            self.assertTrue(bool((raw.abs() > 1e-3).all()))  # the head does ask for a change of scale ...
            c_t, _ = step.learned_centroid_target(b, b.x, out)
            self.assertTrue(torch.equal(c_t, c_x))  # ... but dc = 0 gives no shift at all
        # the physical case: a stack settled by the exact step. At the start of a step the inertial candidate still
        # carries the gravity shift (about 4e-3 cells), so dc is the whole contact correction there; at the
        # candidate the step's queries converged to, dc is at rounding level and so is what any s can add to it
        net = network("scaled", seed=0)
        exact = Step(net, Fusion(), translation="implicit_contact")
        b = prepared(exact, stacked_scene(gap=R, seed=0))
        sel = torch.ones(2, dtype=torch.bool)
        for _ in range(40):
            for _ in range(6):
                exact.commit(b, exact.query(b))
            exact.advance(b, sel)
        for _ in range(6):
            exact.commit(b, exact.query(b))
        c_newton, _ = exact.centroid_target(b, b.x)
        dc = (c_newton - physics.centroid(b, b.x)).norm(dim=-1)
        self.assertLess(dc.max().item(), 1e-9)
        c_t, _ = learned_step(net, "scaled").learned_centroid_target(b, b.x, hidden_for(b))
        self.assertTrue(bool(((c_t - c_newton).norm(dim=-1) <= dc * (1 + 1e-9)).all()))  # |s - 1| < 1

    def test_pinned_and_contact_free_bodies_get_the_newton_target(self):
        net = network("scaled")
        step = learned_step(net, "scaled")
        # B floats high above A, which rests on the plane: B has no contact cells, so its raw output is zero
        b = prepared(step, stacked_scene(gap=3.0))
        self.assertEqual(int(b.pairs.valid.sum()), int(((b.pairs.obj == 0) & b.pairs.valid).sum()))
        self.assertGreater(int(b.pairs.valid.sum()), 0)
        c_newton, _ = Step(net, Fusion(), translation="implicit_contact").centroid_target(b, b.x)
        c_t, _ = step.learned_centroid_target(b, b.x, hidden_for(b))
        self.assertTrue(torch.equal(c_t[1], c_newton[1]))
        self.assertGreater((c_t[0] - c_newton[0]).norm().item(), 1e-6)
        # a pinned body (dc = 0 by construction) and a free body still in flight above it
        b, _ = hanging_and_falling()
        self.assertEqual(b.free_objects.tolist(), [False, True])
        prepared(step, b)
        c_newton, _ = Step(net, Fusion(), translation="implicit_contact").centroid_target(b, b.x)
        c_x = physics.centroid(b, b.x)
        c_t, _ = step.learned_centroid_target(b, b.x, hidden_for(b))
        self.assertTrue(torch.equal(c_t[0], c_x[0]))
        self.assertTrue(torch.equal(c_t, c_newton))
        self.assertEqual(b.last_translation[0].abs().sum().item(), 0.0)  # the pinned body's shift is zero

    def test_every_head_parameter_receives_a_gradient(self):
        net = network("scaled")
        step = learned_step(net, "scaled")
        for scene in (stacked_scene(), stacked_scene(gap=5.0, plane_d=None)):  # with contact; no contact at all
            b = prepared(step, scene)
            c_t, _ = step.learned_centroid_target(b, b.x, hidden_for(b))
            self.assertTrue(c_t.requires_grad)
            net.zero_grad()
            c_t.sum().backward()
            for name, p in net.translation.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertEqual(int(b.pairs.valid.sum()), 0)  # the second scene had no pairs

    def test_readout_width_must_match_the_mode(self):
        net = network("absolute")
        step = learned_step(net, "scaled")
        b = prepared(step, stacked_scene())
        with self.assertRaises(ValueError):
            step.learned_centroid_target(b, b.x, hidden_for(b))


class TestResetReadout(unittest.TestCase):
    def test_zeroes_the_head_and_keeps_the_rest(self):
        for mode in TRANSLATION_MODES:
            torch.manual_seed(0)
            m = GlobalTranslation(WIDTH, 2, 2, 1, mode=mode, log_norm_start=0.02)
            for p in m.parameters():
                nn.init.normal_(p)
            before = {k: v.clone() for k, v in m.named_parameters()}
            m.reset_readout()
            for k, v in m.named_parameters():
                if k == "head.bias" and mode == "lognorm":
                    self.assertTrue(torch.equal(v[:3], torch.zeros(3)), k)
                    self.assertAlmostEqual(float(v[3]), math.log(0.02), places=6)  # the length column's start
                elif k.startswith("head."):
                    self.assertTrue(torch.equal(v, torch.zeros_like(v)), k)
                else:
                    self.assertTrue(torch.equal(v, before[k]), k)
            cell_obj = torch.tensor([0, 0, 1])
            out = m(torch.randn(3, WIDTH), torch.randn(3, 18), cell_obj, torch.randn(2, 9), torch.tensor([True, True]))
            self.assertEqual(tuple(out.shape), (2, READOUT_WIDTHS[mode]))
            expected = torch.zeros_like(out)
            if mode == "lognorm":
                expected[:, 3] = math.log(0.02)
            self.assertTrue(torch.equal(out, expected))


class TestLogNorm(unittest.TestCase):
    """`translation_mode` "lognorm" (Anka, 2026-10-14): the read-out is a direction and a log length, the increment
    t = exp(raw[3]) x raw[:3] / |raw[:3]| has no cap, a fresh head gives t = 0, every parameter gets a gradient."""

    def test_fresh_head_gives_the_inertial_target(self):
        net = network("lognorm", random_head=False)
        step = learned_step(net, "lognorm", translation_cells="all")
        b = prepared(step, stacked_scene())
        c_t, picard = step.learned_centroid_target(b, b.x, hidden_for(b))
        c_x = physics.centroid(b, b.x)
        self.assertTrue(torch.equal(c_t, c_x))  # direction 0 at the zero start: no shift, whatever the length column
        self.assertTrue(c_t.requires_grad)
        self.assertTrue(torch.equal(b.last_translation, torch.zeros_like(c_x)))
        _, _, _, picard_ref = head_inputs(b, net, hidden_for(b))
        self.assertTrue(torch.equal(picard, picard_ref))

    def test_increment_is_exp_of_the_length_column_times_the_unit_direction_without_a_cap(self):
        net = network("lognorm", random_head=True)
        with torch.no_grad():
            net.translation.head.bias[3] = math.log(0.7)  # 0.7 cells: 3.5 times the old cap of 4 x 0.05
            nn.init.zeros_(net.translation.head.weight[3])  # so the length is exactly 0.7 for every body
        step = learned_step(net, "lognorm", translation_cells="all")
        b = prepared(step, stacked_scene())
        out = hidden_for(b)
        c_t, _ = step.learned_centroid_target(b, b.x, out)
        xd = b.x.detach()
        c_x = physics.centroid(b, xd)
        cells, cell_body, counts = all_cells(b.pairs, b.cell_obj)
        F_con = contact.contact_force(b, xd)
        M = physics.total_mass(b)
        c_rig = b.c_n + b.cdot_n + b.material.g + F_con / M[:, None]
        ke_sum, _ = contact.active_stiffness(b, xd)
        picard = (ke_sum / M).masked_fill(~b.free_objects, 0.0)
        kin, body_kin = translation_features(b, xd, cells, cell_body, counts, c_x, c_rig, picard, M)
        raw = net.translation(out.hidden[cells], kin, cell_body, body_kin, b.free_objects)
        self.assertEqual(tuple(raw.shape), (2, 4))
        d = raw[:, :3]
        direction = d / torch.sqrt((d * d).sum(-1, keepdim=True) + 1e-6)
        t_body = torch.exp(raw[:, 3:4]) * direction
        t_world = torch.einsum("oab,ob->oa", b.R_ref, t_body)
        expected = c_x + t_world.masked_fill(~b.free_objects[:, None], 0.0)
        self.assertTrue(torch.allclose(c_t, expected, rtol=0.0, atol=1e-12))
        shift = (c_t - c_x).norm(dim=-1)
        self.assertTrue(bool((shift > 0.69).all()) and bool((shift < 0.7 + 1e-9).all()), shift)  # far above the old cap
        self.assertTrue(torch.allclose(b.last_translation, (c_t - c_x).detach(), rtol=0.0, atol=1e-12))

    def test_every_translation_parameter_receives_a_gradient(self):
        net = network("lognorm")
        step = learned_step(net, "lognorm", translation_cells="all")
        for scene in (stacked_scene(), stacked_scene(gap=5.0, plane_d=None)):  # with contact; no contact at all
            b = prepared(step, scene)
            c_t, _ = step.learned_centroid_target(b, b.x, hidden_for(b))
            net.zero_grad()
            c_t.sum().backward()
            for name, p in net.translation.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(float(net.translation.head.weight.grad[3].abs().sum()), 0.0)  # the length column too

    def test_width_and_config(self):
        self.assertEqual(READOUT_WIDTHS["lognorm"], 4)
        self.assertIn("lognorm", TRANSLATION_MODES)
        cfg = config("lognorm", global_norm_start=0.01)
        net = Net.from_config(cfg)
        self.assertEqual(net.translation.head.out_features, 4)
        self.assertAlmostEqual(float(net.translation.head.bias[3]), math.log(0.01), places=6)
        back = TrainConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
        self.assertEqual(back, cfg)
        with self.assertRaises(ValueError):
            GlobalTranslation(WIDTH, 2, 2, 1, mode="lognorm", log_norm_start=0.0)
        net_abs = network("absolute")
        step = learned_step(net_abs, "lognorm")
        b = prepared(step, stacked_scene())
        with self.assertRaises(ValueError):  # a 3-wide read-out cannot serve the lognorm mode
            step.learned_centroid_target(b, b.x, hidden_for(b))


class TestConfig(unittest.TestCase):
    def test_defaults_and_round_trip(self):
        d = TrainConfig()
        # the capless "lognorm" is the default since 2026-10-14 22:40 UTC (Anka); older configs say "absolute"
        self.assertEqual((d.translation_mode, d.translation_scale_max), ("lognorm", 2.0))
        cfg = TrainConfig(translation_mode="scaled", translation_scale_max=1.5)
        back = TrainConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
        self.assertEqual(back, cfg)
        self.assertEqual((back.translation_mode, back.translation_scale_max), ("scaled", 1.5))

    def test_step_options_from_config(self):
        cfg = config("scaled", translation_scale_max=1.5, translation_cap_factor=2.0, translation_step_max=0.5)
        opts = translation_options(cfg)
        self.assertEqual(
            opts,
            {
                "translation": "learned",
                "translation_step_max": 0.5,
                "translation_step_factor": 2.0,
                "translation_cap_factor": 2.0,
                "translation_mode": "scaled",
                "translation_scale_max": 1.5,
                "translation_cells": "all",
            },
        )
        self.assertEqual(translation_options(cfg, "implicit_contact")["translation"], "implicit_contact")
        self.assertEqual(translation_options(TrainConfig())["translation"], "implicit_contact")
        step = Step(network("scaled"), Fusion(), **opts)
        self.assertEqual((step.translation_mode, step.translation_scale_max), ("scaled", 1.5))

    def test_readout_width_follows_the_mode(self):
        self.assertEqual(READOUT_WIDTHS, {"absolute": 3, "scaled": 1, "lognorm": 4})
        self.assertEqual(TRANSLATION_MODES, ("absolute", "scaled", "lognorm"))
        self.assertEqual(Net.from_config(config("absolute")).translation.head.out_features, 3)
        self.assertEqual(Net.from_config(config("scaled")).translation.head.out_features, 1)
        self.assertEqual(Net.from_config(config("lognorm")).translation.head.out_features, 4)

    def test_invalid_values_raise(self):
        net = network("absolute")
        with self.assertRaises(ValueError):
            Step(net, Fusion(), translation="learned", translation_mode="correction")
        with self.assertRaises(ValueError):
            Step(net, Fusion(), translation="learned", translation_mode="scaled", translation_scale_max=0.0)
        with self.assertRaises(ValueError):
            GlobalTranslation(WIDTH, 2, 2, 1, mode="bogus")
        with self.assertRaises(ValueError):
            Net.from_config(config("bogus"))


class TestModeSwitch(unittest.TestCase):
    def test_adapt_state_dict_drops_the_other_modes_head(self):
        source = network("absolute")
        state = source.state_dict()
        target = Net.from_config(config("scaled")).double()
        adapted, missing = adapt_state_dict(state, target)
        self.assertEqual(
            [k for k in missing if k.startswith("translation.")], ["translation.head.bias", "translation.head.weight"]
        )
        target.load_state_dict(adapted)  # strict: the dropped head is replaced by the model's zero init
        self.assertTrue(torch.equal(target.translation.head.weight, torch.zeros(1, WIDTH, dtype=torch.float64)))
        self.assertTrue(torch.equal(target.translation.slot_query, source.translation.slot_query))
        # the same mode keeps its head
        same = Net.from_config(config("absolute")).double()
        adapted, missing = adapt_state_dict(state, same)
        self.assertFalse([k for k in missing if k.startswith("translation.")])
        same.load_state_dict(adapted)
        self.assertTrue(torch.equal(same.translation.head.weight, source.translation.head.weight))

    def test_resume_helper_resets_on_a_switch(self):
        net = network("scaled")
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        sum(p.sum() for p in net.parameters()).backward()
        opt.step()  # moments for every parameter, the read-out's included
        head = net.translation.head
        self.assertTrue(all(p in opt.state for p in head.parameters()))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            reset = reset_readout_on_mode_switch(net, {"translation_mode": "absolute"}, config("scaled"), opt, rank=0)
        self.assertTrue(reset)
        self.assertTrue(torch.equal(head.weight, torch.zeros_like(head.weight)))
        self.assertTrue(torch.equal(head.bias, torch.zeros_like(head.bias)))
        self.assertFalse(any(p in opt.state for p in head.parameters()))  # the read-out's moments are dropped ...
        self.assertTrue(net.translation.slot_query in opt.state)  # ... the others stay
        lines = buf.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertIn("'absolute' -> 'scaled'", lines[0])
        # a checkpoint from before the key existed counts as "absolute"; other ranks print nothing
        net = network("scaled")
        with contextlib.redirect_stdout(buf := io.StringIO()):
            self.assertTrue(reset_readout_on_mode_switch(net, {}, config("scaled"), rank=1))
        self.assertEqual(buf.getvalue(), "")
        self.assertTrue(torch.equal(net.translation.head.weight, torch.zeros_like(net.translation.head.weight)))

    def test_resume_helper_leaves_the_same_mode_alone(self):
        net = network("scaled")
        before = net.translation.head.weight.clone()
        with contextlib.redirect_stdout(buf := io.StringIO()):
            self.assertFalse(reset_readout_on_mode_switch(net, {"translation_mode": "scaled"}, config("scaled")))
            self.assertFalse(reset_readout_on_mode_switch(network("absolute"), None, config("absolute")))
            plain = Net.from_config(
                TrainConfig(hidden_dim=WIDTH, edge_hidden_dim=12, num_heads=2, contact_hidden_dim=8)
            )
            self.assertFalse(reset_readout_on_mode_switch(plain, {"translation_mode": "absolute"}, config("scaled")))
        self.assertEqual(buf.getvalue(), "")
        self.assertTrue(torch.equal(net.translation.head.weight, before))


if __name__ == "__main__":
    unittest.main()
