# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""`correction_direction` (Anka, 2026-10-13, option 1): the unit direction per cell against the squashed one; and
the "global_norm" form (Anka, 2026-10-14): the body's field normalised to RMS 1 and one unbounded norm per body,
plus the non-finite guard of `Step.commit` that replaces the step cap as the validity check."""

import math
import unittest

import torch

from experiments.lido.config import TrainConfig
from experiments.lido.fusion import Fusion
from experiments.lido.network import GLOBAL_NORM_EPS, UNIT_DIRECTION_STEP_BIAS, Net, body_rms_normalise, segment_mean
from experiments.lido.step import Step
from experiments.lido.tests.test_body_contact import two_boxes


def small(**over) -> TrainConfig:
    return TrainConfig(hidden_dim=24, edge_hidden_dim=12, num_heads=2, contact_hidden_dim=8, **over)


class TestCorrectionDirection(unittest.TestCase):
    def test_unit_has_length_one_and_squash_keeps_its_norm(self):
        raw = torch.randn(50, 21) * torch.logspace(-2, 1, 50)[:, None]
        unit = Net.from_config(small(correction_direction="unit"))
        squash = Net.from_config(small(correction_direction="squash"))
        n_unit = unit.correction(raw).norm(dim=-1)
        n_squash = squash.correction(raw).norm(dim=-1)
        self.assertTrue(bool((n_unit[raw.norm(dim=-1) > 0.1] > 0.999).all()), n_unit)
        self.assertTrue(bool((n_unit <= 1.0 + 1e-6).all()))
        self.assertTrue(bool((n_squash < 1.0).all()) and float(n_squash.min()) < 0.05)  # the squash carries magnitude
        torch.testing.assert_close(unit.correction(torch.zeros(3, 21)), torch.zeros(3, 21))  # defined at the zero start

    def test_fresh_unit_network_barely_moves(self):
        unit = Net.from_config(small(correction_direction="unit"))
        self.assertAlmostEqual(float(unit.step_head.bias), UNIT_DIRECTION_STEP_BIAS, places=5)
        y = torch.randn(10, 24)
        step = unit.step_cap * torch.sigmoid(unit.step_head(y)).squeeze(-1)
        self.assertTrue(bool((step < 0.01 * unit.step_cap).all()), step)
        squash = Net.from_config(small(correction_direction="squash"))
        self.assertEqual(float(squash.step_head.bias), 0.0)  # the squash form's zero start, unchanged

    def test_config_round_trip_and_default(self):
        # the capless per-cell form is the default since 2026-10-14 22:40 UTC (Anka); older configs say "squash"
        self.assertEqual(TrainConfig().correction_direction, "cell_norm")
        self.assertEqual(TrainConfig().translation_mode, "lognorm")
        self.assertEqual(Net.from_config(small()).correction_direction, "cell_norm")
        again = TrainConfig.from_dict({**small().to_dict(), "correction_direction": "unit"})
        self.assertEqual(Net.from_config(again).correction_direction, "unit")
        with self.assertRaises(ValueError):
            Net.from_config(small(correction_direction="raw"))
        with self.assertRaises(ValueError):
            Net.from_config(small(correction_direction="body_rms"))  # the LeCO form of 2026-10-13 is gone

    def test_saved_configs_with_the_deleted_leco_keys_still_load(self):
        """Configs and checkpoints written between 2026-10-13 22:00 and 2026-10-14 06:40 UTC carry the five LeCO
        constants as keys (the L3combo epoch-20 cooldown copy among them): `from_dict` drops them."""
        legacy = {
            **small().to_dict(),
            "scale_init_fraction": 0.25,
            "scale_growth_rate": 0.25,
            "scale_shrink_rate": 0.25,
            "scale_min_fraction": 1e-3,
            "direction_rms_eps": 1e-2,
        }
        self.assertEqual(TrainConfig.from_dict(legacy), small())
        with self.assertRaises(KeyError):
            TrainConfig.from_dict({**small().to_dict(), "no_such_option": 1})  # other unknown keys still raise


def global_norm_net(norm: float | None = None, seed: int = 0, random_head: bool = True) -> Net:
    """A small global_norm network in float64; `random_head` gives the correction head large random weights (the
    zero init gives a zero field, the no-op); `norm` sets the norm head's bias to log(norm) (weights stay zero)."""
    torch.manual_seed(seed)
    net = Net.from_config(small(correction_direction="global_norm")).double()
    if random_head:
        torch.nn.init.normal_(net.correction_head.weight, std=1.0)
    if norm is not None:
        with torch.no_grad():
            net.norm_head.bias.fill_(math.log(norm))
    return net


def box_scene(seed=0):
    return two_boxes(sides=((3, 3, 3), (2, 2, 2)), gap=0.3, shift=(0.4, 0.6), plane_d=-0.3, noise=0.02, seed=seed)


class TestGlobalNorm(unittest.TestCase):
    """`correction_direction` "global_norm" (Anka, 2026-10-14): the field of every body has RMS 1, the norm is one
    positive number per body with no upper bound, predicted afresh at every query."""

    def test_field_rms_is_one_per_body_and_relative_lengths_stay(self):
        cell_obj = torch.tensor([0] * 5 + [1] * 3)
        corr = torch.randn(8, 21) * torch.tensor([0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 0.3, 0.6])[:, None]
        out = body_rms_normalise(corr, cell_obj, 2, eps=1e-6)
        for b in (0, 1):
            rms = out[cell_obj == b].norm(dim=-1).square().mean().sqrt()
            self.assertAlmostEqual(float(rms), 1.0, places=4)
        ratio = out[1].norm() / out[0].norm()
        self.assertAlmostEqual(float(ratio), float(corr[1].norm() / corr[0].norm()), places=4)  # relative lengths kept
        torch.testing.assert_close(body_rms_normalise(torch.zeros(8, 21), cell_obj, 2, eps=1e-2), torch.zeros(8, 21))
        torch.testing.assert_close(segment_mean(torch.arange(8.0)[:, None], cell_obj, 2), torch.tensor([[2.0], [6.0]]))
        self.assertLess(GLOBAL_NORM_EPS, 1e-2)  # eps only keeps the zero start defined (Anka: no hidden magnitude)

    def test_fresh_network_has_the_norm_head_only_and_starts_at_the_configured_norm(self):
        net = Net.from_config(small(correction_direction="global_norm", global_norm_start=0.02))
        self.assertIsNotNone(net.norm_head)
        self.assertIsNone(net.step_head)  # no per-cell step: every parameter gets a gradient (DDP)
        self.assertTrue(torch.equal(net.norm_head.weight, torch.zeros_like(net.norm_head.weight)))
        self.assertAlmostEqual(float(net.norm_head.bias), math.log(0.02), places=6)
        self.assertEqual(TrainConfig().global_norm_start, 0.005)
        self.assertIsNone(Net.from_config(small()).norm_head)
        self.assertIsNotNone(Net.from_config(small()).step_head)
        raw = torch.randn(4, 21) * 7.0
        self.assertTrue(torch.equal(net.correction(raw), raw))  # the raw field; normalised per body in the forward
        with self.assertRaises(ValueError):
            Net.from_config(small(correction_direction="global_norm", global_norm_start=0.0))
        with self.assertRaises(ValueError):
            TrainConfig(global_norm_start=-1.0)

    def test_query_applies_the_body_norm_without_a_cap(self):
        # the norm head's weights are zero, so every body's norm is exactly the bias: 3 cells per query here, 60 times
        # the old step cap of 0.05 - no bound binds
        net = global_norm_net(norm=3.0)
        step = Step(net, Fusion())
        b = box_scene()
        step.prepare(b, torch.ones(b.O, dtype=torch.bool))
        out = step.query(b)
        self.assertTrue(torch.isfinite(out.E_after).all())
        torch.testing.assert_close(out.step, torch.full((b.C,), 3.0, dtype=torch.float64))  # the per-cell norm
        self.assertGreater(float(out.step.max()), float(net.step_cap) * 10)
        # and the achieved update is of that size: the RMS over a body's cells of the fused mode update is close to
        # the requested norm (the fusion projects the 21-mode request onto the corner displacements and back)
        for o in range(b.O):
            rms = out.dm_world[b.cell_obj == o].flatten(1).norm(dim=-1).square().mean().sqrt()
            self.assertGreater(float(rms), 1.0)  # far above anything the old cap (0.05) allowed

    def test_norm_is_predicted_afresh_and_every_parameter_receives_a_gradient(self):
        net = global_norm_net(norm=0.01)
        torch.nn.init.normal_(net.norm_head.weight, std=0.5)
        step = Step(net, Fusion())
        b = box_scene()
        step.prepare(b, torch.ones(b.O, dtype=torch.bool))
        norms = []
        for _ in range(3):
            out = step.query(b)
            norms.append(out.step[[0, b.C - 1]].clone())  # one cell of each body
            step.commit(b, out)
        self.assertFalse(torch.equal(norms[0], norms[1]))  # the norm follows the embeddings, no carried state
        self.assertTrue(bool((torch.stack(norms) > 0).all()))
        net.zero_grad()
        out = step.query(b)
        out.E_after.sum().backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)  # the DDP condition: no parameter without a gradient
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertIsNotNone(net.norm_head.weight.grad)
        self.assertGreater(float(net.norm_head.weight.grad.abs().sum()), 0.0)  # the norm is in the loss's graph

    def test_zero_field_at_the_zero_start(self):
        net = global_norm_net(random_head=False)  # correction head at zero: the field is zero, so no displacement
        step = Step(net, Fusion())
        b = box_scene()
        step.prepare(b, torch.ones(b.O, dtype=torch.bool))
        x0 = b.x.clone()
        out = step.query(b)
        self.assertTrue(torch.allclose(out.dm_world, torch.zeros_like(out.dm_world), atol=1e-12))
        # the fusion of a zero mode update changes a body only through its centroid target (the implicit-contact
        # Newton step of the default translation): every corner of a body moves by the same vector
        d = (out.cand_after - x0).detach()
        for o in range(b.O):
            rows = d[b.corner_obj == o]
            self.assertTrue(torch.allclose(rows, rows[:1].expand_as(rows), atol=1e-10))


class TestCellNorm(unittest.TestCase):
    """`correction_direction` "cell_norm" (Anka, 2026-10-14): the unit direction per cell with a per-cell length
    exp(step head), no cap; the per-cell counterpart of "global_norm"."""

    def test_fresh_network_moves_every_cell_by_the_start_and_has_no_cap(self):
        net = Net.from_config(small(correction_direction="cell_norm", cell_norm_start=0.02)).double()
        self.assertIsNone(net.norm_head)
        self.assertIsNotNone(net.step_head)
        self.assertTrue(torch.equal(net.step_head.weight, torch.zeros_like(net.step_head.weight)))
        self.assertAlmostEqual(float(net.step_head.bias), math.log(0.02), places=6)
        raw = torch.randn(6, 21, dtype=torch.float64) * torch.logspace(-1, 2, 6, dtype=torch.float64)[:, None]
        torch.testing.assert_close(
            net.correction(raw).norm(dim=-1), torch.ones(6, dtype=torch.float64), rtol=0.0, atol=1e-4
        )
        torch.nn.init.normal_(net.correction_head.weight, std=1.0)
        step = Step(net, Fusion())
        b = box_scene()
        step.prepare(b, torch.ones(b.O, dtype=torch.bool))
        out = step.query(b)
        self.assertTrue(torch.isfinite(out.E_after).all())
        torch.testing.assert_close(out.step, torch.full((b.C,), 0.02, dtype=torch.float64))  # every cell: the start
        with torch.no_grad():
            net.step_head.bias.fill_(math.log(4.0))  # 80 times the old cap: nothing binds
        out = step.query(b)
        torch.testing.assert_close(out.step, torch.full((b.C,), 4.0, dtype=torch.float64))
        self.assertGreater(float(out.step.max()), float(net.step_cap) * 50)

    def test_length_is_per_cell_and_every_parameter_receives_a_gradient(self):
        torch.manual_seed(3)
        net = Net.from_config(small(correction_direction="cell_norm")).double()
        torch.nn.init.normal_(net.correction_head.weight, std=1.0)
        torch.nn.init.normal_(net.step_head.weight, std=0.5)
        step = Step(net, Fusion())
        b = box_scene()
        step.prepare(b, torch.ones(b.O, dtype=torch.bool))
        out = step.query(b)
        self.assertTrue(bool((out.step > 0).all()))
        self.assertGreater(float(out.step.max() / out.step.min()), 1.02)  # the length differs from cell to cell
        net.zero_grad()
        out.E_after.sum().backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)  # DDP: no parameter without a gradient
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(float(net.step_head.weight.grad.abs().sum()), 0.0)
        self.assertEqual(TrainConfig().cell_norm_start, 0.005)
        with self.assertRaises(ValueError):
            TrainConfig(cell_norm_start=0.0)
        again = TrainConfig.from_dict({**small().to_dict(), "correction_direction": "cell_norm"})
        self.assertEqual(Net.from_config(again).correction_direction, "cell_norm")


class TestGlobalNormFromQuerySlots(unittest.TestCase):
    """`global_norm_source` "query_slots" (Anka, 2026-10-15): k learned query slots attend over the body's cells and
    the norm head reads their outputs; no translation module involved."""

    def test_shape_start_and_gradients(self):
        cfg = small(correction_direction="global_norm", global_norm_source="query_slots", global_norm_query_slots=3)
        net = Net.from_config(cfg).double()
        self.assertIsNone(net.step_head)
        self.assertEqual(tuple(net.global_norm_query_slot_vectors.shape), (3, 24))
        self.assertEqual(net.norm_head.in_features, 3 * 24)
        self.assertAlmostEqual(float(net.norm_head.bias), math.log(0.005), places=6)
        torch.manual_seed(4)
        torch.nn.init.normal_(net.correction_head.weight, std=1.0)
        step = Step(net, Fusion())
        b = box_scene()
        step.prepare(b, torch.ones(b.O, dtype=torch.bool))
        out = step.query(b)
        self.assertTrue(torch.isfinite(out.E_after).all())
        torch.testing.assert_close(out.step, torch.full((b.C,), 0.005, dtype=torch.float64))  # fresh: the start
        torch.nn.init.normal_(net.norm_head.weight, std=0.1)  # now the norm follows the slot read-out
        out = step.query(b)
        self.assertTrue(bool((out.step > 0).all()))
        self.assertFalse(bool((out.step[b.cell_obj == 0][0] == out.step[b.cell_obj == 1][0]).item()))
        net.zero_grad()
        out.E_after.sum().backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)  # DDP: no parameter without a gradient
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(float(net.global_norm_query_slot_vectors.grad.abs().sum()), 0.0)
        self.assertGreater(float(net.global_norm_query_kv.weight.grad.abs().sum()), 0.0)
        with self.assertRaises(ValueError):
            TrainConfig(**{**cfg.to_dict(), "global_norm_query_slots": 0})
        back = TrainConfig.from_dict({**cfg.to_dict()})
        self.assertEqual(back, cfg)


def translation_norm_config(mode="lognorm", **over) -> TrainConfig:
    return small(
        correction_direction="global_norm",
        global_norm_source="translation",
        learned_translation=True,
        translation_slots=2,
        translation_layers=1,
        translation_mode=mode,
        **over,
    )


class TestGlobalNormFromTranslation(unittest.TestCase):
    """`global_norm_source` "translation" (Anka, 2026-10-14, the second arm): the body's log norm is one more column
    of the translation module's read-out; no pooled head; pinned bodies and bodies without tokens still get a norm."""

    def test_network_shape_and_start(self):
        net = Net.from_config(translation_norm_config(global_norm_start=0.02))
        self.assertIsNone(net.norm_head)
        self.assertIsNone(net.step_head)
        self.assertTrue(net.translation.norm_column)
        self.assertEqual(net.translation.head.out_features, 5)  # direction 3 + log length + log norm
        self.assertAlmostEqual(float(net.translation.head.bias[3]), math.log(0.02), places=6)
        self.assertAlmostEqual(float(net.translation.head.bias[4]), math.log(0.02), places=6)
        self.assertEqual(Net.from_config(translation_norm_config("absolute")).translation.head.out_features, 4)
        self.assertEqual(Net.from_config(small(correction_direction="global_norm")).global_norm_source, "pooled")
        for bad in (
            {"correction_direction": "global_norm", "global_norm_source": "translation"},  # no learned translation
            {"correction_direction": "unit", "global_norm_source": "translation", "learned_translation": True},
            {"global_norm_source": "mean"},
        ):
            with self.assertRaises(ValueError):
                TrainConfig(**{**small().to_dict(), **bad})
        net = Net.from_config(translation_norm_config())
        with self.assertRaises(ValueError):  # the norm needs the translation module to run
            Step(net, Fusion(), translation="implicit_contact")

    def test_fresh_network_norm_is_the_start_for_every_body_including_pinned(self):
        from experiments.lido.tests.test_pinned_bodies_v5 import hanging_and_falling

        torch.manual_seed(0)
        net = Net.from_config(translation_norm_config(global_norm_start=0.02)).double()
        torch.nn.init.normal_(net.correction_head.weight, std=1.0)  # a non-zero field; the read-out stays fresh
        step = Step(net, Fusion(), translation="learned", translation_mode="lognorm", translation_cells="all")
        b, _ = hanging_and_falling()
        self.assertEqual(b.free_objects.tolist(), [False, True])
        step.prepare(b, torch.ones(b.O, dtype=torch.bool))
        out = step.query(b)
        self.assertTrue(torch.isfinite(out.E_after).all())
        torch.testing.assert_close(out.step, torch.full((b.C,), 0.02, dtype=torch.float64))  # pinned body too
        # a body without tokens (the falling body high above) and the pinned one: the norm column is the bias, not 0
        self.assertTrue(torch.equal(b.last_translation[0], torch.zeros(3, dtype=torch.float64)))  # pinned: no shift

    def test_norm_column_sets_the_norm_and_every_parameter_receives_a_gradient(self):
        torch.manual_seed(1)
        net = Net.from_config(translation_norm_config()).double()
        torch.nn.init.normal_(net.correction_head.weight, std=1.0)
        with torch.no_grad():
            net.translation.head.bias[4] = math.log(2.5)  # 50 times the old cap; the norm column alone sets it
        step = Step(net, Fusion(), translation="learned", translation_mode="lognorm", translation_cells="all")
        b = box_scene()
        step.prepare(b, torch.ones(b.O, dtype=torch.bool))
        out = step.query(b)
        torch.testing.assert_close(out.step, torch.full((b.C,), 2.5, dtype=torch.float64))
        self.assertIsNotNone(out.dm_world)
        torch.nn.init.normal_(net.translation.head.weight, std=0.5)  # now the norm follows the body representation
        out = step.query(b)
        self.assertFalse(bool((out.step[b.cell_obj == 0][0] == out.step[b.cell_obj == 1][0]).item()))
        net.zero_grad()
        out.E_after.sum().backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)  # DDP: no parameter without a gradient
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(float(net.translation.head.weight.grad[4].abs().sum()), 0.0)  # the norm column trains


class TestCommitGuard(unittest.TestCase):
    """`Step.commit` (Anka, 2026-10-14): a query whose energy is not finite for an object leaves that object's state
    as it was and counts the rejection; the other objects commit as before."""

    def test_non_finite_object_keeps_its_state(self):
        net = global_norm_net(norm=0.01)
        step = Step(net, Fusion())
        b = box_scene()
        step.prepare(b, torch.ones(b.O, dtype=torch.bool))
        self.assertTrue(torch.equal(b.rejected, torch.zeros(b.O, dtype=torch.int64)))
        out = step.query(b)
        before = {k: getattr(b, k).clone() for k in ("x", "E", "gX", "hist_grad", "hist_update")}
        out.E_after = out.E_after.clone()
        out.E_after[1] = float("nan")
        step.commit(b, out)
        rows0, rows1 = b.corner_obj == 0, b.corner_obj == 1
        cells0, cells1 = b.cell_obj == 0, b.cell_obj == 1
        # object 1 rejected the query ...
        self.assertTrue(torch.equal(b.x[rows1], before["x"][rows1]))
        self.assertTrue(torch.equal(b.E[1], before["E"][1]))
        self.assertTrue(torch.equal(b.gX[rows1], before["gX"][rows1]))
        self.assertTrue(torch.equal(b.hist_update[cells1], before["hist_update"][cells1]))
        self.assertTrue(torch.equal(b.hist_grad[cells1], before["hist_grad"][cells1]))
        # ... object 0 committed it
        self.assertTrue(torch.equal(b.x[rows0], out.cand_after.detach()[rows0]))
        self.assertTrue(torch.equal(b.E[0], out.E_after[0]))
        self.assertTrue(torch.equal(b.gX[rows0], out.gX_after[rows0]))
        self.assertTrue(torch.equal(b.hist_update[cells0], out.dm_world[cells0]))
        self.assertTrue(torch.isfinite(b.E).all())  # the batch never holds a non-finite energy
        self.assertEqual(b.rejected.tolist(), [0, 1])
        self.assertTrue(bool(b.hist_valid.all()))
        # a finite query commits everything and leaves the count
        out2 = step.query(b)
        step.commit(b, out2)
        self.assertTrue(torch.equal(b.x, out2.cand_after.detach()))
        self.assertEqual(b.rejected.tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
