# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Learned translation at rest (diagnostic of 2026-10-08): the shift the query keeps on the batch, the resting
floor-body mask and the horizontal norm, the None / zero paths without pairs or without the learned translation,
and the record keys in the validation records, the full-horizon summary, the epoch record, progress.json, the
SceneRunner and the dashboard line. Small synthetic batches on the CPU."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from experiments.learned_intrinsic_solver.mixed_report import TRANSLATION_REST_BIAS_LIMIT, write_mixed_report
from experiments.lido import contact, physics
from experiments.lido import report as R
from experiments.lido import validation as V
from experiments.lido.augment import Augmenter
from experiments.lido.config import TrainConfig
from experiments.lido.fusion import Fusion
from experiments.lido.network import Net
from experiments.lido.step import Step
from experiments.lido.tests.test_body_contact import two_boxes
from experiments.lido.tests.test_capture import SMALL
from experiments.lido.tests.test_diagnostics import _record_kwargs
from experiments.lido.tests.test_report import epoch_record
from experiments.lido.tests.test_scene_runner import make_runner_cpu, scene_cfg
from experiments.lido.tests.test_step import make as make_step_batch

PLANE_D = -0.3  # the floor 0.3 cells under box A's bottom samples: a plane pair for A (gap 0.3 < r), none for B


def floor_boxes(gap=0.4):
    """Two free boxes with the detection run: A stands on the floor (plane pairs), B sits `gap` cells over A (body
    pairs for gap < r, no pair at all for a large gap; never a plane pair). V = 0 and X_prev = X: both centroids
    are at rest."""
    b = two_boxes(gap=gap, plane_d=PLANE_D)
    b.pairs = contact.detect(b, b.X, b.V)
    return b


def learned_step(net_dtype=torch.float64, seed=0) -> Step:
    """A small network with the learned translation, its zero-initialised read-out head randomised so the shift is
    not zero, in a Step with `translation="learned"`."""
    cfg = TrainConfig(**SMALL, learned_translation=True)
    net = Net.from_config(cfg).to(net_dtype).eval()
    torch.manual_seed(seed)
    nn.init.normal_(net.translation.head.weight)
    nn.init.normal_(net.translation.head.bias)
    return Step(net, Fusion(), translation="learned")


class TestRestingTranslationBias(unittest.TestCase):
    def test_mask_picks_the_resting_floor_body_only(self):
        b = floor_boxes()
        self.assertGreater(int(((b.pairs.kind == contact.KIND_PLANE) & (b.pairs.obj == 0)).sum()), 0)
        self.assertEqual(int(((b.pairs.kind == contact.KIND_PLANE) & (b.pairs.obj == 1)).sum()), 0)
        self.assertGreater(int((b.pairs.kind == contact.KIND_BODY).sum()), 0)  # B touches A, not the floor
        b.last_translation = torch.tensor([[0.003, 0.5, 0.004], [0.3, 0.0, 0.4]], dtype=b.x.dtype)
        horizontal, resting = physics.resting_translation_bias(b, b.x)
        self.assertEqual(resting.tolist(), [True, False])
        self.assertEqual(horizontal.shape, (2,))
        self.assertEqual(horizontal.dtype, b.x.dtype)

    def test_horizontal_norm_ignores_y(self):
        b = floor_boxes()
        b.last_translation = torch.tensor([[0.003, 0.5, 0.004], [0.3, -7.0, 0.4]], dtype=b.x.dtype)
        horizontal, _ = physics.resting_translation_bias(b, b.x)
        self.assertAlmostEqual(float(horizontal[0]), 0.005, places=12)
        self.assertAlmostEqual(float(horizontal[1]), 0.5, places=12)
        b.last_translation = torch.tensor([[0.0, 3.0, 0.0], [0.0, 0.0, 0.0]], dtype=b.x.dtype)
        horizontal, _ = physics.resting_translation_bias(b, b.x)
        self.assertEqual(horizontal.tolist(), [0.0, 0.0])  # a vertical shift is not a drift

    def test_a_moving_body_is_not_resting(self):
        b = floor_boxes()
        b.X_prev[b.corner_obj == 0, 0] -= 0.01  # A's centroid moved 0.01 cells in the last step
        _, resting = physics.resting_translation_bias(b, b.x)
        self.assertEqual(resting.tolist(), [False, False])
        _, resting = physics.resting_translation_bias(b, b.x, speed_threshold=0.02)
        self.assertEqual(resting.tolist(), [True, False])  # below a looser threshold it rests again
        self.assertEqual(physics.REST_SPEED_THRESHOLD, 1e-3)

    def test_a_pinned_body_is_not_resting(self):
        b = floor_boxes()
        b.free_objects = torch.tensor([False, True])  # A pinned: its translation is not learned
        _, resting = physics.resting_translation_bias(b, b.x)
        self.assertEqual(resting.tolist(), [False, False])

    def test_only_valid_plane_pairs_count(self):
        b = floor_boxes()
        b.pairs.valid[b.pairs.kind == contact.KIND_PLANE] = False
        _, resting = physics.resting_translation_bias(b, b.x)
        self.assertEqual(resting.tolist(), [False, False])

    def test_capacity_layout_agrees_with_compact(self):
        b = floor_boxes()
        _, compact = physics.resting_translation_bias(b, b.x)
        b.pairs = contact.detect(b, b.X, b.V, capacity=True)
        _, padded = physics.resting_translation_bias(b, b.x)
        self.assertEqual(compact.tolist(), padded.tolist())
        self.assertEqual(compact.tolist(), [True, False])

    def test_without_pairs_or_without_learned_translation(self):
        b = two_boxes(gap=0.4, plane_d=PLANE_D)  # Batch.build leaves an empty pair list and no shift
        self.assertIsNone(b.last_translation)
        horizontal, resting = physics.resting_translation_bias(b, b.x)
        self.assertEqual(horizontal.tolist(), [0.0, 0.0])
        self.assertEqual(resting.tolist(), [False, False])
        self.assertEqual(physics.resting_translation_totals(b, b.x).tolist(), [0.0, 0.0, 0.0])
        b.pairs = contact.detect(b, b.X, b.V)  # pairs, still no learned shift: a resting body with zero shift
        horizontal, resting = physics.resting_translation_bias(b, b.x)
        self.assertEqual(horizontal.tolist(), [0.0, 0.0])
        self.assertEqual(resting.tolist(), [True, False])
        self.assertEqual(physics.resting_translation_totals(b, b.x).tolist(), [0.0, 1.0, 0.0])

    def test_totals_over_the_resting_bodies(self):
        b = floor_boxes()
        b.last_translation = torch.tensor([[0.003, 0.5, 0.004], [0.3, 0.0, 0.4]], dtype=b.x.dtype)
        total, count, peak = physics.resting_translation_totals(b, b.x).tolist()
        self.assertAlmostEqual(total, 0.005, places=12)
        self.assertEqual(count, 1.0)
        self.assertAlmostEqual(peak, 0.005, places=12)  # B's 0.5 is not counted: it does not rest on the floor


class TestStepKeepsTheShift(unittest.TestCase):
    def test_learned_query_keeps_a_detached_shift(self):
        b = two_boxes(gap=2.0, plane_d=PLANE_D)  # A on the floor with contact cells, B in the air without any
        step = learned_step()
        sel = torch.ones(2, dtype=torch.bool)
        step.prepare(b, sel)
        self.assertIsNone(b.last_translation)  # nothing before the first query
        self.assertEqual(int((b.pairs.obj == 1).sum()), 0)
        out = step.query(b)
        shift = b.last_translation
        self.assertEqual(tuple(shift.shape), (2, 3))
        self.assertEqual(shift.dtype, b.x.dtype)
        self.assertFalse(shift.requires_grad)
        self.assertTrue(torch.isfinite(shift).all())
        self.assertGreater(float(shift[0].abs().max()), 0.0)  # the randomised head moves the body in contact
        self.assertEqual(shift[1].tolist(), [0.0, 0.0, 0.0])  # no contact cells: the inertial target exactly
        # the shift is the centroid target's offset: the fused candidate's centroid moved by it
        c_before = physics.centroid(b, b.x)
        c_after = physics.centroid(b, out.cand_after.detach())
        self.assertLess(float((c_after[0] - c_before[0] - shift[0]).abs().max()), 1e-9)
        horizontal, resting = physics.resting_translation_bias(b, b.x)
        self.assertEqual(resting.tolist(), [True, False])
        self.assertAlmostEqual(float(horizontal[0]), float(shift[0, [0, 2]].norm()), places=12)

    def test_pinned_bodies_keep_a_zero_shift(self):
        _g, b, made, _gens = make_step_batch(O=2, randomize=False, net_kwargs={"learned_translation": True})
        self.assertFalse(b.any_free)  # the default grid pins one face
        step = Step(made.net, Fusion(), Augmenter("cpu"), noise_prob=0.0, translation="learned")
        step.prepare(b, torch.ones(2, dtype=torch.bool), None)
        step.query(b)
        self.assertEqual(tuple(b.last_translation.shape), (2, 3))
        self.assertEqual(b.last_translation.abs().sum().item(), 0.0)
        _, resting = physics.resting_translation_bias(b, b.x)
        self.assertFalse(bool(resting.any()))

    def test_newton_targets_keep_none(self):
        b = two_boxes(gap=0.4, plane_d=PLANE_D)
        net = Net.from_config(TrainConfig(**SMALL)).double().eval()
        step = Step(net, Fusion(), translation="implicit_contact")
        step.prepare(b, torch.ones(2, dtype=torch.bool))
        step.query(b)
        self.assertIsNone(b.last_translation)
        self.assertEqual(
            V.resting_translation_record(b), {"translation_rest_bias_mean": None, "translation_rest_bias_max": None}
        )

    def test_relayout_resets_the_shift(self):
        b = floor_boxes()
        b.last_translation = torch.zeros(2, 3, dtype=b.x.dtype)
        b.relayout(list(b.grids))
        self.assertIsNone(b.last_translation)


class TestRecords(unittest.TestCase):
    def test_validation_record_mean_and_max_over_resting_bodies(self):
        b = floor_boxes()
        b.last_translation = torch.tensor([[0.003, 0.5, 0.004], [0.3, 0.0, 0.4]], dtype=b.x.dtype)
        record = V.resting_translation_record(b)
        self.assertAlmostEqual(record["translation_rest_bias_mean"], 0.005, places=12)
        self.assertAlmostEqual(record["translation_rest_bias_max"], 0.005, places=12)
        metrics = V.scene_metrics(b)
        self.assertAlmostEqual(metrics["translation_rest_bias_mean"], 0.005, places=12)
        self.assertIn("translation_rest_bias_max", metrics)
        b.X_prev[b.corner_obj == 0, 0] -= 0.01  # no resting body: None, not 0
        self.assertEqual(
            V.resting_translation_record(b), {"translation_rest_bias_mean": None, "translation_rest_bias_max": None}
        )

    def test_full_horizon_summary(self):
        rows = [
            {
                "residual_n": 1.0,
                "energy_joule": 1.0,
                "translation_rest_bias_mean": 0.002,
                "translation_rest_bias_max": 0.004,
            },
            {
                "residual_n": 1.0,
                "energy_joule": 1.0,
                "translation_rest_bias_mean": None,
                "translation_rest_bias_max": None,
            },
            {
                "residual_n": 1.0,
                "energy_joule": 1.0,
                "translation_rest_bias_mean": 0.004,
                "translation_rest_bias_max": 0.006,
            },
        ]
        samples = [
            {"seed": 0, "physical_records": rows[:2], "survived": True},
            {"seed": 1, "physical_records": rows[2:], "survived": False},  # its records still count
        ]
        full = R.summarize_full_horizon(samples, iterations=2, physical_steps=2, seconds=1.0)
        self.assertAlmostEqual(full["translation_rest_bias_mean"], 0.003, places=12)
        self.assertAlmostEqual(full["translation_rest_bias_max"], 0.006, places=12)
        none = [{"seed": 0, "physical_records": [rows[1]], "survived": True}]
        full = R.summarize_full_horizon(none, iterations=1, physical_steps=1, seconds=1.0)
        self.assertEqual((full["translation_rest_bias_mean"], full["translation_rest_bias_max"]), (None, None))
        _record, _cheap, body_mode = epoch_record()  # body-mode records never carried the keys
        self.assertEqual(
            (body_mode["translation_rest_bias_mean"], body_mode["translation_rest_bias_max"]), (None, None)
        )

    def test_epoch_record_and_progress_carry_the_keys(self):
        record, _, _ = epoch_record()
        self.assertIsNone(record["translation_rest_bias_mean"])
        self.assertIsNone(record["regime"]["translation_rest_bias_max"])
        kwargs = _record_kwargs()
        kwargs["regime"].update({"translation_rest_bias_mean": 0.002, "translation_rest_bias_max": 0.004})
        with tempfile.TemporaryDirectory() as directory:
            rr = R.RunReport(directory, TrainConfig(max_epochs=3), 1)
            record = R.build_epoch_record(**kwargs, translation_rest_bias_mean=0.002, translation_rest_bias_max=0.004)
            rr.log_epoch(record)
            row = json.loads((Path(directory) / "report.json").read_text())["epochs"][0]
            self.assertEqual((row["translation_rest_bias_mean"], row["translation_rest_bias_max"]), (0.002, 0.004))
            self.assertEqual(row["regime"]["translation_rest_bias_mean"], 0.002)
            progress = json.loads((Path(directory) / "progress.json").read_text())
            self.assertEqual(progress["regime"]["translation_rest_bias_max"], 0.004)

    def test_scene_runner_records_once_per_step_with_the_learned_translation(self):
        cfg = scene_cfg(pre_roll_max_steps=0, learned_translation=True)
        runner, step = make_runner_cpu(cfg)
        self.assertEqual(step.translation, "implicit_contact")  # the test helper's Step: switch the target rule
        step.translation = "learned"
        runner.start_epoch(1)
        for _ in range(runner.U):
            runner.commit(step.query(runner.batch))
        self.assertEqual(runner.failures, [])
        self.assertEqual(len(runner.translation_rest_history), len(runner.stale_history))
        self.assertGreater(len(runner.translation_rest_history), 0)
        for total, count, peak in runner.translation_rest_history:
            self.assertIsInstance(count, int)
            self.assertTrue(total >= 0.0 and peak >= 0.0 and count >= 0)
        summary = runner.epoch_summary()
        bodies = sum(count for _, count, _ in runner.translation_rest_history)
        self.assertEqual(summary["translation_rest_steps"], len(runner.translation_rest_history))
        self.assertEqual(summary["translation_rest_bodies"], bodies)
        if bodies:
            total = sum(t for t, _, _ in runner.translation_rest_history)
            self.assertAlmostEqual(summary["translation_rest_bias_mean"], total / bodies)
            self.assertEqual(
                summary["translation_rest_bias_max"],
                max(p for _, c, p in runner.translation_rest_history if c),
            )
        else:
            self.assertIsNone(summary["translation_rest_bias_mean"])
            self.assertIsNone(summary["translation_rest_bias_max"])
        runner.start_epoch(2)  # the history starts afresh
        self.assertEqual(runner.translation_rest_history, [])

    def test_scene_runner_records_nothing_with_the_newton_targets(self):
        runner, step = make_runner_cpu(scene_cfg(pre_roll_max_steps=0))
        runner.start_epoch(1)
        for _ in range(runner.U):
            runner.commit(step.query(runner.batch))
        self.assertGreater(len(runner.stale_history), 0)
        self.assertEqual(runner.translation_rest_history, [])
        summary = runner.epoch_summary()
        self.assertEqual(summary["translation_rest_steps"], 0)
        self.assertIsNone(summary["translation_rest_bias_mean"])
        self.assertIsNone(summary["translation_rest_bias_max"])


class TestDashboardLine(unittest.TestCase):
    def _page(self, mean, peak, full_mean=None, full_max=None) -> str:
        record, _, _ = epoch_record()
        record["translation_rest_bias_mean"] = mean
        record["translation_rest_bias_max"] = peak
        record["full_horizon_validation"]["translation_rest_bias_mean"] = full_mean
        record["full_horizon_validation"]["translation_rest_bias_max"] = full_max
        report = {"status": "running", "config": {"max_epochs": 10}, "epochs": [record], "completed_epochs": 1}
        with tempfile.TemporaryDirectory() as directory:
            write_mixed_report(directory, report)
            return (Path(directory) / "index.html").read_text()

    def test_warning_above_the_limit(self):
        self.assertEqual(TRANSLATION_REST_BIAS_LIMIT, 1e-3)
        page = self._page(0.003, 0.005)
        self.assertIn('class="warning"', page)
        self.assertIn("Learned translation at rest, epoch 1", page)
        self.assertIn("training mean 0.003 / max 0.005", page)
        self.assertIn("above 0.001 cells per query", page)

    def test_value_shown_without_warning_below_the_limit(self):
        page = self._page(0.0005, 0.0009)
        self.assertNotIn('class="warning"', page)
        self.assertIn("training mean 0.0005 / max 0.0009", page)

    def test_validation_value_alone_can_warn(self):
        page = self._page(None, None, full_mean=0.002, full_max=0.004)
        self.assertIn('class="warning"', page)
        self.assertIn("full-horizon validation mean 0.002 / max 0.004", page)
        self.assertNotIn("training mean", page)

    def test_no_line_without_a_value(self):
        page = self._page(None, None)
        self.assertNotIn("Learned translation at rest", page)
        self.assertNotIn('class="warning"', page)


if __name__ == "__main__":
    unittest.main()
