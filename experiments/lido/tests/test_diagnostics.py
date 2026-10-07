# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Diagnostics (2026-10-07): stale contact samples, lattice edge-length ratios, pair-capacity overflow, their
readouts in the SceneRunner, the epoch record and the render statistics, and the dashboard's step-minimum warning.
Small synthetic grids on the CPU."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from experiments.learned_intrinsic_solver.mixed_report import write_mixed_report
from experiments.lido import contact, physics, render_scenes
from experiments.lido import jobs as J
from experiments.lido import report as R
from experiments.lido import validation as V
from experiments.lido.batch import Batch
from experiments.lido.config import TrainConfig
from experiments.lido.grid import Grid
from experiments.lido.tests.test_body_contact import two_boxes
from experiments.lido.tests.test_contact import DT, UP, make_batch, make_scene
from experiments.lido.tests.test_report import epoch_record
from experiments.lido.tests.test_scene_runner import MASTER, make_runner_cpu, scene_cfg
from experiments.lido.tests.test_step import make as make_step_batch


class TestStaleSamples(unittest.TestCase):
    def test_no_motion_no_stale(self):
        b = two_boxes()
        b.pairs = contact.detect(b, b.X, b.V)
        stale, in_contact = contact.stale_samples(b, b.x)
        self.assertEqual(stale.shape, (b.S,))
        self.assertGreater(int(in_contact.sum()), 0)  # the boxes touch
        self.assertEqual(int(stale.sum()), 0)
        self.assertEqual(float(contact.stale_fraction(b, b.x)), 0.0)

    def test_contact_samples_count_once_per_sample(self):
        b = two_boxes()
        b.pairs = contact.detect(b, b.X, b.V)
        _, in_contact = contact.stale_samples(b, b.x)
        valid_samples = torch.unique(b.pairs.sample[b.pairs.valid])
        self.assertEqual(int(in_contact.sum()), int(valid_samples.numel()))
        self.assertTrue(bool(in_contact[valid_samples].all()))

    def test_motion_beyond_margin_is_stale_only_for_the_moved_body(self):
        b = two_boxes()
        b.pairs = contact.detect(b, b.X, b.V)
        _, in_contact = contact.stale_samples(b, b.x)
        margin = contact.R_SAMPLE  # V = 0: the detection margin is r
        x = b.X.clone()
        rows = b.corner_obj == 1
        x[rows, 0] += 0.9 * margin  # body 1 slides less than its margin: nothing stale
        stale, _ = contact.stale_samples(b, x)
        self.assertEqual(int(stale.sum()), 0)
        x[rows, 0] += 0.3 * margin  # ... now beyond it: every contact sample of body 1 is stale, none of body 0
        stale, _ = contact.stale_samples(b, x)
        body1 = (b.sample_obj == 1) & in_contact
        self.assertTrue(bool((stale == body1).all()))
        self.assertGreater(int(stale.sum()), 0)
        self.assertAlmostEqual(float(contact.stale_fraction(b, x)), int(body1.sum()) / int(in_contact.sum()), places=12)

    def test_margin_grows_with_the_sample_speed(self):
        b = two_boxes()
        b.V[b.corner_obj == 1, 0] = 1.0  # body 1 moves one cell per step: margin r + 1
        b.pairs = contact.detect(b, b.X, b.V)
        x = b.X.clone()
        x[b.corner_obj == 1, 0] += 1.2  # beyond r, within r + 1
        stale, _ = contact.stale_samples(b, x)
        self.assertEqual(int(stale[b.sample_obj == 1].sum()), 0)

    def test_capacity_layout_agrees_with_compact(self):
        b = two_boxes()
        x = b.X.clone()
        x[b.corner_obj == 0] += 0.8
        b.pairs = contact.detect(b, b.X, b.V)
        stale_c, contact_c = contact.stale_samples(b, x)
        b.pairs = contact.detect(b, b.X, b.V, capacity=True)
        stale_p, contact_p = contact.stale_samples(b, x)
        self.assertTrue(bool((stale_c == stale_p).all()) and bool((contact_c == contact_p).all()))

    def test_without_pairs_everything_is_false(self):
        b = two_boxes()  # Batch.build leaves an empty pair list
        stale, in_contact = contact.stale_samples(b, b.x)
        self.assertFalse(bool(stale.any()) or bool(in_contact.any()))
        self.assertEqual(float(contact.stale_fraction(b, b.x)), 0.0)


class TestEdgeLengthRatio(unittest.TestCase):
    def test_lattice_edges_are_unique_axis_pairs(self):
        g = Grid.build((2, 2, 3), pins="none")
        b = Batch.build([g], "cpu", DT)
        edges = physics.lattice_edges(b)
        self.assertEqual(edges.shape, (2, 24 + 24 + 27))  # x: 2*3*4, y: 3*2*4, z: 3*3*3
        self.assertTrue(bool((edges[0] < edges[1]).all()))
        d = (b.rest[edges[0]] - b.rest[edges[1]]).abs()
        self.assertTrue(bool((d.sum(-1) == 1).all()))  # every edge spans one cell along one axis
        self.assertIs(physics.lattice_edges(b), edges)  # cached

    def test_rest_shape_gives_ratio_one(self):
        g = Grid.build((2, 2, 3), pins="none")
        b = Batch.build([g, g], "cpu", DT)
        p99, mx = physics.edge_ratio_stats(b, b.rest.to(DT))
        self.assertEqual(p99.shape, (2,))
        torch.testing.assert_close(p99, torch.ones(2, dtype=DT))
        torch.testing.assert_close(mx, torch.ones(2, dtype=DT))

    def test_stretch_of_one_body_shows_in_that_body_only(self):
        g = Grid.build((2, 2, 3), pins="none")
        b = Batch.build([g, g], "cpu", DT)
        x = b.rest.to(DT).clone()
        rows = b.corner_obj == 1
        x[rows, 0] *= 1.5  # the 24 x edges of body 1 (of its 75) stretch to 1.5
        p99, mx = physics.edge_ratio_stats(b, x)
        self.assertAlmostEqual(float(mx[0]), 1.0)
        self.assertAlmostEqual(float(p99[0]), 1.0)
        self.assertAlmostEqual(float(mx[1]), 1.5)
        self.assertAlmostEqual(float(p99[1]), 1.5)  # rank round(0.99 x 74) = 73 of 75 lies among the stretched
        x[rows, 0] = b.rest[rows, 0].to(DT)
        x[b.cells[b.cell_obj == 1][0, 0], 2] -= 0.4  # one corner of body 1 moves: its z edge stretches to 1.4
        p99, mx = physics.edge_ratio_stats(b, x)
        self.assertAlmostEqual(float(mx[1]), 1.4)
        self.assertLess(float(p99[1]), 1.4)  # the single worst edge of 75 lies above the P99 rank
        self.assertAlmostEqual(float(mx[0]), 1.0)
        # the P99 agrees with the nearest-rank quantile of the body's own ratios
        ratio, body = physics.edge_length_ratio(b, x)
        own = ratio[body == 1].sort().values
        self.assertAlmostEqual(float(p99[1]), float(own[round(0.99 * (own.numel() - 1))]))

    def test_collapse_reads_below_one(self):
        g = Grid.build((2, 2, 2), pins="none")
        b = Batch.build([g], "cpu", DT)
        x = b.rest.to(DT) * torch.tensor([1.0, 0.5, 1.0], dtype=DT)
        p99, mx = physics.edge_ratio_stats(b, x)
        ratio, _ = physics.edge_length_ratio(b, x)
        self.assertAlmostEqual(float(ratio.min()), 0.5)
        self.assertAlmostEqual(float(mx[0]), 1.0)
        self.assertAlmostEqual(float(p99[0]), 1.0)

    def test_relayout_resets_the_cache(self):
        g2, g3 = Grid.build((2, 2, 2), pins="none"), Grid.build((3, 2, 2), pins="none")
        b = Batch.build([g2], "cpu", DT)
        first = physics.lattice_edges(b)
        b.relayout([g3])
        self.assertIsNone(b.lattice_edges)
        self.assertNotEqual(physics.lattice_edges(b).shape, first.shape)

    def test_scene_metrics_and_full_horizon_summary_carry_the_ratios(self):
        b = two_boxes()
        m = V.scene_metrics(b)
        self.assertEqual(len(m["edge_ratio_p99"]), 2)
        self.assertEqual(len(m["edge_ratio_max"]), 2)
        self.assertTrue(all(abs(v - 1.0) < 1e-9 for v in m["edge_ratio_p99"] + m["edge_ratio_max"]))
        m.pop("finite")
        m["edge_ratio_max"] = [1.0, 1.7]
        samples = [{"seed": 0, "physical_records": [m, m], "survived": True}]
        summary = R.summarize_full_horizon(samples, iterations=2, physical_steps=2, seconds=1.0)
        self.assertEqual(summary["final_edge_ratio_max"], {"mean": 1.7, "max": 1.7})
        self.assertAlmostEqual(summary["final_edge_ratio_p99"]["max"], 1.0)
        # body-mode records carry one value per record
        body = [{"seed": 0, "physical_records": [{"edge_ratio_max": 1.2, "edge_ratio_p99": 1.1}], "survived": True}]
        summary = R.summarize_full_horizon(body, iterations=1, physical_steps=1, seconds=1.0)
        self.assertEqual(summary["final_edge_ratio_max"]["max"], 1.2)

    def test_render_statistics_and_caption(self):
        _g, b, step, _gens = make_step_batch(O=1, randomize=False)
        _frames, stats, done, nan_step = render_scenes.simulate(step, b, steps=2, h=0.025)
        self.assertEqual(done, 2)
        self.assertIsNone(nan_step)
        self.assertEqual(len(stats[0]), 7)
        p99, mx = stats[0][5], stats[0][6]
        self.assertTrue(0.5 < p99 <= mx < 2.0)
        caption = render_scenes.sequence_caption(
            {
                "bodies": 1,
                "cells": 12,
                "kappa": 10.0,
                "steps": 2,
                "steps_done": 2,
                "max_edge_ratio": mx,
                "max_edge_ratio_p99": p99,
            }
        )
        self.assertIn(f"edge length ratio P99 {p99:.2f} / max {mx:.2f}", caption)
        self.assertNotIn("edge length ratio", render_scenes.sequence_caption({"bodies": 1}))


class TestPairOverflow(unittest.TestCase):
    def _under_one_sample(self, n_points: int, radius: float = 0.3):
        """A box on a plane with `n_points` static discs stacked under the centre of one bottom face sample."""
        g = Grid.build((2, 1, 2), pins="none")
        torch.manual_seed(0)
        b = make_batch(g, noise=0.0, vel=0.0)
        bottom = ((b.sample_face == 2).nonzero().flatten())[0]  # a -y face (hex.FACE_AXIS 1, sign -1)
        xs = b.X[b.sample_corners[bottom]].mean(0)
        pts = [(float(xs[0]), float(xs[1]) - 0.2, float(xs[2]))] * n_points  # gap 0.2 >= -r, within the margin
        b.scene = make_scene(points=pts, normals=[UP] * n_points, radii=[radius] * n_points)
        return b, int(bottom)

    def test_more_candidates_than_slots_marks_the_sample(self):
        b, sample = self._under_one_sample(contact.M_PAIR + 2)
        pairs = contact.detect(b, b.X, b.V)
        self.assertEqual(pairs.overflow.shape, (b.S,))
        self.assertEqual(pairs.overflow.nonzero().flatten().tolist(), [sample])
        self.assertEqual(contact.overflow_count(pairs), 1)
        kept = int(((pairs.sample == sample) & (pairs.kind == contact.KIND_STATIC) & pairs.valid).sum())
        self.assertEqual(kept, contact.M_PAIR)  # the k nearest were kept, the rest dropped
        padded = contact.detect(b, b.X, b.V, capacity=True)
        self.assertTrue(bool((padded.overflow == pairs.overflow).all()))

    def test_within_capacity_no_overflow(self):
        b, sample = self._under_one_sample(contact.M_PAIR)
        pairs = contact.detect(b, b.X, b.V)
        kept = int(((pairs.sample == sample) & (pairs.kind == contact.KIND_STATIC) & pairs.valid).sum())
        self.assertEqual(kept, contact.M_PAIR)  # all candidates fit
        self.assertEqual(contact.overflow_count(pairs), 0)
        self.assertFalse(bool(pairs.overflow.any()))

    def test_empty_pairs_count_zero(self):
        self.assertEqual(contact.overflow_count(None), 0)
        b = two_boxes()
        self.assertIsNone(b.pairs.overflow)
        self.assertEqual(contact.overflow_count(b.pairs), 0)


class TestSceneRunnerReadouts(unittest.TestCase):
    def test_one_stale_fraction_per_step_and_one_overflow_count_per_detection(self):
        cfg = scene_cfg(pre_roll_max_steps=0)  # no pre-roll at the last growth stage: the test stays short
        runner, step = make_runner_cpu(cfg)
        runner.start_epoch(1)
        jobs = J.sample_epoch_jobs(MASTER, 1, cfg)
        for _ in range(runner.U):
            runner.commit(step.query(runner.batch))
        self.assertEqual(runner.failures, [])
        self.assertEqual(len(runner.stale_history), sum(j.H for j in jobs))
        self.assertEqual(len(runner.overflow_history), len(runner.pair_history))
        self.assertTrue(all(0.0 <= f <= 1.0 for f in runner.stale_history))
        self.assertTrue(all(isinstance(n, int) and n >= 0 for n in runner.overflow_history))
        summary = runner.epoch_summary()
        self.assertEqual(summary["stale_steps"], len(runner.stale_history))
        self.assertEqual(summary["stale_fraction_max"], max(runner.stale_history))
        self.assertAlmostEqual(summary["stale_fraction_mean"], sum(runner.stale_history) / len(runner.stale_history))
        self.assertEqual(summary["pair_overflow_sum"], sum(runner.overflow_history))
        self.assertEqual(summary["pair_overflow_per_step"], runner.overflow_history)
        runner.start_epoch(2)  # the histories start afresh
        self.assertEqual((runner.stale_history, runner.overflow_history[1:]), ([], []))


def _record_kwargs() -> dict:
    return {
        "epoch": 1,
        "loss": 0.5,
        "query_count": 8,
        "updates": 4,
        "seconds": 1.0,
        "lr": 1e-4,
        "grad_norm_mean": 0.1,
        "grad_norm_max": 0.2,
        "step_mean": 0.01,
        "step_min": 0.005,
        "step_max": 0.02,
        "tie_cell_count": 0,
        "mean_force_residual_n": 1.0,
        "resets": 0,
        "failures": [],
        "regime": {
            "stage": 0,
            "k_max": 1,
            "h_max": 2,
            "queries": 8,
            "filler_queries": 0,
            "updates": 4,
            "step_cap": 0.02,
            "stale_sample_fraction_mean": 0.125,
            "stale_sample_fraction_max": 0.5,
            "pair_overflow_samples": 7,
        },
        "available_K": [1],
        "available_H": [1, 2],
        "contact_scene_fraction": 1.0,
        "contact_realized_fraction": 1.0,
        "contact_max_penetration_r": 0.1,
    }


class TestEpochRecordKeys(unittest.TestCase):
    def test_record_and_progress_carry_the_diagnostics(self):
        record, _, _ = epoch_record()
        self.assertIn("stale_sample_fraction_mean", record)
        self.assertIsNone(record["pair_overflow_samples"])  # not measured: None, not 0
        with tempfile.TemporaryDirectory() as directory:
            rr = R.RunReport(directory, TrainConfig(max_epochs=3), 1)
            record = R.build_epoch_record(
                **_record_kwargs(),
                stale_sample_fraction_mean=0.125,
                stale_sample_fraction_max=0.5,
                pair_overflow_samples=7,
            )
            rr.log_epoch(record)
            row = json.loads((Path(directory) / "report.json").read_text())["epochs"][0]
            self.assertEqual((row["stale_sample_fraction_mean"], row["stale_sample_fraction_max"]), (0.125, 0.5))
            self.assertEqual(row["pair_overflow_samples"], 7)
            progress = json.loads((Path(directory) / "progress.json").read_text())
            self.assertEqual(progress["regime"]["stale_sample_fraction_max"], 0.5)
            self.assertEqual(progress["regime"]["pair_overflow_samples"], 7)


class TestStepMinimumWarning(unittest.TestCase):
    def _page(self, step_min, step_cap) -> str:
        record, _, _ = epoch_record()
        record["step_size_min"] = step_min
        record["regime"]["step_cap"] = step_cap
        report = {"status": "running", "config": {"max_epochs": 10}, "epochs": [record], "completed_epochs": 1}
        with tempfile.TemporaryDirectory() as directory:
            write_mixed_report(directory, report)
            return (Path(directory) / "index.html").read_text()

    def test_warning_below_one_thousandth_of_the_cap(self):
        page = self._page(5e-6, 0.01)
        self.assertIn('class="warning"', page)
        self.assertIn("below 0.001 x the step cap 0.01", page)
        self.assertIn("step-size minimum of epoch 1 is 5e-06", page)

    def test_no_warning_at_or_above_the_ratio(self):
        self.assertNotIn('class="warning"', self._page(1e-5, 0.01))
        self.assertNotIn('class="warning"', self._page(0.004, 0.01))

    def test_missing_values_give_no_warning(self):
        self.assertNotIn('class="warning"', self._page(None, 0.01))
        self.assertNotIn('class="warning"', self._page(1e-9, None))
        self.assertNotIn('class="warning"', self._page(1e-9, 0.0))


if __name__ == "__main__":
    unittest.main()
