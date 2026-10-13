# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The reference-free benchmark mode (Anka's design, 2026-10-12): the state set built without the exact answer,
the force residual and the energy change as the measures, the "settled" exclusion, the rollout guards."""

from __future__ import annotations

import math
import shutil
import unittest

import torch

from experiments.lido.bench import schema as S
from experiments.lido.bench import site, states, stats, tier_rollout, tier_states
from experiments.lido.bench.cli import checkpoint_label
from experiments.lido.network import Net
from experiments.lido.tests.test_bench_end_to_end import (
    CELLS,
    K_VALUES,
    QUERIES,
    SCENES,
    STEPS,
    perturbed,
    save_checkpoint,
    small_cfg,
    temp_dir,
)


class TestReferenceFree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        cls.cfg = small_cfg()
        cls.tmp = temp_dir()
        torch.manual_seed(11)
        fresh = Net.from_config(cls.cfg)
        cls.paths = [cls.tmp / "run_a" / "epoch_0004.pt", cls.tmp / "run_b" / "epoch_0002.pt"]
        for p in cls.paths:
            p.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(cls.paths[0], fresh, cls.cfg, epoch=4, step_cap=0.05)
        save_checkpoint(cls.paths[1], perturbed(fresh, 0.05, seed=3), cls.cfg, epoch=2, step_cap=0.05)
        cls.labels = [checkpoint_label(p) for p in cls.paths]
        cls.set_dir = cls.tmp / "set"
        cls.manifest = states.harvest(
            cls.cfg,
            [str(p) for p in cls.paths],
            cls.set_dir,
            devices=["cpu"],
            scene_indices=SCENES,
            steps=STEPS,
            cells=CELLS,
            queries_per_step=QUERIES,
            spare_steps=0,
            two_start_fraction=0.0,
            references=False,
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_manifest_without_references(self):
        """No certificate, the flag set, the start residual (N) and the start energy (J) in every record; the
        manifest round-trips through disk."""
        m = self.manifest
        self.assertTrue(m.reference_free)
        self.assertEqual(len(m.states), len(SCENES) * len(STEPS))
        for meta in m.states:
            self.assertIsNone(meta.certificate)
            self.assertTrue(math.isfinite(meta.residual_start_n) and meta.residual_start_n > 0.0, meta.residual_start_n)
            self.assertTrue(math.isfinite(meta.energy_start_joule))
            self.assertFalse(meta.excluded)
        again = states.load_manifest(self.set_dir)
        self.assertTrue(again.reference_free)
        self.assertEqual(again.to_dict(), m.to_dict())

    def test_settled_exclusion(self):
        """A start residual below `skip_residual_n` has nothing left to solve: the state is excluded as "settled"."""
        out = self.tmp / "settled"
        m = states.harvest(
            self.cfg,
            [str(p) for p in self.paths],
            out,
            devices=["cpu"],
            scene_indices=SCENES[:1],
            steps=STEPS[:1],
            cells=CELLS,
            queries_per_step=QUERIES,
            spare_steps=0,
            two_start_fraction=0.0,
            references=False,
            settings=S.ReferenceSettings(skip_residual_n=1e30),
        )
        self.assertTrue(m.states)
        for meta in m.states:
            self.assertTrue(meta.excluded)
            self.assertEqual(meta.exclusion_reason, "settled")

    def test_tier_a_measures_summary_and_page(self):
        """Tier A on the reference-free set: the residual ratio stands in for rho, `r` stays empty (no S_E), the
        absolute residual and the energy change are recorded per K; the summary and the page build."""
        out = self.tmp / "bench"
        results: dict[str, S.CheckpointResult] = {}
        for path, label in zip(self.paths, self.labels, strict=True):
            info, passes, manifest = tier_states.run_tier_a(
                path, self.set_dir, "cpu", out=out / label, K_values=K_VALUES
            )
            self.assertEqual(sorted(passes), ["A1", "A2"])
            for pass_result in passes.values():
                self.assertEqual(len(pass_result.states), len(self.manifest.states))
                for row in pass_result.states:
                    self.assertEqual(sorted(row.rho), list(K_VALUES))
                    self.assertEqual(row.r, {})
                    self.assertEqual(sorted(row.residual_n), [0, *K_VALUES])
                    self.assertEqual(sorted(row.energy_change), list(K_VALUES))
                    self.assertTrue(all(math.isfinite(v) and v > 0.0 for v in row.residual_n.values()), row.residual_n)
                    self.assertTrue(all(0.0 <= v <= S.CLIP_MAX for v in row.rho.values()), row.rho)
                    self.assertTrue(math.isfinite(row.Phi_0) and math.isfinite(row.Phi_8))
                    self.assertFalse(row.wall_crossing)
                    self.assertEqual(row.rho_body, [])
                again = S.TierAPassResult.from_dict(pass_result.to_dict())
                self.assertEqual(again.to_dict(), pass_result.to_dict())
            summary = stats.summarize_pass(passes["A1"].states, "A1")
            self.assertTrue(math.isfinite(summary.S))
            self.assertTrue(math.isnan(summary.S_E))  # no reference, no energy score; NaN is the "missing" value
            self.assertTrue(math.isnan(summary.digits_above_floor))
            self.assertTrue(summary.residual_n_8 is not None and summary.residual_n_8 > 0.0)
            self.assertTrue(summary.energy_change_8 is not None and math.isfinite(summary.energy_change_8))
            results[label] = S.CheckpointResult(
                checkpoint=info, passes=passes, raw_dir=str(out / label), set_hash=manifest.set_hash
            )
        bench = stats.compare_checkpoints(results, self.manifest, reset_penetration_r=0.0, draws=50)
        html = site.headline_table(bench, self.manifest)
        self.assertIn("residual_8 / residual_0", html)
        self.assertIn("Residual after 8 queries", html)
        self.assertIn("Energy removed by 8 queries", html)

    def test_survival_guards(self):
        """The rollout guards of the design: NaN, energy blow-up, penetration, magnification per axis, residual."""
        cfg = small_cfg()
        cfg.reset_penetration_r = 0.5
        base = {
            "finite": True,
            "energy_joule": 1.0,
            "energy_floor_ratio": 1.0,
            "penetration_r": 0.0,
            "edge_ratio_max": [1.2, 1.5],
            "residual_n": 10.0,
        }
        self.assertEqual(tier_rollout.survival(base, cfg), (True, None))
        self.assertEqual(tier_rollout.survival({**base, "finite": False}, cfg), (False, "nonfinite"))
        self.assertEqual(tier_rollout.survival({**base, "penetration_r": 0.9}, cfg), (True, None))  # reported only
        strict = S.ReferenceSettings(rollout_fail_on_penetration=True)
        self.assertEqual(tier_rollout.survival({**base, "penetration_r": 0.9}, cfg, strict), (False, "penetration"))
        self.assertEqual(
            tier_rollout.survival({**base, "edge_ratio_max": [1.0, 4.5]}, cfg), (True, None)
        )  # one stretched edge
        self.assertEqual(tier_rollout.survival({**base, "edge_ratio_max": [1.0, 12.0]}, cfg), (False, "magnification"))
        self.assertEqual(tier_rollout.survival({**base, "residual_n": 2e6}, cfg), (False, "residual"))
        loose = S.ReferenceSettings(rollout_max_edge_ratio=20.0, rollout_max_residual_n=1e7)
        self.assertEqual(
            tier_rollout.survival({**base, "edge_ratio_max": [1.0, 12.0], "residual_n": 2e6}, cfg, loose), (True, None)
        )
        for kind in ("magnification", "residual"):
            self.assertIn(kind, S.FAILURE_KINDS)
        self.assertIn("settled", S.EXCLUSION_REASONS)

    def test_tier_b_ranking(self):
        """Tier B ranks by its own numbers: survivors first, then the mean of the step-mean residual; checkpoints
        without rollouts last. Tier A's order only breaks ties."""

        def scene(i: int, survived: bool, res_mean: float) -> S.TierBSceneResult:
            return S.TierBSceneResult(
                scene_index=i,
                size_class="8k",
                regime="training",
                steps=300,
                survived=survived,
                residual_n_mean=res_mean,
            )

        def ck(label: str, scenes=None) -> S.CheckpointResult:
            roll = None
            if scenes is not None:
                roll = S.TierBResult(
                    steps=300,
                    queries_per_step=8,
                    translation="run",
                    scenes=scenes,
                    survivors=sum(s.survived for s in scenes),
                )
            return S.CheckpointResult(
                checkpoint=S.CheckpointInfo(label=label, path=label, sha256=""), passes={}, rollout=roll
            )

        result = S.BenchmarkResult(
            ranking=["a", "b", "c", "d"],
            checkpoints={
                "a": ck("a", [scene(0, True, 50.0), scene(1, False, 10.0)]),  # one survivor
                "b": ck("b", [scene(0, True, 30.0), scene(1, True, 40.0)]),  # two survivors, mean 35 N
                "c": ck("c", [scene(0, True, 20.0), scene(1, True, 20.0)]),  # two survivors, mean 20 N: first
                "d": ck("d"),  # no rollout: last
            },
        )
        self.assertEqual(site.ranked_tier_b(result), ["c", "b", "a", "d"])
        html = site.tier_b_table(result)
        self.assertIn("ranked by survivors", html)
        self.assertLess(html.index(">c<"), html.index(">b<"))


if __name__ == "__main__":
    unittest.main()
