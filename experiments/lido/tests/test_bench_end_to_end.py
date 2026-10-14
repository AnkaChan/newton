# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""End to end on the CPU: a 2-scene 1000-cell state set driven by a fresh tiny network, references for its states,
tier A for two checkpoints (the fresh network and the same network with perturbed weights), a short tier B rollout,
compare and the page.

The float64 reference solver takes two to three minutes per 1000-cell state on the CPU even with loose tolerances
(measured 2026-10-08: 123 to 173 s, status reference_b after 5 load rounds), so the references here come from a
stand-in solver with the contract's `ReferenceSolution`: `x* = Y + 0.01` on the free rows, `Phi* = Phi(Y)` minus
at least 200 loss floors (and half of `|Phi(Y)|`), zero load, no wall-active pair. Tier A's measurements (energies, residuals, ratios, clipping,
flags) run on the real float64 twin against that reference. `test_bench_reference` covers the solver itself."""

import copy
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from experiments.lido import physics, rollout
from experiments.lido.augment import Augmenter
from experiments.lido.bench import reference, site, states, stats, tier_rollout, tier_states
from experiments.lido.bench import schema as S
from experiments.lido.bench.cli import checkpoint_label
from experiments.lido.config import TrainConfig
from experiments.lido.fusion import Fusion
from experiments.lido.grid import GridCache
from experiments.lido.network import Net
from experiments.lido.step import Step, translation_options

SCRATCH = Path(
    "/run/openclaw/horde/claude-1000/-home-horde/6f2dbbfa-ee69-4521-a503-7727aff141b1/scratchpad/bench_tmp/end_to_end"
)
CELLS = 1000
STEPS = (0, 2)
QUERIES = 2
K_VALUES = (1, 2)
SCENES = [0, 1]


def small_cfg(**kw) -> TrainConfig:
    """A fast CPU base config: box bodies, the v5 world without the well, a tiny network."""
    d = {
        "scene_mode": "v5",
        "scene_curriculum": False,
        "world_well": False,
        "body_shapes": "box",
        "scene_cells": CELLS,
        "device": "cpu",
        "pinned_body_fraction": 1 / 3,
        "resting_body_fraction": 0.3,
        "beam_fraction": 0.1,
        # the capped forms: this test's state set and its "fresh network barely moves" checks were built on them
        # (the defaults are the capless forms since 2026-10-14)
        "correction_direction": "squash",
        "translation_mode": "absolute",
        "hidden_dim": 24,
        "edge_hidden_dim": 12,
        "num_heads": 2,
        "contact_hidden_dim": 8,
    }
    d.update(kw)
    return TrainConfig.from_dict(d)


def temp_dir() -> Path:
    base = SCRATCH if SCRATCH.parent.parent.is_dir() else None
    if base is not None:
        base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="e2e_", dir=base))


def save_checkpoint(path: Path, net: Net, cfg: TrainConfig, *, epoch: int, step_cap: float) -> None:
    """A checkpoint in the trainer's format with its own step cap."""
    torch.save(
        {
            "network_state": net.state_dict(),
            "epoch": epoch,
            "updates_done": 0,
            "config": cfg.to_dict(),
            "step_cap_state": {"advanced": 3, "last_metric": None},
            "step_cap": step_cap,
        },
        path,
    )


def perturbed(net: Net, scale: float, seed: int) -> Net:
    """A copy of `net` with Gaussian noise of `scale` added to every parameter (a candidate that moves)."""
    other = copy.deepcopy(net)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(torch.randn(p.shape, generator=gen) * scale)
    return other


def fake_solution(batch, settings=None, *, two_start=False, two_start_seed=0, device=None, shift: float = 0.01):
    """The stand-in reference (module docstring)."""
    Y = batch.Y.to(torch.float64)
    x_star = Y.clone()
    free = ~batch.pinned
    x_star[free] += shift
    rms = float(((x_star - Y)[free] ** 2).sum(-1).mean().sqrt()) if int(free.sum()) else 0.0
    Phi_Y = float(batch.E.to(torch.float64).sum())
    # far below any energy a candidate reaches, so the fake reference never flags a wall crossing (`Phi_8 < Phi*`);
    # at least the 200 floors the skip rule asks for
    Phi_star = Phi_Y - max(200.0 * float(batch.material.floor.to(torch.float64).sum()), 0.5 * abs(Phi_Y))
    cert = S.ReferenceCertificate(
        status="converged",
        residual_projected=1e-9,
        residual_raw=2e-9,
        residual_start=0.5,
        active_set_size=0,
        wall_active_count=0,
        load_rounds=1,
        Phi_star=Phi_star,
        inverted_Y=0,
        inverted_star=0,
        two_start=S.TwoStartCheck(checked=bool(two_start), agree=True if two_start else None),
        preconditioner="jacobi",
    )
    Q = int(batch.pairs.count)
    return reference.ReferenceSolution(
        x_star=x_star,
        load=torch.zeros(Q, dtype=torch.float64),
        Phi_star=Phi_star,
        Phi_Y=Phi_Y,
        residual_start=0.5,
        rho_floor=1e-6,
        r_floor=1e-11,
        rms_Y_star=rms,
        wall_active=torch.zeros(Q, dtype=torch.bool),
        certificate=cert,
    )


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        cls.cfg = small_cfg()
        cls.tmp = temp_dir()
        torch.manual_seed(11)
        fresh = Net.from_config(cls.cfg)
        moved = perturbed(fresh, 0.05, seed=3)
        cls.paths = [
            cls.tmp / "run_a" / "checkpoints" / "epoch_0004.pt",
            cls.tmp / "run_b" / "checkpoints" / "epoch_0002.pt",
        ]
        for p in cls.paths:
            p.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(cls.paths[0], fresh, cls.cfg, epoch=4, step_cap=0.05)
        save_checkpoint(cls.paths[1], moved, cls.cfg, epoch=2, step_cap=0.05)
        cls.labels = [checkpoint_label(p) for p in cls.paths]
        cls.set_dir = cls.tmp / "set"
        with mock.patch.object(reference, "solve_reference", fake_solution):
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
            )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_state_set(self):
        """Build the 2-scene set: four states with references, both drivers, hashes that verify."""
        m = self.manifest
        self.assertEqual(len(m.states), 4)
        self.assertEqual([(s.scene_index, s.step) for s in m.states], [(0, 0), (0, 2), (1, 0), (1, 2)])
        self.assertEqual([d.label for d in m.drivers], self.labels)
        self.assertTrue(all(s.certificate is not None and not s.excluded for s in m.states))
        self.assertEqual(states.verify_manifest(self.set_dir), [])

    def test_tier_a_compare_and_page(self):
        """Run tier A for two checkpoints on the set, compare and build the page; the row counts, the ranking and
        the JSON round trip hold."""
        out = self.tmp / "bench"
        results: dict[str, S.CheckpointResult] = {}
        for path, label in zip(self.paths, self.labels, strict=True):
            ckpt_out = out / label
            info, passes, manifest = tier_states.run_tier_a(
                path, self.set_dir, "cpu", out=ckpt_out, K_values=K_VALUES, settings=self.manifest.reference_settings
            )
            self.assertEqual(info.label, label)
            self.assertEqual((info.step_cap, info.step_cap_source), (0.05, "checkpoint"))
            self.assertEqual(sorted(passes), ["A1", "A2"])
            for name, pass_result in passes.items():
                self.assertEqual(pass_result.label, S.PASSES[name])
                self.assertEqual(len(pass_result.states), 4)
                self.assertTrue((ckpt_out / f"tier_a_{name}.json").is_file())
                again = S.TierAPassResult.load(ckpt_out / f"tier_a_{name}.json")
                self.assertEqual(again.to_dict(), pass_result.to_dict())
                for row in pass_result.states:
                    self.assertEqual(sorted(row.rho), list(K_VALUES))
                    self.assertFalse(row.failed)
                    self.assertFalse(row.pair_mismatch)
                    self.assertFalse(row.wall_crossing)
                    self.assertTrue(all(1e-6 <= v <= 10.0 for v in row.rho.values()))
                    self.assertTrue(all(1e-11 <= v <= 10.0 for v in row.r.values()))
                    self.assertTrue(math.isfinite(row.Phi_0) and math.isfinite(row.Phi_8))
                    self.assertGreater(row.rms_0, 0.0)
                    self.assertEqual(len(row.rho_body), len(row.body_class))
            result = S.CheckpointResult(
                checkpoint=info, passes=passes, raw_dir=str(ckpt_out), set_hash=manifest.set_hash
            )
            result.save(ckpt_out / "checkpoint.json")
            results[label] = result
        # the fresh network's heads are zero, so only the centroid Newton step of the free bodies in contact moves its
        # candidate: every ratio stays near 1 (bitwise 1 on the scene with pinned bodies only); the perturbed network
        # moves the candidate on at least one state
        fresh = results[self.labels[0]].passes["A1"].states
        K = max(K_VALUES)
        self.assertTrue(all(0.9 < row.rho[K] < 1.1 for row in fresh), [r.rho for r in fresh])
        self.assertTrue(all(0.5 < row.r[K] < 1.5 for row in fresh), [r.r for r in fresh])
        self.assertTrue(any(abs(row.rho[K] - 1.0) < 1e-12 for row in fresh))
        moved = results[self.labels[1]].passes["A1"].states
        self.assertTrue(
            any(abs(a.rho[K] - b.rho[K]) > 1e-6 for a, b in zip(fresh, moved, strict=True)), [r.rho for r in moved]
        )
        # A1 and A2 differ only through the history: at step 0 the driver's history is empty, so the rows agree
        for label in self.labels:
            a1 = {r.index: r for r in results[label].passes["A1"].states}
            a2 = {r.index: r for r in results[label].passes["A2"].states}
            for index in (m.index for m in self.manifest.states if m.step == 0):
                self.assertEqual(a1[index].rho, a2[index].rho, (label, index))
        bench = stats.compare_checkpoints(
            results, self.manifest, R_values=[0.1, 0.1004], reset_penetration_r=self.cfg.reset_penetration_r, draws=200
        )
        self.assertEqual(sorted(bench.ranking), sorted(self.labels))
        self.assertEqual(len(bench.paired), 4)  # one pair x four metrics
        self.assertEqual(set(bench.eligibility), set(self.labels))
        self.assertAlmostEqual(bench.R, 0.0004, places=9)
        for label in self.labels:
            summary = bench.checkpoints[label].passes["A1"].summary
            self.assertIsNotNone(summary)
            self.assertEqual(summary.state_count, 4)
            self.assertEqual(summary.scene_count, 2)
            self.assertTrue(math.isfinite(summary.S))
            self.assertIsNotNone(summary.S_ci)
            self.assertEqual(summary.S_ci.cluster_count, 2)
        bench.flags = {"states": str(self.set_dir), "DETERMINISTIC": True}
        bench.save(out / "benchmark.json")
        again = S.BenchmarkResult.load(out / "benchmark.json")
        self.assertEqual(again.to_dict(), bench.to_dict())
        page = site.build_page(again, out, manifest=self.manifest)
        text = page.read_text(encoding="utf-8")
        self.assertEqual(page, out / site.PAGE_NAME)
        for label in self.labels:
            self.assertIn(label, text)
        self.assertIn("Step cap source", text)
        self.assertIn("Minimum detectable difference", text)
        self.assertIn("Repeatability R", text)
        # row counts: the headline has one column per checkpoint; tier A tables one row per group
        headline = site.headline_table(again, self.manifest)
        self.assertEqual(headline.count("<tr>") - 1, headline.count("<td>") // (len(self.labels) + 1))
        tier_a = site.tier_a_table(again, "A1")
        self.assertEqual(tier_a.count("<tr>") - 1, 1 + len(S.SIZE_CLASSES) + len(S.REGIMES))
        self.assertEqual(site.tier_b_table(again).count("<tr>") - 1, len(self.labels))  # "not run" rows
        matrix = site.compare_matrix(again)
        self.assertEqual(matrix.count("<tr>") - 1, len(stats.PAIRED_METRICS))
        self.assertIn("benchmark.json", site.links_section(again, out))
        self.assertEqual(site.excluded_table(again, self.manifest).count("<tr>") - 1, 0)

    def test_tier_b_short_rollout(self):
        """Roll the two scenes for three steps on the CPU with the fresh checkpoint: both survive, the metrics are
        finite and the result round-trips."""
        out = self.tmp / "tier_b"
        result = tier_rollout.run_tier_b(
            self.paths[0],
            self.cfg,
            "cpu",
            steps=3,
            queries_per_step=QUERIES,
            scene_indices=SCENES,
            cells=CELLS,
            momentum_steps=2,
            out=out,
        )
        self.assertEqual([s.scene_index for s in result.scenes], SCENES)
        self.assertEqual((result.survivors, result.all_survived), (2, True))
        self.assertEqual((result.steps, result.queries_per_step), (3, QUERIES))
        for s in result.scenes:
            self.assertEqual(s.steps, 3)
            self.assertIsNone(s.failure_kind)
            self.assertTrue(math.isfinite(s.penetration_max_r))
            self.assertTrue(math.isfinite(s.residual_n_median))
            self.assertTrue(math.isfinite(s.edge_ratio_p99))
            self.assertTrue(s.final_metrics["finite"])
        drift = result.scenes[0].momentum_drift  # scene 0 is the 8k training scene
        self.assertIsNotNone(drift)
        self.assertEqual(result.momentum_drift, drift)
        again = S.TierBResult.load(out / "tier_b.json")
        self.assertEqual(again.to_dict(), result.to_dict())
        merged = tier_rollout.merge_tier_b([again])
        self.assertEqual(merged.survivors, 2)

    def test_survival_and_schedule(self):
        """Apply the survival rule to hand-made metrics and split the size classes over devices."""
        cfg = self.cfg
        ok = {"finite": True, "energy_joule": 1.0, "energy_floor_ratio": 10.0, "penetration_r": 0.5}
        self.assertEqual(tier_rollout.survival(ok, cfg), (True, None))
        self.assertEqual(tier_rollout.survival({**ok, "finite": False}, cfg), (False, "nonfinite"))
        self.assertEqual(tier_rollout.survival({**ok, "energy_joule": float("nan")}, cfg), (False, "nonfinite"))
        blown = {**ok, "energy_floor_ratio": 10.0 * cfg.blowup_energy_factor}
        self.assertEqual(tier_rollout.survival(blown, cfg), (False, "blowup_energy"))
        deep = {**ok, "penetration_r": cfg.reset_penetration_r + 1.0}
        self.assertEqual(tier_rollout.survival(deep, cfg), (True, None))  # penetration is reported, not a failure
        strict = S.ReferenceSettings(rollout_fail_on_penetration=True)
        self.assertEqual(tier_rollout.survival(deep, cfg, strict), (False, "penetration"))
        self.assertEqual(
            tier_rollout.schedule_processes(["cuda:1", "cuda:2", "cuda:3"]),
            [("cuda:1", ["128k"]), ("cuda:2", ["8k"]), ("cuda:3", ["32k"])],
        )
        self.assertEqual(
            tier_rollout.schedule_processes(["cuda:2", "cuda:3"]), [("cuda:2", ["128k"]), ("cuda:3", ["8k", "32k"])]
        )
        self.assertEqual(tier_rollout.schedule_processes(["cpu"]), [("cpu", ["8k", "32k", "128k"])])
        self.assertEqual(tier_rollout.momentum_scene_index(), 0)
        self.assertEqual(tier_rollout.momentum_scene_index([1, 2]), None)

    def test_evaluate_failed_candidate(self):
        """A non-finite candidate maps every ratio to the cap and sets `failed`; the row keeps its place."""
        meta = self.manifest.states[0]
        record = states.load_record(self.set_dir / meta.file)
        grids, aug = GridCache("cpu"), Augmenter("cpu")
        torch.manual_seed(0)
        step = Step(
            Net.from_config(self.cfg), Fusion(batched=True), None, noise_prob=0.0, **translation_options(self.cfg)
        )
        batch = states.batch_from_record(record, grids, aug, "cpu")
        old = physics.DETERMINISTIC
        physics.DETERMINISTIC = True
        try:
            original = step.query

            def nan_query(b):
                out = original(b)
                out.cand_after = out.cand_after.detach().clone()
                out.cand_after[0] = float("nan")
                return out

            with mock.patch.object(step, "query", nan_query):
                row = tier_states.evaluate(step, batch, record, pass_name="A1", K_values=K_VALUES)
        finally:
            physics.DETERMINISTIC = old
            batch.release()
        self.assertTrue(row.failed)
        self.assertEqual(set(row.rho.values()), {S.CLIP_MAX})
        self.assertEqual(set(row.r.values()), {S.CLIP_MAX})
        self.assertEqual(set(row.nu.values()), {S.CLIP_MAX})
        self.assertEqual(row.index, meta.index)
        self.assertTrue(math.isfinite(row.Phi_0))
        self.assertFalse(math.isfinite(row.Phi_8))
        # the cap on the bodies the skip rule reports (free corners, RMS_b >= 1e-3), None on the others
        reported = [v for v in row.rho_body if v is not None]
        self.assertTrue(reported)
        self.assertEqual(set(reported), {S.CLIP_MAX})
        free_bodies = {int(o) for o in batch.corner_obj[~batch.pinned].tolist()}
        self.assertEqual({i for i, v in enumerate(row.rho_body) if v is not None}, free_bodies)
        with self.assertRaises(ValueError):
            tier_states.evaluate(step, batch, record, pass_name="A9")
        # a finite candidate with a non-finite committed energy is a failed query as well
        batch2 = states.batch_from_record(record, grids, aug, "cpu")
        physics.DETERMINISTIC = True
        try:
            original_commit = step.commit

            def nan_commit(b, out):
                original_commit(b, out)
                b.E = b.E.clone()
                b.E[0] = float("nan")

            with mock.patch.object(step, "commit", nan_commit):
                row2 = tier_states.evaluate(step, batch2, record, pass_name="A1", K_values=K_VALUES)
        finally:
            physics.DETERMINISTIC = old
            batch2.release()
        self.assertTrue(row2.failed)
        self.assertEqual(set(row2.rho.values()), {S.CLIP_MAX})

    def test_cli_run_compare_report(self):
        """Drive the CLI end to end on the fixture set: `run` (tier A only, two checkpoints, no drift guard),
        then `compare` and `report`; `benchmark.json` and `index.html` exist, round-trip and record the flags the
        tiers ran with."""
        import functools

        from experiments.lido.bench import cli

        out = self.tmp / "cli_bench"
        quick_tier_a = functools.partial(tier_states.run_tier_a, K_values=K_VALUES)
        with mock.patch.object(tier_states, "run_tier_a", quick_tier_a):
            code = cli.main(
                [
                    "run",
                    "--checkpoints",
                    *[str(p) for p in self.paths],
                    "--states",
                    str(self.set_dir),
                    "--out",
                    str(out),
                    "--devices",
                    "cpu",
                    "--tiers",
                    "A",
                    "--skip-drift-guard",
                ]
            )
        self.assertEqual(code, 0)
        bench = S.BenchmarkResult.load(out / "benchmark.json")
        self.assertEqual(sorted(bench.checkpoints), sorted(self.labels))
        self.assertEqual(bench.flags["DETERMINISTIC"], True)  # what the tier ran with, not the restored global
        self.assertFalse(physics.DETERMINISTIC)
        self.assertTrue(bench.flags["manifest_verified"])
        self.assertTrue(bench.flags["drift_guard_skipped"])
        self.assertIsNone(bench.drift_guard)
        self.assertEqual(bench.flags["tiers"], ["A"])
        for label in self.labels:
            ck = bench.checkpoints[label]
            self.assertEqual(sorted(ck.passes), ["A1", "A2"])
            self.assertTrue(all(p.deterministic for p in ck.passes.values()))
            self.assertEqual(len(ck.passes["A1"].states), 4)
            self.assertFalse(ck.eligible)  # no rollout ran
            self.assertTrue((out / label / "checkpoint.json").is_file())
        page = (out / site.PAGE_NAME).read_text(encoding="utf-8")
        self.assertIn("SKIPPED on purpose", page)
        self.assertIn("Manifest hash check", page)
        self.assertIn("References with an energy increase", page)
        # compare and report rebuild the files from the per-checkpoint JSON and keep the run's flags
        self.assertEqual(cli.main(["compare", "--out", str(out)]), 0)
        again = S.BenchmarkResult.load(out / "benchmark.json")
        self.assertEqual(again.ranking, bench.ranking)
        self.assertEqual(again.flags["DETERMINISTIC"], True)
        self.assertEqual(len(again.paired), 4)
        (out / site.PAGE_NAME).unlink()
        self.assertEqual(cli.main(["report", "--out", str(out)]), 0)
        self.assertTrue((out / site.PAGE_NAME).is_file())
        self.assertEqual(cli.load_checkpoint_results(out).keys(), set(self.labels))
        # a changed record fails the manifest hash check and run refuses to score
        path = self.set_dir / self.manifest.states[0].file
        original = path.read_bytes()
        try:
            with open(path, "ab") as f:
                f.write(b"\0")
            argv = ["run", "--checkpoints", str(self.paths[0]), "--states", str(self.set_dir), "--out", str(out / "x")]
            code = cli.main([*argv, "--devices", "cpu", "--tiers", "A", "--skip-drift-guard"])
            self.assertEqual(code, 1)
            self.assertFalse((out / "x" / "benchmark.json").exists())
        finally:
            path.write_bytes(original)

    def test_tier_b_parallel_merges_workers(self):
        """Run the multi-process branch of `run_tier_b_parallel` with the pool replaced by an inline map: the
        payload round trip through `TrainConfig.to_dict`, the per-device class split and `merge_tier_b`."""

        class InlinePool:
            def __init__(self, n):
                self.n = n

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def map(self, fn, payloads):
                return [fn(p) for p in payloads]

        class InlineContext:
            Pool = InlinePool

        with mock.patch("multiprocessing.get_context", lambda method: InlineContext()):
            result = tier_rollout.run_tier_b_parallel(
                self.paths[0],
                self.cfg,
                ["cpu", "cpu"],
                size_classes=("8k", "32k"),
                steps=2,
                queries_per_step=QUERIES,
                scene_indices=SCENES,
                cells=CELLS,
                momentum=False,
                out=self.tmp / "tier_b_parallel",
            )
        self.assertEqual([s.scene_index for s in result.scenes], SCENES)  # both 8k scenes, from one worker
        self.assertEqual((result.survivors, result.steps), (2, 2))
        self.assertTrue(result.deterministic)
        self.assertEqual(result.compile_mode, rollout.COMPILE_MODE)
        self.assertTrue((self.tmp / "tier_b_parallel" / "tier_b.json").is_file())


if __name__ == "__main__":
    unittest.main()
