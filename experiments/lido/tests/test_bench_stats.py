# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""`bench.stats`: the aggregation rules of design section 2 and the statistics of section 7 on hand-made data."""

import math
import unittest

import numpy as np

from experiments.lido.bench import schema as S
from experiments.lido.bench import stats as ST

CLASS_SCENES = {"8k": 12, "32k": 12, "128k": 8}
STEPS = 6


def state(
    index: int,
    scene: int,
    size_class: str,
    rho_8: float,
    *,
    r_8: float | None = None,
    regime: str = "training",
    driver: str = "d0",
    wall_crossing: bool = False,
    failed: bool = False,
    excluded: bool = False,
    regression: bool = False,
    rho_body=(),
    body_class=(),
) -> S.TierAStateResult:
    r_8 = rho_8 if r_8 is None else r_8
    return S.TierAStateResult(
        index=index,
        scene_index=scene,
        size_class=size_class,
        regime=regime,
        driver=driver,
        rho={1: 0.9, 2: 0.7, 4: 0.5, 8: rho_8},
        r={1: 0.9, 2: 0.7, 4: 0.5, 8: r_8},
        nu={1: 0.9, 2: 0.7, 4: 0.5, 8: rho_8},
        regression=regression,
        wall_crossing=wall_crossing,
        failed=failed,
        excluded=excluded,
        rho_body=list(rho_body),
        body_class=list(body_class),
    )


def clustered_values(rng, *, mean: float, scene_sd: float, state_sd: float, steps: int = STEPS):
    """Synthetic benchmark values: a class offset plus a scene effect plus state noise. Returns
    `(values, scenes, classes, true_mean)`; the class offsets cancel in the equal-weight class mean."""
    offsets = {"8k": -0.2, "32k": 0.0, "128k": 0.2}
    values, scenes, classes = [], [], []
    scene = 0
    for c, n in CLASS_SCENES.items():
        for _ in range(n):
            effect = rng.normal(0.0, scene_sd)
            for _ in range(steps):
                values.append(mean + offsets[c] + effect + rng.normal(0.0, state_sd))
                scenes.append(scene)
                classes.append(c)
            scene += 1
    return values, scenes, classes, mean


def scene_states(rng, label: str, *, mean: float, scene_sd: float = 0.2, state_sd: float = 0.05, steps: int = 3):
    """TierAStateResults of one checkpoint on the 32-scene layout: `log10 rho_8` clustered by scene."""
    values, scenes, classes, _ = clustered_values(rng, mean=mean, scene_sd=scene_sd, state_sd=state_sd, steps=steps)
    out = []
    for i, (v, scene, c) in enumerate(zip(values, scenes, classes, strict=True)):
        driver = "d0" if scene % 2 == 0 else "d1"
        regime = S.REGIMES[scene % 3]
        out.append(state(i, scene, c, 10.0**v, driver=driver, regime=regime, rho_body=[10.0**v, 10.0 ** (v - 0.1)]))
    return out


def generic_class_mean(values, classes) -> float:
    """`class_mean` under another name: a statistic that takes the generic bootstrap loop, not the fast path."""
    return ST.class_mean(values, classes)


class TestClipping(unittest.TestCase):
    def test_clip_to_floor_and_cap(self):
        """Clip a ratio into `[floor, cap]` and report a finite value as not failed."""
        self.assertEqual(ST.clip_ratio(0.5, 1e-6), (0.5, False))
        self.assertEqual(ST.clip_ratio(1e-9, 1e-6), (1e-6, False))
        self.assertEqual(ST.clip_ratio(25.0, 1e-6), (10.0, False))
        self.assertEqual(ST.clip_ratio(0.5, 1e-6, cap=0.25), (0.25, False))

    def test_non_finite_maps_to_cap_with_failed(self):
        """Map NaN and infinities to the cap and set the failed flag."""
        for bad in (float("nan"), float("inf"), float("-inf"), None):
            clipped, failed = ST.clip_ratio(bad, 1e-6)
            self.assertEqual(clipped, S.CLIP_MAX)
            self.assertTrue(failed)

    def test_floor_above_cap_or_non_finite(self):
        """Use the cap when the floor exceeds it and zero when the floor is not finite."""
        self.assertEqual(ST.clip_ratio(0.5, 20.0), (10.0, False))
        self.assertEqual(ST.clip_ratio(-0.5, float("nan")), (0.0, False))

    def test_state_score(self):
        """Take `log10` of the clipped ratio and keep a zero ratio finite."""
        self.assertAlmostEqual(ST.state_score(0.01), -2.0)
        self.assertAlmostEqual(ST.state_score(10.0), 1.0)
        self.assertTrue(math.isfinite(ST.state_score(0.0)))


class TestAggregation(unittest.TestCase):
    def test_class_mean_equal_weight(self):
        """Weight every size class equally regardless of its state count and drop non-finite values."""
        values = [1.0, 1.0, 1.0, 1.0, 3.0, float("nan")]
        classes = ["8k", "8k", "8k", "8k", "128k", "128k"]
        self.assertAlmostEqual(ST.class_mean(values, classes), 2.0)
        self.assertTrue(math.isnan(ST.class_mean([float("nan")], ["8k"])))
        self.assertTrue(math.isnan(ST.class_mean([], [])))

    def test_summarize_pass_hand_made(self):
        """Aggregate a hand-made pass: `S`, `G`, `S_E` without wall crossings, the counts and the body medians."""
        states = [
            state(
                0,
                0,
                "8k",
                0.1,
                rho_body=[0.1, 0.01, 0.001, None],
                body_class=["free", "resting", "pinned_held", "free"],
            ),
            state(1, 0, "8k", 0.001, r_8=0.5, wall_crossing=True, regression=True),
            state(2, 1, "32k", 0.01, regime="collision", rho_body=[0.01], body_class=["free"]),
            state(3, 2, "128k", 0.1, regime="pinned", excluded=True),
            state(4, 2, "128k", 1.0, regime="pinned", failed=True),
        ]
        floors = {0: 1e-6, 1: 1e-6, 2: 1e-6, 3: 1e-6, 4: 1e-6}
        summary = ST.summarize_pass(states, "A1", floors=floors)
        # 8k: mean(-1, -3) = -2; 32k: -2; 128k: 0 (the excluded state leaves the mean) -> S = -4/3.
        self.assertAlmostEqual(summary.S, -4.0 / 3.0)
        self.assertAlmostEqual(summary.G, 10.0**summary.S)
        self.assertAlmostEqual(summary.digits_above_floor, -4.0 / 3.0 + 6.0)
        # S_E without the wall-crossing state: 8k -1, 32k -2, 128k 0 -> -1.
        self.assertAlmostEqual(summary.S_E, -1.0)
        self.assertEqual(summary.wall_crossing_count, 1)
        self.assertEqual(summary.failed_count, 1)
        self.assertEqual(summary.excluded_count, 1)
        self.assertEqual(summary.failure_count, 2)
        self.assertEqual(summary.class_means, {"8k": -2.0, "32k": -2.0, "128k": 0.0})
        self.assertAlmostEqual(summary.regime_means["training"], -2.0)
        self.assertAlmostEqual(summary.regime_means["collision"], -2.0)
        self.assertAlmostEqual(summary.regime_means["pinned"], 0.0)
        # Body medians on the ratios: state 0 median(0.1, 0.01, 0.001) = 0.01 -> log10 = -2; state 2 -> -2; the
        # skipped body (None) does not count. Per body class: free -1 (8k) and -2 (32k), resting -2, pinned held -3.
        self.assertAlmostEqual(summary.body_median, -2.0)
        self.assertAlmostEqual(summary.body_class_medians["free"], (-1.0 + -2.0) / 2.0)
        self.assertAlmostEqual(summary.body_class_medians["resting"], -2.0)
        self.assertAlmostEqual(summary.body_class_medians["pinned_held"], -3.0)
        self.assertAlmostEqual(summary.regression_fraction, 0.25)
        self.assertEqual(summary.state_count, 4)
        self.assertEqual(summary.scene_count, 3)
        self.assertIsNone(summary.S_ci)
        self.assertTrue(math.isnan(ST.summarize_pass(states, "A1").digits_above_floor))

    def test_summarize_pass_empty(self):
        """Return NaN means and zero counts for a pass without states."""
        summary = ST.summarize_pass([], "A1")
        self.assertTrue(math.isnan(summary.S))
        self.assertEqual(summary.state_count, 0)
        self.assertIsNone(summary.body_median)

    def test_nan_candidate_maps_to_cap(self):
        """Score a NaN `rho_8` as `log10 CLIP_MAX` and keep its row aligned in the paired comparison."""
        bad = state(0, 0, "8k", float("nan"), failed=True)
        good = state(0, 0, "8k", 0.1)
        self.assertAlmostEqual(ST.summarize_pass([bad], "A1").S, 1.0)
        self.assertEqual(ST.summarize_pass([bad], "A1").failed_count, 1)
        cmp = ST.paired_difference([bad, state(1, 1, "32k", 0.1)], [good, state(1, 1, "32k", 0.1)], draws=200)
        self.assertEqual(cmp.scene_count, 2)
        self.assertAlmostEqual(cmp.D, 1.0)  # (1 - (-1)) / 2 classes, the 32k scene adds 0

    def test_scene_means(self):
        """Average the aligned values per scene index and drop non-finite values."""
        states = [state(0, 3, "8k", 0.1), state(1, 3, "8k", 0.1), state(2, 1, "8k", 0.1)]
        self.assertEqual(ST.scene_means(states, [1.0, 3.0, float("nan")]), {3: 2.0})

    def test_split_by_driver(self):
        """Split the states by driver label, with the manifest and aliases filling missing drivers."""
        manifest = S.Manifest(
            states=[
                S.StateRecordMeta(index=i, scene_index=i, step=0, driver=d, size_class="8k", regime="training", file="")
                for i, d in enumerate(["d0", "d1", "d0"])
            ]
        )
        states = [state(0, 0, "8k", 0.1, driver="d0"), state(1, 1, "8k", 0.1, driver="d1"), state(2, 2, "8k", 0.1)]
        states[2].driver = ""
        own, other = ST.split_by_driver(states, "d0", manifest)
        self.assertEqual([s.index for s in own], [0, 2])
        self.assertEqual([s.index for s in other], [1])
        self.assertEqual([s.on_own_trajectory for s in states], [True, False, True])
        own, other = ST.split_by_driver(states, "other", manifest, aliases=["d1"])
        self.assertEqual([s.index for s in own], [1])


class TestBootstrap(unittest.TestCase):
    def test_coverage_on_clustered_data(self):
        """Cover the known mean in 93 to 97 % of 2,000 trials on synthetic clustered data (design section 7)."""
        rng = np.random.default_rng(7)
        trials, covered = 2000, 0
        for t in range(trials):
            values, scenes, classes, truth = clustered_values(rng, mean=-1.5, scene_sd=0.3, state_sd=0.1)
            ci = ST.stratified_cluster_bootstrap(values, scenes, classes, draws=1000, seed=t)
            self.assertEqual(ci.cluster_count, 32)
            covered += ci.lo <= truth <= ci.hi
        coverage = covered / trials
        self.assertGreaterEqual(coverage, 0.93, coverage)
        self.assertLessEqual(coverage, 0.97, coverage)

    def test_general_statistic_matches_fast_path(self):
        """Give the same interval through the generic statistic loop and the vectorised class-mean path."""
        rng = np.random.default_rng(3)
        values, scenes, classes, _ = clustered_values(rng, mean=0.0, scene_sd=0.3, state_sd=0.1)
        fast = ST.stratified_cluster_bootstrap(values, scenes, classes, draws=500)
        slow = ST.stratified_cluster_bootstrap(values, scenes, classes, statistic=generic_class_mean, draws=500)
        self.assertAlmostEqual(fast.lo, slow.lo, places=9)
        self.assertAlmostEqual(fast.hi, slow.hi, places=9)
        self.assertEqual(fast.draws, 500)
        self.assertEqual(fast.method, "bca")

    def test_cluster_effect_widens_interval(self):
        """Widen the interval when the scene effect grows at the same state noise: the scene is the unit."""
        rng = np.random.default_rng(11)
        tight = clustered_values(rng, mean=0.0, scene_sd=0.0, state_sd=0.1)
        wide = clustered_values(rng, mean=0.0, scene_sd=0.5, state_sd=0.1)
        ci_tight = ST.stratified_cluster_bootstrap(*tight[:3], draws=1000)
        ci_wide = ST.stratified_cluster_bootstrap(*wide[:3], draws=1000)
        self.assertLess(ci_tight.hi - ci_tight.lo, 0.5 * (ci_wide.hi - ci_wide.lo))

    def test_rescale_draws_fewer_scenes(self):
        """Give a wider interval with the `n - 1` scene draw than with the plain `n` draw, and the same cluster count."""
        rng = np.random.default_rng(13)
        widths = {True: 0.0, False: 0.0}
        for _ in range(40):
            values, scenes, classes, _ = clustered_values(rng, mean=0.0, scene_sd=0.3, state_sd=0.1)
            for rescale in widths:
                ci = ST.stratified_cluster_bootstrap(values, scenes, classes, draws=500, rescale=rescale)
                self.assertEqual(ci.cluster_count, 32)
                widths[rescale] += ci.hi - ci.lo
        default = ST.stratified_cluster_bootstrap(values, scenes, classes, draws=500)
        rescaled = ST.stratified_cluster_bootstrap(values, scenes, classes, draws=500, rescale=True)
        self.assertEqual((default.lo, default.hi), (rescaled.lo, rescaled.hi))
        # The expected width ratio is about sqrt(n / (n - 1)) per class: between 1.04 and 1.07.
        ratio = widths[True] / widths[False]
        self.assertGreater(ratio, 1.01, ratio)
        self.assertLess(ratio, 1.15, ratio)

    def test_same_seed_same_interval(self):
        """Reproduce the interval under the same seed and change it under another."""
        rng = np.random.default_rng(5)
        values, scenes, classes, _ = clustered_values(rng, mean=0.0, scene_sd=0.3, state_sd=0.1)
        a = ST.stratified_cluster_bootstrap(values, scenes, classes, draws=300)
        b = ST.stratified_cluster_bootstrap(values, scenes, classes, draws=300)
        c = ST.stratified_cluster_bootstrap(values, scenes, classes, draws=300, seed=1)
        self.assertEqual((a.lo, a.hi), (b.lo, b.hi))
        self.assertNotEqual((a.lo, a.hi), (c.lo, c.hi))

    def test_degenerate_inputs(self):
        """Return a NaN interval without values and a point interval with one scene."""
        empty = ST.stratified_cluster_bootstrap([], [], [])
        self.assertEqual(empty.cluster_count, 0)
        self.assertTrue(math.isnan(empty.lo))
        single = ST.stratified_cluster_bootstrap([1.0, 3.0], [4, 4], ["8k", "8k"], draws=50)
        self.assertEqual(single.cluster_count, 1)
        self.assertEqual((single.lo, single.hi), (2.0, 2.0))
        with self.assertRaises(ValueError):
            ST.stratified_cluster_bootstrap([1.0, 2.0], [0, 0], ["8k", "32k"])

    def test_bca_interval(self):
        """Reduce to the percentile interval on symmetric unbiased draws and to a point on constant draws."""
        rng = np.random.default_rng(1)
        draws = rng.normal(0.0, 1.0, size=200_000)
        jack = rng.normal(0.0, 0.05, size=32)
        lo, hi = ST.bca_interval(0.0, draws, jack)
        self.assertAlmostEqual(lo, -1.96, delta=0.05)
        self.assertAlmostEqual(hi, 1.96, delta=0.05)
        self.assertEqual(ST.bca_interval(2.0, [2.0, 2.0, 2.0], [2.0, 2.0]), (2.0, 2.0))
        self.assertTrue(all(math.isnan(v) for v in ST.bca_interval(1.0, [float("nan")], [1.0])))
        # Biased draws: the interval shifts toward the estimate.
        shifted = draws + 0.5
        lo_b, hi_b = ST.bca_interval(0.0, shifted, jack)
        self.assertLess(lo_b, lo + 0.5)
        self.assertLess(hi_b, hi + 0.5)

    def test_headline_interval_skips_excluded(self):
        """Count only the scenes of the non-excluded states in the headline CI."""
        rng = np.random.default_rng(2)
        states = scene_states(rng, "a", mean=-1.0)
        for s in states:
            if s.scene_index == 0:
                s.excluded = True
        ci = ST.headline_interval(states, draws=200)
        self.assertEqual(ci.cluster_count, 31)


class TestPaired(unittest.TestCase):
    def test_sign_test_textbook(self):
        """Give the exact two-sided binomial p-values and drop zeros."""
        self.assertAlmostEqual(ST.sign_test([-1.0] * 5), 2.0 / 32.0)
        self.assertAlmostEqual(ST.sign_test([-1.0] * 8 + [1.0] * 2), 2.0 * (1 + 10 + 45) / 1024.0)
        self.assertAlmostEqual(ST.sign_test([-1.0, 1.0, 0.0, float("nan")]), 1.0)
        self.assertEqual(ST.sign_test([]), 1.0)
        self.assertEqual(ST.sign_test([0.0, 0.0]), 1.0)

    def test_win_rate(self):
        """Count the share of per-scene differences below zero."""
        self.assertAlmostEqual(ST.win_rate([-1.0, -0.5, 0.2, 0.0]), 0.5)
        self.assertTrue(math.isnan(ST.win_rate([])))

    def test_holm_textbook(self):
        """Adjust p = (0.01, 0.04, 0.03, 0.20) to (0.04, 0.09, 0.09, 0.20) and mark only the first significant."""
        ci = S.Interval(lo=-1.0, hi=-0.5, cluster_count=32)
        comparisons = [
            S.PairedComparison("L", f"c{i}", "S", -0.7, ci, 0.8, p, 32, True, False, False)
            for i, p in enumerate([0.01, 0.04, 0.03, 0.20])
        ]
        corrected = ST.holm(comparisons)
        self.assertEqual([round(c.p_holm, 6) for c in corrected], [0.04, 0.09, 0.09, 0.20])
        self.assertEqual([c.significant_raw for c in corrected], [True, True, True, False])
        self.assertEqual([c.significant_holm for c in corrected], [True, False, False, False])
        self.assertTrue(all(c.p_holm is None for c in comparisons), "holm must not change its inputs")
        self.assertEqual(ST.holm([]), [])

    def test_paired_difference_and_tie_rule(self):
        """Measure a shift of 0.03 digits with a CI away from zero and tie it only when `R` exceeds the shift."""
        rng = np.random.default_rng(9)
        a = scene_states(rng, "a", mean=-1.0, scene_sd=0.3, state_sd=0.01)
        b = [
            state(s.index, s.scene_index, s.size_class, s.rho[8] * 10.0**0.03, driver=s.driver, regime=s.regime)
            for s in a
        ]
        cmp = ST.paired_difference(a, b, metric="S", label_a="a", label_b="b", draws=500)
        self.assertEqual((cmp.a, cmp.b, cmp.metric), ("a", "b", "S"))
        self.assertAlmostEqual(cmp.D, -0.03, places=9)
        self.assertLess(cmp.ci.hi, 0.0)
        self.assertEqual(cmp.ci.cluster_count, 32)
        self.assertEqual(cmp.scene_count, 32)
        self.assertEqual(cmp.win_rate, 1.0)
        self.assertLess(cmp.sign_p, 1e-6)
        self.assertTrue(cmp.significant_raw)
        self.assertFalse(cmp.significant_holm)
        self.assertIsNone(cmp.p_holm)
        self.assertFalse(cmp.tied)
        tied = ST.paired_difference(a, b, metric="S", R=0.05, draws=500)
        self.assertTrue(tied.tied)
        self.assertFalse(ST.paired_difference(a, b, metric="S", R=0.01, draws=500).tied)
        same = ST.paired_difference(a, a, metric="S", draws=200)
        self.assertEqual(same.D, 0.0)
        self.assertTrue(same.tied)
        self.assertEqual(same.sign_p, 1.0)

    def test_paired_metrics_filter_states(self):
        """Match states by index, drop excluded and wall-crossing states per metric, and difference the flags."""
        a = [
            state(0, 0, "8k", 0.1, failed=True),
            state(1, 0, "8k", 0.1, wall_crossing=True, rho_body=[0.1]),
            state(2, 1, "32k", 0.1, excluded=True),
            state(3, 2, "128k", 0.1, rho_body=[0.01]),
        ]
        b = [
            state(0, 0, "8k", 0.01),
            state(1, 0, "8k", 0.01, rho_body=[0.01]),
            state(3, 2, "128k", 0.1, rho_body=[0.1]),
            state(9, 3, "128k", 0.1),
        ]
        s_e = ST.paired_difference(a, b, metric="S_E", draws=50)
        self.assertEqual(s_e.scene_count, 2)  # state 1 leaves S_E, state 2 is excluded, state 9 is unmatched
        self.assertAlmostEqual(s_e.D, 0.5)  # 8k: 1.0 from state 0, 128k: 0.0
        body = ST.paired_difference(a, b, metric="body", draws=50)
        self.assertAlmostEqual(body.D, 0.0)  # 8k: +1, 128k: -1
        failure = ST.paired_difference(a, b, metric="failure", draws=50)
        self.assertAlmostEqual(failure.D, 0.25)  # 8k: mean(1, 0) = 0.5, 128k: 0
        with self.assertRaises(ValueError):
            ST.paired_difference(a, b, metric="speed")


class TestRanking(unittest.TestCase):
    def test_repeatability(self):
        """Take the maximum pairwise difference of `S` over the repeats and 0 for fewer than two values."""
        self.assertAlmostEqual(ST.repeatability([-1.00, -1.02, -0.99]), 0.03)
        self.assertEqual(ST.repeatability([-1.0]), 0.0)
        self.assertEqual(ST.repeatability([]), 0.0)
        self.assertEqual(ST.repeatability([-1.0, float("nan")]), 0.0)

    def test_minimum_detectable_difference(self):
        """Return the half width of the interval."""
        self.assertAlmostEqual(ST.minimum_detectable_difference(S.Interval(lo=-0.3, hi=0.1, cluster_count=32)), 0.2)

    def test_eligible(self):
        """Require every rollout scene to survive below the penetration limit and a finite beam tier."""
        info = S.CheckpointInfo(label="c", path="c.pt", sha256="00")

        def scene(i, survived=True, penetration=0.5):
            return S.TierBSceneResult(
                scene_index=i,
                size_class="8k",
                regime="training",
                steps=300,
                survived=survived,
                penetration_max_r=penetration,
            )

        def result(scenes, beam=None):
            rollout = S.TierBResult(steps=300, queries_per_step=8, translation="learned", scenes=scenes)
            return S.CheckpointResult(checkpoint=info, passes={}, rollout=rollout, beam=beam)

        self.assertFalse(ST.eligible(S.CheckpointResult(checkpoint=info, passes={}), 3.0))
        self.assertFalse(ST.eligible(result([]), 3.0))
        self.assertTrue(ST.eligible(result([scene(0), scene(1)]), 3.0))
        self.assertFalse(ST.eligible(result([scene(0), scene(1, survived=False)]), 3.0))
        self.assertFalse(ST.eligible(result([scene(0, penetration=3.0)]), 3.0))
        self.assertFalse(ST.eligible(result([scene(0, penetration=float("nan"))]), 3.0))
        self.assertTrue(ST.eligible(result([scene(0)], beam={"scenarios": [{"rms": 1e-3, "failure": None}]}), 3.0))
        self.assertFalse(ST.eligible(result([scene(0)], beam={"scenarios": [{"rms": float("nan")}]}), 3.0))
        self.assertFalse(ST.eligible(result([scene(0)], beam={"scenarios": [{"failure": "non-finite"}]}), 3.0))
        # a beam tool that ran and was skipped (crashed) is not a finite beam tier
        self.assertFalse(ST.eligible(result([scene(0)], beam={"skipped": "RuntimeError: x", "runs": []}), 3.0))
        self.assertTrue(ST.eligible(result([scene(0)], beam={"skipped": None, "runs": [{"failure": None}]}), 3.0))
        # the threshold is the run config's, not a constant
        self.assertFalse(ST.eligible(result([scene(0, penetration=0.5)]), 0.4))

    def test_group_summary(self):
        """Share the aggregation between the headline and the page: `group_summary` equals `summarize_pass` on
        `S`, `S_E` and the counts, and leaves excluded states out."""
        states = [
            state(0, 0, "8k", 0.1),
            state(1, 0, "8k", 0.2, wall_crossing=True),
            state(2, 1, "32k", 0.3, failed=True),
            state(3, 2, "128k", 0.4, excluded=True),
        ]
        S, S_E, failed, wall = ST.group_summary(states)
        summary = ST.summarize_pass(states, "A1")
        self.assertEqual((S, S_E, failed, wall), (summary.S, summary.S_E, summary.failed_count, 1))
        self.assertAlmostEqual(S, (0.5 * (math.log10(0.1) + math.log10(0.2)) + math.log10(0.3)) / 2, places=12)
        self.assertAlmostEqual(S_E, (math.log10(0.1) + math.log10(0.3)) / 2, places=12)
        self.assertEqual(failed, 1)

    def test_rank_checkpoints(self):
        """Rank eligible checkpoints first, then ascending `S`, with NaN `S` last."""

        def summary(s):
            return S.CheckpointSummary(
                pass_name="A1",
                S=s,
                G=10.0**s if math.isfinite(s) else float("nan"),
                digits_above_floor=0.0,
                S_E=s,
                wall_crossing_count=0,
                failed_count=0,
                excluded_count=0,
                failure_count=0,
                class_means={},
                regime_means={},
                body_median=None,
                body_class_medians={},
                regression_fraction=0.0,
                state_count=1,
                scene_count=1,
            )

        summaries = {"a": summary(-1.5), "b": summary(-2.0), "c": summary(-1.0), "d": summary(float("nan"))}
        eligibility = {"a": True, "b": False, "c": True, "d": True}
        self.assertEqual(ST.rank_checkpoints(summaries, eligibility), ["a", "c", "d", "b"])


class TestCompare(unittest.TestCase):
    def test_compare_checkpoints_end_to_end(self):
        """Build the benchmark result of three checkpoints: summaries with CIs, the paired matrix with Holm marks
        against the leader, eligibility, the ranking, `R` and the minimum detectable difference; round-trip it."""
        rng = np.random.default_rng(21)
        base = scene_states(rng, "a", mean=-1.0, scene_sd=0.3, state_sd=0.02)
        drivers = [S.CheckpointInfo(label="d0", path="d0.pt", sha256="aa"), S.CheckpointInfo("d1", "d1.pt", "bb")]
        manifest = S.Manifest(
            drivers=drivers,
            states=[
                S.StateRecordMeta(
                    index=s.index,
                    scene_index=s.scene_index,
                    step=0,
                    driver=s.driver,
                    size_class=s.size_class,
                    regime=s.regime,
                    file=f"state_{s.index:04d}.pt",
                    rho_floor=1e-6,
                    excluded=(s.scene_index == 5),
                    exclusion_reason="multi_minimum" if s.scene_index == 5 else None,
                )
                for s in base
            ],
        )

        def checkpoint(label, shift, sha, survived=True):
            states = [
                state(
                    s.index,
                    s.scene_index,
                    s.size_class,
                    s.rho[8] * 10.0**shift,
                    driver=s.driver,
                    regime=s.regime,
                    rho_body=[s.rho[8] * 10.0**shift],
                )
                for s in base
            ]
            passes = {
                "A1": S.TierAPassResult("A1", S.PASSES["A1"], "learned", states),
                "A2": S.TierAPassResult("A2", S.PASSES["A2"], "learned", [state(**vars_of(s)) for s in states]),
            }
            rollout = S.TierBResult(
                steps=300,
                queries_per_step=8,
                translation="learned",
                scenes=[
                    S.TierBSceneResult(i, "8k", "training", 300, survived, penetration_max_r=0.5) for i in range(3)
                ],
            )
            info = S.CheckpointInfo(label=label, path=f"{label}.pt", sha256=sha)
            return S.CheckpointResult(checkpoint=info, passes=passes, rollout=rollout)

        def vars_of(s):
            return {
                "index": s.index,
                "scene": s.scene_index,
                "size_class": s.size_class,
                "rho_8": s.rho[8],
                "driver": s.driver,
                "regime": s.regime,
            }

        results = {
            "d0": checkpoint("d0", 0.0, "aa"),
            "better": checkpoint("better", -0.2, "cc"),
            "best_but_blown": checkpoint("best_but_blown", -0.5, "dd", survived=False),
        }
        bench = ST.compare_checkpoints(
            results, manifest, R_values=[-1.0, -1.004, -0.998], reset_penetration_r=3.0, draws=300, seed=3
        )

        self.assertAlmostEqual(bench.R, 0.006)
        self.assertEqual(bench.ranking, ["better", "d0", "best_but_blown"])
        self.assertEqual(bench.eligibility, {"d0": True, "better": True, "best_but_blown": False})
        self.assertEqual(bench.bootstrap, {"draws": 300, "seed": 3, "alpha": 0.05, "rescale": True})
        self.assertEqual(len(bench.paired), 3 * len(ST.PAIRED_METRICS))
        lead = next(c for c in bench.paired if c.a == "better" and c.b == "d0" and c.metric == "S")
        self.assertAlmostEqual(lead.D, -0.2, places=9)
        self.assertFalse(lead.tied)
        self.assertIsNotNone(lead.p_holm)
        self.assertTrue(lead.significant_holm)
        self.assertAlmostEqual(bench.minimum_detectable_difference, 0.5 * (lead.ci.hi - lead.ci.lo))
        non_leader = [c for c in bench.paired if c.a != "better"]
        self.assertTrue(non_leader and all(c.p_holm is None for c in non_leader))
        same = next(c for c in bench.paired if c.metric == "failure" and c.a == "better" and c.b == "d0")
        self.assertEqual(same.D, 0.0)
        self.assertTrue(same.tied)

        d0 = results["d0"]
        self.assertTrue(d0.eligible)
        for pass_result in d0.passes.values():
            summary = pass_result.summary
            self.assertIsNotNone(summary)
            self.assertEqual(summary.S_ci.cluster_count, 31)  # scene 5 is excluded by the manifest
            self.assertEqual(summary.excluded_count, 3)
            self.assertEqual(summary.state_count, len(base) - 3)
            self.assertTrue(math.isfinite(summary.digits_above_floor))
            self.assertIsNotNone(summary.S_own_driver)
            self.assertIsNotNone(summary.S_other_driver)
            # the design's check: the two headlines agree within R, or the flag says they do not
            self.assertEqual(summary.driver_split_ok, abs(summary.S_other_driver - summary.S) <= bench.R)
        own = [s for s in d0.passes["A1"].states if s.on_own_trajectory]
        self.assertTrue(own and all(s.scene_index % 2 == 0 for s in own))
        # The "better" checkpoint shares no sha with a driver: every state is on another trajectory.
        self.assertFalse(any(s.on_own_trajectory for s in results["better"].passes["A1"].states))
        self.assertIsNone(results["better"].passes["A1"].summary.S_own_driver)

        text = bench.to_json()
        back = S.BenchmarkResult.from_json(text)
        self.assertEqual(back.ranking, bench.ranking)
        self.assertEqual(len(back.paired), len(bench.paired))
        self.assertAlmostEqual(back.checkpoints["d0"].passes["A1"].summary.S, d0.passes["A1"].summary.S)
        # the run config's threshold decides eligibility: below the scenes' penetration 0.5 nobody is eligible
        # (last: `compare_checkpoints` writes `eligible` into the results)
        strict = ST.compare_checkpoints(results, manifest, reset_penetration_r=0.4, draws=50, seed=3)
        self.assertEqual(set(strict.eligibility.values()), {False})
        with self.assertRaises(TypeError):
            ST.compare_checkpoints(results, manifest, draws=50)  # the threshold is required

    def test_compare_single_checkpoint(self):
        """Produce no paired rows and no MDD for one checkpoint, with `R` None without repeats."""
        rng = np.random.default_rng(4)
        states = scene_states(rng, "a", mean=-1.0)
        info = S.CheckpointInfo(label="only", path="only.pt", sha256="ee")
        passes = {"A1": S.TierAPassResult("A1", S.PASSES["A1"], "learned", states)}
        bench = ST.compare_checkpoints(
            {"only": S.CheckpointResult(info, passes)}, S.Manifest(), reset_penetration_r=3.0, draws=100
        )
        self.assertEqual(bench.ranking, ["only"])
        self.assertEqual(bench.paired, [])
        self.assertIsNone(bench.R)
        self.assertIsNone(bench.minimum_detectable_difference)
        self.assertEqual(bench.eligibility, {"only": False})
        self.assertIsNone(bench.checkpoints["only"].passes["A1"].summary.driver_split_ok)  # no R


if __name__ == "__main__":
    unittest.main()
