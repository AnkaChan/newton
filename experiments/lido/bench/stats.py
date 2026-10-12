# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Aggregation and statistics of the benchmark (design section 2 aggregation rules and section 7).

Aggregation (section 2). Per state `v_s = log10 rho_8` after the clip to `[rho_floor, CLIP_MAX]`; a non-finite
candidate maps to `CLIP_MAX` and sets `failed`, and the row stays so the pairs stay aligned. The headline `S` is
the mean of `v_s` per size class, then the mean of the classes (equal weight per class, decision 5). `G = 10^S`.
`S_E` uses `log10 r_8` and leaves out the wall-crossing states, which stay in `S`. The per-body value is the median
of `rho_8^b` over the bodies of a state, then the same aggregation; also per body class. Excluded states (manifest
flag) leave the headline and count in the failure column together with the failed states.

Statistics (section 7). The resampling unit is the scene. The cluster bootstrap is stratified by size class: each
draw resamples the scenes within their class, fixed seed, 10,000 draws, BCa intervals at 95 %. A draw takes one
scene fewer than the class holds (11, 11 and 7 instead of 12, 12 and 8): resampling all `n` clusters with
replacement understates the variance of a mean by `(n - 1) / n`, and with 8 scenes in the 128k class the measured
coverage of the nominal 95 % interval was 92 to 93 % against 93 to 95 % with `n - 1` (Rao, Wu and Yue 1992; the
coverage test of section 7 asks for 93 to 97 %). `rescale=False` restores the plain `n` draw. Paired
comparison: `Delta_s = v_s^A - v_s^B` on the shared states, mean `D_AB` with the stratified cluster-bootstrap CI;
win rate and sign test on the per-scene mean differences (32 values, not 216). Holm correction over the pairs
against the leader at family alpha 0.05. The repeatability floor `R` is the maximum pairwise difference of `S` over
the repeats of the first checkpoint. Ranking: eligible before ineligible, then ascending `S`, tied with the leader
when the paired CI contains 0 or `|D| < R`. The paired "failure" metric differences the `failed` flags of the
shared states only; excluded states are dropped from every paired metric (`_shared_states`), while the per-checkpoint
`failure_count` of the summary counts failed and excluded states together (decision 5).

The functions here take lists and dicts in and give records out; no torch, NumPy only for the bootstrap draws. Two
of them write into their inputs: `split_by_driver` sets `on_own_trajectory` on the state rows, and
`compare_checkpoints` sets `excluded` on the rows of manifest-excluded states, `summary` on every pass result and
`eligible` on every checkpoint result. Everything else is pure.
"""

from __future__ import annotations

import dataclasses
import math
import statistics
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from .schema import (
    CLIP_MAX,
    HEADLINE_PASS,
    SIZE_CLASSES,
    BenchmarkResult,
    CheckpointResult,
    CheckpointSummary,
    Interval,
    Manifest,
    PairedComparison,
    TierAStateResult,
)

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261008
ALPHA = 0.05
MDD_TARGET_DIGITS = 0.1
"""The ablation effect the set must resolve (design section 7); above it an extension set is built."""
HEADLINE_K = 8
"""The query count of the headline ratios (`rho_8`, `r_8`)."""
RATIO_MIN = 1e-15
"""A clipped ratio at or below zero (a floor of 0) counts as this value, so its `log10` stays finite. The float32
floors of real states are about 1e-7, so the clamp never binds in practice."""
PAIRED_METRICS = ("S", "S_E", "body", "failure")
"""The metrics of the paired matrix (`paired_difference`)."""

_NORMAL = statistics.NormalDist()


# ----------------------------------------------------------------------------------------------- aggregation


def clip_ratio(value: float, floor: float, *, cap: float = CLIP_MAX) -> tuple[float, bool]:
    """Clip a ratio to `[floor, cap]`. Returns `(clipped, failed)`: a non-finite `value` maps to `cap` with
    `failed = True` (design section 2)."""
    if value is None or not math.isfinite(value):
        return float(cap), True
    low = float(floor) if (floor is not None and math.isfinite(floor)) else 0.0
    low = min(low, float(cap))
    return min(max(float(value), low), float(cap)), False


def state_score(rho_8: float) -> float:
    """`v_s = log10 rho_8` of a clipped ratio."""
    return math.log10(max(float(rho_8), RATIO_MIN))


def class_mean(values: Sequence[float], classes: Sequence[str]) -> float:
    """Mean of `values` per size class, then the mean of the classes that have values (equal weight per class).
    NaN when no value is finite."""
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for v, c in zip(values, classes, strict=True):
        if v is None or not math.isfinite(v):
            continue
        sums[c] = sums.get(c, 0.0) + float(v)
        counts[c] = counts.get(c, 0) + 1
    if not counts:
        return float("nan")
    return sum(sums[c] / counts[c] for c in counts) / len(counts)


def _headline_K(state: TierAStateResult) -> int:
    """The K of the headline ratios: 8, or the largest measured K when 8 is missing."""
    keys = list(state.rho) or list(state.r)
    if not keys:
        return HEADLINE_K
    return HEADLINE_K if HEADLINE_K in keys else max(keys)


def _ratio(table: Mapping[int, float], K: int) -> float:
    """`table[K]` clipped to `[0, CLIP_MAX]`; a missing or non-finite entry counts as `CLIP_MAX`."""
    return clip_ratio(table.get(K, float("nan")), 0.0)[0]


def _body_median(state: TierAStateResult, body_class: str | None = None) -> float | None:
    """Median of the finite per-body ratios of a state (of one body class when given); None without bodies."""
    values = []
    for i, v in enumerate(state.rho_body):
        if v is None:
            continue
        if body_class is not None and (i >= len(state.body_class) or state.body_class[i] != body_class):
            continue
        values.append(clip_ratio(v, 0.0)[0])
    return float(np.median(values)) if values else None


def _metric_value(state: TierAStateResult, metric: str) -> float | None:
    """The per-state value of a paired metric; None when the state does not take part in that metric."""
    K = _headline_K(state)
    if metric == "S":
        return state_score(_ratio(state.rho, K))
    if metric == "S_E":
        return None if (state.wall_crossing or not state.r) else state_score(_ratio(state.r, K))  # no r: reference-free
    if metric == "body":
        median = _body_median(state)
        return None if median is None else state_score(median)
    if metric == "failure":
        return 1.0 if state.failed else 0.0
    raise ValueError(f"stats: unknown metric {metric!r}; expected one of {PAIRED_METRICS}")


def _headline_states(states: Sequence[TierAStateResult]) -> list[TierAStateResult]:
    return [s for s in states if not s.excluded]


def _aggregate(states: Sequence[TierAStateResult], metric: str) -> float:
    """`class_mean` of a paired metric over the states that take part in it."""
    rows = [(v, s.size_class) for s in states if (v := _metric_value(s, metric)) is not None]
    return class_mean([v for v, _ in rows], [c for _, c in rows])


def group_summary(states: Sequence[TierAStateResult]) -> tuple[float, float, int, int]:
    """`(S, S_E, failed_count, wall_crossing_count)` of a group of states (excluded states left out): the one
    aggregation the headline (`summarize_pass`) and the page's tier A table share, so the two cannot drift
    apart."""
    headline = _headline_states(states)
    return (
        _aggregate(headline, "S"),
        _aggregate(headline, "S_E"),
        sum(1 for s in headline if s.failed),
        sum(1 for s in headline if s.wall_crossing),
    )


def _at_headline(values: Mapping[int, float]) -> float:
    """`values[HEADLINE_K]`, or the value at the largest query count below it (small test sets), else NaN."""
    keys = [int(k) for k in values if int(k) > 0 and int(k) <= HEADLINE_K]
    return float(values[max(keys)]) if keys else float("nan")


def summarize_pass(
    states: Sequence[TierAStateResult], pass_name: str, *, floors: Mapping[int, float] | None = None
) -> CheckpointSummary:
    """The `CheckpointSummary` of one pass: `S`, `G`, digits above the floor, `S_E` without wall crossings, the
    failed, excluded and wall-crossing counts, the failure column, per class and per regime means, the per-body
    median and the per-body-class medians, the regression fraction. Excluded states leave every mean. `S_ci` is
    left None here (`headline_interval` fills it).

    Args:
        states: the per-state rows of the pass.
        pass_name: the pass label ("A1", "A2").
        floors: `rho_floor` per state index (from the manifest); without it `digits_above_floor` is NaN.
    """
    headline = _headline_states(states)
    v = [_metric_value(s, "S") for s in headline]
    classes = [s.size_class for s in headline]
    S, S_E, failed_count, wall_count = group_summary(states)

    if floors is None or not any(f for f in floors.values()):  # reference-free sets have no rho floor
        digits = float("nan")
    else:
        above = [
            vs - state_score(clip_ratio(floors.get(s.index, 0.0), 0.0)[0]) for vs, s in zip(v, headline, strict=True)
        ]
        digits = class_mean(above, classes)

    class_means = {}
    for c in SIZE_CLASSES + tuple(sorted(set(classes) - set(SIZE_CLASSES))):
        rows = [vs for vs, sc in zip(v, classes, strict=True) if sc == c]
        if rows:
            class_means[c] = class_mean(rows, [c] * len(rows))
    regime_means = {}
    for regime in sorted({s.regime for s in headline}):
        regime_means[regime] = _aggregate([s for s in headline if s.regime == regime], "S")

    body_values = [(m, s.size_class) for s in headline if (m := _metric_value(s, "body")) is not None]
    body_median = class_mean([m for m, _ in body_values], [c for _, c in body_values]) if body_values else None
    body_class_medians = {}
    for body_class in sorted({c for s in headline for c in s.body_class}):
        rows = []
        for s in headline:
            median = _body_median(s, body_class)
            if median is not None:
                rows.append((state_score(median), s.size_class))
        if rows:
            body_class_medians[body_class] = class_mean([m for m, _ in rows], [c for _, c in rows])

    # reference-free measures (2026-10-12): the absolute residual after 8 queries (N) and the energy removed
    res8 = [(_at_headline(s.residual_n), s.size_class) for s in headline if math.isfinite(_at_headline(s.residual_n))]
    ec8 = [
        (_at_headline(s.energy_change), s.size_class) for s in headline if math.isfinite(_at_headline(s.energy_change))
    ]
    residual_n_8 = class_mean([v for v, _ in res8], [c for _, c in res8]) if res8 else None
    energy_change_8 = class_mean([v for v, _ in ec8], [c for _, c in ec8]) if ec8 else None

    excluded_count = len(states) - len(headline)
    return CheckpointSummary(
        pass_name=pass_name,
        S=S,
        G=10.0**S if math.isfinite(S) else float("nan"),
        digits_above_floor=digits,
        S_E=S_E,
        wall_crossing_count=wall_count,
        failed_count=failed_count,
        excluded_count=excluded_count,
        failure_count=failed_count + excluded_count,
        class_means=class_means,
        regime_means=regime_means,
        body_median=body_median,
        body_class_medians=body_class_medians,
        regression_fraction=(sum(1 for s in headline if s.regression) / len(headline)) if headline else float("nan"),
        state_count=len(headline),
        scene_count=len({s.scene_index for s in headline}),
        residual_n_8=residual_n_8,
        energy_change_8=energy_change_8,
    )


def scene_means(states: Sequence[TierAStateResult], values: Sequence[float]) -> dict[int, float]:
    """Mean of `values` (aligned with `states`) per scene index: the per-scene unit of the sign test and win rate."""
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for s, v in zip(states, values, strict=True):
        if v is None or not math.isfinite(v):
            continue
        sums[s.scene_index] = sums.get(s.scene_index, 0.0) + float(v)
        counts[s.scene_index] = counts.get(s.scene_index, 0) + 1
    return {k: sums[k] / counts[k] for k in sorted(counts)}


def split_by_driver(
    states: Sequence[TierAStateResult], checkpoint_label: str, manifest: Manifest, *, aliases: Sequence[str] = ()
) -> tuple[list[TierAStateResult], list[TierAStateResult]]:
    """`(own, other)`: the states whose driver is the evaluated checkpoint and the rest; also sets
    `on_own_trajectory` on each state (design section 4).

    Args:
        states: the per-state rows of one pass.
        checkpoint_label: the label of the evaluated checkpoint.
        manifest: the state set; supplies the driver of a state whose row carries none.
        aliases: more labels that name the same checkpoint (for example the manifest driver with the same sha256).
    """
    names = {checkpoint_label, *aliases}
    drivers = {m.index: m.driver for m in manifest.states}
    own, other = [], []
    for s in states:
        driver = s.driver or drivers.get(s.index, "")
        s.on_own_trajectory = driver in names
        (own if s.on_own_trajectory else other).append(s)
    return own, other


# ----------------------------------------------------------------------------------------------- bootstrap


def _clusters(scenes: Sequence[int], classes: Sequence[str]) -> tuple[list[int], dict[int, str], dict[int, list[int]]]:
    """Distinct scenes in a fixed order, the class of each scene and the row indices of each scene."""
    scene_class: dict[int, str] = {}
    rows: dict[int, list[int]] = {}
    for i, (scene, c) in enumerate(zip(scenes, classes, strict=True)):
        key = int(scene)
        if key in scene_class and scene_class[key] != c:
            raise ValueError(f"stats: scene {key} appears in classes {scene_class[key]!r} and {c!r}")
        scene_class[key] = c
        rows.setdefault(key, []).append(i)
    return sorted(scene_class), scene_class, rows


def _class_order(classes: Sequence[str]) -> list[str]:
    """Size classes in `SIZE_CLASSES` order, then any other class label sorted: the draw order of the bootstrap."""
    present = set(classes)
    return [c for c in SIZE_CLASSES if c in present] + sorted(present - set(SIZE_CLASSES))


def stratified_cluster_bootstrap(
    values: Sequence[float],
    scenes: Sequence[int],
    classes: Sequence[str],
    statistic: Callable[[Sequence[float], Sequence[str]], float] = class_mean,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = ALPHA,
    rescale: bool = True,
) -> Interval:
    """BCa interval of `statistic(values, classes)` under the stratified cluster bootstrap: each draw resamples the
    scenes of every size class with replacement within the class and takes every state of a drawn scene. The
    jackknife of the acceleration leaves out one scene at a time. `cluster_count` is the number of distinct scenes.

    Args:
        values: one value per state.
        scenes: the scene index of every state (the cluster).
        classes: the size class of every state (the stratum).
        statistic: the aggregate of a resample; the default `class_mean` runs on a vectorised path.
        draws: bootstrap draws.
        seed: seed of the scene draws.
        alpha: `1 - alpha` is the coverage level.
        rescale: draw `n - 1` scenes from a class of `n` (see the module docstring); False draws `n`.
    """
    values = [float("nan") if v is None else float(v) for v in values]
    scene_list, scene_class, rows = _clusters(scenes, classes)
    n_scenes = len(scene_list)
    if n_scenes == 0:
        return Interval(lo=float("nan"), hi=float("nan"), cluster_count=0, draws=int(draws), alpha=alpha)
    estimate = float(statistic(values, classes))
    if n_scenes == 1 or draws <= 0:
        return Interval(lo=estimate, hi=estimate, cluster_count=n_scenes, draws=int(draws), alpha=alpha)

    # The scene draws: per class a [draws, n_c] matrix of positions into that class's scene list, in a fixed order.
    rng = np.random.default_rng(seed)
    by_class = {c: [s for s in scene_list if scene_class[s] == c] for c in _class_order(classes)}
    picks = {}
    for c, members in by_class.items():
        width = len(members) - 1 if (rescale and len(members) > 1) else len(members)
        picks[c] = rng.integers(0, len(members), size=(int(draws), width))

    if statistic is class_mean:
        draw_values = _class_mean_draws(values, scene_list, scene_class, rows, by_class, picks)
        jackknife = _class_mean_jackknife(values, scene_list, scene_class, rows)
    else:
        draw_values = np.empty(int(draws))
        for d in range(int(draws)):
            idx = [i for c, members in by_class.items() for s in picks[c][d] for i in rows[members[s]]]
            draw_values[d] = statistic([values[i] for i in idx], [classes[i] for i in idx])
        jackknife = []
        for leave in scene_list:
            idx = [i for s in scene_list if s != leave for i in rows[s]]
            jackknife.append(float(statistic([values[i] for i in idx], [classes[i] for i in idx])))
    lo, hi = bca_interval(estimate, draw_values, jackknife, alpha=alpha)
    return Interval(lo=lo, hi=hi, cluster_count=n_scenes, draws=int(draws), alpha=alpha)


def _scene_sums(values, scene_list, rows) -> tuple[np.ndarray, np.ndarray]:
    """Sum and count of the finite values of every scene (aligned with `scene_list`)."""
    arr = np.asarray(values, dtype=np.float64)
    sums = np.zeros(len(scene_list))
    counts = np.zeros(len(scene_list))
    for k, s in enumerate(scene_list):
        v = arr[rows[s]]
        finite = np.isfinite(v)
        sums[k] = v[finite].sum()
        counts[k] = finite.sum()
    return sums, counts


def _mean_of_classes(class_values: list[np.ndarray]) -> np.ndarray:
    """Mean over the classes that have a value (NaN classes dropped), per draw."""
    stack = np.stack(class_values, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(stack, axis=0) if stack.size else np.full(stack.shape[1:], np.nan)


def _class_mean_draws(values, scene_list, scene_class, rows, by_class, picks) -> np.ndarray:
    """`class_mean` of every bootstrap draw from the per-scene sums (the fast path of the default statistic)."""
    sums, counts = _scene_sums(values, scene_list, rows)
    position = {s: k for k, s in enumerate(scene_list)}
    per_class = []
    for c, members in by_class.items():
        pos = np.asarray([position[s] for s in members])
        sel = pos[picks[c]]
        with np.errstate(invalid="ignore", divide="ignore"):
            per_class.append(sums[sel].sum(axis=1) / counts[sel].sum(axis=1))
    return _mean_of_classes(per_class)


def _class_mean_jackknife(values, scene_list, scene_class, rows) -> list[float]:
    """`class_mean` with one scene left out, for every scene."""
    sums, counts = _scene_sums(values, scene_list, rows)
    order = _class_order([scene_class[s] for s in scene_list])
    is_class = {c: np.asarray([scene_class[s] == c for s in scene_list]) for c in order}
    out = []
    for k in range(len(scene_list)):
        keep = np.ones(len(scene_list), dtype=bool)
        keep[k] = False
        per_class = []
        for c in order:
            m = keep & is_class[c]
            n = counts[m].sum()
            per_class.append(np.asarray([sums[m].sum() / n if n > 0 else np.nan]))
        out.append(float(_mean_of_classes(per_class)[0]))
    return out


def bca_interval(
    estimate: float, draws_values: Sequence[float], jackknife_values: Sequence[float], *, alpha: float = ALPHA
) -> tuple[float, float]:
    """The bias-corrected and accelerated percentile interval from the bootstrap draws and the jackknife values."""
    draws = np.asarray(draws_values, dtype=np.float64)
    draws = draws[np.isfinite(draws)]
    if draws.size == 0 or not math.isfinite(estimate):
        return float("nan"), float("nan")
    if draws.size == 1 or float(draws.max() - draws.min()) == 0.0:
        return float(draws.min()), float(draws.max())
    # Bias correction: the normal quantile of the share of draws below the estimate, kept away from 0 and 1.
    n = draws.size
    below = float(np.count_nonzero(draws < estimate))
    p0 = min(max(below / n, 0.5 / n), 1.0 - 0.5 / n)
    z0 = _NORMAL.inv_cdf(p0)
    # Acceleration from the jackknife skew.
    jack = np.asarray(jackknife_values, dtype=np.float64)
    jack = jack[np.isfinite(jack)]
    a = 0.0
    if jack.size > 1:
        centred = jack.mean() - jack
        denominator = 6.0 * float(np.sum(centred**2)) ** 1.5
        a = float(np.sum(centred**3)) / denominator if denominator > 0.0 else 0.0
    z_lo = _NORMAL.inv_cdf(alpha / 2.0)
    z_hi = _NORMAL.inv_cdf(1.0 - alpha / 2.0)

    def adjusted(z: float) -> float:
        w = z0 + z
        return _NORMAL.cdf(z0 + w / (1.0 - a * w)) if a * w < 1.0 else 1.0

    q_lo, q_hi = sorted((adjusted(z_lo), adjusted(z_hi)))
    lo, hi = np.quantile(draws, [q_lo, q_hi])
    return float(lo), float(hi)


def headline_interval(states: Sequence[TierAStateResult], **bootstrap) -> Interval:
    """The CI of `S` over the headline states (not excluded) by the stratified cluster bootstrap."""
    headline = _headline_states(states)
    return stratified_cluster_bootstrap(
        [_metric_value(s, "S") for s in headline],
        [s.scene_index for s in headline],
        [s.size_class for s in headline],
        **bootstrap,
    )


# ----------------------------------------------------------------------------------------------- paired


def _shared_states(
    a: Sequence[TierAStateResult], b: Sequence[TierAStateResult]
) -> list[tuple[TierAStateResult, TierAStateResult]]:
    """The state pairs with the same index in `a` and `b`, in the order of `a`, excluded states left out."""
    by_index = {s.index: s for s in b}
    return [(s, by_index[s.index]) for s in a if s.index in by_index and not (s.excluded or by_index[s.index].excluded)]


def paired_difference(
    a: Sequence[TierAStateResult],
    b: Sequence[TierAStateResult],
    *,
    metric: str = "S",
    R: float | None = None,
    label_a: str = "A",
    label_b: str = "B",
    **bootstrap,
) -> PairedComparison:
    """`D_AB` of `metric` ("S": `log10 rho_8`, "S_E": `log10 r_8` without wall crossings, "body": the per-body
    median, "failure": the failure flags) on the states shared by `a` and `b` (matched by `index`), with the
    stratified cluster-bootstrap CI, the win rate and the sign test on the per-scene means, `tied` from the CI and
    `R`. The Holm fields stay unset (`holm` fills them)."""
    if metric not in PAIRED_METRICS:
        raise ValueError(f"stats: unknown metric {metric!r}; expected one of {PAIRED_METRICS}")
    alpha = float(bootstrap.get("alpha", ALPHA))
    states, deltas = [], []
    for sa, sb in _shared_states(a, b):
        va, vb = _metric_value(sa, metric), _metric_value(sb, metric)
        if va is None or vb is None:
            continue
        states.append(sa)
        deltas.append(va - vb)
    classes = [s.size_class for s in states]
    scenes = [s.scene_index for s in states]
    D = class_mean(deltas, classes)
    ci = stratified_cluster_bootstrap(deltas, scenes, classes, **bootstrap)
    per_scene = list(scene_means(states, deltas).values())
    p = sign_test(per_scene)
    tied = (not math.isfinite(D)) or (ci.lo <= 0.0 <= ci.hi) or (R is not None and abs(D) < R)
    return PairedComparison(
        a=label_a,
        b=label_b,
        metric=metric,
        D=D,
        ci=ci,
        win_rate=win_rate(per_scene),
        sign_p=p,
        scene_count=len(per_scene),
        significant_raw=bool(p <= alpha),
        significant_holm=False,
        tied=bool(tied),
    )


def win_rate(scene_deltas: Sequence[float]) -> float:
    """Share of the per-scene mean differences below zero (the first checkpoint wins the scene)."""
    finite = [d for d in scene_deltas if d is not None and math.isfinite(d)]
    if not finite:
        return float("nan")
    return sum(1 for d in finite if d < 0.0) / len(finite)


def sign_test(scene_deltas: Sequence[float]) -> float:
    """Two-sided exact sign test p-value on the per-scene mean differences; zeros are dropped."""
    signs = [d < 0.0 for d in scene_deltas if d is not None and math.isfinite(d) and d != 0.0]
    n = len(signs)
    if n == 0:
        return 1.0
    k = sum(signs)
    tail = min(k, n - k)
    p = 2.0 * sum(math.comb(n, j) for j in range(tail + 1)) / 2.0**n
    return min(1.0, p)


def holm(comparisons: Sequence[PairedComparison], *, alpha: float = ALPHA) -> list[PairedComparison]:
    """Holm step-down correction over the comparisons against the leader at family level `alpha`; sets `p_holm`,
    `significant_raw` and `significant_holm` on copies of the comparisons."""
    out = [dataclasses.replace(c) for c in comparisons]
    m = len(out)
    if m == 0:
        return out

    def raw_p(c: PairedComparison) -> float:
        return c.sign_p if (c.sign_p is not None and math.isfinite(c.sign_p)) else 1.0

    order = sorted(range(m), key=lambda i: raw_p(out[i]))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * raw_p(out[i])))
        out[i].p_holm = running
        out[i].significant_raw = raw_p(out[i]) <= alpha
        out[i].significant_holm = running <= alpha
    return out


# ----------------------------------------------------------------------------------------------- ranking


def repeatability(S_values: Sequence[float]) -> float:
    """`R`: the maximum pairwise difference of `S` over the repeats (0 for fewer than two values)."""
    finite = [float(v) for v in S_values if v is not None and math.isfinite(v)]
    if len(finite) < 2:
        return 0.0
    return max(finite) - min(finite)


def minimum_detectable_difference(interval: Interval) -> float:
    """Half width of a paired CI: the smallest `|D|` the set resolves."""
    return 0.5 * (interval.hi - interval.lo)


def _finite_tree(value) -> bool:
    """True when every float in a nested dict or list is finite and no "failure" entry is set."""
    if isinstance(value, dict):
        return all(not (k == "failure" and v is not None) and _finite_tree(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(_finite_tree(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def eligible(result: CheckpointResult, reset_penetration_r: float) -> bool:
    """Design section 7 rule (1): every rollout scene survived with penetration below `reset_penetration_r` and the
    beam tier is finite (as `report.selection_better` treats eligibility); True when the beam tier was not run
    (`beam` None or empty), False when the beam tool ran and was skipped (`beam["skipped"]` set: its tier is not
    finite, it is missing).

    A checkpoint without rollout scenes is not eligible, as a trainer validation without samples is not."""
    rollout = result.rollout
    if rollout is None or not rollout.scenes:
        return False
    for scene in rollout.scenes:
        if not scene.survived:
            return False
        if not (math.isfinite(scene.penetration_max_r) and scene.penetration_max_r < reset_penetration_r):
            return False
    if isinstance(result.beam, dict) and result.beam.get("skipped"):
        return False
    return _finite_tree(result.beam)


def rank_checkpoints(summaries: dict[str, CheckpointSummary], eligibility: dict[str, bool]) -> list[str]:
    """Checkpoint labels best first: eligible above ineligible, ascending `S` among them (NaN last). The tie with
    the leader is a mark of the paired comparison (`PairedComparison.tied`), not a change of the order."""

    def key(label: str):
        s = summaries[label].S
        return (not bool(eligibility.get(label, False)), not math.isfinite(s), s if math.isfinite(s) else 0.0, label)

    return sorted(summaries, key=key)


def compare_checkpoints(
    results: dict[str, CheckpointResult],
    manifest: Manifest,
    *,
    R_values: Sequence[float] = (),
    reset_penetration_r: float,
    headline_pass: str = HEADLINE_PASS,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = ALPHA,
    rescale: bool = True,
) -> BenchmarkResult:
    """The whole compare step: per checkpoint the summaries of every pass with the headline CI and the own- and
    other-driver split (with `driver_split_ok = |S_other_driver - S| <= R` when `R` is known); `R` from
    `R_values`; the paired matrix over all pairs on "S", "S_E", "body" and "failure" with Holm marks against the
    leader; eligibility with the run config's `reset_penetration_r` (required: the design's threshold is the
    training guard's, not a constant); the ranking; the minimum detectable difference. Provenance fields (commit,
    device, flags, drift guard) are filled by the caller (`cli`). `rescale` is the `n - 1` draw of the bootstrap
    (module docstring) and is recorded in `bootstrap`."""
    bootstrap = {"draws": int(draws), "seed": int(seed), "alpha": float(alpha), "rescale": bool(rescale)}
    floors = {m.index: m.rho_floor for m in manifest.states}
    excluded = {m.index for m in manifest.states if m.excluded}
    driver_by_sha = {d.sha256: d.label for d in manifest.drivers if d.sha256}
    R = repeatability(R_values) if R_values else None

    summaries: dict[str, CheckpointSummary] = {}
    eligibility: dict[str, bool] = {}
    for label, result in results.items():
        aliases = [driver_by_sha[result.checkpoint.sha256]] if result.checkpoint.sha256 in driver_by_sha else []
        for pass_result in result.passes.values():
            for s in pass_result.states:
                if s.index in excluded:
                    s.excluded = True
            own, other = split_by_driver(pass_result.states, label, manifest, aliases=aliases)
            summary = summarize_pass(pass_result.states, pass_result.pass_name, floors=floors)
            summary.S_ci = headline_interval(pass_result.states, **bootstrap)
            summary.S_own_driver = _aggregate(_headline_states(own), "S") if own else None
            summary.S_other_driver = _aggregate(_headline_states(other), "S") if other else None
            if R is not None and summary.S_other_driver is not None and math.isfinite(summary.S):
                summary.driver_split_ok = bool(abs(summary.S_other_driver - summary.S) <= R)
            pass_result.summary = summary
        result.eligible = eligibility[label] = eligible(result, reset_penetration_r)
        if headline_pass in result.passes:
            summaries[label] = result.passes[headline_pass].summary

    ranking = rank_checkpoints(summaries, eligibility)
    ranking += sorted(label for label in results if label not in summaries)

    paired: list[PairedComparison] = []
    ranked = [label for label in ranking if label in summaries]
    for i, label_a in enumerate(ranked):
        for label_b in ranked[i + 1 :]:
            states_a = results[label_a].passes[headline_pass].states
            states_b = results[label_b].passes[headline_pass].states
            for metric in PAIRED_METRICS:
                paired.append(
                    paired_difference(
                        states_a, states_b, metric=metric, R=R, label_a=label_a, label_b=label_b, **bootstrap
                    )
                )
    if ranked:
        leader = ranked[0]
        corrected: list[PairedComparison] = []
        for metric in PAIRED_METRICS:
            family = [c for c in paired if c.a == leader and c.metric == metric]
            corrected.extend(holm(family, alpha=alpha))
        others = [c for c in paired if c.a != leader]
        paired = corrected + others

    mdd = None
    if len(ranked) >= 2:
        lead = next(c for c in paired if c.a == ranked[0] and c.b == ranked[1] and c.metric == "S")
        mdd = minimum_detectable_difference(lead.ci)

    return BenchmarkResult(
        R=R,
        R_values=[float(v) for v in R_values],
        minimum_detectable_difference=mdd,
        headline_pass=headline_pass,
        ranking=ranking,
        eligibility=eligibility,
        paired=paired,
        checkpoints=dict(results),
        bootstrap=bootstrap,
    )


__all__ = [
    "ALPHA",
    "BOOTSTRAP_DRAWS",
    "BOOTSTRAP_SEED",
    "HEADLINE_K",
    "MDD_TARGET_DIGITS",
    "PAIRED_METRICS",
    "RATIO_MIN",
    "bca_interval",
    "class_mean",
    "clip_ratio",
    "compare_checkpoints",
    "eligible",
    "group_summary",
    "headline_interval",
    "holm",
    "minimum_detectable_difference",
    "paired_difference",
    "rank_checkpoints",
    "repeatability",
    "scene_means",
    "sign_test",
    "split_by_driver",
    "state_score",
    "stratified_cluster_bootstrap",
    "summarize_pass",
    "win_rate",
]
