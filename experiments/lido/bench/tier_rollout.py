# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tier B (design section 5): the 32 scenes rolled from placement for 300 steps of 8 queries, eager, own translation.

Per step `validation.scene_metrics` (residual, penetration, inverted cells, edge ratios, rest bias); survival under
`reset_penetration_r` and `blowup_energy_factor` (and a non-finite energy), checked on the metrics at the end of
every step (`survival`); `validation.momentum_drift_check` on one 8k scene. The step-start medians of residual,
penetration and pair count are kept per scene for the set-version check of design section 4. One process per
device, each with its share of the size classes (`schedule_processes`, `run_tier_b_parallel`); `--quick` runs the 8k
class only. `physics.DETERMINISTIC` is set for the rollouts, as in the harvest, and restored. Nothing here changes
the method.
"""

from __future__ import annotations

import gc
import math
import statistics
import time
from pathlib import Path

import torch

from .. import physics
from . import scene_sets
from .scene_sets import QUERIES_PER_STEP
from .schema import SIZE_CLASSES, ReferenceSettings, TierBResult, TierBSceneResult

ROLLOUT_STEPS = 300
"""Default horizon (decision 5 of 2026-10-08)."""
MOMENTUM_SCENE_CLASS = "8k"
"""The momentum drift check runs on the first training-regime scene of this class."""
MOMENTUM_STEPS = 20
"""Steps of the momentum drift check (the trainer's full-horizon validation uses its `H`)."""
CLASS_MINUTES = {"8k": 16, "32k": 16, "128k": 23}
"""Measured query minutes per size class of a 300-step rollout (design section 5), for `schedule_processes`."""


def survival(metrics: dict, cfg, settings=None) -> tuple[bool, str | None]:
    """`(survived, failure_kind)` of one step's `scene_metrics`: "nonfinite" when not finite, "blowup_energy" when
    the energy exceeds `blowup_energy_factor` x the scene's floor, "penetration" when `penetration_r` exceeds
    `reset_penetration_r` (0 = off), "magnification" when a body's largest edge-length ratio exceeds
    `settings.rollout_max_edge_ratio`, "residual" when the step-end residual exceeds `settings.rollout_max_residual_n`
    (Anka's failure criteria, 2026-10-12; `settings` None takes the defaults); else `(True, None)`.

    The energy test reads `metrics["energy_floor_ratio"]`, the largest `E / floor` over the bodies in normalised
    units (`rollout_scene` adds it next to `scene_metrics`); without the key the test is skipped.
    """
    energy = metrics.get("energy_joule", 0.0)
    if not metrics.get("finite", True) or energy is None or not math.isfinite(float(energy)):
        return False, "nonfinite"
    ratio = metrics.get("energy_floor_ratio")
    if ratio is not None and (not math.isfinite(float(ratio)) or float(ratio) > float(cfg.blowup_energy_factor)):
        return False, "nonfinite" if not math.isfinite(float(ratio)) else "blowup_energy"
    guards = settings or ReferenceSettings()
    limit = float(getattr(cfg, "reset_penetration_r", 0.0))
    penetration = float(metrics.get("penetration_r", 0.0))
    if bool(getattr(guards, "rollout_fail_on_penetration", False)) and limit > 0.0 and not penetration <= limit:
        return False, "penetration"
    edge = metrics.get("edge_ratio_max")
    worst_edge = (
        _worst(edge) if isinstance(edge, (list, tuple)) else (float(edge) if edge is not None else float("nan"))
    )
    if math.isfinite(worst_edge) and worst_edge > float(guards.rollout_max_edge_ratio):
        return False, "magnification"
    residual = metrics.get("residual_n")
    if residual is not None and (
        not math.isfinite(float(residual)) or float(residual) > float(guards.rollout_max_residual_n)
    ):
        return False, "residual"
    return True, None


def _step_metrics(batch) -> dict:
    """`validation.scene_metrics` plus `energy_floor_ratio` (the training guard's energy test, normalised units)."""
    from ..validation import scene_metrics

    metrics = scene_metrics(batch)
    ratio = batch.E.detach().to(torch.float64) / batch.material.floor.to(torch.float64).clamp_min(1e-300)
    metrics["energy_floor_ratio"] = float(ratio.max()) if ratio.numel() else 0.0
    return metrics


def _median(values: list[float]) -> float:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return statistics.median(finite) if finite else float("nan")


def _worst(values) -> float:
    """Largest finite entry of a per-body list (NaN when empty)."""
    finite = [float(v) for v in (values or []) if v is not None and math.isfinite(float(v))]
    return max(finite) if finite else float("nan")


def rollout_scene(
    step,
    batch,
    cfg,
    *,
    scene_index: int,
    steps: int = ROLLOUT_STEPS,
    queries_per_step: int = QUERIES_PER_STEP,
    settings=None,
) -> TierBSceneResult:
    """Roll one scene batch: `step.prepare`, then per step `queries_per_step` eager queries and `step.advance` with
    the prescribed pins (`batch.advance_prescribed`), `scene_metrics` per step, the guards of `survival`; stops at
    the first failure. Per step the energy removed by the queries as a fraction of the step-start energy is kept
    (`energy_change_median`). Releases nothing (the caller owns the batch)."""
    spec = scene_sets.scene_spec(int(scene_index))
    t0 = time.perf_counter()
    residuals: list[float] = []
    energy_changes: list[float] = []
    penetrations: list[float] = []
    pen_end: list[float] = []  # step-end penetration, the network's own output state
    pair_counts: list[float] = []
    pen_max = 0.0
    survived, failure_kind, failure_step, completed = True, None, None, 0
    metrics: dict = {}
    with torch.no_grad():
        step.prepare(batch, batch.active, None)
        for s in range(int(steps)):
            start = _step_metrics(batch)
            residuals.append(start["residual_n"])
            penetrations.append(start["penetration_r"])
            pair_counts.append(float(start["contact_pairs"].get("total", 0)))
            pen_max = max(pen_max, float(start["penetration_r"]))
            for _ in range(int(queries_per_step)):
                step.commit(batch, step.query(batch))
            metrics = _step_metrics(batch)
            pen_end.append(float(metrics["penetration_r"]))
            if math.isfinite(float(metrics["penetration_r"])):
                pen_max = max(pen_max, float(metrics["penetration_r"]))
            else:
                pen_max = float("nan")
            E_start, E_end = float(start["energy_joule"]), float(metrics["energy_joule"])
            if E_start != 0.0 and math.isfinite(E_start) and math.isfinite(E_end):
                energy_changes.append((E_start - E_end) / abs(E_start))
            survived, failure_kind = survival(metrics, cfg, settings)
            if not survived:
                failure_step = s
                break
            completed = s + 1
            if s + 1 < int(steps):
                X_p, V_p = batch.advance_prescribed(batch.active)
                step.advance(batch, batch.active, None, prescribed=X_p, prescribed_velocity=V_p)
    final = dict(metrics)
    return TierBSceneResult(
        scene_index=int(scene_index),
        size_class=spec.size_class,
        regime=spec.regime,
        steps=int(completed),
        survived=bool(survived),
        failure_kind=failure_kind,
        failure_step=failure_step,
        penetration_max_r=float(pen_max),
        inverted_cells=int(metrics.get("inverted_cells", 0)) if metrics else 0,
        edge_ratio_p99=_worst(metrics.get("edge_ratio_p99")),
        edge_ratio_max=_worst(metrics.get("edge_ratio_max")),
        rest_bias_mean=metrics.get("translation_rest_bias_mean"),
        rest_bias_max=metrics.get("translation_rest_bias_max"),
        residual_n_median=_median(residuals),
        penetration_r_median=_median(penetrations),
        pair_count_median=_median(pair_counts),
        residual_n_mean=(
            sum(v for v in residuals if math.isfinite(v)) / max(sum(1 for v in residuals if math.isfinite(v)), 1)
        )
        if any(math.isfinite(v) for v in residuals)
        else float("nan"),
        energy_change_median=_median(energy_changes),
        penetration_end_max_r=max((v for v in pen_end if math.isfinite(v)), default=float("nan")),
        penetration_over_fraction=(
            sum(1 for v in pen_end if math.isfinite(v) and v > float(cfg.reset_penetration_r)) / len(pen_end)
            if pen_end and float(getattr(cfg, "reset_penetration_r", 0.0)) > 0.0
            else float("nan")
        ),
        final_metrics=final,
        seconds=time.perf_counter() - t0,
    )


def momentum_scene_index(indices=None, size_class: str = MOMENTUM_SCENE_CLASS) -> int | None:
    """The scene of the momentum drift check: the first training-regime scene of `size_class` among `indices`
    (all main scenes when None); None when there is none."""
    pool = range(scene_sets.SCENE_COUNT) if indices is None else [int(i) for i in indices]
    for i in pool:
        if scene_sets.scene_class(i) == size_class and scene_sets.scene_regime(i) == "training":
            return int(i)
    return None


def momentum_drift(
    step,
    cfg,
    grids,
    aug,
    device,
    *,
    K: int = QUERIES_PER_STEP,
    H: int = MOMENTUM_STEPS,
    scene_index: int | None = None,
    cells: int | None = None,
) -> float:
    """`validation.momentum_drift_check` on the contact-free copy of the momentum scene (`MOMENTUM_SCENE_CLASS`, or
    `scene_index`); `cells` overrides the class budget (small test scenes)."""
    from ..validation import momentum_drift_check

    index = momentum_scene_index() if scene_index is None else int(scene_index)
    if index is None:
        return float("nan")
    scene = scene_sets.sample_bench_scene(cfg, index, cells=cells)
    return float(
        momentum_drift_check(step, cfg, grids, aug, device, scene_sets.BENCH_SEED, int(K), int(H), scene=scene)
    )


def schedule_processes(devices: list[str], size_classes: tuple[str, ...] = SIZE_CLASSES) -> list[tuple[str, list[str]]]:
    """Assign the size classes to the devices, one process per device: with three devices one class each; with
    fewer, the heaviest classes spread over the devices by measured cost (8k 16, 32k 16, 128k 23 minutes)."""
    devices = list(devices)
    if not devices:
        raise ValueError("schedule_processes needs at least one device")
    order = sorted(
        size_classes, key=lambda c: (-CLASS_MINUTES.get(c, 0), SIZE_CLASSES.index(c) if c in SIZE_CLASSES else 9)
    )
    load = dict.fromkeys(range(len(devices)), 0.0)
    assigned: dict[int, list[str]] = {i: [] for i in range(len(devices))}
    for c in order:
        i = min(load, key=lambda k: (load[k], k))
        assigned[i].append(c)
        load[i] += CLASS_MINUTES.get(c, 0)
    return [(devices[i], [c for c in size_classes if c in assigned[i]]) for i in range(len(devices)) if assigned[i]]


def _release(batch) -> None:
    batch.release()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_tier_b(
    checkpoint: str | Path,
    cfg,
    device,
    *,
    size_classes: tuple[str, ...] = SIZE_CLASSES,
    steps: int = ROLLOUT_STEPS,
    translation: str | None = None,
    solver: str = "auto",
    quick: bool = False,
    out: str | Path | None = None,
    queries_per_step: int = QUERIES_PER_STEP,
    scene_indices: list[int] | None = None,
    cells: int | None = None,
    momentum: bool = True,
    momentum_steps: int = MOMENTUM_STEPS,
) -> TierBResult:
    """Tier B of one checkpoint for the given size classes on this device: load the network
    (`tier_states.load_checkpoint_network`), roll every scene of the classes (`scene_sets.sample_bench_scene`,
    `runner.scene_batch`), the momentum drift on the 8k class, survivors and `all_survived`. `quick` keeps the 8k
    class only. Writes `<out>/tier_b.json` when `out` is given.

    Optional extensions: `scene_indices` restricts the scenes (tests), `cells` overrides the class cell budget,
    `momentum=False` skips the drift check, `momentum_steps` is its horizon.
    """
    from ..augment import Augmenter
    from ..grid import GridCache
    from ..runner import scene_batch
    from .tier_states import load_checkpoint_network

    device = torch.device(device)
    classes = (SIZE_CLASSES[0],) if quick else tuple(size_classes)
    indices = [i for i in range(scene_sets.SCENE_COUNT) if scene_sets.scene_class(i) in classes]
    if scene_indices is not None:
        indices = [int(i) for i in scene_indices if scene_sets.scene_class(int(i)) in classes]
    t_start = time.perf_counter()
    _net, ck_cfg, step, info = load_checkpoint_network(checkpoint, device, translation=translation, solver=solver)
    # the neighbourhood is the checkpoint's own (ring1, ring2 or face arms), not the scene config's
    grids, aug = GridCache(device, getattr(ck_cfg, "context_window", "ring1")), Augmenter(device)
    drift_index = momentum_scene_index(indices) if momentum else None
    scenes: list[TierBSceneResult] = []
    drift = None
    old = physics.DETERMINISTIC
    physics.DETERMINISTIC = True
    deterministic = bool(physics.DETERMINISTIC)  # what the rollouts ran with, recorded before the restore
    try:
        for index in indices:
            variant = scene_sets.scene_config(cfg, index, cells=cells)
            scene = scene_sets.sample_bench_scene(cfg, index, cells=cells)
            batch = scene_batch(scene, grids, aug, device, physical_floor=variant.physical_floor)
            try:
                result = rollout_scene(
                    step, batch, variant, scene_index=index, steps=steps, queries_per_step=queries_per_step
                )
            finally:
                _release(batch)
                del batch
            if index == drift_index:
                result.momentum_drift = drift = momentum_drift(
                    step, cfg, grids, aug, device, K=queries_per_step, H=momentum_steps, scene_index=index, cells=cells
                )
            scenes.append(result)
            print(
                f"tier B: scene {index} ({result.size_class}, {result.regime}) "
                + ("survived" if result.survived else f"failed ({result.failure_kind} at step {result.failure_step})")
                + f", {result.steps} steps in {result.seconds:.0f} s",
                flush=True,
            )
    finally:
        physics.DETERMINISTIC = old
    from .. import rollout as rollout_module

    result = TierBResult(
        steps=int(steps),
        queries_per_step=int(queries_per_step),
        translation=step.translation,
        scenes=scenes,
        survivors=sum(1 for s in scenes if s.survived),
        all_survived=bool(scenes) and all(s.survived for s in scenes),
        momentum_drift=drift,
        seconds=time.perf_counter() - t_start,
        deterministic=deterministic,
        compile_mode=rollout_module.COMPILE_MODE,
    )
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        result.save(out / "tier_b.json")
    print(
        f"tier B: {info.label}: {result.survivors} of {len(scenes)} scenes survived in {result.seconds:.0f} s",
        flush=True,
    )
    return result


def _tier_b_worker(payload: dict) -> dict:
    """One process of `run_tier_b_parallel`: `run_tier_b` on its device and classes; returns the result as a dict."""
    from ..config import TrainConfig

    cfg = TrainConfig.from_dict(payload["cfg"])
    kwargs = dict(payload["kwargs"])
    kwargs["size_classes"] = tuple(payload["classes"])
    return run_tier_b(payload["checkpoint"], cfg, payload["device"], **kwargs).to_dict()


def run_tier_b_parallel(
    checkpoint: str | Path, cfg, devices: list[str], *, out: str | Path | None = None, **kwargs
) -> TierBResult:
    """Tier B with one spawned process per device, the size classes split by `schedule_processes`; the parts are
    merged (`merge_tier_b`) and written to `<out>/tier_b.json`. One device runs inline. `kwargs` go to `run_tier_b`
    (`size_classes` names the classes to split; `quick` keeps the 8k class only)."""
    classes = (SIZE_CLASSES[0],) if kwargs.get("quick") else tuple(kwargs.pop("size_classes", SIZE_CLASSES))
    kwargs.pop("size_classes", None)
    kwargs["quick"] = False
    schedule = schedule_processes(list(devices), classes)
    if len(schedule) <= 1:
        device = schedule[0][0] if schedule else next(iter(devices))
        return run_tier_b(checkpoint, cfg, device, size_classes=classes, out=out, **kwargs)
    import multiprocessing as mp

    payloads = [
        {"checkpoint": str(checkpoint), "cfg": cfg.to_dict(), "device": d, "classes": list(c), "kwargs": kwargs}
        for d, c in schedule
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(payloads)) as pool:
        parts = [TierBResult.from_dict(d) for d in pool.map(_tier_b_worker, payloads)]
    result = merge_tier_b(parts)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        result.save(out / "tier_b.json")
    return result


def merge_tier_b(parts: list[TierBResult]) -> TierBResult:
    """One `TierBResult` from the per-process parts (the scenes concatenated in index order)."""
    if not parts:
        raise ValueError("merge_tier_b needs at least one part")
    scenes = sorted((s for p in parts for s in p.scenes), key=lambda s: s.scene_index)
    drift = next((p.momentum_drift for p in parts if p.momentum_drift is not None), None)
    return TierBResult(
        steps=parts[0].steps,
        queries_per_step=parts[0].queries_per_step,
        translation=parts[0].translation,
        scenes=scenes,
        survivors=sum(1 for s in scenes if s.survived),
        all_survived=bool(scenes) and all(s.survived for s in scenes),
        momentum_drift=drift,
        seconds=max(p.seconds for p in parts),
        deterministic=all(p.deterministic for p in parts),
        compile_mode=parts[0].compile_mode,
    )


__all__ = [
    "CLASS_MINUTES",
    "MOMENTUM_SCENE_CLASS",
    "MOMENTUM_STEPS",
    "ROLLOUT_STEPS",
    "merge_tier_b",
    "momentum_drift",
    "momentum_scene_index",
    "rollout_scene",
    "run_tier_b",
    "run_tier_b_parallel",
    "schedule_processes",
    "survival",
]
