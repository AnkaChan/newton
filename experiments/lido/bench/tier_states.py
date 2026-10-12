# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tier A (design section 5): the per-state accuracy of a checkpoint on the frozen state set, passes A1 and A2.

Per state: `restore_state` installs the record, then `K = 8` eager queries (`Step.query` + `Step.commit`) run from
the start candidate `x_0 = Y`; no noise, no compile, `physics.DETERMINISTIC = True`. The candidates after 1, 2, 4
and 8 queries are measured in float64 on the twin (`reference.build_twin`) against `x*`:

    rho_K = RMS_free|x_K - x*| / RMS_free|x_0 - x*|          clipped to [rho_floor, 10]
    r_K   = (Phi(x_K) - Phi*) / (Phi(x_0) - Phi*)             clipped to [r_floor, 10]
    nu_K  = |P g(x_K)| / |P g(x_0)|                            floored at nu_floor (no cap: design section 2)

`Phi` is the frozen-load energy with the lagged load stored at `x*` (`reference.frozen_load_energy`), so
`Phi(x*) = Phi*` of the certificate and `Phi(x_0)` is the record's `Phi_Y_frozen`. `P g` is the free-corner gradient
projected onto the tangent space of the pairs wall-active at `x*` (`reference.project_tangent`), the same residual
the reference drives to zero; its floor `nu_floor` is `|P g(x*)|` recomputed on the twin with the same projection,
over `|P g(x_0)|` (the certificate's own projected residual uses the solver's working set, which the certificate
asserts to be the same set). Plus the regression flag `Phi(x_8) > Phi(x_0)`, the wall-crossing flag (a pair
wall-active at `x*` has `d < -1e-6` at `x_8`, or `Phi(x_8) < Phi*` by more than the drift tolerance, the
cross-device round-off the drift guard accepts), the `failed` flag of a non-finite candidate or energy (every ratio
10, the row stays; the per-body values are 10 on the bodies the skip rule would have reported, None elsewhere) and
the per-body `rho_8^b` (skipped where `RMS_b|x_0 - x*| < 1e-3` cells).

Passes on one restored batch per state: A1 clears the history (`hist_valid = False`, zero history tensors), own
translation mode, the headline; A2 keeps the driver's history, labelled "driver history". The later passes (A3
`implicit_contact`, A4 noisy candidates) are outside this version.

`evaluate` is the pure function the trainer hook of the design's follow-up will call; `run_tier_a` loops it over
the set for one checkpoint and writes the pass results. Nothing here changes the method: the network, the `Step`
and the physics run as the trainer and `render_scenes` run them.
"""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path

import torch

from .. import physics
from . import reference, states
from .schema import (
    CLIP_MAX,
    K_VALUES,
    PASSES,
    CheckpointInfo,
    Manifest,
    ReferenceSettings,
    TierAPassResult,
    TierAStateResult,
)
from .states import StateRecord
from .stats import clip_ratio

Tensor = torch.Tensor


def load_checkpoint_network(path: str | Path, device, *, translation: str | None = None, solver: str = "auto"):
    """`(net, cfg, step, info)`: the network through `rollout.load_network` (restores the trained step cap), the
    `Step` with `Fusion(solver=solver, batched=True)` ("multigrid" removes the cuDSS noise, labelled on the page),
    no noise (`noise_prob = 0`) and `translation_options(cfg, translation)` (`translation` None keeps the run's own
    mode), and the `CheckpointInfo` with the cap and its source (`states.driver_info`, which re-derives the source:
    `rollout.checkpoint_step_cap` returns the value only)."""
    from .. import rollout
    from ..fusion import Fusion
    from ..step import Step, translation_options

    device = torch.device(device)
    info = states.driver_info(path)
    net, cfg = rollout.load_network(str(path), device=device)
    step = Step(net, Fusion(solver=solver, batched=True), None, noise_prob=0.0, **translation_options(cfg, translation))
    return net, cfg, step, info


def clear_history(batch) -> None:
    """Pass A1: `hist_valid` False and zero `hist_grad`, `hist_update`."""
    batch.hist_valid.fill_(False)
    batch.hist_grad.zero_()
    batch.hist_update.zero_()


def run_queries(step, batch, K_values: tuple[int, ...] = K_VALUES) -> tuple[dict[int, Tensor], dict[int, bool]]:
    """Eager `Step.query` + `Step.commit` from the batch's candidate up to `max(K_values)` queries; returns the
    float32 candidates `x_K` [N,3] (clones) at every K in `K_values` and, per K, whether the candidate and the
    committed energy are both finite. A non-finite energy or candidate stops the loop; the remaining K map to that
    candidate with `finite = False`."""
    wanted = sorted(int(k) for k in K_values)
    out: dict[int, Tensor] = {}
    finite_at: dict[int, bool] = {}
    if not wanted:
        return out, finite_at
    with torch.no_grad():
        for k in range(1, wanted[-1] + 1):
            step.commit(batch, step.query(batch))
            finite = bool(torch.isfinite(batch.E).all()) and bool(torch.isfinite(batch.x).all())
            if k in wanted:
                out[k] = batch.x.detach().clone()
                finite_at[k] = finite
            if not finite:
                for rest in wanted:
                    if rest > k:
                        out[rest] = batch.x.detach().clone()
                        finite_at[rest] = False
                break
    return out, finite_at


def _free_rms(twin, v: Tensor) -> float:
    """RMS of `|v_i|` over the free corners (cells)."""
    free = ~twin.pinned
    n = int(free.sum())
    if n == 0:
        return 0.0
    return float(((v[free] ** 2).sum() / n).sqrt())


def _free_norm(twin, v: Tensor) -> float:
    return float(v.masked_fill(twin.pinned[:, None], 0.0).norm())


def _projected_residual(twin, x: Tensor, load: Tensor, wall_active: Tensor) -> tuple[float, float]:
    """`(Phi(x), |P g(x)|)` with the frozen load: the energy and the free-corner gradient projected onto the tangent
    space of the pairs wall-active at `x*` (the Jacobian of their constraints is built at `x`)."""
    E, g = reference.frozen_load_energy_and_grad(twin, x, load)
    projected = reference.project_tangent(twin, x, g, wall_active) if int(wall_active.sum()) else g
    return float(E.sum()), _free_norm(twin, projected)


def state_ratios(
    twin,
    x0: Tensor,
    xK: Tensor,
    x_star: Tensor,
    load: Tensor,
    Phi_star: float,
    residual_start: float,
    *,
    wall_active: Tensor | None = None,
    Phi_0: float | None = None,
    rms_0: float | None = None,
) -> tuple[float, float, float, float, float]:
    """`(rho_K, r_K, nu_K, Phi_K, rms_K)` of one candidate in float64 on the twin, the ratios before the clip, plus
    the energy `Phi(x_K)` and `RMS_free|x_K - x*|` they came from (so the caller needs no second energy pass).

    Args:
        twin: the float64 twin of the restored batch.
        x0: the start candidate [N,3] (float64).
        xK: the candidate after K queries [N,3] (float64).
        x_star: the reference [N,3].
        load: the lagged friction load at `x*` [Q].
        Phi_star: `Phi(x*)` of the certificate.
        residual_start: `|P g(x_0)|`, the base of `nu_K`.
        wall_active: the pairs wall-active at `x*` [Q] bool; None projects nothing.
        Phi_0: `Phi(x_0)` when the caller has it (saves one energy pass).
        rms_0: `RMS_free|x_0 - x*|` when the caller has it.
    """
    if wall_active is None:
        wall_active = torch.zeros(0, dtype=torch.bool, device=xK.device)
    rms_0 = _free_rms(twin, x0 - x_star) if rms_0 is None else float(rms_0)
    if Phi_0 is None:
        Phi_0 = float(reference.frozen_load_energy(twin, x0, load).sum())
    rms_K = _free_rms(twin, xK - x_star)
    Phi_K, residual_K = _projected_residual(twin, xK, load, wall_active)
    rho = rms_K / rms_0 if rms_0 > 0 else float("nan")
    denominator = Phi_0 - Phi_star
    r = (Phi_K - Phi_star) / denominator if denominator != 0.0 else float("nan")
    nu = residual_K / residual_start if residual_start > 0 else float("nan")
    return rho, r, nu, Phi_K, rms_K


def floor_ratio(value: float, floor: float) -> tuple[float, bool]:
    """Floor a ratio at `floor` with no upper clip (`nu_K`, design section 2); a non-finite value maps to
    `CLIP_MAX` with `failed = True`, as `stats.clip_ratio` does."""
    if value is None or not math.isfinite(value):
        return float(CLIP_MAX), True
    low = float(floor) if (floor is not None and math.isfinite(floor)) else 0.0
    return max(float(value), low), False


def wall_crossing(
    twin, x8: Tensor, wall_active: Tensor, Phi_8: float, Phi_star: float, settings: ReferenceSettings
) -> bool:
    """A pair wall-active at `x*` has `d < -wall_crossing_depth` at `x_8`, or `Phi(x_8) < Phi*` by more than
    `settings.drift_tolerance` relative (the cross-device round-off of `Phi*` the drift guard accepts, so a
    candidate within that of `x*` does not flag)."""
    if not math.isfinite(Phi_8):
        return False
    if Phi_8 < Phi_star - float(settings.drift_tolerance) * abs(Phi_star):
        return True
    if wall_active is None or wall_active.numel() == 0 or not bool(wall_active.any()):
        return False
    d, _ = reference.pair_depth_and_rate(twin, x8)
    return bool((d[wall_active] < -float(settings.wall_crossing_depth)).any())


def per_body_ratio(
    twin, x0: Tensor, x8: Tensor | None, x_star: Tensor, settings: ReferenceSettings
) -> list[float | None]:
    """`rho_8^b` over the free corners of every body; None where `RMS_b|x_0 - x*| < body_skip_rms_cells` (or the
    body has no free corner). With `x8` None (a non-finite candidate) every reported body gets `CLIP_MAX` and the
    skipped bodies stay None: the skip mask depends on `x_0` and `x*` only."""
    free = (~twin.pinned).to(torch.float64)
    obj = twin.corner_obj
    O = twin.O
    count = torch.zeros(O, dtype=torch.float64, device=x0.device).index_add_(0, obj, free)
    sq0 = torch.zeros(O, dtype=torch.float64, device=x0.device).index_add_(0, obj, ((x0 - x_star) ** 2).sum(-1) * free)
    rms0 = (sq0 / count.clamp_min(1.0)).sqrt().tolist()
    if x8 is None:
        rms8 = [float("nan")] * O
    else:
        sq8 = torch.zeros(O, dtype=torch.float64, device=x0.device).index_add_(
            0, obj, ((x8 - x_star) ** 2).sum(-1) * free
        )
        rms8 = (sq8 / count.clamp_min(1.0)).sqrt().tolist()
    out: list[float | None] = []
    for n, a, b in zip(count.tolist(), rms0, rms8, strict=True):
        if n == 0 or a < float(settings.body_skip_rms_cells):
            out.append(None)
        elif x8 is None:
            out.append(float(CLIP_MAX))
        else:
            out.append(b / a)
    return out


def _reference_tensors(record: StateRecord, device) -> tuple[Tensor, Tensor, Tensor]:
    """`(x*, load, wall_active)` of the record on `device` in float64; the load comes from `states.reference_load`
    (which raises for a reference without a stored load), a missing wall set is empty."""
    if record.x_star is None or record.meta.certificate is None:
        raise ValueError(f"state {record.meta.index} has no reference: build the set with references first")
    x_star = record.x_star.to(device, torch.float64)
    Q = int(record.pairs["sample"].shape[0])
    load = states.reference_load(record, device)
    wall = (
        torch.zeros(Q, dtype=torch.bool, device=device) if record.wall_active is None else record.wall_active.to(device)
    )
    return x_star, load, wall.to(torch.bool)


def evaluate(
    step,
    batch,
    record: StateRecord,
    *,
    pass_name: str = "A1",
    settings: ReferenceSettings | None = None,
    K_values: tuple[int, ...] = K_VALUES,
    twin=None,
    restored: bool | None = None,
) -> TierAStateResult:
    """One state, one pass: restore (`states.restore_state`, the pair-mismatch flag), clear the history for A1, run
    the queries, measure every K on the twin (built here when `twin` is None and released again), clip, flag.
    Pure apart from the batch it drives; the caller owns `batch` and `step`. `physics.DETERMINISTIC` must be True
    around the call (`run_tier_a` sets it). `restored` is the pair-mismatch flag of a `restore_state` the caller
    just ran on this batch (so the first pass skips the second `Step.prepare`); None restores here."""
    if pass_name not in PASSES:
        raise ValueError(f"tier A pass must be one of {tuple(PASSES)}, got {pass_name!r}")
    settings = settings or ReferenceSettings()
    t0 = time.perf_counter()
    meta = record.meta
    cert = meta.certificate
    mismatch = states.restore_state(step, batch, record) if restored is None else bool(restored)
    if pass_name == "A1":
        clear_history(batch)
    device = batch.device
    x0 = batch.x.detach().clone()
    own_twin = twin is None
    if own_twin:
        twin = reference.build_twin(batch)
    try:
        x_star, load, wall_active = _reference_tensors(record, device)
        Phi_star = float(cert.Phi_star)
        x0_64 = x0.to(torch.float64)
        Phi_0, residual_start = _projected_residual(twin, x0_64, load, wall_active)
        rms_0 = _free_rms(twin, x0_64 - x_star)
        # the floor of nu: |P g(x*)| with the same projection tier A uses, over |P g(x_0)|
        _, residual_star = _projected_residual(twin, x_star, load, wall_active)
        nu_floor = residual_star / residual_start if residual_start > 0 else 0.0
        candidates, finite_at = run_queries(step, batch, K_values)
        K_max = max(int(k) for k in K_values)
        rho: dict[int, float] = {}
        r: dict[int, float] = {}
        nu: dict[int, float] = {}
        failed = False
        Phi_8, rms_8 = float("nan"), float("nan")
        x8_64 = None
        for K in sorted(int(k) for k in K_values):
            xK = candidates[K].to(torch.float64)
            finite_K = finite_at.get(K, True) and bool(torch.isfinite(xK).all())
            if finite_K:
                rho_K, r_K, nu_K, Phi_K, rms_K = state_ratios(
                    twin,
                    x0_64,
                    xK,
                    x_star,
                    load,
                    Phi_star,
                    residual_start,
                    wall_active=wall_active,
                    Phi_0=Phi_0,
                    rms_0=rms_0,
                )
            else:  # a non-finite candidate or energy: the cap and the flag (design section 2)
                rho_K = r_K = nu_K = Phi_K = rms_K = float("nan")
            rho[K], bad_rho = clip_ratio(rho_K, float(meta.rho_floor))
            r[K], bad_r = clip_ratio(r_K, float(meta.r_floor))
            nu[K], _ = floor_ratio(nu_K, nu_floor)
            failed = failed or bad_rho or bad_r
            if K == K_max:
                x8_64 = xK if finite_K else None
                Phi_8, rms_8 = Phi_K, rms_K
        finite_8 = x8_64 is not None and math.isfinite(Phi_8)
        if finite_8:
            crossing = wall_crossing(twin, x8_64, wall_active, Phi_8, Phi_star, settings)
            regression = Phi_8 > Phi_0
            rho_body = per_body_ratio(twin, x0_64, x8_64, x_star, settings)
            rho_body = [None if v is None else clip_ratio(v, 0.0)[0] for v in rho_body]
        else:
            crossing, regression = False, False
            rho_body = per_body_ratio(twin, x0_64, None, x_star, settings)
    finally:
        if own_twin:
            reference.release_twin(twin)
    return TierAStateResult(
        index=int(meta.index),
        scene_index=int(meta.scene_index),
        size_class=meta.size_class,
        regime=meta.regime,
        driver=meta.driver,
        rho=rho,
        r=r,
        nu=nu,
        regression=bool(regression),
        wall_crossing=bool(crossing),
        failed=bool(failed),
        pair_mismatch=bool(mismatch),
        excluded=bool(meta.excluded),
        rho_body=rho_body,
        body_class=list(meta.body_class),
        Phi_0=Phi_0,
        Phi_8=Phi_8,
        rms_0=rms_0,
        rms_8=rms_8,
        seconds=time.perf_counter() - t0,
    )


def _release(batch) -> None:
    batch.release()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate_reference_free(
    step,
    batch,
    record: StateRecord,
    *,
    pass_name: str = "A1",
    K_values: tuple[int, ...] = K_VALUES,
    restored: bool | None = None,
) -> TierAStateResult:
    """One state, one pass, without an exact answer (Anka, 2026-10-12): restore, clear the history for A1, then
    after every K queries the free-corner force residual in newtons and the energy, through
    `validation.scene_metrics` on the float32 batch, the same residual the trainer's validation reports. The
    row's `rho` is the residual after K queries over the start residual (the fraction of the initial error that
    remains, clipped to `[0, CLIP_MAX]`), so the headline `S`, the bootstrap and the paired tests work unchanged;
    `residual_n` holds the absolute values (key 0 = start), `energy_change` the energy removed as a fraction of
    the start energy. `r` stays empty (no `S_E` without a reference), `nu` repeats `rho`."""
    from ..validation import scene_metrics

    if pass_name not in PASSES:
        raise ValueError(f"tier A pass must be one of {tuple(PASSES)}, got {pass_name!r}")
    t0 = time.perf_counter()
    meta = record.meta
    mismatch = states.restore_state(step, batch, record) if restored is None else bool(restored)
    if pass_name == "A1":
        clear_history(batch)
    start = scene_metrics(batch)
    residual_0, E_0 = float(start["residual_n"]), float(start["energy_joule"])
    wanted = sorted(int(k) for k in K_values)
    K_max = wanted[-1] if wanted else 0
    residual_n: dict[int, float] = {0: residual_0}
    energy_change: dict[int, float] = {}
    rho: dict[int, float] = {}
    failed = False
    E_8 = float("nan")
    finite = True
    metrics = start
    with torch.no_grad():
        for k in range(1, K_max + 1):
            if finite:
                step.commit(batch, step.query(batch))
                metrics = scene_metrics(batch)
                finite = bool(metrics.get("finite", True)) and math.isfinite(float(metrics["residual_n"]))
            if k in wanted:
                r_k = float(metrics["residual_n"]) if finite else float("nan")
                E_k = float(metrics["energy_joule"]) if finite else float("nan")
                residual_n[k] = r_k
                ratio = r_k / residual_0 if (residual_0 > 0 and math.isfinite(r_k)) else float("nan")
                rho[k], bad = clip_ratio(ratio, 0.0)
                failed = failed or bad
                energy_change[k] = (E_0 - E_k) / abs(E_0) if (E_0 != 0.0 and math.isfinite(E_k)) else float("nan")
                if k == K_max:
                    E_8 = E_k
    return TierAStateResult(
        index=int(meta.index),
        scene_index=int(meta.scene_index),
        size_class=meta.size_class,
        regime=meta.regime,
        driver=meta.driver,
        rho=rho,
        r={},
        nu=dict(rho),
        regression=bool(math.isfinite(E_8) and E_8 > E_0),
        wall_crossing=False,
        failed=bool(failed),
        pair_mismatch=bool(mismatch),
        excluded=bool(meta.excluded),
        rho_body=[],
        body_class=list(meta.body_class),
        Phi_0=E_0,
        Phi_8=E_8,
        residual_n=residual_n,
        energy_change=energy_change,
        seconds=time.perf_counter() - t0,
    )


def run_tier_a(
    checkpoint: str | Path,
    set_dir: str | Path,
    device,
    *,
    passes: tuple[str, ...] = tuple(PASSES),
    translation: str | None = None,
    solver: str = "auto",
    settings: ReferenceSettings | None = None,
    state_indices: list[int] | None = None,
    out: str | Path | None = None,
    K_values: tuple[int, ...] = K_VALUES,
) -> tuple[CheckpointInfo, dict[str, TierAPassResult], Manifest]:
    """Tier A of one checkpoint over the set: load the network once, then per state one batch, the passes in order
    on the same restored batch (re-restored between passes), the twin built once per state. Sets
    `physics.DETERMINISTIC = True` for the duration and restores it. Writes `<out>/tier_a_<pass>.json` when `out`
    is given. Returns the checkpoint info, the pass results by name and the manifest. States without a reference
    are skipped with a message."""
    from ..augment import Augmenter
    from ..grid import GridCache

    set_dir = Path(set_dir)
    manifest = states.load_manifest(set_dir)
    settings = settings or manifest.reference_settings
    device = torch.device(device)
    for name in passes:
        if name not in PASSES:
            raise ValueError(f"tier A pass must be one of {tuple(PASSES)}, got {name!r}")
    wanted = None if state_indices is None else {int(i) for i in state_indices}
    _net, ck_cfg, step, info = load_checkpoint_network(checkpoint, device, translation=translation, solver=solver)
    # the neighbourhood is the checkpoint's own (ring1, ring2 or face arms), not the set's harvest config
    grids, aug = GridCache(device, getattr(ck_cfg, "context_window", "ring1")), Augmenter(device)
    rows: dict[str, list[TierAStateResult]] = {name: [] for name in passes}
    seconds: dict[str, float] = dict.fromkeys(passes, 0.0)
    old = physics.DETERMINISTIC
    physics.DETERMINISTIC = True
    deterministic = bool(physics.DETERMINISTIC)  # what the passes ran with, recorded before the restore
    reference_free = bool(getattr(manifest, "reference_free", False))
    t_start = time.perf_counter()
    try:
        for meta in manifest.states:
            if wanted is not None and int(meta.index) not in wanted:
                continue
            if meta.certificate is None and not reference_free:
                print(f"tier A: state {meta.index} has no reference, skipped", flush=True)
                continue
            record = states.load_record(set_dir / meta.file)
            batch = states.batch_from_record(record, grids, aug, device)
            twin = None
            try:
                mismatch = states.restore_state(step, batch, record)
                if not reference_free:
                    twin = reference.build_twin(batch)
                for k, name in enumerate(passes):
                    t0 = time.perf_counter()
                    if reference_free:
                        row = evaluate_reference_free(
                            step,
                            batch,
                            record,
                            pass_name=name,
                            K_values=K_values,
                            restored=mismatch if k == 0 else None,
                        )
                    else:
                        row = evaluate(
                            step,
                            batch,
                            record,
                            pass_name=name,
                            settings=settings,
                            K_values=K_values,
                            twin=twin,
                            restored=mismatch if k == 0 else None,  # the first pass reuses the restore above
                        )
                    rows[name].append(row)
                    seconds[name] += time.perf_counter() - t0
            finally:
                if twin is not None:
                    reference.release_twin(twin)
                _release(batch)
                del batch
            print(
                f"tier A: state {meta.index} (scene {meta.scene_index}, step {meta.step}, {meta.size_class}) "
                + ", ".join(
                    f"{name} rho_8 {rows[name][-1].rho.get(max(K_values), float('nan')):.3g}" for name in passes
                ),
                flush=True,
            )
    finally:
        physics.DETERMINISTIC = old
    results = {
        name: TierAPassResult(
            pass_name=name,
            label=PASSES[name],
            translation=step.translation,
            states=rows[name],
            seconds=seconds[name],
            deterministic=deterministic,
        )
        for name in passes
    }
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for name, result in results.items():
            result.save(out / f"tier_a_{name}.json")
    print(
        f"tier A: {info.label}: {sum(len(r.states) for r in results.values())} rows in {time.perf_counter() - t_start:.0f} s",
        flush=True,
    )
    return info, results, manifest


__all__ = [
    "clear_history",
    "evaluate",
    "evaluate_reference_free",
    "floor_ratio",
    "load_checkpoint_network",
    "per_body_ratio",
    "run_queries",
    "run_tier_a",
    "state_ratios",
    "wall_crossing",
]
