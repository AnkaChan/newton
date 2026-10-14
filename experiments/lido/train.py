# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Trainer (design spec 7): fixed-state epochs, one AdamW update per batch, cosine LR by epoch (with an optional
linear warm-up over the run's first updates, `lr_warmup_updates`), validation, selection and checkpoints at every
epoch boundary, report files for the existing dashboard.

    torchrun --nproc_per_node 4 -m experiments.lido.train --config cfg.json --run-dir generated/run
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import os
import subprocess
import time
from pathlib import Path

import torch

from . import contact, physics
from . import report as rep
from .augment import Augmenter
from .config import TrainConfig
from .fusion import Fusion
from .grid import GridCache
from .jobs import growth_stage
from .network import Net, adapt_state_dict
from .runner import make_runner
from .step import Step, translation_options
from .units import force_scale
from .validation import (
    body_loss_weights,
    local_objective,
    object_cell_counts,
    validate_cheap,
    validate_cheap_v5,
    validate_full_horizon,
    validate_full_horizon_v5,
)


def cosine_lr(epoch: int, cfg: TrainConfig) -> float:
    """Cosine from learning_rate to lr_final over `schedule_epochs` epochs (max_epochs when 0) that starts at epoch
    `schedule_start_epoch` (1 by default): learning_rate before the start, lr_final after the horizon. A later start
    anchors the cosine at the current rate, so a running campaign changes its schedule without a jump (2026-10-07)."""
    horizon = int(getattr(cfg, "schedule_epochs", 0) or 0) or cfg.max_epochs
    start = int(getattr(cfg, "schedule_start_epoch", 1) or 1)
    if horizon <= 1:
        return cfg.learning_rate
    t = min(1.0, max(0.0, (epoch - start) / (horizon - 1)))
    return cfg.lr_final + 0.5 * (cfg.learning_rate - cfg.lr_final) * (1 + math.cos(math.pi * t))


def warmup_factor(updates_done: int, cfg: TrainConfig) -> float:
    """Linear warm-up over the run's first `lr_warmup_updates` updates (2026-10-07): 0.1 at update 0, rising to 1 at
    the end of the warm-up and 1 from then on; 1 everywhere when the key is 0."""
    warmup = int(getattr(cfg, "lr_warmup_updates", 0) or 0)
    if warmup <= 0 or updates_done >= warmup:
        return 1.0
    return 0.1 + 0.9 * updates_done / warmup


def schedule_lr(epoch: int, cfg: TrainConfig) -> float:
    """The epoch's rate before the warm-up factor. A cooldown copy (`cooldown_from_epoch` > 0) runs the cosine from
    `learning_rate` at that epoch to `lr_final` at `cooldown_from_epoch + cooldown_epochs`; otherwise "constant" is
    `learning_rate` for every epoch (the default path, 2026-10-13) and "cosine" is `cosine_lr`."""
    start = int(getattr(cfg, "cooldown_from_epoch", 0) or 0)
    if start > 0:
        length = max(1, int(getattr(cfg, "cooldown_epochs", 5)))
        t = min(1.0, max(0.0, (epoch - start) / length))
        return cfg.lr_final + 0.5 * (cfg.learning_rate - cfg.lr_final) * (1 + math.cos(math.pi * t))
    if getattr(cfg, "lr_schedule", "constant") == "constant":
        return cfg.learning_rate
    return cosine_lr(epoch, cfg)


def effective_config(cfg: TrainConfig) -> TrainConfig:
    """The config a run trains with: a cooldown copy ends at `cooldown_from_epoch + cooldown_epochs`."""
    start = int(getattr(cfg, "cooldown_from_epoch", 0) or 0)
    if start > 0:
        return dataclasses.replace(cfg, max_epochs=start + int(cfg.cooldown_epochs))
    return cfg


def learning_rate(epoch: int, updates_done: int, cfg: TrainConfig) -> float:
    """The rate of the next update: the epoch's scheduled value times the warm-up factor of the updates done so far."""
    return schedule_lr(epoch, cfg) * warmup_factor(updates_done, cfg)


def step_cap(cfg: TrainConfig, advanced_epochs: int) -> float:
    """Per-cell step cap for the next epoch: max_step_size x (start + (1 - start) x min(1, advanced / ramp))."""
    if cfg.step_cap_ramp_epochs <= 0:
        return cfg.max_step_size
    frac = min(1.0, advanced_epochs / cfg.step_cap_ramp_epochs)
    return cfg.max_step_size * (cfg.step_cap_start + (1.0 - cfg.step_cap_start) * frac)


STEP_CAP_STATE = {"advanced": 0, "last_metric": None}  # ramp progress, saved in checkpoints


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return ""


def save_checkpoint(path: Path, net, opt, epoch: int, updates: int, best: dict | None, cfg: TrainConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "network_state": net.state_dict(),
            "optimizer_state": opt.state_dict(),
            "epoch": epoch,
            "updates_done": updates,
            "best_selection": best,
            "config": cfg.to_dict(),
            "feature_schema_version": cfg.feature_schema_version,
            "git_sha": git_sha(),
            "step_cap_state": dict(STEP_CAP_STATE),
            # the ramped per-cell cap the weights trained with: a non-persistent buffer, so load_state_dict
            # cannot restore it (rollout.load_network does, 2026-10-07)
            "step_cap": float(unwrap(net).step_cap),
        },
        tmp,
    )
    os.replace(tmp, path)


def unwrap(net):
    return net.module if hasattr(net, "module") else net


def reset_readout_on_mode_switch(net, saved_config: dict | None, cfg: TrainConfig, opt=None, rank: int = 0) -> bool:
    """Restart the learned translation's read-out when the loaded checkpoint trained in another `translation_mode`
    (2026-10-08). The read-out's weights mean the whole translation in "absolute" mode and the scale of the Newton
    step in "scaled" mode, so a run that switches mode starts the read-out from zero: s = 1, the exact Newton
    step, in "scaled" mode, t = 0 in "absolute" (`GlobalTranslation.reset_readout`). `adapt_state_dict` already
    dropped the other mode's head (its width differs), so the reset makes the restart explicit and, with `opt`
    given (a resume), also drops the optimizer moments of the read-out, which belong to the dropped head.
    `saved_config` is the checkpoint's config dict; None or a dict without the key counts as "absolute", the mode
    of the v7/v8 checkpoints. Nothing happens without a translation head or with the same mode. Returns whether the
    read-out was reset; rank 0 prints one line when it was."""
    saved_mode = (saved_config or {}).get("translation_mode", "absolute")
    mode = getattr(cfg, "translation_mode", "absolute")
    head = getattr(unwrap(net), "translation", None)
    if head is None or saved_mode == mode:
        return False
    head.reset_readout()
    if opt is not None:
        for p in head.head.parameters():
            opt.state.pop(p, None)
    if rank == 0:
        print(
            f"translation_mode {saved_mode!r} -> {mode!r}: the translation read-out restarts from zero "
            f"({'s = 1, the exact Newton step' if mode == 'scaled' else 't = 0'})",
            flush=True,
        )
    return True


def train(
    cfg: TrainConfig,
    run_dir: str,
    resume: str | None = None,
    rank: int = 0,
    world: int = 1,
    max_updates: int | None = None,
    *,
    init_from: str | None = None,
):
    cfg = effective_config(cfg)  # a cooldown copy ends at cooldown_from_epoch + cooldown_epochs
    device = torch.device(cfg.device if world == 1 else f"cuda:{rank}")
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else 0)
        torch.cuda.set_device(device)
    run_dir = Path(run_dir)
    torch.set_num_threads(max(1, cfg.cpu_threads))
    torch.manual_seed(cfg.seed + rank)
    v5 = cfg.scene_mode == "v5"
    net = Net.from_config(cfg).to(device)
    if cfg.compile_network and device.type == "cuda":
        # body mode: static shapes per grid; v5: symbolic shapes, one graph for every scene (section 11)
        net.compile_layers(dynamic=v5)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    start_epoch, updates_done, best = 1, 0, None
    initialized_from = None
    if init_from and not resume:
        # v7: start from another run's weights (a new head keeps its fresh zero init, widened token encoders are
        # padded with zeros: network.adapt_state_dict), optimizer and schedule fresh
        ck = torch.load(init_from, map_location=device, weights_only=False)
        state, missing = adapt_state_dict(ck["network_state"], net)
        net.load_state_dict(state)
        if missing and rank == 0:
            print(f"init-from {init_from}: {len(missing)} parameters keep their fresh init (v7 additions)", flush=True)
        readout_reset = reset_readout_on_mode_switch(net, ck.get("config"), cfg, rank=rank)
        initialized_from = {
            "checkpoint": str(init_from),
            "weights_only": True,
            "missing_keys": missing,
            "translation_readout_reset": readout_reset,
        }
        del ck
    if resume:
        ck = torch.load(resume, map_location=device, weights_only=False)
        saved_gradient = (ck.get("config") or {}).get("gradient_input", "fusion")
        if saved_gradient != cfg.gradient_input:
            raise ValueError(
                f"cannot resume gradient_input {saved_gradient!r} as {cfg.gradient_input!r}; "
                "use --init-from for a new run with fresh optimizer and history"
            )
        saved_cells = (ck.get("config") or {}).get("translation_cells", "contact")  # before 2026-10-13: contact
        if saved_cells != getattr(cfg, "translation_cells", "all"):
            raise ValueError(
                f"cannot resume translation_cells {saved_cells!r} as {cfg.translation_cells!r}; the learned translation "
                "was trained on that cell set (set translation_cells in the config to match the checkpoint)"
            )
        # the correction form and the translation mode are what the weights mean; a checkpoint from before
        # 2026-10-14 22:40 UTC without the keys trained with the capped forms, the defaults of its day
        saved_form = (ck.get("config") or {}).get("correction_direction", "squash")
        if saved_form != cfg.correction_direction:
            raise ValueError(
                f"cannot resume correction_direction {saved_form!r} as {cfg.correction_direction!r}; set it in the "
                "config to match the checkpoint (or --init-from for a new run)"
            )
        # (a different translation_mode is a supported, logged switch: reset_readout_on_mode_switch below restarts
        # the read-out; every config written before the default changed carries its mode explicitly)
        state, _missing = adapt_state_dict(ck["network_state"], net)
        net.load_state_dict(state)
        opt.load_state_dict(ck["optimizer_state"])
        readout_reset = reset_readout_on_mode_switch(net, ck.get("config"), cfg, opt, rank)
        start_epoch, updates_done, best = ck["epoch"] + 1, ck["updates_done"], ck.get("best_selection")
        STEP_CAP_STATE.update(ck.get("step_cap_state", {"advanced": cfg.step_cap_ramp_epochs, "last_metric": None}))
        initialized_from = {
            "checkpoint": str(resume),
            "completed_epochs": ck["epoch"],
            "best_selection": best,
            "translation_readout_reset": readout_reset,
        }
    model = net
    if world > 1:
        torch.distributed.init_process_group(
            "nccl",
            rank=rank,
            world_size=world,
            timeout=datetime.timedelta(seconds=int(os.environ.get("LIDO_COLLECTIVE_TIMEOUT_S", "10800"))),
        )
        model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device.index], broadcast_buffers=False)
    grids = GridCache(device, getattr(cfg, "context_window", "ring1"), int(getattr(cfg, "grid_cache_grids", 256)))
    grid = grids.get(cfg.cell_counts, cfg.pins) if not v5 else None
    aug = Augmenter(device)
    physics.INVERSION_LAMBDA_FACTOR = float(getattr(cfg, "inversion_lambda_factor", 10.0))  # energy kernels
    if torch.device(device).type == "cuda":  # Warp's pool returns freed blocks to the driver at once (2026-10-02)
        import warp as wp

        wp.init()
        wp.set_mempool_release_threshold(f"cuda:{torch.device(device).index or 0}", 0)
    step = Step(
        model,
        Fusion(batched=v5),  # v5: one padded Kron solve
        aug,
        noise_prob=getattr(cfg, "candidate_noise_prob", 0.5),
        noise_range=cfg.candidate_noise_range,
        **translation_options(cfg),
    )
    runner = make_runner(cfg, step, aug, grids, rank, world, device, cfg.seed)
    warmup_updates = int(getattr(cfg, "lr_warmup_updates", 0) or 0)  # the first updates of the run, not of an epoch
    report = rep.RunReport(run_dir, cfg, world, git_sha(), initialized_from) if rank == 0 else None
    if report and resume and (run_dir / "report.json").exists():
        old = json.loads((run_dir / "report.json").read_text())  # a resume in the same run dir keeps its history
        for key in ("epochs", "updates", "best_selection_history"):
            report.report[key] = old.get(key, [])
        report.report["completed_epochs"] = len(report.report["epochs"])
        report.report["completed_updates"] = old.get("completed_updates", updates_done)
    if report:
        report.set_parameter_count(sum(p.numel() for p in net.parameters()))
        if best:
            report.set_best_selection(best, start_epoch - 1)
        report.set_status("running", phase="training")
    for epoch in range(start_epoch, cfg.max_epochs + 1):
        t_epoch = time.perf_counter()
        lr = learning_rate(epoch, updates_done, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        cap = step_cap(cfg, STEP_CAP_STATE["advanced"])
        unwrap(net).step_cap.fill_(cap)
        runner.start_epoch(epoch)
        stage, k_max, h_max = growth_stage(epoch, cfg)
        losses, gnorms, steps_mean, steps_min, steps_max, residuals, pens, realized = [], [], [], [], [], [], [], []
        n_updates = runner.U if max_updates is None else min(runner.U, max_updates)
        t_checkpoint = time.perf_counter()
        tick_start = 0  # index into `losses` of the first update after the last tick
        for update in range(n_updates):
            t0 = time.perf_counter()
            if warmup_updates > 0 and updates_done <= warmup_updates:
                # warm-up: the rate of this update; the visit at updates_done == warmup restores the cosine value
                lr = learning_rate(epoch, updates_done, cfg)
                for g in opt.param_groups:
                    g["lr"] = lr
            tick_every = int(getattr(cfg, "tick_updates", 0) or 0)
            if v5 and tick_every > 0 and update > 0 and update % tick_every == 0:
                # a tick (Anka, 2026-10-02): all ranks pause (the update counter is common to the ranks), rank 0
                # records the running training loss and a small cheap validation, so the history is plotted
                # within the hours-long epochs of the v6 run
                if world > 1:
                    torch.distributed.barrier()
                if rank == 0:
                    unwrap(step.net).eval()
                    tick_cfg = dataclasses.replace(cfg, validation_scene_count=int(cfg.tick_scene_count))
                    tick_samples = validate_cheap_v5(step, tick_cfg, grids, aug, device, cfg.seed, epoch)
                    tick_cheap = rep.summarize_cheap_validation(tick_samples, cfg.validation_iterations)
                    unwrap(step.net).train()
                    window = [v for v in losses[tick_start:] if math.isfinite(v)]
                    report.log_tick(
                        {
                            "epoch": epoch,
                            "update": update,
                            "updates_done": updates_done,
                            "time": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
                            "epoch_seconds": time.perf_counter() - t_epoch,
                            "train_loss": sum(window) / max(1, len(window)),
                            "cheap_metric": tick_cheap["selection"]["metric"],
                            "cheap_survivors": tick_cheap["physical_survivors"],
                            "cheap_sample_count": tick_cheap["sample_count"],
                            "learning_rate": lr,
                            "step_cap": cap,
                        }
                    )
                    tick_start = len(losses)
                if world > 1:
                    torch.distributed.barrier()
            if (
                rank == 0 and cfg.checkpoint_minutes > 0 and t0 - t_checkpoint > 60.0 * cfg.checkpoint_minutes
            ):  # periodic in-epoch checkpoint: weights and optimizer as of now, epoch - 1 so a resume replays the epoch
                save_checkpoint(run_dir / "checkpoints" / "latest.pt", net, opt, epoch - 1, updates_done, best, cfg)
                t_checkpoint = t0
            batch = runner.batch
            out = step.query(batch)
            loss_vec = local_objective(
                out.E_after,
                out.E_before,
                batch.material.floor,
                cfg.energy_increase_weight,
                cfg.bounded_increase,
                form=getattr(cfg, "loss_form", "energy"),
                scale_mode=getattr(cfg, "loss_scale", "before"),
                floor_scale=getattr(cfg, "loss_floor_scale", 1.0),
            )
            mask = batch.active & torch.isfinite(loss_vec)
            # the weighted mean over the finite active bodies ("mean": equal weights; "cells": by cell count); NaN rows
            # must not poison it
            weights = body_loss_weights(object_cell_counts(batch), mask, getattr(cfg, "loss_body_weight", "mean"))
            loss = (loss_vec.masked_fill(~mask, 0.0) * weights).sum()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.gradient_clip_norm)
            if torch.isfinite(gn):
                opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                residuals.append(
                    float((out.residual * force_scale(batch.material))[mask].mean())
                    if bool(mask.any())
                    else float("nan")
                )
                realized.append(int(batch.pairs.count > 0))
                if v5 and bool(mask.any()):
                    pens.append(float(contact.penetration(batch, out.cand_after.detach()).max()))
            runner.commit(out)
            updates_done += 1
            lv, gv = float(loss.detach()), float(gn)
            losses.append(lv)
            gnorms.append(gv)
            sm = out.step
            steps_mean.append(float(sm.mean()))
            steps_min.append(float(sm.min()))
            steps_max.append(float(sm.max()))
            if report and (update % cfg.log_every == 0 or update == n_updates - 1):
                report.log_update(
                    epoch,
                    updates_done,
                    lv,
                    gv,
                    lr,
                    steps_mean[-1],
                    runner.active_count,
                    runner.resets,
                    time.perf_counter() - t0,
                )
        if world > 1:
            torch.distributed.barrier()
        if rank == 0:
            unwrap(step.net).eval()
            K_full, H_full = min(k_max, cfg.validation_full_iterations), h_max  # stage caps, as in the v4 campaign
            if v5:
                cheap_samples = validate_cheap_v5(step, cfg, grids, aug, device, cfg.seed, epoch)
                full_samples, full_seconds = validate_full_horizon_v5(
                    step, cfg, grids, aug, device, cfg.seed, K_full, H_full
                )
            else:
                cheap_samples = validate_cheap(step, cfg, aug, grid, device, cfg.seed)
                full_samples, full_seconds = validate_full_horizon(
                    step, cfg, aug, grid, device, cfg.seed, K_full, H_full
                )
            cheap = rep.summarize_cheap_validation(cheap_samples, cfg.validation_iterations)
            full = rep.summarize_full_horizon(full_samples, K_full, H_full, full_seconds)
            unwrap(step.net).train()
            selection = full["selection"] if cfg.selection_source == "full_horizon" else cheap["selection"]
            candidate = {
                "metric": selection["metric"],
                "eligible": selection["eligible"],
                "epoch": epoch,
                "source": cfg.selection_source,
                "iterations": K_full,
                "physical_steps": H_full,
                "final_energy_joule": full["final_energy_joule"],
                "final_max_penetration_r": full["final_max_penetration_r"],
            }
            metric = selection.get("metric")
            improved = metric is not None and (
                STEP_CAP_STATE["last_metric"] is None or metric <= STEP_CAP_STATE["last_metric"]
            )
            if not cfg.step_cap_gate_on_validation or improved:
                STEP_CAP_STATE["advanced"] += 1  # the cap ramps only while the selection metric does not get worse
            if metric is not None:
                STEP_CAP_STATE["last_metric"] = metric
            if rep.selection_better(candidate, best):
                best = candidate
                report.set_best_selection(best, epoch)
                save_checkpoint(
                    run_dir / "checkpoints" / "best_validation.pt", net, opt, epoch, updates_done, best, cfg
                )
            finite_losses = [v for v in losses if math.isfinite(v)]
            query_count = runner.queries if v5 else n_updates * cfg.batch_size
            scene_regime = runner.epoch_summary() if v5 else None
            record = rep.build_epoch_record(
                epoch=epoch,
                loss=sum(finite_losses) / max(1, len(finite_losses)),
                query_count=query_count,
                updates=n_updates,
                seconds=time.perf_counter() - t_epoch,
                lr=lr,
                grad_norm_mean=sum(gnorms) / max(1, len(gnorms)),
                grad_norm_max=max(gnorms) if gnorms else 0.0,
                step_mean=sum(steps_mean) / max(1, len(steps_mean)),
                step_min=min(steps_min) if steps_min else 0.0,
                step_max=max(steps_max) if steps_max else 0.0,
                tie_cell_count=0,
                mean_force_residual_n=sum(r for r in residuals if math.isfinite(r))
                / max(1, sum(1 for r in residuals if math.isfinite(r))),
                resets=runner.resets,
                failures=[f.__dict__ for f in runner.failures],
                regime={
                    "stage": stage,
                    "k_max": k_max,
                    "h_max": h_max,
                    "queries": query_count,
                    "filler_queries": runner.idle_updates if v5 else 0,
                    "updates": n_updates,
                    "step_cap": cap,
                    # the learned translation's mode (2026-10-08): None when the Newton step alone moves the bodies
                    "translation_mode": step.translation_mode if step.translation == "learned" else None,
                    "device_memory_gb": (
                        round((torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2**30, 2)
                        if torch.device(device).type == "cuda"
                        else None
                    ),  # rank 0's device memory in use at the end of the epoch, all allocators (2026-10-03)
                    **(
                        {
                            "pinned_fraction": runner.mix.pinned_fraction,
                            "resting_fraction": runner.mix.resting_fraction,
                            "pre_roll_steps_mean": scene_regime["pre_roll_steps_mean"],
                            # diagnostics (2026-10-07), also in progress.json through the regime block
                            "stale_sample_fraction_mean": scene_regime["stale_fraction_mean"],
                            "stale_sample_fraction_max": scene_regime["stale_fraction_max"],
                            "pair_overflow_samples": scene_regime["pair_overflow_sum"],
                            # the learned translation's shift of the resting floor bodies (2026-10-08)
                            "translation_rest_bias_mean": scene_regime["translation_rest_bias_mean"],
                            "translation_rest_bias_max": scene_regime["translation_rest_bias_max"],
                        }
                        if v5
                        else {}
                    ),
                },
                available_K=[k for k in cfg.K_values if k <= k_max],
                available_H=list(range(1, h_max + 1)),
                contact_scene_fraction=runner.contact_scenes / max(1, runner.loaded_jobs),
                contact_realized_fraction=sum(realized) / max(1, len(realized)),
                contact_max_penetration_r=max((p for p in pens), default=0.0),
                material_histograms=None,
                validation=cheap,
                full_horizon_validation=full,
                rank_diagnostics=None,
                scene_regime=scene_regime,
                stale_sample_fraction_mean=scene_regime["stale_fraction_mean"] if v5 else None,
                stale_sample_fraction_max=scene_regime["stale_fraction_max"] if v5 else None,
                pair_overflow_samples=scene_regime["pair_overflow_sum"] if v5 else None,
                translation_rest_bias_mean=scene_regime["translation_rest_bias_mean"] if v5 else None,
                translation_rest_bias_max=scene_regime["translation_rest_bias_max"] if v5 else None,
            )
            report.log_epoch(record)
            save_checkpoint(run_dir / "checkpoints" / "latest.pt", net, opt, epoch, updates_done, best, cfg)
            if epoch % cfg.checkpoint_interval == 0:
                save_checkpoint(
                    run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt", net, opt, epoch, updates_done, best, cfg
                )
        if world > 1:
            torch.distributed.barrier()
    if report:
        report.set_status("completed", phase="done")
    if world > 1:
        torch.distributed.destroy_process_group()
    return best


def apply_overrides(cfg: TrainConfig, overrides: list[str]) -> TrainConfig:
    """`cfg` with `key=value` overrides (2026-10-13, the cooldown jobs: `schedule_start_epoch=20 schedule_epochs=6
    max_epochs=25` on the main run's config). The value is parsed as JSON when it is valid JSON (numbers, booleans,
    lists), else kept as a string; an unknown key is an error, like an unknown config key."""
    import dataclasses as dc
    import json as js

    names = {f.name for f in dc.fields(cfg)}
    changes = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        if key not in names:
            raise KeyError(f"unknown config key in override: {key!r}")
        try:
            value = js.loads(raw)
        except ValueError:
            value = raw
        changes[key] = value
    return dc.replace(cfg, **changes) if changes else cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument(
        "--init-from", default=None, help="checkpoint whose network weights initialise the run (no optimizer state)"
    )
    ap.add_argument("--max-updates", type=int, default=None)
    ap.add_argument(
        "--override",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="config overrides applied after --config (JSON values), e.g. schedule_start_epoch=20 schedule_epochs=6",
    )
    args = ap.parse_args()
    cfg = apply_overrides(TrainConfig.load(args.config), args.override)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    train(cfg, args.run_dir, args.resume, rank, world, args.max_updates, init_from=args.init_from)


if __name__ == "__main__":
    main()
