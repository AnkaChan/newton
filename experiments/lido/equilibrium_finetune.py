# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental equilibrium fine-tuning with independent active-scene replay.

The checkpoint architecture and inference path stay unchanged. Certified
equilibria supervise both proposals and the fused position. Active queries
retain the primary model's proposals and the original energy objective.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from . import hex as hx
from . import physics, scenes_v5
from .augment import Augmenter
from .bench.tier_states import load_checkpoint_network
from .grid import GridCache
from .runner import scene_batch
from .train import save_checkpoint
from .validation import local_objective

PRIMARY_SHA256 = "46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b"


def sha256(path: Path) -> str:
    """Return the identity of a local input or output file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean_by_body(values, indices, count):
    totals = torch.zeros(count, dtype=values.dtype, device=values.device).index_add(0, indices, values)
    sizes = torch.bincount(indices, minlength=count).clamp_min(1).to(values.dtype)
    return totals / sizes


def _proposal_finite(output):
    values = (output.cand_after, output.E_after, output.gX_after, output.proposed_modes, output.centroid_target)
    return bool(torch.stack([torch.isfinite(value).all() for value in values if value is not None]).all())


def supervised_loss(batch, output, target, *, floor: float, teacher=None) -> dict:
    """Body-balanced displacement losses; the scale is in cells, not force.

    A target at the current candidate teaches identity. A nearby solved
    target teaches a nonzero correction. A teacher supplies raw proposals
    during active replay, since fusion can remove incompatible shape modes.
    """
    if floor <= 0:
        raise ValueError("the displacement floor must be positive")
    delta = target.detach() - batch.x.detach()
    scale2 = _mean_by_body(delta.square().sum(-1), batch.corner_obj, batch.O).detach() + floor**2
    desired_modes = hx.modes(delta[batch.cells], batch.hc) if teacher is None else teacher.proposed_modes.detach()
    desired_centroid = physics.centroid(batch, target.detach()) if teacher is None else teacher.centroid_target.detach()
    shape_error = (output.proposed_modes - desired_modes).square().sum(-1).mean(-1)
    shape = torch.log1p(_mean_by_body(shape_error, batch.cell_obj, batch.O) / scale2)
    nodal_error = (output.cand_after - target.detach()).square().sum(-1)
    fused = torch.log1p(_mean_by_body(nodal_error, batch.corner_obj, batch.O) / scale2)
    translation = torch.log1p((output.centroid_target - desired_centroid).square().sum(-1) / scale2)
    active = batch.active
    free = active & batch.free_objects
    # Multiplication retains a zero gradient path for a batch with no free body.
    return {
        "shape": shape[active].mean(),
        "fused": fused[active].mean(),
        "translation": (translation * free).sum() / free.sum().clamp_min(1),
    }


def train_supervised_chain(step, batch, target, *, floor: float, queries: int, weight: float = 1.0):
    """Accumulate averaged local gradients on committed student queries.

    Backward precedes each in-place commit. The physical objective and the
    target stay fixed. Only candidate and history advance. The caller owns
    zeroing gradients, clipping them, and the single optimizer update.
    """
    if not 1 <= queries <= 8:
        raise ValueError("a supervised chain must have one to eight queries")
    target = target.detach().clone()
    totals, rows = {}, []
    for query in range(queries):
        output = step.query(batch)
        terms = supervised_loss(batch, output, target, floor=floor)
        loss = weight * sum(terms.values())
        if not bool(torch.isfinite(loss)) or not _proposal_finite(output):
            raise RuntimeError(f"nonfinite supervised proposal or loss at chain query {query + 1}")
        (loss / queries).backward()
        rows.append(
            {
                "query": query + 1,
                "loss": float(loss.detach()),
                "error_rms_cells_by_body": _mean_by_body(
                    (output.cand_after.detach() - target).square().sum(-1), batch.corner_obj, batch.O
                )
                .sqrt()
                .tolist(),
                "residual_by_body": physics.residual(output.gX_after, batch).tolist(),
                "inverted_by_body": output.inverted.tolist(),
            }
        )
        for name, value in terms.items():
            totals[name] = totals.get(name, 0.0) + value.detach() / queries
        step.commit(batch, output)
        del output, terms, loss
    return weight * sum(totals.values()), totals, rows


class ActiveReplay:
    """Independent sampled scenes advanced only by the unchanged teacher."""

    def __init__(self, teacher, cfg, device, seed, cells):
        self.teacher, self.device, self.seed = teacher, torch.device(device), seed
        self.cfg = replace(cfg, scene_cells=cells, scene_curriculum=False)
        self.grids = GridCache(device, cfg.context_window)
        self.aug = Augmenter(device)
        self.batch = None
        self.index = self.queries = 0
        self.scenes = []

    def next(self):
        if self.batch is None or self.queries == 32:
            if self.batch is not None:
                self.batch.release()
            scene = scenes_v5.sample_scene(self.seed, self.index, self.cfg)
            self.scenes.append(asdict(scene))
            self.batch = scene_batch(scene, self.grids, self.aug, self.device, physical_floor=self.cfg.physical_floor)
            self.teacher.prepare(self.batch, self.batch.active)
            self.index += 1
            self.queries = 0
        with torch.no_grad():
            output = self.teacher.query(self.batch)
        if not bool(torch.isfinite(output.cand_after).all() & torch.isfinite(output.E_after).all()):
            raise RuntimeError("nonfinite active replay teacher; keep the failed run record")
        return self.batch, output

    def commit(self, output):
        self.teacher.commit(self.batch, output)
        self.queries += 1
        if self.queries % 8 == 0:
            positions, velocities = self.batch.advance_prescribed(self.batch.active)
            self.teacher.advance(self.batch, self.batch.active, prescribed=positions, prescribed_velocity=velocities)


def evaluate_equilibria(
    step, records, device, *, mixed: bool = False, incremental: bool = False, coupled: bool = False
) -> dict:
    """Independent held-out query checks. This is not the frozen benchmark."""
    from .equilibrium_data import build_query

    if mixed:
        from .equilibrium_mixed_data import build_mixed_query

        build_query = build_mixed_query
    if incremental:
        from .equilibrium_incremental_data import build_incremental_query

        build_query = build_incremental_query
    if coupled:
        from .equilibrium_coupled_data import build_coupled_query

        build_query = build_coupled_query

    was_training = step.net.training
    step.net.eval()
    rows = []
    with torch.no_grad():
        for index, record in enumerate(records):
            for kind, rms in (("equilibrium", 0.0), ("perturbed", 1e-4), ("predictor", 0.0)):
                for history in (False, True):
                    extra = {"active_body": index % len(record)} if mixed else {}
                    batch, target, certificate = build_query(
                        record,
                        step,
                        device=device,
                        dtype=torch.float32,
                        query_kind=kind,
                        perturbation_rms=rms,
                        history=history,
                        **extra,
                    )
                    start = batch.x.clone()
                    row = {
                        "index": index,
                        "kind": kind,
                        "history": history,
                        "certificate": {
                            key: value for key, value in certificate.items() if not isinstance(value, torch.Tensor)
                        },
                    }
                    query_finite = []
                    rejected_before = batch.rejected.clone()
                    for query in range(1, 9):
                        output = step.query(batch)
                        query_finite.append(_proposal_finite(output))
                        if query == 1:
                            row["shape_rms_cells"] = float(output.proposed_modes.square().sum(-1).mean().sqrt())
                            row["translation_cells"] = float(
                                (output.centroid_target - physics.centroid(batch, batch.x)).norm(dim=-1).max()
                            )
                            row["first_update_rms_cells"] = float(
                                (output.cand_after - batch.x).square().sum(-1).mean().sqrt()
                            )
                            row["first_update_rms_cells_by_body"] = (
                                _mean_by_body((output.cand_after - batch.x).square().sum(-1), batch.corner_obj, batch.O)
                                .sqrt()
                                .tolist()
                            )
                        step.commit(batch, output)
                    row["error_after_8_rms_cells"] = float((batch.x - target).square().sum(-1).mean().sqrt())
                    row["error_after_8_rms_cells_by_body"] = (
                        _mean_by_body((batch.x - target).square().sum(-1), batch.corner_obj, batch.O).sqrt().tolist()
                    )
                    row["input_error_rms_cells"] = float((start - target).square().sum(-1).mean().sqrt())
                    row["residual_after_8"] = float(physics.residual(batch.gX, batch).max())
                    row["query_finite"] = query_finite
                    row["nonfinite_query_count"] = sum(not value for value in query_finite)
                    row["rejected_queries_by_body"] = (batch.rejected - rejected_before).tolist()
                    row["finite"] = all(query_finite) and bool(
                        torch.isfinite(batch.x).all() & torch.isfinite(batch.E).all()
                    )
                    rows.append(row)
                    batch.release()
    step.net.train(was_training)
    equilibrium = [r for r in rows if r["kind"] == "equilibrium"]
    return {
        "rows": rows,
        "equilibrium_mean_first_update_cells": sum(r["first_update_rms_cells"] for r in equilibrium) / len(equilibrium),
        "equilibrium_max_first_update_cells": max(r["first_update_rms_cells"] for r in equilibrium),
        "equilibrium_max_body_first_update_cells": max(max(r["first_update_rms_cells_by_body"]) for r in equilibrium),
        "equilibrium_mean_error_after_8_cells": sum(r["error_after_8_rms_cells"] for r in equilibrium)
        / len(equilibrium),
        "all_finite": all(r["finite"] for r in rows),
    }


def train_pilot(args) -> dict:
    """Fine-tune a new checkpoint. Never overwrite the primary or inputs."""
    from .equilibrium_data import build_query

    started = time.perf_counter()
    if sha256(args.checkpoint) != PRIMARY_SHA256:
        raise ValueError("the pilot must start from the frozen primary checkpoint")
    args.out.mkdir(parents=True, exist_ok=False)
    data = torch.load(args.data, map_location="cpu", weights_only=False)
    if not data["train"] or not data["heldout"]:
        raise ValueError("separate training and held-out records are required")
    mixed_data = None
    if args.mixed_data is not None:
        from .equilibrium_mixed_data import build_mixed_query

        mixed_data = torch.load(args.mixed_data, map_location="cpu", weights_only=False)
        if not mixed_data["train"] or not mixed_data["heldout"]:
            raise ValueError("mixed data needs separate training and held-out records")
        mixed_data = {
            **mixed_data,
            **{split: [group["records"] for group in mixed_data[split]] for split in ("train", "heldout")},
        }
    incremental_data = None
    if args.incremental_data is not None:
        from .equilibrium_incremental_data import build_incremental_query

        incremental_data = torch.load(args.incremental_data, map_location="cpu", weights_only=False)
        if not incremental_data["train"] or not incremental_data["heldout"]:
            raise ValueError("incremental data needs separate training and held-out records")
    coupled_data = None
    if args.coupled_data is not None:
        from .equilibrium_coupled_data import build_coupled_query

        coupled_data = torch.load(args.coupled_data, map_location="cpu", weights_only=False)
        if not coupled_data["train"] or not coupled_data["heldout"]:
            raise ValueError("coupled data needs separate training and held-out records")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    net, cfg, step, _ = load_checkpoint_network(args.checkpoint, device)
    teacher_net, _, teacher, _ = load_checkpoint_network(args.checkpoint, device)
    teacher_net.requires_grad_(False)
    physics.INVERSION_LAMBDA_FACTOR = cfg.inversion_lambda_factor
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    replay = ActiveReplay(teacher, cfg, device, args.seed + 100000, args.active_cells)
    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    metadata.update(
        primary_sha256=PRIMARY_SHA256,
        data_sha256=sha256(args.data),
        dataset_manifest={
            split: [{"spec": record["spec"], "certificate": record["certificate"]} for record in data[split]]
            for split in ("train", "heldout")
        },
    )
    if mixed_data is not None:
        metadata["mixed_data_sha256"] = sha256(args.mixed_data)
        metadata["mixed_manifest"] = mixed_data["manifest"]
    if incremental_data is not None:
        metadata["incremental_data_sha256"] = sha256(args.incremental_data)
        metadata["incremental_manifest"] = incremental_data["manifest"]
    if coupled_data is not None:
        metadata["coupled_data_sha256"] = sha256(args.coupled_data)
        metadata["coupled_manifest"] = coupled_data["manifest"]
    (args.out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    before = evaluate_equilibria(step, data["heldout"], device)
    (args.out / "heldout_before.json").write_text(json.dumps(before, indent=2) + "\n")
    mixed_before = None
    if mixed_data is not None:
        mixed_before = evaluate_equilibria(step, mixed_data["heldout"], device, mixed=True)
        (args.out / "mixed_heldout_before.json").write_text(json.dumps(mixed_before, indent=2) + "\n")
    incremental_before = None
    if incremental_data is not None:
        incremental_before = evaluate_equilibria(step, incremental_data["heldout"], device, incremental=True)
        (args.out / "incremental_heldout_before.json").write_text(json.dumps(incremental_before, indent=2) + "\n")
    coupled_before = None
    if coupled_data is not None:
        coupled_before = evaluate_equilibria(step, coupled_data["heldout"], device, coupled=True)
        (args.out / "coupled_heldout_before.json").write_text(json.dumps(coupled_before, indent=2) + "\n")
    net.train()
    train_started = time.perf_counter()
    counts = {"equilibrium": 0, "perturbed": 0, "predictor": 0, "active": 0}
    with (args.out / "updates.jsonl").open("w", buffering=1) as log:
        for update in range(args.updates):
            lr = args.lr * (0.1 + 0.9 * (1 + math.cos(math.pi * update / max(args.updates - 1, 1))) / 2)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            query_record, chain = None, None
            if update % 2 == 0:
                population_draw = rng.random()
                coupled = coupled_data is not None and population_draw < 0.25
                incremental = incremental_data is not None and (
                    0.25 <= population_draw < 0.75 if coupled_data is not None else population_draw < 0.5
                )
                mixed = not (incremental or coupled) and mixed_data is not None and bool(rng.randrange(2))
                if coupled:
                    pool, builder = coupled_data, build_coupled_query
                elif incremental:
                    pool, builder = incremental_data, build_incremental_query
                elif mixed:
                    pool, builder = mixed_data, build_mixed_query
                else:
                    pool, builder = data, build_query
                record = rng.choice(pool["train"])
                extra = {"active_body": rng.randrange(len(record))} if mixed else {}
                draw = rng.random()
                if incremental or coupled:
                    target_threshold, noise_threshold = (0.5, 0.75) if coupled else (0.25, 0.5)
                    kind = (
                        "equilibrium"
                        if draw < target_threshold
                        else "perturbed"
                        if draw < noise_threshold
                        else "predictor"
                    )
                    extra = {
                        "active_body": rng.randrange(len(record["records"])) if bool(rng.randrange(2)) else None,
                        "perturbation_mode": rng.choice(("tangent", "rotation", "noise")),
                    }
                else:
                    kind = "equilibrium" if draw < 0.5 else "perturbed" if draw < 0.85 else "predictor"
                rms = 10 ** rng.uniform(-6, -2) if kind == "perturbed" else 0.0
                query_seed, use_history = rng.randrange(2**32), bool(rng.randrange(2))
                batch, target, certificate = builder(
                    record,
                    step,
                    device=device,
                    dtype=torch.float32,
                    query_kind=kind,
                    perturbation_rms=rms,
                    seed=query_seed,
                    history=use_history,
                    **extra,
                )
                query_record = {key: value for key, value in certificate.items() if not isinstance(value, torch.Tensor)}
                query_record["perturbation_rms_cells"] = rms
                query_record["mixed"] = mixed
                query_record["incremental"] = incremental
                query_record["coupled"] = coupled
                query_record.update(seed=query_seed, history=use_history, **extra)
                loss, terms, chain = train_supervised_chain(
                    step, batch, target, floor=args.rest_floor, queries=args.rest_queries, weight=args.rest_weight
                )
                reference = None
            else:
                kind = "active"
                batch, reference = replay.next()
                output = step.query(batch)
                terms = supervised_loss(batch, output, reference.cand_after, floor=args.active_floor, teacher=reference)
                terms["energy"] = (
                    local_objective(
                        output.E_after,
                        output.E_before,
                        batch.material.floor,
                        cfg.energy_increase_weight,
                        cfg.bounded_increase,
                        form=cfg.loss_form,
                        scale_mode=cfg.loss_scale,
                        floor_scale=cfg.loss_floor_scale,
                    ).mean()
                    * args.energy_weight
                )
                loss = sum(terms.values())
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"nonfinite loss at update {update}; training aborted")
            if reference is not None:
                loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.gradient_clip_norm)
            if not bool(torch.isfinite(grad_norm)):
                raise RuntimeError(f"nonfinite gradient at update {update}; training aborted")
            optimizer.step()
            counts[kind] += 1
            row = {
                "update": update + 1,
                "kind": kind,
                "loss": float(loss.detach()),
                "grad_norm": float(grad_norm),
                "lr": lr,
                "seconds": time.perf_counter() - train_started,
                "terms": {key: float(value.detach()) for key, value in terms.items()},
                "query": query_record,
                "chain": chain,
            }
            log.write(json.dumps(row) + "\n")
            if reference is not None:
                replay.commit(reference)
            else:
                batch.release()
            if (update + 1) % 50 == 0 or update == 0:
                print(json.dumps(row), flush=True)
    path = args.out / "checkpoints" / "latest.pt"
    save_checkpoint(path, net, optimizer, 0, args.updates, None, cfg)
    after = evaluate_equilibria(step, data["heldout"], device)
    (args.out / "heldout_after.json").write_text(json.dumps(after, indent=2) + "\n")
    (args.out / "active_scenes.json").write_text(json.dumps(replay.scenes, indent=2) + "\n")
    mixed_after = None
    if mixed_data is not None:
        mixed_after = evaluate_equilibria(step, mixed_data["heldout"], device, mixed=True)
        (args.out / "mixed_heldout_after.json").write_text(json.dumps(mixed_after, indent=2) + "\n")
        if sha256(args.mixed_data) != metadata["mixed_data_sha256"]:
            raise RuntimeError("mixed input changed during training")
    incremental_after = None
    if incremental_data is not None:
        incremental_after = evaluate_equilibria(step, incremental_data["heldout"], device, incremental=True)
        (args.out / "incremental_heldout_after.json").write_text(json.dumps(incremental_after, indent=2) + "\n")
        if sha256(args.incremental_data) != metadata["incremental_data_sha256"]:
            raise RuntimeError("incremental input changed during training")
    coupled_after = None
    if coupled_data is not None:
        coupled_after = evaluate_equilibria(step, coupled_data["heldout"], device, coupled=True)
        (args.out / "coupled_heldout_after.json").write_text(json.dumps(coupled_after, indent=2) + "\n")
        if sha256(args.coupled_data) != metadata["coupled_data_sha256"]:
            raise RuntimeError("coupled input changed during training")
    if sha256(args.checkpoint) != PRIMARY_SHA256 or sha256(args.data) != metadata["data_sha256"]:
        raise RuntimeError("an input changed during training")
    summary = {
        "checkpoint": str(path),
        "sha256": sha256(path),
        "counts": counts,
        "supervised_queries": (args.updates - counts["active"]) * args.rest_queries,
        "active_queries": counts["active"],
        "seconds": time.perf_counter() - started,
        "primary_sha256": PRIMARY_SHA256,
        "before": {k: v for k, v in before.items() if k != "rows"},
        "after": {k: v for k, v in after.items() if k != "rows"},
        "mixed_before": None if mixed_before is None else {k: v for k, v in mixed_before.items() if k != "rows"},
        "mixed_after": None if mixed_after is None else {k: v for k, v in mixed_after.items() if k != "rows"},
        "incremental_before": None
        if incremental_before is None
        else {k: v for k, v in incremental_before.items() if k != "rows"},
        "incremental_after": None
        if incremental_after is None
        else {k: v for k, v in incremental_after.items() if k != "rows"},
        "coupled_before": None if coupled_before is None else {k: v for k, v in coupled_before.items() if k != "rows"},
        "coupled_after": None if coupled_after is None else {k: v for k, v in coupled_after.items() if k != "rows"},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mixed-data", type=Path)
    parser.add_argument("--incremental-data", type=Path)
    parser.add_argument("--coupled-data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--updates", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--seed", type=int, default=261017)
    parser.add_argument("--active-cells", type=int, default=2048)
    parser.add_argument("--rest-floor", type=float, default=1e-3)
    parser.add_argument("--rest-queries", type=int, default=1, choices=range(1, 9))
    parser.add_argument("--active-floor", type=float, default=1e-2)
    parser.add_argument("--rest-weight", type=float, default=1.0)
    parser.add_argument("--energy-weight", type=float, default=0.1)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.updates < 2 or args.lr <= 0 or args.active_cells <= 0:
        parser.error("updates >= 2, positive learning rate and positive active cell count are required")
    train_pilot(args)


if __name__ == "__main__":
    main()
