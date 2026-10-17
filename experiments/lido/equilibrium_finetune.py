# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental equilibrium fine-tuning with independent active-scene replay.

The checkpoint architecture and inference path stay unchanged. Certified
equilibria supervise both proposals and the fused position. Active queries
retain the primary model's proposals. The optional energy term preserves
the earlier pilot behavior. Head-only tuning can instead preserve the
teacher on student trajectories without that term.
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
from .bench.schema import _encode
from .bench.tier_states import load_checkpoint_network
from .grid import GridCache
from .runner import scene_batch
from .train import save_checkpoint
from .units import force_scale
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


def configure_trainable_parameters(net, *, head_only: bool):
    """Freeze feature parameters and retain frozen parameters and buffers."""
    prefixes = ("correction_head.", "translation.head.")
    if head_only and (net.translation is None or not hasattr(net.translation, "head")):
        raise ValueError("head-only tuning requires the learned translation head")
    for name, parameter in net.named_parameters():
        parameter.requires_grad_(not head_only or name.startswith(prefixes))
    return {
        name: value.detach().clone()
        for name, value in _network_state(net).items()
        if head_only and not name.startswith(prefixes)
    }


def _tensor_bytes(value):
    return value.detach().contiguous().reshape(-1).view(torch.uint8)


def _network_state(net):
    # Nonpersistent buffers also affect inference and must stay fixed.
    return {**net.state_dict(), **dict(net.named_buffers())}


def assert_frozen_parameters(net, frozen):
    """Fail if a frozen parameter or buffer changed by one stored bit."""
    state = _network_state(net)
    equal = []
    for name, value in frozen.items():
        current = state.get(name)
        if current is None or current.dtype != value.dtype or current.shape != value.shape:
            raise RuntimeError(f"frozen state schema changed: {name}")
        equal.append((_tensor_bytes(current) == _tensor_bytes(value)).all())
    if equal and not bool(torch.stack(equal).all()):
        raise RuntimeError("a frozen parameter or buffer changed")


def frozen_state_sha256(state):
    """Hash named frozen tensors, including their schema and exact bytes."""
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(_tensor_bytes(value).cpu().numpy().tobytes())
    return digest.hexdigest()


def _displacement_scale2(batch, target, floor):
    delta = target.detach() - batch.x.detach()
    return _mean_by_body(delta.square().sum(-1), batch.corner_obj, batch.O).detach() + floor**2


def _proposal_finite(output):
    values = (output.cand_after, output.E_after, output.gX_after, output.proposed_modes, output.centroid_target)
    return bool(torch.stack([torch.isfinite(value).all() for value in values if value is not None]).all())


@torch.no_grad()
def proposal_diagnostics(batch, output):
    """Measure raw proposals and physical residuals without gating them."""
    _, after_center = physics.modes_and_center(output.cand_after.detach(), batch)
    gauss_det = torch.linalg.det(hx.gauss_deformation(output.cand_after.detach()[batch.cells], batch.hc))
    gauss_inverted = gauss_det <= 0
    inverted_points = torch.zeros(batch.O, device=batch.x.device, dtype=torch.int64).index_add(
        0, batch.cell_obj, gauss_inverted.sum(-1)
    )
    inverted_cells = torch.zeros_like(inverted_points).index_add(0, batch.cell_obj, gauss_inverted.any(-1).long())
    gauss_min = torch.full((batch.O,), float("inf"), device=batch.x.device, dtype=batch.x.dtype).scatter_reduce(
        0, batch.cell_obj, gauss_det.min(-1).values, reduce="amin", include_self=True
    )
    gradient_n = batch.gX.detach() * force_scale(batch.material)[batch.corner_obj, None]
    net_gradient_n = torch.zeros((batch.O, 3), device=batch.x.device, dtype=batch.x.dtype)
    net_gradient_n.index_add_(0, batch.corner_obj, gradient_n)
    translation = (
        output.centroid_target.detach() - physics.centroid(batch, batch.x)
        if output.centroid_target is not None
        else torch.zeros_like(net_gradient_n)
    )
    displacement = output.cand_after.detach() - batch.x
    work = -(displacement * gradient_n).sum(-1) * batch.material.h[batch.corner_obj]
    work_by_body = torch.zeros(batch.O, device=batch.x.device, dtype=batch.x.dtype).index_add(0, batch.corner_obj, work)
    return {
        "finite": _proposal_finite(output),
        "current_inverted_by_body": output.inverted.tolist(),
        "postproposal_center_inverted_by_body": physics.inverted_cells(after_center, batch).tolist(),
        "postproposal_center_finite": bool(torch.isfinite(after_center).all()),
        "postproposal_gauss_inverted_cells_by_body": inverted_cells.tolist(),
        "postproposal_gauss_inverted_points_by_body": inverted_points.tolist(),
        "postproposal_gauss_min_determinant_by_body": gauss_min.tolist(),
        "postproposal_gauss_finite": bool(torch.isfinite(gauss_det).all()),
        "rejected_nonfinite": output.rejected_nonfinite,
        "scene_accepted": output.scene_accepted,
        "residual_by_body": physics.residual(batch.gX, batch).tolist(),
        "native_gradient_l2_n_by_body": (
            _mean_by_body(gradient_n.square().sum(-1), batch.corner_obj, batch.O)
            * torch.bincount(batch.corner_obj, minlength=batch.O)
        )
        .sqrt()
        .tolist(),
        "net_native_gradient_n_by_body": net_gradient_n.tolist(),
        "translation_cells_by_body": translation.tolist(),
        "shape_rms_cells_by_body": _mean_by_body(
            output.proposed_modes.detach().square().sum(-1).mean(-1), batch.cell_obj, batch.O
        )
        .sqrt()
        .tolist(),
        "fused_update_rms_cells_by_body": _mean_by_body(displacement.square().sum(-1), batch.corner_obj, batch.O)
        .sqrt()
        .tolist(),
        "translation_negative_gradient_work_j_by_body": (
            -(translation * net_gradient_n).sum(-1) * batch.material.h
        ).tolist(),
        "fused_negative_gradient_work_j_by_body": work_by_body.tolist(),
        "active_by_body": batch.active.tolist(),
        "free_by_body": batch.free_objects.tolist(),
    }


def supervised_loss(batch, output, target, *, floor: float, teacher=None, per_term=False, scale2=None) -> dict:
    """Body-balanced displacement losses; the scale is in cells, not force.

    A target at the current candidate teaches identity. A nearby solved
    target teaches a nonzero correction. A teacher supplies raw proposals
    during active replay, since fusion can remove incompatible shape modes.
    """
    if floor <= 0:
        raise ValueError("the displacement floor must be positive")
    delta = target.detach() - batch.x.detach()
    scale2 = _displacement_scale2(batch, target, floor) if scale2 is None else scale2.detach()
    desired_modes = hx.modes(delta[batch.cells], batch.hc) if teacher is None else teacher.proposed_modes.detach()
    desired_centroid = physics.centroid(batch, target.detach()) if teacher is None else teacher.centroid_target.detach()
    shape_scale2 = translation_scale2 = scale2
    if per_term:
        if teacher is None:
            raise ValueError("per-term active scales require a teacher")
        shape_scale2 = _mean_by_body(desired_modes.square().sum(-1).mean(-1), batch.cell_obj, batch.O) + floor**2
        translation_scale2 = (desired_centroid - physics.centroid(batch, batch.x.detach())).square().sum(-1) + floor**2
    shape_error = (output.proposed_modes - desired_modes).square().sum(-1).mean(-1)
    shape = torch.log1p(_mean_by_body(shape_error, batch.cell_obj, batch.O) / shape_scale2)
    nodal_error = (output.cand_after - target.detach()).square().sum(-1)
    fused = torch.log1p(_mean_by_body(nodal_error, batch.corner_obj, batch.O) / scale2)
    translation = torch.log1p((output.centroid_target - desired_centroid).square().sum(-1) / translation_scale2)
    active = batch.active
    free = active & batch.free_objects
    # Multiplication retains a zero gradient path for a batch with no free body.
    return {
        "shape": shape[active].mean(),
        "fused": fused[active].mean(),
        "translation": (translation * free).sum() / free.sum().clamp_min(1),
    }


class SupervisedChainFailure(RuntimeError):
    """Retain the completed prefix and failed raw proposal when a chain stops."""

    def __init__(self, details):
        super().__init__(f"nonfinite supervised proposal or loss at chain query {details['failed_query']['query']}")
        self.details = details


def train_supervised_chain(
    step, batch, target, *, floor: float, queries: int, weight: float = 1.0, fixed_scale=False, source_metadata=None
):
    """Accumulate averaged local gradients on committed student queries.

    Backward precedes each in-place commit. The physical objective and the
    target stay fixed. Only candidate and history advance. The caller owns
    zeroing gradients, clipping them, and the single optimizer update.
    """
    if not 1 <= queries <= 8:
        raise ValueError("a supervised chain must have one to eight queries")
    target = target.detach().clone()
    initial_scale2 = _displacement_scale2(batch, target, floor) if fixed_scale else None
    totals, rows = {}, []
    for query in range(queries):
        output = step.query(batch)
        used_scale2 = _displacement_scale2(batch, target, floor) if initial_scale2 is None else initial_scale2
        terms = supervised_loss(batch, output, target, floor=floor, scale2=used_scale2)
        loss = weight * sum(terms.values())
        if not bool(torch.isfinite(loss)) or not _proposal_finite(output):
            raise SupervisedChainFailure(
                {
                    "source_query": source_metadata,
                    "planned_queries": queries,
                    "completed_prefix": rows,
                    "failed_query": {
                        "query": query + 1,
                        "committed": False,
                        "loss": float(loss.detach()) if bool(torch.isfinite(loss)) else None,
                        "scale2_by_body": used_scale2.tolist(),
                        "proposal": proposal_diagnostics(batch, output),
                    },
                }
            )
        (loss / queries).backward()
        rows.append(
            {
                "query": query + 1,
                "loss": float(loss.detach()),
                "scale2_by_body": used_scale2.tolist(),
                "error_rms_cells_by_body": _mean_by_body(
                    (output.cand_after.detach() - target).square().sum(-1), batch.corner_obj, batch.O
                )
                .sqrt()
                .tolist(),
                "residual_by_body": physics.residual(output.gX_after, batch).tolist(),
                "current_inverted_by_body": output.inverted.tolist(),
                "postproposal_center_inverted_by_body": physics.inverted_cells(
                    physics.modes_and_center(output.cand_after.detach(), batch)[1], batch
                ).tolist(),
                "proposal": proposal_diagnostics(batch, output),
            }
        )
        for name, value in terms.items():
            totals[name] = totals.get(name, 0.0) + value.detach() / queries
        step.commit(batch, output)
        del output, terms, loss
    return weight * sum(totals.values()), totals, rows


class ActiveReplay:
    """Independent scenes, with teacher targets at the driver's current state."""

    def __init__(self, teacher, cfg, device, seed, cells, *, driver=None):
        self.teacher, self.device, self.seed = teacher, torch.device(device), seed
        self.driver = teacher if driver is None else driver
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
            self.driver.prepare(self.batch, self.batch.active)
            self.index += 1
            self.queries = 0
        with torch.no_grad():
            output = self.teacher.query(self.batch)
        self.last_teacher_diagnostics = proposal_diagnostics(self.batch, output)
        if not self.last_teacher_diagnostics["finite"]:
            raise RuntimeError("nonfinite active replay teacher; keep the failed run record")
        return self.batch, output

    def commit(self, output):
        driver = getattr(self, "driver", self.teacher)
        driver.commit(self.batch, output)
        self.queries += 1
        if self.queries % 8 == 0:
            positions, velocities = self.batch.advance_prescribed(self.batch.active)
            driver.advance(self.batch, self.batch.active, prescribed=positions, prescribed_velocity=velocities)


def evaluate_equilibria(
    step,
    records,
    device,
    *,
    mixed: bool = False,
    incremental: bool = False,
    coupled: bool = False,
    trajectory: bool = False,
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
    if trajectory:
        from .equilibrium_trajectory_data import build_trajectory_query

        build_query = build_trajectory_query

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
    trajectory_data = None
    if args.trajectory_data is not None:
        from .equilibrium_trajectory_data import build_trajectory_query

        trajectory_data = torch.load(args.trajectory_data, map_location="cpu", weights_only=False)
        if not trajectory_data["train"] or not trajectory_data["heldout"]:
            raise ValueError("trajectory data needs separate training and held-out records")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    net, cfg, step, _ = load_checkpoint_network(args.checkpoint, device)
    teacher_net, _, teacher, _ = load_checkpoint_network(args.checkpoint, device)
    teacher_net.requires_grad_(False)
    physics.INVERSION_LAMBDA_FACTOR = cfg.inversion_lambda_factor
    if args.head_only:
        physics.DETERMINISTIC = True
    frozen = configure_trainable_parameters(net, head_only=args.head_only)
    trainable = [parameter for parameter in net.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    replay = ActiveReplay(
        teacher, cfg, device, args.seed + 100000, args.active_cells, driver=step if args.student_replay else None
    )
    pools = {"single": (data, build_query)}
    if mixed_data is not None:
        pools["mixed"] = (mixed_data, build_mixed_query)
    if incremental_data is not None:
        pools["incremental"] = (incremental_data, build_incremental_query)
    if coupled_data is not None:
        pools["coupled"] = (coupled_data, build_coupled_query)
    if trajectory_data is not None:
        pools["trajectory"] = (trajectory_data, build_trajectory_query)
    old_populations = [name for name in pools if name != "trajectory"]
    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    metadata.update(
        primary_sha256=PRIMARY_SHA256,
        data_sha256=sha256(args.data),
        trainable_parameters=[name for name, value in net.named_parameters() if value.requires_grad],
        trainable_parameter_count=sum(parameter.numel() for parameter in trainable),
        frozen_state_sha256_before=frozen_state_sha256(frozen),
        frozen_state_tensor_count=len(frozen),
        gradient_clip_norm=cfg.gradient_clip_norm,
        final_lr=args.lr * 0.1,
        physics_deterministic=physics.DETERMINISTIC,
        inversion_lambda_factor=physics.INVERSION_LAMBDA_FACTOR,
        active_scene_physical_steps=4,
        active_teacher_candidate="same candidate and history as student",
        solved_chain_scale="first query, fixed for chain" if args.fixed_chain_scale else "current query",
        supervised_population_weights=(
            {name: (0.5 if name == "trajectory" else 0.5 / len(old_populations)) for name in pools}
            if trajectory_data is not None
            else None
        ),
        legacy_single_mixed_perturbation="independent corner noise; three coherent modes are available in newer pools",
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
    if trajectory_data is not None:
        metadata["trajectory_data_sha256"] = sha256(args.trajectory_data)
        metadata["trajectory_manifest"] = trajectory_data["manifest"]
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
    trajectory_before = None
    if trajectory_data is not None:
        trajectory_before = evaluate_equilibria(step, trajectory_data["heldout"], device, trajectory=True)
        (args.out / "trajectory_heldout_before.json").write_text(json.dumps(trajectory_before, indent=2) + "\n")
    net.train()
    train_started = time.perf_counter()
    counts = {"equilibrium": 0, "perturbed": 0, "predictor": 0, "active": 0}
    population_counts = dict.fromkeys(pools, 0)
    with (args.out / "updates.jsonl").open("w", buffering=1) as log:
        for update in range(args.updates):
            lr = args.lr * (0.1 + 0.9 * (1 + math.cos(math.pi * update / max(args.updates - 1, 1))) / 2)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            query_record, chain = None, None
            if update % (args.active_per_supervised + 1) == 0:
                population_draw = rng.random()
                if trajectory_data is not None:
                    population = "trajectory" if population_draw < 0.5 else rng.choice(old_populations)
                else:
                    coupled = coupled_data is not None and population_draw < 0.25
                    incremental = incremental_data is not None and (
                        0.25 <= population_draw < 0.75 if coupled_data is not None else population_draw < 0.5
                    )
                    mixed = not (incremental or coupled) and mixed_data is not None and bool(rng.randrange(2))
                    population = (
                        "coupled" if coupled else "incremental" if incremental else "mixed" if mixed else "single"
                    )
                pool, builder = pools[population]
                mixed, incremental, coupled, trajectory = (
                    population == name for name in ("mixed", "incremental", "coupled", "trajectory")
                )
                population_counts[population] += 1
                record = rng.choice(pool["train"])
                extra = {"active_body": rng.randrange(len(record))} if mixed else {}
                draw = rng.random()
                if trajectory_data is not None or incremental or coupled:
                    target_threshold, noise_threshold = (
                        (0.25, 0.5)
                        if trajectory
                        else (0.5, 0.75)
                        if trajectory_data is not None or coupled
                        else (0.25, 0.5)
                    )
                    kind = (
                        "equilibrium"
                        if draw < target_threshold
                        else "perturbed"
                        if draw < noise_threshold
                        else "predictor"
                    )
                    if incremental or coupled or trajectory:
                        body_count = record["body_count"] if trajectory else len(record["records"])
                        extra = {
                            "active_body": rng.randrange(body_count) if bool(rng.randrange(2)) else None,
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
                query_record["trajectory"] = trajectory
                query_record["population"] = population
                query_record.update(seed=query_seed, history=use_history, **extra)
                if mixed:
                    with torch.no_grad():
                        mixed_reference = teacher.query(batch)
                        query_record["teacher_preservation_diagnostic"] = proposal_diagnostics(batch, mixed_reference)
                        query_record["teacher_preservation_diagnostic"]["target_error_rms_cells_by_body"] = (
                            _mean_by_body((target - batch.x).square().sum(-1), batch.corner_obj, batch.O)
                            .sqrt()
                            .tolist()
                        )
                        del mixed_reference
                try:
                    loss, terms, chain = train_supervised_chain(
                        step,
                        batch,
                        target,
                        floor=args.rest_floor,
                        queries=args.rest_queries,
                        weight=args.rest_weight,
                        fixed_scale=args.fixed_chain_scale,
                        source_metadata=query_record,
                    )
                except SupervisedChainFailure as error:
                    log.write(
                        json.dumps(
                            _encode(
                                {
                                    "update": update + 1,
                                    "kind": kind,
                                    "failure": str(error),
                                    "details": error.details,
                                }
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    raise
                reference = None
            else:
                kind = "active"
                try:
                    batch, reference = replay.next()
                except RuntimeError:
                    log.write(
                        json.dumps(
                            {
                                "update": update + 1,
                                "kind": kind,
                                "failure": "active teacher",
                                "scene_index": replay.index - 1,
                                "query_in_scene": replay.queries + 1,
                                "teacher": getattr(replay, "last_teacher_diagnostics", None),
                            }
                        )
                        + "\n"
                    )
                    raise
                rejected_before = batch.rejected.clone()
                output = step.query(batch)
                terms = supervised_loss(
                    batch,
                    output,
                    reference.cand_after,
                    floor=args.active_floor,
                    teacher=reference,
                    per_term=args.active_per_term,
                )
                if args.energy_weight:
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
                query_record = {
                    "scene_index": replay.index - 1,
                    "query_in_scene": replay.queries + 1,
                    "student_commits": args.student_replay,
                    "student": proposal_diagnostics(batch, output),
                    "teacher": replay.last_teacher_diagnostics,
                    "student_centroid_shift_cells": (output.centroid_target - physics.centroid(batch, batch.x))
                    .detach()
                    .tolist(),
                    "teacher_centroid_shift_cells": (
                        reference.centroid_target - physics.centroid(batch, batch.x)
                    ).tolist(),
                }
            if not bool(torch.isfinite(loss)):
                log.write(
                    json.dumps({"update": update + 1, "kind": kind, "failure": "nonfinite loss", "query": query_record})
                    + "\n"
                )
                raise RuntimeError(f"nonfinite loss at update {update}; training aborted")
            if reference is not None and not _proposal_finite(output):
                log.write(
                    json.dumps(
                        {"update": update + 1, "kind": kind, "failure": "nonfinite proposal", "query": query_record}
                    )
                    + "\n"
                )
                raise RuntimeError(f"nonfinite active proposal at update {update}; training aborted")
            if reference is not None:
                loss.backward()
            head_grad_norms = (
                {
                    prefix: float(
                        torch.stack(
                            [
                                parameter.grad.detach().square().sum()
                                for name, parameter in net.named_parameters()
                                if name.startswith(prefix) and parameter.grad is not None
                            ]
                        )
                        .sum()
                        .sqrt()
                    )
                    for prefix in ("correction_head.", "translation.head.")
                }
                if args.head_only
                else None
            )
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.gradient_clip_norm)
            if not bool(torch.isfinite(grad_norm)):
                log.write(
                    json.dumps(
                        {"update": update + 1, "kind": kind, "failure": "nonfinite gradient", "query": query_record}
                    )
                    + "\n"
                )
                raise RuntimeError(f"nonfinite gradient at update {update}; training aborted")
            optimizer.step()
            counts[kind] += 1
            row = {
                "update": update + 1,
                "kind": kind,
                "loss": float(loss.detach()),
                "grad_norm": float(grad_norm),
                "head_grad_norms": head_grad_norms,
                "lr": lr,
                "seconds": time.perf_counter() - train_started,
                "terms": {key: float(value.detach()) for key, value in terms.items()},
                "query": query_record,
                "chain": chain,
            }
            if reference is not None:
                replay.commit(output if args.student_replay else reference)
                row["query"]["committed_rejections_by_body"] = (batch.rejected - rejected_before).tolist()
                row["query"]["physical_step_after_commit"] = batch.manip_step.tolist()
            else:
                batch.release()
            log.write(json.dumps(row) + "\n")
            if (update + 1) % 50 == 0 or update == 0:
                assert_frozen_parameters(net, frozen)
                print(json.dumps(row), flush=True)
    assert_frozen_parameters(net, frozen)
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
    trajectory_after = None
    if trajectory_data is not None:
        trajectory_after = evaluate_equilibria(step, trajectory_data["heldout"], device, trajectory=True)
        (args.out / "trajectory_heldout_after.json").write_text(json.dumps(trajectory_after, indent=2) + "\n")
        if sha256(args.trajectory_data) != metadata["trajectory_data_sha256"]:
            raise RuntimeError("trajectory input changed during training")
    assert_frozen_parameters(net, frozen)
    if sha256(args.checkpoint) != PRIMARY_SHA256 or sha256(args.data) != metadata["data_sha256"]:
        raise RuntimeError("an input changed during training")
    summary = {
        "checkpoint": str(path),
        "sha256": sha256(path),
        "counts": counts,
        "population_counts": population_counts,
        "frozen_state_sha256_before": metadata["frozen_state_sha256_before"],
        "frozen_state_sha256_after": frozen_state_sha256({name: _network_state(net)[name] for name in frozen}),
        "frozen_state_bitwise_unchanged": True if args.head_only else None,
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
        "trajectory_before": None
        if trajectory_before is None
        else {k: v for k, v in trajectory_before.items() if k != "rows"},
        "trajectory_after": None
        if trajectory_after is None
        else {k: v for k, v in trajectory_after.items() if k != "rows"},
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
    parser.add_argument("--trajectory-data", type=Path)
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
    parser.add_argument("--head-only", action="store_true", help="train only correction_head and translation.head")
    parser.add_argument("--student-replay", action="store_true", help="advance active scenes through student commits")
    parser.add_argument("--active-per-term", action="store_true", help="normalize each teacher target term separately")
    parser.add_argument(
        "--fixed-chain-scale", action="store_true", help="retain query-one target scale through each chain"
    )
    parser.add_argument("--active-per-supervised", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.updates < 2 or args.lr <= 0 or args.active_cells <= 0:
        parser.error("updates >= 2, positive learning rate and positive active cell count are required")
    if args.active_per_supervised < 1 or min(args.rest_floor, args.active_floor) <= 0:
        parser.error("positive active ratio and displacement floors are required")
    out_existed = args.out.exists()
    try:
        train_pilot(args)
    except Exception as error:
        if not out_existed and args.out.is_dir():
            (args.out / "failure.json").write_text(
                json.dumps(
                    _encode(
                        {
                            "error": type(error).__name__,
                            "message": str(error),
                            "details": getattr(error, "details", None),
                        }
                    ),
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
        raise


if __name__ == "__main__":
    main()
