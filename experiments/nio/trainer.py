# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NIOTrainer (design chapter 3): the training loop of the neural optimizer on Newton objects.

A batch is one Newton model of W worlds from the scene source (chapter 4) with one :class:`SolverNIO` built for it
and released with it; the ``NIOOptimizer`` instance outlives the models through ``bind`` (decision 47). One update
is one iteration of one physical step: the solver's phases run with autograd on, the loss is built per world from
the flat energies, backward, one all-reduce of the gradients across the ranks, gradient clipping, and an AdamW step
when the gradient norm is finite. A physical step is the candidate perturbation, K iterations and
``_finalize_corners``; the guard fails a world whose energy is not finite or exceeds ``blowup_energy_factor`` times
its floor, freezes it for the rest of the step and resets it to the model's seeds at the step end. After H steps the
batch is replaced. Rank 0 validates on the scene source's held-out batches through ``SolverNIO.step``, keeps the
best checkpoint and writes the run record (``report.py``). Nothing here loops over bodies.
"""

from __future__ import annotations

import dataclasses
import math
import subprocess
import time
import weakref
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import warp as wp

from . import fields
from .jobs import Job, assign, growth_stage, sample_epoch_jobs
from .optimizer import NIOOptimizer
from .report import RunReport, build_epoch_record, selection_better, summarize_validation
from .solver import SolverNIO

Tensor = torch.Tensor

EPS32 = float(torch.finfo(torch.float32).eps)
R_SAMPLE = 0.5  # the contact sample radius in cells (contact.py:68), the floor's r = 0.5 h

__all__ = [
    "Batch",
    "NIOTrainConfig",
    "NIOTrainer",
    "Perturbation",
    "learning_rate",
    "world_energy",
    "world_floor",
    "world_maps",
]


def _tuples(value):
    if isinstance(value, list):
        return tuple(_tuples(v) for v in value)
    return value


@dataclass
class NIOTrainConfig:
    """The Trainer's configuration (chapter 3, 3.4): today's names and defaults where today has the field."""

    optimizer: str = ""  # registered NIOOptimizer name (2.3)
    optimizer_options: dict = field(default_factory=dict)
    seed: int = 73  # master seed of the job draws and the perturbation streams
    max_epochs: int = 400
    batches_per_epoch: int = 64  # jobs per epoch over all ranks
    growth_stages: tuple = ((1, 8), (2, 16), (4, 32), (8, 64), (16, 128), (32, 128))  # (K_max, H_max) per stage
    growth_stage_epochs: int = 2
    iteration_counts: tuple = (1, 2, 4, 8, 16, 32)
    budget_cap: int = 2048
    perturbation_probability: float = 0.5  # per body
    perturbation_rms: tuple = (0.01, 0.10)  # U(lo, hi) in units of the body's h
    energy_increase_weight: float = 1.0  # F16
    loss_scale_unit: str = "world"  # F13: "world" or "system"
    energy_floor_scale: float = 1.0
    blowup_energy_factor: float = 1.0e6  # guard: E_w > factor x floor_w fails the world
    failed_world: str = "reset"  # F14: "reset" or "inactive"
    pre_roll_max_steps: int = 150  # at the last growth stage; 0 = off
    pre_roll_iterations: int = 8
    learning_rate: float = 1e-4
    lr_final: float = 2.5e-5
    lr_schedule: str = "constant"  # "constant" or "cosine"
    schedule_start_epoch: int = 1
    schedule_epochs: int = 0  # 0 = max_epochs
    lr_warmup_updates: int = 0
    weight_decay: float = 1e-6
    gradient_clip_norm: float = 1.0
    validation_iterations: int = 8  # K_full = min(K_max, this); H_full = H_max of the stage
    checkpoint_interval: int = 20  # epoch_NNNN.pt every this many epochs
    checkpoint_minutes: float = 0.0  # latest.pt inside an epoch every this many minutes (a resume replays it); 0 = off
    log_every: int = 50
    updates_history_limit: int = 8192  # update rows kept in report.json

    def __post_init__(self):
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError(f"lr_schedule must be 'constant' or 'cosine', got {self.lr_schedule!r}")
        if self.loss_scale_unit not in ("world", "system"):
            raise ValueError(f"loss_scale_unit must be 'world' or 'system', got {self.loss_scale_unit!r}")
        if self.failed_world not in ("reset", "inactive"):
            raise ValueError(f"failed_world must be 'reset' or 'inactive', got {self.failed_world!r}")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> NIOTrainConfig:
        values = {k: (dict(v) if k == "optimizer_options" else _tuples(v)) for k, v in dict(d).items()}
        return cls(**values)


# ----------------------------------------------------------------------------------------------- functions


def learning_rate(epoch: int, updates_done: int, config: NIOTrainConfig) -> float:
    """The rate of an update (``train.py:47-92``): constant, or a cosine from ``learning_rate`` at
    ``schedule_start_epoch`` to ``lr_final`` over ``schedule_epochs`` epochs (``max_epochs`` when 0), times the
    linear warm-up over the run's first ``lr_warmup_updates`` updates (0.1 at update 0). The Trainer applies it at
    every epoch start and, during the warm-up, before every update (``train.py:301-305``)."""
    if config.lr_schedule == "constant":
        base = float(config.learning_rate)
    else:
        horizon = int(config.schedule_epochs or 0) or int(config.max_epochs)
        start = int(config.schedule_start_epoch or 1)
        if horizon <= 1:
            base = float(config.learning_rate)
        else:
            t = min(1.0, max(0.0, (epoch - start) / (horizon - 1)))
            base = config.lr_final + 0.5 * (config.learning_rate - config.lr_final) * (1 + math.cos(math.pi * t))
    warmup = int(config.lr_warmup_updates or 0)
    factor = 1.0 if warmup <= 0 or updates_done >= warmup else 0.1 + 0.9 * updates_done / warmup
    return base * factor


def world_maps(model) -> tuple[Tensor, Tensor]:
    """(hex_world [C], corner_world [N]) int64: the segment maps of the per-world sums (chapter 3, 3.5)."""
    nio = model.nio
    body_world = wp.to_torch(nio.body_world).long()
    return body_world[wp.to_torch(nio.hex_body).long()], body_world[wp.to_torch(nio.corner_body).long()]


def world_energy(
    cell_energy: Tensor, corner_energy: Tensor, hex_world: Tensor, corner_world: Tensor, world_count: int
) -> Tensor:
    """E [W]: one index_add of the cell energies by ``hex_world`` plus one of the corner energies by
    ``corner_world``; differentiable in the energies."""
    out = torch.zeros(int(world_count), dtype=cell_energy.dtype, device=cell_energy.device)
    return out.index_add(0, hex_world, cell_energy).index_add(0, corner_world, corner_energy)


def world_floor(model, dt: float, energy_floor_scale: float = 1.0) -> Tensor:
    """floor [W] float32 on the model's device: today's per-body floor (``units.py:61-68``) from the ``nio:body``
    columns, the model's contact stiffness and gravity, times ``energy_floor_scale``, summed per world."""
    nio = model.nio
    h = np.asarray(wp.to_torch(nio.body_h).cpu().numpy(), dtype=np.float64)
    rho = wp.to_torch(nio.body_density).cpu().numpy().astype(np.float64)
    mu = wp.to_torch(nio.body_k_mu).cpu().numpy().astype(np.float64)
    lam = wp.to_torch(nio.body_k_lambda).cpu().numpy().astype(np.float64)
    eta = wp.to_torch(nio.body_k_damp).cpu().numpy().astype(np.float64)
    cells = wp.to_torch(nio.body_hex_count).cpu().numpy().astype(np.float64)
    faces = wp.to_torch(nio.body_face_count).cpu().numpy().astype(np.float64)
    world = wp.to_torch(nio.body_world).cpu().numpy().astype(np.int64)
    gravity = np.asarray(model.gravity.numpy(), dtype=np.float64).reshape(-1, 3)
    g = np.linalg.norm(gravity[world], axis=1)
    volume = cells * h**3
    r = R_SAMPLE * h
    ke = float(model.soft_contact_ke)
    floor = (
        float(energy_floor_scale)
        * EPS32
        * (volume * (lam + 2.0 * mu + eta / dt + rho * h**2 / dt**2) + ke * r**2 * faces)
    )
    floor = np.maximum(floor, rho * volume * g * h)
    out = np.zeros(int(model.world_count), dtype=np.float64)
    np.add.at(out, world, floor)
    return torch.as_tensor(out, dtype=torch.float32, device=wp.device_to_torch(model.device))


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def _stream_seed(*keys: int) -> int:
    """The torch seed of a stream keyed by integers, as today's ``seeded_generator`` (``runner.py:55-58``)."""
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1, dtype=np.uint64)[0] >> 1)


# -------------------------------------------------------------------------------------------- perturbation


@dataclass
class _PerturbationCache:
    lattice: Tensor
    body: Tensor
    tables: list
    h: Tensor  # [B]
    free: Tensor  # [B] bool
    mass: Tensor  # [N]
    pinned: Tensor  # [N] bool
    body_count: int


class Perturbation:
    """The candidate perturbation of a physical step (chapter 3, 3.4; decision 43): today's candidate noise
    (``step.py:600-620``) on the chapter 1 tables. Per body a use flag with probability ``perturbation_probability``
    and an RMS U(lo, hi) times the body's h, the multiscale fields of all bodies from one generator
    (``fields.batched_multiscale_field``), pinned rows zero, the mass-weighted mean removed on free bodies, added to
    the corner positions in place. The lattice tables are built once per model."""

    def __init__(self, config: NIOTrainConfig):
        self.probability = float(config.perturbation_probability)
        self.lo, self.hi = (float(v) for v in config.perturbation_rms)
        self._cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    def _tables(self, model) -> _PerturbationCache:
        cache = self._cache.get(model)
        if cache is None:
            nio = model.nio
            device = wp.device_to_torch(model.device)
            lattice = wp.to_torch(nio.corner_lattice).long()
            body = wp.to_torch(nio.corner_body).long()
            shapes = wp.to_torch(nio.body_lattice_shape).long()
            cache = _PerturbationCache(
                lattice=lattice,
                body=body,
                tables=fields.batched_tables(lattice, body, shapes, device),
                h=wp.to_torch(nio.body_h),
                free=wp.to_torch(nio.body_free),
                mass=wp.to_torch(nio.corner_mass),
                pinned=wp.to_torch(nio.corner_inv_mass) == 0.0,
                body_count=int(shapes.shape[0]),
            )
            self._cache[model] = cache
        return cache

    def apply(self, model, corner_q: Tensor, generator: torch.Generator) -> None:
        c = self._tables(model)
        device, B = corner_q.device, c.body_count
        use = torch.rand(B, generator=generator, device=device) < self.probability  # step.py:608
        rng = torch.rand(B, generator=generator, device=device)  # step.py:609
        rms = self.lo + rng * (self.hi - self.lo)  # cells, step.py:612
        raw = fields.batched_multiscale_field(c.lattice, c.body, None, generator, device, tables=c.tables)
        noise = fields.rescale_per_body(raw, c.body, rms, B) * c.h[c.body, None]  # metres
        noise = noise.masked_fill(c.pinned[:, None], 0.0)
        mass = c.mass.to(noise.dtype)
        mean = torch.zeros(B, 3, dtype=noise.dtype, device=device).index_add_(0, c.body, mass[:, None] * noise)
        mean = (
            mean
            / torch.zeros(B, dtype=noise.dtype, device=device).index_add_(0, c.body, mass).clamp_min(1e-30)[:, None]
        )
        noise = torch.where(c.free[c.body, None], noise - mean[c.body], noise)  # step.py:614-617
        corner_q.add_(noise * use[c.body, None].to(noise.dtype))


# --------------------------------------------------------------------------------------------------- batch


@dataclass
class Batch:
    """The batch of the Trainer (chapter 3, 3.5): one model of W worlds, its solver and states, the per-world
    bookkeeping of the step."""

    job: Job
    model: object
    solver: SolverNIO
    state_in: object
    state_out: object
    dt: float
    world_count: int
    hex_world: Tensor  # [C]
    corner_world: Tensor  # [N]
    floor: Tensor  # [W]
    energy: Tensor  # [W]: E_before of the next iteration
    active: Tensor  # [W] bool
    failed: Tensor  # [W] bool
    steps: Tensor  # [W] int64: the manipulation clock
    generator: torch.Generator
    x0: Tensor | None = None  # [N, 3]: the iterate at the start of the current iteration
    E_after: Tensor | None = None  # [W]: the energy after the last iteration, detached
    k: int = 0
    h: int = 0


# ------------------------------------------------------------------------------------------------- trainer


class NIOTrainer:
    """The training loop of chapter 3.

    Args:
        scenes: The scene source (chapter 4): ``train(job, epoch)``, ``validation()``, ``prescribe(...)``.
        config: The :class:`NIOTrainConfig`.
        run_dir: Where ``checkpoints/`` and the run record go.
        rank, rank_count: This process's rank and the number of ranks; with more than one the caller has
            initialised ``torch.distributed`` and every rank runs the same configuration.
        device: The torch device; None = ``cuda:rank`` when CUDA is available, else the CPU.
        resume: A checkpoint to continue from: parameters, AdamW, epoch, updates done, best selection.
        init_from: A checkpoint whose parameters initialise the optimizer; everything else starts fresh.
    """

    def __init__(
        self,
        *,
        scenes,
        config: NIOTrainConfig,
        run_dir,
        rank: int = 0,
        rank_count: int = 1,
        device: torch.device | str | None = None,
        resume: str | None = None,
        init_from: str | None = None,
    ):
        self.scenes = scenes
        self.config = config
        self.run_dir = Path(run_dir)
        self.rank, self.rank_count = int(rank), int(rank_count)
        if self.rank_count > 1 and int(config.batches_per_epoch) < self.rank_count:
            raise ValueError(
                "batches_per_epoch must be at least rank_count: every rank needs a batch to create the optimizer"
            )
        if device is None:
            device = torch.device("cuda", self.rank) if torch.cuda.is_available() else torch.device("cpu")
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.optimizer: NIOOptimizer | None = None
        self.torch_optimizer: torch.optim.AdamW | None = None
        self.perturbation = Perturbation(config)
        self.epoch = 0
        self.start_epoch = 1
        self.updates_done = 0
        self.U = 0
        self.queue: deque = deque()
        self.batch: Batch | None = None
        self.best: dict | None = None
        self.lr = float(config.learning_rate)
        self.stage, self.K_max, self.H_max = growth_stage(1, config)
        self.last_loss = float("nan")
        self.loaded_batches = 0
        self._pending: tuple[str, dict] | None = None
        initialized_from = None
        if resume:
            ck = torch.load(resume, map_location="cpu", weights_only=False)
            self.start_epoch = int(ck["epoch"]) + 1
            self.updates_done = int(ck["updates_done"])
            self.best = ck.get("best_selection")
            self._pending = ("resume", ck)
            initialized_from = {
                "checkpoint": str(resume),
                "completed_epochs": int(ck["epoch"]),
                "best_selection": self.best,
            }
        elif init_from:
            ck = torch.load(init_from, map_location="cpu", weights_only=False)
            self._pending = ("init", ck)
            initialized_from = {"checkpoint": str(init_from), "parameters_only": True}
        self.report = (
            RunReport(self.run_dir, config, self.rank_count, git_sha(), initialized_from) if self.rank == 0 else None
        )
        if self.report is not None and resume:
            if (self.run_dir / "report.json").exists():
                import json

                self.report.restore_history(json.loads((self.run_dir / "report.json").read_text()))
            else:
                self.report.report["completed_updates"] = self.updates_done
            if self.best and self.report.report["best_selection"] is None:
                # the checkpoint's best enters the record of a fresh run directory (train.py:282-283)
                self.report.set_best_selection(self.best, int(self.best.get("epoch", self.start_epoch - 1)))
        self._reset_epoch_statistics()

    # ---------------------------------------------------------------------------------------------- the loop
    def train(self) -> dict | None:
        if self.report is not None:
            self.report.set_status("running", phase="training")
        for epoch in range(self.start_epoch, int(self.config.max_epochs) + 1):
            t_epoch = time.perf_counter()
            self._start_epoch(epoch)
            for _ in range(self.U):
                self._update()
            self._barrier()
            if self.rank == 0:
                validation = self._validate(epoch)
                self.report.log_epoch(self._epoch_record(epoch, validation, time.perf_counter() - t_epoch))
                self._save_checkpoint(self.run_dir / "checkpoints" / "latest.pt", epoch)
                if epoch % int(self.config.checkpoint_interval) == 0:
                    self._save_checkpoint(self.run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt", epoch)
            self._barrier()
        self._release_batch()
        if self.report is not None:
            self.report.set_status("completed", phase="done")
        return self.best

    def _start_epoch(self, epoch: int) -> None:
        """The jobs of the epoch, this rank's queue, the common update count U and the learning rate."""
        self.epoch = int(epoch)
        self._release_batch()
        jobs = sample_epoch_jobs(self.config.seed, self.epoch, self.config)
        queues, self.U = assign(jobs, self.rank_count)
        self.queue = deque(queues[self.rank])
        self.stage, self.K_max, self.H_max = growth_stage(self.epoch, self.config)
        self._set_learning_rate()
        self._reset_epoch_statistics()
        if self.report is not None:
            self.report.set_status("running", phase="training", epoch=self.epoch, regime=self._regime())

    def _set_learning_rate(self) -> None:
        """``learning_rate`` of (epoch, updates_done) into the AdamW groups (``train.py:287-289``)."""
        self.lr = learning_rate(self.epoch, self.updates_done, self.config)
        if self.torch_optimizer is not None:
            for group in self.torch_optimizer.param_groups:
                group["lr"] = self.lr

    def _reset_epoch_statistics(self) -> None:
        self.losses: list[float] = []
        self.grad_norms: list[float] = []
        self.skipped = 0
        self.resets = 0
        self.updates_in_epoch = 0
        self.pre_roll_steps: list[int] = []
        self._t_checkpoint = time.perf_counter()

    def _update(self) -> None:
        """One update (chapter 3, 3.6): one iteration of the batch, backward, all-reduce, clip, the gated step."""
        t0 = time.perf_counter()
        warmup = int(self.config.lr_warmup_updates or 0)
        if warmup > 0 and self.updates_done <= warmup:
            self._set_learning_rate()  # the warm-up is per update; the visit at updates_done == warmup restores the epoch's rate
        if self.batch is None:
            self._load_batch()
        loss = None
        if self.batch is not None:
            if self.batch.k == 0:
                self._begin_physical_step()
            loss = self._iteration()
            if loss.requires_grad:  # an iteration that used no parameter (every row pinned) has a zero gradient
                loss.backward()
        if self.rank_count > 1:
            self._all_reduce_gradients()
        gn = self._clip_and_step()
        if self.batch is not None:
            self._guard()
            self.batch.k += 1
            if self.batch.k == self.batch.job.K:
                self._end_physical_step()
            if self.batch.h == self.batch.job.H:
                self._release_batch()
        u = self.updates_in_epoch
        self.updates_done += 1
        self.updates_in_epoch += 1
        self.last_loss = float(loss.detach()) if loss is not None else float("nan")
        self.losses.append(self.last_loss)
        self.grad_norms.append(gn)
        if self.report is not None:
            if u % max(1, int(self.config.log_every)) == 0 or u == self.U - 1:  # train.py:384: the epoch's last too
                active = int(self.batch.active.sum()) if self.batch is not None else 0
                self.report.log_update(
                    self.epoch,
                    self.updates_done,
                    self.last_loss,
                    gn,
                    self.lr,
                    active,
                    self.resets,
                    self.skipped,
                    time.perf_counter() - t0,
                )
            minutes = float(self.config.checkpoint_minutes)
            if minutes > 0 and time.perf_counter() - self._t_checkpoint > 60.0 * minutes:
                # an in-epoch checkpoint carries epoch - 1, so a resume replays the epoch (train.py:338-342)
                self._save_checkpoint(self.run_dir / "checkpoints" / "latest.pt", self.epoch - 1)
                self._t_checkpoint = time.perf_counter()

    def _clip_and_step(self) -> float:
        """Gradient clipping and the AdamW step, skipped when the norm is not finite (``train.py:361-363``); the same
        decision on every rank, because the gradients are identical after the all-reduce."""
        if self.torch_optimizer is None:
            return 0.0
        params = self._trainable_parameters()
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        gn = torch.nn.utils.clip_grad_norm_(params, float(self.config.gradient_clip_norm))
        finite = bool(torch.isfinite(gn))
        if finite:
            self.torch_optimizer.step()
        else:
            self.skipped += 1
        self.torch_optimizer.zero_grad(set_to_none=True)
        return float(gn)

    def _trainable_parameters(self) -> list:
        """The parameters with ``requires_grad``: a frozen parameter gets no synthesised gradient and no decay."""
        return [p for p in self.optimizer.parameters() if p.requires_grad]

    def _all_reduce_gradients(self) -> None:
        """One coalesced all-reduce of the gradients, divided by the rank count; an idle rank sends zeros."""
        params = self._trainable_parameters()
        if not params:
            return
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        grads = [p.grad for p in params]
        if hasattr(torch.distributed, "all_reduce_coalesced"):
            torch.distributed.all_reduce_coalesced(grads, op=torch.distributed.ReduceOp.SUM)
        else:
            for g in grads:
                torch.distributed.all_reduce(g, op=torch.distributed.ReduceOp.SUM)
        for g in grads:
            g.div_(self.rank_count)

    def _barrier(self) -> None:
        if self.rank_count > 1:
            torch.distributed.barrier()

    # --------------------------------------------------------------------------------------------- the batch
    def _load_batch(self) -> None:
        """The next job of the queue as a batch; the first batch of the run creates the optimizer."""
        if not self.queue:
            return
        job = self.queue.popleft()
        model, dt = self.scenes.train(job, self.epoch)
        if self.optimizer is None:
            solver = SolverNIO(
                model,
                optimizer=self.config.optimizer,
                optimizer_options=dict(self.config.optimizer_options),
                iterations=job.K,
            )
            self.optimizer = solver.optimizer
            if self.rank_count > 1:
                for p in (
                    self.optimizer.parameters()
                ):  # the parameters of rank 0, once (3.5); the caches of bind stay the rank's own
                    torch.distributed.broadcast(p.data, src=0)
            params = list(self.optimizer.parameters())
            self.torch_optimizer = (
                torch.optim.AdamW(params, lr=self.lr, weight_decay=float(self.config.weight_decay)) if params else None
            )
            self._apply_pending_checkpoint()
            if self.report is not None:
                self.report.set_parameter_count(sum(p.numel() for p in params))
        else:
            solver = SolverNIO(model, optimizer=self.optimizer, iterations=job.K)
        state_in, state_out = model.state(), model.state()
        hex_world, corner_world = world_maps(model)
        W = int(model.world_count)
        generator = torch.Generator(device=self.device).manual_seed(
            _stream_seed(self.config.seed, job.seed, self.epoch)
        )
        self.batch = Batch(
            job=job,
            model=model,
            solver=solver,
            state_in=state_in,
            state_out=state_out,
            dt=float(dt),
            world_count=W,
            hex_world=hex_world,
            corner_world=corner_world,
            floor=world_floor(model, float(dt), float(self.config.energy_floor_scale)),
            energy=torch.zeros(W, device=self.device),
            active=torch.ones(W, dtype=torch.bool, device=self.device),
            failed=torch.zeros(W, dtype=torch.bool, device=self.device),
            steps=torch.zeros(W, dtype=torch.int64, device=self.device),
            generator=generator,
        )
        self.loaded_batches += 1
        if self.stage == len(self.config.growth_stages) - 1 and int(self.config.pre_roll_max_steps) > 0:
            self._pre_roll()

    def _release_batch(self) -> None:
        self.batch = None

    def _world_mask(self, failed: Tensor):
        """A reset mask of ``SolverNIO.reset``: [W + 1] with the global slot last, built on the device."""
        padded = torch.cat([failed, torch.zeros(1, dtype=torch.bool, device=failed.device)]).contiguous()
        return wp.from_torch(padded, dtype=wp.bool), padded

    def _pre_roll(self) -> None:
        """Inference-only physical steps before the training window (``runner.py:574-600``): n ~ U{0..max} from
        the batch's stream, the phases under no_grad with the optimizer in eval mode (``runner.py:583-586``) with
        ``pre_roll_iterations``, the guard and the reset per step; the optimizer's mode is restored afterwards."""
        b = self.batch
        n = int(
            torch.randint(0, int(self.config.pre_roll_max_steps) + 1, (1,), generator=b.generator, device=self.device)
        )
        self.pre_roll_steps.append(n)
        was_training = self.optimizer.training
        self.optimizer.eval()
        try:
            with torch.no_grad():
                for _ in range(n):
                    self.scenes.prescribe(b.model, b.state_in, b.steps + 1, b.dt)
                    b.solver._pre_initialization_detection(b.state_in, b.dt)
                    b.solver._initialize_corners(b.state_in, b.state_out, None, b.dt)
                    for i in range(int(self.config.pre_roll_iterations)):
                        b.solver._solve_corner_iteration(b.state_in, b.state_out, None, b.dt, clear_history=(i == 0))
                    b.solver._finalize_corners(b.state_out, b.dt)
                    b.state_in, b.state_out = b.state_out, b.state_in
                    energy = self._world_energy(wp.to_torch(b.state_in.nio.corner_q))
                    failed = ~(torch.isfinite(energy) & (energy <= float(self.config.blowup_energy_factor) * b.floor))
                    mask, _keep = self._world_mask(failed)
                    b.solver.reset(b.state_in, world_mask=mask)
                    b.steps = torch.where(failed, torch.zeros_like(b.steps), b.steps + 1)
        finally:
            self.optimizer.train(was_training)

    # ---------------------------------------------------------------------------------------- the step
    def _world_energy(self, positions: Tensor) -> Tensor:
        b = self.batch
        cell, corner = b.solver._evaluate_energy(positions)
        return world_energy(cell, corner, b.hex_world, b.corner_world, b.world_count)

    def _begin_physical_step(self) -> None:
        b = self.batch
        self.scenes.prescribe(b.model, b.state_in, b.steps + 1, b.dt)
        b.solver._pre_initialization_detection(b.state_in, b.dt)
        b.solver._initialize_corners(b.state_in, b.state_out, None, b.dt)
        q = wp.to_torch(b.state_out.nio.corner_q)
        with torch.no_grad():
            self.perturbation.apply(b.model, q, b.generator)
            b.energy = self._world_energy(q)

    def _iteration(self) -> Tensor:
        """One update's loss with its graph: the iteration of the solver with autograd on, the energy after it per
        world, the loss of the default branch of today's ``local_objective`` (``validation.py:73-80``)."""
        b = self.batch
        config = self.config
        q_view = wp.to_torch(b.state_out.nio.corner_q)
        with torch.no_grad():
            b.x0 = q_view.clone()
        d = b.solver._solve_corner_iteration(b.state_in, b.state_out, None, b.dt, clear_history=(b.k == 0))
        frozen = b.failed[b.corner_world]
        d = d.masked_fill(frozen[:, None], 0.0)  # no forward on a diverged state: a failed world stays on x0
        E_after = self._world_energy(b.x0 + d)
        with torch.no_grad():
            if config.loss_scale_unit == "system":
                scale = torch.maximum(b.energy.sum().abs(), b.floor.sum()).expand_as(b.energy)
            else:
                scale = torch.maximum(b.energy.abs(), b.floor)
        change = (E_after - b.energy) / scale
        loss_w = torch.asinh(E_after / scale) + float(config.energy_increase_weight) * torch.asinh(torch.relu(change))
        valid = b.active & torch.isfinite(E_after.detach())
        loss = torch.where(valid, loss_w, torch.zeros_like(loss_w)).sum() / valid.sum().clamp_min(1).to(loss_w.dtype)
        b.E_after = E_after.detach()
        return loss

    def _guard(self) -> None:
        """The guard per world (decision 45): finite and at most ``blowup_energy_factor`` x floor; a failed world
        leaves the loss and freezes on the start of the failed iteration for the rest of the step, and the optimizer
        drops its history at once (the solver already committed the rejected displacement); the solver's own reset of
        the world is the step end's."""
        b = self.batch
        E = b.E_after
        failed_now = b.active & ~(torch.isfinite(E) & (E <= float(self.config.blowup_energy_factor) * b.floor))
        b.active = b.active & ~failed_now
        b.failed = b.failed | failed_now
        with torch.no_grad():
            q_view = wp.to_torch(b.state_out.nio.corner_q)
            rows = b.failed[b.corner_world]
            q_view.copy_(torch.where(rows[:, None], b.x0, q_view))
            b.energy = torch.where(b.active, E, b.energy)
            mask, _keep = self._world_mask(failed_now)  # no host sync: a mask without a True entry clears nothing
            self.optimizer.reset(mask)

    def _end_physical_step(self) -> None:
        b = self.batch
        b.solver._finalize_corners(b.state_out, b.dt)
        b.state_in, b.state_out = b.state_out, b.state_in
        self.resets += int(b.failed.sum())
        if self.config.failed_world == "reset":
            mask, _keep = self._world_mask(b.failed)
            b.solver.reset(b.state_in, world_mask=mask)
            b.steps = torch.where(b.failed, torch.zeros_like(b.steps), b.steps + 1)
            b.active = torch.ones_like(b.active)
            b.failed = torch.zeros_like(b.failed)
        else:
            b.steps = b.steps + 1
            b.active = ~b.failed
        b.k = 0
        b.h += 1

    # ---------------------------------------------------------------------------------------- validation
    def _validate(self, epoch: int) -> dict:
        """Full-horizon validation on the scene source's held-out batches through ``SolverNIO.step`` (decision 49),
        the survivors under the training guard (decision 62), the selection and the best checkpoint."""
        config = self.config
        t0 = time.perf_counter()
        K_full, H_full = min(self.K_max, int(config.validation_iterations)), self.H_max
        samples = []
        if self.optimizer is not None:
            self.optimizer.eval()
        with torch.no_grad():
            for model, dt in self.scenes.validation():
                if self.optimizer is None:
                    solver = SolverNIO(
                        model,
                        optimizer=config.optimizer,
                        optimizer_options=dict(config.optimizer_options),
                        iterations=K_full,
                    )
                    self.optimizer = solver.optimizer
                else:
                    solver = SolverNIO(model, optimizer=self.optimizer, iterations=K_full)
                W = int(model.world_count)
                hex_world, corner_world = world_maps(model)
                floor = world_floor(model, float(dt), float(config.energy_floor_scale))
                state_in, state_out = model.state(), model.state()
                alive = torch.ones(W, dtype=torch.bool, device=self.device)
                steps = torch.zeros(W, dtype=torch.int64, device=self.device)
                energy = torch.zeros(W, device=self.device)
                for _ in range(H_full):
                    self.scenes.prescribe(model, state_in, steps + 1, dt)
                    solver.step(state_in, state_out, None, None, dt)
                    state_in, state_out = state_out, state_in
                    steps += 1
                    cell, corner = solver._evaluate_energy(wp.to_torch(state_in.nio.corner_q))
                    energy = world_energy(cell, corner, hex_world, corner_world, W)
                    alive = alive & torch.isfinite(energy) & (energy <= float(config.blowup_energy_factor) * floor)
                forces = solver._evaluate_forces(wp.to_torch(state_in.nio.corner_q))
                free = ~wp.to_torch(solver.pinned)
                norms = forces.norm(dim=1) * free.to(forces.dtype)
                total = torch.zeros(W, device=self.device).index_add(0, corner_world, norms)
                count = (
                    torch.zeros(W, device=self.device).index_add(0, corner_world, free.to(norms.dtype)).clamp_min(1.0)
                )
                rows = zip((total / count).tolist(), alive.tolist(), energy.tolist(), strict=True)
                samples += [
                    {
                        "seed": len(samples) + i,
                        "survived": bool(s),
                        "physical_records": [
                            {"residual_n": r, "energy_joule": e, "penetration_r": None, "inverted_cells": None}
                        ],
                    }
                    for i, (r, s, e) in enumerate(rows)
                ]
        if self.optimizer is not None:
            self.optimizer.train()
            if self.batch is not None:
                self.optimizer.bind(self.batch.solver)
        summary = summarize_validation(samples, K_full, H_full, time.perf_counter() - t0)
        candidate = {
            "metric": summary["selection"]["metric"],
            "eligible": summary["selection"]["eligible"],
            "epoch": int(epoch),
        }
        if selection_better(candidate, self.best):
            self.best = {**candidate, "iterations": K_full, "physical_steps": H_full}
            if self.report is not None:
                self.report.set_best_selection(summary, epoch)
            self._save_checkpoint(self.run_dir / "checkpoints" / "best_validation.pt", epoch)
        return summary

    # ---------------------------------------------------------------------------------------- the record
    def _regime(self) -> dict:
        return {"stage": self.stage, "k_max": self.K_max, "h_max": self.H_max, "updates": self.U}

    def _epoch_record(self, epoch: int, validation: dict, seconds: float) -> dict:
        finite = [v for v in self.losses if math.isfinite(v)]
        norms = [v for v in self.grad_norms if math.isfinite(v)]
        regime = self._regime()
        regime["pre_roll_steps_mean"] = float(np.mean(self.pre_roll_steps)) if self.pre_roll_steps else None
        regime["device_memory_gb"] = (
            float(torch.cuda.memory_allocated(self.device)) / 1e9 if self.device.type == "cuda" else None
        )
        return build_epoch_record(
            epoch=epoch,
            loss=float(np.mean(finite)) if finite else None,
            updates=self.updates_in_epoch,
            skipped=self.skipped,
            seconds=seconds,
            lr=self.lr,
            grad_norm_mean=float(np.mean(norms)) if norms else None,
            grad_norm_max=float(np.max(norms)) if norms else None,
            resets=self.resets,
            regime=regime,
            available_K=[int(k) for k in self.config.iteration_counts if k <= self.K_max],
            available_H=[self.H_max],
            validation=validation,
        )

    # ---------------------------------------------------------------------------------------- checkpoints
    def _save_checkpoint(self, path: Path, epoch: int) -> None:
        if self.optimizer is None:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "optimizer_state": self.optimizer.state_dict(),
                "torch_optimizer_state": self.torch_optimizer.state_dict() if self.torch_optimizer is not None else {},
                "epoch": int(epoch),
                "updates_done": int(self.updates_done),
                "best_selection": self.best,
                "config": self.config.to_dict(),
                "git_sha": git_sha(),
            },
            tmp,
        )
        tmp.replace(path)

    def _apply_pending_checkpoint(self) -> None:
        """The parameters (and with ``resume`` the AdamW state) of the checkpoint given at construction, once the
        optimizer exists."""
        if self._pending is None:
            return
        mode, ck = self._pending
        self._pending = None
        self.optimizer.load_state_dict(ck["optimizer_state"])
        if mode == "resume" and self.torch_optimizer is not None and ck.get("torch_optimizer_state"):
            self.torch_optimizer.load_state_dict(ck["torch_optimizer_state"])
            for group in self.torch_optimizer.param_groups:
                group["lr"] = self.lr
