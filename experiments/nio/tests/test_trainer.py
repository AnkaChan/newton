# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NIOTrainer (design chapter 3): the loop, the batch, the physical step, the loss and guard, checkpoints,
validation, the run record and the multi-rank all-reduce, on a toy scene source and test optimizers."""

import json
import math
import socket
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import warp as wp

import newton
from experiments.lido.units import material_from_si
from experiments.nio import HexMesh, ModelBuilderNIO, NIOOptimizer, SolverNIO
from experiments.nio import report as rep
from experiments.nio.jobs import assign, sample_epoch_jobs
from experiments.nio.trainer import (
    NIOTrainConfig,
    NIOTrainer,
    Perturbation,
    learning_rate,
    world_energy,
    world_floor,
    world_maps,
)

H, DT = 0.05, 1.0 / 60.0
RHO, K_MU, K_LAMBDA, K_DAMP = 1000.0, 1.0e4, 2.0e4, 0.5
CELLS = (2, 2, 3)


def device():
    return "cuda:0" if wp.get_cuda_device_count() > 0 else "cpu"


def np_of(a):
    return a.numpy() if hasattr(a, "numpy") else np.asarray(a)


class BoxSource:
    """A toy scene source: W worlds of one box each (the bottom face pinned unless ``free``), a kick velocity,
    deterministic in (job.seed, epoch). ``validation()`` gives one batch; nothing is manipulated."""

    def __init__(self, device, worlds=2, free=False, pin_all=False, cells=CELLS):
        self.device, self.worlds, self.free = device, int(worlds), bool(free)
        self.pin_all, self.cells = bool(pin_all), tuple(cells)
        self.builds = 0

    def _model(self, seed):
        rng = np.random.default_rng(seed)
        b = ModelBuilderNIO(up_axis=newton.Axis.Y, gravity=(0.0, -9.81, 0.0))
        for w in range(self.worlds):
            b.begin_world()
            mesh = HexMesh.create_box(self.cells, H)
            body = b.add_nio_body(
                pos=(0.3 * w, 0.0, 0.0),
                rot=(0.0, 0.0, 0.0, 1.0),
                scale=1.0,
                vel=tuple(float(v) for v in 0.2 * rng.standard_normal(3)),
                mesh=mesh,
                density=RHO,
                k_mu=K_MU,
                k_lambda=K_LAMBDA,
                k_damp=K_DAMP,
            )
            if self.pin_all:
                b.pin_corners(body, mesh.corner_lattice[:, 1] >= 0)
            elif not self.free:
                b.pin_corners(body, mesh.corner_lattice[:, 1] == 0)
            b.add_ground_plane(label=f"ground_w{w}")
            b.end_world()
        model = b.finalize(device=self.device)
        model.soft_contact_ke = 500.0
        model.soft_contact_kd = 1.0
        model.soft_contact_mu = 0.4
        self.builds += 1
        return model, DT

    def train(self, job, epoch):
        return self._model(1000 * int(epoch) + int(job.seed))

    def validation(self):
        return [self._model(999_999)]

    def prescribe(self, model, state, steps, dt):
        return None


@NIOOptimizer.register("test_relax")
class RelaxOptimizer(NIOOptimizer):
    """d = alpha (inertia - corner_q) on the free rows, alpha learnable: the training signal of the tests."""

    def __init__(self, solver, *, alpha=0.3, **options):
        super().__init__(solver, **options)
        self.alpha = torch.nn.Parameter(torch.tensor(float(alpha)))
        self.free = None

    def bind(self, solver):
        super().bind(solver)
        self.free = (~wp.to_torch(solver.pinned))[:, None]
        self.any_free = bool(self.free.any())  # an all-pinned model: a constant zero displacement without a graph
        if self.alpha.device != self.free.device:
            self.alpha.data = self.alpha.data.to(self.free.device)

    def iterate(self, data, clear_history):
        if not self.any_free:
            return torch.zeros_like(data.corner_q)
        return (self.alpha * (data.inertia - data.corner_q)).masked_fill(~self.free, 0.0)


@NIOOptimizer.register("test_blow")
class BlowOptimizer(RelaxOptimizer):
    """The relax step, but the rows of world ``blow_world`` get a huge displacement at the first iteration of the
    first physical step: a finite energy far above the floor, which the guard must catch."""

    def __init__(self, solver, *, blow_world=1, **options):
        super().__init__(solver, **options)
        self.blow_world = int(blow_world)
        self.calls = 0

    def bind(self, solver):
        super().bind(solver)
        self.world = wp.to_torch(solver.corner_world).long()
        self.calls = 0

    def iterate(self, data, clear_history):
        d = super().iterate(data, clear_history)
        self.calls += 1
        if self.calls == 1:
            blow = (self.world == self.blow_world)[:, None] & self.free
            d = torch.where(blow, torch.full_like(d, 1.0e3), d)
        return d


@NIOOptimizer.register("test_blow_history")
class HistoryOptimizer(BlowOptimizer):
    """The blow optimizer with a history: ``commit`` keeps the applied displacement, ``reset`` clears it per world."""

    def bind(self, solver):
        super().bind(solver)
        self.history = torch.zeros(self.world.shape[0], 3, device=self.world.device)

    def commit(self, displacement):
        self.history = displacement.detach().clone()

    def reset(self, world_mask):
        if world_mask is None or int(world_mask.shape[0]) == 0:
            self.history = torch.zeros_like(self.history)
            return
        rows = wp.to_torch(world_mask).bool()[:-1][self.world]
        self.history = self.history.masked_fill(rows[:, None], 0.0)


@NIOOptimizer.register("test_relax_frozen")
class FrozenOptimizer(RelaxOptimizer):
    """The relax step plus a frozen parameter (``requires_grad`` False) that no update may touch."""

    def __init__(self, solver, **options):
        super().__init__(solver, **options)
        self.frozen = torch.nn.Parameter(torch.tensor(2.0), requires_grad=False)

    def bind(self, solver):
        super().bind(solver)
        if self.frozen.device != self.free.device:
            self.frozen.data = self.frozen.data.to(self.free.device)


@NIOOptimizer.register("test_relax_buffer")
class BufferOptimizer(RelaxOptimizer):
    """The relax step with the free mask also registered as a non-persistent buffer: a cache of ``bind`` that
    belongs to the rank's own model and to no state dict."""

    def __init__(self, solver, **options):
        super().__init__(solver, **options)
        self.register_buffer("free_mask", None, persistent=False)

    def bind(self, solver):
        super().bind(solver)
        self.free_mask = self.free.clone()


@NIOOptimizer.register("test_relax_modes")
class ModeOptimizer(RelaxOptimizer):
    """The relax step that records ``self.training`` at every iteration."""

    def __init__(self, solver, **options):
        super().__init__(solver, **options)
        self.modes = []

    def iterate(self, data, clear_history):
        self.modes.append(bool(self.training))
        return super().iterate(data, clear_history)


def tiny_config(**over) -> NIOTrainConfig:
    base = {
        "optimizer": "test_relax",
        "seed": 3,
        "max_epochs": 1,
        "batches_per_epoch": 1,
        "growth_stages": ((2, 2),),
        "growth_stage_epochs": 1,
        "iteration_counts": (2,),  # K = 2 always; H ~ U{1..H_max} as today
        "pre_roll_max_steps": 0,
        "learning_rate": 0.05,
        "validation_iterations": 2,
        "checkpoint_interval": 1,
        "log_every": 1,
    }
    base.update(over)
    return NIOTrainConfig(**base)


def trainer_for(source, config, run_dir, **kw) -> NIOTrainer:
    return NIOTrainer(scenes=source, config=config, run_dir=run_dir, device=torch.device(device()), **kw)


class TestFunctions(unittest.TestCase):
    def test_learning_rate_is_constant_or_cosine_times_the_warm_up(self):
        c = tiny_config(learning_rate=1e-3, lr_final=1e-4, lr_warmup_updates=10)
        self.assertAlmostEqual(learning_rate(1, 0, c), 1e-4)  # 0.1 at update 0
        self.assertAlmostEqual(learning_rate(1, 5, c), 0.55e-3)
        self.assertAlmostEqual(learning_rate(7, 10, c), 1e-3)
        cos = tiny_config(
            learning_rate=1e-3, lr_final=1e-4, lr_schedule="cosine", schedule_start_epoch=2, schedule_epochs=5
        )
        self.assertAlmostEqual(learning_rate(1, 100, cos), 1e-3)
        self.assertAlmostEqual(learning_rate(2, 100, cos), 1e-3)
        self.assertAlmostEqual(learning_rate(4, 100, cos), 0.55e-3)  # halfway through the 4 intervals
        self.assertAlmostEqual(learning_rate(6, 100, cos), 1e-4)
        self.assertAlmostEqual(learning_rate(60, 100, cos), 1e-4)
        with self.assertRaises(ValueError):
            tiny_config(lr_schedule="linear")

    def test_world_maps_and_energy_are_the_per_world_sums(self):
        model, dt = BoxSource(device(), worlds=3)._model(1)
        solver = SolverNIO(model, optimizer="test_relax", iterations=1)
        hex_world, corner_world = world_maps(model)
        self.assertEqual(hex_world.shape[0], int(model.custom_frequency_counts["nio:hex"]))
        self.assertEqual(sorted(set(hex_world.tolist())), [0, 1, 2])
        state_in, state_out = model.state(), model.state()
        solver._pre_initialization_detection(state_in, dt)
        solver._initialize_corners(state_in, state_out, None, dt)
        q = wp.to_torch(state_out.nio.corner_q)
        cell, corner = solver._evaluate_energy(q + 0.01)
        E = world_energy(cell, corner, hex_world, corner_world, 3)
        self.assertEqual(E.shape, (3,))
        for w in range(3):
            expected = float(cell[hex_world == w].sum() + corner[corner_world == w].sum())
            self.assertAlmostEqual(float(E[w]), expected, places=4)
        self.assertAlmostEqual(float(E.sum()), float(cell.sum() + corner.sum()), places=3)

    def test_world_floor_is_the_legacy_floor_summed_per_world(self):
        model, dt = BoxSource(device(), worlds=2)._model(2)
        floor = world_floor(model, dt, energy_floor_scale=2.0)
        self.assertEqual(floor.shape, (2,))
        mu, lam = K_MU, K_LAMBDA
        E = mu * (3 * lam + 2 * mu) / (lam + mu)
        nu = lam / (2 * (lam + mu))
        cells = int(np.prod(CELLS))
        faces = int(model.custom_frequency_counts["nio:face"]) // 2
        ke = model.soft_contact_ke
        legacy = material_from_si(
            E=E,
            nu=nu,
            rho=RHO,
            eta=K_DAMP,
            gravity=(0.0, -9.81, 0.0),
            h=H,
            dt=dt,
            cell_count=cells,
            sample_count=faces,
            kappa=ke / (E * H),
            beta=model.soft_contact_kd / (ke * dt),
            mu_f=model.soft_contact_mu,
            floor_scale=2.0,
            physical_floor=True,
        )
        np.testing.assert_allclose(floor.cpu().numpy(), [legacy.si[0]["floor"]] * 2, rtol=1e-5)

    def test_perturbation_is_per_body_with_the_rms_and_the_pinned_rows_zero(self):
        config = tiny_config(perturbation_probability=1.0, perturbation_rms=(0.02, 0.05))
        model, _dt = BoxSource(device(), worlds=3)._model(4)
        perturbation = Perturbation(config)
        q0 = wp.to_torch(model.nio.corner_q).clone()
        q = q0.clone()
        gen = torch.Generator(device=q.device).manual_seed(9)
        perturbation.apply(model, q, gen)
        d = q - q0
        pinned = wp.to_torch(model.nio.corner_inv_mass) == 0.0
        body = wp.to_torch(model.nio.corner_body).long()
        self.assertTrue(bool((d[pinned] == 0).all()))
        for b in range(3):
            rows = (body == b) & ~pinned
            rms = d[rows].double().pow(2).sum(-1).mean().sqrt()
            self.assertGreater(float(rms), 0.0)
            self.assertLessEqual(float(rms), 0.05 * H * 1.0001)
        # the same stream gives the same field, a different one another
        q1 = q0.clone()
        perturbation.apply(model, q1, torch.Generator(device=q.device).manual_seed(9))
        torch.testing.assert_close(q1, q)
        q2 = q0.clone()
        perturbation.apply(model, q2, torch.Generator(device=q.device).manual_seed(10))
        self.assertFalse(torch.allclose(q2, q))
        # probability 0: nothing moves
        q3 = q0.clone()
        Perturbation(tiny_config(perturbation_probability=0.0)).apply(
            model, q3, torch.Generator(device=q.device).manual_seed(9)
        )
        torch.testing.assert_close(q3, q0)

    def test_perturbation_keeps_the_centroid_of_a_free_body(self):
        config = tiny_config(perturbation_probability=1.0)
        model, _dt = BoxSource(device(), worlds=2, free=True)._model(5)
        q0 = wp.to_torch(model.nio.corner_q).clone()
        q = q0.clone()
        Perturbation(config).apply(model, q, torch.Generator(device=q.device).manual_seed(1))
        mass = wp.to_torch(model.nio.corner_mass)
        body = wp.to_torch(model.nio.corner_body).long()
        d = q - q0
        for b in range(2):
            rows = body == b
            shift = (mass[rows, None] * d[rows]).sum(0) / mass[rows].sum()
            np.testing.assert_allclose(shift.cpu().numpy(), 0.0, atol=1e-6)
            self.assertGreater(float(d[rows].abs().max()), 0.0)

    def test_perturbation_of_a_one_cell_body_is_finite(self):
        # Astra, PR #9 (4462115726): a (1, 1, 1) body has no octave; its field is zero, never NaN
        model, _dt = BoxSource(device(), worlds=2, cells=(1, 1, 1))._model(6)
        q0 = wp.to_torch(model.nio.corner_q).clone()
        for probability in (0.0, 1.0):
            q = q0.clone()
            Perturbation(tiny_config(perturbation_probability=probability)).apply(
                model, q, torch.Generator(device=q.device).manual_seed(3)
            )
            self.assertTrue(bool(torch.isfinite(q).all()))
            torch.testing.assert_close(q, q0)

    def test_validation_summary_and_best_record_have_the_legacy_shape(self):
        # Astra, PR #9 (4462115750): the run record keeps today's keys (decision 63) plus the skipped column
        from experiments.lido import report as legacy

        def sample(seed, survived, residual, energy):
            record = {"residual_n": residual, "energy_joule": energy, "penetration_r": None, "inverted_cells": None}
            return {"seed": seed, "survived": survived, "physical_records": [record]}

        samples = [sample(0, True, 1.0, 2.0), sample(1, False, 5.0, float("nan")), sample(2, True, 3.0, 4.0)]
        mine = rep.summarize_validation(samples, 2, 3, 1.5)
        theirs = legacy.summarize_full_horizon(samples, 2, 3, 1.5)
        self.assertEqual(set(mine), set(theirs))
        for key in sorted(theirs):
            self.assertEqual(mine[key], theirs[key], key)
        self.assertEqual(rep.best_record(mine, 4, 17), legacy._best_record(theirs, 4, "full_horizon", 17))
        self.assertEqual(rep.EPOCH_COLUMNS, (*legacy.EPOCH_COLUMNS, "skipped"))


class TestTrainerLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_one_update_trains_the_parameter_and_counts(self):
        source = BoxSource(device(), worlds=2)
        trainer = trainer_for(source, tiny_config(), self.run_dir)
        trainer._start_epoch(1)
        job = trainer.queue[0]
        self.assertEqual((job.K, trainer.U), (2, job.K * job.H))
        self.assertEqual(len(trainer.queue), 1)
        trainer._update()
        batch = trainer.batch
        self.assertIsNotNone(batch)
        self.assertEqual(trainer.updates_done, 1)
        self.assertEqual((batch.k, batch.h), (1, 0))
        alpha = float(trainer.optimizer.alpha.detach())
        self.assertNotAlmostEqual(alpha, 0.3)
        self.assertTrue(math.isfinite(trainer.last_loss))
        self.assertTrue(bool(batch.active.all()))
        self.assertEqual(batch.steps.tolist(), [0, 0])
        trainer._update()  # the second iteration ends the physical step
        self.assertEqual((batch.k, batch.h), (0, 1))
        self.assertEqual(batch.steps.tolist(), [1, 1])
        for _ in range(job.K * (job.H - 1)):
            trainer._update()
        self.assertIsNone(trainer.batch)  # H steps done: the batch is released, the queue is empty
        self.assertEqual(trainer.updates_done, job.K * job.H)
        self.assertEqual(source.builds, 1)

    def test_guard_freezes_the_failed_world_and_resets_it_at_the_step_end(self):
        source = BoxSource(device(), worlds=2)
        config = tiny_config(optimizer="test_blow", optimizer_options={"blow_world": 1}, blowup_energy_factor=1.0e3)
        trainer = trainer_for(source, config, self.run_dir)
        trainer._start_epoch(1)
        trainer._update()
        batch = trainer.batch
        self.assertEqual(batch.active.tolist(), [True, False])
        self.assertEqual(batch.failed.tolist(), [False, True])
        self.assertTrue(math.isfinite(trainer.last_loss))
        world = wp.to_torch(batch.solver.corner_world).long()
        q = wp.to_torch(batch.state_out.nio.corner_q)
        torch.testing.assert_close(q[world == 1], batch.x0[world == 1])  # frozen on the start of the failed iteration
        seeds = wp.to_torch(batch.model.nio.corner_q)
        free0 = (world == 0) & ~wp.to_torch(batch.solver.pinned)
        self.assertGreater(float((q[free0] - seeds[free0]).abs().max()), 0.0)
        trainer._update()  # the second iteration ends the physical step (the batch object outlives a release)
        self.assertEqual((batch.k, batch.h), (0, 1))
        self.assertEqual(batch.active.tolist(), [True, True])
        self.assertEqual(batch.failed.tolist(), [False, False])
        self.assertEqual(batch.steps.tolist(), [1, 0])  # the reset world restarts its clock
        q = wp.to_torch(batch.state_in.nio.corner_q)
        torch.testing.assert_close(q[world == 1], seeds[world == 1])  # back on the model's seeds
        self.assertEqual(trainer.resets, 1)

    def test_a_failed_world_drops_its_optimizer_history_at_once(self):
        # Astra, PR #9 (4462115733): the rejected displacement must not stay in the history of a frozen world
        source = BoxSource(device(), worlds=2)
        config = tiny_config(
            optimizer="test_blow_history",
            optimizer_options={"blow_world": 1},
            blowup_energy_factor=1.0e3,
            perturbation_probability=1.0,  # the relax step of the healthy world is nonzero only off the inertia
        )
        trainer = trainer_for(source, config, self.run_dir)
        trainer._start_epoch(1)
        trainer._update()
        batch = trainer.batch
        self.assertEqual(batch.failed.tolist(), [False, True])
        world = wp.to_torch(batch.solver.corner_world).long()
        history = trainer.optimizer.history
        self.assertEqual(float(history[world == 1].abs().max()), 0.0)
        self.assertGreater(float(history[world == 0].abs().max()), 0.0)

    def test_an_all_pinned_batch_completes_the_update_without_a_graph(self):
        # Astra, PR #9 (4462115701): a displacement that uses no parameter gives a zero gradient, not a crash
        source = BoxSource(device(), worlds=2, pin_all=True)
        trainer = trainer_for(source, tiny_config(), self.run_dir)
        trainer._start_epoch(1)
        trainer._update()
        self.assertEqual((trainer.updates_done, trainer.skipped), (1, 0))
        self.assertTrue(math.isfinite(trainer.last_loss))
        self.assertAlmostEqual(float(trainer.optimizer.alpha.detach()), 0.3, places=6)

    def test_warm_up_rate_changes_at_every_update(self):
        # Astra, PR #9 (4462115713): the warm-up factor is per update, as train.py:301-305
        source = BoxSource(device(), worlds=2)
        config = tiny_config(learning_rate=0.05, lr_warmup_updates=3, growth_stages=((2, 2),))
        trainer = trainer_for(source, config, self.run_dir)
        trainer._start_epoch(1)
        rates, groups = [], []
        for _ in range(4):
            trainer._update()
            rates.append(trainer.lr)
            groups.append(trainer.torch_optimizer.param_groups[0]["lr"])
        np.testing.assert_allclose(rates, [0.005, 0.02, 0.035, 0.05], rtol=1e-6)
        np.testing.assert_allclose(groups, [0.005, 0.02, 0.035, 0.05], rtol=1e-6)

    def test_frozen_parameters_survive_the_update(self):
        # Astra, PR #9 (4462115719): a parameter without requires_grad gets no synthesised gradient, no decay
        source = BoxSource(device(), worlds=2)
        config = tiny_config(optimizer="test_relax_frozen", weight_decay=0.2)
        trainer = trainer_for(source, config, self.run_dir)
        trainer._start_epoch(1)
        trainer._update()
        self.assertEqual(float(trainer.optimizer.frozen), 2.0)
        self.assertNotAlmostEqual(float(trainer.optimizer.alpha.detach()), 0.3)

    def test_pre_roll_runs_in_evaluation_mode_and_restores_training(self):
        # Astra, PR #9 (4462115738): the pre-roll is inference, in eval mode as runner.py:583-586
        source = BoxSource(device(), worlds=2)
        config = tiny_config(optimizer="test_relax_modes", pre_roll_max_steps=4, pre_roll_iterations=2)
        trainer = trainer_for(source, config, self.run_dir)
        trainer._start_epoch(1)
        trainer._load_batch()  # the pre-roll of the last growth stage runs here
        optimizer = trainer.optimizer
        while trainer.pre_roll_steps[-1] == 0:  # n ~ U{0..4}: draw until a step runs
            optimizer.modes.clear()
            trainer._pre_roll()
        self.assertTrue(optimizer.modes)
        self.assertFalse(any(optimizer.modes))
        self.assertTrue(optimizer.training)

    def test_resume_into_a_fresh_directory_keeps_the_best_selection_in_the_report(self):
        # Astra, PR #9 (4462115755): the report starts from the checkpoint's best, as train.py:282-283
        source = BoxSource(device(), worlds=2)
        config = tiny_config(max_epochs=1)
        trainer_for(source, config, self.run_dir).train()
        latest = self.run_dir / "checkpoints" / "latest.pt"
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        with tempfile.TemporaryDirectory() as fresh:
            resumed = trainer_for(source, config, fresh, resume=str(latest))
            best = resumed.report.report["best_selection"]
        self.assertIsNotNone(best)
        self.assertEqual(best["epoch"], ck["best_selection"]["epoch"])
        self.assertEqual(best["metric"], ck["best_selection"]["metric"])

    def test_train_validates_checkpoints_and_reports(self):
        source = BoxSource(device(), worlds=2)
        config = tiny_config(
            max_epochs=2, growth_stages=((1, 1), (2, 2)), iteration_counts=(1, 2), batches_per_epoch=2, log_every=50
        )
        trainer = trainer_for(source, config, self.run_dir)
        trainer.train()
        self.assertEqual(trainer.epoch, 2)
        expected_updates = sum(assign(sample_epoch_jobs(config.seed, e, config), 1)[1] for e in (1, 2))
        self.assertEqual(trainer.updates_done, expected_updates)
        for name in ("latest.pt", "epoch_0001.pt", "epoch_0002.pt", "best_validation.pt"):
            self.assertTrue((self.run_dir / "checkpoints" / name).exists(), name)
        for name in ("report.json", "progress.json", "epochs.csv"):
            self.assertTrue((self.run_dir / name).exists(), name)
        report = json.loads((self.run_dir / "report.json").read_text())
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["completed_epochs"], 2)
        self.assertEqual(report["completed_updates"], expected_updates)
        self.assertEqual(report["rank_count"], 1)
        self.assertEqual(len(report["epochs"]), 2)
        epoch = report["epochs"][-1]
        self.assertEqual(epoch["regime"]["k_max"], 2)
        self.assertEqual(epoch["validation"]["physical_steps"], 2)
        self.assertEqual(epoch["validation"]["sample_count"], 2)
        self.assertIn("skipped", epoch)
        self.assertIn("skipped", report["updates"][-1])
        self.assertIsNotNone(report["best_selection"])
        self.assertTrue(math.isfinite(report["best_selection"]["metric"]))
        self.assertTrue(report["best_selection"]["eligible"])
        # per-epoch counts, the last update of every epoch logged, the best record's updates current (Astra, PR #9)
        per_epoch = [assign(sample_epoch_jobs(config.seed, e, config), 1)[1] for e in (1, 2)]
        self.assertEqual([e["updates"] for e in report["epochs"]], per_epoch)
        self.assertEqual([e["query_count"] for e in report["epochs"]], per_epoch)
        self.assertEqual(
            [row["update"] for row in report["updates"]],
            sorted({1, per_epoch[0]} | {per_epoch[0] + 1, expected_updates}),
        )
        best_epoch = int(report["best_selection"]["epoch"])
        self.assertEqual(report["best_selection"]["completed_updates"], sum(per_epoch[:best_epoch]))
        csv_lines = (self.run_dir / "epochs.csv").read_text().strip().splitlines()
        self.assertEqual(len(csv_lines), 3)
        self.assertEqual(csv_lines[0].split(",")[-1], "skipped")
        ck = torch.load(self.run_dir / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
        self.assertEqual(ck["epoch"], 2)
        self.assertEqual(ck["updates_done"], expected_updates)
        self.assertEqual(
            set(ck),
            {
                "optimizer_state",
                "torch_optimizer_state",
                "epoch",
                "updates_done",
                "best_selection",
                "config",
                "git_sha",
            },
        )
        self.assertEqual(NIOTrainConfig.from_dict(ck["config"]), config)
        self.assertEqual(source.builds, 2 + 2 + 2)  # four training batches, one validation batch per epoch

    def test_resume_continues_and_init_from_takes_the_parameters_only(self):
        source = BoxSource(device(), worlds=2)
        config = tiny_config(max_epochs=1)
        trainer_for(source, config, self.run_dir).train()
        latest = self.run_dir / "checkpoints" / "latest.pt"
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        resumed = trainer_for(source, config, self.run_dir, resume=str(latest))
        self.assertEqual(resumed.start_epoch, 2)
        self.assertEqual(resumed.updates_done, ck["updates_done"])
        self.assertEqual(resumed.best, ck["best_selection"])
        resumed._start_epoch(2)
        resumed._load_batch()
        self.assertAlmostEqual(float(resumed.optimizer.alpha.detach()), float(ck["optimizer_state"]["alpha"]))
        self.assertEqual(
            resumed.torch_optimizer.state_dict()["state"].keys(), ck["torch_optimizer_state"]["state"].keys()
        )
        fresh = trainer_for(source, config, self.run_dir, init_from=str(latest))
        self.assertEqual((fresh.start_epoch, fresh.updates_done, fresh.best), (1, 0, None))
        fresh._start_epoch(1)
        fresh._load_batch()
        self.assertAlmostEqual(float(fresh.optimizer.alpha.detach()), float(ck["optimizer_state"]["alpha"]))
        self.assertEqual(len(fresh.torch_optimizer.state_dict()["state"]), 0)

    def test_in_epoch_checkpoint_replays_the_epoch(self):
        source = BoxSource(device(), worlds=2)
        config = tiny_config(checkpoint_minutes=1e-9)
        trainer = trainer_for(source, config, self.run_dir)
        trainer._start_epoch(1)
        trainer._update()
        ck = torch.load(self.run_dir / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
        self.assertEqual(ck["epoch"], 0)
        self.assertEqual(ck["updates_done"], 1)

    def test_validation_metric_selection_and_report(self):
        source = BoxSource(device(), worlds=2)
        trainer = trainer_for(source, tiny_config(), self.run_dir)
        trainer._start_epoch(1)
        trainer._load_batch()
        summary = trainer._validate(1)
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["physical_survivors"], 2)
        self.assertTrue(summary["selection"]["eligible"])
        self.assertTrue(math.isfinite(summary["selection"]["metric"]))
        self.assertEqual(trainer.best["epoch"], 1)
        self.assertTrue((self.run_dir / "checkpoints" / "best_validation.pt").exists())
        self.assertTrue(rep.selection_better({"metric": 1.0, "eligible": True}, None))
        self.assertTrue(rep.selection_better({"metric": 1.0, "eligible": True}, {"metric": 0.5, "eligible": False}))
        self.assertFalse(rep.selection_better({"metric": 1.0, "eligible": True}, {"metric": 0.5, "eligible": True}))
        self.assertFalse(rep.selection_better({"metric": float("nan"), "eligible": True}, None))


def _rank_main(rank, rank_count, backend, port, run_dir, out_dir):
    torch.distributed.init_process_group(
        backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=rank_count
    )
    dev = torch.device(f"cuda:{rank}") if backend == "nccl" else torch.device("cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    dev_name = str(dev) if dev.type == "cuda" else "cpu"
    # Astra, PR #9 (4462115705): the first batch broadcasts the parameters of rank 0, not the caches of bind;
    # rank 0 pins its boxes and rank 1 does not, so the registered free masks differ and must stay the rank's own
    probe = NIOTrainer(
        scenes=BoxSource(dev_name, worlds=2, free=(rank == 1)),
        config=tiny_config(batches_per_epoch=3, growth_stages=((2, 2),), optimizer="test_relax_buffer"),
        run_dir=Path(run_dir) / f"probe{rank}",
        rank=rank,
        rank_count=rank_count,
        device=dev,
    )
    probe._start_epoch(1)
    probe._load_batch()
    own = (~wp.to_torch(probe.batch.solver.pinned))[:, None]
    buffer_ok = bool(torch.equal(probe.optimizer.free_mask, own))
    probe._release_batch()
    del probe
    source = BoxSource(dev_name, worlds=2)
    config = tiny_config(batches_per_epoch=3, growth_stages=((2, 2),))
    trainer = NIOTrainer(
        scenes=source,
        config=config,
        run_dir=Path(run_dir) / f"rank{rank}",
        rank=rank,
        rank_count=rank_count,
        device=dev,
    )
    trainer.train()
    torch.save(
        {
            "alpha": float(trainer.optimizer.alpha.detach()),
            "U": trainer.U,
            "updates": trainer.updates_done,
            "loads": trainer.loaded_batches,
            "buffer_ok": buffer_ok,
        },
        Path(out_dir) / f"rank{rank}.pt",
    )
    torch.distributed.destroy_process_group()


class TestRanks(unittest.TestCase):
    def test_two_ranks_share_the_update_and_stay_identical(self):
        backend = "nccl" if torch.cuda.device_count() >= 2 else "gloo"
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            torch.multiprocessing.spawn(_rank_main, args=(2, backend, port, tmp, str(out)), nprocs=2, join=True)
            r0 = torch.load(out / "rank0.pt", weights_only=False)
            r1 = torch.load(out / "rank1.pt", weights_only=False)
        config = tiny_config(batches_per_epoch=3, growth_stages=((2, 2),))
        queues, U = assign(sample_epoch_jobs(config.seed, 1, config), 2)
        self.assertEqual((r0["U"], r1["U"]), (U, U))
        self.assertEqual(
            (r0["loads"], r1["loads"]), (len(queues[0]), len(queues[1]))
        )  # 2 and 1 jobs: one rank idles when its load is below U
        self.assertEqual(r0["updates"], r1["updates"])
        self.assertAlmostEqual(r0["alpha"], r1["alpha"], places=6)
        self.assertNotAlmostEqual(r0["alpha"], 0.3)
        self.assertEqual((r0["buffer_ok"], r1["buffer_ok"]), (True, True))


if __name__ == "__main__":
    unittest.main()
