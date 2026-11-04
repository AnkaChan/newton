# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverNIO and the NIOOptimizer protocol (design chapter 2) with test optimizers; no learned optimizer here."""

import unittest
import warnings

import numpy as np
import torch
import warp as wp

from experiments.nio import HexMesh, ModelBuilderNIO, NIOOptimizer, SolverNIO

H, DT = 0.05, 1.0 / 60.0
RHO, K_MU, K_LAMBDA, K_DAMP = 1000.0, 1.0e4, 2.0e4, 0.5
CELLS = (2, 3, 4)
FREE_CORNER = 1  # lattice (0, 0, 1): free, next to the pinned z = 0 face, so its forces are not zero at the start
NEIGHBOUR = 6  # lattice (0, 1, 1): the same, one column over


def device():
    return "cuda:0" if wp.get_cuda_device_count() > 0 else "cpu"


@NIOOptimizer.register("test_zero")
class ZeroOptimizer(NIOOptimizer):
    """Displacement 0: the step reduces to the inertial prediction. Records every hook call."""

    def __init__(self, solver, **options):
        super().__init__(solver, **options)
        self.calls = []
        self.last_commit = None

    def initialize(self, data):
        self.calls.append("initialize")

    def iterate(self, data, clear_history):
        self.calls.append(("iterate", bool(clear_history)))
        return torch.zeros_like(data.corner_q)

    def commit(self, displacement):
        self.calls.append("commit")
        self.last_commit = displacement.detach().clone()

    def reset(self, world_mask):
        self.calls.append("reset")


@NIOOptimizer.register("test_descent")
class DescentOptimizer(NIOOptimizer):
    """d = alpha dt^2 f / m on the free rows: a damped explicit step on the physical objective."""

    def __init__(self, solver, *, alpha=0.02):
        super().__init__(solver)
        self.alpha = float(alpha)
        mass = wp.to_torch(solver.model.nio.corner_mass)
        self.inv_mass = torch.where(mass > 0, 1.0 / mass, torch.zeros_like(mass))[:, None]
        self.last_commit = None

    def iterate(self, data, clear_history):
        return self.alpha * data.dt**2 * data.corner_forces * self.inv_mass

    def commit(self, displacement):
        self.last_commit = displacement.detach().clone()


@NIOOptimizer.register("test_nan")
class NanOptimizer(DescentOptimizer):
    """The descent step with a NaN in one free corner."""

    def iterate(self, data, clear_history):
        d = super().iterate(data, clear_history)
        d[FREE_CORNER] = float("nan")
        return d


@NIOOptimizer.register("test_learned")
class LearnedScaleOptimizer(DescentOptimizer):
    """The descent step times one learnable scalar."""

    def __init__(self, solver, **options):
        super().__init__(solver, **options)
        self.scale = torch.nn.Parameter(torch.tensor(1.0, device=self.inv_mass.device))

    def iterate(self, data, clear_history):
        return self.scale * super().iterate(data, clear_history)


@NIOOptimizer.register("test_position")
class PositionOptimizer(NIOOptimizer):
    """d = scale x (corner_q - inertia) on the free rows: depends on the positions, as a learned optimizer does."""

    def __init__(self, solver, **options):
        super().__init__(solver, **options)
        free = ~wp.to_torch(solver.pinned)
        self.free = free[:, None]
        self.scale = torch.nn.Parameter(torch.tensor(-0.5, device=free.device))

    def iterate(self, data, clear_history):
        # scale * corner_q saves corner_q itself for backward, the case a learned optimizer presents
        return (self.scale * data.corner_q - self.scale.detach() * data.inertia).masked_fill(~self.free, 0.0)


def build(dev, *, pins=True, pos=(0.0, 0.0, 0.0), builder=None):
    b = ModelBuilderNIO() if builder is None else builder
    mesh = HexMesh.create_box(CELLS, H)
    body = b.add_nio_body(
        pos=pos,
        rot=(0.0, 0.0, 0.0, 1.0),
        scale=1.0,
        vel=(0.1, 0.0, 0.0),
        mesh=mesh,
        density=RHO,
        k_mu=K_MU,
        k_lambda=K_LAMBDA,
        k_damp=K_DAMP,
    )
    if pins:
        b.pin_corners(body, mesh.corner_lattice[:, 2] == 0)
    if builder is None:
        return b.finalize(device=dev), mesh
    return body, mesh


def np_of(a):
    return a.numpy() if hasattr(a, "numpy") else np.asarray(a)


def total_energy(solver, state):
    cell, corner = solver._evaluate_energy(wp.to_torch(state.nio.corner_q))
    return float(cell.sum() + corner.sum())


class TestSolverNIO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def run_step(self, model, name, iterations=4, **options):
        solver = SolverNIO(model, optimizer=name, optimizer_options=options, iterations=iterations)
        s0, s1 = model.state(), model.state()
        solver.step(s0, s1, None, None, DT)
        return solver, s0, s1

    def test_zero_optimizer_moves_free_corners_to_the_inertial_prediction(self):
        model, mesh = build(device())
        solver, s0, s1 = self.run_step(model, "test_zero")
        q0, qd0 = np_of(s0.nio.corner_q), np_of(s0.nio.corner_qd)
        q1, qd1 = np_of(s1.nio.corner_q), np_of(s1.nio.corner_qd)
        g = model.gravity.numpy()[-1]
        pinned = mesh.corner_lattice[:, 2] == 0
        expected = q0 + (qd0 + g * DT) * DT
        np.testing.assert_allclose(q1[~pinned], expected[~pinned], atol=1e-7)
        np.testing.assert_array_equal(q1[pinned], q0[pinned])
        np.testing.assert_allclose(qd1[~pinned], (q1 - q0)[~pinned] / DT, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(qd1[pinned], qd0[pinned])
        np.testing.assert_array_equal(np_of(s0.nio.corner_q), np_of(model.nio.corner_q))  # state_in untouched
        self.assertEqual(
            solver.optimizer.calls,
            ["initialize", ("iterate", True), "commit"] + [("iterate", False), "commit"] * 3,
        )
        np.testing.assert_array_equal(solver.optimizer.last_commit.cpu().numpy(), 0.0)

    def test_step_keeps_no_state_between_steps(self):
        model, _mesh = build(device())
        solver = SolverNIO(model, optimizer="test_descent", optimizer_options={"alpha": 0.02}, iterations=3)
        s0, s1, s2 = model.state(), model.state(), model.state()
        solver.step(s0, s1, None, None, DT)
        solver.step(s0, s2, None, None, DT)  # the same input again: the same output
        np.testing.assert_array_equal(np_of(s1.nio.corner_q), np_of(s2.nio.corner_q))
        np.testing.assert_array_equal(np_of(s1.nio.corner_qd), np_of(s2.nio.corner_qd))
        other = SolverNIO(model, optimizer="test_descent", optimizer_options={"alpha": 0.02}, iterations=3)
        s3 = model.state()
        other.step(s0, s3, None, None, DT)
        np.testing.assert_array_equal(np_of(s1.nio.corner_q), np_of(s3.nio.corner_q))

    def test_proxy_particles_are_refreshed_before_detection_only(self):
        model, _mesh = build(device())
        solver, s0, s1 = self.run_step(model, "test_zero")
        np.testing.assert_array_equal(np_of(s1.particle_q), np_of(s0.particle_q))  # not touched at step end
        solver._pre_initialization_detection(s1, DT)
        n = model.nio
        corners = np_of(n.hex_corners)[np_of(n.proxy_cell)]  # [V, 8]
        w = np_of(n.proxy_weights)
        q = np_of(s1.nio.corner_q)
        expected = (w[:, :, None] * q[corners]).sum(1)
        np.testing.assert_allclose(np_of(s1.particle_q)[np_of(n.proxy_particle)], expected, atol=1e-6)
        qd = np_of(s1.nio.corner_qd)
        np.testing.assert_allclose(
            np_of(s1.particle_qd)[np_of(n.proxy_particle)], (w[:, :, None] * qd[corners]).sum(1), atol=1e-5
        )

    def test_external_particle_force_reaches_the_corners(self):
        model, mesh = build(device())
        n = model.nio
        row = len(np_of(n.proxy_cell)) - 1  # a proxy vertex of the last (top) cells: its corners are free
        particle, cell, w = (
            int(np_of(n.proxy_particle)[row]),
            int(np_of(n.proxy_cell)[row]),
            np_of(n.proxy_weights)[row],
        )
        corners = np_of(n.hex_corners)[cell]
        force = np.array([0.0, 3.0, 0.0], dtype=np.float32)
        solver = SolverNIO(model, optimizer="test_zero", iterations=1)
        s0, plain, pushed = model.state(), model.state(), model.state()
        solver.step(s0, plain, None, None, DT)
        f = np_of(s0.particle_f).copy()
        f[particle] = force
        s0.particle_f.assign(f)
        solver.step(s0, pushed, None, None, DT)
        mass = np_of(n.corner_mass)
        pinned = mesh.corner_lattice[:, 2] == 0
        delta = np_of(pushed.nio.corner_q) - np_of(plain.nio.corner_q)
        for k, c in enumerate(corners):
            expected = np.zeros(3) if pinned[c] else w[k] * force / mass[c] * DT**2
            np.testing.assert_allclose(delta[c], expected, atol=1e-8, err_msg=f"corner {c}")
        others = np.setdiff1d(np.arange(len(mass)), corners)
        np.testing.assert_array_equal(delta[others], 0.0)

    def test_descent_optimizer_lowers_the_energy(self):
        model, _mesh = build(device())
        solver = SolverNIO(model, optimizer="test_descent", optimizer_options={"alpha": 0.02}, iterations=8)
        s0, s1 = model.state(), model.state()
        solver._pre_initialization_detection(s0, DT)
        solver._initialize_corners(s0, s1, None, DT)
        e0 = total_energy(solver, s1)
        energies = []
        for k in range(8):
            solver._solve_corner_iteration(s0, s1, None, DT, clear_history=(k == 0))
            energies.append(total_energy(solver, s1))
        self.assertTrue(np.all(np.isfinite(energies)))
        self.assertLess(energies[-1], e0)
        self.assertLess(energies[-1], energies[0])

    def test_validity_guard_zeroes_the_non_finite_row(self):
        model, _mesh = build(device())
        solver, _s0, s1 = self.run_step(model, "test_nan", iterations=3, alpha=0.02)
        q1 = np_of(s1.nio.corner_q)
        self.assertTrue(np.all(np.isfinite(q1)))
        inertia = wp.to_torch(solver.inertia).cpu().numpy()
        np.testing.assert_array_equal(q1[FREE_CORNER], inertia[FREE_CORNER])  # never moved
        self.assertFalse(np.array_equal(q1[NEIGHBOUR], inertia[NEIGHBOUR]))  # its neighbour did
        d = solver.optimizer.last_commit.cpu().numpy()
        np.testing.assert_array_equal(d[FREE_CORNER], 0.0)
        self.assertTrue(np.all(np.isfinite(d)))

    def test_energy_autograd_through_the_optimizer_parameter(self):
        model, _mesh = build(device())
        solver = SolverNIO(model, optimizer="test_learned", optimizer_options={"alpha": 0.02}, iterations=1)
        s0, s1 = model.state(), model.state()
        solver._pre_initialization_detection(s0, DT)
        solver._initialize_corners(s0, s1, None, DT)
        x0 = wp.to_torch(s1.nio.corner_q).clone()
        d = solver._solve_corner_iteration(s0, s1, None, DT, clear_history=True)
        self.assertTrue(d.requires_grad)
        cell, corner = solver._evaluate_energy(x0 + d)
        (cell.sum() + corner.sum()).backward()
        grad = solver.optimizer.scale.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all() and float(grad) != 0.0)
        np.testing.assert_allclose(np_of(s1.nio.corner_q), (x0 + d.detach()).cpu().numpy(), atol=1e-7)

    def test_optimizer_may_depend_on_the_positions_under_autograd(self):
        """Review round 1 of PR #4 (Astra): the Trainer sequence of 2.6 with an optimizer that saves corner_q for
        backward must survive the solver's in-place update of the iterate."""
        model, _mesh = build(device())
        solver = SolverNIO(model, optimizer="test_position", iterations=1)
        s0, s1 = model.state(), model.state()
        solver._pre_initialization_detection(s0, DT)
        solver._initialize_corners(s0, s1, None, DT)
        live = wp.to_torch(s1.nio.corner_q)
        torch.manual_seed(0)
        with torch.no_grad():
            live.add_(0.01 * torch.randn_like(live) * solver.optimizer.free)  # a start away from the inertia
        x0 = live.clone()
        d = solver._solve_corner_iteration(s0, s1, None, DT, clear_history=True)
        cell, corner = solver._evaluate_energy(x0 + d)
        (cell.sum() + corner.sum()).backward()
        grad = solver.optimizer.scale.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all() and float(grad) != 0.0)
        np.testing.assert_allclose(np_of(s1.nio.corner_q), (x0 + d.detach()).cpu().numpy(), atol=1e-7)

    def test_reset_with_a_legacy_local_mask_leaves_global_bodies_alone(self):
        """Review round 1 of PR #4 (Astra): a deprecated mask of shape [world_count] selects local worlds only."""
        b = ModelBuilderNIO()
        b.begin_world()
        build(None, builder=b)
        b.end_world()
        build(None, builder=b, pos=(1.0, 0.0, 0.0))  # a global body, world -1
        model = b.finalize(device=device())
        np.testing.assert_array_equal(np_of(model.nio.body_world), [0, -1])
        solver = SolverNIO(model, optimizer="test_zero")
        s = model.state()
        s.nio.corner_q.fill_(wp.vec3(7.0, 7.0, 7.0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solver.reset(s, world_mask=wp.array([True], dtype=wp.bool, device=device()))
        q, body = np_of(s.nio.corner_q), np_of(model.nio.corner_body)
        np.testing.assert_array_equal(q[body == 0], np_of(model.nio.corner_q)[body == 0])
        np.testing.assert_array_equal(q[body == 1], 7.0)

    @unittest.skipUnless(wp.get_cuda_device_count() > 0, "needs a CUDA device")
    def test_step_waits_for_pending_work_on_the_callers_stream(self):
        """Review round 1 of PR #4 (Astra): work queued on the caller's torch stream before step must be visible."""
        model, mesh = build(device())
        solver = SolverNIO(model, optimizer="test_zero", iterations=1)
        s0, out = model.state(), model.state()
        solver.step(s0, out, None, None, DT)  # warm up
        q0 = wp.to_torch(s0.nio.corner_q)
        side = torch.cuda.Stream(device=wp.device_to_torch(wp.get_device(device())))
        with torch.cuda.stream(side):
            torch.cuda._sleep(400_000_000)  # a long kernel ahead of the write on this stream
            q0.fill_(3.0)
            solver.step(s0, out, None, None, DT)
        torch.cuda.synchronize()
        q1, qd0 = np_of(out.nio.corner_q), np_of(s0.nio.corner_qd)
        g = model.gravity.numpy()[-1]
        pinned = mesh.corner_lattice[:, 2] == 0
        expected = 3.0 + (qd0 + g * DT) * DT
        np.testing.assert_allclose(q1[~pinned], expected[~pinned], atol=1e-6)
        np.testing.assert_array_equal(q1[pinned], 3.0)

    def test_registry_and_options(self):
        model, _mesh = build(device())
        with self.assertRaises(ValueError):
            SolverNIO(model, optimizer="no_such_optimizer")
        solver = SolverNIO(model, optimizer="test_descent", optimizer_options={"alpha": 0.1})
        self.assertIsInstance(solver.optimizer, torch.nn.Module)
        self.assertEqual(solver.optimizer.alpha, 0.1)
        self.assertEqual(solver.iterations, 8)
        self.assertIn("test_zero", NIOOptimizer.registry)

    def test_reset_restores_the_corner_state_and_resets_the_optimizer(self):
        model, _mesh = build(device())
        solver = SolverNIO(model, optimizer="test_zero")
        s = model.state()
        s.nio.corner_q.zero_()
        s.nio.corner_qd.fill_(wp.vec3(1.0, 1.0, 1.0))
        solver.reset(s)
        np.testing.assert_array_equal(np_of(s.nio.corner_q), np_of(model.nio.corner_q))
        np.testing.assert_array_equal(np_of(s.nio.corner_qd), np_of(model.nio.corner_qd))
        self.assertIn("reset", solver.optimizer.calls)

    def test_gravity_follows_the_body_world(self):
        b = ModelBuilderNIO()
        b.begin_world(gravity=(0.0, 0.0, -1.0))
        build(None, builder=b)
        b.end_world()
        b.begin_world(gravity=(0.0, 0.0, -20.0))
        build(None, builder=b, pos=(1.0, 0.0, 0.0))
        b.end_world()
        model = b.finalize(device=device())
        np.testing.assert_array_equal(np_of(model.nio.body_world), [0, 1])
        _solver, s0, s1 = self.run_step(model, "test_zero", iterations=1)
        q0, qd0, q1 = np_of(s0.nio.corner_q), np_of(s0.nio.corner_qd), np_of(s1.nio.corner_q)
        body = np_of(model.nio.corner_body)
        free = np_of(model.nio.corner_inv_mass) > 0
        for which, gz in ((0, -1.0), (1, -20.0)):
            rows = free & (body == which)
            expected = q0[rows] + (qd0[rows] + np.array([0.0, 0.0, gz]) * DT) * DT
            np.testing.assert_allclose(q1[rows], expected, atol=1e-7)

    def test_runs_on_cpu(self):
        model, mesh = build("cpu")
        _solver, s0, s1 = self.run_step(model, "test_descent", iterations=2, alpha=0.02)
        self.assertTrue(np.all(np.isfinite(np_of(s1.nio.corner_q))))
        pinned = mesh.corner_lattice[:, 2] == 0
        np.testing.assert_array_equal(np_of(s1.nio.corner_q)[pinned], np_of(s0.nio.corner_q)[pinned])
        self.assertFalse(np.allclose(np_of(s1.nio.corner_q)[~pinned], np_of(s0.nio.corner_q)[~pinned]))

    @unittest.skipUnless(wp.get_cuda_device_count() > 0, "needs a CUDA device")
    def test_step_is_graph_capturable(self):
        for name in ("test_zero", "test_descent"):
            with self.subTest(optimizer=name):
                model, _mesh = build(device())
                solver = SolverNIO(model, optimizer=name, iterations=3)
                s0, eager, captured = model.state(), model.state(), model.state()
                solver.step(s0, eager, None, None, DT)
                solver.step(s0, captured, None, None, DT)  # warm up every allocation on the capture path
                wp.synchronize_device(device())
                with wp.ScopedCapture(device=device()) as capture:
                    solver.step(s0, captured, None, None, DT)
                self.assertIsNotNone(capture.graph)
                captured.nio.corner_q.zero_()
                wp.capture_launch(capture.graph)
                wp.synchronize_device(device())
                np.testing.assert_allclose(np_of(captured.nio.corner_q), np_of(eager.nio.corner_q), atol=1e-6)
                np.testing.assert_allclose(np_of(captured.nio.corner_qd), np_of(eager.nio.corner_qd), atol=1e-4)


@NIOOptimizer.register("test_bound")
class BoundOptimizer(LearnedScaleOptimizer):
    """Caches a model-sized buffer and rebuilds it in ``bind``, as a learned optimizer does (chapter 2, amended)."""

    def __init__(self, solver, **options):
        self.binds = 0
        super().__init__(solver, **options)

    def bind(self, solver):
        super().bind(solver)
        self.binds += 1
        mass = wp.to_torch(solver.model.nio.corner_mass)
        self.inv_mass = torch.where(mass > 0, 1.0 / mass, torch.zeros_like(mass))[:, None]


class TestOptimizerBinding(unittest.TestCase):
    """Decision 47: a solver never changes its model; the optimizer instance outlives it through ``bind``."""

    def test_a_given_instance_is_bound_not_recreated(self):
        model_a, _ = build(device())
        solver_a = SolverNIO(model_a, optimizer="test_bound", iterations=2)
        opt = solver_a.optimizer
        self.assertEqual(opt.binds, 1)  # the solver binds the optimizer it creates
        self.assertIs(opt.solver, solver_a)
        pointers = [p.data_ptr() for p in opt.parameters()]
        b = ModelBuilderNIO()
        b.add_nio_body(
            pos=(0.0, 0.0, 0.0),
            rot=(0.0, 0.0, 0.0, 1.0),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            mesh=HexMesh.create_box((3, 3, 3), H),
            density=RHO,
            k_mu=K_MU,
            k_lambda=K_LAMBDA,
            k_damp=K_DAMP,
        )
        model_b = b.finalize(device=device())
        solver_b = SolverNIO(model_b, optimizer=opt, iterations=2)
        self.assertIs(solver_b.optimizer, opt)
        self.assertIs(opt.solver, solver_b)
        self.assertEqual(opt.binds, 2)
        self.assertEqual(opt.inv_mass.shape[0], int(model_b.custom_frequency_counts["nio:corner"]))
        self.assertEqual([p.data_ptr() for p in opt.parameters()], pointers)  # no new parameters
        s0, s1 = model_b.state(), model_b.state()
        solver_b.step(s0, s1, None, None, DT)
        self.assertTrue(np.isfinite(np_of(s1.nio.corner_q)).all())

    def test_options_belong_to_a_named_optimizer_only(self):
        model, _ = build(device())
        opt = SolverNIO(model, optimizer="test_bound").optimizer
        with self.assertRaises(ValueError):
            SolverNIO(model, optimizer=opt, optimizer_options={"alpha": 0.1})


if __name__ == "__main__":
    unittest.main()


@NIOOptimizer.register("test_bind_counter")
class BindCounter(ZeroOptimizer):
    """Counts the bind calls: notify_model_changed must rebind (chapter 2, amended for chapter 5, decision 81)."""

    def __init__(self, solver, **options):
        self.binds = 0
        super().__init__(solver, **options)

    def bind(self, solver):
        super().bind(solver)
        self.binds += 1


class TestNotifyModelChanged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_notify_model_changed_rebinds_the_optimizer(self):
        model, _mesh = build(device())
        solver = SolverNIO(model, optimizer="test_bind_counter")
        self.assertEqual(solver.optimizer.binds, 1)
        solver.notify_model_changed(0)
        self.assertEqual(solver.optimizer.binds, 2)
