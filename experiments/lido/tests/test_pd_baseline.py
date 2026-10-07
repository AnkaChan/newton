# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""ADMM-PD baseline, pure parts: the Gauss-point energy equals the hex potential's, analytic gradient and Hessian
against autograd, the batched Cholesky, the local proximal step, the global matrix (SPD, prescribed rows), a single
element returning to rest, a pinned bar under gravity reaching the static solution of the same discrete potential."""

import math
import unittest

import torch

from experiments.lido import hex as hx
from experiments.lido import pd_baseline as pd
from experiments.lido import physics
from experiments.lido.batch import Batch
from experiments.lido.grid import Grid
from experiments.lido.units import material_from_si

F64 = torch.float64


def material(dt=1 / 300, gravity=(0.0, 0.0, 0.0), E=5e5, nu=0.3, rho=1000.0, eta=100.0, h=0.025, cells=1):
    return material_from_si(
        E=E, nu=nu, rho=rho, eta=eta, gravity=gravity, h=h, dt=dt, cell_count=cells, sample_count=1, dtype=F64
    )


def solver_for(grid, mat, **kw):
    return pd.ADMMSolver(grid, mat, compile_local=False, dtype=F64, **kw)


class TestPointEnergy(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.F = torch.eye(3, dtype=F64) + 0.3 * torch.randn(64, 3, 3, dtype=F64)
        self.F[:8] = torch.diag(torch.tensor([-0.5, 1.0, 1.2], dtype=F64))  # inverted points too
        self.C0 = torch.eye(3, dtype=F64) + 0.05 * torch.randn(64, 3, 3, dtype=F64)
        self.C0 = self.C0 @ self.C0.transpose(-1, -2)
        self.T = self.F + 0.1 * torch.randn_like(self.F)
        self.T[:8] = torch.eye(3, dtype=F64) + 0.1 * torch.randn(8, 3, 3, dtype=F64)  # targets are never inverted
        self.lam, self.eta, self.rho = 1.5, 0.156, 2.8

    def test_matches_physics_energy(self):
        """Without the proximal term the point energy is `physics.stable_neo_hookean` plus the metric damping."""
        e = pd.point_energy(self.F, self.F, self.C0, self.lam, self.eta, 0.0)
        lam = torch.tensor(self.lam, dtype=F64)
        ref = physics.stable_neo_hookean(self.F, lam) + 0.5 * self.eta * (
            (self.F.transpose(-1, -2) @ self.F - self.C0) ** 2
        ).sum((-1, -2))
        self.assertLess((e - ref).abs().max().item(), 1e-12)

    def test_grad_hess_against_autograd(self):
        F = self.F.clone().requires_grad_(True)
        e = pd.point_energy(F, self.T, self.C0, self.lam, self.eta, self.rho).sum()
        (g_ref,) = torch.autograd.grad(e, F, create_graph=True)
        H_ref = torch.stack(
            [
                torch.autograd.grad(g_ref.reshape(64, 9)[:, i].sum(), F, retain_graph=True)[0].reshape(64, 9)
                for i in range(9)
            ],
            1,
        )
        g, H = pd.point_grad_hess(self.F, self.T, self.C0, self.lam, self.eta, self.rho)
        self.assertLess((g - g_ref.detach().reshape(64, 9)).abs().max().item(), 1e-10)
        self.assertLess((H - H_ref.detach()).abs().max().item(), 1e-9)
        self.assertLess((H - H.transpose(1, 2)).abs().max().item(), 1e-12)

    def test_solve_spd(self):
        A = torch.randn(32, 9, 9, dtype=F64)
        H = A @ A.transpose(1, 2) + 9 * torch.eye(9, dtype=F64)
        g = torch.randn(32, 9, dtype=F64)
        x = pd.solve_spd(H, g, 1e-12)
        self.assertLess((x - torch.linalg.solve(H, g)).abs().max().item(), 1e-9)

    def test_local_step_stationary(self):
        """Repeated local steps reach a stationary point of the proximal objective, also from inverted starts."""
        z = pd.local_step(self.F, self.T, self.C0, self.lam, self.eta, self.rho, 12, pd.PIVOT_FLOOR * self.rho)
        g, _H = pd.point_grad_hess(z, self.T, self.C0, self.lam, self.eta, self.rho)
        self.assertLess(g.abs().max().item(), 1e-6)  # the energy-comparison safeguard stalls at roundoff
        e0 = pd.point_energy(self.F, self.T, self.C0, self.lam, self.eta, self.rho)
        e1 = pd.point_energy(z, self.T, self.C0, self.lam, self.eta, self.rho)
        self.assertTrue((e1 <= e0 + 1e-12).all())


class TestGlobalSystem(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)

    def test_matrix_spd(self):
        grid = Grid.build((2, 2, 4))
        mass_weight = 0.3 * grid.mass
        mass_weight[grid.pinned_mask] = 0.0
        A = pd.global_matrix(grid.cells, mass_weight, 2.8, grid.free)
        self.assertGreater(torch.linalg.eigvalsh(A).min().item(), 0.0)
        self.assertLess((A - A.T).abs().max().item(), 1e-14)
        K_only = pd.global_matrix(grid.cells, torch.zeros_like(mass_weight), 1.0, grid.free)  # quasi-static, pinned
        self.assertGreater(torch.linalg.eigvalsh(K_only).min().item(), 0.0)

    def test_energy_matches_hex_potential(self):
        """The solver's objective equals `physics.energy` for the same step state (inertia, gravity, damping)."""
        grid = Grid.build((2, 2, 3))
        mat = material(gravity=(0.0, -9.81, 0.0), cells=grid.C)
        s = solver_for(grid, mat)
        X = grid.rest.to(F64) + 0.05 * torch.randn(grid.P, 3, dtype=F64)
        X[grid.pinned] = grid.rest[grid.pinned].to(F64)
        V = 0.02 * torch.randn(grid.P, 3, dtype=F64)
        V[grid.pinned] = 0
        s.set_state(X, V)
        s.begin_substep()
        Y = grid.rest.to(F64) + s.Yd
        x = Y + 0.03 * torch.randn(grid.P, 3, dtype=F64)
        x[grid.pinned] = X[grid.pinned]
        b = Batch.build([grid], "cpu", F64)
        b.material = mat
        b.X, b.V, b.Y = X, V, Y
        F_prev = hx.gauss_deformation(X[b.cells], b.hc)
        b.C_prev = F_prev.transpose(-1, -2) @ F_prev
        self.assertLess((s.energy(x) - physics.energy(b, x)[0]).abs().item(), 1e-8)

    def test_prescribed_rows_honoured(self):
        """Pinned rows stay at their prescribed values; the free rows solve the global system exactly."""
        mask = torch.zeros(3, 3, 5, dtype=torch.bool)
        mask[:, :, 0] = True
        mask[:, :, 4] = True
        grid = Grid.from_voxels(torch.ones(2, 2, 4, dtype=torch.bool), pins=mask)
        mat = material(cells=grid.C)
        s = solver_for(grid, mat)
        s.set_state(grid.rest.to(F64), torch.zeros(grid.P, 3, dtype=F64))
        pins = grid.rest[grid.pinned].to(F64)
        pins[:, 2] += torch.where(pins[:, 2] > 0, 0.3, 0.0)  # move the far face
        s.set_pinned(pins)
        s.begin_substep()
        for _ in range(3):
            s.iteration()
        self.assertLess((s.positions()[grid.pinned] - pins).abs().max().item(), 1e-12)
        contrib = torch.einsum("q,cqra,qka->ckr", s.w, s.z - s.u - s.F_Y, s.Gq)
        rhs = torch.zeros(grid.P, 3, dtype=F64).index_add_(0, grid.cells.reshape(-1), contrib.reshape(-1, 3))
        d = s.xd - s.Yd
        self.assertLess((s.A_ff @ d[grid.free] - s.rho * rhs[grid.free]).abs().max().item(), 1e-9)
        self.assertTrue((d[grid.pinned] == 0).all())


class TestDynamics(unittest.TestCase):
    def test_single_element_returns_to_rest(self):
        grid = Grid.build((1, 1, 1))
        mat = material(cells=1)
        s = solver_for(grid, mat)
        X = grid.rest.to(F64).clone()
        X[grid.free] += torch.tensor([0.15, -0.1, 0.2], dtype=F64)
        s.set_state(X, torch.zeros_like(X))
        for _ in range(300):
            s.begin_substep()
            for _ in range(8):
                s.iteration()
            s.set_state(*s.end_substep())
        self.assertLess(s.U.abs().max().item(), 1e-4)
        self.assertLess(s.V.abs().max().item(), 1e-5)

    def test_pinned_bar_under_gravity_static(self):
        """Quasi-static (dt = 0.1 s: the inertia and damping weights are 1e-4 of the stiffness): many iterations reach
        the minimiser of the discrete potential (direct L-BFGS reference) and the tip sag agrees with the
        linear-elastic rho g L^2 / (2 E) of a slender bar."""
        n = 12
        grid = Grid.build((2, 2, n))
        g = 1.0  # m/s^2: small strains, linear regime
        E, rho, h = 5e5, 1000.0, 0.025
        mat = material(dt=0.1, gravity=(0.0, 0.0, g), E=E, rho=rho, h=h, cells=grid.C)
        s = solver_for(grid, mat)
        s.set_state(grid.rest.to(F64), torch.zeros(grid.P, 3, dtype=F64))
        for _ in range(5):  # a few quasi-static substeps, the first already carries the full load
            s.begin_substep()
            for _ in range(300):
                s.iteration()
            s.set_state(*s.end_substep())
        x_pd = grid.rest.to(F64) + s.U
        # direct minimisation of the same potential at the last substep's state
        x = grid.rest.to(F64) + s.Yd
        free = grid.free
        p = x[free].clone().requires_grad_(True)
        opt = torch.optim.LBFGS(
            [p],
            lr=1.0,
            max_iter=400,
            tolerance_grad=1e-14,
            tolerance_change=0,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure():
            opt.zero_grad()
            xx = x.index_copy(0, free, p)
            e = s.energy(xx)
            e.backward()
            return e

        for _ in range(3):
            opt.step(closure)
        x_ref = x.index_copy(0, free, p.detach())
        self.assertLess((x_pd - x_ref).abs().max().item(), 1e-6)
        far = grid.rest[:, 2] == n
        tip = (x_pd[far, 2] - grid.rest[far, 2].to(F64)).mean().item() * h
        L = n * h
        analytic = rho * g * L**2 / (2 * E)
        self.assertLess(abs(tip - analytic) / analytic, 0.05)


class TestWeight(unittest.TestCase):
    def test_admm_weight(self):
        self.assertAlmostEqual(pd.admm_weight(1.5, 0.1, 1.0), 2.7)
        self.assertAlmostEqual(pd.admm_weight(1.5, 0.1, 2.0), 5.4)
        self.assertTrue(math.isfinite(pd.admm_weight(0.0, 0.0, 1.0)))


if __name__ == "__main__":
    unittest.main()
