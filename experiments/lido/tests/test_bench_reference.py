# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""`bench.reference`: the float64 reference solver on small CPU problems. The clamped beam converges to 1e-9 of
the start residual and agrees with a dense Newton solve on a tiny grid; a two-body frictionless contact scene
agrees with a dense Newton solve; a wall-active frictional state (one box falling onto another with damping and
friction) gets a certificate whose two starts agree. Plus the pieces: the twin, PCG, the wall guard, the floors
and the drift re-check."""

import unittest

import torch

from experiments.lido import fem_accuracy as fa
from experiments.lido import physics
from experiments.lido.batch import Batch
from experiments.lido.bench import reference as R
from experiments.lido.bench.schema import ReferenceSettings
from experiments.lido.config import TrainConfig
from experiments.lido.fusion import Fusion
from experiments.lido.grid import Grid
from experiments.lido.step import Step
from experiments.lido.structs import ContactScene, Material
from experiments.lido.units import material_from_si

SI = {"E": 1e5, "nu": 0.3, "rho": 1000.0, "eta": 50.0, "gravity": (0.0, -9.81, 0.0), "h": 0.025, "dt": 1.0 / 300.0}
CPU = torch.device("cpu")


def setUpModule():
    """Four torch threads: the 128-core VM oversubscribes the small CPU kernels with the default thread count
    (measured 336 s against 63 s for this module)."""
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def world_scene(O: int, plane_d, device) -> ContactScene:
    """One world frame for all O objects: the y-plane at offset `plane_d` for every object (absent when None)."""
    z = lambda *shape: torch.zeros(*shape, device=device)  # noqa: E731
    return ContactScene(
        plane_n=torch.tensor([[0.0, 1.0, 0.0]], device=device).expand(O, 3).clone(),
        plane_d=torch.full((O,), 0.0 if plane_d is None else float(plane_d), device=device),
        plane_present=torch.full((O,), plane_d is not None, dtype=torch.bool, device=device),
        points=z(0, 3),
        normals=z(0, 3),
        radii=z(0),
        point_offsets=torch.zeros(O + 1, dtype=torch.int64, device=device),
    )


def prepare(batch) -> None:
    """The step-constant tier of the float32 batch as `Step.prepare` builds it (no network needed): `Y`, the modes,
    the damping anchor, the pairs and the energy pass at the candidate `x = Y`."""
    Step(None, Fusion()).prepare(batch, torch.ones(batch.O, dtype=torch.bool, device=batch.device))


def two_boxes(*, beta: float, mu_f: float, velocity, gap: float, kappa: float = 10.0, shift=(0.3, -0.2)) -> Batch:
    """Two free 3x3x3 boxes in one world frame, float32: A with its rest corner at the origin, B above A with its
    bottom `gap` cells over A's top face, shifted by `shift` in (x, z) so no sample sits on a partner quad's
    diagonal (where LIDO's closest-point weights switch triangles), moving with `velocity` (cells per step);
    prepared at its first step."""
    grids = [Grid.build((3, 3, 3), pins="none", device=CPU) for _ in range(2)]
    b = Batch.build(grids, CPU)
    b.material = Material.cat(
        [
            material_from_si(cell_count=g.C, sample_count=g.S, kappa=kappa, beta=beta, mu_f=mu_f, device=CPU, **SI)
            for g in grids
        ]
    )
    b.scene = world_scene(2, None, CPU)
    b.body_contact = True
    X = b.rest.clone()
    rows = b.corner_obj == 1
    X[rows] += torch.tensor([shift[0], 3.0 + gap, shift[1]])
    V = torch.zeros_like(X)
    V[rows] = torch.tensor(velocity)
    b.X, b.V, b.X_prev, b.x = X, V, X.clone(), X.clone()
    prepare(b)
    return b


def box_on_plane(*, lift: float, velocity_y: float, kappa: float = 10.0, beta: float = 0.3) -> Batch:
    """One free 2x2x2 box over the ground plane `y = 0`, float32: its bottom samples sit `lift` cells above the
    plane (the sample-sphere wall is at `lift = 0.5`, where `d = 0`), moving at `velocity_y` cells per step;
    prepared at its first step."""
    grid = Grid.build((2, 2, 2), pins="none", device=CPU)
    b = Batch.build([grid], CPU)
    b.material = material_from_si(cell_count=grid.C, sample_count=grid.S, kappa=kappa, beta=beta, device=CPU, **SI)
    b.scene = world_scene(1, 0.0, CPU)
    X = grid.rest.clone()
    X[:, 1] += lift
    V = torch.zeros_like(X)
    V[:, 1] = velocity_y
    b.X, b.V, b.X_prev, b.x = X, V, X.clone(), X.clone()
    prepare(b)
    return b


def beam(cell_counts, bend: float = 0.0) -> tuple[Grid, Batch]:
    """A clamped beam of `fem_accuracy`'s material under gravity, float32, optionally with a bending velocity field
    (cells per step, growing along the beam), prepared at its first step."""
    cfg = TrainConfig()
    grid = Grid.build(cell_counts, "zmin_face", device=CPU)
    batch = Batch.build([grid], CPU)
    fa.set_material(batch, grid, fa.SCENARIOS["extension"], cfg, CPU)
    X = grid.rest.clone()
    V = torch.zeros_like(X)
    V[:, 0] = bend * X[:, 2] / float(cell_counts[2])
    batch.X, batch.V, batch.X_prev, batch.x = X, V, X.clone(), X.clone()
    prepare(batch)
    return grid, batch


def dense_newton(twin, x0, load, *, iterations: int = 40, tolerance: float = 1e-13):
    """An unconstrained Newton solve of the frozen-load problem on the free corners with the dense Hessian from
    `hessian_vector_product` columns and `torch.linalg.solve`: the independent check of a smooth state."""
    free = (~twin.pinned).nonzero().flatten()
    n = 3 * free.numel()
    x = x0.clone()
    for _ in range(iterations):
        _, g = R.frozen_load_energy_and_grad(twin, x, load)
        gf = g[free].reshape(-1)
        if float(gf.norm()) < tolerance:
            break
        H = torch.zeros(n, n, dtype=torch.float64)
        for k in range(n):
            e = torch.zeros(n, dtype=torch.float64)
            e[k] = 1.0
            v = torch.zeros_like(x)
            v[free] = e.view(-1, 3)
            H[:, k] = R.hessian_vector_product(twin, x, v, load)[free].reshape(-1)
        step = torch.linalg.solve(0.5 * (H + H.T), -gf)
        x = x.clone()
        x[free] += step.view(-1, 3)
    return x


def rms_free(twin, v) -> float:
    free = ~twin.pinned
    return float(((v[free] ** 2).sum() / int(free.sum())).sqrt())


class TestTwin(unittest.TestCase):
    def test_twin_matches_the_float32_energy(self):
        """Build the float64 twin and match the stored float32 energy within the design tolerance."""
        b = two_boxes(beta=0.3, mu_f=0.4, velocity=(0.1, -0.3, 0.05), gap=0.4)
        twin = R.build_twin(b)
        try:
            self.assertEqual(twin.Y.dtype, torch.float64)
            self.assertTrue(torch.equal(twin.Y, b.Y.to(torch.float64)))
            self.assertEqual(twin.pairs.partner_point.dtype, torch.float64)
            self.assertIs(twin.pairs.sample, b.pairs.sample)
            rel = R.check_twin(twin, b, ReferenceSettings())
            self.assertLess(rel, 1e-5)
            # the frozen-load energy with the load at Y is the energy LIDO's physics computes at Y
            load = R.contact_load(twin, twin.Y)
            E = R.frozen_load_energy(twin, twin.Y, load)
            self.assertTrue(torch.allclose(E, physics.energy(twin, twin.Y), rtol=1e-12, atol=1e-14))
            self.assertGreater(int((load > 0).sum()), 0)
            with self.assertRaises(ValueError):
                R.check_twin(twin, b, ReferenceSettings(twin_energy_tolerance=0.0))
        finally:
            R.release_twin(twin)

    def _hvp_error(self, twin, load) -> float:
        """Relative difference between the double-backward Hessian product and a central difference of the
        gradient in a seeded random direction at `Y`."""
        torch.manual_seed(0)
        v = torch.randn_like(twin.Y)
        Hv = R.hessian_vector_product(twin, twin.Y, v, load)
        h = 1e-6
        _, gp = R.frozen_load_energy_and_grad(twin, twin.Y + h * v, load)
        _, gm = R.frozen_load_energy_and_grad(twin, twin.Y - h * v, load)
        fd = (gp - gm) / (2 * h)
        self.assertTrue(bool((Hv[twin.pinned] == 0).all()))
        return float((fd - Hv).norm()) / float(Hv.norm())

    def test_hessian_vector_product_matches_finite_differences(self):
        """Match the double-backward Hessian product with a central difference of the gradient where the Hessian is
        exact: plane contact (a box pressed into the ground with damping and friction) and a body-pair scene with
        its pairs invalidated. On body pairs the product holds the closest-point weights (module docstring), so
        it is only checked to be inexact by a bounded amount there."""
        b = box_on_plane(lift=0.3, velocity_y=-0.3)
        twin = R.build_twin(b)
        load = R.contact_load(twin, twin.Y)
        self.assertGreater(int((load > 0).sum()), 0)
        self.assertLess(self._hvp_error(twin, load), 1e-6)
        R.release_twin(twin)
        b = two_boxes(beta=0.0, mu_f=0.0, velocity=(0.0, -0.2, 0.0), gap=0.4)
        twin = R.build_twin(b)
        load = R.contact_load(twin, twin.Y)
        body_error = self._hvp_error(twin, load)
        self.assertLess(body_error, 0.5)  # inexact on body pairs: the held weights (measured 0.18)
        twin.pairs.valid.fill_(False)
        self.assertLess(self._hvp_error(twin, torch.zeros_like(load)), 1e-6)
        R.release_twin(twin)


class TestPieces(unittest.TestCase):
    def test_pcg_solves_an_spd_system(self):
        """Solve a random SPD system by PCG with a Jacobi preconditioner and flag negative curvature."""
        torch.manual_seed(1)
        A = torch.randn(30, 30, dtype=torch.float64)
        A = A @ A.T + 30 * torch.eye(30, dtype=torch.float64)
        rhs = torch.randn(10, 3, dtype=torch.float64)
        op = lambda v: (A @ v.reshape(-1)).view(10, 3)  # noqa: E731

        class Jacobi(R.Preconditioner):
            def __init__(self):
                super().__init__("jacobi")
                self.inv = (1.0 / A.diagonal()).view(10, 3)

            def apply(self, r):
                return r * self.inv

        x, info = R.pcg(op, rhs, Jacobi(), tolerance=1e-12, max_iterations=200)
        self.assertTrue(info["converged"])
        self.assertLess(float((op(x) - rhs).norm()) / float(rhs.norm()), 1e-11)
        _, info = R.pcg(lambda v: -op(v), rhs, None, tolerance=1e-12, max_iterations=200)
        self.assertTrue(info["negative_curvature"])

    def test_wall_guard_cuts_at_the_plane(self):
        """Cut a step that would push a box through the ground plane exactly at the wall."""
        grid = Grid.build((2, 2, 2), pins="none", device=CPU)
        b = Batch.build([grid], CPU)
        b.material = material_from_si(cell_count=grid.C, sample_count=grid.S, kappa=10.0, beta=0.3, device=CPU, **SI)
        b.scene = world_scene(1, 0.0, CPU)
        X = grid.rest.clone()
        X[:, 1] += 0.7  # bottom samples 0.2 cells over the plane's sample-sphere wall (gap 0.7 > r = 0.5)
        V = torch.zeros_like(X)
        V[:, 1] = -0.5
        b.X, b.V, b.X_prev, b.x = X, V, X.clone(), X.clone()
        prepare(b)
        twin = R.build_twin(b)
        settings = ReferenceSettings()
        active = torch.zeros(twin.pairs.count, dtype=torch.bool)
        direction = torch.zeros_like(twin.X)
        direction[:, 1] = -0.5  # the whole box moves 0.5 down: the bottom face would end 0.3 inside
        alpha = R.wall_guard_step(twin, twin.X, direction, active, tolerance=0.5 * settings.active_distance)
        self.assertAlmostEqual(alpha, 0.4, delta=1e-6)
        d, vn = R.pair_depth_and_rate(twin, twin.X + alpha * direction)
        self.assertLessEqual(float(d.max()), 0.0)
        self.assertGreater(float(d.max()), -settings.active_distance)
        self.assertTrue(bool((vn[d > -settings.active_distance] < 0).all()))
        self.assertGreater(int(R.wall_active_set(twin, twin.X + alpha * direction, settings).sum()), 0)
        # a step away from the wall is not cut
        self.assertEqual(R.wall_guard_step(twin, twin.X, -direction, active), 1.0)
        R.release_twin(twin)

    def test_preconditioners_apply_on_free_rows(self):
        """Build every preconditioner of the fallback list at `Y`, where every cell of both boxes still has its
        (float32-rounded) rest shape, and apply it to a free-corner vector; the cell blocks must be finite there
        and the block preconditioner must build without a fallback."""
        b = two_boxes(beta=0.3, mu_f=0.4, velocity=(0.1, -0.3, 0.05), gap=0.4)
        twin = R.build_twin(b)
        load = R.contact_load(twin, twin.Y)
        blocks = R._cell_hessian_blocks(twin, twin.Y)
        self.assertEqual(tuple(blocks.shape), (twin.C, 24, 24))
        self.assertTrue(bool(torch.isfinite(blocks).all()))
        clamped = R._clamp_blocks(blocks)
        self.assertTrue(bool(torch.isfinite(clamped).all()))
        self.assertGreater(float(torch.linalg.eigvalsh(clamped).min()), 0.0)
        # on a deformed cell the explicit determinant agrees with torch's
        F = torch.eye(3, dtype=torch.float64) + 0.1 * torch.randn(
            5, 3, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(2)
        )
        self.assertTrue(torch.allclose(R._det3(F), torch.linalg.det(F), rtol=1e-12, atol=1e-14))
        diag = R._hessian_diagonal(twin, twin.Y, load)
        self.assertTrue(bool(torch.isfinite(diag).all()))
        r = torch.randn_like(twin.Y)
        for name in ("cudss_block", "fusion_ks", "kron", "jacobi"):
            pre, fallbacks = R.build_preconditioner(twin, twin.Y, load, ReferenceSettings(preconditioner=name))
            self.assertEqual(fallbacks, [])
            z = pre.apply(r)
            self.assertEqual(z.shape, r.shape)
            self.assertTrue(bool(torch.isfinite(z).all()))
            self.assertGreater(float((z * r).sum()), 0.0)  # positive definite on this vector
            pre.release()
        pre, fallbacks = R.build_preconditioner(twin, twin.Y, load, ReferenceSettings())
        self.assertEqual((pre.name, fallbacks), ("dense_coupled", []))
        with self.assertRaises(ValueError):
            R.build_preconditioner(twin, twin.Y, load, ReferenceSettings(preconditioner="other"))
        R.release_twin(twin)


class TestBeam(unittest.TestCase):
    def test_tiny_beam_matches_dense_newton(self):
        """Converge the tiny clamped beam and match an unconstrained dense Newton solve of the same problem."""
        _, b = beam((2, 2, 4), bend=0.5)
        settings = ReferenceSettings(residual_tolerance=1e-10, lbfgs_iterations=50)
        sol = R.solve_reference(b, settings, two_start=True, two_start_seed=3)
        cert = sol.certificate
        self.assertEqual(cert.status, "converged")
        self.assertLessEqual(cert.residual_projected, 1e-10 * cert.residual_start)
        self.assertEqual((cert.active_set_size, cert.wall_active_count, cert.load_rounds), (0, 0, 1))
        self.assertTrue(cert.two_start.agree)
        twin = R.build_twin(b)
        x_dense = dense_newton(twin, twin.Y, sol.load)
        self.assertLess(rms_free(twin, x_dense - sol.x_star), 1e-9 * max(sol.rms_Y_star, 1e-3))
        self.assertTrue(torch.equal(sol.x_star[twin.pinned], twin.Y[twin.pinned]))  # pinned corners eliminated
        Phi, res = R.recheck_reference(twin, sol.x_star, sol.load, settings)
        self.assertAlmostEqual(Phi, cert.Phi_star, delta=1e-12 * abs(cert.Phi_star))
        self.assertAlmostEqual(res, cert.residual_projected, delta=1e-12 * cert.residual_start)
        self.assertLess(sol.Phi_star, sol.Phi_Y)
        self.assertGreater(sol.rho_floor, 0.0)
        self.assertLess(sol.rho_floor, 1e-3)
        R.release_twin(twin)

    def test_build_beam_converges_to_1e9(self):
        """Converge the `fem_accuracy` beam (4000 cells, Kron fusion preconditioner) to 1e-9 of the start residual."""
        grid, b = fa.build_beam(CPU, False, TrainConfig())
        fa.set_material(b, grid, fa.SCENARIOS["extension"], TrainConfig(), CPU)
        X = grid.rest.clone()
        b.X, b.V, b.X_prev, b.x = X, torch.zeros_like(X), X.clone(), X.clone()
        prepare(b)
        sol = R.solve_reference(b, ReferenceSettings(residual_tolerance=1e-9, lbfgs_iterations=30))
        cert = sol.certificate
        self.assertEqual(cert.status, "converged")
        self.assertLessEqual(cert.residual_projected, 1e-9 * cert.residual_start)
        self.assertEqual(cert.preconditioner, "fusion_ks")  # the dense block cap sends the 4961 corners here
        self.assertEqual(cert.preconditioner_fallbacks, ["cudss_block"])
        self.assertEqual((cert.inverted_Y, cert.inverted_star), (0, 0))
        self.assertGreater(sol.rms_Y_star, 0.0)


class TestTwoBody(unittest.TestCase):
    def test_frictionless_contact_matches_dense_newton(self):
        """Converge two frictionless boxes in contact and match an unconstrained dense Newton solve of the same
        problem. The dense solve uses the same held-weight Hessian (inexact on body pairs, module docstring), so
        it converges linearly; the two points are compared by their residuals and agree within 1e-6 relative."""
        b = two_boxes(beta=0.0, mu_f=0.0, velocity=(0.0, -0.2, 0.0), gap=0.4)
        settings = ReferenceSettings()
        sol = R.solve_reference(b, settings, two_start=True, two_start_seed=5)
        cert = sol.certificate
        self.assertEqual(cert.status, "converged")
        self.assertTrue(cert.active_set_consistent)
        self.assertLessEqual(cert.residual_projected, 1e-8 * cert.residual_start)
        self.assertEqual((cert.active_set_size, cert.wall_active_count, cert.load_rounds), (0, 0, 1))
        self.assertEqual(cert.redetect_fraction, 1.0)
        self.assertEqual(cert.preconditioner_builds, 1)  # frictionless: one round, one build
        self.assertTrue(cert.two_start.agree)
        self.assertTrue(cert.two_start.both_converged)
        twin = R.build_twin(b)
        d, _ = R.pair_depth_and_rate(twin, sol.x_star)
        self.assertGreater(int((d > 0).sum()), 0)  # the boxes rest in (smooth) penetration
        tolerance = 1e-8 * cert.residual_start
        x_dense = dense_newton(twin, sol.x_star + 1e-3 * torch.randn_like(sol.x_star), sol.load, tolerance=tolerance)
        _, g_dense = R.frozen_load_energy_and_grad(twin, x_dense, sol.load)
        _, g_star = R.frozen_load_energy_and_grad(twin, sol.x_star, sol.load)
        self.assertLess(R._free_norm(twin, g_dense), tolerance)
        self.assertLess(R._free_norm(twin, g_star), tolerance)
        self.assertLess(rms_free(twin, x_dense - sol.x_star), 1e-6 * sol.rms_Y_star)
        self.assertLess(sol.r_floor, 1e-6)
        self.assertLess(sol.rho_floor, 1e-4)
        R.release_twin(twin)

    def test_resting_box_has_no_wall(self):
        """A box resting exactly on the plane at `X` (`d(X) = 0`, zero velocity) has no damping jump at `d = 0`
        (`vn = -d` there), so the reference must converge to the smooth penetration `d > 0` with no wall-active
        pair and a raw residual within 1e-8 of the start."""
        b = box_on_plane(lift=0.5, velocity_y=0.0)
        twin = R.build_twin(b)
        d_X, vn_X = R.pair_depth_and_rate(twin, twin.X)
        self.assertGreater(int(twin.pairs.valid.sum()), 0)
        self.assertTrue(bool((d_X[twin.pairs.valid].abs() < 1e-12).all()))  # on the wall at X
        self.assertTrue(bool((vn_X.abs() < 1e-12).all()))
        d_Y, vn_Y = R.pair_depth_and_rate(twin, twin.Y)
        self.assertTrue(bool(((vn_Y + d_Y).abs() < 1e-12).all()))  # vn + d constant: zero rate at d = 0
        self.assertTrue(bool((R.wall_rate(twin, d_Y, vn_Y, d_Y, vn_Y) >= -1e-12).all()))
        R.release_twin(twin)
        settings = ReferenceSettings()
        sol = R.solve_reference(b, settings)
        cert = sol.certificate
        self.assertEqual(cert.status, "converged", sol.log)
        self.assertTrue(cert.active_set_consistent)
        self.assertEqual((cert.wall_active_count, cert.active_set_size), (0, 0))
        self.assertLessEqual(cert.residual_raw, 1e-8 * cert.residual_start)
        self.assertLessEqual(cert.residual_projected, 1e-8 * cert.residual_start)
        twin = R.build_twin(b)
        d, _ = R.pair_depth_and_rate(twin, sol.x_star)
        self.assertTrue(bool((d[twin.pairs.valid] > 0).all()))  # smooth penetration under the load
        Phi, res = R.recheck_reference(twin, sol.x_star, sol.load, settings)
        self.assertLessEqual(res, 1e-8 * cert.residual_start)
        self.assertAlmostEqual(Phi, cert.Phi_star, delta=1e-12 * max(abs(cert.Phi_star), 1e-300))
        R.release_twin(twin)

    def test_wall_active_frictional_state_certificate(self):
        """Converge a box falling onto another with damping and friction: every pair sits on its wall and the two
        starts agree."""
        b = two_boxes(beta=0.3, mu_f=0.4, velocity=(0.1, -0.3, 0.05), gap=0.6)
        settings = ReferenceSettings()
        sol = R.solve_reference(b, settings, two_start=True, two_start_seed=7)
        cert = sol.certificate
        self.assertEqual(cert.status, "converged")
        self.assertEqual(cert.stage_b_status, "converged")
        self.assertTrue(cert.active_set_consistent)
        self.assertFalse(cert.energy_increased)  # the round ended at or below its start energy (within the slack)
        self.assertLessEqual(cert.energy_increase_rel, R.ENERGY_SLACK)
        self.assertLessEqual(cert.residual_projected, 1e-8 * cert.residual_start)
        self.assertGreater(cert.wall_active_count, 0)
        self.assertEqual(cert.wall_active_count, cert.active_set_size)
        self.assertEqual(int(sol.wall_active.sum()), cert.wall_active_count)
        self.assertGreater(cert.residual_raw, cert.residual_projected)  # the walls carry the rest of the force
        self.assertTrue(cert.two_start.checked)
        self.assertTrue(cert.two_start.same_active_set)
        self.assertTrue(cert.two_start.both_converged)
        self.assertTrue(cert.two_start.agree, cert.two_start)
        twin = R.build_twin(b)
        d, vn = R.pair_depth_and_rate(twin, sol.x_star)
        wall = sol.wall_active
        self.assertTrue(bool((d[wall] < 0).all()) and bool((d[wall] > -settings.active_distance).all()))
        self.assertTrue(bool((vn[wall] < 0).all()))
        # the multipliers push every wall pair into its wall (KKT), and the energy LIDO computes at x* is the
        # frozen-load energy (zero load on the wall pairs)
        tangent = R._TangentSpace(twin, sol.x_star, wall)
        _, g = R.frozen_load_energy_and_grad(twin, sol.x_star, sol.load)
        self.assertGreater(float(tangent.multipliers(g).min()), 0.0)
        self.assertTrue(
            torch.allclose(R.frozen_load_energy(twin, sol.x_star, sol.load), physics.energy(twin, sol.x_star))
        )
        Phi, res = R.recheck_reference(twin, sol.x_star, sol.load, settings)
        self.assertAlmostEqual(Phi, cert.Phi_star, delta=1e-12 * abs(cert.Phi_star))
        self.assertLessEqual(res, 1e-8 * cert.residual_start)
        R.release_twin(twin)

    def test_sliding_friction_converges_through_load_rounds(self):
        """Converge a sliding frictional contact through several lagged-load rounds with Anderson mixing."""
        b = two_boxes(beta=0.3, mu_f=0.4, velocity=(0.1, -0.3, 0.05), gap=0.4)
        sol = R.solve_reference(b, ReferenceSettings())
        cert = sol.certificate
        self.assertEqual(cert.status, "converged")
        self.assertGreater(cert.load_rounds, 1)
        self.assertLess(cert.load_rounds, ReferenceSettings().load_rounds_max)
        self.assertIn(cert.status, ("converged", "converged_loose"))
        self.assertLessEqual(ReferenceSettings().load_tolerance, 1e-6)
        self.assertGreaterEqual(ReferenceSettings().load_accept_tolerance, ReferenceSettings().load_tolerance)
        self.assertEqual(cert.preconditioner_builds, 2)  # after stage A, and again for the first non-zero load
        twin = R.build_twin(b)
        fresh = R.contact_load(twin, sol.x_star)
        _, g_frozen = R.frozen_load_energy_and_grad(twin, sol.x_star, sol.load)
        _, g_fresh = R.frozen_load_energy_and_grad(twin, sol.x_star, fresh)
        # the lagged load settled to the setting's tolerance (relative to the start residual)
        self.assertLess(
            float((g_fresh - g_frozen).norm()), 2 * ReferenceSettings().load_tolerance * cert.residual_start
        )
        R.release_twin(twin)

    def test_redetect_fraction_drops_for_moved_pairs(self):
        """Report the share of stored pairs a fresh detection finds again."""
        b = two_boxes(beta=0.0, mu_f=0.0, velocity=(0.0, -0.2, 0.0), gap=0.4)
        twin = R.build_twin(b)
        self.assertEqual(R.redetect_fraction(twin, b), 1.0)
        b.X[b.corner_obj == 1, 1] += 5.0  # B lifted away: nothing is found again
        self.assertEqual(R.redetect_fraction(twin, b), 0.0)
        R.release_twin(twin)


if __name__ == "__main__":
    unittest.main()
