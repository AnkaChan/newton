# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The SI physical objective of chapter 2 against today's normalised physics (`experiments.lido.physics`)."""

import unittest

import numpy as np
import torch
import warp as wp

from experiments.lido import hex as hx
from experiments.lido import physics
from experiments.lido.batch import Batch
from experiments.lido.grid import Grid
from experiments.lido.units import material_from_si
from experiments.nio import HexMesh, ModelBuilderNIO
from experiments.nio.objective import Objective, aligned_streams

H, DT = 0.05, 1.0 / 60.0
RHO, K_MU, K_LAMBDA, K_DAMP = 1000.0, 1.0e4, 2.0e4, 0.5
GRAVITY = (0.0, 0.0, -9.81)
CELLS = (2, 3, 4)


def lame_to_si():
    e = K_MU * (3 * K_LAMBDA + 2 * K_MU) / (K_LAMBDA + K_MU)
    nu = K_LAMBDA / (2 * (K_LAMBDA + K_MU))
    return e, nu


def device():
    return "cuda:0" if wp.get_cuda_device_count() > 0 else "cpu"


class Scene:
    """One pinned box in both worlds: the legacy batch (cell units, float64, CPU) and the NIO model (SI)."""

    def __init__(self, seed=1, flip_corner=None):
        torch.manual_seed(seed)
        grid = Grid.build(CELLS, "zmin_face")
        b = Batch.build([grid], "cpu", torch.float64)
        e, nu = lame_to_si()
        b.material = material_from_si(
            E=e,
            nu=nu,
            rho=RHO,
            eta=K_DAMP,
            gravity=GRAVITY,
            h=H,
            dt=DT,
            cell_count=grid.C,
            sample_count=grid.S,
            dtype=torch.float64,
        )
        b.X = grid.rest.to(torch.float64) + 0.05 * torch.randn(grid.P, 3, dtype=torch.float64)
        b.X[grid.pinned] = grid.rest[grid.pinned].to(torch.float64)
        b.V = 0.02 * torch.randn(grid.P, 3, dtype=torch.float64)
        b.V[grid.pinned] = 0.0
        b.Y = b.X + b.V + b.material.g[0]
        b.Y[grid.pinned] = b.X[grid.pinned]
        f_prev = hx.gauss_deformation(b.X[b.cells], b.hc)
        b.C_prev = f_prev.transpose(-1, -2) @ f_prev
        b.x = b.Y + 0.03 * torch.randn(grid.P, 3, dtype=torch.float64)
        b.x[grid.pinned] = b.X[grid.pinned]
        if flip_corner is not None:
            b.x[flip_corner] = b.x[flip_corner] + torch.tensor(
                [0.0, 0.0, -2.5], dtype=torch.float64
            )  # inverts its cells
        self.batch, self.grid = b, grid

        mesh = HexMesh.create_box(CELLS, H)
        builder = ModelBuilderNIO()
        body = builder.add_nio_body(
            pos=(0.0, 0.0, 0.0),
            rot=(0.0, 0.0, 0.0, 1.0),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            mesh=mesh,
            density=RHO,
            k_mu=K_MU,
            k_lambda=K_LAMBDA,
            k_damp=K_DAMP,
        )
        builder.pin_corners(body, mesh.corner_lattice[:, 2] == 0)
        self.model = builder.finalize(device=device())
        dev = torch.device(device())
        # the lattice of Grid.build and of HexMesh.create_box number the corners the same way (chapter 1 tests)
        self.q_prev = (H * b.X).to(torch.float32).to(dev)
        self.inertia = (H * b.Y).to(torch.float32).to(dev)
        self.x = (H * b.x).to(torch.float32).to(dev)
        self.scale_energy = K_MU * H**3  # mu_norm h^3, body mode
        self.scale_force = K_MU * H**2


class TestObjectiveAgainstLegacyPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def check_scene(self, scene):
        b = scene.batch
        objective = Objective(scene.model)
        with aligned_streams(scene.model.device):
            objective.set_step(scene.q_prev, DT)
            cell_energy, corner_energy, forces = objective.energy_and_forces(scene.x, scene.inertia)
        e_el, e_damp = physics.elastic_damping(b, b.x)
        np.testing.assert_allclose(
            cell_energy.cpu().numpy(), ((e_el + e_damp) * scene.scale_energy).numpy(), rtol=2e-4, atol=1e-9
        )
        np.testing.assert_allclose(
            corner_energy.cpu().numpy(), (physics.inertia(b, b.x) * scene.scale_energy).numpy(), rtol=2e-4, atol=1e-9
        )
        _e, g = physics.energy_and_grad(b, b.x)
        expected_forces = (-g * scene.scale_force).numpy()
        np.testing.assert_allclose(
            forces.cpu().numpy(), expected_forces, rtol=2e-4, atol=1e-6 * np.abs(expected_forces).max()
        )
        pinned = scene.grid.pinned_mask.numpy()
        np.testing.assert_array_equal(forces.cpu().numpy()[pinned], 0.0)
        np.testing.assert_array_equal(corner_energy.cpu().numpy()[pinned], 0.0)

    def test_energies_and_forces_match_the_torch_reference(self):
        self.check_scene(Scene(seed=1))

    def test_inverted_cell_uses_the_stiffened_lambda(self):
        scene = Scene(seed=2, flip_corner=int(np.nonzero(scene_free_corner())[0][0]))
        b = scene.batch
        f_c = hx.gauss_deformation(b.x[b.cells], b.hc)
        self.assertTrue(bool((torch.linalg.det(f_c) <= 0).any()), "the flipped corner must invert a Gauss point")
        self.check_scene(scene)

    def test_energy_autograd_matches_the_forces(self):
        scene = Scene(seed=3)
        objective = Objective(scene.model)
        with aligned_streams(scene.model.device):
            objective.set_step(scene.q_prev, DT)
            _c, _n, forces = objective.energy_and_forces(scene.x, scene.inertia)
            x = scene.x.clone().requires_grad_(True)
            cell_energy, corner_energy = objective.energy(x, scene.inertia)
            self.assertTrue(cell_energy.requires_grad and corner_energy.requires_grad)
            (grad,) = torch.autograd.grad(cell_energy.sum() + corner_energy.sum(), x)
        np.testing.assert_allclose(
            grad.cpu().numpy(), -forces.cpu().numpy(), rtol=1e-5, atol=1e-6 * float(forces.abs().max())
        )

    def test_backward_uses_the_values_of_its_forward(self):
        """Review round 1 of PR #4 (Astra): a later set_step or a rewritten inertia buffer must not change the
        gradient of an energy evaluated earlier."""
        scene = Scene(seed=5)
        objective = Objective(scene.model)
        inertia = scene.inertia.clone()
        with aligned_streams(scene.model.device):
            objective.set_step(scene.q_prev, DT)
            x = scene.x.clone().requires_grad_(True)
            cell_energy, corner_energy = objective.energy(x, inertia)
            loss = cell_energy.sum() + corner_energy.sum()
            (reference,) = torch.autograd.grad(loss, x, retain_graph=True)
            objective.set_step(scene.q_prev, 2 * DT)
            inertia.add_(1.0)
            (delayed,) = torch.autograd.grad(loss, x)
        np.testing.assert_allclose(delayed.cpu().numpy(), reference.cpu().numpy(), rtol=1e-6, atol=1e-9)

    def test_energy_is_a_sum_of_si_terms(self):
        """Doubling dt quarters the inertia term and halves the damping term; the elastic term does not move."""
        scene = Scene(seed=4)
        objective = Objective(scene.model)
        with aligned_streams(scene.model.device):
            objective.set_step(scene.q_prev, DT)
            _c1, n1, _f = objective.energy_and_forces(scene.x, scene.inertia)
            objective.set_step(scene.q_prev, 2 * DT)
            c2, n2, _f = objective.energy_and_forces(scene.x, scene.inertia)
        np.testing.assert_allclose(n2.cpu().numpy(), n1.cpu().numpy() / 4, rtol=1e-5, atol=1e-10)
        b = scene.batch
        e_el, e_damp = physics.elastic_damping(b, b.x)
        expected = (e_el + 0.5 * e_damp) * scene.scale_energy
        np.testing.assert_allclose(c2.cpu().numpy(), expected.numpy(), rtol=2e-4, atol=1e-9)


def scene_free_corner():
    """A free corner of the (2, 3, 4) box pinned at z = 0: the first corner with z = 4 (lattice order, z fastest)."""
    grid = Grid.build(CELLS, "zmin_face")
    return (grid.rest[:, 2] == CELLS[2]).numpy()


if __name__ == "__main__":
    unittest.main()
