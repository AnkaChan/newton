# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The physical objective of chapter 2 in SI: the incremental potential of the hex bodies.

Per body the objective is the sum of three terms (design chapter 2, section 2.5), with the lumped corner masses
``m_i`` of ``nio:corner_mass`` and the per-cell material of ``nio:hex``:

- inertia: ``sum_i m_i / (2 dt^2) |x_i - y_i|^2`` over the free corners (``y`` is the inertial prediction);
- elastic: ``sum_c h^3 sum_q w_q Psi(F_cq)`` with the stable Neo-Hookean density
  ``Psi = mu/2 (I_C - 3) + (lambda + mu)/2 (J - 1)^2 - mu (J - 1)`` at the 8 Gauss points of the cell and
  ``F = sum_k x_k (grad N_k)^T``, ``grad N_k = Gq[q, k] / h``; an inverted Gauss point (J <= 0) takes
  ``lambda = INVERSION_LAMBDA_FACTOR x max(mu, lambda)`` (today's ``physics.effective_lambda``);
- damping: ``sum_c eta h^3 / (2 dt) sum_q w_q |C(F_cq) - C_prev_cq|^2``, ``C = F^T F``, the anchor ``C_prev`` taken at
  the step-start positions (NIO's metric damping; ``k_damp`` is ``eta`` [Pa s]).

The contact term is 0 until chapter 3. One float32 Warp kernel per cell and one per corner serve two entry points:
``forces`` (the fused pass of the solver, atomics into one [N] array, pinned rows 0) and ``energy`` (a
``torch.autograd.Function`` returning the per-cell and per-corner energies with ``dE/dx = -forces`` in backward, so a
loss differentiates through a displacement). Everything is flat: no per-body reduction here.
"""

from __future__ import annotations

import contextlib

import numpy as np
import torch
import warp as wp

from ._legacy import GQ, INVERSION_LAMBDA_FACTOR
from .builder import VEC8I

WEIGHT = 1.0 / 8.0  # Gauss weight of the unit cell

mat83 = wp.types.matrix(shape=(8, 3), dtype=wp.float32)


@wp.func
def cofactor(F: wp.mat33) -> wp.mat33:
    """cof(F) = det(F) F^-T, defined at singular F: column j is the cross product of the other two columns."""
    c0 = wp.vec3(F[0, 0], F[1, 0], F[2, 0])
    c1 = wp.vec3(F[0, 1], F[1, 1], F[2, 1])
    c2 = wp.vec3(F[0, 2], F[1, 2], F[2, 2])
    return wp.matrix_from_cols(wp.cross(c1, c2), wp.cross(c2, c0), wp.cross(c0, c1))


@wp.func
def deformation(x: wp.array[wp.vec3], corners: VEC8I, Gq: wp.array2d[wp.vec3], q: int, inv_h: float) -> wp.mat33:
    F = wp.mat33(0.0)
    for k in range(8):
        F += wp.outer(x[corners[k]], Gq[q, k])
    return F * inv_h


@wp.kernel
def damping_anchor_kernel(
    q_prev: wp.array[wp.vec3],
    cells: wp.array[VEC8I],
    cell_h: wp.array[float],
    Gq: wp.array2d[wp.vec3],
    C_prev: wp.array2d[wp.mat33],  # [C, 8] out
):
    c = wp.tid()
    inv_h = 1.0 / cell_h[c]
    for q in range(8):
        F = deformation(q_prev, cells[c], Gq, q, inv_h)
        C_prev[c, q] = wp.transpose(F) * F


@wp.kernel
def cell_kernel(
    x: wp.array[wp.vec3],
    cells: wp.array[VEC8I],
    cell_h: wp.array[float],
    mu: wp.array[float],
    lam: wp.array[float],
    eta: wp.array[float],
    C_prev: wp.array2d[wp.mat33],
    Gq: wp.array2d[wp.vec3],
    inv_dt: float,
    inv_factor: float,  # lambda at an inverted Gauss point = inv_factor x max(mu, lambda); 0 = off
    fused: int,  # 0: cell_energy[c], grad_cells[c, k]; 1: forces[cells[c][k]] -= grad
    cell_energy: wp.array[float],
    grad_cells: wp.array2d[wp.vec3],
    forces: wp.array[wp.vec3],
):
    c = wp.tid()
    corners = cells[c]
    h = cell_h[c]
    inv_h = 1.0 / h
    w3 = WEIGHT * h * h * h
    w2 = WEIGHT * h * h
    mu_c = mu[c]
    lam_c = lam[c]
    eta_dt = eta[c] * inv_dt
    E = float(0.0)
    G = mat83()
    for q in range(8):
        F = deformation(x, corners, Gq, q, inv_h)
        J = wp.determinant(F)
        lam_q = lam_c
        if inv_factor > 0.0 and J <= 0.0:
            lam_q = inv_factor * wp.max(mu_c, lam_c)
        lam_nh = lam_q + mu_c
        Jm1 = J - 1.0
        psi = 0.5 * mu_c * (wp.ddot(F, F) - 3.0) + 0.5 * lam_nh * Jm1 * Jm1 - mu_c * Jm1
        D = wp.transpose(F) * F - C_prev[c, q]
        psi_d = 0.5 * eta_dt * wp.ddot(D, D)
        E += w3 * (psi + psi_d)
        P = mu_c * F + (lam_nh * Jm1 - mu_c) * cofactor(F) + (2.0 * eta_dt) * (F * D)
        for k in range(8):
            g = w2 * (P * Gq[q, k])  # dE_c / dx_k from this Gauss point
            G[k, 0] = G[k, 0] + g[0]
            G[k, 1] = G[k, 1] + g[1]
            G[k, 2] = G[k, 2] + g[2]
    if fused == 0:
        cell_energy[c] = E
        for k in range(8):
            grad_cells[c, k] = wp.vec3(G[k, 0], G[k, 1], G[k, 2])
    else:
        for k in range(8):
            wp.atomic_add(forces, corners[k], wp.vec3(-G[k, 0], -G[k, 1], -G[k, 2]))


@wp.kernel
def corner_kernel(
    x: wp.array[wp.vec3],
    inertia: wp.array[wp.vec3],
    mass: wp.array[float],
    pinned: wp.array[wp.bool],
    inv_dt2: float,
    fused: int,  # 0: corner_energy[n]; 1: forces[n] -= m (x - y) / dt^2, pinned rows 0
    corner_energy: wp.array[float],
    forces: wp.array[wp.vec3],
):
    n = wp.tid()
    if pinned[n]:
        if fused == 0:
            corner_energy[n] = 0.0
        else:
            forces[n] = wp.vec3(0.0)
        return
    dx = x[n] - inertia[n]
    k = mass[n] * inv_dt2
    if fused == 0:
        corner_energy[n] = 0.5 * k * wp.dot(dx, dx)
    else:
        forces[n] = forces[n] - k * dx


def _as_warp(value, dtype, device):
    """A Warp array aliasing a torch tensor (no copy, no grad) or the given Warp array."""
    if isinstance(value, torch.Tensor):
        return wp.from_torch(value.detach().contiguous(), dtype=dtype, requires_grad=False)
    return value


def _launch(kernel, dim, inputs, device):
    """Launch on Warp's current stream of the device; nothing for dim 0. The caller aligns Warp and torch: SolverNIO
    runs torch on Warp's stream inside ``step`` and Warp on torch's stream outside it (``aligned_streams``)."""
    if dim == 0:
        return
    wp.launch(kernel, dim=dim, inputs=inputs, device=device)


@contextlib.contextmanager
def aligned_streams(device):
    """Warp's current stream = torch's current stream of ``device`` for the block (CUDA only), so that Warp launches
    and torch reads and writes are ordered without events. Not for use inside a capture of Warp's own stream."""
    if not wp.get_device(device).is_cuda:
        yield
        return
    stream = wp.stream_from_torch(torch.cuda.current_stream(wp.device_to_torch(wp.get_device(device))))
    with wp.ScopedStream(stream, sync_enter=True, sync_exit=True):
        yield


class _Energy(torch.autograd.Function):
    """(cell_energy [C], corner_energy [N]) at x; backward returns dE/dx with pinned rows zero."""

    @staticmethod
    def forward(ctx, x, inertia, objective):
        x = x.contiguous()
        device = objective.device
        C, N = objective.cell_count, objective.corner_count
        cell_energy = torch.zeros(C, dtype=torch.float32, device=x.device)
        grad_cells = torch.zeros(C, 8, 3, dtype=torch.float32, device=x.device)
        corner_energy = torch.zeros(N, dtype=torch.float32, device=x.device)
        objective._launch_cells(_as_warp(x, wp.vec3, device), 0, cell_energy, grad_cells, None)
        objective._launch_corners(
            _as_warp(x, wp.vec3, device), _as_warp(inertia, wp.vec3, device), 0, corner_energy, None
        )
        # keep what this forward used: the solver rewrites its inertia buffer and dt at the next step, and the
        # objective's views may be rebuilt by notify_model_changed, while a Trainer may call backward later
        inertia_delta = (x.detach() - inertia.detach()) * (objective.mass_torch * objective.inv_dt2)[:, None]
        inertia_delta = inertia_delta.masked_fill(objective.pinned_torch[:, None], 0.0)
        ctx.save_for_backward(objective.cells_torch, grad_cells, inertia_delta, objective.pinned_torch)
        return cell_energy, corner_energy

    @staticmethod
    def backward(ctx, grad_cell, grad_corner):
        cells, grad_cells, inertia_delta, pinned = ctx.saved_tensors
        grad_x = torch.zeros_like(inertia_delta)
        grad_x.index_add_(0, cells.reshape(-1), (grad_cell[:, None, None] * grad_cells).reshape(-1, 3))
        grad_x = grad_x + grad_corner[:, None] * inertia_delta
        grad_x = grad_x.masked_fill(pinned[:, None], 0.0)
        return grad_x, None, None


class Objective:
    """The SI physical objective of the NIO bodies of one model: reads the chapter 1 tables once, holds the damping
    anchor of the current step, and evaluates forces (fused Warp pass) or energies (autograd)."""

    def __init__(self, model):
        nio = model.nio
        self.device = model.device
        self.cell_count = int(model.custom_frequency_counts.get("nio:hex", 0))
        self.corner_count = int(model.custom_frequency_counts.get("nio:corner", 0))
        self.cells = nio.hex_corners
        body_h = nio.body_h.numpy().astype(np.float32)
        hex_body = nio.hex_body.numpy()
        self.cell_h = wp.array(
            body_h[hex_body] if self.cell_count else np.zeros(0, np.float32), dtype=wp.float32, device=self.device
        )
        self.mu, self.lam, self.eta = nio.hex_k_mu, nio.hex_k_lambda, nio.hex_k_damp
        self.mass = nio.corner_mass
        pinned = nio.corner_inv_mass.numpy() == 0.0
        self.pinned = wp.array(pinned, dtype=wp.bool, device=self.device)
        self.Gq = wp.array(GQ.astype(np.float32), dtype=wp.vec3, device=self.device)  # [8, 8]
        self.C_prev = wp.zeros((self.cell_count, 8), dtype=wp.mat33, device=self.device)
        self.inv_dt = 0.0
        self.inv_dt2 = 0.0
        self.inversion_lambda_factor = float(INVERSION_LAMBDA_FACTOR)
        # torch views for the autograd backward
        self.cells_torch = (
            wp.to_torch(self.cells).to(torch.int64) if self.cell_count else torch.zeros(0, 8, dtype=torch.int64)
        )
        self.mass_torch = wp.to_torch(self.mass)
        self.pinned_torch = wp.to_torch(self.pinned)

    # ------------------------------------------------------------------------------------------------- step
    def set_step(self, corner_q_prev, dt: float) -> None:
        """Fix the step: dt and the damping anchor C_prev = F^T F at the step-start positions."""
        self.inv_dt = 1.0 / float(dt)
        self.inv_dt2 = self.inv_dt * self.inv_dt
        _launch(
            damping_anchor_kernel,
            self.cell_count,
            [_as_warp(corner_q_prev, wp.vec3, self.device), self.cells, self.cell_h, self.Gq, self.C_prev],
            self.device,
        )

    # --------------------------------------------------------------------------------------------- launches
    def _launch_cells(self, x, fused, cell_energy, grad_cells, forces):
        _launch(
            cell_kernel,
            self.cell_count,
            [
                x,
                self.cells,
                self.cell_h,
                self.mu,
                self.lam,
                self.eta,
                self.C_prev,
                self.Gq,
                float(self.inv_dt),
                self.inversion_lambda_factor,
                int(fused),
                _as_warp(cell_energy, wp.float32, self.device),
                _as_warp(grad_cells, wp.vec3, self.device),
                _as_warp(forces, wp.vec3, self.device),
            ],
            self.device,
        )

    def _launch_corners(self, x, inertia, fused, corner_energy, forces):
        _launch(
            corner_kernel,
            self.corner_count,
            [
                x,
                inertia,
                self.mass,
                self.pinned,
                float(self.inv_dt2),
                int(fused),
                _as_warp(corner_energy, wp.float32, self.device),
                _as_warp(forces, wp.vec3, self.device),
            ],
            self.device,
        )

    # ------------------------------------------------------------------------------------------ entry points
    def forces(self, positions, inertia, out) -> None:
        """The fused pass: ``out`` [N] vec3 (Warp array or torch view) = -grad of the objective at ``positions``,
        pinned rows 0. One zero fill and two launches."""
        out_wp = _as_warp(out, wp.vec3, self.device)
        out_wp.zero_()
        x = _as_warp(positions, wp.vec3, self.device)
        self._launch_cells(x, 1, None, None, out_wp)
        self._launch_corners(x, _as_warp(inertia, wp.vec3, self.device), 1, None, out_wp)

    def energy(self, positions: torch.Tensor, inertia: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(cell_energy [C], corner_energy [N]) at ``positions`` [N, 3]; differentiable in ``positions``."""
        return _Energy.apply(positions, inertia, self)

    def energy_and_forces(self, positions, inertia):
        """Convenience for tests and diagnostics: (cell_energy, corner_energy, forces) as torch tensors."""
        pos = positions if isinstance(positions, torch.Tensor) else wp.to_torch(positions)
        ine = inertia if isinstance(inertia, torch.Tensor) else wp.to_torch(inertia)
        with torch.no_grad():
            cell_energy, corner_energy = self.energy(pos, ine)
        forces = torch.zeros_like(pos)
        self.forces(pos, ine, forces)
        return cell_energy, corner_energy, forces
