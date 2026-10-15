# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""ADMM-PD baseline on the hex incremental potential: the local/global method with an exact per-cell local step.

Projective Dynamics (Bouaziz et al. 2014) alternates a local step per element (project the element's strain onto a
constraint set) with one global least-squares solve on a fixed, prefactored matrix. Its constraint energies cannot
represent the stable Neo-Hookean potential of `physics`; the ADMM form of the method (Overby, Brown, Li, Narain
2017, "ADMM supseteq Projective Dynamics") can: the local step becomes the proximal operator of the exact element
energy, the global step stays the fixed quadratic solve. This module runs that method on the beam tests of
`fem_accuracy`, on the SAME discretisation (10 x 10 x 40 trilinear hexes, 8 Gauss points), the same material, time
step, schedules and metrics, so it is the "exact local step" counterpart of the learned solver: LIDO predicts the
per-Gauss-point target increments with a network and fuses them on I_3 (x) K_s; ADMM-PD computes the targets by a
per-Gauss-point Newton solve and fuses them on diag(M / dt^2) + rho I_3 (x) K_s.

Split (normalised units of `units.material_from_si`: h = dt = mu = 1). The incremental potential is

    E(x) = sum_i rho_n m_i / 2 |x_i - Y_i|^2 + sum_c sum_q w_q [ psi(F_cq) + eta_n / 2 |F_cq^T F_cq - C_cq^prev|^2 ],

F_cq = B_cq x the deformation gradient of cell c at Gauss point q (linear in the corners), w_q = 1/8, Y the inertial
target with gravity. With one strain variable z_cq per Gauss point and the scaled dual u_cq, the ADMM iteration is

    local   z_cq <- argmin_z  psi(z) + eta_n / 2 |z^T z - C^prev|^2 + rho / 2 |z - (B_cq x + u_cq)|^2  (9 unknowns)
    dual    u_cq <- u_cq + B_cq x - z_cq
    global  (diag(rho_n m) + rho K) d = rho B^T W (z - u - B Y),  x = Y + d,  K = I_3 (x) K_s, pinned rows d = 0.

The penalty weight rho is the material stiffness scale: rho = weight_scale (mu + lambda + 2 eta / dt) / mu, the
linearised Neo-Hookean weight of Overby et al. plus the damping's effective modulus (the damping term linearises to
2 eta / dt |sym dF|^2). The local step is a safeguarded Newton method per Gauss point (analytic 9 x 9 Hessian of the
stable Neo-Hookean density with Newton's parameter mapping and the inversion stiffening of `physics.effective_lambda`,
of the damping term and of the proximal term; the modified Cholesky of Gill, Murray and Wright; the step clipped to
unit length, its halvings down to 1/16 and two gradient steps are evaluated and the lowest energy is kept), `newton_iters` iterations warm-started from the previous z; the
energy is separable over Gauss points, so the proximal operator of the cell energy over the cell's strains is
exactly the product of these 32 000 independent 9-dimensional problems. The global step uses the dense inverse of
the free block of diag(rho_n m) + rho K_s (one scalar matrix, shared by the three coordinates; 4840 x 4840 on the
clamped beam), built once per pin set in float64 and applied in float32 as one matmul; the release of the far face
rebuilds it. The whole iteration (local + dual + global) is torch.compiled pointwise code captured in one CUDA graph;
`begin_substep` (Y, B Y, C^prev, the ADMM reset z = B Y, u = 0) is a second graph.

    python -m experiments.lido.pd_baseline --iterations 1 2 4 8 16 32 64 --out generated/pd_baseline_20261007 --device cuda:0

Writes <out>/pd_K<K>/<scenario>/{metrics.json, run.json, residuals.npz, trajectory.npz} in the layout of
`fem_accuracy`: the metrics of `fem_accuracy.compute_metrics`, the free-corner force residual of OUR hex potential at
the inertial guess and at PD's end-of-substep positions (`Step.prepare` + `physics.energy_and_grad`, exactly as
`fem_accuracy_vbd_residual` evaluates VBD), and the wall time per substep with the local and global parts timed
separately (one-off factorisation reported apart).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import fem_accuracy as fa
from . import hex as hx
from . import physics
from .units import material_from_si

Tensor = torch.Tensor

ITERATION_COUNTS = (1, 2, 4, 8, 16, 32, 64)
DEFAULT_NEWTON_ITERS = 1  # one warm-started Newton step per Gauss point: 2 and 3 gave the same residuals per iteration
DEFAULT_WEIGHT_SCALE = 2.0  # rho = 2 (mu + lambda + 2 eta/dt): the best K <= 16 residuals of the one-substep sweeps
PIVOT_FLOOR = 0.05  # modified Cholesky: pivots below PIVOT_FLOOR rho are raised to it (indefinite Hessians)


# ----------------------------------------------------------------------------------------- 3 x 3 pointwise algebra


def _m3(a: Tensor, b: Tensor) -> Tensor:
    """a @ b for [...,3,3] as multiply-sums (fusable; the batched tiny GEMM is far slower)."""
    return (a[..., :, :, None] * b[..., None, :, :]).sum(-2)


def _m3_tn(a: Tensor, b: Tensor) -> Tensor:
    """a^T @ b."""
    return (a[..., :, :, None] * b[..., :, None, :]).sum(-3)


def _cross(a: Tensor, b: Tensor) -> Tensor:
    return torch.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        -1,
    )


def cofactor(F: Tensor) -> Tensor:
    """cof(F) = dJ/dF for [...,3,3]: columns f1 x f2, f2 x f0, f0 x f1."""
    f0, f1, f2 = F[..., :, 0], F[..., :, 1], F[..., :, 2]
    return torch.stack([_cross(f1, f2), _cross(f2, f0), _cross(f0, f1)], -1)


def d_cofactor(F: Tensor, dF: Tensor) -> Tensor:
    """Directional derivative of cof(F) along dF (broadcasting)."""
    f0, f1, f2 = F[..., :, 0], F[..., :, 1], F[..., :, 2]
    d0, d1, d2 = dF[..., :, 0], dF[..., :, 1], dF[..., :, 2]
    return torch.stack(
        [
            _cross(d1, f2) + _cross(f1, d2),
            _cross(d2, f0) + _cross(f2, d0),
            _cross(d0, f1) + _cross(f0, d1),
        ],
        -1,
    )


def det3(F: Tensor, cof: Tensor | None = None) -> Tensor:
    cof = cofactor(F) if cof is None else cof
    return (F[..., :, 0] * cof[..., :, 0]).sum(-1)


def gauss_deformation(x_cells: Tensor, Gq: Tensor) -> Tensor:
    """F at the 8 Gauss points [C,8,3,3] from the gathered corners [C,8,3] (`hex.gauss_deformation`)."""
    return torch.einsum("ckr,qka->cqra", x_cells, Gq)


# ----------------------------------------------------------------------------- the Gauss-point energy and its prox


def _lambda_nh(J: Tensor, lam: float) -> Tensor:
    """Newton's lambda_NH / mu = effective lambda / mu + 1 with the inversion stiffening of `physics`.

    `torch.zeros_like(J) + lam`, not `torch.full_like(J, lam)`: under torch.compile the fill value of `full_like`
    must be a concrete number, so every distinct `lam` compiled its own graph (about 80 s each; the multi-body
    states of the convergence study have one material per body). The sum keeps `lam` symbolic: one graph serves
    every material (checked 2026-10-15: identical results to 1e-7, one graph for four materials)."""
    return physics.effective_lambda(torch.zeros_like(J) + lam, J) + 1.0


def point_energy(F: Tensor, T: Tensor, C0: Tensor, lam: float, eta: float, rho: float) -> Tensor:
    """psi_SNH(F) + eta/2 |F^T F - C0|^2 + rho/2 |F - T|^2 per point [...]; mu = 1 (`physics.stable_neo_hookean`)."""
    cof = cofactor(F)
    J = det3(F, cof)
    I_C = (F * F).sum((-1, -2))
    psi = 0.5 * (I_C - 3.0) + 0.5 * _lambda_nh(J, lam) * (J - 1.0) ** 2 - (J - 1.0)
    D = _m3_tn(F, F) - C0
    return psi + 0.5 * eta * (D * D).sum((-1, -2)) + 0.5 * rho * ((F - T) ** 2).sum((-1, -2))


def point_grad_hess(F: Tensor, T: Tensor, C0: Tensor, lam: float, eta: float, rho: float) -> tuple[Tensor, Tensor]:
    """Gradient [n,9] and Hessian [n,9,9] of `point_energy` (row-major vec of F); the Hessian is assembled by applying
    the analytic Hessian-vector product to the nine basis matrices."""
    n = F.shape[0]
    cof = cofactor(F)
    J = det3(F, cof)
    lnh = _lambda_nh(J, lam)
    coef = lnh * (J - 1.0) - 1.0  # d psi / dJ
    D = _m3_tn(F, F) - C0
    g = F + coef[..., None, None] * cof + (2.0 * eta) * _m3(F, D) + rho * (F - T)
    dF = torch.eye(9, dtype=F.dtype, device=F.device).view(1, 9, 3, 3)
    Fb, cofb, Db = F[:, None], cof[:, None], D[:, None]
    hv = (
        (1.0 + rho) * dF
        + lnh[:, None, None, None] * (cofb * dF).sum((-1, -2), keepdim=True) * cofb
        + coef[:, None, None, None] * d_cofactor(Fb, dF)
        + (2.0 * eta) * (_m3(dF, Db) + _m3(Fb, _m3_tn(dF, Fb) + _m3_tn(Fb, dF)))
    )
    return g.reshape(n, 9), hv.reshape(n, 9, 9).transpose(1, 2)


def solve_spd(H: Tensor, g: Tensor, floor: float) -> Tensor:
    """x = H~^-1 g for a batch of small symmetric matrices [n,k,k] with the modified Cholesky of Gill, Murray and
    Wright (1981; Nocedal and Wright, Algorithm 3.4): pivot d_j = max(|c_jj|, theta_j^2 / beta^2, floor), theta_j the
    largest off-diagonal element of the column, beta^2 = max(max_i |H_ii|, max_{i != j} |H_ij| / sqrt(k^2 - 1), floor).
    H~ = H + E is positive definite with E = 0 when H is safely positive definite, and the bounded factor keeps the
    direction's scale sane when H is indefinite. All pointwise over the batch so torch.compile fuses it into a few
    kernels."""
    k = H.shape[-1]

    def vmax(values):
        out = values[0]
        for v in values[1:]:
            out = torch.maximum(out, v)
        return out

    gamma = vmax([H[:, i, i].abs() for i in range(k)])
    xi = vmax([H[:, i, j].abs() for i in range(k) for j in range(i + 1, k)])
    beta2 = torch.clamp(torch.maximum(gamma, xi / math.sqrt(k * k - 1)), min=floor)
    L = [[None] * k for _ in range(k)]
    for j in range(k):
        c_jj = H[:, j, j] - sum(L[j][m] * L[j][m] for m in range(j))
        c = [H[:, i, j] - sum(L[i][m] * L[j][m] for m in range(j)) for i in range(j + 1, k)]
        d = torch.clamp(c_jj.abs(), min=floor)
        if c:
            d = torch.maximum(d, vmax([v.abs() for v in c]) ** 2 / beta2)
        L[j][j] = torch.sqrt(d)
        for i, v in zip(range(j + 1, k), c, strict=True):
            L[i][j] = v / L[j][j]
    y = []
    for i in range(k):
        y.append((g[:, i] - sum(L[i][m] * y[m] for m in range(i))) / L[i][i])
    x = [None] * k
    for i in reversed(range(k)):
        x[i] = (y[i] - sum(L[m][i] * x[m] for m in range(i + 1, k))) / L[i][i]
    return torch.stack(x, -1)


STEP_CLIP = 1.0  # trust region on the Newton step, in deformation-gradient units
GRADIENT_STEPS = (0.1, 0.02)  # gradient-descent candidates (1 / stiffness scale) tried alongside the Newton halvings
SMALL_STEP = 1e-2  # Newton steps shorter than this (deformation-gradient units) are taken without the energy test


def local_step(
    z: Tensor, T: Tensor, C0: Tensor, lam: float, eta: float, rho: float, iters: int, floor: float
) -> Tensor:
    """The proximal operator of the Gauss-point energy: `iters` safeguarded Newton iterations from z [n,3,3]. Each
    iteration evaluates the energy at the (clipped) Newton step and its halvings down to 1/16 and at two gradient
    steps, and keeps the lowest; a point whose candidates all increase the energy stays put."""
    F = z
    for _ in range(iters):
        g, H = point_grad_hess(F, T, C0, lam, eta, rho)
        s = solve_spd(H, g, floor)
        s = (s * torch.clamp(STEP_CLIP / s.norm(dim=-1, keepdim=True).clamp_min(1e-30), max=1.0)).view(-1, 3, 3)
        g = g.view(-1, 3, 3)
        f_best = point_energy(F, T, C0, lam, eta, rho)
        F_best = F
        candidates = [F - alpha * s for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625)]
        candidates += [F - a * g for a in GRADIENT_STEPS]
        for F_try in candidates:
            f_try = point_energy(F_try, T, C0, lam, eta, rho)
            better = f_try < f_best
            F_best = torch.where(better[..., None, None], F_try, F_best)
            f_best = torch.where(better, f_try, f_best)
        # near convergence the energy differences fall below roundoff and the comparison would stall the iteration:
        # a short Newton step (a descent direction of the modified Hessian) is taken as it is
        small = (s * s).sum((-1, -2), keepdim=True) < SMALL_STEP**2
        F = torch.where(small, F - s, F_best)
    return F


# ---------------------------------------------------------------------------------------------- the ADMM solver


def admm_weight(lam: float, eta: float, weight_scale: float) -> float:
    """rho in normalised units: weight_scale (mu + lambda + 2 eta / dt) / mu."""
    return weight_scale * (1.0 + lam + 2.0 * eta)


def assemble_scalar_stiffness(cells: Tensor, P: int, device) -> Tensor:
    """K_s [P,P] float64 = assembled sum_q w_q g_q g_q^T of the unit hex (`fusion.cell_block` on any cell table)."""
    A = torch.einsum("q,qka,qla->kl", hx.WEIGHTS, hx.GQ, hx.GQ).to(device)
    C = cells.shape[0]
    rows = cells[:, :, None].expand(C, 8, 8).reshape(-1)
    cols = cells[:, None, :].expand(C, 8, 8).reshape(-1)
    K = torch.zeros(P, P, dtype=torch.float64, device=device)
    K.index_put_((rows, cols), A[None].expand(C, 8, 8).reshape(-1), accumulate=True)
    return K


def global_matrix(cells: Tensor, mass_weight: Tensor, rho: float, free: Tensor) -> Tensor:
    """The free block of diag(mass_weight) + rho K_s, float64 [Nf,Nf] (symmetric positive definite when a corner is
    pinned or the mass weights are positive)."""
    K = assemble_scalar_stiffness(cells, mass_weight.shape[0], mass_weight.device)
    A = rho * K + torch.diag(mass_weight.to(torch.float64))
    return A[free][:, free]


class ADMMSolver:
    """ADMM-PD on one hex grid with a fixed pin set; state in normalised units (cells, steps).

    The state is carried as DISPLACEMENTS from the rest lattice (F = I + B d): positions of up to 40 cells in float32
    would leave the deformation gradients only ~2e-6 accurate, a force-residual floor of about 1 N on the beam.
    Static buffers (read by the captured graphs): U, V (displacement and velocity at the step start, `set_state`),
    pin_disp (displacement of the pinned corners for this substep, `set_pinned`). `begin_substep` sets the inertial
    target Yd, B Y, C_prev and resets z, u, xd; `iteration` runs one local + dual + global sweep; `positions()` is
    rest + xd.
    """

    def __init__(
        self,
        grid,
        material,
        weight_scale: float = DEFAULT_WEIGHT_SCALE,
        newton_iters: int = DEFAULT_NEWTON_ITERS,
        pivot_floor: float = PIVOT_FLOOR,
        compile_local: bool = True,
        dtype=torch.float32,
        material_as_tensors: bool = False,
    ):
        """`material_as_tensors`: carry lam, eta and rho as 0-d tensors instead of Python floats, for a local step
        compiled once and shared by solvers with different materials (torch.compile specialises on Python floats,
        one graph per material, even with specialize_float off: `___as_tensor(eta).item()` guards, 2026-10-15)."""
        dev = grid.device
        self.device, self.dtype = dev, dtype
        self.rest = grid.rest.to(dtype)
        self.cells = grid.cells
        self.free = grid.free
        self.pinned_idx = grid.pinned
        self.pinned = grid.pinned_mask
        self.N, self.C = grid.P, grid.C
        self.lam = float(material.lam[0])
        self.rho_n = float(material.rho[0])
        self.eta = float(material.eta[0])
        self.g = material.g[0].to(dtype)
        self.rho = admm_weight(self.lam, self.eta, weight_scale)
        if material_as_tensors:
            self.lam, self.eta, self.rho = (
                torch.tensor(v, dtype=dtype, device=dev) for v in (self.lam, self.eta, self.rho)
            )
        self.weight_scale, self.newton_iters, self.pivot_floor = weight_scale, newton_iters, pivot_floor
        self.mass_weight = (self.rho_n * grid.mass).masked_fill(self.pinned, 0.0)
        hc = hx.HexConstants.get(dev, dtype)
        self.Gq, self.w = hc.Gq, hc.weights
        self.eye = torch.eye(3, dtype=dtype, device=dev)
        t0 = time.perf_counter()
        A = global_matrix(self.cells, self.mass_weight, self.rho, self.free)
        self.A_ff = A
        self.A_inv = torch.cholesky_inverse(torch.linalg.cholesky(A)).to(dtype)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        self.factor_seconds = time.perf_counter() - t0
        z = lambda *shape: torch.zeros(*shape, dtype=dtype, device=dev)  # noqa: E731
        self.U, self.V, self.Yd, self.xd = z(self.N, 3), z(self.N, 3), z(self.N, 3), z(self.N, 3)
        self.pin_disp = z(self.pinned_idx.numel(), 3)
        self.F_Y, self.z, self.u, self.C_prev = (
            z(self.C, 8, 3, 3),
            z(self.C, 8, 3, 3),
            z(self.C, 8, 3, 3),
            z(self.C, 8, 3, 3),
        )
        self._local = torch.compile(local_step, dynamic=False) if compile_local else local_step

    # ----------------------------------------------------------------------------------------- state access
    def set_state(self, X: Tensor, V: Tensor) -> None:
        """Positions X [N,3] and velocities V [N,3] (cells, cells per step) at the step start."""
        self.U.copy_(X - self.rest)
        self.V.copy_(V)

    def set_pinned(self, positions: Tensor) -> None:
        """Positions of the pinned corners (in `pinned_idx` order) for the end of this substep."""
        self.pin_disp.copy_(positions - self.rest[self.pinned_idx])

    def positions(self) -> Tensor:
        return self.rest + self.xd

    # -------------------------------------------------------------------------------- the pieces (all in place)
    def deformation(self, d: Tensor) -> Tensor:
        """F = I + B d at the Gauss points [C,8,3,3] from the displacements d [N,3]."""
        return self.eye + gauss_deformation(d.index_select(0, self.cells.reshape(-1)).view(self.C, 8, 3), self.Gq)

    def begin_substep(self) -> None:
        Yd = self.U + self.V + self.g
        Yd = torch.where(self.pinned[:, None], self.U, Yd)
        Yd = Yd.index_copy(0, self.pinned_idx, self.pin_disp)
        self.Yd.copy_(Yd)
        self.F_Y.copy_(self.deformation(Yd))
        F_prev = self.deformation(self.U)
        self.C_prev.copy_(_m3_tn(F_prev, F_prev))
        self.xd.copy_(Yd)
        self.z.copy_(self.F_Y)
        self.u.zero_()

    def local(self) -> None:
        T = self.deformation(self.xd) + self.u
        n = self.C * 8
        z = self._local(
            self.z.view(n, 3, 3),
            T.reshape(n, 3, 3),
            self.C_prev.view(n, 3, 3),
            self.lam,
            self.eta,
            self.rho,
            self.newton_iters,
            self.pivot_floor,
        )
        self.z.copy_(z.view(self.C, 8, 3, 3))
        self.u.copy_(T - self.z)

    def global_(self) -> None:
        contrib = torch.einsum("q,cqra,qka->ckr", self.w, self.z - self.u - self.F_Y, self.Gq)
        b = torch.zeros(self.N, 3, dtype=self.dtype, device=self.device).index_add_(
            0, self.cells.reshape(-1), contrib.reshape(-1, 3)
        )
        d_free = self.A_inv @ (self.rho * b.index_select(0, self.free))
        self.xd.copy_(self.Yd.index_add(0, self.free, d_free))

    def iteration(self) -> None:
        self.local()
        self.global_()

    def end_substep(self) -> tuple[Tensor, Tensor]:
        """(X_new, V_new) after the iterations: free rows move to the candidate, V = xd - U; pinned rows V = 0."""
        V_new = (self.xd - self.U).masked_fill(self.pinned[:, None], 0.0)
        return self.positions(), V_new

    # -------------------------------------------------------------------------------------- reference quantities
    def energy(self, x: Tensor) -> Tensor:
        """The incremental potential at the positions x (normalised units): the objective the iteration minimises."""
        d = x - self.rest
        n = self.C * 8
        F = self.deformation(d).reshape(n, 3, 3)
        e_cells = (self.w * point_energy(F, F, self.C_prev.view(n, 3, 3), self.lam, self.eta, 0.0).view(self.C, 8)).sum(
            -1
        )
        inertia = 0.5 * self.mass_weight * ((d - self.Yd) ** 2).sum(-1)
        return e_cells.sum() + inertia.sum()


class CapturedADMM:
    """The solver's `begin_substep` and `iteration` (and local / global alone, for timing) as CUDA graphs."""

    def __init__(self, solver: ADMMSolver):
        self.solver = solver
        dev = solver.device
        side = torch.cuda.Stream(device=dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(3):  # warm-up (compilation, allocator)
                solver.begin_substep()
                solver.iteration()
        torch.cuda.current_stream(dev).wait_stream(side)
        torch.cuda.synchronize(dev)
        self.graphs = {}
        for name, fn in (("begin", solver.begin_substep), ("local", solver.local), ("global", solver.global_)):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            self.graphs[name] = g
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            solver.iteration()
        self.graphs["iteration"] = g
        torch.cuda.synchronize(dev)

    def begin_substep(self) -> None:
        self.graphs["begin"].replay()

    def iteration(self) -> None:
        self.graphs["iteration"].replay()

    def time_parts(self, reps: int = 200) -> dict:
        """Median replay time [ms] of each graph in isolation (the state is overwritten; call before a run or restore)."""
        dev = self.solver.device
        out = {}
        for name in ("begin", "local", "global", "iteration"):
            g = self.graphs[name]
            for _ in range(10):
                g.replay()
            torch.cuda.synchronize(dev)
            times = []
            for _ in range(reps):
                t0 = time.perf_counter()
                g.replay()
                torch.cuda.synchronize(dev)
                times.append(time.perf_counter() - t0)
            out[name] = 1000 * float(np.median(times))
        return out


# ----------------------------------------------------------------------------------------- the beam scenarios


def beam_material(scenario, device):
    """The beam's material record of `fem_accuracy.set_material` (normalised groups lam, rho, eta, g)."""
    return material_from_si(
        E=fa.YOUNG_MODULUS,
        nu=fa.POISSON_RATIO,
        rho=fa.DENSITY,
        eta=fa.DAMPING,
        gravity=scenario.gravity,
        h=fa.CELL_SIZE,
        dt=fa.TIME_STEP,
        cell_count=math.prod(fa.CELL_COUNTS),
        sample_count=1,
        device=device,
    )


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Residual64:
    """The free-corner force residual of the hex incremental potential evaluated in float64 (`physics.energy_and_grad`
    on a float64 batch, the torch autograd path) at given step-start and candidate positions [N]. The float32 Warp
    path that `fem_accuracy` and `fem_accuracy_vbd_residual` record has a floor of about 1e-2 to 1e-1 N on the beam
    from the positions of up to 40 cells; this evaluation shows how far below it a solver actually gets."""

    def __init__(self, grid, scenario, device):
        from .batch import Batch

        self.batch = Batch.build([grid], device, torch.float64)
        self.batch.material = material_from_si(
            E=fa.YOUNG_MODULUS,
            nu=fa.POISSON_RATIO,
            rho=fa.DENSITY,
            eta=fa.DAMPING,
            gravity=scenario.gravity,
            h=fa.CELL_SIZE,
            dt=fa.TIME_STEP,
            cell_count=grid.C,
            sample_count=grid.S,
            device=device,
            dtype=torch.float64,
        )
        self.f_scale = float(self.batch.material.mu_norm[0] * self.batch.material.h[0] ** 2)

    def __call__(self, X: Tensor, V: Tensor, x: Tensor) -> float:
        b = self.batch
        X, V = X.double(), V.double()
        b.X, b.V = X, V
        b.Y = torch.where(b.pinned[:, None], X, X + V + b.material.g[0])
        F_prev = hx.gauss_deformation(X[b.cells], b.hc)
        b.C_prev = F_prev.transpose(-1, -2) @ F_prev
        _E, gX = physics.energy_and_grad(b, x.double())
        return float(physics.residual(gX, b)[0]) * self.f_scale


def run_scenario(
    scenario,
    iterations: int,
    device,
    out: Path,
    *,
    weight_scale: float = DEFAULT_WEIGHT_SCALE,
    newton_iters: int = DEFAULT_NEWTON_ITERS,
    capture: bool = True,
    compile_local: bool = True,
    residuals: bool = True,
    label: str = "admm-pd",
) -> dict:
    """Roll the scenario with K = `iterations` ADMM iterations per substep; write the `fem_accuracy` files."""
    from .config import TrainConfig
    from .fem_accuracy_vbd_residual import residual_evaluator

    out.mkdir(parents=True, exist_ok=True)
    driven = scenario.motion != "none"
    cfg = TrainConfig()
    grid, _batch = fa.build_beam(device, driven, cfg)
    material = beam_material(scenario, device)
    rest = grid.rest.clone()
    rest_si = (rest * fa.CELL_SIZE).cpu().numpy().astype(np.float64)
    cells = grid.cells.cpu().numpy()
    signs = fa._signs(hx.CORNER_OFFSETS.numpy())
    nz = fa.CELL_COUNTS[2]
    far = np.nonzero(np.isclose(rest[:, 2].cpu().numpy(), nz))[0]
    mid = np.nonzero(np.isclose(rest[:, 2].cpu().numpy(), nz / 2))[0]
    clamp = np.nonzero(np.isclose(rest[:, 2].cpu().numpy(), 0.0))[0]
    face_rest = rest_si[far]
    far_t = torch.as_tensor(far, device=device)

    def make_solver(both_faces: bool):
        g = grid if both_faces == driven else fa.build_beam(device, both_faces, cfg)[0]
        s = ADMMSolver(g, material, weight_scale=weight_scale, newton_iters=newton_iters, compile_local=compile_local)
        c = CapturedADMM(s) if capture and device.type == "cuda" else None
        return s, c, g

    solver, captured, solver_grid = make_solver(driven)
    factor_seconds = [solver.factor_seconds]
    parts_ms = captured.time_parts() if captured is not None else None
    evaluator = residual_evaluator(cfg, device, driven, scenario) if residuals else None
    evaluator64 = Residual64(grid, scenario, device) if residuals else None
    sel = torch.ones(1, dtype=torch.bool, device=device)
    steps = scenario.frame_count * fa.SUBSTEPS
    warmup = min(fa.WARMUP_STEPS, steps // 3)
    frames = np.empty((scenario.frame_count + 1, grid.P, 3), dtype=np.float32)
    frames[0] = rest_si
    times = np.arange(scenario.frame_count + 1) / fa.FPS
    step_seconds = []
    residual_before, residual_after, residual_after64 = [], [], []
    X, V = rest.clone(), torch.zeros_like(rest)
    prev = rest.clone()
    released_at, non_finite_step = None, None
    t_total0 = time.perf_counter()

    def pinned_positions(s: int, sol: ADMMSolver) -> Tensor:
        """Pinned rows for substep s: the clamp at rest, the far face (while pinned) at its position for the end of
        the substep, as `fem_accuracy` sets it through `Step.advance` (at rest during the first substep)."""
        full = sol.rest.clone()
        if driven and s > 0 and sol.pinned_idx.numel() > len(clamp):
            t_end = (s + 1) * fa.TIME_STEP
            is_driven, p, _v = scenario.prescribed_far_face(face_rest, t_end)
            if not is_driven:  # hold position after the ramp (the release happens between substeps)
                is_driven, p, _v = scenario.prescribed_far_face(face_rest, scenario.release_frame / fa.FPS)
            full[far_t] = torch.as_tensor(p / fa.CELL_SIZE, dtype=full.dtype, device=device)
        return full[sol.pinned_idx]

    with torch.no_grad():
        for s in range(steps):
            t_next = (s + 1) * fa.TIME_STEP
            far_pinned = driven and (released_at is None)
            solver.set_state(X, V)
            solver.set_pinned(pinned_positions(s, solver))
            if evaluator is not None:
                _g, batch, step, f_scale = evaluator
                batch.X, batch.V, batch.X_prev = X.clone(), (X - prev), prev.clone()
                batch.x = X.clone()
                step.prepare(batch, sel)
                residual_before.append(float(physics.residual(batch.gX, batch)[0]) * f_scale)
            _sync(device)
            t0 = time.perf_counter()
            if captured is not None:
                captured.begin_substep()
                for _ in range(iterations):
                    captured.iteration()
            else:
                solver.begin_substep()
                for _ in range(iterations):
                    solver.iteration()
            _sync(device)
            t1 = time.perf_counter()
            X_new, V_new = solver.end_substep()
            if not bool(torch.isfinite(X_new).all()):
                non_finite_step = s
                break
            if evaluator is not None:
                _E, gX = physics.energy_and_grad(batch, X_new)
                residual_after.append(float(physics.residual(gX, batch)[0]) * f_scale)
                residual_after64.append(evaluator64(X, V, X_new))
            if s >= warmup:
                step_seconds.append(t1 - t0)
            prev, X, V = X, X_new, V_new
            if (
                far_pinned
                and released_at is None
                and not scenario.is_driven(t_next)
                and scenario.release_frame is not None
            ):
                V = V.clone()
                V[far_t] = 0.0
                solver, captured, solver_grid = make_solver(False)
                factor_seconds.append(solver.factor_seconds)
                if evaluator is not None:
                    evaluator = residual_evaluator(cfg, device, False, scenario)
                    evaluator64 = Residual64(solver_grid, scenario, device)
                released_at = s + 1
            if (s + 1) % fa.SUBSTEPS == 0:
                frames[(s + 1) // fa.SUBSTEPS] = (X * fa.CELL_SIZE).cpu().numpy()
    total_seconds = time.perf_counter() - t_total0
    recorded = steps // fa.SUBSTEPS if non_finite_step is None else non_finite_step // fa.SUBSTEPS
    frames, times = frames[: recorded + 1], times[: recorded + 1]
    metrics = fa.compute_metrics(scenario, frames, rest_si, cells, far, mid, times, signs)
    step_ms = 1000 * float(np.median(step_seconds)) if step_seconds else None
    timing = {
        "iterations_per_substep": iterations,
        "time_step_seconds": fa.TIME_STEP,
        "substeps_timed": len(step_seconds),
        "step_ms_median": step_ms,
        "step_ms_mean": 1000 * float(np.mean(step_seconds)) if step_seconds else None,
        "per_iteration_ms_median": (step_ms - (parts_ms["begin"] if parts_ms else 0.0)) / iterations
        if step_ms
        else None,
        "parts_ms": parts_ms,
        "factorisation_seconds": factor_seconds,
        "total_seconds": total_seconds,
        "capture": captured is not None,
        "compile": compile_local,
        "warmup_steps_excluded": warmup,
    }
    metrics.update(
        solver=label,
        failure=None if non_finite_step is None else f"non-finite positions at substep {non_finite_step}",
        timing=timing,
        admm={
            "weight_scale": weight_scale,
            "rho_normalised": solver.rho,
            "newton_iters": newton_iters,
            "pivot_floor": PIVOT_FLOOR,
        },
    )
    np.savez(
        out / "trajectory.npz",
        positions=frames,
        times=times,
        rest_positions=rest_si,
        fixed_indices=clamp.astype(np.int64),
        cell_corner_indices=cells.astype(np.int64),
    )
    res_b, res_a, res_a64 = np.asarray(residual_before), np.asarray(residual_after), np.asarray(residual_after64)
    np.savez(
        out / "residuals.npz",
        substep_times=fa.TIME_STEP * (1 + np.arange(len(res_a))),
        residual_before_n=res_b[: len(res_a)],
        residual_after_n=res_a,
        residual_after_n_f64=res_a64,
    )

    def stats(r: np.ndarray) -> dict:
        return {
            "median": float(np.median(r)) if len(r) else None,
            "mean": float(np.mean(r)) if len(r) else None,
            "max": float(r.max()) if len(r) else None,
            "final": float(r[-1]) if len(r) else None,
        }

    metrics["residual_after_n"] = stats(res_a)
    metrics["residual_after_n_f64"] = stats(res_a64)
    metrics["residual_before_n_median"] = float(np.median(res_b)) if len(res_b) else None
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    (out / "run.json").write_text(
        json.dumps(
            {
                "solver": label,
                "method": "ADMM-PD (Overby et al. 2017) on the hex stable Neo-Hookean incremental potential",
                "iterations_per_substep": iterations,
                "wall_seconds": total_seconds,
                "scenario": {
                    **asdict(scenario),
                    "fps": fa.FPS,
                    "substeps": fa.SUBSTEPS,
                    "release_frame": scenario.release_frame,
                },
                "material": {
                    "E": fa.YOUNG_MODULUS,
                    "nu": fa.POISSON_RATIO,
                    "rho": fa.DENSITY,
                    "eta": fa.DAMPING,
                    "h": fa.CELL_SIZE,
                },
                "admm": metrics["admm"],
                "released_at_substep": released_at,
                "timing": timing,
            },
            indent=1,
        )
        + "\n"
    )

    def ms(v) -> str:
        return f"{v:.2f} ms" if isinstance(v, (int, float)) else "n/a"

    parts = (
        f" (begin {ms(parts_ms['begin'])}, local {ms(parts_ms['local'])}, global {ms(parts_ms['global'])})"
        if parts_ms
        else ""
    )
    print(
        f"{scenario.name} K={iterations}: {recorded}/{scenario.frame_count} frames, step {ms(step_ms)}{parts}, "
        f"residual median {metrics['residual_after_n']['median'] if res_a.size else float('nan'):.3g} N "
        f"(f64 {metrics['residual_after_n_f64']['median'] if res_a64.size else float('nan'):.3g} N), total {total_seconds:.0f} s"
        + (f", FAILURE {metrics['failure']}" if metrics["failure"] else ""),
        flush=True,
    )
    return metrics


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iterations", type=int, nargs="+", default=list(ITERATION_COUNTS))
    p.add_argument("--scenarios", nargs="+", default=list(fa.SCENARIOS), choices=list(fa.SCENARIOS))
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--weight-scale", type=float, default=DEFAULT_WEIGHT_SCALE, help="rho = scale (mu + lambda + 2 eta/dt)"
    )
    p.add_argument(
        "--newton-iters",
        type=int,
        default=DEFAULT_NEWTON_ITERS,
        help="Newton iterations per Gauss point and local step",
    )
    p.add_argument("--no-capture", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-residuals", action="store_true", help="skip the per-substep hex residual evaluation")
    p.add_argument("--frames", type=int, default=0, help="override the frame count (smoke tests)")
    p.add_argument("--label", default="admm-pd")
    args = p.parse_args(argv)
    device = torch.device(args.device)
    out = Path(args.out)
    summary = {"solver": args.label, "weight_scale": args.weight_scale, "newton_iters": args.newton_iters, "runs": []}
    for K in args.iterations:
        for name in args.scenarios:
            sc = fa.SCENARIOS[name]
            if args.frames:
                sc = fa.Scenario(
                    sc.name,
                    sc.gravity,
                    args.frames,
                    min(sc.ramp_frames, args.frames) if sc.ramp_frames else 0,
                    sc.hold_frames,
                    sc.motion,
                    sc.amplitude,
                )
            m = run_scenario(
                sc,
                K,
                device,
                out / f"pd_K{K}" / name,
                weight_scale=args.weight_scale,
                newton_iters=args.newton_iters,
                capture=not args.no_capture,
                compile_local=not args.no_compile,
                residuals=not args.no_residuals,
                label=args.label,
            )
            summary["runs"].append({k: v for k, v in m.items() if k not in ("tip_displacement_series", "series_times")})
            (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
