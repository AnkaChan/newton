# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The float64 reference solver (design section 3): LIDO's own fixed point for one saved state.

`x*` is the point where the float64 gradient of the frozen-load energy vanishes on the tangent space of the
wall-active pairs, with the friction load `f_n` lagged as the float32 code computes it (`contact.pair_energies(
load=...)` freezes `f_n`, so energy and gradient agree). Not the plain minimiser of `physics.energy`: that energy
jumps at `d = 0` and its friction gradient is not the gradient of its value.

Method, in float64 on the twin batch with the float32 pairs as constants:

1. Load rounds (`lagged_load_rounds`): the chain starts from the frictionless solve (`load = 0`; the load at `Y`,
   deep in penetration before the step is solved, would give the pairs a sticking load far from any fixed point's),
   then refreshes `f_n <- (1 - w) f_n + w ke relu(d)` with `w = 0.5`, Anderson depth 3 from round 3; stop when the
   refresh changes `|g|` by less than 1e-10 relative, at most 20 rounds, else status "reference_b" with `f_n`
   frozen at the frictionless solution. Rounds after the first start at the previous solution and skip stage A.
2. Stage A (`stage_a_lbfgs`): L-BFGS, strong Wolfe, history 50, 600 iterations, on the frozen-load energy.
3. Stage B (`stage_b_active_set_newton`): the working set holds the pairs within `WORK_BAND` of their wall that
   approach it (`vn < 0`), kept exactly on the wall's outside, `d = -active_distance / 2`, so the energy never sees
   the damping jump of `d > 0`; at `x*` these are the pairs with `|d| < 1e-9` and `vn < 0`. A wall is a point
   `d = 0` where the damping energy jumps: the jump is `kd/2 vn^2` with `vn` taken at `d = 0`, so a pair whose
   approach rate at the crossing is not negative (`wall_rate`: `vn + d` for plane and static-face pairs, where that
   sum is constant along the step; `vn` interpolated at the crossing for body pairs) has no wall there and is left
   to its smooth equilibrium. PCG on the Hessian (double backward, `hessian_vector_product`) on the tangent space of
   the constraints `d_q = 0`, forcing 1e-3, Levenberg-Marquardt shift on negative curvature; the step is cut where
   a Gauss point would invert (`J = 0`); the line search on the projected residual activates the pairs the step
   carries across a wall and restores them onto it (exact for the affine depth of plane and static-face pairs,
   Newton steps with the Jacobian rebuilt for body pairs), so many pairs reach their walls in one step. A pair
   leaves the working set when its multiplier pulls away from the wall or when its approach rate at the wall is not
   negative (no jump: nothing holds it there). The Hessian is inexact on body pairs: LIDO's gradient holds the
   closest-point weights of a body pair (contact.py module docstring), and the double backward differentiates that
   held-weight gradient with the weights still held, so `H` misses the term through `d w / d x`. The Newton
   direction is then inexact on body-pair states (linear, not quadratic, convergence), while the stop rule tests
   the true gradient, so `x*` itself is exact. On plane and static-face contact `H` is the exact Jacobian.
4. Preconditioner (`build_preconditioner`): a float64 factor of the approximate Hessian (eigenvalue-clamped cell
   blocks, inertia diagonal, pair blocks with the frozen load, body pairs coupling their two bodies), cuDSS on CUDA
   with nvmath, a dense Cholesky otherwise (the whole scene when small, else per body without the coupling), built
   after the first stage A and rebuilt once at the start of the first load round with a non-zero load (the sticking
   stiffness of the frozen load enters only then; `preconditioner_builds` in the certificate). Fallbacks, logged
   in the certificate: `K_s^-1 (x) I_3` through `Fusion.factor(grid, torch.float64)`, the shifted Kron
   eigen-decomposition for box grids, Jacobi.
5. Stop: projected residual `<= 1e-8 |g(x_0)|`, working set stable for two iterations, and the working set equal to
   the design's `wall_active_set` at the end (else the status is "stalled" and the projected residual is recomputed
   with the design's set); at most 200 iterations. The energy is a guard, not a stop rule: the body-pair energy
   holds its closest-point weights, so its value is not the exact potential of the gradient the reference drives to
   zero and may rise by about 1e-6 relative per step (`ENERGY_SLACK`). Every accepted trial, the merit-only fallback
   included, must pass that guard; a round that still ends above its start energy by more than the slack sets
   `energy_increased` in the certificate and downgrades "converged" to "stalled".

Pinned corners are eliminated; the inertia term fixes a free body's centroid; inverted Gauss points at `Y` and `x*`
are counted. The float64 twin (`build_twin`): `Batch.build(gs, device, torch.float64)` with the state and the
step-constant tensors, the `Material` tensors and every float field of `Pairs` cast exactly from the float32 batch
after `states.restore_state`, so it evaluates exactly the problem the float32 solver solved. `Phi64(Y)` must match
the stored float32 `E` within 1e-5 relative (of `max(|E|, the loss floors)`).

Certificate (`certificate`): status, projected and raw residual, `|A|`, `wall_active_count`, load rounds, `Phi*`,
inverted counts, the re-detection fraction and the two-start check from `Y` plus a seeded perturbation of
1e-3 cells RMS (`two_start_check`). Everything here reads the batch and the physics; nothing here changes them.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import time
from dataclasses import dataclass, field

import torch

from .. import contact, physics
from .. import hex as hx
from ..batch import Batch
from ..fusion import Fusion, sparse_solver_available
from ..structs import _MATERIAL_TENSORS, ContactScene, Material, Pairs
from ..units import unit_rho
from .schema import ReferenceCertificate, ReferenceSettings, TwoStartCheck

Tensor = torch.Tensor

PRECONDITIONERS = ("cudss_block", "fusion_ks", "kron", "jacobi")
"""Preconditioner names in the fallback order of `build_preconditioner` with `preconditioner="auto"`."""
PCG_MAX_ITERATIONS = 500
"""Inner PCG iterations per Newton step."""
DENSE_BLOCK_MAX_CORNERS = 2500
"""Largest body (free corners) the dense Cholesky fallback of the block preconditioner factors."""
BLOCK_EIGENVALUE_FLOOR = 1e-8
"""A cell block's eigenvalues are clamped to this fraction of its largest eigenvalue (the block stays SPD)."""
LINE_SEARCH_HALVINGS = 12
RESTORATION_ITERATIONS = 6
"""Newton iterations that put the active pairs back on the wall after a tangent step."""
WORK_BAND = 1e-6
"""Stage B's working set: pairs within this many cells of their wall (and approaching it); the restoration then
puts them exactly on it, so the certificate's strict `active_distance` rule finds them there."""
METRIC_RESTORE_GAP = 1e-5
"""A restoration move larger than this (cells) uses the preconditioner metric (a smooth deformation of the bodies);
smaller drifts take the plain minimum-norm correction of the face corners (no factor solves)."""
STALL_LIMIT = 3
"""Consecutive failed line searches before stage B reports "stalled"."""
CYCLE_REPEATS = 3
"""An active set seen this many times without a lower residual means "cycling"."""
LM_SHIFTS_MAX = 8
WALL_GUARD_ITERATIONS = 80
LOOSE_ROUND_TOLERANCE = 1e-3
"""Relative residual tolerance of the first load round; later rounds solve to a tenth of the previous load change,
and the round whose refresh passes the load test is polished to `residual_tolerance` before it counts."""
ENERGY_SLACK = 1e-6
"""Relative energy increase a Newton step (and a whole stage B round) may show. The body-pair energy holds its
closest-point weights (contact.py module docstring), so its value is not exactly the potential of the gradient
the reference drives to zero: near `x*` the energy may rise by about 1e-9 relative while the residual falls."""


@dataclass
class ReferenceSolution:
    """What `solve_reference` returns for one state (tensors in float64 on the twin's device)."""

    x_star: Tensor
    """`x*` [N,3] float64."""
    load: Tensor
    """The lagged friction load `f_n` [Q] at `x*` (frozen in the certificate's energy)."""
    Phi_star: float
    Phi_Y: float
    """`Phi64(Y)` under the frozen load at `x*` (the load of `Phi_star`): the numerator base of the skip rule and of
    tier A's `r_K`. Not the twin check against the stored float32 `E`, which `check_twin` does with the load at
    `Y`."""
    residual_start: float
    """`|g(Y)|` on the free corners."""
    rho_floor: float
    r_floor: float
    rms_Y_star: float
    """`RMS|Y - x*|` over the free corners (cells)."""
    wall_active: Tensor
    """[Q] bool: pairs wall-active at `x*`."""
    certificate: ReferenceCertificate
    seconds: float = 0.0
    log: list[str] = field(default_factory=list)


class Preconditioner:
    """Applies an approximate inverse of the tangent-space Hessian: `apply(r) -> z` on free-corner vectors [N,3]."""

    name: str

    def __init__(self, name: str):
        self.name = name

    def apply(self, r: Tensor) -> Tensor:
        """`z = M^-1 r` on a free-corner vector [N,3] (pinned rows zero in and out)."""
        raise NotImplementedError

    def release(self) -> None:
        """Free what the preconditioner holds outside torch's allocator (cuDSS factors); a no-op by default."""


# ----------------------------------------------------------------------------------------------- helpers


def _segment_sum(values: Tensor, offsets: Tensor) -> Tensor:
    """Sum of `values` [n] over the contiguous segments `offsets` [S+1] by differences of a float64 cumulative sum:
    no atomics, so the energies are bitwise reproducible between calls."""
    cs = torch.cumsum(values.to(torch.float64), 0)
    cs = torch.cat([cs.new_zeros(1), cs])
    return cs[offsets[1:]] - cs[offsets[:-1]]


def _pair_offsets(twin) -> Tensor:
    """[O+1] CSR offsets of the pairs by object (the rows are sorted by owning cell, hence by object)."""
    counts = torch.bincount(twin.pairs.obj, minlength=twin.O)
    out = torch.zeros(twin.O + 1, dtype=torch.int64, device=counts.device)
    out[1:] = counts.cumsum(0)
    return out


def _free_norm(twin, v: Tensor) -> float:
    """Euclidean norm of `v` [N,3] over the free corners."""
    return float(v.masked_fill(twin.pinned[:, None], 0.0).norm())


def _free_rms(twin, v: Tensor) -> float:
    """RMS of `|v_i|` over the free corners (cells)."""
    free = ~twin.pinned
    n = int(free.sum())
    if n == 0:
        return 0.0
    return float(((v[free] ** 2).sum() / n).sqrt())


def _has_pairs(twin) -> bool:
    return twin.pairs is not None and twin.pairs.count > 0


def _gauss_J(twin, x: Tensor) -> Tensor:
    """`det F` at the Gauss points [C,8]."""
    return torch.linalg.det(hx.gauss_deformation(x[twin.cells], twin.hc))


def _dot(a: Tensor, b: Tensor) -> float:
    return float((a * b).sum())


# ----------------------------------------------------------------------------------------------- twin


def _cast_material(m: Material) -> Material:
    return Material(**{f: getattr(m, f).detach().to(torch.float64) for f in _MATERIAL_TENSORS}, si=list(m.si))


def _cast_scene(s: ContactScene) -> ContactScene:
    f64 = lambda t: t.detach().to(torch.float64)  # noqa: E731
    return ContactScene(
        plane_n=f64(s.plane_n),
        plane_d=f64(s.plane_d),
        plane_present=s.plane_present.clone(),
        points=f64(s.points),
        normals=f64(s.normals),
        radii=f64(s.radii),
        point_offsets=s.point_offsets.clone(),
        faces=f64(s.faces),
    )


def _cast_pairs(p: Pairs) -> Pairs:
    f64 = lambda t: t.detach().to(torch.float64)  # noqa: E731
    return Pairs(
        token_offsets=p.token_offsets,
        sample=p.sample,
        cell=p.cell,
        obj=p.obj,
        partner_point=f64(p.partner_point),
        partner_normal=f64(p.partner_normal),
        kind=p.kind,
        radius=f64(p.radius),
        anchor=f64(p.anchor),
        valid=p.valid,
        partner_body=p.partner_body,
        partner_face=p.partner_face,
        padded=p.padded,
        attn_pairs=p.attn_pairs,
        attn_offsets=p.attn_offsets,
        overflow=p.overflow,
    )


def build_twin(batch, device=None) -> object:
    """The float64 twin of a restored float32 batch: `Batch.build(batch.grids, device, torch.float64)` with `X`, `V`,
    `X_prev`, `Y`, `x`, `m_Y`, `m_prev`, `C_prev`, `R_ref`, `c_n`, `cdot_n`, the `Material` tensors and every float
    field of `Pairs` cast exactly from the float32 batch; the integer fields of the pairs and the layout are shared.
    `batch.scene` is cast too. Returns the twin `Batch`; `release_twin` frees it. The twin lives on the batch's
    device (`device` must be None or that device: the grids are built there)."""
    device = batch.device if device is None else torch.device(device)
    if device != batch.device:
        raise ValueError(f"build_twin: the twin must live on the batch's device {batch.device}, got {device}")
    twin = Batch.build(batch.grids, device, torch.float64)
    for name in ("X", "V", "X_prev", "Y", "x", "gX", "E", "m_Y", "m_prev", "C_prev", "R_ref", "c_n", "cdot_n"):
        src = getattr(batch, name)
        if src is not None:
            setattr(twin, name, src.detach().to(torch.float64))
    for name in ("picard_constant", "origin"):
        src = getattr(batch, name)
        if src is not None:
            setattr(twin, name, src.detach().to(torch.float64))
    twin.active = batch.active.clone()
    twin.body_contact = bool(batch.body_contact)
    twin.material = _cast_material(batch.material)
    twin.scene = _cast_scene(batch.scene)
    if batch.pairs is not None:
        twin.pairs = _cast_pairs(batch.pairs)
    twin.manip_step = batch.manip_step.clone()
    return twin


def release_twin(twin) -> None:
    """`Batch.release()` on the twin (cuDSS factors and Warp meshes live outside torch's allocator)."""
    twin.release()


def check_twin(twin, batch, settings: ReferenceSettings) -> float:
    """`|Phi64(x) - E32| / max(|E32|, sum of the loss floors)` on the twin against the stored float32 energy of the
    batch at its candidate `x` (`Y` after `states.restore_state`); raises `ValueError` above
    `settings.twin_energy_tolerance`. The floor (`Material.floor`, the float32 round-off scale of the energy or the
    work of lifting the body one cell) keeps a state near rest, whose float32 energy is round-off, from failing."""
    load = contact_load(twin, twin.x)
    E64 = float(frozen_load_energy(twin, twin.x, load).sum())
    E32 = float(batch.E.detach().to(torch.float64).sum())
    scale = max(abs(E32), float(twin.material.floor.sum()), 1e-300)
    rel = abs(E64 - E32) / scale
    if not math.isfinite(rel) or rel > settings.twin_energy_tolerance:
        raise ValueError(
            f"check_twin: Phi64 = {E64:.10g} differs from the stored float32 energy {E32:.10g} by {rel:.3g} "
            f"relative (tolerance {settings.twin_energy_tolerance:g})"
        )
    return rel


def _contact_terms(twin, x: Tensor, load: Tensor) -> Tensor:
    """Pair energies with the frozen load summed per object [O]; zeros without pairs."""
    out = torch.zeros(twin.O, dtype=x.dtype, device=x.device)
    if not _has_pairs(twin):
        return out
    pairs = twin.pairs
    E_n, E_d, E_f = contact.pair_energies(twin, x, pairs, load=load)
    per_pair = (E_n + E_d + E_f).masked_fill(~pairs.valid, 0.0)
    return out + _segment_sum(per_pair, _pair_offsets(twin))


def frozen_load_energy(twin, x: Tensor, load: Tensor) -> Tensor:
    """The incremental potential [O] in float64 with the friction load frozen at `load` [Q]: elastic, damping,
    inertia and the pair energies of `contact.pair_energies(load=load)`. Differentiable in `x`."""
    cell_terms = physics.elastic_damping_total(twin, x)
    E = _segment_sum(cell_terms, twin.cell_off) + _segment_sum(physics.inertia(twin, x), twin.corner_off)
    return E + _contact_terms(twin, x, load)


def frozen_load_energy_and_grad(twin, x: Tensor, load: Tensor) -> tuple[Tensor, Tensor]:
    """`(Phi [O], g [N,3])` of `frozen_load_energy`, pinned rows of `g` zeroed."""
    with torch.enable_grad():
        xg = x.detach().requires_grad_(True)
        E = frozen_load_energy(twin, xg, load)
        (g,) = torch.autograd.grad(E.sum(), xg)
    return E.detach(), g.masked_fill(twin.pinned[:, None], 0.0)


class _HessianOperator:
    """`v -> H(x) v` of the frozen-load energy at one `x`: the gradient graph is built once and every product is one
    backward pass through it (double backward); pinned rows zero in and out."""

    def __init__(self, twin, x: Tensor, load: Tensor):
        self.pinned = twin.pinned[:, None]
        with torch.enable_grad():
            self.xg = x.detach().clone().requires_grad_(True)
            E = frozen_load_energy(twin, self.xg, load).sum()
            (self.g,) = torch.autograd.grad(E, self.xg, create_graph=True)

    def __call__(self, v: Tensor) -> Tensor:
        if not self.g.requires_grad:
            return torch.zeros_like(v)
        with torch.enable_grad():
            (Hv,) = torch.autograd.grad(
                self.g, self.xg, grad_outputs=v.masked_fill(self.pinned, 0.0), retain_graph=True, allow_unused=True
            )
        if Hv is None:
            return torch.zeros_like(v)
        return Hv.masked_fill(self.pinned, 0.0)


def hessian_vector_product(twin, x: Tensor, v: Tensor, load: Tensor) -> Tensor:
    """`H(x) v` [N,3] of the frozen-load energy by double backward; pinned rows zero in and out."""
    return _HessianOperator(twin, x, load)(v)


def pair_depth_and_rate(twin, x: Tensor) -> tuple[Tensor, Tensor]:
    """`(d, vn)` per pair [Q]: penetration depth `r - gap` and normal approach rate `n . delta` at `x`."""
    if not _has_pairs(twin):
        empty = torch.zeros(0, dtype=x.dtype, device=x.device)
        return empty, empty.clone()
    # the torch pair geometry (float64 never takes the Warp path): the same map the pair energies use
    _, _, n, gap, r_total, delta = contact._geometry(twin, x, twin.pairs)
    return r_total - gap, (n * delta).sum(-1)


def contact_load(twin, x: Tensor) -> Tensor:
    """`ke relu(d)` per pair [Q] at `x`: the normal load the float32 code detaches."""
    d, _ = pair_depth_and_rate(twin, x)
    if d.numel() == 0:
        return d
    pairs = twin.pairs
    return (twin.material.ke[pairs.obj] * torch.relu(d)).masked_fill(~pairs.valid, 0.0).detach()


# ----------------------------------------------------------------------------------------------- tangent space


def _pair_supports(twin) -> Tensor:
    """[Q,8] global corner ids a pair's depth depends on: the four sample corners and, for a body pair, the four
    partner-face corners; -1 where absent."""
    pairs = twin.pairs
    own = twin.sample_corners[pairs.sample]
    is_body = pairs.partner_body >= 0
    partner = twin.sample_corners[pairs.partner_face.clamp_min(0)].masked_fill(~is_body[:, None], -1)
    return torch.cat([own, partner], 1)


def _pair_depth_jacobian(twin, x: Tensor, idx: Tensor, sup: Tensor) -> Tensor:
    """`d d_q / d x` for the pairs `idx` [A] on their supports `sup` [A,8] -> [A,8,3]. Pairs with disjoint supports
    are differentiated together (a greedy colouring), one backward pass per colour; pinned corners get zero."""
    A = int(idx.numel())
    val = torch.zeros(A, 8, 3, dtype=x.dtype, device=x.device)
    if A == 0:
        return val
    colour_of = [0] * A
    used: list[set[int]] = []
    for a, row in enumerate(sup.tolist()):
        s = {c for c in row if c >= 0}
        for ci, taken in enumerate(used):
            if taken.isdisjoint(s):
                taken.update(s)
                colour_of[a] = ci
                break
        else:
            used.append(set(s))
            colour_of[a] = len(used) - 1
    colour = torch.tensor(colour_of, dtype=torch.int64, device=x.device)
    sup_safe = sup.clamp_min(0)
    with torch.enable_grad():
        xg = x.detach().requires_grad_(True)
        d, _ = pair_depth_and_rate(twin, xg)
        dA = d[idx]
        for c in range(len(used)):
            rows = colour == c
            (g,) = torch.autograd.grad(dA[rows].sum(), xg, retain_graph=c + 1 < len(used))
            val[rows] = g[sup_safe[rows]]
    val = val.masked_fill((sup < 0)[..., None], 0.0)
    return val.masked_fill(twin.pinned[sup_safe][..., None], 0.0)


class _TangentSpace:
    """The constraints `d_q = 0` of the active pairs at one `x`: their sparse Jacobian (8 support corners per pair),
    the Gram factor `J J^T` and the projection onto the tangent space with the pinned rows eliminated. Pairs whose
    row is zero (their corners all pinned) cannot be enforced and are dropped from `active`."""

    def __init__(self, twin, x: Tensor, active: Tensor):
        self.N = twin.N
        self.pinned = twin.pinned[:, None]
        dev, dtype = x.device, x.dtype
        self.active = active.clone()
        idx = active.nonzero().flatten() if active.numel() > 0 else torch.zeros(0, dtype=torch.int64, device=dev)
        self.count = 0
        if idx.numel() == 0:
            self.idx = idx
            return
        sup = _pair_supports(twin)[idx]
        val = _pair_depth_jacobian(twin, x, idx, sup)
        keep = val.abs().sum((1, 2)) > 0
        if not bool(keep.all()):
            self.active[idx[~keep]] = False
            idx, sup, val = idx[keep], sup[keep], val[keep]
        self.idx, self.sup, self.val = idx, sup.clamp_min(0), val
        self.count = int(idx.numel())
        if self.count == 0:
            return
        A = self.count
        rows = torch.arange(A, device=dev)[:, None, None].expand(A, 8, 3)
        cols = self.sup[:, :, None] * 3 + torch.arange(3, device=dev)
        J = torch.sparse_coo_tensor(
            torch.stack([rows.reshape(-1), cols.reshape(-1)]), val.reshape(-1), (A, 3 * self.N)
        ).coalesce()
        G = torch.sparse.mm(J, J.t()).to_dense()
        G = 0.5 * (G + G.T)
        jitter = 1e-12 * float(G.diagonal().mean())
        eye = torch.eye(A, dtype=dtype, device=dev)
        L, info = torch.linalg.cholesky_ex(G + jitter * eye)
        if int(info) == 0:
            self.chol, self.inv = L, None
        else:  # dependent constraints (two partners of one sample on the same wall): the pseudo-inverse
            self.chol, self.inv = None, torch.linalg.pinv(G)

    def apply_J(self, v: Tensor) -> Tensor:
        """`J v`: [N,3] -> [A]."""
        return (v[self.sup] * self.val).sum((1, 2))

    def apply_Jt(self, w: Tensor) -> Tensor:
        """`J^T w`: [A] -> [N,3]."""
        out = torch.zeros(self.N, 3, dtype=w.dtype, device=w.device)
        return out.index_add_(0, self.sup.reshape(-1), (w[:, None, None] * self.val).reshape(-1, 3))

    def solve_gram(self, b: Tensor) -> Tensor:
        """`(J J^T)^-1 b`."""
        if self.chol is not None:
            return torch.cholesky_solve(b[:, None], self.chol)[:, 0]
        return self.inv @ b

    def project(self, v: Tensor) -> Tensor:
        """`v` minus its component along the constraint gradients; pinned rows zero."""
        v = v.masked_fill(self.pinned, 0.0)
        if self.count == 0:
            return v
        return v - self.apply_Jt(self.solve_gram(self.apply_J(v)))

    def multipliers(self, g: Tensor) -> Tensor:
        """`lambda = -(J J^T)^-1 J g` [A]: positive where the energy pushes the pair into the wall."""
        if self.count == 0:
            return torch.zeros(0, dtype=g.dtype, device=g.device)
        return -self.solve_gram(self.apply_J(g.masked_fill(self.pinned, 0.0)))

    def restore(self, twin, x: Tensor, target: float, tolerance: float, metric: Preconditioner | None = None) -> Tensor:
        """Move `x` so that every active pair's depth is `target` (within `tolerance`): Newton steps with the
        Jacobian held, each the minimum-norm correction `J^T (J J^T)^-1 gap`, or with `metric` the correction
        `M^-1 J^T (J M^-1 J^T)^-1 gap` (a smooth deformation of the bodies instead of a move of the face corners
        alone; the small system is solved by conjugate gradients with one `metric.apply` per matvec)."""
        if self.count == 0:
            return x
        for _ in range(RESTORATION_ITERATIONS):
            d, _ = pair_depth_and_rate(twin, x)
            gap = target - d[self.idx]
            if float(gap.abs().max()) <= tolerance:
                break
            if metric is None:
                x = x + self.apply_Jt(self.solve_gram(gap))
            else:
                y = self._solve_metric_gram(gap, metric)
                x = x + metric.apply(self.apply_Jt(y))
        return x

    def _solve_metric_gram(self, b: Tensor, metric: Preconditioner, *, tolerance: float = 1e-10) -> Tensor:
        """`(J M^-1 J^T)^-1 b` by conjugate gradients, started from the plain Gram solution."""
        matvec = lambda v: self.apply_J(metric.apply(self.apply_Jt(v)))  # noqa: E731
        y = self.solve_gram(b) * 0.0
        r = b - matvec(y)
        p = r.clone()
        rr = _dot(r, r)
        b_norm = max(float(b.norm()), 1e-300)
        for _ in range(4 * self.count + 10):
            if math.sqrt(rr) <= tolerance * b_norm:
                break
            Ap = matvec(p)
            pAp = _dot(p, Ap)
            if pAp <= 0.0:
                break
            a = rr / pAp
            y = y + a * p
            r = r - a * Ap
            rr_new = _dot(r, r)
            p = r + (rr_new / rr) * p
            rr = rr_new
        return y


class _ProjectedPreconditioner:
    """`r -> P M^-1 P r`: a preconditioner restricted to the tangent space."""

    def __init__(self, inner: Preconditioner, tangent: _TangentSpace):
        self.inner, self.tangent = inner, tangent

    def apply(self, r: Tensor) -> Tensor:
        return self.tangent.project(self.inner.apply(self.tangent.project(r)))


def wall_active_set(twin, x: Tensor, settings: ReferenceSettings) -> Tensor:
    """[Q] bool: the pairs with `|d| < active_distance` and `vn < 0` at `x` (the constraint set `A`)."""
    if not _has_pairs(twin):
        return torch.zeros(0, dtype=torch.bool, device=x.device)
    d, vn = pair_depth_and_rate(twin, x)
    return twin.pairs.valid & (d.abs() < settings.active_distance) & (vn < 0)


def project_tangent(twin, x: Tensor, g: Tensor, active: Tensor) -> Tensor:
    """`g` [N,3] projected onto the tangent space of the active pairs' constraints `d_q = 0` with the pinned rows
    eliminated: the projected residual of the stop rule."""
    return _TangentSpace(twin, x, active).project(g)


# ----------------------------------------------------------------------------------------------- stages


def lagged_load_rounds(
    twin, x0: Tensor, settings: ReferenceSettings, *, solve: object | None = None, residual_start: float | None = None
) -> tuple[Tensor, Tensor, int, str]:
    """Outer loop of the reference: solve the frozen-load problem (`solve(twin, x, load) -> x`, default stage A then
    stage B), refresh the load with damping `w` and Anderson mixing, repeat until the refresh changes `|g|` by less
    than `load_tolerance` relative (to `residual_start`, by default `|g(x0)|`) or `load_rounds_max` rounds pass.
    The chain starts from the frictionless solve (`load = 0` in the first round). A `solve` that accepts a
    `tolerance` keyword (relative residual) gets loose tolerances while the load still moves
    (`LOOSE_ROUND_TOLERANCE`, then a tenth of the last change) and the full one for the round that counts. Returns
    `(x, load, rounds, status)` with status "converged", "converged_loose" (the rounds ran out but the last refresh
    moved `|g|` by at most `load_accept_tolerance`; the solution is kept) or "reference_b" (load frozen at the frictionless
    solution). Without pairs, or without friction on them, one round is the answer."""
    if solve is None:
        solve = _default_solve(settings, residual_start)
    x = x0.detach().clone()
    frictionless = not _has_pairs(twin) or not bool(
        (twin.material.mu_f[twin.pairs.obj] > 0).masked_fill(~twin.pairs.valid, False).any()
    )
    load = contact_load(twin, x0)
    if frictionless:
        return solve(twin, x, load), load, 1, "converged"
    if residual_start is None:
        residual_start = _free_norm(twin, frozen_load_energy_and_grad(twin, x0, load)[1])
    scale = max(residual_start, 1e-300)
    w = settings.load_damping
    history: list[tuple[Tensor, Tensor]] = []
    full = settings.residual_tolerance
    adaptive = "tolerance" in inspect.signature(solve).parameters

    def run(x, load, tolerance):
        return solve(twin, x, load, tolerance=tolerance) if adaptive else solve(twin, x, load)

    def change_of(x, load):
        fresh = contact_load(twin, x)
        _, g_old = frozen_load_energy_and_grad(twin, x, load)
        _, g_new = frozen_load_energy_and_grad(twin, x, fresh)
        return fresh, _free_norm(twin, g_new - g_old) / scale

    # the chain starts from the frictionless solve: the load at `x0` (deep in penetration before the step is solved)
    # would give the pairs a sticking load far from any fixed point's
    load = torch.zeros_like(load)
    tolerance = max(full, LOOSE_ROUND_TOLERANCE) if adaptive else full
    for k in range(1, settings.load_rounds_max + 1):
        x = run(x, load, tolerance)
        fresh, change = change_of(x, load)
        if change <= settings.load_tolerance and tolerance > full:  # polish to the full tolerance before it counts
            x = run(x, load, full)
            fresh, change = change_of(x, load)
            tolerance = full
        if change <= settings.load_tolerance:
            return x, load, k, "converged"
        tolerance = max(full, min(LOOSE_ROUND_TOLERANCE, 0.1 * change))
        F = fresh - load
        history.append((load.clone(), F.clone()))
        history = history[-(settings.anderson_depth + 1) :]
        if k >= settings.anderson_start_round and len(history) >= 2:
            dL = torch.stack([history[i + 1][0] - history[i][0] for i in range(len(history) - 1)], 1)
            dF = torch.stack([history[i + 1][1] - history[i][1] for i in range(len(history) - 1)], 1)
            gamma = torch.linalg.lstsq(dF, F[:, None]).solution[:, 0]
            load = load + w * F - (dL + w * dF) @ gamma
        else:
            load = load + w * F
        load = load.clamp_min(0.0)
    if change <= settings.load_accept_tolerance:  # settled to the realistic scale: keep it, labelled loose
        x = run(x, load, full)
        return x, load, settings.load_rounds_max, "converged_loose"
    # reference B: the frictionless solution, then its own load frozen once
    x = run(x, torch.zeros_like(load), full)
    load = contact_load(twin, x)
    x = run(x, load, full)
    return x, load, settings.load_rounds_max, "reference_b"


def _needs_preconditioner(state: dict, load: Tensor) -> bool:
    """Whether the round needs a (re)built preconditioner: none yet, or the first round with a non-zero load (the
    sticking stiffness `2 mu_f f_n / eps` of the frozen load enters the pair blocks only then)."""
    loaded = bool((load != 0).any()) if load.numel() > 0 else False
    if "pre" not in state:
        state["loaded"] = loaded
        return True
    if loaded and not state.get("loaded", False):
        state["loaded"] = True
        return True
    return False


def _default_solve(settings: ReferenceSettings, residual_start: float | None):
    """Stage A then stage B, the preconditioner built after the first stage A and rebuilt once for the first
    non-zero load (`_needs_preconditioner`); later rounds start at the previous round's solution and skip stage A
    unless that round's stage B did not converge."""
    state: dict = {"stage_a": True}

    def solve(twin, x, load, tolerance=None):
        round_settings = _with_tolerance(settings, tolerance)
        if state["stage_a"]:
            x, _ = stage_a_lbfgs(twin, x, load, round_settings, residual_start=residual_start)
        if _needs_preconditioner(state, load):
            if "pre" in state:
                state["pre"].release()
            state["pre"], _ = build_preconditioner(twin, x, load, settings)
        x, info = stage_b_active_set_newton(twin, x, load, round_settings, state["pre"], residual_start=residual_start)
        state["stage_a"] = info["status"] != "converged"
        return x

    return solve


def _with_tolerance(settings: ReferenceSettings, tolerance: float | None) -> ReferenceSettings:
    """`settings` with `residual_tolerance` replaced (a loose round of the load chain); unchanged for None."""
    if tolerance is None or tolerance == settings.residual_tolerance:
        return settings
    return dataclasses.replace(settings, residual_tolerance=float(tolerance))


def stage_a_lbfgs(
    twin, x: Tensor, load: Tensor, settings: ReferenceSettings, *, residual_start: float | None = None
) -> tuple[Tensor, dict]:
    """L-BFGS with strong Wolfe line search on the frozen-load energy over the free corners. Stops at
    `lbfgs_iterations`, at a zero step, or when the largest gradient entry is below `residual_tolerance x
    residual_start / sqrt(n_free)` (which bounds the free-corner norm by the tolerance). Returns `(x, info)` with
    `info` holding `iterations`, `evaluations`, `energy`, `residual`."""
    pinned = twin.pinned[:, None]
    x = x.detach().clone()
    if residual_start is None:
        residual_start = _free_norm(twin, frozen_load_energy_and_grad(twin, x, load)[1])
    n_free = max(int((~twin.pinned).sum()) * 3, 1)
    tol_grad = settings.residual_tolerance * residual_start / math.sqrt(n_free)
    iterations = evaluations = 0
    if settings.lbfgs_iterations > 0 and n_free > 0:
        xp = x.clone().requires_grad_(True)
        opt = torch.optim.LBFGS(
            [xp],
            lr=1.0,
            max_iter=settings.lbfgs_iterations,
            max_eval=2 * settings.lbfgs_iterations,
            tolerance_grad=tol_grad,
            tolerance_change=0.0,
            history_size=settings.lbfgs_history,
            line_search_fn="strong_wolfe",
        )

        def closure():
            opt.zero_grad()
            E = frozen_load_energy(twin, xp, load).sum()
            E.backward()
            xp.grad.masked_fill_(pinned, 0.0)
            return E

        opt.step(closure)
        state = opt.state[xp]
        iterations, evaluations = int(state.get("n_iter", 0)), int(state.get("func_evals", 0))
        x_new = xp.detach()
        if bool(torch.isfinite(x_new).all()):
            x = x_new
    E, g = frozen_load_energy_and_grad(twin, x, load)
    return x, {
        "iterations": iterations,
        "evaluations": evaluations,
        "energy": float(E.sum()),
        "residual": _free_norm(twin, g),
    }


def pcg(
    operator: object,
    rhs: Tensor,
    preconditioner: Preconditioner | None,
    *,
    tolerance: float,
    max_iterations: int,
) -> tuple[Tensor, dict]:
    """Preconditioned conjugate gradients for `operator(v) -> H v` on [N,3] vectors to relative residual `tolerance`.
    Negative curvature stops the iteration and reports it in `info["negative_curvature"]` so the caller applies the
    Levenberg-Marquardt shift. Returns `(solution, info)` with `iterations`, `residual`, `converged`."""
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    info = {"iterations": 0, "residual": 1.0, "converged": False, "negative_curvature": False}
    rhs_norm = float(rhs.norm())
    if rhs_norm == 0.0:
        info["converged"] = True
        info["residual"] = 0.0
        return x, info
    z = preconditioner.apply(r) if preconditioner is not None else r
    p = z.clone()
    rz = _dot(r, z)
    if rz <= 0.0:
        return x, info
    for k in range(max_iterations):
        Ap = operator(p)
        pAp = _dot(p, Ap)
        if not math.isfinite(pAp) or pAp <= 0.0:
            info["negative_curvature"] = True
            break
        alpha = rz / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        res = float(r.norm()) / rhs_norm
        info["iterations"], info["residual"] = k + 1, res
        if res <= tolerance:
            info["converged"] = True
            break
        z = preconditioner.apply(r) if preconditioner is not None else r
        rz_new = _dot(r, z)
        if rz_new <= 0.0:
            break
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, info


def wall_rate(twin, d0: Tensor, vn0: Tensor, d1: Tensor, vn1: Tensor) -> Tensor:
    """The approach rate `vn` at the wall `d = 0` of a step whose ends have `(d0, vn0)` and `(d1, vn1)` [Q]: the
    size of the damping jump there is `kd/2 relu(-vn)^2`, so a pair with `wall_rate >= 0` has no wall. For plane
    and static-face pairs `vn + d` is constant along the step (`vn = n . (xs - anchor)`, `d = r - n . (xs - p)`
    with `p`, `n` fixed), so the rate at `d = 0` is `vn0 + d0` exactly; for body pairs (whose partner moves) `vn` is
    interpolated linearly at the crossing fraction `d0 / (d0 - d1)`."""
    is_body = twin.pairs.partner_body >= 0
    span = d0 - d1
    t = torch.where(span.abs() > 0, d0 / torch.where(span == 0, torch.ones_like(span), span), torch.zeros_like(d0))
    t = t.clamp(0.0, 1.0)
    interpolated = vn0 + t * (vn1 - vn0)
    return torch.where(is_body, interpolated, vn0 + d0)


def _wall_crossings(twin, x: Tensor, x1: Tensor, active: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """What the step from `x` to `x1` crosses: `(cross_d [Q], side [Q], cross_J [C,8])`. A pair crosses when it is
    valid, inactive, its depth changes sign and the approach rate at the wall is negative (`wall_rate < 0`: the
    damping energy jumps there); `side` is +1 for a pair starting outside (`d <= 0`) and -1 inside, so
    `side x d > 0` means "across the wall". A Gauss point crosses when its `J` turns from positive to
    non-positive."""
    cross_J = (_gauss_J(twin, x) > 0) & (_gauss_J(twin, x1) <= 0)
    if not _has_pairs(twin):
        empty = torch.zeros(0, dtype=torch.bool, device=x.device)
        return empty, empty.to(x.dtype), cross_J
    d0, vn0 = pair_depth_and_rate(twin, x)
    d1, vn1 = pair_depth_and_rate(twin, x1)
    has_wall = wall_rate(twin, d0, vn0, d1, vn1) < 0
    crosses = ((d0 <= 0) & (d1 > 0)) | ((d0 > 0) & (d1 <= 0))
    side = torch.where(d0 <= 0, 1.0, -1.0).to(x.dtype)
    return twin.pairs.valid & ~active & crosses & has_wall, side, cross_J


def _wall_guard(twin, x: Tensor, direction: Tensor, active: Tensor, tolerance: float) -> tuple[float, Tensor]:
    """`wall_guard_step` plus the crossing pairs of the whole step (what stage B activates after the cut)."""
    x1 = x + direction
    cross_d, side, cross_J = _wall_crossings(twin, x, x1, active)
    if not (bool(cross_J.any()) or bool(cross_d.any())):
        return 1.0, cross_d

    def violation(alpha: float) -> float:
        xa = x + alpha * direction
        worst = -math.inf
        if bool(cross_J.any()):
            worst = max(worst, float((-_gauss_J(twin, xa))[cross_J].max()) + 1e-12)
        if bool(cross_d.any()):
            d, _ = pair_depth_and_rate(twin, xa)
            worst = max(worst, float((side * d)[cross_d].max()))
        return worst

    lo, f_lo = 0.0, violation(0.0)
    hi, f_hi = 1.0, violation(1.0)
    if f_lo > 0.0:  # already past a wall at x: nothing to protect along this step
        return 1.0, cross_d
    last = 0
    for _ in range(WALL_GUARD_ITERATIONS):
        if -tolerance < f_lo <= 0.0 or hi - lo < 1e-15:
            break
        mid = lo + (hi - lo) * (-f_lo) / (f_hi - f_lo) if f_hi > f_lo else 0.5 * (lo + hi)
        mid = min(max(mid, lo + 1e-3 * (hi - lo)), hi - 1e-3 * (hi - lo))
        f_mid = violation(mid)
        if f_mid <= 0.0:
            lo, f_lo = mid, f_mid
            if last == -1:  # Illinois: halve the stale end's weight
                f_hi *= 0.5
            last = -1
        else:
            hi, f_hi = mid, f_mid
            if last == 1:
                f_lo *= 0.5
            last = 1
    return lo, cross_d


def wall_guard_step(twin, x: Tensor, direction: Tensor, active: Tensor, *, tolerance: float = 5e-10) -> float:
    """The largest step `alpha <= 1` along `direction` that crosses no inactive wall and inverts no Gauss point.

    A wall is the depth `d = 0` of a pair that approaches its partner there (`wall_rate < 0`): the damping energy
    jumps there, from either side, so an inactive pair whose depth changes sign along the step is stopped at the
    wall (within `tolerance`, on its starting side), where the next iteration makes it active. A
    Gauss point's `J = 0` is a wall too (the stiffened lambda of `physics.effective_lambda`). The crossing is located
    by regula falsi on the worst violation, exact in one step for the affine depth of plane and static-face pairs,
    a few iterations for body pairs."""
    return _wall_guard(twin, x, direction, active, tolerance)[0]


def _band_active(twin, x: Tensor, released: Tensor) -> Tensor:
    """The working set of stage B at `x`: valid pairs within `WORK_BAND` of the wall that approach it (`vn < 0`),
    minus the released ones (their multiplier pulled away from the wall and they have not left the band yet)."""
    if not _has_pairs(twin):
        return torch.zeros(0, dtype=torch.bool, device=x.device)
    d, vn = pair_depth_and_rate(twin, x)
    return twin.pairs.valid & (d.abs() < WORK_BAND) & (vn < 0) & ~released


def _trial_crossings(twin, x: Tensor, x_t: Tensor, work: Tensor, released: Tensor) -> Tensor:
    """The pairs a line-search trial from `x` to `x_t` carries across a wall, given the working set `work`: every
    crossing of a pair that is not released, plus the crossings of released pairs into penetration (`d > 0` at the
    trial: the damping jump is paid there, so the release does not hold)."""
    cross, side, _ = _wall_crossings(twin, x, x_t, work)
    inward = side > 0  # the pair started outside and ends inside
    return cross & (~released | inward)


def _restore_onto_wall(
    twin, x: Tensor, work: Tensor, target: float, tolerance: float, metric: Preconditioner | None
) -> tuple[Tensor, _TangentSpace]:
    """Put every pair of `work` at depth `target` (within `tolerance`), rebuilding the Jacobian at every Newton step
    (the partner faces deform with the move). Returns the restored `x` and the tangent space built there."""
    tangent = _TangentSpace(twin, x, work)
    for _ in range(RESTORATION_ITERATIONS):
        if tangent.count == 0:
            break
        d, _ = pair_depth_and_rate(twin, x)
        gap = target - d[tangent.idx]
        if float(gap.abs().max()) <= tolerance:
            break
        if metric is None or float(gap.abs().max()) <= METRIC_RESTORE_GAP:
            x = x + tangent.apply_Jt(tangent.solve_gram(gap))
        else:
            x = x + metric.apply(tangent.apply_Jt(tangent._solve_metric_gram(gap, metric)))
        tangent = _TangentSpace(twin, x, tangent.active)
    return x, tangent


def stage_b_active_set_newton(
    twin,
    x: Tensor,
    load: Tensor,
    settings: ReferenceSettings,
    preconditioner: Preconditioner | None = None,
    *,
    residual_start: float | None = None,
    log: list[str] | None = None,
) -> tuple[Tensor, dict]:
    """Active-set Newton with PCG on the tangent space and the wall guard.

    The working set holds the pairs within `WORK_BAND` of their wall that approach it, kept exactly on the wall
    (`d = -active_distance / 2`, the outside) by `_restore_onto_wall`. Every iteration: pairs whose multiplier
    pulls away from the wall, and pairs whose approach rate at the wall is not negative (no damping jump: nothing
    holds them there, they must move to their smooth equilibrium), are released; the Newton direction solves
    `P H P z = -P g` by PCG on the tangent space (Levenberg-Marquardt shift on negative curvature); the step is cut
    where a Gauss point would invert; the line search on the projected residual evaluates every trial point with
    the pairs the step carries across a wall activated and restored onto it (so many pairs reach their walls in one
    step; a released pair carried into penetration counts as a crossing again and loses its release), and accepts
    a trial whose KKT residual decreases without raising the energy by more than `ENERGY_SLACK` relative (the
    best-merit fallback obeys the same energy guard). Stop: projected residual `<= residual_tolerance x
    residual_start`, working set stable for `stable_active_iterations` iterations; `newton_iterations` at most.
    A "converged" result whose working set differs from `wall_active_set` at the final `x`, or whose energy ended
    above the start by more than the slack, is downgraded to "stalled" (`active_set_consistent`, `energy_increased`
    in `info`; the projected residual is then recomputed with the design's set).

    Returns `(x, info)` with `info` holding `status` ("converged", "stalled", "cycling"), `iterations`,
    `active_set_size`, `residual_projected`, `residual_raw`, `residual_start`, `energy`, `pcg_iterations`,
    `lm_shifts`, `line_search_failures`, `multiplier_min`, `energy_increased`, `energy_increase_rel`,
    `active_set_consistent`. `log` receives one line per iteration when given."""
    pinned = twin.pinned[:, None]
    eps = settings.active_distance
    target, restore_tol = -0.5 * eps, 0.25 * eps
    x = x.detach().clone()
    if residual_start is None:
        residual_start = _free_norm(twin, frozen_load_energy_and_grad(twin, x, load)[1])
    tol = settings.residual_tolerance * residual_start
    Q = twin.pairs.count if _has_pairs(twin) else 0
    released = torch.zeros(Q, dtype=torch.bool, device=x.device)
    x, tangent = _restore_onto_wall(twin, x, _band_active(twin, x, released), target, restore_tol, preconditioner)
    E, g = frozen_load_energy_and_grad(twin, x, load)
    r = tangent.project(g)
    E_start = float(E.sum())
    diag_scale = float(_hessian_diagonal(twin, x, load).abs().mean())
    if not math.isfinite(diag_scale) or diag_scale <= 0.0:
        diag_scale = 1.0
    mu = 0.0
    stable = settings.stable_active_iterations if tangent.count == 0 else 0
    stalls = 0
    status = "stalled"
    info = {"pcg_iterations": 0, "lm_shifts": 0, "line_search_failures": 0, "iterations": 0, "activations": 0}
    best_by_key: dict[tuple, float] = {}
    repeats: dict[tuple, int] = {}
    all_pairs = torch.ones(Q, dtype=torch.bool, device=x.device)  # "every pair active": the J guard alone
    for it in range(settings.newton_iterations):
        res = _free_norm(twin, r)
        if res <= tol and stable >= settings.stable_active_iterations:
            status = "converged"
            break
        key = tuple(tangent.idx.tolist())
        if res >= 0.999 * best_by_key.get(key, math.inf):
            repeats[key] = repeats.get(key, 0) + 1
            if repeats[key] >= CYCLE_REPEATS:
                status = "cycling"
                break
        else:
            best_by_key[key] = res
        # pairs whose multiplier pulls away from the wall, or whose approach rate at the wall is not negative (no
        # damping jump: nothing holds them there), leave the working set
        if tangent.count > 0:
            leave = tangent.multipliers(g) < 0
            _, vn_now = pair_depth_and_rate(twin, x)
            leave |= vn_now[tangent.idx] >= 0
            if bool(leave.any()):
                released[tangent.idx[leave]] = True
                tangent = _TangentSpace(twin, x, tangent.active & ~released)
                r = tangent.project(g)
                res = _free_norm(twin, r)
                stable = 0
        # the Newton direction on the tangent space
        H = _HessianOperator(twin, x, load)
        pre = _ProjectedPreconditioner(preconditioner, tangent) if preconditioner is not None else None

        def operator(v, H=H, tangent=tangent, mu=mu):
            pv = tangent.project(v)
            return tangent.project(H(pv)) + mu * pv

        z, pinfo = pcg(operator, -r, pre, tolerance=settings.pcg_forcing, max_iterations=PCG_MAX_ITERATIONS)
        info["pcg_iterations"] += pinfo["iterations"]
        shifts = 0
        while pinfo["negative_curvature"] and shifts < LM_SHIFTS_MAX:
            mu = max(10.0 * mu, 1e-4 * diag_scale)
            info["lm_shifts"] += 1
            shifts += 1
            z, pinfo = pcg(operator, -r, pre, tolerance=settings.pcg_forcing, max_iterations=PCG_MAX_ITERATIONS)
            info["pcg_iterations"] += pinfo["iterations"]
        if float(z.norm()) == 0.0 or not bool(torch.isfinite(z).all()) or _dot(z, g) > 0.0:
            z = pre.apply(-r) if pre is not None else -r  # not a descent direction (inexact solve): steepest descent
        # the step is cut where a Gauss point would invert; wall crossings are activated inside the line search
        alpha = _wall_guard(twin, x, z, all_pairs, 0.5 * eps)[0] if twin.C > 0 else 1.0
        merit0, E0 = res, float(E.sum())
        best = None
        accepted = None
        energy_cap = E0 + ENERGY_SLACK * abs(E0)
        for _ in range(LINE_SEARCH_HALVINGS):
            x_t = x + alpha * z
            work = tangent.active.clone()
            unreleased = torch.zeros(Q, dtype=torch.bool, device=x.device)
            for _round in range(3):  # the restoration itself may carry other pairs across their walls
                cross = _trial_crossings(twin, x, x_t, work, released) if Q > 0 else work
                if Q > 0 and bool(cross.any()):
                    work |= cross
                    unreleased |= cross & released
                x_t, tangent_t = _restore_onto_wall(twin, x_t, work, target, restore_tol, preconditioner)
                if Q == 0 or not bool(_trial_crossings(twin, x, x_t, tangent_t.active, released).any()):
                    break
            E_t, g_t = frozen_load_energy_and_grad(twin, x_t, load)
            if not bool(torch.isfinite(E_t).all()):
                alpha *= 0.5
                continue
            m_t = _free_norm(twin, tangent_t.project(g_t))
            E_sum = float(E_t.sum())
            if log is not None:
                log.append(
                    f"  try alpha {alpha:.3g}: merit {m_t:.3e} (from {merit0:.3e}), energy {E_sum:.12g}, "
                    f"|A| {tangent_t.count}"
                )
            if E_sum <= energy_cap and (best is None or m_t < best[0]):
                best = (m_t, x_t, E_t, g_t, tangent_t, unreleased)
            if m_t <= (1.0 - 1e-4 * alpha) * merit0 and E_sum <= energy_cap:
                accepted = (x_t, E_t, g_t, tangent_t, unreleased)
                break
            alpha *= 0.5
        if accepted is None:
            if best is not None and best[0] < merit0:  # the best-merit trial, under the same energy guard
                accepted = best[1:]
            else:
                info["line_search_failures"] += 1
                stalls += 1
                mu = max(10.0 * mu, 1e-4 * diag_scale)  # a more gradient-like direction next time
                if stalls >= STALL_LIMIT:
                    break
                info["iterations"] = it + 1
                continue
        stalls = 0
        x_prev, work_prev = x, tangent.active
        x, E, g, tangent, unreleased = accepted
        if mu > 0.0 and not pinfo["negative_curvature"]:
            mu = 0.0 if mu < 1e-12 * diag_scale else 0.1 * mu
        if Q > 0:  # released pairs that left the band, or that crossed back into penetration, become eligible again
            d, _ = pair_depth_and_rate(twin, x)
            released &= (d.abs() < WORK_BAND) & ~unreleased
            info["activations"] += int((tangent.active & ~work_prev).sum())
        r = tangent.project(g)
        changed = not torch.equal(tangent.active, work_prev)
        stable = 0 if changed else stable + 1
        info["iterations"] = it + 1
        if log is not None:
            step = float(((x - x_prev) * z).sum() / max(float((z * z).sum()), 1e-300))
            log.append(
                f"newton {it + 1}: residual {_free_norm(twin, r):.3e} (tol {tol:.3e}), energy {float(E.sum()):.12g}, "
                f"|A| {tangent.count}, alpha {step:.3g}, pcg {pinfo['iterations']} ({pinfo['residual']:.2e}), "
                f"mu {mu:.2e}, stable {stable}, activations {info['activations']}"
            )
    else:
        res = _free_norm(twin, r)
        if res <= tol and stable >= settings.stable_active_iterations:
            status = "converged"
    E_end = float(E.sum())
    increase_rel = (E_end - E_start) / max(abs(E_start), 1e-300)
    energy_increased = E_end > E_start + ENERGY_SLACK * abs(E_start)
    # the working set must be the design's active set at the final x; else the certificate may not say converged
    design_set = wall_active_set(twin, x, settings)
    consistent = bool(torch.equal(tangent.active, design_set))
    if not consistent:
        tangent = _TangentSpace(twin, x, design_set)
        r = tangent.project(g)
        if log is not None:
            log.append(
                f"working set ({int(tangent.active.sum())}) differs from the design's active set "
                f"({int(design_set.sum())}): projected residual recomputed, status not converged"
            )
    if status == "converged" and (not consistent or energy_increased):
        status = "stalled"
    lam = tangent.multipliers(g)
    info.update(
        {
            "status": status,
            "active_set_size": tangent.count,
            "residual_projected": _free_norm(twin, r),
            "residual_raw": _free_norm(twin, g.masked_fill(pinned, 0.0)),
            "residual_start": residual_start,
            "energy": E_end,
            "energy_increased": bool(energy_increased),
            "energy_increase_rel": float(increase_rel),
            "active_set_consistent": consistent,
            "multiplier_min": float(lam.min()) if lam.numel() > 0 else None,
            "mu": mu,
        }
    )
    return x, info


# ----------------------------------------------------------------------------------------------- preconditioner


def _det3(F: Tensor) -> Tensor:
    """`det F` of [...,3,3] by the cofactor expansion: a polynomial in the entries, which `torch.func.hessian`
    differentiates cleanly where `torch.linalg.det`'s backward (through the inverse) is NaN near `F = I`."""
    a, b, c = F[..., 0, 0], F[..., 0, 1], F[..., 0, 2]
    d, e, f = F[..., 1, 0], F[..., 1, 1], F[..., 1, 2]
    g, h, i = F[..., 2, 0], F[..., 2, 1], F[..., 2, 2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _stable_neo_hookean(F: Tensor, lam: Tensor) -> Tensor:
    """`physics.stable_neo_hookean` with `_det3` for `J` (the same `effective_lambda` stiffening)."""
    I_C = (F * F).sum((-1, -2))
    J = _det3(F)
    lam_nh = physics.effective_lambda(lam, J) + 1.0
    return 0.5 * (I_C - 3.0) + 0.5 * lam_nh * (J - 1.0) ** 2 - (J - 1.0)


def _cell_energy(x8: Tensor, lam: Tensor, eta: Tensor, C_prev: Tensor, scale: Tensor, Gq: Tensor, w: Tensor) -> Tensor:
    """Elastic plus damping energy of one cell from its corners [8,3] (the per-cell terms of
    `physics.elastic_damping`, written per cell for `torch.func.hessian`, with the explicit determinant of
    `_stable_neo_hookean` so the blocks of rest-shaped cells are finite)."""
    F = torch.einsum("kr,qka->qra", x8, Gq)
    E_el = (w * _stable_neo_hookean(F, lam)).sum()
    C_now = hx.mat3_tn(F, F)
    E_damp = 0.5 * eta * (w * ((C_now - C_prev) ** 2).sum((-1, -2))).sum()
    return scale * (E_el + E_damp)


def _cell_hessian_blocks(twin, x: Tensor, *, chunk: int = 8192) -> Tensor:
    """The exact Hessian of every cell's elastic plus damping energy with respect to its 8 corners, [C,24,24]
    (row index `3 k + a` for corner k, axis a), in chunks of cells."""
    m = twin.material
    lam, eta = m.lam[twin.cell_obj], m.eta[twin.cell_obj]
    scale = m.mu_scale.to(x.dtype)[twin.cell_obj]
    xc = x.detach()[twin.cells]
    hess = torch.func.vmap(torch.func.hessian(_cell_energy), in_dims=(0, 0, 0, 0, 0, None, None))
    out = []
    for start in range(0, twin.C, chunk):
        sl = slice(start, min(start + chunk, twin.C))
        H = hess(xc[sl], lam[sl], eta[sl], twin.C_prev[sl], scale[sl], twin.hc.Gq, twin.hc.weights)
        out.append(H.reshape(-1, 24, 24))
    blocks = torch.cat(out) if out else torch.zeros(0, 24, 24, dtype=x.dtype, device=x.device)
    if not bool(torch.isfinite(blocks).all()):
        bad = int((~torch.isfinite(blocks).reshape(blocks.shape[0], -1).all(1)).sum())
        raise RuntimeError(f"cell Hessian blocks: {bad} of {blocks.shape[0]} cell blocks are not finite")
    return blocks


def _clamp_blocks(H: Tensor) -> Tensor:
    """Symmetric blocks with their eigenvalues clamped to `BLOCK_EIGENVALUE_FLOOR` of the largest one. Blocks that
    are already positive definite (Cholesky succeeds) are kept as they are; the rest are eigen-decomposed one by
    one, and a block whose `eigh` fails (LAPACK can give up on many repeated eigenvalues) gets the deterministic
    shift `BLOCK_EIGENVALUE_FLOOR x max |diagonal|` added instead. Raises on a non-finite block."""
    if not bool(torch.isfinite(H).all()):
        raise RuntimeError("cell Hessian blocks are not finite")
    H = 0.5 * (H + H.transpose(1, 2))
    if H.shape[0] == 0:
        return H
    _, info = torch.linalg.cholesky_ex(H)
    bad = (info != 0).nonzero().flatten()
    if bad.numel() == 0:
        return H
    out = H.clone()
    for k in bad.tolist():
        B = H[k]
        scale = float(B.diagonal().abs().max()) or 1.0
        try:
            evals, evecs = torch.linalg.eigh(B)
        except RuntimeError:
            out[k] = B + (BLOCK_EIGENVALUE_FLOOR * scale) * torch.eye(B.shape[0], dtype=B.dtype, device=B.device)
            continue
        floor = BLOCK_EIGENVALUE_FLOOR * max(float(evals.max()), 1e-300)
        evals = evals.clamp_min(floor)
        out[k] = (evecs * evals) @ evecs.T
    return out


def _inertia_diagonal(twin) -> Tensor:
    """`rho m_i` per corner [N], zero on pinned rows."""
    rho = unit_rho(twin.material)[twin.corner_obj]
    return (rho * twin.mass.to(rho.dtype)).masked_fill(twin.pinned, 0.0)


def _pair_blocks(twin, x: Tensor, load: Tensor, *, coupled: bool) -> tuple[Tensor, Tensor, Tensor]:
    """(supports [Q,8], weights [Q,8], K [Q,3,3]) of the pair stiffness at `x` with the frozen load: `K` is the
    Hessian of the pair's energy with respect to the relative translation of the sample and its partner point
    (`contact.pair_stiffness` with `f_n = load`, which is what the frozen-load energy's friction uses; a pair held
    at the wall has `ke relu(d) = 0` but a sticking load, and that tangential stiffness `2 mu_f f_n / eps`
    dominates the contact rows). The relative translation is `sum_k weights_k x_{supports_k}`: 1/4 on the four
    sample corners and, with `coupled`, minus the held closest-point weights on a body pair's partner corners
    (-1 and 0 where absent), so the Hessian block between corners i and j is `w_i w_j K`. Invalid rows zero."""
    if not _has_pairs(twin):
        z = lambda *shape, dt=x.dtype: torch.zeros(*shape, dtype=dt, device=x.device)  # noqa: E731
        return z(0, 8, dt=torch.int64), z(0, 8), z(0, 3, 3)
    pairs = twin.pairs
    xd = x.detach()
    xs, _p, n, gap, r_total, delta = contact._geometry(twin, xd, pairs)
    m, o = twin.material, pairs.obj
    ke, kd, mu_f, eps = m.ke[o], m.kd[o], m.mu_f[o], m.friction_eps[o]
    d = r_total - gap
    active = ((d > 0) & pairs.valid).to(x.dtype)
    vn = (n * delta).sum(-1)
    u = delta - vn[:, None] * n
    y = (u * u).sum(-1).clamp_min(1e-24).sqrt()
    inside = y < eps
    f1_y = torch.where(inside, 2.0 / eps - y / eps**2, 1.0 / y)  # f0'(y) / y
    f2 = torch.where(inside, 2.0 / eps - 2.0 * y / eps**2, torch.zeros_like(y))  # f0''(y)
    f_n = (mu_f * load.detach()).masked_fill(~pairs.valid, 0.0)
    eye = torch.eye(3, dtype=x.dtype, device=x.device)
    nn = n[:, :, None] * n[:, None, :]
    uu = u[:, :, None] * u[:, None, :] / (y * y)[:, None, None]
    normal = ke * active + kd * active * (vn < 0).to(x.dtype)
    K = normal[:, None, None] * nn + f_n[:, None, None] * (
        (f2 - f1_y)[:, None, None] * uu + f1_y[:, None, None] * (eye - nn)
    )
    sup = _pair_supports(twin)
    weights = torch.zeros(pairs.count, 8, dtype=x.dtype, device=x.device)
    weights[:, :4] = 0.25
    if coupled:
        is_body = pairs.partner_body >= 0
        if bool(is_body.any()):
            c = xd[sup[:, 4:].clamp_min(0)]  # [Q,4,3] partner corners (garbage where not a body pair, masked below)
            with torch.no_grad():
                _, w = contact.closest_point_on_quad(xs, c[:, 0], c[:, 1], c[:, 2], c[:, 3])
            weights[:, 4:] = (-w).masked_fill(~is_body[:, None], 0.0)
    else:
        sup = torch.cat([sup[:, :4], torch.full_like(sup[:, 4:], -1)], 1)
    weights = weights.masked_fill(sup < 0, 0.0)
    return sup, weights, K


def _hessian_diagonal(twin, x: Tensor, load: Tensor) -> Tensor:
    """The diagonal of the frozen-load Hessian [N,3]: cell blocks, inertia and the owner-side pair stiffness with
    the frozen load; pinned rows zero."""
    blocks = _cell_hessian_blocks(twin, x)
    diag = torch.zeros(twin.N, 3, dtype=x.dtype, device=x.device)
    if blocks.numel() > 0:
        cell_diag = blocks.diagonal(dim1=1, dim2=2).reshape(-1, 8, 3)
        diag = diag.index_add(0, twin.cells.reshape(-1), cell_diag.reshape(-1, 3))
    diag = diag + _inertia_diagonal(twin)[:, None]
    sup, weights, K = _pair_blocks(twin, x, load, coupled=True)
    if K.numel() > 0:
        kd = K.diagonal(dim1=1, dim2=2)  # [Q,3]
        contrib = (weights**2)[:, :, None] * kd[:, None, :]  # [Q,8,3]
        diag = diag.index_add(0, sup.clamp_min(0).reshape(-1), contrib.reshape(-1, 3))
    return diag.masked_fill(twin.pinned[:, None], 0.0)


def _block_hessian_entries(twin, x: Tensor, load: Tensor, *, coupled: bool) -> tuple[Tensor, Tensor, Tensor, int]:
    """COO entries `(rows, cols, values)` of the approximate Hessian over the free degrees of freedom (dof
    `3 pos[i] + a`, `pos` the free-corner rank), and the dof count: clamped cell blocks, inertia and the pair
    blocks. Without `coupled` a pair enters only through the owner's sample corners, so no entry crosses a body
    (the per-body block-diagonal matrix); with it the body pairs also couple the partner corners (one sparse SPD
    matrix of the whole scene, for a factor that holds it all)."""
    dev = x.device
    free = ~twin.pinned
    pos = torch.full((twin.N,), -1, dtype=torch.int64, device=dev)
    pos[free] = torch.arange(int(free.sum()), device=dev)
    n_dof = 3 * int(free.sum())
    rows, cols, vals = [], [], []

    def add(corner_r: Tensor, corner_c: Tensor, block: Tensor, present: Tensor | None = None) -> None:
        """Entries of blocks [..., 3, 3] between corners `corner_r` and `corner_c` [...] (both free, and `present`)."""
        pr, pc = pos[corner_r], pos[corner_c]
        keep = (pr >= 0) & (pc >= 0)
        if present is not None:
            keep = keep & present
        a = torch.arange(3, device=dev)
        r = (pr[..., None, None] * 3 + a[:, None]).expand(*block.shape)
        c = (pc[..., None, None] * 3 + a[None, :]).expand(*block.shape)
        k = keep[..., None, None].expand(*block.shape)
        rows.append(r[k])
        cols.append(c[k])
        vals.append(block[k])

    blocks = _clamp_blocks(_cell_hessian_blocks(twin, x)) if twin.C > 0 else None
    if blocks is not None and blocks.numel() > 0:
        B = blocks.reshape(-1, 8, 3, 8, 3).permute(0, 1, 3, 2, 4)  # [C,8,8,3,3]
        cr = twin.cells[:, :, None].expand(-1, 8, 8)
        cc = twin.cells[:, None, :].expand(-1, 8, 8)
        add(cr, cc, B)
    inertia = _inertia_diagonal(twin)
    eye = torch.eye(3, dtype=x.dtype, device=dev)
    corners = torch.arange(twin.N, device=dev)
    add(corners, corners, inertia[:, None, None] * eye)
    sup, weights, K = _pair_blocks(twin, x, load, coupled=coupled)
    if K.numel() > 0:
        present = (sup >= 0) & (weights != 0)
        both = present[:, :, None] & present[:, None, :]
        sup = sup.clamp_min(0)
        cr = sup[:, :, None].expand(-1, 8, 8)
        cc = sup[:, None, :].expand(-1, 8, 8)
        ww = weights[:, :, None] * weights[:, None, :]
        add(cr, cc, ww[..., None, None] * K[:, None, None], both)
    return torch.cat(rows), torch.cat(cols), torch.cat(vals), n_dof


class _BlockPreconditioner(Preconditioner):
    """The per-body block Hessian factored once: cuDSS (nvmath) on CUDA, dense Cholesky per body otherwise."""

    def __init__(self, twin, x: Tensor, load: Tensor):
        dev = x.device
        self.pinned = twin.pinned[:, None]
        self.free = ~twin.pinned
        cudss = dev.type == "cuda" and sparse_solver_available()
        n_free = int(self.free.sum())
        whole = cudss or n_free <= DENSE_BLOCK_MAX_CORNERS  # one factor of the whole scene: the body pairs couple
        rows, cols, vals, n_dof = _block_hessian_entries(twin, x, load, coupled=whole)
        self.n_dof = n_dof
        coo = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (n_dof, n_dof)).coalesce()
        self.solver = None
        self.blocks: list[tuple[int, int, Tensor]] = []
        if cudss:
            from ..fusion import CsrSolver

            self.solver = CsrSolver(coo.to_sparse_csr(), dev)
            super().__init__("cudss_block")
            return
        # dense Cholesky: the whole scene when it is small, else per body (the free corners of a body are
        # contiguous in dof order)
        free_count = self.free.to(torch.int64)
        starts = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), free_count.cumsum(0)])
        idx = coo.indices()
        ranges = (
            [(0, n_dof)]
            if whole
            else [(3 * int(starts[twin.corner_off[o]]), 3 * int(starts[twin.corner_off[o + 1]])) for o in range(twin.O)]
        )
        for o, (d0, d1) in enumerate(ranges):
            n = d1 - d0
            if n == 0:
                continue
            if n > 3 * DENSE_BLOCK_MAX_CORNERS:
                raise RuntimeError(
                    f"block preconditioner: body {o} has {n // 3} free corners, above the dense fallback's cap of "
                    f"{DENSE_BLOCK_MAX_CORNERS} (cuDSS needs CUDA and nvmath)"
                )
            sel = (idx[0] >= d0) & (idx[0] < d1) & (idx[1] >= d0) & (idx[1] < d1)
            dense = torch.zeros(n, n, dtype=x.dtype, device=dev)
            dense.index_put_((idx[0][sel] - d0, idx[1][sel] - d0), coo.values()[sel], accumulate=True)
            dense = 0.5 * (dense + dense.T)
            jitter = 1e-12 * float(dense.diagonal().abs().mean())
            L, info = torch.linalg.cholesky_ex(dense + jitter * torch.eye(n, dtype=x.dtype, device=dev))
            if int(info) != 0:
                raise RuntimeError(f"block preconditioner: body {o}'s block is not positive definite")
            self.blocks.append((d0, d1, L))
        super().__init__("dense_block" if not whole else "dense_coupled")

    def apply(self, r: Tensor) -> Tensor:
        rhs = r.masked_fill(self.pinned, 0.0)[self.free].reshape(-1)
        if self.solver is not None:
            sol = self.solver.solve_cols(rhs[:, None])[:, 0]
        else:
            sol = torch.zeros_like(rhs)
            for d0, d1, L in self.blocks:
                sol[d0:d1] = torch.cholesky_solve(rhs[d0:d1, None], L)[:, 0]
        out = torch.zeros_like(r)
        out[self.free] = sol.reshape(-1, 3)
        return out

    def release(self) -> None:
        if self.solver is not None:
            self.solver.free()
            self.solver = None


def block_hessian_cudss(twin, x: Tensor, load: Tensor) -> Preconditioner:
    """A float64 factor of the approximate Hessian: eigenvalue-clamped cell blocks from
    `torch.func.vmap(torch.func.hessian(...))`, the inertia diagonal, the pair blocks with the frozen load. cuDSS
    through nvmath on CUDA (name "cudss_block": one sparse matrix of the whole scene, body pairs coupling their two
    bodies); otherwise a dense Cholesky of the whole scene when it has at most `DENSE_BLOCK_MAX_CORNERS` free
    corners ("dense_coupled") or per body without the coupling ("dense_block"), which raises for a body above the
    cap."""
    return _BlockPreconditioner(twin, x, load)


class _FusionPreconditioner(Preconditioner):
    """`K_s^-1 (x) I_3` per body through `Fusion.factor(grid, torch.float64)`, scaled by the body's `mu_scale`; a
    free body's translation (which `K_s` cannot carry) comes from the inertia, `t = sum r_i / sum rho m_i`.
    `shift`: add `rho / mu_scale` to the Kron eigenvalues (the shifted eigen-decomposition; Kron grids only)."""

    def __init__(self, twin, fusion: Fusion, name: str, *, shift: bool = False):
        super().__init__(name)
        self.twin, self.fusion, self.shift = twin, fusion, shift
        self.pinned = twin.pinned[:, None]
        m = twin.material
        self.scale = m.mu_scale.to(torch.float64)
        self.rho = unit_rho(m).to(torch.float64)
        self.mass = _inertia_diagonal(twin)
        for grp in twin.groups:  # build (and validate) every factor now, so a fallback happens before the solve
            fusion.factor(grp.grid, torch.float64)

    def _solve(self, fac, g: Tensor, objects: Tensor) -> Tensor:
        """`K_ff^-1 g` on [n, Pf, 3], with the per-object shift when asked."""
        if not self.shift:
            return fac.solve(g)
        from ..fusion import KronFactor

        if not isinstance(fac, KronFactor):
            raise ValueError("the shifted preconditioner needs Kron factors")
        n = g.shape[0]
        T = g.reshape(n, *fac.shape, 3)
        for axis, V in enumerate(fac.V):
            T = fac._axis(V.T, T, axis)
        c = (self.rho[objects] / self.scale[objects]).reshape(n, 1, 1, 1, 1)
        T = T / (fac.denom[None, ..., None] + c)
        for axis, V in enumerate(fac.V):
            T = fac._axis(V, T, axis)
        return T.reshape(n, -1, 3)

    def apply(self, r: Tensor) -> Tensor:
        twin = self.twin
        r = r.masked_fill(self.pinned, 0.0)
        out = torch.zeros_like(r)
        for grp in twin.groups:
            grid = grp.grid
            n = grp.objects.numel()
            fac = self.fusion.factor(grid, torch.float64)
            g_all = r[grp.corner_idx].view(n, grid.P, 3)
            free_body = grid.pinned.numel() == 0
            if free_body:
                g_all = g_all - g_all.mean(1, keepdim=True)
            z = torch.zeros(n, grid.P, 3, dtype=r.dtype, device=r.device)
            z = z.index_copy_(1, fac.free, self._solve(fac, g_all[:, fac.free], grp.objects))
            z = z / self.scale[grp.objects][:, None, None]
            if free_body:
                total = r[grp.corner_idx].view(n, grid.P, 3).sum(1)
                M = self.mass[grp.corner_idx].view(n, grid.P).sum(1)
                z = z + (total / M.clamp_min(1e-300)[:, None])[:, None, :]
            out = out.index_copy_(0, grp.corner_idx, z.reshape(-1, 3))
        return out

    def release(self) -> None:
        for fac in self.fusion.factors.values():
            release = getattr(fac, "free", None)
            if callable(release):
                release()
        self.fusion.factors.clear()


def fusion_ks_preconditioner(twin) -> Preconditioner:
    """`K_s^-1 (x) I_3` applied as `Fusion.project_gradient` does through `Fusion.factor(grid, torch.float64)`;
    inertia ignored except for a free body's translation (`K_s` is the fusion weight matrix, not the elastic
    Hessian)."""
    return _FusionPreconditioner(twin, Fusion(), "fusion_ks")


def kron_preconditioner(twin, x: Tensor) -> Preconditioner:
    """The shifted Kron eigen-decomposition for box grids (`rho / mu_scale` added to the eigenvalues as the inertia's
    share); raises for a voxel body."""
    return _FusionPreconditioner(twin, Fusion(solver="kron"), "kron", shift=True)


class _JacobiPreconditioner(Preconditioner):
    def __init__(self, twin, x: Tensor, load: Tensor):
        super().__init__("jacobi")
        diag = _hessian_diagonal(twin, x, load)
        self.inv = torch.where(diag > 0, 1.0 / diag.clamp_min(1e-300), torch.zeros_like(diag))

    def apply(self, r: Tensor) -> Tensor:
        return r * self.inv


def jacobi_preconditioner(twin, x: Tensor, load: Tensor) -> Preconditioner:
    """The inverse diagonal of the frozen-load Hessian."""
    return _JacobiPreconditioner(twin, x, load)


def build_preconditioner(
    twin, x: Tensor, load: Tensor, settings: ReferenceSettings
) -> tuple[Preconditioner, list[str]]:
    """The preconditioner of `settings.preconditioner` ("auto": try `PRECONDITIONERS` in order). Returns the
    preconditioner and the names tried and abandoned before it (logged in the certificate)."""
    builders = {
        "cudss_block": lambda: block_hessian_cudss(twin, x, load),
        "fusion_ks": lambda: fusion_ks_preconditioner(twin),
        "kron": lambda: kron_preconditioner(twin, x),
        "jacobi": lambda: jacobi_preconditioner(twin, x, load),
    }
    name = settings.preconditioner
    if name == "auto":
        order = PRECONDITIONERS
    elif name in builders:
        order = (name,)
    else:
        raise ValueError(f"unknown preconditioner {name!r}; use 'auto' or one of {PRECONDITIONERS}")
    fallbacks: list[str] = []
    errors: list[str] = []
    for n in order:
        try:
            return builders[n](), fallbacks
        except (RuntimeError, ValueError, ImportError, MemoryError, NotImplementedError) as e:
            fallbacks.append(n)
            errors.append(f"{n}: {e}")
    raise RuntimeError("no preconditioner could be built: " + "; ".join(errors))


# ----------------------------------------------------------------------------------------------- certificate


def floors(twin, Y: Tensor, x_star: Tensor, load: Tensor) -> tuple[float, float]:
    """`(rho_floor, r_floor)`: the position ratio and the energy fraction of `fp32(x*)` cast back to float64 against
    `x*`, over the free corners (0 when the start already sits at `x*`). Both floors are magnitudes: the design
    writes `r_floor = r(fp32(x*))`, but `Phi(fp32 x*)` can lie below `Phi*` (float32 rounding moves wall pairs
    along the `lambda > 0` direction, where the energy decreases), so the floor takes `|Phi(fp32 x*) - Phi*|` over
    `|Phi(Y) - Phi*|`. A non-positive `Phi(Y) - Phi*` is flagged in the solver's log (`solve_reference`), not here;
    the skip rule of `states.skip_state` drops such a state."""
    x32 = x_star.to(torch.float32).to(torch.float64)
    rms_start = _free_rms(twin, Y - x_star)
    rho_floor = _free_rms(twin, x32 - x_star) / rms_start if rms_start > 0 else 0.0
    Phi_star = float(frozen_load_energy(twin, x_star, load).sum())
    Phi_Y = float(frozen_load_energy(twin, Y, load).sum())
    Phi_32 = float(frozen_load_energy(twin, x32, load).sum())
    denom = Phi_Y - Phi_star
    r_floor = abs(Phi_32 - Phi_star) / abs(denom) if abs(denom) > 0 else 0.0
    return rho_floor, r_floor


def count_inverted(twin, x: Tensor) -> int:
    """Gauss points with `J <= 0` at `x`."""
    if twin.C == 0:
        return 0
    return int((_gauss_J(twin, x) <= 0).sum())


def _pair_keys(pairs: Pairs, base: int) -> Tensor:
    """One int64 key per valid row from (sample, kind, partner_body, partner_face)."""
    valid = pairs.valid
    key = ((pairs.sample * 3 + pairs.kind) * base + (pairs.partner_body + 3)) * base + (pairs.partner_face + 2)
    return key[valid]


def redetect_fraction(twin, batch) -> float:
    """Share of the stored pairs found again by a fresh `contact.detect` on the restored `X`, `V` (float32 batch);
    1 without stored pairs."""
    if not _has_pairs(twin) or int(twin.pairs.valid.sum()) == 0:
        return 1.0
    fresh = contact.detect(batch, batch.X, batch.V)
    base = int(max(twin.S, int(twin.scene.faces.shape[0]), batch.O)) + 4
    stored = _pair_keys(twin.pairs, base)
    found = _pair_keys(fresh, base).to(stored.device) if fresh.count > 0 else stored.new_zeros(0)
    return float(torch.isin(stored, found).to(torch.float64).mean())


@dataclass
class _Solve:
    """One run of the load rounds around stage A and stage B from one start."""

    x: Tensor
    load: Tensor
    rounds: int
    status: str
    """The certificate status: the final stage B status when the load rounds converged, else "reference_b"."""
    info: dict
    stage_a_iterations: int
    preconditioner: str
    fallbacks: list[str]
    log: list[str]
    stage_b_status: str = ""
    """The status of the last stage B run, kept apart from `status` (a reference-B state may have stalled)."""
    preconditioner_builds: int = 0


def _solve_from(twin, x0: Tensor, settings: ReferenceSettings, *, residual_start: float) -> _Solve:
    """Load rounds around stage A and stage B from `x0`, the preconditioner built after the first stage A and
    rebuilt once for the first non-zero load (`_needs_preconditioner`)."""
    state: dict = {"stage_a": 0, "stage_b": 0, "info": {}, "log": [], "run_a": True, "builds": 0}

    def solve(twin, x, load, tolerance=None):
        t0 = time.perf_counter()
        round_settings = _with_tolerance(settings, tolerance)
        line = ""
        if state["run_a"]:  # the first solve of the start, or after a stage B that did not converge
            x, info_a = stage_a_lbfgs(twin, x, load, round_settings, residual_start=residual_start)
            state["stage_a"] += info_a["iterations"]
            line = f"stage A {info_a['iterations']} its residual {info_a['residual']:.3g}; "
        if _needs_preconditioner(state, load):
            if "pre" in state:
                state["pre"].release()
            state["pre"], state["fallbacks"] = build_preconditioner(twin, x, load, settings)
            state["builds"] += 1
            state["log"].append(
                f"preconditioner {state['pre'].name}, fallbacks {state['fallbacks']} (build {state['builds']})"
            )
        x, info_b = stage_b_active_set_newton(
            twin, x, load, round_settings, state["pre"], residual_start=residual_start
        )
        state["info"] = info_b
        state["stage_b"] += info_b["iterations"]
        state["run_a"] = info_b["status"] != "converged"
        state["log"].append(
            line + f"stage B {info_b['status']} in {info_b['iterations']} its, |A| {info_b['active_set_size']}, "
            f"projected residual {info_b['residual_projected']:.3g} (tolerance "
            f"{round_settings.residual_tolerance:.1g}, {time.perf_counter() - t0:.1f} s)"
        )
        return x

    try:
        x, load, rounds, status = lagged_load_rounds(twin, x0, settings, solve=solve, residual_start=residual_start)
    finally:
        if "pre" in state:
            state["pre"].release()
    info = dict(state["info"])
    info["iterations"] = state["stage_b"]
    stage_b_status = str(info.get("status", "stalled"))
    if status == "converged":
        status = stage_b_status
    state["log"].append(f"load rounds {rounds}, status {status} (last stage B {stage_b_status})")
    pre_name = state["pre"].name if "pre" in state else ""
    return _Solve(
        x,
        load,
        rounds,
        status,
        info,
        state["stage_a"],
        pre_name,
        list(state.get("fallbacks", [])),
        state["log"],
        stage_b_status=stage_b_status,
        preconditioner_builds=state["builds"],
    )


def _perturbation(twin, settings: ReferenceSettings, seed: int) -> Tensor:
    """A seeded Gaussian field [N,3] of `two_start_rms_cells` RMS over the free corners, zero on the pinned rows,
    with every free body's mass-weighted mean removed (its centroid stays)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(twin.N, 3, generator=gen, dtype=torch.float64).to(twin.device)
    noise = noise.masked_fill(twin.pinned[:, None], 0.0)
    m = _inertia_diagonal(twin)
    obj = twin.corner_obj
    weighted = torch.zeros(twin.O, 3, dtype=noise.dtype, device=noise.device).index_add_(0, obj, m[:, None] * noise)
    total = torch.zeros(twin.O, dtype=noise.dtype, device=noise.device).index_add_(0, obj, m)
    mean = weighted / total.clamp_min(1e-300)[:, None]
    noise = torch.where(twin.free_objects[obj, None], noise - mean[obj], noise)
    rms = _free_rms(twin, noise)
    return noise * (settings.two_start_rms_cells / rms) if rms > 0 else noise


def two_start_check(
    twin, batch, solution: ReferenceSolution, settings: ReferenceSettings, *, seed: int
) -> TwoStartCheck:
    """Second solve from `Y` plus a seeded perturbation of `two_start_rms_cells` RMS (free corners; a free body's
    perturbation keeps its centroid). Equal when both converged, the wall-active sets match and the solutions agree
    within `max(two_start_agreement_abs, two_start_agreement_rel x RMS|Y - x*|)` cells."""
    x0 = twin.Y + _perturbation(twin, settings, seed)
    second = _solve_from(twin, x0, settings, residual_start=solution.residual_start)
    active_b = wall_active_set(twin, second.x, settings)
    same = bool(torch.equal(solution.wall_active.to(active_b.device), active_b))
    both = solution.certificate.status == "converged" and second.status == "converged"
    distance = _free_rms(twin, second.x - solution.x_star)
    tolerance = max(settings.two_start_agreement_abs, settings.two_start_agreement_rel * solution.rms_Y_star)
    return TwoStartCheck(
        checked=True,
        agree=bool(both and same and distance <= tolerance),
        same_active_set=same,
        both_converged=both,
        distance_cells=distance,
        tolerance_cells=tolerance,
        second_status=second.status,
    )


def certificate(
    twin,
    solution_info: dict,
    *,
    load_rounds: int,
    status: str,
    Phi_star: float,
    inverted_Y: int,
    inverted_star: int,
    wall_active_count: int,
    two_start: TwoStartCheck,
    preconditioner: str,
    fallbacks: list[str],
    seconds: float,
) -> ReferenceCertificate:
    """Assemble the `ReferenceCertificate` from stage B's `info` (`energy_increased`, `energy_increase_rel`,
    `active_set_consistent`, `stage_b_status`, `preconditioner_builds` included), the load rounds and the counts."""
    return ReferenceCertificate(
        status=status,
        residual_projected=float(solution_info.get("residual_projected", float("nan"))),
        residual_raw=float(solution_info.get("residual_raw", float("nan"))),
        residual_start=float(solution_info.get("residual_start", float("nan"))),
        active_set_size=int(solution_info.get("active_set_size", 0)),
        wall_active_count=int(wall_active_count),
        load_rounds=int(load_rounds),
        Phi_star=float(Phi_star),
        inverted_Y=int(inverted_Y),
        inverted_star=int(inverted_star),
        redetect_fraction=solution_info.get("redetect_fraction"),
        two_start=two_start,
        stage_a_iterations=int(solution_info.get("stage_a_iterations", 0)),
        stage_b_iterations=int(solution_info.get("iterations", 0)),
        preconditioner=preconditioner,
        preconditioner_fallbacks=list(fallbacks),
        seconds=float(seconds),
        energy_increased=bool(solution_info.get("energy_increased", False)),
        energy_increase_rel=float(solution_info.get("energy_increase_rel", 0.0)),
        active_set_consistent=bool(solution_info.get("active_set_consistent", True)),
        stage_b_status=str(solution_info.get("stage_b_status", status)),
        preconditioner_builds=int(solution_info.get("preconditioner_builds", 1 if preconditioner else 0)),
    )


def solve_reference(
    batch,
    settings: ReferenceSettings | None = None,
    *,
    two_start: bool = False,
    two_start_seed: int = 0,
    device=None,
) -> ReferenceSolution:
    """The whole reference for one restored float32 batch (after `states.restore_state`): build and check the
    twin, load rounds around stage A and stage B with the preconditioner built once after stage A, the floors, the
    inverted counts, the re-detection fraction, the optional two-start check and the certificate. The twin is
    released before the return."""
    settings = settings or ReferenceSettings()
    t0 = time.perf_counter()
    twin = build_twin(batch, device)
    try:
        log = [f"twin check: Phi64 within {check_twin(twin, batch, settings):.3g} relative of the stored energy"]
        Y = twin.Y
        load0 = contact_load(twin, Y)
        _, g0 = frozen_load_energy_and_grad(twin, Y, load0)
        residual_start = _free_norm(twin, g0)
        first = _solve_from(twin, Y, settings, residual_start=residual_start)
        log += first.log
        x_star, load = first.x, first.load
        Phi_star = float(frozen_load_energy(twin, x_star, load).sum())
        Phi_Y = float(frozen_load_energy(twin, Y, load).sum())
        rho_floor, r_floor = floors(twin, Y, x_star, load)
        if not Phi_Y - Phi_star > 0.0:
            log.append(
                f"warning: Phi(Y) - Phi* = {Phi_Y - Phi_star:.3g} is not positive under the frozen load; the "
                "energy fraction has no positive base (the skip rule drops this state)"
            )
        wall_active = wall_active_set(twin, x_star, settings)
        info = dict(first.info)
        info["stage_a_iterations"] = first.stage_a_iterations
        info["redetect_fraction"] = redetect_fraction(twin, batch)
        info["stage_b_status"] = first.stage_b_status
        info["preconditioner_builds"] = first.preconditioner_builds
        cert = certificate(
            twin,
            info,
            load_rounds=first.rounds,
            status=first.status,
            Phi_star=Phi_star,
            inverted_Y=count_inverted(twin, Y),
            inverted_star=count_inverted(twin, x_star),
            wall_active_count=int(wall_active.sum()),
            two_start=TwoStartCheck(),
            preconditioner=first.preconditioner,
            fallbacks=first.fallbacks,
            seconds=0.0,
        )
        solution = ReferenceSolution(
            x_star=x_star,
            load=load,
            Phi_star=Phi_star,
            Phi_Y=Phi_Y,
            residual_start=residual_start,
            rho_floor=rho_floor,
            r_floor=r_floor,
            rms_Y_star=_free_rms(twin, Y - x_star),
            wall_active=wall_active,
            certificate=cert,
            log=log,
        )
        if two_start:
            check = two_start_check(twin, batch, solution, settings, seed=two_start_seed)
            cert.two_start = check
            log.append(
                f"two-start: agree {check.agree}, same active set {check.same_active_set}, distance "
                f"{check.distance_cells:.3g} cells (tolerance {check.tolerance_cells:.3g}), second {check.second_status}"
            )
        solution.seconds = cert.seconds = time.perf_counter() - t0
        return solution
    finally:
        release_twin(twin)


def recheck_reference(twin, x_star: Tensor, load: Tensor, settings: ReferenceSettings) -> tuple[float, float]:
    """`(Phi(x*), projected residual)` recomputed on the twin: the drift guard compares them with the certificate."""
    E, g = frozen_load_energy_and_grad(twin, x_star, load)
    active = wall_active_set(twin, x_star, settings)
    return float(E.sum()), _free_norm(twin, project_tangent(twin, x_star, g, active))


__all__ = [
    "PRECONDITIONERS",
    "Preconditioner",
    "ReferenceSolution",
    "block_hessian_cudss",
    "build_preconditioner",
    "build_twin",
    "certificate",
    "check_twin",
    "contact_load",
    "count_inverted",
    "floors",
    "frozen_load_energy",
    "frozen_load_energy_and_grad",
    "fusion_ks_preconditioner",
    "hessian_vector_product",
    "jacobi_preconditioner",
    "kron_preconditioner",
    "lagged_load_rounds",
    "pair_depth_and_rate",
    "pcg",
    "project_tangent",
    "recheck_reference",
    "redetect_fraction",
    "release_twin",
    "solve_reference",
    "stage_a_lbfgs",
    "stage_b_active_set_newton",
    "two_start_check",
    "wall_active_set",
    "wall_guard_step",
    "wall_rate",
]
