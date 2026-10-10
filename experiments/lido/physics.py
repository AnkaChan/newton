# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Incremental potential in normalised units (design spec 4.3): stable Neo-Hookean with Newton's parameter
mapping at 8 Gauss points, VBD metric damping against the step-start shape, inertia against Y, contact.

Units (section 11, common normaliser per scene): object o's energy is in mu_norm[o] h^3. The elastic density is
mu_scale psi(lam) with psi at mu = 1 and lam the body's own lambda / mu, the damping mu_scale eta, the corner masses
mu_scale rho m_i; mu_scale = mu_o / mu_norm is 1 in body mode (each body its own unit) and mu_o / mu_ref in a v5
scene (one unit for all bodies, so pair reactions and centroid updates between bodies of different stiffness are
consistent). The contact constants ke, kd are stored in the common unit already."""

from __future__ import annotations

import torch

from . import contact as _contact
from . import hex as hx
from .contact import contact_energy
from .energy_kernel import elastic_damping_warp, energy_and_grad_warp, energy_and_grad_warp_deterministic
from .units import unit_rho

Tensor = torch.Tensor

USE_WARP = True  # float32 CUDA elastic + damping energy through the Warp kernel; the torch path stays the reference
# 2026-10-07: with DETERMINISTIC the object sums run as float64 cumulative sums (`seg_sum_sorted`) and the inference
# pass gathers the corner gradient in a fixed order (`energy_kernel.energy_and_grad_warp_deterministic`) instead of
# atomic adds, which makes these terms bitwise reproducible between runs at about 0.1 ms per query on the beam.
# Off by default: the sparse direct solve (cuDSS) and the contact scatter are not reproducible either, so the flag
# alone does not make a rollout reproducible; it is the tool for the reproducibility work and for debugging.
DETERMINISTIC = False


def seg_sum(values: Tensor, seg: Tensor, count: int) -> Tensor:
    """Sum of `values` [n] or [n,k] per segment id `seg` [n] -> [count] or [count,k]; `index_add_` accumulates with
    atomics on CUDA, so the rounding differs between calls (`seg_sum_sorted` for grouped segments)."""
    return torch.zeros((count, *values.shape[1:]), dtype=values.dtype, device=values.device).index_add_(0, seg, values)


def seg_sum_sorted(values: Tensor, offsets: Tensor) -> Tensor:
    """Sum of `values` [n] or [n,k] over the contiguous segments `offsets` [S+1] (corners and cells are grouped by
    object: `Batch.corner_off`, `Batch.cell_off`) as differences of a float64 cumulative sum. No atomics, so bitwise
    reproducible; CUDA-graph safe; the error is about 1e-7 of each segment's own sum (float64 partial sums)."""
    v = values.to(torch.float64)
    if v.dim() == 1:
        cs = torch.cumsum(v, 0)
        cs = torch.cat([cs.new_zeros(1), cs])
        return (cs[offsets[1:]] - cs[offsets[:-1]]).to(values.dtype)
    # the scan runs along the contiguous axis: a [n,3] scan along dim 0 is 50x slower (3.5 ms at n = 32000)
    vt = v.reshape(v.shape[0], -1).T.contiguous()  # [k, n]
    cs = torch.cumsum(vt, 1)
    cs = torch.cat([cs.new_zeros(cs.shape[0], 1), cs], 1)
    out = (cs[:, offsets[1:]] - cs[:, offsets[:-1]]).T  # [S, k]
    return out.reshape(-1, *values.shape[1:]).to(values.dtype)


def _seg(values: Tensor, seg: Tensor, offsets: Tensor | None, count: int) -> Tensor:
    """`seg_sum_sorted` when deterministic and the batch has the group offsets, else `seg_sum`."""
    if DETERMINISTIC and offsets is not None:
        return seg_sum_sorted(values, offsets)
    return seg_sum(values, seg, count)


INVERSION_LAMBDA_FACTOR = 10.0  # TrainConfig.inversion_lambda_factor; the trainer sets it from its config


def effective_lambda(lam: Tensor, J: Tensor) -> Tensor:
    """lambda / mu at a quadrature point: the body's own ratio, or INVERSION_LAMBDA_FACTOR x max(1, lam) where the
    point is inverted (J <= 0). Anka, 2026-10-02: the stable Neo-Hookean energy is finite at J = 0, and with
    lambda below mu a body under a stiff contact loses less energy by shrinking its surface cells than by pushing
    back, so piles shrank and inverted; an inverted point gets lambda = max(10 mu, 10 lambda_0), which drives it back
    out (the materials are also drawn with lambda >= mu, `poissons_ratio_range`). 0 disables the stiffening."""
    if INVERSION_LAMBDA_FACTOR <= 0.0:
        return lam
    return torch.where(J <= 0.0, INVERSION_LAMBDA_FACTOR * torch.clamp(lam, min=1.0), lam)


def stable_neo_hookean(F: Tensor, lam: Tensor) -> Tensor:
    """Energy density with mu = 1 and lambda_NH = lam + 1 (Newton mapping); zero at F = I. F [...,3,3], lam broadcast;
    lam is stiffened at inverted points (`effective_lambda`)."""
    I_C = (F * F).sum((-1, -2))
    J = torch.linalg.det(F)
    lam_nh = effective_lambda(lam, J) + 1.0
    return 0.5 * (I_C - 3.0) + 0.5 * lam_nh * (J - 1.0) ** 2 - (J - 1.0)


def neo_hookean_stress(F: Tensor, lam: Tensor) -> Tensor:
    """Newton's stress mu F + (lambda_NH (J - 1) - mu) cof(F) with mu = 1 (test reference), lam stiffened at
    inverted points as in the energy."""
    J = torch.linalg.det(F)
    cof = J[..., None, None] * torch.linalg.inv(F).transpose(-1, -2)
    lam_nh = effective_lambda(lam, J) + 1.0
    return F + (lam_nh * (J - 1.0) - 1.0)[..., None, None] * cof


def modes_and_center(x: Tensor, batch) -> tuple[Tensor, Tensor]:
    m = hx.modes(x[batch.cells], batch.hc)
    return m, hx.center_deformation(m)


def elastic_damping(batch, x: Tensor) -> tuple[Tensor, Tensor]:
    """Per-cell elastic and damping energies [C] at the corners x (in the object's unit: times mu_scale)."""
    F = hx.gauss_deformation(x.index_select(0, batch.cells.reshape(-1)).view(-1, 8, 3), batch.hc)  # [C,8,3,3]
    m = batch.material
    lam = m.lam[batch.cell_obj]
    scale = m.mu_scale.to(x.dtype)[batch.cell_obj]
    w = batch.hc.weights
    E_el = scale * (w * stable_neo_hookean(F, lam[:, None])).sum(-1)
    C_now = hx.mat3_tn(F, F)
    eta = m.eta[batch.cell_obj]
    E_damp = scale * (0.5 * eta * (w * ((C_now - batch.C_prev) ** 2).sum((-1, -2))).sum(-1))
    return E_el, E_damp


def inertia(batch, x: Tensor) -> Tensor:
    """Per-corner inertia [N]; pinned rows contribute nothing."""
    rho = unit_rho(batch.material)[batch.corner_obj]
    e = 0.5 * rho * batch.mass * ((x - batch.Y) ** 2).sum(-1)
    return e.masked_fill(batch.pinned, 0.0)


def elastic_damping_total(batch, x: Tensor) -> Tensor:
    """Per-cell elastic + damping energy [C]: the Warp kernel on float32 CUDA, the torch path otherwise."""
    if USE_WARP and x.is_cuda and x.dtype == torch.float32:
        return elastic_damping_warp(batch, x)
    E_el, E_damp = elastic_damping(batch, x)
    return E_el + E_damp


def energy(batch, x: Tensor) -> Tensor:
    """Incremental potential per object [O] in mu h^3 units."""
    E = _seg(elastic_damping_total(batch, x), batch.cell_obj, batch.cell_off, batch.O) + _seg(
        inertia(batch, x), batch.corner_obj, batch.corner_off, batch.O
    )
    return E + contact_energy(batch, x)


def fused_pass_applies(batch, x: Tensor) -> bool:
    """The analytic Warp pass covers detached float32 CUDA candidates and both contact layouts."""
    pairs = batch.pairs
    return (
        USE_WARP
        and x.is_cuda
        and x.dtype == torch.float32
        and not x.requires_grad
        and (pairs is None or pairs.count == 0 or _contact.USE_WARP)
    )


def energy_and_grad(batch, x: Tensor) -> tuple[Tensor, Tensor]:
    """E [O] (with graph if x has one) and the detached position gradient [N,3] with pinned rows zeroed."""
    if not x.requires_grad:
        if fused_pass_applies(batch, x):
            if DETERMINISTIC:
                return energy_and_grad_warp_deterministic(batch, x)
            return energy_and_grad_warp(batch, x)
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            E = energy(batch, x)
            (gX,) = torch.autograd.grad(E.sum(), x)
        return E.detach(), gX.masked_fill(batch.pinned[:, None], 0.0)
    E = energy(batch, x)
    if fused_pass_applies(batch, x.detach()):
        # Keep the loss graph. Compute input forces analytically, without a reverse autograd traversal.
        analytic = energy_and_grad_warp_deterministic if DETERMINISTIC else energy_and_grad_warp
        _, gX = analytic(batch, x.detach())
        return E, gX
    (gX,) = torch.autograd.grad(E.sum(), x, retain_graph=True)
    return E, gX.detach().masked_fill(batch.pinned[:, None], 0.0)


def residual(gX: Tensor, batch) -> Tensor:
    """Free-corner gradient norm per object [O] (normalised force units)."""
    return _seg((gX * gX).sum(-1).masked_fill_(batch.pinned, 0.0), batch.corner_obj, batch.corner_off, batch.O).sqrt()


def corner_mass(batch) -> Tensor:
    """Normalised corner masses m_i = rho_obj mass_i [N] (derivation section 1; `mass` is lumped in h^3 units; rho
    in the object's unit of energy, `units.unit_rho`)."""
    return unit_rho(batch.material)[batch.corner_obj] * batch.mass


def total_mass(batch) -> Tensor:
    """M_tot = sum_i m_i per object [O]."""
    return _seg(corner_mass(batch), batch.corner_obj, batch.corner_off, batch.O)


def centroid(batch, x: Tensor) -> Tensor:
    """Mass-weighted centroid c(x) = sum_i m_i x_i / M_tot per object [O,3] (eq. 1.10); the same linear map applied
    to velocities gives the centroid velocity. The sums run in float64: in float32 a body 60 cells from the world
    origin lost ~1e-4 cells per reduction (2 % of a step's gravity increment), which the free-body centroid update
    turned into a random walk of the velocity (the v5 momentum drift check); the result is in x's dtype."""
    m = corner_mass(batch).to(torch.float64)
    num = _seg(m[:, None] * x.to(torch.float64), batch.corner_obj, batch.corner_off, batch.O)
    return (num / _seg(m, batch.corner_obj, batch.corner_off, batch.O)[:, None]).to(x.dtype)


def inverted_cells(F_center: Tensor, batch) -> Tensor:
    return _seg((torch.linalg.det(F_center) <= 0).to(F_center.dtype), batch.cell_obj, batch.cell_off, batch.O)


# ------------------------------------------------------------------------------------------- lattice edge ratio
# the 12 edges of the unit hex as local corner pairs: corner k = 4 i + 2 j + l, so the x edge is (k, k + 4), the y
# edge (k, k + 2) and the z edge (k, k + 1)
HEX_EDGES = torch.tensor(
    [(k, k + 4) for k in (0, 1, 2, 3)] + [(k, k + 2) for k in (0, 1, 4, 5)] + [(k, k + 1) for k in (0, 2, 4, 6)],
    dtype=torch.int64,
)  # [12,2]
EDGE_RATIO_QUANTILE = 0.99


def lattice_edges(batch) -> Tensor:
    """The unique lattice edges of the batch's hex cells as global corner pairs [2,L] (lower id first, sorted):
    the 12 axis edges of every cell (`HEX_EDGES`) with the shared ones counted once. Cached on the batch
    (`Batch.lattice_edges`, reset by `relayout`). One host sync when built (`torch.unique`)."""
    if batch.lattice_edges is None:
        pairs = batch.cells[:, HEX_EDGES.to(batch.cells.device)]  # [C,12,2]
        lo, hi = pairs.min(-1).values.reshape(-1), pairs.max(-1).values.reshape(-1)
        key = torch.unique(lo * int(batch.N) + hi)
        batch.lattice_edges = torch.stack([key // int(batch.N), key % int(batch.N)])
    return batch.lattice_edges


def edge_length_ratio(batch, x: Tensor) -> tuple[Tensor, Tensor]:
    """(ratio [L], body [L]) over the lattice edges at x: the current edge length over the rest length
    (`batch.rest`; 1 cell on the lattice) and the owning body of every edge."""
    a, b = lattice_edges(batch)
    rest = (batch.rest[a] - batch.rest[b]).to(x.dtype).norm(dim=-1)
    now = (x[a] - x[b]).norm(dim=-1)
    return now / rest.clamp_min(1e-12), batch.corner_obj[a]


def edge_ratio_stats(batch, x: Tensor, quantile: float = EDGE_RATIO_QUANTILE) -> tuple[Tensor, Tensor]:
    """(P99 [O], max [O]) of the edge-length ratio per body (`edge_length_ratio`). The quantile is the nearest
    rank round(q (n - 1)) of the body's sorted ratios (n edges). Detached; zeros for a body without edges."""
    ratio, body = edge_length_ratio(batch, x.detach())
    O = batch.O
    zeros = torch.zeros(O, dtype=ratio.dtype, device=x.device)
    if ratio.numel() == 0:
        return zeros, zeros.clone()
    counts = torch.bincount(body, minlength=O)
    by_ratio = ratio.argsort()  # ascending, then grouped by body with the order kept (stable)
    order = by_ratio[body[by_ratio].argsort(stable=True)]
    start = counts.cumsum(0) - counts
    rank = ((counts - 1).clamp_min(0).to(ratio.dtype) * quantile).round().to(torch.int64)
    idx = (start + rank).clamp_max(int(ratio.shape[0]) - 1)
    p99 = torch.where(counts > 0, ratio[order][idx], zeros)
    mx = zeros.scatter_reduce(0, body, ratio, "amax", include_self=True)
    return p99, mx


# ------------------------------------------------------------------------------------ learned translation at rest
# `resting_translation_bias`: a free body whose centroid moved less than this many cells in the last physical step
# (|c(X) - c(X_prev)|) counts as resting
REST_SPEED_THRESHOLD = 1e-3
UP_AXIS = 1  # y is up: the horizontal components of a world vector are x and z


def resting_translation_bias(batch, x: Tensor, speed_threshold: float = REST_SPEED_THRESHOLD) -> tuple[Tensor, Tensor]:
    """(horizontal [O], resting [O] bool): the horizontal norm of the learned translation's last shift per body and
    the mask of the resting floor bodies (diagnostic of 2026-10-08).

    `horizontal` is the norm of the x and z components (y is up, `UP_AXIS`) of `batch.last_translation`, the shift
    t = c_t - c(x) in world cells that `Step.learned_centroid_target` kept at the last query; zeros when the batch
    holds no shift (no learned translation, or no query yet). A body is a resting floor body when it is free, owns
    at least one valid plane pair (`Pairs.kind == contact.KIND_PLANE`) and its step-start centroid moved less than
    `speed_threshold` cells in the last step, |c(X) - c(X_prev)| by `centroid`. A learned shift on such a body has
    no physical cause: it makes the body slide. `x` is the candidate the shift belongs to; it sets the dtype and
    the device of the result. Tensor ops only, no host synchronisation."""
    O, dev, dtype = batch.O, x.device, x.dtype
    t = batch.last_translation
    if t is None:
        horizontal = torch.zeros(O, dtype=dtype, device=dev)
    else:
        planar = [a for a in range(3) if a != UP_AXIS]
        horizontal = t.detach()[:, planar].to(dtype).norm(dim=-1)
    on_plane = torch.zeros(O, dtype=torch.bool, device=dev)
    pairs = batch.pairs
    if pairs is not None and pairs.count > 0:
        plane = (pairs.valid & (pairs.kind == _contact.KIND_PLANE)).to(torch.int64)
        on_plane = torch.zeros(O, dtype=torch.int64, device=dev).index_add_(0, pairs.obj, plane) > 0
    speed = (centroid(batch, batch.X) - centroid(batch, batch.X_prev)).norm(dim=-1)
    resting = batch.free_objects & on_plane & (speed < speed_threshold)
    return horizontal, resting


def resting_translation_totals(batch, x: Tensor, speed_threshold: float = REST_SPEED_THRESHOLD) -> Tensor:
    """[3] = (sum, count, max) of `resting_translation_bias`'s horizontal shift over the resting floor bodies, one
    tensor so a caller reads the three numbers with one host transfer (`SceneRunner`). The max is 0 when no body
    rests (the count is then 0 too)."""
    horizontal, resting = resting_translation_bias(batch, x, speed_threshold)
    masked = horizontal.masked_fill(~resting, 0.0)
    return torch.stack([masked.sum(), resting.sum().to(masked.dtype), masked.max()])
