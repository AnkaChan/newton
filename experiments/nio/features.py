# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Rotation-invariant inputs of the volumetric network (design chapter 5, 5.5; ported from
``experiments.lido.features``): the 142 node values per cell and the 24 edge values on the flat CSR edge list. The
contact tokens (23 channels) are chapter 6; here the token tensor is empty. The per-body sums are index_add
reductions (the legacy deterministic cumulative-sum form is not ported)."""

from __future__ import annotations

import torch

from .hex import MODE_COUNT, mat3

Tensor = torch.Tensor
RMS_FLOOR = 1e-12
CLIP = 10.0
NODE_WIDTH = 142
CONTACT_WIDTH = 17
EDGE_WIDTH = 24
TOKEN_WIDTH = 23  # the contact token channels (`contact.TOKEN_DIM`), the width the contact encoder is built for


def seg_rms(v: Tensor, seg: Tensor, cells: Tensor) -> Tensor:
    """Per-body RMS over all components of v [C,7,3] -> [B], floored (`features.py:29-40`); `cells` [B] float is
    the count of cells per body, a constant of the model that the caller keeps (21 values per cell)."""
    sq_cells = (v * v).sum((1, 2))
    sq = torch.zeros(cells.shape[0], dtype=v.dtype, device=v.device).index_add(0, seg, sq_cells)
    return (sq / (21.0 * cells.to(v.dtype)).clamp_min(1.0)).sqrt().clamp_min(RMS_FLOOR)


def to_frame(Rt: Tensor, v: Tensor) -> Tensor:
    """7 world vectors per cell into the frozen frame: Rt [C,3,3], v [C,7,3] -> [C,7,3]."""
    return torch.einsum("cab,cvb->cva", Rt, v)


def pack(v: Tensor) -> Tensor:
    """[C,7,3] -> 21 values in the old layout: [3,7] row-major, value index 7 i + m (component i, mode m)."""
    return v.transpose(1, 2).reshape(v.shape[0], 21)


def unpack(vals: Tensor) -> Tensor:
    """Inverse of pack: [C,21] -> [C,7,3]."""
    return vals.view(-1, 3, MODE_COUNT).transpose(1, 2)


def node_features(
    R: Tensor,
    m_c: Tensor,
    m_Y: Tensor,
    m_prev: Tensor,
    g_m: Tensor,
    hist_grad: Tensor,
    hist_update: Tensor,
    hist_valid: Tensor,
    flags: Tensor,
    seg: Tensor,
    cells: Tensor,
) -> Tensor:
    """The 142 per-cell values (`features.py:58-92`): six packed 21-blocks in the cell frame (modes, inertial
    residual, step displacement, gradient, previous gradient, previous update), the 14 flags, log of the body's
    gradient RMS, the history flag. `seg` [C] is the body of every cell, `cells` [O] float the cells per body (a
    constant of the model), `hist_valid` [O] bool; the history blocks are multiplied by the flag, so the buffers
    must be zero where the flag is False (NaN x 0)."""
    Rt = R.transpose(1, 2)
    dtype = m_c.dtype
    rms = seg_rms(g_m, seg, cells)
    rms_c = rms[seg][:, None, None]
    hist_ok = hist_valid.to(dtype)[seg][:, None, None]
    rms_u = seg_rms(hist_update, seg, cells)[seg][:, None, None]
    return torch.cat(
        [
            pack(to_frame(Rt, m_c)),
            pack(to_frame(Rt, m_Y - m_c)),
            pack(to_frame(Rt, m_c - m_prev)),
            pack((to_frame(Rt, g_m) / rms_c).clamp(-CLIP, CLIP)),
            pack((to_frame(Rt, hist_grad) / rms_c * hist_ok).clamp(-CLIP, CLIP)),
            pack((to_frame(Rt, hist_update) / rms_u * hist_ok).clamp(-CLIP, CLIP)),
            flags,
            torch.log(rms)[seg][:, None],
            hist_valid.to(dtype)[seg][:, None],
        ],
        -1,
    )


def edge_features(edges: Tensor, edge_rest: Tensor, R: Tensor, F_c: Tensor, center: Tensor) -> Tensor:
    """The 24 per-edge values (`features.py:95-116`): the rest offset, the current centre offset in the receiver's
    frame, R_i^T R_j and R_i^T F_j. The sender block of the legacy "pair" edge module is not built: the A02 edge
    network never read it (`step.py:224`, `features.py:122`)."""
    src, dst = edges
    Rt_dst = R.transpose(1, 2)[dst]
    return torch.cat(
        [
            edge_rest,
            torch.einsum("eab,eb->ea", Rt_dst, center[src] - center[dst]),
            mat3(Rt_dst, R[src]).flatten(1),
            mat3(Rt_dst, F_c[src]).flatten(1),
        ],
        -1,
    )
