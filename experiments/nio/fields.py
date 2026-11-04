# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Multiscale lattice fields on the corners of hex bodies: today's ``Augmenter`` (``experiments/lido/augment.py``)
on the chapter 1 tables, for the initial deformation and velocity fields of the scene source (chapter 4, 4.5) and
the candidate perturbation of the Trainer (chapter 3, 3.4).

A field on the corners of a body is the sum over the octaves of wavelength w = 2, 4, 8, ... cells, up to the body's
longest side, of w times the trilinear interpolation of unit normal noise on a coarse lattice of node spacing w
(``augment.py:46-96``); it is then rescaled to a requested RMS over the corners (``augment.py:98-102``). Two entry
points reproduce today's draws for the same generator state: :func:`multiscale_field` for one body with its own
generator (the draw order of ``Augmenter.initial_states``: one normal tensor per octave, increasing wavelength), and
:func:`batched_multiscale_field` for every body of a model from one generator, one normal tensor per octave over the
padded lattices of all bodies (the draw order of ``Augmenter.candidate_noise_all``, ``augment.py:181-198``). Nothing
here loops over bodies: the batched tables are built with gathers over the flat corner rows.
"""

from __future__ import annotations

import torch

Tensor = torch.Tensor

_OFFSETS = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]  # the 8 nodes of a coarse cell, z fastest


def wavelengths(shape) -> list[int]:
    """2, 4, 8, ... cells up to the longest side of the lattice ``shape`` (``augment.py:46-52``)."""
    longest = int(max(int(v) for v in shape))
    out, w = [], 2
    while w <= longest:
        out.append(w)
        w *= 2
    return out


def _offsets(device) -> Tensor:
    return torch.tensor(_OFFSETS, dtype=torch.int64, device=device)


def trilinear_table(lattice: Tensor, shape, w: int, device) -> tuple[Tensor, Tensor, tuple]:
    """(idx [P, 8] flat node ids, wts [P, 8] trilinear weights, node lattice shape) of the corners ``lattice``
    [P, 3] (integer lattice coordinates) for wavelength ``w`` (``augment.py:54-73``)."""
    node_shape = tuple(int(n) // w + 2 for n in shape)
    idx, wts = _table(lattice, node_shape, w, device)
    return idx, wts, node_shape


def _table(lattice: Tensor, node_shape, w: int, device) -> tuple[Tensor, Tensor]:
    """The table of :func:`trilinear_table` for a given node lattice shape."""
    u = lattice.to(device=device, dtype=torch.float32) / w
    i0 = u.floor()
    f = u - i0
    i0 = i0.to(torch.int64)
    offs = _offsets(device)
    node = i0[:, None, :] + offs[None, :, :]  # [P, 8, 3]
    idx = (node[..., 0] * node_shape[1] + node[..., 1]) * node_shape[2] + node[..., 2]
    frac_hi = offs.to(f.dtype)[None]  # [1, 8, 3]
    wts = (frac_hi * f[:, None, :] + (1 - frac_hi) * (1 - f[:, None, :])).prod(-1)  # [P, 8]
    return idx, wts


def multiscale_field(lattice: Tensor, shape, generator: torch.Generator, device) -> Tensor:
    """The unnormalised field [P, 3] float32 of one body: the octaves of ``wavelengths(shape)`` in increasing order,
    one normal tensor each from ``generator`` (``Augmenter._raw`` for one generator, ``augment.py:75-89``)."""
    lattice = torch.as_tensor(lattice, device=device)
    out = torch.zeros(lattice.shape[0], 3, device=device)
    for w in wavelengths(shape):
        idx, wts, node_shape = trilinear_table(lattice, shape, w, device)
        noise = torch.randn(*node_shape, 3, generator=generator, device=device)
        vals = noise.reshape(-1, 3)[idx]  # [P, 8, 3]
        out += w * (vals * wts[:, :, None]).sum(1)
    return out


def rescale(field: Tensor, rms: float) -> Tensor:
    """``field`` [P, 3] scaled to the RMS ``rms`` of the corner vector norms (``augment.py:98-102``). A zero field (a
    body without an octave, ``wavelengths`` empty) stays zero; today's ``rms / 1e-300`` overflows float32 to NaN."""
    cur = field.double().pow(2).sum(-1).mean().sqrt()
    scale = torch.where(cur > 0, float(rms) / cur.clamp_min(1e-300), torch.zeros_like(cur))
    return field * scale.to(field.dtype)


def batched_tables(lattice: Tensor, body: Tensor, shapes: Tensor, device) -> list[tuple[int, Tensor, Tensor, tuple]]:
    """Per wavelength up to the longest side of any body: (w, idx [N, 8], wts [N, 8], node lattice shape
    (B, Mx, My, Mz)) over the flat corner rows, M_a = max_b shapes[b, a] // w + 2, every body on the sub-block of its
    own lattice; a body shorter than w gets weight 0 (``Augmenter._batch_tables``, ``augment.py:146-179``). Built
    once per model and reused by :func:`batched_multiscale_field`."""
    lattice = torch.as_tensor(lattice, device=device)
    body = torch.as_tensor(body, device=device, dtype=torch.int64)
    shapes = torch.as_tensor(shapes, device=device, dtype=torch.int64)
    body_count = int(shapes.shape[0])
    longest = int(shapes.max()) if body_count else 0
    tables = []
    w = 2
    while w <= longest:
        node_shape = tuple(int(v) // w + 2 for v in shapes.max(dim=0).values.tolist())
        block = node_shape[0] * node_shape[1] * node_shape[2]
        idx, wts = _table(lattice, node_shape, w, device)  # node ids inside one padded block
        has_octave = (shapes.max(dim=1).values >= w)[body]  # [N]
        idx = torch.where(has_octave[:, None], idx + body[:, None] * block, body[:, None] * block)
        wts = torch.where(has_octave[:, None], wts, torch.zeros_like(wts))
        tables.append((w, idx, wts, (body_count, *node_shape)))
        w *= 2
    return tables


def batched_multiscale_field(
    lattice: Tensor, body: Tensor, shapes: Tensor, generator: torch.Generator, device, tables=None
) -> Tensor:
    """The unnormalised fields [N, 3] float32 of every body from one generator: per wavelength one normal tensor
    over the padded lattices of all bodies, increasing wavelength (``Augmenter.candidate_noise_all``,
    ``augment.py:181-198``). ``tables`` are the cached :func:`batched_tables` of the same rows."""
    if tables is None:
        tables = batched_tables(lattice, body, shapes, device)
    out = torch.zeros(int(torch.as_tensor(lattice).shape[0]), 3, device=device)
    for w, idx, wts, node_shape in tables:
        noise = torch.randn(*node_shape, 3, generator=generator, device=device).reshape(-1, 3)
        out += w * (noise[idx] * wts[:, :, None]).sum(1)
    return out


def rescale_per_body(field: Tensor, body: Tensor, rms: Tensor, body_count: int) -> Tensor:
    """``field`` [N, 3] scaled per body to the RMS ``rms`` [B] of its corner vector norms, by segment sums
    (``augment.py:193-197``)."""
    body = torch.as_tensor(body, device=field.device, dtype=torch.int64)
    sq = torch.zeros(body_count, dtype=torch.float64, device=field.device).index_add_(
        0, body, field.double().pow(2).sum(-1)
    )
    counts = torch.bincount(body, minlength=body_count).double()
    cur = (sq / counts.clamp_min(1.0)).sqrt()
    target = torch.as_tensor(rms, device=field.device).double()
    scale = torch.where(cur > 0, target / cur.clamp_min(1e-300), torch.zeros_like(cur))  # a zero field stays zero
    return field * scale.to(field.dtype)[body, None]
