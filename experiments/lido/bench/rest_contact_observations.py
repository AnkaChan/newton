# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Read native NIO contact evidence at a committed physical state.

This adapter makes no support-validity decisions. Those need the reviewed
scorer policy. It keeps solver pairs, physical anchors, history, and mesh caches
separate from measurement. Use after the eighth commit, before ``advance``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from .. import contact
from .. import hex as hx


@dataclass(frozen=True)
class NioRestObservation:
    """Native positions and raw directed contact rows in SI units."""

    positions_m: dict[str, np.ndarray]
    """All bodies, including held supports, in fixed local vertex order [m]."""
    contacts: dict[str, np.ndarray]
    """Fresh directed rows; no reciprocal-row selection or tolerance applied."""
    contact_data_complete: bool
    """False if nonfinite positions or detection overflow prevent measurement."""
    invalid_reasons: tuple[str, ...]
    """Committed state faults. Query-attempt faults must also come from the driver."""


class NioRestObserver:
    """Keep a separate detector cache for one fixed scene topology."""

    def __init__(self, batch):
        self._batch = batch
        self._meshes = None
        self._static_mesh = None
        self._offsets = tuple(int(value) for value in batch.corner_off.cpu())
        self._h = tuple(float(material["h"]) for material in batch.material.si)
        if len(set(self._h)) != 1:
            raise ValueError("rest-contact observations require one scene length unit")
        self.masses_kg = {}
        for body in range(batch.O):
            begin, end = self._offsets[body : body + 2]
            rho = float(batch.material.si[body]["rho"])
            self.masses_kg[str(body)] = (
                batch.mass[begin:end].detach().double().cpu().numpy().copy() * rho * self._h[body] ** 3
            )

    @torch.no_grad()
    def observe(self, batch) -> NioRestObservation:
        """Measure ``batch.x`` without changing its physical or query state."""
        if batch is not self._batch or tuple(int(value) for value in batch.corner_off.cpu()) != self._offsets:
            raise ValueError("observer cannot change scene topology or body cohort")
        x = batch.x.detach()
        positions = {
            str(body): x[begin:end].double().cpu().numpy().copy() * self._h[body]
            for body, (begin, end) in enumerate(zip(self._offsets[:-1], self._offsets[1:], strict=True))
        }
        if not bool(torch.isfinite(x).all()):
            return NioRestObservation(positions, {}, False, ("nonfinite_state",))
        invalid = []
        # Float64 determinants inspect the final candidate, including every Gauss point.
        xf = x.double()
        hc = hx.HexConstants.get(x.device, torch.float64)
        gauss = torch.linalg.det(hx.gauss_deformation(xf[batch.cells], hc))
        center = torch.linalg.det(hx.center_deformation(hx.modes(xf[batch.cells], hc)))
        if not bool(torch.isfinite(gauss).all() & torch.isfinite(center).all()):
            invalid.append("nonfinite_deformation")
        if bool((gauss <= 0).any() | (center <= 0).any()):
            invalid.append("inverted_cells")
        view = copy.copy(batch)
        view.meshes, view.static_mesh = self._meshes, self._static_mesh
        view.pairs = contact.detect(view, x, x - batch.X, capacity=False)
        self._meshes, self._static_mesh = view.meshes, view.static_mesh
        pairs = view.pairs
        # A new pair list must retain the physical step's start anchor.
        pairs.anchor = contact.sample_positions(batch, batch.X)[pairs.sample].clone()
        xs, partner, normals, gap, radius, delta = contact._geometry(view, xf, pairs)
        h = self._h[0]
        ke = batch.material.ke[pairs.obj].double()
        mu_norm = batch.material.mu_norm[pairs.obj].double()
        load = ke * torch.relu(radius - gap) * mu_norm * h**2
        owner_corners = xf[batch.sample_corners[pairs.sample]]
        owner_area = (
            torch.linalg.cross(
                owner_corners[:, 2] - owner_corners[:, 0], owner_corners[:, 3] - owner_corners[:, 1]
            ).norm(dim=-1)
            * 0.5
            * h**2
        )
        body_pairs = pairs.partner_body >= 0
        partner_corners = xf[batch.sample_corners[pairs.partner_face.clamp_min(0)]]
        partner_area = (
            torch.linalg.cross(
                partner_corners[:, 2] - partner_corners[:, 0], partner_corners[:, 3] - partner_corners[:, 1]
            ).norm(dim=-1)
            * 0.5
            * h**2
        )
        fields = {
            "owner": pairs.obj,
            "partner_body": pairs.partner_body,
            "kind": pairs.kind,
            "sample": pairs.sample,
            "partner_face": pairs.partner_face,
            "valid": pairs.valid,
            "sample_m": xs * h,
            "partner_m": partner * h,
            "normal": normals,
            "gap_m": gap * h,
            "radius_m": radius * h,
            "elastic_load_n": load,
            "slip_displacement_m": delta * h,
            "owner_face_area_m2": owner_area,
            "partner_face_area_m2": torch.where(body_pairs, partner_area, torch.full_like(partner_area, float("inf"))),
        }
        arrays = {name: value.detach().cpu().numpy().copy() for name, value in fields.items()}
        complete = contact.overflow_count(pairs) == 0
        return NioRestObservation(positions, arrays, complete, tuple(invalid))
