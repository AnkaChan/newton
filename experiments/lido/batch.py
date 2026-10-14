# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The flat batch: every object served this update, concatenated and sorted (design spec 4.2, decision "Batch layout").

Slot i (object i) owns fixed row ranges of every persistent buffer. Index tensors are rebuilt only when
an object's grid changes; everything else is written in place by prepare / advance / load / commit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from . import pinning
from .hex import MODE_COUNT, HexConstants
from .structs import ContactScene, Group, Material, Pairs

Tensor = torch.Tensor


def _offsets(counts: list[int], device) -> Tensor:
    out = torch.zeros(len(counts) + 1, dtype=torch.int64, device=device)
    if counts:
        out[1:] = torch.tensor(counts, dtype=torch.int64, device=device).cumsum(0)
    return out


def _empty_pairs(C: int, device) -> Pairs:
    z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=device)  # noqa: E731
    return Pairs(
        token_offsets=z(C + 1, dtype=torch.int64),
        sample=z(0, dtype=torch.int64),
        cell=z(0, dtype=torch.int64),
        obj=z(0, dtype=torch.int64),
        partner_point=z(0, 3),
        partner_normal=z(0, 3),
        kind=z(0, dtype=torch.int64),
        radius=z(0),
        anchor=z(0, 3),
        valid=z(0, dtype=torch.bool),
        partner_body=z(0, dtype=torch.int64),
        partner_face=z(0, dtype=torch.int64),
    )


def empty_scene(O: int, device) -> ContactScene:
    return ContactScene(
        plane_n=torch.zeros(O, 3, device=device),
        plane_d=torch.zeros(O, device=device),
        plane_present=torch.zeros(O, dtype=torch.bool, device=device),
        points=torch.zeros(0, 3, device=device),
        normals=torch.zeros(0, 3, device=device),
        radii=torch.zeros(0, device=device),
        point_offsets=torch.zeros(O + 1, dtype=torch.int64, device=device),
    )


@dataclass
class Batch:
    grids: list
    hc: HexConstants
    device: torch.device
    # layout (rebuilt when a grid changes)
    corner_off: Tensor = None  # [O+1]
    cell_off: Tensor = None  # [O+1]
    edge_off: Tensor = None  # [O+1]
    sample_off: Tensor = None  # [O+1]
    cells: Tensor = None  # [C,8] global corner ids
    edges: Tensor = None  # [2,E] global cell ids, sorted by dst
    edge_offsets: Tensor = None  # [C+1]
    corner_obj: Tensor = None  # [N]
    cell_obj: Tensor = None  # [C]
    pinned: Tensor = None  # [N] bool
    mass: Tensor = None  # [N]
    flags: Tensor = None  # [C,14]
    edge_rest: Tensor = None  # [E,3]
    rest: Tensor = None  # [N,3] rest positions (cell units)
    sample_cell: Tensor = None  # [S] global cell
    sample_face: Tensor = None  # [S]
    sample_corners: Tensor = None  # [S,4] global corner ids
    sample_obj: Tensor = None  # [S]
    ref_corners: Tensor = None  # [O,3] global corner ids
    free_objects: Tensor = None  # [O] bool: objects without pinned corners (free bodies, derivation section 7)
    any_free: bool = False
    groups: list = field(default_factory=list)
    # per object
    material: Material = None
    scene: ContactScene = None
    origin: Tensor = None  # [O,3] SI origin of the object's cell coordinates
    # state
    X: Tensor = None
    V: Tensor = None
    X_prev: Tensor = None
    Y: Tensor = None
    x: Tensor = None  # candidate
    E: Tensor = None  # [O]
    gX: Tensor = None  # [N,3]
    hist_grad: Tensor = None  # [C,7,3]
    hist_update: Tensor = None
    hist_valid: Tensor = None  # [O] bool
    active: Tensor = None  # [O] bool
    picard_constant: Tensor = None  # [O] sum_active ke / M_tot at the last query's candidate (free objects, else 0)
    rejected: Tensor = None  # [O] int64: queries Step.commit rejected (non-finite energy), cumulative over the run
    # step-constant
    m_Y: Tensor = None
    m_prev: Tensor = None
    C_prev: Tensor = None  # [C,8,3,3]
    R_ref: Tensor = None  # [O,3,3]
    c_n: Tensor = None  # [O,3] mass-weighted centroid of X (eq. 1.10)
    cdot_n: Tensor = None  # [O,3] centroid velocity c(V)
    pairs: Pairs = None
    pair_layout: tuple = None  # capacity layout cache of contact.detect(capacity=True), reset by relayout
    # body-body contact (v5, design spec section 11): every body is a partner of every other body in one world frame
    body_contact: bool = False  # contact.detect also queries the other bodies' surface meshes
    meshes: object = None  # contact.BodyMeshes: one wp.Mesh per object over its exposed faces, rebuilt per step
    static_mesh: object = None  # contact.StaticMesh: one wp.Mesh over the scene's static faces, built once per scene
    fusion_cache: dict = (
        None  # fusion.BatchedKron | BatchedSparse | False per dtype (the multi-group solve), reset by relayout
    )
    noise_cache: object = None  # augment.Augmenter's padded-lattice tables of the whole batch, reset by relayout
    lattice_edges: Tensor = None  # [2,L] unique axis edges of the hex cells (physics.lattice_edges), reset by relayout
    # diagnostics (2026-10-08): the learned translation's shift t = c_t - c(x) of the last query [O,3], world cells,
    # detached; zero for pinned bodies and for bodies without contact cells (Step.learned_centroid_target). None
    # before the first query and with the Newton centroid targets; rebound every query, not a static buffer of the
    # captured query (capture.py); reset by relayout. Read by physics.resting_translation_bias
    last_translation: Tensor = None
    # (offsets [N+1], order [8C]): the corner -> cell-slot incidence of the hex cells, sorted by corner
    # (energy_kernel.corner_incidence, the deterministic gradient assembly), reset by relayout
    corner_incidence: tuple = None
    # job-constant network cache
    film: tuple = None
    # pinned manipulation (pinning.py, 2026-10-06): per body the pinned corners' rest positions in the body lattice
    # frame, their pin groups, the manipulation spec and the rigid transform of the lattice frame into the batch's
    # world frame (X_world = X_body @ R^T + offset, cells, as `scenes_v5.realise` poses the body); `manip_step`
    # counts the physical steps of the manipulation time (0 at the scene's first training step). Host-side: the
    # prescribed positions are built in float64 on the CPU (`prescribed`) and cast. None = no pins / held pins
    pin_rest: list = field(default_factory=list)  # [O] of [P_o,3] float64 CPU (in `grids[o].pinned` order) or None
    pin_group: list = field(default_factory=list)  # [O] of [P_o] int64 CPU (`pinning.pin_groups` values) or None
    manipulation: list = field(default_factory=list)  # [O] of dict (`pinning.sample_manipulation`) or None
    body_R: Tensor = None  # [O,3,3] float64 CPU
    body_offset: Tensor = None  # [O,3] float64 CPU
    manip_step: Tensor = None  # [O] int64 CPU
    # sizes, cached at layout time (reading them must not synchronise: the query is CUDA-graph captured)
    _N: int = 0
    _C: int = 0
    _S: int = 0

    @property
    def O(self) -> int:  # noqa: E743 (object count, used package-wide)
        return len(self.grids)

    @property
    def N(self) -> int:
        return self._N

    @property
    def C(self) -> int:
        return self._C

    @property
    def S(self) -> int:
        return self._S

    @staticmethod
    def build(grids: list, device, dtype=torch.float32) -> Batch:
        device = torch.device(device)
        b = Batch(grids=list(grids), hc=HexConstants.get(device, dtype), device=device)
        b._layout()
        O, N, C = b.O, b.N, b.C
        z = lambda *shape, dt=dtype: torch.zeros(*shape, dtype=dt, device=device)  # noqa: E731
        b.X, b.V, b.X_prev, b.Y, b.x, b.gX = (z(N, 3) for _ in range(6))
        b.E = z(O)
        b.hist_grad, b.hist_update = z(C, MODE_COUNT, 3), z(C, MODE_COUNT, 3)
        b.hist_valid = z(O, dt=torch.bool)
        b.rejected = z(O, dt=torch.int64)
        b.active = torch.ones(O, dtype=torch.bool, device=device)
        b.m_Y, b.m_prev = z(C, MODE_COUNT, 3), z(C, MODE_COUNT, 3)
        b.C_prev = z(C, 8, 3, 3)
        b.R_ref = torch.eye(3, device=device, dtype=dtype).expand(O, 3, 3).clone()
        b.c_n, b.cdot_n = z(O, 3), z(O, 3)
        b.picard_constant = z(O)
        b.pairs = _empty_pairs(C, device)
        b.scene = empty_scene(O, device)
        b.origin = z(O, 3)
        b.material = None
        b._reset_pinning(range(O))
        return b

    def _layout(self) -> None:
        dev = self.device
        grids = self.grids
        self.corner_off = _offsets([g.P for g in grids], dev)
        self.cell_off = _offsets([g.C for g in grids], dev)
        self.edge_off = _offsets([g.E for g in grids], dev)
        self.sample_off = _offsets([g.S for g in grids], dev)
        self._N, self._C, self._S = sum(g.P for g in grids), sum(g.C for g in grids), sum(g.S for g in grids)
        cells, edges, edge_counts, s_cell, s_corners = [], [], [], [], []
        for o, g in enumerate(grids):
            cells.append(g.cells + self.corner_off[o])
            edges.append(g.edges + self.cell_off[o])
            edge_counts.append(g.edge_offsets[1:] - g.edge_offsets[:-1])
            s_cell.append(g.samples.cell + self.cell_off[o])
            s_corners.append(g.samples.corners + self.corner_off[o])
        cat = lambda parts, dim=0: torch.cat(parts, dim) if parts else torch.zeros(0, device=dev)  # noqa: E731
        self.cells = cat(cells)
        self.edges = cat(edges, 1)
        counts = cat(edge_counts)
        self.edge_offsets = torch.zeros(self.C + 1, dtype=torch.int64, device=dev)
        self.edge_offsets[1:] = counts.cumsum(0)
        self.corner_obj = torch.repeat_interleave(
            torch.arange(self.O, device=dev), self.corner_off[1:] - self.corner_off[:-1]
        )
        self.cell_obj = torch.repeat_interleave(
            torch.arange(self.O, device=dev), self.cell_off[1:] - self.cell_off[:-1]
        )
        self.pinned = cat([g.pinned_mask for g in grids])
        self.mass = cat([g.mass for g in grids])
        self.rest = cat([g.rest for g in grids])
        self.flags = cat([torch.cat([g.exposed, g.fixed_flags], 1).to(self.hc.Gq.dtype) for g in grids])
        self.edge_rest = cat([g.edge_rest for g in grids])
        self.sample_cell = cat(s_cell)
        self.sample_face = cat([g.samples.face for g in grids])
        self.sample_corners = cat(s_corners)
        self.sample_obj = torch.repeat_interleave(
            torch.arange(self.O, device=dev), self.sample_off[1:] - self.sample_off[:-1]
        )
        self.ref_corners = torch.stack([g.ref_corners + self.corner_off[o] for o, g in enumerate(grids)])
        self.free_objects = torch.tensor([g.pinned.numel() == 0 for g in grids], dtype=torch.bool, device=dev)
        self.any_free = bool(self.free_objects.any())
        by_key: dict[tuple, list[int]] = {}
        for o, g in enumerate(grids):
            by_key.setdefault(g.key, []).append(o)
        self.groups = []
        for _key, objs in by_key.items():
            g = grids[objs[0]]
            corner_idx = torch.cat([torch.arange(self.corner_off[o], self.corner_off[o + 1], device=dev) for o in objs])
            cell_idx = torch.cat([torch.arange(self.cell_off[o], self.cell_off[o + 1], device=dev) for o in objs])
            self.groups.append(Group(g, torch.tensor(objs, device=dev), corner_idx, cell_idx))

    def corner_rows(self, objects: Tensor) -> Tensor:
        """Boolean mask [N] of the corner rows owned by the given objects (bool mask [O])."""
        return objects[self.corner_obj]

    def cell_rows(self, objects: Tensor) -> Tensor:
        return objects[self.cell_obj]

    def gather_cells(self, x: Tensor) -> Tensor:
        return x[self.cells]  # [C,8,3]

    def release_fusion(self) -> None:
        """Drop the cached multi-group solver and free its cuDSS factorisation (2026-10-02: device memory outside
        torch's allocator; released when a scene is replaced or a validation batch is discarded)."""
        cache = self.fusion_cache
        self.fusion_cache = None
        if cache:
            for solver in cache.values():
                release = getattr(solver, "free", None) if solver not in (None, False) else None
                if callable(release):  # BatchedSparse.free; BatchedKron has no cuDSS memory to release
                    release()

    def release(self) -> None:
        """Release what the batch holds outside torch's allocator before it is discarded: the fusion factor and
        the Warp meshes; the caller drops its reference afterwards."""
        self.release_fusion()
        self.meshes = None
        self.static_mesh = None

    def relayout(self, new_grids: list) -> None:
        """Change some objects' grids, keeping the state rows of unchanged objects."""
        old = self
        keep = [o for o in range(self.O) if new_grids[o].key == old.grids[o].key]
        state = {}
        for name in ("X", "V", "X_prev", "Y", "x", "gX"):
            state[name] = [getattr(old, name)[old.corner_off[o] : old.corner_off[o + 1]] for o in range(old.O)]
        for name in ("hist_grad", "hist_update", "m_Y", "m_prev", "C_prev"):
            state[name] = [getattr(old, name)[old.cell_off[o] : old.cell_off[o + 1]] for o in range(old.O)]
        self.grids = list(new_grids)
        self._layout()
        dtype = self.hc.Gq.dtype
        for name, parts in state.items():
            shape = parts[0].shape[1:]
            new = torch.zeros(
                self.N if name in ("X", "V", "X_prev", "Y", "x", "gX") else self.C,
                *shape,
                dtype=dtype,
                device=self.device,
            )
            off = self.corner_off if name in ("X", "V", "X_prev", "Y", "x", "gX") else self.cell_off
            for o in keep:
                new[off[o] : off[o + 1]] = parts[o]
            setattr(self, name, new)
        self.pairs = _empty_pairs(self.C, self.device)
        self.pair_layout = None
        self.meshes = None
        self.static_mesh = None
        self.release_fusion()
        self.noise_cache = None
        self.lattice_edges = None
        self.last_translation = None
        self.corner_incidence = None
        self.film = None
        self._reset_pinning([o for o in range(self.O) if o not in keep])

    # ------------------------------------------------------------------------------------ pinned manipulation
    def _reset_pinning(self, objects) -> None:
        """Held pins for the given objects (no manipulation, identity transform, manipulation time 0); allocates the
        per-body fields when the batch is built."""
        O = self.O
        if len(self.pin_rest) != O:
            self.pin_rest, self.pin_group, self.manipulation = [None] * O, [None] * O, [None] * O
            self.body_R = torch.eye(3, dtype=torch.float64).expand(O, 3, 3).clone()
            self.body_offset = torch.zeros(O, 3, dtype=torch.float64)
            self.manip_step = torch.zeros(O, dtype=torch.int64)
        for o in objects:
            self.pin_rest[o] = self.pin_group[o] = self.manipulation[o] = None
            self.body_R[o] = torch.eye(3, dtype=torch.float64)
            self.body_offset[o] = 0.0
            self.manip_step[o] = 0

    def set_pinning(self, o: int, manipulation: dict | None, groups=None, R=None, offset=None) -> None:
        """Record body `o`'s pinning for `prescribed`: its manipulation spec (`pinning.sample_manipulation`; None or
        kind "held" / "hanging" = the pins stay where they are), the pin groups of its pinned corners ([P_o] ints in
        the order of `grids[o].pinned`, `pinning.pin_groups` values; all 0 when None) and the rigid transform of its
        lattice frame into the batch's world frame (R [3,3], offset [3] in cells: X_world = X_body @ R^T + offset;
        the identity when None). The pinned corners' rest positions come from the grid. Resets the body's
        manipulation time to 0."""
        g = self.grids[o]
        rest = g.rest[g.pinned].detach().to("cpu", torch.float64)
        n = int(rest.shape[0])
        self.pin_rest[o] = rest
        self.pin_group[o] = (
            torch.zeros(n, dtype=torch.int64)
            if groups is None
            else torch.as_tensor(groups).detach().to("cpu", torch.int64).reshape(n)
        )
        self.manipulation[o] = dict(manipulation) if manipulation is not None else None
        self.body_R[o] = (
            torch.eye(3, dtype=torch.float64) if R is None else torch.as_tensor(R, dtype=torch.float64).reshape(3, 3)
        )
        self.body_offset[o] = (
            torch.zeros(3, dtype=torch.float64)
            if offset is None
            else torch.as_tensor(offset, dtype=torch.float64).reshape(3)
        )
        self.manip_step[o] = 0

    @property
    def manipulated_objects(self) -> list:
        """The objects whose pins move: a manipulation spec of a kind other than "held" / "hanging" on a body with
        pinned corners."""
        return [
            o
            for o, m in enumerate(self.manipulation)
            if m is not None and m.get("kind", "held") not in ("held", "hanging") and self.grids[o].pinned.numel() > 0
        ]

    @property
    def manipulated(self) -> bool:
        return bool(self.manipulated_objects)

    def prescribed(self, t_steps) -> tuple[Tensor, Tensor] | None:
        """(X_p [N,3], V_p [N,3]) for `Step.advance(prescribed=X_p, prescribed_velocity=V_p)` at manipulation time
        `t_steps` (physical steps; one number for every body, or a sequence / tensor [O] of per-body times): the
        pinned corners of the manipulated bodies at `pinning.prescribed_pinned` / `prescribed_velocity` (float64 in
        the body lattice frame, mapped to the world frame by `body_R` / `body_offset`, then cast to the state's
        dtype), every other row at `X` with zero velocity (the pins of a held body stay as without prescription;
        free rows are ignored by `advance`). None when no body is manipulated."""
        objects = self.manipulated_objects
        if not objects:
            return None
        if isinstance(t_steps, (int, float)):
            times = [float(t_steps)] * self.O
        else:
            times = [float(v) for v in torch.as_tensor(t_steps).reshape(-1).tolist()]
            if len(times) != self.O:
                raise ValueError(f"prescribed: expected {self.O} per-body times, got {len(times)}")
        X_p = self.X.clone()
        V_p = torch.zeros_like(self.V)
        for o in objects:
            manip, rest, groups = self.manipulation[o], self.pin_rest[o], self.pin_group[o]
            pos = pinning.prescribed_pinned(manip, rest, groups, times[o])
            vel = pinning.prescribed_velocity(manip, rest, groups, times[o])
            R, offset = self.body_R[o], self.body_offset[o]
            rows = self.grids[o].pinned + self.corner_off[o]
            X_p[rows] = (pos @ R.T + offset).to(X_p.device, X_p.dtype)
            V_p[rows] = (vel @ R.T).to(V_p.device, V_p.dtype)
        return X_p, V_p

    def advance_prescribed(self, sel: Tensor | None = None) -> tuple:
        """The prescribed tensors of the physical step the selected bodies (`sel` [O] bool; all when None) are
        about to complete, i.e. at their manipulation time plus one, and that step counted (`manip_step`); the
        unselected bodies keep their time. (None, None) when no body is manipulated: nothing is counted and
        `Step.advance` runs exactly as without manipulation."""
        if not self.manipulated:
            return None, None
        inc = torch.ones(self.O, dtype=torch.int64) if sel is None else sel.detach().to("cpu", torch.int64)
        t_next = self.manip_step + inc
        out = self.prescribed(t_next)
        self.manip_step = t_next
        return out
