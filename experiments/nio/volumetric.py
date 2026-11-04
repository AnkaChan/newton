# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``VolumetricNIO``: today's learned iteration as an ``NIOOptimizer`` (design chapter 5).

The iteration of the legacy ``Step.query`` on the chapter 1 tables and the chapter 2 state: the modes and the centre
deformation of every cell, the cell frames, the gradient input (local or through the fusion), the 142 node, 24 edge
and 7 conditioning values, the network (``network.py``, the legacy parameter names on this module), the per-cell
correction rotated to world axes, the centroid target of the free bodies from the learned translation head on all
cells, the least-squares fusion to a corner displacement and the history the next iteration reads. SI at the
interface (metres, newtons, seconds); cells, one reference modulus per world and steps inside.

``bind`` reads the tables once and builds the model-sized caches and the fusion solver; ``initialize`` builds the
step constants; ``iterate`` returns the displacement in metres; ``commit`` writes the history; ``reset`` clears it
per world. The history is invalid at every step start (``clear_history``): the carry across steps of the legacy code
was a bug (decision F22). Contacts are chapter 6: the contact tokens are empty and the contact terms of the
translation head's inputs are zero.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch
import warp as wp

from . import features as feat
from . import fusion as fus
from . import hex as hx
from . import network
from ._legacy import NEIGHBOURHOODS
from .frames import frames
from .global_translation import BODY_KIN_WIDTH, KIN_WIDTH, translation_segments
from .hex_mesh import connected_hex_set
from .optimizer import NIOOptimizer, NIOStateData

Tensor = torch.Tensor

GRADIENT_INPUTS = ("local", "fusion")
LOGNORM_DIRECTION_EPS = 1e-3  # the "lognorm" direction d / sqrt(|d|^2 + eps^2), 0 at the zero-initialised read-out
TOTAL_MASS_FLOOR = 1e-12  # log(max(M_tot, floor)) is a head input (step.py:101)


@dataclass
class VolumetricConfig:
    """The schema of the surviving switches (5.4): one default per field, the values of the kept arms of 2026-10-16,
    except ``num_layers`` (the legacy default of 1)."""

    hidden_dim: int = 192
    num_heads: int = 6
    edge_hidden_dim: int = 96
    contact_hidden_dim: int = 64
    num_layers: int = 1
    context_window: str = "ring1"  # must equal the model's nio_context_window
    gradient_input: str = "local"  # F20: "local" or "fusion"
    correction_direction: str = "cell_norm"  # F21: "cell_norm" or "global_norm"
    global_norm_source: str = "pooled"  # F21: "pooled" or "translation" (global_norm only)
    cell_norm_start: float = 0.005  # cells
    global_norm_start: float = 0.005  # cells
    translation_slots: int = 8
    translation_layers: int = 2
    contact_tokens_per_cell: int = 24

    def __post_init__(self):
        for name in (
            "hidden_dim",
            "num_heads",
            "edge_hidden_dim",
            "contact_hidden_dim",
            "num_layers",
            "translation_slots",
            "translation_layers",
            "contact_tokens_per_cell",
        ):
            value = getattr(self, name)
            if int(value) != value or int(value) < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
            setattr(self, name, int(value))
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(f"hidden_dim {self.hidden_dim} must be a multiple of num_heads {self.num_heads}")
        if self.contact_hidden_dim % network.CONTACT_HEADS != 0:
            raise ValueError(
                f"contact_hidden_dim {self.contact_hidden_dim} must be a multiple of the contact encoder's "
                f"{network.CONTACT_HEADS} heads"
            )
        if self.context_window not in NEIGHBOURHOODS:
            raise ValueError(f"context_window must be one of {NEIGHBOURHOODS}, got {self.context_window!r}")
        if self.gradient_input not in GRADIENT_INPUTS:
            raise ValueError(f"gradient_input must be one of {GRADIENT_INPUTS}, got {self.gradient_input!r}")
        if self.correction_direction not in network.CORRECTION_DIRECTIONS:
            raise ValueError(
                f"correction_direction must be one of {network.CORRECTION_DIRECTIONS}, got {self.correction_direction!r}"
            )
        if self.global_norm_source not in network.GLOBAL_NORM_SOURCES:
            raise ValueError(
                f"global_norm_source must be one of {network.GLOBAL_NORM_SOURCES}, got {self.global_norm_source!r}"
            )
        if self.global_norm_source == "translation" and self.correction_direction != "global_norm":
            raise ValueError('global_norm_source "translation" needs correction_direction "global_norm" (5.4)')
        for name in ("cell_norm_start", "global_norm_start"):
            if not float(getattr(self, name)) > 0.0:
                raise ValueError(f"{name} must be > 0 (cells), got {getattr(self, name)!r}")
            setattr(self, name, float(getattr(self, name)))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> VolumetricConfig:
        return cls(**dict(d))  # an unknown key is a TypeError: the schema is closed


def _as_config(config) -> VolumetricConfig:
    if isinstance(config, VolumetricConfig):
        return config
    if isinstance(config, dict):
        return VolumetricConfig.from_dict(config)
    raise TypeError(f"config must be a VolumetricConfig or a dict, got {type(config).__name__}")


def _torch(array, dtype=None) -> Tensor:
    t = wp.to_torch(array)
    return t if dtype is None else t.to(dtype)


@NIOOptimizer.register("volumetric")
class VolumetricNIO(NIOOptimizer):
    """The volumetric network as an optimizer (5.3). ``config``: a :class:`VolumetricConfig` or its dict; None = the
    defaults. ``checkpoint``: a chapter 3 checkpoint; its config is adopted and a given ``config`` must equal it."""

    def __init__(self, solver, *, config=None, checkpoint: str | None = None):
        NIOOptimizer.__init__(self, solver)  # nn.Module first: no child module before it (I1)
        ck = None
        if checkpoint is not None:
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            saved = VolumetricConfig.from_dict(ck["config"]["optimizer_options"]["config"])
            if config is not None and _as_config(config) != saved:
                raise ValueError(
                    f"the config of {checkpoint} differs from the given config: the file says what the weights mean"
                )
            config = saved
        self.config = _as_config(config) if config is not None else VolumetricConfig()
        self.fusion = None
        self.hc = None
        self._g_world = None
        self._build_modules(self.config, wp.device_to_torch(solver.model.device))
        if ck is not None:
            self.load_state_dict(ck["optimizer_state"], strict=True)

    # ------------------------------------------------------------------------------------------------- modules
    def _build_modules(self, config: VolumetricConfig, device) -> None:
        """The module tree of 5.5 under the legacy names, on the model's device."""
        network.build(self, config)
        self.to(device)

    def _forward(
        self, node, edge_attr, cond, tokens, token_offsets, edges, edge_offsets, hex_body, cells_per_body
    ) -> network.NetOutput:
        return network.forward(
            self, node, edge_attr, cond, tokens, token_offsets, edges, edge_offsets, hex_body, cells_per_body
        )

    # ---------------------------------------------------------------------------------------------------- bind
    def bind(self, solver) -> None:
        """The caches of 5.5 from the chapter 1 tables; never parameters."""
        super().bind(solver)
        model = solver.model
        config = self.config
        window = getattr(model, "nio_context_window", None)
        if window != config.context_window:
            raise ValueError(
                f"the model's cell graph was built with context window {window!r}, the config says {config.context_window!r}"
            )
        device = torch.device(wp.device_to_torch(model.device))
        self.device = device
        self.hc = hx.HexConstants.get(device, torch.float32)
        self._read_tables(model)
        self._check_materials(model)
        if not connected_hex_set(self.hex_corners.cpu().numpy(), self.N):
            # one body at a time: every body's corner-incidence graph must be connected (chapter 1 amendment)
            for b in range(self.B):
                cells = self.hex_corners[self.hex_body == b].cpu().numpy()
                if not connected_hex_set(cells, self.N):
                    raise ValueError(f"nio body {b}: its hex set is not connected")
        self._edge_offsets()
        self.tokens = torch.zeros(0, feat.TOKEN_WIDTH, dtype=torch.float32, device=device)
        self.token_offsets = torch.zeros(self.C + 1, dtype=torch.long, device=device)
        # constants of the model that the iteration reads (review round 1 of PR #11: nothing of them is rebuilt per
        # iteration): the cells per body, their log, the zero contact channels of the head's kinematics
        self.cells_per_body = torch.bincount(self.hex_body, minlength=self.B).to(torch.float32)  # [B]
        self.log_cells = torch.log1p(self.cells_per_body)[:, None]  # [B,1]
        self.zero_b = torch.zeros(self.B, 1, dtype=torch.float32, device=device)
        self.zero_c = torch.zeros(self.C, 1, dtype=torch.float32, device=device)
        self._lumped_mass(model)
        self._units(model)
        self._segments()
        self.hist_grad = torch.zeros(self.C, hx.MODE_COUNT, 3, dtype=torch.float32, device=device)
        self.hist_update = torch.zeros(self.C, hx.MODE_COUNT, 3, dtype=torch.float32, device=device)
        self.hist_valid = torch.zeros(self.B, dtype=torch.bool, device=device)
        self._build_fusion()

    def _read_tables(self, model) -> None:
        nio = model.nio
        self.corner_body = _torch(nio.corner_body).long()
        self.hex_body = _torch(nio.hex_body).long()
        self.hex_corners = _torch(nio.hex_corners).long()  # [C,8]
        self.corner_lattice = _torch(nio.corner_lattice).long()
        self.lattice_shape = _torch(nio.body_lattice_shape).long()
        self.edges = torch.stack([_torch(nio.edge_src).long(), _torch(nio.edge_dst).long()])  # [2,E]
        self.edge_rest = _torch(nio.edge_rest)
        self.pinned = _torch(nio.corner_inv_mass) == 0.0
        self.h_body = _torch(nio.body_h)
        self.free = _torch(nio.body_free).bool()
        self.kron = _torch(nio.body_kron).bool()
        self.ref_corners = _torch(nio.body_ref_corners).long()  # [B,3]
        self.body_world = _torch(nio.body_world).long()
        self.N, self.C, self.B = int(self.corner_body.numel()), int(self.hex_body.numel()), int(self.free.numel())
        self.h_corner = self.h_body[self.corner_body]
        self.h_cell = self.h_body[self.hex_body]
        exposed = _torch(nio.hex_exposed).long()
        faces = ((exposed[:, None] >> torch.arange(6, device=exposed.device)[None, :]) & 1).to(torch.float32)
        self.flags = torch.cat([faces, self.pinned[self.hex_corners].to(torch.float32)], 1)  # [C,14]

    def _check_materials(self, model) -> None:
        """Every body needs density > 0, k_mu > 0 and k_lambda >= 0: the centroid weights m_i / M, the inertia group
        rho h^2 / (k_mu dt^2) and its log, the reference modulus and the force scale are undefined otherwise (review
        round 1 of PR #11). A kinematic body pins its corners and keeps a positive material; a body of density 0
        (chapter 1: every corner kinematic) is refused here by name."""
        nio = model.nio
        for name, lowest, strict in (("density", 0.0, True), ("k_mu", 0.0, True), ("k_lambda", 0.0, False)):
            values = _torch(getattr(nio, f"body_{name}")).double()
            bad = (values <= lowest) if strict else (values < lowest)
            rows = bad.nonzero().flatten().tolist()
            if rows:
                raise ValueError(
                    f"nio body {rows[0]}: {name} = {float(values[rows[0]])} (VolumetricNIO needs density > 0, "
                    f"k_mu > 0 and k_lambda >= 0 for every body)"
                )

    def _edge_offsets(self) -> None:
        """CSR offsets from the destination column, which is sorted (chapter 1, as grid.cell_graph gave it)."""
        counts = torch.bincount(self.edges[1], minlength=self.C)
        self.edge_offsets = torch.zeros(self.C + 1, dtype=torch.long, device=counts.device)
        self.edge_offsets[1:] = counts.cumsum(0)

    def _lumped_mass(self, model) -> None:
        """The physical lumped mass of every corner, pinned ones included: density h^3 x (cells sharing it) / 8."""
        density = _torch(model.nio.body_density)
        shares = torch.bincount(self.hex_corners.reshape(-1), minlength=self.N).to(torch.float32) / 8.0
        self.mass = density[self.corner_body] * self.h_corner**3 * shares  # [N] kg
        total = torch.zeros(self.B, dtype=torch.float64, device=self.mass.device).index_add_(
            0, self.corner_body, self.mass.double()
        )
        self.centroid_weight = (self.mass.double() / total[self.corner_body])[:, None]  # [N,1] m_i / M_b, float64

    def _units(self, model) -> None:
        """One reference modulus per world (the geometric mean of the world's k_mu), the force scale per corner,
        the dimensionless groups per body, gravity and the contact material of the body's world."""
        nio = model.nio
        device = self.device
        k_mu, k_lambda, k_damp = (_torch(getattr(nio, f"body_{n}")).double() for n in ("k_mu", "k_lambda", "k_damp"))
        density = _torch(nio.body_density).double()
        gravity = _torch(model.gravity)  # [world_count + 1, 3] or [1, 3]
        rows = int(gravity.shape[0])
        world = self.body_world
        # the gravity row and the mask slot of a body: its world, or the last (global) slot (solver.py:97-100)
        self.world_slot = torch.where((world >= 0) & (world < rows), world, torch.full_like(world, rows - 1))
        buckets = int(self.world_slot.max()) + 1 if self.B else 0
        log_mu = torch.zeros(buckets, dtype=torch.float64, device=device).index_add_(0, self.world_slot, k_mu.log())
        count = torch.zeros(buckets, dtype=torch.float64, device=device).index_add_(
            0, self.world_slot, torch.ones_like(k_mu)
        )
        mu_norm_world = (log_mu / count.clamp_min(1.0)).exp()
        self.mu_norm = mu_norm_world[self.world_slot].to(torch.float32)  # [B] Pa
        self.force_scale = (self.mu_norm[self.corner_body] * self.h_corner**2)[:, None]  # [N,1] N
        self.lam = (k_lambda / k_mu).to(torch.float32)
        self.eta_mu = (k_damp / k_mu).to(torch.float32)
        self.rho_h2_mu = (density * self.h_body.double() ** 2 / k_mu).to(torch.float32)
        self.E = (k_mu * (3.0 * k_lambda + 2.0 * k_mu) / (k_lambda + k_mu)).to(torch.float32)
        self.gravity = gravity[self.world_slot]  # [B,3] m/s^2
        # the contact material of the body's world: the first shape of that world; 0 without a shape
        self.ke_w = torch.zeros(self.B, dtype=torch.float32, device=device)
        self.kd_w = torch.zeros(self.B, dtype=torch.float32, device=device)
        self.mu_w = torch.zeros(self.B, dtype=torch.float32, device=device)
        shape_world = getattr(model, "shape_world", None)
        if shape_world is not None and int(model.shape_count) > 0:
            sw = _torch(shape_world).long()
            ke, kd, mu = (_torch(getattr(model, f"shape_material_{n}")) for n in ("ke", "kd", "mu"))
            for value, out in ((ke, self.ke_w), (kd, self.kd_w), (mu, self.mu_w)):
                for b in range(self.B):
                    hits = (sw == int(world[b])).nonzero().flatten()
                    if hits.numel():
                        out[b] = value[hits[0]]

    def _segments(self) -> None:
        self.segments = translation_segments(self.world_slot, self.config.translation_slots)

    def _build_fusion(self) -> None:
        if self.fusion is not None:
            self.fusion.free()  # the previous model's cuDSS factor
            self.fusion = None
        if bool(self.kron.all()):
            self.fusion = fus.KronChain(
                self.hex_corners,
                self.corner_lattice,
                self.lattice_shape,
                self.pinned,
                self.free,
                self.corner_body,
                self.mass,
                self.hc,
            )
        elif self.device.type == "cuda":
            self.fusion = fus.BlockSparse(
                self.hex_corners, self.pinned, self.free, self.ref_corners, self.corner_body, self.mass, self.hc
            )
        else:
            self.fusion = fus.Dense(
                self.hex_corners, self.pinned, self.free, self.ref_corners, self.corner_body, self.mass, self.hc
            )

    def __del__(self):
        fusion = getattr(self, "fusion", None)
        if fusion is not None:
            try:
                fusion.free()
            except Exception:
                pass

    # ---------------------------------------------------------------------------------------------- the hooks
    def _centroid(self, x: Tensor) -> Tensor:
        """Mass-weighted centroid per body [B,3]: the bind-time weights m_i / M_b (physical masses, float64 sums;
        physics.py:188-196)."""
        c = torch.zeros(self.B, 3, dtype=torch.float64, device=x.device)
        return c.index_add_(0, self.corner_body, self.centroid_weight * x.double()).to(x.dtype)

    def _body_sum(self, v: Tensor) -> Tensor:
        return torch.zeros(self.B, *v.shape[1:], dtype=v.dtype, device=v.device).index_add_(0, self.corner_body, v)

    def initialize(self, data: NIOStateData) -> None:
        """A new physical step: the step constants of 5.5 in cells and steps."""
        dt = float(data.dt)
        self.dt = dt
        h = self.h_corner[:, None]
        hc = self.hc
        self.X = data.corner_q_prev / h
        self.V = data.corner_qd_prev * (dt / h)
        self.Y = data.inertia / h
        self.m_Y = hx.modes(self.Y[self.hex_corners], hc)
        self.m_prev = hx.modes(self.X[self.hex_corners], hc)
        self.R_ref = reference_rotation(self.X, self.ref_corners)  # [B,3,3]
        self.mass_norm = self.mass / (self.mu_norm[self.corner_body] * self.h_corner * dt * dt)
        self.M_tot = torch.zeros(self.B, dtype=torch.float32, device=h.device).index_add_(
            0, self.corner_body, self.mass_norm
        )
        self.log_m = torch.log(self.M_tot.clamp_min(TOTAL_MASS_FLOOR))[:, None]  # the head's mass input (step.py:101)
        self.c_n = self._centroid(self.X)
        self.cdot_n = self._centroid(self.V)
        self.g_w = self.gravity * (dt * dt / self.h_body)[:, None]  # [B,3] cells per step^2
        self.c_rig = self.c_n + self.cdot_n + self.g_w  # the inertial target without a contact force (step.py:404)
        self.cond = self._conditioning(dt)

    def _conditioning(self, dt: float) -> Tensor:
        """The seven dimensionless FiLM channels [B,7] (units.py:94-103, 120-134)."""
        kappa = self.ke_w / (self.E * self.h_body)  # E > 0 (bind checks the material); 0 without a shape
        has_shape = self.ke_w > 0
        beta = torch.where(  # kd / (ke dt) with a shape, 0 without one (decision 82); no floor in between
            has_shape, self.kd_w / torch.where(has_shape, self.ke_w * dt, torch.ones_like(self.ke_w)), self.zero_b[:, 0]
        )
        return torch.stack(
            [
                torch.log1p(self.lam),
                torch.log(self.rho_h2_mu / (dt * dt)),
                torch.log1p(self.g_w.norm(dim=-1)),
                torch.log1p(self.eta_mu / dt),
                torch.log1p(kappa),
                beta,
                self.mu_w,
            ],
            -1,
        )

    def iterate(self, data: NIOStateData, clear_history: bool) -> Tensor:
        if clear_history:
            self.hist_valid.fill_(False)
            self.hist_grad.zero_()
            self.hist_update.zero_()
        hc = self.hc
        h = self.h_corner[:, None]
        x = data.corner_q / h
        g = (-data.corner_forces / self.force_scale).masked_fill(self.pinned[:, None], 0.0)  # +grad, normalised
        m_c = hx.modes(x[self.hex_corners], hc)
        F_c = hx.center_deformation(m_c)
        R = frames(F_c.detach().float(), self.R_ref[self.hex_body].float()).to(x.dtype)
        if self.config.gradient_input == "local":
            g_m = 2.0 * hx.modes(g[self.hex_corners], hc)
        else:
            g_m = self.fusion.project_gradient(g)
        node = feat.node_features(
            R,
            m_c,
            self.m_Y,
            self.m_prev,
            g_m,
            self.hist_grad,
            self.hist_update,
            self.hist_valid,
            self.flags,
            self.hex_body,
            self.cells_per_body,
        )
        centre = x[self.hex_corners].mean(1)
        edge_attr = feat.edge_features(self.edges, self.edge_rest, R, F_c, centre)
        out = self._forward(
            node,
            edge_attr,
            self.cond,
            self.tokens,
            self.token_offsets,
            self.edges,
            self.edge_offsets,
            self.hex_body,
            self.cells_per_body,
        )
        c_x = self._centroid(x.detach())
        c_t, norm_column = self._centroid_target(x, c_x, out.hidden)
        if self.config.correction_direction == "global_norm":
            log_norm = norm_column if self.config.global_norm_source == "translation" else out.log_norm
            norm = torch.exp(log_norm)[self.hex_body]
            dm = torch.einsum("cab,cvb->cva", R, norm[:, None, None] * out.corr)
        else:
            dm = torch.einsum("cab,cvb->cva", R, out.step[:, None, None] * out.corr)
        d = self.fusion.fuse(hx.modes_to_gauss(dm, hc), c_x, c_t)
        self._g_world = g_m.detach()
        return d * h

    def _translation_features(self, x: Tensor, c_x: Tensor) -> tuple[Tensor, Tensor]:
        """kin [C,18] and body_kin [B,9] in the body frame (step.py:82-125); the contact terms are zero."""
        Rt = self.R_ref.transpose(-1, -2).to(x.dtype)
        rot_o = lambda v: torch.einsum("oab,ob->oa", Rt, v)  # noqa: E731
        cdot_b, drig_b = rot_o(self.cdot_n.to(x.dtype)), rot_o((self.c_rig - c_x).to(x.dtype))
        zeros_b, log_m = self.zero_b.to(x.dtype), self.log_m.to(x.dtype)  # [B,1] constants of the model and the step
        body_kin = torch.cat([cdot_b, drig_b, zeros_b, log_m, self.log_cells.to(x.dtype)], -1)
        corners = self.hex_corners
        centre = x[corners].mean(1)
        vel = self.V[corners].mean(1)
        resid = (x - self.Y)[corners].mean(1)
        Rt_c = Rt[self.hex_body]
        rot_c = lambda v: torch.einsum("cab,cb->ca", Rt_c, v)  # noqa: E731
        hb = self.hex_body
        kin = torch.cat(
            [
                rot_c(centre - c_x[hb]),
                rot_c(vel),
                rot_c(resid),
                cdot_b[hb],
                drig_b[hb],
                zeros_b[hb],
                log_m[hb],
                self.zero_c.to(x.dtype),
            ],
            -1,
        )
        assert kin.shape[1] == KIN_WIDTH and body_kin.shape[1] == BODY_KIN_WIDTH
        return kin, body_kin

    def _centroid_target(self, x: Tensor, c_x: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor | None]:
        """(c_t [B,3], the norm column [B] or None): the learned head in "lognorm" mode on all cells
        (step.py:361-447); pinned bodies keep c_x."""
        with torch.no_grad():
            kin, body_kin = self._translation_features(x.detach(), c_x)
        raw = self.translation(hidden, kin, self.hex_body, body_kin, self.free, self.segments)
        norm_column = None
        if self.translation.norm_column:
            norm_column, raw = raw[:, -1], raw[:, :-1]
        d = raw[:, :3]
        direction = d / torch.sqrt((d * d).sum(-1, keepdim=True) + LOGNORM_DIRECTION_EPS * LOGNORM_DIRECTION_EPS)
        t_body = torch.exp(raw[:, 3:4]) * direction
        t_world = torch.einsum("oab,ob->oa", self.R_ref.to(raw.dtype), t_body)
        shift = t_world.masked_fill(~self.free[:, None], 0.0)
        return c_x + shift, norm_column

    def commit(self, displacement: Tensor) -> None:
        g = self._g_world
        finite = torch.isfinite(g).all(dim=(1, 2))[:, None, None]
        self.hist_grad.copy_(torch.where(finite, g, torch.zeros_like(g)))
        self.hist_update.copy_(hx.modes((displacement.detach() / self.h_corner[:, None])[self.hex_corners], self.hc))
        self.hist_valid.fill_(True)

    def reset(self, world_mask) -> None:
        """Clear the history of the bodies of the masked worlds (`world_mask` [world_count + 1] bool, the global slot
        last; None or empty = every world)."""
        if world_mask is None or int(world_mask.shape[0]) == 0:
            bodies = torch.ones(self.B, dtype=torch.bool, device=self.device)
        else:
            mask = _torch(world_mask).bool()
            slot = self.world_slot.clamp(max=int(mask.shape[0]) - 1)
            bodies = mask[slot]
        self.hist_valid.masked_fill_(bodies, False)
        cells = bodies[self.hex_body][:, None, None]
        self.hist_grad.masked_fill_(cells, 0.0)
        self.hist_update.masked_fill_(cells, 0.0)


def reference_rotation(x: Tensor, ref_corners: Tensor) -> Tensor:
    """R_ref [B,3,3] from the current positions of the three reference corners (grid.py:453-465): e1 = normalize
    (x1 - x0), n = normalize(e1 x (x2 - x0)), e2 = n x e1, columns [e1 e2 n]."""
    p = x[ref_corners]  # [B,3,3]
    e1 = p[:, 1] - p[:, 0]
    e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    n = torch.linalg.cross(e1, p[:, 2] - p[:, 0])
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    e2 = torch.linalg.cross(n, e1)
    return torch.stack([e1, e2, n], -1)


__all__ = ["VolumetricConfig", "VolumetricNIO", "reference_rotation"]
