# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The solver step (design spec 4.1, 4.3): prepare (step-constant tier), query (one learned proposal fused on
the fixed objective, one energy pass), advance (after K queries), commit (carry the query's results).

All tensors live in normalised units on the batch's device. prepare / advance take a boolean object mask and
are whole-batch tensor ops: recomputing a step-constant quantity for an unchanged object reproduces it exactly,
so only the candidate needs the mask.

Unpinned bodies (derivation note section 7; decision of 2026-10-01). The fusion cannot move the centroid of a
body without pins (7.1), so every query gives `Fusion.fuse` a centroid target for the free objects, recomputed
from the contact force of the current candidate: the rigid semi-implicit step c_rig(x_k) of eq. 7.11 (Picard
iteration on the implicit translation equation 7.9, contraction constant sum_active ke / M_tot by 7.13;
`translation="picard"`) or the semismooth Newton step on the centroid of eq. 7.15 (`"implicit_contact"`, the default
since Anka's decision of 2026-10-01: the Picard constant 7.13 exceeds 1 over most of the campaign's contact range) with the active-pair
contact Hessian (`translation="implicit_contact"`: the contact force implicit in the translation; same fixed point,
no contraction condition). With dt = 1 and the corner masses rho m_i:
c_rig = c_n + cdot_n + g + F_con(x_k) / M_tot. `prepare` stores c_n and cdot_n for the step, checks the Picard
constant (7.13) at the step's candidate and warns once per object when it exceeds 1; `query` writes the constant of
its candidate into `batch.picard_constant`.

v7 (`translation="learned"`, spec section 13): the centroid target of the free bodies comes from the learned head
`global_translation.GlobalTranslation` (`learned_centroid_target`). In `translation_mode="absolute"` (the v7/v8
campaigns) the head emits a bounded increment t and c_t = c(x_k) + t; in `"scaled"` (Anka, 2026-10-08) it emits one
scalar s per body and c_t = c(x_k) + s dc, dc the Newton displacement of `centroid_target`, so a zero read-out (s = 1)
is the exact Newton step and a resting body (dc = 0) is never moved; in `"lognorm"` (Anka, 2026-10-14) it emits a
direction and the log of the increment's length, t = exp(raw[3]) x raw[:3] / |raw[:3]|, with no cap.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import asdict

import torch

from . import contact, physics
from . import hex as hx
from .features import edge_features, features, node_features
from .frames import frames
from .fusion import Fusion
from .global_translation import CELL_SETS, READOUT_WIDTHS, all_cells, contact_cells
from .grid import reference_rotation
from .proposal_check import check_proposal
from .structs import QueryOutput

Tensor = torch.Tensor


TRANSLATIONS = ("picard", "implicit_contact", "learned")
TRANSLATION_MODES = tuple(READOUT_WIDTHS)  # learned translation: "absolute" (t), "scaled" (s), "lognorm" (no cap)
LOGNORM_DIRECTION_EPS = 1e-3  # "lognorm": direction d / sqrt(|d|^2 + eps^2), 0 at the zero-initialised read-out


def _unwrap(net):
    return net.module if hasattr(net, "module") else net  # DistributedDataParallel


def _solve3(A: Tensor, b: Tensor) -> Tensor:
    """x = A^-1 b for a batch of 3x3 matrices [O,3,3] and vectors [O,3] by the adjugate (no library call, no host
    synchronisation; A is symmetric positive definite here)."""
    c0 = torch.linalg.cross(A[:, :, 1], A[:, :, 2])  # cofactor columns
    c1 = torch.linalg.cross(A[:, :, 2], A[:, :, 0])
    c2 = torch.linalg.cross(A[:, :, 0], A[:, :, 1])
    det = (A[:, :, 0] * c0).sum(-1, keepdim=True)
    adj_t = torch.stack([c0, c1, c2], 1)  # [O,3,3]: row a = cofactor column a, so adj_t @ b = adj(A) b
    return torch.einsum("oab,ob->oa", adj_t, b) / det


def translation_residual(batch, x: Tensor, F_con: Tensor | None = None) -> Tensor:
    """r_tr(c(x)) of eq. 7.14 per object [O,3], dt = 1: M_tot (c(x) - c_n - cdot_n - g) - F_con(x), detached. Zero
    at the translation component of stationarity (7.9); meaningful for unpinned objects (requires `prepare`)."""
    x = x.detach()
    if F_con is None:
        F_con = contact.contact_force(batch, x)
    M_tot = physics.total_mass(batch)[:, None]
    return M_tot * (physics.centroid(batch, x) - batch.c_n - batch.cdot_n - batch.material.g) - F_con


def translation_features(
    batch,
    x: Tensor,
    cells: Tensor,
    cell_body: Tensor,
    counts: Tensor,
    c_x: Tensor,
    c_rig: Tensor,
    picard: Tensor,
    M_tot: Tensor,
) -> tuple[Tensor, Tensor]:
    """Kinematic inputs of the learned translation (spec section 13), all vectors in the body frame R_ref[o]:
    kin [Cc,18] per contact cell = [cell centre - body centroid, cell velocity, cell inertial residual x - Y, body
    centroid velocity, c_rig - c_x, log1p(sum ke / M), log(M), log1p(tokens of the cell)];
    body_kin [O,9] = [body centroid velocity, c_rig - c_x, log1p(sum ke / M), log(M), log1p(contact cells)]."""
    O = batch.O
    Rt = batch.R_ref.transpose(-1, -2).to(x.dtype)  # world -> body
    rot_o = lambda v: torch.einsum("oab,ob->oa", Rt, v)  # noqa: E731
    cdot_b, drig_b = rot_o(batch.cdot_n.to(x.dtype)), rot_o((c_rig - c_x).to(x.dtype))
    log_pic, log_m = torch.log1p(picard.clamp_min(0.0)), torch.log(M_tot.clamp_min(1e-12))
    n_cells = torch.zeros(O, dtype=x.dtype, device=x.device).index_add_(
        0, cell_body, torch.ones_like(cell_body, dtype=x.dtype)
    )
    body_kin = torch.cat([cdot_b, drig_b, log_pic[:, None], log_m[:, None], torch.log1p(n_cells)[:, None]], -1)
    corners = batch.cells[cells]  # [Cc,8]
    centre = x[corners].mean(1)
    vel = batch.V[corners].mean(1)
    resid = (x - batch.Y)[corners].mean(1)
    Rt_c = Rt[cell_body]
    rot_c = lambda v: torch.einsum("cab,cb->ca", Rt_c, v)  # noqa: E731
    kin = torch.cat(
        [
            rot_c(centre - c_x[cell_body]),
            rot_c(vel),
            rot_c(resid),
            cdot_b[cell_body],
            drig_b[cell_body],
            log_pic[cell_body, None],
            log_m[cell_body, None],
            torch.log1p(counts.to(x.dtype))[:, None],
        ],
        -1,
    )
    return kin, body_kin


def translation_options(cfg, translation: str | None = None, *, physical_translation_correction: bool = False) -> dict:
    """Keyword arguments of `Step` for the free bodies' centroid target, read from a `TrainConfig`: `translation`
    ("learned" when cfg.learned_translation, else "implicit_contact"; a given `translation` overrides it), the trust
    region of the Newton step, and the learned head's cap, mode and scale range. One place lists the keys for
    train.py, render_scenes.load_step, rollout.rollout and newton_solver.SolverLIDO.
    The optional physical correction is a runtime switch; it does not change the saved network configuration."""
    options = {
        "translation": translation or ("learned" if getattr(cfg, "learned_translation", False) else "implicit_contact"),
        "translation_step_max": getattr(cfg, "translation_step_max", 1.0),
        "translation_step_factor": getattr(cfg, "translation_step_factor", 2.0),
        "translation_cap_factor": getattr(cfg, "translation_cap_factor", 4.0),
        "translation_mode": getattr(cfg, "translation_mode", "absolute"),
        "translation_scale_max": getattr(cfg, "translation_scale_max", 2.0),
        "translation_cells": getattr(cfg, "translation_cells", "contact"),
    }
    if physical_translation_correction:
        options["physical_translation_correction"] = True
    return options


class Step:
    def __init__(
        self,
        net,
        fusion: Fusion | None = None,
        augmenter=None,
        noise_prob: float = 0.5,
        noise_range=(0.01, 0.10),
        pair_capacity: bool = False,
        translation: str = "implicit_contact",
        translation_step_max: float = 1.0,
        translation_step_factor: float = 2.0,
        translation_cap_factor: float = 4.0,
        translation_mode: str | None = None,
        translation_scale_max: float = 2.0,
        translation_cells: str = "contact",
        *,
        physical_translation_correction: bool = False,
        bounded_proposal_check: bool = False,
    ):
        if translation not in TRANSLATIONS:
            raise ValueError(f"translation must be one of {TRANSLATIONS}, got {translation!r}")
        if physical_translation_correction and translation != "learned":
            raise ValueError('physical_translation_correction needs translation="learned"')
        if translation_mode is None:
            # the network's own mode (GlobalTranslation.mode): the step and the read-out can never disagree by
            # default; "absolute" for a network without a translation module (the mode is unused then)
            translation_mode = getattr(getattr(_unwrap(net), "translation", None), "mode", "absolute")
        if translation_mode not in TRANSLATION_MODES:
            raise ValueError(f"translation_mode must be one of {TRANSLATION_MODES}, got {translation_mode!r}")
        if translation_scale_max <= 0.0:
            raise ValueError(f"translation_scale_max must be > 0, got {translation_scale_max}")
        if translation_cells not in CELL_SETS:
            raise ValueError(f"translation_cells must be one of {CELL_SETS}, got {translation_cells!r}")
        self.translation_cells = translation_cells  # "contact": the v7 contact cells; "all": every cell (2026-10-13)
        if translation_step_max < 0.0:
            raise ValueError(f"translation_step_max must be >= 0 (0 = unbounded), got {translation_step_max}")
        if translation_step_factor < 0.0:
            raise ValueError(f"translation_step_factor must be >= 0 (0 = fixed bound), got {translation_step_factor}")
        if getattr(_unwrap(net), "global_norm_source", "pooled") == "translation" and translation != "learned":
            raise ValueError('a network with global_norm_source "translation" needs translation="learned"')
        self.net = net
        self.gradient_input = getattr(_unwrap(net), "gradient_input", "fusion")
        self.fusion = fusion or Fusion()
        self.aug = augmenter
        self.noise_prob = noise_prob
        self.noise_range = noise_range
        self.pair_capacity = pair_capacity  # static pair buffers with a valid mask (capture.py); training: compacted
        self.translation = (
            translation  # centroid target of unpinned objects: "implicit_contact" (7.15, default) or "picard" (7.11)
        )
        # trust region of the centroid target (2026-10-02): |c_t - c(x)| <= this many cells per query, 0 = unbounded.
        # The fourth v5 attempt's goal scenes died when a light body squeezed between heavier ones (41 body pairs,
        # |F_con| / M_tot of 200 cells per step^2) received a centroid step of 10 cells from the Newton step 7.15,
        # which the next queries of the same step amplified geometrically (37, 405, 5600, ... cells): the step is
        # exact for the linearised contact but the contact is far from linear over such a step. Nothing physical in
        # the scenes moves faster than 0.6 cells per step (a 1 m fall), so the bound binds only on such blow-ups
        self.translation_step_max = float(translation_step_max)
        # ... and the bound grows with the body's own motion (Anka, 2026-10-02): max(translation_step_max,
        # translation_step_factor x the body's inertial displacement in the step |cdot_n + g|), since the correction
        # an impact needs is never more than that displacement; so the clamp is physical at any speed
        self.translation_step_factor = float(translation_step_factor)
        # v7 learned translation (spec section 13): per-query increment of the centroid target bounded by this many
        # per-cell step caps (the same bounding device as the cell corrections, ramped by the same curriculum)
        self.translation_cap_factor = float(translation_cap_factor)
        # what the learned head produces (Anka, 2026-10-08). "absolute": the increment t above, c_t = c(x_k) + t (the
        # v7/v8 campaigns; finding of 2026-10-07: the head kept a residual horizontal t of 0.002-0.004 cells per
        # query on bodies resting on the floor, the fusion enforced it and the inertial target carried it over, so
        # resting bodies slid). "scaled": one scalar s = translation_scale_max x sigmoid(raw) per body and
        # c_t = c(x_k) + s dc, dc the Newton displacement of `centroid_target` (exact at rest, so dc = 0 there and no
        # value of s moves a resting body): s in (0, translation_scale_max) is a damped or over-relaxed Newton step,
        # and the zero read-out (s = translation_scale_max / 2, 1 at the default) is the Newton step exactly
        self.translation_mode = translation_mode
        self.translation_scale_max = float(translation_scale_max)
        self.physical_translation_correction = bool(physical_translation_correction)
        self.bounded_proposal_check = bool(bounded_proposal_check)
        # C0 diagnostics describe the last query only. Distances use solver cells; residuals use solver units.
        self.last_diagnostics: dict = {}
        self.node_features = node_features
        self.edge_features = edge_features
        # the "pair" edge module reads the per-edge sender block; the a02 module does not need it built
        self.sender = getattr(_unwrap(net), "edge_module", "a02") == "pair"
        self._picard_warned: Tensor | None = None  # [O] bool, one warning per object slot

    def compile_features(self, **kwargs) -> Step:
        """torch.compile the per-cell and per-edge feature chains (static shapes; the rollout path)."""
        self.node_features = torch.compile(node_features, dynamic=False, fullgraph=True, **kwargs)
        self.edge_features = torch.compile(edge_features, dynamic=False, fullgraph=True, **kwargs)
        return self

    # ------------------------------------------------------------------ query
    def query(self, batch) -> QueryOutput:
        self.last_diagnostics = {}
        if self.bounded_proposal_check and torch.is_grad_enabled():
            raise RuntimeError("bounded_proposal_check is an inference option; use torch.no_grad()")
        x = batch.x
        m_c, F_c = physics.modes_and_center(x, batch)
        R = frames(F_c.detach().float(), batch.R_ref[batch.cell_obj].float()).to(x.dtype)  # float32 Warp kernel
        if self.gradient_input == "local":
            # Transpose of corner reconstruction: x_k = center + 0.5 sum_v sign[k,v] m_v.
            # P_modes extracts positions with weight 0.25, so its gradient counterpart is twice that map.
            g = batch.gX.detach().masked_fill(batch.pinned[:, None], 0.0)
            g_m = 2.0 * hx.modes(g[batch.cells], batch.hc)
        else:
            g_m = self.fusion.project_gradient(batch, batch.gX)
        feats = features(batch, x, R, m_c, F_c, g_m, self.node_features, self.edge_features, self.sender)
        out = self.net(feats, batch.edges, batch.edge_offsets, batch.cell_obj)
        net = _unwrap(self.net)
        norm_from_translation = getattr(net, "global_norm_source", "pooled") == "translation"
        target_options = {"diagnostics": self.last_diagnostics} if self.physical_translation_correction else {}
        if self.translation == "learned" and norm_from_translation:
            # the read-out's norm column is the body's log norm (Anka, 2026-10-14): run the translation module first;
            # it reads x and out.hidden only, so the order does not change its result. Fills out.log_norm
            c_t, picard = self.learned_centroid_target(batch, x, out, **target_options)
        if getattr(net, "correction_direction", "squash") == "global_norm":
            # Anka, 2026-10-14: ONE norm per body, exp of a linear read-out, no cap and no state; the field has RMS 1
            norm = torch.exp(out.log_norm)[batch.cell_obj]  # [C]
            dm_world = torch.einsum("cab,cvb->cva", R, norm[:, None, None] * out.corr)
            step_used = norm.detach()
        else:
            dm_world = torch.einsum("cab,cvb->cva", R, out.step[:, None, None] * out.corr)
            step_used = out.step.detach()
        if self.translation == "learned":
            # always called: DDP needs its parameters used; keeps the shift c_t - c(x) in `batch.last_translation`
            if not norm_from_translation:
                c_t, picard = self.learned_centroid_target(batch, x, out, **target_options)
        else:
            c_t, picard = self.centroid_target(batch, x) if batch.any_free else (None, None)
        fusion_target = physics.centroid(batch, x.detach()) if self.physical_translation_correction else c_t
        d = self.fusion.fuse(batch, hx.modes_to_gauss(dm_world, batch.hc), centroid_target=fusion_target)
        cand = x + d
        if self.physical_translation_correction:
            # Keep the learned shape and its norm. Replace only the free bodies' rigid shift with one physical
            # Newton correction at that shape. The fixed pair list and the physical step's slip anchors remain
            # intact; force and Hessian evaluate their geometry at cand. Contacts absent from the list stay absent.
            with torch.no_grad():
                c_shape = physics.centroid(batch, cand.detach())
                c_physical, picard = self.centroid_target(batch, cand, diagnostics=self.last_diagnostics)
                correction = c_physical - c_shape
                bound = None
                if self.translation_step_max > 0.0:
                    bound = torch.full_like(picard, self.translation_step_max)
                    if self.translation_step_factor > 0.0:
                        inertial = (batch.cdot_n + batch.material.g).norm(dim=-1)
                        bound = torch.maximum(bound, self.translation_step_factor * inertial)
                self.last_diagnostics.update(
                    {
                        "learned_centroid_target": c_t.detach().clone(),
                        "learned_translation": batch.last_translation.detach().clone(),
                        "learned_correction_norm": step_used.clone(),  # one value per cell, as in QueryOutput.step
                        "physical_correction": correction.clone(),
                        "physical_correction_norm": correction.norm(dim=-1),
                        "translation_step_max": self.translation_step_max,
                        "translation_step_factor": self.translation_step_factor,
                        "effective_trust_bound": bound,
                    }
                )
            cand = cand + correction[batch.corner_obj]
            d = cand - x
            self.last_diagnostics["residual_after_correction"] = translation_residual(batch, cand)
        scene_accepted, rejected_nonfinite = None, False
        if self.bounded_proposal_check:
            # One scene-wide decision. The helper keeps physical anchors and the
            # lagged comparison data fixed. It returns actual accepted coordinates.
            started = time.perf_counter()
            checked = check_proposal(batch, x, cand)
            cand = checked.candidate
            d = cand - x
            scene_accepted = checked.accepted
            rejected_nonfinite = any("nonfinite" in reason for trial in checked.trials for reason in trial.reasons)
            self.last_diagnostics["proposal_check"] = {
                "accepted": checked.accepted,
                "accepted_scale": checked.accepted_scale,
                "objective_before": checked.objective_before,
                "objective_after": checked.objective_after,
                "trials": [asdict(trial) for trial in checked.trials],
                "failure_reason": checked.failure_reason,
                "seconds": time.perf_counter() - started,
            }
        if scene_accepted is False:
            E_after, gX_after = batch.E.detach().clone(), batch.gX.detach().clone()
        else:
            E_after, gX_after = physics.energy_and_grad(batch, cand)
        if scene_accepted is True and not bool(torch.isfinite(E_after).all() & torch.isfinite(gX_after).all()):
            scene_accepted, rejected_nonfinite = False, True
            diagnostic = self.last_diagnostics["proposal_check"]
            diagnostic["accepted"] = False
            diagnostic["failure_reason"] = "nonfinite_accepted_native_derivatives"
            diagnostic["trials"].append(
                {
                    "scale": checked.accepted_scale,
                    "objective": checked.objective_after,
                    "reasons": ("nonfinite_accepted_native_derivatives",),
                }
            )
        achieved = hx.modes(d.detach()[batch.cells], batch.hc)
        return QueryOutput(
            E_before=batch.E,
            E_after=E_after,
            gX_after=gX_after,
            cand_after=cand,
            dm_world=achieved,
            g_world=g_m.detach(),
            residual=physics.residual(batch.gX, batch),
            inverted=physics.inverted_cells(F_c.detach(), batch),
            step=step_used,
            picard_constant=picard,
            scene_accepted=scene_accepted,
            rejected_nonfinite=rejected_nonfinite,
            proposed_modes=dm_world,
            centroid_target=c_t,
        )

    def learned_centroid_target(
        self, batch, x: Tensor, out, *, diagnostics: dict | None = None
    ) -> tuple[Tensor, Tensor]:
        """(c_t [O,3], Picard constant [O]) of the free objects from the learned head (v7, spec section 13).

        `global_translation.GlobalTranslation` reads cell embeddings and their kinematics in the body frame
        (`translation_features`) and emits one raw vector per body. Which cells: `translation_cells` "contact" (v7:
        the cells that hold contact tokens, `contact_cells`; bodies without contact cells get raw = 0 exactly) or
        "all" (every cell of the batch, `all_cells`; Anka, 2026-10-13: the translation depends on the body's whole
        inertia and stiffness, so every body with cells gets a read-out). Pinned bodies get raw = 0 exactly in both.
        The meaning of raw follows
        `translation_mode`:
          "absolute": raw [O,3] in the body frame; the bounded increment t = R_ref raw / sqrt(1 + |raw|^2) x cap,
                      cap = translation_cap_factor x the per-cell step cap, and c_t = c(x_k) + t. A body in free
                      flight keeps the inertial target exactly (the fusion completed c(x_k) to it). The Picard
                      constant is that of `contact.active_stiffness` at x_k.
          "lognorm":  raw [O,4] in the body frame (Anka, 2026-10-14, no cap); the increment t = R_ref exp(raw[3])
                      raw[:3] / sqrt(|raw[:3]|^2 + eps^2), length exp(raw[3]) once the direction grows past eps and
                      0 at the zero-initialised read-out, and c_t = c(x_k) + t. Picard constant as in "absolute".
          "scaled":   raw [O,1]; s = translation_scale_max x sigmoid(raw) in (0, translation_scale_max) scales the
                      Newton displacement dc = c_newton - c(x_k) of `centroid_target` (implicit contact, trust
                      region, coupled body pairs): c_t = c(x_k) + s dc, written as c_newton + (s - 1) dc so that
                      s = 1 (the zero read-out at the default range) is the Newton step bitwise. dc = 0 for pinned
                      bodies and at rest, so no value of s moves them. The Picard constant is the Newton step's.
        Differentiable in the head's parameters through the fusion's centroid completion (the kinematics and the
        Newton step are detached). Writes the Picard constant into `batch.picard_constant`. The contact-cell set has
        a data-dependent shape, so this path synchronises with the host (no CUDA-graph capture, as before).

        Diagnostic (2026-10-08): the applied shift c_t - c(x_k) [O,3] (world cells; t in "absolute" mode, s dc in
        "scaled" mode; zero for pinned bodies, and in "absolute" mode for bodies without contact cells) is kept
        detached as `batch.last_translation` (a tensor rebind, no host synchronisation), the source of
        `physics.resting_translation_bias`, so the resting-body diagnostic measures both modes.
        If supplied, `diagnostics` receives the translation residual at x without another contact-force pass."""
        net = _unwrap(self.net)
        module = net.translation
        scaled = self.translation_mode == "scaled"
        with torch.no_grad():
            xd = x.detach()
            F_con = contact.contact_force(batch, xd)
            if diagnostics is not None:
                diagnostics["residual_before_query"] = translation_residual(batch, xd, F_con)
            M_tot = physics.total_mass(batch)
            c_x = physics.centroid(batch, xd)
            c_rig = batch.c_n + batch.cdot_n + batch.material.g + F_con / M_tot[:, None]
            if scaled:
                c_newton, picard = self._newton_centroid_target(batch, xd, c_x, c_rig, M_tot)
                dc = c_newton - c_x  # zero on the pinned objects (their target is c_x) and for a body at rest
            else:
                ke_sum, _ = contact.active_stiffness(batch, xd)
                picard = (ke_sum / M_tot).masked_fill(~batch.free_objects, 0.0)
            if self.translation_cells == "all":  # every cell, static shape (Anka, 2026-10-13)
                cells, cell_body, counts = all_cells(batch.pairs, batch.cell_obj)
            else:  # v7: the cells holding a contact token (data-dependent shape, host synchronisation)
                cells, cell_body, counts = contact_cells(batch.pairs, batch.cell_obj)
            kin, body_kin = translation_features(batch, xd, cells, cell_body, counts, c_x, c_rig, picard, M_tot)
            batch.picard_constant.copy_(picard)
        hidden = out.hidden[cells]
        raw = module(hidden, kin, cell_body, body_kin, batch.free_objects)  # [O, width of the mode (+1)] body frame
        norm_column = bool(getattr(module, "norm_column", False))
        width = READOUT_WIDTHS[self.translation_mode] + int(norm_column)
        if raw.shape[-1] != width:
            raise ValueError(
                f"the translation head's read-out has width {raw.shape[-1]} but translation_mode "
                f"{self.translation_mode!r} needs {width}: build the network with the same translation_mode and "
                "global_norm_source (network.Net.from_config)"
            )
        if norm_column:  # the body's log correction norm (Anka, 2026-10-14; `query` applies it to the field)
            out.log_norm = raw[:, -1]
            raw = raw[:, :-1]
        if scaled:
            s = self.translation_scale_max * torch.sigmoid(raw)  # [O,1], in (0, translation_scale_max)
            batch.last_translation = (s * dc).detach().masked_fill(~batch.free_objects[:, None], 0.0)
            return c_newton + (s - 1.0) * dc, picard
        if self.translation_mode == "lognorm":
            # Anka, 2026-10-14, no cap: direction raw[:, :3] normalised to length 1 (0 at the zero start), length
            # exp(raw[:, 3]), positive and unbounded
            d = raw[:, :3]
            direction = d / torch.sqrt((d * d).sum(-1, keepdim=True) + LOGNORM_DIRECTION_EPS * LOGNORM_DIRECTION_EPS)
            t_body = torch.exp(raw[:, 3:4]) * direction
        else:
            cap = self.translation_cap_factor * net.step_cap.to(raw.dtype)
            t_body = raw / torch.sqrt(1.0 + (raw * raw).sum(-1, keepdim=True)) * cap
        t_world = torch.einsum("oab,ob->oa", batch.R_ref.to(raw.dtype), t_body)
        shift = t_world.masked_fill(~batch.free_objects[:, None], 0.0)
        c_t = c_x + shift
        batch.last_translation = shift.detach()
        return c_t, picard

    @torch.no_grad()
    def centroid_target(self, batch, x: Tensor, *, diagnostics: dict | None = None) -> tuple[Tensor, Tensor]:
        """(c_t [O,3], Picard constant [O]) at the candidate x for the unpinned objects (pinned objects get their
        own centroid, which `fuse` ignores). Picard: c_rig(x_k) of eq. 7.11. Implicit contact: the Newton step on
        the centroid, c(x_k) + dc with (M_tot I + sum_active ke n n^T) dc = -r_tr(c(x_k)), eq. 7.15; with body pairs
        (`batch.body_contact`) the Newton step is taken jointly on all free bodies' centroids with the coupled
        translational contact Hessian (a 3O x 3O dense solve; `contact.translation_hessian`). Detached; the
        Picard constant sum_active ke / M_tot (7.13) is also written into `batch.picard_constant`.
        If supplied, `diagnostics` receives the translation residual at x without another contact-force pass."""
        x = x.detach()
        F_con = contact.contact_force(batch, x)
        if diagnostics is not None:
            diagnostics["residual_after_shape"] = translation_residual(batch, x, F_con)
        M_tot = physics.total_mass(batch)
        c_x = physics.centroid(batch, x)
        c_rig = batch.c_n + batch.cdot_n + batch.material.g + F_con / M_tot[:, None]
        return self._newton_centroid_target(batch, x, c_x, c_rig, M_tot)

    @torch.no_grad()
    def _newton_centroid_target(
        self, batch, x: Tensor, c_x: Tensor, c_rig: Tensor, M_tot: Tensor
    ) -> tuple[Tensor, Tensor]:
        """The step of `centroid_target` from the centroid c_x, the rigid target c_rig (7.11) and the total masses at
        the detached candidate x: the Picard target or the Newton step with its trust region, pinned objects at
        c_x, the Picard constant written into `batch.picard_constant`. Shared with `learned_centroid_target`, which
        computes the contact force once for the head's kinematics and for this step."""
        free = batch.free_objects
        coupled_bodies = batch.body_contact and batch.O > 1
        if coupled_bodies:
            ke_sum, J = contact.translation_hessian(batch, x)
        else:
            ke_sum, H = contact.active_stiffness(batch, x)
        if self.translation == "picard":
            c_t = c_rig
        elif coupled_bodies:
            # body pairs couple the bodies' translations: one Newton step on all centroids with the full
            # translational contact Hessian (contact.translation_hessian), bodies that are not free held fixed
            r_tr = M_tot[:, None] * (c_x - c_rig)
            r_tr = r_tr.masked_fill(~free[:, None], 0.0)
            O = batch.O
            coupled = (free[:, None] & free[None, :])[:, :, None, None]
            J = torch.where(coupled, J, torch.zeros_like(J))
            eye3 = torch.eye(3, dtype=x.dtype, device=x.device)
            J = J + (torch.eye(O, dtype=x.dtype, device=x.device) * M_tot[:, None])[:, :, None, None] * eye3
            dc, _ = torch.linalg.solve_ex(J.permute(0, 2, 1, 3).reshape(3 * O, 3 * O), r_tr.reshape(3 * O, 1))
            c_t = c_x - dc.view(O, 3)
        else:
            r_tr = M_tot[:, None] * (c_x - c_rig)  # eq. 7.14 at c(x_k)
            A = M_tot[:, None, None] * torch.eye(3, dtype=x.dtype, device=x.device)[None] + H
            c_t = c_x - _solve3(A, r_tr)
        if (
            self.translation_step_max > 0.0
        ):  # trust region (see __init__): a clamp, identity below the bound, rescaled to it above
            dc_t = c_t - c_x
            norm = dc_t.norm(dim=-1, keepdim=True)
            bound = torch.full_like(norm, self.translation_step_max)
            if self.translation_step_factor > 0.0:  # the bound follows the body's inertial motion in the step
                inertial = (batch.cdot_n + batch.material.g).norm(dim=-1, keepdim=True)
                bound = torch.maximum(bound, self.translation_step_factor * inertial)
            c_t = c_x + dc_t * torch.clamp(bound / norm.clamp_min(1e-30), max=1.0)
        c_t = torch.where(free[:, None], c_t, c_x)
        picard = (ke_sum / M_tot).masked_fill(~free, 0.0)
        batch.picard_constant.copy_(picard)
        return c_t, picard

    # ----------------------------------------------------------------- commit
    @torch.no_grad()
    def commit(self, batch, out: QueryOutput) -> None:
        """Make the query's candidate the batch state. An object whose energy after the query is not finite (NaN or
        inf: an inverted or exploded candidate) rejects the query: its candidate, energy, gradient and history stay
        those of the previous query and `batch.rejected` counts it (Anka, 2026-10-14, with the removal of the step
        caps: the validity check replaces the bound). torch.where, not a branch: no host synchronisation."""
        if out.scene_accepted is not None:
            # S0 preserves the whole scene and all history on failure. A successful
            # query stores its actual accepted transition with the trained input-
            # gradient history meaning. Native derivatives were refreshed there.
            finite = bool(
                torch.isfinite(out.E_after).all()
                & torch.isfinite(out.gX_after).all()
                & torch.isfinite(out.cand_after).all()
            )
            if not out.scene_accepted or not finite:
                batch.rejected += int(out.rejected_nonfinite or not finite)
                if not finite:
                    out.scene_accepted, out.rejected_nonfinite = False, True
                    self.last_diagnostics["proposal_check"]["accepted"] = False
                    self.last_diagnostics["proposal_check"]["failure_reason"] = (
                        "nonfinite_commit_candidate_or_derivatives"
                    )
                return
            batch.rejected += int(out.rejected_nonfinite)
        keep = ~torch.isfinite(out.E_after)  # [O]
        rows, cells = keep[batch.corner_obj][:, None], keep[batch.cell_obj][:, None, None]
        batch.x.copy_(torch.where(rows, batch.x, out.cand_after.detach()))
        batch.E.copy_(torch.where(keep, batch.E, out.E_after.detach()))
        batch.gX.copy_(torch.where(rows, batch.gX, out.gX_after))
        batch.hist_grad.copy_(torch.where(cells, batch.hist_grad, out.g_world))
        batch.hist_update.copy_(torch.where(cells, batch.hist_update, out.dm_world))
        batch.hist_valid.fill_(True)
        batch.rejected += keep

    # ---------------------------------------------------------------- prepare
    @torch.no_grad()
    def prepare(self, batch, sel: Tensor, gens=None, perturb: Tensor | None = None) -> None:
        """Start of a physical step for the objects in `sel` [O] bool: Y, step-constant modes and damping anchor,
        candidate (inertial or perturbed), detection, the one fresh energy pass. `gens`: the candidate-noise
        stream, a list of per-object generators (body mode: one object at a time, a host synchronisation per
        object) or ONE generator for the whole batch (v5 scenes: `_perturb_batched`, every grid group in one call,
        no host synchronisation; the draw order is the batch's group order, then per group the use flags, the
        RMS values and the octaves of all its objects)."""
        rows = sel[batch.corner_obj]
        Y = batch.X + batch.V + batch.material.g[batch.corner_obj]
        batch.Y = torch.where(batch.pinned[:, None], batch.X, Y)
        batch.m_Y = hx.modes(batch.Y[batch.cells], batch.hc)
        m_prev, _F_prev = physics.modes_and_center(batch.X, batch)
        batch.m_prev = m_prev
        F_prev_q = hx.gauss_deformation(batch.X[batch.cells], batch.hc)
        batch.C_prev = hx.mat3_tn(F_prev_q, F_prev_q)
        batch.R_ref = reference_rotation(batch.X, batch.ref_corners)
        batch.c_n = physics.centroid(batch, batch.X)  # step constants of the free-body centroid target (7.11)
        batch.cdot_n = physics.centroid(batch, batch.V)
        cand = batch.Y.clone()
        if self.aug is not None and isinstance(gens, torch.Generator):
            self._perturb_batched(batch, sel, cand, gens, perturb)
        elif self.aug is not None and gens is not None:
            for o in sel.nonzero().flatten().tolist():
                gen = gens[o]
                use_noise = (
                    perturb[o].item()
                    if perturb is not None
                    else (torch.rand((), generator=gen, device=gen.device).item() < self.noise_prob)
                )
                if use_noise:
                    lo, hi = self.noise_range
                    rng = torch.rand((), generator=gen, device=gen.device).item()
                    sl = slice(int(batch.corner_off[o]), int(batch.corner_off[o + 1]))
                    grid = batch.grids[o]
                    noise = self.aug.candidate_noise(grid, gen, lo + rng * (hi - lo), lo + rng * (hi - lo))
                    noise = noise.to(cand.dtype)  # the float32 field; exact cast, the add below did it implicitly
                    if grid.pinned.numel() == 0:
                        # a free body's candidate keeps the inertial centroid c(Y) = c_n + cdot_n + g (7.6): remove
                        # the mass-weighted mean of the noise (rho is one value per object, so the lumped masses weight)
                        w = grid.mass.to(noise.dtype)
                        noise = noise - (w[:, None] * noise).sum(0) / w.sum()
                    cand[sl] += noise
        batch.x = torch.where(rows[:, None], cand, batch.x)
        batch.pairs = contact.detect(batch, batch.X, batch.V, capacity=self.pair_capacity)
        E, gX = physics.energy_and_grad(batch, batch.x)
        batch.E, batch.gX = E, gX
        if batch.any_free:
            self._check_picard(batch)

    def _perturb_batched(self, batch, sel: Tensor, cand: Tensor, gen: torch.Generator, perturb: Tensor | None) -> None:
        """Candidate noise for the selected objects of the whole batch in a handful of launches (`prepare`): per
        object a use flag (probability `noise_prob`, or `perturb`) and an RMS U(noise_range), then the multiscale
        fields of all objects from the one generator (`Augmenter.candidate_noise_all`); a free body's noise loses
        its mass-weighted mean so the candidate keeps the inertial centroid (7.6). In place on `cand`."""
        lo, hi = self.noise_range
        dev, O = gen.device, batch.O
        use = torch.rand(O, generator=gen, device=dev) < self.noise_prob
        rng = torch.rand(O, generator=gen, device=dev)
        if perturb is not None:
            use = perturb.to(dev)
        rms = lo + rng * (hi - lo)
        noise = self.aug.candidate_noise_all(batch, gen, rms).to(device=cand.device, dtype=cand.dtype)
        obj = batch.corner_obj
        m = batch.mass.to(noise.dtype)  # rho is one value per object: the lumped masses weight the mean
        mean = torch.zeros(O, 3, dtype=noise.dtype, device=cand.device).index_add_(0, obj, m[:, None] * noise)
        mean = mean / torch.zeros(O, dtype=noise.dtype, device=cand.device).index_add_(0, obj, m)[:, None]
        noise = torch.where(batch.free_objects[obj, None], noise - mean[obj], noise)
        active = (use.to(cand.device) & sel)[obj, None].to(noise.dtype)
        cand.add_(noise * active)

    def _check_picard(self, batch) -> None:
        """The Picard constant sum_active ke / M_tot (7.13) at the step's candidate, into `batch.picard_constant`;
        with `translation="picard"` one warning per object slot the first time it exceeds 1 (the rigid target of
        7.11 then does not contract on its own; `translation="implicit_contact"` removes the condition, Proposition
        7.2, so no warning: a v5 scene of 150 bodies exceeds 1 on many of them at every landing). One host sync per
        prepare, only for batches with free bodies and the Picard translation."""
        ke_sum, _ = contact.active_stiffness(batch, batch.x)
        picard = (ke_sum / physics.total_mass(batch)).masked_fill(~batch.free_objects, 0.0)
        batch.picard_constant.copy_(picard)
        if self.translation != "picard":
            return
        if self._picard_warned is None or self._picard_warned.shape != picard.shape:
            self._picard_warned = torch.zeros_like(batch.free_objects)
        bad = (picard > 1.0) & ~self._picard_warned
        if bool(bad.any()):
            for o, value in zip(bad.nonzero().flatten().tolist(), picard[bad].tolist(), strict=True):
                warnings.warn(
                    f"Step: object {o} has Picard constant {value:.3g} > 1 (sum of active contact stiffness over "
                    f"the total mass, derivation eq. 7.13): the rigid centroid target (translation='picard') does "
                    f"not contract; consider translation='implicit_contact'",
                    stacklevel=3,
                )
            self._picard_warned |= bad

    # ---------------------------------------------------------------- advance
    @torch.no_grad()
    def advance(
        self,
        batch,
        sel: Tensor,
        gens=None,
        prescribed: Tensor | None = None,
        prescribed_velocity: Tensor | None = None,
    ) -> None:
        """After K queries: the candidate becomes the new position, V = X - X_prev (dt = 1), then prepare."""
        rows = sel[batch.corner_obj][:, None]
        X_new = torch.where(rows, batch.x, batch.X)
        X_prev_new = torch.where(rows, batch.X, batch.X_prev)
        V_new = torch.where(rows, X_new - X_prev_new, batch.V)
        pin = batch.pinned[:, None] & rows
        if prescribed is not None:
            X_new = torch.where(pin, prescribed, X_new)
        V_new = torch.where(
            pin, prescribed_velocity if prescribed_velocity is not None else torch.zeros_like(V_new), V_new
        )
        batch.X, batch.X_prev, batch.V = X_new, X_prev_new, V_new
        batch.x = torch.where(pin, X_new, batch.x)
        self.prepare(batch, sel, gens)
