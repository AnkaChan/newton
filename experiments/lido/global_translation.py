# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Learned global translation of the free bodies (design spec section 13, v7).

Physics. The 21-value cell representation of the method deliberately excludes the rigid translation of a body;
up to v6 the translation was the one degree of freedom still produced by a hand-written Newton iteration on the
translational contact Hessian (eq. 7.15), and that iteration is what breaks in the stiff-contact regime (section
13, "Why"): the active set of the one-sided penalty flips between the queries, the step saturates the trust
region and the crushed contact surface inverts. v7 removes the iteration and lets the network produce the
translation as a read-out of the element embeddings: the final cell embeddings of the cells that hold at least
one valid contact token, together with the kinematic state of the cell and of its body, attend within the body
and then across bodies, and one query per body emits the body's translation increment for the query. The
increment enters the fusion where the centroid target entered before; the caller rotates it to world axes and
applies the per-query step cap (the method's own bounding device). A body without contact cells gets no read-out
and its centroid follows the inertial target c_rig exactly, so this module returns exactly zero for it, as it
does for pinned (non-free) bodies.

Units and frames. Everything inside a body is in the normalised units of the method (h = mu = dt = 1); every
vector fed to the network is expressed in the body's frozen frame R_ref (batch.R_ref[o]), so the output is a
body-frame vector. The integrator computes the kinematic inputs (`features` is not involved); their layouts:

    kin [Cc, 18], one row per contact cell, body frame:
        [0:3]   cell centre minus body centroid
        [3:6]   cell velocity
        [6:9]   cell inertial residual x - Y
        [9:12]  body centroid velocity
        [12:15] c_rig - c_x (inertial centroid target minus current centroid)
        [15]    log1p(sum ke / M) (contact stiffness over inertia per step, eq. 7.13)
        [16]    log(mass)
        [17]    log1p(number of valid contact tokens of the cell)
    body_kin [O, 9], one row per body, body frame:
        [0:3]   body centroid velocity
        [3:6]   c_rig - c_x
        [6]     log1p(sum ke / M)
        [7]     log(mass)
        [8]     log1p(number of contact cells)

Architecture (section 13 "Design", refined for memory: attention over all contact cells of a scene would form a
[Cc, Cc] matrix with Cc in the thousands at every query, so the cells are first pooled per body into M slots and
the dense attention runs over the O M slots, a few thousand at most):
  1. token_c = LayerNorm(W_h hidden_c + W_k kin_c), W the cell transformer's width.
  2. Slot pooling per body: M learned slot queries plus a linear map of body_kin attend to the body's own tokens
     with a segment softmax indexed by cell_obj (cost O(Cc M), no [Cc, Cc] matrix), giving slots [O, M, W]; the
     slot token is the query plus the projected attention output (a residual, as in a Perceiver).
  3. L pre-LayerNorm transformer layers over the slots of all bodies with contact, dense attention with a learned
     scalar bias b_same added where two slots belong to the same body, so a slot can tell its own body from the
     others: the coupling that the 3O x 3O solve provided explicitly becomes learned.
  4. Read-out: one query per body (a shared learned vector plus a linear map of body_kin) cross-attends to all
     slots with the same same-body bias; a zero-initialised Linear on the LayerNormed result emits the raw output
     of the mode (`READOUT_WIDTHS`): in "absolute" mode Linear(W, 3), the raw increment, so a fresh module leaves
     the fusion exactly as it was; in "scaled" mode (Anka, 2026-10-08) Linear(W, 1), the logit of the scalar that
     the integrator turns into the scale s of the exact Newton displacement (`Step.learned_centroid_target`), so a
     fresh module is the Newton step; in "lognorm" mode (Anka, 2026-10-14, no cap) Linear(W, 4), a direction
     (columns 0-2, normalised to length 1 by the integrator, 0 at the zero start) and the log of the increment's
     length (column 3, bias log(`log_norm_start`) at construction), so a fresh module leaves the fusion as it was
     and, once its direction grows, moves a body by `log_norm_start` cells per query. `reset_readout` returns the
     read-out to that construction state (a run that switches mode calls it after it loads its checkpoint).
Bodies without contact cells are compacted away before the slot pooling, so they are keys of no attention and
their outputs are zero; non-free bodies' outputs are zeroed at the end. With no contact cell at all the module
returns zeros plus 0 x the parameter sum, as `network.ContactEncoder` does (DDP needs every parameter used).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .network import mlp2, zero_init
from .structs import Pairs

Tensor = torch.Tensor

KIN_WIDTH = 18  # the kin layout of the module docstring
BODY_KIN_WIDTH = 9  # the body_kin layout of the module docstring
NEG = -1e30  # masked attention score (the package's convention, network.py)
# width of the read-out per translation mode (step 4 of the module docstring): the raw body-frame increment of the
# "absolute" mode, the scale logit of the "scaled" mode, direction plus log length of the "lognorm" mode; the keys
# are the values of config.translation_mode
READOUT_WIDTHS = {"absolute": 3, "scaled": 1, "lognorm": 4}


def all_cells(pairs: Pairs | None, cell_obj_all: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Every cell of the batch as the read-out's input (Anka, 2026-10-13): the translation of a body depends on its
    whole inertial and elastic state, so the head reads all cell embeddings, not only the contact cells. Returns
    (cells [C] = 0..C-1, bodies [C] = `cell_obj_all`, counts [C] the valid contact tokens of each cell, zero for
    most). The shape is static, so this path needs no host synchronisation."""
    C = cell_obj_all.shape[0]
    cells = torch.arange(C, device=cell_obj_all.device)
    if pairs is None or pairs.cell is None or pairs.cell.numel() == 0:
        return cells, cell_obj_all, torch.zeros(C, dtype=torch.long, device=cell_obj_all.device)
    counts = torch.bincount(pairs.cell[pairs.valid], minlength=C)
    return cells, cell_obj_all, counts


CELL_SETS = ("contact", "all")
"""`translation_cells`: which cells feed the learned translation, `contact_cells` or `all_cells`."""


def contact_cells(pairs: Pairs, cell_obj_all: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Cells that hold at least one valid contact token at this query: the element tokens of section 13.

    `pairs.cell` [Q] is every token's owning global cell and `pairs.valid` [Q] marks the real rows (padded rows of
    a capacity-layout Pairs carry False and are excluded); `cell_obj_all` [C] is the body of every cell of the
    batch. Returns (cells [Cc] unique global cell ids in ascending order, bodies [Cc] their body ids, counts [Cc]
    the number of valid tokens of each cell, the source of kin[:, 17]). The shape depends on the data, so this
    synchronises with the host: training path and uncaptured inference, not the CUDA-graph query.
    """
    cells, counts = torch.unique(pairs.cell[pairs.valid], return_counts=True)
    return cells, cell_obj_all[cells], counts


def segment_attention_pool(q: Tensor, k: Tensor, v: Tensor, seg: Tensor) -> Tensor:
    """Softmax attention of the M queries of each segment over the keys and values that belong to that segment.

    q [B, M, H, D], k and v [N, H, D], seg [N] the segment (0..B-1) of every key -> [B, M, H, D]. Index based:
    the scores [N, M, H] come from gathering each key's own segment queries, the softmax is a scatter max and a
    scatter sum over the keys of a segment, so the cost is O(N M H D) and no [N, N] matrix exists. Segments
    without keys return zero. The max shift is detached: a constant per segment does not change the softmax.
    """
    B, M, H, D = q.shape
    N = k.shape[0]
    score = (q[seg] * k[:, None]).sum(-1) / math.sqrt(D)  # [N, M, H]
    idx = seg[:, None, None].expand(N, M, H)
    mx = torch.full((B, M, H), NEG, dtype=score.dtype, device=score.device)
    mx = mx.scatter_reduce(0, idx, score.detach(), "amax")
    w = (score - mx[seg]).exp()  # the maximum of every segment maps to 1, so no denominator is zero
    den = torch.zeros(B, M, H, dtype=w.dtype, device=w.device).index_add_(0, seg, w)
    w = w / den[seg]
    out = torch.zeros(B, M, H, D, dtype=v.dtype, device=v.device)
    return out.index_add_(0, seg, w[..., None] * v[:, None])


def dense_attention(q: Tensor, k: Tensor, v: Tensor, bias: Tensor) -> Tensor:
    """Multi-head softmax attention with an additive score bias: q [Nq, H, D], k and v [Nk, H, D], bias [Nq, Nk]
    shared by the heads -> [Nq, H, D]. Dense: for the slot tokens only (a few thousand), never for the cells."""
    out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=bias[None])
    return out.transpose(0, 1)


class SlotLayer(nn.Module):
    """Pre-LayerNorm transformer layer over the slot tokens (step 3 of the module docstring): dense multi-head
    attention with the learned same-body bias, then the 4W FFN. `same` [N, N] bool marks slot pairs of one body."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out_projection = nn.Linear(width, width)
        self.same_body_bias = nn.Parameter(torch.zeros(()))
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = mlp2(width, 4 * width, width)

    def forward(self, x: Tensor, same: Tensor) -> Tensor:
        N = x.shape[0]
        q, k, v = self.qkv(self.attention_norm(x)).view(N, 3, self.heads, -1).unbind(1)
        msg = dense_attention(q, k, v, self.same_body_bias * same.to(x.dtype))
        x = x + self.out_projection(msg.reshape(N, -1))
        return x + self.ffn(self.ffn_norm(x))


class GlobalTranslation(nn.Module):
    """Raw read-out per body from the contact cells' embeddings (section 13): the body-frame translation increment
    [O, 3] in `mode="absolute"`, the scale logit [O, 1] in `mode="scaled"`, the raw direction and log length [O, 4]
    in `mode="lognorm"` (`READOUT_WIDTHS`); with `norm_column` one more column, the log of the body's correction
    norm (Anka, 2026-10-14; `Step.query` applies it when the network's `global_norm_source` is "translation").

    Inputs of `forward` (one device, the network dtype): `hidden` [Cc, W] the cell transformer's final embeddings
    of the contact cells (the rows `cells` of `contact_cells` taken from the output of the last layer), `kin`
    [Cc, kin_width] and `body_kin` [O, body_kin_width] in the layouts of the module docstring, `cell_obj` [Cc] the
    body of every contact cell, `free` [O] bool the bodies whose translation is predicted. Bodies without contact
    cells and non-free bodies return exactly zero. The caller (`Step.learned_centroid_target`) turns the raw output
    into the centroid target: in "absolute" mode it rotates it to world axes with R_ref and applies the per-query
    step cap, in "scaled" mode it maps it to the scale of the Newton displacement.
    """

    def __init__(
        self,
        width: int = 192,
        heads: int = 6,
        slots_per_body: int = 8,
        layers: int = 2,
        kin_width: int = KIN_WIDTH,
        body_kin_width: int = BODY_KIN_WIDTH,
        mode: str = "absolute",
        log_norm_start: float = 0.005,
        norm_column: bool = False,
    ):
        super().__init__()
        assert width % heads == 0
        if mode not in READOUT_WIDTHS:
            raise ValueError(f"mode must be one of {tuple(READOUT_WIDTHS)}, got {mode!r}")
        if log_norm_start <= 0.0:
            raise ValueError(f"log_norm_start must be > 0 (cells), got {log_norm_start}")
        self.width = width
        self.heads = heads
        self.slots_per_body = slots_per_body
        self.mode = mode
        self.log_norm_start = float(log_norm_start)  # "lognorm": the increment's length at the read-out's zero state
        # Anka, 2026-10-14 ("make the global step length a part of the translation net"): one more read-out column,
        # the log of the body's correction norm (network `global_norm_source` "translation"); not zeroed for pinned
        # bodies, whose cells still deform, and the head's bias for a body without tokens
        self.norm_column = bool(norm_column)
        self.readout_width = READOUT_WIDTHS[mode] + int(self.norm_column)
        # 1. tokens
        self.hidden_projection = nn.Linear(width, width)
        self.kin_projection = nn.Linear(kin_width, width)
        self.token_norm = nn.LayerNorm(width)
        # 2. slot pooling: unit-variance slot queries, the scale of a LayerNorm output, so the M slots differ
        self.slot_query = nn.Parameter(torch.randn(slots_per_body, width))
        self.slot_body = nn.Linear(body_kin_width, width)
        self.pool_kv = nn.Linear(width, 2 * width)
        self.pool_out = nn.Linear(width, width)
        # 3. global layers over the slots
        self.layers = nn.ModuleList([SlotLayer(width, heads) for _ in range(layers)])
        # 4. read-out
        self.read_query = nn.Parameter(torch.randn(width))
        self.read_body = nn.Linear(body_kin_width, width)
        self.read_norm = nn.LayerNorm(width)
        self.read_kv = nn.Linear(width, 2 * width)
        self.read_out = nn.Linear(width, width)
        self.read_same_bias = nn.Parameter(torch.zeros(()))
        self.output_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, self.readout_width)
        self.reset_readout()

    def reset_readout(self) -> None:
        """Set the read-out `head` (the final Linear) back to its state at construction and leave every other
        parameter: zero weights and bias, so the module returns exactly zero again until it is trained further;
        in "lognorm" mode the length column's bias is log(`log_norm_start`) (the direction columns are zero, so the
        increment is still zero). A run that switches `translation_mode` calls this after it loads its checkpoint
        (train.py), so "scaled" restarts at s = 1, the exact Newton step, and "absolute" and "lognorm" at t = 0."""
        with torch.no_grad():
            zero_init(self.head)
            if self.mode == "lognorm":
                self.head.bias[3] = math.log(self.log_norm_start)
            if self.norm_column:
                self.head.bias[-1] = math.log(self.log_norm_start)  # the correction norm of a fresh network

    def forward(self, hidden: Tensor, kin: Tensor, cell_obj: Tensor, body_kin: Tensor, free: Tensor) -> Tensor:
        O = body_kin.shape[0]
        Cc = hidden.shape[0]
        dtype, dev = hidden.dtype, hidden.device
        R = self.head.out_features  # READOUT_WIDTHS[mode], plus one with the norm column
        Rt = READOUT_WIDTHS[self.mode]  # the translation columns, zero for non-free bodies and bodies without tokens
        # the row of a body without tokens: zero translation; the head's bias for the norm column (the norm of a
        # fresh network, learned since)
        base = torch.zeros(R, dtype=dtype, device=dev)
        if self.norm_column:
            base = torch.cat([base[:-1], self.head.bias[-1:].to(dtype)])
        if Cc == 0:
            # no contact in this query: keep every parameter in the graph (DDP requires a gradient for each one)
            unused = sum(p.sum() for p in self.parameters()) * 0.0
            return base[None].expand(O, R) + unused
        M, H, W = self.slots_per_body, self.heads, self.width
        # bodies with contact cells, compacted: the only tokens of every attention below
        has_contact = torch.zeros(O, dtype=torch.bool, device=dev)
        has_contact[cell_obj] = True
        active = has_contact.nonzero().squeeze(1)  # [A] body ids
        A = active.numel()
        compact = torch.full((O,), -1, dtype=torch.long, device=dev)
        compact[active] = torch.arange(A, device=dev)
        seg = compact[cell_obj]  # [Cc] compact body of every token
        bk = body_kin[active]  # [A, body_kin_width]
        # 1. tokens
        t = self.token_norm(self.hidden_projection(hidden) + self.kin_projection(kin))  # [Cc, W]
        # 2. slot pooling within each body
        slot_q = self.slot_query[None] + self.slot_body(bk)[:, None]  # [A, M, W]
        k, v = self.pool_kv(t).view(Cc, 2, H, -1).unbind(1)
        pooled = segment_attention_pool(slot_q.view(A, M, H, -1), k, v, seg)  # [A, M, H, D]
        x = (slot_q + self.pool_out(pooled.reshape(A, M, W))).reshape(A * M, W)
        # 3. global layers over all slots, same-body bias
        slot_body = torch.arange(A, device=dev).repeat_interleave(M)  # [A M] compact body of every slot
        same = slot_body[:, None] == slot_body[None, :]
        for layer in self.layers:
            x = layer(x, same)
        # 4. read-out, one query per body
        read_q = self.read_query[None] + self.read_body(bk)  # [A, W]
        k, v = self.read_kv(self.read_norm(x)).view(A * M, 2, H, -1).unbind(1)
        same_read = torch.arange(A, device=dev)[:, None] == slot_body[None, :]  # [A, A M]
        msg = dense_attention(read_q.view(A, H, -1), k, v, self.read_same_bias * same_read.to(x.dtype))
        r = read_q + self.read_out(msg.reshape(A, W))
        raw = self.head(self.output_norm(r))  # [A, R]
        out = base[None].expand(O, R).clone().index_copy(0, active, raw)
        translation = torch.where(free[:, None], out[:, :Rt], torch.zeros_like(out[:, :Rt]))
        return torch.cat([translation, out[:, Rt:]], -1) if self.norm_column else translation
