# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The learned translation head of the free bodies (design chapter 5, 5.5 and 5.6; ported from
``experiments.lido.global_translation``, the "lognorm" read-out on all cells).

The 21-value cell representation excludes the rigid translation of a body; this module reads it out of the final
cell embeddings and the kinematic state of every cell and body: token_c = LayerNorm(W_h hidden_c + W_k kin_c), M
slot queries per body pool its tokens by a segment softmax, L pre-LayerNorm transformer layers run over the slots of
all bodies with a learned same-body score bias, and one query per body reads the slots out; a zero-initialised Linear
emits the raw direction (3 columns), the log of the increment's length (bias log(`log_norm_start`)) and, with
`norm_column`, the log of the body's correction norm.

Two things differ from the legacy module, both decided in review round 1 of PR #10. Every body has cells, so the
bodies are not compacted through ``nonzero``: the slot layout is static and the forward can be captured (decision
82). A batch spans W independent Newton worlds, where today's batch is one scene: the slot layers and the read-out
attend within a world only, through the masks of :func:`translation_segments`, which ``bind`` builds once (decision
78). On one world the module computes what the legacy one computes.

Layouts of the kinematic inputs (the body frame R_ref of every body, normalised units):

    kin [C, 18]: cell centre - body centroid, cell velocity, cell inertial residual x - Y, body centroid velocity,
                 c_rig - c_x, log1p(sum ke / M), log(M), log1p(contact tokens of the cell)
    body_kin [B, 9]: body centroid velocity, c_rig - c_x, log1p(sum ke / M), log(M), log1p(cells of the body)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

Tensor = torch.Tensor

KIN_WIDTH = 18
BODY_KIN_WIDTH = 9
NEG = -1e30  # masked attention score (the package's convention)
READOUT_WIDTH = 4  # direction (3) and log length (1) of the "lognorm" read-out


def zero_init(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def mlp2(n_in: int, n_hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.SiLU(), nn.Linear(n_hidden, n_out))


@dataclass
class Segments:
    """The static attention masks of a model (built once by ``translation_segments``): S = B x M slot tokens."""

    slot_body: Tensor  # [S] body of every slot
    same: Tensor  # [S, S] bool: two slots of one body
    other_world: Tensor  # [S, S] bool: two slots of different worlds (masked)
    read_same: Tensor  # [B, S] bool: the body's own slots
    read_other: Tensor  # [B, S] bool: slots of another world (masked)


def translation_segments(body_world: Tensor, slots_per_body: int) -> Segments:
    """The masks of the per-world attention for `body_world` [B] int64 and M slots per body."""
    B = int(body_world.shape[0])
    dev = body_world.device
    slot_body = torch.arange(B, device=dev).repeat_interleave(int(slots_per_body))  # [S]
    slot_world = body_world[slot_body]
    same = slot_body[:, None] == slot_body[None, :]
    other_world = slot_world[:, None] != slot_world[None, :]
    read_same = torch.arange(B, device=dev)[:, None] == slot_body[None, :]
    read_other = body_world[:, None] != slot_world[None, :]
    return Segments(slot_body=slot_body, same=same, other_world=other_world, read_same=read_same, read_other=read_other)


def segment_attention_pool(q: Tensor, k: Tensor, v: Tensor, seg: Tensor) -> Tensor:
    """Softmax attention of the M queries of each segment over the keys and values of that segment: q [B,M,H,D],
    k and v [N,H,D], seg [N] -> [B,M,H,D]. Index based (scores [N,M,H] by gathering each key's own segment queries,
    scatter max and scatter sum per segment), so no [N,N] matrix exists. The max shift is detached."""
    B, M, H, D = q.shape
    N = k.shape[0]
    score = (q[seg] * k[:, None]).sum(-1) / math.sqrt(D)  # [N, M, H]
    idx = seg[:, None, None].expand(N, M, H)
    mx = torch.full((B, M, H), NEG, dtype=score.dtype, device=score.device)
    mx = mx.scatter_reduce(0, idx, score.detach(), "amax")
    w = (score - mx[seg]).exp()
    den = torch.zeros(B, M, H, dtype=w.dtype, device=w.device).index_add_(0, seg, w)
    w = w / den[seg]
    out = torch.zeros(B, M, H, D, dtype=v.dtype, device=v.device)
    return out.index_add_(0, seg, w[..., None] * v[:, None])


def dense_attention(q: Tensor, k: Tensor, v: Tensor, bias: Tensor) -> Tensor:
    """Multi-head softmax attention with an additive score bias: q [Nq,H,D], k and v [Nk,H,D], bias [Nq,Nk] shared
    by the heads -> [Nq,H,D]. Dense: for the slot tokens only."""
    out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=bias[None])
    return out.transpose(0, 1)


class SlotLayer(nn.Module):
    """Pre-LayerNorm transformer layer over the slot tokens: dense multi-head attention with the learned same-body
    bias and the other-world mask, then the 4W FFN."""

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

    def forward(self, x: Tensor, same: Tensor, other_world: Tensor) -> Tensor:
        N = x.shape[0]
        q, k, v = self.qkv(self.attention_norm(x)).view(N, 3, self.heads, -1).unbind(1)
        bias = self.same_body_bias * same.to(x.dtype) + NEG * other_world.to(x.dtype)
        msg = dense_attention(q, k, v, bias)
        x = x + self.out_projection(msg.reshape(N, -1))
        return x + self.ffn(self.ffn_norm(x))


class GlobalTranslation(nn.Module):
    """Raw "lognorm" read-out per body [B, 4] (+1 with `norm_column`) in the body frame: the direction (columns
    0-2, normalised by the caller), the log of the increment's length (column 3), the log of the body's correction
    norm (column 4, `global_norm_source` "translation"). The translation columns are zero for non-free bodies."""

    def __init__(
        self,
        width: int = 192,
        heads: int = 6,
        slots_per_body: int = 8,
        layers: int = 2,
        kin_width: int = KIN_WIDTH,
        body_kin_width: int = BODY_KIN_WIDTH,
        log_norm_start: float = 0.005,
        norm_column: bool = False,
    ):
        super().__init__()
        assert width % heads == 0
        if log_norm_start <= 0.0:
            raise ValueError(f"log_norm_start must be > 0 (cells), got {log_norm_start}")
        self.width = width
        self.heads = heads
        self.slots_per_body = int(slots_per_body)
        self.log_norm_start = float(log_norm_start)
        self.norm_column = bool(norm_column)
        self.readout_width = READOUT_WIDTH + int(self.norm_column)
        # 1. tokens
        self.hidden_projection = nn.Linear(width, width)
        self.kin_projection = nn.Linear(kin_width, width)
        self.token_norm = nn.LayerNorm(width)
        # 2. slot pooling: unit-variance slot queries, the scale of a LayerNorm output
        self.slot_query = nn.Parameter(torch.randn(self.slots_per_body, width))
        self.slot_body = nn.Linear(body_kin_width, width)
        self.pool_kv = nn.Linear(width, 2 * width)
        self.pool_out = nn.Linear(width, width)
        # 3. layers over the slots
        self.layers = nn.ModuleList([SlotLayer(width, heads) for _ in range(int(layers))])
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
        """The read-out at construction: zero weights and bias, the length column's bias log(`log_norm_start`) (and
        the norm column's), so the module returns the zero increment until it is trained."""
        with torch.no_grad():
            zero_init(self.head)
            self.head.bias[3] = math.log(self.log_norm_start)
            if self.norm_column:
                self.head.bias[-1] = math.log(self.log_norm_start)

    def forward(
        self, hidden: Tensor, kin: Tensor, hex_body: Tensor, body_kin: Tensor, free: Tensor, segments: Segments
    ) -> Tensor:
        """`hidden` [C,W] the final cell embeddings, `kin` [C,18], `hex_body` [C] the body of every cell, `body_kin`
        [B,9], `free` [B] bool, `segments` the model's masks -> [B, 4 (+1)]. Static shapes: every body has cells."""
        B = body_kin.shape[0]
        C = hidden.shape[0]
        M, H, W = self.slots_per_body, self.heads, self.width
        # 1. tokens
        t = self.token_norm(self.hidden_projection(hidden) + self.kin_projection(kin))  # [C, W]
        # 2. slot pooling within each body
        slot_q = self.slot_query[None] + self.slot_body(body_kin)[:, None]  # [B, M, W]
        k, v = self.pool_kv(t).view(C, 2, H, -1).unbind(1)
        pooled = segment_attention_pool(slot_q.view(B, M, H, -1), k, v, hex_body)  # [B, M, H, D]
        x = (slot_q + self.pool_out(pooled.reshape(B, M, W))).reshape(B * M, W)
        # 3. layers over the slots of the world, same-body bias
        for layer in self.layers:
            x = layer(x, segments.same, segments.other_world)
        # 4. read-out, one query per body over the slots of its world
        read_q = self.read_query[None] + self.read_body(body_kin)  # [B, W]
        k, v = self.read_kv(self.read_norm(x)).view(B * M, 2, H, -1).unbind(1)
        bias = self.read_same_bias * segments.read_same.to(x.dtype) + NEG * segments.read_other.to(x.dtype)
        msg = dense_attention(read_q.view(B, H, -1), k, v, bias)
        r = read_q + self.read_out(msg.reshape(B, W))
        raw = self.head(self.output_norm(r))  # [B, R]
        translation = torch.where(free[:, None], raw[:, :READOUT_WIDTH], torch.zeros_like(raw[:, :READOUT_WIDTH]))
        return torch.cat([translation, raw[:, READOUT_WIDTH:]], -1) if self.norm_column else translation
