# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""One radius-one graph transformer block with FiLM conditioning, the edge module and the contact encoder
(design spec 5). Attention runs over flat edge lists sorted by destination with CSR offsets.

Two edge modules produce the per-edge code e_ij that the layer turns into the score bias and the edge values
(`edge_module` in TrainConfig): "a02", the edge encoder on the 24 geometry values followed by the A02 update from
the hidden states inside the layer (the trained checkpoints), and "pair" (design record, section 10), one MLP
on the pair's current configuration in the receiver's frame, `PairEdge` below.

Parameter names and shapes of the a02 network mirror the v4 network so that its checkpoints load directly
(grid buffers aside).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .csr_attention import csr_attention_warp
from .features import CONTACT_WIDTH, EDGE_WIDTH, NODE_WIDTH, SENDER_WIDTH, TOKEN_WIDTH, unpack
from .hex import MODE_COUNT
from .structs import Features, NetOutput

Tensor = torch.Tensor

USE_WARP = (
    True  # CUDA tensors go through the Warp kernels of csr_attention.py; the torch path below stays the reference
)
EDGE_MODULES = ("a02", "pair")
CONTACT_FUSIONS = ("concat", "add")
CORRECTION_DIRECTIONS = ("squash", "unit", "global_norm", "cell_norm")
"""`Net.correction`: how the head's raw 21-vector becomes the correction (config `correction_direction`). "cell_norm"
(Anka, 2026-10-14): the "unit" direction per cell with a per-cell length exp(step head), no cap: the per-cell
counterpart of "global_norm"."""
UNIT_DIRECTION_EPS = 1e-3
"""The "unit" direction is raw / sqrt(|raw|^2 + eps^2): length 1 once |raw| >> eps, 0 at the zero-initialised start."""
UNIT_DIRECTION_STEP_BIAS = -5.3
"""Initial bias of the step head in the "unit" form: sigmoid(-5.3) = 0.005 of the step cap, a fresh network barely moves."""  # how the pooled collision vector joins the node features (Anka, 2026-10-09)
GLOBAL_NORM_EPS = 1e-3
"""The "global_norm" direction field is raw / sqrt(RMS_body(raw)^2 + eps^2): eps only keeps the zero start defined."""
GLOBAL_NORM_SOURCES = ("pooled", "translation", "query_slots")
"""Where the body's log norm comes from in the "global_norm" form: a linear head on the mean cell embedding of the
body (`Net.norm_head`), one more column of the translation module's read-out (Anka, 2026-10-14, a second arm), or
k learned query slots that attend over the body's cell embeddings, their outputs read by the linear head (Anka,
2026-10-15, "will it be better if it's also using query variables": query pooling without the translation module)."""


def zero_init(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def mlp2(n_in: int, n_hidden: int, n_out: int, zero_last: bool = False) -> nn.Sequential:
    """Two linears with a SiLU between (indices 0 and 2, as in the v4 state dict)."""
    last = nn.Linear(n_hidden, n_out)
    if zero_last:
        zero_init(last)
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.SiLU(), last)


def gather(x: Tensor, idx: Tensor) -> Tensor:
    """x[idx] along dim 0 with an index_add backward (advanced indexing backward sorts; this is 3x faster)."""
    return x.index_select(0, idx)


def csr_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    edges: Tensor,
    offsets: Tensor,
    score_bias: Tensor | None = None,
    val_add: Tensor | None = None,
    edge_code: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Softmax attention over a flat edge list [2,E] = (src, dst) sorted by dst with CSR offsets [R+1].

    q, k, v [R,H,D] -> messages [R,H,D]. This is the one attention primitive of the package (cell graph and
    contact tokens). On CUDA (and with USE_WARP) it dispatches to the Warp kernels; the torch body is the reference.
    With `edge_code` [E,Dc] (one vector per edge, the same for every head) it also returns the code aggregated with
    the attention weights, [R,H,Dc]: the layer's edge values are a shared linear map of the code, applied after the
    aggregation instead of per edge.
    """
    if USE_WARP and q.is_cuda:
        return csr_attention_warp(q, k, v, edges, offsets, score_bias, val_add, edge_code)
    src, dst = edges
    D = q.shape[-1]
    score = (gather(q, dst) * gather(k, src)).sum(-1) / math.sqrt(D)  # [E,H]
    val = gather(v, src)
    if score_bias is not None:
        score = score + score_bias
    if val_add is not None:
        val = val + val_add
    lengths = offsets[1:] - offsets[:-1]
    m = torch.segment_reduce(score, "max", lengths=lengths, initial=-1e30)
    w = (score - m.repeat_interleave(lengths, 0)).exp()
    den = torch.segment_reduce(w, "sum", lengths=lengths, initial=0.0).clamp_min(1e-12)
    w = w / den.repeat_interleave(lengths, 0)
    out = torch.segment_reduce(val * w[..., None], "sum", lengths=lengths, initial=0.0)
    if edge_code is None:
        return out
    agg = torch.segment_reduce(w[:, :, None] * edge_code[:, None, :], "sum", lengths=lengths, initial=0.0)
    return out, agg


def within_range_pairs(offsets: Tensor) -> tuple[Tensor, Tensor]:
    """All (src, dst) token pairs inside each cell's contiguous range, sorted by dst, with CSR offsets [Q+1]."""
    lengths = offsets[1:] - offsets[:-1]
    Q = int(offsets[-1])
    dev = offsets.device
    if Q == 0:
        return torch.zeros(2, 0, dtype=torch.long, device=dev), torch.zeros(1, dtype=torch.long, device=dev)
    tok_cell = torch.repeat_interleave(torch.arange(lengths.numel(), device=dev), lengths)
    n_tok = lengths[tok_cell]
    pair_offsets = torch.zeros(Q + 1, dtype=torch.long, device=dev)
    pair_offsets[1:] = n_tok.cumsum(0)
    total = int(pair_offsets[-1])
    dst = torch.repeat_interleave(torch.arange(Q, device=dev), n_tok)
    src = offsets[tok_cell][dst] + torch.arange(total, device=dev) - pair_offsets[dst]
    return torch.stack([src, dst]), pair_offsets


CONTACT_POOLINGS = ("meanmax", "query_slots")
"""How `ContactEncoder` pools a cell's tokens into its contact vector (config `contact_pooling`): "meanmax" the mean
and the max over the tokens (v1 to v8); "query_slots" k learned slot queries that attend to the tokens (Anka, 2026-10-14;
the pooling by multihead attention of the Set Transformer, as the translation module's slot queries do per body)."""


def query_slot_attention_pool(slots: Tensor, k: Tensor, v: Tensor, seg: Tensor, count: int, mask: Tensor | None = None):
    """Softmax attention of S learned slot queries, shared by every segment, over the keys of each segment.

    slots [S, H, D]; k and v [N, H, D]; seg [N] the segment (0..count-1) of every key; mask [N] bool marks the
    real keys (None: all real) -> [count, S, H, D]. The scores are one einsum (the slots do not depend on the
    segment, so no per-key gather of queries), the softmax is a scatter max and a scatter sum per segment, and the
    values are aggregated one slot at a time (N x H x D at most in memory). A segment without real keys returns
    the mean of its padded values; the caller zeroes it. The max shift is detached."""
    S, H, D = slots.shape
    N = k.shape[0]
    score = torch.einsum("shd,nhd->nsh", slots, k) / math.sqrt(D)  # [N, S, H]
    if mask is not None:
        score = score.masked_fill(~mask[:, None, None], -1e30)
    idx = seg[:, None, None].expand(N, S, H)
    mx = torch.full((count, S, H), -1e30, dtype=score.dtype, device=score.device)
    mx = mx.scatter_reduce(0, idx, score.detach(), "amax")
    w = (score - mx[seg]).exp()  # the maximum of every segment maps to 1, so no denominator is zero
    den = torch.zeros(count, S, H, dtype=w.dtype, device=w.device).index_add_(0, seg, w)
    w = w / den[seg]
    zeros = lambda: torch.zeros(count, H, D, dtype=v.dtype, device=v.device)  # noqa: E731
    return torch.stack([zeros().index_add_(0, seg, w[:, s, :, None] * v) for s in range(S)], 1)


class ContactEncoder(nn.Module):
    """tokens [Q,23] sorted by cell with token_offsets [C+1] -> [C,17]: 16 pooled channels (zero-init) + count / M.
    `pooling` "meanmax" or "query_slots" (`CONTACT_POOLINGS`); `query_slots` the number of learned query slots of the "query_slots" form."""

    def __init__(
        self, width: int = 64, heads: int = 2, tokens_per_cell: int = 24, pooling: str = "meanmax", query_slots: int = 4
    ):
        super().__init__()
        if pooling not in CONTACT_POOLINGS:
            raise ValueError(f"pooling must be one of {CONTACT_POOLINGS}, got {pooling!r}")
        if pooling == "query_slots" and int(query_slots) < 1:
            raise ValueError(f"query_slots must be at least 1, got {query_slots}")
        self.heads = heads
        self.pooling = pooling
        self.token_encoder = mlp2(TOKEN_WIDTH, width, width)
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out_projection = nn.Linear(width, width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = mlp2(width, 4 * width, width)
        if pooling == "query_slots":
            # Anka, 2026-10-14: k learned slot queries per cell (unit variance, the scale of a LayerNorm output)
            # attend to the cell's mixed tokens; their k outputs replace the mean and the max. The output projection
            # stays zero-initialised, so a fresh network's contact vector is zero as before
            self.query_slot_vectors = nn.Parameter(torch.randn(int(query_slots), width))
            self.query_slot_norm = nn.LayerNorm(width)
            self.query_slot_kv = nn.Linear(width, 2 * width)
            self.pool_projection = zero_init(nn.Linear(int(query_slots) * width, CONTACT_WIDTH - 1))
        else:
            self.pool_projection = zero_init(nn.Linear(2 * width, CONTACT_WIDTH - 1))
        self.scale = float(tokens_per_cell)

    def forward(
        self,
        tokens: Tensor,
        offsets: Tensor,
        valid: Tensor | None = None,
        cell: Tensor | None = None,
        attn: tuple | None = None,
    ) -> Tensor:
        """Compacted tokens: `offsets` is the per-cell CSR of the Q rows. Padded tokens (capacity layout, design
        spec 1b "CUDA graphs"): `valid` [Q] marks the real rows, `cell` [Q] is every row's owning cell and `attn`
        holds the precomputed within-cell (pairs, pair_offsets); padded rows get a -1e30 attention score as
        sources and are excluded from the mean / max pooling and the count, so the output equals the compacted
        one. Nothing on that path synchronises with the host (the rollout query is CUDA-graph captured)."""
        C = offsets.numel() - 1
        lengths = offsets[1:] - offsets[:-1]
        if tokens.shape[0] == 0:
            # no pairs in this batch: keep every parameter in the graph (DDP requires a gradient for each one)
            unused = sum(p.sum() for p in self.parameters()) * 0.0
            return torch.zeros(C, CONTACT_WIDTH, dtype=tokens.dtype, device=tokens.device) + unused
        t = self.token_encoder(tokens)
        Q = t.shape[0]
        if valid is None:
            pairs, pair_offsets = within_range_pairs(offsets)
            bias = None
        else:
            pairs, pair_offsets = attn if attn is not None else within_range_pairs(offsets)
            bias = torch.where(valid[pairs[0]], 0.0, -1e30).to(t.dtype)[:, None].expand(-1, self.heads)
        q, k, v = self.qkv(self.attention_norm(t)).view(Q, 3, self.heads, -1).unbind(1)
        t = t + self.out_projection(csr_attention(q, k, v, pairs, pair_offsets, bias).reshape(Q, -1))
        t = t + self.ffn(self.ffn_norm(t))
        W = t.shape[1]
        if valid is None:
            count = lengths.to(t.dtype)
        else:
            vf = valid.to(t.dtype)
            # in-place scatters into fresh zeros: the out-of-place forms clone the zeros first (one copy each)
            count = torch.zeros(C, dtype=t.dtype, device=t.device).index_add_(0, cell, vf)
        empty = (count == 0)[:, None]
        if self.pooling == "query_slots":
            seg = torch.repeat_interleave(torch.arange(C, device=t.device), lengths) if valid is None else cell
            kk, vv = self.query_slot_kv(self.query_slot_norm(t)).view(Q, 2, self.heads, -1).unbind(1)
            slots = self.query_slot_vectors.view(-1, self.heads, W // self.heads)
            read = query_slot_attention_pool(slots, kk, vv, seg, C, mask=valid)  # [C, S, H, D]
            pooled = self.pool_projection(read.reshape(C, -1))
        elif valid is None:
            mean = torch.segment_reduce(t, "mean", lengths=lengths, initial=0.0)
            mx = torch.segment_reduce(t, "max", lengths=lengths, initial=0.0)
            pooled = self.pool_projection(torch.cat([mean, mx], -1))
        else:
            mean = torch.zeros(C, W, dtype=t.dtype, device=t.device).index_add_(0, cell, t * vf[:, None])
            mean = mean / count.clamp_min(1.0)[:, None]
            mx = torch.zeros(C, W, dtype=t.dtype, device=t.device).scatter_reduce_(
                0, cell[:, None].expand(-1, W), torch.where(valid[:, None], t, float("-inf")), "amax"
            )  # include_self: max(0, max over the valid tokens), as segment_reduce with initial 0
            pooled = self.pool_projection(torch.cat([mean, mx], -1))
        pooled = pooled.masked_fill(empty, 0.0)
        return torch.cat([pooled, (count / self.scale)[:, None]], -1)


class PairEdge(nn.Module):
    """The "pair" edge module: e_ij from the pair's current configuration alone, everything in the receiver's frozen
    frame R_i. Input [E,66] = geometry g_ij (24, `edge_attr`) | receiver modes m_i (21, the first node values) |
    sender modes R_i^T m_j (21, `edge_sender`) -> Linear -> SiLU -> Linear = e_ij [E,hidden]; code width = hidden
    width. No hidden states enter, no residual, standard init (the output heads carry the zero-init). The first
    linear's receiver block W_r m_i is the same on every edge into i: applied once per cell and gathered to the
    edges; the geometry and sender blocks run per edge (two accumulating GEMMs, no [E,66] concatenation).
    Weight columns of `mlp[0]`: [0,24) geometry, [24,45) receiver, [45,66) sender."""

    def __init__(self, hidden: int):
        super().__init__()
        self.mlp = mlp2(EDGE_WIDTH + 2 * SENDER_WIDTH, hidden, hidden)

    def forward(self, edge_attr: Tensor, m_i: Tensor, sender: Tensor, dst: Tensor) -> Tensor:
        lin0 = self.mlp[0]
        W = lin0.weight
        g, r = EDGE_WIDTH, EDGE_WIDTH + SENDER_WIDTH
        per_cell = torch.addmm(lin0.bias, m_i, W[:, g:r].t())  # [C,hidden]: the receiver block, once per cell
        h0 = torch.addmm(gather(per_cell, dst), edge_attr, W[:, :g].t())
        h0 = torch.addmm(h0, sender, W[:, r:].t())
        return self.mlp[2](self.mlp[1](h0))


class Layer(nn.Module):
    """Pre-LayerNorm transformer layer with FiLM on both branches, edge bias/values and the A02 edge update."""

    def __init__(self, width: int, heads: int, edge_hidden: int, edge_network: bool, update_hidden: int = 0):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.ffn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.edge_bias = nn.Linear(edge_hidden, heads)
        self.edge_val = nn.Linear(edge_hidden, width)
        self.out_projection = nn.Linear(width, width)
        self.ffn = mlp2(width, 4 * width, width)
        self.film = zero_init(nn.Linear(width, 4 * width))
        # the A02 refinement MLP(h_i, h_j, e_ij) -> residual on e_ij; its hidden width is the network width in the v4
        # checkpoints, `update_hidden` narrows it (Anka, 2026-10-06: the per-edge cost is 2 x 96 x hidden)
        self.edge_update = (
            mlp2(2 * width + edge_hidden, update_hidden or width, edge_hidden, zero_last=True) if edge_network else None
        )

    def forward(self, x: Tensor, e: Tensor, edges: Tensor, offsets: Tensor, cond: Tensor) -> Tensor:
        g1, b1, g2, b2 = self.film(cond).chunk(4, -1)  # cond [C,W] per cell
        n = self.attention_norm(x) * (1 + g1) + b1
        C = x.shape[0]
        q, k, v = self.qkv(n).view(C, 3, self.heads, -1).unbind(1)
        src, dst = edges
        if self.edge_update is not None:
            # edge_update.0 on [n_dst, n_src, e] without materialising the [E, 2W + 96] concatenation:
            # W [h, 2W+96] @ cat(...) = (n @ W_dst^T)[dst] + (n @ W_src^T)[src] + e @ W_e^T + b
            lin0 = self.edge_update[0]
            W = x.shape[1]
            per_cell = n @ torch.cat([lin0.weight[:, :W], lin0.weight[:, W : 2 * W]], 0).t()  # [C, 2h]
            h0 = gather(per_cell[:, : lin0.out_features], dst) + gather(per_cell[:, lin0.out_features :], src)
            h0 = h0 + torch.addmm(lin0.bias, e, lin0.weight[:, 2 * W :].t())
            e = e + self.edge_update[2](self.edge_update[1](h0))
        # edge values: sum_j w_ij (v_j + U e_ij) = sum_j w_ij v_j + U sum_j w_ij e_ij per head, U = edge_val (linear,
        # shared by the edges): the kernel aggregates the 96-value code with the attention weights and the per-head
        # slice of U is applied once per cell ([H,C,96] @ [H,96,D]); the bias enters once (the weights sum to 1; no
        # row is empty, every cell has its self edge). Same result, without the [E, W] edge-value tensor.
        msg, agg = csr_attention(q, k, v, edges, offsets, self.edge_bias(e), edge_code=e)  # [C,H,D], [C,H,96]
        H, D = self.heads, q.shape[-1]
        U = self.edge_val.weight.view(H, D, -1)
        msg = msg + torch.bmm(agg.transpose(0, 1), U.transpose(1, 2)).transpose(0, 1) + self.edge_val.bias.view(H, D)
        x = x + self.out_projection(msg.reshape(C, -1))
        n = self.ffn_norm(x) * (1 + g2) + b2
        return x + self.ffn(n), e  # the refined edge code goes to the next layer (A04); unused after the last


def segment_mean(values: Tensor, seg: Tensor, count: int) -> Tensor:
    """Mean of `values` [n, ...] per segment id `seg` [n] -> [count, ...]; zero for an empty segment."""
    sums = torch.zeros((count, *values.shape[1:]), dtype=values.dtype, device=values.device).index_add_(0, seg, values)
    n = torch.zeros(count, dtype=values.dtype, device=values.device).index_add_(
        0, seg, torch.ones_like(seg, dtype=values.dtype)
    )
    return sums / n.clamp_min(1.0).reshape(count, *([1] * (values.ndim - 1)))


def body_rms_normalise(corr: Tensor, cell_obj: Tensor, count: int, eps: float) -> Tensor:
    """`corr` [C, 21] divided by sqrt(mean over the body's cells of |corr_c|^2 + eps^2): the field of a body has
    root-mean-square 1 (once its RMS >> eps; 0 at the zero start), cells keep their relative lengths."""
    ms = segment_mean((corr * corr).sum(-1), cell_obj, count)  # [O]
    return corr / torch.sqrt(ms + eps * eps)[cell_obj][:, None]


class Net(nn.Module):
    def __init__(
        self,
        width: int = 192,
        heads: int = 6,
        edge_hidden: int = 96,
        contact_width: int = 64,
        edge_network: bool = True,
        max_step: float = 0.05,
        tokens_per_cell: int = 24,
        cond_width: int = 7,
        edge_module: str = "a02",
        edge_encoder_layers: int = 2,
        edge_update_hidden: int = 0,
        num_layers: int = 1,
        learned_translation: bool = False,
        translation_slots: int = 8,
        translation_layers: int = 2,
        translation_mode: str = "lognorm",
        contact_fusion: str = "concat",
        gradient_input: str = "fusion",
        correction_direction: str = "cell_norm",
        global_norm_start: float = 0.005,
        global_norm_source: str = "pooled",
        contact_pooling: str = "meanmax",
        contact_query_slots: int = 4,
        cell_norm_start: float = 0.005,
        global_norm_query_slots: int = 4,
    ):
        super().__init__()
        if contact_fusion not in CONTACT_FUSIONS:
            raise ValueError(f"contact_fusion must be one of {CONTACT_FUSIONS}, got {contact_fusion!r}")
        if gradient_input not in ("fusion", "local"):
            raise ValueError(f"gradient_input must be 'fusion' or 'local', got {gradient_input!r}")
        self.gradient_input = gradient_input  # read by Step: how the input gradient is formed (V9, 2026-10-10)
        self.heads = int(heads)  # the attention heads of the layers; the query-slot norm source reuses the split
        if correction_direction not in CORRECTION_DIRECTIONS:
            raise ValueError(
                f"correction_direction must be one of {CORRECTION_DIRECTIONS}, got {correction_direction!r}"
            )
        self.correction_direction = correction_direction
        if global_norm_start <= 0.0:
            raise ValueError(f"global_norm_start must be > 0 (cells), got {global_norm_start}")
        self.global_norm_start = float(global_norm_start)  # global_norm: the norm of a fresh network, in cells
        if global_norm_source not in GLOBAL_NORM_SOURCES:
            raise ValueError(f"global_norm_source must be one of {GLOBAL_NORM_SOURCES}, got {global_norm_source!r}")
        if global_norm_source == "translation" and (correction_direction != "global_norm" or not learned_translation):
            raise ValueError(
                'global_norm_source "translation" needs correction_direction "global_norm" and learned_translation'
            )
        self.global_norm_source = global_norm_source  # read by Step.query: where the body's log norm comes from
        if edge_module not in EDGE_MODULES:
            raise ValueError(f"edge_module must be one of {EDGE_MODULES}, got {edge_module!r}")
        if edge_encoder_layers not in (1, 2):
            raise ValueError(f"edge_encoder_layers must be 1 or 2, got {edge_encoder_layers}")
        if int(num_layers) < 1:
            raise ValueError(f"num_layers must be at least 1, got {num_layers}")
        self.max_step = max_step
        # per-cell step cap applied to the step head; the trainer ramps it from a fraction of max_step to max_step
        # (Anka's curriculum of 2026-10-02); a non-persistent buffer so compiled graphs do not bake it in
        self.register_buffer(
            "step_cap", torch.tensor(float(max_step), dtype=torch.float64), persistent=False
        )  # exact in double, cast with the module
        self.edge_module = edge_module
        self.contact_encoder = ContactEncoder(
            contact_width, 2, tokens_per_cell, pooling=contact_pooling, query_slots=int(contact_query_slots)
        )
        # the pooled collision vector enters the cell embedding either appended to the node features ("concat", every
        # run up to v8) or projected to the width and added to the node encoder's output ("add"; Anka, 2026-10-09)
        self.contact_fusion = contact_fusion
        if contact_fusion == "add":
            self.node_encoder = mlp2(NODE_WIDTH, width, width)
            self.contact_projection = nn.Linear(CONTACT_WIDTH, width)
        else:
            self.node_encoder = mlp2(NODE_WIDTH + CONTACT_WIDTH, width, width)
            self.contact_projection = None
        # "a02": geometry encoder here, the A02 update (edge_network) inside the layer; "pair": PairEdge, no update
        # a02 geometry encoder: the two-layer MLP of the v4 checkpoints, or one linear (Anka, 2026-10-06: the
        # refinement MLP in the layer supplies the nonlinearity; saves 9k multiply-adds per edge)
        if edge_module == "a02":
            self.edge_encoder = (
                mlp2(EDGE_WIDTH, edge_hidden, edge_hidden)
                if edge_encoder_layers == 2
                else nn.Linear(EDGE_WIDTH, edge_hidden)
            )
        else:
            self.edge_encoder = None
        self.pair_edge = PairEdge(edge_hidden) if edge_module == "pair" else None
        self.condition_encoder = mlp2(cond_width, width, width)
        self.layers = nn.ModuleList(  # A04: num_layers identical layers; the edge code is refined layer by layer
            [
                Layer(width, heads, edge_hidden, edge_network and edge_module == "a02", edge_update_hidden)
                for _ in range(int(num_layers))
            ]
        )
        self.output_norm = nn.LayerNorm(width)
        self.correction_head = zero_init(nn.Linear(width, 3 * MODE_COUNT))
        self.step_head = zero_init(nn.Linear(width, 1))
        if correction_direction == "unit":
            # the unit direction has length 1 from the first query, so the fresh network's displacement is the step
            # alone: start the step head at a small fraction of the cap instead of sigmoid(0) = 1/2 of it
            nn.init.constant_(self.step_head.bias, UNIT_DIRECTION_STEP_BIAS)
        if cell_norm_start <= 0.0:
            raise ValueError(f"cell_norm_start must be > 0 (cells), got {cell_norm_start}")
        self.cell_norm_start = float(cell_norm_start)
        if correction_direction == "cell_norm":
            # Anka, 2026-10-14: the per-cell length is exp(step head), positive and unbounded (no cap, no sigmoid);
            # zero weights and bias log(cell_norm_start), so a fresh network moves every cell by the start value
            nn.init.constant_(self.step_head.bias, math.log(self.cell_norm_start))
        # global_norm (Anka, 2026-10-14): ONE norm per body, exp of a linear head on the body's mean cell embedding;
        # zero weights and bias log(global_norm_start), so a fresh network's norm is the start value. No per-cell
        # step head in this form (DDP needs a gradient for every parameter on every update)
        # "translation" (Anka, 2026-10-14, a second arm): no head here, the norm is one more column of the
        # translation module's read-out, which pools the body's cells by attention and sees the other bodies
        self.norm_head = None
        if int(global_norm_query_slots) < 1:
            raise ValueError(f"global_norm_query_slots must be at least 1, got {global_norm_query_slots}")
        if correction_direction == "global_norm":
            if global_norm_source == "pooled":
                self.norm_head = zero_init(nn.Linear(width, 1))
                nn.init.constant_(self.norm_head.bias, math.log(self.global_norm_start))
            elif global_norm_source == "query_slots":
                # Anka, 2026-10-15: k learned query slots (unit variance, the scale of the LayerNormed embeddings)
                # attend over the body's cells; the k outputs feed the zero-initialised norm head, bias log(start)
                k = int(global_norm_query_slots)
                self.global_norm_query_slot_vectors = nn.Parameter(torch.randn(k, width))
                self.global_norm_query_kv = nn.Linear(width, 2 * width)
                self.norm_head = zero_init(nn.Linear(k * width, 1))
                nn.init.constant_(self.norm_head.bias, math.log(self.global_norm_start))
            self.step_head = None
        # v7 (design spec section 13): the free bodies' translation read out of the contact cells' embeddings by a
        # global transformer over per-body slot tokens (Step.learned_centroid_target); None keeps the Newton step
        self.translation = None
        if learned_translation:
            from .global_translation import GlobalTranslation  # imports mlp2 / zero_init from here: local import

            self.translation = GlobalTranslation(
                width,
                heads,
                translation_slots,
                translation_layers,
                mode=translation_mode,
                log_norm_start=self.global_norm_start,
                norm_column=global_norm_source == "translation",
            )
        self._compiled_layers = None
        self._compiled_edge_encoder = None  # one-element list: a bare OptimizedModule would register as a submodule

    def edge_code(self, f: Features, edges: Tensor) -> Tensor:
        """e_ij [E, edge_hidden] of the configured edge module (the layer adds the A02 update for "a02")."""
        fn = (self._compiled_edge_encoder or [self.edge_encoder or self.pair_edge])[0]
        if self.edge_module == "a02":
            return fn(f.edge_attr)
        if f.edge_sender is None:
            raise ValueError('the "pair" edge module needs Features.edge_sender (features(..., sender=True))')
        return fn(f.edge_attr, f.node[:, :SENDER_WIDTH], f.edge_sender, edges[1])

    def forward(self, f: Features, edges: Tensor, edge_offsets: Tensor, cell_obj: Tensor) -> NetOutput:
        prev = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")  # TF32 matmuls inside the network only; physics stays full fp32
        try:
            return self._forward(f, edges, edge_offsets, cell_obj)
        finally:
            torch.set_float32_matmul_precision(prev)

    def _forward(self, f: Features, edges: Tensor, edge_offsets: Tensor, cell_obj: Tensor) -> NetOutput:
        contact = self.contact_encoder(f.tokens, f.token_offsets, f.token_valid, f.token_cell, f.token_attn)
        if self.contact_projection is not None:
            x = self.node_encoder(f.node) + self.contact_projection(contact)
        else:
            x = self.node_encoder(torch.cat([f.node, contact], -1))
        e = self.edge_code(f, edges)
        cond = self.condition_encoder(f.cond)[cell_obj]
        for layer in getattr(self, "_compiled_layers", None) or self.layers:
            x, e = layer(x, e, edges, edge_offsets, cond)
        y = self.output_norm(x)
        raw = self.correction_head(y)  # 21-vector, old layout [3,7]
        log_norm = None
        if self.correction_direction == "global_norm":
            # Anka, 2026-10-14: the direction field of a body normalised to RMS 1, and ONE norm per body, the exp
            # of a linear head on the body's mean embedding: positive, no upper bound, no state across the queries
            # (replaces the LeCO form of 2026-10-13: log step length as a clamped state with growth and shrink rates)
            O = f.cond.shape[0]
            corr = body_rms_normalise(raw, cell_obj, O, GLOBAL_NORM_EPS)
            if self.global_norm_source == "query_slots":
                kk, vv = self.global_norm_query_kv(y).view(y.shape[0], 2, self.heads, -1).unbind(1)
                slots = self.global_norm_query_slot_vectors.view(-1, self.heads, y.shape[1] // self.heads)
                read = query_slot_attention_pool(slots, kk, vv, cell_obj, O)  # [O, k, H, D]
                log_norm = self.norm_head(read.reshape(O, -1)).squeeze(-1)  # [O]
                step = torch.exp(log_norm).detach()[cell_obj]
            elif self.norm_head is not None:
                log_norm = self.norm_head(segment_mean(y, cell_obj, O)).squeeze(-1)  # [O]
                step = torch.exp(log_norm).detach()[cell_obj]  # the per-cell norm, for the diagnostics (Step.query)
            else:  # "translation": Step.learned_centroid_target fills log_norm from the read-out's norm column
                step = torch.zeros(y.shape[0], dtype=y.dtype, device=y.device)
        elif self.correction_direction == "cell_norm":
            # Anka, 2026-10-14: unit direction per cell, length exp(step head) per cell, no cap
            corr = self.correction(raw)
            step = torch.exp(self.step_head(y)).squeeze(-1)
        else:
            corr = self.correction(raw)
            step = self.step_cap * torch.sigmoid(self.step_head(y)).squeeze(-1)
        return NetOutput(corr=unpack(corr), step=step, hidden=x, log_norm=log_norm)

    def correction(self, raw: Tensor) -> Tensor:
        """The correction vector of a cell from the head's raw 21-vector: "squash" raw / sqrt(1 + |raw|^2), bounded
        but with a norm of its own; "unit" raw / sqrt(|raw|^2 + eps^2), length 1 wherever |raw| >> eps, so the
        magnitude of the displacement is the step head's alone (Anka, 2026-10-13); "cell_norm" the same unit direction
        (its length is exp of the step head, no cap); "global_norm" the raw vector itself (the field is normalised
        per body in `_forward`, `body_rms_normalise`)."""
        if self.correction_direction == "global_norm":
            return raw
        sq = (raw * raw).sum(-1, keepdim=True)
        if self.correction_direction in ("unit", "cell_norm"):
            return raw / torch.sqrt(sq + UNIT_DIRECTION_EPS * UNIT_DIRECTION_EPS)
        return raw / torch.sqrt(1.0 + sq)

    def compile_layers(
        self, edge_encoder: bool = False, fullgraph: bool = False, dynamic: bool = False, **kwargs
    ) -> Net:
        """torch.compile the cell-graph layers (fuses the per-edge elementwise chains; shapes are static per grid),
        and with `edge_encoder` the edge MLP too (its SiLU on [E, 96] fuses into the GEMM; the rollout path).
        The "pair" edge module is always compiled with the layers: it is that network's per-edge chain (the a02
        counterpart, the A02 update, lives inside the compiled layer).
        `fullgraph` demands one graph per layer: possible without autograd, where the Warp attention is a custom op.
        `dynamic` compiles with symbolic shapes (the cell and edge counts), so one compiled graph serves every v5
        scene instead of recompiling at every scene load (static shapes: one graph per grid, the body regime).

        The compiled callables live outside the module tree so state_dict keys and checkpoints are unchanged."""
        self._compiled_layers = [
            torch.compile(layer, dynamic=dynamic, fullgraph=fullgraph, **kwargs) for layer in self.layers
        ]
        if edge_encoder or self.edge_module == "pair":
            module = self.edge_encoder if self.edge_module == "a02" else self.pair_edge
            self._compiled_edge_encoder = [torch.compile(module, dynamic=dynamic, **kwargs)]
        return self

    @staticmethod
    def from_config(cfg) -> Net:
        return Net(
            cfg.hidden_dim,
            cfg.num_heads,
            cfg.edge_hidden_dim,
            cfg.contact_hidden_dim,
            cfg.edge_network,
            cfg.max_step_size,
            cfg.contact_tokens_per_cell,
            edge_module=cfg.edge_module,
            edge_encoder_layers=int(getattr(cfg, "edge_encoder_layers", 2)),
            edge_update_hidden=int(getattr(cfg, "edge_update_hidden", 0)),
            num_layers=int(getattr(cfg, "num_layers", 1)),
            learned_translation=bool(getattr(cfg, "learned_translation", False)),
            translation_slots=int(getattr(cfg, "translation_slots", 8)),
            translation_layers=int(getattr(cfg, "translation_layers", 2)),
            translation_mode=str(getattr(cfg, "translation_mode", "absolute")),
            contact_fusion=str(getattr(cfg, "contact_fusion", "concat")),
            gradient_input=str(getattr(cfg, "gradient_input", "fusion")),
            correction_direction=str(getattr(cfg, "correction_direction", "squash")),
            global_norm_start=float(getattr(cfg, "global_norm_start", 0.005)),
            global_norm_source=str(getattr(cfg, "global_norm_source", "pooled")),
            contact_pooling=str(getattr(cfg, "contact_pooling", "meanmax")),
            contact_query_slots=int(getattr(cfg, "contact_query_slots", 4)),
            cell_norm_start=float(getattr(cfg, "cell_norm_start", 0.005)),
            global_norm_query_slots=int(getattr(cfg, "global_norm_query_slots", 4)),
        )


TOKEN_ENCODER_WEIGHT = "contact_encoder.token_encoder.0.weight"  # [contact_width, TOKEN_WIDTH]: one column per channel


def _edge_path(key: str) -> bool:
    """Parameters of the edge path: the pair module, the a02 geometry encoder and the a02 refinement MLP."""
    return key.startswith(("pair_edge.", "edge_encoder.")) or ".edge_update." in key


TRANSLATION_READOUT = "translation.head."  # the learned translation's read-out: Linear(W, 3) or (W, 1) by mode


def _replaceable(key: str) -> bool:
    """Parameters a checkpoint may hold in another shape than the model: the edge path (module switch, encoder depth,
    refinement width) and the translation read-out (its width follows config.translation_mode, 2026-10-08)."""
    return _edge_path(key) or key.startswith(TRANSLATION_READOUT)


def adapt_state_dict(state_dict: dict, net: nn.Module) -> tuple[dict, list[str]]:
    """A checkpoint's network state made loadable by `net` across the v7 additions (design spec section 13),
    without changing what the saved network computes.

    - Token width: the first linear of the contact encoder has one weight column per token channel. A checkpoint
      saved with fewer channels (19 before v7, `contact.TOKEN_DIM_V6`) gets zero columns appended for the new ones,
      so they contribute nothing until trained and the outputs on the old channels are exactly those of the saved
      network. More saved columns than the model has is an error (the channels would be misaligned).
    - Missing keys: parameters and buffers of `net` that the checkpoint does not have (a submodule added after the
      save, the global translation read-out) keep the model's current values, its fresh init, and are returned
      so that the caller can report them.
    - Translation read-out: its width follows the translation mode (3 in "absolute", 1 in "scaled"), so a checkpoint
      of the other mode holds a head of another shape; it is dropped like the edge path's and the model's zero
      init stays (reported as missing), which is the exact Newton step in "scaled" mode and t = 0 in "absolute".

    Returns (a shallow copy of the state dict with those changes, the sorted missing keys); the copy loads with the
    default strict `load_state_dict`. Keys the model does not have are left in place, so strict loading still
    rejects a checkpoint of a different architecture.
    """
    state = dict(state_dict)
    model_state = net.state_dict()
    # the edge path (pair module, a02 geometry encoder, a02 refinement MLP) may differ between the checkpoint and the
    # model (edge module switch, encoder depth, refinement width; Anka, 2026-10-06), and so may the translation
    # read-out (mode switch, 2026-10-08): their saved parameters that the model lacks or that have another shape
    # are dropped and the model's fresh init stays (reported as missing)
    dropped = [k for k in state if _replaceable(k) and (k not in model_state or state[k].shape != model_state[k].shape)]
    for k in dropped:
        del state[k]
    saved = state.get(TOKEN_ENCODER_WEIGHT)
    if saved is not None and TOKEN_ENCODER_WEIGHT in model_state:
        have, want = saved.shape[1], model_state[TOKEN_ENCODER_WEIGHT].shape[1]
        if have > want:
            raise ValueError(f"{TOKEN_ENCODER_WEIGHT}: the checkpoint has {have} token channels, the model {want}")
        if have < want:
            pad = torch.zeros(saved.shape[0], want - have, dtype=saved.dtype, device=saved.device)
            state[TOKEN_ENCODER_WEIGHT] = torch.cat([saved, pad], 1)
    missing = sorted(k for k in model_state if k not in state)
    for k in missing:
        state[k] = model_state[k].detach().clone()
    return state, missing
