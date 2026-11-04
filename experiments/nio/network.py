# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The volumetric network (design chapter 5, 5.5; ported from ``experiments.lido.network``): one or more radius-one
graph transformer layers with FiLM conditioning, the A02-lite edge module (one linear on the 24 geometry values, the
refinement MLP inside the layer), the contact encoder with mean-and-max pooling added to the node embedding, and the
heads of the two kept output forms, ``cell_norm`` and ``global_norm``.

The module tree is built on an owner module (:func:`build`) under the parameter names of the legacy ``Net``, so a
saved ``network_state`` loads by name; :func:`forward` is the legacy ``Net._forward`` on that owner. The dropped
forms (the "pair" edge module, "concat" contact fusion, query-slot pooling, "squash" and "unit" corrections, the step
cap) are not here; the conversion tool refuses their checkpoints (5.4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .csr_attention import csr_attention_warp
from .features import CONTACT_WIDTH, EDGE_WIDTH, NODE_WIDTH, TOKEN_WIDTH, unpack
from .global_translation import GlobalTranslation
from .hex import MODE_COUNT

Tensor = torch.Tensor

USE_WARP = True  # CUDA tensors go through the Warp kernels of csr_attention.py; the torch path below is the reference
CORRECTION_DIRECTIONS = ("cell_norm", "global_norm")
GLOBAL_NORM_SOURCES = ("pooled", "translation")
UNIT_DIRECTION_EPS = 1e-3
"""The "cell_norm" direction is raw / sqrt(|raw|^2 + eps^2): length 1 once |raw| >> eps, 0 at the zero-initialised
start (gate A7 of 5.7)."""
GLOBAL_NORM_EPS = 1e-3
"""The "global_norm" direction field is raw / sqrt(RMS_body(raw)^2 + eps^2): eps only keeps the zero start defined."""
COND_WIDTH = 7
CONTACT_HEADS = 2
EDGE_UPDATE_HIDDEN = 96  # the A02-lite refinement MLP's hidden width (`edge_update_hidden` of the kept arms)


@dataclass
class NetOutput:
    corr: Tensor  # [C,7,3] the correction direction in the cell frame
    step: Tensor  # [C] the per-cell length (cell_norm), or the detached per-cell norm (global_norm, pooled)
    hidden: Tensor  # [C,W] the final cell embedding, the translation head's input
    log_norm: Tensor | None = None  # [B] global_norm with the pooled source; None otherwise


def zero_init(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def mlp2(n_in: int, n_hidden: int, n_out: int, zero_last: bool = False) -> nn.Sequential:
    """Two linears with a SiLU between (indices 0 and 2, as in the saved state dicts)."""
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
    """Softmax attention over a flat edge list [2,E] = (src, dst) sorted by dst with CSR offsets [R+1]
    (`network.py:69-108`). q, k, v [R,H,D] -> messages [R,H,D]; with `edge_code` [E,Dc] also the code aggregated
    with the attention weights [R,H,Dc]. On CUDA (with USE_WARP) the Warp kernels; the torch body is the reference."""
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


class ContactEncoder(nn.Module):
    """tokens [Q,23] sorted by cell with token_offsets [C+1] -> [C,17]: 16 pooled channels (zero-init) + count / M
    (`network.py:157-245`, the mean-and-max form). Without tokens the output is zero and every parameter stays in
    the graph (DDP needs a gradient for each one)."""

    def __init__(self, width: int = 64, heads: int = CONTACT_HEADS, tokens_per_cell: int = 24):
        super().__init__()
        self.heads = heads
        self.token_encoder = mlp2(TOKEN_WIDTH, width, width)
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out_projection = nn.Linear(width, width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = mlp2(width, 4 * width, width)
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
        """Compacted tokens: `offsets` is the per-cell CSR of the Q rows. Padded tokens (capacity layout): `valid`
        [Q] marks the real rows, `cell` [Q] is every row's owning cell and `attn` the precomputed within-cell
        (pairs, pair_offsets); padded rows get a -1e30 attention score as sources and are excluded from the pooling
        and the count, so the output equals the compacted one, with nothing synchronising with the host."""
        C = offsets.numel() - 1
        lengths = offsets[1:] - offsets[:-1]
        if tokens.shape[0] == 0:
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
            mean = torch.segment_reduce(t, "mean", lengths=lengths, initial=0.0)
            mx = torch.segment_reduce(t, "max", lengths=lengths, initial=0.0)
        else:
            vf = valid.to(t.dtype)
            count = torch.zeros(C, dtype=t.dtype, device=t.device).index_add_(0, cell, vf)
            mean = torch.zeros(C, W, dtype=t.dtype, device=t.device).index_add_(0, cell, t * vf[:, None])
            mean = mean / count.clamp_min(1.0)[:, None]
            mx = torch.zeros(C, W, dtype=t.dtype, device=t.device).scatter_reduce_(
                0, cell[:, None].expand(-1, W), torch.where(valid[:, None], t, float("-inf")), "amax"
            )
        empty = (count == 0)[:, None]
        pooled = self.pool_projection(torch.cat([mean, mx], -1)).masked_fill(empty, 0.0)
        return torch.cat([pooled, (count / self.scale)[:, None]], -1)


class Layer(nn.Module):
    """Pre-LayerNorm transformer layer with FiLM on both branches, edge bias and values, and the A02 edge update
    (`network.py:271-317`)."""

    def __init__(self, width: int, heads: int, edge_hidden: int, update_hidden: int = EDGE_UPDATE_HIDDEN):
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
        self.edge_update = mlp2(2 * width + edge_hidden, update_hidden, edge_hidden, zero_last=True)

    def forward(self, x: Tensor, e: Tensor, edges: Tensor, offsets: Tensor, cond: Tensor) -> tuple[Tensor, Tensor]:
        g1, b1, g2, b2 = self.film(cond).chunk(4, -1)  # cond [C,W] per cell
        n = self.attention_norm(x) * (1 + g1) + b1
        C = x.shape[0]
        q, k, v = self.qkv(n).view(C, 3, self.heads, -1).unbind(1)
        src, dst = edges
        # edge_update.0 on [n_dst, n_src, e] without materialising the [E, 2W + E_h] concatenation
        lin0 = self.edge_update[0]
        W = x.shape[1]
        per_cell = n @ torch.cat([lin0.weight[:, :W], lin0.weight[:, W : 2 * W]], 0).t()  # [C, 2h]
        h0 = gather(per_cell[:, : lin0.out_features], dst) + gather(per_cell[:, lin0.out_features :], src)
        h0 = h0 + torch.addmm(lin0.bias, e, lin0.weight[:, 2 * W :].t())
        e = e + self.edge_update[2](self.edge_update[1](h0))
        # edge values: sum_j w_ij (v_j + U e_ij) = sum_j w_ij v_j + U sum_j w_ij e_ij per head (U = edge_val)
        msg, agg = csr_attention(q, k, v, edges, offsets, self.edge_bias(e), edge_code=e)  # [C,H,D], [C,H,E_h]
        H, D = self.heads, q.shape[-1]
        U = self.edge_val.weight.view(H, D, -1)
        msg = msg + torch.bmm(agg.transpose(0, 1), U.transpose(1, 2)).transpose(0, 1) + self.edge_val.bias.view(H, D)
        x = x + self.out_projection(msg.reshape(C, -1))
        n = self.ffn_norm(x) * (1 + g2) + b2
        return x + self.ffn(n), e


def segment_mean(values: Tensor, seg: Tensor, cells: Tensor) -> Tensor:
    """Mean of `values` [n, ...] per segment id `seg` [n] -> [B, ...] with `cells` [B] float the size of every
    segment (a constant of the model); zero for an empty segment."""
    count = int(cells.shape[0])
    sums = torch.zeros((count, *values.shape[1:]), dtype=values.dtype, device=values.device).index_add_(0, seg, values)
    return sums / cells.to(values.dtype).clamp_min(1.0).reshape(count, *([1] * (values.ndim - 1)))


def body_rms_normalise(corr: Tensor, cell_body: Tensor, cells: Tensor, eps: float) -> Tensor:
    """`corr` [C, 21] divided by sqrt(mean over the body's cells of |corr_c|^2 + eps^2)."""
    ms = segment_mean((corr * corr).sum(-1), cell_body, cells)  # [B]
    return corr / torch.sqrt(ms + eps * eps)[cell_body][:, None]


def build(owner: nn.Module, config) -> None:
    """Register the module tree of 5.5 on `owner` under the legacy names. `config` carries `hidden_dim`,
    `num_heads`, `edge_hidden_dim`, `contact_hidden_dim`, `num_layers`, `correction_direction`,
    `global_norm_source`, `cell_norm_start`, `global_norm_start`, `translation_slots`, `translation_layers` and
    `contact_tokens_per_cell` (a `VolumetricConfig`)."""
    W, H = int(config.hidden_dim), int(config.num_heads)
    E_h, W_c = int(config.edge_hidden_dim), int(config.contact_hidden_dim)
    if W % H != 0:
        raise ValueError(f"hidden_dim {W} must be a multiple of num_heads {H}")
    if config.correction_direction not in CORRECTION_DIRECTIONS:
        raise ValueError(
            f"correction_direction must be one of {CORRECTION_DIRECTIONS}, got {config.correction_direction!r}"
        )
    if config.global_norm_source not in GLOBAL_NORM_SOURCES:
        raise ValueError(f"global_norm_source must be one of {GLOBAL_NORM_SOURCES}, got {config.global_norm_source!r}")
    owner.contact_encoder = ContactEncoder(W_c, CONTACT_HEADS, int(config.contact_tokens_per_cell))
    owner.node_encoder = mlp2(NODE_WIDTH, W, W)
    owner.contact_projection = nn.Linear(CONTACT_WIDTH, W)
    owner.edge_encoder = nn.Linear(EDGE_WIDTH, E_h)
    owner.condition_encoder = mlp2(COND_WIDTH, W, W)
    owner.layers = nn.ModuleList([Layer(W, H, E_h) for _ in range(int(config.num_layers))])
    owner.output_norm = nn.LayerNorm(W)
    owner.correction_head = zero_init(nn.Linear(W, 3 * MODE_COUNT))
    owner.step_head = None
    owner.norm_head = None
    if config.correction_direction == "cell_norm":
        # the per-cell length is exp(step head): zero weights, bias log(cell_norm_start)
        owner.step_head = zero_init(nn.Linear(W, 1))
        nn.init.constant_(owner.step_head.bias, math.log(float(config.cell_norm_start)))
    elif config.global_norm_source == "pooled":
        # one norm per body, exp of a linear head on the body's mean cell embedding
        owner.norm_head = zero_init(nn.Linear(W, 1))
        nn.init.constant_(owner.norm_head.bias, math.log(float(config.global_norm_start)))
    owner.translation = GlobalTranslation(
        W,
        H,
        int(config.translation_slots),
        int(config.translation_layers),
        log_norm_start=float(config.global_norm_start),
        norm_column=config.global_norm_source == "translation",
    )


def forward(
    owner: nn.Module,
    node: Tensor,
    edge_attr: Tensor,
    cond: Tensor,
    tokens: Tensor,
    token_offsets: Tensor,
    edges: Tensor,
    edge_offsets: Tensor,
    hex_body: Tensor,
    cells_per_body: Tensor | None = None,
) -> NetOutput:
    """The legacy `Net.forward` on the owner's tree (`network.py:491-538`): TF32 matmuls inside the network only.
    `cells_per_body` [B] float is the model constant the global_norm reductions divide by; None counts it here."""
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        return _forward(
            owner, node, edge_attr, cond, tokens, token_offsets, edges, edge_offsets, hex_body, cells_per_body
        )
    finally:
        torch.set_float32_matmul_precision(prev)


def _forward(
    owner, node, edge_attr, cond, tokens, token_offsets, edges, edge_offsets, hex_body, cells_per_body=None
) -> NetOutput:
    contact = owner.contact_encoder(tokens, token_offsets)
    x = owner.node_encoder(node) + owner.contact_projection(contact)
    e = owner.edge_encoder(edge_attr)
    c = owner.condition_encoder(cond)[hex_body]
    for layer in owner.layers:
        x, e = layer(x, e, edges, edge_offsets, c)
    y = owner.output_norm(x)
    raw = owner.correction_head(y)  # 21-vector, old layout [3,7]
    log_norm = None
    if owner.step_head is not None:  # cell_norm: unit direction per cell, length exp(step head), no cap
        sq = (raw * raw).sum(-1, keepdim=True)
        corr = raw / torch.sqrt(sq + UNIT_DIRECTION_EPS * UNIT_DIRECTION_EPS)
        step = torch.exp(owner.step_head(y)).squeeze(-1)
    else:  # global_norm: the field of a body normalised to RMS 1, one norm per body
        cells = cells_per_body
        if cells is None:
            cells = torch.bincount(hex_body, minlength=int(cond.shape[0])).to(y.dtype)
        corr = body_rms_normalise(raw, hex_body, cells, GLOBAL_NORM_EPS)
        if owner.norm_head is not None:
            log_norm = owner.norm_head(segment_mean(y, hex_body, cells)).squeeze(-1)  # [B]
            step = torch.exp(log_norm).detach()[hex_body]
        else:  # "translation": the head's norm column fills the body's log norm (5.6, _centroid_target)
            step = torch.zeros(y.shape[0], dtype=y.dtype, device=y.device)
    return NetOutput(corr=unpack(corr), step=step, hidden=x, log_norm=log_norm)


TOKEN_ENCODER_WEIGHT = "contact_encoder.token_encoder.0.weight"  # [contact_width, TOKEN_WIDTH]
TRANSLATION_READOUT = "translation.head."


def _replaceable(key: str) -> bool:
    """Parameters a checkpoint may hold in another shape than the model: the edge path and the translation
    read-out (`network.py:606-617`)."""
    return key.startswith("edge_encoder.") or ".edge_update." in key or key.startswith(TRANSLATION_READOUT)


def adapt_state_dict(state_dict: dict, owner: nn.Module) -> tuple[dict, list[str]]:
    """A saved network state made loadable by `owner` (`network.py:620-659`): the token encoder's columns
    zero-padded to the model's width (more saved columns is an error), replaceable parameters of another shape
    dropped, parameters the checkpoint lacks kept at the model's values. Returns (the adapted copy, the sorted
    missing keys); the copy loads with the default strict `load_state_dict`."""
    state = dict(state_dict)
    model_state = owner.state_dict()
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
