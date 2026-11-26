# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``NeIONetwork``: the trained network of both stage 1 optimizers, unchanged (design chapter 2.4).

One module serves NeIO rigid (6 + 12 ``history_window`` inputs, width 192, 6 outputs, six step scales that the scale
head gives one by one or as two values, translation and rotation) and NeIO deformable (9 inputs, width 96, 3 outputs,
one step scale). Its parameter names are the checkpoint keys, so a checkpoint loads with ``strict=True``. All group
operations are index based (scatter and gather), so the nodes of a normalisation group need not be contiguous.
"""

from __future__ import annotations

import math

import torch
from torch import nn

Tensor = torch.Tensor

SOFT_CLIP = 10.0


def soft_clip(value: Tensor) -> Tensor:
    """``10 tanh(x / 10)`` per coordinate: the smooth limit on every network input."""
    return SOFT_CLIP * torch.tanh(value / SOFT_CLIP)


def history_features(
    gradient: Tensor, last_gradient: Tensor, last_update: Tensor, older: Tensor | None, rms: Tensor, scale: Tensor
) -> Tensor:
    """Node inputs of a network without a local frame: the gradient, then the (gradient, update) pairs of the last
    ``history_window`` iterations, newest first. Every gradient is divided by the RMS of the current gradient
    ``rms`` [N, 1], every update by the step scale ``scale`` [N, V]; every channel is soft-clipped.

    ``older`` [N, 2 V (history_window - 1)] holds the pairs before the last pair, newest first; None for window 1.
    """
    vector = gradient.shape[-1]
    channels = [soft_clip(gradient / rms), soft_clip(last_gradient / rms), soft_clip(last_update / scale)]
    if older is not None:
        for start in range(0, older.shape[-1], 2 * vector):
            channels.append(soft_clip(older[:, start : start + vector] / rms))
            channels.append(soft_clip(older[:, start + vector : start + 2 * vector] / scale))
    return torch.cat(channels, -1)


def group_sum(value: Tensor, group: Tensor, group_count: int) -> Tensor:
    """Sum of the rows of ``value`` [N, ...] per group -> [G, ...]; one scatter-add."""
    out = torch.zeros((group_count, *value.shape[1:]), dtype=value.dtype, device=value.device)
    return out.index_add_(0, group, value)


def group_amax(value: Tensor, group: Tensor, group_count: int) -> Tensor:
    """Maximum of ``value`` [N] (>= 0) per group -> [G]; an empty group gives 0."""
    out = torch.zeros(group_count, dtype=value.dtype, device=value.device)
    return out.scatter_reduce_(0, group, value, "amax", include_self=True)


def group_rms(gradient: Tensor, free_count: Tensor, group: Tensor) -> Tensor:
    """RMS of ``gradient`` [N, V] over the free coordinates of each group -> [G].

    ``gradient`` is zero on the kinematic rows; ``free_count`` [G] is the number of free nodes per group. The peak
    scaling keeps the squares in range for float32, as the source feature code does.
    """
    group_count = int(free_count.shape[0])
    tiny = torch.finfo(gradient.dtype).tiny
    peak = group_amax(gradient.abs().amax(-1), group, group_count)
    scaled = gradient / torch.where(peak > 0, peak, torch.ones_like(peak))[group, None]
    count = (free_count.to(gradient.dtype) * gradient.shape[-1]).clamp_min(1)
    mean_square = group_sum(scaled.square().sum(-1), group, group_count) / count
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


class Graph:
    """Directed edges of a node graph (both directions of every pair plus self loops), the inverse in-degree and
    the normalisation groups. Built once per model by ``bind``; plain tensors, no parameters."""

    def __init__(self, pairs: Tensor, node_count: int, group: Tensor, free: Tensor):
        """``pairs`` [M, 2] undirected node pairs; ``group`` [N] group of each node; ``free`` [N] bool."""
        device = group.device
        pairs = pairs.to(device=device, dtype=torch.long).reshape(-1, 2)
        loops = torch.arange(node_count, device=device)
        source = torch.cat((pairs[:, 0], pairs[:, 1], loops))
        target = torch.cat((pairs[:, 1], pairs[:, 0], loops))
        order = torch.argsort(target, stable=True)  # CSR by target, as the source graph
        self.source = source[order].contiguous()
        self.target = target[order].contiguous()
        degree = torch.bincount(self.target, minlength=node_count)
        self.row_ptr = torch.cat((degree.new_zeros(1), degree.cumsum(0))).contiguous()
        self.inv_degree = (1.0 / degree.clamp_min(1).to(torch.float32))[:, None]
        self.node_count = int(node_count)
        self.group = group.to(torch.long).contiguous()
        self.group_count = int(self.group.max()) + 1 if node_count else 0
        self.free = free.to(torch.bool)
        self.free_count = group_sum(self.free.to(torch.float32), self.group, self.group_count)
        nodes = torch.bincount(self.group, minlength=self.group_count).clamp_min(1)
        self.inv_group_size = (1.0 / nodes.to(torch.float32))[:, None]

    def neighbour_mean(self, value: Tensor) -> Tensor:
        """Mean of ``value`` [N, W] over the in-neighbours of each node (self loop included)."""
        out = torch.zeros_like(value).index_add_(0, self.target, value[self.source])
        return out * self.inv_degree.to(value.dtype)

    def group_mean(self, value: Tensor) -> Tensor:
        """Mean of ``value`` [N, W] over all nodes of each group -> [G, W]."""
        return group_sum(value, self.group, self.group_count) * self.inv_group_size.to(value.dtype)


class _MeanBlock(nn.Module):
    """``x += projection(mean of norm1(x) over the neighbours)``; ``x += mlp(norm2(x))``."""

    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))


class NeIONetwork(nn.Module):
    """Encoder, ``depth`` neighbour-mean blocks, output norm, a direction head and a step-scale head.

    Args:
        input_size: Numbers per node (9 deformable; rigid: 6 + 12 ``history_window``, so 18 for window 1).
        width: Hidden width.
        vector_size: Outputs of the direction head per node (3 or 6).
        scale_size: Outputs of the scale head per group (1 = one step scale, or ``vector_size``).
        depth: Number of blocks.
        initial_scale: Start step scale. Its unit is ``initial_scale_unit``.
        history_window: Number of earlier iterations whose gradient and update the network reads.
        scale_split: NeIO rigid only. True: the scale head gives two values per group, one for the translation and
            one for the rotation; each drives three of the six step scales.
        rotation_unit: NeIO rigid only; the optimizer applies it. ``"radian"``: the rotation part of a node vector
            is a rotation vector [rad] (a torque for the gradient). ``"arc"``: it is the arc length [m] at the
            radius of gyration of the body (a force for the gradient).
        initial_scale_unit: NeIO rigid only; the optimizer applies it. ``"meter"``: ``initial_scale`` is a length
            [m] (and an angle [rad] with ``rotation_unit`` "radian"). ``"body"``: it is a multiple of the body size
            of the normalisation group.
    """

    def __init__(
        self,
        input_size: int,
        width: int,
        vector_size: int,
        scale_size: int,
        depth: int = 1,
        initial_scale: float = 1.0e-4,
        history_window: int = 1,
        scale_split: bool = False,
        rotation_unit: str = "radian",
        initial_scale_unit: str = "meter",
    ):
        super().__init__()
        if scale_split and scale_size != 6:
            raise ValueError("scale_split needs six step scales")
        self.history_window = history_window
        self.scale_split = scale_split
        self.rotation_unit = rotation_unit
        self.initial_scale_unit = initial_scale_unit
        self.input_size, self.width, self.vector_size, self.scale_size = input_size, width, vector_size, scale_size
        self.depth = depth
        self.initial_scale = float(initial_scale)
        self.input_encoder = nn.Sequential(nn.Linear(input_size, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(_MeanBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, vector_size))
        head_size = 2 if scale_split else scale_size
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, head_size))

    @property
    def initial_log_scale(self) -> float:
        return math.log(self.initial_scale)

    def trunk(self, features: Tensor, source: Tensor, target: Tensor, inv_degree: Tensor) -> Tensor:
        hidden = self.input_encoder(features)
        for block in self.blocks:
            mean = torch.zeros_like(hidden).index_add_(0, target, block.norm1(hidden)[source]) * inv_degree
            hidden = hidden + block.projection(mean)
            hidden = hidden + block.mlp(block.norm2(hidden))
        return self.output_norm(hidden)

    def forward(
        self,
        features: Tensor,
        source: Tensor,
        target: Tensor,
        inv_degree: Tensor,
        group: Tensor,
        inv_group_size: Tensor,
        log_scale: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """(direction [N, V] in (-1, 1), new log step scale [G, S]) from the node inputs and the old log scale."""
        hidden = self.trunk(features, source, target, inv_degree)
        direction = torch.tanh(self.direction_head(hidden))
        pooled = torch.zeros((log_scale.shape[0], hidden.shape[1]), dtype=hidden.dtype, device=hidden.device)
        pooled = pooled.index_add_(0, group, hidden) * inv_group_size
        controller = 2.0 * torch.tanh(self.scale_head(pooled) / 2.0) - 1.0
        if self.scale_split:  # (translation, rotation) -> three step scales each
            controller = controller.repeat_interleave(3, dim=-1)
        return direction, log_scale + controller.to(log_scale.dtype)


# ------------------------------------------------------------------------------------------------- checkpoints
_DEFORMABLE_REQUIRED = {
    "width": 96,
    "depth": 1,
    "neighbor_projection": True,
    "node_update_input": "combined",
    "aggregation_layer_norm": True,
    "mlp_layer_norm": True,
    "output_layer_norm": True,
    "scale_layer_norm": True,
    "share_message_passing": False,
    "scale_mode": "global",
    "scale_context_rings": 0,
    "direction_mode": "learned",
    "direction_normalization": "none",
    "message_passing": "mean",
    "use_current_gradient": True,
    "use_history_gradient": True,
    "use_history_update": True,
    "use_gradient_magnitude": False,
    "use_pin_feature": False,
    "independent_axes": False,
    "gradient_normalization": "global",
    "history_update_normalization": "scale",
    "node_feature_mode": "optimizer",
    "isotropic_scale": True,
    "equivariance": "local",
    "neighbor_vectors": "none",
}
_DEFORMABLE_IGNORED = {"initial_scale", "attention_heads", "feature_material_ranges", "gravity_axis"}
_RIGID_REQUIRED = {"width": 192, "depth": 1, "use_pin_feature": False, "vector_size": 6}
_RIGID_IGNORED = {"initial_scale", "history_window"}  # the window is free: it sets the input size
# Options of a rigid checkpoint with more than one supported value: (values, value of a file without the key).
_RIGID_OPTIONS = {
    "isotropic_scale": ((False,), False),
    "scale_split": ((False, True), False),
    "rotation_unit": (("radian", "arc"), "radian"),
    "initial_scale_unit": (("meter", "body"), "meter"),
}


def _check_config(config: dict, required: dict, ignored: set, path: str) -> None:
    for key, value in config.items():
        if key in ignored:
            continue
        if key not in required:
            raise ValueError(f"{path}: the network config has the key {key!r}, which NeIO stage 1 does not know")
        if value != required[key]:
            raise ValueError(f"{path}: network config {key} = {value!r}; NeIO stage 1 supports only {required[key]!r}")


def load_neio_checkpoint(path: str, kind: str) -> NeIONetwork:
    """The network of a stage 1 checkpoint, loaded unchanged (``strict=True``). ``kind``: "rigid" or "deformable".

    Every value of the file's network config is checked against the closed list this code supports; another value is
    an error, never a silent fallback.
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if kind == "deformable":
        config = dict(saved["config"]["network"])
        _check_config(config, _DEFORMABLE_REQUIRED, _DEFORMABLE_IGNORED, path)
        if float(saved.get("contact_scale", 1.0)) != 1.0:
            raise ValueError(f"{path}: contact_scale = {saved['contact_scale']}; NeIO stage 1 needs 1.0")
        network = NeIONetwork(9, 96, 3, 1, depth=1, initial_scale=float(config["initial_scale"]))
    elif kind == "rigid":
        config = dict(saved["config"])
        options = {}
        for key, (values, default) in _RIGID_OPTIONS.items():
            options[key] = config.pop(key, default)
            if not any(options[key] is value or (type(value) is str and options[key] == value) for value in values):
                raise ValueError(f"{path}: network config {key} = {options[key]!r}; NeIO stage 1 supports {values}")
        _check_config(config, _RIGID_REQUIRED, _RIGID_IGNORED, path)
        window = config.get("history_window", 1)
        if type(window) is not int or window < 1:
            raise ValueError(f"{path}: network config history_window = {window!r}; it must be a positive integer")
        network = NeIONetwork(
            6 + 12 * window,
            192,
            6,
            6,
            depth=1,
            initial_scale=float(config["initial_scale"]),
            history_window=window,
            scale_split=options["scale_split"],
            rotation_unit=options["rotation_unit"],
            initial_scale_unit=options["initial_scale_unit"],
        )
    else:
        raise ValueError(f"kind must be 'rigid' or 'deformable', got {kind!r}")
    network.load_state_dict(saved["network"], strict=True)
    return network.eval()
