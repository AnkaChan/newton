# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""What NeIO rigid and NeIO deformable share: the loaded network, the node graph with its normalisation groups, the
history (the gradients and updates of the last ``history_window`` iterations, log step scale), the history option of decision D7 and the history reset of a
group with a value that is not finite (decision D16)."""

from __future__ import annotations

import torch
import warp as wp

from .network import Graph, NeIONetwork, group_rms, load_neio_checkpoint
from .optimizer import NeIOOptimizer

Tensor = torch.Tensor

HISTORY_AT_STEP_START = ("carry", "clear", "keep_scale")
INFERENCE = ("compiled", "torch", "warp")


class LearnedNeIOOptimizer(NeIOOptimizer):
    """Base of the two stage 1 optimizers.

    Args:
        solver: The ``SolverNeIO`` that creates the optimizer.
        checkpoint: Path of the weights file; loaded unchanged with ``strict=True``.
        history_at_step_start: ``"carry"`` keeps the history across time steps (as the checkpoints trained);
            ``"clear"`` resets all parts at the first iteration of a step; ``"keep_scale"`` resets the stored
            gradients and updates and keeps the step scale.
        inference: ``"compiled"`` runs the network through ``torch.compile``; ``"torch"`` runs it eagerly.
            Experimental ``"warp"`` runs FP32 inference, features and history with Warp CUDA kernels.
            Torch still loads the unchanged checkpoint and builds the fixed graph at bind time.
        group_by: The normalisation group, the set of nodes that share one gradient RMS, one step scale and the
            pooled mean of the scale head. NeIO rigid: ``"articulation"`` or ``"world"``. NeIO deformable:
            ``"deformable"`` or ``"world"``. The checkpoints trained with one group per world (rigid) and per mesh
            (deformable).
    """

    kind: str = ""  # "rigid" or "deformable": which checkpoint layout to load

    group_by_values: tuple = ()  # the normalisation group rules of the subclass; the first is its default

    def __init__(
        self,
        solver,
        *,
        checkpoint: str,
        history_at_step_start: str = "carry",
        inference: str = "compiled",
        group_by: str | None = None,
    ):
        NeIOOptimizer.__init__(self, solver)
        group_by = self.group_by_values[0] if group_by is None else group_by
        if group_by not in self.group_by_values:
            raise ValueError(f"group_by must be one of {self.group_by_values}, got {group_by!r}")
        self.group_by = group_by
        if history_at_step_start not in HISTORY_AT_STEP_START:
            raise ValueError(
                f"history_at_step_start must be one of {HISTORY_AT_STEP_START}, got {history_at_step_start!r}"
            )
        if inference not in INFERENCE:
            raise ValueError(f"inference must be one of {INFERENCE}, got {inference!r}")
        self.history_at_step_start = history_at_step_start
        self.inference = inference
        self.network: NeIONetwork = load_neio_checkpoint(checkpoint, self.kind)
        self.network.to(wp.device_to_torch(solver.model.device))
        for parameter in self.network.parameters():
            parameter.requires_grad_(False)
        self._forward_network = torch.compile(self.network) if inference == "compiled" else self.network
        self.graph: Graph | None = None
        self.bind(solver)

    # ------------------------------------------------------------------------------------------------ caches
    def _set_graph(
        self,
        pairs: Tensor,
        node_count: int,
        group: Tensor,
        free: Tensor,
        node_world: Tensor,
        group_length: Tensor | None = None,
    ) -> None:
        """The node graph, the groups and fresh history buffers; called by ``bind`` of the subclass.

        ``group_length`` [G]: the length [m] that multiplies the start step scale of each group (a network whose
        start scale is a multiple of the body size); None: the start scale is the network's value."""
        self.graph = Graph(pairs, node_count, group, free)
        self.kinematic = ~self.graph.free
        self.node_world = node_world.to(torch.long)
        device = self.graph.group.device
        vector = self.network.vector_size
        self.last_gradient = torch.zeros(node_count, vector, dtype=torch.float32, device=device)
        self.last_update = torch.zeros(node_count, vector, dtype=torch.float32, device=device)
        # start log step scale of each group [G, S]: the history takes it at the start and at every reset
        self.initial_log_scale = torch.full(
            (self.graph.group_count, self.network.scale_size),
            self.network.initial_log_scale,
            dtype=torch.float32,
            device=device,
        )
        if group_length is not None:
            self.initial_log_scale += group_length.to(torch.float32).log()[:, None]
        self.log_scale = self.initial_log_scale.clone()
        # the (gradient, update) pairs before the last pair, newest first; only a network with history_window > 1
        window = self.network.history_window
        self.older = (
            torch.zeros(node_count, 2 * vector * (window - 1), dtype=torch.float32, device=device)
            if window > 1
            else None
        )
        self._gradient = torch.zeros_like(self.last_gradient)
        self._new_log_scale = self.log_scale.clone()
        if self.inference == "warp":
            from .warp_optimizer import WarpIteration

            self._warp = WarpIteration(self)
            self._proposed = self._warp.proposal_tensor

    # ----------------------------------------------------------------------------------------------- history
    def _apply_history_option(self) -> None:
        if self.history_at_step_start == "carry":
            return
        if self.inference == "warp":
            self._warp.clear_history(self.history_at_step_start == "keep_scale")
            return
        self.last_gradient.zero_()
        self.last_update.zero_()
        if self.older is not None:
            self.older.zero_()
        if self.history_at_step_start == "clear":
            self.log_scale.copy_(self.initial_log_scale)

    def _gradient_rms(self, gradient: Tensor) -> Tensor:
        """RMS of the gradient over the free coordinates of each node's group, per node [N, 1]."""
        graph = self.graph
        return group_rms(gradient, graph.free_count, graph.group)[graph.group, None]

    def _network(self, features: Tensor) -> tuple[Tensor, Tensor]:
        if self.inference == "warp":
            wp.copy(self._warp.features, wp.from_torch(features))
            self._warp.network.forward()
            return wp.to_torch(self._warp.network.direction), self._new_log_scale
        graph = self.graph
        return self._forward_network(
            features, graph.source, graph.target, graph.inv_degree, graph.group, graph.inv_group_size, self.log_scale
        )

    def _store_history(self, gradient: Tensor, update: Tensor, proposed: Tensor) -> None:
        """The history after an iteration; a group with a value that is not finite gets the start history (D16).
        ``proposed`` is the update the optimizer returned: the solver zeroes its rows that are not finite, so the
        applied ``update`` no longer shows them. One segment reduction and masked writes; no host read."""
        graph = self.graph
        new_scale = self._new_log_scale
        bad_node = ~(
            torch.isfinite(gradient).all(-1) & torch.isfinite(update).all(-1) & torch.isfinite(proposed).all(-1)
        )
        bad_group = torch.zeros(graph.group_count, dtype=torch.float32, device=bad_node.device)
        bad_group = bad_group.index_add_(0, graph.group, bad_node.to(torch.float32)) > 0
        bad_group = bad_group | ~torch.isfinite(new_scale).all(-1)
        bad_rows = bad_group[graph.group][:, None]
        if self.older is not None:
            # the last pair moves in, the oldest pair drops out
            shifted = torch.cat((self.last_gradient, self.last_update, self.older), -1)[:, : self.older.shape[1]]
            self.older.copy_(torch.where(bad_rows, torch.zeros_like(shifted), shifted))
        self.last_gradient.copy_(torch.where(bad_rows, torch.zeros_like(gradient), gradient))
        self.last_update.copy_(torch.where(bad_rows, torch.zeros_like(update), update))
        self.log_scale.copy_(torch.where(bad_group[:, None], self.initial_log_scale, new_scale))

    def reset(self, world_mask) -> None:
        """Start history for the groups of the masked worlds (``world_mask`` [world_count + 1] bool with the global
        slot last; None or empty = every world)."""
        if self.graph is None or self.graph.node_count == 0:
            return
        graph = self.graph
        if world_mask is None or int(world_mask.shape[0]) == 0:
            nodes = torch.ones(graph.node_count, dtype=torch.bool, device=graph.group.device)
        else:
            mask = wp.to_torch(world_mask).bool() if not torch.is_tensor(world_mask) else world_mask.bool()
            slot = torch.where(
                self.node_world < 0, torch.full_like(self.node_world, mask.shape[0] - 1), self.node_world
            )
            nodes = mask[slot.clamp(max=int(mask.shape[0]) - 1)]
        groups = torch.zeros(graph.group_count, dtype=torch.float32, device=nodes.device)
        groups = groups.index_add_(0, graph.group, nodes.to(torch.float32)) > 0
        rows = groups[graph.group][:, None]
        self.last_gradient.masked_fill_(rows, 0.0)
        self.last_update.masked_fill_(rows, 0.0)
        if self.older is not None:
            self.older.masked_fill_(rows, 0.0)
        self.log_scale.copy_(torch.where(groups[:, None], self.initial_log_scale, self.log_scale))
