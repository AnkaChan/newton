# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The NIOOptimizer protocol of design chapter 2: an ``nn.Module`` that maps the solver's physical view of a step to
the displacement of one iteration. The solver knows nothing of its parametrisation; subclasses register under a
name and ``SolverNIO`` creates the named one (``NIOOptimizer.create``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch


@dataclass
class NIOStateData:
    """The solver's physical view of one step, SI, every tensor a view of solver or ``State`` memory (float32 [N, 3]).

    ``corner_q`` is the iterate, a view of ``state_out.nio.corner_q`` that every iteration changes in place;
    ``corner_forces`` holds -grad of the physical objective at ``corner_q``, refreshed at the start of every iteration.
    """

    dt: float
    corner_q_prev: torch.Tensor  # positions at step start [m]
    corner_qd_prev: torch.Tensor  # velocities at step start [m/s]
    inertia: torch.Tensor  # inertial prediction y = q + (qd + (g + f / m) dt) dt; pinned rows y = q [m]
    corner_q: torch.Tensor  # the iterate [m]
    corner_forces: torch.Tensor  # -grad of the objective at corner_q [N]; 0 on pinned rows
    contacts: Any = None  # placeholder until chapter 3


class NIOOptimizer(torch.nn.Module):
    """Base class of every neural (or test) optimizer of ``SolverNIO``.

    Subclasses register with ``@NIOOptimizer.register("name")`` and are created by the solver as
    ``cls(solver, **optimizer_options)``. Only :meth:`iterate` is abstract; the other hooks default to no-ops, so a
    stateless optimizer implements one method. An optimizer must be capturable (static shapes, no host
    synchronisation), because ``SolverNIO.step`` is.
    """

    registry: ClassVar[dict[str, type[NIOOptimizer]]] = {}
    name: ClassVar[str | None] = None

    @classmethod
    def register(cls, name: str):
        """Class decorator: make the subclass available to ``SolverNIO(optimizer=name)``."""

        def decorate(subclass):
            existing = NIOOptimizer.registry.get(name)
            if existing is not None and existing is not subclass:
                raise ValueError(f"NIOOptimizer name {name!r} is already registered by {existing.__name__}")
            NIOOptimizer.registry[name] = subclass
            subclass.name = name
            return subclass

        return decorate

    @classmethod
    def create(cls, name: str, solver, **options) -> NIOOptimizer:
        """The registered optimizer ``name`` constructed for ``solver`` with its own ``options``."""
        if name not in NIOOptimizer.registry:
            raise ValueError(f"unknown NIOOptimizer {name!r}; registered: {sorted(NIOOptimizer.registry)}")
        return NIOOptimizer.registry[name](solver, **options)

    def __init__(self, solver, **options):
        super().__init__()
        if options:
            raise TypeError(f"{type(self).__name__} takes no options, got {sorted(options)}")
        self.solver = solver

    # --------------------------------------------------------------------------------------------- the hooks
    def initialize(self, data: NIOStateData) -> None:
        """A new physical step starts: build the optimizer's own step constants. The history is kept."""

    def iterate(self, data: NIOStateData, clear_history: bool) -> torch.Tensor:
        """The displacement of one iteration [N, 3] in metres, 0 on pinned rows. ``clear_history``: the stored
        history (gradients, updates) belongs to another candidate or objective and must be dropped first."""
        raise NotImplementedError

    def commit(self, displacement: torch.Tensor) -> None:
        """The displacement the solver applied (0 in the rows that were not finite): update the own history."""

    def reset(self, world_mask) -> None:
        """Clear the own state for the selected worlds (``SolverNIO.reset``)."""

    def bind(self, solver) -> None:
        """Attach to ``solver`` and rebuild the caches that depend on its model (history buffers, graphs, CSR
        tables); never create parameters. ``SolverNIO.__init__`` calls it for the optimizer it creates and for an
        instance it receives, so one instance outlives the models of a training run (chapter 2, amended for
        chapter 3, decision 47). The base keeps only the solver; a subclass with model-sized caches overrides it."""
        self.solver = solver
