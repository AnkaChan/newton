# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ``NeIOOptimizer`` protocol (design chapter 2): an ``nn.Module`` that maps the solver's view of a step to the
update of one iteration. ``SolverNeIO`` knows nothing of its parametrisation; subclasses register under a name and
the solver creates the named one (``NeIOOptimizer.create``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch


@dataclass
class NeIOStateData:
    """The solver's view of one step, SI. Every tensor is a torch view of solver or ``State`` memory (float32).

    The iterates ``particle_q`` and ``body_q`` change in place every iteration; the forces hold minus the gradient of
    the objective at the iterate, refreshed at the start of every iteration. A member is ``None`` when the model has
    no entity of that kind.
    """

    dt: float = 0.0
    particle_q_prev: torch.Tensor | None = None  # [P, 3] positions at step start [m]
    particle_inertia: torch.Tensor | None = None  # [P, 3] inertial target [m]
    particle_q: torch.Tensor | None = None  # [P, 3] the iterate [m]
    particle_forces: torch.Tensor | None = None  # [P, 3] -grad at the iterate [N]; 0 on kinematic rows
    body_q_prev: torch.Tensor | None = None  # [B, 7] poses at step start
    body_inertia_q: torch.Tensor | None = None  # [B, 7] inertial target pose
    body_q: torch.Tensor | None = None  # [B, 7] the iterate (position of the body origin, quaternion xyzw)
    body_forces: torch.Tensor | None = None  # [B, 3] world frame [N]; 0 on kinematic rows
    body_torques: torch.Tensor | None = None  # [B, 3] world frame, about the centre of mass [N m]
    contacts: Any = None  # newton.Contacts or None; not read by the stage 1 optimizers


class NeIOOptimizer(torch.nn.Module):
    """Base class of every optimizer of ``SolverNeIO``.

    Subclasses register with ``@NeIOOptimizer.register("name")`` and are created by the solver as
    ``cls(solver, **options)``. Only :meth:`iterate` is abstract. An optimizer must be capturable (static shapes, no
    host synchronisation), because ``SolverNeIO.step`` is.
    """

    registry: ClassVar[dict[str, type[NeIOOptimizer]]] = {}
    name: ClassVar[str | None] = None

    @classmethod
    def register(cls, name: str):
        """Class decorator: make the subclass available to ``SolverNeIO`` under ``name``."""

        def decorate(subclass):
            existing = NeIOOptimizer.registry.get(name)
            if existing is not None and existing is not subclass:
                raise ValueError(f"NeIOOptimizer name {name!r} is already registered by {existing.__name__}")
            NeIOOptimizer.registry[name] = subclass
            subclass.name = name
            return subclass

        return decorate

    @classmethod
    def create(cls, name: str, solver, **options) -> NeIOOptimizer:
        """The registered optimizer ``name`` constructed for ``solver`` with its own ``options``."""
        if name not in NeIOOptimizer.registry:
            raise ValueError(f"unknown NeIOOptimizer {name!r}; registered: {sorted(NeIOOptimizer.registry)}")
        return NeIOOptimizer.registry[name](solver, **options)

    def __init__(self, solver):
        super().__init__()
        self.solver = solver

    # --------------------------------------------------------------------------------------------- the hooks
    def initialize(self, data: NeIOStateData) -> None:
        """A new time step starts: build the optimizer's own step constants. The history is kept."""

    def iterate(self, data: NeIOStateData, clear_history: bool) -> torch.Tensor:
        """The update of one iteration, SI, world frame: [P, 3] metres for a particle optimizer; [B, 6] for a rigid
        optimizer (translation of the centre of mass [m], rotation vector [rad]). ``clear_history`` is True for the
        first iteration of a time step."""
        raise NotImplementedError

    def commit(self, applied: torch.Tensor) -> None:
        """The update the solver applied (zero rows where it was not finite, truncated where DAT acted)."""

    def reset(self, world_mask) -> None:
        """Clear the own history for the selected worlds (``SolverNeIO.reset``)."""

    def bind(self, solver) -> None:
        """Attach to ``solver`` and rebuild the caches that depend on its model; never create parameters."""
        self.solver = solver
