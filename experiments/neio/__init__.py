# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NeIO, the Neural Intrinsic Optimizer, as a Newton solver (design document ``notes/neio/neio.md``).

:class:`SolverNeIO` runs the step of ``SolverVBD`` with a learned optimizer in place of the block solves:
:class:`NeIORigid` for articulated rigid bodies, :class:`NeIODeformable` for particles (cloth and tets), both in one
implicit step. Stage 1 is inference only; the two trained networks load unchanged.
"""

from .deformable import NeIODeformable
from .network import NeIONetwork, load_neio_checkpoint
from .optimizer import NeIOOptimizer, NeIOStateData
from .rigid import NeIORigid
from .solver import SolverNeIO

__all__ = [
    "NeIODeformable",
    "NeIONetwork",
    "NeIOOptimizer",
    "NeIORigid",
    "NeIOStateData",
    "SolverNeIO",
    "load_neio_checkpoint",
]
