# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NIO rebuilt natively on Newton (design document ``notes/refactor/refactor.md``).

Chapter 1: :class:`HexMesh` (the lattice input type) and :class:`ModelBuilderNIO` (``add_nio_body``, ``pin_corners``,
``finalize``), which put a hex body on the model as Newton custom frequencies ``nio:body``, ``nio:corner``,
``nio:hex``, ``nio:edge``, ``nio:face``, ``nio:proxy`` and ``nio:proxy_tri``. The old package ``experiments.lido``
stays untouched; what this package still borrows from it is listed in ``_legacy.py``.

Chapter 2: :class:`SolverNIO` (the Newton solver: physical state, the SI physical objective of ``objective.py``, the
detection placeholder, the step loop) and the :class:`NIOOptimizer` protocol (``optimizer.py``) with its input
:class:`NIOStateData`; no optimizer implementation yet.
"""

from .builder import ModelBuilderNIO
from .hex_mesh import HexMesh
from .optimizer import NIOOptimizer, NIOStateData
from .solver import SolverNIO

__all__ = ["HexMesh", "ModelBuilderNIO", "NIOOptimizer", "NIOStateData", "SolverNIO"]
