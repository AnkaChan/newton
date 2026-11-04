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

Chapter 3: :class:`NIOTrainer` with :class:`NIOTrainConfig` and :class:`Perturbation` (``trainer.py``): one update
per iteration on batches of W worlds, the per-world loss and guard, AdamW with the gated step, the all-reduce across
ranks, full-horizon validation and the run record (``report.py``); the (K, H) draws in ``jobs.py``.

Chapter 4: :class:`SceneSourceV5` with :class:`NIOSceneConfig` and the :class:`SceneSource` protocol
(``scenes.py``): today's v5 sampler on the chapter 1 builder, one Newton world per scene, the initial fields of
``fields.py`` written into the seeds, the prescribed motion of the manipulated bodies through ``prescribe``.

Chapter 5: :class:`VolumetricNIO` with :class:`VolumetricConfig` (``volumetric.py``): today's learned iteration as an
optimizer, the network ported under its parameter names (``network.py``, ``csr_attention.py``, ``features.py``,
``frames.py``, ``global_translation.py``, ``hex.py``), the fusion on the chapter 1 tables (``fusion.py``) and the
conversion of a legacy checkpoint (``legacy_checkpoint.py``).
"""

from .builder import ModelBuilderNIO
from .hex_mesh import HexMesh
from .optimizer import NIOOptimizer, NIOStateData
from .scenes import NIOSceneConfig, SceneSource, SceneSourceV5
from .solver import SolverNIO
from .trainer import NIOTrainConfig, NIOTrainer, Perturbation
from .volumetric import VolumetricConfig, VolumetricNIO

__all__ = [
    "HexMesh",
    "ModelBuilderNIO",
    "NIOOptimizer",
    "NIOSceneConfig",
    "NIOStateData",
    "NIOTrainConfig",
    "NIOTrainer",
    "Perturbation",
    "SceneSource",
    "SceneSourceV5",
    "SolverNIO",
    "VolumetricConfig",
    "VolumetricNIO",
]
