# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The only module of ``experiments.nio`` that imports ``experiments.lido``.

Every symbol borrowed from the old package is listed here, converted to numpy at the boundary. When a borrowed
piece is redesigned in a later chapter it moves into ``experiments.nio`` and its entry here disappears; the list
is the measure of what the new package still owes the old one.
"""

from __future__ import annotations

import numpy as np
import torch

from experiments.lido import augment as _augment
from experiments.lido import config as _config
from experiments.lido import grid as _grid
from experiments.lido import hex as _hex
from experiments.lido import physics as _physics
from experiments.lido import pinning as _pinning
from experiments.lido import scenes as _scenes
from experiments.lido import scenes_v5 as _scenes_v5
from experiments.lido import shapes as _shapes
from experiments.lido import structs as _structs
from experiments.lido import units as _units

Job = _structs.Job  # the frozen (seed, K, H) of one batch (structs.py:20-24), chapter 3
DISPLACEMENT_SCALE = _augment.DISPLACEMENT_SCALE  # cells per unit of perturbation_scale x strength (augment.py:30)

# the v5 scene sampler, borrowed unchanged so the scenes are bit for bit the campaign's (chapter 4, decision 59)
sample_scene = _scenes_v5.sample_scene  # (master_seed, scene_seed, cfg, validation, mix) -> SceneV5, SI
held_out_scene = _scenes_v5.held_out_scene  # the validation stream, fixed seeds, the final mix
scene_mix = _scenes_v5.scene_mix  # the curriculum mix of an epoch
epoch_scene_seed = _scenes_v5.epoch_scene_seed  # fresh scene seeds every epoch
scene_summary = _scenes_v5.scene_summary  # the run record's view of a scene
rotation_matrix = _scenes_v5.rotation_matrix  # [3, 3] of a unit quaternion (x, y, z, w)
SceneV5 = _scenes_v5.SceneV5
BodySpec = _scenes_v5.BodySpec
pin_mask = _pinning.pin_mask  # the pinned corner lattice and groups of a pin spec
face_spec = _pinning.face_spec  # the spec of a whole lattice face
MANIPULATIONS = _pinning.MANIPULATIONS
shape_library = _shapes.shape_library  # the voxel shapes of a run, built once per process
face_counts = _shapes.face_counts  # exposed voxel faces per direction (the load floor's n_face)
contact_stiffness_floor = _scenes.contact_stiffness_floor  # ke >= m g / (n_face d_max), N/m
lame = _units.lame  # (mu, lambda) of (E, nu)

# unit-cube conventions of `experiments.lido.hex` (local corner k = 4 i + 2 j + l, z fastest; faces -x +x -y +y -z +z;
# the four corners of a face counter-clockwise around the outward normal)
CORNER_OFFSETS: np.ndarray = _hex.CORNER_OFFSETS.numpy().astype(np.int64)  # [8, 3]
FACE_NORMALS: np.ndarray = _hex.FACE_NORMALS.numpy().astype(np.int64)  # [6, 3]
FACE_CORNERS: np.ndarray = _hex.FACE_CORNERS.numpy().astype(np.int64)  # [6, 4]

# cell-graph context windows of `experiments.lido.grid` ("face", "ring1", "ring2")
NEIGHBOURHOODS = _grid.NEIGHBOURHOODS

# shape-function gradients of the unit cell at its 8 Gauss points (`hex.GQ`, [8, 8, 3]: Gauss point, corner, axis;
# F = sum_k x_k (GQ[q, k] / h)^T) and the inversion stiffening of the elastic law (`physics.effective_lambda`)
GQ: np.ndarray = _hex.GQ.numpy().astype(np.float64)  # [8, 8, 3]
INVERSION_LAMBDA_FACTOR: float = float(_physics.INVERSION_LAMBDA_FACTOR)


def cell_graph(cell_lattice: np.ndarray, lattice_shape, neighbourhood: str) -> tuple[np.ndarray, np.ndarray]:
    """Directed cell-graph edges of `experiments.lido.grid.cell_graph` (`grid.py:88`): (edges [2, E] int32 sorted by
    destination with self edges, rest centre offsets src - dst [E, 3] float32 in cells)."""
    edges, _offsets, rest = _grid.cell_graph(
        torch.as_tensor(np.asarray(cell_lattice), dtype=torch.int64),
        tuple(int(v) for v in lattice_shape),
        neighbourhood,
    )
    return edges.numpy().astype(np.int32), rest.numpy().astype(np.float32)


def reference_corners(corner_lattice: np.ndarray, pinned: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """The three corners of the frozen reference frame, `experiments.lido.grid.reference_corners` (`grid.py:334`):
    local corner ids [3] int32 from the pinned set, or the first cell's corners when fewer than three non-collinear
    corners are pinned."""
    out = _grid.reference_corners(
        torch.as_tensor(np.asarray(corner_lattice), dtype=torch.int64),
        torch.as_tensor(np.asarray(pinned), dtype=torch.int64).reshape(-1),
        torch.as_tensor(np.asarray(cells), dtype=torch.int64),
    )
    return out.numpy().astype(np.int32)


# the legacy training configuration (chapter 5, the checkpoint conversion): its defaults fill the keys a saved
# config lacks (`rollout.py:136`), and the keys of removed options that saved configs may still carry
LEGACY_DROPPED_KEYS = _config.LEGACY_DROPPED_KEYS


def legacy_config_defaults() -> dict:
    """Every field of the legacy ``TrainConfig`` at its default (`config.py:20-330`)."""
    return _config.TrainConfig().to_dict()
