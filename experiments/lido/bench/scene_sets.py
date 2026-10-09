# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The frozen scene specification of the benchmark (design section 4).

32 held-out scenes from `scenes_v5.sample_scene(BENCH_SEED, index, cfg_variant, validation=True)`, disjoint from the
trainer's scenes (`cfg.seed = 73`, `validation=False`). Three size classes, 8k, 32k and 128k cells, with 12, 12 and
8 scenes; the scene indices are 0-11, 12-23 and 24-31. Inside a class the regimes alternate with the index,
`REGIMES[i % 3]`, which gives 4/4/4 scenes per regime at 8k and 32k and 3/3/2 at 128k, and which balances the two
harvest drivers (even index: driver 0, odd index: driver 1) inside every (class, regime) stream.

Regimes are config overrides on the base config, as `render_scenes.build_scene` does it:

- training: the base config's own final mix (`scene_mix` with no epoch), only `scene_cells` changes;
- collision: free bodies only (no pinned bodies, no beams), drift 0.6 to 1.0 m/s, `mu_f` 0.5 to 1.0, `kappa` 100
  to 1000, the well;
- pinned: pinned fraction 0.8, every manipulation kind with equal weight, pinned contact faces on every pinned body.

A regime stream continues past the 32 scenes for replacements: when a harvest rollout trips a guard, the missing
steps come from `next_in_stream(index)`, the next index of the same (class, regime) stream (indices from 32 on
encode the stream, `scene_spec` decodes them). The harvest steps and the queries per step are fixed here as well.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from dataclasses import dataclass

from .. import pinning
from .schema import BODY_CLASSES, REGIMES, SIZE_CLASSES

BENCH_SEED = 20261008
"""Master seed of `sample_scene`; the trainer uses `cfg.seed = 73`."""
SCENE_COUNT = 32
SIZE_CELLS = {"8k": 8000, "32k": 32000, "128k": 128000}
SCENES_PER_CLASS = {"8k": 12, "32k": 12, "128k": 8}
HARVEST_STEPS = (0, 5, 20, 60, 150, 299)
"""Physical steps of each scene at which a state is harvested (6 per scene, 192 in total)."""
QUERIES_PER_STEP = 8
"""Queries per physical step of the harvest and of the tier B rollouts (`render_scenes.QUERIES_PER_STEP`)."""
STREAM_COUNT = len(SIZE_CLASSES) * len(REGIMES)

REGIME_OVERRIDES: dict[str, dict] = {
    "training": {},
    "collision": {
        "pinned_body_fraction": 0.0,
        "beam_fraction": 0.0,
        "pinned_contact_face_fraction": 0.0,
        "drift_speed_range": (0.6, 1.0),
        "contact_mu_range": (0.5, 1.0),
        "contact_kappa_range": (100.0, 1000.0),
        "world_well": True,
    },
    "pinned": {
        "pinned_body_fraction": 0.8,
        "manipulation_weights": tuple(1.0 / len(pinning.MANIPULATIONS) for _ in pinning.MANIPULATIONS),
        "pinned_contact_face_fraction": 1.0,
    },
}
"""`TrainConfig` fields replaced per regime (`scene_config`); `scene_cells` is set per size class on top."""


@dataclass(frozen=True)
class BenchScene:
    """One scene of the specification: its index (also the `scene_seed`), class, regime, cell budget and driver slot."""

    index: int
    size_class: str
    regime: str
    cells: int
    driver: int
    """0 or 1: which of the two alternating harvest drivers rolls the scene (`index % 2`)."""

    @property
    def seed(self) -> int:
        """The `scene_seed` argument of `sample_scene`: the index itself."""
        return self.index


def _class_offsets() -> dict[str, int]:
    offsets, start = {}, 0
    for c in SIZE_CLASSES:
        offsets[c] = start
        start += SCENES_PER_CLASS[c]
    return offsets


_OFFSETS = _class_offsets()


def scene_spec(index: int) -> BenchScene:
    """The specification of scene `index`: the 32 main scenes for 0 to 31, the stream continuations from 32 on."""
    if index < 0:
        raise ValueError(f"scene index must be >= 0, got {index}")
    if index < SCENE_COUNT:
        for c in SIZE_CLASSES:
            off, n = _OFFSETS[c], SCENES_PER_CLASS[c]
            if off <= index < off + n:
                return BenchScene(index, c, REGIMES[(index - off) % len(REGIMES)], SIZE_CELLS[c], index % 2)
    stream = (index - SCENE_COUNT) % STREAM_COUNT
    c = SIZE_CLASSES[stream // len(REGIMES)]
    return BenchScene(index, c, REGIMES[stream % len(REGIMES)], SIZE_CELLS[c], index % 2)


def scene_table() -> tuple[BenchScene, ...]:
    """The 32 scenes of the set in index order."""
    return tuple(scene_spec(i) for i in range(SCENE_COUNT))


def scene_class(index: int) -> str:
    """The size class of scene `index`."""
    return scene_spec(index).size_class


def scene_regime(index: int) -> str:
    """The regime of scene `index`."""
    return scene_spec(index).regime


def driver_slot(index: int) -> int:
    """Which harvest driver rolls scene `index`: 0 for even, 1 for odd indices (design section 4). A replacement
    scene (index 32 and up) follows its own index parity, not the slot of the scene it replaces, so the driver
    balance inside a (class, regime) stream can shift by one scene per replacement; the manifest records the
    driver per scene and per state."""
    return int(index) % 2


def class_indices(size_class: str) -> list[int]:
    """The main scene indices of a size class."""
    if size_class not in SIZE_CLASSES:
        raise ValueError(f"size class must be one of {SIZE_CLASSES}, got {size_class!r}")
    off = _OFFSETS[size_class]
    return list(range(off, off + SCENES_PER_CLASS[size_class]))


def regime_stream(size_class: str, regime: str) -> Iterator[int]:
    """The scene indices of one (class, regime) stream: the main scenes, then the continuation indices without end."""
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")
    yield from (i for i in class_indices(size_class) if scene_regime(i) == regime)
    stream = SIZE_CLASSES.index(size_class) * len(REGIMES) + REGIMES.index(regime)
    k = 0
    while True:
        yield SCENE_COUNT + stream + k * STREAM_COUNT
        k += 1


def next_in_stream(index: int) -> int:
    """The scene index that follows `index` in its (class, regime) stream: the replacement of a truncated scene."""
    spec = scene_spec(index)
    stream = regime_stream(spec.size_class, spec.regime)
    for i in stream:
        if i == index:
            return next(stream)
    raise ValueError(f"scene {index} is not in its own stream")  # unreachable: every index decodes to a stream


def regime_overrides(regime: str) -> dict:
    """A copy of the config overrides of `regime` (`REGIME_OVERRIDES`)."""
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")
    return dict(REGIME_OVERRIDES[regime])


def scene_config(cfg, index: int, *, cells: int | None = None):
    """The `TrainConfig` variant of scene `index`: `cfg` with `scene_cells` of the size class (or `cells`, for small
    test scenes) and the regime overrides. `cfg` is the base config of the evaluated run."""
    spec = scene_spec(index)
    over = {"scene_cells": int(spec.cells if cells is None else cells), **regime_overrides(spec.regime)}
    return dataclasses.replace(cfg, **over)


def sample_bench_scene(cfg, index: int, *, cells: int | None = None):
    """The scene of `index`: `sample_scene(BENCH_SEED, index, scene_config(cfg, index), validation=True)`."""
    from .. import scenes_v5

    return scenes_v5.sample_scene(BENCH_SEED, int(index), scene_config(cfg, index, cells=cells), validation=True)


def body_classes(scene) -> list[str]:
    """Per body of a `SceneV5`, its class in `BODY_CLASSES`: "beam" for a pinned beam, "pinned_held" for a pinned
    body whose manipulation is held or hanging, "manipulated" for the other pinning modes (translate, rotate,
    separate), "resting" for a free body placed at rest, "free" otherwise."""
    out = []
    for b in scene.bodies:
        if getattr(b, "beam", False):
            out.append("beam")
        elif b.pinned:
            kind = (getattr(b, "manipulation", None) or {}).get("kind", "held")
            out.append("pinned_held" if kind in ("held", "hanging") else "manipulated")
        elif getattr(b, "resting", False):
            out.append("resting")
        else:
            out.append("free")
    assert all(c in BODY_CLASSES for c in out)
    return out


__all__ = [
    "BENCH_SEED",
    "HARVEST_STEPS",
    "QUERIES_PER_STEP",
    "REGIME_OVERRIDES",
    "SCENES_PER_CLASS",
    "SCENE_COUNT",
    "SIZE_CELLS",
    "BenchScene",
    "body_classes",
    "class_indices",
    "driver_slot",
    "next_in_stream",
    "regime_overrides",
    "regime_stream",
    "sample_bench_scene",
    "scene_class",
    "scene_config",
    "scene_regime",
    "scene_spec",
    "scene_table",
]
