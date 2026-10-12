# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The held-out state set (design sections 4 and 5): harvest, records, manifest, restore, drift guard.

Harvest (`harvest`). The 32 scenes of `scene_sets` are rolled from placement with `QUERIES_PER_STEP` eager queries
per step, no candidate noise, the run's own translation and the training guards (`blowup_energy_factor`,
`reset_penetration_r`, a non-finite energy; `guard`). Two drivers alternate: even scene indices use driver 0, odd
indices driver 1 (`scene_sets.driver_slot`), so no checkpoint is scored only on its own trajectory. At every step
of `HARVEST_STEPS` the step start becomes a record. A state is skipped when `RMS|Y - x*| < 1e-3` cells or
`Phi(Y) - Phi* < 100` loss floors (`skip_state`); the next step replaces it, so the harvest also captures the
`spare_steps` steps after every harvest step. On a guard trip during step `s` the states of the steps before `s`
stay, the scene is marked truncated at `s`, the steps from `s` on come from the next unused scene of the same regime
stream (`replacement_plan`) and the manifest lists the replacement.

The build runs in phases, one worker per device: (1) the rollouts, which write raw captures under `<out>/raw/`
and one JSON per scene; (2) the index assignment in the parent, in (scene, step) order; (3) the references
(`reference.solve_reference`) with the skip rule, the two-start subsample and the final `state_NNNN.pt` files;
(3b) the regime-wide second start where a regime's flagged fraction exceeds the threshold; (4) the manifest. Every
phase skips the work whose files are already present, so an interrupted build resumes.

Record (`StateRecord`, `save_record`, `load_record`): `state_NNNN.pt` with the scene index, step and driver, `X`,
`V`, `X_prev`, `Y`, the history `hist_grad`, `hist_update` ([C,7,3] float32) and `hist_valid` as the driver left
them, the manipulation time, the compact pair list (every `Pairs` field), the `Material` tensors, the optional noise
seed, `x*` in float64, `Phi*`, `Phi(Y)`, `gX(Y)`, the floors, the body classes and the certificate. `C_prev` is not
stored; the float32 `prepare` rebuilds it from `X`. `manifest.json` (`schema.Manifest`) holds the seeds, the
configs, both driver hashes, the code commit, the device name, the torch version and the sha256 of every file.

Restore (`restore_state`): the scene batch is rebuilt from the record's scene, `Step.prepare` runs on the restored
`X`, `V`, then the stored pairs replace the detected ones (a mismatch sets a flag), the history is installed,
`batch.E, batch.gX = physics.energy_and_grad(batch, batch.x)` is recomputed and `Step._check_picard` reruns.

Drift guard (`drift_guard`): `run` re-checks `Phi(x*)` and the projected residual of every state in float64 and
refuses to score on a mismatch above 1e-8 relative. `run` never rebuilds a set; a reference-settings change bumps
`Manifest.set_version`.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import math
import os
import random
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .. import contact, physics
from ..structs import _MATERIAL_TENSORS, Material, Pairs
from . import reference, scene_sets
from .schema import (
    CheckpointInfo,
    DriftGuardResult,
    Manifest,
    ReferenceSettings,
    SceneEntry,
    StateRecordMeta,
    code_commit,
    device_name,
    file_sha256,
    torch_version,
    utc_now,
)

Tensor = torch.Tensor

RECORD_NAME = "state_{index:04d}.pt"
MANIFEST_NAME = "manifest.json"
RAW_DIR = "raw"
"""Sub-directory of the set that holds the raw captures and the per-scene and per-state JSON of a build."""
RAW_NAME = "scene_{scene_index:04d}_step_{step:03d}.pt"
SCENE_JSON = "scene_{scene_index:04d}.json"
STATE_JSON = "state_{index:04d}.json"
SKIPPED_SUFFIX = ".skipped.json"
"""Marker next to a raw capture whose reference was solved and skipped; the capture then holds the reference and a
resumed build keeps it instead of solving it again (2026-10-09: a skipped body-contact state cost 15 to 27 minutes
per attempt on the Colossus box)."""
PAIR_FIELDS = (
    "token_offsets",
    "sample",
    "cell",
    "obj",
    "partner_point",
    "partner_normal",
    "kind",
    "radius",
    "anchor",
    "valid",
    "partner_body",
    "partner_face",
)
"""The `Pairs` tensor fields stored in a record (the compact layout; `padded`, `attn_*` and `overflow` are rebuilt)."""
SCENE_FIELDS = ("plane_n", "plane_d", "plane_present", "points", "normals", "radii", "point_offsets", "faces")
"""The `ContactScene` tensors stored in a record (`extra["contact_scene"]`), so the static partners the float32 solver
saw are installed on restore instead of rebuilt by `scenes_v5.realise` on the target device."""
SPARE_STEPS = 2
"""Steps captured after every harvest step as replacements of a skipped state (design section 4)."""
MAX_REPLACEMENTS = 4
"""Replacement rounds of one regime stream before the missing steps stay missing."""


@dataclass
class StateRecord:
    """The content of one `state_NNNN.pt`: the metadata plus the tensors (CPU, float32 unless noted)."""

    meta: StateRecordMeta
    scene: dict
    """`dataclasses.asdict(SceneV5)`: rebuilds the batch (`scenes_v5.SceneV5.from_dict`)."""
    config: dict
    """The `TrainConfig.to_dict()` variant the scene was sampled with (`scene_sets.scene_config`)."""
    X: Tensor
    V: Tensor
    X_prev: Tensor
    Y: Tensor
    """Stored and checked bitwise against the restored `prepare`."""
    hist_grad: Tensor
    hist_update: Tensor
    hist_valid: Tensor
    manipulation_step: int
    pairs: dict[str, Tensor]
    """`PAIR_FIELDS` of the step's compact pair list."""
    material: dict
    """The `Material` tensor fields (`structs._MATERIAL_TENSORS`) and `si`."""
    E: Tensor
    """`Phi(Y)` per object [O] as the float32 `prepare` computed it."""
    gX: Tensor
    """`gX(Y)` [N,3] float32."""
    x_star: Tensor | None = None
    """[N,3] float64; None before the reference is solved."""
    load: Tensor | None = None
    """The lagged friction load at `x*` [Q] float64."""
    wall_active: Tensor | None = None
    """[Q] bool at `x*`."""
    noise: Tensor | None = None
    """The candidate-noise field of the noisy pass [N,3]; None in this version."""
    extra: dict = field(default_factory=dict)
    """Small extras: `manip_step` [O] int64 (the per-body manipulation clock), `contact_scene` (the `SCENE_FIELDS`
    tensors of the batch's `ContactScene`), `pair_mismatch` (the restore flag of the build)."""


# ----------------------------------------------------------------------------------------------- records


def record_path(set_dir: str | Path, index: int) -> Path:
    """`<set_dir>/state_NNNN.pt`."""
    return Path(set_dir) / RECORD_NAME.format(index=int(index))


def _json_safe(value):
    """`value` through a JSON round trip: tuples become lists, so `torch.load(weights_only=True)` accepts it."""
    return json.loads(json.dumps(value))


def _cpu(t: Tensor) -> Tensor:
    return t.detach().to("cpu", copy=True)


def _to_cpu_tree(value):
    """`value` with every tensor in it (also inside a dict) detached on the CPU; other values unchanged."""
    if isinstance(value, Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _to_cpu_tree(v) for k, v in value.items()}
    return value


def _to_device_tree(value, device):
    """`value` with every tensor in it (also inside a dict) moved to `device`; other values unchanged."""
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _to_device_tree(v, device) for k, v in value.items()}
    return value


def capture_record(batch, step, meta: StateRecordMeta, scene, cfg_variant) -> StateRecord:
    """A `StateRecord` of the batch's current step start (after `Step.prepare` or `advance`): the state, the history
    as the driver left it, the compact pairs, the material and the energy pass of `Y`. Tensors are copied to the
    CPU. `step` is the `Step` that drives the scene (its `pair_capacity` must be False: compact pairs)."""
    if getattr(step, "pair_capacity", False):
        raise ValueError("capture_record needs compact pairs: build the driving Step with pair_capacity=False")
    pairs = batch.pairs
    stored_pairs = {name: _cpu(getattr(pairs, name)) for name in PAIR_FIELDS}
    material = {name: _cpu(getattr(batch.material, name)) for name in _MATERIAL_TENSORS}
    material["si"] = _json_safe(list(batch.material.si))
    manip = batch.manip_step.detach().to("cpu", torch.int64).clone()
    contact_scene = {name: _cpu(getattr(batch.scene, name)) for name in SCENE_FIELDS}
    meta.cells = int(batch.C)
    meta.bodies = int(batch.O)
    meta.body_class = scene_sets.body_classes(scene)
    meta.pair_count = int(pairs.count)
    meta.Phi_Y = float(batch.E.detach().to(torch.float64).sum())
    meta.manipulation_step = int(manip.max()) if manip.numel() else 0
    return StateRecord(
        meta=meta,
        scene=_json_safe(dataclasses.asdict(scene)),
        config=_json_safe(cfg_variant.to_dict()),
        X=_cpu(batch.X),
        V=_cpu(batch.V),
        X_prev=_cpu(batch.X_prev),
        Y=_cpu(batch.Y),
        hist_grad=_cpu(batch.hist_grad),
        hist_update=_cpu(batch.hist_update),
        hist_valid=_cpu(batch.hist_valid),
        manipulation_step=meta.manipulation_step,
        pairs=stored_pairs,
        material=material,
        E=_cpu(batch.E),
        gX=_cpu(batch.gX),
        extra={"manip_step": manip, "contact_scene": contact_scene},
    )


_TENSOR_FIELDS = ("X", "V", "X_prev", "Y", "hist_grad", "hist_update", "hist_valid", "E", "gX")
_OPTIONAL_TENSOR_FIELDS = ("x_star", "load", "wall_active", "noise")


def save_record(record: StateRecord, path: str | Path) -> str:
    """`torch.save` the record (metadata as a dict, tensors as they are) through a temporary file; returns the
    sha256 of the written file and writes it into `record.meta.sha256`. The file's own copy of the metadata carries
    no hash (the file cannot contain its own digest); the manifest entry does."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dataclasses.replace(record.meta, sha256=None)
    data = {
        "meta": meta.to_dict(),
        "scene": record.scene,
        "config": record.config,
        "manipulation_step": int(record.manipulation_step),
        "pairs": {k: v.detach().cpu() for k, v in record.pairs.items()},
        "material": {k: (v.detach().cpu() if isinstance(v, Tensor) else v) for k, v in record.material.items()},
        "extra": {k: _to_cpu_tree(v) for k, v in record.extra.items()},
    }
    for name in _TENSOR_FIELDS:
        data[name] = getattr(record, name).detach().cpu()
    for name in _OPTIONAL_TENSOR_FIELDS:
        value = getattr(record, name)
        data[name] = None if value is None else value.detach().cpu()
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(data, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    digest = file_sha256(path)
    record.meta.sha256 = digest
    return digest


def load_record(path: str | Path, device="cpu") -> StateRecord:
    """The record of `path` with its tensors on `device`."""
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    to = lambda t: t.to(device)  # noqa: E731
    optional = {name: (None if data[name] is None else to(data[name])) for name in _OPTIONAL_TENSOR_FIELDS}
    return StateRecord(
        meta=StateRecordMeta.from_dict(data["meta"]),
        scene=data["scene"],
        config=data["config"],
        manipulation_step=int(data["manipulation_step"]),
        pairs={k: to(v) for k, v in data["pairs"].items()},
        material={k: (to(v) if isinstance(v, Tensor) else v) for k, v in data["material"].items()},
        extra={k: _to_device_tree(v, device) for k, v in data.get("extra", {}).items()},
        **{name: to(data[name]) for name in _TENSOR_FIELDS},
        **optional,
    )


def record_sha256(path: str | Path) -> str:
    """sha256 of a record file (`schema.file_sha256`)."""
    return file_sha256(path)


# ----------------------------------------------------------------------------------------------- restore


def batch_from_record(record: StateRecord, grids, aug, device):
    """A fresh scene batch of the record's scene (`runner.scene_batch` on `SceneV5.from_dict(record.scene)`) with
    `X`, `V`, `X_prev` set from the record, the stored `Material` tensors and the stored `ContactScene` tensors
    (`SCENE_FIELDS`; a record without them keeps the rebuilt scene) installed and `manip_step` restored; no
    step-constant tier yet."""
    from ..config import TrainConfig
    from ..runner import scene_batch
    from ..scenes_v5 import SceneV5
    from ..structs import ContactScene

    scene = SceneV5.from_dict(record.scene)
    cfg = TrainConfig.from_dict(record.config)
    device = torch.device(device)
    b = scene_batch(scene, grids, aug, device, physical_floor=cfg.physical_floor)
    b.X = record.X.to(device).clone()
    b.V = record.V.to(device).clone()
    b.X_prev = record.X_prev.to(device).clone()
    b.x = b.X.clone()
    tensors = {name: record.material[name].to(device).clone() for name in _MATERIAL_TENSORS}
    b.material = Material(**tensors, si=[dict(d) for d in record.material["si"]])
    stored_scene = record.extra.get("contact_scene")
    if stored_scene is not None:
        b.scene = ContactScene(**{name: stored_scene[name].to(device).clone() for name in SCENE_FIELDS})
    manip = record.extra.get("manip_step")
    if manip is not None:
        b.manip_step = manip.detach().to("cpu", torch.int64).clone()
    else:
        b.manip_step = torch.full((b.O,), int(record.manipulation_step), dtype=torch.int64)
    return b


def restore_state(step, batch, record: StateRecord) -> bool:
    """Install the record's step on `batch`: `step.prepare(batch, batch.active, None)` builds the step constants and
    detects pairs on the restored `X`, `V`; the stored pairs then replace the detected ones (the return value is
    True on a mismatch of the pair lists), `Y` is checked bitwise, the history tensors and `hist_valid` are installed,
    `batch.x = Y`, `batch.E, batch.gX = physics.energy_and_grad(batch, batch.x)` and `step._check_picard(batch)`
    rerun. `physics.DETERMINISTIC` must be True around the call (tier A sets it)."""
    if getattr(step, "pair_capacity", False):
        raise ValueError("restore_state needs compact pairs: build the Step with pair_capacity=False")
    device = batch.device
    with torch.no_grad():
        step.prepare(batch, batch.active, None)
        Y = record.Y.to(device)
        if not torch.equal(batch.Y, Y):
            raise ValueError("restore_state: the restored prepare does not reproduce the stored Y bitwise")
        stored = pairs_from_record(record, batch)
        mismatch = not pairs_match(stored, batch.pairs)
        batch.pairs = stored
        batch.hist_grad.copy_(record.hist_grad.to(device))
        batch.hist_update.copy_(record.hist_update.to(device))
        batch.hist_valid.copy_(record.hist_valid.to(device))
        batch.x = batch.Y.clone()
        batch.last_translation = None
        E, gX = physics.energy_and_grad(batch, batch.x)
        batch.E, batch.gX = E, gX
        if batch.any_free:
            step._check_picard(batch)
    return mismatch


def pairs_from_record(record: StateRecord, batch):
    """A `Pairs` on the batch's device from the record's `PAIR_FIELDS` (compact layout, `padded=False`)."""
    device = batch.device
    fields = {name: record.pairs[name].to(device).clone() for name in PAIR_FIELDS}
    return Pairs(**fields, padded=False)


def _pair_key(p) -> Tensor:
    """[Q,4] int64 rows (sample, kind, partner_body, partner_face) of the valid pairs of a compact list."""
    if p is None or p.count == 0:
        return torch.zeros(0, 4, dtype=torch.int64)
    rows = torch.stack([p.sample, p.kind, p.partner_body, p.partner_face], 1).to("cpu", torch.int64)
    return rows[p.valid.cpu()]


def pairs_match(a, b) -> bool:
    """Whether two compact pair lists hold the same (sample, kind, partner_body, partner_face) rows."""
    ka, kb = _pair_key(a), _pair_key(b)
    return ka.shape == kb.shape and bool(torch.equal(ka, kb))


# ----------------------------------------------------------------------------------------------- harvest


def step_cap_source(ck: dict, cfg, path: str | Path | None) -> str:
    """Where `rollout.checkpoint_step_cap` takes the cap from, in its order: "checkpoint" (the saved `step_cap`),
    "max_step_size" (no ramp state: a checkpoint from before the ramp), "report.json" (the epoch's record next to
    the checkpoints directory) or "ramp" (the formula at the saved ramp state)."""
    if ck.get("step_cap") is not None:
        return "checkpoint"
    if ck.get("step_cap_state") is None:
        return "max_step_size"
    if path is not None and ck.get("epoch") is not None:
        report = Path(path).resolve().parent.parent / "report.json"
        if report.is_file():
            try:
                for e in json.loads(report.read_text()).get("epochs", []):
                    cap = (e.get("regime") or {}).get("step_cap", e.get("step_cap"))
                    if e.get("epoch") == ck["epoch"] and cap is not None:
                        return "report.json"
            except (OSError, ValueError):
                pass
    return "ramp"


def driver_info(path: str | Path, label: str | None = None, device="cpu") -> CheckpointInfo:
    """`CheckpointInfo` of a checkpoint file: label (`cli.checkpoint_label` by default), path, sha256, epoch, the
    step cap and its source (`rollout.checkpoint_step_cap` order: checkpoint key, report.json, ramp formula)."""
    from .. import rollout
    from ..config import TrainConfig
    from .cli import checkpoint_label

    path = Path(path)
    ck = rollout.load_checkpoint(str(path))
    cfg = TrainConfig.from_dict(dict(ck["config"])) if "config" in ck else TrainConfig()
    epoch = ck.get("epoch")
    return CheckpointInfo(
        label=label or checkpoint_label(path),
        path=str(path),
        sha256=file_sha256(path),
        epoch=None if epoch is None else int(epoch),
        step_cap=float(rollout.checkpoint_step_cap(ck, cfg, str(path))),
        step_cap_source=step_cap_source(ck, cfg, path),
    )


def scene_floor(material: dict) -> float:
    """The loss floor the skip rule multiplies: the LARGEST per-body loss floor of the scene (2026-10-09). The sum
    over the bodies, used before, made 100 floors as large as the whole energy descent of an 8k-cell scene with 20
    bodies, and the pilot on the GB300 skipped every state; the largest body's floor keeps the rule's meaning,
    "nothing left to measure", for one settled body."""
    return float(material["floor"].to(torch.float64).max())


def skip_state(rms_Y_star: float, Phi_Y: float, Phi_star: float, floor: float, settings: ReferenceSettings) -> bool:
    """The skip rule of design section 4: `RMS|Y - x*| < skip_rms_cells` or `Phi(Y) - Phi* < skip_energy_floors x
    floor` (`scene_floor`: the largest per-body loss floor). `Phi_Y` must be the frozen-load energy at `Y` under
    the load of `Phi_star` (`ReferenceSolution.Phi_Y`), the same energy tier A's `r_K` divides by; the stored
    float32 `Phi(Y)` carries the friction load at `Y` and differs on frictional states."""
    if rms_Y_star < settings.skip_rms_cells:
        return True
    return (Phi_Y - Phi_star) < settings.skip_energy_floors * floor


def reference_load(record: StateRecord, device) -> Tensor:
    """The lagged friction load at `x*` of a record with a reference, [Q] float64 on `device`. Raises when the
    record has a certificate but no stored load: `contact.pair_energies(load=None)` would recompute `f_n` and the
    drift guard and tier A would then score a different energy than the certificate's."""
    if record.meta.certificate is not None and record.load is None:
        raise ValueError(
            f"state {record.meta.index} has a reference but no stored load: rebuild the set with `attach_reference`"
        )
    Q = int(record.pairs["sample"].shape[0])
    if record.load is None:
        return torch.zeros(Q, dtype=torch.float64, device=device)
    return record.load.to(device, torch.float64)


def guard(batch, cfg) -> str | None:
    """The training guards on the batch's committed query (`runner.SceneRunner._guard`), as a `FAILURE_KINDS` name:
    "nonfinite" when an energy is not finite, "blowup_energy" when a body's energy exceeds `blowup_energy_factor`
    x its loss floor, "penetration" when the deepest penetration over the step's pairs exceeds `reset_penetration_r`
    sample radii (0 = off); None otherwise."""
    E = batch.E
    if not bool(torch.isfinite(E).all()):
        return "nonfinite"
    if bool((E > cfg.blowup_energy_factor * batch.material.floor).any()):
        return "blowup_energy"
    if cfg.reset_penetration_r > 0.0 and batch.pairs is not None and batch.pairs.count > 0:
        deepest = float(contact.penetration(batch, batch.x).max())
        if not deepest <= cfg.reset_penetration_r:
            return "penetration"
    return None


def _release(batch) -> None:
    batch.release()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def harvest_scene(
    step,
    cfg,
    scene_index: int,
    *,
    grids,
    aug,
    device,
    steps: tuple[int, ...],
    queries_per_step: int,
    cells: int | None = None,
    spare_steps: int = 0,
    driver: str = "",
) -> tuple[list[tuple[int, object]], int | None]:
    """Roll scene `scene_index` (`scene_sets.sample_bench_scene`) with `step` and capture the step start at every
    step in `steps` and at the `spare_steps` steps after each (the replacements of a skipped state). Returns
    `(captures, truncated_at)`: `captures` is a list of `(step, StateRecord)` without a reference yet, in step
    order; `truncated_at` is the step whose queries tripped a guard (`blowup_energy_factor`, `reset_penetration_r`,
    a non-finite energy) or None. The captures of the steps from `truncated_at` on are dropped. `cells` overrides
    the size class's cell budget (small test scenes); `driver` is the label written into the metadata."""
    from ..runner import scene_batch

    spec = scene_sets.scene_spec(scene_index)
    cfg_variant = scene_sets.scene_config(cfg, scene_index, cells=cells)
    scene = scene_sets.sample_bench_scene(cfg, scene_index, cells=cells)
    wanted = sorted({int(s) + d for s in steps for d in range(int(spare_steps) + 1)})
    last = wanted[-1]
    batch = scene_batch(scene, grids, aug, device, physical_floor=cfg_variant.physical_floor)
    captures: list[tuple[int, object]] = []
    truncated_at = None
    try:
        with torch.no_grad():
            step.prepare(batch, batch.active, None)
            for s in range(last + 1):
                if s in wanted:
                    meta = StateRecordMeta(
                        index=-1,
                        scene_index=int(scene_index),
                        step=int(s),
                        driver=driver,
                        size_class=spec.size_class,
                        regime=spec.regime,
                        file=RAW_NAME.format(scene_index=int(scene_index), step=int(s)),
                    )
                    captures.append((s, capture_record(batch, step, meta, scene, cfg_variant)))
                tripped = None
                for _ in range(int(queries_per_step)):
                    step.commit(batch, step.query(batch))
                    tripped = guard(batch, cfg_variant)
                    if tripped is not None:
                        break
                if tripped is not None:
                    truncated_at = s
                    print(f"harvest: scene {scene_index} tripped the {tripped} guard at step {s}", flush=True)
                    captures = [(t, r) for t, r in captures if t < s]
                    break
                if s == last:
                    break
                X_p, V_p = batch.advance_prescribed(batch.active)
                step.advance(batch, batch.active, None, prescribed=X_p, prescribed_velocity=V_p)
    finally:
        _release(batch)
        del batch
    return captures, truncated_at


def stream_continuation(index: int, *, used: set[int] = frozenset()) -> int:
    """The replacement index of a truncated scene `index`: the continuation of its (class, regime) stream at the
    scene's own position, `SCENE_COUNT + stream + STREAM_COUNT x (p + j n)` with `p` the position of the scene
    among the stream's `n` main scenes (a continuation at position `k` has `p = k mod n` and the next round
    `j`), skipping indices in `used`. Every main scene of a stream owns its own chain of continuation indices, so
    workers on different devices never pick the same replacement.

    `scene_sets.next_in_stream` names the next index of the stream, which for a main scene is another main scene of
    the set; taking it would duplicate that scene's states, so the replacements come from the continuations only."""
    spec = scene_sets.scene_spec(int(index))
    main = [i for i in scene_sets.class_indices(spec.size_class) if scene_sets.scene_regime(i) == spec.regime]
    n = len(main)
    stream = scene_sets.SIZE_CLASSES.index(spec.size_class) * len(scene_sets.REGIMES) + scene_sets.REGIMES.index(
        spec.regime
    )
    if int(index) in main:
        k = main.index(int(index))
    else:
        k = (int(index) - scene_sets.SCENE_COUNT - stream) // scene_sets.STREAM_COUNT + n
    while True:
        candidate = scene_sets.SCENE_COUNT + stream + k * scene_sets.STREAM_COUNT
        if candidate not in used:
            return candidate
        k += n


def replacement_plan(
    scenes: list[SceneEntry], truncated: dict[int, int], steps: tuple[int, ...], *, reserved: set[int] | None = None
) -> list[SceneEntry]:
    """The replacement entries for truncated scenes: for each truncated scene without a replacement yet, the
    continuation of its regime stream (`stream_continuation`, skipping the indices of `scenes` and `reserved`)
    supplies the steps at or beyond the truncation step; the entries carry `replacement_for` and the originals get
    `replaced_by` and `truncated_at`. A truncated scene with no missing step gets no replacement. `cells` of a new
    entry is the class budget and `bodies` 0 until the scene is sampled."""
    used = {int(e.scene_index) for e in scenes} | {int(i) for i in (reserved or ())}
    by_index = {int(e.scene_index): e for e in scenes}
    plan: list[SceneEntry] = []
    for index, at in sorted(truncated.items()):
        original = by_index.get(int(index))
        if original is None or original.replaced_by is not None:
            continue
        missing = [int(s) for s in steps if int(s) >= int(at)]
        original.truncated_at = int(at)
        if not missing:
            continue
        replacement = stream_continuation(int(index), used=used)
        used.add(replacement)
        rspec = scene_sets.scene_spec(replacement)
        entry = SceneEntry(
            scene_index=replacement,
            size_class=rspec.size_class,
            regime=rspec.regime,
            driver="",
            cells=int(rspec.cells),
            bodies=0,
            seed=rspec.seed,
            replacement_for=int(index),
            config_overrides={"scene_cells": int(rspec.cells), **scene_sets.regime_overrides(rspec.regime)},
        )
        original.replaced_by = replacement
        plan.append(entry)
    return plan


# ----------------------------------------------------------------------------------------------- build phases


def _raw_dir(out: Path) -> Path:
    return out / RAW_DIR


def _write_json(path: Path, data) -> None:
    from ..report import atomic_write

    atomic_write(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def _interleave_by_class(items: list, size_class) -> list:
    """`items` reordered so the size classes alternate (one of each class in turn): a round-robin split over the
    devices then gives every device a share of every class."""
    by_class: dict[str, list] = {}
    for item in items:
        by_class.setdefault(size_class(item), []).append(item)
    order = [c for c in scene_sets.SIZE_CLASSES if c in by_class] + [
        c for c in by_class if c not in scene_sets.SIZE_CLASSES
    ]
    out, k = [], 0
    while any(by_class[c] for c in order):
        c = order[k % len(order)]
        if by_class[c]:
            out.append(by_class[c].pop(0))
        k += 1
    return out


def _split(items: list, n: int) -> list[list]:
    return [items[i::n] for i in range(n)] if n > 0 else [list(items)]


def _run_workers(fn, payloads: list[dict]) -> list:
    """`fn(payload)` for every payload: inline for one payload, else one spawned process per payload (one device
    each). Returns the results in payload order."""
    payloads = [p for p in payloads if p.get("items")]
    if len(payloads) <= 1:
        return [fn(p) for p in payloads]
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    with ctx.Pool(len(payloads)) as pool:
        return pool.map(fn, payloads)


def _driver_step(path: str, device, solver: str = "auto"):
    """`(Step, label)` of a driver checkpoint: the network through `rollout.load_network` (the trained step cap
    restored), the run's own translation, no candidate noise, compact pairs."""
    from .. import rollout
    from ..fusion import Fusion
    from ..step import Step, translation_options
    from .cli import checkpoint_label

    net, dcfg = rollout.load_network(str(path), device=device)
    step = Step(net, Fusion(solver=solver, batched=True), None, noise_prob=0.0, **translation_options(dcfg))
    return step, checkpoint_label(path)


def _scene_entry(scene_index: int, driver: str, cfg, cells: int | None) -> SceneEntry:
    spec = scene_sets.scene_spec(scene_index)
    return SceneEntry(
        scene_index=int(scene_index),
        size_class=spec.size_class,
        regime=spec.regime,
        driver=driver,
        cells=int(spec.cells if cells is None else cells),
        bodies=0,
        seed=spec.seed,
        config_overrides={
            "scene_cells": int(spec.cells if cells is None else cells),
            **scene_sets.regime_overrides(spec.regime),
        },
    )


def _rollout_worker(payload: dict) -> list[dict]:
    """Phase 1 on one device: roll every main scene of `payload["items"]` and its replacement chain, write the raw
    captures and one JSON per scene (`SCENE_JSON`: the entry, the harvest steps it supplies and the capture files).
    Returns the scene JSON data in order (main scene, then its replacements)."""
    from ..augment import Augmenter
    from ..config import TrainConfig
    from ..grid import GridCache

    cfg = TrainConfig.from_dict(payload["cfg"])
    device = torch.device(payload["device"])
    out = Path(payload["out"])
    raw = _raw_dir(out)
    raw.mkdir(parents=True, exist_ok=True)
    steps = tuple(int(s) for s in payload["steps"])
    cells = payload["cells"]
    old = physics.DETERMINISTIC
    physics.DETERMINISTIC = True
    try:
        grids = GridCache(device, getattr(cfg, "context_window", "ring1"))
        aug = Augmenter(device)
        drivers = {}
        results: list[dict] = []
        for scene_index in payload["items"]:
            index, supplies, rounds = int(scene_index), list(steps), 0
            while True:
                marker = raw / SCENE_JSON.format(scene_index=index)
                data = None
                if marker.is_file():
                    data = json.loads(marker.read_text(encoding="utf-8"))
                    if not all((raw / f).is_file() for f in data["captures"].values()):
                        data = None
                if data is None:
                    slot = scene_sets.driver_slot(index)
                    if slot not in drivers:
                        drivers[slot] = _driver_step(payload["drivers"][slot], device, payload["solver"])
                    step, label = drivers[slot]
                    t0 = time.perf_counter()
                    captures, truncated_at = harvest_scene(
                        step,
                        cfg,
                        index,
                        grids=grids,
                        aug=aug,
                        device=device,
                        steps=tuple(supplies),
                        queries_per_step=int(payload["queries_per_step"]),
                        cells=cells,
                        spare_steps=int(payload["spare_steps"]),
                        driver=label,
                    )
                    entry = _scene_entry(index, label, cfg, cells)
                    if captures:
                        entry.cells = int(captures[0][1].meta.cells)
                        entry.bodies = int(captures[0][1].meta.bodies)
                    entry.truncated_at = truncated_at
                    files = {}
                    for s, record in captures:
                        name = RAW_NAME.format(scene_index=index, step=int(s))
                        save_record(record, raw / name)
                        files[str(int(s))] = name
                    data = {
                        "entry": entry.to_dict(),
                        "steps": [int(s) for s in supplies],
                        "captures": files,
                        "seconds": time.perf_counter() - t0,
                    }
                    print(
                        f"harvest: scene {index} ({entry.size_class}, {entry.regime}, driver {label}) "
                        f"{len(files)} captures in {data['seconds']:.1f} s"
                        + (f", truncated at {truncated_at}" if truncated_at is not None else ""),
                        flush=True,
                    )
                    _write_json(marker, data)
                results.append(data)
                entry = SceneEntry.from_dict(data["entry"])
                if entry.truncated_at is None:
                    break
                missing = [s for s in data["steps"] if s >= entry.truncated_at]
                if not missing or rounds >= int(payload["max_replacements"]):
                    break
                if entry.replaced_by is None:  # a fresh truncation: pick the replacement and record the link
                    plan = replacement_plan(
                        [SceneEntry.from_dict(r["entry"]) for r in results],
                        {index: entry.truncated_at},
                        tuple(missing),
                        reserved={int(i) for i in payload["all_scenes"]},
                    )
                    if not plan:
                        break
                    data["entry"]["replaced_by"] = plan[0].scene_index
                    _write_json(marker, data)
                index, supplies, rounds = int(data["entry"]["replaced_by"]), missing, rounds + 1
        for data in results:  # the replacement links of this worker's chains
            entry = data["entry"]
            if entry.get("replaced_by") is None:
                continue
            for other in results:
                if other["entry"]["scene_index"] == entry["replaced_by"]:
                    other["entry"]["replacement_for"] = entry["scene_index"]
                    _write_json(raw / SCENE_JSON.format(scene_index=other["entry"]["scene_index"]), other)
        return results
    finally:
        physics.DETERMINISTIC = old


def _state_slots(scene_data: list[dict], steps: tuple[int, ...], spare_steps: int) -> list[dict]:
    """Phase 2: one slot per (scene, supplied harvest step) in (scene index, step) order with its running index and
    the raw files of its candidates (the harvest step, then the spares)."""
    slots = []
    for data in sorted(scene_data, key=lambda d: int(d["entry"]["scene_index"])):
        entry = data["entry"]
        captures = {int(k): v for k, v in data["captures"].items()}
        for s in data["steps"]:
            if int(s) not in captures:
                continue
            candidates = [captures[int(s) + d] for d in range(int(spare_steps) + 1) if int(s) + d in captures]
            slots.append(
                {
                    "index": len(slots),
                    "scene_index": int(entry["scene_index"]),
                    "step": int(s),
                    "size_class": entry["size_class"],
                    "regime": entry["regime"],
                    "driver": entry["driver"],
                    "candidates": candidates,
                    "two_start": False,
                }
            )
    return slots


def _select_two_start(slots: list[dict], fraction: float, seed: int) -> None:
    """Mark a stratified subsample (per size class and regime) of the slots for the second start."""
    groups: dict[tuple, list[dict]] = {}
    for slot in slots:
        groups.setdefault((slot["size_class"], slot["regime"]), []).append(slot)
    for key in sorted(groups):
        group = groups[key]
        n = int(round(fraction * len(group)))
        if fraction > 0.0 and group:
            n = max(1, n)
        rng = random.Random(f"{seed}:{key[0]}:{key[1]}")
        for slot in rng.sample(group, min(n, len(group))):
            slot["two_start"] = True


def _restore_step(cfg, device, solver: str = "auto"):
    """A `Step` for `restore_state` outside a driver: `prepare` and `_check_picard` never call the network, so a
    fresh network of the run's configuration serves."""
    from ..fusion import Fusion
    from ..network import Net
    from ..step import Step, translation_options

    return Step(
        Net.from_config(cfg).to(device).eval(),
        Fusion(solver=solver, batched=True),
        None,
        noise_prob=0.0,
        **translation_options(cfg),
    )


def attach_reference(record: StateRecord, solution, settings: ReferenceSettings | None = None) -> None:
    """Store a float64 reference on the record: `x*`, the lagged load, the wall-active set, the certificate, the
    float32 floors `rho_floor`, `r_floor` (the ratios of `fp32(x*)`, computed by the reference solver on the twin)
    and `RMS|Y - x*|`; sets `excluded` and `exclusion_reason` for a "reference_b" status or a multi-minimum flag."""
    settings = settings or ReferenceSettings()
    record.x_star = solution.x_star.detach().to("cpu", torch.float64)
    record.load = None if solution.load is None else solution.load.detach().to("cpu", torch.float64)
    record.wall_active = None if solution.wall_active is None else solution.wall_active.detach().to("cpu", torch.bool)
    meta = record.meta
    meta.certificate = solution.certificate
    meta.rho_floor = float(solution.rho_floor)
    meta.r_floor = float(solution.r_floor)
    meta.rms_Y_star = float(solution.rms_Y_star)
    meta.Phi_Y_frozen = float(solution.Phi_Y)
    _flag_exclusion(meta)


def _flag_exclusion(meta: StateRecordMeta) -> None:
    cert = meta.certificate
    if cert is None:
        return
    if meta.exclusion_reason == "skipped":
        return
    if cert.status == "reference_b":
        meta.excluded, meta.exclusion_reason = True, "reference_b"
    elif cert.multi_minimum:
        meta.excluded, meta.exclusion_reason = True, "multi_minimum"
    else:
        meta.excluded, meta.exclusion_reason = False, None


def _start_measures(record: StateRecord, grids, aug, step, device, settings: ReferenceSettings) -> None:
    """Reference-free sets (Anka, 2026-10-12): the force residual (N) and the energy (J) at the start candidate,
    through `validation.scene_metrics` on the restored batch, written into the record's metadata. A state whose
    start residual is below `settings.skip_residual_n` has nothing left to solve and is excluded as "settled"."""
    from ..validation import scene_metrics

    batch = batch_from_record(record, grids, aug, device)
    try:
        record.extra["pair_mismatch"] = bool(restore_state(step, batch, record))
        metrics = scene_metrics(batch)
    finally:
        _release(batch)
        del batch
    residual = float(metrics["residual_n"])
    record.meta.residual_start_n = residual
    record.meta.energy_start_joule = float(metrics["energy_joule"])
    if not math.isfinite(residual) or residual < float(settings.skip_residual_n):
        record.meta.excluded, record.meta.exclusion_reason = True, "settled"


def _reference_worker(payload: dict) -> list[dict]:
    """Phase 3 on one device: for every slot the first candidate that passes the skip rule gets its reference, the
    final `state_NNNN.pt` and a JSON of its metadata (`STATE_JSON`); when every candidate is skipped the harvest
    step's record stays, excluded as "skipped". Without references (`payload["references"]` False) the harvest
    step's capture is saved as it is. Returns the metadata dicts in slot order."""
    from ..augment import Augmenter
    from ..config import TrainConfig
    from ..grid import GridCache

    cfg = TrainConfig.from_dict(payload["cfg"])
    settings = ReferenceSettings.from_dict(payload["settings"])
    device = torch.device(payload["device"])
    out = Path(payload["out"])
    raw = _raw_dir(out)
    references = bool(payload["references"])
    old = physics.DETERMINISTIC
    physics.DETERMINISTIC = True
    try:
        grids = aug = step = None
        metas: list[dict] = []
        for slot in payload["items"]:
            index = int(slot["index"])
            final = record_path(out, index)
            marker = raw / STATE_JSON.format(index=index)
            if final.is_file() and marker.is_file():
                meta = StateRecordMeta.from_dict(json.loads(marker.read_text(encoding="utf-8")))
                same_slot = (int(meta.scene_index), int(meta.step)) == (int(slot["scene_index"]), int(slot["step"]))
                if same_slot and meta.sha256 == file_sha256(final) and (meta.certificate is not None or not references):
                    metas.append(meta.to_dict())
                    continue
                if not same_slot:
                    print(
                        f"reference: state {index} on disk is (scene {meta.scene_index}, step {meta.step}), the "
                        f"slot is (scene {slot['scene_index']}, step {slot['step']}): rebuilt",
                        flush=True,
                    )
            if grids is None:  # the driver's step restores a state for the reference, or for the start measures
                grids = GridCache(device, getattr(cfg, "context_window", "ring1"))
                aug = Augmenter(device)
                step = _restore_step(cfg, device, payload["solver"])
            chosen = None
            skipped_primary = None
            for position, name in enumerate(slot["candidates"]):
                skip_marker = raw / (name + SKIPPED_SUFFIX)
                if references and skip_marker.is_file():
                    record = load_record(raw / name)  # solved and skipped by an earlier build, reference attached
                    print(
                        f"reference: state {index} (scene {record.meta.scene_index}, step {record.meta.step}) "
                        "skipped in an earlier build, kept",
                        flush=True,
                    )
                    if position == 0:
                        skipped_primary = record
                    continue
                record = load_record(raw / name)
                if not references:
                    chosen = record
                    _start_measures(record, grids, aug, step, device, settings)
                    break
                t0 = time.perf_counter()
                batch = batch_from_record(record, grids, aug, device)
                try:
                    mismatch = restore_state(step, batch, record)
                    solution = reference.solve_reference(
                        batch, settings, two_start=bool(slot["two_start"]), two_start_seed=index, device=device
                    )
                finally:
                    _release(batch)
                    del batch
                attach_reference(record, solution, settings)
                record.extra["pair_mismatch"] = bool(mismatch)
                floor = scene_floor(record.material)
                # the frozen-load energy at Y (the base of tier A's r_K), not the stored float32 Phi(Y)
                skip = skip_state(record.meta.rms_Y_star, solution.Phi_Y, solution.Phi_star, floor, settings)
                print(
                    f"reference: state {index} (scene {record.meta.scene_index}, step {record.meta.step}) "
                    f"{solution.certificate.status} in {time.perf_counter() - t0:.1f} s"
                    + (", skipped" if skip else ""),
                    flush=True,
                )
                if not skip:
                    chosen = record
                    break
                save_record(record, raw / name)  # keep the reference so a resumed build does not solve it again
                _write_json(
                    skip_marker,
                    {
                        "index": index,
                        "scene_index": int(record.meta.scene_index),
                        "step": int(record.meta.step),
                        "status": solution.certificate.status,
                        "seconds": time.perf_counter() - t0,
                    },
                )
                if position == 0:
                    skipped_primary = record
            if chosen is None:
                chosen = skipped_primary if skipped_primary is not None else load_record(raw / slot["candidates"][0])
                chosen.meta.excluded, chosen.meta.exclusion_reason = True, "skipped"
            chosen.meta.index = index
            chosen.meta.file = final.name
            chosen.meta.driver = slot["driver"]
            save_record(chosen, final)
            _write_json(marker, chosen.meta.to_dict())
            metas.append(chosen.meta.to_dict())
        return metas
    finally:
        physics.DETERMINISTIC = old


def _solution_from_record(record: StateRecord, device):
    """A `reference.ReferenceSolution` rebuilt from a stored reference (the regime-wide second start)."""
    cert = record.meta.certificate
    Phi_Y = float(record.meta.Phi_Y_frozen)
    if Phi_Y != Phi_Y:  # NaN: a record from before the field existed
        Phi_Y = float(record.meta.Phi_Y)
    return reference.ReferenceSolution(
        x_star=record.x_star.to(device),
        load=None if record.load is None else record.load.to(device),
        Phi_star=float(cert.Phi_star),
        Phi_Y=Phi_Y,
        residual_start=float(cert.residual_start),
        rho_floor=float(record.meta.rho_floor),
        r_floor=float(record.meta.r_floor),
        rms_Y_star=float(record.meta.rms_Y_star),
        wall_active=None if record.wall_active is None else record.wall_active.to(device),
        certificate=cert,
    )


def _escalate_two_start(out: Path, metas: list[StateRecordMeta], cfg, settings: ReferenceSettings, device) -> None:
    """Phase 3b: every unchecked state of a regime whose flagged fraction exceeds `two_start_regime_threshold`
    gets the second start (`reference.two_start_check` on a rebuilt twin); its record and JSON are rewritten."""
    from ..augment import Augmenter
    from ..grid import GridCache

    fractions = multi_minimum_fraction(Manifest(states=metas))
    regimes = [r for r, f in fractions.items() if f > settings.two_start_regime_threshold]
    todo = [
        m for m in metas if m.regime in regimes and m.certificate is not None and not m.certificate.two_start.checked
    ]
    if not todo:
        return
    print(
        f"harvest: regimes {regimes} exceed the multi-minimum threshold; second start on {len(todo)} more states",
        flush=True,
    )
    device = torch.device(device)
    grids, aug = GridCache(device, getattr(cfg, "context_window", "ring1")), Augmenter(device)
    step = _restore_step(cfg, device)
    old = physics.DETERMINISTIC
    physics.DETERMINISTIC = True
    try:
        for meta in todo:
            path = record_path(out, meta.index)
            record = load_record(path)
            batch = batch_from_record(record, grids, aug, device)
            try:
                restore_state(step, batch, record)
                twin = reference.build_twin(batch, device)
                try:
                    check = reference.two_start_check(
                        twin, batch, _solution_from_record(record, device), settings, seed=int(meta.index)
                    )
                finally:
                    reference.release_twin(twin)
            finally:
                _release(batch)
                del batch
            record.meta.certificate.two_start = check
            _flag_exclusion(record.meta)
            save_record(record, path)
            _write_json(_raw_dir(out) / STATE_JSON.format(index=meta.index), record.meta.to_dict())
            meta.certificate, meta.excluded, meta.exclusion_reason, meta.sha256 = (
                record.meta.certificate,
                record.meta.excluded,
                record.meta.exclusion_reason,
                record.meta.sha256,
            )
    finally:
        physics.DETERMINISTIC = old


def harvest(
    cfg,
    drivers: list[str],
    out: str | Path,
    *,
    devices: list[str],
    settings: ReferenceSettings | None = None,
    scene_indices: list[int] | None = None,
    steps: tuple[int, ...] | None = None,
    two_start_fraction: float | None = None,
    set_version: str = "v2",
    references: bool = True,
    cells: int | None = None,
    queries_per_step: int | None = None,
    spare_steps: int = SPARE_STEPS,
    max_replacements: int = MAX_REPLACEMENTS,
    solver: str = "auto",
) -> Manifest:
    """Build a state set under `out`: the two-driver harvest of every scene with truncation and replacement
    handling, the reference of every captured state (`reference.solve_reference`, the skip rule, the two-start
    subsample stratified by class and regime, the regime-wide second start above the threshold), the records, the
    manifest with the hashes and `set_hash`. `devices` are split over the scenes (one process per device, size
    classes interleaved). Resumable: records already present with a matching hash are kept.

    Optional extensions: `references=False` saves the captures without a reference (tests, a dry run);
    `cells` overrides the size-class cell budget (small test scenes); `queries_per_step` overrides
    `scene_sets.QUERIES_PER_STEP`; `spare_steps` steps after every harvest step are captured as the replacements of
    a skipped state; `max_replacements` bounds the replacement chain of one truncated scene; `solver` is the fusion
    solver of the drivers ("auto" or "multigrid")."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _raw_dir(out).mkdir(parents=True, exist_ok=True)
    if len(drivers) != 2:
        raise ValueError(f"harvest needs two alternating driver checkpoints, got {len(drivers)}")
    settings = settings or ReferenceSettings()
    if two_start_fraction is not None:
        settings = dataclasses.replace(settings, two_start_fraction=float(two_start_fraction))
    steps = tuple(int(s) for s in (scene_sets.HARVEST_STEPS if steps is None else steps))
    scene_indices = list(range(scene_sets.SCENE_COUNT)) if scene_indices is None else [int(i) for i in scene_indices]
    queries = int(scene_sets.QUERIES_PER_STEP if queries_per_step is None else queries_per_step)
    devices = list(devices) or ["cpu"]
    t_start = time.perf_counter()
    infos = [driver_info(p) for p in drivers]

    # phase 1: the rollouts, main scenes interleaved by class over the devices
    ordered = _interleave_by_class(scene_indices, scene_sets.scene_class)
    base = {
        "cfg": cfg.to_dict(),
        "drivers": [str(p) for p in drivers],
        "out": str(out),
        "steps": list(steps),
        "cells": cells,
        "queries_per_step": queries,
        "spare_steps": int(spare_steps),
        "max_replacements": int(max_replacements),
        "solver": solver,
        "all_scenes": list(scene_indices),
    }
    payloads = [
        {**base, "device": d, "items": items} for d, items in zip(devices, _split(ordered, len(devices)), strict=True)
    ]
    scene_data = [data for part in _run_workers(_rollout_worker, payloads) for data in part]
    scene_data.sort(key=lambda d: int(d["entry"]["scene_index"]))

    # phase 2: indices
    slots = _state_slots(scene_data, steps, int(spare_steps))
    if references and settings.two_start_fraction > 0.0:
        _select_two_start(slots, settings.two_start_fraction, scene_sets.BENCH_SEED)

    # phase 3: references and the final records
    ordered_slots = _interleave_by_class(slots, lambda s: s["size_class"])
    base = {
        "cfg": cfg.to_dict(),
        "settings": settings.to_dict(),
        "out": str(out),
        "references": bool(references),
        "solver": solver,
    }
    payloads = [
        {**base, "device": d, "items": items}
        for d, items in zip(devices, _split(ordered_slots, len(devices)), strict=True)
    ]
    metas = [StateRecordMeta.from_dict(m) for part in _run_workers(_reference_worker, payloads) for m in part]
    metas.sort(key=lambda m: m.index)

    # phase 3b: the regime-wide second start
    if references:
        _escalate_two_start(out, metas, cfg, settings, devices[0])

    # phase 4: the manifest
    manifest = Manifest(
        set_version=set_version,
        created_at=utc_now(),
        seed=scene_sets.BENCH_SEED,
        code_commit=code_commit(),
        device=device_name(devices[0]),
        torch_version=torch_version(),
        config=cfg.to_dict(),
        reference_settings=settings,
        harvest_steps=list(steps),
        queries_per_step=queries,
        drivers=infos,
        scenes=[SceneEntry.from_dict(d["entry"]) for d in scene_data],
        states=metas,
        reference_free=not references,
    )
    manifest.multi_minimum_fraction = multi_minimum_fraction(manifest)
    write_manifest(manifest, out)
    print(
        f"harvest: {len(metas)} states, {len(manifest.scenes)} scenes in {time.perf_counter() - t_start:.0f} s",
        flush=True,
    )
    return manifest


# ----------------------------------------------------------------------------------------------- manifest


def manifest_path(set_dir: str | Path) -> Path:
    """`<set_dir>/manifest.json`."""
    return Path(set_dir) / MANIFEST_NAME


def write_manifest(manifest: Manifest, set_dir: str | Path) -> Path:
    """`manifest.json` through `report.atomic_write`, with `set_hash` recomputed (`set_hash`)."""
    manifest.set_hash = set_hash(manifest)
    return manifest.save(manifest_path(set_dir))


def load_manifest(set_dir: str | Path) -> Manifest:
    """The `Manifest` of a state set directory."""
    return Manifest.load(manifest_path(set_dir))


def set_hash(manifest: Manifest) -> str:
    """sha256 over the sorted sha256 values of every state file: the set's identity in every result."""
    import hashlib

    h = hashlib.sha256()
    for digest in sorted(str(m.sha256) for m in manifest.states):
        h.update(digest.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def verify_manifest(set_dir: str | Path) -> list[str]:
    """Hash check of every file the manifest lists; returns the file names whose hash differs or which are missing."""
    set_dir = Path(set_dir)
    manifest = load_manifest(set_dir)
    bad = []
    for meta in manifest.states:
        path = set_dir / meta.file
        if not path.is_file() or file_sha256(path) != meta.sha256:
            bad.append(meta.file)
    return bad


def multi_minimum_fraction(manifest: Manifest) -> dict[str, float]:
    """Per regime, the share of states whose certificate is flagged multi-minimum (over the states that have a
    certificate; 0.0 for a regime without one)."""
    counts: dict[str, list[int]] = {r: [0, 0] for r in scene_sets.REGIMES}
    for meta in manifest.states:
        if meta.certificate is None:
            continue
        c = counts.setdefault(meta.regime, [0, 0])
        c[1] += 1
        c[0] += int(meta.certificate.multi_minimum)
    return {r: (c[0] / c[1] if c[1] else 0.0) for r, c in counts.items()}


# ----------------------------------------------------------------------------------------------- drift guard


def drift_guard(set_dir: str | Path, device, settings: ReferenceSettings | None = None) -> DriftGuardResult:
    """Re-check `Phi(x*)` and the projected residual of every state in float64 on this device
    (`reference.recheck_reference` on the twin of the restored batch) against the certificate; `passed` is False
    when any relative difference exceeds `settings.drift_tolerance` (or the manifest's setting). The energy
    difference is relative to `max(|Phi*|, sum of the loss floors)` (as `check_twin` scales: a state near rest has
    a `Phi*` of round-off size), the residual difference to `|g(x_0)|` (the base of the solver's own tolerance,
    since the converged residual is close to zero). States without a reference are not checked. The wall time
    goes into `seconds`: every state rebuilds the float32 batch with `Step.prepare` before the 14.5 ms re-check,
    so the design's per-state budget is missed by the rebuild."""
    from ..augment import Augmenter
    from ..config import TrainConfig
    from ..grid import GridCache

    t_start = time.perf_counter()
    set_dir = Path(set_dir)
    manifest = load_manifest(set_dir)
    settings = settings or manifest.reference_settings
    tolerance = float(settings.drift_tolerance)
    device = torch.device(device)
    cfg = TrainConfig.from_dict(manifest.config)
    todo = [m for m in manifest.states if m.certificate is not None]
    max_Phi, max_res, failed = 0.0, 0.0, []
    if not todo:
        return DriftGuardResult(
            passed=True, checked=0, max_Phi_rel=0.0, max_residual_rel=0.0, failed_states=[], tolerance=tolerance
        )
    grids, aug = GridCache(device, getattr(cfg, "context_window", "ring1")), Augmenter(device)
    step = _restore_step(cfg, device)
    old = physics.DETERMINISTIC
    physics.DETERMINISTIC = True
    try:
        for meta in todo:
            record = load_record(set_dir / meta.file)
            cert = meta.certificate
            load = reference_load(record, device)
            batch = batch_from_record(record, grids, aug, device)
            try:
                restore_state(step, batch, record)
                twin = reference.build_twin(batch, device)
                try:
                    Phi, residual = reference.recheck_reference(twin, record.x_star.to(device), load, settings)
                    scale = max(abs(cert.Phi_star), float(twin.material.floor.to(torch.float64).sum()), 1e-300)
                finally:
                    reference.release_twin(twin)
            finally:
                _release(batch)
                del batch
            rel_Phi = abs(float(Phi) - cert.Phi_star) / scale
            rel_res = abs(float(residual) - cert.residual_projected) / max(abs(cert.residual_start), 1e-300)
            max_Phi, max_res = max(max_Phi, rel_Phi), max(max_res, rel_res)
            if not (rel_Phi <= tolerance and rel_res <= tolerance):
                failed.append(int(meta.index))
    finally:
        physics.DETERMINISTIC = old
    return DriftGuardResult(
        passed=not failed,
        checked=len(todo),
        max_Phi_rel=max_Phi,
        max_residual_rel=max_res,
        failed_states=failed,
        tolerance=tolerance,
        seconds=time.perf_counter() - t_start,
    )


__all__ = [
    "MANIFEST_NAME",
    "MAX_REPLACEMENTS",
    "PAIR_FIELDS",
    "RAW_DIR",
    "RECORD_NAME",
    "SCENE_FIELDS",
    "SPARE_STEPS",
    "StateRecord",
    "attach_reference",
    "batch_from_record",
    "capture_record",
    "drift_guard",
    "driver_info",
    "guard",
    "harvest",
    "harvest_scene",
    "load_manifest",
    "load_record",
    "manifest_path",
    "multi_minimum_fraction",
    "pairs_from_record",
    "pairs_match",
    "record_path",
    "record_sha256",
    "reference_load",
    "replacement_plan",
    "restore_state",
    "save_record",
    "set_hash",
    "skip_state",
    "step_cap_source",
    "stream_continuation",
    "verify_manifest",
    "write_manifest",
]
