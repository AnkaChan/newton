# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Dataclasses and their JSON for everything that crosses a module boundary of the benchmark (design sections 2 to 7).

Every record is a dataclass that derives from `JsonRecord`: `to_dict` / `from_dict` convert to and from plain JSON
data, `to_json` / `from_json` to and from text, `save` / `load` to and from a file. The conversion follows the type
annotations: nested records, `list[...]`, `dict[int, ...]` (the `K` keys become strings in JSON and integers again on
load), `X | None`. A non-finite float is written as `null`; on load a `null` in a plain `float` field becomes NaN and
in a `float | None` field stays None. Names follow the design text: `rho`, `r`, `nu`, `S`, `S_E`, `G`, `R`, `Phi_star`,
`rho_floor`, `r_floor`, `wall_active_count`, `on_own_trajectory`, `failed`, `wall_crossing`.

Which record crosses which boundary:

- `Manifest` with `SceneEntry`, `StateRecordMeta`, `ReferenceCertificate`, `ReferenceSettings`, `CheckpointInfo`:
  written by `states` (build-states), read by `tier_states`, `tier_rollout`, `stats` and `site`.
- `TierAStateResult`, `TierAPassResult`, `CheckpointSummary`: written by `tier_states`, aggregated by `stats`.
- `TierBSceneResult`, `TierBResult`: written by `tier_rollout`.
- `CheckpointResult`: one per evaluated checkpoint (`<out>/<checkpoint>/checkpoint.json`), assembled by `cli.run`.
- `BenchmarkResult` with `PairedComparison`, `Interval`, `DriftGuardResult`: `benchmark.json`, written by `stats`
  (compare), read by `site` (report).

The module also holds the small provenance helpers every writer needs: `file_sha256`, `code_commit`, `utc_now`.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import math
import subprocess
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA_VERSION = 1

SIZE_CLASSES = ("8k", "32k", "128k")
"""The three size classes of the scene set; the headline weights them equally (design section 2)."""
REGIMES = ("training", "collision", "pinned")
"""The three regimes per size class (design section 4): training-like, collision-heavy, pinned and manipulated."""
BODY_CLASSES = ("free", "resting", "pinned_held", "manipulated", "beam")
"""Per-body classes of the per-body table (design section 2), from the stored scene flags."""
K_VALUES = (1, 2, 4, 8)
"""Query counts at which tier A measures the ratios; `rho_8` gives the headline."""
PASSES = {"A1": "cleared history", "A2": "driver history"}
"""Tier A passes of the first version (decision 4 of 2026-10-08)."""
HEADLINE_PASS = "A1"
CLIP_MAX = 10.0
"""Upper clip of `rho_K` and `r_K`; a non-finite candidate maps here and sets `failed` (design section 2)."""
REFERENCE_STATUSES = ("converged", "converged_loose", "stalled", "cycling", "reference_b")
"""`ReferenceCertificate.status`: "reference_b" is the frictionless-load fallback of design section 3."""
FAILURE_KINDS = ("nonfinite", "blowup_energy", "penetration", "magnification", "residual")
"""`TierBSceneResult.failure_kind`: the training guards (`blowup_energy_factor`, `reset_penetration_r`) and NaN."""
EXCLUSION_REASONS = ("multi_minimum", "reference_b", "skipped", "settled")


# ----------------------------------------------------------------------------------------------- JSON


def _encode(value):
    """Plain JSON data of `value`: dataclasses to dicts, tuples to lists, dict keys to strings, non-finite to None."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _encode(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if hasattr(value, "tolist"):  # numpy scalars and arrays, torch tensors: records should not carry them, but be safe
        return _encode(value.tolist())
    raise TypeError(f"schema: cannot encode {type(value).__name__} to JSON")


def _decode(tp, value):
    """`value` (plain JSON data) as an instance of the annotation `tp`."""
    origin = typing.get_origin(tp)
    if origin is typing.Union or isinstance(tp, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if value is None:
            return None
        return _decode(args[0], value)
    if tp is typing.Any or tp is object:
        return value
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return tp.from_dict(value) if value is not None else None
    if origin in (list, tuple) or tp in (list, tuple):
        if value is None:
            return None
        args = typing.get_args(tp)
        inner = args[0] if args else typing.Any
        items = [_decode(inner, v) for v in value]
        return tuple(items) if (origin is tuple or tp is tuple) else items
    if origin is dict or tp is dict:
        if value is None:
            return None
        args = typing.get_args(tp)
        key_tp, val_tp = (args[0], args[1]) if len(args) == 2 else (str, typing.Any)
        key = int if key_tp is int else str
        return {key(k): _decode(val_tp, v) for k, v in value.items()}
    if tp is float:
        return float("nan") if value is None else float(value)
    if tp is int:
        return None if value is None else int(value)
    if tp is bool:
        return None if value is None else bool(value)
    return value


class JsonRecord:
    """Mixin of every benchmark dataclass: JSON (de)serialisation that follows the field annotations."""

    def to_dict(self) -> dict:
        """Plain JSON-safe data of the record (nested records as dicts, non-finite floats as None)."""
        return _encode(self)

    @classmethod
    def from_dict(cls, d: dict):
        """The record rebuilt from `to_dict` data; unknown keys raise, missing keys take the field default."""
        hints = typing.get_type_hints(cls)
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise KeyError(f"{cls.__name__}: unknown keys {unknown}")
        kwargs = {k: _decode(hints[k], v) for k, v in d.items()}
        return cls(**kwargs)

    def to_json(self) -> str:
        """Indented JSON text of the record; raises instead of writing NaN or inf."""
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str):
        """The record parsed from JSON text (`from_dict` on the parsed data)."""
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> Path:
        """Write the record as JSON through `report.atomic_write`; returns the path."""
        from ..report import atomic_write

        path = Path(path)
        atomic_write(path, self.to_json())
        return path

    @classmethod
    def load(cls, path: str | Path):
        """The record read from a JSON file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------- reference


@dataclass
class ReferenceSettings(JsonRecord):
    """Settings of the reference solver (design section 3). A change bumps the set version; stored in the manifest."""

    load_damping: float = 0.5
    """`w` of the lagged friction load refresh `f_n <- (1 - w) f_n + w ke relu(d)`."""
    anderson_depth: int = 3
    """Anderson mixing depth of the load rounds."""
    anderson_start_round: int = 3
    """First load round that uses Anderson mixing."""
    load_tolerance: float = 1e-6
    """Stop the load rounds when a refresh changes `|g|` by less than this, relative."""
    load_rounds_max: int = 30
    """Maximum load rounds; beyond it the state becomes "reference_b" (frozen frictionless load)."""
    load_accept_tolerance: float = 1e-4
    """When the load rounds run out, a last refresh that changed `|g|` by at most this relative amount still counts:
    the state keeps the final solution with status "converged_loose" instead of falling back to "reference_b"
    (2026-10-09: the pilot on frictional body-contact states never reached 1e-10 in 20 rounds, so every such state
    would have been excluded; the LIDO fixed point itself is a float32 quantity, so 1e-6 and 1e-4 are the realistic
    scales)."""
    lbfgs_history: int = 50
    lbfgs_iterations: int = 600
    """Stage A: L-BFGS with strong Wolfe line search on the frozen-load energy."""
    active_distance: float = 1e-9
    """Stage B: a pair is wall-active when `|d| < active_distance` and `vn < 0`."""
    pcg_forcing: float = 1e-3
    """Relative tolerance of the PCG solve on the tangent space (inexact Newton forcing term)."""
    residual_tolerance: float = 1e-8
    """Stop when the projected residual is below this times `|g(x_0)|`."""
    newton_iterations: int = 200
    stable_active_iterations: int = 2
    """The active set must be unchanged for this many iterations before the solve counts as converged."""
    wall_crossing_depth: float = 1e-6
    """A pair wall-active at `x*` with `d < -wall_crossing_depth` at `x_8` is a wall crossing (design section 2)."""
    two_start_rms_cells: float = 1e-3
    """RMS of the seeded perturbation of `Y` that starts the second solve."""
    two_start_agreement_abs: float = 1e-7
    two_start_agreement_rel: float = 1e-3
    """Two solutions agree within `max(abs, rel x RMS|Y - x*|)` cells with the same wall-active set."""
    two_start_fraction: float = 0.25
    """Stratified subsample that gets the second start."""
    two_start_regime_threshold: float = 0.05
    """A regime whose flagged fraction exceeds this gets the second start on every state."""
    multi_minimum_bound: float = 0.10
    """The pilot must bring the flagged fraction per regime to at most this before the set is frozen."""
    skip_rms_cells: float = 1e-3
    """A harvested state is skipped when `RMS|Y - x*|` is below this (cells)."""
    skip_energy_floors: float = 100.0  # times the scene's LARGEST per-body loss floor (states.scene_floor)
    """... or when `Phi(Y) - Phi*` is below this many loss floors."""
    body_skip_rms_cells: float = 1e-3
    """A body leaves the per-body table when `RMS_b|x_0 - x*|` is below this (cells)."""
    twin_energy_tolerance: float = 1e-5
    """`Phi64(Y)` must match the stored float32 `E` within this, relative (measured 7e-7 to 2e-6)."""
    drift_tolerance: float = 1e-8
    """The drift guard refuses to score when `Phi(x*)` or the projected residual moved by more than this, relative."""
    preconditioner: str = "auto"
    """"auto": cuDSS per-body block Hessian, then the fusion `K_s`, then Kron, then Jacobi; or one of these names."""
    clip_max: float = CLIP_MAX
    # reference-free mode (Anka, 2026-10-12): no exact answer; the force residual and the energy change score the states
    skip_residual_n: float = 1e-3
    """Reference-free sets: a harvested state is excluded ("settled") when its start residual is below this (N)."""
    rollout_max_edge_ratio: float = 10.0
    """Tier B guard: a scene fails ("magnification") when a body's largest lattice edge-length ratio exceeds this. 4.0
    (the first value, 2026-10-12) failed 7 of 12 healthy 8k rollouts on one edge at 4.0 to 4.6 while the P99 ratio
    stayed below 3.3; 10 marks a real explosion (2026-10-13)."""
    rollout_max_residual_n: float = 1e6
    """Tier B guard: a scene fails ("residual") when the step-end force residual exceeds this (N)."""
    rollout_fail_on_penetration: bool = False
    """Tier B: whether a step-end penetration above the config's `reset_penetration_r` ends the scene ("penetration").
    Anka (2026-10-13): penetration is reported, not a failure; only an exploded scene stops (magnification, residual,
    NaN). True restores the training guard's behaviour."""


@dataclass
class TwoStartCheck(JsonRecord):
    """Agreement of the second solve from the perturbed `Y` with the first (design section 3)."""

    checked: bool = False
    """Whether the state got the second start (25 % stratified subsample, or the whole regime above 5 %)."""
    agree: bool | None = None
    """True when both solutions converged, share the wall-active set and lie within the tolerance; None unchecked."""
    same_active_set: bool | None = None
    both_converged: bool | None = None
    distance_cells: float | None = None
    """RMS distance between the two solutions over the free corners (cells)."""
    tolerance_cells: float | None = None
    second_status: str | None = None


@dataclass
class ReferenceCertificate(JsonRecord):
    """What the reference solver certifies about `x*` (design section 3)."""

    status: str
    """One of `REFERENCE_STATUSES`."""
    residual_projected: float
    """Projected (tangent-space, free-corner) residual norm at `x*`."""
    residual_raw: float
    """Raw free-corner gradient norm at `x*`."""
    residual_start: float
    """`|g(x_0)|` at the start candidate `Y`: the base of the relative tolerance."""
    active_set_size: int
    """`|A|`, the pairs with `d = 0` and `vn < 0` at `x*`."""
    wall_active_count: int
    """Pairs wall-active at `x*` (the wall-crossing check of tier A reads it)."""
    load_rounds: int
    Phi_star: float
    """The frozen-load energy at `x*` (normalised units of the scene)."""
    inverted_Y: int
    """Inverted Gauss points at `Y`."""
    inverted_star: int
    """Inverted Gauss points at `x*`."""
    redetect_fraction: float | None = None
    """Share of the stored pairs that a fresh re-detection at `X` finds again. The re-detection is the float32
    `contact.detect` on the restored batch (the only detector there is), not a float64 one as design section 3
    words it."""
    two_start: TwoStartCheck = field(default_factory=TwoStartCheck)
    stage_a_iterations: int = 0
    stage_b_iterations: int = 0
    preconditioner: str = ""
    """The preconditioner that ran."""
    preconditioner_fallbacks: list[str] = field(default_factory=list)
    """Preconditioners tried and abandoned before `preconditioner`, in order."""
    seconds: float = 0.0
    energy_increased: bool = False
    """The last stage B round ended above its start energy by more than the solver's slack (then `status` is not
    "converged")."""
    energy_increase_rel: float = 0.0
    """`(Phi_end - Phi_start) / |Phi_start|` of the last stage B round."""
    active_set_consistent: bool = True
    """The solver's final working set equals the design's `wall_active_set` at `x*`."""
    stage_b_status: str = ""
    """The status of the last stage B run; differs from `status` for a "reference_b" state whose final solve stalled."""
    preconditioner_builds: int = 0
    """How often the preconditioner was built (after stage A, and again for the first non-zero load)."""

    @property
    def multi_minimum(self) -> bool:
        """The state is flagged "multi-minimum": checked and the two starts disagree."""
        return bool(self.two_start.checked) and self.two_start.agree is False


# ----------------------------------------------------------------------------------------------- state set


@dataclass
class CheckpointInfo(JsonRecord):
    """A checkpoint file: a harvest driver or an evaluated checkpoint."""

    label: str
    """Short name used in tables and as the directory name under `<out>/` (`cli.checkpoint_label`)."""
    path: str
    sha256: str
    epoch: int | None = None
    step_cap: float | None = None
    """The per-cell step cap the weights trained with (`rollout.checkpoint_step_cap`)."""
    step_cap_source: str | None = None
    """"checkpoint", "report.json", "ramp" or "max_step_size": where the cap came from (page warning on a mismatch)."""


@dataclass
class SceneEntry(JsonRecord):
    """One scene of the frozen set as the manifest records it (design section 4)."""

    scene_index: int
    size_class: str
    regime: str
    driver: str
    """Label of the driver checkpoint that rolled this scene (even index: driver 0, odd: driver 1)."""
    cells: int
    bodies: int
    seed: int
    """The `scene_seed` given to `scenes_v5.sample_scene(BENCH_SEED, seed, cfg_variant, validation=True)`."""
    truncated_at: int | None = None
    """Step at which a training guard tripped during the harvest; the earlier states stay."""
    replaced_by: int | None = None
    """Scene index of the same regime stream that supplied the missing steps."""
    replacement_for: int | None = None
    """For a replacement scene: the truncated scene it stands in for."""
    config_overrides: dict = field(default_factory=dict)
    """The regime overrides applied to the base config (`scene_sets.regime_overrides`), plus `scene_cells`."""


@dataclass
class StateRecordMeta(JsonRecord):
    """Metadata of one saved state `state_NNNN.pt`; the same object is the manifest entry (design section 4)."""

    index: int
    """`NNNN` of the file name; the row index of every per-state table."""
    scene_index: int
    step: int
    """Physical step of the scene at which the state was harvested (`scene_sets.HARVEST_STEPS`)."""
    driver: str
    """Label of the driver checkpoint whose trajectory produced the state."""
    size_class: str
    regime: str
    file: str
    """File name relative to the set directory."""
    sha256: str | None = None
    """sha256 of the file, written after the save."""
    kind: str = "scene"
    """"scene" in this version; "beam" and "novel" are reserved for the later subsets."""
    cells: int = 0
    bodies: int = 0
    body_class: list[str] = field(default_factory=list)
    """Per body, one of `BODY_CLASSES` (`scene_sets.body_classes`)."""
    rho_floor: float = 0.0
    """`rho(fp32(x*))`: the float32 floor of the position ratio."""
    r_floor: float = 0.0
    """`r(fp32(x*))`: the float32 floor of the energy fraction."""
    Phi_Y: float = float("nan")
    """Energy at the start candidate `Y` (normalised units); the stored float32 `E` the twin must reproduce."""
    Phi_Y_frozen: float = float("nan")
    """`Phi64(Y)` under the frozen load at `x*` (the load of `Phi_star`): the base of the skip rule and of tier A's
    `r_K`; NaN before the reference is solved."""
    rms_Y_star: float = float("nan")
    """`RMS|Y - x*|` over the free corners (cells)."""
    pair_count: int = 0
    noise_seed: int | None = None
    """Seed of the candidate-noise field of the noisy pass; None in this version."""
    manipulation_step: int = 0
    """The manipulation time `Batch.manip_step` when the state was saved."""
    excluded: bool = False
    """Leaves the headline (multi-minimum or reference B); stays in the tables with the no-`x*` metric."""
    exclusion_reason: str | None = None
    certificate: ReferenceCertificate | None = None
    residual_start_n: float | None = None
    """Reference-free sets: the free-corner force residual at the start candidate (N), the base of the ratios."""
    energy_start_joule: float | None = None
    """None until the reference is solved."""

    @property
    def Phi_star(self) -> float | None:
        """`Phi*` of the certificate; None before the reference is solved."""
        return None if self.certificate is None else self.certificate.Phi_star

    @property
    def wall_active_count(self) -> int | None:
        """The certificate's count of wall-active pairs at `x*`; None before the reference is solved."""
        return None if self.certificate is None else self.certificate.wall_active_count


@dataclass
class Manifest(JsonRecord):
    """`manifest.json` of a state set (design section 4): seeds, configs, drivers, every record and its hash."""

    schema_version: int = SCHEMA_VERSION
    set_version: str = "v1"
    """Bumped when the reference settings or the generator change; `run` never rebuilds."""
    created_at: str = ""
    seed: int = 0
    """`scene_sets.BENCH_SEED`."""
    code_commit: str | None = None
    device: str = ""
    torch_version: str = ""
    config: dict = field(default_factory=dict)
    """The base `TrainConfig.to_dict()` the regime variants were built from."""
    reference_settings: ReferenceSettings = field(default_factory=ReferenceSettings)
    harvest_steps: list[int] = field(default_factory=list)
    queries_per_step: int = 8
    drivers: list[CheckpointInfo] = field(default_factory=list)
    scenes: list[SceneEntry] = field(default_factory=list)
    states: list[StateRecordMeta] = field(default_factory=list)
    multi_minimum_fraction: dict[str, float] = field(default_factory=dict)
    reference_free: bool = False
    """Built without the exact references: tier A scores the residual and energy measures (2026-10-12)."""
    """Per regime: the share of states flagged multi-minimum (the pilot's 10 % bound)."""
    set_hash: str | None = None
    """sha256 over the sorted file hashes of the states: the identity of the set in every result."""


# ----------------------------------------------------------------------------------------------- tier A


@dataclass
class TierAStateResult(JsonRecord):
    """One state in one pass of tier A for one checkpoint (design sections 2 and 5)."""

    index: int
    scene_index: int
    size_class: str
    regime: str
    driver: str
    rho: dict[int, float]
    """`rho_K` per K in `K_VALUES`, clipped to `[rho_floor, CLIP_MAX]`."""
    r: dict[int, float]
    """`r_K` per K, clipped to `[r_floor, CLIP_MAX]`."""
    nu: dict[int, float]
    """`nu_K` per K, floored at the reference's projected residual ratio."""
    regression: bool = False
    """`Phi(x_8) > Phi(x_0)`."""
    wall_crossing: bool = False
    """A pair wall-active at `x*` has `d < -1e-6` at `x_8`, or `Phi(x_8) < Phi*`; excluded from `S_E`, kept in `S`."""
    failed: bool = False
    """Non-finite candidate: every ratio set to `CLIP_MAX`; the row stays so pairs stay aligned."""
    pair_mismatch: bool = False
    """`restore_state` found the stored pairs differ from a fresh detection on the restored `X`."""
    excluded: bool = False
    """The state is excluded from the headline (manifest flag)."""
    on_own_trajectory: bool = False
    """The evaluated checkpoint is the driver of this state (set by compare)."""
    rho_body: list[float | None] = field(default_factory=list)
    """`rho_8^b` per body; None where `RMS_b|x_0 - x*| < 1e-3` cells."""
    body_class: list[str] = field(default_factory=list)
    Phi_0: float = float("nan")
    """`Phi(x_0)`, for the no-`x*` metric of excluded states."""
    Phi_8: float = float("nan")
    rms_0: float = float("nan")
    """`RMS_free|x_0 - x*|` (cells)."""
    rms_8: float = float("nan")
    residual_n: dict[int, float] = field(default_factory=dict)
    """Reference-free measure: the free-corner force residual (N) at the start (key 0) and after K queries."""
    energy_change: dict[int, float] = field(default_factory=dict)
    """Reference-free measure: `(E(x_0) - E(x_K)) / |E(x_0)|` per K, the energy removed as a fraction of the start."""
    seconds: float = 0.0


@dataclass
class Interval(JsonRecord):
    """A confidence interval with the cluster count that produced it (design section 7)."""

    lo: float
    hi: float
    cluster_count: int
    draws: int = 0
    method: str = "bca"
    alpha: float = 0.05


@dataclass
class CheckpointSummary(JsonRecord):
    """The aggregated numbers of one pass for one checkpoint (design section 2 aggregation rules)."""

    pass_name: str
    S: float
    """Headline: mean of `log10 rho_8` per size class, then the mean of the three classes."""
    G: float
    """`10^S`."""
    digits_above_floor: float
    """Mean of `log10 rho_8 - log10 rho_floor` with the same aggregation."""
    S_E: float
    """Co-headline on `log10 r_8`, wall-crossing states excluded."""
    wall_crossing_count: int
    failed_count: int
    excluded_count: int
    failure_count: int
    """`failed_count + excluded_count`: the failure column, which also ranks."""
    class_means: dict[str, float]
    """Mean of `log10 rho_8` per size class."""
    regime_means: dict[str, float]
    body_median: float | None
    """Per-body headline: median of `rho_8^b` over the bodies of a state, then the class aggregation, as `log10`."""
    body_class_medians: dict[str, float]
    """The same per body class (`BODY_CLASSES`)."""
    regression_fraction: float
    state_count: int
    scene_count: int
    S_ci: Interval | None = None
    S_other_driver: float | None = None
    """`S` over the states of the other driver only (must agree with `S` within `R`)."""
    S_own_driver: float | None = None
    driver_split_ok: bool | None = None
    """`|S_other_driver - S| <= R` (design section 4); None when `R` or the split is unknown."""
    residual_n_8: float | None = None
    """Class mean of the force residual after 8 queries (N); reference-free sets."""
    energy_change_8: float | None = None
    """Class mean of the energy removed by 8 queries as a fraction of the start energy; reference-free sets."""


@dataclass
class TierAPassResult(JsonRecord):
    """All states of one pass for one checkpoint."""

    pass_name: str
    label: str
    """`PASSES[pass_name]`."""
    translation: str
    """The centroid update that ran: "learned" or "implicit_contact"."""
    states: list[TierAStateResult]
    summary: CheckpointSummary | None = None
    seconds: float = 0.0
    deterministic: bool = True
    """`physics.DETERMINISTIC` as observed while the pass ran (the tier sets it True and restores it after)."""


# ----------------------------------------------------------------------------------------------- tier B


@dataclass
class TierBSceneResult(JsonRecord):
    """One rollout scene of tier B (design section 5)."""

    scene_index: int
    size_class: str
    regime: str
    steps: int
    """Physical steps completed."""
    survived: bool
    failure_kind: str | None = None
    """One of `FAILURE_KINDS` when not survived."""
    failure_step: int | None = None
    penetration_max_r: float = 0.0
    """Maximum penetration over the rollout, in sample radii."""
    inverted_cells: int = 0
    """Inverted cells at the final step."""
    edge_ratio_p99: float = float("nan")
    """Worst body's P99 lattice edge-length ratio at the final step."""
    edge_ratio_max: float = float("nan")
    rest_bias_mean: float | None = None
    """`translation_rest_bias_mean` of the learned translation (cells per query); None without it."""
    rest_bias_max: float | None = None
    momentum_drift: float | None = None
    """`validation.momentum_drift_check` on this scene; measured on one 8k scene only."""
    residual_n_median: float = float("nan")
    """Median over the steps of the step-start residual (N): the set-version check of design section 4."""
    penetration_r_median: float = float("nan")
    pair_count_median: float = float("nan")
    residual_n_mean: float = float("nan")
    """Mean over the steps of the step-start residual (N)."""
    penetration_end_max_r: float = float("nan")
    """Largest step-end penetration over the steps (sample radii): the network's own output states, unlike
    `penetration_max_r`, which also counts the inertial step-start states."""
    penetration_over_fraction: float = float("nan")
    """Fraction of the steps whose step-end penetration exceeds the config's `reset_penetration_r` (NaN when 0 = off)."""
    energy_change_median: float = float("nan")
    """Median over the steps of the energy removed by the step's queries as a fraction of the step-start energy."""
    final_metrics: dict = field(default_factory=dict)
    """`validation.scene_metrics` at the last step."""
    seconds: float = 0.0


@dataclass
class TierBResult(JsonRecord):
    """Tier B of one checkpoint."""

    steps: int
    queries_per_step: int
    translation: str
    scenes: list[TierBSceneResult]
    survivors: int = 0
    all_survived: bool = False
    momentum_drift: float | None = None
    seconds: float = 0.0
    deterministic: bool = True
    """`physics.DETERMINISTIC` as observed while the rollouts ran."""
    compile_mode: str | None = None
    """`rollout.COMPILE_MODE` as observed while the rollouts ran (the tier runs eager; the flag is recorded)."""


# ----------------------------------------------------------------------------------------------- results


@dataclass
class DriftGuardResult(JsonRecord):
    """The float64 re-check of every state's `Phi(x*)` and projected residual before scoring (design section 3)."""

    passed: bool
    checked: int
    max_Phi_rel: float
    max_residual_rel: float
    failed_states: list[int]
    tolerance: float = 1e-8
    seconds: float = 0.0
    """Wall time of the re-check (the design budgets 14.5 ms per state; the batch rebuild costs more)."""
    energy_scale: str = "max(|Phi*|, sum of loss floors)"
    """What the energy difference is relative to."""
    manifest_verified: bool | None = None
    """Outcome of the manifest hash check `run` performs before the guard; None when not checked."""
    manifest_bad_files: list[str] = field(default_factory=list)


@dataclass
class CheckpointResult(JsonRecord):
    """Everything measured for one checkpoint: `<out>/<label>/checkpoint.json`."""

    checkpoint: CheckpointInfo
    passes: dict[str, TierAPassResult]
    """By pass name ("A1", "A2")."""
    rollout: TierBResult | None = None
    speed: dict | None = None
    """The speed tool's output, reported as it is."""
    beam: dict | None = None
    """The beam tool's output, reported as it is."""
    onpolicy: dict | None = None
    """Reserved for the on-policy references of a later version."""
    set_hash: str | None = None
    eligible: bool | None = None
    """Every rollout scene survived with penetration below `reset_penetration_r` and the beam tier is finite."""
    wall_seconds: dict[str, float] = field(default_factory=dict)
    """Measured wall time per tier."""
    raw_dir: str | None = None
    """Directory of the raw per-checkpoint files, linked from the page."""


@dataclass
class PairedComparison(JsonRecord):
    """One cell of the paired matrix: checkpoint `a` against `b` on `metric` (design section 7)."""

    a: str
    b: str
    metric: str
    """"S", "S_E", "body" or "failure"."""
    D: float
    """Mean of `Delta_s = v_s^A - v_s^B` over the shared states with the class aggregation."""
    ci: Interval
    win_rate: float
    """Share of the per-scene mean differences below zero (a wins) over the scenes."""
    sign_p: float
    """Two-sided sign test on the per-scene mean differences."""
    scene_count: int
    significant_raw: bool
    significant_holm: bool
    tied: bool
    """The CI contains 0 or `|D| < R`."""
    p_holm: float | None = None


@dataclass
class BenchmarkResult(JsonRecord):
    """`benchmark.json` of one run (design section 6)."""

    schema_version: int = SCHEMA_VERSION
    created_at: str = ""
    code_commit: str | None = None
    device: str = ""
    torch_version: str = ""
    flags: dict = field(default_factory=dict)
    """`physics.DETERMINISTIC`, `rollout.COMPILE_MODE`, the fusion solver, the translation override."""
    manifest_sha256: str | None = None
    set_hash: str | None = None
    drift_guard: DriftGuardResult | None = None
    R: float | None = None
    """Repeatability floor: the maximum pairwise difference of `S` over the repeats of the first checkpoint."""
    R_values: list[float] = field(default_factory=list)
    minimum_detectable_difference: float | None = None
    """Half width of the paired CI of the leading pair."""
    headline_pass: str = HEADLINE_PASS
    ranking: list[str] = field(default_factory=list)
    """Checkpoint labels, best first (design section 7 ranking rule)."""
    eligibility: dict[str, bool] = field(default_factory=dict)
    paired: list[PairedComparison] = field(default_factory=list)
    checkpoints: dict[str, CheckpointResult] = field(default_factory=dict)
    bootstrap: dict = field(default_factory=dict)
    """`draws`, `seed`, `alpha` of the cluster bootstrap."""
    wall_seconds: float = 0.0


# ----------------------------------------------------------------------------------------------- provenance


def file_sha256(path: str | Path) -> str:
    """Hex sha256 of a file, read in 1 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_commit(root: str | Path | None = None) -> str | None:
    """The git commit of the worktree that holds this package (None when git is unavailable)."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def utc_now() -> str:
    """The current UTC time as an ISO 8601 string with second precision."""
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def device_name(device) -> str:
    """The device as the manifest records it: the CUDA device name or "cpu"."""
    import torch

    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_name(device)
    return device.type


def torch_version() -> str:
    """`torch.__version__` as the manifest and the results record it."""
    import torch

    return str(torch.__version__)


__all__ = [
    "BODY_CLASSES",
    "CLIP_MAX",
    "EXCLUSION_REASONS",
    "FAILURE_KINDS",
    "HEADLINE_PASS",
    "K_VALUES",
    "PASSES",
    "REFERENCE_STATUSES",
    "REGIMES",
    "SCHEMA_VERSION",
    "SIZE_CLASSES",
    "BenchmarkResult",
    "CheckpointInfo",
    "CheckpointResult",
    "CheckpointSummary",
    "DriftGuardResult",
    "Interval",
    "JsonRecord",
    "Manifest",
    "PairedComparison",
    "ReferenceCertificate",
    "ReferenceSettings",
    "SceneEntry",
    "StateRecordMeta",
    "TierAPassResult",
    "TierAStateResult",
    "TierBResult",
    "TierBSceneResult",
    "TwoStartCheck",
    "code_commit",
    "device_name",
    "file_sha256",
    "torch_version",
    "utc_now",
]
