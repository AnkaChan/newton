# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run record of the NIO Trainer: ``report.json``, ``progress.json``, ``epochs.csv`` and ``failure.json`` in the run
directory (design chapter 3, 3.5; decision 63). Today's ``RunReport`` (``experiments/lido/report.py``) with
``NIOTrainConfig`` and ``rank_count`` in place of ``TrainConfig`` and ``world_size``, the step-cap and tick fields
gone, and a ``skipped`` count (updates the ``isfinite`` gate dropped) per update and per epoch, with a ``skipped``
column at the end of ``epochs.csv``. The files, the key names and the CSV columns are the dashboard's, so the
existing readers keep working; keys that no longer have a source are written empty.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
import os
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path

STATUSES = ("initializing", "preparing", "running", "completed", "epoch_limit", "failed", "interrupted")

# epochs.csv columns, in the dashboard's order (report.py:31-57 of experiments/lido) plus ``skipped`` (decision 63)
EPOCH_COLUMNS = (
    "epoch",
    "loss",
    "query_count",
    "seconds",
    "mean_force_residual_n",
    "step_size_mean",
    "step_size_min",
    "step_size_max",
    "tie_cell_count",
    "gradient_norm_mean",
    "gradient_norm_max",
    "selection_metric",
    "selection_eligible",
    "physical_survivors",
    "sample_count",
    "contact_scene_fraction",
    "contact_realized_fraction",
    "contact_max_penetration_r",
    "validation_final_max_penetration_r",
    "regime_stage",
    "regime_k_max",
    "regime_h_max",
    "regime_updates",
    "full_horizon_selection_metric",
    "full_horizon_selection_eligible",
    "skipped",
)

_REGIME_KEYS = ("stage", "k_max", "h_max", "updates", "pre_roll_steps_mean", "device_memory_gb")
REST_BIAS_KEYS = ("translation_rest_bias_mean", "translation_rest_bias_max")  # report.py:97 of experiments/lido


# ----------------------------------------------------------------------------- plain values and files


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def plain(value):
    """``value`` as plain JSON-safe Python data: tensors and arrays become lists, tuples lists, dataclasses dicts,
    non-finite floats None."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return plain(dataclasses.asdict(value))
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    if hasattr(value, "item"):
        return plain(value.item())
    return str(value)


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _mean(values: list):
    vals = [float(v) for v in values if _finite(v)]
    return statistics.fmean(vals) if vals else None


def _stats(values: list, keys=("mean", "median", "max")) -> dict:
    vals = [float(v) for v in values if _finite(v)]
    if not vals:
        return dict.fromkeys(keys)
    out = {"mean": statistics.fmean(vals), "median": statistics.median(vals), "max": max(vals), "min": min(vals)}
    return {k: out[k] for k in keys}


def dumps(value) -> str:
    return json.dumps(plain(value), indent=2, sort_keys=False, allow_nan=False)


def atomic_write(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# ----------------------------------------------------------------------------- records


def summarize_validation(samples: list, iterations: int, physical_steps: int, seconds: float) -> dict:
    """The epoch's validation in the dashboard's ``full_horizon_validation`` shape (``report.py:348-395``, the same
    keys). Each sample is one world: ``{seed, survived, physical_records: [{residual_n, energy_joule, penetration_r,
    inverted_cells}]}`` with the world's index in the validation order as ``seed`` and one record, the final one (the
    free-corner force residual [N] and the energy [J] after the last step; penetration and inverted cells have no
    source before chapter 6). The final statistics are over the survivors' last record; the metric is the mean
    residual over the survivors, eligible only when every world survived; the translation keys stay None."""
    samples = [plain(s) for s in samples]
    survivors = [s for s in samples if s.get("survived")]
    finals = [(s.get("physical_records") or [{}])[-1] for s in survivors]
    residual = _stats([r.get("residual_n") for r in finals])
    records = [r for s in samples for r in (s.get("physical_records") or [])]
    mean_key, max_key = REST_BIAS_KEYS
    return {
        "iterations": int(iterations),
        "physical_steps": int(physical_steps),
        "physical_survivors": len(survivors),
        "sample_count": len(samples),
        "seconds": plain(float(seconds)),
        "final_free_force_residual_norm_n": residual,
        "final_energy_joule": _stats([r.get("energy_joule") for r in finals], ("mean",)),
        "final_max_penetration_r": _stats([r.get("penetration_r") for r in finals], ("mean", "max")),
        "selection": {"metric": residual["mean"], "eligible": bool(samples) and len(survivors) == len(samples)},
        mean_key: _mean([r.get(mean_key) for r in records]),
        max_key: _stats([r.get(max_key) for r in records], ("max",))["max"],
        "samples": samples,
    }


def selection_better(candidate: dict, best: dict | None) -> bool:
    """True when ``candidate`` should replace ``best``: eligible beats ineligible, then the lower metric wins; a
    candidate without a finite metric never wins; any candidate beats a missing best (``report.py:396-412``)."""
    c = plain(candidate)
    c = c.get("selection", c)
    if not _finite(c.get("metric")):
        return False
    b = plain(best) or {}
    b = b.get("selection", b) or {}
    if not _finite(b.get("metric")):
        return True
    if bool(c.get("eligible")) != bool(b.get("eligible")):
        return bool(c.get("eligible"))
    return c["metric"] < b["metric"]


def best_record(summary: dict, epoch: int, completed_updates: int) -> dict:
    """The flat ``best_selection`` record of a validation summary or of a flat selection record, today's keys
    (``report.py:415-431``); the source is always the full horizon (decision 49)."""
    summary = plain(summary)
    selection = summary.get("selection", summary)
    return {
        "metric": selection.get("metric"),
        "eligible": selection.get("eligible"),
        "epoch": int(epoch),
        "source": "full_horizon",
        "iterations": summary.get("iterations"),
        "physical_steps": summary.get("physical_steps"),
        "sample_count": summary.get("sample_count"),
        "physical_survivors": summary.get("physical_survivors"),
        "final_energy_joule": summary.get("final_energy_joule"),
        "final_max_penetration_r": summary.get("final_max_penetration_r"),
        "completed_updates": int(completed_updates),
    }


def build_epoch_record(
    *,
    epoch,
    loss,
    updates,
    skipped,
    seconds,
    lr,
    grad_norm_mean,
    grad_norm_max,
    resets,
    regime: dict,
    available_K: list,
    available_H: list,
    validation: dict | None,
) -> dict:
    """One row of ``report["epochs"]`` with the dashboard's key names (``report.py:177-260``); ``updates`` (and
    ``query_count``, one iteration = one update) and ``skipped`` are the epoch's counts, as today; the keys without a
    source in the new Trainer are None."""
    regime = plain(regime) or {}
    return {
        "epoch": epoch,
        "loss": loss,
        "query_count": updates,
        "updates": updates,
        "skipped": skipped,
        "seconds": seconds,
        "learning_rate": lr,
        "gradient_norm_mean": grad_norm_mean,
        "gradient_norm_max": grad_norm_max,
        "step_size_mean": None,
        "step_size_min": None,
        "step_size_max": None,
        "tie_cell_count": None,
        "mean_force_residual_n": None,
        "resets": resets,
        "failures": [],
        "regime": {"name": "scenes", **{k: regime.get(k) for k in _REGIME_KEYS}},
        "available_K": list(available_K),
        "available_H": list(available_H),
        "contact_scene_fraction": None,
        "contact_realized_fraction": None,
        "contact_max_penetration_r": None,
        "validation": validation,
        "full_horizon_validation": validation,
    }


def _csv_row(row: dict) -> dict:
    validation = row.get("validation") or {}
    selection = validation.get("selection") or {}
    regime = row.get("regime") or {}
    out = {k: row.get(k) for k in EPOCH_COLUMNS}
    out.update(
        {
            "selection_metric": selection.get("metric"),
            "selection_eligible": selection.get("eligible"),
            "physical_survivors": validation.get("physical_survivors"),
            "sample_count": validation.get("sample_count"),
            "regime_stage": regime.get("stage"),
            "regime_k_max": regime.get("k_max"),
            "regime_h_max": regime.get("h_max"),
            "regime_updates": regime.get("updates"),
            "full_horizon_selection_metric": selection.get("metric"),
            "full_horizon_selection_eligible": selection.get("eligible"),
        }
    )
    return {k: ("" if v is None else v) for k, v in out.items()}


# ----------------------------------------------------------------------------- the writer


class RunReport:
    """Rank-0 writer of ``report.json``, ``progress.json``, ``epochs.csv`` and ``failure.json`` in ``run_dir``.

    ``log_update`` only refreshes ``progress.json`` (cheap); ``log_epoch`` and ``write`` write all three files;
    ``set_status`` writes ``progress.json`` and ``report.json``. Call ``set_best_selection`` before ``log_epoch`` so
    the epoch's files carry the new record.
    """

    def __init__(
        self, run_dir: str | Path, config, rank_count: int, git_sha: str = "", initialized_from: dict | None = None
    ):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self._phase = "initializing"
        self._epoch = 0
        self._regime = {"name": "scenes"}
        self._latest_loss = None
        self._report = {
            "status": "initializing",
            "updated_at": _utc_now(),
            "config": plain(config.to_dict()),
            "rank_count": int(rank_count),
            "epochs": [],
            "updates": [],
            "completed_epochs": 0,
            "completed_updates": 0,
            "best_selection": None,
            "best_selection_history": [],
            "parameter_count": None,
            "git_sha": str(git_sha),
            "initialized_from": plain(initialized_from),
        }

    @property
    def report(self) -> dict:
        return self._report

    def restore_history(self, old: dict) -> None:
        """A resume in the same run directory keeps its history (``train.py:275-281``)."""
        for key in ("epochs", "updates", "best_selection_history"):
            self._report[key] = list(old.get(key, []))
        self._report["completed_epochs"] = len(self._report["epochs"])
        self._report["completed_updates"] = int(old.get("completed_updates", 0) or 0)
        if old.get("best_selection") is not None:
            self._report["best_selection"] = plain(old["best_selection"])

    def set_parameter_count(self, n: int) -> None:
        self._report["parameter_count"] = int(n)

    def log_update(self, epoch, update, loss, grad_norm, lr, active, resets, skipped, seconds) -> None:
        """Append one update row and refresh ``progress.json``; at most ``updates_history_limit`` rows are kept."""
        row = plain(
            {
                "update": update,
                "epoch": epoch,
                "loss": loss,
                "gradient_norm": grad_norm,
                "learning_rate": lr,
                "active": active,
                "resets": resets,
                "skipped": skipped,
                "seconds": seconds,
            }
        )
        updates = self._report["updates"]
        updates.append(row)
        del updates[: max(0, len(updates) - int(self.config.updates_history_limit))]
        self._report["completed_updates"] = max(self._report["completed_updates"], int(row["update"] or 0))
        self._latest_loss = row["loss"]
        self._epoch = int(row["epoch"] or self._epoch)
        self._write_progress()

    def log_epoch(self, record: dict) -> None:
        """Append a ``build_epoch_record`` row, count the epoch and write all three files."""
        record = plain(record)
        self._report["epochs"].append(record)
        self._report["completed_epochs"] += 1
        self._epoch = int(record.get("epoch") or self._epoch)
        if isinstance(record.get("regime"), dict):
            self._regime = record["regime"]
        self.write()

    def set_best_selection(self, record: dict, epoch: int, reset_reason: str | None = None) -> None:
        """Replace ``best_selection`` with the flat record of ``record``; with ``reset_reason`` the superseded record
        goes onto the history first. Does not write; ``log_epoch`` or ``write`` does."""
        if reset_reason is not None:
            self._report["best_selection_history"].append(
                {"reset_at_epoch": int(epoch), "reason": str(reset_reason), "record": self._report["best_selection"]}
            )
        self._report["best_selection"] = best_record(record, epoch, self._report["completed_updates"])

    def set_status(
        self, status: str, phase: str | None = None, *, epoch: int | None = None, regime: dict | None = None
    ) -> None:
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}; expected one of {STATUSES}")
        self._report["status"] = status
        self._phase = phase or status
        if epoch is not None:
            self._epoch = int(epoch)
        if regime is not None:
            self._regime = {"name": "scenes", **plain(regime)}
        self._write_progress()
        self._write_report()

    def write(self) -> None:
        self._write_report()
        self._write_progress()
        self._write_csv()

    def write_failure(self, record: dict) -> None:
        atomic_write(self.run_dir / "failure.json", dumps(record))

    # -- files

    def _write_report(self) -> None:
        self._report["updated_at"] = _utc_now()
        atomic_write(self.run_dir / "report.json", dumps(self._report))

    def _write_progress(self) -> None:
        atomic_write(self.run_dir / "progress.json", dumps(self.progress()))

    def _write_csv(self) -> None:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=EPOCH_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(_csv_row(row) for row in self._report["epochs"])
        atomic_write(self.run_dir / "epochs.csv", buffer.getvalue())

    def progress(self) -> dict:
        """The ``progress.json`` heartbeat with the dashboard's keys."""
        latest = self._report["epochs"][-1] if self._report["epochs"] else {}
        k_max, h_max = self._regime.get("k_max"), self._regime.get("h_max")
        return {
            "updated_at": _utc_now(),
            "status": self._report["status"],
            "phase": self._phase,
            "epoch": self._epoch,
            "max_epochs": int(self.config.max_epochs),
            "completed_epochs": self._report["completed_epochs"],
            "completed_updates": self._report["completed_updates"],
            "latest_batch_loss": self._latest_loss,
            "available_K": [int(k) for k in self.config.iteration_counts if not _finite(k_max) or k <= k_max]
            or list(latest.get("available_K") or []),
            "available_H": [int(h_max)] if _finite(h_max) else list(latest.get("available_H") or []),
            "regime": dict(self._regime),
        }
