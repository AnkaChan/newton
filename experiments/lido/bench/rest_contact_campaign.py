# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Prepare and supervise a manually approved frozen campaign job.

This module uses the standard library until a worker imports the solvers.
It has no submission, retry, push, training, or follow-up operation.
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SCENE_IDS = tuple(f"{family}{index:02}" for family in ("G", "O") for index in range(1, 7))
MANIFEST_SHA256 = "8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e"
CHECKPOINT_SHA256 = "46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b"
CAMPAIGN_GPU_SECONDS = 20 * 3600
BUNDLE = "generated/rest_contact_benchmark_v1_freeze_20261016"
INPUTS = "generated/rest_contact_campaign_inputs"
RESULTS = "generated/rest_contact_results"
VARIANTS = ("B0", "C0", "S0", "CS")
# Exact frozen cohorts. _verify_runtime checks these against the verified protocol.json.
FROZEN_COHORTS = {
    "G01": (("0", "1", "2", "3"), ("0/ground", "1/ground", "2/ground", "3/ground")),
    "G02": (("0", "1"), ("0/ground", "1/ground")),
    "G03": (("0",), ("0/ground",)),
    "G04": (("0",), ("0/ground",)),
    "G05": (("0",), ("0/ground",)),
    "G06": (("0",), ("0/ground",)),
    "O01": (("1",), ("1/0",)),
    "O02": (("1",), ("1/0",)),
    "O03": (("1",), ("1/0",)),
    "O04": (("0", "1", "2"), ("0/ground", "1/0", "2/1")),
    "O05": (("0", "1", "2"), ("0/ground", "1/ground", "2/0", "2/1")),
    "O06": (("0", "1", "2", "3"), ("0/ground", "1/0", "2/0", "3/0")),
}
COMPARISON_IDENTITIES = (
    "code_commit",
    "scorer_sha256",
    "manifest_sha256",
    "checkpoint_sha256",
    "reference_certificate_sha256",
)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@dataclass(frozen=True)
class JobPlan:
    """Pin one four-GPU allocation. Required identities have no live defaults."""

    job_id: str
    stage: str
    variant: str | None
    code_commit: str
    assets_commit: str
    asset_path: str
    asset_sha256: str
    scorer_sha256: str
    image: str
    initialization_limit_s: int
    teardown_limit_s: int
    allocation_bound_review: str
    launch_approval: str
    bootstrap_sha256: str
    job_script_sha256: str
    reference_certificate_sha256: str | None = None
    manifest_sha256: str = MANIFEST_SHA256
    checkpoint_sha256: str = CHECKPOINT_SHA256

    def __post_init__(self):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", self.job_id):
            raise ValueError("job_id must be a simple unique name")
        if self.stage not in ("reference", "quick", "full"):
            raise ValueError("unknown campaign stage")
        if (self.stage == "reference" and self.variant is not None) or (
            self.stage != "reference" and self.variant not in VARIANTS
        ):
            raise ValueError("variant does not match stage")
        for name in ("code_commit", "assets_commit"):
            if not re.fullmatch("[0-9a-f]{40}", getattr(self, name)):
                raise ValueError(f"{name} must be an exact commit")
        for name in ("asset_sha256", "scorer_sha256", "bootstrap_sha256", "job_script_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", getattr(self, name)):
                raise ValueError(f"{name} must be an exact SHA256")
        path = PurePosixPath(self.asset_path)
        if path.is_absolute() or ".." in path.parts or not self.asset_path.startswith("bench/"):
            raise ValueError("asset_path must stay below bench/ on the pinned assets commit")
        if not re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", self.image):
            raise ValueError("image must be pinned by digest")
        if self.manifest_sha256 != MANIFEST_SHA256 or self.checkpoint_sha256 != CHECKPOINT_SHA256:
            raise ValueError("frozen manifest and checkpoint identities cannot change")
        if self.stage != "reference" and not re.fullmatch("[0-9a-f]{64}", self.reference_certificate_sha256 or ""):
            raise ValueError("NIO plans must pin the qualified reference certificate")
        for value in (self.initialization_limit_s, self.teardown_limit_s):
            if type(value) is not int or value < 0:
                raise ValueError("allocation overhead bounds must be nonnegative integers")
        if self.execution_limit_s <= 20:
            raise ValueError("allocation overhead leaves no execution and output budget")
        if not self.allocation_bound_review.strip() or not self.launch_approval.strip():
            raise ValueError("explicit launch approval and allocation-bound review are required")

    @property
    def limit_s(self) -> int:
        """Keep the frozen wall-time limit, including setup and output."""
        return 1200 if self.stage == "quick" else 3540

    @property
    def reserved_gpu_seconds(self) -> int:
        """Reserve the entire fixed allocation, including initialization and teardown."""
        return 4 * self.limit_s

    @property
    def execution_limit_s(self) -> int:
        """Subtract verified overhead bounds from the maximum allocation length."""
        return self.limit_s - self.initialization_limit_s - self.teardown_limit_s

    def identity(self) -> str:
        """Hash the complete job definition, including the approval records."""
        raw = json.dumps(dataclasses.asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()


def shards() -> tuple[tuple[str, ...], ...]:
    """Assign three frozen scenes to each of four GPU workers."""
    return tuple(SCENE_IDS[index::4] for index in range(4))


def reserve_job(ledger_path: Path, plan: JobPlan) -> dict:
    """Reserve one approved attempt under a file lock. Do not submit it."""
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = (
            json.loads(ledger_path.read_text())
            if ledger_path.exists()
            else {"cap_gpu_seconds": CAMPAIGN_GPU_SECONDS, "entries": []}
        )
        if ledger["cap_gpu_seconds"] != CAMPAIGN_GPU_SECONDS:
            raise ValueError("campaign cap cannot change")
        entries = ledger["entries"]
        if any(row["job_id"] == plan.job_id for row in entries):
            raise ValueError("job already has a reservation; no automatic retry")
        if any(row.get("reservation_exceeded") for row in entries):
            raise ValueError("an allocation overrun requires review before any new job")
        charged = sum(row.get("actual_gpu_seconds", row["reserved_gpu_seconds"]) for row in entries)
        if charged + plan.reserved_gpu_seconds > CAMPAIGN_GPU_SECONDS:
            raise ValueError("reservation exceeds the 20 GPU-hour campaign cap")
        row = {
            "job_id": plan.job_id,
            "plan_sha256": plan.identity(),
            "reserved_gpu_seconds": plan.reserved_gpu_seconds,
            "state": "reserved",
            "launch_approval": plan.launch_approval,
        }
        entries.append(row)
        _write(ledger_path, ledger)
        return row


def close_reservation(ledger_path: Path, job_id: str, *, allocation_seconds: list[float], evidence: str) -> dict:
    """Charge scheduler-measured allocation time, including all failed attempts.

    Each interval starts at allocation, includes INITIALIZING and teardown,
    and ends when all four GPUs are released. Queue time is separate.
    Missing accounting evidence must leave the full reservation in place.
    """
    if (
        not allocation_seconds
        or not evidence.strip()
        or any(not math.isfinite(value) or value < 0 for value in allocation_seconds)
    ):
        raise ValueError("finite allocation intervals and evidence are required")
    ledger_path = Path(ledger_path)
    with ledger_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads(ledger_path.read_text())
        row = next(row for row in ledger["entries"] if row["job_id"] == job_id)
        if row["state"] != "reserved":
            raise ValueError("reservation already closed")
        actual = 4 * sum(allocation_seconds)
        row.update(
            state="closed",
            actual_gpu_seconds=actual,
            allocation_seconds=allocation_seconds,
            accounting_evidence=evidence,
            reservation_exceeded=actual > row["reserved_gpu_seconds"],
        )
        _write(ledger_path, ledger)
        return row


def merge_scenes(plan: JobPlan, rows: dict, *, wall_seconds: float) -> dict:
    """Keep every scene and failure. A partial result can never pass."""
    if set(rows) - set(SCENE_IDS):
        raise ValueError("unexpected scene in result")
    scenes = {name: rows.get(name, {"scene_id": name, "status": "missing", "complete": False}) for name in SCENE_IDS}
    expected_status = f"{plan.stage}_pass"
    totals = {
        key: sum(row.get(key, 0) for row in scenes.values())
        for key in ("body_count", "interface_count", "relative_trace_count")
    }
    cohort_ok = totals == {"body_count": 23, "interface_count": 24, "relative_trace_count": 10}
    passed = (
        plan.stage != "reference"
        and cohort_ok
        and all(
            row.get("status") == expected_status
            and row.get("complete") is True
            and not row.get("query_faults")
            and not row.get("unresolved_prerequisites")
            and not row.get("unfinished_reason")
            for row in scenes.values()
        )
    )
    passed &= all(_row_identity(name, row, dataclasses.asdict(plan)) for name, row in scenes.items())
    passed &= math.isfinite(wall_seconds) and 0 <= wall_seconds <= plan.limit_s
    return {
        "format": "nio-rest-contact-job-v1",
        "job_id": plan.job_id,
        "plan_sha256": plan.identity(),
        "stage": plan.stage,
        "variant": plan.variant,
        "code_commit": plan.code_commit,
        "scorer_sha256": plan.scorer_sha256,
        "manifest_sha256": plan.manifest_sha256,
        "checkpoint_sha256": plan.checkpoint_sha256,
        "reference_certificate_sha256": plan.reference_certificate_sha256,
        "passed": bool(passed),
        "wall_seconds": wall_seconds,
        "cohort_counts_match": cohort_ok,
        "cohort_counts": totals,
        "scenes": scenes,
        "reference_qualification": "separate_suite_gate",
    }


def merge_job(plan: JobPlan, rows: dict, *, setup: list[dict], workers: list[dict], wall_seconds: float) -> dict:
    """Bind scene outcomes to successful setup and all four current workers."""
    result = merge_scenes(plan, rows, wall_seconds=wall_seconds)
    execution_complete = _execution_ok(setup, workers)
    result.update(setup=setup, workers=workers, execution_complete=execution_complete)
    result["passed"] &= execution_complete
    return result


def _execution_ok(setup: list[dict], workers: list[dict]) -> bool:
    return (
        len(setup) == 1
        and len(workers) == 4
        and all(
            row.get("started") is True and row.get("returncode") == 0 and row.get("timed_out") is False
            for row in setup + workers
        )
    )


def _known_process_outcome(row: dict) -> bool:
    if not isinstance(row, dict) or type(row.get("started")) is not bool or type(row.get("timed_out")) is not bool:
        return False
    if row["timed_out"]:
        return "returncode" in row and row["returncode"] is None
    return row["started"] and type(row.get("returncode")) is int


def select_candidate(reports: dict) -> str | None:
    """Require all quick variants, then prefer one switch and lower runtime."""
    if set(reports) != set(VARIANTS):
        raise ValueError("selection needs all four quick reports")
    identities = set()
    for name, report in reports.items():
        if report.get("stage") != "quick" or report.get("variant") != name:
            raise ValueError("wrong quick report identity")
        if (
            set(report.get("scenes", {})) != set(SCENE_IDS)
            or not isinstance(report.get("setup"), list)
            or not isinstance(report.get("workers"), list)
        ):
            raise ValueError("all quick reports need every scene and setup/worker outcomes")
        if len(report["setup"]) != 1 or len(report["workers"]) not in (0, 4):
            raise ValueError("quick report lacks process outcomes")
        if not all(_known_process_outcome(row) for row in report["setup"] + report["workers"]):
            raise ValueError("quick report has incomplete process outcomes")
        if any(
            row.get("scene_id") != scene_id
            or not isinstance(row.get("status"), str)
            or type(row.get("complete")) is not bool
            for scene_id, row in report["scenes"].items()
        ):
            raise ValueError("quick report lacks explicit scene outcomes")
        if any(row["status"] in ("missing", "unreadable", "inputs_not_ready") for row in report["scenes"].values()):
            raise ValueError("quick comparison has missing measurements or unresolved input prerequisites")
        identities.add(tuple(report.get(key) for key in COMPARISON_IDENTITIES))
    if len(identities) != 1:
        raise ValueError("quick reports use different code, scorer, or inputs")
    choices = [
        name for name in ("C0", "S0", "CS") if reports[name].get("passed") is True and _quick_pass(reports[name])
    ]
    if not choices:
        return None
    return min(choices, key=lambda name: (2 if name == "CS" else 1, reports[name]["wall_seconds"], name))


def _quick_pass(report: dict) -> bool:
    """Check the retained evidence rather than trusting a top-level pass flag."""
    rows = report.get("scenes", {})
    if (
        set(rows) != set(SCENE_IDS)
        or report.get("execution_complete") is not True
        or not _execution_ok(report.get("setup", []), report.get("workers", []))
    ):
        return False
    counts = tuple(
        sum(row.get(key, 0) for row in rows.values())
        for key in ("body_count", "interface_count", "relative_trace_count")
    )
    return (
        counts == (23, 24, 10)
        and all(_row_identity(name, row, report) for name, row in rows.items())
        and all(
            row.get("complete") is True
            and row.get("status") == "quick_pass"
            and not row.get("query_faults")
            and not row.get("unfinished_reason")
            and not row.get("unresolved_prerequisites")
            for row in rows.values()
        )
        and math.isfinite(report.get("wall_seconds", math.inf))
        and 0 <= report["wall_seconds"] <= 1200
    )


def require_full_selection(plan: JobPlan, reports: dict) -> str:
    """Block full jobs unless the same code and inputs passed the whole quick screen."""
    selected = select_candidate(reports)
    if plan.stage != "full" or selected is None or plan.variant not in ("B0", selected):
        raise ValueError("full run is not justified by the complete quick screen")
    for key in COMPARISON_IDENTITIES:
        if reports[selected][key] != getattr(plan, key):
            raise ValueError("full plan differs from the quick comparison")
    return selected


def finalize_job_summary(path: Path, result: dict, *, started_s: float, deadline_s: float) -> dict:
    """Check the clock after output, before releasing the hard watchdog."""
    result = dict(result)
    result["output_status"] = "complete"
    _write(path, result)
    finished_s = time.monotonic()
    if finished_s >= deadline_s:
        result.update(
            passed=False,
            execution_complete=False,
            output_status="timeout_final_output",
            wall_seconds=finished_s - started_s,
        )
        _write(path, result)
    return result


def _row_identity(name: str, row: dict, identity: dict) -> bool:
    """Require exact scene cohorts, fixed sampling, and matching run identities."""
    body_ids, interface_ids = FROZEN_COHORTS[name]
    relative_ids = tuple(edge for edge in interface_ids if not edge.endswith("/ground"))
    steps = 600 if identity["stage"] == "quick" else 3600
    return (
        row.get("scene_id") == name
        and tuple(row.get("body_ids", ())) == body_ids
        and tuple(row.get("interface_ids", ())) == interface_ids
        and tuple(row.get("relative_interface_ids", ())) == relative_ids
        and (row.get("body_count"), row.get("interface_count"), row.get("relative_trace_count"))
        == (len(body_ids), len(interface_ids), len(relative_ids))
        and row.get("mode") == identity["stage"]
        and row.get("protocol_kind") == "nio"
        and row.get("sample_rate_hz") == 300
        and row.get("required_steps") == steps
        and row.get("completed_steps") == steps
        and row.get("completed_physical_steps") == steps
        and row.get("completed_queries") == 8 * steps
        and not row.get("invalid_events")
        and not row.get("unresolved_events")
        and all(
            row.get(key) == identity.get(key)
            for key in (
                "variant",
                "manifest_sha256",
                "checkpoint_sha256",
                "scorer_sha256",
                "reference_certificate_sha256",
            )
        )
    )


def _kill_group(pid: int, sig=signal.SIGKILL) -> None:
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def supervise(
    commands: list[list[str]],
    *,
    started_s: float,
    limit_s: float,
    output_reserve_s: float,
    log_dir: Path,
    registry: Path | None = None,
    cwd: Path | None = None,
    env: dict | None = None,
) -> list[dict]:
    """Run each command once and kill its whole process group at the deadline.

    The public job path supplies the frozen limit and the original clock.
    Small independent development tests can use shorter limits here.
    """
    if not all(math.isfinite(value) for value in (started_s, limit_s, output_reserve_s)) or not (
        0 <= output_reserve_s < limit_s and started_s <= time.monotonic()
    ):
        raise ValueError("invalid supervisor clock")
    log_dir.mkdir(parents=True, exist_ok=True)
    deadline = started_s + limit_s - output_reserve_s
    children, logs = [], []
    results = [{"returncode": None, "timed_out": True, "started": False} for _ in commands]
    try:
        for index, command in enumerate(commands):
            if time.monotonic() >= deadline:
                break
            log = (log_dir / f"process_{index}.log").open("wb")
            logs.append(log)
            child = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, cwd=cwd, env=env, start_new_session=True
            )
            children.append(child)
            results[index]["started"] = True
            if registry is not None:
                _write(registry, [process.pid for process in children])
        while any(child.poll() is None for child in children) and time.monotonic() < deadline:
            time.sleep(min(0.02, max(0, deadline - time.monotonic())))
        for index, child in enumerate(children):
            code = child.poll()
            results[index].update(returncode=code, timed_out=code is None)
    finally:
        # Also kill descendants left behind by a parent that exited early.
        for child in children:
            _kill_group(child.pid)
        for child in children:
            child.wait(timeout=1)
        for log in logs:
            log.close()
        if registry is not None:
            _write(registry, [])
    return results


def stage_assets(archive: Path, repo: Path, plan: JobPlan) -> None:
    """Extract one pinned assets archive into permitted generated paths only."""
    if _digest(archive) != plan.asset_sha256:
        raise ValueError("staged input archive hash differs")
    roots = (BUNDLE, INPUTS, RESULTS, "generated/rest_contact_preview_20261016/scenes")
    with tarfile.open(archive) as stream:
        for member in stream.getmembers():
            name = PurePosixPath(member.name)
            allowed = any(name == PurePosixPath(root) or PurePosixPath(root) in name.parents for root in roots)
            current_output = PurePosixPath(RESULTS) / plan.job_id
            allowed &= name != current_output and current_output not in name.parents
            if name.is_absolute() or ".." in name.parts or not allowed or not (member.isdir() or member.isfile()):
                raise ValueError(f"unsafe or unexpected staged path: {member.name}")
        stream.extractall(repo, filter="data")


def _load_plan(path: Path) -> JobPlan:
    return JobPlan(**json.loads(path.read_text()))


def _verify_runtime(repo: Path, plan: JobPlan) -> None:
    from .rest_contact_inputs import source_identity, verify_frozen_inputs

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if commit != plan.code_commit or subprocess.check_output(["git", "diff", "HEAD", "--"], cwd=repo):
        raise ValueError("solver code is not the pinned clean revision")
    identity = json.loads((repo / "experiments/lido/docs/rest_contact_scorer_identity_v1.json").read_text())["source"]
    if identity["sha256"] != plan.scorer_sha256 or source_identity(repo, list(identity["files"])) != identity:
        raise ValueError("scorer identity differs from the plan")
    result = verify_frozen_inputs(repo / BUNDLE, repo=repo, checkpoint=repo / INPUTS / "checkpoint.pt")
    if result["errors"]:
        raise ValueError(f"frozen inputs differ: {result['errors']}")
    protocol = json.loads((repo / BUNDLE / "protocol.json").read_text())
    cohorts = {
        scene["id"]: (
            tuple(str(body) for body in scene["free_body_ids"]),
            tuple(f"{edge['body']}/{edge['support']}" for edge in scene["expected_supports"]),
        )
        for scene in protocol["scenes"]
    }
    if cohorts != FROZEN_COHORTS:
        raise ValueError("campaign cohorts differ from the verified frozen protocol")


def _worker(plan_path: Path, repo: Path, shard: int, started_s: float) -> int:
    from .rest_contact_metrics import RestMode
    from .rest_contact_run import RunBudget, require_reference, run_frozen_scene

    plan = _load_plan(plan_path)
    _verify_runtime(repo, plan)
    if plan.stage != "reference":
        certificate_path = repo / INPUTS / "reference_suite.json"
        if _digest(certificate_path) != plan.reference_certificate_sha256:
            raise ValueError("reference certificate differs from the immutable plan")
        certificate = json.loads(certificate_path.read_text())
        for name in SCENE_IDS:
            require_reference(certificate, scene_id=name, scorer_sha256=plan.scorer_sha256)
        if plan.stage == "full":
            quick = {
                name: json.loads((repo / INPUTS / "quick_reports" / f"{name}.json").read_text()) for name in VARIANTS
            }
            require_full_selection(plan, quick)
    output = repo / RESULTS / plan.job_id
    for name in shards()[shard]:
        try:
            if plan.stage == "reference":
                from .rest_contact_reference import PreparationBudget
                from .rest_contact_reference_run import prepare_frozen_scene_reference

                qualification = repo / INPUTS / "qualification.json"
                result = prepare_frozen_scene_reference(
                    bundle=repo / BUNDLE,
                    docs=repo / "experiments/lido/docs",
                    repo=repo,
                    scene_id=name,
                    mapping_record=repo / INPUTS / "mapping.json",
                    budget=PreparationBudget(started_s),
                    device="cuda:0",
                    output_dir=output / name,
                    qualification_record=qualification if qualification.is_file() else None,
                )
            else:
                result = run_frozen_scene(
                    repo=repo,
                    bundle=repo / BUNDLE,
                    checkpoint=repo / INPUTS / "checkpoint.pt",
                    certificate_path=certificate_path,
                    scene_id=name,
                    variant=plan.variant,
                    mode=RestMode(plan.stage),
                    device="cuda:0",
                    budget=RunBudget(started_s, plan.limit_s),
                    output_dir=output / name,
                )
        except Exception as exc:
            result = {
                "scene_id": name,
                "status": "inputs_not_ready",
                "complete": False,
                "error": f"{type(exc).__name__}:{exc}",
            }
        unfinished = str(result.get("unfinished_reason", ""))
        if any(reason in unfinished for reason in ("TimeoutError", "allocation_deadline", "final_output_reserve")):
            result["status"] = "timeout"
        _write(output / f"{name}.json", result)
    return 0


def _watchdog(registry: Path, done: Path, parent_pid: int, deadline: float) -> int:
    """Remain independent of solver imports and active native kernels."""
    while not done.exists() and time.monotonic() < deadline:
        time.sleep(min(0.1, max(0, deadline - time.monotonic())))
    if not done.exists():
        try:
            for pid in json.loads(registry.read_text()):
                _kill_group(pid)
        finally:
            try:
                os.kill(parent_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    return 0


def _bootstrap(args) -> int:
    bootstrap_s = time.monotonic()  # before clone, environment setup, asset reads, and all output
    plan = _load_plan(args.plan)
    started_s = bootstrap_s - plan.initialization_limit_s
    for key, expected in (
        ("JOB_ID", plan.job_id),
        ("STAGE", plan.stage),
        ("IMAGE", plan.image),
        ("EXECUTION_LIMIT_S", str(plan.execution_limit_s)),
    ):
        if os.environ.get(f"NIO_TEMPLATE_{key}") != expected:
            raise ValueError("rendered workflow differs from the approved plan")
    if not args.root.is_absolute() or not re.fullmatch(r"[A-Za-z0-9_./-]+", str(args.root)):
        raise ValueError("durable root must be an absolute simple path")
    if _digest(Path(__file__)) != plan.bootstrap_sha256 or _digest(args.script) != plan.job_script_sha256:
        raise ValueError("injected supervisor or job script differs from the approved plan")
    reservation = json.loads(args.reservation.read_text())
    if (
        reservation.get("plan_sha256") != plan.identity()
        or reservation.get("state") != "reserved"
        or (reservation.get("reserved_gpu_seconds") != plan.reserved_gpu_seconds)
    ):
        raise ValueError("approved plan has no matching budget reservation")
    root = args.root / plan.job_id
    if not args.root.parent.is_dir():
        raise ValueError("verified durable mount is absent")
    args.root.mkdir(exist_ok=True)
    root.mkdir(parents=False, exist_ok=False)
    registry, done = root / "process_groups.json", root / "finished"
    _write(registry, [])
    _write(root / "plan.json", dataclasses.asdict(plan))
    _write(root / "summary.json", merge_scenes(plan, {}, wall_seconds=0.0))
    watchdog = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "watchdog",
            str(registry),
            str(done),
            str(os.getpid()),
            str(started_s + plan.limit_s - plan.teardown_limit_s),
        ],
        start_new_session=True,
    )
    repo = root / "repo"
    environment = dict(
        os.environ,
        NIO_JOB_ROOT=str(root),
        NIO_CODE_COMMIT=plan.code_commit,
        NIO_ASSETS_COMMIT=plan.assets_commit,
        NIO_ASSET_PATH=plan.asset_path,
        NIO_PLAN_PATH=str(args.plan.resolve()),
        NIO_BOOTSTRAP=str(Path(__file__).resolve()),
    )
    rows, process_results = {}, []
    try:
        setup = supervise(
            [["bash", str(args.script)]],
            started_s=started_s,
            limit_s=plan.limit_s,
            output_reserve_s=20 + plan.teardown_limit_s,
            log_dir=root / "setup",
            registry=registry,
            env=environment,
        )
        if setup[0]["returncode"] == 0 and not setup[0]["timed_out"]:
            commands = []
            for index in range(4):
                commands.append(
                    [
                        str(repo / ".venv/bin/python"),
                        "-m",
                        "experiments.lido.bench.rest_contact_campaign",
                        "worker",
                        str(root / "plan.json"),
                        str(repo),
                        str(index),
                        str(started_s),
                    ]
                )
            process_results = supervise(
                commands,
                started_s=started_s,
                limit_s=plan.limit_s,
                output_reserve_s=20 + plan.teardown_limit_s,
                log_dir=root / "workers",
                registry=registry,
                cwd=repo,
                env=environment,
            )
        for name in SCENE_IDS:
            path = repo / RESULTS / plan.job_id / f"{name}.json"
            if path.is_file():
                try:
                    rows[name] = json.loads(path.read_text())
                except (OSError, ValueError):
                    rows[name] = {"scene_id": name, "status": "unreadable", "complete": False}
            else:
                shard_index = SCENE_IDS.index(name) % 4
                timed_out = setup[0]["timed_out"] or (
                    bool(process_results) and process_results[shard_index]["timed_out"]
                )
                rows[name] = {"scene_id": name, "status": "timeout" if timed_out else "missing", "complete": False}
        assembly = []
        if plan.stage == "reference" and setup[0]["returncode"] == 0:
            assembly = supervise(
                [
                    [
                        str(repo / ".venv/bin/python"),
                        "-m",
                        "experiments.lido.bench.rest_contact_campaign",
                        "assemble",
                        str(root / "plan.json"),
                        str(repo),
                    ]
                ],
                started_s=started_s,
                limit_s=plan.limit_s,
                output_reserve_s=2 + plan.teardown_limit_s,
                log_dir=root / "assembly",
                registry=registry,
                cwd=repo,
                env=environment,
            )
        result = merge_job(plan, rows, setup=setup, workers=process_results, wall_seconds=time.monotonic() - started_s)
        result.update(
            setup=setup,
            workers=process_results,
            assembly=assembly,
            bootstrap_elapsed_seconds=time.monotonic() - bootstrap_s,
            initialization_bound_seconds=plan.initialization_limit_s,
            teardown_bound_seconds=plan.teardown_limit_s,
            allocation_accounting="await_scheduler_release_record",
        )
        result = finalize_job_summary(
            root / "summary.json",
            result,
            started_s=started_s,
            deadline_s=started_s + plan.limit_s - plan.teardown_limit_s,
        )
        if plan.stage == "reference":
            return 0 if result["execution_complete"] and assembly and assembly[0]["returncode"] == 0 else 1
        return 0 if result["execution_complete"] and all(row.get("complete") for row in rows.values()) else 1
    finally:
        done.touch()
        watchdog.wait(timeout=1)


def main(argv=None) -> int:
    """Expose local preparation and explicit container entry points only."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate-plan", "reserve"):
        sub = commands.add_parser(name)
        sub.add_argument("plan", type=Path)
        if name == "reserve":
            sub.add_argument("ledger", type=Path)
    close = commands.add_parser("close")
    close.add_argument("ledger", type=Path)
    close.add_argument("job_id")
    close.add_argument("--allocation-seconds", type=float, nargs="+", required=True)
    close.add_argument("--evidence", required=True)
    extract = commands.add_parser("stage-assets")
    extract.add_argument("plan", type=Path)
    extract.add_argument("archive", type=Path)
    extract.add_argument("repo", type=Path)
    boot = commands.add_parser("bootstrap")
    for name in ("plan", "reservation", "script", "root"):
        boot.add_argument(f"--{name}", type=Path, required=True)
    worker = commands.add_parser("worker")
    worker.add_argument("plan", type=Path)
    worker.add_argument("repo", type=Path)
    worker.add_argument("shard", type=int, choices=range(4))
    worker.add_argument("started_s", type=float)
    assemble = commands.add_parser("assemble")
    assemble.add_argument("plan", type=Path)
    assemble.add_argument("repo", type=Path)
    watch = commands.add_parser("watchdog")
    watch.add_argument("registry", type=Path)
    watch.add_argument("done", type=Path)
    watch.add_argument("parent_pid", type=int)
    watch.add_argument("deadline", type=float)
    args = parser.parse_args(argv)
    if args.command == "bootstrap":
        return _bootstrap(args)
    if args.command == "worker":
        # Each subprocess sees one physical GPU, but the solver always uses local cuda:0.
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
        if len(visible) != 4:
            raise ValueError("job must expose exactly four allocated GPUs")
        os.environ["CUDA_VISIBLE_DEVICES"] = visible[args.shard]
        return _worker(args.plan, args.repo, args.shard, args.started_s)
    if args.command == "assemble":
        from .rest_contact_certificate import assemble_reference_certificate

        plan = _load_plan(args.plan)
        output = args.repo / RESULTS / plan.job_id
        result = assemble_reference_certificate(
            repo=args.repo,
            scene_paths={name: output / name / "reference.json" for name in SCENE_IDS},
            output_path=output / "reference_suite.json",
        )
        return int(result["status"] != "qualified")
    if args.command == "watchdog":
        return _watchdog(args.registry, args.done, args.parent_pid, args.deadline)
    if args.command == "stage-assets":
        stage_assets(args.archive, args.repo, _load_plan(args.plan))
        return 0
    if args.command == "close":
        result = close_reservation(
            args.ledger, args.job_id, allocation_seconds=args.allocation_seconds, evidence=args.evidence
        )
    else:
        plan = _load_plan(args.plan)
        result = (
            reserve_job(args.ledger, plan)
            if args.command == "reserve"
            else {
                "plan_sha256": plan.identity(),
                "limit_s": plan.limit_s,
                "reserved_gpu_seconds": plan.reserved_gpu_seconds,
                "scene_shards": shards(),
                "submits_jobs": False,
            }
        )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
