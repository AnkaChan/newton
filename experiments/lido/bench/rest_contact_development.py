# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Collect local development measurements while reference qualification is pending.

Reuse the frozen inputs, approved scorer and committed-state runner. Results
always retain ``inputs_not_ready``. This tool cannot issue a benchmark pass or
reference certificate. Use an external process timeout as the hard stop.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

from .rest_contact_inputs import CHECKPOINT_SHA256, SCENE_IDS, source_identity, verify_frozen_inputs
from .schema import _encode, file_sha256

_STARTED_S = time.monotonic()

_VARIANTS = ("B0", "C0", "S0", "CS")
_OUTPUT_ROOT = Path("generated/rest_contact_fix_20261016")
_BUNDLE = Path("generated/rest_contact_benchmark_v1_freeze_20261016")
_CHECKPOINT = Path("generated/rest_contact_preview_20261016/checkpoints/globalnorm_trans_cool80.pt")
_CLAIM_SCRIPT = "/home/horde/Code/AI-Docs/Envs/scripts/gpu-claim.sh"
_TRAINING_METADATA_FIELDS = frozenset(
    {
        "learning_rate",
        "lr_schedule",
        "lr_final",
        "lr_warmup_updates",
        "schedule_start_epoch",
        "schedule_epochs",
        "weight_decay",
        "gradient_clip_norm",
        "max_epochs",
        "batch_size",
        "budget_cap",
        "state_count",
        "queries_per_epoch",
        "tick_updates",
        "tick_scene_count",
        "checkpoint_interval",
        "checkpoint_minutes",
        "log_every",
        "verbose",
        "device",
        "cpu_threads",
        "preparation_workers",
        "selection_source",
        "early_stopping",
        "updates_history_limit",
        "seed",
    }
)
_MERGE_IDENTITIES = (
    "checkpoint_sha256",
    "baseline_checkpoint_sha256",
    "solver_source",
    "scorer_source",
    "variant",
    "mode",
)


def _write(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(_encode(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _checkpoint_identity(path: Path, expected: str) -> dict:
    if not re.fullmatch("[0-9a-f]{64}", expected or ""):
        raise ValueError("checkpoint needs an explicit SHA256")
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"checkpoint SHA256 mismatch: {path}")
    return {"path": str(path), "sha256": actual, "bytes": path.stat().st_size}


def _require_compatible_config(baseline, candidate) -> None:
    baseline_fields, candidate_fields = vars(baseline), vars(candidate)
    changed = sorted(
        name
        for name in (baseline_fields.keys() | candidate_fields.keys()) - _TRAINING_METADATA_FIELDS
        if baseline_fields.get(name) != candidate_fields.get(name)
    )
    if changed:
        raise ValueError(f"candidate inference configuration differs from baseline: {changed}")


def _validate_selection(repo: Path, output: Path, scenes: tuple[str, ...]) -> None:
    root = (repo / _OUTPUT_ROOT).resolve()
    if output.resolve() == root or not output.resolve().is_relative_to(root):
        raise ValueError(f"output must be a fresh child directory under {root}")
    if not scenes or scenes != tuple(name for name in SCENE_IDS if name in scenes):
        raise ValueError("scenes must be a nonempty unique subset in frozen G01..G06, O01..O06 order")


def _summary(scenes: tuple[str, ...], variant: str, mode: str) -> dict:
    return {
        "format": "nio-rest-contact-development-v1",
        "status": "inputs_not_ready",
        "benchmark_qualified": False,
        "purpose": "local solver development; raw measurements only",
        "unresolved_prerequisites": ["reference_qualification_pending"],
        "variant": variant,
        "mode": mode,
        "requested_scene_ids": list(scenes),
        "fixed_scene_ids": list(SCENE_IDS),
        "complete_frozen_cohort_requested": scenes == SCENE_IDS,
        "execution_status": "running",
        "scenes": {
            name: {
                "scene_id": name,
                "status": "inputs_not_ready",
                "complete": False,
                "completed_physical_steps": None if name in scenes else 0,
                "completed_queries": None if name in scenes else 0,
                "seconds_per_physical_step": None,
                "execution_status": "pending" if name in scenes else "not_requested",
                "unresolved_prerequisites": ["reference_qualification_pending"],
            }
            for name in SCENE_IDS
        },
    }


def _run_scene(net, cfg, options, *, bundle, docs, scene_id, mode, device, budget, output):
    import torch

    from .. import physics
    from ..fusion import Fusion
    from ..step import Step
    from .rest_contact_metrics import RestMode
    from .rest_contact_run import run_committed_trace
    from .rest_contact_scene import FrozenNioSceneScorer

    budget.check()
    spec = importlib.util.spec_from_file_location("frozen_nio_development_factory", bundle / "scenes/scene_factory.py")
    factory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(factory)
    batch = None
    previous_deterministic = physics.DETERMINISTIC
    try:
        execution = json.loads((bundle / "protocol.json").read_text())["execution"]
        _, batch, _ = factory.build_preview_batch(bundle / "scenes" / f"{scene_id}.json", cfg, device)
        bound = FrozenNioSceneScorer(batch, bundle=bundle, docs=docs, scene_id=scene_id, mode=RestMode(mode))
        physics.DETERMINISTIC = execution["physics_deterministic"]
        fusion = Fusion(solver=execution["fusion_solver"], batched=execution["fusion_batched"])
        if batch.device.type == "cuda":
            torch.cuda.synchronize(batch.device)
        started = time.monotonic()
        result = run_committed_trace(
            Step(net, fusion=fusion, **options), batch, bound, budget=budget, output_dir=output
        )
        if batch.device.type == "cuda":
            torch.cuda.synchronize(batch.device)
        result["synchronized_wall_seconds"] = time.monotonic() - started
        result["fusion_backend"] = {
            "solver": fusion.solver,
            "batched": fusion.batched,
            "batch_factor_types": sorted({type(factor).__name__ for factor in (batch.fusion_cache or {}).values()}),
            "grid_factor_types": sorted({type(factor).__name__ for factor in fusion.factors.values()}),
        }
    finally:
        physics.DETERMINISTIC = previous_deterministic
        if batch is not None:
            batch.release()
    completed = result["completed_physical_steps"]
    result["seconds_per_physical_step"] = (
        {"wall": result["synchronized_wall_seconds"] / completed}
        | {name: seconds / completed for name, seconds in result["cost_seconds"].items()}
        if completed
        else None
    )
    result["timing_scope"] = "wall includes scoring, trace writes and query validity; queries include validity"
    result["execution_status"] = "complete" if result["complete"] else "incomplete"
    result["status"] = "inputs_not_ready"
    result["benchmark_qualified"] = False
    _write(output / "summary.json", result)
    return result


def _merge_workers(result: dict, workers: list[dict | None], outcomes: list[dict]) -> None:
    """Retain all scene rows when a worker times out, changes identity, or fails."""
    expected_steps = 600 if result["mode"] == "quick" else 3600
    execution_ok = len(workers) == len(outcomes) == 4
    for index in range(4):
        worker = workers[index] if index < len(workers) else None
        outcome = outcomes[index] if index < len(outcomes) else {"timed_out": False, "returncode": None}
        scenes = SCENE_IDS[index::4]
        identities_ok = worker is not None and all(worker.get(key) == result.get(key) for key in _MERGE_IDENTITIES)
        identities_ok = identities_ok and worker.get("requested_scene_ids") == list(scenes)
        identities_ok = identities_ok and not worker.get("integrity_errors")
        execution_ok &= bool(identities_ok and outcome.get("returncode") == 0 and not outcome.get("timed_out"))
        for name in scenes:
            row = worker.get("scenes", {}).get(name) if identities_ok else None
            if row is None:
                reason = "timeout" if outcome.get("timed_out") else "missing" if worker is None else "invalidated"
                result["scenes"][name].update(execution_status=reason, complete=False)
                execution_ok = False
                continue
            row = dict(row)
            complete = (
                row.get("scene_id") == name
                and row.get("complete") is True
                and row.get("completed_physical_steps") == expected_steps
                and row.get("completed_queries") == 8 * expected_steps
            )
            row["status"] = "inputs_not_ready"
            row["benchmark_qualified"] = False
            row["complete"] = complete
            if not complete and outcome.get("timed_out"):
                row["execution_status"] = "timeout"
            elif not complete and outcome.get("returncode") != 0 and row.get("execution_status") == "pending":
                row["execution_status"] = "failed"
            result["scenes"][name] = row
            execution_ok &= complete
    result["worker_outcomes"] = outcomes
    result["execution_status"] = "complete" if execution_ok else "incomplete"
    steps = sum(row.get("completed_physical_steps") or 0 for row in result["scenes"].values())
    timed = [
        row
        for row in result["scenes"].values()
        if row.get("completed_physical_steps") and row.get("synchronized_wall_seconds") is not None
    ]
    timed_steps = sum(row["completed_physical_steps"] for row in timed)
    seconds = sum(row["synchronized_wall_seconds"] for row in timed)
    result["aggregate_runtime"] = {
        "completed_physical_steps": steps,
        "timed_physical_steps": timed_steps,
        "timed_scene_count": len(timed),
        "summed_scene_wall_seconds": seconds,
        "seconds_per_physical_step": seconds / timed_steps if timed_steps else None,
    }


def _run_workers(args, *, repo, bundle, baseline, checkpoint, output, result, started_s):
    from .rest_contact_campaign import supervise

    if args.claim_gpus:
        jobs = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
        ).strip()
        if jobs:
            raise ValueError("local GPUs have compute jobs; reserve an idle timing allocation first")
        if not Path(_CLAIM_SCRIPT).is_file():
            raise ValueError("local GPU claim script is unavailable")
    limit_s = 1200 if args.mode == "quick" else 3540
    registry, done = output / "process_groups.json", output / "finished"
    _write(registry, [])
    watchdog = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "experiments.lido.bench.rest_contact_campaign",
            "watchdog",
            str(registry),
            str(done),
            str(os.getpid()),
            str(started_s + limit_s),
        ],
        cwd=repo,
        start_new_session=True,
    )
    try:
        commands = []
        for index in range(4):
            command = [
                sys.executable,
                "-m",
                "experiments.lido.bench.rest_contact_development",
                "--repo",
                str(repo),
                "--bundle",
                str(bundle),
                "--baseline-checkpoint",
                str(baseline),
                "--checkpoint",
                str(checkpoint),
                "--checkpoint-sha256",
                result["checkpoint_sha256"],
                "--label",
                args.label,
                "--out",
                str(output / f"worker_{index}"),
                "--variant",
                args.variant,
                "--mode",
                args.mode,
                "--shard",
                str(index),
                "--started-monotonic-s",
                str(started_s),
                "--device",
                "cuda:0" if args.claim_gpus else args.devices[index],
            ]
            if args.claim_gpus:
                command = [
                    "bash",
                    "-c",
                    'source "$1" "$2" occupy || exit 1; shift 2; "$@"',
                    "nio-rest-worker",
                    _CLAIM_SCRIPT,
                    "nio-rest-fix-astra",
                    *command,
                ]
            commands.append(command)
        outcomes = supervise(
            commands,
            started_s=started_s,
            limit_s=limit_s,
            output_reserve_s=20,
            log_dir=output / "logs",
            registry=registry,
            cwd=repo,
        )
        workers = []
        for index in range(4):
            try:
                workers.append(json.loads((output / f"worker_{index}/summary.json").read_text()))
            except (OSError, ValueError):
                workers.append(None)
        _merge_workers(result, workers, outcomes)
        _write(output / "summary.json", result)
        return watchdog, done
    except BaseException:
        done.touch()
        watchdog.wait(timeout=1)
        raise


def main(argv=None) -> int:
    """Collect requested frozen traces and leave every qualification gate pending."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--bundle", type=Path, default=_BUNDLE)
    parser.add_argument("--baseline-checkpoint", type=Path, default=_CHECKPOINT)
    parser.add_argument("--checkpoint", type=Path, default=_CHECKPOINT)
    parser.add_argument("--checkpoint-sha256", help="required for a candidate; the primary hash is never changed")
    parser.add_argument("--label", default="primary")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=_VARIANTS, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--scenes", choices=SCENE_IDS, nargs="+")
    selection.add_argument("--shard", type=int, choices=range(4))
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", action="store_true", help="run the four fixed scene shards under one deadline")
    parser.add_argument("--devices", nargs=4, default=["cuda:0", "cuda:1", "cuda:2", "cuda:3"])
    parser.add_argument("--claim-gpus", action="store_true", help="claim each local worker GPU with the VM script")
    parser.add_argument("--started-monotonic-s", type=float, help="original shared allocation clock on this node")
    args = parser.parse_args(argv)
    if args.workers and (args.scenes is not None or args.shard is not None):
        parser.error("four-worker mode always requests the complete fixed suite")
    if args.claim_gpus and not args.workers:
        parser.error("--claim-gpus requires --workers; claim a single-worker GPU in the calling shell")
    repo = args.repo.resolve()
    bundle, checkpoint, output = (repo / path for path in (args.bundle, args.checkpoint, args.out))
    baseline = repo / args.baseline_checkpoint
    expected = args.checkpoint_sha256
    if expected is None and checkpoint.resolve() == baseline.resolve():
        expected = CHECKPOINT_SHA256
    if not re.fullmatch("[0-9a-f]{64}", expected or ""):
        parser.error("a candidate checkpoint requires --checkpoint-sha256 with 64 lowercase hexadecimal digits")
    scenes = SCENE_IDS[args.shard :: 4] if args.shard is not None else tuple(args.scenes or SCENE_IDS)
    _validate_selection(repo, output, scenes)
    output.mkdir(parents=True, exist_ok=False)
    result = _summary(scenes, args.variant, args.mode)
    started_s = _STARTED_S if args.started_monotonic_s is None else args.started_monotonic_s
    result.update(
        {
            "device": args.device,
            "bundle": str(bundle),
            "checkpoint": str(checkpoint),
            "label": args.label,
            "checkpoint_sha256": expected,
            "baseline_checkpoint": str(baseline),
            "baseline_checkpoint_sha256": CHECKPOINT_SHA256,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
    )
    summary_path = output / "summary.json"
    _write(summary_path, result)

    scorer_record = solver_record = watchdog_guard = None
    try:
        from .rest_contact_run import RunBudget, runtime_source_identity, variant_options

        limit_s = 1200 if args.mode == "quick" else 3540
        budget = RunBudget(started_s, limit_s)
        budget.check()
        result["budget"] = {
            "limit_s": limit_s,
            "scope": "one invocation, including setup, all requested scenes, and output",
            "hard_stop": "independent watchdog" if args.workers else "caller or parent supervisor",
        }
        before = verify_frozen_inputs(bundle, repo=repo, checkpoint=baseline)
        result["input_verification_before"] = before
        if before["errors"]:
            raise ValueError(f"frozen input verification failed: {before['errors']}")
        result["candidate_identity_before"] = _checkpoint_identity(checkpoint, expected)
        docs = repo / "experiments/lido/docs"
        scorer_record = json.loads((docs / "rest_contact_scorer_identity_v1.json").read_text())["source"]
        if source_identity(repo, list(scorer_record["files"])) != scorer_record:
            raise ValueError("scorer source differs from its reviewed identity")
        solver_record = runtime_source_identity(repo)
        result.update({"scorer_source": scorer_record, "solver_source": solver_record})
        result["frozen_execution"] = json.loads((bundle / "protocol.json").read_text())["execution"]
        budget.check()
        if args.workers:
            watchdog_guard = _run_workers(
                args,
                repo=repo,
                bundle=bundle,
                baseline=baseline,
                checkpoint=checkpoint,
                output=output,
                result=result,
                started_s=started_s,
            )
        else:
            from ..rollout import load_network
            from ..step import translation_options

            with warnings.catch_warnings(record=True) as caught:
                baseline_net, baseline_cfg = load_network(str(baseline), device="cpu")
                if expected == CHECKPOINT_SHA256:
                    net, cfg = baseline_net.to(args.device).eval(), baseline_cfg
                else:
                    net, cfg = load_network(str(checkpoint), device=args.device)
                del baseline_net
            if caught:
                raise ValueError(f"checkpoint load warnings: {[str(item.message) for item in caught]}")
            _require_compatible_config(baseline_cfg, cfg)
            if cfg.translation_mode != "lognorm" or cfg.global_norm_source != "translation":
                raise ValueError("checkpoint architecture differs from the primary frozen checkpoint")
            options = translation_options(cfg)
            options.update(variant_options(args.variant))
            result.update(options=options, checkpoint_config=cfg.to_dict(), baseline_config=baseline_cfg.to_dict())
            _write(summary_path, result)
            for scene_id in scenes:
                try:
                    row = _run_scene(
                        net,
                        baseline_cfg,
                        options,
                        bundle=bundle,
                        docs=docs,
                        scene_id=scene_id,
                        mode=args.mode,
                        device=args.device,
                        budget=budget,
                        output=output / scene_id,
                    )
                except (TimeoutError, RuntimeError, ValueError, FloatingPointError) as exc:
                    row = result["scenes"][scene_id] | {
                        "execution_status": "timeout" if isinstance(exc, TimeoutError) else "failed",
                        "error": f"{type(exc).__name__}:{exc}",
                    }
                result["scenes"][scene_id] = row
                _write(summary_path, result)
                print(
                    f"{scene_id}: {row['execution_status']}; raw metrics={row.get('metrics_status', 'unavailable')}",
                    flush=True,
                )
            result["execution_status"] = (
                "complete" if all(result["scenes"][name]["complete"] for name in scenes) else "incomplete"
            )
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as exc:
        result["execution_status"] = "failed"
        result["error"] = f"{type(exc).__name__}:{exc}"
    finally:
        after = verify_frozen_inputs(bundle, repo=repo, checkpoint=baseline)
        result["input_verification_after"] = after
        integrity_errors = list(after["errors"])
        try:
            result["candidate_identity_after"] = _checkpoint_identity(checkpoint, expected)
        except (OSError, ValueError) as exc:
            integrity_errors.append(f"candidate_identity_failed:{exc}")
        if scorer_record is not None:
            try:
                if source_identity(repo, list(scorer_record["files"])) != scorer_record:
                    integrity_errors.append("scorer_changed_during_run")
                if solver_record is not None and runtime_source_identity(repo) != solver_record:
                    integrity_errors.append("solver_changed_during_run")
            except (OSError, ValueError) as exc:
                integrity_errors.append(f"source_identity_unavailable:{exc}")
        result["integrity_errors"] = integrity_errors
        if integrity_errors:
            result["execution_status"] = "invalidated"
            result["unresolved_prerequisites"].append("inputs_or_source_changed")
        result["wall_seconds_including_setup"] = time.monotonic() - started_s
        if result["wall_seconds_including_setup"] >= (1200 if args.mode == "quick" else 3540):
            result["execution_status"] = "timeout"
            result["budget_exceeded"] = True
        _write(summary_path, result)
        if watchdog_guard is not None:
            watchdog, done = watchdog_guard
            done.touch()
            watchdog.wait(timeout=1)
    print(f"Measurements: {summary_path}; benchmark status: inputs_not_ready", flush=True)
    return int(result["execution_status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
