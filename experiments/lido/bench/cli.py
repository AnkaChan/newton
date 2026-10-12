# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The benchmark CLI (design section 6): `python -m experiments.lido.bench <subcommand>`.

    build-states --out <set> --drivers <ckpt> <ckpt> --devices cuda:2 cuda:3 [--config <config.json>]
    run --checkpoints A.pt B.pt --states <set> --out generated/lido_bench_<date> --devices ... [--tiers A B D]
        [--translation run|learned|implicit_contact] [--rollout-steps 300] [--quick] [--repeat-first]
        [--solver auto|multigrid] [--publish-slug S]
    compare --out <dir>
    report --out <dir> [--publish-slug S]

`run` evaluates every checkpoint (tier A through `tier_states.run_tier_a` on the first device, tier B through
`tier_rollout.run_tier_b_parallel` with one process per device), writes `<out>/<label>/checkpoint.json` per
checkpoint, then runs `compare` and `report`. Tier D, the beam tool (`tools.run_beam_tool`, a thin wrapper of
`fem_accuracy.run_scenario`), runs only when `--tiers` names it and is reported, not ranked; the speed tool takes
no checkpoint, so the page lists its command instead (`tools.speed_tool_note`). `compare` rebuilds
`benchmark.json` from the per-checkpoint files (`stats.compare_checkpoints`); `report` rebuilds `index.html` from
`benchmark.json` (`site.build_page`). The manifest hash check (`states.verify_manifest`) and the drift guard
(`states.drift_guard`) run before any scoring and `run` refuses to score when either fails. With `--repeat-first`
the repeats `k >= 1` of the first checkpoint's tier A go to `<out>/<label>/repeat_<k>/`, so their per-state rows
survive. Results never go into an existing `generated/lido_*` run directory; the default output is a new dated
`generated/lido_bench_<date>`.
"""

from __future__ import annotations

import argparse
import datetime
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .schema import HEADLINE_PASS, PASSES, SIZE_CLASSES, BenchmarkResult, CheckpointResult

if TYPE_CHECKING:
    from ..config import TrainConfig

REPEAT_DIR = "repeat_{k}"
"""Sub-directory of a checkpoint's output for the repeats `k >= 1` of `--repeat-first`."""

TIERS = ("A", "B")
"""Ranked tiers of this version; the speed and beam tools are reused as they are and reported, not ranked."""
TOOL_TIERS = ("D",)
"""Reported tiers a run may add with `--tiers`: "D" the beam tool."""
TRANSLATIONS = ("run", "learned", "implicit_contact")
SOLVERS = ("auto", "multigrid")


def default_out() -> str:
    """`generated/lido_bench_<YYYYMMDD>`."""
    return f"generated/lido_bench_{datetime.date.today():%Y%m%d}"


def checkpoint_label(path: str | Path) -> str:
    """Short label of a checkpoint for tables and directory names: `<run dir>/<file stem>` with the `checkpoints`
    directory dropped, e.g. `lido_v8_20261006/epoch_0016`; just the stem when the path has no run directory."""
    p = Path(path)
    parts = [q for q in p.parent.parts if q != "checkpoints"]
    return f"{parts[-1]}/{p.stem}" if parts else p.stem


def build_parser() -> argparse.ArgumentParser:
    """The argument parser with the four subcommands."""
    p = argparse.ArgumentParser(prog="python -m experiments.lido.bench", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build-states", help="harvest the state set and solve its references")
    b.add_argument("--out", required=True, help="state set directory, e.g. generated/lido_bench_states_v1")
    b.add_argument("--drivers", nargs=2, required=True, metavar="CKPT", help="the two alternating driver checkpoints")
    b.add_argument("--devices", nargs="+", default=["cuda"], help="devices to split the scenes over")
    b.add_argument("--config", default=None, help="base TrainConfig JSON (default: the first driver's run config)")
    b.add_argument("--scenes", nargs="*", type=int, default=None, help="scene indices (default: all 32)")
    b.add_argument("--set-version", default=None, help="manifest set version (default: states.harvest's current one)")
    b.add_argument(
        "--two-start-fraction", type=float, default=None, help="override of the 25 %% second-start subsample"
    )
    b.add_argument(
        "--no-reference",
        action="store_true",
        help="harvest only, no exact answer: the force residual and the energy change score the states (2026-10-12)",
    )

    r = sub.add_parser("run", help="evaluate checkpoints on a state set, then compare and report")
    r.add_argument("--checkpoints", nargs="+", required=True, metavar="CKPT")
    r.add_argument("--states", required=True, help="state set directory (manifest.json)")
    r.add_argument("--out", default=None, help=f"output directory (default: {default_out()})")
    r.add_argument("--devices", nargs="+", default=["cuda"])
    r.add_argument("--tiers", nargs="+", choices=TIERS + TOOL_TIERS, default=list(TIERS))
    r.add_argument("--passes", nargs="+", choices=tuple(PASSES), default=list(PASSES))
    r.add_argument("--translation", choices=TRANSLATIONS, default="run", help="centroid update of the free bodies")
    r.add_argument("--rollout-steps", type=int, default=300)
    r.add_argument("--quick", action="store_true", help="tier A and the 8k rollouts only")
    r.add_argument("--repeat-first", action="store_true", help="run tier A three times for the first checkpoint (R)")
    r.add_argument("--solver", choices=SOLVERS, default="auto", help="fusion solver; multigrid removes the cuDSS noise")
    r.add_argument("--publish-slug", default=None)
    r.add_argument("--skip-drift-guard", action="store_true", help="debugging only: score without the re-check")

    c = sub.add_parser("compare", help="rebuild benchmark.json from the per-checkpoint files")
    c.add_argument("--out", required=True)
    c.add_argument("--states", default=None, help="state set directory (default: the one recorded in the run)")

    s = sub.add_parser("report", help="rebuild index.html from benchmark.json")
    s.add_argument("--out", required=True)
    s.add_argument("--publish-slug", default=None)
    return p


def load_checkpoint_results(out: Path) -> dict[str, CheckpointResult]:
    """Every `<out>/<label>/checkpoint.json` by label (a label may hold a slash, `run/epoch_0016`); the repeat
    directories (`REPEAT_DIR`) are left out."""
    results = {}
    for path in sorted(out.glob("*/checkpoint.json")) + sorted(out.glob("*/*/checkpoint.json")):
        if path.parent.name.startswith(REPEAT_DIR.format(k="")):
            continue
        result = CheckpointResult.load(path)
        results[result.checkpoint.label] = result
    return results


def cmd_build_states(args: argparse.Namespace) -> int:
    """`build-states`: harvest the state set with the two drivers and solve its references (`states.harvest`)."""
    from ..config import TrainConfig
    from .states import harvest

    cfg_path = args.config or str(Path(args.drivers[0]).resolve().parent.parent / "config.json")
    cfg = TrainConfig.load(cfg_path)
    manifest = harvest(
        cfg,
        list(args.drivers),
        args.out,
        devices=list(args.devices),
        scene_indices=args.scenes,
        two_start_fraction=args.two_start_fraction,
        references=not args.no_reference,
        **({"set_version": args.set_version} if args.set_version else {}),
    )
    print(f"built {len(manifest.states)} states under {args.out} (set hash {manifest.set_hash})", flush=True)
    return 0


def run_checkpoint(
    path: str,
    args: argparse.Namespace,
    out: Path,
    cfg: TrainConfig,
    set_hash: str | None = None,
    *,
    repeat: int = 0,
) -> CheckpointResult:
    """Tiers A and B (and D when asked) of one checkpoint on the devices of `args`; tier A on the first device, tier
    B with one process per device; writes `<out>/<label>/checkpoint.json` with the wall time per tier. A repeat
    `k >= 1` of `--repeat-first` writes under `<out>/<label>/repeat_<k>/` instead."""
    from .tier_rollout import run_tier_b_parallel
    from .tier_states import run_tier_a

    label = checkpoint_label(path)
    ckpt_out = out / label if repeat == 0 else out / label / REPEAT_DIR.format(k=int(repeat))
    ckpt_out.mkdir(parents=True, exist_ok=True)
    translation = None if args.translation == "run" else args.translation
    passes, rollout, info, beam = {}, None, None, None
    wall: dict[str, float] = {}
    if "A" in args.tiers:
        t0 = time.perf_counter()
        info, passes, _manifest = run_tier_a(
            path,
            args.states,
            args.devices[0],
            passes=tuple(args.passes),
            translation=translation,
            solver=args.solver,
            out=ckpt_out,
        )
        wall["A"] = time.perf_counter() - t0
    if "B" in args.tiers:
        t0 = time.perf_counter()
        classes = (SIZE_CLASSES[0],) if args.quick else SIZE_CLASSES
        rollout = run_tier_b_parallel(
            path,
            cfg,
            list(args.devices),
            size_classes=classes,
            steps=args.rollout_steps,
            translation=translation,
            solver=args.solver,
            quick=args.quick,
            out=ckpt_out,
        )
        wall["B"] = time.perf_counter() - t0
    if "D" in args.tiers:
        from .tools import run_beam_tool

        t0 = time.perf_counter()
        beam = run_beam_tool(path, args.devices[0], ckpt_out / "beam")
        wall["D"] = time.perf_counter() - t0
    if info is None:
        from .states import driver_info

        info = driver_info(path, label)
    result = CheckpointResult(
        checkpoint=info,
        passes=passes,
        rollout=rollout,
        beam=beam,
        set_hash=set_hash,
        wall_seconds=wall,
        raw_dir=str(ckpt_out),
    )
    result.save(ckpt_out / "checkpoint.json")
    return result


def run_flags(results: dict[str, CheckpointResult]) -> dict:
    """The module flags the tiers ran with, read from the tier results (`TierAPassResult.deterministic`,
    `TierBResult.deterministic`, `TierBResult.compile_mode`), not from the module globals the tiers restore after
    they finish. `DETERMINISTIC` is True only when every tier result says so."""
    from .. import rollout

    flags = []
    modes = []
    for result in results.values():
        flags += [p.deterministic for p in result.passes.values()]
        if result.rollout is not None:
            flags.append(result.rollout.deterministic)
            modes.append(result.rollout.compile_mode)
        if isinstance(result.beam, dict) and result.beam.get("deterministic") is not None:
            flags.append(bool(result.beam["deterministic"]))  # the beam tool records the flag it set
    return {
        "DETERMINISTIC": bool(flags) and all(flags),
        "COMPILE_MODE": modes[0] if modes else rollout.COMPILE_MODE,
    }


def cmd_run(args: argparse.Namespace) -> int:
    """`run`: the manifest hash check and the drift guard, then every checkpoint through `run_checkpoint` (tier A
    three times for the first one with `--repeat-first`, the repeats under `repeat_<k>/`), then `compare` and
    `report`. Returns 1 without scoring when a hash or the guard fails."""
    from ..config import TrainConfig
    from .states import drift_guard, load_manifest, verify_manifest

    t_start = time.perf_counter()
    out = Path(args.out or default_out())
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.states)
    bad = verify_manifest(args.states)
    if bad:
        print(f"manifest hash check failed on {len(bad)} files ({bad[:5]}...): refusing to score", flush=True)
        return 1
    reference_free = bool(getattr(manifest, "reference_free", False))
    if args.skip_drift_guard or reference_free:  # the guard re-checks references; a reference-free set has none
        guard = None
    else:
        guard = drift_guard(args.states, args.devices[0])
        guard.manifest_verified, guard.manifest_bad_files = True, []
    if guard is not None and not guard.passed:
        print(f"drift guard failed on states {guard.failed_states}: refusing to score", flush=True)
        return 1
    cfg = TrainConfig.from_dict(manifest.config)
    results, R_values = {}, []
    for i, path in enumerate(args.checkpoints):
        repeats = 3 if (args.repeat_first and i == 0 and "A" in args.tiers) else 1
        first = None
        for k in range(repeats):
            # the repeats measure R: tier A only, under repeat_<k>/; the first run's other tiers are kept
            repeat_args = args if k == 0 else argparse.Namespace(**{**vars(args), "tiers": ["A"]})
            result = run_checkpoint(path, repeat_args, out, cfg, set_hash=manifest.set_hash, repeat=k)
            if first is None:
                first = result
            if repeats > 1 and result.passes:
                from .stats import summarize_pass

                head = result.passes.get(HEADLINE_PASS) or result.passes[min(result.passes)]
                R_values.append(summarize_pass(head.states, head.pass_name).S)
        results[first.checkpoint.label] = first
    bench = _compare(results, manifest, R_values, args.states, args.devices[0])
    bench.flags = {
        "states": str(args.states),
        **run_flags(results),
        "solver": args.solver,
        "translation": args.translation,
        "tiers": list(args.tiers),
        "quick": bool(args.quick),
        "manifest_verified": True,
        "drift_guard_skipped": bool(args.skip_drift_guard),
        "reference_free": reference_free,
    }
    bench.drift_guard = guard  # None with --skip-drift-guard: the page warns through `drift_guard_skipped`
    bench.wall_seconds = time.perf_counter() - t_start
    bench.save(out / "benchmark.json")
    return _report(out, args.publish_slug)


def _compare(
    results: dict[str, CheckpointResult], manifest, R_values: list[float], set_dir: str, device: str
) -> BenchmarkResult:
    """`stats.compare_checkpoints` with the run config's `reset_penetration_r` (the eligibility threshold of design
    section 7) plus the provenance fields."""
    from ..config import TrainConfig
    from .schema import code_commit, device_name, file_sha256, torch_version, utc_now
    from .states import manifest_path
    from .stats import compare_checkpoints

    cfg = TrainConfig.from_dict(manifest.config)
    bench = compare_checkpoints(
        results, manifest, R_values=R_values, reset_penetration_r=float(cfg.reset_penetration_r)
    )
    bench.created_at = utc_now()
    bench.code_commit = code_commit()
    bench.device = device_name(device)
    bench.torch_version = torch_version()
    bench.manifest_sha256 = file_sha256(manifest_path(set_dir))
    bench.set_hash = manifest.set_hash
    return bench


def cmd_compare(args: argparse.Namespace) -> int:
    """`compare`: rebuild `benchmark.json` from the per-checkpoint files of `--out`, keeping the run's flags,
    drift guard and device when a previous `benchmark.json` exists."""
    from .states import load_manifest

    out = Path(args.out)
    results = load_checkpoint_results(out)
    previous = BenchmarkResult.load(out / "benchmark.json") if (out / "benchmark.json").is_file() else None
    set_dir = args.states or (previous.flags.get("states") if previous is not None else None)
    if set_dir is None:
        raise SystemExit("compare: --states is required when the run recorded no state set")
    manifest = load_manifest(set_dir)
    bench = _compare(results, manifest, list(previous.R_values) if previous is not None else [], set_dir, "cpu")
    if previous is not None:
        bench.flags, bench.drift_guard, bench.device = previous.flags, previous.drift_guard, previous.device
        bench.wall_seconds = previous.wall_seconds
    bench.flags = {**bench.flags, "states": str(set_dir)}
    bench.save(out / "benchmark.json")
    print(f"ranking: {bench.ranking}", flush=True)
    return 0


def _report(out: Path, slug: str | None) -> int:
    """Build `<out>/index.html` from `benchmark.json` (with the manifest's details when the set is readable) and
    publish it when `slug` is given."""
    from .site import build_page, publish
    from .states import load_manifest, manifest_path

    bench = BenchmarkResult.load(out / "benchmark.json")
    set_dir = bench.flags.get("states")
    manifest = None
    if set_dir and manifest_path(set_dir).is_file():
        try:
            manifest = load_manifest(set_dir)
        except (OSError, ValueError, KeyError) as e:
            print(f"report: manifest of {set_dir} not readable ({e}); page without the set's details", flush=True)
    page = build_page(bench, out, manifest=manifest)
    print(f"page: {page}", flush=True)
    if slug:
        publish(out, slug)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """`report`: rebuild `index.html` from `benchmark.json`."""
    return _report(Path(args.out), args.publish_slug)


COMMANDS = {
    "build-states": cmd_build_states,
    "run": cmd_run,
    "compare": cmd_compare,
    "report": cmd_report,
}


def main(argv: list[str] | None = None) -> int:
    """Parse `argv` (or `sys.argv`) and run the subcommand; returns its exit code."""
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


__all__ = [
    "COMMANDS",
    "REPEAT_DIR",
    "SOLVERS",
    "TIERS",
    "TOOL_TIERS",
    "TRANSLATIONS",
    "build_parser",
    "checkpoint_label",
    "default_out",
    "load_checkpoint_results",
    "main",
    "run_checkpoint",
    "run_flags",
]
