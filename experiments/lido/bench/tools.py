# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The reused tools of design section 5, reported and not ranked: the beam harness (tier D) and the speed tool.

`run_beam_tool` is a thin wrapper of `fem_accuracy.run_scenario`: the four scenarios with `K` in `BEAM_ITERATIONS`,
the module flags set as `fem_accuracy.main` sets them for `--deterministic` (`physics.DETERMINISTIC = True`,
`rollout.COMPILE_MODE = "default"`, `RUN_RECORD`, `CONTACT_CONDITIONING`) and restored afterwards. Its result is
the `beam` dict of `schema.CheckpointResult`: `runs` with the scenario, `K`, the failure text and the timing, plus
the flags. Any error ends the tool with a `skipped` reason instead of a failed run.

The speed tool (`bench_query`) builds a fresh random network on the canonical beam and takes no checkpoint, so a
wrapper would not measure the evaluated checkpoint; `speed_tool_note` gives the command the page lists.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path

import torch

BEAM_ITERATIONS = (4, 8, 16)
"""`K` per substep of the beam tool (design section 5)."""
BEAM_RUN_KEYS = (
    "failure",
    "iterations_per_substep",
    "step_ms_median",
    "per_query_ms_median",
    "residual_before_n_median",
    "total_seconds",
    "capture",
    "compile",
)
SPEED_COMMAND = "python -m experiments.lido.bench_query --plane"


def speed_tool_note() -> str:
    """Why this version lists the speed tool's command instead of running it."""
    return (
        f"The speed tool `{SPEED_COMMAND}` times a fresh random network on the canonical beam and takes no "
        "checkpoint; run it separately and quote its numbers."
    )


def _run_record(metrics: dict, scenario: str, K: int) -> dict:
    timing = metrics.get("timing") or {}
    record = {"scenario": scenario, "iterations": int(K)}
    for key in BEAM_RUN_KEYS:
        if key in metrics:
            record[key] = metrics[key]
        elif key in timing:
            record[key] = timing[key]
    residual = metrics.get("residual_after_n")
    if isinstance(residual, dict):
        record["residual_after_n_median"] = residual.get("median")
    return record


def run_beam_tool(
    checkpoint: str | Path,
    device,
    out: str | Path,
    *,
    iterations: tuple[int, ...] = BEAM_ITERATIONS,
    scenarios: tuple[str, ...] | None = None,
    compile_net: bool = False,
    frames: int | None = None,
) -> dict:
    """Tier D: `fem_accuracy.run_scenario` for every scenario and `K`, flags set and restored as `fem_accuracy.main`
    does; writes the harness's files under `out`. Returns the `beam` dict (`runs`, `step_cap`, `deterministic`,
    `compile_mode`, `seconds`), or `{"skipped": reason}` when the tool cannot run. `frames` shortens every
    scenario (smoke tests)."""
    from .. import fem_accuracy as fa
    from .. import physics, rollout

    device = torch.device(device)
    out = Path(out)
    names = tuple(scenarios) if scenarios is not None else tuple(fa.SCENARIOS)
    t0 = time.perf_counter()
    old = (
        physics.DETERMINISTIC,
        rollout.COMPILE_MODE,
        dict(fa.RUN_RECORD),
        dict(fa.CONTACT_CONDITIONING),
    )
    runs: list[dict] = []
    try:
        physics.DETERMINISTIC = True
        rollout.COMPILE_MODE = "default"
        net, cfg = rollout.load_network(str(checkpoint), device=device)
        ck = rollout.load_checkpoint(str(checkpoint))
        fa.CONTACT_CONDITIONING.update(kappa=0.0, beta=0.0, mu_f=0.0)
        fa.RUN_RECORD.update(
            checkpoint=str(checkpoint),
            checkpoint_epoch=ck.get("epoch"),
            checkpoint_sha256=None,
            solver="lido",
            step_cap=float(net.step_cap),
            deterministic=True,
            compile_mode=rollout.COMPILE_MODE if compile_net else None,
        )
        del ck
        for K in iterations:
            for name in names:
                sc = fa.SCENARIOS[name]
                if frames:
                    sc = fa.Scenario(
                        sc.name,
                        sc.gravity,
                        int(frames),
                        min(sc.ramp_frames, int(frames)) if sc.ramp_frames else 0,
                        sc.hold_frames,
                        sc.motion,
                        sc.amplitude,
                    )
                metrics = fa.run_scenario(
                    sc, net, cfg, int(K), device, out / f"lido_K{K}" / name, device.type == "cuda", compile_net
                )
                runs.append(_run_record(metrics, name, int(K)))
        return {
            "runs": runs,
            "step_cap": float(net.step_cap),
            "deterministic": True,
            "compile_mode": rollout.COMPILE_MODE if compile_net else None,
            "iterations": [int(k) for k in iterations],
            "scenarios": list(names),
            "seconds": time.perf_counter() - t0,
        }
    except Exception as e:
        print(f"beam tool skipped: {e!r}", flush=True)
        traceback.print_exc()
        return {"skipped": f"{type(e).__name__}: {e}", "runs": runs, "seconds": time.perf_counter() - t0}
    finally:
        physics.DETERMINISTIC, rollout.COMPILE_MODE = old[0], old[1]
        fa.RUN_RECORD.clear()
        fa.RUN_RECORD.update(old[2])
        fa.CONTACT_CONDITIONING.clear()
        fa.CONTACT_CONDITIONING.update(old[3])


__all__ = ["BEAM_ITERATIONS", "BEAM_RUN_KEYS", "SPEED_COMMAND", "run_beam_tool", "speed_tool_note"]
