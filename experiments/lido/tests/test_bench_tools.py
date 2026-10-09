# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""`bench.tools`: the beam tool wrapper sets the module flags as `fem_accuracy.main` does and restores them, also
when the harness raises; `_run_record` picks the recorded keys; the speed tool note names the command."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from experiments.lido import fem_accuracy as fa
from experiments.lido import physics, rollout
from experiments.lido.bench import tools
from experiments.lido.config import TrainConfig


class _Net:
    """A stand-in network: the wrapper reads `step_cap` only."""

    step_cap = torch.tensor(0.05, dtype=torch.float64)


def _flags() -> dict:
    return {
        "deterministic": physics.DETERMINISTIC,
        "compile_mode": rollout.COMPILE_MODE,
        "run_record": dict(fa.RUN_RECORD),
        "conditioning": dict(fa.CONTACT_CONDITIONING),
    }


class TestBeamTool(unittest.TestCase):
    def setUp(self):
        self.before = _flags()
        self.tmp = Path(tempfile.mkdtemp(prefix="bench_tools_"))
        self.seen: list[dict] = []
        self.cfg = TrainConfig()

    def tearDown(self):
        self.assertEqual(_flags(), self.before)  # every test leaves the module flags as it found them

    def _fake_scenario(self, scenario, net, cfg, iterations, device, out, capture, compile_net):
        self.seen.append({**_flags(), "scenario": scenario.name, "K": iterations, "frames": scenario.frame_count})
        return {
            "iterations_per_substep": iterations,
            "failure": None if iterations != 16 else "non-finite energy",
            "timing": {"step_ms_median": 25.0, "per_query_ms_median": 25.0 / iterations, "total_seconds": 3.0},
            "residual_before_n_median": 1.5,
            "residual_after_n": {"median": 0.5, "max": 1.0},
            "unrelated": 1,
        }

    def test_flags_set_during_and_restored_after(self):
        """Set `physics.DETERMINISTIC`, `rollout.COMPILE_MODE`, `RUN_RECORD` and `CONTACT_CONDITIONING` around
        every `run_scenario` call and restore them; the result holds one run per scenario and K."""
        with (
            mock.patch.object(fa, "run_scenario", self._fake_scenario),
            mock.patch.object(rollout, "load_network", lambda path, device: (_Net(), self.cfg)),
            mock.patch.object(rollout, "load_checkpoint", lambda path: {"epoch": 3}),
        ):
            beam = tools.run_beam_tool("ckpt.pt", "cpu", self.tmp, iterations=(4, 16), frames=5)
        self.assertEqual(len(self.seen), 2 * len(fa.SCENARIOS))
        for call in self.seen:
            self.assertTrue(call["deterministic"])
            self.assertEqual(call["compile_mode"], "default")
            self.assertEqual(call["run_record"]["checkpoint"], "ckpt.pt")
            self.assertEqual(call["run_record"]["checkpoint_epoch"], 3)
            self.assertEqual(call["run_record"]["step_cap"], 0.05)
            self.assertTrue(call["run_record"]["deterministic"])
            self.assertEqual(
                call["conditioning"], {**self.before["conditioning"], "kappa": 0.0, "beta": 0.0, "mu_f": 0.0}
            )
            self.assertEqual(call["frames"], 5)
        self.assertNotIn("skipped", beam)
        self.assertEqual(beam["iterations"], [4, 16])
        self.assertEqual(beam["scenarios"], list(fa.SCENARIOS))
        self.assertEqual(beam["step_cap"], 0.05)
        self.assertTrue(beam["deterministic"])
        self.assertIsNone(beam["compile_mode"])
        self.assertEqual(len(beam["runs"]), len(self.seen))
        run = beam["runs"][0]
        self.assertEqual((run["scenario"], run["iterations"]), (next(iter(fa.SCENARIOS)), 4))
        self.assertEqual(run["step_ms_median"], 25.0)  # from the timing dict
        self.assertEqual(run["per_query_ms_median"], 25.0 / 4)
        self.assertEqual(run["residual_after_n_median"], 0.5)
        self.assertIsNone(run["failure"])
        self.assertNotIn("unrelated", run)
        self.assertTrue(all(r["failure"] for r in beam["runs"] if r["iterations"] == 16))

    def test_exception_gives_skipped_and_restores(self):
        """A raising harness ends the tool with a `skipped` reason, the runs so far, and restored flags."""
        calls = []

        def raising(scenario, net, cfg, iterations, device, out, capture, compile_net):
            calls.append(_flags()["deterministic"])
            if len(calls) == 2:
                raise RuntimeError("boom")
            return {"failure": None, "timing": {}}

        with (
            mock.patch.object(fa, "run_scenario", raising),
            mock.patch.object(rollout, "load_network", lambda path, device: (_Net(), self.cfg)),
            mock.patch.object(rollout, "load_checkpoint", lambda path: {"epoch": None}),
            mock.patch("traceback.print_exc", lambda: None),
        ):
            beam = tools.run_beam_tool("ckpt.pt", "cpu", self.tmp, iterations=(8,))
        self.assertEqual(beam["skipped"], "RuntimeError: boom")
        self.assertEqual(len(beam["runs"]), 1)
        self.assertEqual(calls, [True, True])
        self.assertGreaterEqual(beam["seconds"], 0.0)

    def test_run_record_and_note(self):
        """Pick the `BEAM_RUN_KEYS` from the metrics and the timing; the speed note names the command."""
        record = tools._run_record({"failure": "x", "timing": {"capture": True}, "compile": False}, "sag", 8)
        self.assertEqual(
            record, {"scenario": "sag", "iterations": 8, "failure": "x", "capture": True, "compile": False}
        )
        self.assertIn(tools.SPEED_COMMAND, tools.speed_tool_note())
        self.assertEqual(tools.BEAM_ITERATIONS, (4, 8, 16))


if __name__ == "__main__":
    unittest.main()
