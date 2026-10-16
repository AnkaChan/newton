# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the runner on small independent traces, with no frozen rollout."""

import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.lido.bench.rest_contact_run import (
    RunBudget,
    _finalize,
    require_reference,
    run_committed_trace,
    variant_options,
)
from experiments.lido.tests.test_free_body import free_batch


class _Sampler:
    def __init__(self, batch):
        self.scorer = SimpleNamespace(required_steps=2)
        self.samples = []
        self.batch = batch

    def sample_committed(self, batch, index, **kwargs):
        self.samples.append((index, batch.x.clone(), batch.X.clone(), kwargs))

    def summarize(self):
        return {"complete": len(self.samples) == 2, "status": "inputs_not_ready"}


class _Step:
    def __init__(self):
        self.queries = 0
        self.advances = 0
        self.last_diagnostics = {}

    def prepare(self, batch, active, gens):
        pass

    def query(self, batch):
        self.queries += 1
        return SimpleNamespace(E_after=torch.zeros(batch.O))

    def commit(self, batch, out):
        batch.x[:, 0] += 0.01

    def advance(self, batch, active, gens, *, prescribed, prescribed_velocity):
        self.advances += 1
        batch.V.copy_(batch.x - batch.X)
        batch.X.copy_(batch.x)


class TestRestRunner(unittest.TestCase):
    """Check sampling, error records, and the one shared allocation clock."""

    def setUp(self):
        _, self.batch = free_batch(kappa=0, plane_d=-100)
        self.addCleanup(self.batch.release)
        self.sampler = _Sampler(self.batch)
        self.step = _Step()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.output = Path(self.tmp.name) / "run"

    def run_trace(self, budget=None):
        return run_committed_trace(
            self.step,
            self.batch,
            self.sampler,
            budget=budget or RunBudget(time.monotonic(), 1200),
            output_dir=self.output,
        )

    def test_samples_eighth_commit_before_advance(self):
        start = self.batch.X.clone()
        result = self.run_trace()
        self.assertEqual(self.step.queries, 16)
        self.assertEqual(self.step.advances, 1)
        self.assertEqual(result["completed_physical_steps"], 2)
        self.assertEqual(self.sampler.samples[0][3]["query_count"], 8)
        torch.testing.assert_close(self.sampler.samples[0][2], start)
        torch.testing.assert_close(self.sampler.samples[0][1][:, 0], start[:, 0] + 0.08)
        trace = np.load(self.output / "positions_m.npy")
        self.assertEqual(trace.dtype, np.float64)
        self.assertEqual(len(trace), 3)

    def test_rejected_nonfinite_attempt_stays_fatal(self):
        original = self.step.query

        def bad_query(batch):
            result = original(batch)
            if self.step.queries == 1:
                result.E_after.fill_(float("nan"))
            return result

        self.step.query = bad_query
        self.run_trace()
        faults = self.sampler.samples[0][3]["fatal_query_reasons"]
        self.assertIn("rejected_nonfinite_query", faults)

    def test_transient_committed_inversion_stays_fatal(self):
        original = self.step.commit

        def invert_then_repair(batch, out):
            original(batch, out)
            if self.step.queries in (1, 2):
                batch.x[:, 1] *= -1

        self.step.commit = invert_then_repair
        self.run_trace()
        faults = self.sampler.samples[0][3]["fatal_query_reasons"]
        self.assertIn("committed_query_inversion", faults)

    def test_search_failure_cannot_become_rest(self):
        self.step.last_diagnostics = {
            "proposal_check": {"accepted": False, "failure_reason": "proposal_search_nonconverged", "trials": []}
        }
        self.run_trace()
        self.assertIn("proposal_search_nonconverged", self.sampler.samples[0][3]["fatal_query_reasons"])

    def test_nonfinite_velocity_with_finite_positions_stays_fatal(self):
        original = self.step.commit

        def corrupt_then_repair_velocity(batch, out):
            original(batch, out)
            if self.step.queries == 1:
                batch.V[0, 0] = float("nan")
            elif self.step.queries == 2:
                batch.V.zero_()

        self.step.commit = corrupt_then_repair_velocity
        self.run_trace()
        self.assertTrue(bool(torch.isfinite(self.batch.x).all()))
        self.assertIn("committed_query_nonfinite_velocity", self.sampler.samples[0][3]["fatal_query_reasons"])

    def test_expired_budget_runs_no_query(self):
        result = self.run_trace(RunBudget(time.monotonic() - 1201, 1200))
        self.assertEqual(self.step.queries, 0)
        self.assertFalse(result["complete"])
        self.assertIn("deadline", result["unfinished_reason"])

    def test_options_keep_architecture_and_are_independent(self):
        expected = {"B0": (False, False), "C0": (True, False), "S0": (False, True), "CS": (True, True)}
        for name, flags in expected.items():
            options = variant_options(name)
            self.assertEqual(tuple(options.values()), flags)
            self.assertNotIn("translation_mode", options)
        with self.assertRaises(ValueError):
            variant_options("train")

    def test_final_output_overrun_cannot_pass(self):
        clock = [100.0]
        result = {"complete": True, "status": "quick_pass", "unfinished_reason": None}

        def slow_output(*args):
            clock[0] += 1201

        with (
            patch("experiments.lido.bench.rest_contact_run.time.monotonic", side_effect=lambda: clock[0]),
            patch("experiments.lido.bench.rest_contact_run._write_json", side_effect=slow_output),
        ):
            _finalize(self.output, result, RunBudget(100, 1200))
        self.assertFalse(result["complete"])
        self.assertTrue(result["budget_exceeded"])
        self.assertEqual(result["status"], "inputs_not_ready")

    def test_missing_reference_rejects_before_network_work(self):
        with self.assertRaisesRegex(ValueError, "inputs_not_ready"):
            require_reference({}, scene_id="G01", scorer_sha256="missing")

    def test_fault_before_timeout_stays_in_summary(self):
        original = self.step.commit

        def invert(batch, out):
            original(batch, out)
            batch.x[:, 1] *= -1

        def deadline(*args):
            if self.step.queries:
                raise TimeoutError("development deadline")

        self.step.commit = invert
        with patch.object(RunBudget, "check", side_effect=deadline):
            result = self.run_trace()
        self.assertEqual(result["completed_queries"], 1)
        self.assertEqual(result["completed_physical_steps"], 0)
        self.assertIn("committed_query_inversion", [event["reason"] for event in result["query_faults"]])

    def test_eighth_commit_is_recorded_when_it_crosses_deadline(self):
        def deadline(*args):
            if self.step.queries >= 8:
                raise TimeoutError("development deadline")

        with patch.object(RunBudget, "check", side_effect=deadline):
            result = self.run_trace()
        self.assertEqual(result["completed_queries"], 8)
        self.assertEqual(result["completed_physical_steps"], 1)
        self.assertEqual(result["trace"]["committed_states"], 2)
        self.assertFalse(result["complete"])


if __name__ == "__main__":
    unittest.main()
