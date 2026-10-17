# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check raw evaluation identity and incomplete-run reporting without a GPU."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


class TestRestDevelopment(unittest.TestCase):
    """Keep candidate weights separate from the frozen primary checkpoint."""

    def module(self):
        """Require the raw runner before checking its public effects."""
        name = "experiments.lido.bench.rest_contact_development"
        self.assertIsNotNone(importlib.util.find_spec(name), "raw runner is absent")
        return __import__(name, fromlist=["main"])

    def test_candidate_hash_rejects_changed_bytes(self):
        """Reject candidate replacement even though baseline identity is separate."""
        module = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.pt"
            path.write_bytes(b"candidate checkpoint")
            expected = hashlib.sha256(b"candidate checkpoint").hexdigest()
            self.assertEqual(module._checkpoint_identity(path, expected)["sha256"], expected)
            path.write_bytes(b"replacement checkpoint")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                module._checkpoint_identity(path, expected)

    def test_metadata_can_change_but_inference_cannot(self):
        """Permit learning-rate metadata while rejecting a changed translation law."""
        module = self.module()
        baseline = SimpleNamespace(translation_mode="lognorm", learning_rate=1e-4)
        candidate = SimpleNamespace(translation_mode="lognorm", learning_rate=1e-6)
        module._require_compatible_config(baseline, candidate)
        candidate.translation_mode = "absolute"
        with self.assertRaisesRegex(ValueError, "translation_mode"):
            module._require_compatible_config(baseline, candidate)

    def test_unreviewed_config_field_is_not_training_metadata(self):
        """Reject an unknown candidate field instead of treating it as harmless metadata."""
        module = self.module()
        baseline = SimpleNamespace(translation_mode="lognorm")
        candidate = SimpleNamespace(translation_mode="lognorm", new_solver_setting=True)
        with self.assertRaisesRegex(ValueError, "new_solver_setting"):
            module._require_compatible_config(baseline, candidate)

    def test_invalid_baseline_cannot_be_replaced_by_candidate(self):
        """Fail the real CLI audit before loading a candidate when primary bytes are wrong."""
        module = self.module()
        root = Path(__file__).resolve().parents[3]
        storage = root / "generated/rest_contact_fix_20261016"
        storage.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=storage) as tmp:
            base = Path(tmp)
            candidate, invalid_primary = base / "candidate.pt", base / "primary.pt"
            candidate.write_bytes(b"candidate checkpoint")
            invalid_primary.write_bytes(b"wrong primary checkpoint")
            expected = hashlib.sha256(b"candidate checkpoint").hexdigest()
            output = base / "output"
            code = module.main(
                [
                    "--repo",
                    str(root),
                    "--baseline-checkpoint",
                    str(invalid_primary),
                    "--checkpoint",
                    str(candidate),
                    "--checkpoint-sha256",
                    expected,
                    "--variant",
                    "B0",
                    "--out",
                    str(output),
                    "--device",
                    "cpu",
                ]
            )
            result = json.loads((output / "summary.json").read_text())
            self.assertEqual(code, 1)
            self.assertIn("checkpoint_sha256_mismatch", result["input_verification_before"]["errors"])
            self.assertEqual(result["candidate_identity_after"]["sha256"], expected)
            self.assertEqual(len(result["scenes"]), 12)
            self.assertEqual(result["status"], "inputs_not_ready")

    def test_selection_cannot_escape_storage_or_repeat_scenes(self):
        """Reject duplicate scenes and an output path outside campaign storage."""
        module = self.module()
        repo = Path("/tmp/raw-rest-test")
        output = repo / "generated/rest_contact_fix_20261016/run"
        module._validate_selection(repo, output, ("G01", "O06"))
        for scenes in (("O06", "G01"), ("G01", "G01")):
            with self.assertRaises(ValueError):
                module._validate_selection(repo, output, scenes)
        with self.assertRaises(ValueError):
            module._validate_selection(repo, repo / "elsewhere", ("G01",))

    def worker_data(self, module):
        """Build four complete records with explicit raw pass decisions."""
        result = module._summary(module.SCENE_IDS, "B0", "quick")
        result.update(
            checkpoint_sha256="a" * 64,
            baseline_checkpoint_sha256="b" * 64,
            solver_source={"sha256": "c" * 64},
            scorer_source={"sha256": "d" * 64},
        )
        workers = []
        for index in range(4):
            worker = module._summary(module.SCENE_IDS[index::4], "B0", "quick")
            for key in ("checkpoint_sha256", "baseline_checkpoint_sha256", "solver_source", "scorer_source"):
                worker[key] = result[key]
            worker["execution_status"] = "complete"
            worker["integrity_errors"] = []
            for name in module.SCENE_IDS[index::4]:
                worker["scenes"][name].update(
                    complete=True,
                    execution_status="complete",
                    metrics_status="quick_pass",
                    completed_physical_steps=600,
                    completed_queries=4800,
                )
            workers.append(worker)
        outcomes = [{"returncode": 0, "timed_out": False, "started": True} for _ in range(4)]
        return result, workers, outcomes

    def test_complete_raw_pass_is_never_qualified(self):
        """Retain pending qualification when every raw scene passes."""
        module = self.module()
        result, workers, outcomes = self.worker_data(module)
        module._merge_workers(result, workers, outcomes)
        self.assertEqual(result["execution_status"], "complete")
        self.assertEqual(result["status"], "inputs_not_ready")
        self.assertFalse(result["benchmark_qualified"])
        self.assertEqual(len(result["scenes"]), 12)

    def test_missing_worker_and_stale_candidate_cannot_complete(self):
        """Keep missing and stale worker scenes visible instead of merging a pass."""
        module = self.module()
        result, workers, outcomes = self.worker_data(module)
        workers[0] = None
        outcomes[0].update(returncode=None, timed_out=True)
        workers[1]["checkpoint_sha256"] = "e" * 64
        module._merge_workers(result, workers, outcomes)
        self.assertEqual(result["execution_status"], "incomplete")
        self.assertEqual(result["scenes"]["G01"]["execution_status"], "timeout")
        self.assertEqual(result["scenes"]["G02"]["execution_status"], "invalidated")
        self.assertTrue(result["scenes"]["G03"]["complete"])
        self.assertEqual(len(result["scenes"]), 12)

    def test_timeout_after_initial_summary_stays_visible(self):
        """Mark an unfinished row as timeout when its worker wrote a header before death."""
        module = self.module()
        result, workers, outcomes = self.worker_data(module)
        workers[0]["scenes"]["G01"].update(
            complete=False, execution_status="pending", completed_physical_steps=0, completed_queries=0
        )
        outcomes[0].update(returncode=None, timed_out=True)
        module._merge_workers(result, workers, outcomes)
        self.assertEqual(result["scenes"]["G01"]["execution_status"], "timeout")
        self.assertFalse(result["scenes"]["G01"]["complete"])
        self.assertEqual(result["execution_status"], "incomplete")
        self.assertIsNone(result["aggregate_runtime"]["seconds_per_physical_step"])


if __name__ == "__main__":
    unittest.main()
