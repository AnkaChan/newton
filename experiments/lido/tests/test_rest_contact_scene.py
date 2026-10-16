# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check frozen-cohort binding when the separately stored audit bundle exists."""

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments.lido.bench.rest_contact_fall import RestGroundPlane
from experiments.lido.bench.rest_contact_metrics import RestBody, RestFramePolicy, RestInterface, RestMode, RestScorer
from experiments.lido.bench.rest_contact_observations import NioRestObserver
from experiments.lido.bench.rest_contact_scene import FrozenNioSceneScorer, approved_policy
from experiments.lido.bench.rest_contact_support import RestSupportPolicy
from experiments.lido.tests.test_free_body import free_batch

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / "generated/rest_contact_benchmark_v1_freeze_20261016"
DOCS = ROOT / "experiments/lido/docs"


class TestCommittedSampler(unittest.TestCase):
    """Exercise the sampler on an independent development body, without a frozen asset."""

    def setUp(self):
        """Install a tiny fixture after the separately tested frozen-input boundary."""
        _, self.batch = free_batch(kappa=50, plane_d=0, y0=0.4)
        self.addCleanup(self.batch.release)
        bound = FrozenNioSceneScorer.__new__(FrozenNioSceneScorer)
        bound.scene_id = "development_only"
        bound.observer = NioRestObserver(self.batch)
        bound.interfaces = [RestInterface("ground", "0", None, ())]
        bound._frame_policy = RestFramePolicy("development_only", 1e-18, 1e-10)
        bound.support_policy = RestSupportPolicy("development_only", 1e-9, 1e-18, 1e-10, 1e-14, 1e-8)
        bound._free_masses = {"0": bound.observer.masses_kg["0"]}
        bound._ground_planes = {"ground": RestGroundPlane((0, 1, 0), 0)}
        bound._reference_patches = {}
        bound._rejected = self.batch.rejected.clone()
        bound._diagnostics, bound._fall_events, bound._fall_unresolved = {}, {}, {}
        bound._attempt_records = []
        initial = bound.observer.observe(self.batch).positions_m
        bound.scorer = RestScorer(
            [RestBody("0", bound._free_masses["0"])],
            bound.interfaces,
            initial,
            frame_policy=bound._frame_policy,
            mode=RestMode.QUICK,
        )
        self.bound = bound

    def test_repaired_trial_remains_diagnostic(self):
        """Keep a repaired finite inverted trial without inventing an invalid-run gate."""
        self.bound.sample_committed(
            self.batch,
            1,
            query_count=8,
            fatal_query_reasons=(),
            attempted_invalid_records=({"reason": "inverted_trial", "scale": 1, "physical_step": 999},),
        )
        result = self.bound.summarize()
        self.assertFalse(result["invalid_events"])
        self.assertEqual(result["attempted_invalid_records"][0]["physical_step"], 1)

    def test_rejected_query_remains_fatal(self):
        """Preserve nonfinite rejection even when the retained state is finite."""
        self.batch.rejected += 1
        self.bound.sample_committed(self.batch, 1, query_count=8, fatal_query_reasons=(), attempted_invalid_records=())
        reasons = [item["reason"] for item in self.bound.summarize()["invalid_events"]]
        self.assertIn("rejected_nonfinite_query", reasons)

    def test_confirmed_fall_is_fatal_before_scoring_window(self):
        """Record an early confirmed fall even during the first unscored second."""
        self.batch.x[:, 1] -= 10
        self.bound.sample_committed(self.batch, 1, query_count=8, fatal_query_reasons=(), attempted_invalid_records=())
        result = self.bound.summarize()
        self.assertEqual(result["confirmed_falls"], [{"body": "0", "first_step": 1}])
        self.assertEqual(result["metrics_status"], "quick_fail")


@unittest.skipUnless((BUNDLE / "MANIFEST.json").is_file(), "frozen input asset is stored separately from code")
class TestFrozenSceneBinding(unittest.TestCase):
    """Use initial states only; never run or score a frozen trajectory."""

    @classmethod
    def setUpClass(cls):
        """Load the frozen scene wrapper without regenerating JSON inputs."""
        spec = importlib.util.spec_from_file_location("rest_binding_test_factory", BUNDLE / "scenes/scene_factory.py")
        cls.factory = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.factory)

    def make(self, scene_id="O05"):
        """Build the unchanged CPU start and register resource cleanup."""
        _, batch, _ = self.factory.build_preview_batch(
            BUNDLE / "scenes" / f"{scene_id}.json", SimpleNamespace(context_window="ring1", physical_floor=True), "cpu"
        )
        self.addCleanup(batch.release)
        return batch

    def bind(self, batch, scene_id="O05"):
        """Bind exactly one frozen scene and its reviewed patches."""
        return FrozenNioSceneScorer(batch, bundle=BUNDLE, docs=DOCS, scene_id=scene_id, mode=RestMode.QUICK)

    def test_bridge_has_two_relative_traces(self):
        """Keep both bridge supports and all three free bodies in the cohort."""
        summary = self.bind(self.make()).summarize()
        self.assertEqual(summary["body_ids"], ["0", "1", "2"])
        self.assertEqual(summary["relative_interface_ids"], ["2/0", "2/1"])
        self.assertEqual(summary["interface_count"], 4)
        self.assertEqual(summary["status"], "inputs_not_ready")

    def test_changed_initial_position_is_rejected(self):
        """Reject a position edit before any scoring or solver work."""
        batch = self.make()
        batch.X[0, 0] += 0.001
        with self.assertRaisesRegex(ValueError, "initial state differs"):
            self.bind(batch)

    def test_changed_patch_cannot_reuse_approval(self):
        """Reject changed patch bytes under the existing approval record."""
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp)
            for name in (
                "rest_contact_scorer_approval_v1.json",
                "rest_contact_scorer_proposal_v1.md",
                "rest_contact_support_patches_proposed_v1.json",
            ):
                shutil.copy2(DOCS / name, docs / name)
            patch = docs / "rest_contact_support_patches_proposed_v1.json"
            patch.write_text(patch.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "patches differ"):
                approved_policy(docs)

    def test_changed_si_mass_is_rejected(self):
        """Reject source SI mass changes even when material tensors stay fixed."""
        batch = self.make()
        batch.material.si[0] = {**batch.material.si[0], "rho": 2000.0}
        with self.assertRaisesRegex(ValueError, "material_si"):
            self.bind(batch)

    def test_changed_contact_flag_is_rejected(self):
        """Reject disabled body contact before the benchmark can run."""
        batch = self.make()
        batch.body_contact = False
        with self.assertRaisesRegex(ValueError, "body_contact"):
            self.bind(batch)


if __name__ == "__main__":
    unittest.main()
