# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reject incomplete or changed reference evidence with synthetic records."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import warp as wp

from experiments.lido.bench.rest_contact_certificate import assemble_reference_certificate, validate_scene_reference
from experiments.lido.bench.rest_contact_inputs import MANIFEST_SHA256, SCENE_IDS, source_identity
from experiments.lido.bench.rest_contact_reference_run import _certificate, _compare_repeated_run
from experiments.lido.bench.rest_contact_scene import APPROVED_PATCH_SHA256
from experiments.lido.bench.schema import file_sha256


class TestReferenceCertificate(unittest.TestCase):
    """Use invented evidence in a temporary tree, never a frozen rollout."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        (self.repo / "runtime.py").write_text("# Synthetic test identity.\n")
        self.source = source_identity(self.repo, ["runtime.py"])
        source_patch = patch(
            "experiments.lido.bench.rest_contact_certificate._reference_sources",
            side_effect=lambda repo: {
                name: source_identity(repo, ["runtime.py"]) for name in ("source", "solver_source", "scorer_source")
            },
        )
        source_patch.start()
        self.addCleanup(source_patch.stop)
        self.expected = {"id": "G02", "free_body_ids": ["0"], "expected_supports": [{"body": "0", "support": "ground"}]}
        self.output = self.repo / "generated/reference/G02"
        self.output.mkdir(parents=True)
        self.path = self.output / "reference.json"
        source_scene = self.repo / "generated/rest_contact_benchmark_v1_freeze_20261016/scenes/G02.json"
        source_scene.parent.mkdir(parents=True)
        source_scene.write_text('{"purpose":"synthetic certificate test"}\n')
        mapping = {"purpose": "synthetic-test-only; no real mapping approval"}
        (self.repo / "mapping.json").write_text(json.dumps({"mapping_by_scene": {"G01": mapping, "G02": mapping}}))
        (self.repo / "review.json").write_text(
            json.dumps(
                {
                    "review_record": "synthetic-test-only; not an approval for frozen use",
                    "repeat_prefix_steps": 600,
                    "material_budget_fraction": 0.1,
                    "initial_clearance_tolerance_m": 1e-6,
                    "force_tolerance_n": 1e-6,
                    "torque_tolerance_nm": 1e-8,
                    "optimizer_feasibility_tolerance": 1e-9,
                }
            )
        )
        identity = {
            "input": {
                "manifest_sha256": MANIFEST_SHA256,
                "scene_sha256": file_sha256(source_scene),
                "approved_patch_sha256": APPROVED_PATCH_SHA256,
            },
            "source": self.source,
            "solver_source": self.source,
            "scorer_source": self.source,
            "scorer_policy_source": self.source,
            "mapping_record": {"path": "mapping.json", "sha256": file_sha256(self.repo / "mapping.json")},
            "qualification_record": {"path": "review.json", "sha256": file_sha256(self.repo / "review.json")},
            "mapping_sha256": hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest(),
            "warp": {
                "version": wp.__version__,
                "closest_point_header_sha256": file_sha256(Path(wp.__file__).parent / "native/intersect.h"),
            },
        }
        window = {
            "complete": True,
            "passed": True,
            "travel_m": {"world:0": 0.0},
            "support_loss_s": {"0/ground": 0.0},
        }
        runs = []
        files = {
            "inputs.json",
            "source_positions_m.npy",
            "source_velocities_m_s.npy",
            "source_contact_geometry.npz",
            "source_hex_masses_kg.npz",
        }
        for iterations, rate in ((50, 300), (100, 300), (200, 300), (200, 600)):
            directory = f"iterations_{iterations}_hz_{rate}"
            trace = {
                "committed_states": 12 * rate + 1,
                "allocated_states": 12 * rate + 1,
                "positions": "positions.npy",
                "velocities": "velocities.npy",
                "contacts": "contacts.jsonl.gz",
            }
            files.update(f"{directory}/{trace[key]}" for key in ("positions", "velocities", "contacts"))
            files.add(f"{directory}/summary.json")
            runs.append(
                {
                    "scene_id": "G02",
                    "input_identity": copy.deepcopy(identity["input"]),
                    "status": "measured",
                    "complete": True,
                    "initial_invalid_reasons": [],
                    "iterations": iterations,
                    "sample_rate_hz": rate,
                    "dt_s": 1 / rate,
                    "unfinished_reason": None,
                    "trace": trace,
                    "metrics": {
                        "complete": True,
                        "completed_steps": 12 * rate,
                        "required_steps": 12 * rate,
                        "sample_rate_hz": rate,
                        "protocol_kind": "reference",
                        "mode": "full",
                        "invalid_events": [],
                        "unresolved_events": [],
                        "body_ids": ["0"],
                        "interface_ids": ["0/ground"],
                        "relative_interface_ids": [],
                        "windows": {"settling_gate": copy.deepcopy(window), "rest": copy.deepcopy(window)},
                    },
                }
            )
        evidence = []
        for name in sorted(files):
            path = self.output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic test evidence")
            evidence.append({"path": name, "bytes": path.stat().st_size, "sha256": file_sha256(path)})
        self.result = {
            "scene_id": "G02",
            "status": "qualified",
            "complete": True,
            "unfinished_reason": None,
            "reference_identity": identity,
            "physical_feasibility": {"status": "feasible"},
            "qualification": {
                "physical_feasibility": "qualified",
                "numerical_convergence": "qualified",
                "mapping": "qualified",
                "repeat_check": {"status": "not_required_for_this_scene"},
            },
            "runs": runs,
            "certificate": _certificate(runs, mapping_reviewed=True),
            "evidence_files": evidence,
        }
        self.write_inputs()
        self.write_summaries()
        self.save()

    def write_evidence(self, name, value):
        """Write synthetic JSON and update only that evidence digest."""
        path = self.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        entry = {"path": name, "bytes": path.stat().st_size, "sha256": file_sha256(path)}
        evidence = self.result["evidence_files"]
        index = next((i for i, old in enumerate(evidence) if old["path"] == name), None)
        if index is None:
            evidence.append(entry)
        else:
            evidence[index] = entry

    def write_inputs(self):
        """Use the real identity schema with explicitly invented test values."""
        identity = self.result["reference_identity"]
        self.write_evidence(
            "inputs.json",
            {
                "scene": self.result["scene_id"],
                "inputs": identity["input"],
                **{
                    name: identity[name]
                    for name in (
                        "source",
                        "solver_source",
                        "scorer_source",
                        "scorer_policy_source",
                        "warp",
                        "mapping_sha256",
                    )
                },
                "mapping_record_sha256": identity["mapping_record"]["sha256"],
                "qualification_record_sha256": identity["qualification_record"]["sha256"],
                "physical_feasibility": self.result["physical_feasibility"],
                "mapping": json.loads((self.repo / "mapping.json").read_text())["mapping_by_scene"][
                    self.result["scene_id"]
                ],
                "qualification_policy": json.loads((self.repo / "review.json").read_text()),
            },
        )

    def write_summaries(self):
        """Bind each embedded run to its own saved summary."""
        for run in self.result["runs"]:
            self.write_evidence(f"iterations_{run['iterations']}_hz_{run['sample_rate_hz']}/summary.json", run)

    def make_g01_repeat(self):
        """Build one complete invented repeat at the selected solver setting."""
        self.expected["id"] = self.result["scene_id"] = "G01"
        scenes = self.repo / "generated/rest_contact_benchmark_v1_freeze_20261016/scenes"
        (scenes / "G01.json").write_bytes((scenes / "G02.json").read_bytes())
        for run in self.result["runs"]:
            run["scene_id"] = "G01"
        selected = self.result["certificate"]["selected_iterations"]
        baseline = next(
            run for run in self.result["runs"] if run["iterations"] == selected and run["sample_rate_hz"] == 300
        )
        repeated = copy.deepcopy(baseline)
        repeated["trace"].update(committed_states=601, allocated_states=601)
        repeated["metrics"].update(completed_steps=600, required_steps=600, mode="quick", status="quick_pass")
        del repeated["metrics"]["windows"]["rest"]
        self.result["repeat_check"] = {
            **_compare_repeated_run(baseline, repeated, material_budget_fraction=0.1),
            "trace": repeated,
        }
        self.result["qualification"]["repeat_check"] = {
            "status": "passed",
            "prefix_steps": 600,
            "material_budget_fraction": 0.1,
        }
        for key in ("positions", "velocities", "contacts"):
            self.write_evidence(f"repeat_prefix/{repeated['trace'][key]}", {"purpose": "synthetic-test-only"})
        self.write_evidence("repeat_prefix/summary.json", repeated)
        self.write_inputs()
        self.write_summaries()
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.result))

    def validate(self):
        return validate_scene_reference(self.repo, self.path, self.expected, self.source)

    def test_complete_synthetic_record_validates(self):
        self.assertEqual(self.validate()["scene_id"], "G02")

    def test_missing_native_trace_cannot_reuse_pass(self):
        self.result["evidence_files"] = self.result["evidence_files"][1:]
        self.save()
        with self.assertRaisesRegex(ValueError, "evidence is missing"):
            self.validate()

    def test_changed_trace_cannot_reuse_pass(self):
        path = self.output / self.result["evidence_files"][0]["path"]
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            self.validate()

    def test_changed_reference_code_cannot_reuse_cache(self):
        (self.repo / "runtime.py").write_text("# changed\n")
        with self.assertRaisesRegex(ValueError, "source identity"):
            self.validate()

    def test_source_set_cannot_drop_runtime_dependencies(self):
        (self.repo / "unrelated.py").write_text("# Unrelated synthetic file.\n")
        unrelated = source_identity(self.repo, ["unrelated.py"])
        for name in ("source", "solver_source", "scorer_source"):
            self.result["reference_identity"][name] = unrelated
        self.save()
        with self.assertRaisesRegex(ValueError, "source identity"):
            self.validate()

    def test_saved_summary_must_match_embedded_measurements(self):
        self.write_evidence(
            "iterations_50_hz_300/summary.json", {"status": "inputs_not_ready", "unfinished_reason": "native_overflow"}
        )
        self.save()
        with self.assertRaisesRegex(ValueError, "summary"):
            self.validate()

    def test_saved_inputs_must_match_embedded_identity(self):
        value = json.loads((self.output / "inputs.json").read_text())
        value["mapping_sha256"] = "0" * 64
        self.write_evidence("inputs.json", value)
        self.save()
        with self.assertRaisesRegex(ValueError, "inputs"):
            self.validate()

    def test_saved_mapping_must_match_reviewed_scene_mapping(self):
        value = json.loads((self.output / "inputs.json").read_text())
        value["mapping"] = {"purpose": "different synthetic mapping"}
        self.write_evidence("inputs.json", value)
        self.save()
        with self.assertRaisesRegex(ValueError, "mapping"):
            self.validate()

    def test_saved_qualification_policy_must_match_review_record(self):
        value = json.loads((self.output / "inputs.json").read_text())
        value["qualification_policy"]["material_budget_fraction"] = 1.0
        self.write_evidence("inputs.json", value)
        self.save()
        with self.assertRaisesRegex(ValueError, "qualification"):
            self.validate()

    def test_reference_patch_identity_must_match_approved_patch(self):
        identity = self.result["reference_identity"]["input"]
        identity["approved_patch_sha256"] = "0" * 64
        for run in self.result["runs"]:
            run["input_identity"] = copy.deepcopy(identity)
        self.write_inputs()
        self.write_summaries()
        self.save()
        with self.assertRaisesRegex(ValueError, "patch"):
            self.validate()

    def test_source_hex_mass_evidence_is_required(self):
        self.result["evidence_files"] = [
            record for record in self.result["evidence_files"] if record["path"] != "source_hex_masses_kg.npz"
        ]
        self.save()
        with self.assertRaisesRegex(ValueError, "evidence"):
            self.validate()

    def test_refinement_order_is_fixed(self):
        self.result["runs"].reverse()
        self.save()
        with self.assertRaisesRegex(ValueError, "refinement coverage"):
            self.validate()

    def test_complete_synthetic_repeat_validates(self):
        self.make_g01_repeat()
        self.assertEqual(self.validate()["scene_id"], "G01")

    def test_repeat_must_use_selected_iterations(self):
        self.make_g01_repeat()
        repeated = self.result["repeat_check"]["trace"]
        repeated["iterations"] = 999
        self.write_evidence("repeat_prefix/summary.json", repeated)
        self.save()
        with self.assertRaisesRegex(ValueError, "selected reference setting"):
            self.validate()

    def test_repeat_wrong_cohort_cannot_reuse_pass(self):
        self.make_g01_repeat()
        repeated = self.result["repeat_check"]["trace"]
        repeated["metrics"]["body_ids"] = ["other"]
        self.write_evidence("repeat_prefix/summary.json", repeated)
        self.save()
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.validate()

    def test_repeat_missing_states_cannot_reuse_pass(self):
        self.make_g01_repeat()
        repeated = self.result["repeat_check"]["trace"]
        repeated["trace"]["committed_states"] = 1
        self.write_evidence("repeat_prefix/summary.json", repeated)
        self.save()
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.validate()

    def test_repeat_failed_attempt_cannot_reuse_pass(self):
        self.make_g01_repeat()
        repeated = self.result["repeat_check"]["trace"]
        repeated["metrics"]["invalid_events"] = [{"reason": "inverted", "step": 1}]
        self.write_evidence("repeat_prefix/summary.json", repeated)
        self.save()
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.validate()

    def test_repeat_noise_decision_is_recomputed(self):
        self.make_g01_repeat()
        repeated = self.result["repeat_check"]["trace"]
        repeated["metrics"]["windows"]["settling_gate"]["travel_m"]["world:0"] = 0.0001
        self.write_evidence("repeat_prefix/summary.json", repeated)
        self.save()
        with self.assertRaisesRegex(ValueError, "repeat measurements"):
            self.validate()

    def test_wrong_cohort_cannot_reuse_scene_label(self):
        self.result["runs"][0]["metrics"]["body_ids"] = ["other"]
        self.save()
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.validate()

    def test_failed_newton_cannot_claim_reference_qualification(self):
        self.result["qualification"]["numerical_convergence"] = "inputs_not_ready"
        self.save()
        with self.assertRaisesRegex(ValueError, "gate"):
            self.validate()
        self.assertEqual(self.result["physical_feasibility"]["status"], "feasible")

    def test_installed_warp_identity_must_match(self):
        self.result["reference_identity"]["warp"]["closest_point_header_sha256"] = "0" * 64
        self.save()
        with self.assertRaisesRegex(ValueError, "Warp"):
            self.validate()

    def test_window_keys_must_match_frozen_cohort(self):
        for run in self.result["runs"]:
            for window in run["metrics"]["windows"].values():
                window["travel_m"] = {"world:other": 0.0}
                window["support_loss_s"] = {"other/ground": 0.0}
        self.result["certificate"] = _certificate(self.result["runs"], mapping_reviewed=True)
        self.save()
        with self.assertRaisesRegex(ValueError, "window"):
            self.validate()

    def test_partial_suite_retains_all_missing_scenes(self):
        expected = {name: {**self.expected, "id": name} for name in SCENE_IDS}
        with patch("experiments.lido.bench.rest_contact_certificate._context", return_value=(expected, self.source)):
            result = assemble_reference_certificate(
                repo=self.repo, scene_paths={"G02": self.path}, output_path=self.repo / "certificate.json"
            )
        self.assertEqual(result["status"], "inputs_not_ready")
        self.assertEqual(set(result["scenes"]), set(SCENE_IDS))
        self.assertEqual(result["scenes"]["G02"]["status"], "qualified")
        self.assertFalse(result["scenes"]["G01"]["complete"])


if __name__ == "__main__":
    unittest.main()
