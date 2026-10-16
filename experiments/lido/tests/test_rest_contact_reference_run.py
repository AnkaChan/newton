# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test reference binding and recording with small CPU development traces."""

import dataclasses
import hashlib
import importlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.lido.bench.rest_contact_metrics import RestFramePolicy, RestInterface, RestMode
from experiments.lido.bench.rest_contact_reference import PreparationBudget, ReferenceContactMapping
from experiments.lido.bench.rest_contact_support import RestSupportPolicy
from experiments.lido.grid import Grid


class _StaticSession:
    """A known committed trace for measuring the recorder without a simulation."""

    def __init__(self):
        self.source_positions_m = np.array([[0.0, 0.02, 0.0], [0.01, 0.02, 0.0], [0.0, 0.02, 0.01], [0.01, 0.02, 0.01]])
        self.body_slices = {"0": slice(0, 4)}
        self.model = SimpleNamespace(particle_qd=SimpleNamespace(numpy=lambda: np.zeros((4, 3))))
        self.state = SimpleNamespace(particle_qd=SimpleNamespace(numpy=lambda: np.full((4, 3), self.steps)))
        self.steps = 0

    def positions_m(self):
        return {"0": self.source_positions_m.copy()}

    def masses_kg(self):
        return {"0": np.full(4, 0.25)}

    def step(self, dt_s):
        self.steps += 1
        return {
            "invalid_reasons": (),
            "observations": [
                {
                    "owner": "0",
                    "partner": None,
                    "point_m": point.tolist(),
                    "partner_point_m": [point[0], 0.0, point[2]],
                    "normal": [0.0, 1.0, 0.0],
                    "gap_m": 0.012,
                    "radius_m": 0.0125,
                    "elastic_load_n": 1.0,
                    "compressive_load_n": 1.0,
                    "support_geometry_valid": True,
                    "native_kind": "ground",
                    "native_row": row,
                }
                for row, point in enumerate(self.source_positions_m)
            ],
        }


class TestReferenceRun(unittest.TestCase):
    """Check conversions, complete sampling, and deadline preservation."""

    def setUp(self):
        """Load the integration module and explicit development policies."""
        self.run = importlib.import_module("experiments.lido.bench.rest_contact_reference_run")
        self.frame = RestFramePolicy("development", 1e-16, 1e-10)
        self.support = RestSupportPolicy("development", 1e-8, 1e-16, 1e-10, 1e-14, 1e-8)

    def scene(self):
        """Describe one development body on the ground."""
        return self.run.ReferenceScene(
            scene_id="development",
            bodies=[],
            free_body_ids=("0",),
            interfaces=[RestInterface("0/ground", "0", None, ())],
            frame_policy=self.frame,
            support_policy=self.support,
            gravity_m_s2=(0.0, -9.81, 0.0),
            ground_height_m=0.0,
            input_identity={"kind": "development"},
        )

    def test_batch_conversion_preserves_holes_order_pins_and_si_velocity(self):
        """Convert the realized occupied grid without rebuilding a full box."""
        occupied = torch.ones((3, 2, 3), dtype=torch.bool)
        occupied[1, :, 1] = False
        grid = Grid.from_voxels(occupied, pins="zmin_face")
        h, dt = 0.025, 1 / 300
        source = grid.rest.clone() + torch.tensor([3.0, 4.0, 5.0])
        velocity = torch.full_like(source, 0.2)
        velocity[grid.pinned_mask] = 0.0
        batch = SimpleNamespace(
            O=1,
            grids=[grid],
            corner_off=torch.tensor([0, len(source)]),
            X=source,
            V=velocity,
            pinned=grid.pinned_mask,
            material=SimpleNamespace(si=[{"h": h, "dt": dt, "E": 3e5, "nu": 0.3, "rho": 1000, "eta": 100}]),
        )
        body = self.run.bodies_from_batch(batch)[0]
        self.assertEqual(len(body.cells), 16)
        np.testing.assert_array_equal(body.cells, grid.cells.numpy())
        np.testing.assert_array_equal(body.cell_ijk, grid.voxel_index.numpy())
        np.testing.assert_array_equal(body.positions_m, source.double().numpy() * h)
        np.testing.assert_array_equal(body.velocities_m_s, velocity.double().numpy() * h / dt)
        np.testing.assert_array_equal(body.pinned, grid.pinned_mask.numpy())

    def test_identity_includes_native_and_source_contact_dependencies(self):
        """Include actual detector, topology, and locked dependency sources."""
        repo = Path(__file__).resolve().parents[3]
        paths = self.run._reference_source_paths(repo)
        for path in (
            "experiments/lido/contact_kernel.py",
            "newton/_src/geometry/tri_mesh_collision.py",
            "experiments/learned_intrinsic_solver/vbd_samples.py",
            "uv.lock",
            "pyproject.toml",
        ):
            self.assertIn(path, paths)

    def test_normalization_keeps_native_geometry_and_both_loads(self):
        """Normalize native rows without inventing NIO quadrilateral areas."""
        session = _StaticSession()
        observed = self.run.normalize_reference_observation(session, session.step(1 / 300))
        self.assertTrue(observed.contact_data_complete)
        self.assertTrue(observed.contacts["support_geometry_valid"].all())
        self.assertNotIn("partner_face_area_m2", observed.contacts)
        np.testing.assert_array_equal(observed.contacts["partner_body"], [-1] * 4)
        np.testing.assert_array_equal(observed.contacts["gap_m"], [0.012] * 4)
        self.assertEqual(observed.contacts["elastic_load_n"].dtype, np.float64)

    def test_overflow_cannot_become_known_absence(self):
        """Keep native buffer overflow as unavailable contact evidence."""
        session = _StaticSession()
        snapshot = session.step(1 / 300)
        snapshot["invalid_reasons"] = ("ground_contact_overflow",)
        observed = self.run.normalize_reference_observation(session, snapshot)
        self.assertFalse(observed.contact_data_complete)

    def test_nonfinite_initial_velocity_is_saved_and_blocks_stepping(self):
        """Do not turn a finite-position state with NaN velocity into a pass."""
        session = _StaticSession()
        session.state.particle_qd.numpy = lambda: np.full((4, 3), np.nan)
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run.sample_reference_run(
                self.scene(),
                session,
                iterations=50,
                sample_rate_hz=300,
                mode=RestMode.QUICK,
                budget=PreparationBudget(time.monotonic()),
                output_dir=Path(tmp),
            )
            self.assertTrue(np.isnan(np.load(Path(tmp) / "velocities_m_s.npy")[0]).all())
        self.assertEqual(session.steps, 0)
        self.assertEqual(result["status"], "inputs_not_ready")
        self.assertIn("nonfinite_initial_reference_velocity", result["unfinished_reason"])

    def test_nonfinite_committed_velocity_is_saved_and_fails_metrics(self):
        """Record the failing committed state and its exact reason."""
        session = _StaticSession()
        session.state.particle_qd.numpy = lambda: np.full((4, 3), np.nan if session.steps else 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run.sample_reference_run(
                self.scene(),
                session,
                iterations=50,
                sample_rate_hz=300,
                mode=RestMode.QUICK,
                budget=PreparationBudget(time.monotonic()),
                output_dir=Path(tmp),
            )
            self.assertTrue(np.isnan(np.load(Path(tmp) / "velocities_m_s.npy")[1]).all())
        self.assertEqual(result["status"], "inputs_not_ready")
        self.assertEqual(result["metrics"]["invalid_events"][0]["reason"], "nonfinite_reference_velocity")

    def test_every_half_step_is_recorded_and_scored(self):
        """Record all 1200 quick reference commits at 600 Hz."""
        session = _StaticSession()
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run.sample_reference_run(
                self.scene(),
                session,
                iterations=200,
                sample_rate_hz=600,
                mode=RestMode.QUICK,
                budget=PreparationBudget(time.monotonic()),
                output_dir=Path(tmp),
            )
            self.assertEqual(result["metrics"]["status"], "quick_pass")
            self.assertEqual(result["metrics"]["completed_steps"], 1200)
            self.assertEqual(session.steps, 1200)
            self.assertEqual(np.load(Path(tmp) / "positions_m.npy", mmap_mode="r").shape, (1201, 4, 3))
            self.assertEqual(result["trace"]["committed_states"], 1201)
            np.testing.assert_array_equal(np.load(Path(tmp) / "velocities_m_s.npy")[-1], np.full((4, 3), 1200))
            saved = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(saved["metrics"]["sample_rate_hz"], 600)

    def test_final_output_reserve_stops_before_another_step(self):
        """Keep the last 20 seconds for output within the original deadline."""
        session = _StaticSession()
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run.sample_reference_run(
                self.scene(),
                session,
                iterations=50,
                sample_rate_hz=300,
                mode=RestMode.QUICK,
                budget=PreparationBudget(time.monotonic() - 3521),
                output_dir=Path(tmp),
            )
            self.assertEqual(session.steps, 0)
            self.assertEqual(result["status"], "inputs_not_ready")
            self.assertIn("final_output_reserve", result["unfinished_reason"])

    def test_evidence_hashes_use_paths_relative_to_scene_output(self):
        """Bind the saved bytes without embedding a worker-specific path."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            path.mkdir()
            (path / "trace.bin").write_bytes(b"trace")
            result = self.run._evidence_files(Path(tmp), PreparationBudget(time.monotonic()))
            self.assertEqual(
                result, [{"path": "run/trace.bin", "bytes": 5, "sha256": hashlib.sha256(b"trace").hexdigest()}]
            )

    def test_final_output_cannot_return_an_overdue_qualification(self):
        """Mark an expired allocation incomplete even after its last trace."""
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run._finalize_result(
                Path(tmp) / "result.json",
                {"status": "qualified", "complete": True},
                PreparationBudget(time.monotonic() - 3541),
            )
            self.assertEqual(result["status"], "inputs_not_ready")
            self.assertFalse(result["complete"])

    def test_sample_output_time_counts_toward_its_original_budget(self):
        """Reject a measured return when the final summary write crosses the cap."""
        current = [0.0]
        original_write = self.run._write_json

        def delayed_write(path, value):
            original_write(path, value)
            current[0] = 3541.0

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(self.run.time, "monotonic", lambda: current[0]),
            patch.object(self.run, "_write_json", delayed_write),
        ):
            result = self.run.sample_reference_run(
                self.scene(),
                _StaticSession(),
                iterations=50,
                sample_rate_hz=300,
                mode=RestMode.QUICK,
                budget=PreparationBudget(0.0),
                output_dir=Path(tmp),
            )
        self.assertEqual(result["status"], "inputs_not_ready")
        self.assertFalse(result["complete"])
        self.assertIn("final_output", result["unfinished_reason"])

    def certificate_runs(self, settling, rest):
        """Make exact synthetic summaries for the four fixed refinements."""
        runs = []
        for index, (iterations, rate) in enumerate(((50, 300), (100, 300), (200, 300), (200, 600))):
            windows = {
                name: {
                    "travel_m": {"world:0": values[index]},
                    "support_loss_s": {"0/ground": 0.0},
                    "passed": True,
                    "complete": True,
                }
                for name, values in (("settling_gate", settling), ("rest", rest))
            }
            runs.append(
                {
                    "iterations": iterations,
                    "dt_s": 1 / rate,
                    "unfinished_reason": None,
                    "metrics": {"complete": True, "windows": windows, "invalid_events": [], "unresolved_events": []},
                }
            )
        return runs

    def test_one_setting_must_qualify_both_windows(self):
        """Select the lowest common setting instead of averaging window results."""
        runs = self.certificate_runs([0.0] * 4, [0.0, 0.0002, 0.0002, 0.0002])
        result = self.run._certificate(runs, mapping_reviewed=True)
        self.assertEqual(result["status"], "qualified")
        self.assertEqual(result["selected_iterations"], 100)

    def test_separate_window_certificates_do_not_imply_common_setting(self):
        """Reject windows whose individually converged settings do not overlap."""
        runs = self.certificate_runs([0.0, 0.00001, 0.000023, 0.00001], [0.0, 0.0002, 0.0002, 0.0002])
        result = self.run._certificate(runs, mapping_reviewed=True)
        self.assertEqual(result["status"], "inputs_not_ready")
        self.assertIsNone(result["selected_iterations"])

    def test_missing_refinement_stays_visible(self):
        """Keep a missing half-step run unresolved without launching more work."""
        runs = self.certificate_runs([0.0] * 4, [0.0] * 4)
        result = self.run._certificate(runs[:-1], mapping_reviewed=True)
        self.assertEqual(result["status"], "inputs_not_ready")

    def test_convergence_is_not_geometry_or_repeat_qualification(self):
        """Keep all remaining preparation checks visible after convergence."""
        runs = self.certificate_runs([0.0] * 4, [0.0] * 4)
        certificate = self.run._certificate(runs, mapping_reviewed=True)
        result = self.run._qualification_gates("G01", certificate)
        self.assertEqual(result["status"], "inputs_not_ready")
        self.assertEqual(result["numerical_convergence"], "qualified")
        self.assertEqual(result["geometry_and_load_balance"], "not_measured")
        self.assertEqual(result["repeat_check"]["required_scene_ids"], ["G01", "O04"])
        self.assertEqual(result["repeat_check"]["status"], "protocol_awaits_review")

    def test_newton_failure_does_not_change_physical_feasibility(self):
        """Keep a physics witness visible when the Newton comparison fails."""
        result = self.run._qualification_gates("G02", {"status": "inputs_not_ready"}, geometry={"status": "feasible"})
        self.assertEqual(result["physical_feasibility"], "qualified")
        self.assertEqual(result["numerical_convergence"], "inputs_not_ready")
        self.assertEqual(result["status"], "inputs_not_ready")

    def test_repeat_invalid_state_cannot_hide_before_the_scored_window(self):
        """Reject an invalid first-second state even when 1-2 s metrics pass."""
        window = {"complete": True, "passed": True, "travel_m": {"world:0": 0.0}, "support_loss_s": {"0/ground": 0.0}}
        baseline = {
            "iterations": 50,
            "sample_rate_hz": 300,
            "input_identity": {"kind": "development"},
            "metrics": {"windows": {"settling_gate": window}},
        }
        repeat = {
            **baseline,
            "unfinished_reason": None,
            "metrics": {
                "windows": {"settling_gate": window},
                "complete": True,
                "required_steps": 600,
                "invalid_events": [{"step": 1, "reason": "inverted"}],
                "unresolved_events": [],
            },
        }
        result = self.run._compare_repeated_run(baseline, repeat, material_budget_fraction=0.1)
        self.assertEqual(result["status"], "inputs_not_ready")

    def test_unreviewed_mapping_stops_before_frozen_loading(self):
        """Reject an explicit unapproved mapping before accessing frozen scenes."""
        mapping = {item.name: 0 for item in dataclasses.fields(ReferenceContactMapping)}
        mapping.update(review_record="", unresolved=[])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = root / "mapping.json"
            record.write_text(json.dumps({"mapping_by_scene": {"G01": mapping}}))
            with self.assertRaisesRegex(ValueError, "mapping approval"):
                self.run.prepare_frozen_scene_reference(
                    bundle=root / "absent",
                    docs=root / "docs",
                    repo=root,
                    scene_id="G01",
                    mapping_record=record,
                    budget=PreparationBudget(time.monotonic()),
                    device="cpu",
                    output_dir=root / "generated/reference",
                )


if __name__ == "__main__":
    unittest.main()
