# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU development fixtures for the contact-enabled reference adapter."""

import importlib
import time
import unittest

import numpy as np


class TestReferenceQualification(unittest.TestCase):
    """Keep missing evidence and discrete-time uncertainty visible."""

    def setUp(self):
        """Load the reference module without initializing a GPU."""
        self.ref = importlib.import_module("experiments.lido.bench.rest_contact_reference")

    def observations(self, *, drift_m=0.0):
        """Return the four specified refinement settings on a synthetic trace."""
        return [
            self.ref.ReferenceObservation(
                iterations=k,
                dt_s=dt,
                window_start_s=2.0,
                window_duration_s=10.0,
                travel_m={"body:world": drift_m},
                support_loss_s={"body:ground": 0.0},
                passed=True,
                complete=True,
                invalid_reasons=(),
            )
            for k, dt in ((50, 1 / 300), (100, 1 / 300), (200, 1 / 300), (200, 1 / 600))
        ]

    def test_lowest_setting_with_agreement_is_selected(self):
        """Select 50 iterations only after all four runs agree."""
        result = self.ref.certify_convergence(self.observations(), mapping_reviewed=True)
        self.assertEqual(result["status"], "qualified")
        self.assertEqual(result["selected_iterations"], 50)

    def test_missing_run_cannot_qualify(self):
        """Reject a sweep that omits the half-time-step run."""
        result = self.ref.certify_convergence(self.observations()[:-1], mapping_reviewed=True)
        self.assertEqual(result["status"], "inputs_not_ready")

    def test_time_quantization_difference_is_not_rounded_to_agreement(self):
        """Reject one half-step difference instead of rounding it to agreement."""
        runs = self.observations()
        runs[-1].support_loss_s["body:ground"] = 1 / 600
        result = self.ref.certify_convergence(runs, mapping_reviewed=True)
        self.assertEqual(result["status"], "inputs_not_ready")
        self.assertIn("support_loss_not_converged", str(result["unresolved"]))

    def test_missing_metric_blocks_convergence(self):
        """Reject agreement made by dropping one support interface."""
        runs = self.observations()
        runs[-1].support_loss_s = {}
        result = self.ref.certify_convergence(runs, mapping_reviewed=True)
        self.assertEqual(result["status"], "inputs_not_ready")

    def test_incomplete_null_metric_stays_unresolved(self):
        """Return inputs_not_ready for an incomplete scorer's null metric."""
        runs = self.observations()
        runs[0].complete = False
        runs[0].travel_m["body:world"] = None
        result = self.ref.certify_convergence(runs, mapping_reviewed=True)
        self.assertEqual(result["status"], "inputs_not_ready")

    def test_unreviewed_mapping_cannot_qualify(self):
        """Reject even converged metrics when contact mapping lacks review."""
        result = self.ref.certify_convergence(self.observations(), mapping_reviewed=False)
        self.assertEqual(result["status"], "inputs_not_ready")

    def test_nonfinite_metric_cannot_qualify(self):
        """Reject a finite-looking pass flag with a NaN travel metric."""
        result = self.ref.certify_convergence(self.observations(drift_m=np.nan), mapping_reviewed=True)
        self.assertEqual(result["status"], "inputs_not_ready")

    def test_failed_reference_does_not_qualify_a_scene(self):
        """Keep a consistently failed scene unresolved despite numerical agreement."""
        runs = self.observations()
        for run in runs:
            run.passed = False
        result = self.ref.certify_convergence(runs, mapping_reviewed=True)
        self.assertEqual(result["status"], "inputs_not_ready")

    def test_convergence_boundary_has_no_extra_rounding_allowance(self):
        """Reject the next representable travel above the frozen full allowance."""
        runs = self.observations()
        runs[-1].travel_m["body:world"] = np.nextafter(0.000125, np.inf)
        result = self.ref.certify_convergence(runs, mapping_reviewed=True)
        self.assertEqual(result["status"], "inputs_not_ready")

    def test_only_frozen_physical_windows_can_qualify(self):
        """Reject convenient short windows outside the frozen scoring protocol."""
        for start, duration in ((0.0, 0.001), (100.0, 1.0)):
            runs = self.observations()
            for run in runs:
                run.window_start_s, run.window_duration_s = start, duration
            result = self.ref.certify_convergence(runs, mapping_reviewed=True)
            self.assertEqual(result["status"], "inputs_not_ready")

    def test_budget_has_one_fixed_deadline(self):
        """Reject work at the original 59-minute deadline without extending it."""
        budget = self.ref.PreparationBudget(started_monotonic_s=100.0)
        self.assertEqual(budget.remaining_s(now_s=100.0), 3540.0)
        self.assertEqual(budget.remaining_s(now_s=3641.0), 0.0)
        with self.assertRaises(TimeoutError):
            budget.check(now_s=3640.0)


class TestReferenceContactDevelopment(unittest.TestCase):
    """Use two one-cell cubes; these are not frozen benchmark scenes."""

    @classmethod
    def setUpClass(cls):
        """Build CPU contact once with explicit development-only constants."""
        cls.ref = importlib.import_module("experiments.lido.bench.rest_contact_reference")
        ref = cls.ref
        cls.mapping = ref.ReferenceContactMapping(
            particle_radius_m=0.001,
            ground_margin_m=0.0,
            soft_contact_gap_m=0.002,
            self_contact_margin_m=0.001,
            self_contact_gap_m=0.002,
            contact_stiffness_n_m=1000.0,
            contact_damping_n_s_m=0.1,
            friction_coefficient=0.6,
            friction_epsilon_m_s=0.01,
            topological_filter_rings=2,
            edge_parallel_epsilon=1e-5,
            dat_relaxation=0.85,
            vertex_contact_capacity=64,
            edge_contact_capacity=64,
            ground_contact_capacity=128,
            ground_full_surface=False,
            ground_log_barrier=False,
            review_record="",
            unresolved=("development_fixture_only",),
        )
        rest = np.indices((2, 2, 2)).reshape(3, -1).T.astype(np.float64) * 0.01
        cls.bodies = [
            ref.ReferenceBody(
                body_id=name,
                rest_m=rest,
                positions_m=rest + np.array((0.0, height, 0.0)),
                velocities_m_s=np.zeros_like(rest),
                cells=np.arange(8).reshape(1, 8),
                cell_ijk=np.zeros((1, 3), dtype=np.int64),
                pinned=np.full(8, fixed),
                young_pa=3e5,
                poisson=0.3,
                density_kg_m3=1000.0,
                damping_pa_s=100.0,
            )
            for name, height, fixed in (("held", 0.0005, True), ("free", 0.011, False))
        ]
        cls.session = ref.build_reference(
            cls.bodies,
            cls.mapping,
            gravity_m_s2=(0.0, -9.81, 0.0),
            ground_height_m=0.0,
            iterations=2,
            budget=ref.PreparationBudget(time.monotonic()),
            device="cpu",
            development_fixture=True,
        )

    def test_source_positions_and_native_mass(self):
        """Keep source node order and use the model's actual tetrahedral masses."""
        session = self.session
        for body in self.bodies:
            np.testing.assert_array_equal(
                session.model.particle_q.numpy()[session.body_slices[body.body_id]],
                body.positions_m.astype(np.float32),
            )
        masses = session.masses_kg()
        self.assertEqual(float(masses["held"].sum()), 0.0)
        self.assertAlmostEqual(float(masses["free"].sum()), 0.001, places=9)
        self.assertEqual(session.model.tri_count, 24)
        self.assertGreater(session.model.edge_count, 0)

    def test_native_ground_and_cross_body_contacts(self):
        """Detect ground candidates and contact between different deformable bodies."""
        session = self.session
        snapshot = session.contact_snapshot()
        self.assertGreater(snapshot["ground_count"], 0)
        native = snapshot["deformable"]
        counts = native["vertex_colliding_triangles_count"]
        offsets = native["vertex_colliding_triangles_offsets"]
        pairs = native["vertex_colliding_triangles"].reshape(-1, 2)
        triangles = session.model.tri_indices.numpy()
        cross_body = 0
        for vertex, count in enumerate(counts):
            for pair in pairs[offsets[vertex] : offsets[vertex] + count]:
                triangle = triangles[pair[1]]
                cross_body += int((vertex < 8) != (triangle[0] < 8))
        self.assertGreater(cross_body, 0)
        self.assertEqual(snapshot["invalid_reasons"], ())
        self.assertIsNone(snapshot["support_valid"])

    def test_real_step_keeps_pins_and_moves_loaded_free_body(self):
        """Step the coupled contact model without repairing held node positions."""
        session = self.session
        before = session.positions_m()
        snapshot = session.step(1 / 300)
        after = session.positions_m()
        np.testing.assert_array_equal(after["held"], before["held"])
        self.assertTrue(np.isfinite(after["free"]).all())
        self.assertGreater(np.max(np.abs(after["free"] - before["free"])), 0.0)
        self.assertEqual(snapshot["invalid_reasons"], ())
        self.assertTrue(snapshot["observations"])
        contacts = snapshot["observations"]
        self.assertTrue(any(c["partner"] is None and c["compressive_load_n"] > 0 for c in contacts))
        self.assertTrue(any(c["partner"] == "held" and c["owner"] == "free" for c in contacts))
        for contact in contacts:
            self.assertTrue(np.isfinite(contact["compressive_load_n"]))
            self.assertGreaterEqual(contact["compressive_load_n"], 0.0)
            self.assertEqual(np.asarray(contact["normal"]).shape, (3,))
            self.assertTrue(contact["support_geometry_valid"])

    def test_native_ground_load_matches_penalty_and_approach_damping(self):
        """Measure the known ground force without inferring it from support flags."""
        session = self.session
        anchors = session.state.particle_q.numpy().copy()
        anchors[:, 1] += 0.0001
        snapshot = session.contact_snapshot(dt_s=1 / 300, anchor_m=anchors)
        ground = [c for c in snapshot["observations"] if c["partner"] is None and c["compressive_load_n"] > 0]
        self.assertEqual(len(ground), 4)
        for contact in ground:
            # The held lower face is 0.5 mm inside its radius. The diagnostic
            # anchor adds 0.03 m/s approach. Native parameters are 1000 and 0.1.
            self.assertAlmostEqual(contact["compressive_load_n"], 0.503, delta=1e-6)
            self.assertAlmostEqual(contact["elastic_load_n"], 0.5, delta=1e-6)

    def test_frozen_preparation_stays_blocked(self):
        """Reject production construction until native support semantics are ready."""
        with self.assertRaisesRegex(ValueError, "inputs_not_ready"):
            self.ref.build_reference(
                self.bodies,
                self.mapping,
                gravity_m_s2=(0.0, -9.81, 0.0),
                ground_height_m=0.0,
                iterations=50,
                budget=self.ref.PreparationBudget(time.monotonic()),
                device="cpu",
            )

    def test_nonfinite_initial_velocity_is_rejected_before_stepping(self):
        """Reject invalid native velocity even when all current positions are finite."""
        session = self.ref.build_reference(
            self.bodies,
            self.mapping,
            gravity_m_s2=(0.0, -9.81, 0.0),
            ground_height_m=0.0,
            iterations=2,
            budget=self.ref.PreparationBudget(time.monotonic()),
            device="cpu",
            development_fixture=True,
        )
        saved_velocity = session.state.particle_qd.numpy().copy()
        saved_position = session.state.particle_q.numpy().copy()
        try:
            session.state.particle_qd.assign(np.full_like(saved_velocity, np.nan))
            with self.assertRaisesRegex(ValueError, "nonfinite_initial_reference_velocity"):
                session.step(1 / 300)
            np.testing.assert_array_equal(session.state.particle_q.numpy(), saved_position)
        finally:
            session.state.particle_qd.assign(saved_velocity)

    def test_absent_source_ground_stays_absent(self):
        """Preserve no-ground scenes while retaining deformable contact."""
        session = self.ref.build_reference(
            self.bodies,
            self.mapping,
            gravity_m_s2=(0.0, -9.81, 0.0),
            ground_height_m=None,
            iterations=2,
            budget=self.ref.PreparationBudget(time.monotonic()),
            device="cpu",
            development_fixture=True,
        )
        self.assertEqual(session.model.shape_count, 0)
        snapshot = session.step(1 / 300)
        self.assertEqual(snapshot["ground_count"], 0)
        self.assertTrue(snapshot["observations"])
        self.assertTrue(all(row["partner"] is not None for row in snapshot["observations"]))

    def test_deadline_after_commit_retains_native_evidence(self):
        """Return the failed final state so its caller can record the evidence."""
        session = self.ref.build_reference(
            self.bodies,
            self.mapping,
            gravity_m_s2=(0.0, -9.81, 0.0),
            ground_height_m=0.0,
            iterations=2,
            budget=self.ref.PreparationBudget(time.monotonic()),
            device="cpu",
            development_fixture=True,
        )

        class CrossingBudget:
            """Expire at the post-commit check, after allowing one physical step."""

            calls = 0

            def check(self):
                self.calls += 1
                if self.calls > 1:
                    raise TimeoutError("development deadline")

        session.budget = CrossingBudget()
        snapshot = session.step(1 / 300)
        self.assertIn("reference_allocation_deadline_exceeded_after_commit", snapshot["invalid_reasons"])
        self.assertTrue(snapshot["observations"])


if __name__ == "__main__":
    unittest.main()
