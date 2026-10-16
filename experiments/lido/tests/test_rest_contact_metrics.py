# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the rest-contact scorer on analytical development traces only."""

import json
import unittest

import numpy as np

from experiments.lido.bench.rest_contact_metrics import (
    RestBody,
    RestFramePolicy,
    RestInterface,
    RestMode,
    RestScorer,
    fit_support_frame,
    mass_center,
    summarize_rest_suite,
)

FIXTURE_POLICY = RestFramePolicy(
    name="synthetic_development_only",
    rank_absolute_tolerance_m2=1.0e-24,
    rank_relative_tolerance=1.0e-12,
)
PATCH = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def make_scorer(*, mode=RestMode.QUICK, supports=()):
    """Build a single-body development fixture with optional held supports."""
    positions = {"body": np.array([[0.0, 1.0, 0.0]])}
    interfaces = [RestInterface("ground", "body", None, ())]
    for support in supports:
        positions[support] = PATCH.copy()
        interfaces.append(RestInterface(f"on_{support}", "body", support, (0, 1, 2)))
    return RestScorer(
        [RestBody("body", np.ones(1))],
        interfaces,
        positions,
        frame_policy=FIXTURE_POLICY,
        mode=mode,
    )


def add_trace(scorer, end_step, *, position=None, supports=(), lost=(), unknown=(), invalid=()):
    """Feed every physical step; callback positions are in SI world coordinates."""
    for step in range(1, end_step + 1):
        positions = {"body": np.array([[0.0, 1.0, 0.0]]) if position is None else position(step)}
        valid = {"ground": None if step in unknown else step not in lost}
        for support, motion in supports:
            positions[support] = PATCH + motion(step)
            valid[f"on_{support}"] = True
        scorer.add_step(
            step,
            positions,
            valid,
            invalid_reasons=("inversion",) if step in invalid else (),
        )


class TestRestContactMetrics(unittest.TestCase):
    def test_mass_center_uses_fixed_actual_masses_and_float64(self):
        """Use nodal mass and preserve small movement beside a large coordinate."""
        positions = np.array([[1.0e6, 0.0, 0.0], [1.0e6 + 0.001, 0.0, 0.0]], dtype=np.float64)
        center = mass_center(positions, np.array([1.0, 3.0]))
        self.assertEqual(center.dtype, np.float64)
        self.assertAlmostEqual(center[0] - 1.0e6, 0.00075, places=9)

    def test_constant_drift_accumulates_each_committed_interval(self):
        """Fail a body whose last-second travel exceeds 0.125 mm."""
        scorer = make_scorer()
        add_trace(scorer, 600, position=lambda step: np.array([[step * 1.0e-6, 1.0, 0.0]]))
        report = scorer.summarize()
        gate = report["windows"]["settling_gate"]
        self.assertAlmostEqual(gate["travel_m"]["world:body"], 0.0003)
        self.assertEqual(report["status"], "quick_fail")
        self.assertEqual(report["body_ids"], ["body"])
        self.assertEqual(gate["failures"][0]["reason"], "com_travel")

    def test_reversal_does_not_cancel_distance(self):
        """Count 0.3 mm of out-and-back travel with zero final offset."""
        scorer = make_scorer()

        def position(step):
            offset = max(0, 150 - abs(step - 450)) * 1.0e-6
            return np.array([[offset, 1.0, 0.0]])

        add_trace(scorer, 600, position=position)
        self.assertAlmostEqual(scorer.summarize()["windows"]["settling_gate"]["travel_m"]["world:body"], 0.0003)

    def test_three_dimensional_jitter_is_not_smoothed(self):
        """Accumulate each vertical and lateral reversal without a dead band."""
        scorer = make_scorer()
        add_trace(
            scorer,
            600,
            position=lambda step: (
                np.array([[0.0, 1.0, 0.0]]) + (np.array([0.0, 3.0e-6, 4.0e-6]) if step % 2 else np.zeros(3))
            ),
        )
        self.assertAlmostEqual(scorer.summarize()["windows"]["settling_gate"]["travel_m"]["world:body"], 0.0015)

    def test_fixed_com_rotation_adds_no_hidden_rotation_gate(self):
        """Keep pure fixed-COM rotation outside this translational-rest scorer."""
        reference = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        scorer = RestScorer(
            [RestBody("body", np.ones(2))],
            [RestInterface("ground", "body", None, ())],
            {"body": reference},
            frame_policy=FIXTURE_POLICY,
            mode=RestMode.QUICK,
        )
        for step in range(1, 601):
            angle = step * 0.01
            positions = reference @ np.array(
                [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
            )
            scorer.add_step(step, {"body": positions}, {"ground": True})
        self.assertEqual(scorer.summarize()["status"], "quick_pass")

    def test_support_loss_does_not_suspend_motion_measurement(self):
        """Include COM travel while the expected support is absent."""
        scorer = make_scorer()
        add_trace(
            scorer,
            600,
            position=lambda step: np.array([[step * 1.0e-6, 1.0, 0.0]]),
            lost=tuple(range(301, 601)),
        )
        gate = scorer.summarize()["windows"]["settling_gate"]
        self.assertAlmostEqual(gate["travel_m"]["world:body"], 0.0003)
        self.assertEqual(gate["support_loss_s"]["ground"], 1.0)

    def test_common_stack_motion_keeps_world_failure(self):
        """Retain world travel when a support and its body move together."""
        scorer = make_scorer(supports=("base",))
        add_trace(
            scorer,
            600,
            position=lambda step: np.array([[step * 1.0e-6, 1.0, 0.0]]),
            supports=(("base", lambda step: np.array([step * 1.0e-6, 0.0, 0.0])),),
        )
        report = scorer.summarize()
        travel = report["windows"]["settling_gate"]["travel_m"]
        self.assertAlmostEqual(travel["world:body"], 0.0003)
        self.assertAlmostEqual(travel["relative:on_base"], 0.0, places=12)
        self.assertEqual(report["status"], "quick_fail")

    def test_separate_support_motion_is_never_averaged(self):
        """Retain both bridge traces when supports move in opposite directions."""
        scorer = make_scorer(supports=("left", "right"))
        add_trace(
            scorer,
            600,
            supports=(
                ("left", lambda step: np.array([step * 1.0e-6, 0.0, 0.0])),
                ("right", lambda step: np.array([-step * 1.0e-6, 0.0, 0.0])),
            ),
        )
        travel = scorer.summarize()["windows"]["settling_gate"]["travel_m"]
        self.assertEqual(travel["world:body"], 0.0)
        self.assertAlmostEqual(travel["relative:on_left"], 0.0003)
        self.assertAlmostEqual(travel["relative:on_right"], 0.0003)

    def test_three_missing_intervals_pass_and_four_fail(self):
        """Count isolated support losses with the same total-time allowance."""
        for lost, status, seconds in (
            ((301, 350, 600), "quick_pass", 0.01),
            ((301, 350, 500, 600), "quick_fail", 4.0 / 300.0),
        ):
            with self.subTest(lost=lost):
                scorer = make_scorer()
                add_trace(scorer, 600, lost=lost)
                report = scorer.summarize()
                self.assertEqual(report["status"], status)
                self.assertAlmostEqual(report["windows"]["settling_gate"]["support_loss_s"]["ground"], seconds)

    def test_quick_window_excludes_step_300_and_includes_600(self):
        """Use step 300 as the anchor and score the final committed step."""
        scorer = make_scorer()
        add_trace(
            scorer,
            600,
            position=lambda step: np.array([[1.0 if step < 300 else (0.0001 if step == 600 else 0.0), 1.0, 0.0]]),
            lost=(1, 299, 300, 600),
        )
        report = scorer.summarize()
        gate = report["windows"]["settling_gate"]
        self.assertAlmostEqual(gate["travel_m"]["world:body"], 0.0001)
        self.assertEqual(gate["support_loss_intervals"]["ground"], 1)
        self.assertEqual(report["status"], "quick_pass")

    def test_full_window_keeps_600_anchor_and_both_gate_results(self):
        """Score steps 601 through 3600 without hiding a failed settling gate."""
        scorer = make_scorer(mode=RestMode.FULL)
        add_trace(
            scorer,
            3600,
            position=lambda step: np.array([[0.001 if step >= 600 else 0.0, 1.0, 0.0]]),
            lost=(600, 601, 3600),
        )
        report = scorer.summarize()
        self.assertAlmostEqual(report["windows"]["settling_gate"]["travel_m"]["world:body"], 0.001)
        self.assertEqual(report["windows"]["rest"]["travel_m"]["world:body"], 0.0)
        self.assertEqual(report["windows"]["rest"]["completed_intervals"], 3000)
        self.assertEqual(report["windows"]["rest"]["support_loss_intervals"]["ground"], 2)
        self.assertEqual(report["status"], "full_fail")

    def test_full_window_uses_its_own_motion_and_support_budgets(self):
        """Pass 1 mm of full-window travel and three losses in each window."""
        scorer = make_scorer(mode=RestMode.FULL)
        add_trace(
            scorer,
            3600,
            position=lambda step: np.array([[0.001 if step >= 601 else 0.0, 1.0, 0.0]]),
            lost=(301, 350, 600, 601, 700, 3600),
        )
        report = scorer.summarize()
        self.assertEqual(report["status"], "full_pass")
        self.assertEqual(report["windows"]["rest"]["travel_m"]["world:body"], 0.001)
        self.assertEqual(report["windows"]["rest"]["support_loss_s"]["ground"], 0.01)

    def test_movement_threshold_is_inclusive(self):
        """Pass exactly 0.125 mm and fail the next representable larger value."""
        for displacement, status in ((0.000125, "quick_pass"), (np.nextafter(0.000125, np.inf), "quick_fail")):
            with self.subTest(displacement=displacement):
                scorer = make_scorer()
                add_trace(
                    scorer,
                    600,
                    position=lambda step, offset=displacement: np.array([[offset if step == 600 else 0.0, 1.0, 0.0]]),
                )
                self.assertEqual(scorer.summarize()["status"], status)

    def test_truncated_window_cannot_pass(self):
        """Keep a stationary 599-step prefix incomplete."""
        scorer = make_scorer()
        add_trace(scorer, 599)
        report = scorer.summarize()
        self.assertFalse(report["complete"])
        self.assertEqual(report["status"], "incomplete")
        self.assertFalse(report["windows"]["settling_gate"]["passed"])

    def test_failure_survives_truncation(self):
        """Retain a known physical failure beside incomplete coverage."""
        scorer = make_scorer()
        add_trace(scorer, 400, lost=(301, 302, 303, 304))
        report = scorer.summarize()
        self.assertEqual(report["status"], "quick_fail")
        self.assertFalse(report["complete"])
        self.assertEqual(report["windows"]["settling_gate"]["failures"][0]["first_step"], 304)

    def test_unknown_support_is_unresolved_not_present_or_lost(self):
        """Keep missing contact data distinct from measured absence."""
        scorer = make_scorer()
        add_trace(scorer, 600, unknown=(350,))
        report = scorer.summarize()
        gate = report["windows"]["settling_gate"]
        self.assertEqual(report["status"], "unresolved")
        self.assertIsNone(gate["support_loss_s"]["ground"])
        self.assertEqual(gate["support_unknown_intervals"]["ground"], 1)

    def test_missing_body_remains_in_denominator(self):
        """Mark a disappearing moving body unresolved and retain its trace."""
        scorer = make_scorer()
        for step in range(1, 601):
            scorer.add_step(step, {} if step == 350 else {"body": [[0.0, 1.0, 0.0]]}, {"ground": True})
        report = scorer.summarize()
        self.assertEqual(report["body_count"], 1)
        self.assertEqual(report["status"], "unresolved")
        self.assertIsNone(report["windows"]["settling_gate"]["travel_m"]["world:body"])
        self.assertEqual(report["windows"]["settling_gate"]["travel_unknown_intervals"]["world:body"], 2)

    def test_nonfinite_and_inversion_fail_during_unscored_prefix(self):
        """Retain invalid states even when the scored window later rests."""
        for invalid in ("nonfinite", "inversion", "reference_nonconvergence", "rejected_nonfinite_query"):
            with self.subTest(invalid=invalid):
                scorer = make_scorer()
                for step in range(1, 601):
                    position = [[float("nan"), 1.0, 0.0]] if invalid == "nonfinite" and step == 1 else [[0.0, 1.0, 0.0]]
                    reasons = (invalid,) if step == 1 and invalid != "nonfinite" else ()
                    scorer.add_step(step, {"body": position}, {"ground": True}, invalid_reasons=reasons)
                report = scorer.summarize()
                self.assertEqual(report["status"], "quick_fail")
                self.assertEqual(report["invalid_events"][0]["first_step"], 1)

    def test_finite_coordinates_cannot_hide_nonfinite_metric_arithmetic(self):
        """Fail overflowed COM arithmetic instead of reporting a NaN-valued pass."""
        scorer = RestScorer(
            [RestBody("body", np.ones(2))],
            [RestInterface("ground", "body", None, ())],
            {"body": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]},
            frame_policy=FIXTURE_POLICY,
            mode=RestMode.QUICK,
        )
        with np.errstate(over="ignore", invalid="ignore"):
            for step in range(1, 601):
                scorer.add_step(step, {"body": [[1.0e308, 0.0, 0.0], [1.0e308, 0.0, 0.0]]}, {"ground": True})
        report = scorer.summarize()
        self.assertEqual(report["status"], "quick_fail")
        json.dumps(report, allow_nan=False)

    def test_steps_must_be_consecutive(self):
        """Reject skipped steps instead of treating a sparse trace as complete."""
        scorer = make_scorer()
        with self.assertRaisesRegex(ValueError, "consecutive"):
            scorer.add_step(2, {"body": [[0.0, 1.0, 0.0]]}, {"ground": True})

    def test_initial_arrays_and_mass_weights_cannot_change(self):
        """Preserve initialization when caller arrays later mutate."""
        masses = np.array([1.0, 3.0])
        initial = {"body": np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])}
        scorer = RestScorer(
            [RestBody("body", masses)],
            [RestInterface("ground", "body", None, ())],
            initial,
            frame_policy=FIXTURE_POLICY,
            mode=RestMode.QUICK,
        )
        masses[:] = 1.0
        initial["body"][:] = 100.0
        for step in range(1, 601):
            shift = 0.0001 if step == 600 else 0.0
            scorer.add_step(step, {"body": [[-3.0 * shift, 0.0, 0.0], [4.0 + shift, 0.0, 0.0]]}, {"ground": True})
        self.assertAlmostEqual(scorer.summarize()["windows"]["settling_gate"]["travel_m"]["world:body"], 0.0)

    def test_planar_patch_fit_is_proper_and_removes_rigid_motion(self):
        """Accept a rank-two patch and recover its proper rigid rotation."""
        rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        current = PATCH @ rotation.T + np.array([3.0, 4.0, 5.0])
        center, fitted = fit_support_frame(PATCH, current, policy=FIXTURE_POLICY)
        np.testing.assert_allclose(fitted, rotation, atol=1.0e-14)
        np.testing.assert_allclose(center, [3.0, 13.0 / 3.0, 16.0 / 3.0], atol=1.0e-14)
        self.assertAlmostEqual(np.linalg.det(fitted), 1.0)

    def test_collinear_patch_cannot_supply_zero_relative_motion(self):
        """Keep a collapsed patch unresolved while its body remains measured."""
        scorer = make_scorer(supports=("base",))
        for step in range(1, 601):
            patch = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]) if step == 350 else PATCH
            scorer.add_step(step, {"body": [[0.0, 1.0, 0.0]], "base": patch}, {"ground": True, "on_base": True})
        report = scorer.summarize()
        self.assertEqual(report["status"], "unresolved")
        self.assertIsNone(report["windows"]["settling_gate"]["travel_m"]["relative:on_base"])

    def test_frame_checks_point_covariance_not_coordinate_singular_values(self):
        """Reject a nearly collinear reference even if cross covariance has full planar rank."""
        square = np.array([[-1.0, 0.0, -1.0], [-1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0]])
        reference = square * [1.0, 1.0, 1.0e-4]
        current = square * [1.0e-4, 1.0, 1.0]
        policy = RestFramePolicy("synthetic_covariance_rank", 0.0, 1.0e-6)
        with self.assertRaisesRegex(ValueError, "collinear"):
            fit_support_frame(reference, current, policy=policy)

    def test_nonunique_reflected_fit_is_unresolved(self):
        """Reject an isotropic reflection that has no unique proper rigid fit."""
        reference = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
        current = reference * [-1.0, 1.0, 1.0]
        with self.assertRaisesRegex(ValueError, "nonunique"):
            fit_support_frame(reference, current, policy=FIXTURE_POLICY)

    def test_support_patch_ids_are_copied_at_initialization(self):
        """Keep material vertices fixed if a caller mutates its input list."""
        patch_ids = [0, 1, 2]
        scorer = RestScorer(
            [RestBody("body", np.ones(1))],
            [RestInterface("on_base", "body", "base", patch_ids)],
            {"body": [[0.0, 1.0, 0.0]], "base": PATCH},
            frame_policy=FIXTURE_POLICY,
            mode=RestMode.QUICK,
        )
        patch_ids.append(999)
        for step in range(1, 601):
            scorer.add_step(step, {"body": [[0.0, 1.0, 0.0]], "base": PATCH}, {"on_base": True})
        self.assertEqual(scorer.summarize()["status"], "quick_pass")

    def test_policy_has_no_implicit_tolerances(self):
        """Require explicit finite tolerances and a policy identity."""
        with self.assertRaises(TypeError):
            RestFramePolicy()
        with self.assertRaises(ValueError):
            RestFramePolicy("bad", -1.0, 0.0)

    def test_missing_suite_coverage_cannot_pass(self):
        """Reject a single passing scene as a complete twelve-scene suite."""
        scorer = make_scorer()
        add_trace(scorer, 600)
        report = summarize_rest_suite({"G01": scorer.summarize()}, mode=RestMode.QUICK)
        self.assertEqual(report["status"], "inputs_not_ready")
        self.assertIn("G02", report["missing_scene_ids"])

    def test_reference_half_step_keeps_one_second_motion_window(self):
        """Measure reference drift over 600 committed intervals without downsampling."""
        scorer = RestScorer.for_reference(
            [RestBody("body", np.ones(1))],
            [RestInterface("ground", "body", None, ())],
            {"body": [[0.0, 1.0, 0.0]]},
            frame_policy=FIXTURE_POLICY,
            mode=RestMode.QUICK,
            sample_rate_hz=600,
        )
        for step in range(1, 1201):
            scorer.add_step(step, {"body": [[step * 0.0002 / 600.0, 1.0, 0.0]]}, {"ground": True})
        report = scorer.summarize()
        gate = report["windows"]["settling_gate"]
        self.assertEqual(report["protocol_kind"], "reference")
        self.assertEqual(report["sample_rate_hz"], 600)
        self.assertEqual(gate["anchor_step"], 600)
        self.assertEqual(gate["completed_intervals"], 600)
        self.assertAlmostEqual(gate["travel_m"]["world:body"], 0.0002)
        self.assertEqual(report["status"], "quick_fail")

    def test_reference_half_step_allows_six_losses_and_fails_seven(self):
        """Keep the 10 ms allowance at the reference's refined time step."""
        for count, status in ((6, "quick_pass"), (7, "quick_fail")):
            with self.subTest(count=count):
                scorer = RestScorer.for_reference(
                    [RestBody("body", np.ones(1))],
                    [RestInterface("ground", "body", None, ())],
                    {"body": [[0.0, 1.0, 0.0]]},
                    frame_policy=FIXTURE_POLICY,
                    mode=RestMode.QUICK,
                    sample_rate_hz=600,
                )
                for step in range(1, 1201):
                    scorer.add_step(step, {"body": [[0.0, 1.0, 0.0]]}, {"ground": not 601 <= step <= 600 + count})
                report = scorer.summarize()
                self.assertEqual(report["status"], status)
                self.assertEqual(report["windows"]["settling_gate"]["support_loss_s"]["ground"], count / 600.0)

    def test_reference_half_step_full_boundaries_match_physical_time(self):
        """Anchor full reference rest at step 1200 and include step 7200."""
        scorer = RestScorer.for_reference(
            [RestBody("body", np.ones(1))],
            [RestInterface("ground", "body", None, ())],
            {"body": [[0.0, 1.0, 0.0]]},
            frame_policy=FIXTURE_POLICY,
            mode=RestMode.FULL,
            sample_rate_hz=600,
        )
        for step in range(1, 7201):
            x = 0.0001 if step >= 1200 else 0.0
            x += 0.001 if step == 7200 else 0.0
            scorer.add_step(step, {"body": [[x, 1.0, 0.0]]}, {"ground": step not in (1200, 7200)})
        report = scorer.summarize()
        self.assertEqual(report["status"], "full_pass")
        self.assertEqual(report["completed_time_s"], 12.0)
        self.assertEqual(report["windows"]["rest"]["anchor_step"], 1200)
        self.assertEqual(report["windows"]["rest"]["completed_intervals"], 6000)
        self.assertAlmostEqual(report["windows"]["rest"]["travel_m"]["world:body"], 0.001)
        self.assertEqual(report["windows"]["rest"]["support_loss_intervals"]["ground"], 1)

    def test_reference_constructor_rejects_unplanned_sample_rates(self):
        """Keep reference refinement separate from an arbitrary protocol override."""
        with self.assertRaisesRegex(ValueError, "300 or 600"):
            RestScorer.for_reference(
                [RestBody("body", np.ones(1))],
                [RestInterface("ground", "body", None, ())],
                {"body": [[0.0, 1.0, 0.0]]},
                frame_policy=FIXTURE_POLICY,
                mode=RestMode.QUICK,
                sample_rate_hz=100,
            )

    def test_suite_cannot_mix_nio_and_refined_reference_results(self):
        """Reject mixed sampling protocols despite passing per-scene status and cohort counts."""
        results = {}
        for index, scene_id in enumerate(f"{kind}{number:02d}" for kind in ("G", "O") for number in range(1, 7)):
            results[scene_id] = {
                "mode": "quick",
                "status": "quick_pass",
                "complete": True,
                "protocol_kind": "nio",
                "sample_rate_hz": 300,
                "body_count": 2 if index < 11 else 1,
                "interface_count": 2,
                "relative_trace_count": 1 if index < 10 else 0,
            }
        self.assertEqual(summarize_rest_suite(results, mode=RestMode.QUICK)["status"], "quick_pass")
        results["O06"]["protocol_kind"] = "reference"
        results["O06"]["sample_rate_hz"] = 600
        self.assertEqual(summarize_rest_suite(results, mode=RestMode.QUICK)["status"], "inputs_not_ready")


if __name__ == "__main__":
    unittest.main()
