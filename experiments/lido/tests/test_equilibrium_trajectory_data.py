# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check observed physical objectives and independent trajectory targets."""

import dataclasses
import importlib
import io
import unittest

import torch

from experiments.lido import contact, equilibrium_data, physics
from experiments.lido import hex as hx
from experiments.lido.step import Step


class TestTrajectoryData(unittest.TestCase):
    def module(self):
        try:
            return importlib.import_module("experiments.lido.equilibrium_trajectory_data")
        except ModuleNotFoundError:
            self.fail("The independent physical-trajectory data builder is missing")

    def observation(self):
        module = self.module()
        spec = equilibrium_data.EquilibriumSpec(seed=911001, beta=0.2)
        rest = equilibrium_data.generate_equilibrium(spec)
        batch, _target, _ = equilibrium_data.build_query(rest, Step(None), dtype=torch.float64)
        self.addCleanup(batch.release)
        batch.V[:, 0] = 1e-4
        batch.V[:, 1] = -2e-5
        batch.X_prev = batch.X - batch.V
        Step(None).prepare(batch, batch.active)
        batch.hist_grad.fill_(0.125)
        batch.hist_update.fill_(-0.25)
        batch.hist_valid.fill_(True)
        draw = dataclasses.asdict(spec) | {"start": "balanced", "roll": 0.0, "pitch": 0.0}
        return batch, module.capture_observation(batch, draw, split="train", driver="test", physical_step=2)

    def test_supported_start_uses_native_samples_and_keeps_rest_shape(self):
        """A corner-based placement would leave this tilted body unsupported."""
        module = self.module()
        spec = module.TrajectorySpec(seed=911002, cell_counts=(6, 4, 5), start="undeformed", roll=0.12)
        batch, initial = module.build_initial(spec, dtype=torch.float64, max_seconds=3)
        self.addCleanup(batch.release)
        self.assertEqual(batch.N, 210)
        gap = contact._geometry(batch, batch.X, batch.pairs)[3]
        self.assertGreater(int(((gap < 0.5) & batch.pairs.valid).sum()), 0)
        self.assertAlmostEqual(float(batch.X[batch.sample_corners].mean(1)[:, 1].min()), 0.4999, places=12)
        determinants = torch.linalg.det(hx.gauss_deformation(batch.X[batch.cells], batch.hc))
        torch.testing.assert_close(determinants, torch.ones_like(determinants), rtol=1e-12, atol=1e-12)
        self.assertTrue(torch.equal(batch.X, batch.X_prev))
        self.assertEqual(float(batch.V.norm()), 0.0)
        self.assertFalse(initial["static_stability_qualified"])

    def test_solver_keeps_physical_fields_and_certifies_fresh_native_force(self):
        """Changing Y or contact anchors to force acceptance must fail this test."""
        module = self.module()
        batch, _observation = self.observation()
        fixed = {name: getattr(batch, name).clone() for name in ("X", "X_prev", "V", "Y", "C_prev")}
        anchor = batch.pairs.anchor.clone()
        target, report = module.solve_native(batch, tolerance=1e-9, max_seconds=3)
        self.assertTrue(report["certified"], report)
        self.assertLess(float(physics.energy_and_grad(batch, target)[1].norm()), 1e-9)
        self.assertGreater(float((target - batch.Y).norm()), 1e-6)
        for name, expected in fixed.items():
            self.assertTrue(torch.equal(getattr(batch, name), expected), name)
        self.assertTrue(torch.equal(anchor, batch.pairs.anchor))
        self.assertTrue(report["physical_fields_unchanged"])
        _, failure = module.solve_native(batch, tolerance=1e-9, max_seconds=3, max_iterations=0, allow_gmres=False)
        self.assertFalse(failure["certified"])
        self.assertGreater(failure["residual"], failure["tolerance"])

    def test_predictor_restores_observed_history_and_serialized_objective(self):
        """Resetting X to target or clearing native predictor history is wrong."""
        module = self.module()
        original, observation = self.observation()
        record = module.solve_observation(observation, max_seconds=3)
        self.assertTrue(record["certificate"]["certified"])
        stream = io.BytesIO()
        torch.save(record, stream)
        stream.seek(0)
        restored = torch.load(stream, weights_only=False)
        batch, target, metadata = module.build_trajectory_query(
            restored, Step(None), dtype=torch.float64, query_kind="predictor", history=False
        )
        self.addCleanup(batch.release)
        for name in ("X", "X_prev", "V", "Y", "C_prev", "x", "hist_grad", "hist_update", "hist_valid"):
            self.assertTrue(torch.equal(getattr(batch, name), getattr(original, name)), name)
        self.assertFalse(torch.equal(batch.X, target))
        self.assertTrue(torch.equal(batch.pairs.anchor, original.pairs.anchor))
        self.assertEqual(metadata["history_source"], "observed_native_history")
        self.assertTrue(metadata["certified_float64"])

    def test_query_perturbation_keeps_fixed_objective_and_builds_consistent_history(self):
        """Changing physical X with candidate noise would invalidate the target."""
        module = self.module()
        _, observation = self.observation()
        record = module.solve_observation(observation, max_seconds=3)
        for mode in ("tangent", "rotation", "noise"):
            batch, target, metadata = module.build_trajectory_query(
                record,
                Step(None),
                dtype=torch.float64,
                query_kind="perturbed",
                perturbation_rms=1e-4,
                perturbation_mode=mode,
                seed=61,
                history=True,
            )
            try:
                self.assertAlmostEqual(float((batch.x - target).square().sum(-1).mean().sqrt()), 1e-4, places=10)
                self.assertTrue(torch.equal(batch.X, observation["physical_fields"]["X"]))
                self.assertTrue(torch.equal(batch.Y, observation["physical_fields"]["Y"]))
                self.assertTrue(batch.hist_valid.all())
                expected = hx.modes((batch.x - metadata["history_candidate"])[batch.cells], batch.hc)
                torch.testing.assert_close(batch.hist_update, expected, rtol=0, atol=0)
            finally:
                batch.release()

    def test_uncertified_or_corrupted_target_cannot_enter_training(self):
        """A saved success flag cannot override the fresh float64 certificate."""
        module = self.module()
        _, observation = self.observation()
        record = module.solve_observation(observation, max_seconds=3)
        record["target_positions"][:, 0] += 0.1
        with self.assertRaises(ValueError):
            module.build_trajectory_query(record, Step(None), dtype=torch.float64)
        record["certificate"]["certified"] = False
        with self.assertRaises(ValueError):
            module.build_trajectory_query(record, Step(None))

    def test_fixed_draws_keep_split_identity_and_geometry_material_bounds(self):
        """A shared source seed or a missing start regime leaks validation data."""
        module = self.module()
        train = module.draw_specs(16, seed=791017, split="train")
        heldout = module.draw_specs(4, seed=801017, split="heldout")
        self.assertEqual(train, module.draw_specs(16, seed=791017, split="train"))
        self.assertFalse({s["seed"] for s in train} & {s["seed"] for s in heldout})
        self.assertEqual(sum(s["start"] == "balanced" for s in train), 8)
        self.assertEqual(sum(s["start"] == "undeformed" for s in heldout), 2)
        balanced_shapes = {tuple(s["cell_counts"]) for s in train if s["start"] == "balanced"}
        undeformed_shapes = {tuple(s["cell_counts"]) for s in train if s["start"] == "undeformed"}
        self.assertTrue(balanced_shapes & undeformed_shapes)
        for spec in train + heldout:
            cells = int(torch.tensor(spec["cell_counts"]).prod())
            self.assertGreaterEqual(cells, 80)
            self.assertLessEqual(cells, 400)
            self.assertGreaterEqual(spec["E"], 1e4)
            self.assertLessEqual(spec["E"], 1e7)
            self.assertGreaterEqual(spec["kappa"], 10)
            self.assertLessEqual(spec["kappa"], 1000)

    def test_float32_prepared_inputs_are_promoted_without_recomputation(self):
        """Float64 prepare must not replace the captured translation inputs."""
        module = self.module()
        spec = module.TrajectorySpec(seed=911004, cell_counts=(2, 1, 2), yaw=0.31)
        original, _ = module.build_initial(spec, dtype=torch.float32)
        self.addCleanup(original.release)
        original.X += torch.tensor([12.345, 0.0, -23.456])
        original.X_prev = original.X.clone()
        original.V[:, 0] = 1.234e-4
        Step(None).prepare(original, original.active)
        record = module.capture_observation(original, spec, split="train", driver="test", physical_step=2)
        restored = module._restore(record, Step(None), "cpu", torch.float64)
        self.addCleanup(restored.release)
        for name in ("m_Y", "m_prev", "R_ref", "c_n", "cdot_n"):
            self.assertTrue(torch.equal(getattr(restored, name), getattr(original, name).double()), name)
        self.assertTrue(torch.equal(restored.hc.Gq, original.hc.Gq.double()))

    def test_float32_actual_network_query_replays_observed_snapshot(self):
        """A target certificate alone cannot catch a translation-input mismatch."""
        from experiments.lido.network import Net

        module = self.module()
        prior_deterministic = physics.DETERMINISTIC
        self.addCleanup(setattr, physics, "DETERMINISTIC", prior_deterministic)
        physics.DETERMINISTIC = True
        torch.manual_seed(911005)
        net = Net(
            learned_translation=True,
            translation_mode="lognorm",
            global_norm_source="translation",
            correction_direction="global_norm",
        )
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.add_(0.02 * torch.randn_like(parameter))
        step = Step(net, translation="learned", translation_cells="all", noise_prob=0.0)
        spec = module.TrajectorySpec(seed=911006, cell_counts=(2, 1, 2), yaw=0.37)
        original, _ = module.build_initial(spec, dtype=torch.float32)
        self.addCleanup(original.release)
        original.V[:, 0] = 2e-4
        original.X_prev = original.X - original.V
        step.prepare(original, original.active)
        with torch.no_grad():
            first = step.query(original)
            step.commit(original, first)
        record = module.capture_observation(original, spec, split="train", driver="test", physical_step=2)
        self.assertTrue(record["physics_policy"]["deterministic"])
        restored = module._restore(record, step, "cpu", torch.float32)
        self.addCleanup(restored.release)
        torch.testing.assert_close(restored.E, original.E, rtol=0, atol=0)
        torch.testing.assert_close(restored.gX, original.gX, rtol=0, atol=0)
        restored.E, restored.gX = physics.energy_and_grad(restored, restored.x)
        torch.testing.assert_close(restored.E, original.E, rtol=0, atol=0)
        torch.testing.assert_close(restored.gX, original.gX, rtol=0, atol=0)
        with torch.no_grad():
            expected, actual = step.query(original), step.query(restored)
        for name in ("proposed_modes", "centroid_target", "cand_after", "gX_after", "E_after"):
            torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0, msg=name)
        with torch.no_grad():
            replay = module._replay_check(step, original, record, expected)
        self.assertTrue(replay["exact_replay"], replay)
        self.assertTrue(replay["features_equal"], replay)
        corrupted = dict(record)
        corrupted["observed_native"] = dict(record["observed_native"])
        corrupted["observed_native"]["energy"] = record["observed_native"]["energy"] + 1e-7
        with torch.no_grad():
            replay = module._replay_check(step, original, corrupted, expected)
        self.assertFalse(replay["exact_replay"])
        physics.DETERMINISTIC = False
        with self.assertRaisesRegex(ValueError, "physics policy"):
            module._restore(record, step, "cpu", torch.float32)
        self.assertFalse(physics.DETERMINISTIC)

    def test_failed_and_unobserved_targets_remain_in_manifest(self):
        """Filtering the training list must not erase failed planned objectives."""
        module = self.module()
        _, observation = self.observation()
        accepted = module.solve_observation(observation, max_seconds=3)
        rejected = copy_record = dict(observation)
        copy_record["id"] = "train:failed"
        rejected["certificate"] = {"certified": False, "reason": "time_limit"}
        plan = {
            "planned_objectives": [
                {"id": accepted["id"], "split": "train"},
                {"id": "train:failed", "split": "train"},
                {"id": "heldout:unobserved", "split": "heldout"},
            ]
        }
        dataset = module.assemble_dataset(
            plan,
            [accepted, rejected],
            collection_failures=[{"id": "heldout:unobserved", "reason": "initial_solve_failed"}],
        )
        self.assertEqual(len(dataset["train"]), 1)
        self.assertEqual(len(dataset["heldout"]), 0)
        self.assertEqual(len(dataset["rejected"]), 2)
        self.assertEqual(dataset["manifest"]["planned_count"], 3)
        self.assertEqual(dataset["manifest"]["accepted_count"], 1)

    def test_native_commit_rejection_and_inverted_proposals_are_reported(self):
        """The collector must keep raw invalid proposals and native decisions."""
        from types import SimpleNamespace

        module = self.module()
        batch, _ = self.observation()
        prior = batch.x.clone()
        candidate = prior.clone()
        candidate[:, 0] *= -1
        output = SimpleNamespace(
            cand_after=candidate,
            E_after=torch.full_like(batch.E, float("nan")),
            gX_after=batch.gX.clone(),
            proposed_modes=torch.zeros_like(batch.hist_update),
            centroid_target=physics.centroid(batch, candidate),
            scene_accepted=None,
            rejected_nonfinite=False,
            g_world=batch.hist_grad,
            dm_world=batch.hist_update,
            inverted=torch.zeros_like(batch.E),
        )
        row = module._commit_trace(Step(None), batch, output)
        self.assertFalse(row["proposal_finite"])
        self.assertGreater(row["raw_inverted_gauss_points"], 0)
        self.assertEqual(row["native_rejected_delta"], 1)
        self.assertTrue(row["committed_unchanged"])
        self.assertTrue(torch.equal(batch.x, prior))

    def test_numerical_replay_bound_uses_repeat_and_fixed_absolute_cap(self):
        module = self.module()
        reference = torch.zeros(3, dtype=torch.float32)
        eps = torch.finfo(reference.dtype).eps
        repeats = [reference + 2 * eps, reference + 4 * eps]
        accepted = module._bounded_difference(reference, reference + 5 * eps, repeats, kind="position")
        self.assertTrue(accepted["accepted"], accepted)
        rejected = module._bounded_difference(reference, reference + 7 * eps, repeats, kind="position")
        self.assertFalse(rejected["accepted"], rejected)
        unstable = module._bounded_difference(reference, reference, [reference + 10 * eps], kind="position")
        self.assertFalse(unstable["accepted"], unstable)
        near_zero = module._bounded_difference(reference, reference + 1e-8, [reference], kind="derived")
        self.assertFalse(near_zero["accepted"], near_zero)


if __name__ == "__main__":
    unittest.main()
