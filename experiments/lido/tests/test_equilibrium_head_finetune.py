# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Preserve fixed features and strong active targets during head fine-tuning."""

import copy
import inspect
import json
import math
import unittest
from dataclasses import replace

import torch

from experiments.lido import equilibrium_finetune as ft
from experiments.lido import hex as hx
from experiments.lido import physics
from experiments.lido.equilibrium_data import EquilibriumSpec, build_query, generate_equilibrium
from experiments.lido.network import Net
from experiments.lido.step import Step


class TestEquilibriumHeadFinetune(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.old_threads)
        torch.manual_seed(709)

    def network(self):
        net = Net(
            width=24,
            heads=2,
            edge_hidden=8,
            contact_width=8,
            translation_slots=2,
            translation_layers=1,
            learned_translation=True,
            translation_mode="lognorm",
            global_norm_source="translation",
            correction_direction="global_norm",
        )
        with torch.no_grad():
            net.correction_head.weight.normal_(std=0.01)
            net.translation.head.bias.copy_(torch.tensor([0.4, 0.1, -0.2, -9.0, -9.0]))
        return net

    def query(self, net, kind="free"):
        step = Step(net, translation="learned", translation_cells="all", noise_prob=0)
        record = generate_equilibrium(EquilibriumSpec(seed=709, kind=kind, cell_counts=(1, 1, 1)))
        batch, target, _ = build_query(record, step, dtype=torch.float32)
        self.addCleanup(batch.release)
        return step, batch, target

    def test_only_output_heads_change_after_native_chain_update(self):
        # A missing freeze, or an optimizer over the wrong parameters, changes fixed feature bytes.
        self.assertTrue(callable(getattr(ft, "configure_trainable_parameters", None)))
        net = self.network()
        frozen = ft.configure_trainable_parameters(net, head_only=True)
        before = {name: value.detach().clone() for name, value in net.named_parameters()}
        optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-4, weight_decay=0)
        step, batch, target = self.query(net)
        ft.train_supervised_chain(step, batch, target, floor=1e-6, queries=8, fixed_scale=True)
        self.assertTrue(batch.hist_valid.all())
        self.assertTrue(torch.isfinite(batch.E).all())
        optimizer.step()
        ft.assert_frozen_parameters(net, frozen)
        for prefix in ("correction_head.", "translation.head."):
            self.assertTrue(
                any(
                    not torch.equal(value, before[name])
                    for name, value in net.named_parameters()
                    if name.startswith(prefix)
                )
            )
        for name, value in net.named_parameters():
            if not name.startswith(("correction_head.", "translation.head.")):
                self.assertTrue(torch.equal(value, before[name]), name)

    def test_frozen_parameter_check_detects_a_changed_feature(self):
        self.assertTrue(callable(getattr(ft, "configure_trainable_parameters", None)))
        net = self.network()
        frozen = ft.configure_trainable_parameters(net, head_only=True)
        with torch.no_grad():
            net.node_encoder[0].weight[0, 0] += 1
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            ft.assert_frozen_parameters(net, frozen)

    def test_frozen_state_check_detects_signed_zero_and_buffer_changes(self):
        net = self.network()
        with torch.no_grad():
            net.node_encoder[0].bias[0] = 0.0
        frozen = ft.configure_trainable_parameters(net, head_only=True)
        with torch.no_grad():
            net.node_encoder[0].bias[0] = -0.0
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            ft.assert_frozen_parameters(net, frozen)
        with torch.no_grad():
            net.node_encoder[0].bias[0] = 0.0
            net.step_cap.add_(0.01)
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            ft.assert_frozen_parameters(net, frozen)

    def test_translation_scale_ignores_large_teacher_shape_motion(self):
        # A common nodal scale would hide this one-floor centroid error behind the large shape target.
        net = self.network()
        step, batch, _ = self.query(net)
        output = step.query(batch)
        center = physics.centroid(batch, batch.x)
        teacher = replace(output, centroid_target=center, proposed_modes=torch.ones_like(output.proposed_modes))
        target = batch.x.detach() + torch.arange(batch.x.numel()).reshape_as(batch.x) * 0.01
        actual = replace(output, centroid_target=center + torch.tensor([[1e-4, 0, 0]]))
        self.assertIn("per_term", inspect.signature(ft.supervised_loss).parameters)
        terms = ft.supervised_loss(batch, actual, target, floor=1e-4, teacher=teacher, per_term=True)
        self.assertAlmostEqual(float(terms["translation"]), math.log(2), places=3)

    def test_fixed_chain_scale_does_not_expand_after_student_motion(self):
        # Recomputing the scale from the new candidate would weaken the second loss.
        net = self.network()
        step, batch, target = self.query(net)
        self.assertIn("fixed_scale", inspect.signature(ft.train_supervised_chain).parameters)
        _, _, chain = ft.train_supervised_chain(step, batch, target, floor=1e-6, queries=2, fixed_scale=True)
        self.assertGreater(chain[0]["error_rms_cells_by_body"][0], 1e-6)
        self.assertEqual(chain[0]["scale2_by_body"], chain[1]["scale2_by_body"])
        self.assertAlmostEqual(chain[1]["scale2_by_body"][0], 1e-12, delta=1e-18)
        self.assertGreater(chain[1]["loss"], 1.0)

    def test_student_replay_commits_student_state_and_advances_pins(self):
        # Committing the teacher reference would erase the student trajectory.
        self.assertIn("driver", inspect.signature(ft.ActiveReplay).parameters)
        net = self.network()
        teacher_net = copy.deepcopy(net)
        with torch.no_grad():
            teacher_net.correction_head.weight.zero_()
        student, batch, _ = self.query(net, kind="pinned")
        teacher = Step(teacher_net, translation="learned", translation_cells="all", noise_prob=0)
        batch.set_pinning(
            0, {"kind": "translate", "direction": [1, 0, 0], "amplitude": 1.0, "duration": 10}, offset=[-0.5, 1, -0.5]
        )
        expected_pin, expected_velocity = batch.prescribed(1)
        replay = ft.ActiveReplay.__new__(ft.ActiveReplay)
        replay.teacher, replay.driver, replay.batch, replay.queries = teacher, student, batch, 7
        with torch.no_grad():
            teacher_output = teacher.query(batch)
            student_output = student.query(batch)
            expected = student_output.cand_after.clone()
            self.assertFalse(torch.equal(expected[~batch.pinned], teacher_output.cand_after[~batch.pinned]))
            replay.commit(student_output)
        torch.testing.assert_close(batch.X[~batch.pinned], expected[~batch.pinned], rtol=0, atol=0)
        torch.testing.assert_close(batch.X[batch.pinned], expected_pin[batch.pinned], rtol=0, atol=0)
        torch.testing.assert_close(batch.V[batch.pinned], expected_velocity[batch.pinned], rtol=0, atol=0)
        self.assertEqual(int(batch.manip_step[0]), 1)

    def test_active_teacher_failure_is_retained(self):
        net = self.network()
        teacher, batch, _ = self.query(net)
        with torch.no_grad():
            net.correction_head.weight.fill_(float("nan"))
        replay = ft.ActiveReplay.__new__(ft.ActiveReplay)
        replay.teacher, replay.batch, replay.queries = teacher, batch, 1
        with self.assertRaisesRegex(RuntimeError, "nonfinite active replay teacher"):
            replay.next()
        self.assertFalse(replay.last_teacher_diagnostics["finite"])
        self.assertIs(replay.batch, batch)
        self.assertEqual(replay.queries, 1)

    def test_proposal_inversion_is_distinct_from_current_candidate(self):
        net = self.network()
        step, batch, _ = self.query(net)
        output = step.query(batch)
        reflected = batch.x.detach().clone()
        reflected[:, 0].neg_()
        diagnostic = ft.proposal_diagnostics(batch, replace(output, cand_after=reflected))
        self.assertEqual(diagnostic["current_inverted_by_body"], [0.0])
        self.assertEqual(diagnostic["postproposal_center_inverted_by_body"], [1.0])

    def test_positive_center_cannot_hide_negative_gauss_determinant(self):
        net = self.network()
        step, batch, _ = self.query(net)
        output = step.query(batch)
        warped = batch.x.detach().clone()
        warped[0, 0] += 3.0
        gauss = torch.linalg.det(hx.gauss_deformation(warped[batch.cells], batch.hc))
        diagnostic = ft.proposal_diagnostics(batch, replace(output, cand_after=warped))
        self.assertEqual(diagnostic["postproposal_center_inverted_by_body"], [0.0])
        self.assertLess(float(gauss.min()), 0.0)
        self.assertEqual(diagnostic["postproposal_gauss_inverted_cells_by_body"], [1])
        self.assertEqual(diagnostic["postproposal_gauss_inverted_points_by_body"], [(gauss <= 0).sum().item()])
        self.assertAlmostEqual(diagnostic["postproposal_gauss_min_determinant_by_body"][0], float(gauss.min()))

    def test_later_nonfinite_chain_keeps_source_and_completed_prefix(self):
        class FailsSecondQuery(Step):
            calls = 0

            def query(self, batch):
                self.calls += 1
                if self.calls == 2:
                    with torch.no_grad():
                        self.net.correction_head.weight.fill_(float("nan"))
                return super().query(batch)

        net = self.network()
        original, batch, target = self.query(net)
        step = FailsSecondQuery(
            net, fusion=original.fusion, translation="learned", translation_cells="all", noise_prob=0
        )
        source = {"population": "mixed", "seed": 81, "source_draw_id": "test-only-draw"}
        self.assertIn("source_metadata", inspect.signature(ft.train_supervised_chain).parameters)
        with self.assertRaises(RuntimeError) as caught:
            ft.train_supervised_chain(
                step, batch, target, floor=1e-6, queries=3, fixed_scale=True, source_metadata=source
            )
        detail = caught.exception.details
        self.assertEqual(detail["source_query"], source)
        self.assertEqual(len(detail["completed_prefix"]), 1)
        self.assertEqual(detail["completed_prefix"][0]["query"], 1)
        self.assertEqual(detail["failed_query"]["query"], 2)
        self.assertFalse(detail["failed_query"]["proposal"]["finite"])
        self.assertEqual(detail["planned_queries"], 3)
        self.assertTrue(batch.hist_valid.all())
        saved = json.loads(json.dumps(ft._encode(detail), allow_nan=False))
        self.assertEqual(saved["source_query"], source)
        self.assertEqual(saved["failed_query"]["query"], 2)


if __name__ == "__main__":
    unittest.main()
