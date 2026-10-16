# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise C0 physical translation with small CPU development fixtures."""

import math
import unittest
from unittest.mock import patch

import torch

from experiments.lido import contact, physics
from experiments.lido.config import TrainConfig
from experiments.lido.fusion import Fusion
from experiments.lido.network import Net
from experiments.lido.step import Step, translation_options, translation_residual
from experiments.lido.tests.test_body_contact import two_boxes
from experiments.lido.tests.test_free_body import free_batch
from experiments.lido.tests.test_pinned_bodies_v5 import hanging_and_falling


def learned_net(*, shape=False, norm=0.02):
    """Use real learned modules with a known nonzero translation proposal."""
    torch.manual_seed(173)
    config = TrainConfig(
        hidden_dim=24,
        edge_hidden_dim=12,
        num_heads=2,
        contact_hidden_dim=8,
        correction_direction="global_norm",
        global_norm_source="translation",
        learned_translation=True,
        translation_slots=2,
        translation_layers=1,
        translation_mode="lognorm",
        translation_cells="all",
    )
    net = Net.from_config(config).double().eval()
    with torch.no_grad():
        net.translation.head.bias[:] = torch.tensor([1.0, 0.0, 0.0, math.log(0.2), math.log(norm)])
        if shape:
            torch.nn.init.normal_(net.correction_head.weight, std=0.1)
    return net, config


def correction_step(*, shape=False, norm=0.02, enabled=True):
    """Enable only the C0 runtime option, without changing saved architecture."""
    net, config = learned_net(shape=shape, norm=norm)
    step = Step(net, Fusion(), **translation_options(config, physical_translation_correction=enabled))
    return step


def prepare(step, batch):
    """Prepare every body in the development batch once."""
    step.prepare(batch, torch.ones(batch.O, dtype=torch.bool))


class TestRestContactTranslation(unittest.TestCase):
    def test_zero_residual_rejects_learned_ghost_shift(self):
        """Leave a stationary force-free body fixed despite a nonzero learned target."""
        _, batch = free_batch(0.0, None)
        batch.material.g.zero_()
        step = correction_step()
        prepare(step, batch)
        before = batch.x.clone()
        with torch.no_grad():
            result = step.query(batch)
        torch.testing.assert_close(result.cand_after, before, rtol=0.0, atol=1.0e-12)
        self.assertGreater(float(step.last_diagnostics["learned_translation"].norm()), 0.1)
        torch.testing.assert_close(step.last_diagnostics["physical_correction"], torch.zeros(1, 3).double())
        self.assertEqual(step.translation_mode, "lognorm")
        self.assertEqual(step.net.global_norm_source, "translation")

    def test_free_fall_keeps_inertia_across_physical_steps(self):
        """Keep gravity and initial momentum through repeated eight-query steps."""
        _, batch = free_batch(0.0, None)
        batch.V[:, 0] = 0.03
        step = correction_step()
        initial = physics.centroid(batch, batch.X).clone()
        velocity = physics.centroid(batch, batch.V).clone()
        gravity = batch.material.g.clone()
        prepare(step, batch)
        with torch.no_grad():
            for number in range(1, 5):
                for _ in range(8):
                    step.commit(batch, step.query(batch))
                expected = initial + number * velocity + number * (number + 1) / 2 * gravity
                torch.testing.assert_close(physics.centroid(batch, batch.x), expected, rtol=0.0, atol=1.0e-11)
                step.advance(batch, torch.ones(batch.O, dtype=torch.bool))

    def test_loaded_contact_reduces_physical_residual(self):
        """Solve normal contact on the current shape without the learned sideways shift."""
        _, batch = free_batch(20.0, -0.4)
        step = correction_step()
        prepare(step, batch)
        with torch.no_grad():
            result = step.query(batch)
        diagnostics = step.last_diagnostics
        before = diagnostics["residual_after_shape"].norm()
        after = diagnostics["residual_after_correction"].norm()
        self.assertGreater(float(before), 1.0e-4)
        self.assertLess(float(after), float(before) * 1.0e-8)
        self.assertGreater(float(diagnostics["physical_correction"][0, 1]), 0.0)
        self.assertLess(float(diagnostics["physical_correction"][0, 0].abs()), 1.0e-12)
        torch.testing.assert_close(
            translation_residual(batch, result.cand_after), diagnostics["residual_after_correction"]
        )

    def test_coupled_contact_preserves_total_momentum(self):
        """Solve both unequal masses jointly and reduce the coupled residual."""
        batch = two_boxes(sides=((2, 2, 2), (1, 1, 1)), gap=0.4, beta=0.0, mu_f=0.0)
        batch.material.g.zero_()
        step = correction_step()
        prepare(step, batch)
        with torch.no_grad():
            step.query(batch)
        diagnostics = step.last_diagnostics
        correction = diagnostics["physical_correction"]
        self.assertLess(float(correction[0, 1]), 0.0)
        self.assertGreater(float(correction[1, 1]), 0.0)
        total = (physics.total_mass(batch)[:, None] * correction).sum(0)
        torch.testing.assert_close(total, torch.zeros(3).double(), rtol=0.0, atol=1.0e-10)
        self.assertLess(
            float(diagnostics["residual_after_correction"].norm()),
            float(diagnostics["residual_after_shape"].norm()) * 1.0e-8,
        )

    def test_shape_and_learned_norm_survive_translation_replacement(self):
        """Preserve the nonzero fused shape field and the translation head's norm."""
        results = []
        for enabled in (False, True):
            _, batch = free_batch(0.0, None)
            step = correction_step(shape=True, norm=0.037, enabled=enabled)
            prepare(step, batch)
            with torch.no_grad():
                result = step.query(batch)
            results.append(result)
        self.assertGreater(float(results[0].dm_world.norm()), 0.0)
        torch.testing.assert_close(results[0].step, results[1].step, rtol=0.0, atol=0.0)
        torch.testing.assert_close(results[1].step, torch.full_like(results[1].step, 0.037), rtol=1.0e-7, atol=0.0)
        torch.testing.assert_close(results[0].dm_world, results[1].dm_world, rtol=1.0e-9, atol=1.0e-12)

    def test_query_evaluates_translation_after_shape_fusion(self):
        """Use the shaped candidate's residual in the physical correction."""
        _, batch = free_batch(20.0, -0.4)
        step = correction_step(shape=True, norm=0.03)
        prepare(step, batch)
        with torch.no_grad():
            result = step.query(batch)
        diagnostics = step.last_diagnostics
        shaped = result.cand_after - diagnostics["physical_correction"][batch.corner_obj]
        torch.testing.assert_close(
            physics.centroid(batch, shaped), physics.centroid(batch, batch.x), rtol=0, atol=1.0e-12
        )
        torch.testing.assert_close(translation_residual(batch, shaped), diagnostics["residual_after_shape"])
        self.assertGreater(
            float((diagnostics["residual_before_query"] - diagnostics["residual_after_shape"]).norm()), 1.0e-5
        )

    def test_held_pins_remain_exact(self):
        """Keep held node positions exact with a nonzero learned shape update."""
        batch, _ = hanging_and_falling()
        step = correction_step(shape=True)
        prepare(step, batch)
        with torch.no_grad():
            result = step.query(batch)
            step.commit(batch, result)
        self.assertTrue(torch.equal(result.cand_after[batch.pinned], batch.X[batch.pinned]))
        self.assertTrue(torch.equal(batch.x[batch.pinned], batch.X[batch.pinned]))
        self.assertTrue(torch.equal(step.last_diagnostics["physical_correction"][0], torch.zeros(3).double()))

    def test_real_sliding_momentum_is_not_locked(self):
        """Retain horizontal motion on a loaded frictionless support."""
        _, batch = free_batch(20.0, -0.4)
        batch.V[:, 0] = 0.1
        start = physics.centroid(batch, batch.X).clone()
        step = correction_step()
        prepare(step, batch)
        with torch.no_grad():
            result = step.query(batch)
        movement = physics.centroid(batch, result.cand_after) - start
        self.assertAlmostEqual(float(movement[0, 0]), 0.1, places=11)

    def test_default_off_matches_explicit_off_bitwise(self):
        """Leave the baseline query unchanged when C0 is disabled."""
        results = []
        for explicit in (False, True):
            net, config = learned_net(shape=True)
            options = translation_options(config)
            if explicit:
                options["physical_translation_correction"] = False
            step = Step(net, Fusion(), **options)
            _, batch = free_batch(20.0, -0.4)
            prepare(step, batch)
            with torch.no_grad():
                results.append(step.query(batch))
        for name in ("cand_after", "E_after", "gX_after", "dm_world", "step"):
            self.assertTrue(torch.equal(getattr(results[0], name), getattr(results[1], name)), name)

    def test_query_keeps_pairs_anchors_and_one_network_call(self):
        """Re-evaluate pair geometry without redetection or another network pass."""
        _, batch = free_batch(20.0, -0.4)
        step = correction_step(shape=True)
        prepare(step, batch)
        pairs, anchor = batch.pairs, batch.pairs.anchor.clone()
        calls = []
        handle = step.net.register_forward_hook(lambda *_: calls.append("network"))
        translation_handle = step.net.translation.register_forward_hook(lambda *_: calls.append("translation"))
        try:
            with torch.no_grad():
                step.query(batch)
        finally:
            handle.remove()
            translation_handle.remove()
        self.assertEqual(calls, ["network", "translation"])
        self.assertIs(batch.pairs, pairs)
        self.assertTrue(torch.equal(batch.pairs.anchor, anchor))
        self.assertEqual(step.last_diagnostics["translation_step_max"], 1.0)
        self.assertTrue(
            (step.last_diagnostics["physical_correction_norm"] <= step.last_diagnostics["effective_trust_bound"]).all()
        )

    def test_diagnostics_reuse_each_contact_force_evaluation(self):
        """Avoid repeated force passes at the same query state just for logging."""
        _, batch = free_batch(20.0, -0.4)
        self.addCleanup(batch.release)
        step = correction_step(shape=True)
        prepare(step, batch)
        force_states = []
        native_force = contact.contact_force

        def record_force(batch, x):
            force_states.append(x.detach().clone())
            return native_force(batch, x)

        with torch.no_grad(), patch.object(contact, "contact_force", side_effect=record_force):
            result = step.query(batch)
        # The input, shaped proposal, and corrected proposal are distinct.
        # A diagnostic must reuse the force already evaluated at that state.
        for index, current in enumerate(force_states):
            self.assertFalse(any(torch.equal(current, prior) for prior in force_states[:index]))
        self.assertEqual(len(force_states), 3)
        for key, state in zip(
            ("residual_before_query", "residual_after_shape", "residual_after_correction"), force_states, strict=True
        ):
            torch.testing.assert_close(step.last_diagnostics[key], translation_residual(batch, state), rtol=0, atol=0)
        torch.testing.assert_close(result.cand_after, force_states[-1], rtol=0, atol=0)

    def test_target_helpers_preserve_last_query_diagnostics(self):
        """A standalone target calculation must not mix states in the query record."""
        _, batch = free_batch(20.0, -0.4)
        self.addCleanup(batch.release)
        step = correction_step(shape=True)
        prepare(step, batch)
        network_outputs = []
        handle = step.net.register_forward_hook(lambda _module, _inputs, output: network_outputs.append(output))
        try:
            with torch.no_grad():
                step.query(batch)
        finally:
            handle.remove()
        saved = {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in step.last_diagnostics.items()
        }
        shifted = batch.x + torch.tensor([0.3, 0.2, 0.0], dtype=batch.x.dtype)
        for name, arguments in (
            ("centroid_target", (batch, shifted)),
            ("learned_centroid_target", (batch, shifted, network_outputs[0])),
        ):
            with self.subTest(helper=name), torch.no_grad():
                getattr(step, name)(*arguments)
                self.assertEqual(step.last_diagnostics.keys(), saved.keys())
                for key, expected in saved.items():
                    if isinstance(expected, torch.Tensor):
                        torch.testing.assert_close(step.last_diagnostics[key], expected, rtol=0, atol=0)
                    else:
                        self.assertEqual(step.last_diagnostics[key], expected)

    def test_large_residual_obeys_existing_motion_bound(self):
        """Keep the one-cell base bound and its existing inertial-motion increase."""
        for velocity, expected_bound in ((0.0, 1.0), (1.0, 2.0)):
            with self.subTest(velocity=velocity):
                _, batch = free_batch(0.0, None)
                batch.material.g.zero_()
                batch.V[:, 0] = velocity
                step = correction_step()
                prepare(step, batch)
                batch.x[:, 0] += 4.0
                batch.E, batch.gX = physics.energy_and_grad(batch, batch.x)
                with torch.no_grad():
                    step.query(batch)
                diagnostics = step.last_diagnostics
                self.assertEqual(float(diagnostics["effective_trust_bound"][0]), expected_bound)
                self.assertAlmostEqual(float(diagnostics["physical_correction"][0, 0]), -expected_bound, places=12)
                self.assertGreater(float(diagnostics["residual_after_correction"].norm()), 0.0)

    def test_disabled_query_clears_previous_diagnostics(self):
        """Do not report an earlier C0 query after the runtime switch is disabled."""
        _, batch = free_batch(0.0, None)
        step = correction_step()
        prepare(step, batch)
        with torch.no_grad():
            step.query(batch)
            self.assertIn("physical_correction", step.last_diagnostics)
            step.physical_translation_correction = False
            step.query(batch)
        self.assertEqual(step.last_diagnostics, {})

    def test_requires_learned_translation(self):
        """Reject a C0 setup that would replace the learned network contract."""
        net, _ = learned_net()
        with self.assertRaisesRegex(ValueError, 'needs translation="learned"'):
            Step(net, physical_translation_correction=True)


if __name__ == "__main__":
    unittest.main()
