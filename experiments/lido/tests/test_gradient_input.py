# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Physical meaning and persistence of the gradient supplied to the local network."""

import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.lido import physics
from experiments.lido.config import TrainConfig
from experiments.lido.fusion import Fusion
from experiments.lido.network import Net
from experiments.lido.rollout import load_network
from experiments.lido.step import Step
from experiments.lido.tests.test_step import make, rotate_batch
from experiments.lido.train import save_checkpoint, train
from experiments.lido.validation import local_objective


class TestGradientInput(unittest.TestCase):
    def setUp(self):
        """Keep the small CPU cases inexpensive."""
        torch.set_num_threads(1)

    def test_local_gradient_matches_physical_directional_derivative(self):
        """Match local corner motion, including the factor and pin mask."""
        grid, batch, old_step, _ = make(O=1, dtype=torch.float64)
        old_step.net.gradient_input = "local"
        step = Step(old_step.net)
        result = step.query(batch).g_world
        # Explicit inverse basis, independent of P_modes: corner order is z fastest.
        signs = torch.tensor(
            [[x, y, z, x * y, x * z, y * z, x * y * z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)],
            dtype=torch.float64,
        )
        for cell in (0, grid.C - 1):
            direction = torch.randn(7, 3, dtype=torch.float64)
            dx = torch.zeros_like(batch.x)
            dx[batch.cells[cell]] = 0.5 * signs @ direction
            dx[batch.pinned] = 0
            eps = 1e-6
            finite_difference = (
                physics.energy(batch, batch.x + eps * dx).sum() - physics.energy(batch, batch.x - eps * dx).sum()
            ) / (2 * eps)
            torch.testing.assert_close((result[cell] * direction).sum(), finite_difference, rtol=2e-6, atol=1e-8)

    def test_local_input_skips_solve_and_updates_history(self):
        """Keep local gradients detached and store the same meaning for the next query."""
        _, batch, original, _ = make(O=1)
        original.net.gradient_input = "local"
        step = Step(original.net)
        # Only forbid the input projection. Linear reconstruction remains real and required.
        with patch.object(Fusion, "project_gradient", side_effect=AssertionError("unexpected input solve")):
            out = step.query(batch)
            self.assertFalse(out.g_world.requires_grad)
            loss = local_objective(out.E_after, out.E_before, batch.material.floor).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(original.net.correction_head.weight.grad).all())
            step.commit(batch, out)
            torch.testing.assert_close(batch.hist_grad, out.g_world)
            self.assertTrue(torch.isfinite(step.query(batch).cand_after).all())

    def test_checkpoint_preserves_input_scheme(self):
        """Restore both schemes without changing parameter shapes or predictions."""
        _, batch, _, _ = make(O=1)
        states = []
        for scheme in ("fusion", "local"):
            cfg = TrainConfig(gradient_input=scheme, edge_module="a02")
            torch.manual_seed(13)
            net = Net.from_config(cfg)
            with torch.no_grad():
                for p in net.parameters():
                    p.add_(0.01 * torch.randn_like(p))
            states.append(net.state_dict())
            opt = torch.optim.AdamW(net.parameters())
            with tempfile.TemporaryDirectory() as folder:
                checkpoint = Path(folder) / "latest.pt"
                save_checkpoint(checkpoint, net, opt, 1, 1, None, cfg)
                loaded, saved = load_network(str(checkpoint))
                self.assertEqual(saved.gradient_input, scheme)
                torch.testing.assert_close(Step(loaded).query(batch).cand_after, Step(net).query(batch).cand_after)
                if scheme == "fusion":
                    wrong = dataclasses.replace(cfg, gradient_input="local", device="cpu", max_epochs=0)
                    with self.assertRaisesRegex(ValueError, "gradient_input.*init-from"):
                        train(wrong, folder, resume=str(checkpoint))
                    # Old checkpoints without the field retain the original projection.
                    ck = torch.load(checkpoint, weights_only=False)
                    del ck["config"]["gradient_input"]
                    legacy, legacy_cfg = load_network(ck)
                    self.assertEqual(legacy_cfg.gradient_input, "fusion")
                    torch.testing.assert_close(Step(legacy).query(batch).g_world, Step(net).query(batch).g_world)
        for key in states[0]:
            torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)

    def test_invalid_scheme_is_rejected(self):
        """Reject typos instead of silently using the global projection."""
        with self.assertRaisesRegex(ValueError, "gradient_input"):
            TrainConfig(gradient_input="typo")

    def test_local_query_rotates_with_scene(self):
        """Preserve rigid-frame behavior through features and linear reconstruction."""
        _, batch, step, _ = make(dtype=torch.float64, net_kwargs={"gradient_input": "local"})
        out = step.query(batch)
        q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
        q *= torch.sign(torch.det(q))
        t = torch.tensor([0.3, -0.2, 0.7], dtype=torch.float64)
        _, rotated, step2, _ = make(dtype=torch.float64, net_kwargs={"gradient_input": "local"})
        step2.net.load_state_dict(step.net.state_dict())
        rotate_batch(rotated, q, t)
        rotated.material.g = rotated.material.g @ q.T
        step2.prepare(rotated, torch.ones(rotated.O, dtype=torch.bool))
        rotated.x = batch.x @ q.T + t
        rotated.E, rotated.gX = physics.energy_and_grad(rotated, rotated.x)
        out2 = step2.query(rotated)
        torch.testing.assert_close(out2.g_world, out.g_world @ q.T, rtol=1e-8, atol=1e-9)
        torch.testing.assert_close(out2.cand_after, out.cand_after @ q.T + t, rtol=1e-8, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
