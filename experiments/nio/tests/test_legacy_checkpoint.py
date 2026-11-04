# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The legacy checkpoint conversion (chapter 5, 5.4 and 5.6): a kept arm's file becomes a chapter 3 checkpoint that
the optimizer loads and that reproduces the legacy iteration; the legacy fills are applied; dropped choices are
refused with their reason; inactive fields are dropped and reported."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
import warp as wp

from experiments.nio import NIOTrainConfig, SolverNIO, legacy_checkpoint
from experiments.nio.tests.test_volumetric import (
    SMALL,
    LegacySide,
    corner_permutation,
    device,
    new_model,
    state_data,
)
from experiments.nio.volumetric import VolumetricConfig

KEPT = Path(__file__).resolve().parents[2] / "lido" / "configs" / "ablation_combo" / "L2combo_cell_norm_s73.json"
LEGACY_SMALL = {
    "hidden_dim": SMALL["hidden_dim"],
    "num_heads": SMALL["num_heads"],
    "edge_hidden_dim": SMALL["edge_hidden_dim"],
    "contact_hidden_dim": SMALL["contact_hidden_dim"],
    "num_layers": SMALL["num_layers"],
    "translation_slots": SMALL["translation_slots"],
    "translation_layers": SMALL["translation_layers"],
}


def kept_config(**overrides) -> dict:
    """The kept arm's saved config (`configs/ablation_combo/L2combo_cell_norm_s73.json`) at the test sizes."""
    saved = json.loads(KEPT.read_text())
    saved.update(LEGACY_SMALL)
    saved.update(overrides)
    return saved


def legacy_file(tmp: Path, network_state: dict, config: dict, name="legacy.pt") -> Path:
    path = tmp / name
    torch.save(
        {
            "network_state": network_state,
            "optimizer_state": {"state": {}, "param_groups": []},
            "epoch": 60,
            "updates_done": 12345,
            "best_selection": {"metric": -1.0},
            "config": config,
            "feature_schema_version": 6,
            "git_sha": "abc",
            "step_cap_state": {},
            "step_cap": 0.05,
        },
        path,
    )
    return path


class TestConvert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_kept_arm_converts_loads_and_reproduces_the_legacy_iteration(self):
        dev = device()
        config = VolumetricConfig(
            **{**SMALL, "num_layers": 2}, gradient_input="local", correction_direction="cell_norm"
        )
        legacy = LegacySide("zmin_face", config, dev)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = legacy_file(tmp, legacy.net.state_dict(), kept_config())
            dst = tmp / "converted.pt"
            out = legacy_checkpoint.convert(str(src), str(dst))
            self.assertTrue(dst.exists())
            saved = torch.load(dst, weights_only=False)
            for key in (
                "optimizer_state",
                "config",
                "epoch",
                "updates_done",
                "best_selection",
                "torch_optimizer_state",
                "initialized_from",
            ):
                self.assertIn(key, saved)
            self.assertEqual((saved["epoch"], saved["updates_done"], saved["best_selection"]), (0, 0, None))
            self.assertEqual(saved["torch_optimizer_state"], {})
            train = NIOTrainConfig.from_dict(saved["config"])
            self.assertEqual(train.optimizer, "volumetric")
            converted = VolumetricConfig.from_dict(train.optimizer_options["config"])
            self.assertEqual(converted, config)
            self.assertEqual(saved["initialized_from"]["source"], str(src))
            self.assertIn("max_step_size", saved["initialized_from"]["dropped"])
            self.assertIn("translation_cap_factor", saved["initialized_from"]["dropped"])
            self.assertEqual(out["config"], saved["config"])
            # the converted file enters through `checkpoint` and reproduces the legacy query
            model = new_model("zmin_face", dev)
            opt = SolverNIO(model, optimizer="volumetric", optimizer_options={"checkpoint": str(dst)}).optimizer
            for k, v in legacy.net.state_dict().items():
                self.assertTrue(torch.equal(opt.state_dict()[k].cpu(), v.cpu()), k)
            perm = corner_permutation(model, legacy.grid)
            data = state_data(legacy, perm, dev)
            opt.initialize(data)
            d_legacy, _ = legacy.query()
            with torch.no_grad():
                d = opt.iterate(data, clear_history=True)
            ref = (d_legacy[perm.to(d_legacy.device)] * 0.05).to(dev)
            self.assertLess((d - ref).abs().max().item(), 1e-6)

    def test_legacy_fills(self):
        """A config without `gradient_input` is "fusion" (the legacy default); `edge_module` comes from the weights."""
        config = VolumetricConfig(**{**SMALL, "num_layers": 2})
        legacy = LegacySide("zmin_face", config, "cpu")
        saved = kept_config()
        del saved["gradient_input"]
        del saved["edge_module"]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out = legacy_checkpoint.convert(str(legacy_file(tmp, legacy.net.state_dict(), saved)), str(tmp / "c.pt"))
            converted = VolumetricConfig.from_dict(out["config"]["optimizer_options"]["config"])
            self.assertEqual(converted.gradient_input, "fusion")
            self.assertEqual(converted.num_layers, 2)

    def test_dropped_choices_are_refused_with_a_reason(self):
        config = VolumetricConfig(**{**SMALL, "num_layers": 2})
        legacy = LegacySide("zmin_face", config, "cpu")
        state = legacy.net.state_dict()
        cases = {
            "edge_module": "pair",
            "edge_encoder_layers": 2,
            "edge_update_hidden": 0,
            "contact_fusion": "concat",
            "contact_pooling": "query_slots",
            "correction_direction": "squash",
            "global_norm_source": "query_slots",
            "learned_translation": False,
            "translation_mode": "absolute",
            "translation_cells": "contact",
            "inversion_lambda_factor": 0.0,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for key, value in cases.items():
                with self.subTest(key=key):
                    src = legacy_file(tmp, state, kept_config(**{key: value}), name=f"{key}.pt")
                    with self.assertRaises(ValueError) as caught:
                        legacy_checkpoint.convert(str(src), str(tmp / "out.pt"))
                    self.assertIn(key, str(caught.exception))
            # a config saved before 2026-10-14 without the form keys trained with the capped forms: refused too
            saved = kept_config()
            del saved["correction_direction"]
            src = legacy_file(tmp, state, saved, name="old.pt")
            with self.assertRaises(ValueError):
                legacy_checkpoint.convert(str(src), str(tmp / "out.pt"))

    def test_old_token_width_is_padded(self):
        config = VolumetricConfig(**{**SMALL, "num_layers": 2})
        legacy = LegacySide("zmin_face", config, "cpu")
        state = dict(legacy.net.state_dict())
        key = "contact_encoder.token_encoder.0.weight"
        state[key] = state[key][:, :19].clone()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out = legacy_checkpoint.convert(str(legacy_file(tmp, state, kept_config())), str(tmp / "c.pt"))
            self.assertEqual(tuple(out["optimizer_state"][key].shape), (SMALL["contact_hidden_dim"], 23))
            self.assertEqual(out["optimizer_state"][key][:, 19:].abs().max().item(), 0.0)

    def test_command_line(self):
        config = VolumetricConfig(**{**SMALL, "num_layers": 2})
        legacy = LegacySide("zmin_face", config, "cpu")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = legacy_file(tmp, legacy.net.state_dict(), kept_config())
            dst = tmp / "cli.pt"
            self.assertEqual(legacy_checkpoint.main([str(src), str(dst)]), 0)
            self.assertTrue(dst.exists())


if __name__ == "__main__":
    unittest.main()
