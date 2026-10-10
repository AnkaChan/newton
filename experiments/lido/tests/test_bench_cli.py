# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""`bench.cli`: the four subcommands of design section 6 parse as written there; the package's public names exist."""

import contextlib
import importlib
import io
import unittest

from experiments.lido.bench import cli

MODULES = (
    "schema",
    "scene_sets",
    "stats",
    "reference",
    "states",
    "tier_states",
    "tier_rollout",
    "tools",
    "site",
    "cli",
)


class TestParser(unittest.TestCase):
    def test_run_form(self):
        """The `run` form of the design with its defaults: tiers A and B, passes A1 and A2, the run's translation,
        300 rollout steps, the auto solver."""
        args = cli.build_parser().parse_args(
            [
                "run",
                "--checkpoints",
                "A.pt",
                "B.pt",
                "--states",
                "generated/lido_bench_states_v1",
                "--out",
                "o",
                "--devices",
                "cuda:2",
                "cuda:3",
            ]
        )
        self.assertEqual(args.command, "run")
        self.assertEqual(args.checkpoints, ["A.pt", "B.pt"])
        self.assertEqual(args.tiers, ["A", "B"])
        self.assertEqual(args.passes, ["A1", "A2"])
        self.assertEqual(args.translation, "run")
        self.assertEqual(args.rollout_steps, 300)
        self.assertEqual(args.solver, "auto")
        self.assertFalse(args.quick)
        self.assertFalse(args.repeat_first)
        self.assertIsNone(args.publish_slug)
        args = cli.build_parser().parse_args(
            [
                "run",
                "--checkpoints",
                "A.pt",
                "--states",
                "s",
                "--tiers",
                "A",
                "--translation",
                "implicit_contact",
                "--rollout-steps",
                "450",
                "--quick",
                "--repeat-first",
                "--solver",
                "multigrid",
                "--publish-slug",
                "lido-bench",
            ]
        )
        self.assertEqual((args.tiers, args.translation, args.rollout_steps), (["A"], "implicit_contact", 450))
        self.assertTrue(args.quick and args.repeat_first)
        self.assertEqual((args.solver, args.publish_slug), ("multigrid", "lido-bench"))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli.build_parser().parse_args(["run", "--checkpoints", "A.pt", "--states", "s", "--translation", "picard"])

    def test_other_forms(self):
        """`build-states`, `compare` and `report` parse with their required arguments."""
        args = cli.build_parser().parse_args(
            ["build-states", "--out", "set", "--drivers", "a.pt", "b.pt", "--devices", "cuda:2", "cuda:3"]
        )
        self.assertEqual(
            (args.command, args.drivers, args.devices), ("build-states", ["a.pt", "b.pt"], ["cuda:2", "cuda:3"])
        )
        self.assertIsNone(args.set_version)  # harvest's own default applies (v2 since 2026-10-09)
        args = cli.build_parser().parse_args(
            ["build-states", "--out", "set", "--drivers", "a.pt", "b.pt", "--set-version", "v9"]
        )
        self.assertEqual(args.set_version, "v9")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli.build_parser().parse_args(["build-states", "--out", "set", "--drivers", "a.pt"])  # two drivers
        args = cli.build_parser().parse_args(["compare", "--out", "o"])
        self.assertEqual((args.command, args.out, args.states), ("compare", "o", None))
        args = cli.build_parser().parse_args(["report", "--out", "o", "--publish-slug", "s"])
        self.assertEqual((args.command, args.publish_slug), ("report", "s"))
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
            cli.main([])
        self.assertEqual(cm.exception.code, 2)

    def test_checkpoint_label(self):
        """Labels drop the `checkpoints` directory and keep the run directory and the file stem."""
        self.assertEqual(
            cli.checkpoint_label("generated/lido_v8_20261006/checkpoints/epoch_0016.pt"), "lido_v8_20261006/epoch_0016"
        )
        self.assertEqual(cli.checkpoint_label("/abs/run/checkpoints/best_validation.pt"), "run/best_validation")
        self.assertEqual(cli.checkpoint_label("latest.pt"), "latest")
        self.assertTrue(cli.default_out().startswith("generated/lido_bench_"))


class TestPackage(unittest.TestCase):
    def test_public_names_exist(self):
        """Every module imports and every name in its `__all__` is defined (the contract handed to the implementers)."""
        for name in MODULES:
            mod = importlib.import_module(f"experiments.lido.bench.{name}")
            for public in mod.__all__:
                self.assertTrue(hasattr(mod, public), f"{name}.{public}")
        for command in ("build-states", "run", "compare", "report"):
            self.assertIn(command, cli.COMMANDS)


if __name__ == "__main__":
    unittest.main()
