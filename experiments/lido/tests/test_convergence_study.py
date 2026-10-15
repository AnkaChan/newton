# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""`convergence_study` (Anka, 2026-10-15): the problem files round-trip, the error ratios are what the docstring
says (rho_0 = 1, 0 at the exact solution, free corners only), and the page builder emits one plot pair per problem."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from experiments.lido.convergence_study import (
    Problem,
    apply_own_force,
    display_names,
    load_problems,
    own_force_ratio,
    page,
    ratios,
    save_problem,
)


class TestProblems(unittest.TestCase):
    def test_round_trip(self):
        p = Problem("extension_s0030", "extension", 30, False, torch.randn(5, 3), torch.randn(5, 3), torch.randn(5, 3))
        with tempfile.TemporaryDirectory() as d:
            save_problem(p, Path(d))
            (q,) = load_problems(Path(d))
            self.assertEqual((q.name, q.scenario, q.substep, q.both_faces), (p.name, p.scenario, p.substep, False))
            self.assertTrue(torch.equal(q.X, p.X) and torch.equal(q.V, p.V) and torch.equal(q.X_prev, p.X_prev))
            with self.assertRaises(FileNotFoundError):
                load_problems(Path(d) / "empty")


class TestRatios(unittest.TestCase):
    def test_rho_is_one_at_the_start_and_zero_at_the_solution(self):
        x_star = torch.randn(6, 3, dtype=torch.float64)
        Y = x_star + torch.tensor([[1.0, 0, 0]] * 6, dtype=torch.float64)
        free = torch.tensor([True, True, True, True, False, False])
        ref = {"x_star": x_star, "Y": Y, "free": free}
        curve = {
            "positions": {1: Y.clone(), 2: (Y + x_star) / 2, 3: x_star.clone()},
            "seconds": {1: 0.1, 2: 0.2, 3: 0.3},
        }
        r = ratios(curve, ref, own_reference=False)
        self.assertEqual((r["rho"][0], r["seconds"][0]), (1.0, 0.0))  # k = 0: the initialisation, every solver
        self.assertAlmostEqual(r["rho"][1], 1.0)
        self.assertAlmostEqual(r["rho"][2], 0.5)
        self.assertAlmostEqual(r["rho"][3], 0.0)
        self.assertEqual(r["seconds"], {0: 0.0, 1: 0.1, 2: 0.2, 3: 0.3})
        # pinned corners do not count: a move of the pinned rows alone changes nothing
        moved = x_star.clone()
        moved[4:] += 5.0
        r2 = ratios({"positions": {1: moved}, "seconds": {1: 0.0}}, ref, own_reference=False)
        self.assertAlmostEqual(r2["rho"][1], 0.0)

    def test_own_reference_is_used_for_vbd(self):
        x_star = torch.zeros(4, 3, dtype=torch.float64)
        own = torch.ones(4, 3, dtype=torch.float64)
        ref = {
            "x_star": x_star,
            "Y": torch.full((4, 3), 2.0, dtype=torch.float64),
            "free": torch.ones(4, dtype=torch.bool),
        }
        curve = {"positions": {1: own.clone()}, "seconds": {1: 0.0}, "reference": own}
        self.assertAlmostEqual(ratios(curve, ref, own_reference=True)["rho"][1], 0.0)
        self.assertGreater(ratios(curve, ref, own_reference=False)["rho"][1], 0.0)


class TestPage(unittest.TestCase):
    def test_page_lists_every_problem_and_solver(self):
        results = {
            "problems": [{"name": "a_s0001"}, {"name": "b_s0002"}],
            "solvers": {
                "lido": {
                    "a_s0001": {"rho": {1: 0.5, 2: 0.25}, "seconds": {1: 0.01, 2: 0.02}},
                    "b_s0002": {"rho": {1: 0.6}, "seconds": {1: 0.01}},
                },
                "vbd": {"a_s0001": {"rho": {1: 0.9, 100: 0.1}, "seconds": {1: 0.0003, 100: 0.03}}},
            },
        }
        with tempfile.TemporaryDirectory() as d:
            html = page(results, Path(d)).read_text()
            self.assertIn("a_s0001", html)
            self.assertIn("vbd", html)
            self.assertIn(json.dumps(["lido", "vbd"]), html)
            self.assertIn("plotly", html)


_NAMED_RESULTS = {
    "problems": [{"name": "a"}, {"name": "b"}],
    "solvers": {
        "variant_weak": {"a": {"force": {8: 0.5}}, "b": {"force": {8: 0.5}}},
        "variant_strong": {"a": {"force": {8: 0.1}}, "b": {"force": {8: 0.2}}},
        "pd": {"a": {"force": {8: 0.01}}},
        "vbd": {"a": {"force": {8: 5.0}}},
        "vunet_large": {"a": {"force": {8: 0.9}}},
    },
}


class TestDisplayNames(unittest.TestCase):
    """One LIDO variant is plotted as "ours", the baselines keep their method names, the other variants are hidden."""

    def test_best_variant_by_force_at_k8_is_ours(self):
        names = display_names(_NAMED_RESULTS)
        self.assertEqual(
            names, {"variant_strong": "ours", "pd": "PD (ADMM)", "vbd": "VBD", "vunet_large": "U-Net baseline"}
        )

    def test_explicit_choice_and_string_keys(self):
        results = json.loads(json.dumps(_NAMED_RESULTS))  # reloaded from JSON: str keys
        self.assertEqual(display_names(results)["variant_strong"], "ours")
        self.assertEqual(display_names(results, ours="variant_weak")["variant_weak"], "ours")
        with self.assertRaises(KeyError):
            display_names(results, ours="missing")

    def test_page_plots_only_the_shown_solvers(self):
        results = {
            "problems": [{"name": "a"}],
            "solvers": {
                "variant_weak": {"a": {"force": {8: 0.5}, "energy": {8: 1.0}, "seconds": {8: 0.1}}},
                "variant_strong": {"a": {"force": {8: 0.1}, "energy": {8: 1.0}, "seconds": {8: 0.1}}},
                "pd": {"a": {"force": {8: 0.01}, "energy": {8: 1.0}, "seconds": {8: 0.01}}},
            },
        }
        with tempfile.TemporaryDirectory() as d:
            html = page(results, Path(d)).read_text()
            self.assertIn(json.dumps(["variant_strong", "pd"]), html)  # shown
            self.assertIn(json.dumps(["variant_weak", "variant_strong", "pd"]), html)  # the table lists all
            self.assertIn('mode: "lines"', html)
            self.assertNotIn("lines+markers", html)
            self.assertIn("<code>variant_strong</code>", html)


class TestOwnPotential(unittest.TestCase):
    """VBD's own residual replaces the hex force curve and removes its energy curve."""

    def test_ratio_adds_bodies_in_quadrature(self):
        self.assertEqual(own_force_ratio({1: 9.0, 2: 1.0}, 4.0), {1: 1.5, 2: 0.5})
        self.assertEqual(own_force_ratio({1: 9.0}, 0.0), {})

    def test_apply_own_force(self):
        rat = {"force": {0: 1.0, 1: 5.0}, "energy": {0: 1.0, 1: 1.0002}, "seconds": {0: 0.0, 1: 0.001}}
        out = apply_own_force(rat, {"own_force_ratio": {1: 0.4}})
        self.assertEqual(out["force"], {0: 1.0, 1: 0.4})
        self.assertNotIn("energy", out)
        self.assertTrue(out["own_potential"])
        plain = apply_own_force({"force": {0: 1.0}, "energy": {0: 1.0}}, {})
        self.assertIn("energy", plain)


if __name__ == "__main__":
    unittest.main()
