# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU checks of the extended FEM accuracy page: variant tables, residual plots, optional timing table."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.lido import fem_accuracy_site as site


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def _write_residuals(path: Path, substeps: int, level: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(1, substeps + 1) / 300.0
    after = level * (1.0 + 0.1 * np.sin(times))
    np.savez(path, substep_times=times, residual_before_n=10.0 * after, residual_after_n=after)


def _extension_metrics(tip: float, volume: float = 1.004, jacobian: float = 1.0) -> dict:
    return {
        "scenario": "extension",
        "frame_count": 300,
        "completed": True,
        "tip_displacement_final": tip,
        "bulk_volume_ratio": volume,
        "min_centre_jacobian_ratio": jacobian,
    }


class TestRows(unittest.TestCase):
    def test_combined_timing_table(self):
        """The combined layout (Anka, 2026-10-07) rotates the table and shows one learned solver per K with the best
        time and the best error over the measured networks; no network name appears."""
        rows = [
            {
                "variant": "lido_K2",
                "label": "parity, K = 2",
                "average_error": 0.095,
                "step_ms": 5.1,
                "per_query_ms": 1.7,
            },
            {
                "variant": "v8:lido_K2",
                "label": "v8, K = 2",
                "average_error": 0.114,
                "step_ms": 4.7,
                "per_query_ms": 1.47,
            },
            {
                "variant": "lido_K8",
                "label": "parity, K = 8",
                "average_error": 0.004,
                "step_ms": 15.3,
                "per_query_ms": 1.63,
            },
            {
                "variant": "v8:lido_K8",
                "label": "v8, K = 8",
                "average_error": 0.014,
                "step_ms": 13.5,
                "per_query_ms": 1.40,
            },
            {
                "variant": "vbd_iter10",
                "label": "Newton VBD, 10 iterations",
                "average_error": 0.379,
                "step_ms": 3.17,
                "per_query_ms": None,
            },
        ]
        learned, vbd = site.combined_timing_rows(rows)
        self.assertEqual(list(learned), [2, 8])
        self.assertEqual(learned[2], {"step_ms": 4.7, "per_query_ms": 1.47, "average_error": 0.095})
        self.assertEqual(learned[8], {"step_ms": 13.5, "per_query_ms": 1.40, "average_error": 0.004})
        self.assertEqual([r["variant"] for r in vbd], ["vbd_iter10"])
        page = site.timing_html({"rows": rows}, "combined")
        for text in (
            "Learned solver, iterations per substep",
            "K = 2",
            "K = 8",
            "10 iterations",
            "4.70 ms",
            "13.50 ms",
        ):
            self.assertIn(text, page)
        for text in ("1.40 ms", "0.4 %", "9.5 %", "37.9 %", "Step time per substep"):
            self.assertIn(text, page)
        for text in ("parity", "v8"):
            self.assertNotIn(text, page)
        self.assertIn("<td", site.timing_html({"rows": rows}))  # the row layout still works
        parity_errors, _ = site.combined_timing_rows(rows, error_from="parity")
        self.assertEqual(parity_errors[2]["average_error"], 0.095)
        self.assertEqual(parity_errors[8]["average_error"], 0.004)
        self.assertEqual(parity_errors[2]["step_ms"], 4.7)  # the times stay the best over the networks
        page_parity = site.timing_html({"rows": rows}, "combined", error_from="parity")
        self.assertIn("9.5 %", page_parity)
        self.assertNotIn("11.4 %", page_parity)
        self.assertIn("best time measured", page_parity)
        self.assertNotIn("best error", page_parity)

    def test_missing_variants_show_a_dash_and_never_crash(self):
        variants = {
            "lido_K2": None,
            "lido_K4": None,
            "lido_K8": _extension_metrics(0.0095),
            "lido_K16": _extension_metrics(0.0096),
            "vbd_iter10": {"scenario": "extension", "completed": True},  # run without the metric
            "vbd_iter20": None,
            "vbd_iter100": _extension_metrics(0.0098),
            "vbd_iter400": None,
        }
        rows = site.assemble_rows("extension", variants, baseline=(8, 100))
        self.assertEqual(
            [row["key"] for row in rows], ["tip_displacement_final", "bulk_volume_ratio", "min_centre_jacobian_ratio"]
        )
        tip = rows[0]
        self.assertEqual(tip["display"]["variants"]["lido_K2"], site.MISSING)
        self.assertIsNone(tip["variants"]["lido_K2"])
        self.assertEqual(tip["display"]["variants"]["vbd_iter10"], "not reached")
        self.assertEqual(tip["display"]["variants"]["lido_K8"], "9.50 mm")
        self.assertEqual(tip["values"], {"learned": 0.0095, "vbd": 0.0098})
        self.assertAlmostEqual(tip["relative"], (0.0095 - 0.0098) / 0.0098)
        self.assertEqual(tip["display"]["analytic"], "9.81 mm")
        table = site.table_html(rows, vbd_columns=site.shown_vbd_columns(variants), baseline=(8, 100))
        self.assertEqual(table.count('<td class="missing">' + site.MISSING), 3 * 3)  # K2, K4, VBD 20 per row
        self.assertIn('<th class="baseline">8</th>', table)
        self.assertIn('<th class="baseline">100</th>', table)
        self.assertNotIn("<th>400</th>", table)
        self.assertIn("K = 8 minus VBD 100", table)
        self.assertIn("small-strain hanging bar", table)

    def test_all_variants_missing_still_renders(self):
        keys = ("lido_K2", "lido_K4", "lido_K8", "lido_K16", "vbd_iter10", "vbd_iter20", "vbd_iter100", "vbd_iter400")
        variants = dict.fromkeys(keys)
        for name in ("extension", "stretch", "twist", "compression_release"):
            rows = site.assemble_rows(name, variants, baseline=(8, 100))
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual(row["display"]["learned"], "no run")
                self.assertEqual(row["display"]["difference"], "n/a")
                self.assertTrue(all(text == site.MISSING for text in row["display"]["variants"].values()))
            table = site.table_html(rows, vbd_columns=site.shown_vbd_columns(variants), baseline=(8, 100))
            self.assertIn("no run of that variant on disk", table)

    def test_vbd_400_column_only_with_a_run(self):
        variants = {"vbd_iter10": None, "vbd_iter20": None, "vbd_iter100": None, "vbd_iter400": None}
        self.assertEqual(site.shown_vbd_columns(variants), [10, 20, 100])
        variants["vbd_iter400"] = {"completed": True}
        self.assertEqual(site.shown_vbd_columns(variants), [10, 20, 100, 400])

    def test_variant_metrics_follow_the_layout_and_fall_back_to_the_tabulated_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root, variants_root = Path(directory) / "root", Path(directory) / "variants"
            _write_json(root / "learned/extension/metrics.json", _extension_metrics(0.0095))
            _write_json(root / "vbd/extension/metrics.json", _extension_metrics(0.0098))
            _write_json(root / "vbd_iter10/extension/metrics.json", _extension_metrics(0.0246))
            _write_json(variants_root / "lido_K16/extension/metrics.json", _extension_metrics(0.0096))
            found = site.variant_metrics(root, variants_root, "extension", baseline=(8, 100))
            self.assertEqual(found["lido_K16"]["tip_displacement_final"], 0.0096)
            self.assertEqual(found["lido_K8"]["tip_displacement_final"], 0.0095)  # tabulated run stands in
            self.assertIsNone(found["lido_K2"])
            self.assertIsNone(found["lido_K4"])
            self.assertEqual(found["vbd_iter10"]["tip_displacement_final"], 0.0246)
            self.assertEqual(found["vbd_iter100"]["tip_displacement_final"], 0.0098)
            self.assertIsNone(found["vbd_iter20"])
            self.assertIsNone(found["vbd_iter400"])
            without = site.variant_metrics(root, None, "extension", baseline=(8, 100))
            self.assertIsNone(without["lido_K16"])
            self.assertIsNotNone(without["lido_K8"])


class TestResidualPlot(unittest.TestCase):
    def test_plot_from_synthetic_npz(self):
        with tempfile.TemporaryDirectory() as directory:
            variants_root, vbd_root = Path(directory) / "variants", Path(directory) / "vbd_residual"
            _write_residuals(variants_root / "lido_K2/stretch/residuals.npz", 40, 300.0)
            _write_residuals(variants_root / "lido_K8/stretch/residuals.npz", 40, 200.0)
            _write_residuals(vbd_root / "vbd_iter10/stretch/residuals.npz", 40, 290.0)
            learned, vbd, before = site.load_residuals(variants_root, vbd_root, "stretch")
            self.assertEqual(sorted(learned), [2, 8])
            self.assertEqual(sorted(vbd), [10])
            self.assertIsNotNone(before)
            self.assertAlmostEqual(float(before[1][0]), 10.0 * learned[8][1][0])  # the K = 8 run's inertial guess
            output = site.plot_residuals(
                learned, vbd, before, Path(directory) / "plots/residual_stretch.png", title="t"
            )
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 10_000)
            caption = site._residual_caption(learned, vbd, before, 10)
            self.assertIn("K = 2, 8", caption)
            self.assertIn("10 iterations", caption)

    def test_no_residual_roots_give_empty_series(self):
        learned, vbd, before = site.load_residuals(None, None, "twist")
        self.assertEqual((learned, vbd, before), ({}, {}, None))
        with tempfile.TemporaryDirectory() as directory:
            learned, vbd, before = site.load_residuals(Path(directory), Path(directory) / "none", "twist")
            self.assertEqual((learned, vbd, before), ({}, {}, None))


class TestTiming(unittest.TestCase):
    def test_omitted_when_the_directory_is_absent_or_empty(self):
        self.assertIsNone(site.load_timing(None, None))
        self.assertEqual(site.timing_html(None), "")
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(site.load_timing(Path(directory) / "missing", None))
            self.assertIsNone(site.load_timing(Path(directory), None))  # exists but holds no benchmark
            _write_json(Path(directory) / "parity/lido_K2/extension/run.json", {"timing": {}})
            self.assertIsNone(site.load_timing(Path(directory), None))  # no step time recorded

    def test_rows_from_the_benchmark_and_vbd_file(self):
        with tempfile.TemporaryDirectory() as directory:
            timing_dir = Path(directory) / "idle"
            for k, step in ((2, 4.0), (8, 12.0)):
                _write_json(
                    timing_dir / f"parity/lido_K{k}/extension/run.json",
                    {"timing": {"step_ms_median": step, "per_query_ms_median": step / k, "substeps_timed": 100}},
                )
            vbd_file = Path(directory) / "vbd_timing.json"
            _write_json(
                vbd_file,
                {
                    "vbd10_clamp_only": {"iterations": 10, "step_ms_median": 3.1},
                    "vbd10_driven": {"iterations": 10, "step_ms_median": 3.2},
                    "vbd20_clamp_only": {"iterations": 20, "step_ms_median": 6.2},
                },
            )
            timing = site.load_timing(timing_dir, vbd_file)
            self.assertEqual(
                [row["variant"] for row in timing["rows"]], ["lido_K2", "lido_K8", "vbd_iter10", "vbd_iter20"]
            )
            self.assertEqual(timing["rows"][0]["per_query_ms"], 2.0)
            self.assertEqual(timing["rows"][2]["step_ms"], 3.1)
            self.assertIsNone(timing["rows"][2]["per_query_ms"])
            page = site.timing_html(timing)
            self.assertIn('id="timing"', page)
            self.assertIn("4.00 ms", page)
            self.assertIn("6.20 ms", page)
            without_vbd = site.load_timing(timing_dir, Path(directory) / "absent.json")
            self.assertEqual(len(without_vbd["rows"]), 2)
            self.assertIsNone(without_vbd["vbd_source"])


class TestBuildSite(unittest.TestCase):
    def test_synthetic_root_without_renders(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root, variants_root, vbd_root, out = base / "root", base / "variants", base / "vbd_residual", base / "site"
            _write_json(root / "learned/extension/metrics.json", _extension_metrics(0.0095))
            _write_json(
                root / "learned/extension/run.json",
                {"checkpoint_epoch": 44, "iterations_per_substep": 8, "timing": {"step_ms_median": 999.0}},
            )
            _write_json(root / "vbd/extension/metrics.json", _extension_metrics(0.0098))
            _write_json(root / "vbd/extension/run.json", {"solver": {"iterations_per_substep": 100}})
            _write_json(root / "vbd_iter10/extension/metrics.json", _extension_metrics(0.0246))
            _write_json(variants_root / "lido_K2/extension/metrics.json", _extension_metrics(0.0062))
            _write_residuals(variants_root / "lido_K2/extension/residuals.npz", 30, 9.0)
            _write_residuals(variants_root / "lido_K8/extension/residuals.npz", 30, 0.6)
            _write_residuals(vbd_root / "vbd_iter10/extension/residuals.npz", 30, 18.0)
            summary = site.build_site(
                root,
                variants_root=variants_root,
                vbd_residuals=vbd_root,
                site=out,
                names=["extension"],
                timing=base / "no_timing",
            )
            page = (out / "index.html").read_text()
            self.assertIn("Learned intrinsic solver, K queries per substep", page)
            self.assertIn("Newton VBD, iterations per substep", page)
            self.assertIn('<td class="baseline">9.50 mm</td>', page)
            self.assertIn("6.20 mm", page)
            self.assertIn("24.60 mm", page)
            self.assertIn('<td class="missing">' + site.MISSING, page)
            self.assertIn('src="plots/residual_extension.png"', page)
            self.assertNotIn('id="timing"', page)
            self.assertNotIn("999.0", page)  # the contaminated run.json timing never reaches the page
            self.assertIn("table.variants", page)
            self.assertTrue((out / "plots/residual_extension.png").is_file())
            self.assertTrue((out / "data/lido_K2_extension_metrics.json").is_file())
            self.assertFalse((out / "data/lido_K8_extension_metrics.json").exists())  # tabulated run is linked already
            written = json.loads((out / "report.json").read_text())
            self.assertEqual(written["variants"]["present"]["extension"]["lido_K2"], True)
            self.assertEqual(written["variants"]["present"]["extension"]["lido_K4"], False)
            self.assertIsNone(written["timing"])
            self.assertEqual(written["scenarios"][0]["residual_variants"], {"learned": [2, 8], "vbd": [10]})
            self.assertEqual(written["scenarios"][0]["rows"][0]["variants"]["lido_K2"], 0.0062)
            self.assertEqual(summary["scenarios"][0]["status"], written["scenarios"][0]["status"])


class TestVbdCoincide(unittest.TestCase):
    def test_identical_curves_count_as_one(self):
        import numpy as np

        from experiments.lido import fem_accuracy_site as site

        t = np.linspace(0.0, 1.0, 50)
        base = 300.0 + np.sin(t)
        same = {10: (t, base * 1.004), 20: (t, base * 0.998), 100: (t, base)}
        apart = {10: (t, base * 2.0), 20: (t, base * 1.5), 100: (t, base)}
        self.assertTrue(site.vbd_coincide(same))
        self.assertFalse(site.vbd_coincide(apart))
        self.assertFalse(site.vbd_coincide({100: (t, base)}))


if __name__ == "__main__":
    unittest.main()
