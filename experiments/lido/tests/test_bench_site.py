# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""`bench.site`: the page built from a fixture `benchmark.json` with data in every table (design step 6): a
row-count check of every table, the Holm and tie marks of the compare matrix, the beam runs, the excluded and failed
states, the warnings of the run record."""

import copy
import shutil
import tempfile
import unittest
from pathlib import Path

from experiments.lido.bench import schema as S
from experiments.lido.bench import site
from experiments.lido.tests.test_bench_schema import benchmark, manifest


def rows(table: str) -> int:
    """Body rows of one `table_html` table."""
    return table.count("<tr>") - 1


def fixture() -> S.BenchmarkResult:
    """`test_bench_schema.benchmark()` with a second checkpoint "b", beam runs, an excluded state, a skipped drift
    guard and a driver split outside R."""
    result = benchmark()
    a = result.checkpoints["a"]
    a.checkpoint.label = "a"  # the page keys the checkpoints by their label
    a.beam = {
        "runs": [
            {"scenario": "extension", "iterations": 4, "failure": None, "step_ms_median": 25.0},
            {"scenario": "sag", "iterations": 8, "failure": "non-finite energy", "step_ms_median": 13.0},
        ],
        "step_cap": 0.05,
        "deterministic": True,
    }
    a.passes["A1"].states[2].excluded = True
    a.passes["A1"].summary.driver_split_ok = False
    b = S.CheckpointResult.from_dict(copy.deepcopy(a.to_dict()))
    b.checkpoint.label = "b"
    b.beam = {"skipped": "RuntimeError: no GPU", "runs": []}
    b.passes["A1"].summary.driver_split_ok = True
    b.rollout = None
    result.checkpoints["b"] = b
    result.flags["drift_guard_skipped"] = True
    result.drift_guard = None
    result.paired.append(
        S.PairedComparison("a", "b", "S_E", 0.0, S.Interval(-0.1, 0.1, 32, 10_000), 0.5, 1.0, 32, False, False, True)
    )
    return result


class TestPage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="bench_site_"))
        cls.result = fixture()
        cls.manifest = manifest()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_row_counts(self):
        """Every table has the row count its data implies."""
        result = self.result
        labels = ["a", "b"]
        headline = site.headline_table(result, self.manifest)
        self.assertEqual(rows(headline), headline.count("<td>") // (len(labels) + 1))
        self.assertIn("OUTSIDE R", headline)
        self.assertIn("within R", headline)
        self.assertIn("1 of 2 runs finite", headline)
        self.assertIn("skipped: RuntimeError: no GPU", headline)
        self.assertIn("ms_per_query 33.000", headline)
        self.assertEqual(rows(site.tier_a_table(result, "A1")), 1 + len(S.SIZE_CLASSES) + len(S.REGIMES))
        self.assertEqual(rows(site.tier_b_table(result)), 2)  # one rollout row, one "not run" row
        tier_b = site.tier_b_table(result)
        self.assertIn("1: penetration at 42", tier_b)
        self.assertIn("not run", tier_b)
        self.assertEqual(rows(site.speed_table(result)), 2)
        self.assertEqual(rows(site.beam_table(result)), 2 + 1)  # two runs of a, the skipped row of b
        beam = site.beam_table(result)
        self.assertIn("failure: non-finite energy", beam)
        self.assertIn("finite", beam)
        excluded = site.excluded_table(result, self.manifest)
        self.assertEqual(rows(excluded), 2)  # state 2 excluded, state 3 failed (in both checkpoints)
        self.assertIn("failed: a, b", excluded)
        matrix = site.compare_matrix(result)
        self.assertEqual(rows(matrix), 2)  # metrics S and S_E
        self.assertIn("**", matrix)  # raw and Holm marks on S
        self.assertIn("; tied", matrix)  # the S_E row
        self.assertIn("Holm 0.020", matrix)

    def test_run_record_warnings_and_page(self):
        """The run record warns about the skipped guard and the driver split; the page holds every section and
        the links; the tier A "all" row equals the headline aggregation."""
        from experiments.lido.bench import stats

        flags = site._flags_html(self.result, self.manifest)
        self.assertIn("SKIPPED on purpose", flags)
        self.assertIn("the drift guard was skipped", flags)
        self.assertIn("differs from the headline by more than R", flags)
        self.assertIn("References with an energy increase", flags)
        self.assertIn("0 of 1", flags)  # the manifest's one certificate shows no energy increase
        out = self.tmp / "page"
        page = site.build_page(self.result, out, manifest=self.manifest)
        text = page.read_text(encoding="utf-8")
        for caption in (
            "Headline",
            "Tier A, pass A1",
            "Tier B rollouts",
            "Speed tool",
            "Beam tool",
            "Excluded",
            "Compare matrix",
        ):
            self.assertIn(caption, text)
        self.assertIn("benchmark.json", text)
        self.assertIn("Multi-minimum fraction: collision", text)
        self.assertEqual(
            text.count("<table>"), 8
        )  # run record + headline + tier A + tier B + speed + beam + excluded + matrix
        states = [s for s in self.result.checkpoints["a"].passes["A1"].states if not s.excluded]
        S_all, _, _, _ = stats.group_summary(states)
        self.assertIn(site.fmt(site.pct(S_all), 1), site.tier_a_table(self.result, "A1"))
        self.assertEqual(site.fmt(None), site.MISSING)
        self.assertEqual(site.fmt(float("nan")), site.MISSING)
        self.assertEqual(site.fmt(True), "yes")
        self.assertEqual(site.fmt(1234567.0), "1.23e+06")
        self.assertEqual(site.fmt(0.5), "0.500")


if __name__ == "__main__":
    unittest.main()
