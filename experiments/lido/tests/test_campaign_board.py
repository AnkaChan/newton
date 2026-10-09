# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The campaign board adds a row for every fetched OSMO run directory that the spec does not name yet."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.lido.campaign_board import build, discover_runs, run_row


def _run_dir(root: Path, name: str, epoch: int = 3) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "progress.json").write_text(json.dumps({"epoch": epoch, "updates": 100}))
    return d


class TestDiscoverRuns(unittest.TestCase):
    def test_adds_only_new_runs_with_progress(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "osmo"
            known = _run_dir(root, "base_s73")
            _run_dir(root, "L2face_s73")
            _run_dir(root, "base_s73-migrated")
            (root / "empty_s73").mkdir()  # no progress.json yet: not a run
            spec = {"runs": [{"name": "base_s73 (OSMO)", "run_dir": str(known), "machine": "OSMO cluster, 4 L40"}]}
            added = discover_runs(spec, root, "OSMO")
            self.assertEqual([r["name"] for r in added], ["L2face_s73 (OSMO)", "base_s73-migrated (OSMO)"])
            self.assertEqual(added[0]["machine"], "OSMO")
            self.assertEqual(len(spec["runs"]), 3)
            # a second pass adds nothing
            self.assertEqual(discover_runs(spec, root, "OSMO"), [])

    def test_missing_directory_adds_nothing(self):
        spec = {"runs": []}
        self.assertEqual(discover_runs(spec, Path("/nonexistent/osmo"), "OSMO"), [])

    def test_build_lists_discovered_runs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "osmo"
            _run_dir(root, "edge48_s73")
            spec = {"title": "t", "runs": []}
            discover_runs(spec, root, "OSMO", machine="OSMO cluster, 2 L40")
            out = Path(tmp) / "board"
            build(spec, out)
            page = (out / "index.html").read_text()
            self.assertIn("edge48_s73 (OSMO)", page)
            self.assertIn("OSMO cluster, 2 L40", page)


class TestRunRow(unittest.TestCase):
    def test_resumed_run_shows_completed_epochs(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "base_s73-migrated"
            d.mkdir()
            (d / "progress.json").write_text(json.dumps({"epoch": 0, "completed_epochs": 11, "max_epochs": 20}))
            row = run_row({"name": "base_s73-migrated (OSMO)", "run_dir": str(d)})
            self.assertEqual(row["epoch"], "11/20")
            (d / "progress.json").write_text(json.dumps({"epoch": 13, "completed_epochs": 12, "max_epochs": 20}))
            self.assertEqual(run_row({"name": "x", "run_dir": str(d)})["epoch"], "13/20")


if __name__ == "__main__":
    unittest.main()
