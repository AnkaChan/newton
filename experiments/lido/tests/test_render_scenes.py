# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Schedule and index helpers of `render_scenes` (no GPU, no checkpoint)."""

import json
import tempfile
import unittest
from pathlib import Path

from experiments.lido import render_scenes


class TestRenderSchedule(unittest.TestCase):
    def test_pending_epochs_every_fifth_plus_latest_minus_rendered(self):
        completed = list(range(1, 14))
        self.assertEqual(render_scenes.pending_epochs(completed, 5, rendered=[], latest=True), [13, 10, 5])
        self.assertEqual(render_scenes.pending_epochs(completed, 5, rendered=[5, 13], latest=True), [10])
        self.assertEqual(render_scenes.pending_epochs(completed, 5, rendered=[], latest=False), [10, 5])
        self.assertEqual(render_scenes.pending_epochs(completed, 0, rendered=[], latest=False, explicit=[7]), [7])
        self.assertEqual(render_scenes.pending_epochs([], 5, rendered=[], latest=True), [])

    def test_key_frames_are_five_distinct_indices(self):
        self.assertEqual(render_scenes.key_frame_indices(120), [0, 30, 60, 90, 119])
        self.assertEqual(render_scenes.key_frame_indices(1), [0])
        self.assertEqual(render_scenes.key_frame_indices(0), [])

    def test_index_and_gallery_list_every_rendered_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            for epoch, nan in ((10, None), (15, 42)):
                out = run / "renders" / f"epoch_{epoch:04d}"
                out.mkdir(parents=True)
                manifest = {
                    "epoch": epoch,
                    "checkpoint": f"epoch_{epoch:04d}.pt",
                    "rendered_at": "2026-10-04T02:00:00+00:00",
                    "sequences": [
                        {
                            "name": "stack_collide",
                            "title": "Stack <demo>",
                            "description": "d",
                            "bodies": 8,
                            "cells": 1500,
                            "kappa": 30.0,
                            "steps": 600,
                            "steps_done": 600 if nan is None else nan,
                            "nan_step": nan,
                            "max_penetration_r": 0.2,
                            "final_inverted_cells": 0,
                            "gif": "stack_collide.gif",
                            "frames": ["stack_collide_f0000.png", "stack_collide_f0300.png"],
                            "key_frame": "stack_collide_f0300.png",
                        }
                    ],
                }
                (out / "manifest.json").write_text(json.dumps(manifest))
            (run / "renders" / "epoch_0020").mkdir()  # unfinished render: no manifest yet
            (run / "report.json").write_text(json.dumps({"epochs": [{"epoch": e} for e in range(1, 16)]}))
            self.assertEqual(render_scenes.completed_epochs(run), list(range(1, 16)))
            self.assertEqual(sorted(render_scenes.rendered_epochs(run / "renders")), [10, 15])
            index = render_scenes.write_index(run, "lido-v6-renders", 5)
            self.assertEqual([m["epoch"] for m in index["epochs"]], [10, 15])
            self.assertEqual(index["url"], "https://ankachen.com/artifacts/lido-v6-renders/index.html")
            self.assertEqual(json.loads((run / "renders" / "index.json").read_text())["slug"], "lido-v6-renders")
            page = (run / "renders" / "index.html").read_text()
            self.assertIn("Stack &lt;demo&gt;", page)
            self.assertIn('<img src="epoch_0015/stack_collide.gif"', page)
            self.assertIn('<img src="epoch_0010/stack_collide_f0300.png"', page)
            self.assertIn("non-finite energy at step 42", page)
            self.assertLess(page.index("Epoch 15"), page.index("Epoch 10"))
            self.assertIn('<a href="epoch_0015/index.html">Epoch 15</a>', page)
            epoch_page = (run / "renders" / "epoch_0015" / "index.html").read_text()
            self.assertIn("Stack &lt;demo&gt;", epoch_page)
            self.assertIn('<img src="stack_collide.gif"', epoch_page)
            self.assertIn("non-finite energy at step 42", epoch_page)
            self.assertIn('<a href="../index.html">', epoch_page)

    def test_run_label(self):
        self.assertEqual(render_scenes.run_label("lido_v6_20261002"), "LIDO v6")
        self.assertEqual(render_scenes.run_label("training_v4"), "training_v4")

    def test_sequences_are_fixed_and_named_uniquely(self):
        names = [s.name for s in render_scenes.SEQUENCES]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("stack_collide", names)
        self.assertTrue(all(s.steps > 0 for s in render_scenes.SEQUENCES))


if __name__ == "__main__":
    unittest.main()
