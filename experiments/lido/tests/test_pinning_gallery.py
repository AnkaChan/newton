# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pure parts of the pinning gallery: lattice tetrahedra and quads, Jacobians, specs, pose, colours, page (no GPU,
no Newton model)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.lido import pinning as P
from experiments.lido import pinning_gallery as G
from experiments.lido import shapes


class TestLattice(unittest.TestCase):
    def test_box_matches_add_soft_grid_layout(self):
        counts = (2, 3, 4)
        corners, corner_id, cells, tets = G.lattice_tets(G.box_occupancy(counts))
        self.assertEqual(len(corners), 3 * 4 * 5)
        self.assertEqual(cells.shape, (24, 8))
        self.assertEqual(tets.shape, (24 * 5, 4))
        self.assertTrue((corner_id >= 0).all())
        # five positively oriented tetrahedra per cell that fill it (the determinants sum to six cell volumes)
        X = corners.astype(float)
        det = G.tet_determinants(X, tets)
        self.assertTrue((det > 0).all())
        np.testing.assert_allclose(det.reshape(24, 5).sum(1), 6.0)
        self.assertEqual(set(np.unique(tets)), set(range(len(corners))))  # every corner is used
        # cells are listed in hex.CORNER_OFFSETS order: corner k = 4 i + 2 j + l of the cell offset (i, j, l)
        self.assertEqual(corners[cells[0]].tolist(), [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])

    def test_trimmed_body_keeps_present_corners_only(self):
        occ = G.l_occupancy((4, 2, 6))
        corners, corner_id, _cells, tets = G.lattice_tets(occ)
        present = P.present_corners(torch.as_tensor(occ), occ.shape).numpy()
        self.assertEqual(len(corners), int(present.sum()))
        self.assertTrue((corner_id[present] >= 0).all())
        self.assertTrue((corner_id[~present] == -1).all())
        self.assertEqual(len(tets), 5 * int(occ.sum()))
        self.assertTrue((tets >= 0).all())
        self.assertTrue((G.tet_determinants(corners.astype(float), tets) > 0).all())

    def test_exposed_quads_count_and_planarity(self):
        for occ in (G.box_occupancy((2, 3, 4)), G.l_occupancy((4, 4, 6))):
            corners, _cid, cells, _tets = G.lattice_tets(occ)
            quads = G.exposed_quads(occ, cells)
            self.assertEqual(len(quads), int(shapes.face_counts(occ).sum()))
            X = corners.astype(float)[quads]  # [Q,4,3]
            planar = np.zeros(len(quads), dtype=bool)
            for axis in range(3):
                planar |= np.ptp(X[:, :, axis], axis=1) == 0
            self.assertTrue(planar.all())
            # a quad's edges are unit lattice edges (corners listed around the face, not across it)
            edges = np.linalg.norm(X - np.roll(X, 1, axis=1), axis=2)
            np.testing.assert_allclose(edges, 1.0)

    def test_cell_jacobians_identity_and_scaling(self):
        occ = G.box_occupancy((2, 2, 3))
        corners, _cid, cells, _tets = G.lattice_tets(occ)
        X = corners.astype(float)
        np.testing.assert_allclose(G.cell_jacobians(X, cells), 1.0, atol=1e-12)
        np.testing.assert_allclose(G.cell_jacobians(1.5 * X, cells), 1.5**3, rtol=1e-12)
        R = G.LYING
        np.testing.assert_allclose(G.cell_jacobians(X @ R.T, cells), 1.0, atol=1e-12)  # rotation invariant
        flipped = X.copy()
        flipped[:, 0] *= -1
        self.assertTrue((G.cell_jacobians(flipped, cells) < 0).all())


class TestCasesAndPose(unittest.TestCase):
    def test_cases_cover_every_mode(self):
        names = [c.name for c in G.CASES]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual({c.pin_mode for c in G.CASES if c.manipulation == "held"}, set(P.PIN_MODES))
        self.assertEqual({c.manipulation for c in G.CASES}, set(P.MANIPULATIONS))
        self.assertEqual(sorted(c.factor for c in G.CASES if c.factor is not None), [0.5, 1.8])

    def test_draws_are_deterministic_and_constrained(self):
        counts = G.BOX_COUNTS
        for i, case in enumerate(G.CASES):
            spec, manip = G.draw_case(case, counts, G.case_seed(i))
            spec2, manip2 = G.draw_case(case, counts, G.case_seed(i))
            self.assertEqual((spec, manip), (spec2, manip2))
            self.assertEqual(spec["mode"], case.pin_mode)
            self.assertEqual(manip["kind"], case.manipulation)
            self.assertTrue(case.accepts(spec, counts))
            if case.max_patch is not None:
                u0, v0, u1, v1 = spec["rect"]
                self.assertLessEqual(max(u1 - u0 + 1, v1 - v0 + 1), case.max_patch)
            if case.manipulation == "separate":
                self.assertEqual(spec["axis"], int(np.argmax(counts)))
                self.assertEqual(manip["factor"], case.factor)
            if case.manipulation not in ("held", "hanging"):
                self.assertGreaterEqual(manip["duration"], G.DURATION_RANGE[0])
            json.dumps({"pin_spec": spec, "manipulation": manip})  # serialisable for the page

    def test_rotation_to_up(self):
        up = np.array([0.0, 1.0, 0.0])
        for n in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [1, 2, -3]):
            R = G.rotation_to_up(n)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(R), 1.0)
            np.testing.assert_allclose(R @ (np.asarray(n, float) / np.linalg.norm(n)), up, atol=1e-12)

    def test_body_pose_hanging_points_pin_face_up_and_lying_is_horizontal(self):
        counts, h = G.BOX_COUNTS, G.CELL_SIZE
        for face in range(6):
            spec = {"mode": "patch", "face": face, "rect": [0, 0, 1, 1]}
            R, t = G.body_pose(spec, {"kind": "hanging"}, counts, h)
            normal = np.zeros(3)
            normal[face // 2] = 1.0 if face % 2 else -1.0
            np.testing.assert_allclose(R @ normal, [0.0, 1.0, 0.0], atol=1e-12)
            corners = (np.indices(tuple(n + 1 for n in counts)).reshape(3, -1).T * h) @ R.T + t
            self.assertAlmostEqual(corners[:, 1].min(), G.clearance(counts, h))
            # the pinned face is the top of the body
            mask, _groups = P.pin_mask(spec, counts)
            pinned = (np.argwhere(mask.numpy()) * h) @ R.T + t
            self.assertAlmostEqual(pinned[:, 1].min(), corners[:, 1].max())
        R, t = G.body_pose({"mode": "face", "face": 0}, {"kind": "held"}, counts, h)
        np.testing.assert_allclose(R, G.LYING)
        long_axis = np.zeros(3)
        long_axis[int(np.argmax(counts))] = 1.0
        self.assertAlmostEqual(float((R @ long_axis)[1]), 0.0)  # horizontal
        corners = (np.indices(tuple(n + 1 for n in counts)).reshape(3, -1).T * h) @ R.T + t
        self.assertAlmostEqual(corners[:, 1].min(), G.clearance(counts, h))
        np.testing.assert_allclose(0.5 * (corners.min(0) + corners.max(0))[[0, 2]], 0.0, atol=1e-12)

    def test_prescribed_world_rest_and_units(self):
        counts, h, dt = G.BOX_COUNTS, G.CELL_SIZE, G.TIME_STEP
        rng = np.random.default_rng(0)
        spec = P.sample_pin_spec(rng, counts, "patch")
        manip = P.sample_manipulation(rng, "translate", counts, spec)
        mask, groups = P.pin_mask(spec, counts)
        rest = torch.as_tensor(np.argwhere(mask.numpy()), dtype=torch.float64)
        g = torch.as_tensor(groups.numpy()[mask.numpy()], dtype=torch.long)
        R, t = G.body_pose(spec, manip, counts, h)
        x0, v0 = G.prescribed_world(manip, rest, g, 0.0, R, t, h, dt)
        np.testing.assert_allclose(x0, (rest.numpy() * h) @ R.T + t)
        np.testing.assert_allclose(v0, 0.0, atol=1e-12)
        # one step later the velocity is the position difference per dt, in the world direction
        x1, v1 = G.prescribed_world(manip, rest, g, 1.0, R, t, h, dt)
        np.testing.assert_allclose(v1, (x1 - x0) / dt, atol=1e-9)
        speed = np.linalg.norm(v1, axis=1).max()
        self.assertLessEqual(speed, P.MAX_SPEED * h / dt * 1.02)
        xd, _ = G.prescribed_world(manip, rest, g, float(manip["duration"]), R, t, h, dt)
        d_world = R @ np.asarray(manip["direction"])
        np.testing.assert_allclose(xd - x0, np.tile(manip["amplitude"] * h * d_world, (len(x0), 1)), atol=1e-9)


class TestColoursAndPage(unittest.TestCase):
    def test_quad_colours(self):
        occ = G.box_occupancy((2, 2, 2))
        corners, corner_id, cells, _tets = G.lattice_tets(occ)
        quads = G.exposed_quads(occ, cells)
        groups = np.full(len(corners), -1, dtype=np.int64)
        ids = G.quad_colours(quads, groups)
        self.assertTrue((ids == G.BODY_COLOUR).all())
        groups[corner_id[:, :, 0]] = 0  # the whole -z face pinned in group 0
        groups[corner_id[0, 0, 2]] = 1  # one corner of the +z face in group 1
        ids = G.quad_colours(quads, groups)
        full0, part0 = G.PIN_COLOURS[0]
        full1, part1 = G.PIN_COLOURS[1]
        self.assertEqual(int((ids == full0).sum()), 4)  # the four -z face quads
        self.assertEqual(int((ids == part0).sum()), 8)  # the side quads of the bottom layer touch the pinned face
        self.assertEqual(int((ids == full1).sum()), 0)
        self.assertEqual(int((ids == part1).sum()), 3)  # three quads meet at a corner
        self.assertEqual(int((ids == G.BODY_COLOUR).sum()), len(quads) - 15)

    def test_gallery_page_lists_cases_and_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            good = {
                "name": "box_held_face",
                "case": "held_face",
                "title": "Held: one <whole> face",
                "body": "box",
                "cell_counts": [6, 6, 24],
                "cells": 864,
                "pin_spec": {"mode": "face", "face": 3},
                "manipulation": {"kind": "held"},
                "error": None,
                "max_displacement_m": 0.0021,
                "final_displacement_m": 0.002,
                "min_cell_jacobian": 0.98,
                "min_tet_volume_ratio": 0.97,
                "inverted_tets_max": 0,
                "any_inverted": False,
                "pin_drift_m": 1e-8,
                "frames_done": 90,
                "particles": 1225,
                "tets": 4320,
                "pinned": 175,
                "wall_seconds": 12.3,
                "gif": "box_held_face.gif",
                "first": "box_held_face_first.png",
                "last": "box_held_face_last.png",
            }
            bad = {
                "name": "lshape_rotate_strip",
                "case": "rotate_strip",
                "title": "Rotate: a strip",
                "body": "lshape",
                "cell_counts": [6, 6, 24],
                "cells": 648,
                "pin_spec": {"mode": "strip", "axis": 2, "side_b": 0, "side_c": 0, "range": [3, 9]},
                "manipulation": {"kind": "rotate", "axis": [0.0, 1.0, 0.0], "angle": 3.1, "duration": 450},
                "error": "RuntimeError: VBD exploded",
                "wall_seconds": 1.0,
            }
            for e in (good, bad):
                (out / e["name"]).mkdir()
                (out / e["name"] / "stats.json").write_text(json.dumps(e))
            self.assertEqual([e["name"] for e in G.saved_entries(out)], [good["name"], bad["name"]])
            manifest = G.write_index(out, [good, bad], "cuda:0", 3.0, "lido-pinning-modes-20261006")
            self.assertEqual(manifest["url"], "https://ankachen.com/artifacts/lido-pinning-modes-20261006/index.html")
            self.assertEqual(json.loads((out / "manifest.json").read_text())["slug"], "lido-pinning-modes-20261006")
            page = (out / "index.html").read_text()
            self.assertIn("Held: one &lt;whole&gt; face", page)
            self.assertIn("<img src='box_held_face/box_held_face.gif'", page)
            self.assertIn("&quot;mode&quot;: &quot;face&quot;", page)
            self.assertIn("max displacement 0.002 m", page)
            self.assertIn("min cell J 0.980", page)
            self.assertIn("element inverted: <span class='ok'>no</span>", page)
            self.assertIn("FAILED: RuntimeError: VBD exploded", page)
            self.assertIn("ramp 450 steps = 1.50 s", page)
            self.assertIn("no frames", page)
            self.assertLess(page.index("box_held_face"), page.index("lshape_rotate_strip"))


if __name__ == "__main__":
    unittest.main()
