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

from experiments.lido import fem_accuracy, shapes
from experiments.lido import pinning as P
from experiments.lido import pinning_gallery as G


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
            self.assertNotIn(G.FEM_SECTION_TITLE, page)  # no FEM rows, no FEM section
            self.assertEqual(json.loads((out / "manifest.json").read_text())["fem_tests"], [])


def _beam(counts, h=0.025):
    """A rest beam lattice: (rest [N,3] m, corner_id, cells, tets, quads)."""
    occ = G.box_occupancy(counts)
    corners, corner_id, cells, tets = G.lattice_tets(occ)
    return corners.astype(float) * h, corner_id, cells, tets, G.exposed_quads(occ, cells)


class TestFemTests(unittest.TestCase):
    def test_tests_follow_the_fem_accuracy_scenarios(self):
        self.assertEqual([t.name for t in G.FEM_TESTS], list(fem_accuracy.SCENARIOS))
        for t in G.FEM_TESTS:
            s = t.scenario
            self.assertIs(s, fem_accuracy.SCENARIOS[t.name])
            if s.motion != "none":  # the schedule line quotes the scenario's ramp and release frames
                self.assertIn(f"over {s.ramp_frames} frames", t.schedule)
            if s.release_frame is not None:
                self.assertIn(f"frame {s.release_frame}", t.schedule)
        extension = next(t for t in G.FEM_TESTS if t.name == "extension")
        self.assertAlmostEqual(extension.reference, 9.81)
        self.assertEqual((extension.scale, extension.unit), (1000.0, "mm"))

    def test_far_face_and_corner_groups_on_a_tiny_lattice(self):
        counts, h = (2, 3, 5), 0.025
        rest, corner_id, _cells, _tets, quads = _beam(counts, h)
        far = G.far_face(rest)
        self.assertEqual(sorted(far.tolist()), sorted(corner_id[:, :, 5].ravel().tolist()))  # +z: the longest axis
        self.assertEqual(len(far), 3 * 4)
        np.testing.assert_allclose(rest[far, 2], 5 * h)
        self.assertEqual(sorted(G.far_face(rest, axis=0).tolist()), sorted(corner_id[2].ravel().tolist()))
        shifted = rest + np.array([1.0, 2.0, 3.0])
        self.assertEqual(sorted(G.far_face(shifted).tolist()), sorted(far.tolist()))  # translation invariant
        self.assertEqual(sorted(G.far_face(rest @ G.LYING.T).tolist()), sorted(far.tolist()))  # pose invariant
        clamp = corner_id[:, :, 0].ravel()
        groups = G.fem_corner_groups(len(rest), clamp, far)
        self.assertEqual(int((groups == 0).sum()), 12)
        self.assertEqual(int((groups == 1).sum()), 12)
        self.assertEqual(int((groups == -1).sum()), len(rest) - 24)
        ids = G.quad_colours(quads, groups)
        self.assertEqual(int((ids == G.PIN_COLOURS[0][0]).sum()), 6)  # the 2 x 3 clamp quads: pinned colour
        self.assertEqual(int((ids == G.PIN_COLOURS[1][0]).sum()), 6)  # the far face: the moving group
        held = G.fem_corner_groups(len(rest), clamp)  # the extension beam: no far-face group
        self.assertEqual(int((held == 1).sum()), 0)
        self.assertEqual(int((G.quad_colours(quads, held) == G.PIN_COLOURS[1][0]).sum()), 0)

    def test_trajectory_stats_from_a_synthetic_trajectory(self):
        counts, h = (2, 2, 3), 0.025
        rest, _corner_id, cells, tets, _quads = _beam(counts, h)
        stretched = rest * [1.0, 1.0, 1.5]  # uniform axial stretch: J 1.5, tet volumes 1.5 x, the far face moves
        mirrored = rest * [-1.0, 1.0, 1.0]  # every cell inverted
        rows, summary = G.trajectory_stats(
            np.stack([rest, stretched, mirrored]).astype(np.float32), rest, cells, tets, h
        )
        self.assertEqual(len(rows), 3)
        self.assertEqual(summary["frames_done"], 2)
        self.assertAlmostEqual(rows[0]["max_displacement_m"], 0.0)
        self.assertAlmostEqual(rows[1]["max_displacement_m"], 0.5 * 3 * h, places=6)
        self.assertAlmostEqual(rows[1]["min_cell_jacobian"], 1.5, places=5)
        self.assertAlmostEqual(rows[1]["min_tet_volume_ratio"], 1.5, places=5)
        self.assertEqual(rows[1]["inverted_tets"], 0)
        self.assertAlmostEqual(summary["min_cell_jacobian"], -1.0, places=5)
        self.assertAlmostEqual(summary["min_tet_volume_ratio"], -1.0, places=5)
        self.assertTrue(summary["any_inverted"])
        self.assertEqual(summary["inverted_tets_max"], len(tets))
        self.assertAlmostEqual(summary["max_displacement_m"], 2 * 2 * h, places=6)  # corners at x = 2h move 4h
        self.assertAlmostEqual(summary["final_displacement_m"], rows[-1]["max_displacement_m"])
        _rows, still = G.trajectory_stats(np.stack([rest, rest]), rest, cells, tets, h)
        self.assertEqual(still["max_displacement_m"], 0.0)
        self.assertFalse(still["any_inverted"])
        self.assertAlmostEqual(still["min_cell_jacobian"], 1.0)

    def test_fem_pose_hangs_under_gravity_and_lies_when_driven(self):
        counts, h = (2, 2, 4), 0.025
        rest, corner_id, _cells, _tets, _quads = _beam(counts, h)
        clamp, far = corner_id[:, :, 0].ravel(), corner_id[:, :, 4].ravel()
        R, t = G.fem_pose(fem_accuracy.SCENARIOS["extension"], rest[None])
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        X = rest @ R.T + t
        self.assertAlmostEqual(X[:, 1].min(), 0.0)  # the lowest excursion sits on the floor level
        self.assertAlmostEqual(X[clamp, 1].min(), X[:, 1].max())  # the clamp on top, gravity (+z) down
        self.assertAlmostEqual(X[far, 1].max(), 0.0)
        np.testing.assert_allclose([X[:, 0].min() + X[:, 0].max(), X[:, 2].min() + X[:, 2].max()], 0.0, atol=1e-12)
        for name in ("stretch", "twist", "compression_release"):
            R, t = G.fem_pose(fem_accuracy.SCENARIOS[name], np.stack([rest, rest * [1.0, 1.0, 2.0]]))
            np.testing.assert_allclose(R, G.LYING)
            X = rest @ R.T + t
            self.assertAlmostEqual(np.ptp(X[:, 1]), 2 * h)  # horizontal: the vertical extent is the cross-section
            self.assertAlmostEqual(X[:, 1].min(), 0.0)
            self.assertAlmostEqual(X[:, 0].max(), 0.0)  # the run (stretched to 2 L) is centred, the rest beam left

    def test_fem_headline_units_and_missing_metric(self):
        extension = next(t for t in G.FEM_TESTS if t.name == "extension")
        head = G.fem_headline(extension, {"tip_displacement_final": 0.0097767, "tip_displacement_series": [0.0]})
        self.assertAlmostEqual(head["shown"], 9.7767)
        self.assertAlmostEqual(head["value"], 0.0097767)
        self.assertEqual((head["unit"], head["digits"], head["reference"]), ("mm", 2, 9.81))
        self.assertIn("<strong>9.78 mm</strong>", G._headline_html(head))
        self.assertIn("analytic 9.81 mm (-0.3 %)", G._headline_html(head))
        twist = next(t for t in G.FEM_TESTS if t.name == "twist")
        head = G.fem_headline(twist, {"min_centre_jacobian_ratio_peak": 0.8618})
        self.assertIsNone(head["reference"])
        self.assertIn("<strong>0.862</strong>", G._headline_html(head))
        self.assertIn("no cell inverted at the peak", G._headline_html(head))
        missing = G.fem_headline(twist, {})
        self.assertEqual((missing["value"], missing["shown"]), (None, None))
        self.assertIn("—", G._headline_html(missing))

    def test_loader_and_render_from_a_synthetic_npz(self):
        counts, h = (2, 2, 4), 0.025
        rest, corner_id, cells, _tets, _quads = _beam(counts, h)
        positions = np.stack([rest, rest * [1.0, 1.0, 1.5], rest * [1.0, 1.0, 2.0]]).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "vbd", Path(directory) / "out"
            (source / "stretch").mkdir(parents=True)
            np.savez(
                source / "stretch" / "trajectory.npz",
                positions=positions,
                times=np.arange(3) / 30.0,
                rest_positions=rest,
                fixed_indices=corner_id[:, :, 0].ravel(),
                cell_corner_indices=cells,
            )
            (source / "stretch" / "metrics.json").write_text(json.dumps({"lateral_contraction": 0.8, "x": [1]}))
            (source / "stretch" / "run.json").write_text(json.dumps({"solver": {"iterations_per_substep": 100}}))
            beam = G.load_fem_trajectory(source / "stretch" / "trajectory.npz")
            self.assertEqual(beam["counts"], counts)
            self.assertEqual(sorted(beam["far"].tolist()), sorted(corner_id[:, :, 4].ravel().tolist()))
            self.assertEqual(len(beam["tets"]), 5 * 16)
            self.assertEqual(beam["positions"].dtype, np.float64)
            test = next(t for t in G.FEM_TESTS if t.name == "stretch")
            entry = G.render_fem_test(test, source, out)
            self.assertIsNone(entry["error"], entry.get("traceback"))
            self.assertEqual(entry["name"], "fem_stretch")
            self.assertEqual((entry["frames_done"], entry["pinned"], entry["far_face"]), (2, 9, 9))
            self.assertEqual(entry["vbd_iterations"], 100)
            self.assertAlmostEqual(entry["headline"]["shown"], 0.8)
            self.assertEqual(entry["metrics"], {"lateral_contraction": 0.8})
            self.assertAlmostEqual(entry["max_displacement_m"], 4 * h, places=6)
            self.assertFalse(entry["any_inverted"])
            for key in ("gif", "first", "last"):
                self.assertTrue((out / "fem_stretch" / entry[key]).is_file(), key)
            self.assertEqual(json.loads((out / "fem_stretch" / "stats.json").read_text())["name"], "fem_stretch")
            self.assertEqual(len(json.loads((out / "fem_stretch" / "frames.json").read_text())), 3)
            self.assertEqual((entry["frames"], entry["frame_stride"]), (3, 1))  # every frame fits the GIF budget
            self.assertEqual([e["name"] for e in G.saved_fem_entries(out)], ["fem_stretch"])
            full_size = (out / "fem_stretch" / entry["gif"]).stat().st_size
            thinned = G.render_fem_test(test, source, out, max_gif_bytes=1)  # over budget: every second frame
            self.assertEqual((thinned["frames"], thinned["frame_stride"]), (2, 2))
            self.assertLess((out / "fem_stretch" / thinned["gif"]).stat().st_size, full_size)
            # a shuffled corner order is refused rather than rendered wrongly
            shuffled = np.random.default_rng(0).permutation(len(rest))
            np.savez(
                source / "stretch" / "trajectory.npz",
                positions=positions[:, shuffled],
                times=np.arange(3) / 30.0,
                rest_positions=rest[shuffled],
                fixed_indices=corner_id[:, :, 0].ravel(),
                cell_corner_indices=cells,
            )
            with self.assertRaises(ValueError):
                G.load_fem_trajectory(source / "stretch" / "trajectory.npz")
            # a missing scenario becomes an error entry on the page, not a crash
            missing = G.render_fem_test(next(t for t in G.FEM_TESTS if t.name == "twist"), source, out)
            self.assertIn("FileNotFoundError", missing["error"])
            self.assertEqual([e["name"] for e in G.saved_fem_entries(out)], ["fem_stretch", "fem_twist"])

    def test_page_has_the_fem_section_after_the_cases(self):
        extension = next(t for t in G.FEM_TESTS if t.name == "extension")
        case = {
            "name": "box_held_face",
            "case": "held_face",
            "title": "Held",
            "body": "box",
            "cell_counts": [6, 6, 24],
            "cells": 864,
            "pin_spec": {"mode": "face", "face": 3},
            "manipulation": {"kind": "held"},
            "error": None,
            "wall_seconds": 1.0,
        }
        fem = {
            "name": "fem_extension",
            "scenario": "extension",
            "title": extension.title,
            "schedule": extension.schedule,
            "source": "/data/vbd_iter100_all/extension",
            "error": None,
            "cell_counts": [10, 10, 40],
            "cells": 4000,
            "particles": 4961,
            "tets": 20000,
            "pinned": 121,
            "far_face": 0,
            "seconds": 10.0,
            "vbd_iterations": 100,
            "frames_done": 300,
            "max_displacement_m": 0.0098,
            "final_displacement_m": 0.0098,
            "min_cell_jacobian": 0.99,
            "min_tet_volume_ratio": 0.985,
            "inverted_tets_max": 0,
            "any_inverted": False,
            "headline": G.fem_headline(extension, {"tip_displacement_final": 0.0097767}),
            "metrics": {"tip_displacement_final": 0.0097767},
            "gif": "fem_extension.gif",
            "first": "fem_extension_first.png",
            "last": "fem_extension_last.png",
            "frames": 301,
            "frame_stride": 1,
            "wall_seconds": 20.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            manifest = G.write_index(out, [case], "cpu", 3.0, "lido-pinning-modes-20261006", [fem])
            self.assertEqual([e["name"] for e in manifest["fem_tests"]], ["fem_extension"])
            saved = json.loads((out / "manifest.json").read_text())
            self.assertEqual(saved["fem_tests"][0]["headline"]["reference"], 9.81)
            self.assertEqual(saved["fem_settings"]["cell_counts"], [10, 10, 40])
            self.assertEqual(saved["fem_settings"]["material"]["E"], 5.0e5)
            page = (out / "index.html").read_text()
            self.assertIn(G.FEM_SECTION_TITLE, page)
            self.assertEqual(page.count(G.FEM_SECTION_TITLE), 1)
            self.assertLess(page.index("box_held_face"), page.index(G.FEM_SECTION_TITLE))  # pinning section first
            self.assertLess(page.index(G.FEM_SECTION_TITLE), page.index("fem_extension"))
            self.assertIn("<img src='fem_extension/fem_extension.gif'", page)
            self.assertIn(G._esc(extension.title), page)
            self.assertIn("300 frames (10 s)", page)  # the schedule line is on the page
            self.assertIn(
                "[10, 10, 40] cells of 25 mm, E 500000 Pa, nu 0.3, rho 1000 kg/m^3, eta 100 Pa s, dt 1/300 s", page
            )
            self.assertIn("100 iterations per substep", page)
            self.assertIn("/data/vbd_iter100_all", page)
            self.assertIn("tip displacement: <strong>9.78 mm</strong>", page)
            self.assertIn("analytic 9.81 mm (-0.3 %)", page)
            self.assertIn("max displacement 0.010 m", page)
            self.assertIn("min cell J 0.990", page)
            self.assertIn("element inverted: <span class='ok'>no</span>", page)
            self.assertNotIn("pin drift", page.split(G.FEM_SECTION_TITLE)[1])  # no pins drift in a recorded trajectory
            self.assertIn("<span class='muted'>—</span>", page)  # the case without stats


if __name__ == "__main__":
    unittest.main()
