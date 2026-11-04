# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""ModelBuilderNIO.add_nio_body against today's path (`Grid.build`, `Grid.from_voxels`, `add_hex_body`)."""

import unittest

import numpy as np
import torch
import warp as wp

import newton
from experiments.lido import hex as hx
from experiments.lido.grid import Grid
from experiments.lido.newton_solver import add_hex_body
from experiments.nio import HexMesh, ModelBuilderNIO

H = 0.05
RHO, K_MU, K_LAMBDA, K_DAMP = 1000.0, 1.0e4, 2.0e4, 0.5
POS = (0.3, -0.2, 1.0)
ROT = (0.0, 0.0, 0.3826834, 0.9238795)  # 45 degrees about z
VEL = (0.1, 0.0, -0.2)
ACTIVE = int(newton.ParticleFlags.ACTIVE)


def rotate(q, v):
    """Rows of v rotated by the unit quaternion q = (x, y, z, w)."""
    x, y, z, w = (float(c) for c in q)
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return np.asarray(v, dtype=np.float64) @ r.T


def material_si():
    """E, nu of the Lame pair, for the old `add_hex_body` path."""
    e = K_MU * (3 * K_LAMBDA + 2 * K_MU) / (K_LAMBDA + K_MU)
    nu = K_LAMBDA / (2 * (K_LAMBDA + K_MU))
    return {"E": e, "nu": nu, "rho": RHO, "eta": K_DAMP}


def np_of(attr):
    return attr.numpy() if hasattr(attr, "numpy") else np.asarray(attr)


class TestAddNioBodyBox(unittest.TestCase):
    """One free box: every table against `Grid.build((2, 3, 4), "none")`."""

    @classmethod
    def setUpClass(cls):
        wp.init()
        cls.mesh = HexMesh.create_box((2, 3, 4), H)
        cls.grid = Grid.build((2, 3, 4), "none")
        cls.builder = ModelBuilderNIO()
        cls.body = cls.builder.add_nio_body(
            pos=POS,
            rot=ROT,
            scale=1.0,
            vel=VEL,
            mesh=cls.mesh,
            density=RHO,
            k_mu=K_MU,
            k_lambda=K_LAMBDA,
            k_damp=K_DAMP,
            label="box",
        )
        cls.model = cls.builder.finalize(device="cpu")
        cls.nio = cls.model.nio

    def test_counts(self):
        g, counts = self.grid, self.model.custom_frequency_counts
        self.assertEqual(self.body, 0)
        self.assertEqual(counts["nio:body"], 1)
        self.assertEqual(counts["nio:corner"], g.P)
        self.assertEqual(counts["nio:hex"], g.C)
        self.assertEqual(counts["nio:edge"], g.E)
        self.assertEqual(counts["nio:face"], g.S)
        self.assertEqual(counts["nio:proxy"], 4 * g.S)
        self.assertEqual(counts["nio:proxy_tri"], 2 * g.S)
        self.assertEqual(self.model.particle_count, 4 * g.S)
        self.assertEqual(self.model.tri_count, 2 * g.S)

    def test_body_row(self):
        n, g = self.nio, self.grid
        for name, value in (
            ("corner_start", 0),
            ("corner_count", g.P),
            ("particle_start", 0),
            ("particle_count", 4 * g.S),
            ("hex_start", 0),
            ("hex_count", g.C),
            ("edge_start", 0),
            ("edge_count", g.E),
            ("face_start", 0),
            ("face_count", g.S),
            ("proxy_start", 0),
            ("proxy_count", 4 * g.S),
            ("proxy_tri_start", 0),
            ("proxy_tri_count", 2 * g.S),
        ):
            self.assertEqual(int(np_of(getattr(n, "body_" + name))[0]), value, name)
        self.assertAlmostEqual(float(np_of(n.body_h)[0]), H, places=7)
        np.testing.assert_allclose(np_of(n.body_origin)[0], POS, atol=1e-7)
        np.testing.assert_allclose(np_of(n.body_rot)[0], ROT, atol=1e-7)
        np.testing.assert_array_equal(np_of(n.body_lattice_shape)[0], (2, 3, 4))
        for name, value in (("density", RHO), ("k_mu", K_MU), ("k_lambda", K_LAMBDA), ("k_damp", K_DAMP)):
            self.assertAlmostEqual(float(np_of(getattr(n, "body_" + name))[0]), value, places=3, msg=name)
        self.assertTrue(bool(np_of(n.body_free)[0]))
        self.assertTrue(bool(np_of(n.body_kron)[0]))  # a box without pins takes the Kron solve
        np.testing.assert_array_equal(np_of(n.body_ref_corners)[0], g.ref_corners.numpy())
        self.assertEqual(n.body_label[0], "box")

    def test_corner_table(self):
        n, g = self.nio, self.grid
        rest = g.rest.numpy() * H
        np.testing.assert_allclose(np_of(n.corner_rest), rest, atol=1e-6)
        np.testing.assert_array_equal(np_of(n.corner_lattice), g.corner_lattice.numpy())
        np.testing.assert_allclose(np_of(n.corner_mass), RHO * H**3 * g.mass.numpy(), rtol=1e-6)
        np.testing.assert_allclose(np_of(n.corner_inv_mass), 1.0 / (RHO * H**3 * g.mass.numpy()), rtol=1e-6)
        np.testing.assert_array_equal(np_of(n.corner_flags), np.full(g.P, ACTIVE, dtype=np.uint32))
        np.testing.assert_array_equal(np_of(n.corner_body), np.zeros(g.P, dtype=np.int32))
        np.testing.assert_allclose(np_of(n.corner_q), np.asarray(POS) + rotate(ROT, rest), atol=1e-6)
        np.testing.assert_allclose(np_of(n.corner_qd), np.tile(VEL, (g.P, 1)), atol=1e-7)

    def test_hex_table(self):
        n, g = self.nio, self.grid
        np.testing.assert_array_equal(np_of(n.hex_corners), g.cells.numpy())
        np.testing.assert_array_equal(np_of(n.hex_body), np.zeros(g.C, dtype=np.int32))
        np.testing.assert_array_equal(np_of(n.hex_lattice), g.voxel_index.numpy())
        bits = (g.exposed.numpy() * (1 << np.arange(6))).sum(1)
        np.testing.assert_array_equal(np_of(n.hex_exposed), bits)
        np.testing.assert_allclose(np_of(n.hex_k_mu), np.full(g.C, K_MU), rtol=1e-6)
        np.testing.assert_allclose(np_of(n.hex_k_lambda), np.full(g.C, K_LAMBDA), rtol=1e-6)
        np.testing.assert_allclose(np_of(n.hex_k_damp), np.full(g.C, K_DAMP), rtol=1e-6)

    def test_edge_table_is_the_ring1_graph_sorted_by_destination(self):
        n, g = self.nio, self.grid
        np.testing.assert_array_equal(np_of(n.edge_src), g.edges[0].numpy())
        np.testing.assert_array_equal(np_of(n.edge_dst), g.edges[1].numpy())
        np.testing.assert_allclose(np_of(n.edge_rest), g.edge_rest.numpy(), atol=1e-7)

    def test_face_table(self):
        n, s = self.nio, self.grid.samples
        np.testing.assert_array_equal(np_of(n.face_cell), s.cell.numpy())
        np.testing.assert_array_equal(np_of(n.face_side), s.face.numpy())
        np.testing.assert_array_equal(np_of(n.face_corners), s.corners.numpy())

    def test_default_proxy_is_the_exposed_surface_with_duplicated_corners(self):
        n, g, m = self.nio, self.grid, self.model
        quads = g.samples.corners.numpy()  # [S, 4] corner ids
        rest = g.rest.numpy() * H
        proxy_rest = rest[quads.reshape(-1)]  # one proxy vertex per (face, corner)
        np.testing.assert_allclose(m.particle_q.numpy(), np.asarray(POS) + rotate(ROT, proxy_rest), atol=1e-6)
        np.testing.assert_allclose(m.particle_qd.numpy(), np.tile(VEL, (4 * g.S, 1)), atol=1e-7)
        np.testing.assert_array_equal(m.particle_mass.numpy(), np.zeros(4 * g.S))
        np.testing.assert_array_equal(m.particle_inv_mass.numpy(), np.zeros(4 * g.S))
        np.testing.assert_allclose(m.particle_radius.numpy(), np.full(4 * g.S, 0.5 * H), rtol=1e-6)
        np.testing.assert_array_equal(m.particle_flags.numpy(), np.full(4 * g.S, ACTIVE, dtype=np.uint32))
        ids = np.arange(4 * g.S).reshape(-1, 4)
        tris = np.stack([ids[:, [0, 1, 2]], ids[:, [0, 2, 3]]], 1).reshape(-1, 3)
        np.testing.assert_array_equal(m.tri_indices.numpy(), tris)
        np.testing.assert_array_equal(np_of(n.proxy_particle), np.arange(4 * g.S))
        np.testing.assert_array_equal(np_of(n.proxy_cell), np.repeat(g.samples.cell.numpy(), 4))
        weights = np_of(n.proxy_weights)
        local = np.array(
            [
                list(g.cells[c].numpy()).index(k)
                for c, k in zip(np.repeat(g.samples.cell.numpy(), 4), quads.reshape(-1), strict=True)
            ]
        )
        np.testing.assert_allclose(weights, np.eye(8)[local], atol=1e-7)
        np.testing.assert_array_equal(np_of(n.proxy_body), np.zeros(4 * g.S, dtype=np.int32))
        np.testing.assert_array_equal(np_of(n.proxy_tri_vertices), tris)
        np.testing.assert_array_equal(np_of(n.particle_body), np.zeros(4 * g.S, dtype=np.int32))
        normals = np_of(n.proxy_normal_rest)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)
        outward = hx.FACE_NORMALS.numpy()[np.repeat(g.samples.face.numpy(), 4)]
        np.testing.assert_allclose(normals, outward, atol=1e-6)  # duplicated corners: one face per proxy vertex

    def test_state_carries_the_corner_state(self):
        state = self.model.state()
        np.testing.assert_allclose(state.nio.corner_q.numpy(), np_of(self.nio.corner_q), atol=1e-7)
        np.testing.assert_allclose(state.nio.corner_qd.numpy(), np_of(self.nio.corner_qd), atol=1e-7)
        state.nio.corner_q.zero_()
        self.assertFalse(np.allclose(np_of(self.nio.corner_q), 0.0))  # the state holds its own copy


class TestPinsAndTodaysPath(unittest.TestCase):
    def test_pin_corners_matches_add_hex_body(self):
        mesh = HexMesh.create_box((2, 3, 4), H)
        new = ModelBuilderNIO()
        b = new.add_nio_body(
            pos=POS,
            rot=ROT,
            scale=1.0,
            vel=(0, 0, 0),
            mesh=mesh,
            density=RHO,
            k_mu=K_MU,
            k_lambda=K_LAMBDA,
            k_damp=K_DAMP,
        )
        new.pin_corners(b, mesh.corner_lattice[:, 2] == 0)
        model = new.finalize(device="cpu")
        old = newton.ModelBuilder()
        add_hex_body(old, (2, 3, 4), H, pos=POS, rot=ROT, material=material_si(), pins="zmin_face")
        np.testing.assert_allclose(np_of(model.nio.corner_mass), np.asarray(old.particle_mass), rtol=1e-6)
        np.testing.assert_allclose(np_of(model.nio.corner_q), np.asarray(old.particle_q), atol=1e-6)
        pinned = mesh.corner_lattice[:, 2] == 0
        np.testing.assert_array_equal(np_of(model.nio.corner_inv_mass) == 0.0, pinned)
        flags = np_of(model.nio.corner_flags)
        np.testing.assert_array_equal(flags & ACTIVE == 0, pinned)
        grid = Grid.build((2, 3, 4), "zmin_face")
        self.assertFalse(bool(np_of(model.nio.body_free)[0]))
        self.assertTrue(bool(np_of(model.nio.body_kron)[0]))
        np.testing.assert_array_equal(np_of(model.nio.body_ref_corners)[0], grid.ref_corners.numpy())

    def test_pins_off_a_lattice_face_disable_kron(self):
        mesh = HexMesh.create_box((2, 2, 2), H)
        b = ModelBuilderNIO()
        body = b.add_nio_body(
            pos=(0, 0, 0),
            rot=(0, 0, 0, 1),
            scale=1.0,
            vel=(0, 0, 0),
            mesh=mesh,
            density=RHO,
            k_mu=K_MU,
            k_lambda=K_LAMBDA,
            k_damp=K_DAMP,
        )
        b.pin_corners(body, np.array([0, 1]))  # two corners: not a lattice face
        with self.assertWarns(UserWarning):  # reference_corners falls back to the first cell's corners
            model = b.finalize(device="cpu")
        self.assertFalse(bool(np_of(model.nio.body_free)[0]))
        self.assertFalse(bool(np_of(model.nio.body_kron)[0]))

    def test_voxel_body_matches_grid_from_voxels(self):
        occ = np.zeros((3, 2, 2), dtype=bool)
        occ[0] = True
        occ[1, 0, 0] = True
        occ[2, 0, 0] = True
        mesh = HexMesh.create_from_voxels(occ, H)
        grid = Grid.from_voxels(torch.from_numpy(occ), "zmin_face")
        b = ModelBuilderNIO()
        body = b.add_nio_body(
            pos=(0, 0, 0),
            rot=(0, 0, 0, 1),
            scale=1.0,
            vel=(0, 0, 0),
            mesh=mesh,
            density=RHO,
            k_mu=K_MU,
            k_lambda=K_LAMBDA,
            k_damp=K_DAMP,
        )
        b.pin_corners(body, mesh.corner_lattice[:, 2] == 0)
        model = b.finalize(device="cpu")
        n = model.nio
        self.assertEqual(model.custom_frequency_counts["nio:edge"], grid.E)
        np.testing.assert_array_equal(np_of(n.edge_src), grid.edges[0].numpy())
        np.testing.assert_array_equal(np_of(n.edge_dst), grid.edges[1].numpy())
        np.testing.assert_array_equal(np_of(n.face_corners), grid.samples.corners.numpy())
        np.testing.assert_allclose(
            np_of(n.corner_mass), RHO * H**3 * grid.mass.numpy() * (~grid.pinned_mask.numpy()), rtol=1e-6
        )
        self.assertFalse(bool(np_of(n.body_kron)[0]))  # not a box
        np.testing.assert_array_equal(np_of(n.body_ref_corners)[0], grid.ref_corners.numpy())


class TestCollisionMeshAndMaterial(unittest.TestCase):
    def test_given_collision_mesh_is_used_as_given(self):
        mesh = HexMesh.create_box((2, 2, 2), H)
        verts = np.array([[0.025, 0.025, 0.025], [0.075, 0.05, 0.05], [0.1, 0.1, 0.1]], dtype=np.float32)  # inside
        proxy = newton.Mesh(verts, np.array([0, 1, 2], dtype=np.int32), compute_inertia=False)
        b = ModelBuilderNIO()
        b.add_nio_body(
            pos=(0, 0, 0),
            rot=(0, 0, 0, 1),
            scale=1.0,
            vel=(0, 0, 0),
            mesh=mesh,
            collision_mesh=proxy,
            density=RHO,
            k_mu=K_MU,
            k_lambda=K_LAMBDA,
            k_damp=K_DAMP,
            particle_radius=0.01,
        )
        model = b.finalize(device="cpu")
        n = model.nio
        self.assertEqual(model.particle_count, 3)
        self.assertEqual(model.tri_count, 1)
        np.testing.assert_allclose(model.particle_q.numpy(), verts, atol=1e-6)
        np.testing.assert_allclose(model.particle_radius.numpy(), [0.01] * 3)
        weights, cells = np_of(n.proxy_weights), np_of(n.proxy_cell)
        np.testing.assert_allclose(weights.sum(1), 1.0, atol=1e-6)
        corners = np_of(n.hex_corners)[cells]  # [3, 8] corner ids
        rest = np_of(n.corner_rest)
        rebuilt = (weights[:, :, None] * rest[corners]).sum(1)
        np.testing.assert_allclose(rebuilt, verts, atol=1e-6)
        np.testing.assert_array_equal(np_of(n.proxy_tri_vertices), [[0, 1, 2]])

    def test_vertex_outside_the_body_is_rejected(self):
        mesh = HexMesh.create_box((2, 2, 2), H)
        proxy = newton.Mesh(
            np.array([[0.05, 0.05, 0.05], [0.05, 0.05, 0.2], [0.0, 0.0, 0.0]], dtype=np.float32),
            np.array([0, 1, 2], dtype=np.int32),
            compute_inertia=False,
        )
        b = ModelBuilderNIO()
        with self.assertRaises(ValueError):
            b.add_nio_body(
                pos=(0, 0, 0),
                rot=(0, 0, 0, 1),
                scale=1.0,
                vel=(0, 0, 0),
                mesh=mesh,
                collision_mesh=proxy,
                density=RHO,
                k_mu=K_MU,
                k_lambda=K_LAMBDA,
                k_damp=K_DAMP,
            )

    def test_material_resolution_order(self):
        mesh = HexMesh.create_box((2, 1, 1), H, k_mu=3.0, k_lambda=np.array([1.0, 2.0]), density=7.0)
        b = ModelBuilderNIO()
        b.add_nio_body(pos=(0, 0, 0), rot=(0, 0, 0, 1), scale=1.0, vel=(0, 0, 0), mesh=mesh, k_mu=5.0)
        model = b.finalize(device="cpu")
        n = model.nio
        np.testing.assert_allclose(np_of(n.hex_k_mu), [5.0, 5.0])  # argument over mesh
        np.testing.assert_allclose(np_of(n.hex_k_lambda), [1.0, 2.0])  # mesh, per cell
        np.testing.assert_allclose(np_of(n.hex_k_damp), [b.default_tet_k_damp] * 2)  # builder default
        self.assertAlmostEqual(float(np_of(n.body_density)[0]), 7.0)
        self.assertAlmostEqual(float(np_of(n.body_k_lambda)[0]), 1.5)  # per-cell arrays: the body row holds the mean

    def test_scale_applies_to_lattice_and_mass(self):
        mesh = HexMesh.create_box((1, 1, 1), H)
        b = ModelBuilderNIO()
        b.add_nio_body(
            pos=(0, 0, 0),
            rot=(0, 0, 0, 1),
            scale=2.0,
            vel=(0, 0, 0),
            mesh=mesh,
            density=RHO,
            k_mu=K_MU,
            k_lambda=K_LAMBDA,
            k_damp=K_DAMP,
        )
        model = b.finalize(device="cpu")
        self.assertAlmostEqual(float(np_of(model.nio.body_h)[0]), 2 * H, places=7)
        np.testing.assert_allclose(np_of(model.nio.corner_mass), np.full(8, RHO * (2 * H) ** 3 / 8), rtol=1e-6)
        np.testing.assert_allclose(model.particle_radius.numpy(), np.full(24, H), rtol=1e-6)  # 0.5 h with h scaled

    def test_rejects_other_mesh_types(self):
        b = ModelBuilderNIO()
        with self.assertRaises(TypeError):
            b.add_nio_body(pos=(0, 0, 0), rot=(0, 0, 0, 1), scale=1.0, vel=(0, 0, 0), mesh=object())


class TestTwoBodies(unittest.TestCase):
    def test_ranges_and_global_ids(self):
        box = HexMesh.create_box((2, 2, 2), H)
        occ = np.ones((1, 1, 3), dtype=bool)
        bar = HexMesh.create_from_voxels(occ, H)
        b = ModelBuilderNIO()
        b0 = b.add_nio_body(
            pos=(0, 0, 0),
            rot=(0, 0, 0, 1),
            scale=1.0,
            vel=(0, 0, 0),
            mesh=box,
            density=RHO,
            k_mu=K_MU,
            k_lambda=K_LAMBDA,
            k_damp=K_DAMP,
        )
        b1 = b.add_nio_body(
            pos=(1, 0, 0),
            rot=(0, 0, 0, 1),
            scale=1.0,
            vel=(0, 0, 0),
            mesh=bar,
            density=RHO,
            k_mu=K_MU,
            k_lambda=K_LAMBDA,
            k_damp=K_DAMP,
        )
        model = b.finalize(device="cpu")
        n = model.nio
        self.assertEqual((b0, b1), (0, 1))
        for table in ("corner", "hex", "edge", "face", "proxy", "proxy_tri", "particle"):
            start, count = np_of(getattr(n, f"body_{table}_start")), np_of(getattr(n, f"body_{table}_count"))
            self.assertEqual(int(start[1]), int(count[0]), table)
            total = model.particle_count if table == "particle" else model.custom_frequency_counts[f"nio:{table}"]
            self.assertEqual(int(start[1] + count[1]), total, table)
        c0, c1 = int(np_of(n.body_corner_start)[1]), int(np_of(n.body_corner_count)[1])
        h0 = int(np_of(n.body_hex_start)[1])
        np.testing.assert_array_equal(np_of(n.corner_body)[c0:], np.ones(c1, dtype=np.int32))
        self.assertTrue((np_of(n.hex_corners)[h0:] >= c0).all())
        self.assertTrue((np_of(n.face_corners)[int(np_of(n.body_face_start)[1]) :] >= c0).all())
        e0 = int(np_of(n.body_edge_start)[1])
        self.assertTrue((np_of(n.edge_src)[e0:] >= h0).all() and (np_of(n.edge_dst)[e0:] >= h0).all())
        p0 = int(np_of(n.body_proxy_start)[1])
        self.assertTrue((np_of(n.proxy_cell)[p0:] >= h0).all())
        np.testing.assert_array_equal(np_of(n.proxy_particle)[p0:], np.arange(p0, model.particle_count))
        np.testing.assert_array_equal(np_of(n.particle_body)[p0:], np.ones(model.particle_count - p0, dtype=np.int32))
        self.assertTrue((np_of(n.proxy_tri_vertices)[int(np_of(n.body_proxy_tri_start)[1]) :] >= p0).all())
        np.testing.assert_array_equal(np_of(n.body_ref_corners)[1] >= c0, [True, True, True])


class TestCustomAttributesForwarded(unittest.TestCase):
    def test_mesh_and_argument_attributes_land_on_the_tables(self):
        b = ModelBuilderNIO()
        b.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="corner_tag", frequency="nio:corner", dtype=wp.int32, namespace="user", default=-1
            )
        )
        b.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="hex_tag", frequency="nio:hex", dtype=wp.float32, namespace="user", default=0.0
            )
        )
        mesh = HexMesh.create_box((2, 1, 1), H, custom_attributes={"user:hex_tag": np.array([1.5, 2.5])})
        b.add_nio_body(
            pos=(0, 0, 0),
            rot=(0, 0, 0, 1),
            scale=1.0,
            vel=(0, 0, 0),
            mesh=mesh,
            density=RHO,
            k_mu=K_MU,
            k_lambda=K_LAMBDA,
            k_damp=K_DAMP,
            custom_attributes={"user:corner_tag": np.arange(12)},
        )
        model = b.finalize(device="cpu")
        np.testing.assert_allclose(model.user.hex_tag.numpy(), [1.5, 2.5])
        np.testing.assert_array_equal(model.user.corner_tag.numpy(), np.arange(12))


if __name__ == "__main__":
    unittest.main()


def _add(b, mesh, **kw):
    """add_nio_body with the test material; keyword arguments override."""
    args = {
        "pos": (0, 0, 0),
        "rot": (0, 0, 0, 1),
        "scale": 1.0,
        "vel": (0, 0, 0),
        "mesh": mesh,
        "density": RHO,
        "k_mu": K_MU,
        "k_lambda": K_LAMBDA,
        "k_damp": K_DAMP,
    }
    args.update(kw)
    return b.add_nio_body(**args)


class TestReviewRound1(unittest.TestCase):
    """The nine findings of the Codex review of PR #2 (2026-10-23), one scenario each."""

    def test_shifted_mesh_is_placed_as_add_soft_mesh_and_origin_is_lattice_zero(self):
        box = HexMesh.create_box((2, 2, 2), H)
        shift = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        mesh = HexMesh(box.vertices + shift, box.hex_indices)
        b = ModelBuilderNIO()
        _add(b, mesh, pos=POS, rot=ROT, scale=2.0)
        model = b.finalize(device="cpu")
        n = model.nio
        # vertices as add_soft_mesh places them: pos + R (scale x vertex)
        np.testing.assert_allclose(np_of(n.corner_q), np.asarray(POS) + rotate(ROT, 2.0 * mesh.vertices), atol=1e-5)
        # body_origin = world position of lattice corner (0, 0, 0) = pos + R (scale x mesh.origin)
        expected = np.asarray(POS) + rotate(ROT, 2.0 * shift[None, :])[0]
        np.testing.assert_allclose(np_of(n.body_origin)[0], expected, atol=1e-5)
        zero = np.nonzero((np_of(n.corner_lattice) == 0).all(axis=1))[0][0]
        np.testing.assert_allclose(np_of(n.corner_q)[zero], expected, atol=1e-5)

    def test_embedding_accepts_float32_vertices_on_the_far_face(self):
        mesh = HexMesh.create_box((18, 1, 1), 0.01)
        proxy = newton.Mesh(mesh.vertices, mesh.surface_tri_indices, compute_inertia=False)
        b = ModelBuilderNIO()
        _add(b, mesh, collision_mesh=proxy)
        model = b.finalize(device="cpu")
        n = model.nio
        weights, cells = np_of(n.proxy_weights), np_of(n.proxy_cell)
        np.testing.assert_allclose(weights.sum(1), 1.0, atol=1e-6)
        rebuilt = (weights[:, :, None] * np_of(n.corner_rest)[np_of(n.hex_corners)[cells]]).sum(1)
        np.testing.assert_allclose(rebuilt, mesh.vertices, atol=1e-6)

    def test_add_builder_offsets_every_index_column(self):
        mesh = HexMesh.create_box((2, 2, 2), 0.125)
        src = ModelBuilderNIO()
        _add(src, mesh)
        dst = ModelBuilderNIO()
        dst.add_builder(src)
        dst.add_builder(src)
        model = dst.finalize(device="cpu")
        n = model.nio
        P, C = mesh.vertex_count, mesh.hex_count
        S = len(mesh.surface_quad_cells)
        E = int(np_of(n.body_edge_count)[0])
        V, T = 4 * S, 2 * S
        for name, rows, offset in (
            ("hex_corners", C, P),
            ("face_corners", S, P),
            ("face_cell", S, C),
            ("edge_src", E, C),
            ("edge_dst", E, C),
            ("proxy_cell", V, C),
            ("proxy_particle", V, V),
            ("proxy_tri_vertices", T, V),
            ("body_ref_corners", 1, P),
        ):
            col = np_of(getattr(n, name))
            np.testing.assert_array_equal(col[rows:], col[:rows] + offset, err_msg=name)
        for name, rows in (("corner_body", P), ("hex_body", C), ("proxy_body", V), ("particle_body", V)):
            col = np_of(getattr(n, name))
            np.testing.assert_array_equal(col[:rows], 0, err_msg=name)
            np.testing.assert_array_equal(col[rows:], 1, err_msg=name)

    def test_reference_corners_do_not_depend_on_corner_numbering(self):
        box = HexMesh.create_box((2, 2, 2), H)
        P = box.vertex_count
        new_id = np.arange(P)[::-1]  # old corner i becomes corner P - 1 - i
        mesh = HexMesh(box.vertices[::-1].copy(), new_id[box.hex_indices].astype(np.int32))
        b = ModelBuilderNIO()
        body = _add(b, mesh)
        b.pin_corners(body, mesh.corner_lattice[:, 2] == 0)
        model = b.finalize(device="cpu")
        grid = Grid.build((2, 2, 2), "zmin_face")
        expected = grid.rest[grid.ref_corners].numpy()
        got = np_of(model.nio.corner_lattice)[np_of(model.nio.body_ref_corners)[0]]
        np.testing.assert_array_equal(got, expected)

    def test_ordinary_particles_between_bodies_are_allowed(self):
        mesh = HexMesh.create_box((2, 2, 2), H)
        b = ModelBuilderNIO()
        _add(b, mesh)
        b.add_particle((9.0, 9.0, 9.0), (0.0, 0.0, 0.0), 1.0)
        _add(b, mesh, pos=(1, 0, 0))
        model = b.finalize(device="cpu")
        n = model.nio
        V = int(np_of(n.body_particle_count)[0])
        self.assertEqual(int(np_of(n.body_particle_start)[1]), V + 1)
        pb = np_of(n.particle_body)
        self.assertEqual(int(pb[V]), -1)
        np.testing.assert_array_equal(pb[V + 1 :], 1)

    def test_argument_attribute_accepts_an_explicit_frequency(self):
        tag = newton.ModelBuilder.CustomAttribute(
            name="tag", dtype=wp.int32, frequency="nio:hex", namespace="user", default=0
        )
        mesh = HexMesh.create_box((1, 1, 1), H)  # one body, one cell: the length alone is ambiguous
        b = ModelBuilderNIO()
        b.add_custom_attribute(tag)
        with self.assertRaises(ValueError):
            _add(b, mesh, custom_attributes={"user:tag": np.array([7])})
        self.assertEqual(b._nio_count("corner"), 0)  # the rejected call left nothing behind
        _add(b, mesh, custom_attributes={"user:tag": (np.array([7]), "nio:hex")})
        model = b.finalize(device="cpu")
        np.testing.assert_array_equal(np_of(model.user.tag), [7])

    def test_rejected_proxy_leaves_no_rows(self):
        mesh = HexMesh.create_box((2, 2, 2), 0.125)
        bad = newton.Mesh(
            np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=np.float32),
            np.array([0, 1, 2], dtype=np.int32),
            compute_inertia=False,
        )
        b = ModelBuilderNIO()
        with self.assertRaises(ValueError):
            _add(b, mesh, collision_mesh=bad)
        for table in ("body", "corner", "hex", "edge", "face", "proxy", "proxy_tri"):
            self.assertEqual(b._nio_count(table), 0, table)
        self.assertEqual(b.particle_count, 0)
        _add(b, mesh)
        model = b.finalize(device="cpu")
        self.assertEqual(int(np_of(model.nio.body_corner_start)[0]), 0)
        self.assertEqual(model.custom_frequency_counts["nio:corner"], 27)

    def test_zero_density_body_is_not_free(self):
        mesh = HexMesh.create_box((2, 2, 2), H)
        b = ModelBuilderNIO()
        _add(b, mesh, density=0.0)
        model = b.finalize(device="cpu")
        np.testing.assert_array_equal(np_of(model.nio.corner_inv_mass), 0.0)
        self.assertFalse(bool(np_of(model.nio.body_free)[0]))
        self.assertFalse(bool(np_of(model.nio.body_kron)[0]))

    def test_finalize_rejects_invalid_references(self):
        mesh = HexMesh.create_box((2, 2, 2), H)
        b = ModelBuilderNIO()
        with self.assertRaises(ValueError):  # a user attribute may not overwrite a nio table column
            _add(b, mesh, custom_attributes={"nio:hex_corners": np.full((mesh.hex_count, 8), -1)})
        b = ModelBuilderNIO()
        _add(b, mesh)
        _add(b, mesh, pos=(1, 0, 0))
        model = b.finalize(device="cpu")
        n = model.nio
        P, C = mesh.vertex_count, mesh.hex_count

        def corrupted(name, edit):
            arr = np_of(getattr(n, name)).copy()
            edit(arr)
            return arr

        cases = {
            "hex_corners below zero": ("hex_corners", lambda a: a.__setitem__((0, 0), -1)),
            "hex_corners of body 1 inside body 0": ("hex_corners", lambda a: a.__setitem__(C, a[0])),
            "face_cell out of range": ("face_cell", lambda a: a.__setitem__(0, 99999)),
            "face_cell of body 0 in body 1": ("face_cell", lambda a: a.__setitem__(0, C)),
            "proxy_tri_vertices out of range": ("proxy_tri_vertices", lambda a: a.__setitem__((0, 0), 99999)),
            "proxy_cell of body 1 in body 0": ("proxy_cell", lambda a: a.__setitem__(len(a) - 1, 0)),
            "edge_dst of body 0 in body 1": ("edge_dst", lambda a: a.__setitem__(0, C)),
            "corner_body wrong": ("corner_body", lambda a: a.__setitem__(P, 0)),
        }
        for label, (name, edit) in cases.items():
            good = np_of(getattr(n, name)).copy()
            getattr(n, name).assign(corrupted(name, edit))
            with self.assertRaises(ValueError, msg=label):
                ModelBuilderNIO._check_nio_tables(model)
            getattr(n, name).assign(good)
        ModelBuilderNIO._check_nio_tables(model)  # restored tables pass


class TestBodyWorld(unittest.TestCase):
    """Chapter 2 amendment: nio:body_world records the builder's world context of the body (gravity per world)."""

    def test_body_world_follows_the_world_context(self):
        mesh = HexMesh.create_box((1, 1, 1), H)
        b = ModelBuilderNIO()
        _add(b, mesh)  # outside any world: global, -1
        b.begin_world(gravity=(0.0, 0.0, -1.0))
        _add(b, mesh, pos=(1, 0, 0))
        b.end_world()
        model = b.finalize(device="cpu")
        np.testing.assert_array_equal(np_of(model.nio.body_world), [-1, 0])
        self.assertEqual(model.gravity.numpy().shape[0], 2)


class TestChapter5Amendments(unittest.TestCase):
    """Chapter 1 amendments of the chapter 5 design round: the model carries the context window of its cell graph,
    and a body whose hex set is not connected is rejected (one fusion system per body needs a connected body)."""

    def test_finalize_records_the_context_window_on_the_model(self):
        for window in ("ring1", "face"):
            b = ModelBuilderNIO()
            b.nio_context_window = window
            b.add_nio_body(
                pos=(0.0, 0.0, 0.0),
                rot=(0.0, 0.0, 0.0, 1.0),
                scale=1.0,
                vel=(0.0, 0.0, 0.0),
                mesh=HexMesh.create_box((2, 2, 2), 0.05),
            )
            model = b.finalize(device="cpu")
            self.assertEqual(model.nio_context_window, window)

    def test_add_nio_body_rejects_a_disconnected_hex_set(self):
        occupancy = np.zeros((3, 1, 1), dtype=bool)
        occupancy[0, 0, 0] = True
        occupancy[2, 0, 0] = True  # two blocks that share no corner
        mesh = HexMesh.create_from_voxels(occupancy, 0.05)
        b = ModelBuilderNIO()
        with self.assertRaises(ValueError):
            b.add_nio_body(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), scale=1.0, vel=(0.0, 0.0, 0.0), mesh=mesh)
        self.assertEqual(b._nio_count("body"), 0)  # a rejected call leaves no rows
        # cells that share one corner only are connected through it
        occupancy = np.zeros((2, 2, 1), dtype=bool)
        occupancy[0, 0, 0] = True
        occupancy[1, 1, 0] = True
        b.add_nio_body(
            pos=(0.0, 0.0, 0.0),
            rot=(0.0, 0.0, 0.0, 1.0),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            mesh=HexMesh.create_from_voxels(occupancy, 0.05),
        )
        self.assertEqual(b._nio_count("body"), 1)

    def test_the_model_carries_the_window_of_its_rows(self):
        """`nio:body_context_window` records the window every body's edges were built with: the model advertises
        that window, a later option change does not rewrite it, a second window is refused, and rows copied with
        `add_builder` keep theirs (review round 1 of PR #11)."""
        box = HexMesh.create_box((2, 2, 2), 0.05)

        def add(b):
            return b.add_nio_body(
                pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), scale=1.0, vel=(0.0, 0.0, 0.0), mesh=box
            )

        b = ModelBuilderNIO()
        b.nio_context_window = "face"
        add(b)
        b.nio_context_window = "ring1"  # changed after the body: the stored edges are the face graph
        with self.assertRaises(ValueError):
            add(b)  # a second window in one model
        self.assertEqual(b._nio_count("body"), 1)
        model = b.finalize(device="cpu")
        self.assertEqual(model.nio_context_window, "face")
        self.assertEqual(np_of(model.nio.body_context_window).tolist(), [0])  # NEIGHBOURHOODS.index("face")
        src = ModelBuilderNIO()
        src.nio_context_window = "face"
        add(src)
        dst = ModelBuilderNIO()  # the default ring1, no body yet: the copied rows decide
        dst.add_builder(src)
        self.assertEqual(dst.finalize(device="cpu").nio_context_window, "face")
        dst = ModelBuilderNIO()
        add(dst)  # a ring1 body
        dst.add_builder(src)  # face rows next to it
        with self.assertRaises(ValueError):
            dst.finalize(device="cpu")
