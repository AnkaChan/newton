# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""HexMesh against the lattice of `experiments.lido.grid.Grid`, the oracle of chapter 1."""

import os
import tempfile
import unittest

import numpy as np
import torch

from experiments.lido import hex as hx
from experiments.lido.grid import Grid
from experiments.nio.hex_mesh import HexMesh


class TestHexMeshBox(unittest.TestCase):
    def setUp(self):
        self.h = 0.05
        self.mesh = HexMesh.create_box((2, 3, 4), self.h)
        self.grid = Grid.build((2, 3, 4), "none")

    def test_counts(self):
        m = self.mesh
        self.assertEqual((m.vertex_count, m.hex_count), (60, 24))
        self.assertEqual(m.surface_quad_indices.shape, (4 * 52,))
        self.assertEqual(m.surface_tri_indices.shape, (6 * 52,))
        self.assertEqual(m.lattice_shape, (2, 3, 4))
        self.assertAlmostEqual(m.h, self.h, places=7)
        self.assertEqual(m.vertices.dtype, np.float32)
        self.assertEqual(m.hex_indices.dtype, np.int32)

    def test_lattice_matches_grid(self):
        np.testing.assert_array_equal(self.mesh.corner_lattice, self.grid.corner_lattice.numpy())
        np.testing.assert_array_equal(self.mesh.cell_lattice, self.grid.voxel_index.numpy())
        np.testing.assert_array_equal(self.mesh.hex_indices.reshape(-1, 8), self.grid.cells.numpy())
        np.testing.assert_allclose(self.mesh.vertices, self.grid.rest.numpy() * self.h, rtol=0, atol=1e-6)
        np.testing.assert_allclose(self.mesh.origin, [0.0, 0.0, 0.0], atol=1e-7)

    def test_surface_matches_grid_samples(self):
        s = self.grid.samples
        np.testing.assert_array_equal(self.mesh.surface_quad_cells, s.cell.numpy())
        np.testing.assert_array_equal(self.mesh.surface_quad_sides, s.face.numpy())
        np.testing.assert_array_equal(self.mesh.surface_quad_indices.reshape(-1, 4), s.corners.numpy())
        quads = self.mesh.surface_quad_indices.reshape(-1, 4)
        tris = self.mesh.surface_tri_indices.reshape(-1, 2, 3)
        np.testing.assert_array_equal(tris[:, 0], quads[:, [0, 1, 2]])
        np.testing.assert_array_equal(tris[:, 1], quads[:, [0, 2, 3]])

    def test_quads_run_counter_clockwise_around_the_outward_normal(self):
        v = self.mesh.vertices
        quads = self.mesh.surface_quad_indices.reshape(-1, 4)
        n = np.cross(v[quads[:, 1]] - v[quads[:, 0]], v[quads[:, 2]] - v[quads[:, 0]])
        expected = hx.FACE_NORMALS.numpy()[self.mesh.surface_quad_sides]
        self.assertTrue(np.all((n * expected).sum(1) > 0))

    def test_lattice_is_derived_from_the_vertices(self):
        # a shifted mesh with renumbered vertices has the same lattice, origin at the shift
        rng = np.random.default_rng(0)
        perm = rng.permutation(self.mesh.vertex_count)
        inv = np.empty_like(perm)
        inv[perm] = np.arange(perm.size)
        verts = self.mesh.vertices[perm] + np.array([1.0, -2.0, 0.5], dtype=np.float32)
        m = HexMesh(verts, inv[self.mesh.hex_indices])
        self.assertAlmostEqual(m.h, self.h, places=6)
        np.testing.assert_allclose(m.origin, [1.0, -2.0, 0.5], atol=1e-6)
        np.testing.assert_array_equal(m.corner_lattice, self.mesh.corner_lattice[perm])
        np.testing.assert_array_equal(m.cell_lattice, self.mesh.cell_lattice)
        self.assertEqual(m.surface_quad_indices.size, self.mesh.surface_quad_indices.size)

    def test_rejects_non_cubic_cells(self):
        stretched = self.mesh.vertices.copy()
        stretched[:, 0] *= 2.0
        with self.assertRaises(ValueError):
            HexMesh(stretched, self.mesh.hex_indices)
        sheared = self.mesh.vertices.copy()
        sheared[:, 0] += 0.3 * sheared[:, 2]
        with self.assertRaises(ValueError):
            HexMesh(sheared, self.mesh.hex_indices)

    def test_index_checks(self):
        with self.assertRaises(ValueError):
            HexMesh(self.mesh.vertices, self.mesh.hex_indices[:-1])
        bad = self.mesh.hex_indices.copy()
        bad[0] = 999
        with self.assertRaises(ValueError):
            HexMesh(self.mesh.vertices, bad)
        twice = np.concatenate([self.mesh.hex_indices, self.mesh.hex_indices[:8]])
        with self.assertRaises(ValueError):
            HexMesh(self.mesh.vertices, twice)

    def test_material_broadcast(self):
        m = HexMesh.create_box((2, 2, 2), 0.1, k_mu=10.0, k_lambda=np.arange(8.0), density=3.0)
        np.testing.assert_array_equal(m.k_mu, np.full(8, 10.0, dtype=np.float32))
        np.testing.assert_array_equal(m.k_lambda, np.arange(8, dtype=np.float32))
        self.assertIsNone(m.k_damp)
        self.assertEqual(m.density, 3.0)
        with self.assertRaises(ValueError):
            HexMesh.create_box((2, 2, 2), 0.1, k_mu=np.arange(5.0))

    def test_custom_attribute_frequencies(self):
        m = HexMesh.create_box(
            (2, 3, 4), 0.1, custom_attributes={"a": np.zeros(60), "b": np.zeros(24), "c": np.zeros(52)}
        )
        self.assertEqual(m.custom_attributes["a"][1], "nio:corner")
        self.assertEqual(m.custom_attributes["b"][1], "nio:hex")
        self.assertEqual(m.custom_attributes["c"][1], "nio:face")
        with self.assertRaises(ValueError):
            HexMesh.create_box((2, 3, 4), 0.1, custom_attributes={"hex_indices": np.zeros(24)})
        with self.assertRaises(ValueError):
            HexMesh.create_box((1, 1, 1), 0.1, custom_attributes={"x": np.zeros(7)})

    def test_equality_and_hash(self):
        a = HexMesh.create_box((2, 2, 2), 0.1)
        b = HexMesh.create_box((2, 2, 2), 0.1)
        c = HexMesh.create_box((2, 2, 3), 0.1)
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertNotEqual(a, c)


class TestHexMeshVoxels(unittest.TestCase):
    def test_matches_grid_from_voxels(self):
        occ = np.zeros((3, 2, 2), dtype=bool)
        occ[0, :, :] = True
        occ[1, 0, 0] = True
        occ[2, 0, 0] = True  # an L shape
        m = HexMesh.create_from_voxels(occ, 0.2)
        g = Grid.from_voxels(torch.from_numpy(occ), "none")
        self.assertEqual((m.vertex_count, m.hex_count), (g.P, g.C))
        np.testing.assert_array_equal(m.hex_indices.reshape(-1, 8), g.cells.numpy())
        np.testing.assert_array_equal(m.corner_lattice, g.corner_lattice.numpy())
        np.testing.assert_array_equal(m.cell_lattice, g.voxel_index.numpy())
        np.testing.assert_array_equal(m.surface_quad_cells, g.samples.cell.numpy())
        np.testing.assert_array_equal(m.surface_quad_sides, g.samples.face.numpy())
        np.testing.assert_array_equal(m.surface_quad_indices.reshape(-1, 4), g.samples.corners.numpy())
        self.assertEqual(m.lattice_shape, (3, 2, 2))
        np.testing.assert_allclose(m.vertices, g.rest.numpy() * 0.2, atol=1e-6)

    def test_empty_occupancy_rejected(self):
        with self.assertRaises(ValueError):
            HexMesh.create_from_voxels(np.zeros((2, 2, 2), dtype=bool), 0.1)


class TestHexMeshFiles(unittest.TestCase):
    def test_npz_round_trip(self):
        m = HexMesh.create_box((2, 3, 1), 0.1, k_mu=5.0, density=2.0, custom_attributes={"tag": np.arange(6)})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "box.npz")
            m.save(path)
            r = HexMesh.create_from_file(path)
        self.assertEqual(m, r)
        np.testing.assert_array_equal(r.k_mu, m.k_mu)
        self.assertIsNone(r.k_lambda)
        self.assertEqual(r.density, 2.0)
        np.testing.assert_array_equal(r.custom_attributes["tag"][0], np.arange(6))
        self.assertEqual(r.custom_attributes["tag"][1], "nio:hex")

    def test_vtu_round_trip(self):
        m = HexMesh.create_box((2, 1, 1), 0.1, k_mu=5.0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "box.vtu")
            m.save(path)
            r = HexMesh.create_from_file(path)
        self.assertEqual(m, r)  # the VTK hexahedron corner order is converted on the way out and back
        np.testing.assert_array_equal(r.k_mu, m.k_mu)


if __name__ == "__main__":
    unittest.main()
