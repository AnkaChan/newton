# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The fusion of chapter 5 (5.5, 5.6): the Kron chain, the block-sparse cuDSS factor and the dense reference agree
with each other and with the legacy ``Fusion`` on boxes; the centroid completion of a free body is exact; the
gradient projection is the adjoint of ``fuse`` (decision 77) and gauge independent; both solvers run under a CUDA
graph capture."""

import unittest

import torch
import warp as wp

from experiments.lido import fusion as legacy_fusion
from experiments.lido.batch import Batch as LegacyBatch
from experiments.lido.grid import Grid
from experiments.lido.structs import Material
from experiments.lido.units import material_from_si
from experiments.nio import fusion, hex

CUDA = torch.cuda.is_available()
SI = {"E": 1e5, "nu": 0.3, "rho": 1000.0, "eta": 50.0, "gravity": (0.0, -9.81, 0.0), "h": 0.05, "dt": 1.0 / 300.0}


def legacy_batch(grids, device="cpu", dtype=torch.float64):
    b = LegacyBatch.build(grids, device, dtype)
    mats = [material_from_si(cell_count=g.C, sample_count=g.S, device=device, dtype=dtype, **SI) for g in grids]
    b.material = Material.cat(mats)
    b.X = b.rest.to(dtype).clone()
    b.x = b.X.clone()
    return b


class Tables:
    """The chapter 1 tables of a list of legacy grids (one body each), on a device and dtype."""

    def __init__(self, grids, device="cpu", dtype=torch.float64):
        dev = torch.device(device)
        corner_off, cell_off = 0, 0
        hex_corners, lattice, pinned, mass, corner_body, hex_body, ref, shapes, free, kron = ([] for _ in range(10))
        for b, g in enumerate(grids):
            hex_corners.append(g.cells + corner_off)
            lattice.append(g.corner_lattice)
            pinned.append(g.pinned_mask)
            mass.append(g.mass.double() * SI["rho"] * SI["h"] ** 3)  # exact weights m_i / M (float64)
            corner_body.append(torch.full((g.P,), b, dtype=torch.long))
            hex_body.append(torch.full((g.C,), b, dtype=torch.long))
            ref.append(g.ref_corners + corner_off)
            shapes.append(torch.tensor(g.cell_counts))
            free.append(g.pinned.numel() == 0)
            kron.append(g.kind == "box" and g.pins in legacy_fusion.BOX_PINS)
            corner_off += g.P
            cell_off += g.C
        self.hex_corners = torch.cat(hex_corners).to(dev)
        self.corner_lattice = torch.cat(lattice).to(dev)
        self.lattice_shape = torch.stack(shapes).to(dev)
        self.pinned = torch.cat(pinned).to(dev)
        self.mass = torch.cat(mass).to(dev)
        self.corner_body = torch.cat(corner_body).to(dev)
        self.hex_body = torch.cat(hex_body).to(dev)
        self.ref_corners = torch.stack(ref).to(dev)
        self.free = torch.tensor(free).to(dev)
        self.kron = torch.tensor(kron).to(dev)
        self.N, self.C, self.B = int(self.pinned.numel()), int(self.hex_corners.shape[0]), len(grids)
        self.hc = hex.HexConstants.get(dev, dtype)
        self.device, self.dtype = dev, dtype

    def kron_chain(self):
        return fusion.KronChain(
            self.hex_corners,
            self.corner_lattice,
            self.lattice_shape,
            self.pinned,
            self.free,
            self.corner_body,
            self.mass,
            self.hc,
        )

    def dense(self):
        return fusion.Dense(
            self.hex_corners, self.pinned, self.free, self.ref_corners, self.corner_body, self.mass, self.hc
        )

    def block_sparse(self):
        return fusion.BlockSparse(
            self.hex_corners, self.pinned, self.free, self.ref_corners, self.corner_body, self.mass, self.hc
        )


def random_proposal(tables: Tables, gen):
    dm = torch.randn(tables.C, 7, 3, generator=gen).to(tables.device, tables.dtype)
    c_x = torch.randn(tables.B, 3, generator=gen).to(tables.device, tables.dtype)
    c_t = c_x + 0.1 * torch.randn(tables.B, 3, generator=gen).to(tables.device, tables.dtype)
    return dm, c_x, c_t


def centroid(tables: Tables, d):
    m = tables.mass.double()
    num = torch.zeros(tables.B, 3, dtype=torch.float64, device=d.device).index_add_(
        0, tables.corner_body, m[:, None] * d.double()
    )
    M = torch.zeros(tables.B, dtype=torch.float64, device=d.device).index_add_(0, tables.corner_body, m)
    return num / M[:, None]


class TestFusionCPU(unittest.TestCase):
    def grids(self):
        return [
            Grid.build((2, 2, 3), pins="zmin_face"),
            Grid.build((3, 2, 2), pins="none"),
            Grid.build((2, 3, 2), pins="x_faces"),
        ]

    def test_cell_block_equals_legacy(self):
        self.assertTrue(torch.allclose(fusion.cell_block(), legacy_fusion.cell_block()))

    def test_kron_dense_and_legacy_agree_on_fuse(self):
        gen = torch.Generator().manual_seed(0)
        grids = self.grids()
        tables = Tables(grids)
        dm, c_x, c_t = random_proposal(tables, gen)
        dF = hex.modes_to_gauss(dm, tables.hc)
        d_kron = tables.kron_chain().fuse(dF, c_x, c_t)
        d_dense = tables.dense().fuse(dF, c_x, c_t)
        self.assertLess((d_kron - d_dense).abs().max().item(), 1e-9)
        # the legacy loop on the same grids: one batch of three objects, the same proposal
        b = legacy_batch(grids)
        b.x = b.x + (c_x - centroid(tables, b.x).to(b.x.dtype))[tables.corner_body]  # legacy reads c(x) from x
        d_legacy = legacy_fusion.Fusion().fuse(b, dF, centroid_target=c_t)
        self.assertLess((d_kron - d_legacy).abs().max().item(), 1e-9)
        self.assertEqual(d_kron[tables.pinned].abs().max().item(), 0.0)

    def test_completion_hits_the_centroid_target_exactly(self):
        gen = torch.Generator().manual_seed(1)
        tables = Tables(self.grids())
        dm, c_x, c_t = random_proposal(tables, gen)
        d = tables.kron_chain().fuse(hex.modes_to_gauss(dm, tables.hc), c_x, c_t)
        c_d = centroid(tables, d)
        free = tables.free
        self.assertLess(((c_x + c_d.to(c_x.dtype) - c_t)[free]).abs().max().item(), 1e-12)

    def test_project_gradient_is_the_adjoint_of_fuse(self):
        """<g, fuse(modes_to_gauss(dm))> = <project_gradient(g), dm> for every dm and g: autograd through fuse
        equals the projection with the mass-weighted removal (F2, decision 77), on both solvers."""
        gen = torch.Generator().manual_seed(2)
        tables = Tables(self.grids())
        for make in (tables.kron_chain, tables.dense):
            with self.subTest(solver=make.__name__):
                solver = make()
                dm, c_x, c_t = random_proposal(tables, gen)
                dm.requires_grad_(True)
                g = torch.randn(tables.N, 3, generator=gen).to(tables.dtype)
                g[tables.pinned] = 0.0
                d = solver.fuse(hex.modes_to_gauss(dm, tables.hc), c_x, c_t)
                (g * d).sum().backward()
                projected = solver.project_gradient(g)
                self.assertLess((projected - dm.grad).abs().max().item() / dm.grad.abs().max().item(), 1e-10)

    def test_project_gradient_is_gauge_independent(self):
        """The Kron pseudo-inverse and the dense Dirichlet view pick different particular solutions on a free body;
        the projected gradient is the same (the right-hand side sums to zero per body)."""
        gen = torch.Generator().manual_seed(3)
        tables = Tables(self.grids())
        g = torch.randn(tables.N, 3, generator=gen).to(tables.dtype)
        g[tables.pinned] = 0.0
        a = tables.kron_chain().project_gradient(g)
        b = tables.dense().project_gradient(g)
        self.assertGreater(b.abs().max().item(), 0.0)
        self.assertLess((a - b).abs().max().item() / b.abs().max().item(), 1e-10)
        # and the legacy projection of the pinned bodies is unchanged (the removal only touches free bodies)
        legacy = legacy_fusion.Fusion().project_gradient(legacy_batch(self.grids()), g)
        pinned_cells = tables.free[tables.hex_body].logical_not()
        self.assertLess((a[pinned_cells] - legacy[pinned_cells]).abs().max().item(), 1e-9)

    def test_dense_solves_a_voxel_body(self):
        occupancy = torch.ones(3, 2, 2, dtype=torch.bool)
        occupancy[1, 0, 0] = False
        grids = [Grid.from_voxels(occupancy, "zmin_face"), Grid.from_voxels(occupancy, None)]
        tables = Tables(grids)
        self.assertFalse(bool(tables.kron.any()))
        gen = torch.Generator().manual_seed(4)
        dm, c_x, c_t = random_proposal(tables, gen)
        dF = hex.modes_to_gauss(dm, tables.hc)
        d = tables.dense().fuse(dF, c_x, c_t)
        d_legacy = legacy_fusion.Fusion(solver="dense").fuse(
            self._shift(legacy_batch(grids), tables, c_x), dF, centroid_target=c_t
        )
        self.assertLess((d - d_legacy).abs().max().item(), 1e-9)

    @staticmethod
    def _shift(b, tables, c_x):
        b.x = b.x + (c_x - centroid(tables, b.x).to(b.x.dtype))[tables.corner_body]
        return b

    def test_kron_chain_refuses_a_non_box_pattern(self):
        occupancy = torch.ones(2, 2, 2, dtype=torch.bool)
        occupancy[0, 0, 0] = False
        tables = Tables([Grid.from_voxels(occupancy, "zmin_face")])
        with self.assertRaises(ValueError):
            tables.kron_chain()


@unittest.skipUnless(CUDA, "cuda")
class TestFusionCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def grids(self):
        occupancy = torch.ones(3, 2, 2, dtype=torch.bool)
        occupancy[1, 0, 0] = False
        return [
            Grid.build((2, 2, 3), pins="zmin_face", device="cuda"),
            Grid.from_voxels(occupancy, None, device="cuda"),
            Grid.from_voxels(occupancy, "zmin_face", device="cuda"),
        ]

    def test_block_sparse_equals_dense(self):
        gen = torch.Generator().manual_seed(5)
        tables = Tables(self.grids(), device="cuda", dtype=torch.float32)
        dm, c_x, c_t = random_proposal(tables, gen)
        dF = hex.modes_to_gauss(dm, tables.hc)
        sparse = tables.block_sparse()
        try:
            d = sparse.fuse(dF, c_x, c_t)
            d_dense = tables.dense().fuse(dF, c_x, c_t)
            self.assertLess((d - d_dense).abs().max().item() / d_dense.abs().max().item(), 1e-4)
            g = torch.randn(tables.N, 3, generator=gen).to("cuda")
            g[tables.pinned] = 0.0
            p = sparse.project_gradient(g)
            p_dense = tables.dense().project_gradient(g)
            self.assertLess((p - p_dense).abs().max().item() / p_dense.abs().max().item(), 1e-4)
        finally:
            sparse.free()

    def test_block_sparse_backward_is_the_same_solve(self):
        gen = torch.Generator().manual_seed(6)
        tables = Tables(self.grids(), device="cuda", dtype=torch.float32)
        sparse = tables.block_sparse()
        try:
            dm, c_x, c_t = random_proposal(tables, gen)
            dm.requires_grad_(True)
            g = torch.randn(tables.N, 3, generator=gen).to("cuda")
            g[tables.pinned] = 0.0
            d = sparse.fuse(hex.modes_to_gauss(dm, tables.hc), c_x, c_t)
            (g * d).sum().backward()
            projected = sparse.project_gradient(g)
            self.assertLess((projected - dm.grad).abs().max().item() / dm.grad.abs().max().item(), 1e-4)
        finally:
            sparse.free()

    def test_both_solvers_run_under_capture(self):
        gen = torch.Generator().manual_seed(7)
        box = Tables(
            [Grid.build((2, 2, 3), pins="zmin_face", device="cuda"), Grid.build((2, 2, 2), pins="none", device="cuda")],
            device="cuda",
            dtype=torch.float32,
        )
        voxel = Tables(self.grids(), device="cuda", dtype=torch.float32)
        for name, tables, make in (("kron", box, box.kron_chain), ("sparse", voxel, voxel.block_sparse)):
            with self.subTest(solver=name):
                solver = make()
                try:
                    dm, c_x, c_t = random_proposal(tables, gen)
                    dF = hex.modes_to_gauss(dm, tables.hc)
                    out = torch.zeros(tables.N, 3, device="cuda")
                    stream = wp.stream_to_torch(wp.get_stream("cuda:0"))  # torch on Warp's stream, as SolverNIO.step
                    with torch.no_grad(), torch.cuda.stream(stream):
                        eager = solver.fuse(dF, c_x, c_t)
                        out.copy_(solver.fuse(dF, c_x, c_t))  # warm-up on the capture path
                        torch.cuda.synchronize()
                        with wp.ScopedCapture(device="cuda:0") as capture:
                            out.copy_(solver.fuse(dF, c_x, c_t))
                        out.zero_()
                        wp.capture_launch(capture.graph)
                        torch.cuda.synchronize()
                    self.assertLess((out - eager).abs().max().item(), 1e-6)
                finally:
                    solver.free()

    def test_block_sparse_handles_zero_and_one_kept_rows(self):
        """A fully pinned body (no kept row) and a body with one unpinned corner (one kept row, a [1, 3] right-hand
        side) solve on CUDA as on the dense path, forward and backward (review round 1 of PR #11)."""
        gen = torch.Generator().manual_seed(8)
        for kept in (0, 1):
            with self.subTest(kept_rows=kept):
                tables = Tables([Grid.build((2, 2, 2), pins="zmin_face", device="cuda")], device="cuda")
                tables.dtype = torch.float32
                tables.hc = hex.HexConstants.get(tables.device, torch.float32)
                pinned = torch.ones(tables.N, dtype=torch.bool, device="cuda")
                if kept == 1:
                    pinned[(tables.corner_lattice == 1).all(1)] = False  # the centre corner of the 2 x 2 x 2 box
                tables.pinned = pinned
                tables.free = torch.tensor([False], device="cuda")
                dm, c_x, c_t = random_proposal(tables, gen)
                dm.requires_grad_(True)
                dF = hex.modes_to_gauss(dm, tables.hc)
                sparse = tables.block_sparse()
                try:
                    d = sparse.fuse(dF, c_x, c_t)
                    d_dense = tables.dense().fuse(dF, c_x, c_t)
                    self.assertTrue(bool(torch.isfinite(d).all()))
                    self.assertEqual(d[pinned].abs().max().item(), 0.0)
                    self.assertEqual(int((d.abs().sum(1) > 0).sum()), kept)
                    self.assertLess((d - d_dense).abs().max().item(), 1e-5)
                    if (
                        kept
                    ):  # the backward solve on the same shapes (no kept row: a constant, nothing to differentiate)
                        (d * d).sum().backward()
                        self.assertTrue(bool(torch.isfinite(dm.grad).all()))
                    g = torch.randn(tables.N, 3, generator=gen).to("cuda")
                    self.assertTrue(bool(torch.isfinite(sparse.project_gradient(g)).all()))
                finally:
                    sparse.free()

    def test_a_failed_factorisation_releases_the_solver(self):
        """A cuDSS object whose plan or factorize raises is freed before the error propagates, and nothing of it is
        kept (review round 1 of PR #11): a counting stand-in for nvmath's DirectSolver."""
        from types import SimpleNamespace

        def fake_class(failing: str, made: list):
            class Fake:
                def __init__(self, *args, **kwargs):
                    self.freed = False
                    made.append(self)

                def plan(self):
                    if failing == "plan":
                        raise RuntimeError("injected plan failure")

                def factorize(self):
                    if failing == "factorize":
                        raise RuntimeError("injected factorize failure")

                def free(self):
                    self.freed = True

            return Fake

        for failing in ("plan", "factorize"):
            with self.subTest(failing=failing):
                made = []
                solver = object.__new__(fusion.CsrSolver)
                solver.solvers = {}
                solver.csr = None
                solver.device = torch.device("cuda:0")
                solver.sa = SimpleNamespace(
                    DirectSolver=fake_class(failing, made),
                    DirectSolverOptions=lambda **kw: kw,
                    DirectSolverMatrixType=SimpleNamespace(SPD="SPD"),
                )
                with self.assertRaises(RuntimeError):
                    solver._solver(3, torch.ones(2, 3, device="cuda"))
                self.assertEqual(len(made), 1)
                self.assertTrue(made[0].freed)
                self.assertEqual(solver.solvers, {})


if __name__ == "__main__":
    unittest.main()
