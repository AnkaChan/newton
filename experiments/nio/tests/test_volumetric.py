# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""VolumetricNIO (design chapter 5): the iteration equals the legacy ``Step.query`` on one body in one world (the
pinned box in both output forms and both gradient inputs, the free box with the learned head), worlds do not couple,
the configuration and checkpoint resolution of 5.3, the history semantics of 5.6, and the capture of ``step`` on
both fusion paths."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import warp as wp

import newton
from experiments.lido.batch import Batch as LegacyBatch
from experiments.lido.fusion import Fusion as LegacyFusion
from experiments.lido.grid import Grid
from experiments.lido.network import Net as LegacyNet
from experiments.lido.step import Step as LegacyStep
from experiments.lido.structs import Material
from experiments.lido.units import lame, material_from_si
from experiments.nio import HexMesh, ModelBuilderNIO, NIOStateData, NIOTrainConfig, SolverNIO
from experiments.nio.volumetric import VolumetricConfig, VolumetricNIO

H, DT = 0.05, 1.0 / 300.0
E, NU, RHO, ETA = 1.0e5, 0.3, 1000.0, 50.0
GRAVITY = (0.0, -9.81, 0.0)
KE, KD, MU = 1.0e4, 10.0, 0.5  # the contact material of a world's shape (the conditioning channels kappa, beta, mu)
CELLS = (2, 2, 3)
SMALL = {
    "hidden_dim": 24,
    "num_heads": 2,
    "edge_hidden_dim": 12,
    "contact_hidden_dim": 8,
    "num_layers": 2,
    "translation_slots": 3,
    "translation_layers": 1,
}


def device():
    return "cuda:0" if wp.get_cuda_device_count() > 0 else "cpu"


def legacy_net(config: VolumetricConfig) -> LegacyNet:
    return LegacyNet(
        width=config.hidden_dim,
        heads=config.num_heads,
        edge_hidden=config.edge_hidden_dim,
        contact_width=config.contact_hidden_dim,
        edge_network=True,
        tokens_per_cell=config.contact_tokens_per_cell,
        edge_module="a02",
        edge_encoder_layers=1,
        edge_update_hidden=96,
        num_layers=config.num_layers,
        learned_translation=True,
        translation_slots=config.translation_slots,
        translation_layers=config.translation_layers,
        translation_mode="lognorm",
        contact_fusion="add",
        gradient_input=config.gradient_input,
        correction_direction=config.correction_direction,
        global_norm_start=config.global_norm_start,
        global_norm_source=config.global_norm_source,
        cell_norm_start=config.cell_norm_start,
    )


def randomise(module, seed, scale=0.05):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale * torch.randn(p.shape, generator=gen).to(p.device, p.dtype))


class LegacySide:
    """One legacy body (a box with `pins`) in a batch of one, prepared at a perturbed state: the reference."""

    def __init__(self, pins: str, config: VolumetricConfig, dev: str, seed: int = 0):
        torch_dev = torch.device(dev)
        g = Grid.build(CELLS, pins=pins, device=torch_dev)
        b = LegacyBatch.build([g], torch_dev, torch.float32)
        mat = material_from_si(
            E=E,
            nu=NU,
            rho=RHO,
            eta=ETA,
            gravity=GRAVITY,
            h=H,
            dt=DT,
            cell_count=g.C,
            sample_count=g.S,
            device=torch_dev,
        )
        b.material = Material.cat([mat])
        gen = torch.Generator().manual_seed(seed)
        rest = g.rest.clone()
        X = rest + 0.05 * torch.randn(b.N, 3, generator=gen).to(torch_dev)
        X[b.pinned] = rest[b.pinned]
        V = 0.02 * torch.randn(b.N, 3, generator=gen).to(torch_dev)
        V[b.pinned] = 0.0
        b.X, b.V, b.X_prev, b.x = X, V, X.clone(), X.clone()
        self.net = legacy_net(config).to(torch_dev)
        randomise(self.net, seed + 1)
        self.step = LegacyStep(
            self.net, LegacyFusion(), None, noise_prob=0.0, translation="learned", translation_cells="all"
        )
        self.step.prepare(b, torch.ones(1, dtype=torch.bool, device=torch_dev), None)
        self.grid, self.batch, self.mu_norm = g, b, float(mat.mu_norm)

    def query(self):
        """(displacement [N,3] cells, gX after) of one legacy query, committed."""
        out = self.step.query(self.batch)
        d = (out.cand_after - self.batch.x).detach().clone()
        self.step.commit(self.batch, out)
        return d, out.gX_after.detach().clone()


def new_model(pins: str, dev: str, cells=CELLS, worlds: int = 1, voxel_hole: bool = False, shift=0.5):
    """The same body on the chapter 1 builder: a box of `cells` (or a voxel body with one missing cell), pinned at
    its z = 0 face or free, one per world."""
    k_mu, k_lambda = lame(E, NU)
    b = ModelBuilderNIO(up_axis=newton.Axis.Y, gravity=GRAVITY)
    for w in range(worlds):
        b.begin_world()
        if voxel_hole:
            occupancy = np.ones(cells, dtype=bool)
            occupancy[1, 0, 0] = False
            mesh = HexMesh.create_from_voxels(occupancy, H)
        else:
            mesh = HexMesh.create_box(cells, H)
        body = b.add_nio_body(
            pos=(shift * w, 0.0, 0.0),
            rot=(0.0, 0.0, 0.0, 1.0),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            mesh=mesh,
            density=RHO,
            k_mu=k_mu,
            k_lambda=k_lambda,
            k_damp=ETA,
        )
        if pins == "zmin_face":
            b.pin_corners(body, mesh.corner_lattice[:, 2] == 0)
        b.end_world()
    return b.finalize(device=dev)


def corner_permutation(model, grid: Grid) -> torch.Tensor:
    """perm [N]: the legacy corner index of every corner of the (one-body) model."""
    lat = wp.to_torch(model.nio.corner_lattice).cpu().long()
    _nx, ny, nz = grid.cell_counts
    return (lat[:, 0] * (ny + 1) + lat[:, 1]) * (nz + 1) + lat[:, 2]


def cell_permutation(model, grid: Grid) -> torch.Tensor:
    lat = wp.to_torch(model.nio.hex_lattice).cpu().long()
    _nx, ny, nz = grid.cell_counts
    return (lat[:, 0] * ny + lat[:, 1]) * nz + lat[:, 2]


def state_data(legacy: LegacySide, perm: torch.Tensor, dev) -> NIOStateData:
    """The solver's view of the legacy step start, in SI, on `dev`."""
    b = legacy.batch
    to = lambda t: t[perm.to(t.device)].to(dev).contiguous()  # noqa: E731
    force_scale = legacy.mu_norm * H * H
    return NIOStateData(
        dt=DT,
        corner_q_prev=to(b.X) * H,
        corner_qd_prev=to(b.V) * (H / DT),
        inertia=to(b.Y) * H,
        corner_q=(to(b.x) * H).clone(),
        corner_forces=(-to(b.gX) * force_scale).clone(),
        contacts=None,
    )


class TestParityWithLegacyStep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def cases(self):
        yield "zmin_face", VolumetricConfig(**SMALL, gradient_input="local", correction_direction="cell_norm")
        yield "zmin_face", VolumetricConfig(**SMALL, gradient_input="fusion", correction_direction="cell_norm")
        yield "zmin_face", VolumetricConfig(**SMALL, correction_direction="global_norm", global_norm_source="pooled")
        yield "none", VolumetricConfig(**SMALL, gradient_input="local", correction_direction="cell_norm")
        yield "none", VolumetricConfig(**SMALL, correction_direction="global_norm", global_norm_source="translation")

    def test_two_iterations_equal_two_legacy_queries(self):
        dev = device()
        for pins, config in self.cases():
            with self.subTest(pins=pins, config=config.to_dict()):
                legacy = LegacySide(pins, config, dev)
                model = new_model(pins, dev)
                solver = SolverNIO(model, optimizer="volumetric", optimizer_options={"config": config})
                opt = solver.optimizer
                opt.load_state_dict(legacy.net.state_dict())
                perm = corner_permutation(model, legacy.grid)
                cells = cell_permutation(model, legacy.grid)
                data = state_data(legacy, perm, dev)
                opt.initialize(data)
                d_legacy, gX_after = legacy.query()
                with torch.no_grad():
                    d = opt.iterate(data, clear_history=True)
                self.assertTrue(torch.isfinite(d).all())
                self.assertGreater(d.abs().max().item(), 0.0)
                ref = (d_legacy[perm.to(d_legacy.device)] * H).to(dev)
                self.assertLess((d - ref).abs().max().item(), 1e-5 * max(1.0, ref.abs().max().item() / H) * H)
                opt.commit(d)
                self.assertLess((opt.hist_update - legacy.batch.hist_update[cells.to(dev)]).abs().max().item(), 1e-5)
                self.assertLess((opt.hist_grad - legacy.batch.hist_grad[cells.to(dev)]).abs().max().item(), 1e-4)
                self.assertTrue(bool(opt.hist_valid.all()))
                # the second iteration reads the history and the new iterate
                data.corner_q.add_(d)
                data.corner_forces.copy_(-gX_after[perm.to(gX_after.device)].to(dev) * legacy.mu_norm * H * H)
                d_legacy2, _ = legacy.query()
                with torch.no_grad():
                    d2 = opt.iterate(data, clear_history=False)
                ref2 = (d_legacy2[perm.to(d_legacy2.device)] * H).to(dev)
                self.assertLess((d2 - ref2).abs().max().item(), 1e-5 * max(1.0, ref2.abs().max().item() / H) * H)

    def test_a_fresh_optimizer_keeps_the_inertial_candidate(self):
        """Zero-initialised heads: no correction, no translation, so `step` reduces to the inertial prediction."""
        dev = device()
        for pins in ("zmin_face", "none"):
            with self.subTest(pins=pins):
                model = new_model(pins, dev)
                solver = SolverNIO(
                    model, optimizer="volumetric", optimizer_options={"config": VolumetricConfig(**SMALL)}, iterations=3
                )
                s0, s1 = model.state(), model.state()
                solver.step(s0, s1, None, None, DT)
                inertia = wp.to_torch(solver.inertia)
                np.testing.assert_allclose(wp.to_torch(s1.nio.corner_q).cpu().numpy(), inertia.cpu().numpy(), atol=1e-7)


class TestWorlds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_worlds_do_not_couple(self):
        """Two worlds of one free box each, the second shifted: world 0 moves as it does alone (decision 78)."""
        dev = device()
        config = VolumetricConfig(**SMALL, correction_direction="global_norm", global_norm_source="translation")
        single = new_model("none", dev, worlds=1)
        double = new_model("none", dev, worlds=2)
        solvers = [
            SolverNIO(m, optimizer="volumetric", optimizer_options={"config": config}, iterations=2)
            for m in (single, double)
        ]
        randomise(solvers[0].optimizer, 3)
        solvers[1].optimizer.load_state_dict(solvers[0].optimizer.state_dict())
        results = []
        n = int(single.nio.corner_body.shape[0])
        gen = torch.Generator().manual_seed(4)
        noise = [0.002 * torch.randn(n, 3, generator=gen).to(dev) for _ in range(2)]  # per world, the same in both
        for m, solver in zip((single, double), solvers, strict=True):
            s0, s1 = m.state(), m.state()
            q0 = wp.to_torch(s0.nio.corner_q)
            q0.add_(torch.cat(noise)[: q0.shape[0]])
            solver.step(s0, s1, None, None, DT)
            results.append(wp.to_torch(s1.nio.corner_q) - q0)
        self.assertGreater(results[0].abs().max().item(), 0.0)
        self.assertLess((results[1][:n] - results[0]).abs().max().item(), 1e-6)

    def test_a_non_finite_world_does_not_touch_the_other(self):
        """World 1 starts the step at NaN positions (its forces, features and embeddings are NaN): world 0 moves as it
        does alone and every row of it is finite (decision 78; review round 1 of PR #11)."""
        dev = device()
        config = VolumetricConfig(**SMALL, correction_direction="global_norm", global_norm_source="translation")
        single = new_model("none", dev, worlds=1)
        double = new_model("none", dev, worlds=2)
        solvers = [
            SolverNIO(m, optimizer="volumetric", optimizer_options={"config": config}, iterations=2)
            for m in (single, double)
        ]
        randomise(solvers[0].optimizer, 5)
        solvers[1].optimizer.load_state_dict(solvers[0].optimizer.state_dict())
        n = int(single.nio.corner_body.shape[0])
        results = []
        for m, solver in zip((single, double), solvers, strict=True):
            s0, s1 = m.state(), m.state()
            q0 = wp.to_torch(s0.nio.corner_q)
            if q0.shape[0] > n:
                q0[n:] = float("nan")
            start = q0.clone()
            solver.step(s0, s1, None, None, DT)
            results.append(wp.to_torch(s1.nio.corner_q) - start)
        self.assertTrue(bool(torch.isfinite(results[1][:n]).all()))
        self.assertGreater(results[0].abs().max().item(), 0.0)
        self.assertLess((results[1][:n] - results[0]).abs().max().item(), 1e-6)


class TestConfiguration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_config_round_trip_and_validation(self):
        config = VolumetricConfig(**SMALL)
        self.assertEqual(VolumetricConfig.from_dict(config.to_dict()), config)
        for bad in (
            {"correction_direction": "squash"},
            {"gradient_input": "picard"},
            {"global_norm_source": "query_slots"},
            {"context_window": "ring3"},
            {"num_layers": 0},
            {"hidden_dim": 25},
            {"cell_norm_start": 0.0},
            {"contact_hidden_dim": 7},  # the fixed two-head contact encoder (review round 1 of PR #11)
            {"correction_direction": "cell_norm", "global_norm_source": "translation"},  # 5.4: global_norm only
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                VolumetricConfig(**{**SMALL, **bad})
        with self.assertRaises(TypeError):
            VolumetricConfig.from_dict({**config.to_dict(), "max_step_size": 0.05})

    def test_checkpoint_fixes_the_config_and_loads_the_parameters(self):
        dev = device()
        model = new_model("zmin_face", dev)
        config = VolumetricConfig(**SMALL)
        source = SolverNIO(model, optimizer="volumetric", optimizer_options={"config": config}).optimizer
        randomise(source, 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ck.pt"
            torch.save(
                {
                    "optimizer_state": source.state_dict(),
                    "config": NIOTrainConfig(
                        optimizer="volumetric", optimizer_options={"config": config.to_dict()}
                    ).to_dict(),
                    "epoch": 0,
                },
                path,
            )
            loaded = SolverNIO(model, optimizer="volumetric", optimizer_options={"checkpoint": str(path)}).optimizer
            self.assertEqual(loaded.config, config)
            for (k, a), (_, b) in zip(source.state_dict().items(), loaded.state_dict().items(), strict=True):
                self.assertTrue(torch.equal(a.cpu(), b.cpu()), k)
            same = SolverNIO(
                model, optimizer="volumetric", optimizer_options={"checkpoint": str(path), "config": config}
            )
            self.assertEqual(same.optimizer.config, config)
            with self.assertRaises(ValueError):
                SolverNIO(
                    model,
                    optimizer="volumetric",
                    optimizer_options={
                        "checkpoint": str(path),
                        "config": VolumetricConfig(**{**SMALL, "num_layers": 1}),
                    },
                )

    def test_context_window_must_match_the_model(self):
        dev = device()
        model = new_model("zmin_face", dev)
        self.assertEqual(model.nio_context_window, "ring1")
        with self.assertRaises(ValueError):
            SolverNIO(
                model,
                optimizer="volumetric",
                optimizer_options={"config": VolumetricConfig(**SMALL, context_window="face")},
            )

    def test_the_optimizer_is_the_module_tree(self):
        """The parameter names are the legacy Net's (no prefix), so a saved network_state loads by name."""
        model = new_model("zmin_face", device())
        opt = SolverNIO(
            model, optimizer="volumetric", optimizer_options={"config": VolumetricConfig(**SMALL)}
        ).optimizer
        self.assertIsInstance(opt, VolumetricNIO)
        keys = set(opt.state_dict())
        self.assertIn("layers.0.qkv.weight", keys)
        self.assertIn("translation.head.bias", keys)
        self.assertIn("step_head.bias", keys)
        self.assertFalse(any(k.startswith("net.") for k in keys))
        self.assertFalse(any(k.startswith(("hist_", "fusion")) for k in keys))


class TestBind(unittest.TestCase):
    """The refusals and the step constants of `bind` and `initialize` (review round 1 of PR #11)."""

    @classmethod
    def setUpClass(cls):
        wp.init()

    def model(self, shape=False, **second_body):
        k_mu, k_lambda = lame(E, NU)
        b = ModelBuilderNIO(up_axis=newton.Axis.Y, gravity=GRAVITY)
        b.begin_world()
        for i, overrides in enumerate(({}, second_body)):
            material = {"density": RHO, "k_mu": k_mu, "k_lambda": k_lambda, "k_damp": ETA, **overrides}
            b.add_nio_body(
                pos=(0.5 * i, 0.0, 0.0),
                rot=(0.0, 0.0, 0.0, 1.0),
                scale=1.0,
                vel=(0.0, 0.0, 0.0),
                mesh=HexMesh.create_box(CELLS, H),
                **material,
            )
        if shape:
            b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(ke=KE, kd=KD, mu=MU, has_shape_collision=False))
        b.end_world()
        return b.finalize(device="cpu")

    def test_bind_refuses_a_massless_body(self):
        """Density 0 (chapter 1: every corner kinematic) has no centroid weights, no inertia group and no mass to
        log: refused by name instead of NaN features that would reach the other bodies of the world."""
        model = self.model(density=0.0)
        with self.assertRaisesRegex(ValueError, "density"):
            SolverNIO(model, optimizer="volumetric", optimizer_options={"config": VolumetricConfig(**SMALL)})

    def test_bind_refuses_a_non_positive_shear_modulus(self):
        model = self.model(k_mu=0.0)
        with self.assertRaisesRegex(ValueError, "k_mu"):
            SolverNIO(model, optimizer="volumetric", optimizer_options={"config": VolumetricConfig(**SMALL)})

    def test_conditioning_takes_the_world_shape_without_a_floor(self):
        """kappa = ke / (E h), beta = kd / (ke dt) and mu from the world's shape; 0, 0 and 0 without one (decision
        82); no clamp between the inputs and the channels."""
        for shape in (False, True):
            with self.subTest(shape=shape):
                model = self.model(shape=shape)
                solver = SolverNIO(
                    model, optimizer="volumetric", optimizer_options={"config": VolumetricConfig(**SMALL)}
                )
                s0, s1 = model.state(), model.state()
                solver.step(s0, s1, None, None, DT)
                cond = solver.optimizer.cond.cpu().numpy()
                kappa = KE / (E * H) if shape else 0.0
                beta = KD / (KE * DT) if shape else 0.0
                np.testing.assert_allclose(cond[:, 4], np.log1p(kappa), rtol=1e-5)
                np.testing.assert_allclose(cond[:, 5], beta, rtol=1e-5, atol=1e-7)
                np.testing.assert_allclose(cond[:, 6], MU if shape else 0.0, rtol=1e-6)


class TestHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_clear_reset_and_commit(self):
        dev = device()
        model = new_model("zmin_face", dev, worlds=2)
        solver = SolverNIO(
            model, optimizer="volumetric", optimizer_options={"config": VolumetricConfig(**SMALL)}, iterations=2
        )
        opt = solver.optimizer
        randomise(opt, 6)
        s0, s1 = model.state(), model.state()
        solver.step(s0, s1, None, None, DT)
        self.assertTrue(bool(opt.hist_valid.all()))
        self.assertGreater(opt.hist_update.abs().max().item(), 0.0)
        hex_body = wp.to_torch(model.nio.hex_body).long()
        mask = wp.array([False, True, False], dtype=wp.bool, device=dev)  # world 1 only (global slot last)
        solver.reset(s1, mask)
        self.assertEqual(opt.hist_valid.tolist(), [True, False])
        self.assertEqual(opt.hist_update[hex_body == 1].abs().max().item(), 0.0)
        self.assertGreater(opt.hist_update[hex_body == 0].abs().max().item(), 0.0)
        with torch.no_grad():
            opt.initialize(solver._data)
            opt.iterate(solver._data, clear_history=True)
        self.assertFalse(bool(opt.hist_valid.any()))
        self.assertEqual(opt.hist_grad.abs().max().item() + opt.hist_update.abs().max().item(), 0.0)


@unittest.skipUnless(torch.cuda.is_available(), "cuda")
class TestCapture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_step_is_capturable_on_both_fusion_paths(self):
        dev = "cuda:0"
        for name, voxel in (("kron", False), ("sparse", True)):
            with self.subTest(fusion=name):
                model = new_model("zmin_face", dev, voxel_hole=voxel, worlds=2)
                solver = SolverNIO(
                    model, optimizer="volumetric", optimizer_options={"config": VolumetricConfig(**SMALL)}, iterations=2
                )
                randomise(solver.optimizer, 7)
                self.assertEqual(
                    type(solver.optimizer.fusion).__name__, "KronChain" if name == "kron" else "BlockSparse"
                )
                s0, eager, captured = model.state(), model.state(), model.state()
                solver.step(s0, eager, None, None, DT)
                solver.step(s0, captured, None, None, DT)  # warm up every allocation on the capture path
                wp.synchronize_device(dev)
                with wp.ScopedCapture(device=dev) as capture:
                    solver.step(s0, captured, None, None, DT)
                self.assertIsNotNone(capture.graph)
                captured.nio.corner_q.zero_()
                wp.capture_launch(capture.graph)
                wp.synchronize_device(dev)
                np.testing.assert_allclose(
                    wp.to_torch(captured.nio.corner_q).cpu().numpy(),
                    wp.to_torch(eager.nio.corner_q).cpu().numpy(),
                    atol=1e-6,
                )
                self.assertGreater(
                    (wp.to_torch(eager.nio.corner_q) - wp.to_torch(s0.nio.corner_q)).abs().max().item(), 0.0
                )
                # the graph reads the step's inputs, not the captured values: other positions and velocities in,
                # the eager result of those inputs out (review round 1 of PR #11)
                gen = torch.Generator().manual_seed(11)
                q0, qd0 = wp.to_torch(s0.nio.corner_q), wp.to_torch(s0.nio.corner_qd)
                q0.add_(0.002 * torch.randn(q0.shape, generator=gen).to(dev))
                qd0.add_(0.05 * torch.randn(qd0.shape, generator=gen).to(dev))
                eager2 = model.state()
                solver.step(s0, eager2, None, None, DT)
                wp.synchronize_device(dev)
                wp.capture_launch(capture.graph)
                wp.synchronize_device(dev)
                self.assertGreater(
                    (wp.to_torch(eager2.nio.corner_q) - wp.to_torch(eager.nio.corner_q)).abs().max().item(), 1e-4
                )
                np.testing.assert_allclose(
                    wp.to_torch(captured.nio.corner_q).cpu().numpy(),
                    wp.to_torch(eager2.nio.corner_q).cpu().numpy(),
                    atol=1e-6,
                )


if __name__ == "__main__":
    unittest.main()
