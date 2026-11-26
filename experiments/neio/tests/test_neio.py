# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests of NeIO stage 1 (design ``notes/neio``): checkpoint loading, network parity with the source code, frame
equivariance, the force pass, the options and the solver's guards.

Run: ``uv run --extra dev --extra torch-cu12 -m unittest experiments.neio.tests.test_neio``
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import warp as wp

import newton
from experiments.neio import NeIOOptimizer, SolverNeIO, load_neio_checkpoint
from experiments.neio import kernels as K
from experiments.neio.network import Graph, group_rms, history_features, soft_clip
from experiments.neio.rigid import body_lengths, quat_rotate, quat_rotate_inv

REFERENCE = Path(__file__).resolve().parents[2] / "neio-reference"
RIGID = str(REFERENCE / "checkpoints" / "rigid_c" / "weights_80000.pt")
RIGID_WINDOW = str(REFERENCE / "checkpoints" / "rigid_e" / "weights_270000.pt")  # reads the last three iterations
# rotation as an arc length, start step scale as a multiple of the body size, two step scales from the scale head
RIGID_TWO_SCALES = str(REFERENCE / "checkpoints" / "rigid_two_scales" / "weights_40000.pt")
DEFORMABLE = str(REFERENCE / "checkpoints" / "particle_local_iso_500k" / "weights_500000.pt")
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
TORCH = torch.device("cuda" if DEVICE.startswith("cuda") else "cpu")
MARGIN = 0.0025


def shape_cfg(ke=3.0e4, kd=0.0, mu=0.6):
    cfg = newton.ModelBuilder.ShapeConfig()
    cfg.ke, cfg.kd, cfg.mu, cfg.margin = ke, kd, mu, MARGIN
    return cfg


def options(kind: str, **more) -> dict:
    return dict(checkpoint=RIGID if kind == "rigid" else DEFORMABLE, inference="torch", **more)


def cloth_model(n=8, fix_left=False):
    b = newton.ModelBuilder()
    cell = 0.02
    b.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 1.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        cell_x=cell,
        cell_y=cell,
        mass=0.2 * cell * cell,
        fix_left=fix_left,
        tri_ke=10.0,
        tri_ka=20.0,
        tri_kd=0.0,
        edge_ke=1.0e-3,
        edge_kd=0.0,
        particle_radius=0.004,
    )
    b.color()
    return b.finalize(device=DEVICE)


def chain_model(links=3, free_boxes=0, ground=False):
    b = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(b)
    if ground:
        b.add_ground_plane(cfg=shape_cfg())
    hx = 0.1
    joints, prev = [], -1
    for i in range(links):
        link = b.add_link(xform=wp.transform(wp.vec3(hx + 2 * hx * i, 0.0, 1.5), wp.quat_identity()))
        b.add_shape_box(link, hx=hx, hy=0.03, hz=0.03, cfg=shape_cfg())
        px = (
            wp.transform(wp.vec3(0.0, 0.0, 1.5), wp.quat_identity())
            if prev < 0
            else wp.transform(wp.vec3(hx, 0, 0), wp.quat_identity())
        )
        joints.append(
            b.add_joint_revolute(
                parent=prev,
                child=link,
                axis=wp.vec3(0, 1, 0),
                parent_xform=px,
                child_xform=wp.transform(wp.vec3(-hx, 0, 0), wp.quat_identity()),
                custom_attributes={"vbd:joint_is_hard": 0},
            )
        )
        prev = link
    if joints:
        b.add_articulation(joints)
    for i in range(free_boxes):
        body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.5 + 0.3 * i, 0.058), wp.quat_identity()))
        b.add_shape_box(body, hx=0.06, hy=0.06, hz=0.05, cfg=shape_cfg())
    b.color()
    return b.finalize(device=DEVICE)


def run(solver, model, steps, dt, contacts=None):
    s0, s1, control = model.state(), model.state(), model.control()
    if model.joint_count:
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    for _ in range(steps):
        s0.clear_forces()
        solver.step(s0, s1, control, contacts, dt)
        s0, s1 = s1, s0
    return s0


@unittest.skipUnless(DEVICE.startswith("cuda"), "NeIO tests need a CUDA device")
class TestCheckpoints(unittest.TestCase):
    def test_both_checkpoints_load_strict(self):
        rigid = load_neio_checkpoint(RIGID, "rigid")
        deformable = load_neio_checkpoint(DEFORMABLE, "deformable")
        self.assertEqual((rigid.input_size, rigid.width, rigid.vector_size, rigid.scale_size), (18, 192, 6, 6))
        self.assertEqual(
            (deformable.input_size, deformable.width, deformable.vector_size, deformable.scale_size), (9, 96, 3, 1)
        )
        self.assertEqual(sum(p.numel() for p in rigid.parameters()), 451212)
        self.assertAlmostEqual(rigid.initial_scale, 1.0e-4)
        window = load_neio_checkpoint(RIGID_WINDOW, "rigid")
        self.assertEqual((window.history_window, window.input_size), (3, 42))
        self.assertEqual(sum(p.numel() for p in window.parameters()), 455820)

    def test_unsupported_config_value_raises(self):
        saved = torch.load(DEFORMABLE, map_location="cpu", weights_only=True)
        saved["config"]["network"]["equivariance"] = "none"
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "changed.pt")
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, "equivariance"):
                load_neio_checkpoint(path, "deformable")
            saved = torch.load(RIGID_TWO_SCALES, map_location="cpu", weights_only=True)
            saved["config"]["rotation_unit"] = "world_arc"
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, "rotation_unit"):
                load_neio_checkpoint(path, "rigid")


@unittest.skipUnless(DEVICE.startswith("cuda"), "NeIO tests need a CUDA device")
class TestNetworkParity(unittest.TestCase):
    """The ported network reproduces tensors recorded from the source code (``make_parity_reference.py``)."""

    def test_rigid(self):
        self.check_rigid("rigid.pt", RIGID)

    def test_rigid_with_history_window(self):
        self.check_rigid("rigid_e.pt", RIGID_WINDOW)

    def test_rigid_with_two_scales(self):
        net = load_neio_checkpoint(RIGID_TWO_SCALES, "rigid")
        self.assertEqual((net.scale_split, net.rotation_unit, net.initial_scale_unit), (True, "arc", "body"))
        self.assertEqual(net.scale_head[-1].out_features, 2)
        self.check_rigid("rigid_two_scales.pt", RIGID_TWO_SCALES)

    def check_rigid(self, reference: str, checkpoint: str):
        ref = torch.load(REFERENCE / "parity" / reference, weights_only=True)
        net = load_neio_checkpoint(checkpoint, "rigid").to(TORCH)
        self.assertEqual(net.history_window, ref.get("history_window", 1))
        group, kin = ref["node_ids"].to(TORCH), ref["kinematic"].to(TORCH)
        graph = Graph(ref["pairs"].T, len(group), group, ~kin)
        lever = torch.ones((len(group), 1), device=TORCH)
        if "lever" in ref:  # a reference with the lever of each body and the body size of each group
            lever, size = body_lengths(
                ref["mass"].to(TORCH), ref["inertia"].to(TORCH), ~kin, group, graph.group_count, net.rotation_unit
            )
            self.assertLess(float((lever / ref["lever"].to(TORCH) - 1).abs().max()), 1.0e-5)
            self.assertLess(float((size / ref["size"].to(TORCH) - 1).abs().max()), 1.0e-5)
            start = ref["iterations"][0]["log_scale"][:, 0, :].to(TORCH)
            expected = net.initial_log_scale + (size.log()[:, None] if net.initial_scale_unit == "body" else 0.0)
            self.assertLess(float((start - expected).abs().max()), 1.0e-5)
        for recorded in ref["iterations"]:
            it = {k: v.to(TORCH) for k, v in recorded.items() if v is not None}
            g = torch.cat((it["gradient"][:, :3], it["gradient"][:, 3:] / lever), -1).masked_fill(kin[:, None], 0)
            rms = group_rms(g, graph.free_count, group)[group, None]
            scale = it["log_scale"][:, 0, :]
            older = it.get("older")
            features = history_features(
                g,
                it["last_gradient"].masked_fill(kin[:, None], 0),
                it["last_update"].masked_fill(kin[:, None], 0),
                None if older is None else older.masked_fill(kin[:, None], 0),
                rms,
                scale.exp()[group],
            )
            with torch.no_grad():
                direction, new_scale = net(
                    features, graph.source, graph.target, graph.inv_degree, group, graph.inv_group_size, scale
                )
            update = (new_scale.exp()[group] * direction).masked_fill(kin[:, None], 0)
            self.assertLess(float((features - it["features"]).abs().max()), 1.0e-5)
            self.assertLess(float((update - it["update"]).abs().max() / it["update"].abs().max()), 1.0e-4)
            self.assertLess(float((new_scale - it["new_log_scale"][:, 0, :]).abs().max()), 1.0e-4)
            if "body_step" in it:
                step = torch.cat((update[:, :3], update[:, 3:] / lever), -1)
                self.assertLess(float((step - it["body_step"]).abs().max() / it["body_step"].abs().max()), 1.0e-4)

    def test_deformable(self):
        ref = torch.load(REFERENCE / "parity" / "deformable.pt", weights_only=True)
        net = load_neio_checkpoint(DEFORMABLE, "deformable").to(TORCH)
        group, pin = ref["node_ids"].to(TORCH), ref["pinned"].to(TORCH)
        graph = Graph(ref["mesh_edges"], len(group), group, ~pin)
        self.assertTrue(torch.equal(graph.source.cpu(), ref["graph_edges"][0]))
        for recorded in ref["iterations"]:
            it = {k: v.to(TORCH) for k, v in recorded.items()}
            frames = it["frames"]
            g = it["gradient"].masked_fill(pin[:, None], 0)
            rms = group_rms(g, graph.free_count, group)[group, None]
            scale = it["log_scale"][:, 0, :1]
            world = torch.stack(
                (
                    g / rms,
                    it["last_gradient"].masked_fill(pin[:, None], 0) / rms,
                    it["last_update"].masked_fill(pin[:, None], 0),
                ),
                1,
            )
            local = torch.einsum("nij,nki->nkj", frames, world)
            local = torch.cat((local[:, :2], local[:, 2:] / scale.exp()[group][:, None, :]), 1)
            with torch.no_grad():
                direction, new_scale = net(
                    soft_clip(local).flatten(1),
                    graph.source,
                    graph.target,
                    graph.inv_degree,
                    group,
                    graph.inv_group_size,
                    scale,
                )
            update = torch.einsum("nij,nj->ni", frames, new_scale.exp()[group] * direction)
            self.assertLess(float((update - it["update"]).abs().max() / it["update"].abs().max()), 1.0e-4)
            self.assertLess(float((new_scale - it["new_log_scale"][:, 0, :1]).abs().max()), 1.0e-4)

    def test_frame_fit_matches_the_source_frames(self):
        ref = torch.load(REFERENCE / "parity" / "deformable.pt", weights_only=True)
        it = ref["iterations"][0]
        group = ref["node_ids"].to(TORCH)
        graph = Graph(ref["mesh_edges"], len(group), group, torch.ones_like(group, dtype=torch.bool))
        frames = torch.zeros(len(group), 3, 3, device=TORCH)
        wp.launch(
            K.fit_local_frames,
            dim=len(group),
            device=DEVICE,
            inputs=[
                wp.from_torch(it["positions"].to(TORCH).contiguous(), dtype=wp.vec3),
                wp.from_torch(graph.source.to(torch.int32).contiguous(), dtype=wp.int32),
                wp.from_torch(graph.row_ptr.to(torch.int32).contiguous(), dtype=wp.int32),
                wp.from_torch(ref["rest_edge"].to(TORCH).contiguous(), dtype=wp.vec3),
                wp.from_torch(ref["rest_frame"].to(TORCH).contiguous(), dtype=wp.mat33),
            ],
            outputs=[wp.from_torch(frames, dtype=wp.mat33)],
        )
        self.assertLess(float((frames - it["frames"].to(TORCH)).abs().max()), 1.0e-4)


@unittest.skipUnless(DEVICE.startswith("cuda"), "NeIO tests need a CUDA device")
class TestSolver(unittest.TestCase):
    def test_rigid_chain_follows_the_vbd_reference(self):
        dt, steps = 1.0 / 240.0, 120
        model = chain_model(4)
        reference = run(
            newton.solvers.SolverVBD(model, iterations=200, rigid_compliant_alm=False, rigid_avbd_beta=0.0),
            model,
            steps,
            dt,
        )
        model = chain_model(4)
        state = run(SolverNeIO(model, iterations=30, rigid_optimizer_options=options("rigid")), model, steps, dt)
        error = np.linalg.norm(state.body_q.numpy()[:, :3] - reference.body_q.numpy()[:, :3], axis=-1)
        self.assertLess(float(error.max()), 2.0e-3)  # loose: metres after half a second of swing

    def test_hanging_cloth_follows_the_vbd_reference(self):
        dt, steps = 1.0 / 300.0, 150
        model = cloth_model(12, fix_left=True)
        reference = run(newton.solvers.SolverVBD(model, iterations=100), model, steps, dt)
        model = cloth_model(12, fix_left=True)
        solver = SolverNeIO(model, iterations=30, particle_optimizer_options=options("deformable"))
        state = run(solver, model, steps, dt)
        error = np.linalg.norm(state.particle_q.numpy() - reference.particle_q.numpy(), axis=-1)
        self.assertLess(float(error.mean()), 2.0e-3)
        pinned = solver.particle_optimizer.kinematic.cpu().numpy()
        self.assertTrue(pinned.any())
        np.testing.assert_array_equal(state.particle_q.numpy()[pinned], model.particle_q.numpy()[pinned])  # T5

    def test_resting_box_stays_at_rest(self):
        """A free box on the ground rests where the cubic law balances its weight, for 300 steps. Regression of
        the history round trip: a collapsed step scale must not saturate the last-update input."""
        for initialization in ("inertia-full", "inertia-velocity-only"):
            b = newton.ModelBuilder()
            b.add_ground_plane(cfg=shape_cfg())
            body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.058), wp.quat_identity()))
            b.add_shape_box(body, hx=0.06, hy=0.06, hz=0.05, cfg=shape_cfg())
            b.color()
            model = b.finalize(device=DEVICE)
            solver = SolverNeIO(
                model,
                iterations=10,
                initialization=initialization,
                collision_pipeline=newton.CollisionPipeline(model),
                rigid_optimizer_options=options("rigid"),
            )
            state = run(solver, model, 300, 1.0 / 240.0)
            z = float(state.body_q.numpy()[0, 2])
            mass = float(model.body_mass.numpy()[0])
            # four corner contacts: 4 k p^2 / r = m g, r = 2 margins, rest height = half height + r - p
            p = math.sqrt(mass * 9.81 * 2 * MARGIN / (4 * 3.0e4))
            self.assertAlmostEqual(z, 0.05 + 2 * MARGIN - p, delta=3.0e-4, msg=initialization)

    def test_force_pass_is_consistent_at_rest(self):
        """The matrix d(gradient) / d(body step) of a resting box, by finite differences, is positive definite."""
        b = newton.ModelBuilder()
        b.add_ground_plane(cfg=shape_cfg(mu=0.0))
        body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0542), wp.quat_identity()))
        b.add_shape_box(body, hx=0.06, hy=0.06, hz=0.05, cfg=shape_cfg(mu=0.0))
        b.color()
        model = b.finalize(device=DEVICE)
        solver = SolverNeIO(
            model,
            iterations=1,
            collision_pipeline=newton.CollisionPipeline(model),
            rigid_optimizer_options=options("rigid"),
        )
        s0, s1, control = model.state(), model.state(), model.control()
        solver.rigid_optimizer.iterate = lambda data, clear: torch.zeros(1, 6, device=TORCH)
        solver.rigid_optimizer.commit = lambda applied: None
        dt = 1.0 / 240.0
        solver.step(s0, s1, control, None, dt)
        contacts = solver._pipeline_contacts
        q0 = s0.body_q.numpy().copy()

        def gradient(step):
            s0.body_q.assign(q0)
            rotation = wp.to_torch(s0.body_q)[:, 3:7]
            u = torch.tensor([step], dtype=torch.float32, device=TORCH)
            world = torch.cat((quat_rotate(rotation, u[:, :3]), quat_rotate(rotation, u[:, 3:])), -1).contiguous()
            wp.launch(
                K.apply_body_update,
                dim=1,
                inputs=[wp.from_torch(world), model.body_com],
                outputs=[s0.body_q],
                device=DEVICE,
            )
            solver._evaluate_forces(s0, s1, control, contacts, dt)
            rotation = wp.to_torch(s0.body_q)[:, 3:7]
            g = -torch.cat(
                (
                    quat_rotate_inv(rotation, wp.to_torch(solver.body_forces)),
                    quat_rotate_inv(rotation, wp.to_torch(solver.body_torques)),
                ),
                -1,
            )
            return g[0].double().cpu().numpy()

        hessian = np.zeros((6, 6))
        for j in range(6):
            eps = 2.0e-5 if j < 3 else 2.0e-4
            plus, minus = [0.0] * 6, [0.0] * 6
            plus[j], minus[j] = eps, -eps
            hessian[:, j] = (gradient(plus) - gradient(minus)) / (2 * eps)
        mass = float(model.body_mass.numpy()[0])
        self.assertAlmostEqual(
            hessian[0, 0], mass / dt**2, delta=0.02 * mass / dt**2
        )  # pure inertia along x without friction
        self.assertGreater(float(np.linalg.eigvalsh(0.5 * (hessian + hessian.T)).min()), 0.0)

    def test_body_particle_contact_is_equal_and_opposite(self):
        """Without gravity, the cubic contact force on the particles and the reaction on the free body cancel."""
        b = newton.ModelBuilder()
        body = b.add_body(xform=wp.transform(wp.vec3(0.07, 0.07, 0.9), wp.quat_identity()))
        b.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=shape_cfg(ke=1.0e3, mu=0.0))
        cell = 0.02
        b.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 0.952),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=7,
            dim_y=7,
            cell_x=cell,
            cell_y=cell,
            mass=0.2 * cell * cell,
            tri_ke=10.0,
            tri_ka=20.0,
            tri_kd=0.0,
            edge_ke=1.0e-3,
            edge_kd=0.0,
            particle_radius=0.004,
        )
        b.color()
        model = b.finalize(device=DEVICE)
        model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = 1.0e3, 0.0, 0.0
        model.gravity.zero_()
        solver = SolverNeIO(
            model,
            iterations=1,
            collision_pipeline=newton.CollisionPipeline(model, soft_contact_gap=0.01),
            rigid_optimizer_options=options("rigid"),
            particle_optimizer_options=options("deformable"),
        )
        s0, s1, control = model.state(), model.state(), model.control()
        solver.step(s0, s1, control, None, 1.0 / 300.0)
        # forces at the step-start positions: zero the iterate's motion by evaluating at the start copies
        wp.copy(s0.particle_q, solver.particle_q_prev)
        s0.body_q.assign(model.body_q.numpy())
        wp.copy(solver.inertia, solver.particle_q_prev)
        wp.copy(solver.body_inertia_q, s0.body_q)
        solver._evaluate_forces(s0, s1, control, solver._pipeline_contacts, 1.0 / 300.0)
        particle = wp.to_torch(solver.particle_forces).sum(0)
        body = wp.to_torch(solver.body_forces)[0]
        self.assertGreater(float(body.norm()), 1.0e-4)  # the cloth is inside the band: there is a contact force
        self.assertLess(float((particle + body).norm()), 1.0e-3 * float(body.norm()) + 1.0e-6)

    def test_groups(self):
        model = chain_model(3, free_boxes=2)
        solver = SolverNeIO(model, iterations=1, rigid_optimizer_options=options("rigid"))
        self.assertEqual(
            solver.rigid_optimizer.graph.group_count, 3
        )  # one articulation and two free bodies (decision D6)
        self.assertEqual(solver.rigid_optimizer.log_scale.shape, (3, 6))
        solver = SolverNeIO(model, iterations=1, rigid_optimizer_options=options("rigid", group_by="world"))
        self.assertEqual(solver.rigid_optimizer.graph.group_count, 1)
        b = newton.ModelBuilder()
        for x in (0.0, 1.0):
            b.add_cloth_grid(
                pos=wp.vec3(x, 0.0, 1.0),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=4,
                dim_y=4,
                cell_x=0.02,
                cell_y=0.02,
                mass=1.0e-4,
                tri_ke=10.0,
                tri_ka=20.0,
                edge_ke=1.0e-3,
            )
        b.color()
        model = b.finalize(device=DEVICE)
        solver = SolverNeIO(model, iterations=1, particle_optimizer_options=options("deformable"))
        self.assertEqual(solver.particle_optimizer.graph.group_count, 2)  # two cloth pieces, two deformables
        self.assertEqual(solver.particle_optimizer.log_scale.shape, (2, 1))

    def test_history_option(self):
        model = cloth_model(6, fix_left=True)
        start = math.log(1.0e-4)
        for value, scale_kept, vectors_kept in (
            ("carry", True, True),
            ("clear", False, False),
            ("keep_scale", True, False),
        ):
            solver = SolverNeIO(
                model, iterations=3, particle_optimizer_options=options("deformable", history_at_step_start=value)
            )
            run(solver, model, 2, 1.0 / 300.0)
            optimizer = solver.particle_optimizer
            before = optimizer.log_scale.clone()
            optimizer._apply_history_option()
            self.assertEqual(bool(torch.equal(optimizer.log_scale, before)), scale_kept, value)
            self.assertEqual(bool(optimizer.last_update.abs().max() > 0), vectors_kept, value)
            if value == "clear":
                self.assertAlmostEqual(float(optimizer.log_scale[0, 0]), start, places=5)
        with self.assertRaises(ValueError):
            SolverNeIO(
                model, iterations=1, particle_optimizer_options=options("deformable", history_at_step_start="sometimes")
            )

    def test_non_finite_update_is_zeroed_and_its_group_restarts(self):
        model = chain_model(2, free_boxes=1)
        solver = SolverNeIO(model, iterations=2, rigid_optimizer_options=options("rigid"))
        optimizer = solver.rigid_optimizer
        original = optimizer.iterate

        def poisoned(data, clear_history):
            update = original(data, clear_history)
            update[2, 0] = float("nan")  # the free box
            return update

        optimizer.iterate = poisoned
        state = run(solver, model, 2, 1.0 / 240.0)
        self.assertTrue(np.isfinite(state.body_q.numpy()).all())
        group = int(optimizer.graph.group[2])
        self.assertAlmostEqual(float(optimizer.log_scale[group, 0]), math.log(1.0e-4), places=5)  # start history (D16)
        other = int(optimizer.graph.group[0])
        self.assertNotAlmostEqual(
            float(optimizer.log_scale[other, 2]), math.log(1.0e-4), places=3
        )  # the chain keeps its own

    def test_reset_clears_the_history(self):
        model = chain_model(3)
        solver = SolverNeIO(model, iterations=5, rigid_optimizer_options=options("rigid"))
        state = run(solver, model, 3, 1.0 / 240.0)
        self.assertGreater(float(solver.rigid_optimizer.last_update.abs().max()), 0.0)
        solver.reset(state)
        self.assertEqual(float(solver.rigid_optimizer.last_update.abs().max()), 0.0)
        self.assertAlmostEqual(float(solver.rigid_optimizer.log_scale[0, 0]), math.log(1.0e-4), places=5)

    def test_step_is_capturable(self):
        """``step`` records under ``wp.ScopedCapture`` and the replay follows the eager run (loosely: atomic adds
        make both runs differ in the last bits)."""
        dt = 1.0 / 300.0

        def make():
            model = cloth_model(10, fix_left=True)
            solver = SolverNeIO(model, iterations=5, particle_optimizer_options=options("deformable"))
            return model, solver, model.state(), model.state(), model.control()

        _model, solver, s0, s1, control = make()
        for _ in range(2):
            solver.step(s0, s1, control, None, dt)
            s0, s1 = s1, s0
        torch.cuda.synchronize()
        with wp.ScopedCapture() as capture:
            solver.step(s0, s1, control, None, dt)
            solver.step(s1, s0, control, None, dt)
        for _ in range(9):  # a capture records and does not execute: 2 eager steps + 9 x 2 replayed steps
            wp.capture_launch(capture.graph)
        replayed = s0.particle_q.numpy()

        _model, solver, s0, s1, control = make()
        for _ in range(20):
            solver.step(s0, s1, control, None, dt)
            s0, s1 = s1, s0
        eager = s0.particle_q.numpy()
        self.assertTrue(np.isfinite(replayed).all())
        self.assertLess(float(np.abs(replayed - eager).max()), 2.0e-3)

    def test_scene_with_margin_zero_starts_without_contact_load(self):
        """A Newton scene as authored: margin 0, the box rests with its surface on the ground. The contact force
        starts where Newton's starts, so the box has no load at the start and stays where it is."""
        b = newton.ModelBuilder()
        b.add_ground_plane()  # margin 0
        body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
        b.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)  # margin 0, the bottom face touches the ground
        b.color()
        model = b.finalize(device=DEVICE)
        self.assertEqual(float(model.shape_margin.numpy().max()), 0.0)
        pipeline = newton.CollisionPipeline(model)
        solver = SolverNeIO(model, iterations=30, rigid_optimizer_options=options("rigid"), collision_pipeline=pipeline)
        state = run(solver, model, 120, 1.0 / 240.0)
        sink = 0.05 - float(state.body_q.numpy()[0, 2])
        speed = float(np.abs(state.body_qd.numpy()).max())
        # rest depth of the cubic law on the four corner contacts: 4 k p^2 / r = m g
        weight = float(model.body_mass.numpy()[0]) * 9.81
        expected = math.sqrt(weight * solver.rigid_contact_band / (4.0 * float(model.shape_material_ke.numpy()[1])))
        self.assertLess(abs(sink - expected), 5.0e-4)  # it settles at that depth; it is not thrown up
        self.assertLess(speed, 0.05)
        with self.assertRaisesRegex(ValueError, "rigid_contact_band"):
            SolverNeIO(model, rigid_optimizer_options=options("rigid"), rigid_contact_band=0.0)

        # the quadratic law, the penalty of Newton's solvers: 4 k p = m g
        solver = SolverNeIO(
            model,
            iterations=30,
            rigid_optimizer_options=options("rigid"),
            collision_pipeline=newton.CollisionPipeline(model),
            contact_law="quadratic",
        )
        state = run(solver, model, 120, 1.0 / 240.0)
        sink = 0.05 - float(state.body_q.numpy()[0, 2])
        self.assertLess(abs(sink - weight / (4.0 * float(model.shape_material_ke.numpy()[1]))), 5.0e-4)
        with self.assertRaisesRegex(ValueError, "contact_law"):
            SolverNeIO(model, rigid_optimizer_options=options("rigid"), contact_law="linear")

    def test_options_and_registry(self):
        self.assertIn("neio_rigid", NeIOOptimizer.registry)
        self.assertIn("neio_deformable", NeIOOptimizer.registry)
        model = chain_model(2)
        with self.assertRaises(ValueError):
            SolverNeIO(model, initialization="somewhere", rigid_optimizer_options=options("rigid"))
        with self.assertRaises(NotImplementedError):
            SolverNeIO(model, initialization="inertia-adaptive", rigid_optimizer_options=options("rigid"))
        with self.assertRaises(ValueError):
            SolverNeIO(model, rigid_optimizer_options=options("rigid", group_by="planet"))

    def test_frame_equivariance_of_the_deformable_update(self):
        """A rotated state gives the rotated update: the inputs of the network are frame coordinates."""
        model = cloth_model(8)
        solver = SolverNeIO(model, iterations=1, particle_optimizer_options=options("deformable"))
        optimizer = solver.particle_optimizer
        generator = torch.Generator().manual_seed(3)
        rest = wp.to_torch(model.particle_q).clone()
        positions = rest + 0.002 * torch.randn(rest.shape, generator=generator).to(TORCH)
        forces = torch.randn(rest.shape, generator=generator).to(TORCH)
        angle = 0.9
        axis = torch.tensor([0.3, -0.5, 0.8], device=TORCH)
        axis = axis / axis.norm()
        skew = torch.tensor([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], device=TORCH)
        rotation = torch.eye(3, device=TORCH) + math.sin(angle) * skew + (1 - math.cos(angle)) * skew @ skew

        def update(q, f):
            from experiments.neio import NeIOStateData

            optimizer.reset(None)
            data = NeIOStateData(dt=1.0 / 300.0, particle_q=q.contiguous(), particle_forces=f.contiguous())
            optimizer.initialize(data)
            return optimizer.iterate(data, False).clone()

        plain = update(positions, forces)
        turned = update(positions @ rotation.T, forces @ rotation.T)
        self.assertLess(float((turned - plain @ rotation.T).abs().max() / plain.abs().max()), 2.0e-3)


if __name__ == "__main__":
    unittest.main()
