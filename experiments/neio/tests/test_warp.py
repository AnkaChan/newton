# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify FP32 Warp inference against the unchanged Torch checkpoint path."""

import unittest

import torch
import warp as wp

from experiments.neio.network import Graph, load_neio_checkpoint
from experiments.neio.tests.test_neio import DEFORMABLE, DEVICE, RIGID, RIGID_TWO_SCALES, RIGID_WINDOW, TORCH
from experiments.neio.warp_network import WarpNetwork


@wp.struct
class _CacheSource:
    values: wp.array[float]
    scale: float


@wp.kernel
def _cache_probe(source: _CacheSource, offset: float, out: wp.array[float]):
    i = wp.tid()
    out[i] = source.values[i] * source.scale + offset


@unittest.skipUnless(DEVICE.startswith("cuda"), "Warp inference needs CUDA")
class TestWarpLaunchCache(unittest.TestCase):
    def test_rebind_parameters_dimensions_and_capture(self):
        """Use current struct contents, scalar arguments and outputs on every launch."""
        from experiments.neio.warp_optimizer import _LaunchCache

        cache = _LaunchCache(wp.get_device(DEVICE))
        source = _CacheSource()
        source.values = wp.array([1.0, 2.0, 8.0], dtype=float, device=DEVICE)
        source.scale = 2.0
        first = wp.zeros(3, device=DEVICE)
        cache.launch(_cache_probe, dim=0, inputs=[source, 1.0], outputs=[first])
        cache.launch(_cache_probe, dim=2, inputs=[source, 1.0], outputs=[first])
        self.assertEqual(first.numpy().tolist(), [3.0, 5.0, 0.0])
        source.values = wp.array([3.0, 4.0, 5.0], dtype=float, device=DEVICE)
        source.scale = 3.0
        second = wp.zeros(3, device=DEVICE)
        with wp.ScopedCapture() as capture:
            cache.launch(_cache_probe, dim=3, inputs=[source, 2.0], outputs=[second])
            source.scale = 4.0
            cache.launch(_cache_probe, dim=2, inputs=[source, -1.0], outputs=[first])
        wp.capture_launch(capture.graph)
        self.assertEqual(second.numpy().tolist(), [11.0, 14.0, 17.0])
        self.assertEqual(first.numpy().tolist(), [11.0, 15.0, 0.0])


@unittest.skipUnless(DEVICE.startswith("cuda"), "Warp tile inference needs CUDA")
class TestWarpNetwork(unittest.TestCase):
    def test_checkpoints_and_tile_boundaries(self):
        """Match all checkpoint heads on small and partially filled large tiles."""
        torch.manual_seed(42)
        for checkpoint, kind in (
            (RIGID, "rigid"),
            (RIGID_WINDOW, "rigid"),
            (RIGID_TWO_SCALES, "rigid"),
            (DEFORMABLE, "deformable"),
        ):
            for nodes in (6, 33, 257) if kind == "deformable" else (6, 33):
                with self.subTest(checkpoint=checkpoint, nodes=nodes), torch.no_grad():
                    model = load_neio_checkpoint(checkpoint, kind).to(TORCH)
                    group = torch.arange(nodes, device=TORCH) % 2
                    pairs = torch.stack((torch.arange(nodes - 1), torch.arange(1, nodes)), 1).to(TORCH)
                    graph = Graph(pairs, nodes, group, torch.ones(nodes, dtype=torch.bool, device=TORCH))
                    features = torch.randn(nodes, model.input_size, device=TORCH)
                    scale = torch.full((2, model.scale_size), model.initial_log_scale, device=TORCH)
                    expected, expected_scale = model(
                        features, graph.source, graph.target, graph.inv_degree, graph.group, graph.inv_group_size, scale
                    )
                    wp.synchronize_device()
                    output_scale = wp.empty(tuple(scale.shape), device=DEVICE)
                    network = WarpNetwork(model, graph, wp.from_torch(features), wp.from_torch(scale), output_scale)
                    network.forward()
                    wp.synchronize_device()
                    torch.testing.assert_close(wp.to_torch(network.direction), expected, atol=3e-5, rtol=3e-5)
                    torch.testing.assert_close(wp.to_torch(output_scale), expected_scale, atol=3e-5, rtol=3e-5)


@unittest.skipUnless(DEVICE.startswith("cuda"), "Warp inference needs CUDA")
class TestWarpSolver(unittest.TestCase):
    def test_scenes_and_capture(self):
        """Preserve poses and convergence through eager and captured ping-pong steps."""
        from experiments.neio.benchmark import make_solver
        from experiments.neio.demos.scenes import SCENES

        for scene_name in ("rigid_chain", "cloth_hang", "cloth_on_boxes"):
            with self.subTest(scene=scene_name):
                scene = SCENES[scene_name]()
                solvers = [make_solver(scene, mode, 10) for mode in ("torch", "warp")]
                states = [(scene.model.state(), scene.model.state()) for _ in solvers]
                control = scene.model.control()
                for solver in solvers:
                    solver.record_convergence = True
                for _step_index in range(4):
                    for solver, (a, b) in zip(solvers, states, strict=False):
                        a.clear_forces()
                        solver.step(a, b, control, None, scene.dt)
                    for field in ("body_q", "particle_q"):
                        if getattr(states[0][1], field) is not None:
                            torch.testing.assert_close(
                                wp.to_torch(getattr(states[1][1], field)),
                                wp.to_torch(getattr(states[0][1], field)),
                                atol=2e-5,
                                rtol=2e-5,
                            )
                    states = [(b, a) for a, b in states]
                # Stiff joint forces amplify sub-micron FP32 pose differences. Bound the
                # residual error against the initial force, rather than a near-zero residual.
                reference = solvers[0].convergence_buffer[:4]
                actual = solvers[1].convergence_buffer[:4]
                for start in (0, 2):
                    tolerance = max(2e-4, 0.005 * float(reference[:, start].max()))
                    torch.testing.assert_close(
                        actual[:, start : start + 2], reference[:, start : start + 2], atol=tolerance, rtol=0.005
                    )
                solver = solvers[1]
                a, b = states[1]
                with wp.ScopedCapture() as capture:
                    a.clear_forces()
                    solver.step(a, b, control, None, scene.dt)
                    b.clear_forces()
                    solver.step(b, a, control, None, scene.dt)
                wp.capture_launch(capture.graph)
                # Compare capture with the same Warp arithmetic. Cross-backend trajectory
                # divergence is tested above; it must not obscure a capture/buffer error.
                reference_solver = make_solver(scene, "warp", 10)
                reference_solver.record_convergence = True
                ref_a, ref_b = scene.model.state(), scene.model.state()
                for _ in range(6):
                    ref_a.clear_forces()
                    reference_solver.step(ref_a, ref_b, control, None, scene.dt)
                    ref_a, ref_b = ref_b, ref_a
                for field in ("body_q", "particle_q"):
                    if getattr(a, field) is not None:
                        torch.testing.assert_close(
                            wp.to_torch(getattr(a, field)), wp.to_torch(getattr(ref_a, field)), atol=2e-5, rtol=2e-5
                        )

    def test_contact_with_truncation(self):
        """Match both accelerated solvers with active cloth-body contact and DAT."""
        import newton
        from experiments.neio import SolverNeIO
        from experiments.neio.tests.test_neio import shape_cfg

        builder = newton.ModelBuilder()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.07, 0.07, 0.9), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=shape_cfg(ke=1e3, mu=0.0))
        builder.add_cloth_grid(
            pos=wp.vec3(0, 0, 0.952),
            rot=wp.quat_identity(),
            vel=wp.vec3(0),
            dim_x=7,
            dim_y=7,
            cell_x=0.02,
            cell_y=0.02,
            mass=0.00008,
            tri_ke=10,
            tri_ka=20,
            tri_kd=0,
            edge_ke=1e-3,
            edge_kd=0,
            particle_radius=0.004,
        )
        builder.color()
        model = builder.finalize(device=DEVICE)
        model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = 1e3, 0.0, 0.0
        model.gravity.zero_()
        results = []
        for mode in ("torch", "warp"):
            solver = SolverNeIO(
                model,
                iterations=3,
                rigid_soft_enable_dat=True,
                collision_pipeline=newton.CollisionPipeline(model, soft_contact_gap=0.01),
                rigid_optimizer_options=dict(checkpoint=RIGID_TWO_SCALES, inference=mode),
                particle_optimizer_options=dict(checkpoint=DEFORMABLE, inference=mode),
            )
            a, b, control = model.state(), model.state(), model.control()
            solver.step(a, b, control, None, 1 / 300)
            self.assertGreater(int(solver._pipeline_contacts.soft_contact_count.numpy()[0]), 0)
            self.assertGreater(float(wp.to_torch(solver.body_forces).norm()), 1e-4)
            results.append((wp.to_torch(b.body_q).clone(), wp.to_torch(b.particle_q).clone()))
        for expected, actual in zip(results[0], results[1], strict=True):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@unittest.skipUnless(DEVICE.startswith("cuda"), "Warp inference needs CUDA")
class TestWarpHistory(unittest.TestCase):
    def test_rigid_normalization_boundaries(self):
        """Match one-warp, one-block and multi-block normalization, including fixed bodies."""
        from experiments.neio import SolverNeIO
        from experiments.neio.optimizer import NeIOStateData
        from experiments.neio.tests.test_neio import chain_model

        torch.manual_seed(23)
        for nodes, fixed in ((32, False), (33, False), (128, False), (129, False), (6, True)):
            with self.subTest(nodes=nodes, fixed=fixed):
                model = chain_model(links=0, free_boxes=nodes)
                if fixed:
                    model.body_inv_mass.zero_()
                data = NeIOStateData(
                    body_q=wp.to_torch(model.body_q),
                    body_forces=torch.randn(nodes, 3, device=TORCH),
                    body_torques=torch.randn(nodes, 3, device=TORCH),
                )
                outputs = []
                for mode in ("torch", "warp"):
                    solver = SolverNeIO(
                        model,
                        iterations=1,
                        rigid_optimizer_options={
                            "checkpoint": RIGID_TWO_SCALES,
                            "inference": mode,
                            "group_by": "world",
                        },
                    )
                    with solver._torch_on_warp_stream(), torch.no_grad():
                        outputs.append(solver.rigid_optimizer.iterate(data, True).clone())
                torch.testing.assert_close(outputs[1], outputs[0], atol=1e-7, rtol=2e-4)
                if fixed:
                    self.assertEqual(torch.count_nonzero(outputs[1]), 0)

    def test_updates_history_and_resets(self):
        """Match reference updates, truncated history, windows and group-local NaN resets."""
        from experiments.neio import SolverNeIO
        from experiments.neio.optimizer import NeIOStateData
        from experiments.neio.tests.test_neio import chain_model, cloth_model

        torch.manual_seed(17)
        for checkpoint, rigid in ((RIGID, True), (RIGID_WINDOW, True), (RIGID_TWO_SCALES, True), (DEFORMABLE, False)):
            with self.subTest(checkpoint=checkpoint):
                model = chain_model(free_boxes=2) if rigid else cloth_model(n=5, fix_left=True)
                slot = "rigid_optimizer_options" if rigid else "particle_optimizer_options"
                solvers = [
                    SolverNeIO(model, iterations=2, **{slot: dict(checkpoint=checkpoint, inference=mode)})
                    for mode in ("torch", "warp")
                ]
                opts = [s.rigid_optimizer if rigid else s.particle_optimizer for s in solvers]
                state = model.state()
                data = NeIOStateData()
                if rigid:
                    data.body_q = wp.to_torch(state.body_q).clone()
                    rotation = torch.randn(model.body_count, 4, device=TORCH)
                    data.body_q[:, 3:] = torch.nn.functional.normalize(rotation, dim=-1)
                    data.body_forces = torch.randn(model.body_count, 3, device=TORCH)
                    data.body_torques = torch.randn_like(data.body_forces)
                else:
                    data.particle_q = wp.to_torch(state.particle_q)
                    data.particle_forces = torch.randn(model.particle_count, 3, device=TORCH)
                for opt in opts:
                    opt.initialize(data)
                for iteration in range(7):
                    if iteration == 0:
                        if rigid:
                            data.body_forces.zero_()
                            data.body_torques.zero_()
                        else:
                            data.particle_forces.zero_()
                    if iteration in (1, 4):
                        if rigid:
                            data.body_forces = torch.randn_like(data.body_forces)
                            data.body_torques = torch.randn_like(data.body_torques)
                        else:
                            data.particle_forces = torch.randn_like(data.particle_forces)
                    if iteration == 4:
                        if rigid:
                            data.body_forces *= 1e20
                            data.body_torques *= 1e20
                        else:
                            data.particle_forces *= 1e20
                    outputs = []
                    for solver, opt in zip(solvers, opts, strict=False):
                        with solver._torch_on_warp_stream(), torch.no_grad():
                            outputs.append(opt.iterate(data, False).clone())
                    torch.testing.assert_close(outputs[1], outputs[0], atol=1e-7, rtol=2e-4)
                    for solver, opt, output in zip(solvers, opts, outputs, strict=False):
                        with solver._torch_on_warp_stream(), torch.no_grad():
                            applied = output.clone()
                            if iteration == 2:
                                applied[0] *= 0.25
                            if iteration == 3:
                                opt._gradient[0, 0] = float("nan")
                            if iteration == 5:
                                opt._new_log_scale[0, 0] = float("inf")
                            opt.commit(applied)
                    for field in ("last_gradient", "last_update", "log_scale", "older"):
                        a, b = [getattr(opt, field) for opt in opts]
                        if a is not None:
                            torch.testing.assert_close(b, a, atol=3e-5 if field == "log_scale" else 1e-6, rtol=2e-4)
                for policy in ("keep_scale", "clear"):
                    outputs = []
                    for solver, opt in zip(solvers, opts, strict=True):
                        opt.history_at_step_start = policy
                        with solver._torch_on_warp_stream(), torch.no_grad():
                            outputs.append(opt.iterate(data, True).clone())
                    torch.testing.assert_close(outputs[1], outputs[0], atol=1e-7, rtol=2e-4)
                for solver, opt in zip(solvers, opts, strict=False):
                    with solver._torch_on_warp_stream():
                        opt.reset(None)
                for opt in opts:
                    self.assertEqual(torch.count_nonzero(opt.last_gradient), 0)
                    self.assertEqual(torch.count_nonzero(opt.last_update), 0)
                    torch.testing.assert_close(opt.log_scale, opt.initial_log_scale, atol=0, rtol=0)

                with solvers[1]._torch_on_warp_stream():
                    opt = opts[1]
                    opt._proposed.fill_(1.0)
                    opt._proposed[-1, 0] = float("nan")
                    filtered = opt._warp.filter_update().clone()
                expected = torch.ones_like(filtered).masked_fill(opt.kinematic[:, None], 0.0)
                expected[-1] = 0.0
                torch.testing.assert_close(filtered, expected, atol=0, rtol=0)
                outputs = []
                for solver, opt in zip(solvers, opts, strict=True):
                    with solver._torch_on_warp_stream(), torch.no_grad():
                        solver.notify_model_changed(0)
                        opt.initialize(data)
                        outputs.append(opt.iterate(data, True).clone())
                torch.testing.assert_close(outputs[1], outputs[0], atol=1e-7, rtol=2e-4)


if __name__ == "__main__":
    unittest.main()
