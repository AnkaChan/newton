# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reproduce a two-handle pickup without fixing any bag vertices."""

import argparse
from pathlib import Path

import numpy as np
import warp as wp

import newton


def refine(v, faces):
    points = list(v)
    cache = {}
    refined = []
    for face in faces:
        mid = []
        for a, b in zip(face, np.roll(face, -1), strict=True):
            if min(v[a, 2], v[b, 2]) < 0.33:
                mid.append(None)
                continue
            key = tuple(sorted([a, b]))
            if key not in cache:
                cache[key] = len(points)
                points.append(0.5 * (v[a] + v[b]))
            mid.append(cache[key])
        a, b, c = face
        if mid.count(None) == 0:
            x, y, z = mid
            refined.extend([(a, x, z), (b, y, x), (c, z, y), (x, y, z)])
        elif mid.count(None) == 2:
            k = next(i for i, m in enumerate(mid) if m is not None)
            a, b, c = np.roll(face, -k)
            refined.extend([(a, mid[k], c), (mid[k], b, c)])
        else:
            assert mid.count(None) == 3
            refined.append(face)
    return np.array(points), np.array(refined)


def mesh():
    lines = Path(__file__).with_name("carrier.obj").read_text().splitlines()
    v = np.array([list(map(float, l.split()[1:])) for l in lines if l.startswith("v ")])
    f = np.array([list(map(int, l.split()[1:])) for l in lines if l.startswith("f ")]) - 1
    return v, f


def blend(x):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0.0, 1.0))


def run(
    *,
    refinement=0,
    full=False,
    load=100,
    hz=600,
    shift=0.0,
    pad=10.0,
    device="cuda",
    save=None,
    ke=5000.0,
    mu=0.6,
    gap=4.0,
    x0=110.526,
):
    xyz, faces = mesh()
    for _ in range(refinement):
        xyz, faces = refine(xyz, faces)
    bottom = xyz[:, 2] < 1.0e-6
    builder = newton.ModelBuilder()
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 0.003),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=xyz.tolist(),
        indices=faces.flatten().tolist(),
        density=0.08,
        tri_ke=2e4,
        tri_ka=2e3,
        tri_kd=1.0,
        edge_ke=0.01,
        edge_kd=0.001,
        particle_radius=0.003,
        validate_mesh=True,
    )
    for i in np.flatnonzero(bottom):
        builder.particle_mass[i] += load * 0.001 / bottom.sum()
    cfg = builder.ShapeConfig(mu=mu, ke=ke, kd=1.0)
    builder.add_ground_plane(cfg=cfg)
    normals = []
    # One pair of pads on each strap. Orient each pad along the sloped strap.
    for side in (-1.0, 1.0):
        angle = side * np.arctan(0.03025 / 0.12)
        z = 0.3825 + shift * 0.001
        center = np.array([side * x0 * 0.001, side * (0.055 - (z - 0.3) * 0.03025 / 0.12), z + 0.003])
        normal = np.array([0.0, np.cos(angle), np.sin(angle)])
        for sign in (-1.0, 1.0):
            normals.append(normal * sign)
            pos = center + sign * 0.012 * normal
            rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(angle))
            body = builder.add_body(xform=wp.transform(wp.vec3(*pos), rot), is_kinematic=True)
            builder.add_shape_box(body=body, hx=0.0005 * pad, hy=0.005, hz=0.0005 * pad, cfg=cfg)
    builder.color(include_bending=True)
    m = builder.finalize(device=device)
    m.soft_contact_ke, m.soft_contact_kd, m.soft_contact_mu = ke, 1.0, mu
    pipeline = newton.CollisionPipeline(
        m, soft_contact_gap=0.002, include_static_kinematic_pairs=False, enable_rigid_soft_full_surface_contact=full
    )
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(
        m,
        iterations=10,
        integrate_with_external_rigid_solver=True,
        particle_enable_self_contact=True,
        particle_self_contact_margin=0.002,
        particle_self_contact_gap=0.004,
    )
    a, b = m.state(), m.state()
    initial = a.body_q.numpy().copy()
    pose = initial.copy()
    vel = a.body_qd.numpy().copy()
    normals = np.array(normals)
    trace = []
    samples = []
    graphs = {}

    def advance(a, b):
        pipeline.collide(a, contacts)
        solver.step(a, b, None, contacts, 1.0 / hz)

    if hz <= 0 or hz % 60:
        raise ValueError("Choose a positive multiple of 60 Hz")
    for step in range(round(1.9 * hz)):
        t = (step + 1) / hz
        lift = 0.1 * blend((t - 0.05) / 0.5) - 0.085 * blend((t - 1.0) / 0.4)
        closed = blend(t / 0.02) - blend((t - 1.4) / 0.05)
        prev = pose[:, :3].copy()
        pose[:, :3] = initial[:, :3] - (0.007 - 0.0005 * gap) * closed * normals + [0, 0, lift]
        # Open far enough for the inner pad to clear the strap before withdrawal.
        pose[:, :3] += normals * np.array([0.024, 0.0, 0.0, 0.024])[:, None] * blend((t - 1.4) / 0.05)
        pose[:, 2] -= 0.055 * blend((t - 1.4) / 0.045)
        pose[:, 0] -= np.sign(initial[:, 0]) * 0.065 * blend((t - 1.435) / 0.075)
        vel[:, :3] = (pose[:, :3] - prev) * hz
        b.body_q.assign(pose)
        b.body_qd.assign(vel)
        if m.device.is_cuda and step >= 4:
            if step % 2 not in graphs:
                with wp.ScopedCapture() as capture:
                    advance(a, b)
                graphs[step % 2] = capture.graph
            wp.capture_launch(graphs[step % 2])
        else:
            advance(a, b)
        a, b = b, a
        if (step + 1) % (hz // 60) == 0:
            p = a.particle_q.numpy()
            assert np.isfinite(p).all()
            count = int(contacts.soft_contact_count.numpy()[0])
            assert count <= contacts.soft_contact_max
            rows = contacts.soft_contact_shape.numpy()[:count]
            hits = np.bincount(rows, minlength=5)
            rise = (p[bottom, 2] - 0.003) * 1000
            trace.append([t, lift * 1000, rise.mean(), rise.min(), p[:, 2].max() * 1000, *hits])
            if save:
                samples.append(p.copy())
    if save:
        np.savez_compressed(save, frames=samples, faces=faces, trace=trace)
    return np.array(trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--load-g", type=float, default=100.0)
    parser.add_argument("--shift-mm", type=float, default=0.0, help="Offset along each handle")
    parser.add_argument("--all", action="store_true", help="Also test each change separately")
    parser.add_argument(
        "--save-dir", type=Path, help="Optional directory for vertex positions, triangles and measurements"
    )
    parser.add_argument("--check", action="store_true", help="Check the default 100 g case against broad tolerances")
    args = parser.parse_args()
    if args.check and (args.load_g != 100 or args.shift_mm != 0):
        parser.error("--check applies to the default load and jaw position")
    if not np.isfinite(args.load_g) or args.load_g < 0 or not np.isfinite(args.shift_mm):
        parser.error("Use a nonnegative load and finite jaw position")
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
    wp.config.log_level = wp.LOG_ERROR
    wp.init()
    cases = [("original", False, 0), ("combined", True, 1)]
    if args.all:
        cases[1:1] = [("surface_only", True, 0), ("fine_only", False, 1)]
    print("case          mean at 1 s   minimum during hold   jaws clear at end")
    for label, full, levels in cases:
        out = args.save_dir / (label + ".npz") if args.save_dir else None
        trace = run(full=full, refinement=levels, device=args.device, load=args.load_g, shift=args.shift_mm, save=out)
        hold = trace[(trace[:, 0] >= 0.55) & (trace[:, 0] <= 1.0)]
        rise = hold[-1, 2]
        lowest = hold[:, 3].min()
        released = bool(np.all(trace[-6:, 6:] == 0))
        print(f"{label:13} {rise:8.1f} mm {lowest:17.1f} mm   {released}", flush=True)
        if args.check and label == "original" and not (hold[-1, 5] > 0 and np.all(hold[-1, 6:] == 0)):
            raise RuntimeError("The original run did not reproduce the loss of grip")
        if args.check and label == "combined" and not (lowest > 25 and rise > 50 and released):
            raise RuntimeError("Check the lift and release measurements above")


if __name__ == "__main__":
    main()
