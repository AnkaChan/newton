# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bend and release a generated paper bag with a one-time update to its rest shape."""

import argparse

import numpy as np
import warp as wp

import newton


def geometry():
    """Build a 140 x 40 x 320 mm open bag with shared seam vertices."""
    vertices = {}
    indices = []

    def panel(origin, along, up, width, height):
        def index(i, j):
            key = tuple(origin[k] + i * along[k] + j * up[k] for k in range(3))
            return vertices.setdefault(key, len(vertices))

        for i in range(width):
            for j in range(height):
                a, b, c, d = index(i, j), index(i + 1, j), index(i + 1, j + 1), index(i, j + 1)
                indices.extend([a, b, c, a, c, d])

    z = (0, 0, 1)
    panel((-7, -2, 0), (1, 0, 0), z, 14, 32)
    panel((7, 2, 0), (-1, 0, 0), z, 14, 32)
    panel((7, -2, 0), (0, 1, 0), z, 4, 32)
    panel((-7, 2, 0), (0, -1, 0), z, 4, 32)
    panel((-7, 2, 0), (1, 0, 0), (0, -1, 0), 14, 4)
    v = np.array(list(vertices)) * 0.01
    # Narrow the opening to 12 mm to model a partly closed bag.
    v[:, 1] *= 1.0 - 0.7 * np.clip((v[:, 2] - 0.15) / 0.08, 0.0, 1.0)
    return v, np.array(indices, dtype=np.int32)


def set_fold(builder, folded, yield_deg, strain):
    """Keep only deformation beyond the elastic range at the instant of release.

    This updates an isolated builder once. Original particle masses, material
    areas and hinge lengths remain those of the original sheet.
    """
    if np.isfinite(strain):
        triangles = np.asarray(builder.tri_indices)
        a, b, c = folded[triangles].transpose(1, 0, 2)
        inv_rest = np.asarray(builder.tri_poses)
        gradient = np.stack((b - a, c - a), axis=-1) @ inv_rest
        # The right singular vectors define the material stretch directions.
        _, stretches, vt = np.linalg.svd(gradient, full_matrices=False)
        if np.any(stretches < 1.0e-8):
            raise ValueError("Degenerate triangle in the folded mesh")
        log_strain = np.log(stretches)
        norm = np.linalg.norm(log_strain, axis=1)
        active = norm > strain
        excess = log_strain[active] * (1.0 - strain / norm[active, None])
        directions = vt[active]
        inv_plastic = directions.transpose(0, 2, 1) @ (np.exp(-excess)[:, :, None] * directions)
        inv_rest[active] = inv_rest[active] @ inv_plastic
        builder.tri_poses = inv_rest.tolist()
    if np.isfinite(yield_deg):
        # Let the builder compute signed angles in the original edge order.
        loaded = newton.ModelBuilder()
        for point in folded:
            loaded.add_particle(wp.vec3(*point), wp.vec3(0.0), 1.0)
        loaded.add_edges(*np.asarray(builder.edge_indices).T)
        original = np.asarray(builder.edge_rest_angle)
        delta = np.asarray(loaded.edge_rest_angle) - original
        delta = np.arctan2(np.sin(delta), np.cos(delta))
        limit = np.radians(yield_deg)
        builder.edge_rest_angle = (original + delta - np.clip(delta, -limit, limit)).tolist()


def release(yield_deg, angle=60.0, duration=3.0, strain=np.inf):
    v, f = geometry()
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=v.tolist(),
        indices=f.tolist(),
        density=0.08,
        tri_ke=3000.0,
        tri_ka=1500.0,
        tri_kd=0.2,
        edge_ke=0.05,
        edge_kd=0.004,
        particle_radius=0.001,
        validate_mesh=True,
    )
    top = v[:, 2] > 0.31
    # Fold the top around the x axis at 270 mm. Hold the lower 235 mm fixed.
    p = v.copy()
    # Distribute the rotation over a 48 mm band so neighboring vertices
    # move continuously around a circular arc. Keep straight portions rigid.
    if angle:
        theta = np.radians(angle)
        radius = 0.048 / theta
        distance = np.maximum(v[:, 2] - 0.246, 0.0)
        phi = np.minimum(distance / radius, theta)
        tail = np.maximum(distance - 0.048, 0.0)
        p[:, 1] = v[:, 1] * np.cos(phi) + radius * (1.0 - np.cos(phi)) + tail * np.sin(phi)
        p[:, 2] = np.minimum(v[:, 2], 0.246) + (radius - v[:, 1]) * np.sin(phi) + tail * np.cos(phi)
    assert np.allclose(p[v[:, 2] < 0.246], v[v[:, 2] < 0.246])

    set_fold(builder, p, yield_deg, strain)
    builder.color(include_bending=True)
    m = builder.finalize(device="cuda")
    solver = newton.solvers.SolverVBD(m, iterations=12)
    a, b = m.state(), m.state()
    a.particle_q.assign(p.astype(np.float32))
    b.particle_q.assign(p.astype(np.float32))
    m.particle_flags.assign((v[:, 2] > 0.235).astype(np.int32) * int(newton.ParticleFlags.ACTIVE))
    result = []
    with wp.ScopedCapture() as capture:
        for _ in range(10):
            solver.step(a, b, None, None, 1 / 600)
            a, b = b, a
    for step in range(round(60 * duration) + 1):
        if step:
            wp.capture_launch(capture.graph)
        q = a.particle_q.numpy()
        assert np.isfinite(q).all()
        delta = (q[top, 1] - v[top, 1]).mean() * 1e3
        speed = np.linalg.norm(a.particle_qd.numpy(), axis=1).max()

        result.append([step / 60, delta, speed])
    return np.array(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify elastic recovery, retained deformation and an unbent control"
    )
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_ERROR
    wp.init()
    results = {}
    print("case        initial top shift    top shift after 3 s")
    for label, angle, y, strain in [
        ("elastic", 60, np.inf, np.inf),
        ("bend", 60, 15, np.inf),
        ("stretch", 60, np.inf, 0.05),
        ("both", 60, 15, 0.05),
        ("unbent", 0, 15, 0.05),
    ]:
        data = release(y, angle=angle, strain=strain)
        results[label] = data[-1, 1]
        print(f"{label:10} {data[0, 1]:10.2f} mm {data[-1, 1]:19.2f} mm", flush=True)

    if args.check:
        if abs(results["elastic"]) > 5 or abs(results["unbent"]) > 0.1 or results["both"] < 15:
            raise RuntimeError("Unexpected paper-bag response. Inspect the rim measurements above.")
