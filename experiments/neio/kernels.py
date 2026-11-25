# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels of ``SolverNeIO`` (design chapter 3): the force pass without a solve.

Every kernel launches over its own elements (particles, triangles, bending edges, tets, springs, bodies, joints,
contacts) and adds to the nodes with atomic adds. The element forces are the ``SolverVBD`` functions; their Hessians
are dropped. No kernel loops over the elements of a node, so the pass needs no adjacency table and no colouring.
"""

from __future__ import annotations

import warp as wp

from newton._src.geometry.flags import ParticleFlags
from newton._src.solvers.vbd.particle_vbd_kernels import (
    evaluate_dihedral_angle_based_bending_force_hessian,
    evaluate_neo_hookean_membrane_force_hessian,
    evaluate_spring_force_and_hessian_both_vertices,
    evaluate_volumetric_neo_hookean_force_and_hessian,
)
from newton._src.solvers.vbd.rigid_vbd_kernels import evaluate_joint_force_hessian

wp.set_module_options({"enable_backward": False})

_SMALL_ANGLE = 1.0e-7


# ------------------------------------------------------------------------------------------------- particles
@wp.kernel
def evaluate_particle_inertia_force(
    dt: float,
    pos: wp.array[wp.vec3],
    mass: wp.array[float],
    inertia: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    # output
    particle_forces: wp.array[wp.vec3],
):
    """``f = m (y - x) / dt^2`` (the inertia line of ``solve_elasticity``); overwrites, 0 on kinematic rows."""
    p = wp.tid()
    if not particle_flags[p] & ParticleFlags.ACTIVE or mass[p] == 0.0:
        particle_forces[p] = wp.vec3(0.0)
        return
    particle_forces[p] = mass[p] * (inertia[p] - pos[p]) / (dt * dt)


@wp.kernel
def accumulate_triangle_force(
    dt: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    tri_poses: wp.array[wp.mat22],
    tri_materials: wp.array2d[float],
    tri_areas: wp.array[float],
    # output
    particle_forces: wp.array[wp.vec3],
):
    """Membrane force of one triangle on its three vertices; one thread per triangle."""
    t = wp.tid()
    if not (tri_materials[t, 0] > 0.0 or tri_materials[t, 1] > 0.0):
        return
    for v_order in range(3):
        f, _h = evaluate_neo_hookean_membrane_force_hessian(
            t,
            v_order,
            pos,
            pos_prev,
            tri_indices,
            tri_poses[t],
            tri_areas[t],
            tri_materials[t, 0],
            tri_materials[t, 1],
            tri_materials[t, 2],
            dt,
        )
        wp.atomic_add(particle_forces, tri_indices[t, v_order], f)


@wp.kernel
def accumulate_bending_force(
    dt: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    edge_rest_angles: wp.array[float],
    edge_rest_length: wp.array[float],
    edge_bending_properties: wp.array2d[float],
    # output
    particle_forces: wp.array[wp.vec3],
):
    """Dihedral bending force of one edge on its four vertices; one thread per bending edge."""
    e = wp.tid()
    if not edge_bending_properties[e, 0] > 0.0:
        return
    if edge_indices[e, 0] == -1 or edge_indices[e, 1] == -1:
        return
    for v_order in range(4):
        f, _h = evaluate_dihedral_angle_based_bending_force_hessian(
            e,
            v_order,
            pos,
            pos_prev,
            edge_indices,
            edge_rest_angles,
            edge_rest_length,
            edge_bending_properties[e, 0],
            edge_bending_properties[e, 1],
            dt,
        )
        wp.atomic_add(particle_forces, edge_indices[e, v_order], f)


@wp.kernel
def accumulate_tet_force(
    dt: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    tet_indices: wp.array2d[wp.int32],
    tet_poses: wp.array[wp.mat33],
    tet_materials: wp.array2d[float],
    # output
    particle_forces: wp.array[wp.vec3],
):
    """Stable Neo-Hookean force of one tet on its four vertices; one thread per tet."""
    t = wp.tid()
    if not (tet_materials[t, 0] > 0.0 or tet_materials[t, 1] > 0.0):
        return
    for v_order in range(4):
        f, _h = evaluate_volumetric_neo_hookean_force_and_hessian(
            t,
            v_order,
            pos_prev,
            pos,
            tet_indices,
            tet_poses[t],
            tet_materials[t, 0],
            tet_materials[t, 1],
            tet_materials[t, 2],
            dt,
        )
        wp.atomic_add(particle_forces, tet_indices[t, v_order], f)


@wp.kernel
def accumulate_spring_force(
    dt: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    spring_indices: wp.array[int],
    spring_rest_length: wp.array[float],
    spring_stiffness: wp.array[float],
    spring_damping: wp.array[float],
    # output
    particle_forces: wp.array[wp.vec3],
):
    """Spring force on both vertices; one thread per spring."""
    s = wp.tid()
    _e0, _e1, force_v0, force_v1, _h = evaluate_spring_force_and_hessian_both_vertices(
        s, dt, pos, pos_prev, spring_indices, spring_rest_length, spring_stiffness, spring_damping
    )
    wp.atomic_add(particle_forces, spring_indices[s * 2], force_v0)
    wp.atomic_add(particle_forces, spring_indices[s * 2 + 1], force_v1)


# ---------------------------------------------------------------------------------------------------- bodies
@wp.kernel
def evaluate_body_inertia_force(
    dt: float,
    body_q: wp.array[wp.transform],
    body_inertia_q: wp.array[wp.transform],
    body_mass: wp.array[float],
    body_inv_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_com: wp.array[wp.vec3],
    # outputs
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
):
    """Inertial force and torque of a body (the inertia lines of ``solve_rigid_body``); overwrites, world frame,
    torque about the centre of mass; 0 on kinematic rows."""
    b = wp.tid()
    if body_inv_mass[b] == 0.0:
        body_forces[b] = wp.vec3(0.0)
        body_torques[b] = wp.vec3(0.0)
        return
    inv_dt2 = 1.0 / (dt * dt)
    pos = wp.transform_get_translation(body_q[b])
    rot = wp.transform_get_rotation(body_q[b])
    pos_star = wp.transform_get_translation(body_inertia_q[b])
    rot_star = wp.transform_get_rotation(body_inertia_q[b])
    com = pos + wp.quat_rotate(rot, body_com[b])
    com_star = pos_star + wp.quat_rotate(rot_star, body_com[b])
    body_forces[b] = (com_star - com) * (body_mass[b] * inv_dt2)
    q_delta = wp.mul(wp.quat_inverse(rot), rot_star)
    if q_delta[3] < 0.0:
        q_delta = wp.quat(-q_delta[0], -q_delta[1], -q_delta[2], -q_delta[3])
    axis, angle = wp.quat_to_axis_angle(q_delta)
    tau_body = body_inertia[b] * (axis * angle * inv_dt2)
    body_torques[b] = wp.quat_rotate(rot, tau_body)


@wp.kernel
def accumulate_joint_force(
    dt: float,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_q_rest: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    joint_qd_start: wp.array[int],
    joint_target_q_start: wp.array[int],
    joint_constraint_start: wp.array[int],
    joint_penalty_k: wp.array[float],
    joint_rho: wp.array[float],
    joint_material_k: wp.array[float],
    joint_penalty_kd: wp.array[float],
    joint_sigma_start: wp.array[wp.vec3],
    joint_C_fric: wp.array[wp.vec3],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    joint_drive_limit_support: wp.array[float],
    joint_zero_dof: wp.array[float],
    joint_zero_vec: wp.array[wp.vec3],
    joint_is_soft: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[int],
    joint_rest_angle: wp.array[float],
    # outputs
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
):
    """Plain penalty force of one joint on its parent and child (decision D5); one thread per joint.

    ``evaluate_joint_force_hessian`` runs in its legacy branch with every row soft (``joint_is_soft`` is all 0), the
    fixed stiffness ``joint_penalty_k`` and zero multipliers; it then returns ``k P C`` and zeroes the stabilisation
    itself.
    """
    j = wp.tid()
    for side in range(2):
        b = joint_child[j]
        if side == 1:
            b = joint_parent[j]
        if b < 0:
            continue
        f, tau, _h_ll, _h_al, _h_aa = evaluate_joint_force_hessian(
            b,
            j,
            body_q,
            body_q_prev,
            body_q_rest,
            body_com,
            joint_type,
            joint_enabled,
            joint_parent,
            joint_child,
            joint_X_p,
            joint_X_c,
            joint_axis,
            joint_rod_rest_kb_local,
            joint_rod_rest_twist,
            joint_qd_start,
            joint_target_q_start,
            joint_constraint_start,
            joint_penalty_k,
            joint_rho,
            joint_material_k,
            joint_penalty_kd,
            joint_sigma_start,
            joint_C_fric,
            joint_target_ke,
            joint_target_kd,
            joint_target_q,
            joint_target_qd,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            joint_drive_limit_support,
            joint_zero_dof,  # drive multiplier
            joint_zero_dof,  # limit multiplier
            joint_zero_vec,  # lambda_lin
            joint_zero_vec,  # lambda_ang
            joint_zero_vec,  # C0_lin
            joint_zero_vec,  # C0_ang
            joint_is_soft,
            0.0,  # stabilisation alpha
            0,  # legacy branch: not compliant ALM
            joint_dof_dim,
            joint_rest_angle,
            dt,
        )
        wp.atomic_add(body_forces, b, f)
        wp.atomic_add(body_torques, b, tau)


@wp.kernel
def mask_kinematic_body_forces(
    body_inv_mass: wp.array[float],
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
):
    b = wp.tid()
    if body_inv_mass[b] == 0.0:
        body_forces[b] = wp.vec3(0.0)
        body_torques[b] = wp.vec3(0.0)


@wp.kernel
def mask_kinematic_particle_forces(
    mass: wp.array[float],
    particle_flags: wp.array[wp.int32],
    particle_forces: wp.array[wp.vec3],
):
    p = wp.tid()
    if not particle_flags[p] & ParticleFlags.ACTIVE or mass[p] == 0.0:
        particle_forces[p] = wp.vec3(0.0)


@wp.kernel
def apply_body_update(
    body_update: wp.array2d[float],  # [B, 6]: translation of the centre of mass [m], rotation vector [rad], world frame
    body_com: wp.array[wp.vec3],
    # in/out
    body_q: wp.array[wp.transform],
):
    """The pose update of ``solve_rigid_body``; one thread per body."""
    b = wp.tid()
    dx = wp.vec3(body_update[b, 0], body_update[b, 1], body_update[b, 2])
    w = wp.vec3(body_update[b, 3], body_update[b, 4], body_update[b, 5])
    pos = wp.transform_get_translation(body_q[b])
    rot = wp.transform_get_rotation(body_q[b])
    com = pos + wp.quat_rotate(rot, body_com[b])
    angle = wp.length(w)
    dq = wp.quat(0.0, 0.0, 0.0, 1.0)
    if angle > _SMALL_ANGLE:
        dq = wp.quat_from_axis_angle(w / angle, angle)
    else:
        dq = wp.normalize(wp.quat(0.5 * w[0], 0.5 * w[1], 0.5 * w[2], 1.0))
    rot_new = wp.normalize(wp.mul(dq, rot))
    com_new = com + dx
    body_q[b] = wp.transform(com_new - wp.quat_rotate(rot_new, body_com[b]), rot_new)


@wp.kernel
def body_pose_change(
    body_q_before: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    # output
    applied: wp.array2d[float],
):
    """The pose change of one iteration as [translation of the centre of mass, rotation vector], world frame."""
    b = wp.tid()
    rot0 = wp.transform_get_rotation(body_q_before[b])
    rot1 = wp.transform_get_rotation(body_q[b])
    com0 = wp.transform_get_translation(body_q_before[b]) + wp.quat_rotate(rot0, body_com[b])
    com1 = wp.transform_get_translation(body_q[b]) + wp.quat_rotate(rot1, body_com[b])
    dq = wp.mul(rot1, wp.quat_inverse(rot0))
    if dq[3] < 0.0:
        dq = wp.quat(-dq[0], -dq[1], -dq[2], -dq[3])
    axis, angle = wp.quat_to_axis_angle(dq)
    w = axis * angle
    d = com1 - com0
    applied[b, 0] = d[0]
    applied[b, 1] = d[1]
    applied[b, 2] = d[2]
    applied[b, 3] = w[0]
    applied[b, 4] = w[1]
    applied[b, 5] = w[2]


# ------------------------------------------------------------------------------------------------ local frames
@wp.kernel
def fit_local_frames(
    positions: wp.array[wp.vec3],
    sources: wp.array[wp.int32],
    row_ptr: wp.array[wp.int32],
    rest_edge: wp.array[wp.vec3],
    rest_frame: wp.array[wp.mat33],
    # output
    frames: wp.array[wp.mat33],
):
    """Frame of each particle: its rest frame carried by the best rotation of its rest 1-ring onto the current one.

    ``A = sum (x_k - c)(X_k - C)^T`` over the 1-ring and the particle itself, ``A = U S V^T``,
    ``R = U diag(1, 1, det(U V^T)) V^T``, ``F = R Q``. One thread per particle.
    """
    i = wp.tid()
    begin = row_ptr[i]
    end = row_ptr[i + 1]
    origin = positions[i]
    mean = wp.vec3(0.0)
    rest_mean = wp.vec3(0.0)
    covariance = wp.mat33(0.0)
    for e in range(begin, end):
        current = positions[sources[e]] - origin
        rest = rest_edge[e]
        mean += current
        rest_mean += rest
        covariance += wp.outer(current, rest)
    covariance -= wp.outer(mean, rest_mean) / float(wp.max(end - begin, 1))
    U = wp.mat33()
    S = wp.vec3()
    V = wp.mat33()
    wp.svd3(covariance, U, S, V)
    side = wp.sign(wp.determinant(U) * wp.determinant(V))
    frames[i] = U * wp.diag(wp.vec3(1.0, 1.0, side)) * wp.transpose(V) * rest_frame[i]
