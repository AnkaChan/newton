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
from newton._src.geometry.kernels import triangle_closest_point
from newton._src.geometry.tri_mesh_collision import (
    TriMeshCollisionInfo,
    get_edge_colliding_edges_count,
    get_vertex_colliding_triangles_count,
)
from newton._src.sim.contacts import contact_surface_point, contact_surface_separation
from newton._src.solvers.solver import integrate_rigid_body
from newton._src.solvers.vbd.particle_vbd_kernels import (
    NUM_THREADS_PER_COLLISION_PRIMITIVE,
    damp_collision,
    evaluate_dihedral_angle_based_bending_force_hessian,
    evaluate_neo_hookean_membrane_force_hessian,
    evaluate_spring_force_and_hessian_both_vertices,
    evaluate_volumetric_neo_hookean_force_and_hessian,
)
from newton._src.solvers.vbd.rigid_vbd_kernels import (
    _average_contact_material,
    compute_projected_isotropic_friction,
    evaluate_joint_force_hessian,
)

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


# ----------------------------------------------------------------------------------------- start of the iterate
@wp.kernel
def set_velocity_only_particle_start(
    dt: float,
    vel: wp.array[wp.vec3],
    inv_mass: wp.array[float],
    particle_flags: wp.array[wp.int32],
    # output
    displacements: wp.array[wp.vec3],
):
    """``initialization = "inertia-velocity-only"``: the iterate starts at ``x + dt v``. The inertial target of the
    objective keeps gravity and the external force."""
    p = wp.tid()
    if not particle_flags[p] & ParticleFlags.ACTIVE or inv_mass[p] == 0.0:
        displacements[p] = wp.vec3(0.0)
        return
    displacements[p] = vel[p] * dt


@wp.kernel
def set_velocity_only_body_start(
    dt: float,
    body_q_start: wp.array[wp.transform],
    body_qd_start: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_inertia: wp.array[wp.mat33],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    # output
    body_q: wp.array[wp.transform],
):
    """``initialization = "inertia-velocity-only"``: the pose after one step with the step-start velocity and no
    force and no gravity. The inertial target of the objective is not changed."""
    b = wp.tid()
    if body_inv_mass[b] == 0.0:
        return
    q_new, _qd = integrate_rigid_body(
        body_q_start[b],
        body_qd_start[b],
        wp.spatial_vector(),
        body_com[b],
        body_inertia[b],
        body_inv_mass[b],
        body_inv_inertia[b],
        wp.vec3(0.0),
        0.0,
        dt,
    )
    body_q[b] = q_new


# -------------------------------------------------------------------------------------------------- contact
CONTACT_LAW_CUBIC = 0
CONTACT_LAW_QUADRATIC = 1


@wp.func
def neio_contact_load(contact_law: int, d: float, r: float, k: float) -> float:
    """Normal load [N] of a contact with penetration ``p = max(r - d, 0)``.

    ``contact_law`` 0, cubic (the law of the training): ``N = k p^2 / r``, energy ``k p^3 / (3 r)``.
    ``contact_law`` 1, quadratic (the penalty of Newton's solvers): ``N = k p``, energy ``k p^2 / 2``.

    ``d`` is the signed distance [m], ``r`` the distance [m] at which the force starts (for the cubic law also its
    length scale), ``k`` the stiffness [N/m]. The two laws give the same load at ``p = r``.
    """
    p = wp.max(r - d, 0.0)
    if contact_law == 1:
        return k * p
    if r <= 0.0:
        return 0.0
    return k * p * p / r


@wp.kernel
def accumulate_body_particle_contact_force(
    contact_law: int,
    dt: float,
    friction_epsilon: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    soft_contact_count: wp.array[int],
    soft_contact_indices: wp.array[wp.vec3i],
    soft_contact_barycentric: wp.array[wp.vec3],
    soft_contact_shape: wp.array[int],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_body_vel: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
    soft_contact_ke: float,
    soft_contact_kd: float,
    soft_contact_mu: float,
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_margin: wp.array[float],
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    write_body: int,
    # outputs
    particle_forces: wp.array[wp.vec3],
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
):
    """Contact load (``contact_law``), damping and friction of one soft contact on its particles and on its body; one thread per
    soft contact. The geometry is that of ``_eval_soft_ef_contact`` of ``SolverVBD``: a particle, edge or face
    record against a point on a shape."""
    i = wp.tid()
    if i >= soft_contact_count[0]:
        return
    corners = soft_contact_indices[i]
    bary = soft_contact_barycentric[i]
    v0 = corners[0]
    c1 = corners[1]
    c2 = corners[2]
    if c1 < 0:
        bary = wp.vec3(1.0, 0.0, 0.0)
    x = bary[0] * pos[v0]
    x_prev = bary[0] * pos_prev[v0]
    radius = particle_radius[v0]
    if c1 >= 0:
        x += bary[1] * pos[c1]
        x_prev += bary[1] * pos_prev[c1]
        radius = wp.max(radius, particle_radius[c1])
    if c2 >= 0:
        x += bary[2] * pos[c2]
        x_prev += bary[2] * pos_prev[c2]
        radius = wp.max(radius, particle_radius[c2])

    shape_index = soft_contact_shape[i]
    body_index = shape_body[shape_index]
    X_wb = wp.transform_identity()
    X_wb_prev = wp.transform_identity()
    com_local = wp.vec3(0.0)
    if body_index >= 0:
        X_wb = body_q[body_index]
        X_wb_prev = body_q_prev[body_index]
        com_local = body_com[body_index]
    bx = wp.transform_point(X_wb, soft_contact_body_pos[i])
    n = soft_contact_normal[i]
    margin = shape_margin[shape_index]
    distance = wp.dot(n, x - bx)
    band = radius + margin
    if band - distance <= 0.0:
        return

    ke, kd, mu = _average_contact_material(
        soft_contact_ke,
        soft_contact_kd,
        soft_contact_mu,
        shape_material_ke[shape_index],
        shape_material_kd[shape_index],
        shape_material_mu[shape_index],
    )
    load = neio_contact_load(contact_law, distance, band, ke)
    force = load * n
    bx_prev = wp.transform_point(X_wb_prev, soft_contact_body_pos[i])
    bv = (bx - bx_prev) / dt + wp.transform_vector(X_wb, soft_contact_body_vel[i])
    u = (x - x_prev) - bv * dt  # relative displacement since step start
    approach = wp.dot(n, u)
    if approach < 0.0:
        force = force - (kd / dt) * approach * n  # damping on approach
    f_friction, _k = compute_projected_isotropic_friction(mu, load, n, u, friction_epsilon * dt)
    force = force + f_friction

    wp.atomic_add(particle_forces, v0, bary[0] * force)
    if c1 >= 0:
        wp.atomic_add(particle_forces, c1, bary[1] * force)
    if c2 >= 0:
        wp.atomic_add(particle_forces, c2, bary[2] * force)
    if write_body == 1 and body_index >= 0:
        lever = bx - wp.transform_point(X_wb, com_local)
        wp.atomic_add(body_forces, body_index, -force)
        wp.atomic_add(body_torques, body_index, wp.cross(lever, -force))


@wp.kernel
def accumulate_body_body_contact_force(
    contact_law: int,
    dt: float,
    friction_epsilon: float,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    rigid_contact_count: wp.array[int],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_point0: wp.array[wp.vec3],
    rigid_contact_point1: wp.array[wp.vec3],
    rigid_contact_offset0: wp.array[wp.vec3],
    rigid_contact_offset1: wp.array[wp.vec3],
    rigid_contact_normal: wp.array[wp.vec3],
    rigid_contact_margin0: wp.array[float],
    rigid_contact_margin1: wp.array[float],
    shape_body: wp.array[wp.int32],
    band: float,
    shape_material_ke: wp.array[float],
    shape_material_kd: wp.array[float],
    shape_material_mu: wp.array[float],
    # outputs
    body_forces: wp.array[wp.vec3],
    body_torques: wp.array[wp.vec3],
):
    """Contact load (``contact_law``), damping and friction of one rigid contact on its two bodies; one thread per rigid contact.

    The penetration is Newton's: minus the separation of the two surfaces moved out by their margins, so the force
    starts where Newton's starts. ``band`` is the length ``r`` of the cubic law, a constant of the solver; it does
    not come from the scene, and the quadratic law does not use it. The geometry (skeleton points for the normal
    part, surface anchors for friction) is that of ``evaluate_rigid_contact_from_collision`` of ``SolverVBD``."""
    i = wp.tid()
    if i >= rigid_contact_count[0]:
        return
    s0 = rigid_contact_shape0[i]
    s1 = rigid_contact_shape1[i]
    if s0 < 0 or s1 < 0:
        return
    b0 = shape_body[s0]
    b1 = shape_body[s1]
    if b0 == b1:
        return
    n = rigid_contact_normal[i]
    X_a = wp.transform_identity()
    X_a_prev = wp.transform_identity()
    com_a = wp.vec3(0.0)
    if b0 >= 0:
        X_a = body_q[b0]
        X_a_prev = body_q_prev[b0]
        com_a = body_com[b0]
    X_b = wp.transform_identity()
    X_b_prev = wp.transform_identity()
    com_b = wp.vec3(0.0)
    if b1 >= 0:
        X_b = body_q[b1]
        X_b_prev = body_q_prev[b1]
        com_b = body_com[b1]

    x_s_a = wp.transform_point(X_a, rigid_contact_point0[i])
    x_s_b = wp.transform_point(X_b, rigid_contact_point1[i])
    penetration = -contact_surface_separation(x_s_a, x_s_b, n, rigid_contact_margin0[i], rigid_contact_margin1[i])
    if penetration <= 0.0:
        return
    ke, kd, mu = _average_contact_material(
        shape_material_ke[s0],
        shape_material_kd[s0],
        shape_material_mu[s0],
        shape_material_ke[s1],
        shape_material_kd[s1],
        shape_material_mu[s1],
    )
    load = neio_contact_load(contact_law, band - penetration, band, ke)
    if load <= 0.0:
        return

    x_s_a_prev = wp.transform_point(X_a_prev, rigid_contact_point0[i])
    x_s_b_prev = wp.transform_point(X_b_prev, rigid_contact_point1[i])
    x_c_a = contact_surface_point(X_a, rigid_contact_point0[i], rigid_contact_offset0[i])
    x_c_b = contact_surface_point(X_b, rigid_contact_point1[i], rigid_contact_offset1[i])
    x_c_a_prev = contact_surface_point(X_a_prev, rigid_contact_point0[i], rigid_contact_offset0[i])
    x_c_b_prev = contact_surface_point(X_b_prev, rigid_contact_point1[i], rigid_contact_offset1[i])

    f_n = load * n
    approach = wp.dot(n, x_s_b - x_s_b_prev - x_s_a + x_s_a_prev) / dt
    if kd > 0.0 and approach < 0.0:
        f_n = f_n - kd * approach * n  # damping on approach
    slip = x_c_b - x_c_b_prev - x_c_a + x_c_a_prev
    slip = slip - n * wp.dot(n, slip)
    f_t = wp.vec3(0.0)
    if mu > 0.0:
        f_t, _k = compute_projected_isotropic_friction(mu, load, n, slip, friction_epsilon * dt)

    # normal part at the skeleton points, friction at the surface anchors
    if b0 >= 0:
        x_com = wp.transform_point(X_a, com_a)
        wp.atomic_add(body_forces, b0, -(f_n + f_t))
        wp.atomic_add(body_torques, b0, wp.cross(x_s_a - x_com, -f_n) + wp.cross(x_c_a - x_com, -f_t))
    if b1 >= 0:
        x_com = wp.transform_point(X_b, com_b)
        wp.atomic_add(body_forces, b1, f_n + f_t)
        wp.atomic_add(body_torques, b1, wp.cross(x_s_b - x_com, f_n) + wp.cross(x_c_b - x_com, f_t))


@wp.func
def neio_self_contact_force(
    load: float,
    n: wp.vec3,
    dx: wp.vec3,
    kd: float,
    mu: float,
    friction_epsilon: float,
    dt: float,
):
    """(normal + friction force at the contact, gap rate) of a self-contact pair with the normal load ``load``.

    ``dx`` is the relative displacement of the two contact points since step start. Friction is the same law as
    ``compute_friction`` of ``SolverVBD``; the caller adds the damping of ``damp_collision`` per vertex."""
    f_friction, _k = compute_projected_isotropic_friction(mu, load, n, dx, friction_epsilon * dt)
    return load * n + f_friction, wp.dot(n, dx) / dt


@wp.kernel
def accumulate_self_contact_force(
    contact_law: int,
    dt: float,
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    edge_indices: wp.array2d[wp.int32],
    collision_info_array: wp.array[TriMeshCollisionInfo],
    band: float,
    soft_contact_ke: float,
    soft_contact_kd: float,
    friction_mu: float,
    friction_epsilon: float,
    edge_edge_parallel_epsilon: float,
    # output
    particle_forces: wp.array[wp.vec3],
):
    """Cubic contact, damping and friction of the vertex-triangle and edge-edge pairs of the self-contact
    detector. The launch and the pair lists are those of ``accumulate_self_contact_force_and_hessian`` of
    ``SolverVBD`` (``NUM_THREADS_PER_COLLISION_PRIMITIVE`` threads stride over the list of one primitive); the
    colour filter is gone and the normal law is cubic with the band ``particle_self_contact_margin``."""
    t_id = wp.tid()
    collision_info = collision_info_array[0]
    primitive_id = t_id // NUM_THREADS_PER_COLLISION_PRIMITIVE
    stride_start = t_id % NUM_THREADS_PER_COLLISION_PRIMITIVE

    # edge-edge pairs: this edge's list gives the force on this edge's two vertices; the other edge has the pair too
    if primitive_id < collision_info.edge_colliding_edges_buffer_sizes.shape[0]:
        e1 = primitive_id
        offset = collision_info.edge_colliding_edges_offsets[primitive_id]
        count = get_edge_colliding_edges_count(collision_info, primitive_id)
        counter = stride_start
        while counter < count:
            e2 = collision_info.edge_colliding_edges[2 * (offset + counter) + 1]
            if e1 != -1 and e2 != -1:
                a1 = edge_indices[e1, 2]
                a2 = edge_indices[e1, 3]
                b1 = edge_indices[e2, 2]
                b2 = edge_indices[e2, 3]
                st = wp.closest_point_edge_edge(pos[a1], pos[a2], pos[b1], pos[b2], edge_edge_parallel_epsilon)
                s = st[0]
                t = st[1]
                dis = st[2]
                if 0.0 < dis < band:
                    c1 = pos[a1] + (pos[a2] - pos[a1]) * s
                    c2 = pos[b1] + (pos[b2] - pos[b1]) * t
                    n = (c1 - c2) / dis
                    c1_prev = pos_prev[a1] + (pos_prev[a2] - pos_prev[a1]) * s
                    c2_prev = pos_prev[b1] + (pos_prev[b2] - pos_prev[b1]) * t
                    dx = (c1 - c1_prev) - (c2 - c2_prev)
                    load = neio_contact_load(contact_law, dis, band, soft_contact_ke)
                    force, gap_rate = neio_self_contact_force(
                        load, n, dx, soft_contact_kd, friction_mu, friction_epsilon, dt
                    )
                    w0 = 1.0 - s
                    w1 = s
                    d0, _h0 = damp_collision(gap_rate, w0, n, soft_contact_kd, dt)
                    d1, _h1 = damp_collision(gap_rate, w1, n, soft_contact_kd, dt)
                    wp.atomic_add(particle_forces, a1, w0 * force + d0)
                    wp.atomic_add(particle_forces, a2, w1 * force + d1)
            counter += NUM_THREADS_PER_COLLISION_PRIMITIVE

    # vertex-triangle pairs: this vertex's list gives the force on the vertex and on the triangle's three vertices
    if primitive_id < collision_info.vertex_colliding_triangles_buffer_sizes.shape[0]:
        v = primitive_id
        offset = collision_info.vertex_colliding_triangles_offsets[primitive_id]
        count = get_vertex_colliding_triangles_count(collision_info, primitive_id)
        counter = stride_start
        while counter < count:
            tri = collision_info.vertex_colliding_triangles[(offset + counter) * 2 + 1]
            if v != -1 and tri != -1:
                ta = tri_indices[tri, 0]
                tb = tri_indices[tri, 1]
                tc = tri_indices[tri, 2]
                closest, bary, _feature = triangle_closest_point(pos[ta], pos[tb], pos[tc], pos[v])
                diff = pos[v] - closest
                dis = wp.length(diff)
                if 0.0 < dis < band:
                    n = diff / dis
                    closest_prev = bary[0] * pos_prev[ta] + bary[1] * pos_prev[tb] + bary[2] * pos_prev[tc]
                    dx = (pos[v] - pos_prev[v]) - (closest - closest_prev)
                    load = neio_contact_load(contact_law, dis, band, soft_contact_ke)
                    force, gap_rate = neio_self_contact_force(
                        load, n, dx, soft_contact_kd, friction_mu, friction_epsilon, dt
                    )
                    da, _ha = damp_collision(gap_rate, -bary[0], n, soft_contact_kd, dt)
                    db, _hb = damp_collision(gap_rate, -bary[1], n, soft_contact_kd, dt)
                    dc, _hc = damp_collision(gap_rate, -bary[2], n, soft_contact_kd, dt)
                    dv, _hv = damp_collision(gap_rate, 1.0, n, soft_contact_kd, dt)
                    wp.atomic_add(particle_forces, ta, -bary[0] * force + da)
                    wp.atomic_add(particle_forces, tb, -bary[1] * force + db)
                    wp.atomic_add(particle_forces, tc, -bary[2] * force + dc)
                    wp.atomic_add(particle_forces, v, force + dv)
            counter += NUM_THREADS_PER_COLLISION_PRIMITIVE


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
