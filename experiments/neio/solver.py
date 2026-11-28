# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``SolverNeIO``: the Newton solver of the Neural Intrinsic Optimizer (design chapter 1).

The step is the step of ``SolverVBD``: detection, ``_initialize_rigid_bodies``, ``_initialize_particles``,
``iterations`` times the two solve methods, ``_finalize_rigid_bodies``, ``_finalize_particles``. Setup, detection,
truncation, the forward step and the velocity update are inherited unchanged. One thing differs: the solve of an
iteration. ``SolverVBD`` solves one block per node, Gauss-Seidel by colour. ``SolverNeIO`` evaluates the forces of
all bodies and particles once (``_evaluate_forces``), lets the two learned optimizers compute their updates from
those forces, and applies both.

Nothing is added to ``Model`` or ``State``. The optimizer histories live on the optimizers.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping

import torch
import warp as wp

from newton._src.solvers.vbd.particle_vbd_kernels import forward_step
from newton._src.solvers.vbd.solver_vbd import SolverVBD

from . import kernels as K
from .deformable import NeIODeformable  # noqa: F401  (registers "neio_deformable")
from .optimizer import NeIOOptimizer, NeIOStateData
from .rigid import NeIORigid  # noqa: F401  (registers "neio_rigid")

INITIALIZATION = ("inertia-full", "inertia-velocity-only")
CONTACT_LAW = {"cubic": K.CONTACT_LAW_CUBIC, "quadratic": K.CONTACT_LAW_QUADRATIC}


class SolverNeIO(SolverVBD):
    """Implicit solver for rigid bodies and particles whose iteration is a learned optimizer.

    Args:
        model: The model to simulate. It must be coloured (``ModelBuilder.color``), because the inherited
            ``SolverVBD`` setup requires it; ``SolverNeIO`` itself does not use the colours.
        iterations: Iterations per step.
        friction_epsilon: Slip velocity below which friction is regularised [m/s], as ``SolverVBD``.
        rigid_optimizer: Registered name of the optimizer of the bodies, an instance, or None. With None the bodies
            are not integrated and the particles collide against the poses of the state.
        rigid_optimizer_options: Constructor options of that optimizer (``checkpoint``, ``history_at_step_start``,
            ``inference``); only with a name.
        particle_optimizer: The same for the particles.
        particle_optimizer_options: Constructor options of the particle optimizer.
        particle_enable_self_contact: As ``SolverVBD``.
        particle_self_contact_margin: As ``SolverVBD`` [m]: the distance at which self-contact pairs start to
            interact; it is the band of the cubic contact law for self-contact.
        particle_self_contact_gap: As ``SolverVBD`` [m]: extra detection distance; detection queries margin + gap.
        particle_vertex_contact_buffer_size: As ``SolverVBD``.
        particle_edge_contact_buffer_size: As ``SolverVBD``.
        dat_conservative_bound_relaxation: As ``SolverVBD``.
        rigid_joint_linear_ke: Stiffness of the structural linear joint rows [N/m], as ``SolverVBD``.
        rigid_joint_angular_ke: Stiffness of the structural angular joint rows [N m/rad], as ``SolverVBD``.
        contact_law: Normal load of every contact (body-body, body-particle, self-contact) as a function of the
            penetration ``p``. ``"cubic"``: ``N = k p^2 / r``, the law the checkpoints trained with. ``"quadratic"``:
            ``N = k p``, the penalty of Newton's solvers. ``k`` is the stiffness of the model in both.
        rigid_contact_band: Band length ``r`` of the cubic contact law ``N = k p^2 / r`` for body-body contact
            [m]. ``p`` is Newton's penetration: the overlap of the two contact surfaces as the model defines them
            (``shape_margin`` included). The force starts where Newton's starts, so a scene needs no change. The
            default is the value of the rigid checkpoint's training.
        rigid_soft_enable_dat: As ``SolverVBD``: truncate body pose updates against the rigid-soft division planes.
        initialization: Where the iterate starts in a step. ``"inertia-full"``: at the inertial target, which
            includes gravity and the external force, as ``SolverVBD``. ``"inertia-velocity-only"``: at ``x + dt v``,
            as the checkpoints trained. The objective is the same in both: its inertial target always includes
            gravity and the external force.
        collision_pipeline: As ``SolverBase``: the solver detects; ``step`` then takes ``contacts=None``.
        collision_frequency: As ``SolverBase``.
        collision_frequency_type: As ``SolverBase``.
    """

    def __init__(
        self,
        model,
        *,
        iterations: int = 10,
        friction_epsilon: float = 1e-2,
        rigid_optimizer: str | NeIOOptimizer | None = "neio_rigid",
        rigid_optimizer_options: dict | None = None,
        particle_optimizer: str | NeIOOptimizer | None = "neio_deformable",
        particle_optimizer_options: dict | None = None,
        particle_enable_self_contact: bool = False,
        particle_self_contact_margin: float | None = None,
        particle_self_contact_gap: float | None = None,
        particle_vertex_contact_buffer_size: int = 32,
        particle_edge_contact_buffer_size: int = 64,
        dat_conservative_bound_relaxation: float = 0.85,
        rigid_joint_linear_ke: float = 1.0e5,
        rigid_joint_angular_ke: float = 1.0e5,
        contact_law: str = "cubic",
        rigid_contact_band: float = 5.0e-3,
        rigid_soft_enable_dat: bool = False,
        initialization: str = "inertia-full",
        collision_pipeline=None,
        collision_frequency: Mapping | None = None,
        collision_frequency_type: Mapping | None = None,
    ):
        if initialization == "inertia-adaptive":
            raise NotImplementedError('initialization "inertia-adaptive" is reserved and not implemented in stage 1')
        if initialization not in INITIALIZATION:
            raise ValueError(f"initialization must be one of {INITIALIZATION}, got {initialization!r}")
        if int(model.particle_count) > 0 and particle_optimizer is None:
            raise ValueError("the model has particles: SolverNeIO needs a particle_optimizer to integrate them")
        if contact_law not in CONTACT_LAW:
            raise ValueError(f"contact_law must be one of {tuple(CONTACT_LAW)}, got {contact_law!r}")
        self.contact_law = contact_law
        self._contact_law = CONTACT_LAW[contact_law]
        if not rigid_contact_band > 0.0:
            raise ValueError(f"rigid_contact_band must be > 0, got {rigid_contact_band}")
        self.initialization = initialization
        self.rigid_contact_band = float(rigid_contact_band)
        has_bodies = int(model.body_count) > 0
        has_particles = int(model.particle_count) > 0
        super().__init__(
            model,
            iterations=iterations,
            friction_epsilon=friction_epsilon,
            dat_conservative_bound_relaxation=dat_conservative_bound_relaxation,
            integrate_with_external_rigid_solver=has_bodies and rigid_optimizer is None,
            particle_enable_self_contact=particle_enable_self_contact,
            particle_self_contact_margin=particle_self_contact_margin,
            particle_self_contact_gap=particle_self_contact_gap,
            particle_vertex_contact_buffer_size=particle_vertex_contact_buffer_size,
            particle_edge_contact_buffer_size=particle_edge_contact_buffer_size,
            particle_enable_tile_solve=False,
            # the plain penalty objective of decision D5: the legacy branch with a fixed stiffness, never ramped
            rigid_compliant_alm=False,
            rigid_avbd_beta=0.0,
            rigid_joint_linear_ke=rigid_joint_linear_ke,
            rigid_joint_angular_ke=rigid_joint_angular_ke,
            rigid_soft_enable_dat=rigid_soft_enable_dat,
            collision_pipeline=collision_pipeline,
            collision_frequency=collision_frequency,
            collision_frequency_type=collision_frequency_type,
        )
        device = self.device
        # Diagnostics for demos and tests, off by default. With True, each step writes four numbers into the row
        # ``convergence_slot`` of ``convergence_buffer`` and then advances the slot: the norm of the particle forces
        # at the first iteration and at the final iterate, and the same for the bodies (one extra force pass per
        # step). The writes are device operations, so a captured step replays them; the caller sets the slot before
        # a capture and reads the buffer after a replay.
        self.record_convergence = False
        self.convergence_buffer = torch.zeros(64, 4, dtype=torch.float32, device=wp.device_to_torch(device))
        self.convergence_slot = 0
        self._first_iteration = True
        self._data = NeIOStateData()
        self._pending_displacement = None
        self._integrate_bodies = has_bodies and self._integrates_rigid_bodies

        # constant inputs of the joint evaluator in its plain penalty form: every row soft, zero multipliers
        if self._integrate_bodies:
            rows = int(self.joint_is_hard.shape[0])
            self._joint_is_soft = wp.zeros(max(rows, 1), dtype=wp.int32, device=device)
            self._joint_zero_dof = wp.zeros(max(int(model.joint_dof_count), 1), dtype=float, device=device)
            self._joint_zero_vec = wp.zeros(max(int(model.joint_count), 1), dtype=wp.vec3, device=device)
            self._body_update = wp.zeros((int(model.body_count), 6), dtype=float, device=device)
            self._body_applied = wp.zeros((int(model.body_count), 6), dtype=float, device=device)
            self._body_q_before = wp.zeros(int(model.body_count), dtype=wp.transform, device=device)
            self._body_q_start = wp.zeros(int(model.body_count), dtype=wp.transform, device=device)
            self._body_qd_start = wp.zeros(int(model.body_count), dtype=wp.spatial_vector, device=device)
        if has_particles:
            self._particle_q_before = wp.zeros(int(model.particle_count), dtype=wp.vec3, device=device)
        if not self._integrate_bodies:
            # the body side of a soft contact is not written then; the kernel still needs an array
            self._unused_body_forces = wp.zeros(1, dtype=wp.vec3, device=device)

        self._force_launch = wp.launch
        self._force_cache = None
        self.rigid_optimizer = self._make_optimizer(
            rigid_optimizer, rigid_optimizer_options, self._integrate_bodies, "rigid_optimizer"
        )
        self.particle_optimizer = self._make_optimizer(
            particle_optimizer, particle_optimizer_options, has_particles, "particle_optimizer"
        )
        if any(getattr(opt, "inference", None) == "warp" for opt in (self.rigid_optimizer, self.particle_optimizer)):
            from .warp_optimizer import _LaunchCache

            self._force_cache = _LaunchCache(self.device)
            self._force_launch = self._force_cache.launch

    def _make_optimizer(self, optimizer, options, needed: bool, slot: str) -> NeIOOptimizer | None:
        if optimizer is None or not needed:
            if isinstance(optimizer, str) and options:
                raise ValueError(f"{slot}_options were given, but the model has no entity for {slot}")
            return None
        if isinstance(optimizer, NeIOOptimizer):
            if options:
                raise ValueError(f"{slot}_options apply to a named optimizer; a given instance keeps its own")
            optimizer.bind(self)
            return optimizer
        return NeIOOptimizer.create(optimizer, self, **(options or {}))

    # ------------------------------------------------------------------------------------------------ streams
    @contextlib.contextmanager
    def _torch_on_warp_stream(self):
        """Inside ``step`` torch runs on Warp's current stream, the one a caller captures with
        ``wp.ScopedCapture``. Outside a capture the handoff with the caller's torch stream is fenced both ways."""
        if not self.device.is_cuda:
            yield
            return
        warp_stream = wp.get_stream(self.device)
        caller = wp.stream_from_torch(torch.cuda.current_stream(wp.device_to_torch(self.device)))
        fence = not warp_stream.is_capturing and caller.cuda_stream != warp_stream.cuda_stream
        if fence:
            warp_stream.wait_event(caller.record_event())
        try:
            with torch.cuda.stream(wp.stream_to_torch(warp_stream)):
                yield
        finally:
            if fence:
                caller.wait_event(warp_stream.record_event())

    # ------------------------------------------------------------------------------------------------- Newton
    def step(self, state_in, state_out, control, contacts, dt: float) -> None:
        self._first_iteration = True
        with torch.no_grad(), self._torch_on_warp_stream():
            super().step(state_in, state_out, control, contacts, dt)

    def reset(self, state, world_mask=None, flags=None) -> None:
        """As ``SolverVBD.reset``; also clears the optimizer histories of the selected worlds."""
        super().reset(state, world_mask, flags)
        mask = self._normalize_reset_world_mask(world_mask)
        for optimizer in (self.rigid_optimizer, self.particle_optimizer):
            if optimizer is not None:
                optimizer.reset(mask)

    def notify_model_changed(self, flags) -> None:
        super().notify_model_changed(flags)
        cache = getattr(self, "_force_cache", None)
        if cache is not None:
            cache.commands.clear()
        for optimizer in (getattr(self, "rigid_optimizer", None), getattr(self, "particle_optimizer", None)):
            if optimizer is not None:
                optimizer.bind(self)

    # ------------------------------------------------------------------------------------------------- phases
    def _initialize_rigid_bodies(self, state_in, control, contacts, dt: float, update_rigid_history: bool):
        """As ``SolverVBD``; then the start of the iterate of the chosen ``initialization``."""
        velocity_only = self._integrate_bodies and self.initialization == "inertia-velocity-only"
        if velocity_only:
            wp.copy(self._body_q_start, state_in.body_q)
            wp.copy(self._body_qd_start, state_in.body_qd)
        super()._initialize_rigid_bodies(state_in, control, contacts, dt, update_rigid_history)
        if velocity_only:
            model = self.model
            wp.launch(
                K.set_velocity_only_body_start,
                dim=model.body_count,
                inputs=[
                    float(dt),
                    self._body_q_start,
                    self._body_qd_start,
                    model.body_com,
                    model.body_inertia,
                    self.body_inv_mass_effective,
                    self.body_inv_inertia_effective,
                ],
                outputs=[state_in.body_q],
                device=self.device,
            )
            self._rigid_penetration_free_truncation(state_in, contacts)

    def _initialize_particles(self, state_in, state_out, contacts, dt: float):
        """As ``SolverVBD``; with ``"inertia-velocity-only"`` the start displacement is ``dt v``."""
        model = self.model
        if model.particle_count == 0 or self.initialization == "inertia-full":
            super()._initialize_particles(state_in, state_out, contacts, dt)
            return
        if not self.rigid_soft_enable_dat and not self.particle_enable_self_contact:
            self.pos_prev_collision_detection.assign(state_in.particle_q)
            self.particle_displacements.zero_()
        wp.launch(
            forward_step,
            dim=model.particle_count,
            inputs=[
                float(dt),
                model.gravity,
                model.particle_world,
                self.particle_q_prev,
                state_in.particle_q,
                state_in.particle_qd,
                model.particle_inv_mass,
                state_in.particle_f,
                model.particle_flags,
            ],
            outputs=[self.inertia, self.particle_displacements],
            device=self.device,
        )
        wp.launch(
            K.set_velocity_only_particle_start,
            dim=model.particle_count,
            inputs=[float(dt), state_in.particle_qd, model.particle_inv_mass, model.particle_flags],
            outputs=[self.particle_displacements],
            device=self.device,
        )
        self._penetration_free_truncation(state_in, contacts)

    def _begin_iterations(self, state_in, contacts, dt: float) -> None:
        """The optimizers' view of this step, after the inherited initialize phases."""
        data = self._data
        data.dt = float(dt)
        data.contacts = contacts
        if self.particle_optimizer is not None:
            data.particle_q_prev = wp.to_torch(self.particle_q_prev)
            data.particle_inertia = wp.to_torch(self.inertia)
            data.particle_q = wp.to_torch(state_in.particle_q)
            data.particle_forces = wp.to_torch(self.particle_forces)
            self.particle_optimizer.initialize(data)
        if self.rigid_optimizer is not None:
            data.body_q_prev = wp.to_torch(self.body_q_prev)
            data.body_inertia_q = wp.to_torch(self.body_inertia_q)
            data.body_q = wp.to_torch(state_in.body_q)
            data.body_forces = wp.to_torch(self.body_forces)
            data.body_torques = wp.to_torch(self.body_torques)
            self.rigid_optimizer.initialize(data)

    def _solve_rigid_body_iteration(self, state_in, state_out, control, contacts, dt: float):
        """One force pass on bodies and particles, both optimizer passes from the same iterate, then the body
        update. The particle update follows in ``_solve_particle_iteration``."""
        first = self._first_iteration
        if first:
            self._begin_iterations(state_in, contacts, dt)
            self._first_iteration = False
        self._evaluate_forces(state_in, state_out, control, contacts, dt)
        if first and self.record_convergence:
            self._step_args = (state_in, state_out, control, contacts, dt)
            self._write_gradient_norms(0)

        # the two passes are independent: neither reads the other's output (design F7)
        body_update = None
        if self.rigid_optimizer is not None:
            body_update = self.rigid_optimizer.iterate(self._data, first)
            if getattr(self.rigid_optimizer, "inference", None) == "warp":
                body_update = self.rigid_optimizer._warp.filter_update()
            else:
                keep = torch.isfinite(body_update).all(dim=1) & ~self.rigid_optimizer.kinematic
                body_update = torch.where(keep[:, None], body_update, torch.zeros_like(body_update))
        self._pending_displacement = None
        if self.particle_optimizer is not None:
            displacement = self.particle_optimizer.iterate(self._data, first)
            if getattr(self.particle_optimizer, "inference", None) == "warp":
                self._pending_displacement = self.particle_optimizer._warp.filter_update()
            else:
                keep = torch.isfinite(displacement).all(dim=1) & ~self.particle_optimizer.kinematic
                self._pending_displacement = torch.where(keep[:, None], displacement, torch.zeros_like(displacement))

        if body_update is not None:
            self._apply_rigid_body_update(state_in, contacts, body_update)

    def _apply_rigid_body_update(self, state_in, contacts, body_update: torch.Tensor) -> None:
        model = self.model
        wp.copy(self._body_q_before, state_in.body_q)
        if getattr(self.rigid_optimizer, "inference", None) == "warp":
            wp.copy(self._body_update, wp.from_torch(body_update))
        else:
            wp.to_torch(self._body_update).copy_(body_update)
        wp.launch(
            K.apply_body_update,
            dim=model.body_count,
            inputs=[self._body_update, model.body_com],
            outputs=[state_in.body_q],
            device=self.device,
        )
        applied = body_update
        if self.rigid_soft_enable_dat:
            self._rigid_penetration_free_truncation(state_in, contacts)
            wp.launch(
                K.body_pose_change,
                dim=model.body_count,
                inputs=[self._body_q_before, state_in.body_q, model.body_com],
                outputs=[self._body_applied],
                device=self.device,
            )
            # a body that the truncation did not shorten keeps its update bit for bit: the optimizer history then
            # keeps the exact body-frame step (see NeIORigid.commit)
            if getattr(self.rigid_optimizer, "inference", None) == "warp":
                applied = self.rigid_optimizer._warp.select_truncated(self._body_applied, self.body_truncation_ts)
            else:
                truncated = wp.to_torch(self.body_truncation_ts) < 1.0
                applied = torch.where(truncated[:, None], wp.to_torch(self._body_applied), body_update)
        self.rigid_optimizer.commit(applied)

    def _solve_particle_iteration(self, state_in, state_out, contacts, dt: float):
        """Apply the particle displacement of this iteration through the inherited truncation."""
        if self.model.particle_count == 0:
            return
        if self._pending_displacement is not None:
            wp.copy(self._particle_q_before, state_in.particle_q)
            accelerated = getattr(self.particle_optimizer, "inference", None) == "warp"
            if accelerated:
                self.particle_optimizer._warp.add_displacement(self.particle_displacements)
            else:
                wp.to_torch(self.particle_displacements).add_(self._pending_displacement)
            self._penetration_free_truncation(state_in, contacts)  # writes state_in.particle_q
            if accelerated:
                applied = self.particle_optimizer._warp.applied_displacement(
                    self._particle_q_before, state_in.particle_q
                )
            else:
                applied = wp.to_torch(state_in.particle_q) - wp.to_torch(self._particle_q_before)
            self.particle_optimizer.commit(applied)
            self._pending_displacement = None
        wp.copy(state_out.particle_q, state_in.particle_q)

    def _write_gradient_norms(self, column: int) -> None:
        """Norms of the current forces into the convergence buffer (columns 0, 1: particles; 2, 3: bodies)."""
        row = self.convergence_buffer[self.convergence_slot % self.convergence_buffer.shape[0]]
        if self.particle_optimizer is not None:
            row[column] = wp.to_torch(self.particle_forces).norm()
        if self.rigid_optimizer is not None:
            row[2 + column] = torch.cat((wp.to_torch(self.body_forces), wp.to_torch(self.body_torques)), -1).norm()

    def _finalize_rigid_bodies(self, state_in, state_out, dt: float):
        if self.record_convergence and not self._first_iteration:
            # the forces at the final iterate, before the velocity update changes the step-start copies
            self._evaluate_forces(*self._step_args)
            self._write_gradient_norms(1)
            self.convergence_slot += 1
        super()._finalize_rigid_bodies(state_in, state_out, dt)

    # ---------------------------------------------------------------------------------------------- objective
    def _evaluate_forces(self, state_in, state_out, control, contacts, dt: float) -> None:
        """``particle_forces``, ``body_forces``, ``body_torques`` = minus the gradient of the objective at the
        iterate. Called once per iteration, at its start. One launch per element kind, atomic adds."""
        model = self.model
        device = self.device
        dt = float(dt)
        if model.particle_count and self.particle_optimizer is not None:
            pos, pos_prev = state_in.particle_q, self.particle_q_prev
            self._force_launch(
                K.evaluate_particle_inertia_force,
                dim=model.particle_count,
                inputs=[dt, pos, model.particle_mass, self.inertia, model.particle_flags],
                outputs=[self.particle_forces],
                device=device,
            )
            if model.tri_count:
                self._force_launch(
                    K.accumulate_triangle_force,
                    dim=model.tri_count,
                    inputs=[
                        dt,
                        pos,
                        pos_prev,
                        model.tri_indices,
                        model.tri_poses,
                        model.tri_materials,
                        model.tri_areas,
                    ],
                    outputs=[self.particle_forces],
                    device=device,
                )
            if model.edge_count:
                self._force_launch(
                    K.accumulate_bending_force,
                    dim=model.edge_count,
                    inputs=[
                        dt,
                        pos,
                        pos_prev,
                        model.edge_indices,
                        model.edge_rest_angle,
                        model.edge_rest_length,
                        model.edge_bending_properties,
                    ],
                    outputs=[self.particle_forces],
                    device=device,
                )
            if model.tet_count:
                self._force_launch(
                    K.accumulate_tet_force,
                    dim=model.tet_count,
                    inputs=[dt, pos, pos_prev, model.tet_indices, model.tet_poses, model.tet_materials],
                    outputs=[self.particle_forces],
                    device=device,
                )
            if model.spring_count:
                self._force_launch(
                    K.accumulate_spring_force,
                    dim=model.spring_count,
                    inputs=[
                        dt,
                        pos,
                        pos_prev,
                        model.spring_indices,
                        model.spring_rest_length,
                        model.spring_stiffness,
                        model.spring_damping,
                    ],
                    outputs=[self.particle_forces],
                    device=device,
                )

        if self.rigid_optimizer is not None:
            self._force_launch(
                K.evaluate_body_inertia_force,
                dim=model.body_count,
                inputs=[
                    dt,
                    state_in.body_q,
                    self.body_inertia_q,
                    model.body_mass,
                    self.body_inv_mass_effective,
                    model.body_inertia,
                    model.body_com,
                ],
                outputs=[self.body_forces, self.body_torques],
                device=device,
            )
            if model.joint_count:
                self._force_launch(
                    K.accumulate_joint_force,
                    dim=model.joint_count,
                    inputs=[
                        dt,
                        state_in.body_q,
                        self.body_q_prev,
                        model.body_q,
                        model.body_com,
                        model.joint_type,
                        model.joint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        model.joint_axis,
                        self.joint_rod_rest_kb_local,
                        self.joint_rod_rest_twist,
                        model.joint_qd_start,
                        model.joint_target_q_start,
                        self.joint_constraint_start,
                        self.joint_material_k,  # the fixed penalty stiffness of every row
                        self.joint_rho,
                        self.joint_material_k,
                        self.joint_penalty_kd,
                        self.joint_sigma_start,
                        self.joint_C_fric,
                        model.joint_target_ke,
                        model.joint_target_kd,
                        control.joint_target_q,
                        control.joint_target_qd,
                        model.joint_limit_lower,
                        model.joint_limit_upper,
                        model.joint_limit_ke,
                        model.joint_limit_kd,
                        self.joint_drive_limit_support,
                        self._joint_zero_dof,
                        self._joint_zero_vec,
                        self._joint_is_soft,
                        model.joint_dof_dim,
                        self.joint_rest_angle,
                    ],
                    outputs=[self.body_forces, self.body_torques],
                    device=device,
                )

        self._evaluate_contact_forces(state_in, state_out, contacts, dt)

        if model.particle_count and self.particle_optimizer is not None:
            self._force_launch(
                K.mask_kinematic_particle_forces,
                dim=model.particle_count,
                inputs=[model.particle_mass, model.particle_flags],
                outputs=[self.particle_forces],
                device=device,
            )
        if self.rigid_optimizer is not None:
            self._force_launch(
                K.mask_kinematic_body_forces,
                dim=model.body_count,
                inputs=[self.body_inv_mass_effective],
                outputs=[self.body_forces, self.body_torques],
                device=device,
            )

    def _evaluate_contact_forces(self, state_in, state_out, contacts, dt: float) -> None:
        """The cubic contact forces of design chapter 3: one launch per contact kind, atomic adds on both sides."""
        model = self.model
        device = self.device
        integrate = self.rigid_optimizer is not None
        if contacts is not None and model.particle_count and self.particle_optimizer is not None and model.shape_count:
            # the body poses the particles collide against, as SolverVBD selects them
            if self.integrate_with_external_rigid_solver:
                body_q, body_q_prev = state_out.body_q, state_in.body_q
            else:
                body_q = state_in.body_q
                body_q_prev = self.body_q_prev if model.body_count > 0 else None
            if body_q is None:
                body_q = self._empty_body_q
            if body_q_prev is None:
                body_q_prev = self._empty_body_q
            self._force_launch(
                K.accumulate_body_particle_contact_force,
                dim=contacts.soft_contact_max,
                inputs=[
                    self._contact_law,
                    dt,
                    self.friction_epsilon,
                    state_in.particle_q,
                    self.particle_q_prev,
                    model.particle_radius,
                    contacts.soft_contact_count,
                    contacts.soft_contact_indices,
                    contacts.soft_contact_barycentric,
                    contacts.soft_contact_shape,
                    contacts.soft_contact_body_pos,
                    contacts.soft_contact_body_vel,
                    contacts.soft_contact_normal,
                    model.soft_contact_ke,
                    model.soft_contact_kd,
                    model.soft_contact_mu,
                    model.shape_material_ke,
                    model.shape_material_kd,
                    model.shape_material_mu,
                    model.shape_margin,
                    model.shape_body,
                    body_q,
                    body_q_prev,
                    model.body_com,
                    int(integrate),
                ],
                outputs=[
                    self.particle_forces,
                    self.body_forces if integrate else self._unused_body_forces,
                    self.body_torques if integrate else self._unused_body_forces,
                ],
                device=device,
            )
        if model.particle_count and self.particle_optimizer is not None and self.particle_enable_self_contact:
            self._force_launch(
                K.accumulate_self_contact_force,
                dim=self.particle_self_contact_evaluation_kernel_launch_size,
                inputs=[
                    self._contact_law,
                    dt,
                    state_in.particle_q,
                    self.particle_q_prev,
                    model.tri_indices,
                    model.edge_indices,
                    self.trimesh_collision_info,
                    self.particle_self_contact_margin,
                    model.soft_contact_ke,
                    model.soft_contact_kd,
                    model.soft_contact_mu,
                    self.friction_epsilon,
                    self._self_contact_edge_edge_parallel_epsilon,
                ],
                outputs=[self.particle_forces],
                device=device,
            )
        if contacts is not None and integrate and contacts.rigid_contact_max:
            self._force_launch(
                K.accumulate_body_body_contact_force,
                dim=contacts.rigid_contact_max,
                inputs=[
                    self._contact_law,
                    dt,
                    self.friction_epsilon,
                    state_in.body_q,
                    self.body_q_prev,
                    model.body_com,
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_offset0,
                    contacts.rigid_contact_offset1,
                    contacts.rigid_contact_normal,
                    contacts.rigid_contact_margin0,
                    contacts.rigid_contact_margin1,
                    model.shape_body,
                    self.rigid_contact_band,
                    model.shape_material_ke,
                    model.shape_material_kd,
                    model.shape_material_mu,
                ],
                outputs=[self.body_forces, self.body_torques],
                device=device,
            )
