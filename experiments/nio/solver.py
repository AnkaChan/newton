# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``SolverNIO``: the Newton solver of design chapter 2.

``step`` runs the three phases of ``SolverVBD`` on the hex corners of chapter 1: initialize (step-start copies, the
inertial prediction, the iterate ``state_out.nio.corner_q``), ``iterations`` times one iteration (forces at the
current iterate, the optimizer's displacement, the validity guard, the applied displacement to the optimizer),
finalize (velocities). The solver owns the physical state, the physical objective (``objective.py``), the detection
placeholder and the Newton interface; the iteration itself is ``NIOOptimizer.iterate``, created by name. Everything
is SI and flat; nothing physical survives between steps; ``step`` is the only public method and is capturable by the
caller.
"""

from __future__ import annotations

import contextlib

import torch
import warp as wp

from newton import StateFlags
from newton._src.solvers.solver import SolverBase

from .builder import VEC8F, VEC8I
from .objective import Objective, aligned_streams
from .optimizer import NIOOptimizer, NIOStateData


@wp.kernel
def update_collision_proxy_kernel(
    corner_q: wp.array[wp.vec3],
    corner_qd: wp.array[wp.vec3],
    cells: wp.array[VEC8I],
    proxy_particle: wp.array[wp.int32],
    proxy_cell: wp.array[wp.int32],
    proxy_weights: wp.array[VEC8F],
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
):
    """Proxy vertex = trilinear combination of its cell's corners (chapter 1, nio:proxy)."""
    r = wp.tid()
    corners = cells[proxy_cell[r]]
    w = proxy_weights[r]
    p = wp.vec3(0.0)
    v = wp.vec3(0.0)
    for k in range(8):
        p += w[k] * corner_q[corners[k]]
        v += w[k] * corner_qd[corners[k]]
    particle_q[proxy_particle[r]] = p
    particle_qd[proxy_particle[r]] = v


@wp.kernel
def gather_external_force_kernel(
    particle_f: wp.array[wp.vec3],
    cells: wp.array[VEC8I],
    proxy_particle: wp.array[wp.int32],
    proxy_cell: wp.array[wp.int32],
    proxy_weights: wp.array[VEC8F],
    corner_f: wp.array[wp.vec3],
):
    """The transpose of the proxy interpolation: a force on a proxy particle lands on its cell's corners."""
    r = wp.tid()
    f = particle_f[proxy_particle[r]]
    corners = cells[proxy_cell[r]]
    w = proxy_weights[r]
    for k in range(8):
        wp.atomic_add(corner_f, corners[k], w[k] * f)


@wp.kernel
def initialize_corners_kernel(
    q_in: wp.array[wp.vec3],
    qd_in: wp.array[wp.vec3],
    corner_f: wp.array[wp.vec3],
    mass: wp.array[float],
    pinned: wp.array[wp.bool],
    corner_world: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],  # [world_count + 1] or [1]
    dt: float,
    corner_q_prev: wp.array[wp.vec3],
    corner_qd_prev: wp.array[wp.vec3],
    inertia: wp.array[wp.vec3],
    q_out: wp.array[wp.vec3],
):
    """The forward_step rule of SolverVBD on the corners: inertia = q + (qd + (g + f / m) dt) dt, pinned rows q."""
    n = wp.tid()
    q = q_in[n]
    qd = qd_in[n]
    corner_q_prev[n] = q
    corner_qd_prev[n] = qd
    if pinned[n]:
        inertia[n] = q
        q_out[n] = q
        return
    rows = gravity.shape[0]
    row = corner_world[n]
    if row < 0 or row >= rows:
        row = rows - 1
    a = gravity[row] + corner_f[n] / mass[n]
    y = q + (qd + a * dt) * dt
    inertia[n] = y
    q_out[n] = y


@wp.kernel
def finalize_corners_kernel(
    corner_q_prev: wp.array[wp.vec3],
    corner_qd_prev: wp.array[wp.vec3],
    pinned: wp.array[wp.bool],
    inv_dt: float,
    q_out: wp.array[wp.vec3],
    qd_out: wp.array[wp.vec3],
):
    """update_velocity of SolverVBD on the corners; a pinned corner keeps the values of state_in (chapter 1)."""
    n = wp.tid()
    if pinned[n]:
        q_out[n] = corner_q_prev[n]
        qd_out[n] = corner_qd_prev[n]
        return
    qd_out[n] = (q_out[n] - corner_q_prev[n]) * inv_dt


@wp.kernel
def reset_corners_kernel(
    model_q: wp.array[wp.vec3],
    model_qd: wp.array[wp.vec3],
    corner_world: wp.array[wp.int32],
    world_mask: wp.array[wp.bool],  # [world_count + 1] or empty = all
    reset_q: int,
    reset_qd: int,
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
):
    n = wp.tid()
    if world_mask.shape[0] > 0:
        w = corner_world[n]
        if w < 0:
            w = world_mask.shape[0] - 1
        if not world_mask[w]:
            return
    if reset_q:
        q[n] = model_q[n]
    if reset_qd:
        qd[n] = model_qd[n]


class SolverNIO(SolverBase):
    """Newton solver of the NIO hex bodies (design chapter 2).

    Args:
        model: A model finalised by :class:`ModelBuilderNIO` (the ``nio:*`` tables of chapter 1).
        optimizer: Registered name of the :class:`NIOOptimizer` subclass that produces the displacement of one
            iteration (the solver creates it), or an existing instance, which the solver binds to itself: a
            Trainer hands every solver after the first the same instance, so the parameters outlive the model
            (decision 47; a solver never changes its model).
        optimizer_options: Keyword arguments of that subclass's constructor (checkpoint, network options, ...);
            only with a name.
        iterations: Iterations per physical step.
    """

    def __init__(
        self, model, *, optimizer: str | NIOOptimizer, optimizer_options: dict | None = None, iterations: int = 8
    ):
        super().__init__(model)
        if int(model.custom_frequency_counts.get("nio:body", 0)) == 0:
            raise ValueError("model has no NIO bodies: build it with ModelBuilderNIO.add_nio_body")
        self.iterations = int(iterations)
        self._in_step = False
        self._init_corner_system(model)
        if isinstance(optimizer, NIOOptimizer):
            if optimizer_options:
                raise ValueError("optimizer_options apply to a named optimizer; a given instance keeps its own")
            self.optimizer = optimizer
        else:
            self.optimizer = NIOOptimizer.create(optimizer, self, **(optimizer_options or {}))
        self.optimizer.bind(self)

    # ------------------------------------------------------------------------------------------- construction
    def _init_corner_system(self, model) -> None:
        """Buffers of chapter 2, section 2.5, torch views of the tables, the objective."""
        device = model.device
        self.corner_count = int(model.custom_frequency_counts.get("nio:corner", 0))
        self.proxy_count = int(model.custom_frequency_counts.get("nio:proxy", 0))
        n = self.corner_count
        self.corner_q_prev = wp.zeros(n, dtype=wp.vec3, device=device)
        self.corner_qd_prev = wp.zeros(n, dtype=wp.vec3, device=device)
        self.inertia = wp.zeros(n, dtype=wp.vec3, device=device)
        self.corner_f = wp.zeros(n, dtype=wp.vec3, device=device)
        self.corner_forces = wp.zeros(n, dtype=wp.vec3, device=device)
        self._refresh_model_views(model)
        self._data: NIOStateData | None = None

    def _refresh_model_views(self, model) -> None:
        """Everything derived from model tables (rebuilt by notify_model_changed)."""
        nio = model.nio
        device = model.device
        inv_mass = nio.corner_inv_mass.numpy()
        self.pinned = wp.array(inv_mass == 0.0, dtype=wp.bool, device=device)
        self.corner_world = wp.array(nio.body_world.numpy()[nio.corner_body.numpy()], dtype=wp.int32, device=device)
        self.objective = Objective(model)
        self._free_torch = ~wp.to_torch(self.pinned)

    # ------------------------------------------------------------------------------------------------ streams
    @contextlib.contextmanager
    def _warp_on_torch_stream(self):
        """Outside ``step`` (a Trainer or a test calling the phases): Warp works on torch's current stream, so torch
        and Warp are ordered without events. Inside ``step`` the streams are already aligned the other way round
        (torch runs on Warp's stream, the one a caller captures), so this is a no-op there."""
        if self._in_step:
            yield
            return
        with aligned_streams(self.device):
            yield

    @contextlib.contextmanager
    def _torch_on_warp_stream(self):
        """``step``: torch runs on Warp's current stream, which is the captured stream under ``wp.ScopedCapture``.
        Outside a capture the handoff with the caller's torch stream is fenced both ways: Warp's stream waits for the
        work the caller queued before ``step`` (a Trainer phase, a state write), and the caller's stream waits for
        ``step`` afterwards. Inside a capture the caller synchronised before recording, as for every Newton solver."""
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
        dt = float(dt)
        with torch.no_grad(), self._torch_on_warp_stream():
            self._in_step = True
            try:
                if state_out is not state_in:
                    self._copy_through(state_in, state_out)
                self._pre_initialization_detection(state_in, dt)
                self._initialize_corners(state_in, state_out, contacts, dt)
                for k in range(self.iterations):
                    self._solve_corner_iteration(state_in, state_out, contacts, dt, clear_history=(k == 0))
                self._finalize_corners(state_out, dt)
            finally:
                self._in_step = False

    def reset(self, state, world_mask=None, flags=None) -> None:
        """Restore the corner positions and velocities of the selected worlds from the model (the chapter 1 seeds),
        as SolverVBD restores particles, then reset the optimizer's own state."""
        super().reset(state, world_mask, flags)
        model = self.model
        flags_value = int(StateFlags.ALL if flags is None else flags)
        world_mask = self._normalize_reset_world_mask(world_mask)  # canonical [world_count + 1], global slot last
        mask = wp.zeros(0, dtype=wp.bool, device=self.device) if world_mask is None else world_mask
        with self._warp_on_torch_stream():
            wp.launch(
                reset_corners_kernel,
                dim=self.corner_count,
                inputs=[
                    model.nio.corner_q,
                    model.nio.corner_qd,
                    self.corner_world,
                    mask,
                    int(bool(flags_value & int(StateFlags.PARTICLE_Q))),
                    int(bool(flags_value & int(StateFlags.PARTICLE_QD))),
                    state.nio.corner_q,
                    state.nio.corner_qd,
                ],
                device=self.device,
            )
        self.optimizer.reset(world_mask)

    def notify_model_changed(self, flags) -> None:
        """Rebuild the views of the model tables and rebind the optimizer: its caches (reference moduli, force
        scale, conditioning, fusion) read the tables too (chapter 2, amended for chapter 5, decision 81)."""
        self._refresh_model_views(self.model)
        self.optimizer.bind(self)

    # ------------------------------------------------------------------------------------------------- phases
    def _copy_through(self, state_in, state_out) -> None:
        """Entities this solver does not integrate pass from state_in to state_out unchanged."""
        for name in ("particle_q", "particle_qd", "body_q", "body_qd"):
            src, dst = getattr(state_in, name, None), getattr(state_out, name, None)
            if src is not None and dst is not None:
                wp.copy(dst, src)

    def update_collision_proxy(self, state) -> None:
        """Proxy particles of ``state`` = trilinear combination of its corners (chapter 1, decision 14)."""
        nio = self.model.nio
        if self.proxy_count == 0:
            return
        with self._warp_on_torch_stream():
            wp.launch(
                update_collision_proxy_kernel,
                dim=self.proxy_count,
                inputs=[
                    state.nio.corner_q,
                    state.nio.corner_qd,
                    nio.hex_corners,
                    nio.proxy_particle,
                    nio.proxy_cell,
                    nio.proxy_weights,
                    state.particle_q,
                    state.particle_qd,
                ],
                device=self.device,
            )

    def _pre_initialization_detection(self, state_in, dt: float) -> bool:
        """Refresh the proxy from the corners; detection itself is chapter 3 (placeholder). Returns False."""
        self.update_collision_proxy(state_in)
        return False

    def _initialize_corners(self, state_in, state_out, contacts, dt: float) -> None:
        nio = self.model.nio
        with self._warp_on_torch_stream():
            self.corner_f.zero_()
            particle_f = getattr(state_in, "particle_f", None)
            if particle_f is not None and self.proxy_count:
                wp.launch(
                    gather_external_force_kernel,
                    dim=self.proxy_count,
                    inputs=[
                        particle_f,
                        nio.hex_corners,
                        nio.proxy_particle,
                        nio.proxy_cell,
                        nio.proxy_weights,
                        self.corner_f,
                    ],
                    device=self.device,
                )
            wp.launch(
                initialize_corners_kernel,
                dim=self.corner_count,
                inputs=[
                    state_in.nio.corner_q,
                    state_in.nio.corner_qd,
                    self.corner_f,
                    nio.corner_mass,
                    self.pinned,
                    self.corner_world,
                    self.model.gravity,
                    float(dt),
                    self.corner_q_prev,
                    self.corner_qd_prev,
                    self.inertia,
                    state_out.nio.corner_q,
                ],
                device=self.device,
            )
            self.objective.set_step(self.corner_q_prev, dt)
        self._corner_q_view = wp.to_torch(state_out.nio.corner_q)
        self._corner_forces_view = wp.to_torch(self.corner_forces)
        self._data = NIOStateData(
            dt=float(dt),
            corner_q_prev=wp.to_torch(self.corner_q_prev),
            corner_qd_prev=wp.to_torch(self.corner_qd_prev),
            inertia=wp.to_torch(self.inertia),
            corner_q=self._corner_q_view,
            corner_forces=self._corner_forces_view,
            contacts=contacts,
        )
        self.optimizer.initialize(self._data)

    def _evaluate_forces(self, positions) -> torch.Tensor:
        """``corner_forces`` = -grad of the physical objective at ``positions`` (torch [N, 3] or Warp [N])."""
        with self._warp_on_torch_stream():
            self.objective.forces(positions, self.inertia, self.corner_forces)
        return wp.to_torch(self.corner_forces)

    def _evaluate_energy(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(cell_energy [C], corner_energy [N]) of the physical objective at ``positions``, differentiable in them;
        on demand only (a Trainer's loss, diagnostics), never called by ``step``."""
        with self._warp_on_torch_stream():
            return self.objective.energy(positions, wp.to_torch(self.inertia))

    def _solve_corner_iteration(self, state_in, state_out, contacts, dt: float, clear_history: bool) -> torch.Tensor:
        """One iteration: forces at the iterate, the optimizer's displacement, the validity guard per corner row,
        the displacement applied in place; returns the applied displacement (with its graph under autograd)."""
        data = self._data
        if data is None:
            raise RuntimeError("_initialize_corners must run before _solve_corner_iteration")
        self._evaluate_forces(self._corner_q_view)
        if torch.is_grad_enabled():
            # a graph may save the optimizer's inputs for backward: hand it snapshots of this iteration's start, so
            # the in-place update of the iterate below (and the next force pass) cannot change them
            data.corner_q = self._corner_q_view.clone()
            data.corner_forces = self._corner_forces_view.clone()
        else:
            data.corner_q = self._corner_q_view
            data.corner_forces = self._corner_forces_view
        d = self.optimizer.iterate(data, clear_history)
        finite = torch.isfinite(d).all(dim=1) & self._free_torch
        d = torch.where(finite[:, None], d, torch.zeros_like(d))
        with self._warp_on_torch_stream():
            self._corner_q_view.add_(d.detach())
        self.optimizer.commit(d.detach())
        return d

    def _finalize_corners(self, state_out, dt: float) -> None:
        with self._warp_on_torch_stream():
            wp.launch(
                finalize_corners_kernel,
                dim=self.corner_count,
                inputs=[
                    self.corner_q_prev,
                    self.corner_qd_prev,
                    self.pinned,
                    1.0 / float(dt),
                    state_out.nio.corner_q,
                    state_out.nio.corner_qd,
                ],
                device=self.device,
            )
