# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels for the two optimizers' features, updates and history."""

import warp as wp

wp.set_module_options({"enable_backward": False})

_TINY = wp.constant(1.1754943508222875e-38)


class _LaunchCache:
    """Retain fixed-shape launches and rebind changed input/output storage."""

    def __init__(self, device):
        self.device = device
        self.commands = {}

    def launch(self, kernel, *, dim, inputs, outputs=(), device=None, block_dim=None):
        bounds = (dim,) if isinstance(dim, int) else tuple(dim)
        if 0 in bounds:
            return
        args = (*inputs, *outputs)
        signature = []
        for arg in args:
            if isinstance(arg, wp.array):
                signature.append((arg.ptr, arg.shape, arg.strides, arg.dtype))
            elif arg is None or isinstance(arg, (bool, int, float)):
                signature.append((type(arg), arg))
            else:
                # Struct/vector contents can change in place, including contact
                # buffers. Repack them even when their Python identity is unchanged.
                signature.append(object())
        key = (kernel, block_dim)
        cached = self.commands.get(key)
        if cached is None:
            options = {} if block_dim is None else {"block_dim": block_dim}
            command = wp.launch(kernel, dim=dim, inputs=list(args), device=self.device, record_cmd=True, **options)
        else:
            command, previous, previous_bounds = cached
            if bounds != previous_bounds:
                command.set_dim(bounds)
            for index, (old, new) in enumerate(zip(previous, signature, strict=True)):
                if old != new:
                    command.set_param_at_index(index, args[index])
        # Launch retains its array arguments; rebinding also updates those owners.
        self.commands[key] = (command, signature, bounds)
        command.launch()


@wp.func
def _rotate(q: wp.quat, v: wp.vec3, inverse: bool):
    u = wp.vec3(q[0], q[1], q[2])
    t = 2.0 * wp.cross(u, v)
    w = q[3]
    if inverse:
        w = -w
    return v + w * t + wp.cross(u, t)


@wp.func
def _get(a: wp.array2d[float], row: int, offset: int):
    return wp.vec3(a[row, offset], a[row, offset + 1], a[row, offset + 2])


@wp.func
def _put(a: wp.array2d[float], row: int, offset: int, v: wp.vec3):
    for j in range(3):
        a[row, offset + j] = v[j]


@wp.kernel
def _rigid_gradient(
    pose: wp.array[wp.transform],
    forces: wp.array[wp.vec3],
    torques: wp.array[wp.vec3],
    lever: wp.array2d[float],
    free: wp.array[bool],
    group: wp.array[int],
    rotation: wp.array[wp.quat],
    gradient: wp.array2d[float],
    peak: wp.array[float],
):
    i = wp.tid()
    q = wp.transform_get_rotation(pose[i])
    rotation[i] = q
    force = wp.vec3(0.0)
    torque = wp.vec3(0.0)
    if free[i]:
        force = -_rotate(q, forces[i], True)
        torque = -_rotate(q, torques[i], True) / lever[i, 0]
    _put(gradient, i, 0, force)
    _put(gradient, i, 3, torque)
    wp.atomic_max(peak, group[i], wp.max(wp.max(wp.abs(force)), wp.max(wp.abs(torque))))


@wp.kernel
def _particle_gradient(
    forces: wp.array[wp.vec3],
    free: wp.array[bool],
    group: wp.array[int],
    gradient: wp.array2d[float],
    peak: wp.array[float],
):
    i = wp.tid()
    v = wp.vec3(0.0)
    if free[i]:
        v = -forces[i]
    _put(gradient, i, 0, v)
    wp.atomic_max(peak, group[i], wp.max(wp.abs(v)))


@wp.kernel
def _sum_squares(gradient: wp.array2d[float], group: wp.array[int], peak: wp.array[float], sums: wp.array[float]):
    i = wp.tid()
    g = group[i]
    p = peak[g]
    if p == 0.0:
        p = 1.0
    value = float(0.0)
    for j in range(gradient.shape[1]):
        x = gradient[i, j] / p
        value += x * x
    wp.atomic_add(sums, g, value)


@wp.kernel
def _finish_rms(width: int, count: wp.array[float], peak: wp.array[float], sums: wp.array[float]):
    g = wp.tid()
    ms = sums[g] / wp.max(1.0, count[g] * float(width))
    if wp.isfinite(ms):
        sums[g] = wp.max(_TINY, peak[g] * wp.sqrt(wp.max(ms, _TINY)))
    else:
        sums[g] = ms


@wp.func
def _clip(x: float):
    return 10.0 * wp.tanh(x / 10.0)


@wp.kernel
def _rigid_features(
    gradient: wp.array2d[float],
    last_gradient: wp.array2d[float],
    last_update: wp.array2d[float],
    older: wp.array2d[float],
    group: wp.array[int],
    rms: wp.array[float],
    log_scale: wp.array2d[float],
    features: wp.array2d[float],
):
    i, axis = wp.tid()
    g = group[i]
    scale = wp.exp(log_scale[g, axis])
    features[i, axis] = _clip(gradient[i, axis] / rms[g])
    features[i, 6 + axis] = _clip(last_gradient[i, axis] / rms[g])
    features[i, 12 + axis] = _clip(last_update[i, axis] / scale)
    for j in range((features.shape[1] - 18) // 12):
        features[i, 18 + j * 12 + axis] = _clip(older[i, j * 12 + axis] / rms[g])
        features[i, 24 + j * 12 + axis] = _clip(older[i, j * 12 + 6 + axis] / scale)


@wp.kernel
def _rigid_features_small(
    pose: wp.array[wp.transform],
    forces: wp.array[wp.vec3],
    torques: wp.array[wp.vec3],
    lever: wp.array2d[float],
    free: wp.array[bool],
    count: wp.array[float],
    offsets: wp.array[int],
    nodes: wp.array[int],
    rotation: wp.array[wp.quat],
    gradient: wp.array2d[float],
    last_gradient: wp.array2d[float],
    last_update: wp.array2d[float],
    older: wp.array2d[float],
    log_scale: wp.array2d[float],
    features: wp.array2d[float],
):
    # One thread per coordinate keeps feature reads/writes coalesced. The
    # small-body path guarantees that every group fits in one block.
    group, lane = wp.tid()
    edge = offsets[group] + lane // 6
    axis = lane % 6
    valid = edge < offsets[group + 1]
    node = int(0)
    q = wp.quat_identity()
    value = float(0.0)
    if valid:
        node = nodes[edge]
        q = wp.transform_get_rotation(pose[node])
        if free[node]:
            if axis < 3:
                value = -_rotate(q, forces[node], True)[axis]
            else:
                value = -_rotate(q, torques[node], True)[axis - 3] / lever[node, 0]
    peak = wp.tile_max(wp.tile(wp.abs(value)))[0]
    divisor = peak
    if divisor == 0.0:
        divisor = 1.0
    scaled = value / divisor
    ms = wp.tile_sum(wp.tile(scaled * scaled))[0] / wp.max(1.0, 6.0 * count[group])
    rms = ms
    if wp.isfinite(ms):
        rms = wp.max(_TINY, peak * wp.sqrt(wp.max(ms, _TINY)))
    if valid:
        if axis == 0:
            rotation[node] = q
        gradient[node, axis] = value
        scale = wp.exp(log_scale[group, axis])
        features[node, axis] = _clip(value / rms)
        features[node, 6 + axis] = _clip(last_gradient[node, axis] / rms)
        features[node, 12 + axis] = _clip(last_update[node, axis] / scale)
        for j in range((features.shape[1] - 18) // 12):
            features[node, 18 + j * 12 + axis] = _clip(older[node, j * 12 + axis] / rms)
            features[node, 24 + j * 12 + axis] = _clip(older[node, j * 12 + 6 + axis] / scale)


@wp.kernel
def _particle_features(
    gradient: wp.array2d[float],
    last_gradient: wp.array2d[float],
    last_update: wp.array2d[float],
    frames: wp.array[wp.mat33],
    group: wp.array[int],
    rms: wp.array[float],
    log_scale: wp.array2d[float],
    features: wp.array2d[float],
):
    i = wp.tid()
    g = group[i]
    frame = wp.transpose(frames[i])
    a = frame * (_get(gradient, i, 0) / rms[g])
    b = frame * (_get(last_gradient, i, 0) / rms[g])
    c = (frame * _get(last_update, i, 0)) / wp.exp(log_scale[g, 0])
    for j in range(3):
        features[i, j] = _clip(a[j])
        features[i, 3 + j] = _clip(b[j])
        features[i, 6 + j] = _clip(c[j])


@wp.kernel
def _rigid_update(
    direction: wp.array2d[float],
    scale: wp.array2d[float],
    group: wp.array[int],
    free: wp.array[bool],
    rotation: wp.array[wp.quat],
    lever: wp.array2d[float],
    step: wp.array2d[float],
    proposal: wp.array2d[float],
):
    i = wp.tid()
    for k in range(2):
        v = wp.vec3(0.0)
        if free[i]:
            for j in range(3):
                axis = 3 * k + j
                v[j] = wp.exp(scale[group[i], axis]) * direction[i, axis]
        _put(step, i, 3 * k, v)
        if k == 1:
            v /= lever[i, 0]
        _put(proposal, i, 3 * k, _rotate(rotation[i], v, False))


@wp.kernel
def _particle_update(
    direction: wp.array2d[float],
    scale: wp.array2d[float],
    group: wp.array[int],
    free: wp.array[bool],
    frames: wp.array[wp.mat33],
    proposal: wp.array2d[float],
):
    i = wp.tid()
    v = wp.vec3(0.0)
    if free[i]:
        v = frames[i] * (wp.exp(scale[group[i], 0]) * _get(direction, i, 0))
    _put(proposal, i, 0, v)


@wp.kernel
def _prepare_commit(
    gradient: wp.array2d[float],
    proposed: wp.array2d[float],
    applied: wp.array2d[float],
    group: wp.array[int],
    free: wp.array[bool],
    rotation: wp.array[wp.quat],
    lever: wp.array2d[float],
    step: wp.array2d[float],
    update: wp.array2d[float],
    bad: wp.array[int],
):
    i = wp.tid()
    changed = bool(False)
    for j in range(applied.shape[1]):
        if applied[i, j] != proposed[i, j]:
            changed = True
    for k in range(applied.shape[1] // 3):
        v = _get(applied, i, 3 * k)
        if applied.shape[1] == 6:
            if changed:
                v = _rotate(rotation[i], v, True)
                if k == 1:
                    v *= lever[i, 0]
            else:
                v = _get(step, i, 3 * k)
        elif not free[i]:
            v = wp.vec3(0.0)
        _put(update, i, 3 * k, v)
        if not wp.isfinite(v) or not wp.isfinite(_get(gradient, i, 3 * k)) or not wp.isfinite(_get(proposed, i, 3 * k)):
            wp.atomic_max(bad, group[i], 1)


@wp.kernel
def _commit_scale(new: wp.array2d[float], initial: wp.array2d[float], scale: wp.array2d[float], bad: wp.array[int]):
    g = wp.tid()
    reset = bad[g] != 0
    for j in range(new.shape[1]):
        if not wp.isfinite(new[g, j]):
            reset = True
    for j in range(new.shape[1]):
        if reset:
            scale[g, j] = initial[g, j]
        else:
            scale[g, j] = new[g, j]
    bad[g] = int(reset)


@wp.kernel
def _commit_vectors(
    group: wp.array[int],
    bad: wp.array[int],
    gradient: wp.array2d[float],
    update: wp.array2d[float],
    last_gradient: wp.array2d[float],
    last_update: wp.array2d[float],
    older: wp.array2d[float],
    windows: int,
):
    i, j = wp.tid()
    width = gradient.shape[1]
    reset = bad[group[i]] != 0
    for h in range(windows - 1, 0, -1):
        for k in range(2):
            v = float(0.0)
            if not reset:
                if h > 1:
                    v = older[i, (2 * h - 4 + k) * width + j]
                elif k == 0:
                    v = last_gradient[i, j]
                else:
                    v = last_update[i, j]
            older[i, (2 * h - 2 + k) * width + j] = v
    if reset:
        last_gradient[i, j] = 0.0
        last_update[i, j] = 0.0
    else:
        last_gradient[i, j] = gradient[i, j]
        last_update[i, j] = update[i, j]


@wp.kernel
def _filter_update(proposed: wp.array2d[float], free: wp.array[bool], out: wp.array2d[float]):
    i = wp.tid()
    keep = free[i]
    for j in range(proposed.shape[1]):
        keep = keep and wp.isfinite(proposed[i, j])
    for j in range(proposed.shape[1]):
        value = float(0.0)
        if keep:
            value = proposed[i, j]
        out[i, j] = value


@wp.kernel
def _add_displacement(update: wp.array2d[float], displacement: wp.array[wp.vec3]):
    i = wp.tid()
    displacement[i] += _get(update, i, 0)


@wp.kernel
def _applied_displacement(before: wp.array[wp.vec3], after: wp.array[wp.vec3], out: wp.array2d[float]):
    i = wp.tid()
    _put(out, i, 0, after[i] - before[i])


@wp.kernel
def _select_truncated(
    proposed: wp.array2d[float], applied: wp.array2d[float], fraction: wp.array[float], out: wp.array2d[float]
):
    i, j = wp.tid()
    value = proposed[i, j]
    if fraction[i] < 1.0:
        value = applied[i, j]
    out[i, j] = value


class WarpIteration:
    """Fixed-shape scratch and graph operations owned by one learned optimizer."""

    def __init__(self, opt):
        from .warp_network import WarpNetwork

        self.opt = opt
        self.device = opt.solver.device
        self._commands = _LaunchCache(self.device)
        self.nodes, self.width = opt.last_gradient.shape
        self._feature_block = min(256, max(32, 1 << (6 * self.nodes - 1).bit_length()))
        groups = opt.graph.group_count
        self.group = wp.from_torch(opt.graph.group.int())
        self.free = wp.from_torch(opt.graph.free)
        self.free_count = wp.from_torch(opt.graph.free_count)
        self.peak = wp.empty(groups, dtype=float, device=self.device)
        self.rms = wp.empty_like(self.peak)
        self.bad = wp.empty(groups, dtype=int, device=self.device)
        self.rotation = wp.empty(self.nodes, dtype=wp.quat, device=self.device) if self.width == 6 else None
        self.lever = wp.from_torch(opt.lever) if self.width == 6 else None
        self.gradient = wp.from_torch(opt._gradient)
        self.step = wp.empty_like(self.gradient) if self.width == 6 else None
        self.proposal = wp.empty_like(self.gradient)
        self.applied = wp.empty_like(self.gradient)
        self.filtered = wp.empty_like(self.gradient)
        self.actual = wp.empty_like(self.gradient)
        self.proposal_tensor = wp.to_torch(self.proposal)
        self.filtered_tensor = wp.to_torch(self.filtered)
        self.actual_tensor = wp.to_torch(self.actual)
        self.last_gradient = wp.from_torch(opt.last_gradient)
        self.last_update = wp.from_torch(opt.last_update)
        self.older = wp.from_torch(opt.older) if opt.older is not None else None
        self.scale = wp.from_torch(opt.log_scale)
        self.initial = wp.from_torch(opt.initial_log_scale)
        self.new_scale = wp.from_torch(opt._new_log_scale)
        self.features = wp.empty((self.nodes, opt.network.input_size), dtype=float, device=self.device)
        self.network = WarpNetwork(opt.network, opt.graph, self.features, self.scale, self.new_scale)

    def launch(self, kernel, dim, *args):
        self._commands.launch(kernel, dim=dim, inputs=args)

    def iterate(self, data):
        opt = self.opt
        if self.width == 6 and self.nodes <= 32:
            self._commands.launch(
                _rigid_features_small,
                dim=(self.scale.shape[0], self._feature_block),
                block_dim=self._feature_block,
                inputs=[
                    wp.from_torch(data.body_q, dtype=wp.transform),
                    wp.from_torch(data.body_forces, dtype=wp.vec3),
                    wp.from_torch(data.body_torques, dtype=wp.vec3),
                    self.lever,
                    self.free,
                    self.free_count,
                    self.network.group_offsets,
                    self.network.group_nodes,
                    self.rotation,
                    self.gradient,
                    self.last_gradient,
                    self.last_update,
                    self.older,
                    self.scale,
                    self.features,
                ],
            )
        else:
            self.peak.zero_()
            self.rms.zero_()
            if self.width == 6:
                self.launch(
                    _rigid_gradient,
                    self.nodes,
                    wp.from_torch(data.body_q, dtype=wp.transform),
                    wp.from_torch(data.body_forces, dtype=wp.vec3),
                    wp.from_torch(data.body_torques, dtype=wp.vec3),
                    self.lever,
                    self.free,
                    self.group,
                    self.rotation,
                    self.gradient,
                    self.peak,
                )
            else:
                opt.fit_frames(opt._wp_particle_q)
                self.launch(
                    _particle_gradient,
                    self.nodes,
                    wp.from_torch(data.particle_forces, dtype=wp.vec3),
                    self.free,
                    self.group,
                    self.gradient,
                    self.peak,
                )
            self.launch(_sum_squares, self.nodes, self.gradient, self.group, self.peak, self.rms)
            self.launch(_finish_rms, self.rms.shape[0], self.width, self.free_count, self.peak, self.rms)
            shared = (self.gradient, self.last_gradient, self.last_update)
            if self.width == 6:
                self.launch(
                    _rigid_features,
                    (self.nodes, 6),
                    *shared,
                    self.older,
                    self.group,
                    self.rms,
                    self.scale,
                    self.features,
                )
            else:
                self.launch(
                    _particle_features,
                    self.nodes,
                    *shared,
                    opt._wp_frames,
                    self.group,
                    self.rms,
                    self.scale,
                    self.features,
                )
        self.network.forward()
        if self.width == 6:
            self.launch(
                _rigid_update,
                self.nodes,
                self.network.direction,
                self.new_scale,
                self.group,
                self.free,
                self.rotation,
                self.lever,
                self.step,
                self.proposal,
            )
        else:
            self.launch(
                _particle_update,
                self.nodes,
                self.network.direction,
                self.new_scale,
                self.group,
                self.free,
                opt._wp_frames,
                self.proposal,
            )
        return self.proposal_tensor

    def commit(self, applied):
        self.bad.zero_()
        self.launch(
            _prepare_commit,
            self.nodes,
            self.gradient,
            self.proposal,
            wp.from_torch(applied),
            self.group,
            self.free,
            self.rotation,
            self.lever,
            self.step,
            self.applied,
            self.bad,
        )
        self.launch(_commit_scale, self.scale.shape[0], self.new_scale, self.initial, self.scale, self.bad)
        self.launch(
            _commit_vectors,
            (self.nodes, self.width),
            self.group,
            self.bad,
            self.gradient,
            self.applied,
            self.last_gradient,
            self.last_update,
            self.older,
            self.opt.network.history_window,
        )

    def filter_update(self):
        self.launch(_filter_update, self.nodes, self.proposal, self.free, self.filtered)
        return self.filtered_tensor

    def add_displacement(self, displacement):
        self.launch(_add_displacement, self.nodes, self.filtered, displacement)

    def applied_displacement(self, before, after):
        self.launch(_applied_displacement, self.nodes, before, after, self.actual)
        return self.actual_tensor

    def select_truncated(self, applied, fraction):
        self.launch(_select_truncated, (self.nodes, self.width), self.filtered, applied, fraction, self.actual)
        return self.actual_tensor

    def clear_history(self, keep_scale):
        self.last_gradient.zero_()
        self.last_update.zero_()
        if self.older is not None:
            self.older.zero_()
        if not keep_scale:
            wp.copy(self.scale, self.initial)
