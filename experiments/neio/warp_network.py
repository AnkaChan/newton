# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""FP32 inference with Warp. The checkpoint module supplies immutable parameters at bind."""

import functools

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func
def _silu(x: float):
    return x / (1.0 + wp.exp(-x))


@wp.func
def _gelu(x: float):
    return x * (0.5 * (1.0 + wp.erf(x * 0.7071067811865475)))


@functools.cache
def _linear_kernel(inputs, activation, residual, small, tile_m=16, tile_n=32, tile_k=384):
    # With a few bodies or one pooled group, parallelize each dot product over a warp.
    # With a mesh, reuse weight and activation tiles across rows and columns.
    @wp.kernel(module="unique", enable_backward=False)
    def linear(
        x: wp.array2d[float],
        weights: wp.array2d[float],
        bias: wp.array[float],
        skip: wp.array2d[float],
        out: wp.array2d[float],
    ):
        i, j, lane = wp.tid()
        if wp.static(small):
            a = wp.tile_load(x[i], shape=wp.static(inputs))
            b = wp.tile_load(weights[j], shape=wp.static(inputs))
            value = wp.tile_sum(wp.tile_map(wp.mul, a, b))[0] + bias[j]
            if wp.static(residual):
                value += skip[i, j]
            if wp.static(activation == "silu"):
                value = _silu(value)
            elif wp.static(activation == "gelu"):
                value = _gelu(value)
            elif wp.static(activation == "tanh"):
                value = wp.tanh(value)
            if lane == 0:
                out[i, j] = value
        else:
            acc = wp.tile_zeros(shape=(tile_m, tile_n), dtype=float)
            # Runtime chunking reuses shared memory instead of unrolling wide MLPs.
            for k in range((x.shape[1] + tile_k - 1) // tile_k):
                a = wp.tile_load(x, shape=(tile_m, wp.static(min(inputs, tile_k))), offset=(i * tile_m, k * tile_k))
                b = wp.tile_load(
                    weights, shape=(tile_n, wp.static(min(inputs, tile_k))), offset=(j * tile_n, k * tile_k)
                )
                wp.tile_matmul(a, wp.tile_transpose(b), acc)
            bias_tile = wp.tile_load(bias, shape=tile_n, offset=j * tile_n)
            values = acc + wp.tile_broadcast(wp.tile_reshape(bias_tile, shape=(1, tile_n)), shape=(tile_m, tile_n))
            if wp.static(residual):
                values += wp.tile_load(skip, shape=(tile_m, tile_n), offset=(i * tile_m, j * tile_n))
            if wp.static(activation == "silu"):
                values = wp.tile_map(_silu, values)
            elif wp.static(activation == "gelu"):
                values = wp.tile_map(_gelu, values)
            elif wp.static(activation == "tanh"):
                values = wp.tile_map(wp.tanh, values)
            wp.tile_store(out, values, offset=(i * tile_m, j * tile_n))

    return linear


@functools.cache
def _norm_kernel(width):
    @wp.kernel(module="unique", enable_backward=False)
    def norm(x: wp.array2d[float], weight: wp.array[float], bias: wp.array[float], out: wp.array2d[float]):
        i, _lane = wp.tid()
        values = wp.tile_load(x[i], shape=wp.static(width))
        centered = wp.tile_map(wp.sub, values, wp.tile_sum(values)[0] / float(wp.static(width)))
        var = wp.tile_sum(wp.tile_map(wp.mul, centered, centered))[0] / float(wp.static(width))
        scaled = centered * (1.0 / wp.sqrt(var + 1.0e-5))
        affine = wp.tile_map(wp.mul, scaled, wp.tile_load(weight, shape=wp.static(width)))
        wp.tile_store(out[i], affine + wp.tile_load(bias, shape=wp.static(width)))

    return norm


@wp.kernel
def _mean(
    x: wp.array2d[float],
    offsets: wp.array[int],
    nodes: wp.array[int],
    inv_count: wp.array2d[float],
    out: wp.array2d[float],
):
    i, j = wp.tid()
    value = float(0.0)
    for edge in range(offsets[i], offsets[i + 1]):
        value += x[nodes[edge], j]
    out[i, j] = value * inv_count[i, 0]


@wp.kernel
def _pool(
    x: wp.array2d[float],
    offsets: wp.array[int],
    nodes: wp.array[int],
    inv_count: wp.array2d[float],
    out: wp.array2d[float],
):
    i, j, lane = wp.tid()
    value = float(0.0)
    for edge in range(offsets[i] + lane, offsets[i + 1], 32):
        value += x[nodes[edge], j]
    total = wp.tile_sum(wp.tile(value))[0]
    if lane == 0:
        out[i, j] = total * inv_count[i, 0]


@wp.kernel
def _controller(head: wp.array2d[float], old: wp.array2d[float], split: bool, new: wp.array2d[float]):
    i, j = wp.tid()
    k = j
    if split:
        k = j // 3
    new[i, j] = old[i, j] + (2.0 * wp.tanh(head[i, k] * 0.5) - 1.0)


class WarpNetwork:
    """Bind checkpoint parameters and reusable launches to one fixed topology."""

    def __init__(self, model, graph, features, old_scale, new_scale):
        import torch

        self.commands = []
        self.arrays = []  # keep zero-copy views, parameters and temporary storage alive for recorded launches
        device = features.device

        def empty(rows, width):
            value = wp.empty((rows, width), dtype=float, device=device)
            self.arrays.append(value)
            return value

        def view(tensor):
            value = wp.from_torch(tensor.contiguous())
            self.arrays.append(value)
            return value

        def launch(kernel, dim, args, block=None):
            if block is None:
                cmd = wp.launch(kernel, dim=dim, inputs=args, device=device, record_cmd=True)
            else:
                cmd = wp.launch_tiled(kernel, dim=dim, inputs=args, device=device, block_dim=block, record_cmd=True)
            self.commands.append(cmd)

        def linear(x, layer, activation="", skip=None):
            small = x.shape[0] <= 16
            out = empty(x.shape[0], layer.out_features)
            tile_m, tile_n, tile_k = 16, 32, 384
            # Measured FP32 layouts for the 96-wide particle network. Keep the
            # established layout for small meshes and other checkpoint widths.
            if x.shape[0] >= 256:
                if layer.in_features == 96 and layer.out_features >= 96:
                    tile_m, tile_n, tile_k = 32, 64 if layer.out_features >= 384 else 32, 96
                elif layer.in_features == 384 and layer.out_features == 96:
                    tile_m, tile_n, tile_k = 32, 32, 192
            dim = out.shape if small else ((out.shape[0] + tile_m - 1) // tile_m, (out.shape[1] + tile_n - 1) // tile_n)
            launch(
                _linear_kernel(layer.in_features, activation, skip is not None, small, tile_m, tile_n, tile_k),
                dim,
                [x, view(layer.weight), view(layer.bias), x if skip is None else skip, out],
                32 if small else 128,
            )
            return out

        def norm(x, layer):
            out = empty(*x.shape)
            launch(_norm_kernel(x.shape[1]), x.shape[0], [x, view(layer.weight), view(layer.bias), out], 64)
            return out

        hidden = linear(linear(features, model.input_encoder[0], "silu"), model.input_encoder[2])
        for block in model.blocks:
            normalized = norm(hidden, block.norm1)
            averaged = empty(*hidden.shape)
            launch(
                _mean,
                averaged.shape,
                [normalized, view(graph.row_ptr.int()), view(graph.source.int()), view(graph.inv_degree), averaged],
            )
            hidden = linear(averaged, block.projection, skip=hidden)
            wide = linear(norm(hidden, block.norm2), block.mlp[0], "gelu")
            hidden = linear(wide, block.mlp[2], skip=hidden)
        hidden = norm(hidden, model.output_norm)
        self.direction = linear(linear(hidden, model.direction_head[0], "silu"), model.direction_head[2], "tanh")
        pooled = empty(graph.group_count, model.width)
        permutation = torch.argsort(graph.group, stable=True)
        counts = torch.bincount(graph.group, minlength=graph.group_count)
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        self.group_offsets = view(offsets.int())
        self.group_nodes = view(permutation.int())
        launch(
            _pool,
            pooled.shape,
            [hidden, self.group_offsets, self.group_nodes, view(graph.inv_group_size), pooled],
            32,
        )
        head = linear(linear(pooled, model.scale_head[0], "silu"), model.scale_head[2])
        launch(_controller, old_scale.shape, [head, old_scale, model.scale_split, new_scale])

    def forward(self):
        for command in self.commands:
            command.launch()
