# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Record input and output tensors of the two source networks for the NeIO parity tests.

Run once per source, with the python of that source checkout (its package must be importable)::

    <deformable checkout>/.venv/bin/python make_parity_reference.py deformable <weights.pt> <out.pt>
    <rigid checkout>/.venv/bin/python make_parity_reference.py rigid <weights.pt> <out.pt>

The file holds everything ``experiments/neio`` needs to repeat one packed forward pass: the raw gradient, the
history, the graph, the groups, the frames (deformable) and the outputs of the source code. Consecutive
iterations are recorded so that the history path (last gradient, last update, log scale) is covered: three, or two
more than the history window of a rigid network that reads more than the last iteration.
"""

from __future__ import annotations

import sys

import torch


def grid_mesh(nx: int, ny: int, spacing: float, generator: torch.Generator):
    """A triangulated grid: rest positions [V, 3], faces [F, 3], undirected edges [E, 2]."""
    xs, ys = torch.meshgrid(torch.arange(nx), torch.arange(ny), indexing="ij")
    rest = torch.stack((xs.flatten() * spacing, ys.flatten() * spacing, torch.zeros(nx * ny)), -1).float()
    rest[:, 2] += 0.02 * torch.randn(nx * ny, generator=generator)
    idx = (xs * ny + ys)[:-1, :-1].flatten()
    faces = torch.cat((torch.stack((idx, idx + ny, idx + 1), -1), torch.stack((idx + 1, idx + ny, idx + ny + 1), -1)))
    pairs = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = torch.unique(torch.sort(pairs, dim=1).values, dim=0)
    return rest, faces, edges


def random_rotation(generator: torch.Generator) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=generator))
    q = q * torch.sign(torch.diagonal(r))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.float()


def deformable(weights: str, out: str) -> None:
    from leco._src.nn.features import MeshGraph, packed_node_features
    from leco._src.nn.local_frame import local_frames, with_rest_frames
    from leco._src.nn.network import LearnedOptimizer
    from leco._src.sim.state import History

    device = torch.device("cuda")
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    network = LearnedOptimizer(**ckpt["config"]["network"])
    network.load_state_dict(ckpt["network"])
    network.to(device).eval()
    g = torch.Generator().manual_seed(11)

    rests, faces_all, edge_all, sizes, offset = [], [], [], [], 0
    for nx, ny in ((9, 7), (5, 12)):
        rest, faces, edges = grid_mesh(nx, ny, 0.02, g)
        rests.append(rest)
        faces_all.append(faces + offset)
        edge_all.append(edges + offset)
        sizes.append(len(rest))
        offset += len(rest)
    rest = torch.cat(rests).to(device)
    faces = torch.cat(faces_all).to(device)
    edges = torch.cat(edge_all).to(device)
    count = len(rest)
    loops = torch.arange(count, device=device).expand(2, -1)
    graph = MeshGraph.build(torch.cat((edges.T, edges.T.flip(0), loops), dim=1), count, rest=rest)
    up_axis = 2
    graph = with_rest_frames(graph, rest, faces, up_axis)
    lengths = torch.tensor(sizes, device=device)
    node_ids = torch.repeat_interleave(torch.arange(len(sizes), device=device), lengths)

    # current positions: each mesh rotated on its own, plus a small deformation
    positions = torch.cat(
        [(r @ random_rotation(g).T + 0.1 * torch.randn(3, generator=g)) for r in rests]
    ) + 0.003 * torch.randn(count, 3, generator=g)
    positions = positions.to(device)
    pinned = torch.zeros(count, dtype=torch.bool, device=device)
    pinned[torch.tensor([0, 3, sizes[0] + 2], device=device)] = True

    history = History(
        torch.zeros(count, 3, device=device),
        torch.zeros(count, 3, device=device),
        torch.full((len(sizes), 1, 3), float(torch.log(torch.tensor(network.initial_scale))), device=device),
    )
    record = dict(
        kind="deformable",
        rest=rest,
        faces=faces,
        mesh_edges=edges,
        graph_edges=graph.edges,
        row_ptr=graph.row_ptr,
        rest_edge=graph.rest_edge,
        rest_frame=graph.rest_frame,
        up_axis=up_axis,
        lengths=lengths,
        node_ids=node_ids,
        pinned=pinned,
        initial_scale=network.initial_scale,
        iterations=[],
    )
    with torch.no_grad():
        for k in range(3):
            scale = (10.0 ** (k - 1)) * (1.0 + 4.0 * (node_ids == 1).float())[:, None]
            gradient = scale * torch.randn(count, 3, generator=g).to(device)
            gradient[5] *= 300.0  # an outlier row: the soft clip must act
            frames = local_frames(positions, graph)
            features, raw_gradient = packed_node_features(
                gradient=gradient,
                history=history,
                pinned=pinned,
                lengths=lengths,
                node_ids=node_ids,
                per_node_scale=False,
                use_current_gradient=network.use_current_gradient,
                use_history_gradient=network.use_history_gradient,
                use_history_update=network.use_history_update,
                use_gradient_magnitude=network.use_gradient_magnitude,
                use_pin_feature=network.use_pin_feature,
                gradient_normalization=network.gradient_normalization,
                history_update_normalization=network.feature_update_normalization,
                clip=network.equivariance == "none",
            )
            update, log_scale = network.forward_packed(
                features, graph, history.log_scale, lengths, node_ids, None, frames
            )
            applied = update.masked_fill(pinned[:, None], 0.0)
            record["iterations"].append(
                dict(
                    positions=positions.clone(),
                    gradient=gradient,
                    last_gradient=history.last_gradient.clone(),
                    last_update=history.last_update.clone(),
                    log_scale=history.log_scale.clone(),
                    frames=frames,
                    update=update,
                    new_log_scale=log_scale,
                )
            )
            history = History(raw_gradient, applied, log_scale)
            positions = positions + applied
    torch.save({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in _cpu(record).items()}, out)
    print("deformable reference:", out, "nodes", count, "edges", graph.edges.shape[1])


def rigid(weights: str, out: str) -> None:
    from types import SimpleNamespace

    from leco._src.nn.features import MeshGraph, packed_node_features
    from leco._src.nn.network import LearnedOptimizer
    from leco._src.rigid.solver import RigidSim
    from leco._src.sim.state import History

    device = torch.device("cuda")
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    network = LearnedOptimizer(**ckpt["config"])
    network.load_state_dict(ckpt["network"])
    network.to(device).eval()
    g = torch.Generator().manual_seed(23)

    # three groups: a chain of 6, a single free body, a branched group of 5
    sizes = [6, 1, 5]
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (7, 8), (7, 9), (9, 10), (9, 11)]
    count = sum(sizes)
    pairs_t = torch.tensor(pairs, device=device).T
    loops = torch.arange(count, device=device).expand(2, -1)
    graph = MeshGraph.build(torch.cat((pairs_t, pairs_t.flip(0), loops), dim=1), count)
    lengths = torch.tensor(sizes, device=device)
    node_ids = torch.repeat_interleave(torch.arange(len(sizes), device=device), lengths)
    kinematic = torch.zeros(count, dtype=torch.bool, device=device)
    kinematic[0] = True

    # Mass and inertia of bodies of very different sizes: the lever of each body and the body size of each group
    # come from them (a network with rotation_unit "arc" or initial_scale_unit "body"). Body 4 is much smaller than
    # the others of its group; body 8 is a thin rod with one principal moment of zero.
    extent = 0.02 + 0.5 * torch.rand(count, 3, generator=g)
    extent[4] *= 1.0e-3
    extent[8, 1:] = 0.0
    mass = 0.1 + 5.0 * torch.rand(count, generator=g)
    square = extent.square()
    moments = (
        mass[:, None]
        / 12.0
        * torch.stack((square[:, 1] + square[:, 2], square[:, 0] + square[:, 2], square[:, 0] + square[:, 1]), -1)
    )
    frames = torch.stack([random_rotation(g) for _ in range(count)])
    inertia = (frames * moments[:, None, :]) @ frames.transpose(1, 2)
    # the floor of the source model on small principal moments (leco/_src/rigid/model.py, build of RigidModel)
    values, vectors = torch.linalg.eigh(inertia.double())
    floor = (0.01 * values.amax(-1, keepdim=True)).clamp_min(1.0e-9)
    floored = ((vectors * torch.maximum(values, floor)[:, None, :]) @ vectors.transpose(1, 2)).float()
    sim = object.__new__(RigidSim)
    sim.network = network
    sim.model = SimpleNamespace(
        bodies=count,
        worlds=len(sizes),
        world=node_ids,
        mass=mass.to(device),
        inertia=floored.to(device),
        kinematic=kinematic,
    )
    lever, size = sim.lever()

    window = getattr(network, "history_window", 1)
    history = sim.initial_history()
    record = dict(
        kind="rigid",
        mass=mass,
        inertia=inertia,
        lever=lever,
        size=size,
        pairs=pairs_t,
        graph_edges=graph.edges,
        row_ptr=graph.row_ptr,
        lengths=lengths,
        node_ids=node_ids,
        kinematic=kinematic,
        initial_scale=network.initial_scale,
        history_window=window,
        iterations=[],
    )
    with torch.no_grad():
        for k in range(3 if window == 1 else window + 2):
            scale = (10.0 ** (2 - k)) * (1.0 + 9.0 * (node_ids == 2).float())[:, None]
            gradient = scale * torch.randn(count, 6, generator=g).to(device)
            gradient[3] *= 500.0
            # `gradient` is (force, torque) in the body frame; the network reads the torque divided by the lever
            features, raw_gradient = packed_node_features(
                gradient=torch.cat((gradient[:, :3], gradient[:, 3:] / lever), -1),
                history=history,
                pinned=kinematic,
                lengths=lengths,
                node_ids=node_ids,
                use_current_gradient=network.use_current_gradient,
                use_history_gradient=network.use_history_gradient,
                use_history_update=network.use_history_update,
                use_gradient_magnitude=network.use_gradient_magnitude,
                use_pin_feature=network.use_pin_feature,
                gradient_normalization=network.gradient_normalization,
                history_update_normalization=network.history_update_normalization,
            )
            update, log_scale = network.forward_packed(features, graph, history.log_scale, lengths, node_ids)
            update = update.masked_fill(kinematic[:, None], 0.0)
            record["iterations"].append(
                dict(
                    gradient=gradient,
                    last_gradient=history.last_gradient.clone(),
                    last_update=history.last_update.clone(),
                    log_scale=history.log_scale.clone(),
                    older=None if history.older is None else history.older.clone(),
                    features=features,
                    update=update,
                    body_step=torch.cat((update[:, :3], update[:, 3:] / lever), -1),
                    new_log_scale=log_scale,
                )
            )
            history = History(raw_gradient, update, log_scale, history.shifted() if window > 1 else None)
    torch.save(_cpu(record), out)
    print("rigid reference:", out, "nodes", count, "edges", graph.edges.shape[1])


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu(v) for v in value]
    return value


if __name__ == "__main__":
    kind, weights, out = sys.argv[1:4]
    {"deformable": deformable, "rigid": rigid}[kind](weights, out)
