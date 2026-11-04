# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``ModelBuilderNIO``: a :class:`newton.ModelBuilder` that adds NIO hex bodies (design chapter 1).

``add_nio_body`` follows ``newton.ModelBuilder.add_soft_mesh``: the builder owns the geometry work and the model ends
up with plain arrays. The hex corners are rows of the custom frequency ``nio:corner`` (with their state as ``State``
custom attributes ``nio.corner_q`` / ``nio.corner_qd``); the collision proxy vertices are the Newton particles
(mass 0, ``ParticleFlags.ACTIVE``), embedded in the cells with trilinear weights; cells, context-window edges and
exposed faces are precomputed once per body into ``nio:hex``, ``nio:edge`` and ``nio:face``. Pinning reuses the
particle convention: ``pin_corners`` sets the corner mass to 0 and clears ``ACTIVE`` on its flags.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

import newton
from newton import ParticleFlags
from newton._src.sim.model import Model

from ._legacy import CORNER_OFFSETS, NEIGHBOURHOODS, cell_graph, reference_corners
from .hex_mesh import FREQ_BODY, FREQ_CORNER, FREQ_FACE, FREQ_HEX, HexMesh, connected_hex_set

NAMESPACE = "nio"
TABLES = ("body", "corner", "hex", "edge", "face", "proxy", "proxy_tri")
VEC8I = wp.types.vector(8, wp.int32)
VEC8F = wp.types.vector(8, wp.float32)
_ACTIVE = int(ParticleFlags.ACTIVE)
_EMBED_TOL = 1e-4  # cells: a proxy vertex this far outside a cell face still belongs to that cell (float32 vertices
# of an accepted HexMesh sit up to ~1e-5 cells off their face; the lattice check of HexMesh uses the same 1e-4)

_STATE = Model.AttributeAssignment.STATE
_MODEL = Model.AttributeAssignment.MODEL

# (name, dtype, default, assignment, references) per table; the keys are "nio:<table>_<name>"
_ATTRIBUTES: dict[str, list[tuple]] = {
    "body": [
        ("corner_start", wp.int32, 0, _MODEL, "nio:corner"),
        ("corner_count", wp.int32, 0, _MODEL, None),
        ("particle_start", wp.int32, 0, _MODEL, "particle"),
        ("particle_count", wp.int32, 0, _MODEL, None),
        ("hex_start", wp.int32, 0, _MODEL, "nio:hex"),
        ("hex_count", wp.int32, 0, _MODEL, None),
        ("edge_start", wp.int32, 0, _MODEL, "nio:edge"),
        ("edge_count", wp.int32, 0, _MODEL, None),
        ("face_start", wp.int32, 0, _MODEL, "nio:face"),
        ("face_count", wp.int32, 0, _MODEL, None),
        ("proxy_start", wp.int32, 0, _MODEL, "nio:proxy"),
        ("proxy_count", wp.int32, 0, _MODEL, None),
        ("proxy_tri_start", wp.int32, 0, _MODEL, "nio:proxy_tri"),
        ("proxy_tri_count", wp.int32, 0, _MODEL, None),
        ("h", wp.float32, 0.0, _MODEL, None),
        ("origin", wp.vec3, None, _MODEL, None),
        ("rot", wp.quat, None, _MODEL, None),
        ("lattice_shape", wp.vec3i, None, _MODEL, None),
        ("world", wp.int32, -1, _MODEL, "world"),
        ("context_window", wp.int32, 0, _MODEL, None),
        ("density", wp.float32, 0.0, _MODEL, None),
        ("k_mu", wp.float32, 0.0, _MODEL, None),
        ("k_lambda", wp.float32, 0.0, _MODEL, None),
        ("k_damp", wp.float32, 0.0, _MODEL, None),
        ("free", wp.bool, True, _MODEL, None),
        ("kron", wp.bool, False, _MODEL, None),
        ("ref_corners", wp.vec3i, None, _MODEL, "nio:corner"),
        ("label", str, "", _MODEL, None),
    ],
    "corner": [
        ("rest", wp.vec3, None, _MODEL, None),
        ("lattice", wp.vec3i, None, _MODEL, None),
        ("mass", wp.float32, 0.0, _MODEL, None),
        ("inv_mass", wp.float32, 0.0, _MODEL, None),
        ("flags", wp.uint32, _ACTIVE, _MODEL, None),
        ("body", wp.int32, 0, _MODEL, "nio:body"),
        ("q", wp.vec3, None, _STATE, None),
        ("qd", wp.vec3, None, _STATE, None),
    ],
    "hex": [
        ("corners", VEC8I, None, _MODEL, "nio:corner"),
        ("body", wp.int32, 0, _MODEL, "nio:body"),
        ("lattice", wp.vec3i, None, _MODEL, None),
        ("exposed", wp.int32, 0, _MODEL, None),
        ("k_mu", wp.float32, 0.0, _MODEL, None),
        ("k_lambda", wp.float32, 0.0, _MODEL, None),
        ("k_damp", wp.float32, 0.0, _MODEL, None),
    ],
    "edge": [
        ("src", wp.int32, 0, _MODEL, "nio:hex"),
        ("dst", wp.int32, 0, _MODEL, "nio:hex"),
        ("rest", wp.vec3, None, _MODEL, None),
    ],
    "face": [
        ("cell", wp.int32, 0, _MODEL, "nio:hex"),
        ("side", wp.int32, 0, _MODEL, None),
        ("corners", wp.vec4i, None, _MODEL, "nio:corner"),
    ],
    "proxy": [
        ("particle", wp.int32, 0, _MODEL, "particle"),
        ("cell", wp.int32, 0, _MODEL, "nio:hex"),
        ("weights", VEC8F, None, _MODEL, None),
        ("normal_rest", wp.vec3, None, _MODEL, None),
        ("body", wp.int32, 0, _MODEL, "nio:body"),
    ],
    "proxy_tri": [
        ("vertices", wp.vec3i, None, _MODEL, "nio:proxy"),
    ],
}


def _quat_to_matrix(q) -> np.ndarray:
    """Rotation matrix of the unit quaternion q = (x, y, z, w)."""
    x, y, z, w = (float(c) for c in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _vertex_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals [n, 3] of a triangle mesh; zero for a vertex of no triangle."""
    normals = np.zeros_like(points, dtype=np.float64)
    if len(tris):
        p0, p1, p2 = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
        face = np.cross(p1 - p0, p2 - p0)  # magnitude = twice the area
        for k in range(3):
            np.add.at(normals, tris[:, k], face)
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(norm > 0.0, normals / np.where(norm > 0.0, norm, 1.0), 0.0)


class ModelBuilderNIO(newton.ModelBuilder):
    """:class:`newton.ModelBuilder` with NIO hex bodies.

    The constructor declares the custom frequencies ``nio:body``, ``nio:corner``, ``nio:hex``, ``nio:edge``,
    ``nio:face``, ``nio:proxy``, ``nio:proxy_tri`` and their attributes once (design chapter 1, section 1.5), plus
    the particle attribute ``nio:particle_body`` (-1 for particles that are not NIO proxies). After ``finalize`` the
    tables are Warp arrays under ``model.nio`` (``model.nio.corner_rest``, ``model.nio.hex_corners``, ...) and the
    corner state travels in ``state.nio.corner_q`` / ``state.nio.corner_qd``.

    ``nio_context_window`` names the cell-graph window stored in ``nio:edge`` ("face", "ring1" or "ring2",
    ``experiments.lido.grid.NEIGHBOURHOODS``); "ring1" is the graph of every run so far (fork F3 of the design).
    Every body records the window its edges were built with (``nio:body_context_window``, the index into
    ``NEIGHBOURHOODS``): one window per model, so a body added under another window is refused, and ``finalize``
    advertises the rows' window as ``model.nio_context_window`` (rows copied with ``add_builder`` keep theirs).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.nio_context_window: str = "ring1"
        self._declare_nio_tables()

    # ------------------------------------------------------------------------------------------- declarations
    def _declare_nio_tables(self) -> None:
        for table in TABLES:
            self.add_custom_frequency(newton.ModelBuilder.CustomFrequency(name=table, namespace=NAMESPACE))
        for table, specs in _ATTRIBUTES.items():
            for name, dtype, default, assignment, references in specs:
                self.add_custom_attribute(
                    newton.ModelBuilder.CustomAttribute(
                        name=f"{table}_{name}",
                        dtype=dtype,
                        frequency=f"{NAMESPACE}:{table}",
                        assignment=assignment,
                        namespace=NAMESPACE,
                        references=references,
                        default=default,
                    )
                )
        self.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="particle_body",
                dtype=wp.int32,
                frequency=Model.AttributeFrequency.PARTICLE,
                namespace=NAMESPACE,
                references="nio:body",
                default=-1,
            )
        )

    def _nio_count(self, table: str) -> int:
        return int(self._custom_frequency_counts.get(f"{NAMESPACE}:{table}", 0))

    def _nio_values(self, key: str) -> list:
        return self.custom_attributes[f"{NAMESPACE}:{key}"].values

    # ------------------------------------------------------------------------------------------------- bodies
    def add_nio_body(
        self,
        *,
        pos,
        rot,
        scale: float,
        vel,
        mesh: HexMesh,
        collision_mesh: newton.Mesh | None = None,
        density: float | None = None,
        k_mu: float | np.ndarray | None = None,
        k_lambda: float | np.ndarray | None = None,
        k_damp: float | np.ndarray | None = None,
        particle_radius: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Add one NIO hex body and return its index in the ``nio:body`` table.

        Args:
            pos: World position of the mesh frame origin [m]: every vertex lands at ``pos + rot (scale x vertex)``,
                as ``add_soft_mesh`` places vertices. Lattice corner (0, 0, 0) is at ``pos + rot (scale x mesh.origin)``,
                the ``body_origin`` of the table.
            rot: Body frame rotation, quaternion (x, y, z, w).
            scale: Uniform scale on the mesh and collision_mesh vertices; the cell size h scales with them.
            vel: Initial velocity of every corner and proxy vertex [m/s].
            mesh: The :class:`HexMesh` (corners, cells, lattice, h; optional material and density).
            collision_mesh: Collision proxy, a :class:`newton.Mesh` in the body frame [m]. Used as given: its vertices
                become the proxy particles, its triangles the collision triangles. ``None`` builds the proxy from the
                exposed faces of ``mesh`` with the corners duplicated per face.
            density: Density [kg/m^3]. Resolution: argument, then ``mesh.density``, then ``default_tet_density``.
            k_mu: First Lame parameter [Pa], scalar or per cell; same resolution with ``default_tet_k_mu``.
            k_lambda: Second Lame parameter [Pa], scalar or per cell; same resolution with ``default_tet_k_lambda``.
            k_damp: Viscous damping [Pa s] of NIO's metric damping, scalar or per cell; ``default_tet_k_damp``.
            particle_radius: Radius of every proxy particle [m]; ``None`` = 0.5 h, today's sample radius.
            label: Optional name, kept on the body row.
            custom_attributes: Registered custom attributes of the ``nio:*`` frequencies to fill for this body, name
                to array; the frequency is inferred from the length (1 body, P corners, C cells, S exposed faces), as
                for ``HexMesh.custom_attributes``, which are forwarded the same way.

        Raises:
            TypeError: When ``mesh`` is not a :class:`HexMesh`.
            ValueError: When the hex set is not connected through shared corners, when a collision proxy vertex lies
                outside every cell, or when a custom attribute does not fit.
        """
        if not isinstance(mesh, HexMesh):
            raise TypeError(f"mesh must be a HexMesh, got {type(mesh).__name__}")
        scale = float(scale)
        if not scale > 0.0:
            raise ValueError(f"scale must be positive, got {scale}")
        if self.nio_context_window not in NEIGHBOURHOODS:
            raise ValueError(f"nio_context_window must be one of {NEIGHBOURHOODS}, got {self.nio_context_window!r}")
        window = NEIGHBOURHOODS.index(self.nio_context_window)
        stored = self._nio_values("body_context_window")
        if stored and int(stored[0]) != window:
            raise ValueError(
                f"nio_context_window {self.nio_context_window!r} differs from the window of the bodies already "
                f"added ({NEIGHBOURHOODS[int(stored[0])]!r}); one cell-graph window per model"
            )
        h = mesh.h * scale
        density, k_mu, k_lambda, k_damp = self._resolve_material(mesh, density, k_mu, k_lambda, k_damp)
        pos = np.asarray(pos, dtype=np.float64).reshape(3)
        rot = tuple(float(c) for c in rot)
        vel = tuple(float(c) for c in vel)
        rotation = _quat_to_matrix(rot)

        body = self._nio_count("body")
        start = {table: self._nio_count(table) for table in TABLES}
        particle_start = self.particle_count
        corner_count, hex_count = mesh.vertex_count, mesh.hex_count
        cells = mesh.hex_indices.reshape(hex_count, 8).astype(np.int64)
        face_count = len(mesh.surface_quad_cells)

        # everything that can be rejected runs before the first row is written, so a rejected call leaves no rows
        if not connected_hex_set(cells, corner_count):
            raise ValueError(
                "the hex set of the body is not connected (two cell groups share no corner); the fusion solves one "
                "system per body, so split it into one body per connected group"
            )
        if collision_mesh is None:
            proxy_rest_local, proxy_tris, proxy_cells, weights = self._proxy_from_surface(mesh)
        else:
            proxy_rest_local = np.asarray(collision_mesh.vertices, dtype=np.float64).reshape(-1, 3)
            proxy_tris = np.asarray(collision_mesh.indices, dtype=np.int64).reshape(-1, 3)
            proxy_cells, weights = self._embed_proxy(mesh, proxy_rest_local)
        attribute_entries = self._resolve_custom_attributes(
            mesh, custom_attributes, corner_count, hex_count, face_count
        )

        # corners: NIO table, not particles
        rest = mesh.vertices.astype(np.float64) * scale
        mass = density * h**3 * np.bincount(cells.reshape(-1), minlength=corner_count) / 8.0  # lumped
        world = pos + rest @ rotation.T
        lattice = mesh.corner_lattice.tolist()
        self.add_custom_values_batch(
            [
                {
                    "nio:corner_rest": tuple(rest[i].tolist()),
                    "nio:corner_lattice": tuple(lattice[i]),
                    "nio:corner_mass": float(mass[i]),
                    "nio:corner_inv_mass": float(1.0 / mass[i]) if mass[i] > 0.0 else 0.0,
                    "nio:corner_flags": _ACTIVE,
                    "nio:corner_body": body,
                    "nio:corner_q": tuple(world[i].tolist()),
                    "nio:corner_qd": vel,
                }
                for i in range(corner_count)
            ]
        )

        # cells
        exposed_bits = (mesh.exposed_faces.astype(np.int64) * (1 << np.arange(6))).sum(axis=1)
        cell_lattice = mesh.cell_lattice.tolist()
        global_cells = (cells + start["corner"]).tolist()
        self.add_custom_values_batch(
            [
                {
                    "nio:hex_corners": tuple(global_cells[c]),
                    "nio:hex_body": body,
                    "nio:hex_lattice": tuple(cell_lattice[c]),
                    "nio:hex_exposed": int(exposed_bits[c]),
                    "nio:hex_k_mu": float(k_mu[c]),
                    "nio:hex_k_lambda": float(k_lambda[c]),
                    "nio:hex_k_damp": float(k_damp[c]),
                }
                for c in range(hex_count)
            ]
        )

        # context-window edges, CSR by destination
        edges, edge_rest = cell_graph(mesh.cell_lattice, mesh.lattice_shape, self.nio_context_window)
        edge_count = int(edges.shape[1])
        src = (edges[0].astype(np.int64) + start["hex"]).tolist()
        dst = (edges[1].astype(np.int64) + start["hex"]).tolist()
        edge_rest_list = edge_rest.astype(np.float64).tolist()
        self.add_custom_values_batch(
            [
                {"nio:edge_src": src[e], "nio:edge_dst": dst[e], "nio:edge_rest": tuple(edge_rest_list[e])}
                for e in range(edge_count)
            ]
        )

        # exposed faces
        quads = mesh.surface_quad_indices.reshape(-1, 4).astype(np.int64)
        face_cells = (mesh.surface_quad_cells.astype(np.int64) + start["hex"]).tolist()
        face_sides = mesh.surface_quad_sides.tolist()
        global_quads = (quads + start["corner"]).tolist()
        self.add_custom_values_batch(
            [
                {
                    "nio:face_cell": face_cells[s],
                    "nio:face_side": int(face_sides[s]),
                    "nio:face_corners": tuple(global_quads[s]),
                }
                for s in range(face_count)
            ]
        )

        # collision proxy = the Newton particles
        proxy_rest = proxy_rest_local * scale
        proxy_count, tri_count = len(proxy_rest), len(proxy_tris)
        normals = _vertex_normals(proxy_rest, proxy_tris)
        radius = 0.5 * h if particle_radius is None else float(particle_radius)
        proxy_world = pos + proxy_rest @ rotation.T
        self.add_particles(
            pos=[tuple(p) for p in proxy_world.tolist()],
            vel=[vel] * proxy_count,
            mass=[0.0] * proxy_count,
            radius=[radius] * proxy_count,
            flags=[_ACTIVE] * proxy_count,
            custom_attributes={"nio:particle_body": [body] * proxy_count},
        )
        if tri_count:
            tris_global = proxy_tris + particle_start
            zeros = [0.0] * tri_count
            self.add_triangles(
                tris_global[:, 0].tolist(),
                tris_global[:, 1].tolist(),
                tris_global[:, 2].tolist(),
                tri_ke=zeros,
                tri_ka=zeros,
                tri_kd=zeros,
                tri_drag=zeros,
                tri_lift=zeros,
            )
        weights_list = weights.tolist()
        normals_list = normals.tolist()
        proxy_cells_global = (proxy_cells.astype(np.int64) + start["hex"]).tolist()
        self.add_custom_values_batch(
            [
                {
                    "nio:proxy_particle": particle_start + i,
                    "nio:proxy_cell": proxy_cells_global[i],
                    "nio:proxy_weights": tuple(weights_list[i]),
                    "nio:proxy_normal_rest": tuple(normals_list[i]),
                    "nio:proxy_body": body,
                }
                for i in range(proxy_count)
            ]
        )
        tris_rows = (proxy_tris + start["proxy"]).tolist()
        self.add_custom_values_batch([{"nio:proxy_tri_vertices": tuple(tris_rows[t])} for t in range(tri_count)])

        # body row; free, kron and ref_corners are derived in finalize, after pin_corners
        self.add_custom_values(
            **{
                "nio:body_corner_start": start["corner"],
                "nio:body_corner_count": corner_count,
                "nio:body_particle_start": particle_start,
                "nio:body_particle_count": proxy_count,
                "nio:body_hex_start": start["hex"],
                "nio:body_hex_count": hex_count,
                "nio:body_edge_start": start["edge"],
                "nio:body_edge_count": edge_count,
                "nio:body_face_start": start["face"],
                "nio:body_face_count": face_count,
                "nio:body_proxy_start": start["proxy"],
                "nio:body_proxy_count": proxy_count,
                "nio:body_proxy_tri_start": start["proxy_tri"],
                "nio:body_proxy_tri_count": tri_count,
                "nio:body_h": float(h),
                "nio:body_origin": tuple((pos + rotation @ (scale * mesh.origin.astype(np.float64))).tolist()),
                "nio:body_rot": rot,
                "nio:body_lattice_shape": tuple(int(v) for v in mesh.lattice_shape),
                "nio:body_world": int(self.current_world),
                "nio:body_context_window": window,
                "nio:body_density": float(density),
                "nio:body_k_mu": float(k_mu.mean()),
                "nio:body_k_lambda": float(k_lambda.mean()),
                "nio:body_k_damp": float(k_damp.mean()),
                "nio:body_free": True,
                "nio:body_kron": False,
                "nio:body_ref_corners": tuple(int(v) + start["corner"] for v in cells[0, [0, 4, 2]]),
                "nio:body_label": "" if label is None else str(label),
            }
        )

        self._write_custom_attributes(attribute_entries, start, body, corner_count, hex_count, face_count)
        return body

    def _resolve_material(self, mesh: HexMesh, density, k_mu, k_lambda, k_damp):
        """The add_soft_mesh rule: explicit argument, then the mesh attribute, then the builder default."""
        hex_count = mesh.hex_count
        if density is None:
            density = mesh.density if mesh.density is not None else self.default_tet_density

        def per_cell(value, mesh_value, default, name):
            if value is None:
                value = mesh_value if mesh_value is not None else default
            return HexMesh._broadcast_material(value, hex_count, name).astype(np.float64)

        return (
            float(density),
            per_cell(k_mu, mesh.k_mu, self.default_tet_k_mu, "k_mu"),
            per_cell(k_lambda, mesh.k_lambda, self.default_tet_k_lambda, "k_lambda"),
            per_cell(k_damp, mesh.k_damp, self.default_tet_k_damp, "k_damp"),
        )

    @staticmethod
    def _proxy_from_surface(mesh: HexMesh):
        """Default proxy: one vertex per (exposed face, corner), two triangles per quad, one-hot weights."""
        quads = mesh.surface_quad_indices.reshape(-1, 4).astype(np.int64)
        face_count = len(quads)
        cells = mesh.hex_indices.reshape(-1, 8).astype(np.int64)
        proxy_rest = mesh.vertices.astype(np.float64)[quads.reshape(-1)]
        ids = np.arange(4 * face_count).reshape(face_count, 4)
        tris = np.stack([ids[:, [0, 1, 2]], ids[:, [0, 2, 3]]], axis=1).reshape(-1, 3)
        proxy_cells = np.repeat(mesh.surface_quad_cells.astype(np.int64), 4)
        local = np.argmax(cells[proxy_cells] == quads.reshape(-1)[:, None], axis=1)
        weights = np.eye(8, dtype=np.float64)[local]
        return proxy_rest, tris, proxy_cells, weights

    @staticmethod
    def _embed_proxy(mesh: HexMesh, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Containing cell and trilinear weights of every proxy vertex (body frame of ``mesh``, unscaled).

        A vertex on a shared face or corner takes the first present cell in lattice order among the cells that
        contain it. A vertex outside every cell is rejected (Anka, 2026-10-22).
        """
        nx, ny, nz = mesh.lattice_shape
        cell_id = np.full((nx, ny, nz), -1, dtype=np.int64)
        cell_id[tuple(mesh.cell_lattice.T)] = np.arange(mesh.hex_count)
        f = (points - mesh.origin.astype(np.float64)) / mesh.h
        lo = np.floor(f - _EMBED_TOL).astype(np.int64)
        hi = np.floor(f + _EMBED_TOL).astype(np.int64)
        cells = np.full(len(points), -1, dtype=np.int64)
        for i in range(len(points)):
            for cx in range(lo[i, 0], hi[i, 0] + 1):
                for cy in range(lo[i, 1], hi[i, 1] + 1):
                    for cz in range(lo[i, 2], hi[i, 2] + 1):
                        if 0 <= cx < nx and 0 <= cy < ny and 0 <= cz < nz and cell_id[cx, cy, cz] >= 0:
                            cells[i] = cell_id[cx, cy, cz]
                            break
                    if cells[i] >= 0:
                        break
                if cells[i] >= 0:
                    break
            if cells[i] < 0:
                raise ValueError(
                    f"collision_mesh vertex {i} at {points[i].tolist()} lies outside every cell of the hex mesh; "
                    "the builder rejects it."
                )
        xi = np.clip(f - mesh.cell_lattice[cells], 0.0, 1.0)  # [n, 3] local coordinates in the containing cell
        weights = np.prod(np.where(CORNER_OFFSETS[None, :, :] == 1, xi[:, None, :], 1.0 - xi[:, None, :]), axis=2)
        return cells, weights

    def _resolve_custom_attributes(self, mesh, custom_attributes, corner_count, hex_count, face_count):
        """Check the mesh's custom attributes and the ``custom_attributes`` argument before any row is written.

        A value is an array whose frequency is inferred from its length (1 body, P corners, C cells, S faces, as
        ``HexMesh`` does), or an ``(array, frequency)`` tuple when the length alone is ambiguous. Every key must be
        registered on the builder with that frequency; the ``nio:*`` table columns cannot be given from outside.
        Returns ``[(key, array, frequency)]``.
        """
        entries: dict[str, tuple[np.ndarray, str]] = dict(mesh.custom_attributes)
        for key, value in (custom_attributes or {}).items():
            if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], str):
                entries[key] = (np.asarray(value[0]), value[1])
            else:
                arr = np.asarray(value)
                entries[key] = (arr, HexMesh._infer_frequency(arr, corner_count, hex_count, face_count, key))
        rows = {FREQ_BODY: 1, FREQ_CORNER: corner_count, FREQ_HEX: hex_count, FREQ_FACE: face_count}
        resolved = []
        for key, (arr, freq) in entries.items():
            if key.startswith(f"{NAMESPACE}:"):
                raise ValueError(f"Custom attribute '{key}' is a NIO table column; it cannot be given from outside.")
            attr = self.custom_attributes.get(key)
            if attr is None:
                raise AttributeError(
                    f"Custom attribute '{key}' is not registered in ModelBuilderNIO; declare it with add_custom_attribute() first."
                )
            if attr.frequency != freq:
                raise ValueError(
                    f"Custom attribute '{key}' has frequency {attr.frequency}, but the data is per {freq}."
                )
            if freq not in rows:
                raise ValueError(f"Custom attribute '{key}': frequency {freq} cannot be filled per body.")
            values = np.asarray(arr)
            count = rows[freq]
            if count > 1 and (values.ndim == 0 or values.shape[0] != count):
                raise ValueError(
                    f"Custom attribute '{key}' needs {count} rows for frequency {freq}, got {values.shape}."
                )
            resolved.append((key, values, freq))
        return resolved

    def _write_custom_attributes(self, entries, start, body, corner_count, hex_count, face_count):
        """Assign the resolved entries of ``_resolve_custom_attributes`` to this body's rows."""
        rows = {
            FREQ_BODY: (body, 1),
            FREQ_CORNER: (start["corner"], corner_count),
            FREQ_HEX: (start["hex"], hex_count),
            FREQ_FACE: (start["face"], face_count),
        }
        for key, arr, freq in entries:
            attr = self.custom_attributes[key]
            first, count = rows[freq]
            values = arr.reshape(count, -1) if count > 1 else arr.reshape(1, -1)
            if attr.values is None:
                attr.values = []
            while len(attr.values) < first + count:
                attr.values.append(None)
            for i in range(count):
                row = values[i].tolist()
                attr.values[first + i] = row[0] if len(row) == 1 else tuple(row)

    # --------------------------------------------------------------------------------------------------- pins
    def pin_corners(self, body: int, mask) -> None:
        """Pin corners of ``body``: mass and inverse mass 0, ``ParticleFlags.ACTIVE`` cleared (the ``add_cloth_grid``
        convention). ``mask`` is a bool array over the body's corners or an array of local corner ids; the caller
        builds it from ``mesh.corner_lattice`` (a lattice face is one comparison). A pinned corner's position and
        velocity are prescribed by the incoming state."""
        first = int(self._nio_values("body_corner_start")[body])
        count = int(self._nio_values("body_corner_count")[body])
        mask = np.asarray(mask)
        if mask.dtype == bool:
            if mask.shape != (count,):
                raise ValueError(f"pin mask must have one entry per corner of the body ({count}), got {mask.shape}")
            ids = np.nonzero(mask)[0]
        else:
            ids = mask.astype(np.int64).reshape(-1)
            if ids.size and (ids.min() < 0 or ids.max() >= count):
                raise ValueError(f"pin ids must lie in [0, {count})")
        masses, inv_masses, flags = (self._nio_values(k) for k in ("corner_mass", "corner_inv_mass", "corner_flags"))
        for i in ids.tolist():
            masses[first + i] = 0.0
            inv_masses[first + i] = 0.0
            flags[first + i] = int(flags[first + i]) & ~_ACTIVE

    # ----------------------------------------------------------------------------------------------- finalize
    def finalize(self, device=None, **kwargs):
        """Derive the per-body flags from the pins, build the model, check the NIO tables, and record the cell
        graph's context window on the model (``model.nio_context_window``: the window the bodies' rows were built
        with, ``nio:body_context_window``, one per model; the builder's option when there is no body; an optimizer
        checks it against its own, design chapter 5)."""
        codes = sorted({int(v) for v in self._nio_values("body_context_window")})
        if len(codes) > 1:
            raise ValueError(
                f"the nio bodies were built with different context windows {[NEIGHBOURHOODS[c] for c in codes]}; "
                "one cell-graph window per model"
            )
        self._body_flags()
        model = super().finalize(device, **kwargs)
        self._check_nio_tables(model)
        model.nio_context_window = NEIGHBOURHOODS[codes[0]] if codes else self.nio_context_window
        return model

    def _body_flags(self) -> None:
        """free (no corner of inverse mass 0), kron (box lattice with a Kron pin pattern) and ref_corners per body."""
        body_count = self._nio_count("body")
        if body_count == 0:
            return
        corner_inv_mass = np.asarray(self._nio_values("corner_inv_mass"), dtype=np.float64)
        corner_lattice = np.asarray(self._nio_values("corner_lattice"), dtype=np.int64)
        hex_corners = np.asarray(self._nio_values("hex_corners"), dtype=np.int64)
        free_values, kron_values, ref_values = (
            self._nio_values(k) for k in ("body_free", "body_kron", "body_ref_corners")
        )
        for b in range(body_count):
            c0, cn = int(self._nio_values("body_corner_start")[b]), int(self._nio_values("body_corner_count")[b])
            h0, hn = int(self._nio_values("body_hex_start")[b]), int(self._nio_values("body_hex_count")[b])
            shape = tuple(int(v) for v in self._nio_values("body_lattice_shape")[b])
            lattice = corner_lattice[c0 : c0 + cn]
            cells = hex_corners[h0 : h0 + hn] - c0
            # pinned = inverse mass 0 (chapter 1: mass 0 is the kinematic test; pin_corners also clears ACTIVE), in
            # lattice order, which grid.reference_corners assumes of its pinned ids
            pinned = np.nonzero(corner_inv_mass[c0 : c0 + cn] == 0.0)[0]
            pinned = pinned[np.lexsort((lattice[pinned, 2], lattice[pinned, 1], lattice[pinned, 0]))]
            box = hn == int(np.prod(shape))
            free = pinned.size == 0
            kron = box and self._is_box_pin_pattern(lattice, pinned, shape)
            if free and box:
                # the Grid.build rule for a free box: (0, 0, 0), (nx, ny, 0), (0, ny, 0)
                nx, ny, _nz = shape
                ref = [
                    int(np.nonzero((lattice == target).all(axis=1))[0][0])
                    for target in ((0, 0, 0), (nx, ny, 0), (0, ny, 0))
                ]
            else:
                ref = reference_corners(lattice, pinned, cells).tolist()
            free_values[b] = bool(free)
            kron_values[b] = bool(kron)
            ref_values[b] = tuple(int(r) + c0 for r in ref)

    @staticmethod
    def _is_box_pin_pattern(lattice: np.ndarray, pinned: np.ndarray, shape) -> bool:
        """The pin patterns of the Kron solve (`grid.BOX_PINS`): no pins, one lattice face, or both faces of one axis."""
        if pinned.size == 0:
            return True
        pinned_set = set(pinned.tolist())
        for axis in range(3):
            n = int(shape[axis])
            for sides in ((0,), (n,), (0, n)):
                face = set(np.nonzero(np.isin(lattice[:, axis], sides))[0].tolist())
                if face == pinned_set:
                    return True
        return False

    @staticmethod
    def _check_nio_tables(model) -> None:
        """The NIO ranges tile their tables body by body, the particle ranges lie inside the particle table, and
        every index column points into its own body's rows (hex corners, face cell and corners, edge ends, proxy
        cell and particle, proxy triangle vertices, reference corners, body columns, ``particle_body``)."""
        nio = getattr(model, NAMESPACE, None)
        counts = getattr(model, "custom_frequency_counts", {})
        if nio is None or counts.get(f"{NAMESPACE}:body", 0) == 0:
            return

        def arr(name):
            value = getattr(nio, name)
            return np.asarray(value.numpy() if hasattr(value, "numpy") else value)

        body_count = int(counts[f"{NAMESPACE}:body"])
        starts, lens = {}, {}
        for table in ("corner", "hex", "edge", "face", "proxy", "proxy_tri", "particle"):
            s0, n0 = arr(f"body_{table}_start").astype(np.int64), arr(f"body_{table}_count").astype(np.int64)
            total = model.particle_count if table == "particle" else int(counts.get(f"{NAMESPACE}:{table}", 0))
            if np.any(s0 < 0) or np.any(n0 < 0) or np.any(s0 + n0 > total):
                raise ValueError(f"nio:{table} range of a body exceeds the table ({total} rows)")
            if table != "particle" and not (
                s0[0] == 0 and np.all(s0[1:] == s0[:-1] + n0[:-1]) and s0[-1] + n0[-1] == total
            ):
                raise ValueError(f"nio:{table} ranges do not tile the table body by body")
            starts[table], lens[table] = s0, n0
        owner = {table: np.repeat(np.arange(body_count), lens[table]) for table in lens if table != "particle"}
        owner["body"] = np.arange(body_count)

        def check(column, rows_table, target_table):
            """Every entry of `column` (one row per row of rows_table) lies in the owning body's range of target_table."""
            values = arr(column).astype(np.int64)
            if values.size == 0:
                return
            values = values.reshape(len(owner[rows_table]), -1)
            b = owner[rows_table][:, None]
            lo = starts[target_table][b]
            if np.any(values < lo) or np.any(values >= lo + lens[target_table][b]):
                raise ValueError(f"nio:{column} references a row outside its body")

        def check_body_column(column, rows_table):
            values = arr(column).astype(np.int64)
            if values.size and not np.array_equal(values, owner[rows_table]):
                raise ValueError(f"nio:{column} does not match the body ranges")

        check("hex_corners", "hex", "corner")
        check("face_cell", "face", "hex")
        check("face_corners", "face", "corner")
        check("edge_src", "edge", "hex")
        check("edge_dst", "edge", "hex")
        check("proxy_cell", "proxy", "hex")
        check("proxy_particle", "proxy", "particle")
        check("proxy_tri_vertices", "proxy_tri", "proxy")
        check("body_ref_corners", "body", "corner")
        check_body_column("corner_body", "corner")
        check_body_column("hex_body", "hex")
        check_body_column("proxy_body", "proxy")
        particle_body = arr("particle_body").astype(np.int64)
        for b in range(body_count):
            rows = slice(int(starts["particle"][b]), int(starts["particle"][b] + lens["particle"][b]))
            if not np.all(particle_body[rows] == b):
                raise ValueError("nio:particle_body does not match the body ranges")
        if counts.get(f"{NAMESPACE}:proxy", 0) and not np.allclose(arr("proxy_weights").sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("nio:proxy weights do not sum to one")
