# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``HexMesh``: the hex-lattice input of :meth:`ModelBuilderNIO.add_nio_body` (design chapter 1, section 1.4).

Written after :class:`newton.TetMesh` (``newton/_src/geometry/types.py``): the same constructor shape, the same
material fields (``k_mu``, ``k_lambda``, ``k_damp`` per cell, ``density`` per mesh), the same custom-attribute
container, the surface precomputed in the constructor, the same loaders. On top of that the lattice: every cell is
an axis-aligned cube of one edge length ``h``, so the mesh carries integer lattice coordinates for its corners and
cells. ``h`` is the solver's length unit.

``k_damp`` keeps Newton's name and unit [Pa s]; the law it feeds is NIO's metric damping
0.5 eta (C_now - C_prev)^2 per Gauss point, not the rate-of-F term of Newton's tetrahedra.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence

import numpy as np

from ._legacy import CORNER_OFFSETS, FACE_CORNERS

# frequencies of the tables a HexMesh can carry custom attributes for (declared by ModelBuilderNIO)
FREQ_BODY = "nio:body"
FREQ_CORNER = "nio:corner"
FREQ_HEX = "nio:hex"
FREQ_FACE = "nio:face"

# VTK_HEXAHEDRON corner order ((0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)) <-> the local order
# of `experiments.lido.hex` (k = 4 i + 2 j + l, z fastest): local[k] = vtk[_VTK_TO_LOCAL[k]]
_VTK_TO_LOCAL = np.array([0, 4, 3, 7, 1, 5, 2, 6], dtype=np.int64)
_LOCAL_TO_VTK = np.argsort(_VTK_TO_LOCAL)

# relative tolerance of the lattice check (float32 vertices)
_LATTICE_TOL = 1e-4


def connected_hex_set(cells: np.ndarray, corner_count: int) -> bool:
    """Whether the cells [C,8] form one connected set through shared corners (label propagation over the
    corner-incidence graph). The fusion solves one system per body with one fixed node (or none), so a body must be
    connected (design chapter 1, amended for chapter 5; the builder rejects a disconnected hex set)."""
    cells = np.asarray(cells, dtype=np.int64).reshape(-1, 8)
    if cells.shape[0] <= 1:
        return True
    labels = np.arange(int(corner_count), dtype=np.int64)
    while True:
        cell_min = labels[cells].min(axis=1)  # [C]
        new = labels.copy()
        np.minimum.at(new, cells.reshape(-1), np.repeat(cell_min, 8))
        if np.array_equal(new, labels):
            break
        labels = new
    used = np.unique(cells.reshape(-1))
    return bool(np.unique(labels[used]).size == 1)


class HexMesh:
    """A body of cubic hexahedral cells on a lattice, the input of :meth:`ModelBuilderNIO.add_nio_body`.

    Stores the corner positions, the cell connectivity (eight corner ids per cell, local order 000..111 with z
    fastest), the exposed faces as quads and as triangles, the integer lattice coordinates of corners and cells, and
    optional per-cell material arrays and a density, as :class:`newton.TetMesh` stores them for tetrahedra.

    Example:

        .. code-block:: python

            mesh = HexMesh.create_box((4, 4, 8), h=0.05, k_mu=1.0e4, k_lambda=1.0e4, density=1000.0)
            body = builder.add_nio_body(pos=(0, 0, 1), rot=(0, 0, 0, 1), scale=1.0, vel=(0, 0, 0), mesh=mesh)
    """

    _RESERVED_ATTR_KEYS = frozenset(
        {
            "vertices",
            "hex_indices",
            "k_mu",
            "k_lambda",
            "k_damp",
            "density",
            "__custom_names__",
            "__custom_freqs__",
        }
    )

    def __init__(
        self,
        vertices: Sequence[Sequence[float]] | np.ndarray,
        hex_indices: Sequence[int] | np.ndarray,
        *,
        k_mu: np.ndarray | float | None = None,
        k_lambda: np.ndarray | float | None = None,
        k_damp: np.ndarray | float | None = None,
        density: float | None = None,
        custom_attributes: dict[str, np.ndarray] | dict[str, tuple[np.ndarray, str]] | None = None,
    ):
        """Construct a HexMesh from corner positions and cell connectivity.

        Args:
            vertices: Corner positions [m], shape (P, 3), body frame.
            hex_indices: Cell corner ids, flattened (8 per cell), local order 000..111 with z fastest.
            k_mu: First elastic Lame parameter [Pa]. Scalar (uniform) or per-cell array of shape (C,).
            k_lambda: Second elastic Lame parameter [Pa]. Scalar or per-cell array of shape (C,).
            k_damp: Viscous damping coefficient [Pa s] of NIO's metric damping. Scalar or per-cell array (C,).
            density: Uniform density [kg/m^3] for the corner masses.
            custom_attributes: Named arrays per body, corner, cell or exposed face, each a bare array (the frequency
                is inferred from its length) or an ``(array, frequency)`` tuple with one of ``"nio:body"``,
                ``"nio:corner"``, ``"nio:hex"``, ``"nio:face"``.

        Raises:
            ValueError: When the connectivity is malformed, when the cells are not axis-aligned cubes of one edge
                length, when two cells share a lattice position, or when a custom attribute is reserved or ambiguous.
        """
        self._vertices = np.array(vertices, dtype=np.float32).reshape(-1, 3)
        self._hex_indices = np.array(hex_indices, dtype=np.int32).flatten()
        if len(self._hex_indices) % 8 != 0:
            raise ValueError(f"hex_indices length must be a multiple of 8, got {len(self._hex_indices)}.")
        if len(self._hex_indices) == 0:
            raise ValueError("hex_indices is empty: a HexMesh needs at least one cell.")

        vertex_count = len(self._vertices)
        idx_min = int(self._hex_indices.min())
        idx_max = int(self._hex_indices.max())
        if idx_min < 0:
            raise ValueError(f"hex_indices contains negative index {idx_min}.")
        if idx_max >= vertex_count:
            raise ValueError(f"hex_indices contains index {idx_max} which exceeds vertex count {vertex_count}.")

        hex_count = len(self._hex_indices) // 8
        self._h, self._origin, self._corner_lattice, self._cell_lattice = self._derive_lattice(
            self._vertices, self._hex_indices.reshape(hex_count, 8)
        )
        self._lattice_shape = tuple(int(v) for v in self._cell_lattice.max(axis=0) + 1)

        self._k_mu = self._broadcast_material(k_mu, hex_count, "k_mu")
        self._k_lambda = self._broadcast_material(k_lambda, hex_count, "k_lambda")
        self._k_damp = self._broadcast_material(k_damp, hex_count, "k_damp")
        self._density = None if density is None else float(density)

        # the exposed faces (before the custom attributes so the face count is known)
        self._exposed_faces = self.compute_exposed_faces(self._hex_indices)
        cell_ids, sides = np.nonzero(self._exposed_faces)  # row-major: by cell, then by face
        cells = self._hex_indices.reshape(hex_count, 8)
        quads = cells[cell_ids[:, None], FACE_CORNERS[sides]]  # [S, 4] counter-clockwise around the outward normal
        self._surface_quad_cells = cell_ids.astype(np.int32)
        self._surface_quad_sides = sides.astype(np.int32)
        self._surface_quad_indices = quads.astype(np.int32).flatten()
        self._surface_tri_indices = (
            np.stack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]], axis=1).astype(np.int32).flatten()
        )
        face_count = len(cell_ids)

        self.custom_attributes: dict[str, tuple[np.ndarray, str]] = {}
        for k, v in (custom_attributes or {}).items():
            if k in self._RESERVED_ATTR_KEYS:
                raise ValueError(
                    f"Custom attribute name '{k}' is reserved. Reserved names: {sorted(self._RESERVED_ATTR_KEYS)}"
                )
            if isinstance(v, tuple):
                arr, freq = v
                self.custom_attributes[k] = (np.asarray(arr), str(freq))
            else:
                arr = np.asarray(v)
                freq = self._infer_frequency(arr, vertex_count, hex_count, face_count, k)
                self.custom_attributes[k] = (arr, freq)

        self._cached_hash: int | None = None

    # ------------------------------------------------------------------------------------------------ lattice
    @staticmethod
    def _derive_lattice(vertices: np.ndarray, cells: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """(h, origin [3] float32, corner_lattice [P, 3] int32, cell_lattice [C, 3] int32) of a mesh whose cells are
        axis-aligned cubes of one edge length; ValueError otherwise."""
        v = vertices.astype(np.float64)
        c0 = v[cells[:, 0]]  # the 000 corner of every cell
        h = float(v[cells[0, 1], 2] - v[cells[0, 0], 2])  # local corner 1 is the (0, 0, 1) offset
        if not h > 0.0:
            raise ValueError("cell 0 has no positive edge along z between its corners 0 and 1: not a lattice cell.")
        expected = c0[:, None, :] + h * CORNER_OFFSETS[None, :, :].astype(np.float64)
        err = float(np.abs(v[cells] - expected).max())
        if err > _LATTICE_TOL * h:
            raise ValueError(
                f"cells must be axis-aligned cubes of one edge length h (max deviation {err:.3g} m for h = {h:.3g} m):"
                " the hex energy of experiments.lido.hex is written for the unit cube."
            )
        origin = v.min(axis=0)
        lattice_f = (v - origin) / h
        lattice = np.rint(lattice_f)
        if float(np.abs(lattice_f - lattice).max()) > _LATTICE_TOL:
            raise ValueError("vertices do not lie on the cubic lattice of the cells.")
        corner_lattice = lattice.astype(np.int32)
        cell_lattice = corner_lattice[cells[:, 0]]
        shape = cell_lattice.max(axis=0) + 1
        keys = (cell_lattice[:, 0].astype(np.int64) * shape[1] + cell_lattice[:, 1]) * shape[2] + cell_lattice[:, 2]
        if len(np.unique(keys)) != len(keys):
            raise ValueError("two cells occupy the same lattice position.")
        return h, origin.astype(np.float32), corner_lattice, cell_lattice

    @staticmethod
    def compute_exposed_faces(hex_indices: np.ndarray) -> np.ndarray:
        """Exposed faces of a hex connectivity: ``[C, 6]`` bool, True where the face belongs to one cell only (the hex
        form of :meth:`newton.TetMesh.compute_surface_triangles`). Faces are numbered -x, +x, -y, +y, -z, +z."""
        cells = np.asarray(hex_indices, dtype=np.int64).reshape(-1, 8)
        faces = np.sort(cells[:, FACE_CORNERS], axis=2).reshape(-1, 4)  # [6 C, 4] corner ids per face, sorted
        _unique, inverse, counts = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
        return (counts[inverse.reshape(-1)] == 1).reshape(-1, 6)

    @staticmethod
    def compute_surface_quads(hex_indices: np.ndarray) -> np.ndarray:
        """Exposed faces as quads, flattened (4 corner ids per face, counter-clockwise around the outward normal),
        ordered by cell then by face."""
        cells = np.asarray(hex_indices, dtype=np.int64).reshape(-1, 8)
        cell_ids, sides = np.nonzero(HexMesh.compute_exposed_faces(cells))
        return cells[cell_ids[:, None], FACE_CORNERS[sides]].astype(np.int32).flatten()

    @staticmethod
    def _broadcast_material(value: np.ndarray | float | None, hex_count: int, name: str) -> np.ndarray | None:
        if value is None:
            return None
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 0:
            return np.full(hex_count, arr.item(), dtype=np.float32)
        arr = arr.flatten()
        if len(arr) == 1:
            return np.full(hex_count, arr[0], dtype=np.float32)
        if len(arr) != hex_count:
            raise ValueError(f"{name} array length ({len(arr)}) does not match hex count ({hex_count}).")
        return arr

    @staticmethod
    def _infer_frequency(arr: np.ndarray, vertex_count: int, hex_count: int, face_count: int, name: str) -> str:
        """The table a custom array belongs to, from its length: one value per body, per corner, per cell or per
        exposed face. ValueError when the length matches none or more than one of them."""
        n = 1 if arr.ndim == 0 else len(arr)
        matches = [
            freq
            for freq, count in (
                (FREQ_BODY, 1),
                (FREQ_CORNER, vertex_count),
                (FREQ_HEX, hex_count),
                (FREQ_FACE, face_count),
            )
            if n == count
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Custom attribute '{name}' has length {n}, which matches {len(matches)} of (body 1, corners"
                f" {vertex_count}, cells {hex_count}, exposed faces {face_count}); pass an (array, frequency) tuple."
            )
        return matches[0]

    # ---------------------------------------------------------------------------------------------- properties
    @property
    def vertices(self) -> np.ndarray:
        """Corner positions [m], shape (P, 3), float32, body frame."""
        return self._vertices

    @property
    def hex_indices(self) -> np.ndarray:
        """Cell corner ids, flattened, 8 per cell, local order 000..111 with z fastest."""
        return self._hex_indices

    @property
    def hex_count(self) -> int:
        """Number of cells."""
        return len(self._hex_indices) // 8

    @property
    def vertex_count(self) -> int:
        """Number of corners."""
        return len(self._vertices)

    @property
    def h(self) -> float:
        """Edge length of the cubic cell [m], measured from the vertices: the solver's length unit."""
        return self._h

    @property
    def origin(self) -> np.ndarray:
        """Position of lattice corner (0, 0, 0) in the body frame [m]: the minimum of the vertices per axis. It need
        not be a corner of the body."""
        return self._origin

    @property
    def corner_lattice(self) -> np.ndarray:
        """Integer lattice coordinates of every corner, shape (P, 3), int32: ``vertices = origin + h * corner_lattice``."""
        return self._corner_lattice

    @property
    def cell_lattice(self) -> np.ndarray:
        """Integer lattice coordinates of every cell (its 000 corner), shape (C, 3), int32."""
        return self._cell_lattice

    @property
    def lattice_shape(self) -> tuple[int, int, int]:
        """(nx, ny, nz) cells of the bounding lattice; the body occupies a subset of them."""
        return self._lattice_shape

    @property
    def exposed_faces(self) -> np.ndarray:
        """Which faces of every cell are exposed, shape (C, 6), bool; faces -x, +x, -y, +y, -z, +z."""
        return self._exposed_faces

    @property
    def surface_quad_indices(self) -> np.ndarray:
        """Exposed faces as quads, flattened, 4 corner ids per face counter-clockwise around the outward normal,
        ordered by cell then by face."""
        return self._surface_quad_indices

    @property
    def surface_quad_cells(self) -> np.ndarray:
        """Cell id of every exposed face, shape (S,), int32."""
        return self._surface_quad_cells

    @property
    def surface_quad_sides(self) -> np.ndarray:
        """Face id 0..5 (-x, +x, -y, +y, -z, +z) of every exposed face, shape (S,), int32."""
        return self._surface_quad_sides

    @property
    def surface_tri_indices(self) -> np.ndarray:
        """Exposed faces as triangles, flattened, two per quad: (c0, c1, c2) and (c0, c2, c3). The default
        collision proxy of :meth:`ModelBuilderNIO.add_nio_body`."""
        return self._surface_tri_indices

    @property
    def k_mu(self) -> np.ndarray | None:
        """Per-cell first Lame parameter [Pa], shape (C,) or None."""
        return self._k_mu

    @property
    def k_lambda(self) -> np.ndarray | None:
        """Per-cell second Lame parameter [Pa], shape (C,) or None."""
        return self._k_lambda

    @property
    def k_damp(self) -> np.ndarray | None:
        """Per-cell viscous damping coefficient [Pa s], shape (C,) or None."""
        return self._k_damp

    @property
    def density(self) -> float | None:
        """Uniform density [kg/m^3] or None."""
        return self._density

    # -------------------------------------------------------------------------------------------- constructors
    @staticmethod
    def create_from_voxels(occupancy: np.ndarray, h: float, **kwargs) -> HexMesh:
        """Mesh of the occupied voxels of a lattice.

        Args:
            occupancy: ``[nx, ny, nz]`` bool array; every True voxel is one cell of edge ``h``.
            h: Edge length of the cubic cell [m].
            **kwargs: ``k_mu``, ``k_lambda``, ``k_damp``, ``density``, ``custom_attributes`` of the constructor.

        Cells and corners are numbered in lattice order (x slowest, z fastest), the numbering of
        ``experiments.lido.grid.Grid.from_voxels``; lattice corner (0, 0, 0) is at the body-frame origin.
        """
        occ = np.asarray(occupancy, dtype=bool)
        if occ.ndim != 3:
            raise ValueError("occupancy must be a [nx, ny, nz] bool array.")
        nx, ny, nz = (int(v) for v in occ.shape)
        cbase = np.argwhere(occ)  # [C, 3] in lattice order
        if len(cbase) == 0:
            raise ValueError("occupancy has no voxels.")
        corner_full = cbase[:, None, :] + CORNER_OFFSETS[None, :, :]  # [C, 8, 3]
        full_id = (corner_full[..., 0] * (ny + 1) + corner_full[..., 1]) * (nz + 1) + corner_full[..., 2]
        present = np.zeros((nx + 1) * (ny + 1) * (nz + 1), dtype=bool)
        present[full_id.reshape(-1)] = True
        renumber = np.full(present.shape, -1, dtype=np.int64)
        renumber[present] = np.arange(int(present.sum()))
        cells = renumber[full_id]
        lx, ly, lz = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
        corner_lattice = np.stack([lx, ly, lz], axis=-1).reshape(-1, 3)[present]
        vertices = (corner_lattice * float(h)).astype(np.float32)
        return HexMesh(vertices, cells.flatten(), **kwargs)

    @staticmethod
    def create_box(cell_counts: Sequence[int], h: float, **kwargs) -> HexMesh:
        """Full box of ``cell_counts = (nx, ny, nz)`` cells of edge ``h`` (the shape of ``Grid.build``)."""
        counts = tuple(int(v) for v in cell_counts)
        if len(counts) != 3 or min(counts) < 1:
            raise ValueError(f"cell_counts must be three positive integers, got {cell_counts!r}.")
        return HexMesh.create_from_voxels(np.ones(counts, dtype=bool), h, **kwargs)

    @staticmethod
    def create_from_file(filename: str) -> HexMesh:
        """Load a HexMesh from a file: ``.npz`` written by :meth:`save`, or any meshio format with ``hexahedron``
        cells (``.vtk``, ``.vtu``, ``.msh``, ...), whose VTK corner order is converted to the local order."""
        if not os.path.exists(filename):
            raise FileNotFoundError(f"File not found: {filename}")
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".npz":
            data = np.load(filename)
            kwargs: dict = {}
            for key in ("k_mu", "k_lambda", "k_damp"):
                if key in data:
                    kwargs[key] = data[key]
            if "density" in data:
                kwargs["density"] = float(data["density"])
            freq_map: dict[str, str] = {}
            if "__custom_names__" in data and "__custom_freqs__" in data:
                for n, f in zip(data["__custom_names__"], data["__custom_freqs__"], strict=True):
                    freq_map[str(n)] = str(f)
            custom: dict[str, np.ndarray | tuple] = {}
            for k in data.files:
                if k not in HexMesh._RESERVED_ATTR_KEYS:
                    arr = np.asarray(data[k])
                    custom[k] = (arr, freq_map[k]) if k in freq_map else arr
            if custom:
                kwargs["custom_attributes"] = custom
            return HexMesh(vertices=data["vertices"], hex_indices=data["hex_indices"], **kwargs)

        import meshio

        m = meshio.read(filename)
        hex_block = None
        for i, cell_block in enumerate(m.cells):
            if cell_block.type == "hexahedron":
                hex_block = i
                break
        if hex_block is None:
            raise ValueError(f"No hexahedron cells found in '{filename}'.")
        vtk_cells = np.asarray(m.cells[hex_block].data, dtype=np.int64).reshape(-1, 8)
        hex_indices = vtk_cells[:, _VTK_TO_LOCAL].flatten()
        vertices = np.asarray(m.points, dtype=np.float32)
        kwargs = {}
        material_keys = {"k_mu", "k_lambda", "k_damp", "density"}
        if m.cell_data:
            for key in material_keys:
                if key in m.cell_data:
                    arr = np.asarray(m.cell_data[key][hex_block], dtype=np.float32)
                    if key == "density":
                        if arr.size > 1 and not np.allclose(arr, arr[0]):
                            raise ValueError(
                                f"Non-uniform per-element density found in '{filename}'. HexMesh only supports a"
                                " single uniform density value."
                            )
                        kwargs[key] = float(arr[0])
                    else:
                        kwargs[key] = arr
        custom = {}
        if m.cell_data:
            for key, arrays in m.cell_data.items():
                if key not in material_keys:
                    custom[key] = (np.asarray(arrays[hex_block]), FREQ_HEX)
        if m.point_data:
            for key, arr in m.point_data.items():
                custom[key] = (np.asarray(arr), FREQ_CORNER)
        if custom:
            kwargs["custom_attributes"] = custom
        return HexMesh(vertices=vertices, hex_indices=hex_indices, **kwargs)

    def save(self, filename: str) -> None:
        """Save the HexMesh: ``.npz`` keeps every array (no extra dependency); other extensions go through meshio
        as ``hexahedron`` cells in the VTK corner order, with the materials as cell data and the custom attributes as
        point data (corners) or cell data (cells); body and face attributes are skipped with a warning."""
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".npz":
            save_dict: dict[str, np.ndarray] = {"vertices": self._vertices, "hex_indices": self._hex_indices}
            for name, arr in (("k_mu", self._k_mu), ("k_lambda", self._k_lambda), ("k_damp", self._k_damp)):
                if arr is not None:
                    save_dict[name] = arr
            if self._density is not None:
                save_dict["density"] = np.array(self._density)
            names, freqs = [], []
            for k, (arr, freq) in self.custom_attributes.items():
                save_dict[k] = arr
                names.append(k)
                freqs.append(freq)
            if names:
                save_dict["__custom_names__"] = np.array(names)
                save_dict["__custom_freqs__"] = np.array(freqs)
            np.savez(filename, **save_dict)
            return

        import meshio

        cells = [("hexahedron", self._hex_indices.reshape(-1, 8)[:, _LOCAL_TO_VTK])]
        cell_data: dict[str, list[np.ndarray]] = {}
        point_data: dict[str, np.ndarray] = {}
        for name, arr in (("k_mu", self._k_mu), ("k_lambda", self._k_lambda), ("k_damp", self._k_damp)):
            if arr is not None:
                cell_data[name] = [arr]
        if self._density is not None:
            cell_data["density"] = [np.full(self.hex_count, self._density, dtype=np.float32)]
        for name, (arr, freq) in self.custom_attributes.items():
            if freq == FREQ_HEX:
                cell_data[name] = [arr]
            elif freq == FREQ_CORNER:
                point_data[name] = arr
            else:
                warnings.warn(
                    f"Custom attribute '{name}' with frequency {freq} cannot be saved to meshio format (only"
                    " nio:corner and nio:hex are supported). Skipping.",
                    stacklevel=2,
                )
        meshio.Mesh(points=self._vertices, cells=cells, cell_data=cell_data, point_data=point_data).write(filename)

    def __eq__(self, other):
        if not isinstance(other, HexMesh):
            return NotImplemented
        return np.array_equal(self._vertices, other._vertices) and np.array_equal(self._hex_indices, other._hex_indices)

    def __hash__(self):
        if self._cached_hash is None:
            self._cached_hash = hash((self._vertices.tobytes(), self._hex_indices.tobytes()))
        return self._cached_hash
