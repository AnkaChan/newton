# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Extract a proposed material patch list from frozen rest-contact geometry.

This command does not score, simulate, detect contact, or approve semantics.
It writes a separate review record. It never writes inside the frozen bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

_MANIFEST_SHA256 = "8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e"
_CORNER_OFFSETS = np.array(list(itertools.product((0, 1), repeat=3)), dtype=np.int64)
_FACE_NORMALS = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]])
_SELECTION_EPS_H = 1.0e-10


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_bundle(bundle: Path) -> None:
    if _sha256(bundle / "MANIFEST.json") != _MANIFEST_SHA256:
        raise ValueError("Frozen manifest differs from the external anchor")
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        path = bundle / relative.removeprefix("*")
        if not path.resolve().is_relative_to(bundle.resolve()) or _sha256(path) != expected:
            raise ValueError(f"Frozen checksum mismatch: {relative}")


def _verify_array(array: np.ndarray, expected: dict, name: str) -> None:
    dtype = array.dtype.newbyteorder("<")
    data = np.ascontiguousarray(array.astype(dtype, copy=False))
    actual = {
        "shape": list(data.shape),
        "dtype": dtype.str,
        "nbytes": data.nbytes,
        "sha256": hashlib.sha256(data.tobytes()).hexdigest(),
    }
    if actual != expected:
        raise ValueError(f"Frozen topology mismatch: {name}")


def _body_topology(record: dict, body: int) -> dict:
    spec = record["scene"]["bodies"][body]
    if spec["quaternion"] != [0.0, 0.0, 0.0, 1.0]:
        raise ValueError("Patch proposal requires the frozen axis-aligned object scenes")
    cells = np.array(sorted(record["geometry"][body]["occupied"]), dtype=np.int64)
    occupied = set(map(tuple, cells))
    corners = np.unique((cells[:, None] + _CORNER_OFFSETS).reshape(-1, 3), axis=0)
    corner_ids = {tuple(corner): index for index, corner in enumerate(corners)}
    faces = []
    for cell in cells:
        for face, normal in enumerate(_FACE_NORMALS):
            if tuple(cell + normal) not in occupied:
                axis = face // 2
                offsets = _CORNER_OFFSETS[_CORNER_OFFSETS[:, axis] == face % 2]
                faces.append((face, [corner_ids[tuple(cell + offset)] for offset in offsets]))
    h = float(record["scene"]["h"])
    origin = np.array(spec["position"], dtype=np.float64) - np.array(spec["cell_counts"]) * h / 2
    return {"corners": corners, "positions": origin + corners * h, "faces": faces}


def _patch(support: dict, child: dict, h: float) -> tuple[list[int], list[int]]:
    tolerance = _SELECTION_EPS_H * h
    child_faces = [child["positions"][ids] for face, ids in child["faces"] if face == 2]
    selected_faces, selected_vertices = [], set()
    for sample, (face, ids) in enumerate(support["faces"]):
        if face != 3:
            continue
        vertices = support["positions"][ids]
        for child_vertices in child_faces:
            gap = child_vertices[0, 1] - vertices[0, 1]
            overlap = np.minimum(vertices[:, [0, 2]].max(0), child_vertices[:, [0, 2]].max(0)) - np.maximum(
                vertices[:, [0, 2]].min(0), child_vertices[:, [0, 2]].min(0)
            )
            if abs(gap - h / 2) <= tolerance and bool(np.all(overlap > tolerance)):
                selected_faces.append(sample)
                selected_vertices.update(ids)
                break
    if len(selected_vertices) < 3:
        raise ValueError("Missing proposed support patch")
    return sorted(selected_vertices), selected_faces


def _build_proposal(bundle: Path) -> dict:
    _verify_bundle(bundle)
    starts = json.loads((bundle / "baseline/realized_initial_states.json").read_text())
    starts = {scene["id"]: scene for scene in starts["scenes"]}
    rows = []
    for scene_id in (f"O{i:02d}" for i in range(1, 7)):
        path = bundle / "scenes" / f"{scene_id}.json"
        record = json.loads(path.read_text())
        h = float(record["scene"]["h"])
        topologies = [_body_topology(record, body) for body in range(len(record["geometry"]))]
        corner_offsets = np.cumsum([0] + [len(body["corners"]) for body in topologies], dtype=np.int64)
        sample_offsets = np.cumsum([0] + [len(body["faces"]) for body in topologies], dtype=np.int64)
        arrays = starts[scene_id]["arrays"]
        _verify_array(corner_offsets, arrays["batch.corner_off"], f"{scene_id}:corner_off")
        _verify_array(sample_offsets, arrays["batch.sample_off"], f"{scene_id}:sample_off")
        for body, topology in enumerate(topologies):
            name = f"grid[{body}].corner_lattice"
            _verify_array(topology["corners"], arrays[name], f"{scene_id}:{name}")
        for edge in record["supports"]:
            if edge["support"] == "ground":
                continue
            child, support = edge["body"], edge["support"]
            ids, samples = _patch(topologies[support], topologies[child], h)
            positions = topologies[support]["positions"][ids]
            centered = positions - positions.mean(0)
            covariance = centered.T @ centered / len(ids)
            singular = np.linalg.svd(covariance, compute_uv=False)
            if singular[1] <= 1.0e-12 * h**2:
                raise ValueError("Proposed initial patch is degenerate")
            rows.append(
                {
                    "scene": scene_id,
                    "body": child,
                    "support": support,
                    "scene_sha256": _sha256(path),
                    "initial_array_set_sha256": starts[scene_id]["array_set_sha256"],
                    "support_corner_offset": int(corner_offsets[support]),
                    "support_vertex_ids_local": ids,
                    "support_vertex_ids_global": [int(corner_offsets[support]) + vertex for vertex in ids],
                    "support_face_sample_ids_local": samples,
                    "support_face_sample_ids_global": [int(sample_offsets[support]) + sample for sample in samples],
                    "weight_per_vertex": 1.0 / len(ids),
                    "reference_center_m": positions.mean(0).tolist(),
                    "reference_covariance_singular_values_m2": singular.tolist(),
                }
            )
    if len(rows) != 10:
        raise ValueError("Expected exactly ten object interfaces")
    _verify_bundle(bundle)
    return {
        "format": "nio-rest-contact-support-patch-proposal-v1",
        "status": "proposed_requires_Anka_approval_before_scoring",
        "frozen_manifest_sha256": _MANIFEST_SHA256,
        "purpose": "Review fixed material IDs only. No simulation or benchmark score.",
        "indexing": "Zero-based; global means within one scene, in frozen batch corner/sample order.",
        "selection": (
            "All corners of exposed upward support faces with positive horizontal area overlap with an exposed "
            "downward child face at the frozen h/2 initial gap. Include each corner once; use equal weights."
        ),
        "selection_roundoff_tolerance_h": _SELECTION_EPS_H,
        "selection_uses": "Frozen JSON geometry only; no trajectories, learned output, load, or detected pairs.",
        "reference_coordinate_note": (
            "Centers and singular values here describe input geometry. Runtime fits must anchor to exact "
            "committed step-0 support coordinates, converted once to float64 SI."
        ),
        "interfaces": rows,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output", type=Path)
    output.add_argument("--check", type=Path)
    args = parser.parse_args()
    destination = args.output or args.check
    if destination.resolve().is_relative_to(args.bundle.resolve()):
        raise ValueError("The separate proposal must remain outside the frozen bundle")
    data = _build_proposal(args.bundle)
    if args.check:
        if data != json.loads(args.check.read_text()):
            raise ValueError("Proposal differs from regeneration")
        print("Verified all ten proposed patches against frozen topology and checksums.")
    else:
        with args.output.open("x") as stream:
            stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(f"Wrote unapproved proposal: {args.output}")


if __name__ == "__main__":
    _main()
