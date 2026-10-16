# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify the frozen rest-contact inputs without running a solver.

Run before and after each future invocation. This command certifies byte
identity only. Scorer review and reference qualification are separate gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .schema import file_sha256

MANIFEST_SHA256 = "8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e"
ARCHIVE_SHA256 = "b2dd2385c65ddacc2d7a7d8b8c37b425542addfe0218590689af9b70d7a4c4de"
CHECKPOINT_SHA256 = "46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b"
SCENE_IDS = tuple(f"{family}{index:02}" for family in ("G", "O") for index in range(1, 7))
FROZEN_SOURCE_ROLES = frozenset({"frozen_definition", "frozen_input", "frozen_constructor"})


def _child(root: Path, name: str) -> Path:
    """Resolve an inventory path within its bundle."""
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"inventory path leaves root: {name}")
    return path


def verify_inventory(bundle: Path, *, expected_manifest_sha256: str) -> list[str]:
    """Check an external manifest anchor, every file, and checksum coverage."""
    bundle = Path(bundle)
    errors = []
    try:
        manifest_path = bundle / "MANIFEST.json"
        if file_sha256(manifest_path) != expected_manifest_sha256:
            return ["manifest_sha256_mismatch"]
        manifest = json.loads(manifest_path.read_text())
        expected = {"MANIFEST.json": expected_manifest_sha256}
        for entry in manifest["files"]:
            name = entry["path"]
            if name in expected:
                errors.append(f"duplicate_manifest_path:{name}")
                continue
            expected[name] = entry["sha256"]
            path = _child(bundle, name)
            if not path.is_file():
                errors.append(f"missing_file:{name}")
            elif path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
                errors.append(f"file_mismatch:{name}")
        sums = {}
        for line in (bundle / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            name = name.removeprefix("*")
            if name in sums:
                errors.append(f"duplicate_checksum_path:{name}")
            sums[name] = digest
        if sums != expected:
            errors.append("checksum_inventory_mismatch")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"inventory_unreadable:{exc}")
    return errors


def verify_origins(repo: Path, origins: dict) -> list[str]:
    """Check original input paths while allowing separate solver development."""
    errors = []
    for entry in origins["files"]:
        if entry["role"] not in FROZEN_SOURCE_ROLES:
            continue
        try:
            path = _child(repo, entry["source"])
            if file_sha256(path) != entry["sha256"]:
                errors.append(f"origin_mismatch:{entry['source']}")
        except (OSError, ValueError) as exc:
            errors.append(f"origin_unreadable:{entry['source']}:{exc}")
    return errors


def verify_frozen_inputs(bundle: Path, *, repo: Path, checkpoint: Path) -> dict:
    """Return frozen input identity and all errors; never claim qualification."""
    bundle, repo, checkpoint = Path(bundle), Path(repo), Path(checkpoint)
    errors = verify_inventory(bundle, expected_manifest_sha256=MANIFEST_SHA256)
    for path, expected, label in (
        (repo / "experiments/lido/docs/rest_on_contact_benchmark_v1_manifest.json", MANIFEST_SHA256, "local_manifest"),
        (bundle / "rest-contact-v1.zip", ARCHIVE_SHA256, "archive"),
        (checkpoint, CHECKPOINT_SHA256, "checkpoint"),
    ):
        try:
            if file_sha256(path) != expected:
                errors.append(f"{label}_sha256_mismatch")
        except OSError as exc:
            errors.append(f"{label}_unreadable:{exc}")
    if not errors:
        errors.extend(verify_origins(repo, json.loads((bundle / "origin_files.json").read_text())))
    counts = {}
    if not errors:
        protocol = json.loads((bundle / "protocol.json").read_text())
        scenes = protocol["scenes"]
        counts = {
            "scenes": len(scenes),
            "free_bodies": sum(len(scene["free_body_ids"]) for scene in scenes),
            "interfaces": sum(len(scene["expected_supports"]) for scene in scenes),
            "object_interfaces": sum(
                edge["support"] != "ground" for scene in scenes for edge in scene["expected_supports"]
            ),
        }
        if tuple(scene["id"] for scene in scenes) != SCENE_IDS:
            errors.append("scene_identity_mismatch")
        if counts != {"scenes": 12, "free_bodies": 23, "interfaces": 24, "object_interfaces": 10}:
            errors.append("cohort_count_mismatch")
    return {
        "status": "input_identity_verified" if not errors else "inputs_not_ready",
        "manifest_sha256": MANIFEST_SHA256,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "counts": counts,
        "errors": errors,
        "qualification": "not_assessed",
    }


def source_identity(repo: Path, paths: list[str]) -> dict:
    """Hash an explicit scorer or solver dependency list independently."""
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("source identity requires a nonempty unique path list")
    files = {name: file_sha256(_child(repo, name)) for name in sorted(paths)}
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"files": files, "sha256": hashlib.sha256(encoded).hexdigest()}


def main(argv=None) -> int:
    """Print an input-only audit for the named local bundle and checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    result = verify_frozen_inputs(args.bundle, repo=args.repo, checkpoint=args.checkpoint)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
