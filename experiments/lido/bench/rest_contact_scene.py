# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bind the reviewed scorer policy to each exact frozen NIO body cohort.

This module samples committed states; it never advances a solver. A full
benchmark driver must also validate input hashes before and after its run,
qualify the independent reference, and enforce the allocation deadline.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .rest_contact_fall import RestGroundPlane, classify_falls
from .rest_contact_inputs import MANIFEST_SHA256, verify_inventory
from .rest_contact_metrics import RestBody, RestFramePolicy, RestInterface, RestMode, RestScorer, fit_support_frame
from .rest_contact_observations import NioRestObserver
from .rest_contact_support import RestSupportPolicy, classify_support
from .schema import file_sha256

APPROVED_PROPOSAL_SHA256 = "0370f8589b75f74161cca0d70e60a98eb6303c598c24616c201655b253d4ef20"
APPROVED_PATCH_SHA256 = "48ee564a821cf7add4a955a13d5df4f04ff5b86e17d6f3629f2bff0f38097a22"


def approved_policy(docs: Path) -> tuple[dict, RestFramePolicy, RestSupportPolicy]:
    """Check the exact proposal and patch bytes approved in-session on Oct 16."""
    docs = Path(docs)
    approval = json.loads((docs / "rest_contact_scorer_approval_v1.json").read_text())
    expected = {
        "proposal_sha256": APPROVED_PROPOSAL_SHA256,
        "patch_json_sha256": APPROVED_PATCH_SHA256,
        "manifest_sha256": MANIFEST_SHA256,
    }
    if any(approval.get(key) != value for key, value in expected.items()):
        raise ValueError("scorer approval identities differ from the reviewed record")
    if file_sha256(docs / "rest_contact_scorer_proposal_v1.md") != APPROVED_PROPOSAL_SHA256:
        raise ValueError("scorer proposal differs from approved bytes")
    patch_path = docs / "rest_contact_support_patches_proposed_v1.json"
    if file_sha256(patch_path) != APPROVED_PATCH_SHA256:
        raise ValueError("support patches differ from approved bytes")
    name = "anka-approved-20261016:" + APPROVED_PROPOSAL_SHA256
    absolute = (1e-6 * 0.025) ** 2
    frame = RestFramePolicy(name, absolute, 1e-10)
    support = RestSupportPolicy(name, 1e-6 * 0.025, absolute, 1e-10, 1e-12 * 0.025**2, 1e-8)
    return json.loads(patch_path.read_text()), frame, support


def _tensor_record(value: torch.Tensor) -> dict:
    array = value.detach().cpu().contiguous().numpy()
    dtype = array.dtype.newbyteorder("<")
    canonical = np.ascontiguousarray(array.astype(dtype, copy=False))
    return {
        "shape": list(canonical.shape),
        "dtype": dtype.str,
        "nbytes": int(canonical.nbytes),
        "sha256": hashlib.sha256(canonical.tobytes(order="C")).hexdigest(),
    }


def verify_initial_batch(batch, baseline: dict) -> None:
    """Require initial tensors and behavior-setting metadata to match the freeze."""
    groups = {
        "batch": batch,
        "material": batch.material,
        "contact_scene": batch.scene,
        "hex_constants": batch.hc,
        "empty_initial_pairs": batch.pairs,
    }
    arrays = {}
    for prefix, obj in groups.items():
        arrays.update(
            {
                f"{prefix}.{name}": _tensor_record(value)
                for name, value in vars(obj).items()
                if isinstance(value, torch.Tensor)
            }
        )
    for index, grid in enumerate(batch.grids):
        for name in ("voxel_index", "corner_lattice", "free", "pinned", "exposed", "fixed_flags", "ref_corners"):
            value = getattr(grid, name)
            if value is not None:
                arrays[f"grid[{index}].{name}"] = _tensor_record(value)
    for name in ("pin_rest", "pin_group"):
        for index, value in enumerate(getattr(batch, name)):
            if value is not None:
                arrays[f"batch.{name}[{index}]"] = _tensor_record(value)
    for index, group in enumerate(batch.groups):
        arrays.update(
            {
                f"fusion_group[{index}].{name}": _tensor_record(value)
                for name, value in vars(group).items()
                if isinstance(value, torch.Tensor)
            }
        )
    for name in sorted(set(arrays) | set(baseline["arrays"])):
        if arrays.get(name) != baseline["arrays"].get(name):
            raise ValueError(f"initial state differs from freeze: {name}")
    metadata = baseline["metadata"]
    for name, value in (
        ("material_si", batch.material.si),
        ("body_contact", bool(batch.body_contact)),
        ("manipulations", batch.manipulation),
    ):
        if json.dumps(value, sort_keys=True) != json.dumps(metadata[name], sort_keys=True):
            raise ValueError(f"initial metadata differs from freeze: {name}")


class FrozenNioSceneScorer:
    """Keep exact scene identity while measuring every physical commit."""

    def __init__(self, batch, *, bundle: Path, docs: Path, scene_id: str, mode: RestMode):
        errors = verify_inventory(Path(bundle), expected_manifest_sha256=MANIFEST_SHA256)
        if errors:
            raise ValueError(f"frozen bundle mismatch: {errors}")
        protocol = json.loads((Path(bundle) / "protocol.json").read_text())
        scene = next((item for item in protocol["scenes"] if item["id"] == scene_id), None)
        if scene is None:
            raise ValueError(f"scene is not in frozen cohort: {scene_id}")
        baseline = json.loads((Path(bundle) / "baseline/realized_initial_states.json").read_text())
        initial = next(item for item in baseline["scenes"] if item["id"] == scene_id)
        verify_initial_batch(batch, initial)
        patch_data, frame_policy, self.support_policy = approved_policy(docs)
        patch_ids = {
            (item["body"], item["support"]): tuple(item["support_vertex_ids_local"])
            for item in patch_data["interfaces"]
            if item["scene"] == scene_id
        }
        self.scene_id = scene_id
        self.observer = NioRestObserver(batch)
        self.interfaces = []
        for edge in scene["expected_supports"]:
            body, support = edge["body"], edge["support"]
            self.interfaces.append(
                RestInterface(
                    f"{body}/{support}",
                    str(body),
                    None if support == "ground" else str(support),
                    () if support == "ground" else patch_ids[(body, support)],
                )
            )
        bodies = [RestBody(str(body), self.observer.masses_kg[str(body)]) for body in scene["free_body_ids"]]
        positions = {
            str(body): batch.X[begin:end].detach().double().cpu().numpy().copy() * 0.025
            for body, (begin, end) in enumerate(zip(batch.corner_off[:-1], batch.corner_off[1:], strict=True))
        }
        self.scorer = RestScorer(bodies, self.interfaces, positions, frame_policy=frame_policy, mode=mode)
        self._frame_policy = frame_policy
        self._reference_patches = {
            edge.interface_id: positions[edge.support_id][list(edge.patch_vertex_ids)].copy()
            for edge in self.interfaces
            if edge.support_id is not None
        }
        self._free_masses = {body.body_id: body.masses_kg for body in bodies}
        self._ground_planes = {
            edge.interface_id: RestGroundPlane(
                tuple(float(v) for v in batch.scene.plane_n[int(edge.body_id)].cpu()),
                float(batch.scene.plane_d[int(edge.body_id)]) * 0.025,
            )
            for edge in self.interfaces
            if edge.support_id is None
        }
        self._rejected = batch.rejected.detach().clone()
        self._diagnostics = {}
        self._attempt_records = []
        self._fall_unresolved = {}
        self._fall_events = {}

    def sample_committed(
        self,
        batch,
        step_index: int,
        *,
        query_count: int,
        fatal_query_reasons: tuple[str, ...],
        attempted_invalid_records: tuple[dict, ...],
    ):
        """Sample after exactly eight queries and before physical ``advance``.

        The driver retains every invalid attempt as a diagnostic, including a
        finite inverted trial repaired by line search. It supplies fatal query
        faults separately (rejected nonfinite queries and nonconvergence).
        Rejected nonfinite counts are also checked directly. Committed inverted
        cells always fail. No physical state is reset or filtered.
        """
        if query_count != 8:
            raise ValueError("the frozen protocol requires eight network queries per physical step")
        observation = self.observer.observe(batch)
        support = classify_support(
            observation,
            self.interfaces,
            policy=self.support_policy,
            h_m=0.025,
            gravity_m_s2=(0.0, -9.81, 0.0),
        )
        self._attempt_records.extend({**record, "physical_step": step_index} for record in attempted_invalid_records)
        invalid = list(observation.invalid_reasons) + list(fatal_query_reasons)
        frames = {}
        for edge in self.interfaces:
            if edge.support_id is None:
                continue
            try:
                fit_support_frame(
                    self._reference_patches[edge.interface_id],
                    observation.positions_m[edge.support_id][list(edge.patch_vertex_ids)],
                    policy=self._frame_policy,
                )
                frames[edge.interface_id] = True
            except (KeyError, ValueError, np.linalg.LinAlgError):
                frames[edge.interface_id] = None
        falls = classify_falls(
            observation.positions_m,
            self._free_masses,
            self.interfaces,
            support_valid=support.valid,
            frame_available=frames,
            ground_planes=self._ground_planes,
            gravity_m_s2=(0.0, -9.81, 0.0),
        )
        for body, fallen in falls.fallen.items():
            if fallen:
                invalid.append(f"confirmed_fall:{body}")
                self._fall_events.setdefault(body, step_index)
            elif fallen is None:
                self._fall_unresolved.setdefault((body, falls.reasons[body]), step_index)
        if bool((batch.rejected > self._rejected).any()):
            invalid.append("rejected_nonfinite_query")
        self._rejected = batch.rejected.detach().clone()
        for interface, reason in support.reasons.items():
            self._diagnostics.setdefault((interface, reason), step_index)
        self.scorer.add_step(step_index, observation.positions_m, support.valid, invalid_reasons=invalid)
        return {
            "physical_step": step_index,
            "com_trace_coordinates_m": {
                key: None if value is None else value.copy() for key, value in self.scorer._previous.items()
            },
            "support_valid": support.valid,
            "support_reasons": support.reasons,
            "support_location_counts": support.location_counts,
            "native_contacts": observation.contacts,
            "contact_data_complete": observation.contact_data_complete,
            "invalid_reasons": invalid,
            "fallen": falls.fallen,
            "fall_reasons": falls.reasons,
        }

    def summarize(self) -> dict:
        """Report metrics without claiming the unfinished qualification gates."""
        result = self.scorer.summarize()
        result.update(
            {
                "scene_id": self.scene_id,
                "metrics_status": result["status"],
                "status": "inputs_not_ready",
                "unresolved_prerequisites": ["reference_qualification_pending"],
                "manifest_sha256": MANIFEST_SHA256,
                "approved_patch_sha256": APPROVED_PATCH_SHA256,
                "support_diagnostics": [
                    {"interface": interface, "reason": reason, "first_step": step}
                    for (interface, reason), step in self._diagnostics.items()
                ],
                "attempted_invalid_records": list(self._attempt_records),
                "confirmed_falls": [{"body": body, "first_step": step} for body, step in self._fall_events.items()],
                "unresolved_fall_observations": [
                    {"body": body, "reason": reason, "first_step": step}
                    for (body, reason), step in self._fall_unresolved.items()
                ],
            }
        )
        return result
