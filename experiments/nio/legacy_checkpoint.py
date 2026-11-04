# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Convert a legacy checkpoint (``network_state``, ``config``, ``step_cap``; ``train.py:113-130``) into the chapter 3
format that ``VolumetricNIO(checkpoint=...)`` and the Trainer's ``init_from`` read (design chapter 5, 5.4 and 5.6).

    python -m experiments.nio.legacy_checkpoint old.pt new.pt

The saved config is expanded with the legacy defaults of ``TrainConfig`` and the fills of ``rollout.load_network``
(``rollout.py:124-135``), every dropped choice of 5.4 is refused with its reason, the inactive fields are dropped and
reported, the rest maps onto :class:`VolumetricConfig`, and the network state is adapted as the legacy
``adapt_state_dict`` did (token columns zero-padded to 23, a translation read-out of another width dropped). The
checkpoints that convert are the capless arms of 2026-10-14 and later; v8 and everything before (squash, absolute,
contact cells) do not. A converted run cannot ``resume``: the AdamW state and the epoch count have another meaning.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch
from torch import nn

from . import network
from ._legacy import INVERSION_LAMBDA_FACTOR, LEGACY_DROPPED_KEYS, legacy_config_defaults
from .trainer import NIOTrainConfig
from .volumetric import VolumetricConfig

# the fixed form of the ported network (5.4): a saved value other than these means other parameters or another
# computation, and the file is refused
FIXED = {
    "edge_module": ("a02", 'the "pair" edge module is not ported (0 of the 100 saved configs)'),
    "edge_network": (True, "the A02 update inside the layer is always on"),
    "edge_encoder_layers": (1, "the A02-lite geometry encoder is one linear 24 to edge_hidden_dim"),
    "edge_update_hidden": (96, "the A02-lite refinement MLP has hidden width 96"),
    "contact_fusion": ("add", 'the contact vector is projected and added ("add")'),
    "contact_pooling": ("meanmax", "the contact encoder pools by mean and max"),
    "learned_translation": (
        True,
        "the learned translation head is always on (the Newton and Picard targets are contact business)",
    ),
    "translation_mode": ("lognorm", 'the capped "absolute" and "scaled" read-outs are gone (R4-A3, A4)'),
    "translation_cells": ("all", "the head reads all cells (TODO 2)"),
    "target_modes": (7, "the 21-mode layout"),
}
ALLOWED = {
    "correction_direction": (("cell_norm", "global_norm"), 'the capped "squash" and "unit" forms are gone (TODO 9)'),
    "global_norm_source": (("pooled", "translation"), 'the "query_slots" source was dropped (9 of 12 rollouts)'),
    "gradient_input": (("local", "fusion"), "F20"),
}
# legacy fields that the kept forms do not read: dropped and reported
INACTIVE = (
    "max_step_size",
    "step_cap_start",
    "step_cap_ramp_epochs",
    "step_cap_gate_on_validation",
    "translation_cap_factor",
    "translation_scale_max",
    "translation_step_max",
    "translation_step_factor",
    "contact_query_slots",
    "global_norm_query_slots",
    "compile_network",
    "feature_schema_version",
)
CARRIED = {
    "hidden_dim": "hidden_dim",
    "num_heads": "num_heads",
    "edge_hidden_dim": "edge_hidden_dim",
    "contact_hidden_dim": "contact_hidden_dim",
    "num_layers": "num_layers",
    "context_window": "context_window",
    "gradient_input": "gradient_input",
    "correction_direction": "correction_direction",
    "global_norm_source": "global_norm_source",
    "cell_norm_start": "cell_norm_start",
    "global_norm_start": "global_norm_start",
    "translation_slots": "translation_slots",
    "translation_layers": "translation_layers",
    "contact_tokens_per_cell": "contact_tokens_per_cell",
}


def _legacy_fills(saved: dict, network_state: dict) -> None:
    """The fills of ``rollout.load_network`` (``rollout.py:124-135``), written out."""
    if "edge_module" not in saved:
        # a config saved before the pair edge module existed: the A02 network has edge encoder weights
        saved["edge_module"] = "a02" if any(k.startswith("edge_encoder.") for k in network_state) else "pair"
    if "translation_cells" not in saved:
        saved["translation_cells"] = "contact"  # before 2026-10-13 the head read the contact cells only
    # a config saved before 2026-10-14 22:40 UTC trained with the capped forms, the defaults of its day
    saved.setdefault("correction_direction", "squash")
    saved.setdefault("translation_mode", "absolute")


def _refuse(full: dict) -> None:
    for key, (value, reason) in FIXED.items():
        if full.get(key) != value:
            raise ValueError(f"{key} = {full.get(key)!r} cannot be converted: {reason}; the kept form is {value!r}")
    for key, (values, reason) in ALLOWED.items():
        if full.get(key) not in values:
            raise ValueError(f"{key} = {full.get(key)!r} cannot be converted: {reason}; the kept forms are {values}")
    factor = float(full.get("inversion_lambda_factor", 0.0))
    if factor != float(INVERSION_LAMBDA_FACTOR):
        raise ValueError(
            f"inversion_lambda_factor = {factor} cannot be converted: the chapter 2 objective stiffens inverted "
            f"points with the constant {INVERSION_LAMBDA_FACTOR}, and the weights were trained against another energy"
        )
    if full.get("global_norm_source") == "translation" and full.get("correction_direction") != "global_norm":
        raise ValueError('global_norm_source "translation" needs correction_direction "global_norm"')


def convert(src: str, dst: str) -> dict:
    """Read the legacy file `src`, write the chapter 3 checkpoint `dst` and return its content."""
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "network_state" not in ck or "config" not in ck:
        raise ValueError(f"{src} is not a legacy checkpoint (no network_state and config)")
    saved = dict(ck["config"])
    state = {k: v.clone() for k, v in ck["network_state"].items()}
    _legacy_fills(saved, state)
    full = {**legacy_config_defaults(), **{k: v for k, v in saved.items() if k not in LEGACY_DROPPED_KEYS}}
    _refuse(full)
    config = VolumetricConfig(**{new: full[old] for old, new in CARRIED.items()})
    owner = nn.Module()
    network.build(owner, config)
    state, missing = network.adapt_state_dict(state, owner)
    owner.load_state_dict(state, strict=True)  # the proof that the file loads by name
    dropped = {k: saved[k] for k in INACTIVE if k in saved}
    if "step_cap" in ck:
        dropped["step_cap"] = ck["step_cap"]
    dropped.update({k: saved[k] for k in saved if k in LEGACY_DROPPED_KEYS})
    not_optimizer = sorted(
        k
        for k in saved
        if k not in CARRIED
        and k not in FIXED
        and k not in ALLOWED
        and k not in dropped
        and k != "inversion_lambda_factor"
    )
    train = NIOTrainConfig(optimizer="volumetric", optimizer_options={"config": config.to_dict()})
    out = {
        "optimizer_state": {k: v.detach().cpu() for k, v in owner.state_dict().items()},
        "config": train.to_dict(),
        "epoch": 0,
        "updates_done": 0,
        "best_selection": None,
        "torch_optimizer_state": {},
        "initialized_from": {
            "source": str(src),
            "legacy_epoch": ck.get("epoch"),
            "legacy_updates_done": ck.get("updates_done"),
            "dropped": dropped,
            "missing_parameters": missing,
            "not_optimizer_keys": not_optimizer,
        },
    }
    torch.save(out, dst)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Convert a legacy NIO checkpoint to the chapter 3 format.")
    parser.add_argument("src", help="the legacy checkpoint (network_state, config, step_cap)")
    parser.add_argument("dst", help="the chapter 3 checkpoint to write")
    args = parser.parse_args(argv)
    out = convert(args.src, args.dst)
    info = out["initialized_from"]
    print(f"wrote {args.dst}")
    print("config:", json.dumps(out["config"]["optimizer_options"]["config"]))
    print("dropped:", json.dumps(info["dropped"]))
    if info["missing_parameters"]:
        print("parameters kept at their fresh init:", info["missing_parameters"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
