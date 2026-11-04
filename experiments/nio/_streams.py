# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The Warp stream a kernel of this package launches on: torch's current stream of the device.

``SolverNIO.step`` runs torch on Warp's own stream (the one a caller captures), so the two streams are usually the
same CUDA stream and Warp's own ``Stream`` object is returned. Otherwise a wrapper of torch's stream is built once
and kept for the process: a transient ``wp.stream_from_torch`` wrapper unregisters its CUDA stream from Warp when it
is garbage collected (``warp.Stream.__del__``), and a later ``wp.capture_begin`` on an unregistered stream fails with
"unknown stream"."""

from __future__ import annotations

import torch
import warp as wp

_WRAPPERS: dict[tuple[str, int], wp.Stream] = {}


def warp_stream(device: torch.device) -> wp.Stream:
    """The Warp stream matching ``torch.cuda.current_stream(device)`` (CUDA devices only)."""
    torch_stream = torch.cuda.current_stream(device)
    wp_device = wp.device_from_torch(device)
    own = wp.get_stream(wp_device)
    handle = int(torch_stream.cuda_stream)
    if int(own.cuda_stream) == handle:
        return own
    key = (str(wp_device), handle)
    stream = _WRAPPERS.get(key)
    if stream is None:
        stream = wp.stream_from_torch(torch_stream)
        _WRAPPERS[key] = stream
    return stream
