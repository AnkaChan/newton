# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ported hex constants and the frames kernel (chapter 5) against the legacy modules."""

import unittest

import torch
import warp as wp

from experiments.lido import frames as legacy_frames
from experiments.lido import hex as legacy_hex
from experiments.nio import frames, hex


def device():
    return "cuda:0" if wp.get_cuda_device_count() > 0 else "cpu"


class TestHexConstants(unittest.TestCase):
    def test_constants_equal_the_legacy_ones(self):
        for name in (
            "CORNER_OFFSETS",
            "XI_CORNERS",
            "XI_GAUSS",
            "FACE_NORMALS",
            "FACE_CORNERS",
            "GQ",
            "WEIGHTS",
            "P_MODES",
            "GAMMA",
        ):
            self.assertTrue(torch.equal(getattr(hex, name), getattr(legacy_hex, name)), name)
        self.assertEqual(hex.MODE_COUNT, legacy_hex.MODE_COUNT)

    def test_mode_maps_match_the_legacy_ones(self):
        gen = torch.Generator().manual_seed(0)
        hc, legacy_hc = hex.HexConstants.get("cpu"), legacy_hex.HexConstants.get("cpu")
        x = torch.randn(5, 8, 3, generator=gen)
        m = hex.modes(x, hc)
        self.assertTrue(torch.equal(m, legacy_hex.modes(x, legacy_hc)))
        self.assertTrue(torch.equal(hex.center_deformation(m), legacy_hex.center_deformation(m)))
        dm = torch.randn(5, 7, 3, generator=gen)
        self.assertTrue(torch.equal(hex.modes_to_gauss(dm, hc), legacy_hex.modes_to_gauss(dm, legacy_hc)))
        self.assertTrue(torch.equal(hex.gauss_deformation(x, hc), legacy_hex.gauss_deformation(x, legacy_hc)))
        dF = torch.randn(5, 8, 3, 3, generator=gen)
        self.assertTrue(torch.equal(hex.gauss_to_modes(dF, hc), legacy_hex.gauss_to_modes(dF, legacy_hc)))


class TestFrames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_frames_match_the_legacy_kernel(self):
        gen = torch.Generator().manual_seed(1)
        dev = device()
        F = torch.eye(3).expand(64, 3, 3) + 0.3 * torch.randn(64, 3, 3, generator=gen)
        F[:8] = torch.eye(3)  # tie cells: the reference frame decides
        F[8:12, :, 0] *= -1.0  # inverted cells
        R_ref = torch.linalg.qr(torch.randn(64, 3, 3, generator=gen))[0]
        R = frames.frames(F.to(dev), R_ref.to(dev))
        R_legacy = legacy_frames.frames(F.to(dev), R_ref.to(dev))
        self.assertTrue(torch.equal(R.cpu(), R_legacy.cpu()))
        self.assertFalse(R.requires_grad)
        det = torch.linalg.det(R.cpu())
        self.assertLess((det - 1.0).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
