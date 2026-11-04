# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ported CSR attention (chapter 5): the torch reference against the legacy one, the Warp kernels against the
torch reference at head widths inside and across a warp (F1 of the correctness review: the backward lane race at
D = 12 and 24), repeatability of the query gradient, empty rows."""

import unittest
from unittest import mock

import torch

from experiments.lido import network as legacy_network
from experiments.nio import csr_attention as csr
from experiments.nio import network

CUDA = torch.cuda.is_available()
DEV = "cuda"


def torch_reference(module, q, k, v, edges, offsets, bias=None, add=None, code=None):
    prev = module.USE_WARP
    module.USE_WARP = False
    try:
        return module.csr_attention(q, k, v, edges, offsets, bias, add, code)
    finally:
        module.USE_WARP = prev


def random_graph(R, gen, max_len=40, device="cpu"):
    lengths = torch.randint(0, max_len + 1, (R,), generator=gen)
    lengths[::7] = 0
    offsets = torch.zeros(R + 1, dtype=torch.long)
    offsets[1:] = lengths.cumsum(0)
    E = int(offsets[-1])
    dst = torch.arange(R).repeat_interleave(lengths)
    src = torch.randint(0, R, (E,), generator=gen)
    return torch.stack([src, dst]).to(device), offsets.to(device)


def inputs(R, H, D, E, gen, use_bias, use_add, Dc=0, device="cpu"):
    q, k, v = (torch.randn(R, H, D, generator=gen).to(device).requires_grad_() for _ in range(3))
    bias = torch.randn(E, H, generator=gen).to(device).requires_grad_() if use_bias else None
    add = torch.randn(E, H, D, generator=gen).to(device).requires_grad_() if use_add else None
    code = torch.randn(E, Dc, generator=gen).to(device).requires_grad_() if Dc else None
    return q, k, v, bias, add, code


def rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()


def outputs(fn, args):
    res = fn(*args)
    return res if args[7] is not None else (res, None)


def grads(fn, args, grad_out, dagg):
    out, agg = outputs(fn, args)
    outs, douts = ((out, agg), (grad_out, dagg)) if agg is not None else ((out,), (grad_out,))
    return torch.autograd.grad(outs, [t for t in args if t is not None and t.requires_grad], douts)


class TestTorchReference(unittest.TestCase):
    """The ported torch body equals the legacy torch body (CPU)."""

    def test_matches_legacy_torch_body(self):
        gen = torch.Generator().manual_seed(0)
        for D, Dc in ((8, 10), (16, 96), (32, 96)):
            edges, offsets = random_graph(120, gen)
            q, k, v, bias, add, code = inputs(120, 3, D, edges.shape[1], gen, True, True, Dc)
            args = (q, k, v, edges, offsets, bias, add, code)
            out, agg = torch_reference(network, *args)
            ref, ref_agg = torch_reference(legacy_network, *args)
            self.assertEqual(out.shape, ref.shape)
            self.assertLess((out - ref).abs().max().item(), 1e-6)
            self.assertLess((agg - ref_agg).abs().max().item(), 1e-6)


CODE_WIDTH = {8: 10, 12: 96, 16: 96, 24: 96, 32: 96}  # edge code width per head width (10: a chunk width of 2)


@unittest.skipUnless(CUDA, "cuda")
class TestCSRAttentionWarp(unittest.TestCase):
    R, H = 300, 3

    def cases(self, widths=(8, 12, 16, 24, 32)):
        gen = torch.Generator().manual_seed(0)
        for D in widths:
            for use_bias in (False, True):
                for use_add in (False, True):
                    for use_code in (False, True):
                        edges, offsets = random_graph(self.R, gen, device=DEV)
                        Dc = CODE_WIDTH[D] if use_code else 0
                        q, k, v, bias, add, code = inputs(
                            self.R, self.H, D, edges.shape[1], gen, use_bias, use_add, Dc, device=DEV
                        )
                        yield D, use_bias, use_add, use_code, (q, k, v, edges, offsets, bias, add, code)

    def test_forward_matches_torch(self):
        for D, use_bias, use_add, use_code, args in self.cases():
            with self.subTest(D=D, bias=use_bias, add=use_add, code=use_code):
                out, agg = outputs(csr.csr_attention_warp, args)
                ref, ref_agg = outputs(lambda *a: torch_reference(network, *a), args)
                self.assertLess((out - ref).abs().max().item(), 1e-5)
                empty = (args[4][1:] == args[4][:-1]).nonzero().flatten()
                self.assertGreater(empty.numel(), 0)
                self.assertEqual(out[empty].abs().max().item(), 0.0)
                if use_code:
                    self.assertLess((agg - ref_agg).abs().max().item(), 1e-5)

    def test_gradients_match_torch_inside_and_across_a_warp(self):
        """F1: the lanes of a (row, head) group straddle two warps at D = 12 and 24; every gradient must still match."""
        gen = torch.Generator().manual_seed(1)
        for D, use_bias, use_add, use_code, args in self.cases():
            with self.subTest(D=D, bias=use_bias, add=use_add, code=use_code):
                q, _k, _v, _, _, _bias, _add, code = args
                grad_out = torch.randn(q.shape, generator=gen).to(DEV)
                dagg = torch.randn(q.shape[0], q.shape[1], code.shape[1], generator=gen).to(DEV) if use_code else None
                g_warp = grads(csr.csr_attention_warp, args, grad_out, dagg)
                args64 = [
                    None
                    if t is None
                    else t.detach().double().requires_grad_(t.requires_grad)
                    if t.is_floating_point()
                    else t
                    for t in args
                ]
                g_ref64 = grads(
                    lambda *a: torch_reference(network, *a),
                    args64,
                    grad_out.double(),
                    None if dagg is None else dagg.double(),
                )
                names = "qkv" + "b" * use_bias + "a" * use_add + "c" * use_code
                for name, gw, gr64 in zip(names, g_warp, g_ref64, strict=True):
                    self.assertLess(rel_err(gw.double(), gr64), 1e-4, f"{name} at D={D}")

    def test_query_gradient_is_repeatable_across_a_warp(self):
        """F1 regression: five backward passes at D = 24 give the same dq up to the rounding of the lane partials
        (the legacy kernel differed by 0.5 of the gradient's norm between runs and from the reference)."""
        gen = torch.Generator().manual_seed(5)
        edges, offsets = random_graph(400, gen, device=DEV)
        q, k, v, bias, _, _ = inputs(400, 2, 24, edges.shape[1], gen, True, False, 0, device=DEV)
        grad_out = torch.randn(q.shape, generator=gen).to(DEV)
        first = None
        for _ in range(5):
            out = csr.csr_attention_warp(q, k, v, edges, offsets, bias)
            (dq,) = torch.autograd.grad(out, (q,), grad_out)
            if first is None:
                first = dq.clone()
            else:
                self.assertLess(rel_err(dq, first), 1e-5)
        ref = torch_reference(network, q, k, v, edges, offsets, bias)
        (dq_ref,) = torch.autograd.grad(ref, (q,), grad_out)
        self.assertLess(rel_err(first, dq_ref), 1e-4)

    def test_empty_graph(self):
        R, H, D = 20, 2, 16
        edges = torch.zeros(2, 0, dtype=torch.long, device=DEV)
        offsets = torch.zeros(R + 1, dtype=torch.long, device=DEV)
        q, k, v = (torch.randn(R, H, D, device=DEV, requires_grad=True) for _ in range(3))
        out = csr.csr_attention_warp(q, k, v, edges, offsets)
        self.assertEqual(out.abs().max().item(), 0.0)
        out.sum().backward()
        self.assertEqual(q.grad.abs().max().item() + k.grad.abs().max().item() + v.grad.abs().max().item(), 0.0)

    def test_dispatch_uses_the_warp_path_on_cuda(self):
        """network.csr_attention on CUDA tensors goes through the kernels (the op name is the new package's): the
        Warp entry point is called once, and not at all with USE_WARP off (review round 1 of PR #11)."""
        gen = torch.Generator().manual_seed(7)
        edges, offsets = random_graph(60, gen, device=DEV)
        q, k, v, _, _, _ = inputs(60, 2, 16, edges.shape[1], gen, False, False, 0, device=DEV)
        with (
            mock.patch.object(network, "csr_attention_warp", wraps=network.csr_attention_warp) as spy,
            torch.no_grad(),
        ):
            out = network.csr_attention(q, k, v, edges, offsets)
        spy.assert_called_once()
        with torch.no_grad():
            ref = torch_reference(network, q, k, v, edges, offsets)
        self.assertLess((out - ref).abs().max().item(), 1e-5)
        self.assertTrue(hasattr(torch.ops.nio, "csr_attention"))
        with (
            mock.patch.object(network, "USE_WARP", False),
            mock.patch.object(network, "csr_attention_warp") as spy,
            torch.no_grad(),
        ):
            network.csr_attention(q, k, v, edges, offsets)
        spy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
