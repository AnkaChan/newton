# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Weighted least-squares fusion of per-Gauss-point target increments (design chapter 5, 5.5 and 5.6; the maths of
``experiments.lido.fusion``, the solvers rebuilt on the chapter 1 tables).

K = B^T W B = I_3 (x) K_s with one scalar matrix K_s assembled from the identical cell blocks A = sum_q w_q g_q g_q^T
over the cell table; the pinned corners are removed (Dirichlet). One solver per model:

- :class:`KronChain`, when every body is a box with a Kron pin pattern (no pins, one lattice face, both faces of one
  axis; ``nio:body_kron``): on a box K_s is the Kronecker sum of the assembled 1D stiffness and mass matrices, so the
  free block is solved exactly by fast diagonalisation, every body's chain padded to the largest lattice of the model
  and run as one batched tensor chain. A free body takes the pseudo-inverse (the constant mode's inverse is 0).
- :class:`BlockSparse` otherwise: the free systems of all bodies are one block-diagonal CSR matrix (the bodies share
  no corner), a free body with its first reference corner fixed, one cuDSS factorisation per model through nvmath,
  the solve an autograd Function whose backward is the same solve. ``free`` releases the factor.
- :class:`Dense`: the dense inverse of the same system, the test reference and the CPU solver.

Every solver exposes ``fuse(dF, c_x, centroid_target)``, the corner displacement that fits the increments with a
free body's centroid completed to its target (eq. 7.21: c(x + d) = c_t exactly), and ``project_gradient(g)``, the
mode gradient Gamma^T W B K^-1 g with the adjoint of that completion, g_i - w_i sum_j g_j (w = physical mass / M),
applied first on free bodies (F2 of the correctness review, decision 77): the right-hand side then sums to zero per
body, the result does not depend on the particular solution a solver picks, and it equals autograd through ``fuse``.
"""

from __future__ import annotations

import torch

from .hex import MODE_COUNT, HexConstants

Tensor = torch.Tensor


def cell_block() -> Tensor:
    """A [8,8] = sum_q w_q g_{q,k} . g_{q,k'} for the unit hex (float64)."""
    from . import hex as hx

    return torch.einsum("q,qka,qla->kl", hx.WEIGHTS, hx.GQ, hx.GQ)


def one_d_matrices(n: int, device, dtype=torch.float64) -> tuple[Tensor, Tensor]:
    """Assembled 1D mass and stiffness matrices on n + 1 nodes of unit linear elements, [n+1, n+1]."""
    M = torch.zeros(n + 1, n + 1, dtype=dtype, device=device)
    K = torch.zeros(n + 1, n + 1, dtype=dtype, device=device)
    m = torch.tensor([[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]], dtype=dtype, device=device)
    k = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=dtype, device=device)
    idx = torch.arange(n, device=device)
    for a in range(2):
        for b in range(2):
            M.index_put_((idx + a, idx + b), m[a, b].expand(n), accumulate=True)
            K.index_put_((idx + a, idx + b), k[a, b].expand(n), accumulate=True)
    return M, K


def generalised_eigh(K: Tensor, M: Tensor) -> tuple[Tensor, Tensor]:
    """K V = M V diag(lam) with V^T M V = I (float64)."""
    L = torch.linalg.cholesky(M)
    Li = torch.linalg.inv(L)
    lam, W = torch.linalg.eigh(Li @ K @ Li.T)
    return lam, Li.T @ W


def box_pin_pattern(lattice: Tensor, pinned: Tensor, shape) -> tuple[int | None, str | None]:
    """(axis, "min" | "max" | "both") of the Kron pin pattern of one body: no pins (None, None), one lattice face or
    both faces of one axis; ValueError for any other pin set. `lattice` [P,3] int64, `pinned` [P] bool."""
    if not bool(pinned.any()):
        return None, None
    for axis in range(3):
        n = int(shape[axis])
        coord = lattice[:, axis]
        for side, values in (("min", (0,)), ("max", (n,)), ("both", (0, n))):
            face = torch.zeros_like(pinned)
            for value in values:
                face |= coord == value
            if torch.equal(face, pinned):
                return axis, side
    raise ValueError("KronChain needs a box body with no pins, one lattice face pinned or both faces of one axis")


def assemble_kept_csr(hex_corners: Tensor, kept: Tensor, dtype=torch.float32) -> tuple[Tensor, Tensor]:
    """K_s restricted to the kept corner rows, as a CSR tensor [Nf, Nf] in the order of the rows, and the rows [Nf].
    Assembled from the identical cell blocks over the whole cell table (any cell table, any pin set); bodies share no
    corner, so the matrix is block diagonal by body."""
    dev = hex_corners.device
    A = cell_block().to(device=dev, dtype=dtype)
    C = int(hex_corners.shape[0])
    N = int(kept.numel())
    rows_all = hex_corners[:, :, None].expand(C, 8, 8).reshape(-1)
    cols_all = hex_corners[:, None, :].expand(C, 8, 8).reshape(-1)
    pos = torch.full((N,), -1, dtype=torch.long, device=dev)
    rows = kept.nonzero().flatten()
    pos[rows] = torch.arange(int(rows.numel()), device=dev)
    keep = (pos[rows_all] >= 0) & (pos[cols_all] >= 0)
    Nf = int(rows.numel())
    coo = torch.sparse_coo_tensor(
        torch.stack([pos[rows_all[keep]], pos[cols_all[keep]]]), A[None].expand(C, 8, 8).reshape(-1)[keep], (Nf, Nf)
    ).coalesce()
    return coo.to_sparse_csr(), rows


class _Fusion:
    """The two operations on top of a solver's `solve` (r [N,3] -> K^-1 r [N,3], zero on the rows the solver does
    not cover). Subclasses set `self.solve`."""

    def __init__(self, hex_corners: Tensor, corner_body: Tensor, free: Tensor, mass: Tensor, hc: HexConstants):
        self.hex_corners = hex_corners
        self.corner_body = corner_body
        self.free_bodies = free
        self.body_count = int(free.numel())
        self.N = int(corner_body.numel())
        self.C = int(hex_corners.shape[0])
        self.hc = hc
        dtype = hc.Gq.dtype
        # the completion weights w_i = m_i / M of a free body's rows (physical masses, float64 sums), 0 elsewhere
        m = mass.double().masked_fill(~free[corner_body], 0.0)
        M = torch.zeros(self.body_count, dtype=torch.float64, device=m.device).index_add_(0, corner_body, m)
        self.w_free = (m / M.clamp_min(1e-300)[corner_body]).to(dtype)[:, None]  # [N,1]

    def solve(self, r: Tensor) -> Tensor:  # pragma: no cover - set by the subclass
        raise NotImplementedError

    def free(self) -> None:
        """Release solver memory outside torch's allocator (the cuDSS factor); nothing for the other solvers."""

    def _body_sum(self, v: Tensor) -> Tensor:
        return torch.zeros(self.body_count, v.shape[1], dtype=v.dtype, device=v.device).index_add_(
            0, self.corner_body, v
        )

    def rhs(self, dF: Tensor) -> Tensor:
        """B^T W dF: dF [C,8,3,3] -> [N,3]."""
        hc = self.hc
        contrib = torch.einsum("q,cqra,qka->ckr", hc.weights, dF, hc.Gq)  # [C,8,3]
        return torch.zeros(self.N, 3, dtype=dF.dtype, device=dF.device).index_add_(
            0, self.hex_corners.reshape(-1), contrib.reshape(-1, 3)
        )

    def fuse(self, dF: Tensor, c_x: Tensor | None = None, centroid_target: Tensor | None = None) -> Tensor:
        """Corner displacement [N,3] fitting the target increments dF [C,8,3,3]; pinned rows 0. With a target
        `centroid_target` [B,3] the free bodies' translation-free shape solution is completed by the rigid shift
        c_t - c_x - c(d_hat), c the mass-weighted centroid (physical masses) and `c_x` [B,3] the centroid of the
        iterate the caller computed, so that c(x + d) = c_t exactly (eq. 7.21)."""
        d = self.solve(self.rhs(dF))
        if centroid_target is not None:
            c_d = self._body_sum(self.w_free * d)
            shift = (centroid_target - c_x - c_d).masked_fill(~self.free_bodies[:, None], 0.0)
            d = d + shift[self.corner_body]
        return d

    def project_gradient(self, g: Tensor) -> Tensor:
        """Gamma^T W B K^-1 g per cell: g [N,3] (pinned rows ignored) -> [C,7,3], the mode gradient in world axes,
        with the adjoint of `fuse`'s completion applied first on the free bodies: g_i - w_i sum_j g_j."""
        g = g - self.w_free * self._body_sum(g)[self.corner_body]
        z = self.solve(g)
        hc = self.hc
        dFz = torch.einsum("ckr,qka->cqra", z[self.hex_corners], hc.Gq) * hc.weights[:, None, None]
        return torch.einsum("qij,cqi->cj", hc.Gamma, dFz.reshape(self.C, 8, 9)).reshape(self.C, MODE_COUNT, 3)


class KronChain(_Fusion):
    """Fast diagonalisation of every box body, padded to the model's largest free lattice and run as one chain
    (`fusion.py:102-194, 388-454`). The per-body free lattice is (nx + 1 | nx | nx - 1, ...) by its pin pattern;
    the padded eigenvector matrices sit in the top-left block of zero matrices, the eigenvalue sums are inf on the
    padding (their inverse 0), so the chain V (V^T r / denom) is every body's exact solve on its block."""

    def __init__(
        self,
        hex_corners: Tensor,
        corner_lattice: Tensor,
        lattice_shape: Tensor,
        pinned: Tensor,
        free: Tensor,
        corner_body: Tensor,
        mass: Tensor,
        hc: HexConstants,
    ):
        super().__init__(hex_corners, corner_body, free, mass, hc)
        dev, dtype = hc.Gq.device, hc.Gq.dtype
        B = self.body_count
        factors = []  # per body: (shape, [V per axis], denom, padded lattice coordinates of its free corners, rows)
        for b in range(B):
            rows = (corner_body == b).nonzero().flatten()
            lattice = corner_lattice[rows]
            shape = tuple(int(v) for v in lattice_shape[b])
            pin_axis, side = box_pin_pattern(lattice, pinned[rows], shape)
            if int(rows.numel()) != (shape[0] + 1) * (shape[1] + 1) * (shape[2] + 1):
                raise ValueError("KronChain needs full box bodies (nio:body_kron)")
            Vs, lams, free_shape, offset = [], [], [], []
            for axis, n in enumerate(shape):
                M, K = one_d_matrices(n, dev)
                if axis == pin_axis:
                    sl = {"min": slice(1, None), "max": slice(0, n), "both": slice(1, n)}[side]
                    lam, V = generalised_eigh(K[sl, sl], M[sl, sl])
                    free_shape.append(n - 1 if side == "both" else n)
                    offset.append(1 if side in ("min", "both") else 0)
                else:
                    lam, V = generalised_eigh(K, M)
                    free_shape.append(n + 1)
                    offset.append(0)
                Vs.append(V)
                lams.append(lam)
            lx, ly, lz = lams
            denom = lx[:, None, None] + ly[None, :, None] + lz[None, None, :]
            if pin_axis is None:
                if max(float(lx[0].abs()), float(ly[0].abs()), float(lz[0].abs())) > 1e-9:
                    raise RuntimeError("KronChain: the unpinned 1D stiffness has no zero eigenvalue")
                denom[0, 0, 0] = float("inf")
            keep = ~pinned[rows]
            padded = lattice[keep] - torch.tensor(offset, device=dev)[None, :]
            factors.append((tuple(free_shape), Vs, denom, padded, rows[keep]))
        Xm, Ym, Zm = (max(f[0][a] for f in factors) for a in range(3))
        self.shape = (Xm, Ym, Zm)
        L = Xm * Ym * Zm
        self.V = [torch.zeros(B, A, A, dtype=dtype, device=dev) for A in self.shape]
        self.Vt = [torch.zeros(B, A, A, dtype=dtype, device=dev) for A in self.shape]
        denom_all = torch.full((B, Xm, Ym, Zm), float("inf"), dtype=dtype, device=dev)
        gather = torch.full((B, Xm, Ym, Zm), -1, dtype=torch.int64, device=dev)
        for b, (shape, Vs, denom, padded, rows) in enumerate(factors):
            nx, ny, nz = shape
            for a, A in enumerate(Vs):
                self.V[a][b, : A.shape[0], : A.shape[1]] = A.to(dtype)
                self.Vt[a][b, : A.shape[1], : A.shape[0]] = A.T.to(dtype)
            denom_all[b, :nx, :ny, :nz] = denom.to(dtype)
            gather[b, padded[:, 0], padded[:, 1], padded[:, 2]] = rows
        self.denom = denom_all[..., None]  # [B,Xm,Ym,Zm,1]
        flat = gather.reshape(-1)
        self.gather = flat.masked_fill(flat < 0, self.N)  # row N of the padded source is a zero row
        scatter = torch.full((self.N + 1,), B * L, dtype=torch.int64, device=dev)  # slot B L holds zeros
        valid = flat >= 0
        scatter[flat[valid]] = torch.arange(B * L, device=dev)[valid]
        self.scatter = scatter[: self.N]

    def _axis(self, M: Tensor, T: Tensor, axis: int) -> Tensor:
        """Contract the per-body matrices M [B,A,A] with T [B,Xm,Ym,Zm,3] along a spatial axis."""
        B, X, Y, Z, c = T.shape
        if axis == 0:
            return torch.matmul(M, T.reshape(B, X, Y * Z * c)).reshape(B, X, Y, Z, c)
        if axis == 1:
            return torch.matmul(M[:, None], T.reshape(B, X, Y, Z * c)).reshape(B, X, Y, Z, c)
        return torch.matmul(M[:, None, None], T.reshape(B, X, Y, Z, c)).reshape(B, X, Y, Z, c)

    def solve(self, r: Tensor) -> Tensor:
        """K^-1 r on every body's free corners: r [N,3] -> [N,3] (pinned rows come out zero; a free body gets the
        pseudo-inverse solution)."""
        src = torch.cat([r, r.new_zeros(1, 3)])
        T = src.index_select(0, self.gather).view(len(self.denom), *self.shape, 3)
        for axis in range(3):
            T = self._axis(self.Vt[axis], T, axis)
        T = T / self.denom
        for axis in range(3):
            T = self._axis(self.V[axis], T, axis)
        out = torch.cat([T.reshape(-1, 3), T.new_zeros(1, 3)])
        return out.index_select(0, self.scatter)


def _dirichlet_rows(pinned: Tensor, free: Tensor, ref_corners: Tensor, corner_body: Tensor) -> Tensor:
    """[N] bool: the rows a Dirichlet-view solver covers: not pinned, and not the first reference corner of a free
    body (its artificially fixed node; K_ff with one fixed corner is SPD on a connected body)."""
    kept = ~pinned
    kept[ref_corners[free, 0]] = False
    return kept


class Dense(_Fusion):
    """The dense inverse of the Dirichlet-view free system (the CPU solver and the test reference)."""

    def __init__(
        self,
        hex_corners: Tensor,
        pinned: Tensor,
        free: Tensor,
        ref_corners: Tensor,
        corner_body: Tensor,
        mass: Tensor,
        hc: HexConstants,
    ):
        super().__init__(hex_corners, corner_body, free, mass, hc)
        kept = _dirichlet_rows(pinned, free, ref_corners, corner_body)
        csr, self.rows = assemble_kept_csr(hex_corners, kept, torch.float64)
        self.K_inv = torch.linalg.inv(csr.to_dense()).to(hc.Gq.dtype)

    def solve(self, r: Tensor) -> Tensor:
        sol = self.K_inv @ r.index_select(0, self.rows)
        return torch.zeros_like(r).index_copy(0, self.rows, sol)


class _SparseSolve(torch.autograd.Function):
    """Differentiable solve with a symmetric positive definite factor: the backward is the same solve."""

    @staticmethod
    def forward(ctx, rhs: Tensor, solver) -> Tensor:
        ctx.solver = solver
        return solver._solve_cols(rhs)

    @staticmethod
    def backward(ctx, grad: Tensor):
        return ctx.solver._solve_cols(grad), None


class CsrSolver:
    """cuDSS (through nvmath-python) direct factorisation of one symmetric positive definite CSR matrix, GPU only
    (`fusion.py:271-335`): planned and factorised once per right-hand-side column count, solved any number of
    times; `solve_cols` is the autograd Function above."""

    def __init__(self, csr: Tensor, device: torch.device):
        import nvmath.sparse.advanced as sa  # optional dependency: `uv pip install nvmath-python[cu12]`

        self.sa = sa
        idx = device.index if device.index is not None else torch.cuda.current_device()
        self.device = torch.device("cuda", idx)
        self._activate()
        self.csr = csr
        self.solvers: dict[int, object] = {}

    def free(self) -> None:
        """Release the cuDSS factorisations (device memory outside torch's allocator)."""
        for solver in self.solvers.values():
            try:
                solver.free()
            except Exception:
                pass
        self.solvers.clear()

    def _solver(self, ncol: int, rhs_cm: Tensor):
        if ncol not in self.solvers:
            opts = self.sa.DirectSolverOptions(sparse_system_type=self.sa.DirectSolverMatrixType.SPD)
            solver = self.sa.DirectSolver(self.csr, rhs_cm, options=opts, stream=torch.cuda.current_stream(self.device))
            try:
                solver.plan()
                solver.factorize()
            except BaseException:
                solver.free()  # nvmath's DirectSolver has no __del__: a failed set-up would keep its handles
                raise
            self.solvers[ncol] = solver
        return self.solvers[ncol]

    def _activate(self) -> None:
        """nvmath binds to the thread's current CUDA device, and autograd runs the backward on a worker thread."""
        from cuda.core import Device as _CudaDevice

        torch.cuda.set_device(self.device)
        _CudaDevice(self.device.index).set_current()

    def _solve_cols(self, rhs: Tensor) -> Tensor:
        """rhs [Nf, k] -> K^-1 rhs [Nf, k]; cuDSS wants a column-major right-hand side (strides (1, Nf), built
        explicitly: a transpose of a contiguous [k, 1] keeps row-major strides for one row)."""
        self._activate()
        n, k = rhs.shape
        rhs_cm = torch.empty((k, n), dtype=rhs.dtype, device=rhs.device).t()
        rhs_cm.copy_(rhs.detach())
        solver = self._solver(k, rhs_cm)
        solver.reset_operands(b=rhs_cm, stream=torch.cuda.current_stream(self.device))
        x = solver.solve(stream=torch.cuda.current_stream(self.device))
        return x.contiguous()

    def solve_cols(self, rhs: Tensor) -> Tensor:
        return _SparseSolve.apply(rhs, self)


class BlockSparse(_Fusion):
    """One cuDSS factorisation of the block-diagonal Dirichlet-view free system of all bodies (`fusion.py:455-505`).
    `free` releases the factor; so does `__del__`; a failed construction leaves no factor behind. A model without a
    kept row (every corner pinned) has no factor: the solve is zero."""

    def __init__(
        self,
        hex_corners: Tensor,
        pinned: Tensor,
        free: Tensor,
        ref_corners: Tensor,
        corner_body: Tensor,
        mass: Tensor,
        hc: HexConstants,
    ):
        super().__init__(hex_corners, corner_body, free, mass, hc)
        self.solver = None
        dev = hc.Gq.device
        if dev.type != "cuda":
            raise ValueError("BlockSparse needs a CUDA model (cuDSS through nvmath-python)")
        kept = _dirichlet_rows(pinned, free, ref_corners, corner_body)
        csr, self.rows = assemble_kept_csr(hex_corners, kept, hc.Gq.dtype)
        if int(self.rows.numel()):
            self.solver = CsrSolver(csr, dev)

    def free(self) -> None:
        if self.solver is not None:
            self.solver.free()

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass

    def solve(self, r: Tensor) -> Tensor:
        if self.solver is None:
            return torch.zeros_like(r)
        sol = self.solver.solve_cols(r.index_select(0, self.rows))
        return torch.zeros_like(r).index_copy(0, self.rows, sol)


def sparse_solver_available() -> bool:
    try:
        import nvmath.sparse.advanced  # noqa: F401

        return True
    except Exception:
        return False
