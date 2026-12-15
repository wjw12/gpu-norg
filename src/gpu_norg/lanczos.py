"""Krylov solvers shared by the CPU and GPU engines (NumPy or CuPy arrays).

- `ground`: thick-restart Lanczos with two-pass full reorthogonalisation and automatic CuPy
  memory-pool defragmentation around large Krylov basis allocations.
- `block_lanczos` / `block_lanczos_depths`: block Lanczos for matrix resolvents, using
  column-wise device `vdot` and elementwise `axpy` kernels on tall-skinny GPU blocks
  (avoiding CuPy's slow tall-skinny `matmul` reduction path) and returning shallow-depth
  truncations at zero extra matrix-product cost.
- `scalar_lanczos`: three-vector Lanczos for `<u| f(H) |u>` when a block basis does not fit.
"""
from __future__ import annotations

import numpy as np

_AXPY_SCALAR = None
_AXPY_BLOCK = {}


def array_module(a):
    try:
        import cupy
        return cupy.get_array_module(a)
    except ImportError:
        return np


def host(a) -> np.ndarray:
    return a.get() if hasattr(a, 'get') else np.asarray(a)


def free_device_pool() -> None:
    """Return unused cached blocks in CuPy's default memory pool to the device allocator.

    Prevents fragmentation when large Krylov basis allocations alternate with small temporaries
    across outer natural-orbital or DMFT iterations.
    """
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass


def start_vector(xp, n: int, dtype, seed: int = 20261208):
    """Seeded pseudo-random start vector."""
    return xp.random.default_rng(seed).standard_normal(n).astype(dtype, copy=False)


def _proj(V, w):
    """V.conj() @ w for row-stacked V, without allocating a conjugated copy of V."""
    return (V @ w.conj()).conj() if np.dtype(w.dtype).kind == 'c' else V @ w


class NotConverged(RuntimeError):
    pass


def ground(matvec, v0, tol: float = 1e-12, ncv: int = 24, nkeep: int = 4, maxrestart: int = 400, chunk: int = 1 << 22):
    """Lowest eigenpair of a Hermitian operator given by `matvec` (1-D in, 1-D out).

    Stops when the Ritz residual |beta s_m| <= tol * max(1, |theta_0|) or the Krylov space is
    invariant. Returns `(theta_0, x, ritz_residual, matvecs)`.
    """
    xp = array_module(v0)
    is_gpu = xp is not np
    n = int(v0.shape[0])
    ncv = int(min(ncv, n))
    nkeep = int(max(1, min(nkeep, max(1, ncv - 2))))
    cplx = np.dtype(v0.dtype).kind == 'c'
    if is_gpu:
        free_device_pool()
    V = xp.zeros((ncv + 1, n), dtype=v0.dtype)
    V[0] = v0 / xp.linalg.norm(v0)
    T = np.zeros((ncv + 1, ncv + 1), dtype=complex if cplx else float)
    k, mv, res = 0, 0, np.inf
    try:
        for _restart in range(maxrestart):
            m, beta = ncv, 0.0
            for j in range(k, ncv):
                w = matvec(V[j])
                mv += 1
                h = _proj(V[:j + 1], w)
                w -= h @ V[:j + 1]
                h2 = _proj(V[:j + 1], w)
                w -= h2 @ V[:j + 1]
                h = host(h + h2)
                T[:j + 1, j] = h
                T[j, :j + 1] = h.conj()
                T[j, j] = h[j].real
                beta = float(xp.linalg.norm(w))
                if beta <= 1e-14 * max(1.0, float(np.abs(T[:j + 1, :j + 1]).max())):
                    m, beta = j + 1, 0.0
                    del w
                    break
                V[j + 1] = w / beta
                T[j + 1, j] = T[j, j + 1] = beta
                del w
            theta, S = np.linalg.eigh(T[:m, :m])
            res = abs(beta * S[m - 1, 0])
            if res <= tol * max(1.0, abs(theta[0])) or m < ncv:
                x = xp.asarray(S[:, 0].astype(V.dtype)) @ V[:m]
                x = x / xp.linalg.norm(x)
                return float(theta[0]), x, float(res), mv
            Y = xp.asarray(S[:, :nkeep].astype(V.dtype).T)
            for a in range(0, n, chunk):
                V[:nkeep, a:a + chunk] = Y @ V[:m, a:a + chunk]
            V[nkeep] = V[m]
            T[:] = 0
            T[np.arange(nkeep), np.arange(nkeep)] = theta[:nkeep]
            k = nkeep
        raise NotConverged(
            f'ground state not converged after {maxrestart} restarts ({mv} products), Ritz residual {res:.2e}'
        )
    finally:
        del V
        if is_gpu:
            free_device_pool()


# ---------------------------------------------------------------- tall-skinny block operations
# Below _TALL_MIN_ROWS (e.g. small full-reorthogonalisation sectors where O(steps^2) projections run),
# a single cuBLAS GEMM beats O(b^2) per-column kernel launches; above it, column-wise vdot / axpy
# avoids CuPy's slow tall-skinny matmul reduction and extra conjugated-block allocations.
_TALL_MIN_ROWS = 1 << 18


def _gram(xp, X, Y):
    """X^H Y, choosing single GEMM for short blocks and column-wise vdot for tall GPU blocks."""
    if xp is np or X.shape[0] < _TALL_MIN_ROWS:
        return X.conj().T @ Y
    dt = np.result_type(X.dtype, Y.dtype)
    m, n = X.shape[1], Y.shape[1]
    G = xp.empty((m, n), dtype=dt)
    if X is Y:
        for i in range(m):
            G[i, i] = xp.vdot(X[:, i], X[:, i])
            for j in range(i + 1, n):
                v = xp.vdot(X[:, i], X[:, j])
                G[i, j] = v
                G[j, i] = v.conj()
        return G
    for i in range(m):
        for j in range(n):
            G[i, j] = xp.vdot(X[:, i], Y[:, j])
    return G


def _block_axpy(xp, Y, X, M):
    """Y += X M in place (Y column-major on GPU), M small."""
    if xp is np:
        Y += X @ M
        return Y
    if X.dtype != Y.dtype:
        raise TypeError(f'_block_axpy: block dtypes differ ({X.dtype}, {Y.dtype})')
    if X.shape[0] < _TALL_MIN_ROWS:
        Y += X @ xp.asarray(M, dtype=Y.dtype)
        return Y
    k = _AXPY_BLOCK.get(xp)
    if k is None:
        k = _AXPY_BLOCK[xp] = xp.ElementwiseKernel('T a, T x', 'T y', 'y = y + a * x', 'gpu_norg_block_axpy')
    Mh = host(M).astype(Y.dtype)
    for j in range(Mh.shape[1]):
        y = Y[:, j]
        for i in range(Mh.shape[0]):
            if Mh[i, j] != 0:
                k(Y.dtype.type(Mh[i, j]), X[:, i], y)
    return Y


def _block_mul(xp, X, M):
    """X M as a new block (column-major on GPU)."""
    if xp is np:
        return X @ M
    if X.shape[0] < _TALL_MIN_ROWS:
        return xp.asfortranarray(X @ xp.asarray(M, dtype=X.dtype))
    Y = xp.zeros((X.shape[0], M.shape[1]), dtype=X.dtype, order='F')
    return _block_axpy(xp, Y, X, M)


def _orth_dev(xp, W, cut: float):
    """Orthonormalise columns of W = Q S; singular values <= cut are deflated.

    Well-conditioned blocks use two Cholesky passes on their Gram matrix; ill-conditioned or
    rank-deficient blocks fall back to QR + SVD of the small triangular factor.
    """
    G = host(_gram(xp, W, W))
    ev = np.linalg.eigvalsh((G + G.conj().T) / 2)
    if len(ev) > 0 and ev[0] > 1e-12 * ev[-1] and np.sqrt(max(ev[0], 0.0)) > cut:
        R = np.linalg.cholesky((G + G.conj().T) / 2).conj().T
        Q = _block_mul(xp, W, np.linalg.inv(R).astype(W.dtype))
        G2 = host(_gram(xp, Q, Q))
        R2 = np.linalg.cholesky((G2 + G2.conj().T) / 2).conj().T
        Q = _block_mul(xp, Q, np.linalg.inv(R2).astype(W.dtype))
        S = R2 @ R
        return Q, xp.asarray(S.astype(W.dtype)), np.linalg.svd(S, compute_uv=False)
    Q, R = xp.linalg.qr(W)
    U, s, Vh = np.linalg.svd(host(R))
    keep = np.flatnonzero(s > cut)
    if xp is np:
        Q = np.ascontiguousarray(Q @ U[:, keep].astype(W.dtype))
    else:
        Q = _block_mul(xp, xp.asfortranarray(Q), U[:, keep].astype(W.dtype))
    return Q, xp.asarray((s[keep, None] * Vh[keep]).astype(W.dtype)), s


def block_lanczos_depths(
    sector,
    V,
    steps: int,
    tol: float = 1e-10,
    depths=None,
    reorth: bool | None = None,
    reorth_limit: float = 4e7,
):
    """Block Lanczos from columns of V (`dim x b`), returning `{depth: (theta, X)}` and steps taken.

    Satisfies `V^H f(H) V ~= X f(theta) X^H`. Passing `V` as a one-element list `[V]` allows the
    caller to drop its reference so the start block is freed immediately after orthonormalisation.
    """
    if isinstance(V, list):
        V = V.pop()
    xp = array_module(V)
    if reorth is None:
        reorth = sector.dim * steps * V.shape[1] <= reorth_limit
    dt = sector.vector_dtype(V.dtype)
    V = xp.ascontiguousarray(V, dtype=dt) if xp is np else xp.asfortranarray(V, dtype=dt)
    s0 = np.linalg.svd(host(_gram(xp, V, V)), compute_uv=False)
    Q, S, _s = _orth_dev(xp, V, tol * float(np.sqrt(max(float(s0.max(initial=0.0)), 1e-300))))
    del V
    diag, off, basis = [], [], []
    Qp = Bp = None
    hscale = None
    is_cpu = xp is np
    if Q.shape[1] > 0:
        for _ in range(steps):
            if is_cpu:
                W = sector.matmat(np.asfortranarray(Q))
            else:
                W = xp.asfortranarray(sector.matmat(xp.ascontiguousarray(Q)))
            if Qp is not None:
                _block_axpy(xp, W, Qp, -Bp.conj().T)
            Aj = _gram(xp, Q, W)
            _block_axpy(xp, W, Q, -Aj)
            Aj = (Aj + Aj.conj().T) / 2
            diag.append(Aj)
            if hscale is None:
                hscale = max(1.0, float(np.abs(np.linalg.eigvalsh(host(Aj))).max()))
            if reorth:
                basis.append(Q)
                for Xb in basis:
                    _block_axpy(xp, W, Xb, -_gram(xp, Xb, W))
            else:
                _block_axpy(xp, W, Q, -_gram(xp, Q, W))
            Qn, Bj, _sv = _orth_dev(xp, W, tol * hscale)
            if Qn.shape[1] == 0:
                del W
                break
            off.append(Bj)
            Qp, Bp, Q = Q, Bj, Qn
            del W
    del Q, Qp
    out = {}
    S_host = host(S)
    for d in sorted(set([steps] + list(depths or []))):
        n = min(d, len(diag))
        if n == 0:
            out[d] = (np.zeros(0, dtype=float), np.zeros((S_host.shape[1], 0), dtype=complex))
            continue
        sizes = [x.shape[0] for x in diag[:n]]
        pos = np.concatenate([[0], np.cumsum(sizes)])
        diag_h = [host(diag[j]) for j in range(n)]
        off_h = [host(off[j]) for j in range(max(0, n - 1))]
        is_cplx = (
            np.iscomplexobj(S_host)
            or any(np.iscomplexobj(x) for x in diag_h)
            or any(np.iscomplexobj(x) for x in off_h)
        )
        Tm = np.zeros((pos[-1], pos[-1]), dtype=complex if is_cplx else float)
        for j in range(n):
            Tm[pos[j]:pos[j + 1], pos[j]:pos[j + 1]] = diag_h[j]
            if j + 1 < n:
                Tm[pos[j + 1]:pos[j + 2], pos[j]:pos[j + 1]] = off_h[j]
                Tm[pos[j]:pos[j + 1], pos[j + 1]:pos[j + 2]] = off_h[j].conj().T
        theta, U = np.linalg.eigh(Tm)
        out[d] = (theta, S_host.conj().T @ U[:sizes[0], :])
    return out, len(diag)


def block_lanczos(sector, V, steps: int, tol: float = 1e-10, reorth: bool | None = None, reorth_limit: float = 4e7):
    """Block Lanczos returning `(theta, X)` at `steps`."""
    out, _taken = block_lanczos_depths(sector, V, steps, tol=tol, reorth=reorth, reorth_limit=reorth_limit)
    return out[steps]


def _scalar_axpy(xp, y, a: float, x) -> None:
    global _AXPY_SCALAR
    if xp is np:
        y -= a * x
        return
    if _AXPY_SCALAR is None:
        _AXPY_SCALAR = xp.ElementwiseKernel('T x, float64 a', 'T y', 'y -= a * x', 'gpu_norg_scalar_axpy')
    _AXPY_SCALAR(x, float(a), y)


def scalar_lanczos(matvec, u, steps: int, zs=None, tol: float = 1e-13, check: int = 20):
    """Three-vector Lanczos from `u` without reorthogonalisation (`u` is consumed in place)."""
    xp = array_module(u)
    n2 = float(xp.vdot(u, u).real)
    if n2 <= 0.0:
        return np.zeros(0), np.zeros(0), True
    u /= np.sqrt(n2)
    v, vp, b = u, None, 0.0
    alpha, beta = [], []

    def ritz():
        m = len(alpha)
        T = np.diag(alpha) + np.diag(beta[:m - 1], 1) + np.diag(beta[:m - 1], -1)
        th, S = np.linalg.eigh(T)
        return th, n2 * S[0] ** 2

    g_prev, hits, converged = None, 0, False
    for j in range(steps):
        w = matvec(v)
        if vp is not None:
            _scalar_axpy(xp, w, b, vp)
        del vp
        a = float(xp.vdot(v, w).real)
        _scalar_axpy(xp, w, a, v)
        alpha.append(a)
        b = float(xp.linalg.norm(w))
        if b <= 1e-13 * max(1.0, max(abs(x) for x in alpha)):
            converged = True
            del w
            break
        beta.append(b)
        w /= b
        vp, v = v, w
        del w
        if zs is not None and (j + 1) % check == 0:
            th, wt = ritz()
            g = (wt[None, :] / (np.asarray(zs)[:, None] - th[None, :])).sum(axis=1)
            if g_prev is not None and np.abs(g - g_prev).max() <= tol * max(float(np.abs(g).max()), 1e-300):
                hits += 1
                if hits == 2:
                    converged = True
                    break
            else:
                hits = 0
            g_prev = g
    th, wt = ritz()
    return th, wt, converged
