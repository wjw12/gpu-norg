"""CPU product-form Hamiltonian on (cluster string) x (restricted bath string) and Green-function drivers.

A sector vector is a list of dense blocks `Psi[k]` of shape `(bath class size, cluster class size)`.
With `A_c` the dense cluster annihilators and `B_c = sum_beta T[c, beta] a_beta` sparse on the bath space:

    H Psi = Psi Hc^T + Hb Psi + sum_c (-1)^{n_c} B_c (Psi a_c[src, dst]) + h.c.

Only single-factor operators are stored: `Hc` (`2^K x 2^K` dense), `Hb`, and `K` sparse matrices `B_c`
on the bath space. `gpu.py` implements the matching matrix-free CUDA engine with identical basis ordering
and signs; `cluster_green` accepts sectors from either engine.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from .space import ClusterSpace
from .lanczos import array_module, block_lanczos_depths, scalar_lanczos


class Engine:
    """CPU reference matrix-free product engine (NumPy/SciPy)."""

    def __init__(
        self,
        problem,
        space,
        xp=np,
        sparse=scipy.sparse,
        eigsh=scipy.sparse.linalg.eigsh,
        linear_operator=scipy.sparse.linalg.LinearOperator,
    ):
        self.p, self.space, self.xp, self.sparse = problem, space, xp, sparse
        self.problem = problem
        self.eigsh, self.linear_operator = eigsh, linear_operator
        K, nb, T = problem.K, problem.nb, problem.T
        if space.nb != nb or not np.array_equal(space.labels, problem.labels[K:]):
            raise ValueError('bath space does not match the problem')
        self.dtype = np.float64 if np.abs(T.imag).max() < 1e-15 and np.isrealobj(problem.Hint) else np.complex128
        cast = (lambda x: np.ascontiguousarray(x.real)) if self.dtype is np.float64 else (lambda x: x.astype(complex))
        self.cl = cl = ClusterSpace(K, problem.labels[:K])
        Hc = problem.const * np.eye(1 << K, dtype=complex) + cl.sort(problem.Hint)
        for c in range(K):
            for c2 in range(K):
                if T[c, c2] != 0:
                    Hc = Hc + T[c, c2] * (cl.ann[c].T @ cl.ann[c2])
        self._Hc = cast(Hc)
        n = space.size
        r, c, s, pair = space.hops()
        Tbb = T[K:, K:]
        Hb = scipy.sparse.csr_matrix((cast(s * Tbb.ravel()[pair]), (r, c)), shape=(n, n))
        self._Hb = (Hb + scipy.sparse.diags(space.occupations() @ np.diag(Tbb).real)).tocsr()
        r, c, s, beta = space.annihilators()
        self._B = []
        for k in range(K):
            m = space.labels[beta] == problem.labels[k]
            self._B.append(scipy.sparse.csr_matrix((cast(s[m] * T[k, K + beta[m]]), (r[m], c[m])), shape=(n, n)))
        self._cache = {}
        self._sectors = {}

    def sector(self, N: int, R: int) -> 'Sector':
        key = (int(N), int(R))
        if key not in self._sectors:
            self._sectors[key] = Sector(self, key[0], key[1])
        return self._sectors[key]

    def Hc(self, ckey):
        a, b = self.cl.classes[ckey]
        return self._get(('c', ckey), lambda: self.xp.asarray(self._Hc[a:b, a:b].T.copy()))

    def Hb(self, bkey):
        a, b = self.space.classes[bkey]
        return self._get(('b', bkey), lambda: self.sparse.csr_matrix(self._Hb[a:b, a:b]))

    def B(self, k: int, bsrc, bdst, adjoint: bool = False):
        a, b = self.space.classes[bsrc]
        a2, b2 = self.space.classes[bdst]

        def make():
            m = self._B[k][a2:b2, a:b]
            return self.sparse.csr_matrix(m.conj().T.tocsr() if adjoint else m)

        return self._get(('B', k, bsrc, bdst, adjoint), make)

    def A(self, k: int, csrc, cdst):
        """a_k[src class, dst class]: Psi_src @ A applies a+_k on the cluster index."""
        a, b = self.cl.classes[csrc]
        a2, b2 = self.cl.classes[cdst]
        return self._get(('A', k, csrc, cdst), lambda: self.xp.asarray(self.cl.ann[k][a:b, a2:b2].astype(self.dtype)))

    def _get(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]


class Sector:
    """Symmetry sector (N, R) on the CPU engine."""

    def __init__(self, eng: Engine, N: int, R: int):
        self.eng, self.N, self.R = eng, int(N), int(R)
        cl, sp, lab = eng.cl, eng.space, eng.p.labels
        self.blocks, self.where = [], {}
        off = 0
        for ckey in sorted(cl.classes):
            bkey = (N - ckey[0], R ^ ckey[1])
            if bkey in sp.classes:
                nc = cl.classes[ckey][1] - cl.classes[ckey][0]
                nbs = sp.classes[bkey][1] - sp.classes[bkey][0]
                self.where[ckey] = len(self.blocks)
                self.blocks.append((ckey, bkey, off, nbs, nc))
                off += nbs * nc
        self.dim = off
        self.terms = []
        for i, (ckey, _bkey, *_r) in enumerate(self.blocks):
            for k in range(eng.p.K):
                cdst = (ckey[0] + 1, ckey[1] ^ int(lab[k]))
                if cdst in self.where:
                    j = self.where[cdst]
                    self.terms.append((i, j, k, 1 - 2 * (ckey[0] & 1)))
        self.matvecs = 0

    def vector_dtype(self, dtype):
        return np.result_type(dtype, self.eng.dtype)

    def split(self, v):
        return [v[off:off + nb * nc].reshape(nb, nc) for (_c, _b, off, nb, nc) in self.blocks]

    def matvec(self, v):
        eng, xp = self.eng, self.eng.xp
        v = v.reshape(-1)
        out = xp.zeros(self.dim, dtype=xp.result_type(v.dtype, eng.dtype))
        P, Q = self.split(v), self.split(out)
        for i, (ckey, bkey, *_r) in enumerate(self.blocks):
            Q[i] += P[i] @ eng.Hc(ckey)
            Q[i] += eng.Hb(bkey) @ P[i]
        for i, j, k, sg in self.terms:
            ci, bi = self.blocks[i][:2]
            cj, bj = self.blocks[j][:2]
            A = eng.A(k, ci, cj)
            Q[j] += sg * (eng.B(k, bi, bj) @ (P[i] @ A))
            Q[i] += sg * (eng.B(k, bi, bj, adjoint=True) @ (P[j] @ A.T))
        self.matvecs += 1
        return out

    def matmat(self, V):
        """H V for V of shape (dim,) or (dim, m)."""
        if V.ndim == 1:
            return self.matvec(V)
        return self.eng.xp.stack([self.matvec(V[:, m]) for m in range(V.shape[1])], axis=1)

    def bath_rdm(self, v) -> np.ndarray:
        return bath_rdm(self, v)

    def ground(self, tol: float = 1e-12, v0=None, ncv: int | None = None, **_unused):
        """Lowest eigenpair and its residual norm."""
        eng, xp = self.eng, self.eng.xp
        self.matvecs = 0
        if self.dim <= 600:
            H = xp.stack([self.matvec(e) for e in xp.eye(self.dim, dtype=eng.dtype)], axis=1)
            w, V = xp.linalg.eigh(H)
            E, v = float(w[0]), V[:, 0]
        else:
            op = eng.linear_operator((self.dim, self.dim), matvec=self.matvec, dtype=eng.dtype)
            v0 = None if v0 is None else np.array(v0, copy=True)
            w, V = eng.eigsh(op, k=1, which='SA', tol=tol, v0=v0, ncv=ncv)
            E, v = float(w[0]), V[:, 0]
        res = float(xp.linalg.norm(self.matvec(v) - E * v))
        return E, v, res

    def apply_cluster(self, v, k: int, dagger: bool):
        """a+_k v (dagger=True) or a_k v (dagger=False), as (dst_sector, vector)."""
        eng, xp = self.eng, self.eng.xp
        l = int(eng.p.labels[k])
        d = 1 if dagger else -1
        dst = eng.sector(self.N + d, self.R ^ l)
        if dst.dim == 0:
            return dst, None
        out = xp.zeros(dst.dim, dtype=xp.result_type(v.dtype, eng.dtype))
        P, Q = self.split(v), dst.split(out)
        for i, (ckey, bkey, *_r) in enumerate(self.blocks):
            cdst = (ckey[0] + d, ckey[1] ^ l)
            if cdst not in dst.where:
                continue
            j = dst.where[cdst]
            assert dst.blocks[j][1] == bkey
            Q[j] += P[i] @ (eng.A(k, ckey, cdst) if dagger else eng.A(k, cdst, ckey).T)
        return dst, out


def bath_rdm(sector: Sector, v, chunk: int = 1 << 18) -> np.ndarray:
    """D[b, b'] = <v| a+_b a_b' |v> on the bath spin-orbitals (host array)."""
    eng = sector.eng
    sp = eng.space
    nb = sp.nb
    if eng.xp is not np:
        v = eng.xp.asnumpy(v)
    r, c, s, pair = sp.hops()
    occ = sp.occupations()
    D = np.zeros(nb * nb, dtype=complex)
    for (_ckey, bkey, _off, _nbs, _nc), P in zip(sector.blocks, sector.split(v)):
        a, b = sp.classes[bkey]
        D[::nb + 1] += occ[a:b].T @ (np.abs(P) ** 2).sum(axis=1)
        lo, hi = np.searchsorted(r, [a, b])
        for x in range(lo, hi, chunk):
            y = min(hi, x + chunk)
            w = np.einsum('ij,ij->i', P[r[x:y] - a].conj(), P[c[x:y] - a]) * s[x:y]
            D += np.bincount(pair[x:y], weights=w.real, minlength=nb * nb)
            if np.iscomplexobj(w):
                D += 1j * np.bincount(pair[x:y], weights=w.imag, minlength=nb * nb)
    return D.reshape(nb, nb)


def cluster_green(
    sector,
    E0: float,
    v,
    steps: int = 200,
    tol: float = 1e-10,
    method: str = 'block',
    zs=None,
    log=None,
    reorth: bool | None = None,
):
    """Lehmann poles of the Nambu cluster Green function in the site spinor `Psi = cluster_map @ a`.

    Returns a list of `(energies e, weights Y)` where:
      - `method='block'` (default, exact Gram positivity): `G(z) = sum Y diag(1/(z - e)) Y^H`
        (`Y` has shape `(K, n_poles)`). Constructs one destination sector at a time and frees the
        start block right after orthonormalisation to minimise peak device memory.
      - `method='scalar'` (low-memory fallback holding at most 5 vectors): `G(z) = sum_p W[:, :, p] / (z - e_p)`.
    """
    eng = sector.eng
    xp = array_module(v)
    p = eng.problem
    K = p.K
    cmap = p.cluster_map if p.cluster_map is not None else np.eye(K)
    if method == 'scalar':
        return _cluster_green_scalar(sector, E0, v, steps, tol, zs, log)
    if method != 'block':
        raise ValueError(f'unknown method {method!r}')
    out = []
    for dagger in (True, False):
        groups = {}
        for k in range(K):
            dst, w = sector.apply_cluster(v, k, dagger)
            hit = w is not None and float(xp.linalg.norm(w)) > 1e-14
            del w
            if hit:
                groups.setdefault((dst.N, dst.R), (dst, []))[1].append(k)
        for dst, ks in groups.values():
            W = None
            for j, k in enumerate(ks):
                _d, w = sector.apply_cluster(v, k, dagger)
                if W is None:
                    W = xp.empty((dst.dim, len(ks)), dtype=w.dtype)
                W[:, j] = w
                del w
            box = [W]
            del W
            res, _taken = block_lanczos_depths(dst, box, steps, tol=tol, reorth=reorth)
            theta, X = res[steps]
            Y = np.zeros((K, len(theta)), dtype=complex)
            Y[ks, :] = X if dagger else X.conj()
            out.append(((theta - E0) if dagger else -(theta - E0), cmap @ Y))
    return out


def _cluster_green_scalar(sector, E0: float, v, steps: int, tol: float, zs, log):
    eng = sector.eng
    xp = array_module(v)
    p = eng.problem
    K = p.K
    cmap = p.cluster_map if p.cluster_map is not None else np.eye(K)
    cplx = np.result_type(v.dtype, eng.dtype).kind == 'c'
    v = v.astype(sector.vector_dtype(v.dtype), copy=False)
    out = []
    groups = {}
    for k in range(K):
        groups.setdefault(int(p.labels[k]), []).append(k)
    for dagger in (True, False):
        zl = None if zs is None else (E0 + np.asarray(zs) if dagger else E0 - np.asarray(zs))
        for ks in groups.values():
            runs, coef = [], []

            def run(dst, u, name):
                th, wt, ok = scalar_lanczos(dst.matvec, u, steps, zl, tol)
                if log:
                    log(f'  {"particle" if dagger else "hole"} N={dst.N} R={dst.R} {name}: {len(th)} steps, converged {ok}')
                runs.append((th, wt))
                coef.append({})
                return len(runs) - 1

            diag = {}
            for k in ks:
                dst, u = sector.apply_cluster(v, k, dagger)
                if u is None or float(xp.linalg.norm(u)) <= 1e-14:
                    continue
                diag[k] = run(dst, u, f'{k}')
                del u
                coef[diag[k]][(k, k)] = 1.0
            live = sorted(diag)
            for i, a in enumerate(live):
                for b in live[i + 1:]:
                    dst, u = sector.apply_cluster(v, a, dagger)
                    u += sector.apply_cluster(v, b, dagger)[1]
                    r1 = run(dst, u, f'{a}+{b}')
                    del u
                    for r, c in ((r1, 0.5), (diag[a], -0.5), (diag[b], -0.5)):
                        coef[r][(a, b)] = coef[r].get((a, b), 0) + c
                        coef[r][(b, a)] = coef[r].get((b, a), 0) + c
                    if cplx:
                        dst, u = sector.apply_cluster(v, a, dagger)
                        u = u.astype(complex, copy=False)
                        u += 1j * sector.apply_cluster(v, b, dagger)[1]
                        r2 = run(dst, u, f'{a}+i{b}')
                        del u
                        for r, c in ((r2, 0.5), (diag[a], -0.5), (diag[b], -0.5)):
                            coef[r][(a, b)] = coef[r].get((a, b), 0) - 1j * c
                            coef[r][(b, a)] = coef[r].get((b, a), 0) + 1j * c
            if not runs:
                continue
            e = np.concatenate([th for th, _w in runs])
            W = np.zeros((K, K, len(e)), dtype=complex)
            pos = 0
            for (th, wt), cf in zip(runs, coef):
                for (a, b), c in cf.items():
                    W[a, b, pos:pos + len(th)] = c * wt
                pos += len(th)
            if not dagger:
                W = W.transpose(1, 0, 2)
            W = np.einsum('Aa,abp,Bb->ABp', cmap, W, np.conj(cmap))
            out.append(((e - E0) if dagger else -(e - E0), W))
    return out


def green_at(poles, z) -> np.ndarray:
    """Evaluate a Lehmann pole list `[(e, Y), ...]` at complex frequencies `z`."""
    z = np.atleast_1d(z)
    if not poles:
        raise ValueError('empty pole list')
    K = poles[0][1].shape[0]
    G = np.zeros((len(z), K, K), dtype=complex)
    budget = 1 << 22
    for e, Y in poles:
        if len(e) == 0:
            continue
        step = max(1, budget // max(1, len(e)))
        for start in range(0, len(z), step):
            sl = slice(start, min(len(z), start + step))
            f = 1.0 / (z[sl, None] - e[None, :])
            if Y.ndim == 3:
                G[sl] += np.einsum('abp,zp->zab', Y, f)
            else:
                G[sl] += np.einsum('ap,zp,bp->zab', Y, f, Y.conj())
    return G
