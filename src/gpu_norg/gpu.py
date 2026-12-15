"""GPU (CuPy) matrix-free engine for the product-form restricted space.

Basis, ordering, block layout and signs match `engine.Sector` (`block = bath class x cluster class`,
row-major), so state vectors move between CPU and GPU engines unchanged. Bath hops are generated on
the fly in the CUDA gather kernel via two lookups into a 4-byte `(bath_string x orbital)` neighbour
table (`hop_index`), requiring zero stored CSR matrix.

Includes cycle-free single-space device table release (`release_space`): breaking the
`GpuEngine._sectors <-> GpuSector.eng` reference link and returning freed blocks to CuPy's memory
pool immediately whenever the active-space partition moves.
"""
from __future__ import annotations

import weakref
import numpy as np
import cupy as cp
from .space import ClusterSpace
from . import lanczos

_SRC = r'''
#include <cupy/complex.cuh>
typedef long long ll;
typedef unsigned long long ull;

__device__ __forceinline__ double cj(double x) { return x; }
__device__ __forceinline__ complex<double> cj(const complex<double>& x) { return conj(x); }
__device__ __forceinline__ double re(double x) { return x; }
__device__ __forceinline__ double re(const complex<double>& x) { return x.real(); }
__device__ __forceinline__ double im(double x) { return 0.0; }
__device__ __forceinline__ double im(const complex<double>& x) { return x.imag(); }
__device__ __forceinline__ int parb(ull s, int a) { return __popcll(s & ((1ULL << a) - 1ULL)) & 1; }
__device__ __forceinline__ bool nz(double x) { return x != 0.0; }
__device__ __forceinline__ bool nz(const complex<double>& x) { return x.real() != 0.0 || x.imag() != 0.0; }

// Index of bath string g with orbital o1 (occupied in g) emptied and o2 (empty in g) filled; -1 outside space.
__device__ __forceinline__ int hop_index(const int* __restrict__ nbr, const int nb, const int g, const int g1,
                                         const int o1, const int o2) {
    if (g1 >= 0) return nbr[(ll)g1 * nb + o2];
    const int h = nbr[(ll)g * nb + o2];
    return h < 0 ? -1 : nbr[(ll)h * nb + o1];
}

__device__ __forceinline__ int find_block(const ll* __restrict__ boff, int nblk, ll o) {
    int lo = 0, hi = nblk;
    while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (boff[mid] <= o) lo = mid; else hi = mid; }
    return lo;
}

template<typename C, typename V>
__global__ void hmul(const V* __restrict__ x, V* __restrict__ y, const int m, const ll dim,
    const int nblk, const ll* __restrict__ boff, const int* __restrict__ bnc, const int* __restrict__ bbs,
    const int* __restrict__ bcs, const ll* __restrict__ coloff, const int* __restrict__ ncq,
    const int K, const int* __restrict__ cstr, const int* __restrict__ cnb, const int* __restrict__ clab,
    const C* __restrict__ Hc,
    const int nb, const ull* __restrict__ bstr, const int* __restrict__ lrow, const int* __restrict__ nbr,
    const int* __restrict__ lstart, const int* __restrict__ lorb, const C* __restrict__ Tcb,
    const double* __restrict__ hbdiag, const int* __restrict__ blab, const int nhop, const C* __restrict__ Tbb)
{
    const ll tid = blockIdx.x * (ll)blockDim.x + threadIdx.x;
    if (tid >= dim * m) return;
    const ll o = tid / m; const int t = (int)(tid - o * m);
    const int j = find_block(boff, nblk, o);
    const int nc = bnc[j]; const ll loc = o - boff[j];
    const ll r = loc / nc; const int d = (int)(loc - r * nc);
    const int g = bbs[j] + (int)r; const int q = bcs[j] + d;
    const int c = cstr[q]; const ull b = bstr[g]; const int nq = __popc(c);
    const ll row0 = boff[j] + r * nc;
    V acc = x[tid] * hbdiag[g];
    const C* __restrict__ hc = Hc + (ll)q * (1 << K) + bcs[j];
    for (int d2 = 0; d2 < nc; ++d2) acc += hc[d2] * x[(row0 + d2) * m + t];
    if (nhop) {
        for (ull rem = b; rem; rem &= rem - 1ULL) {
            const int o1 = __ffsll((ll)rem) - 1;
            const int l = blab[o1];
            const ull mid = b & ~(1ULL << o1);
            const int g1 = nbr[(ll)g * nb + o1];
            const int p1 = parb(mid, o1);
            for (int i = lstart[l]; i < lstart[l + 1]; ++i) {
                const int o2 = lorb[i];
                if ((b >> o2) & 1ULL) continue;
                const C coef = Tbb[o1 * nb + o2];
                if (!nz(coef)) continue;
                const int g2 = hop_index(nbr, nb, g, g1, o1, o2);
                if (g2 < 0) continue;
                const V val = x[(boff[j] + (ll)lrow[g2] * nc + d) * m + t];
                if (p1 ^ parb(mid, o2)) acc -= coef * val; else acc += coef * val;
            }
        }
    }
    for (int k = 0; k < K; ++k) {
        const int q2 = cnb[q * K + k];
        const ll co = coloff[q2];
        if (co < 0) continue;
        const int nc2 = ncq[q2]; const int ck = (c >> k) & 1; const int l = clab[k];
        const int s0 = ((nq - ck) & 1) ^ parb((ull)c, k);
        for (int i = lstart[l]; i < lstart[l + 1]; ++i) {
            const int beta = lorb[i];
            if ((int)((b >> beta) & 1ULL) == ck) continue;
            const int g2 = nbr[(ll)g * nb + beta];
            if (g2 < 0) continue;
            const C tc = Tcb[k * nb + beta];
            const C coef = ck ? tc : cj(tc);
            const V val = x[(co + (ll)lrow[g2] * nc2) * m + t];
            if (s0 ^ parb(b, beta)) acc -= coef * val; else acc += coef * val;
        }
    }
    y[tid] = acc;
}

template<typename V>
__global__ void cop(const V* __restrict__ x, V* __restrict__ y, const int m, const ll dim,
    const int nblk, const ll* __restrict__ boff, const int* __restrict__ bnc, const int* __restrict__ bbs,
    const int* __restrict__ bcs, const ll* __restrict__ coloff_src, const int* __restrict__ ncq_src,
    const int K, const int* __restrict__ cstr, const int* __restrict__ cnb, const int* __restrict__ lrow,
    const int k, const int dagger)
{
    const ll tid = blockIdx.x * (ll)blockDim.x + threadIdx.x;
    if (tid >= dim * m) return;
    const ll o = tid / m; const int t = (int)(tid - o * m);
    const int j = find_block(boff, nblk, o);
    const int nc = bnc[j]; const ll loc = o - boff[j];
    const ll r = loc / nc; const int d = (int)(loc - r * nc);
    const int g = bbs[j] + (int)r; const int q = bcs[j] + d;
    const int c = cstr[q];
    V val = V(0);
    if (((c >> k) & 1) == dagger) {
        const int q2 = cnb[q * K + k];
        const ll co = coloff_src[q2];
        if (co >= 0) {
            val = x[(co + (ll)lrow[g] * ncq_src[q2]) * m + t];
            if (parb((ull)c, k)) val = -val;
        }
    }
    y[tid] = val;
}

template<typename V>
__global__ void rdm(const V* __restrict__ x, const ll nbath, const int nb, const ull* __restrict__ bstr,
    const int* __restrict__ nbr, const int* __restrict__ blab, const int* __restrict__ lstart,
    const int* __restrict__ lorb, const int* __restrict__ lrow, const int* __restrict__ cid,
    const ll* __restrict__ cls_off, const int* __restrict__ cls_nc, const int nslot,
    double* __restrict__ wr, double* __restrict__ wi)
{
    const ll tid = blockIdx.x * (ll)blockDim.x + threadIdx.x;
    if (tid >= nbath * nb) return;
    const int g = (int)(tid / nb); const int o1 = (int)(tid - (ll)g * nb);
    const ull b = bstr[g];
    if (!((b >> o1) & 1ULL)) return;
    const int ci = cid[g]; const ll off = cls_off[ci];
    if (off < 0) return;
    const int nc = cls_nc[ci];
    const V* __restrict__ p = x + off + (ll)lrow[g] * nc;
    const ull mid = b & ~(1ULL << o1);
    const int g1 = nbr[(ll)g * nb + o1];
    const int p1 = parb(mid, o1);
    const int l = blab[o1];
    const ll slot = (ll)(g % nslot) * nb * nb + (ll)o1 * nb;
    for (int i = lstart[l]; i < lstart[l + 1]; ++i) {
        const int o2 = lorb[i];
        if ((b >> o2) & 1ULL) continue;
        const int g2 = hop_index(nbr, nb, g, g1, o1, o2);
        if (g2 < 0) continue;
        const V* __restrict__ p2 = x + off + (ll)lrow[g2] * nc;
        V s = V(0);
        for (int d = 0; d < nc; ++d) s += cj(p[d]) * p2[d];
        double sr = re(s), si = im(s);
        if (p1 ^ parb(mid, o2)) { sr = -sr; si = -si; }
        atomicAdd(wr + slot + o2, sr);
        if (si != 0.0) atomicAdd(wi + slot + o2, si);
    }
}
'''

_NAME = {np.dtype(np.float64): 'double', np.dtype(np.complex128): 'complex<double> '}
_MODULE = None
THREADS = 256
RDM_SLOTS = 256
_ENGINES_BY_SPACE: dict[int, list[weakref.ReferenceType['GpuEngine']]] = {}


def _kernel(name: str, *dtypes):
    global _MODULE
    if _MODULE is None:
        exprs = [
            f'hmul<{_NAME[np.dtype(c)]},{_NAME[np.dtype(v)]}>'
            for c, v in ((np.float64, np.float64), (np.float64, np.complex128), (np.complex128, np.complex128))
        ]
        exprs += [f'{f}<{_NAME[np.dtype(v)]}>' for f in ('cop', 'rdm') for v in (np.float64, np.complex128)]
        _MODULE = cp.RawModule(code=_SRC, options=('-std=c++17',), name_expressions=exprs)
    return _MODULE.get_function(f'{name}<{",".join(_NAME[np.dtype(d)] for d in dtypes)}>')


def _grid(n: int):
    return (int((n + THREADS - 1) // THREADS),), (THREADS,)


class GpuBath:
    """Device lookup tables of a BathSpace (independent of T)."""

    def __init__(self, space):
        self.space = space
        n, nb = space.size, space.nb
        self.keys = sorted(space.classes)
        self.class_id = {key: i for i, key in enumerate(self.keys)}
        cid = np.empty(n, dtype=np.int32)
        lrow = np.empty(n, dtype=np.int32)
        for i, key in enumerate(self.keys):
            a, b = space.classes[key]
            cid[a:b] = i
            lrow[a:b] = np.arange(b - a, dtype=np.int32)
        self.cid, self.lrow = cp.asarray(cid), cp.asarray(lrow)
        self.strings = cp.asarray(space.strings)
        self._sorted = cp.asarray(space._sorted)
        self._by = cp.asarray(space._by_string.astype(np.int32))
        nbr = cp.empty((n, nb), dtype=cp.int32)
        for b in range(nb):
            pos, ok = self.index(self.strings ^ cp.uint64(1 << b))
            nbr[:, b] = cp.where(ok, pos, -1)
        self.nbr = nbr
        self.blab = cp.asarray(np.asarray(space.labels, dtype=np.int32))

    def index(self, t):
        pos = cp.minimum(cp.searchsorted(self._sorted, t), self.space.size - 1)
        return self._by[pos], self._sorted[pos] == t

    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.cid, self.lrow, self.strings, self._sorted, self._by, self.nbr, self.blab))


def release_space(space, free_pool: bool = True) -> None:
    """Drop device tables of `space` and break any GpuEngine<->GpuSector reference cycles."""
    refs = _ENGINES_BY_SPACE.pop(id(space), ())
    for ref in refs:
        eng = ref()
        if eng is not None and eng.space is space:
            eng._sectors.clear()
            eng.bath = None
    space._gpu = None
    if free_pool:
        lanczos.free_device_pool()


def gpu_bath(space) -> GpuBath:
    if getattr(space, '_gpu', None) is None:
        space._gpu = GpuBath(space)
    return space._gpu


class GpuEngine:
    """Matrix-free GPU engine for one impurity problem on one restricted BathSpace."""

    def __init__(self, problem, space):
        self.space, self.bath = space, gpu_bath(space)
        K = self.K = problem.K
        self.cl = cl = ClusterSpace(K, problem.labels[:K])
        pos = np.empty(1 << K, dtype=np.int64)
        pos[cl.order] = np.arange(1 << K)
        cnb = pos[cl.order[:, None] ^ (1 << np.arange(K))[None, :]]
        self.cstr = cp.asarray(cl.order.astype(np.int32))
        self.cnb = cp.asarray(cnb.astype(np.int32).ravel())
        lab = np.asarray(problem.labels, dtype=np.int64)
        nlab = int(lab.max(initial=0)) + 1
        self.clab = cp.asarray(lab[:K].astype(np.int32))
        blab = space.labels
        lorb = np.concatenate([np.flatnonzero(blab == l) for l in range(nlab)]).astype(np.int32)
        lstart = np.concatenate([[0], np.cumsum([(blab == l).sum() for l in range(nlab)])]).astype(np.int32)
        self.lorb, self.lstart = cp.asarray(lorb), cp.asarray(lstart)
        self._sectors = {}
        _ENGINES_BY_SPACE.setdefault(id(space), []).append(weakref.ref(self))
        self.set_problem(problem)

    def set_problem(self, problem) -> None:
        """Reload one-body matrix T and Hint onto existing structure tables."""
        K, sp = self.K, self.space
        if self.bath is None:
            self.bath = gpu_bath(sp)
        if (
            problem.K != K
            or problem.nb != sp.nb
            or not np.array_equal(sp.labels, problem.labels[K:])
            or not np.array_equal(self.cl.labels, problem.labels[:K])
        ):
            raise ValueError('problem does not match the engine (K, bath space, or labels)')
        T = problem.T
        real = np.abs(T.imag).max() < 1e-15 and np.isrealobj(problem.Hint)
        self.dtype = np.dtype(np.float64 if real else np.complex128)
        cast = (
            (lambda x: np.ascontiguousarray(np.real(x)))
            if real
            else (lambda x: np.ascontiguousarray(x, dtype=complex))
        )
        cl = self.cl
        Hc = problem.const * np.eye(1 << K, dtype=complex) + cl.sort(problem.Hint)
        for c in range(K):
            for c2 in range(K):
                if T[c, c2] != 0:
                    Hc = Hc + T[c, c2] * (cl.ann[c].T @ cl.ann[c2])
        self.Hc = cp.asarray(cast(Hc))
        self.Tcb = cp.asarray(cast(T[:K, K:]))
        Tbb = T[K:, K:]
        self.Tbb = cp.asarray(cast(Tbb).ravel())
        self.nhop = int(np.count_nonzero(Tbb - np.diag(np.diag(Tbb))))
        eps = np.diag(Tbb).real
        hb = cp.zeros(sp.size, dtype=cp.float64)
        for b in range(sp.nb):
            if eps[b] != 0:
                hb += ((self.bath.strings >> cp.uint64(b)) & cp.uint64(1)).astype(cp.float64) * float(eps[b])
        self.hbdiag = hb
        self.problem = problem
        self.p = problem

    def sector(self, N: int, R: int) -> 'GpuSector':
        key = (int(N), int(R))
        if key not in self._sectors:
            self._sectors[key] = GpuSector(self, key[0], key[1])
        return self._sectors[key]


class GpuSector:
    """Symmetry sector (N, R) on the GPU engine."""

    def __init__(self, eng: GpuEngine, N: int, R: int):
        self.eng, self.N, self.R = eng, int(N), int(R)
        cl, sp, bath = eng.cl, eng.space, eng.bath
        self.blocks, self.where = [], {}
        off = 0
        coloff = np.full(1 << eng.K, -1, dtype=np.int64)
        ncq = np.zeros(1 << eng.K, dtype=np.int32)
        cls_off = np.full(len(bath.keys), -1, dtype=np.int64)
        cls_nc = np.zeros(len(bath.keys), dtype=np.int32)
        cls_start = np.array([sp.classes[k][0] for k in bath.keys], dtype=np.int32)
        for ckey in sorted(cl.classes):
            bkey = (N - ckey[0], R ^ ckey[1])
            if bkey in sp.classes:
                a, b = cl.classes[ckey]
                nc = b - a
                nbs = sp.classes[bkey][1] - sp.classes[bkey][0]
                self.where[ckey] = len(self.blocks)
                self.blocks.append((ckey, bkey, off, nbs, nc))
                coloff[a:b] = off + np.arange(nc)
                ncq[a:b] = nc
                cls_off[bath.class_id[bkey]] = off
                cls_nc[bath.class_id[bkey]] = nc
                off += nbs * nc
        self.dim = off
        bl = self.blocks
        self.nblk = len(bl)
        self.boff = cp.asarray(np.array([x[2] for x in bl] + [off], dtype=np.int64))
        self.bnc = cp.asarray(np.array([x[4] for x in bl], dtype=np.int32))
        self.bbs = cp.asarray(np.array([sp.classes[x[1]][0] for x in bl], dtype=np.int32))
        self.bcs = cp.asarray(np.array([cl.classes[x[0]][0] for x in bl], dtype=np.int32))
        self.coloff, self.ncq = cp.asarray(coloff), cp.asarray(ncq)
        self.cls_off, self.cls_nc, self.cls_start = cp.asarray(cls_off), cp.asarray(cls_nc), cp.asarray(cls_start)
        self.matvecs = 0

    def _layout(self):
        return (np.int32(self.nblk), self.boff, self.bnc, self.bbs, self.bcs)

    def vector_dtype(self, dtype):
        return np.result_type(dtype, self.eng.dtype)

    def matmat(self, V):
        """H V for V of shape (dim,) or (dim, m)."""
        eng, bath = self.eng, self.eng.bath
        vt = self.vector_dtype(V.dtype)
        V = cp.ascontiguousarray(V, dtype=vt)
        m = 1 if V.ndim == 1 else V.shape[1]
        Y = cp.empty_like(V)
        if self.dim == 0:
            return Y
        f = _kernel('hmul', eng.dtype, vt)
        f(
            *_grid(self.dim * m),
            (
                V, Y, np.int32(m), np.int64(self.dim), *self._layout(), self.coloff, self.ncq,
                np.int32(eng.K), eng.cstr, eng.cnb, eng.clab, eng.Hc,
                np.int32(eng.space.nb), bath.strings, bath.lrow, bath.nbr, eng.lstart, eng.lorb,
                eng.Tcb, eng.hbdiag, bath.blab, np.int32(eng.nhop), eng.Tbb,
            ),
        )
        return Y

    matvec = matmat

    def split(self, v):
        return [v[off:off + nb * nc].reshape(nb, nc) for (_c, _b, off, nb, nc) in self.blocks]

    def ground(self, tol: float = 1e-12, v0=None, ncv: int = 24, nkeep: int = 4, maxrestart: int = 400):
        """Lowest eigenpair and its residual norm |H v - E v|."""
        dt = self.eng.dtype
        v0 = lanczos.start_vector(cp, self.dim, dt) if v0 is None else cp.array(v0, dtype=dt, copy=True)
        E, v, _rres, self.matvecs = lanczos.ground(
            self.matvec, v0, tol=tol, ncv=ncv, nkeep=nkeep, maxrestart=maxrestart
        )
        res = float(cp.linalg.norm(self.matvec(v) - E * v))
        return E, v, res

    def apply_cluster(self, v, k: int, dagger: bool):
        """a+_k v (dagger=True) or a_k v (dagger=False), as (dst_sector, vector)."""
        eng = self.eng
        l = int(eng.problem.labels[k])
        dst = eng.sector(self.N + (1 if dagger else -1), self.R ^ l)
        if dst.dim == 0:
            return dst, None
        v = cp.ascontiguousarray(v)
        m = 1 if v.ndim == 1 else v.shape[1]
        out = cp.empty((dst.dim,) + v.shape[1:], dtype=v.dtype)
        f = _kernel('cop', v.dtype)
        f(
            *_grid(dst.dim * m),
            (
                v, out, np.int32(m), np.int64(dst.dim), *dst._layout(), self.coloff, self.ncq,
                np.int32(eng.K), eng.cstr, eng.cnb, eng.bath.lrow, np.int32(k), np.int32(1 if dagger else 0),
            ),
        )
        return dst, out

    def bath_rdm(self, v) -> np.ndarray:
        """D[b, b'] = <v| a+_b a_b' |v> on the bath spin-orbitals (host array)."""
        eng, bath, sp = self.eng, self.eng.bath, self.eng.space
        nb = sp.nb
        v = cp.ascontiguousarray(v)
        if v.shape != (self.dim,) or v.dtype not in (np.float64, np.complex128):
            raise ValueError('bath_rdm takes one float64 or complex128 vector of the sector')
        if nb == 0:
            return np.zeros((0, 0), dtype=complex)
        nslot = int(min(sp.size, RDM_SLOTS))
        wr = cp.zeros((nslot, nb * nb), dtype=cp.float64)
        wi = cp.zeros((nslot, nb * nb), dtype=cp.float64)
        f = _kernel('rdm', v.dtype)
        f(
            *_grid(sp.size * nb),
            (
                v, np.int64(sp.size), np.int32(nb), bath.strings, bath.nbr, bath.blab, eng.lstart,
                eng.lorb, bath.lrow, bath.cid, self.cls_off, self.cls_nc, np.int32(nslot), wr, wi,
            ),
        )
        D = lanczos.host(wr.sum(axis=0)) + 1j * lanczos.host(wi.sum(axis=0))
        rn = cp.zeros(sp.size, dtype=cp.float64)
        for (_c, bkey, off, nbs, nc) in self.blocks:
            a = sp.classes[bkey][0]
            P = v[off:off + nbs * nc].reshape(nbs, nc)
            rn[a:a + nbs] = (P.real ** 2 + (P.imag ** 2 if v.dtype.kind == 'c' else 0)).sum(axis=1)
        for b in range(nb):
            occ = ((bath.strings >> cp.uint64(b)) & cp.uint64(1)).astype(cp.float64)
            D[b * nb + b] += float(occ @ rn)
        return D.reshape(nb, nb)
