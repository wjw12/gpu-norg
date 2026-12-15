"""Restricted bath Fock space and unrestricted cluster Fock space for one Nambu species.

All 2M Nambu spin-orbitals (c_up and c+_dn) are treated as one fermion species a_k with
conserved particle number N = M + S_z and an Abelian symmetry label (XOR group). A basis
state is |c, b> = prod_{cluster, ascending} a+ prod_{bath, ascending} a+ |0>, so the space
is a Cartesian product (cluster string) x (bath string) and the occupancy constraint acts
on the bath string alone.

Bath orbital order (bit i = bath spin-orbital i): [nearly full | active | nearly empty].
A bath string is kept when holes(full) + particles(empty) <= emax. Bath strings are
unsigned 64-bit integers, supporting up to 64 bath spin-orbitals (32 spatial bath orbitals).

Clean-room implementation from published equations (He and Lu, Phys. Rev. B 89, 085108
(2014); Wang et al., arXiv:2607.13993 and arXiv:2611.39040 (2026)).
"""
from __future__ import annotations

import itertools
import numpy as np

_U1 = np.uint64(1)


def parity_below(s, a: int):
    """(-1)^(number of set bits of s below bit a), as int64 +-1 (s int64 or uint64)."""
    s = np.asarray(s)
    mask = np.asarray((1 << int(a)) - 1).astype(s.dtype)
    return 1 - 2 * (np.bitwise_count(s & mask) & 1).astype(np.int64)


def _with_bits(m: int, k: int) -> np.ndarray:
    """All m-bit strings with exactly k set bits, ascending (uint64)."""
    if k < 0 or k > m:
        return np.zeros(0, dtype=np.uint64)
    if m <= 20:
        s = np.arange(1 << m, dtype=np.uint64)
        return s[np.bitwise_count(s) == k]
    flip = k > m - k
    kk = m - k if flip else k
    if kk == 0:
        s = np.zeros(1, dtype=np.uint64)
    else:
        pos = np.array(list(itertools.combinations(range(m), kk)), dtype=np.uint64)
        s = np.bitwise_or.reduce(_U1 << pos, axis=1).astype(np.uint64)
    if flip:
        s = np.uint64((1 << m) - 1) ^ s
    return np.sort(s)


def _labels_of(s, labels) -> np.ndarray:
    s = np.asarray(s)
    L = np.zeros(len(s), dtype=np.int64)
    for a, l in enumerate(labels):
        L ^= ((s >> s.dtype.type(a)) & s.dtype.type(1)).astype(np.int64) * int(l)
    return L


def _bit(s: np.ndarray, a: int) -> np.ndarray:
    return ((s >> np.uint64(a)) & _U1).astype(bool)


def _sort_entries(r, c, s, t):
    o = np.lexsort((c, r))
    return r[o], c[o], s[o], t[o]


class BathSpace:
    """Constrained bath Fock space [nfull | nact | nempty] with holes(full) + particles(empty) <= emax."""

    def __init__(self, nfull: int, nact: int, nempty: int, emax: int, labels):
        if nfull < 0 or nact < 0 or nempty < 0 or emax < 0:
            raise ValueError('nfull, nact, nempty, and emax must be non-negative')
        nb = nfull + nact + nempty
        labels = np.asarray(labels, dtype=np.int64)
        if len(labels) != nb:
            raise ValueError('one label per bath spin-orbital is required')
        if nb > 64:
            raise ValueError('bath strings are 64-bit integers (at most 64 bath spin-orbitals)')
        if nact > 30:
            raise ValueError('the active group is enumerated in full (at most 30 spin-orbitals)')
        self.nb = nb
        self.groups = (int(nfull), int(nact), int(nempty))
        self.emax = int(emax)
        self.labels = labels
        act = np.arange(1 << nact, dtype=np.uint64) << np.uint64(nfull)
        parts = []
        for h in range(min(emax, nfull) + 1):
            F = _with_bits(nfull, nfull - h)
            for p in range(min(emax - h, nempty) + 1):
                E = _with_bits(nempty, p) << np.uint64(nfull + nact)
                parts.append((F[:, None, None] | act[None, :, None] | E[None, None, :]).ravel())
        s = np.concatenate(parts)
        n = np.bitwise_count(s).astype(np.int64)
        L = _labels_of(s, labels)
        order = np.lexsort((s, L, n))
        self.strings, self.n, self.L = s[order], n[order], L[order]
        self.size = len(s)
        stride = max(64, int(self.L.max(initial=0)) + 1)
        key = self.n * stride + self.L
        cut = np.flatnonzero(np.diff(key)) + 1
        starts = np.concatenate([[0], cut])
        stops = np.concatenate([cut, [self.size]])
        self.classes = {(int(self.n[a]), int(self.L[a])): (int(a), int(b)) for a, b in zip(starts, stops)}
        self._by_string = np.argsort(self.strings, kind='stable')
        self._sorted = self.strings[self._by_string]
        self._ann = None
        self._hop = {}
        self._gpu = None

    def index(self, t):
        """Global index of strings t and a boolean mask of those inside the space."""
        t = np.asarray(t, dtype=np.uint64)
        pos = np.minimum(np.searchsorted(self._sorted, t), self.size - 1)
        return self._by_string[pos], self._sorted[pos] == t

    def annihilators(self):
        """Entries <row| a_beta |col> = sign, as arrays (row, col, sign, beta), sorted by (row, col)."""
        if self._ann is None:
            rows, cols, sgn, beta = [], [], [], []
            s = self.strings
            for b in range(self.nb):
                src = np.flatnonzero(_bit(s, b))
                idx, ok = self.index(s[src] ^ (_U1 << np.uint64(b)))
                rows.append(idx[ok])
                cols.append(src[ok])
                sgn.append(parity_below(s[src[ok]], b))
                beta.append(np.full(ok.sum(), b, dtype=np.int64))
            if rows and sum(len(x) for x in rows) > 0:
                self._ann = _sort_entries(*map(np.concatenate, (rows, cols, sgn, beta)))
            else:
                z = np.zeros(0, dtype=np.int64)
                self._ann = (z, z, z, z)
        return self._ann

    def same_label_pairs(self):
        return [(b, b2) for b in range(self.nb) for b2 in range(self.nb)
                if b != b2 and self.labels[b] == self.labels[b2]]

    def hops(self, pairs=None):
        """Entries <row| a+_b a_b' |col> = sign for same-label (b, b') pairs, sorted by (row, col)."""
        key = None if pairs is None else tuple(sorted((int(a), int(b)) for a, b in pairs))
        if key not in self._hop:
            rows, cols, sgn, pair = [], [], [], []
            s = self.strings
            for b, b2 in (self.same_label_pairs() if key is None else key):
                if b == b2 or self.labels[b] != self.labels[b2]:
                    raise ValueError(f'pair ({b}, {b2}) is not a same-label hop')
                src = np.flatnonzero(_bit(s, b2) & ~_bit(s, b))
                mid = s[src] ^ (_U1 << np.uint64(b2))
                idx, ok = self.index(mid | (_U1 << np.uint64(b)))
                src, mid = src[ok], mid[ok]
                rows.append(idx[ok])
                cols.append(src)
                sgn.append(parity_below(s[src], b2) * parity_below(mid, b))
                pair.append(np.full(len(src), b * self.nb + b2, dtype=np.int64))
            if rows and sum(len(x) for x in rows) > 0:
                self._hop[key] = _sort_entries(*map(np.concatenate, (rows, cols, sgn, pair)))
            else:
                z = np.zeros(0, dtype=np.int64)
                self._hop[key] = (z, z, z, z)
        return self._hop[key]

    def occupations(self) -> np.ndarray:
        """Boolean (size, nb) occupation table."""
        return ((self.strings[:, None] >> np.arange(self.nb, dtype=np.uint64)[None, :]) & _U1).astype(bool)


def jw_dense(K: int):
    """Dense annihilators a_c on the 2^K occupation basis (bit c = orbital c, ascending creation order)."""
    s = np.arange(1 << K, dtype=np.int64)
    ops = []
    for c in range(K):
        A = np.zeros((1 << K, 1 << K))
        src = s[((s >> c) & 1) == 1]
        A[src ^ (1 << c), src] = parity_below(src, c)
        ops.append(A)
    return ops


class ClusterSpace:
    """All 2^K cluster strings, sorted by class (n, L)."""

    def __init__(self, K: int, labels):
        s = np.arange(1 << K, dtype=np.int64)
        n = np.bitwise_count(s).astype(np.int64)
        L = _labels_of(s, labels)
        order = np.lexsort((s, L, n))
        self.K, self.order, self.labels = int(K), order, np.asarray(labels, dtype=np.int64)
        self.n, self.L = n[order], L[order]
        stride = max(64, int(self.L.max(initial=0)) + 1)
        key = self.n * stride + self.L
        cut = np.flatnonzero(np.diff(key)) + 1
        starts = np.concatenate([[0], cut])
        stops = np.concatenate([cut, [1 << K]])
        self.classes = {(int(self.n[a]), int(self.L[a])): (int(a), int(b)) for a, b in zip(starts, stops)}
        self.ann = [A[np.ix_(order, order)] for A in jw_dense(K)]

    def sort(self, A: np.ndarray) -> np.ndarray:
        """A dense operator given in natural string order, reordered into class order."""
        return A[np.ix_(self.order, self.order)]
