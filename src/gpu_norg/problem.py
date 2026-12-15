"""Impurity problem in one-species Nambu form.

H = const + sum_ij T[i,j] a+_i a_j + Hint,   orbitals 0..K-1 cluster, K..K+nb-1 bath,
with Hint a dense operator on the 2^K cluster occupation basis (bit c = cluster orbital c).
T may be complex Hermitian (e.g. Peierls gauge twist or spin-orbit coupling). Each spin-orbital
carries an Abelian XOR symmetry label; T and Hint conserve the total Nambu particle number
N = M + S_z and the XOR of occupied labels.

When anomalous pairing vanishes, `with_hole_parity` attaches an extra XOR label bit to every
down-hole spin-orbital, conserving the Z_2 parity of N_dn and forbidding particle-hole mixing
in natural-orbital rotations.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import numpy as np
from .space import jw_dense

PLAQUETTE_SITES = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
# Columns are the four C2v mirror irreps on [(0,0), (1,0), (0,1), (1,1)]:
#   label 0: (0,0)  [+ + + +]
#   label 1: (pi,0) [+ - + -]  (x-odd, bit 0)
#   label 2: (0,pi) [+ + - -]  (y-odd, bit 1)
#   label 3: (pi,pi)[+ - - +]  (xy-odd, bits 0|1)
PLAQUETTE_PAT = np.array(
    [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
    dtype=float,
).T


@dataclass
class NambuProblem:
    K: int
    T: np.ndarray
    labels: np.ndarray
    Hint: np.ndarray
    const: float = 0.0
    T_guess: np.ndarray | None = None      # quadratic Hamiltonian used only to seed orbital iteration
    cluster_map: np.ndarray | None = None  # site Nambu spinor Psi_A = sum_c cluster_map[A, c] a_c
    hole_bit: int = 0                      # extra XOR bit carried by down-hole orbitals (0 if paired)

    @property
    def nb(self) -> int:
        return int(self.T.shape[0] - self.K)

    @property
    def M(self) -> int:
        """Number of spatial orbitals (cluster + bath) when K + nb = 2M."""
        return int((self.K + self.nb) // 2)

    def check(self, tol: float = 1e-10) -> None:
        T, L = self.T, self.labels
        if np.any(L < 0):
            raise ValueError('symmetry labels must be non-negative integers')
        if np.abs(T - T.conj().T).max() > tol:
            raise ValueError('T is not Hermitian')
        bad = np.abs(T[L[:, None] != L[None, :]]).max(initial=0.0)
        if bad > tol:
            raise ValueError(f'T mixes symmetry labels (largest off-label element {bad:.3g})')
        if np.abs(self.Hint - self.Hint.conj().T).max() > tol:
            raise ValueError('Hint is not Hermitian')


def plaquette_c2v_rotation(nb: int) -> np.ndarray:
    """Orthogonal one-particle rotation O mapping the 4 plaquette sites to C2v irreps (bath untouched)."""
    O = np.eye(4 + nb, dtype=float)
    O[:4, :4] = PLAQUETTE_PAT / 2.0
    return O


def peierls_twist(h_up: np.ndarray, h_dn: np.ndarray, ax: float, ay: float = 0.0, sites=PLAQUETTE_SITES):
    """Apply Peierls gauge phases exp(i [ax (x_p - x_q) + ay (y_p - y_q)]) to cluster hoppings."""
    ns = len(sites)
    r = np.asarray(sites, dtype=float)
    phase = np.ones(h_up.shape, dtype=complex)
    arg = ax * (r[:, 0:1] - r[None, :, 0]) + ay * (r[:, 1:2] - r[None, :, 1])
    phase[:ns, :ns] = np.exp(1j * arg)
    return np.asarray(h_up, dtype=complex) * phase, np.asarray(h_dn, dtype=complex) * phase


def from_impurity(
    h_up: np.ndarray,
    h_dn: np.ndarray,
    delta: np.ndarray,
    U: np.ndarray,
    ns: int,
    O: np.ndarray | None = None,
    labels: np.ndarray | None = None,
    hole_parity: bool = False,
) -> NambuProblem:
    """Build a NambuProblem from physical-electron matrices:

        H = sum h_up[p,q] c+_p c_q + sum h_dn[p,q] d+_p d_q
            + sum (delta[p,q] c+_p d+_q + h.c.) + sum_{i < ns} U[i] n_{i,up} n_{i,dn}.

    With f_q = d+_q:
        H = Tr h_dn + (c, f)+ [[h_up, delta], [delta^H, -h_dn^T]] (c, f)
            + sum_{i < ns} U[i] c+_i c_i (1 - f+_i f_i).

    O is an optional real orthogonal one-particle rotation (old orbital, new orbital), block
    diagonal between cluster (0..ns-1) and bath (ns..M-1), applied identically to both spins;
    `labels` (length M) gives the Abelian XOR label of each rotated spatial orbital.
    """
    h_up, h_dn, delta = (np.asarray(x, dtype=complex) for x in (h_up, h_dn, delta))
    U = np.asarray(U, dtype=float)
    M = h_up.shape[0]
    O = np.eye(M) if O is None else np.asarray(O, dtype=float)
    labels = np.zeros(M, dtype=np.int64) if labels is None else np.asarray(labels, dtype=np.int64)
    if len(labels) != M:
        raise ValueError(f'expected {M} spatial orbital labels, got {len(labels)}')
    if np.abs(O[:ns, ns:]).max(initial=0) > 1e-14 or np.abs(O[ns:, :ns]).max(initial=0) > 1e-14:
        raise ValueError('O must not mix cluster and bath orbitals')
    if np.abs(O.T @ O - np.eye(M)).max() > 1e-12:
        raise ValueError('O must be orthogonal')
    hu, hd, D = O.T @ h_up @ O, O.T @ h_dn @ O, O.T @ delta @ O
    T2 = np.block([[hu, D], [D.conj().T, -hd.T]])
    idx = np.concatenate([np.arange(ns), M + np.arange(ns), np.arange(ns, M), M + np.arange(ns, M)])
    T = T2[np.ix_(idx, idx)]
    lab = labels[idx % M].astype(np.int64)
    K = 2 * ns
    a = jw_dense(K)
    cmap = np.zeros((K, K), dtype=float)
    cmap[:ns, :ns] = O[:ns, :ns]
    cmap[ns:, ns:] = O[:ns, :ns]
    site = [sum(cmap[A, c] * a[c] for c in range(K)) for A in range(K)]
    Hint = np.zeros((1 << K, 1 << K), dtype=float)
    eye = np.eye(1 << K)
    for i in range(ns):
        Hint += float(U[i]) * (site[i].T @ site[i]) @ (eye - site[ns + i].T @ site[ns + i])
    Tg = T.copy()
    for A in range(K):
        v = cmap[A, :]
        Tg[:K, :K] += (0.5 if A < ns else -0.5) * float(U[A % ns]) * np.outer(v, v)
    p = NambuProblem(K, T, lab, Hint, float(np.trace(h_dn).real), Tg, cmap, hole_bit=0)
    if hole_parity:
        p = with_hole_parity(p)
    else:
        p.check()
    return p


def from_orbitals(T2: np.ndarray, labels: np.ndarray, U: np.ndarray, cmap: np.ndarray, const: float = 0.0) -> NambuProblem:
    """NambuProblem given directly in a symmetry-orbital gauge.

    T2: (2M, 2M) Hermitian Nambu matrix in the order [up orbitals 0..M-1, down-hole orbitals 0..M-1],
    cluster orbitals first in each half. labels: one per spatial orbital (length M).
    cmap: (2 ns, 2 ns) unitary matrix mapping orbital spinors a_c to site spinors Psi_A.
    const: scalar offset (e.g. Tr h_dn if omitted from T2; defaults to 0.0).
    """
    T2 = np.asarray(T2, dtype=complex)
    cmap = np.asarray(cmap, dtype=complex)
    U = np.asarray(U, dtype=float)
    M = T2.shape[0] // 2
    K = cmap.shape[0]
    if cmap.shape != (K, K) or np.abs(cmap.conj().T @ cmap - np.eye(K)).max(initial=0.0) > 1e-12:
        raise ValueError('cmap must be a unitary (2*ns, 2*ns) matrix')
    ns = K // 2
    labels = np.asarray(labels, dtype=np.int64)
    idx = np.concatenate([np.arange(ns), M + np.arange(ns), np.arange(ns, M), M + np.arange(ns, M)])
    T = T2[np.ix_(idx, idx)]
    lab = labels[idx % M]
    a = jw_dense(K)
    site = [sum(cmap[A, c] * a[c] for c in range(K)) for A in range(K)]
    Hint = np.zeros((1 << K, 1 << K), dtype=complex)
    eye = np.eye(1 << K)
    for i in range(ns):
        nu = site[i].conj().T @ site[i]
        nf = site[ns + i].conj().T @ site[ns + i]
        Hint += float(U[i]) * (nu @ (eye - nf))
    if np.abs(Hint.imag).max() < 1e-14:
        Hint = np.ascontiguousarray(Hint.real)
    Tg = T.copy()
    for A in range(K):
        v = cmap[A, :]
        Tg[:K, :K] += (0.5 if A < ns else -0.5) * float(U[A % ns]) * np.outer(v.conj(), v)
    p = NambuProblem(K, T, lab, Hint, float(const), Tg, cmap, hole_bit=0)
    p.check()
    return p


def with_hole_parity(problem: NambuProblem, hole_bit: int | None = None, tol: float = 1e-12) -> NambuProblem:
    """Attach an extra Abelian XOR bit to every down-hole Nambu orbital when pairing vanishes.

    Requires the input spin-orbitals to be in the canonical order
    [cluster up (ns), cluster down-hole (ns), bath up (nb_spatial), bath down-hole (nb_spatial)].
    The resulting symmetry enforces Z_2 conservation of N_dn mod 2 and prevents natural-orbital
    rotations from mixing particle and hole bath orbitals, making the anomalous Green function
    identically zero. Note that down-hole occupation is N_f = M - N_dn, so a state with N_dn down
    electrons carries `problem.hole_bit` in its total sector label `R` whenever `(M - N_dn)` is odd.
    """
    if problem.hole_bit != 0:
        if hole_bit is not None and int(hole_bit) != problem.hole_bit:
            raise ValueError(f'problem already carries hole_bit={problem.hole_bit}')
        return copy.copy(problem)
    K, nb = problem.K, problem.nb
    if K % 2 != 0 or nb % 2 != 0:
        raise ValueError('with_hole_parity requires paired up / down-hole orbital counts')
    ns, nbs = K // 2, nb // 2
    up = np.r_[np.arange(ns), K + np.arange(nbs)]
    dh = np.r_[ns + np.arange(ns), K + nbs + np.arange(nbs)]
    anom = float(np.abs(problem.T[np.ix_(up, dh)]).max(initial=0.0))
    if anom > tol:
        raise ValueError(f'cannot enable hole parity: largest anomalous matrix element is {anom:.3g} > {tol:.3g}')
    if hole_bit is None:
        max_lab = int(problem.labels.max(initial=0))
        hole_bit = 1 << max(2, int(max_lab).bit_length())
    q = copy.copy(problem)
    T = problem.T.copy()
    T[np.ix_(up, dh)] = 0.0
    T[np.ix_(dh, up)] = 0.0
    q.T = T
    if problem.T_guess is not None:
        Tg = problem.T_guess.copy()
        Tg[np.ix_(up, dh)] = 0.0
        Tg[np.ix_(dh, up)] = 0.0
        q.T_guess = Tg
    lab = problem.labels.copy()
    lab[dh] |= int(hole_bit)
    q.labels = lab
    q.hole_bit = int(hole_bit)
    q.check(tol=tol)
    return q
