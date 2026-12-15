"""Independent physical-electron Jordan-Wigner reference solver (shares zero solver code with gpu_norg).

Constructs explicit Kronecker-product fermion operators in the site basis (`2^(2M)` Fock space,
restricted only by `S_z`), allowing complex hoppings and pairings. Finds the ground state by ARPACK
and evaluates the `2*ns x 2*ns` Nambu Green function by direct `GCROT(m, k)` linear solves.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


def jw_operators(nmodes: int):
    a = sp.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    Z = sp.csr_matrix(np.diag([1.0, -1.0]))
    I = sp.identity(2, format='csr')
    ops = []
    for k in range(nmodes):
        m = sp.identity(1, format='csr')
        for x in [Z] * k + [a] + [I] * (nmodes - k - 1):
            m = sp.kron(m, x, format='csr')
        ops.append(m)
    return ops


def solve_dense_reference(h_up, h_dn, delta, U, ns: int, zs):
    M = h_up.shape[0]
    N = 2 * M
    c = jw_operators(N)
    cd = [x.T.tocsr() for x in c]
    H = sp.csr_matrix((1 << N, 1 << N), dtype=complex)
    for p in range(M):
        for q in range(M):
            if h_up[p, q]:
                H = H + h_up[p, q] * (cd[p] @ c[q])
            if h_dn[p, q]:
                H = H + h_dn[p, q] * (cd[M + p] @ c[M + q])
            if delta[p, q]:
                P = cd[p] @ cd[M + q]
                H = H + delta[p, q] * P + np.conj(delta[p, q]) * P.T
    for i in range(ns):
        H = H + U[i] * (cd[i] @ c[i] @ cd[M + i] @ c[M + i])
    assert abs(H - H.conj().T).max() < 1e-12
    Sz = np.rint(
        sum(cd[k] @ c[k] for k in range(M)).diagonal()
        - sum(cd[k] @ c[k] for k in range(M, N)).diagonal()
    ).astype(int)
    sec = {S: np.flatnonzero(Sz == S) for S in (-1, 0, 1)}
    Hs = {S: H[idx][:, idx].toarray() for S, idx in sec.items()}
    w0, V0 = np.linalg.eigh(Hs[0])
    E0 = float(w0[0])
    assert w0[1] - E0 > 1e-6, 'degenerate reference ground state'
    gs = np.zeros(1 << N, dtype=complex)
    gs[sec[0]] = V0[:, 0]
    Psi = [c[i] for i in range(ns)] + [cd[M + i] for i in range(ns)]
    Psid = [x.T.tocsr() for x in Psi]
    K = 2 * ns
    P_mat = np.array([(x @ gs)[sec[1]] for x in Psid])  # (K, dim_+1)
    Q_mat = np.array([(x @ gs)[sec[-1]] for x in Psi])  # (K, dim_-1)

    wp, Vp = np.linalg.eigh(Hs[1])
    wm, Vm = np.linalg.eigh(Hs[-1])
    Ap = P_mat.conj() @ Vp   # (K, dim_+1)
    Am = Q_mat.conj() @ Vm   # (K, dim_-1)

    zs = np.asarray(zs, dtype=complex)
    G = (
        np.einsum('An,Bn,zn->zAB', Ap, Ap.conj(), 1.0 / (zs[:, None] - (wp - E0)[None, :]))
        + np.einsum('Bn,An,zn->zAB', Am, Am.conj(), 1.0 / (zs[:, None] + (wm - E0)[None, :]))
    )
    return E0, G
