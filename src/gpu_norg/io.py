"""NPZ input/output compatible with `gpu-ed`, extended to complex Nambu matrices and arbitrary ns.

An input NPZ file stores:
  - `ns`: number of cluster spatial sites
  - `nb`: number of spatial bath orbitals
  - `T`: `(2(ns+nb), 2(ns+nb))` real or complex Hermitian Nambu one-body matrix in the order
         `[cluster up, cluster down-hole, bath up, bath down-hole]`
  - `inter`: `(ns, 3)` rows `(i, i + ns + nb, U_i)` for on-site Hubbard interactions
  - `sites` (optional): `(ns, 3)` integer site coordinates
  - `bath_labels` (optional): `(nb,)` integer Abelian labels of the spatial bath orbitals
"""
from __future__ import annotations

import json
import numpy as np
from .problem import NambuProblem, PLAQUETTE_SITES, from_impurity, plaquette_c2v_rotation


def write_problem_npz(
    path,
    h_up: np.ndarray,
    h_dn: np.ndarray,
    delta: np.ndarray,
    U: np.ndarray,
    ns: int,
    sites=None,
    bath_labels=None,
) -> None:
    """Write physical-electron impurity matrices to a `gpu-ed`-compatible NPZ file."""
    h_up, h_dn, delta = np.asarray(h_up), np.asarray(h_dn), np.asarray(delta)
    U = np.asarray(U, dtype=float)
    M = h_up.shape[0]
    nb = M - ns
    up = [p if p < ns else 2 * ns + (p - ns) for p in range(M)]
    dh = [ns + p if p < ns else 2 * ns + nb + (p - ns) for p in range(M)]
    is_real = all(np.abs(np.imag(x)).max(initial=0.0) == 0 for x in (h_up, h_dn, delta))
    dt = np.float64 if is_real else np.complex128
    T = np.zeros((2 * M, 2 * M), dtype=dt)
    T[np.ix_(up, up)] = h_up.real if is_real else h_up
    T[np.ix_(dh, dh)] = (-h_dn.T).real if is_real else (-h_dn.T)
    T[np.ix_(up, dh)] = delta.real if is_real else delta
    T[np.ix_(dh, up)] = delta.T.real if is_real else delta.conj().T
    inter = np.array([[i, i + M, float(U[i])] for i in range(ns)], dtype=np.float64)
    if sites is None:
        sites = PLAQUETTE_SITES if ns == 4 else [(i, 0, 0) for i in range(ns)]
    arrays = dict(
        ns=int(ns),
        nb=int(nb),
        sites=np.asarray(sites, dtype=np.int64),
        T=T,
        inter=inter,
    )
    if bath_labels is not None:
        arrays['bath_labels'] = np.asarray(bath_labels, dtype=np.int64)
    np.savez(path, **arrays)


def read_problem_npz(
    path,
    symmetry: str = 'auto',
    hole_parity: bool = False,
) -> NambuProblem:
    """Load an NPZ impurity file (including files written by `gpu-ed`) into a `NambuProblem`.

    `symmetry` controls the cluster orbital basis for 4-site square plaquettes:
      - `'c2v'`: rotate cluster sites to the 4 C2v irreps (`labels = 0..3`)
      - `'ymirror'`: rotate to C2v orbitals and keep only the y-mirror bit (`labels >> 1`, for x-twist)
      - `'none'`: site basis (`O = I`, all labels 0)
      - `'auto'`: `'c2v'` if `ns == 4`, `bath_labels` present, and `T` is real C2v-block-diagonal;
                  `'ymirror'` if `ns == 4`, `bath_labels` present, and `T` preserves y-mirror;
                  otherwise `'none'`.
    """
    P = np.load(path)
    ns, nb = int(P['ns']), int(P['nb'])
    M = ns + nb
    T = np.asarray(P['T'])
    if T.shape != (2 * M, 2 * M):
        raise ValueError(f'expected T of shape {(2 * M, 2 * M)}, got {T.shape}')
    if np.abs(T - T.conj().T).max() > 1e-10:
        raise ValueError('Nambu matrix T in NPZ is not Hermitian')
    up = [p if p < ns else 2 * ns + (p - ns) for p in range(M)]
    dh = [ns + p if p < ns else 2 * ns + nb + (p - ns) for p in range(M)]
    h_up = T[np.ix_(up, up)]
    h_dn = -T[np.ix_(dh, dh)].T
    delta = T[np.ix_(up, dh)]
    U = np.zeros(ns, dtype=float)
    for a, b, v in np.asarray(P['inter']):
        ai, bi = int(a), int(b)
        if not (0 <= ai < ns and bi == ai + M):
            raise ValueError(f'interaction ({ai}, {bi}) is not on-site Hubbard on a cluster site')
        U[ai] += float(v)
    blab = np.asarray(P['bath_labels'], dtype=np.int64) if 'bath_labels' in P.files else None
    if blab is not None and blab.shape != (nb,):
        raise ValueError(f'expected bath_labels of shape {(nb,)}, got {blab.shape}')

    if symmetry == 'auto':
        if ns == 4 and blab is not None:
            O = plaquette_c2v_rotation(nb)
            lab4 = np.concatenate([np.arange(4, dtype=np.int64), blab])
            try:
                return from_impurity(h_up, h_dn, delta, U, ns, O=O, labels=lab4, hole_parity=hole_parity)
            except ValueError:
                try:
                    return from_impurity(h_up, h_dn, delta, U, ns, O=O, labels=lab4 >> 1, hole_parity=hole_parity)
                except ValueError:
                    pass
        symmetry = 'none'

    if symmetry == 'c2v':
        if ns != 4 or blab is None:
            raise ValueError("symmetry='c2v' requires ns == 4 and bath_labels in the NPZ file")
        O = plaquette_c2v_rotation(nb)
        lab = np.concatenate([np.arange(4, dtype=np.int64), blab])
        return from_impurity(h_up, h_dn, delta, U, ns, O=O, labels=lab, hole_parity=hole_parity)
    if symmetry == 'ymirror':
        if ns != 4 or blab is None:
            raise ValueError("symmetry='ymirror' requires ns == 4 and bath_labels in the NPZ file")
        O = plaquette_c2v_rotation(nb)
        lab = np.concatenate([np.arange(4, dtype=np.int64), blab]) >> 1
        return from_impurity(h_up, h_dn, delta, U, ns, O=O, labels=lab, hole_parity=hole_parity)
    if symmetry == 'none':
        return from_impurity(h_up, h_dn, delta, U, ns, O=None, labels=None, hole_parity=hole_parity)
    raise ValueError(f'unknown symmetry {symmetry!r}')


def write_solution_npz(path, res: dict, g_poles=None, sigma_s: dict | None = None, meta: dict | None = None) -> None:
    """Save ground-state, Green-function poles, and optional Sigma_S poles to an NPZ archive."""
    arrays: dict = dict(
        E0=float(res['E']),
        residual=float(res['residual']),
        dim=int(res['dim']),
        groups=np.asarray(res['groups'], dtype=np.int64),
        discarded=float(res['discarded']),
        occupations=np.asarray(res['occupations'], dtype=np.float64),
        iterations=int(res['iterations']),
        converged=bool(res['converged']),
        info=json.dumps(meta or {}),
    )
    if g_poles is not None:
        arrays['G_nblocks'] = len(g_poles)
        for i, (e, Y) in enumerate(g_poles):
            arrays[f'G_e{i}'] = np.asarray(e)
            arrays[f'G_Y{i}'] = np.asarray(Y)
    if sigma_s is not None:
        arrays['S_hf'] = np.asarray(sigma_s['hf'])
        arrays['S_sum_rule'] = float(sigma_s['sum_rule'])
        arrays['S_nblocks'] = len(sigma_s['poles'])
        for i, (w, Ys) in enumerate(sigma_s['poles']):
            arrays[f'S_w{i}'] = np.asarray(w)
            arrays[f'S_Y{i}'] = np.asarray(Ys)
    np.savez(path, **arrays)
