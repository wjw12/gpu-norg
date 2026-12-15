"""Analytically prescribed paired (or normal) one-band 2x2 plaquette benchmark problems.

Matches `gpu-ed`'s `examples/prescribed_plaquette.py` and `examples/bath_convergence.py` exactly
at 8, 10, 12, 13, and 14 spatial bath orbitals, and extends smoothly to 16, 20, and 24+ spatial
bath orbitals (`nodes=(4,4,4,4)`, `(4,6,6,4)`, `(6,6,6,6)`), complex Peierls gauge twists `twist_ax`,
and unpaired normal-state (`pairing=False`, `hole_parity=True`) sectors.

Model (synthetic test Hamiltonian, not a material fit):
  - 2x2 square plaquette (`U/t = 8`, `mu/t = 2`, `t = 1`, `t' = -0.3`)
  - Four C2v mirror irreps `(px, py)` in `[(0,0), (0,1), (1,0), (1,1)]`, solver label `px | (py << 1)`
  - In irrep `k`, an `n_k`-point Gauss-Legendre rule on `[-sqrt(3), sqrt(3)] t` gives `n_k` spatial
    bath orbitals with normal coupling `0.4 * sqrt(2 w_j) * pattern_k` and d-wave pairing source
    `(py - px) * (0.07 + 0.03 e_j) * sqrt(2 w_j) * pattern_k`.
"""
from __future__ import annotations

import numpy as np
from gpu_norg.problem import (
    PLAQUETTE_SITES,
    NambuProblem,
    from_impurity,
    peierls_twist,
    plaquette_c2v_rotation,
)

SITES = PLAQUETTE_SITES
IRREPS = [(0, 0), (0, 1), (1, 0), (1, 1)]
_EXTRA = [(0.41, 0.23), (-0.63, 0.19), (0.77, 0.17), (-0.92, 0.13)]


def raw_plaquette_matrices(
    nodes=3,
    extra: int = 0,
    U: float = 8.0,
    antinodal: bool = False,
    pairing: bool = True,
    twist_ax: float = 0.0,
):
    """Return `(h_up, h_dn, delta, U_vec, bath_labels)` in the site/star basis.

    `nodes` may be an integer `n` (giving `(n, n, n, n)` across the four C2v irreps, `4n` spatial
    bath orbitals) or a 4-tuple `(n_00, n_0pi, n_pi0, n_pipi)` matching `bath_convergence.py`.
    """
    if isinstance(nodes, int):
        node_tuple = (nodes, nodes, nodes, nodes)
    else:
        node_tuple = tuple(int(x) for x in nodes)
        if len(node_tuple) != 4 or min(node_tuple) < 1:
            raise ValueError('nodes must be a positive int or 4-tuple of positive ints')
    if not 0 <= extra <= len(_EXTRA):
        raise ValueError(f'need 0 <= extra <= {len(_EXTRA)}')

    nb = sum(node_tuple) + extra + (2 if antinodal else 0)
    M = 4 + nb
    h = np.zeros((M, M), dtype=float)
    pair = np.zeros((M, M), dtype=float)
    h[:4, :4] = [
        [-2.0, -1.0, -1.0, 0.3],
        [-1.0, -2.0, 0.3, -1.0],
        [-1.0, 0.3, -2.0, -1.0],
        [0.3, -1.0, -1.0, -2.0],
    ]
    bath_labels = []
    cursor = 4
    for (px, py), n_irr in zip(IRREPS, node_tuple):
        energies, weights = np.polynomial.legendre.leggauss(n_irr)
        energies, weights = energies * np.sqrt(3.0), weights / 2.0
        pattern = np.array([(-1) ** (x * px + y * py) for x, y, _ in SITES], dtype=float)
        for e, w in zip(energies, weights):
            scale = np.sqrt(2.0 * w) * pattern
            h[cursor, cursor] = e
            h[:4, cursor] = h[cursor, :4] = 0.4 * scale
            if pairing:
                pair[:4, cursor] = pair[cursor, :4] = (py - px) * (0.07 + 0.03 * e) * scale
            bath_labels.append(px | (py << 1))
            cursor += 1
    for k in range(extra):
        level, coupling = _EXTRA[k]
        h[cursor, cursor] = level
        h[:4, cursor] = h[cursor, :4] = coupling
        bath_labels.append(0)
        cursor += 1
    if antinodal:
        level, coupling = _EXTRA[0]
        for px, py in ((1, 0), (0, 1)):
            pattern = np.array([(-1) ** (x * px + y * py) for x, y, _ in SITES], dtype=float)
            h[cursor, cursor] = level
            h[:4, cursor] = h[cursor, :4] = coupling * pattern
            if pairing:
                pair[:4, cursor] = pair[cursor, :4] = (py - px) * (0.07 + 0.03 * level) * (coupling / 0.4) * pattern
            bath_labels.append(px | (py << 1))
            cursor += 1

    h_up, h_dn = h.copy(), h.copy()
    if twist_ax != 0.0:
        h_up, h_dn = peierls_twist(h_up, h_dn, ax=twist_ax, sites=SITES)
    return h_up, h_dn, pair, np.full(4, float(U)), np.array(bath_labels, dtype=np.int64)


def prescribed_plaquette(
    nodes=3,
    extra: int = 0,
    U: float = 8.0,
    antinodal: bool = False,
    pairing: bool = True,
    twist_ax: float = 0.0,
    hole_parity: bool = False,
) -> NambuProblem:
    """Build a `NambuProblem` for the prescribed 2x2 plaquette in its natural symmetry gauge.

    Uses full C2v (`labels = 0..3`) at zero twist (`twist_ax == 0`), and the surviving y-mirror
    subgroup (`labels >> 1`, `0..1`) when `twist_ax != 0`.
    """
    h_up, h_dn, pair, U_vec, blab = raw_plaquette_matrices(
        nodes=nodes, extra=extra, U=U, antinodal=antinodal, pairing=pairing, twist_ax=twist_ax
    )
    nb = len(blab)
    O = plaquette_c2v_rotation(nb)
    lab = np.concatenate([np.arange(4, dtype=np.int64), blab])
    if twist_ax != 0.0:
        lab = lab >> 1
    return from_impurity(h_up, h_dn, pair, U_vec, 4, O=O, labels=lab, hole_parity=hole_parity)
