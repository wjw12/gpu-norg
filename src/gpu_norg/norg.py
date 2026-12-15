"""Natural-orbital active-space iteration on the bath block of the Nambu 1-RDM.

With new bath operators `b_k = sum_beta conj(W[beta, k]) a_beta`, where `W` diagonalises `D^T`
(`D[b, b'] = <a+_b a_b'>`) blockwise in the Abelian labels, the one-body matrix transforms as
`T_bb -> W^H T_bb W`, `T_cb -> T_cb W`, and the rotated bath density matrix is diagonal.

Supports both raw count-based active sets (`partition`, reproducing literature `[nfull, nact, nempty]`
counts) and symmetry-multiplet-closed active sets (`partition_closed`, preventing active-set cutoffs
from splitting degenerate spin or point-group multiplets).
"""
from __future__ import annotations

import copy
import numpy as np
from .space import BathSpace
from .engine import Engine


def default_backend() -> str:
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() > 0:
            return 'gpu'
    except Exception:
        pass
    return 'cpu'


def make_engine(backend: str | None, problem, space, cache: dict | None = None):
    """Build or reuse an Engine (`cpu`) or GpuEngine (`gpu`) for `(problem, space)`."""
    if backend in (None, 'cpu'):
        return Engine(problem, space)
    if backend == 'auto':
        backend = default_backend()
        if backend == 'cpu':
            return Engine(problem, space)
    if backend != 'gpu':
        raise ValueError(f'unknown backend {backend!r}')
    from .gpu import GpuEngine
    if cache is not None and id(space) in cache and cache[id(space)][0] is space:
        eng = cache[id(space)][1]
        eng.set_problem(problem)
        return eng
    eng = GpuEngine(problem, space)
    if cache is not None:
        cache[id(space)] = (space, eng)
    return eng


def natural_rotation(D: np.ndarray, labels: np.ndarray):
    """Return `(W, occupations)` diagonalising the bath density matrix label by label."""
    nb = len(labels)
    W = np.zeros((nb, nb), dtype=complex)
    occ = np.zeros(nb, dtype=float)
    for l in np.unique(labels):
        idx = np.flatnonzero(labels == l)
        w, V = np.linalg.eigh(D[np.ix_(idx, idx)].T)
        W[np.ix_(idx, idx)] = V
        occ[idx] = w
    return W, occ


def rotate_bath(problem, W: np.ndarray, perm=None):
    """Return a copy of `problem` in the rotated (and optionally permuted) bath basis."""
    K = problem.K
    if perm is None:
        perm = np.arange(problem.nb)
    R = np.eye(problem.T.shape[0], dtype=complex)
    R[K:, K:] = W[:, perm]
    q = copy.copy(problem)
    q.T = R.conj().T @ problem.T @ R
    q.T = (q.T + q.T.conj().T) / 2
    if np.abs(q.T.imag).max() < 1e-14 and np.abs(problem.T.imag).max() == 0:
        q.T = q.T.real.astype(complex)
    q.labels = np.concatenate([problem.labels[:K], problem.labels[K:][perm]])
    q.T_guess = None
    return q


def initial_occupations(problem, N: int):
    """Bath natural orbitals and occupations from the N-particle ground Slater determinant of T_guess."""
    K = problem.K
    Tg = problem.T if problem.T_guess is None else problem.T_guess
    _w, V = np.linalg.eigh(Tg)
    occ = V[:, :N]
    P = occ @ occ.conj().T  # P[i, j] = <a+_j a_i>
    return natural_rotation(P[K:, K:].T, problem.labels[K:])


def partition(occ: np.ndarray, nact: int, nfull: int | None = None):
    """Count-based bath order `[nearly full | active | nearly empty]`: top `nact` by `min(n, 1-n)`."""
    if nact < 0:
        raise ValueError('nact must be non-negative')
    occ = np.asarray(occ, dtype=float)
    nb = len(occ)
    nact = min(int(nact), nb)
    act = np.argsort(np.minimum(occ, 1.0 - occ), kind='stable')[nb - nact:]
    rest = np.setdiff1d(np.arange(nb), act)
    rest = rest[np.argsort(-occ[rest], kind='stable')]
    if nfull is None:
        nfull = int((occ[rest] > 0.5).sum())
    elif nfull < 0 or nfull > len(rest):
        raise ValueError(f'nfull={nfull} out of range for {len(rest)} restricted bath orbitals')
    perm = np.concatenate([rest[:nfull], act[np.argsort(-occ[act], kind='stable')], rest[nfull:]]).astype(int)
    return perm, (int(nfull), int(nact), int(nb - nact - nfull))


def partition_closed(
    occ: np.ndarray,
    labels: np.ndarray,
    cap: int,
    classes=None,
    hole_bit: int = 0,
):
    """Symmetry-multiplet-closed bath order `[nearly full | active | nearly empty]`.

    Groups partner orbitals into whole symmetry multiplets so `cap` acts as an upper bound and never
    splits a degenerate spin or point-group multiplet:
      - `hole_bit != 0` (normal state with Z_2 hole parity): pairs particle rank `r` (sorted by `-occ`)
        with down-hole rank `r` (sorted by `-(1 - occ)`), and merges labels sharing `classes[l_base]`.
      - `hole_bit == 0` (paired Nambu state): within each label `l` (even count `2m`), pairs particle-like
        rank `r` with its hole-like Nambu partner `2m - 1 - r` after sorting by `-occ`, and merges
        labels sharing `classes[l]`.
    """
    if cap < 0:
        raise ValueError('active cap must be non-negative')
    occ = np.asarray(occ, dtype=float)
    labels = np.asarray(labels, dtype=np.int64)
    nb = len(occ)
    cap = min(int(cap), nb)
    if cap == nb:
        return partition(occ, nb)
    dist = np.minimum(occ, 1.0 - occ)
    mult: dict[tuple[int, int], list[int]] = {}
    for l in np.unique(labels):
        idx = np.flatnonzero(labels == l)
        l_int = int(l)
        if hole_bit:
            is_hole = bool(l_int & int(hole_bit))
            l_base = l_int & ~int(hole_bit)
            cls = int(classes[l_base]) if classes is not None else l_base
            canon = 1.0 - occ[idx] if is_hole else occ[idx]
            for rank, j in enumerate(idx[np.argsort(-canon, kind='stable')]):
                mult.setdefault((cls, rank), []).append(int(j))
        else:
            cls = int(classes[l_int]) if classes is not None else l_int
            ordered = idx[np.argsort(-occ[idx], kind='stable')]
            m2 = len(ordered)
            for pos, j in enumerate(ordered):
                rank = min(pos, m2 - 1 - pos) if m2 % 2 == 0 else pos
                mult.setdefault((cls, rank), []).append(int(j))
    order = sorted(mult.values(), key=lambda m: -float(dist[m].mean()))
    act: list[int] = []
    for m in order:
        if len(act) + len(m) > cap:
            continue
        act.extend(m)
    if not act and cap > 0:
        min_mult = min(len(m) for m in order) if order else 0
        raise ValueError(f'active cap {cap} is below smallest symmetry multiplet ({min_mult} spin-orbitals)')
    act_arr = np.array(act, dtype=int)
    rest = np.setdiff1d(np.arange(nb), act_arr)
    rest = rest[np.argsort(-occ[rest], kind='stable')]
    nfull = int((occ[rest] > 0.5).sum())
    act_sorted = act_arr[np.argsort(-occ[act_arr], kind='stable')] if len(act_arr) else act_arr
    perm = np.concatenate([rest[:nfull], act_sorted, rest[nfull:]]).astype(int)
    return perm, (nfull, len(act_arr), nb - len(act_arr) - nfull)


def solve(
    problem,
    N: int,
    R: int,
    nact: int,
    emax: int,
    nfull: int | None = None,
    tol: float = 1e-10,
    maxit: int = 40,
    backend: str | None = None,
    spaces: dict | None = None,
    log=None,
    gs_tol: float = 1e-12,
    engines: dict | None = None,
    ground_kw: dict | None = None,
    start: dict | None = None,
    closed: bool | None = None,
    multiplet_classes=None,
):
    """Self-consistent natural-orbital restricted ground state in sector `(N, R)`.

    If `closed=True` (default whenever `problem.hole_bit != 0` or `multiplet_classes` is supplied),
    `nact` acts as a multiplet-closed active-space cap via `partition_closed`; if `closed=False`,
    exact count-based `partition(occ, nact, nfull)` is used.

    Setting `emax >= nb - nact` recovers the exact unrestricted sector inside the same engine.
    """
    if nact < 0 or emax < 0 or maxit < 1:
        raise ValueError('require nact >= 0, emax >= 0, and maxit >= 1')
    if backend == 'auto':
        backend = default_backend()
    use_closed = (problem.hole_bit != 0 or multiplet_classes is not None) if closed is None else bool(closed)
    own_spaces = spaces is None
    spaces = {} if spaces is None else spaces
    engines = {} if engines is None else engines
    nb = problem.nb
    Wt, pt = np.eye(nb, dtype=complex), np.arange(nb)
    E_prev, hist, v0 = None, [], None
    if start is None:
        W, occ = initial_occupations(problem, N)
        cur = problem
    else:
        Wt, pt = np.array(start['rotation'][0], dtype=complex), np.array(start['rotation'][1], dtype=int)
        cur = rotate_bath(problem, Wt, pt)
        W, occ = np.eye(nb, dtype=complex), np.array(start['occupations'], dtype=float)
        v0 = start.get('v')
    prev_space = None
    sec = eng = None
    done = False
    offdiag = np.inf
    E, res, v, D = 0.0, np.inf, None, np.zeros((nb, nb), dtype=complex)
    groups = (0, nb, 0)
    it = 0
    for it in range(maxit):
        if use_closed:
            perm, groups = partition_closed(
                occ, cur.labels[cur.K:], nact, classes=multiplet_classes, hole_bit=cur.hole_bit
            )
        else:
            perm, groups = partition(occ, nact, nfull)
        cur = rotate_bath(cur, W, perm)
        occ = occ[perm]
        W2 = np.zeros_like(Wt)
        W2[np.ix_(pt, pt)] = W
        Wt, pt = Wt @ W2, pt[perm]
        key = (groups, int(emax), tuple(int(x) for x in cur.labels[cur.K:]))
        if key not in spaces:
            spaces[key] = BathSpace(*groups, emax, cur.labels[cur.K:])
        if backend == 'gpu' and prev_space is not None and prev_space is not spaces[key]:
            from .gpu import release_space
            engines.pop(id(prev_space), None)
            del sec, eng
            sec = eng = None
            release_space(prev_space)
        prev_space = spaces[key]
        eng = make_engine(backend, cur, spaces[key], engines)
        sec = eng.sector(N, R)
        if sec.dim == 0:
            raise ValueError(f'empty sector (N={N}, R={R})')
        E, v, res = sec.ground(
            tol=gs_tol,
            v0=v0 if (v0 is not None and v0.shape[0] == sec.dim) else None,
            **(ground_kw or {}),
        )
        D = sec.bath_rdm(v)
        hist.append(E)
        if log:
            log(f'  it {it}: groups {groups} dim {sec.dim} E {E:.12f} residual {res:.2e}')
        W, occ_new = natural_rotation(D, cur.labels[cur.K:])
        offdiag = float(np.abs(D - np.diag(np.diag(D))).max(initial=0.0))
        done = E_prev is not None and abs(E - E_prev) < tol * max(1.0, abs(E))
        if done or offdiag < 1e-13:
            break
        E_prev, occ, v0 = E, occ_new, v
    if backend == 'gpu' and own_spaces:
        from .gpu import release_space
        for sp in list(spaces.values()):
            if sp is not prev_space:
                engines.pop(id(sp), None)
                release_space(sp, free_pool=False)
    nf, na, _ne = groups
    d = np.diag(D).real
    restricted = np.concatenate([d[:nf], d[nf + na:]])
    return dict(
        E=E,
        residual=res,
        sector=sec,
        v=v,
        problem=cur,
        occupations=d,
        groups=groups,
        discarded=float(np.minimum(restricted, 1.0 - restricted).sum()),
        history=hist,
        iterations=it + 1,
        converged=bool(done or offdiag < 1e-13),
        dim=sec.dim,
        rotation=(Wt, pt),
    )


def solve_unrotated(problem, N: int, R: int, backend: str | None = None, gs_tol: float = 1e-12, **ground_kw):
    """Exact ground state in the input bath basis (no natural-orbital rotation, no truncation).

    In a star bath basis `T_bb` is diagonal (`nhop == 0`), so the GPU kernel skips the bath-hop loop,
    providing a low-memory exact oracle up to ~3e8 states on an 80 GB GPU.
    """
    if backend == 'auto':
        backend = default_backend()
    nb = problem.nb
    space = BathSpace(0, nb, 0, 0, problem.labels[problem.K:])
    eng = make_engine(backend, problem, space)
    sec = eng.sector(N, R)
    if sec.dim == 0:
        raise ValueError(f'empty sector (N={N}, R={R})')
    E, v, res = sec.ground(tol=gs_tol, **ground_kw)
    return dict(E=E, residual=res, sector=sec, v=v, problem=problem, dim=sec.dim, space=space)
