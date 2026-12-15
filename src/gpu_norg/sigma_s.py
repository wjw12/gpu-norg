"""Symmetric improved discrete self-energy estimator Sigma_S for restricted Fock spaces.

Implements `Sigma_S(z) = Sigma_HF + [Gt(z)^-1]_{22}^-1`, where `Gt(z)` is the `2 x 2` block
propagator of `(a_k, q_k)` with `q_k = [a_k, H_int]` (Kugler, Phys. Rev. B 105, 245132 (2022);
discrete Schur-complement form Zacinskis et al., Phys. Rev. B (2026), doi:10.1103/hlx7-94t4, Eq. 13),
extended here to Nambu superconducting cluster spinors on both the CPU and GPU product engines.

Because cluster operators `a_k` and `q_k` commute with the bath-string projector `P`, `Sigma_S(z)`
has positive-semidefinite Gram residues (`Im Sigma_S(omega + i*eta) <= 0` for all `eta > 0`) at any
active-space truncation and any block-Lanczos depth, even without global reorthogonalisation.
"""
from __future__ import annotations

import resource
import time
import numpy as np
from .lanczos import array_module, block_lanczos_depths, host


def cluster_operators(eng):
    """Dense annihilators `a_k` and `q_k = [a_k, H_int]` on the class-sorted cluster basis of `eng`."""
    cl, p = eng.cl, eng.problem
    H = cl.sort(np.asarray(p.Hint))
    A = [cl.ann[k].astype(H.dtype) for k in range(p.K)]
    Q = [A[k] @ H - H @ A[k] for k in range(p.K)]
    return A, Q


def apply_dense(sector, v, X: np.ndarray, label: int, dagger: bool):
    """`X^dag v` (`dagger=True`) or `X v` (`dagger=False`) for a dense cluster operator `X`."""
    eng = sector.eng
    xp = array_module(v)
    d = 1 if dagger else -1
    dst = eng.sector(sector.N + d, sector.R ^ int(label))
    if dst.dim == 0:
        return dst, None
    out = xp.zeros(dst.dim, dtype=np.result_type(v.dtype, eng.dtype, X.dtype))
    P, Qb = sector.split(v), dst.split(out)
    cl = eng.cl
    for i, (ckey, _bkey, *_r) in enumerate(sector.blocks):
        cdst = (ckey[0] + d, ckey[1] ^ int(label))
        if cdst not in dst.where:
            continue
        j = dst.where[cdst]
        a, b = cl.classes[ckey]
        a2, b2 = cl.classes[cdst]
        M = X[a:b, a2:b2].conj() if dagger else X[a2:b2, a:b].T
        Qb[j] += P[i] @ xp.asarray(M)
    return dst, out


def engine_xp(eng):
    """Array module of an engine (`numpy` for `Engine`, `cupy` for `GpuEngine`)."""
    xp = getattr(eng, 'xp', None)
    if xp is None:
        import cupy as xp
    return xp


def _tasks(sector, v, A, Q):
    eng = sector.eng
    xp = array_module(v)
    p = eng.problem
    tasks = []
    for dagger in (True, False):
        groups = {}
        for k in range(p.K):
            lab = int(p.labels[k])
            for X in (A[k], Q[k]):
                dst, w = apply_dense(sector, v, X, lab, dagger)
                hit = w is not None and float(xp.linalg.norm(w)) > 1e-14
                del w
                if hit:
                    groups.setdefault((dst.N, dst.R), (lab, set(), dst.dim))[1].add(k)
                    break
        for (N, R), (lab, ks, dim) in groups.items():
            tasks.append(dict(dagger=dagger, N=int(N), R=int(R), label=lab, operators=sorted(ks), dim=int(dim)))
    return tasks


_FORK: dict = {}


def _run_task(task: dict):
    sector, v_host, A, Q, steps, tol, depths, reorth = _FORK['args']
    t0 = time.time()
    K = sector.eng.problem.K
    xp = engine_xp(sector.eng)
    v = xp.asarray(v_host)
    ops = [(part, k, X[k]) for part, X in ((0, A), (1, Q)) for k in task['operators']]
    rows = [part * K + k for part, k, _X in ops]
    W = None
    for j, (_part, _k, X) in enumerate(ops):
        dst, w = apply_dense(sector, v, X, task['label'], task['dagger'])
        if W is None:
            W = xp.empty((dst.dim, len(ops)), dtype=w.dtype)
        W[:, j] = w
        del w
    del v
    box = [W]
    del W
    res, taken = block_lanczos_depths(dst, box, steps, tol=tol, depths=depths, reorth=reorth)
    rec = dict(
        task,
        rows=rows,
        steps_taken=taken,
        seconds=time.time() - t0,
        maxrss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
    )
    return rec, res


def augmented_green(
    sector,
    E0: float,
    v,
    steps: int = 200,
    tol: float = 1e-12,
    depths=None,
    workers: int = 1,
    log=None,
    reorth: bool | None = None,
):
    """Pole form of the augmented `(a_0..a_{K-1}, q_0..q_{K-1})` propagator in the orbital basis.

    Returns `({depth: {label: [(e, Y), ...]}}, runs)` with `Y` of shape `(2K, n_poles)`.
    """
    eng = sector.eng
    K = eng.problem.K
    A, Q = cluster_operators(eng)
    xp = engine_xp(eng)
    if workers > 1 and xp is not np:
        raise ValueError('forked workers are CPU-only; use workers=1 on GpuEngine')
    v_host = host(v)
    vd = xp.asarray(v_host)
    tasks = sorted(_tasks(sector, vd, A, Q), key=lambda t: -t['dim'])
    del vd
    _FORK['args'] = (sector, v_host, A, Q, steps, tol, depths, reorth)
    try:
        if workers > 1 and len(tasks) > 1:
            import multiprocessing
            for t in tasks:
                dst = eng.sector(t['N'], t['R'])
                dst.matvec(xp.zeros(dst.dim, dtype=eng.dtype))
            with multiprocessing.get_context('fork').Pool(min(workers, len(tasks))) as pool:
                results = []
                for rec, res in pool.imap_unordered(_run_task, tasks):
                    results.append((rec, res))
                    if log:
                        log(
                            f"  {'particle' if rec['dagger'] else 'hole'} N={rec['N']} R={rec['R']} "
                            f"ops={rec['operators']} dim={rec['dim']} steps={rec['steps_taken']} {rec['seconds']:.1f}s"
                        )
        else:
            results = []
            for t in tasks:
                rec, res = _run_task(t)
                results.append((rec, res))
                if log:
                    log(
                        f"  {'particle' if rec['dagger'] else 'hole'} N={rec['N']} R={rec['R']} "
                        f"ops={rec['operators']} dim={rec['dim']} steps={rec['steps_taken']} {rec['seconds']:.1f}s"
                    )
    finally:
        _FORK.clear()
    out: dict = {}
    for rec, res in sorted(results, key=lambda x: (not x[0]['dagger'], x[0]['N'], x[0]['R'])):
        for d, (theta, X) in res.items():
            Y = np.zeros((2 * K, len(theta)), dtype=complex if np.iscomplexobj(X) else float)
            Y[rec['rows'], :] = X if rec['dagger'] else X.conj()
            e = (theta - E0) if rec['dagger'] else -(theta - E0)
            out.setdefault(d, {}).setdefault(rec['label'], []).append((e, Y))
    return out, [r for r, _x in results]


def sigma_from_augmented(poles: dict, K: int, xp=np) -> dict:
    """Discrete pole form of `Sigma_S(z)` in the orbital basis from `augmented_green` poles.

    Returns `dict(hf=(K, K), poles=[(w, Ys), ...], sum_rule=max |C_u^H C_u - I|)` where
    `Sigma_S(z) = hf + sum Ys diag(1/(z - w)) Ys^H`.
    """
    is_cplx = any(np.iscomplexobj(y) for plist in poles.values() for _x, y in plist)
    dt = complex if is_cplx else float
    hf = np.zeros((K, K), dtype=dt)
    out, sum_rule = [], 0.0
    for _lab, plist in poles.items():
        e = np.concatenate([x for x, _y in plist])
        Y = np.concatenate([y for _x, y in plist], axis=1)
        ks = np.flatnonzero(np.abs(Y[:K]).max(axis=1) + np.abs(Y[K:]).max(axis=1) > 0)
        if not len(ks):
            continue
        m = len(ks)
        C = Y[np.r_[ks, K + ks], :].conj().T  # (n, 2m)
        Cu, Cf = C[:, :m], C[:, m:]
        S11 = Cu.conj().T @ Cu
        sum_rule = max(sum_rule, float(np.abs(S11 - np.eye(m)).max()))
        hf[np.ix_(ks, ks)] = Cf.conj().T @ Cu
        use_xp = xp is not np and Cu.shape[0] >= 128
        if use_xp:
            Cu_x, Cf_x, e_x = xp.asarray(Cu), xp.asarray(Cf), xp.asarray(e)
            Qf, _R = xp.linalg.qr(Cu_x, mode='complete')
            Wp = Qf[:, m:]
            if Wp.shape[1] == 0:
                continue
            Mq = (Wp.conj().T * e_x[None, :]) @ Wp
            Mq = (Mq + Mq.conj().T) / 2
            w_x, Z_x = xp.linalg.eigh(Mq)
            B = host(Z_x.conj().T @ (Wp.conj().T @ Cf_x))
            w = host(w_x)
            del Cu_x, Cf_x, e_x, Qf, Wp, Mq, w_x, Z_x
        else:
            Qf, _R = np.linalg.qr(Cu, mode='complete')
            Wp = Qf[:, m:]
            if Wp.shape[1] == 0:
                continue
            Mq = (Wp.conj().T * e[None, :]) @ Wp
            Mq = (Mq + Mq.conj().T) / 2
            w, Z = np.linalg.eigh(Mq)
            B = Z.conj().T @ (Wp.conj().T @ Cf)
        Ys = np.zeros((K, len(w)), dtype=dt)
        Ys[ks, :] = B.conj().T
        out.append((w, Ys))
    hf = (hf + hf.conj().T) / 2
    return dict(hf=hf, poles=out, sum_rule=sum_rule)


def transform_sigma(sig: dict, cmap: np.ndarray | None) -> dict:
    """Transform `Sigma_S` from orbital spinors `a_c` to site spinors `Psi_A = cmap @ a`."""
    if cmap is None:
        return sig
    # Since G_site = cmap G_orb cmap^H and cmap is unitary, Sigma_site = cmap Sigma_orb cmap^H.
    cmap = np.asarray(cmap)
    hf = cmap @ sig['hf'] @ cmap.conj().T
    poles = [(w, cmap @ Ys) for w, Ys in sig['poles']]
    return dict(hf=hf, poles=poles, sum_rule=sig['sum_rule'])


def self_energy(
    sector,
    E0: float,
    v,
    steps: int = 200,
    tol: float = 1e-12,
    workers: int = 1,
    log=None,
    reorth: bool | None = None,
    site_basis: bool = False,
) -> dict:
    """Compute `Sigma_S` and same-solve `G` poles in one call.

    By default returns orbital-basis `sigma_s` and `g_poles` (matching `problem.T[:K, :K]`); set
    `site_basis=True` to rotate both into the site Nambu spinor via `problem.cluster_map`.
    """
    K = sector.eng.problem.K
    xp = engine_xp(sector.eng)
    cmap = sector.eng.problem.cluster_map if site_basis else None
    aug_by_d, runs = augmented_green(sector, E0, v, steps=steps, tol=tol, workers=workers, log=log, reorth=reorth)
    aug = aug_by_d[steps]
    sig = sigma_from_augmented(aug, K, xp=xp)
    gpoles = cluster_part(aug, K)
    if cmap is not None:
        sig = transform_sigma(sig, cmap)
        gpoles = [(e, cmap @ Y) for e, Y in gpoles]
    return dict(sigma_s=sig, g_poles=gpoles, augmented=aug, runs=runs)


def _chunks(nz: int, npole: int, budget: int = 1 << 22):
    step = max(1, budget // max(1, npole))
    return [slice(a, min(nz, a + step)) for a in range(0, nz, step)]


def sigma_s_at(sig: dict, z) -> np.ndarray:
    """Evaluate `Sigma_S(z)` at complex frequencies `z`."""
    z = np.atleast_1d(z)
    S = np.broadcast_to(sig['hf'], (len(z),) + sig['hf'].shape).astype(complex).copy()
    for w, Ys in sig['poles']:
        if len(w) == 0:
            continue
        for c in _chunks(len(z), len(w)):
            S[c] += np.einsum('ap,zp,bp->zab', Ys, 1.0 / (z[c, None] - w[None, :]), Ys.conj())
    return S


def schur_check(poles: dict, sig: dict, K: int, z) -> float:
    """Relative error of `Sigma_S` pole form against direct Schur complement of `Gt(z)` at points `z`."""
    z = np.atleast_1d(z)
    S = sigma_s_at(sig, z) - sig['hf']
    dev = 0.0
    for _lab, plist in poles.items():
        e = np.concatenate([x for x, _y in plist])
        Y = np.concatenate([y for _x, y in plist], axis=1)
        ks = np.flatnonzero(np.abs(Y[:K]).max(axis=1) + np.abs(Y[K:]).max(axis=1) > 0)
        if not len(ks):
            continue
        Yl = Y[np.r_[ks, K + ks]]
        m = len(ks)
        for i, zi in enumerate(z):
            Gt = (Yl / (zi - e)[None, :]) @ Yl.conj().T
            Sd = Gt[m:, m:] - Gt[m:, :m] @ np.linalg.solve(Gt[:m, :m], Gt[:m, m:])
            dev = max(dev, float(np.abs(Sd - S[i][np.ix_(ks, ks)]).max()))
    return dev / max(float(np.abs(S).max()), 1e-300)


def cluster_part(poles: dict, K: int):
    """Extract plain cluster Green-function poles (`a_0..a_{K-1}`) from `augmented_green` output."""
    return [(e, Y[:K]) for plist in poles.values() for e, Y in plist]


def g0_inverse(T: np.ndarray, K: int, z) -> np.ndarray:
    """`G_0^-1(z) = z I - T_cc - T_cb (z I - T_bb)^-1 T_bc` with the full physical bath (orbital basis)."""
    z = np.atleast_1d(z)
    tc, tb, V = T[:K, :K], T[K:, K:], T[:K, K:]
    eb, U = np.linalg.eigh(tb)
    W = V @ U
    hyb = np.einsum('ab,zb,cb->zac', W, 1.0 / (z[:, None] - eb[None, :]), W.conj())
    return z[:, None, None] * np.eye(K) - tc[None] - hyb


def dyson_at(T: np.ndarray, K: int, gpoles, z, cmap: np.ndarray | None = None) -> np.ndarray:
    """Standard Dyson self-energy `Sigma_D(z) = G_0^-1(z) - G_c^-1(z)` in the orbital basis.

    `gpoles` must be in the orbital basis matching `T[:K, :K]` (e.g. `self_energy(..., site_basis=False)['g_poles']`);
    if `gpoles` are in the site basis (e.g. from `cluster_green` or `site_basis=True`), pass `cmap=problem.cluster_map`
    to rotate `G_c(z)` into the orbital basis before inverting.
    """
    from .engine import green_at
    G = green_at(gpoles, z)
    if cmap is not None:
        U = np.asarray(cmap)
        G = np.einsum('ia,zab,jb->zij', U.conj(), G, U)
    return g0_inverse(T, K, z) - np.linalg.inv(G)


def green_s_poles(T: np.ndarray, K: int, labels: np.ndarray, sig: dict, xp=np, tol: float = 1e-10):
    """Orbital-basis pole form of `G_S(z) = (G_0^-1(z) - Sigma_S(z))^-1` via auxiliary diagonalisation.

    Requires orbital-basis `sig` (`self_energy(..., site_basis=False)['sigma_s']`) block-diagonal in `labels[:K]`.
    """
    T = np.asarray(T)
    if np.abs(T.imag).max(initial=0.0) == 0.0:
        T = T.real
    lab_c, lab_b = np.asarray(labels[:K]), np.asarray(labels[K:])
    off_hf = float(np.abs(np.asarray(sig['hf'])[lab_c[:, None] != lab_c[None, :]]).max(initial=0.0))
    if off_hf > tol:
        raise ValueError(
            f'green_s_poles requires orbital-basis sigma_s block-diagonal in labels (off-label hf={off_hf:.3g}); '
            'use self_energy(..., site_basis=False)'
        )
    is_cplx = np.iscomplexobj(T) or np.iscomplexobj(sig['hf']) or any(np.iscomplexobj(Ys) for _w, Ys in sig['poles'])
    dt = complex if is_cplx else float
    out = []
    spoles: dict = {}
    for w, Ys in sig['poles']:
        ks = np.flatnonzero(np.abs(Ys).max(axis=1) > tol)
        if len(ks):
            spoles.setdefault(tuple(ks), []).append((w, Ys))
    matched_keys: set = set()
    for lab in np.unique(lab_c):
        ks = np.flatnonzero(lab_c == lab)
        ks_set = set(ks)
        bs = np.flatnonzero(lab_b == lab)
        ws, Ysl = [], []
        for key, lst in spoles.items():
            if set(key) <= ks_set:
                matched_keys.add(key)
                for w_blk, Ys_blk in lst:
                    ws.append(w_blk)
                    Ysl.append(Ys_blk[ks])
        w = np.concatenate(ws) if ws else np.zeros(0)
        Yk = np.concatenate(Ysl, axis=1) if Ysl else np.zeros((len(ks), 0), dtype=dt)
        m, nb, ns = len(ks), len(bs), len(w)
        H = np.zeros((m + nb + ns, m + nb + ns), dtype=dt)
        H[:m, :m] = T[np.ix_(ks, ks)] + sig['hf'][np.ix_(ks, ks)]
        H[:m, m:m + nb] = T[np.ix_(ks, K + bs)]
        H[m:m + nb, :m] = T[np.ix_(K + bs, ks)]
        H[m:m + nb, m:m + nb] = T[np.ix_(K + bs, K + bs)]
        H[:m, m + nb:] = Yk
        H[m + nb:, :m] = Yk.conj().T
        H[m + nb:, m + nb:] = np.diag(w)
        H = (H + H.conj().T) / 2
        if xp is not np and H.shape[0] >= 128:
            e_x, U_x = xp.linalg.eigh(xp.asarray(H))
            e, U = host(e_x), host(U_x)
            del e_x, U_x
        else:
            e, U = np.linalg.eigh(H)
        Y = np.zeros((K, len(e)), dtype=dt)
        Y[ks, :] = U[:m, :]
        out.append((e, Y))
    unmatched = set(spoles) - matched_keys
    if unmatched:
        raise ValueError(
            'green_s_poles received sigma_s poles spanning multiple symmetry labels; '
            'pass orbital-basis sigma_s from self_energy(..., site_basis=False)'
        )
    return out


def im_max(S: np.ndarray) -> np.ndarray:
    """Largest eigenvalue of the anti-Hermitian part `(S - S^H) / (2i)` at each frequency (`<= 0` if causal)."""
    return np.linalg.eigvalsh((S - S.conj().swapaxes(1, 2)) / 2j)[:, -1]


def residue_min(poles, ndigits: int = 10) -> float:
    """Smallest eigenvalue of summed residue matrices at rounded pole energies (`>= 0` if Gram-causal)."""
    if not poles or not sum(len(x) for x, _y in poles):
        return 0.0
    e = np.concatenate([x for x, _y in poles])
    Y = np.concatenate([y for _x, y in poles], axis=1)
    ue, ids = np.unique(np.round(e, ndigits), return_inverse=True)
    W = np.zeros((len(ue), Y.shape[0], Y.shape[0]), dtype=complex)
    np.add.at(W, ids, np.einsum('an,bn->nab', Y, Y.conj()))
    return float(np.linalg.eigvalsh(W).min())


def pick_min_ratio(S_iw: np.ndarray, omega_n: np.ndarray) -> float:
    """Minimum-to-maximum eigenvalue ratio of the Nevanlinna-Pick matrix of `-Sigma(i*omega_n)`.

    For a causal self-energy (`Im Sigma(z) <= 0` in the upper half-plane), `F(z) = -Sigma(z)` is a
    matrix Nevanlinna function (`Im F(i*omega) >= 0` for `omega > 0`), so its Pick matrix
    `P_{(i,a),(j,b)} = [F(i*omega_i) - F(i*omega_j)^H]_{ab} / [i * (omega_i + omega_j)]`
    is positive semidefinite (`ratio >= 0` up to floating-point roundoff).
    """
    omega = np.asarray(omega_n, dtype=float)
    if np.any(omega <= 0):
        raise ValueError('omega_n must be strictly positive Matsubara frequencies')
    F = -np.asarray(S_iw, dtype=complex)
    m, K, _ = F.shape
    num = F[:, None, :, :] - F[None, :, :, :].conj().swapaxes(-1, -2)
    den = 1j * (omega[:, None, None, None] + omega[None, :, None, None])
    P = (num / den).transpose(0, 2, 1, 3).reshape(m * K, m * K)
    P = (P + P.conj().T) / 2
    ev = np.linalg.eigvalsh(P)
    scale = max(float(np.abs(ev).max()), 1e-300)
    return float(ev.min() / scale)
