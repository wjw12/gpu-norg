"""Command-line interface `gpu-norg-solve`."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .engine import cluster_green
from .io import read_problem_npz, write_solution_npz
from .norg import default_backend, solve
from .sigma_s import self_energy


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Solve an NPZ impurity problem with matrix-free GPU/CPU NORG.')
    ap.add_argument('input', type=Path, help='input problem .npz (compatible with gpu-ed)')
    ap.add_argument('output', type=Path, help='output solution .npz')
    ap.add_argument('--nact', type=int, default=8, help='active bath Nambu spin-orbitals (default: 8)')
    ap.add_argument('--emax', type=int, default=4, help='maximum holes(full) + particles(empty) (default: 4)')
    ap.add_argument('--sector-s', type=int, default=0, help='spin sector S = n_up - n_dn (default: 0 -> N = M)')
    ap.add_argument('--sector-r', type=int, default=0, help='Abelian symmetry label R (default: 0; note: with --hole-parity, states with odd (M - N_dn) carry R ^= problem.hole_bit)')
    ap.add_argument('--symmetry', choices=('auto', 'c2v', 'ymirror', 'none'), default='auto')
    ap.add_argument('--hole-parity', action='store_true', help='enable Z_2 hole-parity label when pairing is zero')
    ap.add_argument('--closed', action='store_true', default=None, help='enforce multiplet-closed active set (uses C4 classes [0,1,1,2] on C2v 4-site plaquettes)')
    ap.add_argument('--no-closed', dest='closed', action='store_false', help='use count-only active set')
    ap.add_argument('--backend', choices=('auto', 'gpu', 'cpu'), default='auto')
    ap.add_argument('--steps', type=int, default=200, help='block Lanczos steps for G / Sigma_S (default: 200)')
    ap.add_argument('--sigma-s', action='store_true', help='also compute causal discrete self-energy Sigma_S')
    ap.add_argument('--ncv', type=int, default=24, help='Krylov subspace dimension for GPU ground state')
    ap.add_argument('--tol', type=float, default=1e-10, help='natural-orbital energy convergence tolerance')
    ap.add_argument('--gs-tol', type=float, default=1e-12, help='ground-state Ritz residual tolerance')
    ap.add_argument('--json', type=Path, default=None, help='optional JSON summary output path')
    a = ap.parse_args(argv)

    backend = default_backend() if a.backend == 'auto' else a.backend
    prob = read_problem_npz(a.input, symmetry=a.symmetry, hole_parity=a.hole_parity)
    N = prob.M + a.sector_s
    base_labs = set(int(x) for x in (prob.labels & ~prob.hole_bit))
    mclasses = [0, 1, 1, 2] if (a.closed and prob.K == 8 and base_labs == {0, 1, 2, 3}) else None

    t0 = time.perf_counter()
    res = solve(
        prob,
        N=N,
        R=a.sector_r,
        nact=a.nact,
        emax=a.emax,
        tol=a.tol,
        gs_tol=a.gs_tol,
        backend=backend,
        ground_kw={'ncv': a.ncv} if backend == 'gpu' else None,
        closed=a.closed,
        multiplet_classes=mclasses,
    )
    t_gs = time.perf_counter() - t0

    t1 = time.perf_counter()
    sig = None
    if a.sigma_s:
        se = self_energy(res['sector'], res['E'], res['v'], steps=a.steps, site_basis=True)
        g_poles = se['g_poles']
        sig = se['sigma_s']
    else:
        g_poles = cluster_green(res['sector'], res['E'], res['v'], steps=a.steps)
    t_gf = time.perf_counter() - t1

    meta = dict(
        backend=backend,
        N=N,
        R=a.sector_r,
        nact=a.nact,
        emax=a.emax,
        groups=list(res['groups']),
        dim=res['dim'],
        E0=res['E'],
        residual=res['residual'],
        discarded=res['discarded'],
        iterations=res['iterations'],
        converged=res['converged'],
        seconds_ground=t_gs,
        seconds_green=t_gf,
        seconds_total=t_gs + t_gf,
        sigma_s_computed=bool(a.sigma_s),
    )
    if sig is not None:
        meta['sigma_s_sum_rule'] = sig['sum_rule']

    write_solution_npz(a.output, res, g_poles=g_poles, sigma_s=sig, meta=meta)
    if a.json is not None:
        a.json.write_text(json.dumps(meta, indent=2) + '\n')
    print(
        f"E0={res['E']:.12f}  residual={res['residual']:.2e}  groups={res['groups']}  "
        f"dim={res['dim']:,}  it={res['iterations']}  t={t_gs + t_gf:.2f}s ({backend})"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
