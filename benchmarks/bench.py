"""Benchmark suite for `gpu-norg`: accuracy, causality, runtime, memory, bath scaling, and complex twists.

Suites:
  - `truncation`: 12-bath `(3,3,3,3)` & `(2,4,4,2)` and 14-bath `(2,4,4,4)` against exact `gpu-ed`
                  references (`E0`, `G(i*w)`, anomalous `F_x`, Dyson `Sigma_D` vs. causal `Sigma_S`).
  - `scaling`:    even Gauss-Legendre bath-convergence sequence from 8 to 20 spatial bath orbitals
                  (`(2,2,2,2)` -> `(2,4,4,2)` -> `(2,4,4,4)` -> `(4,4,4,4)` -> `(4,6,6,4)`).
  - `twist`:      12-bath complex Peierls gauge twist (`A_x = 0.01`, `complex128`, `y`-mirror `C_s`),
                  comparing restricted NORG (`E_max = 3..6`) against the exact untruncated 12-bath
                  star-basis solve (`300,546,630` complex states on an 80 GB GPU).
  - `near_fermi`: normal-state near-Fermi bath-level causality & CDMFT fixed-point Jacobian test
                  (`examples/near_fermi_map.py`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'examples')]

import gpu_norg as gn
from near_fermi_map import run_near_fermi_benchmark
from prescribed_plaquette import prescribed_plaquette

REFS_PATH = Path(__file__).resolve().parent / 'exact_references.json'


def _unpack_complex(d: dict) -> np.ndarray:
    return np.asarray(d['real'], dtype=float) + 1j * np.asarray(d['imag'], dtype=float)


def source_sha256() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / 'src' / 'gpu_norg').glob('*.py')):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def device_info(backend: str) -> dict:
    info = {
        'backend': backend,
        'python': platform.python_version(),
        'numpy': np.__version__,
        'cpu': platform.processor() or platform.machine(),
    }
    if backend == 'gpu':
        import cupy as cp
        dev = cp.cuda.Device(0)
        props = cp.cuda.runtime.getDeviceProperties(0)
        free_b, total_b = dev.mem_info
        info.update(
            name=props['name'].decode() if isinstance(props['name'], bytes) else str(props['name']),
            sm_count=int(props['multiProcessorCount']),
            compute_capability=f"{props['major']}.{props['minor']}",
            total_bytes=int(total_b),
            free_bytes_at_start=int(free_b),
            cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),
            cupy=cp.__version__,
        )
        for smi_bin in ('nvidia-smi', '/usr/lib/wsl/lib/nvidia-smi'):
            try:
                smi = subprocess.run(
                    [
                        smi_bin,
                        '--query-gpu=name,memory.total,driver_version,clocks.sm,clocks.mem,power.limit,temperature.gpu',
                        '--format=csv,noheader,nounits',
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if smi.returncode == 0 and smi.stdout.strip():
                    keys = ['name', 'memory.total', 'driver_version', 'clocks.sm', 'clocks.mem', 'power.limit', 'temperature.gpu']
                    vals = [x.strip() for x in smi.stdout.strip().splitlines()[0].split(',')]
                    info['smi'] = dict(zip(keys, vals))
                    break
            except Exception:
                pass
    else:
        info['name'] = 'CPU'
    return info


def _sync_and_pool(backend: str):
    if backend != 'gpu':
        return 0, 0
    import cupy as cp
    cp.cuda.Stream.null.synchronize()
    pool = cp.get_default_memory_pool()
    return int(pool.used_bytes()), int(pool.total_bytes())


def _release_res(res: dict, backend: str) -> None:
    if backend == 'gpu' and 'sector' in res and res['sector'] is not None:
        from gpu_norg.gpu import release_space
        sp = res['sector'].eng.space
        res['v'] = None
        res['sector'] = None
        release_space(sp)


def run_truncation_task(
    problem_key: str,
    nact: int,
    emax: int,
    steps: int,
    ncv: int,
    repeat: int,
    backend: str,
    closed: bool,
) -> dict:
    refs = json.loads(REFS_PATH.read_text())
    pref = refs['problems'][problem_key]
    iw_chk = np.asarray(refs['iw_check'], float)
    iw_log = np.asarray(refs['iw_log'], float)
    w_real = np.asarray(refs['w_real'], float)
    eta_real = float(refs['eta_real'])
    iz_chk = 1j * iw_chk
    iz_log = 1j * iw_log
    z_re = w_real + 1j * eta_real
    z_fine = np.linspace(-2.5, 2.5, 1001) + 1j * 0.01  # sharp eta = 0.01 t causality audit

    G_ex_chk = _unpack_complex(pref['G_site_check'])
    S_ex_log = _unpack_complex(pref['Sigma_orb_iw_log'])
    A_ex_pi0 = np.asarray(pref['A_pi0_real'], float)

    prob = prescribed_plaquette(nodes=tuple(pref['nodes']), U=float(pref['U']))
    K = prob.K
    cmap = prob.cluster_map
    N = prob.M

    runs = []
    for rep in range(repeat):
        gn.free_device_pool()
        t0 = time.perf_counter()
        res = gn.solve(
            prob,
            N=N,
            R=0,
            nact=nact,
            emax=emax,
            backend=backend,
            ground_kw={'ncv': ncv} if backend == 'gpu' else None,
            closed=closed,
            multiplet_classes=[0, 1, 1, 2] if closed else None,
        )
        used_gs, held_gs = _sync_and_pool(backend)
        t_gs = time.perf_counter() - t0

        t1 = time.perf_counter()
        g_site_poles = gn.cluster_green(res['sector'], res['E'], res['v'], steps=steps, tol=1e-12)
        used_gf, held_gf = _sync_and_pool(backend)
        t_gf = time.perf_counter() - t1

        t2 = time.perf_counter()
        se = gn.self_energy(res['sector'], res['E'], res['v'], steps=steps, tol=1e-12, site_basis=False)
        used_se, held_se = _sync_and_pool(backend)
        t_se = time.perf_counter() - t2

        G_chk = gn.green_at(g_site_poles, iz_chk)
        dG_rel = float(np.abs(G_chk - G_ex_chk).max() / np.abs(G_ex_chk).max())
        fx_num = float(G_chk[0, 0, 5].real)
        fx_ex = float(pref['Fx_iw005'])
        dFx_rel = float((fx_num - fx_ex) / abs(fx_ex))

        # Orbital-basis Dyson vs Sigma_S against exact 12/14-bath Sigma_orb
        T_rot = res['problem'].T
        g_orb_poles = se['g_poles']
        sig_s = se['sigma_s']

        S_dys_log = gn.dyson_at(T_rot, K, g_orb_poles, iz_log)
        S_sym_log = gn.sigma_s_at(sig_s, iz_log)
        dS_dys_iw = float(np.abs(S_dys_log - S_ex_log).max())
        dS_sym_iw = float(np.abs(S_sym_log - S_ex_log).max())

        S_dys_fine = gn.dyson_at(T_rot, K, g_orb_poles, z_fine)
        S_sym_fine = gn.sigma_s_at(sig_s, z_fine)

        # Auxiliary lattice/impurity Green function G_S = (G_0^-1 - Sigma_S)^-1 vs raw restricted G on real axis
        G_dys_re = gn.green_at(g_orb_poles, z_re)
        xp_aux = __import__('cupy') if backend == 'gpu' else np
        gs_poles = gn.green_s_poles(T_rot, K, res['problem'].labels, sig_s, xp=xp_aux)
        G_sym_re = gn.green_at(gs_poles, z_re)
        A_dys_pi0 = -G_dys_re[:, 1, 1].imag / np.pi
        A_sym_pi0 = -G_sym_re[:, 1, 1].imag / np.pi

        # Lowest visible removal peak in [-1.0, 0.0] on (pi, 0)
        neg_mask = (w_real >= -1.0) & (w_real <= 0.0)
        w_neg = w_real[neg_mask]
        peak_ex = float(w_neg[np.argmax(A_ex_pi0[neg_mask])])
        peak_dys = float(w_neg[np.argmax(A_dys_pi0[neg_mask])])
        peak_sym = float(w_neg[np.argmax(A_sym_pi0[neg_mask])])

        runs.append(
            dict(
                repeat=rep,
                dim=res['dim'],
                groups=list(res['groups']),
                iterations=res['iterations'],
                converged=res['converged'],
                E0=res['E'],
                dE=float(res['E'] - pref['E0']),
                residual=res['residual'],
                discarded=res['discarded'],
                dG_rel=dG_rel,
                Fx_iw005=fx_num,
                Fx_exact=fx_ex,
                dFx_rel=dFx_rel,
                dSigma_dyson_iw=dS_dys_iw,
                dSigma_s_iw=dS_sym_iw,
                sigma_an_pi0_dyson=float(gn.dyson_at(T_rot, K, g_orb_poles, iz_chk[:1])[0, 1, 5].real),
                sigma_an_pi0_sigma_s=float(gn.sigma_s_at(sig_s, iz_chk[:1])[0, 1, 5].real),
                sigma_an_pi0_exact=float(pref['sigma_an_pi0_iw005']),
                im_max_dyson_eta001=float(gn.im_max(S_dys_fine).max()),
                im_max_sigma_s_eta001=float(gn.im_max(S_sym_fine).max()),
                pick_min_dyson=gn.pick_min_ratio(S_dys_log, iw_log),
                pick_min_sigma_s=gn.pick_min_ratio(S_sym_log, iw_log),
                residue_min_sigma_s=gn.residue_min(sig_s['poles']),
                sum_rule_sigma_s=sig_s['sum_rule'],
                A_pi0_max_diff_dyson=float(np.abs(A_dys_pi0 - A_ex_pi0).max()),
                A_pi0_max_diff_sigma_s=float(np.abs(A_sym_pi0 - A_ex_pi0).max()),
                peak_pi0_exact=peak_ex,
                peak_pi0_dyson=peak_dys,
                peak_pi0_sigma_s=peak_sym,
                seconds_ground=t_gs,
                seconds_green=t_gf,
                seconds_sigma_s=t_se,
                seconds_total_green=t_gs + t_gf,
                seconds_total_sigma_s=t_gs + t_se,
                pool_used_bytes_peak=max(used_gs, used_gf, used_se),
                pool_held_bytes_peak=max(held_gs, held_gf, held_se),
            )
        )
        _release_res(res, backend)

    return dict(
        suite='truncation',
        problem=problem_key,
        nodes=pref['nodes'],
        nb_spatial=pref['nb'],
        exact_dimension=pref['dimension'],
        exact_E0=pref['E0'],
        nact=nact,
        emax=emax,
        closed=closed,
        steps=steps,
        ncv=ncv,
        runs=runs,
    )


def run_scaling_task(nodes: tuple[int, int, int, int], nact: int, emax: int, steps: int, ncv: int, backend: str, compute_sigma_s: bool) -> dict:
    prob = prescribed_plaquette(nodes=nodes, U=8.0)
    K = prob.K
    N = prob.M
    w_real = np.round(np.linspace(-2.0, 2.0, 401), 10)
    z_re = w_real + 1j * 0.05
    z_fine = np.linspace(-2.5, 2.5, 1001) + 1j * 0.01
    iz0 = np.array([0.05j])

    # Bath decoupled energy (to isolate impurity correlation energy across bath sizes)
    e_bath = 0.0
    for n_irr in nodes:
        e_pts, _ = np.polynomial.legendre.leggauss(n_irr)
        e_pts = e_pts * np.sqrt(3.0)
        e_bath += float(2.0 * e_pts[e_pts < 0].sum())

    gn.free_device_pool()
    t0 = time.perf_counter()
    res = gn.solve(
        prob,
        N=N,
        R=0,
        nact=nact,
        emax=emax,
        backend=backend,
        ground_kw={'ncv': ncv} if backend == 'gpu' else None,
        closed=True,
        multiplet_classes=[0, 1, 1, 2],
    )
    used_gs, held_gs = _sync_and_pool(backend)
    t_gs = time.perf_counter() - t0

    t1 = time.perf_counter()
    g_site = gn.cluster_green(res['sector'], res['E'], res['v'], steps=steps, tol=1e-12)
    used_gf, held_gf = _sync_and_pool(backend)
    t_gf = time.perf_counter() - t1

    cmap = prob.cluster_map
    g_orb = [(e, cmap.conj().T @ Y) for e, Y in g_site]
    T_rot = res['problem'].T
    G_orb_re = gn.green_at(g_orb, z_re)
    A_pi0_g = -G_orb_re[:, 1, 1].imag / np.pi
    S_dys_fine = gn.dyson_at(T_rot, K, g_orb, z_fine)

    # Static d-wave pair amplitude from negative poles of G_orb: (<c_(0,pi),dn c_(0,pi),up> - <c_(pi,0),dn c_(pi,0),up>) / 4
    occ_irrep = {}
    for s in (1, 2):
        acc = np.zeros((2, 2), dtype=complex)
        for e, Y in g_orb:
            m_neg = e < 0
            if np.any(m_neg):
                ys = Y[[s, s + 4]][:, m_neg]
                acc += ys @ ys.conj().T
        occ_irrep[s] = acc
    # solver_label 2 is (0, pi), solver_label 1 is (pi, 0)
    d_wave = float((occ_irrep[2][0, 1].real - occ_irrep[1][0, 1].real) / 4.0)
    Fx_005 = float(gn.green_at(g_site, iz0)[0, 0, 5].real)

    neg_mask = (w_real >= -1.0) & (w_real <= 0.0)
    w_neg = w_real[neg_mask]
    peak_g = float(w_neg[np.argmax(A_pi0_g[neg_mask])])

    rec = dict(
        suite='scaling',
        nodes=list(nodes),
        nb_spatial=int(sum(nodes)),
        nb_nambu=int(2 * sum(nodes)),
        nact=nact,
        emax=emax,
        steps=steps,
        ncv=ncv,
        dim=res['dim'],
        groups=list(res['groups']),
        iterations=res['iterations'],
        converged=res['converged'],
        E0=res['E'],
        E_bath=e_bath,
        E_imp=float(res['E'] - e_bath),
        residual=res['residual'],
        discarded=res['discarded'],
        d_wave=d_wave,
        Fx_iw005=Fx_005,
        peak_pi0_green=peak_g,
        im_max_dyson_eta001=float(gn.im_max(S_dys_fine).max()),
        seconds_ground=t_gs,
        seconds_green=t_gf,
        seconds_total_green=t_gs + t_gf,
        pool_used_bytes_peak=max(used_gs, used_gf),
        pool_held_bytes_peak=max(held_gs, held_gf),
        w_real=w_real.tolist(),
        A_pi0_green=A_pi0_g.tolist(),
    )

    if compute_sigma_s:
        t2 = time.perf_counter()
        se = gn.self_energy(res['sector'], res['E'], res['v'], steps=steps, tol=1e-12, site_basis=False)
        used_se, held_se = _sync_and_pool(backend)
        t_se = time.perf_counter() - t2
        sig_s = se['sigma_s']
        S_sym_fine = gn.sigma_s_at(sig_s, z_fine)
        xp_aux = __import__('cupy') if backend == 'gpu' else np
        gs_poles = gn.green_s_poles(T_rot, K, res['problem'].labels, sig_s, xp=xp_aux)
        A_pi0_s = -gn.green_at(gs_poles, z_re)[:, 1, 1].imag / np.pi
        rec.update(
            seconds_sigma_s=t_se,
            seconds_total_sigma_s=t_gs + t_se,
            im_max_sigma_s_eta001=float(gn.im_max(S_sym_fine).max()),
            residue_min_sigma_s=gn.residue_min(sig_s['poles']),
            sum_rule_sigma_s=sig_s['sum_rule'],
            peak_pi0_sigma_s=float(w_neg[np.argmax(A_pi0_s[neg_mask])]),
            A_pi0_sigma_s=A_pi0_s.tolist(),
            pool_used_bytes_peak=max(rec['pool_used_bytes_peak'], used_se),
            pool_held_bytes_peak=max(rec['pool_held_bytes_peak'], held_se),
        )

    _release_res(res, backend)
    return rec


def run_twist_task(
    nodes: tuple[int, int, int, int],
    twist_ax: float,
    nact: int,
    emax: int,
    ncv: int,
    backend: str,
    unrotated_exact: bool = False,
) -> dict:
    p0 = prescribed_plaquette(nodes=nodes, U=8.0, twist_ax=0.0)
    pA = prescribed_plaquette(nodes=nodes, U=8.0, twist_ax=twist_ax)
    N = p0.M

    gn.free_device_pool()
    t0 = time.perf_counter()
    if unrotated_exact:
        r0 = gn.solve_unrotated(p0, N, 0, backend=backend, ncv=ncv)
        used0, held0 = _sync_and_pool(backend)
        t_0 = time.perf_counter() - t0
        _release_res(r0, backend)

        t1 = time.perf_counter()
        rA = gn.solve_unrotated(pA, N, 0, backend=backend, ncv=ncv)
        usedA, heldA = _sync_and_pool(backend)
        t_A = time.perf_counter() - t1
        groups0, groupsA = [0, p0.nb, 0], [0, pA.nb, 0]
        discA, itA = 0.0, 1
    else:
        r0 = gn.solve(
            p0, N, 0, nact=nact, emax=emax, backend=backend,
            ground_kw={'ncv': ncv} if backend == 'gpu' else None,
            closed=False,
        )
        used0, held0 = _sync_and_pool(backend)
        t_0 = time.perf_counter() - t0
        groups0 = list(r0['groups'])
        _release_res(r0, backend)

        t1 = time.perf_counter()
        rA = gn.solve(
            pA, N, 0, nact=nact, emax=emax, backend=backend,
            ground_kw={'ncv': ncv} if backend == 'gpu' else None,
            closed=False,
        )
        usedA, heldA = _sync_and_pool(backend)
        t_A = time.perf_counter() - t1
        groupsA = list(rA['groups'])
        discA, itA = rA['discarded'], rA['iterations']

    dE_twist = float(rA['E'] - r0['E'])
    # Impurity phase stiffness D_imp = d^2 E / d A_x^2 per site (4 sites): (2 * dE / A_x^2) / 4
    D_imp = float((2.0 * dE_twist / (twist_ax ** 2)) / 4.0)
    res_rec = dict(
        suite='twist',
        nodes=list(nodes),
        nb_spatial=int(sum(nodes)),
        twist_ax=twist_ax,
        unrotated_exact=unrotated_exact,
        nact=pA.nb if unrotated_exact else nact,
        emax=0 if unrotated_exact else emax,
        ncv=ncv,
        dim_zero=r0['dim'],
        dim_twist=rA['dim'],
        groups_zero=groups0,
        groups_twist=groupsA,
        E_zero=r0['E'],
        E_twist=rA['E'],
        dE_twist=dE_twist,
        D_imp_per_site=D_imp,
        residual_zero=r0['residual'],
        residual_twist=rA['residual'],
        discarded_twist=discA,
        iterations_twist=itA,
        seconds_zero=t_0,
        seconds_twist=t_A,
        seconds_total=t_0 + t_A,
        pool_used_bytes_peak=max(used0, usedA),
        pool_held_bytes_peak=max(held0, heldA),
    )
    _release_res(rA, backend)
    return res_rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('outdir', type=Path)
    ap.add_argument('--tag', type=str, required=True)
    ap.add_argument('--suite', choices=('truncation', 'scaling', 'twist', 'near_fermi'), required=True)
    ap.add_argument('--problem', type=str, default='12-odd')
    ap.add_argument('--nodes', type=int, nargs=4, default=[4, 4, 4, 4])
    ap.add_argument('--nact', type=int, default=8)
    ap.add_argument('--emax', type=int, default=4)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--ncv', type=int, default=20)
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--twist', type=float, default=0.01)
    ap.add_argument('--unrotated-exact', action='store_true')
    ap.add_argument('--closed', action='store_true', default=False)
    ap.add_argument('--sigma-s', action='store_true', default=False)
    ap.add_argument('--backend', choices=('auto', 'gpu', 'cpu'), default='auto')
    a = ap.parse_args(argv)

    backend = gn.default_backend() if a.backend == 'auto' else a.backend
    dev = device_info(backend)
    t_wall0 = time.perf_counter()

    if a.suite == 'truncation':
        payload = run_truncation_task(
            problem_key=a.problem,
            nact=a.nact,
            emax=a.emax,
            steps=a.steps,
            ncv=a.ncv,
            repeat=a.repeat,
            backend=backend,
            closed=a.closed,
        )
    elif a.suite == 'scaling':
        payload = run_scaling_task(
            nodes=tuple(a.nodes),
            nact=a.nact,
            emax=a.emax,
            steps=a.steps,
            ncv=a.ncv,
            backend=backend,
            compute_sigma_s=a.sigma_s,
        )
    elif a.suite == 'twist':
        payload = run_twist_task(
            nodes=tuple(a.nodes),
            twist_ax=a.twist,
            nact=a.nact,
            emax=a.emax,
            ncv=a.ncv,
            backend=backend,
            unrotated_exact=a.unrotated_exact,
        )
    elif a.suite == 'near_fermi':
        payload = {
            'suite': 'near_fermi',
            **run_near_fermi_benchmark(nact=a.nact, emax=a.emax, backend=backend),
        }
    else:
        raise ValueError(a.suite)

    record = {
        'tag': a.tag,
        'gpu_norg_sha256': source_sha256(),
        'device': dev,
        'wall_seconds': time.perf_counter() - t_wall0,
        **payload,
    }
    a.outdir.mkdir(parents=True, exist_ok=True)
    out_file = a.outdir / f'{a.tag}.json'
    out_file.write_text(json.dumps(record, indent=2) + '\n')
    print(f'[{a.tag}] done in {record["wall_seconds"]:.2f}s -> {out_file}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
