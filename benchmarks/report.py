"""Generate markdown benchmark tables, `summary.json`, and diagnostic plots from `benchmarks/results/`.

Usage:
    python benchmarks/report.py benchmarks/results/local benchmarks/results/h100 benchmarks/results/a100 \
        --json benchmarks/results/summary.json --plot docs/truncation_and_causality.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def short_gpu(name: str) -> str:
    return name.replace('NVIDIA ', '').replace('GeForce ', '')


def load_records(dirs) -> list[dict]:
    recs = []
    for d in dirs:
        p = Path(d)
        files = [p] if p.is_file() else sorted(p.rglob('*.json'))
        for f in files:
            if f.name in ('run.json', 'DONE.json', 'FAILED.json', 'request.json', 'summary.json', 'exact_references.json'):
                continue
            try:
                data = json.loads(f.read_text())
            except Exception:
                continue
            if 'suite' in data and 'device' in data:
                recs.append(data)
    return recs


def print_tables(recs: list[dict]) -> dict:
    trunc = [r for r in recs if r['suite'] == 'truncation']
    scaling = [r for r in recs if r['suite'] == 'scaling']
    twist = [r for r in recs if r['suite'] == 'twist']
    near = [r for r in recs if r['suite'] == 'near_fermi']

    summary = {'truncation': [], 'scaling': [], 'twist': [], 'near_fermi': []}

    if trunc:
        print('### 1. Truncation & Causality Against Exact `gpu-ed` (12 and 14 Spatial Bath Orbitals)\n')
        print(
            '| GPU | Problem | Partition `[full,act,emp]` | `E_max` | States | `dE / t` | Max rel `dG` | '
            '`F_x` err | `Sigma_D` / `Sigma_S` `iw` err | `max Im Sigma` (`D` / `S`) | Warm `G` / `Sigma_S` (s) | Pool (GiB) |'
        )
        print('|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|')
        for r in sorted(trunc, key=lambda x: (x['problem'], short_gpu(x['device']['name']), x['nact'], x['emax'])):
            gpu = short_gpu(r['device']['name'])
            run = r['runs'][-1]  # warm run when repeat >= 2
            cold = r['runs'][0]
            gib = max(x['pool_held_bytes_peak'] for x in r['runs']) / (1024 ** 3)
            print(
                f"| {gpu} | `{r['problem']}` | `{run['groups']}` | {r['emax']} | {run['dim']:,} | "
                f"{run['dE']:.2e} | {run['dG_rel']:.2e} | {100 * run['dFx_rel']:+.2f}% | "
                f"{run['dSigma_dyson_iw']:.2e} / {run['dSigma_s_iw']:.2e} | "
                f"{run['im_max_dyson_eta001']:+.2f} / {run['im_max_sigma_s_eta001']:+.1e} | "
                f"{run['seconds_total_green']:.2f} / {run['seconds_total_sigma_s']:.2f} | {gib:.2f} |"
            )
            summary['truncation'].append(
                dict(
                    tag=r['tag'],
                    gpu=gpu,
                    problem=r['problem'],
                    groups=run['groups'],
                    emax=r['emax'],
                    dim=run['dim'],
                    E0=run['E0'],
                    dE=run['dE'],
                    dG_rel=run['dG_rel'],
                    dFx_rel=run['dFx_rel'],
                    dSigma_dyson_iw=run['dSigma_dyson_iw'],
                    dSigma_s_iw=run['dSigma_s_iw'],
                    im_max_dyson=run['im_max_dyson_eta001'],
                    im_max_sigma_s=run['im_max_sigma_s_eta001'],
                    pick_dyson=run['pick_min_dyson'],
                    pick_sigma_s=run['pick_min_sigma_s'],
                    cold_green_s=cold['seconds_total_green'],
                    warm_green_s=run['seconds_total_green'],
                    warm_sigma_s_s=run['seconds_total_sigma_s'],
                    warm_ground_s=run['seconds_ground'],
                    pool_gib=gib,
                )
            )
        print()

    if scaling:
        print('### 2. Bath-Size Scaling Beyond Single-GPU Exact ED (16 and 20 Spatial Bath Orbitals)\n')
        print(
            '| GPU | Baths (`nodes`) | Partition | `E_max` | States | `E_imp / t` | `d`-wave pair | '
            '`(pi,0)` peak `G` / `S` | `max Im Sigma` (`D` / `S`) | Solve `G` / `Sigma_S` (s) | Pool (GiB) |'
        )
        print('|---|---|---|---:|---:|---:|---:|---|---|---:|---:|')
        for r in sorted(scaling, key=lambda x: (x['nb_spatial'], x['emax'], short_gpu(x['device']['name']))):
            gpu = short_gpu(r['device']['name'])
            gib = r['pool_held_bytes_peak'] / (1024 ** 3)
            has_s = 'seconds_total_sigma_s' in r
            pk_s = f"{r['peak_pi0_sigma_s']:.3f}" if has_s else '–'
            im_s = f"{r['im_max_sigma_s_eta001']:+.1e}" if has_s else '–'
            t_s = f"{r['seconds_total_sigma_s']:.2f}" if has_s else '–'
            print(
                f"| {gpu} | {r['nb_spatial']} `{tuple(r['nodes'])}` | `{r['groups']}` | {r['emax']} | {r['dim']:,} | "
                f"{r['E_imp']:.6f} | {r['d_wave']:.5f} | {r['peak_pi0_green']:.3f} / {pk_s} | "
                f"{r['im_max_dyson_eta001']:+.2f} / {im_s} | {r['seconds_total_green']:.2f} / {t_s} | {gib:.2f} |"
            )
            summary['scaling'].append(
                dict(
                    tag=r['tag'],
                    gpu=gpu,
                    nb_spatial=r['nb_spatial'],
                    nodes=r['nodes'],
                    groups=r['groups'],
                    emax=r['emax'],
                    dim=r['dim'],
                    E0=r['E0'],
                    E_imp=r['E_imp'],
                    d_wave=r['d_wave'],
                    peak_pi0_green=r['peak_pi0_green'],
                    peak_pi0_sigma_s=r.get('peak_pi0_sigma_s'),
                    im_max_dyson=r['im_max_dyson_eta001'],
                    im_max_sigma_s=r.get('im_max_sigma_s_eta001'),
                    seconds_ground=r['seconds_ground'],
                    seconds_total_green=r['seconds_total_green'],
                    seconds_total_sigma_s=r.get('seconds_total_sigma_s'),
                    pool_gib=gib,
                )
            )
        print()

    if twist:
        print('### 3. Complex Peierls Gauge Twist (`A_x = 0.01`, `complex128`, `y`-Mirror `C_s`)\n')
        ex_row = next((r for r in twist if r['unrotated_exact']), None)
        D_ref = ex_row['D_imp_per_site'] if ex_row else None
        print(
            '| GPU | Mode / Partition | `E_max` | States (`A_x > 0`) | `E(0) / t` | `[E(A_x) - E(0)] / t` | '
            '`D_imp` / site | `D_imp` error | Time (s) | Pool (GiB) |'
        )
        print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for r in sorted(twist, key=lambda x: (x['unrotated_exact'], x['emax'])):
            gpu = short_gpu(r['device']['name'])
            gib = r['pool_held_bytes_peak'] / (1024 ** 3)
            label = 'exact star (`[0,24,0]`)' if r['unrotated_exact'] else f"`{r['groups_twist']}`"
            err_s = 'exact ref' if r['unrotated_exact'] else (
                f"{100 * (r['D_imp_per_site'] - D_ref) / abs(D_ref):+.2f}%" if D_ref else '–'
            )
            print(
                f"| {gpu} | {label} | {'∞' if r['unrotated_exact'] else r['emax']} | {r['dim_twist']:,} | "
                f"{r['E_zero']:.8f} | {r['dE_twist']:.6e} | {r['D_imp_per_site']:.6f} | {err_s} | "
                f"{r['seconds_total']:.2f} | {gib:.2f} |"
            )
            summary['twist'].append(
                dict(
                    tag=r['tag'],
                    gpu=gpu,
                    unrotated_exact=r['unrotated_exact'],
                    groups_twist=r['groups_twist'],
                    emax=r['emax'],
                    dim_twist=r['dim_twist'],
                    E_zero=r['E_zero'],
                    E_twist=r['E_twist'],
                    dE_twist=r['dE_twist'],
                    D_imp_per_site=r['D_imp_per_site'],
                    D_imp_rel_err=(
                        0.0 if r['unrotated_exact'] else ((r['D_imp_per_site'] - D_ref) / abs(D_ref) if D_ref else None)
                    ),
                    seconds_total=r['seconds_total'],
                    pool_gib=gib,
                )
            )
        print()

    if near:
        print('### 4. Near-Fermi Bath-Level Causality & CDMFT Fixed-Point Map Sensitivity\n')
        print(
            '| GPU | Cut (`groups`, `E_max`) | Estimator | `max Im Sigma` (`eta=0.005t`) | Pick min/max | '
            'Matsubara `Sigma` err | Level residual (`t`) | Residual slope | Fixed-point multiplier `|d eps_prop / d eps|` |'
        )
        print('|---|---|---|---:|---:|---:|---:|---:|---:|')
        for r in near:
            gpu = short_gpu(r['device']['name'])
            p0 = r['point_0']
            jac = r['jacobian']
            cut = f"`{p0['groups']}`, `E_max={r['emax']}`"
            print(
                f"| {gpu} | exact (`{p0['dim_exact']:,}`) | exact Dyson | `<= 0` | `>= 0` | `0` | "
                f"{p0['exact']['residual']:+.2e} | {jac['exact']['residual_slope']:+.3f} | "
                f"{jac['exact']['step_multiplier']:.3f} |"
            )
            for key, title in (('dyson', 'restricted Dyson'), ('sigma_s', 'restricted `Sigma_S`')):
                print(
                    f"| {gpu} | {cut} (`{p0['dim_restricted']:,}`) | {title} | "
                    f"{p0[key]['real_max_im_sigma']:+.3e} | {p0[key]['pick_min_ratio']:+.2e} | "
                    f"{p0[key]['matsubara_max_err']:.4f} | {p0[key]['residual']:+.4f} | "
                    f"{jac[key]['residual_slope']:+.3f} | {jac[key]['step_multiplier']:.3f} |"
                )
            summary['near_fermi'].append(
                dict(
                    tag=r['tag'],
                    gpu=gpu,
                    emax=r['emax'],
                    groups=p0['groups'],
                    dim_exact=p0['dim_exact'],
                    dim_restricted=p0['dim_restricted'],
                    dyson=p0['dyson'],
                    sigma_s=p0['sigma_s'],
                    jacobian=jac,
                )
            )
        print()

    return summary


def make_plot(recs: list[dict], out_path: Path, refs_path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    refs = json.loads(refs_path.read_text())
    trunc = [r for r in recs if r['suite'] == 'truncation' and r['problem'] == '12-odd']
    scaling = [r for r in recs if r['suite'] == 'scaling']

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), dpi=160)

    # Panel A: 12-bath truncation convergence of |dE|, rel |dG|, and rel |dFx|
    ax = axes[0]
    for nact, marker, color, label_prefix in ((4, 'o', '#c0392b', '[10,4,10]'), (8, 's', '#1f77b4', '[8,8,8]')):
        rows = sorted(
            {r['emax']: r['runs'][-1] for r in trunc if r['nact'] == nact}.items(),
            key=lambda kv: kv[0],
        )
        if not rows:
            continue
        em = [k for k, _ in rows]
        dG = [abs(v['dG_rel']) for _, v in rows]
        dFx = [abs(v['dFx_rel']) for _, v in rows]
        ax.semilogy(em, dFx, marker=marker, linestyle='-', color=color, lw=1.8, label=f'{label_prefix} |ΔF_x / F_x|')
        ax.semilogy(em, dG, marker=marker, linestyle='--', color=color, lw=1.4, alpha=0.75, label=f'{label_prefix} max |ΔG| / ||G||')
    ax.set_xlabel('Max bath excitations $E_{\\max}$')
    ax.set_ylabel('Relative error vs. exact 12-bath ED')
    ax.set_title('(a) 12-bath truncation convergence')
    ax.grid(True, which='both', alpha=0.28)
    ax.legend(fontsize=7.8, frameon=True)

    # Panel B: Causality (max Im Sigma(w + i*0.01t) > 0) and Matsubara Sigma error, Dyson vs Sigma_S
    ax = axes[1]
    rows8 = sorted(
        {r['emax']: r['runs'][-1] for r in trunc if r['nact'] == 8}.items(),
        key=lambda kv: kv[0],
    )
    trunc14 = [r for r in recs if r['suite'] == 'truncation' and r['problem'] == '14-even']
    rows14 = sorted(
        {r['emax']: r['runs'][-1] for r in trunc14 if r['nact'] == 8}.items(),
        key=lambda kv: kv[0],
    )
    if rows8:
        em = [k for k, _ in rows8]
        s_dys = [v['dSigma_dyson_iw'] for _, v in rows8]
        s_sym = [v['dSigma_s_iw'] for _, v in rows8]
        pos_12 = [(k, v['im_max_dyson_eta001']) for k, v in rows8 if v['im_max_dyson_eta001'] > 0]
        if pos_12:
            ax.semilogy(
                [k for k, _ in pos_12],
                [y for _, y in pos_12],
                'o-',
                color='#d35400',
                lw=1.8,
                label='12b Dyson $\\max\\,\\mathrm{Im}\\,\\Sigma_D > 0$',
            )
        if rows14:
            pos_14 = [(k, v['im_max_dyson_eta001']) for k, v in rows14 if v['im_max_dyson_eta001'] > 0]
            if pos_14:
                ax.semilogy(
                    [k for k, _ in pos_14],
                    [y for _, y in pos_14],
                    'd:',
                    color='#c0392b',
                    lw=1.6,
                    label='14b Dyson $\\max\\,\\mathrm{Im}\\,\\Sigma_D > 0$',
                )
        ax.semilogy(em, s_dys, 's--', color='#8e44ad', lw=1.6, label='12b Dyson $\\max_{i\\omega} |\\Sigma_D - \\Sigma_{\\mathrm{ex}}|$')
        ax.semilogy(
            em,
            s_sym,
            '^-',
            color='#16a085',
            lw=1.9,
            label='12b causal $\\Sigma_S$ err ($\\mathrm{Im}\\,\\Sigma_S \\leq 0$)',
        )
    ax.set_xlabel('Max bath excitations $E_{\\max}$ ($n_{\\mathrm{act}}=8$)')
    ax.set_ylabel('Energy scale ($t$)')
    ax.set_title('(b) Dyson non-causality vs. causal $\\Sigma_S$')
    ax.grid(True, which='both', alpha=0.28)
    ax.legend(fontsize=7.3, frameon=True)

    # Panel C: Even-quadrature (pi, 0) spectral function from 8 to 20 baths
    ax = axes[2]
    w_re = np.asarray(refs['w_real'], float)
    for pkey, lbl, col, ls in (
        ('8-even', '8 baths exact (2,2,2,2)', '#95a5a6', ':'),
        ('12-even', '12 baths exact (2,4,4,2)', '#34495e', '--'),
        ('14-even', '14 baths exact (2,4,4,4)', '#2c3e50', '-.'),
    ):
        if pkey in refs['problems']:
            ax.plot(w_re, refs['problems'][pkey]['A_pi0_real'], linestyle=ls, color=col, lw=1.4, label=lbl)

    by_nb = {}
    for r in scaling:
        nb = r['nb_spatial']
        if nb not in by_nb or r['emax'] > by_nb[nb]['emax']:
            by_nb[nb] = r
    colors_sc = {16: '#1f77b4', 20: '#e74c3c', 24: '#27ae60'}
    for nb in sorted(by_nb):
        if nb <= 14:
            continue
        r = by_nb[nb]
        spec = r.get('A_pi0_sigma_s') or r['A_pi0_green']
        kind = 'Σ_S' if 'A_pi0_sigma_s' in r else 'G'
        ax.plot(
            r['w_real'],
            spec,
            color=colors_sc.get(nb, '#1f77b4'),
            lw=1.9,
            label=f"{nb} baths NORG (E_max={r['emax']}, {kind})",
        )
    ax.set_xlim(-1.5, 1.5)
    ax.set_xlabel('Frequency $\\omega / t$ ($\\eta = 0.05t$)')
    ax.set_ylabel('$A_{(\\pi,0)}(\\omega)\\; [t^{-1}]$')
    ax.set_title('(c) $(\\pi,0)$ spectrum from 8 to 20 baths')
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=7.3, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f'Saved plot -> {out_path}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--json', type=Path, default=None)
    ap.add_argument('--plot', type=Path, default=None)
    a = ap.parse_args()
    recs = load_records(a.dirs)
    summary = print_tables(recs)
    if a.json is not None:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(summary, indent=2) + '\n')
    if a.plot is not None:
        make_plot(recs, a.plot, Path(__file__).resolve().parent / 'exact_references.json')


if __name__ == '__main__':
    main()
