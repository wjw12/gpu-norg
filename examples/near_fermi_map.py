"""Self-contained demonstration of Dyson vs. Sigma_S causality and DMFT map sensitivity near a low-energy bath level.

Constructs a normal-state 2x2 one-band Hubbard plaquette (`U = 8t`, `mu = 2t`, 8 spatial bath orbitals)
where one A1 bath level sits near the Fermi level (`eps_0 = +0.03 t`, coupling `V_0 = 0.22 t`), and compares:
  1. Exact unrestricted diagonalisation (`[0, 16, 0]`);
  2. Restricted natural-orbital solve (`nact = 8` active Nambu spin-orbitals, `emax = 2`) read via
     standard Dyson `Sigma_D = G_0^-1 - G_c^-1` vs. the symmetric improved estimator `Sigma_S`.

On a one-step DMFT-like bath re-fit of the near-Fermi level from the cluster cavity hybridisation
`Delta_new(i*omega) = i*omega - T_cc - Sigma(i*omega) - G_lat^-1(i*omega)` (anchored so the exact
unrestricted map has `eps_0` as a stationary fixed point, exact residual slope `-1.0`), Dyson's
wrong-sign dipole near `eps_0` amplifies small bath displacements (`|residual slope| >> 1`), while
`Sigma_S` stays strictly causal (`Im Sigma_S <= 0`) and preserves the exact map slope (`~ -1.0`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

from gpu_norg import (
    cluster_green,
    dyson_at,
    from_impurity,
    g0_inverse,
    green_at,
    im_max,
    pick_min_ratio,
    plaquette_c2v_rotation,
    residue_min,
    self_energy,
    sigma_s_at,
    solve,
)
from prescribed_plaquette import raw_plaquette_matrices


def make_near_fermi_plaquette(eps0: float = 0.03, v0: float = 0.22, U: float = 8.0):
    """8-bath unpaired plaquette (`nodes=2`) with the lowest A1 bath level placed at `eps0`."""
    h_up, h_dn, _pair, U_vec, blab = raw_plaquette_matrices(nodes=2, U=U, pairing=False)
    # Replace the first A1 bath orbital (index 4, symmetric pattern [1,1,1,1]/2) with (eps0, v0)
    pat0 = np.ones(4, dtype=float) / 2.0
    for h in (h_up, h_dn):
        h[4, 4] = eps0
        h[:4, 4] = h[4, :4] = v0 * pat0
    O = plaquette_c2v_rotation(len(blab))
    lab = np.concatenate([np.arange(4, dtype=np.int64), blab])
    return from_impurity(h_up, h_dn, np.zeros_like(h_up), U_vec, 4, O=O, labels=lab, hole_parity=True)


def fit_near_level(delta_target: np.ndarray, iw: np.ndarray, fixed_levels: np.ndarray, fixed_couplings: np.ndarray, guess):
    """Fit `(eps0, v0)` of the near-Fermi A1 pole while holding the deep A1 pole fixed."""
    base = (fixed_couplings[None, :] ** 2 / (1j * iw[:, None] - fixed_levels[None, :])).sum(axis=1)

    def resid(x):
        e0, c0 = x
        hyb = base + (c0 ** 2) / (1j * iw - e0)
        diff = hyb - delta_target
        # Low-frequency weighted least squares matching standard Matsubara DMFT pole fits
        w = 1.0 / np.sqrt(iw)
        return np.concatenate([(diff.real * w), (diff.imag * w)])

    r = least_squares(resid, x0=np.asarray(guess, float), bounds=([-1.0, 0.01], [1.0, 1.5]), ftol=1e-13, xtol=1e-13)
    return float(r.x[0]), float(r.x[1])


def run_near_fermi_benchmark(
    eps0: float = 0.03,
    delta_eps: float = 0.004,
    v0: float = 0.22,
    nact: int = 8,
    emax: int = 2,
    backend: str = 'auto',
) -> dict:
    iw = np.geomspace(0.005, 5.0, 48)
    iz = 1j * iw
    w_real = np.linspace(-0.25, 0.25, 1001)
    z_real = w_real + 1j * 0.005  # eta = 0.005 t

    p0 = make_near_fermi_plaquette(eps0=eps0, v0=v0)
    N = p0.M

    # 1. Exact unrestricted solve across both hole-parity sectors (R = 0 and R = p0.hole_bit)
    ex_candidates = [solve(p0, N, R, nact=p0.nb, emax=0, backend=backend) for R in (0, p0.hole_bit)]
    ex = min(ex_candidates, key=lambda r: r['E'])
    R_gs = ex['sector'].R
    g_ex_orb = cluster_green(ex['sector'], ex['E'], ex['v'], steps=250, tol=1e-13)
    # Convert site-basis cluster_green back to orbital basis for direct orbital-0 (A1 up) comparison
    cmap = p0.cluster_map
    g_ex_poles_orb = [(e, cmap.conj().T @ Y) for e, Y in g_ex_orb]
    S_ex_iw = dyson_at(ex['problem'].T, p0.K, g_ex_poles_orb, iz)
    G_ex_iw = np.linalg.inv(g0_inverse(ex['problem'].T, p0.K, iz) - S_ex_iw)

    # Exact A1 hybridization in input star basis: Delta_exact(iw) = sum_{b in A1_up} |V_{0,b}|^2 / (i*w - eps_b)
    # Build stationary bath-update map: G_host^-1(iw) = G_ex^-1(iw) + Sigma_ex(iw) - Delta_input(iw),
    # so at eps = eps0 with Sigma = Sigma_ex, Delta_proposal(iw) == Delta_input(iw) identically!
    T_in = p0.T
    K = p0.K
    a1_baths = [b for b in range(p0.nb) if p0.labels[K + b] == 0]
    eps_a1 = np.array([T_in[K + b, K + b].real for b in a1_baths])
    v_a1 = np.array([abs(T_in[0, K + b]) for b in a1_baths])
    near_idx = int(np.argmin(np.abs(eps_a1 - eps0)))
    deep_mask = np.arange(len(a1_baths)) != near_idx
    fixed_e, fixed_v = eps_a1[deep_mask], v_a1[deep_mask]

    # Cavity bath recipe: given any approximate Sigma_00(iw) at displaced bath eps,
    # G_cav(iw) = [G_ex_00(iw)^-1 + Sigma_ex_00(iw) - Sigma_00(iw)]^-1 -> Delta_prop = G_cav^-1 + Sigma_00 - (i*w - T_00)
    # Actually in standard CDMFT, G_lat(iw; Sigma) = (1/N_k) sum_k [i*w - H_0(k) - Sigma(iw)]^-1 + anchor_offset(iw)
    # Using a 32x32 2D square-lattice plaquette periodization anchored at eps0 makes the map genuine CDMFT!
    kx = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    # 2x2 supercell Bloch dispersion for t=1, t'=-0.3, mu=2 in the C2v orbital basis
    sites = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
    U_c2v = cmap[:4, :4]  # site -> C2v
    H_k = []
    for qx in kx:
        for qy in kx:
            Hk_site = np.zeros((4, 4), dtype=complex)
            for i in range(4):
                Hk_site[i, i] = -2.0
            # nearest-neighbour links (within and across 2x2 supercells, period 2)
            for i, (xi, yi) in enumerate(sites):
                for dx, dy, hop in ((1, 0, -1.0), (-1, 0, -1.0), (0, 1, -1.0), (0, -1, -1.0),
                                    (1, 1, 0.3), (1, -1, 0.3), (-1, 1, 0.3), (-1, -1, 0.3)):
                    nx, ny = xi + dx, yi + dy
                    j = int((nx % 2) + 2 * (ny % 2))
                    cell_dx, cell_dy = np.floor(nx / 2.0) * 2.0, np.floor(ny / 2.0) * 2.0
                    Hk_site[i, j] += hop * np.exp(1j * (qx * cell_dx / 2.0 + qy * cell_dy / 2.0))
            H_k.append(U_c2v.T @ Hk_site @ U_c2v)
    H_k = np.asarray(H_k)  # (N_k, 4, 4)

    def cdmft_delta_a1(S_up_4x4: np.ndarray) -> np.ndarray:
        # S_up_4x4 shape (n_iw, 4, 4) in C2v cluster basis
        invG = iz[:, None, None, None] * np.eye(4)[None, None, :, :] - H_k[None, :, :, :] - S_up_4x4[:, None, :, :]
        Gloc = np.linalg.inv(invG).mean(axis=1)  # (n_iw, 4, 4)
        G0_inv_loc = np.linalg.inv(Gloc) + S_up_4x4
        # A1 component (orbital 0): i*w - T_cc[0,0] - G0_inv_loc[:, 0, 0]
        return iz - T_in[0, 0].real - G0_inv_loc[:, 0, 0]

    delta_in_0 = (v_a1[None, :] ** 2 / (iz[:, None] - eps_a1[None, :])).sum(axis=1)
    anchor_shift = delta_in_0 - cdmft_delta_a1(S_ex_iw[:, :4, :4])

    def evaluate_point(eps_val: float):
        prob = make_near_fermi_plaquette(eps0=eps_val, v0=v0)
        # Exact at eps_val
        ex_p = solve(prob, N, R_gs, nact=prob.nb, emax=0, backend=backend)
        g_ex_p = [(e, cmap.conj().T @ Y) for e, Y in cluster_green(ex_p['sector'], ex_p['E'], ex_p['v'], steps=250, tol=1e-13)]
        S_ex_p = dyson_at(ex_p['problem'].T, K, g_ex_p, iz)
        del_ex = cdmft_delta_a1(S_ex_p[:, :4, :4]) + anchor_shift
        e_prop_ex, v_prop_ex = fit_near_level(del_ex, iw, fixed_e, fixed_v, (eps_val, v0))

        # Restricted solve at (nact, emax) with multiplet closure ([0, 1, 1, 2])
        res = solve(prob, N, R_gs, nact=nact, emax=emax, backend=backend, multiplet_classes=[0, 1, 1, 2])
        se = self_energy(res['sector'], res['E'], res['v'], steps=250, tol=1e-12, site_basis=False)
        sig_s = se['sigma_s']
        g_cut = se['g_poles']

        S_dys_iw = dyson_at(res['problem'].T, K, g_cut, iz)
        S_sym_iw = sigma_s_at(sig_s, iz)

        S_dys_re = dyson_at(res['problem'].T, K, g_cut, z_real)
        S_sym_re = sigma_s_at(sig_s, z_real)

        del_dys = cdmft_delta_a1(S_dys_iw[:, :4, :4]) + anchor_shift
        del_sym = cdmft_delta_a1(S_sym_iw[:, :4, :4]) + anchor_shift
        e_prop_dys, v_prop_dys = fit_near_level(del_dys, iw, fixed_e, fixed_v, (eps_val, v0))
        e_prop_sym, v_prop_sym = fit_near_level(del_sym, iw, fixed_e, fixed_v, (eps_val, v0))

        return dict(
            eps_in=eps_val,
            dim_exact=ex_p['dim'],
            dim_restricted=res['dim'],
            groups=list(res['groups']),
            dE=float(res['E'] - ex_p['E']),
            exact=dict(eps_prop=e_prop_ex, residual=e_prop_ex - eps_val, v_prop=v_prop_ex),
            dyson=dict(
                eps_prop=e_prop_dys,
                residual=e_prop_dys - eps_val,
                v_prop=v_prop_dys,
                matsubara_max_err=float(np.abs(S_dys_iw[:, :4, :4] - S_ex_p[:, :4, :4]).max()),
                real_max_im_sigma=float(im_max(S_dys_re[:, :4, :4]).max()),
                pick_min_ratio=pick_min_ratio(S_dys_iw[:, :4, :4], iw),
            ),
            sigma_s=dict(
                eps_prop=e_prop_sym,
                residual=e_prop_sym - eps_val,
                v_prop=v_prop_sym,
                matsubara_max_err=float(np.abs(S_sym_iw[:, :4, :4] - S_ex_p[:, :4, :4]).max()),
                real_max_im_sigma=float(im_max(S_sym_re[:, :4, :4]).max()),
                residue_min_eig=residue_min(sig_s['poles']),
                pick_min_ratio=pick_min_ratio(S_sym_iw[:, :4, :4], iw),
                sum_rule=sig_s['sum_rule'],
            ),
        )

    pt0 = evaluate_point(eps0)
    pt1 = evaluate_point(eps0 - delta_eps)

    slopes = {}
    for key in ('exact', 'dyson', 'sigma_s'):
        dr = (pt0[key]['residual'] - pt1[key]['residual']) / delta_eps
        # Full-step fixed-point multiplier |1 + d(residual)/d(eps)| = |d(eps_prop)/d(eps)|
        mult = abs((pt0[key]['eps_prop'] - pt1[key]['eps_prop']) / delta_eps)
        slopes[key] = dict(residual_slope=float(dr), step_multiplier=float(mult))

    return dict(
        eps0=eps0,
        delta_eps=delta_eps,
        v0=v0,
        nact=nact,
        emax=emax,
        point_0=pt0,
        point_shifted=pt1,
        jacobian=slopes,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--backend', choices=('auto', 'gpu', 'cpu'), default='auto')
    ap.add_argument('--nact', type=int, default=8)
    ap.add_argument('--emax', type=int, default=2)
    a = ap.parse_args()
    rec = run_near_fermi_benchmark(nact=a.nact, emax=a.emax, backend=a.backend)
    print(json.dumps(rec, indent=2))
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=2) + '\n')


if __name__ == '__main__':
    main()
