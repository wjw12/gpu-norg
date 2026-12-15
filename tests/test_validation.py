"""Scientific reference validations for `gpu_norg`.

Tests exact solvable limits (`U = 0`), published restricted Hilbert-space dimensions, equivalence
with an independent physical-electron Jordan-Wigner solver under complex Peierls twists, CPU-vs-GPU
element-by-element agreement, natural-orbital unitary invariance, symmetry-multiplet active-space
closure and Z_2 hole parity, Sigma_S Gram-residue causality (with and without reorthogonalisation),
and single-space GPU device memory release across orbital rotations.
"""
from __future__ import annotations

import json
from math import comb
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'examples'), str(ROOT / 'tests')]

import gpu_norg as gn
from dense_reference import solve_dense_reference
from prescribed_plaquette import prescribed_plaquette, raw_plaquette_matrices

ZS = np.array([0.05j, 0.3j, 1.1j, 4.0j, 0.4 + 0.2j])


def _has_gpu() -> bool:
    return gn.default_backend() == 'gpu'


def _random_c2v(nb: int, seed: int = 11, U: float = 8.0, pairing: bool = True):
    rng = np.random.default_rng(seed)
    ns = 4
    M = ns + nb
    h = np.zeros((M, M), dtype=float)
    D = np.zeros((M, M), dtype=float)
    t, tp, ec = rng.uniform(0.5, 1.0), rng.uniform(-0.4, 0.4), rng.uniform(-3.0, -1.0)
    for i, j in ((0, 1), (2, 3), (0, 2), (1, 3)):
        h[i, j] = h[j, i] = -t
    for i, j in ((0, 3), (1, 2)):
        h[i, j] = h[j, i] = -tp
    h[range(ns), range(ns)] = ec
    if pairing:
        dd, ds = rng.uniform(0.1, 0.3), rng.uniform(-0.1, 0.1)
        for i, j in ((0, 1), (2, 3)):
            D[i, j] = D[j, i] = dd
        for i, j in ((0, 2), (1, 3)):
            D[i, j] = D[j, i] = -dd
        D[range(ns), range(ns)] = ds
    for k in range(nb):
        q = ns + k
        h[q, q] = rng.uniform(-2.0, 2.0)
        h[:ns, q] = h[q, :ns] = rng.uniform(0.3, 1.0) * gn.PLAQUETTE_PAT[:, k % 4] / 2.0
        if pairing:
            D[:ns, q] = rng.uniform(-0.3, 0.3) * gn.PLAQUETTE_PAT[:, k % 4] / 2.0
            D[q, :ns] = rng.uniform(-0.3, 0.3) * gn.PLAQUETTE_PAT[:, k % 4] / 2.0
    zeta = np.concatenate([np.full(ns, rng.uniform(-0.2, 0.2)), rng.uniform(-0.2, 0.2, nb)])
    O = gn.plaquette_c2v_rotation(nb)
    labels = np.array(list(range(4)) + [k % 4 for k in range(nb)], dtype=np.int64)
    return h, h + np.diag(zeta), D, np.full(ns, float(U)), O, labels


def test_published_norg_dimension():
    """Wang et al. (2026): 8 cluster + [10 full, 4 active, 10 empty] bath Nambu spin-orbitals, emax=5, N=16."""
    sp = gn.BathSpace(10, 4, 10, 5, np.zeros(24, dtype=int))
    cl = gn.ClusterSpace(8, np.zeros(8, dtype=int))
    dim = sum(
        (b - a) * (sp.classes[(16 - n, 0)][1] - sp.classes[(16 - n, 0)][0])
        for (n, _l), (a, b) in cl.classes.items()
        if (16 - n, 0) in sp.classes
    )
    assert dim == 13_489_782
    assert round(dim / 1e5) == 135
    assert comb(32, 16) == 601_080_390


def test_u0_quadratic_limit():
    """At U = 0, E0 matches filled negative Nambu eigenvalues + Tr(h_dn), G matches (z - T)^-1, and Sigma_S == 0."""
    p = prescribed_plaquette(nodes=1, U=0.0, twist_ax=0.02)
    evals, _ = np.linalg.eigh(p.T)
    e_exact = p.const + float(np.sort(evals)[: p.M].sum())
    runs = [gn.solve(p, p.M, R, nact=p.nb, emax=0, backend='cpu') for R in (0, 1)]
    r = min(runs, key=lambda x: x['E'])
    assert abs(r['E'] - e_exact) < 1e-12

    G_full = np.linalg.inv(ZS[:, None, None] * np.eye(p.T.shape[0])[None] - r['problem'].T[None])
    cmap = r['problem'].cluster_map
    G_site_exact = np.einsum('Aa,zab,Bb->zAB', cmap, G_full[:, : p.K, : p.K], cmap.conj())
    G_num = gn.green_at(gn.cluster_green(r['sector'], r['E'], r['v'], steps=120, tol=1e-13), ZS)
    assert float(np.abs(G_num - G_site_exact).max()) < 1e-11

    se = gn.self_energy(r['sector'], r['E'], r['v'], steps=120, tol=1e-13)
    S_num = gn.sigma_s_at(se['sigma_s'], ZS)
    assert float(np.abs(S_num).max()) < 1e-13


def test_dense_jordan_wigner_complex_twist_and_scalar_green():
    """4+2 orbitals with complex Peierls twist A_x = 0.02 against independent physical-electron JW oracle."""
    h_up, h_dn, D, U, O, lab = _random_c2v(2)
    # Ensure both y-mirror parities (bit 1 = 0 and 1) appear in the 2 bath orbitals
    lab[-1] = 2
    h_up[:4, -1] = h_up[-1, :4] = 0.45 * gn.PLAQUETTE_PAT[:, 2] / 2.0
    h_dn[:4, -1] = h_dn[-1, :4] = 0.45 * gn.PLAQUETTE_PAT[:, 2] / 2.0
    D[:4, -1] = D[-1, :4] = -0.18 * gn.PLAQUETTE_PAT[:, 2] / 2.0
    h_up_t, h_dn_t = gn.peierls_twist(h_up, h_dn, ax=0.02)
    E_ref, G_ref = solve_dense_reference(h_up_t, h_dn_t, D, U, 4, ZS)

    for Orot, labels, Rs in ((None, None, [0]), (O, lab >> 1, [0, 1])):
        p = gn.from_impurity(h_up_t, h_dn_t, D, U, 4, O=Orot, labels=labels)
        r = min((gn.solve(p, 6, R, nact=4, emax=0, backend='cpu') for R in Rs), key=lambda x: x['E'])
        assert abs(r['E'] - E_ref) < 1e-11
        Gb = gn.green_at(gn.cluster_green(r['sector'], r['E'], r['v'], steps=200, tol=1e-13, method='block'), ZS)
        Gs = gn.green_at(
            gn.cluster_green(r['sector'], r['E'], r['v'], steps=350, tol=1e-13, method='scalar', zs=ZS), ZS
        )
        assert float(np.abs(Gb - G_ref).max()) < 1e-10
        assert float(np.abs(Gs - G_ref).max()) < 1e-10

        # Unrestricted Sigma_S must equal exact Dyson Sigma_D to machine precision
        se = gn.self_energy(r['sector'], r['E'], r['v'], steps=200, tol=1e-13)
        S_sym = gn.sigma_s_at(se['sigma_s'], ZS)
        S_dys = gn.dyson_at(r['problem'].T, p.K, se['g_poles'], ZS)
        assert float(np.abs(S_sym - S_dys).max()) < 1e-10


def test_natural_orbital_rotation_invariance():
    """In the unrestricted space, natural-orbital rotation preserves E0 and G(z) and diagonalises the bath RDM."""
    h_up, h_dn, D, U, O, lab = _random_c2v(4)
    h_up_t, h_dn_t = gn.peierls_twist(h_up, h_dn, ax=0.01)
    p = gn.from_impurity(h_up_t, h_dn_t, D, U, 4, O=O, labels=lab >> 1)
    u0 = min((gn.solve_unrotated(p, 8, R, backend='cpu') for R in (0, 1)), key=lambda x: x['E'])
    G0 = gn.green_at(gn.cluster_green(u0['sector'], u0['E'], u0['v'], steps=250, tol=1e-13), ZS)

    r = gn.solve(p, 8, u0['sector'].R, nact=8, emax=0, maxit=4, backend='cpu')
    G1 = gn.green_at(gn.cluster_green(r['sector'], r['E'], r['v'], steps=250, tol=1e-13), ZS)
    Dm = r['sector'].bath_rdm(r['v'])
    assert abs(u0['E'] - r['E']) < 1e-12
    assert float(np.abs(G0 - G1).max()) < 1e-10
    assert float(np.abs(Dm - np.diag(np.diag(Dm))).max()) < 1e-11


def test_hole_parity_and_multiplet_closure():
    """With pairing=0, Z_2 hole parity preserves exact normal-state ground energy, zeroes anomalous G, and keeps spin symmetry."""
    p_plain = prescribed_plaquette(nodes=1, pairing=False, hole_parity=False)
    p_hp = prescribed_plaquette(nodes=1, pairing=False, hole_parity=True)

    ex_plain = min((gn.solve(p_plain, p_plain.M, R, nact=p_plain.nb, emax=0, backend='cpu') for R in range(4)), key=lambda x: x['E'])
    ex_hp = min(
        (gn.solve(p_hp, p_hp.M, R, nact=p_hp.nb, emax=0, backend='cpu') for R in range(8)),
        key=lambda x: x['E'],
    )
    assert abs(ex_plain['E'] - ex_hp['E']) < 1e-12
    assert ex_hp['dim'] < ex_plain['dim']

    # Under multiplet-closed truncation (cap=5 on a C4-symmetric state), active size rounds to a closed multiplet (4)
    r_cut = gn.solve(p_hp, p_hp.M, ex_hp['sector'].R, nact=5, emax=1, backend='cpu', multiplet_classes=[0, 1, 1, 2])
    assert r_cut['groups'][1] in (2, 4)
    G_cut = gn.green_at(gn.cluster_green(r_cut['sector'], r_cut['E'], r_cut['v'], steps=150), ZS)
    # Anomalous off-diagonal 4x4 block must vanish identically, and G_up(x,x) == G_up(y,y) by C4 symmetry
    assert float(np.abs(G_cut[:, :4, 4:]).max()) == 0.0
    # Site 1 is (1,0), site 2 is (0,1): C4 symmetry requires G[:, 1, 1] == G[:, 2, 2]
    assert float(np.abs(G_cut[:, 1, 1] - G_cut[:, 2, 2]).max()) < 1e-11


def test_sigma_s_causality_schur_embedding_and_ghost_poles():
    """In a truncated space where Dyson Sigma_D goes non-causal (Im Sigma_D > 0), Sigma_S stays strictly causal even without reorthogonalisation."""
    p = prescribed_plaquette(nodes=1, U=8.0)  # 4 sites + 4 baths (8 bath spin-orbitals)
    r = gn.solve(p, p.M, 0, nact=2, emax=1, backend='cpu', closed=False)
    se_reorth = gn.self_energy(r['sector'], r['E'], r['v'], steps=90, tol=1e-12, reorth=True)
    se_ghost = gn.self_energy(r['sector'], r['E'], r['v'], steps=160, tol=1e-12, reorth=False)

    sig = se_reorth['sigma_s']
    assert sig['sum_rule'] < 1e-13
    assert gn.residue_min(sig['poles']) >= -1e-15
    assert gn.residue_min(se_ghost['sigma_s']['poles']) >= -1e-15
    assert gn.schur_check(se_reorth['augmented'], sig, p.K, ZS) < 1e-11

    w_real = np.linspace(-6.0, 6.0, 1201) + 1j * 0.005
    S_sym_re = gn.sigma_s_at(sig, w_real)
    S_ghost_re = gn.sigma_s_at(se_ghost['sigma_s'], w_real)
    S_dys_re = gn.dyson_at(r['problem'].T, p.K, se_reorth['g_poles'], w_real)

    assert float(gn.im_max(S_sym_re).max()) <= 1e-13
    assert float(gn.im_max(S_ghost_re).max()) <= 1e-13
    assert float(np.abs(gn.sigma_s_at(sig, ZS) - gn.sigma_s_at(se_ghost['sigma_s'], ZS)).max()) < 1e-10
    # Dyson violates causality in this cut space
    assert float(gn.im_max(S_dys_re).max()) > 0.1

    iw = np.geomspace(0.01, 10.0, 24)
    assert gn.pick_min_ratio(gn.sigma_s_at(sig, 1j * iw), iw) >= -1e-12

    # Auxiliary Green embedding G_S = (G_0^-1 - Sigma_S)^-1 recovers Sigma_S identically through Dyson
    gs_poles = gn.green_s_poles(r['problem'].T, p.K, r['problem'].labels, sig)
    S_roundtrip = gn.dyson_at(r['problem'].T, p.K, gs_poles, ZS)
    assert float(np.abs(S_roundtrip - gn.sigma_s_at(sig, ZS)).max()) < 1e-11

    # Passing site-basis sigma_s to green_s_poles must raise ValueError rather than silently dropping poles;
    # passing cmap=p.cluster_map to dyson_at rotates site-basis g_poles back to the orbital basis cleanly.
    se_site = gn.self_energy(r['sector'], r['E'], r['v'], steps=90, tol=1e-12, reorth=True, site_basis=True)
    with pytest.raises(ValueError, match='orbital-basis'):
        gn.green_s_poles(r['problem'].T, p.K, r['problem'].labels, se_site['sigma_s'])
    S_dys_from_site = gn.dyson_at(r['problem'].T, p.K, se_site['g_poles'], ZS, cmap=p.cluster_map)
    S_dys_from_orb = gn.dyson_at(r['problem'].T, p.K, se_reorth['g_poles'], ZS)
    assert float(np.abs(S_dys_from_site - S_dys_from_orb).max()) < 1e-12


@pytest.mark.skipif(not _has_gpu(), reason='CUDA GPU not available')
def test_gpu_matches_cpu_elementwise_and_releases_memory(tmp_path):
    """GPU and CPU engines match to ~1e-13 on complex-twisted products, RDM, NORG solve, Sigma_S, and CLI; single-space release prevents VRAM accumulation."""
    import cupy as cp
    from gpu_norg.gpu import GpuEngine, _ENGINES_BY_SPACE, release_space

    h_up, h_dn, D, U, O, lab = _random_c2v(4)
    h_up_t, h_dn_t = gn.peierls_twist(h_up, h_dn, ax=0.015)
    p = gn.from_impurity(h_up_t, h_dn_t, D, U, 4, O=O, labels=lab >> 1)

    # 1. Direct operator, matmat, apply_cluster, and bath_rdm check on a truncated space (including emax=0 edge)
    for groups, emax in (((2, 4, 2), 1), ((4, 0, 4), 0)):
        sp = gn.BathSpace(*groups, emax, p.labels[p.K:])
        ec = gn.Engine(p, sp).sector(8, 0)
        eg = GpuEngine(p, sp).sector(8, 0)
        assert ec.dim == eg.dim and ec.dim > 0
        rng = np.random.default_rng(7)
        x = rng.standard_normal((ec.dim, 2)) + 1j * rng.standard_normal((ec.dim, 2))
        yc = ec.matmat(x)
        yg = cp.asnumpy(eg.matmat(cp.asarray(x)))
        assert float(np.linalg.norm(yc - yg) / np.linalg.norm(yc)) < 1e-14

        v_unit = x[:, 0] / np.linalg.norm(x[:, 0])
        dc = ec.bath_rdm(v_unit)
        dg = eg.bath_rdm(cp.asarray(v_unit))
        assert float(np.abs(dc - dg).max()) < 1e-14

        for k in (0, 5):
            for dag in (True, False):
                _sc, wc = ec.apply_cluster(x[:, 0], k, dag)
                _sg, wg = eg.apply_cluster(cp.asarray(x[:, 0]), k, dag)
                if wc is None:
                    assert wg is None
                else:
                    assert float(np.linalg.norm(wc - cp.asnumpy(wg))) < 1e-14
        release_space(sp)

    # 2. Full NORG solve + Sigma_S CPU vs GPU agreement
    rc = gn.solve(p, 8, 0, nact=4, emax=1, backend='cpu', closed=False)
    rg = gn.solve(p, 8, 0, nact=4, emax=1, backend='gpu', closed=False)
    assert abs(rc['E'] - rg['E']) < 1e-11
    sec_c = gn.self_energy(rc['sector'], rc['E'], rc['v'], steps=80, tol=1e-12)
    sec_g = gn.self_energy(rg['sector'], rg['E'], rg['v'], steps=80, tol=1e-12)
    Sc = gn.sigma_s_at(sec_c['sigma_s'], ZS)
    Sg = gn.sigma_s_at(sec_g['sigma_s'], ZS)
    assert float(np.abs(Sc - Sg).max()) < 1e-9
    release_space(rg['sector'].eng.space)

    # 3. Single-space memory stability: solving 4 distinct partitions sequentially must not accumulate device tables
    pool = cp.get_default_memory_pool()
    gn.free_device_pool()
    used_after = []
    for nact in (2, 4, 2, 4):
        r_tmp = gn.solve(p, 8, 0, nact=nact, emax=1, backend='gpu', closed=False)
        sp_tmp = r_tmp['sector'].eng.space
        del r_tmp
        release_space(sp_tmp)
        used_after.append(pool.used_bytes())
    assert used_after[-1] <= used_after[0] + 65536
    assert len(_ENGINES_BY_SPACE) == 0

    # 4. NPZ + CLI round-trip check
    inp = tmp_path / 'prob.npz'
    out = tmp_path / 'sol.npz'
    summary = tmp_path / 'sum.json'
    h_u, h_d, pair, U_v, bl = raw_plaquette_matrices(nodes=2)
    gn.write_problem_npz(inp, h_u, h_d, pair, U_v, ns=4, bath_labels=bl)
    from gpu_norg.cli import main as cli_main
    rc_cli = cli_main([str(inp), str(out), '--nact', '16', '--emax', '0', '--backend', 'gpu', '--sigma-s', '--json', str(summary)])
    assert rc_cli == 0
    meta = json.loads(summary.read_text())
    # Exact 8-bath prescribed plaquette ground energy from gpu-ed BENCHMARK.md: -18.819896102929974
    assert abs(meta['E0'] - (-18.819896102929974)) < 1e-10

    # 5. Isolated cluster (nb == 0), hole-parity idempotence, and GPU scalar_lanczos with real vector on complex engine
    h1 = np.array([[-1.5]])
    p0 = gn.from_impurity(h1, h1, np.zeros((1, 1)), [4.0], ns=1, hole_parity=True)
    assert gn.with_hole_parity(p0).hole_bit == p0.hole_bit
    r0_c = gn.solve(p0, 1, p0.hole_bit, nact=0, emax=0, backend='cpu')
    r0_g = gn.solve(p0, 1, p0.hole_bit, nact=0, emax=0, backend='gpu')
    assert abs(r0_c['E'] - r0_g['E']) < 1e-14
    release_space(r0_g['sector'].eng.space)

    h2_c = np.array([[-1.0, -0.5 + 0.2j], [-0.5 - 0.2j, -1.0]])
    p_cplx = gn.from_impurity(h2_c, h2_c, np.zeros((2, 2)), [3.0], ns=1)
    sp_cplx = gn.BathSpace(0, 2, 0, 0, p_cplx.labels[p_cplx.K:])
    sec_c_eng = gn.Engine(p_cplx, sp_cplx).sector(2, 0)
    sec_g_eng = GpuEngine(p_cplx, sp_cplx).sector(2, 0)
    v_real = np.ones(sec_c_eng.dim, dtype=np.float64) / np.sqrt(sec_c_eng.dim)
    gc_sc = gn.green_at(gn.cluster_green(sec_c_eng, -2.0, v_real, steps=20, method='scalar'), ZS)
    gg_sc = gn.green_at(gn.cluster_green(sec_g_eng, -2.0, cp.asarray(v_real), steps=20, method='scalar'), ZS)
    assert float(np.abs(gc_sc - gg_sc).max()) < 1e-13
    release_space(sp_cplx)
