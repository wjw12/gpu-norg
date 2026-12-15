"""Extract compact exact reference grids from `gpu-ed`'s public archived Lehmann JSONs.

Evaluates exact ground energies, 8x8 orbital-basis and site-basis Nambu Green functions, and exact
8x8 orbital-basis cluster self-energies on fixed Matsubara and real-frequency grids for:
  - `8-even`:  nodes `(2, 2, 2, 2)` (8 spatial baths, 676,732 states)
  - `12-odd`:  nodes `(3, 3, 3, 3)` (12 spatial baths, 150,279,750 states; bath levels at e = 0)
  - `12-even`: nodes `(2, 4, 4, 2)` (12 spatial baths, 150,281,862 states)
  - `14-even`: nodes `(2, 4, 4, 4)` (14 spatial baths, 2,268,824,580 states)

Writes `benchmarks/exact_references.json` so `benchmarks/bench.py` runs self-contained anywhere
(including inside Modal containers) without needing `gpu-ed`'s large pole archives.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'examples')]

import gpu_norg as gn
from prescribed_plaquette import prescribed_plaquette

IW_CHECK = np.array([0.05, 0.2, 1.0, 5.0], dtype=float)
IW_LOG = np.round(np.geomspace(0.01, 10.0, 32), 10)
W_REAL = np.round(np.linspace(-2.0, 2.0, 401), 10)
ETA_REAL = 0.05


def _pack_complex(arr: np.ndarray) -> dict:
    return {'real': np.asarray(arr.real, float).tolist(), 'imag': np.asarray(arr.imag, float).tolist()}


def build_references(gpu_ed_conv_dir: Path) -> dict:
    mapping = {
        '8-even': ('nb8-2222.json', (2, 2, 2, 2)),
        '12-odd': ('nb12-3333.json', (3, 3, 3, 3)),
        '12-even': ('nb12-2442.json', (2, 4, 4, 2)),
        '14-even': ('nb14-2444.json', (2, 4, 4, 4)),
    }
    iz_chk = 1j * IW_CHECK
    iz_log = 1j * IW_LOG
    z_re = W_REAL + 1j * ETA_REAL

    out = {
        'iw_check': IW_CHECK.tolist(),
        'iw_log': IW_LOG.tolist(),
        'w_real': W_REAL.tolist(),
        'eta_real': ETA_REAL,
        'problems': {},
    }
    for name, (fname, nodes) in mapping.items():
        rec = json.loads((gpu_ed_conv_dir / fname).read_text())
        prob = prescribed_plaquette(nodes=nodes, U=float(rec['U']))
        K = prob.K
        cmap = prob.cluster_map

        # Build orbital-basis pole list [(W, Y_orb)] from gpu-ed's per-solver-label 2x2 blocks
        poles_orb = []
        for s_str, blk in rec['blocks'].items():
            s = int(s_str)
            W = np.asarray(blk['W'], dtype=float)
            q = np.asarray(blk['q'], dtype=float)  # shape (n_poles, 2) for (s, s + 4)
            Y = np.zeros((K, len(W)), dtype=complex)
            Y[s, :] = q[:, 0]
            Y[s + 4, :] = q[:, 1]
            poles_orb.append((W, Y))

        poles_site = [(W, cmap @ Y) for W, Y in poles_orb]
        G_site_chk = gn.green_at(poles_site, iz_chk)
        G_orb_log = gn.green_at(poles_orb, iz_log)
        S_orb_log = gn.g0_inverse(prob.T, K, iz_log) - np.linalg.inv(G_orb_log)
        G_orb_re = gn.green_at(poles_orb, z_re)
        S_orb_re = gn.g0_inverse(prob.T, K, z_re) - np.linalg.inv(G_orb_re)

        # (pi, 0) irrep is solver_label = 1 (px=1, py=0): electron component is orbital 1, hole is 1+4=5
        W_pi0 = np.asarray(rec['blocks']['1']['W'], dtype=float)
        q_pi0 = np.asarray(rec['blocks']['1']['q'], dtype=float)
        vis = q_pi0[:, 0] ** 2 > 1e-3
        gap_pi0 = [float(W_pi0[vis & (W_pi0 < 0)].max()), float(W_pi0[vis & (W_pi0 > 0)].min())]

        out['problems'][name] = {
            'nodes': list(nodes),
            'nb': int(rec['nb']),
            'U': float(rec['U']),
            'dimension': int(rec['dimension']),
            'E0': float(rec['E0']),
            'Fx_iw005': float(G_site_chk[0, 0, 5].real),
            'sigma_an_pi0_iw005': float(
                (gn.g0_inverse(prob.T, K, iz_chk[:1]) - np.linalg.inv(gn.green_at(poles_orb, iz_chk[:1])))[0, 1, 5].real
            ),
            'gap_pi0': gap_pi0,
            'G_site_check': _pack_complex(G_site_chk),
            'Sigma_orb_iw_log': _pack_complex(S_orb_log),
            'A_pi0_real': (-G_orb_re[:, 1, 1].imag / np.pi).tolist(),
            'Sigma_pi0_real': _pack_complex(S_orb_re[:, [1, 5]][:, :, [1, 5]]),
        }
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        'gpu_ed_conv_dir',
        type=Path,
        help='path to gpu-ed benchmarks/results/2026-12-09-bath-convergence directory',
    )
    ap.add_argument(
        '--out',
        type=Path,
        default=Path(__file__).resolve().parent / 'exact_references.json',
        help='output JSON file (default: benchmarks/exact_references.json)',
    )
    a = ap.parse_args()
    data = build_references(a.gpu_ed_conv_dir)
    a.out.write_text(json.dumps(data, indent=2) + '\n')
    print(f'Wrote exact references for {list(data["problems"])} to {a.out} ({a.out.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
