"""Write a small synthetic 4-site + 8-bath NPZ impurity problem for quick-start testing."""
from __future__ import annotations

import sys
from pathlib import Path
from gpu_norg.io import write_problem_npz
from prescribed_plaquette import raw_plaquette_matrices


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/tmp/problem.npz')
    h_up, h_dn, pair, U_vec, blab = raw_plaquette_matrices(nodes=2)
    write_problem_npz(out, h_up, h_dn, pair, U_vec, ns=4, bath_labels=blab)
    print(f'Wrote 4-site, 8-bath synthetic plaquette problem to {out}')


if __name__ == '__main__':
    main()
