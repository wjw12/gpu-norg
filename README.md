# gpu-norg

`gpu-norg` is a matrix-free GPU and CPU natural-orbital active-space impurity solver
(NORG) for normal and superconducting quantum cluster problems in dynamical mean-field
theory (DMFT / CDMFT). Given an interacting cluster coupled to a discrete bath in real
or complex Nambu form, it computes:

- the self-consistent natural-orbital active-space ground state;
- the Nambu cluster Green function (normal and anomalous) in Lehmann pole form;
- the discrete symmetric self-energy Σ_S in pole form, guaranteed to remain strictly
  causal (Im Σ_S ≤ 0 in the upper half-plane) at any active-space truncation.

## Physics background

Cluster extensions of dynamical mean-field theory—such as the 2×2 Hubbard plaquette for
strongly correlated d-wave superconductors—map a lattice problem onto a small
interacting cluster coupled to an effective fermionic bath. Exact diagonalisation (ED)
solves the resulting impurity model at zero temperature with no sign problem and direct
access to real-frequency spectra, but the Hilbert space grows exponentially with the
number of bath orbitals. On a single GPU, full-sector exact diagonalisation (as in our
companion solver [`gpu-ed`](https://github.com/wjw12/gpu-ed)) reaches 12–14 spatial bath
orbitals for real, zero-twist plaquettes, while 16–20 bath orbitals or symmetry-lowering
complex Peierls gauge twists quickly exceed single-GPU memory.

Natural-orbital active-space truncation (NORG) exploits the fact that most bath natural
orbitals far from the Fermi level remain nearly full or nearly empty. Rotating the bath
self-consistently into its one-particle natural-orbital basis and restricting
excitations outside a small active shell compresses the Hilbert space by orders of
magnitude while leaving the cluster and active bath orbitals unrestricted.

In any truncated bath space, however, extracting the self-energy from Dyson's equation
(Σ_D = G₀⁻¹ − G⁻¹) can violate causality (Im Σ_D > 0) because the truncated bath poles
no longer cancel the full physical hybridisation, destabilising DMFT bath updates when a
bath level sits near the Fermi energy. The symmetric discrete estimator Σ_S
(Kugler 2022; Začinskis et al. 2026), extended here to paired Nambu clusters on both CPU
and GPU, avoids Dyson subtraction altogether by building the self-energy directly from
cluster interaction commutators, keeping the self-energy strictly causal at every
truncation level.

**When to use `gpu-ed` vs. `gpu-norg`:** For real, zero-twist 4-site C2v plaquettes up
to 12–14 spatial bath orbitals where an exact answer fits in GPU memory,
[`gpu-ed`](https://github.com/wjw12/gpu-ed) is exact and faster (8.4 s at 12 baths on
H100). Use `gpu-norg` when scaling to 16–20+ spatial bath orbitals, running 12–16 baths
on a 16 GB desktop GPU, applying complex Peierls gauge twists, or needing a strictly
causal discrete self-energy in a truncated bath space.

## Headline results

Benchmarked on the analytic U = 8t, t′ = −0.3t superconducting 2×2 plaquette in
[`examples/prescribed_plaquette.py`](examples/prescribed_plaquette.py) (matching
`gpu-ed` at 8–14 bath orbitals and extending to 16 and 20 bath orbitals, keeping 8
active Nambu bath spin-orbitals):

| Spatial baths | E_max | Restricted states (exact C2v sector) | GPU | Solve + G | Solve + G + Σ_S | GPU memory | Accuracy |
|---:|---:|---|---|---:|---:|---:|---|
| 12 | 4 | 6.15M (1.50 × 10⁸) | H100 80GB | **11.9 s** | **25.6 s** | 1.6 GiB | ΔE = 6.4×10⁻⁷ t, pairing err +0.05% |
| 14 | 4 | 14.9M (2.27 × 10⁹) | H100 80GB | **33.0 s** | **65.5 s** | 5.1 GiB | ΔE = 9.0×10⁻⁵ t, pairing err +0.18% |
| 16 | 3 | 5.81M (3.45 × 10¹⁰) | RTX 4060 Ti 16GB | 84.8 s | 185 s | 1.6 GiB | d-wave pair 0.0277 (0.0262 at E_max = 5) |
| 16 | 5 | 127M (3.45 × 10¹⁰) | H100 80GB | **5 min 32 s** | **10 min 21 s** | 34.7 GiB | ΔE_imp = 9.6×10⁻⁵ t vs. E_max = 4, causal Σ_S |
| 20 | 4 | 97.5M (8.06 × 10¹²) | H100 80GB | **5 min 15 s** | **9 min 21 s** | 33.7 GiB | 6 bath levels per antinodal irrep, causal Σ_S |

The 12- and 14-bath times are warm in-process runs; the 16- and 20-bath times are single
cold runs (including ~4–8 s of CUDA kernel compilation). Full sweeps across E_max,
active-space sizes, and RTX 4060 Ti / A100 / H100 GPUs are in
[BENCHMARK.md](BENCHMARK.md).

## Truncation accuracy, causality, and bath scaling

![Truncation convergence, Dyson non-causality vs. causal Sigma_S, and 8-to-20-bath antinodal spectra](docs/truncation_and_causality.png)

- **Active-space size controls pairing accuracy (panel a).** On the 12-bath plaquette,
  keeping 8 active Nambu bath spin-orbitals (one particle–hole doublet per C2v irrep)
  reproduces the exact anomalous pairing amplitude to 1.2% at E_max = 3 (85× fewer
  states than exact ED), 0.05% at E_max = 4, and < 0.01% at E_max = 5. Keeping only 4
  active spin-orbitals leaves large pairing errors until high E_max.
- **Σ_S removes Dyson non-causality and stabilises near-Fermi bath updates (panel b).**
  On truncated wavefunctions, Dyson's Σ_D produces non-causal spikes (Im Σ_D > 0) even
  at 16-bath E_max = 5. On the same ground states, Σ_S stays strictly causal everywhere
  and cuts the 12-bath Matsubara self-energy error by roughly three orders of magnitude.
  In the near-Fermi bath-level test ([`examples/near_fermi_map.py`](examples/near_fermi_map.py)),
  Dyson's wrong-sign dipole turns a contractive one-step CDMFT bath update unstable
  (step multiplier 25.6), whereas Σ_S restores the exact contractive slope (0.009 vs.
  0.003 exact).
- **Antinodal spectra up to 20 bath orbitals (panel c).** The 16-bath NORG Σ_S spectrum
  at (π, 0) closely tracks the exact 12- and 14-bath `gpu-ed` curves (all sharing 4
  Gauss–Legendre levels in the antinodal irrep), while 20 bath orbitals refines the
  antinodal quadrature to 6 levels per irrep within 33.7 GiB of GPU memory.

### Complex Peierls gauge twist

Applying a complex Peierls phase (A_x = 0.01) along x-links breaks x-mirror symmetry and
makes the Hamiltonian complex Hermitian. In the unrotated star basis,
`gpu_norg.solve_unrotated` skips the bath-hop loop and solves the exact untruncated
12-bath twisted sector (300.5M complex states) in 104 s on one H100, providing an exact
reference for the impurity phase stiffness D_imp = (1/4) d²E / dA_x²:

| Mode (12 baths, A_x = 0.01) | E_max | Twisted states | D_imp / site | Error vs. exact | H100 time | GPU memory |
|---|---:|---:|---:|---:|---:|---:|
| NORG, 8 active spin-orbitals | 4 | 12.3M | −0.01554 | wrong sign | 16.3 s | 1.2 GiB |
| NORG, 8 active spin-orbitals | 5 | 32.7M | 0.012171 | **+0.002%** | **28.3 s** | 3.2 GiB |
| NORG, 8 active spin-orbitals | 6 | 69.4M | 0.012171 | **+0.0001%** | **65.5 s** | 7.7 GiB |
| Exact star basis (untruncated) | ∞ | 300.5M | 0.012171 | exact ref | 103.9 s | 24.6 GiB |

Because the physical twist energy shift at A_x = 0.01 is small (2.4 × 10⁻⁶ t),
finite-difference stiffness fails when the variational truncation error exceeds that
shift (E_max ≤ 4) and snaps onto the exact value once E_max ≥ 5 pushes the truncation
error below it.

## Hamiltonian and method

`gpu-norg` works in single-species Nambu form with hole operators f_q = d†_q:

```text
H = Tr h↓ + (c, f)† [[h↑, Δ], [Δ†, −h↓ᵀ]] (c, f) + Σ_i U_i n_{i↑} n_{i↓}
```

- **Matrix-free product engine.** States factor as |cluster⟩ ⊗ |bath⟩, with an
  unrestricted cluster and a 64-bit restricted bath (up to 32 spatial bath orbitals)
  partitioned into `[nearly full | active | nearly empty]` with at most E_max
  excitations outside the active shell. On the GPU, bath hops in the rotated
  natural-orbital basis are generated on the fly from a single-flip neighbour table,
  requiring no stored sparse matrix.
- **Symmetry preservation.** When pairing vanishes (Δ = 0), `--hole-parity`
  (`with_hole_parity`) enforces Z₂ conservation of down-spin parity so natural-orbital
  rotations cannot mix particles and holes (note that states with odd M − N_↓ carry the
  hole-parity bit in sector label R). Multiplet-closed partitioning (`--closed` /
  `partition_closed`) keeps partner spin and point-group orbitals together so active-set
  cutoffs do not split degenerate irreps.
- **Symmetric causal self-energy Σ_S.** `gpu_norg.self_energy` runs block Lanczos on the
  augmented cluster operators (a_k, [a_k, H_int]) (width 2 per irrep in the normal
  state, width 4 in the paired Nambu state, on both CPU and GPU) and diagonalises the
  Schur complement to obtain positive-semidefinite poles for Σ_S together with G in a
  single pass.

## Limitations

- **When `gpu-ed` is preferable.** For exact solutions of real, zero-twist 4-site C2v
  plaquettes up to 14 spatial bath orbitals, use [`gpu-ed`](https://github.com/wjw12/gpu-ed).
- **Cost and scope of Σ_S.** Computing Σ_S doubles the block-Lanczos width relative to
  G alone (~2× Krylov memory and roughly 1.8–2.1× total solve time on large H100/A100
  runs). While Σ_S removes Dyson non-causality, it does not remove ground-state
  truncation error, and at finite E_max the auxiliary Green function
  G_S = (G₀⁻¹ − Σ_S)⁻¹ differs from G_c (check filling or chemical potential as E_max
  varies).
- **Bath-size ceiling.** 64-bit bath bitstrings cap the bath at 32 spatial bath orbitals
  (64 Nambu spin-orbitals).

## Validation

The test suite (`pytest -q`, verified on CPU, RTX 4060 Ti, and Modal L4) checks:

- published NORG Hilbert-space dimensions (Wang et al. 2026; He & Lu 2014);
- exact non-interacting U = 0 Nambu Green functions (< 10⁻¹²);
- an independent dense Jordan–Wigner solver under a complex Peierls twist (< 10⁻¹¹);
- natural-orbital unitary invariance, Z₂ hole parity, and C4 multiplet closure;
- strict Σ_S causality, sum rules, and Schur-complement identity in truncated spaces
  where Dyson Σ_D goes non-causal;
- elementwise CPU vs. GPU agreement (< 10⁻¹⁴ on matrix-vector products and bath RDM),
  cycle-free GPU memory release across changing partitions, and an exact 8-bath CLI
  round-trip against `gpu-ed`.

Cross-GPU benchmark solves agree across RTX 4060 Ti, A100, and H100 to 8.5 × 10⁻¹⁴ t in
ground energy and 6.7 × 10⁻¹³ in pairing and Σ_S.

## Installation

Python 3.10+ with NumPy and SciPy is required. The CPU backend runs out of the box; the
GPU backend requires an NVIDIA GPU and a CuPy wheel matching your CUDA version:

```bash
# CUDA 13.x
pip install '.[cuda13]'

# or CUDA 12.x
pip install '.[cuda12]'

# CPU-only or externally managed CuPy, with test dependencies
pip install -e '.[test]'
```

## Quick start

Command line (`gpu-ed`-compatible NPZ input):

```bash
python examples/write_synthetic_problem.py /tmp/problem.npz
gpu-norg-solve /tmp/problem.npz /tmp/solution.npz --nact 8 --emax 4 --sigma-s --json /tmp/summary.json
```

Python API:

```python
import numpy as np
import gpu_norg as gn

prob = gn.read_problem_npz('/tmp/problem.npz')  # auto-detects C2v or y-mirror symmetry
res = gn.solve(prob, N=prob.M, R=0, nact=8, emax=4, backend='auto')

# Causal discrete Sigma_S and cluster Green-function poles in one pass
se = gn.self_energy(res['sector'], res['E'], res['v'], steps=200, site_basis=True)
zs = 1j * np.array([0.05, 0.2, 1.0, 5.0])
G = gn.green_at(se['g_poles'], zs)
Sigma_S = gn.sigma_s_at(se['sigma_s'], zs)

print(res['E'], res['groups'], res['dim'], se['sigma_s']['sum_rule'])
```

### NPZ input format

Compatible with `gpu-ed` archives, extended to complex Hermitian `T` and arbitrary
cluster site counts `ns`:

| key | shape | meaning |
|---|---|---|
| `ns` | scalar | cluster spatial sites |
| `nb` | scalar | spatial bath orbitals (at most 32) |
| `T` | `(2(ns+nb), 2(ns+nb))` real or complex | Hermitian Nambu one-body matrix ordered `[cluster up, cluster down-hole, bath up, bath down-hole]` |
| `inter` | `(ns, 3)` real | rows `(i, i+ns+nb, U_i)` for on-site cluster Hubbard interactions |
| `sites` | `(ns, 3)` integer, optional | cluster site coordinates |
| `bath_labels` | `(nb,)` integer, optional | bath symmetry labels (`0..3` for 4-site C2v / y-mirror auto-detection; ignored when `ns ≠ 4` or `symmetry='none'`) |

## Background and references

See [docs/references.md](docs/references.md) for verified citations on cluster ED, NORG,
and equation-of-motion / symmetric discrete self-energy estimators, and a comparison
with `gpu-ed`, `iNORG`, `PyQCM`, `EDIpack`, and `TRIQS`.

## Citing

If you use `gpu-norg`, please cite it using [CITATION.cff](CITATION.cff).

## License

Apache-2.0. See [LICENSE](LICENSE).
