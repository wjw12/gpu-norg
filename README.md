# gpu-norg

`gpu-norg` is a matrix-free GPU and CPU natural-orbital active-space impurity solver
(NORG) for superconducting and normal-state quantum cluster problems in dynamical
mean-field theory (DMFT / CDMFT). Given a cluster coupled to a discrete bath in
real or complex Nambu form, it computes:

- the self-consistent natural-orbital active-space ground state in a chosen `(S, R)`
  symmetry sector;
- the `2 ns × 2 ns` Nambu cluster Green function `G_c(z)` (normal and anomalous) as a
  Lehmann pole expansion;
- the discrete symmetric self-energy `Σ_S(z) = Σ_HF + [G̃(z)⁻¹]_{22}⁻¹` in pole form,
  which stays strictly causal (`Im Σ_S(ω + iη) ≤ 0` for all `η > 0`) at any active-space
  truncation.

For real, zero-twist 4-site `C2v` plaquettes up to 12–14 spatial bath orbitals where
full-sector exact diagonalisation fits in GPU memory, the companion package
[`gpu-ed`](https://github.com/wjw12/gpu-ed) solves the untruncated Hilbert space
directly and is faster (`8.4 s` at 12 baths on H100). `gpu-norg` complements `gpu-ed`
where full-sector single-GPU ED stops or loses its symmetry layout:

- **16 to 20+ spatial bath orbitals** on one GPU (where exact 16- and 20-bath `C2v`
  sectors have `3.45 × 10¹⁰` and `8.06 × 10¹²` states), and 12–16 bath solves within
  `0.5–8.4 GiB` on 16 GB consumer GPUs;
- **complex Hermitian Nambu Hamiltonians (`complex128`)**, such as Peierls gauge twists
  for superfluid phase stiffness, including an unrotated star-basis exact solver up to
  `3.01 × 10⁸` complex states on one 80 GB GPU;
- **causal discrete self-energies in truncated spaces**, avoiding the wrong-sign Dyson
  dipoles (`Im Σ_D > 0`) that stiffen or destabilise DMFT bath updates when a bath level
  sits near the Fermi energy.

## Headline results

Measured on the analytic `U = 8t, t' = -0.3t` superconducting 2×2 plaquette in
[`examples/prescribed_plaquette.py`](examples/prescribed_plaquette.py) (matching
`gpu-ed` at 8–14 spatial bath orbitals and extending to 16 and 20 spatial bath
orbitals; `n_act = 8` active Nambu bath spin-orbitals out of `2 n_b`):

| Spatial baths `n_b` | Partition `[full, act, emp]` | `E_max` | Restricted states (exact `C2v` states) | GPU | Solve + `G` | Solve + `G` + `Σ_S` | CuPy pool | Accuracy vs. exact `gpu-ed` |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 12 `(3,3,3,3)` | `[8, 8, 8]` | 3 | 1,770,982 (`1.50 × 10⁸`) | H100 80GB | **5.1 s** | **11.0 s** | 0.53 GiB | `ΔE = 2.0×10⁻⁵ t`, `ΔF_x = +1.24%` |
| 12 `(3,3,3,3)` | `[8, 8, 8]` | 4 | 6,152,086 (`1.50 × 10⁸`) | H100 80GB | **11.9 s** | **25.6 s** | 1.64 GiB | `ΔE = 6.4×10⁻⁷ t`, `ΔF_x = +0.05%` |
| 12 `(3,3,3,3)` | `[8, 8, 8]` | 5 | 16,359,766 (`1.50 × 10⁸`) | H100 80GB | **31.1 s** | **65.0 s** | 4.39 GiB | `ΔE = 3.0×10⁻⁸ t`, `ΔF_x < 0.01%` |
| 14 `(2,4,4,4)` | `[10, 8, 10]` | 4 | 14,912,180 (`2.27 × 10⁹`) | H100 80GB | **33.0 s** | **65.5 s** | 5.06 GiB | `ΔE = 9.0×10⁻⁵ t`, `ΔF_x = +0.18%` |
| 14 `(2,4,4,4)` | `[10, 8, 10]` | 5 | 50,457,140 (`2.27 × 10⁹`) | H100 80GB | **118 s** | **226 s** | 17.5 GiB | `ΔE = 8.5×10⁻⁶ t`, `ΔF_x = +0.02%` |
| 16 `(4,4,4,4)` | `[12, 8, 12]` | 3 | 5,810,718 (`3.45 × 10¹⁰`) | RTX 4060 Ti 16GB | 84.8 s | 185 s | 1.56 GiB | `d`-wave pair `0.0277` (vs. `0.0262` at `E_max=5`) |
| 16 `(4,4,4,4)` | `[12, 8, 12]` | 4 | 30,849,678 (`3.45 × 10¹⁰`) | H100 80GB | **75.3 s** | **144 s** | 8.37 GiB | `ΔE_imp = 9.6×10⁻⁵ t` vs. `E_max=5`, pair `0.02624` |
| 16 `(4,4,4,4)` | `[12, 8, 12]` | 5 | 127,098,798 (`3.45 × 10¹⁰`) | H100 80GB | **5 min 32 s** | **10 min 21 s** | 34.7 GiB | pair `0.02619`, `Im Σ_S ≤ 0` (`Im Σ_D = +4.6 t`) |
| 20 `(4,6,6,4)` | `[16, 8, 16]` | 4 | 97,474,142 (`8.06 × 10¹²`) | H100 80GB | **5 min 15 s** | **9 min 21 s** | 33.7 GiB | 6 bath nodes per antinodal irrep, `Im Σ_S ≤ 0` |

12- and 14-bath `E_max ≤ 4` and 12-odd `E_max = 5` rows report warm in-process timings;
14-even `E_max = 5` and 16-/20-bath rows are single cold-process runs (including ~4–8 s
of NVRTC compilation). Full per-GPU tables across RTX 4060 Ti, A100-80GB, and H100 are
in [BENCHMARK.md](BENCHMARK.md).

## Truncation accuracy, Dyson non-causality, and bath scaling

![Truncation convergence, Dyson non-causality vs. causal Sigma_S, and 8-to-20-bath antinodal spectra](docs/truncation_and_causality.png)

- **Active-space size matters for pairing.** On the 12-bath `(3,3,3,3)` plaquette
  (panel a), keeping only `n_act = 4` Nambu bath spin-orbitals (`[10, 4, 10]`) misses
  the anomalous Green function `F_x(i 0.05 t)` by `+470%` at `E_max = 3` and `+56%` at
  `E_max = 4`. Keeping `n_act = 8` (`[8, 8, 8]`, one particle–hole doublet per `C2v`
  irrep) drops the error to `+1.24%` at `E_max = 3` (`1.77 × 10⁶` states, `85×` smaller
  than the exact sector), `+0.05%` at `E_max = 4`, and `< 0.01%` at `E_max = 5`.
- **Standard Dyson `Σ_D` violates causality in truncated bath spaces; `Σ_S` does not.**
  Because `Σ_D(z) = G_0⁻¹(z) − G_c⁻¹(z)` subtracts the full physical bath hybridisation
  from a restricted-space `G_c(z)`, uncancelled bath poles produce positive imaginary
  spikes `Im Σ_D(ω + i 0.01 t) > 0` up to `+47.8 t` at 14 baths and `+4.6 t` even at
  16-bath `E_max = 5` (`1.27 × 10⁸` states). On the same truncated wavefunctions
  (panel b), `Σ_S` extracts the self-energy directly from the cluster correlators of
  `(a_k, [a_k, H_int])`, guaranteeing `Im Σ_S ≤ 0` everywhere and reducing the 12-bath
  Matsubara self-energy error by three orders of magnitude (`3.02 × 10⁻¹ t → 6.84 × 10⁻⁵ t`
  at `E_max = 3`; `4.37 × 10⁻⁴ t → 2.16 × 10⁻⁷ t` at `E_max = 5`).
- **Near-Fermi DMFT bath updates ([`examples/near_fermi_map.py`](examples/near_fermi_map.py)).**
  When an `A1` bath level sits near the Fermi level (`ε_0 = +0.03 t`), Dyson's dipole on
  an 8-bath `[4, 8, 4], E_max = 2` cut (`51,016` states vs. `337,904` exact) reaches
  `max Im Σ_D(ω + i 0.005 t) = +9.33 t` (Nevanlinna–Pick ratio `-1.00`) and shifts the
  refitted level by `+0.416 t` with fixed-point step multiplier `|dε_prop / dε| = 25.6`
  (unstable). On the identical truncated ground state, `Σ_S` stays causal (Pick ratio
  `-4.9 × 10⁻¹⁶`), keeps the refitted level within `+0.0016 t`, and restores the exact
  contractive step multiplier (`0.009` vs. `0.003` exact).
- **Antinodal spectrum from 8 to 20 baths (panel c).** Quadratures `(2,4,4,2)` (12 baths),
  `(2,4,4,4)` (14 baths), and `(4,4,4,4)` (16 baths) all place 4 Gauss–Legendre levels
  in the `(π,0)` irrep: the 16-bath NORG `Σ_S` curve overlays the exact 12- and 14-bath
  `gpu-ed` curves across `[-1.5t, 1.5t]`. Moving to 20 baths `(4,6,6,4)` increases the
  antinodal quadrature to 6 levels per irrep within a `33.7 GiB` GPU pool.

### Complex Peierls gauge twist (`complex128`)

Applying a complex Peierls phase `A_x = 0.01` along `x`-links lowers `C2v` to `y`-mirror
`C_s` and doubles the state dtype to `complex128`. In the unrotated star basis (`T_bb`
diagonal), `gpu_norg.solve_unrotated` skips the bath-hop kernel loop and solves the
exact untruncated 12-bath `(2,4,4,2)` twisted sector (`300,546,630` `complex128` states)
in `103.9 s` (`24.6 GiB` pool) on one H100, giving an exact reference for the impurity
phase stiffness `D_imp = (1/4) d²E / dA_x²`:

| Mode (`12-even`, `A_x = 0.01`) | `E_max` | Twisted states | `[E(A_x) − E(0)] / t` | `D_imp` / site | Error vs. exact | H100 time | Pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| NORG `[8, 8, 8]` | 3 | 3,541,446 | `-1.064 × 10⁻⁴` | `-0.531857` | wrong sign | 9.4 s | 0.39 GiB |
| NORG `[8, 8, 8]` | 4 | 12,302,198 | `-3.108 × 10⁻⁶` | `-0.015540` | wrong sign | 16.3 s | 1.20 GiB |
| NORG `[8, 8, 8]` | 5 | 32,717,558 | `+2.434186 × 10⁻⁶` | `0.012171` | **+0.002%** | **28.3 s** | 3.15 GiB |
| NORG `[8, 8, 8]` | 6 | 69,413,494 | `+2.434133 × 10⁻⁶` | `0.012171` | **+0.0001%** | **65.5 s** | 7.71 GiB |
| Exact star `[0, 24, 0]` | ∞ | 300,546,630 | `+2.434130 × 10⁻⁶` | `0.012171` | exact ref | 103.9 s | 24.58 GiB |

Note the cautionary behaviour at `E_max = 3, 4`: at `A_x = 0.01`, the physical twist
energy shift is `2.43 × 10⁻⁶ t`, smaller than the variational energy truncation error at
`E_max ≤ 4` (`3 × 10⁻⁵` to `5 × 10⁻⁴ t`). Once `E_max ≥ 5` reduces the variational
truncation error below `ΔE`, finite-difference stiffness converges to `0.002%`.

## Hamiltonian and method

`gpu-norg` solves impurity Hamiltonians written in single-species Nambu form
(`f_q = d†_q`, total Nambu spin-orbitals `K + n_b_nambu = 2(ns + nb)`):

```text
H = Tr h_↓ + (c, f)† [[h_↑, Δ], [Δ†, −h_↓ᵀ]] (c, f)
  + Σ_{i < ns} U_i c†_i c_i (1 − f†_i f_i)
```

- **Product-space engine.** Basis states factor as `|cluster string⟩ ⊗ |bath string⟩`.
  The `K = 2 ns` cluster spin-orbitals are unrestricted; the `2 nb` bath spin-orbitals
  are stored as 64-bit unsigned integers (up to 64 Nambu bath spin-orbitals / 32 spatial
  bath orbitals) partitioned as `[n_full | n_act | n_empty]` with
  `holes(full) + particles(empty) ≤ E_max`. On the GPU, bath hops in the rotated
  natural-orbital basis (`T_bb` dense within each symmetry block) are generated on the
  fly via two lookups into a 4-byte `(bath_string × orbital)` single-flip table (`nbr`),
  requiring no stored sparse CSR matrix.
- **Symmetry multiplets and normal-state `Z_2` parity.** When `Δ = 0`, `with_hole_parity`
  (`--hole-parity`) attaches an extra Abelian XOR bit to every down-hole spin-orbital,
  conserving `N_↓ mod 2` (note: `Z_2` parity, not separate integer `(N_↑, N_↓)` counts;
  down-hole occupation is `N_f = M − N_↓`, so states with odd `(M − N_↓)` carry
  `R ^= problem.hole_bit`) and keeping anomalous blocks identically zero.
  `partition_closed` (`--closed`) pairs particle–hole partners within each Abelian label
  and, when `multiplet_classes` is supplied (enabled automatically by `--closed` on `C2v`
  4-site plaquettes), groups degenerate point-group irreps into whole multiplets.
- **Symmetric causal self-energy `Σ_S`.** `gpu_norg.self_energy` builds the block-Krylov
  propagator `G̃(z)` of `(a_k, q_k)` with `q_k = [a_k, H_int]` (block width `2` per
  irrep in the normal state, `4` in the paired Nambu state, on both CPU and GPU) and
  diagonalises the Schur complement `[G̃(z)⁻¹]_{22}⁻¹` to yield positive-semidefinite
  discrete poles for `Σ_S(z)`, together with `G_c(z)` poles from the upper block.

## Limitations

- **When `gpu-ed` is faster.** For real, zero-twist 4-site `C2v` plaquettes at `≤ 14`
  spatial bath orbitals where an exact answer is desired, use
  [`gpu-ed`](https://github.com/wjw12/gpu-ed).
- **Cost and properties of `Σ_S`.** Computing `Σ_S` doubles the block-Lanczos width
  compared with `cluster_green` alone (~2× block-Krylov memory; `1.78–2.10×` total solve
  time on large `E_max ≥ 4` H100/A100 runs, and `1.38–2.49×` across all H100 benchmark
  sizes). While `Σ_S` eliminates Dyson non-causality and uncancelled bath-hybridisation
  dipoles, it does not eliminate active-space truncation error in the ground state, and
  at finite `E_max` the auxiliary propagator `G_S(z) = (G_0⁻¹(z) − Σ_S(z))⁻¹` is not
  identical to `G_c(z)` (check particle filling or chemical potential across `E_max`).
- **64-bit bath-string ceiling.** Bath strings use `uint64`, capping the bath at 64
  Nambu spin-orbitals (32 spatial bath orbitals).

## Validation

`pytest -q` runs 7 standalone checks (both locally and on cloud GPUs):

1. exact reproduction of published NORG Hilbert-space dimensions (`Wang et al., arXiv:2611.39040`; NORG construction of `He & Lu, PRB 2014`);
2. exact quadratic Nambu agreement at `U = 0` (`< 10⁻¹²` across complex frequencies);
3. interacting agreement (`< 10⁻¹¹`) against an independent dense Jordan–Wigner reference
   under a complex Peierls twist, plus three-vector `scalar_lanczos`;
4. natural-orbital unitary basis-rotation invariance (`< 10⁻¹²`);
5. normal-state `Z_2` hole-parity equivalence, `C4` multiplet closure, and identically
   vanishing anomalous Green function;
6. strict upper-half-plane causality (`Im Σ_S ≤ 0`, Gram residues `≥ 0`, Nevanlinna–Pick
   positivity, Schur-complement identity, and `G_S` Dyson round-trip) in a truncated
   space where `Im Σ_D > +0.1 t`, both with and without global reorthogonalisation;
7. elementwise CPU vs. GPU agreement (`< 10⁻¹⁴` on `matmat`, `apply_cluster`, and
   `bath_rdm`; `< 10⁻¹¹` on full NORG + `Σ_S`), cycle-free VRAM pool stability across
   moving active-space partitions, and exact 8-bath NPZ CLI round-trip against `gpu-ed`
   (`|E_0 − E_exact| < 10⁻¹⁰`).

Cross-GPU benchmark runs agree across RTX 4060 Ti, A100, and H100 to `8.5 × 10⁻¹⁴ t` in
`E_0` and `6.7 × 10⁻¹³` in `F_x` and `Σ_S`.

## Installation

Python 3.10+ with NumPy and SciPy is required (CPU backend works out of the box; the GPU
backend requires an NVIDIA GPU and a matching CuPy wheel):

```bash
# CUDA 13.x
pip install '.[cuda13]'

# or CUDA 12.x
pip install '.[cuda12]'

# CPU-only or externally managed CuPy, with test dependencies
pip install -e '.[test]'
```

## Quick start

Command line (`gpu-ed`-compatible NPZ format):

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

# Compute causal discrete Sigma_S and cluster Green-function poles in one pass
se = gn.self_energy(res['sector'], res['E'], res['v'], steps=200, site_basis=True)
zs = 1j * np.array([0.05, 0.2, 1.0, 5.0])
G = gn.green_at(se['g_poles'], zs)
Sigma_S = gn.sigma_s_at(se['sigma_s'], zs)

print(res['E'], res['groups'], res['dim'], se['sigma_s']['sum_rule'])
```

### NPZ input format

Compatible with `gpu-ed` problem archives, extended to complex Hermitian `T` and general
cluster site counts `ns`:

| key | shape | meaning |
|---|---|---|
| `ns` | scalar | number of cluster spatial sites (`K = 2 ns` cluster spin-orbitals) |
| `nb` | scalar | number of spatial bath orbitals (`2 nb ≤ 64` bath spin-orbitals) |
| `T` | `(2(ns+nb), 2(ns+nb))` real or complex | Hermitian Nambu one-body matrix ordered `[cluster up, cluster down-hole, bath up, bath down-hole]` |
| `inter` | `(ns, 3)` real | rows `(i, i+ns+nb, U_i)` for on-site cluster Hubbard interactions |
| `sites` | `(ns, 3)` integer, optional | cluster site coordinates |
| `bath_labels` | `(nb,)` integer, optional | Abelian XOR symmetry labels of spatial bath orbitals (`0..3` for 4-site `C2v` / `y`-mirror auto-detection; ignored when `ns ≠ 4` or `symmetry='none'`) |

## Background and references

See [docs/references.md](docs/references.md) for verified citations on cluster ED, NORG,
and equation-of-motion / symmetric discrete self-energy estimators, together with a
feature comparison against `gpu-ed`, `iNORG`, `PyQCM`, `EDIpack`, and `TRIQS`.

## Citing

If you use `gpu-norg`, please cite it using [CITATION.cff](CITATION.cff).

## License

Apache-2.0. See [LICENSE](LICENSE).
