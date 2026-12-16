# Benchmarks

Measured accuracy, causality, bath-size scaling, complex-twist phase stiffness, and
runtime of `gpu-norg` across three NVIDIA GPU architectures:

- **H100 80GB HBM3** (SXM5, `sm_90`, requested as `H100!` on [Modal](https://modal.com));
- **A100 80GB** (SXM4 and PCIe, `sm_80`, on Modal);
- **GeForce RTX 4060 Ti 16GB** (`sm_89`, local WSL2 development workstation).

Every number below is read directly from the JSON records in
[`benchmarks/results/2026-12-15-modal-h100/`](benchmarks/results/2026-12-15-modal-h100/),
[`benchmarks/results/2026-12-15-modal-a100/`](benchmarks/results/2026-12-15-modal-a100/),
and [`benchmarks/results/2026-12-15-rtx4060ti/`](benchmarks/results/2026-12-15-rtx4060ti/),
produced by [`benchmarks/bench.py`](benchmarks/bench.py) (`gpu_norg_sha256 =
0ffffa36c3fb1d54698be01d6e84db29311099bbbb9dbfdd282c6f3c30ca17c3`, prior to adding
post-benchmark input-validation guards that leave all solver kernels and numerics
unchanged) and summarised in [`benchmarks/results/summary.json`](benchmarks/results/summary.json)
by [`benchmarks/report.py`](benchmarks/report.py).

## Test problems and exact references

[`examples/prescribed_plaquette.py`](examples/prescribed_plaquette.py) generates the
same synthetic `U/t = 8, μ/t = 2, t = 1, t' = -0.3` paired `C2v` 2×2 plaquette used by
[`gpu-ed`](https://github.com/wjw12/gpu-ed), with `n_k`-point Gauss–Legendre bath
discretisation on `[−√3, √3] t` in each `C2v` irrep `(0,0), (0,π), (π,0), (π,π)`:

| Problem key | Spatial baths `n_b` (`nodes`) | Full `C2v` (`S_z = 0`) states | Exact `E_0 / t` (`gpu-ed`) | Role |
|---|---|---:|---:|---|
| `8-even` | 8 `(2,2,2,2)` | 676,732 | `−18.819896102930` | CLI & exact baseline |
| `12-odd` | 12 `(3,3,3,3)` | 150,279,750 | `−23.149758409590` | Truncation & `Σ_S` benchmark (has `e = 0` bath level) |
| `12-even` | 12 `(2,4,4,2)` | 150,281,862 | `−23.256912534094` | Even quadrature & complex Peierls twist (`3.01 × 10⁸` `C_s` states) |
| `14-even` | 14 `(2,4,4,4)` | 2,268,824,580 | `−25.433570763439` | Largest exact single-GPU `gpu-ed` reference (`B200` 180 GB) |
| `16-even` | 16 `(4,4,4,4)` | 34,461,770,772 *(unsolved exact)* | – | Beyond single-GPU exact ED (`276 GB` / FP64 vector) |
| `20-even` | 20 `(4,6,6,4)` | 8,061,903,217,628 *(unsolved exact)* | – | 6 bath levels per antinodal irrep (`64.5 TB` / FP64 vector) |

Exact 8-, 12-, and 14-bath reference energies, Green functions, and Dyson self-energies
from `gpu-ed` are stored in [`benchmarks/exact_references.json`](benchmarks/exact_references.json).

## Protocol and environment

- **Timed phases.** Each solve records three separate wall-clock phases (`OMP_NUM_THREADS=1`,
  `OPENBLAS_NUM_THREADS=1`):
  1. `seconds_ground`: full natural-orbital outer self-consistency loop (building
     `BathSpace` + `GpuBath` tables, thick-restart Lanczos ground state to `10⁻¹²` Ritz
     residual, bath 1-RDM, and orbital rotation until `|ΔE| / max(1, |E|) < 10⁻¹⁰` or
     bath RDM off-diagonal `< 10⁻¹³`);
  2. `seconds_green`: `cluster_green` (`8` particle/hole × `C2v` image sectors, `200`
     block-Lanczos steps of width `2`);
  3. `seconds_sigma_s`: `self_energy` (`8` image sectors, `200` block-Lanczos steps of
     width `4` plus GPU Schur-complement pole diagonalisation, returning both `Σ_S`
     poles and `G_c` poles in one pass).
  In tables below, **Warm `G`** is `seconds_ground + seconds_green` and **Warm `Σ_S`**
  is `seconds_ground + seconds_sigma_s` (the complete solve producing ground state,
  `G_c`, and `Σ_S`).
- **Cold vs. warm.** All `E_max ≤ 4` truncation tasks (plus `12-odd` `E_max = 5`) ran
  `--repeat 2` in a fresh container (`repeat 0` includes ~4–8 s of NVRTC compilation;
  `repeat 1` is warm). Single-run tasks (`--repeat 1`) report cold times.
- **Software.** Python 3.12, NumPy 2.5.4, SciPy 1.18.1, CuPy 14.2.0 (CUDA 13 wheels);
  NVIDIA driver `620.70.06` / `620.70.10` on Modal, `616.92` on local WSL2. Every Modal
  task succeeded on its first attempt (`retries = 0`), including `pytest` on an `L4`
  (`7 passed in 294.2 s`).

## 1. Truncation accuracy and causality vs. exact 12- and 14-bath `gpu-ed`

`max rel dG` is `max |G − G_exact| / max |G_exact|` over `iω ∈ {0.05, 0.2, 1.0, 5.0} t`;
`F_x err` is the relative error on the nearest-neighbour anomalous pairing amplitude
`G_site(i 0.05 t)[0, 5]`; `Σ_D / Σ_S iw err` is `max |Σ(iω) − Σ_exact(iω)|` over a
32-point logarithmic Matsubara grid `[0.01, 10.0] t`; `max Im Σ` is evaluated on a
1001-point real-frequency grid `ω ∈ [−2.5, 2.5] t` at broadening `η = 0.01 t`
(`≤ 0` is causal; `> 0` violates causality).

| GPU | Problem | Partition | `E_max` | States | `ΔE / t` | Max rel `ΔG` | `F_x` err | `Σ_D` / `Σ_S` `iω` err (`t`) | `max Im Σ` (`D` / `S`) | Warm `G` / `Σ_S` (s) | Pool (GiB) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| H100 80GB | `12-odd` | `[10, 4, 10]` | 3 | 229,942 | `1.04e-02` | `8.41e-02` | `+470.40%` | `5.58e+01` / `2.07e-02` | `+54.73` / `-8.8e-03` | 2.30 / 3.18 | 0.20 |
| H100 80GB | `12-odd` | `[10, 4, 10]` | 4 | 1,002,158 | `7.20e-04` | `6.40e-03` | `+56.01%` | `1.82e+01` / `2.77e-03` | `+18.88` / `-9.1e-03` | 4.12 / 9.29 | 0.39 |
| H100 80GB | `12-odd` | `[10, 4, 10]` | 5 | 3,372,974 | `5.75e-05` | `4.17e-04` | `+3.20%` | `1.24e+00` / `2.28e-04` | `+1.27` / `-9.2e-03` | 6.99 / 14.63 | 0.90 |
| H100 80GB | `12-odd` | `[8, 8, 8]` | 2 | 367,398 | `3.51e-04` | `1.20e-03` | `+19.26%` | `3.99e+00` / `1.39e-03` | `+7.07` / `-9.2e-03` | 2.77 / 6.90 | 0.23 |
| H100 80GB | `12-odd` | `[8, 8, 8]` | 3 | 1,770,982 | `1.95e-05` | `8.88e-05` | `+1.24%` | `3.02e-01` / `6.84e-05` | `+0.55` / `-9.2e-03` | 5.06 / 11.00 | 0.53 |
| H100 80GB | `12-odd` | `[8, 8, 8]` | 4 | 6,152,086 | `6.35e-07` | `4.56e-06` | `+0.05%` | `1.52e-02` / `4.29e-06` | `-0.00` / `-9.2e-03` | 11.87 / 25.61 | 1.64 |
| H100 80GB | `12-odd` | `[8, 8, 8]` | 5 | 16,359,766 | `3.01e-08` | `1.24e-07` | `+0.00%` | `4.37e-04` / `2.16e-07` | `-0.01` / `-9.2e-03` | 31.07 / 65.04 | 4.39 |
| A100 80GB | `12-odd` | `[8, 8, 8]` | 4 | 6,152,086 | `6.35e-07` | `4.56e-06` | `+0.05%` | `1.52e-02` / `4.29e-06` | `-0.00` / `-9.2e-03` | 21.25 / 44.82 | 1.64 |
| A100 80GB | `12-odd` | `[8, 8, 8]` | 5 | 16,359,766 | `3.01e-08` | `1.24e-07` | `+0.00%` | `4.37e-04` / `2.16e-07` | `-0.01` / `-9.2e-03` | 55.01 / 114.71 | 4.39 |
| RTX 4060 Ti | `12-odd` | `[8, 8, 8]` | 3 | 1,770,982 | `1.95e-05` | `8.88e-05` | `+1.24%` | `3.02e-01` / `6.84e-05` | `+0.55` / `-9.2e-03` | 17.24 / 37.93 | 0.53 |
| RTX 4060 Ti | `12-odd` | `[8, 8, 8]` | 4 | 6,152,086 | `6.35e-07` | `4.56e-06` | `+0.05%` | `1.52e-02` / `4.29e-06` | `-0.00` / `-9.2e-03` | 71.53 / 173.02 | 1.64 |
| H100 80GB | `12-even` | `[8, 8, 8]` | 3 | 1,771,076 | `3.99e-04` | `5.90e-03` | `+0.39%` | `8.79e-03` / `8.68e-03` | `+17.16` / `-8.4e-03` | 7.60 / 17.04 | 0.78 |
| H100 80GB | `12-even` | `[8, 8, 8]` | 4 | 6,151,764 | `2.86e-05` | `2.92e-04` | `+0.03%` | `8.52e-04` / `5.02e-04` | `+1.14` / `-8.4e-03` | 12.64 / 26.20 | 2.11 |
| H100 80GB | `12-even` | `[7, 8, 9]` | 5 | 16,222,848 | `1.78e-06` | `2.60e-05` | `+0.00%` | `8.45e-05` / `4.29e-05` | `+0.05` / `-8.4e-03` | 37.32* / 71.56* | 7.88 |
| H100 80GB | `14-even` | `[10, 8, 10]` | 3 | 3,398,942 | `2.20e-03` | `5.46e-02` | `+5.94%` | `7.10e-02` / `3.89e-02` | `+47.77` / `-9.6e-03` | 11.15 / 21.08 | 1.14 |
| H100 80GB | `14-even` | `[10, 8, 10]` | 4 | 14,912,180 | `9.00e-05` | `1.91e-03` | `+0.18%` | `2.45e-03` / `2.21e-03` | `+8.02` / `-9.7e-03` | 33.02 / 65.55 | 5.06 |
| H100 80GB | `14-even` | `[10, 8, 10]` | 5 | 50,457,140 | `8.50e-06` | `1.83e-04` | `+0.02%` | `4.08e-04` / `2.74e-04` | `+0.16` / `-9.7e-03` | 118.08* / 226.10* | 17.53 |

\* Single cold-process run (`--repeat 1`).

### Per-phase timing and cold-start overhead (H100 vs. A100 vs. RTX 4060 Ti)

| Problem (`[8,8,8]`) | GPU | Cold `G` (s) | Warm `G` (s) | Warm NORG `ground` (s) | Warm `G` Lanczos (s) | Warm `Σ_S` Lanczos+Schur (s) | Outer NORG iterations |
|---|---|---:|---:|---:|---:|---:|---:|
| `12-odd`, `E_max=3` (`1.77M`) | H100 80GB | 8.62 | 5.06 | 0.89 | 4.17 | 10.11 | 4 |
| `12-odd`, `E_max=3` (`1.77M`) | RTX 4060 Ti | 17.37 | 17.24 | 3.50 | 13.75 | 34.44 | 4 |
| `12-odd`, `E_max=4` (`6.15M`) | H100 80GB | 15.89 | 11.87 | 1.85 | 10.02 | 23.76 | 3 |
| `12-odd`, `E_max=4` (`6.15M`) | A100-SXM4-80GB | 26.97 | 21.25 | 3.30 | 17.94 | 41.52 | 3 |
| `12-odd`, `E_max=4` (`6.15M`) | RTX 4060 Ti | 77.24 | 71.53 | 10.78 | 60.74 | 162.24 | 3 |
| `12-odd`, `E_max=5` (`16.36M`) | H100 80GB | 35.72 | 31.07 | 4.92 | 26.15 | 60.13 | 3 |
| `12-odd`, `E_max=5` (`16.36M`) | A100-SXM4-80GB | 59.62 | 55.01 | 7.96 | 47.05 | 106.75 | 3 |

- **H100 vs. A100.** On `12-odd` (`E_max = 4, 5`, `A100-SXM4-80GB`) and 16-bath
  `s16-a8-e4` (`30.85M` states, `A100 80GB PCIe`), H100 SXM5 is **1.75–1.81×** faster
  end-to-end (`1.62–1.78×` on the NORG ground-state loop and `1.75–1.84×` on the
  block-Lanczos resolvent stages).
- **Cost of `Σ_S`.** On large H100/A100 solves (`E_max ≥ 4`, `6.15 × 10⁶` to
  `1.27 × 10⁸` states), `self_energy` (returning both `Σ_S` and `G_c` poles) takes
  **2.15–2.37×** the time of `cluster_green` alone and **1.78–2.10×** total solve time
  including the NORG ground-state loop (`1.38–2.49×` total solve time across all 18
  truncated H100 benchmark runs; up to `3.04×` at small `E_max = 2` on WSL2 RTX 4060 Ti).

## 2. Bath-size scaling to 16 and 20 spatial bath orbitals

All scaling runs use `C4`-multiplet-closed partitioning (`closed=True`,
`multiplet_classes=[0, 1, 1, 2]`), one cold process per row. `E_imp = E_0 − E_bath`
subtracts the decoupled non-interacting bath energy to compare impurity correlation
energy across bath sizes.

| GPU | Spatial baths (`nodes`) | Partition | `E_max` | States | `E_imp / t` | `d`-wave pair | `(π,0)` peak `G` / `S` (`t`) | `max Im Σ` (`D` / `S`) | Cold `G` / `Σ_S` (s) | Pool (GiB) |
|---|---|---|---:|---:|---:|---:|---|---|---:|---:|
| RTX 4060 Ti | 16 `(4,4,4,4)` | `[12, 8, 12]` | 3 | 5,810,718 | `-10.998954` | `0.02767` | `-0.140` / `-0.140` | `+28.11` / `-9.6e-03` | 84.81 / 185.19 | 1.56 |
| H100 80GB | 16 `(4,4,4,4)` | `[12, 8, 12]` | 3 | 5,810,718 | `-10.998954` | `0.02767` | `-0.140` / `-0.140` | `+28.11` / `-9.6e-03` | 21.70 / 35.44 | 1.56 |
| A100 80GB PCIe | 16 `(4,4,4,4)` | `[12, 8, 12]` | 4 | 30,849,678 | `-11.001360` | `0.02624` | `-0.140` / `-0.140` | `+7.07` / `-9.6e-03` | 134.30 / 260.75 | 8.37 |
| H100 80GB | 16 `(4,4,4,4)` | `[12, 8, 12]` | 4 | 30,849,678 | `-11.001360` | `0.02624` | `-0.140` / `-0.140` | `+6.46` / `-9.6e-03` | 75.27 / 143.87 | 8.37 |
| H100 80GB | 16 `(4,4,4,4)` | `[12, 8, 12]` | 5 | 127,098,798 | `-11.001456` | `0.02619` | `-0.140` / `-0.140` | `+4.60` / `-9.6e-03` | 331.88 / 620.57 | 34.71 |
| H100 80GB | 20 `(4,6,6,4)` | `[16, 8, 16]` | 3 | 13,605,118 | `-11.053175` | `0.02909` | `-0.090` / `-0.090` | `+19.10` / `-9.9e-03` | 52.19 / 86.82 | 4.66 |
| H100 80GB | 20 `(4,6,6,4)` | `[16, 8, 16]` | 4 | 97,474,142 | `-11.056986` | `0.02653` | `-0.090` / `-0.090` | `+12.47` / `-1.0e-02` | 314.70 / 560.89 | 33.65 |

## 3. Complex Peierls gauge twist (`A_x = 0.01`, `complex128`, `y`-mirror `C_s`)

Evaluates `E(A_x = 0.01) − E(0)` and `D_imp = (1/4) [2 (E(A_x) − E(0)) / A_x²]` on the
12-bath `(2,4,4,2)` plaquette (`closed=False`, count-based `[8, 8, 8]` vs. exact
unrotated star basis `[0, 24, 0]`):

| GPU | Mode / Partition | `E_max` | States (`A_x = 0` / `A_x > 0`) | `E(0) / t` | `[E(A_x) − E(0)] / t` | `D_imp` / site | Error vs. exact | Total time (s) | Pool (GiB) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| RTX 4060 Ti | `[8, 8, 8]` | 3 | `1.77M` / `3.54M` | `-23.25651322` | `+2.447207e-06` | `+0.012236` | `+0.54%*` | 43.59 | 0.35 |
| H100 80GB | `[8, 8, 8]` | 3 | `1.73M` / `3.54M` | `-23.25640440` | `-1.063714e-04` | `-0.531857` | `-4470%` | 9.41 | 0.39 |
| RTX 4060 Ti | `[9,8,7]` / `[8,8,8]` | 4 | `6.06M` / `12.30M` | `-23.25687826` | `-8.778837e-06` | `-0.043894` | `-461%` | 110.62 | 1.36 |
| H100 80GB | `[8, 8, 8]` | 4 | `6.15M` / `12.30M` | `-23.25688393` | `-3.108092e-06` | `-0.015540` | `-228%` | 16.29 | 1.20 |
| H100 80GB | `[8, 8, 8]` | 5 | `16.36M` / `32.72M` | `-23.25691134` | `+2.434186e-06` | `+0.012171` | `+0.002%` | 28.28 | 3.15 |
| H100 80GB | `[8, 8, 8]` | 6 | `34.71M` / `69.41M` | `-23.25691249` | `+2.434133e-06` | `+0.012171` | `+0.0001%` | 65.48 | 7.71 |
| H100 80GB | exact star `[0, 24, 0]` | ∞ | `150.28M` / `300.55M` | `-23.25691253` | `+2.434130e-06` | `+0.012171` | exact ref | 103.85 | 24.58 |

\* Accidental cancellation at `E_max = 3` on RTX 4060 Ti (`E_max = 4` fails on both GPUs).
At `E_max = 3, 4` with raw count-based `closed=False`, `C4`-degenerate `(0,π)` / `(π,0)`
natural orbitals at `A_x = 0` allow round-off tie-breaking between active-set branches
(`1.1 × 10⁻⁴ t` spread at `E_max = 3`), and the variational truncation error
(`3 × 10⁻⁵` to `5 × 10⁻⁴ t`) exceeds the `2.43 × 10⁻⁶ t` twist signal. At `E_max = 5`
and `6`, the truncation error falls below `1.2 × 10⁻⁶ t` and `4 × 10⁻⁸ t`, recovering the
exact `3.01 × 10⁸`-state phase stiffness to `0.002%` and `0.0001%`.

## 4. Near-Fermi bath-level causality and CDMFT fixed-point Jacobian

From [`examples/near_fermi_map.py`](examples/near_fermi_map.py) (8-bath normal-state
plaquette with `--hole-parity` and `C4` multiplet closure, `A1` bath level at
`ε_0 = +0.03 t`, `V_0 = 0.22 t`, finite-difference step `Δε = 0.004 t`):

| GPU | Space (`states`) | Estimator | `max Im Σ` (`η=0.005t`) | Pick min/max | Matsubara `Σ` err (`t`) | Level residual (`t`) | Residual slope | Step multiplier `\|dε_prop / dε\|` |
|---|---|---|---|---:|---:|---:|---:|---:|
| H100 / RTX 4060 Ti | exact `[0,16,0]` (`337,904`) | exact Dyson | `≤ 0` | `≥ 0` | `0` | `+0.00e+00` | `-1.003` | `0.003` |
| H100 / RTX 4060 Ti | `[4,8,4]`, `E_max=2` (`51,016`) | restricted Dyson | `+9.328e+00` | `-1.00e+00` | `0.6892` | `+0.4164` | `+24.622` | `25.622` |
| H100 / RTX 4060 Ti | `[4,8,4]`, `E_max=2` (`51,016`) | restricted `Σ_S` | `-3.767e-03` | `-4.91e-16` | `0.1055` | `+0.0016` | `-1.009` | `0.009` |

## Cross-GPU consistency and invariants

- **Cross-GPU reproducibility.** Across all multiplet-non-degenerate truncation and
  scaling tasks shared between RTX 4060 Ti, A100, and H100 (`12-odd` `E_max = 2..5` and
  `16-even` `E_max = 3, 4`), `E_0` agrees across GPUs and repeats to `≤ 8.5 × 10⁻¹⁴ t`,
  `F_x(i 0.05 t)` to `≤ 6.5 × 10⁻¹³ / t`, and anomalous `Σ_S` to `≤ 6.7 × 10⁻¹³ t`.
- **`Σ_S` sum rule and Gram positivity.** Across every benchmark solve (`24` H100 tasks,
  `3` A100 tasks, `10` RTX 4060 Ti tasks), the anticommutator sum-rule residual
  `max |C_u† C_u − I|` is `≤ 2.4 × 10⁻¹⁵`, the smallest Gram residue eigenvalue is
  `≥ -9.1 × 10⁻¹⁷`, and the Nevanlinna–Pick eigenvalue ratio is `≥ -5.9 × 10⁻¹⁶`.

## Cloud GPU cost

Total Modal cloud GPU consumption for the entire validation and benchmark campaign:

- **H100 80GB (`bench`, 24 tasks):** `3,708.9` GPU-seconds (`1.030` H100-hours, ~$4.07 at $3.95/h);
- **A100 80GB (`bench`, 3 tasks):** `850.9` GPU-seconds (`0.236` A100-hours, ~$0.59 at $2.50/h);
- **L4 24GB (`pytest`, 7 tests):** `295.4` GPU-seconds (`0.082` L4-hours, ~$0.07 at $0.80/h).

Combined H100 + A100 time was **1.267 GPU-hours**.

## Reproduce

Local CUDA GPU:

```bash
pip install -e '.[cuda13]'
python benchmarks/bench.py benchmarks/results/local --tag t12odd-a8-e4 \
    --suite truncation --problem 12-odd --nact 8 --emax 4 --repeat 2
python benchmarks/report.py benchmarks/results/local
```

On Modal (`tools/modal/README.md` covers authentication):

```bash
tools/modal/mrun launch pytest --gpu L4
tools/modal/mrun launch bench --gpu 'H100!' --tasks benchmarks/tasks/h100.json
tools/modal/mrun launch bench --gpu A100-80GB --tasks benchmarks/tasks/a100.json
tools/modal/mrun get RUN_ID --wait
python benchmarks/report.py benchmarks/results/2026-12-15-* \
    --json benchmarks/results/summary.json --plot docs/truncation_and_causality.png
```
