# CLAUDE.md

## Repository purpose

Standalone open-source GPU/CPU natural-orbital active-space impurity solver (`gpu-norg`) with a symmetric causal discrete self-energy estimator (`Sigma_S`). It contains one clean-room numerical solver component migrated out of a larger research repository and must remain strictly free of project-specific experiments, fitted baths, material parameter files, benchmark or competition material, literature notes, and workflow code.

## Migration provenance

The source repository was last viewed at commit:

`015a13ecffdfe243490e83ae107a675dd927acf3`

The standalone migration mapped clean-room solver code only:

- core product-space Nambu representation, restricted 64-bit bath space, natural-orbital active-space iteration, Krylov solvers, CPU/GPU matrix-free engines, and dense Jordan–Wigner validation reference → `src/gpu_norg/{space,problem,norg,lanczos,engine,gpu}.py` and `tests/dense_reference.py`
- single-space device table cycle-breaking release (`release_space`), symmetry-multiplet-closed active-set partitioning (`partition_closed`), and normal-state $\mathbb{Z}_2$ down-hole parity conservation (`with_hole_parity`) → integrated into `src/gpu_norg/{gpu,norg,problem}.py`
- adaptive short-GEMM / tall-skinny column-wise GPU block-Lanczos reductions and unified normal + paired Nambu discrete Schur-complement self-energy $\Sigma_S$, auxiliary non-interacting pole embedding $G_S$, and Nevanlinna–Pick / Gram-residue causality checks → integrated into `src/gpu_norg/{lanczos,sigma_s}.py`
- standalone additions: `src/gpu_norg/{io,cli}.py` (`gpu-ed`-compatible NPZ input/output extended to complex Hermitian Nambu matrices and general cluster site counts `ns`), `examples/`, `benchmarks/`, and `tools/modal/` (adapted from `gpu-ed/tools/modal/`).

Later changes in the source repository are not automatically included. For a future migration, inspect the new source commit explicitly, diff the corresponding solver modules, and reapply only solver-relevant algorithmic changes. Preserve this repository's packaging, standalone documentation, and removal of internal process references.

## Structure

- `src/gpu_norg/`: numerical solver package.
  - `space.py`: constrained 64-bit bath string space `[nfull | nact | nempty]` (`holes(full) + particles(empty) <= emax`, up to 64 Nambu bath spin-orbitals / 32 spatial bath orbitals) and class-sorted cluster space `ClusterSpace`.
  - `problem.py`: single-species Nambu impurity representation `NambuProblem` (real or complex Hermitian `T`), `from_impurity`, `from_orbitals`, normal-state $\mathbb{Z}_2$ `N_dn` parity tagger `with_hole_parity`, `plaquette_c2v_rotation`, and `peierls_twist`.
  - `norg.py`: outer natural-orbital active-space loop (`solve`), unrotated star-basis exact oracle (`solve_unrotated`), count-based (`partition`) and symmetry-multiplet-closed (`partition_closed`) active-set selection.
  - `lanczos.py`: thick-restart `ground` solver (with automatic CuPy memory-pool defragmentation around large Krylov allocations), `block_lanczos` / `block_lanczos_depths` (adaptive short-GEMM vs. tall-skinny column-wise GPU reductions), and three-vector `scalar_lanczos`.
  - `engine.py`: matrix-free NumPy/CPU product-space engine (`Engine`, `Sector`), `bath_rdm`, `cluster_green`, and `green_at`.
  - `gpu.py`: matrix-free CUDA/CuPy engine (`GpuBath`, `GpuEngine`, `GpuSector`) with on-the-fly two-hop bath lookup (`hop_index`, zero stored CSR matrix) and weakref-tracked single-space cycle breaking (`release_space`).
  - `sigma_s.py`: symmetric discrete self-energy $\Sigma_S(z) = \Sigma_{\mathrm{HF}} + [\tilde{G}(z)^{-1}]_{22}^{-1}$ (`self_energy`, `augmented_green`, `sigma_from_augmented`, `sigma_s_at`, `dyson_at`, `green_s_poles`, `im_max`, `residue_min`, `pick_min_ratio`, `schur_check`).
  - `io.py` and `cli.py`: `gpu-ed`-compatible NPZ reader/writer and `gpu-norg-solve` command-line solver.
- `tests/`: standalone validation against published NORG state counts, exact quadratic $U = 0$ limits, an independent dense Jordan–Wigner solver (including complex Peierls gauge twists), natural-orbital basis-rotation invariance, $\mathbb{Z}_2$ hole parity and multiplet closure, $\Sigma_S$ causality under ghost poles, and elementwise CPU vs. GPU agreement + single-space VRAM release.
- `examples/`: `prescribed_plaquette.py` (analytic $U = 8t, t' = -0.3t$ fixed-bath plaquette matching `gpu-ed` at 8–14 baths and extending to 16–24+ baths and complex twists), `near_fermi_map.py` (near-Fermi bath-level causality and CDMFT fixed-point Jacobian test), and `write_synthetic_problem.py`.
- `benchmarks/`: `make_exact_references.py`, `exact_references.json` (exact 8-, 12-, and 14-bath `gpu-ed` reference values), `bench.py`, `report.py`, `tasks/`, and dated JSON records in `results/`.
- `tools/modal/`: optional Modal cloud-GPU runner (`mrun`) with jobs `pytest`, `bench`, and `gpu-norg`. Not a package dependency.
- `docs/`: benchmark figure and background/references list.
- `README.md` and `BENCHMARK.md`: public documentation, accuracy/causality/scaling tables, and reproduction instructions.

## Content boundary

Do not add the source repository's experiment inputs, fitted baths, material parameter files, benchmark or competition material, literature catalogue, review logs, CDMFT drivers, or GPL/AGPL code (`PyQCM`, `EDIpack`, `iNORG`). All algorithms here are clean-room implementations from published equations under `Apache-2.0`.
