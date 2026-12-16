# Background and references

Every entry below was checked against Crossref / OpenAlex and, where an arXiv number is given,
against the arXiv record. Entries marked *preprint* have no confirmed journal version.

## Background

**Exact diagonalisation and bath-size limits in cluster DMFT.** Dynamical mean-field theory
(DMFT) [1] and its cluster extensions [2–4] map a correlated lattice model onto an interacting
impurity cluster coupled to an effective bath. In the exact-diagonalisation (ED) approach of
Caffarel and Krauth [5, 6], the continuous hybridisation is replaced by a finite set of bath
orbitals and solved by Lanczos at zero temperature without a fermionic sign problem. For the
superconducting 2×2 Hubbard plaquette, standard CPU ED studies use 8 spatial bath orbitals
[7–13]. The companion GPU exact-diagonalisation package [`gpu-ed`](https://github.com/wjw12/gpu-ed)
extends full-sector exact diagonalisation of real zero-twist superconducting 2×2 plaquettes to
12, 13, and 14 spatial bath orbitals (`2.27 × 10⁹` states on one 180 GB GPU), providing exact
reference energies, Green functions, and self-energies at those bath sizes.

**Natural-orbital active-space truncation (NORG / CI).** Beyond 14 spatial bath orbitals (or
under symmetry-lowering complex gauge twists, where the Hilbert-space sector doubles or
quadruples and vectors become `complex128`), full-sector single-GPU vectors exceed single-card
HBM capacity (`16` spatial bath orbitals has `3.45 × 10¹⁰` `C₂ᵥ` states, `276 GB` per single
FP64 vector). Truncated active-space methods [14–22] exploit the observation that most bath
natural orbitals away from the Fermi level have occupations very close to `0` or `1`. In the
natural-orbitals renormalisation group (NORG) of He and Lu [19–22], bath orbitals are rotated
iteratively into the eigenbasis of the bath one-particle reduced density matrix and partitioned
into `[nearly full | active | nearly empty]`, keeping configurations with at most `E_max`
holes in the full group plus particles in the empty group while leaving the cluster and active
bath orbitals unrestricted.

**Product-space matrix-free formulation in Nambu spinors.** Treating all `2M` Nambu
spin-orbitals `(c_↑, c†_↓)` as one fermion species with conserved Nambu particle number
`N = M + S_z` and Abelian XOR labels factors the restricted Hilbert space into a Cartesian
product `(unrestricted cluster string) × (constrained bath string)`. On a GPU, bath hoppings in
the rotated natural-orbital basis (`T_bb` dense within each symmetry block) can be generated on
the fly via two lookups into a `4`-byte `(bath_string × bath_orbital)` single-flip neighbour
table, avoiding any stored sparse CSR matrix. When pairing vanishes, attaching an extra `Z_2`
XOR bit to every down-hole spin-orbital enforces `N_↓ mod 2` conservation and prevents
natural-orbital rotations from mixing particle and hole bath orbitals; closing the active set
over whole spin and point-group multiplets prevents active-space cutoffs from breaking
degenerate irreps.

**Dyson non-causality in truncated spaces and the symmetric estimator `Σ_S`.** In any truncated
active-space solver, evaluating the self-energy via Dyson's equation
`Σ_D(z) = G_0⁻¹(z) − G_c⁻¹(z)` subtracts the full-bath inverse propagator `G_0⁻¹(z)` from a
cluster Green function `G_c(z)` computed in a restricted bath space. Because the restricted bath
poles do not cancel the full physical hybridisation poles, `Σ_D(z)` can develop wrong-sign
dipoles with `Im Σ_D(ω + iη) > 0` (violating causality and Nevanlinna–Pick positivity) and stiff
response to bath levels near the Fermi surface. Equation-of-motion self-energy estimators go
back to Bulla, Hewson, and Pruschke [23]. Kugler [24] introduced the symmetric second-order
estimator expressing `Σ − Σ_HF` via two-sided interaction commutators `q_k = [a_k, H_int]`, and
Začinskis et al. [25] formulated the discrete Schur-complement representation
`Σ_S(z) = Σ_HF + [G̃(z)⁻¹]_{22}⁻¹` from the `2 × 2` block propagator `G̃(z)` of `(a_k, q_k)`
(tested on discrete CI / natural-orbital solvers in the normal state). Because cluster operators
`a_k` and `q_k` act purely on the unrestricted cluster factor and commute with the bath-string
projector, `Σ_S(z)` has positive-semidefinite Gram residues (`Im Σ_S(ω + iη) ≤ 0` for all
`η > 0`) at every active-space truncation and every block-Lanczos depth, even without global
reorthogonalisation. `gpu-norg` extends this discrete Schur-complement construction to paired
Nambu cluster spinors on both CPU and GPU product engines. Note that while `Σ_S` restores exact
causality and removes the uncancelled bath-hybridisation dipole of `Σ_D`, it remains an
approximate self-energy of the truncated state (`(G_0⁻¹ − Σ_S)⁻¹ ≠ G_c` at finite `E_max`, so
auxiliary lattice/impurity fillings or chemical potentials should be checked as `E_max` varies).

## Comparison with open-source packages

| Package | License | Method & scope | Hardware | Superconducting / Nambu | Self-energy |
|---|---|---|---|---|---|
| [`gpu-norg`](https://github.com/wjw12/gpu-norg) | Apache-2.0 | Matrix-free product-space NORG (`K`-orbital cluster × 64-bit restricted bath), real or complex `T` | NVIDIA GPU (CuPy) + CPU (NumPy) | General Nambu (`d`-wave, complex Peierls twists) + `Z_2` normal-state parity | Dyson `Σ_D` and causal discrete `Σ_S` |
| [`gpu-ed`](https://github.com/wjw12/gpu-ed) | Apache-2.0 | Full-sector exact diagonalisation for 4-site real zero-twist `C₂ᵥ` plaquettes (up to 14 baths) | NVIDIA GPU (CuPy) | Exact 4-site real `C₂ᵥ` Nambu | Exact Dyson `Σ_D` |
| `iNORG` [20] | AGPL-3.0 | CPU natural-orbitals RG impurity solver | CPU (OpenMP/MPI) | Normal-state multi-orbital | Dyson |
| `PyQCM` [13] | GPL-3.0 | Quantum cluster methods (CPT, VCA, CDMFT) with CPU ED solver | CPU | General Nambu cluster ED (typically ≤ 8 baths) | Dyson |
| `EDIpack` [26, 27] | GPL-3.0 | Parallel MPI Lanczos ED for single-site multi-orbital impurities | CPU (MPI) | `s`-wave / broken-symmetry single-site | Dyson |
| `TRIQS` [28] | GPL-3.0 | Correlated-electron framework with CT-QMC and external ED/MPS solver interfaces | CPU (MPI) | Via solver plugins | Solver-dependent |

**When to use `gpu-ed` vs. `gpu-norg`:** For real, zero-twist 4-site `C₂ᵥ` plaquettes with up to
12–14 spatial bath orbitals where an exact answer fits in GPU memory, `gpu-ed` is both exact and
faster at full Hilbert space (exploiting separate `(n_↑, r_↑) × (n_↓, r_↓)` spin tables,
spin-flip, and axis-exchange symmetries). Use `gpu-norg` when scaling to 16, 20, or 24+ spatial
bath orbitals, when applying complex Peierls gauge twists (`complex128` Hamiltonians, e.g. for
superfluid stiffness), when solving general `K`-spin-orbital clusters outside `gpu-ed`'s 4-site
real `C₂ᵥ` layout, or when causal discrete `Σ_S` is needed in a truncated bath space.

## References

1. A. Georges, G. Kotliar, W. Krauth, M. J. Rozenberg, "Dynamical mean-field theory of strongly correlated fermion systems and the limit of infinite dimensions", Rev. Mod. Phys. **68**, 13 (1996). doi:10.1103/RevModPhys.68.13
2. A. I. Lichtenstein, M. I. Katsnelson, "Antiferromagnetism and d-wave superconductivity in cuprates: A cluster dynamical mean-field theory", Phys. Rev. B **62**, R9283 (2000). doi:10.1103/PhysRevB.62.R9283
3. G. Kotliar, S. Y. Savrasov, G. Pálsson, G. Biroli, "Cellular dynamical mean field approach to strongly correlated systems", Phys. Rev. Lett. **87**, 186401 (2001). doi:10.1103/PhysRevLett.87.186401
4. T. Maier, M. Jarrell, T. Pruschke, M. H. Hettler, "Quantum cluster theories", Rev. Mod. Phys. **77**, 1027 (2005). doi:10.1103/RevModPhys.77.1027
5. M. Caffarel, W. Krauth, "Exact diagonalization approach to correlated fermions in infinite dimensions: Mott transition and superconductivity", Phys. Rev. Lett. **72**, 1545 (1994). doi:10.1103/PhysRevLett.72.1545
6. Y. Lu, M. W. Haverkort, "Exact diagonalization as an impurity solver in dynamical mean field theory", Eur. Phys. J. Spec. Top. **226**, 2549 (2017). doi:10.1140/epjst/e2017-70042-4
7. S. S. Kancharla, B. Kyung, D. Sénéchal, M. Civelli, M. Capone, G. Kotliar, A.-M. S. Tremblay, "Anomalous superconductivity and its competition with antiferromagnetism in doped Mott insulators", Phys. Rev. B **77**, 184516 (2008). doi:10.1103/PhysRevB.77.184516
8. M. Civelli, M. Capone, A. Georges, K. Haule, O. Parcollet, T. D. Stanescu, G. Kotliar, "Nodal-antinodal dichotomy and the two gaps of a superconducting doped Mott insulator", Phys. Rev. Lett. **100**, 046402 (2008). doi:10.1103/PhysRevLett.100.046402
9. M. Civelli, "Doping-driven evolution of the superconducting state from a doped Mott insulator: Cluster dynamical mean-field theory", Phys. Rev. B **79**, 195113 (2009). doi:10.1103/PhysRevB.79.195113
10. S. Sakai, M. Civelli, M. Imada, "Hidden fermionic excitation boosting high-temperature superconductivity in cuprates", Phys. Rev. Lett. **116**, 057003 (2016). doi:10.1103/PhysRevLett.116.057003
11. A. Foley, S. Verret, A.-M. S. Tremblay, D. Sénéchal, "Coexistence of superconductivity and antiferromagnetism in the Hubbard model for cuprates", Phys. Rev. B **99**, 184510 (2019). doi:10.1103/PhysRevB.99.184510
12. E. Koch, G. Sangiovanni, O. Gunnarsson, "Sum rules and bath parametrization for quantum cluster theories", Phys. Rev. B **78**, 115102 (2008). doi:10.1103/PhysRevB.78.115102
13. T. N. Dionne, A. Foley, M. Rousseau, D. Sénéchal, "Pyqcm: An open-source Python library for quantum cluster methods", SciPost Phys. Codebases **23** (2023). doi:10.21468/SciPostPhysCodeb.23
14. D. Zgid, E. Gull, G. K.-L. Chan, "Truncated configuration interaction expansions as solvers for correlated quantum impurity models and dynamical mean-field theory", Phys. Rev. B **86**, 165128 (2012). doi:10.1103/PhysRevB.86.165128
15. C. Lin, A. A. Demkov, "Efficient variational approach to the impurity problem and its application to the dynamical mean-field theory", Phys. Rev. B **88**, 035123 (2013). doi:10.1103/PhysRevB.88.035123
16. Y. Lu, M. Höppner, O. Gunnarsson, M. W. Haverkort, "Efficient real-frequency solver for dynamical mean-field theory", Phys. Rev. B **90**, 085102 (2014). doi:10.1103/PhysRevB.90.085102
17. A. Go, A. J. Millis, "Adaptively truncated Hilbert space based impurity solver for dynamical mean-field theory", Phys. Rev. B **96**, 085139 (2017). doi:10.1103/PhysRevB.96.085139
18. Y. Lu, X. Cao, P. Hansmann, M. W. Haverkort, "Natural-orbital impurity solver and projection approach for Green's functions", Phys. Rev. B **100**, 115134 (2019). doi:10.1103/PhysRevB.100.115134
19. R.-Q. He, Z.-Y. Lu, "Quantum renormalization groups based on natural orbitals", Phys. Rev. B **89**, 085108 (2014). doi:10.1103/PhysRevB.89.085108
20. J.-M. Wang, Y.-H. Tian, Y. Chen, R. Zheng, R.-Q. He, Z.-Y. Lu, "iNORG: An open-source quantum impurity solver package based on the natural orbitals renormalization group", arXiv:2607.13993 (*preprint*).
21. J.-M. Wang, J.-X. Wang, R.-Q. He, L. Huang, Z.-Y. Lu, "Ab initio dynamical mean field theory with natural orbitals renormalization group impurity solver", npj Comput. Mater. **11**, 86 (2025). doi:10.1038/s41524-025-01586-6
22. Y. Wang, J. Wang, P. Törmä, K. Haule, "Superfluid Stiffness and the BKT Transition Temperature in Models for Cuprate Superconductors", arXiv:2611.39040 (*preprint*).
23. R. Bulla, A. C. Hewson, Th. Pruschke, "Numerical renormalization group calculations for the self-energy of the impurity Anderson model", J. Phys.: Condens. Matter **10**, 8365 (1998). doi:10.1088/0953-8984/10/37/021
24. F. B. Kugler, "Improved estimator for numerical renormalization group calculations of the self-energy", Phys. Rev. B **105**, 245132 (2022). doi:10.1103/PhysRevB.105.245132
25. A. Začinskis, F. T. Ebel, M. Pelz, F. B. Kugler, K. Held, J. von Delft, M. W. Haverkort, A. Gleis, "Symmetric estimator for discrete self-energy of discrete many-body systems", Phys. Rev. B (2026). doi:10.1103/hlx7-94t4 (arXiv:2605.04974)
26. A. Amaricci, L. Crippa, A. Scazzola, F. Petocchi, G. Mazza, L. de Medici, M. Capone, "EDIpack: A parallel exact diagonalization package for quantum impurity problems", Comput. Phys. Commun. **273**, 108261 (2022). doi:10.1016/j.cpc.2021.108261
27. L. Crippa, I. Krivenko, S. Giuli, G. Bellomia, A. Kowalski, F. Petocchi, et al., "Next-generation EDIpack: A Lanczos-based package for quantum impurity models featuring general broken-symmetry phases, flexible bath topologies and multi-platform interoperability", SciPost Phys. Codebases **58** (2025). doi:10.21468/SciPostPhysCodeb.58
28. O. Parcollet, M. Ferrero, T. Ayral, H. Hafermann, I. Krivenko, L. Messio, P. Seth, "TRIQS: A toolbox for research on interacting quantum systems", Comput. Phys. Commun. **196**, 398 (2015). doi:10.1016/j.cpc.2015.04.023
