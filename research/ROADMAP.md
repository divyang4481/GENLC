# Research milestones
| ID | Goal | Gate |
|---|---|---|
| G01 | Abstract graph spectra | analytic and numerical checks, matched controls |
| G02 | Effective three-mode model | Hermiticity, normalized eigenvectors, decoupled limits |
| G03 | Geometry-dependent effective interactions | derive and validate mapping, matched embedding controls |
| G04 | Many-body spin/phonon model | convergence and subsystem ablations |
| G05 | Disorder and decoherence | fixed-seed ensembles, uncertainty |
| G05B | Convergence, solver, statistical, thermodynamic & spectral validation | QuTiP cross-check, Fock/Krylov sweeps, TOST, Gibbs/BLP, spectral $R^2$ |
| G05C | Numerical closure | exact torus $M^*=8$ convergence, sparse/parity solver, open sweeps, honeycomb/kagome controls |
| G06A | Diamond NV⁻ physical reference model | SI units, DOIs, held-out benchmarks, sensing baseline, Jarmola $T_1(T)$, DFT/Phonopy input adapters |
| G06A-R | Scientific validation repair | non-circular provenance, full 3×3 $^{13}\text{C}$ tensor, protocol-separated sensing, baseline repro |
| G05D | Open-system solver closure | matrix-free Lindblad, MCWF trajectories, $M=1..7$ closure, secular Gibbs check, CUDA benchmark |
| G06B | First-principles bulk diamond | executed QE v7.6 DFT + Phonopy phonons, Birch-Murnaghan EOS, band structure, physical material graph |
| G06B-R | Bulk diamond convergence closure | `5/5 PASS`: `90 Ry / 12×12×12` joint `<1 meV/at`, `dos.x`, 54-atom `3×3×3` phonons (`1291.46 cm⁻¹`) |
| G05D-R | Joint quantum convergence & audit | corrected G05D classification, 2D `(M, N_ph)` sweep (`UNRESOLVED`), MCWF `C(⟨ρ⟩)` bias audit, G06A-R tol audit |
| DOC-01 | Physics/math docs & assets | 7 theory chapters, 12 SVGs, 4 report plots, 2 Mermaid sources, 33 verified BibTeX DOIs, rewritten `README.md` |
| G06C | Defect NV⁻ first-principles model | 63-atom $C_{3v}$ verified + 64-atom pristine SCF live; NV⁻ SCF/Hessian/GIPAW `NOT_RUN`/`RESOURCE_LIMIT` |
| G06C-R | Actual NV⁻ defect DFT physics | `5 PASS`, partial Hessian `PASS_APPROX` (`654.3 cm⁻¹`, `-18.2%` N softening), BFGS `-0.9882 eV`, exact $C_{3v}$ Löwdin spin; GIPAW/ZFS `METHOD_UNAVAILABLE` |
| G05D-R2 | Quantum numerical closure | `4/5 PASS` (quadrature bias fixed, 3000-traj MCWF, scale-aware float64 tol); joint `(M, N_ph)` honestly `UNRESOLVED` (`0.01096 > 0.01`) |
| G06B-R2 | Matched phonon convergence | Matched `60 Ry` `16` vs `54` BZ RMSE **`0.810 THz`** (`UNRESOLVED`), `54`-atom `LR/NN = 0.228`, `128`-atom `RESOURCE_LIMIT` |
| G07A | Independent validation & literature audit | `41/41` CrossRef DOIs resolved (2 mismatches fixed), SHA-256 frozen splits (`0` leakage), SiC/hBN comparison |
| G07 | Blind experimental validation | awaiting open-licensed digitized ODMR/strain curves & GIPAW/ZFS HPC runs |
| G08 | Material inverse design | AI-assisted search over validated physical configurations |

G01–G05, G05B, G05C, G05D, G05D-R, **G05D-R2 (`4/5 PASS`, joint `(M, N_ph)` honestly `UNRESOLVED`)**, G06A, G06A-R, G06B, **G06B-R (`5/5 PASS`)**, **G06B-R2 (`16` vs `54` BZ RMSE `0.810 THz` `UNRESOLVED`)**, G06C, **G06C-R (`5 PASS`, partial Hessian `APPROX`, GIPAW/ZFS `METHOD_UNAVAILABLE`)**, **G07A (`PARTIAL` — `41/41` CrossRef verified, 2 fixes)**, and DOC-01/DOC-02 are complete. Next: HPC `gipaw.x` + PyZFS + FNV + HSE06 for NV⁻, `extended` MCWF / TT-MPS for `(5,5)`, and open-licensed experimental curve digitization for blind G07 evaluation. No experiment assumes nuclear energy generation.
