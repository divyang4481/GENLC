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
| G07 | Independent experimental validation | blind predictions vs curated external measurements & honest novelty assessment |
| G08 | Material inverse design | AI-assisted search over validated physical configurations |

G01–G05, G05B, G05C, G05D, G05D-R (joint `(M, N_ph)` honestly `UNRESOLVED`), G06A, G06A-R (`5/5` runnable `PASS`, 1 `DATA_UNAVAILABLE`), G06B (`4/5 PASS`), **G06B-R (`5/5 PASS`)**, and **DOC-01** are complete; **G06C** is scoped with live 64-atom pristine SCF (`NV⁻` SCF awaits `N` UPF; `gipaw.x`/Hessian deferred). Next: obtain `N` UPF / HPC resources for full G06C and curate digitized datasets for G07. No experiment assumes nuclear energy generation.
