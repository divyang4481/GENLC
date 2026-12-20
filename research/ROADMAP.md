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
| G05D-R3 | Complete open-system numerical closure | Cross-solver `<1e-6`, SHA-256 fingerprints, adaptive MCWF CI95 bounds; `[4,4]→[5,4]` `UNRESOLVED_EXCEEDS_TOL` |
| G06B-R3 | Extended bulk phonon convergence | `q=24→32` DOS converged (`0.00002 THz`); `128`-atom honestly `RESOURCE_LIMITED` |
| G06D | First-principles spin Hamiltonian | Relaxed 63-atom NV⁻ `PyZFS 60 Ry`: **`D = 2748.43 MHz` (`-4.24%` vs `2870 MHz`)**, `C3v` verified; `gipaw.x` `METHOD_UNAVAILABLE` |
| G06E | Ab initio spin–phonon coupling | Central FD `∂D/∂Qₖ` via QE+PyZFS: `m3` (`A1`) `-940.62`, `m1` (`E`) `578.09 MHz/(Å√amu)`, `0.15%` linearity; `dA/dQ` `METHOD_UNAVAILABLE` |
| G06F | Quantum dynamics & coherence | `PyCCE 1.1.1` + `QuTiP 5.3.0`: `CCE-1/2/3` converged (`0.527→0.505 ms`), `T2*` vs `T2` vs `T1` separated |
| G07B | Expanded independent validation | `47/47` CrossRef DOIs resolved, frozen SHA-256 manifest, `0` leakage |
| G08A | Scoped inverse materials design | 5-layer graph + SciPy Pareto (`T1` knee `0.186%` $^{13}\text{C}$, `SCOPED_BASELINE_DESIGN`) |
| G08B | Comparative material screening | 7 stable-isotope hosts registered (`0` schema errors; no secondary DFT) |
| T-GN01 | Nuclear-transition literature track | Separate literature-only review (nonradioactive pipeline preserved) |
| T-G06DR | QE-GIPAW 7.6 integration | Isolated `q-e@qe-7.6` + `qe-gipaw@7.6`; `KCl:O2-` (`-0.16%` K / `-1.63%` O); NV⁻ PAW $^{14}\text{N}$ `-2.305 MHz` (`-8.3%`), $^{13}\text{C}$ `A_dip_zz +54.24 MHz` (`+10.9%`); NC `-2.750 MHz`; `g_tensor` `DEFERRED_RESOURCE_TIME` |
| T-G06ER | Symmetry-resolved spin–phonon tensors | Exact `C3v` projectors (`3A1+1A2+4E`), pure `m0` live `|dE/dD| = 0.00723 / 0.00307` (`37× / 87×` drop), SO(3) `5.92e-16`, `63`-at embedding (`0` imag, `ASR 1.82e-9`); `dA/dQ` `PENDING_G06DR` |
| T-G06G | Advanced quantum spin–phonon | SymPy `6/6` allowed / `3/3` forbidden, `E` peak `70.0 meV` vs `73±4 meV`, QuTiP detailed balance `TD=1.77e-16`; ab initio `T1` deferred |
| T-G06FR | Physical decoherence budget | Live PyCCE DD (`0.001→1.377 ms`), P1/surface/T/B separated, `+47.2%` G06F gap preserved |
| T-G07C | Frozen independent predictive tests | `28` records (`16` indep., `0` leakage), `6 PASS / 1 UNRESOLVED / 1 DATA_UNAVAILABLE`, separated exp/num/model uncertainties |
| T-G08C | Geometry vs isotope study | Live PyCCE 6-realization matched controls (`0/3` geom. wins `p<0.05`); Sobol `S_T`: P1 `0.635`, `13C` `0.617`, `R_dep` `0.003` |
| T-G09A | Material engineering spec | `GENLC-DIA-NV-ISO-01` proposal + ASE/pymatgen CIF/POSCAR/JSON export |
| T-G05DR4 | Remaining open-system convergence | `1000`-traj MCWF `[4,4]→[5,4]` `Δp_e=0.01141`, `CI95=0.00340` (`UNRESOLVED_EXCEEDS_TOL`); `[5,5]`/`[6,4]` `RESOURCE_LIMITED` |
| T-ENG03 | Resource scheduler & isolated envs | `scheduler.py`, `qe_gipaw.yml`, `optimization.yml`, optional Slurm profiles |
| T-DOC04 | Continuous documentation | Theory `14–16`, Mermaid, 4 new report-backed SVG plots, notebook `28`, `52` CrossRef DOIs |

G01–G05, G05B–G05D-R4, G06A–G06G, G07A–G07C, G08A–G08C, G09A, and T-GN01 are executed and documented on branch `g06dr-g06g-material-validation` (branched from `main` `079dac6`). No experiment assumes nuclear energy generation or claims unverified geometry/material superiority.
