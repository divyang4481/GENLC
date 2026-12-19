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
| G06C | Defect NV⁻ first-principles model | relaxed NV⁻ supercell, defect levels, localized vibrational modes & spin-phonon coupling |
| G07 | Independent experimental validation | blind predictions vs curated external measurements & honest novelty assessment |
| G08 | Material inverse design | AI-assisted search over validated physical configurations |

G01–G05, G05B, G05C, G05D (**4/4 PASS**), G06A, G06A-R (**5/5 runnable PASS, 1 DATA_UNAVAILABLE**), and G06B (**4/5 PASS, `G06B_1` strict 1 meV/at UNRESOLVED**) are implemented and verified. Next: tighten G06B cutoffs if needed, then execute G06C (NV⁻ defect supercell) and G07 (blind literature validation). No experiment assumes nuclear energy generation.
