# GENLC Documentation Index

Welcome to the documentation for **GENLC (Geometric Electron–Nucleus–Lattice Coupling)**, a reproducible computational condensed-matter and quantum physics research platform.

> **Scope note:** GENLC studies strictly nonradioactive condensed-matter systems—electronic structure, electron spin, nuclear spin, and lattice vibrations (phonons). It does **not** investigate internal nuclear excitation, strong-force energy extraction, or nuclear binding-energy engineering.

## Theory Chapters

| Chapter | Title | Focus | Primary Code Links |
|---|---|---|---|
| [00](theory/00_physical_foundations.md) | Physical Foundations | Energy scales, electromagnetic spin interactions, phonons, hyperfine coupling, why geometry-dependence is a testable hypothesis | `src/genlc/materials.py` |
| [01](theory/01_mathematical_framework.md) | Mathematical Framework | Graph Laplacians vs dynamical matrices, Hilbert/Liouville spaces, partial traces, concurrence, Krylov/Fock truncation | `src/genlc/geometry.py`, `src/genlc/sparse_solver.py` |
| [02](theory/02_electronic_structure_and_dft.md) | Electronic Structure & DFT | Born–Oppenheimer, Kohn–Sham DFT, PBE, PAW pseudopotentials, cutoffs, k-meshes, EOS, band-gap limits | `src/genlc/first_principles/` |
| [03](theory/03_phonons_and_lattice_geometry.md) | Phonons & Lattice Geometry | Harmonic approximation, force constants, dynamical matrix, acoustic/optical modes, ASR, DOS, material graph | `src/genlc/first_principles/phonopy_runner.py`, `src/genlc/first_principles/material_graph.py` |
| [04](theory/04_hybrid_quantum_hamiltonian.md) | Hybrid Quantum Hamiltonian | Coupled electron–nuclear–phonon Hamiltonian, 3×3 bond-frame hyperfine tensors, NV⁻ reference model | `src/genlc/hybrid.py`, `src/genlc/coupling.py`, `src/genlc/nv_center.py`, `src/genlc/hyperfine_tensor.py` |
| [05](theory/05_open_quantum_systems.md) | Open Quantum Systems | GKSL/Lindblad master equations, local vs secular baths, MCWF trajectories, convergence lessons (G05B–G05D-R) | `src/genlc/open_systems.py`, `src/genlc/matrix_free_solver.py`, `src/genlc/quantum_trajectories.py` |
| [06](theory/06_quantum_sensing.md) | Quantum Sensing | ODMR, DC Ramsey ($T_2^*$), AC Hahn-echo ($T_2$), dynamical decoupling, shot-noise sensitivity vs device measurements | `src/genlc/nv_sensing.py`, `src/genlc/g06ar.py` |
| [07](theory/07_defect_electronic_structure.md) | Defect Electronic Structure | 63-atom NV⁻ supercell, spin-polarized $a_1/e$ defect levels, BFGS relaxation, $C_{3v}$ symmetry, Löwdin spin, FNV/HSE06 limits | `src/genlc/first_principles/nv_defect_analysis.py`, `src/genlc/g06cr.py` |
| [08](theory/08_spin_phonon_coupling.md) | Spin–Phonon Coupling | Normal-mode derivatives $\partial \mathbf{D}/\partial Q_k$, strain derivatives, GIPAW hyperfine requirements, embedded partial Hessian | `src/genlc/g06cr.py`, `src/genlc/hyperfine_tensor.py` |
| [09](theory/09_spectral_density_and_decoherence.md) | Spectral Density & Decoherence | $J(\omega)$, LDOS, participation ratios, quadrature bias, joint $(M, N_{\text{ph}})$, mixed-state concurrence convexity | `src/genlc/g05dr2.py`, `src/genlc/matrix_free_solver.py` |
| [10](theory/10_experimental_validation.md) | Experimental Validation | Anti-circularity taxonomy, SHA-256 frozen splits, scale-aware float64 tolerances, live CrossRef audit | `src/genlc/g07a.py`, `scripts/audit_references_crossref.py` |
| [17](theory/17_quantum_register_gates_storage.md) | Register, Gates, Storage & Bath Comparisons | NV-frame CCE, exact-count paired design, exact $T_1$/$T_2$ composition, dressed manifolds, synchronized CNOT, reset channel, diamond vs 4H-SiC | `src/genlc/quantum_register.py`, `src/genlc/quantum_gates.py`, `src/genlc/quantum_storage.py`, `src/genlc/g08d.py`, `src/genlc/g10a.py` |
| [18](theory/18_predictive_physics_and_qpu.md) | Predictive Physics & GENLC-QPU | PyCCE echo convention, C3v partner prediction, frozen revival confirmation, physical-noise coherence, spin-phonon T1 and telegraph flips, 2-D basis budget, Lie controllability, GRAPE, DD register gates, geometry search, evidence-linked proposals | `src/genlc/audit06.py`, `src/genlc/g06hr.py`, `src/genlc/g08e.py`, `src/genlc/g06fr3.py`, `src/genlc/g06i.py`, `src/genlc/g05dr6.py`, `src/genlc/q04.py`, `src/genlc/qpu.py`, `src/genlc/q06.py`, `src/genlc/g09b.py` |

## Platform Guides

- [System Architecture](architecture.md) — package layout, pipeline stages, and data flow
- [Equation Traceability Matrix](EQUATION_TRACEABILITY.md) — equation → assumption → reference → code → test → report mapping
- [Reproducibility Guide](reproducibility.md) — Python/Conda/WSL2 setup, DVC stages, and CI separation
- [Agent Workflow](agent-workflow.md) — shared Git-tracked memory and synchronized multi-agent rules

## Research Governance

- [Hypothesis](../research/HYPOTHESIS.md) — original GHQM hypothesis, refined spectral hypothesis, and null hypothesis
- [Theoretical Framework](../research/THEORETICAL_FRAMEWORK.md) — compact six-layer research synthesis
- [Evidence Matrix](../research/EVIDENCE_MATRIX.md) — claim-by-claim status ledger (established, implemented, unresolved, proposed)
- [Roadmap](../research/ROADMAP.md) — completed and upcoming scientific gates (G01–G08)
- [Applications](../research/applications.md) — scientific feasibility matrix (sensing, memory, semiconductors, thermal)
- [Literature Review](../research/literature/LITERATURE_REVIEW.md), [References](../research/literature/REFERENCES.md), [BibTeX](../research/literature/REFERENCES.bib)

## Visual Assets

- Editable conceptual SVGs: `docs/assets/svg/` (12 scientific diagrams)
- Mermaid source diagrams: `docs/assets/mermaid/`
- Report-backed numerical SVG plots: `docs/assets/plots/` (regenerated via `python scripts/generate_research_figures.py`)
