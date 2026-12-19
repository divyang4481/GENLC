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

## Platform Guides

- [System Architecture](architecture.md) — package layout, pipeline stages, and data flow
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
