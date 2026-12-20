# GENLC System Architecture

GENLC separates **canonical numerical code** (`src/genlc/`), **declarative parameters** (`configs/`, `params.yaml`), **tracked summary evidence** (`reports/`), **DVC-managed heavy artifacts** (`artifacts/`), **scientific documentation** (`docs/`, `research/`), and **thin exploration notebooks** (`notebooks/`).

## Module Map

| Layer | Modules | Responsibility |
|---|---|---|
| Abstract graph & effective models (G01–G03) | `geometry.py`, `hybrid.py`, `coupling.py` | Lattice graph Laplacians, 3-mode hybrid eigenproblem, single-excitation $(2+N)$ embedding & Schrieffer–Wolff checks |
| Many-body & sparse solvers (G04, G05C) | `manybody.py`, `sparse_solver.py`, `convergence.py` | Two-qubit + $M$-mode Krylov-Fock Hamiltonians, $\mathbb{Z}_2$ parity/RWA sectors, Wootters concurrence |
| Open quantum systems (G05, G05B, G05D, G05D-R) | `open_systems.py`, `thermodynamics.py`, `matrix_free_solver.py`, `quantum_trajectories.py`, `g05b.py`, `g05c.py`, `g05d.py`, `g05dr.py` | Sparse Liouvillian `expm_multiply`, matrix-free Lindblad (RK45/RK4/Arnoldi), MCWF trajectories, Gibbs/first-law audits |
| NV⁻ physical reference (G06A, G06A-R) | `materials.py`, `nv_center.py`, `hyperfine_tensor.py`, `nv_phonons.py`, `nv_sensing.py`, `nv_benchmark.py`, `g06a.py`, `g06ar.py` | SI-unit $^3A_2$ spin Hamiltonian, 3×3 bond-frame $^{13}\text{C}$ tensors, ODMR/GSLAC, protocol-separated shot-noise sensitivity |
| First-principles materials (G06B, G06B-R, G06C) | `first_principles/{crystal,qe_runner,phonopy_runner,convergence,electronic_structure,dynamical_matrix,material_graph,nv_defect}.py`, `dft_adapters.py`, `g06b.py`, `g06br.py`, `g06c.py` | Quantum ESPRESSO v7.6 & Phonopy 2.21.2 drivers (native or WSL2), EOS, bands, DOS, force constants, NV⁻ defect supercell |
| Audit, quantum information & comparative baths (AUDIT05–G10A) | `audit05.py`, `g08d.py`, `g06h.py`, `qe_campaign.py`, `gipaw_normalization.py`, `g06fr2.py`, `g05dr5.py`, `quantum_register.py`, `quantum_gates.py`, `quantum_storage.py`, `g10a.py` | AST report-interface scan, exact-count PyCCE designs in the NV frame, resumable WSL QE-GIPAW campaigns, streaming GKSL RK4, dressed register Hamiltonians, synchronized CNOT, exact reset channel, diamond vs 4H-SiC |
| CLI & orchestration | `run.py` | Unified stage runner: `python -m genlc.run --params params.yaml --stage <stage>` |

## Data Flow

![GENLC Multiscale Architecture](assets/svg/genlc_architecture.svg)

See [docs/assets/mermaid/multiscale_pipeline.mmd](assets/mermaid/multiscale_pipeline.mmd) and [docs/assets/mermaid/mathematical_hierarchy.mmd](assets/mermaid/mathematical_hierarchy.mmd) for editable Mermaid sources; the AUDIT05–G10A flow is in [docs/assets/mermaid/audit05_to_g10a_workflow.mmd](assets/mermaid/audit05_to_g10a_workflow.mmd).

## Design Principles

1. **No duplicated algorithms in notebooks:** notebooks import from `genlc` or read committed JSON reports.
2. **CPU-first reproducibility:** default CPU (`numpy`, `scipy`, `qutip`); GPU (RTX 4050) benchmarked transparently and skipped when slower than CPU sparse BLAS.
3. **Strict separation of evidence:** lightweight unit tests and CI run without external DFT binaries; DFT stages execute locally in WSL2 Quantum ESPRESSO v7.6 and record `NOT_RUN` when unavailable.
4. **Historical preservation:** repair/refinement stages (`G06A-R`, `G05D-R`, `G06B-R`) write new reports rather than overwriting earlier milestone outputs.
