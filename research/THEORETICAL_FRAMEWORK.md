# GENLC Six-Layer Theoretical Framework

This document synthesizes the multiscale structure documented in detail in [`docs/theory/00..06`](../docs/index.md#theory-chapters).

| Layer | Mathematical Object | Key Equation | Implementation | Status |
|---|---|---|---|---|
| **1. Material Geometry** | $\mathcal{M} = \{(\mathbf{R}_i, Z_i, m_i)\}_{i=1}^N$, $G = (V,E,W)$ | $L = \mathcal{D} - A$ | `geometry.py`, `first_principles/crystal.py` | Implemented |
| **2. Electronic Structure** | Kohn–Sham orbitals $\psi_{n\mathbf{k}}$, density $n(\mathbf{r})$ | $[-\frac{\hbar^2}{2m_e}\nabla^2 + V_{\text{eff}}]\psi_i = \epsilon_i \psi_i$ | `first_principles/qe_runner.py`, `g06b.py`, `g06br.py`, `g06c.py` | Executed (bulk diamond QE v7.6) |
| **3. Force Constants & Phonons** | Hessian $\Phi_{i\alpha,j\beta}$, dynamical matrix $D(\mathbf{q})$ | $D(\mathbf{q})\mathbf{e}_{\mathbf{q}\nu} = \omega_{\mathbf{q}\nu}^2 \mathbf{e}_{\mathbf{q}\nu}$ | `first_principles/phonopy_runner.py`, `material_graph.py` | Executed (bulk diamond Phonopy 2.21.2) |
| **4. Hybrid Quantum Hamiltonian** | Composite space $\mathcal{H}_e \otimes \mathcal{H}_n \otimes \mathcal{H}_p$ | $H = H_e + H_n + H_p + H_{en} + H_{ep} + H_{np}$ | `hybrid.py`, `coupling.py`, `manybody.py`, `nv_center.py`, `hyperfine_tensor.py` | Spin/hyperfine physical; $H_{ep}/H_{np}$ synthetic or phenomenological |
| **5. Open Quantum Dynamics** | Density matrix $\rho(t)$, dissipators $\{L_k\}$ | $\dot{\rho} = -\frac{i}{\hbar}[H,\rho] + \sum_k(L_k\rho L_k^\dagger - \frac{1}{2}\{L_k^\dagger L_k,\rho\})$ | `open_systems.py`, `matrix_free_solver.py`, `quantum_trajectories.py` | Implemented & validated vs QuTiP |
| **6. Spectral Engineering** | Discrete/continuous bath spectral density | $J(\omega) = \sum_k |g_k|^2 \delta(\omega - \omega_k)$ | `g05b.py`, `g05c.py` (synthetic); defect $J(\omega)$ pending | Hypothesis under test |

![Spectral Engineering Hypothesis](../docs/assets/svg/spectral_engineering.svg)

## Scientific Discipline Rules

1. **No skipped layers:** Ab initio spin–phonon relaxation cannot be inferred from abstract graph Laplacians or bulk phonon frequencies alone.
2. **Matched controls:** Every geometry comparison must match effective coupling norms, mode frequencies, and finite-size boundaries.
3. **Provenance separation:** Every benchmark is classified as `ANALYTICAL_VERIFICATION`, `CALIBRATION`, `INTERNAL_CONSISTENCY`, `INDEPENDENT_VALIDATION`, or `DATA_UNAVAILABLE`.
4. **Honest convergence:** Fixed-cutoff mode convergence and joint `(M, N_ph)` convergence are reported separately; unresolved DFT or quantum gates are never hidden.
