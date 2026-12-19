# 12 — Ab Initio Spin–Phonon Coupling Derivatives (G06E)

## 1. Normal-Coordinate Displacement & Central Finite Differences

Using normalized mass-weighted eigenvectors $\mathbf{e}_k$ from G06C-R's 4-atom defect-core dynamical matrix ($\text{N} + 3\text{C}$, 12 DOFs):

$$
\mathbf{u}_{i,\alpha}^{(\pm)} = \pm \frac{\Delta Q_k}{\sqrt{m_i}}\, e_{i\alpha, k}, \qquad
\left(\frac{\partial \mathbf{D}}{\partial Q_k}\right)_0 \approx \frac{\mathbf{D}(+\Delta Q_k) - \mathbf{D}(-\Delta Q_k)}{2\Delta Q_k}
$$

Zero-point spin–phonon coupling strength in Hz:
$$
g_k^{\text{axial}} = \sqrt{\frac{\hbar}{2\omega_k}} \left|\frac{\partial D}{\partial Q_k}\right|, \qquad
g_k^{\perp} = \sqrt{\frac{\hbar}{2\omega_k}} \sqrt{\left(\frac{\partial E_x}{\partial Q_k}\right)^2 + \left(\frac{\partial E_y}{\partial Q_k}\right)^2}
$$

Units: $\Delta Q_k$ in $\text{\AA}\sqrt{\text{amu}}$ ($1\text{ \AA}\sqrt{\text{amu}} = 1.2886\times 10^{-23}\text{ m}\sqrt{\text{kg}}$), derivatives in $\text{MHz}/(\text{\AA}\sqrt{\text{amu}})$ and $\text{Hz}/(\text{m}\sqrt{\text{kg}})$.

## 2. $C_{3v}$ Symmetry Selection Rules
- **$A_1$ modes** (totally symmetric, e.g., N axial `654.3 cm⁻¹` and 3×C breathing `711.6 cm⁻¹`) modulate the axial splitting $D$ (`|∂E/∂Q| / |∂D/∂Q| ≪ 1`).
- **$E$ modes** (doubly degenerate transverse, e.g., `663.3 cm⁻¹`) split the transverse strain terms $E_x, E_y$ (`|∂E/∂Q| / |∂D/∂Q| ≫ 1`).

## 3. Explicit Caveats
- The 4-atom clamped-host modes are **discrete localized core vibrations**, NOT a converged continuum bulk phonon bath — absolute physical continuum spectral density $J(\omega)$ is **not** claimed.
- Nuclear hyperfine derivatives $\partial \mathbf{A}/\partial Q_k$ require `gipaw.x` (`METHOD_UNAVAILABLE`).
