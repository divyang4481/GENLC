# 03 — Phonons and Lattice Geometry

This chapter explains how atomic geometry maps to real interatomic force constants, dynamical matrices, phonon dispersions, and vibrational densities of states—and why an abstract graph Laplacian is fundamentally different from a physical crystal dynamical matrix.

---

## 1. Harmonic Approximation and Force-Constant Tensors

Expanding the Born–Oppenheimer potential energy $E_{\text{BO}}$ in small atomic displacements $u_{i\alpha}$ ($\alpha \in \{x,y,z\}$) about equilibrium ($\partial E / \partial u_{i\alpha} = 0$):

$$
E_{\text{BO}}(\mathbf{u}) \approx E_0 + \frac{1}{2} \sum_{i\alpha, j\beta} \Phi_{i\alpha, j\beta}\, u_{i\alpha} u_{j\beta},
\qquad
\Phi_{i\alpha, j\beta} = \left.\frac{\partial^2 E_{\text{BO}}}{\partial u_{i\alpha}\partial u_{j\beta}}\right|_{\mathbf{0}} = -\left.\frac{\partial F_{j\beta}}{\partial u_{i\alpha}}\right|_{\mathbf{0}}.
$$

In **Phonopy** (Togo & Tanaka 2015, Togo 2023), $\Phi$ is extracted via finite displacements ($\Delta u = 0.01\text{ \AA}$, checked for linearity across $0.005\text{–}0.02\text{ \AA}$ in G06B-R) using Hellmann–Feynman forces computed by Quantum ESPRESSO `pw.x`.

- **Code link:** `src/genlc/first_principles/phonopy_runner.py`, `src/genlc/g06br.py`.

## 2. Mass-Weighted Dynamical Matrix and Normal Modes

![Physical Dynamical Matrix](../assets/svg/physical_dynamical_matrix.svg)

Applying Bloch's theorem to the equations of motion $m_i \ddot{u}_{i\alpha} = -\sum_{j\beta}\Phi_{i\alpha,j\beta}u_{j\beta}$ gives:

$$
D_{i\alpha,j\beta}(\mathbf{q}) = \frac{1}{\sqrt{m_i m_j}} \sum_{\mathbf{R}} \Phi_{i\alpha,j\beta}(\mathbf{0}, \mathbf{R}) e^{i\mathbf{q}\cdot\mathbf{R}},
\qquad
D(\mathbf{q})\,\mathbf{e}_{\mathbf{q}\nu} = \omega_{\mathbf{q}\nu}^2\,\mathbf{e}_{\mathbf{q}\nu}.
$$

With 2 atoms per primitive cell, diamond has $3 \times 2 = 6$ phonon branches:
- **3 acoustic modes** (2 TA, 1 LA): atoms in the basis move *in phase*; $\omega(\mathbf{q}\to 0) \to 0$.
- **3 optical modes** (2 TO, 1 LO, degenerate $T_{2g}$ triplet at $\Gamma$ in nonpolar diamond): atoms move *out of phase*; experimental Raman frequency $1332.5\text{ cm}^{-1}$ (`39.95 THz`, Solin & Ramdas 1970).

![Acoustic and Optical Modes](../assets/svg/phonon_modes.svg)

## 3. Acoustic Sum Rule and Dynamical Stability

Rigid translation of the entire crystal must exert zero net force, enforcing the **Acoustic Sum Rule (ASR)**:

$$
\sum_{j} \Phi_{i\alpha, j\beta} = 0 \qquad \forall\, i,\alpha,\beta.
$$

- **Important diagnostic (G06B-R):** Phonopy's `symmetrize_force_constants(level=2)` enforces ASR numerically. G06B-R explicitly reports the ASR residual **both before and after symmetrization** so numerical noise is never hidden.
- **Dynamical stability:** $\omega_{\mathbf{q}\nu}^2 \ge 0$ everywhere in the Brillouin zone (allowing small numerical noise $\ge -0.15\text{ THz}$). Imaginary frequencies indicate a saddle point or unstable structure.

## 4. Phonon Density of States (DOS)

$$
g(\omega) = \frac{1}{N_{\mathbf{q}}} \sum_{\mathbf{q},\nu} \delta(\omega - \omega_{\mathbf{q}\nu}),
\qquad \int_0^\infty g(\omega)\,d\omega = 3 n_{\text{basis}}.
$$

The local vibrational DOS (LDOS) projected onto atom $i$ weights each mode by $|\mathbf{e}_{\mathbf{q}\nu}(i)|^2$ (`ldos_weights_atom0` in `material_graph.py`).

## 5. Abstract Graph Laplacian vs Physical Dynamical Matrix

A core scientific result of **G06B** (`reports/g06b_material.json`, 16-atom diamond supercell) demonstrates quantitatively why the unweighted graph Laplacian $L = \mathcal{D} - A$ used in G01–G05C cannot substitute for $D(\mathbf{q})$:

| Property | Abstract Graph Laplacian $L$ | Physical Dynamical Matrix $D(\mathbf{0})$ (G06B) |
|---|---|---|
| Degrees of freedom | $N = 16$ (1 scalar/atom) | $3N = 48$ (3 vector DOFs/atom) |
| Edge / block weights | Binary nearest-neighbor ($0$ or $1$) | Full $3\times 3$ tensor $\Phi_{ij}$ ($\text{eV/\AA}^2$) |
| Atomic masses | Ignored | Mass-weighted $(m_i m_j)^{-1/2}$ |
| Long-range coupling | $0$ (strictly NN) | `max(non-NN)/mean(NN) = 0.404` (`7.21` vs `17.83 eV/Å²`) |
| Acoustic / optical separation | None | 3 acoustic ($\approx 0$ at $\Gamma$) + 3 optical (`1290.3 cm⁻¹` at $\Gamma$) |
| Eigenvalue range | `[0, 8]` (dimensionless) | `[0, 38.68 THz]` (`48` physical modes) |

> **Caveat:** Bulk diamond phonons alone do **not** determine NV⁻ defect spin–phonon matrix elements. Defect-localized vibrational modes and spin–phonon coupling require a defect supercell (G06C).

## References

- Togo & Tanaka, *Scr. Mater.* **108**, 1 (2015), [`10.1016/j.scriptamat.2015.07.021`](https://doi.org/10.1016/j.scriptamat.2015.07.021).
- Togo, *J. Phys. Soc. Jpn.* **92**, 012001 (2023), [`10.7566/JPSJ.92.012001`](https://doi.org/10.7566/JPSJ.92.012001).
- Togo et al., *J. Phys.: Condens. Matter* **35**, 353001 (2023), [`10.1088/1361-648X/acd831`](https://doi.org/10.1088/1361-648X/acd831).
- Baroni et al., *Rev. Mod. Phys.* **73**, 515 (2001), [`10.1103/RevModPhys.73.515`](https://doi.org/10.1103/RevModPhys.73.515).
- Solin & Ramdas, *Phys. Rev. B* **1**, 1687 (1970), [`10.1103/PhysRevB.1.1687`](https://doi.org/10.1103/PhysRevB.1.1687).
