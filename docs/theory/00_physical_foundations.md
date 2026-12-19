# 00 — Physical Foundations of GENLC

> **Scope Statement:** GENLC studies strictly nonradioactive condensed-matter physics—electronic states, electron spins, nuclear spins, and lattice vibrations (phonons). Electromagnetic spin–lattice interactions operate in the **neV–meV** energy range, roughly **9 to 15 orders of magnitude below** nuclear binding energies (MeV). Nothing in GENLC accesses, excites, or extracts energy from internal nuclear structure or the strong nuclear force.

## 1. Energy Scales in Solid-State Spin–Phonon Matter

Understanding why electron–nuclear–phonon coupling belongs purely to atomic and condensed-matter physics begins with dimensional analysis of the energy scales involved:

| Degree of Freedom | Characteristic Energy | Frequency Scale ($E/h$) | Equivalent Temp ($E/k_B$) | Typical Origin |
|---|---|---|---|---|
| Nuclear binding (strong force) | $\sim 8\text{ MeV/nucleon}$ | $\sim 2\times 10^{21}\text{ Hz}$ | $\sim 10^{11}\text{ K}$ | Strong force (**outside scope**) |
| Covalent bond / electronic band gap (diamond) | $5.47\text{ eV}$ | $1.32\times 10^{15}\text{ Hz}$ | $6.35\times 10^4\text{ K}$ | Coulomb interaction |
| Optical phonon ($\Gamma$, diamond) | $165\text{ meV}$ | $39.95\text{ THz}$ ($1332.5\text{ cm}^{-1}$) | $1917\text{ K}$ | Interatomic restoring forces |
| NV⁻ local vibrational mode (Orbach $\Delta$) | $73(4)\text{ meV}$ | $17.7\text{ THz}$ | $847\text{ K}$ | Defect-localized lattice mode |
| NV⁻ ground-state ZFS ($D_{\text{gs}}$) | $11.87\text{ }\mu\text{eV}$ | $2.870\text{ GHz}$ | $0.138\text{ K}$ | Electron spin–spin dipolar |
| First-shell $^{13}\text{C}$ hyperfine ($A$) | $\sim 0.54\text{ }\mu\text{eV}$ | $\sim 129\text{ MHz}$ | $6.2\text{ mK}$ | Fermi contact + dipolar |
| $^{14}\text{N}$ nuclear quadrupole ($P$) | $-20.7\text{ neV}$ | $-5.01\text{ MHz}$ | $0.24\text{ mK}$ | Electric field gradient |
| $^{14}\text{N}$ hyperfine ($A_\parallel$) | $-8.85\text{ neV}$ | $-2.14\text{ MHz}$ | $0.10\text{ mK}$ | Electron–nuclear magnetic |
| Nuclear Zeeman ($^{13}\text{C}$ at $50\text{ mT}$) | $2.21\text{ neV}$ | $0.535\text{ MHz}$ | $25.7\text{ }\mu\text{K}$ | Nuclear magnetic moment in $\mathbf{B}$ |

Conversion factors (exact SI 2019 definitions):

$$
1\text{ eV} = 1.602176634 \times 10^{-19}\text{ J}, \qquad
\frac{1\text{ eV}}{h} = 2.417989242 \times 10^{14}\text{ Hz}, \qquad
\frac{1\text{ THz}}{c} = 33.3564095\text{ cm}^{-1}.
$$

![Physical Energy Scales](../assets/svg/energy_scales.svg)

## 2. Electromagnetic Spin Interactions

In a crystal without radioactive decay, nuclei behave as point-like **static-structure** particles carrying magnetic dipole moments $\boldsymbol{\mu}_I = \gamma_N \hbar \mathbf{I}$ (and, for $I \ge 1$, electric quadrupole moments $Q$). Their internal nucleon excitations lie at $\sim 10^5\text{–}10^7\text{ eV}$ and remain strictly frozen in their nuclear ground states.

Electrons carry both charge $-e$ and spin angular momentum $\hbar \mathbf{S}$ with magnetic moment $\boldsymbol{\mu}_S = -g_e \mu_B \mathbf{S}$, where $\mu_B = e\hbar / (2m_e) \approx 9.274\times 10^{-24}\text{ J/T}$ is the Bohr magneton. Because the nuclear magneton $\mu_N = e\hbar / (2m_p)$ is smaller by $m_e/m_p \approx 1/1836$, nuclear gyromagnetic ratios $\gamma_N$ are roughly three orders of magnitude smaller than $\gamma_e \approx 28.025\text{ GHz/T}$.

The **hyperfine interaction** couples the electron spin density $\rho_s(\mathbf{r})$ to a nuclear spin $\mathbf{I}$ electromagnetically via:

$$
H_{\text{hf}} = \underbrace{\frac{2\mu_0}{3} g_e \mu_B \gamma_N \hbar |\psi_s(\mathbf{R}_N)|^2 \mathbf{S}\cdot\mathbf{I}}_{\text{Fermi contact (isotropic)}}
+ \underbrace{\frac{\mu_0}{4\pi} g_e \mu_B \gamma_N \hbar \int \rho_s(\mathbf{r}) \frac{3(\mathbf{S}\cdot\hat{\mathbf{u}})(\mathbf{I}\cdot\hat{\mathbf{u}}) - \mathbf{S}\cdot\mathbf{I}}{|\mathbf{r}-\mathbf{R}_N|^3}\,d^3r}_{\text{Magnetic dipolar (anisotropic)}}.
$$

In compact tensor form this reads $H_{en} = \mathbf{S}^T A \mathbf{I}$ (see [Chapter 04](04_hybrid_quantum_hamiltonian.md)). Notice why the **crystal geometry and electronic wavefunction** directly set $A$: changing atomic positions modifies $|\psi_s(\mathbf{R}_N)|^2$ and the anisotropic dipolar integral without altering nuclear binding forces.

## 3. Crystal Lattices and Quantized Phonons

Atoms of mass $m_i$ sit near equilibrium positions $\mathbf{R}_i$ determined by the Born–Oppenheimer electronic ground-state energy $E_{\text{BO}}(\{\mathbf{R}_i\})$. Small displacements $\mathbf{u}_i = \mathbf{r}_i - \mathbf{R}_i$ experience restoring forces governed by the Hessian (interatomic force-constant tensor):

$$
\Phi_{i\alpha,j\beta} = \left.\frac{\partial^2 E_{\text{BO}}}{\partial u_{i\alpha}\partial u_{j\beta}}\right|_{\mathbf{u}=0}.
$$

Diagonalizing the mass-weighted dynamical matrix yields collective normal modes $(\mathbf{q},\nu)$ with frequencies $\omega_{\mathbf{q}\nu}$. Canonical quantization turns each normal mode into a quantum harmonic oscillator with energy $\hbar\omega_{\mathbf{q}\nu}(n_{\mathbf{q}\nu} + \frac{1}{2})$, whose quanta are **phonons**.

## 4. Quantum Coherence and Open Systems

A solid-state spin qubit (such as NV⁻ in diamond) is never truly isolated. Its phase coherence decays through:
- **Dephasing ($T_2^*, T_2$):** low-frequency magnetic noise (e.g., $^{13}\text{C}$ nuclear spin bath, paramagnetic nitrogen P1 centers), electric-field/strain fluctuations, and thermal drift of $D(T)$ ($-74.2\text{ kHz/K}$ near room temperature).
- **Spin–lattice relaxation ($T_1$):** exchange of spin energy with quantized lattice vibrations via direct (single-phonon), Orbach (resonant/local-mode two-phonon), and Raman (broadband two-phonon) processes.

## 5. Why Geometry-Dependent Coupling Is a Hypothesis—Not a Foregone Conclusion

A central scientific discipline in GENLC is distinguishing **established physics** from **unproven hypotheses**:

- **Established:** Atomic geometry sets the band structure, phonon dispersion, hyperfine tensors, and local vibrational density of states (LDOS).
- **Testable hypothesis (GHQM, refined):** Engineering crystal geometry, defect placement, or isotopic configuration reshapes the local spectral density $J(\omega)$ in a way that measurably improves spin coherence or sensing performance *beyond* matched-parameter conventional designs.
- **What our own null results show:** In abstract dimensionless lattice models (G03–G05C), matching effective bath variance $\sigma_{\text{bath}}$ and local density of states collapses most apparent differences between lattice topologies (`torus`, `honeycomb`, `kagome`, degree-regular random graphs; paired TOST equivalence within $\pm 5\%$). Therefore, **topology alone is not a magic knob**—physically derived interactions, defects, and spectral structure must be quantified from first principles.

## References

- Doherty et al., *Phys. Rep.* **528**, 1 (2013), [`10.1016/j.physrep.2013.02.001`](https://doi.org/10.1016/j.physrep.2013.02.001).
- Felton et al., *Phys. Rev. B* **79**, 075203 (2009), [`10.1103/PhysRevB.79.075203`](https://doi.org/10.1103/PhysRevB.79.075203).
- Jarmola et al., *Phys. Rev. Lett.* **108**, 197601 (2012), [`10.1103/PhysRevLett.108.197601`](https://doi.org/10.1103/PhysRevLett.108.197601).
- Acosta et al., *Phys. Rev. Lett.* **104**, 070801 (2010), [`10.1103/PhysRevLett.104.070801`](https://doi.org/10.1103/PhysRevLett.104.070801).
- Norambuena et al., *Phys. Rev. B* **97**, 094304 (2018), [`10.1103/PhysRevB.97.094304`](https://doi.org/10.1103/PhysRevB.97.094304).
