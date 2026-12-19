# 04 — Hybrid Quantum Hamiltonian and NV⁻ Reference Model

This chapter connects the general six-term GENLC hybrid Hamiltonian to both the implemented dimensionless toy models (G02–G05D-R) and the SI-unit diamond NV⁻ ground-state reference model (G06A/G06A-R).

![Hybrid Quantum Hamiltonian](../assets/svg/hybrid_hamiltonian.svg)

---

## 1. General Six-Term Hybrid Architecture

$$
H = H_e + H_n + H_p + H_{en} + H_{ep} + H_{np}.
$$

| Term | Physical Meaning | Implementation Status |
|---|---|---|
| $H_e$ | Electronic spin (ZFS, strain, Zeeman) | **Implemented** ($^3A_2$ $S=1$ in `nv_center.py`; qubit in `manybody.py`) |
| $H_n$ | Nuclear spin (Zeeman, quadrupole) | **Implemented** ($^{14}\text{N}$, $^{15}\text{N}$, $^{13}\text{C}$ in `hyperfine_tensor.py`) |
| $H_p$ | Quantized lattice phonons $\sum_{\mathbf{q},\nu}\hbar\omega_{\mathbf{q}\nu}(b_{\mathbf{q}\nu}^\dagger b_{\mathbf{q}\nu}+\frac{1}{2})$ | **Implemented** (effective modes in `sparse_solver.py`; bulk freqs in G06B) |
| $H_{en}$ | Hyperfine interaction $\mathbf{S}^T A \mathbf{I}$ | **Implemented** (full 3×3 rotated tensor in `hyperfine_tensor.py`) |
| $H_{ep}$ | Electron spin–phonon coupling | **Synthetic** in G03–G05D-R; **phenomenological** $T_1(T)$ in G06A; **ab initio NOT YET COMPUTED** (needs G06C+) |
| $H_{np}$ | Nuclear spin–phonon coupling | **Synthetic** in G03–G05D-R; **not yet computed ab initio** |

## 2. Diamond NV⁻ Ground-State Spin Hamiltonian ($^3A_2$)

**Implemented** in SI frequency units ($\text{Hz}$) in `src/genlc/nv_center.py` and `src/genlc/hyperfine_tensor.py`.

![NV-Center Structure](../assets/svg/diamond_nv_structure.svg)

For $S=1$ electron spin, nitrogen nuclear spin $\mathbf{I}_N$ ($I=1$ for $^{14}\text{N}$, $I=1/2$ for $^{15}\text{N}$), and $K$ carbon-13 nuclei ($I_k = 1/2$):

$$
\frac{H_{\text{NV}}}{h} = D(T)\left(S_z^2 - \frac{2}{3}\right) + E(S_x^2 - S_y^2) + \gamma_e \mathbf{B}\cdot\mathbf{S}
- \gamma_N \mathbf{B}\cdot\mathbf{I}_N + P_N\left(I_{Nz}^2 - \frac{I_N(I_N+1)}{3}\right) + \mathbf{S}^T A_N \mathbf{I}_N
+ \sum_{k=1}^K \left[-\gamma_C \mathbf{B}\cdot\mathbf{I}_k + \mathbf{S}^T A_k \mathbf{I}_k\right].
$$

Key calibrated input parameters (`configs/materials/diamond_nv_registry.yaml`):
- $D(297\text{ K}) = 2.870(1)\text{ GHz}$, $dD/dT = -74.2(7)\text{ kHz/K}$ (valid 280–330 K, Acosta 2010).
- $\gamma_e = 28.025\text{ GHz/T}$.
- $^{14}\text{N}$: $A_\parallel = -2.14(2)\text{ MHz}$, $A_\perp = -2.70(2)\text{ MHz}$, $P = -5.01(7)\text{ MHz}$, $\gamma_{14\text{N}} = 3.077\text{ MHz/T}$.
- $^{15}\text{N}$: $A_\parallel = +3.03(3)\text{ MHz}$, $A_\perp = +3.65(3)\text{ MHz}$, $P = 0$, $\gamma_{15\text{N}} = -4.316\text{ MHz/T}$.

## 3. Full 3×3 Bond-Frame Hyperfine Tensor Rotation

![Hyperfine Tensor Rotation](../assets/svg/hyperfine_tensor.svg)

A first-shell $^{13}\text{C}$ atom sits along a vacancy–carbon bond tilted at the tetrahedral angle $\theta_t = \arccos(-1/3) \approx 109.471^\circ$ from the NV $[111]$ axis, at azimuthal angles $\phi \in \{0^\circ, 120^\circ, 240^\circ\}$. Transforming from its principal-axis system (PAS) $A_{\text{PAS}} = \operatorname{diag}(120.5, 128.4, 197.8)\text{ MHz}$ into the NV frame gives:

$$
A_{\text{NV}} = R_z(\phi)\,R_y(\theta_t)\,R_z(\psi)\; A_{\text{PAS}}\; \left[R_z(\phi)\,R_y(\theta_t)\,R_z(\psi)\right]^T.
$$

- **Non-circular validation (G06A-R):** Along $\mathbf{B} \parallel [111]$, the secular projection $A_{\text{eff}} = \sqrt{A_{xz}^2 + A_{yz}^2 + A_{zz}^2} = 131.35 \pm 1.25\text{ MHz}$ matches Smeltzer et al. (2011) `129 ± 3 MHz` ($z = 0.78$).
- **Failure of axial proxy:** At $\theta = 90^\circ$ off-axis magnetic field, the full 3×3 tensor diverges from the legacy axial proxy by **`+93.9 MHz`**.
- **Numerical precision audit (G05D-R):** For $\|A_{\text{PAS}}\|_F \approx 2.66\times 10^8\text{ Hz}$, the IEEE-754 double rounding floor is $\epsilon_{\text{mach}}\|A_{\text{PAS}}\|_F \approx 5.91\times 10^{-8}\text{ Hz}$—explaining why relative tolerances (`rtol = 1e-14`) should replace unscaled `1e-10 Hz` absolute tolerances.

## 4. Spin–Phonon Interaction (Proposed Extension)

In a physical defect crystal, spin–phonon coupling arises from derivatives of spin-Hamiltonian parameters with respect to normal-mode coordinates $Q_\nu$:

$$
H_{ep} = \sum_\nu \left(\frac{\partial D}{\partial Q_\nu} S_z^2 + \frac{\partial E}{\partial Q_\nu}(S_x^2 - S_y^2) + \dots\right) (b_\nu + b_\nu^\dagger),
$$

with quadratic terms $\partial^2 D / (\partial Q_\nu \partial Q_{\nu'})$ driving Raman two-phonon relaxation. **Status:** Not yet calculated ab initio in GENLC (`gipaw.x` is absent from the local QE environment; see G06C).

## 5. What Is Not Yet Modeled

- Excited $^3E$ electronic manifold, spin–orbit coupling, and singlet ($^1A_1, ^1E$) intersystem crossing / optical readout photophysics.
- Ab initio hyperfine tensors (`gipaw.x` unavailable) and zero-field splitting tensor $D$ from spin-density wavefunctions.
- Distant ($>2\text{nd}$ shell) dipolar $^{13}\text{C}$ spin-bath dynamics.

## References

- Doherty et al., *Phys. Rep.* **528**, 1 (2013), [`10.1016/j.physrep.2013.02.001`](https://doi.org/10.1016/j.physrep.2013.02.001).
- Gali, Fyta, Kaxiras, *Phys. Rev. B* **77**, 155206 (2008), [`10.1103/PhysRevB.77.155206`](https://doi.org/10.1103/PhysRevB.77.155206).
- Felton et al., *Phys. Rev. B* **79**, 075203 (2009), [`10.1103/PhysRevB.79.075203`](https://doi.org/10.1103/PhysRevB.79.075203).
- Smeltzer et al., *New J. Phys.* **13**, 025021 (2011), [`10.1088/1367-2630/13/2/025021`](https://doi.org/10.1088/1367-2630/13/2/025021).
- Norambuena et al., *Phys. Rev. B* **97**, 094304 (2018), [`10.1103/PhysRevB.97.094304`](https://doi.org/10.1103/PhysRevB.97.094304).
