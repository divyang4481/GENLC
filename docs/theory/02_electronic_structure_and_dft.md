# 02 — Electronic Structure and Density Functional Theory

This chapter documents the first-principles electronic structure methodology implemented in `src/genlc/first_principles/` and executed live with **Quantum ESPRESSO v7.6** in G06B, G06B-R, and G06C.

---

## 1. Born–Oppenheimer Approximation

Because nuclei are $10^3\text{–}10^5$ times heavier than electrons ($m_C / m_e \approx 2.19\times 10^4$), the total molecular/crystal wavefunction separates into nuclear and electronic parts at fixed nuclear coordinates $\{\mathbf{R}_I\}$:

$$
H_{\text{el}}(\{\mathbf{R}_I\}) \Psi(\{\mathbf{r}_i\}; \{\mathbf{R}_I\}) = E_{\text{BO}}(\{\mathbf{R}_I\}) \Psi(\{\mathbf{r}_i\}; \{\mathbf{R}_I\}).
$$

**Validity:** Holds well for wide-gap semiconductors like diamond ($E_g = 5.47\text{ eV} \gg \hbar\omega_{\text{opt}} = 0.165\text{ eV}$). Breaks down near conical intersections or dynamic Jahn–Teller regimes (relevant to the NV⁻ excited $^3E$ state, which is outside G06B).

## 2. Kohn–Sham Density Functional Theory

By the Hohenberg–Kohn theorems (1964), the ground-state energy is a unique functional of the electron density $n(\mathbf{r})$. Kohn and Sham (1965) map the interacting problem to fictitious non-interacting orbitals $\psi_i(\mathbf{r})$ satisfying:

$$
\left[ -\frac{\hbar^2}{2m_e}\nabla^2 + V_{\text{ext}}(\mathbf{r}) + V_H[n](\mathbf{r}) + V_{xc}[n](\mathbf{r}) \right] \psi_i(\mathbf{r}) = \epsilon_i \psi_i(\mathbf{r}),
$$

with $n(\mathbf{r}) = \sum_{i\text{ occ}} |\psi_i(\mathbf{r})|^2$ and Hartree potential $V_H[n](\mathbf{r}) = \frac{e^2}{4\pi\varepsilon_0}\int \frac{n(\mathbf{r}')}{|\mathbf{r}-\mathbf{r}'|}\,d^3r'$.

- **Exchange–correlation approximation:** GENLC uses the **PBE** generalized gradient approximation (Perdew, Burke, Ernzerhof, 1996), which depends on $n(\mathbf{r})$ and $|\nabla n(\mathbf{r})|$.
- **Code link:** `src/genlc/first_principles/qe_runner.py` (`write_qe_scf_input`, `run_pw_x`, `parse_qe_output`).

## 3. PAW Pseudopotentials and Plane-Wave Basis

Core electrons ($1s^2$ in carbon) are chemically inert and sharply oscillatory. GENLC uses the **Projector Augmented-Wave (PAW)** formalism (Blöchl, 1994) via the open-license **PSlibrary 1.0.0** file `C.pbe-n-kjpaw_psl.1.0.0.UPF` (`858,332 B`, `sha256: 8a25fbf6...`, Dal Corso 2014).

Bloch states are expanded in plane waves up to kinetic-energy cutoff `ecutwfc`:

$$
\psi_{n\mathbf{k}}(\mathbf{r}) = \frac{1}{\sqrt{\Omega}} \sum_{|\mathbf{k}+\mathbf{G}|^2 \le \frac{2m_e}{\hbar^2} E_{\text{cut}}} c_{n\mathbf{k}}(\mathbf{G})\,e^{i(\mathbf{k}+\mathbf{G})\cdot\mathbf{r}}.
$$

For PAW/ultrasoft pseudopotentials, the augmentation charge density requires a separate, larger density cutoff `ecutrho` (typically $6\text{–}12\times$ `ecutwfc`, audited explicitly in G06B-R).

## 4. Brillouin-Zone Sampling

Integrals over the first Brillouin zone are replaced by discrete **Monkhorst–Pack** meshes ($\mathbf{k}$-grids, Monkhorst & Pack 1976):

$$
\frac{1}{\Omega_{\text{BZ}}} \int_{\text{BZ}} f(\mathbf{k})\,d^3k \approx \sum_{\mathbf{k}} w_{\mathbf{k}} f(\mathbf{k}).
$$

- **Code link:** `src/genlc/first_principles/convergence.py` (`summarize_energy_convergence`) and `src/genlc/g06br.py` (joint `(ecutwfc, k_mesh)` sweep).
- **Important lesson from G06B → G06B-R:** In G06B, `ecutwfc = 60→70 Ry` (`2.69 meV/atom`) and `k = 6→8` (`4.26 meV/atom`) had **not** converged to `1.0 meV/atom`. G06B-R explicitly extends both sweeps and tests joint convergence over multiple refinement levels before running production EOS, bands, and DOS.

## 5. Birch–Murnaghan Equation of State

To obtain the equilibrium lattice parameter $a_0$ and bulk modulus $B_0$, total energies $E(V)$ are fit to the 3rd-order Birch–Murnaghan equation of state (Birch, 1947):

$$
E(V) = E_0 + \frac{9 V_0 B_0}{16} \left\{ \left[\left(\frac{V_0}{V}\right)^{2/3} - 1\right]^3 B_0' + \left[\left(\frac{V_0}{V}\right)^{2/3} - 1\right]^2 \left[6 - 4\left(\frac{V_0}{V}\right)^{2/3}\right] \right\}.
$$

For primitive FCC diamond ($2$ atoms/cell), $V_0 = a_0^3 / 4$ and $1\text{ eV/\AA}^3 = 160.2176634\text{ GPa}$.

- **Code link:** `src/genlc/first_principles/crystal.py` (`birch_murnaghan_fit`) and `src/genlc/g06br.py` (`birch_murnaghan_fit_with_uncertainty`).

## 6. Electronic Bands, DOS, and the PBE Band-Gap Limitation

Band eigenvalues $\epsilon_{n\mathbf{k}}$ are computed along $\Gamma \to X \to W \to K \to \Gamma \to L$ (`calculation='bands'`), while the electronic density of states $g(E) = \sum_{n\mathbf{k}} w_{\mathbf{k}} \delta(E - \epsilon_{n\mathbf{k}})$ uses a dense `nscf` mesh followed by QE `dos.x` (G06B-R).

> **Critical physics caveat:** The PBE Kohn–Sham indirect gap of diamond (`4.135 eV` in G06B) systematically underestimates the experimental quasiparticle band gap (`5.47 eV`, Clark et al. 1959) by ~24% due to the missing derivative discontinuity of semi-local exchange–correlation functionals. **Never equate a PBE Kohn–Sham gap to a quasiparticle gap** (GW or hybrid HSE06 is required for accurate defect charge-transition levels).

## References

- Hohenberg & Kohn, *Phys. Rev.* **136**, B864 (1964), [`10.1103/PhysRev.136.B864`](https://doi.org/10.1103/PhysRev.136.B864).
- Kohn & Sham, *Phys. Rev.* **140**, A1133 (1965), [`10.1103/PhysRev.140.A1133`](https://doi.org/10.1103/PhysRev.140.A1133).
- Perdew, Burke, Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996), [`10.1103/PhysRevLett.77.3865`](https://doi.org/10.1103/PhysRevLett.77.3865).
- Blöchl, *Phys. Rev. B* **50**, 17953 (1994), [`10.1103/PhysRevB.50.17953`](https://doi.org/10.1103/PhysRevB.50.17953).
- Monkhorst & Pack, *Phys. Rev. B* **13**, 5188 (1976), [`10.1103/PhysRevB.13.5188`](https://doi.org/10.1103/PhysRevB.13.5188).
- Birch, *Phys. Rev.* **71**, 809 (1947), [`10.1103/PhysRev.71.809`](https://doi.org/10.1103/PhysRev.71.809).
- Dal Corso, *Comput. Mater. Sci.* **95**, 337 (2014), [`10.1016/j.commatsci.2014.07.043`](https://doi.org/10.1016/j.commatsci.2014.07.043).
- Giannozzi et al., *J. Phys.: Condens. Matter* **21**, 395502 (2009), [`10.1088/0953-8984/21/39/395502`](https://doi.org/10.1088/0953-8984/21/39/395502); *J. Chem. Phys.* **152**, 154105 (2020), [`10.1063/5.0005082`](https://doi.org/10.1063/5.0005082).
- Occelli, Loubeyre, LeToullec, *Nat. Mater.* **2**, 151 (2003), [`10.1038/nmat831`](https://doi.org/10.1038/nmat831).
- Clark, Dean, Mitchell, *Proc. R. Soc. A* **253**, 390 (1959), [`10.1098/rspa.1959.0202`](https://doi.org/10.1098/rspa.1959.0202).
