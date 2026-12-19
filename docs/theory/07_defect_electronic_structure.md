# 07 — Defect Electronic Structure

## 1. Point Defects in Periodic Supercells

To model an isolated point defect such as the negatively charged nitrogen–vacancy center ($\text{NV}^-$) in diamond within plane-wave periodic DFT, we embed a single defect inside an $N$-atom supercell (here $2 \times 2 \times 2$ conventional cubic diamond: **64 pristine carbon atoms** vs **63 atoms = $62\,\text{C} + 1\,\text{N} + V$**).

The neutral defect has $62 \times 4 + 5 = 253$ valence electrons; adding one electron yields $\text{NV}^-$ with **$N_e = 254$ valence electrons** (`tot_charge = -1.0`). In periodic boundary conditions, a uniform compensating jellium background maintains overall cell neutrality.

## 2. Spin-Polarized Kohn–Sham Ground State

Under spin-unrestricted DFT (`nspin = 2`), majority ($\sigma = \uparrow$) and minority ($\sigma = \downarrow$) orbitals satisfy coupled Kohn–Sham equations:

$$
\left[-\frac{\hbar^2}{2m_e}\nabla^2 + V_{\text{ext}}(\mathbf{r}) + V_H[n](\mathbf{r}) + V_{xc}^\sigma[n_\uparrow, n_\downarrow](\mathbf{r})\right]\psi_{i\mathbf{k}\sigma}(\mathbf{r}) = \epsilon_{i\mathbf{k}\sigma}\psi_{i\mathbf{k}\sigma}(\mathbf{r})
$$

For the $^3A_2$ ground state of $\text{NV}^-$ ($S = 1$), `tot_magnetization = 2.0` constrains $N_\uparrow - N_\downarrow = 2$ (128 spin-up, 126 spin-down electrons). Four $sp^3$ dangling bonds around the vacancy (three on nearest-neighbor C atoms, one on N) hybridize under $C_{3v}$ symmetry into two nondegenerate $a_1$ orbitals and a doubly degenerate $e$ doublet (`e_x, e_y`):

- The lower $a_1$ lies deep in the valence band or near VBM;
- The upper $a_1$ is doubly occupied ($a_1^2$) in the band gap;
- The $e$ doublet holds two parallel-spin electrons in the majority channel ($e_\uparrow^2$, $e_\downarrow^0$), producing the $S = 1$ spin triplet.

Competing electronic solutions (localized vs uniform initial magnetization, singlet $S = 0$ with `tot_magnetization = 0.0`) are compared explicitly to verify triplet ground-state ordering $E(S=0) - E(S=1) > 0$.

## 3. Structural Relaxation & $C_{3v}$ Symmetry

Removing a carbon atom creates outward forces on the three carbon and one nitrogen neighbors. BFGS ionic relaxation minimizes the Born–Oppenheimer energy $E_{\text{BO}}(\{\mathbf{R}_I\})$ until residual forces satisfy $|\mathbf{F}_I| < F_{\text{tol}}$ (`forc_conv_thr = 1.0e-3 Ry/Bohr ≈ 0.0257 eV/Å`), separating **electronic SCF convergence** from **structural convergence**.

Key geometric observables:
- Vacancy–N ($d_{VN}$) and vacancy–C ($d_{VC}$) outward breathing shifts;
- First-shell $\text{N–C}$ and $\text{C–C}$ separations and $\text{N–V–C}$ / $\text{C–V–C}$ angles;
- $C_{3v}$ symmetry preservation (spread among the three symmetry-equivalent $\text{V–C}$ bonds);
- Nitrogen back-bond strain relative to pristine $d_{\text{NN}} = \frac{\sqrt{3}}{4} a_0$.

## 4. Density of States, Löwdin Polarization & Spin Density

- **Spin-resolved DOS** (`dos.x`): $D_\sigma(\epsilon) = \sum_{n\mathbf{k}} w_{\mathbf{k}} \delta_\eta(\epsilon - \epsilon_{n\mathbf{k}\sigma})$ using Gaussian broadening $\eta$.
- **Projected DOS & Löwdin moments** (`projwfc.x`): projects $\psi_{i\mathbf{k}\sigma}$ onto atomic orbitals to estimate local spin polarization $m_I = q_{I\uparrow} - q_{I\downarrow}$. Physically, $\text{NV}^-$ spin density resides predominantly on the **three first-shell carbon dangling bonds** (~70–85%), with a smaller share on the nitrogen atom.
- **Real-space spin density** (`pp.x`, `plot_num = 6`): $\Delta n(\mathbf{r}) = n_\uparrow(\mathbf{r}) - n_\downarrow(\mathbf{r})$, verifying $\int \Delta n(\mathbf{r})\,d^3r = 2\,\mu_B$.

## 5. Approximations, Finite-Size Effects & Validity Limits

1. **Kohn–Sham eigenvalues ≠ optical transitions:** PBE underestimates the diamond band gap (`4.137 eV` vs `5.47 eV` experimental). Do not interpret PBE $a_1 \to e$ differences as the measured $\text{NV}^-$ ZPL (`1.945 eV`).
2. **Charged-supercell finite-size error:** Periodic jellium backgrounds introduce spurious electrostatic defect–image interactions. Formation energies and charge-transition levels require Freysoldt–Neugebauer–Van de Walle (FNV) corrections (`Freysoldt2009`), not yet implemented in GENLC.
3. **Higher-level methods:** Quantitative defect levels and excited $^3E$ properties require hybrid functionals (HSE06), constrained-DFT ($\Delta$SCF), or $GW$/BSE.

## 6. Code & Literature Traceability

- Implementation: [`src/genlc/first_principles/nv_defect.py`](../../src/genlc/first_principles/nv_defect.py), [`src/genlc/first_principles/nv_defect_analysis.py`](../../src/genlc/first_principles/nv_defect_analysis.py), [`src/genlc/g06cr.py`](../../src/genlc/g06cr.py).
- References: `Gali2008`, `Freysoldt2009`, `Doherty2013`, `DalCorso2014`, `Giannozzi2020`.
- Experiment: [`research/experiments/G06CR.md`](../../research/experiments/G06CR.md), `reports/g06cr_defect_results.json`.
