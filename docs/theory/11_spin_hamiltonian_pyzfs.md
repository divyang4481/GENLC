# 11 — First-Principles Spin Hamiltonian & PyZFS (G06D)

## 1. Electron Spin–Spin Dipolar Zero-Field Splitting Tensor

For a solid-state triplet spin defect ($S = 1$, such as diamond $\text{NV}^-$ in $^3A_2$), the dominant contribution to the ground-state zero-field splitting (ZFS) tensor $\mathbf{D}$ is the magnetic dipolar interaction between electron spins:

$$
H_{\text{ZFS}} = \mathbf{S}\cdot \mathbf{D}\cdot \mathbf{S} = D\!\left(S_z^2 - \frac{1}{3}S(S+1)\right) + E\!\left(S_x^2 - S_y^2\right)
$$

In a single Slater determinant of spin-polarized Kohn–Sham orbitals $\{\psi_{i\sigma}(\mathbf{r})\}$, the exact two-electron dipolar matrix element evaluated in reciprocal space (PyZFS; `Ma2020_PyZFS`) is:

$$
D_{ab} = \frac{\mu_0}{4\pi} \frac{(g_e \mu_B)^2}{2 S (2S - 1)} \sum_{i<j} \chi_{ij} \iint \frac{\left|\Psi_{ij}(\mathbf{r}_1, \mathbf{r}_2)\right|^2}{r_{12}^3}\left(\delta_{ab} - 3\hat r_{12,a}\hat r_{12,b}\right) d^3r_1 d^3r_2
$$

where $\chi_{ij} = +1$ for parallel spins and $\chi_{ij} = -1$ for antiparallel spins.

### Exact Algebraic Spin-Sum Identity Used in GENLC
For closed-shell pairs ($N_\uparrow = N_\downarrow$), the opposite-spin flip-flop exchange cancels the same-spin exchange identically:

$$
\mathbf{D}(\mathbf{G}) \propto \left|\rho_\uparrow(\mathbf{G}) - \rho_\downarrow(\mathbf{G})\right|^2 - \sum_{i,j\in\uparrow} |\rho_{ij}(\mathbf{G})|^2 - \sum_{i,j\in\downarrow} |\rho_{ij}(\mathbf{G})|^2 + 2\sum_{i\in\uparrow, j\in\downarrow} |\rho_{ij}(\mathbf{G})|^2
$$

In `src/genlc/first_principles/pyzfs_runner.py`, this identity is cross-checked directly against PyZFS's native `compute_rhog` (`diff = 0.0`) and 2-orbital frontier evaluation (`err = 1.02e-12 MHz`), while executing all 32,000+ orbital-pair FFTs on the RTX 4050 GPU in ~20–30 s.

## 2. Critical Methodological Limitations

1. **Pseudo-wavefunctions & missing PAW reconstruction:** PyZFS evaluates normalized pseudo-wavefunctions only (`paw.txt` core augmentation is ignored).
2. **Missing GIPAW:** Full all-electron Fermi-contact + dipolar hyperfine tensors $\mathbf{A}_I$ and electronic $\mathbf{g}$-tensor require `gipaw.x` (`METHOD_UNAVAILABLE` locally).
3. **Constrained zero-magnetization state:** A collinear `tot_magnetization = 0` DFT state is a single determinant, **not** a proven pure many-body quantum singlet.
4. **Charged-defect finite-size effects:** For `q = -1` in a periodic cubic cell (`L = 7.146 Å`, `ε_r = 5.7`), the Makov–Payne monopole term (`Makov1995`) is `0.502 eV` (FNV correction pending).

## 3. Verified G06D Benchmark (Independent, Not Calibrated)
- Unrelaxed 63-atom NV⁻ (`45 Ry`): `D = 3575.68 MHz`, `E = -0.033 MHz`, angle vs `[111]` = `0.0001°`.
- Relaxed 63-atom NV⁻ (`45 Ry`): `D = 2750.64 MHz`, `E = -0.064 MHz`, angle vs `[111]` = `0.0000°`.
- Relaxed 63-atom NV⁻ (`60 Ry`): **`D = 2748.43 MHz`**, `E = -0.177 MHz`, angle vs `[111]` = `0.0005°` (**`-4.24%`** vs independent experimental `2870.0 ± 1.0 MHz`, `Doherty2013`; `45→60 Ry` shift = `2.22 MHz`).
