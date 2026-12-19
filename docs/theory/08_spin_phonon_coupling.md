# 08 — Spin–Phonon Coupling & Hyperfine Readiness

## 1. Microscopic Origin of Spin–Lattice Interactions

In a nonradioactive solid-state spin defect such as $\text{NV}^-$ ($S = 1$), the ground-state spin Hamiltonian parameters depend parametrically on the atomic coordinates $\mathbf{R} = \mathbf{R}_0 + \mathbf{u}$:

$$
H_{\text{spin}}(\mathbf{R}) = \mathbf{S}\cdot \mathbf{D}(\mathbf{R})\cdot \mathbf{S} + \sum_I \mathbf{S}\cdot \mathbf{A}_I(\mathbf{R})\cdot \mathbf{I}_I + \mu_B \mathbf{B}\cdot \mathbf{g}(\mathbf{R})\cdot \mathbf{S} + \sum_{I:\,I\ge 1} \mathbf{I}_I \cdot \mathbf{Q}_I(\mathbf{R}) \cdot \mathbf{I}_I
$$

Here:
- $\mathbf{D}(\mathbf{R})$ is the **zero-field splitting (ZFS) tensor**, dominated in diamond $\text{NV}^-$ by electron–electron magnetic spin–spin dipolar coupling;
- $\mathbf{A}_I(\mathbf{R})$ is the **hyperfine tensor** for nucleus $I$ (Fermi contact + dipolar terms);
- $\mathbf{Q}_I(\mathbf{R})$ is the **nuclear electric quadrupole tensor** (e.g., $^{14}\text{N}$, $I = 1$).

## 2. Normal-Mode Expansion & Spin–Phonon Coupling Constants

Expanding in mass-weighted phonon normal coordinates $Q_k = \sqrt{\frac{\hbar}{2\omega_k}}(b_k + b_k^\dagger)$, where $\mathbf{u}_{i\alpha} = \frac{1}{\sqrt{m_i}} \sum_k e_{i\alpha, k} Q_k$:

$$
H_{ep} = \sum_k \mathbf{S}\cdot \left(\frac{\partial \mathbf{D}}{\partial Q_k}\right)_0 \cdot \mathbf{S}\, Q_k + \frac{1}{2}\sum_{k,k'} \mathbf{S}\cdot \left(\frac{\partial^2 \mathbf{D}}{\partial Q_k \partial Q_{k'}}\right)_0 \cdot \mathbf{S}\, Q_k Q_{k'} + \cdots
$$

Similarly, nuclear–phonon coupling enters via $\partial \mathbf{A}_I / \partial Q_k$ and $\partial \mathbf{Q}_I / \partial Q_k$.

**Critical physical distinction:**
- Standard DFT (`pw.x`) + harmonic Phonopy yield $\{\omega_k, \mathbf{e}_k\}$, **NOT** $\partial \mathbf{D}/\partial Q_k$ or $\mathbf{A}_I$.
- First-order terms mediate direct one-phonon spin relaxation ($T_1$, negligible for microwave splittings $\hbar\omega_S \ll k_B T$ except at very low $T$).
- Second-order terms (and resonant quasilocal modes) drive two-phonon Raman ($T_1^{-1} \propto T^5$ / $T^7$) and Orbach-like ($T_1^{-1} \propto [\exp(\Delta/k_B T) - 1]^{-1}$) relaxation (`Norambuena2018`, `Jarmola2012`).

## 3. Strain Derivatives

For uniform macroscopic strain tensor $\boldsymbol{\varepsilon}$ (in $C_{3v}$ symmetry):

$$
\Delta D = d_\parallel (\varepsilon_{xx} + \varepsilon_{yy}) + d'_\parallel \varepsilon_{zz}, \qquad
\Delta E_{x,y} = d_\perp (\varepsilon_{yy} - \varepsilon_{xx}, -2\varepsilon_{xy})
$$

Computing these ab initio requires evaluating $\mathbf{D}(\boldsymbol{\varepsilon})$ across multiple strained supercells.

## 4. Ab Initio Hyperfine Tensors (GIPAW Requirement)

PAW-GIPAW computes both the isotropic Fermi-contact term and anisotropic magnetic dipolar term using reconstructed all-electron spin density near nuclear cores:

$$
A_{I,\text{iso}} = \frac{2\mu_0}{3} g_e \mu_B g_I \mu_N \Delta n_{\text{AE}}(\mathbf{R}_I), \qquad
A_{I,\alpha\beta}^{\text{dip}} = \frac{\mu_0}{4\pi} g_e \mu_B g_I \mu_N \int \Delta n_{\text{AE}}(\mathbf{r}) \frac{3r_\alpha r_\beta - r^2 \delta_{\alpha\beta}}{r^5}\,d^3r
$$

In GENLC's current local WSL2 environment:
- Both `C.pbe-n-kjpaw_psl.1.0.0.UPF` and `N.pbe-n-kjpaw_psl.1.0.0.UPF` contain `has_gipaw="true"`.
- However, **`gipaw.x` is absent** from `/opt/qe_env/bin/`, so ab initio hyperfine calculation is honestly marked `METHOD_UNAVAILABLE`.
- Electron spin–spin dipolar ZFS integrals are likewise not available in standard `pw.x` (`METHOD_UNAVAILABLE`; requires dedicated tools such as PyZFS or all-electron/PAW spin–spin implementations).

## 5. Embedded Partial-Hessian Approximation (G06C-R)

A full 63-atom NV⁻ spin-polarized Hessian requires 189 (single-sided) to 378 (central) SCF calculations (`RESOURCE_LIMIT` on 4-core WSL2). As an explicit, bounded approximation, GENLC evaluates an **embedded 4-atom clamped-host partial Hessian** on the defect core ($\text{N} + 3$ nearest-neighbor $\text{C}$ atoms, 12 DOFs):

$$
\Phi^{\text{core}}_{a\alpha, b\beta} = -\frac{F_{a\alpha}(u_{b\beta} = +\delta) - F_{a\alpha}(0)}{\delta}, \qquad
D^{\text{core}}_{a\alpha, b\beta} = \frac{\Phi^{\text{core,sym}}_{a\alpha, b\beta}}{\sqrt{m_a m_b}}
$$

comparing the defect core directly against the **identical 4-atom core embedded in pristine 64-atom diamond**. These clamped-host local modes quantify force-constant softening around the vacancy but are explicitly **not** converged periodic defect phonons.

## 6. Code & Literature Traceability

- Implementation: [`src/genlc/first_principles/nv_defect_analysis.py`](../../src/genlc/first_principles/nv_defect_analysis.py), [`src/genlc/g06cr.py`](../../src/genlc/g06cr.py), [`src/genlc/hyperfine_tensor.py`](../../src/genlc/hyperfine_tensor.py).
- References: `Gali2008`, `Felton2009`, `Jarmola2012`, `Doherty2013`, `Norambuena2018`.
- Status: Partial Hessian `PASS_PARTIAL_HESSIAN_APPROX`; GIPAW/ZFS/`dD/dQ` **`METHOD_UNAVAILABLE` / `RESOURCE_LIMIT`**.
