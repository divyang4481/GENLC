# 14. $C_{3v}$ Symmetry, Spin–Phonon Tensors, and Mode Mixing

## 1. Mass-Weighted Phonon Coordinates

For a defect supercell with atomic equilibrium positions $\mathbf{R}_i^{(0)}$, atomic masses $m_i$, and second-order force-constant matrix $\Phi_{i\alpha, j\beta} = \partial^2 E / (\partial u_{i\alpha}\,\partial u_{j\beta})$, the mass-weighted dynamical matrix at $\Gamma$ is

$$D_{i\alpha, j\beta} = \frac{\Phi_{i\alpha, j\beta}}{\sqrt{m_i m_j}}, \qquad D \mathbf{e}_k = \omega_k^2 \mathbf{e}_k, \qquad \mathbf{e}_k^\top \mathbf{e}_{k'} = \delta_{kk'}.$$

Physical displacements along mass-weighted normal coordinate $Q_k$ (units: $\text{\AA}\sqrt{\text{amu}}$) are

$$u_{i\alpha}(Q_k) = \frac{Q_k}{\sqrt{m_i}}\, e_{i\alpha, k}.$$

The zero-point fluctuation amplitude of mode $k$ is $Q_{k,\text{zpf}} = \sqrt{\hbar / (2\omega_k)}$, giving single-phonon coupling strength $g_k = |\partial \mathbf{D} / \partial Q_k|\, Q_{k,\text{zpf}}$.

## 2. Exact $C_{3v}$ Irreducible Representation Projectors

The relaxed diamond $\text{NV}^-$ ground state belongs to point group $C_{3v}$ ($3m$, 6 operations: $\{E, 2C_3, 3\sigma_v\}$ about $[111]$). Each symmetry operation $g \in C_{3v}$ acts on the $3N$-dimensional displacement space as an orthogonal matrix $M(g)$ combining the $3\times 3$ Cartesian rotation $R(g)$ with the PBC atom permutation $\pi_g$:

$$M(g)_{3\pi_g(a)+\alpha,\; 3a+\beta} = R(g)_{\alpha\beta}.$$

The orthogonal irrep projectors are

$$P_\Gamma = \frac{d_\Gamma}{|G|} \sum_{g \in G} \chi_\Gamma^*(g)\, M(g), \qquad \Gamma \in \{A_1, A_2, E\},$$

satisfying completeness ($P_{A_1} + P_{A_2} + P_E = I$), idempotency ($P_\Gamma^2 = P_\Gamma$), and mutual orthogonality. For the 4-atom defect core ($\text{N} + 3\times\text{C}$, 12 DOFs), the exact representation decomposes as

$$\Gamma_{12} = 3 A_1 \oplus 1 A_2 \oplus 4 E.$$

## 3. Root Cause of G06E `m0` Symmetry Breaking

Projecting G06C-R's unsymmetrized 4-atom finite-difference Hessian onto $C_{3v}$ revealed that `m0` ($654.31\text{ cm}^{-1}$, $98\%$ N) carried a tiny numerical hybridization $w_E = 0.00113$ with `m2` ($663.30\text{ cm}^{-1}$, $\Delta\omega = 8.99\text{ cm}^{-1}$). Because the $E$-symmetry transverse coupling ($|\partial E/\partial Q| \approx 578\text{ MHz}/(\text{\AA}\sqrt{\text{amu}})$) is $\sim 7.2\times$ larger than `m0`'s axial coupling ($|\partial D/\partial Q| \approx 80\text{ MHz}/(\text{\AA}\sqrt{\text{amu}})$), the amplitude $\sqrt{0.00113} \approx 0.0336$ leaks

$$\sqrt{0.00113}\times 578 \approx 19.45\text{ MHz}/(\text{\AA}\sqrt{\text{amu}})$$

into `m0`, accounting for **$90.8\%$** of the measured $21.42\text{ MHz}/(\text{\AA}\sqrt{\text{amu}})$ ($|dE/dD| = 0.268$) in G06E. Symmetrizing the force-constant matrix strictly via $D_{\text{sym}} = \frac{1}{6}\sum_g M(g) D M(g)^\top$ eliminates $w_E$ to machine precision ($\sim 10^{-17}$).

## 4. Defect-Fixed Frame and First-/Second-Order Selection Rules

To prevent artificial discontinuities from eigenvalue/principal-axis swapping, every $3\times 3$ derivative tensor $\partial \mathbf{D}/\partial Q_k$ is rotated into the fixed orthonormal NV frame $\mathbf{e}_1 = \frac{1}{\sqrt{2}}[1,-1,0]$, $\mathbf{e}_2 = \frac{1}{\sqrt{6}}[1,1,-2]$, $\mathbf{e}_3 = \frac{1}{\sqrt{3}}[1,1,1]$, and audited via $\mathrm{SO}(3)$ invariants ($\mathrm{Tr}\,\mathbf{T}$, $\|\mathbf{T}_{\text{dev}}\|_F$, $J_2 = \frac{1}{2}\mathrm{Tr}(\mathbf{T}_{\text{dev}}^2)$).

Up to second order in normal coordinates, SymPy verifies all $C_{3v}$-invariant spin–phonon couplings for $S=1$:

- **Linear $A_1$**: $g_{A_1} Q_{A_1}(S_z^2 - \frac{2}{3})$ — modulates axial $D$ (pure dephasing / thermal shift), no spin flip.
- **Linear $E$**: $g_E [Q_{E_x}(-(S_x S_y + S_y S_x)) + Q_{E_y}(S_y^2 - S_x^2)]$ — drives transverse $\Delta m_s = \pm 1, \pm 2$ transitions.
- **Linear $A_2$**: symmetry-forbidden in symmetric rank-2 ZFS tensors.
- **Quadratic $A_1\times A_1$ and $E\times E \to A_1$**: $g_{AA} Q_{A_1a} Q_{A_1b}(S_z^2 - \frac{2}{3})$ and $g_{EE}^{(A_1)}(Q_{E_x}^2 + Q_{E_y}^2)(S_z^2 - \frac{2}{3})$.
- **Quadratic $E\times E \to E$ and cross-mode $A_1\times E \to E$**: drive two-phonon Raman/Orbach spin relaxation.
