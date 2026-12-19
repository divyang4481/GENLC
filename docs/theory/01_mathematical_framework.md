# 01 — Mathematical Framework

This chapter formalizes the mathematical objects connecting abstract lattice graphs, physical crystal dynamical matrices, hybrid quantum Hamiltonians, reduced-order truncations, and open-system master equations. Each equation states its implementation status (**Implemented** vs **Proposed Extension**).

---

## 1. Material Geometry and Graph Laplacians

**Implemented** (`src/genlc/geometry.py`, `src/genlc/first_principles/material_graph.py`).

An abstract undirected graph $G = (V, E, W)$ with $|V| = N$ sites has adjacency matrix $A_{ij} = w_{ij} \ge 0$ ($A_{ii} = 0$), degree matrix $\mathcal{D}_{ii} = \sum_j A_{ij}$, and combinatorial graph Laplacian:

$$
L = \mathcal{D} - A \in \mathbb{R}^{N \times N}.
$$

| Symbol | Meaning | Units |
|---|---|---|
| $A_{ij} = w_{ij}$ | Coupling weight between sites $i, j$ | Dimensionless (G01–G05C) or $\text{eV/\AA}^2$ (`L_fc` in G06B) |
| $L$ | Symmetric positive semi-definite Laplacian | Same as $w_{ij}$ |
| $\lambda_k$ | $k$-th eigenvalue, $0 = \lambda_0 \le \lambda_1 \le \dots \le \lambda_{N-1}$ | Same as $w_{ij}$ |

**Validity limit:** $L$ carries **1 scalar degree of freedom per site** and isotropic scalar weights. Real crystals have **3 Cartesian degrees of freedom per atom** and $3\times 3$ anisotropic force-constant tensors $\Phi_{i\alpha,j\beta}$ (see [Chapter 03](03_phonons_and_lattice_geometry.md)).

## 2. Crystal Dynamical Matrices and Normal Modes

**Implemented** (`src/genlc/first_principles/phonopy_runner.py`, `src/genlc/first_principles/material_graph.py`).

Given atomic positions $\mathbf{R}_i$, masses $m_i$ (amu), and real-space force constants $\Phi_{i\alpha,j\beta} = \partial^2 E / (\partial u_{i\alpha}\partial u_{j\beta})$ ($\text{eV/\AA}^2$), the mass-weighted dynamical matrix at wave vector $\mathbf{q}$ is:

$$
D_{i\alpha,j\beta}(\mathbf{q}) = \frac{1}{\sqrt{m_i m_j}} \sum_{\mathbf{R}} \Phi_{i\alpha,j\beta}(\mathbf{0}, \mathbf{R}) e^{i \mathbf{q}\cdot \mathbf{R}}.
$$

Its Hermitian eigenvalue problem yields squared angular frequencies $\omega_{\mathbf{q}\nu}^2$ and polarization eigenvectors $\mathbf{e}_{\mathbf{q}\nu}$:

$$
D(\mathbf{q})\,\mathbf{e}_{\mathbf{q}\nu} = \omega_{\mathbf{q}\nu}^2\,\mathbf{e}_{\mathbf{q}\nu}.
$$

- **Conversion factor:** with $\Phi$ in $\text{eV/\AA}^2$ and $m$ in amu, $\nu_{\text{THz}} = \operatorname{sgn}(\lambda)\sqrt{|\lambda|}\times 15.633302$ (and $1\text{ THz} = 33.356410\text{ cm}^{-1}$).
- **Assumptions:** harmonic Born–Oppenheimer potential energy surface, zero temperature (no anharmonic broadening or zero-point renormalization).

## 3. Tensor-Product Hilbert Spaces

**Implemented** (`src/genlc/manybody.py`, `src/genlc/sparse_solver.py`, `src/genlc/hyperfine_tensor.py`).

A composite quantum system combines electronic, nuclear-spin, and truncated vibrational spaces:

$$
\mathcal{H} = \mathcal{H}_e \otimes \mathcal{H}_n \otimes \mathcal{H}_p, \qquad
\dim(\mathcal{H}) = d_e \cdot d_n \cdot d_p.
$$

- **Dimensionless spin–boson models (G04–G05D-R):** $d_e = 2$, $d_n = 2$, and $M$ phonon modes truncated to total excitation count $\sum_{m=1}^M n_m \le N_{\text{ph,max}}$ give:
  $$
  d_p = \binom{M + N_{\text{ph,max}}}{N_{\text{ph,max}}}, \qquad
  d_{\mathcal{H}} = 4 \binom{M + N_{\text{ph,max}}}{N_{\text{ph,max}}}, \qquad
  d_{\mathcal{L}} = d_{\mathcal{H}}^2.
  $$
- **Diamond NV⁻ spin reference (G06A/G06A-R):** $S=1$ ($d_e=3$), $^{14}\text{N}$ ($d_n=3$) or $^{15}\text{N}$ ($d_n=2$), plus $K$ $^{13}\text{C}$ spins ($2^K$), giving $d_{\mathcal{H}} \in \{6, 9, 12, 18, 36\}$.

## 4. Composite Hamiltonians and Coupling Operators

**Implemented** (reduced forms in `hybrid.py`, `coupling.py`, `manybody.py`, `nv_center.py`, `hyperfine_tensor.py`); **Proposed Extension** (full ab initio coupled $H_{ep}, H_{np}$ in G06C).

$$
H = H_e + H_n + H_p + H_{en} + H_{ep} + H_{np}.
$$

In the G04–G05D-R two-qubit + $M$-mode model ($\hbar = 1$):

$$
H = \frac{\omega_e}{2}\sigma_z^{(e)} + \frac{\omega_n}{2}\sigma_z^{(n)} + g_{en}(\sigma_+^{(e)}\sigma_-^{(n)} + \sigma_-^{(e)}\sigma_+^{(n)}) + \sum_{k=1}^{M}\omega_k b_k^\dagger b_k + \sum_{k=1}^{M}\left(g_{ek}\sigma_x^{(e)} + g_{nk}\sigma_x^{(n)}\right)(b_k + b_k^\dagger).
$$

## 5. Density Matrices, Partial Traces, and Entanglement Measures

**Implemented** (`src/genlc/manybody.py`, `src/genlc/open_systems.py`, `src/genlc/quantum_trajectories.py`).

A physical density operator $\rho \in \mathcal{B}(\mathcal{H})$ satisfies $\rho = \rho^\dagger$, $\rho \succeq 0$, and $\operatorname{Tr}(\rho) = 1$. The reduced two-qubit spin state is obtained by tracing out phonons:

$$
\rho_{en} = \operatorname{Tr}_p(\rho) = \sum_{\mathbf{n}} \langle \mathbf{n} | \rho | \mathbf{n} \rangle \in \mathbb{C}^{4\times 4}.
$$

Following **Wootters (1998)**, two-qubit entanglement is quantified by concurrence:

$$
C(\rho_{en}) = \max\left(0,\; \sqrt{\lambda_1} - \sqrt{\lambda_2} - \sqrt{\lambda_3} - \sqrt{\lambda_4}\right),
$$

where $\lambda_1 \ge \lambda_2 \ge \lambda_3 \ge \lambda_4$ are the eigenvalues of $R = \rho_{en} (\sigma_y \otimes \sigma_y)\rho_{en}^*(\sigma_y \otimes \sigma_y)$.

> **Critical estimator warning (enforced in G05D / G05D-R):** Concurrence is convex ($C(\sum_i p_i \rho_i) \le \sum_i p_i C(\rho_i)$). In quantum trajectory (MCWF) simulations, one must **never** average pure-state trajectory concurrences; always average the reduced density matrices $\bar{\rho}_{en}(t) = \frac{1}{N_{\text{traj}}}\sum_r \operatorname{Tr}_p|\psi_r(t)\rangle\langle\psi_r(t)|$ first, then evaluate $C(\bar{\rho}_{en}(t))$.

Subsystem–bath correlation is measured by the von Neumann entropy $S(\rho_{en}) = -\operatorname{Tr}(\rho_{en}\ln \rho_{en})$ (in nats).

## 6. Spectral Density and Correlation Functions

**Implemented** (discrete phonon LDOS in `coupling.py`, `g05b.py`, `g05c.py`, `material_graph.py`); **Proposed Extension** (defect spin–phonon $J(\omega)$ from G06C).

$$
J_e(\omega) = \sum_k |g_{ek}|^2 \delta(\omega - \omega_k), \qquad
C_e(t) = \sum_k |g_{ek}|^2 e^{-i\omega_k t} \quad (T = 0).
$$

Total bath coupling variance is $\sigma_{\text{bath}}^2 = \int J_e(\omega)\,d\omega = \sum_k |g_{ek}|^2 = \|\mathbf{g}_e\|_2^2$. In G05B–G05C, $\sigma_{\text{bath}}$ and local density of states explain $>91\%$ of `tau_e` and `bell_c_mean` variance across geometries.

## 7. Reduced-Order Modeling: Krylov Chain and Fock Truncation

**Implemented** (`src/genlc/sparse_solver.py`).

Given symmetric frequency matrix $\Omega$ and coupling vector(s) $\mathbf{g}_e$ (and $\mathbf{g}_n$), Lanczos / block-Krylov orthogonalization constructs an orthonormal subspace $Q_M \in \mathbb{R}^{N\times M}$ starting from $\operatorname{span}(\mathbf{g}_e, \mathbf{g}_n)$:

$$
\Omega_{\text{red}} = Q_M^T \Omega Q_M, \qquad \mathbf{g}_{e,\text{red}} = Q_M^T \mathbf{g}_e, \qquad \mathbf{g}_{n,\text{red}} = Q_M^T \mathbf{g}_n.
$$

- **Exact symmetry closure (G05C):** On the 16-site `torus` at $d=1$, block-Krylov terminates exactly at $M^*=8$ (8 decoupled dark modes, residuals $\sim 10^{-16}$).
- **Fock truncation caveat (G05D-R):** Fixed-cutoff convergence in $M$ does **not** imply joint convergence in $(M, N_{\text{ph,max}})$; both axes must be converged simultaneously!

## 8. Open-System Master Equations (GKSL)

**Implemented** (`src/genlc/open_systems.py`, `src/genlc/matrix_free_solver.py`, `src/genlc/thermodynamics.py`).

Under Born, Markov, and (optionally) secular approximations ($\hbar = 1$):

$$
\frac{d\rho}{dt} = \mathcal{L}(\rho) = -i[H, \rho] + \sum_k \left(L_k \rho L_k^\dagger - \frac{1}{2}\{L_k^\dagger L_k, \rho\}\right).
$$

- **Matrix-free scaling:** Evaluating $\mathcal{L}(\rho)$ via sparse CSR $H_{\text{eff}} = H - \frac{i}{2}\sum_k L_k^\dagger L_k$ reduces operator memory from $O(d^4)$ / $\text{nnz}(\mathcal{L})$ to $O(\text{nnz}(H) + \sum_k \text{nnz}(L_k))$ (`9.59×` reduction already at $d=24$).
- **Detailed balance:** Only the secular eigenbasis GKSL dissipator guarantees $\mathcal{L}(\rho_{\text{Gibbs}}) = 0$ (`5.01e-16` in G05D).

## References

- Wootters, *Phys. Rev. Lett.* **80**, 2245 (1998), [`10.1103/PhysRevLett.80.2245`](https://doi.org/10.1103/PhysRevLett.80.2245).
- Lindblad, *Commun. Math. Phys.* **48**, 119 (1976), [`10.1007/BF01608499`](https://doi.org/10.1007/BF01608499).
- Gorini, Kossakowski, Sudarshan, *J. Math. Phys.* **17**, 821 (1976), [`10.1063/1.522979`](https://doi.org/10.1063/1.522979).
- Breuer & Petruccione, *The Theory of Open Quantum Systems*, Oxford Univ. Press (2002), [`10.1093/acprof:oso/9780199213900.001.0001`](https://doi.org/10.1093/acprof:oso/9780199213900.001.0001).
