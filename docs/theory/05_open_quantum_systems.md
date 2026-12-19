# 05 — Open Quantum Systems and Convergence Lessons

This chapter documents the open-system master-equation formalism, stochastic quantum trajectories, thermodynamic checks, and numerical convergence lessons accumulated from **G05B, G05C, G05D, and G05D-R**.

![Open Quantum System](../assets/svg/open_quantum_system.svg)

---

## 1. GKSL / Lindblad Master Equation

Under Born (weak coupling), Markov (short bath correlation time), and positivity-preserving approximations, the reduced density matrix $\rho(t)$ obeys the Gorini–Kossakowski–Sudarshan–Lindblad (GKSL) equation ($\hbar = 1$):

$$
\frac{d\rho}{dt} = -i[H, \rho] + \sum_k \left(L_k \rho L_k^\dagger - \frac{1}{2}\{L_k^\dagger L_k, \rho\}\right).
$$

Every GENLC open-system solver verifies:
- **Trace preservation:** $|\operatorname{Tr}(\rho) - 1| < 10^{-8}$ (typically $\sim 10^{-15}$).
- **Hermiticity:** $\|\rho - \rho^\dagger\|_F < 10^{-8}$.
- **Complete positivity proxy:** $\lambda_{\min}(\rho) \gtrsim -10^{-8}$ (numerical noise).

## 2. Local vs Secular (Global) Bath Descriptions

A central lesson of **G05B, G05C, and G05D** is that *local* Lindblad jump operators acting on bare phonon modes $b_m$ fail detailed balance at strong coupling ($G_e = 0.40$):

| Dissipator Model (G05D, $T=1.001$) | $\|\mathcal{L}(\rho_{\text{Gibbs}})\|_F$ | Drift $D(\rho(20), \rho_{\text{Gibbs}})$ | First-law residual |
|---|---|---|---|
| `local_uniform` | `6.07e-3` | `0.0800` | `2.15e-5` |
| `local_freq_be` | `5.58e-3` | `0.0600` | `2.07e-5` |
| `secular_eigenbasis` (Davies) | **`5.01e-16`** | **`2.12e-10`** | `2.81e-5` |

Only jump operators between exact system eigenstates satisfy the KMS/detailed-balance ratio $\gamma(-\omega)/\gamma(+\omega) = e^{-\hbar\omega/(k_B T)}$.

## 3. Quantum Trajectories (MCWF)

**Implemented** in `src/genlc/quantum_trajectories.py` (Dalibard, Castin, Mølmer 1992).

A pure state vector $|\psi(t)\rangle \in \mathbb{C}^d$ evolves under the non-Hermitian effective Hamiltonian:

$$
H_{\text{eff}} = H - \frac{i}{2}\sum_k L_k^\dagger L_k,
$$

interrupted by stochastic jumps $|\psi\rangle \to L_k|\psi\rangle / \|L_k|\psi\rangle\|$ with probability proportional to $\|L_k|\psi\rangle\|^2$ when $\|\psi(t)\|^2 < r \sim \mathcal{U}(0,1)$. Memory scales as $O(d + \text{nnz}(H_{\text{eff}}))$ instead of $O(d^2)$ for $\rho$, enabling larger Hilbert spaces at the cost of $O(N_{\text{traj}}^{-1/2})$ sampling error (`-0.479` log-log slope verified in G05D).

## 4. Decoherence Times: $T_1$, $T_2$, and $T_2^*$

- **$T_1$ (longitudinal relaxation):** population decay between $|m_s=0\rangle$ and $|m_s=\pm 1\rangle$ driven by resonant/two-phonon processes. Phenomenological Jarmola et al. (2012) fit:
  $$
  \frac{1}{T_1(T)} = A_1 + \frac{A_2}{e^{\Delta/(k_B T)} - 1} + A_3 T^5, \qquad \Delta = 73(4)\text{ meV}.
  $$
- **$T_2^*$ (free-induction dephasing):** includes static/quasistatic inhomogeneous broadening ($\gamma_{\text{inhom}}$), measured by Ramsey interferometry.
- **$T_2$ (spin-echo coherence):** refocuses quasistatic noise via a $\pi$ pulse; always satisfies $T_2^* \le T_2 \le 2T_1$.

## 5. Key Numerical Convergence Lessons (G05B → G05D-R)

1. **Block-Krylov closure (G05C):** On the closed separated `torus` ($d=1$), erratic long-time quench oscillations across $M\le 7$ were truncation artifacts stopping one mode short of exact symmetry closure $M^*=8$.
2. **Fixed-cutoff vs joint convergence (G05D-R correction):** G05D passed mode convergence at fixed $N_{\text{ph}}=3$ ($M=4\to 5$: $\Delta p_e = 0.00995 \le 0.01$), **but** at fixed $M=5$, $N_{\text{ph}}=2\to 3$ shifts $p_e$ from `0.25467` to `0.28412` ($\Delta = 0.02945 > 0.01$). Therefore G05D-R strictly separates fixed-cutoff, fixed-mode, and joint 2D convergence gates.
3. **GPU vs CPU reality (G05D):** RTX 4050 CUDA matched CPU to `2.84e-16` but was **slower** than CPU sparse BLAS for $d \le 80$ (`0.20×` at $d=80$) due to kernel-launch overhead.
4. **Non-Markovianity diagnostic (G05B):** Full $S+B$ BLP trace-distance backflow is `0.0` (unitary total evolution); apparent qubit revivals reflect coherent bath exchange, not external memory.

## References

- Lindblad, *Commun. Math. Phys.* **48**, 119 (1976), [`10.1007/BF01608499`](https://doi.org/10.1007/BF01608499).
- Gorini, Kossakowski, Sudarshan, *J. Math. Phys.* **17**, 821 (1976), [`10.1063/1.522979`](https://doi.org/10.1063/1.522979).
- Dalibard, Castin, Mølmer, *Phys. Rev. Lett.* **68**, 580 (1992), [`10.1103/PhysRevLett.68.580`](https://doi.org/10.1103/PhysRevLett.68.580).
- Breuer, Laine, Piilo, *Phys. Rev. Lett.* **103**, 210401 (2009), [`10.1103/PhysRevLett.103.210401`](https://doi.org/10.1103/PhysRevLett.103.210401).
- Jarmola et al., *Phys. Rev. Lett.* **108**, 197601 (2012), [`10.1103/PhysRevLett.108.197601`](https://doi.org/10.1103/PhysRevLett.108.197601).
