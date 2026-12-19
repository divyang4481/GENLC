# 09 — Spectral Density & Decoherence

## 1. The Bath Spectral Density Interface

For a central spin system coupled linearly to harmonic vibrational modes $\{( \omega_k, \mathbf{e}_k )\}$ with coupling amplitudes $g_k$, the environment enters weak-coupling open-system dynamics through the **spectral density**:

$$
J(\omega) = \sum_k |g_k|^2 \delta(\omega - \omega_k) \approx \sum_k |g_k|^2 \frac{1}{\sqrt{2\pi}\eta}\exp\!\left(-\frac{(\omega - \omega_k)^2}{2\eta^2}\right)
$$

Here $\omega_k = 2\pi c \tilde{\nu}_k$ (`rad/s`), eigenvectors are normalized $\sum_{i\alpha} |e_{i\alpha,k}|^2 = 1$, and $g_k$ carries explicit units of angular frequency (`rad/s`) or energy (`eV`, `Hz` with $h=1$). **Critical rule:** GENLC never fills missing ab initio $g_k$ with arbitrary constants while labeling $J(\omega)$ first-principles.

## 2. Mode Participation Ratios & Local Vibrational Density of States

Given mass-weighted eigenvectors $e_{i\alpha,k}$, the atomic weight on site $i$ in mode $k$ is $w_{i,k} = \sum_\alpha |e_{i\alpha,k}|^2$, yielding:

- **Local vibrational DOS (LDOS) on site $i$:**
  $$g_i(\omega) = \sum_k w_{i,k}\,\delta(\omega - \omega_k)$$
- **Participation ratio (PR):**
  $$\mathrm{PR}_k = \frac{1}{N \sum_{i=1}^N w_{i,k}^2} \in \left[\frac{1}{N}, 1\right]$$

Delocalized bulk acoustic/optical modes exhibit $\mathrm{PR}_k \sim \mathcal{O}(1)$, whereas localized defect modes (or quasilocal resonances near a vacancy) show suppressed $\mathrm{PR}_k \ll 1$ and enhanced weight on the defect shell.

## 3. From Spectral Density to Relaxation Rates ($T_1, T_2, T_2^*$)

In the weak-coupling Born–Markov / Bloch–Redfield limit:
- **Longitudinal relaxation ($T_1^{-1}$):** governed by transverse spectral noise $S_\perp(\omega_S) \propto J(\omega_S)[2 n_B(\omega_S, T) + 1]$ (plus two-phonon Raman/Orbach integrals for high-frequency optical/local modes).
- **Pure dephasing ($T_\phi^{-1}$):** governed by low-frequency longitudinal noise $S_\parallel(\omega \to 0)$ (in diamond $\text{NV}^-$, dominated at room temperature by $^{13}\text{C}$ and paramagnetic $\text{P1}$ spin baths, not harmonic phonons).
- **Hahn-echo / DD coherence ($T_2^{-1}$):** $T_2^{-1} = (2T_1)^{-1} + T_\phi^{\text{filt},-1}$, where dynamical decoupling applies a frequency filter function $F(\omega t)$ to suppress slow bath noise.

## 4. Numerical Closure Lessons for Open-System Dynamics (G05D-R2)

When simulating finite-mode spin–boson models directly in Fock space:
1. **Quadrature bias in time averages:** Computing $\langle p_e \rangle_T = \frac{1}{T}\int_0^T p_e(t)\,dt$ via naive arithmetic sample averaging $\frac{1}{N}\sum_{i=1}^N p_e(t_i)$ introduces an $\mathcal{O}(1/N)$ endpoint bias $\approx \frac{\frac{1}{2}(p_e(0) + p_e(T)) - \bar{p}_e}{N-1}$. Trapezoidal, Simpson, adaptive quadrature, or direct ODE accumulator integration $\dot{A}(t) = p_e(t)$ eliminates this artifact immediately.
2. **Joint $(M, N_{\text{ph}})$ truncation:** Hilbert dimension scales as $d = 4 \binom{M + N_{\text{ph}}}{N_{\text{ph}}}$. Both fixed-mode Fock convergence and fixed-cutoff mode convergence must pass simultaneously before declaring joint convergence.
3. **Mixed-state entanglement convexity:** Because Wootters concurrence is convex, averaging pure-state concurrences over MCWF trajectories systematically overestimates entanglement ($\mathbb{E}[C(|\psi\rangle)] \ge C(\mathbb{E}[|\psi\rangle\langle\psi|])$). Always reconstruct the ensemble reduced density matrix $\langle\rho_{en}(t)\rangle$ first.
4. **Error decomposition:** Always report deterministic ODE/RK4 integration error separately from stochastic MCWF sampling uncertainty ($\text{SEM} \propto N_{\text{traj}}^{-1/2}$, 95% CI).

## 5. Code & Literature Traceability

- Implementation: [`src/genlc/g05dr2.py`](../../src/genlc/g05dr2.py), [`src/genlc/matrix_free_solver.py`](../../src/genlc/matrix_free_solver.py), [`src/genlc/quantum_trajectories.py`](../../src/genlc/quantum_trajectories.py), [`src/genlc/thermodynamics.py`](../../src/genlc/thermodynamics.py).
- References: `Lindblad1976`, `Gorini1976`, `Dalibard1992`, `Wootters1998`, `Breuer2002`, `Norambuena2018`.
