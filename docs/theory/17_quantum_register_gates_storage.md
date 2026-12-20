# 17. Register, gates, storage and controlled bath comparisons (AUDIT05–G10A)

All quantities in Hz (h = 1) unless stated; B in tesla. Results quoted here are SYNTHETIC unless marked EXTERNAL.

## 17.1 NV frame for bath simulations
PyCCE takes the electron quantization axis from the `alpha`/`beta` spinors, which here are $S_z$ eigenstates along the
simulation z axis. The lattice is therefore rotated so that $z \parallel [111]$ ($R_{\rm NV}$, `quantum_register.R_NV_FROM_CRYST`)
and $\mathbf B = B\hat z$. Applying $\mathbf B \parallel [111]$ in the cubic frame instead puts the field
$\arccos(1/\sqrt3) = 54.74^\circ$ off the quantization axis (AUDIT05 C12).

## 17.2 Exact-count paired design (T-G08D)
For each seed $k$ a uniform bath of exactly $n = \mathrm{round}(c\,N_{\rm sites})$ ¹³C is drawn; the geometry arm moves the
spins with $r < R$ to random free sites with $r \ge R$, keeping $n$ fixed. With $d_k = \ln T_2^{\rm geo} - \ln T_2^{\rm uni}$, the
effect is $\exp(\bar d)$; paired t, Wilcoxon, Holm across confirmatory hypotheses, bootstrap CI and TOST at $\pm\ln 1.10$.
Hahn-echo envelopes are sampled at multiples of $2T_L$, $T_L = 1/(\gamma_{\rm C} B)$, to avoid ESEEM aliasing.

## 17.3 Coherence composition (T-G06FR2)
Bath decay $\exp[-(t/T_{2b})^n]$ and longitudinal decay $\exp[-t/2T_1]$ combine exactly by solving
$(t/T_{2b})^n + t/(2T_1) = 1$; rate addition $1/T_2 = 1/T_{2b} + 1/2T_1$ is exact only for $n = 1$.

## 17.4 Register Hamiltonian and dressed manifolds (T-Q01)
$H = D S_z^2 + \gamma_e B S_z + \mathbf S\cdot\mathbf A_{\rm N}\cdot\mathbf I_{\rm N} + P I_{{\rm N},z}^2 - \gamma_{\rm N} B I_{{\rm N},z}
+ \mathbf S\cdot\mathbf A_{\rm C}\cdot\mathbf I_{\rm C} - \gamma_{\rm C} B I_{{\rm C},z}$, Hermitian by construction.
The $m_s = 0$ and $m_s = -1$ manifolds are obtained to all orders by block-diagonalizing $H$ (polar / des Cloizeaux
projection), which keeps the $A_\perp^2/D$ shifts that the secular model drops (64 kHz here).

## 17.5 Synchronized nuclear-controlled CNOT (T-Q02)
A square π pulse of Rabi frequency $\Omega$ on the target line leaves the line detuned by $\Delta$ performing
$\sqrt{\Omega^2+\Delta^2}\,t = 2k$ full turns when $\Omega_k = \Delta/\sqrt{4k^2-1}$. Average gate fidelity on the
$d = 4$ subspace: $F = [\mathrm{Tr}(MM^\dagger) + |\mathrm{Tr} M|^2]/[d(d+1)]$, $M = P U_{\rm ideal}^\dagger U P$, optimized over
free virtual-Z phases. Quasi-static detuning $\delta \sim \mathcal N(0, \sigma^2)$ with $\sigma = \sqrt2/(2\pi T_2^*)$ is averaged by
Gauss–Hermite quadrature. Entanglement is reported as the Wootters concurrence of the two-qubit state.

## 17.6 Nuclear memory under electron resets (T-Q03)
With exponential dwell time $t \sim \mathrm{Exp}(\tau)$ in $m_s=-1$, the averaged channel is
$\mathcal S = \sum_{jk} P_j Q_k / [1 - (a_j + b_k)\tau]$ from the spectral decompositions of the two Liouvillian generators;
coherence after $N$ resets follows from $\mathcal S^N$. The phase-only formula $N_{1/e} = 2/\ln[1 + (2\pi\,\delta\omega\,\tau)^2]$
neglects the $A_\perp$ quantization-axis tilt and fails the Monte-Carlo check.

## 17.7 Diamond vs 4H-SiC baths (T-G10A)
Hexagonal 4H-SiC ($a = 3.073$ Å, $c = 10.053$ Å, C offset $3c/16$) with an axial divacancy at the origin; diamond in the NV frame.
Arms are matched in field (0.1 T along the defect axis), CCE order, cut-offs and exclusion radius. The density-matched diamond
control isolates the binary-lattice + gyromagnetic effect from spin density. EXTERNAL held-out benchmark: Seo et al.,
Nat. Commun. 7, 12935 (2016), natural 4H-SiC divacancy Hahn-echo $T_2 = 1.3$ ms.
