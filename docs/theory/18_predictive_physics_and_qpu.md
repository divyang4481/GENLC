# 18. Predictive physics and the GENLC-QPU register (AUDIT06–DOC05)

All quantities are in Hz (h = 1) unless stated. B is in tesla or gauss as marked. Results quoted here are SYNTHETIC
(model computations) unless marked EXTERNAL (literature measurement, frozen in `data/experimental`). Each section names
the code that implements it.

## 18.1 PyCCE Hahn-echo convention (AUDIT06 A06-01; `audit06.check_pycce_echo_convention`)
PyCCE's `timespace` is the **total** free-evolution time $t = 2\tau$. Hyperfine couplings are entered in kHz and
multiplied internally by $2\pi$. A single ¹³C spin with secular $A_\parallel$ and pseudo-secular $A_\perp$ gives the exact
ESEEM echo

$$\mathcal L(\tau) = 1 - \frac{m^2}{2}\,\big[1-\cos(\omega_0\tau)\big]\big[1-\cos(\omega_1\tau)\big],\qquad
m = \sin(\theta_0-\theta_1),$$

where $\omega_{0,1}$ are the nuclear precession frequencies in $m_s = 0, -1$ and $\theta_{0,1}$ are their quantization-axis angles.
PyCCE reproduces this formula to $1.8\times10^{-15}$ RMS, which fixes the convention for every later CCE stage.

## 18.2 Symmetry prediction of degenerate E-mode partners (T-G06HR; `g06hr.predict_partner`)
Take $v_a$ as an E-mode displacement that has already been computed and $v_b$ as its partner. A $C_{3v}$ operation $G$
(a 12×12 permutation-rotation matrix, `g06hr.op_matrix`) maps $v_a$ into the E subspace:
$G v_a = c_a v_a + c_b v_b$. Hyperfine tensors transform covariantly,
$\mathbf A_{\pi(i)}(Gv) = R\,\mathbf A_i(v)\,R^{\mathsf T}$. Linearity then gives

$$\partial_{v_b}\mathbf A_i = \frac{\partial_{Gv_a}\mathbf A_i - c_a\,\partial_{v_a}\mathbf A_i}{c_b}.$$

This is a falsifiable prediction for the DFT finite difference along $v_b$. The basis-invariant
$\sum_{\rm E}\lVert\partial\mathbf A_i\rVert^2$ is reported per atom.

## 18.3 Preregistered revival-sampled confirmation (T-G08E; `g08e`)
The design is paired: each pair has exactly the same number of ¹³C in both arms, and the two arms differ only in the
depleted core radius $R$. The Hahn-echo grid is $t_m = m\cdot 2T_L$. For each pair $k$,
$d_k = \ln T_2^{\rm geo}-\ln T_2^{\rm uni}$. The primary rule needs all three of:
- Holm-adjusted paired-t $p < 0.05$;
- $\exp(\bar d) > 1.10$;
- bootstrap CI95 lower bound $> 1$.

Equivalence is TOST at $\pm\ln 1.10$. The preregistration and the module are frozen by SHA-256
(`research/experiments/G08E_PREREG.json`). `g08e.verify_freeze` refuses a standard run if either hash changes.

## 18.4 Coherence with physical noise channels (T-G06FR3; `g06fr3.l_total`)
The bath stretched exponential, the longitudinal decay and the P1 decay combine as the product

$$\mathcal L(t) = \exp\!\big[-(t/T_{2b})^n\big]\,\exp\!\big[-t/(2T_1)\big]\,\exp\!\big[-t/T_{2,\rm P1}\big],\qquad
T_{2,\rm P1} = \frac{160\ \mu\mathrm s\cdot\mathrm{ppm}}{[\mathrm{P1}]}\ \text{(EXTERNAL scaling, VAL-G07C)}.$$

$T_2$ is the root of $\mathcal L = 1/e$ (`t_one_over_e`). The benchmark percentile within the predictive ensemble is
tested against a 5% / 95% boundary. A binomial CI on that percentile that contains 5% marks the verdict `_MARGINAL`.

## 18.5 Spin–phonon relaxation (T-G06I; `g06i`)
First-order (direct) process with detailed balance:
- $\Gamma_\downarrow = 2\pi g^2\rho(f_s)[n(f_s)+1]$
- $\Gamma_\uparrow = 2\pi g^2\rho(f_s)\,n(f_s)$

so $\Gamma_\uparrow/\Gamma_\downarrow = e^{-hf_s/k_BT}$ (`direct_rates`).

Quasi-elastic Raman process through the E-mode, with second-order (Van Vleck) vertex $g_2 = g_E^2/f_{\rm loc}$ and
Gaussian local spectral density $L(f)$:

$$\Gamma_{\rm R} = 2\pi g_2^2\int L(f)^2\,n(f)[n(f)+1]\,df\qquad(\texttt{raman\_rate}).$$

The prediction uses the G06G values:
- $g_E = 92.16$ MHz;
- $f_{\rm loc} = 70$ meV;
- $\sigma = 4$ meV.

This under-predicts the EXTERNAL $T_1(300\,\mathrm K) = 5.27$ ms by about $5\times10^9$, which is a documented model gap.

Nuclear flips from electron telegraph noise: in $m_s=-1$ the nuclear axis tilts by
$\theta = \arctan[A_\perp/(f_L - A_\parallel)]$ (`axis_tilt`). With randomized phases, the flip probability per $m_s = -1$
visit is $\sin^2\theta/2$. Monte-Carlo reproduces this value to within 1.1% (`telegraph_flip_mc`).

## 18.6 Two-dimensional basis refinement (T-G05DR6; `g05dr6.error_budget`)
For a direction with successive differences $\delta_1, \delta_2$ and ratio $r = \delta_2/\delta_1 < 1$, the geometric tail bound is
$\delta_2 r/(1-r)$. The 2-D budget at the base point $(M,N)$ is

$$\varepsilon \le \delta_1^{M} + \mathrm{tail}^{M} + \delta_1^{N} + \mathrm{tail}^{N} + |p_{M+1,N+1}-p_{M+1,N}-p_{M,N+1}+p_{M,N}|.$$

## 18.7 Universal control (T-Q04; `q04`)
**Controllability.** The dimension of the Lie closure of $\{iH_k\}$ is computed by repeated commutators with
Gram–Schmidt rank (`lie_closure_dimension`). Local electron and nuclear drives give 6, the local sum $su(2)\oplus su(2)$.
Adding the hyperfine $Z\otimes Z$ term gives 15, which is $\dim su(4)$, so the register is fully controllable.

**Robust pulses.** The amplitude error is $\epsilon\sim\mathcal N(0, 0.02^2)$. The block fidelity is
$F = |\mathrm{Tr}(U_{\rm t}^\dagger U)|^2/4$. A piecewise-constant GRAPE pulse (24 segments, $|\Omega|\le 20$ MHz) is
optimized with L-BFGS on a training ensemble. It is compared with square, BB1 and CORPSE on a disjoint hold-out ensemble.

## 18.8 GENLC-QPU register and DD gates (T-Q05; `qpu`)
The `NVRegister` Hamiltonian, restricted to the $\{m_s=0,-1\}$ qubit with nuclear spins $j$, is

$$H = \sum_{m_s}|m_s\rangle\langle m_s|\otimes\sum_j\big[-\gamma_C B\,I_z^{(j)} + m_s\,\mathbf A_j\cdot\mathbf I^{(j)}\big]
\;+\;\sum_{j<k} H_{\rm dd}^{(jk)}\;(\text{nuclear–nuclear dipolar, optional}).$$

A CPMG unit $(\tau/2 - \pi - \tau - \pi - \tau/2)$ repeated $N$ times gives conditional rotations
$R_{\mathbf n_0}(\phi)$ and $R_{\mathbf n_1}(\phi)$. The gate is entangling when $\mathbf n_0\cdot\mathbf n_1 \approx -1$, following
Taminiau et al. (`design_dd_gate`). The SU(2) double cover is resolved by fixing $\mathrm{Tr}\,U \ge 0$ before extracting
axis and angle.

Gate fidelity against $CR_x(\pm\pi/2)$ is maximized over nuclear-frame conjugation $Z_n(\varphi)$ and free post-Z phases
(`gate_fidelity_target`). Spectator error is the entangling power left on non-target spins. Electron dephasing during the
gate enters as the coherence factor $\exp[-(t/T_{2,\rm DD})^3]$.

## 18.9 Register geometry search (T-Q06; `q06`)
The design variable is a set of $K=3$ ¹³C sites in the 6–12 Å shell, with or without the G08E depleted core. The
objective is the benchmark-circuit fidelity, subject to a memory constraint of $N_{1/e}\ge 100$ resets (exact reset
channel, §17.6). Validation uses nuclear–nuclear couplings that the optimizer never saw, against a disjoint random
baseline set (seed 61e6).

## 18.10 Evidence-linked engineering proposals (T-G09B; `g09b`)
Each proposal cites gates in `reports/*.json`. Its readiness label is computed mechanically from the observed statuses
(`g09b.readiness`). Text is scanned for novelty and device-superiority language (`g09b.FORBIDDEN`), and parameters
are scanned for the unvalidated g-tensor (`guards.assert_no_gtensor`).
