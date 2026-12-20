# 15. Mechanism-Separated Decoherence Budget & Spin-Lattice Relaxation

## 1. Independent Decoherence Channels

For a single $\text{NV}^-$ center in diamond, total Hahn-echo dephasing rate $1/T_2$ combines physically distinct, approximately independent Markovian/quasi-Markovian channels:

$$\frac{1}{T_2} = \frac{1}{T_{2,\text{bath}}(^{13}\text{C}, \text{seq})} + \frac{1}{T_{2,\text{P1}}([\text{P1}])} + \frac{1}{2 T_1(T)} + \frac{1}{T_{2,\text{surf}}(d)} + \frac{1}{T_{2,\text{ext}}}.$$

Each mechanism is modeled separately without tuning parameters to match the $0.3\%$ $^{13}\text{C}$ validation sample:

1. **$^{13}\text{C}$ nuclear-spin bath** ($I = 1/2$): computed directly via live `PyCCE 1.1.1` Cluster Correlation Expansion (CCE-1/2/3) on the real diamond lattice (`a0 = 3.567 Å`) across Ramsey ($n=0$), Hahn echo ($n=1$), and CPMG ($n=4, 8, 16$).
2. **P1 ($\text{N}_s^0$, $S=1/2$) electronic spin bath**: modeled using independent literature scaling $T_{2,\text{P1}} \approx 160\;\mu\text{s}\cdot\text{ppm} / [\text{P1}]_{\text{ppm}}$ (`Bauch2020`, *Phys. Rev. B* 102, 134210).
3. **Spin-lattice relaxation $T_1(T)$**: referenced to `Jarmola2012` ($\Delta = 73(4)\text{ meV}$ Orbach-like local mode plus $T^5$ Raman term; phenomenological $A_1, A_2, A_3$ explicitly labeled non-universal).
4. **Surface magnetic noise**: evaluated only for shallow depths $d \le 100\text{ nm}$ ($1/T_{2,\text{surf}} \propto d^{-4}$, `Myers2014`, *Phys. Rev. Lett.* 113, 027602); negligible ($< 10^{-3}\text{ s}^{-1}$) in bulk ($d > 1\;\mu\text{m}$).
5. **External magnetic-field noise**: quasi-static Gaussian RMS noise yields $T_{2,B}^* = \sqrt{2} / (2\pi \gamma_e \delta B_{\text{rms}})$.

## 2. Preserved $0.3\%$ $^{13}\text{C}$ Discrepancy

In G06F, pure $^{13}\text{C}$ CCE-2 ($3.539\text{ ms}$) combined with $2T_1 = 10.54\text{ ms}$ yields $T_2 = 2.649\text{ ms}$, which exceeds the independent Balasubramanian 2009 measurement ($1.80 \pm 0.10\text{ ms}$) by **$+47.2\%$** (an unmodeled rate of $\sim 178\text{ s}^{-1}$). This discrepancy is kept explicitly visible across G06F, G06FR, and G07C.

## 3. One-Phonon vs Two-Phonon Relaxation & Detailed Balance

For the ground-state splitting $\omega_0 / 2\pi = 2.870\text{ GHz}$ ($\hbar\omega_0 \approx 0.0119\text{ meV} \approx 0.138\text{ K}$), the Debye one-phonon direct rate is strongly suppressed by $(\omega_0/\omega_D)^3 \sim 4\times 10^{-13}$ (with diamond Debye energy $\hbar\omega_D \approx 160\text{ meV}$). Two-phonon Raman/Orbach processes mediated by quasi-local $E$-symmetry vibrations around $65\text{–}73\text{ meV}$ dominate for $T \gtrsim 100\text{ K}$ (`Norambuena2018`).

In the secular GKSL master equation for $S=1$, transition rates satisfy exact detailed balance:

$$\frac{\Gamma_{0\to\pm 1}}{\Gamma_{\pm 1\to 0}} = \frac{n(\omega_0, T)}{n(\omega_0, T)+1} = e^{-\hbar\omega_0 / k_B T}, \qquad \mathcal{L}(\rho_{\text{Gibbs}}) = 0.$$
