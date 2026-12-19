# 06 — Quantum Sensing Protocols and Sensitivity Limits

Quantum sensing (magnetometry, thermometry, electrometry) is GENLC's **Priority 1** potential application. This chapter documents the implemented sensing physics (`src/genlc/nv_sensing.py`, `src/genlc/g06ar.py`) and strictly separates **assumed coherence inputs** from **simulated shot-noise limits** and **measured device benchmarks**.

![Ramsey and Hahn Echo Protocols](../assets/svg/ramsey_hahn_echo.svg)

---

## 1. ODMR Transition Frequencies

Under optical initialization into $|m_s=0\rangle$ and microwave drive $\mathbf{B}_1 \parallel \hat{\mathbf{b}}_1$, ground-state ESR transition frequencies are:

$$
\nu_{ij} = \frac{E_j - E_i}{h}, \qquad w_{ij} \propto \left|\langle j | \hat{\mathbf{b}}_1 \cdot \mathbf{S} | i \rangle\right|^2.
$$

For low axial fields ($B_z \ll D/\gamma_e$), the primary resonances split linearly as $\nu_\pm \approx D(T) \pm \gamma_e B_z$. Note that GENLC models ground-state dipole matrix elements only—optical readout contrast $C$ is supplied as an external parameter, not calculated from $^3E$ intersystem crossing.

## 2. Protocol-Separated Magnetometry Sensitivity

Different pulse sequences probe **different frequency bands** and depend on **different coherence times**—they must never be conflated (repaired in G06A-R, following Barry et al. 2020):

| Protocol | Target Signal | Coherence Time | Waveform Factor $f_w$ | Noise Bandwidth |
|---|---|---|---|---|
| **DC Ramsey** | Static / DC field | $T_2^*$ | $1$ | Near DC ($f \ll 1/\tau$) |
| **AC Hahn-echo** | Sinusoidal AC ($f = 1/\tau$) | $T_2$ | $\pi/2$ | Narrowband around $1/\tau$ |
| **Dynamical decoupling** (CPMG / XY-$N$) | Resonant AC ($f = N/(2\tau)$) | $T_2^{\text{DD}}$ | $\pi/2$ | Narrowband notch at $N/(2\tau)$ |

The photon-shot-noise-limited magnetic sensitivity ($\text{T}/\sqrt{\text{Hz}}$) is:

$$
\eta = \frac{f_w}{2\pi \gamma_e C \sqrt{N_{\text{ph}}}} \cdot \frac{\sqrt{\tau + t_I + t_R}}{\tau} \cdot \exp\left[\left(\frac{\tau}{T_{\text{coh}}}\right)^p\right],
$$

where $C$ is readout contrast, $N_{\text{ph}}$ photons collected per readout, $t_I$ initialization time, $t_R$ readout time, $\tau$ interrogation time, and $p$ stretched-exponential exponent.

- **Exact zero-overhead optimum ($t_I = t_R = 0$, $p = 1$):** $\tau_{\text{opt}} = T_{\text{coh}} / 2$, giving $\eta_{\text{AC}} / \eta_{\text{DC}} = \pi/2$ at matched $T_{\text{coh}}$ (verified to `2.22e-16` in G06A-R).

## 3. Simulated vs Measured Sensitivity Benchmarks (G06A-R)

All GENLC sensitivity numbers assume ideal shot-noise limits ($C = 0.30$, $N_{\text{ph}} = 0.05$, $t_I = 1.0\text{ }\mu\text{s}$, $t_R = 0.3\text{ }\mu\text{s}$, $p = 1$) with **literature-supplied** coherence times (NOT ab initio predictions!):

| Case | Protocol | Input $T_{\text{coh}}$ | Simulated $\eta$ ($\text{nT}/\sqrt{\text{Hz}}$) | External Device Ref |
|---|---|---|---|---|
| Natural 1.1% $^{13}\text{C}$ | DC Ramsey | $T_2^* = 1.5\text{ }\mu\text{s}$ | `248.0` (simulated) | — |
| Iso-pure 0.3% $^{13}\text{C}$ | DC Ramsey | $T_2^* = 100\text{ }\mu\text{s}$ | `20.0` (simulated) | — |
| Iso-pure 0.3% $^{13}\text{C}$ | AC Hahn-echo | $T_2 = 1.8\text{ ms}$ | `7.31` (simulated) | **`4.0 ± 1.0`** (Balasubramanian 2009) |
| Iso-pure XY-16 (assumed $N^{2/3}$) | AC DD | $T_2^{\text{DD}} = 11.4\text{ ms}$ | `2.90` (simulated) | — |

> **Honest caveat:** The factor-of-1.8 gap between simulated Hahn-echo (`7.31 nT/√Hz`) and Balasubramanian 2009 (`4.0 ± 1.0 nT/√Hz`) reflects unmodeled experimental parameters (exact photon collection $N_{\text{ph}}$, contrast $C$, sequence overhead, MW pulse errors, and spin-bath noise shape). GENLC does **not** claim to predict $T_2^*$ or $T_2$ from first principles yet.

## References

- Barry et al., *Rev. Mod. Phys.* **92**, 015004 (2020), [`10.1103/RevModPhys.92.015004`](https://doi.org/10.1103/RevModPhys.92.015004).
- Balasubramanian et al., *Nat. Mater.* **8**, 383 (2009), [`10.1038/nmat2420`](https://doi.org/10.1038/nmat2420).
- Acosta et al., *Phys. Rev. Lett.* **104**, 070801 (2010), [`10.1103/PhysRevLett.104.070801`](https://doi.org/10.1103/PhysRevLett.104.070801).
