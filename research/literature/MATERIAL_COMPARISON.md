# Comparative Literature Study: Solid-State Spin-Defect Hosts (G07A)

> **Scope note:** Literature comparison only — GENLC has **not** initiated DFT optimization or inverse design on SiC or hBN yet. Every citation below was verified live against CrossRef metadata (`scripts/audit_references_crossref.py`).

## 1. Side-by-Side Comparison

| Property | Diamond $\text{NV}^-$ | 4H-SiC ($V_{\text{Si}}^-$ / $VV^0$) | hBN ($V_B^-$) |
|---|---|---|---|
| **Host crystal & dimensionality** | 3D cubic ($Fd\bar{3}m$), $E_g \approx 5.47\,\text{eV}$ (`Clark1964`) | 3D hexagonal polytype ($P6_3mc$), wide indirect gap | 2D layered van der Waals ($P6_3/mmc$), wide gap |
| **Defect symmetry & ground spin** | $C_{3v}$, $S = 1$ ($^3A_2$) (`Doherty2013`) | $C_{3v}$; $S = 3/2$ ($V_{\text{Si}}^-$) or $S = 1$ ($VV^0$) (`Widmann2015`, `Koehl2011`) | $D_{3h}$, $S = 1$ ($^3A_2'$) (`Gottscholl2020`, `Ivady2020`) |
| **Zero-field splitting (RT)** | $D_{\text{gs}} \approx 2.870\,\text{GHz}$ (`Doherty2013`) | $\sim 70\,\text{MHz}$ ($V_{\text{Si}}^-$); $\sim 1.3\,\text{GHz}$ ($VV^0$) (`Widmann2015`, `Koehl2011`) | $\sim 3.48\,\text{GHz}$ (`Gottscholl2020`) |
| **Optical transition window** | Visible, ZPL `637 nm` (`1.945 eV`) | Near-infrared (telecom-adjacent) (`Koehl2011`, `Nagy2019`) | Near-infrared broad emission (~`850 nm`) (`Gottscholl2020`) |
| **Dominant nuclear spin bath** | $^{13}\text{C}$ (`1.1%`, $I=1/2$); depletable to `0.3%` or lower (`Balasubramanian2009`) | $^{29}\text{Si}$ (`4.7%`), $^{13}\text{C}$ (`1.1%`); both nuclear spins present (`Christle2015`) | **100% nuclear-spin-active host**: $^{14}\text{N}$ ($I=1$), $^{11}\text{B}$ ($I=3/2$), $^{10}\text{B}$ ($I=3$) (`Ivady2020`) |
| **Reported coherence benchmark** | $T_2 \approx 1.8\,\text{ms}$ (RT, 0.3% $^{13}\text{C}$, `Balasubramanian2009`) | Millisecond-scale $T_2$ in $VV^0$ (`Christle2015`); single-spin RT control (`Widmann2015`, `Nagy2019`) | $\mu\text{s}$-scale $T_2$ at RT limited by dense B/N nuclear bath (`Gottscholl2021`) |
| **Operating conditions** | Room temperature, low-strain single crystal | Room temperature (also enhanced at cryogenic T for optical fidelity) | Room temperature, ultra-thin flakes / 2D interfaces |
| **Fabrication & integration maturity** | Mature CVD/HPHT growth; challenging wafer-scale photonics | CMOS-compatible, wafer-scale commercial semiconductor | Easy exfoliation/transfer to 2D targets; atomic-proximity sensing |
| **Key limitations for GENLC** | Charge stability ($\text{NV}^-/\text{NV}^0$), surface noise, no `gipaw.x` locally | Multiple inequivalent lattice sites (`h`, `k`), dual-species nuclear bath | Dense nuclear spin bath requires dynamical decoupling + isotopic/cluster modeling |

## 2. Strategic Research Implication for GENLC

1. **Diamond $\text{NV}^-$ remains the canonical calibration & validation benchmark** because its nuclear spin bath is dilute (and isotopically purifiable) and extensive experimental & ab initio data exist.
2. **4H-SiC** is the strongest future semiconductor-integrated comparison target (CMOS compatibility, telecom-adjacent optics, rich site symmetry).
3. **hBN $V_B^-$** directly tests the opposite regime of GENLC's refined hypothesis — a **100% magnetic nuclear-spin bath** and **2D phonon spectrum** where geometry and isotopic configuration (`10B` vs `11B`) strongly reshape local spectral environments.
