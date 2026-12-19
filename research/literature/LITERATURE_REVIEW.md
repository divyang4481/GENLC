# Literature Review & Novelty Assessment (G07 Preparation)

> **Status:** Seed verified review covering foundational methods and diamond NV⁻ reference benchmarks. A systematic novelty search (e.g., spin–phonon bath engineering in SiC, hBN, diamond defects, phononic crystals) is planned for **G07**. **No claim of scientific novelty is made here.**

## 1. Established Domains Anchoring GENLC

1. **First-principles electronic structure & defects:** Kohn–Sham DFT (Hohenberg & Kohn 1964; Kohn & Sham 1965) with PBE (Perdew et al. 1996) and PAW pseudopotentials (Blöchl 1994; Dal Corso 2014) in Quantum ESPRESSO (Giannozzi et al. 2009, 2017, 2020) reliably captures lattice constants (`~0.2–0.6%`), bulk moduli, and harmonic phonon dispersions, while systematically underestimating band gaps. Charged defects require finite-size electrostatic corrections (Freysoldt et al. 2009).
2. **Harmonic lattice dynamics:** Finite-displacement supercell calculations via Phonopy (Togo & Tanaka 2015; Togo 2023) yield accurate force-constant tensors and phonon dispersions matching diamond's `1332.5 cm^-1` Raman line (Solin & Ramdas 1970) within PBE tolerances (`~3%`).
3. **Diamond NV⁻ reference system:** Ground-state $^3A_2$ spin structure, hyperfine tensors, thermal shift `dD/dT`, and room-temperature $T_1/T_2$ benchmarks are comprehensively characterized (Gali et al. 2008; Felton et al. 2009; Balasubramanian et al. 2009; Acosta et al. 2010; Smeltzer et al. 2011; Jarmola et al. 2012; Doherty et al. 2013).
4. **Spin–lattice relaxation & magnetometry:** Norambuena et al. (2018) establish microscopic spin–phonon relaxation theory connecting defect vibrational modes to $T_1(T)$, while Barry et al. (2020) standardize shot-noise-limited DC/AC/DD sensitivity analysis.
5. **Open quantum systems:** GKSL/Lindblad theory (Gorini et al. 1976; Lindblad 1976; Breuer & Petruccione 2002) and MCWF trajectories (Dalibard et al. 1992) provide exact/scalable dynamical frameworks, with non-Markovianity quantifiable via trace-distance backflow (Breuer et al. 2009).

## 2. Independent Experimental Datasets Needed for G07

To move beyond G06A-R's two strict 1σ independent checks, G07 should curate **versioned, open-licensed, digitized experimental tables** with point-by-point uncertainties:

| Target Dataset | Observable | Potential Primary Source | Local Status |
|---|---|---|---|
| Off-axis ODMR angle sweep | $\nu_i(\theta)$ for resolved $^{13}\text{C}$ | Felton 2009 / Smeltzer 2011 / Doherty 2013 | `DATA_UNAVAILABLE` |
| Temperature-dependent $T_1(T)$ | $T_1$ from 5–500 K across impurity classes | Jarmola 2012 (PRL 108, 197601) | `DATA_UNAVAILABLE` (only $\Delta=73(4)\text{ meV}$ recorded) |
| Strain-dependent $D, E$ shifts | $\partial D/\partial\epsilon$, $\partial E/\partial\epsilon$ | Barson et al. / Udvarhelyi et al. (verify DOI in G07) | `NOT_CURATED` |
| Alternative host defects | SiC $V_{\text{Si}}$ / divacancy, hBN $V_B^-$ | To verify in G07 | `NOT_CURATED` |

## 3. Honest Novelty Position

GENLC currently contributes a **reproducible, auditable software & verification methodology** linking DFT/Phonopy, non-axial hyperfine tensors, matrix-free/MCWF open quantum solvers, and strict provenance tracking. It does **not** yet claim a new physical effect, superior sensing protocol, or discovered material.
