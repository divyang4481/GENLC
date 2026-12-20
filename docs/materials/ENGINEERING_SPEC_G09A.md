# Engineering Proposal: `GENLC-DIA-NV-ISO-01` (T-G09A)

> **Status**: `TESTABLE_ENGINEERING_PROPOSAL_NOT_FABRICATION_CLAIM` — nonradioactive stable-isotope specification derived from validated simulation reports (`reports/g09a_engineering_spec.json`).

## 1. Composition & Crystal Structure
- **Host matrix**: Single-crystal synthetic diamond ($^{12}\text{C}$-enriched carbon; zero radioactive species).
- **Defect**: Substitutional $^{14}\text{N}$ ($I=1$) or $^{15}\text{N}$ ($I=1/2$) adjacent to a lattice vacancy, negatively charged $\text{NV}^-$ ($^3A_2$ ground state, $S=1$).
- **Bulk / defect symmetry**: Bulk $Fd\bar{3}m$ (No. 227); relaxed 63-atom supercell $R3m$ (No. 160), point group $C_{3v}$ ($3m$).
- **Lattice parameters**: DFT PBE $a_0 = 3.5730\text{ \AA}$ (exp $3.567\text{ \AA}$, $+0.17\%$), bulk modulus $B_0 = 433.99\text{ GPa}$ (exp $442.0\text{ GPa}$, $-1.81\%$), $\Gamma$ optical phonon $1291.46\text{ cm}^{-1}$ (exp $1332.5\text{ cm}^{-1}$, $-3.08\%$).
- **Exported structures (ASE & pymatgen)**: `artifacts/g09a/structures/diamond_nv63_candidate.{cif,POSCAR}` and `diamond_nv63_pymatgen.json`.

## 2. Target Isotope & Impurity Envelope
- **Target $^{13}\text{C}$ range**: $0.10\%\text{–}0.30\%$ (nominal RT $T_1$-knee around $0.186\%$).
- **Substitutional nitrogen P1 ($[\text{N}_s^0]$)**: target $\ll 0.01\text{ ppm}$ (Sobol sensitivity identifies $[\text{P1}]$ as the largest variance driver, $S_T = 0.635$, alongside $^{13}\text{C}$, $S_T = 0.617$).
- **Depth & strain**: $> 100\text{ nm}$ below surface (suppressing $\propto d^{-4}$ surface magnetic noise); static strain $< 10^{-4}$ to keep $|E| \ll 1\text{ MHz}$.

## 3. Expected Quantum Observables (300 K, $B = 300\text{ G} \parallel [111]$)
- **ZFS $D$**: PyZFS $60\text{ Ry}$ pseudo-wavefunction $2748.43\text{ MHz}$ vs independent exp $2870.0 \pm 1.0\text{ MHz}$ ($-4.24\%$).
- **Hahn-echo $T_2$ at $0.186\%$ $^{13}\text{C}$** (pure CCE-2 + $2T_1$ ref): $3.54\text{ ms}$ ($\eta_{\text{AC}} = 16.1\text{ nT}/\sqrt{\text{Hz}}$), noting that room-temperature $T_1 = 5.27\text{ ms}$ caps further gains from extreme isotopic purification.
- **Spatial isotope geometry**: Under T-G08C matched-concentration controls, **no** statistically credible geometry advantage over uniform dilution is claimed ($0/3$ arms cleared $>10\%$ and $p<0.05$).

## 4. Growth Compatibility & Lab Validation Questions
- **Growth**: Microwave plasma CVD (MPCVD) using isotopically purified $^{12}\text{CH}_4$ ($99.7\%\text{–}99.9\%$), N delta-doping or low-energy $\text{N}^+$ implantation + $800\text{–}1000\,^\circ\text{C}$ vacuum anneal.
- **Secondary platform**: 4H-SiC ($VV^0$, $V_{\text{Si}}^-$) deferred until diamond GIPAW and full-Hessian convergence mature.
- **Open lab questions**:
  1. Independently measure $[\text{P1}]$ (EPR/IR) and $[^{13}\text{C}]$ (SIMS/NMR) on grown plates.
  2. Test whether CCE-2 + P1 + $2T_1$ matches measured $T_2$ at $0.18\text{–}0.30\%$ $^{13}\text{C}$ without free fitting.
  3. Verify $77\text{ K}$ cooling unlocks the full $^{13}\text{C}$-bath-limited $T_2$ ($> 5\text{ ms}$).
  4. Test delta-doped $^{12}\text{C}$ core encapsulation against matched-average uniform CVD diamond.
