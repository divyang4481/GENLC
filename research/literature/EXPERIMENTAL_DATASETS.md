# Experimental Datasets Registry (G07A)

All locally stored experimental records are partitioned into **frozen, checksum-verified splits** (`data/experimental/FREEZE_MANIFEST.json`) to prevent circular parameter tuning. Raw third-party digitized figure tables under restrictive publisher copyright are **not** fabricated or silently scraped; missing raw curves are marked `DATA_UNAVAILABLE`.

## 1. Split Structure

| Split Directory | Role | Allowed Classes |
|---|---|---|
| `data/experimental/calibration/` | Model parameter inputs / anchors | `CALIBRATION` |
| `data/experimental/validation/` | Consistency checks & independent validation | `INTERNAL_CONSISTENCY`, `ANALYTICAL_VERIFICATION`, `INDEPENDENT_VALIDATION`, `DATA_UNAVAILABLE` |
| `data/experimental/blind/` | Held-out blind evaluation (frozen before tuning) | `BLIND_EVALUATION`, `DATA_UNAVAILABLE` |

## 2. Category Coverage Inventory

| Experimental Category | Local Record ID(s) | Status | Conditions & Uncertainty Notes |
|---|---|---|---|
| **Angle-dependent ODMR spectra** | `VAL-ODMR-OFF-AXIS-EXTERNAL-TABLE` | `DATA_UNAVAILABLE` | No open-licensed point-by-point digitized curve stored locally; single-angle projection verified separately (`VAL-13C-AXIAL-SPLITTING-NV-FRAME`). |
| **Hyperfine tensors ($^{14}\text{N}, ^{15}\text{N}, ^{13}\text{C}$)** | `CAL-14N-HF`, `CAL-15N-HF`, `CAL-13C-FIRST-SHELL-PAS`, `VAL-13C-AXIAL-SPLITTING-NV-FRAME` | `CALIBRATION` / `INDEPENDENT_VALIDATION` | Felton 2009 Table I & Smeltzer 2011; full $1\sigma$ experimental uncertainties preserved (digitization unc. = `0.0`, tabulated values). |
| **Magnetic-field-dependent transitions (GSLAC)** | `IC-GSLAC-COM`, `VAL-14N-QUADRUPOLE-GSLAC-SHIFT` | `INTERNAL_CONSISTENCY` / `INDEPENDENT_VALIDATION` | `Jacques2009` (`10.1103/PhysRevLett.102.057403`, corrected in G07A). |
| **Temperature-dependent $T_1(T)$** | `CAL-ORBACH-ACTIVATION`, `VAL-T1-AB-INITIO-CURVE` | `CALIBRATION` / `DATA_UNAVAILABLE` | Measured Orbach $\Delta = 73(4)\text{ meV}$ (`Jarmola2012`); ab initio $T_1(T)$ curve cannot be claimed without `dD/dQ`. |
| **Coherence $T_2$ and $T_2^*$** | `VAL-COHERENCE-T2-ISO-REF` | `INDEPENDENT_VALIDATION` (ref only) | `Balasubramanian2009`: $T_2 = 1.8(1)\text{ ms}$ in 0.3% $^{13}\text{C}$ CVD diamond. Used as external reference only (not yet predicted ab initio). |
| **Strain-dependent spin responses** | `DATA-STRAIN-CURVE` | `DATA_UNAVAILABLE` | No digitized strain-splitting calibration table committed yet; theory documented in `docs/theory/08_spin_phonon_coupling.md`. |
| **Quantum sensing sensitivity** | `VAL-SENSITIVITY-SINGLE-NV-AC-REF` | `INDEPENDENT_VALIDATION` | `Balasubramanian2009`: $\eta_{\text{AC}} = 4.0(1.0)\text{ nT}/\sqrt{\text{Hz}}$ (single NV, RT). Shot-noise formula comparison uses supplied $T_2, C, N_{\text{ph}}$. |

## 3. Licensing & Provenance Policy

- All tabulated numbers above are single scalar/vector constants cited from peer-reviewed literature with explicit DOIs and section/table locations (`data/experimental/calibration/*.yaml`, `data/experimental/validation/*.yaml`).
- No copyrighted figure images or scraped proprietary datasets are redistributed.
- Blind evaluation remains cleanly empty (awaiting open-license experimental benchmark curves) rather than leaking existing validation constants into a fake blind split.
