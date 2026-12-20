# T-G06FR, T-G07C, T-G08C, T-G09A & T-G05DR4 Summaries

## T-G06FR — Physical Decoherence Budget (`reports/g06fr_decoherence_budget.json`)
- **Status**: `PARTIAL` (all channels separated; `+47.2%` G06F discrepancy explicitly preserved!).
- **Live PyCCE 1.1.1 pulse sequence (`1.1%` ¹³C)**: Ramsey FID `0.001 ms` → Hahn Echo `0.794 ms` → CPMG-16 `1.377 ms` bath-only (`1.218 ms` with `2T1`).
- **Preserved discrepancy**: `2.649 ms` vs `1.80 ± 0.10 ms` (`+47.2%`, unmodeled rate `178.1 s⁻¹`, diagnostic equiv `~0.028 ppm` P1 — **NOT fitted**).
- **Independent channels**: P1 scaling (`Bauch2020`, `160 µs·ppm/[P1]`), shallow surface noise (`Myers2014`, `∝ d⁻⁴`, bulk negligible), `T1(T)` (`Jarmola2012`), external RMS B-noise.

## T-G07C — Frozen Independent Predictive Validation (`reports/g07c_independent_validation.json`)
- **Status**: `PARTIAL` (`28` total records, `INDEPENDENT_VALIDATION = 16`, `leakage = 0`; `6 PASS`, `1 UNRESOLVED`, `1 DATA_UNAVAILABLE` per `reports/g07c_independent_validation.json` (corrected by T-AUDIT05 C6; see `reports/audit05_corrections.json` for the further C1/C2 corrections) with separated exp/num/model uncertainties).
- **Manifest**: `data/experimental/FREEZE_MANIFEST_G07C.json` (SHA-256 frozen).

## T-G08C — Controlled Geometry vs Isotope Concentration (`reports/g08c_geometry_vs_isotope.json`)
- **Status**: `PASS_CONTROLLED_STUDY` (**honest null** on spatial isotope depletion!).
- **Live PyCCE 1.1.1 (`6` realizations/arm)**: `0/3` volume-conserving depleted-core arms exceeded matched uniform control (`>10%` and Welch `p < 0.05`): `1.1% R=10 Å` `+10.4% (p=0.383)`, `1.1% R=15 Å` `+11.3% (p=0.344)`, `0.3% R=15 Å` `+27.9% (p=0.063)`.
- **Global Sobol sensitivity (`S_T`)**: `log10[P1] = 0.635`, `log10 c₁₃C = 0.617`, `T = 0.212`, `R_dep = 0.003`.

## T-G09A — Material Engineering Proposal (`reports/g09a_engineering_spec.json`)
- **Status**: `PASS_PROPOSAL_READY` (`GENLC-DIA-NV-ISO-01`, non-fabrication proposal).
- **Exported structures**: `artifacts/g09a/structures/diamond_nv63_candidate.{cif,POSCAR}` and `diamond_nv63_pymatgen.json` (ASE + pymatgen).

## T-G05DR4 — Remaining Open-System Convergence (`reports/g05dr4_quantum_closure.json`)
- **Status**: `UNRESOLVED` (real truncation shift confirmed!).
- **`[4,4] → [5,4]`** (`1000` adaptive MCWF trajectories): `Δp_e = 0.01141`, `CI95_hw = 0.00340` (shrunk from `0.00471` in G05D-R3), `ub = 0.01481 > 0.01`. `[5,5]` (`d=1008`) & `[6,4]` (`d=840`) honestly `RESOURCE_LIMITED`.
