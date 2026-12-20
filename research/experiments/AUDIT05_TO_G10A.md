# AUDIT05 → G10A: quantum-materials and quantum-information work package

Branch `genlc-next-quantum-materials-information` (from `main` `1195cae`). All runs CPU-only on the local laptop
(WSL2 Ubuntu for QE 7.6 + qe-gipaw 7.6). Every stage is `python -m genlc.run --params params.yaml --stage <id>`
and has a DVC stage in `dvc.yaml`. Labels: **SYNTHETIC** = this project's simulation output; **EXTERNAL** = a
published measurement; **MODEL_ASSUMPTION** = an input we chose. Historical reports are never overwritten.

Execution order: P0 first (AUDIT05 → G08D → G06DR2/G06H), then G06FR2, G05DR5, Q01–Q03, G10A.

---

## T-AUDIT05: scientific implementation and report-interface audit (P0)
- Hypothesis / null: earlier reports read the values they claim to read, and their tolerances, references and
  statistics are preregistered and sourced. Null: no material defect.
- Method: AST scan of every `reports/*.json` key chain read by `src/genlc` (43 chains); re-derivation of G07C/G08C
  evaluations from frozen data; freeze-manifest hash audit; PyCCE field-frame audit.
- Output: `reports/audit05_corrections.json` (`src/genlc/audit05.py`).
- Result (12 corrections):
  - C1 (HIGH) G07C Γ-phonon check read a non-existent key and fell back to a wrong value; true 54-atom value
    1291.46 cm⁻¹ vs 1332.5 (−3.08%) → PASS in corrected ledger.
  - C2 (HIGH) G07C 14N reference −2.33 MHz is unsourced; frozen CAL-14N-HF is −2.513 MHz (a CALIBRATION record),
    the 35% tolerance was never preregistered → RECLASSIFIED_CONSISTENCY_ONLY (−8.29%).
  - C3/C4 (MEDIUM/HIGH) G08C matched isotope counts only in expectation; power 0.04–0.18 for a 10% effect
    (29–165 pairs/arm needed) → superseded by T-G08D.
  - C5 Sobol R_dep came from a hard-coded proxy → relabelled MODEL_ASSUMPTION. C6 doc counts fixed (6/1/1).
  - C7 hard-coded references checked vs frozen YAML; C8 14N dipolar anisotropy sign/magnitude disagreement
    (−0.047 vs +0.373 MHz) persists at converged cutoff → FLAGGED_UNRESOLVED; C9 silent fit drops → superseded.
  - C10 freeze manifests hash raw bytes; the committed manifests mix CRLF (11) and LF (3) hashes of identical
    content → integrity now verified on line-ending-normalized content (`CONTENT_VERIFIED_EOL_MIXED`, 0 content
    mismatches); frozen YAML pinned `eol=crlf`; manifests untouched; the G07A test now restores the frozen manifest.
  - C11 (HIGH) `g06dr` stage stored unscaled GIPAW values in a different schema than the assembled report → fixed
    forward (`genlc.gipaw_normalization`, dvc cmd runs the assembler).
  - C12 (HIGH) historical PyCCE runs (`g06f.py`, `g08c.py`, and via them G06FR/G08C) applied B along [111] in the
    crystal frame while the electron quantization axis was z=[001]: field 54.74° off the NV axis. Historical
    reports flagged, not rewritten; G08D/G06FR2/Q02/G10A use an explicit NV frame (`frame_version nv_frame_v2`).
- Downstream gate: no geometry/material superiority claim may cite G08C or its Sobol R_dep.
- Status: passed (audit complete with corrections).

## T-G08D: exact-isotope-count geometry study (P0)
- Hypotheses (preregistered): H1 1.1% ¹³C, core depleted to R=10 Å; H2 1.1%, R=15 Å; H3 0.3%, R=15 Å (confirmatory);
  E1 0.3%, R=25 Å (exploratory). Effect: T2(geometry)/T2(uniform) > 1.10. Null: ratio ≤ 1.10 or equivalent (TOST ±10%).
- Design: paired common-random-numbers; geometry arm relocates the core ¹³C to random free sites outside R, so the
  isotope count is identical in every pair (MODEL_ASSUMPTION: fabricated depletion is spatially sharp).
  PyCCE CCE-2 Hahn echo, B=300 G ∥ NV axis, NV frame; 100 pairs discovery (seed 1 000 000+k) and 100 pairs
  confirmation (seed 2 000 000+k); paired t on ln T2, Wilcoxon, Holm, 5000 bootstrap, TOST. Guards: 1500 MB free,
  4 h. Convergence: r_dipole 6→8 Å and CCE 2→3 on 8 pairs (tol ln 1.05).
- Result (SYNTHETIC, `reports/g08d_exact_count_geometry.json`, 384 s): on the preregistered time grid all
  hypotheses replicated (confirmation ratios H1 1.52, H2 1.62, H3 1.19, E1 1.33; CCE robustness PASS, |Δln| ≤ 0.005).
  Post-hoc check: the grid under-samples ¹³C ESEEM revivals (T_L = 3.11 µs at 300 G), inflating fitted T2. Re-estimated
  on revival-sampled grids (2·T_L) in two fresh seed sets (60 pairs each): only **H2 survives** (1.113 [1.069, 1.167]
  and 1.173 [1.117, 1.233]); H1 1.05/1.10 (below 10%), H3 1.05/1.05 (equivalent within 10%).
- Verdict: a modest core-depletion gain (≈11–17%) at 1.1% ¹³C, R=15 Å, is supported but only by a post-hoc
  re-analysis. It needs a fresh preregistered revival-sampled confirmation before it can count as confirmed.
  The previous wrong-frame run is kept as `artifacts/g08d/g08d_v1_frame_bug_superseded.json`.
- Status: passed with caveat (post-hoc robustness check).

## T-G06DR2 / T-G06H: hyperfine convergence, g-tensor readiness, hyperfine–phonon derivatives (P0)
- Preregistration (`g06h.PREREG`): cutoffs 45/60/75 Ry; tolerances 14N 0.05 MHz, ¹³C 1 MHz or 1%; central differences
  on symmetrized C3v core modes m0 (A1, N) and m3 (A1, C) at ΔQ = 0.05 and 0.10 Å√amu, m1 (E) at 0.05; linearity 10%;
  g-tensor with a 5400 s timeout; per-job timeout 4800 s; resumable WSL driver with a 2500 MB memory guard.
- Result so far (SYNTHETIC, scaled by 1/(2S)): 45/60/75 Ry 14N A_iso −2.305/−2.302/−2.307 MHz; ¹³C shell-1 A_iso
  126.00/125.95/125.95 MHz; dipolar major 54.24/54.25/54.19 MHz → G06DR2 cutoff convergence **PASS**
  (Δ60→75: 0.005, 0.005, 0.057 MHz).
- T-G06H result (SYNTHETIC, `reports/g06dr2_g06h_hyperfine_phonon.json`; units MHz/(Å√amu)): all 5 central-difference pairs
  complete (wall 144–217 s per SCF or hyperfine job).
  - m0 (A1, 98% N, 654 cm⁻¹): dA_iso(¹⁴N)/dQ = −2.315, dA_iso(¹³C, each of 3)/dQ = −10.92; linearity 0.007% / 0.010%;
    zero-point ¹⁴N modulation 0.37 MHz.
  - m3 (A1, C breathing, 712 cm⁻¹): dA_iso(¹³C)/dQ = +90.04 (equal on all three), ¹⁴N −0.071; linearity 0.31% / 0.03%.
  - m1 (E, 663 cm⁻¹): ¹³C derivatives +5.0 / −85.8 / +80.8 (sum ≈ 0, equivalence broken at first order as E symmetry
    requires); ¹⁴N ≈ 0. C3v selection rules PASS for all three modes.
- g-tensor: the first run crashed while printing (a 6th missing-comma FORMAT bug, `suscept_crystal.f90:337`). Patched with
  `scripts/patch_gipaw_suscept_format.sh`; the patched gipaw.x reproduces the official KCl:O2⁻ g-tensor test (diagonal
  257.0/4318.8/99436.8 vs reference 241.0/4327.4/98139.9 ppm). The NV run then completed (restart from its checkpoint):
  Δg principal 4311 (×2) and 6831 ppm. This is about an order of magnitude larger than the near-free-electron NV⁻ g, and
  the GIPAW g-tensor formalism targets S=1/2, so the value is reported as **NOT_PHYSICALLY_VALIDATED** (readiness: executed).
- The g06dr parser now accepts qe-gipaw 7.6's `Delta_g total` label (it previously required a space and parsed nothing).
  `dvc status` therefore lists the historical `g06dr` stage as changed; it was not re-executed.

## T-G06FR2: independent coherence prediction (P1)
- Hypothesis: the measured 0.3% ¹³C single-NV T2 = 1.8 ± 0.1 ms (EXTERNAL, VAL-COHERENCE-T2-ISO-REF; not fitted)
  lies inside the 90% predictive interval of bath-only CCE T2 combined exactly with T1 = 5.27 ms (MODEL_ASSUMPTION).
- Method: 200 exact-count realizations, CCE-2, B=300 G ∥ NV axis, revival-sampled grid, exact composition
  (t/T2b)^n + t/2T1 = 1; subset CCE 2→3 and r_bath 48→60 Å.
- Result (SYNTHETIC): convergence PASS (+2.9%, −4.2%); PI90 = [1.97, 4.03] ms, measurement at the 3rd percentile →
  **INCONSISTENT**. Exact composition vs rate addition: 2.86 vs 2.57 ms (geomean). Missing P1/surface noise remains
  the most likely gap (G06FR). Status: failed prediction, reported.

## T-G05DR5: resource-efficient open-system convergence (P1)
- Method: deterministic matrix-free GKSL streaming RK4 (no MCWF noise) on the (M, N_ph) frontier; fingerprinted
  cache; memory ≤ 40% of available; projected time ≤ 7200 s per point; RK4 substep 10 vs 20 check.
- Result so far: [4,4] reproduces G05DR4 exactly (p_e 0.29248); [5,4] p_e 0.28041 → Δ = 0.01207 > 0.01, so the
  G05DR4 MCWF finding (0.01141) is confirmed deterministically. [6,4] p_e 0.27813 (Δ from [5,4] 0.0023) and [5,5]
  (Δ 0.0005) both pass; RK4 substep 10 vs 20 differ by 1.3×10⁻⁹; MCWF [5,4] agrees (z = 0.38). The preregistered
  all-pairs gate stays **UNRESOLVED** (because [4,4] is under-resolved), but the frontier closes at [5,4] on the one-step
  M+1 / N_ph+1 criterion (two-step confirmation not run). Runtime 2695 s, RSS ≤ 230 MB.

## T-Q01: electron–nuclear register (P2)
- Register: NV electron (ms 0/−1) ⊗ ¹⁴N (I=1) ⊗ one ¹³C (GIPAW atom 5: A∥ −9.27 MHz, A⊥ 0.83 MHz, scaled), B=0.05 T ∥ NV.
- Checks: Hermiticity, nuclear frequencies vs exact diagonalization, ESR lines of reduced vs full lab-frame model.
- Result: all PASS except Q01_3 (secular reduced model is off by 64 kHz > 50 kHz tolerance, reported as FAIL);
  the all-order dressed model (Q01_3b) agrees to 3×10⁻⁶ Hz and is used downstream.

## T-Q02: gates, entanglement and fidelity (P2)
- Gate: nuclear-controlled CNOT on the electron by one square MW π pulse with the synchronization condition
  Ω_k = Δ/√(4k²−1) (Δ = 9.319 MHz). Noise: quasi-static detuning σ = √2/(2π T2*), T2* now computed here in the NV
  frame (PyCCE CCE-2 FID, 20 seeds): natural 2.14 µs (p5–p95 0.74–5.33), 0.3% 6.60 µs. The C12-affected G06F values
  (1.24, 5.80 µs) are kept only for comparison.
- Result (SYNTHETIC): noise-free F = 0.99661 (k=4, Ω = 1.17 MHz); natural 0.99589, 0.3% 0.99628 (Ω = 5.38 MHz, k=1);
  Bell fidelity 0.9966, concurrence 0.9968; leakage 7.6×10⁻⁵; unpolarized ¹⁴N average fidelity 0.60 → ¹⁴N
  polarization is required. Concurrence is computed from a two-qubit density matrix (an entanglement measure), not
  from a mode-weight metric.

## T-Q03: geometry-aware storage (P2)
- Hypothesis H1: at matched gate speed (same A⊥ bin, ±10%), choosing the lattice site changes memory robustness to
  electron resets (N_1/e, best/worst site) by more than 10× in every populated bin (≥3 bins).
- Method: exact exponential-dwell reset channel (validated by Monte Carlo, PASS); phase-only formula reported as
  FAIL_TILT_DEPOLARIZATION_NEGLECTED. Depletion trade-off: max A⊥ (gate speed) subject to N_1/e ≥ 100 or 1000.
- Result: H1 **NOT_SUPPORTED**: best/worst ratios 41.5, 700, 285, 148, 23 and 4.5 from weak to strong A⊥; the
  strongest-coupling bin falls below 10. Trade-off at τ=1 µs,
  N_1/e ≥ 1000: max A⊥ 28.95 kHz (no depletion), 23.30 (R=10 Å), 8.74 (15 Å), 3.71 kHz (20 Å).

## T-G10A: diamond NV vs 4H-SiC divacancy (P2)
- Arms (exact counts, 40 seeds each, seed 9 000 000+): D_nat (1.1% ¹³C), D_equal (diamond at the SiC total
  nuclear-spin density), S_nat (4.685% ²⁹Si + 1.07% ¹³C), S_Si, S_C. Matched B = 0.1 T ∥ defect axis, CCE-2,
  r_bath 40 Å, r_dipole 8 Å, exclusion 2.2 Å, Hahn echo.
- H1: T2(S_nat)/T2(D_equal) > 1.10, Welch p < 0.05. H2: S_nat within ±25% of the EXTERNAL held-out 1.3 ms
  (Seo et al., Nat. Commun. 7, 12935 (2016), DOI 10.1038/ncomms12935; abstract value, not fitted).
  H3: 1/T2(S_nat) within 20% of 1/T2(S_Si)+1/T2(S_C). Gate: H1 + convergence.
- Result (SYNTHETIC, `reports/g10a_diamond_vs_sic.json`): convergence PASS (≤0.9%); H1 SUPPORTED (1.62, p=0.003);
  H2 **INCONSISTENT** (0.91 vs 1.3 ms, −30%); H3 NOT_SUPPORTED (−23%). At natural abundance S/D = 1.15, p = 0.37
  (no significant difference).
- Interpretation: the binary-crystal + gyromagnetic advantage appears only against a hypothetical density-matched
  diamond; the SiC bath model under-predicts the held-out measurement, so no practical SiC superiority claim is made.
- Limitations: point-dipole electron spin; hh/kk not distinguished; no paramagnetic bath or T1; one field.

## Reproduce
```
python -m genlc.run --params params.yaml --stage audit05   # then g08d, g06h, g06fr2, g05dr5, q01, q02, q03, g10a
python -m unittest discover -s tests -v
```
