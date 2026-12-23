# AUDIT06 → DOC05: predictive physics and GENLC-QPU work package

Branch `genlc-predictive-physics-quantum-processor`, created from `genlc-next-quantum-materials-information` at
`1ca9609`. The previous branch and its evidence are kept unchanged.

**Compute.** All runs were CPU-only on the local laptop. QE 7.6 and qe-gipaw 7.6 ran in WSL2 Ubuntu (isolated build).
The RTX 4050 was benchmarked for the GENLC-QPU propagator (Q05_5) and not adopted.

**Running a stage.** Every stage is `python -m genlc.run --params params.yaml --stage <id>`, and each has a DVC stage
in `dvc.yaml`. A stage's code dependencies are the transitive import closure of its module (`genlc.dvc_deps`). Locks
were written by `dvc repro -s` and never by hand.

**Labels.**
- **SYNTHETIC**: this project's simulation output.
- **EXTERNAL**: a published measurement, frozen in `data/experimental`.
- **MODEL_ASSUMPTION**: an input we chose.
- **POST_HOC**: an analysis not in the preregistration.

**Gate statuses** are PASS, FAIL, PARTIAL, INCONCLUSIVE and RESOURCE_LIMITED. Some stages use more specific
preregistered verdicts: CONSISTENT / INCONSISTENT, SUPPORTED / NOT_SUPPORTED, EQUIVALENT, UNRESOLVED and REPORTED.

**Execution order.** P0 came first (T-AUDIT06, with the `p0_gate`). After it: G08E (frozen), G06HR, G06FR3, G06I,
G05DR6, Q04 → Q05 → Q06, G09B, ENG04 and DOC05.

**Preregistration.** Each preregistration is the `PREREG` dict of its module, committed before the stage's first
standard realization. The G06HR prereg is in commit `d6dbf48`. AUDIT06 and the frozen G08E prereg
(`research/experiments/G08E_PREREG.json`, with the SHA-256 of the prereg and the module) are in `3ba7d95`. No
threshold was relaxed. The few additions made after a smoke run are disclosed in the gate itself (Q06_1b, Q04 sync
design).

---

## T-AUDIT06: scientific implementation audit (P0)
- **Question.** Do the earlier stages compute what their reports claim? Areas checked: the PyCCE convention, tensor
  validation, the degenerate-mode basis, the G07C key fix, statistical acceptance, the g-tensor rule, reproducibility,
  frozen data and report interfaces.
- **Output.** `reports/audit06_corrections.json` (`genlc.audit06`). Overall: **PASS_WITH_CORRECTIONS**, P0 gate
  **PASS**.
- **Checks.**
  - **A06-01 PASS.** PyCCE `timespace` is the total time ($\tau = t/2$), and A is given in kHz (×2π internally). This
    matches the exact single-¹³C ESEEM formula to $1.8\times10^{-15}$ RMS.
  - **A06-02 PASS.** GIPAW tensors are C3v-covariant to ≤ $1.4\times10^{-5}$ MHz, and the 1/(2S) scaling ratio is 0.5.
  - **A06-03 CORRECTED_FORWARD.** The G06H m1 vector is an arbitrary member of the 2-D E subspace (splitting
    $2.3\times10^{-13}$ cm⁻¹), so per-atom E derivatives depend on the basis. Fixed forward by G06HR: a partner
    prediction plus basis-invariant norms.
  - **A06-04 CORRECTED_FORWARD.** `g07c.py` still read a non-existent phonon key; AUDIT05 C1 had fixed only the ledger.
    The code now reads `phonons.best_summary.optical_gamma_mean_cm_inv` (1291.46 cm⁻¹).
  - **A06-05 FLAGGED_REQUIRES_RUN.**
    - The G06FR2 percentile binomial CI95 [1.41, 6.38]% straddles 5%. This is resolved by G06FR3, which uses n = 1000.
    - G10A Bonferroni p = 0.0085 PASS.
    - G05DR5's one-step frontier reading is secondary, not a pass.
  - **A06-06 PASS.** A static scan finds no predictive use of the S=1 GIPAW g-tensor. This is also enforced at run time
    by `genlc.guards.assert_no_gtensor`.
  - **A06-07 CORRECTED_FORWARD.**
    - 26 historical stages depend on all of `src/genlc`, and 15 are missing from `dvc.lock`.
    - New stages use import-closure deps (ENG04_1).
    - Checkpoints are now keyed by a settings fingerprint (`genlc.resources.FingerprintedCheckpoint`).
  - **A06-08 PASS.** Frozen data is intact.
  - **A06-09.** The report-interface scan passed at commit time (43 chains). On the re-run, after Q04 was added, it
    flagged a real key mismatch: `q04.py` read `t2star_inputs_s["natural_1.1pct"]`, but the stored key is
    `natural_1p1pct`. The fallback had silently picked the first entry, which happens to be the intended one, so the
    numbers are unchanged. The key was fixed forward and Q04 was re-run under DVC.

## T-G08E: preregistered revival-sampled geometry confirmation (frozen)
- **Hypotheses.** All compare a depleted ¹³C core of radius R with a uniform bath that has exactly the same ¹³C count:
  - H2E (PRIMARY): 1.1% ¹³C, R = 15 Å.
  - H1E: 1.1%, R = 10 Å.
  - H3E: 0.3%, R = 15 Å.
  - E2E (exploratory): 1.1%, R = 20 Å.
- **Design.**
  - n = 300 pairs, with seeds 12e6+k.
  - PyCCE CCE-2 in the NV frame, B = 300 G ∥ NV, Hahn-echo sampled at $m\cdot 2T_L$.
  - Primary rule: Holm p < 0.05, ratio > 1.10 and CI95 lower bound > 1. Secondary margin rule: CI lower bound > 1.10.
  - Equivalence: TOST at ±10%.
  - Robustness: CCE-3 and a larger dipole cut-off, on seeds 13e6.
  - Guards: 7200 s; free memory ≥ 1500 MB.
- **Freeze.** The prereg and module SHA-256 were committed in `3ba7d95` before any standard realization.
  `verify_freeze` = PASS at run time.
- **Results** (`reports/g08e_revival_geometry_confirmation.json`, SYNTHETIC):

| Hyp. | ¹³C | R (Å) | n | ratio (geo-mean) | CI95 | Holm p | verdict |
|---|---|---|---|---|---|---|---|
| **H2E** | 1.1% | 15 | 300 | **1.143** | [1.123, 1.164] | 4.4e-37 | **SUPERIORITY_SUPPORTED** (margin rule also met) |
| H1E | 1.1% | 10 | 300 | 1.056 | [1.043, 1.070] | — | EQUIVALENT_WITHIN_10PCT (superiority not supported) |
| H3E | 0.3% | 15 | 300 | 1.030 | [1.015, 1.045] | — | EQUIVALENT_WITHIN_10PCT (superiority not supported) |
| E2E | 1.1% | 20 | — | 1.316 | — | — | exploratory only |

  - Uniform T2: 0.868 ms at 1.1% and 3.47 ms at 0.3%.
  - Robustness: the worst Δln is 0.0146 → PASS.
  - There were 0 fit fallbacks, and counts were matched exactly in every pair.
  - Gate summary: G08E_0, _1, _2, _3 and _5 are PASS. G08E_4 (secondary superiority) is **FAIL**: both H1E and H3E
    are equivalent within 10%.
- **Interruption (disclosed).** The memory guard stopped the first standard run (RESOURCE_LIMITED_MEMORY, about 1.6 GB
  free). It was resumed from fingerprinted checkpoints to the preregistered n = 300. Interim numbers were printed, but
  no design choice changed.
- **Not claimed.** No fabricated sample is claimed, and there is no device claim. The model has a ¹³C bath only, with
  a sharp core (MODEL_ASSUMPTION).

## T-G06HR: hyperfine tensor derivatives (E-mode partner, cutoff, linearity)
- **Prereg** (`d6dbf48`). The QE jobs are:
  - m2b ±0.05, 45 Ry: the partner E vector, orthogonal to the G06H m1 vector.
  - m1 ±0.10, 45 Ry: linearity.
  - m0 and m3 ±0.05, 60 Ry: cutoff check.

  Tolerances:
  - Partner: 1.0 MHz/(Å√amu) absolute or 5% relative.
  - Cutoff: 1.0 / 5% for ¹³C and 0.10 / 5% for ¹⁴N.
  - Linearity: 10%.
- **G06HR_1 PASS** (5 pairs from G06H reused). **G06HR_2 PASS.**
  - The symmetry-predicted m2b derivative matches DFT to 0.016 MHz/(Å√amu).
  - Iso derivatives, predicted versus DFT: 96.135/−43.731/−52.418 versus 96.120/−43.745/−52.429 MHz/(Å√amu).
  - The basis-invariant E norm is about 28180 per first-shell C.
- **G06HR_3 PASS and G06HR_4 PASS:** see the Results update at the end of this file.

## T-G06I: spin–phonon relaxation
- **Output.** `reports/g06i_spin_phonon_relaxation.json`. Inputs come from G06G/G06H.
- **Gates.**
  - **G06I_1 PASS.** Detailed balance is exact.
  - **G06I_2 INCONSISTENT.** First-order-coupling Raman (Van Vleck, $g_2 = g_E^2/f_{\rm loc}$) gives
    T1(300 K) = $2.8\times10^7$ s against the EXTERNAL 5.27 ms, a factor of $5.3\times10^9$. A quadratic coupling of
    about 2.9 GHz/(Å√amu)² would be needed. This is a documented model gap.
  - **G06I_3 CONSISTENT** (z = −0.75). It checks against a CALIBRATION record, not independent evidence.
  - **G06I_4 PASS.** The telegraph flip probability per visit, $\sin^2\theta/2$, matches Monte-Carlo to 1.07%.
  - **G06I_5 PASS.** Electron-T1-mediated depolarization dominates nuclear relaxation at 300 K.

## T-G06FR3: physical-noise coherence prediction
- **Model.** The noise channels are the ¹³C bath (CCE-2, NV frame), T1 = 5.27 ms (EXTERNAL) and P1 via the EXTERNAL
  160 µs·ppm scaling.
- **B1** (0.3% ¹³C, n = 1000; [P1] bound 5.7e-5 ppm):
  - PI90 is [1.847, 4.008] ms, against a measurement of 1.8 ± 0.1 ms.
  - The measurement sits at the 4.3rd percentile, with CI95 [3.2, 5.7]%.
  - **G06FR3_2 CONSISTENT_MARGINAL**: the CI contains the 5% boundary.
  - The median gap is +58.5%.
- **B2** (1.1%, n = 300) is CONDITIONAL on [P1], which the source sample does not document:
  - 0 ppm: INCONSISTENT.
  - 0.01 ppm: INCONSISTENT.
  - 0.1 ppm: CONSISTENT.
- **G06FR3_4 FAIL.** At the documented bound, P1 shifts B1 by −0.06%. The added noise channels do not change the
  verdict; the B1 tension comes from the ¹³C bath tail.
- **Sensitivity.** Tilt (2°, 5°) and field (100, 1000 G) effects are negligible.
- **Checkpoint.** 1460 valid fingerprinted records.

## T-G05DR6: two-dimensional basis refinement
- **Prereg.** The points are [4,4], [5,4], [6,4], [7,4], [5,5], [5,6] and [6,5], with tol 0.01 (unchanged since
  G05B). The per-point budget is 7200 s and 40% of RAM, and it was not raised.
  - Cached G05DR5 points are reused only on an exact fingerprint match. They are copied read-only into
    `artifacts/g05dr6/cache`.
  - The first parallel attempt at [5,6] and [6,5] was RESOURCE_LIMITED: projected 7840 s and 8581 s under CPU
    contention. Both were re-run sequentially within the same budget.
- **Results:** gates 1–4 PASS, the historical gate stays UNRESOLVED and one point overran its budget (disclosed); see the Results update at the end of this file.

## T-Q04: universal control
- **Gates.**
  - **Q04_1 PASS.** The Lie closure dimension is 15 = dim su(4); local drives alone give 6.
  - **Q04_2 FAIL.** The GRAPE hold-out mean fidelity is 0.99899, below the 0.999 target. It still exceeds CORPSE
    (0.99804), BB1 (0.98278) and square (0.97828). Conditions: 2% amplitude error and a disjoint hold-out ensemble
    (n = 4000, seed 41e6).
  - **Q04_3 PASS.** Train 0.99903 versus hold-out 0.99899.
  - **Q04_4 PASS.** The ¹³C RF π/2 gate has fidelity 0.99968.
  - **Q04_5 FAIL.** 14N initialization reaches P(m_I = 0) = 0.929, below the 0.95 target. A POST_HOC synchronized
    design reaches 0.954 (CNOT estimate 0.969); it is not confirmatory and needs a new prereg.

## T-Q05: GENLC-QPU register
- **Gates.**
  - **Q05_1 PASS.** The register matches QuTiP to $1.2\times10^{-9}$.
  - **Q05_2 PASS.** Hermiticity and trace.
  - **Q05_3 PASS.** DD gate fidelities are 0.9953, 0.99992 and 0.99972.
  - **Q05_3b FAIL.** The maximum spectator entangling error is 0.138, against a threshold of 0.01.
  - **Q05_4 REPORTED.** The GHZ-type circuit has F = 0.970 noise-free and 0.527 with electron dephasing during the
    1.8 ms gates.
  - **Q05_5 CPU_RETAINED.** The GPU speedup is 1.39–1.41× at dim 256/512, below the 1.5× adoption threshold.

## T-Q06: register geometry optimization
- 160 training triples (seed 60e6) were evaluated, against 60 disjoint baseline triples (seed 61e6).
- **Gates.**
  - **Q06_1 FAIL.** The F ratio is 1.044, below the 1.10 target (best 0.9435 versus a baseline median of 0.904).
  - **Q06_1b FAIL** (added after the smoke run, disclosed). The infidelity-reduction factor is 1.70, below 2.
  - **Q06_2 PASS.** Hold-out with nn couplings: 0.94353 versus train 0.94345.
  - **Q06_3 PASS.** min N_1/e = 137.
  - **Q06_4 REPORTED.** The depleted core raises F from 0.926 to 0.943. This goes only through the T2_DD scaling, a
    MODEL_ASSUMPTION.

## T-G09B: evidence-linked engineering proposals
- **Output.** 8 proposals in `reports/g09b_engineering_proposals.json`, each with readiness computed from the gate
  statuses it cites:
  - READY_FOR_EXPERIMENT_DESIGN: P1 (depleted core at 1.1%).
  - NOT_SUPPORTED_AS_INTERVENTION: P2 (no depletion at 0.3%).
  - MODEL_GAP_DOCUMENTED: P7 (phonon T1).
  - NEEDS_MODEL_WORK: P3 (P1 characterisation), P4 (robust pulses), P5 (14N init), P6 (spectator-aware gates) and P8
    (binary hosts).
- **Gates.** G09B_1–4 are PASS: traceability, no g-tensor, no novelty or superiority language, and falsifiable.

## T-ENG04: engineering
- Gates ENG04_1–5 are in `reports/eng04_engineering.json`:
  - import-closure DVC deps;
  - fingerprinted checkpoints;
  - resource guards;
  - GPU only after a benchmark;
  - lock coverage, with legacy gaps listed.
- 21 new unit tests are in `tests/test_audit06_package.py`.

## Limitations
- PBE GIPAW, 63-atom cell.
- The ¹³C bath is a point-dipole CCE-2 model, with a sharp depletion core.
- P1 enters through an EXTERNAL scaling law, not a CCE bath.
- Register gates use ideal π pulses with electron dephasing only.
- No hardware fidelity or device superiority is claimed.

---

## Results update (completed after the long DFT and solver jobs, 2026-12-21/22)

### T-G06HR gates 3–4 (`reports/g06hr_tensor_derivatives.json`, SYNTHETIC, PBE PAW)
- **G06HR_3 PASS (cutoff 45 → 60 Ry).**
  - m0: the ¹⁴N dA_iso/dQ is −2.315 → −2.305 (max tensor diff 0.010, limit 0.116). First-shell ¹³C is −10.923 → −10.917
    (max 0.008, limit 1.0).
  - m3: first-shell ¹³C is 90.040 → 89.996 (max 0.052, limit 1.0). ¹⁴N max diff is 0.005. All in MHz/(Å√amu).
- **G06HR_4 PASS (E-mode linearity, dq 0.05 vs 0.10).** First-shell ¹³C dA_iso: 5.018/5.020, −85.765/−85.656 and
  80.754/80.668. The maximum relative difference is 0.13%, against the 10% limit.
- Campaign: 16 QE jobs. SCF/HF wall times were 221–2135 s; the 60 Ry jobs ran slowly under CPU contention.

### T-G05DR6 (`reports/g05dr6_2d_refinement.json`, SYNTHETIC, dimensionless G04–G05 model)
| point | p_e (time-mean) | wall time (s) |
|---|---|---|
| [4,4] | 0.29248 | 75 (cached) |
| [5,4] | 0.28041 | 328 (cached) |
| [6,4] | 0.27813 | 897 (cached) |
| [7,4] | 0.27815 | 4717 |
| [5,5] | 0.27993 | 1201 (cached) |
| [5,6] | 0.27966 | **9178** |
| [6,5] | 0.27783 | 3911 |

- **G05DR6_1 PASS (M direction).** Δ1 is 0.00228 and Δ2 is 1.8e-5, so r = 0.008 and the tail is 1.5e-7.
- **G05DR6_2 PASS (N_ph direction).** Δ1 is 0.00048 and Δ2 is 0.00027, so r = 0.58 and the tail is 3.7e-4.
- **G05DR6_3 PASS.** |p[6,5] − p[5,4]| = 0.0026.
- **G05DR6_4 PASS.** The 2-D truncation-error bound at [5,4] is 0.0033, within tol 0.01.
- **G05DR6_5 UNRESOLVED.** This is the historical all-pairs gate, unchanged: [4,4] → [5,4] Δ is 0.01207.
- **G05DR6_0 BUDGET_EXCEEDED_DISCLOSED.**
  - [5,6] ran 9178 s, over the preregistered 7200 s per-point budget. The guard is a start-time projection and cannot
    stop a running point, and the run shared the CPU with the QE campaign.
  - The value is kept because the solver is deterministic. The budget was not raised.
  - The first parallel attempts at [5,6] and [6,5] were refused by the projection guard (RESOURCE_LIMITED).
- **Reading.** The basis is converged at [5,4] in both directions on the preregistered two-step criterion. [4,4] remains
  under-resolved.

### T-ENG04 (`reports/eng04_engineering.json`)
- **ENG04_1 PASS:** all 10 new stages declare their import closure.
- **ENG04_2 PASS:** checkpoints are fingerprinted.
- **ENG04_3 PARTIAL:** the G05DR6 guard did not prevent the [5,6] overrun.
- **ENG04_4 PASS:** CPU retained.
- **ENG04_5 PASS:** all new stages are in `dvc.lock`. The 15 legacy stages without locks are listed in the report.

