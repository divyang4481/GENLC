# GENLC — Geometric Electron–Nucleus–Lattice Coupling

[![Lightweight CI](https://img.shields.io/badge/CI-lightweight--smoke-0f766e.svg)](.github/workflows/ci.yml)
[![Scope](https://img.shields.io/badge/scope-nonradioactive%20condensed--matter-1d4ed8.svg)](docs/theory/00_physical_foundations.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

> **Scientific scope statement:** GENLC is a reproducible computational condensed-matter and quantum physics platform studying nonradioactive **electronic structure, electron spin, nuclear spin, and lattice vibration (phonon)** models. It does **not** investigate internal nuclear excitation, strong-force energy extraction, or nuclear binding-energy engineering, and it makes **no unverified claim** of a new material or novel physical effect.

---

## 1. What GENLC Is

**GENLC (Geometric Electron–Nucleus–Lattice Coupling)** investigates how crystal geometry, defects, isotopic composition, and local vibrational environments influence coupled electron–nuclear-spin dynamics, coherence, and quantum sensing observables. The platform integrates:

- **First-principles electronic structure & phonons:** live **Quantum ESPRESSO v7.6** (PBE, PAW) and **Phonopy 2.21.2** pipelines.
- **Physical spin–hyperfine reference models:** SI-unit diamond $\text{NV}^-$ $^3A_2$ Hamiltonians with full $3\times 3$ bond-frame $^{13}\text{C}$ hyperfine tensors.
- **Scalable open-system quantum solvers:** sparse symmetry-sector diagonalization, matrix-free Lindblad propagation, and Monte Carlo wave-function (MCWF) quantum trajectories.
- **Strict scientific provenance:** preregistered tolerances, non-circular validation splits (`1σ`), negative/unresolved result reporting, DVC pipelines, and synchronized multi-agent research memory.

![GENLC Multiscale Architecture](docs/assets/svg/genlc_architecture.svg)

---

## 2. Scientific Motivation

Solid-state spin qubits (such as diamond $\text{NV}^-$) operate at room temperature inside crystalline hosts whose lattice vibrations, strain fields, and nuclear-spin baths both enable control and limit coherence ($T_1, T_2, T_2^*$). Building a quantitatively auditable bridge from **atomic coordinates → DFT/phonons → coupled spin Hamiltonians → open quantum dynamics → sensing protocols** allows hypotheses about geometry and coherence to be tested and falsified rigorously against conventional baselines.

---

## 3. Original and Refined Hypotheses

- **Original Working Hypothesis (GHQM):** Engineered material geometry can modify collective correlations across electronic spin, nuclear spin, and vibrational degrees of freedom.
- **Refined Spectral Hypothesis (post-G05C):** Because matched-control abstract lattice studies showed topology descriptors add negligible predictive power beyond bath variance and LDOS ($\Delta R^2_{\text{LOGO-CV}} = -0.0016$), the refined testable question is:
  > *Can real crystal geometry, defect arrangement, and isotopic configuration be engineered to reshape the local spectral environment $J(\omega) = \sum_k |g_k|^2 \delta(\omega - \omega_k)$ so that spin coherence or sensing sensitivity reproducibly improves over matched-parameter conventional designs?*
- **Null Hypothesis ($H_0$):** Apparent differences are explained by effective subsystem parameters ($\omega_{\text{eff}}, G_e, G_n, \sigma_{\text{bath}}$), ordinary hybridization, finite-size/boundary roles, or numerical truncation artifacts.

See [research/HYPOTHESIS.md](research/HYPOTHESIS.md) and [research/EVIDENCE_MATRIX.md](research/EVIDENCE_MATRIX.md).

---

## 4. Degrees of Freedom & Energy Scales

Electromagnetic spin–lattice interactions span **neV to eV**, roughly **7 to 15 orders of magnitude below** MeV nuclear binding energies (see [Chapter 00](docs/theory/00_physical_foundations.md)):

- **Electron spin & orbital states ($\sim \mu\text{eV} - \text{eV}$):** diamond band gap `5.47 eV`, $\text{NV}^-$ ZFS $D_{\text{gs}} = 2.870\text{ GHz}$ (`11.9 μeV`).
- **Lattice vibrations / phonons ($\sim \text{meV}$):** optical $\Gamma$ triplet `1332.5 cm⁻¹` (`165 meV`), local Orbach mode $\Delta = 73(4)\text{ meV}$.
- **Nuclear spins ($\sim \text{neV} - \mu\text{eV}$):** $^{14}\text{N}$ $A_\parallel = -2.14\text{ MHz}$, first-shell $^{13}\text{C}$ projection `~129 MHz` (`0.54 μeV`).

![Condensed-Matter vs Nuclear Energy Scales](docs/assets/svg/energy_scales.svg)

---

## 5. Geometry vs Topology vs Spectral Properties

In **G03–G05C**, matching the bath coupling variance $\sigma_{\text{bath}}$ and local density of states collapsed apparent topological differences across `line`, `ring`, `square`, `torus`, `honeycomb`, `kagome`, and degree-regular random graphs (paired TOST equivalence within `±5%`, $p_{\text{TOST}} \le 0.0021$). Moreover, **G06B** demonstrated quantitatively that a 1-DOF/site unweighted graph Laplacian $L = \mathcal{D} - A$ cannot substitute for a 3-DOF/atom mass-weighted tensorial dynamical matrix $D(\mathbf{q})$ (`long-range/NN force-constant ratio = 0.404` in diamond).

---

## 6. Multiscale Mathematical Architecture

$$
H = H_e + H_n + H_p + H_{en} + H_{ep} + H_{np}, \qquad
\Phi_{i\alpha,j\beta} = \frac{\partial^2 E_{\text{BO}}}{\partial u_{i\alpha}\partial u_{j\beta}}, \qquad
D(\mathbf{q})\mathbf{e}_{\mathbf{q}\nu} = \omega_{\mathbf{q}\nu}^2 \mathbf{e}_{\mathbf{q}\nu}
$$

$$
\frac{d\rho}{dt} = -\frac{i}{\hbar}[H,\rho] + \sum_k \left(L_k \rho L_k^\dagger - \frac{1}{2}\{L_k^\dagger L_k, \rho\}\right), \qquad
J(\omega) = \sum_k |g_k|^2 \delta(\omega - \omega_k)
$$

Full derivations, units, assumptions, validity limits, and code mappings live in **[docs/theory/00–17](docs/index.md#theory-chapters)**.

---

## 7. Computational Research Workflow

```mermaid
flowchart TD
    A["Physical Material Geometry (ASE / Crystal)"] --> B["Quantum ESPRESSO DFT (pw.x / dos.x)"]
    B --> C["Electronic States, Bands & DOS"]
    B --> D["Hellmann-Feynman Atomic Forces"]
    D --> E["Phonopy Force Constants Phi_ij"]
    E --> F["Dynamical Matrix D(q) & Phonon Modes"]
    C --> G["Effective Spin Hamiltonian (S=1, I_N, 13C)"]
    F --> H["Local Vibrational Modes & LDOS"]
    G --> I["Physical Coupling Model (H_en, H_ep, H_np)"]
    H --> I
    I --> J["GENLC Open-System Solver (Matrix-Free / MCWF)"]
    J --> K["Coherence, Relaxation & Sensing Response"]
    K --> L{"Independent Validation (1-sigma)"}
    L -->|"PASS"| M["Material Inverse Design (G08)"]
    L -->|"FAIL / UNRESOLVED / DATA_UNAVAILABLE"| N["Model & Numerical Refinement"]
    N --> B
```

---

## 8. Key Verified Numerical Results

| Area | Observable | GENLC Result | Benchmark / Target | Status & Report |
|---|---|---|---|---|
| **G06B-R DFT cutoff** | `ecutwfc` `40→120 Ry` | Selected **`90 Ry`**, last diff `0.116 meV/at`; `ecutrho` `0.007 meV/at` | `≤ 1.0 meV/at` (2 consec.) | **PASS** [`g06br_convergence.json`](reports/g06br_convergence.json) |
| **G06B-R k-mesh** | `4×4×4 → 14×14×14` | Selected **`12×12×12`**, last diff `0.004 meV/at` | `≤ 1.0 meV/at` (2 consec.) | **PASS** [`g06br_convergence.json`](reports/g06br_convergence.json) |
| **G06B-R EOS** | $a_0$, $B_0$ (Birch–Murnaghan) | **`3.5730 Å`** (`+0.17%`), **`434.0 GPa`** (`-1.81%`) | `3.567 Å`, `442.0 GPa` | **PASS** [`g06br_convergence.json`](reports/g06br_convergence.json) |
| **G06B-R bands & DOS** | PBE KS indirect gap, `dos.x` | **`4.137 eV`** (exp QP `5.47 eV`), DOS `780 pts` | Systematic PBE underestimate | **PASS** [`g06br_convergence.json`](reports/g06br_convergence.json) |
| **G06B-R phonons** | 54-atom `3×3×3` Γ optical | **`1291.46 cm⁻¹`** (`-3.08%`), raw/sym ASR `4.1e-14 eV/Å²` | `1332.5 cm⁻¹` (`≤ 4%`) | **PASS** [`g06br_convergence.json`](reports/g06br_convergence.json) |
| **G06A-R $^{13}\text{C}$** | Bond-frame 3×3 NV axial proj. | **`131.35 ± 1.25 MHz`** (`z=0.78`) | `129 ± 3 MHz` (Smeltzer 2011) | **PASS** [`g06ar_validation.json`](reports/g06ar_validation.json) |
| **G06A-R $^{14}\text{N}$** | Quadrupole GSLAC shift | **`-0.16 mT`** (`z=0.33`) | `-0.17 ± 0.03 mT` | **PASS** [`g06ar_validation.json`](reports/g06ar_validation.json) |
| **G06A-R sensing** | AC Hahn-echo (simulated shot-noise) | **`7.31 nT/√Hz`** (`T₂=1.8 ms` input) | `4.0 ± 1.0 nT/√Hz` (measured) | **PASS** [`g06ar_validation.json`](reports/g06ar_validation.json) |
| **G05D solver** | Matrix-free RK45 / Arnoldi vs QuTiP | **`1.14e-9` / `1.46e-9`** (`9.59×` smaller operator) | `< 1e-6` | **PASS** [`g05d_convergence.json`](reports/g05d_convergence.json) |
| **G05D-R bath audit** | Secular Gibbs `‖L(ρ_G)‖_F` | **`~4–5e-16`** across `T ∈ {0.3, 1.0, 2.5}` | `< 1e-10` | **PASS** [`g05dr_joint_convergence.json`](reports/g05dr_joint_convergence.json) |
| **G05D-R2 quadrature** | Direct ODE accumulator vs grid | `0.413466`; `N=481` trapz err **`1.33e-7`**, Simpson **`1.33e-11`** | `≤ 1e-3` | **PASS** [`g05dr2_quantum_closure.json`](reports/g05dr2_quantum_closure.json) |
| **G05D-R2 MCWF (3000 traj)** | `⟨ρ_en⟩` concurrence / `p_e` / `I(e:n)` | **`0.0424`** vs `0.0434`, `p_e` err **`0.00015`** (biased `2.88×`) | `≤ 0.01` | **PASS** [`g05dr2_quantum_closure.json`](reports/g05dr2_quantum_closure.json) |
| **G06C-R NV⁻ ground state** | 63-atom triplet vs singlet | `M_tot=2.00 μ_B`, **`E(S=0)−E(S=1) = +0.5825 eV`** | $S=1$ ground state | **PASS** [`g06cr_defect_results.json`](reports/g06cr_defect_results.json) |
| **G06C-R NV⁻ relaxation** | BFGS (5 steps), exact $C_{3v}$ | **`ΔE = −0.9882 eV`**, `V–N +10.0%`, `V–C +7.9%`, `F_max = 3.1e-4 eV/Å` | Converged $C_{3v}$ | **PASS** [`g06cr_defect_results.json`](reports/g06cr_defect_results.json) |
| **G06C-R NV⁻ spin & levels** | `projwfc.x` / `pp.x` / `45→60 Ry` | `N=0.0026 μ_B`, **`3×C₁=0.5480 μ_B`**; cube `2.0000 μ_B`; `<0.6 meV` shift | Localized $^3A_2$ | **PASS** [`g06cr_defect_results.json`](reports/g06cr_defect_results.json) |
| **G06C-R local modes** | 4-atom partial Hessian (approx.) | `654.3 cm⁻¹` (`98%` N, `PR=0.260`), `−18.2%` N softening | Clamped-host core | **APPROX** [`g06cr_defect_results.json`](reports/g06cr_defect_results.json) |
| **G06B-R2 matched phonons** | `16` vs `54` atom at `60 Ry` | `Γ` diff `0.27 cm⁻¹`, **BZ RMSE `0.810 THz`**; `54`-atom `LR/NN = 0.228` | `< 0.5 THz` BZ | **UNRESOLVED** [`g06br2_phonon_convergence.json`](reports/g06br2_phonon_convergence.json) |
| **G07A literature & splits** | Live CrossRef + SHA-256 freeze | **`41/41`** DOIs resolved, **2 mismatches fixed**, **`0`** leakage | Non-circular splits | **PARTIAL** [`g07a_data_validation.json`](reports/g07a_data_validation.json) |
| **G05D-R3 open closure** | Cross-solver + SHA-256 + adaptive MCWF | Solvers **`< 1e-6`**; `[5,3]→[6,3]`, `[4,4]→[4,5]`, `[5,3]→[5,4]` `CONVERGED`; **`[4,4]→[5,4]` `0.01019`** (`ub=0.01491`) | `|Δ| + 1.96·SEM ≤ 0.01` | **UNRESOLVED** [`g05dr3_quantum_closure.json`](reports/g05dr3_quantum_closure.json) |
| **G06B-R3 phonon DOS** | `q`-mesh `10³→32³` + ASR + scaling | `q=24→32`: `Δmean = 0.00002 THz`, `ΔZPVE = 0.00011 meV/at`; `128`-atom est. `10–18 GB` | `≤ 0.05 THz`, `≤ 0.5 THz` BZ | **RESOURCE_LIMITED** [`g06br3_phonon_convergence.json`](reports/g06br3_phonon_convergence.json) |
| **G06D PyZFS ZFS** | Relaxed 63-at NV⁻ `60 Ry` (GPU exact) | **`D = 2748.43 MHz`** (`−4.24%`), `E = −0.177 MHz`, `0.0005°` vs `[111]`, `45→60 Ry`: `2.22 MHz` | `2870.0 ± 1.0 MHz` (indep.) | **PARTIAL** (`gipaw.x` unavail.) [`g06d_spin_hamiltonian.json`](reports/g06d_spin_hamiltonian.json) |
| **G06E ab initio `∂D/∂Q`** | Central FD (`±ΔQ`) via QE+PyZFS | `m3` ($A_1$): **`−940.62 MHz/(Å√amu)`** (`E/D=0.0018`, `0.15%` lin.); `m1` ($E$): **`578.09`** (`E/D=135.5`) | Linearity `≤ 15%`, $C_{3v}$ rules | **PARTIAL** (`dA/dQ` unavail.) [`g06e_spin_phonon.json`](reports/g06e_spin_phonon.json) |
| **G06F PyCCE+QuTiP** | Real $^{13}\text{C}$ bath CCE-1/2/3 & FID | `CCE-1=5.567→2=0.527→3=0.505 ms`; `1.1%` $T_2=0.492\text{ ms}$ ($T_2^*=1.24\text{ μs}$); `0.3%` `3.54 ms` (`+2T₁=2.65 ms`) | `1.8 ± 0.1 ms` (`0.3%`) | **PARTIAL** [`g06f_quantum_dynamics.json`](reports/g06f_quantum_dynamics.json) |
| **G07B validation** | Expanded non-circular splits | `47/47` CrossRef DOIs resolved; `0` leakage; `BLIND`/`DATA_UNAVAILABLE` isolated | Frozen SHA-256 manifest | **PARTIAL** [`g07b_independent_validation.json`](reports/g07b_independent_validation.json) |
| **G08A inverse design** | 5-layer graph + SciPy Pareto (300 K) | $T_1$ knee at **`0.186%` $^{13}\text{C}$** (`η_AC = 15.4` vs nat. `39.0 nT/√Hz`) | Matched 300 K controls | **SCOPED_BASELINE** [`g08a_inverse_design.json`](reports/g08a_inverse_design.json) |
| **G08B screening** | Literature-supported registry | **`7`** stable-isotope hosts validated (`0` schema errors; no secondary DFT) | Schema complete | **PASS** [`g08b_material_screening.json`](reports/g08b_material_screening.json) |
| **T-G06DR QE-GIPAW** | Isolated `q-e/qe-gipaw 7.6` (`45 Ry`) | `KCl:O2-` `-0.16%/-1.63%`; NV⁻ PAW `14N` **`-2.305 MHz`** (`-8.3%`), `13C A_dip` **`+54.24 MHz`** (`+10.9%`); NC `-2.750 MHz` | Exp `-2.51` / `+48.9 MHz` | **PARTIAL** (`g_tensor` deferred) [`g06dr_gipaw_hyperfine.json`](reports/g06dr_gipaw_hyperfine.json) |
| **T-G06ER `C3v` tensors** | Pure-`C3v` `m0` + `63`-at bulk FC embed | `|dE/dD|` **`0.2675→0.00723/0.00307`** (`37×/87×`); SO(3) `5.92e-16`; `0` imag modes | `≤ 0.05`, `ASR ≤ 1e-12` | **PARTIAL** (`dA/dQ` pending) [`g06er_spin_phonon_tensors.json`](reports/g06er_spin_phonon_tensors.json) |
| **T-G06G spin–phonon** | SymPy `C3v` + `J_α(ω)` + QuTiP GKSL | `6/6` allowed, `3/3` forbidden; `E` peak **`70.0 meV`**; `TD=1.77e-16` | Orbach `73±4 meV` | **PASS_SCOPED** [`g06g_advanced_spin_phonon.json`](reports/g06g_advanced_spin_phonon.json) |
| **T-G06FR decoherence** | Live PyCCE DD + separated channels | `0.001→1.377 ms` (`1.1%`); P1/surface/`T₁`/B-noise separated | `+47.2%` gap preserved | **PARTIAL** [`g06fr_decoherence_budget.json`](reports/g06fr_decoherence_budget.json) |
| **T-G07C frozen matrix** | SHA-256 non-circular predictive tests | **`28`** records (`16` indep., `0` leakage): **`6 PASS / 1 UNRES / 1 UNAVAIL`** | Separated uncertainties | **PARTIAL** [`g07c_independent_validation.json`](reports/g07c_independent_validation.json) |
| **T-G08C geom. vs iso.** | Live PyCCE `6`-realization controls | **`0/3`** core-depletion wins (`p<0.05`); Sobol `S_T`: P1 `0.635`, `13C` `0.617`, `R_dep` `0.003` | `>10%` & `p<0.05` | **NULL_RESULT** [`g08c_geometry_vs_isotope.json`](reports/g08c_geometry_vs_isotope.json) |
| **T-G09A spec** | `GENLC-DIA-NV-ISO-01` + ASE/pymatgen | Exported 63-at NV⁻ CIF, POSCAR & JSON | Non-fabrication proposal | **PASS** [`g09a_engineering_spec.json`](reports/g09a_engineering_spec.json) |
| **T-G05DR4 MCWF** | `1000`-traj adaptive MCWF (`CI95` stop) | `[4,4]→[5,4]` `Δp_e=0.01141`, `CI95=0.00340` (`ub=0.01481`) | `≤ 0.01` | **UNRESOLVED** [`g05dr4_quantum_closure.json`](reports/g05dr4_quantum_closure.json) |
| **T-AUDIT06 (P0)** | PyCCE convention, tensors, stats, g-tensor guard, report keys | PyCCE vs exact ESEEM **`1.8e-15`** RMS; 3 fixes forward (E-mode basis, G07C key, Q04 key); P0 gate PASS | No FAIL / AUDIT_ERROR | **PASS_WITH_CORRECTIONS** [`audit06_corrections.json`](reports/audit06_corrections.json) |
| **T-G08E frozen confirmation** | Depleted core vs uniform, exact counts, n=300 pairs, revival-sampled | H2E `1.1%`, `R=15 Å`: **`1.143×` [1.123, 1.164]**, Holm p `4e-37`; H1E/H3E equivalent within 10% | ratio > 1.10, CI > 1 | **PASS (primary); secondary FAIL** [`g08e_revival_geometry_confirmation.json`](reports/g08e_revival_geometry_confirmation.json) |
| **T-G06FR3 physical noise** | ¹³C bath + T₁ + P1, n=1000 | B1 PI90 **`[1.85, 4.01] ms`** vs `1.8 ± 0.1 ms` (4.3rd pct, CI contains 5%); P1 at bound `−0.06%` | Held-out B1/B2 | **CONSISTENT_MARGINAL; noise-closes-gap FAIL** [`g06fr3_physical_noise_coherence.json`](reports/g06fr3_physical_noise_coherence.json) |
| **T-G06I spin–phonon T₁** | Golden rule + Van Vleck Raman; telegraph nuclear flips | T₁(300 K) **`2.8e7 s`** vs `5.27 ms` (×5.3e9); flip `sin²θ/2` MC `1.07%` | Factor 3 | **INCONSISTENT (model gap)** [`g06i_spin_phonon_relaxation.json`](reports/g06i_spin_phonon_relaxation.json) |
| **T-Q04 universal control** | Lie closure; GRAPE vs BB1/CORPSE (2% amp. error, hold-out) | dim **15** = su(4); GRAPE **`0.99899`** > CORPSE `0.99804`; ¹⁴N init `0.929` | 0.999 / 0.95 | **3 PASS / 2 FAIL** [`q04_universal_gates.json`](reports/q04_universal_gates.json) |
| **T-Q05 GENLC-QPU** | NVRegister + DD gates, QuTiP cross-check, GPU benchmark | QuTiP `1.2e-9`; target gates `0.995–0.9999`; spectator error **`0.138`**; GPU `1.4×` → CPU kept | spectator ≤ 0.01 | **Q05_3b FAIL** [`q05_qpu_register.json`](reports/q05_qpu_register.json) |
| **T-Q06 geometry search** | 160 triples vs 60 disjoint baselines | best F `0.9435` vs median `0.904` (**`1.044×`**); hold-out nn `+8e-5`; N₁/ₑ ≥ 137 | ratio > 1.10 | **FAIL (primary)** [`q06_geometry_optimization.json`](reports/q06_geometry_optimization.json) |
| **T-G09B proposals** | 8 evidence-linked proposals, mechanical readiness | 1 READY (depleted core, 1.1%), 1 NOT_SUPPORTED, 1 MODEL_GAP, 5 NEEDS_MODEL_WORK | traceable, no claims | **PASS** [`g09b_engineering_proposals.json`](reports/g09b_engineering_proposals.json) |
| **T-G06HR dA/dQ** | C3v partner prediction, 45→60 Ry cutoff, E linearity | Partner **`0.016 MHz/(Å√amu)`**; cutoff m0 ¹⁴N `−2.315→−2.305`, m3 ¹³C `90.04→90.00`; linearity `0.13%` | `1 MHz` / `5%` / `10%` | **4/4 PASS** [`g06hr_tensor_derivatives.json`](reports/g06hr_tensor_derivatives.json) |
| **T-G05DR6 2-D basis** | Two-step M and N_ph refinement + mixed term | Budget at `[5,4]` **`0.0033`** (M tail `1.5e-7`, N tail `3.7e-4`); `[4,4]→[5,4]` `0.01207` | `tol 0.01` | **PASS (gates 1–4); historical gate UNRESOLVED; [5,6] over budget (disclosed)** [`g05dr6_2d_refinement.json`](reports/g05dr6_2d_refinement.json) |
| **T-ENG04 engineering** | Import-closure deps, fingerprints, guards, GPU, locks | 10/10 new stages closure-complete and locked; CPU retained | — | **4 PASS / 1 PARTIAL** [`eng04_engineering.json`](reports/eng04_engineering.json) |

![G08E Revival-Sampled Confirmation](docs/assets/plots/g08e_revival_confirmation.svg)
![AUDIT06-DOC05 Gate Outcomes](docs/assets/plots/audit06_to_doc05_gate_summary.svg)
![G06D First-Principles PyZFS Benchmark](docs/assets/plots/g06d_pyzfs_benchmark.svg)
![G06E Ab Initio Spin-Phonon Coupling](docs/assets/plots/g06e_spin_phonon_modes.svg)
![G06F PyCCE Nuclear-Spin Bath Coherence](docs/assets/plots/g06f_pycce_coherence.svg)
![G08A Scoped Pareto Design Frontier](docs/assets/plots/g08a_pareto_frontier.svg)
![GENLC vs GHQM](docs/assets/svg/genlc_vs_ghqm.svg)
![Hierarchical Material Graph](docs/assets/svg/hierarchical_material_graph.svg)
![Pareto Optimization Framework](docs/assets/svg/pareto_optimization_framework.svg)
![Validation Pipeline G07B](docs/assets/svg/validation_pipeline_g07b.svg)

![G06C-R NV- Relaxation and Lowdin Spin Localization](docs/assets/plots/g06cr_nv_relax_and_spin.svg)
![G05D-R2 Time-Grid Quadrature Error Decomposition](docs/assets/plots/g05dr2_quadrature_error.svg)
![G05D-R2 Extended Joint Frontier](docs/assets/plots/g05dr2_joint_frontier.svg)
![G06B-R2 54-Atom Shell Force-Constant Decay](docs/assets/plots/g06br2_shell_fc_decay.svg)

![Bulk Diamond DFT Convergence](docs/assets/plots/dft_convergence.svg)
![First-Shell 13C Hyperfine Tensor vs Axial Proxy](docs/assets/plots/hyperfine_angle_sweep.svg)

---

## 9. Negative, Unresolved & Unavailable Results

GENLC treats null and unresolved results as first-class scientific evidence:

- **Null result — topology vs spectral density (G03–G05C):** Matched-parameter `torus`, `honeycomb`, `kagome`, and degree-regular random graphs pass TOST equivalence (`±5%`); adding topology descriptors degrades `LOGO-CV R²` (`-0.0016`).
- **Falsified proxy — Laplacian vs dynamical matrix (G06B):** Scalar NN graph Laplacian cannot capture diamond's 48-DOF tensorial phonon modes or `0.404` non-NN coupling ratio.
- **Unresolved — joint `(M, N_ph)` open-system convergence (G05D-R / G05D-R2):** Extended to `(M=4, N_ph=5)` (`d=504`, MCWF), `(M=5, N_ph=4)` (`d=504`, MCWF), and `(M=6, N_ph=3)` (`d=336`, exact RK4, `Δp_e = 0.00341`). Fixed-mode `M=5` (`N_ph=3→4`: `0.00228 ≤ 0.01`) passes, **but** at `N_ph=4`, `M=4→5` shifts `p_e` by **`0.01096 > 0.01`** (MCWF SEM `0.0036`) → honestly **`UNRESOLVED`**. `(5,5)` (`d=1008`) & `(6,4)` (`d=840`) guarded as `RESOURCE_LIMIT`.
- **Unresolved — full-BZ supercell finite-size phonon effect (G06B-R2):** At matched `60 Ry`, `16`-atom vs `54`-atom diamond agree to `0.27 cm⁻¹` at `Γ` **but** differ by **`0.810 THz` RMSE** (`max 2.011 THz`) across `205` BZ q-points (`57×` larger than the `60→70 Ry` cutoff shift!). `16`-atom also inflated 2nd-shell force constants (`long-range/NN = 0.404` vs `0.228` in `54`-atom). `128`-atom `4×4×4` is `RESOURCE_LIMIT`.
- **Fixed citation mismatches (G07A):** Live CrossRef audit caught and replaced two inherited DOI mismatches: `Clark1959` (`10.1098/rspa.1959.0202`, graphite) → `Clark1964` (`10.1098/rspa.1964.0025`, diamond) and `PRB 83, 125204` (InN) → `Jacques2009` (`10.1103/PhysRevLett.102.057403`, NV⁻ GSLAC).
- **Method unavailable / resource-limited (G06C-R, G07A):** `gipaw.x` absent locally (ab initio hyperfine tensors `METHOD_UNAVAILABLE`, though both UPFs support GIPAW); spin–spin dipolar ZFS & `dD/dQ` unavailable in standard `pw.x`; full 63-atom NV⁻ Hessian `RESOURCE_LIMIT` (`~3.93 h`); digitized off-axis ODMR, strain curves & blind evaluation tables (`DATA_UNAVAILABLE`).
- **GPU reality check (G05D):** RTX 4050 CUDA matched CPU to `2.84e-16` but ran slower than CPU sparse BLAS for $d \le 80$ (`0.20×` at $d=80$).

![Open-System Joint Convergence Sweep](docs/assets/plots/quantum_joint_convergence.svg)

---

## 10. Material Reference Systems

- **Bulk pristine cubic diamond ($Fd\bar{3}m$):** `configs/materials/bulk_diamond.yaml` — live QE v7.6 + Phonopy 2.21.2 (G06B, G06B-R).
- **Diamond $\text{NV}^-$ center ($C_{3v}$, $^3A_2$ ground state):** `configs/materials/diamond_nv_registry.yaml` — SI spin reference (G06A, G06A-R) and 63-atom supercell geometry (G06C).

---

## 11. Potential Applications (India & Humanity)

Prioritized strictly by physical evidence ([research/applications.md](research/applications.md)):
1. **Quantum sensing (Priority 1):** room-temperature diamond magnetometry for biomedical diagnostics, geophysics, industrial current sensing, and India's National Quantum Mission ecosystems.
2. **Quantum memory (Conceptual):** long-lived nuclear-spin registers ($^{13}\text{C}, ^{14}\text{N}$).
3. **Semiconductor & thermal engineering (Not started):** requires carrier/BTE transport models outside current scope.

---

## 12. Repository Structure

```text
GENLC/
├── README.md                  # Platform overview (this file)
├── CITATION.cff               # Software citation metadata
├── params.yaml / dvc.yaml     # Canonical configuration & DVC DAG
├── src/genlc/                 # Canonical Python package (including first_principles/)
├── docs/
│   ├── index.md               # Documentation hub
│   ├── architecture.md        # System & data-flow guide
│   ├── theory/00..17_*.md     # 18 interconnected physics & math chapters
│   └── assets/{svg,mermaid,plots}/
├── research/
│   ├── HYPOTHESIS.md          # Original, refined & null hypotheses
│   ├── THEORETICAL_FRAMEWORK.md
│   ├── EVIDENCE_MATRIX.md     # Claim-by-claim audit ledger
│   ├── ROADMAP.md             # G01–G08 scientific gates
│   ├── literature/            # Verified REFERENCES.md, REFERENCES.bib, LITERATURE_REVIEW.md
│   └── experiments/           # Preregistered experiment specs
├── scripts/                   # sync_agent_skills.py, generate_research_figures.py, validate_documentation.py
├── configs/                   # Material registries, QE & Phonopy YAML configs
├── data/                      # Versioned calibration/validation YAMLs (+ gitignored UPFs)
├── notebooks/                 # 01–28 thin exploration & report notebooks
├── reports/                   # Compact Git-tracked JSON metrics
├── tests/                     # Lightweight unit & validation test suite
└── memory/                    # Shared Git-tracked agent memory
```

---

## 13. Setup and Reproducibility

### Lightweight Python / Conda Environment (CPU baseline)

```powershell
conda activate ml
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation
python scripts/sync_agent_skills.py --check
python scripts/validate_documentation.py
python -m unittest discover -s tests -v
```

### First-Principles DFT & Phonons (WSL2 Ubuntu 24.04)

Requires Quantum ESPRESSO v7.6 (`/opt/qe_env/bin/pw.x`, `dos.x`, `projwfc.x`, `pp.x`), `phonopy 2.21.2`, and checksum-verified PSlibrary 1.0.0 PAW UPFs in `data/pseudopotentials/` (gitignored):
- `C.pbe-n-kjpaw_psl.1.0.0.UPF` (`sha256: 8a25fbf64c4fa257c68c01dc9a96e5b23c6a5ac0b09f45f271e1c946a65ed657`)
- `N.pbe-n-kjpaw_psl.1.0.0.UPF` (`sha256: abe5bd581a36b8873ea610a60244f5609cc3c8f2044ae382b8bff0142616fd2c`)

```powershell
$env:PYTHONPATH='src'
python -m genlc.run --params params.yaml --stage g06cr  --profile standard
python -m genlc.run --params params.yaml --stage g05dr2 --profile standard
python -m genlc.run --params params.yaml --stage g06br2 --profile standard
python -m genlc.run --params params.yaml --stage g07a   --profile standard
python scripts/audit_references_crossref.py
python scripts/generate_research_figures.py
```

Stages gracefully return `NOT_RUN` when external binaries or UPFs are absent, keeping lightweight CI green. See [docs/reproducibility.md](docs/reproducibility.md).

---

## 14. Notebook Index

| # | Notebook | Focus |
|---|---|---|
| 01–02 | `01_geometry.ipynb`, `02_hybrid.ipynb` | Abstract Laplacians & 3-mode hybrid model (G01–G02) |
| 03–06 | `03_geometry_coupling.ipynb`, `04_manybody.ipynb`, `05_open_systems.ipynb`, `06_convergence_analysis.ipynb` | Coupling, many-body, open systems & G05B validation |
| 07–08 | `07_g05c_numerical_closure.ipynb`, `08_g06a_diamond_nv.ipynb` | Exact $M^*=8$ closure & diamond $\text{NV}^-$ reference |
| 09–10 | `09_independent_validation.ipynb`, `10_open_system_closure.ipynb` | Non-circular 1σ validation (G06A-R) & MCWF closure (G05D) |
| 11–13 | `11_diamond_dft.ipynb`, `12_diamond_phonons.ipynb`, `13_physical_material_graph.ipynb` | Bulk diamond DFT, phonons & material graph (G06B) |
| 14 | [`14_bulk_convergence.ipynb`](notebooks/14_bulk_convergence.ipynb) | Extended cutoff, k-mesh, DOS & 54-atom phonons (G06B-R) |
| 15 | [`15_quantum_joint_convergence.ipynb`](notebooks/15_quantum_joint_convergence.ipynb) | Joint `(M, N_ph)` sweep & tolerance audit (G05D-R) |
| 16–17 | [`16_nv_defect_structure.ipynb`](notebooks/16_nv_defect_structure.ipynb), [`17_local_vibrational_modes.ipynb`](notebooks/17_local_vibrational_modes.ipynb) | 63-atom $\text{NV}^-$ geometry & spectral coupling interface (G06C) |
| 18 | [`18_nv_defect_electronic_structure.ipynb`](notebooks/18_nv_defect_electronic_structure.ipynb) | Live $\text{NV}^-$ triplet/singlet, $a_1/e$ levels & Löwdin spin (G06C-R) |
| 19 | [`19_nv_defect_relaxation.ipynb`](notebooks/19_nv_defect_relaxation.ipynb) | BFGS structural relaxation & exact $C_{3v}$ breathing (G06C-R) |
| 20 | [`20_nv_local_spectral_environment.ipynb`](notebooks/20_nv_local_spectral_environment.ipynb) | Embedded 4-atom partial Hessian & spectral interface v2.0 (G06C-R) |
| 21 | [`21_quantum_convergence.ipynb`](notebooks/21_quantum_convergence.ipynb) | Time-grid quadrature, joint `(M, N_ph)` & mixed-state correlations (G05D-R2) |
| 22 | [`22_phonon_convergence.ipynb`](notebooks/22_phonon_convergence.ipynb) | Matched `60 Ry` 16 vs 54 BZ convergence & shell FC decay (G06B-R2) |
| 23 | [`23_experimental_benchmark.ipynb`](notebooks/23_experimental_benchmark.ipynb) | CrossRef audit, frozen splits & SiC/hBN comparison (G07A) |
| 24 | [`24_pyzfs_spin_hamiltonian.ipynb`](notebooks/24_pyzfs_spin_hamiltonian.ipynb) | Relaxed NV⁻ PyZFS `D` tensor, symmetry & cutoff sensitivity (G06D) |
| 25 | [`25_pycce_coherence.ipynb`](notebooks/25_pycce_coherence.ipynb) | PyCCE $^{13}\text{C}$ bath $T_2$, Ramsey $T_2^*$ & CCE convergence (G06F) |
| 26 | [`26_inverse_design_pareto.ipynb`](notebooks/26_inverse_design_pareto.ipynb) | 5-layer graph Pareto design & candidate screening (G08A / G08B) |
| 27 | [`27_ab_initio_spin_phonon.ipynb`](notebooks/27_ab_initio_spin_phonon.ipynb) | Central FD `∂D/∂Qₖ`, linearity & $C_{3v}$ selection rules (G06E) |
| 28 | [`28_g06dr_to_g09a_validation.ipynb`](notebooks/28_g06dr_to_g09a_validation.ipynb) | T-G06DR–G09A & T-G05DR4 synthesis, SymPy C₃ᵥ & G08C matched controls |
| 29 | [`29_quantum_information_package.ipynb`](notebooks/29_quantum_information_package.ipynb) | T-AUDIT05–T-G10A synthesis: exact-count geometry, register/gates/storage, diamond vs 4H-SiC |
| 30 | [`30_predictive_physics_qpu.ipynb`](notebooks/30_predictive_physics_qpu.ipynb) | T-AUDIT06–T-ENG04 synthesis: frozen G08E confirmation, physical-noise coherence, spin-phonon T1, GENLC-QPU register, evidence-linked proposals |

---

## 15. Research Milestones

![GENLC Research Roadmap](docs/assets/svg/research_evidence.svg)

See [research/ROADMAP.md](research/ROADMAP.md) for full milestone gates (G01–G08).

---

## 16. AI Coding-Agent Workflow

All agent clients share canonical policy in [`AGENTS.md`](AGENTS.md) and Git-tracked memory in `memory/`. Rules and skills live canonically in `.claude/` and synchronize to `.agents/` (Antigravity) and `.github/` (Copilot) via `python scripts/sync_agent_skills.py`. See [docs/agent-workflow.md](docs/agent-workflow.md).

---

## 17. Scientific Limitations

- PBE Kohn–Sham band gaps underestimate quasiparticle gaps (`4.137 eV` vs `5.47 eV` in diamond).
- Harmonic Phonopy omits anharmonicity, zero-point renormalization, and thermal expansion.
- Bulk diamond phonons do not yield $\text{NV}^-$ spin–phonon coupling; isolated `qe-gipaw 7.6` is now built for hyperfine (`45 Ry`), while `g_tensor` on 63-atom NV⁻, `dA/dQ` FD sweep, HSE06, `phono3py`, and charged-defect FNV corrections remain pending/deferred.
- Controlled spatial core-depletion tests (`T-G08C`) show no statistically significant advantage over matched uniform isotopic dilution (`0/3` at `p < 0.05`).
- Open-system joint `(M, N_ph)` convergence at `M ≥ 5` remains `UNRESOLVED` within laptop memory limits (`T-G05DR4`: `[4,4]→[5,4]` `Δp_e = 0.01141`, `CI95 = 0.00340`).
- Magnetometry sensitivities use literature-supplied $T_2^*, T_2$, not ab initio predictions.
- No novel material discovery, device superiority, or energy generation is claimed.

---

- Theory chapters: **`docs/theory/00..17_*.md`** (18 chapters, adding register/gates/storage & diamond-vs-SiC in chapter 17; adding `C3v` spin–phonon symmetry, decoherence budget & controlled geometry vs isotope design), [`docs/materials/ENGINEERING_SPEC_G09A.md`](docs/materials/ENGINEERING_SPEC_G09A.md), [`docs/EQUATION_TRACEABILITY.md`](docs/EQUATION_TRACEABILITY.md), [`docs/materials/README.md`](docs/materials/README.md), [`docs/mathematics/README.md`](docs/mathematics/README.md), and separate nuclear-transition literature track [`research/nuclear_track/T_GN01_nuclear_transitions.md`](research/nuclear_track/T_GN01_nuclear_transitions.md).
- CI workflows: [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (lightweight unit tests & non-DFT stages), [`docs-validation.yml`](.github/workflows/docs-validation.yml) (docs & consistency), [`local-dft-manual.yml`](.github/workflows/local-dft-manual.yml) (manual self-hosted DFT reproduction).
- Alternative host literature comparison: [`research/literature/MATERIAL_COMPARISON.md`](research/literature/MATERIAL_COMPARISON.md) (Diamond $\text{NV}^-$, 4H-SiC, hBN).
