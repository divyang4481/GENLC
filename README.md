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

Full derivations, units, assumptions, validity limits, and code mappings live in **[docs/theory/00–06](docs/index.md#theory-chapters)**.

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
| **G05D-R MCWF bias** | `C(⟨ρ_en⟩)` vs `⟨C(|ψ⟩)⟩` | **`0.0428`** vs exact **`0.0419`** (biased: `0.1274`, `3.04×`!) | Reconstruct $\rho_{en}$ first | **VERIFIED** [`g05dr_joint_convergence.json`](reports/g05dr_joint_convergence.json) |

![Bulk Diamond DFT Convergence](docs/assets/plots/dft_convergence.svg)
![First-Shell 13C Hyperfine Tensor vs Axial Proxy](docs/assets/plots/hyperfine_angle_sweep.svg)

---

## 9. Negative, Unresolved & Unavailable Results

GENLC treats null and unresolved results as first-class scientific evidence:

- **Null result — topology vs spectral density (G03–G05C):** Matched-parameter `torus`, `honeycomb`, `kagome`, and degree-regular random graphs pass TOST equivalence (`±5%`); adding topology descriptors degrades `LOGO-CV R²` (`-0.0016`).
- **Falsified proxy — Laplacian vs dynamical matrix (G06B):** Scalar NN graph Laplacian cannot capture diamond's 48-DOF tensorial phonon modes or `0.404` non-NN coupling ratio.
- **Unresolved — joint `(M, N_ph)` open-system convergence (G05D-R):** Prior G05D passed mode convergence at fixed `N_ph=3` (`M=4→5`, `Δp_e = 0.00995`), **but** at `M=5`, `N_ph=2→3` shifts `p_e` by `0.02945 > 0.01`. In G05D-R, `M=1..4` converge along `N_ph`, but `N_ph=4` mode sweep `M=3→4` shifts `p_e` by `0.01599 > 0.01` → honestly **`UNRESOLVED`**.
- **Tolerance mismatch audited (G05D-R / G06A-R):** `G06AR.md` specified `1e-10 Hz` symmetry / `1e-8 Hz` eigenvalue invariance, at or below IEEE-754 float64 rounding (`5.88e-8 Hz` for `‖A_PAS‖_F = 2.65e8 Hz`). Relative tolerance `rtol = 1e-14` is proposed without editing historical reports.
- **Missing / resource-limited (G06C, G07):** `gipaw.x` absent locally (ab initio hyperfine tensors `NOT_RUN`); 63-atom NV⁻ full/partial Hessian (`RESOURCE_LIMIT` on 4-core/7.8 GiB WSL2); digitized off-axis ODMR table & ab initio $T_1(T)$ (`DATA_UNAVAILABLE`).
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
│   ├── theory/00..06_*.md     # 7 interconnected physics & math chapters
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
├── notebooks/                 # 01–17 thin exploration & report notebooks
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

Requires Quantum ESPRESSO v7.6 (`/opt/qe_env/bin/pw.x`, `dos.x`), `phonopy 2.21.2`, and checksum-verified PSlibrary UPFs in `data/pseudopotentials/` (gitignored):
- `C.pbe-n-kjpaw_psl.1.0.0.UPF` (`sha256: 8a25fbf64c4fa257c68c01dc9a96e5b23c6a5ac0b09f45f271e1c946a65ed657`)

```powershell
$env:PYTHONPATH='src'
python -m genlc.run --params params.yaml --stage g06br --profile standard
python -m genlc.run --params params.yaml --stage g05dr --profile standard
python -m genlc.run --params params.yaml --stage g06c  --profile standard
python scripts/generate_research_figures.py
```

Stages gracefully return `NOT_RUN` when external binaries or UPFs are absent, keeping lightweight CI green. See [docs/reproducibility.md](docs/reproducibility.md).

---

## 14. Notebook Index

| # | Notebook | Focus |
|---|---|---|
| 01–02 | `01_geometry.ipynb`, `02_hybrid.ipynb` | Abstract Laplacians & 3-mode hybrid model (G01–G02) |
| 03–06 | `03_geometry_coupling.ipynb` … `06_convergence_analysis.ipynb` | Coupling, many-body, open systems & G05B validation |
| 07–08 | `07_g05c_numerical_closure.ipynb`, `08_g06a_diamond_nv.ipynb` | Exact $M^*=8$ closure & diamond $\text{NV}^-$ reference |
| 09–10 | `09_independent_validation.ipynb`, `10_open_system_closure.ipynb` | Non-circular 1σ validation (G06A-R) & MCWF closure (G05D) |
| 11–13 | `11_diamond_dft.ipynb`, `12_diamond_phonons.ipynb`, `13_physical_material_graph.ipynb` | Bulk diamond DFT, phonons & material graph (G06B) |
| 14 | [`14_bulk_convergence.ipynb`](notebooks/14_bulk_convergence.ipynb) | Extended cutoff, k-mesh, DOS & 54-atom phonons (G06B-R) |
| 15 | [`15_quantum_joint_convergence.ipynb`](notebooks/15_quantum_joint_convergence.ipynb) | Joint `(M, N_ph)` sweep & tolerance audit (G05D-R) |
| 16–17 | [`16_nv_defect_structure.ipynb`](notebooks/16_nv_defect_structure.ipynb), [`17_local_vibrational_modes.ipynb`](notebooks/17_local_vibrational_modes.ipynb) | 63-atom $\text{NV}^-$ geometry & spectral coupling interface (G06C) |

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
- Bulk diamond phonons do not yield $\text{NV}^-$ spin–phonon coupling; `gipaw.x`, HSE06, and charged-defect FNV corrections are not yet installed/executed.
- Open-system joint `(M, N_ph)` convergence at `M ≥ 5` remains `UNRESOLVED` within laptop memory limits.
- Magnetometry sensitivities use literature-supplied $T_2^*, T_2$, not ab initio predictions.
- No novel material discovery, device superiority, or energy generation is claimed.

---

*For academic references and BibTeX entries, see [research/literature/REFERENCES.md](research/literature/REFERENCES.md) and [REFERENCES.bib](research/literature/REFERENCES.bib).*
