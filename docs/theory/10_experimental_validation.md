# 10 — Independent Experimental Validation & Benchmarking

## 1. Provenance Taxonomy & Anti-Circularity Protocol

Every numerical comparison in GENLC is strictly assigned one of six provenance classes:

| Class | Meaning | Counts as predictive validation? |
|---|---|---|
| `CALIBRATION` | Input parameter directly supplied to the model (e.g., $D_{\text{gs}}$, $dD/dT$, $\Delta$) | **No** |
| `INTERNAL_CONSISTENCY` | Derived consequence of calibration inputs (e.g., $B_{\text{GSLAC}} \approx D_{\text{gs}}/\gamma_e$) | **No** |
| `ANALYTICAL_VERIFICATION` | Exact mathematical or perturbation-theory check (e.g., $A_\perp^2 / D_{\text{gs}}$) | **Code check only** |
| `INDEPENDENT_VALIDATION` | Measured external observable NOT used to fit/set model parameters | **Yes** |
| `BLIND_EVALUATION` | Held-out external dataset frozen before prediction & untouched during tuning | **Yes (strongest)** |
| `DATA_UNAVAILABLE` | Required external measurement/table or ab initio capability not locally available | **Reported honestly** |

## 2. Frozen Dataset Versioning

Experimental YAML files under `data/experimental/{calibration,validation,blind}/` are hashed via SHA-256 into `data/experimental/FREEZE_MANIFEST.json`. Automated checks in `src/genlc/g07a.py` verify:
- Zero duplicate record IDs across splits;
- Zero `INDEPENDENT_VALIDATION` or `BLIND_EVALUATION` records inside calibration files;
- Explicit experimental uncertainties and digitization uncertainties (never fabricated).

## 3. Scale-Aware Numerical Precision Criteria

When validating floating-point tensor operations (e.g., bond-frame rotation $\mathbf{A}_{\text{NV}} = R \mathbf{A}_{\text{PAS}} R^T$ in `hyperfine_tensor.py` with $\|\mathbf{A}_{\text{PAS}}\|_F \approx 2.65 \times 10^8\,\text{Hz}$), absolute tolerances below $\epsilon_{\text{mach}} \|\mathbf{A}\|_F \approx 5.9 \times 10^{-8}\,\text{Hz}$ are mathematically impossible in IEEE-754 float64. GENLC therefore enforces scale-aware combined criteria:

$$
\text{err} \le \max\!\left(a_{\text{tol}},\; r_{\text{tol}}\,\|\mathbf{A}\|_F\right), \qquad a_{\text{tol}} = 10^{-12}\,\text{Hz},\quad r_{\text{tol}} = 10^{-14}
$$

Historical gate reports (`reports/g06ar_validation.json`) are never retroactively altered.

## 4. Literature Verification Standard

**DOI-format checks do NOT constitute scientific verification.** GENLC audits `research/literature/REFERENCES.bib` directly against the live CrossRef API (`scripts/audit_references_crossref.py`), checking:
1. DOI resolution (HTTP 200);
2. Paper title match (normalized Jaccard overlap);
3. First author and publication year agreement;
4. Volume/page agreement;
5. Exact claim/table/equation mapping in `research/literature/REFERENCES.md`.

In G07A, this live audit caught and corrected two real mismatched DOIs inherited from earlier revisions: `Clark1959` (`10.1098/rspa.1959.0202`, graphite paper → replaced with `Clark1964`, `10.1098/rspa.1964.0025`, diamond edge absorption) and `10.1103/PhysRevB.83.125204` (InN effective mass → replaced with `Jacques2009`, `10.1103/PhysRevLett.102.057403`, NV⁻ GSLAC nuclear spin polarization).

## 5. Code & Literature Traceability

- Implementation: [`src/genlc/g07a.py`](../../src/genlc/g07a.py), [`scripts/audit_references_crossref.py`](../../scripts/audit_references_crossref.py), [`data/experimental/FREEZE_MANIFEST.json`](../../data/experimental/FREEZE_MANIFEST.json).
- Docs: [`research/literature/EXPERIMENTAL_DATASETS.md`](../../research/literature/EXPERIMENTAL_DATASETS.md), [`research/literature/MATERIAL_COMPARISON.md`](../../research/literature/MATERIAL_COMPARISON.md).
- Experiment: [`research/experiments/G07A.md`](../../research/experiments/G07A.md), `reports/g07a_data_validation.json`.
