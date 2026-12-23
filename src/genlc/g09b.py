"""T-G09B: evidence-linked quantum sensing / quantum information engineering proposals.

Every proposal is generated from machine-readable gate results in ``reports/`` (no free-standing
claims). Each proposal records:
  * the gates it rests on and their *observed* statuses (re-read at run time, never copied by hand);
  * an evidence class: SYNTHETIC (model computation), THEORETICAL (analytic prediction) or
    EXPERIMENTAL_REFERENCE (frozen literature value in data/experimental);
  * a readiness label derived from those statuses by a fixed rule (below);
  * a falsification criterion for a future experiment;
  * an explicit ``not_claimed`` statement.

Readiness rule (fixed before reading the AUDIT06..Q06 results; applied mechanically):
  READY_FOR_EXPERIMENT_DESIGN  all "support" gates PASS/SUPPORTED/CONSISTENT* and no "blocking" gate FAIL;
  NEEDS_MODEL_WORK             any support gate FAIL/INCONSISTENT/UNRESOLVED/PARTIAL/RESOURCE_LIMITED;
  NOT_SUPPORTED                the gate that would justify the proposal reports NOT_SUPPORTED/EQUIVALENT.
Gates:
  G09B_1 traceability: every cited gate exists in its report.
  G09B_2 no predictive use of the unvalidated spin-1 g-tensor (key scan + text scan).
  G09B_3 no novelty / device-superiority / material-discovery claim language.
  G09B_4 every proposal has a falsification criterion and a not_claimed statement.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

from genlc.g05b import collect_provenance
from genlc.guards import assert_no_gtensor

SUPPORT_OK = ("PASS", "SUPPORTED", "CONSISTENT", "EQUIVALENT_WITHIN_10PCT", "REPORTED", "CPU_RETAINED")
FORBIDDEN = re.compile(r"\b(novel material|new material|discover(y|ed)?|superior device|device superiority|outperforms? (all|existing) devices?|world[- ]record)\b", re.I)

# id -> definition. "support"/"blocking": (report stem, gate key[, sub-key]).
PROPOSALS: list[dict[str, Any]] = [
    {"id": "P1_depleted_core_natural_abundance",
     "title": "13C-depleted core (R = 15 A) around NVs in 1.1% 13C diamond",
     "mechanism": "Removing the strongest-coupled 13C spins from the inner shell lengthens the revival-sampled Hahn-echo T2 of the central NV at fixed total 13C count.",
     "prediction": "T2 ratio (depleted core / uniform) from G08E H2E, paired exact-count CCE-2.",
     "support": [("g08e_revival_geometry_confirmation", "G08E_3_primary_H2E"), ("g08e_revival_geometry_confirmation", "G08E_5_cce_robustness")],
     "blocking": [], "evidence_class": "SYNTHETIC",
     "falsification": "Measured revival-sampled T2 ratio (engineered vs uniform growth, same 13C fraction and P1 < 1e13 cm^-3) with CI95 entirely below 1.10.",
     "not_claimed": "No fabrication route is validated; no claim that such a sample exists or that it beats existing sensors."},
    {"id": "P2_no_depletion_at_0p3pct",
     "title": "Do not invest in core depletion for 0.3% 13C material",
     "mechanism": "At 0.3% the inner-shell contribution is small: G08E H3E is equivalent within 10%.",
     "prediction": "T2 ratio within +/-10% of 1 (TOST).",
     "support": [("g08e_revival_geometry_confirmation", "G08E_4_secondary_confirmatory", "H3E")],
     "blocking": [], "evidence_class": "SYNTHETIC", "negative": True,
     "falsification": "Measured ratio CI95 excluding [0.9, 1.1].",
     "not_claimed": "Negative engineering result; no device claim."},
    {"id": "P3_P1_characterisation_before_T2_engineering",
     "title": "Measure P1 concentration before attributing natural-abundance T2 to the 13C bath",
     "mechanism": "G06FR3 reproduces the 1.1% benchmark only with ~0.1 ppm P1; with <= 0.01 ppm it is inconsistent.",
     "prediction": "Natural-abundance T2 consistent with the model only if [P1] is near 0.1 ppm.",
     "support": [("g06fr3_physical_noise_coherence", "G06FR3_3_B2_natural_abundance_prediction")],
     "blocking": [("g06fr3_physical_noise_coherence", "G06FR3_4_physical_noise_closes_B1_gap")],
     "evidence_class": "SYNTHETIC",
     "falsification": "Sample with independently measured [P1] <= 0.01 ppm and T2 inside the model PI90.",
     "not_claimed": "The P1 scaling is a literature-derived MODEL_ASSUMPTION, not a fit to new data."},
    {"id": "P4_robust_electron_pulses",
     "title": "Use optimised (GRAPE-type) electron pi/2 pulses under 2% amplitude error",
     "mechanism": "Piecewise-constant optimal control beats BB1/CORPSE/square on a disjoint hold-out ensemble.",
     "prediction": "Hold-out mean fidelity ordering GRAPE > CORPSE > BB1 > square.",
     "support": [("q04_universal_gates", "Q04_3_train_vs_holdout"), ("q04_universal_gates", "Q04_1_controllability_su4")],
     "blocking": [("q04_universal_gates", "Q04_2_robust_electron_pi2_holdout")], "evidence_class": "SYNTHETIC",
     "falsification": "Randomised-benchmarking fidelity of the GRAPE pulse not above CORPSE at matched amplitude error.",
     "not_claimed": "Preregistered 0.999 target was missed (Q04_2 FAIL); no hardware fidelity claim."},
    {"id": "P5_14N_initialisation_redesign",
     "title": "Re-preregister 14N initialisation with synchronised SWAP timing",
     "mechanism": "Preregistered 5-cycle SWAP reached P(mI=0) = 0.929 < 0.95; a post-hoc sync design reached 0.954 (not confirmatory).",
     "prediction": "Requires a new preregistered run.",
     "support": [("q04_universal_gates", "Q04_5_n14_initialization")], "blocking": [], "evidence_class": "SYNTHETIC",
     "falsification": "New preregistered sync design below 0.95 on an independent seed.",
     "not_claimed": "The 0.954 post-hoc value is not evidence."},
    {"id": "P6_spectator_aware_register_gates",
     "title": "Spectator-aware DD gate design for multi-13C registers",
     "mechanism": "Target e-n gate fidelities are high but spectator entangling error reaches 0.138 (Q05_3b FAIL); geometry search alone (Q06) did not reach the preregistered gain.",
     "prediction": "Spectator error must enter the DD (tau, N) objective.",
     "support": [("q05_qpu_register", "Q05_3_dd_gate_addressability"), ("q05_qpu_register", "Q05_1_qutip_crosscheck")],
     "blocking": [("q05_qpu_register", "Q05_3b_spectator_crosstalk"), ("q06_geometry_optimization", "Q06_1_optimized_vs_holdout_baseline")],
     "evidence_class": "SYNTHETIC",
     "falsification": "Spectator-aware design still exceeding 0.01 spectator error on hold-out registers.",
     "not_claimed": "Model register only; no device-superiority claim."},
    {"id": "P7_phonon_T1_model_gap",
     "title": "Do not use the first-order Raman vertex for T1 engineering",
     "mechanism": "Van Vleck first-order Raman with the DFT E-mode coupling under-predicts the 300 K T1 rate by ~5e9.",
     "prediction": "A quadratic/second-order or Orbach-type mechanism must dominate.",
     "support": [("g06i_spin_phonon_relaxation", "G06I_2_first_order_raman_T1_300K")], "blocking": [],
     "evidence_class": "THEORETICAL",
     "falsification": "N/A (model-gap statement); superseded once a second-order model reproduces T1 within a factor 3.",
     "not_claimed": "No lattice-engineering prescription for T1 is made."},
    {"id": "P8_binary_crystal_hosts",
     "title": "Binary-crystal (SiC-like) hosts at matched nuclear density",
     "mechanism": "G10A H1 supported at matched density, but the held-out SiC benchmark was inconsistent.",
     "prediction": "Matched-density nuclear-bath T2 advantage only.",
     "support": [("g10a_diamond_vs_sic", "G10A_2_H1_binary_crystal_at_matched_density"), ("g10a_diamond_vs_sic", "G10A_3_H2_heldout_sic_benchmark")],
     "blocking": [], "evidence_class": "SYNTHETIC",
     "falsification": "Matched-density SiC divacancy T2 not above diamond NV.",
     "not_claimed": "No material-superiority claim (G10A_5 OPEN)."},
]


def _status(reports: dict[str, Any], ref: tuple) -> str | None:
    rep = reports.get(ref[0])
    if rep is None:
        return None
    g = rep.get("scientific_gates", {}).get(ref[1])
    if g is None:
        return None
    if len(ref) > 2:
        return g.get(ref[2]) if isinstance(g, dict) else None
    return g.get("status") if isinstance(g, dict) else str(g)


def _ok(s: str | None) -> bool:
    return s is not None and (s.startswith(SUPPORT_OK) or "CONSISTENT" in s and "INCONSISTENT" not in s.split(":")[-1])


def readiness(p: dict[str, Any], sup: list[str | None], blk: list[str | None]) -> str:
    if p.get("negative"):
        return "NOT_SUPPORTED_AS_INTERVENTION" if all(s == "EQUIVALENT_WITHIN_10PCT" for s in sup) else "NEEDS_MODEL_WORK"
    if any(s is None for s in sup + blk):
        return "UNTRACEABLE"
    if p["evidence_class"] == "THEORETICAL" and any("INCONSISTENT" in (s or "") for s in sup):
        return "MODEL_GAP_DOCUMENTED"
    if all(_ok(s) for s in sup) and not any((s or "").startswith("FAIL") for s in blk):
        return "READY_FOR_EXPERIMENT_DESIGN"
    return "NEEDS_MODEL_WORK"


def run_g09b_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    assert_no_gtensor(cfg)
    t0 = time.time()
    stems = sorted({r[0] for p in PROPOSALS for r in p["support"] + p["blocking"]})
    reports = {}
    for s in stems:
        path = Path("reports") / f"{s}.json"
        if path.exists():
            reports[s] = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for p in PROPOSALS:
        sup = [_status(reports, r) for r in p["support"]]
        blk = [_status(reports, r) for r in p["blocking"]]
        out.append({k: v for k, v in p.items() if k not in ("support", "blocking")}
                   | {"support": [{"report": f"reports/{r[0]}.json", "gate": "/".join(r[1:]), "observed_status": s} for r, s in zip(p["support"], sup)],
                      "blocking": [{"report": f"reports/{r[0]}.json", "gate": "/".join(r[1:]), "observed_status": s} for r, s in zip(p["blocking"], blk)],
                      "readiness": readiness(p, sup, blk)})
    untraceable = [p["id"] for p in out if any(x["observed_status"] is None for x in p["support"] + p["blocking"])]
    text = json.dumps(out)
    gt_hits = [w for w in ("g_tensor", "delta_g", "gtensor") if w in text.lower()]
    try:
        for p in out:
            assert_no_gtensor(p)
    except ValueError as e:  # pragma: no cover
        gt_hits.append(str(e))
    claim_hits = sorted({m.group(0) for p in out for k in ("title", "mechanism", "prediction") for m in FORBIDDEN.finditer(p[k])})
    missing = [p["id"] for p in out if not p.get("falsification") or not p.get("not_claimed")]
    gates = {
        "G09B_1_traceability": {"status": "PASS" if not untraceable else "FAIL", "untraceable": untraceable, "n_proposals": len(out)},
        "G09B_2_no_gtensor_prediction": {"status": "PASS" if not gt_hits else "FAIL", "hits": gt_hits},
        "G09B_3_no_unsupported_claims": {"status": "PASS" if not claim_hits else "FAIL", "hits": claim_hits},
        "G09B_4_falsifiable": {"status": "PASS" if not missing else "FAIL", "missing": missing},
    }
    counts: dict[str, int] = {}
    for p in out:
        counts[p["readiness"]] = counts.get(p["readiness"], 0) + 1
    return {"milestone": "G09B", "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(),
            "readiness_rule": __doc__.split("Readiness rule")[1].split("Gates:")[0].strip(),
            "proposals": out, "readiness_counts": counts, "scientific_gates": gates,
            "labels": {"evidence": "SYNTHETIC/THEORETICAL model results; benchmarks are EXPERIMENTAL_REFERENCE literature values"},
            "limitations": ["Proposals inherit every limitation of the cited reports.",
                            "Readiness is a documentation label, not a probability of experimental success."],
            "runtime_s": time.time() - t0}
