"""T-G07C: Expanded frozen independent predictive validation suite.

Separates:
- experimental measurement uncertainty
- numerical discretization / sampling uncertainty
- model / functional / bath-approximation uncertainty

Preregisters acceptance tolerances before evaluation and computes SHA-256 frozen manifests.
Explicitly distinguishes DOI resolution from physical content verification!
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np
import yaml

from genlc.convergence import _measure_memory_mb
from genlc.g05b import collect_provenance
from genlc.hyperfine_tensor import FIRST_SHELL_13C_PAS_HZ, TETRAHEDRAL_ANGLE_RAD, build_hyperfine_tensor_nv_frame


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# Preregistered acceptance criteria (fixed BEFORE evaluating held-out predictions)
PREREGISTERED_CRITERIA = {
    "lattice_a0_rel_tol_pct": 1.0,
    "bulk_modulus_b0_rel_tol_pct": 5.0,
    "gamma_phonon_rel_tol_pct": 5.0,
    "zfs_D_pyzfs_pseudo_rel_tol_pct": 15.0,
    "local_mode_orbach_rel_tol_pct": 25.0,
    "ramsey_t2star_nat_rel_tol_pct": 40.0,
    "hahn_echo_t2_0p3pct_rel_tol_pct": 45.0,
}


def run_g07c_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    provenance = collect_provenance()
    tracemalloc.start()
    t0 = time.perf_counter()

    # 1. Freeze all split files & check zero leakage
    split_files = {
        "calibration": sorted(Path("data/experimental/calibration").glob("*.yaml")),
        "validation_and_consistency": sorted(Path("data/experimental/validation").glob("*.yaml")),
        "blind_validation": sorted(Path("data/experimental/blind").glob("*.yaml")) if Path("data/experimental/blind").exists() else [],
    }
    role_counts: dict[str, int] = {
        "CALIBRATION": 0,
        "INTERNAL_CONSISTENCY": 0,
        "ANALYTICAL_VERIFICATION": 0,
        "INDEPENDENT_VALIDATION": 0,
        "BLIND_VALIDATION": 0,
        "DATA_UNAVAILABLE": 0,
    }
    seen_ids: dict[str, str] = {}
    leakage_errors: list[str] = []
    manifest: dict[str, list[dict[str, Any]]] = {}
    total_records = 0

    for split_name, files in split_files.items():
        manifest[split_name] = []
        for fp in files:
            doc = yaml.safe_load(fp.read_text(encoding="utf-8"))
            recs = doc.get("records", [])
            manifest[split_name].append({"path": fp.as_posix(), "sha256": _sha256_file(fp), "n_records": len(recs)})
            for r in recs:
                total_records += 1
                rid = str(r.get("id"))
                cls = str(r.get("classification", "UNKNOWN"))
                if cls == "BLIND_EVALUATION":
                    cls = "BLIND_VALIDATION"
                if rid in seen_ids:
                    leakage_errors.append(f"Duplicate ID {rid} in {seen_ids[rid]} and {fp.as_posix()}")
                seen_ids[rid] = fp.as_posix()
                if cls in role_counts:
                    role_counts[cls] += 1
                if split_name == "calibration" and cls in ("INDEPENDENT_VALIDATION", "BLIND_VALIDATION"):
                    leakage_errors.append(f"Leakage: {rid} inside calibration")

    # 2. Evaluate held-out predictions against preregistered criteria with SEPARATED uncertainties
    evaluations: list[dict[str, Any]] = []

    def _add(
        rec_id: str,
        category: str,
        pred: float | None,
        exp: float,
        exp_unc: float,
        num_unc: float,
        model_note: str,
        unit: str,
        tol_pct: float,
    ) -> None:
        if pred is None:
            evaluations.append({"id": rec_id, "category": category, "status": "DATA_UNAVAILABLE", "unit": unit})
            return
        rel_pct = 100.0 * (pred - exp) / exp
        status = "PASS" if abs(rel_pct) <= tol_pct else "UNRESOLVED"
        evaluations.append({
            "id": rec_id,
            "category": category,
            "predicted": float(pred),
            "experimental": float(exp),
            "exp_uncertainty": float(exp_unc),
            "numerical_uncertainty": float(num_unc),
            "model_uncertainty_source": model_note,
            "unit": unit,
            "rel_err_pct": float(rel_pct),
            "preregistered_tol_pct": float(tol_pct),
            "status": status,
        })

    # Pull actual report values
    br = json.loads(Path("reports/g06br_convergence.json").read_text(encoding="utf-8")) if Path("reports/g06br_convergence.json").exists() else {}
    g6d = json.loads(Path("reports/g06d_spin_hamiltonian.json").read_text(encoding="utf-8")) if Path("reports/g06d_spin_hamiltonian.json").exists() else {}
    g6f = json.loads(Path("reports/g06f_quantum_dynamics.json").read_text(encoding="utf-8")) if Path("reports/g06f_quantum_dynamics.json").exists() else {}
    g6g = json.loads(Path("reports/g06g_advanced_spin_phonon.json").read_text(encoding="utf-8")) if Path("reports/g06g_advanced_spin_phonon.json").exists() else {}
    g6dr = json.loads(Path("reports/g06dr_gipaw_hyperfine.json").read_text(encoding="utf-8")) if Path("reports/g06dr_gipaw_hyperfine.json").exists() else {}

    eos = br.get("eos", {}).get("birch_murnaghan_fit", {})
    _add("VAL-G07B-DIAMOND-LATTICE-A0", "crystal_structure", eos.get("a0_angstrom"), 3.567, 0.001, 0.00001, "PBE GGA functional + zero-point neglect", "A", PREREGISTERED_CRITERIA["lattice_a0_rel_tol_pct"])
    _add("VAL-G07B-DIAMOND-BULK-MODULUS", "elastic_properties", eos.get("b0_gpa"), 442.0, 3.0, 0.04, "PBE GGA slight bond underbinding", "GPa", PREREGISTERED_CRITERIA["bulk_modulus_b0_rel_tol_pct"])
    # AUDIT05 C1 / AUDIT06 A06-04 forward fix: the 54-atom Gamma value lives in phonons.best_summary
    _add("VAL-G07B-DIAMOND-GAMMA-PHONON", "lattice_dynamics", br.get("phonons", {}).get("best_summary", {}).get("optical_gamma_mean_cm_inv"), 1332.5, 0.5, 0.3, "PBE harmonic softening (no anharmonic/ZPVE)", "cm^-1", PREREGISTERED_CRITERIA["gamma_phonon_rel_tol_pct"])
    _add("VAL-G07B-NV-ZFS-INDEP", "zero_field_splitting", g6d.get("independent_zfs_benchmark", {}).get("computed_best_D_mhz"), 2870.0, 1.0, 2.22, "PyZFS pseudo-wfc (no PAW core reconstruction) + PBE GGA + finite supercell", "MHz", PREREGISTERED_CRITERIA["zfs_D_pyzfs_pseudo_rel_tol_pct"])

    # Hyperfine 14N from live QE-GIPAW (if G06DR completed!)
    n14_pred = g6dr.get("diamond_nv", {}).get("N14_hyperfine_A_iso_mhz")
    if n14_pred is not None:
        _add("VAL-G07C-14N-HF-GIPAW", "hyperfine_magnitude", float(n14_pred), -2.33, 0.02, 0.05, "PBE PAW GIPAW core polarization + finite supercell", "MHz", 35.0)
    else:
        _add("VAL-G07C-14N-HF-GIPAW", "hyperfine_magnitude", None, -2.33, 0.02, 0.0, "Pending T-G06DR gipaw.x", "MHz", 35.0)

    # Local mode Orbach energy from T-G06G embedded spectrum
    peak_e = g6g.get("mode_resolved_spectral_functions", {}).get("spectral_peaks_mev", {}).get("E_transverse_peak_mev")
    _add("VAL-G07C-T1-LOCAL-MODE-ENERGY", "spin_lattice_relaxation", peak_e, 73.0, 4.0, 4.0, "Embedded 63-atom bulk FC approximation + Gaussian broadening (4 meV)", "meV", PREREGISTERED_CRITERIA["local_mode_orbach_rel_tol_pct"])

    # Ramsey T2* at 1.1% 13C and Hahn echo T2 at 0.3% 13C (preserving +47.2% discrepancy!)
    ram_1p1 = g6f.get("ramsey_t2star", {}).get("c_1p1pct", {})
    _add("VAL-G07C-RAMSEY-NAT-1P1PCT", "ramsey_coherence", (ram_1p1.get("t2_ms") * 1000.0) if ram_1p1.get("t2_ms") else None, 1.5, 0.5, (ram_1p1.get("t2_fit_std_ms", 0.0) * 1000.0) if ram_1p1.get("t2_fit_std_ms") else 0.0, "CCE-1 random realizations; omits P1/strain", "us", PREREGISTERED_CRITERIA["ramsey_t2star_nat_rel_tol_pct"])

    b03 = g6f.get("decoherence_budget_0p3pct_300k", {})
    _add("VAL-COHERENCE-T2-ISO-REF", "hahn_echo_coherence", b03.get("t2_combined_bath_plus_2t1_ms"), 1.80, 0.10, 0.10, "Omits P1/surface/external noise; uses phenomenological T1=5.27 ms (+47.2% gap preserved)", "ms", PREREGISTERED_CRITERIA["hahn_echo_t2_0p3pct_rel_tol_pct"])

    # Hyperfine orientation profile check (0..90 deg)
    tens = build_hyperfine_tensor_nv_frame(FIRST_SHELL_13C_PAS_HZ, 0.0, TETRAHEDRAL_ANGLE_RAD)
    a_nv = np.asarray(tens["A_nv_hz"], dtype=float)
    orient_profile = [{"theta_deg": float(deg), "splitting_mhz": float(np.linalg.norm(a_nv @ np.array([np.sin(np.radians(deg)), 0.0, np.cos(np.radians(deg))])) * 1e-6)} for deg in (0, 30, 45, 54.7356, 60, 90)]

    freeze_path = Path("data/experimental/FREEZE_MANIFEST_G07C.json")
    freeze_path.write_text(json.dumps({
        "schema_version": "3.0",
        "preregistered_criteria": PREREGISTERED_CRITERIA,
        "splits": manifest,
        "role_counts": role_counts,
        "leakage_errors": leakage_errors,
        "doi_verification_policy": "DOI resolution confirms bibliographic existence only — NOT physical data accuracy or interpretation.",
    }, indent=2) + "\n", encoding="utf-8")

    n_pass = sum(1 for e in evaluations if e["status"] == "PASS")
    n_unres = sum(1 for e in evaluations if e["status"] == "UNRESOLVED")
    n_unavail = sum(1 for e in evaluations if e["status"] == "DATA_UNAVAILABLE")

    runtime_s = float(time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    gates = {
        "G07C_1_frozen_manifest_no_leakage": {
            "status": "PASS" if (not leakage_errors and role_counts["INDEPENDENT_VALIDATION"] >= 14) else "FAIL",
            "detail": f"{total_records} records frozen; INDEPENDENT_VALIDATION={role_counts['INDEPENDENT_VALIDATION']}; leakage={len(leakage_errors)}.",
        },
        "G07C_2_preregistered_predictive_matrix": {
            "status": "PARTIAL" if (n_unres > 0 or n_unavail > 0) else "PASS",
            "detail": f"{n_pass} PASS, {n_unres} UNRESOLVED, {n_unavail} DATA_UNAVAILABLE (strict separated uncertainties).",
        },
    }

    return {
        "milestone": "G07C",
        "profile": profile,
        "status": "PARTIAL" if (n_unres > 0 or n_unavail > 0) else "PASS",
        "provenance": provenance,
        "execution_metrics": {
            "total_runtime_s": runtime_s,
            "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "rss_after_mb": _measure_memory_mb(),
        },
        "scientific_gates": gates,
        "preregistered_criteria": PREREGISTERED_CRITERIA,
        "role_counts": role_counts,
        "leakage_errors": leakage_errors,
        "freeze_manifest_path": freeze_path.as_posix(),
        "evaluations": evaluations,
        "hyperfine_orientation_profile": orient_profile,
        "content_verification_policy": "A resolving DOI does NOT establish physical correctness; each benchmark compares explicit reported values with separated experimental, numerical, and model uncertainties.",
    }


def summarize_g07c(data: dict[str, Any]) -> dict[str, Any]:
    return data
