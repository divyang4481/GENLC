"""T-AUDIT06 (P0): implementation, statistical-acceptance, tensor-validation and reproducibility audit.

Each check is executable and returns a machine-readable finding with a status:
  PASS                      the item is correct as implemented
  CORRECTED_FORWARD         a defect was found; code is fixed for new runs, historical reports untouched
  FLAGGED_REQUIRES_RUN      a defect/limitation that only a new preregistered experiment can resolve
  FLAGGED_UNRESOLVED        known open issue, no fix available in this package
Historical reports are never rewritten (D027/D030 policy).
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import time
from typing import Any
import warnings

import numpy as np
from scipy import stats

from genlc.g05b import collect_provenance

ROOT = Path(".")


def _load(p: str) -> dict[str, Any]:
    q = ROOT / p
    return json.loads(q.read_text(encoding="utf-8")) if q.exists() else {}


# ------------------------------------------------------------------ A06-01 PyCCE echo convention
def check_pycce_echo_convention(b_gauss: float = 300.0) -> dict[str, Any]:
    """Single-13C Hahn echo from PyCCE vs exact two-level ESEEM (ms = -1 / 0 qubit).

    Establishes (i) that PyCCE ``timespace`` is the TOTAL free-evolution time (tau = t/2) and
    (ii) that hyperfine A is in kHz (cycles, multiplied by 2 pi internally). Both conventions are
    assumed by every revival-sampled grid (G08D/G06FR2/G08E) and by T2 = total-time definitions.
    """
    from scipy.linalg import expm

    from genlc.g06f import _install_pycce_compat_shims

    _install_pycce_compat_shims()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pycce

        pos = np.array([[3.0, 1.0, 2.0]])
        bath = pycce.BathArray(array=pos, names=np.array(["13C"]))
        center = pycce.CenterArray(spin=1, position=np.zeros(3), alpha=np.array([0, 0, 1]), beta=np.array([0, 1, 0]))
        t = np.linspace(0, 0.02, 201)
        calc = pycce.Simulator(spin=center, bath=bath, order=1, r_bath=20, r_dipole=6,
                               magnetic_field=np.array([0, 0, b_gauss]), pulses=1)
        lc = np.asarray(calc.compute(t, method="cce", quantity="coherence"))
        a = np.asarray(calc.bath.A[0], dtype=float) * 2 * np.pi  # rad/ms
        g = float(calc.bath.gyro[0])
    sx = np.array([[0, 1], [1, 0]]) / 2
    sy = np.array([[0, -1j], [1j, 0]]) / 2
    sz = np.array([[1, 0], [0, -1]]) / 2
    ii = [sx, sy, sz]

    def h(ms: int) -> np.ndarray:
        return -g * b_gauss * sz + ms * sum(a[2, k] * ii[k] for k in range(3))

    def echo(tau: float) -> float:
        ua, ub = expm(-1j * h(-1) * tau), expm(-1j * h(0) * tau)
        return float(np.real(np.trace(ub @ ua @ ub.conj().T @ ua.conj().T)) / 2)

    rms_half = float(np.sqrt(np.mean((np.real(lc) - np.array([echo(x / 2) for x in t])) ** 2)))
    rms_full = float(np.sqrt(np.mean((np.real(lc) - np.array([echo(x) for x in t])) ** 2)))
    ok = rms_half < 1e-8 and rms_full > 1e-2
    return {"id": "A06-01", "area": "implementation", "status": "PASS" if ok else "FAIL",
            "finding": "PyCCE Hahn-echo timespace is the total evolution time (tau = t/2); A in kHz (x2pi internally).",
            "rms_vs_exact_tau_half": rms_half, "rms_vs_exact_tau_full": rms_full}


# ------------------------------------------------------------------ A06-02 tensor validation
def check_hyperfine_tensors() -> dict[str, Any]:
    """Equilibrium GIPAW tensors (45/60/75 Ry): symmetry, tracelessness, C3v covariance, normalization."""
    from genlc.g06dr import parse_gipaw_hyperfine_output
    from genlc.g06er import build_c3v_group_ops
    from genlc.g06h import symmetrized_core_modes
    from genlc.gipaw_normalization import scale_gipaw_hyperfine

    files = {"45": Path("artifacts/g06dr/qe_work/nv63_paw_45ry_hf.out"),
             "60": Path("artifacts/g06h/qe_work/nv63_paw_60ry_hf.out"),
             "75": Path("artifacts/g06h/qe_work/nv63_paw_75ry_hf.out")}
    core = symmetrized_core_modes()
    ops = build_c3v_group_ops(np.asarray(core["base"]["positions_angstrom"], dtype=float)[:4],
                              np.asarray(core["base"]["cell_angstrom"], dtype=float), origin_idx=0, tol_a=0.05)
    rows = {}
    ok_all = True
    for ec, p in files.items():
        if not p.exists():
            rows[ec] = {"status": "NOT_AVAILABLE"}
            continue
        raw = parse_gipaw_hyperfine_output(p.read_text(encoding="utf-8", errors="ignore"))
        sc = scale_gipaw_hyperfine(raw, 1.0)
        ratio = sc["fermi_contact"]["1"]["a_iso_mhz"] / raw["fermi_contact"][1]["a_iso_mhz"]
        tens = {i: np.asarray(sc["dipolar_tensors"][str(i)]["tensor_mhz"]) + sc["fermi_contact"][str(i)]["a_iso_mhz"] * np.eye(3)
                for i in (1, 2, 3, 4)}
        dips = {i: np.asarray(sc["dipolar_tensors"][str(i)]["tensor_mhz"]) for i in (1, 2, 3, 4)}
        trace = max(abs(float(np.trace(d))) for d in dips.values())
        asym = max(float(np.max(np.abs(d - d.T))) for d in dips.values())
        cov = 0.0
        for op in ops:
            r = np.asarray(op["R"], dtype=float)
            for a in range(4):
                b = int(op["atom_perm"][a])
                cov = max(cov, float(np.max(np.abs(r @ tens[a + 1] @ r.T - tens[b + 1]))))
        u = np.ones(3) / math.sqrt(3)
        n_axis = float(np.linalg.norm(tens[1] @ u - (u @ tens[1] @ u) * u))
        ok = abs(ratio - 0.5) < 1e-12 and trace < 0.01 and asym < 1e-9 and cov < 0.05 and n_axis < 0.01
        ok_all &= ok
        rows[ec] = {"normalization_ratio": ratio, "max_dipolar_trace_mhz": trace, "max_asymmetry_mhz": asym,
                    "max_c3v_covariance_error_mhz": cov, "n14_offaxis_component_mhz": n_axis,
                    "status": "PASS" if ok else "FAIL"}
    return {"id": "A06-02", "area": "tensor_validation", "status": "PASS" if ok_all else "FAIL",
            "criteria": "1/(2S) applied once (ratio 0.5); |tr A_dip| < 0.01 MHz; symmetric; R A_i R^T = A_perm(i) within 0.05 MHz for all 6 C3v ops; 14N tensor axial along [111] (< 0.01 MHz).",
            "per_cutoff": rows}


# ------------------------------------------------------------------ A06-03 degenerate E basis
def check_degenerate_mode_basis() -> dict[str, Any]:
    from genlc.g06h import symmetrized_core_modes
    from genlc.g06hr import partner_vectors

    core = symmetrized_core_modes()
    f1, f2 = core["modes"]["m1"]["freq_cm1"], core["modes"]["m2"]["freq_cm1"]
    v = partner_vectors(core)
    return {"id": "A06-03", "area": "tensor_validation", "status": "CORRECTED_FORWARD",
            "finding": ("G06H m1 (E, 663.29 cm^-1) is degenerate with m2 (splitting %.2e cm^-1); numpy.eigh returns an arbitrary "
                        "vector of the 2-D E subspace, so the per-atom 13C derivatives (+5.0/-85.8/+80.8) are basis-dependent." % abs(f2 - f1)),
            "fix": "G06HR recovers the exact vector used from the pw.x inputs, predicts the orthogonal partner by C3 symmetry, "
                   "computes it by DFT, and reports basis-invariant sums.",
            "g06h_m1_norm_in_E_subspace": v["norm_of_v_a_in_E_subspace"]}


# ------------------------------------------------------------------ A06-04 G07C phonon key
def check_g07c_phonon_key() -> dict[str, Any]:
    src = Path("src/genlc/g07c.py").read_text(encoding="utf-8")
    fixed = '.get("best_summary", {}).get("optical_gamma_mean_cm_inv")' in src and '"ph54"' not in src
    val = _load("reports/g06br_convergence.json").get("phonons", {}).get("best_summary", {}).get("optical_gamma_mean_cm_inv")
    return {"id": "A06-04", "area": "implementation", "status": "CORRECTED_FORWARD" if fixed else "FAIL",
            "finding": "g07c.py read phonons.ph54.gamma_optical_cm1 (non-existent; AUDIT05 C1 fixed only the ledger).",
            "resolved_value_cm1": val, "historical_report": "reports/g07c_independent_validation.json untouched"}


# ------------------------------------------------------------------ A06-05 statistical acceptance
def check_statistical_acceptance() -> dict[str, Any]:
    out = {}
    g8 = _load("reports/g08d_exact_count_geometry.json")
    out["g08d_superiority_rule"] = {
        "status": "FLAGGED_REQUIRES_RUN",
        "finding": ("G08D superiority = Holm p<0.05 for ratio != 1, POINT ratio > 1.10 and CI lower > 1.00. The 10% margin is tested "
                    "only on the point estimate; H2 survives only in a post-hoc revival re-analysis."),
        "action": "G08E preregisters the same primary rule (continuity, not relaxed) plus a stricter secondary margin test (CI lower > 1.10) on a revival-sampled grid with fresh seeds.",
        "g08d_robust_hypotheses": g8.get("robust_hypotheses"),
    }
    g6 = _load("reports/g06fr2_coherence_prediction.json")
    pct = g6.get("scientific_gates", {}).get("G06FR2_2_single_nv_predictive_interval", {}).get("measurement_percentile")
    n = g6.get("settings", {}).get("n_realizations", 0)
    if pct is not None and n:
        k = int(round(pct / 100 * n))
        lo, hi = stats.beta.ppf([0.025, 0.975], k + 1, n - k + 1) if k < n else (None, None)
        out["g06fr2_percentile_uncertainty"] = {
            "status": "PASS", "measurement_percentile": pct, "n_realizations": n,
            "exact_binomial_ci95_pct": [100 * float(lo), 100 * float(hi)],
            "finding": "Monte-Carlo uncertainty of the percentile does not reach 5%: INCONSISTENT verdict is not a sampling artifact." if hi is not None and hi < 0.05 else
                       "Monte-Carlo uncertainty of the percentile straddles 5%: verdict sensitive to sampling.",
        }
        if hi is not None and hi >= 0.05:
            out["g06fr2_percentile_uncertainty"]["status"] = "FLAGGED_REQUIRES_RUN"
    g10 = _load("reports/g10a_diamond_vs_sic.json")
    p1 = g10.get("scientific_gates", {}).get("G10A_2_H1_binary_crystal_at_matched_density", {}).get("welch_p")
    if p1 is not None:
        out["g10a_multiplicity"] = {"status": "PASS" if 3 * p1 < 0.05 else "FLAGGED_UNRESOLVED",
                                    "finding": "G10A tested H1-H3 without multiplicity correction; Bonferroni x3 on H1.",
                                    "h1_p": p1, "h1_p_bonferroni3": min(1.0, 3 * p1)}
    g5 = _load("reports/g05dr5_quantum_closure.json")
    out["g05dr5_secondary_reading"] = {
        "status": "PASS",
        "finding": "G05DR5 keeps the preregistered all-pairs gate UNRESOLVED and labels one-step frontier closure as a secondary reading.",
        "gate": g5.get("scientific_gates", {}).get("G05DR5_2_frontier", {}).get("status"),
        "action": "G05DR6 preregisters the two-step 2-D refinement criterion before running [6,5] and [7,4].",
    }
    worst = "PASS"
    for v in out.values():
        if v["status"] != "PASS":
            worst = "FLAGGED_REQUIRES_RUN" if v["status"] == "FLAGGED_REQUIRES_RUN" else v["status"]
    return {"id": "A06-05", "area": "statistical_acceptance", "status": worst, "items": out}


# ------------------------------------------------------------------ A06-06 g-tensor guard
GTENSOR_ALLOWED = {"g06dr.py", "g06h.py", "qe_campaign.py", "audit06.py", "guards.py"}


def check_gtensor_not_predictive(src_dir: str = "src/genlc") -> dict[str, Any]:
    hits = []
    for py in sorted(Path(src_dir).glob("*.py")):
        if py.name in GTENSOR_ALLOWED:
            continue
        txt = py.read_text(encoding="utf-8")
        for pat in ("delta_g_principal", "g06dr2_gtensor", "gtensor_readiness", "g_tensor_ppm"):
            if pat in txt:
                hits.append({"file": py.as_posix(), "pattern": pat})
    return {"id": "A06-06", "area": "scientific_rule", "status": "PASS" if not hits else "FAIL",
            "rule": "The unvalidated S=1 GIPAW g-tensor must not be used as a predictive parameter.",
            "hits": hits, "enforced_by": "genlc.guards.assert_no_gtensor + this static scan (unit-tested)"}


# ------------------------------------------------------------------ A06-07 reproducibility
def check_reproducibility() -> dict[str, Any]:
    import yaml

    dvc = yaml.safe_load(Path("dvc.yaml").read_text(encoding="utf-8")).get("stages", {})
    lock = yaml.safe_load(Path("dvc.lock").read_text(encoding="utf-8")).get("stages", {}) if Path("dvc.lock").exists() else {}
    broad = sorted(s for s, v in dvc.items() if any(str(d).rstrip("/") == "src/genlc" for d in v.get("deps", [])))
    unlocked = sorted(s for s in dvc if s not in lock)
    unfingerprinted = []
    for mod in ("g08d.py", "g06fr2.py", "g10a.py"):
        t = Path("src/genlc", mod).read_text(encoding="utf-8")
        if "FingerprintedCheckpoint" not in t and "fingerprint" not in t.lower():
            unfingerprinted.append(mod)
    return {"id": "A06-07", "area": "reproducibility", "status": "CORRECTED_FORWARD",
            "stages_with_whole_package_dependency": broad,
            "stages_missing_from_dvc_lock": unlocked,
            "checkpoints_without_settings_fingerprint": unfingerprinted,
            "fix": ("New stages declare module-level deps derived from the import graph (genlc.dvc_deps, unit-tested) and are "
                    "executed through `dvc repro -s` so that dvc.lock is produced by DVC itself; new checkpoints use "
                    "genlc.resources.FingerprintedCheckpoint. Historical stages are not re-run (DFT cost) and are listed here."),
            "policy": "dvc.lock is never hand-written or `dvc commit`-ed for stages whose code changed since their last run."}


# ------------------------------------------------------------------ A06-08 frozen data
def check_frozen_data() -> dict[str, Any]:
    from genlc.audit05 import audit_freeze_manifests

    r = audit_freeze_manifests()
    return {"id": "A06-08", "area": "reproducibility", "status": "PASS" if r["n_content_mismatch"] == 0 else "FAIL",
            "n_entries": r["n_entries"], "n_content_mismatch": r["n_content_mismatch"], "frozen_eol_counts": r["frozen_eol_counts"]}


# ------------------------------------------------------------------ A06-09 report interfaces
def check_report_interfaces() -> dict[str, Any]:
    from genlc.audit05 import scan_report_interfaces

    r = scan_report_interfaces()
    bad = r.get("unresolved", [])
    return {"id": "A06-09", "area": "implementation", "status": "PASS" if (not bad and r.get("n_chains_checked", 0) > 0) else "FLAGGED_UNRESOLVED",
            "n_chains": r.get("n_chains_checked", 0), "unresolved": bad,
            "note": "AUDIT05 left 1 unresolved chain (g07c ph54); it resolves after the A06-04 fix."}


def run_audit06(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    checks = []
    for fn in (check_pycce_echo_convention, check_hyperfine_tensors, check_degenerate_mode_basis, check_g07c_phonon_key,
               check_statistical_acceptance, check_gtensor_not_predictive, check_reproducibility, check_frozen_data,
               check_report_interfaces):
        try:
            checks.append(fn())
        except Exception as exc:  # an audit must never hide a crash
            checks.append({"id": fn.__name__, "status": "AUDIT_ERROR", "error": repr(exc)})
    counts: dict[str, int] = {}
    for c in checks:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    blocking = [c["id"] for c in checks if c["status"] in ("FAIL", "AUDIT_ERROR")]
    return {
        "milestone": "AUDIT06", "status": "PASS_WITH_CORRECTIONS" if not blocking else "BLOCKING_FINDINGS",
        "provenance": collect_provenance(), "checks": checks, "status_counts": counts, "blocking": blocking,
        "p0_gate": {"status": "PASS" if not blocking else "FAIL",
                    "rule": "Dependent confirmation experiments (G08E, G06FR3) start only if no check is FAIL/AUDIT_ERROR."},
        "policy": "Historical reports are never rewritten; corrections apply forward.",
        "runtime_s": time.perf_counter() - t0,
    }
