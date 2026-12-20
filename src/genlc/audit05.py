"""T-AUDIT05: scientific-implementation and report-interface audit.

Historical reports are NEVER rewritten. This module re-derives the affected quantities from
the frozen inputs/reports and writes a separate correction ledger
(``reports/audit05_corrections.json``) that downstream stages (T-G08D, T-Q03, T-G10A) must read
before claiming any geometry or material advantage.

Checks
------
A. Report-interface contract scan (AST): every ``<var>.get("k1", {}).get("k2")`` / ``<var>["k"]``
   chain applied to a ``json.loads(Path("reports/X.json"))`` object is resolved against the
   actual report. Unresolvable paths silently become ``None`` and can turn real results into
   ``DATA_UNAVAILABLE`` (or worse, skip a gate).
B. Targeted scientific corrections (each with evidence, impact and status).
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy import stats
import yaml

from genlc.g05b import collect_provenance


# ------------------------------------------------------------------ A. interface scan
def _report_path_of(node: ast.AST) -> str | None:
    """Return 'reports/X.json' if ``node`` contains json.loads(Path('reports/X.json')...)."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "Path" and sub.args:
            a0 = sub.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, str) and a0.value.startswith("reports/") and a0.value.endswith(".json"):
                has_loads = any(
                    isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in ("loads", "load")
                    for c in ast.walk(node)
                )
                if has_loads:
                    return a0.value
    return None


def _chain(node: ast.AST) -> tuple[str | None, list[str]]:
    """Unroll x.get('a', {}).get('b') / x['a']['b'] into (root_name, ['a','b']); stop at dynamic keys."""
    keys: list[str] = []
    cur = node
    while True:
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute) and cur.func.attr == "get" and cur.args:
            k = cur.args[0]
            if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                return None, []
            keys.append(k.value)
            cur = cur.func.value
        elif isinstance(cur, ast.Subscript):
            k = cur.slice
            if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                return None, []
            keys.append(k.value)
            cur = cur.value
        elif isinstance(cur, ast.Name):
            return cur.id, list(reversed(keys))
        else:
            return None, []


def _resolve(obj: Any, keys: list[str]) -> tuple[bool, str]:
    cur = obj
    for i, k in enumerate(keys):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            avail = sorted(cur.keys())[:12] if isinstance(cur, dict) else type(cur).__name__
            return False, f"missing '{k}' at depth {i}; available: {avail}"
    return True, "ok"


def scan_report_interfaces(src_dir: str | Path = "src/genlc", root: str | Path = ".") -> dict[str, Any]:
    root = Path(root)
    findings: list[dict[str, Any]] = []
    n_checked = 0
    for py in sorted(Path(src_dir).glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        scopes = [tree] + [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        for scope in scopes:
            bindings: dict[str, str] = {}
            body_nodes = scope.body if hasattr(scope, "body") else []
            for stmt in body_nodes:
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                        rp = _report_path_of(sub.value)
                        if rp:
                            bindings[sub.targets[0].id] = rp
            if not bindings:
                continue
            seen: set[tuple[int, int]] = set()
            for sub in ast.walk(scope):
                if isinstance(sub, (ast.Call, ast.Subscript)):
                    name, keys = _chain(sub)
                    if not name or name not in bindings or not keys:
                        continue
                    # only evaluate the maximal chain (outermost node) once per source position
                    pos = (sub.lineno, sub.col_offset)
                    if pos in seen:
                        continue
                    seen.add(pos)
                    rp = root / bindings[name]
                    if not rp.exists():
                        continue
                    n_checked += 1
                    ok, why = _resolve(json.loads(rp.read_text(encoding="utf-8")), keys)
                    if not ok:
                        findings.append({"file": str(py.as_posix()), "line": sub.lineno, "report": bindings[name], "path": keys, "detail": why})
    # De-duplicate prefixes: keep the longest chain per (file,line)
    uniq: dict[tuple[str, int], dict[str, Any]] = {}
    for f in findings:
        k = (f["file"], f["line"])
        if k not in uniq or len(f["path"]) > len(uniq[k]["path"]):
            uniq[k] = f
    return {"n_chains_checked": n_checked, "n_unresolved": len(uniq), "unresolved": sorted(uniq.values(), key=lambda r: (r["file"], r["line"]))}


# ------------------------------------------------------------------ B. targeted checks
def _load(p: str) -> dict[str, Any]:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def diamond_bath_sites(r_bath_a: float, r_min_a: float = 2.2, a0_a: float = 3.567) -> np.ndarray:
    """Distances of all diamond lattice sites with r_min < r <= r_bath from a lattice site at the origin.

    Same geometry PyCCE builds from ``ase.build.bulk('C','diamond',cubic=True)`` with the NV at (0,0,0).
    """
    basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0],
                      [.25, .25, .25], [.25, .75, .75], [.75, .25, .75], [.75, .75, .25]], dtype=float)
    n = int(math.ceil(r_bath_a / a0_a)) + 1
    g = np.arange(-n, n + 1)
    cells = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    pts = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 3) * a0_a
    d = np.linalg.norm(pts, axis=1)
    return np.sort(d[(d > r_min_a) & (d <= r_bath_a)])


def audit_g08c_count_matching() -> dict[str, Any]:
    """Quantify how far G08C's 'exact volume-conserving' arms were from matched 13C counts."""
    g = _load("reports/g08c_geometry_vs_isotope.json")
    rows = []
    for name, arm in g["arms"].items():
        if not arm or arm.get("status") != "PASS":
            continue
        r_bath = arm["r_bath_a"]
        # G08C selected candidates with 2.2 < d <= r_bath + 0.5 (code) while conserving r_bath^3 volume.
        d = diamond_bath_sites(r_bath + 0.5)
        c_core, c_out, r_dep = arm["c_core"], arm["c_outer_compensated"], arm["r_dep_angstrom"]
        expected = float(np.sum(np.where(d < r_dep, c_core, c_out)))
        target = float(arm["c_bulk_target"] * len(d))
        rows.append({
            "arm": name,
            "n_candidate_sites": int(len(d)),
            "expected_13c_count": expected,
            "uniform_target_count": target,
            "count_mismatch_pct": 100.0 * (expected - target) / target,
            "binomial_sd_of_count": float(math.sqrt(np.sum(np.where(d < r_dep, c_core * (1 - c_core), c_out * (1 - c_out))))),
            "effective_bulk_concentration_pct": 100.0 * expected / len(d),
        })
    return {"rows": rows, "max_abs_mismatch_pct": max(abs(r["count_mismatch_pct"]) for r in rows)}


def power_analysis_g08c(effect_rel: float = 0.10, alpha: float = 0.05, power: float = 0.80, n_comparisons: int = 3) -> dict[str, Any]:
    g = _load("reports/g08c_geometry_vs_isotope.json")
    out = {}
    z_b = stats.norm.ppf(power)
    z_a = stats.norm.ppf(1 - alpha / (2 * n_comparisons))  # Bonferroni-conservative planning
    for name, arm in g["arms"].items():
        if not arm or arm.get("status") != "PASS":
            continue
        s = np.log(np.asarray(arm["t2_bath_samples_ms"], dtype=float))
        sd_log = float(np.std(s, ddof=1))
        delta = math.log(1 + effect_rel)
        n_req = int(math.ceil(2 * ((z_a + z_b) * sd_log / delta) ** 2))
        n_have = len(s)
        se = sd_log * math.sqrt(2.0 / n_have)
        achieved = float(stats.norm.cdf(delta / se - z_a))
        out[name] = {"sd_log_t2": sd_log, "n_per_arm_used": n_have, "n_per_arm_required": n_req, "achieved_power_for_10pct": achieved}
    return {"effect_rel": effect_rel, "alpha_familywise": alpha, "target_power": power, "arms": out}


def audit_g07c() -> dict[str, Any]:
    g07c = _load("reports/g07c_independent_validation.json")
    br = _load("reports/g06br_convergence.json")
    g6dr = _load("reports/g06dr_gipaw_hyperfine.json")
    ev = {e["id"]: e for e in g07c["evaluations"]}
    cal = yaml.safe_load(Path("data/experimental/calibration/diamond_nv_calibration.yaml").read_text(encoding="utf-8"))
    cal14 = next(r for r in cal["records"] if r["id"] == "CAL-14N-HF") if "records" in cal else None
    if cal14 is None:  # schema fallback
        cal14 = next(r for v in cal.values() if isinstance(v, list) for r in v if isinstance(r, dict) and r.get("id") == "CAL-14N-HF")
    a_par, a_perp = float(cal14["value"][0]) * 1e-6, float(cal14["value"][1]) * 1e-6
    a_iso = (a_par + 2 * a_perp) / 3.0

    gamma_pred = br["phonons"]["best_summary"]["optical_gamma_mean_cm_inv"]
    gamma_rel = 100.0 * (gamma_pred - 1332.5) / 1332.5
    n14_pred = g6dr["diamond_nv"]["N14_hyperfine_A_iso_mhz"]
    n14_rel = 100.0 * (n14_pred - a_iso) / a_iso

    corrected = []
    for e in g07c["evaluations"]:
        c = dict(e)
        if e["id"] == "VAL-G07B-DIAMOND-GAMMA-PHONON":
            c.update({"predicted": gamma_pred, "experimental": 1332.5, "rel_err_pct": gamma_rel, "preregistered_tol_pct": 5.0,
                      "status": "PASS" if abs(gamma_rel) <= 5.0 else "UNRESOLVED", "audit": "C1 interface fix: phonons.best_summary.optical_gamma_mean_cm_inv"})
        if e["id"] == "VAL-G07C-14N-HF-GIPAW":
            c.update({"experimental": a_iso, "exp_uncertainty": math.sqrt(float(cal14["uncertainty"][0]) ** 2 + 4 * float(cal14["uncertainty"][1]) ** 2) / 3 * 1e-6,
                      "rel_err_pct": n14_rel, "role": "CALIBRATION_OVERLAP",
                      "status": "CONSISTENCY_ONLY_NOT_INDEPENDENT",
                      "audit": "C2: -2.33 MHz was unsourced; frozen record CAL-14N-HF gives A_iso=-2.513 MHz and is a CALIBRATION record; 35% tol was not in PREREGISTERED_CRITERIA."})
        corrected.append(c)
    counts = {s: sum(1 for c in corrected if c["status"] == s) for s in sorted({c["status"] for c in corrected})}
    return {
        "original_counts": {s: sum(1 for e in g07c["evaluations"] if e["status"] == s) for s in sorted({e["status"] for e in g07c["evaluations"]})},
        "corrected_counts": counts,
        "corrected_evaluations": corrected,
        "n14_reference": {"A_par_mhz": a_par, "A_perp_mhz": a_perp, "A_iso_mhz": a_iso, "record": "CAL-14N-HF", "pred_mhz": n14_pred, "rel_err_pct": n14_rel,
                          "pred_dip_par_mhz": None, "exp_dip_par_mhz": a_par - a_iso},
    }


def audit_hardcoded_references() -> dict[str, Any]:
    """C7: compare experimental constants hard-coded in g07c.py with frozen YAML records."""
    recs: dict[str, Any] = {}
    for p in list(Path("data/experimental/validation").glob("*.yaml")) + list(Path("data/experimental/calibration").glob("*.yaml")):
        y = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        for v in y.values():
            if isinstance(v, list):
                for r in v:
                    if isinstance(r, dict) and "id" in r:
                        recs[r["id"]] = {"value": r.get("value"), "uncertainty": r.get("uncertainty"), "file": p.as_posix()}
    g07c = _load("reports/g07c_independent_validation.json")
    rows = []
    for e in g07c["evaluations"]:
        r = recs.get(e["id"])
        if e.get("experimental") is None:
            continue
        if r is None or r["value"] is None:
            rows.append({"id": e["id"], "hardcoded": e["experimental"], "frozen": None, "status": "NO_FROZEN_RECORD"})
            continue
        fv = float(r["value"][0] if isinstance(r["value"], list) else r["value"])
        scale = 1.0
        if abs(fv) > 0 and abs(e["experimental"]) > 0:
            ratio = abs(fv / e["experimental"])
            for s in (1.0, 1e3, 1e6, 1e-3, 1e-6):
                if abs(ratio / s - 1.0) < 1e-6:
                    scale = s
        match = abs(fv / scale - e["experimental"]) <= 1e-9 * max(1.0, abs(e["experimental"]))
        rows.append({"id": e["id"], "hardcoded": e["experimental"], "frozen": fv, "unit_scale": scale, "status": "MATCH" if match else "MISMATCH", "file": r["file"]})
    return {"rows": rows, "n_mismatch_or_missing": sum(1 for r in rows if r["status"] != "MATCH")}


def audit_doc_consistency() -> dict[str, Any]:
    """C6: summary documents must agree with the machine-readable report they cite."""
    g07c = _load("reports/g07c_independent_validation.json")
    detail = g07c["scientific_gates"]["G07C_2_preregistered_predictive_matrix"]["detail"]
    issues = []
    for doc in ("research/experiments/G06FR_TO_G09A.md", "memory/STATE.md", "research/EVIDENCE_MATRIX.md"):
        t = Path(doc).read_text(encoding="utf-8")
        if "5 PASS" in t and "2 DATA_UNAVAILABLE" in t:
            issues.append({"doc": doc, "claims": "5 PASS / 1 UNRESOLVED / 2 DATA_UNAVAILABLE", "report": detail})
    return {"report_detail": detail, "issues": issues}


def audit_freeze_manifests() -> dict[str, Any]:
    """C10: every SHA-256 in data/experimental/FREEZE_MANIFEST*.json must match the bytes on disk."""
    import hashlib

    rows = []
    for mp in sorted(Path("data/experimental").glob("FREEZE_MANIFEST*.json")):
        man = json.loads(mp.read_text(encoding="utf-8"))
        entries = []

        def _collect(o: Any) -> None:
            if isinstance(o, dict):
                if "path" in o and "sha256" in o:
                    entries.append(o)
                for v in o.values():
                    _collect(v)
            elif isinstance(o, list):
                for v in o:
                    _collect(v)

        _collect(man)
        for e in entries:
            p = Path(e["path"])
            raw = p.read_bytes() if p.exists() else b""
            lf = raw.replace(b"\r\n", b"\n")
            forms = {"raw": raw, "LF": lf, "CRLF": lf.replace(b"\n", b"\r\n")}
            hit = next((k for k, b in forms.items() if p.exists() and hashlib.sha256(b).hexdigest() == e["sha256"]), None)
            rows.append({"manifest": mp.as_posix(), "path": e["path"], "match": hit == "raw", "content_match": hit is not None,
                         "frozen_eol": None if hit is None else ("CRLF" if b"\r\n" in forms[hit] else "LF")})
    return {"n_entries": len(rows), "n_mismatch": sum(1 for r in rows if not r["match"]),
            "n_content_mismatch": sum(1 for r in rows if not r["content_match"]),
            "frozen_eol_counts": {k: sum(1 for r in rows if r["frozen_eol"] == k) for k in ("LF", "CRLF")},
            "mismatches": [r for r in rows if not r["match"]]}


def audit_pycce_field_frame() -> dict[str, Any]:
    """C12: BathCell.zdir=[111] rotates bath coordinates so z is the NV axis; a field vector
    B*(1,1,1)/sqrt(3) given in that rotated frame is 54.74 deg OFF the NV axis."""
    rows = []
    g6f = _load("reports/g06f_quantum_dynamics.json")
    for k, v in g6f.get("ramsey_t2star", {}).items():
        b = np.asarray(v.get("b_field_g", [0, 0, 0]), dtype=float)
        if np.linalg.norm(b) > 0:
            rows.append({"source": f"g06f.ramsey_t2star.{k}", "b_vec_g": b.tolist(),
                         "angle_to_nv_axis_deg": float(math.degrees(math.acos(abs(b[2]) / np.linalg.norm(b))))})
    code_hits = []
    for py in ("src/genlc/g06f.py", "src/genlc/g06fr.py", "src/genlc/g08c.py"):
        t = Path(py).read_text(encoding="utf-8")
        if "zdir = np.array([1.0, 1.0, 1.0])" in t:
            code_hits.append(py)
    return {"report_fields": rows, "modules_with_zdir_111": code_hits,
            "pycce_semantics": "pycce/bath/cell.py zdir setter: cell = inv(rotmatrix([0,0,1], cell@zdir)) @ cell -> generated coordinates have z || zdir."}


def run_audit05(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    iface = scan_report_interfaces()
    g07c = audit_g07c()
    counts = audit_g08c_count_matching()
    power = power_analysis_g08c()
    hard = audit_hardcoded_references()
    docs = audit_doc_consistency()
    manifests = audit_freeze_manifests()
    field = audit_pycce_field_frame()
    g6dr = _load("reports/g06dr_gipaw_hyperfine.json")
    n14_dip = g6dr["runs"]["nv63_paw_45ry"]["hyperfine"]["dipolar_tensors"]["1"]["principal_values_mhz"]
    n14_dip_par = float(sorted(n14_dip, key=abs)[-1])
    exp_dip_par = g07c["n14_reference"]["exp_dip_par_mhz"]

    corrections = [
        {"id": "C1", "severity": "HIGH", "area": "report-interface", "target": "src/genlc/g07c.py VAL-G07B-DIAMOND-GAMMA-PHONON",
         "finding": "Lookup br['phonons']['ph54']['gamma_optical_cm1'] does not exist in g06br_convergence.json, so a computed value was reported as DATA_UNAVAILABLE.",
         "evidence": next((f for f in iface["unresolved"] if f["report"] == "reports/g06br_convergence.json"), None),
         "corrected": {k: v for k, v in next(c for c in g07c["corrected_evaluations"] if c["id"] == "VAL-G07B-DIAMOND-GAMMA-PHONON").items() if k in ("predicted", "rel_err_pct", "status")},
         "status": "CORRECTED_IN_LEDGER"},
        {"id": "C2", "severity": "HIGH", "area": "validation-provenance", "target": "src/genlc/g07c.py VAL-G07C-14N-HF-GIPAW",
         "finding": "Experimental 14N A_iso = -2.33 +/- 0.02 MHz is hard-coded without a frozen record; the frozen CAL-14N-HF record gives A_iso = -2.513 MHz and is a CALIBRATION record (role leak). G06DR itself used -2.513 MHz. The 35% tolerance is not part of PREREGISTERED_CRITERIA.",
         "corrected": g07c["n14_reference"], "status": "RECLASSIFIED_CONSISTENCY_ONLY"},
        {"id": "C3", "severity": "MEDIUM", "area": "experimental-design", "target": "src/genlc/g08c.py _run_pycce_spatial_shell",
         "finding": "G08C described its arms as matched at 'EXACT' 13C count, but occupation was Bernoulli per site: counts matched only in expectation (continuous r^3 volume rule; expectation bias <= 0.41%), while each realization's count fluctuates with binomial SD ~5% (e.g. 362.6 +/- 18.9 spins at 1.1%). This count noise is comparable to the 10% effect size being tested.",
         "evidence": counts, "status": "SUPERSEDED_BY_T-G08D (exact-count design)"},
        {"id": "C4", "severity": "HIGH", "area": "statistics", "target": "reports/g08c_geometry_vs_isotope.json",
         "finding": "n=6 realizations/arm; achieved power to detect a 10% T2 gain is far below 0.8, so the G08C 'honest null' is inconclusive rather than evidence of no effect (no equivalence test was run).",
         "evidence": power, "status": "SUPERSEDED_BY_T-G08D (powered + TOST + confirmation set)"},
        {"id": "C5", "severity": "MEDIUM", "area": "model-assumption", "target": "src/genlc/g08c.py _sobol_saltelli_sensitivity",
         "finding": "Sobol S_T(R_dep)=0.003 is produced by a hard-coded proxy T2 *= (1 + 0.015 R_dep), not by simulation. It is an input assumption and must not be cited as evidence that geometry is irrelevant.",
         "status": "RELABELED_MODEL_ASSUMPTION"},
        {"id": "C6", "severity": "LOW", "area": "documentation", "target": "research/experiments/G06FR_TO_G09A.md",
         "finding": "Document states G07C '5 PASS, 1 UNRESOLVED, 2 DATA_UNAVAILABLE'; report says '6 PASS, 1 UNRESOLVED, 1 DATA_UNAVAILABLE'.",
         "evidence": docs, "status": "DOC_CORRECTED"},
        {"id": "C7", "severity": "MEDIUM", "area": "validation-provenance", "target": "src/genlc/g07c.py",
         "finding": "Experimental reference values are hard-coded in code instead of being read from frozen YAML records; values are cross-checked here.",
         "evidence": hard, "status": "CHECKED"},
        {"id": "C8", "severity": "MEDIUM", "area": "physics-validation", "target": "reports/g06dr_gipaw_hyperfine.json",
         "finding": "G06DR_3 PASS cites only 14N A_iso; the computed 14N dipolar anisotropy (largest |principal| value) does not reproduce experiment (A_par - A_iso).",
         "evidence": {"pred_dip_major_mhz": n14_dip_par, "exp_dip_par_mhz": exp_dip_par, "pred_principal_values_mhz": n14_dip},
         "status": "FLAGGED_UNRESOLVED"},
        {"id": "C10", "severity": "MEDIUM", "area": "reproducibility", "target": ".gitattributes / data/experimental",
         "finding": "Freeze manifests hash raw file bytes, but the raw bytes depend on the git line-ending checkout (core.autocrlf) and the committed manifests themselves mix CRLF and LF hashes (11 CRLF, 3 LF) of identical content; the test suite could silently rewrite FREEZE_MANIFEST.json.",
         "evidence": manifests,
         "resolution": "Committed manifests mix CRLF- and LF-byte hashes of the same YAML content, so no single checkout can match every raw hash. Integrity is verified on line-ending-normalized content; frozen YAML pinned to eol=crlf (majority convention); historical manifests left untouched.",
         "status": ("CONTENT_VERIFIED_EOL_MIXED" if manifests["n_content_mismatch"] == 0 else "OPEN_CONTENT_MISMATCH")},
        {"id": "C11", "severity": "HIGH", "area": "report-interface / reproducibility", "target": "src/genlc/g06dr.py run_g06dr_suite + dvc stage g06dr",
         "finding": "The committed g06dr report was produced by scripts/assemble_g06dr_report.py (1/(2S)-scaled, 'diamond_nv' schema). The DVC stage command only ran run_g06dr_suite, which stores RAW qe-gipaw values (2x too large for S=1) under a different schema, so 'dvc repro g06dr' would silently double all hyperfine constants and break the G07C lookup (diamond_nv missing). It also labels Felton/Doherty values as 'independent' although they are CALIBRATION records.",
         "fix": "New canonical genlc.gipaw_normalization.scale_gipaw_hyperfine used by T-G06DR2/T-G06H; dvc stage g06dr now runs the assembly script after the suite. Historical report untouched.",
         "status": "FIXED_FORWARD"},
        {"id": "C12", "severity": "HIGH", "area": "physics-implementation", "target": "src/genlc/g06f.py, g06fr.py, g08c.py (PyCCE set-up)",
         "finding": "Bath coordinates were generated with BathCell.zdir=[111] (z := NV axis) but the field was then given as B*(1,1,1)/sqrt(3) in that rotated frame, i.e. 54.74 deg off the NV axis, while reports describe 'B || [111]'. With no D term on the centre, the electron states are pinned to z while nuclei precess about the tilted field: this strongly enhances ESEEM and changes T2/T2* (G06F, G06FR, G08C, G07C coherence records).",
         "evidence": field, "fix": "T-G08D/T-G06FR2 rebuilt in an explicit NV frame with B along z (frame_version nv_frame_v2); historical reports untouched and flagged.",
         "status": "FIXED_FORWARD_HISTORICAL_FLAGGED"},
        {"id": "C9", "severity": "LOW", "area": "statistics", "target": "src/genlc/g08c.py",
         "finding": "Realizations whose stretched-exponential fit is non-finite are dropped silently (no failure count). T-G08D records every realization and uses an intention-to-analyse fallback (1/e crossing).",
         "status": "SUPERSEDED_BY_T-G08D"},
    ]
    gate_geometry_claims = "BLOCKED_UNTIL_T-G08D"
    return {
        "milestone": "AUDIT05",
        "status": "COMPLETE_WITH_CORRECTIONS",
        "provenance": collect_provenance(),
        "interface_scan": iface,
        "corrections": corrections,
        "g07c_corrected_counts": {"original": g07c["original_counts"], "corrected": g07c["corrected_counts"]},
        "g07c_corrected_evaluations": g07c["corrected_evaluations"],
        "downstream_gate": {
            "geometry_or_material_superiority_claims": gate_geometry_claims,
            "rule": "No geometry/material superiority claim may cite G08C or its Sobol R_dep index; T-G08D primary+confirmation tests must pass first.",
        },
        "policy": "Historical reports are preserved unchanged; this ledger supersedes the affected fields.",
        "runtime_s": time.perf_counter() - t0,
    }
