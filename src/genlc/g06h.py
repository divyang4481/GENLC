"""T-G06DR2 + T-G06H: hyperfine cutoff convergence, g-tensor readiness, and dA/dQ.

T-G06DR2 (preregistered, see research/experiments/G06DR2_G06H.md):
  * PAW 63-atom NV- GIPAW hyperfine at ecutwfc = 45 (existing G06DR), 60, 75 Ry.
  * Convergence criterion: |A(60)-A(75)| <= 0.05 MHz for 14N A_iso and <= 1.0 MHz for
    first-shell 13C A_iso and A_dip_zz (relative <= 1%). Otherwise UNRESOLVED.
  * g-tensor readiness: one NC-GIPAW g_tensor attempt with a hard wall-time limit; status is
    READY (finished), RESOURCE_LIMITED (timeout), or METHOD_FAIL. No g-values are claimed
    unless the job prints JOB DONE.

T-G06H (first-principles hyperfine-phonon derivatives):
  * Central finite differences of the GIPAW hyperfine tensors along exact C3v-symmetrized
    clamped-core normal coordinates (G06C-R 12x12 core Hessian -> G06E-R projectors).
  * Modes: m0 (N-dominated A1), m3 (C-dominated A1) at dQ = 0.05 and 0.10 A*sqrt(amu)
    (linearity check), m1 (E) at dQ = 0.05.
  * Selection rules (C3v): for an A1 displacement the 14N tensor must remain axial (no
    in-plane anisotropy), and the three first-shell 13C must remain equivalent; for an E
    displacement the 13C equivalence must break at first order.
  * Linearity criterion: relative difference of dA/dQ between dQ=0.05 and 0.10 <= 10%.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from genlc.first_principles.nv_defect_analysis import MASS_AMU
from genlc.first_principles.qe_runner import windows_to_wsl_path
from genlc.g05b import collect_provenance
from genlc.g06d import load_relaxed_nv63_structure
from genlc.g06dr import parse_gipaw_gtensor_output, parse_gipaw_hyperfine_output
from genlc.g06e import _displace_structure, _zpf_q_ang_sqrt_amu
from genlc.g06er import _diagonalize_mass_weighted, build_c3v_group_ops, build_c3v_irrep_projectors, symmetrize_matrix_c3v
from genlc.gipaw_normalization import scale_gipaw_hyperfine
from genlc.qe_campaign import GipawJob, parse_wall_seconds, read_campaign_log, write_campaign

PAW_C = "C.pbe-n-kjpaw_psl.1.0.0.UPF"
PAW_N = "N.pbe-n-kjpaw_psl.1.0.0.UPF"
NC_DIR_WSL = "/home/dpanc/qe_gipaw_build/qe-gipaw/pseudo"

PREREG = {
    "cutoffs_ry": [45.0, 60.0, 75.0],
    "tol_n14_aiso_mhz": 0.05,
    "tol_c13_abs_mhz": 1.0,
    "tol_c13_rel": 0.01,
    "fd_modes": {"m0": [0.05, 0.10], "m3": [0.05, 0.10], "m1": [0.05]},
    "linearity_rel_tol": 0.10,
    "c3v_a1_n14_inplane_tol_mhz": 0.01,
    "c3v_a1_c13_equiv_tol_mhz": 0.05,
    "gtensor_timeout_s": 5400,
    "job_timeout_s": 4800,
}

N14_EXP = {"A_par_mhz": -2.14, "A_perp_mhz": -2.70, "A_iso_mhz": (-2.14 + 2 * -2.70) / 3.0, "source": "CAL-14N-HF (Felton 2009 / Doherty 2013)"}


def symmetrized_core_modes() -> dict[str, Any]:
    """Exact-C3v symmetrized 4-atom clamped-core modes (reuses G06E-R machinery)."""
    base = load_relaxed_nv63_structure()
    pos4 = np.asarray(base["positions_angstrom"][:4], dtype=float)
    cell = np.asarray(base["cell_angstrom"], dtype=float)
    symbols4 = list(base["symbols"][:4])
    masses4 = np.array([MASS_AMU[s] for s in symbols4], dtype=float)
    g6cr = json.loads(Path("reports/g06cr_defect_results.json").read_text(encoding="utf-8"))
    fc = np.asarray(g6cr["local_vibrational_modes"]["nv_core_partial_hessian"]["force_constant_matrix_ev_a2"], dtype=float)
    fc = 0.5 * (fc + fc.T)
    ops = build_c3v_group_ops(pos4, cell, origin_idx=0, tol_a=0.05)
    projs = build_c3v_irrep_projectors(ops, 4)
    fc_sym = symmetrize_matrix_c3v(fc, ops, 4)
    _, f_cm1, evecs = _diagonalize_mass_weighted(fc_sym, masses4)
    modes = {}
    for k in range(12):
        e = evecs[:, k]
        w = {g: float(e @ projs[g] @ e) for g in ("A1", "A2", "E")}
        modes[f"m{k}"] = {
            "freq_cm1": float(f_cm1[k]),
            "irrep_weights": w,
            "dominant_irrep": max(w, key=w.get),
            "nitrogen_weight": float(np.sum(e[:3] ** 2)),
            "eigenvector": e.tolist(),
        }
    return {"base": base, "masses4": masses4.tolist(), "active_indices": [0, 1, 2, 3], "modes": modes}


def _fd_tag(mode: str, dq: float, sign: int) -> str:
    return f"nv63_paw45_{mode}_{'p' if sign > 0 else 'm'}{int(round(dq * 1000)):03d}"


def build_jobs(work_dir: Path, include_gtensor: bool = True) -> list[GipawJob]:
    core = symmetrized_core_modes()
    base = core["base"]
    paw_dir = windows_to_wsl_path(Path("data/pseudopotentials"))
    jobs: list[GipawJob] = []
    for ec in PREREG["cutoffs_ry"][1:]:
        jobs.append(GipawJob(f"nv63_paw_{int(ec)}ry", base, paw_dir, PAW_C, PAW_N, ec, "hyperfine", PREREG["job_timeout_s"]))
    for mode, dqs in PREREG["fd_modes"].items():
        ev = np.asarray(core["modes"][mode]["eigenvector"], dtype=float)
        for dq in dqs:
            for sgn in (+1, -1):
                st = _displace_structure(
                    {**base, "positions_angstrom": np.asarray(base["positions_angstrom"], dtype=float).copy()},
                    core["active_indices"], core["masses4"], ev, sgn * dq,
                )
                jobs.append(GipawJob(_fd_tag(mode, dq, sgn), st, paw_dir, PAW_C, PAW_N, 45.0, "hyperfine", PREREG["job_timeout_s"]))
    if include_gtensor:
        # NC-GIPAW g-tensor readiness attempt (reuses the G06DR NC SCF tag if present via cache).
        jobs.append(GipawJob("nv63_nc_45ry_gt", base, NC_DIR_WSL, "C.pbe-tm-gipaw.UPF", "N.pbe-tm-gipaw.UPF", 45.0, "g_tensor", PREREG["gtensor_timeout_s"]))
    return jobs


def prepare_campaign(work_dir: str | Path = "artifacts/g06h/qe_work", include_gtensor: bool = True) -> Path:
    work = Path(work_dir)
    jobs = build_jobs(work, include_gtensor)
    return write_campaign(work, jobs)


# ---------------------------------------------------------------- assembly / analysis
def _hf_summary(hf: dict[str, Any]) -> dict[str, Any] | None:
    if not hf or not hf.get("job_done"):
        return None
    fc = hf.get("fermi_contact", {})
    dip = hf.get("dipolar_tensors", {})
    n_iso = fc.get("1", {}).get("a_iso_mhz")
    c_iso = [fc.get(str(i), {}).get("a_iso_mhz") for i in (2, 3, 4)]
    n_t = np.asarray(dip.get("1", {}).get("tensor_mhz", np.zeros((3, 3))), dtype=float)
    c_dzz = [max(dip.get(str(i), {}).get("principal_values_mhz", [float("nan")]), key=abs) for i in (2, 3, 4)]
    # 14N in-plane anisotropy relative to [111]: eigenvalues of the tensor projected perpendicular to [111]
    u = np.ones(3) / math.sqrt(3.0)
    p_perp = np.eye(3) - np.outer(u, u)
    tp = p_perp @ n_t @ p_perp
    w = np.sort(np.linalg.eigvalsh(tp))[1:]  # drop the ~0 eigenvalue along u
    return {
        "N14_A_iso_mhz": n_iso,
        "N14_A_dip_tensor_mhz": n_t.tolist(),
        "N14_A_dip_par_mhz": float(u @ n_t @ u),
        "N14_inplane_anisotropy_mhz": float(abs(w[1] - w[0])) if len(w) == 2 else float("nan"),
        "C13_shell1_A_iso_mhz": c_iso,
        "C13_shell1_A_dip_major_mhz": c_dzz,
        "C13_shell1_iso_spread_mhz": float(np.nanmax(c_iso) - np.nanmin(c_iso)) if all(v is not None for v in c_iso) else float("nan"),
    }


def _load_hf(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    raw = parse_gipaw_hyperfine_output(path.read_text(encoding="utf-8", errors="ignore"))
    return _hf_summary(scale_gipaw_hyperfine(raw, spin_s=1.0))


def assemble_g06dr2_g06h(work_dir: str | Path = "artifacts/g06h/qe_work", g06dr_work: str | Path = "artifacts/g06dr/qe_work") -> dict[str, Any]:
    t0 = time.perf_counter()
    work = Path(work_dir)
    ref45 = _load_hf(Path(g06dr_work) / "nv63_paw_45ry_hf.out")
    log = read_campaign_log(work)

    # ---------------- T-G06DR2 cutoff convergence
    cut = {"45": ref45}
    for ec in (60, 75):
        cut[str(ec)] = _load_hf(work / f"nv63_paw_{ec}ry_hf.out")
    conv: dict[str, Any] = {"values": cut}
    if cut["60"] and cut["75"]:
        dn = abs(cut["75"]["N14_A_iso_mhz"] - cut["60"]["N14_A_iso_mhz"])
        dc = abs(float(np.mean(cut["75"]["C13_shell1_A_iso_mhz"])) - float(np.mean(cut["60"]["C13_shell1_A_iso_mhz"])))
        dcd = abs(float(np.mean(cut["75"]["C13_shell1_A_dip_major_mhz"])) - float(np.mean(cut["60"]["C13_shell1_A_dip_major_mhz"])))
        c_ref = abs(float(np.mean(cut["75"]["C13_shell1_A_iso_mhz"])))
        ok_n = dn <= PREREG["tol_n14_aiso_mhz"]
        ok_c = dc <= max(PREREG["tol_c13_abs_mhz"], PREREG["tol_c13_rel"] * c_ref) and dcd <= PREREG["tol_c13_abs_mhz"]
        conv.update({
            "delta_60_75": {"N14_A_iso_mhz": dn, "C13_A_iso_mhz": dc, "C13_A_dip_major_mhz": dcd},
            "status": "PASS" if (ok_n and ok_c) else "UNRESOLVED",
        })
        best = cut["75"]
        conv["best_vs_experiment"] = {
            "N14_A_iso_pred_mhz": best["N14_A_iso_mhz"],
            "N14_A_iso_exp_mhz": N14_EXP["A_iso_mhz"],
            "N14_A_iso_rel_err_pct": 100.0 * (best["N14_A_iso_mhz"] - N14_EXP["A_iso_mhz"]) / N14_EXP["A_iso_mhz"],
            "N14_A_dip_par_pred_mhz": best["N14_A_dip_par_mhz"],
            "N14_A_dip_par_exp_mhz": (N14_EXP["A_par_mhz"] - N14_EXP["A_iso_mhz"]),
            "note": "Experimental reference is a CALIBRATION record; comparison is a consistency check, not independent validation.",
        }
    else:
        conv["status"] = "NOT_RUN_OR_INCOMPLETE"

    # ---------------- g-tensor readiness
    g_out = work / "nv63_nc_45ry_gt_g.out"
    g_rows = [r for r in log if r["tag"] == "nv63_nc_45ry_gt"]
    if g_out.exists() and "JOB DONE." in g_out.read_text(encoding="utf-8", errors="ignore"):
        parsed = parse_gipaw_gtensor_output(g_out.read_text(encoding="utf-8", errors="ignore"))
        g_status = {"status": "READY_EXECUTED", "parsed": parsed,
                    "restart_note": "gipaw.x restarted from the checkpoint of an earlier run that crashed while printing (FORMAT bug, scripts/patch_gipaw_suscept_format.sh).",
                    "benchmark": "Patched gipaw.x reproduces the official KCl:O2- g-tensor test (Paratec SOO diagonal 257.0/4318.8/99436.8 vs reference 241.0/4327.4/98139.9 ppm).",
                    "plausibility": ("NOT_PHYSICALLY_VALIDATED" if max(abs(x) for x in parsed.get("delta_g_principal_ppm", [0.0])) > 2000.0 else "ORDER_OF_MAGNITUDE_OK"),
                    "plausibility_note": ("NV- ground-state g is close to the free-electron value (|Delta g| of order 1e2-1e3 ppm; not a frozen benchmark). "
                                          "The GIPAW g-tensor formalism targets S=1/2 doublets; for the S=1 triplet with NC pseudopotentials in a 63-atom cell the "
                                          "printed Delta g is not interpreted physically.")}
    elif any(r["status"] == "TIMEOUT" for r in g_rows):
        g_status = {"status": "RESOURCE_LIMITED", "detail": f"NC-GIPAW g_tensor exceeded preregistered {PREREG['gtensor_timeout_s']} s wall limit on 4 WSL2 threads."}
    elif g_rows:
        g_status = {"status": "METHOD_FAIL_OR_INCOMPLETE", "log": g_rows}
    else:
        g_status = {"status": "NOT_RUN"}
    g_status["log"] = g_rows

    # ---------------- T-G06H finite-difference derivatives
    core = symmetrized_core_modes()
    fd: dict[str, Any] = {}
    for mode, dqs in PREREG["fd_modes"].items():
        mi = core["modes"][mode]
        rows = []
        for dq in dqs:
            hp = _load_hf(work / f"{_fd_tag(mode, dq, +1)}_hf.out")
            hm = _load_hf(work / f"{_fd_tag(mode, dq, -1)}_hf.out")
            if not (hp and hm):
                rows.append({"dq": dq, "status": "NOT_RUN_OR_INCOMPLETE"})
                continue
            d = lambda key: (np.asarray(hp[key], dtype=float) - np.asarray(hm[key], dtype=float)) / (2.0 * dq)  # noqa: E731
            curv = None
            if ref45:
                curv = float((hp["N14_A_iso_mhz"] + hm["N14_A_iso_mhz"] - 2 * ref45["N14_A_iso_mhz"]) / dq ** 2)
            rows.append({
                "dq": dq,
                "status": "PASS",
                "dA_N14_iso_dQ": float(d("N14_A_iso_mhz")),
                "dA_N14_dip_par_dQ": float(d("N14_A_dip_par_mhz")),
                "dA_C13_iso_dQ_per_atom": d("C13_shell1_A_iso_mhz").tolist(),
                "dA_C13_dip_major_dQ_per_atom": d("C13_shell1_A_dip_major_mhz").tolist(),
                "d2A_N14_iso_dQ2": curv,
                "N14_inplane_anisotropy_plus_mhz": hp["N14_inplane_anisotropy_mhz"],
                "C13_iso_spread_plus_mhz": hp["C13_shell1_iso_spread_mhz"],
            })
        ok_rows = [r for r in rows if r["status"] == "PASS"]
        lin = None
        if len(ok_rows) == 2:
            a, b = ok_rows[0]["dA_N14_iso_dQ"], ok_rows[1]["dA_N14_iso_dQ"]
            c_a = float(np.mean(ok_rows[0]["dA_C13_iso_dQ_per_atom"]))
            c_b = float(np.mean(ok_rows[1]["dA_C13_iso_dQ_per_atom"]))
            lin = {
                "N14_rel_diff": abs(a - b) / max(abs(b), 1e-9),
                "C13_mean_rel_diff": abs(c_a - c_b) / max(abs(c_b), 1e-9),
            }
            lin["status"] = "PASS" if max(lin.values()) <= PREREG["linearity_rel_tol"] else "UNRESOLVED_NONLINEAR"
        sel = None
        if ok_rows:
            r0 = ok_rows[0]
            if mi["dominant_irrep"] == "A1":
                sel = {
                    "expect": "A1: 14N stays axial, three 13C stay equivalent",
                    "N14_inplane_anisotropy_mhz": r0["N14_inplane_anisotropy_plus_mhz"],
                    "C13_iso_spread_mhz": r0["C13_iso_spread_plus_mhz"],
                }
                sel["status"] = "PASS" if (sel["N14_inplane_anisotropy_mhz"] <= PREREG["c3v_a1_n14_inplane_tol_mhz"]
                                          and sel["C13_iso_spread_mhz"] <= PREREG["c3v_a1_c13_equiv_tol_mhz"]) else "FAIL"
            else:
                sel = {"expect": "E: 13C equivalence broken at first order (dA_iso/dQ differs between atoms)",
                       "C13_dAdQ_spread": float(np.ptp(r0["dA_C13_iso_dQ_per_atom"]))}
                sel["status"] = "PASS" if sel["C13_dAdQ_spread"] > 1.0 else "FAIL"
        q_zpf = _zpf_q_ang_sqrt_amu(mi["freq_cm1"] * 0.0299792458)  # cm^-1 -> THz
        fd[mode] = {
            "freq_cm1": mi["freq_cm1"], "dominant_irrep": mi["dominant_irrep"], "irrep_weights": mi["irrep_weights"],
            "nitrogen_weight": mi["nitrogen_weight"], "Q_zpf_A_sqrt_amu": q_zpf,
            "rows": rows, "linearity": lin, "c3v_selection_rule": sel,
            "zero_point_N14_modulation_mhz": (abs(ok_rows[0]["dA_N14_iso_dQ"]) * q_zpf) if ok_rows else None,
        }

    walls = {}
    for p in sorted(work.glob("*_scf.out")) + sorted(work.glob("*_hf.out")):
        prog = "PWSCF" if p.name.endswith("_scf.out") else "GIPAW"
        walls[p.name] = parse_wall_seconds(p.read_text(encoding="utf-8", errors="ignore"), prog)

    n_fd_ok = sum(1 for m in fd.values() for r in m["rows"] if r["status"] == "PASS")
    n_fd_total = sum(len(v) for v in PREREG["fd_modes"].values())
    gates = {
        "G06DR2_1_hyperfine_cutoff_convergence": {"status": conv["status"], "detail": conv.get("delta_60_75")},
        "G06DR2_2_gtensor_readiness": {"status": g_status["status"]},
        "G06H_1_fd_runs_complete": {"status": "PASS" if n_fd_ok == n_fd_total else ("PARTIAL" if n_fd_ok else "NOT_RUN"), "detail": f"{n_fd_ok}/{n_fd_total} central-difference pairs complete"},
        "G06H_2_linearity": {m: (v["linearity"] or {}).get("status", "NOT_APPLICABLE") for m, v in fd.items()},
        "G06H_3_c3v_selection_rules": {m: (v["c3v_selection_rule"] or {}).get("status", "NOT_RUN") for m, v in fd.items()},
    }
    return {
        "milestone": "G06DR2_G06H",
        "status": "EXECUTED_SEE_GATES",
        "provenance": collect_provenance(),
        "preregistration": PREREG,
        "scientific_gates": gates,
        "g06dr2_cutoff_convergence": conv,
        "g06dr2_gtensor_readiness": g_status,
        "g06h_hyperfine_phonon_derivatives": fd,
        "campaign_log": log,
        "wall_seconds": walls,
        "units": {"A": "MHz", "Q": "A*sqrt(amu) mass-weighted normal coordinate", "dA/dQ": "MHz/(A*sqrt(amu))"},
        "limitations": [
            "PBE functional, 63-atom supercell, Gamma-only, clamped-core 4-atom modes (not full defect phonons).",
            "Experimental 14N reference is a CALIBRATION record; no independent-validation claim is made.",
            "dA/dQ are derivatives of GIPAW hyperfine tensors; spin-phonon relaxation rates are NOT computed here.",
        ],
        "assembly_runtime_s": time.perf_counter() - t0,
    }
