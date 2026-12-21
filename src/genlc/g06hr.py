"""T-G06HR: full hyperfine-tensor derivatives, degenerate-mode analysis and DFT convergence.

Builds on T-G06H (``genlc.g06h``), which reported scalar dA_iso/dQ for three C3v core modes.
This package (preregistration in ``PREREG``; spec ``research/experiments/AUDIT06_TO_DOC05.md``):

1. Full 3x3 tensor derivatives dA_k/dQ (Fermi contact * I + symmetrized dipolar) for 14N and the
   three first-shell 13C, from the existing G06H central-difference outputs (no new DFT).
2. Degenerate E-mode analysis. The 663.29 cm^-1 E pair is two-fold degenerate, so the G06H ``m1``
   eigenvector is an arbitrary vector of the E subspace (AUDIT06 finding A06-3). We
   (a) recover the displacement actually used by G06H from its pw.x inputs,
   (b) PREDICT the derivative tensors of the orthogonal partner ``m2b`` from the m1 data and the
       C3 operation alone (Wigner-Eckart / group theory, no DFT),
   (c) compute ``m2b`` by DFT (new +/-dQ pair) and compare (gate G06HR_2), and
   (d) report basis-invariant quantities (sum over partners of squared Frobenius norms).
3. DFT convergence of the derivatives: m0 and m3 at 60 Ry vs 45 Ry (same 45 Ry geometry), and
   m1 linearity at dQ = 0.10 (gate G06HR_3, G06HR_4).

All values are SYNTHETIC (PBE, 63-atom cell, Gamma, PAW, clamped 4-atom core coordinates).
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from genlc.first_principles.qe_runner import windows_to_wsl_path
from genlc.g05b import collect_provenance
from genlc.g06dr import parse_gipaw_hyperfine_output
from genlc.g06e import _displace_structure
from genlc.g06er import build_c3v_group_ops
from genlc.g06h import PAW_C, PAW_N, _fd_tag, symmetrized_core_modes
from genlc.gipaw_normalization import scale_gipaw_hyperfine
from genlc.qe_campaign import GipawJob, read_campaign_log, write_campaign

G06H_WORK = Path("artifacts/g06h/qe_work")
WORK = Path("artifacts/g06hr/qe_work")

PREREG: dict[str, Any] = {
    "registered": "2026-12-21, before any G06HR DFT job was started",
    "jobs": {
        "m2b_045_45ry": "E partner orthogonal to the G06H m1 vector, dQ=0.05, 45 Ry",
        "m1_100_45ry": "G06H m1 vector, dQ=0.10, 45 Ry (E-mode linearity)",
        "m0_050_60ry": "m0 (A1, N) dQ=0.05 at 60 Ry (derivative cutoff convergence)",
        "m3_050_60ry": "m3 (A1, C) dQ=0.05 at 60 Ry (derivative cutoff convergence)",
    },
    # G06HR_2: symmetry-predicted vs DFT partner derivatives, per atom, total tensor components
    "partner_tol_abs": 1.0,       # MHz/(A sqrt(amu)) on every tensor element ...
    "partner_tol_rel": 0.05,      # ... or 5% of the largest element of that atom's tensor
    # G06HR_3: cutoff convergence of derivatives (45 vs 60 Ry)
    "cutoff_tol_abs_c13": 1.0, "cutoff_tol_rel_c13": 0.05,
    "cutoff_tol_abs_n14": 0.10, "cutoff_tol_rel_n14": 0.05,
    # G06HR_4: linearity dQ 0.05 vs 0.10 for the E mode (same rule as G06H)
    "linearity_rel_tol": 0.10,
    "job_timeout_s": 4800,
    "min_free_mb": 2500,
}


# ----------------------------------------------------------------------------- helpers
def _parse_positions(inp: Path) -> np.ndarray:
    txt = inp.read_text(encoding="utf-8")
    block = txt.split("ATOMIC_POSITIONS angstrom", 1)[1].split("K_POINTS", 1)[0]
    rows = [ln.split() for ln in block.strip().splitlines() if ln.strip()]
    return np.array([[float(x) for x in r[1:4]] for r in rows], dtype=float)


def recover_mode_vector(tag_p: str, tag_m: str, dq: float, masses4: list[float], work: Path = G06H_WORK) -> np.ndarray:
    """Mass-weighted 12-vector actually used by a central-difference pair (from the pw.x inputs)."""
    pp = _parse_positions(work / f"{tag_p}_scf.in")
    pm = _parse_positions(work / f"{tag_m}_scf.in")
    u = (pp[:4] - pm[:4]) / 2.0  # Angstrom
    e = np.concatenate([u[i] * math.sqrt(masses4[i]) / dq for i in range(4)])
    return e


def op_matrix(op: dict[str, Any], n_atoms: int = 4) -> np.ndarray:
    """12x12 representation: (G v)[perm(a)] = R v[a]."""
    g = np.zeros((3 * n_atoms, 3 * n_atoms))
    for a in range(n_atoms):
        b = int(op["atom_perm"][a])
        g[3 * b:3 * b + 3, 3 * a:3 * a + 3] = op["R"]
    return g


def _tensors(path: Path) -> dict[int, np.ndarray] | None:
    if not path.exists() or "JOB DONE" not in path.read_text(encoding="utf-8", errors="ignore"):
        return None
    raw = scale_gipaw_hyperfine(parse_gipaw_hyperfine_output(path.read_text(encoding="utf-8", errors="ignore")), spin_s=1.0)
    out = {}
    for i in (1, 2, 3, 4):
        dip = np.asarray(raw["dipolar_tensors"][str(i)]["tensor_mhz"], dtype=float)
        iso = float(raw["fermi_contact"][str(i)]["a_iso_mhz"])
        out[i] = 0.5 * (dip + dip.T) + iso * np.eye(3)
    return out


def tensor_derivative(p_path: Path, m_path: Path, dq: float) -> dict[int, np.ndarray] | None:
    tp, tm = _tensors(p_path), _tensors(m_path)
    if tp is None or tm is None:
        return None
    return {i: (tp[i] - tm[i]) / (2.0 * dq) for i in tp}


def predict_partner(t_a: dict[int, np.ndarray], v_a: np.ndarray, v_b: np.ndarray, op: dict[str, Any]) -> dict[str, Any]:
    """Derivative tensors along v_b from those along v_a, using one C3 operation.

    Symmetry: T_{perm(i)}(G v) = R T_i(v) R^T. With G v_a = c_a v_a + c_b v_b and linearity
    T(G v_a) = c_a T(v_a) + c_b T(v_b)  =>  T(v_b) = (T(G v_a) - c_a T(v_a)) / c_b.
    Atom labels are 1-based GIPAW indices (1 = N, 2..4 = first-shell C).
    """
    g = op_matrix(op)
    gv = g @ v_a
    c_a, c_b = float(v_a @ gv), float(v_b @ gv)
    resid = float(np.linalg.norm(gv - c_a * v_a - c_b * v_b))
    r = np.asarray(op["R"], dtype=float)
    t_g = {}
    for a in range(4):
        b = int(op["atom_perm"][a])
        t_g[b + 1] = r @ t_a[a + 1] @ r.T
    pred = {i: (t_g[i] - c_a * t_a[i]) / c_b for i in t_a}
    return {"pred": pred, "c_a": c_a, "c_b": c_b, "subspace_residual": resid}


def e_subspace(core: dict[str, Any], pair: tuple[str, str] = ("m1", "m2")) -> np.ndarray:
    return np.array([core["modes"][m]["eigenvector"] for m in pair], dtype=float)


def partner_vectors(core: dict[str, Any]) -> dict[str, Any]:
    """v_a = G06H m1 vector as actually used; v_b = its orthogonal partner inside the E subspace."""
    masses4 = core["masses4"]
    v_a = recover_mode_vector(_fd_tag("m1", 0.05, +1), _fd_tag("m1", 0.05, -1), 0.05, masses4)
    v_a = v_a / np.linalg.norm(v_a)
    basis = e_subspace(core)
    q, _ = np.linalg.qr(basis.T)  # orthonormal basis of the 2-D E subspace
    in_sub = float(np.linalg.norm(q.T @ v_a))
    v_b = q @ (q.T @ v_a)
    v_b = v_b / np.linalg.norm(v_b)
    # orthogonal partner inside the subspace
    w = q[:, 0] - (q[:, 0] @ v_b) * v_b
    if np.linalg.norm(w) < 1e-6:
        w = q[:, 1] - (q[:, 1] @ v_b) * v_b
    v_perp = w / np.linalg.norm(w)
    return {"v_a": v_a, "v_b": v_perp, "norm_of_v_a_in_E_subspace": in_sub}


def _job_tags() -> dict[str, tuple[str, str, float, float, str]]:
    # name -> (tag_plus, tag_minus, dq, ecut, vector-id)
    return {
        "m2b_045_45ry": ("g06hr_m2b_p050_45", "g06hr_m2b_m050_45", 0.05, 45.0, "v_b"),
        "m1_100_45ry": ("g06hr_m1_p100_45", "g06hr_m1_m100_45", 0.10, 45.0, "v_a"),
        "m0_050_60ry": ("g06hr_m0_p050_60", "g06hr_m0_m050_60", 0.05, 60.0, "m0"),
        "m3_050_60ry": ("g06hr_m3_p050_60", "g06hr_m3_m050_60", 0.05, 60.0, "m3"),
    }


def build_jobs() -> list[GipawJob]:
    core = symmetrized_core_modes()
    base = core["base"]
    vec = partner_vectors(core)
    vecs = {"v_a": vec["v_a"], "v_b": vec["v_b"],
            "m0": np.asarray(core["modes"]["m0"]["eigenvector"]), "m3": np.asarray(core["modes"]["m3"]["eigenvector"])}
    # m0/m3: use exactly the vectors G06H used (recovered), so 45 vs 60 Ry differ only in cutoff
    for m in ("m0", "m3"):
        v = recover_mode_vector(_fd_tag(m, 0.05, +1), _fd_tag(m, 0.05, -1), 0.05, core["masses4"])
        vecs[m] = v / np.linalg.norm(v)
    paw_dir = windows_to_wsl_path(Path("data/pseudopotentials"))
    jobs = []
    for tp, tm, dq, ec, vid in _job_tags().values():
        for tag, sgn in ((tp, +1), (tm, -1)):
            st = _displace_structure({**base, "positions_angstrom": np.asarray(base["positions_angstrom"], dtype=float).copy()},
                                     core["active_indices"], core["masses4"], vecs[vid], sgn * dq)
            jobs.append(GipawJob(tag, st, paw_dir, PAW_C, PAW_N, ec, "hyperfine", PREREG["job_timeout_s"]))
    return jobs


def prepare_campaign(work_dir: str | Path = WORK) -> Path:
    return write_campaign(Path(work_dir), build_jobs())


# ----------------------------------------------------------------------------- analysis
def _rel_ok(a: np.ndarray, b: np.ndarray, tol_abs: float, tol_rel: float) -> tuple[bool, float, float]:
    diff = float(np.max(np.abs(a - b)))
    scale = float(max(np.max(np.abs(a)), np.max(np.abs(b))))
    lim = max(tol_abs, tol_rel * scale)
    return diff <= lim, diff, lim


def _tensor_summary(t: dict[int, np.ndarray]) -> dict[str, Any]:
    out = {}
    for i, m in t.items():
        w = np.linalg.eigvalsh(0.5 * (m + m.T))
        out[str(i)] = {"tensor": m.tolist(), "trace_over_3": float(np.trace(m) / 3.0), "eigenvalues": w.tolist(),
                       "asymmetry_norm": float(np.linalg.norm(m - m.T))}
    return out


def run_g06hr(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    core = symmetrized_core_modes()
    vec = partner_vectors(core)
    ops = build_c3v_group_ops(np.asarray(core["base"]["positions_angstrom"], dtype=float)[:4],
                              np.asarray(core["base"]["cell_angstrom"], dtype=float), origin_idx=0, tol_a=0.05)
    c3 = [o for o in ops if o["class"] == "C3"]
    tags = _job_tags()
    res: dict[str, Any] = {}

    # 1. full tensor derivatives from G06H outputs (45 Ry)
    full = {}
    for m, dqs in (("m0", (0.05, 0.10)), ("m3", (0.05, 0.10)), ("m1", (0.05,))):
        for dq in dqs:
            d = tensor_derivative(G06H_WORK / f"{_fd_tag(m, dq, +1)}_hf.out", G06H_WORK / f"{_fd_tag(m, dq, -1)}_hf.out", dq)
            if d is not None:
                full[f"{m}_dq{dq:.2f}_45ry"] = _tensor_summary(d)
    res["full_tensor_derivatives_g06h_45ry"] = full

    # 2. degenerate E-mode partner prediction and test
    d_a = tensor_derivative(G06H_WORK / f"{_fd_tag('m1', 0.05, +1)}_hf.out", G06H_WORK / f"{_fd_tag('m1', 0.05, -1)}_hf.out", 0.05)
    tp, tm, dq, _, _ = tags["m2b_045_45ry"]
    d_b = tensor_derivative(WORK / f"{tp}_hf.out", WORK / f"{tm}_hf.out", dq)
    deg: dict[str, Any] = {"norm_of_g06h_m1_in_E_subspace": vec["norm_of_v_a_in_E_subspace"],
                           "basis_note": "G06H m1 is an arbitrary vector of the degenerate E subspace; only basis-invariant quantities are reported as results."}
    gate2 = {"status": "NOT_RUN"}
    if d_a is not None:
        preds = [predict_partner(d_a, vec["v_a"], vec["v_b"], op) for op in c3]
        # the two C3 operations must give the same prediction (internal consistency)
        cons = max(float(np.max(np.abs(preds[0]["pred"][i] - preds[1]["pred"][i]))) for i in d_a)
        deg["prediction"] = {"c3_coefficients": [[p["c_a"], p["c_b"]] for p in preds],
                             "subspace_residual": max(p["subspace_residual"] for p in preds),
                             "c3_internal_consistency_mhz": cons,
                             "pred_tensors": _tensor_summary(preds[0]["pred"])}
        if d_b is not None:
            per_atom = {}
            ok_all = True
            for i in d_a:
                ok, diff, lim = _rel_ok(preds[0]["pred"][i], d_b[i], PREREG["partner_tol_abs"], PREREG["partner_tol_rel"])
                per_atom[str(i)] = {"max_abs_diff": diff, "limit": lim, "pass": ok}
                ok_all &= ok
            deg["dft_partner_tensors"] = _tensor_summary(d_b)
            deg["comparison"] = per_atom
            inv = {}
            for i in d_a:
                inv[str(i)] = {"sum_frob2_dft": float(np.sum(d_a[i] ** 2) + np.sum(d_b[i] ** 2)),
                               "sum_frob2_symmetry": float(np.sum(d_a[i] ** 2) + np.sum(preds[0]["pred"][i] ** 2))}
            deg["basis_invariant_sum_frobenius2"] = inv
            gate2 = {"status": "PASS" if ok_all else "FAIL", "per_atom": per_atom}
    res["degenerate_E_mode"] = deg

    # 3. cutoff convergence of derivatives
    conv = {}
    ok3 = []
    for name in ("m0_050_60ry", "m3_050_60ry"):
        m = name[:2]
        tp, tm, dq, _, _ = tags[name]
        d60 = tensor_derivative(WORK / f"{tp}_hf.out", WORK / f"{tm}_hf.out", dq)
        d45 = tensor_derivative(G06H_WORK / f"{_fd_tag(m, 0.05, +1)}_hf.out", G06H_WORK / f"{_fd_tag(m, 0.05, -1)}_hf.out", 0.05)
        if d60 is None or d45 is None:
            conv[m] = {"status": "NOT_RUN"}
            ok3.append(None)
            continue
        rows = {}
        for i in d45:
            ta, tr = ((PREREG["cutoff_tol_abs_n14"], PREREG["cutoff_tol_rel_n14"]) if i == 1 else
                      (PREREG["cutoff_tol_abs_c13"], PREREG["cutoff_tol_rel_c13"]))
            ok, diff, lim = _rel_ok(d45[i], d60[i], ta, tr)
            rows[str(i)] = {"max_abs_diff": diff, "limit": lim, "pass": ok,
                            "dAiso_45": float(np.trace(d45[i]) / 3), "dAiso_60": float(np.trace(d60[i]) / 3)}
        st = all(r["pass"] for r in rows.values())
        conv[m] = {"status": "PASS" if st else "UNRESOLVED", "atoms": rows, "tensors_60ry": _tensor_summary(d60)}
        ok3.append(st)
    res["cutoff_convergence_45_vs_60"] = conv

    # 4. E-mode linearity
    tp, tm, dq, _, _ = tags["m1_100_45ry"]
    d10 = tensor_derivative(WORK / f"{tp}_hf.out", WORK / f"{tm}_hf.out", dq)
    lin = {"status": "NOT_RUN"}
    if d10 is not None and d_a is not None:
        rows = {}
        for i in (2, 3, 4):
            a, b = float(np.trace(d_a[i]) / 3), float(np.trace(d10[i]) / 3)
            rows[str(i)] = {"dAiso_005": a, "dAiso_010": b, "rel_diff": abs(a - b) / max(abs(b), 1e-9)}
        big = [r["rel_diff"] for r in rows.values() if abs(r["dAiso_010"]) > 10.0]  # skip near-zero components
        lin = {"atoms": rows, "rel_diff_max_on_large_components": max(big) if big else None,
               "status": "PASS" if big and max(big) <= PREREG["linearity_rel_tol"] else "UNRESOLVED_NONLINEAR"}
    res["E_mode_linearity"] = lin

    log = read_campaign_log(WORK)
    gates = {
        "G06HR_1_full_tensor_derivatives": {"status": "PASS" if len(full) == 5 else "PARTIAL", "n_pairs": len(full)},
        "G06HR_2_degenerate_partner_symmetry_prediction": gate2,
        "G06HR_3_derivative_cutoff_convergence": {"status": ("PASS" if ok3 and all(ok3) else
                                                             ("NOT_RUN" if all(x is None for x in ok3) else
                                                              ("PARTIAL" if any(x is None for x in ok3) else "UNRESOLVED")))},
        "G06HR_4_E_mode_linearity": {"status": lin["status"]},
    }
    return {
        "milestone": "G06HR", "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(),
        "preregistration": PREREG, "scientific_gates": gates, **res,
        "campaign_log": log,
        "units": {"A": "MHz", "Q": "A*sqrt(amu)", "dA/dQ": "MHz/(A*sqrt(amu))", "frame": "crystal Cartesian (NV axis = [111])"},
        "labels": "SYNTHETIC (PBE/PAW 63-atom Gamma; clamped 4-atom core coordinates)",
        "limitations": [
            "Clamped 4-atom core normal coordinates, not full-supercell phonons.",
            "PBE functional; no HSE06; 63-atom cell (finite-size not tested for derivatives).",
            "Derivatives are first order; second-order (quadratic) couplings are not computed.",
        ],
        "runtime_s": time.perf_counter() - t0,
    }
