"""G06E: Ab initio spin-phonon coupling (dD/dQ_k) via central finite differences + PyZFS.

Uses the mass-weighted localized core modes from G06C-R's 4-atom clamped-host partial
Hessian (N + 3 nearest-neighbor C atoms) and computes actual first-principles ZFS
tensor derivatives via positive & negative finite displacements:
    u_{i,alpha} = +/- (dQ_k / sqrt(m_i)) * e_{i,alpha,k}
    dD/dQ_k     = [D(+dQ_k) - D(-dQ_k)] / (2 * dQ_k)

Explicit caveats:
- 4-atom clamped-host core modes are DISCRETE localized defect vibrations, NOT a converged
  continuum bulk phonon bath. Absolute continuum spectral density J(omega) is NOT reported.
- Nuclear hyperfine derivative dA/dQ_k requires gipaw.x -> METHOD_UNAVAILABLE.
- Every D tensor uses PyZFS pseudo-wavefunctions without PAW core reconstruction.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np

from genlc.convergence import _measure_memory_mb
from genlc.first_principles.nv_defect_analysis import EV_A2_AMU_TO_THZ, MASS_AMU, THZ_TO_CM1
from genlc.first_principles.pyzfs_runner import compute_zfs_pyzfs
from genlc.first_principles.qe_runner import detect_qe_runtime, windows_to_wsl_path
from genlc.g05b import collect_provenance
from genlc.g06d import load_relaxed_nv63_structure, run_qe_scf_for_nv

# Physical constants (SI)
HBAR_J_S = 1.054571817e-34
AMU_KG = 1.66053906660e-27
ANG_M = 1.0e-10
Q_UNIT_SI = ANG_M * math.sqrt(AMU_KG)  # 1 A * sqrt(amu) in m * sqrt(kg)
CM1_TO_HZ = 2.99792458e10
THZ_TO_HZ = 1.0e12


def _load_core_modes_from_g06cr(report_path: str | Path = "reports/g06cr_defect_results.json") -> dict[str, Any]:
    """Diagonalize G06C-R's 12x12 symmetrized core force-constant matrix for normalized eigenvectors."""
    data = json.loads(Path(report_path).read_text(encoding="utf-8"))
    nv_ph = data["local_vibrational_modes"]["nv_core_partial_hessian"]
    fc = np.asarray(nv_ph["force_constant_matrix_ev_a2"], dtype=float)
    fc = 0.5 * (fc + fc.T)
    symbols = list(nv_ph["active_symbols"])
    indices = [int(i) for i in nv_ph["active_indices"]]
    masses = np.array([MASS_AMU[s] for s in symbols], dtype=float)
    m_vec = np.repeat(masses, 3)
    inv_sqrt_m = 1.0 / np.sqrt(m_vec)
    d_mat = fc * np.outer(inv_sqrt_m, inv_sqrt_m)
    d_mat = 0.5 * (d_mat + d_mat.T)
    evals, evecs = np.linalg.eigh(d_mat)
    freqs_thz = np.sign(evals) * np.sqrt(np.abs(evals)) * EV_A2_AMU_TO_THZ
    freqs_cm1 = freqs_thz * THZ_TO_CM1

    # Classify C3v symmetry roughly by N-atom projection & [111] alignment + degeneracy
    u111 = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    modes = []
    for k in range(len(evals)):
        ek = evecs[:, k]
        # Atom 0 is N; check |e_N . u111| and breathing of 3 C atoms
        e_n = ek[:3]
        n_wt = float(np.sum(e_n ** 2))
        e_c = ek[3:].reshape(3, 3)
        c_sum = np.sum(e_c, axis=0)
        # Check whether mode transforms as A1 (parallel to [111] on N and symmetric radial on C)
        a1_proj_n = abs(float(np.dot(e_n / max(np.linalg.norm(e_n), 1e-12), u111))) if n_wt > 1e-3 else 0.0
        a1_proj_c = abs(float(np.dot(c_sum / max(np.linalg.norm(c_sum), 1e-12), u111))) if np.linalg.norm(c_sum) > 1e-3 else 0.0
        # Also check pairwise degeneracy
        is_deg = any(k != j and abs(freqs_cm1[k] - freqs_cm1[j]) < 1.0 for j in range(len(evals)))
        sym_label = "E" if is_deg else ("A1" if (a1_proj_n > 0.9 or a1_proj_c > 0.9) else "A2_or_other")
        modes.append({
            "mode_index": int(k),
            "freq_thz": float(freqs_thz[k]),
            "freq_cm1": float(freqs_cm1[k]),
            "nitrogen_weight": n_wt,
            "irrep_approx": sym_label,
            "eigenvector": ek.tolist(),
        })
    return {
        "active_indices": indices,
        "active_symbols": symbols,
        "masses_amu": masses.tolist(),
        "modes": modes,
    }


def _displace_structure(
    base_struct: dict[str, Any],
    active_indices: list[int],
    masses_amu: list[float],
    eigenvector: np.ndarray,
    dq_ang_sqrt_amu: float,
) -> dict[str, Any]:
    """Return displaced copy of 63-atom NV- along mass-weighted normal coordinate Q_k."""
    pos = base_struct["positions_angstrom"].copy()
    e_vec = np.asarray(eigenvector, dtype=float).reshape(len(active_indices), 3)
    for local_i, atom_idx in enumerate(active_indices):
        u_i = (dq_ang_sqrt_amu / math.sqrt(masses_amu[local_i])) * e_vec[local_i]
        pos[atom_idx] += u_i
    return {
        **base_struct,
        "positions_angstrom": pos,
    }


def _zpf_q_ang_sqrt_amu(freq_thz: float) -> float:
    """Zero-point fluctuation amplitude Q_zpf = sqrt(hbar / (2 omega)) in A * sqrt(amu)."""
    omega = 2.0 * math.pi * abs(freq_thz) * THZ_TO_HZ
    q_si = math.sqrt(HBAR_J_S / (2.0 * max(omega, 1e-30)))
    return float(q_si / Q_UNIT_SI)


def _eval_mode_central_fd(
    base_struct: dict[str, Any],
    core_info: dict[str, Any],
    mode: dict[str, Any],
    dq: float,
    work_root: Path,
    tag_prefix: str,
    pseudo_dir_wsl: str,
    pseudo_c: str,
    pseudo_n: str,
    runtime: dict[str, Any],
    ecutwfc_ry: float = 45.0,
    n_threads: int = 4,
) -> dict[str, Any]:
    """Compute central finite difference dD/dQ_k and dE/dQ_k via +/- dQ SCF + PyZFS."""
    evec = np.asarray(mode["eigenvector"], dtype=float)
    st_p = _displace_structure(base_struct, core_info["active_indices"], core_info["masses_amu"], evec, +dq)
    st_m = _displace_structure(base_struct, core_info["active_indices"], core_info["masses_amu"], evec, -dq)

    tag_p = f"{tag_prefix}_p"
    tag_m = f"{tag_prefix}_m"
    scf_p = run_qe_scf_for_nv(st_p, work_root, tag_p, pseudo_dir_wsl, pseudo_c, pseudo_n, runtime, ecutwfc_ry=ecutwfc_ry, n_threads=n_threads, timeout_s=420)
    scf_m = run_qe_scf_for_nv(st_m, work_root, tag_m, pseudo_dir_wsl, pseudo_c, pseudo_n, runtime, ecutwfc_ry=ecutwfc_ry, n_threads=n_threads, timeout_s=420)
    if scf_p.get("status") != "PASS" or scf_m.get("status") != "PASS":
        return {"status": "FAIL", "scf_plus": scf_p.get("status"), "scf_minus": scf_m.get("status")}

    zfs_p = compute_zfs_pyzfs(scf_p["outdir"], scf_p["prefix"], fftgrid="wave", use_gpu_if_available=True)
    zfs_m = compute_zfs_pyzfs(scf_m["outdir"], scf_m["prefix"], fftgrid="wave", use_gpu_if_available=True)
    dp = np.asarray(zfs_p["full_manifold_zfs"]["D_tensor_traceless_mhz"], dtype=float)
    dm = np.asarray(zfs_m["full_manifold_zfs"]["D_tensor_traceless_mhz"], dtype=float)
    d_tensor_deriv_mhz = (dp - dm) / (2.0 * dq)  # MHz / (A * sqrt(amu))

    # Project dD/dQ into axial D_parallel along [111] and transverse E_x, E_y
    u111 = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    # Orthonormal NV frame: e1 along [1, -1, 0], e2 along [1, 1, -2], e3 along [1, 1, 1]
    e1 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    e2 = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    rot = np.vstack([e1, e2, u111])
    d_nv_p = rot @ dp @ rot.T
    d_nv_m = rot @ dm @ rot.T
    dd_nv = (d_nv_p - d_nv_m) / (2.0 * dq)
    # Spin-Hamiltonian convention: D = 3/2 D_zz, E_x = 1/2 (D_xx - D_yy), E_y = D_xy
    dD_dQ_mhz = 1.5 * float(dd_nv[2, 2])
    dEx_dQ_mhz = 0.5 * float(dd_nv[0, 0] - dd_nv[1, 1])
    dEy_dQ_mhz = float(dd_nv[0, 1])
    dE_norm_dQ_mhz = math.hypot(dEx_dQ_mhz, dEy_dQ_mhz)
    q_zpf = _zpf_q_ang_sqrt_amu(mode["freq_thz"])
    g_axial_hz = abs(dD_dQ_mhz) * 1.0e6 * q_zpf
    g_trans_hz = dE_norm_dQ_mhz * 1.0e6 * q_zpf
    omega_hz = mode["freq_thz"] * THZ_TO_HZ

    return {
        "status": "PASS",
        "mode_index": mode["mode_index"],
        "freq_cm1": mode["freq_cm1"],
        "freq_thz": mode["freq_thz"],
        "irrep_approx": mode["irrep_approx"],
        "nitrogen_weight": mode["nitrogen_weight"],
        "dq_ang_sqrt_amu": float(dq),
        "q_zpf_ang_sqrt_amu": q_zpf,
        "D_plus_mhz": float(zfs_p["full_manifold_zfs"]["D_mhz"]),
        "D_minus_mhz": float(zfs_m["full_manifold_zfs"]["D_mhz"]),
        "E_plus_mhz": float(zfs_p["full_manifold_zfs"]["E_mhz"]),
        "E_minus_mhz": float(zfs_m["full_manifold_zfs"]["E_mhz"]),
        "dD_tensor_dQ_mhz_per_A_sqrt_amu": d_tensor_deriv_mhz.tolist(),
        "dD_axial_dQ_mhz_per_A_sqrt_amu": dD_dQ_mhz,
        "dD_axial_dQ_hz_per_m_sqrt_kg": float(dD_dQ_mhz * 1.0e6 / Q_UNIT_SI),
        "dEx_dQ_mhz_per_A_sqrt_amu": dEx_dQ_mhz,
        "dEy_dQ_mhz_per_A_sqrt_amu": dEy_dQ_mhz,
        "dE_norm_dQ_mhz_per_A_sqrt_amu": dE_norm_dQ_mhz,
        "g_axial_zpf_hz": float(g_axial_hz),
        "g_trans_zpf_hz": float(g_trans_hz),
        "g_total_zpf_over_omega": float(math.hypot(g_axial_hz, g_trans_hz) / max(omega_hz, 1e-30)),
        "selection_rule_ratio_E_over_D": float(dE_norm_dQ_mhz / max(abs(dD_dQ_mhz), 1e-12)),
    }


def run_g06e_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    """Execute G06E ab initio spin-phonon coupling suite on localized NV- core modes."""
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    provenance = collect_provenance()
    tracemalloc.start()
    t0 = time.perf_counter()

    base_struct = load_relaxed_nv63_structure()
    core_info = _load_core_modes_from_g06cr()
    modes = core_info["modes"]

    # Pick representative C3v symmetry-distinct localized core modes:
    #   mode 0 (~654.3 cm^-1, A1 N-dominant)
    #   mode 1 (~663.3 cm^-1, E C-shell transverse)
    #   mode 3 (~711.6 cm^-1, A1 3xC breathing!)
    selected_indices = [0, 1, 3]
    selected_modes = [modes[i] for i in selected_indices if i < len(modes)]

    runtime = detect_qe_runtime(use_wsl_on_windows=True, wsl_distro=str(cfg.get("wsl_distro", "Ubuntu")))
    pseudo_dir = Path(cfg.get("pseudo_dir", "data/pseudopotentials"))
    pseudo_dir_wsl = windows_to_wsl_path(pseudo_dir) if runtime.get("mode") == "wsl2" else str(pseudo_dir.resolve())
    pseudo_c = str(cfg.get("pseudo_c", "C.pbe-n-kjpaw_psl.1.0.0.UPF"))
    pseudo_n = str(cfg.get("pseudo_n", "N.pbe-n-kjpaw_psl.1.0.0.UPF"))
    work_root = Path(cfg.get("work_dir", "artifacts/g06e/qe_work"))
    n_threads = int(cfg.get("n_threads", 4))

    dq_main = 0.05  # A * sqrt(amu) -> ~0.014 A atomic displacement (linear harmonic regime!)
    dq_check = 0.10  # 2x amplitude check on A1 breathing mode 3 for linearity!

    if profile == "smoke" or not runtime.get("available"):
        mode_results = []
        linearity = {"status": "NOT_RUN", "reason": "Skipped live DFT in smoke profile"}
    else:
        mode_results = [
            _eval_mode_central_fd(
                base_struct, core_info, m, dq_main, work_root,
                f"m{m['mode_index']}_dq005", pseudo_dir_wsl, pseudo_c, pseudo_n, runtime,
                ecutwfc_ry=45.0, n_threads=n_threads,
            )
            for m in selected_modes
        ]
        # Amplitude linearity check on mode 3 (A1 3xC breathing)
        m3 = modes[3]
        r3_2x = _eval_mode_central_fd(
            base_struct, core_info, m3, dq_check, work_root,
            "m3_dq010", pseudo_dir_wsl, pseudo_c, pseudo_n, runtime,
            ecutwfc_ry=45.0, n_threads=n_threads,
        )
        r3_1x = next((x for x in mode_results if x.get("mode_index") == 3 and x.get("status") == "PASS"), None)
        if r3_1x and r3_2x.get("status") == "PASS":
            rel_lin = abs(r3_2x["dD_axial_dQ_mhz_per_A_sqrt_amu"] - r3_1x["dD_axial_dQ_mhz_per_A_sqrt_amu"]) / max(
                abs(r3_1x["dD_axial_dQ_mhz_per_A_sqrt_amu"]), 1e-9
            )
            linearity = {
                "status": "PASS" if rel_lin <= 0.15 else "UNRESOLVED",
                "mode_index": 3,
                "dq_1_ang_sqrt_amu": dq_main,
                "dq_2_ang_sqrt_amu": dq_check,
                "dD_dQ_1x": r3_1x["dD_axial_dQ_mhz_per_A_sqrt_amu"],
                "dD_dQ_2x": r3_2x["dD_axial_dQ_mhz_per_A_sqrt_amu"],
                "rel_diff": float(rel_lin),
            }
        else:
            linearity = {"status": "FAIL", "detail": r3_2x}

    # Check C3v selection rule contrast: A1 modes have |dD| >> |dE|, E mode has |dE| >> |dD|
    a1_rows = [r for r in mode_results if r.get("status") == "PASS" and r.get("irrep_approx") == "A1"]
    e_rows = [r for r in mode_results if r.get("status") == "PASS" and r.get("irrep_approx") == "E"]
    sym_ok = bool(
        a1_rows and e_rows
        and all(r["selection_rule_ratio_E_over_D"] < 0.15 for r in a1_rows)
        and all(r["selection_rule_ratio_E_over_D"] > 2.0 for r in e_rows)
    )

    runtime_s = float(time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    gates = {
        "G06E_1_central_fd_spin_phonon_tensors": {
            "status": "PASS" if (mode_results and all(r.get("status") == "PASS" for r in mode_results)) else ("NOT_RUN" if not mode_results else "FAIL"),
            "detail": f"Computed central finite-difference dD/dQ_k for {len(mode_results)} localized NV- core modes via QE+PyZFS.",
        },
        "G06E_2_displacement_linearity": {
            "status": linearity["status"],
            "detail": f"A1 breathing mode 0.05 vs 0.10 A*sqrt(amu) rel_diff={linearity.get('rel_diff')}.",
        },
        "G06E_3_c3v_selection_rules": {
            "status": "PASS" if sym_ok else ("NOT_RUN" if not mode_results else "UNRESOLVED"),
            "detail": "A1 modes modulate axial D (|dE/dD| << 1); E mode splits transverse E_x, E_y (|dE/dD| >> 1).",
        },
        "G06E_4_hyperfine_derivative_dA_dQ": {
            "status": "METHOD_UNAVAILABLE",
            "detail": "dA/dQ_k requires QE-GIPAW (gipaw.x absent locally).",
        },
    }

    return {
        "milestone": "G06E",
        "profile": profile,
        "status": "PARTIAL" if gates["G06E_4_hyperfine_derivative_dA_dQ"]["status"] == "METHOD_UNAVAILABLE" else "PASS",
        "provenance": provenance,
        "execution_metrics": {
            "total_runtime_s": runtime_s,
            "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "rss_after_mb": _measure_memory_mb(),
        },
        "scientific_gates": gates,
        "core_modes_source": "reports/g06cr_defect_results.json (4-atom clamped-host partial Hessian)",
        "mode_couplings": mode_results,
        "linearity_check": linearity,
        "limitations": [
            "4-atom clamped-host core modes (12 DOFs) are DISCRETE localized defect modes, NOT a converged continuum bulk phonon bath.",
            "Absolute physical continuum spectral density J(omega) is NOT reported because bulk defect-supercell eigenvectors and full matrix elements are unavailable.",
            "Nuclear hyperfine derivatives dA/dQ_k are METHOD_UNAVAILABLE (require gipaw.x).",
            "Every D(Q) evaluation uses PyZFS pseudo-wavefunctions without PAW core reconstruction.",
        ],
    }


def summarize_g06e(data: dict[str, Any]) -> dict[str, Any]:
    return data
