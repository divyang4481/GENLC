"""T-G06I: microscopic spin-phonon and hyperfine-phonon relaxation models.

Golden-rule rates built only from this project's first-principles couplings (no fit to T1 data):

  Electron spin (NV- triplet):
    * Two-phonon Raman process with FIRST-order couplings taken to second order inside the triplet
      (Van Vleck effective vertex g2 = g_E^2 / f_loc), quasi-local E mode from G06G (70 meV,
      Gaussian sigma 4 meV), g_E = (dE/dQ) Q_zpf from G06E (92.16 MHz):
          Gamma_R(T) = 2 pi * g2^2 * Integral L(f)^2 n(f) (n(f) + 1) df.
    * Inverse problem: second-order coupling g2* that WOULD reproduce the registry T1(300 K)
      (5.27 ms, phenomenological Jarmola fit: CALIBRATION-derived, consistency only).
  Nuclear spins (13C, 14N):
    * Electron-T1-mediated depolarization: each electron jump ms=0 <-> -1 switches the nuclear
      quantization axis by theta, tan(theta) = A_perp / (f_L - A_par); flip probability per ms=-1 visit
      p = sin^2(theta)/2 after precession averaging (validated against an exact Monte-Carlo of the
      telegraph process, gate G06I_4).
    * Direct hyperfine-phonon Raman (first-order dA/dQ from G06H at second order).

Units: frequencies in Hz (cyclic), rates in 1/s, couplings in Hz. All outputs are SYNTHETIC.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from genlc.g05b import collect_provenance
from genlc.guards import assert_no_gtensor

H = 6.62607015e-34
KB = 1.380649e-23
MEV_HZ = 1.602176634e-22 / H  # 1 meV in Hz
GAMMA_13C = 10.7084e6  # Hz/T
GAMMA_14N = 3.077e6

PREREG = {
    "registered": "2026-12-21",
    "t1_registry_ms_300k": 5.27, "t1_registry_class": "CALIBRATION-derived (Jarmola 2012 phenomenological fit)",
    "consistency_factor": 3.0,
    "orbach_delta_mev": 73.0, "orbach_sigma_mev": 4.0,
    "telegraph_mc_rel_tol": 0.05, "telegraph_mc_trials": 4000, "telegraph_mc_seed": 31_000_000,
    "B_tesla": 0.05,
    "temperatures_k": [10, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500],
}


def bose(f_hz: np.ndarray | float, t_k: float) -> np.ndarray:
    x = H * np.asarray(f_hz, dtype=float) / (KB * t_k)
    return 1.0 / np.expm1(np.clip(x, 1e-300, 700))


def gaussian_spectral(f: np.ndarray, f0: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((f - f0) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def direct_rates(g_hz: float, rho_per_hz: float, f_s: float, t_k: float) -> dict[str, float]:
    """One-phonon golden rule: down (emission) and up (absorption) rates at splitting f_s."""
    n = float(bose(f_s, t_k))
    down = 2 * math.pi * g_hz ** 2 * rho_per_hz * (n + 1.0)
    up = 2 * math.pi * g_hz ** 2 * rho_per_hz * n
    return {"down": down, "up": up, "ratio_up_down": up / down, "boltzmann": math.exp(-H * f_s / (KB * t_k))}


def raman_rate(g2_hz: float, f0: float, sigma: float, t_k: float, n_grid: int = 4001) -> float:
    """Quasi-elastic two-phonon Raman rate 2 pi g2^2 Int L(f)^2 n (n+1) df (spin splitting << sigma)."""
    f = np.linspace(max(f0 - 8 * sigma, 1e9), f0 + 8 * sigma, n_grid)
    lf = gaussian_spectral(f, f0, sigma)
    n = bose(f, t_k)
    return float(2 * math.pi * g2_hz ** 2 * np.trapezoid(lf ** 2 * n * (n + 1), f))


def axis_tilt(a_par_hz: float, a_perp_hz: float, f_l_hz: float) -> float:
    return math.atan2(abs(a_perp_hz), abs(f_l_hz - a_par_hz))


def telegraph_flip_mc(a_par_hz: float, a_perp_hz: float, f_l_hz: float, trials: int, seed: int) -> dict[str, float]:
    """Exact spin-1/2 Monte-Carlo: nucleus polarized along z in ms=0, electron jumps to ms=-1 after a random
    dwell, stays a random dwell, jumps back. Returns the mean nuclear flip probability per ms=-1 visit."""
    rng = np.random.default_rng(seed)
    sx = np.array([[0, 1], [1, 0]]) / 2
    sz = np.array([[1, 0], [0, -1]]) / 2
    h0 = f_l_hz * sz
    h1 = (f_l_hz - a_par_hz) * sz - a_perp_hz * sx
    w0, v0 = np.linalg.eigh(h0)
    w1, v1 = np.linalg.eigh(h1)

    def u(w, v, t):
        return (v * np.exp(-2j * math.pi * w * t)) @ v.conj().T

    flips = []
    for _ in range(trials):
        t1, t2 = rng.exponential(1e-3), rng.exponential(1e-3)  # ms dwell >> 1/f, phases randomized
        psi = np.array([1.0, 0.0], dtype=complex)
        psi = u(w0, v0, rng.uniform(0, 1e-3)) @ psi
        psi = u(w1, v1, t1) @ psi
        psi = u(w0, v0, t2) @ psi
        flips.append(abs(psi[1]) ** 2)
    p_pair = float(np.mean(flips))
    return {"flip_prob_per_visit_mc": p_pair}


def _load(p: str) -> dict[str, Any]:
    q = Path(p)
    return json.loads(q.read_text(encoding="utf-8")) if q.exists() else {}


def run_g06i_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    assert_no_gtensor(cfg)
    t0 = time.perf_counter()
    g6g = _load("reports/g06g_advanced_spin_phonon.json").get("mode_resolved_spectral_functions", {})
    g_e = float(g6g.get("core_couplings_mhz", {}).get("g_E_transverse_m1", 92.16016143950787)) * 1e6
    f_loc = float(g6g.get("spectral_peaks_mev", {}).get("E_transverse_peak_mev", 70.0)) * MEV_HZ
    sigma = float(g6g.get("broadening_sigma_mev", 4.0)) * MEV_HZ
    f_zfs = 2.87e9  # EXTERNAL D (only sets the direct-process splitting)

    # 1. detailed balance of the golden-rule kernel
    db = [direct_rates(1.0, 1e-12, f_zfs, t) for t in (10.0, 300.0)]
    db_err = max(abs(r["ratio_up_down"] - r["boltzmann"]) for r in db)

    # 2. Raman with first-order couplings in second order (Van Vleck)
    g2 = g_e ** 2 / f_loc
    t_rows = []
    for t in PREREG["temperatures_k"]:
        rate = raman_rate(g2, f_loc, sigma, float(t))
        t_rows.append({"T_K": t, "raman_rate_per_s": rate, "T1_s": (1.0 / rate) if rate > 0 else None})
    r300 = next(r for r in t_rows if r["T_K"] == 300)
    t1_reg = PREREG["t1_registry_ms_300k"] * 1e-3
    factor = r300["T1_s"] / t1_reg
    g2_req = g2 * math.sqrt(r300["T1_s"] / t1_reg)
    q_zpf = 0.1594  # A sqrt(amu) at 663 cm^-1 (G06E); d2E/dQ2 equivalent: g2 = 0.5 * d2E/dQ2 * Q_zpf^2
    d2e_req_mhz = 2 * g2_req / q_zpf ** 2 / 1e6

    # 3. activation-energy consistency (shape only)
    z = (f_loc / MEV_HZ - PREREG["orbach_delta_mev"]) / PREREG["orbach_sigma_mev"]

    # 4. nuclear relaxation hierarchy
    b = PREREG["B_tesla"]
    nuclei = {
        "13C_register_Q01": {"a_par": -9.27e6, "a_perp": 0.83e6, "gamma": GAMMA_13C},
        "13C_first_shell": {"a_par": 126.0e6 + 54.2e6, "a_perp": 54.2e6 * 0.5, "gamma": GAMMA_13C},
        "14N": {"a_par": -2.14e6, "a_perp": 0.0, "gamma": GAMMA_14N},
    }
    g6h = _load("reports/g06dr2_g06h_hyperfine_phonon.json").get("g06h_hyperfine_phonon_derivatives", {})
    da_c = abs(float(np.mean(g6h.get("m3", {}).get("rows", [{}])[0].get("dA_C13_iso_dQ_per_atom", [90.0])))) * 1e6
    nuc = {}
    rate_e = 1.0 / t1_reg
    mc_check = None
    for name, p in nuclei.items():
        f_l = p["gamma"] * b
        th = axis_tilt(p["a_par"], p["a_perp"], f_l)
        p_jump = math.sin(th) ** 2 / 2
        g_n = da_c * q_zpf if name == "13C_first_shell" else 0.0
        g2n = g_n ** 2 / f_loc
        direct = raman_rate(g2n, f_loc, sigma, 300.0) if g2n > 0 else 0.0
        nuc[name] = {"larmor_hz": f_l, "tilt_deg": math.degrees(th), "flip_prob_per_ms_minus1_visit": p_jump,
                     "electron_mediated_rate_per_s_300K": rate_e * p_jump,
                     "direct_hyperfine_phonon_raman_rate_per_s_300K": direct,
                     "dominant": ("none_secular_A_perp_zero" if rate_e * p_jump == 0 and direct == 0 else
                                  ("electron_T1_mediated" if rate_e * p_jump >= direct else "direct_hyperfine_phonon"))}
        if name == "13C_register_Q01":
            mc = telegraph_flip_mc(p["a_par"], p["a_perp"], f_l, PREREG["telegraph_mc_trials"] if profile_override != "smoke" else 400,
                                   PREREG["telegraph_mc_seed"])
            rel = abs(mc["flip_prob_per_visit_mc"] - p_jump) / p_jump
            mc_check = {"analytic": p_jump, **mc, "rel_diff": rel,
                        "status": "PASS" if rel <= PREREG["telegraph_mc_rel_tol"] else "FAIL"}
    hier_ok = all(v["dominant"] in ("electron_T1_mediated", "none_secular_A_perp_zero") for v in nuc.values())
    gates = {
        "G06I_1_golden_rule_detailed_balance": {"status": "PASS" if db_err < 1e-12 else "FAIL", "max_abs_error": db_err},
        "G06I_2_first_order_raman_T1_300K": {
            "status": "CONSISTENT" if 1 / PREREG["consistency_factor"] <= factor <= PREREG["consistency_factor"] else "INCONSISTENT",
            "predicted_T1_s": r300["T1_s"], "registry_T1_s": t1_reg, "factor": factor,
            "interpretation": "First-order (dE/dQ) couplings taken to second order inside the triplet cannot produce the observed room-temperature T1; quadratic (d2D/dQ2-type) couplings or electronic intermediate states are required.",
        },
        "G06I_3_activation_energy_shape": {"status": "CONSISTENT" if abs(z) <= 2 else "INCONSISTENT", "dft_mev": f_loc / MEV_HZ, "z": z,
                                           "note": "Consistency with a CALIBRATION record; already reported in G06G/G07C."},
        "G06I_4_telegraph_nuclear_flip_analytic_vs_mc": mc_check,
        "G06I_5_nuclear_relaxation_hierarchy": {"status": "PASS" if hier_ok else "FAIL",
                                                "statement": "Electron-T1-mediated nuclear depolarization dominates direct hyperfine-phonon Raman for all register nuclei at 300 K."},
    }
    return {
        "milestone": "G06I", "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(), "preregistration": PREREG,
        "inputs": {"g_E_hz": g_e, "f_loc_hz": f_loc, "sigma_hz": sigma, "source": "G06E/G06G (DFT, SYNTHETIC)", "dA_C13_dQ_hz": da_c},
        "electron_raman_first_order": {"g2_hz": g2, "temperature_sweep": t_rows},
        "inverse_problem": {"g2_required_hz": g2_req, "d2E_dQ2_required_mhz_per_Q2": d2e_req_mhz,
                            "label": "MODEL_INFERENCE (what a quadratic coupling would need to be; not a prediction)"},
        "nuclear_relaxation": nuc, "scientific_gates": gates,
        "limitations": [
            "Single quasi-local E band with Gaussian width (G06G broadening, MODEL_ASSUMPTION); no full defect phonon bath.",
            "Quadratic couplings d2D/dQ2 not computed (requires a 2-D displacement grid of PyZFS runs).",
            "Direct one-phonon acoustic process omitted (needs spin-strain tensors; not computed here).",
            "Registry T1 is a phenomenological CALIBRATION-derived value: comparisons are consistency checks only.",
            "Electron-mediated nuclear rates use the dark-state T1 jump rate; optical pumping during readout is not modelled.",
        ],
        "runtime_s": time.perf_counter() - t0,
    }
