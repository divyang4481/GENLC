"""T-Q03: geometry-aware nuclear-spin quantum memory around an NV- centre.

Question (preregistered, research/experiments/Q01_Q03.md): at MATCHED electron-nuclear gate speed
(set by A_perp), does the lattice position (polar angle theta to the NV axis) change how well a
13C memory survives stochastic electron resets (e.g. optical re-initialisation during network
operation), and by how much?

Model (Hz, h = 1, B || NV axis):
  * site tensors: point dipole for r >= 5 A (T-Q01), GIPAW for proximal shells (labelled).
  * memory frequency in ms=0 / ms=-1: omega0, omega1 (T-Q01 analytic, validated numerically).
  * reset model: the electron leaves ms=-1 for ms=0 after an exponentially distributed time with
    mean tau_r; the memory acquires the random phase 2*pi*(omega1-omega0)*t. Retained coherence per
    reset: |E[exp(i 2 pi dw t)]| = (1 + (2 pi dw tau_r)^2)^(-1/2) (exact characteristic function);
    N_1/e = 2 / ln(1 + (2 pi dw tau_r)^2) resets.
  * gate-speed proxy: DD-type conditional rotation rate ~ A_perp (Taminiau-type gates).
  * A Monte-Carlo simulation of the full two-level nuclear evolution (including the ms=-1 axis tilt)
    validates the analytic reset formula on selected sites (fixed seed).
Hypothesis Q03-H1: within matched A_perp bins (+/-10%), N_1/e varies by more than 10x across sites.
Q03-H2 (link to T-G08D): depleting the 13C core to radius R removes the highest-gate-speed sites;
report, for each R, the fastest available memory (max A_perp) that still survives N_req resets.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.linalg import expm

from genlc.g05b import collect_provenance
from genlc.quantum_register import (
    GAMMA_C13, gipaw_c13_tensors_nv_frame, lattice_sites_nv_frame, nuclear_frequencies, point_dipole_tensor_hz,
)

PREREG = {"b_tesla": 0.05, "tau_reset_s": [1e-7, 1e-6], "r_min_a": 5.0, "r_max_a": 15.0,
          "a_perp_bins_hz": [5e3, 1e4, 2e4, 4e4, 8e4, 1.6e5], "bin_rel_width": 0.10, "h1_ratio": 10.0,
          "mc_sites": 6, "mc_resets": 20, "mc_samples": 4000, "seed": 42, "mc_rel_tol": 0.05,
          "depletion_radii_a": [0.0, 10.0, 15.0, 20.0], "depletion_domain_r_max_a": 25.0, "memory_requirement_resets": [100, 1000]}


def n_resets_1e(dw_hz: float, tau: float) -> float:
    x = (2 * math.pi * dw_hz * tau) ** 2
    return float("inf") if x == 0 else 2.0 / math.log1p(x)


def _nuclear_h(a_nv: np.ndarray, b_t: float) -> tuple[np.ndarray, np.ndarray]:
    sx = np.array([[0, 1], [1, 0]], dtype=complex) / 2
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex) / 2
    sz = np.array([[1, 0], [0, -1]], dtype=complex) / 2
    w_l = GAMMA_C13 * b_t
    return -w_l * sz, -(w_l + a_nv[2, 2]) * sz - a_nv[2, 0] * sx - a_nv[2, 1] * sy


def exact_reset_channel(a_nv: np.ndarray, b_t: float, tau: float) -> np.ndarray:
    """Exact exponential-dwell-averaged reset superoperator (column-stacked, 4x4).

    U(t) = exp(+i 2pi H0 t) exp(-i 2pi H1 t) (memory frame of omega0). With generators
    A = i2pi(H0 x 1 - 1 x H0^T), B = -i2pi(H1 x 1 - 1 x H1^T) [vec(U rho U^dag) = (U* x U) vec rho in
    row-major numpy kron convention handled below], E[e^{At} e^{Bt}] = sum_jk P_j Q_k / (1 - (a_j + b_k) tau).
    """
    h0, h1 = _nuclear_h(a_nv, b_t)
    i2 = np.eye(2)
    # numpy row-major vec: vec(X Y Z) = (X kron Z^T) vec(Y)
    ga = 2j * math.pi * (np.kron(h0, i2) - np.kron(i2, h0.T))
    gb = -2j * math.pi * (np.kron(h1, i2) - np.kron(i2, h1.T))
    a_val, a_vec = np.linalg.eig(ga)
    b_val, b_vec = np.linalg.eig(gb)
    a_inv, b_inv = np.linalg.inv(a_vec), np.linalg.inv(b_vec)
    s = np.zeros((4, 4), dtype=complex)
    for j in range(4):
        pj = np.outer(a_vec[:, j], a_inv[j, :])
        for k in range(4):
            qk = np.outer(b_vec[:, k], b_inv[k, :])
            s += (pj @ qk) / (1.0 - (a_val[j] + b_val[k]) * tau)
    return s


def coherence_after(s: np.ndarray, n: float) -> float:
    return _coh_curve(s, np.array([float(n)]))[0]


def _coh_curve(s: np.ndarray, ns: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(s)
    rho0 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex).reshape(-1)
    c = np.linalg.solve(v, rho0)
    out = []
    for n in ns:
        r = (v @ (w ** n * c)).reshape(2, 2)
        out.append(2 * abs(r[0, 1]))
    return np.array(out, dtype=float)


def n_resets_1e_exact(s: np.ndarray, n_cap: float = 1e7) -> float:
    """Smallest N with coherence <= 1/e (log-grid bracketing then bisection on the exact channel)."""
    grid = np.unique(np.round(np.logspace(0, math.log10(n_cap), 57)))
    coh = _coh_curve(s, grid)
    below = np.where(coh <= math.exp(-1))[0]
    if len(below) == 0:
        return float("inf")
    j = int(below[0])
    lo, hi = (grid[j - 1] if j > 0 else 0.0), grid[j]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if coherence_after(s, mid) > math.exp(-1):
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def mc_memory_coherence(a_nv: np.ndarray, b_t: float, tau: float, n_resets: int, n_samples: int, rng: np.random.Generator) -> float:
    """Full 2-level nuclear propagation with random ms=-1 dwell times; returns |<sigma_+>| retained.

    Each cycle: electron in ms=-1 for t ~ Exp(tau) (H1), then the ideal free evolution in ms=0 is
    undone in the rotating frame of omega0 (H0 commutes with the reference), i.e. only the
    stochastic part acts. Coherence measured relative to the deterministic mean phase.
    """
    sx = np.array([[0, 1], [1, 0]], dtype=complex) / 2
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex) / 2
    sz = np.array([[1, 0], [0, -1]], dtype=complex) / 2
    w_l = GAMMA_C13 * b_t
    h0 = -w_l * sz
    h1 = -(w_l + a_nv[2, 2]) * sz - a_nv[2, 0] * sx - a_nv[2, 1] * sy
    psi0 = np.array([1, 1], dtype=complex) / math.sqrt(2)
    acc = 0.0 + 0.0j
    for _ in range(n_samples):
        psi = psi0.copy()
        for _ in range(n_resets):
            t = rng.exponential(tau)
            psi = expm(-2j * math.pi * h1 * t) @ psi
            psi = expm(2j * math.pi * h0 * t) @ psi  # remove the ms=0 reference precession for the same time
        acc += 2.0 * np.conj(psi[0]) * psi[1]
    return float(abs(acc / n_samples))


def run_q03_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    t0 = time.perf_counter()
    b_t = PREREG["b_tesla"]
    rng = np.random.default_rng(PREREG["seed"])
    pts = lattice_sites_nv_frame(PREREG["r_min_a"], PREREG["r_max_a"])
    sites = []
    for r in pts:
        a = point_dipole_tensor_hz(r)
        f = nuclear_frequencies(a, b_t)
        rr = float(np.linalg.norm(r))
        row = {"r_a": rr, "theta_deg": float(math.degrees(math.acos(r[2] / rr))), "source": "point_dipole", **f}
        for tau in PREREG["tau_reset_s"]:
            row[f"N1e_tau{tau:.0e}"] = n_resets_1e_exact(exact_reset_channel(a, b_t, tau))
            row[f"N1e_phase_only_tau{tau:.0e}"] = n_resets_1e(f["delta_omega_hz"], tau)
        sites.append(row)
    for g in gipaw_c13_tensors_nv_frame():
        f = nuclear_frequencies(g["A_nv_hz"], b_t)
        row = {"label": g["label"], "source": "GIPAW", **f}
        for tau in PREREG["tau_reset_s"]:
            row[f"N1e_tau{tau:.0e}"] = n_resets_1e_exact(exact_reset_channel(np.asarray(g["A_nv_hz"]), b_t, tau))
            row[f"N1e_phase_only_tau{tau:.0e}"] = n_resets_1e(f["delta_omega_hz"], tau)
        sites.append(row)
    pd_sites = [s for s in sites if s["source"] == "point_dipole"]

    # H1: matched-A_perp bins
    tau_ref = PREREG["tau_reset_s"][1]
    key = f"N1e_tau{tau_ref:.0e}"
    bins = []
    for c in PREREG["a_perp_bins_hz"]:
        inb = [s for s in pd_sites if abs(s["A_perp_hz"] - c) <= PREREG["bin_rel_width"] * c]
        if len(inb) < 2:
            bins.append({"A_perp_center_hz": c, "n_sites": len(inb), "status": "INSUFFICIENT_SITES"})
            continue
        n = np.array([s[key] for s in inb])
        best, worst = max(inb, key=lambda s: s[key]), min(inb, key=lambda s: s[key])
        bins.append({"A_perp_center_hz": c, "n_sites": len(inb), "N1e_min": float(n.min()), "N1e_max": float(n.max()),
                     "ratio_max_min": float(n.max() / n.min()),
                     "theta_best_deg": best["theta_deg"], "theta_worst_deg": worst["theta_deg"],
                     "A_par_best_hz": best["A_par_hz"], "A_par_worst_hz": worst["A_par_hz"]})
    valid = [b for b in bins if "ratio_max_min" in b]
    h1 = all(b["ratio_max_min"] > PREREG["h1_ratio"] for b in valid) and len(valid) >= 3

    # MC validation of the analytic reset formula (selected sites spanning dw * tau)
    order = sorted(pd_sites, key=lambda s: s["delta_omega_hz"])
    pick = [order[int(i)] for i in np.linspace(0, len(order) - 1, PREREG["mc_sites"])]
    mc = []
    n_res = PREREG["mc_resets"] if (profile_override or cfg.get("active_profile", "standard")) != "smoke" else 4
    n_smp = PREREG["mc_samples"] if (profile_override or cfg.get("active_profile", "standard")) != "smoke" else 200
    for s in pick:
        r_vec = next(p for p in pts if abs(np.linalg.norm(p) - s["r_a"]) < 1e-9 and abs(math.degrees(math.acos(p[2] / np.linalg.norm(p))) - s["theta_deg"]) < 1e-9)
        a = point_dipole_tensor_hz(r_vec)
        sim = mc_memory_coherence(a, b_t, tau_ref, n_res, n_smp, rng)
        ana = (1.0 + (2 * math.pi * s["delta_omega_hz"] * tau_ref) ** 2) ** (-n_res / 2)
        exact = coherence_after(exact_reset_channel(a, b_t, tau_ref), n_res)
        mc.append({"r_a": s["r_a"], "theta_deg": s["theta_deg"], "delta_omega_hz": s["delta_omega_hz"], "A_perp_hz": s["A_perp_hz"],
                   "mc": sim, "exact_channel": exact, "phase_only_analytic": ana, "abs_err_exact": abs(sim - exact),
                   "abs_err_phase_only": abs(sim - ana), "mc_stat_err": 1.0 / math.sqrt(n_smp)})
    mc_ok = all(m["abs_err_exact"] <= 3 * m["mc_stat_err"] for m in mc)
    phase_only_ok = all(m["abs_err_phase_only"] <= 3 * m["mc_stat_err"] for m in mc)

    # H2 / link to T-G08D: best gate-speed x memory product outside a depleted core
    dep = []
    ext = []
    for r in lattice_sites_nv_frame(PREREG["r_min_a"], PREREG["depletion_domain_r_max_a"]):
        a = point_dipole_tensor_hz(r)
        f = nuclear_frequencies(a, b_t)
        rr = float(np.linalg.norm(r))
        ext.append({"r_a": rr, "theta_deg": float(math.degrees(math.acos(r[2] / rr))), "A_par_hz": f["A_par_hz"], "A_perp_hz": f["A_perp_hz"],
                    key: n_resets_1e_exact(exact_reset_channel(a, b_t, tau_ref))})
    for r_dep in PREREG["depletion_radii_a"]:
        avail = [s for s in ext if s["r_a"] >= r_dep]
        row = {"r_dep_a": r_dep, "n_sites_available_5_to_rmax": len(avail)}
        for n_req in PREREG["memory_requirement_resets"]:
            ok = [s for s in avail if s[key] >= n_req]
            best = max(ok, key=lambda s: s["A_perp_hz"]) if ok else None
            row[f"max_A_perp_hz_with_N1e_ge_{n_req}"] = best["A_perp_hz"] if best else 0.0
            row[f"best_site_N1e_ge_{n_req}"] = ({k: best[k] for k in ("r_a", "theta_deg", "A_par_hz", "A_perp_hz", key)} if best else None)
        dep.append(row)
    gates = {
        "Q03_1_mc_validates_exact_reset_channel": {"status": "PASS" if mc_ok else "FAIL", "n_sites": len(mc)},
        "Q03_1b_phase_only_formula_adequate": {"status": "PASS" if phase_only_ok else "FAIL_TILT_DEPOLARIZATION_NEGLECTED",
                                               "note": "Preregistered phase-only formula ignores the ms=-1 quantization-axis tilt; exact channel used for all rankings."},
        "Q03_2_H1_geometry_at_matched_gate_speed": {"status": "SUPPORTED" if h1 else "NOT_SUPPORTED", "rule": f"ratio > {PREREG['h1_ratio']} in every populated A_perp bin (>=3 bins)",
                                                   "n_bins": len(valid)},
        "Q03_3_depletion_tradeoff": {"status": "REPORTED"},
    }
    return {
        "milestone": "Q03", "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(), "preregistration": PREREG,
        "scientific_gates": gates, "matched_A_perp_bins": bins, "mc_validation": mc, "depletion_tradeoff": dep,
        "gipaw_sites": [s for s in sites if s["source"] == "GIPAW"],
        "n_point_dipole_sites": len(pd_sites),
        "interpretation": ("The angular dependence follows from the dipolar tensor (A_par ~ 3cos^2(theta)-1, A_perp ~ 3 sin(theta)cos(theta)); "
                           "this is established physics. GENLC adds a lattice-resolved, reset-model-validated ranking; no novelty is claimed."),
        "limitations": [
            "Point-dipole tensors (r >= 5 A); spin-density delocalization neglected.",
            "Reset model: single exponential dwell time, no ms=+1 or excited-state hyperfine during optical cycling.",
            "Nuclear-nuclear (bath) decoherence of the memory and 13C-13C flip-flops not included.",
            "Gate speed proxied by A_perp; actual DD gate times depend on sequence design.",
        ],
        "runtime_s": time.perf_counter() - t0,
    }
