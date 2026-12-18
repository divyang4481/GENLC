"""Spectral-density benchmarking vs graph-topology controls (G05B).

Evaluates whether observed differences across lattice geometries are explained by
phonon spectral density J(omega) and bath dispersion sigma_bath rather than
non-local graph topology:
1. Single-mode baseline (M=1) vs multimode Krylov bath (M=2, 3, 4) vs full N-mode graph bath
2. Synthetic non-graph spectral-density surrogates matched to (omega_p_eff, sigma_bath, G_e, G_n)
   or exact smoothed J(omega)
3. Cross-geometry matched-bandwidth (sigma_bath-matched) control
4. Quantitative predictive power (R^2, Pearson r, Spearman rho, LOGO-CV) of spectral descriptors
   (sigma_bath, ldos_omega_e, omega_bandwidth) for tau_e, backflow_e, and concurrence.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from genlc.coupling import _mode_profile, _solve_pinning_for_centroid, full_hamiltonian, lattice_modes
from genlc.geometry import site_index
from genlc.manybody import _orthonormal_krylov_basis, _phonon_operators, build_manybody_hamiltonian
from genlc.open_systems import (
    _evolve_lindblad_expm,
    _lorentzian_ldos,
    _two_qubit_metrics_from_density,
    matched_disordered_setup,
    solve_open_manybody_case,
    solve_open_single_excitation,
)


def _solve_from_bath_arrays(
    omega_modes: np.ndarray,
    g_ep: np.ndarray,
    g_np: np.ndarray,
    omega_e: float,
    omega_n: float,
    g_en: float,
    gamma_ph: float,
    gamma_phi: float,
    t_max: float,
    n_times: int,
    n_modes_mb: int = 2,
    n_ph_max_mb: int = 4,
) -> dict[str, Any]:
    """Run both single-excitation (full bath) and many-body (Krylov M-mode) dynamics for any bath."""
    # Single-excitation full bath
    h_exc = full_hamiltonian(omega_e, omega_n, g_en, omega_modes, g_ep, g_np)
    n_ph = len(omega_modes)
    dim = 3 + n_ph
    h_open = np.zeros((dim, dim), dtype=float)
    h_open[1:, 1:] = h_exc

    c_mats: list[np.ndarray] = []
    if gamma_ph > 0.0:
        rt = np.sqrt(gamma_ph)
        for k in range(n_ph):
            op = np.zeros((dim, dim), dtype=float)
            op[0, 3 + k] = rt
            c_mats.append(op)
    if gamma_phi > 0.0:
        rt = np.sqrt(2.0 * gamma_phi)
        for q_idx in (1, 2):
            op = np.zeros((dim, dim), dtype=float)
            op[q_idx, q_idx] = rt
            c_mats.append(op)

    rho_e0 = np.zeros((dim, dim), dtype=complex)
    rho_e0[1, 1] = 1.0
    times = np.linspace(0.0, t_max, n_times)
    states_e = _evolve_lindblad_expm(h_open, c_mats, [rho_e0], t_max, n_times)[0]
    p_e = np.array([float(np.real(st[1, 1])) for st in states_e])
    tau_e = float(np.trapezoid(p_e, times))
    backflow_e = float(np.sum(np.maximum(0.0, np.diff(p_e))))

    c_hat = g_ep / float(np.linalg.norm(g_ep))
    c_sq = c_hat ** 2
    omega_p_eff = float(np.sum(c_sq * omega_modes))
    sigma_bath = float(np.sqrt(max(0.0, float(np.sum(c_sq * (omega_modes - omega_p_eff) ** 2)))))
    ldos_e = _lorentzian_ldos(omega_e, omega_modes, g_ep, gamma_ph)

    # Many-body Krylov-Fock (M = min(n_modes_mb, n_ph))
    m_use = min(n_modes_mb, n_ph)
    q_mat = _orthonormal_krylov_basis(omega_modes, g_ep, g_np, n_modes=m_use)
    omega_rc = 0.5 * (q_mat.T @ np.diag(omega_modes) @ q_mat + (q_mat.T @ np.diag(omega_modes) @ q_mat).T)
    h_mb, meta = build_manybody_hamiltonian(
        omega_e, omega_n, g_en, omega_rc, q_mat.T @ g_ep, q_mat.T @ g_np, n_ph_max=n_ph_max_mb, rwa=False
    )
    dim_ph = meta["dim_ph"]
    dim_tot = meta["dim_total"]
    b_ops, _, _ = _phonon_operators(m_use, n_ph_max_mb)
    eye_spin = np.eye(4, dtype=float)
    eye_ph = np.eye(dim_ph, dtype=float)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    eye_2 = np.eye(2, dtype=float)
    sz_e, sz_n = np.kron(sz, eye_2), np.kron(eye_2, sz)

    c_mb: list[np.ndarray] = []
    if gamma_ph > 0.0:
        rt = np.sqrt(gamma_ph)
        for bm in b_ops:
            c_mb.append(rt * np.kron(eye_spin, bm))
    if gamma_phi > 0.0:
        rt = np.sqrt(0.5 * gamma_phi)
        c_mb.append(rt * np.kron(sz_e, eye_ph))
        c_mb.append(rt * np.kron(sz_n, eye_ph))

    psi_bell = np.zeros(dim_tot, dtype=complex)
    psi_bell[1 * dim_ph] = 1.0 / np.sqrt(2.0)
    psi_bell[2 * dim_ph] = 1.0 / np.sqrt(2.0)
    psi_11 = np.zeros(dim_tot, dtype=complex)
    psi_11[3 * dim_ph] = 1.0

    st_bell, st_11 = _evolve_lindblad_expm(
        h_mb, c_mb, [np.outer(psi_bell, psi_bell.conj()), np.outer(psi_11, psi_11.conj())], t_max, 61
    )
    bell_c = np.array([_two_qubit_metrics_from_density(s, dim_ph)["concurrence"] for s in st_bell])
    q_c = np.array([_two_qubit_metrics_from_density(s, dim_ph)["concurrence"] for s in st_11])

    return {
        "omega_p_eff": omega_p_eff,
        "sigma_bath": sigma_bath,
        "omega_bandwidth": float(np.max(omega_modes) - np.min(omega_modes)),
        "ldos_omega_e": ldos_e,
        "tau_e": tau_e,
        "backflow_e": backflow_e,
        "p_e_final": float(p_e[-1]),
        "bell_c_mean": float(np.mean(bell_c)),
        "quench_c_max": float(np.max(q_c)),
    }


def build_moment_matched_surrogate_bath(
    n_modes: int,
    target_omega_p: float,
    target_sigma_bath: float,
    target_g_e: float,
    target_g_n: float,
    half_width_sigma: float = 2.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a non-graph N-mode bath matching (omega_p_eff, sigma_bath, G_e, G_n) exactly."""
    if n_modes < 2 or target_sigma_bath <= 0.0:
        return (
            np.array([target_omega_p], dtype=float),
            np.array([target_g_e], dtype=float),
            np.array([target_g_n], dtype=float),
        )
    grid = np.linspace(-half_width_sigma, half_width_sigma, n_modes)
    raw_w = np.exp(-0.5 * (grid ** 2))
    c_hat = np.sqrt(raw_w / np.sum(raw_w))
    # Zero mean and unit variance under weights c_hat**2
    c_sq = c_hat ** 2
    grid_centered = grid - float(np.sum(c_sq * grid))
    raw_std = float(np.sqrt(np.sum(c_sq * (grid_centered ** 2))))
    omega_modes = target_omega_p + (target_sigma_bath / raw_std) * grid_centered
    # Ensure strictly positive frequencies
    omega_modes = np.maximum(0.05, omega_modes)
    return omega_modes, target_g_e * c_hat, target_g_n * c_hat


def _calibrate_kappa_for_sigma(
    kind: str,
    side: int,
    target_omega_p: float,
    target_sigma_bath: float,
    seed: int = 42,
) -> tuple[float, float]:
    """Bisect kappa > 0 (with nested omega_pin bisection) to match both omega_p_eff and sigma_bath."""
    site_e = site_index(kind, side, role="interior")

    def eval_sigma(kappa_val: float) -> tuple[float, float]:
        pin = _solve_pinning_for_centroid(
            kind, side, kappa=kappa_val, site=site_e, kernel="displacement",
            target_omega_p=target_omega_p, seed=seed,
        )
        modes = lattice_modes(kind, side, omega_pin=pin, kappa=kappa_val, seed=seed)
        prof = _mode_profile(modes, site=site_e, omega_pin=pin, kernel="displacement")
        c_sq = (prof / float(np.linalg.norm(prof))) ** 2
        w_eff = float(np.sum(c_sq * modes["omega"]))
        sig = float(np.sqrt(max(0.0, float(np.sum(c_sq * (modes["omega"] - w_eff) ** 2)))))
        return sig, pin

    lo, hi = 1e-4, 2.5
    sig_hi, pin_hi = eval_sigma(hi)
    while sig_hi < target_sigma_bath and hi < 10.0:
        hi *= 1.5
        sig_hi, pin_hi = eval_sigma(hi)
    best_pin = pin_hi
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        sig_mid, pin_mid = eval_sigma(mid)
        best_pin = pin_mid
        if sig_mid < target_sigma_bath:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), best_pin


def _ols_and_logo_cv(
    x_mat: np.ndarray,
    y: np.ndarray,
    groups: list[str],
) -> dict[str, Any]:
    """Fit OLS y ~ [1, X] and compute in-sample R^2 and Leave-One-Geometry-Out CV R^2."""
    n = len(y)
    design = np.column_stack([np.ones(n), x_mat])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    y_hat = design @ beta
    resid = y - y_hat
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 1e-15 else 0.0
    rmse = float(np.sqrt(np.mean(resid ** 2)))

    # Leave-one-geometry-out cross validation
    unique_groups = sorted(set(groups))
    cv_preds = np.zeros(n, dtype=float)
    for g in unique_groups:
        test_mask = np.array([grp == g for grp in groups])
        train_mask = ~test_mask
        b_tr, _, _, _ = np.linalg.lstsq(design[train_mask], y[train_mask], rcond=None)
        cv_preds[test_mask] = design[test_mask] @ b_tr
    cv_resid = y - cv_preds
    cv_r2 = 1.0 - float(np.sum(cv_resid ** 2)) / ss_tot if ss_tot > 1e-15 else 0.0
    cv_rmse = float(np.sqrt(np.mean(cv_resid ** 2)))

    return {
        "r2": float(r2),
        "rmse": rmse,
        "logo_cv_r2": float(cv_r2),
        "logo_cv_rmse": cv_rmse,
        "residual_std": float(np.std(resid, ddof=1)) if n > 1 else 0.0,
        "residual_rel_std": float(np.std(resid, ddof=1) / np.mean(y)) if n > 1 and abs(np.mean(y)) > 1e-12 else 0.0,
    }


def run_spectral_benchmark_suite(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compare single-mode, multimode Krylov, full graph, and matched spectral-density controls."""
    side = int(cfg.get("grid_side", 4))
    seed = int(cfg.get("seed", 42))
    omega_e = float(cfg.get("omega_e", 1.15))
    omega_n = float(cfg.get("omega_n", 1.00))
    g_en = float(cfg.get("g_en", 0.25))
    kappa_ref = float(cfg.get("kappa_ref", 0.35))
    target_omega_p = float(cfg.get("target_omega_p", 1.10))
    g_e = float(cfg.get("g_e", 0.40))
    g_n = float(cfg.get("g_n", 0.12))
    gamma_ph = float(cfg.get("gamma_ph", 0.05))
    gamma_phi = float(cfg.get("gamma_phi", 0.02))
    t_max = float(cfg.get("t_max", 30.0))
    n_times = int(cfg.get("n_times", 121))
    geometries = list(cfg.get("geometries", ["line", "ring", "square", "torus", "random_4reg"]))
    kappa_grid = [float(k) for k in cfg.get("kappa_grid", [0.08, 0.20, 0.35, 0.60])]

    # 1. Bath representation comparison on torus (M=1 baseline, M=2/3/4 Krylov, full N=16, moment-matched surrogate)
    torus_setup = matched_disordered_setup(
        "torus", side, kappa_ref, target_omega_p, g_e, g_n, disorder_width=0.0, graph_seed=seed
    )
    w_torus = torus_setup["modes"]["omega"]
    ge_torus = torus_setup["g_ep"]
    gn_torus = torus_setup["g_np"]

    bath_hierarchy: dict[str, Any] = {}
    bath_hierarchy["single_mode_m1"] = _solve_from_bath_arrays(
        np.array([torus_setup["omega_p_eff"]]),
        np.array([torus_setup["g_e_eff"]]),
        np.array([torus_setup["g_n_eff"]]),
        omega_e, omega_n, g_en, gamma_ph, gamma_phi, t_max, n_times, n_modes_mb=1, n_ph_max_mb=4,
    )
    for m_val in (2, 3, 4):
        q_mat = _orthonormal_krylov_basis(w_torus, ge_torus, gn_torus, n_modes=m_val)
        evals_rc, u_rc = np.linalg.eigh(0.5 * (q_mat.T @ np.diag(w_torus) @ q_mat + (q_mat.T @ np.diag(w_torus) @ q_mat).T))
        ge_eff_m = u_rc.T @ (q_mat.T @ ge_torus)
        gn_eff_m = u_rc.T @ (q_mat.T @ gn_torus)
        bath_hierarchy[f"multimode_m{m_val}"] = _solve_from_bath_arrays(
            evals_rc, ge_eff_m, gn_eff_m,
            omega_e, omega_n, g_en, gamma_ph, gamma_phi, t_max, n_times,
            n_modes_mb=min(m_val, 3), n_ph_max_mb=4,
        )
    bath_hierarchy["full_graph_torus_n16"] = _solve_from_bath_arrays(
        w_torus, ge_torus, gn_torus,
        omega_e, omega_n, g_en, gamma_ph, gamma_phi, t_max, n_times, n_modes_mb=2, n_ph_max_mb=4,
    )
    w_surr, ge_surr, gn_surr = build_moment_matched_surrogate_bath(
        side ** 2, torus_setup["omega_p_eff"], torus_setup["sigma_bath"], g_e, g_n
    )
    bath_hierarchy["moment_matched_surrogate_n16"] = _solve_from_bath_arrays(
        w_surr, ge_surr, gn_surr,
        omega_e, omega_n, g_en, gamma_ph, gamma_phi, t_max, n_times, n_modes_mb=2, n_ph_max_mb=4,
    )

    # 2. Per-geometry full graph vs moment-matched non-graph surrogate at kappa_ref=0.35
    per_geometry_vs_surrogate: dict[str, Any] = {}
    for kind in geometries:
        st = matched_disordered_setup(
            kind, side, kappa_ref, target_omega_p, g_e, g_n, disorder_width=0.0, graph_seed=seed
        )
        full_res = _solve_from_bath_arrays(
            st["modes"]["omega"], st["g_ep"], st["g_np"],
            omega_e, omega_n, g_en, gamma_ph, gamma_phi, t_max, n_times, n_modes_mb=2, n_ph_max_mb=4,
        )
        ws, ges, gns = build_moment_matched_surrogate_bath(
            side ** 2, st["omega_p_eff"], st["sigma_bath"], g_e, g_n
        )
        surr_res = _solve_from_bath_arrays(
            ws, ges, gns,
            omega_e, omega_n, g_en, gamma_ph, gamma_phi, t_max, n_times, n_modes_mb=2, n_ph_max_mb=4,
        )
        per_geometry_vs_surrogate[kind] = {
            "graph": full_res,
            "surrogate": surr_res,
            "tau_e_rel_diff_graph_vs_surr": float((full_res["tau_e"] - surr_res["tau_e"]) / full_res["tau_e"]),
            "bell_c_rel_diff_graph_vs_surr": float((full_res["bell_c_mean"] - surr_res["bell_c_mean"]) / full_res["bell_c_mean"]),
        }

    # 3. Matched-bandwidth (sigma_bath = target_sigma) cross-geometry control
    target_sigma = float(torus_setup["sigma_bath"])
    sigma_matched_controls: dict[str, Any] = {}
    for kind in geometries:
        k_sig, pin_sig = _calibrate_kappa_for_sigma(kind, side, target_omega_p, target_sigma, seed=seed)
        modes_sig = lattice_modes(kind, side, omega_pin=pin_sig, kappa=k_sig, seed=seed)
        site_e = site_index(kind, side, role="interior")
        prof = _mode_profile(modes_sig, site=site_e, omega_pin=pin_sig, kernel="displacement")
        pnorm = float(np.linalg.norm(prof))
        g_ep_sig = (g_e / pnorm) * prof
        g_np_sig = (g_n / pnorm) * prof
        res_sig = _solve_from_bath_arrays(
            modes_sig["omega"], g_ep_sig, g_np_sig,
            omega_e, omega_n, g_en, gamma_ph, gamma_phi, t_max, n_times, n_modes_mb=2, n_ph_max_mb=4,
        )
        res_sig["calibrated_kappa"] = float(k_sig)
        sigma_matched_controls[kind] = res_sig

    # 4. Predictive dataset across geometries x kappa_grid (single-excitation + many-body)
    dataset: list[dict[str, Any]] = []
    for k_val in kappa_grid:
        for kind in geometries:
            r1 = solve_open_single_excitation(
                kind, side, omega_e, omega_n, g_en, k_val, target_omega_p, g_e, g_n,
                gamma_ph=gamma_ph, gamma_phi=gamma_phi, disorder_width=0.0,
                t_max=t_max, n_times=n_times, graph_seed=seed,
            )
            rmb = solve_open_manybody_case(
                kind, side, omega_e, omega_n, g_en, k_val, target_omega_p, g_e, g_n,
                n_modes=2, n_ph_max=4, gamma_ph=gamma_ph, gamma_phi=gamma_phi, n_th=0.0,
                t_max=t_max, n_times=61, graph_seed=seed,
            )
            st_k = matched_disordered_setup(
                kind, side, k_val, target_omega_p, g_e, g_n, disorder_width=0.0, graph_seed=seed
            )
            bw = float(st_k["modes"]["omega"].max() - st_k["modes"]["omega"].min())
            dataset.append({
                "geometry": kind,
                "kappa_ref": k_val,
                "sigma_bath": float(r1["sigma_bath"]),
                "ldos_omega_e": float(r1["ldos_omega_e"]),
                "omega_bandwidth": bw,
                "tau_e": float(r1["tau_e"]),
                "backflow_e": float(r1["backflow_e"]),
                "bell_c_mean": float(rmb["bell_c_mean"]),
                "quench_c_max": float(rmb["quench_c_max"]),
            })

    groups = [d["geometry"] for d in dataset]
    x_sigma = np.array([d["sigma_bath"] for d in dataset], dtype=float)
    x_ldos = np.array([d["ldos_omega_e"] for d in dataset], dtype=float)
    x_bw = np.array([d["omega_bandwidth"] for d in dataset], dtype=float)
    x_multi = np.column_stack([x_sigma, x_ldos, x_bw])

    predictors_summary: dict[str, Any] = {}
    for target_key in ("tau_e", "backflow_e", "bell_c_mean", "quench_c_max"):
        y = np.array([d[target_key] for d in dataset], dtype=float)
        predictors_summary[target_key] = {
            "corr_sigma_bath": {
                "pearson_r": float(stats.pearsonr(x_sigma, y).statistic),
                "spearman_rho": float(stats.spearmanr(x_sigma, y).statistic),
            },
            "corr_ldos_omega_e": {
                "pearson_r": float(stats.pearsonr(x_ldos, y).statistic),
                "spearman_rho": float(stats.spearmanr(x_ldos, y).statistic),
            },
            "corr_omega_bandwidth": {
                "pearson_r": float(stats.pearsonr(x_bw, y).statistic),
                "spearman_rho": float(stats.spearmanr(x_bw, y).statistic),
            },
            "ols_sigma_only": _ols_and_logo_cv(x_sigma[:, None], y, groups),
            "ols_all_spectral_descriptors": _ols_and_logo_cv(x_multi, y, groups),
        }

    # Summarize spread reduction from trace-matched (unmatched sigma_bath) to sigma_bath-matched
    trace_taus = [per_geometry_vs_surrogate[g]["graph"]["tau_e"] for g in geometries]
    sig_taus = [sigma_matched_controls[g]["tau_e"] for g in geometries]
    trace_bells = [per_geometry_vs_surrogate[g]["graph"]["bell_c_mean"] for g in geometries]
    sig_bells = [sigma_matched_controls[g]["bell_c_mean"] for g in geometries]

    def _rel_spread(vals: list[float]) -> float:
        m = float(np.mean(vals))
        return float((max(vals) - min(vals)) / m) if abs(m) > 1e-12 else 0.0

    return {
        "bath_hierarchy_torus": bath_hierarchy,
        "per_geometry_vs_surrogate": per_geometry_vs_surrogate,
        "sigma_matched_controls": sigma_matched_controls,
        "target_sigma_bath": target_sigma,
        "spread_comparison": {
            "trace_matched_tau_e_rel_spread": _rel_spread(trace_taus),
            "sigma_matched_tau_e_rel_spread": _rel_spread(sig_taus),
            "trace_matched_bell_c_rel_spread": _rel_spread(trace_bells),
            "sigma_matched_bell_c_rel_spread": _rel_spread(sig_bells),
        },
        "regression_dataset": dataset,
        "predictive_power": predictors_summary,
    }
