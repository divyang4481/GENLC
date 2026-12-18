"""Statistical and topology validation for matched lattice networks (G05B).

Separates uncertainty across:
- Graph realizations (independent random 4-regular graph seeds)
- Static pinning disorder realizations
- Site embedding locations
- Finite system size (N=16, 25, 36)
- Numerical truncation (Fock cutoff / Krylov modes)

Implements paired comparisons, bootstrap CIs, Hedges' g effect sizes, and
Two One-Sided Tests (TOST) equivalence testing with a predefined margin.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from genlc.coupling import lattice_modes, solve_matched_case
from genlc.geometry import adjacency, site_index
from genlc.open_systems import (
    solve_open_manybody_case,
    solve_open_single_excitation,
)


def bootstrap_ci(
    values: np.ndarray,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute percentile bootstrap CI and SE for the sample mean."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot bootstrap empty array")
    mean = float(np.mean(arr))
    if n == 1:
        return {"mean": mean, "se_boot": 0.0, "ci_low": mean, "ci_high": mean}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = 1.0 - confidence
    ci_low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean": mean,
        "se_boot": float(np.std(boot_means, ddof=1)),
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def paired_tost_and_effects(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    eq_margin: float,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Perform paired t-test, TOST equivalence test against +-eq_margin, bootstrap CIs, and effect sizes.

    Difference is defined as diff = b_vals - a_vals (e.g. random_4reg - torus).
    Equivalence holds at alpha=0.05 only when p_tost < 0.05 (equivalently 90% CI in [-eq_margin, +eq_margin]).
    """
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("Paired arrays must have identical shape with n >= 2")
    n = len(a)
    diff = b - a
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    se_diff = sd_diff / np.sqrt(n)

    # Normal/t 95% and 90% CIs on paired difference
    t_crit_95 = float(stats.t.ppf(0.975, df=n - 1))
    t_crit_90 = float(stats.t.ppf(0.95, df=n - 1))
    ci95_t = [mean_diff - t_crit_95 * se_diff, mean_diff + t_crit_95 * se_diff]
    ci90_t = [mean_diff - t_crit_90 * se_diff, mean_diff + t_crit_90 * se_diff]

    boot_diff = bootstrap_ci(diff, n_bootstrap=n_bootstrap, confidence=0.95, seed=seed)
    boot_a = bootstrap_ci(a, n_bootstrap=n_bootstrap, confidence=0.95, seed=seed + 1)
    boot_b = bootstrap_ci(b, n_bootstrap=n_bootstrap, confidence=0.95, seed=seed + 2)

    # Independent-group Hedges' g and paired Cohen's d_z
    sd_a = float(np.std(a, ddof=1))
    sd_b = float(np.std(b, ddof=1))
    sp = np.sqrt(0.5 * (sd_a ** 2 + sd_b ** 2))
    correction = 1.0 - 3.0 / max(1.0, 4.0 * (2 * n - 2) - 1.0)
    hedges_g = float(((mean_b - mean_a) / sp) * correction) if sp > 1e-15 else 0.0
    cohens_dz = float(mean_diff / sd_diff) if sd_diff > 1e-15 else 0.0

    # Two-sided paired difference test and TOST equivalence test
    if se_diff <= 1e-15:
        p_diff = 1.0 if abs(mean_diff) <= 1e-15 else 0.0
        p_tost = 0.0 if abs(mean_diff) < eq_margin else 1.0
    else:
        t_stat = mean_diff / se_diff
        p_diff = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
        t_low = (mean_diff - (-eq_margin)) / se_diff
        t_high = (eq_margin - mean_diff) / se_diff
        p_low = float(stats.t.sf(t_low, df=n - 1))
        p_high = float(stats.t.sf(t_high, df=n - 1))
        p_tost = max(p_low, p_high)

    equivalent = bool(p_tost < 0.05)
    stat_different = bool(p_diff < 0.05)
    if equivalent and not stat_different:
        verdict = "equivalent_no_difference"
    elif equivalent and stat_different:
        verdict = "statistically_different_but_practically_equivalent"
    elif not equivalent and stat_different:
        verdict = "non_equivalent_significant_difference"
    else:
        verdict = "inconclusive"

    rel_diff = mean_diff / mean_a if abs(mean_a) > 1e-12 else 0.0
    return {
        "n_pairs": int(n),
        "mean_torus": mean_a,
        "mean_random_4reg": mean_b,
        "torus_boot_ci95": [boot_a["ci_low"], boot_a["ci_high"]],
        "random_4reg_boot_ci95": [boot_b["ci_low"], boot_b["ci_high"]],
        "mean_diff": mean_diff,
        "rel_diff": float(rel_diff),
        "se_diff": float(se_diff),
        "ci95_t": ci95_t,
        "ci90_t": ci90_t,
        "boot_ci95_diff": [boot_diff["ci_low"], boot_diff["ci_high"]],
        "eq_margin": float(eq_margin),
        "p_diff": p_diff,
        "p_tost": float(p_tost),
        "equivalent_at_alpha_0_05": equivalent,
        "hedges_g": hedges_g,
        "cohens_dz": cohens_dz,
        "verdict": verdict,
    }


def _solve_open_at_site(
    kind: str,
    side: int,
    site_e: int,
    omega_e: float,
    omega_n: float,
    g_en: float,
    kappa_ref: float,
    target_omega_p: float,
    target_g_e: float,
    target_g_n: float,
    gamma_ph: float,
    gamma_phi: float,
    disorder_width: float,
    t_max: float,
    n_times: int,
    graph_seed: int,
    disorder_seed: int,
) -> dict[str, float]:
    """Solve single-excitation open dynamics at an explicit site index `site_e`."""
    from genlc.coupling import _mode_profile, _solve_pinning_for_centroid, full_hamiltonian
    from genlc.open_systems import _evolve_lindblad_expm, _lorentzian_ldos, disordered_lattice_modes

    base = lattice_modes(kind, side, omega_pin=1.0, kappa=kappa_ref, seed=graph_seed)
    kappa = kappa_ref * (2.0 / base["mean_degree"])
    omega_pin = _solve_pinning_for_centroid(
        kind, side, kappa=kappa, site=site_e, kernel="displacement", target_omega_p=target_omega_p, seed=graph_seed
    )
    clean = lattice_modes(kind, side, omega_pin=omega_pin, kappa=kappa, seed=graph_seed)
    clean_pe = _mode_profile(clean, site=site_e, omega_pin=omega_pin, kernel="displacement")
    scale_e = target_g_e / float(np.linalg.norm(clean_pe))
    scale_n = target_g_n / float(np.linalg.norm(clean_pe))

    modes = disordered_lattice_modes(
        kind, side, omega_pin=omega_pin, kappa=kappa,
        disorder_width=disorder_width, graph_seed=graph_seed, disorder_seed=disorder_seed,
    )
    prof = _mode_profile(modes, site=site_e, omega_pin=omega_pin, kernel="displacement")
    g_ep, g_np = scale_e * prof, scale_n * prof
    c_hat = prof / float(np.linalg.norm(prof))
    omega_p_eff = float(np.sum((c_hat ** 2) * modes["omega"]))
    sigma_bath = float(np.sqrt(max(0.0, float(np.sum((c_hat ** 2) * (modes["omega"] - omega_p_eff) ** 2)))))

    h_exc = full_hamiltonian(omega_e, omega_n, g_en, modes["omega"], g_ep, g_np)
    n_ph = len(modes["omega"])
    dim = 3 + n_ph
    h_open = np.zeros((dim, dim), dtype=float)
    h_open[1:, 1:] = h_exc
    c_mats = []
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
    states_e = _evolve_lindblad_expm(h_open, c_mats, [rho_e0], t_max, n_times)[0]
    times = np.linspace(0.0, t_max, n_times)
    p_e = np.array([float(np.real(st[1, 1])) for st in states_e])
    return {
        "tau_e": float(np.trapezoid(p_e, times)),
        "backflow_e": float(np.sum(np.maximum(0.0, np.diff(p_e)))),
        "p_e_final": float(p_e[-1]),
        "sigma_bath": sigma_bath,
        "ldos_omega_e": _lorentzian_ldos(omega_e, modes["omega"], g_ep, gamma_ph),
        "bright_ipr": float(np.sum((c_hat ** 2) * modes["ipr_modes"])),
    }


def run_statistical_validation_suite(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run multi-graph-seed, disorder, site, size, and truncation uncertainty validation."""
    side = int(cfg.get("grid_side", 4))
    base_seed = int(cfg.get("seed", 42))
    omega_e = float(cfg.get("omega_e", 1.15))
    omega_n = float(cfg.get("omega_n", 1.00))
    g_en = float(cfg.get("g_en", 0.25))
    kappa_ref = float(cfg.get("kappa_ref", 0.35))
    target_omega_p = float(cfg.get("target_omega_p", 1.10))
    g_e = float(cfg.get("g_e", 0.40))
    g_n = float(cfg.get("g_n", 0.12))
    gamma_ph = float(cfg.get("gamma_ph", 0.05))
    gamma_phi = float(cfg.get("gamma_phi", 0.02))
    disorder_width = float(cfg.get("disorder_width", 0.40))
    t_max = float(cfg.get("t_max", 30.0))
    n_times = int(cfg.get("n_times", 121))

    n_graph_seeds = int(cfg.get("n_graph_seeds", 10))
    n_disorder_per_graph = int(cfg.get("n_disorder_per_graph", 5))
    n_sites_sample = int(cfg.get("n_sites_sample", 4))
    n_bootstrap = int(cfg.get("n_bootstrap", 2000))
    eq_margin_rel = float(cfg.get("eq_margin_rel", 0.05))
    size_sweep = [int(s) for s in cfg.get("size_sweep", [4, 5, 6])]

    graph_seeds = [base_seed + 100 * i for i in range(n_graph_seeds)]

    # 1. Paired torus vs random_4reg across multiple independent graph seeds (clean + disordered)
    clean_torus = solve_open_single_excitation(
        "torus", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
        gamma_ph=gamma_ph, gamma_phi=gamma_phi, disorder_width=0.0,
        t_max=t_max, n_times=n_times, graph_seed=base_seed,
    )
    clean_rand_rows = [
        solve_open_single_excitation(
            "random_4reg", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            gamma_ph=gamma_ph, gamma_phi=gamma_phi, disorder_width=0.0,
            t_max=t_max, n_times=n_times, graph_seed=gs,
        )
        for gs in graph_seeds
    ]

    # Paired disordered comparison: each graph seed gs paired with torus under identical disorder seeds
    paired_torus_rows = []
    paired_rand_rows = []
    cell_matrix_tau_e: list[list[float]] = []
    for g_idx, gs in enumerate(graph_seeds):
        torus_sub = []
        rand_sub = []
        for d_idx in range(n_disorder_per_graph):
            d_seed = base_seed + 5000 + g_idx * 100 + d_idx
            rt = solve_open_single_excitation(
                "torus", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
                gamma_ph=gamma_ph, gamma_phi=gamma_phi, disorder_width=disorder_width,
                t_max=t_max, n_times=n_times, graph_seed=gs, disorder_seed=d_seed,
            )
            rr = solve_open_single_excitation(
                "random_4reg", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
                gamma_ph=gamma_ph, gamma_phi=gamma_phi, disorder_width=disorder_width,
                t_max=t_max, n_times=n_times, graph_seed=gs, disorder_seed=d_seed,
            )
            torus_sub.append(rt)
            rand_sub.append(rr)
        cell_matrix_tau_e.append([r["tau_e"] for r in rand_sub])
        # Graph-level means form independent graph pairs (n = n_graph_seeds)
        paired_torus_rows.append({
            k: float(np.mean([r[k] for r in torus_sub]))
            for k in ("tau_e", "backflow_e", "coherence_int", "bright_ipr", "ldos_omega_e", "sigma_bath")
        })
        paired_rand_rows.append({
            k: float(np.mean([r[k] for r in rand_sub]))
            for k in ("tau_e", "backflow_e", "coherence_int", "bright_ipr", "ldos_omega_e", "sigma_bath")
        })

    # 2. Many-body open paired comparison across graph seeds (M=2, N_ph_max=4)
    mb_torus = solve_open_manybody_case(
        "torus", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
        n_modes=2, n_ph_max=4, gamma_ph=gamma_ph, gamma_phi=gamma_phi, n_th=0.0,
        t_max=t_max, n_times=61, graph_seed=base_seed,
    )
    mb_rand_rows = [
        solve_open_manybody_case(
            "random_4reg", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            n_modes=2, n_ph_max=4, gamma_ph=gamma_ph, gamma_phi=gamma_phi, n_th=0.0,
            t_max=t_max, n_times=61, graph_seed=gs,
        )
        for gs in graph_seeds
    ]

    # Run TOST equivalence + effect sizes on key metrics
    metric_keys = ("tau_e", "backflow_e", "coherence_int", "bright_ipr", "ldos_omega_e")
    disordered_comparisons: dict[str, Any] = {}
    for mk in metric_keys:
        a_vals = np.array([r[mk] for r in paired_torus_rows], dtype=float)
        b_vals = np.array([r[mk] for r in paired_rand_rows], dtype=float)
        margin = eq_margin_rel * abs(float(np.mean(a_vals)))
        disordered_comparisons[mk] = paired_tost_and_effects(
            a_vals, b_vals, eq_margin=margin, n_bootstrap=n_bootstrap, seed=base_seed
        )

    clean_comparisons: dict[str, Any] = {}
    for mk in metric_keys:
        a_vals = np.full(n_graph_seeds, float(clean_torus[mk]), dtype=float)
        b_vals = np.array([r[mk] for r in clean_rand_rows], dtype=float)
        margin = eq_margin_rel * abs(float(clean_torus[mk]))
        clean_comparisons[mk] = paired_tost_and_effects(
            a_vals, b_vals, eq_margin=margin, n_bootstrap=n_bootstrap, seed=base_seed + 10
        )

    mb_comparisons: dict[str, Any] = {}
    for mk in ("bell_c_mean", "quench_c_max", "quench_c_mean"):
        a_vals = np.full(n_graph_seeds, float(mb_torus[mk]), dtype=float)
        b_vals = np.array([r[mk] for r in mb_rand_rows], dtype=float)
        margin = eq_margin_rel * abs(float(mb_torus[mk]))
        mb_comparisons[mk] = paired_tost_and_effects(
            a_vals, b_vals, eq_margin=margin, n_bootstrap=n_bootstrap, seed=base_seed + 20
        )

    # 3. Site-location uncertainty (random_4reg sites + square corner/edge/interior)
    site_indices = [int(i) for i in np.linspace(0, side ** 2 - 1, min(n_sites_sample, side ** 2), dtype=int)]
    rand_site_runs = []
    for gs in graph_seeds[:min(4, len(graph_seeds))]:
        for s_idx in site_indices:
            rand_site_runs.append(
                _solve_open_at_site(
                    "random_4reg", side, s_idx, omega_e, omega_n, g_en, kappa_ref,
                    target_omega_p, g_e, g_n, gamma_ph, gamma_phi, 0.0, t_max, n_times, gs, 0,
                )
            )
    square_role_runs = {
        role: _solve_open_at_site(
            "square", side, site_index("square", side, role=role), omega_e, omega_n, g_en,
            kappa_ref, target_omega_p, g_e, g_n, gamma_ph, gamma_phi, 0.0, t_max, n_times, base_seed, 0,
        )
        for role in ("corner", "edge", "interior")
    }

    # 4. Finite system-size sweep (N=16, 25, 36)
    size_comparison: dict[str, Any] = {}
    for s_val in size_sweep:
        t_res = solve_open_single_excitation(
            "torus", s_val, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            gamma_ph=gamma_ph, gamma_phi=gamma_phi, disorder_width=0.0,
            t_max=t_max, n_times=n_times, graph_seed=base_seed,
        )
        r_res_list = [
            solve_open_single_excitation(
                "random_4reg", s_val, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
                gamma_ph=gamma_ph, gamma_phi=gamma_phi, disorder_width=0.0,
                t_max=t_max, n_times=n_times, graph_seed=gs,
            )
            for gs in graph_seeds[:min(5, len(graph_seeds))]
        ]
        r_tau = np.array([r["tau_e"] for r in r_res_list], dtype=float)
        size_comparison[str(s_val ** 2)] = {
            "grid_side": int(s_val),
            "nodes": int(s_val ** 2),
            "torus_tau_e": float(t_res["tau_e"]),
            "torus_sigma_bath": float(t_res["sigma_bath"]),
            "random_4reg_tau_e_mean": float(np.mean(r_tau)),
            "random_4reg_tau_e_std": float(np.std(r_tau, ddof=1)) if len(r_tau) > 1 else 0.0,
            "rel_diff_tau_e": float((np.mean(r_tau) - t_res["tau_e"]) / t_res["tau_e"]),
        }

    # 5. Variance decomposition across sources of uncertainty for tau_e
    mat = np.asarray(cell_matrix_tau_e, dtype=float)  # shape (n_graph_seeds, n_disorder_per_graph)
    within_graph_var = float(np.mean(np.var(mat, axis=1, ddof=1))) if mat.shape[1] > 1 else 0.0
    graph_means = np.mean(mat, axis=1)
    between_graph_raw_var = float(np.var(graph_means, ddof=1)) if mat.shape[0] > 1 else 0.0
    # Random-effects ANOVA unbiased estimator: var(graph) = max(0, MS_between - var_disorder/k)
    var_graph_re = max(0.0, between_graph_raw_var - within_graph_var / max(1, mat.shape[1]))
    var_graph_clean = float(np.var([r["tau_e"] for r in clean_rand_rows], ddof=1)) if len(clean_rand_rows) > 1 else 0.0
    var_site_rand = float(np.var([r["tau_e"] for r in rand_site_runs], ddof=1)) if len(rand_site_runs) > 1 else 0.0
    var_square_roles = float(np.var([r["tau_e"] for r in square_role_runs.values()], ddof=1))
    finite_size_span = float(
        max(v["torus_tau_e"] for v in size_comparison.values())
        - min(v["torus_tau_e"] for v in size_comparison.values())
    )
    # Truncation uncertainty estimate from many-body open n_ph=4->5 on torus
    mb_nph4 = solve_open_manybody_case(
        "torus", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
        n_modes=2, n_ph_max=4, gamma_ph=gamma_ph, gamma_phi=gamma_phi, n_th=0.0, t_max=t_max, n_times=61, graph_seed=base_seed,
    )
    mb_nph5 = solve_open_manybody_case(
        "torus", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
        n_modes=2, n_ph_max=5, gamma_ph=gamma_ph, gamma_phi=gamma_phi, n_th=0.0, t_max=t_max, n_times=61, graph_seed=base_seed,
    )

    return {
        "design": {
            "n_graph_seeds": int(n_graph_seeds),
            "n_disorder_per_graph": int(n_disorder_per_graph),
            "n_sites_sample": len(site_indices),
            "n_bootstrap": int(n_bootstrap),
            "eq_margin_rel": float(eq_margin_rel),
            "margin_justification": (
                "Equivalence margin of +-5% relative to the torus mean aligns with the predefined G03-G05 "
                "null falsification threshold (<5%) and exceeds single-realization numerical discretization "
                "uncertainty (<0.2%) while remaining smaller than typical 1-sigma disorder spread (~5-10%)."
            ),
            "size_sweep": size_sweep,
        },
        "clean_torus_vs_random_4reg": clean_comparisons,
        "disordered_torus_vs_random_4reg": disordered_comparisons,
        "manybody_torus_vs_random_4reg": mb_comparisons,
        "square_site_roles": square_role_runs,
        "finite_size_scaling": size_comparison,
        "variance_decomposition_tau_e": {
            "sd_disorder_within_graph": float(np.sqrt(within_graph_var)),
            "sd_graph_random_effects": float(np.sqrt(var_graph_re)),
            "sd_graph_clean": float(np.sqrt(var_graph_clean)),
            "sd_site_random_4reg": float(np.sqrt(var_site_rand)),
            "sd_site_square_roles": float(np.sqrt(var_square_roles)),
            "finite_size_span_torus": finite_size_span,
            "manybody_truncation_diff_bell_c_nph4_to_5": float(abs(mb_nph5["bell_c_mean"] - mb_nph4["bell_c_mean"])),
            "manybody_truncation_diff_quench_c_nph4_to_5": float(abs(mb_nph5["quench_c_max"] - mb_nph4["quench_c_max"])),
        },
    }
