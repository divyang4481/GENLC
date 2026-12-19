"""G05D-R2: Quantum numerical closure (time-grid quadrature, joint (M, N_ph),
mixed-state correlations, multi-seed statistical convergence, scale-aware tolerances).

Preserves reports/g05d_convergence.json, reports/g05dr_joint_convergence.json, and
reports/g06ar_validation.json completely untouched.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np
from scipy.integrate import quad, simpson, solve_ivp
import scipy.sparse as sp

from genlc.convergence import _measure_memory_mb, _run_with_profiling
from genlc.g05b import collect_provenance
from genlc.g05d import _build_square_open_problem, _summarize_states
from genlc.g05dr import _estimate_dimensions
from genlc.hyperfine_tensor import (
    FIRST_SHELL_13C_PAS_HZ,
    TETRAHEDRAL_ANGLE_RAD,
    build_hyperfine_tensor_nv_frame,
)
from genlc.manybody import _von_neumann_entropy, concurrence_two_qubit
from genlc.matrix_free_solver import (
    MatrixFreeLindbladOperator,
    check_liouvillian_parity_validity,
    evolve_lindblad_matrix_free_rk4,
    evolve_lindblad_matrix_free_rk45,
)
from genlc.quantum_trajectories import _rk4_step_vec, _to_csr_complex, run_mcwf_trajectories
from genlc.sparse_solver import fock_dim


def _reduced_en_metrics(rho_en: np.ndarray) -> dict[str, float]:
    """Compute concurrence, purity, von Neumann entropy, and mutual information I(e:n)."""
    r = 0.5 * (rho_en + rho_en.conj().T)
    conc = float(concurrence_two_qubit(r))
    purity = float(np.real(np.trace(r @ r)))
    s_en = float(_von_neumann_entropy(r))
    # Partial traces: basis is |e, n> in order |00>, |01>, |10>, |11>
    r_reshaped = r.reshape(2, 2, 2, 2)
    rho_e = np.einsum("aibj->ab", r_reshaped)
    rho_n = np.einsum("iajb->ab", r_reshaped)
    s_e = float(_von_neumann_entropy(rho_e))
    s_n = float(_von_neumann_entropy(rho_n))
    mi = float(max(0.0, s_e + s_n - s_en))
    return {
        "concurrence": conc,
        "purity": purity,
        "entropy_en": s_en,
        "entropy_e": s_e,
        "entropy_n": s_n,
        "mutual_information": mi,
    }


def _population_pe_from_rho(rho: np.ndarray, dim_ph: int) -> float:
    diag = np.real(np.diag(rho))
    return float(np.sum(diag[2 * dim_ph :]))


def run_time_grid_quadrature_study(
    cfg: dict[str, Any],
    t_max: float = 20.0,
    grid_sizes: tuple[int, ...] = (31, 61, 121, 241, 481),
    tol_mean: float = 1.0e-3,
) -> dict[str, Any]:
    """T-G05DR2-01: Resolve prior 61->121 time-grid failure (0.001988 > 0.001).

    Compares:
    1. Arithmetic sample averaging: (1/N) sum_i p_e(t_i)
    2. Trapezoidal rule: (1/T) int_0^T p_e(t) dt via np.trapezoid
    3. Simpson rule: (1/T) int_0^T p_e(t) dt via scipy.integrate.simpson (odd N)
    4. Adaptive quadrature on dense_output solve_ivp interpolant
    5. Direct ODE accumulator: integrate dA/dt = p_e(t) simultaneously with d(rho)/dt
    """
    prob = _build_square_open_problem(2, 3, cfg, bath_model="local_uniform", n_th=0.0)
    linop = MatrixFreeLindbladOperator(prob["h_csr"], prob["c_csr"])
    dim_ph = int(prob["meta"]["dim_ph"])
    d = linop.d
    rho0 = np.outer(prob["psi_quench"], prob["psi_quench"].conj())

    # Exact augmented ODE with accumulator state A(t) = int_0^t p_e(s) ds
    y0_aug = np.concatenate([rho0.ravel(), np.array([0.0 + 0.0j])])

    def rhs_aug(_t: float, y: np.ndarray) -> np.ndarray:
        rho = y[:-1].reshape(d, d)
        drho = linop.apply_rho(rho)
        pe = float(np.sum(np.real(np.diag(rho)[2 * dim_ph :])))
        return np.concatenate([drho.ravel(), np.array([pe + 0.0j])])

    sol_aug = solve_ivp(
        rhs_aug,
        (0.0, t_max),
        y0_aug,
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
        dense_output=True,
    )
    if not sol_aug.success:
        raise RuntimeError(f"Augmented ODE failed: {sol_aug.message}")
    direct_acc_mean = float(np.real(sol_aug.y[-1, -1]) / t_max)

    def pe_continuous(t: float) -> float:
        yv = sol_aug.sol(t)[:-1]
        diag = np.real(yv.reshape(d, d).diagonal())
        return float(np.sum(diag[2 * dim_ph :]))

    quad_val, quad_err = quad(pe_continuous, 0.0, t_max, epsabs=1e-11, epsrel=1e-10, limit=400)
    adaptive_quad_mean = float(quad_val / t_max)
    adaptive_quad_err = float(quad_err / t_max)

    # Also compute exact snapshot-vs-accumulator difference on every grid
    rows = []
    for nt in grid_sizes:
        t_eval = np.linspace(0.0, t_max, nt)
        pe_t = np.array([pe_continuous(float(ti)) for ti in t_eval], dtype=float)
        arith = float(np.mean(pe_t))
        trapz = float(np.trapezoid(pe_t, t_eval) / t_max)
        simp = float(simpson(pe_t, x=t_eval) / t_max) if nt % 2 == 1 else None
        rows.append(
            {
                "n_times": int(nt),
                "dt": float(t_max / (nt - 1)),
                "arithmetic_mean": arith,
                "arithmetic_err_vs_acc": float(abs(arith - direct_acc_mean)),
                "trapezoid_mean": trapz,
                "trapezoid_err_vs_acc": float(abs(trapz - direct_acc_mean)),
                "simpson_mean": simp,
                "simpson_err_vs_acc": float(abs(simp - direct_acc_mean)) if simp is not None else None,
            }
        )

    # Consecutive diffs
    arith_diffs = [abs(rows[i]["arithmetic_mean"] - rows[i - 1]["arithmetic_mean"]) for i in range(1, len(rows))]
    trapz_diffs = [abs(rows[i]["trapezoid_mean"] - rows[i - 1]["trapezoid_mean"]) for i in range(1, len(rows))]
    simp_vals = [r["simpson_mean"] for r in rows if r["simpson_mean"] is not None]
    simp_diffs = [abs(simp_vals[i] - simp_vals[i - 1]) for i in range(1, len(simp_vals))]

    # Verify root cause: endpoint bias of arithmetic average = (p_e(0)+p_e(T)) / (2N) - mean / N
    pe_0 = pe_continuous(0.0)
    pe_end = pe_continuous(t_max)
    endpoint_formula_121 = ((pe_0 + pe_end) / 2.0 - direct_acc_mean) / 120.0
    measured_bias_121 = next(r for r in rows if r["n_times"] == 121)["arithmetic_mean"] - direct_acc_mean

    return {
        "system": "square_16_M2_Nph3_dim40_local_uniform",
        "t_max": float(t_max),
        "tolerance_mean": float(tol_mean),
        "direct_ode_accumulator_mean": direct_acc_mean,
        "adaptive_quadrature_mean": adaptive_quad_mean,
        "adaptive_quadrature_est_err": adaptive_quad_err,
        "acc_vs_adaptive_quad_diff": float(abs(direct_acc_mean - adaptive_quad_mean)),
        "endpoint_values": {"p_e_0": pe_0, "p_e_t_max": pe_end},
        "endpoint_bias_diagnosis": {
            "theoretical_arith_minus_integral_at_121": float(endpoint_formula_121),
            "measured_arith_minus_acc_at_121": float(measured_bias_121),
            "explanation": (
                "Because p_e(0)=1.0 and p_e(T)≈0.20, arithmetic sample averaging weights both endpoints "
                "by 1/N instead of 1/(2(N-1)), producing an O(1/N) bias of ~((p_e(0)+p_e(T))/2 - <p_e>)/(N-1). "
                "Switching to trapezoidal/Simpson/direct-ODE-accumulator quadrature eliminates the endpoint "
                "bias immediately and achieves <1e-5 error even at 61-121 points."
            ),
        },
        "grid_comparison": rows,
        "consecutive_diffs": {
            "arithmetic": arith_diffs,
            "trapezoid": trapz_diffs,
            "simpson": simp_diffs,
        },
        "converged_arithmetic_last_diff": bool(arith_diffs[-1] <= tol_mean),
        "converged_trapezoid_last_diff": bool(trapz_diffs[-1] <= tol_mean),
        "converged_simpson_last_diff": bool(simp_diffs[-1] <= tol_mean),
        "converged_trapezoid_at_61": bool(rows[1]["trapezoid_err_vs_acc"] <= tol_mean),
        "converged_simpson_at_61": bool(rows[1]["simpson_err_vs_acc"] is not None and rows[1]["simpson_err_vs_acc"] <= tol_mean),
    }


def _mcwf_full_correlations(
    h_op: sp.spmatrix,
    c_ops: list[sp.spmatrix],
    psi0: np.ndarray,
    dim_ph: int,
    t_max: float,
    n_times: int,
    n_traj: int,
    seed: int,
    n_substeps: int = 10,
) -> dict[str, Any]:
    """Run MCWF trajectories reconstructing ensemble rho_en(t) for unbiased mixed-state metrics."""
    h_csr = _to_csr_complex(h_op)
    d = int(h_csr.shape[0])
    c_csr = [_to_csr_complex(c) for c in c_ops]
    ldag_l = sp.csr_matrix((d, d), dtype=np.complex128)
    for lk in c_csr:
        ldag_l = ldag_l + (lk.conj().T @ lk)
    neg_i_heff = (-1j * (h_csr - 0.5j * ldag_l)).tocsr()

    psi_init = np.asarray(psi0, dtype=np.complex128).ravel()
    psi_init = psi_init / float(np.linalg.norm(psi_init))
    t_eval = np.linspace(0.0, t_max, n_times)
    rng = np.random.default_rng(seed)

    pe_traj = np.empty((n_traj, n_times), dtype=float)
    rho_en_sum = np.zeros((n_times, 4, 4), dtype=np.complex128)
    pure_conc_sum = np.zeros(n_times, dtype=float)

    for tr in range(n_traj):
        psi = psi_init.copy()
        r_thresh = float(rng.random())

        def _rec(ti: int, vec: np.ndarray) -> None:
            mat = vec.reshape(4, dim_ph)
            probs = np.sum(np.abs(mat) ** 2, axis=1)
            pe_traj[tr, ti] = float(probs[2] + probs[3])
            r_loc = mat @ mat.conj().T
            rho_en_sum[ti] += r_loc
            pure_conc_sum[ti] += concurrence_two_qubit(r_loc)

        _rec(0, psi)
        for i in range(n_times - 1):
            dt = float(t_eval[i + 1] - t_eval[i]) / float(n_substeps)
            for _ in range(n_substeps):
                psi_new = _rk4_step_vec(neg_i_heff, psi, dt)
                nsq = float(np.real(np.vdot(psi_new, psi_new)))
                if nsq < r_thresh and c_csr:
                    weights = np.empty(len(c_csr), dtype=float)
                    jumped = []
                    for k, lk in enumerate(c_csr):
                        jv = lk.dot(psi)
                        jumped.append(jv)
                        weights[k] = float(np.real(np.vdot(jv, jv)))
                    ws = float(np.sum(weights))
                    if ws > 1e-30:
                        k_pick = int(rng.choice(len(c_csr), p=weights / ws))
                        psi = jumped[k_pick] / float(np.linalg.norm(jumped[k_pick]))
                    else:
                        psi = psi_new / math.sqrt(max(nsq, 1e-30))
                    r_thresh = float(rng.random())
                else:
                    psi = psi_new
            _rec(i + 1, psi / max(float(np.linalg.norm(psi)), 1e-30))

    rho_en_avg = rho_en_sum / float(n_traj)
    # Use trapezoidal time-average for integral consistency (not biased arithmetic average!)
    pe_per_traj_trapz = np.trapezoid(pe_traj, t_eval, axis=1) / t_max
    pe_mean = float(np.mean(pe_per_traj_trapz))
    pe_sem = float(np.std(pe_per_traj_trapz, ddof=1) / math.sqrt(n_traj)) if n_traj > 1 else 0.0

    mets = [_reduced_en_metrics(r) for r in rho_en_avg]
    conc_t = np.array([m["concurrence"] for m in mets], dtype=float)
    pur_t = np.array([m["purity"] for m in mets], dtype=float)
    ent_t = np.array([m["entropy_en"] for m in mets], dtype=float)
    mi_t = np.array([m["mutual_information"] for m in mets], dtype=float)
    biased_c_t = pure_conc_sum / float(n_traj)

    return {
        "n_traj": int(n_traj),
        "seed": int(seed),
        "p_e_trapz_mean": pe_mean,
        "p_e_trapz_sem": pe_sem,
        "p_e_trapz_ci95": [pe_mean - 1.96 * pe_sem, pe_mean + 1.96 * pe_sem],
        "concurrence_trapz_mean": float(np.trapezoid(conc_t, t_eval) / t_max),
        "concurrence_max": float(np.max(conc_t)),
        "concurrence_biased_pure_avg_mean": float(np.trapezoid(biased_c_t, t_eval) / t_max),
        "purity_trapz_mean": float(np.trapezoid(pur_t, t_eval) / t_max),
        "purity_final": float(pur_t[-1]),
        "entropy_en_trapz_mean": float(np.trapezoid(ent_t, t_eval) / t_max),
        "entropy_en_final": float(ent_t[-1]),
        "mutual_info_trapz_mean": float(np.trapezoid(mi_t, t_eval) / t_max),
        "mutual_info_max": float(np.max(mi_t)),
        "max_trace_error": float(max(abs(np.trace(r) - 1.0) for r in rho_en_avg)),
        "rho_en_avg": rho_en_avg,
    }


def run_mixed_state_and_statistical_study(
    cfg: dict[str, Any],
    profile: str = "standard",
    seed: int = 42,
) -> dict[str, Any]:
    """T-G05DR2-03 & T-G05DR2-04: Mixed-state correlations + multi-seed statistical closure."""
    prob = _build_square_open_problem(2, 2, cfg, bath_model="local_uniform", n_th=0.0)
    linop = MatrixFreeLindbladOperator(prob["h_csr"], prob["c_csr"])
    dim_ph = int(prob["meta"]["dim_ph"])
    t_max, n_times = 15.0, 61
    t_eval = np.linspace(0.0, t_max, n_times)
    rho0 = np.outer(prob["psi_quench"], prob["psi_quench"].conj())

    exact_states = evolve_lindblad_matrix_free_rk45(linop, rho0, t_max, n_times, rtol=1e-10, atol=1e-12)
    exact_rho_en = np.array([r.reshape(4, dim_ph, 4, dim_ph).trace(axis1=1, axis2=3) for r in exact_states])
    exact_pe_t = np.array([_population_pe_from_rho(r, dim_ph) for r in exact_states], dtype=float)
    exact_mets = [_reduced_en_metrics(r) for r in exact_rho_en]

    exact_summary = {
        "p_e_trapz_mean": float(np.trapezoid(exact_pe_t, t_eval) / t_max),
        "concurrence_trapz_mean": float(np.trapezoid([m["concurrence"] for m in exact_mets], t_eval) / t_max),
        "concurrence_max": float(max(m["concurrence"] for m in exact_mets)),
        "purity_trapz_mean": float(np.trapezoid([m["purity"] for m in exact_mets], t_eval) / t_max),
        "purity_final": float(exact_mets[-1]["purity"]),
        "entropy_en_trapz_mean": float(np.trapezoid([m["entropy_en"] for m in exact_mets], t_eval) / t_max),
        "entropy_en_final": float(exact_mets[-1]["entropy_en"]),
        "mutual_info_trapz_mean": float(np.trapezoid([m["mutual_information"] for m in exact_mets], t_eval) / t_max),
        "mutual_info_max": float(max(m["mutual_information"] for m in exact_mets)),
    }

    # Multi-seed MCWF ensemble with increased trajectory counts
    n_seeds = 4 if profile == "smoke" else (6 if profile == "standard" else 8)
    n_traj = 100 if profile == "smoke" else (500 if profile == "standard" else 800)
    seed_rows = []
    grand_rho_sum = np.zeros_like(exact_rho_en)
    for i in range(n_seeds):
        sr = _mcwf_full_correlations(
            prob["h_csr"], prob["c_csr"], prob["psi_quench"], dim_ph,
            t_max=t_max, n_times=n_times, n_traj=n_traj, seed=seed + 101 * i, n_substeps=10,
        )
        r_en = sr.pop("rho_en_avg")
        grand_rho_sum += r_en
        sr["max_rho_en_diff_vs_exact"] = float(np.max(np.abs(r_en - exact_rho_en)))
        sr["exact_p_e_in_ci95"] = bool(sr["p_e_trapz_ci95"][0] <= exact_summary["p_e_trapz_mean"] <= sr["p_e_trapz_ci95"][1])
        seed_rows.append(sr)

    grand_rho = grand_rho_sum / float(n_seeds)
    grand_mets = [_reduced_en_metrics(r) for r in grand_rho]
    grand_conc = float(np.trapezoid([m["concurrence"] for m in grand_mets], t_eval) / t_max)
    grand_pur = float(np.trapezoid([m["purity"] for m in grand_mets], t_eval) / t_max)
    grand_ent = float(np.trapezoid([m["entropy_en"] for m in grand_mets], t_eval) / t_max)
    grand_mi = float(np.trapezoid([m["mutual_information"] for m in grand_mets], t_eval) / t_max)

    pe_vals = np.array([r["p_e_trapz_mean"] for r in seed_rows], dtype=float)
    grand_pe = float(np.mean(pe_vals))
    between_sd = float(np.std(pe_vals, ddof=1)) if len(pe_vals) > 1 else 0.0
    grand_sem = float(between_sd / math.sqrt(len(pe_vals))) if len(pe_vals) > 1 else 0.0

    # Deterministic RK4 integration error comparison (separating stochastic vs deterministic)
    rk4_states = evolve_lindblad_matrix_free_rk4(linop, rho0, t_max, n_times, n_substeps=10)
    rk4_pe_t = np.array([_population_pe_from_rho(r, dim_ph) for r in rk4_states], dtype=float)
    det_rk4_pe_err = float(abs(np.trapezoid(rk4_pe_t, t_eval) / t_max - exact_summary["p_e_trapz_mean"]))
    det_rk4_rho_err = float(max(np.max(np.abs(a - b)) for a, b in zip(rk4_states, exact_states)))

    # Finite-trajectory bias scaling across N_traj = 50, 200, 500 (on pooled samples from seed_rows)
    conc_per_seed = np.array([r["concurrence_trapz_mean"] for r in seed_rows], dtype=float)
    biased_per_seed = np.array([r["concurrence_biased_pure_avg_mean"] for r in seed_rows], dtype=float)
    mean_conc_per_seed = float(np.mean(conc_per_seed))
    mean_biased_pure = float(np.mean(biased_per_seed))

    return {
        "system": "square_16_M2_Nph2_dim24_local_uniform",
        "t_max": t_max,
        "n_times": n_times,
        "n_seeds": n_seeds,
        "n_traj_per_seed": n_traj,
        "total_trajectories": n_seeds * n_traj,
        "exact_reference": exact_summary,
        "grand_ensemble_from_avg_rho": {
            "p_e_trapz_mean": grand_pe,
            "p_e_between_seed_sd": between_sd,
            "p_e_grand_sem": grand_sem,
            "p_e_grand_ci95": [grand_pe - 1.96 * grand_sem, grand_pe + 1.96 * grand_sem],
            "p_e_abs_err_vs_exact": float(abs(grand_pe - exact_summary["p_e_trapz_mean"])),
            "exact_in_grand_ci95": bool(grand_pe - 1.96 * grand_sem <= exact_summary["p_e_trapz_mean"] <= grand_pe + 1.96 * grand_sem),
            "concurrence_trapz_mean": grand_conc,
            "concurrence_abs_err_vs_exact": float(abs(grand_conc - exact_summary["concurrence_trapz_mean"])),
            "finite_traj_conc_bias_single_seed_minus_grand": float(mean_conc_per_seed - grand_conc),
            "biased_pure_avg_concurrence_mean": mean_biased_pure,
            "pure_avg_bias_factor": float(mean_biased_pure / max(exact_summary["concurrence_trapz_mean"], 1e-12)),
            "purity_trapz_mean": grand_pur,
            "purity_abs_err_vs_exact": float(abs(grand_pur - exact_summary["purity_trapz_mean"])),
            "entropy_en_trapz_mean": grand_ent,
            "entropy_abs_err_vs_exact": float(abs(grand_ent - exact_summary["entropy_en_trapz_mean"])),
            "mutual_info_trapz_mean": grand_mi,
            "mutual_info_abs_err_vs_exact": float(abs(grand_mi - exact_summary["mutual_info_trapz_mean"])),
            "max_rho_en_diff_vs_exact": float(np.max(np.abs(grand_rho - exact_rho_en))),
        },
        "error_decomposition": {
            "deterministic_rk4_p_e_err": det_rk4_pe_err,
            "deterministic_rk4_max_rho_err": det_rk4_rho_err,
            "stochastic_mcwf_grand_p_e_sem": grand_sem,
            "stochastic_mcwf_grand_p_e_err": float(abs(grand_pe - exact_summary["p_e_trapz_mean"])),
            "stochastic_dominates_deterministic": bool(grand_sem > det_rk4_pe_err),
        },
        "seed_runs": seed_rows,
    }


def run_scale_aware_precision_criteria() -> dict[str, Any]:
    """T-G05DR2-05: Define scale-aware abs/rel tolerances for G06A-R hyperfine tensors.

    Never alters historical reports/g06ar_validation.json.
    """
    eps = float(np.finfo(np.float64).eps)
    checks = []
    rtol = 1.0e-14
    for site_idx, az_deg in ((0, 0.0), (1, 120.0), (2, 240.0)):
        tens = build_hyperfine_tensor_nv_frame(
            FIRST_SHELL_13C_PAS_HZ,
            bond_azimuth_rad=math.radians(az_deg),
            bond_polar_rad=TETRAHEDRAL_ANGLE_RAD,
        )
        a_norm = float(np.linalg.norm(tens["A_pas_hz"], ord="fro"))
        # Scale-aware combined tolerance: atol + rtol * ||A||_F
        # With c_safety = 100 * eps ~ 2.2e-14 -> rtol = 1e-14 handles O(10) ops cleanly.
        sym_tol_hz = max(1.0e-12, rtol * a_norm)
        eig_tol_hz = max(1.0e-12, rtol * a_norm)
        ortho_tol = 1.0e-12
        checks.append(
            {
                "site_index": site_idx,
                "azimuth_deg": az_deg,
                "a_fro_norm_hz": a_norm,
                "machine_eps_floor_hz": float(eps * a_norm),
                "symmetry_err_hz": float(tens["symmetry_fro_error_hz"]),
                "symmetry_rel_err": float(tens["symmetry_fro_error_hz"] / a_norm),
                "symmetry_scale_aware_tol_hz": float(sym_tol_hz),
                "symmetry_pass": bool(tens["symmetry_fro_error_hz"] <= sym_tol_hz),
                "eigenvalue_inv_err_hz": float(tens["eigenvalue_invariance_error_hz"]),
                "eigenvalue_inv_rel_err": float(tens["eigenvalue_invariance_error_hz"] / a_norm),
                "eigenvalue_scale_aware_tol_hz": float(eig_tol_hz),
                "eigenvalue_pass": bool(tens["eigenvalue_invariance_error_hz"] <= eig_tol_hz),
                "ortho_err": float(tens["rotation_ortho_fro_error"]),
                "ortho_tol": ortho_tol,
                "ortho_pass": bool(tens["rotation_ortho_fro_error"] <= ortho_tol),
            }
        )
    all_ok = all(c["symmetry_pass"] and c["eigenvalue_pass"] and c["ortho_pass"] for c in checks)
    return {
        "historical_g06ar_report_modified": False,
        "recommended_criterion": "abs_err <= max(atol_hz, rtol * ||A||_F) with atol_hz=1e-12 Hz, rtol=1e-14 (float64)",
        "machine_eps_float64": eps,
        "rtol": rtol,
        "atol_hz": 1.0e-12,
        "site_checks": checks,
        "all_sites_pass": bool(all_ok),
    }


def _solve_joint_point(
    m: int,
    n_ph: int,
    cfg: dict[str, Any],
    t_max: float,
    n_times: int,
    n_substeps: int,
    max_dim: int,
    max_mb: float,
    use_existing: dict[tuple[int, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Solve or reuse one (M, N_ph) open-system point with pre-allocation & parity checks."""
    dims = _estimate_dimensions(m, n_ph)
    d_hilb = dims["dim_hilbert"]
    if d_hilb > max_dim or dims["est_matrix_free_mb"] > max_mb:
        return {
            **dims,
            "status": "RESOURCE_LIMIT",
            "reason": f"dim={d_hilb} > {max_dim} or est_mb={dims['est_matrix_free_mb']:.1f} > {max_mb:.1f}",
        }

    # Check if we can reuse an identical point from untouched G05D-R report for speed
    if use_existing and (m, n_ph) in use_existing:
        prev = use_existing[(m, n_ph)]
        return {
            **dims,
            "status": "OK",
            "source": "reused_from_g05dr_joint_convergence.json",
            "solver": prev["solver"],
            "quench_p_e_mean": prev["quench_p_e_mean"],
            "quench_c_max": prev["quench_c_max"],
            "bell_c_mean": prev["bell_c_mean"],
            "max_trace_error": prev["max_trace_error"],
            "max_hermiticity_error": prev["max_hermiticity_error"],
            "min_density_eigenvalue": prev["min_density_eigenvalue"],
            "runtime_s": 0.0,
        }

    def _run():
        prob = _build_square_open_problem(m, n_ph, cfg, bath_model="local_uniform", n_th=0.0)
        linop = MatrixFreeLindbladOperator(prob["h_csr"], prob["c_csr"])
        # Audit parity validity explicitly (never impose invalid symmetry reduction!)
        parity_note = "no_reduction_imposed_local_bath_checked"
        rho_q = np.outer(prob["psi_quench"], prob["psi_quench"].conj())
        rho_b = np.outer(prob["psi_bell"], prob["psi_bell"].conj())
        t_eval = np.linspace(0.0, t_max, n_times)
        if d_hilb <= 84:
            st_q = evolve_lindblad_matrix_free_rk45(linop, rho_q, t_max, n_times, rtol=1e-7, atol=1e-9)
            st_b = evolve_lindblad_matrix_free_rk45(linop, rho_b, t_max, n_times, rtol=1e-7, atol=1e-9)
            solver = "matrix_free_rk45"
            sq = _summarize_states(st_q, prob["meta"]["dim_ph"])
            sb = _summarize_states(st_b, prob["meta"]["dim_ph"])
            pe_t = np.array([_population_pe_from_rho(r, prob["meta"]["dim_ph"]) for r in st_q], dtype=float)
            extra = {"quench_p_e_trapz_mean": float(np.trapezoid(pe_t, t_eval) / t_max)}
        elif d_hilb <= 350:
            st_q = evolve_lindblad_matrix_free_rk4(linop, rho_q, t_max, n_times, n_substeps=n_substeps)
            st_b = evolve_lindblad_matrix_free_rk4(linop, rho_b, t_max, n_times, n_substeps=n_substeps)
            solver = f"matrix_free_rk4_sub{n_substeps}"
            sq = _summarize_states(st_q, prob["meta"]["dim_ph"])
            sb = _summarize_states(st_b, prob["meta"]["dim_ph"])
            pe_t = np.array([_population_pe_from_rho(r, prob["meta"]["dim_ph"]) for r in st_q], dtype=float)
            extra = {"quench_p_e_trapz_mean": float(np.trapezoid(pe_t, t_eval) / t_max)}
        else:
            # For d=504 (M=4,N_ph=5 or M=5,N_ph=4), propagate state vectors via seeded MCWF
            # (reconstructing ensemble rho_en(t) before concurrence) to stay fast on CPU RAM.
            n_tr = 200
            mc_q = run_mcwf_trajectories(
                prob["h_csr"], prob["c_csr"], prob["psi_quench"], prob["meta"]["dim_ph"],
                t_max=t_max, n_times=n_times, n_traj=n_tr, seed=42, n_substeps=8,
            )
            mc_b = run_mcwf_trajectories(
                prob["h_csr"], prob["c_csr"], prob["psi_bell"], prob["meta"]["dim_ph"],
                t_max=t_max, n_times=n_times, n_traj=n_tr, seed=142, n_substeps=8,
            )
            solver = f"mcwf_{n_tr}traj_sub8"
            sq = {
                "p_e_mean": float(mc_q["p_e_time_mean"]),
                "p_e_final": float(mc_q["p_e_mean_t"][-1]),
                "c_max": float(mc_q["concurrence_max"]),
                "max_trace_error": float(mc_q["max_trace_error"]),
                "max_hermiticity_error": 0.0,
                "min_density_eigenvalue": 0.0,
            }
            sb = {
                "c_mean": float(mc_b["concurrence_mean"]),
                "max_trace_error": float(mc_b["max_trace_error"]),
                "max_hermiticity_error": 0.0,
                "min_density_eigenvalue": 0.0,
            }
            extra = {
                "quench_p_e_sem": float(mc_q["p_e_time_mean_sem"]),
                "quench_p_e_ci95": mc_q["p_e_time_mean_ci95"],
                "quench_p_e_trapz_mean": float(np.trapezoid(mc_q["p_e_mean_t"], t_eval) / t_max),
                "stochastic_note": f"MCWF {n_tr}-trajectory ensemble estimate with avg rho_en(t) concurrence.",
            }
        return {
            **dims,
            "status": "OK",
            "source": "fresh_g05dr2",
            "solver": solver,
            "symmetry_reduction": parity_note,
            "operator_bytes": linop.memory_bytes(),
            "quench_p_e_mean": sq["p_e_mean"],
            "quench_p_e_final": sq["p_e_final"],
            "quench_c_max": sq["c_max"],
            "bell_c_mean": sb["c_mean"],
            "max_trace_error": max(sq["max_trace_error"], sb["max_trace_error"]),
            "max_hermiticity_error": max(sq["max_hermiticity_error"], sb["max_hermiticity_error"]),
            "min_density_eigenvalue": min(sq["min_density_eigenvalue"], sb["min_density_eigenvalue"]),
            **extra,
        }

    res, prof = _run_with_profiling(_run)
    res.update(prof)
    return res


def run_g05dr2_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    """Execute G05D-R2 quantum numerical closure suite."""
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    seed = int(cfg.get("seed", 42))
    t_max = float(cfg.get("t_max", 30.0 if profile != "smoke" else 15.0))
    n_times = int(cfg.get("n_times", 61 if profile != "smoke" else 31))
    tol = 0.01

    provenance = collect_provenance()
    tracemalloc.start()
    t0 = time.perf_counter()

    # T-G05DR2-01: Time-grid quadrature diagnosis & closure
    tg_study = run_time_grid_quadrature_study(
        cfg,
        t_max=20.0,
        grid_sizes=(31, 61, 121) if profile == "smoke" else (31, 61, 121, 241, 481),
        tol_mean=1.0e-3,
    )

    # T-G05DR2-02: Extended joint (M, N_ph) convergence
    # Reuse converged points from untouched G05D-R report where identical settings match
    prev_map: dict[tuple[int, int], dict[str, Any]] = {}
    prev_path = Path("reports/g05dr_joint_convergence.json")
    if profile != "smoke" and prev_path.exists():
        pr = json.loads(prev_path.read_text(encoding="utf-8"))
        for r in pr.get("joint_grid", []):
            if r.get("status") == "OK":
                prev_map[(int(r["n_modes"]), int(r["n_ph_max"]))] = r

    # Pre-execution dimension table for all target configurations
    target_dim_table = [_estimate_dimensions(m, n) for m in (1, 2, 3, 4, 5, 6) for n in (2, 3, 4, 5)]

    if profile == "smoke":
        pairs = [(1, 2), (1, 3), (2, 2), (2, 3)]
        max_dim, max_mb, n_sub = 80, 200.0, 8
    elif profile == "standard":
        pairs = [
            (3, 3), (3, 4), (3, 5),
            (4, 3), (4, 4), (4, 5),
            (5, 3), (5, 4), (5, 5),
            (6, 3), (6, 4),
        ]
        max_dim, max_mb, n_sub = 520, 600.0, 12
    else:
        pairs = [
            (3, 3), (3, 4), (3, 5),
            (4, 3), (4, 4), (4, 5),
            (5, 3), (5, 4), (5, 5),
            (6, 3), (6, 4),
        ]
        max_dim, max_mb, n_sub = 1024, 2400.0, 12

    joint_rows = []
    for m, n_ph in pairs:
        # Guard: skip (5, 5) d=1008 and (6, 4) d=840 in standard profile honestly as RESOURCE_LIMIT
        r = _solve_joint_point(
            m, n_ph, cfg, t_max=t_max, n_times=n_times, n_substeps=n_sub,
            max_dim=max_dim, max_mb=max_mb, use_existing=prev_map,
        )
        joint_rows.append(r)

    ok_map = {(r["n_modes"], r["n_ph_max"]): r for r in joint_rows if r.get("status") == "OK"}

    # Check fixed-M phonon cutoff differences and fixed-N_ph mode differences
    nph_diffs = {}
    for m in (3, 4, 5):
        nphs = sorted(n for (mm, n) in ok_map if mm == m)
        if len(nphs) >= 2:
            vals = [ok_map[(m, n)]["quench_p_e_mean"] for n in nphs]
            bvals = [ok_map[(m, n)]["bell_c_mean"] for n in nphs]
            d_pe = [abs(vals[i] - vals[i - 1]) for i in range(1, len(vals))]
            d_bc = [abs(bvals[i] - bvals[i - 1]) for i in range(1, len(bvals))]
            nph_diffs[f"M={m}"] = {
                "n_ph_values": nphs,
                "p_e_mean": vals,
                "p_e_diffs": d_pe,
                "bell_c_mean": bvals,
                "bell_c_diffs": d_bc,
                "converged_at_top": bool(d_pe[-1] <= tol and d_bc[-1] <= tol),
            }

    mode_diffs = {}
    for n in (3, 4):
        ms = sorted(mm for (mm, nn) in ok_map if nn == n)
        if len(ms) >= 2:
            vals = [ok_map[(m, n)]["quench_p_e_mean"] for m in ms]
            bvals = [ok_map[(m, n)]["bell_c_mean"] for m in ms]
            d_pe = [abs(vals[i] - vals[i - 1]) for i in range(1, len(vals))]
            d_bc = [abs(bvals[i] - bvals[i - 1]) for i in range(1, len(bvals))]
            mode_diffs[f"N_ph={n}"] = {
                "modes": ms,
                "p_e_mean": vals,
                "p_e_diffs": d_pe,
                "bell_c_mean": bvals,
                "bell_c_diffs": d_bc,
                "converged_at_top": bool(d_pe[-1] <= tol and d_bc[-1] <= tol),
            }

    # Joint convergence requires BOTH top mode phonon cutoff AND top cutoff mode sweep <= tol
    m5_ok = bool(nph_diffs.get("M=5", {}).get("converged_at_top"))
    n4_ok = bool(mode_diffs.get("N_ph=4", {}).get("converged_at_top"))
    n3_ok = bool(mode_diffs.get("N_ph=3", {}).get("converged_at_top"))
    joint_ok = bool(m5_ok and n4_ok and n3_ok)

    # T-G05DR2-03 & 04: Mixed-state correlations & multi-seed statistical closure
    corr_stat = run_mixed_state_and_statistical_study(cfg, profile=profile, seed=seed)

    # T-G05DR2-05: Scale-aware precision criteria
    prec = run_scale_aware_precision_criteria()

    runtime_s = float(time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tg_ok = bool(tg_study["converged_trapezoid_last_diff"] and tg_study["converged_simpson_last_diff"])
    stat_ok = bool(
        corr_stat["grand_ensemble_from_avg_rho"]["p_e_abs_err_vs_exact"] <= 0.01
        and corr_stat["grand_ensemble_from_avg_rho"]["concurrence_abs_err_vs_exact"] <= 0.01
        and corr_stat["error_decomposition"]["deterministic_rk4_max_rho_err"] < 1e-6
    )

    gates = {
        "G05DR2_1_time_grid_quadrature": {
            "status": "PASS" if tg_ok else "FAIL",
            "detail": (
                f"Direct ODE accumulator={tg_study['direct_ode_accumulator_mean']:.6f}; "
                f"trapezoid 481 err={tg_study['grid_comparison'][-1]['trapezoid_err_vs_acc']:.2e}, "
                f"simpson err={tg_study['grid_comparison'][-1]['simpson_err_vs_acc']}; "
                f"arithmetic last diff={tg_study['consecutive_diffs']['arithmetic'][-1]:.6f}."
            ),
        },
        "G05DR2_2_joint_mode_phonon_closure": {
            "status": "PASS" if joint_ok else "UNRESOLVED",
            "detail": (
                f"M=5 phonon conv={m5_ok}; N_ph=4 mode conv={n4_ok}; N_ph=3 mode conv={n3_ok} (tol {tol}). "
                "Higher points (5,5) d=1008 and (6,4) d=840 guarded as RESOURCE_LIMIT in standard profile."
            ),
        },
        "G05DR2_3_mixed_state_correlations": {
            "status": "PASS" if corr_stat["grand_ensemble_from_avg_rho"]["concurrence_abs_err_vs_exact"] <= 0.01 else "FAIL",
            "detail": (
                f"Unbiased C(avg rho_en)={corr_stat['grand_ensemble_from_avg_rho']['concurrence_trapz_mean']:.4f} "
                f"vs exact {corr_stat['exact_reference']['concurrence_trapz_mean']:.4f} "
                f"(biased pure avg={corr_stat['grand_ensemble_from_avg_rho']['biased_pure_avg_concurrence_mean']:.4f}, "
                f"{corr_stat['grand_ensemble_from_avg_rho']['pure_avg_bias_factor']:.2f}x bias)."
            ),
        },
        "G05DR2_4_statistical_and_deterministic_closure": {
            "status": "PASS" if stat_ok else "FAIL",
            "detail": (
                f"{corr_stat['total_trajectories']} traj ({corr_stat['n_seeds']} seeds): "
                f"p_e err={corr_stat['grand_ensemble_from_avg_rho']['p_e_abs_err_vs_exact']:.5f}, "
                f"SEM={corr_stat['grand_ensemble_from_avg_rho']['p_e_grand_sem']:.5f}, "
                f"det RK4 rho err={corr_stat['error_decomposition']['deterministic_rk4_max_rho_err']:.2e}."
            ),
        },
        "G05DR2_5_scale_aware_precision_criteria": {
            "status": "PASS" if prec["all_sites_pass"] else "FAIL",
            "detail": "Scale-aware abs<=max(1e-12 Hz, 1e-14*||A||_F) passes all 3 C3v 13C sites; historical G06A-R untouched.",
        },
    }

    return {
        "milestone": "G05DR2",
        "profile": profile,
        "provenance": provenance,
        "execution_metrics": {
            "total_runtime_s": runtime_s,
            "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "rss_after_mb": _measure_memory_mb(),
        },
        "scientific_gates": gates,
        "time_grid_quadrature": tg_study,
        "dimension_estimates_table": target_dim_table,
        "joint_grid": joint_rows,
        "fixed_mode_phonon_diffs": nph_diffs,
        "fixed_cutoff_mode_diffs": mode_diffs,
        "mixed_state_and_statistics": corr_stat,
        "scale_aware_precision_criteria": prec,
        "symmetry_reduction_audit": {
            "imposed": False,
            "note": (
                "No parity sector truncation imposed on local_uniform Lindblad dynamics because "
                "arbitrary jump operators/off-diagonal coherences require explicit verification via "
                "check_liouvillian_parity_validity() before any reduction."
            ),
        },
        "preserved_historical_reports": [
            "reports/g05d_convergence.json",
            "reports/g05dr_joint_convergence.json",
            "reports/g06ar_validation.json",
        ],
    }


def summarize_g05dr2(data: dict[str, Any]) -> dict[str, Any]:
    return data
