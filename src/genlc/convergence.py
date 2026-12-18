"""Configurable numerical convergence sweeps and residual diagnostics (G05B).

Investigates truncation, Krylov-mode, and time-grid convergence across:
- G04 closed many-body co-located and spatially separated spin-lattice models
- G05 open many-body Krylov-Fock Lindblad models (Bell preservation, thermal bath, doubly-excited quench)
- G05 full-N single-excitation open dynamics

Tracks Fock-space boundary occupation, independent short-time and long-time
convergence, runtime, and peak memory, and marks observables unresolved if
successive steps fail the convergence threshold.
"""
from __future__ import annotations

import time
import tracemalloc
from typing import Any

import numpy as np

try:
    import psutil
except ImportError:  # pragma: no cover - optional runtime dependency
    psutil = None

from genlc.coupling import _mode_profile, _solve_pinning_for_centroid, lattice_modes
from genlc.geometry import neighbor_at_distance, site_index
from genlc.manybody import (
    _orthonormal_krylov_basis,
    _phonon_operators,
    build_manybody_hamiltonian,
    state_entanglement_metrics,
)
from genlc.open_systems import (
    _check_density_invariants,
    _evolve_lindblad_expm,
    _two_qubit_metrics_from_density,
    matched_disordered_setup,
    solve_open_single_excitation,
)


def _measure_memory_mb() -> float:
    """Return current process RSS in MB if psutil is available, else 0.0."""
    if psutil is None:
        return 0.0
    return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)


def _run_with_profiling(fn):
    """Execute `fn()` and capture wall-clock runtime and peak traced Python allocation."""
    rss_before = _measure_memory_mb()
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    t0 = time.perf_counter()
    try:
        result = fn()
    finally:
        runtime_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not already_tracing:
            tracemalloc.stop()
    rss_after = _measure_memory_mb()
    return result, {
        "runtime_s": float(runtime_s),
        "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
        "rss_after_mb": float(max(rss_before, rss_after)),
    }


def _fock_dim(n_modes: int, n_ph_max: int) -> int:
    """Exact total-phonon-truncated Fock space dimension C(n_modes + n_ph_max, n_modes)."""
    from math import comb

    return comb(n_modes + n_ph_max, n_modes)


def run_closed_manybody_diagnostic(
    kind: str,
    side: int,
    omega_e: float,
    omega_n: float,
    g_en: float,
    kappa_ref: float,
    target_omega_p: float,
    target_g_e: float,
    target_g_n: float,
    n_modes: int,
    n_ph_max: int,
    rwa: bool = False,
    site_distance: int = 0,
    t_max: float = 30.0,
    short_t_max: float = 10.0,
    n_times: int = 121,
    seed: int = 42,
    include_series: bool = False,
) -> dict[str, Any]:
    """Run a single G04 closed many-body configuration with boundary occupation and profiling."""

    def _compute():
        base = lattice_modes(kind, side, omega_pin=1.0, kappa=kappa_ref, seed=seed)
        kappa = kappa_ref * (2.0 / base["mean_degree"])
        site_e = site_index(kind, side, role="interior")
        site_n = neighbor_at_distance(kind, side, start=site_e, dist=site_distance, seed=seed)
        omega_pin = _solve_pinning_for_centroid(
            kind, side, kappa=kappa, site=site_e, kernel="displacement", target_omega_p=target_omega_p, seed=seed
        )
        modes = lattice_modes(kind, side, omega_pin=omega_pin, kappa=kappa, seed=seed)
        prof_e = _mode_profile(modes, site=site_e, omega_pin=omega_pin, kernel="displacement")
        prof_n = _mode_profile(modes, site=site_n, omega_pin=omega_pin, kernel="displacement")
        g_ep = (target_g_e / float(np.linalg.norm(prof_e))) * prof_e
        g_np = (target_g_n / float(np.linalg.norm(prof_n))) * prof_n

        q_mat = _orthonormal_krylov_basis(modes["omega"], g_ep, g_np, n_modes=n_modes)
        omega_rc = q_mat.T @ np.diag(modes["omega"]) @ q_mat
        omega_rc = 0.5 * (omega_rc + omega_rc.T)
        h, meta = build_manybody_hamiltonian(
            omega_e, omega_n, g_en, omega_rc, q_mat.T @ g_ep, q_mat.T @ g_np, n_ph_max=n_ph_max, rwa=rwa
        )
        vals, vecs = np.linalg.eigh(h)
        dim_ph = meta["dim_ph"]
        n_tot_diag = np.diag(meta["n_tot_ph"])
        boundary_mask = (n_tot_diag == n_ph_max).astype(float)

        gs_psi = vecs[:, 0]
        gs_metrics = state_entanglement_metrics(gs_psi, dim_ph)
        gs_prob_ph = np.sum(np.abs(gs_psi.reshape(4, dim_ph)) ** 2, axis=0)
        n_ph_gs = float(np.dot(gs_prob_ph, n_tot_diag))
        gs_boundary_occ = float(np.dot(gs_prob_ph, boundary_mask))

        psi0 = np.zeros(meta["dim_total"], dtype=complex)
        psi0[3 * dim_ph] = 1.0
        coeffs = vecs.T @ psi0
        times = np.linspace(0.0, t_max, n_times)
        psi_t = vecs @ (coeffs[:, None] * np.exp(-1j * np.outer(vals, times)))

        c_series = np.empty(n_times, dtype=float)
        s_en_series = np.empty(n_times, dtype=float)
        p_e_series = np.empty(n_times, dtype=float)
        p_n_series = np.empty(n_times, dtype=float)
        n_ph_series = np.empty(n_times, dtype=float)
        bnd_series = np.empty(n_times, dtype=float)
        max_trace_err = gs_metrics["trace_error"]

        for ti in range(n_times):
            psi_ti = psi_t[:, ti]
            m_t = state_entanglement_metrics(psi_ti, dim_ph)
            c_series[ti] = m_t["concurrence"]
            s_en_series[ti] = m_t["s_en_bits"]
            max_trace_err = max(max_trace_err, m_t["trace_error"])

            prob_mat = np.abs(psi_ti.reshape(4, dim_ph)) ** 2
            spin_probs = np.sum(prob_mat, axis=1)
            ph_probs = np.sum(prob_mat, axis=0)
            # Spin basis order: 0=|00>, 1=|01>, 2=|10>, 3=|11>
            p_e_series[ti] = float(spin_probs[2] + spin_probs[3])
            p_n_series[ti] = float(spin_probs[1] + spin_probs[3])
            n_ph_series[ti] = float(np.dot(ph_probs, n_tot_diag))
            bnd_series[ti] = float(np.dot(ph_probs, boundary_mask))

        short_mask = times <= short_t_max + 1e-12
        out = {
            "geometry": kind,
            "side": int(side),
            "site_distance": int(site_distance),
            "n_modes": int(n_modes),
            "n_ph_max": int(n_ph_max),
            "n_times": int(n_times),
            "t_max": float(t_max),
            "short_t_max": float(short_t_max),
            "dim_ph": int(dim_ph),
            "dim_total": int(meta["dim_total"]),
            "e_gs": float(vals[0]),
            "c_gs": float(gs_metrics["concurrence"]),
            "s_en_gs": float(gs_metrics["s_en_bits"]),
            "n_ph_gs": n_ph_gs,
            "gs_fock_boundary_occ": gs_boundary_occ,
            "c_quench_max_short": float(np.max(c_series[short_mask])),
            "c_quench_mean_short": float(np.mean(c_series[short_mask])),
            "c_quench_max_long": float(np.max(c_series)),
            "c_quench_mean_long": float(np.mean(c_series)),
            "p_e_mean_long": float(np.mean(p_e_series)),
            "p_e_final": float(p_e_series[-1]),
            "p_n_final": float(p_n_series[-1]),
            "n_ph_quench_max": float(np.max(n_ph_series)),
            "quench_fock_boundary_occ_max": float(np.max(bnd_series)),
            "quench_fock_boundary_occ_final": float(bnd_series[-1]),
            "hermiticity_error": float(np.linalg.norm(h - h.T)),
            "residual": float(np.linalg.norm(h @ vecs - vecs * vals)),
            "max_trace_error": float(max_trace_err),
        }
        if include_series:
            out["series"] = {
                "times": times.tolist(),
                "concurrence": c_series.tolist(),
                "s_en_bits": s_en_series.tolist(),
                "p_e": p_e_series.tolist(),
                "p_n": p_n_series.tolist(),
                "n_ph": n_ph_series.tolist(),
                "fock_boundary_occ": bnd_series.tolist(),
            }
        return out

    result, prof = _run_with_profiling(_compute)
    result.update(prof)
    return result


def run_open_manybody_diagnostic(
    kind: str,
    side: int,
    omega_e: float,
    omega_n: float,
    g_en: float,
    kappa_ref: float,
    target_omega_p: float,
    target_g_e: float,
    target_g_n: float,
    n_modes: int,
    n_ph_max: int,
    gamma_ph: float = 0.05,
    gamma_phi: float = 0.02,
    gamma_1: float = 0.0,
    n_th: float = 0.0,
    site_distance: int = 0,
    t_max: float = 30.0,
    short_t_max: float = 10.0,
    n_times: int = 61,
    graph_seed: int = 42,
    include_series: bool = False,
) -> dict[str, Any]:
    """Run an open Krylov-Fock Lindblad configuration with boundary occupation and profiling."""

    def _compute():
        setup = matched_disordered_setup(
            kind=kind,
            side=side,
            kappa_ref=kappa_ref,
            target_omega_p=target_omega_p,
            target_g_e=target_g_e,
            target_g_n=target_g_n,
            site_distance=site_distance,
            disorder_width=0.0,
            graph_seed=graph_seed,
        )
        omega_modes = setup["modes"]["omega"]
        g_ep = setup["g_ep"]
        g_np = setup["g_np"]

        q_mat = _orthonormal_krylov_basis(omega_modes, g_ep, g_np, n_modes=n_modes)
        omega_rc = q_mat.T @ np.diag(omega_modes) @ q_mat
        omega_rc = 0.5 * (omega_rc + omega_rc.T)
        h, meta = build_manybody_hamiltonian(
            omega_e, omega_n, g_en, omega_rc, q_mat.T @ g_ep, q_mat.T @ g_np, n_ph_max=n_ph_max, rwa=False
        )
        dim_ph = meta["dim_ph"]
        dim_total = meta["dim_total"]
        n_tot_diag = np.diag(meta["n_tot_ph"])
        boundary_mask = (n_tot_diag == n_ph_max).astype(float)

        b_ops, _, _ = _phonon_operators(n_modes, n_ph_max)
        eye_spin = np.eye(4, dtype=float)
        eye_ph = np.eye(dim_ph, dtype=float)
        sz = np.array([[1.0, 0.0], [0.0, -1.0]])
        sm = np.array([[0.0, 1.0], [0.0, 0.0]])
        eye_2 = np.eye(2, dtype=float)
        sz_e, sz_n = np.kron(sz, eye_2), np.kron(eye_2, sz)
        sm_e, sm_n = np.kron(sm, eye_2), np.kron(eye_2, sm)

        c_mats: list[np.ndarray] = []
        if gamma_ph > 0.0:
            down_rate = np.sqrt(gamma_ph * (n_th + 1.0))
            for bm in b_ops:
                c_mats.append(down_rate * np.kron(eye_spin, bm))
            if n_th > 0.0:
                up_rate = np.sqrt(gamma_ph * n_th)
                for bm in b_ops:
                    c_mats.append(up_rate * np.kron(eye_spin, bm.T))
        if gamma_phi > 0.0:
            rt_deph = np.sqrt(0.5 * gamma_phi)
            c_mats.append(rt_deph * np.kron(sz_e, eye_ph))
            c_mats.append(rt_deph * np.kron(sz_n, eye_ph))
        if gamma_1 > 0.0:
            rt_g1 = np.sqrt(gamma_1)
            c_mats.append(rt_g1 * np.kron(sm_e, eye_ph))
            c_mats.append(rt_g1 * np.kron(sm_n, eye_ph))

        psi_bell = np.zeros(dim_total, dtype=complex)
        psi_bell[1 * dim_ph] = 1.0 / np.sqrt(2.0)
        psi_bell[2 * dim_ph] = 1.0 / np.sqrt(2.0)
        rho_bell0 = np.outer(psi_bell, psi_bell.conj())

        psi_11 = np.zeros(dim_total, dtype=complex)
        psi_11[3 * dim_ph] = 1.0
        rho_11_0 = np.outer(psi_11, psi_11.conj())

        times = np.linspace(0.0, t_max, n_times)
        short_mask = times <= short_t_max + 1e-12

        states_bell, states_11 = _evolve_lindblad_expm(h, c_mats, [rho_bell0, rho_11_0], t_max, n_times)

        bell_metrics = [_two_qubit_metrics_from_density(st, dim_ph) for st in states_bell]
        bell_c = np.array([m["concurrence"] for m in bell_metrics], dtype=float)
        inv_bell = _check_density_invariants(states_bell)

        q_metrics = [_two_qubit_metrics_from_density(st, dim_ph) for st in states_11]
        q_c = np.array([m["concurrence"] for m in q_metrics], dtype=float)
        q_pe = np.array([m["p_e"] for m in q_metrics], dtype=float)
        inv_11 = _check_density_invariants(states_11)

        def _ph_diagnostics(states: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            nph = np.empty(len(states), dtype=float)
            bnd = np.empty(len(states), dtype=float)
            for idx, rho in enumerate(states):
                rho_ph = np.trace(rho.reshape(4, dim_ph, 4, dim_ph), axis1=0, axis2=2)
                diag_ph = np.real(np.diag(rho_ph))
                nph[idx] = float(np.dot(diag_ph, n_tot_diag))
                bnd[idx] = float(np.dot(diag_ph, boundary_mask))
            return nph, bnd

        bell_nph, bell_bnd = _ph_diagnostics(states_bell)
        q_nph, q_bnd = _ph_diagnostics(states_11)

        gs_vals = np.linalg.eigvalsh(h)
        out = {
            "geometry": kind,
            "side": int(side),
            "site_distance": int(site_distance),
            "n_modes": int(n_modes),
            "n_ph_max": int(n_ph_max),
            "n_times": int(n_times),
            "t_max": float(t_max),
            "short_t_max": float(short_t_max),
            "dim_ph": int(dim_ph),
            "dim_total": int(dim_total),
            "gamma_ph": float(gamma_ph),
            "gamma_phi": float(gamma_phi),
            "n_th": float(n_th),
            "e_gs_ham": float(gs_vals[0]),
            "bell_c_mean_short": float(np.mean(bell_c[short_mask])),
            "bell_c_mean_long": float(np.mean(bell_c)),
            "bell_c_final": float(bell_c[-1]),
            "bell_n_ph_max": float(np.max(bell_nph)),
            "bell_fock_boundary_occ_max": float(np.max(bell_bnd)),
            "quench_c_max_short": float(np.max(q_c[short_mask])),
            "quench_c_mean_short": float(np.mean(q_c[short_mask])),
            "quench_c_max_long": float(np.max(q_c)),
            "quench_c_mean_long": float(np.mean(q_c)),
            "quench_p_e_mean_long": float(np.mean(q_pe)),
            "quench_p_e_final": float(q_pe[-1]),
            "quench_n_ph_max": float(np.max(q_nph)),
            "quench_fock_boundary_occ_max": float(np.max(q_bnd)),
            "quench_fock_boundary_occ_final": float(q_bnd[-1]),
            "max_trace_error": max(inv_bell["max_trace_error"], inv_11["max_trace_error"]),
            "max_hermiticity_error": max(inv_bell["max_hermiticity_error"], inv_11["max_hermiticity_error"]),
            "min_density_eigenvalue": min(inv_bell["min_density_eigenvalue"], inv_11["min_density_eigenvalue"]),
            "residual": max(
                inv_bell["max_trace_error"],
                inv_11["max_trace_error"],
                inv_bell["max_hermiticity_error"],
                inv_11["max_hermiticity_error"],
            ),
        }
        if include_series:
            out["series"] = {
                "times": times.tolist(),
                "bell_concurrence": bell_c.tolist(),
                "quench_concurrence": q_c.tolist(),
                "quench_p_e": q_pe.tolist(),
                "quench_n_ph": q_nph.tolist(),
                "quench_fock_boundary_occ": q_bnd.tolist(),
            }
        return out

    result, prof = _run_with_profiling(_compute)
    result.update(prof)
    return result


def assess_convergence_sequence(
    records: list[dict[str, Any]],
    sweep_param: str,
    tolerances: dict[str, float],
    require_two_consecutive: bool = True,
) -> dict[str, Any]:
    """Assess convergence across successive cutoff/mode/grid levels.

    Requires the final step (and the preceding step when >=3 points exist and
    `require_two_consecutive=True`) to fall within `tolerances[key]`. Otherwise
    marks that observable as `"unresolved"`.
    """
    ordered = sorted(records, key=lambda r: float(r[sweep_param]))
    param_values = [r[sweep_param] for r in ordered]
    summary: dict[str, Any] = {
        "sweep_param": sweep_param,
        "levels": param_values,
        "n_levels": len(ordered),
        "observables": {},
    }
    all_converged = True
    for obs_key, tol in tolerances.items():
        vals = [float(r[obs_key]) for r in ordered]
        diffs = [abs(vals[i] - vals[i - 1]) for i in range(1, len(vals))]
        if not diffs:
            converged = False
            reason = "insufficient_levels"
        elif require_two_consecutive and len(diffs) >= 2:
            converged = bool(diffs[-1] <= tol and diffs[-2] <= tol)
            reason = "converged_consecutive" if converged else "exceeds_tolerance_in_last_two_steps"
        else:
            converged = bool(diffs[-1] <= tol)
            reason = "converged_final_step" if converged else "exceeds_tolerance_in_final_step"

        if not converged:
            all_converged = False
        summary["observables"][obs_key] = {
            "values": vals,
            "successive_abs_diffs": diffs,
            "last_diff": diffs[-1] if diffs else None,
            "prev_diff": diffs[-2] if len(diffs) >= 2 else None,
            "tolerance": float(tol),
            "status": "pass" if converged else "unresolved",
            "reason": reason,
        }
    summary["overall_status"] = "pass" if all_converged else "unresolved"
    return summary


def run_convergence_suite(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute configurable G04 and G05 convergence sweeps (cutoffs, modes, time grids)."""
    side = int(cfg.get("grid_side", 4))
    seed = int(cfg.get("seed", 42))
    omega_e = float(cfg.get("omega_e", 1.15))
    omega_n = float(cfg.get("omega_n", 1.00))
    g_en = float(cfg.get("g_en", 0.25))
    kappa_0 = float(cfg.get("kappa_0", 0.08))
    kappa_ref = float(cfg.get("kappa_ref", 0.35))
    target_omega_p = float(cfg.get("target_omega_p", 1.10))
    g_e = float(cfg.get("g_e", 0.40))
    g_n = float(cfg.get("g_n", 0.12))
    g_n_sym = float(cfg.get("g_n_symmetric", 0.40))
    gamma_ph = float(cfg.get("gamma_ph", 0.05))
    gamma_phi = float(cfg.get("gamma_phi", 0.02))
    n_th_warm = float(cfg.get("n_th_warm", 0.5))
    t_max = float(cfg.get("t_max", 30.0))
    short_t_max = float(cfg.get("short_t_max", 10.0))

    n_ph_sweep = [int(x) for x in cfg.get("n_ph_sweep", [2, 3, 4, 5, 6])]
    n_modes_closed_coloc = [int(x) for x in cfg.get("n_modes_closed_colocated", [1, 2, 3, 4])]
    n_modes_closed_sep = [int(x) for x in cfg.get("n_modes_closed_separated", [1, 2, 3, 4, 5, 6, 7])]
    n_modes_open = [int(x) for x in cfg.get("n_modes_open", [1, 2, 3, 4])]
    time_grid_sweep = [int(x) for x in cfg.get("time_grid_sweep", [61, 121, 241])]
    max_dim_closed = int(cfg.get("max_dim_closed", 1400))
    max_dim_open = int(cfg.get("max_dim_open", 160))

    tol_closed = {
        "e_gs": float(cfg.get("tol_e_gs", 1e-3)),
        "c_gs": float(cfg.get("tol_c_gs", 1e-3)),
        "c_quench_max_short": float(cfg.get("tol_c_quench", 1e-2)),
        "c_quench_max_long": float(cfg.get("tol_c_quench", 1e-2)),
        "c_quench_mean_long": float(cfg.get("tol_c_quench", 1e-2)),
        "p_e_mean_long": float(cfg.get("tol_pop", 1e-2)),
    }
    tol_open = {
        "bell_c_mean_short": float(cfg.get("tol_c_quench", 1e-2)),
        "bell_c_mean_long": float(cfg.get("tol_c_quench", 1e-2)),
        "quench_c_max_short": float(cfg.get("tol_c_quench", 1e-2)),
        "quench_c_max_long": float(cfg.get("tol_c_quench", 1e-2)),
        "quench_c_mean_long": float(cfg.get("tol_c_quench", 1e-2)),
        "quench_p_e_mean_long": float(cfg.get("tol_pop", 1e-2)),
    }

    # 1. G04 closed co-located (square, d=0): Fock cutoff, Krylov modes, time grid
    g04_coloc_fock = [
        run_closed_manybody_diagnostic(
            "square", side, omega_e, omega_n, g_en, kappa_0, target_omega_p, g_e, g_n,
            n_modes=3, n_ph_max=nph, rwa=False, site_distance=0,
            t_max=t_max, short_t_max=short_t_max, n_times=121, seed=seed,
        )
        for nph in n_ph_sweep
        if 4 * _fock_dim(3, nph) <= max_dim_closed
    ]
    g04_coloc_modes = [
        run_closed_manybody_diagnostic(
            "square", side, omega_e, omega_n, g_en, kappa_0, target_omega_p, g_e, g_n,
            n_modes=m, n_ph_max=4, rwa=False, site_distance=0,
            t_max=t_max, short_t_max=short_t_max, n_times=121, seed=seed,
        )
        for m in n_modes_closed_coloc
        if 4 * _fock_dim(m, 4) <= max_dim_closed
    ]
    g04_coloc_times = [
        run_closed_manybody_diagnostic(
            "square", side, omega_e, omega_n, g_en, kappa_0, target_omega_p, g_e, g_n,
            n_modes=3, n_ph_max=4, rwa=False, site_distance=0,
            t_max=t_max, short_t_max=short_t_max, n_times=nt, seed=seed,
            include_series=(nt == 121),
        )
        for nt in time_grid_sweep
    ]

    # 2. G04 closed separated (torus, d=1, g_en=0, symmetric g_e=g_n=0.40)
    g04_sep_modes = [
        run_closed_manybody_diagnostic(
            "torus", side, omega_e, omega_n, 0.0, kappa_ref, target_omega_p, g_e, g_n_sym,
            n_modes=m, n_ph_max=4, rwa=False, site_distance=1,
            t_max=t_max, short_t_max=short_t_max, n_times=121, seed=seed,
            include_series=(m in (4, 5, 6)),
        )
        for m in n_modes_closed_sep
        if 4 * _fock_dim(m, 4) <= max_dim_closed
    ]
    g04_sep_fock = [
        run_closed_manybody_diagnostic(
            "torus", side, omega_e, omega_n, 0.0, kappa_ref, target_omega_p, g_e, g_n_sym,
            n_modes=4, n_ph_max=nph, rwa=False, site_distance=1,
            t_max=t_max, short_t_max=short_t_max, n_times=121, seed=seed,
        )
        for nph in n_ph_sweep
        if 4 * _fock_dim(4, nph) <= max_dim_closed
    ]
    g04_sep_times = [
        run_closed_manybody_diagnostic(
            "torus", side, omega_e, omega_n, 0.0, kappa_ref, target_omega_p, g_e, g_n_sym,
            n_modes=5, n_ph_max=4, rwa=False, site_distance=1,
            t_max=t_max, short_t_max=short_t_max, n_times=nt, seed=seed,
        )
        for nt in time_grid_sweep
    ]

    # 3. G05 open many-body (square, d=0, n_th=0.0): Fock cutoffs (M=2), thermal (n_th=0.5), Krylov modes, time grids
    g05_open_fock_m2 = [
        run_open_manybody_diagnostic(
            "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            n_modes=2, n_ph_max=nph, gamma_ph=gamma_ph, gamma_phi=gamma_phi, n_th=0.0,
            t_max=t_max, short_t_max=short_t_max, n_times=61, graph_seed=seed,
            include_series=(nph in (2, 3, 5)),
        )
        for nph in n_ph_sweep
        if 4 * _fock_dim(2, nph) <= max_dim_open
    ]
    g05_open_fock_thermal = [
        run_open_manybody_diagnostic(
            "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            n_modes=2, n_ph_max=nph, gamma_ph=gamma_ph, gamma_phi=gamma_phi, n_th=n_th_warm,
            t_max=t_max, short_t_max=short_t_max, n_times=61, graph_seed=seed,
        )
        for nph in n_ph_sweep
        if 4 * _fock_dim(2, nph) <= max_dim_open
    ]
    g05_open_modes = [
        run_open_manybody_diagnostic(
            "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            n_modes=m, n_ph_max=4, gamma_ph=gamma_ph, gamma_phi=gamma_phi, n_th=0.0,
            t_max=t_max, short_t_max=short_t_max, n_times=61, graph_seed=seed,
        )
        for m in n_modes_open
        if 4 * _fock_dim(m, 4) <= max_dim_open
    ]
    g05_open_times = [
        run_open_manybody_diagnostic(
            "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            n_modes=2, n_ph_max=5 if 4 * _fock_dim(2, 5) <= max_dim_open else 4,
            gamma_ph=gamma_ph, gamma_phi=gamma_phi, n_th=0.0,
            t_max=t_max, short_t_max=short_t_max, n_times=nt, graph_seed=seed,
        )
        for nt in time_grid_sweep
    ]

    # 4. G05 single-excitation full-N time-grid convergence
    g05_single_exc_times = []
    for nt in time_grid_sweep:
        res_nt, prof_nt = _run_with_profiling(
            lambda nt_val=nt: solve_open_single_excitation(
                "torus", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
                gamma_ph=gamma_ph, gamma_phi=gamma_phi, disorder_width=0.0,
                t_max=t_max, n_times=nt_val, graph_seed=seed,
            )
        )
        times_nt = np.linspace(0.0, t_max, nt)
        pe_nt = np.asarray(res_nt["p_e_series"], dtype=float)
        short_mask = times_nt <= short_t_max + 1e-12
        g05_single_exc_times.append({
            "n_times": int(nt),
            "tau_e_long": float(res_nt["tau_e"]),
            "tau_e_short": float(np.trapezoid(pe_nt[short_mask], times_nt[short_mask])),
            "backflow_e": float(res_nt["backflow_e"]),
            "coherence_int": float(res_nt["coherence_int"]),
            "p_e_final": float(res_nt["p_e_final"]),
            "max_trace_error": float(res_nt["max_trace_error"]),
            **prof_nt,
        })

    assessments = {
        "g04_colocated_fock": assess_convergence_sequence(g04_coloc_fock, "n_ph_max", tol_closed),
        "g04_colocated_modes": assess_convergence_sequence(g04_coloc_modes, "n_modes", tol_closed),
        "g04_colocated_time_grid": assess_convergence_sequence(g04_coloc_times, "n_times", tol_closed),
        "g04_separated_modes": assess_convergence_sequence(g04_sep_modes, "n_modes", tol_closed),
        "g04_separated_fock": assess_convergence_sequence(g04_sep_fock, "n_ph_max", tol_closed),
        "g04_separated_time_grid": assess_convergence_sequence(g04_sep_times, "n_times", tol_closed),
        "g05_open_fock_m2": assess_convergence_sequence(g05_open_fock_m2, "n_ph_max", tol_open),
        "g05_open_fock_thermal": assess_convergence_sequence(g05_open_fock_thermal, "n_ph_max", tol_open),
        "g05_open_modes": assess_convergence_sequence(g05_open_modes, "n_modes", tol_open),
        "g05_open_time_grid": assess_convergence_sequence(g05_open_times, "n_times", tol_open),
        "g05_single_exc_time_grid": assess_convergence_sequence(
            g05_single_exc_times,
            "n_times",
            {"tau_e_short": 1e-2, "tau_e_long": 1e-2, "backflow_e": 1e-2, "p_e_final": 1e-3},
        ),
    }

    return {
        "sweeps": {
            "g04_colocated_fock": g04_coloc_fock,
            "g04_colocated_modes": g04_coloc_modes,
            "g04_colocated_time_grid": g04_coloc_times,
            "g04_separated_modes": g04_sep_modes,
            "g04_separated_fock": g04_sep_fock,
            "g04_separated_time_grid": g04_sep_times,
            "g05_open_fock_m2": g05_open_fock_m2,
            "g05_open_fock_thermal": g05_open_fock_thermal,
            "g05_open_modes": g05_open_modes,
            "g05_open_time_grid": g05_open_times,
            "g05_single_exc_time_grid": g05_single_exc_times,
        },
        "assessments": assessments,
    }
