"""Independent cross-solver validation against QuTiP mesolve (G05B).

Cross-checks the sparse Liouvillian propagator (`_evolve_lindblad_expm`) against
`qutip.mesolve` using identical Hamiltonians, initial states, time grids, and
collapse operators across closed-system, uncoupled decay, pure dephasing,
phonon damping, thermal occupation, Bell-state, and doubly-excited quench cases.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import qutip as qt

from genlc.coupling import full_hamiltonian
from genlc.manybody import _orthonormal_krylov_basis, _phonon_operators, build_manybody_hamiltonian
from genlc.open_systems import (
    _check_density_invariants,
    _evolve_lindblad_expm,
    _two_qubit_metrics_from_density,
    matched_disordered_setup,
)


def _trace_distance(rho_a: np.ndarray, rho_b: np.ndarray) -> float:
    """Compute trace distance 0.5 * ||rho_a - rho_b||_1 via singular values."""
    diff = rho_a - rho_b
    svals = np.linalg.svd(diff, compute_uv=False)
    return float(0.5 * np.sum(svals))


def compare_solvers_on_case(
    name: str,
    h_mat: np.ndarray,
    c_mats: list[np.ndarray],
    rho0: np.ndarray,
    t_max: float,
    n_times: int,
    observable_fn,
    tolerances: dict[str, float] | None = None,
    include_series: bool = False,
) -> dict[str, Any]:
    """Evolve identical (H, c_ops, rho0, times) with expm_multiply and QuTiP mesolve."""
    tol = {
        "trace_error": 1e-8,
        "hermiticity_error": 1e-10,
        "min_eigenvalue": -1e-9,
        "max_density_diff": 1e-6,
        "max_trace_distance": 1e-6,
        "max_observable_diff": 1e-6,
    }
    if tolerances:
        tol.update(tolerances)

    times = np.linspace(0.0, t_max, n_times)

    t0 = time.perf_counter()
    states_expm = _evolve_lindblad_expm(h_mat, c_mats, [rho0], t_max, n_times)[0]
    expm_runtime = time.perf_counter() - t0

    h_q = qt.Qobj(h_mat)
    c_q = [qt.Qobj(c) for c in c_mats]
    rho0_q = qt.Qobj(rho0)
    t1 = time.perf_counter()
    res_qt = qt.mesolve(
        h_q,
        rho0_q,
        times,
        c_ops=c_q,
        options={"atol": 1e-12, "rtol": 1e-10, "nsteps": 20000, "store_states": True},
    )
    qutip_runtime = time.perf_counter() - t1
    states_qt = [st.full() for st in res_qt.states]

    inv_expm = _check_density_invariants(states_expm)
    inv_qt = _check_density_invariants(states_qt)

    density_diffs = [float(np.max(np.abs(a - b))) for a, b in zip(states_expm, states_qt)]
    trace_dists = [_trace_distance(a, b) for a, b in zip(states_expm, states_qt)]

    obs_expm = [observable_fn(st) for st in states_expm]
    obs_qt = [observable_fn(st) for st in states_qt]
    obs_keys = list(obs_expm[0].keys())
    obs_diffs = {
        k: float(max(abs(a[k] - b[k]) for a, b in zip(obs_expm, obs_qt)))
        for k in obs_keys
    }
    max_obs_diff = float(max(obs_diffs.values())) if obs_diffs else 0.0
    max_dens_diff = float(max(density_diffs))
    max_tr_dist = float(max(trace_dists))

    passed = (
        inv_expm["max_trace_error"] < tol["trace_error"]
        and inv_qt["max_trace_error"] < tol["trace_error"]
        and inv_expm["max_hermiticity_error"] < tol["hermiticity_error"]
        and inv_qt["max_hermiticity_error"] < tol["hermiticity_error"]
        and inv_expm["min_density_eigenvalue"] > tol["min_eigenvalue"]
        and inv_qt["min_density_eigenvalue"] > tol["min_eigenvalue"]
        and max_dens_diff < tol["max_density_diff"]
        and max_tr_dist < tol["max_trace_distance"]
        and max_obs_diff < tol["max_observable_diff"]
    )

    out: dict[str, Any] = {
        "case": name,
        "dim": int(len(h_mat)),
        "n_c_ops": int(len(c_mats)),
        "t_max": float(t_max),
        "n_times": int(n_times),
        "expm_runtime_s": float(expm_runtime),
        "qutip_runtime_s": float(qutip_runtime),
        "expm_invariants": inv_expm,
        "qutip_invariants": inv_qt,
        "max_density_diff": max_dens_diff,
        "max_trace_distance": max_tr_dist,
        "observable_max_diffs": obs_diffs,
        "max_observable_diff": max_obs_diff,
        "expm_final": obs_expm[-1],
        "qutip_final": obs_qt[-1],
        "status": "pass" if passed else "fail",
    }
    if include_series:
        out["series"] = {
            "times": times.tolist(),
            "expm": {k: [float(o[k]) for o in obs_expm] for k in obs_keys},
            "qutip": {k: [float(o[k]) for o in obs_qt] for k in obs_keys},
            "trace_distance": trace_dists,
        }
    return out


def _single_excitation_problem(
    kind: str,
    side: int,
    omega_e: float,
    omega_n: float,
    g_en: float,
    kappa_ref: float,
    target_omega_p: float,
    target_g_e: float,
    target_g_n: float,
    gamma_ph: float,
    gamma_phi: float,
    gamma_1: float,
    init_plus: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Construct full-N single-excitation + vacuum H, c_ops, and rho0."""
    setup = matched_disordered_setup(
        kind=kind,
        side=side,
        kappa_ref=kappa_ref,
        target_omega_p=target_omega_p,
        target_g_e=target_g_e,
        target_g_n=target_g_n,
        disorder_width=0.0,
        graph_seed=seed,
    )
    h_exc = full_hamiltonian(omega_e, omega_n, g_en, setup["modes"]["omega"], setup["g_ep"], setup["g_np"])
    n_ph = len(setup["modes"]["omega"])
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
    if gamma_1 > 0.0:
        rt = np.sqrt(gamma_1)
        for q_idx in (1, 2):
            op = np.zeros((dim, dim), dtype=float)
            op[0, q_idx] = rt
            c_mats.append(op)

    rho0 = np.zeros((dim, dim), dtype=complex)
    if init_plus:
        rho0[0, 0] = rho0[1, 1] = rho0[0, 1] = rho0[1, 0] = 0.5
    else:
        rho0[1, 1] = 1.0
    return h_open, c_mats, rho0


def _manybody_problem(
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
    gamma_ph: float,
    gamma_phi: float,
    n_th: float,
    initial_state: str,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, int, np.ndarray]:
    """Construct Krylov-Fock many-body H, c_ops, and rho0."""
    setup = matched_disordered_setup(
        kind=kind,
        side=side,
        kappa_ref=kappa_ref,
        target_omega_p=target_omega_p,
        target_g_e=target_g_e,
        target_g_n=target_g_n,
        disorder_width=0.0,
        graph_seed=seed,
    )
    q_mat = _orthonormal_krylov_basis(setup["modes"]["omega"], setup["g_ep"], setup["g_np"], n_modes=n_modes)
    omega_rc = q_mat.T @ np.diag(setup["modes"]["omega"]) @ q_mat
    omega_rc = 0.5 * (omega_rc + omega_rc.T)
    h, meta = build_manybody_hamiltonian(
        omega_e, omega_n, g_en, omega_rc, q_mat.T @ setup["g_ep"], q_mat.T @ setup["g_np"],
        n_ph_max=n_ph_max, rwa=False,
    )
    dim_ph = meta["dim_ph"]
    dim_total = meta["dim_total"]
    b_ops, n_tot_ph, _ = _phonon_operators(n_modes, n_ph_max)
    eye_spin = np.eye(4, dtype=float)
    eye_ph = np.eye(dim_ph, dtype=float)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    eye_2 = np.eye(2, dtype=float)
    sz_e, sz_n = np.kron(sz, eye_2), np.kron(eye_2, sz)

    c_mats: list[np.ndarray] = []
    if gamma_ph > 0.0:
        down = np.sqrt(gamma_ph * (n_th + 1.0))
        for bm in b_ops:
            c_mats.append(down * np.kron(eye_spin, bm))
        if n_th > 0.0:
            up = np.sqrt(gamma_ph * n_th)
            for bm in b_ops:
                c_mats.append(up * np.kron(eye_spin, bm.T))
    if gamma_phi > 0.0:
        rt = np.sqrt(0.5 * gamma_phi)
        c_mats.append(rt * np.kron(sz_e, eye_ph))
        c_mats.append(rt * np.kron(sz_n, eye_ph))

    psi = np.zeros(dim_total, dtype=complex)
    if initial_state == "bell":
        psi[1 * dim_ph] = 1.0 / np.sqrt(2.0)
        psi[2 * dim_ph] = 1.0 / np.sqrt(2.0)
    elif initial_state == "11":
        psi[3 * dim_ph] = 1.0
    else:
        raise ValueError(f"Unknown initial_state: {initial_state}")
    rho0 = np.outer(psi, psi.conj())
    return h, c_mats, rho0, dim_ph, np.diag(n_tot_ph)


def run_solver_validation_suite(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run all 7 independent QuTiP mesolve vs sparse expm_multiply validation tests."""
    cfg = cfg or {}
    side = int(cfg.get("grid_side", 3))
    seed = int(cfg.get("seed", 42))
    t_max = float(cfg.get("t_max", 20.0))
    n_times = int(cfg.get("n_times", 41))
    omega_e, omega_n, g_en = 1.15, 1.00, 0.25
    kappa_ref, target_omega_p, g_e, g_n = 0.35, 1.10, 0.40, 0.12

    def obs_1exc(rho: np.ndarray) -> dict[str, float]:
        return {
            "p_0": float(np.real(rho[0, 0])),
            "p_e": float(np.real(rho[1, 1])),
            "p_n": float(np.real(rho[2, 2])),
            "coh_0e": float(abs(rho[0, 1])),
            "purity": float(np.real(np.trace(rho @ rho))),
        }

    cases: dict[str, Any] = {}

    # 1. Closed-system evolution
    h1, c1, r1 = _single_excitation_problem(
        "torus", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
        gamma_ph=0.0, gamma_phi=0.0, gamma_1=0.0, seed=seed,
    )
    cases["closed_system"] = compare_solvers_on_case("closed_system", h1, c1, r1, t_max, n_times, obs_1exc, include_series=True)

    # 2. Uncoupled exponential decay (+ analytic comparison)
    gamma_1_val = 0.08
    h2, c2, r2 = _single_excitation_problem(
        "square", side, omega_e, omega_n, 0.0, kappa_ref, target_omega_p, 0.0, 0.0,
        gamma_ph=0.0, gamma_phi=0.0, gamma_1=gamma_1_val, seed=seed,
    )
    res_decay = compare_solvers_on_case("uncoupled_decay", h2, c2, r2, t_max, n_times, obs_1exc, include_series=True)
    times = np.linspace(0.0, t_max, n_times)
    analytic_pe = np.exp(-gamma_1_val * times)
    res_decay["analytic_max_err"] = float(np.max(np.abs(np.array(res_decay["series"]["expm"]["p_e"]) - analytic_pe)))
    cases["uncoupled_decay"] = res_decay

    # 3. Pure dephasing (+ analytic comparison)
    gamma_phi_val = 0.04
    h3, c3, r3 = _single_excitation_problem(
        "square", side, omega_e, omega_n, 0.0, kappa_ref, target_omega_p, 0.0, 0.0,
        gamma_ph=0.0, gamma_phi=gamma_phi_val, gamma_1=0.0, init_plus=True, seed=seed,
    )
    res_deph = compare_solvers_on_case("pure_dephasing", h3, c3, r3, t_max, n_times, obs_1exc, include_series=True)
    analytic_coh = 0.5 * np.exp(-gamma_phi_val * times)
    res_deph["analytic_max_err"] = float(np.max(np.abs(np.array(res_deph["series"]["expm"]["coh_0e"]) - analytic_coh)))
    cases["pure_dephasing"] = res_deph

    # 4. Phonon damping (coupled spin-phonon)
    h4, c4, r4 = _single_excitation_problem(
        "torus", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
        gamma_ph=0.08, gamma_phi=0.02, gamma_1=0.0, seed=seed,
    )
    cases["phonon_damping"] = compare_solvers_on_case("phonon_damping", h4, c4, r4, t_max, n_times, obs_1exc, include_series=True)

    # 5, 6, 7: Many-body 1-mode and 2-mode small open systems
    def make_obs_mb(dim_ph: int, n_tot_diag: np.ndarray):
        def _obs(rho: np.ndarray) -> dict[str, float]:
            m = _two_qubit_metrics_from_density(rho, dim_ph)
            rho_ph = np.trace(rho.reshape(4, dim_ph, 4, dim_ph), axis1=0, axis2=2)
            n_ph = float(np.dot(np.real(np.diag(rho_ph)), n_tot_diag))
            return {
                "concurrence": m["concurrence"],
                "s_en_bits": m["s_en_bits"],
                "purity_en": m["purity_en"],
                "p_e": m["p_e"],
                "n_ph": n_ph,
            }
        return _obs

    # 5. Thermal occupation (n_th = 0.5)
    h5, c5, r5, dph5, ntot5 = _manybody_problem(
        "torus", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
        n_modes=1, n_ph_max=3, gamma_ph=0.05, gamma_phi=0.02, n_th=0.5, initial_state="11", seed=seed,
    )
    cases["thermal_occupation"] = compare_solvers_on_case(
        "thermal_occupation", h5, c5, r5, t_max, n_times, make_obs_mb(dph5, ntot5), include_series=True
    )

    # 6. Bell-state evolution (M=2, N_ph_max=2 -> dim=24)
    h6, c6, r6, dph6, ntot6 = _manybody_problem(
        "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
        n_modes=2, n_ph_max=2, gamma_ph=0.05, gamma_phi=0.02, n_th=0.0, initial_state="bell", seed=seed,
    )
    cases["bell_state_evolution"] = compare_solvers_on_case(
        "bell_state_evolution", h6, c6, r6, t_max, n_times, make_obs_mb(dph6, ntot6), include_series=True
    )

    # 7. Doubly-excited quench (M=2, N_ph_max=2 -> dim=24)
    h7, c7, r7, dph7, ntot7 = _manybody_problem(
        "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
        n_modes=2, n_ph_max=2, gamma_ph=0.05, gamma_phi=0.02, n_th=0.0, initial_state="11", seed=seed,
    )
    cases["doubly_excited_quench"] = compare_solvers_on_case(
        "doubly_excited_quench", h7, c7, r7, t_max, n_times, make_obs_mb(dph7, ntot7), include_series=True
    )

    all_passed = all(c["status"] == "pass" for c in cases.values())
    return {
        "overall_status": "pass" if all_passed else "fail",
        "worst_trace_error": float(max(
            max(c["expm_invariants"]["max_trace_error"], c["qutip_invariants"]["max_trace_error"])
            for c in cases.values()
        )),
        "worst_hermiticity_error": float(max(
            max(c["expm_invariants"]["max_hermiticity_error"], c["qutip_invariants"]["max_hermiticity_error"])
            for c in cases.values()
        )),
        "min_eigenvalue": float(min(
            min(c["expm_invariants"]["min_density_eigenvalue"], c["qutip_invariants"]["min_density_eigenvalue"])
            for c in cases.values()
        )),
        "max_density_diff": float(max(c["max_density_diff"] for c in cases.values())),
        "max_trace_distance": float(max(c["max_trace_distance"] for c in cases.values())),
        "max_observable_diff": float(max(c["max_observable_diff"] for c in cases.values())),
        "cases": cases,
    }
