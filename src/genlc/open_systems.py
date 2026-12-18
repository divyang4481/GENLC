"""Open quantum systems, lattice disorder ensembles, and Lindblad dissipation (G05).

Nonradioactive effective spin-lattice GKSL master-equation models extending G03/G04:
1. Full-N single-excitation + vacuum open dynamics (no Krylov truncation) to test
   geometry-dependent phonon LDOS, non-Markovian backflow, and Anderson-like
   disorder localization across fixed-seed ensembles.
2. Many-body Krylov-Fock GKSL master equation (two spin-1/2 qubits + damped/thermal
   phonon modes) to test entanglement preservation and dissipative quenches.
"""
from __future__ import annotations

import numpy as np
import qutip as qt
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from genlc.coupling import (
    _mode_profile,
    _solve_pinning_for_centroid,
    full_hamiltonian,
    lattice_modes,
)
from genlc.geometry import adjacency, laplacian, neighbor_at_distance, site_index
from genlc.manybody import (
    _orthonormal_krylov_basis,
    _von_neumann_entropy,
    build_manybody_hamiltonian,
    concurrence_two_qubit,
)


def _evolve_lindblad_expm(
    h_mat: np.ndarray,
    c_mats: list[np.ndarray],
    rho0_list: list[np.ndarray],
    t_max: float,
    n_times: int,
) -> list[list[np.ndarray]]:
    """Evolve density matrices under a time-independent GKSL Liouvillian via sparse expm_multiply."""
    dim = len(h_mat)
    h_q = qt.Qobj(sp.csr_matrix(h_mat))
    c_ops = [qt.Qobj(sp.csr_matrix(c)) for c in c_mats]
    l_q = qt.liouvillian(h_q, c_ops)
    l_csc = sp.csc_matrix(l_q.data_as("csr_matrix"))
    dt = t_max / float(n_times - 1)
    step_op = l_csc * dt

    trajectories: list[list[np.ndarray]] = []
    for rho0 in rho0_list:
        vec0 = qt.operator_to_vector(qt.Qobj(rho0)).full().ravel()
        vecs = spla.expm_multiply(step_op, vec0, start=0, stop=n_times - 1, num=n_times, endpoint=True)
        trajectories.append([vecs[ti].reshape((dim, dim), order="F") for ti in range(n_times)])
    return trajectories


def _check_density_invariants(states: list[np.ndarray]) -> dict[str, float]:
    """Verify trace, Hermiticity, and positivity across evolved density matrices."""
    max_trace_err = 0.0
    max_herm_err = 0.0
    min_eig = float("inf")
    for mat in states:
        max_trace_err = max(max_trace_err, float(abs(np.trace(mat) - 1.0)))
        max_herm_err = max(max_herm_err, float(np.linalg.norm(mat - mat.conj().T)))
        herm = 0.5 * (mat + mat.conj().T)
        evals = np.linalg.eigvalsh(herm)
        min_eig = min(min_eig, float(evals.min()))
    return {
        "max_trace_error": max_trace_err,
        "max_hermiticity_error": max_herm_err,
        "min_density_eigenvalue": min_eig,
    }


def _lorentzian_ldos(
    omega_eval: float,
    omega_modes: np.ndarray,
    couplings: np.ndarray,
    gamma_ph: float,
) -> float:
    """Compute Lorentzian-broadened phonon local density of states J(omega_eval)."""
    if gamma_ph <= 0.0:
        return 0.0
    half_g = 0.5 * gamma_ph
    weights = (couplings ** 2) * (half_g / np.pi) / ((omega_eval - omega_modes) ** 2 + half_g ** 2)
    return float(np.sum(weights))


def disordered_lattice_modes(
    kind: str,
    side: int,
    omega_pin: float,
    kappa: float,
    disorder_width: float = 0.0,
    graph_seed: int = 42,
    disorder_seed: int = 0,
) -> dict:
    """Diagonalize disordered dynamical matrix D = diag(omega_pin^2 + delta) + kappa * L."""
    if omega_pin <= 0 or not np.isfinite(omega_pin):
        raise ValueError("omega_pin must be positive and finite")
    if kappa < 0 or not np.isfinite(kappa):
        raise ValueError("kappa must be non-negative and finite")
    if disorder_width < 0 or not np.isfinite(disorder_width):
        raise ValueError("disorder_width must be non-negative and finite")

    a = adjacency(kind, side, seed=graph_seed)
    degrees = a.sum(axis=1)
    l_mat = laplacian(a)
    n = len(a)
    if disorder_width > 0.0:
        rng = np.random.default_rng(disorder_seed)
        delta_pin = rng.uniform(-disorder_width, disorder_width, size=n)
    else:
        delta_pin = np.zeros(n, dtype=float)

    d_mat = np.diag(omega_pin ** 2 + delta_pin) + kappa * l_mat
    evals, evecs = np.linalg.eigh(d_mat)
    if evals.min() <= 0.0:
        raise ValueError(
            f"Disorder produced non-positive dynamical eigenvalue {evals.min():.4e}; reduce disorder_width"
        )
    omega = np.sqrt(evals)
    ipr_modes = np.sum(np.abs(evecs) ** 4, axis=0)
    return {
        "evals": evals,
        "evecs": evecs,
        "omega": omega,
        "degrees": degrees,
        "mean_degree": float(degrees.mean()),
        "nodes": int(n),
        "ipr_modes": ipr_modes,
        "delta_pin": delta_pin,
    }


def matched_disordered_setup(
    kind: str,
    side: int,
    kappa_ref: float,
    target_omega_p: float,
    target_g_e: float,
    target_g_n: float,
    site_distance: int = 0,
    disorder_width: float = 0.0,
    graph_seed: int = 42,
    disorder_seed: int = 0,
    match_trace: bool = True,
) -> dict:
    """Calibrate clean matched (omega_p_eff, G_e, G_n) then apply static site disorder."""
    base = lattice_modes(kind, side, omega_pin=1.0, kappa=kappa_ref, seed=graph_seed)
    kappa = kappa_ref * (2.0 / base["mean_degree"]) if match_trace else kappa_ref
    site_e = site_index(kind, side, role="interior")
    site_n = neighbor_at_distance(kind, side, start=site_e, dist=site_distance, seed=graph_seed)

    omega_pin = _solve_pinning_for_centroid(
        kind,
        side,
        kappa=kappa,
        site=site_e,
        kernel="displacement",
        target_omega_p=target_omega_p,
        seed=graph_seed,
    )
    clean_modes = lattice_modes(kind, side, omega_pin=omega_pin, kappa=kappa, seed=graph_seed)
    clean_prof_e = _mode_profile(clean_modes, site=site_e, omega_pin=omega_pin, kernel="displacement")
    clean_prof_n = _mode_profile(clean_modes, site=site_n, omega_pin=omega_pin, kernel="displacement")
    scale_e = target_g_e / float(np.linalg.norm(clean_prof_e))
    scale_n = target_g_n / float(np.linalg.norm(clean_prof_n))

    modes = disordered_lattice_modes(
        kind,
        side,
        omega_pin=omega_pin,
        kappa=kappa,
        disorder_width=disorder_width,
        graph_seed=graph_seed,
        disorder_seed=disorder_seed,
    )
    prof_e = _mode_profile(modes, site=site_e, omega_pin=omega_pin, kernel="displacement")
    prof_n = _mode_profile(modes, site=site_n, omega_pin=omega_pin, kernel="displacement")
    g_ep = scale_e * prof_e
    g_np = scale_n * prof_n

    norm_e = float(np.linalg.norm(prof_e))
    norm_n = float(np.linalg.norm(prof_n))
    c_e = prof_e / norm_e
    c_n = prof_n / norm_n
    c_sq = c_e ** 2
    omega_p_eff = float(np.sum(c_sq * modes["omega"]))
    sigma_bath = float(np.sqrt(max(0.0, float(np.sum(c_sq * (modes["omega"] - omega_p_eff) ** 2)))))
    bright_ipr = float(np.sum(c_sq * modes["ipr_modes"]))

    return {
        "modes": modes,
        "site_e": int(site_e),
        "site_n": int(site_n),
        "kappa": float(kappa),
        "omega_pin": float(omega_pin),
        "g_ep": g_ep,
        "g_np": g_np,
        "c_e": c_e,
        "c_n": c_n,
        "g_e_eff": float(np.linalg.norm(g_ep)),
        "g_n_eff": float(np.linalg.norm(g_np)),
        "omega_p_eff": omega_p_eff,
        "sigma_bath": sigma_bath,
        "bright_ipr": bright_ipr,
        "mode_overlap": float(np.dot(c_e, c_n)),
    }


def solve_open_single_excitation(
    kind: str,
    side: int,
    omega_e: float,
    omega_n: float,
    g_en: float,
    kappa_ref: float,
    target_omega_p: float,
    target_g_e: float,
    target_g_n: float,
    gamma_ph: float = 0.05,
    gamma_phi: float = 0.02,
    gamma_1: float = 0.0,
    disorder_width: float = 0.0,
    markovian_3mode: bool = False,
    site_distance: int = 0,
    t_max: float = 30.0,
    n_times: int = 61,
    graph_seed: int = 42,
    disorder_seed: int = 0,
) -> dict:
    """Solve full-N (or M=1 Markovian 3-mode) single-excitation + vacuum GKSL master equation."""
    setup = matched_disordered_setup(
        kind=kind,
        side=side,
        kappa_ref=kappa_ref,
        target_omega_p=target_omega_p,
        target_g_e=target_g_e,
        target_g_n=target_g_n,
        site_distance=site_distance,
        disorder_width=disorder_width,
        graph_seed=graph_seed,
        disorder_seed=disorder_seed,
    )
    omega_modes = setup["modes"]["omega"]
    g_ep = setup["g_ep"]
    g_np = setup["g_np"]

    if markovian_3mode:
        h_exc = full_hamiltonian(
            omega_e,
            omega_n,
            g_en,
            np.array([setup["omega_p_eff"]], dtype=float),
            np.array([setup["g_e_eff"]], dtype=float),
            np.array([setup["g_n_eff"]], dtype=float),
        )
        n_ph_modes = 1
        ldos_e = _lorentzian_ldos(
            omega_e,
            np.array([setup["omega_p_eff"]], dtype=float),
            np.array([setup["g_e_eff"]], dtype=float),
            gamma_ph,
        )
    else:
        h_exc = full_hamiltonian(omega_e, omega_n, g_en, omega_modes, g_ep, g_np)
        n_ph_modes = len(omega_modes)
        ldos_e = _lorentzian_ldos(omega_e, omega_modes, g_ep, gamma_ph)

    dim = 1 + 2 + n_ph_modes
    h_open = np.zeros((dim, dim), dtype=float)
    h_open[1:, 1:] = h_exc

    c_mats: list[np.ndarray] = []
    if gamma_ph > 0.0:
        rt_gph = np.sqrt(gamma_ph)
        for k in range(n_ph_modes):
            op = np.zeros((dim, dim), dtype=float)
            op[0, 3 + k] = rt_gph
            c_mats.append(op)
    if gamma_phi > 0.0:
        rt_gphi = np.sqrt(2.0 * gamma_phi)
        for q_idx in (1, 2):
            op = np.zeros((dim, dim), dtype=float)
            op[q_idx, q_idx] = rt_gphi
            c_mats.append(op)
    if gamma_1 > 0.0:
        rt_g1 = np.sqrt(gamma_1)
        for q_idx in (1, 2):
            op = np.zeros((dim, dim), dtype=float)
            op[0, q_idx] = rt_g1
            c_mats.append(op)

    times = np.linspace(0.0, t_max, n_times)
    rho_e0 = np.zeros((dim, dim), dtype=complex)
    rho_e0[1, 1] = 1.0
    rho_plus0 = np.zeros((dim, dim), dtype=complex)
    rho_plus0[0, 0] = rho_plus0[1, 1] = rho_plus0[0, 1] = rho_plus0[1, 0] = 0.5

    states_e, states_plus = _evolve_lindblad_expm(h_open, c_mats, [rho_e0, rho_plus0], t_max, n_times)

    p_e = np.array([float(np.real(st[1, 1])) for st in states_e])
    p_n = np.array([float(np.real(st[2, 2])) for st in states_e])
    p_0 = np.array([float(np.real(st[0, 0])) for st in states_e])
    tau_e = float(np.trapezoid(p_e, times))
    backflow_e = float(np.sum(np.maximum(0.0, np.diff(p_e))))
    inv_e = _check_density_invariants(states_e)

    coh_0e = np.array([float(abs(st[0, 1])) for st in states_plus])
    coh_int = float(np.trapezoid(coh_0e, times))
    rho_plus_final = states_plus[-1]
    purity_final = float(np.real(np.trace(rho_plus_final @ rho_plus_final)))
    inv_plus = _check_density_invariants(states_plus)

    return {
        "geometry": kind,
        "side": int(side),
        "dim": int(dim),
        "markovian_3mode": bool(markovian_3mode),
        "gamma_ph": float(gamma_ph),
        "gamma_phi": float(gamma_phi),
        "gamma_1": float(gamma_1),
        "disorder_width": float(disorder_width),
        "disorder_seed": int(disorder_seed),
        "omega_p_eff": setup["omega_p_eff"],
        "g_e_eff": setup["g_e_eff"],
        "g_n_eff": setup["g_n_eff"],
        "sigma_bath": setup["sigma_bath"],
        "bright_ipr": setup["bright_ipr"],
        "ldos_omega_e": ldos_e,
        "tau_e": tau_e,
        "backflow_e": backflow_e,
        "p_e_final": float(p_e[-1]),
        "p_n_max": float(np.max(p_n)),
        "p_0_final": float(p_0[-1]),
        "coherence_int": coh_int,
        "coherence_final": float(coh_0e[-1]),
        "purity_final": purity_final,
        "p_e_series": [float(v) for v in p_e],
        "coherence_series": [float(v) for v in coh_0e],
        "max_trace_error": max(inv_e["max_trace_error"], inv_plus["max_trace_error"]),
        "max_hermiticity_error": max(inv_e["max_hermiticity_error"], inv_plus["max_hermiticity_error"]),
        "min_density_eigenvalue": min(inv_e["min_density_eigenvalue"], inv_plus["min_density_eigenvalue"]),
    }


def run_disorder_ensemble(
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
    disorder_width: float,
    n_ensemble: int,
    t_max: float = 30.0,
    n_times: int = 61,
    graph_seed: int = 42,
) -> dict:
    """Run a fixed-seed disorder ensemble and return mean, std, and 95% CIs."""
    n_runs = 1 if disorder_width == 0.0 else int(n_ensemble)
    runs = [
        solve_open_single_excitation(
            kind=kind,
            side=side,
            omega_e=omega_e,
            omega_n=omega_n,
            g_en=g_en,
            kappa_ref=kappa_ref,
            target_omega_p=target_omega_p,
            target_g_e=target_g_e,
            target_g_n=target_g_n,
            gamma_ph=gamma_ph,
            gamma_phi=gamma_phi,
            gamma_1=0.0,
            disorder_width=disorder_width,
            markovian_3mode=False,
            t_max=t_max,
            n_times=n_times,
            graph_seed=graph_seed,
            disorder_seed=graph_seed + 1000 + idx,
        )
        for idx in range(n_runs)
    ]

    stat_keys = (
        "tau_e",
        "backflow_e",
        "coherence_int",
        "purity_final",
        "bright_ipr",
        "ldos_omega_e",
        "omega_p_eff",
        "sigma_bath",
    )
    stats: dict[str, dict[str, float]] = {}
    for key in stat_keys:
        vals = np.array([r[key] for r in runs], dtype=float)
        std = float(np.std(vals, ddof=1)) if n_runs > 1 else 0.0
        ci95 = float(1.96 * std / np.sqrt(n_runs)) if n_runs > 1 else 0.0
        stats[key] = {
            "mean": float(np.mean(vals)),
            "std": std,
            "ci95": ci95,
        }

    return {
        "geometry": kind,
        "disorder_width": float(disorder_width),
        "n_realizations": int(n_runs),
        "stats": stats,
        "max_trace_error": max(r["max_trace_error"] for r in runs),
        "max_hermiticity_error": max(r["max_hermiticity_error"] for r in runs),
        "min_density_eigenvalue": min(r["min_density_eigenvalue"] for r in runs),
    }


def _two_qubit_metrics_from_density(rho_full: np.ndarray, dim_ph: int) -> dict[str, float]:
    """Trace out phonon Fock space and compute concurrence, entropy, and purity."""
    rho_4d = rho_full.reshape(4, dim_ph, 4, dim_ph)
    rho_en = np.trace(rho_4d, axis1=1, axis2=3)
    rho_e = np.trace(rho_en.reshape(2, 2, 2, 2), axis1=1, axis2=3)
    return {
        "concurrence": concurrence_two_qubit(rho_en),
        "s_en_bits": _von_neumann_entropy(rho_en),
        "s_e_bits": _von_neumann_entropy(rho_e),
        "purity_en": float(np.real(np.trace(rho_en @ rho_en))),
        "p_e": float(np.real(rho_e[1, 1])),
    }


def solve_open_manybody_case(
    kind: str,
    side: int,
    omega_e: float,
    omega_n: float,
    g_en: float,
    kappa_ref: float,
    target_omega_p: float,
    target_g_e: float,
    target_g_n: float,
    n_modes: int = 2,
    n_ph_max: int = 3,
    gamma_ph: float = 0.05,
    gamma_phi: float = 0.02,
    gamma_1: float = 0.0,
    n_th: float = 0.0,
    site_distance: int = 0,
    t_max: float = 30.0,
    n_times: int = 61,
    graph_seed: int = 42,
) -> dict:
    """Solve Krylov-Fock two-qubit + phonon GKSL master equation for Bell & |11> states."""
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
    omega_rc = 0.5 * (q_mat.T @ np.diag(omega_modes) @ q_mat + (q_mat.T @ np.diag(omega_modes) @ q_mat).T)
    g_ep_rc = q_mat.T @ g_ep
    g_np_rc = q_mat.T @ g_np

    h, meta = build_manybody_hamiltonian(
        omega_e, omega_n, g_en, omega_rc, g_ep_rc, g_np_rc, n_ph_max=n_ph_max, rwa=False
    )
    dim_ph = meta["dim_ph"]
    dim_total = meta["dim_total"]

    # Phonon operators for jump operators (reusing Fock construction via single-mode step)
    from genlc.manybody import _phonon_operators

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

    times = np.linspace(0.0, t_max, n_times)

    # Bell state (|10> + |01>)/sqrt(2) x |vac_ph>
    psi_bell = np.zeros(dim_total, dtype=complex)
    psi_bell[1 * dim_ph] = 1.0 / np.sqrt(2.0)
    psi_bell[2 * dim_ph] = 1.0 / np.sqrt(2.0)
    rho_bell0 = np.outer(psi_bell, psi_bell.conj())

    # Doubly excited quench |11> x |vac_ph>
    psi_11 = np.zeros(dim_total, dtype=complex)
    psi_11[3 * dim_ph] = 1.0
    rho_11_0 = np.outer(psi_11, psi_11.conj())

    states_bell, states_11 = _evolve_lindblad_expm(h, c_mats, [rho_bell0, rho_11_0], t_max, n_times)

    bell_metrics = [_two_qubit_metrics_from_density(st, dim_ph) for st in states_bell]
    bell_c = np.array([m["concurrence"] for m in bell_metrics])
    inv_bell = _check_density_invariants(states_bell)

    q_metrics = [_two_qubit_metrics_from_density(st, dim_ph) for st in states_11]
    q_c = np.array([m["concurrence"] for m in q_metrics])
    inv_11 = _check_density_invariants(states_11)

    return {
        "geometry": kind,
        "side": int(side),
        "n_modes": int(n_modes),
        "n_ph_max": int(n_ph_max),
        "dim_total": int(dim_total),
        "gamma_ph": float(gamma_ph),
        "gamma_phi": float(gamma_phi),
        "n_th": float(n_th),
        "bell_c_mean": float(np.mean(bell_c)),
        "bell_c_final": float(bell_c[-1]),
        "bell_c_int": float(np.trapezoid(bell_c, times)),
        "bell_s_en_final": float(bell_metrics[-1]["s_en_bits"]),
        "bell_purity_final": float(bell_metrics[-1]["purity_en"]),
        "quench_c_max": float(np.max(q_c)),
        "quench_c_mean": float(np.mean(q_c)),
        "quench_p_e_final": float(q_metrics[-1]["p_e"]),
        "max_trace_error": max(inv_bell["max_trace_error"], inv_11["max_trace_error"]),
        "max_hermiticity_error": max(inv_bell["max_hermiticity_error"], inv_11["max_hermiticity_error"]),
        "min_density_eigenvalue": min(inv_bell["min_density_eigenvalue"], inv_11["min_density_eigenvalue"]),
    }


def run_g05_suite(cfg: dict) -> dict:
    """Execute G05 ablations, damping sweeps, disorder ensembles, and many-body open controls."""
    side = int(cfg["grid_side"])
    seed = int(cfg["seed"])
    omega_e = float(cfg["omega_e"])
    omega_n = float(cfg["omega_n"])
    g_en = float(cfg["g_en"])
    kappa_ref = float(cfg["kappa_ref"])
    kappa_narrow = float(cfg["kappa_narrow"])
    target_omega_p = float(cfg["target_omega_p"])
    g_e = float(cfg["g_e"])
    g_n = float(cfg["g_n"])
    gamma_ph_def = float(cfg["gamma_ph_default"])
    gamma_phi_def = float(cfg["gamma_phi_default"])
    t_max = float(cfg.get("t_max", 30.0))
    n_times = int(cfg.get("n_times", 61))
    n_ensemble = int(cfg["n_ensemble"])
    geometries = list(cfg["geometries"])

    # 1. Ablations & closed/analytic checks on square interior
    ablations = {
        "closed_unitary": solve_open_single_excitation(
            "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            gamma_ph=0.0, gamma_phi=0.0, gamma_1=0.0, disorder_width=0.0,
            t_max=t_max, n_times=n_times, graph_seed=seed,
        ),
        "uncoupled_decay": solve_open_single_excitation(
            "square", side, omega_e, omega_n, 0.0, kappa_ref, target_omega_p, 0.0, 0.0,
            gamma_ph=gamma_ph_def, gamma_phi=gamma_phi_def, gamma_1=0.05, disorder_width=0.0,
            t_max=t_max, n_times=n_times, graph_seed=seed,
        ),
        "markovian_3mode": solve_open_single_excitation(
            "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            gamma_ph=gamma_ph_def, gamma_phi=gamma_phi_def, gamma_1=0.0, disorder_width=0.0,
            markovian_3mode=True, t_max=t_max, n_times=n_times, graph_seed=seed,
        ),
        "full_n_open": solve_open_single_excitation(
            "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            gamma_ph=gamma_ph_def, gamma_phi=gamma_phi_def, gamma_1=0.0, disorder_width=0.0,
            markovian_3mode=False, t_max=t_max, n_times=n_times, graph_seed=seed,
        ),
    }

    # 2. Damping sweep across geometries (clean lattice, comparing full-N vs Markovian M=1)
    damping_sweep: dict[str, dict[str, dict]] = {}
    for gph in cfg["gamma_ph_sweep"]:
        gph_f = float(gph)
        gph_key = str(gph)
        damping_sweep[gph_key] = {
            kind: {
                k: v
                for k, v in solve_open_single_excitation(
                    kind, side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
                    gamma_ph=gph_f, gamma_phi=gamma_phi_def, gamma_1=0.0, disorder_width=0.0,
                    t_max=t_max, n_times=n_times, graph_seed=seed,
                ).items()
                if k not in ("p_e_series", "coherence_series")
            }
            for kind in geometries
        }
        damping_sweep[gph_key]["markovian_3mode"] = {
            k: v
            for k, v in solve_open_single_excitation(
                "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
                gamma_ph=gph_f, gamma_phi=gamma_phi_def, gamma_1=0.0, disorder_width=0.0,
                markovian_3mode=True, t_max=t_max, n_times=n_times, graph_seed=seed,
            ).items()
            if k not in ("p_e_series", "coherence_series")
        }

    # 3. Fixed-seed disorder ensembles across all geometries (dispersive kappa_ref=0.35)
    disorder_ensembles: dict[str, dict[str, dict]] = {}
    for dw in cfg["disorder_sweep"]:
        dw_f = float(dw)
        disorder_ensembles[str(dw)] = {
            kind: run_disorder_ensemble(
                kind, side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
                gamma_ph=gamma_ph_def, gamma_phi=gamma_phi_def, disorder_width=dw_f,
                n_ensemble=n_ensemble, t_max=t_max, n_times=n_times, graph_seed=seed,
            )
            for kind in geometries
        }

    # Narrow-band contrast (line vs torus at strong disorder)
    narrow_band_disorder = {
        kind: run_disorder_ensemble(
            kind, side, omega_e, omega_n, g_en, kappa_narrow, target_omega_p, g_e, g_n,
            gamma_ph=gamma_ph_def, gamma_phi=gamma_phi_def, disorder_width=float(cfg["disorder_sweep"][-1]),
            n_ensemble=n_ensemble, t_max=t_max, n_times=n_times, graph_seed=seed,
        )
        for kind in ("line", "torus")
    }

    # 4. Many-body Krylov-Fock open-system checks
    mb_n_modes = int(cfg["manybody_n_modes"])
    mb_n_ph = int(cfg["manybody_n_ph_max"])
    manybody_convergence = {
        "m1_nph3": solve_open_manybody_case(
            "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            n_modes=1, n_ph_max=3, gamma_ph=gamma_ph_def, gamma_phi=gamma_phi_def,
            t_max=t_max, n_times=n_times, graph_seed=seed,
        ),
        "m1_nph4": solve_open_manybody_case(
            "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            n_modes=1, n_ph_max=4, gamma_ph=gamma_ph_def, gamma_phi=gamma_phi_def,
            t_max=t_max, n_times=n_times, graph_seed=seed,
        ),
        "m2_nph2": solve_open_manybody_case(
            "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            n_modes=2, n_ph_max=2, gamma_ph=gamma_ph_def, gamma_phi=gamma_phi_def,
            t_max=t_max, n_times=n_times, graph_seed=seed,
        ),
        "m2_nph3": solve_open_manybody_case(
            "square", side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            n_modes=2, n_ph_max=3, gamma_ph=gamma_ph_def, gamma_phi=gamma_phi_def,
            t_max=t_max, n_times=n_times, graph_seed=seed,
        ),
    }

    manybody_matched = {
        kind: solve_open_manybody_case(
            kind, side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            n_modes=mb_n_modes, n_ph_max=mb_n_ph, gamma_ph=gamma_ph_def, gamma_phi=gamma_phi_def,
            n_th=0.0, t_max=t_max, n_times=n_times, graph_seed=seed,
        )
        for kind in geometries
    }
    manybody_matched["baseline_3mode"] = manybody_convergence["m1_nph4"]

    manybody_thermal = {
        kind: solve_open_manybody_case(
            kind, side, omega_e, omega_n, g_en, kappa_ref, target_omega_p, g_e, g_n,
            n_modes=mb_n_modes, n_ph_max=mb_n_ph, gamma_ph=gamma_ph_def, gamma_phi=gamma_phi_def,
            n_th=float(cfg["n_th_warm"]), t_max=t_max, n_times=n_times, graph_seed=seed,
        )
        for kind in ("line", "torus")
    }

    return {
        "ablations": {
            name: {k: v for k, v in res.items() if k not in ("p_e_series", "coherence_series")}
            for name, res in ablations.items()
        },
        "damping_sweep": damping_sweep,
        "disorder_ensembles": disorder_ensembles,
        "narrow_band_disorder": narrow_band_disorder,
        "manybody_convergence": manybody_convergence,
        "manybody_matched": manybody_matched,
        "manybody_thermal": manybody_thermal,
    }
