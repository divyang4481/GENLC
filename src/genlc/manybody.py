"""Many-body spin-phonon model in truncated Krylov-Fock space (G04).

Nonradioactive two-qubit (electron + nuclear spin) + multi-mode quantized phonon
Hamiltonian extending G03 beyond the single-excitation subspace.
"""
from itertools import product
import numpy as np
from genlc.coupling import _mode_profile, _solve_pinning_for_centroid, lattice_modes
from genlc.geometry import neighbor_at_distance, site_index


def _orthonormal_krylov_basis(
    omega_modes: np.ndarray,
    g_ep: np.ndarray,
    g_np: np.ndarray,
    n_modes: int,
) -> np.ndarray:
    """Build an orthonormal M-mode Krylov basis spanning {g_ep, g_np} and leading Omega powers."""
    n = len(omega_modes)
    if not (1 <= n_modes <= n):
        raise ValueError(f"n_modes={n_modes} must be in [1, {n}]")
    basis: list[np.ndarray] = []

    def add_vec(vec: np.ndarray) -> bool:
        w = vec.astype(float).copy()
        for _ in range(2):
            for q in basis:
                w -= float(np.dot(q, w)) * q
        norm = float(np.linalg.norm(w))
        if norm > 1e-11:
            basis.append(w / norm)
            return True
        return False

    add_vec(g_ep)
    if len(basis) < n_modes:
        add_vec(g_np)
    idx = 0
    while len(basis) < n_modes and idx < len(basis):
        add_vec(omega_modes * basis[idx])
        idx += 1
    # Pad with canonical basis vectors if Krylov space closed early (e.g. flat band)
    for k in range(n):
        if len(basis) >= n_modes:
            break
        e_k = np.zeros(n, dtype=float)
        e_k[k] = 1.0
        add_vec(e_k)
    return np.column_stack(basis[:n_modes])


def _fock_basis(n_modes: int, n_ph_max: int) -> tuple[list[tuple[int, ...]], dict[tuple[int, ...], int]]:
    """Enumerate all multi-mode Fock states with total phonon number <= n_ph_max."""
    states = [
        occ for occ in product(range(n_ph_max + 1), repeat=n_modes) if sum(occ) <= n_ph_max
    ]
    return states, {occ: i for i, occ in enumerate(states)}


def _phonon_operators(n_modes: int, n_ph_max: int) -> tuple[list[np.ndarray], np.ndarray, list[tuple[int, ...]]]:
    """Return annihilation matrices b_m and total number operator N_ph on the truncated Fock basis."""
    states, idx_map = _fock_basis(n_modes, n_ph_max)
    dim_ph = len(states)
    b_ops = [np.zeros((dim_ph, dim_ph), dtype=float) for _ in range(n_modes)]
    n_tot = np.zeros(dim_ph, dtype=float)
    for j, occ in enumerate(states):
        n_tot[j] = float(sum(occ))
        for m in range(n_modes):
            if occ[m] > 0:
                lowered = list(occ)
                lowered[m] -= 1
                i = idx_map[tuple(lowered)]
                b_ops[m][i, j] = np.sqrt(float(occ[m]))
    return b_ops, np.diag(n_tot), states


def build_manybody_hamiltonian(
    omega_e: float,
    omega_n: float,
    g_en: float,
    omega_rc: np.ndarray,
    g_ep_rc: np.ndarray,
    g_np_rc: np.ndarray,
    n_ph_max: int,
    rwa: bool = False,
) -> tuple[np.ndarray, dict]:
    """Assemble the (4 * dim_ph) x (4 * dim_ph) real symmetric many-body Hamiltonian."""
    n_modes = len(omega_rc)
    b_ops, n_tot_ph, fock_states = _phonon_operators(n_modes, n_ph_max)
    dim_ph = len(fock_states)
    eye_ph = np.eye(dim_ph, dtype=float)
    eye_2 = np.eye(2, dtype=float)
    eye_spin = np.eye(4, dtype=float)

    n_op = np.array([[0.0, 0.0], [0.0, 1.0]])
    sp = np.array([[0.0, 0.0], [1.0, 0.0]])  # |1><0|
    sm = sp.T                                # |0><1|
    sx = sp + sm

    n_e = np.kron(n_op, eye_2)
    n_n = np.kron(eye_2, n_op)
    sp_e, sm_e, sx_e = np.kron(sp, eye_2), np.kron(sm, eye_2), np.kron(sx, eye_2)
    sp_n, sm_n, sx_n = np.kron(eye_2, sp), np.kron(eye_2, sm), np.kron(eye_2, sx)
    ex_en = np.kron(sp, sm) + np.kron(sm, sp)

    h = np.kron(omega_e * n_e + omega_n * n_n + g_en * ex_en, eye_ph)

    h_ph = np.zeros((dim_ph, dim_ph), dtype=float)
    for m in range(n_modes):
        for mp in range(n_modes):
            if abs(omega_rc[m, mp]) > 0.0:
                h_ph += float(omega_rc[m, mp]) * (b_ops[m].T @ b_ops[mp])
    h += np.kron(eye_spin, h_ph)

    for m in range(n_modes):
        ge_m = float(g_ep_rc[m])
        gn_m = float(g_np_rc[m])
        bm = b_ops[m]
        bmp = bm.T
        if rwa:
            if abs(ge_m) > 0.0:
                h += ge_m * (np.kron(sp_e, bm) + np.kron(sm_e, bmp))
            if abs(gn_m) > 0.0:
                h += gn_m * (np.kron(sp_n, bm) + np.kron(sm_n, bmp))
        else:
            x_m = bm + bmp
            if abs(ge_m) > 0.0:
                h += ge_m * np.kron(sx_e, x_m)
            if abs(gn_m) > 0.0:
                h += gn_m * np.kron(sx_n, x_m)

    meta = {
        "dim_ph": dim_ph,
        "dim_total": 4 * dim_ph,
        "n_tot_ph": n_tot_ph,
        "fock_states": fock_states,
        "n_modes": n_modes,
        "n_ph_max": n_ph_max,
    }
    return h, meta


def _von_neumann_entropy(rho: np.ndarray) -> float:
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log2(evals)))


def concurrence_two_qubit(rho_en: np.ndarray) -> float:
    """Compute exact Wootters concurrence C(rho_en) in [0, 1] for a 4x4 two-qubit density matrix."""
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    yy = np.kron(sy, sy)
    r_mat = rho_en @ yy @ rho_en.conj() @ yy
    eigs = np.sqrt(np.maximum(0.0, np.real(np.linalg.eigvals(r_mat))))
    eigs = np.sort(eigs)[::-1]
    return float(max(0.0, eigs[0] - eigs[1] - eigs[2] - eigs[3]))


def state_entanglement_metrics(psi: np.ndarray, dim_ph: int) -> dict:
    """Compute exact bipartite concurrence C(rho_en) and entanglement entropies S(rho_en), S(rho_e)."""
    psi_mat = psi.reshape(4, dim_ph)
    rho_en = psi_mat @ psi_mat.conj().T
    rho_4d = rho_en.reshape(2, 2, 2, 2)
    rho_e = np.trace(rho_4d, axis1=1, axis2=3)
    return {
        "concurrence": concurrence_two_qubit(rho_en),
        "s_en_bits": _von_neumann_entropy(rho_en),
        "s_e_bits": _von_neumann_entropy(rho_e),
        "trace_error": float(abs(np.trace(rho_en) - 1.0)),
    }


def solve_manybody_case(
    kind: str,
    side: int,
    omega_e: float,
    omega_n: float,
    g_en: float,
    kappa_ref: float,
    target_omega_p: float,
    target_g_e: float,
    target_g_n: float,
    n_modes: int = 3,
    n_ph_max: int = 4,
    rwa: bool = False,
    site_distance: int = 0,
    t_max: float = 30.0,
    n_times: int = 121,
    match_trace: bool = True,
    seed: int = 42,
) -> dict:
    """Run exact Krylov-Fock diagonalization and 2-excitation quench for a matched lattice case."""
    base = lattice_modes(kind, side, omega_pin=1.0, kappa=kappa_ref, seed=seed)
    kappa = kappa_ref * (2.0 / base["mean_degree"]) if match_trace else kappa_ref
    site_e = site_index(kind, side, role="interior")
    site_n = neighbor_at_distance(kind, side, start=site_e, dist=site_distance, seed=seed)
    omega_pin = _solve_pinning_for_centroid(
        kind, side, kappa=kappa, site=site_e, kernel="displacement", target_omega_p=target_omega_p, seed=seed
    )
    modes = lattice_modes(kind, side, omega_pin=omega_pin, kappa=kappa, seed=seed)

    prof_e = _mode_profile(modes, site=site_e, omega_pin=omega_pin, kernel="displacement")
    prof_n = _mode_profile(modes, site=site_n, omega_pin=omega_pin, kernel="displacement")
    c_e = prof_e / float(np.linalg.norm(prof_e))
    c_n = prof_n / float(np.linalg.norm(prof_n))
    mode_overlap = float(np.dot(c_e, c_n))

    g_ep = (target_g_e / float(np.linalg.norm(prof_e))) * prof_e
    g_np = (target_g_n / float(np.linalg.norm(prof_n))) * prof_n

    q_mat = _orthonormal_krylov_basis(modes["omega"], g_ep, g_np, n_modes=n_modes)
    omega_rc = q_mat.T @ np.diag(modes["omega"]) @ q_mat
    omega_rc = 0.5 * (omega_rc + omega_rc.T)
    g_ep_rc = q_mat.T @ g_ep
    g_np_rc = q_mat.T @ g_np

    h, meta = build_manybody_hamiltonian(
        omega_e, omega_n, g_en, omega_rc, g_ep_rc, g_np_rc, n_ph_max=n_ph_max, rwa=rwa
    )
    vals, vecs = np.linalg.eigh(h)
    dim_ph = meta["dim_ph"]

    gs_psi = vecs[:, 0]
    gs_metrics = state_entanglement_metrics(gs_psi, dim_ph)
    n_ph_gs = float(np.sum(np.abs(gs_psi.reshape(4, dim_ph)) ** 2 @ np.diag(meta["n_tot_ph"])))

    # 2-excitation initial state |1_e, 1_n, vac_ph> = spin index 3, phonon index 0
    psi0 = np.zeros(meta["dim_total"], dtype=complex)
    psi0[3 * dim_ph] = 1.0
    coeffs = vecs.T @ psi0
    times = np.linspace(0.0, t_max, n_times)
    phases = np.exp(-1j * np.outer(vals, times))
    psi_t = vecs @ (coeffs[:, None] * phases)

    c_series = []
    s_en_series = []
    max_trace_err = gs_metrics["trace_error"]
    for ti in range(n_times):
        m_t = state_entanglement_metrics(psi_t[:, ti], dim_ph)
        c_series.append(m_t["concurrence"])
        s_en_series.append(m_t["s_en_bits"])
        max_trace_err = max(max_trace_err, m_t["trace_error"])

    return {
        "geometry": kind,
        "side": int(side),
        "rwa": bool(rwa),
        "n_modes": int(n_modes),
        "n_ph_max": int(n_ph_max),
        "dim_total": int(meta["dim_total"]),
        "site_e": int(site_e),
        "site_n": int(site_n),
        "site_distance": int(site_distance),
        "mode_overlap_ce_cn": mode_overlap,
        "g_e_eff": float(np.linalg.norm(g_ep)),
        "g_n_eff": float(np.linalg.norm(g_np)),
        "e_gs": float(vals[0]),
        "n_ph_gs": n_ph_gs,
        "c_gs": gs_metrics["concurrence"],
        "s_en_gs": gs_metrics["s_en_bits"],
        "s_e_gs": gs_metrics["s_e_bits"],
        "c_quench_max": float(max(c_series)),
        "c_quench_mean": float(np.mean(c_series)),
        "s_en_quench_max": float(max(s_en_series)),
        "hermiticity_error": float(np.linalg.norm(h - h.T)),
        "residual": float(np.linalg.norm(h @ vecs - vecs * vals)),
        "max_trace_error": float(max_trace_err),
    }


def run_g04_suite(cfg: dict) -> dict:
    """Execute G04 convergence checks, subsystem ablations, and matched topology controls."""
    side = int(cfg["grid_side"])
    seed = int(cfg["seed"])
    omega_e = float(cfg["omega_e"])
    omega_n = float(cfg["omega_n"])
    g_en = float(cfg["g_en"])
    kappa_0 = float(cfg["kappa_0"])
    target_omega_p = float(cfg["target_omega_p"])
    g_e = float(cfg["g_e"])
    g_n = float(cfg["g_n"])
    g_n_sym = float(cfg["g_n_symmetric"])
    geometries = list(cfg["geometries"])
    n_modes_def = int(cfg["default_n_modes"])
    n_ph_def = int(cfg["default_n_ph_max"])

    # 1. Convergence sweeps on square interior (Fock cutoff and Krylov mode count)
    fock_convergence = {
        str(n_ph): solve_manybody_case(
            "square", side, omega_e, omega_n, g_en, kappa_0, target_omega_p, g_e, g_n,
            n_modes=n_modes_def, n_ph_max=int(n_ph), rwa=False, site_distance=0, seed=seed,
        )
        for n_ph in cfg["n_ph_sweep"]
    }
    mode_convergence = {
        str(m): solve_manybody_case(
            "square", side, omega_e, omega_n, g_en, kappa_0, target_omega_p, g_e, g_n,
            n_modes=int(m), n_ph_max=n_ph_def, rwa=False, site_distance=0, seed=seed,
        )
        for m in cfg["n_modes_sweep"]
    }

    # 2. Subsystem ablations on square interior
    ablations = {
        "full": solve_manybody_case(
            "square", side, omega_e, omega_n, g_en, kappa_0, target_omega_p, g_e, g_n,
            n_modes=n_modes_def, n_ph_max=n_ph_def, rwa=False, site_distance=0, seed=seed,
        ),
        "uncoupled": solve_manybody_case(
            "square", side, omega_e, omega_n, 0.0, kappa_0, target_omega_p, 0.0, 0.0,
            n_modes=n_modes_def, n_ph_max=n_ph_def, rwa=False, site_distance=0, seed=seed,
        ),
        "ep_only": solve_manybody_case(
            "square", side, omega_e, omega_n, 0.0, kappa_0, target_omega_p, g_e, 0.0,
            n_modes=n_modes_def, n_ph_max=n_ph_def, rwa=False, site_distance=0, seed=seed,
        ),
        "en_only": solve_manybody_case(
            "square", side, omega_e, omega_n, g_en, kappa_0, target_omega_p, 0.0, 0.0,
            n_modes=n_modes_def, n_ph_max=n_ph_def, rwa=False, site_distance=0, seed=seed,
        ),
        "phonon_mediated_only": solve_manybody_case(
            "square", side, omega_e, omega_n, 0.0, kappa_0, target_omega_p, g_e, g_n_sym,
            n_modes=n_modes_def, n_ph_max=n_ph_def, rwa=False, site_distance=0, seed=seed,
        ),
    }

    # 3. Matched co-located (d=0) comparison across all geometries + 3-mode (M=1) baseline
    colocated_rabi = {
        kind: solve_manybody_case(
            kind, side, omega_e, omega_n, g_en, kappa_0, target_omega_p, g_e, g_n,
            n_modes=n_modes_def, n_ph_max=n_ph_def, rwa=False, site_distance=0, seed=seed,
        )
        for kind in geometries
    }
    colocated_rwa = {
        kind: solve_manybody_case(
            kind, side, omega_e, omega_n, 0.0, kappa_0, target_omega_p, g_e, g_n_sym,
            n_modes=n_modes_def, n_ph_max=n_ph_def, rwa=True, site_distance=0, seed=seed,
        )
        for kind in geometries
    }
    baseline_3mode_rabi = solve_manybody_case(
        "square", side, omega_e, omega_n, g_en, kappa_0, target_omega_p, g_e, g_n,
        n_modes=1, n_ph_max=n_ph_def, rwa=False, site_distance=0, seed=seed,
    )

    # 4. Spatially separated (d=1, d=2), purely phonon-mediated (g_en=0, symmetric g_e=g_n=0.40)
    kappa_sep = float(cfg.get("kappa_separated", kappa_0))
    n_modes_sep = int(cfg.get("separated_n_modes", n_modes_def))
    separated_mode_convergence = {
        str(m): solve_manybody_case(
            "torus", side, omega_e, omega_n, 0.0, kappa_sep, target_omega_p, g_e, g_n_sym,
            n_modes=int(m), n_ph_max=n_ph_def, rwa=False, site_distance=1, seed=seed,
        )
        for m in cfg.get("separated_n_modes_sweep", [3, 4, 5])
    }
    separated_d1 = {
        kind: solve_manybody_case(
            kind, side, omega_e, omega_n, 0.0, kappa_sep, target_omega_p, g_e, g_n_sym,
            n_modes=n_modes_sep, n_ph_max=n_ph_def, rwa=False, site_distance=1, seed=seed,
        )
        for kind in geometries
    }
    separated_d2 = {
        kind: solve_manybody_case(
            kind, side, omega_e, omega_n, 0.0, kappa_sep, target_omega_p, g_e, g_n_sym,
            n_modes=n_modes_sep, n_ph_max=n_ph_def, rwa=False, site_distance=2, seed=seed,
        )
        for kind in geometries
    }

    return {
        "fock_convergence": fock_convergence,
        "mode_convergence": mode_convergence,
        "separated_mode_convergence": separated_mode_convergence,
        "ablations": ablations,
        "colocated_rabi": colocated_rabi,
        "colocated_rwa": colocated_rwa,
        "baseline_3mode_rabi": baseline_3mode_rabi,
        "separated_d1": separated_d1,
        "separated_d2": separated_d2,
    }
