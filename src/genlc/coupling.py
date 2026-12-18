"""Geometry-dependent spin-lattice coupling and 3-mode effective reduction (G03).

Single-excitation nonradioactive effective model linking discrete lattice Laplacians
(genlc.geometry) to the three-mode e-n-p Hamiltonian (genlc.hybrid).
"""
import numpy as np
from genlc.geometry import adjacency, laplacian, site_index
from genlc.hybrid import eigenmodes


def lattice_modes(kind: str, side: int, omega_pin: float, kappa: float, seed: int = 42) -> dict:
    """Compute Laplacian normal modes and positive phonon frequencies sqrt(omega_pin^2 + kappa*lambda_k)."""
    if omega_pin <= 0 or not np.isfinite(omega_pin):
        raise ValueError("omega_pin must be positive and finite")
    if kappa < 0 or not np.isfinite(kappa):
        raise ValueError("kappa must be non-negative and finite")
    a = adjacency(kind, side, seed=seed)
    degrees = a.sum(axis=1)
    l_mat = laplacian(a)
    evals, evecs = np.linalg.eigh(l_mat)
    # Clamp numerical zero on the uniform Goldstone mode to exact 0.0
    evals = np.where(np.abs(evals) < 1e-12, 0.0, evals)
    omega = np.sqrt(omega_pin ** 2 + kappa * evals)
    return {
        "evals": evals,
        "evecs": evecs,
        "omega": omega,
        "degrees": degrees,
        "mean_degree": float(degrees.mean()),
        "nodes": int(len(a)),
    }


def _mode_profile(modes: dict, site: int, omega_pin: float, kernel: str) -> np.ndarray:
    """Compute unnormalized mode projection weights for displacement or local strain coupling."""
    evals = modes["evals"]
    evecs = modes["evecs"]
    omega = modes["omega"]
    n = modes["nodes"]
    if not (0 <= site < n):
        raise ValueError(f"site index {site} out of range [0, {n})")
    zpf_scale = np.sqrt(omega_pin / omega)
    if kernel == "displacement":
        return evecs[site, :] * zpf_scale
    if kernel == "strain":
        deg = float(modes["degrees"][site])
        if deg <= 0:
            raise ValueError("Isolated site has zero degree; strain coupling undefined")
        return (evals * evecs[site, :] / np.sqrt(deg * (deg + 1.0))) * zpf_scale
    raise ValueError(f"Unsupported coupling kernel: {kernel}")


def mode_couplings(
    modes: dict,
    site: int,
    omega_pin: float,
    g_e_loc: float,
    g_n_loc: float,
    kernel: str = "displacement",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (g_ep, g_np, c_hat) where c_hat is the normalized bright phonon reaction mode."""
    profile = _mode_profile(modes, site, omega_pin, kernel)
    norm = float(np.linalg.norm(profile))
    if norm <= 0:
        raise ValueError("Mode coupling profile has zero norm")
    c_hat = profile / norm
    return g_e_loc * profile, g_n_loc * profile, c_hat


def full_hamiltonian(
    omega_e: float,
    omega_n: float,
    g_en: float,
    omega_modes: np.ndarray,
    g_ep: np.ndarray,
    g_np: np.ndarray,
) -> np.ndarray:
    """Assemble the real symmetric (2+N)x(2+N) single-excitation Hamiltonian."""
    omega_modes = np.asarray(omega_modes, dtype=float)
    g_ep = np.asarray(g_ep, dtype=float)
    g_np = np.asarray(g_np, dtype=float)
    n = len(omega_modes)
    if g_ep.shape != (n,) or g_np.shape != (n,):
        raise ValueError("g_ep and g_np must match length of omega_modes")
    vals = np.array([omega_e, omega_n, g_en], dtype=float)
    if not (np.isfinite(vals).all() and np.isfinite(omega_modes).all()
            and np.isfinite(g_ep).all() and np.isfinite(g_np).all()):
        raise ValueError("Hamiltonian parameters must be finite")
    h = np.zeros((2 + n, 2 + n), dtype=float)
    h[0, 0] = omega_e
    h[1, 1] = omega_n
    h[0, 1] = h[1, 0] = g_en
    h[0, 2:] = h[2:, 0] = g_ep
    h[1, 2:] = h[2:, 1] = g_np
    h[2:, 2:] = np.diag(omega_modes)
    return h


def effective_three_mode(
    omega_e: float,
    omega_n: float,
    g_en: float,
    omega_modes: np.ndarray,
    g_ep: np.ndarray,
    g_np: np.ndarray,
    c_hat: np.ndarray,
) -> dict:
    """Project H_{2+N} onto {e, n, p_bright} and call genlc.hybrid.eigenmodes."""
    c_hat = np.asarray(c_hat, dtype=float)
    c_sq = c_hat ** 2
    g_e_eff = float(np.linalg.norm(g_ep))
    g_n_eff = float(np.linalg.norm(g_np))
    omega_p_eff = float(np.sum(c_sq * omega_modes))
    var = float(np.sum(c_sq * (omega_modes - omega_p_eff) ** 2))
    sigma_bath = float(np.sqrt(max(0.0, var)))
    eff = eigenmodes([omega_e, omega_n, omega_p_eff], [g_en, g_e_eff, g_n_eff])
    return {
        "omega_p_eff": omega_p_eff,
        "g_e_eff": g_e_eff,
        "g_n_eff": g_n_eff,
        "sigma_bath": sigma_bath,
        "c_norm_error": float(abs(np.sum(c_sq) - 1.0)),
        "eigenvalues": eff["eigenvalues"],
        "max_p3": float(max(eff["p3"])),
        "p3": eff["p3"],
        "residual": eff["residual"],
        "orthogonality_error": eff["orthogonality_error"],
    }


def dispersive_sw_shift(
    omega_e: float,
    omega_n: float,
    omega_modes: np.ndarray,
    g_ep: np.ndarray,
    g_np: np.ndarray,
) -> float:
    """Second-order Schrieffer-Wolff phonon-mediated e-n coupling shift."""
    de = omega_modes - omega_e
    dn = omega_modes - omega_n
    if np.any(np.abs(de) < 1e-12) or np.any(np.abs(dn) < 1e-12):
        raise ValueError("Resonant phonon mode encountered in dispersive SW formula")
    return float(-0.5 * np.sum(g_ep * g_np * (1.0 / de + 1.0 / dn)))


def _exact_spin_shift(vecs: np.ndarray, vals: np.ndarray, g_en_0: float) -> float | None:
    """Extract exact Kato/Bloch 2x2 effective e-n coupling shift from the two spin-dominated states."""
    spin_weight = vecs[0, :] ** 2 + vecs[1, :] ** 2
    idx = np.argsort(spin_weight)[-2:]
    idx = idx[np.argsort(vals[idx])]
    v_spin = vecs[:2, idx]  # shape (2, 2)
    gram = v_spin.T @ v_spin
    g_vals, g_vecs = np.linalg.eigh(gram)
    if g_vals.min() <= 1e-12:
        return None
    inv_sqrt = g_vecs @ np.diag(1.0 / np.sqrt(g_vals)) @ g_vecs.T
    u_spin = v_spin @ inv_sqrt
    h_spin_eff = u_spin @ np.diag(vals[idx]) @ u_spin.T
    return float(h_spin_eff[0, 1] - g_en_0)


def solve_coupling_case(
    kind: str,
    side: int,
    omega_e: float,
    omega_n: float,
    g_en: float,
    omega_pin: float,
    kappa: float,
    g_e_loc: float,
    g_n_loc: float,
    kernel: str = "displacement",
    role: str = "interior",
    seed: int = 42,
) -> dict:
    """Solve both H_{2+N} and its H_{3,eff} projection for a single geometry/coupling case."""
    modes = lattice_modes(kind, side, omega_pin=omega_pin, kappa=kappa, seed=seed)
    site = site_index(kind, side, role=role)
    g_ep, g_np, c_hat = mode_couplings(
        modes, site=site, omega_pin=omega_pin, g_e_loc=g_e_loc, g_n_loc=g_n_loc, kernel=kernel
    )
    h = full_hamiltonian(omega_e, omega_n, g_en, modes["omega"], g_ep, g_np)
    vals, vecs = np.linalg.eigh(h)
    weights = np.abs(vecs.T) ** 2
    p_e = weights[:, 0]
    p_n = weights[:, 1]
    p_ph = weights[:, 2:].sum(axis=1)
    p3_full = 27.0 * p_e * p_n * p_ph

    eff = effective_three_mode(omega_e, omega_n, g_en, modes["omega"], g_ep, g_np, c_hat)

    # Identify top-3 eigenstates overlapping the bright subspace {e, n, p_bright}
    bright_proj = vecs[2:, :].T @ c_hat
    w_3sub = p_e + p_n + bright_proj ** 2
    top3_idx = np.sort(np.argsort(w_3sub)[-3:])
    eigs_3sub_full = vals[top3_idx]
    eigs_3eff = np.sort(np.asarray(eff["eigenvalues"]))
    bright_eig_max_diff = float(np.max(np.abs(eigs_3eff - eigs_3sub_full)))

    min_detuning = float(min(np.min(np.abs(modes["omega"] - omega_e)), np.min(np.abs(modes["omega"] - omega_n))))
    is_dispersive = eff["g_e_eff"] == 0.0 or min_detuning > 2.0 * eff["g_e_eff"]
    delta_g_sw = dispersive_sw_shift(omega_e, omega_n, modes["omega"], g_ep, g_np) if is_dispersive else None
    delta_g_exact = _exact_spin_shift(vecs, vals, g_en) if is_dispersive else None

    return {
        "geometry": kind,
        "side": int(side),
        "nodes": modes["nodes"],
        "role": role,
        "site": int(site),
        "site_degree": float(modes["degrees"][site]),
        "mean_degree": modes["mean_degree"],
        "kernel": kernel,
        "omega_pin": float(omega_pin),
        "kappa": float(kappa),
        "omega_min": float(modes["omega"].min()),
        "omega_max": float(modes["omega"].max()),
        "omega_bandwidth": float(modes["omega"].max() - modes["omega"].min()),
        "omega_p_eff": eff["omega_p_eff"],
        "g_e_eff": eff["g_e_eff"],
        "g_n_eff": eff["g_n_eff"],
        "sigma_bath": eff["sigma_bath"],
        "sigma_over_ge": float(eff["sigma_bath"] / eff["g_e_eff"]) if eff["g_e_eff"] > 0 else 0.0,
        "max_p3_full": float(np.max(p3_full)),
        "max_p3_3eff": eff["max_p3"],
        "p3_mapping_diff": float(abs(eff["max_p3"] - float(np.max(p3_full)))),
        "bright_eig_max_diff": bright_eig_max_diff,
        "min_detuning": min_detuning,
        "delta_g_en_sw": delta_g_sw,
        "delta_g_en_exact": delta_g_exact,
        "g_ep_zero_mode": float(abs(g_ep[0])),
        "hermiticity_error": float(np.linalg.norm(h - h.T)),
        "residual": float(np.linalg.norm(h @ vecs - vecs * vals)),
        "orthogonality_error": float(np.linalg.norm(vecs.T @ vecs - np.eye(len(h)))),
        "c_norm_error": eff["c_norm_error"],
    }


def _solve_pinning_for_centroid(
    kind: str,
    side: int,
    kappa: float,
    site: int,
    kernel: str,
    target_omega_p: float,
    seed: int = 42,
) -> float:
    """Bisect omega_pin > 0 so effective bright-mode frequency matches target_omega_p."""
    def eval_centroid(pin: float) -> float:
        modes = lattice_modes(kind, side, omega_pin=pin, kappa=kappa, seed=seed)
        _, _, c_hat = mode_couplings(modes, site=site, omega_pin=pin, g_e_loc=1.0, g_n_loc=1.0, kernel=kernel)
        return float(np.sum((c_hat ** 2) * modes["omega"]))

    lo, hi = 1e-4, max(10.0, 2.0 * target_omega_p)
    if eval_centroid(lo) > target_omega_p:
        raise ValueError(
            f"Target omega_p_eff={target_omega_p} below zero-pinning floor {eval_centroid(lo):.6f} for {kind}"
        )
    while eval_centroid(hi) < target_omega_p:
        hi *= 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if eval_centroid(mid) < target_omega_p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_matched_case(
    kind: str,
    side: int,
    omega_e: float,
    omega_n: float,
    g_en: float,
    kappa_ref: float,
    target_omega_p: float,
    target_g_e: float,
    target_g_n: float,
    kernel: str = "displacement",
    role: str = "interior",
    match_trace: bool = True,
    seed: int = 42,
) -> dict:
    """Solve case under C1/C2 controls: matched trace (optional), matched omega_p_eff, matched (G_e, G_n)."""
    base_modes = lattice_modes(kind, side, omega_pin=1.0, kappa=kappa_ref, seed=seed)
    kappa = kappa_ref * (2.0 / base_modes["mean_degree"]) if match_trace else kappa_ref
    site = site_index(kind, side, role=role)
    omega_pin = _solve_pinning_for_centroid(
        kind, side, kappa=kappa, site=site, kernel=kernel, target_omega_p=target_omega_p, seed=seed
    )
    modes = lattice_modes(kind, side, omega_pin=omega_pin, kappa=kappa, seed=seed)
    profile = _mode_profile(modes, site=site, omega_pin=omega_pin, kernel=kernel)
    p_norm = float(np.linalg.norm(profile))
    g_e_loc = target_g_e / p_norm
    g_n_loc = target_g_n / p_norm
    return solve_coupling_case(
        kind=kind,
        side=side,
        omega_e=omega_e,
        omega_n=omega_n,
        g_en=g_en,
        omega_pin=omega_pin,
        kappa=kappa,
        g_e_loc=g_e_loc,
        g_n_loc=g_n_loc,
        kernel=kernel,
        role=role,
        seed=seed,
    )


def run_g03_suite(cfg: dict) -> dict:
    """Execute the full G03 control, ablation, and regime-sweep experiment suite."""
    side = int(cfg["grid_side"])
    seed = int(cfg["seed"])
    omega_e = float(cfg["omega_e"])
    omega_n = float(cfg["omega_n"])
    g_en = float(cfg["g_en"])
    omega_pin = float(cfg["omega_pin"])
    kappa_0 = float(cfg["kappa_0"])
    g_e_loc = float(cfg["g_e_loc"])
    g_n_loc = float(cfg["g_n_loc"])
    target_omega_p = float(cfg["target_omega_p"])
    geometries = list(cfg["geometries"])
    kernels = list(cfg["kernels"])

    arm_u = {}
    arm_c1 = {}
    arm_c2_c3 = {}
    for kernel in kernels:
        arm_u[kernel] = {}
        arm_c1[kernel] = {}
        arm_c2_c3[kernel] = {}
        for kind in geometries:
            arm_u[kernel][kind] = solve_coupling_case(
                kind, side, omega_e, omega_n, g_en, omega_pin, kappa_0, g_e_loc, g_n_loc,
                kernel=kernel, role="interior", seed=seed,
            )
            mean_deg = arm_u[kernel][kind]["mean_degree"]
            kappa_c1 = kappa_0 * (2.0 / mean_deg)
            arm_c1[kernel][kind] = solve_coupling_case(
                kind, side, omega_e, omega_n, g_en, omega_pin, kappa_c1, g_e_loc, g_n_loc,
                kernel=kernel, role="interior", seed=seed,
            )
            arm_c2_c3[kernel][kind] = solve_matched_case(
                kind, side, omega_e, omega_n, g_en, kappa_ref=kappa_0,
                target_omega_p=target_omega_p, target_g_e=g_e_loc, target_g_n=g_n_loc,
                kernel=kernel, role="interior", match_trace=True, seed=seed,
            )

    # Site-role embedding controls on open square (corner d=2, edge d=3, interior d=4)
    square_roles = {}
    for role in ("corner", "edge", "interior"):
        square_roles[role] = {
            "unmatched": {
                kernel: solve_coupling_case(
                    "square", side, omega_e, omega_n, g_en, omega_pin, kappa_0, g_e_loc, g_n_loc,
                    kernel=kernel, role=role, seed=seed,
                )
                for kernel in kernels
            },
            "matched": {
                kernel: solve_matched_case(
                    "square", side, omega_e, omega_n, g_en, kappa_ref=kappa_0,
                    target_omega_p=target_omega_p, target_g_e=g_e_loc, target_g_n=g_n_loc,
                    kernel=kernel, role=role, match_trace=True, seed=seed,
                )
                for kernel in kernels
            },
        }

    # Arm C4: flat-band, uncoupled, ep_only, en_only ablations on square interior
    arm_c4 = {
        "flat_band": solve_coupling_case(
            "square", side, omega_e, omega_n, g_en, target_omega_p, 0.0, g_e_loc, g_n_loc,
            kernel="displacement", role="interior", seed=seed,
        ),
        "uncoupled": solve_coupling_case(
            "square", side, omega_e, omega_n, 0.0, omega_pin, kappa_0, 0.0, 0.0,
            kernel="displacement", role="interior", seed=seed,
        ),
        "ep_only": solve_coupling_case(
            "square", side, omega_e, omega_n, 0.0, omega_pin, kappa_0, g_e_loc, 0.0,
            kernel="displacement", role="interior", seed=seed,
        ),
        "en_only": solve_coupling_case(
            "square", side, omega_e, omega_n, g_en, omega_pin, kappa_0, 0.0, 0.0,
            kernel="displacement", role="interior", seed=seed,
        ),
    }

    # Stiffness / bath-dispersion sweep for 3-mode mapping validity vs breakdown
    stiffness_sweep = {}
    for k_val in cfg["kappa_sweep"]:
        stiffness_sweep[str(k_val)] = {
            kernel: solve_coupling_case(
                "square", side, omega_e, omega_n, g_en, omega_pin, float(k_val), g_e_loc, g_n_loc,
                kernel=kernel, role="interior", seed=seed,
            )
            for kernel in kernels
        }

    # Dispersive SW validation sweep
    dispersive_sweep = {}
    for pin_val in cfg["dispersive_omega_pin_sweep"]:
        dispersive_sweep[str(pin_val)] = {
            kind: solve_coupling_case(
                kind, side, omega_e, omega_n, g_en, float(pin_val), kappa_0, g_e_loc, g_n_loc,
                kernel="displacement", role="interior", seed=seed,
            )
            for kind in ("ring", "square", "torus", "random_4reg")
        }

    # Finite-size scaling check (e.g. grid_side = 6 -> N = 36)
    scaling_side = int(cfg["scaling_side"])
    scaling_c2_c3 = {
        kind: solve_matched_case(
            kind, scaling_side, omega_e, omega_n, g_en, kappa_ref=kappa_0,
            target_omega_p=target_omega_p, target_g_e=g_e_loc, target_g_n=g_n_loc,
            kernel="displacement", role="interior", match_trace=True, seed=seed,
        )
        for kind in ("torus", "random_4reg")
    }

    return {
        "arm_u": arm_u,
        "arm_c1": arm_c1,
        "arm_c2_c3": arm_c2_c3,
        "square_roles": square_roles,
        "arm_c4": arm_c4,
        "stiffness_sweep": stiffness_sweep,
        "dispersive_sweep": dispersive_sweep,
        "scaling_c2_c3": scaling_c2_c3,
    }
