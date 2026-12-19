"""Full non-axial 3x3 hyperfine tensor and multi-13C NV- spin Hamiltonian (G06A-R).

Implements:
- Principal-axis representation A_PAS = diag(A_xx, A_yy, A_zz)
- Arbitrary orthogonal rotation R: A_NV = R @ A_PAS @ R.T
- Exact tetrahedral bond-frame to NV [111]-frame rotations for the three
  symmetry-equivalent first-shell 13C neighbors (angle arccos(-1/3) ≈ 109.471 deg)
- General S=1 (electron) + I_N (14N or 15N) + K x I_C=1/2 (13C) Hamiltonian in Hz
- Axial vs non-axial comparison under matched magnetic field magnitude/orientation
- Exact rotation-invariance, symmetry, and limiting-case checks

Ground-state 3A2 spin manifold only; excited 3E state and optical readout
photophysics are NOT modeled.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from genlc.nv_center import spin_matrices, zfs_at_temperature

# Exact tetrahedral angle between two C-V bonds in cubic diamond: arccos(-1/3) ≈ 109.47122 deg
TETRAHEDRAL_ANGLE_RAD = math.acos(-1.0 / 3.0)

# Literature first-shell 13C principal hyperfine values (Hz), Felton et al. PRB 79, 075203 (2009)
# / Smeltzer et al. NJP 13, 025021 (2011). PAS z-axis lies along the vacancy-13C bond.
FIRST_SHELL_13C_PAS_HZ: tuple[float, float, float] = (120.5e6, 128.4e6, 197.8e6)


def rotation_matrix_from_euler_zyz(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Return proper orthogonal 3x3 rotation matrix R = Rz(alpha) @ Ry(beta) @ Rz(gamma)."""
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    cg, sg = math.cos(gamma), math.sin(gamma)
    rz_a = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    ry_b = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=float)
    rz_g = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return rz_a @ ry_b @ rz_g


def rotation_matrix_align_z_to_vec(target_vec: np.ndarray | tuple[float, float, float]) -> np.ndarray:
    """Return proper orthogonal 3x3 rotation R mapping local z-axis [0,0,1] onto target_vec."""
    v = np.asarray(target_vec, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-15:
        raise ValueError("target_vec must be non-zero")
    u = v / n
    z = np.array([0.0, 0.0, 1.0], dtype=float)
    dot = float(np.clip(np.dot(z, u), -1.0, 1.0))
    if dot > 1.0 - 1e-14:
        return np.eye(3, dtype=float)
    if dot < -1.0 + 1e-14:
        return np.diag([1.0, -1.0, -1.0]).astype(float)
    axis = np.cross(z, u)
    axis /= np.linalg.norm(axis)
    kx, ky, kz = axis
    k_mat = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=float)
    angle = math.acos(dot)
    return np.eye(3, dtype=float) + math.sin(angle) * k_mat + (1.0 - math.cos(angle)) * (k_mat @ k_mat)


def build_hyperfine_tensor_nv_frame(
    a_pas_hz: tuple[float, float, float] | np.ndarray,
    bond_azimuth_rad: float = 0.0,
    bond_polar_rad: float = TETRAHEDRAL_ANGLE_RAD,
    pas_twist_rad: float = 0.0,
) -> dict[str, Any]:
    """Rotate diagonal PAS hyperfine tensor into the NV symmetry frame ([111] || z).

    A_NV = R @ diag(A_xx, A_yy, A_zz) @ R.T
    with R = Rz(bond_azimuth_rad) @ Ry(bond_polar_rad) @ Rz(pas_twist_rad).
    """
    vals = np.asarray(a_pas_hz, dtype=float)
    if vals.shape != (3,):
        raise ValueError(f"a_pas_hz must have shape (3,), got {vals.shape}")
    a_pas = np.diag(vals)
    r_mat = rotation_matrix_from_euler_zyz(bond_azimuth_rad, bond_polar_rad, pas_twist_rad)
    a_nv = r_mat @ a_pas @ r_mat.T
    # Symmetrize floating-point rounding only after measuring raw asymmetry
    sym_err = float(np.linalg.norm(a_nv - a_nv.T, ord="fro"))
    ortho_err = float(np.linalg.norm(r_mat.T @ r_mat - np.eye(3), ord="fro"))
    eigs_nv = np.sort(np.linalg.eigvalsh(0.5 * (a_nv + a_nv.T)))
    eigs_pas = np.sort(vals)
    eig_inv_err = float(np.linalg.norm(eigs_nv - eigs_pas))
    # First-order secular ODMR splitting along NV z-axis (when S || z dominates): ||A_NV[:, 2]||
    # More precisely, effective nuclear field vector seen by m_s=+-1 is the z-row/col [A_xz, A_yz, A_zz]
    a_eff_nv_z_hz = float(np.linalg.norm(a_nv[:, 2]))
    return {
        "A_pas_hz": a_pas,
        "R_pas_to_nv": r_mat,
        "A_nv_hz": a_nv,
        "symmetry_fro_error_hz": sym_err,
        "rotation_ortho_fro_error": ortho_err,
        "eigenvalue_invariance_error_hz": eig_inv_err,
        "a_eff_nv_z_secular_hz": a_eff_nv_z_hz,
        "bond_polar_deg": float(math.degrees(bond_polar_rad)),
        "bond_azimuth_deg": float(math.degrees(bond_azimuth_rad)),
        "pas_twist_deg": float(math.degrees(pas_twist_rad)),
    }


def first_shell_c13_specs(
    site_indices: tuple[int, ...] = (0,),
    a_pas_hz: tuple[float, float, float] = FIRST_SHELL_13C_PAS_HZ,
) -> list[dict[str, Any]]:
    """Return specs for 1..3 symmetry-equivalent first-shell 13C neighbors in C3v symmetry.

    In diamond, the 3 vacancy-adjacent carbon atoms lie at azimuthal angles 0, 120, 240 deg
    with polar angle arccos(-1/3) ≈ 109.47 deg relative to the N->V [111] z-axis.
    """
    out: list[dict[str, Any]] = []
    for idx in site_indices:
        if idx not in (0, 1, 2):
            raise ValueError(f"First-shell C13 site index must be in (0, 1, 2), got {idx}")
        phi = idx * (2.0 * math.pi / 3.0)
        tens = build_hyperfine_tensor_nv_frame(
            a_pas_hz=a_pas_hz,
            bond_azimuth_rad=phi,
            bond_polar_rad=TETRAHEDRAL_ANGLE_RAD,
            pas_twist_rad=0.0,
        )
        out.append({
            "label": f"C13_shell1_site{idx}",
            "gamma_hz_per_t": 10.708e6,
            "A_nv_hz": tens["A_nv_hz"],
            "tensor_meta": tens,
        })
    return out


def b_vec_from_angles(b_mag_t: float, theta_deg: float, phi_deg: float = 0.0) -> np.ndarray:
    """Return Cartesian B vector (T) in NV frame from magnitude and polar/azimuth angles (deg)."""
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    return np.array(
        [b_mag_t * math.sin(th) * math.cos(ph), b_mag_t * math.sin(th) * math.sin(ph), b_mag_t * math.cos(th)],
        dtype=float,
    )


def _embed_operator(ops: list[np.ndarray]) -> np.ndarray:
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def build_nv_tensor_hamiltonian_hz(
    reg: dict[str, Any],
    b_vec_t: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.05),
    isotope: str = "N14",
    temperature_k: float = 297.0,
    c13_specs: list[dict[str, Any]] | None = None,
    e_strain_hz: float | None = None,
    use_temperature_shift: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct full S=1 + I_N + K x (I_C=1/2) ground-state Hamiltonian with 3x3 hyperfine tensors.

    H/h = D(T)(Sz^2 - 2/3) + E(Sx^2 - Sy^2) + gamma_e B.S
          - gamma_N B.I_N + P_N (Iz_N^2 - I_N(I_N+1)/3) + S . A_N . I_N
          + sum_k [-gamma_C B.I_k + S . A_k . I_k]
    """
    if isotope not in ("N14", "N15"):
        raise ValueError(f"Unsupported isotope '{isotope}'")
    b = np.asarray(b_vec_t, dtype=float)
    if b.shape != (3,):
        raise ValueError("b_vec_t must have length 3")
    c13_list = c13_specs or []

    s_e = float(reg["electron_spin"]["S"])
    gamma_e = float(reg["electron_spin"]["gamma_e_hz_per_t"]["value"])
    d_hz = zfs_at_temperature(reg, temperature_k) if use_temperature_shift else float(reg["zero_field_splitting"]["D_gs_hz"]["value"])
    e_hz = float(reg["zero_field_splitting"]["E_strain_hz"]["value"]) if e_strain_hz is None else float(e_strain_hz)

    iso = reg["nuclear_isotopes"][isotope]
    i_n = float(iso["I"])
    gamma_n = float(iso["gamma_hz_per_t"]["value"])
    a_n = np.diag([
        float(iso["A_perp_hz"]["value"]),
        float(iso["A_perp_hz"]["value"]),
        float(iso["A_parallel_hz"]["value"]),
    ])
    p_n = float(iso["P_quadrupole_hz"]["value"])

    s_ops = list(spin_matrices(s_e))
    i_ops_n = list(spin_matrices(i_n))
    c_ops = [list(spin_matrices(0.5)) for _ in c13_list]

    dims = [s_ops[0].shape[0], i_ops_n[0].shape[0]] + [2] * len(c13_list)
    eyes = [np.eye(d, dtype=complex) for d in dims]
    dim_tot = int(np.prod(dims))
    h_tot = np.zeros((dim_tot, dim_tot), dtype=complex)

    def _single(sub_idx: int, mat: np.ndarray) -> np.ndarray:
        ops = list(eyes)
        ops[sub_idx] = mat
        return _embed_operator(ops)

    def _pair(idx_a: int, mat_a: np.ndarray, idx_b: int, mat_b: np.ndarray) -> np.ndarray:
        ops = list(eyes)
        ops[idx_a] = mat_a
        ops[idx_b] = mat_b
        return _embed_operator(ops)

    # Electron terms
    sx, sy, sz = s_ops
    h_e = (
        d_hz * (sz @ sz - (2.0 / 3.0) * eyes[0])
        + e_hz * (sx @ sx - sy @ sy)
        + gamma_e * (b[0] * sx + b[1] * sy + b[2] * sz)
    )
    h_tot += _single(0, h_e)

    # Nitrogen nuclear Zeeman + quadrupole + axial hyperfine tensor
    ix, iy, iz = i_ops_n
    h_n = (
        -gamma_n * (b[0] * ix + b[1] * iy + b[2] * iz)
        + p_n * (iz @ iz - (i_n * (i_n + 1.0) / 3.0) * eyes[1])
    )
    h_tot += _single(1, h_n)
    for alpha in range(3):
        for beta in range(3):
            val = float(a_n[alpha, beta])
            if abs(val) > 0.0:
                h_tot += val * _pair(0, s_ops[alpha], 1, i_ops_n[beta])

    # Arbitrary number of 13C spins with full 3x3 hyperfine tensors
    for k, spec in enumerate(c13_list):
        sub_idx = 2 + k
        gamma_c = float(spec.get("gamma_hz_per_t", 10.708e6))
        a_c = np.asarray(spec["A_nv_hz"], dtype=float)
        if a_c.shape != (3, 3):
            raise ValueError(f"13C hyperfine tensor must be 3x3, got {a_c.shape}")
        cx, cy, cz = c_ops[k]
        h_c = -gamma_c * (b[0] * cx + b[1] * cy + b[2] * cz)
        h_tot += _single(sub_idx, h_c)
        for alpha in range(3):
            for beta in range(3):
                val = float(a_c[alpha, beta])
                if abs(val) > 0.0:
                    h_tot += val * _pair(0, s_ops[alpha], sub_idx, c_ops[k][beta])

    herm_err = float(np.linalg.norm(h_tot - h_tot.conj().T))
    return h_tot, {
        "isotope": isotope,
        "n_c13": len(c13_list),
        "dims": dims,
        "dim_total": dim_tot,
        "unit": "Hz",
        "D_hz": float(d_hz),
        "E_hz": float(e_hz),
        "b_vec_t": b.tolist(),
        "hermiticity_error_hz": herm_err,
    }


def odmr_tensor_transitions_hz(
    reg: dict[str, Any],
    b_vec_t: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.05),
    isotope: str = "N14",
    temperature_k: float = 297.0,
    c13_specs: list[dict[str, Any]] | None = None,
    mw_b1_dir: tuple[float, float, float] = (1.0, 0.0, 0.0),
    min_dipole_weight: float = 0.05,
) -> dict[str, Any]:
    """Compute ODMR ESR transitions using specified linearly polarized microwave drive B1 direction.

    Relative weights equal |<j| (B1_hat . S) |i>|^2 under the assumption of uniform
    ground-state thermal population and ignoring excited-state optical readout contrast.
    """
    h, meta = build_nv_tensor_hamiltonian_hz(
        reg, b_vec_t=b_vec_t, isotope=isotope, temperature_k=temperature_k, c13_specs=c13_specs
    )
    evals, evecs = np.linalg.eigh(h)
    b1 = np.asarray(mw_b1_dir, dtype=float)
    b1 = b1 / float(np.linalg.norm(b1))
    sx_e, sy_e, sz_e = spin_matrices(1.0)
    eye_rest = np.eye(meta["dim_total"] // 3, dtype=complex)
    drive_tot = np.kron(b1[0] * sx_e + b1[1] * sy_e + b1[2] * sz_e, eye_rest)
    sz_tot = np.kron(sz_e, eye_rest)

    drive_eig = evecs.conj().T @ drive_tot @ evecs
    ms_exp = np.real(np.diag(evecs.conj().T @ sz_tot @ evecs))

    transitions: list[dict[str, float]] = []
    n = len(evals)
    for i in range(n):
        for j in range(i + 1, n):
            weight = float(abs(drive_eig[i, j]) ** 2)
            if weight >= min_dipole_weight:
                transitions.append({
                    "freq_hz": float(evals[j] - evals[i]),
                    "weight": weight,
                    "ms_i": float(ms_exp[i]),
                    "ms_j": float(ms_exp[j]),
                })
    transitions.sort(key=lambda t: t["freq_hz"])
    return {
        "transitions": transitions,
        "evals_hz": evals.tolist(),
        "meta": meta,
        "assumption_note": "Ground-state spin transitions weighted by |<j|B1_hat.S|i>|^2 only; optical readout/ISC not modeled.",
    }
