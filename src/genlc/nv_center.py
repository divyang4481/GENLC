"""Physical ground-state (3A2) spin Hamiltonian for the diamond NV- centre (G06A).

Builds the full multi-level Hamiltonian in frequency units (Hz):
  - Electron spin S = 1 (dim = 3, basis |+1>, |0>, |-1>)
  - Nitrogen nuclear spin I = 1 (14N, dim = 3) or I = 1/2 (15N, dim = 2)
  - Optional coupled 13C nuclear spin I = 1/2 (dim = 2)

Total Hilbert-space dimension is 3 * (2I_N + 1) [* 2 if 13C included]:
  - 14NV-: dim = 9
  - 15NV-: dim = 6
  - 14NV- + 13C: dim = 18
  - 15NV- + 13C: dim = 12

Explicitly does NOT use a two-qubit approximation.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def spin_matrices(s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return dimensionless spin-(S) angular momentum matrices (Sx, Sy, Sz) with [Sx, Sy] = i Sz."""
    dim = int(round(2.0 * s + 1.0))
    if abs(dim - (2.0 * s + 1.0)) > 1e-12 or dim < 2:
        raise ValueError(f"Invalid spin quantum number s={s}")
    m_vals = np.array([s - k for k in range(dim)], dtype=float)
    sz = np.diag(m_vals).astype(complex)
    s_plus = np.zeros((dim, dim), dtype=complex)
    for k in range(dim - 1):
        m_low = m_vals[k + 1]
        s_plus[k, k + 1] = np.sqrt(s * (s + 1.0) - m_low * (m_low + 1.0))
    s_minus = s_plus.conj().T
    sx = 0.5 * (s_plus + s_minus)
    sy = -0.5j * (s_plus - s_minus)
    return sx, sy, sz


def zfs_at_temperature(reg: dict[str, Any], temperature_k: float) -> float:
    """Linear room-temperature ZFS D(T) in Hz around reference temperature (valid 280-330 K)."""
    d_ref = float(reg["zero_field_splitting"]["D_gs_hz"]["value"])
    t_ref = float(reg["zero_field_splitting"]["D_gs_hz"]["temperature_k"])
    dD_dT = float(reg["zero_field_splitting"]["dD_dT_hz_per_k"]["value"])
    return float(d_ref + dD_dT * (temperature_k - t_ref))


def build_nv_hamiltonian_hz(
    reg: dict[str, Any],
    b_vec_t: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    isotope: str = "N14",
    temperature_k: float = 297.0,
    include_c13: bool = False,
    e_strain_hz: float | None = None,
    use_temperature_shift: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct the exact NV- ground-state spin Hamiltonian H/h in Hz.

    Sign convention:
      H/h = D(T) (Sz^2 - 2/3) + E (Sx^2 - Sy^2) + gamma_e B.S
            - gamma_N B.I_N + A_par_N Sz Iz_N + A_perp_N (Sx Ix_N + Sy Iy_N)
            + P_N (Iz_N^2 - I_N(I_N+1)/3)
            [+ optional 13C nuclear Zeeman and effective axial hyperfine]
    """
    if isotope not in ("N14", "N15"):
        raise ValueError(f"Unsupported nitrogen isotope '{isotope}'; expected 'N14' or 'N15'")
    b = np.asarray(b_vec_t, dtype=float)
    if b.shape != (3,):
        raise ValueError(f"b_vec_t must have length 3, got {b.shape}")

    s_e = float(reg["electron_spin"]["S"])
    gamma_e = float(reg["electron_spin"]["gamma_e_hz_per_t"]["value"])
    d_hz = zfs_at_temperature(reg, temperature_k) if use_temperature_shift else float(reg["zero_field_splitting"]["D_gs_hz"]["value"])
    e_hz = float(reg["zero_field_splitting"]["E_strain_hz"]["value"]) if e_strain_hz is None else float(e_strain_hz)

    iso = reg["nuclear_isotopes"][isotope]
    i_n = float(iso["I"])
    gamma_n = float(iso["gamma_hz_per_t"]["value"])
    a_par_n = float(iso["A_parallel_hz"]["value"])
    a_perp_n = float(iso["A_perp_hz"]["value"])
    p_n = float(iso["P_quadrupole_hz"]["value"])

    sx, sy, sz = spin_matrices(s_e)
    ix, iy, iz = spin_matrices(i_n)
    dim_e = sx.shape[0]
    dim_n = ix.shape[0]
    eye_e = np.eye(dim_e, dtype=complex)
    eye_n = np.eye(dim_n, dtype=complex)

    def _kron2(a: np.ndarray, b_mat: np.ndarray) -> np.ndarray:
        return np.kron(a, b_mat)

    h_e = (
        d_hz * (sz @ sz - (2.0 / 3.0) * eye_e)
        + e_hz * (sx @ sx - sy @ sy)
        + gamma_e * (b[0] * sx + b[1] * sy + b[2] * sz)
    )
    h_n = (
        -gamma_n * (b[0] * ix + b[1] * iy + b[2] * iz)
        + p_n * (iz @ iz - (i_n * (i_n + 1.0) / 3.0) * eye_n)
    )
    h_hf = a_par_n * _kron2(sz, iz) + a_perp_n * (_kron2(sx, ix) + _kron2(sy, iy))
    h_tot = _kron2(h_e, eye_n) + _kron2(eye_e, h_n) + h_hf

    dims = [dim_e, dim_n]
    if include_c13:
        c13 = reg["nuclear_isotopes"]["C13_first_shell"]
        i_c = float(c13["I"])
        gamma_c = float(c13["gamma_hz_per_t"]["value"])
        a_par_c = float(c13["A_parallel_hz"]["value"])
        a_perp_c = float(c13["A_perp_hz"]["value"])
        cx, cy, cz = spin_matrices(i_c)
        dim_c = cx.shape[0]
        eye_c = np.eye(dim_c, dtype=complex)
        h_c = -gamma_c * (b[0] * cx + b[1] * cy + b[2] * cz)
        h_tot = (
            np.kron(h_tot, eye_c)
            + np.kron(np.eye(dim_e * dim_n, dtype=complex), h_c)
            + a_par_c * np.kron(_kron2(sz, eye_n), cz)
            + a_perp_c * (np.kron(_kron2(sx, eye_n), cx) + np.kron(_kron2(sy, eye_n), cy))
        )
        dims.append(dim_c)

    # Exact operator Hermitian check
    herm_err = float(np.linalg.norm(h_tot - h_tot.conj().T))
    meta = {
        "isotope": isotope,
        "include_c13": bool(include_c13),
        "dims": dims,
        "dim_total": int(h_tot.shape[0]),
        "unit": "Hz",
        "D_hz": float(d_hz),
        "E_hz": float(e_hz),
        "gamma_e_hz_per_t": float(gamma_e),
        "gamma_n_hz_per_t": float(gamma_n),
        "b_vec_t": b.tolist(),
        "temperature_k": float(temperature_k),
        "hermiticity_error_hz": herm_err,
    }
    return h_tot, meta


def nv_eigenvalues_hz(
    reg: dict[str, Any],
    b_vec_t: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    isotope: str = "N14",
    temperature_k: float = 297.0,
    include_c13: bool = False,
    e_strain_hz: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return sorted eigenvalues (Hz), eigenvectors, and metadata for the NV- Hamiltonian."""
    h, meta = build_nv_hamiltonian_hz(
        reg,
        b_vec_t=b_vec_t,
        isotope=isotope,
        temperature_k=temperature_k,
        include_c13=include_c13,
        e_strain_hz=e_strain_hz,
    )
    evals, evecs = np.linalg.eigh(h)
    return evals, evecs, meta


def odmr_transitions_hz(
    reg: dict[str, Any],
    b_vec_t: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.05),
    isotope: str = "N14",
    temperature_k: float = 297.0,
    include_c13: bool = False,
    min_dipole_weight: float = 0.05,
) -> dict[str, Any]:
    """Compute allowed ESR (Delta m_s = +-1) transition frequencies (Hz) and intensities."""
    evals, evecs, meta = nv_eigenvalues_hz(
        reg, b_vec_t=b_vec_t, isotope=isotope, temperature_k=temperature_k, include_c13=include_c13
    )
    sx_e, _, sz_e = spin_matrices(1.0)
    eye_rest = np.eye(meta["dim_total"] // 3, dtype=complex)
    sx_tot = np.kron(sx_e, eye_rest)
    sz_tot = np.kron(sz_e, eye_rest)

    # Transition dipole matrix elements in the eigenbasis
    sx_eig = evecs.conj().T @ sx_tot @ evecs
    ms_exp = np.real(np.diag(evecs.conj().T @ sz_tot @ evecs))

    transitions: list[dict[str, float]] = []
    n = len(evals)
    for i in range(n):
        for j in range(i + 1, n):
            weight = float(abs(sx_eig[i, j]) ** 2)
            if weight >= min_dipole_weight:
                transitions.append({
                    "freq_hz": float(evals[j] - evals[i]),
                    "weight": weight,
                    "ms_i": float(ms_exp[i]),
                    "ms_j": float(ms_exp[j]),
                })
    transitions.sort(key=lambda t: t["freq_hz"])
    return {"transitions": transitions, "evals_hz": evals.tolist(), "meta": meta}
