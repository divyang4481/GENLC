"""Bulk diamond crystal structure helpers and pseudopotential verification (G06B)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np


def diamond_primitive_cell(a0_angstrom: float = 3.567, mass_amu: float = 12.011) -> dict[str, Any]:
    """Return 2-atom primitive FCC diamond cell vectors (rows, Angstrom) and fractional basis."""
    cell = a0_angstrom * np.array(
        [
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
        dtype=float,
    )
    frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=float)
    cart = frac @ cell
    vol = float(abs(np.linalg.det(cell)))
    nn_dist = float(a0_angstrom * np.sqrt(3.0) / 4.0)
    return {
        "symbols": ["C", "C"],
        "masses_amu": [float(mass_amu), float(mass_amu)],
        "cell_angstrom": cell,
        "scaled_positions": frac,
        "positions_angstrom": cart,
        "a0_angstrom": float(a0_angstrom),
        "volume_angstrom3": vol,
        "nn_distance_angstrom": nn_dist,
        "n_atoms": 2,
    }


def verify_pseudopotential(path: str | Path) -> dict[str, Any]:
    """Verify existence, size, and SHA-256 checksum of a UPF pseudopotential file."""
    p = Path(path)
    if not p.exists():
        return {"exists": False, "path": str(p), "sha256": None, "size_bytes": 0, "is_upf": False}
    raw = p.read_bytes()
    head = raw[:400].decode("utf-8", errors="ignore")
    is_upf = ("<UPF" in head) or ("<PP_INFO" in head) or ("<PP_HEADER" in head)
    return {
        "exists": True,
        "path": str(p),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "is_upf": bool(is_upf),
    }


def birch_murnaghan_fit(volumes_a3: np.ndarray, energies_ev: np.ndarray) -> dict[str, float]:
    """Fit 3rd-order Birch-Murnaghan EOS via quadratic E(V^(-2/3)) initial guess + nonlinear least squares."""
    from scipy.optimize import least_squares

    v = np.asarray(volumes_a3, dtype=float)
    e = np.asarray(energies_ev, dtype=float)
    # Initial guess from quadratic polynomial in V
    coef = np.polyfit(v, e, 2)
    v0_init = float(-coef[1] / (2.0 * coef[0])) if coef[0] > 0 else float(v[np.argmin(e)])
    e0_init = float(np.min(e))
    # B0 = V0 * d^2E/dV^2 (1 eV/A^3 = 160.2176634 GPa)
    b0_init = float(max(100.0, v0_init * 2.0 * coef[0] * 160.2176634))

    def _bm_energy(params: np.ndarray, vol: np.ndarray) -> np.ndarray:
        e0, v0, b0_gpa, bp = params
        b0_eva3 = b0_gpa / 160.2176634
        eta = (v0 / vol) ** (2.0 / 3.0)
        return e0 + (9.0 * v0 * b0_eva3 / 16.0) * (((eta - 1.0) ** 3) * bp + ((eta - 1.0) ** 2) * (6.0 - 4.0 * eta))

    res = least_squares(
        lambda p: _bm_energy(p, v) - e,
        x0=np.array([e0_init, v0_init, b0_init, 3.8], dtype=float),
        bounds=([-np.inf, 0.5 * v.min(), 10.0, 1.0], [np.inf, 1.5 * v.max(), 2000.0, 10.0]),
    )
    e0, v0, b0_gpa, bp = (float(x) for x in res.x)
    # Primitive FCC cell has V_prim = a0^3 / 4 -> a0 = (4 * V0)^(1/3)
    a0_fit = float((4.0 * v0) ** (1.0 / 3.0))
    rmse_ev = float(np.sqrt(np.mean(res.fun ** 2)))
    return {
        "e0_ev_per_cell": e0,
        "v0_angstrom3_per_cell": v0,
        "a0_angstrom": a0_fit,
        "b0_gpa": b0_gpa,
        "b_prime": bp,
        "rmse_ev": rmse_ev,
    }
