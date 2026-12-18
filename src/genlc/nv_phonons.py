"""Physically grounded spin-lattice (phonon) relaxation model for diamond NV- (G06A).

Implements the Jarmola et al. (PRL 108, 197601, 2012) temperature-dependent T1 model:
  1 / T1(T) = A1 + A2 / (exp(Delta / (k_B * T)) - 1) + A3 * T^5

Explicitly separates:
  - Measured local vibrational mode activation energy: Delta = 73 +- 4 meV
  - Phenomenological sample-dependent fit coefficients: A1, A2, A3
  - Decoupled spin-phonon control (A2 = A3 = 0, A1 = 0 -> T1 -> inf)

Never equates an abstract graph-Laplacian mode with a real diamond phonon.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from genlc.materials import BOLTZMANN_K, ELEMENTARY_CHARGE


def jarmola_t1_rate_hz(
    temp_k: float,
    a1_cross_hz: float,
    a2_orbach_hz: float,
    a3_raman_hz_per_k5: float,
    delta_ev: float = 0.073,
) -> float:
    """Return longitudinal spin-lattice relaxation rate 1/T1 in Hz (s^-1)."""
    if temp_k <= 0.0:
        raise ValueError(f"Temperature must be positive Kelvin, got {temp_k}")
    x = (delta_ev * ELEMENTARY_CHARGE) / (BOLTZMANN_K * temp_k)
    orbach = a2_orbach_hz / math.expm1(min(x, 500.0)) if (a2_orbach_hz > 0.0 and x < 500.0) else 0.0
    raman = a3_raman_hz_per_k5 * (temp_k ** 5)
    return float(a1_cross_hz + orbach + raman)


def run_nv_phonon_benchmark(reg: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Jarmola T1(T), decoupled controls, and Delta +- 4 meV sensitivity."""
    ph = reg["phonon_spin_lattice"]
    delta_ev = float(ph["orbach_activation_ev"]["value"])
    delta_unc = float(ph["orbach_activation_ev"]["uncertainty"])
    fp = ph["phenomenological_fit_params"]
    a1 = float(fp["A1_cross_relax_hz"])
    a2 = float(fp["A2_orbach_hz"])
    a3 = float(fp["A3_raman_hz_per_k5"])

    temps = [100.0, 150.0, 200.0, 250.0, 297.0, 300.0, 350.0, 400.0, 500.0]
    curve = []
    for t_k in temps:
        r_tot = jarmola_t1_rate_hz(t_k, a1, a2, a3, delta_ev)
        r_low = jarmola_t1_rate_hz(t_k, a1, a2, a3, delta_ev - delta_unc)
        r_high = jarmola_t1_rate_hz(t_k, a1, a2, a3, delta_ev + delta_unc)
        r_orbach_only = jarmola_t1_rate_hz(t_k, 0.0, a2, 0.0, delta_ev)
        r_raman_only = jarmola_t1_rate_hz(t_k, 0.0, 0.0, a3, delta_ev)
        curve.append({
            "temperature_k": t_k,
            "rate_total_hz": r_tot,
            "t1_total_s": float(1.0 / r_tot) if r_tot > 0 else float("inf"),
            "t1_delta_minus_4mev_s": float(1.0 / r_low),
            "t1_delta_plus_4mev_s": float(1.0 / r_high),
            "orbach_fraction": float(r_orbach_only / r_tot) if r_tot > 0 else 0.0,
            "raman_fraction": float(r_raman_only / r_tot) if r_tot > 0 else 0.0,
        })

    # Decoupled control: zero spin-phonon coupling (A2=0, A3=0) and zero cross-relaxation (A1=0)
    decoupled_rate = jarmola_t1_rate_hz(300.0, 0.0, 0.0, 0.0, delta_ev)
    t1_300k_s = float(1.0 / jarmola_t1_rate_hz(300.0, a1, a2, a3, delta_ev))
    return {
        "model": "Jarmola et al. (PRL 108, 197601, 2012): cross-relaxation + Orbach(73 meV) + Raman(T^5)",
        "provenance_separation": {
            "measured_orbach_activation_ev": delta_ev,
            "measured_orbach_uncertainty_ev": delta_unc,
            "phenomenological_fit_status": fp["status"],
            "A1_cross_relax_hz": a1,
            "A2_orbach_hz": a2,
            "A3_raman_hz_per_k5": a3,
        },
        "decoupled_control_rate_hz": decoupled_rate,
        "t1_300k_s": t1_300k_s,
        "curve": curve,
        "disclaimer": (
            "A1, A2, and A3 are phenomenological, sample-dependent coefficients; abstract graph-Laplacian "
            "modes from G01-G05C are NOT equated with diamond vibrational modes."
        ),
    }
