"""Dynamical matrix & harmonic force-constant inspection helpers (G06B)."""
from __future__ import annotations

from typing import Any

import numpy as np


def summarize_phonon_spectrum(ph_res: dict[str, Any], stability_tol_thz: float = -0.15, asr_tol_thz: float = 0.5) -> dict[str, Any]:
    """Audit acoustic sum rule, optical Gamma frequency, dynamic stability, and bandwidth."""
    gamma = np.sort(np.asarray(ph_res["gamma_freqs_thz"], dtype=float))
    all_freqs = np.concatenate([np.asarray(seg, dtype=float).ravel() for seg in ph_res["band_frequencies_thz"]])
    min_freq_thz = float(np.min(all_freqs))
    max_freq_thz = float(np.max(all_freqs))
    # 3 acoustic modes at Gamma should vanish; 3 optical modes degenerate (T2g) ~ 39-40 THz (~1300-1333 cm^-1)
    acoustic_max_abs = float(np.max(np.abs(gamma[:3])))
    optical_mean_thz = float(np.mean(gamma[3:]))
    optical_spread_thz = float(np.max(gamma[3:]) - np.min(gamma[3:]))
    # 1 THz = 33.3564095198152 cm^-1
    optical_cm_inv = optical_mean_thz * 33.3564095198152
    return {
        "acoustic_gamma_freqs_thz": gamma[:3].tolist(),
        "optical_gamma_freqs_thz": gamma[3:].tolist(),
        "acoustic_gamma_max_abs_thz": acoustic_max_abs,
        "optical_gamma_mean_thz": optical_mean_thz,
        "optical_gamma_mean_cm_inv": float(optical_cm_inv),
        "optical_gamma_degeneracy_spread_thz": optical_spread_thz,
        "min_freq_all_q_thz": min_freq_thz,
        "max_freq_all_q_thz": max_freq_thz,
        "dynamically_stable": bool(min_freq_thz >= stability_tol_thz),
        "asr_satisfied": bool(acoustic_max_abs <= asr_tol_thz),
        "asr_max_residual_ev_a2": float(ph_res.get("asr_max_residual_ev_a2", 0.0)),
    }
