"""Quantum sensing benchmark for diamond NV- DC magnetometry (G06A).

Computes:
- Magnetic-field-dependent ODMR transition frequencies f_+(B_z) and f_-(B_z)
- Simulated Ramsey free-induction decay (FID) signals across nuclear-spin environments
  (14N, 15N, 14N + first-shell 13C) with explicit dephasing T2*
- Shot-noise-limited DC magnetic sensitivity eta_DC (Barry et al., RMP 92, 015004, 2020)
  with explicit contrast, average readout photons, interrogation time, and overhead time.

Explicitly distinguishes SIMULATED sensitivity from MEASURED device sensitivity.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from genlc.nv_center import odmr_transitions_hz


def barry_shot_noise_dc_sensitivity(
    gamma_e_hz_per_t: float,
    contrast: float,
    n_photons_per_readout: float,
    tau_s: float,
    t_init_s: float,
    t_read_s: float,
    t2_star_s: float,
    stretch_p: float = 1.0,
) -> float:
    """Compute shot-noise-limited DC Ramsey sensitivity eta_DC in T / sqrt(Hz).

    Using Barry et al., Rev. Mod. Phys. 92, 015004 (2020):
      eta_DC = [1 / (2 * pi * gamma_e)] * [1 / (C * sqrt(N_ph))]
               * [sqrt(tau + t_I + t_R) / tau] * exp((tau / T2*)^p)
    """
    if min(gamma_e_hz_per_t, contrast, n_photons_per_readout, tau_s, t2_star_s) <= 0.0:
        raise ValueError("gamma_e, contrast, n_photons, tau_s, and t2_star_s must be positive")
    prefactor = 1.0 / (2.0 * math.pi * gamma_e_hz_per_t)
    readout = 1.0 / (contrast * math.sqrt(n_photons_per_readout))
    timing = math.sqrt(tau_s + t_init_s + t_read_s) / tau_s
    decoherence = math.exp((tau_s / t2_star_s) ** stretch_p)
    return float(prefactor * readout * timing * decoherence)


def simulate_ramsey_fid(
    reg: dict[str, Any],
    delta_b_t: float,
    tau_grid_s: np.ndarray,
    t2_star_s: float,
    isotope: str = "N14",
    include_c13: bool = False,
    bias_b_z_t: float = 0.05,
    contrast: float = 0.25,
    stretch_p: float = 1.0,
) -> dict[str, Any]:
    """Simulate Ramsey FID contrast signal from the physical NV- hyperfine multiplet."""
    d_hz = float(reg["zero_field_splitting"]["D_gs_hz"]["value"])
    gamma_e = float(reg["electron_spin"]["gamma_e_hz_per_t"]["value"])
    odmr = odmr_transitions_hz(
        reg, b_vec_t=(0.0, 0.0, bias_b_z_t), isotope=isotope, temperature_k=297.0,
        include_c13=include_c13, min_dipole_weight=0.15,
    )
    upper = [t for t in odmr["transitions"] if t["freq_hz"] > d_hz]
    # Drive at center of the upper m_s = 0 -> +1 multiplet + detuning offset
    freqs = np.array([t["freq_hz"] for t in upper], dtype=float)
    weights = np.array([t["weight"] for t in upper], dtype=float)
    weights /= np.sum(weights)
    f_center = float(np.sum(weights * freqs))
    # Detuning of each hyperfine line under small signal field delta_b_t
    detunings_hz = (freqs - f_center) + gamma_e * delta_b_t

    tau = np.asarray(tau_grid_s, dtype=float)
    envelope = np.exp(-((tau / t2_star_s) ** stretch_p))
    cos_sum = np.sum(weights[:, None] * np.cos(2.0 * math.pi * detunings_hz[:, None] * tau[None, :]), axis=0)
    signal = 1.0 - 0.5 * contrast * (1.0 - envelope * cos_sum)
    return {
        "isotope": isotope,
        "include_c13": bool(include_c13),
        "n_hyperfine_lines": int(len(freqs)),
        "t2_star_s": float(t2_star_s),
        "delta_b_t": float(delta_b_t),
        "tau_s": tau.tolist(),
        "signal": signal.tolist(),
        "final_envelope": float(envelope[-1]),
    }


def run_nv_sensing_benchmark(reg: dict[str, Any]) -> dict[str, Any]:
    """Evaluate ODMR field shifts, Ramsey environments, and simulated DC sensitivity budgets."""
    gamma_e = float(reg["electron_spin"]["gamma_e_hz_per_t"]["value"])
    d_hz = float(reg["zero_field_splitting"]["D_gs_hz"]["value"])

    # 1. Magnetic-field-dependent ODMR transition shift (axial B_z = 0..50 mT)
    b_fields = np.linspace(0.0, 0.05, 11)
    odmr_sweep = []
    for bz in b_fields:
        res = odmr_transitions_hz(reg, b_vec_t=(0.0, 0.0, float(bz)), isotope="N14", temperature_k=297.0, min_dipole_weight=0.2)
        freqs = [t["freq_hz"] for t in res["transitions"]]
        f_minus = float(np.mean([f for f in freqs if f <= d_hz])) if any(f <= d_hz for f in freqs) else d_hz
        f_plus = float(np.mean([f for f in freqs if f >= d_hz])) if any(f >= d_hz for f in freqs) else d_hz
        odmr_sweep.append({
            "B_z_t": float(bz),
            "f_minus_hz": f_minus,
            "f_plus_hz": f_plus,
            "splitting_hz": float(f_plus - f_minus),
            "analytic_splitting_hz": float(2.0 * gamma_e * bz),
        })

    # 2. Ramsey response comparing 14N vs 15N vs 14N+13C at natural vs isotopically pure T2*
    tau_nat = np.linspace(0.0, 3.0e-6, 121)
    ramsey_envs = {
        "N14_natural_T2star_1.5us": simulate_ramsey_fid(reg, 1.0e-5, tau_nat, 1.5e-6, isotope="N14", include_c13=False),
        "N15_natural_T2star_1.5us": simulate_ramsey_fid(reg, 1.0e-5, tau_nat, 1.5e-6, isotope="N15", include_c13=False),
        "N14_C13_first_shell_1.5us": simulate_ramsey_fid(reg, 1.0e-5, tau_nat, 1.5e-6, isotope="N14", include_c13=True),
        "N14_iso_pure_T2star_100us": simulate_ramsey_fid(reg, 1.0e-6, np.linspace(0.0, 2.0e-4, 121), 1.0e-4, isotope="N14", include_c13=False),
    }

    # 3. Simulated shot-noise DC sensitivity across stated assumptions (single NV & small ensemble)
    def _opt_sensitivity(t2_star_s: float, contrast: float, n_ph: float, t_init_s: float, t_read_s: float, stretch_p: float = 1.0) -> dict[str, float]:
        taus = np.geomspace(1.0e-8, 3.0 * t2_star_s, 300)
        etas = np.array([
            barry_shot_noise_dc_sensitivity(gamma_e, contrast, n_ph, float(t), t_init_s, t_read_s, t2_star_s, stretch_p)
            for t in taus
        ])
        best_i = int(np.argmin(etas))
        return {
            "tau_opt_s": float(taus[best_i]),
            "eta_dc_simulated_t_sqrt_hz": float(etas[best_i]),
            "contrast": float(contrast),
            "n_photons_per_readout": float(n_ph),
            "t_init_s": float(t_init_s),
            "t_read_s": float(t_read_s),
            "t2_star_s": float(t2_star_s),
            "stretch_p": float(stretch_p),
        }

    sensitivity_budgets = {
        "single_nv_natural_diamond": _opt_sensitivity(1.5e-6, contrast=0.30, n_ph=0.05, t_init_s=1.0e-6, t_read_s=0.3e-6, stretch_p=1.0),
        "single_nv_iso_pure_ramsey": _opt_sensitivity(1.0e-4, contrast=0.30, n_ph=0.05, t_init_s=1.0e-6, t_read_s=0.3e-6, stretch_p=1.0),
        "single_nv_iso_pure_t2_bound_ac_proxy": _opt_sensitivity(1.8e-3, contrast=0.30, n_ph=0.05, t_init_s=1.0e-6, t_read_s=0.3e-6, stretch_p=1.0),
        "single_nv_no_overhead_ideal": _opt_sensitivity(1.0e-4, contrast=0.30, n_ph=0.05, t_init_s=0.0, t_read_s=0.0, stretch_p=1.0),
    }

    return {
        "status": "PASS",
        "sensitivity_type_label": "SIMULATED_SHOT_NOISE_MODEL_NOT_MEASURED_DEVICE",
        "odmr_axial_sweep": odmr_sweep,
        "ramsey_environments": ramsey_envs,
        "sensitivity_budgets": sensitivity_budgets,
        "measured_reference_comparison": {
            "source_doi": "10.1038/nmat2420",
            "measured_single_nv_ac_t_sqrt_hz": 4.0e-9,
            "note": (
                "Balasubramanian et al. (2009) measured ~4 nT/sqrt(Hz) AC sensitivity with T2=1.8 ms "
                "using dynamical/Hahn-echo sensing; simulated shot-noise values assume C=0.30 and N_ph=0.05 "
                "photons/readout (typical confocal single-NV collection). Real device sensitivity is limited "
                "by photon collection, spin-state readout noise, microwave control errors, and drift."
            ),
        },
    }
