"""Physical units, CODATA constants, and material parameter registry (G06A).

Explicitly distinguishes frequency (Hz), angular frequency (rad/s), energy (J, eV),
temperature (K), magnetic field (T), and time (s). Never converts dimensionless
synthetic G05B outputs into physical units without an independent calibration.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import math
import yaml

# Exact SI 2019 redefinition constants
PLANCK_H = 6.62607015e-34          # J * s (exact)
HBAR = PLANCK_H / (2.0 * math.pi)  # J * s
ELEMENTARY_CHARGE = 1.602176634e-19  # C (exact; 1 eV in J)
BOLTZMANN_K = 1.380649e-23         # J / K (exact)
SPEED_OF_LIGHT_CM = 2.99792458e10  # cm / s (exact)
BOHR_MAGNETON = 9.2740100783e-24   # J / T (CODATA 2018/2022)


def hz_to_rad_s(freq_hz: float) -> float:
    return float(2.0 * math.pi * freq_hz)


def rad_s_to_hz(omega_rad_s: float) -> float:
    return float(omega_rad_s / (2.0 * math.pi))


def hz_to_joule(freq_hz: float) -> float:
    return float(PLANCK_H * freq_hz)


def joule_to_hz(energy_j: float) -> float:
    return float(energy_j / PLANCK_H)


def hz_to_ev(freq_hz: float) -> float:
    return float(PLANCK_H * freq_hz / ELEMENTARY_CHARGE)


def ev_to_hz(energy_ev: float) -> float:
    return float(energy_ev * ELEMENTARY_CHARGE / PLANCK_H)


def ev_to_kelvin(energy_ev: float) -> float:
    return float(energy_ev * ELEMENTARY_CHARGE / BOLTZMANN_K)


def kelvin_to_ev(temp_k: float) -> float:
    if temp_k < 0.0:
        raise ValueError(f"Temperature must be non-negative Kelvin, got {temp_k}")
    return float(temp_k * BOLTZMANN_K / ELEMENTARY_CHARGE)


def thz_to_hz(freq_thz: float) -> float:
    return float(freq_thz * 1.0e12)


def thz_to_ev(freq_thz: float) -> float:
    return hz_to_ev(thz_to_hz(freq_thz))


def thz_to_cm_inv(freq_thz: float) -> float:
    return float(thz_to_hz(freq_thz) / SPEED_OF_LIGHT_CM)


def hz_to_period_s(freq_hz: float) -> float:
    if freq_hz <= 0.0:
        raise ValueError(f"Frequency must be positive to convert to period, got {freq_hz}")
    return float(1.0 / freq_hz)


def convert_unit(value: float, from_unit: str, to_unit: str) -> float:
    """Convert explicitly between physical frequency, energy, temperature, and wavenumber units."""
    if from_unit == to_unit:
        return float(value)
    to_hz = {
        "Hz": lambda x: x,
        "kHz": lambda x: x * 1.0e3,
        "MHz": lambda x: x * 1.0e6,
        "GHz": lambda x: x * 1.0e9,
        "THz": lambda x: x * 1.0e12,
        "rad/s": rad_s_to_hz,
        "J": joule_to_hz,
        "eV": ev_to_hz,
        "meV": lambda x: ev_to_hz(x * 1.0e-3),
        "K": lambda x: ev_to_hz(kelvin_to_ev(x)),
        "cm^-1": lambda x: x * SPEED_OF_LIGHT_CM,
    }
    from_hz = {
        "Hz": lambda x: x,
        "kHz": lambda x: x * 1.0e-3,
        "MHz": lambda x: x * 1.0e-6,
        "GHz": lambda x: x * 1.0e-9,
        "THz": lambda x: x * 1.0e-12,
        "rad/s": hz_to_rad_s,
        "J": hz_to_joule,
        "eV": hz_to_ev,
        "meV": lambda x: hz_to_ev(x) * 1.0e3,
        "K": lambda x: ev_to_kelvin(hz_to_ev(x)),
        "cm^-1": lambda x: x / SPEED_OF_LIGHT_CM,
    }
    if from_unit not in to_hz or to_unit not in from_hz:
        raise ValueError(f"Unsupported unit conversion: {from_unit} -> {to_unit}")
    return float(from_hz[to_unit](to_hz[from_unit](float(value))))


REQUIRED_REGISTRY_SECTIONS = (
    "material_id",
    "crystal",
    "electron_spin",
    "zero_field_splitting",
    "nuclear_isotopes",
    "magnetic_field_default",
    "temperature_default",
    "phonon_spin_lattice",
    "applicability_limits",
)


def validate_material_registry(reg: dict[str, Any]) -> dict[str, Any]:
    """Validate presence of required metadata, units, uncertainties, and provenance."""
    missing = [k for k in REQUIRED_REGISTRY_SECTIONS if k not in reg]
    if missing:
        raise ValueError(f"Material registry missing required sections: {missing}")
    if float(reg["electron_spin"]["S"]) != 1.0:
        raise ValueError("Diamond NV- reference requires electron spin S=1")
    for iso_name, iso in reg["nuclear_isotopes"].items():
        for field in ("I", "gamma_hz_per_t", "A_parallel_hz", "A_perp_hz", "P_quadrupole_hz"):
            if field not in iso:
                raise ValueError(f"Isotope {iso_name} missing field {field}")
        if float(iso["I"]) == 0.5 and float(iso["P_quadrupole_hz"]["value"]) != 0.0:
            raise ValueError(f"Spin-1/2 isotope {iso_name} must have zero quadrupole P=0")
    return {
        "valid": True,
        "material_id": reg["material_id"],
        "isotopes": sorted(reg["nuclear_isotopes"].keys()),
        "n_applicability_limits": len(reg["applicability_limits"]),
    }


def load_material_registry(path: str | Path = "configs/materials/diamond_nv_registry.yaml") -> dict[str, Any]:
    p = Path(path)
    reg = yaml.safe_load(p.read_text(encoding="utf-8"))
    validate_material_registry(reg)
    return reg


def load_benchmark_datasets(path: str | Path = "configs/materials/diamond_nv_benchmarks.yaml") -> dict[str, Any]:
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if "calibration_set" not in data or "validation_set_held_out" not in data:
        raise ValueError("Benchmark file must separate calibration_set and validation_set_held_out")
    cal_ids = {r["id"] for r in data["calibration_set"]}
    val_ids = {r["id"] for r in data["validation_set_held_out"]}
    overlap = cal_ids & val_ids
    if overlap:
        raise ValueError(f"Data leakage: overlapping IDs between calibration and validation sets: {overlap}")
    return data
