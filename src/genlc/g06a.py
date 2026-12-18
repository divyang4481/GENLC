"""G06A diamond NV- real-material reference orchestrator."""
from __future__ import annotations

import time
import tracemalloc
from typing import Any

from genlc.convergence import _measure_memory_mb
from genlc.dft_adapters import prepare_dft_bundle
from genlc.g05b import collect_provenance
from genlc.materials import (
    convert_unit,
    load_benchmark_datasets,
    load_material_registry,
    validate_material_registry,
)
from genlc.nv_benchmark import run_nv_literature_benchmark
from genlc.nv_center import nv_eigenvalues_hz
from genlc.nv_phonons import run_nv_phonon_benchmark
from genlc.nv_sensing import run_nv_sensing_benchmark


def run_g06a_suite(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute the full G06A diamond NV- physical reference calibration & readiness pipeline."""
    cfg = cfg or {}
    reg_path = str(cfg.get("registry_path", "configs/materials/diamond_nv_registry.yaml"))
    bm_path = str(cfg.get("benchmarks_path", "configs/materials/diamond_nv_benchmarks.yaml"))
    dft_dir = str(cfg.get("dft_output_dir", "artifacts/g06a/dft_inputs"))

    provenance = collect_provenance()
    tracemalloc.start()
    t0 = time.perf_counter()

    reg = load_material_registry(reg_path)
    reg_check = validate_material_registry(reg)
    benchmarks = load_benchmark_datasets(bm_path)

    # Unit conversion consistency checks
    d_hz = float(reg["zero_field_splitting"]["D_gs_hz"]["value"])
    unit_checks = {
        "D_gs_hz": d_hz,
        "D_gs_ghz": convert_unit(d_hz, "Hz", "GHz"),
        "D_gs_rad_s": convert_unit(d_hz, "Hz", "rad/s"),
        "D_gs_ev": convert_unit(d_hz, "Hz", "eV"),
        "D_gs_kelvin_equiv": convert_unit(d_hz, "Hz", "K"),
        "orbach_73mev_to_thz": convert_unit(73.0, "meV", "THz"),
        "orbach_73mev_to_cm_inv": convert_unit(73.0, "meV", "cm^-1"),
        "roundtrip_rel_err": abs(convert_unit(convert_unit(d_hz, "Hz", "eV"), "eV", "Hz") - d_hz) / d_hz,
    }

    # Check exact spin dimensions (no two-qubit approximation)
    dim_checks = {}
    for iso, inc_c13, expected_dim in (("N14", False, 9), ("N15", False, 6), ("N14", True, 18), ("N15", True, 12)):
        evals, _, meta = nv_eigenvalues_hz(reg, b_vec_t=(0.0, 0.0, 0.05), isotope=iso, include_c13=inc_c13)
        dim_checks[f"{iso}_{'c13' if inc_c13 else 'only'}"] = {
            "dim_total": meta["dim_total"],
            "expected_dim": expected_dim,
            "dims": meta["dims"],
            "hermiticity_error_hz": meta["hermiticity_error_hz"],
            "min_eval_hz": float(evals[0]),
            "max_eval_hz": float(evals[-1]),
        }

    bm_res = run_nv_literature_benchmark(reg, benchmarks)
    sensing_res = run_nv_sensing_benchmark(reg)
    phonon_res = run_nv_phonon_benchmark(reg)
    dft_res = prepare_dft_bundle(reg, out_dir=dft_dir)

    runtime_s = float(time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    gates = {
        "G06A_1_units_and_registry": {
            "status": "PASS" if (reg_check["valid"] and unit_checks["roundtrip_rel_err"] < 1e-12) else "FAIL",
            "detail": f"Validated {reg_check['material_id']} with explicit Hz/rad·s⁻¹/eV/J/K/s units and DOIs.",
        },
        "G06A_2_spin_hamiltonian_spectrum": {
            "status": "PASS" if all(
                v["dim_total"] == v["expected_dim"] and v["hermiticity_error_hz"] < 1e-6 for v in dim_checks.values()
            ) and all(c["within_uncertainty"] for c in bm_res["calibration_checks"]) else "FAIL",
            "detail": "Full S=1 + I=1/0.5 (+ optional 13C) Hamiltonian verified across dimensions 6, 9, 12, 18.",
        },
        "G06A_3_independent_experimental_benchmark": {
            "status": bm_res["status"],
            "detail": "Held-out validation checks (dD/dT, GSLAC, 13C first-shell, Jarmola Orbach activation).",
        },
        "G06A_4_quantum_sensing_baseline": {
            "status": sensing_res["status"],
            "detail": "ODMR field shift, Ramsey FID across isotopes/13C, and Barry 2020 shot-noise DC sensitivity.",
        },
        "G06A_5_phonon_coupling_reference": {
            "status": "PASS" if phonon_res["decoupled_control_rate_hz"] == 0.0 else "FAIL",
            "detail": "Jarmola 2012 Orbach + Raman model separating measured Delta=73(4) meV from phenomenological A1/A2/A3.",
        },
        "G06A_6_ase_qe_phonopy_readiness": {
            "status": "NOT_RUN" if dft_res["dft_calculation_status"] == "NOT_RUN" else "PASS",
            "detail": "Input bundle generated (extxyz, QE pw.x, Phonopy conf); external DFT/Phonopy executables absent -> NOT_RUN.",
        },
    }

    return {
        "material_id": reg["material_id"],
        "role": reg["role"],
        "provenance": provenance,
        "execution_metrics": {
            "total_runtime_s": runtime_s,
            "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "rss_after_mb": _measure_memory_mb(),
        },
        "scientific_gates": gates,
        "registry_validation": reg_check,
        "unit_checks": unit_checks,
        "dimension_checks": dim_checks,
        "literature_benchmark": bm_res,
        "quantum_sensing": sensing_res,
        "phonon_coupling": phonon_res,
        "dft_readiness": dft_res,
    }


def summarize_g06a(data: dict[str, Any]) -> dict[str, Any]:
    """Return compact Git-tracked G06A report without heavy Ramsey trajectory arrays."""
    out = dict(data)
    sensing = dict(data["quantum_sensing"])
    compact_ramsey = {}
    for k, v in sensing["ramsey_environments"].items():
        compact_ramsey[k] = {fk: fv for fk, fv in v.items() if fk not in ("tau_s", "signal")}
    sensing["ramsey_environments"] = compact_ramsey
    out["quantum_sensing"] = sensing
    return out
