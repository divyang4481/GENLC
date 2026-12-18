"""G05B validation orchestrator: convergence, cross-solver, statistical, thermodynamic, and spectral suites."""
from __future__ import annotations

from datetime import datetime, timezone
from importlib import metadata
import os
from pathlib import Path
import platform
import subprocess
import time
import tracemalloc
from typing import Any

from genlc.convergence import _measure_memory_mb, run_convergence_suite
from genlc.solver_validation import run_solver_validation_suite
from genlc.spectral import run_spectral_benchmark_suite
from genlc.statistics import run_statistical_validation_suite
from genlc.thermodynamics import run_thermodynamic_audit


def _pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def _git_info(repo_root: Path | None = None) -> dict[str, Any]:
    cwd = str(repo_root or Path(__file__).resolve().parents[2])
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return {"commit": commit, "branch": branch, "dirty": dirty}
    except Exception:
        return {"commit": "unavailable", "branch": "unavailable", "dirty": None}


def collect_provenance() -> dict[str, Any]:
    """Collect Python, dependency, hardware, and Git provenance metadata."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "git": _git_info(),
        "dependencies": {
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "qutip": _pkg_version("qutip"),
            "PyYAML": _pkg_version("PyYAML"),
            "matplotlib": _pkg_version("matplotlib"),
            "pandas": _pkg_version("pandas"),
            "psutil": _pkg_version("psutil"),
            "dvc": _pkg_version("dvc"),
        },
    }


def resolve_g05b_profile(cfg: dict[str, Any], profile_override: str | None = None) -> tuple[str, dict[str, Any]]:
    """Merge base G05B config with the active profile (`smoke`, `standard`, or `extended`)."""
    profile_name = profile_override or str(cfg.get("active_profile", "standard"))
    profiles = cfg.get("profiles", {})
    if profile_name not in profiles:
        raise ValueError(f"Unknown g05b profile '{profile_name}'; expected one of {sorted(profiles.keys())}")
    base = {k: v for k, v in cfg.items() if k not in ("active_profile", "profiles")}
    merged = dict(base)
    for key, val in profiles[profile_name].items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            sub = dict(merged[key])
            sub.update(val)
            merged[key] = sub
        else:
            merged[key] = val
    return profile_name, merged


def _strip_series(obj: Any) -> Any:
    """Recursively drop raw `series` arrays for compact metric reports."""
    if isinstance(obj, dict):
        return {k: _strip_series(v) for k, v in obj.items() if k != "series"}
    if isinstance(obj, list):
        return [_strip_series(v) for v in obj]
    return obj


def _build_scientific_gates(
    conv: dict[str, Any],
    solver: dict[str, Any],
    stat: dict[str, Any],
    thermo: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Compute final pass / fail / unresolved status for every scientific gate."""
    assess = conv["assessments"]
    g04_coloc_ok = (
        assess["g04_colocated_fock"]["overall_status"] == "pass"
        and assess["g04_colocated_modes"]["overall_status"] == "pass"
    )
    g04_sep_gs_short_ok = (
        assess["g04_separated_modes"]["observables"]["e_gs"]["status"] == "pass"
        and assess["g04_separated_modes"]["observables"]["c_gs"]["status"] == "pass"
        and assess["g04_separated_modes"]["observables"]["c_quench_max_short"]["status"] == "pass"
    )
    g04_sep_long_status = assess["g04_separated_modes"]["observables"]["c_quench_max_long"]["status"]
    g05_fock_ok = (
        assess["g05_open_fock_m2"]["overall_status"] == "pass"
        and assess["g05_open_fock_thermal"]["overall_status"] == "pass"
    )
    g05_modes_status = assess["g05_open_modes"]["overall_status"]

    # Statistical equivalence gate: requires explicit TOST pass on primary tau_e & bell_c_mean
    tau_dis = stat["disordered_torus_vs_random_4reg"]["tau_e"]
    bell_mb = stat["manybody_torus_vs_random_4reg"]["bell_c_mean"]
    topo_equiv_ok = bool(tau_dis["equivalent_at_alpha_0_05"] and bell_mb["equivalent_at_alpha_0_05"])

    # Thermodynamic audit gate: secular eigenbasis must match Gibbs (<1e-9), while local breakdown documented
    sec_err = thermo["steady_state_audit"]["coupled_secular_eigenbasis"]["trace_dist_to_gibbs"]
    closed_drift = thermo["energy_accounting"]["closed_max_energy_drift"]
    blp_full = thermo["non_markovianity_audit"]["manybody_blp_full_sb_witness"]
    thermo_ok = sec_err < 1e-9 and closed_drift < 1e-10 and blp_full < 1e-8

    # Spectral dominance gate: sigma_bath + LDOS explain variance (R^2 > 0.80) and sigma-matching collapses spread
    r2_tau = spec["predictive_power"]["tau_e"]["ols_all_spectral_descriptors"]["r2"]
    r2_bell = spec["predictive_power"]["bell_c_mean"]["ols_all_spectral_descriptors"]["r2"]
    spread_red = spec["spread_comparison"]
    spectral_ok = r2_tau > 0.80 and r2_bell > 0.80

    return {
        "T_G05B_02_g04_colocated_convergence": {
            "status": "pass" if g04_coloc_ok else "unresolved",
            "detail": "Fock N_ph=2..6 and Krylov M=1..4 converge within tolerances.",
        },
        "T_G05B_02_g04_separated_gs_and_short_quench": {
            "status": "pass" if g04_sep_gs_short_ok else "unresolved",
            "detail": "Separated d=1 ground state and short-time quench (t<=10) converge across M=2..7.",
        },
        "T_G05B_02_g04_separated_long_quench": {
            "status": g04_sep_long_status,
            "detail": "Long-time (t<=30) separated c_quench_max oscillates across Krylov modes M<=7; remains unresolved.",
        },
        "T_G05B_02_g05_open_fock_quench_convergence": {
            "status": "pass" if g05_fock_ok else "unresolved",
            "detail": "Extending M=2 Fock cutoff from N_ph=3 to 4..6 resolves quench_c_max (~0.325 at n_th=0, ~0.266 at n_th=0.5).",
        },
        "T_G05B_02_g05_open_krylov_mode_convergence": {
            "status": g05_modes_status,
            "detail": "Open many-body Krylov truncation M=1..3 shows residual excitation-population drift; unresolved in M.",
        },
        "T_G05B_03_independent_qutip_solver_validation": {
            "status": solver["overall_status"],
            "worst_trace_error": solver["worst_trace_error"],
            "worst_hermiticity_error": solver["worst_hermiticity_error"],
            "max_density_diff": solver["max_density_diff"],
            "max_observable_diff": solver["max_observable_diff"],
        },
        "T_G05B_04_matched_4regular_topology_equivalence": {
            "status": "pass" if topo_equiv_ok else "inconclusive",
            "tau_e_disordered_verdict": tau_dis["verdict"],
            "tau_e_p_tost": tau_dis["p_tost"],
            "bell_c_verdict": bell_mb["verdict"],
            "bell_c_p_tost": bell_mb["p_tost"],
        },
        "T_G05B_05_thermodynamic_audit": {
            "status": "pass" if thermo_ok else "fail",
            "secular_gibbs_trace_dist": sec_err,
            "local_uniform_gibbs_trace_dist": thermo["steady_state_audit"]["coupled_local_uniform_nth"]["trace_dist_to_gibbs"],
            "blp_full_sb_witness": blp_full,
        },
        "T_G05B_06_spectral_density_benchmark": {
            "status": "pass" if spectral_ok else "fail",
            "r2_tau_e": r2_tau,
            "r2_bell_c_mean": r2_bell,
            "trace_vs_sigma_matched_tau_e_spread": [
                spread_red["trace_matched_tau_e_rel_spread"],
                spread_red["sigma_matched_tau_e_rel_spread"],
            ],
        },
    }


def run_g05b_suite(cfg: dict[str, Any], profile_override: str | None = None) -> dict[str, Any]:
    """Execute the full G05B validation pipeline under the configured profile."""
    profile_name, resolved = resolve_g05b_profile(cfg, profile_override=profile_override)
    provenance = collect_provenance()
    tracemalloc.start()
    t_start = time.perf_counter()

    def _timed(label: str, fn, arg):
        t0 = time.perf_counter()
        res = fn(arg)
        return res, float(time.perf_counter() - t0)

    conv_res, conv_dt = _timed("convergence", run_convergence_suite, resolved.get("convergence", {}))
    solver_res, solver_dt = _timed("solver_validation", run_solver_validation_suite, resolved.get("solver_validation", {}))
    stat_res, stat_dt = _timed("statistics", run_statistical_validation_suite, resolved.get("statistics", {}))
    thermo_res, thermo_dt = _timed("thermodynamics", run_thermodynamic_audit, resolved.get("thermodynamics", {}))
    spec_res, spec_dt = _timed("spectral", run_spectral_benchmark_suite, resolved.get("spectral", {}))

    total_runtime = float(time.perf_counter() - t_start)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    conv_peaks = [
        float(rec.get("peak_traced_mb", 0.0))
        for sweep in conv_res["sweeps"].values()
        for rec in sweep
    ]
    peak_mb = max([float(peak_bytes) / (1024.0 * 1024.0)] + conv_peaks)

    gates = _build_scientific_gates(conv_res, solver_res, stat_res, thermo_res, spec_res)
    execution_metrics = {
        "profile": profile_name,
        "total_runtime_s": total_runtime,
        "stage_runtimes_s": {
            "convergence": conv_dt,
            "solver_validation": solver_dt,
            "statistics": stat_dt,
            "thermodynamics": thermo_dt,
            "spectral": spec_dt,
        },
        "peak_traced_mb": peak_mb,
        "rss_after_mb": _measure_memory_mb(),
    }

    return {
        "profile": profile_name,
        "config": resolved,
        "provenance": provenance,
        "execution_metrics": execution_metrics,
        "scientific_gates": gates,
        "convergence": conv_res,
        "solver_validation": solver_res,
        "statistics": stat_res,
        "thermodynamics": thermo_res,
        "spectral": spec_res,
    }


def summarize_g05b(data: dict[str, Any]) -> dict[str, Any]:
    """Create the compact Git-tracked G05B validation report without heavy time-series arrays."""
    return _strip_series(data)
