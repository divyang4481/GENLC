"""Configuration-driven experiment entry point."""
import argparse
import importlib
import json
from pathlib import Path
import yaml
from genlc.coupling import run_g03_suite
from genlc.g05b import run_g05b_suite, summarize_g05b
from genlc.g05c import run_g05c_suite, summarize_g05c
from genlc.g05d import run_g05d_suite, summarize_g05d
from genlc.g05dr import run_g05dr_suite, summarize_g05dr
from genlc.g05dr2 import run_g05dr2_suite, summarize_g05dr2
from genlc.g05dr3 import run_g05dr3_suite, summarize_g05dr3
from genlc.g05dr4 import run_g05dr4_suite, summarize_g05dr4
from genlc.g06a import run_g06a_suite, summarize_g06a
from genlc.g06ar import run_g06ar_suite, summarize_g06ar
from genlc.g06b import run_g06b_suite, summarize_g06b
from genlc.g06br import run_g06br_suite, summarize_g06br
from genlc.g06br2 import run_g06br2_suite, summarize_g06br2
from genlc.g06br3 import run_g06br3_suite, summarize_g06br3
from genlc.g06c import run_g06c_suite, summarize_g06c
from genlc.g06cr import run_g06cr_suite, summarize_g06cr
from genlc.g06d import run_g06d_suite, summarize_g06d
from genlc.g06e import run_g06e_suite, summarize_g06e
from genlc.g06er import run_g06er_suite, summarize_g06er
from genlc.g06f import run_g06f_suite, summarize_g06f
from genlc.g06fr import run_g06fr_suite, summarize_g06fr
from genlc.g06g import run_g06g_suite, summarize_g06g
from genlc.g07a import run_g07a_suite, summarize_g07a
from genlc.g07b import run_g07b_suite, summarize_g07b
from genlc.g07c import run_g07c_suite, summarize_g07c
from genlc.g08a import run_g08a_suite, summarize_g08a
from genlc.g08b import run_g08b_suite, summarize_g08b
from genlc.g08c import run_g08c_suite, summarize_g08c
from genlc.g09a import run_g09a_suite, summarize_g09a
from genlc.geometry import spectrum
from genlc.hybrid import eigenmodes
from genlc.manybody import run_g04_suite
from genlc.open_systems import run_g05_suite



# name -> (module, function, artifact path, report path)
NEXT_STAGES: dict[str, tuple[str, str, str, str]] = {
    "audit05": ("audit05", "run_audit05", "artifacts/audit05/audit05_results.json", "reports/audit05_corrections.json"),
    "g08d": ("g08d", "run_g08d_suite", "artifacts/g08d/g08d_results.json", "reports/g08d_exact_count_geometry.json"),
    "g06h": ("g06h", "assemble_g06dr2_g06h", "artifacts/g06h/g06h_results.json", "reports/g06dr2_g06h_hyperfine_phonon.json"),
    "g06fr2": ("g06fr2", "run_g06fr2_suite", "artifacts/g06fr2/g06fr2_results.json", "reports/g06fr2_coherence_prediction.json"),
    "g05dr5": ("g05dr5", "run_g05dr5_suite", "artifacts/g05dr5/g05dr5_results.json", "reports/g05dr5_quantum_closure.json"),
    "q01": ("quantum_register", "run_q01_suite", "artifacts/q01/q01_results.json", "reports/q01_register.json"),
    "q02": ("quantum_gates", "run_q02_suite", "artifacts/q02/q02_results.json", "reports/q02_gates_fidelity.json"),
    "q03": ("quantum_storage", "run_q03_suite", "artifacts/q03/q03_results.json", "reports/q03_geometry_storage.json"),
    "g10a": ("g10a", "run_g10a_suite", "artifacts/g10a/g10a_results.json", "reports/g10a_diamond_vs_sic.json"),
    # AUDIT06 -> DOC05 package (branch genlc-predictive-physics-quantum-processor)
    "audit06": ("audit06", "run_audit06", "artifacts/audit06/audit06_results.json", "reports/audit06_corrections.json"),
    "g06hr": ("g06hr", "run_g06hr", "artifacts/g06hr/g06hr_results.json", "reports/g06hr_tensor_derivatives.json"),
    "g08e": ("g08e", "run_g08e_suite", "artifacts/g08e/g08e_results.json", "reports/g08e_revival_geometry_confirmation.json"),
    "g06i": ("g06i", "run_g06i_suite", "artifacts/g06i/g06i_results.json", "reports/g06i_spin_phonon_relaxation.json"),
    "g06fr3": ("g06fr3", "run_g06fr3_suite", "artifacts/g06fr3/g06fr3_results.json", "reports/g06fr3_physical_noise_coherence.json"),
    "g05dr6": ("g05dr6", "run_g05dr6_suite", "artifacts/g05dr6/g05dr6_results.json", "reports/g05dr6_2d_refinement.json"),
    "q04": ("q04", "run_q04_suite", "artifacts/q04/q04_results.json", "reports/q04_universal_gates.json"),
    "q05": ("qpu", "run_q05_suite", "artifacts/q05/q05_results.json", "reports/q05_qpu_register.json"),
    "q06": ("q06", "run_q06_suite", "artifacts/q06/q06_results.json", "reports/q06_geometry_optimization.json"),
    "g09b": ("g09b", "run_g09b_suite", "artifacts/g09b/g09b_results.json", "reports/g09b_engineering_proposals.json"),
    "eng04": ("eng04", "run_eng04_suite", "artifacts/eng04/eng04_results.json", "reports/eng04_engineering.json"),
}

def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _flatten_cases(obj):
    if isinstance(obj, dict):
        if "hermiticity_error" in obj:
            yield obj
        else:
            for val in obj.values():
                yield from _flatten_cases(val)


def _summarize_coupling(data: dict) -> dict:
    all_cases = list(_flatten_cases(data))
    strain_cases = [c for c in all_cases if c["kernel"] == "strain"]
    invariants = {
        "max_hermiticity_error": max(c["hermiticity_error"] for c in all_cases),
        "max_residual": max(c["residual"] for c in all_cases),
        "max_orthogonality_error": max(c["orthogonality_error"] for c in all_cases),
        "max_c_norm_error": max(c["c_norm_error"] for c in all_cases),
        "max_strain_zero_mode": max((c["g_ep_zero_mode"] for c in strain_cases), default=0.0),
    }

    def compact(c):
        return {
            "omega_p_eff": c["omega_p_eff"],
            "g_e_eff": c["g_e_eff"],
            "g_n_eff": c["g_n_eff"],
            "sigma_bath": c["sigma_bath"],
            "sigma_over_ge": c["sigma_over_ge"],
            "max_p3_full": c["max_p3_full"],
            "max_p3_3eff": c["max_p3_3eff"],
            "p3_mapping_diff": c["p3_mapping_diff"],
            "bright_eig_max_diff": c["bright_eig_max_diff"],
            "delta_g_en_sw": c["delta_g_en_sw"],
            "delta_g_en_exact": c["delta_g_en_exact"],
        }

    disp_top = data["dispersive_sweep"][max(data["dispersive_sweep"], key=float)]
    disp_torus_sw = disp_top["torus"]["delta_g_en_sw"]
    disp_rand_sw = disp_top["random_4reg"]["delta_g_en_sw"]
    disp_sw_rel_diff = (
        abs(disp_torus_sw - disp_rand_sw) / (0.5 * (abs(disp_torus_sw) + abs(disp_rand_sw)))
        if disp_torus_sw is not None and disp_rand_sw is not None and (abs(disp_torus_sw) + abs(disp_rand_sw)) > 0
        else 0.0
    )

    matched_spread = {}
    for kernel, geom_map in data["arm_c2_c3"].items():
        p3_vals = [d["max_p3_full"] for d in geom_map.values()]
        mean_p3 = sum(p3_vals) / len(p3_vals)
        torus_p3 = geom_map["torus"]["max_p3_full"]
        rand_p3 = geom_map["random_4reg"]["max_p3_full"]
        matched_spread[kernel] = {
            "all_geometries_rel_spread_p3": (max(p3_vals) - min(p3_vals)) / mean_p3 if mean_p3 else 0.0,
            "torus_vs_random_4reg_rel_diff_p3": abs(torus_p3 - rand_p3) / (0.5 * (torus_p3 + rand_p3)),
        }
    matched_spread["dispersive_torus_vs_random_4reg_rel_diff_sw"] = disp_sw_rel_diff

    return {
        "invariants": invariants,
        "arm_u": {k: {g: compact(v) for g, v in m.items()} for k, m in data["arm_u"].items()},
        "arm_c1": {k: {g: compact(v) for g, v in m.items()} for k, m in data["arm_c1"].items()},
        "arm_c2_c3": {k: {g: compact(v) for g, v in m.items()} for k, m in data["arm_c2_c3"].items()},
        "square_roles": {
            role: {arm: {k: compact(v) for k, v in km.items()} for arm, km in arms.items()}
            for role, arms in data["square_roles"].items()
        },
        "arm_c4": {name: compact(v) for name, v in data["arm_c4"].items()},
        "stiffness_sweep": {k: {ker: compact(v) for ker, v in km.items()} for k, km in data["stiffness_sweep"].items()},
        "dispersive_sweep": {p: {g: compact(v) for g, v in gm.items()} for p, gm in data["dispersive_sweep"].items()},
        "scaling_c2_c3": {g: compact(v) for g, v in data["scaling_c2_c3"].items()},
        "matched_spread": matched_spread,
    }


def _summarize_manybody(data: dict) -> dict:
    all_cases = list(_flatten_cases(data))
    invariants = {
        "max_hermiticity_error": max(c["hermiticity_error"] for c in all_cases),
        "max_residual": max(c["residual"] for c in all_cases),
        "max_trace_error": max(c["max_trace_error"] for c in all_cases),
    }

    def rel_spread(group: dict, key: str) -> float:
        vals = [v[key] for v in group.values()]
        mean = sum(vals) / len(vals)
        return (max(vals) - min(vals)) / mean if mean > 1e-12 else 0.0

    def rel_pair_diff(group: dict, key: str) -> float:
        a = group["torus"][key]
        b = group["random_4reg"][key]
        avg = 0.5 * (abs(a) + abs(b))
        return abs(a - b) / avg if avg > 1e-12 else 0.0

    summary = {
        "invariants": invariants,
        "fock_convergence": data["fock_convergence"],
        "mode_convergence": data["mode_convergence"],
        "separated_mode_convergence": data["separated_mode_convergence"],
        "ablations": data["ablations"],
        "colocated_rabi": data["colocated_rabi"],
        "colocated_rwa": data["colocated_rwa"],
        "baseline_3mode_rabi": data["baseline_3mode_rabi"],
        "separated_d1": data["separated_d1"],
        "separated_d2": data["separated_d2"],
        "spread_metrics": {
            "colocated_rabi_rel_spread_c_gs": rel_spread(data["colocated_rabi"], "c_gs"),
            "colocated_rabi_rel_spread_c_quench_max": rel_spread(data["colocated_rabi"], "c_quench_max"),
            "colocated_rabi_rel_spread_s_en_gs": rel_spread(data["colocated_rabi"], "s_en_gs"),
            "colocated_rwa_rel_spread_c_quench_max": rel_spread(data["colocated_rwa"], "c_quench_max"),
            "separated_d1_rel_spread_s_en_gs": rel_spread(data["separated_d1"], "s_en_gs"),
            "separated_d1_torus_vs_rand4_s_en_gs": rel_pair_diff(data["separated_d1"], "s_en_gs"),
            "separated_d1_rel_spread_c_quench_max_unconverged": rel_spread(data["separated_d1"], "c_quench_max"),
            "separated_d2_rel_spread_s_en_gs": rel_spread(data["separated_d2"], "s_en_gs"),
            "separated_d2_torus_vs_rand4_s_en_gs": rel_pair_diff(data["separated_d2"], "s_en_gs"),
            "separated_d2_rel_spread_c_quench_max_unconverged": rel_spread(data["separated_d2"], "c_quench_max"),
        },
    }
    return summary


def _flatten_open_cases(obj):
    if isinstance(obj, dict):
        if "max_trace_error" in obj:
            yield obj
        else:
            for val in obj.values():
                yield from _flatten_open_cases(val)


def _summarize_open(data: dict) -> dict:
    all_cases = list(_flatten_open_cases(data))
    invariants = {
        "max_trace_error": max(c["max_trace_error"] for c in all_cases),
        "max_hermiticity_error": max(c["max_hermiticity_error"] for c in all_cases),
        "min_density_eigenvalue": min(c["min_density_eigenvalue"] for c in all_cases),
    }

    def rel_spread_vals(vals: list[float]) -> float:
        mean = sum(vals) / len(vals)
        return (max(vals) - min(vals)) / mean if abs(mean) > 1e-12 else 0.0

    def rel_pair(a: float, b: float) -> float:
        avg = 0.5 * (abs(a) + abs(b))
        return abs(a - b) / avg if avg > 1e-12 else 0.0

    geoms = ["line", "ring", "square", "torus", "random_4reg"]
    clean_d0 = data["disorder_ensembles"]["0.0"]
    strong_dw = data["disorder_ensembles"][max(data["disorder_ensembles"], key=float)]
    mb_geom = {g: data["manybody_matched"][g] for g in geoms}

    spread_metrics = {
        "clean_open_rel_spread_tau_e": rel_spread_vals([clean_d0[g]["stats"]["tau_e"]["mean"] for g in geoms]),
        "clean_open_torus_vs_rand4_tau_e": rel_pair(
            clean_d0["torus"]["stats"]["tau_e"]["mean"], clean_d0["random_4reg"]["stats"]["tau_e"]["mean"]
        ),
        "clean_open_rel_spread_backflow_e": rel_spread_vals(
            [clean_d0[g]["stats"]["backflow_e"]["mean"] for g in geoms]
        ),
        "strong_disorder_rel_spread_tau_e": rel_spread_vals([strong_dw[g]["stats"]["tau_e"]["mean"] for g in geoms]),
        "strong_disorder_rel_spread_bright_ipr": rel_spread_vals(
            [strong_dw[g]["stats"]["bright_ipr"]["mean"] for g in geoms]
        ),
        "manybody_open_rel_spread_bell_c_mean": rel_spread_vals([mb_geom[g]["bell_c_mean"] for g in geoms]),
        "manybody_open_torus_vs_rand4_bell_c_mean": rel_pair(
            mb_geom["torus"]["bell_c_mean"], mb_geom["random_4reg"]["bell_c_mean"]
        ),
        "manybody_open_rel_spread_quench_c_max": rel_spread_vals([mb_geom[g]["quench_c_max"] for g in geoms]),
    }

    return {
        "invariants": invariants,
        "ablations": data["ablations"],
        "damping_sweep": data["damping_sweep"],
        "disorder_ensembles": data["disorder_ensembles"],
        "narrow_band_disorder": data["narrow_band_disorder"],
        "manybody_convergence": data["manybody_convergence"],
        "manybody_matched": data["manybody_matched"],
        "manybody_thermal": data["manybody_thermal"],
        "spread_metrics": spread_metrics,
    }


def run(params, stage, profile=None):
    if stage in ("geometry", "all"):
        side = int(params["geometry"]["grid_side"])
        data = {kind: spectrum(kind, side) for kind in ("line", "ring", "square")}
        write("artifacts/geometry/spectra.json", data)
        write("reports/geometry.json", {kind: {k: v for k, v in d.items() if k != "eigenvalues"} for kind, d in data.items()})
    if stage in ("hybrid", "all"):
        cfg = params["hybrid"]
        f, g = cfg["frequencies"], cfg["couplings"]
        arms = {"full": g, "uncoupled": [0, 0, 0], "en_only": [g[0], 0, 0],
                "ep_only": [0, g[1], 0], "np_only": [0, 0, g[2]]}
        data = {name: eigenmodes(f, c) for name, c in arms.items()}
        write("artifacts/hybrid/modes.json", data)
        write("reports/hybrid.json", {k: {"max_p3": max(v["p3"]), "residual": v["residual"],
              "orthogonality_error": v["orthogonality_error"]} for k, v in data.items()})
    if stage in ("coupling", "all"):
        data = run_g03_suite(params["coupling"])
        write("artifacts/coupling/effective_models.json", data)
        write("reports/coupling.json", _summarize_coupling(data))
    if stage in ("manybody", "all"):
        data = run_g04_suite(params["manybody"])
        write("artifacts/manybody/manybody_results.json", data)
        write("reports/manybody.json", _summarize_manybody(data))
    if stage in ("open", "all"):
        data = run_g05_suite(params["open"])
        write("artifacts/open/open_results.json", data)
        write("reports/open.json", _summarize_open(data))
    if stage in ("g05b", "all"):
        data = run_g05b_suite(params["g05b"], profile_override=profile)
        write("artifacts/g05b/g05b_results.json", data)
        write("reports/g05b_validation.json", summarize_g05b(data))
    if stage in ("g05c", "all"):
        data = run_g05c_suite(params["g05c"], profile_override=profile)
        write("artifacts/g05c/g05c_results.json", data)
        write("reports/g05c_closure.json", summarize_g05c(data))
    if stage in ("g06a", "all"):
        data = run_g06a_suite(params.get("g06a", {}))
        write("artifacts/g06a/g06a_results.json", data)
        write("reports/g06a_nv_calibration.json", summarize_g06a(data))
    if stage in ("g06ar", "all"):
        data = run_g06ar_suite(params.get("g06ar", {}))
        write("artifacts/g06ar/g06ar_results.json", data)
        write("reports/g06ar_validation.json", summarize_g06ar(data))
    if stage in ("g05d", "all"):
        data = run_g05d_suite(params.get("g05d", {}), profile_override=profile)
        write("artifacts/g05d/g05d_results.json", data)
        write("reports/g05d_convergence.json", summarize_g05d(data))
    if stage in ("g06b", "all"):
        data = run_g06b_suite(params.get("g06b", {}), profile_override=profile)
        write("artifacts/g06b/g06b_results.json", data)
        write("reports/g06b_material.json", summarize_g06b(data))
    if stage in ("g06br", "all"):
        data = run_g06br_suite(params.get("g06br", {}), profile_override=profile)
        write("artifacts/g06br/g06br_results.json", data)
        write("reports/g06br_convergence.json", summarize_g06br(data))
    if stage in ("g05dr", "all"):
        data = run_g05dr_suite(params.get("g05dr", {}), profile_override=profile)
        write("artifacts/g05dr/g05dr_results.json", data)
        write("reports/g05dr_joint_convergence.json", summarize_g05dr(data))
    if stage in ("g06c", "all"):
        data = run_g06c_suite(params.get("g06c", {}), profile_override=profile)
        write("artifacts/g06c/g06c_results.json", data)
        write("reports/g06c_defect_material.json", summarize_g06c(data))
    if stage in ("g06cr", "all"):
        data = run_g06cr_suite(params.get("g06cr", {}), profile_override=profile)
        write("artifacts/g06cr/g06cr_results.json", data)
        write("reports/g06cr_defect_results.json", summarize_g06cr(data))
    if stage in ("g05dr2", "all"):
        data = run_g05dr2_suite(params.get("g05dr2", {}), profile_override=profile)
        write("artifacts/g05dr2/g05dr2_results.json", data)
        write("reports/g05dr2_quantum_closure.json", summarize_g05dr2(data))
    if stage in ("g06br2", "all"):
        data = run_g06br2_suite(params.get("g06br2", {}), profile_override=profile)
        write("artifacts/g06br2/g06br2_results.json", data)
        write("reports/g06br2_phonon_convergence.json", summarize_g06br2(data))
    if stage in ("g07a", "all"):
        data = run_g07a_suite(params.get("g07a", {}), profile_override=profile)
        write("artifacts/g07a/g07a_results.json", data)
        write("reports/g07a_data_validation.json", summarize_g07a(data))
    if stage in ("g05dr3", "all"):
        data = run_g05dr3_suite(params.get("g05dr3", {}), profile_override=profile)
        write("artifacts/g05dr3/g05dr3_results.json", data)
        write("reports/g05dr3_quantum_closure.json", summarize_g05dr3(data))
    if stage in ("g06br3", "all"):
        data = run_g06br3_suite(params.get("g06br3", {}), profile_override=profile)
        write("artifacts/g06br3/g06br3_results.json", data)
        write("reports/g06br3_phonon_convergence.json", summarize_g06br3(data))
    if stage in ("g06d", "all"):
        data = run_g06d_suite(params.get("g06d", {}), profile_override=profile)
        write("artifacts/g06d/g06d_results.json", data)
        write("reports/g06d_spin_hamiltonian.json", summarize_g06d(data))
    if stage in ("g06e", "all"):
        data = run_g06e_suite(params.get("g06e", {}), profile_override=profile)
        write("artifacts/g06e/g06e_results.json", data)
        write("reports/g06e_spin_phonon.json", summarize_g06e(data))
    if stage in ("g06f", "all"):
        data = run_g06f_suite(params.get("g06f", {}), profile_override=profile)
        write("artifacts/g06f/g06f_results.json", data)
        write("reports/g06f_quantum_dynamics.json", summarize_g06f(data))
    if stage in ("g07b", "all"):
        data = run_g07b_suite(params.get("g07b", {}), profile_override=profile)
        write("artifacts/g07b/g07b_results.json", data)
        write("reports/g07b_independent_validation.json", summarize_g07b(data))
    if stage in ("g08a", "all"):
        data = run_g08a_suite(params.get("g08a", {}), profile_override=profile)
        write("artifacts/g08a/g08a_results.json", data)
        write("reports/g08a_inverse_design.json", summarize_g08a(data))
    if stage in ("g08b", "all"):
        data = run_g08b_suite(params.get("g08b", {}), profile_override=profile)
        write("artifacts/g08b/g08b_results.json", data)
        write("reports/g08b_material_screening.json", summarize_g08b(data))
    if stage in ("g06er", "all"):
        data = run_g06er_suite(params.get("g06er", {}), profile_override=profile)
        write("artifacts/g06er/g06er_results.json", data)
        write("reports/g06er_spin_phonon_tensors.json", summarize_g06er(data))
    if stage in ("g06g", "all"):
        data = run_g06g_suite(params.get("g06g", {}), profile_override=profile)
        write("artifacts/g06g/g06g_results.json", data)
        write("reports/g06g_advanced_spin_phonon.json", summarize_g06g(data))
    if stage in ("g06fr", "all"):
        data = run_g06fr_suite(params.get("g06fr", {}), profile_override=profile)
        write("artifacts/g06fr/g06fr_results.json", data)
        write("reports/g06fr_decoherence_budget.json", summarize_g06fr(data))
    if stage in ("g07c", "all"):
        data = run_g07c_suite(params.get("g07c", {}), profile_override=profile)
        write("artifacts/g07c/g07c_results.json", data)
        write("reports/g07c_independent_validation.json", summarize_g07c(data))
    if stage in ("g08c", "all"):
        data = run_g08c_suite(params.get("g08c", {}), profile_override=profile)
        write("artifacts/g08c/g08c_results.json", data)
        write("reports/g08c_geometry_vs_isotope.json", summarize_g08c(data))
    if stage in ("g09a", "all"):
        data = run_g09a_suite(params.get("g09a", {}), profile_override=profile)
        write("artifacts/g09a/g09a_results.json", data)
        write("reports/g09a_engineering_spec.json", summarize_g09a(data))
    if stage in ("g05dr4", "all"):
        data = run_g05dr4_suite(params.get("g05dr4", {}), profile_override=profile)
        write("artifacts/g05dr4/g05dr4_results.json", data)
        write("reports/g05dr4_quantum_closure.json", summarize_g05dr4(data))
    # --- genlc-next-quantum-materials-information work package (lazy imports; 'all' excludes
    # long external-DFT assembly unless its campaign outputs exist).
    for name, (module, func, artifact, report) in NEXT_STAGES.items():
        if stage in (name, "all"):
            mod = importlib.import_module(f"genlc.{module}")
            data = getattr(mod, func)(params.get(name, {}), profile_override=profile) if func != "assemble_g06dr2_g06h" else mod.assemble_g06dr2_g06h()
            write(artifact, data)
            write(report, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument(
        "--stage",
        choices=["geometry", "hybrid", "coupling", "manybody", "open", "g05b", "g05c", "g06a", "g06ar", "g05d", "g06b", "g06br", "g05dr", "g06c", "g06cr", "g05dr2", "g06br2", "g07a", "g05dr3", "g06br3", "g06d", "g06e", "g06f", "g07b", "g08a", "g08b", "g06er", "g06g", "g06fr", "g07c", "g08c", "g09a", "g05dr4", *NEXT_STAGES.keys(), "all"],
        default="all",
    )
    parser.add_argument(
        "--profile",
        choices=["smoke", "standard", "extended"],
        default=None,
        help="Optional profile override for g05b.",
    )
    args = parser.parse_args()
    with open(args.params, encoding="utf-8") as stream:
        run(yaml.safe_load(stream), args.stage, profile=args.profile)


if __name__ == "__main__":
    main()
