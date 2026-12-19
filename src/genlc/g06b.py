"""G06B: First-principles bulk diamond DFT, phonons & physical material graph orchestrator."""
from __future__ import annotations

import math
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np
import yaml

from genlc.convergence import _measure_memory_mb
from genlc.first_principles.convergence import summarize_energy_convergence
from genlc.first_principles.crystal import birch_murnaghan_fit, diamond_primitive_cell, verify_pseudopotential
from genlc.first_principles.dynamical_matrix import summarize_phonon_spectrum
from genlc.first_principles.electronic_structure import analyze_band_structure
from genlc.first_principles.material_graph import build_physical_material_graph
from genlc.first_principles.phonopy_runner import run_bulk_diamond_phonopy
from genlc.first_principles.qe_runner import (
    detect_qe_runtime,
    parse_qe_output,
    run_pw_x,
    windows_to_wsl_path,
    write_qe_scf_input,
)
from genlc.g05b import collect_provenance


def _load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def run_g06b_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    """Execute bulk diamond Quantum ESPRESSO + Phonopy pipeline (honestly NOT_RUN if unavailable)."""
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    mat_cfg = _load_yaml(cfg.get("material_config", "configs/materials/bulk_diamond.yaml"))
    qe_cfg = _load_yaml(cfg.get("qe_config", "configs/first_principles/qe.yaml"))
    ph_cfg = _load_yaml(cfg.get("phonopy_config", "configs/first_principles/phonopy.yaml"))

    provenance = collect_provenance()
    tracemalloc.start()
    t0 = time.perf_counter()

    pseudo_dir = Path(qe_cfg["runner"]["pseudo_dir"])
    pseudo_file = str(qe_cfg["runner"]["pseudo_file"])
    pseudo_path = pseudo_dir / pseudo_file
    pseudo_info = verify_pseudopotential(pseudo_path)

    runtime = detect_qe_runtime(
        use_wsl_on_windows=bool(qe_cfg["runner"].get("use_wsl_on_windows", True)),
        wsl_distro=str(qe_cfg["runner"].get("wsl_distro", "Ubuntu")),
    )
    work_dir = Path(qe_cfg["runner"]["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    n_threads = int(qe_cfg["runner"].get("n_threads", 4))

    if not runtime["available"] or not (pseudo_info["exists"] and pseudo_info["is_upf"]):
        runtime_s = float(time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        reason = "pw.x unavailable" if not runtime["available"] else f"Missing/invalid UPF: {pseudo_path}"
        return {
            "milestone": "G06B",
            "profile": profile,
            "status": "NOT_RUN",
            "reason": reason,
            "provenance": provenance,
            "execution_metrics": {
                "total_runtime_s": runtime_s,
                "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
                "rss_after_mb": _measure_memory_mb(),
            },
            "runtime_detection": runtime,
            "pseudopotential": pseudo_info,
            "scientific_gates": {
                k: {"status": "NOT_RUN", "detail": reason}
                for k in (
                    "G06B_1_qe_scf_and_convergence",
                    "G06B_2_eos_lattice_and_bulk_modulus",
                    "G06B_3_electronic_band_structure",
                    "G06B_4_phonopy_dispersion_and_stability",
                    "G06B_5_physical_material_graph",
                )
            },
        }

    pseudo_dir_runner = (
        windows_to_wsl_path(pseudo_dir) if runtime["mode"] == "wsl2" else str(pseudo_dir.resolve())
    )
    a_ref = float(mat_cfg["crystal"]["lattice_constant_angstrom"]["value"])
    mass_amu = float(mat_cfg["isotopes"]["selected_mass_amu"])
    qp_prof = qe_cfg["profiles"][profile]
    ph_prof = ph_cfg["profiles"][profile]
    ecut_mult = float(qe_cfg["scf"]["ecutrho_multiplier"])
    ecut_main = float(qp_prof["ecutwfc_ry"])
    k_main = tuple(int(x) for x in qp_prof["k_mesh"])

    prim = diamond_primitive_cell(a0_angstrom=a_ref, mass_amu=mass_amu)

    # 1. Cutoff convergence sweep
    ecut_sweep = []
    for ec in qp_prof["ecutwfc_sweep_ry"]:
        in_f = work_dir / f"conv_ecut_{int(ec)}.in"
        out_f = work_dir / f"conv_ecut_{int(ec)}.out"
        write_qe_scf_input(
            in_f, prim["cell_angstrom"], prim["symbols"], prim["positions_angstrom"],
            pseudo_dir_runner, pseudo_file, ecutwfc_ry=float(ec), ecutrho_ry=float(ec) * ecut_mult,
            k_mesh=(4, 4, 4), conv_thr=1.0e-9, prefix=f"dia_ec_{int(ec)}", outdir="./tmp", mass_amu=mass_amu,
        )
        rr = run_pw_x(in_f, out_f, runtime, n_threads=n_threads)
        if rr["status"] == "PASS":
            parsed = parse_qe_output(out_f, n_atoms=2)
            ecut_sweep.append({"ecutwfc_ry": float(ec), "energy_per_atom_ev": parsed["energy_per_atom_ev"], "pressure_gpa": parsed["pressure_gpa"]})
        else:
            ecut_sweep.append({"ecutwfc_ry": float(ec), "status": "FAIL", "detail": rr})
    ecut_conv = summarize_energy_convergence(
        [x for x in ecut_sweep if "energy_per_atom_ev" in x],
        energy_tol_mev_per_atom=float(qe_cfg["convergence"]["energy_tol_mev_per_atom"]),
    )

    # 2. k-point convergence sweep
    k_sweep = []
    for km in qp_prof["k_mesh_sweep"]:
        kt = tuple(int(x) for x in km)
        tag = f"{kt[0]}x{kt[1]}x{kt[2]}"
        in_f = work_dir / f"conv_k_{tag}.in"
        out_f = work_dir / f"conv_k_{tag}.out"
        write_qe_scf_input(
            in_f, prim["cell_angstrom"], prim["symbols"], prim["positions_angstrom"],
            pseudo_dir_runner, pseudo_file, ecutwfc_ry=ecut_main, ecutrho_ry=ecut_main * ecut_mult,
            k_mesh=kt, conv_thr=1.0e-9, prefix=f"dia_k_{tag}", outdir="./tmp", mass_amu=mass_amu,
        )
        rr = run_pw_x(in_f, out_f, runtime, n_threads=n_threads)
        if rr["status"] == "PASS":
            parsed = parse_qe_output(out_f, n_atoms=2)
            k_sweep.append({"k_mesh": list(kt), "energy_per_atom_ev": parsed["energy_per_atom_ev"], "pressure_gpa": parsed["pressure_gpa"]})
        else:
            k_sweep.append({"k_mesh": list(kt), "status": "FAIL", "detail": rr})
    k_conv = summarize_energy_convergence(
        [x for x in k_sweep if "energy_per_atom_ev" in x],
        energy_tol_mev_per_atom=float(qe_cfg["convergence"]["energy_tol_mev_per_atom"]),
    )

    # 3. Birch-Murnaghan Equation of State (equilibrium a0 and bulk modulus B0)
    eos_points = []
    for sc in qp_prof["lattice_scales"]:
        a_sc = a_ref * float(sc)
        c_sc = diamond_primitive_cell(a0_angstrom=a_sc, mass_amu=mass_amu)
        in_f = work_dir / f"eos_{sc:.4f}.in"
        out_f = work_dir / f"eos_{sc:.4f}.out"
        write_qe_scf_input(
            in_f, c_sc["cell_angstrom"], c_sc["symbols"], c_sc["positions_angstrom"],
            pseudo_dir_runner, pseudo_file, ecutwfc_ry=ecut_main, ecutrho_ry=ecut_main * ecut_mult,
            k_mesh=k_main, conv_thr=1.0e-9, prefix=f"dia_eos_{sc:.4f}", outdir="./tmp", mass_amu=mass_amu,
        )
        rr = run_pw_x(in_f, out_f, runtime, n_threads=n_threads)
        if rr["status"] == "PASS":
            parsed = parse_qe_output(out_f, n_atoms=2)
            eos_points.append({
                "scale": float(sc),
                "a_angstrom": float(a_sc),
                "volume_angstrom3": c_sc["volume_angstrom3"],
                "total_energy_ev": parsed["total_energy_ev"],
                "pressure_gpa": parsed["pressure_gpa"],
            })
    eos_fit = birch_murnaghan_fit(
        np.array([p["volume_angstrom3"] for p in eos_points]),
        np.array([p["total_energy_ev"] for p in eos_points]),
    ) if len(eos_points) >= 3 else {"a0_angstrom": a_ref, "b0_gpa": None, "rmse_ev": None}
    a_eq = float(eos_fit["a0_angstrom"])

    # 4. Converged SCF + Band structure along Gamma-X-W-K-Gamma-L at equilibrium a_eq
    prim_eq = diamond_primitive_cell(a0_angstrom=a_eq, mass_amu=mass_amu)
    scf_in = work_dir / "diamond_eq_scf.in"
    scf_out = work_dir / "diamond_eq_scf.out"
    write_qe_scf_input(
        scf_in, prim_eq["cell_angstrom"], prim_eq["symbols"], prim_eq["positions_angstrom"],
        pseudo_dir_runner, pseudo_file, ecutwfc_ry=ecut_main, ecutrho_ry=ecut_main * ecut_mult,
        k_mesh=k_main, conv_thr=1.0e-10, prefix="dia_eq", outdir="./tmp_eq",
        n_bands=int(qe_cfg["bands"]["n_bands"]), mass_amu=mass_amu,
    )
    rr_scf = run_pw_x(scf_in, scf_out, runtime, n_threads=n_threads)
    scf_parsed = parse_qe_output(scf_out, n_atoms=2) if rr_scf["status"] == "PASS" else {}

    npts_seg = int(qp_prof["n_points_per_segment"])
    path_coords = qe_cfg["bands"]["path_coords"]
    k_explicit = [(float(c[0]), float(c[1]), float(c[2]), float(npts_seg if i < len(path_coords) - 1 else 1)) for i, c in enumerate(path_coords)]
    bands_in = work_dir / "diamond_eq_bands.in"
    bands_out = work_dir / "diamond_eq_bands.out"
    write_qe_scf_input(
        bands_in, prim_eq["cell_angstrom"], prim_eq["symbols"], prim_eq["positions_angstrom"],
        pseudo_dir_runner, pseudo_file, ecutwfc_ry=ecut_main, ecutrho_ry=ecut_main * ecut_mult,
        conv_thr=1.0e-10, calculation="bands", prefix="dia_eq", outdir="./tmp_eq",
        n_bands=int(qe_cfg["bands"]["n_bands"]), k_points_explicit=k_explicit, k_points_mode="crystal_b",
        mass_amu=mass_amu, tprnfor=False, tstress=False,
    )
    rr_bands = run_pw_x(bands_in, bands_out, runtime, n_threads=n_threads)
    band_parsed = parse_qe_output(bands_out, n_atoms=2, require_energy=False) if rr_bands["status"] == "PASS" else {}
    band_summary = analyze_band_structure(band_parsed["bands_ev"], n_valence_bands=4) if band_parsed.get("bands_ev") else {"status": "FAIL"}

    # 5. Phonopy finite-displacement supercell phonons at equilibrium a_eq
    ph_raw = run_bulk_diamond_phonopy(
        a0_angstrom=a_eq,
        pseudo_dir_wsl=pseudo_dir_runner,
        pseudo_file=pseudo_file,
        runtime=runtime,
        work_dir=work_dir / "phonopy",
        supercell_dim=tuple(int(x) for x in ph_prof["supercell_dim"]),
        displacement_angstrom=float(ph_cfg["displacement_angstrom"]),
        ecutwfc_ry=float(ph_prof["ecutwfc_ry"]),
        k_mesh_supercell=tuple(int(x) for x in ph_prof["k_mesh_supercell"]),
        mesh=tuple(int(x) for x in ph_prof["mesh"]),
        band_n_points=int(ph_prof["band_n_points"]),
        mass_amu=mass_amu,
        n_threads=n_threads,
    )
    if ph_raw.get("status") == "PASS":
        ph_summary = summarize_phonon_spectrum(
            ph_raw,
            stability_tol_thz=float(ph_cfg["stability_min_freq_thz"]),
            asr_tol_thz=float(ph_cfg["asr_acoustic_tol_thz"]),
        )
        # 6. Physical material-to-graph representation
        mat_graph = build_physical_material_graph(
            np.asarray(ph_raw["force_constants_ev_a2"], dtype=float),
            np.asarray(ph_raw["supercell_positions_angstrom"], dtype=float),
            np.asarray(ph_raw["supercell_cell_angstrom"], dtype=float),
            np.asarray(ph_raw["supercell_masses_amu"], dtype=float),
        )
    else:
        ph_summary = {"status": ph_raw.get("status", "FAIL"), "detail": ph_raw}
        mat_graph = {"status": "NOT_RUN"}

    # 7. Independent experimental benchmark comparisons (with pre-registered PBE tolerances)
    exp = mat_cfg["experimental_benchmarks"]
    a_exp = float(exp["lattice_constant_angstrom"]["value"])
    a_err_rel = abs(a_eq - a_exp) / a_exp
    b_exp = float(exp["bulk_modulus_gpa"]["value"])
    b_err_rel = abs(float(eos_fit["b0_gpa"]) - b_exp) / b_exp if eos_fit.get("b0_gpa") is not None else None
    opt_exp = float(exp["optical_phonon_gamma_cm_inv"]["value"])
    opt_calc = ph_summary.get("optical_gamma_mean_cm_inv")
    opt_err_rel = abs(float(opt_calc) - opt_exp) / opt_exp if opt_calc is not None else None
    gap_exp = float(exp["indirect_band_gap_ev"]["value"])
    gap_calc = band_summary.get("indirect_ks_gap_ev")

    bm_comparison = {
        "lattice_constant_a0": {
            "dft_pbe_angstrom": a_eq,
            "exp_angstrom": a_exp,
            "rel_err": a_err_rel,
            "tol_rel": float(exp["lattice_constant_angstrom"]["pbe_tolerance_rel"]),
            "pass": bool(a_err_rel <= float(exp["lattice_constant_angstrom"]["pbe_tolerance_rel"])),
        },
        "bulk_modulus_b0": {
            "dft_pbe_gpa": eos_fit.get("b0_gpa"),
            "exp_gpa": b_exp,
            "rel_err": b_err_rel,
            "tol_rel": float(exp["bulk_modulus_gpa"]["pbe_tolerance_rel"]),
            "pass": bool(b_err_rel is not None and b_err_rel <= float(exp["bulk_modulus_gpa"]["pbe_tolerance_rel"])),
        },
        "optical_phonon_gamma": {
            "dft_pbe_cm_inv": opt_calc,
            "exp_cm_inv": opt_exp,
            "rel_err": opt_err_rel,
            "tol_rel": float(exp["optical_phonon_gamma_cm_inv"]["pbe_tolerance_rel"]),
            "pass": bool(opt_err_rel is not None and opt_err_rel <= float(exp["optical_phonon_gamma_cm_inv"]["pbe_tolerance_rel"])),
        },
        "indirect_band_gap_diagnostic": {
            "dft_pbe_ks_gap_ev": gap_calc,
            "exp_qp_gap_ev": gap_exp,
            "underestimate_ev": float(gap_exp - gap_calc) if gap_calc is not None else None,
            "note": "Kohn-Sham DFT-PBE gap is systematically below quasiparticle gap; NOT equated with 5.47 eV.",
        },
    }

    runtime_s = float(time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    gates = {
        "G06B_1_qe_scf_and_convergence": {
            "status": "PASS" if (ecut_conv["converged"] and k_conv["converged"]) else "UNRESOLVED",
            "detail": f"ecut diff={ecut_conv['last_diff_mev_per_atom']:.3f} meV/at, k diff={k_conv['last_diff_mev_per_atom']:.3f} meV/at (tol 1.0).",
        },
        "G06B_2_eos_lattice_and_bulk_modulus": {
            "status": "PASS" if (bm_comparison["lattice_constant_a0"]["pass"] and bm_comparison["bulk_modulus_b0"]["pass"]) else "FAIL",
            "detail": f"a0={a_eq:.4f} A (exp {a_exp}), B0={eos_fit.get('b0_gpa'):.1f} GPa (exp {b_exp}).",
        },
        "G06B_3_electronic_band_structure": {
            "status": "PASS" if band_summary.get("is_indirect") else "FAIL",
            "detail": f"PBE indirect KS gap={gap_calc:.3f} eV (exp QP {gap_exp} eV; systematic underestimate expected).",
        },
        "G06B_4_phonopy_dispersion_and_stability": {
            "status": "PASS" if (
                ph_raw.get("status") == "PASS"
                and ph_summary.get("dynamically_stable")
                and ph_summary.get("asr_satisfied")
                and bm_comparison["optical_phonon_gamma"]["pass"]
            ) else ("FAIL" if ph_raw.get("status") == "FAIL" else "UNRESOLVED"),
            "detail": f"Gamma opt={opt_calc:.1f} cm^-1 (exp {opt_exp}), stable={ph_summary.get('dynamically_stable')}, ASR={ph_summary.get('asr_satisfied')}.",
        },
        "G06B_5_physical_material_graph": {
            "status": "PASS" if isinstance(mat_graph, dict) and mat_graph.get("n_atoms", 0) > 0 else "FAIL",
            "detail": f"{mat_graph.get('n_atoms')} atoms, {mat_graph.get('n_degrees_of_freedom')} DOFs, long-range/NN ratio={mat_graph.get('long_range_over_nn_ratio', 0.0):.3f}.",
        },
    }

    return {
        "milestone": "G06B",
        "profile": profile,
        "status": "PASS" if all(g["status"] == "PASS" for g in gates.values()) else "PARTIAL",
        "provenance": provenance,
        "execution_metrics": {
            "total_runtime_s": runtime_s,
            "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "rss_after_mb": _measure_memory_mb(),
        },
        "runtime_detection": runtime,
        "pseudopotential": pseudo_info,
        "scientific_gates": gates,
        "convergence": {
            "ecut_sweep": ecut_sweep,
            "ecut_summary": ecut_conv,
            "k_sweep": k_sweep,
            "k_summary": k_conv,
        },
        "eos": {"points": eos_points, "birch_murnaghan_fit": eos_fit},
        "scf_equilibrium": {k: v for k, v in scf_parsed.items() if k not in ("bands_ev", "kpoints_cart")},
        "electronic_bands": {
            "summary": band_summary,
            "path_labels": qe_cfg["bands"]["path_labels"],
            "kpoints_cart": band_parsed.get("kpoints_cart", []),
            "bands_ev": band_parsed.get("bands_ev", []),
        },
        "phonons": {
            "status": ph_raw.get("status"),
            "summary": ph_summary,
            "n_displacements": ph_raw.get("n_displacements"),
            "supercell_n_atoms": ph_raw.get("supercell_n_atoms"),
            "band_distances": ph_raw.get("band_distances"),
            "band_frequencies_thz": ph_raw.get("band_frequencies_thz"),
            "band_labels": ph_raw.get("band_labels"),
            "dos_frequency_thz": ph_raw.get("dos_frequency_thz"),
            "dos_values": ph_raw.get("dos_values"),
        },
        "material_graph": mat_graph,
        "benchmark_comparison": bm_comparison,
    }


def summarize_g06b(data: dict[str, Any]) -> dict[str, Any]:
    """Compact Git-tracked report without heavy full band/DOS arrays (kept in artifacts/g06b/)."""
    out = dict(data)
    if "electronic_bands" in out and isinstance(out["electronic_bands"], dict):
        eb = dict(out["electronic_bands"])
        eb.pop("bands_ev", None)
        eb.pop("kpoints_cart", None)
        out["electronic_bands"] = eb
    if "phonons" in out and isinstance(out["phonons"], dict):
        ph = dict(out["phonons"])
        ph.pop("band_distances", None)
        ph.pop("band_frequencies_thz", None)
        ph.pop("dos_frequency_thz", None)
        ph.pop("dos_values", None)
        out["phonons"] = ph
    if "material_graph" in out and isinstance(out["material_graph"], dict):
        mg = dict(out["material_graph"])
        mg.pop("ldos_weights_atom0", None)
        out["material_graph"] = mg
    return out
