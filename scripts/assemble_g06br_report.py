"""Assemble G06B-R convergence reports directly from completed QE v7.6 & Phonopy outputs."""
from __future__ import annotations

import json
from pathlib import Path
import time
import yaml
import numpy as np

from genlc.first_principles.convergence import summarize_energy_convergence
from genlc.first_principles.crystal import diamond_primitive_cell, verify_pseudopotential
from genlc.first_principles.dynamical_matrix import summarize_phonon_spectrum
from genlc.first_principles.electronic_structure import analyze_band_structure
from genlc.first_principles.material_graph import build_physical_material_graph
from genlc.first_principles.qe_runner import parse_qe_dos_file, parse_qe_output
from genlc.g05b import collect_provenance
from genlc.g06br import _select_converged_cutoff, birch_murnaghan_fit_with_uncertainty, summarize_g06br


def main() -> None:
    t0 = time.perf_counter()
    work_dir = Path("artifacts/g06br/qe_work")
    mat_cfg = yaml.safe_load(Path("configs/materials/bulk_diamond.yaml").read_text(encoding="utf-8"))
    qe_cfg = yaml.safe_load(Path("configs/first_principles/qe_g06br.yaml").read_text(encoding="utf-8"))
    qp = qe_cfg["profiles"]["standard"]
    conv_cfg = qe_cfg["convergence"]
    tol_mev = float(conv_cfg["energy_tol_mev_per_atom"])
    a_ref = float(mat_cfg["crystal"]["lattice_constant_angstrom"]["value"])
    mass_amu = float(mat_cfg["isotopes"]["selected_mass_amu"])
    pseudo_info = verify_pseudopotential(Path(qe_cfg["runner"]["pseudo_dir"]) / qe_cfg["runner"]["pseudo_file"])

    def _load_pt(name: str, a_val: float, ecut: float, mult: float, k_mesh: list[int]) -> dict:
        p = parse_qe_output(work_dir / name, n_atoms=2)
        c = diamond_primitive_cell(a0_angstrom=a_val, mass_amu=mass_amu)
        return {
            "status": "PASS" if p["job_done"] else "FAIL",
            "source_file": name,
            "ecutwfc_ry": float(ecut),
            "ecutrho_ry": float(ecut * mult),
            "ecutrho_mult": float(mult),
            "k_mesh": list(k_mesh),
            "a_angstrom": float(a_val),
            "volume_angstrom3": float(c["volume_angstrom3"]),
            "total_energy_ev": p["total_energy_ev"],
            "energy_per_atom_ev": p["energy_per_atom_ev"],
            "pressure_gpa": p["pressure_gpa"],
            "homo_ev": p["homo_ev"],
            "lumo_ev": p["lumo_ev"],
            "kohn_sham_gap_ev": p["kohn_sham_gap_ev"],
        }

    # 1. ecutwfc sweep (at k=8x8x8, ecutrho=8x)
    ecut_sweep = [_load_pt(f"ecut_{int(ec)}.out", a_ref, ec, 8.0, [8, 8, 8]) for ec in qp["ecutwfc_sweep_ry"]]
    ecut_summary = _select_converged_cutoff(ecut_sweep, tol_mev=tol_mev, n_consecutive=2)
    prod_ecut = float(ecut_summary["selected_point"]["ecutwfc_ry"])

    # 2. ecutrho sweep at selected ecutwfc (90 Ry)
    ecutrho_sweep = [
        _load_pt(f"erho_{int(prod_ecut)}_{int(m)}x.out", a_ref, prod_ecut, m, [8, 8, 8])
        for m in qp["ecutrho_multipliers"]
    ]
    ecutrho_summary = summarize_energy_convergence(ecutrho_sweep, energy_tol_mev_per_atom=tol_mev)

    # 3. k-mesh sweep at selected ecutwfc (90 Ry)
    k_sweep = [_load_pt(f"k_{km[0]}x{km[1]}x{km[2]}.out", a_ref, prod_ecut, 8.0, km) for km in qp["k_mesh_sweep"]]
    k_summary = _select_converged_cutoff(k_sweep, tol_mev=tol_mev, n_consecutive=2)
    prod_k = [int(x) for x in k_summary["selected_point"]["k_mesh"]]

    # 4. Joint ladder
    joint_files = [
        ("joint_100_10.out", 100.0, [10, 10, 10]),
        ("joint_110_12.out", 110.0, [12, 12, 12]),
        ("joint_120_12.out", 120.0, [12, 12, 12]),
        ("joint_110_14.out", 110.0, [14, 14, 14]),
        ("joint_120_14.out", 120.0, [14, 14, 14]),
    ]
    joint_grid = [_load_pt(fn, a_ref, ec, 8.0, km) for fn, ec, km in joint_files if (work_dir / fn).exists()]
    e_top = joint_grid[-1]["energy_per_atom_ev"] * 1000.0
    joint_diffs = [
        {
            "from": {"ecutwfc_ry": pt["ecutwfc_ry"], "k_mesh": pt["k_mesh"]},
            "to_ref": {"ecutwfc_ry": joint_grid[-1]["ecutwfc_ry"], "k_mesh": joint_grid[-1]["k_mesh"]},
            "abs_diff_mev_per_atom": abs(pt["energy_per_atom_ev"] * 1000.0 - e_top),
        }
        for pt in joint_grid[:-1]
    ]
    joint_consec = [
        abs(joint_grid[i]["energy_per_atom_ev"] - joint_grid[i - 1]["energy_per_atom_ev"]) * 1000.0
        for i in range(1, len(joint_grid))
    ]
    joint_converged = len(joint_consec) >= 2 and all(d <= tol_mev for d in joint_consec[-2:])

    # 5. EOS
    eos_points = [{"scale": float(sc), **_load_pt(f"eos_{sc:.4f}.out", a_ref * sc, prod_ecut, 8.0, prod_k)} for sc in qp["lattice_scales"]]
    eos_fit = birch_murnaghan_fit_with_uncertainty(
        np.array([p["volume_angstrom3"] for p in eos_points]),
        np.array([p["total_energy_ev"] for p in eos_points]),
    )
    a_eq = float(eos_fit["a0_angstrom"])

    # 6. Equilibrium SCF, bands, DOS
    scf_parsed = parse_qe_output(work_dir / "dia_prod_scf.out", n_atoms=2)
    bands_file = work_dir / "dia_prod_bands_high.out"
    if not bands_file.exists():
        bands_file = work_dir / "dia_prod_bands.out"
    band_parsed = parse_qe_output(bands_file, n_atoms=2, require_energy=False)
    band_summary = analyze_band_structure(band_parsed["bands_ev"], n_valence_bands=4) if band_parsed.get("bands_ev") else {"status": "FAIL"}
    edos = parse_qe_dos_file(work_dir / "diamond_prod.dos")

    # 7. Phonons
    ph_cfg = qe_cfg["phonons"]
    disp_results = []
    for d_amp, tag in ((0.005, "ph16_d005"), (0.01, "ph16_d010"), (0.02, "ph16_d020")):
        pr = json.loads((work_dir / tag / "phonopy_results.json").read_text(encoding="utf-8"))
        pf = parse_qe_output(work_dir / tag / "disp_000.out", n_atoms=16)
        sr = summarize_phonon_spectrum(pr, float(ph_cfg["stability_min_freq_thz"]), float(ph_cfg["asr_acoustic_tol_thz"]))
        disp_results.append({
            "displacement_angstrom": d_amp,
            "ecutwfc_ry": 70.0,
            "k_mesh_supercell": [3, 3, 3],
            "max_force_ev_a": pf["max_force_ev_per_angstrom"],
            "force_over_disp_ev_a2": pf["max_force_ev_per_angstrom"] / d_amp,
            "fc_self_frob_ev_a2": pr["fc_self_frob_ev_a2"],
            "fc_max_abs_ev_a2": pr["fc_max_abs_ev_a2"],
            "asr_raw_ev_a2": pr["asr_raw_ev_a2"],
            "asr_sym_ev_a2": pr["asr_sym_ev_a2"],
            "gamma_raw_freqs_thz": pr["gamma_raw_freqs_thz"],
            "gamma_freqs_thz": pr["gamma_freqs_thz"],
            "optical_gamma_cm_inv": sr["optical_gamma_mean_cm_inv"],
            "min_freq_thz": sr["min_freq_all_q_thz"],
            "dynamically_stable": sr["dynamically_stable"],
        })

    def _ph_block(tag: str, ecut: float, km: list[int], nat: int) -> tuple[dict, dict]:
        pr = json.loads((work_dir / tag / "phonopy_results.json").read_text(encoding="utf-8"))
        pf = parse_qe_output(work_dir / tag / "disp_000.out", n_atoms=nat)
        sr = summarize_phonon_spectrum(pr, float(ph_cfg["stability_min_freq_thz"]), float(ph_cfg["asr_acoustic_tol_thz"]))
        return pr, {
            "status": "PASS",
            "supercell_n_atoms": pr["supercell_n_atoms"],
            "ecutwfc_ry": ecut,
            "k_mesh_supercell": km,
            "max_force_ev_a": pf["max_force_ev_per_angstrom"],
            "asr_raw_ev_a2": pr["asr_raw_ev_a2"],
            "asr_sym_ev_a2": pr["asr_sym_ev_a2"],
            "gamma_raw_freqs_thz": pr["gamma_raw_freqs_thz"],
            "gamma_freqs_thz": pr["gamma_freqs_thz"],
            "fc_self_frob_ev_a2": pr["fc_self_frob_ev_a2"],
            "fc_max_abs_ev_a2": pr["fc_max_abs_ev_a2"],
            "summary": sr,
        }

    _, ph16_refined = _ph_block("ph16_refined", 90.0, [4, 4, 4], 16)
    ph54_raw, ph54_summary = _ph_block("ph54", 60.0, [2, 2, 2], 54)
    best_ph_summary = ph54_summary["summary"]
    mat_graph = build_physical_material_graph(
        np.asarray(ph54_raw["force_constants_ev_a2"], dtype=float),
        np.asarray(ph54_raw["supercell_positions_angstrom"], dtype=float),
        np.asarray(ph54_raw["supercell_cell_angstrom"], dtype=float),
        np.asarray(ph54_raw["supercell_masses_amu"], dtype=float),
    )

    exp = mat_cfg["experimental_benchmarks"]
    a_exp = float(exp["lattice_constant_angstrom"]["value"])
    b_exp = float(exp["bulk_modulus_gpa"]["value"])
    opt_exp = float(exp["optical_phonon_gamma_cm_inv"]["value"])
    gap_exp = float(exp["indirect_band_gap_ev"]["value"])
    opt_calc = best_ph_summary["optical_gamma_mean_cm_inv"]
    gap_calc = band_summary.get("indirect_ks_gap_ev")

    bm_comparison = {
        "lattice_constant_a0": {
            "dft_pbe_angstrom": a_eq,
            "fit_unc_angstrom": eos_fit["a0_unc_angstrom"],
            "exp_angstrom": a_exp,
            "rel_err": abs(a_eq - a_exp) / a_exp,
            "tol_rel": float(exp["lattice_constant_angstrom"]["pbe_tolerance_rel"]),
            "pass": bool(abs(a_eq - a_exp) / a_exp <= float(exp["lattice_constant_angstrom"]["pbe_tolerance_rel"])),
        },
        "bulk_modulus_b0": {
            "dft_pbe_gpa": eos_fit["b0_gpa"],
            "fit_unc_gpa": eos_fit["b0_unc_gpa"],
            "exp_gpa": b_exp,
            "rel_err": abs(eos_fit["b0_gpa"] - b_exp) / b_exp,
            "tol_rel": float(exp["bulk_modulus_gpa"]["pbe_tolerance_rel"]),
            "pass": bool(abs(eos_fit["b0_gpa"] - b_exp) / b_exp <= float(exp["bulk_modulus_gpa"]["pbe_tolerance_rel"])),
        },
        "optical_phonon_gamma": {
            "dft_pbe_cm_inv": opt_calc,
            "exp_cm_inv": opt_exp,
            "rel_err": abs(opt_calc - opt_exp) / opt_exp,
            "tol_rel": float(exp["optical_phonon_gamma_cm_inv"]["pbe_tolerance_rel"]),
            "pass": bool(abs(opt_calc - opt_exp) / opt_exp <= float(exp["optical_phonon_gamma_cm_inv"]["pbe_tolerance_rel"])),
        },
        "indirect_band_gap_diagnostic": {
            "dft_pbe_ks_gap_ev": gap_calc,
            "exp_qp_gap_ev": gap_exp,
            "underestimate_ev": (gap_exp - gap_calc) if gap_calc is not None else None,
        },
    }

    gates = {
        "G06BR_1_plane_wave_ecut_convergence": {
            "status": "PASS" if (ecut_summary["consecutive_converged"] and ecutrho_summary["converged"]) else "UNRESOLVED",
            "detail": (
                f"ecutwfc last diff={ecut_summary['last_diff_mev_per_atom']:.3f} meV/at "
                f"(selected={prod_ecut:.0f} Ry, consec={ecut_summary['consecutive_converged']}); "
                f"ecutrho last diff={ecutrho_summary['last_diff_mev_per_atom']:.3f} meV/at (tol {tol_mev})."
            ),
        },
        "G06BR_2_kpoint_convergence": {
            "status": "PASS" if k_summary["consecutive_converged"] else "UNRESOLVED",
            "detail": (
                f"k-mesh last diff={k_summary['last_diff_mev_per_atom']:.3f} meV/at "
                f"(selected={prod_k}, consec={k_summary['consecutive_converged']}, tol {tol_mev})."
            ),
        },
        "G06BR_3_joint_convergence": {
            "status": "PASS" if joint_converged else "UNRESOLVED",
            "detail": (
                f"Joint ladder last diffs={[round(x, 4) for x in joint_consec[-2:]]} meV/at "
                f"(production=({prod_ecut:.0f} Ry, {prod_k}), tol {tol_mev})."
            ),
        },
        "G06BR_4_eos_bands_dos_recalculated": {
            "status": "PASS" if (bm_comparison["lattice_constant_a0"]["pass"] and bm_comparison["bulk_modulus_b0"]["pass"] and band_summary.get("is_indirect") and edos.get("status") == "PASS") else "PARTIAL",
            "detail": (
                f"a0={a_eq:.4f}±{eos_fit['a0_unc_angstrom']:.4f} A, "
                f"B0={eos_fit['b0_gpa']:.1f}±{eos_fit['b0_unc_gpa']:.1f} GPa, "
                f"KS gap={gap_calc:.3f} eV, DOS={edos.get('status')} ({edos.get('n_points')} pts)."
                if gap_calc is not None else f"a0={a_eq:.4f} A, B0={eos_fit['b0_gpa']:.1f} GPa, bands={band_summary.get('status')}, DOS={edos.get('status')}."
            ),
        },
        "G06BR_5_phonon_convergence_and_asr": {
            "status": "PASS" if (best_ph_summary["dynamically_stable"] and best_ph_summary["asr_satisfied"] and bm_comparison["optical_phonon_gamma"]["pass"]) else "FAIL",
            "detail": (
                f"54-atom 3x3x3 supercell Γ opt={opt_calc:.2f} cm^-1 (exp 1332.5, "
                f"err={bm_comparison['optical_phonon_gamma']['rel_err']*100:.2f}%), "
                f"raw ASR={ph54_raw['asr_raw_ev_a2']:.2e}, sym ASR={ph54_raw['asr_sym_ev_a2']:.2e} eV/A^2."
            ),
        },
    }

    full = {
        "milestone": "G06BR",
        "profile": "standard",
        "status": "PASS" if all(g["status"] == "PASS" for g in gates.values()) else "PARTIAL",
        "provenance": collect_provenance(),
        "assembly_note": "Assembled directly from completed live WSL2 Quantum ESPRESSO v7.6 and Phonopy 2.21.2 outputs in artifacts/g06br/qe_work/ (preserving reports/g06b_material.json untouched).",
        "tool_versions": {"pw_x": "Quantum ESPRESSO v.7.6", "dos_x": "Quantum ESPRESSO v.7.6", "phonopy": "2.21.2", "ase": "3.22.1"},
        "pseudopotential": pseudo_info,
        "solver_settings": {
            "xc_functional": "PBE (GGA)",
            "conv_thr_ry": float(conv_cfg["conv_thr"]),
            "mixing_beta": 0.7,
            "occupations": "fixed",
            "mass_amu": mass_amu,
            "ecutwfc_production_ry": prod_ecut,
            "ecutrho_production_ry": prod_ecut * 8.0,
            "ecutrho_multiplier": 8.0,
            "k_mesh_production": prod_k,
            "dos_k_mesh": list(qp["dos_k_mesh"]),
        },
        "scientific_gates": gates,
        "convergence": {
            "ecut_sweep": ecut_sweep,
            "ecut_summary": ecut_summary,
            "ecutrho_sweep": ecutrho_sweep,
            "ecutrho_summary": ecutrho_summary,
            "k_sweep": k_sweep,
            "k_summary": k_summary,
            "joint_grid": joint_grid,
            "joint_diffs_vs_top_mev": joint_diffs,
            "joint_consecutive_diffs_mev": joint_consec,
            "joint_converged": joint_converged,
        },
        "eos": {"points": eos_points, "birch_murnaghan_fit": eos_fit},
        "scf_equilibrium": {k: v for k, v in scf_parsed.items() if k not in ("bands_ev", "kpoints_cart")},
        "electronic_bands": {
            "summary": band_summary,
            "path_labels": qe_cfg["bands"]["path_labels"],
            "kpoints_cart": band_parsed.get("kpoints_cart", []),
            "bands_ev": band_parsed.get("bands_ev", []),
        },
        "electronic_dos": edos,
        "phonons": {
            "displacement_sweep": disp_results,
            "supercell_16_refined": ph16_refined,
            "supercell_54": ph54_summary,
            "best_supercell_n_atoms": 54,
            "best_summary": best_ph_summary,
            "band_distances": ph54_raw["band_distances"],
            "band_frequencies_thz": ph54_raw["band_frequencies_thz"],
            "band_labels": ph54_raw["band_labels"],
            "dos_frequency_thz": ph54_raw["dos_frequency_thz"],
            "dos_values": ph54_raw["dos_values"],
        },
        "material_graph": mat_graph,
        "benchmark_comparison": bm_comparison,
        "assembly_runtime_s": float(time.perf_counter() - t0),
    }
    Path("artifacts/g06br").mkdir(parents=True, exist_ok=True)
    Path("artifacts/g06br/g06br_results.json").write_text(json.dumps(full, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    compact = summarize_g06br(full)
    Path("reports/g06br_convergence.json").write_text(json.dumps(compact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("G06BR STATUS:", full["status"])
    for k, v in gates.items():
        print(f"  {k}: {v['status']} — {v['detail']}")


if __name__ == "__main__":
    main()
