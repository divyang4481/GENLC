"""G06B-R: Bulk diamond numerical convergence closure (QE v7.6 + Phonopy).

Addresses the unresolved G06B_1 gate while preserving reports/g06b_material.json:
- T-G06BR-01: Extended ecutwfc sweep (up to 120 Ry) + ecutrho multiplier sweep.
- T-G06BR-02: Extended k-point mesh sweep (4x4x4 through 14x14x14) tracking
              energy/atom, pressure, and electronic Kohn-Sham gap.
- T-G06BR-03: Joint (ecutwfc, k_mesh) convergence ladder with consecutive multi-step
              verification (<= 1.0 meV/atom over final two refinement levels).
- T-G06BR-04: Recalculated Birch-Murnaghan EOS (with Jacobian fit uncertainties),
              electronic bands, and electronic DOS via QE `dos.x` at validated settings.
- T-G06BR-05: Phonon convergence: displacement amplitude sweep, cutoff/k-mesh
              refinement on 16-atom (2x2x2) supercell, raw vs symmetrized ASR audit,
              and 54-atom (3x3x3) supercell comparison (or honest RESOURCE_LIMIT).
- T-G06BR-06: Complete solver, pseudopotential, and tolerance provenance.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import time
import tracemalloc
from typing import Any

import numpy as np
from scipy.optimize import least_squares
import yaml

from genlc.convergence import _measure_memory_mb
from genlc.first_principles.convergence import summarize_energy_convergence
from genlc.first_principles.crystal import diamond_primitive_cell, verify_pseudopotential
from genlc.first_principles.dynamical_matrix import summarize_phonon_spectrum
from genlc.first_principles.electronic_structure import analyze_band_structure
from genlc.first_principles.material_graph import build_physical_material_graph
from genlc.first_principles.qe_runner import (
    detect_qe_runtime,
    parse_qe_dos_file,
    parse_qe_output,
    run_pw_x,
    run_qe_tool,
    windows_to_wsl_path,
    write_qe_dos_input,
    write_qe_scf_input,
)
from genlc.g05b import collect_provenance


def _load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def birch_murnaghan_fit_with_uncertainty(
    volumes_a3: np.ndarray, energies_ev: np.ndarray
) -> dict[str, float | None]:
    """Fit 3rd-order Birch-Murnaghan EOS with approximate 1-sigma covariance uncertainties."""
    v = np.asarray(volumes_a3, dtype=float)
    e = np.asarray(energies_ev, dtype=float)
    coef = np.polyfit(v, e, 2)
    v0_init = float(-coef[1] / (2.0 * coef[0])) if coef[0] > 0 else float(v[np.argmin(e)])
    e0_init = float(np.min(e))
    b0_init = float(max(100.0, v0_init * 2.0 * coef[0] * 160.2176634))

    def _bm_energy(params: np.ndarray, vol: np.ndarray) -> np.ndarray:
        e0, v0, b0_gpa, bp = params
        b0_eva3 = b0_gpa / 160.2176634
        eta = (v0 / vol) ** (2.0 / 3.0)
        return e0 + (9.0 * v0 * b0_eva3 / 16.0) * (
            ((eta - 1.0) ** 3) * bp + ((eta - 1.0) ** 2) * (6.0 - 4.0 * eta)
        )

    res = least_squares(
        lambda p: _bm_energy(p, v) - e,
        x0=np.array([e0_init, v0_init, b0_init, 3.8], dtype=float),
        bounds=([-np.inf, 0.5 * v.min(), 10.0, 1.0], [np.inf, 1.5 * v.max(), 2000.0, 10.0]),
    )
    e0, v0, b0_gpa, bp = (float(x) for x in res.x)
    a0_fit = float((4.0 * v0) ** (1.0 / 3.0))
    rmse_ev = float(np.sqrt(np.mean(res.fun ** 2)))
    dof = len(v) - 4
    unc_a0 = unc_b0 = unc_bp = unc_v0 = None
    if dof > 0:
        s2 = float(np.sum(res.fun ** 2) / dof)
        try:
            jtj = res.jac.T @ res.jac
            cov = s2 * np.linalg.inv(jtj)
            stds = np.sqrt(np.maximum(np.diag(cov), 0.0))
            unc_v0 = float(stds[1])
            unc_b0 = float(stds[2])
            unc_bp = float(stds[3])
            # da0/dv0 = (4)^(1/3) / (3 * v0^(2/3)) = a0 / (3 * v0)
            unc_a0 = float(stds[1] * a0_fit / (3.0 * v0))
        except np.linalg.LinAlgError:
            pass
    return {
        "e0_ev_per_cell": e0,
        "v0_angstrom3_per_cell": v0,
        "v0_unc_angstrom3": unc_v0,
        "a0_angstrom": a0_fit,
        "a0_unc_angstrom": unc_a0,
        "b0_gpa": b0_gpa,
        "b0_unc_gpa": unc_b0,
        "b_prime": bp,
        "b_prime_unc": unc_bp,
        "rmse_ev": rmse_ev,
        "n_points": int(len(v)),
    }


def _select_converged_cutoff(
    sweep: list[dict[str, Any]], tol_mev: float = 1.0, n_consecutive: int = 2
) -> dict[str, Any]:
    """Require `n_consecutive` successive differences <= `tol_mev`."""
    valid = [x for x in sweep if "energy_per_atom_ev" in x]
    summ = summarize_energy_convergence(valid, energy_tol_mev_per_atom=tol_mev)
    diffs = summ.get("diffs_mev_per_atom", [])
    consec_ok = len(diffs) >= n_consecutive and all(d <= tol_mev for d in diffs[-n_consecutive:])
    # Find earliest index where n_consecutive diffs stay <= tol_mev
    selected_idx = len(valid) - 1
    if consec_ok:
        for i in range(n_consecutive - 1, len(diffs)):
            if all(d <= tol_mev for d in diffs[i - n_consecutive + 1 : i + 1]):
                # Also verify all remaining diffs stay <= tol_mev
                if all(d <= tol_mev for d in diffs[i:]):
                    selected_idx = i + 1
                    break
    return {
        **summ,
        "n_consecutive_required": int(n_consecutive),
        "consecutive_converged": bool(consec_ok),
        "selected_index": int(selected_idx) if valid else None,
        "selected_point": valid[selected_idx] if valid else None,
    }


def _run_phonopy_with_asr_audit(
    a0_angstrom: float,
    pseudo_dir_wsl: str,
    pseudo_file: str,
    runtime: dict[str, Any],
    work_dir: Path,
    supercell_dim: tuple[int, int, int],
    displacement_angstrom: float,
    ecutwfc_ry: float,
    ecutrho_mult: float,
    k_mesh_supercell: tuple[int, int, int],
    mesh: tuple[int, int, int],
    band_n_points: int,
    mass_amu: float = 12.011,
    n_threads: int = 4,
    timeout_s: int = 360,
) -> dict[str, Any]:
    """Run Phonopy finite-displacement supercell calculation auditing raw vs symmetrized ASR."""
    work_dir.mkdir(parents=True, exist_ok=True)
    distro = runtime.get("wsl_distro")
    is_wsl = runtime.get("mode") == "wsl2"
    t0 = time.perf_counter()

    gen_script = work_dir / "_gen_disp.py"
    gen_script.write_text(
        f"""import json
import numpy as np
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

cell = {a0_angstrom!r} * np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
unitcell = PhonopyAtoms(symbols=['C', 'C'], cell=cell, scaled_positions=[[0,0,0],[0.25,0.25,0.25]], masses=[{mass_amu!r}, {mass_amu!r}])
ph = Phonopy(unitcell, supercell_matrix={list(supercell_dim)!r})
ph.generate_displacements(distance={displacement_angstrom!r})
disps = [{{'cell': sc.cell.tolist(), 'symbols': list(sc.symbols), 'positions': sc.positions.tolist()}} for sc in ph.supercells_with_displacements]
json.dump({{'n_displacements': len(disps), 'supercells': disps}}, open('displacements.json', 'w'))
""",
        encoding="utf-8",
    )
    if is_wsl:
        wsl_work = windows_to_wsl_path(work_dir)
        p = subprocess.run(
            ["wsl", "-d", distro, "--", "bash", "-c", f"cd '{wsl_work}' && python3 _gen_disp.py"],
            capture_output=True, text=True, timeout=60,
        )
    else:
        p = subprocess.run(["python3", "_gen_disp.py"], cwd=str(work_dir), capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        return {"status": "FAIL", "stage": "generate_displacements", "stderr": p.stderr}

    disp_data = json.loads((work_dir / "displacements.json").read_text(encoding="utf-8"))
    forces_list = []
    max_abs_forces = []
    for idx, sc in enumerate(disp_data["supercells"]):
        in_f = work_dir / f"disp_{idx:03d}.in"
        out_f = work_dir / f"disp_{idx:03d}.out"
        write_qe_scf_input(
            path=in_f,
            cell_angstrom=np.asarray(sc["cell"], dtype=float),
            symbols=sc["symbols"],
            positions_angstrom=np.asarray(sc["positions"], dtype=float),
            pseudo_dir=pseudo_dir_wsl,
            pseudo_file=pseudo_file,
            ecutwfc_ry=ecutwfc_ry,
            ecutrho_ry=ecutwfc_ry * ecutrho_mult,
            k_mesh=k_mesh_supercell,
            conv_thr=1.0e-9,
            prefix=f"dia_ph_{idx}",
            outdir="./tmp_ph",
            mass_amu=mass_amu,
            tprnfor=True,
            tstress=False,
        )
        try:
            rr = run_pw_x(in_f, out_f, runtime, n_threads=n_threads, timeout_s=timeout_s)
        except subprocess.TimeoutExpired:
            return {
                "status": "RESOURCE_LIMIT",
                "reason": f"pw.x exceeded timeout {timeout_s}s on {len(sc['symbols'])}-atom supercell (ecut={ecutwfc_ry} Ry, k={k_mesh_supercell}).",
                "supercell_n_atoms": len(sc["symbols"]),
                "runtime_s": float(time.perf_counter() - t0),
            }
        if rr["status"] != "PASS":
            out_txt = out_f.read_text(encoding="utf-8", errors="ignore") if out_f.exists() else ""
            if "out of memory" in out_txt.lower() or "killed" in out_txt.lower() or rr.get("returncode") == 137:
                return {
                    "status": "RESOURCE_LIMIT",
                    "reason": f"OOM/killed on {len(sc['symbols'])}-atom supercell.",
                    "supercell_n_atoms": len(sc["symbols"]),
                    "runtime_s": float(time.perf_counter() - t0),
                }
            return {"status": "FAIL", "stage": f"pw_x_disp_{idx}", "detail": rr}
        parsed = parse_qe_output(out_f, n_atoms=len(sc["symbols"]))
        forces_list.append(parsed["forces_ev_per_angstrom"])
        max_abs_forces.append(parsed["max_force_ev_per_angstrom"])

    (work_dir / "forces_sets.json").write_text(json.dumps({"forces": forces_list}), encoding="utf-8")

    post_script = work_dir / "_run_phonopy.py"
    post_script.write_text(
        f"""import json
import numpy as np
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

conv = 15.633302
cell = {a0_angstrom!r} * np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
unitcell = PhonopyAtoms(symbols=['C', 'C'], cell=cell, scaled_positions=[[0,0,0],[0.25,0.25,0.25]], masses=[{mass_amu!r}, {mass_amu!r}])
ph = Phonopy(unitcell, supercell_matrix={list(supercell_dim)!r})
ph.generate_displacements(distance={displacement_angstrom!r})
ph.forces = [np.asarray(f, dtype=float) for f in json.load(open('forces_sets.json'))['forces']]
ph.produce_force_constants()

# Audit raw force constants BEFORE symmetrization / ASR enforcement
fc_raw = np.array(ph.force_constants, copy=True)
asr_raw = float(np.max(np.abs(np.sum(fc_raw, axis=1))))
dm_g_raw = ph.get_dynamical_matrix_at_q([0.0, 0.0, 0.0])
ge_raw = np.sort(np.linalg.eigvalsh(dm_g_raw))
gamma_raw_thz = (np.sign(ge_raw) * np.sqrt(np.abs(ge_raw)) * conv).tolist()

# Now symmetrize force constants (level=2 enforces rotational/translational symmetry)
ph.symmetrize_force_constants(level=2)
fc = ph.force_constants
asr_sym = float(np.max(np.abs(np.sum(fc, axis=1))))
dm_g = ph.get_dynamical_matrix_at_q([0.0, 0.0, 0.0])
ge = np.sort(np.linalg.eigvalsh(dm_g))
gamma_thz = (np.sign(ge) * np.sqrt(np.abs(ge)) * conv).tolist()

# Also extract unique pair FC Frobenius norms for convergence comparisons
nn_frob = float(np.linalg.norm(fc[0, 1], ord='fro'))
self_frob = float(np.linalg.norm(fc[0, 0], ord='fro'))
fc_max_abs = float(np.max(np.abs(fc)))

segments = [
    [[0.0, 0.0, 0.0], [0.5, 0.0, 0.5]],
    [[0.5, 0.0, 0.5], [0.5, 0.25, 0.75]],
    [[0.5, 0.25, 0.75], [0.375, 0.375, 0.75]],
    [[0.375, 0.375, 0.75], [0.0, 0.0, 0.0]],
    [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
]
qpoints = [np.linspace(s[0], s[1], {int(band_n_points)}).tolist() for s in segments]
ph.run_band_structure(qpoints, labels=['Gamma', 'X', 'W', 'K', 'Gamma', 'L'])
bd = ph.get_band_structure_dict()

ph.run_mesh({list(mesh)!r})
ph.run_total_dos()
tdos = ph.get_total_dos_dict()

json.dump({{
    'supercell_n_atoms': int(fc.shape[0]),
    'force_constants_shape': list(fc.shape),
    'asr_raw_ev_a2': asr_raw,
    'asr_sym_ev_a2': asr_sym,
    'gamma_raw_freqs_thz': gamma_raw_thz,
    'gamma_freqs_thz': gamma_thz,
    'fc_self_frob_ev_a2': self_frob,
    'fc_max_abs_ev_a2': fc_max_abs,
    'fc_sum_norm_ev_a2': float(np.linalg.norm(fc.reshape(fc.shape[0], -1))),
    'band_distances': [d.tolist() for d in bd['distances']],
    'band_frequencies_thz': [f.tolist() for f in bd['frequencies']],
    'band_labels': ['Gamma', 'X', 'W', 'K', 'Gamma', 'L'],
    'dos_frequency_thz': tdos['frequency_points'].tolist(),
    'dos_values': tdos['total_dos'].tolist(),
    'force_constants_ev_a2': fc.tolist(),
    'supercell_positions_angstrom': ph.supercell.positions.tolist(),
    'supercell_cell_angstrom': ph.supercell.cell.tolist(),
    'supercell_masses_amu': ph.supercell.masses.tolist(),
}}, open('phonopy_results.json', 'w'))
""",
        encoding="utf-8",
    )
    if is_wsl:
        wsl_work = windows_to_wsl_path(work_dir)
        p2 = subprocess.run(
            ["wsl", "-d", distro, "--", "bash", "-c", f"cd '{wsl_work}' && python3 _run_phonopy.py"],
            capture_output=True, text=True, timeout=120,
        )
    else:
        p2 = subprocess.run(["python3", "_run_phonopy.py"], cwd=str(work_dir), capture_output=True, text=True, timeout=120)
    if p2.returncode != 0:
        return {"status": "FAIL", "stage": "phonopy_post", "stderr": p2.stderr}

    res = json.loads((work_dir / "phonopy_results.json").read_text(encoding="utf-8"))
    res["status"] = "PASS"
    res["n_displacements"] = disp_data["n_displacements"]
    res["displacement_angstrom"] = float(displacement_angstrom)
    res["ecutwfc_ry"] = float(ecutwfc_ry)
    res["k_mesh_supercell"] = list(k_mesh_supercell)
    res["max_force_ev_a"] = float(max(max_abs_forces))
    res["force_over_disp_ev_a2"] = float(max(max_abs_forces) / displacement_angstrom)
    res["runtime_s"] = float(time.perf_counter() - t0)
    res["asr_max_residual_ev_a2"] = res["asr_sym_ev_a2"]
    return res


def run_g06br_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    """Execute bulk diamond numerical convergence closure (G06B-R)."""
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    mat_cfg = _load_yaml(cfg.get("material_config", "configs/materials/bulk_diamond.yaml"))
    qe_cfg = _load_yaml(cfg.get("qe_g06br_config", "configs/first_principles/qe_g06br.yaml"))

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
            "milestone": "G06BR",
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
                    "G06BR_1_plane_wave_ecut_convergence",
                    "G06BR_2_kpoint_convergence",
                    "G06BR_3_joint_convergence",
                    "G06BR_4_eos_bands_dos_recalculated",
                    "G06BR_5_phonon_convergence_and_asr",
                )
            },
        }

    # Check tool versions inside WSL2 if applicable
    tool_versions: dict[str, str] = {"pw_x": str(runtime.get("version_line", "unknown"))}
    if runtime["mode"] == "wsl2":
        p_ver = subprocess.run(
            ["wsl", "-d", runtime["wsl_distro"], "--", "python3", "-c", "import phonopy, ase; print(phonopy.__version__, ase.__version__)"],
            capture_output=True, text=True, timeout=20,
        )
        if p_ver.returncode == 0 and p_ver.stdout.strip():
            parts = p_ver.stdout.strip().split()
            tool_versions["phonopy"] = parts[0]
            tool_versions["ase"] = parts[1] if len(parts) > 1 else "unknown"

    pseudo_dir_runner = windows_to_wsl_path(pseudo_dir) if runtime["mode"] == "wsl2" else str(pseudo_dir.resolve())
    a_ref = float(mat_cfg["crystal"]["lattice_constant_angstrom"]["value"])
    mass_amu = float(mat_cfg["isotopes"]["selected_mass_amu"])
    qp = qe_cfg["profiles"][profile]
    conv_cfg = qe_cfg["convergence"]
    tol_mev = float(conv_cfg["energy_tol_mev_per_atom"])
    conv_thr = float(conv_cfg["conv_thr"])
    ecutrho_mult_default = float(conv_cfg["default_ecutrho_mult"])

    prim = diamond_primitive_cell(a0_angstrom=a_ref, mass_amu=mass_amu)

    def _run_scf_pt(tag: str, a_val: float, ecut: float, erho_mult: float, k_mesh: tuple[int, int, int], n_bands: int | None = None) -> dict[str, Any]:
        c_obj = diamond_primitive_cell(a0_angstrom=a_val, mass_amu=mass_amu)
        in_f = work_dir / f"{tag}.in"
        out_f = work_dir / f"{tag}.out"
        write_qe_scf_input(
            in_f, c_obj["cell_angstrom"], c_obj["symbols"], c_obj["positions_angstrom"],
            pseudo_dir_runner, pseudo_file, ecutwfc_ry=ecut, ecutrho_ry=ecut * erho_mult,
            k_mesh=k_mesh, conv_thr=conv_thr, prefix=tag, outdir="./tmp",
            n_bands=n_bands, mass_amu=mass_amu,
        )
        t_s = time.perf_counter()
        rr = run_pw_x(in_f, out_f, runtime, n_threads=n_threads)
        dt = float(time.perf_counter() - t_s)
        if rr["status"] != "PASS":
            return {"status": "FAIL", "detail": rr, "runtime_s": dt}
        parsed = parse_qe_output(out_f, n_atoms=2)
        return {
            "status": "PASS",
            "ecutwfc_ry": float(ecut),
            "ecutrho_ry": float(ecut * erho_mult),
            "ecutrho_mult": float(erho_mult),
            "k_mesh": list(k_mesh),
            "a_angstrom": float(a_val),
            "volume_angstrom3": float(c_obj["volume_angstrom3"]),
            "total_energy_ev": parsed["total_energy_ev"],
            "energy_per_atom_ev": parsed["energy_per_atom_ev"],
            "pressure_gpa": parsed["pressure_gpa"],
            "homo_ev": parsed["homo_ev"],
            "lumo_ev": parsed["lumo_ev"],
            "kohn_sham_gap_ev": parsed["kohn_sham_gap_ev"],
            "runtime_s": dt,
        }

    # 1. Plane-wave kinetic-energy cutoff sweep (at fixed k=8x8x8 for standard/extended, 4x4x4 for smoke)
    k_ecut_ref = (4, 4, 4) if profile == "smoke" else (8, 8, 8)
    ecut_sweep = []
    for ec in qp["ecutwfc_sweep_ry"]:
        ecut_sweep.append(_run_scf_pt(f"ecut_{int(ec)}", a_ref, float(ec), ecutrho_mult_default, k_ecut_ref, n_bands=8))
    ecut_summary = _select_converged_cutoff(ecut_sweep, tol_mev=tol_mev, n_consecutive=2 if profile != "smoke" else 1)

    # 2. Charge-density cutoff (ecutrho) multiplier sweep at selected/high ecutwfc
    ecut_for_rho = float(ecut_summary["selected_point"]["ecutwfc_ry"]) if ecut_summary.get("selected_point") else float(qp["ecutwfc_sweep_ry"][-1])
    ecutrho_sweep = []
    for mult in qp["ecutrho_multipliers"]:
        ecutrho_sweep.append(_run_scf_pt(f"erho_{int(ecut_for_rho)}_{int(mult)}x", a_ref, ecut_for_rho, float(mult), k_ecut_ref, n_bands=8))
    ecutrho_summary = summarize_energy_convergence(
        [x for x in ecutrho_sweep if "energy_per_atom_ev" in x], energy_tol_mev_per_atom=tol_mev
    )

    # 3. k-point mesh sweep at selected ecutwfc (not assuming 90 Ry without testing)
    k_sweep = []
    for km in qp["k_mesh_sweep"]:
        kt = tuple(int(x) for x in km)
        k_sweep.append(_run_scf_pt(f"k_{kt[0]}x{kt[1]}x{kt[2]}", a_ref, ecut_for_rho, ecutrho_mult_default, kt, n_bands=8))
    k_summary = _select_converged_cutoff(k_sweep, tol_mev=tol_mev, n_consecutive=2 if profile != "smoke" else 1)

    # 4. Joint (ecutwfc, k_mesh) convergence ladder
    # Pick validated settings; test joint diagonal refinement steps
    ecut_prod = float(ecut_summary["selected_point"]["ecutwfc_ry"]) if ecut_summary.get("selected_point") else float(conv_cfg["default_ecut_selected_ry"])
    k_prod = tuple(int(x) for x in (k_summary["selected_point"]["k_mesh"] if k_summary.get("selected_point") else conv_cfg["default_k_selected"]))
    if profile == "smoke":
        joint_pairs = [(40.0, (4, 4, 4)), (50.0, (6, 6, 6)), (60.0, (6, 6, 6))]
    else:
        ecut_list = [float(x) for x in qp["ecutwfc_sweep_ry"]]
        k_list = [tuple(int(y) for y in x) for x in qp["k_mesh_sweep"]]
        e_max = ecut_list[-1]
        k_max = k_list[-1]
        e_mid = max(ecut_prod, ecut_list[max(0, len(ecut_list) - 3)])
        k_mid = k_list[max(0, len(k_list) - 3)]
        e_hi = ecut_list[max(0, len(ecut_list) - 2)]
        k_hi = k_list[max(0, len(k_list) - 2)]
        joint_pairs = [
            (e_mid, k_mid),
            (e_hi, k_hi),
            (e_max, k_hi),
            (e_hi, k_max),
            (e_max, k_max),
        ]
    seen_jp = set()
    joint_grid = []
    for ec, kt in joint_pairs:
        key = (float(ec), tuple(kt))
        if key in seen_jp:
            continue
        seen_jp.add(key)
        joint_grid.append(_run_scf_pt(f"joint_{int(ec)}_{kt[0]}", a_ref, float(ec), ecutrho_mult_default, kt, n_bands=8))
    joint_valid = [x for x in joint_grid if "energy_per_atom_ev" in x]
    # Compare consecutive joint steps & final reference (e_max, k_max)
    joint_diffs = []
    if len(joint_valid) >= 2:
        e_ref_top = joint_valid[-1]["energy_per_atom_ev"] * 1000.0
        for pt in joint_valid[:-1]:
            joint_diffs.append({
                "from": {"ecutwfc_ry": pt["ecutwfc_ry"], "k_mesh": pt["k_mesh"]},
                "to_ref": {"ecutwfc_ry": joint_valid[-1]["ecutwfc_ry"], "k_mesh": joint_valid[-1]["k_mesh"]},
                "abs_diff_mev_per_atom": abs(pt["energy_per_atom_ev"] * 1000.0 - e_ref_top),
            })
    joint_consec_diffs = [
        abs(joint_valid[i]["energy_per_atom_ev"] - joint_valid[i - 1]["energy_per_atom_ev"]) * 1000.0
        for i in range(1, len(joint_valid))
    ]
    n_req = 2 if profile != "smoke" else 1
    joint_converged = len(joint_consec_diffs) >= n_req and all(d <= tol_mev for d in joint_consec_diffs[-n_req:])

    # Select final production settings (highest validated or selected point)
    if joint_converged and joint_valid:
        prod_ecut = float(ecut_prod)
        prod_k = tuple(k_prod)
    elif joint_valid:
        prod_ecut = float(joint_valid[-1]["ecutwfc_ry"])
        prod_k = tuple(int(x) for x in joint_valid[-1]["k_mesh"])
    else:
        prod_ecut, prod_k = ecut_prod, k_prod
    prod_erho_mult = ecutrho_mult_default

    # 5. Birch-Murnaghan EOS at validated production settings
    eos_points = []
    for sc in qp["lattice_scales"]:
        pt = _run_scf_pt(f"eos_{sc:.4f}", a_ref * float(sc), prod_ecut, prod_erho_mult, prod_k, n_bands=8)
        if pt.get("status") == "PASS":
            eos_points.append({"scale": float(sc), **pt})
    eos_fit = birch_murnaghan_fit_with_uncertainty(
        np.array([p["volume_angstrom3"] for p in eos_points]),
        np.array([p["total_energy_ev"] for p in eos_points]),
    ) if len(eos_points) >= 4 else {"a0_angstrom": a_ref, "b0_gpa": None, "rmse_ev": None}
    a_eq = float(eos_fit["a0_angstrom"])

    # 6. Equilibrium SCF, Electronic Bands, and Electronic DOS (dos.x)
    prim_eq = diamond_primitive_cell(a0_angstrom=a_eq, mass_amu=mass_amu)
    scf_in = work_dir / "dia_prod_scf.in"
    scf_out = work_dir / "dia_prod_scf.out"
    write_qe_scf_input(
        scf_in, prim_eq["cell_angstrom"], prim_eq["symbols"], prim_eq["positions_angstrom"],
        pseudo_dir_runner, pseudo_file, ecutwfc_ry=prod_ecut, ecutrho_ry=prod_ecut * prod_erho_mult,
        k_mesh=prod_k, conv_thr=conv_thr, prefix="dia_prod", outdir="./tmp_prod",
        n_bands=8, mass_amu=mass_amu,
    )
    rr_scf = run_pw_x(scf_in, scf_out, runtime, n_threads=n_threads)
    scf_parsed = parse_qe_output(scf_out, n_atoms=2) if rr_scf["status"] == "PASS" else {}

    npts_seg = int(qp["n_points_per_segment"])
    path_coords = qe_cfg["bands"]["path_coords"]
    k_explicit = [
        (float(c[0]), float(c[1]), float(c[2]), float(npts_seg if i < len(path_coords) - 1 else 1))
        for i, c in enumerate(path_coords)
    ]
    bands_in = work_dir / "dia_prod_bands.in"
    bands_out = work_dir / "dia_prod_bands.out"
    write_qe_scf_input(
        bands_in, prim_eq["cell_angstrom"], prim_eq["symbols"], prim_eq["positions_angstrom"],
        pseudo_dir_runner, pseudo_file, ecutwfc_ry=prod_ecut, ecutrho_ry=prod_ecut * prod_erho_mult,
        conv_thr=conv_thr, calculation="bands", prefix="dia_prod", outdir="./tmp_prod",
        n_bands=8, k_points_explicit=k_explicit, k_points_mode="crystal_b",
        mass_amu=mass_amu, tprnfor=False, tstress=False,
    )
    rr_bands = run_pw_x(bands_in, bands_out, runtime, n_threads=n_threads)
    band_parsed = parse_qe_output(bands_out, n_atoms=2, require_energy=False) if rr_bands["status"] == "PASS" else {}
    band_summary = analyze_band_structure(band_parsed["bands_ev"], n_valence_bands=4) if band_parsed.get("bands_ev") else {"status": "FAIL"}

    # Electronic DOS via nscf + dos.x
    dos_k = tuple(int(x) for x in qp["dos_k_mesh"])
    nscf_in = work_dir / "dia_prod_nscf.in"
    nscf_out = work_dir / "dia_prod_nscf.out"
    write_qe_scf_input(
        nscf_in, prim_eq["cell_angstrom"], prim_eq["symbols"], prim_eq["positions_angstrom"],
        pseudo_dir_runner, pseudo_file, ecutwfc_ry=prod_ecut, ecutrho_ry=prod_ecut * prod_erho_mult,
        k_mesh=dos_k, conv_thr=conv_thr, calculation="nscf", prefix="dia_prod", outdir="./tmp_prod",
        n_bands=8, mass_amu=mass_amu, tprnfor=False, tstress=False,
    )
    rr_nscf = run_pw_x(nscf_in, nscf_out, runtime, n_threads=n_threads)
    if rr_nscf["status"] == "PASS":
        dos_in = work_dir / "dia_prod_dos.in"
        dos_out = work_dir / "dia_prod_dos.out"
        write_qe_dos_input(
            dos_in, prefix="dia_prod", outdir="./tmp_prod", fildos="diamond_prod.dos",
            degauss_ry=float(qe_cfg["dos"]["degauss_ry"]), delta_e_ev=float(qe_cfg["dos"]["delta_e_ev"]),
        )
        rr_dos = run_qe_tool("dos.x", dos_in, dos_out, runtime, n_threads=n_threads)
        edos = parse_qe_dos_file(work_dir / "diamond_prod.dos") if rr_dos["status"] == "PASS" else {"status": "FAIL", "detail": rr_dos}
    else:
        edos = {"status": "FAIL", "detail": rr_nscf}

    # 7. Phonon convergence: displacement sweep + 16-atom refined + 54-atom (3x3x3)
    ph_cfg = qe_cfg["phonons"]
    sc16 = ph_cfg["supercell_16"]
    disp_results = []
    for d_amp in qp["displacement_sweep_angstrom"]:
        tag = f"ph16_d{int(round(float(d_amp) * 1000)):03d}"
        ph_d = _run_phonopy_with_asr_audit(
            a0_angstrom=a_eq, pseudo_dir_wsl=pseudo_dir_runner, pseudo_file=pseudo_file,
            runtime=runtime, work_dir=work_dir / tag,
            supercell_dim=tuple(int(x) for x in sc16["dim"]),
            displacement_angstrom=float(d_amp),
            ecutwfc_ry=float(sc16["ecutwfc_ry"]),
            ecutrho_mult=prod_erho_mult,
            k_mesh_supercell=tuple(int(x) for x in sc16["k_mesh_supercell"]),
            mesh=tuple(int(x) for x in ph_cfg["dos_mesh"]),
            band_n_points=int(ph_cfg["band_n_points"]),
            mass_amu=mass_amu, n_threads=n_threads, timeout_s=240,
        )
        if ph_d.get("status") == "PASS":
            summ_d = summarize_phonon_spectrum(
                ph_d, stability_tol_thz=float(ph_cfg["stability_min_freq_thz"]), asr_tol_thz=float(ph_cfg["asr_acoustic_tol_thz"])
            )
            disp_results.append({
                "displacement_angstrom": float(d_amp),
                "ecutwfc_ry": float(sc16["ecutwfc_ry"]),
                "k_mesh_supercell": list(sc16["k_mesh_supercell"]),
                "max_force_ev_a": ph_d["max_force_ev_a"],
                "force_over_disp_ev_a2": ph_d["force_over_disp_ev_a2"],
                "fc_self_frob_ev_a2": ph_d["fc_self_frob_ev_a2"],
                "fc_max_abs_ev_a2": ph_d["fc_max_abs_ev_a2"],
                "asr_raw_ev_a2": ph_d["asr_raw_ev_a2"],
                "asr_sym_ev_a2": ph_d["asr_sym_ev_a2"],
                "gamma_raw_freqs_thz": ph_d["gamma_raw_freqs_thz"],
                "gamma_freqs_thz": ph_d["gamma_freqs_thz"],
                "optical_gamma_cm_inv": summ_d["optical_gamma_mean_cm_inv"],
                "min_freq_thz": summ_d["min_freq_all_q_thz"],
                "dynamically_stable": summ_d["dynamically_stable"],
                "runtime_s": ph_d["runtime_s"],
                "_raw": ph_d if float(d_amp) == 0.01 else None,
            })
        else:
            disp_results.append({"displacement_angstrom": float(d_amp), "status": ph_d.get("status"), "detail": ph_d})

    # Keep the d=0.01 Å 16-atom result as baseline & strip raw arrays from sweep list
    ph16_base_raw = next((r.pop("_raw", None) for r in disp_results if r.get("_raw") is not None), None)
    for r in disp_results:
        r.pop("_raw", None)

    # Refined 16-atom (90 Ry, 4x4x4 k-mesh) in standard/extended
    ph16_refined = {"status": "NOT_RUN"}
    ph16_ref_raw = None
    if profile != "smoke":
        sc16r = ph_cfg["supercell_16_refined"]
        ph16_ref_raw = _run_phonopy_with_asr_audit(
            a0_angstrom=a_eq, pseudo_dir_wsl=pseudo_dir_runner, pseudo_file=pseudo_file,
            runtime=runtime, work_dir=work_dir / "ph16_refined",
            supercell_dim=tuple(int(x) for x in sc16r["dim"]),
            displacement_angstrom=0.01,
            ecutwfc_ry=float(sc16r["ecutwfc_ry"]),
            ecutrho_mult=prod_erho_mult,
            k_mesh_supercell=tuple(int(x) for x in sc16r["k_mesh_supercell"]),
            mesh=tuple(int(x) for x in ph_cfg["dos_mesh"]),
            band_n_points=int(ph_cfg["band_n_points"]),
            mass_amu=mass_amu, n_threads=n_threads, timeout_s=300,
        )
        if ph16_ref_raw.get("status") == "PASS":
            sr = summarize_phonon_spectrum(ph16_ref_raw, float(ph_cfg["stability_min_freq_thz"]), float(ph_cfg["asr_acoustic_tol_thz"]))
            ph16_refined = {
                "status": "PASS",
                "supercell_n_atoms": ph16_ref_raw["supercell_n_atoms"],
                "ecutwfc_ry": ph16_ref_raw["ecutwfc_ry"],
                "k_mesh_supercell": ph16_ref_raw["k_mesh_supercell"],
                "asr_raw_ev_a2": ph16_ref_raw["asr_raw_ev_a2"],
                "asr_sym_ev_a2": ph16_ref_raw["asr_sym_ev_a2"],
                "gamma_raw_freqs_thz": ph16_ref_raw["gamma_raw_freqs_thz"],
                "gamma_freqs_thz": ph16_ref_raw["gamma_freqs_thz"],
                "fc_self_frob_ev_a2": ph16_ref_raw["fc_self_frob_ev_a2"],
                "fc_max_abs_ev_a2": ph16_ref_raw["fc_max_abs_ev_a2"],
                "summary": sr,
                "runtime_s": ph16_ref_raw["runtime_s"],
            }
        else:
            ph16_refined = ph16_ref_raw

    # 54-atom (3x3x3) supercell attempt (honest RESOURCE_LIMIT if timeout/OOM)
    ph54_summary: dict[str, Any] = {"status": "NOT_RUN"}
    ph54_raw = None
    if qp.get("run_54_atom", False):
        sc54 = ph_cfg["supercell_54"]
        ph54_raw = _run_phonopy_with_asr_audit(
            a0_angstrom=a_eq, pseudo_dir_wsl=pseudo_dir_runner, pseudo_file=pseudo_file,
            runtime=runtime, work_dir=work_dir / "ph54",
            supercell_dim=tuple(int(x) for x in sc54["dim"]),
            displacement_angstrom=0.01,
            ecutwfc_ry=float(sc54["ecutwfc_ry"]),
            ecutrho_mult=prod_erho_mult,
            k_mesh_supercell=tuple(int(x) for x in sc54["k_mesh_supercell"]),
            mesh=tuple(int(x) for x in ph_cfg["dos_mesh"]),
            band_n_points=int(ph_cfg["band_n_points"]),
            mass_amu=mass_amu, n_threads=n_threads, timeout_s=int(sc54.get("timeout_s", 360)),
        )
        if ph54_raw.get("status") == "PASS":
            s54 = summarize_phonon_spectrum(ph54_raw, float(ph_cfg["stability_min_freq_thz"]), float(ph_cfg["asr_acoustic_tol_thz"]))
            ph54_summary = {
                "status": "PASS",
                "supercell_n_atoms": ph54_raw["supercell_n_atoms"],
                "ecutwfc_ry": ph54_raw["ecutwfc_ry"],
                "k_mesh_supercell": ph54_raw["k_mesh_supercell"],
                "asr_raw_ev_a2": ph54_raw["asr_raw_ev_a2"],
                "asr_sym_ev_a2": ph54_raw["asr_sym_ev_a2"],
                "gamma_raw_freqs_thz": ph54_raw["gamma_raw_freqs_thz"],
                "gamma_freqs_thz": ph54_raw["gamma_freqs_thz"],
                "fc_self_frob_ev_a2": ph54_raw["fc_self_frob_ev_a2"],
                "fc_max_abs_ev_a2": ph54_raw["fc_max_abs_ev_a2"],
                "summary": s54,
                "runtime_s": ph54_raw["runtime_s"],
            }
        else:
            ph54_summary = ph54_raw

    # Choose best phonon result for material graph & benchmark comparison
    best_ph_raw = ph54_raw if (ph54_raw and ph54_raw.get("status") == "PASS") else (
        ph16_ref_raw if (ph16_ref_raw and ph16_ref_raw.get("status") == "PASS") else ph16_base_raw
    )
    if best_ph_raw and best_ph_raw.get("status") == "PASS":
        best_ph_summary = summarize_phonon_spectrum(
            best_ph_raw, float(ph_cfg["stability_min_freq_thz"]), float(ph_cfg["asr_acoustic_tol_thz"])
        )
        mat_graph = build_physical_material_graph(
            np.asarray(best_ph_raw["force_constants_ev_a2"], dtype=float),
            np.asarray(best_ph_raw["supercell_positions_angstrom"], dtype=float),
            np.asarray(best_ph_raw["supercell_cell_angstrom"], dtype=float),
            np.asarray(best_ph_raw["supercell_masses_amu"], dtype=float),
        )
    else:
        best_ph_summary = {"status": "FAIL"}
        mat_graph = {"status": "NOT_RUN"}

    # Benchmark comparison
    exp = mat_cfg["experimental_benchmarks"]
    a_exp = float(exp["lattice_constant_angstrom"]["value"])
    b_exp = float(exp["bulk_modulus_gpa"]["value"])
    opt_exp = float(exp["optical_phonon_gamma_cm_inv"]["value"])
    gap_exp = float(exp["indirect_band_gap_ev"]["value"])

    a_err_rel = abs(a_eq - a_exp) / a_exp
    b_err_rel = abs(float(eos_fit["b0_gpa"]) - b_exp) / b_exp if eos_fit.get("b0_gpa") is not None else None
    opt_calc = best_ph_summary.get("optical_gamma_mean_cm_inv")
    opt_err_rel = abs(float(opt_calc) - opt_exp) / opt_exp if opt_calc is not None else None
    gap_calc = band_summary.get("indirect_ks_gap_ev")

    bm_comparison = {
        "lattice_constant_a0": {
            "dft_pbe_angstrom": a_eq,
            "fit_unc_angstrom": eos_fit.get("a0_unc_angstrom"),
            "exp_angstrom": a_exp,
            "rel_err": a_err_rel,
            "tol_rel": float(exp["lattice_constant_angstrom"]["pbe_tolerance_rel"]),
            "pass": bool(a_err_rel <= float(exp["lattice_constant_angstrom"]["pbe_tolerance_rel"])),
        },
        "bulk_modulus_b0": {
            "dft_pbe_gpa": eos_fit.get("b0_gpa"),
            "fit_unc_gpa": eos_fit.get("b0_unc_gpa"),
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
        },
    }

    runtime_s = float(time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ph_status = "PASS" if (
        best_ph_raw is not None
        and best_ph_summary.get("dynamically_stable")
        and best_ph_summary.get("asr_satisfied")
        and bm_comparison["optical_phonon_gamma"]["pass"]
    ) else "FAIL"
    if ph54_summary.get("status") == "RESOURCE_LIMIT" and ph_status == "PASS":
        ph_detail_suffix = " (54-atom: RESOURCE_LIMIT)"
    elif ph54_summary.get("status") == "PASS":
        ph_detail_suffix = f" (54-atom Γ opt={ph54_summary['summary']['optical_gamma_mean_cm_inv']:.1f} cm^-1)"
    else:
        ph_detail_suffix = ""

    gates = {
        "G06BR_1_plane_wave_ecut_convergence": {
            "status": "PASS" if (ecut_summary["consecutive_converged"] and ecutrho_summary["converged"]) else "UNRESOLVED",
            "detail": (
                f"ecutwfc last diff={ecut_summary.get('last_diff_mev_per_atom'):.3f} meV/at "
                f"(selected={prod_ecut:.0f} Ry, consec={ecut_summary['consecutive_converged']}); "
                f"ecutrho last diff={ecutrho_summary.get('last_diff_mev_per_atom'):.3f} meV/at (tol {tol_mev})."
            ),
        },
        "G06BR_2_kpoint_convergence": {
            "status": "PASS" if k_summary["consecutive_converged"] else "UNRESOLVED",
            "detail": (
                f"k-mesh last diff={k_summary.get('last_diff_mev_per_atom'):.3f} meV/at "
                f"(selected={list(prod_k)}, consec={k_summary['consecutive_converged']}, tol {tol_mev})."
            ),
        },
        "G06BR_3_joint_convergence": {
            "status": "PASS" if joint_converged else "UNRESOLVED",
            "detail": (
                f"Joint ladder last diffs={joint_consec_diffs[-2:] if len(joint_consec_diffs)>=2 else joint_consec_diffs} meV/at "
                f"(production=({prod_ecut:.0f} Ry, {list(prod_k)}), tol {tol_mev})."
            ),
        },
        "G06BR_4_eos_bands_dos_recalculated": {
            "status": "PASS" if (bm_comparison["lattice_constant_a0"]["pass"] and bm_comparison["bulk_modulus_b0"]["pass"] and band_summary.get("is_indirect") and edos.get("status") == "PASS") else "PARTIAL",
            "detail": (
                f"a0={a_eq:.4f}±{(eos_fit.get('a0_unc_angstrom') or 0.0):.4f} A, "
                f"B0={(eos_fit.get('b0_gpa') or 0.0):.1f}±{(eos_fit.get('b0_unc_gpa') or 0.0):.1f} GPa, "
                f"KS gap={(gap_calc if gap_calc is not None else float('nan')):.3f} eV, DOS={edos.get('status')}."
            ),
        },
        "G06BR_5_phonon_convergence_and_asr": {
            "status": ph_status,
            "detail": (
                f"Best supercell={best_ph_raw['supercell_n_atoms'] if best_ph_raw else 0} atoms, "
                f"Γ opt={(opt_calc if opt_calc is not None else float('nan')):.1f} cm^-1, raw ASR={best_ph_raw['asr_raw_ev_a2']:.2e}, "
                f"sym ASR={best_ph_raw['asr_sym_ev_a2']:.2e} eV/A^2{ph_detail_suffix}."
            ),
        },
    }

    return {
        "milestone": "G06BR",
        "profile": profile,
        "status": "PASS" if all(g["status"] == "PASS" for g in gates.values()) else "PARTIAL",
        "provenance": provenance,
        "tool_versions": tool_versions,
        "execution_metrics": {
            "total_runtime_s": runtime_s,
            "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "rss_after_mb": _measure_memory_mb(),
        },
        "runtime_detection": runtime,
        "pseudopotential": pseudo_info,
        "solver_settings": {
            "xc_functional": "PBE (GGA)",
            "conv_thr_ry": conv_thr,
            "mixing_beta": 0.7,
            "occupations": "fixed",
            "mass_amu": mass_amu,
            "ecutwfc_production_ry": prod_ecut,
            "ecutrho_production_ry": prod_ecut * prod_erho_mult,
            "ecutrho_multiplier": prod_erho_mult,
            "k_mesh_production": list(prod_k),
            "dos_k_mesh": list(dos_k),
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
            "joint_consecutive_diffs_mev": joint_consec_diffs,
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
            "best_supercell_n_atoms": best_ph_raw["supercell_n_atoms"] if best_ph_raw else None,
            "best_summary": best_ph_summary,
            "band_distances": best_ph_raw.get("band_distances") if best_ph_raw else None,
            "band_frequencies_thz": best_ph_raw.get("band_frequencies_thz") if best_ph_raw else None,
            "band_labels": best_ph_raw.get("band_labels") if best_ph_raw else None,
            "dos_frequency_thz": best_ph_raw.get("dos_frequency_thz") if best_ph_raw else None,
            "dos_values": best_ph_raw.get("dos_values") if best_ph_raw else None,
        },
        "material_graph": mat_graph,
        "benchmark_comparison": bm_comparison,
    }


def summarize_g06br(data: dict[str, Any]) -> dict[str, Any]:
    """Compact Git-tracked report without heavy band/DOS/FC arrays (kept in artifacts/g06br/)."""
    out = dict(data)
    if isinstance(out.get("electronic_bands"), dict):
        eb = dict(out["electronic_bands"])
        eb.pop("bands_ev", None)
        eb.pop("kpoints_cart", None)
        out["electronic_bands"] = eb
    if isinstance(out.get("electronic_dos"), dict):
        ed = dict(out["electronic_dos"])
        ed.pop("energy_ev", None)
        ed.pop("dos_states_per_ev", None)
        ed.pop("integrated_dos", None)
        out["electronic_dos"] = ed
    if isinstance(out.get("phonons"), dict):
        ph = dict(out["phonons"])
        ph.pop("band_distances", None)
        ph.pop("band_frequencies_thz", None)
        ph.pop("dos_frequency_thz", None)
        ph.pop("dos_values", None)
        out["phonons"] = ph
    if isinstance(out.get("material_graph"), dict):
        mg = dict(out["material_graph"])
        mg.pop("ldos_weights_atom0", None)
        out["material_graph"] = mg
    return out
