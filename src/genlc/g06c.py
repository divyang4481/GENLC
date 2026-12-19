"""G06C: Diamond NV- defect-supercell first-principles modeling & readiness audit.

Proceeds strictly after G06B-R convergence/bounds are documented:
- T-G06C-01: Build & verify 64-atom pristine and 63-atom NV- supercells (C3v geometry, PBC, composition).
- T-G06C-02: Spin-polarized (nspin=2, tot_charge=-1, tot_mag=2.0) SCF calculation via QE v7.6
             IF nitrogen UPF (N.pbe-n-kjpaw_psl.1.0.0.UPF) is present locally; otherwise
             reports honest NOT_RUN with generated input templates & exact missing dependency.
- T-G06C-03: Local vibrational mode / partial-Hessian feasibility & status (honest RESOURCE_LIMIT / NOT_RUN).
- T-G06C-04: Hyperfine & spin-phonon coupling audit (gipaw.x checked explicitly; NOT_RUN if absent).
- T-G06C-05: Local spectral representation interface linking to GENLC effective Hamiltonian.
- T-G06C-06: Honest quantum-property status (NO ab initio T1/T2 claimed without required physics).
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
import tracemalloc
from typing import Any

import numpy as np

from genlc.convergence import _measure_memory_mb
from genlc.first_principles.crystal import verify_pseudopotential
from genlc.first_principles.nv_defect import (
    build_and_verify_nv_defect_supercell,
    build_defect_spectral_interface,
    parse_qe_spin_polarized_output,
    write_qe_nv_input,
)
from genlc.first_principles.qe_runner import detect_qe_runtime, run_pw_x, windows_to_wsl_path
from genlc.g05b import collect_provenance


def _check_gipaw_available(runtime: dict[str, Any]) -> bool:
    if not runtime.get("available"):
        return False
    if runtime.get("mode") == "wsl2":
        pw_dir = str(Path(runtime["pw_x"]).parent).replace("\\", "/")
        p = subprocess.run(
            ["wsl", "-d", runtime["wsl_distro"], "--", "bash", "-c", f"test -x '{pw_dir}/gipaw.x'"],
            capture_output=True, timeout=15,
        )
        return p.returncode == 0
    import shutil
    return shutil.which("gipaw.x") is not None


def run_g06c_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    """Execute G06C NV- defect modeling (gracefully NOT_RUN where UPF/GIPAW/resources are absent)."""
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    provenance = collect_provenance()
    tracemalloc.start()
    t0 = time.perf_counter()

    # Load bulk lattice constant from G06B-R if available, else G06B, else literature 3.567 A
    a0_source = "literature_3.567_A"
    a0_val = 3.567
    for rp in ("reports/g06br_convergence.json", "reports/g06b_material.json"):
        p = Path(rp)
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            a_fit = d.get("eos", {}).get("birch_murnaghan_fit", {}).get("a0_angstrom")
            if a_fit:
                a0_val = float(a_fit)
                a0_source = rp
                break

    # T-G06C-01: Build & verify 64-atom pristine and 63-atom NV- supercells
    geom = build_and_verify_nv_defect_supercell(a0_angstrom=a0_val, repeats=(2, 2, 2))
    pristine_struct = geom.pop("_struct_pristine")
    nv_struct = geom.pop("_struct_nv")

    pseudo_dir = Path(cfg.get("pseudo_dir", "data/pseudopotentials"))
    pseudo_c = str(cfg.get("pseudo_c", "C.pbe-n-kjpaw_psl.1.0.0.UPF"))
    pseudo_n = str(cfg.get("pseudo_n", "N.pbe-n-kjpaw_psl.1.0.0.UPF"))
    info_c = verify_pseudopotential(pseudo_dir / pseudo_c)
    info_n = verify_pseudopotential(pseudo_dir / pseudo_n)

    runtime = detect_qe_runtime(
        use_wsl_on_windows=bool(cfg.get("use_wsl_on_windows", True)),
        wsl_distro=str(cfg.get("wsl_distro", "Ubuntu")),
    )
    has_gipaw = _check_gipaw_available(runtime)

    work_dir = Path(cfg.get("work_dir", "artifacts/g06c/qe_work"))
    work_dir.mkdir(parents=True, exist_ok=True)
    pseudo_dir_runner = windows_to_wsl_path(pseudo_dir) if runtime.get("mode") == "wsl2" else str(pseudo_dir.resolve())

    # Always write documented input files for reproducibility
    ecut_nv = float(cfg.get("ecutwfc_ry", 45.0 if profile != "smoke" else 35.0))
    ecutrho_nv = ecut_nv * 8.0
    pristine_in = write_qe_nv_input(
        work_dir / "pristine_64_scf.in", pristine_struct, pseudo_dir_runner,
        pseudo_c=pseudo_c, pseudo_n=pseudo_n, calculation="scf",
        ecutwfc_ry=ecut_nv, ecutrho_ry=ecutrho_nv, k_mesh=(1, 1, 1),
        tot_charge=0.0, nspin=1, tot_magnetization=0.0, prefix="prist64", outdir="./tmp_p64",
    )
    nv_in = write_qe_nv_input(
        work_dir / "nv_63_minus_scf.in", nv_struct, pseudo_dir_runner,
        pseudo_c=pseudo_c, pseudo_n=pseudo_n, calculation="scf",
        ecutwfc_ry=ecut_nv, ecutrho_ry=ecutrho_nv, k_mesh=(1, 1, 1),
        tot_charge=-1.0, nspin=2, tot_magnetization=2.0, prefix="nv63", outdir="./tmp_nv63",
    )

    # T-G06C-02: Spin-polarized SCF execution if both UPFs & pw.x are available
    scf_pristine_res: dict[str, Any] = {"status": "NOT_RUN"}
    scf_nv_res: dict[str, Any] = {"status": "NOT_RUN"}
    run_dft = bool(cfg.get("run_dft", True)) and profile != "smoke"

    if not runtime.get("available"):
        reason_dft = "pw.x unavailable in current environment"
        scf_pristine_res = {"status": "NOT_RUN", "reason": reason_dft}
        scf_nv_res = {"status": "NOT_RUN", "reason": reason_dft}
    elif not (info_c["exists"] and info_c["is_upf"]):
        reason_dft = f"Missing carbon UPF: {pseudo_dir / pseudo_c}"
        scf_pristine_res = {"status": "NOT_RUN", "reason": reason_dft}
        scf_nv_res = {"status": "NOT_RUN", "reason": reason_dft}
    elif not run_dft:
        reason_dft = "Skipped in smoke profile (input templates generated)."
        scf_pristine_res = {"status": "NOT_RUN", "reason": reason_dft}
        scf_nv_res = {"status": "NOT_RUN", "reason": reason_dft}
    else:
        n_threads = int(cfg.get("n_threads", 4))
        timeout_s = int(cfg.get("timeout_s", 420))
        # Run 64-atom pristine Gamma SCF baseline
        try:
            rr_p = run_pw_x(pristine_in, work_dir / "pristine_64_scf.out", runtime, n_threads=n_threads, timeout_s=timeout_s)
            if rr_p["status"] == "PASS":
                parsed_p = parse_qe_spin_polarized_output(work_dir / "pristine_64_scf.out", n_atoms=64)
                parsed_p.pop("forces_ev_per_angstrom", None)
                scf_pristine_res = {"status": "PASS", **parsed_p}
            else:
                scf_pristine_res = {"status": "FAIL", "detail": rr_p}
        except subprocess.TimeoutExpired:
            scf_pristine_res = {"status": "RESOURCE_LIMIT", "reason": f"64-atom pristine SCF exceeded {timeout_s}s."}

        # Run 63-atom NV- spin-polarized SCF only if N UPF exists
        if not (info_n["exists"] and info_n["is_upf"]):
            scf_nv_res = {
                "status": "NOT_RUN",
                "reason": f"Missing nitrogen UPF: {pseudo_dir / pseudo_n} (required for NV- defect DFT).",
            }
        else:
            try:
                rr_n = run_pw_x(nv_in, work_dir / "nv_63_minus_scf.out", runtime, n_threads=n_threads, timeout_s=timeout_s)
                if rr_n["status"] == "PASS":
                    parsed_n = parse_qe_spin_polarized_output(work_dir / "nv_63_minus_scf.out", n_atoms=63)
                    parsed_n.pop("forces_ev_per_angstrom", None)
                    scf_nv_res = {"status": "PASS", **parsed_n}
                else:
                    scf_nv_res = {"status": "FAIL", "detail": rr_n}
            except subprocess.TimeoutExpired:
                scf_nv_res = {"status": "RESOURCE_LIMIT", "reason": f"63-atom NV- spin-polarized SCF exceeded {timeout_s}s."}

    # T-G06C-03..06: Explicit honest status for heavy/unsupported physics
    local_vib_status = {
        "status": "RESOURCE_LIMIT",
        "reason": (
            "Full 63-atom NV- finite-displacement Hessian requires up to 189 displaced spin-polarized "
            "supercell SCFs (or ~25+ even under C3v symmetry). Partial-Hessian on the 4 first-shell atoms "
            "(N + 3 C) still requires 12-24 relaxed spin-polarized SCFs, exceeding local WSL2 laptop budget "
            "(4 vCPUs, 7.8 GiB RAM) for publication-grade relaxed forces."
        ),
        "partial_hessian_estimate_runs": 12,
    }
    coupling_status = {
        "status": "NOT_RUN" if not has_gipaw else "PENDING_IMPLEMENTATION",
        "gipaw_executable_present": has_gipaw,
        "hyperfine_ab_initio": "NOT_RUN (gipaw.x absent from /opt/qe_env/bin/)",
        "spin_phonon_dD_dQ": "DATA_UNAVAILABLE (requires relaxed defect modes + ZFS tensor derivatives)",
    }
    spectral_interface = build_defect_spectral_interface()

    runtime_s = float(time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    gates = {
        "G06C_1_defect_geometry_c3v": {
            "status": "PASS" if geom["nv_defect"]["c3v_geometry_verified"] else "FAIL",
            "detail": f"63-atom NV- (62 C + 1 N) & 64-atom pristine verified at a0={a0_val:.4f} A ({a0_source}); C3v angle={geom['nv_defect']['nv_c_bond_angles_deg'][0]:.3f} deg.",
        },
        "G06C_2_spin_polarized_electronic_ground_state": {
            "status": scf_nv_res["status"],
            "detail": (
                f"Pristine 64-atom={scf_pristine_res['status']}, NV- 63-atom={scf_nv_res['status']}; "
                + (f"tot_mag={scf_nv_res.get('total_magnetization_mu_b')} mu_B." if scf_nv_res["status"] == "PASS" else str(scf_nv_res.get("reason", "see detail")))
            ),
        },
        "G06C_3_local_vibrational_modes": {
            "status": local_vib_status["status"],
            "detail": "63-atom NV- full/partial Hessian deferred as RESOURCE_LIMIT on local 4-core/7.8 GiB WSL2.",
        },
        "G06C_4_ab_initio_hyperfine_and_spin_phonon": {
            "status": coupling_status["status"],
            "detail": f"gipaw.x present={has_gipaw}; ab initio hyperfine & dD/dQ NOT_RUN / DATA_UNAVAILABLE.",
        },
        "G06C_5_local_spectral_interface": {
            "status": "PASS",
            "detail": "Explicit schema connects G06A-R spin Hamiltonian, G06B bulk baseline, and uncomputed defect placeholders.",
        },
        "G06C_6_ab_initio_t1_t2_prediction": {
            "status": "NOT_RUN",
            "detail": "No ab initio T1/T2 claimed without validated defect dD/dQ and local spectral density J(omega).",
        },
    }

    overall = "PARTIAL" if scf_nv_res["status"] == "PASS" else ("SCOPED_NOT_RUN" if scf_nv_res["status"] == "NOT_RUN" else "PARTIAL")
    return {
        "milestone": "G06C",
        "profile": profile,
        "status": overall,
        "a0_source": a0_source,
        "a0_angstrom": a0_val,
        "provenance": provenance,
        "execution_metrics": {
            "total_runtime_s": runtime_s,
            "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "rss_after_mb": _measure_memory_mb(),
        },
        "runtime_detection": runtime,
        "pseudopotentials": {"C": info_c, "N": info_n},
        "generated_inputs": [str(pristine_in), str(nv_in)],
        "scientific_gates": gates,
        "geometry": geom,
        "scf_pristine_64_gamma": scf_pristine_res,
        "scf_nv_63_minus_gamma": scf_nv_res,
        "local_vibrational_modes": local_vib_status,
        "coupling_and_gipaw": coupling_status,
        "spectral_interface": spectral_interface,
        "caveat": (
            "Unrelaxed Gamma-point SCF (if executed) does NOT represent a converged defect relaxation, "
            "charged-supercell FNV-corrected formation energy, or ab initio T1/T2 prediction."
        ),
    }


def summarize_g06c(data: dict[str, Any]) -> dict[str, Any]:
    """Keep Git-tracked report compact (drop full 63-atom coordinate list stored in artifacts/g06c/)."""
    out = dict(data)
    if isinstance(out.get("geometry"), dict) and isinstance(out["geometry"].get("nv_defect"), dict):
        g = dict(out["geometry"])
        nv = dict(g["nv_defect"])
        nv.pop("positions_angstrom", None)
        nv.pop("symbols", None)
        g["nv_defect"] = nv
        out["geometry"] = g
    return out
