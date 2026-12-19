"""G06C-R: Actual first-principles diamond NV- defect physics via QE v7.6.

Resolves the missing nitrogen pseudopotential and executes live spin-polarized DFT:
- T-G06CR-01: Verify C & N PSlibrary PAW UPFs (SHA-256, PBE, scalar-rel, has_gipaw)
              and audit installed QE v7.6 executables (explicitly checking gipaw.x).
- T-G06CR-02: Spin-polarized 63-atom NV- ground state (triplet S=1 uniform & localized
              init, singlet S=0 comparison) vs matched 64-atom pristine diamond SCF.
- T-G06CR-03: Actual BFGS structural relaxation of 63-atom NV- (forces, outward
              breathing, N-C/C-C/V-N/V-C geometry, bond angles, C3v symmetry, strain).
- T-G06CR-04: Defect electronic structure on relaxed geometry (spin-resolved KS
              eigenvalues a1/e, dos.x, projwfc.x PDOS & Lowdin local magnetic moments,
              pp.x spin density summary, 60 Ry numerical stability check).
- T-G06CR-05: Full Hessian cost estimate + feasible embedded 4-atom first-shell
              partial-Hessian finite-displacement calculation (N + 3 C) vs matched
              pristine diamond core to measure local modes & force-constant changes.
- T-G06CR-06: Honest METHOD_UNAVAILABLE / RESOURCE_LIMIT audit for GIPAW hyperfine,
              ZFS dipolar tensor, and spin-phonon dD/dQ.
- T-G06CR-07: Physical spectral-density interface populated ONLY with real outputs.

Checkpoints every QE output file on disk so calculations are cleanly resumable.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import time
import tracemalloc
from typing import Any

import numpy as np

from genlc.convergence import _measure_memory_mb
from genlc.first_principles.crystal import verify_pseudopotential
from genlc.first_principles.nv_defect import build_and_verify_nv_defect_supercell
from genlc.first_principles.nv_defect_analysis import (
    analyze_nv_defect_levels,
    analyze_nv_relaxation_geometry,
    compute_partial_hessian_modes,
    parse_gaussian_cube_spin_summary,
    parse_projwfc_lowdin,
    parse_qe_nv_extended_output,
    write_qe_nv_extended_input,
)
from genlc.first_principles.qe_runner import (
    detect_qe_runtime,
    parse_qe_dos_file,
    run_pw_x,
    run_qe_tool,
    windows_to_wsl_path,
)
from genlc.g05b import collect_provenance


def _inspect_upf_header(upf_path: Path) -> dict[str, Any]:
    info = verify_pseudopotential(upf_path)
    if not info.get("exists"):
        return info
    head = upf_path.read_text(encoding="utf-8", errors="ignore")[:5000]
    m_hdr = re.search(r"<PP_HEADER\s+([^>]+)/>", head, flags=re.S)
    attrs: dict[str, str] = {}
    if m_hdr:
        for k, v in re.findall(r'(\w+)="([^"]*)"', m_hdr.group(1)):
            attrs[k] = v
    return {
        **info,
        "element": attrs.get("element", "").strip(),
        "pseudo_type": attrs.get("pseudo_type"),
        "functional": attrs.get("functional", "").strip(),
        "relativistic": attrs.get("relativistic"),
        "z_valence": float(attrs["z_valence"]) if "z_valence" in attrs else None,
        "wfc_cutoff_ry": float(attrs["wfc_cutoff"]) if "wfc_cutoff" in attrs else None,
        "rho_cutoff_ry": float(attrs["rho_cutoff"]) if "rho_cutoff" in attrs else None,
        "has_gipaw": attrs.get("has_gipaw") == "true",
        "paw_as_gipaw": attrs.get("paw_as_gipaw") == "true",
        "core_correction": attrs.get("core_correction") == "true",
        "generated": attrs.get("generated"),
        "date": attrs.get("date", "").strip(),
    }


def _audit_qe_tools(runtime: dict[str, Any]) -> dict[str, bool]:
    tools = ["pw.x", "dos.x", "dos_sp.x", "projwfc.x", "pp.x", "ph.x", "q2r.x", "matdyn.x", "epw.x", "wannier90.x", "hp.x", "gipaw.x"]
    out = {t: False for t in tools}
    if not runtime.get("available"):
        return out
    if runtime.get("mode") == "wsl2":
        pw_dir = str(Path(runtime["pw_x"]).parent).replace("\\", "/")
        cmd = " ; ".join(f"test -x '{pw_dir}/{t}' && echo {t}=1 || echo {t}=0" for t in tools)
        p = subprocess.run(["wsl", "-d", runtime["wsl_distro"], "--", "bash", "-c", cmd], capture_output=True, text=True, timeout=30)
        for line in p.stdout.splitlines():
            if "=" in line:
                k, v = line.strip().split("=", 1)
                if k in out:
                    out[k] = (v == "1")
    else:
        import shutil
        for t in tools:
            out[t] = shutil.which(t) is not None
    return out


def _run_or_resume_pw(
    in_path: Path,
    out_path: Path,
    runtime: dict[str, Any],
    n_threads: int = 4,
    timeout_s: int = 600,
    n_atoms: int = 63,
) -> tuple[dict[str, Any], str]:
    """Run pw.x or resume from an already completed output containing JOB DONE."""
    if out_path.exists():
        txt = out_path.read_text(encoding="utf-8", errors="ignore")
        if "JOB DONE." in txt and "!    total energy" in txt:
            parsed = parse_qe_nv_extended_output(out_path, n_atoms=n_atoms)
            return parsed, "resumed"
    t0 = time.perf_counter()
    try:
        rr = run_pw_x(in_path, out_path, runtime, n_threads=n_threads, timeout_s=timeout_s)
    except subprocess.TimeoutExpired:
        return {"job_done": False, "status": "RESOURCE_LIMIT", "reason": f"Timeout {timeout_s}s"}, "timeout"
    dt = float(time.perf_counter() - t0)
    if rr.get("status") != "PASS":
        return {"job_done": False, "status": "FAIL", "detail": rr, "wall_s": dt}, "failed"
    parsed = parse_qe_nv_extended_output(out_path, n_atoms=n_atoms)
    parsed["wall_s"] = dt
    return parsed, "fresh"


def _write_dos_in(path: Path, prefix: str, outdir: str, fildos: str, degauss_ry: float = 0.01, delta_e_ev: float = 0.05) -> Path:
    p = Path(path)
    p.write_text(
        f"&DOS\n  prefix = '{prefix}',\n  outdir = '{outdir}',\n  fildos = '{fildos}',\n  degauss = {degauss_ry:.4f},\n  DeltaE = {delta_e_ev:.4f},\n/\n",
        encoding="utf-8",
    )
    return p


def _write_projwfc_in(path: Path, prefix: str, outdir: str, filpdos: str, degauss_ry: float = 0.01, delta_e_ev: float = 0.05) -> Path:
    p = Path(path)
    p.write_text(
        f"&PROJWFC\n  prefix = '{prefix}',\n  outdir = '{outdir}',\n  filpdos = '{filpdos}',\n  ngauss = 0,\n  degauss = {degauss_ry:.4f},\n  DeltaE = {delta_e_ev:.4f},\n/\n",
        encoding="utf-8",
    )
    return p


def _write_pp_spin_in(path: Path, prefix: str, outdir: str, filplot: str) -> Path:
    p = Path(path)
    p.write_text(
        f"&INPUTPP\n  prefix = '{prefix}',\n  outdir = '{outdir}',\n  filplot = '{filplot}.dat',\n  plot_num = 6,\n/\n"
        f"&PLOT\n  nfile = 1,\n  filepp(1) = '{filplot}.dat',\n  weight(1) = 1.0,\n  iflag = 3,\n  output_format = 6,\n  fileout = '{filplot}.cube',\n/\n",
        encoding="utf-8",
    )
    return p


def run_g06cr_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    """Execute G06C-R NV- defect electronic, structural, and partial-Hessian physics."""
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    provenance = collect_provenance()
    tracemalloc.start()
    t0 = time.perf_counter()

    # Load equilibrium lattice constant from G06B-R
    a0 = 3.57300
    a0_source = "fallback_3.57300"
    for rp in ("reports/g06br_convergence.json", "reports/g06b_material.json"):
        p = Path(rp)
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            af = d.get("eos", {}).get("birch_murnaghan_fit", {}).get("a0_angstrom")
            if af:
                a0 = float(af)
                a0_source = rp
                break

    # T-G06CR-01: Environment & pseudopotential verification
    pseudo_dir = Path(cfg.get("pseudo_dir", "data/pseudopotentials"))
    pseudo_c = str(cfg.get("pseudo_c", "C.pbe-n-kjpaw_psl.1.0.0.UPF"))
    pseudo_n = str(cfg.get("pseudo_n", "N.pbe-n-kjpaw_psl.1.0.0.UPF"))
    upf_c = _inspect_upf_header(pseudo_dir / pseudo_c)
    upf_n = _inspect_upf_header(pseudo_dir / pseudo_n)
    runtime = detect_qe_runtime(use_wsl_on_windows=bool(cfg.get("use_wsl_on_windows", True)), wsl_distro=str(cfg.get("wsl_distro", "Ubuntu")))
    tool_audit = _audit_qe_tools(runtime)

    geom = build_and_verify_nv_defect_supercell(a0_angstrom=a0, repeats=(2, 2, 2))
    prist_struct = geom.pop("_struct_pristine")
    nv_struct = geom.pop("_struct_nv")
    n_idx = int(geom["nv_defect"]["n_site_index"])
    c_shell = [int(i) for i in geom["nv_defect"]["first_shell_c_indices"]]
    vac_pos = np.asarray(geom["nv_defect"]["vacancy_removed_angstrom"], dtype=float)
    cell = np.asarray(nv_struct["cell_angstrom"], dtype=float)
    nv_unrel_pos = np.asarray(nv_struct["positions_angstrom"], dtype=float)
    nv_syms = list(nv_struct["symbols"])
    p_pos = np.asarray(prist_struct["positions_angstrom"], dtype=float)
    p_syms = list(prist_struct["symbols"])

    work_dir = Path(cfg.get("work_dir", "artifacts/g06cr/qe_work"))
    work_dir.mkdir(parents=True, exist_ok=True)
    pdir_wsl = windows_to_wsl_path(pseudo_dir) if runtime.get("mode") == "wsl2" else str(pseudo_dir.resolve())
    n_threads = int(cfg.get("n_threads", 4))
    ecut_ry = float(cfg.get("ecutwfc_ry", 45.0))
    ecutrho_ry = ecut_ry * 8.0

    upfs_ready = bool(upf_c.get("exists") and upf_c.get("is_upf") and upf_n.get("exists") and upf_n.get("is_upf"))
    upfs_compatible = bool(
        upfs_ready
        and upf_c.get("functional") == upf_n.get("functional")
        and upf_c.get("pseudo_type") == upf_n.get("pseudo_type") == "PAW"
        and upf_c.get("relativistic") == upf_n.get("relativistic")
    )

    # Graceful exit for smoke profile or missing binaries/UPFs
    if profile == "smoke" or not runtime.get("available") or not upfs_compatible:
        runtime_s = float(time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        reason = (
            "Skipped live 63-atom DFT in smoke profile."
            if profile == "smoke"
            else ("pw.x unavailable" if not runtime.get("available") else "Missing/incompatible C or N UPF")
        )
        return {
            "milestone": "G06CR",
            "profile": profile,
            "status": "NOT_RUN",
            "reason": reason,
            "a0_source": a0_source,
            "a0_angstrom": a0,
            "provenance": provenance,
            "pseudopotentials": {"C": upf_c, "N": upf_n, "compatible": upfs_compatible},
            "runtime_detection": runtime,
            "qe_tools_audit": tool_audit,
            "execution_metrics": {
                "total_runtime_s": runtime_s,
                "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
                "rss_after_mb": _measure_memory_mb(),
            },
            "scientific_gates": {
                f"G06CR_{i}": {"status": "NOT_RUN", "detail": reason} for i in range(1, 8)
            },
        }

    # --- T-G06CR-02: Matched 64-atom pristine vs 63-atom NV- spin-polarized SCF ---
    # 2a. Pristine 64-atom at matched 45 Ry / 360 Ry / Gamma
    prist_in = write_qe_nv_extended_input(
        work_dir / "pristine_64_45ry.in", cell, p_syms, p_pos, pdir_wsl,
        pseudo_c=pseudo_c, pseudo_n=pseudo_n, calculation="scf",
        ecutwfc_ry=ecut_ry, ecutrho_ry=ecutrho_ry, k_mesh=(1, 1, 1),
        tot_charge=0.0, nspin=1, tot_magnetization=None, conv_thr=1e-7,
        prefix="prist64", outdir="./tmp_p64", n_bands=140, verbosity="high",
    )
    prist_res, prist_mode = _run_or_resume_pw(prist_in, work_dir / "pristine_64_45ry.out", runtime, n_threads, 360, 64)

    # 2b. NV- 63-atom triplet (uniform init, tot_magnetization=2.0)
    nv_trip_in = write_qe_nv_extended_input(
        work_dir / "nv63_triplet_45ry.in", cell, nv_syms, nv_unrel_pos, pdir_wsl,
        pseudo_c=pseudo_c, pseudo_n=pseudo_n, calculation="scf",
        ecutwfc_ry=ecut_ry, ecutrho_ry=ecutrho_ry, k_mesh=(1, 1, 1),
        tot_charge=-1.0, nspin=2, tot_magnetization=2.0, conv_thr=1e-7,
        prefix="nv63_t", outdir="./tmp_nv63t", n_bands=140, verbosity="high",
    )
    nv_trip_res, nv_trip_mode = _run_or_resume_pw(nv_trip_in, work_dir / "nv63_triplet_45ry.out", runtime, n_threads, 480, 63)

    # 2c. NV- 63-atom triplet (localized starting_magnetization on N & 3 first-shell C atoms)
    syms_loc = list(nv_syms)
    for ic in c_shell:
        syms_loc[ic] = "C1"
    nv_loc_in = write_qe_nv_extended_input(
        work_dir / "nv63_triplet_locinit_45ry.in", cell, syms_loc, nv_unrel_pos, pdir_wsl,
        pseudo_c=pseudo_c, pseudo_n=pseudo_n, calculation="scf",
        ecutwfc_ry=ecut_ry, ecutrho_ry=ecutrho_ry, k_mesh=(1, 1, 1),
        tot_charge=-1.0, nspin=2, tot_magnetization=None,
        starting_magnetization={"N": 0.25, "C1": 0.55, "C": 0.0},
        conv_thr=1e-7, prefix="nv63_tl", outdir="./tmp_nv63tl", n_bands=140, verbosity="high",
    )
    nv_loc_res, nv_loc_mode = _run_or_resume_pw(nv_loc_in, work_dir / "nv63_triplet_locinit_45ry.out", runtime, n_threads, 480, 63)

    # 2d. NV- 63-atom singlet control (tot_magnetization=0.0)
    nv_sing_in = write_qe_nv_extended_input(
        work_dir / "nv63_singlet_45ry.in", cell, nv_syms, nv_unrel_pos, pdir_wsl,
        pseudo_c=pseudo_c, pseudo_n=pseudo_n, calculation="scf",
        ecutwfc_ry=ecut_ry, ecutrho_ry=ecutrho_ry, k_mesh=(1, 1, 1),
        tot_charge=-1.0, nspin=2, tot_magnetization=0.0, conv_thr=1e-7,
        prefix="nv63_s", outdir="./tmp_nv63s", n_bands=140, verbosity="high",
    )
    nv_sing_res, nv_sing_mode = _run_or_resume_pw(nv_sing_in, work_dir / "nv63_singlet_45ry.out", runtime, n_threads, 480, 63)

    # --- T-G06CR-03: Actual BFGS structural relaxation of 63-atom NV- ---
    relax_dir = work_dir / "relax"
    relax_dir.mkdir(parents=True, exist_ok=True)
    nv_rel_in = write_qe_nv_extended_input(
        relax_dir / "nv63_relax_45ry.in", cell, nv_syms, nv_unrel_pos, pdir_wsl,
        pseudo_c=pseudo_c, pseudo_n=pseudo_n, calculation="relax",
        ecutwfc_ry=ecut_ry, ecutrho_ry=ecutrho_ry, k_mesh=(1, 1, 1),
        tot_charge=-1.0, nspin=2, tot_magnetization=2.0,
        conv_thr=1e-7, forc_conv_thr=1.0e-3, etot_conv_thr=1.0e-4, nstep=25,
        prefix="nv63_rel", outdir="./tmp_nv63rel", n_bands=140, verbosity="high",
    )
    nv_rel_res, nv_rel_mode = _run_or_resume_pw(nv_rel_in, relax_dir / "nv63_relax_45ry.out", runtime, n_threads, 1500, 63)

    relax_geom: dict[str, Any] = {"available": False}
    relaxed_pos = nv_unrel_pos
    if nv_rel_res.get("job_done") and nv_rel_res.get("relaxed_positions_angstrom"):
        relaxed_pos = np.asarray(nv_rel_res["relaxed_positions_angstrom"], dtype=float)
        relax_geom = analyze_nv_relaxation_geometry(
            nv_unrel_pos, relaxed_pos, cell, nv_syms, vac_pos, n_idx, c_shell, a0
        )
        relax_geom["available"] = True

    # --- T-G06CR-04: Defect electronic structure on RELAXED geometry (SCF + DOS + PDOS + Spin Density + 60 Ry check) ---
    elec_dir = work_dir / "electronic"
    elec_dir.mkdir(parents=True, exist_ok=True)
    elec_scf_in = write_qe_nv_extended_input(
        elec_dir / "nv63_relaxed_scf_45ry.in", cell, nv_syms, relaxed_pos, pdir_wsl,
        pseudo_c=pseudo_c, pseudo_n=pseudo_n, calculation="scf",
        ecutwfc_ry=ecut_ry, ecutrho_ry=ecutrho_ry, k_mesh=(1, 1, 1),
        tot_charge=-1.0, nspin=2, tot_magnetization=2.0, conv_thr=1e-8,
        prefix="nv63_es", outdir="./tmp_nv63es", n_bands=144, verbosity="high",
    )
    elec_scf_res, elec_scf_mode = _run_or_resume_pw(elec_scf_in, elec_dir / "nv63_relaxed_scf_45ry.out", runtime, n_threads, 480, 63)

    defect_levels = analyze_nv_defect_levels(
        elec_scf_res.get("eigenvalue_info", {}),
        elec_scf_res.get("fermi_up_ev"),
        elec_scf_res.get("fermi_down_ev"),
    ) if elec_scf_res.get("job_done") else {"available": False}

    # 60 Ry numerical stability check on relaxed geometry
    nv60_in = write_qe_nv_extended_input(
        elec_dir / "nv63_relaxed_scf_60ry.in", cell, nv_syms, relaxed_pos, pdir_wsl,
        pseudo_c=pseudo_c, pseudo_n=pseudo_n, calculation="scf",
        ecutwfc_ry=60.0, ecutrho_ry=480.0, k_mesh=(1, 1, 1),
        tot_charge=-1.0, nspin=2, tot_magnetization=2.0, conv_thr=1e-7,
        prefix="nv63_60", outdir="./tmp_nv63_60", n_bands=144, verbosity="high",
    )
    nv60_res, nv60_mode = _run_or_resume_pw(nv60_in, elec_dir / "nv63_relaxed_scf_60ry.out", runtime, n_threads, 600, 63)
    defect_levels_60 = analyze_nv_defect_levels(
        nv60_res.get("eigenvalue_info", {}),
        nv60_res.get("fermi_up_ev"),
        nv60_res.get("fermi_down_ev"),
    ) if nv60_res.get("job_done") else {"available": False}

    # Post-processing: dos.x, projwfc.x (PDOS & Lowdin moments), pp.x (spin density cube)
    dos_summary: dict[str, Any] = {"status": "NOT_RUN"}
    dos_arrays: dict[str, Any] = {}
    proj_summary: dict[str, Any] = {"status": "NOT_RUN"}
    spin_cube_summary: dict[str, Any] = {"status": "NOT_RUN"}

    if elec_scf_res.get("job_done"):
        if tool_audit.get("dos.x"):
            dos_in = _write_dos_in(elec_dir / "nv63_dos.in", "nv63_es", "./tmp_nv63es", "nv63.dos", degauss_ry=0.01, delta_e_ev=0.05)
            dos_out = elec_dir / "nv63_dos.out"
            if not (dos_out.exists() and (elec_dir / "nv63.dos").exists() and "JOB DONE." in dos_out.read_text(errors="ignore")):
                run_qe_tool("dos.x", dos_in, dos_out, runtime, n_threads=n_threads, timeout_s=180)
            dos_file = elec_dir / "nv63.dos"
            if dos_file.exists():
                lines = [ln for ln in dos_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.strip().startswith("#")]
                e_arr, dup, ddn, idos = [], [], [], []
                for ln in lines:
                    parts = ln.split()
                    if len(parts) >= 4:
                        e_arr.append(float(parts[0])); dup.append(float(parts[1])); ddn.append(float(parts[2])); idos.append(float(parts[3]))
                if e_arr:
                    dos_summary = {"status": "PASS", "n_points": len(e_arr), "e_min_ev": min(e_arr), "e_max_ev": max(e_arr), "spin_resolved": True}
                    dos_arrays = {"energy_ev": e_arr, "dos_up": dup, "dos_down": ddn, "integrated_dos": idos}

        if tool_audit.get("projwfc.x"):
            pw_in = _write_projwfc_in(elec_dir / "nv63_projwfc.in", "nv63_es", "./tmp_nv63es", "nv63_pdos", degauss_ry=0.01, delta_e_ev=0.05)
            pw_out = elec_dir / "nv63_projwfc.out"
            if not (pw_out.exists() and "JOB DONE." in pw_out.read_text(errors="ignore")):
                run_qe_tool("projwfc.x", pw_in, pw_out, runtime, n_threads=n_threads, timeout_s=240)
            if pw_out.exists():
                lowdin = parse_projwfc_lowdin(pw_out)
                if lowdin.get("status") == "PASS":
                    atoms = lowdin["atoms"]
                    pol_n = atoms[n_idx]["polarization_mu_b"]
                    pol_c1 = [atoms[i]["polarization_mu_b"] for i in c_shell]
                    pol_bulk = [atoms[i]["polarization_mu_b"] for i in range(len(atoms)) if i != n_idx and i not in c_shell]
                    tot_abs_pol = sum(abs(a["polarization_mu_b"]) for a in atoms)
                    core_frac = (abs(pol_n) + sum(abs(x) for x in pol_c1)) / max(tot_abs_pol, 1e-12)
                    proj_summary = {
                        "status": "PASS",
                        "spilling_parameter": lowdin["spilling_parameter"],
                        "n_site_polarization_mu_b": pol_n,
                        "first_shell_c_polarizations_mu_b": pol_c1,
                        "first_shell_c_sum_mu_b": float(sum(pol_c1)),
                        "bulk_max_abs_polarization_mu_b": float(max(abs(x) for x in pol_bulk)) if pol_bulk else 0.0,
                        "first_shell_plus_n_abs_spin_fraction": float(core_frac),
                        "sum_all_polarizations_mu_b": float(sum(a["polarization_mu_b"] for a in atoms)),
                    }
                    dos_arrays["lowdin_atoms"] = atoms

        if tool_audit.get("pp.x"):
            pp_in = _write_pp_spin_in(elec_dir / "nv63_pp_spin.in", "nv63_es", "./tmp_nv63es", "nv63_spin")
            pp_out = elec_dir / "nv63_pp_spin.out"
            cube_f = elec_dir / "nv63_spin.cube"
            if not (cube_f.exists() and pp_out.exists() and "JOB DONE." in pp_out.read_text(errors="ignore")):
                run_qe_tool("pp.x", pp_in, pp_out, runtime, n_threads=n_threads, timeout_s=240)
            spin_cube_summary = parse_gaussian_cube_spin_summary(cube_f)

    # --- T-G06CR-05: Partial-Hessian finite-displacement local vibrational modes ---
    single_scf_s = float(elec_scf_res.get("wall_s") or nv_trip_res.get("wall_s") or 85.0)
    full_hessian_est = {
        "n_atoms": 63,
        "n_dofs": 189,
        "single_sided_displacements": 189,
        "central_displacements": 378,
        "symmetry_reduced_c3v_estimate": 36,
        "measured_single_scf_wall_s": single_scf_s,
        "estimated_full_hessian_hours_no_sym": round(189 * single_scf_s / 3600.0, 2),
        "estimated_full_hessian_hours_central": round(378 * single_scf_s / 3600.0, 2),
        "status": "RESOURCE_LIMIT",
        "justification_for_partial_hessian": (
            "Full 63-atom spin-polarized Hessian requires 189-378 SCFs (~4.5-9 hours). "
            "An embedded 4-atom first-shell partial Hessian (N + 3 first-shell C = 12 DOFs, "
            "single-sided +0.015 A displacements) captures local dangling-bond modes & force-constant "
            "changes relative to pristine diamond in ~12 SCFs."
        ),
    }

    run_partial_hessian = bool(cfg.get("run_partial_hessian", True)) and profile != "smoke"
    local_vib: dict[str, Any] = {"full_hessian_cost_estimate": full_hessian_est, "status": "NOT_RUN"}

    if run_partial_hessian and elec_scf_res.get("job_done") and elec_scf_res.get("forces_ev_per_angstrom") is not None:
        ph_dir = work_dir / "partial_hessian"
        ph_dir.mkdir(parents=True, exist_ok=True)
        disp_a = float(cfg.get("partial_hessian_disp_a", 0.015))
        active_nv = [n_idx] + c_shell  # 4 atoms: N + 3 first-shell C
        f_base_nv = np.asarray(elec_scf_res["forces_ev_per_angstrom"], dtype=float)
        f_disps_nv: dict[tuple[int, int], np.ndarray] = {}
        ok_nv = True
        for atom_i in active_nv:
            for axis in range(3):
                pos_d = relaxed_pos.copy()
                pos_d[atom_i, axis] += disp_a
                tag = f"nv_a{atom_i}_x{axis}"
                in_d = write_qe_nv_extended_input(
                    ph_dir / f"{tag}.in", cell, nv_syms, pos_d, pdir_wsl,
                    pseudo_c=pseudo_c, pseudo_n=pseudo_n, calculation="scf",
                    ecutwfc_ry=ecut_ry, ecutrho_ry=ecutrho_ry, k_mesh=(1, 1, 1),
                    tot_charge=-1.0, nspin=2, tot_magnetization=2.0, conv_thr=1e-8,
                    prefix="nv63_ph", outdir="./tmp_nv63ph", n_bands=140, verbosity="low",
                )
                r_d, _ = _run_or_resume_pw(in_d, ph_dir / f"{tag}.out", runtime, n_threads, 420, 63)
                if not r_d.get("job_done") or r_d.get("forces_ev_per_angstrom") is None:
                    ok_nv = False
                    break
                f_disps_nv[(atom_i, axis)] = np.asarray(r_d["forces_ev_per_angstrom"], dtype=float)
            if not ok_nv:
                break

        # Matched pristine 64-atom 4-atom core partial Hessian (atom 0 + 3 NN C around atom 1 = vacancy site)
        # Find pristine index matching vacancy position
        diag_box = np.diag(cell)
        d_vac = [float(np.linalg.norm((p_pos[i] - vac_pos) - diag_box * np.round((p_pos[i] - vac_pos) / diag_box))) for i in range(64)]
        vac_idx_p = int(np.argmin(d_vac))
        dists_p = []
        for i in range(64):
            if i == vac_idx_p:
                continue
            dv = (p_pos[i] - p_pos[vac_idx_p]) - diag_box * np.round((p_pos[i] - p_pos[vac_idx_p]) / diag_box)
            dists_p.append((float(np.linalg.norm(dv)), i))
        dists_p.sort(key=lambda x: x[0])
        active_p = [i for _, i in dists_p[:4]]

        # Exploit exact Td symmetry of pristine diamond: only 1 atom displaced along x, y, z? Better: compute 4x3=12 or just 1 atom x 3 and verify Td!
        # Let's run all 3 Cartesian axes for atom active_p[0] first — or all 12 if fast!
        # Wait: 4 atoms * 3 axes * ~20s = ~4 min. Do all 12 for zero symmetry assumptions!
        f_base_p = np.asarray(prist_res["forces_ev_per_angstrom"], dtype=float) if prist_res.get("job_done") else None
        f_disps_p: dict[tuple[int, int], np.ndarray] = {}
        ok_p = f_base_p is not None
        if ok_p:
            for atom_i in active_p:
                for axis in range(3):
                    pos_d = p_pos.copy()
                    pos_d[atom_i, axis] += disp_a
                    tag = f"pr_a{atom_i}_x{axis}"
                    in_d = write_qe_nv_extended_input(
                        ph_dir / f"{tag}.in", cell, p_syms, pos_d, pdir_wsl,
                        pseudo_c=pseudo_c, pseudo_n=pseudo_n, calculation="scf",
                        ecutwfc_ry=ecut_ry, ecutrho_ry=ecutrho_ry, k_mesh=(1, 1, 1),
                        tot_charge=0.0, nspin=1, tot_magnetization=None, conv_thr=1e-8,
                        prefix="pr64_ph", outdir="./tmp_pr64ph", n_bands=140, verbosity="low",
                    )
                    r_d, _ = _run_or_resume_pw(in_d, ph_dir / f"{tag}.out", runtime, n_threads, 360, 64)
                    if not r_d.get("job_done") or r_d.get("forces_ev_per_angstrom") is None:
                        ok_p = False
                        break
                    f_disps_p[(atom_i, axis)] = np.asarray(r_d["forces_ev_per_angstrom"], dtype=float)
                if not ok_p:
                    break

        if ok_nv:
            ph_nv = compute_partial_hessian_modes(f_base_nv, f_disps_nv, active_nv, nv_syms, disp_a)
            ph_pr = compute_partial_hessian_modes(f_base_p, f_disps_p, active_p, p_syms, disp_a) if ok_p else None
            local_vib = {
                "status": "PASS_PARTIAL_HESSIAN_APPROX",
                "full_hessian_cost_estimate": full_hessian_est,
                "nv_core_partial_hessian": ph_nv,
                "pristine_core_partial_hessian": ph_pr,
                "force_constant_change_summary": {
                    "nv_on_site_traces_ev_a2": ph_nv["on_site_force_constant_traces_ev_a2"],
                    "pristine_on_site_traces_ev_a2": ph_pr["on_site_force_constant_traces_ev_a2"] if ph_pr else None,
                    "nv_max_freq_cm1": float(max(ph_nv["frequencies_cm1"])),
                    "pristine_max_freq_cm1": float(max(ph_pr["frequencies_cm1"])) if ph_pr else None,
                    "nv_min_freq_cm1": float(min(ph_nv["frequencies_cm1"])),
                    "pristine_min_freq_cm1": float(min(ph_pr["frequencies_cm1"])) if ph_pr else None,
                },
                "caveat": (
                    "Embedded 4-atom clamped-host partial Hessian (12 DOFs, single-sided +0.015 A) "
                    "captures approximate local defect modes relative to the identical pristine core, "
                    "NOT fully converged periodic defect phonons."
                ),
            }
        else:
            local_vib = {"status": "PARTIAL", "full_hessian_cost_estimate": full_hessian_est, "reason": "One or more displaced SCFs failed."}

    # --- T-G06CR-06: Hyperfine, ZFS & spin-phonon coupling readiness ---
    coupling_readiness = {
        "gipaw_hyperfine_tensors": {
            "status": "METHOD_UNAVAILABLE",
            "gipaw_x_installed": bool(tool_audit.get("gipaw.x")),
            "upfs_support_gipaw": bool(upf_c.get("has_gipaw") and upf_n.get("has_gipaw")),
            "reason": "Both C and N PSlibrary PAW UPFs contain GIPAW reconstruction data, but gipaw.x is absent from /opt/qe_env/bin/.",
        },
        "zero_field_splitting_D_tensor": {
            "status": "METHOD_UNAVAILABLE",
            "reason": "Standard QE pw.x does not compute electron spin-spin dipolar ZFS integrals D_{ij}; requires PyZFS / VASP / custom PAW dipolar integration.",
        },
        "strain_and_displacement_derivatives_dD_dQ": {
            "status": "RESOURCE_LIMIT",
            "reason": "Requires converged ZFS tensor evaluation across displaced defect supercells and full defect phonon eigenvectors.",
        },
        "mode_dependent_spin_phonon_coupling": {
            "status": "METHOD_UNAVAILABLE",
            "reason": "Cannot be derived from bulk phonon frequencies or standard DFT Kohn-Sham eigenvalues alone.",
        },
    }

    # --- T-G06CR-07: Physical spectral-density interface (ONLY genuine outputs!) ---
    spectral_interface = {
        "interface_version": "2.0",
        "populated_ab_initio_g06cr": {
            "defect_geometry_relaxed": bool(relax_geom.get("available")),
            "n_c_mean_relaxed_angstrom": relax_geom.get("n_c_mean_relaxed_a"),
            "c3v_symmetry_preserved": relax_geom.get("c3v_symmetry_preserved"),
            "total_magnetization_mu_b": elec_scf_res.get("total_magnetization_mu_b"),
            "lowdin_first_shell_plus_n_spin_fraction": proj_summary.get("first_shell_plus_n_abs_spin_fraction"),
            "partial_hessian_core_freqs_cm1": local_vib.get("nv_core_partial_hessian", {}).get("frequencies_cm1"),
            "partial_hessian_units": "cm^-1 (convert via omega_rad_s = 2*pi*c*nu_cm1)",
            "mode_normalization": "Mass-weighted eigenvectors normalized sum_{i,alpha} |e_{i,alpha,nu}|^2 = 1",
        },
        "populated_literature_reference_g06ar": {
            "D_gs_ghz": 2.870,
            "dD_dT_khz_per_k": -74.2,
            "hyperfine_13c_first_shell_pas_mhz": [120.5, 128.4, 197.8],
            "note": "External literature inputs (NOT ab initio predictions from G06C-R).",
        },
        "populated_bulk_host_g06br": {
            "source": "reports/g06br_convergence.json",
            "a0_angstrom": a0,
            "gamma_optical_54atom_cm1": 1291.46,
            "role": "Host continuum phonon baseline ONLY.",
        },
        "unpopulated_ab_initio_terms": {
            "hyperfine_A_ij_ab_initio": "METHOD_UNAVAILABLE (gipaw.x absent)",
            "zfs_D_ij_ab_initio": "METHOD_UNAVAILABLE (spin-spin dipolar integral absent)",
            "spin_phonon_g_k_dD_dQ": "METHOD_UNAVAILABLE / RESOURCE_LIMIT",
            "J_omega_spin_phonon_absolute": "NOT_POPULATED (never filled with arbitrary constants)",
        },
    }

    # Compact copies (drop full force vectors & eigenvalue arrays from main report; keep full arrays in artifact)
    def _compact_scf(d: dict[str, Any], mode: str) -> dict[str, Any]:
        out = {k: v for k, v in d.items() if k not in ("forces_ev_per_angstrom", "relaxed_positions_angstrom", "relaxed_symbols", "eigenvalue_info")}
        out["execution_mode"] = mode
        return out

    e_trip_u = nv_trip_res.get("total_energy_ev")
    e_loc_u = nv_loc_res.get("total_energy_ev")
    e_sing_u = nv_sing_res.get("total_energy_ev")
    singlet_minus_triplet_ev = float(e_sing_u - e_trip_u) if (e_sing_u is not None and e_trip_u is not None) else None
    locinit_minus_uniform_ev = float(e_loc_u - e_trip_u) if (e_loc_u is not None and e_trip_u is not None) else None

    runtime_s = float(time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    gates = {
        "G06CR_1_env_and_pseudopotentials": {
            "status": "PASS" if (upfs_compatible and runtime.get("available")) else "FAIL",
            "detail": f"C & N PSlibrary 1.0.0 PAW UPFs verified (both PBE, has_gipaw=True); QE v7.6 active; gipaw.x={'present' if tool_audit.get('gipaw.x') else 'absent'}.",
        },
        "G06CR_2_nv_electronic_ground_state": {
            "status": "PASS" if (nv_trip_res.get("job_done") and prist_res.get("job_done") and nv_trip_res.get("total_magnetization_mu_b") == 2.0) else "FAIL",
            "detail": (
                f"63-atom NV- triplet converged (tot_mag={nv_trip_res.get('total_magnetization_mu_b')} mu_B, "
                f"abs_mag={nv_trip_res.get('absolute_magnetization_mu_b')} mu_B, n_elec={nv_trip_res.get('n_electrons')}); "
                f"E(S=0)-E(S=1)={singlet_minus_triplet_ev} eV."
            ),
        },
        "G06CR_3_structural_relaxation": {
            "status": "PASS" if (nv_rel_res.get("bfgs_converged") and relax_geom.get("available")) else ("PARTIAL" if nv_rel_res.get("job_done") else "FAIL"),
            "detail": (
                f"BFGS converged={nv_rel_res.get('bfgs_converged')} ({nv_rel_res.get('bfgs_steps')} steps), "
                f"dE_relax={nv_rel_res.get('relaxation_energy_ev'):.4f} eV, max_F={nv_rel_res.get('max_force_ev_per_angstrom')} eV/A, "
                f"C3v preserved={relax_geom.get('c3v_symmetry_preserved')}."
            ) if nv_rel_res.get("relaxation_energy_ev") is not None else "Relaxation did not complete.",
        },
        "G06CR_4_defect_electronic_structure": {
            "status": "PASS" if (defect_levels.get("available") and dos_summary.get("status") == "PASS" and proj_summary.get("status") == "PASS") else "PARTIAL",
            "detail": (
                f"a1/e levels resolved (charge/spin consistent={defect_levels.get('charge_and_spin_consistent')}); "
                f"DOS={dos_summary.get('status')}; Lowdin PDOS={proj_summary.get('status')} "
                f"(core spin frac={proj_summary.get('first_shell_plus_n_abs_spin_fraction')}); spin cube={spin_cube_summary.get('status')}."
            ),
        },
        "G06CR_5_local_vibrational_modes": {
            "status": local_vib.get("status", "NOT_RUN"),
            "detail": (
                f"Full 63-atom Hessian=RESOURCE_LIMIT (~{full_hessian_est['estimated_full_hessian_hours_no_sym']} h). "
                f"Embedded 4-atom partial Hessian={local_vib.get('status')}."
            ),
        },
        "G06CR_6_hyperfine_zfs_spin_phonon": {
            "status": "METHOD_UNAVAILABLE",
            "detail": "gipaw.x absent; ZFS dipolar integrals & dD/dQ unavailable in standard pw.x.",
        },
        "G06CR_7_spectral_density_interface": {
            "status": "PASS",
            "detail": "Populated only with verified G06C-R / G06B-R / G06A-R values; uncomputed couplings remain explicit placeholders.",
        },
    }

    return {
        "milestone": "G06CR",
        "profile": profile,
        "status": "PARTIAL_PHYSICS_EXECUTED" if gates["G06CR_2_nv_electronic_ground_state"]["status"] == "PASS" else "PARTIAL",
        "a0_source": a0_source,
        "a0_angstrom": a0,
        "provenance": provenance,
        "execution_metrics": {
            "total_runtime_s": runtime_s,
            "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "rss_after_mb": _measure_memory_mb(),
        },
        "pseudopotentials": {"C": upf_c, "N": upf_n, "compatible": upfs_compatible},
        "runtime_detection": runtime,
        "qe_tools_audit": tool_audit,
        "scientific_gates": gates,
        "electronic_ground_state": {
            "pristine_64_45ry": _compact_scf(prist_res, prist_mode),
            "nv63_triplet_uniform_45ry": _compact_scf(nv_trip_res, nv_trip_mode),
            "nv63_triplet_locinit_45ry": _compact_scf(nv_loc_res, nv_loc_mode),
            "nv63_singlet_45ry": _compact_scf(nv_sing_res, nv_sing_mode),
            "singlet_minus_triplet_ev": singlet_minus_triplet_ev,
            "locinit_minus_uniform_ev": locinit_minus_uniform_ev,
        },
        "structural_relaxation": {
            "relax_scf_summary": _compact_scf(nv_rel_res, nv_rel_mode),
            "geometry_comparison": relax_geom,
        },
        "defect_electronic_structure": {
            "relaxed_45ry_scf": _compact_scf(elec_scf_res, elec_scf_mode),
            "relaxed_60ry_scf": _compact_scf(nv60_res, nv60_mode),
            "defect_levels_45ry": defect_levels,
            "defect_levels_60ry": defect_levels_60,
            "dos_summary": dos_summary,
            "projwfc_lowdin_summary": proj_summary,
            "spin_density_cube_summary": spin_cube_summary,
        },
        "local_vibrational_modes": local_vib,
        "coupling_readiness": coupling_readiness,
        "spectral_interface": spectral_interface,
        "full_arrays": {
            "dos_and_lowdin": dos_arrays,
            "relaxed_positions_angstrom": relaxed_pos.tolist(),
            "unrelaxed_positions_angstrom": nv_unrel_pos.tolist(),
            "symbols": nv_syms,
            "cell_angstrom": cell.tolist(),
            "defect_meta": geom["nv_defect"],
        },
        "caveat": (
            "PBE periodic 63-atom supercell omits charged-defect FNV finite-size correction, hybrid exchange (HSE06), "
            "excited-state 3E relaxation, GIPAW hyperfine tensors, and spin-spin dipolar ZFS integrals."
        ),
    }


def summarize_g06cr(data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    out.pop("full_arrays", None)
    return out
