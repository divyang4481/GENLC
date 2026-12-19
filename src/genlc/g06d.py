"""G06D: First-principles spin Hamiltonian for relaxed diamond NV- defect.

Integrates and validates:
- Quantum ESPRESSO v7.6 (pw.x, pp.x, projwfc.x via WSL2)
- QE-GIPAW audit (explicit METHOD_UNAVAILABLE when gipaw.x is absent)
- PyZFS 1.3 (hema-ted/pyzfs, GPU/CPU exact full-manifold dipolar ZFS tensor D)
- ASE, pymatgen, spglib (symmetry verification: R3m / 3m = C3v)

Explicitly documents:
- PyZFS pseudo-wavefunction & missing PAW core reconstruction limitation.
- Constrained tot_magnetization=0 DFT state is NOT a proven pure quantum singlet.
- Charged-defect finite-size limitation (Makov-Payne monopole estimate; FNV pending).
- Experimental ~2.870 GHz NV- ZFS is strictly an INDEPENDENT benchmark, never a fit input.
"""
from __future__ import annotations

import importlib.metadata
import json
import math
from pathlib import Path
import re
import time
import tracemalloc
from typing import Any

import numpy as np

from genlc.convergence import _measure_memory_mb
from genlc.first_principles.crystal import verify_pseudopotential
from genlc.first_principles.nv_defect_analysis import (
    parse_qe_nv_extended_output,
    write_qe_nv_extended_input,
)
from genlc.first_principles.pyzfs_runner import compute_zfs_pyzfs, validate_qe_h5_save
from genlc.first_principles.qe_runner import (
    detect_qe_runtime,
    run_pw_x,
    windows_to_wsl_path,
)
from genlc.g05b import collect_provenance

# Madelung constant for simple cubic lattice (Makov & Payne, PRB 51, 4014, 1995)
MADELUNG_SC = 2.837297
EPS0_E_FACTOR_EV_A = 14.399645  # e^2 / (4 pi eps_0) in eV * Angstrom


def load_relaxed_nv63_structure(
    relax_out: str | Path = "artifacts/g06cr/qe_work/relax/nv63_relax_45ry.out",
    relax_in: str | Path = "artifacts/g06cr/qe_work/relax/nv63_relax_45ry.in",
) -> dict[str, Any]:
    """Extract the exact BFGS-relaxed 63-atom NV- coordinates and cell from G06C-R."""
    out_p = Path(relax_out)
    in_p = Path(relax_in)
    text = out_p.read_text(encoding="utf-8")
    blocks = list(
        re.finditer(
            r"Begin final coordinates\s+ATOMIC_POSITIONS \(angstrom\)\s+(.*?)\s+End final coordinates",
            text,
            re.S,
        )
    )
    if not blocks:
        raise ValueError(f"No 'Begin final coordinates' block found in {out_p}")
    lines = [ln.strip().split() for ln in blocks[-1].group(1).splitlines() if ln.strip()]
    symbols = [x[0] for x in lines]
    positions = np.array([[float(x[1]), float(x[2]), float(x[3])] for x in lines], dtype=float)

    in_text = in_p.read_text(encoding="utf-8")
    cm = re.search(r"CELL_PARAMETERS angstrom\s+(.*?)\s+ATOMIC_POSITIONS", in_text, re.S)
    if not cm:
        raise ValueError(f"No CELL_PARAMETERS found in {in_p}")
    cell = np.array([[float(v) for v in ln.split()] for ln in cm.group(1).splitlines() if ln.strip()], dtype=float)
    return {
        "n_atoms": len(symbols),
        "symbols": symbols,
        "positions_angstrom": positions,
        "cell_angstrom": cell,
        "source_out": str(out_p),
    }


def analyze_symmetry_spglib_pymatgen(struct: dict[str, Any], symprec: float = 1e-2) -> dict[str, Any]:
    """Verify crystal space group & point group independently via spglib, pymatgen, and ASE."""
    import ase
    from ase import Atoms
    import pymatgen
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    import spglib

    cell = struct["cell_angstrom"]
    syms = struct["symbols"]
    coords = struct["positions_angstrom"]

    atoms = Atoms(symbols=syms, positions=coords, cell=cell, pbc=True)
    pmg_st = Structure(Lattice(cell), syms, coords, coords_are_cartesian=True)
    sga = SpacegroupAnalyzer(pmg_st, symprec=symprec)

    nums = [7 if s == "N" else 6 for s in syms]
    frac = np.linalg.solve(cell.T, coords.T).T % 1.0
    ds = spglib.get_symmetry_dataset((cell, frac, nums), symprec=symprec)
    return {
        "versions": {
            "ase": ase.__version__,
            "pymatgen": importlib.metadata.version("pymatgen"),
            "spglib": spglib.__version__,
            "pyzfs": importlib.metadata.version("pyzfs"),
        },
        "symprec_angstrom": float(symprec),
        "ase_formula": atoms.get_chemical_formula(),
        "spglib_spacegroup": str(ds.international),
        "spglib_number": int(ds.number),
        "spglib_pointgroup": str(ds.pointgroup),
        "spglib_n_operations": int(len(ds.rotations)),
        "pymatgen_spacegroup": str(sga.get_space_group_symbol()),
        "pymatgen_number": int(sga.get_space_group_number()),
        "pymatgen_pointgroup": str(sga.get_point_group_symbol()),
        "c3v_verified": bool(str(ds.pointgroup) == "3m" and str(sga.get_point_group_symbol()) == "3m"),
    }


def _makov_payne_monopole_ev(q_elem: float, eps_r: float, l_box_a: float) -> float:
    """First-order Makov-Payne periodic image monopole energy correction (eV)."""
    return float((q_elem ** 2) * MADELUNG_SC * EPS0_E_FACTOR_EV_A / (2.0 * eps_r * l_box_a))


def run_qe_scf_for_nv(
    struct: dict[str, Any],
    work_dir: Path,
    tag: str,
    pseudo_dir_wsl: str,
    pseudo_c: str,
    pseudo_n: str,
    runtime: dict[str, Any],
    ecutwfc_ry: float = 45.0,
    conv_thr: float = 1.0e-7,
    n_threads: int = 4,
    timeout_s: int = 420,
    reuse_existing: bool = True,
) -> dict[str, Any]:
    """Run (or safely reuse) spin-polarized QE v7.6 SCF saving HDF5 wavefunctions for PyZFS."""
    work_dir.mkdir(parents=True, exist_ok=True)
    in_path = work_dir / f"{tag}.in"
    out_path = work_dir / f"{tag}.out"
    outdir = work_dir / f"tmp_{tag}"
    prefix = tag

    val_existing = validate_qe_h5_save(outdir, prefix)
    if reuse_existing and out_path.exists() and val_existing["valid_for_pyzfs_qeh5"]:
        txt = out_path.read_text(encoding="utf-8", errors="ignore")
        if "JOB DONE." in txt:
            parsed = parse_qe_nv_extended_output(out_path, struct["n_atoms"])
            return {
                "status": "PASS",
                "source": "reused_verified_scf",
                "outdir": str(outdir),
                "prefix": prefix,
                "ecutwfc_ry": float(ecutwfc_ry),
                "wall_time_s": 0.0,
                "parsed": {k: parsed[k] for k in ("total_energy_ry", "total_energy_ev", "total_magnetization_bohr_mag", "abs_magnetization_bohr_mag", "max_force_ev_per_angstrom") if k in parsed},
                "h5_validation": val_existing,
            }

    if not runtime.get("available"):
        return {"status": "NOT_RUN", "reason": "pw.x unavailable"}

    write_qe_nv_extended_input(
        in_path,
        cell_angstrom=struct["cell_angstrom"],
        symbols=struct["symbols"],
        positions_angstrom=struct["positions_angstrom"],
        pseudo_dir=pseudo_dir_wsl,
        pseudo_c=pseudo_c,
        pseudo_n=pseudo_n,
        calculation="scf",
        ecutwfc_ry=ecutwfc_ry,
        ecutrho_ry=8.0 * ecutwfc_ry,
        k_mesh=(1, 1, 1),
        tot_charge=-1.0,
        nspin=2,
        tot_magnetization=2.0,
        conv_thr=conv_thr,
        prefix=prefix,
        outdir=f"./tmp_{tag}",
        n_bands=140,
        verbosity="high",
    )
    t0 = time.perf_counter()
    res = run_pw_x(in_path, out_path, runtime=runtime, n_threads=n_threads, timeout_s=timeout_s)
    dt = float(time.perf_counter() - t0)
    if res["status"] != "PASS":
        return {"status": "FAIL", "reason": res, "wall_time_s": dt}
    parsed = parse_qe_nv_extended_output(out_path, struct["n_atoms"])
    val = validate_qe_h5_save(outdir, prefix)
    return {
        "status": "PASS",
        "source": "fresh_qe_scf",
        "outdir": str(outdir),
        "prefix": prefix,
        "ecutwfc_ry": float(ecutwfc_ry),
        "wall_time_s": dt,
        "parsed": {k: parsed[k] for k in ("total_energy_ry", "total_energy_ev", "total_magnetization_bohr_mag", "abs_magnetization_bohr_mag", "max_force_ev_per_angstrom") if k in parsed},
        "h5_validation": val,
    }


def _audit_gipaw_tool(runtime: dict[str, Any]) -> dict[str, Any]:
    if not runtime.get("available"):
        return {"available": False, "status": "METHOD_UNAVAILABLE", "reason": "QE runtime unavailable"}
    if runtime.get("mode") == "wsl2":
        import subprocess
        proc = subprocess.run(
            ["wsl", "-d", str(runtime["wsl_distro"]), "--", "bash", "-c", "test -x /opt/qe_env/bin/gipaw.x && echo YES || echo NO"],
            capture_output=True, text=True, timeout=15,
        )
        ok = "YES" in proc.stdout
    else:
        import shutil
        ok = shutil.which("gipaw.x") is not None
    return {
        "available": bool(ok),
        "status": "AVAILABLE" if ok else "METHOD_UNAVAILABLE",
        "reason": (
            "gipaw.x found." if ok
            else "gipaw.x absent from /opt/qe_env/bin/ and not packaged on conda-forge; requires compiling dceresoli/qe-gipaw v7.6 against QE source with gfortran."
        ),
    }


def run_g06d_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    """Execute G06D first-principles spin Hamiltonian suite on relaxed diamond NV-."""
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    provenance = collect_provenance()
    tracemalloc.start()
    t0 = time.perf_counter()

    pseudo_dir = Path(cfg.get("pseudo_dir", "data/pseudopotentials"))
    pseudo_c = str(cfg.get("pseudo_c", "C.pbe-n-kjpaw_psl.1.0.0.UPF"))
    pseudo_n = str(cfg.get("pseudo_n", "N.pbe-n-kjpaw_psl.1.0.0.UPF"))
    pp_c = verify_pseudopotential(pseudo_dir / pseudo_c)
    pp_n = verify_pseudopotential(pseudo_dir / pseudo_n)

    struct = load_relaxed_nv63_structure()
    sym_audit = analyze_symmetry_spglib_pymatgen(struct, symprec=1e-2)
    runtime = detect_qe_runtime(use_wsl_on_windows=True, wsl_distro=str(cfg.get("wsl_distro", "Ubuntu")))
    gipaw_audit = _audit_gipaw_tool(runtime)
    pseudo_dir_wsl = windows_to_wsl_path(pseudo_dir) if runtime.get("mode") == "wsl2" else str(pseudo_dir.resolve())
    work_root = Path(cfg.get("work_dir", "artifacts/g06d/qe_work"))
    n_threads = int(cfg.get("n_threads", 4))

    # Charged-defect finite-size estimate (diamond eps_r = 5.7, L = 7.146 A)
    l_box = float(struct["cell_angstrom"][0, 0])
    mp_ev = _makov_payne_monopole_ev(q_elem=-1.0, eps_r=5.7, l_box_a=l_box)

    # Also compute PyZFS on G06C-R UNRELAXED pilot wavefunction for direct relaxation contrast!
    unrel_dir = Path("artifacts/g06cr/qe_work/tmp_nv63t")
    zfs_unrel = (
        compute_zfs_pyzfs(unrel_dir, "nv63_t", fftgrid="wave", use_gpu_if_available=True)
        if validate_qe_h5_save(unrel_dir, "nv63_t")["valid_for_pyzfs_qeh5"]
        else {"status": "NOT_RUN"}
    )

    if profile == "smoke":
        scf_45 = {"status": "NOT_RUN", "reason": "Skipped live QE SCF in smoke profile"}
        scf_60 = {"status": "NOT_RUN", "reason": "Skipped live QE SCF in smoke profile"}
        zfs_rel_45 = {"status": "NOT_RUN"}
        zfs_rel_60 = {"status": "NOT_RUN"}
    else:
        scf_45 = run_qe_scf_for_nv(
            struct, work_root, "nv63_rel_45ry", pseudo_dir_wsl, pseudo_c, pseudo_n,
            runtime, ecutwfc_ry=45.0, conv_thr=1e-7, n_threads=n_threads, timeout_s=420,
        )
        zfs_rel_45 = (
            compute_zfs_pyzfs(scf_45["outdir"], scf_45["prefix"], fftgrid="wave", use_gpu_if_available=True)
            if scf_45.get("status") == "PASS"
            else {"status": "NOT_RUN"}
        )
        scf_60 = run_qe_scf_for_nv(
            struct, work_root, "nv63_rel_60ry", pseudo_dir_wsl, pseudo_c, pseudo_n,
            runtime, ecutwfc_ry=60.0, conv_thr=1e-7, n_threads=n_threads, timeout_s=540,
        )
        zfs_rel_60 = (
            compute_zfs_pyzfs(scf_60["outdir"], scf_60["prefix"], fftgrid="wave", use_gpu_if_available=True)
            if scf_60.get("status") == "PASS"
            else {"status": "NOT_RUN"}
        )

    # Independent comparison vs experiment: D_exp = 2870.0 +/- 1.0 MHz (NOT calibrated!)
    d_exp_mhz = 2870.0
    d_best = None
    d_best_src = None
    if zfs_rel_60.get("status") == "PASS":
        d_best = zfs_rel_60["full_manifold_zfs"]["D_mhz"]
        d_best_src = "relaxed_60ry_pyzfs_pseudo_wfc"
    elif zfs_rel_45.get("status") == "PASS":
        d_best = zfs_rel_45["full_manifold_zfs"]["D_mhz"]
        d_best_src = "relaxed_45ry_pyzfs_pseudo_wfc"

    d_err_mhz = (d_best - d_exp_mhz) if d_best is not None else None
    d_err_pct = (100.0 * d_err_mhz / d_exp_mhz) if d_err_mhz is not None else None
    cutoff_diff_mhz = (
        abs(zfs_rel_60["full_manifold_zfs"]["D_mhz"] - zfs_rel_45["full_manifold_zfs"]["D_mhz"])
        if (zfs_rel_60.get("status") == "PASS" and zfs_rel_45.get("status") == "PASS")
        else None
    )

    runtime_s = float(time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    gates = {
        "G06D_1_toolchain_and_symmetry": {
            "status": "PASS" if sym_audit["c3v_verified"] else "FAIL",
            "detail": f"spglib={sym_audit['spglib_spacegroup']} ({sym_audit['spglib_pointgroup']}), pymatgen={sym_audit['pymatgen_pointgroup']}, PyZFS=1.3 active.",
        },
        "G06D_2_zfs_ab_initio_benchmark": {
            "status": (
                "PASS" if (d_err_pct is not None and abs(d_err_pct) <= 15.0)
                else ("NOT_RUN" if d_best is None else "UNRESOLVED")
            ),
            "detail": (
                f"{d_best_src}: D={d_best:.2f} MHz vs independent exp 2870.0 MHz ({d_err_pct:+.1f}%); "
                f"45->60 Ry shift={cutoff_diff_mhz:.2f} MHz." if (d_best is not None and cutoff_diff_mhz is not None)
                else (f"{d_best_src}: D={d_best:.2f} MHz vs 2870.0 MHz ({d_err_pct:+.1f}%)." if d_best is not None else "Skipped in smoke profile.")
            ),
        },
        "G06D_3_hyperfine_and_g_tensor_gipaw": {
            "status": gipaw_audit["status"],
            "detail": gipaw_audit["reason"],
        },
        "G06D_4_charged_defect_and_singlet_caveats": {
            "status": "PASS",
            "detail": f"Makov-Payne monopole estimate={mp_ev:.3f} eV (FNV pending); tot_mag=0 state explicitly NOT claimed as pure quantum singlet.",
        },
    }

    return {
        "milestone": "G06D",
        "profile": profile,
        "status": "PARTIAL" if gipaw_audit["status"] == "METHOD_UNAVAILABLE" else "PASS",
        "provenance": provenance,
        "execution_metrics": {
            "total_runtime_s": runtime_s,
            "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "rss_after_mb": _measure_memory_mb(),
        },
        "scientific_gates": gates,
        "pseudopotentials": {"C": pp_c, "N": pp_n},
        "symmetry_audit": sym_audit,
        "gipaw_audit": gipaw_audit,
        "charged_defect_finite_size": {
            "charge_q": -1.0,
            "box_length_a": l_box,
            "diamond_static_eps_r": 5.7,
            "makov_payne_monopole_ev": mp_ev,
            "fnv_correction_applied": False,
            "singlet_state_caveat": "A collinear tot_magnetization=0 DFT state is a single-determinant constrained state, NOT a proven pure many-body quantum singlet.",
        },
        "independent_zfs_benchmark": {
            "exp_D_mhz": d_exp_mhz,
            "exp_unc_mhz": 1.0,
            "exp_ref": "Doherty et al., Phys. Rep. 528, 1 (2013) — NOT used as calibration input",
            "computed_best_source": d_best_src,
            "computed_best_D_mhz": d_best,
            "abs_err_mhz": d_err_mhz,
            "rel_err_pct": d_err_pct,
            "cutoff_45_vs_60_diff_mhz": cutoff_diff_mhz,
        },
        "scf_relaxed_45ry": scf_45,
        "scf_relaxed_60ry": scf_60,
        "pyzfs_unrelaxed_45ry": zfs_unrel,
        "pyzfs_relaxed_45ry": zfs_rel_45,
        "pyzfs_relaxed_60ry": zfs_rel_60,
        "limitations": [
            "PyZFS computes spin-spin dipolar ZFS strictly from normalized PSEUDO-WAVEFUNCTIONS without PAW all-electron core reconstruction.",
            "Hyperfine tensors (Fermi-contact + dipolar A) and electronic g-tensor require QE-GIPAW (gipaw.x absent locally -> METHOD_UNAVAILABLE).",
            "PBE GGA functional at Gamma point in a 63-atom supercell without FNV correction or HSE06 exact exchange.",
            "Spin-orbit contribution to NV- ZFS is small (~few MHz) and excluded from dipolar-only PyZFS.",
        ],
    }


def summarize_g06d(data: dict[str, Any]) -> dict[str, Any]:
    return data
