"""Quantum ESPRESSO `pw.x` runner & parser supporting native Linux and Windows->WSL2 (G06B)."""
from __future__ import annotations

import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from typing import Any

import numpy as np

RY_TO_EV = 13.605693122994
BOHR_TO_ANGSTROM = 0.529177210903
RY_BOHR_TO_EV_ANGSTROM = RY_TO_EV / BOHR_TO_ANGSTROM


def windows_to_wsl_path(win_path: str | Path) -> str:
    """Convert a Windows absolute path like C:\\foo\\bar to /mnt/c/foo/bar."""
    p = Path(win_path).resolve()
    s = str(p).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        return f"/mnt/{drive}{s[2:]}"
    return s


def detect_qe_runtime(use_wsl_on_windows: bool = True, wsl_distro: str = "Ubuntu") -> dict[str, Any]:
    """Detect whether pw.x (native or via WSL2) and phonopy/ase are executable."""
    native_pw = shutil.which("pw.x")
    if native_pw:
        ver = _get_cmd_version([native_pw, "--version"])
        return {
            "available": True,
            "mode": "native",
            "pw_x": native_pw,
            "wsl_distro": None,
            "version_line": ver,
        }
    if platform.system() == "Windows" and use_wsl_on_windows and shutil.which("wsl"):
        try:
            proc = subprocess.run(
                ["wsl", "-d", wsl_distro, "--", "bash", "-c", "test -x /opt/qe_env/bin/pw.x && echo /opt/qe_env/bin/pw.x || which pw.x"],
                capture_output=True, text=True, timeout=20,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                pw_path = proc.stdout.strip().splitlines()[0]
                ver = _get_cmd_version(["wsl", "-d", wsl_distro, "--", "bash", "-c", f"{pw_path} --version 2>&1 | head -n 3 || true"])
                return {
                    "available": True,
                    "mode": "wsl2",
                    "pw_x": pw_path,
                    "wsl_distro": wsl_distro,
                    "version_line": ver,
                }
        except Exception as exc:
            return {"available": False, "mode": "none", "pw_x": None, "error": str(exc)}
    return {"available": False, "mode": "none", "pw_x": None, "wsl_distro": None}


def _get_cmd_version(cmd: list[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return (p.stdout + p.stderr).strip().splitlines()[0] if (p.stdout + p.stderr).strip() else "unknown"
    except Exception:
        return "unknown"


def write_qe_scf_input(
    path: str | Path,
    cell_angstrom: np.ndarray,
    symbols: list[str],
    positions_angstrom: np.ndarray,
    pseudo_dir: str,
    pseudo_file: str,
    ecutwfc_ry: float = 60.0,
    ecutrho_ry: float = 480.0,
    k_mesh: tuple[int, int, int] = (6, 6, 6),
    conv_thr: float = 1.0e-9,
    calculation: str = "scf",
    prefix: str = "diamond",
    outdir: str = "./tmp",
    n_bands: int | None = None,
    k_points_explicit: list[tuple[float, float, float, float]] | None = None,
    k_points_mode: str = "automatic",
    mass_amu: float = 12.011,
    tprnfor: bool = True,
    tstress: bool = True,
) -> Path:
    """Write a Quantum ESPRESSO `pw.x` input file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "&CONTROL",
        f"  calculation = '{calculation}',",
        f"  prefix = '{prefix}',",
        f"  outdir = '{outdir}',",
        f"  pseudo_dir = '{pseudo_dir}',",
        f"  tprnfor = {'.true.' if tprnfor else '.false.'},",
        f"  tstress = {'.true.' if tstress else '.false.'},",
        "  verbosity = 'high'," if calculation == "bands" else "  verbosity = 'low',",
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {len(symbols)},",
        "  ntyp = 1,",
        f"  ecutwfc = {ecutwfc_ry:.2f},",
        f"  ecutrho = {ecutrho_ry:.2f},",
    ]
    if n_bands is not None:
        lines.append(f"  nbnd = {int(n_bands)},")
    lines += [
        "  occupations = 'fixed',",
        "/",
        "&ELECTRONS",
        f"  conv_thr = {conv_thr:.1e},".replace("e-", "d-").replace("e+", "d+"),
        "  mixing_beta = 0.7,",
        "/",
        "ATOMIC_SPECIES",
        f"  C  {mass_amu:.6f}  {pseudo_file}",
        "CELL_PARAMETERS angstrom",
    ]
    for row in cell_angstrom:
        lines.append(f"  {row[0]:16.10f} {row[1]:16.10f} {row[2]:16.10f}")
    lines.append("ATOMIC_POSITIONS angstrom")
    for sym, pos in zip(symbols, positions_angstrom):
        lines.append(f"  {sym:2s} {pos[0]:16.10f} {pos[1]:16.10f} {pos[2]:16.10f}")
    if k_points_mode == "crystal_b" and k_points_explicit is not None:
        lines.append("K_POINTS crystal_b")
        lines.append(str(len(k_points_explicit)))
        for kx, ky, kz, w in k_points_explicit:
            lines.append(f"  {kx:12.8f} {ky:12.8f} {kz:12.8f} {int(w)}")
    elif k_points_mode == "crystal" and k_points_explicit is not None:
        lines.append("K_POINTS crystal")
        lines.append(str(len(k_points_explicit)))
        for kx, ky, kz, w in k_points_explicit:
            lines.append(f"  {kx:12.8f} {ky:12.8f} {kz:12.8f} {w:.8f}")
    else:
        lines.append("K_POINTS automatic")
        lines.append(f"  {k_mesh[0]} {k_mesh[1]} {k_mesh[2]} 0 0 0")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def run_pw_x(
    in_path: str | Path,
    out_path: str | Path,
    runtime: dict[str, Any],
    n_threads: int = 4,
    timeout_s: int = 300,
) -> dict[str, Any]:
    """Execute Quantum ESPRESSO `pw.x` on `in_path` writing stdout to `out_path`."""
    in_p = Path(in_path).resolve()
    out_p = Path(out_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if not runtime.get("available"):
        return {"status": "NOT_RUN", "reason": "pw.x unavailable"}

    work_dir = in_p.parent
    if runtime["mode"] == "native":
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(int(n_threads))
        with open(in_p, "r", encoding="utf-8") as fin, open(out_p, "w", encoding="utf-8") as fout:
            proc = subprocess.run(
                [runtime["pw_x"]], stdin=fin, stdout=fout, stderr=subprocess.STDOUT,
                cwd=str(work_dir), env=env, timeout=timeout_s,
            )
    else:
        distro = runtime["wsl_distro"]
        wsl_dir = windows_to_wsl_path(work_dir)
        wsl_in = windows_to_wsl_path(in_p)
        wsl_out = windows_to_wsl_path(out_p)
        pw_bin = runtime["pw_x"]
        cmd_str = f"cd '{wsl_dir}' && OMP_NUM_THREADS={int(n_threads)} '{pw_bin}' < '{wsl_in}' > '{wsl_out}' 2>&1"
        proc = subprocess.run(["wsl", "-d", distro, "--", "bash", "-c", cmd_str], timeout=timeout_s)

    text = out_p.read_text(encoding="utf-8", errors="ignore") if out_p.exists() else ""
    done = "JOB DONE." in text
    return {
        "status": "PASS" if (proc.returncode == 0 and done) else "FAIL",
        "returncode": int(proc.returncode),
        "job_done": bool(done),
        "out_path": str(out_p),
    }


def parse_qe_output(out_path: str | Path, n_atoms: int, require_energy: bool = True) -> dict[str, Any]:
    """Parse total energy (Ry, eV), forces (eV/A), pressure (GPa), HOMO/LUMO, and bands from pw.x output."""
    text = Path(out_path).read_text(encoding="utf-8", errors="ignore")
    e_matches = re.findall(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", text)
    if not e_matches and require_energy:
        raise ValueError(f"No converged total energy found in {out_path}")
    e_ry = float(e_matches[-1]) if e_matches else None
    e_ev = e_ry * RY_TO_EV if e_ry is not None else None

    p_match = re.search(r"P=\s*([+-]?\d+\.\d+)", text)
    pressure_gpa = float(p_match.group(1)) * 0.1 if p_match else None  # kbar -> GPa

    # Parse atomic forces in Ry/Bohr -> eV/Angstrom
    forces = np.zeros((n_atoms, 3), dtype=float)
    f_block = re.search(r"Forces acting on atoms.*?\n\n(.*?)\n\n", text, flags=re.S)
    if f_block:
        for line in f_block.group(1).splitlines():
            m = re.search(r"atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)", line)
            if m:
                idx = int(m.group(1)) - 1
                if 0 <= idx < n_atoms:
                    forces[idx] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
    forces_ev_a = forces * RY_BOHR_TO_EV_ANGSTROM

    # Parse HOMO/LUMO if reported
    hl_match = re.search(r"highest occupied, lowest unoccupied level \(ev\):\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)", text)
    homo_ev = float(hl_match.group(1)) if hl_match else None
    lumo_ev = float(hl_match.group(2)) if hl_match else None

    # Parse k-point band eigenvalues for band structure
    kpoints: list[list[float]] = []
    bands_ev: list[list[float]] = []
    band_pat = re.compile(r"k\s*=\s*([+-]?\d+\.\d+)\s*([+-]?\d+\.\d+)\s*([+-]?\d+\.\d+).*?\n\s*\n(.*?)(?=\n\s*\n|\n\s*highest|\n\s*Writing|\n\s*JOB|\Z)", re.S)
    for m in band_pat.finditer(text):
        nums = [float(x) for x in re.findall(r"[+-]?\d+\.\d+", m.group(4))]
        if nums:
            kpoints.append([float(m.group(1)), float(m.group(2)), float(m.group(3))])
            bands_ev.append(nums)

    return {
        "total_energy_ry": e_ry,
        "total_energy_ev": e_ev,
        "energy_per_atom_ev": (e_ev / float(n_atoms)) if e_ev is not None else None,
        "pressure_gpa": pressure_gpa,
        "forces_ev_per_angstrom": forces_ev_a.tolist(),
        "max_force_ev_per_angstrom": float(np.max(np.linalg.norm(forces_ev_a, axis=1))),
        "homo_ev": homo_ev,
        "lumo_ev": lumo_ev,
        "kohn_sham_gap_ev": float(lumo_ev - homo_ev) if (homo_ev is not None and lumo_ev is not None) else None,
        "kpoints_cart": kpoints,
        "bands_ev": bands_ev,
        "job_done": "JOB DONE." in text,
    }


def write_qe_dos_input(
    path: str | Path,
    prefix: str = "dia_dos",
    outdir: str = "./tmp_eq",
    fildos: str = "diamond.dos",
    degauss_ry: float = 0.01,
    delta_e_ev: float = 0.05,
    emin_ev: float | None = None,
    emax_ev: float | None = None,
) -> Path:
    """Write a Quantum ESPRESSO `dos.x` input file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "&DOS",
        f"  prefix = '{prefix}',",
        f"  outdir = '{outdir}',",
        f"  fildos = '{fildos}',",
        f"  degauss = {degauss_ry:.4f},",
        f"  DeltaE = {delta_e_ev:.4f},",
    ]
    if emin_ev is not None:
        lines.append(f"  Emin = {emin_ev:.2f},")
    if emax_ev is not None:
        lines.append(f"  Emax = {emax_ev:.2f},")
    lines.append("/")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def run_qe_tool(
    tool_name: str,
    in_path: str | Path,
    out_path: str | Path,
    runtime: dict[str, Any],
    n_threads: int = 4,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Execute an auxiliary QE executable (e.g., `dos.x`, `pp.x`, `projwfc.x`)."""
    in_p = Path(in_path).resolve()
    out_p = Path(out_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if not runtime.get("available"):
        return {"status": "NOT_RUN", "reason": f"{tool_name} unavailable"}

    work_dir = in_p.parent
    if runtime["mode"] == "native":
        exe = shutil.which(tool_name)
        if not exe:
            return {"status": "NOT_RUN", "reason": f"{tool_name} not found on PATH"}
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(int(n_threads))
        with open(in_p, "r", encoding="utf-8") as fin, open(out_p, "w", encoding="utf-8") as fout:
            proc = subprocess.run(
                [exe], stdin=fin, stdout=fout, stderr=subprocess.STDOUT,
                cwd=str(work_dir), env=env, timeout=timeout_s,
            )
    else:
        distro = runtime["wsl_distro"]
        pw_bin = Path(runtime["pw_x"])
        tool_bin = str(pw_bin.parent / tool_name).replace("\\", "/")
        wsl_dir = windows_to_wsl_path(work_dir)
        wsl_in = windows_to_wsl_path(in_p)
        wsl_out = windows_to_wsl_path(out_p)
        cmd_str = f"test -x '{tool_bin}' && cd '{wsl_dir}' && OMP_NUM_THREADS={int(n_threads)} '{tool_bin}' < '{wsl_in}' > '{wsl_out}' 2>&1"
        proc = subprocess.run(["wsl", "-d", distro, "--", "bash", "-c", cmd_str], timeout=timeout_s)

    text = out_p.read_text(encoding="utf-8", errors="ignore") if out_p.exists() else ""
    done = "JOB DONE." in text
    return {
        "status": "PASS" if (proc.returncode == 0 and done) else "FAIL",
        "returncode": int(proc.returncode),
        "job_done": bool(done),
        "out_path": str(out_p),
    }


def parse_qe_dos_file(dos_path: str | Path) -> dict[str, Any]:
    """Parse a Quantum ESPRESSO `fildos` output file."""
    p = Path(dos_path)
    if not p.exists():
        return {"status": "FAIL", "reason": f"Missing DOS file: {p}"}
    energies, dos_vals, int_dos = [], [], []
    ef_ev = None
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            m = re.search(r"EFermi\s*=\s*([+-]?\d+\.\d+)", s)
            if m:
                ef_ev = float(m.group(1))
            continue
        parts = s.split()
        if len(parts) >= 3:
            energies.append(float(parts[0]))
            dos_vals.append(float(parts[1]))
            int_dos.append(float(parts[2]))
    return {
        "status": "PASS" if energies else "FAIL",
        "fermi_energy_ev": ef_ev,
        "energy_ev": energies,
        "dos_states_per_ev": dos_vals,
        "integrated_dos": int_dos,
        "n_points": len(energies),
    }
