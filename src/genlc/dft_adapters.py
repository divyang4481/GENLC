"""ASE, Quantum ESPRESSO, and Phonopy readiness adapters for diamond NV- (G06A).

Generates validated crystal structures, QE `pw.x` SCF/relax input templates, and
Phonopy config files + YAML unit-conversion parsers. Explicitly checks external
tool availability and reports `NOT_RUN` when `ase`, `pw.x`, or `phonopy` are absent.
Never reports generated input files as completed DFT calculations.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import yaml

from genlc.materials import thz_to_cm_inv, thz_to_ev, thz_to_hz

# Conventional 8-atom diamond cubic fractional coordinates (Fd-3m)
DIAMOND_CONV_FRAC = np.array(
    [
        [0.00, 0.00, 0.00],
        [0.00, 0.50, 0.50],
        [0.50, 0.00, 0.50],
        [0.50, 0.50, 0.00],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ],
    dtype=float,
)


def detect_external_tools() -> dict[str, Any]:
    """Detect availability of ASE, Phonopy, and Quantum ESPRESSO executables."""
    has_ase = importlib.util.find_spec("ase") is not None
    has_phonopy = importlib.util.find_spec("phonopy") is not None
    pw_path = shutil.which("pw.x")
    phonopy_cli = shutil.which("phonopy")
    return {
        "ase_python": has_ase,
        "phonopy_python": has_phonopy,
        "quantum_espresso_pw_x": pw_path is not None,
        "quantum_espresso_pw_x_path": pw_path,
        "phonopy_cli": phonopy_cli is not None,
        "phonopy_cli_path": phonopy_cli,
        "dft_execution_status": "AVAILABLE" if (pw_path is not None) else "NOT_RUN",
        "phonon_execution_status": "AVAILABLE" if (has_phonopy or phonopy_cli is not None) else "NOT_RUN",
    }


def build_diamond_supercell(
    a0_angstrom: float = 3.567,
    repeats: tuple[int, int, int] = (2, 2, 2),
    create_nv_defect: bool = True,
) -> dict[str, Any]:
    """Generate a conventional diamond cubic supercell with an optional substitutional N + vacancy (NV)."""
    nx, ny, nz = (int(r) for r in repeats)
    if min(nx, ny, nz) < 1:
        raise ValueError(f"Supercell repeats must be >= 1, got {repeats}")
    cell = np.diag([nx * a0_angstrom, ny * a0_angstrom, nz * a0_angstrom])

    symbols: list[str] = []
    positions: list[np.ndarray] = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                shift = np.array([ix, iy, iz], dtype=float)
                for frac in DIAMOND_CONV_FRAC:
                    cart = (frac + shift) * a0_angstrom
                    symbols.append("C")
                    positions.append(cart)

    pos_arr = np.vstack(positions)
    defect_info: dict[str, Any] = {"has_nv": False}
    if create_nv_defect:
        # Replace atom 0 (0,0,0) with N and remove its nearest neighbor at (0.25,0.25,0.25)*a0
        # so the N-V bond lies along [111].
        nn_target = np.array([0.25, 0.25, 0.25], dtype=float) * a0_angstrom
        dists = np.linalg.norm(pos_arr - nn_target[None, :], axis=1)
        vac_idx = int(np.argmin(dists))
        if vac_idx == 0:
            raise RuntimeError("Vacancy index collided with nitrogen site")
        vac_pos = pos_arr[vac_idx].copy()
        symbols[0] = "N"
        keep = [i for i in range(len(symbols)) if i != vac_idx]
        symbols = [symbols[i] for i in keep]
        pos_arr = pos_arr[keep]
        defect_info = {
            "has_nv": True,
            "n_site_index": 0,
            "vacancy_removed_angstrom": vac_pos.tolist(),
            "nv_bond_direction": [1, 1, 1],
            "expected_nn_distance_angstrom": float(a0_angstrom * np.sqrt(3.0) / 4.0),
        }

    # Validate minimum interatomic distance (no overlapping atoms)
    n_atoms = len(symbols)
    min_dist = float("inf")
    diag_box = np.diag(cell)
    for i in range(n_atoms):
        delta = pos_arr[i + 1 :] - pos_arr[i]
        if len(delta) == 0:
            continue
        delta -= diag_box * np.round(delta / diag_box)
        d = np.linalg.norm(delta, axis=1)
        min_dist = min(min_dist, float(np.min(d)))

    return {
        "symbols": symbols,
        "positions_angstrom": pos_arr,
        "cell_angstrom": cell,
        "repeats": [nx, ny, nz],
        "a0_angstrom": float(a0_angstrom),
        "n_atoms": int(n_atoms),
        "n_carbon": int(symbols.count("C")),
        "n_nitrogen": int(symbols.count("N")),
        "min_interatomic_dist_angstrom": min_dist,
        "defect": defect_info,
    }


def export_extxyz(struct: dict[str, Any], path: str | Path) -> Path:
    """Write an ASE-compatible Extended XYZ file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cell_flat = " ".join(f"{v:.8f}" for v in struct["cell_angstrom"].ravel())
    lines = [
        str(struct["n_atoms"]),
        f'Lattice="{cell_flat}" Properties=species:S:1:pos:R:3 pbc="T T T"',
    ]
    for sym, pos in zip(struct["symbols"], struct["positions_angstrom"]):
        lines.append(f"{sym:2s} {pos[0]:14.8f} {pos[1]:14.8f} {pos[2]:14.8f}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def generate_qe_input(
    struct: dict[str, Any],
    path: str | Path,
    ecutwfc_ry: float = 60.0,
    ecutrho_ry: float = 480.0,
    k_mesh: tuple[int, int, int] = (2, 2, 2),
    charge_nv_minus: bool = True,
    pseudo_c: str = "C.pbe-n-kjpaw_psl.1.0.0.UPF",
    pseudo_n: str = "N.pbe-n-kjpaw_psl.1.0.0.UPF",
) -> Path:
    """Generate a documented Quantum ESPRESSO `pw.x` input file (NOT an executed DFT run)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tot_charge = -1.0 if (charge_nv_minus and struct["defect"]["has_nv"]) else 0.0
    tot_mag = 2.0 if (charge_nv_minus and struct["defect"]["has_nv"]) else 0.0
    lines = [
        "! GENERATED INPUT TEMPLATE ONLY — NOT AN EXECUTED DFT CALCULATION",
        "! Pseudopotential provenance: PSlibrary 1.0.0 / SSSP Efficiency (user must supply .UPF files in pseudo_dir)",
        "&CONTROL",
        "  calculation = 'scf',",
        "  prefix = 'diamond_nv',",
        "  outdir = './tmp',",
        "  pseudo_dir = './pseudos',",
        "  tprnfor = .true.,",
        "  tstress = .true.,",
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {struct['n_atoms']},",
        f"  ntyp = {2 if struct['n_nitrogen'] > 0 else 1},",
        f"  ecutwfc = {ecutwfc_ry:.1f},",
        f"  ecutrho = {ecutrho_ry:.1f},",
        f"  tot_charge = {tot_charge:.1f},",
    ]
    if tot_mag > 0.0:
        lines.append("  nspin = 2,")
        lines.append(f"  tot_magnetization = {tot_mag:.1f},")
    lines += [
        "  occupations = 'fixed',",
        "/",
        "&ELECTRONS",
        "  conv_thr = 1.0d-8,",
        "  mixing_beta = 0.7,",
        "/",
        "ATOMIC_SPECIES",
        f"  C  12.011  {pseudo_c}",
    ]
    if struct["n_nitrogen"] > 0:
        lines.append(f"  N  14.007  {pseudo_n}")
    lines.append("CELL_PARAMETERS angstrom")
    for row in struct["cell_angstrom"]:
        lines.append(f"  {row[0]:14.8f} {row[1]:14.8f} {row[2]:14.8f}")
    lines.append("ATOMIC_POSITIONS angstrom")
    for sym, pos in zip(struct["symbols"], struct["positions_angstrom"]):
        lines.append(f"  {sym:2s} {pos[0]:14.8f} {pos[1]:14.8f} {pos[2]:14.8f}")
    lines.append("K_POINTS automatic")
    lines.append(f"  {k_mesh[0]} {k_mesh[1]} {k_mesh[2]} 0 0 0")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def generate_phonopy_config(path: str | Path, dim: tuple[int, int, int] = (2, 2, 2)) -> Path:
    """Generate a documented Phonopy mesh/band configuration file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join([
        "# GENERATED PHONOPY CONFIG ONLY — NOT AN EXECUTED PHONON CALCULATION",
        f"DIM = {dim[0]} {dim[1]} {dim[2]}",
        "MESH = 12 12 12",
        "BAND = 0.0 0.0 0.0  0.5 0.0 0.5  0.5 0.25 0.75  0.375 0.375 0.75  0.0 0.0 0.0  0.5 0.5 0.5",
        "BAND_LABELS = Gamma X W K Gamma L",
        "FORCE_CONSTANTS = WRITE",
        "MESH_SYMMETRY = .TRUE.",
    ]) + "\n"
    p.write_text(text, encoding="utf-8")
    return p


def parse_phonopy_band_yaml(path: str | Path) -> dict[str, Any]:
    """Parse a Phonopy band.yaml output file and return frequencies in THz, Hz, meV, and cm^-1."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    freqs_thz = [
        float(band["frequency"])
        for pt in data.get("phonon", [])
        for band in pt.get("band", [])
    ]
    if not freqs_thz:
        raise ValueError(f"No phonon frequencies found in {path}")
    arr = np.asarray(freqs_thz, dtype=float)
    f_max = float(np.max(arr))
    return {
        "n_frequencies": int(len(arr)),
        "min_thz": float(np.min(arr)),
        "max_thz": f_max,
        "max_hz": thz_to_hz(f_max),
        "max_mev": thz_to_ev(f_max) * 1.0e3,
        "max_cm_inv": thz_to_cm_inv(f_max),
    }


def prepare_dft_bundle(reg: dict[str, Any], out_dir: str | Path = "artifacts/g06a/dft_inputs") -> dict[str, Any]:
    """Build pristine & NV- diamond supercells and export QE/Phonopy/extxyz readiness files."""
    out = Path(out_dir)
    a0 = float(reg["crystal"]["lattice_constant_angstrom"]["value"])
    tools = detect_external_tools()

    nv_struct = build_diamond_supercell(a0_angstrom=a0, repeats=(2, 2, 2), create_nv_defect=True)
    pristine_struct = build_diamond_supercell(a0_angstrom=a0, repeats=(2, 2, 2), create_nv_defect=False)

    extxyz_path = export_extxyz(nv_struct, out / "diamond_nv_63atom.extxyz")
    qe_path = generate_qe_input(nv_struct, out / "diamond_nv_scf.in")
    ph_path = generate_phonopy_config(out / "phonopy.conf", dim=(2, 2, 2))

    # Optional native ASE read check only if ase is installed
    ase_roundtrip = "NOT_RUN"
    if tools["ase_python"]:
        from ase.io import read as ase_read  # pragma: no cover
        atoms = ase_read(str(extxyz_path))
        ase_roundtrip = "PASS" if len(atoms) == nv_struct["n_atoms"] else "FAIL"

    return {
        "tools_detected": tools,
        "ase_roundtrip_status": ase_roundtrip,
        "dft_calculation_status": "NOT_RUN",
        "phonon_calculation_status": "NOT_RUN",
        "pristine_supercell": {
            "n_atoms": pristine_struct["n_atoms"],
            "min_interatomic_dist_angstrom": pristine_struct["min_interatomic_dist_angstrom"],
        },
        "nv_supercell": {
            "n_atoms": nv_struct["n_atoms"],
            "n_carbon": nv_struct["n_carbon"],
            "n_nitrogen": nv_struct["n_nitrogen"],
            "min_interatomic_dist_angstrom": nv_struct["min_interatomic_dist_angstrom"],
            "expected_nn_distance_angstrom": nv_struct["defect"]["expected_nn_distance_angstrom"],
        },
        "generated_files": [str(extxyz_path), str(qe_path), str(ph_path)],
        "provenance_note": (
            "Input templates generated locally only; no Quantum ESPRESSO DFT or Phonopy force-constant "
            "calculation was executed. Pseudopotentials must be supplied separately."
        ),
    }
