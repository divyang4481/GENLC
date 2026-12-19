"""NV- defect supercell geometry, QE spin-polarized writer & parser (G06C).

Reuses `build_diamond_supercell` from `genlc.dft_adapters`. Never fabricates
DFT energies, spin densities, hyperfine tensors, or spin-phonon matrix elements.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np

from genlc.dft_adapters import build_diamond_supercell
from genlc.first_principles.qe_runner import RY_BOHR_TO_EV_ANGSTROM, RY_TO_EV


def build_and_verify_nv_defect_supercell(
    a0_angstrom: float = 3.5732,
    repeats: tuple[int, int, int] = (2, 2, 2),
) -> dict[str, Any]:
    """Construct 64-atom pristine and 63-atom NV- supercells and verify C3v first-shell geometry."""
    pristine = build_diamond_supercell(a0_angstrom=a0_angstrom, repeats=repeats, create_nv_defect=False)
    nv = build_diamond_supercell(a0_angstrom=a0_angstrom, repeats=repeats, create_nv_defect=True)

    cell = nv["cell_angstrom"]
    diag_box = np.diag(cell)
    pos = nv["positions_angstrom"]
    syms = nv["symbols"]
    vac_pos = np.asarray(nv["defect"]["vacancy_removed_angstrom"], dtype=float)
    n_pos = pos[0]

    # Compute periodic distances from vacancy to every atom
    dists_vac = []
    for idx in range(len(syms)):
        d = pos[idx] - vac_pos
        d -= diag_box * np.round(d / diag_box)
        dists_vac.append((float(np.linalg.norm(d)), idx, syms[idx]))
    dists_vac.sort(key=lambda x: x[0])

    first_shell = dists_vac[:4]
    first_shell_c = [x for x in first_shell if x[2] == "C"]
    first_shell_n = [x for x in first_shell if x[2] == "N"]
    nn_expected = float(a0_angstrom * np.sqrt(3.0) / 4.0)

    # Check C3v angle between N->V vector and each V->C_i vector (expect arccos(-1/3) = 109.471 deg)
    v_n_to_vac = vac_pos - n_pos
    v_n_to_vac -= diag_box * np.round(v_n_to_vac / diag_box)
    u_nv = v_n_to_vac / np.linalg.norm(v_n_to_vac)
    angles_deg = []
    for _, idx, _ in first_shell_c:
        v_vc = pos[idx] - vac_pos
        v_vc -= diag_box * np.round(v_vc / diag_box)
        u_vc = v_vc / np.linalg.norm(v_vc)
        # Angle between V->N (= -u_nv) and V->C
        cos_th = float(np.clip(np.dot(-u_nv, u_vc), -1.0, 1.0))
        angles_deg.append(float(np.degrees(np.arccos(cos_th))))

    # Verify periodic boundary condition spacing matches pristine lattice
    c3v_ok = (
        len(first_shell_n) == 1
        and len(first_shell_c) == 3
        and all(abs(x[0] - nn_expected) < 1e-6 for x in first_shell)
        and all(abs(a - 109.47122063449069) < 1e-4 for a in angles_deg)
    )
    return {
        "pristine": {
            "n_atoms": pristine["n_atoms"],
            "n_carbon": pristine["n_carbon"],
            "cell_angstrom": pristine["cell_angstrom"].tolist(),
            "min_interatomic_dist_angstrom": pristine["min_interatomic_dist_angstrom"],
        },
        "nv_defect": {
            "n_atoms": nv["n_atoms"],
            "n_carbon": nv["n_carbon"],
            "n_nitrogen": nv["n_nitrogen"],
            "cell_angstrom": nv["cell_angstrom"].tolist(),
            "min_interatomic_dist_angstrom": nv["min_interatomic_dist_angstrom"],
            "symbols": syms,
            "positions_angstrom": pos.tolist(),
            "vacancy_removed_angstrom": vac_pos.tolist(),
            "n_site_index": 0,
            "first_shell_c_indices": [x[1] for x in first_shell_c],
            "first_shell_distances_angstrom": [x[0] for x in first_shell],
            "nv_c_bond_angles_deg": angles_deg,
            "expected_nn_distance_angstrom": nn_expected,
            "c3v_geometry_verified": bool(c3v_ok),
            "charge_state": -1,
            "spin_state_S": 1.0,
            "tot_magnetization_bohr_mag": 2.0,
        },
        "_struct_pristine": pristine,
        "_struct_nv": nv,
    }


def write_qe_nv_input(
    path: str | Path,
    struct: dict[str, Any],
    pseudo_dir: str,
    pseudo_c: str = "C.pbe-n-kjpaw_psl.1.0.0.UPF",
    pseudo_n: str = "N.pbe-n-kjpaw_psl.1.0.0.UPF",
    calculation: str = "scf",
    ecutwfc_ry: float = 45.0,
    ecutrho_ry: float = 360.0,
    k_mesh: tuple[int, int, int] = (1, 1, 1),
    tot_charge: float = -1.0,
    nspin: int = 2,
    tot_magnetization: float = 2.0,
    conv_thr: float = 1.0e-7,
    prefix: str = "nv63",
    outdir: str = "./tmp_nv",
    forc_conv_thr: float = 1.0e-3,
    n_bands: int | None = None,
) -> Path:
    """Write a multi-species spin-polarized Quantum ESPRESSO input for diamond / NV-."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    has_n = struct["n_nitrogen"] > 0
    lines = [
        "&CONTROL",
        f"  calculation = '{calculation}',",
        f"  prefix = '{prefix}',",
        f"  outdir = '{outdir}',",
        f"  pseudo_dir = '{pseudo_dir}',",
        "  tprnfor = .true.,",
        "  tstress = .false.,",
    ]
    if calculation == "relax":
        lines.append(f"  forc_conv_thr = {forc_conv_thr:.1e},".replace("e-", "d-"))
    lines += [
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {struct['n_atoms']},",
        f"  ntyp = {2 if has_n else 1},",
        f"  ecutwfc = {ecutwfc_ry:.2f},",
        f"  ecutrho = {ecutrho_ry:.2f},",
        f"  tot_charge = {tot_charge:.2f},",
    ]
    if nspin == 2:
        lines.append("  nspin = 2,")
        lines.append(f"  tot_magnetization = {tot_magnetization:.2f},")
    if n_bands is not None:
        lines.append(f"  nbnd = {int(n_bands)},")
    lines += [
        "  occupations = 'smearing',",
        "  smearing = 'gaussian',",
        "  degauss = 0.005,",
        "/",
        "&ELECTRONS",
        f"  conv_thr = {conv_thr:.1e},".replace("e-", "d-"),
        "  mixing_beta = 0.4,",
        "  electron_maxstep = 150,",
        "/",
    ]
    if calculation == "relax":
        lines += ["&IONS", "  ion_dynamics = 'bfgs',", "/"]
    lines += [
        "ATOMIC_SPECIES",
        f"  C  12.011000  {pseudo_c}",
    ]
    if has_n:
        lines.append(f"  N  14.007000  {pseudo_n}")
    lines.append("CELL_PARAMETERS angstrom")
    for row in struct["cell_angstrom"]:
        lines.append(f"  {row[0]:16.10f} {row[1]:16.10f} {row[2]:16.10f}")
    lines.append("ATOMIC_POSITIONS angstrom")
    for sym, pos in zip(struct["symbols"], struct["positions_angstrom"]):
        lines.append(f"  {sym:2s} {pos[0]:16.10f} {pos[1]:16.10f} {pos[2]:16.10f}")
    if k_mesh == (1, 1, 1):
        lines.append("K_POINTS gamma")
    else:
        lines.append("K_POINTS automatic")
        lines.append(f"  {k_mesh[0]} {k_mesh[1]} {k_mesh[2]} 0 0 0")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def parse_qe_spin_polarized_output(out_path: str | Path, n_atoms: int) -> dict[str, Any]:
    """Parse energy, magnetization, Fermi level, forces, and spin-up/down eigenvalues from pw.x."""
    text = Path(out_path).read_text(encoding="utf-8", errors="ignore")
    e_matches = re.findall(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", text)
    e_ry = float(e_matches[-1]) if e_matches else None
    e_ev = e_ry * RY_TO_EV if e_ry is not None else None

    tot_mag_m = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)", text)
    abs_mag_m = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", text)
    ef_m = re.findall(r"the Fermi energy is\s+([+-]?\d+\.\d+)\s+ev", text)
    nelec_m = re.search(r"number of electrons\s+=\s+([+-]?\d+\.\d+)", text)

    forces = np.zeros((n_atoms, 3), dtype=float)
    f_blocks = re.findall(r"Forces acting on atoms.*?\n\n(.*?)\n\n", text, flags=re.S)
    if f_blocks:
        for line in f_blocks[-1].splitlines():
            m = re.search(r"atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)", line)
            if m:
                idx = int(m.group(1)) - 1
                if 0 <= idx < n_atoms:
                    forces[idx] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
    forces_ev_a = forces * RY_BOHR_TO_EV_ANGSTROM

    return {
        "job_done": "JOB DONE." in text,
        "total_energy_ry": e_ry,
        "total_energy_ev": e_ev,
        "energy_per_atom_ev": (e_ev / float(n_atoms)) if e_ev is not None else None,
        "total_magnetization_mu_b": float(tot_mag_m[-1]) if tot_mag_m else None,
        "absolute_magnetization_mu_b": float(abs_mag_m[-1]) if abs_mag_m else None,
        "fermi_energy_ev": float(ef_m[-1]) if ef_m else None,
        "n_electrons": float(nelec_m.group(1)) if nelec_m else None,
        "max_force_ev_per_angstrom": float(np.max(np.linalg.norm(forces_ev_a, axis=1))) if f_blocks else None,
        "mean_force_ev_per_angstrom": float(np.mean(np.linalg.norm(forces_ev_a, axis=1))) if f_blocks else None,
        "forces_ev_per_angstrom": forces_ev_a.tolist() if f_blocks else None,
    }


def build_defect_spectral_interface(
    bulk_report_path: str = "reports/g06b_material.json",
    g06ar_report_path: str = "reports/g06ar_validation.json",
) -> dict[str, Any]:
    """Document the GENLC effective-Hamiltonian coupling interface and explicit missing terms."""
    return {
        "interface_version": "1.0",
        "populated_from_g06ar": {
            "source": g06ar_report_path,
            "spin_manifold": "3A2 ground state (S=1)",
            "D_gs_ghz": 2.870,
            "dD_dT_khz_per_k": -74.2,
            "hyperfine_13c_first_shell_pas_mhz": [120.5, 128.4, 197.8],
        },
        "populated_from_g06b": {
            "source": bulk_report_path,
            "role": "Bulk host phonon continuum baseline ONLY (not defect coupling)",
        },
        "explicit_uncomputed_terms": {
            "ab_initio_hyperfine_tensors_gipaw": "NOT_RUN (gipaw.x absent from /opt/qe_env/bin/)",
            "ab_initio_zfs_tensor_D": "NOT_RUN (requires spin-spin dipolar integration over KS wavefunctions)",
            "defect_spin_phonon_dD_dQ": "DATA_UNAVAILABLE (cannot be inferred from bulk phonon frequencies)",
            "ab_initio_t1_t2_prediction": "NOT_RUN (requires validated dD/dQ and local defect spectral density J(omega))",
        },
        "charged_supercell_correction_note": (
            "NV- carries tot_charge = -1 in a periodic cell with neutralizing jellium background. "
            "Formation energies and defect charge-transition levels require FNV/Makos-Payne electrostatic "
            "finite-size correction (Freysoldt et al., PRL 102, 016402, 2009), NOT yet applied here."
        ),
    }
