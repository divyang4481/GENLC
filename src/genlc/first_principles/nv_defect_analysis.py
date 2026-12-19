"""Reusable spin-polarized QE parsers, relaxation metrics, PDOS/Löwdin, and partial-Hessian helpers (G06C-R).

Never fabricates DFT energies, forces, eigenvalues, spin densities, hyperfine tensors,
or spin-phonon couplings.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np

from genlc.first_principles.qe_runner import RY_BOHR_TO_EV_ANGSTROM, RY_TO_EV

EV_A2_AMU_TO_THZ = 15.633302
THZ_TO_CM1 = 33.35641
MASS_AMU = {"C": 12.011, "N": 14.007}


def write_qe_nv_extended_input(
    path: str | Path,
    cell_angstrom: np.ndarray,
    symbols: list[str],
    positions_angstrom: np.ndarray,
    pseudo_dir: str,
    pseudo_c: str = "C.pbe-n-kjpaw_psl.1.0.0.UPF",
    pseudo_n: str = "N.pbe-n-kjpaw_psl.1.0.0.UPF",
    calculation: str = "scf",
    ecutwfc_ry: float = 45.0,
    ecutrho_ry: float = 360.0,
    k_mesh: tuple[int, int, int] = (1, 1, 1),
    tot_charge: float = -1.0,
    nspin: int = 2,
    tot_magnetization: float | None = 2.0,
    starting_magnetization: dict[str, float] | None = None,
    conv_thr: float = 1.0e-7,
    forc_conv_thr: float = 1.0e-3,
    etot_conv_thr: float = 1.0e-4,
    nstep: int = 30,
    prefix: str = "nv63",
    outdir: str = "./tmp_nv63",
    n_bands: int | None = 140,
    verbosity: str = "high",
    mixing_beta: float = 0.4,
    degauss_ry: float = 0.005,
    occupations: str = "smearing",
    electron_maxstep: int = 150,
    tstress: bool = False,
) -> Path:
    """Write a spin-polarized Quantum ESPRESSO input with full control over init/relaxation."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Determine species list preserving order of first appearance (or C, N, N_mag etc. for custom init)
    unique_syms: list[str] = []
    for s in symbols:
        if s not in unique_syms:
            unique_syms.append(s)

    lines = [
        "&CONTROL",
        f"  calculation = '{calculation}',",
        f"  prefix = '{prefix}',",
        f"  outdir = '{outdir}',",
        f"  pseudo_dir = '{pseudo_dir}',",
        "  tprnfor = .true.,",
        f"  tstress = {'.true.' if tstress else '.false.'},",
        f"  verbosity = '{verbosity}',",
    ]
    if calculation == "relax":
        lines.append(f"  forc_conv_thr = {forc_conv_thr:.1e},".replace("e-", "d-"))
        lines.append(f"  etot_conv_thr = {etot_conv_thr:.1e},".replace("e-", "d-"))
        lines.append(f"  nstep = {int(nstep)},")
    lines += [
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {len(symbols)},",
        f"  ntyp = {len(unique_syms)},",
        f"  ecutwfc = {ecutwfc_ry:.2f},",
        f"  ecutrho = {ecutrho_ry:.2f},",
        f"  tot_charge = {tot_charge:.2f},",
    ]
    if nspin == 2:
        lines.append("  nspin = 2,")
        if tot_magnetization is not None:
            lines.append(f"  tot_magnetization = {tot_magnetization:.2f},")
        elif starting_magnetization:
            for idx, sym in enumerate(unique_syms, start=1):
                if sym in starting_magnetization:
                    lines.append(f"  starting_magnetization({idx}) = {starting_magnetization[sym]:.3f},")
    if n_bands is not None:
        lines.append(f"  nbnd = {int(n_bands)},")
    lines.append(f"  occupations = '{occupations}',")
    if occupations == "smearing":
        lines.append("  smearing = 'gaussian',")
        lines.append(f"  degauss = {degauss_ry:.4f},")
    lines += [
        "/",
        "&ELECTRONS",
        f"  conv_thr = {conv_thr:.1e},".replace("e-", "d-"),
        f"  mixing_beta = {mixing_beta:.2f},",
        f"  electron_maxstep = {int(electron_maxstep)},",
        "/",
    ]
    if calculation == "relax":
        lines += ["&IONS", "  ion_dynamics = 'bfgs',", "/"]
    lines.append("ATOMIC_SPECIES")
    for sym in unique_syms:
        if sym.startswith("N"):
            lines.append(f"  {sym:3s} 14.007000  {pseudo_n}")
        else:
            lines.append(f"  {sym:3s} 12.011000  {pseudo_c}")
    lines.append("CELL_PARAMETERS angstrom")
    for row in cell_angstrom:
        lines.append(f"  {row[0]:16.10f} {row[1]:16.10f} {row[2]:16.10f}")
    lines.append("ATOMIC_POSITIONS angstrom")
    for sym, pos in zip(symbols, positions_angstrom):
        lines.append(f"  {sym:3s} {pos[0]:16.10f} {pos[1]:16.10f} {pos[2]:16.10f}")
    if k_mesh == (1, 1, 1):
        lines.append("K_POINTS gamma")
    else:
        lines.append("K_POINTS automatic")
        lines.append(f"  {k_mesh[0]} {k_mesh[1]} {k_mesh[2]} 0 0 0")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _extract_spin_eigenvalues_and_occs(text: str) -> dict[str, Any]:
    """Extract final spin-up / spin-down (or unpolarized) KS eigenvalues and occupations at Gamma."""
    # Find last occurrence of "------ SPIN UP ------------" and "------ SPIN DOWN ----------"
    def _parse_block(block: str) -> tuple[list[float], list[float]]:
        eig_m = re.search(r"bands \(ev\):\s*\n(.*?)\n\s*occupation numbers", block, flags=re.S)
        occ_m = re.search(r"occupation numbers\s*\n(.*?)(?=\n\s*\n|\n\s*------|\n\s*the |\Z)", block, flags=re.S)
        eigs = [float(x) for x in re.findall(r"[+-]?\d+\.\d+", eig_m.group(1))] if eig_m else []
        occs = [float(x) for x in re.findall(r"[+-]?\d+\.\d+", occ_m.group(1))] if occ_m else []
        return eigs, occs

    up_splits = list(re.finditer(r"------ SPIN UP ------------", text))
    dn_splits = list(re.finditer(r"------ SPIN DOWN ----------", text))
    if up_splits and dn_splits:
        up_text = text[up_splits[-1].end() : dn_splits[-1].start()]
        dn_text = text[dn_splits[-1].end() : dn_splits[-1].end() + 25000]
        up_eigs, up_occs = _parse_block(up_text)
        dn_eigs, dn_occs = _parse_block(dn_text)
        return {
            "spin_polarized": True,
            "up_eigenvalues_ev": up_eigs,
            "up_occupations": up_occs,
            "down_eigenvalues_ev": dn_eigs,
            "down_occupations": dn_occs,
        }
    # Non-spin-polarized fallback
    k_blocks = list(re.finditer(r"k\s*=\s*0\.0000\s+0\.0000\s+0\.0000.*?bands \(ev\):\s*\n(.*?)(?=\n\s*the Fermi|\n\s*highest|\n\s*Writing|\n\s*JOB|\Z)", text, flags=re.S))
    if k_blocks:
        blk = k_blocks[-1].group(0)
        eigs, occs = _parse_block(blk)
        return {"spin_polarized": False, "eigenvalues_ev": eigs, "occupations": occs}
    return {"spin_polarized": False, "eigenvalues_ev": [], "occupations": []}


def parse_qe_nv_extended_output(out_path: str | Path, n_atoms: int) -> dict[str, Any]:
    """Parse energy, magnetization, spin-up/down Fermi energies, forces, iterations, relaxed coords & eigenvalues."""
    text = Path(out_path).read_text(encoding="utf-8", errors="ignore")
    e_matches = re.findall(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", text)
    e_ry = float(e_matches[-1]) if e_matches else None
    e_ev = e_ry * RY_TO_EV if e_ry is not None else None
    e_first_ev = float(e_matches[0]) * RY_TO_EV if e_matches else None

    tot_mag_m = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)", text)
    abs_mag_m = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", text)
    nelec_m = re.search(r"number of electrons\s+=\s+([+-]?\d+\.\d+)", text)
    iters_m = re.findall(r"convergence has been achieved in\s+(\d+)\s+iterations", text)
    wall_m = re.findall(r"PWSCF\s*:\s*(.+?)\s+WALL", text)

    ef_spin_m = re.findall(r"the spin up/dw Fermi energies are\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+ev", text, flags=re.I)
    ef_single_m = re.findall(r"the Fermi energy is\s+([+-]?\d+\.\d+)\s+ev", text, flags=re.I)
    hl_m = re.findall(r"highest occupied, lowest unoccupied level \(ev\):\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)", text, flags=re.I)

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

    # Parse final relaxed coordinates if present
    relaxed_syms: list[str] = []
    relaxed_pos: list[list[float]] = []
    coord_blocks = re.findall(r"ATOMIC_POSITIONS \(angstrom\)\s*\n(.*?)(?=\n\s*\n|\n\s*End final|\Z)", text, flags=re.S)
    if coord_blocks:
        for line in coord_blocks[-1].splitlines():
            parts = line.split()
            if len(parts) >= 4:
                try:
                    xyz = [float(parts[1]), float(parts[2]), float(parts[3])]
                    relaxed_syms.append(parts[0])
                    relaxed_pos.append(xyz)
                except ValueError:
                    break

    bfgs_converged = "bfgs converged in" in text.lower()
    bfgs_steps_m = re.findall(r"bfgs converged in\s+(\d+)\s+scf cycles and\s+(\d+)\s+bfgs steps", text, flags=re.I)

    eig_info = _extract_spin_eigenvalues_and_occs(text)

    res: dict[str, Any] = {
        "job_done": "JOB DONE." in text,
        "scf_converged": bool(iters_m),
        "scf_iterations_last": int(iters_m[-1]) if iters_m else None,
        "n_scf_steps_completed": len(e_matches),
        "bfgs_converged": bfgs_converged,
        "bfgs_steps": int(bfgs_steps_m[-1][1]) if bfgs_steps_m else None,
        "initial_energy_ev": e_first_ev,
        "total_energy_ry": e_ry,
        "total_energy_ev": e_ev,
        "energy_per_atom_ev": (e_ev / float(n_atoms)) if e_ev is not None else None,
        "relaxation_energy_ev": float(e_ev - e_first_ev) if (e_ev is not None and e_first_ev is not None and len(e_matches) > 1) else 0.0,
        "total_magnetization_mu_b": float(tot_mag_m[-1]) if tot_mag_m else None,
        "absolute_magnetization_mu_b": float(abs_mag_m[-1]) if abs_mag_m else None,
        "n_electrons": float(nelec_m.group(1)) if nelec_m else None,
        "fermi_up_ev": float(ef_spin_m[-1][0]) if ef_spin_m else (float(ef_single_m[-1]) if ef_single_m else None),
        "fermi_down_ev": float(ef_spin_m[-1][1]) if ef_spin_m else (float(ef_single_m[-1]) if ef_single_m else None),
        "homo_ev": float(hl_m[-1][0]) if hl_m else None,
        "lumo_ev": float(hl_m[-1][1]) if hl_m else None,
        "max_force_ev_per_angstrom": float(np.max(np.linalg.norm(forces_ev_a, axis=1))) if f_blocks else None,
        "mean_force_ev_per_angstrom": float(np.mean(np.linalg.norm(forces_ev_a, axis=1))) if f_blocks else None,
        "forces_ev_per_angstrom": forces_ev_a.tolist() if f_blocks else None,
        "relaxed_symbols": relaxed_syms if len(relaxed_pos) == n_atoms else None,
        "relaxed_positions_angstrom": relaxed_pos if len(relaxed_pos) == n_atoms else None,
        "wall_time_str": wall_m[-1].strip() if wall_m else None,
        "eigenvalue_info": eig_info,
    }
    return res


def analyze_nv_defect_levels(eig_info: dict[str, Any], fermi_up_ev: float | None, fermi_down_ev: float | None) -> dict[str, Any]:
    """Identify HOMO/LUMO and in-gap localized defect levels (a1, e) in spin-up and spin-down channels."""
    if not eig_info.get("spin_polarized") or not eig_info.get("up_eigenvalues_ev"):
        return {"available": False, "reason": "No spin-polarized eigenvalues parsed"}
    up_e = np.asarray(eig_info["up_eigenvalues_ev"], dtype=float)
    up_o = np.asarray(eig_info["up_occupations"], dtype=float)
    dn_e = np.asarray(eig_info["down_eigenvalues_ev"], dtype=float)
    dn_o = np.asarray(eig_info["down_occupations"], dtype=float)

    # For 254 electrons, tot_mag=2 -> 128 spin-up occupied (indices 0..127), 126 spin-down occupied (0..125)
    # Use occupation >= 0.5 as primary criterion
    up_occ_idx = np.where(up_o >= 0.5)[0]
    dn_occ_idx = np.where(dn_o >= 0.5)[0]
    if len(up_occ_idx) == 0 or len(dn_occ_idx) == 0:
        return {"available": False, "reason": "Missing occupations"}

    n_up = int(up_occ_idx[-1]) + 1
    n_dn = int(dn_occ_idx[-1]) + 1

    # Host VBM approximation: below the defect a1/e states (indices n_dn-2..n_dn-1 in down, n_up-3..n_up-1 in up)
    # In a 63-atom NV- cell: bulk bands end at state 125 (index 124), a1 is 126 (125), e_x/e_y are 127,128 (126,127).
    def _slice_levels(arr: np.ndarray, occ: np.ndarray, n_occ: int) -> list[dict[str, Any]]:
        lo = max(0, n_occ - 6)
        hi = min(len(arr), n_occ + 5)
        return [{"band_index_1based": int(i + 1), "energy_ev": float(arr[i]), "occ": float(occ[i])} for i in range(lo, hi)]

    # Approximate VBM (state 125 for 63-atom NV-) and CBM (state 129 for 63-atom NV-)
    vbm_up = float(up_e[124]) if len(up_e) > 124 else None
    cbm_up = float(up_e[128]) if len(up_e) > 128 else None
    vbm_dn = float(dn_e[124]) if len(dn_e) > 124 else None
    cbm_dn = float(dn_e[128]) if len(dn_e) > 128 else None

    # e doublet energies (indices 126, 127 = bands 127, 128)
    e_up = [float(up_e[126]), float(up_e[127])] if len(up_e) > 127 else []
    e_dn = [float(dn_e[126]), float(dn_e[127])] if len(dn_e) > 127 else []
    a1_up = float(up_e[125]) if len(up_e) > 125 else None
    a1_dn = float(dn_e[125]) if len(dn_e) > 125 else None

    return {
        "available": True,
        "n_occ_up": n_up,
        "n_occ_down": n_dn,
        "charge_and_spin_consistent": bool(n_up - n_dn == 2 and n_up + n_dn == 254),
        "homo_up_ev": float(up_e[n_up - 1]),
        "lumo_up_ev": float(up_e[n_up]) if n_up < len(up_e) else None,
        "homo_down_ev": float(dn_e[n_dn - 1]),
        "lumo_down_ev": float(dn_e[n_dn]) if n_dn < len(dn_e) else None,
        "spin_up_gap_ev": float(up_e[n_up] - up_e[n_up - 1]) if n_up < len(up_e) else None,
        "spin_down_gap_ev": float(dn_e[n_dn] - dn_e[n_dn - 1]) if n_dn < len(dn_e) else None,
        "host_vbm_up_ev": vbm_up,
        "host_cbm_up_ev": cbm_up,
        "host_vbm_down_ev": vbm_dn,
        "host_cbm_down_ev": cbm_dn,
        "a1_up_ev": a1_up,
        "a1_down_ev": a1_dn,
        "e_doublet_up_ev": e_up,
        "e_doublet_down_ev": e_dn,
        "e_doublet_splitting_up_mev": float(abs(e_up[1] - e_up[0]) * 1000.0) if len(e_up) == 2 else None,
        "e_doublet_splitting_down_mev": float(abs(e_dn[1] - e_dn[0]) * 1000.0) if len(e_dn) == 2 else None,
        "a1_to_e_up_ev": float(np.mean(e_up) - a1_up) if (a1_up is not None and len(e_up) == 2) else None,
        "a1_to_e_down_ev": float(np.mean(e_dn) - a1_dn) if (a1_dn is not None and len(e_dn) == 2) else None,
        "e_spin_exchange_splitting_ev": float(np.mean(e_dn) - np.mean(e_up)) if (len(e_up) == 2 and len(e_dn) == 2) else None,
        "near_gap_up_levels": _slice_levels(up_e, up_o, n_up),
        "near_gap_down_levels": _slice_levels(dn_e, dn_o, n_dn),
        "caveat": (
            "Kohn-Sham PBE eigenvalues at Gamma are NOT quasiparticle levels or measured optical transitions "
            "(e.g. ZPL = 1.945 eV requires constrained-DFT/HSE06/TDDFT/GW+BSE)."
        ),
    }


def analyze_nv_relaxation_geometry(
    unrelaxed_pos: np.ndarray,
    relaxed_pos: np.ndarray,
    cell: np.ndarray,
    symbols: list[str],
    vac_pos: np.ndarray,
    n_idx: int,
    first_shell_c_indices: list[int],
    a0_angstrom: float,
) -> dict[str, Any]:
    """Quantify outward breathing, N-C / C-C distances, V-N / V-C bond angles, C3v symmetry, and local strain."""
    diag_box = np.diag(cell)
    nn_ideal = float(a0_angstrom * np.sqrt(3.0) / 4.0)

    def _pbc(v: np.ndarray) -> np.ndarray:
        return v - diag_box * np.round(v / diag_box)

    def _dist(p1: np.ndarray, p2: np.ndarray) -> float:
        return float(np.linalg.norm(_pbc(p2 - p1)))

    disp = np.array([_pbc(relaxed_pos[i] - unrelaxed_pos[i]) for i in range(len(symbols))], dtype=float)
    disp_norm = np.linalg.norm(disp, axis=1)

    # Distances from ideal vacancy center before & after relaxation
    vn_unrel = _dist(vac_pos, unrelaxed_pos[n_idx])
    vn_rel = _dist(vac_pos, relaxed_pos[n_idx])
    vc_unrel = [_dist(vac_pos, unrelaxed_pos[i]) for i in first_shell_c_indices]
    vc_rel = [_dist(vac_pos, relaxed_pos[i]) for i in first_shell_c_indices]

    # Pairwise distances among the 4 first-shell atoms (N-C and C-C)
    nc_unrel = [_dist(unrelaxed_pos[n_idx], unrelaxed_pos[i]) for i in first_shell_c_indices]
    nc_rel = [_dist(relaxed_pos[n_idx], relaxed_pos[i]) for i in first_shell_c_indices]
    cc_unrel = []
    cc_rel = []
    for a in range(3):
        for b in range(a + 1, 3):
            ia, ib = first_shell_c_indices[a], first_shell_c_indices[b]
            cc_unrel.append(_dist(unrelaxed_pos[ia], unrelaxed_pos[ib]))
            cc_rel.append(_dist(relaxed_pos[ia], relaxed_pos[ib]))

    # N-C back-bond lengths (each first-shell atom to its 3 remaining C neighbors)
    n_back_rel = []
    n_back_unrel = []
    for j in range(len(symbols)):
        if j == n_idx or j in first_shell_c_indices:
            continue
        du = _dist(unrelaxed_pos[n_idx], unrelaxed_pos[j])
        if du < 1.85:
            n_back_unrel.append(du)
            n_back_rel.append(_dist(relaxed_pos[n_idx], relaxed_pos[j]))

    # Angles N-V-C relative to ideal vacancy site
    u_nv = _pbc(relaxed_pos[n_idx] - vac_pos)
    u_nv /= np.linalg.norm(u_nv)
    nvc_angles_rel = []
    for ic in first_shell_c_indices:
        u_cv = _pbc(relaxed_pos[ic] - vac_pos)
        u_cv /= np.linalg.norm(u_cv)
        nvc_angles_rel.append(float(np.degrees(np.arccos(np.clip(np.dot(u_nv, u_cv), -1.0, 1.0)))))

    # Shell-1 C-V-C angles
    cvc_angles_rel = []
    for a in range(3):
        for b in range(a + 1, 3):
            u1 = _pbc(relaxed_pos[first_shell_c_indices[a]] - vac_pos)
            u2 = _pbc(relaxed_pos[first_shell_c_indices[b]] - vac_pos)
            u1 /= np.linalg.norm(u1)
            u2 /= np.linalg.norm(u2)
            cvc_angles_rel.append(float(np.degrees(np.arccos(np.clip(np.dot(u1, u2), -1.0, 1.0)))))

    # C3v symmetry spread check
    nc_spread = float(max(nc_rel) - min(nc_rel))
    cc_spread = float(max(cc_rel) - min(cc_rel))
    vc_spread = float(max(vc_rel) - min(vc_rel))
    c3v_preserved = bool(nc_spread < 0.02 and cc_spread < 0.02 and vc_spread < 0.02)

    return {
        "ideal_nn_distance_angstrom": nn_ideal,
        "displacement_n_angstrom": float(disp_norm[n_idx]),
        "displacements_first_shell_c_angstrom": [float(disp_norm[i]) for i in first_shell_c_indices],
        "max_atomic_displacement_angstrom": float(np.max(disp_norm)),
        "mean_atomic_displacement_angstrom": float(np.mean(disp_norm)),
        "v_n_dist_unrelaxed_a": vn_unrel,
        "v_n_dist_relaxed_a": vn_rel,
        "v_n_shift_pct": float((vn_rel - vn_unrel) / vn_unrel * 100.0),
        "v_c_dists_unrelaxed_a": vc_unrel,
        "v_c_dists_relaxed_a": vc_rel,
        "v_c_mean_shift_pct": float((np.mean(vc_rel) - np.mean(vc_unrel)) / np.mean(vc_unrel) * 100.0),
        "n_c_dists_unrelaxed_a": nc_unrel,
        "n_c_dists_relaxed_a": nc_rel,
        "n_c_mean_relaxed_a": float(np.mean(nc_rel)),
        "c_c_dists_unrelaxed_a": cc_unrel,
        "c_c_dists_relaxed_a": cc_rel,
        "c_c_mean_relaxed_a": float(np.mean(cc_rel)),
        "n_backbond_unrelaxed_a": n_back_unrel,
        "n_backbond_relaxed_a": n_back_rel,
        "n_backbond_mean_strain_pct": float((np.mean(n_back_rel) - nn_ideal) / nn_ideal * 100.0) if n_back_rel else 0.0,
        "n_v_c_angles_relaxed_deg": nvc_angles_rel,
        "c_v_c_angles_relaxed_deg": cvc_angles_rel,
        "c3v_symmetry_preserved": c3v_preserved,
        "c3v_nc_spread_a": nc_spread,
        "c3v_cc_spread_a": cc_spread,
        "c3v_vc_spread_a": vc_spread,
        "bulk_atoms_max_disp_a": float(np.max([disp_norm[i] for i in range(len(symbols)) if i != n_idx and i not in first_shell_c_indices])) if len(symbols) > 4 else 0.0,
    }


def parse_projwfc_lowdin(out_path: str | Path) -> dict[str, Any]:
    """Parse Löwdin atomic charges and local spin polarizations (magnetic moments) from projwfc.x stdout."""
    text = Path(out_path).read_text(encoding="utf-8", errors="ignore")
    if "JOB DONE." not in text:
        return {"status": "FAIL", "reason": "projwfc.x did not finish with JOB DONE."}
    pat = re.compile(
        r"Atom #\s+(\d+):\s+total charge\s*=\s*([+-]?\d+\.\d+).*?spin up\s*=\s*([+-]?\d+\.\d+).*?spin down\s*=\s*([+-]?\d+\.\d+).*?polarization\s*=\s*([+-]?\d+\.\d+)",
        re.S,
    )
    atoms = []
    for m in pat.finditer(text):
        atoms.append(
            {
                "atom_index_1based": int(m.group(1)),
                "total_charge": float(m.group(2)),
                "spin_up": float(m.group(3)),
                "spin_down": float(m.group(4)),
                "polarization_mu_b": float(m.group(5)),
            }
        )
    spilling_m = re.search(r"Spilling Parameter:\s+([+-]?\d+\.\d+)", text)
    return {
        "status": "PASS" if atoms else "FAIL",
        "spilling_parameter": float(spilling_m.group(1)) if spilling_m else None,
        "n_atoms_parsed": len(atoms),
        "atoms": atoms,
    }


def parse_gaussian_cube_spin_summary(cube_path: str | Path) -> dict[str, Any]:
    """Summarize integrated spin density, positive/negative lobes, and localization from QE pp.x cube."""
    p = Path(cube_path)
    if not p.exists():
        return {"status": "NOT_RUN", "reason": f"Missing {p}"}
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    n_atoms = int(lines[2].split()[0])
    nx, vx1, vx2, vx3 = lines[3].split()[:4]
    ny, vy1, vy2, vy3 = lines[4].split()[:4]
    nz, vz1, vz2, vz3 = lines[5].split()[:4]
    nx, ny, nz = abs(int(nx)), abs(int(ny)), abs(int(nz))
    cell_bohr = np.array(
        [
            [float(vx1), float(vx2), float(vx3)],
            [float(vy1), float(vy2), float(vy3)],
            [float(vz1), float(vz2), float(vz3)],
        ],
        dtype=float,
    )
    dv_bohr3 = abs(float(np.linalg.det(cell_bohr)))
    data_start = 6 + abs(n_atoms)
    vals = np.fromstring(" ".join(lines[data_start:]), sep=" ", dtype=float)
    expected = nx * ny * nz
    if vals.size != expected:
        return {"status": "FAIL", "reason": f"Cube size mismatch: {vals.size} vs {expected}"}
    tot_mag = float(np.sum(vals) * dv_bohr3)
    abs_mag = float(np.sum(np.abs(vals)) * dv_bohr3)
    pos_mag = float(np.sum(vals[vals > 0]) * dv_bohr3)
    neg_mag = float(np.sum(vals[vals < 0]) * dv_bohr3)
    # Inverse participation of spin density grid (fraction of volume carrying spin)
    s2 = vals ** 2
    grid_pr = float((np.sum(s2) ** 2) / max(np.sum(s2 ** 2), 1e-30))
    return {
        "status": "PASS",
        "grid_shape": [nx, ny, nz],
        "dv_bohr3": dv_bohr3,
        "integrated_total_spin_mu_b": tot_mag,
        "integrated_abs_spin_mu_b": abs_mag,
        "positive_spin_mu_b": pos_mag,
        "negative_spin_mu_b": neg_mag,
        "max_spin_density_e_bohr3": float(np.max(vals)),
        "min_spin_density_e_bohr3": float(np.min(vals)),
        "effective_spin_volume_fraction": float(grid_pr / expected),
    }


def compute_partial_hessian_modes(
    forces_base_ev_a: np.ndarray,
    forces_disp_ev_a: dict[tuple[int, int], np.ndarray],
    active_indices: list[int],
    symbols: list[str],
    disp_angstrom: float,
) -> dict[str, Any]:
    """Assemble symmetrized mass-weighted partial Hessian on `active_indices` from single-sided displacements.

    Phi_{a alpha, b beta} = -(F_{a alpha}(u_{b beta}=+d) - F_{a alpha}(0)) / d
    Explicitly marked as an embedded cluster / clamped-host partial Hessian (NOT full periodic phonons).
    """
    n_act = len(active_indices)
    dim = 3 * n_act
    phi = np.zeros((dim, dim), dtype=float)
    for col_a, atom_b in enumerate(active_indices):
        for beta in range(3):
            f_disp = forces_disp_ev_a[(atom_b, beta)]
            df = -(f_disp - forces_base_ev_a) / disp_angstrom  # (N_tot, 3)
            for row_a, atom_a in enumerate(active_indices):
                phi[3 * row_a : 3 * row_a + 3, 3 * col_a + beta] = df[atom_a]

    raw_asym = float(np.linalg.norm(phi - phi.T, ord="fro") / max(np.linalg.norm(phi, ord="fro"), 1e-30))
    phi_sym = 0.5 * (phi + phi.T)

    masses = np.array([MASS_AMU.get(symbols[i], 12.011) for i in active_indices], dtype=float)
    m_vec = np.repeat(masses, 3)
    inv_sqrt_m = 1.0 / np.sqrt(m_vec)
    dyn = (inv_sqrt_m[:, None] * phi_sym) * inv_sqrt_m[None, :]
    dyn = 0.5 * (dyn + dyn.T)
    eigs, evecs = np.linalg.eigh(dyn)
    freqs_thz = np.sign(eigs) * np.sqrt(np.abs(eigs)) * EV_A2_AMU_TO_THZ
    freqs_cm1 = freqs_thz * THZ_TO_CM1

    # Mode weights on N vs 3 C atoms + participation ratios within the 4-atom core
    w_atom = np.sum(np.abs(evecs.reshape(n_act, 3, dim)) ** 2, axis=1)  # (n_act, dim)
    pr = 1.0 / (float(n_act) * np.maximum(np.sum(w_atom ** 2, axis=0), 1e-30))
    # Identify nitrogen index inside active_indices (if present)
    n_local = [k for k, idx in enumerate(active_indices) if symbols[idx].startswith("N")]
    n_weights = w_atom[n_local[0]].tolist() if n_local else [0.0] * dim

    return {
        "n_active_atoms": n_act,
        "active_indices": list(active_indices),
        "active_symbols": [symbols[i] for i in active_indices],
        "displacement_angstrom": float(disp_angstrom),
        "raw_asymmetry_rel_fro": raw_asym,
        "force_constant_matrix_ev_a2": phi_sym.tolist(),
        "frequencies_thz": freqs_thz.tolist(),
        "frequencies_cm1": freqs_cm1.tolist(),
        "participation_ratios_core": pr.tolist(),
        "nitrogen_weight_per_mode": n_weights,
        "atom_weights_per_mode": w_atom.tolist(),
        "on_site_force_constant_traces_ev_a2": [float(np.trace(phi_sym[3 * k : 3 * k + 3, 3 * k : 3 * k + 3])) for k in range(n_act)],
    }
