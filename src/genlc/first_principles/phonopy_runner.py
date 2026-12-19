"""Phonopy finite-displacement runner (native Linux or Windows->WSL2) for bulk diamond (G06B)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from genlc.first_principles.qe_runner import parse_qe_output, run_pw_x, windows_to_wsl_path, write_qe_scf_input


def run_bulk_diamond_phonopy(
    a0_angstrom: float,
    pseudo_dir_wsl: str,
    pseudo_file: str,
    runtime: dict[str, Any],
    work_dir: str | Path,
    supercell_dim: tuple[int, int, int] = (2, 2, 2),
    displacement_angstrom: float = 0.01,
    ecutwfc_ry: float = 55.0,
    k_mesh_supercell: tuple[int, int, int] = (3, 3, 3),
    mesh: tuple[int, int, int] = (16, 16, 16),
    band_n_points: int = 41,
    mass_amu: float = 12.011,
    n_threads: int = 4,
) -> dict[str, Any]:
    """Generate symmetry-inequivalent displaced supercells with Phonopy, run pw.x forces, compute dispersion & DOS."""
    if not runtime.get("available"):
        return {"status": "NOT_RUN", "reason": "pw.x unavailable"}

    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    distro = runtime.get("wsl_distro")
    is_wsl = runtime.get("mode") == "wsl2"

    # Step 1: Use Phonopy (inside WSL2 if on Windows) to generate displaced supercells
    gen_script = work / "_gen_disp.py"
    gen_script.write_text(
        f"""import json
import numpy as np
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

cell = {a0_angstrom!r} * np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
unitcell = PhonopyAtoms(symbols=['C', 'C'], cell=cell, scaled_positions=[[0,0,0],[0.25,0.25,0.25]], masses=[{mass_amu!r}, {mass_amu!r}])
ph = Phonopy(unitcell, supercell_matrix={list(supercell_dim)!r})
ph.generate_displacements(distance={displacement_angstrom!r})
disps = []
for sc in ph.supercells_with_displacements:
    disps.append({{
        'cell': sc.cell.tolist(),
        'symbols': list(sc.symbols),
        'positions': sc.positions.tolist(),
    }})
with open('displacements.json', 'w') as f:
    json.dump({{'n_displacements': len(disps), 'supercells': disps}}, f)
print('N_DISP', len(disps))
""",
        encoding="utf-8",
    )
    if is_wsl:
        wsl_work = windows_to_wsl_path(work)
        p = subprocess.run(["wsl", "-d", distro, "--", "bash", "-c", f"cd '{wsl_work}' && python3 _gen_disp.py"], capture_output=True, text=True, timeout=60)
    else:
        p = subprocess.run(["python3", "_gen_disp.py"], cwd=str(work), capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        return {"status": "FAIL", "stage": "generate_displacements", "stderr": p.stderr}

    disp_data = json.loads((work / "displacements.json").read_text(encoding="utf-8"))
    forces_list = []
    # Step 2: Execute Quantum ESPRESSO pw.x SCF forces for each displaced supercell
    for idx, sc in enumerate(disp_data["supercells"]):
        in_f = work / f"disp_{idx:03d}.in"
        out_f = work / f"disp_{idx:03d}.out"
        write_qe_scf_input(
            path=in_f,
            cell_angstrom=np.asarray(sc["cell"], dtype=float),
            symbols=sc["symbols"],
            positions_angstrom=np.asarray(sc["positions"], dtype=float),
            pseudo_dir=pseudo_dir_wsl,
            pseudo_file=pseudo_file,
            ecutwfc_ry=ecutwfc_ry,
            ecutrho_ry=ecutwfc_ry * 8.0,
            k_mesh=k_mesh_supercell,
            conv_thr=1.0e-8,
            prefix=f"diamond_disp_{idx}",
            outdir="./tmp_ph",
            mass_amu=mass_amu,
            tprnfor=True,
            tstress=False,
        )
        run_res = run_pw_x(in_f, out_f, runtime, n_threads=n_threads, timeout_s=600)
        if run_res["status"] != "PASS":
            return {"status": "FAIL", "stage": f"pw_x_disp_{idx}", "detail": run_res}
        parsed = parse_qe_output(out_f, n_atoms=len(sc["symbols"]))
        forces_list.append(parsed["forces_ev_per_angstrom"])

    (work / "forces_sets.json").write_text(json.dumps({"forces": forces_list}, indent=2), encoding="utf-8")

    # Step 3: Compute force constants, phonon dispersion, DOS, Gamma modes, and dynamical matrix via Phonopy
    post_script = work / "_run_phonopy.py"
    post_script.write_text(
        f"""import json
import numpy as np
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

cell = {a0_angstrom!r} * np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
unitcell = PhonopyAtoms(symbols=['C', 'C'], cell=cell, scaled_positions=[[0,0,0],[0.25,0.25,0.25]], masses=[{mass_amu!r}, {mass_amu!r}])
ph = Phonopy(unitcell, supercell_matrix={list(supercell_dim)!r})
ph.generate_displacements(distance={displacement_angstrom!r})
forces = [np.asarray(f, dtype=float) for f in json.load(open('forces_sets.json'))['forces']]
ph.forces = forces
ph.produce_force_constants()
ph.symmetrize_force_constants(level=2)
fc = ph.force_constants  # shape (N_sc, N_sc, 3, 3)

# Band structure Gamma -> X -> W -> K -> Gamma -> L
segments = [
    [[0.0, 0.0, 0.0], [0.5, 0.0, 0.5]],
    [[0.5, 0.0, 0.5], [0.5, 0.25, 0.75]],
    [[0.5, 0.25, 0.75], [0.375, 0.375, 0.75]],
    [[0.375, 0.375, 0.75], [0.0, 0.0, 0.0]],
    [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
]
npts = {int(band_n_points)}
qpoints = [np.linspace(s[0], s[1], npts).tolist() for s in segments]
ph.run_band_structure(qpoints, labels=['Gamma', 'X', 'W', 'K', 'Gamma', 'L'])
bd = ph.get_band_structure_dict()

# Mesh DOS
ph.run_mesh({list(mesh)!r})
ph.run_total_dos()
tdos = ph.get_total_dos_dict()

# Gamma-point eigenvalues & eigenvectors
dm_gamma = ph.get_dynamical_matrix_at_q([0.0, 0.0, 0.0])
gamma_eigs, gamma_vecs = np.linalg.eigh(dm_gamma)
# Phonopy factor to THz: sqrt(|eig|)*15.633302 * sign(eig)
conv = 15.633302
gamma_freqs_thz = (np.sign(gamma_eigs) * np.sqrt(np.abs(gamma_eigs)) * conv).tolist()

# Acoustic sum rule check: sum_j Phi_{{ij}} == 0
asr_err = float(np.max(np.abs(np.sum(fc, axis=1))))

# Also sample dynamical matrix at X point [0.5, 0.0, 0.5]
dm_x = ph.get_dynamical_matrix_at_q([0.5, 0.0, 0.5])
x_eigs = np.linalg.eigvalsh(dm_x)
x_freqs_thz = (np.sign(x_eigs) * np.sqrt(np.abs(x_eigs)) * conv).tolist()

out = {{
    'supercell_n_atoms': int(fc.shape[0]),
    'force_constants_shape': list(fc.shape),
    'force_constants_ev_a2': fc.tolist(),
    'supercell_positions_angstrom': ph.supercell.positions.tolist(),
    'supercell_cell_angstrom': ph.supercell.cell.tolist(),
    'supercell_masses_amu': ph.supercell.masses.tolist(),
    'asr_max_residual_ev_a2': asr_err,
    'gamma_freqs_thz': gamma_freqs_thz,
    'x_freqs_thz': x_freqs_thz,
    'band_distances': [d.tolist() for d in bd['distances']],
    'band_frequencies_thz': [f.tolist() for f in bd['frequencies']],
    'band_labels': ['Gamma', 'X', 'W', 'K', 'Gamma', 'L'],
    'dos_frequency_thz': tdos['frequency_points'].tolist(),
    'dos_values': tdos['total_dos'].tolist(),
}}
with open('phonopy_results.json', 'w') as f:
    json.dump(out, f)
print('PHONOPY_OK', min(gamma_freqs_thz), max(gamma_freqs_thz))
""",
        encoding="utf-8",
    )
    if is_wsl:
        wsl_work = windows_to_wsl_path(work)
        p2 = subprocess.run(["wsl", "-d", distro, "--", "bash", "-c", f"cd '{wsl_work}' && python3 _run_phonopy.py"], capture_output=True, text=True, timeout=60)
    else:
        p2 = subprocess.run(["python3", "_run_phonopy.py"], cwd=str(work), capture_output=True, text=True, timeout=60)
    if p2.returncode != 0:
        return {"status": "FAIL", "stage": "phonopy_post", "stderr": p2.stderr}

    ph_res = json.loads((work / "phonopy_results.json").read_text(encoding="utf-8"))
    ph_res["status"] = "PASS"
    ph_res["n_displacements"] = disp_data["n_displacements"]
    ph_res["displacement_angstrom"] = float(displacement_angstrom)
    ph_res["ecutwfc_ry"] = float(ecutwfc_ry)
    ph_res["k_mesh_supercell"] = list(k_mesh_supercell)
    return ph_res
