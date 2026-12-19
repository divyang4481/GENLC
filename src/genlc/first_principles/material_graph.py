"""Physical material-to-graph representation derived from DFT force constants (G06B).

Constructs a physically grounded atomic site graph whose edge weights derive from
the Frobenius norm of the real 3x3 interatomic force-constant tensor ||Phi_{ij}||_F
(with atomic masses and bond geometry), and compares its spectrum directly against
the abstract unweighted graph Laplacian used in G01-G05C.

Explicitly demonstrates why graph adjacency is NOT interchangeable with the
physical mass-weighted dynamical matrix.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def build_physical_material_graph(
    fc_ev_a2: np.ndarray,
    positions_angstrom: np.ndarray,
    cell_angstrom: np.ndarray,
    masses_amu: np.ndarray,
    nn_cutoff_angstrom: float = 1.85,
) -> dict[str, Any]:
    """Build atomic force-constant graph, physical mass-weighted Hessian, and abstract Laplacian comparison."""
    fc = np.asarray(fc_ev_a2, dtype=float)
    pos = np.asarray(positions_angstrom, dtype=float)
    cell = np.asarray(cell_angstrom, dtype=float)
    masses = np.asarray(masses_amu, dtype=float)
    n_atoms = int(fc.shape[0])

    # Pairwise Frobenius coupling matrix K_{ij} = ||Phi_{ij}||_F (i != j)
    fc_norm_mat = np.zeros((n_atoms, n_atoms), dtype=float)
    adj_nn = np.zeros((n_atoms, n_atoms), dtype=float)
    inv_cell = np.linalg.inv(cell)
    nn_dists = []

    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            val = float(np.linalg.norm(fc[i, j], ord="fro"))
            fc_norm_mat[i, j] = fc_norm_mat[j, i] = val
            # Minimum-image periodic distance
            df = (pos[j] - pos[i]) @ inv_cell
            df -= np.round(df)
            dist = float(np.linalg.norm(df @ cell))
            if dist <= nn_cutoff_angstrom:
                adj_nn[i, j] = adj_nn[j, i] = 1.0
                nn_dists.append(dist)

    # Mass-weighted full 3N x 3N dynamical matrix at q=0 (supercell Gamma)
    d_mat = np.zeros((3 * n_atoms, 3 * n_atoms), dtype=float)
    for i in range(n_atoms):
        for j in range(n_atoms):
            d_mat[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = fc[i, j] / np.sqrt(masses[i] * masses[j])
    d_mat = 0.5 * (d_mat + d_mat.T)
    eigs_phys = np.linalg.eigvalsh(d_mat)
    # Convert to THz (eV / (A^2 * amu)) -> factor 15.633302
    freqs_phys_thz = np.sign(eigs_phys) * np.sqrt(np.abs(eigs_phys)) * 15.633302

    # Unweighted nearest-neighbor graph Laplacian L = D - A (abstract G01-G05C baseline)
    l_abs = np.diag(adj_nn.sum(axis=1)) - adj_nn
    eigs_abs = np.linalg.eigvalsh(l_abs)

    # Force-constant-weighted scalar Laplacian L_fc
    l_fc = np.diag(fc_norm_mat.sum(axis=1)) - fc_norm_mat
    eigs_fc = np.linalg.eigvalsh(l_fc)

    # Nearest-neighbor vs second-neighbor coupling ratio quantifies non-local interactions
    nn_vals = fc_norm_mat[adj_nn > 0]
    non_nn_vals = fc_norm_mat[(adj_nn == 0) & (np.eye(n_atoms) == 0)]
    nn_mean = float(np.mean(nn_vals)) if len(nn_vals) else 0.0
    non_nn_max = float(np.max(non_nn_vals)) if len(non_nn_vals) else 0.0
    non_nn_mean = float(np.mean(non_nn_vals)) if len(non_nn_vals) else 0.0

    # Local vibrational spectral density (sum of squared eigenmode amplitudes on atom 0)
    _, evecs_phys = np.linalg.eigh(d_mat)
    ldos_weights_atom0 = np.sum(evecs_phys[0:3, :] ** 2, axis=0)

    return {
        "n_atoms": n_atoms,
        "n_degrees_of_freedom": 3 * n_atoms,
        "n_nn_bonds": int(np.sum(adj_nn) // 2),
        "mean_coordination": float(np.mean(adj_nn.sum(axis=1))),
        "mean_nn_distance_angstrom": float(np.mean(nn_dists)) if nn_dists else None,
        "fc_nn_mean_ev_a2": nn_mean,
        "fc_non_nn_max_ev_a2": non_nn_max,
        "fc_non_nn_mean_ev_a2": non_nn_mean,
        "long_range_over_nn_ratio": float(non_nn_max / nn_mean) if nn_mean > 0 else 0.0,
        "physical_freqs_thz": freqs_phys_thz.tolist(),
        "abstract_laplacian_eigs": eigs_abs.tolist(),
        "fc_weighted_laplacian_eigs": eigs_fc.tolist(),
        "ldos_weights_atom0": ldos_weights_atom0.tolist(),
        "coupling_interface_schema": {
            "physical_electronic_hamiltonian": "POPULATED_G06AR_DIAMOND_NV_3A2",
            "hyperfine_tensors_nv_frame": "POPULATED_G06AR_NON_AXIAL_13C_AND_14N_15N",
            "bulk_phonon_modes_thz": "POPULATED_G06B_QE_PHONOPY",
            "nv_defect_spin_phonon_matrix_elements": "PLACEHOLDER_NOT_RUN_REQUIRES_G06C",
            "spectral_density_j_omega_nv": "PLACEHOLDER_NOT_RUN_REQUIRES_G06C",
        },
        "caveat": (
            "Abstract unweighted graph Laplacian (1 DOF/site, nearest-neighbor) cannot reproduce "
            "the 3N-DOF tensorial dynamical matrix, acoustic/optical branches, or long-range force constants."
        ),
    }
