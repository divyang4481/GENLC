"""Lightweight CI unit tests for G06B first-principles modules (no heavy DFT execution)."""
import unittest

import numpy as np

from genlc.first_principles.convergence import summarize_energy_convergence
from genlc.first_principles.crystal import birch_murnaghan_fit, diamond_primitive_cell, verify_pseudopotential
from genlc.first_principles.electronic_structure import analyze_band_structure
from genlc.first_principles.material_graph import build_physical_material_graph
from genlc.first_principles.qe_runner import parse_qe_output, windows_to_wsl_path


class TestG06B(unittest.TestCase):
    def test_diamond_primitive_cell_geometry(self):
        prim = diamond_primitive_cell(a0_angstrom=3.567)
        self.assertEqual(prim["n_atoms"], 2)
        self.assertAlmostEqual(prim["volume_angstrom3"], 3.567 ** 3 / 4.0, places=8)
        self.assertAlmostEqual(prim["nn_distance_angstrom"], 3.567 * np.sqrt(3.0) / 4.0, places=8)

    def test_birch_murnaghan_fit_recovery(self):
        a0_true = 3.57
        b0_true = 435.0
        bp_true = 3.8
        v0_true = a0_true ** 3 / 4.0
        b0_eva3 = b0_true / 160.2176634
        vols = v0_true * np.linspace(0.92, 1.08, 7)
        eta = (v0_true / vols) ** (2.0 / 3.0)
        energies = -300.0 + (9.0 * v0_true * b0_eva3 / 16.0) * (((eta - 1.0) ** 3) * bp_true + ((eta - 1.0) ** 2) * (6.0 - 4.0 * eta))
        fit = birch_murnaghan_fit(vols, energies)
        self.assertAlmostEqual(fit["a0_angstrom"], a0_true, places=4)
        self.assertAlmostEqual(fit["b0_gpa"], b0_true, places=1)
        self.assertLess(fit["rmse_ev"], 1e-8)

    def test_band_structure_and_convergence_helpers(self):
        bands = [
            [-5.0, -3.0, -1.0, 0.0, 5.5, 8.0],
            [-5.5, -2.8, -0.9, -0.8, 4.1, 7.2],
        ]
        bs = analyze_band_structure(bands, n_valence_bands=4)
        self.assertTrue(bs["is_indirect"])
        self.assertAlmostEqual(bs["indirect_ks_gap_ev"], 4.1, places=8)
        self.assertAlmostEqual(bs["min_direct_ks_gap_ev"], 4.9, places=8)

        conv = summarize_energy_convergence(
            [{"energy_per_atom_ev": -150.000}, {"energy_per_atom_ev": -150.002}, {"energy_per_atom_ev": -150.0025}],
            energy_tol_mev_per_atom=1.0,
        )
        self.assertTrue(conv["converged"])

    def test_physical_material_graph_synthetic_fc(self):
        # Simple 2-atom harmonic spring model along x,y,z to test ASR & graph metrics
        k = 20.0
        eye3 = np.eye(3)
        fc = np.zeros((2, 2, 3, 3))
        fc[0, 0] = k * eye3
        fc[1, 1] = k * eye3
        fc[0, 1] = -k * eye3
        fc[1, 0] = -k * eye3
        pos = np.array([[0.0, 0.0, 0.0], [1.54, 0.0, 0.0]])
        cell = np.diag([5.0, 5.0, 5.0])
        masses = np.array([12.011, 12.011])
        mg = build_physical_material_graph(fc, pos, cell, masses, nn_cutoff_angstrom=1.85)
        self.assertEqual(mg["n_atoms"], 2)
        self.assertEqual(mg["n_degrees_of_freedom"], 6)
        self.assertEqual(mg["n_nn_bonds"], 1)
        freqs = np.sort(mg["physical_freqs_thz"])
        self.assertLess(np.max(np.abs(freqs[:3])), 1e-6)
        self.assertGreater(freqs[3], 10.0)

    def test_wsl_path_translation(self):
        wsl = windows_to_wsl_path(r"C:\workspace\Physics\GENLC\params.yaml")
        self.assertEqual(wsl, "/mnt/c/workspace/Physics/GENLC/params.yaml")


if __name__ == "__main__":
    unittest.main()
