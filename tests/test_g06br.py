"""Lightweight unit tests for G06B-R helpers (no external pw.x required)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from genlc.first_principles.qe_runner import parse_qe_dos_file, write_qe_dos_input
from genlc.g06br import _select_converged_cutoff, birch_murnaghan_fit_with_uncertainty, summarize_g06br


class TestG06BRHelpers(unittest.TestCase):
    def test_birch_murnaghan_fit_with_uncertainty(self):
        v0_true, b0_true, bp_true, e0_true = 11.4, 435.0, 3.8, -501.6
        vols = np.linspace(10.3, 12.4, 7)
        eta = (v0_true / vols) ** (2.0 / 3.0)
        energies = e0_true + (9.0 * v0_true * (b0_true / 160.2176634) / 16.0) * (
            ((eta - 1.0) ** 3) * bp_true + ((eta - 1.0) ** 2) * (6.0 - 4.0 * eta)
        )
        fit = birch_murnaghan_fit_with_uncertainty(vols, energies)
        self.assertAlmostEqual(fit["v0_angstrom3_per_cell"], v0_true, places=5)
        self.assertAlmostEqual(fit["b0_gpa"], b0_true, places=2)
        self.assertLess(fit["rmse_ev"], 1e-10)
        self.assertIsNotNone(fit["a0_unc_angstrom"])

    def test_consecutive_convergence_selector(self):
        not_consec = [
            {"energy_per_atom_ev": 0.0000},
            {"energy_per_atom_ev": 0.0050},
            {"energy_per_atom_ev": 0.0070},
            {"energy_per_atom_ev": 0.0075},
        ]
        res1 = _select_converged_cutoff(not_consec, tol_mev=1.0, n_consecutive=2)
        self.assertTrue(res1["converged"])
        self.assertFalse(res1["consecutive_converged"])

        consec = [
            {"energy_per_atom_ev": 0.0000},
            {"energy_per_atom_ev": 0.0030},
            {"energy_per_atom_ev": 0.0036},
            {"energy_per_atom_ev": 0.0039},
        ]
        res2 = _select_converged_cutoff(consec, tol_mev=1.0, n_consecutive=2)
        self.assertTrue(res2["consecutive_converged"])

    def test_dos_input_and_parser(self):
        with tempfile.TemporaryDirectory() as td:
            in_p = write_qe_dos_input(Path(td) / "d.in", prefix="test", fildos="test.dos")
            self.assertIn("fildos = 'test.dos'", in_p.read_text(encoding="utf-8"))
            dos_p = Path(td) / "test.dos"
            dos_p.write_text("#  E (eV)   dos(E)     Int dos(E) EFermi = 12.345 eV\n 10.0  0.5  1.0\n 10.1  0.8  1.1\n", encoding="utf-8")
            parsed = parse_qe_dos_file(dos_p)
            self.assertEqual(parsed["status"], "PASS")
            self.assertAlmostEqual(parsed["fermi_energy_ev"], 12.345)
            self.assertEqual(parsed["n_points"], 2)

    def test_summarize_strips_heavy_arrays(self):
        raw = {
            "electronic_bands": {"summary": {"ok": True}, "bands_ev": [[1, 2]], "kpoints_cart": [[0, 0, 0]]},
            "electronic_dos": {"status": "PASS", "energy_ev": [1, 2], "dos_states_per_ev": [0, 1], "integrated_dos": [0, 1]},
            "phonons": {"best_summary": {}, "band_distances": [0], "band_frequencies_thz": [0], "dos_frequency_thz": [0], "dos_values": [0]},
            "material_graph": {"n_atoms": 16, "ldos_weights_atom0": [0.1]},
        }
        s = summarize_g06br(raw)
        self.assertNotIn("bands_ev", s["electronic_bands"])
        self.assertNotIn("energy_ev", s["electronic_dos"])
        self.assertNotIn("dos_values", s["phonons"])
        self.assertNotIn("ldos_weights_atom0", s["material_graph"])


if __name__ == "__main__":
    unittest.main()
