"""Unit, physical-invariant, and integration tests for G06A diamond NV- reference."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from genlc.dft_adapters import (
    build_diamond_supercell,
    export_extxyz,
    generate_phonopy_config,
    generate_qe_input,
    parse_phonopy_band_yaml,
)
from genlc.g06a import run_g06a_suite
from genlc.materials import (
    convert_unit,
    load_benchmark_datasets,
    load_material_registry,
    validate_material_registry,
)
from genlc.nv_center import build_nv_hamiltonian_hz, nv_eigenvalues_hz, spin_matrices
from genlc.nv_phonons import jarmola_t1_rate_hz
from genlc.nv_sensing import barry_shot_noise_dc_sensitivity


class TestG06A(unittest.TestCase):
    def setUp(self):
        self.reg = load_material_registry()
        self.benchmarks = load_benchmark_datasets()

    def test_units_and_registry_validation(self):
        check = validate_material_registry(self.reg)
        self.assertTrue(check["valid"])
        self.assertEqual(check["material_id"], "diamond_nv_minus")
        # Round-trip conversions exact
        for val, u1, u2 in (
            (2.87e9, "Hz", "eV"),
            (2.87e9, "Hz", "rad/s"),
            (2.87e9, "Hz", "K"),
            (73.0, "meV", "THz"),
            (73.0, "meV", "cm^-1"),
        ):
            back = convert_unit(convert_unit(val, u1, u2), u2, u1)
            self.assertAlmostEqual(back / val, 1.0, places=12)
        self.assertAlmostEqual(convert_unit(1.0, "Hz", "rad/s"), 2.0 * math.pi, places=12)

    def test_spin_commutation_and_analytical_limits(self):
        for s in (0.5, 1.0):
            sx, sy, sz = spin_matrices(s)
            self.assertLess(np.linalg.norm((sx @ sy - sy @ sx) - 1j * sz), 1e-13)
            self.assertLess(np.linalg.norm(sx @ sx + sy @ sy + sz @ sz - s * (s + 1.0) * np.eye(int(2 * s + 1))), 1e-13)

        # Analytic zero-field pure electron limit (A=0, P=0): levels {-2D/3, +D/3, +D/3}
        reg_no_hf = {
            **self.reg,
            "nuclear_isotopes": {
                "N15": {
                    "symbol": "15N",
                    "I": 0.5,
                    "gamma_hz_per_t": {"value": 0.0, "uncertainty": 0.0, "unit": "Hz/T"},
                    "A_parallel_hz": {"value": 0.0, "uncertainty": 0.0, "unit": "Hz"},
                    "A_perp_hz": {"value": 0.0, "uncertainty": 0.0, "unit": "Hz"},
                    "P_quadrupole_hz": {"value": 0.0, "uncertainty": 0.0, "unit": "Hz"},
                }
            },
        }
        d_hz = float(self.reg["zero_field_splitting"]["D_gs_hz"]["value"])
        gamma_e = float(self.reg["electron_spin"]["gamma_e_hz_per_t"]["value"])
        ev0, _, meta0 = nv_eigenvalues_hz(reg_no_hf, b_vec_t=(0.0, 0.0, 0.0), isotope="N15")
        self.assertEqual(meta0["dim_total"], 6)
        self.assertAlmostEqual(ev0[0], -2.0 * d_hz / 3.0, delta=1e-3)
        self.assertAlmostEqual(ev0[-1], d_hz / 3.0, delta=1e-3)

        # Analytic axial Zeeman limit: splitting between ms=+1 and ms=-1 equals 2 * gamma_e * B_z
        bz = 0.02
        evb, _, _ = nv_eigenvalues_hz(reg_no_hf, b_vec_t=(0.0, 0.0, bz), isotope="N15")
        self.assertAlmostEqual(evb[-1] - evb[2], 2.0 * gamma_e * bz, delta=1.0)

        # Full physical dimensions: N14=9, N15=6, N14+C13=18, N15+C13=12
        for iso, c13, exp_d in (("N14", False, 9), ("N15", False, 6), ("N14", True, 18), ("N15", True, 12)):
            h, m = build_nv_hamiltonian_hz(self.reg, b_vec_t=(0.0, 0.0, 0.05), isotope=iso, include_c13=c13)
            self.assertEqual(h.shape, (exp_d, exp_d))
            self.assertLess(m["hermiticity_error_hz"], 1e-6)

    def test_sensing_and_phonon_limits(self):
        # Better T2* must strictly improve optimal DC sensitivity
        eta_nat = barry_shot_noise_dc_sensitivity(2.8025e10, 0.3, 0.05, 1.5e-6, 1e-6, 0.3e-6, 1.5e-6)
        eta_iso = barry_shot_noise_dc_sensitivity(2.8025e10, 0.3, 0.05, 1.0e-4, 1e-6, 0.3e-6, 1.0e-4)
        self.assertLess(eta_iso, eta_nat)

        # Decoupled phonon control yields exactly zero relaxation rate
        self.assertEqual(jarmola_t1_rate_hz(300.0, 0.0, 0.0, 0.0, 0.073), 0.0)
        # Higher temperature increases rate strictly
        self.assertGreater(
            jarmola_t1_rate_hz(400.0, 10.0, 2e3, 2.2e-11, 0.073),
            jarmola_t1_rate_hz(200.0, 10.0, 2e3, 2.2e-11, 0.073),
        )

    def test_dft_adapters_and_synthetic_phonopy_parser(self):
        pristine = build_diamond_supercell(a0_angstrom=3.567, repeats=(2, 2, 2), create_nv_defect=False)
        nv = build_diamond_supercell(a0_angstrom=3.567, repeats=(2, 2, 2), create_nv_defect=True)
        self.assertEqual(pristine["n_atoms"], 64)
        self.assertEqual(nv["n_atoms"], 63)
        self.assertEqual(nv["n_carbon"], 62)
        self.assertEqual(nv["n_nitrogen"], 1)
        expected_nn = 3.567 * math.sqrt(3.0) / 4.0
        self.assertAlmostEqual(nv["min_interatomic_dist_angstrom"], expected_nn, places=5)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            xyz = export_extxyz(nv, tdp / "nv.extxyz")
            qe = generate_qe_input(nv, tdp / "nv.in")
            ph = generate_phonopy_config(tdp / "phonopy.conf")
            self.assertTrue(xyz.exists() and qe.exists() and ph.exists())
            self.assertIn("tot_charge = -1.0", qe.read_text(encoding="utf-8"))
            self.assertIn("NOT AN EXECUTED DFT CALCULATION", qe.read_text(encoding="utf-8"))

            # Explicitly labelled SYNTHETIC software-test band.yaml fixture
            synth = tdp / "synthetic_band.yaml"
            synth.write_text(
                "phonon:\n  - q-position: [0, 0, 0]\n    band:\n      - frequency: 0.0\n      - frequency: 40.0\n",
                encoding="utf-8",
            )
            parsed = parse_phonopy_band_yaml(synth)
            self.assertEqual(parsed["n_frequencies"], 2)
            self.assertAlmostEqual(parsed["max_thz"], 40.0, places=6)

    def test_full_g06a_suite_integration(self):
        with tempfile.TemporaryDirectory() as td:
            res = run_g06a_suite({"dft_output_dir": td})
        self.assertEqual(res["scientific_gates"]["G06A_1_units_and_registry"]["status"], "PASS")
        self.assertEqual(res["scientific_gates"]["G06A_2_spin_hamiltonian_spectrum"]["status"], "PASS")
        self.assertEqual(res["scientific_gates"]["G06A_3_independent_experimental_benchmark"]["status"], "PASS")
        self.assertEqual(res["scientific_gates"]["G06A_4_quantum_sensing_baseline"]["status"], "PASS")
        self.assertEqual(res["scientific_gates"]["G06A_5_phonon_coupling_reference"]["status"], "PASS")
        self.assertIn(res["scientific_gates"]["G06A_6_ase_qe_phonopy_readiness"]["status"], ("NOT_RUN", "PASS"))


if __name__ == "__main__":
    unittest.main()
