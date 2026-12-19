"""Unit and physics tests for G06A-R (non-axial hyperfine tensor, ODMR, sensing, provenance)."""
import math
import unittest

import numpy as np
import yaml

from genlc.g06ar import (
    load_versioned_dataset,
    run_g06ar_suite,
    run_sensing_methodology_repair,
    shot_noise_sensitivity,
)
from genlc.hyperfine_tensor import (
    FIRST_SHELL_13C_PAS_HZ,
    TETRAHEDRAL_ANGLE_RAD,
    build_hyperfine_tensor_nv_frame,
    build_nv_tensor_hamiltonian_hz,
    first_shell_c13_specs,
    odmr_tensor_transitions_hz,
)
from genlc.materials import load_material_registry


class TestG06AR(unittest.TestCase):
    def setUp(self):
        self.reg = load_material_registry("configs/materials/diamond_nv_registry.yaml")

    def test_hyperfine_tensor_rotation_invariants_and_c3v(self):
        specs = first_shell_c13_specs(site_indices=(0, 1, 2), a_pas_hz=FIRST_SHELL_13C_PAS_HZ)
        self.assertEqual(len(specs), 3)
        ax_vals = []
        for s in specs:
            tm = s["tensor_meta"]
            self.assertLess(tm["symmetry_fro_error_hz"], 1e-6)
            self.assertLess(tm["rotation_ortho_fro_error"], 1e-12)
            self.assertLess(tm["eigenvalue_invariance_error_hz"], 1e-6)
            ax_vals.append(tm["a_eff_nv_z_secular_hz"])
        self.assertLess(max(ax_vals) - min(ax_vals), 1e-5)

        # Limiting case: zero tilt returns exact diagonal PAS tensor
        t0 = build_hyperfine_tensor_nv_frame(FIRST_SHELL_13C_PAS_HZ, 0.0, 0.0, 0.0)
        self.assertTrue(np.allclose(t0["A_nv_hz"], np.diag(FIRST_SHELL_13C_PAS_HZ), atol=1e-6))

    def test_multi_13c_hamiltonian_dimension_and_hermiticity(self):
        specs_2 = first_shell_c13_specs(site_indices=(0, 1))
        h, meta = build_nv_tensor_hamiltonian_hz(self.reg, b_vec_t=(0.0, 0.0, 0.05), isotope="N14", c13_specs=specs_2)
        self.assertEqual(meta["dim_total"], 36)
        self.assertEqual(h.shape, (36, 36))
        self.assertLess(meta["hermiticity_error_hz"], 1e-6)

        odmr = odmr_tensor_transitions_hz(self.reg, b_vec_t=(0.0, 0.0, 0.05), isotope="N15", c13_specs=specs_2[:1])
        self.assertGreaterEqual(len(odmr["transitions"]), 4)

    def test_versioned_datasets_no_leakage(self):
        cal = load_versioned_dataset("data/experimental/calibration/diamond_nv_calibration.yaml")
        val = load_versioned_dataset("data/experimental/validation/diamond_nv_validation.yaml")
        cal_ids = {r["id"] for r in cal["records"]}
        val_ids = {r["id"] for r in val["records"]}
        self.assertEqual(len(cal_ids & val_ids), 0)
        self.assertTrue(all(r["classification"] == "CALIBRATION" for r in cal["records"]))

    def test_sensing_protocols_and_analytic_limits(self):
        gamma_e = 2.80249514242e10
        dc = shot_noise_sensitivity(gamma_e, 0.3, 0.05, 5e-5, 0.0, 0.0, 1e-4, "dc_ramsey")
        ac = shot_noise_sensitivity(gamma_e, 0.3, 0.05, 5e-5, 0.0, 0.0, 1e-4, "ac_hahn_echo")
        self.assertAlmostEqual(ac / dc, 0.5 * math.pi, places=12)

        rep = run_sensing_methodology_repair(self.reg)
        self.assertEqual(rep["status"], "PASS")
        self.assertLess(rep["analytic_limiting_cases"]["eta_zero_overhead_rel_err_vs_closed_form"], 1e-12)

    def test_g06ar_suite_fast_without_baseline_repro(self):
        res = run_g06ar_suite({"run_baseline_repro": False})
        self.assertEqual(res["scientific_gates"]["G06AR_2_circularity_repaired"]["status"], "PASS")
        self.assertEqual(res["scientific_gates"]["G06AR_3_independent_validation_1sigma"]["status"], "PASS")
        self.assertEqual(res["scientific_gates"]["G06AR_4_non_axial_hyperfine_tensor"]["status"], "PASS")
        self.assertEqual(res["scientific_gates"]["G06AR_5_sensing_methodology_repair"]["status"], "PASS")
        self.assertEqual(res["scientific_gates"]["G06AR_6_ab_initio_t1_and_offaxis_odmr_data"]["status"], "DATA_UNAVAILABLE")
        # 2nd-order perturbation theory check must pass (< 5 kHz)
        p2 = res["hyperfine_and_odmr"]["second_order_perturbation_check"]
        self.assertLess(p2["abs_err_hz"], 5.0e3)


if __name__ == "__main__":
    unittest.main()
