"""Unit tests for G05DR3, G06BR3, G06D, G06E, G06F, G07B, G08A, G08B modules."""
from __future__ import annotations

import math
import unittest

import numpy as np

from genlc.first_principles.pyzfs_runner import _decompose_zfs_tensor
from genlc.g05dr3 import _classify_diff, compute_settings_fingerprint
from genlc.g06e import _zpf_q_ang_sqrt_amu
from genlc.g08a import _eta_ac_shot_noise_nt_sqrt_hz
from genlc.g08b import run_g08b_suite


class TestG06DWorkPackage(unittest.TestCase):
    def test_zfs_tensor_c3v_decomposition(self) -> None:
        d_val = 2870.0
        # Exact C3v tensor aligned along [111]: off-diagonals = D/3
        c = d_val / 3.0
        mat = np.array([[0.0, c, c], [c, 0.0, c], [c, c, 0.0]])
        out = _decompose_zfs_tensor(mat)
        self.assertAlmostEqual(out["D_mhz"], d_val, places=6)
        self.assertAlmostEqual(out["E_mhz"], 0.0, places=6)
        self.assertAlmostEqual(out["angle_z_vs_111_deg"], 0.0, places=6)

    def test_fingerprint_sensitivity(self) -> None:
        s1 = {"M": 4, "N_ph": 4, "rtol": 1e-8, "seed": 42}
        s2 = {"M": 4, "N_ph": 4, "rtol": 1e-7, "seed": 42}
        self.assertEqual(compute_settings_fingerprint(s1), compute_settings_fingerprint(dict(s1)))
        self.assertNotEqual(compute_settings_fingerprint(s1), compute_settings_fingerprint(s2))

    def test_uncertainty_aware_convergence_classification(self) -> None:
        a = {"n_modes": 4, "n_ph_max": 4, "p_e_trapz_mean": 0.280, "p_e_trapz_sem": 0.004, "bell_c_trapz_mean": 0.070}
        b = {"n_modes": 5, "n_ph_max": 4, "p_e_trapz_mean": 0.286, "p_e_trapz_sem": 0.004, "bell_c_trapz_mean": 0.072}
        # |diff| = 0.006 <= 0.01, BUT + 1.96 * SEM_diff (~0.011) > 0.01 -> UNRESOLVED_WITHIN_NOISE!
        cls = _classify_diff(a, b, tol=0.01)
        self.assertEqual(cls["classification"], "UNRESOLVED_WITHIN_NOISE")

    def test_zpf_amplitude_positive(self) -> None:
        q = _zpf_q_ang_sqrt_amu(20.0)  # 20 THz
        self.assertGreater(q, 0.01)
        self.assertLess(q, 0.5)

    def test_eta_ac_improves_with_t2(self) -> None:
        e_short = _eta_ac_shot_noise_nt_sqrt_hz(0.5)
        e_long = _eta_ac_shot_noise_nt_sqrt_hz(2.0)
        self.assertLess(e_long, e_short)
        self.assertTrue(math.isfinite(e_long))

    def test_g08b_candidate_registry_valid(self) -> None:
        res = run_g08b_suite()
        self.assertEqual(res["status"], "PASS")
        self.assertGreaterEqual(res["n_candidates"], 6)
        self.assertEqual(res["schema_errors"], [])


if __name__ == "__main__":
    unittest.main()
