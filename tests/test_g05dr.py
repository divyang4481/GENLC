"""Lightweight unit tests for G05D-R reclassification, dimension estimates, and tolerance audit."""
import unittest

from genlc.g05dr import (
    _estimate_dimensions,
    audit_g05d_reclassification,
    audit_g06ar_tolerance_mismatch,
    run_g05dr_suite,
)


class TestG05DR(unittest.TestCase):
    def test_dimension_estimator(self):
        d = _estimate_dimensions(5, 3)
        # C(5+3, 3) = 56 -> 4 * 56 = 224
        self.assertEqual(d["dim_phonon"], 56)
        self.assertEqual(d["dim_hilbert"], 224)
        self.assertEqual(d["dim_liouville"], 224 * 224)

    def test_g05d_reclassification_detects_m5_gap(self):
        r = audit_g05d_reclassification("reports/g05d_convergence.json")
        self.assertEqual(r["corrected_fixed_cutoff_nph3_status"], "PASS")
        self.assertEqual(r["corrected_joint_convergence_status"], "UNRESOLVED")
        m5 = [c for c in r["m_fixed_nph2_vs_nph3"] if c["n_modes"] == 5][0]
        self.assertGreater(m5["abs_diff_p_e"], 0.025)
        self.assertFalse(m5["p_e_converged_tol_0p01"])

    def test_g06ar_tolerance_audit(self):
        a = audit_g06ar_tolerance_mismatch()
        self.assertTrue(a["mismatch_detected"])
        self.assertTrue(a["passes_justified_relative"]["symmetry_rel"])
        self.assertTrue(a["passes_justified_relative"]["eigenvalue_invariance_rel"])
        self.assertTrue(a["passes_justified_relative"]["rotation_ortho"])

    def test_g05dr_smoke_runs_cleanly(self):
        out = run_g05dr_suite({"seed": 42}, profile_override="smoke")
        self.assertEqual(out["milestone"], "G05DR")
        self.assertIn("G05DR_3_joint_mode_cutoff_convergence", out["scientific_gates"])
        # Convexity check: averaging pure-state concurrence must be >= avg reduced-density concurrence
        est = out["mcwf_multiseed_validation"]["entanglement_estimator_comparison"]
        self.assertGreaterEqual(est["biased_c_mean_avg_pure_DO_NOT_USE"] + 1e-12, est["unbiased_c_mean_from_avg_rho"])


if __name__ == "__main__":
    unittest.main()
