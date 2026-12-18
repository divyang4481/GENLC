"""Unit tests for G05B statistical, thermodynamic, and spectral validation modules."""
import unittest

import numpy as np

from genlc.spectral import build_moment_matched_surrogate_bath, run_spectral_benchmark_suite
from genlc.statistics import bootstrap_ci, paired_tost_and_effects, run_statistical_validation_suite
from genlc.thermodynamics import bose_einstein, run_thermodynamic_audit


class TestG05BModules(unittest.TestCase):
    def test_tost_equivalence_logic_and_non_overlapping_ci(self) -> None:
        a = np.array([7.40, 7.42, 7.41, 7.43, 7.39, 7.41])
        b_eq = np.array([7.41, 7.43, 7.40, 7.42, 7.40, 7.42])
        res_eq = paired_tost_and_effects(a, b_eq, eq_margin=0.37, n_bootstrap=200, seed=42)
        self.assertTrue(res_eq["equivalent_at_alpha_0_05"])
        self.assertLess(res_eq["p_tost"], 0.05)

        # Wide noisy sample: overlapping 95% CI should NOT automatically pass TOST equivalence
        b_wide = np.array([6.5, 8.3, 6.8, 8.0, 6.6, 8.2])
        res_inc = paired_tost_and_effects(a, b_wide, eq_margin=0.37, n_bootstrap=200, seed=42)
        self.assertFalse(res_inc["equivalent_at_alpha_0_05"])
        self.assertEqual(res_inc["verdict"], "inconclusive")

        boot = bootstrap_ci(a, n_bootstrap=200, seed=42)
        self.assertLessEqual(boot["ci_low"], boot["mean"])
        self.assertLessEqual(boot["mean"], boot["ci_high"])

    def test_statistical_suite_smoke(self) -> None:
        out = run_statistical_validation_suite({
            "n_graph_seeds": 3,
            "n_disorder_per_graph": 2,
            "n_sites_sample": 2,
            "n_bootstrap": 200,
            "size_sweep": [4, 5],
            "t_max": 10.0,
            "n_times": 21,
        })
        self.assertIn("disordered_torus_vs_random_4reg", out)
        self.assertIn("variance_decomposition_tau_e", out)

    def test_thermodynamic_audit_consistency(self) -> None:
        self.assertAlmostEqual(bose_einstein(1.10, 1.10 / np.log(3.0)), 0.5, places=10)
        audit = run_thermodynamic_audit({"t_max": 10.0, "n_times": 41})
        ss = audit["steady_state_audit"]
        # Secular eigenbasis must match exact Gibbs state to high precision
        self.assertLess(ss["coupled_secular_eigenbasis"]["trace_dist_to_gibbs"], 1e-10)
        self.assertLess(ss["coupled_secular_eigenbasis"]["max_kms_ratio_rel_err"], 1e-10)
        # Local uniform n_th at strong coupling (0.40) deviates from Gibbs
        self.assertGreater(ss["coupled_local_uniform_nth"]["trace_dist_to_gibbs"], 1e-4)
        # Energy conservation in closed limit and First Law consistency
        ea = audit["energy_accounting"]
        self.assertLess(ea["closed_max_energy_drift"], 1e-11)
        self.assertLess(ea["first_law_quadrature_residual"], 5e-3)
        # Full S+B BLP witness must vanish under GKSL semigroup
        self.assertLess(audit["non_markovianity_audit"]["manybody_blp_full_sb_witness"], 1e-8)

    def test_surrogate_bath_moments_and_spectral_smoke(self) -> None:
        w, ge, gn = build_moment_matched_surrogate_bath(16, 1.10, 0.17, 0.40, 0.12)
        c_sq = (ge / np.linalg.norm(ge)) ** 2
        w_eff = float(np.sum(c_sq * w))
        sig = float(np.sqrt(np.sum(c_sq * (w - w_eff) ** 2)))
        self.assertAlmostEqual(w_eff, 1.10, places=6)
        self.assertAlmostEqual(sig, 0.17, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(ge)), 0.40, places=8)
        self.assertAlmostEqual(float(np.linalg.norm(gn)), 0.12, places=8)

        out = run_spectral_benchmark_suite({
            "geometries": ["line", "torus", "random_4reg"],
            "kappa_grid": [0.08, 0.35],
            "t_max": 10.0,
            "n_times": 21,
        })
        self.assertIn("predictive_power", out)
        self.assertIn("sigma_matched_controls", out)


if __name__ == "__main__":
    unittest.main()
