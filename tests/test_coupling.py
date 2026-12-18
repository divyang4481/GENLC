import unittest
from pathlib import Path
import yaml
import numpy as np
from genlc.coupling import (
    dispersive_sw_shift,
    lattice_modes,
    mode_couplings,
    run_g03_suite,
    solve_coupling_case,
    solve_matched_case,
)
from genlc.hybrid import eigenmodes


class CouplingTests(unittest.TestCase):
    def test_invariants_and_strain_zero_mode(self):
        for kind in ("line", "ring", "square", "torus", "random_4reg"):
            for kernel in ("displacement", "strain"):
                res = solve_coupling_case(
                    kind, 4, 1.15, 1.0, 0.25, 1.05, 0.08, 0.40, 0.12, kernel=kernel, seed=42
                )
                self.assertLess(res["hermiticity_error"], 1e-12)
                self.assertLess(res["residual"], 1e-12)
                self.assertLess(res["orthogonality_error"], 1e-12)
                self.assertLess(res["c_norm_error"], 1e-12)
                self.assertTrue(0.0 <= res["max_p3_full"] <= 1.0 + 1e-12)
                if kernel == "strain":
                    self.assertLess(res["g_ep_zero_mode"], 1e-14)

    def test_flat_band_recovers_g02(self):
        g02 = eigenmodes([1.15, 1.0, 1.1], [0.25, 0.40, 0.12])
        res = solve_coupling_case(
            "square", 4, 1.15, 1.0, 0.25, 1.10, 0.0, 0.40, 0.12, kernel="displacement", role="interior"
        )
        self.assertAlmostEqual(res["sigma_bath"], 0.0, places=12)
        self.assertAlmostEqual(res["max_p3_full"], max(g02["p3"]), places=12)
        self.assertLess(res["bright_eig_max_diff"], 1e-12)

    def test_decoupled_and_pair_only(self):
        uncoupled = solve_coupling_case("square", 4, 1.15, 1.0, 0.0, 1.05, 0.08, 0.0, 0.0)
        ep_only = solve_coupling_case("square", 4, 1.15, 1.0, 0.0, 1.05, 0.08, 0.40, 0.0)
        en_only = solve_coupling_case("square", 4, 1.15, 1.0, 0.25, 1.05, 0.08, 0.0, 0.0)
        for res in (uncoupled, ep_only, en_only):
            self.assertAlmostEqual(res["max_p3_full"], 0.0, places=12)
            self.assertAlmostEqual(res["max_p3_3eff"], 0.0, places=12)

    def test_matched_controls_hit_targets(self):
        for kind in ("line", "ring", "square", "torus", "random_4reg"):
            res = solve_matched_case(
                kind, 4, 1.15, 1.0, 0.25, kappa_ref=0.08,
                target_omega_p=1.10, target_g_e=0.40, target_g_n=0.12,
                kernel="displacement", role="interior", match_trace=True, seed=42
            )
            self.assertAlmostEqual(res["omega_p_eff"], 1.10, places=8)
            self.assertAlmostEqual(res["g_e_eff"], 0.40, places=8)
            self.assertAlmostEqual(res["g_n_eff"], 0.12, places=8)

    def test_dispersive_sw_agreement(self):
        res = solve_coupling_case(
            "torus", 4, 1.15, 1.0, 0.25, omega_pin=6.0, kappa=0.08,
            g_e_loc=0.40, g_n_loc=0.12, kernel="displacement", seed=42
        )
        self.assertIsNotNone(res["delta_g_en_sw"])
        self.assertIsNotNone(res["delta_g_en_exact"])
        rel_err = abs(res["delta_g_en_sw"] - res["delta_g_en_exact"]) / abs(res["delta_g_en_sw"])
        self.assertLess(rel_err, 0.10)

    def test_suite_runs_from_params(self):
        params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
        out = run_g03_suite(params["coupling"])
        self.assertIn("arm_c2_c3", out)
        self.assertIn("torus", out["arm_c2_c3"]["displacement"])
