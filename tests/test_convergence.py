"""Unit tests for G05B numerical convergence sweeps and residual diagnostics."""
import unittest

from genlc.convergence import (
    assess_convergence_sequence,
    run_closed_manybody_diagnostic,
    run_convergence_suite,
    run_open_manybody_diagnostic,
)


class TestConvergence(unittest.TestCase):
    def test_assess_convergence_detects_unresolved_oscillation(self) -> None:
        records = [
            {"m": 2, "obs": 0.01},
            {"m": 3, "obs": 0.07},
            {"m": 4, "obs": 0.19},
            {"m": 5, "obs": 0.00},
        ]
        res = assess_convergence_sequence(records, "m", {"obs": 0.01})
        self.assertEqual(res["overall_status"], "unresolved")
        self.assertEqual(res["observables"]["obs"]["status"], "unresolved")

    def test_assess_convergence_requires_two_consecutive_steps(self) -> None:
        records = [
            {"nph": 2, "obs": 0.18},
            {"nph": 3, "obs": 0.319},
            {"nph": 4, "obs": 0.325},
            {"nph": 5, "obs": 0.3245},
        ]
        # Diffs are [0.139, 0.006, 0.0005] -> last two <= 0.01 -> pass
        res_pass = assess_convergence_sequence(records, "nph", {"obs": 0.01})
        self.assertEqual(res_pass["overall_status"], "pass")

        # Only 3 points where first diff > tol -> unresolved under consecutive rule
        res_fail = assess_convergence_sequence(records[:3], "nph", {"obs": 0.01})
        self.assertEqual(res_fail["overall_status"], "unresolved")

    def test_closed_and_open_diagnostics_boundary_and_profiling(self) -> None:
        closed = run_closed_manybody_diagnostic(
            "square", 4, 1.15, 1.00, 0.25, 0.08, 1.10, 0.40, 0.12,
            n_modes=2, n_ph_max=3, site_distance=0, t_max=10.0, short_t_max=5.0, n_times=21,
        )
        self.assertLess(closed["hermiticity_error"], 1e-12)
        self.assertLess(closed["residual"], 1e-11)
        self.assertLess(closed["max_trace_error"], 1e-12)
        self.assertGreaterEqual(closed["quench_fock_boundary_occ_max"], 0.0)
        self.assertGreater(closed["runtime_s"], 0.0)

        open_mb = run_open_manybody_diagnostic(
            "square", 4, 1.15, 1.00, 0.25, 0.35, 1.10, 0.40, 0.12,
            n_modes=2, n_ph_max=3, t_max=10.0, short_t_max=5.0, n_times=21,
        )
        self.assertLess(open_mb["max_trace_error"], 1e-8)
        self.assertLess(open_mb["max_hermiticity_error"], 1e-10)
        self.assertGreater(open_mb["min_density_eigenvalue"], -1e-8)
        self.assertGreaterEqual(open_mb["quench_fock_boundary_occ_max"], 0.0)

    def test_convergence_suite_smoke(self) -> None:
        out = run_convergence_suite({
            "n_ph_sweep": [2, 3, 4],
            "n_modes_closed_colocated": [1, 2, 3],
            "n_modes_closed_separated": [2, 3, 4],
            "n_modes_open": [1, 2],
            "time_grid_sweep": [31, 61],
            "max_dim_closed": 300,
            "max_dim_open": 80,
            "t_max": 12.0,
            "short_t_max": 6.0,
        })
        self.assertIn("assessments", out)
        self.assertIn("g05_open_fock_m2", out["assessments"])
        self.assertIn("g04_separated_modes", out["assessments"])


if __name__ == "__main__":
    unittest.main()
