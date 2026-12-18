"""Unit tests for independent QuTiP mesolve vs sparse expm_multiply validation."""
import unittest

from genlc.solver_validation import run_solver_validation_suite


class TestSolverValidation(unittest.TestCase):
    def test_all_seven_regimes_match_qutip_mesolve(self) -> None:
        out = run_solver_validation_suite({"grid_side": 3, "t_max": 10.0, "n_times": 21})
        self.assertEqual(out["overall_status"], "pass")
        expected_cases = {
            "closed_system",
            "uncoupled_decay",
            "pure_dephasing",
            "phonon_damping",
            "thermal_occupation",
            "bell_state_evolution",
            "doubly_excited_quench",
        }
        self.assertEqual(set(out["cases"].keys()), expected_cases)
        self.assertLess(out["worst_trace_error"], 1e-8)
        self.assertLess(out["worst_hermiticity_error"], 1e-10)
        self.assertGreater(out["min_eigenvalue"], -1e-9)
        self.assertLess(out["max_density_diff"], 1e-6)
        self.assertLess(out["max_trace_distance"], 1e-6)
        self.assertLess(out["max_observable_diff"], 1e-6)
        self.assertLess(out["cases"]["uncoupled_decay"]["analytic_max_err"], 1e-8)
        self.assertLess(out["cases"]["pure_dephasing"]["analytic_max_err"], 1e-8)


if __name__ == "__main__":
    unittest.main()
