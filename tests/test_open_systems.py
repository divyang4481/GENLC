"""Unit tests for G05 open quantum systems, disorder ensembles, and Lindblad solvers."""
import unittest
import numpy as np
from scipy.linalg import expm

from genlc.coupling import full_hamiltonian
from genlc.manybody import solve_manybody_case
from genlc.open_systems import (
    disordered_lattice_modes,
    matched_disordered_setup,
    run_disorder_ensemble,
    solve_open_manybody_case,
    solve_open_single_excitation,
)


class TestOpenSystems(unittest.TestCase):
    def test_uncoupled_analytic_relaxation_and_dephasing(self) -> None:
        t_max = 20.0
        gamma_1 = 0.08
        gamma_phi = 0.03
        res = solve_open_single_excitation(
            kind="square",
            side=4,
            omega_e=1.15,
            omega_n=1.00,
            g_en=0.0,
            kappa_ref=0.35,
            target_omega_p=1.10,
            target_g_e=0.0,
            target_g_n=0.0,
            gamma_ph=0.05,
            gamma_phi=gamma_phi,
            gamma_1=gamma_1,
            disorder_width=0.0,
            t_max=t_max,
            n_times=41,
        )
        expected_pe = float(np.exp(-gamma_1 * t_max))
        expected_coh = float(0.5 * np.exp(-(0.5 * gamma_1 + gamma_phi) * t_max))
        self.assertAlmostEqual(res["p_e_final"], expected_pe, places=6)
        self.assertAlmostEqual(res["coherence_final"], expected_coh, places=6)
        self.assertLess(res["max_trace_error"], 1e-8)
        self.assertLess(res["max_hermiticity_error"], 1e-10)
        self.assertGreater(res["min_density_eigenvalue"], -1e-8)

    def test_closed_limit_recovers_exact_unitary_evolution(self) -> None:
        t_max = 10.0
        res = solve_open_single_excitation(
            kind="torus",
            side=4,
            omega_e=1.15,
            omega_n=1.00,
            g_en=0.25,
            kappa_ref=0.35,
            target_omega_p=1.10,
            target_g_e=0.40,
            target_g_n=0.12,
            gamma_ph=0.0,
            gamma_phi=0.0,
            gamma_1=0.0,
            disorder_width=0.0,
            t_max=t_max,
            n_times=21,
        )
        setup = matched_disordered_setup("torus", 4, 0.35, 1.10, 0.40, 0.12, disorder_width=0.0, graph_seed=42)
        h_exc = full_hamiltonian(1.15, 1.00, 0.25, setup["modes"]["omega"], setup["g_ep"], setup["g_np"])
        psi_0 = np.zeros(len(h_exc), dtype=complex)
        psi_0[0] = 1.0
        psi_t = expm(-1j * h_exc * t_max) @ psi_0
        self.assertAlmostEqual(res["p_e_final"], float(abs(psi_t[0]) ** 2), places=6)
        self.assertAlmostEqual(res["purity_final"], 1.0, places=6)

    def test_disorder_determinism_localization_and_validation(self) -> None:
        m1 = disordered_lattice_modes("line", 4, omega_pin=1.0, kappa=0.35, disorder_width=0.4, disorder_seed=123)
        m2 = disordered_lattice_modes("line", 4, omega_pin=1.0, kappa=0.35, disorder_width=0.4, disorder_seed=123)
        m3 = disordered_lattice_modes("line", 4, omega_pin=1.0, kappa=0.35, disorder_width=0.4, disorder_seed=124)
        np.testing.assert_allclose(m1["omega"], m2["omega"], atol=1e-14)
        self.assertFalse(np.allclose(m1["omega"], m3["omega"]))
        clean = disordered_lattice_modes("line", 4, omega_pin=1.0, kappa=0.35, disorder_width=0.0)
        self.assertGreater(float(m1["ipr_modes"].mean()), float(clean["ipr_modes"].mean()))
        with self.assertRaises(ValueError):
            disordered_lattice_modes("line", 4, omega_pin=0.5, kappa=0.1, disorder_width=0.9, disorder_seed=1)

    def test_disorder_ensemble_returns_uncertainty(self) -> None:
        ens = run_disorder_ensemble(
            kind="line",
            side=4,
            omega_e=1.15,
            omega_n=1.00,
            g_en=0.25,
            kappa_ref=0.35,
            target_omega_p=1.10,
            target_g_e=0.40,
            target_g_n=0.12,
            gamma_ph=0.05,
            gamma_phi=0.02,
            disorder_width=0.30,
            n_ensemble=4,
            t_max=10.0,
            n_times=21,
        )
        self.assertEqual(ens["n_realizations"], 4)
        self.assertGreater(ens["stats"]["tau_e"]["std"], 0.0)
        self.assertGreater(ens["stats"]["tau_e"]["ci95"], 0.0)
        self.assertLess(ens["max_trace_error"], 1e-8)

    def test_manybody_open_matches_g04_unitary_and_thermal_degrades_bell(self) -> None:
        mb_g04 = solve_manybody_case(
            "square", 4, 1.15, 1.00, 0.25, 0.35, 1.10, 0.40, 0.12,
            n_modes=2, n_ph_max=2, rwa=False, site_distance=0, t_max=15.0, n_times=31, seed=42,
        )
        mb_open0 = solve_open_manybody_case(
            "square", 4, 1.15, 1.00, 0.25, 0.35, 1.10, 0.40, 0.12,
            n_modes=2, n_ph_max=2, gamma_ph=0.0, gamma_phi=0.0, n_th=0.0, t_max=15.0, n_times=31, graph_seed=42,
        )
        self.assertAlmostEqual(mb_open0["quench_c_max"], mb_g04["c_quench_max"], places=5)

        cold = solve_open_manybody_case(
            "torus", 4, 1.15, 1.00, 0.25, 0.35, 1.10, 0.40, 0.12,
            n_modes=1, n_ph_max=3, gamma_ph=0.08, gamma_phi=0.02, n_th=0.0, t_max=20.0, n_times=41, graph_seed=42,
        )
        warm = solve_open_manybody_case(
            "torus", 4, 1.15, 1.00, 0.25, 0.35, 1.10, 0.40, 0.12,
            n_modes=1, n_ph_max=3, gamma_ph=0.08, gamma_phi=0.02, n_th=0.5, t_max=20.0, n_times=41, graph_seed=42,
        )
        self.assertLess(warm["bell_purity_final"], cold["bell_purity_final"])
        self.assertLess(warm["max_trace_error"], 1e-8)


if __name__ == "__main__":
    unittest.main()
