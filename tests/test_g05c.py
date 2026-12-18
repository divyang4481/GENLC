"""Unit, invariant, and regression tests for G05C sparse solver, geometries, and closure suite."""
import unittest

import numpy as np
import yaml

from genlc.g05c import run_g05c_suite
from genlc.geometry import adjacency, adjacency_by_nodes, laplacian
from genlc.manybody import build_manybody_hamiltonian
from genlc.sparse_solver import (
    ManyBodyLinearOperator,
    build_block_krylov_basis,
    build_sparse_manybody_hamiltonian,
    check_sparse_hermiticity,
    estimate_sparse_memory_mb,
    evolve_quench_sparse,
    fock_dim,
    solve_ground_state_sparse,
    verify_symmetry_commutators,
)


class TestG05C(unittest.TestCase):
    def test_new_geometries_regularity_and_connectivity(self):
        # Honeycomb: 3-regular periodic bipartite
        a_hc = adjacency("honeycomb", 4)
        self.assertEqual(a_hc.shape, (16, 16))
        self.assertTrue(np.allclose(a_hc, a_hc.T))
        self.assertTrue(np.allclose(a_hc.sum(axis=1), 3.0))
        self.assertGreater(np.linalg.eigvalsh(laplacian(a_hc))[1], 1e-10)
        # Bipartite: zero triangles
        self.assertAlmostEqual(float(np.trace(a_hc @ a_hc @ a_hc)), 0.0)

        # Random 3-regular matched control
        a_r3 = adjacency_by_nodes("random_3reg", 16, seed=42)
        self.assertEqual(a_r3.shape, (16, 16))
        self.assertTrue(np.allclose(a_r3.sum(axis=1), 3.0))
        self.assertGreater(np.linalg.eigvalsh(laplacian(a_r3))[1], 1e-10)

        # Kagome: 4-regular corner-sharing triangles
        a_kag = adjacency_by_nodes("kagome", 12)
        self.assertEqual(a_kag.shape, (12, 12))
        self.assertTrue(np.allclose(a_kag, a_kag.T))
        self.assertTrue(np.allclose(a_kag.sum(axis=1), 4.0))
        self.assertGreater(np.linalg.eigvalsh(laplacian(a_kag))[1], 1e-10)
        # Every kagome node participates in 2 triangles -> 8 triangles total for N=12
        self.assertAlmostEqual(float(np.trace(a_kag @ a_kag @ a_kag)) / 6.0, 8.0)

    def test_sparse_parity_and_matrix_free_match_dense(self):
        rng = np.random.default_rng(7)
        omega = np.linspace(0.9, 1.4, 8)
        g_ep = rng.normal(scale=0.15, size=8)
        g_np = rng.normal(scale=0.10, size=8)
        q, diag = build_block_krylov_basis(omega, g_ep, g_np, n_modes=3)
        self.assertLess(diag["orthogonality_fro_error"], 1e-13)
        self.assertLess(diag["g_ep_proj_rel_residual"], 1e-13)
        self.assertLess(diag["g_np_proj_rel_residual"], 1e-13)

        w_rc = 0.5 * (q.T @ (omega[:, None] * q) + (q.T @ (omega[:, None] * q)).T)
        ge_rc = q.T @ g_ep
        gn_rc = q.T @ g_np

        h_dense, meta_d = build_manybody_hamiltonian(1.15, 1.0, 0.25, w_rc, ge_rc, gn_rc, n_ph_max=3, rwa=False)
        h_sparse, meta_s = build_sparse_manybody_hamiltonian(1.15, 1.0, 0.25, w_rc, ge_rc, gn_rc, n_ph_max=3, rwa=False)
        self.assertLess(check_sparse_hermiticity(h_sparse), 1e-14)
        self.assertLess(np.linalg.norm(h_dense - h_sparse.toarray()), 1e-13)

        # Symmetry commutators: Rabi conserves parity only, NOT N_exc
        sym_rabi = verify_symmetry_commutators(h_sparse, meta_s["dim_ph"], meta_s["n_tot_diag"])
        self.assertTrue(sym_rabi["parity_conserved"])
        self.assertFalse(sym_rabi["excitation_number_conserved"])

        # RWA conserves both parity and N_exc
        h_rwa, meta_rwa = build_sparse_manybody_hamiltonian(1.15, 1.0, 0.25, w_rc, ge_rc, gn_rc, n_ph_max=3, rwa=True)
        sym_rwa = verify_symmetry_commutators(h_rwa, meta_rwa["dim_ph"], meta_rwa["n_tot_diag"])
        self.assertTrue(sym_rwa["parity_conserved"])
        self.assertTrue(sym_rwa["excitation_number_conserved"])

        # Matrix-free LinearOperator agrees to machine precision
        linop = ManyBodyLinearOperator(1.15, 1.0, 0.25, w_rc, ge_rc, gn_rc, n_ph_max=3, rwa=False)
        v = rng.normal(size=linop.shape[0]) + 1j * rng.normal(size=linop.shape[0])
        self.assertLess(np.linalg.norm(linop.matvec(v) - h_sparse.dot(v)), 1e-12)

        # Ground state & parity-sector dynamics agree with full sparse
        gs_full = solve_ground_state_sparse(h_sparse, meta_s["dim_ph"], meta_s["n_tot_diag"], 3, use_parity_sector=False)
        gs_par = solve_ground_state_sparse(h_sparse, meta_s["dim_ph"], meta_s["n_tot_diag"], 3, use_parity_sector=True)
        self.assertAlmostEqual(gs_full["e_gs"], gs_par["e_gs"], places=10)

        dyn_full = evolve_quench_sparse(h_sparse, meta_s["dim_ph"], meta_s["n_tot_diag"], 3, t_max=10.0, n_times=21, use_parity_sector=False)
        dyn_par = evolve_quench_sparse(h_sparse, meta_s["dim_ph"], meta_s["n_tot_diag"], 3, t_max=10.0, n_times=21, use_parity_sector=True)
        self.assertEqual(2 * dyn_par["dim_eff"], dyn_full["dim_full"])
        self.assertLess(np.max(np.abs(dyn_full["concurrence"] - dyn_par["concurrence"])), 1e-10)
        self.assertLess(dyn_par["max_trace_error"], 1e-10)

        # RWA sector dynamics match full RWA
        rwa_full = evolve_quench_sparse(h_rwa, meta_rwa["dim_ph"], meta_rwa["n_tot_diag"], 3, t_max=10.0, n_times=21, use_parity_sector=False, rwa=False)
        rwa_sec = evolve_quench_sparse(h_rwa, meta_rwa["dim_ph"], meta_rwa["n_tot_diag"], 3, t_max=10.0, n_times=21, use_parity_sector=False, rwa=True)
        self.assertLess(rwa_sec["dim_eff"], rwa_full["dim_full"] // 2)
        self.assertLess(np.max(np.abs(rwa_full["concurrence"] - rwa_sec["concurrence"])), 1e-10)

    def test_memory_estimate_and_g05c_smoke(self):
        self.assertEqual(fock_dim(4, 3), 35)
        est = estimate_sparse_memory_mb(16, 4, use_parity_sector=True)
        self.assertEqual(est["dim_full"], 4 * fock_dim(16, 4))
        self.assertEqual(est["dim_eff"], est["dim_full"] // 2)
        self.assertGreater(est["h_dense_mb"], est["estimated_total_mb"])

        with open("params.yaml", encoding="utf-8") as fh:
            params = yaml.safe_load(fh)
        res = run_g05c_suite(params["g05c"], profile_override="smoke")
        self.assertEqual(res["profile"], "smoke")
        self.assertEqual(res["solver_benchmark"]["status"], "PASS")
        self.assertTrue(res["open_convergence"]["qutip_crosscheck_all_pass"])


if __name__ == "__main__":
    unittest.main()
