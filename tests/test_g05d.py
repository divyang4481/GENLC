"""Unit and solver-validation tests for G05D matrix-free Lindblad and MCWF trajectories."""
import unittest

import numpy as np
import qutip as qt
import scipy.sparse as sp

from genlc.g05d import run_g05d_suite
from genlc.matrix_free_solver import (
    MatrixFreeLindbladOperator,
    check_liouvillian_parity_validity,
    evolve_lindblad_matrix_free_krylov,
    evolve_lindblad_matrix_free_rk4,
    evolve_lindblad_matrix_free_rk45,
    evolve_lindblad_sparse_expm,
)
from genlc.quantum_trajectories import run_mcwf_trajectories


class TestG05D(unittest.TestCase):
    def _small_system(self):
        # Simple 2-qubit + 1-mode (dim=8) open Rabi system
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
        sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
        n_op = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
        b = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
        e2 = np.eye(2, dtype=complex)
        h = (
            1.1 * np.kron(np.kron(n_op, e2), e2)
            + 0.9 * np.kron(np.kron(e2, n_op), e2)
            + 0.25 * np.kron(np.kron(sx, sx), e2)
            + 1.0 * np.kron(np.kron(e2, e2), b.conj().T @ b)
            + 0.2 * np.kron(np.kron(sx, e2), b + b.conj().T)
        )
        c_ops = [
            np.sqrt(0.1) * np.kron(np.kron(e2, e2), b),
            np.sqrt(0.02) * np.kron(np.kron(sz, e2), e2),
        ]
        psi0 = np.zeros(8, dtype=complex)
        psi0[6] = 1.0  # |1,1,0>
        return h, c_ops, psi0

    def test_matrix_free_solvers_match_qutip(self):
        h, c_ops, psi0 = self._small_system()
        rho0 = np.outer(psi0, psi0.conj())
        t_max, n_times = 6.0, 13
        times = np.linspace(0.0, t_max, n_times)

        linop = MatrixFreeLindbladOperator(h, c_ops)
        st_sp, l_bytes = evolve_lindblad_sparse_expm(h, c_ops, rho0, t_max, n_times)
        st_rk45 = evolve_lindblad_matrix_free_rk45(linop, rho0, t_max, n_times, rtol=1e-9, atol=1e-11)
        st_rk4 = evolve_lindblad_matrix_free_rk4(linop, rho0, t_max, n_times, n_substeps=16)
        st_arn = evolve_lindblad_matrix_free_krylov(linop, rho0, t_max, n_times, m_krylov=18)

        res_qt = qt.mesolve(qt.Qobj(h), qt.Qobj(rho0), times, [qt.Qobj(c) for c in c_ops], options={"rtol": 1e-9, "atol": 1e-11})
        st_qt = [s.full() for s in res_qt.states]

        for st in (st_sp, st_rk45, st_arn):
            err = max(np.max(np.abs(a - b)) for a, b in zip(st, st_qt))
            self.assertLess(err, 1e-6)
        err_rk4 = max(np.max(np.abs(a - b)) for a, b in zip(st_rk4, st_qt))
        self.assertLess(err_rk4, 1e-4)
        self.assertGreater(l_bytes, 0)

        # Collapse-operator parity check
        parity_vec = np.array([1, -1, -1, 1, -1, 1, 1, -1], dtype=float)
        p_check = check_liouvillian_parity_validity(sp.csr_matrix(h), [sp.csr_matrix(c) for c in c_ops], parity_vec)
        self.assertIn("block_diagonal_rho_closed", p_check)

    def test_mcwf_matches_master_equation_within_ci(self):
        h, c_ops, psi0 = self._small_system()
        rho0 = np.outer(psi0, psi0.conj())
        linop = MatrixFreeLindbladOperator(h, c_ops)
        exact = evolve_lindblad_matrix_free_rk45(linop, rho0, 5.0, 11, rtol=1e-8, atol=1e-10)
        pe_exact = float(np.mean([float(np.real(np.trace(r.reshape(4, 2, 4, 2), axis1=1, axis2=3)[2, 2] + np.trace(r.reshape(4, 2, 4, 2), axis1=1, axis2=3)[3, 3])) for r in exact]))

        mc = run_mcwf_trajectories(h, c_ops, psi0, dim_ph=2, t_max=5.0, n_times=11, n_traj=200, seed=42, n_substeps=10)
        self.assertLess(abs(mc["p_e_time_mean"] - pe_exact), 0.05)
        self.assertLess(mc["max_trace_error"], 1e-10)

    def test_g05d_smoke_profile(self):
        res = run_g05d_suite({}, profile_override="smoke")
        self.assertEqual(res["scientific_gates"]["G05D_1_matrix_free_vs_qutip"]["status"], "PASS")
        self.assertEqual(res["scientific_gates"]["G05D_4_physical_bath_thermodynamics"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
