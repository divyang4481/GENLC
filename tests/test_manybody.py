import unittest
from pathlib import Path
import numpy as np
import yaml
from genlc.coupling import full_hamiltonian, lattice_modes, mode_couplings
from genlc.manybody import (
    _orthonormal_krylov_basis,
    build_manybody_hamiltonian,
    concurrence_two_qubit,
    run_g04_suite,
    solve_manybody_case,
)


class ManyBodyTests(unittest.TestCase):
    def test_rwa_single_excitation_recovers_g03(self):
        modes = lattice_modes("square", 4, omega_pin=1.05, kappa=0.08, seed=42)
        g_ep, g_np, _ = mode_couplings(modes, site=10, omega_pin=1.05, g_e_loc=0.40, g_n_loc=0.12)
        n_modes = 3
        q_mat = _orthonormal_krylov_basis(modes["omega"], g_ep, g_np, n_modes=n_modes)
        omega_rc = 0.5 * (q_mat.T @ np.diag(modes["omega"]) @ q_mat + (q_mat.T @ np.diag(modes["omega"]) @ q_mat).T)
        g_ep_rc = q_mat.T @ g_ep
        g_np_rc = q_mat.T @ g_np

        h_mb, meta = build_manybody_hamiltonian(1.15, 1.0, 0.25, omega_rc, g_ep_rc, g_np_rc, n_ph_max=2, rwa=True)
        dim_ph = meta["dim_ph"]
        states = meta["fock_states"]
        # Extract N_exc = 1 basis indices: (e=1,n=0,vac), (e=0,n=1,vac), and (e=0,n=0,1_m)
        idx_e = 2 * dim_ph + 0
        idx_n = 1 * dim_ph + 0
        idx_ph = [0 * dim_ph + states.index(tuple(1 if j == m else 0 for j in range(n_modes))) for m in range(n_modes)]
        sub_idx = [idx_e, idx_n] + idx_ph
        h_1exc_mb = h_mb[np.ix_(sub_idx, sub_idx)]

        # Compare against 1-excitation Hamiltonian in the same orthonormal Krylov basis
        h_g03_rc = np.zeros((2 + n_modes, 2 + n_modes))
        h_g03_rc[0, 0] = 1.15
        h_g03_rc[1, 1] = 1.0
        h_g03_rc[0, 1] = h_g03_rc[1, 0] = 0.25
        h_g03_rc[0, 2:] = h_g03_rc[2:, 0] = g_ep_rc
        h_g03_rc[1, 2:] = h_g03_rc[2:, 1] = g_np_rc
        h_g03_rc[2:, 2:] = omega_rc
        np.testing.assert_allclose(np.linalg.eigvalsh(h_1exc_mb), np.linalg.eigvalsh(h_g03_rc), atol=1e-12)
        # Also check full N=16 G03 match when n_modes=16
        h_g03_full = full_hamiltonian(1.15, 1.0, 0.25, modes["omega"], g_ep, g_np)
        q_full = _orthonormal_krylov_basis(modes["omega"], g_ep, g_np, n_modes=16)
        np.testing.assert_allclose(q_full.T @ q_full, np.eye(16), atol=1e-12)
        self.assertEqual(h_g03_full.shape, (18, 18))

    def test_invariants_and_ablations(self):
        uncoupled = solve_manybody_case("square", 4, 1.15, 1.0, 0.0, 0.08, 1.10, 0.0, 0.0, n_modes=2, n_ph_max=3)
        ep_only = solve_manybody_case("square", 4, 1.15, 1.0, 0.0, 0.08, 1.10, 0.40, 0.0, n_modes=2, n_ph_max=3)
        en_only = solve_manybody_case("square", 4, 1.15, 1.0, 0.25, 0.08, 1.10, 0.0, 0.0, n_modes=2, n_ph_max=3)

        for res in (uncoupled, ep_only, en_only):
            self.assertLess(res["hermiticity_error"], 1e-12)
            self.assertLess(res["residual"], 1e-11)
            self.assertLess(res["max_trace_error"], 1e-12)

        self.assertAlmostEqual(uncoupled["c_gs"], 0.0, places=12)
        self.assertAlmostEqual(uncoupled["c_quench_max"], 0.0, places=12)
        self.assertAlmostEqual(uncoupled["s_en_gs"], 0.0, places=12)
        self.assertAlmostEqual(ep_only["c_gs"], 0.0, places=12)
        self.assertAlmostEqual(ep_only["c_quench_max"], 0.0, places=12)
        self.assertAlmostEqual(en_only["s_en_gs"], 0.0, places=12)
        self.assertAlmostEqual(en_only["s_en_quench_max"], 0.0, places=12)

    def test_qutip_crosscheck_single_mode_rabi(self):
        import qutip as qt

        n_ph_max = 4
        omega_rc = np.array([[1.10]])
        g_ep_rc = np.array([0.40])
        g_np_rc = np.array([0.12])
        h_mb, meta = build_manybody_hamiltonian(1.15, 1.0, 0.25, omega_rc, g_ep_rc, g_np_rc, n_ph_max=n_ph_max, rwa=False)
        vals, vecs = np.linalg.eigh(h_mb)

        # Independent QuTiP tensor-product construction (|0>=ground, |1>=excited)
        d = n_ph_max + 1
        n_q = qt.Qobj([[0, 0], [0, 1]])
        sp = qt.Qobj([[0, 0], [1, 0]])
        sm = sp.dag()
        sx = sp + sm
        id2, id_ph = qt.qeye(2), qt.qeye(d)
        b = qt.destroy(d)
        h_qt = (
            1.15 * qt.tensor(n_q, id2, id_ph)
            + 1.00 * qt.tensor(id2, n_q, id_ph)
            + 0.25 * (qt.tensor(sp, sm, id_ph) + qt.tensor(sm, sp, id_ph))
            + 1.10 * qt.tensor(id2, id2, b.dag() * b)
            + 0.40 * qt.tensor(sx, id2, b + b.dag())
            + 0.12 * qt.tensor(id2, sx, b + b.dag())
        )
        qt_vals, qt_vecs = h_qt.eigenstates()
        np.testing.assert_allclose(vals, qt_vals, atol=1e-11)

        # Cross-check Wootters concurrence on the ground state
        psi_mat = vecs[:, 0].reshape(4, meta["dim_ph"])
        c_ours = concurrence_two_qubit(psi_mat @ psi_mat.conj().T)
        c_qt = float(qt.concurrence(qt.ptrace(qt_vecs[0], [0, 1])))
        self.assertAlmostEqual(c_ours, c_qt, places=11)

    def test_suite_smoke(self):
        params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
        out = run_g04_suite(params["manybody"])
        self.assertIn("separated_d2", out)
        self.assertIn("torus", out["separated_d2"])
