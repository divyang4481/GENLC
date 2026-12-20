"""Unit tests for T-AUDIT05, T-G08D, T-G06DR2/G06H, T-G06FR2, T-G05DR5, T-Q01..Q03 and T-G10A helpers.

Fast checks only (no PyCCE, no DFT, no long GKSL runs): invariants, exact limits and bookkeeping.
"""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from genlc.audit05 import diamond_bath_sites, scan_report_interfaces
from genlc.g06fr2 import combined_t2, rate_added_t2
from genlc.g06h import symmetrized_core_modes
from genlc.g08d import _bath_positions, _site_cloud
from genlc.g10a import NAT, diamond_sites, sic_sites
from genlc.gipaw_normalization import scale_gipaw_hyperfine
from genlc.qe_campaign import parse_wall_seconds
from genlc.quantum_gates import avg_gate_fidelity, ideal_cnot_nuclear_control, sync_condition_crosstalk
from genlc.quantum_register import R_NV_FROM_CRYST, nuclear_frequencies, point_dipole_tensor_hz
from genlc.quantum_storage import _coh_curve, exact_reset_channel, mc_memory_coherence, n_resets_1e


class TestAudit05AndG08D(unittest.TestCase):
    def test_nv_rotation_maps_111_to_z(self) -> None:
        self.assertLess(np.max(np.abs(R_NV_FROM_CRYST @ R_NV_FROM_CRYST.T - np.eye(3))), 1e-12)
        z = R_NV_FROM_CRYST @ (np.ones(3) / math.sqrt(3))
        self.assertLess(np.max(np.abs(z - np.array([0, 0, 1]))), 1e-12)

    def test_site_cloud_is_rotated_lattice(self) -> None:
        pts = _site_cloud(12.0)
        self.assertEqual(len(pts), len(diamond_bath_sites(12.0, 2.2, 3.567)))
        d = np.linalg.norm(pts, axis=1)
        self.assertTrue(np.all((d > 2.2) & (d <= 12.0 + 1e-9)))

    def test_exact_count_geometry_arms(self) -> None:
        sites = _site_cloud(20.0)
        arms = _bath_positions(0.011, 20.0, np.random.default_rng(3), sites, [10.0])
        n = int(round(0.011 * len(sites)))
        self.assertEqual(len(arms["uniform"]), n)
        self.assertEqual(len(arms["R10"]), n)
        self.assertEqual(len(set(arms["R10"].tolist())), n)
        self.assertTrue(np.all(np.linalg.norm(sites[arms["R10"]], axis=1) >= 10.0))

    def test_report_interface_scan_runs(self) -> None:
        res = scan_report_interfaces()
        self.assertGreater(res["n_chains_checked"], 0)
        self.assertEqual(res["n_unresolved"], len(res["unresolved"]))


class TestHyperfineAndDFT(unittest.TestCase):
    def test_gipaw_scaling_half_for_s1(self) -> None:
        parsed = {"fermi_contact": {1: {"a_iso_mhz": -4.0, "bare_mhz": 2.0}},
                  "dipolar_tensors": {1: {"tensor_mhz": [[2.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]], "principal_values_mhz": [-1.0, -1.0, 2.0]}}}
        out = scale_gipaw_hyperfine(parsed, spin_s=1.0)
        self.assertAlmostEqual(out["fermi_contact"]["1"]["a_iso_mhz"], -2.0)
        self.assertAlmostEqual(out["dipolar_tensors"]["1"]["tensor_mhz"][0][0], 1.0)

    def test_symmetrized_modes_orthonormal(self) -> None:
        modes = symmetrized_core_modes()["modes"]
        vecs = np.array([m["eigenvector"] for m in modes.values()], dtype=float)
        self.assertLess(np.max(np.abs(vecs @ vecs.T - np.eye(12))), 1e-8)
        for m in modes.values():
            self.assertGreater(m["irrep_weights"][m["dominant_irrep"]], 0.99)

    def test_gtensor_parser_qe_gipaw_76_label(self) -> None:
        from genlc.g06dr import parse_gipaw_gtensor_output
        txt = ("     Delta_g total (SOO a la Paratec): ----------\n"
               "           256.99         -0.02          0.38\n"
               "             0.05       4318.84          0.49\n"
               "             0.07         -0.60      99436.81\n JOB DONE.\n")
        out = parse_gipaw_gtensor_output(txt)
        self.assertEqual(out["status"], "PASS")
        self.assertAlmostEqual(max(out["delta_g_principal_ppm"]), 99436.81, delta=0.1)

    def test_parse_wall_seconds(self) -> None:
        txt = "     PWSCF        :   3m58.21s CPU   4m 1.50s WALL\n"
        val = parse_wall_seconds(txt, "PWSCF")
        self.assertIsNotNone(val)
        self.assertAlmostEqual(float(val), 241.5, places=1)


class TestCoherencePrediction(unittest.TestCase):
    def test_combined_t2_limits(self) -> None:
        self.assertAlmostEqual(combined_t2(1.0, 2.0, t1_ms=1e9), 1.0, places=6)
        # Exponential decay (n=1): exact combination equals rate addition
        self.assertAlmostEqual(combined_t2(1.0, 1.0, t1_ms=3.0), rate_added_t2(1.0, t1_ms=3.0), places=9)
        self.assertLess(combined_t2(2.0, 3.0, t1_ms=3.0), 2.0)


class TestQuantumRegister(unittest.TestCase):
    def test_nuclear_frequency_limits(self) -> None:
        a = np.zeros((3, 3))
        f = nuclear_frequencies(a, 0.05)
        self.assertAlmostEqual(f["omega0_hz"], f["omega1_hz"], places=6)

    def test_point_dipole_traceless_symmetric(self) -> None:
        t = point_dipole_tensor_hz(np.array([3.0, 1.0, 2.0]))
        self.assertLess(abs(np.trace(t)), 1e-6 * np.max(np.abs(t)))
        self.assertLess(np.max(np.abs(t - t.T)), 1e-9)

    def test_cnot_self_fidelity_and_sync(self) -> None:
        u = ideal_cnot_nuclear_control()
        self.assertAlmostEqual(avg_gate_fidelity(u.conj().T @ u), 1.0, places=12)
        self.assertLess(sync_condition_crosstalk(9.3e6, 2), 1e-12)


class TestQuantumStorage(unittest.TestCase):
    def test_phase_only_formula_limit(self) -> None:
        self.assertEqual(n_resets_1e(0.0, 1e-6), float("inf"))
        self.assertAlmostEqual(n_resets_1e(1e3, 1e-6), 2.0 / math.log1p((2 * math.pi * 1e-3) ** 2), places=6)

    def test_exact_channel_trace_preserving_and_mc(self) -> None:
        a = np.array([[0, 0, 2e4], [0, 0, 0], [2e4, 0, 5e4]], dtype=float)
        s = exact_reset_channel(a, 0.05, 1e-6)
        # trace preservation in row-major vec of a 2x2: rows 0 and 3 carry the diagonal
        tr = np.array([1, 0, 0, 1], dtype=complex)
        self.assertLess(np.max(np.abs(tr @ s - tr)), 1e-10)
        exact = float(_coh_curve(s, np.array([10.0]))[0])
        mc = mc_memory_coherence(a, 0.05, 1e-6, 10, 1500, np.random.default_rng(1))
        self.assertLess(abs(exact - mc), 0.05)


class TestG10A(unittest.TestCase):
    def test_sic_density_and_exclusion(self) -> None:
        s = sic_sites(15.0)
        n_si, n_c = len(s["Si"]), len(s["C"])
        self.assertLess(abs(n_si - n_c) / n_si, 0.05)
        vol = 4 / 3 * math.pi * 15.0 ** 3
        # 4H-SiC: 8 atoms per hexagonal cell of volume sqrt(3)/2 a^2 c (~82.2 A^3) -> ~0.0487 Si/A^3
        self.assertLess(abs(n_si / vol / (4 / (math.sqrt(3) / 2 * 3.073 ** 2 * 10.053)) - 1), 0.10)
        for arr in s.values():
            self.assertTrue(np.all(np.linalg.norm(arr, axis=1) > 2.2))
        self.assertGreater(NAT["29Si"], NAT["13C_sic"])

    def test_diamond_sites_nv_frame(self) -> None:
        self.assertEqual(len(diamond_sites(12.0)), len(_site_cloud(12.0)))


if __name__ == "__main__":
    unittest.main()
