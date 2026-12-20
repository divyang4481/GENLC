"""Lightweight unit tests for G06C-R, G05D-R2, G06B-R2, and G07A modules (no external DFT required)."""
from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np

from genlc.first_principles.nv_defect_analysis import (
    analyze_nv_defect_levels,
    analyze_nv_relaxation_geometry,
    compute_partial_hessian_modes,
)
from genlc.g05dr2 import run_g05dr2_suite, run_scale_aware_precision_criteria
from genlc.g06br2 import _participation_ratio
from genlc.g06cr import run_g06cr_suite
from genlc.g07a import run_g07a_suite


class TestNewWorkstreams(unittest.TestCase):
    def test_nv_defect_level_analyzer_triplet_consistency(self) -> None:
        up_e = np.linspace(0.0, 20.0, 140)
        dn_e = np.linspace(0.0, 20.0, 140)
        # Put clear gap above state 128 (up) and 126 (down)
        up_e[125] = 14.0
        up_e[126] = 15.2
        up_e[127] = 15.21
        up_e[128] = 17.5
        dn_e[125] = 14.5
        dn_e[126] = 16.3
        dn_e[127] = 16.31
        up_o = np.array([1.0] * 128 + [0.0] * 12)
        dn_o = np.array([1.0] * 126 + [0.0] * 14)
        res = analyze_nv_defect_levels(
            {
                "spin_polarized": True,
                "up_eigenvalues_ev": up_e.tolist(),
                "up_occupations": up_o.tolist(),
                "down_eigenvalues_ev": dn_e.tolist(),
                "down_occupations": dn_o.tolist(),
            },
            fermi_up_ev=15.8,
            fermi_down_ev=15.0,
        )
        self.assertTrue(res["available"])
        self.assertTrue(res["charge_and_spin_consistent"])
        self.assertEqual(res["n_occ_up"], 128)
        self.assertEqual(res["n_occ_down"], 126)
        self.assertAlmostEqual(res["e_doublet_splitting_up_mev"], 10.0, places=5)

    def test_nv_relaxation_geometry_outward_breathing(self) -> None:
        cell = np.diag([7.14, 7.14, 7.14])
        vac = np.array([1.0, 1.0, 1.0])
        # Tetrahedral directions around vacancy
        dirs = np.array(
            [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float
        ) / math.sqrt(3.0)
        unrel = vac[None, :] + 1.547 * dirs
        rel = vac[None, :] + 1.65 * dirs
        geom = analyze_nv_relaxation_geometry(
            unrel, rel, cell, ["N", "C", "C", "C"], vac, 0, [1, 2, 3], a0_angstrom=3.573
        )
        self.assertTrue(geom["c3v_symmetry_preserved"])
        self.assertGreater(geom["v_n_shift_pct"], 5.0)
        self.assertGreater(geom["v_c_mean_shift_pct"], 5.0)

    def test_partial_hessian_positive_harmonic_spring(self) -> None:
        # 1D-decoupled 4-atom isotropic Einstein springs k=20 eV/A^2
        k = 20.0
        f0 = np.zeros((4, 3))
        disp = 0.01
        f_disps = {}
        for i in range(4):
            for a in range(3):
                f = np.zeros((4, 3))
                f[i, a] = -k * disp
                f_disps[(i, a)] = f
        out = compute_partial_hessian_modes(f0, f_disps, [0, 1, 2, 3], ["N", "C", "C", "C"], disp)
        self.assertEqual(len(out["frequencies_thz"]), 12)
        self.assertAlmostEqual(out["raw_asymmetry_rel_fro"], 0.0, places=12)
        self.assertTrue(all(freq > 10.0 for freq in out["frequencies_thz"]))

    def test_participation_ratio_bounds(self) -> None:
        n_atoms = 4
        # Delocalized uniform mode vs localized mode on atom 0
        e_deloc = np.ones((3 * n_atoms, 1)) / math.sqrt(3 * n_atoms)
        e_loc = np.zeros((3 * n_atoms, 1))
        e_loc[0, 0] = 1.0
        pr = _participation_ratio(np.hstack([e_deloc, e_loc]), n_atoms)
        self.assertAlmostEqual(pr[0], 1.0, places=10)
        self.assertAlmostEqual(pr[1], 1.0 / n_atoms, places=10)

    def test_scale_aware_precision_criteria(self) -> None:
        res = run_scale_aware_precision_criteria()
        self.assertTrue(res["all_sites_pass"])
        self.assertFalse(res["historical_g06ar_report_modified"])

    def test_g05dr2_smoke_profile(self) -> None:
        res = run_g05dr2_suite({"seed": 42}, profile_override="smoke")
        self.assertEqual(res["milestone"], "G05DR2")
        self.assertEqual(res["scientific_gates"]["G05DR2_1_time_grid_quadrature"]["status"], "PASS")
        self.assertEqual(res["scientific_gates"]["G05DR2_5_scale_aware_precision_criteria"]["status"], "PASS")

    def test_g06cr_smoke_graceful_no_dft(self) -> None:
        res = run_g06cr_suite({}, profile_override="smoke")
        self.assertEqual(res["milestone"], "G06CR")
        self.assertEqual(res["status"], "NOT_RUN")

    def test_g07a_manifest_and_no_leakage(self) -> None:
        # T-AUDIT05 C10: run_g07a_suite rewrites the frozen manifest from raw bytes; restore the committed
        # bytes afterwards so a test run never changes frozen evidence.
        manifest = Path("data/experimental/FREEZE_MANIFEST.json")
        frozen = manifest.read_bytes()
        try:
            res = run_g07a_suite({})
            self.assertEqual(res["milestone"], "G07A")
            self.assertEqual(res["leakage_errors"], [])
            self.assertTrue(manifest.exists())
        finally:
            manifest.write_bytes(frozen)


if __name__ == "__main__":
    unittest.main()
