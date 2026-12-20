"""Unit tests covering T-G06DR, T-G06ER, T-G06G, T-G06FR, T-G07C, T-G08C, T-G09A, T-G05DR4 & T-ENG03."""
from __future__ import annotations

import numpy as np
import unittest

from genlc.g06dr import parse_gipaw_gtensor_output, parse_gipaw_hyperfine_output
from genlc.g06er import (
    build_c3v_group_ops,
    build_c3v_irrep_projectors,
    decompose_dd_dq_nv_frame,
    verify_rotation_invariance,
)
from genlc.g06g import derive_c3v_spin_phonon_symbolic, verify_detailed_balance_qutip
from genlc.scheduler import HardwareProfile, JobSpec, check_resource_budget, render_slurm_script


class TestG06DRToG09A(unittest.TestCase):
    def test_c3v_projectors_exact_tetrahedron(self) -> None:
        # Ideal C3v 4-atom core (N at origin, 3 C atoms symmetrically around [111])
        cell = np.eye(3) * 10.0
        pos = np.array([
            [0.0, 0.0, 0.0],
            [0.1, 1.9, 1.9],
            [1.9, 0.1, 1.9],
            [1.9, 1.9, 0.1],
        ])
        ops = build_c3v_group_ops(pos, cell, origin_idx=0, tol_a=1e-6)
        self.assertEqual(len(ops), 6)
        proj = build_c3v_irrep_projectors(ops, 4)
        self.assertLess(np.max(np.abs(proj["A1"] + proj["A2"] + proj["E"] - np.eye(12))), 1e-12)
        for name, p in proj.items():
            self.assertLess(np.max(np.abs(p @ p - p)), 1e-12, msg=name)
        # Dimensions: 3 A1, 1 A2, 4 E (trace = 8)
        self.assertAlmostEqual(float(np.trace(proj["A1"])), 3.0, places=12)
        self.assertAlmostEqual(float(np.trace(proj["A2"])), 1.0, places=12)
        self.assertAlmostEqual(float(np.trace(proj["E"])), 8.0, places=12)

    def test_tensor_so3_invariance_and_nv_frame(self) -> None:
        t = np.array([[0.2, -314.0, -313.0], [-314.0, 0.1, -313.5], [-313.0, -313.5, -0.3]])
        chk = verify_rotation_invariance(t, seed=7, n_rot=5)
        self.assertTrue(chk["invariant_verified"])
        dec = decompose_dd_dq_nv_frame(t)
        self.assertLess(dec["selection_rule_ratio_E_over_D"], 0.01)
        self.assertGreater(dec["a1_tensor_fraction"], 0.999)

    def test_sympy_c3v_selection_rules_and_detailed_balance(self) -> None:
        sym = derive_c3v_spin_phonon_symbolic()
        self.assertTrue(sym["all_verified"])
        db = verify_detailed_balance_qutip([0.2, 4.0, 300.0])
        self.assertEqual(db["status"], "PASS")
        self.assertLess(db["max_liouvillian_gibbs_norm"], 1e-10)
        self.assertLess(db["max_steadystate_trace_dist"], 1e-10)

    def test_gipaw_parsers_handle_clean_and_empty_outputs(self) -> None:
        sample_g = """
        Delta g total (ppm):
           10.00   0.00   0.00
            0.00  20.00   0.00
            0.00   0.00  30.00
        JOB DONE.
        """
        pg = parse_gipaw_gtensor_output(sample_g)
        self.assertEqual(pg["status"], "PASS")
        self.assertAlmostEqual(pg["g_iso"], 2.00231930436256 + 20e-6, places=10)
        phf = parse_gipaw_hyperfine_output("JOB DONE.\n")
        self.assertTrue(phf["job_done"])

    def test_scheduler_budget_guard_and_slurm_render(self) -> None:
        hw = HardwareProfile(
            name="test_ws", cpu_count_logical=16, ram_total_gb=28.0, ram_available_gb=20.0,
            disk_free_gb=100.0, cuda_available=True, cuda_device_name="RTX 4050", cuda_vram_gb=6.0,
            platform_str="win", wsl_memory_cap_gb=8.0, wsl_vcpu_cap=4,
        )
        ok_job = JobSpec(job_id="small_qe", backend="wsl2_qe", est_ram_gb=3.0)
        big_job = JobSpec(job_id="huge_qe", backend="wsl2_qe", est_ram_gb=12.0)
        self.assertTrue(check_resource_budget(ok_job, hw=hw)["admissible"])
        self.assertFalse(check_resource_budget(big_job, hw=hw)["admissible"])
        self.assertEqual(check_resource_budget(big_job, hw=hw)["status"], "RESOURCE_LIMITED")
        slurm = render_slurm_script("nv_hessian", "pw.x < scf.in", ntasks=32, mem_gb=128)
        self.assertIn("#SBATCH --ntasks=32", slurm)
        self.assertIn("pw.x < scf.in", slurm)


if __name__ == "__main__":
    unittest.main()
