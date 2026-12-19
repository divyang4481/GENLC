"""Lightweight unit tests for G06C NV- defect geometry and QE input writer."""
import tempfile
import unittest
from pathlib import Path

from genlc.first_principles.nv_defect import (
    build_and_verify_nv_defect_supercell,
    parse_qe_spin_polarized_output,
    write_qe_nv_input,
)


class TestG06C(unittest.TestCase):
    def test_nv_defect_63_atom_c3v_geometry(self):
        res = build_and_verify_nv_defect_supercell(a0_angstrom=3.5732, repeats=(2, 2, 2))
        self.assertEqual(res["pristine"]["n_atoms"], 64)
        self.assertEqual(res["nv_defect"]["n_atoms"], 63)
        self.assertEqual(res["nv_defect"]["n_carbon"], 62)
        self.assertEqual(res["nv_defect"]["n_nitrogen"], 1)
        self.assertTrue(res["nv_defect"]["c3v_geometry_verified"])
        for ang in res["nv_defect"]["nv_c_bond_angles_deg"]:
            self.assertAlmostEqual(ang, 109.47122063, places=3)

    def test_qe_nv_input_and_parser(self):
        res = build_and_verify_nv_defect_supercell(a0_angstrom=3.567, repeats=(2, 2, 2))
        with tempfile.TemporaryDirectory() as td:
            p = write_qe_nv_input(Path(td) / "nv.in", res["_struct_nv"], "./pseudos", tot_charge=-1.0, nspin=2, tot_magnetization=2.0)
            txt = p.read_text(encoding="utf-8")
            self.assertIn("tot_charge = -1.00", txt)
            self.assertIn("nspin = 2", txt)
            self.assertIn("tot_magnetization = 2.00", txt)
            self.assertIn("ntyp = 2", txt)
            out_p = Path(td) / "nv.out"
            out_p.write_text(
                "!    total energy              =    -1100.12345678 Ry\n"
                "     total magnetization       =     2.00 Bohr mag/cell\n"
                "     absolute magnetization    =     2.35 Bohr mag/cell\n"
                "     the Fermi energy is    14.2345 ev\n"
                "   JOB DONE.\n",
                encoding="utf-8",
            )
            parsed = parse_qe_spin_polarized_output(out_p, n_atoms=63)
            self.assertTrue(parsed["job_done"])
            self.assertAlmostEqual(parsed["total_magnetization_mu_b"], 2.0)
            self.assertAlmostEqual(parsed["fermi_energy_ev"], 14.2345)


if __name__ == "__main__":
    unittest.main()
