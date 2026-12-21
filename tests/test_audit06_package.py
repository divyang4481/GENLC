"""Unit tests for the AUDIT06 -> DOC05 package (resources, guards, DVC closure, G08E freeze, G06HR symmetry,
G06I telegraph model, G05DR6 bookkeeping, Q04 controllability, Q05 register, G09B and ENG04 checks).

Fast checks only: no PyCCE ensembles, no DFT, no long GKSL runs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from genlc.audit06 import check_gtensor_not_predictive
from genlc.dvc_deps import module_closure
from genlc.eng04 import NEW_STAGES, check_checkpoints, check_dvc_deps
from genlc.g05dr6 import error_budget, seed_cache, two_step
from genlc.g06hr import op_matrix
from genlc.g06i import axis_tilt, direct_rates, telegraph_flip_mc
from genlc.g08e import verify_freeze
from genlc.g09b import FORBIDDEN, PROPOSALS, readiness
from genlc.guards import assert_no_gtensor
from genlc.q04 import lie_closure_dimension
from genlc.qpu import default_register, qutip_crosscheck
from genlc.resources import FingerprintedCheckpoint, ResourceGuard, fingerprint

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)
I2 = np.eye(2, dtype=complex)


class TestResourcesAndGuards(unittest.TestCase):
    def test_fingerprint_is_order_and_type_invariant(self) -> None:
        self.assertEqual(fingerprint({"a": 1, "b": [1.0, 2.0]}), fingerprint({"b": np.array([1.0, 2.0]), "a": np.int64(1)}))
        self.assertNotEqual(fingerprint({"a": 1}), fingerprint({"a": 2}))

    def test_checkpoint_ignores_records_with_other_settings(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ck.jsonl"
            FingerprintedCheckpoint(p, {"n": 1}).put(0, {"x": 1.0})
            ck2 = FingerprintedCheckpoint(p, {"n": 2})
            self.assertIsNone(ck2.get(0))
            self.assertEqual(ck2.info()["n_stale_ignored"], 1)
            self.assertEqual(FingerprintedCheckpoint(p, {"n": 1}).get(0)["x"], 1.0)

    def test_resource_guard_deadline(self) -> None:
        self.assertIsNotNone(ResourceGuard(max_runtime_s=-1.0, min_free_mb=0.0).check())

    def test_gtensor_guard_rejects_nested_keys(self) -> None:
        with self.assertRaises(ValueError):
            assert_no_gtensor({"model": {"layers": [{"Delta_G_ppm": 1.0}]}})
        assert_no_gtensor({"g_e": 2.0028})

    def test_gtensor_static_scan_passes(self) -> None:
        self.assertEqual(check_gtensor_not_predictive()["status"], "PASS")


class TestDvcClosure(unittest.TestCase):
    def test_closure_contains_module_and_imports(self) -> None:
        c = module_closure("genlc.g08e")
        self.assertIn("src/genlc/g08e.py", c)
        self.assertIn("src/genlc/g08d.py", c)
        self.assertIn("src/genlc/resources.py", c)

    def test_new_stages_declare_closure(self) -> None:
        r = check_dvc_deps()
        self.assertEqual(r["absent_from_dvc_yaml"], [])
        for name, row in r["stages"].items():
            self.assertEqual(row["missing"], [], name)
            self.assertFalse(row["broad"], name)
        self.assertEqual(set(NEW_STAGES), set(r["stages"]))

    def test_checkpoints_fingerprinted_if_present(self) -> None:
        r = check_checkpoints()
        self.assertIn(r["status"], ("PASS", "NOT_RUN"))


class TestG08EFreeze(unittest.TestCase):
    def test_preregistration_freeze_matches_code(self) -> None:
        self.assertEqual(verify_freeze()["status"], "PASS")


class TestG06HRSymmetry(unittest.TestCase):
    def test_op_matrix_orthogonal_and_cyclic(self) -> None:
        c3 = {"R": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float), "atom_perm": [0, 2, 3, 1]}
        g = op_matrix(c3)
        self.assertLess(np.max(np.abs(g @ g.T - np.eye(12))), 1e-12)
        self.assertLess(np.max(np.abs(np.linalg.matrix_power(g, 3) - np.eye(12))), 1e-12)


class TestG06I(unittest.TestCase):
    def test_detailed_balance(self) -> None:
        r = direct_rates(1e3, 1e-12, 2.87e9, 300.0)
        self.assertAlmostEqual(r["ratio_up_down"], r["boltzmann"], places=12)

    def test_telegraph_flip_matches_sin2_over_2(self) -> None:
        a_par, a_perp, f_l = 50e3, 30e3, 100e3
        th = axis_tilt(a_par, a_perp, f_l)
        mc = telegraph_flip_mc(a_par, a_perp, f_l, 3000, 7)["flip_prob_per_visit_mc"]
        # exact per-visit average with randomized phases: sin^2(th)/2 (Bloch-vector projection, two rotations)
        self.assertLess(abs(mc - math.sin(th) ** 2 / 2) / (math.sin(th) ** 2 / 2), 0.08)


class TestG05DR6Bookkeeping(unittest.TestCase):
    def test_two_step_geometric_tail(self) -> None:
        r = two_step(1.0, 1.004, 1.005)
        self.assertEqual(r["status"], "PASS")
        self.assertAlmostEqual(r["ratio"], 0.25, places=9)
        self.assertAlmostEqual(r["geometric_tail_bound"], 0.001 * 0.25 / 0.75, places=12)

    def test_error_budget_mixed_term(self) -> None:
        p = {"5,4": 0.28, "6,4": 0.281, "7,4": 0.2812, "5,5": 0.2805, "5,6": 0.2806, "6,5": 0.2816}
        b = error_budget(p)
        self.assertAlmostEqual(b["mixed_interaction"], 0.2816 - 0.281 - 0.2805 + 0.28, places=12)

    def test_seed_cache_copies_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "a", Path(d) / "b"
            src.mkdir()
            (src / "p.json").write_text("{}", encoding="utf-8")
            self.assertEqual(seed_cache(src, dst), ["p.json"])
            self.assertEqual(seed_cache(src, dst), [])


class TestQ04Q05(unittest.TestCase):
    def test_lie_closure_dimensions(self) -> None:
        loc = [np.kron(X, I2), np.kron(Y, I2), np.kron(I2, X), np.kron(I2, Y)]
        self.assertEqual(lie_closure_dimension([1j * g for g in loc]), 6)
        self.assertEqual(lie_closure_dimension([1j * g for g in loc + [np.kron(Z, Z)]]), 15)

    def test_register_matches_qutip(self) -> None:
        reg = default_register(n_nuc=1)
        xc = qutip_crosscheck(reg, 2e-6)
        self.assertLess(max(xc.values()), 1e-6)


class TestG09B(unittest.TestCase):
    def test_forbidden_claims_detected(self) -> None:
        self.assertIsNotNone(FORBIDDEN.search("a novel material for sensing"))
        self.assertIsNone(FORBIDDEN.search("depleted core in 1.1% diamond"))

    def test_proposals_are_falsifiable_and_bounded(self) -> None:
        for p in PROPOSALS:
            self.assertTrue(p["falsification"] and p["not_claimed"], p["id"])
            for k in ("title", "mechanism", "prediction"):
                self.assertIsNone(FORBIDDEN.search(p[k]), p["id"])

    def test_readiness_rule(self) -> None:
        p = {"evidence_class": "SYNTHETIC"}
        self.assertEqual(readiness(p, ["PASS"], []), "READY_FOR_EXPERIMENT_DESIGN")
        self.assertEqual(readiness(p, ["PASS"], ["FAIL"]), "NEEDS_MODEL_WORK")
        self.assertEqual(readiness(p, [None], []), "UNTRACEABLE")

    def test_reports_valid_json_if_present(self) -> None:
        for name in ("g09b_engineering_proposals", "q04_universal_gates", "q05_qpu_register"):
            p = Path("reports") / f"{name}.json"
            if p.exists():
                self.assertIn("scientific_gates", json.loads(p.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
