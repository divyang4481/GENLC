"""Verify consistency between README.md and tracked experimental JSON reports."""
from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestReportConsistency(unittest.TestCase):
    def test_all_reports_valid_json(self) -> None:
        reports = sorted((REPO_ROOT / "reports").glob("*.json"))
        self.assertGreaterEqual(len(reports), 10)
        for rp in reports:
            data = json.loads(rp.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict, f"{rp.name} root must be object")

    def test_readme_referenced_reports_exist(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        for m in re.finditer(r"reports/([a-zA-Z0-9_.-]+\.json)", readme):
            self.assertTrue((REPO_ROOT / "reports" / m.group(1)).exists(), f"Missing reports/{m.group(1)}")

    def test_historical_g06ar_and_g05d_untouched_gates(self) -> None:
        g05dr = json.loads((REPO_ROOT / "reports" / "g05dr_joint_convergence.json").read_text(encoding="utf-8"))
        self.assertEqual(g05dr["scientific_gates"]["G05DR_3_joint_mode_cutoff_convergence"]["status"], "UNRESOLVED")
        g06br = json.loads((REPO_ROOT / "reports" / "g06br_convergence.json").read_text(encoding="utf-8"))
        self.assertEqual(g06br["status"], "PASS")
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("UNRESOLVED", readme)
        self.assertIn("1291.46", readme)

    def test_experimental_freeze_manifest_clean(self) -> None:
        manifest_path = REPO_ROOT / "data" / "experimental" / "FREEZE_MANIFEST.json"
        if manifest_path.exists():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(m.get("leakage_errors", []), [])


if __name__ == "__main__":
    unittest.main()
