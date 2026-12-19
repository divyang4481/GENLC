"""Unit tests verifying documentation links, SVGs, Mermaid headers, and BibTeX DOIs."""
import subprocess
import sys
import unittest


class TestDocumentationValidation(unittest.TestCase):
    def test_validate_documentation_script(self):
        proc = subprocess.run(
            [sys.executable, "scripts/validate_documentation.py"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
