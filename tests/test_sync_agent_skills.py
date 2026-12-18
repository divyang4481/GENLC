"""Verify cross-platform synchronization of Claude, Antigravity, and Copilot customizations."""
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from sync_agent_skills import sync_files  # noqa: E402


class TestSyncAgentSkills(unittest.TestCase):
    def test_agent_customizations_in_sync(self) -> None:
        drifted = sync_files(REPO_ROOT, check=True)
        self.assertEqual(drifted, [], f"Out-of-sync agent files: {drifted}")

    def test_antigravity_entry_files_exist(self) -> None:
        self.assertTrue((REPO_ROOT / "GEMINI.md").is_file())
        self.assertTrue((REPO_ROOT / ".agents" / "rules" / "physics.md").is_file())
        self.assertTrue((REPO_ROOT / ".agents" / "rules" / "reproducibility.md").is_file())
        for skill in (
            "plan-experiment",
            "run-experiment",
            "review-physics",
            "update-memory",
            "literature-review",
            "status",
            "convergence-testing",
            "solver-validation",
            "statistical-review",
            "experiment-reproducibility",
        ):
            self.assertTrue((REPO_ROOT / ".agents" / "skills" / skill / "SKILL.md").is_file())
        for agent in (
            "physics-researcher",
            "reproducibility-reviewer",
            "research-librarian",
            "simulation-engineer",
        ):
            self.assertTrue((REPO_ROOT / ".agents" / "agents" / f"{agent}.md").is_file())
            self.assertTrue((REPO_ROOT / ".github" / "agents" / f"{agent}.agent.md").is_file())


if __name__ == "__main__":
    unittest.main()
