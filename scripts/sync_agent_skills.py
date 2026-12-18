"""Synchronize GENLC rules, skills, prompts, and agents across Claude Code, Antigravity, and Copilot.

Canonical sources live under `.claude/`:
- `.claude/rules/*.md` -> `.agents/rules/*.md`
- `.claude/skills/<name>/SKILL.md` -> `.agents/skills/<name>/SKILL.md` and `.github/prompts/<name>.prompt.md`
- `.claude/commands/<name>.md` -> `.agents/skills/<name>/SKILL.md` (when no matching skill exists)
- `.claude/agents/<name>.md` -> `.agents/agents/<name>.md` and `.github/agents/<name>.agent.md`
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n?(.*)$", text, flags=re.DOTALL)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip()] = val.strip()
    return meta, match.group(2)


def _render_copilot_prompt(name: str, description: str) -> str:
    return (
        "---\n"
        f"description: {description}\n"
        "---\n"
        f"Read AGENTS.md and .claude/skills/{name}/SKILL.md. Follow that workflow for the requested GENLC task.\n"
    )


def _render_command_skill(name: str, body: str) -> str:
    desc = "Summarize current research status" if name == "status" else f"Execute GENLC {name} workflow"
    clean_body = body.strip() + "\n"
    return f"---\nname: {name}\ndescription: {desc}\n---\n{clean_body}"


def build_expected_files(root: Path = REPO_ROOT) -> dict[Path, str]:
    """Compute the expected relative-to-root file contents for Antigravity and Copilot targets."""
    claude_dir = root / ".claude"
    expected: dict[Path, str] = {}

    for rule_path in sorted((claude_dir / "rules").glob("*.md")):
        content = rule_path.read_text(encoding="utf-8")
        expected[root / ".agents" / "rules" / rule_path.name] = content

    skill_names: set[str] = set()
    for skill_file in sorted((claude_dir / "skills").glob("*/SKILL.md")):
        name = skill_file.parent.name
        skill_names.add(name)
        content = skill_file.read_text(encoding="utf-8")
        meta, _ = _parse_frontmatter(content)
        desc = meta.get("description", f"Run GENLC {name} workflow")
        expected[root / ".agents" / "skills" / name / "SKILL.md"] = content
        expected[root / ".github" / "prompts" / f"{name}.prompt.md"] = _render_copilot_prompt(name, desc)

    commands_dir = claude_dir / "commands"
    if commands_dir.is_dir():
        for cmd_file in sorted(commands_dir.glob("*.md")):
            name = cmd_file.stem
            if name in skill_names:
                continue
            content = cmd_file.read_text(encoding="utf-8")
            _, body = _parse_frontmatter(content)
            expected[root / ".agents" / "skills" / name / "SKILL.md"] = _render_command_skill(name, body)

    agents_dir = claude_dir / "agents"
    if agents_dir.is_dir():
        for agent_file in sorted(agents_dir.glob("*.md")):
            agent_text = agent_file.read_text(encoding="utf-8")
            expected[root / ".agents" / "agents" / agent_file.name] = agent_text
            expected[root / ".github" / "agents" / f"{agent_file.stem}.agent.md"] = agent_text

    return expected


def sync_files(root: Path = REPO_ROOT, check: bool = False) -> list[Path]:
    """Sync generated files or, when check=True, return a list of out-of-sync target paths."""
    expected = build_expected_files(root)
    drifted: list[Path] = []
    for target, content in expected.items():
        current = target.read_text(encoding="utf-8") if target.exists() else None
        if current != content:
            drifted.append(target)
            if not check:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8", newline="\n")
    return drifted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if any generated file is missing or stale.")
    args = parser.parse_args(argv)
    drifted = sync_files(REPO_ROOT, check=args.check)
    if args.check:
        if drifted:
            for path in drifted:
                print(f"OUT OF SYNC: {path.relative_to(REPO_ROOT)}", file=sys.stderr)
            return 1
        print("All agent rules, skills, prompts, and agents are in sync.")
        return 0
    print(f"Synchronized {len(drifted)} updated file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
