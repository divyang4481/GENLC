# Antigravity — GENLC

Follow [AGENTS.md](AGENTS.md) as the canonical project contract. At task start read `memory/STATE.md`, `memory/DECISIONS.md`, `memory/EXPERIMENTS.md`, and `research/ROADMAP.md`, plus the relevant spec in `research/experiments/`.

- Project rules live in `.agents/rules/` and project workflows live in `.agents/skills/` (kept in sync with `.claude/` and `.github/` via `scripts/sync_agent_skills.py`).
- Default to CPU execution; do not use remote uploads, paid compute, or `git push`/`merge` without explicit user approval.
- Treat `src/genlc/`, `params.yaml`, `tests/`, and `memory/` as canonical; keep notebooks thin imports of `src/genlc`.
