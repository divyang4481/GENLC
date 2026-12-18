# Agent workflow
One canonical policy: AGENTS.md. Tool-specific files load or point to it. Shared memory is Git-tracked (not automatic synchronization of personal Claude/Copilot conversations).
1. Read policy and memory; select experiment spec.
2. Plan controls and acceptance criteria.
3. Implement package and tests, run actual experiment, inspect metrics.
4. Review physics and provenance using a separate agent persona if available.
5. Update evidence ledger and state; human reviews changes before Git push.
Claude Code skills are callable as /plan-experiment, /run-experiment, /review-physics and /update-memory; /status is a separate custom command. Copilot prompts with corresponding names are available on supported surfaces. Copilot can discover project skills from .claude/skills. Do not define duplicate skill names.
Agent clients vary; verify discovery in your installed client. This repo does not install or authenticate agents.
