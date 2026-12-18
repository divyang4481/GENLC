# GENLC — Geometric Electron–Nucleus–Lattice Coupling
GHQM is the working hypothesis: geometry-dependent collective electron-spin, nuclear-spin and phonon states. This repository studies nonradioactive systems and abstract effective models only. It does not claim a new material, nuclear energy source or access to nuclear binding energy.

## Start here
Read AGENTS.md, memory/STATE.md and research/ROADMAP.md.

### Setup (Python 3.11–3.12; CPU baseline)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python -m genlc.run --params params.yaml --stage all
```
Linux/macOS: activate with `source .venv/bin/activate`.
Use the direct runner to reproduce without DVC. Outputs are synthetic model results, not material measurements.

### DVC
After extracting the starter, initialize Git if needed, then:
```sh
git init
dvc init
dvc repro
dvc metrics show
git add .
git commit -m "Initialize GENLC research platform"
```
Configure a remote separately, e.g. local filesystem storage outside the repository:
```sh
dvc remote add -d research-store /path/to/dvc-storage
dvc push
```
Windows example: use "D:/genlc-dvc-storage". For cloud storage install the relevant DVC extra and configure credentials outside Git. Commit dvc.yaml, params.yaml, generated dvc.lock and .dvc/config (no credentials); never commit .dvc/cache. See docs/reproducibility.md.

### Notebooks
Run `jupyter lab` from the repo root; select the environment as kernel. Notebook 01 calls the package and Notebook 02 analyzes the effective hybrid model. Notebooks are exploration/presentation; package code and tests are canonical.

## Agents
- Claude Code: root CLAUDE.md, .claude/agents, .claude/rules and .claude/skills.
- Copilot: .github/copilot-instructions.md, instructions, agents and prompts; shared skills in .claude/skills (supported Copilot surfaces).
- Other agents: AGENTS.md plus documented shared memory.
- Claude slash skills: /plan-experiment, /run-experiment, /review-physics, /update-memory.
- Copilot prompt files implement equivalent workflows on supported clients; these are not shell commands.
- No external API or automatic autonomous agent runner is required. Agent clients require their own installation/account.
- Agent instructions are guidance, not access control. Execute with least privileges.

## Status
G01/G02 synthetic starter implementations; later research gates are planned only. DVC remote and GitHub publication are not configured. See docs/agent-workflow.md and memory/STATE.md.
