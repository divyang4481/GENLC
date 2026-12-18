---
name: experiment-reproducibility
description: Verify DVC pipelines, clean-kernel notebook execution, provenance, and dependency sync
---
Read AGENTS.md and `docs/reproducibility.md`. Verify `python scripts/sync_agent_skills.py --check`, run `python -m unittest discover -s tests -v`, reproduce stages with `dvc repro` to update `dvc.lock`, and execute all notebooks on a clean kernel via `jupyter nbconvert --to notebook --execute`. Record config profiles, random seeds, Git commit, dependency versions, runtime, and peak memory.
