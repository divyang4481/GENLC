# Shared research state
- Hypothesis: geometry can alter hybrid electron-spin, nuclear-spin and phonon modes.
- Current milestone: G01–G05 synthetic gates passed; matched 4-regular controls (`torus` vs `random_4reg`) show no intrinsic topology enhancement even under static disorder and Lindblad dissipation, whereas multi-mode bath dispersion $\sigma_{\text{bath}}$ strongly alters relaxation, backflow, and Bell entanglement relative to the $M=1$ Markovian 3-mode baseline.
- Implemented: `geometry` (G01), `hybrid` (G02), `coupling` (G03), Krylov-Fock `manybody` (G04), open-system/disorder `open` (G05, `src/genlc/open_systems.py`), and cross-platform Antigravity/Claude/Copilot customization sync (`GEMINI.md`, `.agents/`, `scripts/sync_agent_skills.py`).
- Not established: long-time separated quench convergence beyond $M=5$ (G04) and doubly-excited open quench convergence beyond $N_{\text{ph,max}}=3$ (G05), real-material calibration (G06), literature novelty (G07), or energy storage benefit.
- Next: plan/run G06 (real-material calibration via ASE, Quantum ESPRESSO, and Phonopy with documented physical units and inputs).
- Remote storage: unconfigured (`dvc.lock` not generated locally; CI executes `dvc repro --force`).
