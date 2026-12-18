# Decision log
- D001: use nonradioactive abstract models and effective spin degrees of freedom.
- D002: single canonical Python package; notebooks only for exploration.
- D003: Git-tracked memory shared across agents; DVC for versioned artifacts; no credentials in either.
- D004: graph Laplacian and three-mode Hamiltonian are deliberately separate starter baselines; geometry-dependent microscopic coupling is future work.
- D005: G03 links geometry to hybrid modes via a $(2+N)$ single-excitation spin–lattice Hamiltonian ($D = \omega_{\text{pin}}^2 I + \kappa_g L$) and exact bright-phonon 3-mode projection, tested against trace-, centroid/norm-, and 4-regular random-graph controls before G04 many-body work.
- D006: G04 models two spin-1/2 qubits + $M$ Krylov-truncated phonon modes (`N_ph_max <= 5`) with Wootters concurrence and von Neumann entropy; `requirements.txt` and `pyproject.toml` extras (`quantum`, `plotting`, `sim`) target the user's `conda ml` environment.
- D007: Keep `.claude/` as the canonical source for rules, skills, commands, and agents, synchronized to `.agents/` (Antigravity) and `.github/` (Copilot) via `scripts/sync_agent_skills.py` and verified in unit tests (`tests/test_sync_agent_skills.py`); `GEMINI.md` points to `AGENTS.md`.
- D008: G05 models open quantum systems at two levels using `scipy.sparse.linalg.expm_multiply` on the exact `qutip.liouvillian` generator: (1) full-$N$ single-excitation + vacuum ($\dim = 3+N = 19$) with uniform phonon damping, pure spin dephasing ($\sqrt{2\gamma_\phi}|q\rangle\langle q|$), and 20-seed pinning disorder ensembles; (2) many-body Krylov-Fock Lindblad ($M=2, N_{\text{ph,max}}=3, \dim=40$) with thermal bath ($n_{\text{th}} \in \{0.0, 0.5\}$).
