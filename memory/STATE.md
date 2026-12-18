# Shared research state
- Hypothesis: geometry can alter hybrid electron-spin, nuclear-spin and phonon modes.
- Current milestone: G01–G04 synthetic gates passed; co-located many-body Rabi and separated ground states show no intrinsic topology enhancement beyond matched effective parameters and boundary degree.
- Implemented: `geometry`, `hybrid`, `coupling` (G03), and Krylov-Fock `manybody` (G04, `src/genlc/manybody.py`) with QuTiP-verified concurrence/entropy and `requirements.txt`/`pyproject.toml` extras.
- Not established: long-time ($t \le 30$) separated quench convergence beyond $M=5$ Krylov modes, open-system dissipation effects (G05), experimentally realistic coupling parameters, novelty, or energy storage benefit.
- Next: plan/run G05 (disorder and Lindblad/non-Markovian dissipation) to test whether geometry-dependent phonon spectral density alters decoherence/relaxation rates.
- Remote storage: unconfigured; no external data required for starter.
