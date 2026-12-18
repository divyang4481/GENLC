---
name: solver-validation
description: Cross-check custom quantum propagators against an independent QuTiP mesolve reference
---
Read AGENTS.md and `src/genlc/solver_validation.py`. Cross-check custom Liouvillian/unitary solvers against `qutip.mesolve` using identical Hamiltonians, initial states, time grids, and collapse operators across closed, exponential decay, pure dephasing, phonon damping, thermal, Bell-state, and quench regimes. Enforce trace error < 1e-8, Hermiticity error < 1e-10, non-negative eigenvalues, and cross-solver agreement within documented tolerance.
