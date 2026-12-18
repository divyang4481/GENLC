---
name: convergence-testing
description: Run and audit numerical convergence sweeps across cutoffs, Krylov modes, and time grids
---
Read AGENTS.md and `src/genlc/convergence.py`. Run configurable sweeps across Fock cutoffs, Krylov mode counts, and time-grid resolutions, checking Fock-space boundary occupation, peak memory/runtime, and independent short-time vs long-time windows. Require convergence across successive steps; mark any failing observable `unresolved` rather than passed.
