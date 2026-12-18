# Open questions
- Resolved by G05B: G05 doubly-excited open quench converges for $N_{\text{ph,max}} \ge 4$ (`quench_c_max ~ 0.325`); multi-graph-seed `torus` vs `random_4reg` passes TOST equivalence ($\pm 5\%$); $\sigma_{\text{bath}}$ + LDOS explain $> 91\%$ of `tau_e` and `bell_c_mean` variance; `expm_multiply` matches `qutip.mesolve` to `< 3e-8`.
- Unresolved by G05B: long-time ($t \le 30$) separated many-body quench under Krylov truncation $M \le 7$ (requires full $N$-mode or tensor-network propagation) and open many-body excitation-population drift across Krylov $M \le 3$.
- Pending G06: which physical microscopic spin–phonon interaction in a real nonradioactive crystal maps to the effective Hamiltonian (via ASE, Quantum ESPRESSO, and Phonopy with physical units)?
- Pending G07: what external literature establishes appropriate benchmarks and novelty?
