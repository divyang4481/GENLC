# 13 — Nuclear-Spin Bath Cluster Correlation Expansion (G06F)

## 1. Distinct Physical Timescales
- **$T_2^*$ (Ramsey free-induction decay):** Limited by quasi-static inhomogeneous magnetic noise (hyperfine fields of random $^{13}\text{C}$ nuclei). In G06F (PyCCE CCE-1): `5.80 μs` (`0.3%` $^{13}\text{C}$) and `1.24 μs` (`1.1%` $^{13}\text{C}$).
- **$T_2$ (Hahn echo):** Single $\pi$-pulse refocuses static shifts, leaving dynamical nuclear-spin pair flip-flops (CCE-2+). In G06F (PyCCE CCE-2): `3.54 ms` (`0.3%` $^{13}\text{C}$ bath-only; `2.65 ms` with `2T1` ref vs `1.8 ± 0.1 ms` exp `Balasubramanian2009`), `0.492 ms` (`1.1%` $^{13}\text{C}$).
- **$T_1$ (spin–lattice relaxation):** Driven by two-phonon Orbach/Raman spin–phonon processes (`Jarmola2012` reference `5.27 ms` at `300 K`; ab initio continuum `T1` pending `phono3py`).

## 2. Cluster Correlation Expansion (CCE)
$$
L(t) = \prod_i \tilde L_i(t) \prod_{i<j} \tilde L_{ij}(t) \prod_{i<j<k} \tilde L_{ijk}(t) \cdots
$$
Converged on `1.1%` $^{13}\text{C}$ diamond: `CCE-1 = 5.567 ms` (misses flip-flops), **`CCE-2 = 0.527 ms`**, **`CCE-3 = 0.505 ms`** (`4.2%` change), `r_bath = 35 → 45 Å` (`5.2%`), `r_dipole = 6 → 8 Å` (`1.7%`).
