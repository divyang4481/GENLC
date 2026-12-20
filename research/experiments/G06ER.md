# T-G06ER — Symmetry-Resolved Spin–Phonon Tensors & Bulk FC Embedding

- **Status**: `PARTIAL` (`3/4` computed gates `PASS`, `G06ER_4` `ASR = 1.82e-9 eV/Å²` with **`0` imaginary modes**; `dA/dQ` sweep pending follow-up)
- **Key verified results (`reports/g06er_spin_phonon_tensors.json`)**:
  - **Exact $C_{3v}$ projectors**: `completeness = 0.0`, `idempotency = 1.11e-16`, `4` exact degenerate `E` doublets (`3A1 + 1A2 + 4E = 12 DOFs`).
  - **Root cause & LIVE DFT repair of `m0` (`G06ER_2`: `PASS`)**:
    - Unsymmetrized G06E `m0` (`654.31 cm⁻¹`): `w_E = 0.00113` (`m0↔m2` mixing) predicted `19.45 MHz/(Å√amu)` leak vs `21.42 MHz/(Å√amu)` measured (`90.8%` explained; `|dE/dD| = 0.2675`).
    - Live QE+PyZFS on exact $C_{3v}$-symmetrized `m0_pure` (`w_E = -1.55e-17`):
      - `±0.05 Å√amu`: `∂D/∂Q = -90.39`, `∂E/∂Q = 0.65 MHz/(Å√amu)` → **`|dE/dD| = 0.00723` (`37×` collapse!)**
      - `±0.10 Å√amu`: `∂D/∂Q = -87.94`, `∂E/∂Q = 0.27 MHz/(Å√amu)` → **`|dE/dD| = 0.00307` (`87×` collapse!)**
      - Magnitude linearity `2.72%`, sign consistent (`True`).
  - **SO(3) rotational invariance**: `max rel err = 5.92e-16` across 3 modes × 5 random rotations.
  - **Bulk FC embedding (`4 → 16 → 40 → 63 atoms`)**: sublattice-matched `ph54` DFT bulk FCs + `12×12` defect core, **`0` imaginary modes** (`ASR = 1.82e-9 eV/Å²`). Raw `12×63` splice honestly logged as unstable (`-440.3 cm⁻¹`) due to missing `59×59` host vacancy-shell relaxation.
