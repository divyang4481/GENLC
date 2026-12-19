"""Cutoff and k-point convergence helpers for Quantum ESPRESSO (G06B)."""
from __future__ import annotations

from typing import Any

import numpy as np


def summarize_energy_convergence(
    steps: list[dict[str, Any]],
    energy_tol_mev_per_atom: float = 1.0,
) -> dict[str, Any]:
    """Check consecutive total energy per atom differences against tolerance (meV/atom)."""
    if len(steps) < 2:
        return {"converged": False, "last_diff_mev_per_atom": None, "diffs_mev_per_atom": []}
    energies_mev = [float(s["energy_per_atom_ev"]) * 1000.0 for s in steps]
    diffs = [abs(energies_mev[i] - energies_mev[i - 1]) for i in range(1, len(energies_mev))]
    return {
        "converged": bool(diffs[-1] <= energy_tol_mev_per_atom),
        "tolerance_mev_per_atom": float(energy_tol_mev_per_atom),
        "last_diff_mev_per_atom": float(diffs[-1]),
        "diffs_mev_per_atom": diffs,
    }
