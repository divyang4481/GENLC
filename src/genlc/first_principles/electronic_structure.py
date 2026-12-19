"""Electronic band structure & DOS analysis helpers for bulk diamond (G06B)."""
from __future__ import annotations

from typing import Any

import numpy as np


def analyze_band_structure(
    bands_ev: list[list[float]],
    n_valence_bands: int = 4,
) -> dict[str, Any]:
    """Extract VBM, CBM, indirect Kohn-Sham gap, and minimum direct gap (eV).

    For 2-atom primitive diamond (8 valence electrons, spin-unpolarized), bands 0..3 are valence.
    Explicitly notes that the DFT-PBE Kohn-Sham gap is NOT the quasiparticle band gap.
    """
    arr = np.asarray(bands_ev, dtype=float)
    if arr.ndim != 2 or arr.shape[1] <= n_valence_bands:
        raise ValueError(f"Invalid bands array shape {arr.shape} for n_valence_bands={n_valence_bands}")
    vb = arr[:, :n_valence_bands]
    cb = arr[:, n_valence_bands:]
    vbm = float(np.max(vb))
    cbm = float(np.min(cb))
    vbm_k = int(np.argmax(np.max(vb, axis=1)))
    cbm_k = int(np.argmin(np.min(cb, axis=1)))
    direct_gaps = np.min(cb, axis=1) - np.max(vb, axis=1)
    min_direct = float(np.min(direct_gaps))
    min_direct_k = int(np.argmin(direct_gaps))
    return {
        "n_kpoints": int(arr.shape[0]),
        "n_bands": int(arr.shape[1]),
        "vbm_ev": vbm,
        "cbm_ev": cbm,
        "vbm_k_index": vbm_k,
        "cbm_k_index": cbm_k,
        "indirect_ks_gap_ev": float(cbm - vbm),
        "min_direct_ks_gap_ev": min_direct,
        "min_direct_k_index": min_direct_k,
        "is_indirect": bool(vbm_k != cbm_k),
        "caveat": "DFT-PBE Kohn-Sham band gap systematically underestimates the 5.47 eV quasiparticle gap.",
    }
