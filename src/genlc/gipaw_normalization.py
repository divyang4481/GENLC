"""Canonical 1/(2S) normalization of raw qe-gipaw 7.6 hyperfine output (T-AUDIT05 C11).

qe-gipaw integrates the spin density rho_up - rho_dn (which integrates to 2S), so the printed
hyperfine constants must be divided by 2S to obtain the spin-Hamiltonian A (D026). Before
T-AUDIT05 this scaling lived only in ``scripts/assemble_g06dr_report.py``; the ``g06dr`` stage
function returned the raw (2x too large for S=1) numbers. All new code must use this module.
"""
from __future__ import annotations

from typing import Any


def scale_gipaw_hyperfine(parsed: dict[str, Any], spin_s: float = 1.0) -> dict[str, Any]:
    inv = 1.0 / (2.0 * spin_s)
    fc = {str(k): {**v, **{f: v[f] * inv for f in ("bare_mhz", "gipaw_mhz", "core_relax_mhz", "a_iso_mhz") if f in v}}
          for k, v in parsed.get("fermi_contact", {}).items()}

    def _ten(d: dict[Any, Any]) -> dict[str, Any]:
        out = {}
        for k, v in d.items():
            row = dict(v)
            row["tensor_mhz"] = [[x * inv for x in r] for r in v["tensor_mhz"]]
            row["principal_values_mhz"] = [x * inv for x in v["principal_values_mhz"]]
            if "a_iso_mhz" in v:
                row["a_iso_mhz"] = v["a_iso_mhz"] * inv
            out[str(k)] = row
        return out

    return {
        "job_done": bool(parsed.get("job_done")),
        "spin_s": float(spin_s),
        "normalization": f"A = A_gipaw / (2S), 2S = {2.0 * spin_s:g}",
        "fermi_contact": fc,
        "dipolar_tensors": _ten(parsed.get("dipolar_tensors", {})),
        "total_tensors": _ten(parsed.get("total_tensors", {})),
    }
