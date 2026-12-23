"""T-G05DR6: two-dimensional (M, N_ph) basis refinement of the deterministic open-system solver.

G05DR5 closed the frontier at [5,4] only on a ONE-step reading ([5,4]->[6,4] and [5,4]->[5,5]);
the preregistered all-pairs gate stayed UNRESOLVED because [4,4]->[5,4] exceeds tol. G05DR6 adds
second refinement steps in both directions and the mixed refinement, using the identical
streaming RK4 solver, settings and fingerprinted cache (``genlc.g05dr5.solve_point``; G05DR5 cache files
are copied into artifacts/g05dr6/cache and reused only on an exact settings-fingerprint match).

Preregistered criteria (tol = 0.01 on the trapezoidal time-mean excited population p_e, unchanged
since G05B; nothing is relaxed):
  G05DR6_1  M direction two-step:   |p[6,4]-p[5,4]| <= tol and |p[7,4]-p[6,4]| <= tol, monotone
            non-increasing increments; geometric tail bound d2 * r / (1 - r), r = d2/d1 < 1.
  G05DR6_2  N_ph direction two-step: same with [5,5], [5,6].
  G05DR6_3  mixed refinement:       |p[6,5]-p[5,4]| <= tol.
  G05DR6_4  2-D error budget at [5,4]: d1_M + tail_M + d1_N + tail_N + |mixed interaction| <= tol,
            mixed interaction = p[6,5] - p[6,4] - p[5,5] + p[5,4].
  G05DR6_5  the historical all-pairs gate (including [4,4]->[5,4]) is re-stated unchanged (UNRESOLVED).
Resource guards: per point <= 40% of available RAM and projected <= max_point_s (default 7200 s).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import time
from typing import Any

import numpy as np

from genlc.convergence import _measure_memory_mb
from genlc.g05b import collect_provenance
from genlc.g05dr5 import PHYS_KEYS, TOL, solve_point

PREREG = {"tol": TOL, "points_standard": [[4, 4], [5, 4], [6, 4], [7, 4], [5, 5], [5, 6], [6, 5]],
          "points_smoke": [[2, 3], [3, 3], [4, 3], [2, 4], [2, 5], [3, 4]], "n_substeps": 10, "t_max": 30.0, "n_times": 61,
          "max_point_s": 7200.0, "mem_fraction": 0.4}


def _phys(cfg: dict[str, Any]) -> dict[str, Any]:
    g4 = {}
    p = Path("params.yaml")
    if p.exists():
        import yaml
        g4 = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("g05dr4", {})
    phys = {k: g4.get(k) for k in PHYS_KEYS if k in g4}
    phys.update({k: v for k, v in cfg.items() if k in PHYS_KEYS})
    return phys


def two_step(p0: float, p1: float, p2: float, tol: float = TOL) -> dict[str, Any]:
    d1, d2 = abs(p1 - p0), abs(p2 - p1)
    r = d2 / d1 if d1 > 0 else float("inf")
    tail = d2 * r / (1 - r) if r < 1 else float("inf")
    ok = d1 <= tol and d2 <= tol and r < 1
    return {"delta_1": d1, "delta_2": d2, "ratio": r if np.isfinite(r) else None, "geometric_tail_bound": tail if np.isfinite(tail) else None,
            "status": "PASS" if ok else "UNRESOLVED", "richardson_limit": (p2 + (p2 - p1) * r / (1 - r)) if r < 1 else None}


def error_budget(p: dict[str, float], base=(5, 4), tol: float = TOL) -> dict[str, Any]:
    m, n = base
    mdir = two_step(p[f"{m},{n}"], p[f"{m+1},{n}"], p[f"{m+2},{n}"], tol)
    ndir = two_step(p[f"{m},{n}"], p[f"{m},{n+1}"], p[f"{m},{n+2}"], tol)
    mixed = p[f"{m+1},{n+1}"] - p[f"{m+1},{n}"] - p[f"{m},{n+1}"] + p[f"{m},{n}"]
    parts = [mdir["delta_1"], mdir["geometric_tail_bound"], ndir["delta_1"], ndir["geometric_tail_bound"], abs(mixed)]
    total = sum(parts) if all(x is not None for x in parts) else None
    return {"base": list(base), "M_direction": mdir, "N_direction": ndir, "mixed_interaction": mixed,
            "mixed_refinement_abs": abs(p[f"{m+1},{n+1}"] - p[f"{m},{n}"]),
            "total_truncation_error_bound": total,
            "status": "PASS" if (total is not None and total <= tol) else "UNRESOLVED"}


def seed_cache(src: Path, dst: Path) -> list[str]:
    """Copy G05DR5 cache files (read-only) into the G05DR6 cache; reuse still requires a fingerprint match
    inside ``solve_point``. Keeps G05DR6 from writing into the G05DR5 DVC output."""
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in sorted(src.glob("*.json")) if src.exists() else []:
        if not (dst / f.name).exists():
            shutil.copy2(f, dst / f.name)
            copied.append(f.name)
    return copied


def run_g05dr6_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None, only: list[int] | None = None) -> dict[str, Any]:
    cfg = dict(cfg or {})
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    phys = _phys(cfg)
    cache = Path(cfg.get("cache_dir", "artifacts/g05dr6/cache"))
    seeded = seed_cache(Path(cfg.get("seed_cache_dir", "artifacts/g05dr5/cache")), cache)
    max_s = float(cfg.get("max_point_s", 120.0 if profile == "smoke" else PREREG["max_point_s"]))
    pts = PREREG["points_smoke"] if profile == "smoke" else PREREG["points_standard"]
    if only is not None:
        pts = [only]
    t0 = time.perf_counter()
    res = {f"{m},{n}": solve_point(m, n, phys, PREREG["n_substeps"], PREREG["t_max"], PREREG["n_times"], cache, max_s, PREREG["mem_fraction"])
           for m, n in pts}
    if only is not None:
        return {"point": res}
    ok = {k: v["p_e_trapz_mean"] for k, v in res.items() if v.get("status") == "OK"}
    base = (2, 3) if profile == "smoke" else (5, 4)
    need = [f"{base[0]+a},{base[1]+b}" for a, b in ((0, 0), (1, 0), (2, 0), (0, 1), (0, 2), (1, 1))]
    missing = [k for k in need if k not in ok]
    if missing:
        budget = {"status": "RESOURCE_LIMITED", "missing_points": missing}
        gates = {"G05DR6_4_2d_error_budget": budget}
    else:
        budget = error_budget(ok, base)
        gates = {
            "G05DR6_1_M_two_step": {"status": budget["M_direction"]["status"], **budget["M_direction"]},
            "G05DR6_2_N_two_step": {"status": budget["N_direction"]["status"], **budget["N_direction"]},
            "G05DR6_3_mixed_refinement": {"status": "PASS" if budget["mixed_refinement_abs"] <= TOL else "UNRESOLVED",
                                          "abs_delta": budget["mixed_refinement_abs"]},
            "G05DR6_4_2d_error_budget": {"status": budget["status"], "bound": budget["total_truncation_error_bound"]},
        }
    over = {k: v.get("runtime_s") for k, v in res.items() if v.get("runtime_s") is not None and v["runtime_s"] > max_s}
    gates["G05DR6_0_resources"] = {
        "status": "PASS" if not over else "BUDGET_EXCEEDED_DISCLOSED", "max_point_s": max_s, "points_over_budget_s": over,
        "note": "The guard is a start-time projection (memory and runtime); it does not stop a running point. Over-budget "
                "points are disclosed; their values are kept because extra wall time does not change the deterministic result."}
    if profile != "smoke" and "4,4" in ok and "5,4" in ok:
        d = abs(ok["5,4"] - ok["4,4"])
        gates["G05DR6_5_historical_all_pairs_gate"] = {"status": "UNRESOLVED" if d > TOL else "PASS", "delta_44_54": d,
                                                       "note": "Unchanged preregistered G05DR gate; [4,4] remains under-resolved."}
    return {
        "milestone": "G05DR6", "profile": profile, "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(),
        "preregistration": PREREG, "physical_settings": phys, "cache_dir": cache.as_posix(), "seeded_from_g05dr5": seeded, "points": res, "error_budget": budget, "scientific_gates": gates,
        "labels": "SYNTHETIC dimensionless (hbar = 1) G04-G05 lineage model; not physical units.",
        "limitations": ["RK4 substep error checked only at [4,4] (G05DR5: 1.3e-9).",
                        "Geometric tail bound assumes monotone geometric convergence beyond the computed points."],
        "execution_metrics": {"total_runtime_s": time.perf_counter() - t0, "rss_after_mb": _measure_memory_mb()},
    }


if __name__ == "__main__":  # compute one point into the shared cache (parallel workers)
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", nargs=2, type=int, required=True)
    a = ap.parse_args()
    out = run_g05dr6_suite({}, "standard", only=a.point)
    print({k: (v.get("status"), v.get("p_e_trapz_mean"), v.get("runtime_s"), v.get("reason")) for k, v in out["point"].items()})
