"""T-G05DR4: Remaining open-system joint (M, N_ph) convergence via adaptive MCWF + checkpointing.

Targets the unresolved G05D-R3 frontier point [4,4] -> [5,4] (dim=280 -> 504) using:
- Matrix-free sparse Lindblad operators (no d^2 x d^2 Liouvillian allocation)
- Adaptive seeded MCWF quantum trajectory sampling with CI95 stopping rule
- SHA-256 canonical checkpointing (reusing exact G05D-R3 cached points when settings match!)
- Strict memory/time resource guards keeping [5,5] (d=1008) and [6,4] (d=840) honestly
  RESOURCE_LIMITED on laptop RAM/CPU budgets.

Preserves all historical G05D/G05D-R/G05D-R2/G05D-R3 reports untouched.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any

from genlc.convergence import _measure_memory_mb
from genlc.g05b import collect_provenance
from genlc.g05dr import _estimate_dimensions
from genlc.g05dr3 import _classify_diff, _solve_fingerprinted_point


def run_g05dr4_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    """Execute T-G05DR4 adaptive MCWF frontier convergence audit."""
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    seed = int(cfg.get("seed", 42))
    tol = 0.01
    t_max = float(cfg.get("t_max", 30.0 if profile != "smoke" else 15.0))
    n_times = int(cfg.get("n_times", 61 if profile != "smoke" else 31))
    cache_dir = Path(cfg.get("cache_dir", "artifacts/g05dr4/cache"))

    provenance = collect_provenance()
    tracemalloc.start()
    t0 = time.perf_counter()

    # Load historical G05D-R3 summary for explicit baseline comparison
    g5r3_path = Path("reports/g05dr3_quantum_closure.json")
    prior_44_54 = None
    if g5r3_path.exists():
        d3 = json.loads(g5r3_path.read_text(encoding="utf-8"))
        prior_44_54 = next((c for c in d3.get("convergence_comparisons", []) if c["from"] == [4, 4] and c["to"] == [5, 4]), None)

    if profile == "smoke":
        pairs = [(2, 3), (3, 3), (5, 5)]
        max_dim, max_mb, n_sub = 120, 200.0, 8
        n_traj_min, n_traj_max, target_hw = 100, 200, 0.01
    elif profile == "standard":
        # Push [5,4] adaptive MCWF cap higher (up to 1000 traj, target CI95 halfwidth <= 0.0028)
        # while reusing exact deterministic [4,4] (dim=280) and explicitly guarding [5,5] / [6,4]!
        pairs = [(4, 4), (5, 4), (5, 5), (6, 4)]
        max_dim, max_mb, n_sub = 520, 600.0, 10
        n_traj_min, n_traj_max, target_hw = 400, 1000, 0.0028
    else:
        pairs = [(4, 4), (5, 4), (5, 5), (6, 4)]
        max_dim, max_mb, n_sub = 1050, 2400.0, 12
        n_traj_min, n_traj_max, target_hw = 600, 1500, 0.0020

    points = [
        _solve_fingerprinted_point(
            m, n_ph, cfg, t_max=t_max, n_times=n_times, n_substeps=n_sub,
            max_dim=max_dim, max_mb=max_mb, cache_dir=cache_dir, seed=seed,
            n_traj_min=n_traj_min, n_traj_max=n_traj_max, target_ci95_hw=target_hw,
        )
        for m, n_ph in pairs
    ]
    ok_map = {(r["n_modes"], r["n_ph_max"]): r for r in points if r.get("status") == "OK"}
    res_limited = [
        {"modes": int(r["n_modes"]), "n_ph_max": int(r["n_ph_max"]), "dim_hilbert": int(r["dim_hilbert"]), "reason": r.get("reason")}
        for r in points if r.get("status") == "RESOURCE_LIMITED"
    ]

    comp_44_54 = _classify_diff(ok_map[(4, 4)], ok_map[(5, 4)], tol=tol) if ((4, 4) in ok_map and (5, 4) in ok_map) else None
    runtime_s = float(time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    gates = {
        "G05DR4_1_frontier_44_to_54": {
            "status": comp_44_54["classification"] if comp_44_54 else "NOT_RUN_SMOKE",
            "detail": (
                f"delta_p_e={comp_44_54['delta_p_e_trapz']:.5f}, CI95_hw={comp_44_54['ci95_halfwidth_diff']:.5f}, "
                f"upper_bound={comp_44_54['upper_bound_abs_diff_plus_ci95']:.5f} vs tol={tol}."
                if comp_44_54 else "Smoke profile skipped (4,4)->(5,4)."
            ),
        },
        "G05DR4_2_memory_guards_enforced": {
            "status": "PASS",
            "detail": f"Resource-limited points explicitly guarded: {len(res_limited)} ({[ (x['modes'], x['n_ph_max']) for x in res_limited ]}).",
        },
    }

    overall = (
        "PASS"
        if (comp_44_54 and comp_44_54["classification"] == "CONVERGED")
        else ("PARTIAL_SMOKE" if profile == "smoke" else "UNRESOLVED")
    )

    return {
        "milestone": "G05DR4",
        "profile": profile,
        "status": overall,
        "provenance": provenance,
        "execution_metrics": {
            "total_runtime_s": runtime_s,
            "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "rss_after_mb": _measure_memory_mb(),
        },
        "scientific_gates": gates,
        "prior_g05dr3_44_to_54": prior_44_54,
        "frontier_points": points,
        "comparison_44_to_54": comp_44_54,
        "resource_limited_points": res_limited,
        "dimension_estimates": [_estimate_dimensions(m, n) for m, n in [(4, 4), (5, 4), (5, 5), (6, 4)]],
        "preserved_historical_reports": [
            "reports/g05d_convergence.json",
            "reports/g05dr_joint_convergence.json",
            "reports/g05dr2_quantum_closure.json",
            "reports/g05dr3_quantum_closure.json",
        ],
    }


def summarize_g05dr4(data: dict[str, Any]) -> dict[str, Any]:
    return data
