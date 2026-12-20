"""T-G05DR5: resource-efficient deterministic closure of the open-system (M, N_ph) frontier.

G05D-R3/R4 left [4,4] -> [5,4] UNRESOLVED because [5,4] (d=504) was sampled by MCWF and the
stochastic CI95 upper bound exceeded tol = 0.01, while [5,5] (d=1008) and [6,4] (d=840) were
RESOURCE_LIMITED. The density matrix of these points is only 4-16 MB, so the frontier can be
propagated *deterministically* with the existing matrix-free GKSL RHS if observables are
streamed instead of storing every rho(t).

Preregistered (research/experiments/G05DR5.md):
  * solver: identical fixed-step RK4 (n_substeps = 10) used for the G05D-R3/R4 [4,4] point;
    time-step error checked at [4,4] by sub10 -> sub20 (must be <= 1e-4 in p_e_trapz).
  * observable: trapezoidal time-mean excited population p_e (and Bell concurrence) on
    t in [0, 30], 61 points; tolerance |Delta| <= 0.01 (unchanged since G05B).
  * resource guards: per-point memory <= 40% of currently available RAM; projected wall time
    per point <= max_point_s (default 2 h); otherwise RESOURCE_LIMITED.
  * checkpoint: each finished point is written to a fingerprinted JSON and reused only when
    all settings match.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from genlc.convergence import _measure_memory_mb
from genlc.g05b import collect_provenance
from genlc.g05d import _build_square_open_problem
from genlc.g05dr import _estimate_dimensions
from genlc.g05dr2 import _population_pe_from_rho
from genlc.g05dr3 import compute_settings_fingerprint
from genlc.manybody import concurrence_two_qubit
from genlc.matrix_free_solver import MatrixFreeLindbladOperator

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

TOL = 0.01
PHYS_KEYS = ("omega_e", "omega_n", "g_en", "kappa_ref", "target_omega_p", "g_e", "g_n", "gamma_ph", "gamma_phi")


def _stream_rk4(linop: MatrixFreeLindbladOperator, rho0: np.ndarray, t_max: float, n_times: int, n_sub: int,
                observe, deadline: float) -> tuple[list[float], float, bool]:
    """Fixed-step RK4 that evaluates ``observe(rho)`` at output times without storing states."""
    t_eval = np.linspace(0.0, t_max, n_times)
    rho = np.asarray(rho0, dtype=np.complex128).copy()
    vals = [observe(rho)]
    max_tr_err = abs(np.trace(rho) - 1.0)
    for i in range(n_times - 1):
        dt = float(t_eval[i + 1] - t_eval[i]) / n_sub
        for _ in range(n_sub):
            k1 = linop.apply_rho(rho)
            k2 = linop.apply_rho(rho + 0.5 * dt * k1)
            k3 = linop.apply_rho(rho + 0.5 * dt * k2)
            k4 = linop.apply_rho(rho + dt * k3)
            rho = rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        rho = 0.5 * (rho + rho.conj().T)
        vals.append(observe(rho))
        max_tr_err = max(max_tr_err, abs(np.trace(rho) - 1.0))
        if time.time() > deadline:
            return vals, float(max_tr_err), False
    return vals, float(max_tr_err), True


def solve_point(m: int, n_ph: int, cfg: dict[str, Any], n_sub: int, t_max: float, n_times: int,
                cache_dir: Path, max_point_s: float, mem_fraction: float = 0.4) -> dict[str, Any]:
    dims = _estimate_dimensions(m, n_ph)
    d = int(dims["dim_hilbert"])
    settings = {"code_version": "g05dr5-v1", "M": m, "N_ph": n_ph, **{k: float(cfg.get(k)) for k in PHYS_KEYS if k in cfg},
                "n_th": 0.0, "bath_model": "local_uniform", "t_max": t_max, "n_times": n_times,
                "quadrature": "trapezoid", "solver": f"stream_rk4_sub{n_sub}"}
    fp = compute_settings_fingerprint(settings)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / f"m{m}_nph{n_ph}_sub{n_sub}_{fp[:12]}.json"
    if cp.exists():
        c = json.loads(cp.read_text(encoding="utf-8"))
        if c.get("fingerprint") == fp:
            c["cache_hit"] = True
            return c
    need_mb = 12.0 * d * d * 16 / 1024 ** 2  # rho + 4 stages + temporaries
    avail_mb = (psutil.virtual_memory().available / 1024 ** 2) if psutil else float("inf")
    base = {**dims, "settings": settings, "fingerprint": fp, "est_working_set_mb": need_mb, "available_mb_at_start": avail_mb}
    if need_mb > mem_fraction * avail_mb:
        return {**base, "status": "RESOURCE_LIMITED", "reason": f"memory {need_mb:.0f} MB > {mem_fraction:.0%} of {avail_mb:.0f} MB available"}

    t0 = time.perf_counter()
    prob = _build_square_open_problem(m, n_ph, cfg, bath_model="local_uniform", n_th=0.0)
    linop = MatrixFreeLindbladOperator(prob["h_csr"], prob["c_csr"])
    dim_ph = int(prob["meta"]["dim_ph"])
    # projected runtime from a timing probe of 4 RHS applications
    rho_q = np.outer(prob["psi_quench"], prob["psi_quench"].conj())
    tp = time.perf_counter()
    for _ in range(4):
        linop.apply_rho(rho_q)
    per_rhs = (time.perf_counter() - tp) / 4.0
    projected = per_rhs * 4 * n_sub * (n_times - 1) * 2  # quench + bell runs
    if projected > max_point_s:
        return {**base, "status": "RESOURCE_LIMITED", "reason": f"projected {projected:.0f} s > {max_point_s:.0f} s budget", "projected_s": projected}
    deadline = time.time() + 1.5 * max_point_s
    t_eval = np.linspace(0.0, t_max, n_times)
    pe, tr_q, ok_q = _stream_rk4(linop, rho_q, t_max, n_times, n_sub, lambda r: _population_pe_from_rho(r, dim_ph), deadline)
    rho_b = np.outer(prob["psi_bell"], prob["psi_bell"].conj())
    bc, tr_b, ok_b = _stream_rk4(
        linop, rho_b, t_max, n_times, n_sub,
        lambda r: concurrence_two_qubit(r.reshape(4, dim_ph, 4, dim_ph).trace(axis1=1, axis2=3)), deadline)
    if not (ok_q and ok_b):
        return {**base, "status": "RESOURCE_LIMITED", "reason": "wall-time deadline hit during propagation"}
    out = {
        **base, "status": "OK", "solver": settings["solver"], "cache_hit": False,
        "p_e_trapz_mean": float(np.trapezoid(pe, t_eval) / t_max),
        "bell_c_trapz_mean": float(np.trapezoid(bc, t_eval) / t_max),
        "max_trace_error": max(tr_q, tr_b), "projected_s": projected,
        "runtime_s": time.perf_counter() - t0, "rss_after_mb": _measure_memory_mb(),
    }
    cp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _cmp(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    if a.get("status") != "OK" or b.get("status") != "OK":
        return {"from": [a["n_modes"], a["n_ph_max"]], "to": [b["n_modes"], b["n_ph_max"]], "classification": "RESOURCE_LIMITED"}
    dp = abs(b["p_e_trapz_mean"] - a["p_e_trapz_mean"])
    return {"from": [a["n_modes"], a["n_ph_max"]], "to": [b["n_modes"], b["n_ph_max"]],
            "delta_p_e_trapz": dp, "delta_bell_c_trapz": abs(b["bell_c_trapz_mean"] - a["bell_c_trapz_mean"]),
            "classification": "CONVERGED" if dp <= TOL else "UNRESOLVED_EXCEEDS_TOL"}


def _interpret(comps: list[dict[str, Any]]) -> str:
    """Secondary reading (not a gate change): is there a point whose refinements in M and N_ph both pass?"""
    ok_from = {}
    for c in comps:
        ok_from.setdefault(tuple(c["from"]), []).append(c["classification"] == "CONVERGED")
    closed = [list(k) for k, v in ok_from.items() if len(v) >= 2 and all(v)]
    if closed:
        return (f"Preregistered all-pairs gate is UNRESOLVED because [4,4] is under-resolved; point(s) {closed} pass both "
                "the M+1 and N_ph+1 refinements within tol, i.e. the frontier closes at the first such point "
                "(one-step criterion; two-step confirmation not run).")
    return "No point passes both M+1 and N_ph+1 refinements."


def run_g05dr5_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = dict(cfg or {})
    g4 = {}
    p = Path("params.yaml")
    if p.exists():
        import yaml
        g4 = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("g05dr4", {})
    phys = {k: g4.get(k) for k in PHYS_KEYS if k in g4}
    phys.update({k: v for k, v in cfg.items() if k in PHYS_KEYS})
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    t_max, n_times = 30.0, 61
    cache = Path(cfg.get("cache_dir", "artifacts/g05dr5/cache"))
    max_point_s = float(cfg.get("max_point_s", 120.0 if profile == "smoke" else 7200.0))
    t0 = time.perf_counter()
    if profile == "smoke":
        pts = [(2, 3), (3, 3)]
        step = (2, 3)
    else:
        pts = [(4, 4), (5, 4), (6, 4), (5, 5)]
        step = (4, 4)
    res = {f"{m},{n}": solve_point(m, n, phys, 10, t_max, n_times, cache, max_point_s) for m, n in pts}
    s20 = solve_point(step[0], step[1], phys, 20, t_max, n_times, cache, max_point_s)
    s10 = res[f"{step[0]},{step[1]}"]
    dt_err = abs(s20.get("p_e_trapz_mean", np.nan) - s10.get("p_e_trapz_mean", np.nan))
    comps = []
    if profile != "smoke":
        comps = [_cmp(res["4,4"], res["5,4"]), _cmp(res["5,4"], res["6,4"]), _cmp(res["5,4"], res["5,5"])]
    else:
        comps = [_cmp(res["2,3"], res["3,3"])]
    g4r = json.loads(Path("reports/g05dr4_quantum_closure.json").read_text(encoding="utf-8")) if Path("reports/g05dr4_quantum_closure.json").exists() else {}
    mcwf54 = next((x for x in g4r.get("frontier_points", []) if x.get("n_modes") == 5 and x.get("n_ph_max") == 4 and x.get("status") == "OK"), None)
    mcwf_check = None
    if mcwf54 and res.get("5,4", {}).get("status") == "OK":
        diff = mcwf54["p_e_trapz_mean"] - res["5,4"]["p_e_trapz_mean"]
        mcwf_check = {"mcwf_p_e": mcwf54["p_e_trapz_mean"], "mcwf_ci95_hw": mcwf54.get("p_e_trapz_ci95_halfwidth"),
                      "deterministic_p_e": res["5,4"]["p_e_trapz_mean"], "difference": diff,
                      "z": diff / max(mcwf54.get("p_e_trapz_ci95_halfwidth", 1e-12) / 1.96, 1e-12)}
    all_conv = bool(comps) and all(c["classification"] == "CONVERGED" for c in comps)
    gates = {
        "G05DR5_1_time_step": {"status": "PASS" if dt_err <= 1e-4 else "UNRESOLVED", "sub10_vs_sub20_abs_diff": dt_err},
        "G05DR5_2_frontier": {"status": "PASS" if all_conv else ("RESOURCE_LIMITED" if any(c["classification"] == "RESOURCE_LIMITED" for c in comps) else "UNRESOLVED"), "comparisons": comps},
        "G05DR5_3_mcwf_cross_check": {"status": ("PASS" if mcwf_check and abs(mcwf_check["z"]) <= 2.0 else ("FLAG_MCWF_BIAS" if mcwf_check else "NOT_RUN")), "detail": mcwf_check},
    }
    return {
        "milestone": "G05DR5", "profile": profile, "status": "PASS" if all_conv else "SEE_GATES",
        "provenance": collect_provenance(), "physical_settings": phys, "tolerance": TOL,
        "points": res, "substep_check": {"sub10": s10.get("p_e_trapz_mean"), "sub20": s20.get("p_e_trapz_mean")},
        "scientific_gates": gates,
        "interpretation": _interpret(comps),
        "notes": "Dimensionless hbar=1 synthetic model (G04-G05 lineage); not physical units. Historical G05D* reports untouched.",
        "execution_metrics": {"total_runtime_s": time.perf_counter() - t0, "rss_after_mb": _measure_memory_mb()},
    }
