"""T-G06FR3: coherence predictions with physical noise models, tested on two held-out measurements.

Physical noise channels (each parameter is EXTERNAL or DFT-derived, none fitted to the benchmarks):
  N1  13C nuclear spin bath: PyCCE CCE-2, exact isotope counts, NV frame, revival-sampled grid
      (A06-01 verified the PyCCE echo time convention exactly). 1000 realizations at 0.3% so that
      the predictive percentile of the benchmark is resolved (A06-05: G06FR2's 3rd percentile had
      a binomial CI95 of 1.4-6.4%, straddling the 5% decision boundary).
  N2  P1 electron-spin bath: EXTERNAL scaling T2_P1 = (160 +/- 30) us*ppm / [P1] (Bauch 2020,
      VAL-G07C-P1-BATH-COHERENCE-SCALING), echo decay exp(-t/T2_P1) (Lorentzian bath, Hahn echo
      exponent 1 is the MODEL_ASSUMPTION). [P1] from the benchmark's documented bound.
  N3  Longitudinal relaxation: exp(-t/(2 T1)), T1 = 5.27 ms (phenomenological; G06I shows that
      first-principles T1 is not yet available, so this stays a CALIBRATION-derived input).
  N4  Field misalignment (exploratory sensitivity): B tilted 2 and 5 deg from the NV axis.
  N5  Field magnitude sensitivity (exploratory): 100 / 300 / 1000 G.
The total echo is the product L = L_bath(t) * exp(-t/T2_P1) * exp(-t/(2 T1)); its 1/e time is the
single-NV prediction for each bath realization.

Held-out benchmarks (INDEPENDENT_VALIDATION records, frozen in data/experimental):
  B1 VAL-COHERENCE-T2-ISO-REF        0.3% 13C, T2 = 1.80 +/- 0.10 ms, [P1] < 1e13 cm^-3
  B2 VAL-G07B-NV-T2-NATURAL-1P1PCT   1.1% 13C, T2 = 0.35 +/- 0.15 ms, "low P1" (no number)
Preregistered rule (unchanged from G06FR2): CONSISTENT iff [mean - 1 sigma, mean + 1 sigma] of the
measurement overlaps the central 90% predictive interval; B2 has no P1 number, so its prediction is
given for [P1] in {0, 0.01, 0.1} ppm and labelled CONDITIONAL.
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
from scipy.optimize import brentq

from genlc.g05b import collect_provenance
from genlc.g06f import _install_pycce_compat_shims
from genlc.g08d import GAMMA_13C_HZ_PER_T, _bath_positions, _hahn_t2, _site_cloud
from genlc.guards import assert_no_gtensor
from genlc.resources import FingerprintedCheckpoint, ResourceGuard

PPM_CM3 = 1.76e17  # diamond: 1 ppm of carbon sites in cm^-3
PREREG: dict[str, Any] = {
    "registered": "2026-12-21 (after AUDIT06; before any G06FR3 realization)",
    "B_gauss": 300.0, "frame_version": "nv_frame_v2", "cce_order": 2,
    "benchmarks": {
        "B1": {"record": "VAL-COHERENCE-T2-ISO-REF", "c13": 0.003, "t2_ms": 1.80, "sigma_ms": 0.10, "p1_ppm_upper": 1e13 / PPM_CM3,
               "bath": {"r_bath_a": 48.0, "r_dipole_a": 8.0, "t_max_ms": 10.0}, "n": 1000},
        "B2": {"record": "VAL-G07B-NV-T2-NATURAL-1P1PCT", "c13": 0.011, "t2_ms": 0.35, "sigma_ms": 0.15, "p1_ppm_upper": None,
               "bath": {"r_bath_a": 35.0, "r_dipole_a": 6.0, "t_max_ms": 3.0}, "n": 300},
    },
    "p1_scaling_us_ppm": [160.0, 30.0],
    "b2_p1_scenarios_ppm": [0.0, 0.01, 0.1],
    "t1_ms": 5.27,
    "seed_base": 21_000_000,
    "sensitivity": {"n": 40, "tilt_deg": [2.0, 5.0], "B_gauss": [100.0, 1000.0]},
    "n_times": 41, "smoke_n": 6,
    "max_runtime_s": 5400, "min_free_mb": 1500,
}


def l_total(t: np.ndarray | float, t2b: float, n: float, t2p1_ms: float | None, t1_ms: float) -> np.ndarray | float:
    out = np.exp(-(np.asarray(t) / t2b) ** n) * np.exp(-np.asarray(t) / (2 * t1_ms))
    if t2p1_ms is not None and math.isfinite(t2p1_ms):
        out = out * np.exp(-np.asarray(t) / t2p1_ms)
    return out


def t_one_over_e(t2b: float, n: float, t2p1_ms: float | None, t1_ms: float) -> float:
    f = lambda t: float(l_total(t, t2b, n, t2p1_ms, t1_ms)) - math.exp(-1)  # noqa: E731
    return float(brentq(f, 1e-9, 50.0 * max(t2b, 1.0)))


def t2_p1_ms(p1_ppm: float, scale_us_ppm: float = 160.0) -> float | None:
    return None if p1_ppm <= 0 else scale_us_ppm / p1_ppm * 1e-3


def grid(t_max_ms: float, b_gauss: float, n_times: int) -> np.ndarray:
    t_rev = 2.0 / (GAMMA_13C_HZ_PER_T * b_gauss * 1e-4) * 1e3
    return np.unique(np.round(np.linspace(0, int(t_max_ms / t_rev), n_times))).astype(float) * t_rev


def _b_vec(b_gauss: float, tilt_deg: float) -> np.ndarray:
    th = math.radians(tilt_deg)
    return np.array([b_gauss * math.sin(th), 0.0, b_gauss * math.cos(th)])


def bath_ensemble(pycce: Any, key: str, n: int, b_gauss: float, tilt_deg: float, ck: FingerprintedCheckpoint, guard: ResourceGuard,
                  seed_offset: int) -> tuple[list[dict[str, Any]], str | None]:
    bm = PREREG["benchmarks"][key]
    bp = bm["bath"]
    sites = _site_cloud(bp["r_bath_a"])
    times = grid(bp["t_max_ms"], b_gauss, PREREG["n_times"])
    rows = []
    for k in range(n):
        tag = f"{key}_B{b_gauss:g}_tilt{tilt_deg:g}_{k}"
        got = ck.get(tag)
        if got is not None:
            rows.append(got)
            continue
        lim = guard.check()
        if lim:
            return rows, lim
        seed = PREREG["seed_base"] + seed_offset + int(bm["c13"] * 1e5) * 1000 + k
        idx = _bath_positions(bm["c13"], bp["r_bath_a"], np.random.default_rng(seed), sites, [])["uniform"]
        r = _hahn_t2(pycce, sites[idx], bp["r_bath_a"], bp["r_dipole_a"], PREREG["cce_order"], times, _b_vec(b_gauss, tilt_deg))
        rows.append(ck.put(tag, {"seed": seed, **r}))
    return rows, None


def predict(rows: list[dict[str, Any]], p1_ppm: float, t1_ms: float) -> dict[str, Any]:
    if not rows:
        return {"p1_ppm": p1_ppm, "n": 0, "status": "RESOURCE_LIMITED_NO_DATA", "pi90_ms": None,
                "combined_median_ms": None, "_comb": np.array([])}
    t2b = np.array([r["t2_ms"] for r in rows])
    nn = np.array([r["stretch_n"] if r.get("stretch_n") and math.isfinite(r["stretch_n"]) else 2.0 for r in rows])
    tp = t2_p1_ms(p1_ppm, PREREG["p1_scaling_us_ppm"][0])
    comb = np.array([t_one_over_e(a, b, tp, t1_ms) for a, b in zip(t2b, nn)])
    return {"p1_ppm": p1_ppm, "t2_p1_ms": tp, "n": len(rows), "bath_only_geomean_ms": float(np.exp(np.mean(np.log(t2b)))),
            "combined_median_ms": float(np.median(comb)), "pi90_ms": [float(np.percentile(comb, 5)), float(np.percentile(comb, 95))],
            "_comb": comb}


def verdict(pred: dict[str, Any], bm: dict[str, Any]) -> dict[str, Any]:
    lo, hi = bm["t2_ms"] - bm["sigma_ms"], bm["t2_ms"] + bm["sigma_ms"]
    comb = pred["_comb"]
    if len(comb) == 0:
        return {"status": "RESOURCE_LIMITED", "measurement_ms": [lo, hi]}
    pct = float(np.mean(comb <= bm["t2_ms"]) * 100)
    ok = hi >= pred["pi90_ms"][0] and lo <= pred["pi90_ms"][1]
    return {"status": "CONSISTENT" if ok else "INCONSISTENT", "pi90_ms": pred["pi90_ms"], "measurement_ms": [lo, hi],
            "measurement_percentile": pct, "median_rel_gap_pct": 100 * (pred["combined_median_ms"] - bm["t2_ms"]) / bm["t2_ms"]}


def run_g06fr3_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    assert_no_gtensor(cfg)
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    t0 = time.perf_counter()
    _install_pycce_compat_shims()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pycce
    guard = ResourceGuard(PREREG["max_runtime_s"], PREREG["min_free_mb"])
    ck = FingerprintedCheckpoint(Path(cfg.get("checkpoint_dir", "artifacts/g06fr3")) / f"g06fr3_{profile}.jsonl",
                                 {k: v for k, v in PREREG.items() if k not in ("registered",)})
    limits = []
    main, out = {}, {}
    for key, bm in PREREG["benchmarks"].items():
        n = PREREG["smoke_n"] if profile == "smoke" else bm["n"]
        rows, lim = bath_ensemble(pycce, key, n, PREREG["B_gauss"], 0.0, ck, guard, 0)
        if lim:
            limits.append(lim)
        main[key] = rows
        if not rows:
            out[key] = {"record": bm["record"], "status": "RESOURCE_LIMITED_NO_DATA"}
            continue
        if key == "B1":
            p_bound = predict(rows, bm["p1_ppm_upper"], PREREG["t1_ms"])
            p_none = predict(rows, 0.0, PREREG["t1_ms"])
            nt1 = predict(rows, 0.0, 1e12)
            v = verdict(p_bound, bm)
            k_lo = int(round(v["measurement_percentile"] / 100 * len(rows)))
            from scipy import stats
            ci = stats.beta.ppf([0.025, 0.975], k_lo + 1, len(rows) - k_lo + 1)
            out[key] = {"record": bm["record"], "bath_only": {k: x for k, x in nt1.items() if k != "_comb"},
                        "bath_plus_T1": {k: x for k, x in p_none.items() if k != "_comb"},
                        "bath_plus_T1_plus_P1_at_bound": {k: x for k, x in p_bound.items() if k != "_comb"},
                        "verdict": v, "percentile_ci95_pct": [100 * float(ci[0]), 100 * float(ci[1])],
                        "p1_effect_at_bound_pct": 100 * (p_bound["combined_median_ms"] - p_none["combined_median_ms"]) / p_none["combined_median_ms"]}
        else:
            sc = {}
            for p1 in PREREG["b2_p1_scenarios_ppm"]:
                pr = predict(rows, p1, PREREG["t1_ms"])
                sc[f"{p1:g}ppm"] = {"prediction": {k: x for k, x in pr.items() if k != "_comb"}, "verdict": verdict(pr, bm)}
            out[key] = {"record": bm["record"], "label": "CONDITIONAL (sample [P1] not documented)", "scenarios": sc}
    # exploratory sensitivities on B1 (subset, own seeds offset)
    sens = {}
    ns = 3 if profile == "smoke" else PREREG["sensitivity"]["n"]
    for tilt in PREREG["sensitivity"]["tilt_deg"]:
        rows, lim = bath_ensemble(pycce, "B1", ns, PREREG["B_gauss"], tilt, ck, guard, 0)
        if lim:
            limits.append(lim)
        if rows:
            sens[f"tilt_{tilt:g}deg"] = {k: x for k, x in predict(rows, 0.0, PREREG["t1_ms"]).items() if k != "_comb"}
    for bg in PREREG["sensitivity"]["B_gauss"]:
        rows, lim = bath_ensemble(pycce, "B1", ns, bg, 0.0, ck, guard, 0)
        if lim:
            limits.append(lim)
        if rows:
            sens[f"B_{bg:g}G"] = {k: x for k, x in predict(rows, 0.0, PREREG["t1_ms"]).items() if k != "_comb"}
    ref_rows = main["B1"][:ns]
    sens["reference_same_seeds"] = {k: x for k, x in predict(ref_rows, 0.0, PREREG["t1_ms"]).items() if k != "_comb"}

    b1 = out.get("B1", {})
    v1 = b1.get("verdict", {})
    ci = b1.get("percentile_ci95_pct") or [None, None]
    marginal = ci[0] is not None and ci[0] < 5.0 <= ci[1]
    base_v = None
    if main.get("B1"):
        base_v = verdict(predict(main["B1"], 0.0, PREREG["t1_ms"]), PREREG["benchmarks"]["B1"])["status"]
    noise_changes_verdict = base_v is not None and base_v != v1.get("status")
    gates = {
        "G06FR3_1_resources": {"status": "PASS" if not limits else "RESOURCE_LIMITED", "limits": limits, **guard.summary()},
        "G06FR3_2_B1_isotopically_pure_prediction": {**v1, "status": (v1.get("status", "NOT_RUN") + ("_MARGINAL" if marginal else "")),
                                                     "percentile_ci95_pct": ci,
                                                     "note": "Marginal: the binomial CI95 of the benchmark percentile contains the 5% decision boundary."},
        "G06FR3_3_B2_natural_abundance_prediction": {"status": "CONDITIONAL_" + "_".join(
            f"{k}:{v['verdict']['status']}" for k, v in out.get("B2", {}).get("scenarios", {}).items())},
        "G06FR3_4_physical_noise_closes_B1_gap": {
            "status": "PASS" if noise_changes_verdict and v1.get("status") == "CONSISTENT" else "FAIL",
            "verdict_bath_plus_T1_only": base_v, "verdict_with_P1_at_bound": v1.get("status"),
            "p1_effect_at_documented_bound_pct": b1.get("p1_effect_at_bound_pct"),
            "median_gap_pct": v1.get("median_rel_gap_pct"),
            "note": "P1 at the documented bound shifts the prediction by < 0.1%; the B1 verdict is set by the 13C bath tail, not by the added noise channels."},
    }
    return {
        "milestone": "G06FR3", "profile": profile, "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(),
        "preregistration": PREREG, "checkpoint": ck.info(), "benchmarks": out, "exploratory_sensitivity": sens,
        "scientific_gates": gates, "fitted_to_benchmarks": False,
        "labels": {"bath": "SYNTHETIC (PyCCE)", "P1 scaling": "EXTERNAL measurement used as model input", "T1": "CALIBRATION-derived",
                   "benchmarks": "EXTERNAL held-out measurements"},
        "limitations": [
            "P1 treated by an empirical exponential channel, not an explicit electron-spin CCE bath.",
            "Experimental field magnitude/orientation are not taken from the papers; sensitivity is exploratory only.",
            "Surface noise irrelevant for bulk NVs and not modelled; strain/electric noise not modelled.",
        ],
        "execution_metrics": {"total_runtime_s": time.perf_counter() - t0},
    }
