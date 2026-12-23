"""T-G08E: independently seeded, preregistered, revival-sampled geometry-controlled coherence experiment.

Purpose: T-G08D found a core-depletion gain (1.1% 13C, R = 15 A) only in a POST-HOC re-analysis on
13C-revival-sampled echo grids. G08E is the fresh, preregistered confirmation (D028).

Preregistration (frozen in ``research/experiments/G08E_PREREG.json`` with the SHA-256 of this file
and committed before any confirmatory realization was simulated):
  * Design: paired, exact-isotope-count, common-random-numbers (``genlc.g08d._bath_positions``):
    the geometry arm relocates every 13C inside r < R to a random free site with r >= R.
  * Endpoint: Hahn-echo T2 (stretched-exponential fit; 1/e fallback counted) on a grid where every
    echo time is an integer multiple of 2 T_L (13C bare-Larmor revival), B = 300 G || NV axis,
    NV frame (nv_frame_v2), PyCCE CCE-2, identical bath settings in both arms.
  * Confirmatory family (Holm): H2E (1.1%, R=15, PRIMARY), H1E (1.1%, R=10), H3E (0.3%, R=15).
    Exploratory: E2E (1.1%, R=20; dose-response), not in the Holm family.
  * Primary rule (unchanged from G08D, not relaxed): SUPPORTED iff Holm p < 0.05 (paired t on
    ln T2_geom - ln T2_unif), geometric-mean ratio > 1.10 and bootstrap 95% CI lower bound > 1.00.
    Secondary, stricter rule (new): bootstrap CI lower bound > 1.10 (margin superiority).
    Equivalence: TOST +/- 10% on the ratio. Otherwise INCONCLUSIVE / SIGNIFICANT_BUT_BELOW_10PCT.
  * Seeds: 12 000 000 + 1000*int(1e5 c) + k (disjoint from every earlier seed base: 1e6..11e6).
  * n = 300 pairs per concentration (power analysis in ``power_analysis``), robustness subset
    CCE-3 / r_dipole 8 A on 12 pairs (|d ln ratio| <= ln 1.05).
  * Resources: <= 2 h wall, >= 1500 MB free; RESOURCE_LIMITED reported, never silently truncated.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
from scipy import stats

from genlc.g05b import collect_provenance
from genlc.g06f import _install_pycce_compat_shims
from genlc.g08d import GAMMA_13C_HZ_PER_T, _bath_positions, _hahn_t2, _holm, _site_cloud
from genlc.resources import FingerprintedCheckpoint, ResourceGuard

PREREG: dict[str, Any] = {
    "id": "G08E",
    "registered": "2026-12-21",
    "B_gauss": 300.0,
    "frame_version": "nv_frame_v2",
    "cce_order": 2,
    "grid": "revival: t = m * 2 T_L, m = round(linspace(0, floor(t_max / 2T_L), 41))",
    "n_times": 41,
    "hypotheses": {
        "H2E": {"c13": 0.011, "r_dep_a": 15.0, "family": "confirmatory", "primary": True},
        "H1E": {"c13": 0.011, "r_dep_a": 10.0, "family": "confirmatory", "primary": False},
        "H3E": {"c13": 0.003, "r_dep_a": 15.0, "family": "confirmatory", "primary": False},
        "E2E": {"c13": 0.011, "r_dep_a": 20.0, "family": "exploratory", "primary": False},
    },
    "bath": {"0.011": {"r_bath_a": 35.0, "r_dipole_a": 6.0, "t_max_ms": 3.0},
             "0.003": {"r_bath_a": 48.0, "r_dipole_a": 8.0, "t_max_ms": 10.0}},
    "n_pairs": {"smoke": 4, "standard": 300},
    "seed_base": {"standard": 12_000_000, "smoke": 19_000_000},
    "robustness": {"n_pairs": 12, "seed_base": 13_000_000, "settings": {"ref": [2, 6.0], "o3": [3, 6.0], "rd8": [2, 8.0]},
                   "tolerance_ln": math.log(1.05)},
    "alpha_familywise": 0.05,
    "superiority_min_ratio": 1.10,
    "margin_superiority_ci_lower": 1.10,
    "equivalence_margin_ratio": 1.10,
    "bootstrap_resamples": 5000,
    "bootstrap_seed": 12_345,
    "min_free_memory_mb": 1500,
    "max_runtime_s": 7200,
    "planning_inputs": "G08D post-hoc revival sets: sd(ln ratio) 0.15-0.20, H2 ratio 1.11/1.17 (used only for power, not as data).",
}


def power_analysis(sd: float = 0.20, ratios: tuple[float, ...] = (1.11, 1.14, 1.17), n: int = 300) -> dict[str, Any]:
    """P(point ratio > 1.10 and Holm-adjusted (x3) one-sample t p < 0.05) under a normal model."""
    out = {}
    se = sd / math.sqrt(n)
    tcrit = stats.t.ppf(1 - 0.05 / 3 / 2, n - 1)
    for r in ratios:
        mu = math.log(r)
        p_point = float(stats.norm.cdf((mu - math.log(1.10)) / se))
        p_sig = float(stats.norm.cdf(mu / se - tcrit))
        out[f"{r:.2f}"] = {"p_point_above_1.10": p_point, "p_significant": p_sig, "p_both_approx": min(p_point, p_sig)}
    return {"sd_ln_assumed": sd, "n_pairs": n, "by_true_ratio": out,
            "note": "Point-estimate rule is underpowered when the true ratio is close to 1.10 by construction; reported, not tuned."}


def revival_times(t_max_ms: float, b_gauss: float, n_times: int) -> np.ndarray:
    t_rev = 2.0 / (GAMMA_13C_HZ_PER_T * b_gauss * 1e-4) * 1e3
    m_max = int(t_max_ms / t_rev)
    return np.unique(np.round(np.linspace(0, m_max, n_times))).astype(float) * t_rev


def _settings(c_key: str, profile: str) -> dict[str, Any]:
    bp = PREREG["bath"][c_key]
    return {"c13": c_key, "bath": bp, "B_gauss": PREREG["B_gauss"], "frame": PREREG["frame_version"],
            "order": PREREG["cce_order"], "grid": PREREG["grid"], "n_times": PREREG["n_times"],
            "seed_base": PREREG["seed_base"][profile],
            "r_deps": sorted({h["r_dep_a"] for h in PREREG["hypotheses"].values() if f"{h['c13']}" == c_key})}


def simulate(pycce: Any, profile: str, n_pairs: int, ckpt_dir: Path, guard: ResourceGuard) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    rows, limits, ck_info = [], [], {}
    b_vec = np.array([0.0, 0.0, PREREG["B_gauss"]])
    for c_key in PREREG["bath"]:
        st = _settings(c_key, profile)
        ck = FingerprintedCheckpoint(ckpt_dir / f"g08e_{profile}_c{c_key}.jsonl", st)
        bp = st["bath"]
        sites = _site_cloud(bp["r_bath_a"])
        times = revival_times(bp["t_max_ms"], PREREG["B_gauss"], PREREG["n_times"])
        for k in range(n_pairs):
            got = ck.get(k)
            if got is not None:
                rows.append(got)
                continue
            lim = guard.check()
            if lim:
                limits.append(lim)
                break
            seed = st["seed_base"] + int(float(c_key) * 1e5) * 1000 + k
            idx = _bath_positions(float(c_key), bp["r_bath_a"], np.random.default_rng(seed), sites, st["r_deps"])
            rec = {"c13": c_key, "k": k, "seed": seed, "arms": {}}
            for arm, ii in idx.items():
                rec["arms"][arm] = _hahn_t2(pycce, sites[ii], bp["r_bath_a"], bp["r_dipole_a"], PREREG["cce_order"], times, b_vec)
            rows.append(ck.put(k, rec))
        ck_info[c_key] = ck.info()
    return rows, limits, ck_info


def analyse(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rng = np.random.default_rng(PREREG["bootstrap_seed"])
    margin = math.log(PREREG["equivalence_margin_ratio"])
    res, pv = {}, {}
    for hid, h in PREREG["hypotheses"].items():
        c_key, arm = f"{h['c13']}", f"R{h['r_dep_a']:g}"
        recs = [r for r in rows if r.get("c13") == c_key and arm in r.get("arms", {})]
        if len(recs) < 3:
            res[hid] = {"status": "NOT_RUN", "n": len(recs)}
            continue
        g = np.array([r["arms"][arm]["t2_ms"] for r in recs])
        u = np.array([r["arms"]["uniform"]["t2_ms"] for r in recs])
        d = np.log(g) - np.log(u)
        n = len(d)
        mean, sd = float(np.mean(d)), float(np.std(d, ddof=1))
        se = sd / math.sqrt(n)
        boots = rng.choice(d, size=(PREREG["bootstrap_resamples"], n), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p_tost = float(max(1 - stats.t.cdf((mean + margin) / se, n - 1), stats.t.cdf((mean - margin) / se, n - 1)))
        res[hid] = {
            "family": h["family"], "primary": h["primary"], "c13_pct": 100 * h["c13"], "r_dep_a": h["r_dep_a"], "n_pairs": n,
            "t2_uniform_geomean_ms": float(np.exp(np.mean(np.log(u)))), "t2_geometry_geomean_ms": float(np.exp(np.mean(np.log(g)))),
            "ratio_geomean": math.exp(mean), "ratio_ci95_boot": [math.exp(lo), math.exp(hi)], "sd_paired_log_diff": sd,
            "paired_t_p": float(stats.ttest_1samp(d, 0.0).pvalue),
            "wilcoxon_p": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
            "tost_p_10pct": p_tost,
            "n_censored_curves": sum(1 for r in recs for a in ("uniform", arm) if r["arms"][a]["censored"]),
            "n_fit_fallbacks": sum(1 for r in recs for a in ("uniform", arm) if r["arms"][a]["estimator"] != "fit"),
            "count_matched_exactly": all(r["arms"]["uniform"]["n_spins"] == r["arms"][arm]["n_spins"] for r in recs),
        }
        if h["family"] == "confirmatory":
            pv[hid] = res[hid]["paired_t_p"]
    holm = _holm(pv)
    for hid, r in res.items():
        if r.get("status") == "NOT_RUN":
            continue
        r["holm_p"] = holm.get(hid)
        p = r["holm_p"] if r["holm_p"] is not None else r["paired_t_p"]
        if p < PREREG["alpha_familywise"] and r["ratio_geomean"] > PREREG["superiority_min_ratio"] and r["ratio_ci95_boot"][0] > 1.0:
            v = "SUPERIORITY_SUPPORTED"
        elif r["tost_p_10pct"] < 0.05:
            v = "EQUIVALENT_WITHIN_10PCT"
        elif p < PREREG["alpha_familywise"] and r["ratio_geomean"] > 1.0:
            v = "SIGNIFICANT_BUT_BELOW_10PCT"
        elif p < PREREG["alpha_familywise"]:
            v = "SIGNIFICANT_WORSE"
        else:
            v = "INCONCLUSIVE"
        r["verdict_primary_rule"] = v
        r["margin_superiority_ci_lower_gt_1.10"] = bool(r["ratio_ci95_boot"][0] > PREREG["margin_superiority_ci_lower"])
    return res


def robustness(pycce: Any, profile: str) -> dict[str, Any]:
    rb = PREREG["robustness"]
    n = 2 if profile == "smoke" else rb["n_pairs"]
    c_key, r_dep = "0.011", 15.0
    bp = PREREG["bath"][c_key]
    sites = _site_cloud(bp["r_bath_a"])
    times = revival_times(bp["t_max_ms"], PREREG["B_gauss"], PREREG["n_times"])
    b_vec = np.array([0.0, 0.0, PREREG["B_gauss"]])
    logs: dict[str, list[float]] = {k: [] for k in rb["settings"]}
    for k in range(n):
        idx = _bath_positions(0.011, bp["r_bath_a"], np.random.default_rng(rb["seed_base"] + k), sites, [r_dep])
        for name, (order, rd) in rb["settings"].items():
            u = _hahn_t2(pycce, sites[idx["uniform"]], bp["r_bath_a"], rd, order, times, b_vec)["t2_ms"]
            g = _hahn_t2(pycce, sites[idx["R15"]], bp["r_bath_a"], rd, order, times, b_vec)["t2_ms"]
            logs[name].append(math.log(g) - math.log(u))
    ref = float(np.mean(logs["ref"]))
    out = {name: {"ratio_geomean": math.exp(float(np.mean(v))), "delta_ln_vs_ref": float(np.mean(v)) - ref} for name, v in logs.items()}
    worst = max(abs(v["delta_ln_vs_ref"]) for v in out.values())
    return {"n_pairs": n, "settings": out, "worst_delta_ln": worst, "status": "PASS" if worst <= rb["tolerance_ln"] else "UNRESOLVED"}


def _primary_status(verdict: str | None) -> str:
    if verdict == "SUPERIORITY_SUPPORTED":
        return "PASS"
    if verdict in (None, "INCONCLUSIVE"):
        return "INCONCLUSIVE"
    return "FAIL"


def prereg_freeze_record() -> dict[str, Any]:
    code = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    blob = json.dumps(PREREG, sort_keys=True).encode()
    return {"prereg_sha256": hashlib.sha256(blob).hexdigest(), "g08e_py_sha256_lf": hashlib.sha256(code).hexdigest(),
            "preregistration": PREREG, "power_analysis": power_analysis()}


def verify_freeze(path: str | Path = "research/experiments/G08E_PREREG.json") -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"status": "NOT_FROZEN"}
    frozen = json.loads(p.read_text(encoding="utf-8"))
    now = prereg_freeze_record()
    ok_p = frozen["prereg_sha256"] == now["prereg_sha256"]
    ok_c = frozen["g08e_py_sha256_lf"] == now["g08e_py_sha256_lf"]
    return {"status": "PASS" if (ok_p and ok_c) else "FAIL", "prereg_hash_match": ok_p, "code_hash_match": ok_c,
            "frozen_prereg_sha256": frozen["prereg_sha256"]}


def run_g08e_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    t0 = time.perf_counter()
    freeze = verify_freeze()
    if profile == "standard" and freeze["status"] != "PASS":
        raise RuntimeError(f"G08E confirmatory run refused: preregistration freeze check {freeze}")
    _install_pycce_compat_shims()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pycce
    guard = ResourceGuard(PREREG["max_runtime_s"], PREREG["min_free_memory_mb"])
    n_pairs = PREREG["n_pairs"][profile]
    rows, limits, ck = simulate(pycce, profile, n_pairs, Path(cfg.get("checkpoint_dir", "artifacts/g08e")), guard)
    res = analyse(rows)
    rob = robustness(pycce, profile)
    prim = res.get("H2E", {})
    n_conf = sum(1 for h, r in res.items() if PREREG["hypotheses"][h]["family"] == "confirmatory" and r.get("verdict_primary_rule") == "SUPERIORITY_SUPPORTED")
    gates = {
        "G08E_0_preregistration_frozen_before_run": {"status": freeze["status"] if profile == "standard" else "NOT_APPLICABLE_SMOKE", **freeze},
        "G08E_1_exact_count_matching": {"status": "PASS" if all(r.get("count_matched_exactly") for r in res.values() if "count_matched_exactly" in r) else "FAIL"},
        "G08E_2_resources": {"status": "PASS" if not limits else "RESOURCE_LIMITED", "limits": limits, **guard.summary()},
        "G08E_3_primary_H2E": {"status": _primary_status(prim.get("verdict_primary_rule")),
                               "verdict": prim.get("verdict_primary_rule"), "ratio": prim.get("ratio_geomean"), "ci95": prim.get("ratio_ci95_boot"),
                               "holm_p": prim.get("holm_p"), "margin_superiority": prim.get("margin_superiority_ci_lower_gt_1.10")},
        "G08E_4_secondary_confirmatory": {h: res.get(h, {}).get("verdict_primary_rule") for h in ("H1E", "H3E")},
        "G08E_5_cce_robustness": {"status": rob["status"], "worst_delta_ln": rob["worst_delta_ln"]},
    }
    return {
        "milestone": "G08E", "profile": profile, "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(),
        "preregistration": PREREG, "freeze_check": freeze, "power_analysis": power_analysis(), "checkpoints": ck,
        "results": res, "robustness": rob, "scientific_gates": gates, "n_confirmatory_supported": n_conf,
        "labels": "SYNTHETIC (PyCCE CCE-2 nuclear-spin bath simulation); no experimental claim.",
        "limitations": [
            "13C nuclear bath only; no P1/electron bath, T1 or strain (see G06FR3 for physical noise).",
            "Depletion modelled as spatially sharp (MODEL_ASSUMPTION); fabrication is not addressed.",
            "Removing proximal 13C also removes candidate memory qubits (T-Q03/Q06 trade-off).",
            "Core-depletion / frozen-core ideas are known; no novelty claim.",
        ],
        "execution_metrics": {"total_runtime_s": time.perf_counter() - t0},
    }
