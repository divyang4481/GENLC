"""T-G06FR2: improved independent prediction of single-NV Hahn-echo T2 at 0.3% 13C.

G06F/G06FR compared ONE ensemble-mean prediction (bath T2 combined with T1 by adding rates) with
the single-NV measurement 1.80 +/- 0.10 ms (Balasubramanian 2009, VAL-COHERENCE-T2-ISO-REF) and
found +47%. Three implementation issues are corrected here WITHOUT fitting to that benchmark:

  1. Composition: rate addition 1/T2 = 1/T2b + 1/(2T1) is exact only for two simple exponentials.
     The bath decay is stretched (n ~ 2-3); the combined echo L(t) = exp(-(t/T2b)^n) * exp(-t/(2T1))
     is solved for its 1/e time instead.
  2. Single-NV vs ensemble: a single NV samples ONE bath configuration; the comparison must be to
     the predictive distribution over independent bath realizations, not to the mean.
  3. ESEEM aliasing (found in T-G08D): echo times are placed on 13C Larmor revivals.

Preregistered criterion: the measurement (with its 1 sigma) overlaps the central 90% single-NV
predictive interval -> CONSISTENT; otherwise INCONSISTENT. P1 / surface / external noise remain
unmodelled (sample [P1] < 1e13 cm^-3 is only an upper bound), and the field B = 300 G || NV is a
modelling choice (the experiment's field is not taken from the paper here).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
from scipy.optimize import brentq

from genlc.g05b import collect_provenance
from genlc.g06f import _install_pycce_compat_shims
from genlc.g08d import GAMMA_13C_HZ_PER_T, PREREG as G08D_PREREG, _bath_positions, _hahn_t2, _site_cloud

T1_MS = 5.27   # phenomenological room-temperature T1 used since G06F (Jarmola 2012 registry; not fitted here)
EXP = {"t2_ms": 1.80, "sigma_ms": 0.10, "record": "VAL-COHERENCE-T2-ISO-REF"}


def combined_t2(t2b_ms: float, n: float, t1_ms: float = T1_MS) -> float:
    f = lambda t: (t / t2b_ms) ** n + t / (2.0 * t1_ms) - 1.0  # noqa: E731
    return float(brentq(f, 1e-9, 10.0 * max(t2b_ms, 2.0 * t1_ms)))


def rate_added_t2(t2b_ms: float, t1_ms: float = T1_MS) -> float:
    return 1.0 / (1.0 / t2b_ms + 1.0 / (2.0 * t1_ms))


def run_g06fr2_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    t0 = time.perf_counter()
    _install_pycce_compat_shims()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pycce
    n_real = int(cfg.get("n_realizations", 8 if profile == "smoke" else 200))
    c13, r_bath, r_dip = 0.003, 48.0, 8.0
    b_vec = np.array([0.0, 0.0, G08D_PREREG["B_gauss"]])  # along NV axis (NV frame; AUDIT05 C12)
    t_rev = 2.0 / (GAMMA_13C_HZ_PER_T * G08D_PREREG["B_gauss"] * 1e-4) * 1e3
    times = np.unique(np.round(np.linspace(0, int(10.0 / t_rev), 41))).astype(float) * t_rev
    sites = _site_cloud(r_bath)
    rows = []
    ckpt = Path(cfg.get("checkpoint", f"artifacts/g06fr2/realizations_{profile}_nv_frame_v2.jsonl"))
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if ckpt.exists():
        for ln in ckpt.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            done[r["k"]] = r
    with ckpt.open("a", encoding="utf-8") as fh:
        for k in range(n_real):
            if k in done:
                rows.append(done[k])
                continue
            rng = np.random.default_rng(7_000_000 + k)
            idx = _bath_positions(c13, r_bath, rng, sites, [])["uniform"]
            res = _hahn_t2(pycce, sites[idx], r_bath, r_dip, 2, times, b_vec)
            rec = {"k": k, **res}
            fh.write(json.dumps(rec) + "\n")
            rows.append(rec)
    t2b = np.array([r["t2_ms"] for r in rows])
    nn = np.array([r["stretch_n"] if r["stretch_n"] and math.isfinite(r["stretch_n"]) else 2.0 for r in rows])
    comb = np.array([combined_t2(a, b) for a, b in zip(t2b, nn)])
    rate = np.array([rate_added_t2(a) for a in t2b])
    pi90 = [float(np.percentile(comb, 5)), float(np.percentile(comb, 95))]
    exp_lo, exp_hi = EXP["t2_ms"] - EXP["sigma_ms"], EXP["t2_ms"] + EXP["sigma_ms"]
    consistent = exp_hi >= pi90[0] and exp_lo <= pi90[1]
    pct = float(np.mean(comb <= EXP["t2_ms"]) * 100.0)

    # CCE robustness on a subset: order 2 -> 3 and r_bath 48 -> 60 A (same placements inside 48 A + extra shell)
    n_sub = 4 if profile == "smoke" else 8
    sub = {"o2_rb48": [], "o3_rb48": [], "o2_rb60": []}
    sites60 = _site_cloud(60.0)
    for k in range(n_sub):
        rng = np.random.default_rng(8_000_000 + k)
        idx60 = _bath_positions(c13, 60.0, rng, sites60, [])["uniform"]
        xyz60 = sites60[idx60]
        xyz48 = xyz60[np.linalg.norm(xyz60, axis=1) <= r_bath]
        sub["o2_rb48"].append(_hahn_t2(pycce, xyz48, r_bath, r_dip, 2, times, b_vec)["t2_ms"])
        sub["o3_rb48"].append(_hahn_t2(pycce, xyz48, r_bath, r_dip, 3, times, b_vec)["t2_ms"])
        sub["o2_rb60"].append(_hahn_t2(pycce, xyz60, 60.0, r_dip, 2, times, b_vec)["t2_ms"])
    ref = np.mean(np.log(sub["o2_rb48"]))
    conv = {k: {"geomean_ms": float(np.exp(np.mean(np.log(v)))), "rel_vs_ref": float(np.exp(np.mean(np.log(v)) - ref) - 1)} for k, v in sub.items()}
    conv_ok = all(abs(v["rel_vs_ref"]) <= 0.05 for v in conv.values())

    prior = json.loads(Path("reports/g06fr_decoherence_budget.json").read_text(encoding="utf-8")) if Path("reports/g06fr_decoherence_budget.json").exists() else {}
    gates = {
        "G06FR2_1_cce_convergence": {"status": "PASS" if conv_ok else "UNRESOLVED", "detail": conv, "tolerance_rel": 0.05},
        "G06FR2_2_single_nv_predictive_interval": {"status": "CONSISTENT" if consistent else "INCONSISTENT",
                                                    "pi90_ms": pi90, "measurement_ms": [exp_lo, exp_hi], "measurement_percentile": pct},
        "G06FR2_3_composition_rule_effect": {"status": "REPORTED",
                                              "geomean_rate_added_ms": float(np.exp(np.mean(np.log(rate)))),
                                              "geomean_exact_composition_ms": float(np.exp(np.mean(np.log(comb))))},
    }
    return {
        "milestone": "G06FR2", "profile": profile, "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(),
        "benchmark": EXP, "fitted_to_benchmark": False, "t1_ms_phenomenological": T1_MS,
        "settings": {"c13": c13, "r_bath_a": r_bath, "r_dipole_a": r_dip, "cce_order": 2, "B_gauss": G08D_PREREG["B_gauss"],
                     "echo_times": "13C bare-Larmor revivals (2*T_L multiples)", "n_realizations": len(rows), "seed_base": 7_000_000},
        "bath_only": {"geomean_ms": float(np.exp(np.mean(np.log(t2b)))), "p5_ms": float(np.percentile(t2b, 5)), "p95_ms": float(np.percentile(t2b, 95)),
                      "median_stretch_n": float(np.median(nn))},
        "combined_single_nv": {"geomean_ms": float(np.exp(np.mean(np.log(comb)))), "median_ms": float(np.median(comb)), "pi90_ms": pi90,
                               "rel_gap_of_median_vs_measurement_pct": float(100 * (np.median(comb) - EXP["t2_ms"]) / EXP["t2_ms"])},
        "prior_g06fr_gap_pct": 47.2,
        "prior_g06fr_note": prior.get("status"),
        "scientific_gates": gates,
        "limitations": [
            "P1 (<1e13 cm^-3 upper bound), surface and external field noise not modelled; T1 phenomenological.",
            "B = 300 G || NV is a modelling choice; ESEEM revival sampling assumes a well-aligned field.",
            "Hahn echo only; CCE-2 point-dipole 13C bath.",
        ],
        "execution_metrics": {"total_runtime_s": time.perf_counter() - t0},
    }
