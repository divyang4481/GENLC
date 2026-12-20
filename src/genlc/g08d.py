"""T-G08D: statistically powered, exact-isotope-count controlled geometry study.

Supersedes the G08C geometry-vs-isotope comparison (see T-AUDIT05 C3/C4/C9). Preregistration:
``research/experiments/G08D.md`` (hypotheses, endpoint, tests, tolerances, seeds, resources).

Design (paired, common-random-numbers):
  For each realization k a *uniform* bath is drawn by sampling EXACTLY N = round(c * n_sites)
  13C sites without replacement from all diamond sites with 2.2 A < r <= r_bath around the NV.
  The matched *geometry* bath for depletion radius R is derived from the same draw: every 13C
  inside r < R is relocated to a uniformly chosen empty site with r >= R. Hence both baths have
  the identical 13C count N and identical outer-shell spins except the relocated ones.

Endpoint: Hahn-echo T2 (PyCCE CCE-2, identical r_bath, r_dipole, B, time grid) from a stretched
exponential fit; if the fit fails, the 1/e crossing is used (intention-to-analyse, counted). If
coherence has not fallen below 1/e within the window the realization is flagged CENSORED.

Primary analysis per hypothesis: paired t-test on d_k = ln T2_geom - ln T2_unif; Holm correction
across the confirmatory family; superiority requires Holm p < 0.05, geometric-mean ratio > 1.10
and bootstrap 95% CI lower bound > 1.00 in BOTH the discovery and the independent confirmation
set (disjoint seeds). Equivalence (TOST, +/-10% on the ratio) is reported for null outcomes.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
from scipy import stats

from genlc.audit05 import diamond_bath_sites
from genlc.convergence import _measure_memory_mb
from genlc.g05b import collect_provenance
from genlc.g06f import _fit_stretched_exp_t2, _install_pycce_compat_shims
from genlc.quantum_register import R_NV_FROM_CRYST

try:  # optional memory guard
    import psutil
except Exception:  # pragma: no cover
    psutil = None

PREREG: dict[str, Any] = {
    "B_gauss": 300.0,
    "B_direction": "[111] = NV axis = z of the NV frame (frame_version nv_frame_v2, AUDIT05 C12)",
    "frame_version": "nv_frame_v2",
    "cce_order": 2,
    "hypotheses": {
        "H1": {"c13": 0.011, "r_dep_a": 10.0, "family": "confirmatory"},
        "H2": {"c13": 0.011, "r_dep_a": 15.0, "family": "confirmatory"},
        "H3": {"c13": 0.003, "r_dep_a": 15.0, "family": "confirmatory"},
        "E1": {"c13": 0.003, "r_dep_a": 25.0, "family": "exploratory"},
    },
    "bath": {"0.011": {"r_bath_a": 35.0, "r_dipole_a": 6.0, "t_max_ms": 3.0},
             "0.003": {"r_bath_a": 48.0, "r_dipole_a": 8.0, "t_max_ms": 10.0}},
    "n_times": 41,
    "n_pairs": {"smoke": 4, "standard": 100, "extended": 160},
    "seed_base": {"discovery": 1_000_000, "confirmation": 2_000_000},
    "alpha_familywise": 0.05,
    "superiority_min_ratio": 1.10,
    "equivalence_margin_ratio": 1.10,
    "bootstrap_resamples": 5000,
    "min_free_memory_mb": 1500,
    "max_runtime_s": 4 * 3600,
}


def _bath_positions(c13: float, r_bath: float, rng: np.random.Generator, sites: np.ndarray, r_deps: list[float]) -> dict[str, np.ndarray]:
    """Return index arrays (into ``sites``) for the uniform bath and each matched depleted bath."""
    n_sites = len(sites)
    n = int(round(c13 * n_sites))
    uni = rng.choice(n_sites, size=n, replace=False)
    out = {"uniform": np.sort(uni)}
    d = np.linalg.norm(sites, axis=1)
    occupied = np.zeros(n_sites, dtype=bool)
    occupied[uni] = True
    for r_dep in r_deps:
        inside = uni[d[uni] < r_dep]
        keep = uni[d[uni] >= r_dep]
        free = np.where((~occupied) & (d >= r_dep))[0]
        moved = rng.choice(free, size=len(inside), replace=False) if len(inside) else np.array([], dtype=int)
        geo = np.sort(np.concatenate([keep, moved]))
        assert len(geo) == n
        out[f"R{r_dep:g}"] = geo
    return out


def _site_cloud(r_bath: float, a0: float = 3.567) -> np.ndarray:
    """Cartesian positions of diamond sites with 2.2 < r <= r_bath (NV vacancy site at origin)."""
    basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0],
                      [.25, .25, .25], [.25, .75, .75], [.75, .25, .75], [.75, .75, .25]], dtype=float)
    n = int(math.ceil(r_bath / a0)) + 1
    g = np.arange(-n, n + 1)
    cells = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    pts = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 3) * a0
    dd = np.linalg.norm(pts, axis=1)
    m = (dd > 2.2) & (dd <= r_bath)
    assert int(m.sum()) == len(diamond_bath_sites(r_bath, 2.2, a0))
    # T-AUDIT05 C12: express sites in the NV frame (z || [111]) so that the electron quantization
    # axis (alpha/beta given as Sz vectors) is the NV axis and B can be applied along it.
    return pts[m] @ R_NV_FROM_CRYST.T


def _hahn_t2(pycce: Any, xyz: np.ndarray, r_bath: float, r_dipole: float, order: int, times_ms: np.ndarray, b_vec: np.ndarray) -> dict[str, Any]:
    bath = pycce.BathArray(array=xyz, names=np.array(["13C"] * len(xyz)))
    center = pycce.CenterArray(spin=1, position=np.zeros(3), alpha=np.array([0, 0, 1]), beta=np.array([0, 1, 0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = pycce.Simulator(spin=center, bath=bath, order=order, r_bath=r_bath, r_dipole=r_dipole,
                               magnetic_field=b_vec, pulses=1)
        coh = np.real(np.asarray(calc.compute(times_ms, method="cce", quantity="coherence"), dtype=float))
    fit = _fit_stretched_exp_t2(times_ms, coh)
    censored = bool(np.min(np.abs(coh)) > math.e ** -1)
    used = "fit" if (math.isfinite(fit.get("fit_rmse", float("nan"))) and fit["t2_ms"] > 0) else "inv_e_crossing"
    t2 = fit["t2_ms"] if used == "fit" else fit["t_1e_crossing_ms"]
    return {"t2_ms": float(t2), "estimator": used, "censored": censored, "stretch_n": fit.get("stretch_n"),
            "fit_rmse": fit.get("fit_rmse"), "n_spins": int(len(xyz))}


def _mem_ok(min_mb: float) -> bool:
    if psutil is None:
        return True
    return psutil.virtual_memory().available / 1024 ** 2 >= min_mb


def run_realizations(set_name: str, n_pairs: int, ckpt_dir: Path, pycce: Any, deadline: float) -> list[dict[str, Any]]:
    """Run (resumably) all paired realizations for one dataset (discovery | confirmation)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / f"{set_name}.jsonl"
    done: dict[tuple[str, int], dict[str, Any]] = {}
    if ckpt.exists():
        for ln in ckpt.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[(r["c13"], r["k"])] = r
    b_vec = np.array([0.0, 0.0, PREREG["B_gauss"]])  # along the NV axis (NV frame)
    by_c: dict[str, list[float]] = {}
    for h in PREREG["hypotheses"].values():
        by_c.setdefault(f"{h['c13']}", []).append(h["r_dep_a"])
    rows = []
    with ckpt.open("a", encoding="utf-8") as fh:
        for c_key, r_deps in by_c.items():
            bp = PREREG["bath"][c_key]
            sites = _site_cloud(bp["r_bath_a"])
            times = np.linspace(0.0, bp["t_max_ms"], PREREG["n_times"])
            for k in range(n_pairs):
                if (c_key, k) in done:
                    rows.append(done[(c_key, k)])
                    continue
                if time.time() > deadline:
                    return rows + [{"status": "RESOURCE_LIMITED_TIME"}]
                if not _mem_ok(PREREG["min_free_memory_mb"]):
                    return rows + [{"status": "RESOURCE_LIMITED_MEMORY"}]
                seed = PREREG["seed_base"][set_name] + int(float(c_key) * 1e5) * 1000 + k
                rng = np.random.default_rng(seed)
                idx = _bath_positions(float(c_key), bp["r_bath_a"], rng, sites, sorted(set(r_deps)))
                rec = {"set": set_name, "c13": c_key, "k": k, "seed": seed, "n_sites": int(len(sites)), "arms": {}}
                for arm, ii in idx.items():
                    rec["arms"][arm] = _hahn_t2(pycce, sites[ii], bp["r_bath_a"], bp["r_dipole_a"], PREREG["cce_order"], times, b_vec)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                rows.append(rec)
    return rows


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def analyse(rows: list[dict[str, Any]], seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    res: dict[str, Any] = {}
    pv: dict[str, float] = {}
    margin = math.log(PREREG["equivalence_margin_ratio"])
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
        t_p = float(stats.ttest_1samp(d, 0.0).pvalue)
        w_p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        boots = np.array([np.mean(rng.choice(d, size=n, replace=True)) for _ in range(PREREG["bootstrap_resamples"])])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        # TOST on log ratio with +/- ln(1.10)
        t_lo = (mean + margin) / se
        t_hi = (mean - margin) / se
        p_tost = float(max(1 - stats.t.cdf(t_lo, n - 1), stats.t.cdf(t_hi, n - 1)))
        cens = sum(1 for r in recs for a in ("uniform", arm) if r["arms"][a]["censored"])
        fallback = sum(1 for r in recs for a in ("uniform", arm) if r["arms"][a]["estimator"] != "fit")
        res[hid] = {
            "family": h["family"], "c13_pct": 100 * h["c13"], "r_dep_a": h["r_dep_a"], "n_pairs": n,
            "t2_uniform_geomean_ms": float(np.exp(np.mean(np.log(u)))),
            "t2_geometry_geomean_ms": float(np.exp(np.mean(np.log(g)))),
            "ratio_geomean": float(math.exp(mean)), "ratio_ci95_boot": [float(math.exp(lo)), float(math.exp(hi))],
            "sd_paired_log_diff": sd, "paired_t_p": t_p, "wilcoxon_p": w_p, "tost_p_10pct": p_tost,
            "n_censored_curves": cens, "n_fit_fallbacks": fallback,
            "count_matched_exactly": all(r["arms"]["uniform"]["n_spins"] == r["arms"][arm]["n_spins"] for r in recs),
        }
        if h["family"] == "confirmatory":
            pv[hid] = t_p
    holm = _holm(pv)
    for hid, r in res.items():
        if r.get("status") == "NOT_RUN":
            continue
        r["holm_p"] = holm.get(hid)
        p_use = r["holm_p"] if r["holm_p"] is not None else r["paired_t_p"]
        if p_use < PREREG["alpha_familywise"] and r["ratio_geomean"] > PREREG["superiority_min_ratio"] and r["ratio_ci95_boot"][0] > 1.0:
            v = "SUPERIORITY_SUPPORTED"
        elif r["tost_p_10pct"] < 0.05:
            v = "EQUIVALENT_WITHIN_10PCT"
        elif p_use < PREREG["alpha_familywise"] and r["ratio_geomean"] > 1.0:
            v = "SIGNIFICANT_BUT_BELOW_10PCT"
        elif p_use < PREREG["alpha_familywise"]:
            v = "SIGNIFICANT_WORSE"
        else:
            v = "INCONCLUSIVE"
        r["verdict"] = v
    return res


def convergence_check(pycce: Any, n_pairs: int = 8, seed_base: int = 3_000_000) -> dict[str, Any]:
    """Preregistered CCE robustness of the paired ratio (H2 setting, 1.1%): r_dipole 6->8 A, order 2->3.

    Criterion: |ln ratio(alt) - ln ratio(ref)| <= ln(1.05) for the geometric-mean ratio.
    """
    c_key, r_dep = "0.011", 15.0
    bp = PREREG["bath"][c_key]
    sites = _site_cloud(bp["r_bath_a"])
    times = np.linspace(0.0, bp["t_max_ms"], PREREG["n_times"])
    b_vec = np.array([0.0, 0.0, PREREG["B_gauss"]])  # along the NV axis (NV frame)
    settings = {"ref_o2_rd6": (2, 6.0), "o2_rd8": (2, 8.0), "o3_rd6": (3, 6.0)}
    logs: dict[str, list[float]] = {k: [] for k in settings}
    t_run: dict[str, float] = {k: 0.0 for k in settings}
    for k in range(n_pairs):
        rng = np.random.default_rng(seed_base + k)
        idx = _bath_positions(0.011, bp["r_bath_a"], rng, sites, [r_dep])
        for name, (order, rd) in settings.items():
            t0 = time.perf_counter()
            u = _hahn_t2(pycce, sites[idx["uniform"]], bp["r_bath_a"], rd, order, times, b_vec)["t2_ms"]
            g = _hahn_t2(pycce, sites[idx[f"R{r_dep:g}"]], bp["r_bath_a"], rd, order, times, b_vec)["t2_ms"]
            t_run[name] += time.perf_counter() - t0
            logs[name].append(math.log(g) - math.log(u))
    ref = float(np.mean(logs["ref_o2_rd6"]))
    out = {"n_pairs": n_pairs, "tolerance_ln": math.log(1.05), "settings": {}}
    for name in settings:
        m = float(np.mean(logs[name]))
        out["settings"][name] = {"ratio_geomean": math.exp(m), "delta_ln_vs_ref": m - ref, "runtime_s": t_run[name]}
    worst = max(abs(v["delta_ln_vs_ref"]) for v in out["settings"].values())
    out["status"] = "PASS" if worst <= math.log(1.05) else "UNRESOLVED"
    return out


GAMMA_13C_HZ_PER_T = 10.7084e6


def _revival_set(pycce: Any, n_pairs: int, seed_base: int, set_name: str) -> list[dict[str, Any]]:
    b_vec = np.array([0.0, 0.0, PREREG["B_gauss"]])  # along the NV axis (NV frame)
    t_rev_ms = 2.0 / (GAMMA_13C_HZ_PER_T * PREREG["B_gauss"] * 1e-4) * 1e3
    rows = []
    by_c: dict[str, list[float]] = {}
    for h in PREREG["hypotheses"].values():
        if h["family"] == "confirmatory":
            by_c.setdefault(f"{h['c13']}", []).append(h["r_dep_a"])
    for c_key, r_deps in by_c.items():
        bp = PREREG["bath"][c_key]
        sites = _site_cloud(bp["r_bath_a"])
        m_max = int(bp["t_max_ms"] / t_rev_ms)
        times = np.unique(np.round(np.linspace(0, m_max, PREREG["n_times"]))).astype(float) * t_rev_ms
        for k in range(n_pairs):
            seed = seed_base + int(float(c_key) * 1e5) * 1000 + k
            rng = np.random.default_rng(seed)
            idx = _bath_positions(float(c_key), bp["r_bath_a"], rng, sites, sorted(set(r_deps)))
            rec = {"set": set_name, "c13": c_key, "k": k, "seed": seed, "arms": {}}
            for arm, ii in idx.items():
                rec["arms"][arm] = _hahn_t2(pycce, sites[ii], bp["r_bath_a"], bp["r_dipole_a"], PREREG["cce_order"], times, b_vec)
            rows.append(rec)
    return rows


def revival_sampled_check(pycce: Any, n_pairs: int = 60) -> dict[str, Any]:
    """Post-hoc ESEEM-artifact check (added after the preregistered discovery analysis; reported as such).

    Proximal 13C produce deep electron-spin-echo envelope modulation (ESEEM) at the 13C Larmor
    period T_L. On the coarse preregistered grid those modulations alias into the fitted decay.
    Here every echo time is an integer multiple of 2*T_L (bare-Larmor revival), which removes the
    modulation from weakly coupled spins. The paired ratio is re-estimated in TWO new independent
    seed sets (revival-discovery 4e6, revival-confirmation 6e6). A hypothesis is ROBUST only if it
    is SUPERIORITY_SUPPORTED (Holm p<0.05, ratio>1.10, CI lower >1) in both revival sets.
    """
    t_rev_ms = 2.0 / (GAMMA_13C_HZ_PER_T * PREREG["B_gauss"] * 1e-4) * 1e3
    sets = {"revival_discovery": 4_000_000, "revival_confirmation": 6_000_000}
    res = {}
    for name, base in sets.items():
        a = analyse(_revival_set(pycce, n_pairs, base, name), seed=13)
        res[name] = {k: v for k, v in a.items() if PREREG["hypotheses"][k]["family"] == "confirmatory"}
    robust = {}
    for hid in res["revival_discovery"]:
        va = res["revival_discovery"][hid].get("verdict")
        vb = res["revival_confirmation"].get(hid, {}).get("verdict")
        robust[hid] = {"revival_discovery": va, "revival_confirmation": vb, "survives": va == vb == "SUPERIORITY_SUPPORTED"}
    return {"revival_period_ms": t_rev_ms, "n_pairs_per_set": n_pairs, "results": res, "robustness": robust,
            "status": "ADVANTAGE_SURVIVES_ALL" if all(v["survives"] for v in robust.values()) else
                      ("ADVANTAGE_SURVIVES_PARTIAL" if any(v["survives"] for v in robust.values()) else "ADVANTAGE_NOT_ROBUST")}


def run_g08d_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    t0 = time.perf_counter()
    deadline = time.time() + float(cfg.get("max_runtime_s", PREREG["max_runtime_s"]))
    shims = _install_pycce_compat_shims()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pycce
    n_pairs = int(cfg.get("n_pairs", PREREG["n_pairs"][profile]))
    ckpt = Path(cfg.get("checkpoint_dir", f"artifacts/g08d/checkpoints_{profile}_{PREREG['frame_version']}"))
    disc_rows = run_realizations("discovery", n_pairs, ckpt, pycce, deadline)
    disc = analyse([r for r in disc_rows if "arms" in r])
    # Hypotheses and thresholds are fixed in PREREG; the confirmation set uses disjoint seeds.
    conf_rows = run_realizations("confirmation", n_pairs, ckpt, pycce, deadline)
    conf = analyse([r for r in conf_rows if "arms" in r], seed=11)
    limited = [r["status"] for r in disc_rows + conf_rows if "status" in r]
    conv = convergence_check(pycce, n_pairs=int(cfg.get("convergence_pairs", 3 if profile == "smoke" else 8)))
    revival = revival_sampled_check(pycce, n_pairs=int(cfg.get("revival_pairs", 4 if profile == "smoke" else 60)))

    final = {}
    for hid in PREREG["hypotheses"]:
        a, b = disc.get(hid, {}), conf.get(hid, {})
        va, vb = a.get("verdict"), b.get("verdict")
        if va == vb == "SUPERIORITY_SUPPORTED":
            fv = "GEOMETRY_ADVANTAGE_CONFIRMED"
        elif va == "SUPERIORITY_SUPPORTED" and vb != "SUPERIORITY_SUPPORTED":
            fv = "NOT_REPLICATED"
        elif va == vb == "EQUIVALENT_WITHIN_10PCT":
            fv = "NULL_CONFIRMED_EQUIVALENT"
        elif va and vb and va == vb:
            fv = f"CONSISTENT_{va}"
        else:
            fv = f"MIXED_{va}_vs_{vb}"
        final[hid] = {"discovery": va, "confirmation": vb, "final": fv}

    n_conf_adv = sum(1 for h, v in final.items() if PREREG["hypotheses"][h]["family"] == "confirmatory" and v["final"] == "GEOMETRY_ADVANTAGE_CONFIRMED")
    n_robust = sum(1 for h, v in revival["robustness"].items() if v["survives"] and final.get(h, {}).get("final") == "GEOMETRY_ADVANTAGE_CONFIRMED")
    robust_ids = [h for h, v in revival["robustness"].items() if v["survives"] and final.get(h, {}).get("final") == "GEOMETRY_ADVANTAGE_CONFIRMED"]
    gates = {
        "G08D_1_exact_count_matching": {"status": "PASS" if all(v.get("count_matched_exactly") for s in (disc, conf) for v in s.values() if "count_matched_exactly" in v) else "FAIL"},
        "G08D_2_powered_design": {"status": "PASS" if not limited else "RESOURCE_LIMITED", "n_pairs_per_set": n_pairs, "limits": limited},
        "G08D_4_cce_robustness_of_ratio": {"status": conv["status"]},
        "G08D_5_posthoc_eseem_revival_check": {"status": revival["status"], "detail": f"{n_robust}/3 confirmed hypotheses ({robust_ids}) survive revival-sampled re-estimation in two fresh seed sets (post-hoc)."},
        "G08D_3_confirmatory_geometry_advantage": {
            "status": "ADVANTAGE_CONFIRMED" if n_conf_adv else "NO_CONFIRMED_ADVANTAGE",
            "detail": f"{n_conf_adv}/3 confirmatory hypotheses replicated superiority (Holm p<0.05, ratio>1.10, CI>1) in both sets.",
        },
    }
    return {
        "milestone": "G08D",
        "profile": profile,
        "status": "EXECUTED_SEE_GATES",
        "provenance": collect_provenance(),
        "pycce_compat_shims": shims,
        "preregistration": PREREG,
        "scientific_gates": gates,
        "discovery": disc,
        "confirmation": conf,
        "final_verdicts": final,
        "cce_convergence_check": conv,
        "posthoc_revival_sampled_check": revival,
        "material_superiority_gate": ("OPEN_FOR_CONFIRMED_AND_ROBUST_HYPOTHESES_ONLY" if n_robust else "CLOSED_NO_GEOMETRY_SUPERIORITY_CLAIM"),
        "n_confirmed_and_robust": n_robust,
        "robust_hypotheses": robust_ids,
        "supersedes": "G08C comparisons (AUDIT05 C3, C4, C9)",
        "limitations": [
            "Nuclear 13C bath only (CCE-2, point dipole); no P1/electron-spin bath, no T1, no strain.",
            "Single B = 300 G along [111]; Hahn echo only.",
            "Synthetic numerical study; not an experimental measurement.",
            "Removing proximal 13C also removes strongly coupled spins that produce ESEEM and that are themselves candidate memory qubits (see T-Q03); the T2 endpoint does not price that trade-off.",
            "Depleted-core geometries are a known concept (spin-bath 'frozen core'/proximal-spin removal); no novelty is claimed.",
        ],
        "execution_metrics": {"total_runtime_s": time.perf_counter() - t0, "rss_after_mb": _measure_memory_mb()},
    }


def summarize_g08d(data: dict[str, Any]) -> dict[str, Any]:
    return data
