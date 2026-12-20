"""T-G10A: controlled diamond-vs-4H-SiC nuclear-spin-bath coherence comparison (initiation).

Preregistration (research/experiments/G10A.md):
  Hosts / arms (exact isotope counts per species, independent seeds, n realizations each):
    D_nat     diamond NV, 1.1% 13C
    D_equal   diamond NV, 13C at the SAME total nuclear-spin number density as natural 4H-SiC
    S_nat     4H-SiC axial divacancy, 4.685% 29Si + 1.07% 13C (natural abundances)
    S_Si      4H-SiC, 29Si only;   S_C  4H-SiC, 13C only (mechanism decomposition)
  Matched controls: same B = 0.1 T along the defect axis (NV [111] / SiC c), CCE-2, r_bath, r_dipole,
  exclusion radius 2.2 A around the electron-spin centre, Hahn echo, identical time grid density.
  H1: T2(S_nat) / T2(D_equal) > 1.10 with Welch p < 0.05 on ln T2 (binary-crystal effect at matched density).
  H2: T2(S_nat) within +/-25% of the held-out measured 1.3 ms (Seo et al., Nat. Commun. 7, 12935 (2016),
      abstract value; NOT fitted, NOT used for calibration).
  H3: heteronuclear decoupling: 1/T2(S_nat) within 20% of 1/T2(S_Si) + 1/T2(S_C) (approximately independent baths).
Gate: any 'material superiority' statement requires H1 and the CCE convergence check to pass, and is
restricted to nuclear-bath-limited Hahn-echo T2 (no claims about optics, spin-phonon T1, or devices).
"""
from __future__ import annotations

import math
import time
from typing import Any
import warnings

import numpy as np
from scipy import stats

from genlc.g05b import collect_provenance
from genlc.g06f import _fit_stretched_exp_t2, _install_pycce_compat_shims
from genlc.quantum_register import R_NV_FROM_CRYST

A_SIC, C_SIC = 3.073, 10.053
SIC_FRAC = {"Si": [(0, 0, 0), (0, 0, 0.5), (1 / 3, 2 / 3, 0.25), (2 / 3, 1 / 3, 0.75)]}
SIC_FRAC["C"] = [(x, y, z + 3 / 16) for (x, y, z) in SIC_FRAC["Si"]]
NAT = {"29Si": 0.04685, "13C_sic": 0.0107, "13C_dia": 0.011}
PREREG = {"B_tesla": 0.1, "r_bath_a": 40.0, "r_dipole_a": 8.0, "cce_order": 2, "n_times": 41, "excl_a": 2.2,
          "n_real": {"smoke": 4, "standard": 40}, "seed_base": 9_000_000,
          "t_max_ms": {"D_nat": 3.0, "D_equal": 3.0, "S_nat": 6.0, "S_Si": 6.0, "S_C": 20.0},
          "h1_min_ratio": 1.10, "h2_benchmark_ms": 1.3, "h2_tol": 0.25, "h3_tol": 0.20, "conv_tol": 0.05}


def sic_sites(r_max: float) -> dict[str, np.ndarray]:
    """4H-SiC sites around an axial divacancy (V_Si at origin, V_C at (0,0,3c/16)); centre at bond midpoint."""
    a1 = np.array([A_SIC, 0, 0])
    a2 = np.array([-A_SIC / 2, A_SIC * math.sqrt(3) / 2, 0])
    a3 = np.array([0, 0, C_SIC])
    n = int(math.ceil(r_max / A_SIC)) + 2
    nz = int(math.ceil(r_max / C_SIC)) + 2
    centre = np.array([0, 0, 3 * C_SIC / 32])
    out = {}
    for sp, fr in SIC_FRAC.items():
        pts = []
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                for k in range(-nz, nz + 1):
                    for f in fr:
                        pts.append((i + f[0]) * a1 + (j + f[1]) * a2 + (k + f[2]) * a3)
        pts = np.array(pts) - centre
        d = np.linalg.norm(pts, axis=1)
        out[sp] = pts[(d > PREREG["excl_a"]) & (d <= r_max)]
    return out


def diamond_sites(r_max: float) -> np.ndarray:
    basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0],
                      [.25, .25, .25], [.25, .75, .75], [.75, .25, .75], [.75, .75, .25]], dtype=float)
    a0 = 3.567
    n = int(math.ceil(r_max / a0)) + 1
    g = np.arange(-n, n + 1)
    cells = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    pts = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 3) * a0
    d = np.linalg.norm(pts, axis=1)
    return pts[(d > PREREG["excl_a"]) & (d <= r_max)] @ R_NV_FROM_CRYST.T


def _draw(rng: np.random.Generator, sites: np.ndarray, c: float) -> np.ndarray:
    n = int(round(c * len(sites)))
    return sites[rng.choice(len(sites), size=n, replace=False)]


def _t2(pycce: Any, xyz: np.ndarray, names: list[str], r_bath: float, r_dip: float, order: int, times: np.ndarray) -> dict[str, Any]:
    bath = pycce.BathArray(array=xyz, names=np.array(names))
    center = pycce.CenterArray(spin=1, position=np.zeros(3), alpha=np.array([0, 0, 1]), beta=np.array([0, 1, 0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = pycce.Simulator(spin=center, bath=bath, order=order, r_bath=r_bath, r_dipole=r_dip,
                               magnetic_field=np.array([0.0, 0.0, PREREG["B_tesla"] * 1e4]), pulses=1)
        coh = np.real(np.asarray(calc.compute(times, method="cce", quantity="coherence"), dtype=float))
    fit = _fit_stretched_exp_t2(times, coh)
    ok = math.isfinite(fit.get("fit_rmse", float("nan")))
    return {"t2_ms": float(fit["t2_ms"] if ok else fit["t_1e_crossing_ms"]), "estimator": "fit" if ok else "inv_e",
            "censored": bool(np.min(np.abs(coh)) > math.e ** -1), "stretch_n": fit.get("stretch_n"), "n_spins": len(xyz)}


def _arm_baths(arm: str, rng: np.random.Generator, dia: np.ndarray, sic: dict[str, np.ndarray], c_equal: float) -> tuple[np.ndarray, list[str]]:
    if arm == "D_nat":
        x = _draw(rng, dia, NAT["13C_dia"]); return x, ["13C"] * len(x)
    if arm == "D_equal":
        x = _draw(rng, dia, c_equal); return x, ["13C"] * len(x)
    xs, nm = [], []
    if arm in ("S_nat", "S_Si"):
        x = _draw(rng, sic["Si"], NAT["29Si"]); xs.append(x); nm += ["29Si"] * len(x)
    if arm in ("S_nat", "S_C"):
        x = _draw(rng, sic["C"], NAT["13C_sic"]); xs.append(x); nm += ["13C"] * len(x)
    return np.vstack(xs), nm


def run_g10a_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    t0 = time.perf_counter()
    _install_pycce_compat_shims()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pycce
    rb, rd = PREREG["r_bath_a"], PREREG["r_dipole_a"]
    dia = diamond_sites(rb)
    sic = sic_sites(rb)
    vol = 4 / 3 * math.pi * rb ** 3
    dens_sic = (NAT["29Si"] * len(sic["Si"]) + NAT["13C_sic"] * len(sic["C"])) / vol
    c_equal = dens_sic * vol / len(dia)
    n_real = int(cfg.get("n_real", PREREG["n_real"][profile]))
    arms: dict[str, Any] = {}
    for ai, arm in enumerate(("D_nat", "D_equal", "S_nat", "S_Si", "S_C")):
        times = np.linspace(0, PREREG["t_max_ms"][arm], PREREG["n_times"])
        rows = []
        for k in range(n_real):
            rng = np.random.default_rng(PREREG["seed_base"] + 10_000 * ai + k)
            xyz, nm = _arm_baths(arm, rng, dia, sic, c_equal)
            rows.append(_t2(pycce, xyz, nm, rb, rd, PREREG["cce_order"], times))
        t2 = np.array([r["t2_ms"] for r in rows])
        arms[arm] = {"n": len(rows), "t2_geomean_ms": float(np.exp(np.mean(np.log(t2)))), "sd_ln": float(np.std(np.log(t2), ddof=1)) if len(t2) > 1 else 0.0,
                     "p5_ms": float(np.percentile(t2, 5)), "p95_ms": float(np.percentile(t2, 95)), "n_censored": sum(r["censored"] for r in rows),
                     "mean_spins": float(np.mean([r["n_spins"] for r in rows])), "samples_ms": t2.tolist()}
    ls = np.log(arms["S_nat"]["samples_ms"]); le = np.log(arms["D_equal"]["samples_ms"]); ln = np.log(arms["D_nat"]["samples_ms"])
    ratio_eq = float(math.exp(np.mean(ls) - np.mean(le)))
    p_eq = float(stats.ttest_ind(ls, le, equal_var=False).pvalue) if len(ls) > 1 else 1.0
    ratio_nat = float(math.exp(np.mean(ls) - np.mean(ln)))
    p_nat = float(stats.ttest_ind(ls, ln, equal_var=False).pvalue) if len(ls) > 1 else 1.0
    s_nat = arms["S_nat"]["t2_geomean_ms"]
    h2_err = (s_nat - PREREG["h2_benchmark_ms"]) / PREREG["h2_benchmark_ms"]
    inv_sum = 1 / arms["S_Si"]["t2_geomean_ms"] + 1 / arms["S_C"]["t2_geomean_ms"]
    h3_err = (1 / s_nat - inv_sum) / inv_sum

    # Convergence on a subset (S_nat, D_nat): r_bath 40 -> 50 A and r_dipole 8 -> 10 A
    n_c = 3 if profile == "smoke" else 6
    conv = {}
    for arm in ("S_nat", "D_nat"):
        times = np.linspace(0, PREREG["t_max_ms"][arm], PREREG["n_times"])
        dia50, sic50 = diamond_sites(50.0), sic_sites(50.0)
        vals = {"ref": [], "rb50": [], "rd10": []}
        for k in range(n_c):
            rng = np.random.default_rng(PREREG["seed_base"] + 777_000 + k)
            xyz50, nm50 = _arm_baths(arm, rng, dia50, sic50, c_equal)
            inside = np.linalg.norm(xyz50, axis=1) <= rb
            xyz40, nm40 = xyz50[inside], [n for n, i in zip(nm50, inside) if i]
            vals["ref"].append(_t2(pycce, xyz40, nm40, rb, rd, 2, times)["t2_ms"])
            vals["rb50"].append(_t2(pycce, xyz50, nm50, 50.0, rd, 2, times)["t2_ms"])
            vals["rd10"].append(_t2(pycce, xyz40, nm40, rb, 10.0, 2, times)["t2_ms"])
        ref = np.mean(np.log(vals["ref"]))
        conv[arm] = {k: float(np.exp(np.mean(np.log(v)) - ref) - 1) for k, v in vals.items() if k != "ref"}
    conv_ok = all(abs(x) <= PREREG["conv_tol"] for v in conv.values() for x in v.values())
    h1 = ratio_eq > PREREG["h1_min_ratio"] and p_eq < 0.05
    gates = {
        "G10A_1_cce_convergence": {"status": "PASS" if conv_ok else "UNRESOLVED", "rel_changes": conv, "tol": PREREG["conv_tol"]},
        "G10A_2_H1_binary_crystal_at_matched_density": {"status": "SUPPORTED" if h1 else "NOT_SUPPORTED", "ratio_S_nat_over_D_equal": ratio_eq, "welch_p": p_eq},
        "G10A_3_H2_heldout_sic_benchmark": {"status": "CONSISTENT" if abs(h2_err) <= PREREG["h2_tol"] else "INCONSISTENT", "pred_ms": s_nat,
                                             "measured_ms": PREREG["h2_benchmark_ms"], "rel_err": h2_err, "source": "Seo et al. 2016, Nat. Commun. 7, 12935, abstract (DOI 10.1038/ncomms12935, CrossRef-verified)"},
        "G10A_4_H3_heteronuclear_decoupling": {"status": "SUPPORTED" if abs(h3_err) <= PREREG["h3_tol"] else "NOT_SUPPORTED", "rel_err_rate_additivity": h3_err},
        "G10A_5_material_superiority_gate": {"status": "OPEN_NUCLEAR_BATH_T2_ONLY" if (h1 and conv_ok) else "CLOSED",
                                             "scope": "nuclear-spin-bath-limited Hahn-echo T2 at 0.1 T only"},
    }
    return {
        "milestone": "G10A", "profile": profile, "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(),
        "preregistration": PREREG, "matched_density": {"sic_total_spin_density_per_A3": dens_sic, "diamond_equal_c13": c_equal},
        "arms": arms, "natural_abundance_ratio_S_over_D": {"ratio": ratio_nat, "welch_p": p_nat},
        "scientific_gates": gates,
        "interpretation": (
            "Gate G10A_5 follows the preregistered rule (H1 + convergence). H1 compares a density-matched "
            "hypothetical diamond, not a real material; at natural abundance the S/D ratio is "
            f"{ratio_nat:.2f} (Welch p={p_nat:.2g}). The held-out benchmark check H2 is "
            f"{gates['G10A_3_H2_heldout_sic_benchmark']['status']}, so external validity of the SiC bath model "
            "is limited accordingly; no claim of practical SiC superiority is made."
        ),
        "limitations": [
            "Electron-spin centre treated as a point dipole at the divacancy bond midpoint / NV vacancy; spin-density delocalization ignored.",
            "D_equal matches total nuclear-spin number density only; 29Si has |gamma| ~0.79x that of 13C and different lattice geometry, so H1 measures the combined binary-crystal + gyromagnetic effect, not lattice geometry alone.",
            "h vs k divacancy sites not distinguished; no paramagnetic-defect bath, no T1.",
            "Diamond and SiC at one field (0.1 T); field dependence (Seo 2016: baths decouple above ~30 mT) not swept here.",
            "Initiation study: no optics, spin-phonon or device-level comparison; no material-superiority claim beyond the gate scope.",
        ],
        "execution_metrics": {"total_runtime_s": time.perf_counter() - t0},
    }
