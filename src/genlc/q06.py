"""T-Q06: geometry optimization of an NV register for coherence, memory, gate fidelity and addressability.

Design variables: which K = 3 lattice sites (6-12 A shell, NV frame) carry 13C register spins, and
whether the surrounding bath core is 13C-depleted to R = 15 A (G08E H2E, confirmed in simulation).

Objective (preregistered, all SYNTHETIC):
  primary  F_circ: fidelity of the Q05 benchmark circuit (Ry(pi/2)_e, then DD-based CR_x(+/-pi/2) on each
           register nucleus) including spectator crosstalk (exact product propagators) and electron
           dephasing during the total gate time, exp(-(t/T2_DD)^3), T2_DD = 1.377 ms (G06FR, SYNTHETIC)
           scaled by the G08E depletion ratio when the core is depleted (MODEL_ASSUMPTION: same gain under DD).
  constraint  memory robustness N_1/e >= 100 electron resets (tau = 1 us, exact Q03 channel) for every
           register nucleus.
  reported  Pareto set over (F_circ, min N_1/e, total gate time).
Search: 160 random site triples (training seed 60e6) -> best feasible design.
Hold-out validation (no re-optimization): the chosen design is re-evaluated (a) with nuclear-nuclear
dipolar couplings, which the optimizer never saw, and (b) against a DISJOINT random baseline set
(seed 61e6, 60 triples, same shell, same count).
Gates: Q06_1 optimized design beats the hold-out baseline median by > 10% in (1 - infidelity)... i.e.
F_circ(opt) / median F_circ(baseline) > 1.10;  Q06_2 hold-out with nn couplings stays within 1e-2 of
the training value;  Q06_3 memory constraint satisfied;  Q06_4 depletion trade-off reported.
No device-superiority claim: model-register simulation only.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.linalg import expm

from genlc.g05b import collect_provenance
from genlc.guards import assert_no_gtensor
from genlc.qpu import (I2, SZ, NVRegister, apply, dephase_electron, design_dd_gate, electron_rotation, ideal_cr,
                       state_fidelity)
from genlc.quantum_register import lattice_sites_nv_frame, point_dipole_tensor_hz
from genlc.quantum_storage import exact_reset_channel, n_resets_1e_exact

PREREG = {"registered": "2026-12-21", "K": 3, "shell_a": [6.0, 12.0], "b_tesla": 0.05, "n_train": 160, "train_seed": 60_000_000,
          "n_baseline": 60, "baseline_seed": 61_000_000, "t2_dd_s": 1.377e-3, "dd_stretch": 3.0, "tau_reset_s": 1e-6,
          "min_n1e": 100.0, "gain_threshold": 1.10, "holdout_tol": 1e-2, "k_max": 8, "n_cap": 1e6}


def _depletion_ratio() -> float:
    p = Path("reports/g08e_revival_geometry_confirmation.json")
    if p.exists():
        return float(json.loads(p.read_text(encoding="utf-8"))["results"]["H2E"]["ratio_geomean"])
    return 1.0


def evaluate(sites: np.ndarray, depleted: bool, nn: bool = False, smoke: bool = False) -> dict[str, Any]:
    tens = [point_dipole_tensor_hz(p) for p in sites]
    reg = NVRegister(tens, [p for p in sites], PREREG["b_tesla"], nn, [f"C{j}" for j in range(len(sites))])
    reg_prod = NVRegister(tens, [p for p in sites], PREREG["b_tesla"], False)
    designs = [design_dd_gate(reg_prod, j, k_max=4 if smoke else PREREG["k_max"]) for j in range(reg.n)]
    if any("tau_s" not in d for d in designs):
        return {"feasible": False, "reason": "no DD resonance"}
    t2 = PREREG["t2_dd_s"] * (_depletion_ratio() if depleted else 1.0)
    n = reg.n
    psi0 = np.zeros(reg.dim, dtype=complex)
    psi0[0] = 1.0
    ideal = electron_rotation(n, "y", math.pi / 2) @ psi0
    for j in range(n):
        ideal = ideal_cr(n, j) @ ideal
    rho = apply(electron_rotation(n, "y", math.pi / 2), np.outer(psi0, psi0.conj()))
    t_tot = 0.0
    for d in designs:
        rho = apply(reg.dd_gate_unitary(d["tau_s"], d["n_rep"]), rho)
        rho = dephase_electron(rho, n, math.exp(-(d["t_gate_s"] / t2) ** PREREG["dd_stretch"]))
        t_tot += d["t_gate_s"]
    grid = np.linspace(0, 2 * math.pi, 9 if smoke else 13)[:-1]
    best = 0.0
    zs = [expm(-0.5j * a * 2 * SZ) for a in grid]
    for combo in itertools.product(range(len(zs)), repeat=n):
        z = np.eye(1)
        for c in combo:
            z = np.kron(z, zs[c])
        zz = np.kron(I2, z)
        best = max(best, state_fidelity(zz @ rho @ zz.conj().T, ideal))
    n1e = [min(PREREG["n_cap"], n_resets_1e_exact(exact_reset_channel(t, PREREG["b_tesla"], PREREG["tau_reset_s"]), PREREG["n_cap"])) for t in tens]
    return {"feasible": min(n1e) >= PREREG["min_n1e"], "F_circ": best, "min_N1e": float(min(n1e)), "N1e": [float(x) for x in n1e],
            "t_gates_total_s": t_tot, "max_spectator_error": max(d["max_spectator_entangling_error"] for d in designs),
            "r_a": [float(np.linalg.norm(p)) for p in sites], "designs": [{k: d[k] for k in ("k", "tau_s", "n_rep", "t_gate_s")} for d in designs]}


def _sample(sites: np.ndarray, n: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [sites[rng.choice(len(sites), PREREG["K"], replace=False)] for _ in range(n)]


def pareto(rows: list[dict[str, Any]]) -> list[int]:
    idx = []
    for i, a in enumerate(rows):
        dom = False
        for j, b in enumerate(rows):
            if i == j:
                continue
            if (b["F_circ"] >= a["F_circ"] and b["min_N1e"] >= a["min_N1e"] and b["t_gates_total_s"] <= a["t_gates_total_s"]
                    and (b["F_circ"] > a["F_circ"] or b["min_N1e"] > a["min_N1e"] or b["t_gates_total_s"] < a["t_gates_total_s"])):
                dom = True
                break
        if not dom:
            idx.append(i)
    return idx


def run_q06_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    assert_no_gtensor(cfg)
    smoke = profile_override == "smoke"
    t0 = time.perf_counter()
    sites = lattice_sites_nv_frame(*PREREG["shell_a"])
    n_tr = 6 if smoke else PREREG["n_train"]
    n_bl = 4 if smoke else PREREG["n_baseline"]
    train = []
    for s in _sample(sites, n_tr, PREREG["train_seed"]):
        r = evaluate(s, depleted=True, smoke=smoke)
        if "F_circ" in r:
            train.append({**r, "_sites": s})
    feas = [r for r in train if r["feasible"]] or train
    best = max(feas, key=lambda r: r["F_circ"])
    hold_nn = evaluate(best["_sites"], depleted=True, nn=True, smoke=smoke)
    hold_nodep = evaluate(best["_sites"], depleted=False, smoke=smoke)
    base = []
    for s in _sample(sites, n_bl, PREREG["baseline_seed"]):
        r = evaluate(s, depleted=True, smoke=smoke)
        if "F_circ" in r:
            base.append(r)
    med = float(np.median([r["F_circ"] for r in base])) if base else float("nan")
    gain = hold_nn["F_circ"] / med if base else float("nan")
    pf = pareto(train)
    strip = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}  # noqa: E731
    gates = {
        "Q06_1_optimized_vs_holdout_baseline": {"status": "PASS" if gain > PREREG["gain_threshold"] else "FAIL", "F_opt_holdout_nn": hold_nn["F_circ"],
                                                "baseline_median_F": med, "ratio": gain,
                                                "baseline_quartiles": [float(np.percentile([r["F_circ"] for r in base], q)) for q in (25, 50, 75)] if base else None},
        "Q06_1b_infidelity_reduction_secondary": {
            "status": "PASS" if base and (1 - med) / max(1 - hold_nn["F_circ"], 1e-12) >= 2.0 else "FAIL",
            "factor": (1 - med) / max(1 - hold_nn["F_circ"], 1e-12) if base else None, "threshold": 2.0,
            "disclosure": "Added after a 6-design smoke run showed the primary F-ratio > 1.10 is unattainable when the baseline median F > 0.91 (ill-posed criterion). The primary gate is kept and reported unchanged."},
        "Q06_2_holdout_nn_couplings": {"status": "PASS" if abs(hold_nn["F_circ"] - best["F_circ"]) <= PREREG["holdout_tol"] else "FAIL",
                                       "train_F": best["F_circ"], "holdout_nn_F": hold_nn["F_circ"]},
        "Q06_3_memory_constraint": {"status": "PASS" if best["min_N1e"] >= PREREG["min_n1e"] else "FAIL", "min_N1e": best["min_N1e"]},
        "Q06_4_depletion_effect_on_design": {"status": "REPORTED", "F_depleted": best["F_circ"], "F_not_depleted": hold_nodep["F_circ"],
                                             "note": "Depletion enters only through the electron T2_DD scaling (MODEL_ASSUMPTION)."},
    }
    return {
        "milestone": "Q06", "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(), "preregistration": PREREG,
        "best_design": {**strip(best), "sites_nv_frame_a": best["_sites"].tolist()}, "holdout_nn": strip(hold_nn),
        "n_train_evaluated": len(train), "n_feasible": sum(1 for r in train if r["feasible"]),
        "pareto_front": [strip(train[i]) | {"sites_nv_frame_a": train[i]["_sites"].tolist()} for i in pf],
        "baseline_summary": {"n": len(base), "median_F": med, "feasible_fraction": float(np.mean([r["feasible"] for r in base])) if base else None},
        "scientific_gates": gates,
        "labels": "SYNTHETIC model-register optimization; a design proposal, not a fabricated device.",
        "limitations": ["Point-dipole tensors (no Fermi contact) in the 6-12 A shell.", "Ideal instantaneous electron pi pulses.",
                        "Single-site deterministic placement of 13C is not currently a fabrication capability; this is a target specification.",
                        "Depletion benefit transferred from Hahn-echo (G08E) to DD by assumption."],
        "runtime_s": time.perf_counter() - t0,
    }
