"""T-Q02: hyperfine-selective entangling gate, Bell-state preparation and fidelity benchmarks.

Register: electron qubit (ms=0 -> |0>, ms=-1 -> |1>) (x) 14N (I=1) (x) one 13C (I=1/2) whose
first-principles tensor comes from G06DR GIPAW (T-Q01). The all-order dressed manifold
Hamiltonians of T-Q01 are used (the secular model misses ~60 kHz shifts, Q01_3).

Gate: nuclear-controlled CNOT_e (electron flipped iff 13C = |down>, 14N in mI = 0) realised by a
single square MW pi pulse resonant with the |0,down> -> |1,down> line, in the MW rotating frame.
Crosstalk to the |0,up> -> |1,up> line (detuning Delta) is minimised at the synchronisation
condition Omega_k = Delta / sqrt(4k^2 - 1) (off-resonant line performs a full 2k*pi rotation).

Noise model (no fitted parameters): quasi-static Gaussian electron detuning with
sigma_Hz = sqrt(2) / (2*pi*T2*), T2* taken from this project's own CCE predictions
(recomputed here in the NV frame, AUDIT05 C12; G06F values kept only for comparison). Averages use deterministic Gauss-Hermite quadrature.

Metrics: average gate fidelity on the 4-dim (electron x 13C) subspace,
F = (Tr(M M^dag) + |Tr M|^2) / (d(d+1)), M = P U_ideal^dag U P, up to free virtual-Z corrections
on each qubit; Bell-state fidelity and Wootters concurrence after tracing out 14N.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from genlc.g05b import collect_provenance
from genlc.manybody import concurrence_two_qubit
from genlc.materials import load_material_registry
from genlc.quantum_register import dressed_manifold_hamiltonians, dressed_reduced_hamiltonian_hz, gipaw_c13_tensors_nv_frame

N14_INDEX = {"+1": 0, "0": 1, "-1": 2}


def _t2star_from_g06f() -> dict[str, float]:
    """Historical G06F Ramsey T2* (kept for comparison only: those runs are affected by AUDIT05 C12)."""
    p = Path("reports/g06f_quantum_dynamics.json")
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    r = d.get("ramsey_t2star", {})
    out = {}
    for k, lab in (("c_1p1pct", "natural_1p1pct"), ("c_0p3pct", "purified_0p3pct")):
        if r.get(k, {}).get("t2_ms"):
            out[lab] = float(r[k]["t2_ms"]) * 1e-3
    return out


def t2star_nv_frame(b_tesla: float, n_real: int = 20, seed: int = 11_000_000, r_bath: float = 30.0, r_dip: float = 6.0) -> dict[str, Any]:
    """Ramsey FID T2* from PyCCE CCE-2 (pulses=0) in the NV frame, B || NV axis, exact-count 13C baths.

    Replaces the C12-affected G06F values as the Q02 noise input. Returns per-concentration geometric
    mean T2* (s) plus spread; the register 13C is not removed from the bath (small effect, documented).
    """
    import warnings
    from genlc.g06f import _fit_stretched_exp_t2, _install_pycce_compat_shims
    from genlc.g08d import _site_cloud
    _install_pycce_compat_shims()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pycce
    sites = _site_cloud(r_bath)
    out: dict[str, Any] = {}
    for lab, c, tmax in (("natural_1p1pct", 0.011, 0.008), ("purified_0p3pct", 0.003, 0.03)):
        times = np.linspace(0, tmax, 81)
        vals = []
        for k in range(n_real):
            rng = np.random.default_rng(seed + k + (0 if c > 0.005 else 50_000))
            xyz = sites[rng.choice(len(sites), size=int(round(c * len(sites))), replace=False)]
            bath = pycce.BathArray(array=xyz, names=np.array(["13C"] * len(xyz)))
            center = pycce.CenterArray(spin=1, position=np.zeros(3), alpha=np.array([0, 0, 1]), beta=np.array([0, 1, 0]))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                calc = pycce.Simulator(spin=center, bath=bath, order=2, r_bath=r_bath, r_dipole=r_dip,
                                       magnetic_field=np.array([0.0, 0.0, b_tesla * 1e4]), pulses=0)
                coh = np.abs(np.asarray(calc.compute(times, method="cce", quantity="coherence")))
            fit = _fit_stretched_exp_t2(times, coh)
            ok = math.isfinite(fit.get("fit_rmse", float("nan"))) and fit["t2_ms"] > 0
            vals.append(float(fit["t2_ms"] if ok else fit["t_1e_crossing_ms"]))
        v = np.array(vals)
        out[lab] = {"t2star_s": float(np.exp(np.mean(np.log(v)))) * 1e-3, "p5_s": float(np.percentile(v, 5)) * 1e-3,
                    "p95_s": float(np.percentile(v, 95)) * 1e-3, "n": len(v)}
    out["method"] = f"PyCCE CCE-2 FID, B={b_tesla} T || NV axis, r_bath {r_bath} A, r_dipole {r_dip} A, seeds {seed}+k"
    return out


def subspace_indices(n14_state: str = "0") -> list[int]:
    n = N14_INDEX[n14_state]
    return [e * 6 + n * 2 + c for e in (0, 1) for c in (0, 1)]  # |e, c> with c: 0=up, 1=down


def ideal_cnot_nuclear_control() -> np.ndarray:
    """Basis |e c>: (0,up),(0,down),(1,up),(1,down); flip e iff c = down."""
    u = np.eye(4, dtype=complex)
    u[[1, 3]] = u[[3, 1]]
    return u


def _zz_local(a: float, b: float) -> np.ndarray:
    ze = np.diag([1.0, np.exp(1j * a)])
    zc = np.diag([1.0, np.exp(1j * b)])
    return np.kron(ze, zc)


def avg_gate_fidelity(m: np.ndarray) -> float:
    d = m.shape[0]
    return float((np.real(np.trace(m @ m.conj().T)) + abs(np.trace(m)) ** 2) / (d * (d + 1)))


def target_line(blocks: dict[str, Any], n14_state: str = "0") -> dict[str, float]:
    """Frequencies (rel. to D - gamma_e B) of the |0,c> -> |1,c> lines for the chosen 14N state."""
    n = N14_INDEX[n14_state]
    e0, v0 = np.linalg.eigh(blocks["H0"])
    e1, v1 = np.linalg.eigh(blocks["H1"])
    lines = {}
    for c, lab in ((0, "up"), (1, "down")):
        basis = np.zeros(6)
        basis[n * 2 + c] = 1.0
        i0 = int(np.argmax(np.abs(v0.T @ basis)))
        i1 = int(np.argmax(np.abs(v1.T @ basis)))
        lines[lab] = float(e1[i1] - e0[i0])
    lines["delta_hz"] = abs(lines["up"] - lines["down"])
    return lines


def simulate_pulse(blocks: dict[str, Any], f_drive: float, omega: float, t: float, detuning_noise: float = 0.0) -> np.ndarray:
    h = dressed_reduced_hamiltonian_hz(blocks, delta_hz=-f_drive + detuning_noise, omega_hz=omega)
    return expm(-2j * math.pi * h * t)


def cnot_fidelity(blocks: dict[str, Any], omega: float, sigma_hz: float, n_gh: int = 16, n14_state: str = "0",
                  zcorr: tuple[float, float] | None = None) -> dict[str, Any]:
    lines = target_line(blocks, "0")
    t = 1.0 / (2.0 * omega)
    idx = subspace_indices(n14_state)
    if sigma_hz > 0:
        x, w = np.polynomial.hermite_e.hermegauss(n_gh)
        w = w / w.sum()
        deltas = sigma_hz * x
    else:
        deltas, w = np.array([0.0]), np.array([1.0])
    us = [simulate_pulse(blocks, lines["down"], omega, t, dn)[np.ix_(idx, idx)] for dn in deltas]
    ideal = ideal_cnot_nuclear_control()

    def f_of(ab: np.ndarray) -> float:
        corr = _zz_local(float(ab[0]), float(ab[1]))
        return float(sum(wi * avg_gate_fidelity(ideal.conj().T @ corr @ u) for wi, u in zip(w, us)))

    if zcorr is None:
        best = None
        for a0 in np.linspace(0, 2 * math.pi, 7)[:-1]:
            for b0 in np.linspace(0, 2 * math.pi, 7)[:-1]:
                r = minimize(lambda ab: -f_of(ab), np.array([a0, b0]), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10})
                if best is None or r.fun < best.fun:
                    best = r
        zcorr = (float(best.x[0]), float(best.x[1]))
    fid = f_of(np.array(zcorr))
    leak = float(sum(wi * (1.0 - np.real(np.trace(u.conj().T @ u)) / 4.0) for wi, u in zip(w, us)))
    return {"omega_hz": omega, "t_gate_s": t, "fidelity": fid, "infidelity": 1.0 - fid, "leakage": leak,
            "virtual_z": list(zcorr), "n14_state": n14_state, "sigma_hz": sigma_hz, "_us": us, "_w": w}


def bell_state_metrics(res: dict[str, Any]) -> dict[str, Any]:
    """Prepare |0>|+>_C (ideal nuclear prep), apply simulated CNOT + virtual Z; compare to Bell state."""
    psi0 = np.kron([1, 0], np.array([1, 1]) / math.sqrt(2)).astype(complex)
    corr = _zz_local(*res["virtual_z"])
    rho = np.zeros((4, 4), dtype=complex)
    for wi, u in zip(res["_w"], res["_us"]):
        psi = corr @ u @ psi0
        rho += wi * np.outer(psi, psi.conj())
    tr = float(np.real(np.trace(rho)))
    rho_n = rho / max(tr, 1e-15)
    bell = ideal_cnot_nuclear_control() @ psi0
    return {"bell_fidelity": float(np.real(np.vdot(bell, rho_n @ bell))), "concurrence": float(concurrence_two_qubit(rho_n)),
            "population_retained": tr}


def sync_condition_crosstalk(delta: float, k: int) -> float:
    """Two-level check: off-resonant transfer probability for a pi pulse at Omega = Delta/sqrt(4k^2-1)."""
    om = delta / math.sqrt(4 * k * k - 1)
    om_eff = math.hypot(om, delta)
    t = 1.0 / (2.0 * om)
    return float((om / om_eff) ** 2 * math.sin(math.pi * om_eff * t) ** 2)


def run_q02_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    t0 = time.perf_counter()
    reg = load_material_registry()
    b_t = float(cfg.get("b_tesla", 0.05))
    site = [g for g in gipaw_c13_tensors_nv_frame() if g["atom_index"] == 5][0]
    blocks = dressed_manifold_hamiltonians(b_t, [site["A_nv_hz"]], reg)
    lines = target_line(blocks)
    delta = lines["delta_hz"]
    t2s_hist = _t2star_from_g06f()
    t2s_info = t2star_nv_frame(float(cfg.get("b_tesla", 0.05)), n_real=int(cfg.get("t2star_realizations", 20)))
    t2s = {k: v["t2star_s"] for k, v in t2s_info.items() if isinstance(v, dict)}
    noise = {"noise_free": 0.0, **{k: math.sqrt(2.0) / (2 * math.pi * v) for k, v in t2s.items()}}
    omegas = sorted({*(delta / math.sqrt(4 * k * k - 1) for k in (1, 2, 3, 4)), 0.5e6, 1.0e6, 2.0e6})
    sweep = []
    best: dict[str, Any] = {}
    for nlab, sig in noise.items():
        for om in omegas:
            r = cnot_fidelity(blocks, om, sig)
            b = bell_state_metrics(r)
            row = {k: v for k, v in r.items() if not k.startswith("_")}
            row.update({"noise": nlab, **b, "sync_k": next((k for k in (1, 2, 3, 4) if abs(om - delta / math.sqrt(4 * k * k - 1)) < 1.0), None)})
            sweep.append(row)
            if nlab not in best or row["fidelity"] > best[nlab]["fidelity"]:
                best[nlab] = row
    # 14N spectator sensitivity at the best noise-free setting
    om_star = best["noise_free"]["omega_hz"]
    r0 = cnot_fidelity(blocks, om_star, 0.0)
    unpol = {s: cnot_fidelity(blocks, om_star, 0.0, n14_state=s, zcorr=tuple(r0["virtual_z"]))["fidelity"] for s in ("+1", "0", "-1")}
    sync = {k: sync_condition_crosstalk(delta, k) for k in (1, 2, 3)}
    u_full = simulate_pulse(blocks, lines["down"], om_star, 1.0 / (2.0 * om_star))
    unit_err = float(np.max(np.abs(u_full.conj().T @ u_full - np.eye(u_full.shape[0]))))
    gates = {
        "Q02_1_sync_condition_analytic": {"status": "PASS" if max(sync.values()) < 1e-12 else "FAIL", "crosstalk": sync},
        "Q02_2_noise_free_cnot": {"status": "PASS" if best["noise_free"]["fidelity"] > 0.99 else "BELOW_0.99", "fidelity": best["noise_free"]["fidelity"], "omega_hz": om_star},
        "Q02_3_numerical_unitarity": {"status": "PASS" if unit_err < 1e-10 else "FAIL", "max_abs_UdagU_minus_I": unit_err},
        "Q02_3b_physical_subspace_leakage": {"status": "REPORTED", "max_leakage": max(r["leakage"] for r in sweep),
                                             "note": "Leakage out of the (e x 13C, 14N mI=0) subspace from dressed 14N/13C mixing; physical, not numerical."},
        "Q02_4_14N_polarization_requirement": {"status": "DOCUMENTED", "fidelity_by_14N_state": unpol, "mixed_unpolarized_avg": float(np.mean(list(unpol.values())))},
    }
    return {
        "milestone": "Q02", "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(),
        "register_site": {"label": site["label"], "source": site["source"]}, "b_tesla": b_t, "lines_hz": lines,
        "t2star_inputs_s": t2s, "t2star_nv_frame": t2s_info, "t2star_g06f_historical_c12_affected_s": t2s_hist, "noise_sigma_hz": noise, "scientific_gates": gates,
        "best_by_noise": best, "omega_sweep": sweep,
        "interpretation_rules": "Synthetic simulations of a model register; no comparison with or claim about experimental gate fidelities.",
        "limitations": [
            "Ideal square pulses, no MW amplitude noise, no pulse shaping/optimal control.",
            "Nuclear preparation (|+>_C) and 14N polarization assumed ideal; readout not modeled.",
            "Quasi-static electron noise only (T2* from G06F CCE predictions); T1, nuclear T2 and drive-induced heating omitted.",
            "Single GIPAW 13C site (PBE); site tensors carry the G06DR/G06DR2 DFT uncertainty.",
        ],
        "runtime_s": time.perf_counter() - t0,
    }
