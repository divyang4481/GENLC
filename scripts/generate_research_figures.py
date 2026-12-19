"""Generate report-backed SVG scientific plots from committed GENLC JSON reports.

Strictly uses REAL numbers from reports/*.json — zero fictional data.
Outputs editable SVG files under docs/assets/plots/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path("docs/assets/plots")
PALETTE = {
    "blue": "#1d4ed8",
    "teal": "#0f766e",
    "amber": "#b45309",
    "red": "#b91c1c",
    "purple": "#6d28d9",
    "slate": "#475569",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _load(path: str) -> dict[str, Any] | None:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def plot_dft_convergence() -> Path | None:
    rep = _load("reports/g06br_convergence.json") or _load("reports/g06b_material.json")
    if not rep or "convergence" not in rep:
        return None
    conv = rep["convergence"]
    ec = [r for r in conv.get("ecut_sweep", []) if "energy_per_atom_ev" in r]
    ks = [r for r in conv.get("k_sweep", []) if "energy_per_atom_ev" in r]
    if len(ec) < 2 or len(ks) < 2:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=150)
    ec_x = [r["ecutwfc_ry"] for r in ec]
    ec_y = [(r["energy_per_atom_ev"] - ec[-1]["energy_per_atom_ev"]) * 1000.0 for r in ec]
    axes[0].plot(ec_x, ec_y, "o-", color=PALETTE["blue"], linewidth=2.0, markersize=6)
    axes[0].axhline(1.0, color=PALETTE["red"], linestyle="--", linewidth=1.2, label="1.0 meV/atom tol")
    axes[0].set_title(f"Plane-wave cutoff ({rep['milestone']})")
    axes[0].set_xlabel("ecutwfc (Ry)")
    axes[0].set_ylabel("E − E_max (meV/atom)")
    axes[0].legend(frameon=False, fontsize=9)
    _style_ax(axes[0])

    k_x = [r["k_mesh"][0] for r in ks]
    k_y = [abs(r["energy_per_atom_ev"] - ks[-1]["energy_per_atom_ev"]) * 1000.0 for r in ks]
    axes[1].semilogy(k_x, np.maximum(k_y, 1e-4), "s-", color=PALETTE["teal"], linewidth=2.0, markersize=6)
    axes[1].axhline(1.0, color=PALETTE["red"], linestyle="--", linewidth=1.2, label="1.0 meV/atom tol")
    axes[1].set_title(f"k-point mesh ({rep['milestone']})")
    axes[1].set_xlabel("k-mesh side N (N×N×N)")
    axes[1].set_ylabel("|E − E_max| (meV/atom)")
    axes[1].legend(frameon=False, fontsize=9)
    _style_ax(axes[1])

    fig.tight_layout()
    out = OUT_DIR / "dft_convergence.svg"
    fig.savefig(out, format="svg", facecolor="white")
    plt.close(fig)
    return out


def plot_eos_birch_murnaghan() -> Path | None:
    rep = _load("reports/g06br_convergence.json") or _load("reports/g06b_material.json")
    if not rep or "eos" not in rep:
        return None
    pts = rep["eos"].get("points", [])
    fit = rep["eos"].get("birch_murnaghan_fit", {})
    if len(pts) < 4 or fit.get("b0_gpa") is None:
        return None

    v = np.array([p["volume_angstrom3"] for p in pts])
    e = np.array([p["total_energy_ev"] for p in pts])
    e0, v0, b0, bp = fit["e0_ev_per_cell"], fit["v0_angstrom3_per_cell"], fit["b0_gpa"], fit["b_prime"]
    v_fine = np.linspace(v.min() * 0.99, v.max() * 1.01, 200)
    eta = (v0 / v_fine) ** (2.0 / 3.0)
    e_fine = e0 + (9.0 * v0 * (b0 / 160.2176634) / 16.0) * (((eta - 1.0) ** 3) * bp + ((eta - 1.0) ** 2) * (6.0 - 4.0 * eta))

    fig, ax = plt.subplots(figsize=(6.8, 3.9), dpi=150)
    ax.plot(v_fine, (e_fine - e0) * 1000.0, "-", color=PALETTE["blue"], linewidth=2.0, label="Birch–Murnaghan fit")
    ax.plot(v, (e - e0) * 1000.0, "o", color=PALETTE["amber"], markersize=7, label=f"QE v7.6 DFT ({rep['milestone']})")
    ax.axvline(v0, color=PALETTE["teal"], linestyle="--", linewidth=1.2, label=f"a₀={fit['a0_angstrom']:.4f} Å, B₀={b0:.1f} GPa")
    ax.set_xlabel("Primitive Cell Volume (Å³ / 2 atoms)")
    ax.set_ylabel("E − E₀ (meV / cell)")
    ax.set_title("Bulk Diamond Equation of State (PBE PAW)")
    ax.legend(frameon=False, fontsize=9)
    _style_ax(ax)
    fig.tight_layout()
    out = OUT_DIR / "diamond_eos.svg"
    fig.savefig(out, format="svg", facecolor="white")
    plt.close(fig)
    return out


def plot_hyperfine_angle_comparison() -> Path | None:
    rep = _load("reports/g06ar_validation.json")
    if not rep:
        return None
    sweep = rep.get("hyperfine_and_odmr", {}).get("axial_vs_non_axial_angle_sweep", [])
    if not sweep:
        return None
    th = [r["theta_deg"] for r in sweep]
    full = [r["non_axial_c13_split_hz"] / 1e6 for r in sweep]
    axp = [r["axial_proxy_c13_split_hz"] / 1e6 for r in sweep]

    fig, ax = plt.subplots(figsize=(6.8, 3.9), dpi=150)
    ax.plot(th, full, "o-", color=PALETTE["purple"], linewidth=2.2, markersize=6, label="Full 3×3 rotated tensor (G06A-R)")
    ax.plot(th, axp, "s--", color=PALETTE["slate"], linewidth=2.0, markersize=6, label="Legacy axial proxy (G06A)")
    ax.set_xlabel("Magnetic Field Polar Angle θ (deg from [111])")
    ax.set_ylabel("First-shell ¹³C ODMR Splitting (MHz)")
    ax.set_title("Non-Axial ¹³C Hyperfine Tensor vs Axial Proxy (50 mT)")
    ax.legend(frameon=False, fontsize=9)
    _style_ax(ax)
    fig.tight_layout()
    out = OUT_DIR / "hyperfine_angle_sweep.svg"
    fig.savefig(out, format="svg", facecolor="white")
    plt.close(fig)
    return out


def plot_quantum_joint_convergence() -> Path | None:
    rep = _load("reports/g05dr_joint_convergence.json") or _load("reports/g05d_convergence.json")
    if not rep:
        return None
    if "joint_grid" in rep:
        rows = [r for r in rep["joint_grid"] if r.get("status") == "OK"]
        by_n: dict[int, list[tuple[int, float]]] = {}
        for r in rows:
            by_n.setdefault(r["n_ph_max"], []).append((r["n_modes"], r["quench_p_e_mean"]))
        fig, ax = plt.subplots(figsize=(6.8, 3.9), dpi=150)
        colors = {2: PALETTE["amber"], 3: PALETTE["blue"], 4: PALETTE["teal"], 5: PALETTE["purple"]}
        for nph in sorted(by_n):
            pts = sorted(by_n[nph])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=colors.get(nph, PALETTE["slate"]), linewidth=2.0, markersize=6, label=f"N_ph = {nph}")
        ax.set_xlabel("Krylov Mode Count M")
        ax.set_ylabel("Mean Electron Population ⟨p_e⟩")
        ax.set_title("Open-System Joint Convergence Sweep (G05D-R)")
        ax.legend(frameon=False, fontsize=9)
        _style_ax(ax)
        fig.tight_layout()
        out = OUT_DIR / "quantum_joint_convergence.svg"
        fig.savefig(out, format="svg", facecolor="white")
        plt.close(fig)
        return out
    return None


def plot_g05dr2_quadrature_convergence() -> Path | None:
    rep = _load("reports/g05dr2_quantum_closure.json")
    if not rep or "time_grid_quadrature" not in rep:
        return None
    tg = rep["time_grid_quadrature"]
    rows = tg.get("grid_comparison", [])
    if not rows:
        return None
    ns = [r["n_times"] for r in rows]
    e_ar = [r["arithmetic_err_vs_acc"] for r in rows]
    e_tr = [r["trapezoid_err_vs_acc"] for r in rows]
    ns_s = [r["n_times"] for r in rows if r.get("simpson_err_vs_acc") is not None]
    e_si = [r["simpson_err_vs_acc"] for r in rows if r.get("simpson_err_vs_acc") is not None]

    fig, ax = plt.subplots(figsize=(7.0, 3.9), dpi=150)
    ax.loglog(ns, e_ar, "o-", color=PALETTE["red"], linewidth=2.0, markersize=6, label="Arithmetic average (O(1/N) endpoint bias)")
    ax.loglog(ns, e_tr, "s-", color=PALETTE["blue"], linewidth=2.0, markersize=6, label="Trapezoidal rule (O(1/N²))")
    ax.loglog(ns_s, e_si, "^-", color=PALETTE["teal"], linewidth=2.0, markersize=6, label="Simpson rule (O(1/N⁴))")
    ax.axhline(1e-3, color=PALETTE["slate"], linestyle="--", linewidth=1.2, label="Acceptance threshold (1e-3)")
    ax.set_xlabel("Time Grid Points N")
    ax.set_ylabel("|Mean p_e − Direct ODE Accumulator|")
    ax.set_title("Time-Grid Quadrature Error Decomposition (G05D-R2)")
    ax.legend(frameon=False, fontsize=8.5)
    _style_ax(ax)
    fig.tight_layout()
    out = OUT_DIR / "g05dr2_quadrature_error.svg"
    fig.savefig(out, format="svg", facecolor="white")
    plt.close(fig)
    return out


def plot_g05dr2_joint_closure() -> Path | None:
    rep = _load("reports/g05dr2_quantum_closure.json")
    if not rep or "joint_grid" not in rep:
        return None
    rows = [r for r in rep["joint_grid"] if r.get("status") == "OK"]
    by_n: dict[int, list[tuple[int, float, float]]] = {}
    for r in rows:
        by_n.setdefault(r["n_ph_max"], []).append((r["n_modes"], r["quench_p_e_mean"], float(r.get("quench_p_e_sem") or 0.0)))
    fig, ax = plt.subplots(figsize=(7.0, 3.9), dpi=150)
    colors = {3: PALETTE["blue"], 4: PALETTE["teal"], 5: PALETTE["purple"]}
    for nph in sorted(by_n):
        pts = sorted(by_n[nph])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        errs = [1.96 * p[2] for p in pts]
        ax.errorbar(xs, ys, yerr=errs, fmt="o-", color=colors.get(nph, PALETTE["slate"]), linewidth=2.0, markersize=6, capsize=4, label=f"N_ph = {nph}")
    ax.set_xlabel("Krylov Mode Count M")
    ax.set_ylabel("Mean Electron Population ⟨p_e⟩ (±95% CI if MCWF)")
    ax.set_title("Extended Joint (M, N_ph) Convergence Frontier (G05D-R2)")
    ax.legend(frameon=False, fontsize=9)
    _style_ax(ax)
    fig.tight_layout()
    out = OUT_DIR / "g05dr2_joint_frontier.svg"
    fig.savefig(out, format="svg", facecolor="white")
    plt.close(fig)
    return out


def plot_g06cr_defect_summary() -> Path | None:
    rep = _load("reports/g06cr_defect_results.json")
    if not rep:
        return None
    rg = rep.get("structural_relaxation", {}).get("geometry_comparison", {})
    low = rep.get("defect_electronic_structure", {}).get("projwfc_lowdin_summary", {})
    if not rg.get("available") or low.get("status") != "PASS":
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=150)
    # Left: Unrelaxed vs relaxed distances
    labels = ["V–N", "V–C (mean)", "N–C (mean)", "C–C (mean)"]
    unrel = [
        rg["v_n_dist_unrelaxed_a"],
        float(np.mean(rg["v_c_dists_unrelaxed_a"])),
        float(np.mean(rg["n_c_dists_unrelaxed_a"])),
        float(np.mean(rg["c_c_dists_unrelaxed_a"])),
    ]
    rel = [
        rg["v_n_dist_relaxed_a"],
        float(np.mean(rg["v_c_dists_relaxed_a"])),
        rg["n_c_mean_relaxed_a"],
        rg["c_c_mean_relaxed_a"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    axes[0].bar(x - w / 2, unrel, w, color=PALETTE["slate"], label="Unrelaxed")
    axes[0].bar(x + w / 2, rel, w, color=PALETTE["teal"], label="Relaxed (BFGS)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Distance (Å)")
    axes[0].set_title("NV⁻ First-Shell Relaxation Geometry (G06C-R)")
    axes[0].legend(frameon=False, fontsize=8.5)
    _style_ax(axes[0])

    # Right: Lowdin local spin polarization
    s_labels = ["N", "C₁", "C₂", "C₃", "Bulk max"]
    s_vals = [low["n_site_polarization_mu_b"]] + list(low["first_shell_c_polarizations_mu_b"]) + [low["bulk_max_abs_polarization_mu_b"]]
    s_cols = [PALETTE["amber"], PALETTE["blue"], PALETTE["blue"], PALETTE["blue"], PALETTE["slate"]]
    axes[1].bar(s_labels, s_vals, color=s_cols, width=0.58)
    axes[1].set_ylabel("Löwdin Spin Polarization (μ_B)")
    axes[1].set_title("C₃ᵥ Spin Localization on First-Shell Carbons")
    _style_ax(axes[1])

    fig.tight_layout()
    out = OUT_DIR / "g06cr_nv_relax_and_spin.svg"
    fig.savefig(out, format="svg", facecolor="white")
    plt.close(fig)
    return out


def plot_g06br2_phonon_summary() -> Path | None:
    rep = _load("reports/g06br2_phonon_convergence.json")
    if not rep or "physical_material_graph_54" not in rep:
        return None
    shells = rep["physical_material_graph_54"].get("shell_fc_decay", [])
    if not shells:
        return None
    fig, ax = plt.subplots(figsize=(7.0, 3.8), dpi=150)
    labels = [s["shell"].replace("_", " ") for s in shells]
    means = [s["mean_fc_frob_ev_a2"] for s in shells]
    maxs = [s["max_fc_frob_ev_a2"] for s in shells]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, means, w, color=PALETTE["blue"], label="Mean ‖Φᵢⱼ‖_F")
    ax.bar(x + w / 2, maxs, w, color=PALETTE["amber"], label="Max ‖Φᵢⱼ‖_F")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, fontsize=8.5)
    ax.set_ylabel("Force-Constant Norm (eV/Å²)")
    ax.set_title("54-Atom Diamond Shell Force-Constant Decay (G06B-R2)")
    ax.legend(frameon=False, fontsize=9)
    _style_ax(ax)
    fig.tight_layout()
    out = OUT_DIR / "g06br2_shell_fc_decay.svg"
    fig.savefig(out, format="svg", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = []
    for fn in (
        plot_dft_convergence,
        plot_eos_birch_murnaghan,
        plot_hyperfine_angle_comparison,
        plot_quantum_joint_convergence,
        plot_g05dr2_quadrature_convergence,
        plot_g05dr2_joint_closure,
        plot_g06cr_defect_summary,
        plot_g06br2_phonon_summary,
    ):
        p = fn()
        if p is not None:
            generated.append(str(p))
    print(f"Generated {len(generated)} report-backed SVG plots: {generated}")


if __name__ == "__main__":
    main()
