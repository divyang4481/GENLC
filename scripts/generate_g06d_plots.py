"""Generate publication-quality report-backed SVG plots for G06D–G08A (all data read directly from reports/*.json)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = REPO_ROOT / "docs" / "assets" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "text.color": "#f8fafc",
        "grid.color": "#334155",
        "grid.alpha": 0.6,
        "font.size": 10,
    })


def plot_g06d_zfs_benchmark() -> bool:
    p = REPO_ROOT / "reports" / "g06d_spin_hamiltonian.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    labels, vals, colors = [], [], []
    for k, lbl, col in [
        ("pyzfs_unrelaxed_45ry", "Unrelaxed\n45 Ry", "#f59e0b"),
        ("pyzfs_relaxed_45ry", "Relaxed\n45 Ry", "#38bdf8"),
        ("pyzfs_relaxed_60ry", "Relaxed\n60 Ry", "#22c55e"),
    ]:
        row = d.get(k, {})
        if row.get("status") == "PASS":
            labels.append(lbl)
            vals.append(row["full_manifold_zfs"]["D_mhz"])
            colors.append(col)
    if not vals:
        return False
    _style()
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    bars = ax.bar(labels, vals, color=colors, width=0.55, edgecolor="#f8fafc", linewidth=0.6)
    ax.axhline(2870.0, color="#ef4444", linestyle="--", linewidth=1.8, label="Independent exp. (Doherty 2013): 2870 MHz")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 55, f"{v:.1f} MHz", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Zero-Field Splitting D (MHz)")
    ax.set_title("G06D: First-Principles PyZFS D vs. Experiment (Pseudo-WFC, No Calibration)")
    ax.set_ylim(0, max(vals + [2870.0]) * 1.18)
    ax.grid(axis="y")
    ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "g06d_pyzfs_benchmark.svg", format="svg")
    plt.close(fig)
    return True


def plot_g06f_pycce_isotope_and_convergence() -> bool:
    p = REPO_ROOT / "reports" / "g06f_quantum_dynamics.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    sweep = d.get("isotope_concentration_sweep", [])
    if not sweep:
        return False
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    c_pct = [r["concentration_13c"] * 100.0 for r in sweep]
    t2 = [r["t2_ms"] for r in sweep]
    ax1.loglog(c_pct, t2, "o-", color="#38bdf8", linewidth=2, markersize=7, label="PyCCE CCE-2 (bath only)")
    # Overlay independent experimental references
    ax1.errorbar([0.3], [1.8], yerr=[0.1], fmt="s", color="#22c55e", markersize=8, capsize=4, label="Balasubramanian 2009 (0.3%)")
    ax1.errorbar([1.1], [0.35], yerr=[0.15], fmt="^", color="#f59e0b", markersize=8, capsize=4, label="Natural 1.1% ref.")
    ax1.set_xlabel("¹³C Concentration (%)")
    ax1.set_ylabel("Hahn-Echo T₂ (ms)")
    ax1.set_title("Isotope Concentration Scaling")
    ax1.grid(True, which="both")
    ax1.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)

    conv = d.get("convergence", {})
    ords = conv.get("cce_order", [])
    if ords:
        ax2.bar([f"CCE-{x['cce_order']}" for x in ords], [x["t2_ms"] for x in ords], color=["#f59e0b", "#38bdf8", "#22c55e"][: len(ords)], width=0.5)
        for idx, x in enumerate(ords):
            ax2.text(idx, x["t2_ms"] + 0.15, f"{x['t2_ms']:.3f} ms", ha="center", fontsize=9, fontweight="bold")
        ax2.set_ylabel("Hahn-Echo T₂ (ms) at 1.1% ¹³C")
        ax2.set_title("CCE Order Convergence")
        ax2.grid(axis="y")
    fig.suptitle("G06F: PyCCE Nuclear-Spin Bath Dynamics (Generated from reports/g06f_quantum_dynamics.json)", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "g06f_pycce_coherence.svg", format="svg", bbox_inches="tight")
    plt.close(fig)
    return True


def plot_g08a_pareto() -> bool:
    p = REPO_ROOT / "reports" / "g08a_inverse_design.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    par = d.get("pareto_frontier", [])
    if not par:
        return False
    _style()
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    xs = [r["purification_decades_below_nat"] for r in par]
    ys = [r["eta_ac_nt_sqrt_hz"] for r in par]
    ax.plot(xs, ys, "o-", color="#a78bfa", linewidth=2, markersize=7, label="Pareto frontier (matched 300 K controls)")
    nat = d.get("reference_natural_1p1pct")
    c03 = d.get("reference_conventional_0p3pct")
    knee = d.get("diminishing_returns_knee")
    if nat:
        ax.scatter([nat["purification_decades_below_nat"]], [nat["eta_ac_nt_sqrt_hz"]], s=110, color="#ef4444", zorder=5, label=f"Natural ~1.1% ({nat['eta_ac_nt_sqrt_hz']:.1f} nT/√Hz)")
    if c03:
        ax.scatter([c03["purification_decades_below_nat"]], [c03["eta_ac_nt_sqrt_hz"]], s=110, color="#f59e0b", zorder=5, label=f"Conv. ~0.3% ({c03['eta_ac_nt_sqrt_hz']:.1f} nT/√Hz)")
    if knee:
        ax.scatter([knee["purification_decades_below_nat"]], [knee["eta_ac_nt_sqrt_hz"]], s=120, marker="*", color="#22c55e", zorder=6, label=f"T₁ knee {knee['c_13c_pct']:.2f}% ({knee['eta_ac_nt_sqrt_hz']:.1f} nT/√Hz)")
    ax.set_xlabel("Purification Effort (decades below natural 1.1% ¹³C)")
    ax.set_ylabel("AC Magnetometry Sensitivity η_AC (nT/√Hz)")
    ax.set_title("G08A: Scoped Pareto Design Frontier (Diamond NV⁻, 300 K)")
    ax.grid(True)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "g08a_pareto_frontier.svg", format="svg")
    plt.close(fig)
    return True


def plot_g06e_spin_phonon() -> bool:
    p = REPO_ROOT / "reports" / "g06e_spin_phonon.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = [r for r in d.get("mode_couplings", []) if r.get("status") == "PASS"]
    if not rows:
        return False
    _style()
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    labels = [f"m{r['mode_index']} ({r['irrep_approx']})\n{r['freq_cm1']:.1f} cm⁻¹" for r in rows]
    g_ax = [r["g_axial_zpf_hz"] * 1e-6 for r in rows]
    g_tr = [r["g_trans_zpf_hz"] * 1e-6 for r in rows]
    x = np.arange(len(rows))
    w = 0.36
    ax.bar(x - w / 2, g_ax, width=w, color="#38bdf8", label="Axial |∂D/∂Q|·Q_zpf (MHz)")
    ax.bar(x + w / 2, g_tr, width=w, color="#ec4899", label="Transverse |∂E/∂Q|·Q_zpf (MHz)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Zero-Point Spin–Phonon Coupling g_k (MHz)")
    ax.set_title("G06E: Ab Initio Spin–Phonon Coupling & C₃ᵥ Selection Rules (PyZFS)")
    ax.grid(axis="y")
    ax.legend(facecolor="#0f172a", edgecolor="#475569")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "g06e_spin_phonon_modes.svg", format="svg")
    plt.close(fig)
    return True


def main() -> None:
    results = {
        "g06d_pyzfs_benchmark.svg": plot_g06d_zfs_benchmark(),
        "g06f_pycce_coherence.svg": plot_g06f_pycce_isotope_and_convergence(),
        "g08a_pareto_frontier.svg": plot_g08a_pareto(),
        "g06e_spin_phonon_modes.svg": plot_g06e_spin_phonon(),
    }
    print("Generated plots:", results)


if __name__ == "__main__":
    main()
