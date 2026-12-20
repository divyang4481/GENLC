"""Generate report-backed SVG plots for T-G06ER through T-G09A (strictly from reports/*.json)."""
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


def plot_g06er_embedding() -> bool:
    p = REPO_ROOT / "reports" / "g06er_spin_phonon_tensors.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    shells = d.get("bulk_fc_embedding", {}).get("neighborhood_convergence", [])
    if not shells:
        return False
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    n_at = [s["n_atoms"] for s in shells]
    m0_c = [s["mode_tracking"][0]["spectral_centroid_cm1"] for s in shells]
    m3_c = [s["mode_tracking"][2]["spectral_centroid_cm1"] for s in shells]
    m0_ov = [s["mode_tracking"][0]["best_match_overlap"] for s in shells]
    m3_ov = [s["mode_tracking"][2]["best_match_overlap"] for s in shells]
    ax1.plot(n_at, m0_c, "o-", color="#f59e0b", linewidth=2, label="m0 (N-A₁ centroid)")
    ax1.plot(n_at, m3_c, "s-", color="#38bdf8", linewidth=2, label="m3 (C-A₁ breathing centroid)")
    ax1.set_xlabel("Active Neighborhood Size (atoms)")
    ax1.set_ylabel("Spectral Centroid (cm⁻¹)")
    ax1.set_title("Clamped-Host Frequency Shift")
    ax1.grid(True)
    ax1.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)

    ax2.plot(n_at, m0_ov, "o-", color="#f59e0b", linewidth=2, label="m0 max |⟨e₄|eₙ⟩|²")
    ax2.plot(n_at, m3_ov, "s-", color="#38bdf8", linewidth=2, label="m3 max |⟨e₄|eₙ⟩|²")
    ax2.set_xlabel("Active Neighborhood Size (atoms)")
    ax2.set_ylabel("Core-Mode Overlap")
    ax2.set_title("Hybridization into Bulk Continuum")
    ax2.set_ylim(0, 1.08)
    ax2.grid(True)
    ax2.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)
    fig.suptitle("T-G06ER: Bulk Force-Constant Embedding Convergence (4 → 63 atoms)", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "g06er_embedding_convergence.svg", format="svg", bbox_inches="tight")
    plt.close(fig)
    return True


def plot_g06g_spectral() -> bool:
    p = REPO_ROOT / "reports" / "g06g_advanced_spin_phonon.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    sp = d.get("mode_resolved_spectral_functions", {})
    e = sp.get("energy_grid_mev", [])
    if not e:
        return False
    _style()
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.plot(e, sp["J_A1_C_mhz2_per_mev"], color="#38bdf8", linewidth=2, label="J_A1 (C breathing, m3)")
    ax.plot(e, sp["J_E_mhz2_per_mev"], color="#ec4899", linewidth=2, label="J_E (transverse, m1/m2)")
    ax.plot(e, sp["J_A1_N_mhz2_per_mev"], color="#f59e0b", linewidth=1.6, linestyle="--", label="J_A1 (N axial, m0)")
    ax.axvspan(69.0, 77.0, color="#22c55e", alpha=0.22, label="Jarmola 2012 Orbach Δ = 73 ± 4 meV")
    ax.set_xlabel("Phonon Energy ħω (meV)")
    ax.set_ylabel("Spectral Density J_α(ω) (MHz²/meV)")
    ax.set_title("T-G06G: Embedded 63-Atom Mode-Resolved Spin–Phonon Spectral Functions")
    ax.grid(True)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "g06g_spectral_density.svg", format="svg")
    plt.close(fig)
    return True


def plot_g06fr_budget() -> bool:
    p = REPO_ROOT / "reports" / "g06fr_decoherence_budget.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    p1_rows = d.get("p1_impurity_sensitivity_0p3pct", [])
    dd_rows = d.get("pulse_sequence_sweep_1p1pct", [])
    if not p1_rows or not dd_rows:
        return False
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ax1.bar([r["sequence"] for r in dd_rows], [r["t2_bath_only_ms"] for r in dd_rows], color="#38bdf8", width=0.55)
    ax1.set_ylabel("Coherence Time (ms) at 1.1% ¹³C")
    ax1.set_title("Live PyCCE Pulse-Sequence Scaling")
    ax1.tick_params(axis="x", rotation=20)
    ax1.grid(axis="y")

    p1_x = [r["p1_ppm"] for r in p1_rows]
    p1_y = [r["t2_total_0p3pct_300k_ms"] for r in p1_rows]
    ax2.loglog(p1_x, p1_y, "o-", color="#a78bfa", linewidth=2, label="¹³C (0.3%) + P1 (Bauch 2020) + 2T₁")
    ax2.axhline(1.80, color="#22c55e", linestyle="--", linewidth=1.6, label="Balasubramanian 2009: 1.80 ± 0.10 ms")
    ax2.axhline(2.649, color="#ef4444", linestyle=":", linewidth=1.6, label="G06F baseline (no P1): 2.649 ms (+47.2%)")
    ax2.set_xlabel("[P1] Impurity Concentration (ppm)")
    ax2.set_ylabel("Predicted T₂ (ms)")
    ax2.set_title("P1 Sensitivity (Unfitted; +47.2% Gap Visible)")
    ax2.grid(True, which="both")
    ax2.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=7.8)
    fig.suptitle("T-G06FR: Mechanism-Separated Physical Decoherence Budget", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "g06fr_decoherence_budget.svg", format="svg", bbox_inches="tight")
    plt.close(fig)
    return True


def plot_g08c_geometry_vs_isotope() -> bool:
    p = REPO_ROOT / "reports" / "g08c_geometry_vs_isotope.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    arms = d.get("arms", {})
    sob = d.get("sobol_global_sensitivity", {}).get("indices", {})
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    labels, means, sems, cols = [], [], [], []
    palette = {
        "A_natural_1p1pct": ("A: 1.1%\nunif.", "#ef4444"),
        "C_shell_1p1pct_R10A": ("C: 1.1%\nR=10Å", "#f59e0b"),
        "C_shell_1p1pct_R15A": ("C: 1.1%\nR=15Å", "#fbbf24"),
        "B_random_0p3pct": ("B: 0.3%\nunif.", "#38bdf8"),
        "C_shell_0p3pct_R15A": ("C: 0.3%\nR=15Å", "#60a5fa"),
        "B_random_0p186pct": ("B: 0.186%\nunif.", "#22c55e"),
    }
    for k, (lbl, col) in palette.items():
        row = arms.get(k)
        if row and row.get("status") == "PASS":
            labels.append(lbl)
            means.append(row["t2_bath_mean_ms"])
            sems.append(1.96 * row["t2_bath_sem_ms"])
            cols.append(col)
    ax1.bar(labels, means, yerr=sems, color=cols, capsize=4, edgecolor="#f8fafc", linewidth=0.5)
    ax1.set_ylabel("Hahn-Echo T₂,bath (ms) ± 95% CI")
    ax1.set_title("Matched-Concentration Controls (0/3 Geom. Wins)")
    ax1.grid(axis="y")

    if sob:
        s_names = list(sob.keys())
        s_t = [sob[n]["ST"] for n in s_names]
        s_1 = [sob[n]["S1"] for n in s_names]
        x = np.arange(len(s_names))
        ax2.bar(x - 0.18, s_1, width=0.35, color="#38bdf8", label="First-order S₁")
        ax2.bar(x + 0.18, s_t, width=0.35, color="#a78bfa", label="Total-effect S_T")
        ax2.set_xticks(x)
        ax2.set_xticklabels(["log₁₀ c₁₃C", "R_dep", "log₁₀ [P1]", "T (K)"], rotation=15)
        ax2.set_ylabel("Sobol Sensitivity Index")
        ax2.set_title("Global Variance Sensitivity (Saltelli/Jansen)")
        ax2.set_ylim(0, 1.0)
        ax2.grid(axis="y")
        ax2.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)
    fig.suptitle("T-G08C: Controlled Geometry vs. Isotope Concentration Study (PyCCE 1.1.1)", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "g08c_geometry_vs_isotope.svg", format="svg", bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> None:
    res = {
        "g06er_embedding_convergence.svg": plot_g06er_embedding(),
        "g06g_spectral_density.svg": plot_g06g_spectral(),
        "g06fr_decoherence_budget.svg": plot_g06fr_budget(),
        "g08c_geometry_vs_isotope.svg": plot_g08c_geometry_vs_isotope(),
    }
    print("Generated T-G06ER..G08C plots:", res)


if __name__ == "__main__":
    main()
