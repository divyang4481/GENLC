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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = []
    for fn in (
        plot_dft_convergence,
        plot_eos_birch_murnaghan,
        plot_hyperfine_angle_comparison,
        plot_quantum_joint_convergence,
    ):
        p = fn()
        if p is not None:
            generated.append(str(p))
    print(f"Generated {len(generated)} report-backed SVG plots: {generated}")


if __name__ == "__main__":
    main()
