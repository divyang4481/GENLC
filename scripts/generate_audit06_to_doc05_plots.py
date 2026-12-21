"""Generate report-backed SVG plots for T-AUDIT06 .. T-G09B (strictly from reports/*.json; no hand-entered numbers)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = REPO_ROOT / "docs" / "assets" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams["svg.hashsalt"] = "genlc"  # deterministic SVG ids


def _load(name: str) -> dict | None:
    p = REPO_ROOT / "reports" / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _style() -> None:
    plt.rcParams.update({"figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b", "axes.edgecolor": "#475569",
                         "axes.labelcolor": "#e2e8f0", "xtick.color": "#cbd5e1", "ytick.color": "#cbd5e1",
                         "text.color": "#f8fafc", "grid.color": "#334155", "grid.alpha": 0.6, "font.size": 10})


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / name, format="svg", metadata={"Date": None})
    plt.close(fig)
    print("wrote", name)


def plot_g08e() -> None:
    d = _load("g08e_revival_geometry_confirmation")
    if not d:
        return
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    keys = [k for k in ("H1E", "H2E", "H3E", "E2E") if k in d["results"]]
    for i, k in enumerate(keys):
        r = d["results"][k]
        lo, hi = r["ratio_ci95_boot"]
        col = "#f59e0b" if r.get("primary") else ("#94a3b8" if r["family"] != "confirmatory" else "#38bdf8")
        ax.errorbar(i, r["ratio_geomean"], yerr=[[r["ratio_geomean"] - lo], [hi - r["ratio_geomean"]]], fmt="o", color=col, capsize=6, ms=8)
        ax.annotate(f"{r['c13_pct']}% 13C, R={r['r_dep_a']:.0f} A\nn={r['n_pairs']}", (i, hi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.axhline(1.0, color="#cbd5e1", lw=1)
    ax.axhline(1.10, color="#ef4444", ls="--", lw=1, label="preregistered 10% margin")
    ax.set_xticks(range(len(keys)), keys)
    ax.set_ylabel("T2(depleted core) / T2(uniform)  [geo-mean, CI95]")
    ax.set_title("G08E revival-sampled CCE-2 confirmation (SYNTHETIC, exact-count pairs)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, "g08e_revival_confirmation.svg")


def plot_q04() -> None:
    d = _load("q04_universal_gates")
    if not d:
        return
    g = d["scientific_gates"]["Q04_2_robust_electron_pi2_holdout"]
    _style()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    names = list(g["holdout_fidelity"])
    inf = [1 - g["holdout_fidelity"][n] for n in names]
    ax.bar(names, inf, color=["#64748b", "#94a3b8", "#38bdf8", "#f59e0b"][: len(names)])
    ax.axhline(1 - g["target"], color="#ef4444", ls="--", label=f"preregistered target 1-F = {1 - g['target']:.0e}")
    ax.set_yscale("log")
    ax.set_ylabel("hold-out mean infidelity (2% amplitude error)")
    ax.set_title(f"Q04 electron pi/2 robustness: gate {g['status']} (SYNTHETIC)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y")
    _save(fig, "q04_robust_pulses.svg")


def plot_g06fr3() -> None:
    d = _load("g06fr3_physical_noise_coherence")
    if not d:
        return
    g = d["scientific_gates"]["G06FR3_2_B1_isotopically_pure_prediction"]
    _style()
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    lo, hi = g["pi90_ms"]
    ax.barh([0], [hi - lo], left=[lo], height=0.4, color="#38bdf8", alpha=0.7, label="model PI90 (bath + T1 + P1)")
    mlo, mhi = g["measurement_ms"]
    ax.barh([0], [mhi - mlo], left=[mlo], height=0.2, color="#f59e0b", label="benchmark B1 (EXPERIMENTAL_REFERENCE)")
    ax.set_yticks([])
    ax.set_xlabel("Hahn-echo T2 at 0.3% 13C (ms)")
    ax.set_title(f"G06FR3 B1: {g['status']} (percentile {g['measurement_percentile']:.1f}%)")
    ax.legend(fontsize=8, loc="upper right")
    _save(fig, "g06fr3_b1_prediction.svg")


def plot_gate_summary() -> None:
    stages = ["audit06_corrections", "g06hr_tensor_derivatives", "g08e_revival_geometry_confirmation", "g06i_spin_phonon_relaxation",
              "g06fr3_physical_noise_coherence", "g05dr6_2d_refinement", "q04_universal_gates", "q05_qpu_register",
              "q06_geometry_optimization", "g09b_engineering_proposals", "eng04_engineering"]
    cats = {"pass": ("PASS", "SUPPORTED", "CONSISTENT", "SUPERIORITY", "CPU_RETAINED", "ADOPT"),
            "fail": ("FAIL", "INCONSISTENT", "NOT_SUPPORTED"),
            "open": ("UNRESOLVED", "PARTIAL", "INCONCLUSIVE", "RESOURCE", "CONDITIONAL", "OPEN", "MARGINAL", "EQUIVALENT", "REPORTED", "NOT_RUN")}
    rows = []
    for s in stages:
        d = _load(s)
        if not d:
            continue
        c = {"pass": 0, "fail": 0, "open": 0}
        for v in d.get("scientific_gates", {}).values():
            st = v.get("status") if isinstance(v, dict) else None
            st = str(st if st is not None else "OPEN")
            k = "open" if any(x in st for x in cats["open"]) else ("fail" if st.startswith(cats["fail"]) or "INCONSISTENT" in st else "pass")
            c[k] += 1
        rows.append((s.split("_")[0].upper(), c))
    if not rows:
        return
    _style()
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    left = [0] * len(rows)
    for k, col in (("pass", "#22c55e"), ("open", "#f59e0b"), ("fail", "#ef4444")):
        vals = [r[1][k] for r in rows]
        ax.barh([r[0] for r in rows], vals, left=left, color=col, label=k.upper() if k != "open" else "PARTIAL / CONDITIONAL / UNRESOLVED / REPORTED")
        left = [a + b for a, b in zip(left, vals)]
    ax.invert_yaxis()
    ax.set_xlabel("number of scientific gates")
    ax.set_title("AUDIT06 -> G09B/ENG04 gate outcomes (from reports/*.json)")
    ax.legend(fontsize=7, loc="lower right")
    _save(fig, "audit06_to_doc05_gate_summary.svg")


if __name__ == "__main__":
    plot_g08e()
    plot_q04()
    plot_g06fr3()
    plot_gate_summary()
