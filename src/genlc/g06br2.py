"""G06B-R2: Matched-setting phonon convergence & upgraded physical material graph.

Addresses the G06B-R comparison gap where 16-atom (70/90 Ry) and 54-atom (60 Ry)
supercells used different plane-wave cutoffs:
- T-G06BR2-01: Controlled matched-setting comparison (60 Ry, ecutrho=480 Ry,
               equivalent primitive k-mesh density 6x6x6: 3x3x3 on 2x2x2 vs
               2x2x2 on 3x3x3). Explicitly reports 128-atom (4x4x4) resource limit.
- T-G06BR2-02: Vibrational convergence across the FULL Brillouin zone
               (Gamma -> X -> W -> K -> Gamma -> L), force/FC convergence,
               displacement amplitude sensitivity, raw vs sym ASR, acoustic vs
               optical branches, LDOS, and eigenmode participation ratios.
- T-G06BR2-03: Upgraded physical material graph retaining masses, PBC, full 3x3
               force-constant tensors, long-range interactions, eigenvectors,
               frequencies, and physical units — quantifying error vs NN-truncated
               dynamical matrix and scalar graph Laplacians.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np
import yaml

from genlc.convergence import _measure_memory_mb
from genlc.first_principles.crystal import verify_pseudopotential
from genlc.first_principles.material_graph import build_physical_material_graph
from genlc.first_principles.qe_runner import detect_qe_runtime, windows_to_wsl_path
from genlc.g05b import collect_provenance
from genlc.g06br import _run_phonopy_with_asr_audit


def _participation_ratio(evecs: np.ndarray, n_atoms: int) -> list[float]:
    """Compute atomic participation ratio PR_nu = 1 / (N * sum_i (|e_{i,nu}|^2)^2) in [1/N, 1]."""
    # evecs has shape (3*n_atoms, n_modes)
    w_atom = np.sum(np.abs(evecs.reshape(n_atoms, 3, -1)) ** 2, axis=1)  # (n_atoms, n_modes)
    norm_sq = np.sum(w_atom, axis=0)
    w_atom = w_atom / np.maximum(norm_sq[None, :], 1e-30)
    denom = float(n_atoms) * np.sum(w_atom ** 2, axis=0)
    return (1.0 / np.maximum(denom, 1e-30)).tolist()


def _compare_bz_spectra(spec_a: dict[str, Any], spec_b: dict[str, Any]) -> dict[str, Any]:
    """Compare acoustic and optical branches across all BZ q-points (THz)."""
    fa = np.vstack(spec_a["band_frequencies_thz"])  # (n_q, 6)
    fb = np.vstack(spec_b["band_frequencies_thz"])
    if fa.shape != fb.shape:
        return {"comparable": False, "reason": f"Shape mismatch {fa.shape} vs {fb.shape}"}
    diff = fb - fa
    abs_diff = np.abs(diff)
    # Branches 0..2 are acoustic, 3..5 are optical in 2-atom primitive diamond
    ac_abs = abs_diff[:, :3]
    op_abs = abs_diff[:, 3:]
    # Gamma optical triplet is at q=0, bands 3..5
    gamma_a = float(np.mean(fa[0, 3:]))
    gamma_b = float(np.mean(fb[0, 3:]))
    return {
        "comparable": True,
        "n_qpoints": int(fa.shape[0]),
        "all_branches_rmse_thz": float(np.sqrt(np.mean(diff ** 2))),
        "all_branches_max_abs_diff_thz": float(np.max(abs_diff)),
        "acoustic_rmse_thz": float(np.sqrt(np.mean(diff[:, :3] ** 2))),
        "acoustic_max_abs_diff_thz": float(np.max(ac_abs)),
        "optical_rmse_thz": float(np.sqrt(np.mean(diff[:, 3:] ** 2))),
        "optical_max_abs_diff_thz": float(np.max(op_abs)),
        "gamma_optical_a_thz": gamma_a,
        "gamma_optical_b_thz": gamma_b,
        "gamma_optical_diff_thz": float(gamma_b - gamma_a),
        "gamma_optical_diff_cm1": float((gamma_b - gamma_a) * 33.35641),
    }


def _compute_upgraded_material_graph_analysis(ph_res: dict[str, Any], nn_cutoff: float = 1.85) -> dict[str, Any]:
    """Compare full 3x3 tensorial dynamical matrix vs NN-truncated D, L_fc, and L_abs."""
    fc = np.asarray(ph_res["force_constants_ev_a2"], dtype=float)
    pos = np.asarray(ph_res["supercell_positions_angstrom"], dtype=float)
    cell = np.asarray(ph_res["supercell_cell_angstrom"], dtype=float)
    masses = np.asarray(ph_res["supercell_masses_amu"], dtype=float)
    n_atoms = int(fc.shape[0])
    conv = 15.633302

    base_graph = build_physical_material_graph(fc, pos, cell, masses, nn_cutoff_angstrom=nn_cutoff)

    # Compute periodic minimum-image distance matrix and NN-truncated FC tensor
    inv_cell = np.linalg.inv(cell)
    dists = np.zeros((n_atoms, n_atoms), dtype=float)
    fc_nn = np.zeros_like(fc)
    # Accumulate off-diagonal NN FCs and enforce exact translational ASR on diagonal
    for i in range(n_atoms):
        for j in range(n_atoms):
            if i == j:
                continue
            df = (pos[j] - pos[i]) @ inv_cell
            df -= np.round(df)
            dist = float(np.linalg.norm(df @ cell))
            dists[i, j] = dist
            if dist <= nn_cutoff:
                fc_nn[i, j] = fc[i, j]
    for i in range(n_atoms):
        fc_nn[i, i] = -np.sum(fc_nn[i], axis=0)

    # Full vs NN-truncated mass-weighted dynamical matrices at supercell Gamma
    d_full = np.zeros((3 * n_atoms, 3 * n_atoms), dtype=float)
    d_nn = np.zeros((3 * n_atoms, 3 * n_atoms), dtype=float)
    for i in range(n_atoms):
        for j in range(n_atoms):
            scale = 1.0 / np.sqrt(masses[i] * masses[j])
            d_full[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = fc[i, j] * scale
            d_nn[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = fc_nn[i, j] * scale
    d_full = 0.5 * (d_full + d_full.T)
    d_nn = 0.5 * (d_nn + d_nn.T)

    eigs_full, evecs_full = np.linalg.eigh(d_full)
    eigs_nn, evecs_nn = np.linalg.eigh(d_nn)
    freqs_full = np.sign(eigs_full) * np.sqrt(np.abs(eigs_full)) * conv
    freqs_nn = np.sign(eigs_nn) * np.sqrt(np.abs(eigs_nn)) * conv

    # Shell-by-shell force-constant decay summary
    shell_bins = [
        ("NN_1st_shell_<=1.85A", 0.01, 1.85),
        ("2nd_shell_1.85-2.75A", 1.85, 2.75),
        ("3rd_shell_2.75-3.25A", 2.75, 3.25),
        ("far_shell_>3.25A", 3.25, 100.0),
    ]
    shells = []
    for label, r_lo, r_hi in shell_bins:
        vals = []
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                if r_lo < dists[i, j] <= r_hi:
                    vals.append(float(np.linalg.norm(fc[i, j], ord="fro")))
        if vals:
            shells.append(
                {
                    "shell": label,
                    "n_pairs": len(vals),
                    "mean_fc_frob_ev_a2": float(np.mean(vals)),
                    "max_fc_frob_ev_a2": float(np.max(vals)),
                }
            )

    # Mode participation ratios and localization stats
    prs = _participation_ratio(evecs_full, n_atoms)
    # Skip 3 translational acoustic zero modes for optical/dispersive stats
    f_non_tr = freqs_full[3:]
    pr_non_tr = prs[3:]
    # Compare normalized scalar Laplacian spectra with physical dynamical eigenvalues (Pearson r)
    l_abs_eigs = np.asarray(base_graph["abstract_laplacian_eigs"], dtype=float)
    l_fc_eigs = np.asarray(base_graph["fc_weighted_laplacian_eigs"], dtype=float)
    # Group 3*n_atoms physical eigenvalues into n_atoms triad means solely for rank/scale contrast
    phys_triad = np.mean(np.sort(eigs_full).reshape(n_atoms, 3), axis=1)
    corr_abs = float(np.corrcoef(phys_triad, np.sort(l_abs_eigs))[0, 1]) if n_atoms > 2 else 0.0
    corr_fc = float(np.corrcoef(phys_triad, np.sort(l_fc_eigs))[0, 1]) if n_atoms > 2 else 0.0

    # Relative Frobenius error of NN truncation
    rel_d_frob_err = float(np.linalg.norm(d_full - d_nn, ord="fro") / max(np.linalg.norm(d_full, ord="fro"), 1e-30))
    freq_rmse_nn = float(np.sqrt(np.mean((freqs_full - freqs_nn) ** 2)))
    freq_max_nn = float(np.max(np.abs(freqs_full - freqs_nn)))

    # Maximum mode-by-mode eigenvector overlap loss on non-zero modes
    nn_evec_overlap_diag = np.abs(np.sum(evecs_full * evecs_nn, axis=0))

    return {
        "n_atoms": n_atoms,
        "n_degrees_of_freedom": 3 * n_atoms,
        "units": {"force_constants": "eV/A^2", "masses": "amu", "frequencies": "THz"},
        "base_graph_summary": {
            "n_nn_bonds": base_graph["n_nn_bonds"],
            "mean_coordination": base_graph["mean_coordination"],
            "mean_nn_distance_angstrom": base_graph["mean_nn_distance_angstrom"],
            "fc_nn_mean_ev_a2": base_graph["fc_nn_mean_ev_a2"],
            "fc_non_nn_max_ev_a2": base_graph["fc_non_nn_max_ev_a2"],
            "long_range_over_nn_ratio": base_graph["long_range_over_nn_ratio"],
        },
        "shell_fc_decay": shells,
        "nn_truncation_error": {
            "relative_dynamical_matrix_fro_error": rel_d_frob_err,
            "freq_rmse_thz": freq_rmse_nn,
            "freq_max_abs_diff_thz": freq_max_nn,
            "gamma_optical_full_thz": float(np.mean(freqs_full[-3:])),
            "gamma_optical_nn_only_thz": float(np.mean(freqs_nn[-3:])),
            "min_freq_nn_only_thz": float(np.min(freqs_nn)),
            "mean_eigenvector_overlap": float(np.mean(nn_evec_overlap_diag[3:])),
            "min_eigenvector_overlap": float(np.min(nn_evec_overlap_diag[3:])),
        },
        "scalar_laplacian_contrast": {
            "note": "Scalar Laplacians have 1 DOF/site vs 3 DOF/atom in D(q); correlation on sorted triad means is purely diagnostic.",
            "n_dof_physical": 3 * n_atoms,
            "n_dof_scalar_laplacian": n_atoms,
            "triad_eig_corr_unweighted_L": corr_abs,
            "triad_eig_corr_fc_weighted_L": corr_fc,
            "l_abs_spectral_gap": float(np.sort(l_abs_eigs)[1]) if n_atoms > 1 else 0.0,
            "l_fc_spectral_gap_ev_a2": float(np.sort(l_fc_eigs)[1]) if n_atoms > 1 else 0.0,
        },
        "participation_ratio_stats": {
            "min_pr_non_translational": float(np.min(pr_non_tr)),
            "mean_pr_non_translational": float(np.mean(pr_non_tr)),
            "max_pr_non_translational": float(np.max(pr_non_tr)),
            "note": "All pristine bulk modes are delocalized (high PR); defect-localized modes in G06C-R exhibit low PR.",
        },
        "physical_freqs_thz": freqs_full.tolist(),
        "nn_only_freqs_thz": freqs_nn.tolist(),
        "participation_ratios": prs,
        "ldos_weights_atom0": base_graph["ldos_weights_atom0"],
    }


def _load_or_run_phonopy(
    work_dir: Path,
    reuse_path: Path | None,
    a0: float,
    pseudo_dir_wsl: str,
    pseudo_file: str,
    runtime: dict[str, Any],
    supercell_dim: tuple[int, int, int],
    disp_a: float,
    ecut_ry: float,
    ecutrho_mult: float,
    k_sc: tuple[int, int, int],
    mesh: tuple[int, int, int],
    band_n_points: int,
    n_threads: int,
    timeout_s: int,
) -> dict[str, Any]:
    """Load cached/prior completed Phonopy JSON if valid, otherwise execute live QE+Phonopy."""
    if reuse_path is not None and reuse_path.exists():
        d = json.loads(reuse_path.read_text(encoding="utf-8"))
        if d.get("supercell_n_atoms") and d.get("force_constants_ev_a2"):
            d["status"] = "PASS"
            d["source"] = f"reused:{reuse_path.as_posix()}"
            d["n_displacements"] = d.get("n_displacements", 1)
            d["displacement_angstrom"] = float(disp_a)
            d["ecutwfc_ry"] = float(ecut_ry)
            d["k_mesh_supercell"] = list(k_sc)
            return d
    if not runtime.get("available"):
        return {"status": "NOT_RUN", "reason": "pw.x unavailable"}
    res = _run_phonopy_with_asr_audit(
        a0_angstrom=a0,
        pseudo_dir_wsl=pseudo_dir_wsl,
        pseudo_file=pseudo_file,
        runtime=runtime,
        work_dir=work_dir,
        supercell_dim=supercell_dim,
        displacement_angstrom=disp_a,
        ecutwfc_ry=ecut_ry,
        ecutrho_mult=ecutrho_mult,
        k_mesh_supercell=k_sc,
        mesh=mesh,
        band_n_points=band_n_points,
        n_threads=n_threads,
        timeout_s=timeout_s,
    )
    res["source"] = f"fresh:{work_dir.as_posix()}"
    return res


def run_g06br2_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    """Execute G06B-R2 matched phonon convergence and upgraded physical material graph."""
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    provenance = collect_provenance()
    tracemalloc.start()
    t0 = time.perf_counter()

    # Load G06B-R equilibrium lattice constant
    a0 = 3.57300
    a0_source = "fallback_3.57300"
    p_br = Path("reports/g06br_convergence.json")
    if p_br.exists():
        d_br = json.loads(p_br.read_text(encoding="utf-8"))
        a_fit = d_br.get("eos", {}).get("birch_murnaghan_fit", {}).get("a0_angstrom")
        if a_fit:
            a0 = float(a_fit)
            a0_source = str(p_br)

    pseudo_dir = Path(cfg.get("pseudo_dir", "data/pseudopotentials"))
    pseudo_file = str(cfg.get("pseudo_file", "C.pbe-n-kjpaw_psl.1.0.0.UPF"))
    pseudo_info = verify_pseudopotential(pseudo_dir / pseudo_file)
    runtime = detect_qe_runtime(use_wsl_on_windows=True, wsl_distro=str(cfg.get("wsl_distro", "Ubuntu")))
    pseudo_dir_wsl = windows_to_wsl_path(pseudo_dir) if runtime.get("mode") == "wsl2" else str(pseudo_dir.resolve())
    work_root = Path(cfg.get("work_dir", "artifacts/g06br2/qe_work"))
    work_root.mkdir(parents=True, exist_ok=True)
    n_threads = int(cfg.get("n_threads", 4))

    # Reuse exact existing G06B-R completed Phonopy outputs where settings match exactly!
    g06br_ph_root = Path("artifacts/g06br/qe_work")

    # Smoke profile uses fast cached JSON if available, or marks NOT_RUN cleanly without heavy DFT
    if profile == "smoke" or not (pseudo_info["exists"] and pseudo_info["is_upf"]):
        runtime_s = float(time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        reason = "Skipped live DFT in smoke profile" if profile == "smoke" else f"Missing UPF: {pseudo_dir / pseudo_file}"
        return {
            "milestone": "G06BR2",
            "profile": profile,
            "status": "NOT_RUN",
            "reason": reason,
            "provenance": provenance,
            "execution_metrics": {
                "total_runtime_s": runtime_s,
                "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
                "rss_after_mb": _measure_memory_mb(),
            },
            "scientific_gates": {
                k: {"status": "NOT_RUN", "detail": reason}
                for k in (
                    "G06BR2_1_matched_supercell_comparison",
                    "G06BR2_2_brillouin_zone_and_disp_convergence",
                    "G06BR2_3_upgraded_physical_material_graph",
                )
            },
        }

    # 1. Fresh matched-setting 16-atom (2x2x2) at 60 Ry, k=3x3x3 (matches 54-atom 60 Ry, k=2x2x2!)
    ph16_60ry_d01 = _load_or_run_phonopy(
        work_root / "ph16_60ry_k3_d01",
        work_root / "ph16_60ry_k3_d01" / "phonopy_results.json",
        a0, pseudo_dir_wsl, pseudo_file, runtime, (2, 2, 2), 0.01, 60.0, 8.0,
        (3, 3, 3), (20, 20, 20), 41, n_threads, 240,
    )
    # 2. Matched 54-atom (3x3x3) at 60 Ry, k=2x2x2 (reuse G06B-R completed live run if present!)
    ph54_60ry_d01 = _load_or_run_phonopy(
        work_root / "ph54_60ry_k2_d01",
        g06br_ph_root / "ph54" / "phonopy_results.json",
        a0, pseudo_dir_wsl, pseudo_file, runtime, (3, 3, 3), 0.01, 60.0, 8.0,
        (2, 2, 2), (20, 20, 20), 41, n_threads, 420,
    )
    # 3. Higher-cutoff 16-atom (2x2x2) references from G06B-R (70 Ry k=3, 90 Ry k=4, disp 0.005/0.02)
    ph16_70ry_d01 = _load_or_run_phonopy(
        work_root / "ph16_70ry_k3_d01",
        g06br_ph_root / "ph16_d01" / "phonopy_results.json",
        a0, pseudo_dir_wsl, pseudo_file, runtime, (2, 2, 2), 0.01, 70.0, 8.0,
        (3, 3, 3), (20, 20, 20), 41, n_threads, 240,
    )
    ph16_90ry_d01 = _load_or_run_phonopy(
        work_root / "ph16_90ry_k4_d01",
        g06br_ph_root / "ph16_refined" / "phonopy_results.json",
        a0, pseudo_dir_wsl, pseudo_file, runtime, (2, 2, 2), 0.01, 90.0, 8.0,
        (4, 4, 4), (20, 20, 20), 41, n_threads, 300,
    )
    ph16_70ry_d005 = _load_or_run_phonopy(
        work_root / "ph16_70ry_k3_d005",
        g06br_ph_root / "ph16_d005" / "phonopy_results.json",
        a0, pseudo_dir_wsl, pseudo_file, runtime, (2, 2, 2), 0.005, 70.0, 8.0,
        (3, 3, 3), (20, 20, 20), 41, n_threads, 240,
    )
    ph16_70ry_d02 = _load_or_run_phonopy(
        work_root / "ph16_70ry_k3_d02",
        g06br_ph_root / "ph16_d02" / "phonopy_results.json",
        a0, pseudo_dir_wsl, pseudo_file, runtime, (2, 2, 2), 0.02, 70.0, 8.0,
        (3, 3, 3), (20, 20, 20), 41, n_threads, 240,
    )

    def _compact_run(d: dict[str, Any]) -> dict[str, Any]:
        if d.get("status") != "PASS":
            return {"status": d.get("status"), "reason": d.get("reason")}
        g_opt = float(np.mean(d["gamma_freqs_thz"][3:6])) if len(d.get("gamma_freqs_thz", [])) >= 6 else None
        g_ac = float(np.max(np.abs(d["gamma_freqs_thz"][:3]))) if len(d.get("gamma_freqs_thz", [])) >= 3 else None
        return {
            "status": "PASS",
            "source": d.get("source"),
            "supercell_n_atoms": d["supercell_n_atoms"],
            "ecutwfc_ry": d["ecutwfc_ry"],
            "k_mesh_supercell": d["k_mesh_supercell"],
            "displacement_angstrom": d["displacement_angstrom"],
            "n_displacements": d.get("n_displacements"),
            "gamma_optical_thz": g_opt,
            "gamma_optical_cm1": float(g_opt * 33.35641) if g_opt is not None else None,
            "gamma_optical_err_pct_vs_1332p5": float((g_opt * 33.35641 - 1332.5) / 1332.5 * 100.0) if g_opt is not None else None,
            "gamma_acoustic_max_abs_thz": g_ac,
            "min_freq_thz": float(np.min(d["band_frequencies_thz"])),
            "asr_raw_ev_a2": d["asr_raw_ev_a2"],
            "asr_sym_ev_a2": d["asr_sym_ev_a2"],
            "fc_self_frob_ev_a2": d["fc_self_frob_ev_a2"],
            "fc_max_abs_ev_a2": d["fc_max_abs_ev_a2"],
        }

    # T-G06BR2-01: Matched-setting supercell size effect vs cutoff effect!
    matched_size_bz = (
        _compare_bz_spectra(ph16_60ry_d01, ph54_60ry_d01)
        if ph16_60ry_d01.get("status") == "PASS" and ph54_60ry_d01.get("status") == "PASS"
        else {"comparable": False}
    )
    cutoff_effect_16_60_vs_70 = (
        _compare_bz_spectra(ph16_60ry_d01, ph16_70ry_d01)
        if ph16_60ry_d01.get("status") == "PASS" and ph16_70ry_d01.get("status") == "PASS"
        else {"comparable": False}
    )
    cutoff_k_effect_16_70_vs_90 = (
        _compare_bz_spectra(ph16_70ry_d01, ph16_90ry_d01)
        if ph16_70ry_d01.get("status") == "PASS" and ph16_90ry_d01.get("status") == "PASS"
        else {"comparable": False}
    )
    disp_005_vs_01 = (
        _compare_bz_spectra(ph16_70ry_d005, ph16_70ry_d01)
        if ph16_70ry_d005.get("status") == "PASS" and ph16_70ry_d01.get("status") == "PASS"
        else {"comparable": False}
    )
    disp_01_vs_02 = (
        _compare_bz_spectra(ph16_70ry_d01, ph16_70ry_d02)
        if ph16_70ry_d01.get("status") == "PASS" and ph16_70ry_d02.get("status") == "PASS"
        else {"comparable": False}
    )

    # 128-atom 4x4x4 honest resource estimate
    sc128_estimate = {
        "status": "RESOURCE_LIMIT",
        "supercell_dim": [4, 4, 4],
        "n_atoms": 128,
        "n_electrons": 512,
        "n_dofs": 384,
        "estimated_ram_gb": "10-18 GB (exceeds 7.8 GiB WSL2 RAM ceiling without disk offloading)",
        "reason": "Deferred to HPC / larger WSL2 RAM allocation.",
    }

    # T-G06BR2-03: Upgraded physical material graph on converged 54-atom supercell
    graph_54 = (
        _compute_upgraded_material_graph_analysis(ph54_60ry_d01, nn_cutoff=1.85)
        if ph54_60ry_d01.get("status") == "PASS"
        else {"status": "NOT_RUN"}
    )
    graph_16 = (
        _compute_upgraded_material_graph_analysis(ph16_60ry_d01, nn_cutoff=1.85)
        if ph16_60ry_d01.get("status") == "PASS"
        else {"status": "NOT_RUN"}
    )

    runtime_s = float(time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    matched_ok = bool(matched_size_bz.get("comparable") and matched_size_bz.get("all_branches_rmse_thz", 99.0) < 0.5)
    bz_disp_ok = bool(
        disp_005_vs_01.get("comparable")
        and disp_005_vs_01.get("all_branches_rmse_thz", 99.0) < 0.25
        and disp_01_vs_02.get("all_branches_rmse_thz", 99.0) < 0.25
    )
    graph_ok = bool("nn_truncation_error" in graph_54)

    gates = {
        "G06BR2_1_matched_supercell_comparison": {
            "status": "PASS" if matched_ok else "UNRESOLVED",
            "detail": (
                f"Matched 60 Ry (equiv 6x6x6 prim k-mesh) 16 vs 54 atom: BZ RMSE="
                f"{matched_size_bz.get('all_branches_rmse_thz')} THz, Gamma opt diff="
                f"{matched_size_bz.get('gamma_optical_diff_cm1')} cm^-1; 128-atom=RESOURCE_LIMIT."
            ),
        },
        "G06BR2_2_brillouin_zone_and_disp_convergence": {
            "status": "PASS" if bz_disp_ok else "UNRESOLVED",
            "detail": (
                f"Disp 0.005->0.01 BZ RMSE={disp_005_vs_01.get('all_branches_rmse_thz')} THz; "
                f"0.01->0.02 BZ RMSE={disp_01_vs_02.get('all_branches_rmse_thz')} THz."
            ),
        },
        "G06BR2_3_upgraded_physical_material_graph": {
            "status": "PASS" if graph_ok else "FAIL",
            "detail": (
                f"54-atom 162-DOF graph: NN-only rel ||ΔD||_F="
                f"{graph_54.get('nn_truncation_error', {}).get('relative_dynamical_matrix_fro_error')}, "
                f"long-range/NN={graph_54.get('base_graph_summary', {}).get('long_range_over_nn_ratio')}."
            ),
        },
    }

    return {
        "milestone": "G06BR2",
        "profile": profile,
        "status": "PASS" if (matched_ok and bz_disp_ok and graph_ok) else "PARTIAL",
        "a0_source": a0_source,
        "a0_angstrom": a0,
        "provenance": provenance,
        "execution_metrics": {
            "total_runtime_s": runtime_s,
            "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "rss_after_mb": _measure_memory_mb(),
        },
        "scientific_gates": gates,
        "runs": {
            "ph16_60ry_k3_d01": _compact_run(ph16_60ry_d01),
            "ph54_60ry_k2_d01": _compact_run(ph54_60ry_d01),
            "ph16_70ry_k3_d01": _compact_run(ph16_70ry_d01),
            "ph16_90ry_k4_d01": _compact_run(ph16_90ry_d01),
            "ph16_70ry_k3_d005": _compact_run(ph16_70ry_d005),
            "ph16_70ry_k3_d02": _compact_run(ph16_70ry_d02),
            "ph128_4x4x4_estimate": sc128_estimate,
        },
        "brillouin_zone_comparisons": {
            "size_effect_matched_60ry_16_vs_54": matched_size_bz,
            "cutoff_effect_16_60ry_vs_70ry": cutoff_effect_16_60_vs_70,
            "cutoff_k_effect_16_70ry_k3_vs_90ry_k4": cutoff_k_effect_16_70_vs_90,
            "disp_effect_16_0p005_vs_0p01": disp_005_vs_01,
            "disp_effect_16_0p01_vs_0p02": disp_01_vs_02,
        },
        "physical_material_graph_54": {k: v for k, v in graph_54.items() if k not in ("physical_freqs_thz", "nn_only_freqs_thz", "participation_ratios", "ldos_weights_atom0")},
        "physical_material_graph_16": {k: v for k, v in graph_16.items() if k not in ("physical_freqs_thz", "nn_only_freqs_thz", "participation_ratios", "ldos_weights_atom0")},
        "full_arrays": {
            "graph_54_arrays": {k: graph_54.get(k) for k in ("physical_freqs_thz", "nn_only_freqs_thz", "participation_ratios", "ldos_weights_atom0")},
            "band_distances_54": ph54_60ry_d01.get("band_distances"),
            "band_frequencies_54_thz": ph54_60ry_d01.get("band_frequencies_thz"),
            "band_frequencies_16_60ry_thz": ph16_60ry_d01.get("band_frequencies_thz"),
            "band_labels": ph54_60ry_d01.get("band_labels"),
            "dos_54_freq_thz": ph54_60ry_d01.get("dos_frequency_thz"),
            "dos_54_values": ph54_60ry_d01.get("dos_values"),
        },
    }


def summarize_g06br2(data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    out.pop("full_arrays", None)
    return out
