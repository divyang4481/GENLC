"""Quantum trajectory (Monte Carlo wave-function / MCWF) solver (G05D).

Evolves pure state vectors |psi> in C^d (NOT density matrices in C^{d x d})
under the effective non-Hermitian Hamiltonian H_eff = H - (i/2) sum_k L_k^dag L_k
with stochastic quantum jumps L_k |psi> / ||L_k |psi>||.

Memory scales as O(d + nnz(H) + sum nnz(L_k)), enabling open-system simulations
for much larger Krylov mode counts than explicit Liouvillian solvers.
Includes fixed seeds, observable means, standard error of the mean (SEM),
and 95% confidence intervals (1.96 * SEM).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp

from genlc.manybody import _von_neumann_entropy, concurrence_two_qubit


def _to_csr_complex(op: np.ndarray | sp.spmatrix) -> sp.csr_matrix:
    if sp.issparse(op):
        return op.tocsr().astype(np.complex128)
    return sp.csr_matrix(op, dtype=np.complex128)


def _rk4_step_vec(neg_i_heff: sp.csr_matrix, psi: np.ndarray, dt: float) -> np.ndarray:
    k1 = neg_i_heff.dot(psi)
    k2 = neg_i_heff.dot(psi + 0.5 * dt * k1)
    k3 = neg_i_heff.dot(psi + 0.5 * dt * k2)
    k4 = neg_i_heff.dot(psi + dt * k3)
    return psi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def run_mcwf_trajectories(
    h_op: np.ndarray | sp.spmatrix,
    c_ops: list[np.ndarray | sp.spmatrix],
    psi0: np.ndarray,
    dim_ph: int,
    t_max: float = 30.0,
    n_times: int = 61,
    n_traj: int = 200,
    seed: int = 42,
    n_substeps: int = 10,
    compute_reduced_density: bool = True,
) -> dict[str, Any]:
    """Run Monte Carlo wave-function trajectories and return ensemble statistics.

    Tracks:
    - p_e(t), p_n(t): electron and nuclear excitation populations
    - rho_en_avg(t): averaged 4x4 reduced spin density matrix (for exact ensemble
      concurrence & coherence — never averaging concurrence per pure trajectory!)
    - Mean & SEM & 95% CI on time-averaged p_e, p_n, and |rho_en[1, 2]|.
    """
    h_csr = _to_csr_complex(h_op)
    d = int(h_csr.shape[0])
    c_csr = [_to_csr_complex(c) for c in c_ops]
    ldag_l = sp.csr_matrix((d, d), dtype=np.complex128)
    for lk in c_csr:
        ldag_l = ldag_l + (lk.conj().T @ lk)
    h_eff = (h_csr - 0.5j * ldag_l).tocsr()
    neg_i_heff = (-1j * h_eff).tocsr()

    psi_init = np.asarray(psi0, dtype=np.complex128).ravel()
    psi_init = psi_init / float(np.linalg.norm(psi_init))

    t_eval = np.linspace(0.0, t_max, n_times)
    rng = np.random.default_rng(seed)

    pe_traj = np.empty((n_traj, n_times), dtype=float)
    pn_traj = np.empty((n_traj, n_times), dtype=float)
    rho_en_sum = np.zeros((n_times, 4, 4), dtype=np.complex128) if compute_reduced_density else None
    n_jumps_total = 0

    for tr in range(n_traj):
        psi = psi_init.copy()
        r_thresh = float(rng.random())

        def _record(ti: int, vec: np.ndarray) -> None:
            mat = vec.reshape(4, dim_ph)
            probs = np.sum(np.abs(mat) ** 2, axis=1)
            pe_traj[tr, ti] = float(probs[2] + probs[3])
            pn_traj[tr, ti] = float(probs[1] + probs[3])
            if rho_en_sum is not None:
                rho_en_sum[ti] += mat @ mat.conj().T

        _record(0, psi)
        for i in range(n_times - 1):
            dt = float(t_eval[i + 1] - t_eval[i]) / float(n_substeps)
            for _ in range(n_substeps):
                psi_new = _rk4_step_vec(neg_i_heff, psi, dt)
                norm_sq = float(np.real(np.vdot(psi_new, psi_new)))
                if norm_sq < r_thresh and c_csr:
                    # Stochastic quantum jump: pick channel k proportional to ||L_k psi||^2
                    weights = np.empty(len(c_csr), dtype=float)
                    jumped = []
                    for k, lk in enumerate(c_csr):
                        jv = lk.dot(psi)
                        jumped.append(jv)
                        weights[k] = float(np.real(np.vdot(jv, jv)))
                    w_sum = float(np.sum(weights))
                    if w_sum > 1e-30:
                        probs_k = weights / w_sum
                        k_pick = int(rng.choice(len(c_csr), p=probs_k))
                        j_vec = jumped[k_pick]
                        j_norm = float(np.linalg.norm(j_vec))
                        psi = j_vec / j_norm
                    else:
                        psi = psi_new / math.sqrt(max(norm_sq, 1e-30))
                    r_thresh = float(rng.random())
                    n_jumps_total += 1
                else:
                    psi = psi_new
            # Normalize snapshot vector for unbiased expectation value accumulation
            n_snap = float(np.linalg.norm(psi))
            _record(i + 1, psi / max(n_snap, 1e-30))

    pe_mean_t = np.mean(pe_traj, axis=0)
    pe_sem_t = np.std(pe_traj, axis=0, ddof=1) / math.sqrt(n_traj) if n_traj > 1 else np.zeros(n_times)
    pn_mean_t = np.mean(pn_traj, axis=0)
    pn_sem_t = np.std(pn_traj, axis=0, ddof=1) / math.sqrt(n_traj) if n_traj > 1 else np.zeros(n_times)

    # Time-averaged observables per trajectory (proper paired SEM across trajectories)
    pe_bar_per_traj = np.mean(pe_traj, axis=1)
    pe_bar = float(np.mean(pe_bar_per_traj))
    pe_bar_sem = float(np.std(pe_bar_per_traj, ddof=1) / math.sqrt(n_traj)) if n_traj > 1 else 0.0

    pn_bar_per_traj = np.mean(pn_traj, axis=1)
    pn_bar = float(np.mean(pn_bar_per_traj))
    pn_bar_sem = float(np.std(pn_bar_per_traj, ddof=1) / math.sqrt(n_traj)) if n_traj > 1 else 0.0

    conc_t = None
    coh_t = None
    max_trace_err = 0.0
    if rho_en_sum is not None:
        rho_en_avg = rho_en_sum / float(n_traj)
        conc_t = np.array([concurrence_two_qubit(r) for r in rho_en_avg], dtype=float)
        coh_t = np.array([float(abs(r[1, 2])) for r in rho_en_avg], dtype=float)
        max_trace_err = float(max(abs(np.trace(r) - 1.0) for r in rho_en_avg))

    return {
        "n_traj": int(n_traj),
        "seed": int(seed),
        "dim_full": d,
        "times": t_eval,
        "p_e_mean_t": pe_mean_t,
        "p_e_sem_t": pe_sem_t,
        "p_n_mean_t": pn_mean_t,
        "p_n_sem_t": pn_sem_t,
        "p_e_time_mean": pe_bar,
        "p_e_time_mean_sem": pe_bar_sem,
        "p_e_time_mean_ci95": [pe_bar - 1.96 * pe_bar_sem, pe_bar + 1.96 * pe_bar_sem],
        "p_n_time_mean": pn_bar,
        "p_n_time_mean_sem": pn_bar_sem,
        "concurrence_t": conc_t,
        "concurrence_mean": float(np.mean(conc_t)) if conc_t is not None else None,
        "concurrence_max": float(np.max(conc_t)) if conc_t is not None else None,
        "coh_10_01_mean": float(np.mean(coh_t)) if coh_t is not None else None,
        "avg_jumps_per_traj": float(n_jumps_total / n_traj),
        "max_trace_error": max_trace_err,
    }


def run_mcwf_batch_bootstrap_ci(
    h_op: np.ndarray | sp.spmatrix,
    c_ops: list[np.ndarray | sp.spmatrix],
    psi0: np.ndarray,
    dim_ph: int,
    t_max: float = 30.0,
    n_times: int = 61,
    n_traj: int = 400,
    seed: int = 42,
    n_substeps: int = 10,
    n_batches: int = 4,
) -> dict[str, Any]:
    """Run independent seeded MCWF batches to get empirical SEMs on nonlinear entanglement metrics."""
    per_batch = max(10, n_traj // n_batches)
    pe_vals, c_mean_vals, c_max_vals, coh_vals = [], [], [], []
    for b in range(n_batches):
        res = run_mcwf_trajectories(
            h_op, c_ops, psi0, dim_ph, t_max=t_max, n_times=n_times,
            n_traj=per_batch, seed=seed + 1000 * b, n_substeps=n_substeps,
            compute_reduced_density=True,
        )
        pe_vals.append(res["p_e_time_mean"])
        c_mean_vals.append(res["concurrence_mean"])
        c_max_vals.append(res["concurrence_max"])
        coh_vals.append(res["coh_10_01_mean"])

    def _stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=float)
        mean = float(np.mean(arr))
        sem = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return {"mean": mean, "sem": sem, "ci95_low": mean - 1.96 * sem, "ci95_high": mean + 1.96 * sem}

    return {
        "n_batches": int(n_batches),
        "traj_per_batch": int(per_batch),
        "total_traj": int(n_batches * per_batch),
        "p_e_time_mean": _stats(pe_vals),
        "concurrence_mean": _stats(c_mean_vals),
        "concurrence_max": _stats(c_max_vals),
        "coh_10_01_mean": _stats(coh_vals),
    }
