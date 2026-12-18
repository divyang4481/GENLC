"""Memory-efficient sparse, parity-sector, matrix-free, and block-Krylov solvers (G05C).

Extends the dense G04/G05B reference implementation without modifying it:
- Pre-allocation Hilbert-space dimension and RAM guards (`ResourceLimitError`).
- Block-Krylov basis construction with double-Gram-Schmidt reorthogonalization
  and explicit orthogonality / projection residual diagnostics.
- Sparse CSR/CSC many-body Hamiltonian assembly.
- Exact symmetry reductions ONLY where mathematically valid:
    * RWA (`rwa=True`): conserves total excitation number `N_exc = n_e + n_n + sum(n_ph)`.
    * Rabi (`rwa=False`): does NOT conserve `N_exc`, only total excitation parity
      `P = (-1)^(n_e + n_n + sum(n_ph))` (exact Z_2 symmetry, halves Hilbert space).
- Matrix-free `scipy.sparse.linalg.LinearOperator` action for H @ v.
- Sparse unitary propagation via `scipy.sparse.linalg.expm_multiply`.
"""
from __future__ import annotations

from math import comb
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from genlc.manybody import (
    _fock_basis,
    _von_neumann_entropy,
    concurrence_two_qubit,
)


class ResourceLimitError(RuntimeError):
    """Raised when an estimated allocation exceeds the configured memory/dimension budget."""


def fock_dim(n_modes: int, n_ph_max: int) -> int:
    """Exact total-phonon-truncated Fock space dimension C(n_modes + n_ph_max, n_modes)."""
    if n_modes < 1 or n_ph_max < 0:
        raise ValueError(f"Invalid Fock spec: n_modes={n_modes}, n_ph_max={n_ph_max}")
    return comb(n_modes + n_ph_max, n_modes)


def estimate_sparse_memory_mb(
    n_modes: int,
    n_ph_max: int,
    use_parity_sector: bool = False,
    is_open_liouvillian: bool = False,
    n_times: int = 121,
) -> dict[str, float | int]:
    """Estimate Hilbert-space dimensions and memory footprint before allocating matrices."""
    dim_ph = fock_dim(n_modes, n_ph_max)
    dim_full = 4 * dim_ph
    dim_eff = (dim_full + 1) // 2 if (use_parity_sector and not is_open_liouvillian) else dim_full

    # Average nonzeros per row for Rabi/RWA spin-boson with M modes:
    # diagonal (1) + g_en (1) + M hopping terms in omega_rc (~M^2*0.5? actually b_m^dag b_mp connects each state to <= M*(M-1) states)
    avg_nnz_per_row = min(dim_eff, 2 + 4 * n_modes + n_modes * n_modes)
    nnz_h = dim_eff * avg_nnz_per_row
    # CSR complex128 (data 16B + indices 4B) -> 20B/nnz, plus rowptr
    h_sparse_mb = (nnz_h * 20.0 + (dim_eff + 1) * 8.0) / (1024.0 * 1024.0)
    h_dense_mb = (dim_full * dim_full * 8.0) / (1024.0 * 1024.0)
    # Time-series vectors (complex128) + expm_multiply workspace (~8 vectors)
    state_mb = ((n_times + 8) * dim_eff * 16.0) / (1024.0 * 1024.0)

    if is_open_liouvillian:
        liouv_dim = dim_full * dim_full
        # Rough upper bound for sparse Liouvillian nnz (~ 2 * nnz_h * dim_full)
        nnz_l = min(liouv_dim * liouv_dim, int(dim_full * avg_nnz_per_row * (2 + 2 * n_modes)))
        l_sparse_mb = (nnz_l * 24.0 + (liouv_dim + 1) * 8.0) / (1024.0 * 1024.0)
        l_state_mb = ((n_times + 8) * liouv_dim * 16.0) / (1024.0 * 1024.0)
        est_mb = l_sparse_mb + l_state_mb + h_sparse_mb
        return {
            "dim_ph": int(dim_ph),
            "dim_full": int(dim_full),
            "dim_eff": int(dim_eff),
            "liouvillian_dim": int(liouv_dim),
            "estimated_nnz": int(nnz_l),
            "h_dense_mb": float(h_dense_mb),
            "estimated_total_mb": float(est_mb),
        }

    return {
        "dim_ph": int(dim_ph),
        "dim_full": int(dim_full),
        "dim_eff": int(dim_eff),
        "liouvillian_dim": 0,
        "estimated_nnz": int(nnz_h),
        "h_dense_mb": float(h_dense_mb),
        "estimated_total_mb": float(h_sparse_mb + state_mb),
    }


def build_block_krylov_basis(
    omega_modes: np.ndarray,
    g_ep: np.ndarray,
    g_np: np.ndarray,
    n_modes: int,
    reorth_passes: int = 2,
    tol_linear_dep: float = 1e-11,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build an orthonormal block-Krylov basis spanning {g_ep, g_np} and leading Omega^k images.

    Uses alternating / breadth-first block expansion over the seed block [g_ep, g_np]
    with iterated classical Gram-Schmidt reorthogonalization. Returns `(Q, diagnostics)`
    where `Q` has shape `(N, n_modes)`.
    """
    omega = np.asarray(omega_modes, dtype=float)
    ge = np.asarray(g_ep, dtype=float)
    gn = np.asarray(g_np, dtype=float)
    n = len(omega)
    if not (1 <= n_modes <= n):
        raise ValueError(f"n_modes={n_modes} must be in [1, {n}]")

    basis: list[np.ndarray] = []
    block_origin: list[str] = []
    closed_early = False
    padded_count = 0

    def _add(vec: np.ndarray, label: str) -> bool:
        w = vec.astype(float).copy()
        for _ in range(reorth_passes):
            for q in basis:
                w -= float(np.dot(q, w)) * q
        norm = float(np.linalg.norm(w))
        if norm > tol_linear_dep:
            basis.append(w / norm)
            block_origin.append(label)
            return True
        return False

    # Seed block: electron and nuclear coupling vectors
    _add(ge, "seed_e")
    if len(basis) < n_modes:
        _add(gn, "seed_n")

    # Breadth-first Krylov expansion from the seed block (matches existing _orthonormal_krylov_basis ordering)
    idx = 0
    while len(basis) < n_modes and idx < len(basis):
        _add(omega * basis[idx], f"krylov_{idx}")
        idx += 1

    if len(basis) < n_modes:
        closed_early = True
        for k in range(n):
            if len(basis) >= n_modes:
                break
            e_k = np.zeros(n, dtype=float)
            e_k[k] = 1.0
            if _add(e_k, f"pad_{k}"):
                padded_count += 1

    q_mat = np.column_stack(basis[:n_modes])
    ortho_err = float(np.linalg.norm(q_mat.T @ q_mat - np.eye(n_modes), ord="fro"))

    ge_norm = float(np.linalg.norm(ge))
    gn_norm = float(np.linalg.norm(gn))
    ge_proj = q_mat @ (q_mat.T @ ge)
    gn_proj = q_mat @ (q_mat.T @ gn)
    ge_res = float(np.linalg.norm(ge - ge_proj) / ge_norm) if ge_norm > 0 else 0.0
    gn_res = float(np.linalg.norm(gn - gn_proj) / gn_norm) if gn_norm > 0 else 0.0

    # Check how well the chain captures Omega^k g_e and Omega^k g_n (moments up to order 4)
    moment_rel_errs: dict[str, float] = {}
    omega_rc = 0.5 * (q_mat.T @ (omega[:, None] * q_mat) + (q_mat.T @ (omega[:, None] * q_mat)).T)
    ge_rc = q_mat.T @ ge
    gn_rc = q_mat.T @ gn
    if ge_norm > 0:
        ve = ge / ge_norm
        ve_rc = ge_rc / ge_norm
        for p in (1, 2, 3, 4):
            exact = float(np.dot(ve, (omega ** p) * ve))
            approx = float(np.dot(ve_rc, np.linalg.matrix_power(omega_rc, p) @ ve_rc))
            moment_rel_errs[f"e_moment_{p}_rel_err"] = abs(approx - exact) / max(abs(exact), 1e-12)
    if gn_norm > 0:
        vn = gn / gn_norm
        vn_rc = gn_rc / gn_norm
        for p in (1, 2, 3, 4):
            exact = float(np.dot(vn, (omega ** p) * vn))
            approx = float(np.dot(vn_rc, np.linalg.matrix_power(omega_rc, p) @ vn_rc))
            moment_rel_errs[f"n_moment_{p}_rel_err"] = abs(approx - exact) / max(abs(exact), 1e-12)

    diag = {
        "n_full": int(n),
        "n_modes": int(n_modes),
        "orthogonality_fro_error": ortho_err,
        "g_ep_proj_rel_residual": ge_res,
        "g_np_proj_rel_residual": gn_res,
        "closed_early": bool(closed_early),
        "padded_count": int(padded_count),
        "block_origins": block_origin[:n_modes],
        **moment_rel_errs,
    }
    return q_mat, diag


def sparse_phonon_operators(
    n_modes: int,
    n_ph_max: int,
) -> tuple[list[sp.csr_matrix], np.ndarray, list[tuple[int, ...]]]:
    """Build sparse CSR annihilation matrices b_m and total phonon number vector."""
    states, idx_map = _fock_basis(n_modes, n_ph_max)
    dim_ph = len(states)
    rows: list[list[int]] = [[] for _ in range(n_modes)]
    cols: list[list[int]] = [[] for _ in range(n_modes)]
    vals: list[list[float]] = [[] for _ in range(n_modes)]
    n_tot = np.zeros(dim_ph, dtype=float)

    for j, occ in enumerate(states):
        n_tot[j] = float(sum(occ))
        for m in range(n_modes):
            if occ[m] > 0:
                lowered = list(occ)
                lowered[m] -= 1
                i = idx_map[tuple(lowered)]
                rows[m].append(i)
                cols[m].append(j)
                vals[m].append(float(np.sqrt(float(occ[m]))))

    b_ops = [
        sp.csr_matrix((vals[m], (rows[m], cols[m])), shape=(dim_ph, dim_ph), dtype=float)
        for m in range(n_modes)
    ]
    return b_ops, n_tot, states


def build_sparse_manybody_hamiltonian(
    omega_e: float,
    omega_n: float,
    g_en: float,
    omega_rc: np.ndarray,
    g_ep_rc: np.ndarray,
    g_np_rc: np.ndarray,
    n_ph_max: int,
    rwa: bool = False,
) -> tuple[sp.csr_matrix, dict[str, Any]]:
    """Assemble the real symmetric sparse CSR many-body Hamiltonian."""
    n_modes = len(omega_rc)
    b_ops, n_tot_diag, fock_states = sparse_phonon_operators(n_modes, n_ph_max)
    dim_ph = len(fock_states)

    eye_ph = sp.eye(dim_ph, format="csr", dtype=float)
    eye_2 = sp.eye(2, format="csr", dtype=float)
    eye_spin = sp.eye(4, format="csr", dtype=float)

    n_op = sp.csr_matrix([[0.0, 0.0], [0.0, 1.0]], dtype=float)
    sp_op = sp.csr_matrix([[0.0, 0.0], [1.0, 0.0]], dtype=float)  # |1><0|
    sm_op = sp_op.T.tocsr()                                        # |0><1|
    sx_op = (sp_op + sm_op).tocsr()

    n_e = sp.kron(n_op, eye_2, format="csr")
    n_n = sp.kron(eye_2, n_op, format="csr")
    sp_e = sp.kron(sp_op, eye_2, format="csr")
    sm_e = sp.kron(sm_op, eye_2, format="csr")
    sx_e = sp.kron(sx_op, eye_2, format="csr")
    sp_n = sp.kron(eye_2, sp_op, format="csr")
    sm_n = sp.kron(eye_2, sm_op, format="csr")
    sx_n = sp.kron(eye_2, sx_op, format="csr")
    ex_en = sp.kron(sp_op, sm_op, format="csr") + sp.kron(sm_op, sp_op, format="csr")

    h_spin = omega_e * n_e + omega_n * n_n + g_en * ex_en
    h = sp.kron(h_spin, eye_ph, format="csr")

    # Phonon Hamiltonian: sum_{m,mp} omega_rc[m,mp] b_m^dag b_mp assembled in a single COO pass
    # (avoids O(M^2) sparse matmuls and repeated CSR reallocations).
    nz_pairs = [
        (m, mp, float(omega_rc[m, mp]))
        for m in range(n_modes)
        for mp in range(n_modes)
        if abs(omega_rc[m, mp]) > 1e-15
    ]
    ph_diag = np.zeros(dim_ph, dtype=float)
    diag_pairs = [(m, val) for m, mp, val in nz_pairs if m == mp]
    off_pairs = [(m, mp, val) for m, mp, val in nz_pairs if m != mp]
    # Fast index lookup dictionary for Fock states
    state_idx = {occ: j for j, occ in enumerate(fock_states)}
    hph_rows: list[int] = []
    hph_cols: list[int] = []
    hph_vals: list[float] = []
    for j, occ in enumerate(fock_states):
        d_val = 0.0
        for m, val in diag_pairs:
            if occ[m] > 0:
                d_val += val * occ[m]
        if d_val != 0.0:
            ph_diag[j] = d_val
        for m, mp, val in off_pairs:
            if occ[mp] > 0:
                nxt = list(occ)
                nxt[mp] -= 1
                nxt[m] += 1
                i = state_idx[tuple(nxt)]
                hph_rows.append(i)
                hph_cols.append(j)
                hph_vals.append(val * float(np.sqrt(float(occ[mp] * (occ[m] + 1)))))
    diag_nz = np.flatnonzero(ph_diag)
    if len(diag_nz):
        hph_rows.extend(diag_nz.tolist())
        hph_cols.extend(diag_nz.tolist())
        hph_vals.extend(ph_diag[diag_nz].tolist())
    h_ph = sp.csr_matrix((hph_vals, (hph_rows, hph_cols)), shape=(dim_ph, dim_ph), dtype=float)
    h = h + sp.kron(eye_spin, h_ph, format="csr")

    bt_ops = [bm.T.tocsr() for bm in b_ops]
    for m in range(n_modes):
        ge_m = float(g_ep_rc[m])
        gn_m = float(g_np_rc[m])
        bm = b_ops[m]
        bmp = bt_ops[m]
        if rwa:
            if abs(ge_m) > 1e-15:
                h = h + ge_m * (sp.kron(sp_e, bm, format="csr") + sp.kron(sm_e, bmp, format="csr"))
            if abs(gn_m) > 1e-15:
                h = h + gn_m * (sp.kron(sp_n, bm, format="csr") + sp.kron(sm_n, bmp, format="csr"))
        else:
            x_m = (bm + bmp).tocsr()
            if abs(ge_m) > 1e-15:
                h = h + ge_m * sp.kron(sx_e, x_m, format="csr")
            if abs(gn_m) > 1e-15:
                h = h + gn_m * sp.kron(sx_n, x_m, format="csr")

    h = h.tocsr()
    h.eliminate_zeros()
    meta = {
        "dim_ph": int(dim_ph),
        "dim_total": int(4 * dim_ph),
        "nnz": int(h.nnz),
        "n_tot_diag": n_tot_diag,
        "fock_states": fock_states,
        "n_modes": int(n_modes),
        "n_ph_max": int(n_ph_max),
        "rwa": bool(rwa),
    }
    return h, meta


def excitation_numbers(dim_ph: int, n_tot_diag: np.ndarray) -> np.ndarray:
    """Return total excitation number n_e + n_n + N_ph for every basis state."""
    # Spin basis order: 0=|00> (0), 1=|01> (1), 2=|10> (1), 3=|11> (2)
    spin_exc = np.array([0, 1, 1, 2], dtype=int)
    n_ph_int = np.rint(n_tot_diag).astype(int)
    return (spin_exc[:, None] + n_ph_int[None, :]).ravel()


def parity_sector_indices(dim_ph: int, n_tot_diag: np.ndarray, parity: int = 0) -> np.ndarray:
    """Return basis indices with total excitation parity (n_e + n_n + N_ph) % 2 == parity."""
    if parity not in (0, 1):
        raise ValueError("parity must be 0 (even) or 1 (odd)")
    n_exc = excitation_numbers(dim_ph, n_tot_diag)
    return np.flatnonzero((n_exc % 2) == parity)


def excitation_sector_indices(dim_ph: int, n_tot_diag: np.ndarray, n_exc_target: int) -> np.ndarray:
    """Return basis indices with exact total excitation number n_exc == n_exc_target (valid for RWA only)."""
    n_exc = excitation_numbers(dim_ph, n_tot_diag)
    return np.flatnonzero(n_exc == n_exc_target)


def verify_symmetry_commutators(
    h_csr: sp.csr_matrix,
    dim_ph: int,
    n_tot_diag: np.ndarray,
) -> dict[str, float]:
    """Compute exact operator commutator norms ||[H, P]||_F and ||[H, N_exc]||_F."""
    n_exc = excitation_numbers(dim_ph, n_tot_diag).astype(float)
    parity = np.where((np.rint(n_exc).astype(int) % 2) == 0, 1.0, -1.0)
    # For diagonal D: [H, D]_{ij} = H_{ij} * (D_j - D_i)
    coo = h_csr.tocoo()
    comm_p = coo.data * (parity[coo.col] - parity[coo.row])
    comm_n = coo.data * (n_exc[coo.col] - n_exc[coo.row])
    return {
        "commutator_parity_fro": float(np.linalg.norm(comm_p)),
        "commutator_excitation_number_fro": float(np.linalg.norm(comm_n)),
        "parity_conserved": bool(np.linalg.norm(comm_p) < 1e-12),
        "excitation_number_conserved": bool(np.linalg.norm(comm_n) < 1e-12),
    }


class ManyBodyLinearOperator(spla.LinearOperator):
    """Matrix-free LinearOperator for H @ v without assembling the full (4*dim_ph)^2 matrix."""

    def __init__(
        self,
        omega_e: float,
        omega_n: float,
        g_en: float,
        omega_rc: np.ndarray,
        g_ep_rc: np.ndarray,
        g_np_rc: np.ndarray,
        n_ph_max: int,
        rwa: bool = False,
    ) -> None:
        self.omega_e = float(omega_e)
        self.omega_n = float(omega_n)
        self.g_en = float(g_en)
        self.omega_rc = np.asarray(omega_rc, dtype=float)
        self.g_ep_rc = np.asarray(g_ep_rc, dtype=float)
        self.g_np_rc = np.asarray(g_np_rc, dtype=float)
        self.n_modes = len(self.omega_rc)
        self.b_ops, self.n_tot_diag, self.fock_states = sparse_phonon_operators(self.n_modes, n_ph_max)
        self.bt_ops = [bm.T.tocsr() for bm in self.b_ops]
        self.x_ops = [(bm + bmp).tocsr() for bm, bmp in zip(self.b_ops, self.bt_ops)]
        self.dim_ph = len(self.fock_states)
        self.rwa = bool(rwa)

        # Precompute phonon Hamiltonian acting on dim_ph
        h_ph = sp.csr_matrix((self.dim_ph, self.dim_ph), dtype=float)
        for m in range(self.n_modes):
            for mp in range(self.n_modes):
                val = float(self.omega_rc[m, mp])
                if abs(val) > 1e-15:
                    h_ph = h_ph + val * (self.bt_ops[m] @ self.b_ops[mp])
        self.h_ph = h_ph.tocsr()

        # Precompute effective coupling operators for electron & nuclear spin flips
        if self.rwa:
            self.ge_b = sum(
                (float(self.g_ep_rc[m]) * self.b_ops[m] for m in range(self.n_modes) if abs(self.g_ep_rc[m]) > 1e-15),
                sp.csr_matrix((self.dim_ph, self.dim_ph), dtype=float),
            )
            self.ge_bd = self.ge_b.T.tocsr()
            self.gn_b = sum(
                (float(self.g_np_rc[m]) * self.b_ops[m] for m in range(self.n_modes) if abs(self.g_np_rc[m]) > 1e-15),
                sp.csr_matrix((self.dim_ph, self.dim_ph), dtype=float),
            )
            self.gn_bd = self.gn_b.T.tocsr()
        else:
            self.ge_x = sum(
                (float(self.g_ep_rc[m]) * self.x_ops[m] for m in range(self.n_modes) if abs(self.g_ep_rc[m]) > 1e-15),
                sp.csr_matrix((self.dim_ph, self.dim_ph), dtype=float),
            )
            self.gn_x = sum(
                (float(self.g_np_rc[m]) * self.x_ops[m] for m in range(self.n_modes) if abs(self.g_np_rc[m]) > 1e-15),
                sp.csr_matrix((self.dim_ph, self.dim_ph), dtype=float),
            )

        dim_total = 4 * self.dim_ph
        super().__init__(dtype=np.complex128, shape=(dim_total, dim_total))

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        v = np.asarray(x).reshape(4, self.dim_ph)
        out = np.empty_like(v, dtype=np.complex128)
        # Spin basis: 0=|00>, 1=|01>, 2=|10>, 3=|11>
        spin_e = (0.0, self.omega_n, self.omega_e, self.omega_e + self.omega_n)
        for s in range(4):
            out[s] = spin_e[s] * v[s] + self.h_ph.dot(v[s])
        if abs(self.g_en) > 1e-15:
            out[1] += self.g_en * v[2]
            out[2] += self.g_en * v[1]
        if self.rwa:
            # sp_e * b: |10> <- |00>, |11> <- |01>
            out[2] += self.ge_b.dot(v[0])
            out[3] += self.ge_b.dot(v[1])
            out[0] += self.ge_bd.dot(v[2])
            out[1] += self.ge_bd.dot(v[3])
            # sp_n * b: |01> <- |00>, |11> <- |10>
            out[1] += self.gn_b.dot(v[0])
            out[3] += self.gn_b.dot(v[2])
            out[0] += self.gn_bd.dot(v[1])
            out[2] += self.gn_bd.dot(v[3])
        else:
            # sx_e swaps (0 <-> 2) and (1 <-> 3)
            out[0] += self.ge_x.dot(v[2])
            out[2] += self.ge_x.dot(v[0])
            out[1] += self.ge_x.dot(v[3])
            out[3] += self.ge_x.dot(v[1])
            # sx_n swaps (0 <-> 1) and (2 <-> 3)
            out[0] += self.gn_x.dot(v[1])
            out[1] += self.gn_x.dot(v[0])
            out[2] += self.gn_x.dot(v[3])
            out[3] += self.gn_x.dot(v[2])
        return out.ravel()


def _metrics_from_full_state(
    psi: np.ndarray,
    dim_ph: int,
    n_tot_diag: np.ndarray,
    n_ph_max: int,
) -> dict[str, float]:
    psi_mat = psi.reshape(4, dim_ph)
    rho_en = psi_mat @ psi_mat.conj().T
    prob_mat = np.abs(psi_mat) ** 2
    spin_probs = np.sum(prob_mat, axis=1)
    ph_probs = np.sum(prob_mat, axis=0)
    bnd_mask = (np.rint(n_tot_diag).astype(int) == int(n_ph_max)).astype(float)
    near_bnd_mask = (np.rint(n_tot_diag).astype(int) >= max(0, int(n_ph_max) - 1)).astype(float)
    return {
        "concurrence": concurrence_two_qubit(rho_en),
        "s_en_bits": _von_neumann_entropy(rho_en),
        "p_e": float(spin_probs[2] + spin_probs[3]),
        "p_n": float(spin_probs[1] + spin_probs[3]),
        "n_ph": float(np.dot(ph_probs, n_tot_diag)),
        "bnd_occ": float(np.dot(ph_probs, bnd_mask)),
        "near_bnd_occ": float(np.dot(ph_probs, near_bnd_mask)),
        "trace_error": float(abs(np.trace(rho_en) - 1.0)),
    }


def solve_ground_state_sparse(
    h_csr: sp.csr_matrix,
    dim_ph: int,
    n_tot_diag: np.ndarray,
    n_ph_max: int,
    use_parity_sector: bool = False,
) -> dict[str, Any]:
    """Compute ground-state energy and entanglement metrics using sparse eigsh or exact dense fallback."""
    dim_full = h_csr.shape[0]
    if use_parity_sector:
        # Check lowest energy in both even and odd parity sectors for guaranteed global GS
        best_val = float("inf")
        best_psi = None
        best_parity = 0
        for p in (0, 1):
            idx = parity_sector_indices(dim_ph, n_tot_diag, parity=p)
            h_sec = h_csr[idx][:, idx]
            if h_sec.shape[0] <= 128:
                vals, vecs = np.linalg.eigh(h_sec.toarray())
                e0, v0 = float(vals[0]), vecs[:, 0]
            else:
                vals, vecs = spla.eigsh(h_sec, k=1, which="SA", tol=1e-11, maxiter=5000)
                e0, v0 = float(vals[0]), vecs[:, 0]
            if e0 < best_val:
                best_val = e0
                full_v = np.zeros(dim_full, dtype=complex)
                full_v[idx] = v0
                best_psi = full_v
                best_parity = p
        psi_gs = best_psi
        e_gs = best_val
    else:
        best_parity = -1
        if dim_full <= 128:
            vals, vecs = np.linalg.eigh(h_csr.toarray())
            e_gs, psi_gs = float(vals[0]), vecs[:, 0].astype(complex)
        else:
            vals, vecs = spla.eigsh(h_csr, k=1, which="SA", tol=1e-11, maxiter=5000)
            e_gs, psi_gs = float(vals[0]), vecs[:, 0].astype(complex)

    psi_gs = psi_gs / np.linalg.norm(psi_gs)
    resid = float(np.linalg.norm(h_csr.dot(psi_gs) - e_gs * psi_gs))
    m_gs = _metrics_from_full_state(psi_gs, dim_ph, n_tot_diag, n_ph_max)
    return {
        "e_gs": float(e_gs),
        "gs_parity": int(best_parity),
        "gs_residual": resid,
        "c_gs": m_gs["concurrence"],
        "s_en_gs": m_gs["s_en_bits"],
        "n_ph_gs": m_gs["n_ph"],
        "gs_bnd_occ": m_gs["bnd_occ"],
        "trace_error_gs": m_gs["trace_error"],
    }


def evolve_quench_sparse(
    h_csr: sp.csr_matrix,
    dim_ph: int,
    n_tot_diag: np.ndarray,
    n_ph_max: int,
    t_max: float = 30.0,
    n_times: int = 121,
    initial_spin_index: int = 3,
    use_parity_sector: bool = True,
    rwa: bool = False,
) -> dict[str, Any]:
    """Propagate |spin, vac_ph> under -i H using sparse expm_multiply with optional exact sector reduction."""
    dim_full = h_csr.shape[0]
    init_full_idx = int(initial_spin_index * dim_ph)
    psi0_full = np.zeros(dim_full, dtype=np.complex128)
    psi0_full[init_full_idx] = 1.0

    if rwa:
        n_exc_target = int(excitation_numbers(dim_ph, n_tot_diag)[init_full_idx])
        idx = excitation_sector_indices(dim_ph, n_tot_diag, n_exc_target)
        sector_name = f"rwa_Nexc_{n_exc_target}"
    elif use_parity_sector:
        parity = int(excitation_numbers(dim_ph, n_tot_diag)[init_full_idx] % 2)
        idx = parity_sector_indices(dim_ph, n_tot_diag, parity=parity)
        sector_name = f"rabi_parity_{parity}"
    else:
        idx = np.arange(dim_full, dtype=int)
        sector_name = "full"

    h_sec = h_csr[idx][:, idx]
    pos_map = np.searchsorted(idx, init_full_idx)
    psi0_sec = np.zeros(len(idx), dtype=np.complex128)
    psi0_sec[pos_map] = 1.0

    gen = (-1j) * h_sec.astype(np.complex128)
    times = np.linspace(0.0, t_max, n_times)
    states_sec = spla.expm_multiply(gen, psi0_sec, start=0.0, stop=t_max, num=n_times, endpoint=True)

    c_arr = np.empty(n_times, dtype=float)
    s_arr = np.empty(n_times, dtype=float)
    pe_arr = np.empty(n_times, dtype=float)
    pn_arr = np.empty(n_times, dtype=float)
    nph_arr = np.empty(n_times, dtype=float)
    bnd_arr = np.empty(n_times, dtype=float)
    near_bnd_arr = np.empty(n_times, dtype=float)
    max_trace_err = 0.0

    psi_buf = np.zeros(dim_full, dtype=np.complex128)
    for ti in range(n_times):
        psi_buf[idx] = states_sec[ti]
        mt = _metrics_from_full_state(psi_buf, dim_ph, n_tot_diag, n_ph_max)
        c_arr[ti] = mt["concurrence"]
        s_arr[ti] = mt["s_en_bits"]
        pe_arr[ti] = mt["p_e"]
        pn_arr[ti] = mt["p_n"]
        nph_arr[ti] = mt["n_ph"]
        bnd_arr[ti] = mt["bnd_occ"]
        near_bnd_arr[ti] = mt["near_bnd_occ"]
        max_trace_err = max(max_trace_err, mt["trace_error"])

    return {
        "sector": sector_name,
        "dim_full": int(dim_full),
        "dim_eff": int(len(idx)),
        "times": times,
        "concurrence": c_arr,
        "s_en_bits": s_arr,
        "p_e": pe_arr,
        "p_n": pn_arr,
        "n_ph": nph_arr,
        "bnd_occ": bnd_arr,
        "near_bnd_occ": near_bnd_arr,
        "max_trace_error": float(max_trace_err),
    }


def check_sparse_hermiticity(h_csr: sp.csr_matrix) -> float:
    """Return Frobenius norm ||H - H^dag||_F for a sparse matrix."""
    diff = h_csr - h_csr.conj().T
    return float(spla.norm(diff, ord="fro"))
