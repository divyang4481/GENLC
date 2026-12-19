"""Memory-efficient matrix-free Lindblad solver with optional CUDA acceleration (G05D).

Evaluates the GKSL master equation RHS directly on rho in C^{d x d} without
ever constructing the d^2 x d^2 Liouvillian matrix:
    L(rho) = -i H_eff rho + i rho H_eff^dag + sum_k L_k rho L_k^dag
where H_eff = H - (i/2) sum_k L_k^dag L_k is a sparse d x d CSR operator.

Memory scales as O(nnz(H) + sum nnz(L_k) + d^2) rather than O(d^2 * nnz) or O(d^4).
Includes explicit collapse-operator symmetry checks before allowing any sector reduction.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp


def check_liouvillian_parity_validity(
    h_csr: sp.csr_matrix,
    c_ops_csr: list[sp.csr_matrix],
    parity_vec: np.ndarray,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Check whether H and every collapse operator L_k preserve parity (or map strictly between sectors).

    Note: A collapse operator like phonon annihilation b_m flips parity (P L_k = -L_k P),
    meaning L_k rho L_k^dag preserves the block-diagonal parity structure rho = rho_++ + rho_--,
    whereas a general non-definite-parity jump operator mixes sectors and invalidates reduction.
    """
    def _comm_anticomm(op: sp.csr_matrix) -> tuple[float, float]:
        coo = op.tocoo()
        if coo.nnz == 0:
            return 0.0, 0.0
        # [op, P]_{ij} = op_{ij} (P_j - P_i); {op, P}_{ij} = op_{ij} (P_j + P_i)
        comm = coo.data * (parity_vec[coo.col] - parity_vec[coo.row])
        acomm = coo.data * (parity_vec[coo.col] + parity_vec[coo.row])
        return float(np.linalg.norm(comm)), float(np.linalg.norm(acomm))

    h_comm, _ = _comm_anticomm(h_csr)
    h_valid = h_comm < tol
    op_report = []
    all_definite_parity = True
    all_commute = True
    for k, lk in enumerate(c_ops_csr):
        cm, ac = _comm_anticomm(lk)
        commutes = cm < tol
        anticommutes = ac < tol
        if not (commutes or anticommutes):
            all_definite_parity = False
        if not commutes:
            all_commute = False
        op_report.append({
            "index": k,
            "comm_fro": cm,
            "anticomm_fro": ac,
            "parity_preserving": bool(commutes),
            "parity_flipping": bool(anticommutes),
        })
    # Block-diagonal strong/weak symmetry: if H commutes and each L_k either commutes or
    # anticommutes with P, the diagonal parity subspace (rho_++ oplus rho_--) is closed.
    return {
        "h_comm_fro": h_comm,
        "h_parity_conserved": bool(h_valid),
        "all_c_ops_commute": bool(all_commute),
        "all_c_ops_definite_parity": bool(all_definite_parity),
        "block_diagonal_rho_closed": bool(h_valid and all_definite_parity),
        "c_ops_checked": len(c_ops_csr),
        "per_op_sample": op_report[:8],
    }


def _to_csr_complex(op: np.ndarray | sp.spmatrix) -> sp.csr_matrix:
    if sp.issparse(op):
        return op.tocsr().astype(np.complex128)
    return sp.csr_matrix(op, dtype=np.complex128)


class MatrixFreeLindbladOperator(spla.LinearOperator):
    """Matrix-free LinearOperator applying the GKSL superoperator L(vec(rho))."""

    def __init__(
        self,
        h_op: np.ndarray | sp.spmatrix,
        c_ops: list[np.ndarray | sp.spmatrix],
    ) -> None:
        self.h_csr = _to_csr_complex(h_op)
        self.d = int(self.h_csr.shape[0])
        self.c_ops_csr = [_to_csr_complex(c) for c in c_ops]
        self.c_dags_csr = [c.conj().T.tocsr() for c in self.c_ops_csr]

        # Precompute effective non-Hermitian Hamiltonian H_eff = H - (i/2) sum L_k^dag L_k
        ldag_l = sp.csr_matrix((self.d, self.d), dtype=np.complex128)
        for cd, c in zip(self.c_dags_csr, self.c_ops_csr):
            ldag_l = ldag_l + (cd @ c)
        self.h_eff = (self.h_csr - 0.5j * ldag_l).tocsr()
        self.h_eff_dag = self.h_eff.conj().T.tocsr()
        self.neg_i_h_eff = (-1j * self.h_eff).tocsr()
        self.pos_i_h_eff_dag = (1j * self.h_eff_dag).tocsr()
        # Transpose forms for fast right-multiply: rho @ B = (B.T @ rho.T).T
        self.pos_i_h_eff_dag_t = self.pos_i_h_eff_dag.T.tocsr()
        self.c_dags_t = [cd.T.tocsr() for cd in self.c_dags_csr]

        super().__init__(dtype=np.complex128, shape=(self.d * self.d, self.d * self.d))

    def apply_rho(self, rho: np.ndarray) -> np.ndarray:
        """Compute L(rho) directly on a (d, d) array using sparse-dense matmuls."""
        out = self.neg_i_h_eff @ rho
        # rho @ (i H_eff^dag) = ((i H_eff^dag).T @ rho.T).T
        out += (self.pos_i_h_eff_dag_t @ rho.T).T
        for lk, lkt in zip(self.c_ops_csr, self.c_dags_t):
            tmp = lk @ rho
            out += (lkt @ tmp.T).T
        return out

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        rho = np.asarray(x, dtype=np.complex128).reshape(self.d, self.d)
        return self.apply_rho(rho).ravel()

    def memory_bytes(self) -> int:
        def _csr_bytes(m: sp.csr_matrix) -> int:
            return int(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes)
        total = _csr_bytes(self.h_csr) + _csr_bytes(self.h_eff) + _csr_bytes(self.h_eff_dag)
        for c, cd in zip(self.c_ops_csr, self.c_dags_csr):
            total += _csr_bytes(c) + _csr_bytes(cd)
        return total


def build_sparse_liouvillian(
    h_op: np.ndarray | sp.spmatrix,
    c_ops: list[np.ndarray | sp.spmatrix],
) -> sp.csr_matrix:
    """Assemble explicit sparse CSR Liouvillian (row-major vec convention: vec(A rho B) = (A kron B.T) vec(rho))."""
    h = _to_csr_complex(h_op)
    d = int(h.shape[0])
    eye = sp.eye(d, format="csr", dtype=np.complex128)
    l_mat = -1j * (sp.kron(h, eye, format="csr") - sp.kron(eye, h.T, format="csr"))
    for c_in in c_ops:
        c = _to_csr_complex(c_in)
        cd_c = (c.conj().T @ c).tocsr()
        l_mat = l_mat + sp.kron(c, c.conj(), format="csr") - 0.5 * (
            sp.kron(cd_c, eye, format="csr") + sp.kron(eye, cd_c.T, format="csr")
        )
    return l_mat.tocsr()


def evolve_lindblad_matrix_free_rk45(
    linop: MatrixFreeLindbladOperator,
    rho0: np.ndarray,
    t_max: float,
    n_times: int,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    method: str = "RK45",
) -> list[np.ndarray]:
    """Propagate GKSL master equation using matrix-free RHS with SciPy solve_ivp."""
    t_eval = np.linspace(0.0, t_max, n_times)
    d = linop.d

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        return linop.apply_rho(y.reshape(d, d)).ravel()

    sol = solve_ivp(
        rhs,
        (0.0, t_max),
        np.asarray(rho0, dtype=np.complex128).ravel(),
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"Matrix-free solve_ivp ({method}) failed: {sol.message}")
    states = [sol.y[:, k].reshape(d, d) for k in range(n_times)]
    return [0.5 * (s + s.conj().T) for s in states]


def evolve_lindblad_matrix_free_rk4(
    linop: MatrixFreeLindbladOperator,
    rho0: np.ndarray,
    t_max: float,
    n_times: int,
    n_substeps: int = 8,
) -> list[np.ndarray]:
    """Fixed-step 4th-order Runge-Kutta matrix-free Lindblad propagation (zero Liouvillian build)."""
    d = linop.d
    t_eval = np.linspace(0.0, t_max, n_times)
    rho = np.asarray(rho0, dtype=np.complex128).copy()
    states = [0.5 * (rho + rho.conj().T)]
    for i in range(n_times - 1):
        dt = float(t_eval[i + 1] - t_eval[i]) / float(n_substeps)
        for _ in range(n_substeps):
            k1 = linop.apply_rho(rho)
            k2 = linop.apply_rho(rho + 0.5 * dt * k1)
            k3 = linop.apply_rho(rho + 0.5 * dt * k2)
            k4 = linop.apply_rho(rho + dt * k3)
            rho = rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        states.append(0.5 * (rho + rho.conj().T))
    return states


def evolve_lindblad_sparse_expm(
    h_op: np.ndarray | sp.spmatrix,
    c_ops: list[np.ndarray | sp.spmatrix],
    rho0: np.ndarray,
    t_max: float,
    n_times: int,
) -> tuple[list[np.ndarray], int]:
    """Reference explicit sparse Liouvillian expm_multiply propagation (returns states, liouvillian_bytes)."""
    l_mat = build_sparse_liouvillian(h_op, c_ops)
    d = int(h_op.shape[0])
    l_bytes = int(l_mat.data.nbytes + l_mat.indices.nbytes + l_mat.indptr.nbytes)
    res = spla.expm_multiply(
        l_mat,
        np.asarray(rho0, dtype=np.complex128).ravel(),
        start=0.0,
        stop=t_max,
        num=n_times,
        endpoint=True,
    )
    states = [0.5 * (res[k].reshape(d, d) + res[k].reshape(d, d).conj().T) for k in range(n_times)]
    return states, l_bytes


def evolve_lindblad_matrix_free_krylov(
    linop: MatrixFreeLindbladOperator,
    rho0: np.ndarray,
    t_max: float,
    n_times: int,
    m_krylov: int = 20,
) -> list[np.ndarray]:
    """Matrix-free Arnoldi exponential propagation of d rho/dt = L(rho) across uniform time grid."""
    t_eval = np.linspace(0.0, t_max, n_times)
    d = linop.d
    v = np.asarray(rho0, dtype=np.complex128).ravel().copy()
    states = [0.5 * (v.reshape(d, d) + v.reshape(d, d).conj().T)]
    from scipy.linalg import expm

    for i in range(n_times - 1):
        dt = float(t_eval[i + 1] - t_eval[i])
        beta = float(np.linalg.norm(v))
        if beta < 1e-15:
            states.append(np.zeros((d, d), dtype=np.complex128))
            continue
        m_eff = min(m_krylov, v.size)
        v_basis = np.empty((m_eff + 1, v.size), dtype=np.complex128)
        h_arn = np.zeros((m_eff + 1, m_eff), dtype=np.complex128)
        v_basis[0] = v / beta
        actual_m = m_eff
        for j in range(m_eff):
            w = linop.apply_rho(v_basis[j].reshape(d, d)).ravel()
            for k in range(j + 1):
                h_arn[k, j] = np.vdot(v_basis[k], w)
                w = w - h_arn[k, j] * v_basis[k]
            h_next = float(np.linalg.norm(w))
            h_arn[j + 1, j] = h_next
            if h_next < 1e-13:
                actual_m = j + 1
                break
            v_basis[j + 1] = w / h_next
        e1 = np.zeros(actual_m, dtype=np.complex128)
        e1[0] = 1.0
        coeff = expm(dt * h_arn[:actual_m, :actual_m]) @ e1
        v = beta * (coeff @ v_basis[:actual_m])
        rho = v.reshape(d, d)
        states.append(0.5 * (rho + rho.conj().T))
    return states


def cuda_rk4_benchmark_if_available(
    linop: MatrixFreeLindbladOperator,
    rho0: np.ndarray,
    t_max: float = 10.0,
    n_times: int = 21,
    n_substeps: int = 8,
) -> dict[str, Any]:
    """Optionally benchmark matrix-free RK4 on NVIDIA CUDA GPU via PyTorch (falls back cleanly)."""
    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "torch_not_installed"}
    if not torch.cuda.is_available():
        return {"available": False, "reason": "cuda_not_available"}

    import time
    device = torch.device("cuda")
    d = linop.d

    def _to_torch_csr(m: sp.csr_matrix):
        coo = m.tocoo()
        idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.int64, device=device)
        vals = torch.tensor(coo.data, dtype=torch.complex128, device=device)
        return torch.sparse_coo_tensor(idx, vals, size=m.shape, device=device).coalesce()

    neg_i_heff = _to_torch_csr(linop.neg_i_h_eff)
    pos_i_hdag_t = _to_torch_csr(linop.pos_i_h_eff_dag_t)
    ls = [_to_torch_csr(c) for c in linop.c_ops_csr]
    lts = [_to_torch_csr(ct) for ct in linop.c_dags_t]

    def _apply_gpu(r: "torch.Tensor") -> "torch.Tensor":
        out = torch.sparse.mm(neg_i_heff, r)
        out = out + torch.sparse.mm(pos_i_hdag_t, r.T).T
        for lk, lkt in zip(ls, lts):
            tmp = torch.sparse.mm(lk, r)
            out = out + torch.sparse.mm(lkt, tmp.T).T
        return out

    rho_gpu = torch.tensor(rho0, dtype=torch.complex128, device=device)
    t_eval = np.linspace(0.0, t_max, n_times)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n_times - 1):
        dt = float(t_eval[i + 1] - t_eval[i]) / float(n_substeps)
        for _ in range(n_substeps):
            k1 = _apply_gpu(rho_gpu)
            k2 = _apply_gpu(rho_gpu + 0.5 * dt * k1)
            k3 = _apply_gpu(rho_gpu + 0.5 * dt * k2)
            k4 = _apply_gpu(rho_gpu + dt * k3)
            rho_gpu = rho_gpu + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    torch.cuda.synchronize()
    gpu_time = float(time.perf_counter() - t0)
    rho_final_gpu = rho_gpu.cpu().numpy()
    rho_final_gpu = 0.5 * (rho_final_gpu + rho_final_gpu.conj().T)

    t0 = time.perf_counter()
    states_cpu = evolve_lindblad_matrix_free_rk4(linop, rho0, t_max, n_times, n_substeps=n_substeps)
    cpu_time = float(time.perf_counter() - t0)
    diff = float(np.linalg.norm(rho_final_gpu - states_cpu[-1], ord="fro"))
    return {
        "available": True,
        "device": torch.cuda.get_device_name(0),
        "dim": d,
        "gpu_runtime_s": gpu_time,
        "cpu_runtime_s": cpu_time,
        "speedup_cpu_over_gpu": float(cpu_time / max(gpu_time, 1e-12)),
        "final_rho_fro_diff": diff,
        "peak_vram_mb": float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)),
    }
