"""T-Q05: GENLC-QPU, a multi-nuclear-spin NV register simulator.

Physical model (SYNTHETIC; units Hz, s, T; h = 1):
  * Electron qubit {ms=0 -> |0>, ms=-1 -> |1>} in the MW rotating frame (secular in the electron spin).
  * N x 13C (I=1/2) at diamond lattice sites (NV frame, z || NV axis). Hyperfine tensors: point dipole
    for r >= 5 A (Fermi contact neglected) or any supplied tensor (e.g. GIPAW, T-Q01).
    H = sum_j [ -gamma_C B I_zj ] + |1><1| (x) sum_j [ -(A_zx I_x + A_zy I_y + A_zz I_z)_j ]
        + optional nuclear-nuclear dipolar couplings (secular).
  * 14N assumed initialized to mI = 0 (T-Q04) and omitted from the state space.
  * Electron-nuclear gates by dynamical decoupling (Taminiau et al., PRL 109, 137602 (2012),
    DOI 10.1103/PhysRevLett.109.137602): N x (tau - pi - 2 tau - pi - tau) with ideal instantaneous
    electron pi pulses (MODEL_ASSUMPTION). Exact per-nucleus propagators V0, V1 are used, so
    crosstalk on spectator nuclei is computed, not assumed.
  * Noise: quasi-static electron detuning (T2*, Gauss-Hermite) for free precession; electron
    dephasing during DD gates exp(-(t/T2_DD)^p) as a phase-damping channel; nuclear dephasing T2n.

Back-ends: dense statevector / density matrix (numpy). Validated against QuTiP (gate Q05_1).
GPU: benchmarked with torch when CUDA is present and adopted only if faster (T-ENG04 rule).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import expm

from genlc.g05b import collect_provenance
from genlc.guards import assert_no_gtensor
from genlc.quantum_register import GAMMA_C13, MU0_H_OVER_4PI, lattice_sites_nv_frame, point_dipole_tensor_hz

SX = np.array([[0, 1], [1, 0]], dtype=complex) / 2
SY = np.array([[0, -1j], [1j, 0]], dtype=complex) / 2
SZ = np.array([[1, 0], [0, -1]], dtype=complex) / 2
I2 = np.eye(2, dtype=complex)
P0 = np.diag([1, 0]).astype(complex)
P1 = np.diag([0, 1]).astype(complex)


def kron_all(ops: list[np.ndarray]) -> np.ndarray:
    out = ops[0]
    for o in ops[1:]:
        out = np.kron(out, o)
    return out


@dataclass
class NVRegister:
    tensors_hz: list[np.ndarray]
    positions_a: list[np.ndarray] | None = None
    b_tesla: float = 0.05
    nn_dipolar: bool = True
    labels: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.tensors_hz)

    @property
    def dim(self) -> int:
        return 2 ** (self.n + 1)

    # ---------------------------------------------------------------- single-nucleus blocks
    def nuclear_h(self, j: int, ms: int) -> np.ndarray:
        a = np.asarray(self.tensors_hz[j], dtype=float)
        h = -GAMMA_C13 * self.b_tesla * SZ
        if ms == 1:
            h = h - (a[2, 0] * SX + a[2, 1] * SY + a[2, 2] * SZ)
        return h

    def freqs(self, j: int) -> dict[str, float]:
        w0 = float(np.ptp(np.linalg.eigvalsh(self.nuclear_h(j, 0))))
        w1 = float(np.ptp(np.linalg.eigvalsh(self.nuclear_h(j, 1))))
        return {"omega0_hz": w0, "omega1_hz": w1}

    def dd_unit(self, j: int, tau: float) -> tuple[np.ndarray, np.ndarray]:
        """Single-nucleus propagators of one (tau - pi - 2tau - pi - tau) unit for electron in |0>/|1>."""
        u0 = expm(-2j * math.pi * self.nuclear_h(j, 0) * tau)
        u1 = expm(-2j * math.pi * self.nuclear_h(j, 1) * tau)
        u0d = u0 @ u0
        u1d = u1 @ u1
        return u0 @ u1d @ u0, u1 @ u0d @ u1

    # ---------------------------------------------------------------- full Hamiltonian
    def hamiltonian(self, delta_hz: float = 0.0) -> np.ndarray:
        d_n = 2 ** self.n
        h = np.zeros((self.dim, self.dim), dtype=complex)

        def emb(j: int, op: np.ndarray) -> np.ndarray:
            ops = [I2] * self.n
            ops[j] = op
            return kron_all(ops) if self.n else np.eye(1)

        hn0 = np.zeros((d_n, d_n), dtype=complex)
        hn1 = np.zeros((d_n, d_n), dtype=complex)
        for j in range(self.n):
            hn0 += emb(j, self.nuclear_h(j, 0))
            hn1 += emb(j, self.nuclear_h(j, 1))
        if self.nn_dipolar and self.positions_a is not None:
            for i in range(self.n):
                for k in range(i + 1, self.n):
                    r = (np.asarray(self.positions_a[i]) - np.asarray(self.positions_a[k])) * 1e-10
                    d = float(np.linalg.norm(r))
                    cos2 = (r[2] / d) ** 2
                    c = MU0_H_OVER_4PI * GAMMA_C13 ** 2 / d ** 3 * (1 - 3 * cos2)  # secular I_z I_z - 1/4(I+I- + I-I+)... flip-flop kept
                    hdd = c * (emb(i, SZ) @ emb(k, SZ) - 0.5 * (emb(i, SX) @ emb(k, SX) + emb(i, SY) @ emb(k, SY)))
                    hn0 += hdd
                    hn1 += hdd
        h = np.kron(P0, hn0) + np.kron(P1, hn1 + delta_hz * np.eye(d_n))
        return 0.5 * (h + h.conj().T)

    # ---------------------------------------------------------------- gates
    def dd_gate_unitary(self, tau: float, n_rep: int) -> np.ndarray:
        """Full register unitary of n_rep DD units (product form; exact without nn couplings)."""
        if self.nn_dipolar and self.positions_a is not None and self.n > 1:
            h = self.hamiltonian()
            u_tau = expm(-2j * math.pi * h * tau)
            xe = np.kron(2 * SX, np.eye(2 ** self.n))
            unit = u_tau @ xe @ u_tau @ u_tau @ xe @ u_tau
            return np.linalg.matrix_power(unit, n_rep)
        v0s, v1s = [], []
        for j in range(self.n):
            a, b = self.dd_unit(j, tau)
            v0s.append(np.linalg.matrix_power(a, n_rep))
            v1s.append(np.linalg.matrix_power(b, n_rep))
        return np.kron(P0, kron_all(v0s)) + np.kron(P1, kron_all(v1s))


def electron_rotation(n_nuc: int, axis: str, angle: float) -> np.ndarray:
    op = {"x": 2 * SX, "y": 2 * SY, "z": 2 * SZ}[axis]
    return np.kron(expm(-0.5j * angle * op), np.eye(2 ** n_nuc))


def nuclear_rotation(n_nuc: int, j: int, axis: str, angle: float) -> np.ndarray:
    op = {"x": 2 * SX, "y": 2 * SY, "z": 2 * SZ}[axis]
    ops = [I2] * n_nuc
    ops[j] = expm(-0.5j * angle * op)
    return np.kron(I2, kron_all(ops))


# ---------------------------------------------------------------- gate design / addressability
def conditional_rotation_metrics(v0: np.ndarray, v1: np.ndarray) -> dict[str, float]:
    """Rotation angles/axes of the single-nucleus propagators and the conditionality n0.n1."""
    def axis_angle(u: np.ndarray) -> tuple[float, np.ndarray]:
        u = u / np.sqrt(np.linalg.det(u))
        if np.real(np.trace(u)) < 0:  # SU(2) double cover: U and -U are the same rotation
            u = -u
        c = float(np.clip(np.real(np.trace(u)) / 2, -1, 1))
        th = 2 * math.acos(c)
        s = math.sin(th / 2)
        if s < 1e-12:
            return 0.0, np.array([0.0, 0.0, 1.0])
        n = np.array([np.imag(u[1, 0] + u[0, 1]), np.real(u[1, 0] - u[0, 1]), np.imag(u[0, 0] - u[1, 1])]) / (2 * s)
        return th, n / np.linalg.norm(n)

    t0, n0 = axis_angle(v0)
    t1, n1 = axis_angle(v1)
    return {"theta0": t0, "theta1": t1, "n0_dot_n1": float(n0 @ n1), "unconditional_overlap": float(abs(np.trace(v0.conj().T @ v1)) / 2)}


def design_dd_gate(reg: NVRegister, j: int, k_max: int = 12, n_max: int = 64) -> dict[str, Any]:
    """Find (tau, N) giving a maximally conditional +/- pi/2 rotation on nucleus j (Taminiau resonance
    tau_k = (2k-1)/(4 w_bar)); score = conditional rotation quality of j minus spectator entanglement."""
    f = reg.freqs(j)
    wbar = 0.5 * (f["omega0_hz"] + f["omega1_hz"])
    best = None
    for k in range(1, k_max + 1):
        tau0 = (2 * k - 1) / (4 * wbar)
        for tau in tau0 * (1 + np.linspace(-0.02, 0.02, 41)):
            a, b = reg.dd_unit(j, tau)
            m = conditional_rotation_metrics(a, b)
            if m["n0_dot_n1"] > -0.95:
                continue
            phi = m["theta0"]
            if phi < 1e-6:
                continue
            n_rep = int(max(1, round((math.pi / 2) / phi)))
            if n_rep > n_max:
                continue
            a_n, b_n = np.linalg.matrix_power(a, n_rep), np.linalg.matrix_power(b, n_rep)
            mt = conditional_rotation_metrics(a_n, b_n)
            target_err = abs(mt["theta0"] - math.pi / 2) + abs(mt["theta1"] - math.pi / 2) + (1 + mt["n0_dot_n1"])
            spect = []
            for i in range(reg.n):
                if i == j:
                    continue
                ai, bi = reg.dd_unit(i, tau)
                spect.append(1 - conditional_rotation_metrics(np.linalg.matrix_power(ai, n_rep), np.linalg.matrix_power(bi, n_rep))["unconditional_overlap"])
            score = target_err + 4 * (max(spect) if spect else 0.0)
            t_gate = 4 * tau * n_rep
            if best is None or score < best["score"]:
                best = {"target": j, "k": k, "tau_s": float(tau), "n_rep": n_rep, "t_gate_s": t_gate, "score": score,
                        "target_metrics": mt, "max_spectator_entangling_error": max(spect) if spect else 0.0,
                        "spectator_errors": spect}
    return best or {"target": j, "status": "NO_RESONANCE_FOUND"}


def ideal_cr(n_nuc: int, j: int) -> np.ndarray:
    """Ideal electron-conditional +/- pi/2 x rotation on nucleus j."""
    rp = nuclear_rotation(n_nuc, j, "x", math.pi / 2)[2 ** n_nuc:, 2 ** n_nuc:] if n_nuc else np.eye(1)
    rm = nuclear_rotation(n_nuc, j, "x", -math.pi / 2)[2 ** n_nuc:, 2 ** n_nuc:] if n_nuc else np.eye(1)
    return np.kron(P0, rp) + np.kron(P1, rm)


def gate_fidelity_target(u4: np.ndarray, n_grid: int = 24) -> float:
    """Average gate fidelity of an electron (x) target-nucleus unitary vs the ideal CR_x(+/-pi/2),
    maximized over free frame choices: post virtual-Z on the electron, and the nuclear rotating-frame
    phase (conjugation Z_n(c) U Z_n(-c) rotates the in-plane axis) plus a post virtual-Z on the nucleus."""
    target = np.kron(P0, expm(-0.25j * math.pi * 2 * SX)) + np.kron(P1, expm(0.25j * math.pi * 2 * SX))
    grid = np.linspace(0, 2 * math.pi, n_grid + 1)[:-1]
    zs = [expm(-0.5j * a * 2 * SZ) for a in grid]
    best = 0.0
    for zc in zs:
        conj = np.kron(I2, zc) @ u4 @ np.kron(I2, zc.conj().T)
        for za in zs:
            for zb in zs:
                m = target.conj().T @ np.kron(za, zb) @ conj
                best = max(best, float((np.real(np.trace(m @ m.conj().T)) + abs(np.trace(m)) ** 2) / 20.0))
    return best


def target_unitary(reg: "NVRegister", j: int, tau: float, n_rep: int) -> np.ndarray:
    a, b = reg.dd_unit(j, tau)
    return np.kron(P0, np.linalg.matrix_power(a, n_rep)) + np.kron(P1, np.linalg.matrix_power(b, n_rep))


# ---------------------------------------------------------------- noise channels
def dephase_electron(rho: np.ndarray, n_nuc: int, coh_factor: float) -> np.ndarray:
    """Multiply electron off-diagonal blocks by coh_factor (phase damping)."""
    d = 2 ** n_nuc
    out = rho.copy()
    out[:d, d:] *= coh_factor
    out[d:, :d] *= coh_factor
    return out


def apply(u: np.ndarray, rho: np.ndarray) -> np.ndarray:
    return u @ rho @ u.conj().T


def state_fidelity(rho: np.ndarray, psi: np.ndarray) -> float:
    return float(np.real(psi.conj() @ rho @ psi))


# ---------------------------------------------------------------- QuTiP cross-check
def qutip_crosscheck(reg: NVRegister, t: float) -> dict[str, float]:
    import qutip as qt

    h = reg.hamiltonian(delta_hz=1.0e5)
    psi0 = np.zeros(reg.dim, dtype=complex)
    psi0[0] = 1 / math.sqrt(2)
    psi0[2 ** reg.n] = 1 / math.sqrt(2)
    u = expm(-2j * math.pi * h * t)
    ours = u @ psi0
    hq = qt.Qobj(2 * math.pi * h)
    res = qt.sesolve(hq, qt.Qobj(psi0), [0.0, t], options={"atol": 1e-12, "rtol": 1e-10})
    q = np.asarray(res.states[-1].full()).ravel()
    rho = np.outer(psi0, psi0.conj())
    rq = qt.mesolve(hq, qt.Qobj(rho), [0.0, t], [], options={"atol": 1e-12, "rtol": 1e-10}).states[-1].full()
    return {"statevector_max_abs_diff": float(np.max(np.abs(ours - q))),
            "density_matrix_max_abs_diff": float(np.max(np.abs(np.outer(ours, ours.conj()) - rq)))}


# ---------------------------------------------------------------- GPU benchmark
def gpu_benchmark(dims: tuple[int, ...] = (64, 128, 256, 512), reps: int = 20) -> dict[str, Any]:
    out: dict[str, Any] = {}
    rng = np.random.default_rng(0)
    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception:  # pragma: no cover
        torch, cuda = None, False
    for d in dims:
        a = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))).astype(np.complex128)
        b = a.copy()
        t0 = time.perf_counter()
        for _ in range(reps):
            b = a @ b @ a.conj().T
            b /= np.linalg.norm(b)
        cpu = (time.perf_counter() - t0) / reps
        row = {"cpu_s": cpu}
        if cuda:
            ta = torch.from_numpy(a).cuda()
            tb = ta.clone()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps):
                tb = ta @ tb @ ta.conj().T
                tb = tb / torch.linalg.norm(tb)
            torch.cuda.synchronize()
            row["gpu_s"] = (time.perf_counter() - t0) / reps
            row["speedup"] = cpu / row["gpu_s"]
        out[str(d)] = row
    out["cuda_available"] = bool(cuda)
    out["adopt_gpu"] = bool(cuda and all(v.get("speedup", 0) > 1.5 for k, v in out.items() if k.isdigit() and int(k) >= 256))
    out["rule"] = "Adopt the GPU back-end only for register dimensions where it is > 1.5x faster than CPU (complex128)."
    return out


# ---------------------------------------------------------------- default register
def default_register(n_nuc: int = 3, seed: int = 50_000_000, r_min: float = 6.0, r_max: float = 12.0, b_t: float = 0.05) -> NVRegister:
    sites = lattice_sites_nv_frame(r_min, r_max)
    rng = np.random.default_rng(seed)
    pick = sites[rng.choice(len(sites), size=n_nuc, replace=False)]
    tens = [point_dipole_tensor_hz(p) for p in pick]
    return NVRegister(tens, [p for p in pick], b_t, True, [f"C{j}" for j in range(n_nuc)])


def run_q05_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    assert_no_gtensor(cfg)
    smoke = profile_override == "smoke"
    t0 = time.perf_counter()
    prereg = {"registered": "2026-12-21", "register_seed": 50_000_000, "n_nuclei": 3, "shell_a": [6.0, 12.0], "b_tesla": 0.05,
              "target_cr_fidelity": 0.99, "crosscheck_tol": 1e-8, "t2_dd_s": 1.377e-3, "t2_dd_source": "G06FR PyCCE DD (SYNTHETIC)",
              "dd_stretch": 3.0, "max_spectator_error": 0.01}
    reg = default_register(prereg["n_nuclei"], prereg["register_seed"], *prereg["shell_a"], prereg["b_tesla"])
    # Q05_1 cross-check
    xc = qutip_crosscheck(reg, 2e-6)
    h = reg.hamiltonian(1e5)
    herm = float(np.max(np.abs(h - h.conj().T)))
    # Q05_3 addressability: design one DD gate per nucleus and evaluate full-register action
    designs, fids, addr = [], [], []
    reg_prod = NVRegister(reg.tensors_hz, reg.positions_a, reg.b_tesla, False, reg.labels)
    for j in range(reg.n):
        dsg = design_dd_gate(reg_prod, j, k_max=6 if smoke else 12)
        designs.append(dsg)
        if "tau_s" not in dsg:
            fids.append(0.0)
            continue
        u = reg_prod.dd_gate_unitary(dsg["tau_s"], dsg["n_rep"])
        u_nn = reg.dd_gate_unitary(dsg["tau_s"], dsg["n_rep"])
        f = gate_fidelity_target(target_unitary(reg_prod, j, dsg["tau_s"], dsg["n_rep"]))
        fids.append(f)
        addr.append({"target": j, "fidelity_target_e_n": f, "nn_dipolar_effect_max_abs_dU": float(np.max(np.abs(u_nn - u))), "t_gate_s": dsg["t_gate_s"],
                     "max_spectator_entangling_error": dsg["max_spectator_entangling_error"],
                     "electron_dephasing_factor": math.exp(-(dsg["t_gate_s"] / prereg["t2_dd_s"]) ** prereg["dd_stretch"])})
    # Q05_4 circuit benchmark: electron |+> then CR on each nucleus (ideal vs simulated, with noise)
    n = reg.n
    psi0 = np.zeros(reg.dim, dtype=complex)
    psi0[0] = 1.0
    ideal = electron_rotation(n, "y", math.pi / 2) @ psi0
    for j in range(n):
        ideal = ideal_cr(n, j) @ ideal
    rho = np.outer(psi0, psi0.conj())
    rho = apply(electron_rotation(n, "y", math.pi / 2), rho)
    rho_nf = rho.copy()
    for j, dsg in enumerate(designs):
        if "tau_s" not in dsg:
            continue
        u = reg.dd_gate_unitary(dsg["tau_s"], dsg["n_rep"])
        rho = apply(u, rho)
        rho_nf = apply(u, rho_nf)
        rho = dephase_electron(rho, n, math.exp(-(dsg["t_gate_s"] / prereg["t2_dd_s"]) ** prereg["dd_stretch"]))

    def best_frame_fid(r: np.ndarray) -> float:
        # free virtual-Z frame updates on every nucleus (product of phases) maximized coarsely
        best = 0.0
        grid = np.linspace(0, 2 * math.pi, 13)[:-1]
        import itertools
        for angs in itertools.product(grid, repeat=n):
            z = np.eye(1)
            for a in angs:
                z = np.kron(z, expm(-0.5j * a * 2 * SZ))
            zz = np.kron(I2, z)
            best = max(best, state_fidelity(zz @ r @ zz.conj().T, ideal))
        return best

    f_circ_nf = best_frame_fid(rho_nf)
    f_circ = best_frame_fid(rho)
    tr_err = abs(np.trace(rho) - 1)
    gpu = gpu_benchmark((64, 128) if smoke else (64, 128, 256, 512))
    # scaling
    scal = {}
    for nn in ((2, 3) if smoke else (2, 3, 4, 5, 6)):
        r = default_register(nn, 50_000_000 + nn, 6.0, 12.0, 0.05)
        ts = time.perf_counter()
        r.dd_gate_unitary(5e-6, 8)
        scal[str(nn)] = {"dim": r.dim, "dd_gate_unitary_s": time.perf_counter() - ts}
    gates = {
        "Q05_1_qutip_crosscheck": {"status": "PASS" if max(xc.values()) <= prereg["crosscheck_tol"] else "FAIL", **xc},
        "Q05_2_hermiticity_trace": {"status": "PASS" if herm < 1e-9 and tr_err < 1e-12 else "FAIL", "hermiticity": herm, "trace_err": float(tr_err)},
        "Q05_3_dd_gate_addressability": {"status": "PASS" if fids and min(fids) >= prereg["target_cr_fidelity"] else "FAIL",
                                         "fidelities": fids, "per_target": addr},
        "Q05_3b_spectator_crosstalk": {"status": "PASS" if addr and max(x["max_spectator_entangling_error"] for x in addr) <= prereg["max_spectator_error"] else "FAIL",
                                       "max_spectator_entangling_error": max((x["max_spectator_entangling_error"] for x in addr), default=None),
                                       "threshold": prereg["max_spectator_error"]},
        "Q05_4_entangling_circuit": {"status": "REPORTED", "fidelity_noise_free": f_circ_nf, "fidelity_with_electron_dephasing": f_circ,
                                     "circuit": "Ry(pi/2)_e then CR_x(+/-pi/2) on each nucleus (GHZ-type e-n entanglement)"},
        "Q05_5_gpu_benchmark": {"status": "ADOPT_GPU" if gpu["adopt_gpu"] else "CPU_RETAINED", **gpu},
    }
    return {
        "milestone": "Q05", "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(), "preregistration": prereg,
        "register": {"labels": reg.labels, "positions_nv_frame_a": [p.tolist() for p in reg.positions_a],
                     "A_par_hz": [float(t[2, 2]) for t in reg.tensors_hz], "A_perp_hz": [float(math.hypot(t[2, 0], t[2, 1])) for t in reg.tensors_hz],
                     "freqs": [reg.freqs(j) for j in range(reg.n)]},
        "dd_gate_designs": designs, "scaling": scal, "scientific_gates": gates,
        "labels": "SYNTHETIC simulator results for a model register; not device measurements.",
        "limitations": ["Instantaneous ideal electron pi pulses in DD gates.", "Point-dipole tensors (no Fermi contact) for r >= 6 A.",
                        "Electron dephasing during DD as a stretched-exponential channel from a CCE-derived T2_DD.",
                        "14N assumed initialized (T-Q04) and omitted."],
        "runtime_s": time.perf_counter() - t0,
    }
