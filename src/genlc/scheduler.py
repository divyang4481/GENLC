"""T-ENG03: Resource-aware job scheduler, checkpointing, and restartable execution helpers.

Designed for the target local workstation:
- AMD Ryzen 7 8845HS (16 threads host; 4 vCPUs default in WSL2)
- ~28 GB host RAM (8 GB default WSL2 cap, 16 GB swap)
- NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)
- Windows 11 + WSL2 Ubuntu 24.04

Provides memory/VRAM/disk guards, SHA-256 checkpoint resume, and optional Slurm HPC
script export without ever provisioning paid cloud infrastructure.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time
from typing import Any, Callable

import psutil


@dataclass(frozen=True)
class HardwareProfile:
    """Detected or target execution hardware budget."""

    name: str
    cpu_count_logical: int
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    cuda_available: bool
    cuda_device_name: str | None
    cuda_vram_gb: float
    platform_str: str
    wsl_memory_cap_gb: float | None = 8.0
    wsl_vcpu_cap: int | None = 4


def detect_hardware_profile(name: str = "local_workstation") -> HardwareProfile:
    """Detect current host CPU, RAM, disk, and optional CUDA VRAM safely."""
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(".")
    cuda_ok = False
    cuda_name = None
    vram_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            cuda_ok = True
            cuda_name = str(torch.cuda.get_device_name(0))
            vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
    except Exception:
        pass
    return HardwareProfile(
        name=name,
        cpu_count_logical=int(os.cpu_count() or 1),
        ram_total_gb=round(float(vm.total) / (1024.0 ** 3), 2),
        ram_available_gb=round(float(vm.available) / (1024.0 ** 3), 2),
        disk_free_gb=round(float(disk.free) / (1024.0 ** 3), 2),
        cuda_available=cuda_ok,
        cuda_device_name=cuda_name,
        cuda_vram_gb=round(vram_gb, 2),
        platform_str=platform.platform(),
    )


@dataclass
class JobSpec:
    """Description of a potentially expensive computational job."""

    job_id: str
    backend: str  # "cpu", "cuda", "wsl2_qe", "wsl2_gipaw", "hpc_slurm"
    est_ram_gb: float
    est_vram_gb: float = 0.0
    est_disk_gb: float = 0.1
    est_runtime_s: float = 10.0
    n_threads: int = 4
    params: dict[str, Any] | None = None

    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "job_id": self.job_id,
                "backend": self.backend,
                "n_threads": self.n_threads,
                "params": self.params or {},
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check_resource_budget(
    spec: JobSpec,
    hw: HardwareProfile | None = None,
    ram_safety_fraction: float = 0.80,
    vram_safety_fraction: float = 0.85,
    disk_safety_gb: float = 1.0,
) -> dict[str, Any]:
    """Check whether `spec` fits safely inside local resource caps before launching."""
    profile = hw or detect_hardware_profile()
    reasons: list[str] = []
    if spec.backend in ("wsl2_qe", "wsl2_gipaw") and profile.wsl_memory_cap_gb is not None:
        ram_cap = profile.wsl_memory_cap_gb * ram_safety_fraction
    else:
        ram_cap = profile.ram_available_gb * ram_safety_fraction

    if spec.est_ram_gb > ram_cap:
        reasons.append(f"est_ram_gb={spec.est_ram_gb:.2f} exceeds safe cap {ram_cap:.2f} GB")

    if spec.backend == "cuda":
        if not profile.cuda_available:
            reasons.append("CUDA requested but GPU unavailable")
        elif spec.est_vram_gb > profile.cuda_vram_gb * vram_safety_fraction:
            reasons.append(
                f"est_vram_gb={spec.est_vram_gb:.2f} exceeds safe VRAM cap "
                f"{profile.cuda_vram_gb * vram_safety_fraction:.2f} GB"
            )

    if spec.est_disk_gb + disk_safety_gb > profile.disk_free_gb:
        reasons.append(f"est_disk_gb={spec.est_disk_gb:.2f} leaves < {disk_safety_gb:.1f} GB free")

    return {
        "job_id": spec.job_id,
        "admissible": len(reasons) == 0,
        "status": "READY" if len(reasons) == 0 else "RESOURCE_LIMITED",
        "reasons": reasons,
        "hardware": asdict(profile),
        "ram_safe_cap_gb": round(ram_cap, 2),
    }


def run_checkpointed_job(
    spec: JobSpec,
    fn: Callable[[], dict[str, Any]],
    checkpoint_dir: str | Path,
    hw: HardwareProfile | None = None,
    force_rerun: bool = False,
) -> dict[str, Any]:
    """Run `fn()` only if budget allows and no matching SHA-256 checkpoint exists."""
    ckpt_root = Path(checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    fp = spec.fingerprint()
    ckpt_path = ckpt_root / f"{spec.job_id}_{fp[:12]}.json"

    if ckpt_path.exists() and not force_rerun:
        cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if cached.get("fingerprint") == fp and cached.get("status") not in ("FAIL", "RESOURCE_LIMITED"):
            cached["cache_hit"] = True
            return cached

    budget = check_resource_budget(spec, hw=hw)
    if not budget["admissible"]:
        return {
            "job_id": spec.job_id,
            "fingerprint": fp,
            "status": "RESOURCE_LIMITED",
            "budget": budget,
            "cache_hit": False,
        }

    t0 = time.perf_counter()
    result = fn()
    dt = float(time.perf_counter() - t0)
    record = {
        "job_id": spec.job_id,
        "fingerprint": fp,
        "backend": spec.backend,
        "runtime_s": dt,
        "cache_hit": False,
        "status": result.get("status", "PASS"),
        "budget": budget,
        "result": result,
    }
    ckpt_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return record


def render_slurm_script(
    job_name: str,
    command: str,
    nodes: int = 1,
    ntasks: int = 16,
    mem_gb: int = 64,
    walltime: str = "04:00:00",
    partition: str = "cpu",
    gpus: int = 0,
    conda_env: str = "genlc",
) -> str:
    """Render an optional HPC Slurm batch script (manual submission only; no cloud provisioning)."""
    gpu_line = f"#SBATCH --gres=gpu:{int(gpus)}\n" if gpus > 0 else ""
    return (
        "#!/usr/bin/env bash\n"
        f"#SBATCH --job-name={job_name}\n"
        f"#SBATCH --partition={partition}\n"
        f"#SBATCH --nodes={int(nodes)}\n"
        f"#SBATCH --ntasks={int(ntasks)}\n"
        f"#SBATCH --mem={int(mem_gb)}G\n"
        f"#SBATCH --time={walltime}\n"
        f"{gpu_line}"
        f"#SBATCH --output={job_name}_%j.out\n"
        f"#SBATCH --error={job_name}_%j.err\n\n"
        "set -euo pipefail\n"
        f"export OMP_NUM_THREADS=1\n"
        f"# Activate isolated environment '{conda_env}' before executing\n"
        f"{command}\n"
    )
