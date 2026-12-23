"""T-ENG04: engineering checks for the AUDIT06 -> DOC05 package.

Static and report-level checks (no physics is recomputed):
  ENG04_1 precise DVC code deps: every new stage declares at least the transitive genlc import closure
          of its module (genlc.dvc_deps.module_closure) and does not depend on the whole src/genlc tree.
  ENG04_2 checkpoint fingerprints: every JSONL checkpoint written by the new stages carries ``_fp``
          (settings SHA-256), so a settings change can never silently reuse stale records.
  ENG04_3 resource guards: every long-running new stage uses genlc.resources.ResourceGuard and its
          report records the guard summary or a RESOURCE_LIMITED status.
  ENG04_4 GPU adoption only after benchmark: the Q05 benchmark decision is recorded (adopt only if > 1.5x).
  ENG04_5 dvc.lock coverage (snapshot when this stage runs): new stages present in dvc.lock; historical
          stages missing from the lock are listed, not hidden.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import yaml

from genlc.dvc_deps import module_closure
from genlc.g05b import collect_provenance
from genlc.guards import assert_no_gtensor

NEW_STAGES = {"audit06": "audit06", "g06hr": "g06hr", "g08e": "g08e", "g06i": "g06i", "g06fr3": "g06fr3",
              "g05dr6": "g05dr6", "q04": "q04", "q05": "qpu", "q06": "q06", "g09b": "g09b"}
LONG_RUNNING = {"g08e": ("reports/g08e_revival_geometry_confirmation.json", "G08E_2_resources"),
                "g06fr3": ("reports/g06fr3_physical_noise_coherence.json", "G06FR3_1_resources"),
                "g05dr6": ("reports/g05dr6_2d_refinement.json", "G05DR6_0_resources"),
                "g06hr": ("reports/g06hr_tensor_derivatives.json", None)}
REPORTS = {"audit06": "reports/audit06_corrections.json", "g06hr": "reports/g06hr_tensor_derivatives.json",
           "g08e": "reports/g08e_revival_geometry_confirmation.json", "g06i": "reports/g06i_spin_phonon_relaxation.json",
           "g06fr3": "reports/g06fr3_physical_noise_coherence.json", "g05dr6": "reports/g05dr6_2d_refinement.json",
           "q04": "reports/q04_universal_gates.json", "q05": "reports/q05_qpu_register.json",
           "q06": "reports/q06_geometry_optimization.json", "g09b": "reports/g09b_engineering_proposals.json"}
CHECKPOINT_DIRS = ("artifacts/g08e", "artifacts/g06fr3")


def check_dvc_deps(dvc_yaml: str = "dvc.yaml") -> dict[str, Any]:
    stages = yaml.safe_load(Path(dvc_yaml).read_text(encoding="utf-8"))["stages"]
    rows, broad_legacy = {}, []
    for name, st in stages.items():
        deps = [str(d) for d in st.get("deps", [])]
        if any(d.rstrip("/") == "src/genlc" for d in deps):
            broad_legacy.append(name)
        if name in NEW_STAGES:
            need = module_closure(f"genlc.{NEW_STAGES[name]}")
            missing = sorted(set(need) - set(deps))
            rows[name] = {"closure_size": len(need), "missing": missing, "broad": "src/genlc" in deps}
    absent = sorted(set(NEW_STAGES) - set(rows))
    ok = not absent and all(not r["missing"] and not r["broad"] for r in rows.values())
    return {"status": "PASS" if ok else "FAIL", "stages": rows, "absent_from_dvc_yaml": absent,
            "legacy_stages_with_whole_tree_dep": broad_legacy,
            "note": "Legacy stages keep their historical deps (changing them would invalidate locked evidence); flagged, not rewritten."}


def check_checkpoints() -> dict[str, Any]:
    files = {}
    for d in CHECKPOINT_DIRS:
        for p in sorted(Path(d).rglob("*.jsonl")):
            n = n_fp = 0
            fps: set[str] = set()
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    n += 1
                    r = json.loads(ln)
                    if "_fp" in r:
                        n_fp += 1
                        fps.add(r["_fp"])
            files[p.as_posix()] = {"records": n, "fingerprinted": n_fp, "distinct_fingerprints": len(fps)}
    ok = bool(files) and all(v["records"] == v["fingerprinted"] for v in files.values())
    return {"status": "PASS" if ok else ("NOT_RUN" if not files else "FAIL"), "files": files}


def check_guards() -> dict[str, Any]:
    rows = {}
    for st, (rep, gate) in LONG_RUNNING.items():
        src = Path(f"src/genlc/{st}.py").read_text(encoding="utf-8")
        uses = any(t in src for t in ("ResourceGuard", "max_point_s", "max_runtime", "job_timeout_s"))
        rec = None
        if Path(rep).exists():
            r = json.loads(Path(rep).read_text(encoding="utf-8"))
            rec = r.get("scientific_gates", {}).get(gate, {}).get("status") if gate else ("resources" in json.dumps(r) or "RESOURCE" in json.dumps(r))
        rows[st] = {"uses_guard": uses, "report_records_guard": rec}
    ok = all(v["uses_guard"] for v in rows.values())
    tripped = [k for k, v in rows.items() if isinstance(v["report_records_guard"], str) and v["report_records_guard"] != "PASS"]
    status = "FAIL" if not ok else ("PARTIAL" if tripped else "PASS")
    return {"status": status, "stages": rows, "guards_not_pass": tripped,
            "note": "g06hr: per-job QE timeout and free-memory guard in the WSL campaign driver (qe_campaign.py)."}


def check_gpu() -> dict[str, Any]:
    p = Path("reports/q05_qpu_register.json")
    if not p.exists():
        return {"status": "NOT_RUN"}
    g = json.loads(p.read_text(encoding="utf-8"))["scientific_gates"].get("Q05_5_gpu_benchmark", {})
    return {"status": "PASS" if g.get("status") in ("ADOPT_GPU", "CPU_RETAINED") else "FAIL", "decision": g.get("status"),
            "benchmark": {k: v for k, v in g.items() if k != "status"}}


def check_lock(lock: str = "dvc.lock", dvc_yaml: str = "dvc.yaml") -> dict[str, Any]:
    stages = set(yaml.safe_load(Path(dvc_yaml).read_text(encoding="utf-8"))["stages"])
    locked = set((yaml.safe_load(Path(lock).read_text(encoding="utf-8")) or {}).get("stages", {})) if Path(lock).exists() else set()
    new_missing = sorted((set(NEW_STAGES) & stages) - locked)
    legacy_missing = sorted(stages - locked - set(NEW_STAGES) - {"eng04"})
    return {"status": "PASS" if not new_missing else "PARTIAL", "new_stages_missing_lock": new_missing,
            "legacy_stages_missing_lock": legacy_missing,
            "note": "Snapshot when eng04 runs. Locks are written only by dvc repro; none are hand-written."}


def runtimes() -> dict[str, Any]:
    out = {}
    for name, rep in REPORTS.items():
        if Path(rep).exists():
            r = json.loads(Path(rep).read_text(encoding="utf-8"))
            out[name] = r.get("runtime_s") or r.get("execution_metrics", {}).get("wall_time_s")
    return out


def run_eng04_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    assert_no_gtensor(cfg)
    t0 = time.time()
    gates = {"ENG04_1_precise_dvc_deps": check_dvc_deps(), "ENG04_2_checkpoint_fingerprints": check_checkpoints(),
             "ENG04_3_resource_guards": check_guards(), "ENG04_4_gpu_benchmark_before_adoption": check_gpu(),
             "ENG04_5_dvc_lock_coverage": check_lock()}
    return {"milestone": "ENG04", "status": "EXECUTED_SEE_GATES", "provenance": collect_provenance(),
            "scientific_gates": gates, "stage_runtimes_s": runtimes(),
            "limitations": ["Static checks; they do not prove numerical correctness of the stages.",
                            "Historical whole-tree deps are reported but intentionally not rewritten."],
            "runtime_s": time.time() - t0}
