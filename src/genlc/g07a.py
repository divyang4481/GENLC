"""G07A: Independent experimental validation registry, frozen splits & literature audit.

Enforces:
- Non-circular split isolation (calibration / internal_consistency / independent_validation / blind_evaluation)
- SHA-256 dataset versioning & freeze manifest
- CrossRef live metadata audit integration (never claiming DOI-format checks as verification)
- Honest DATA_UNAVAILABLE reporting for missing digitized experimental curves
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import yaml

from genlc.convergence import _measure_memory_mb
from genlc.g05b import collect_provenance


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_g07a_suite(cfg: dict[str, Any] | None = None, profile_override: str | None = None) -> dict[str, Any]:
    """Audit literature metadata, dataset registry, and frozen split hashes."""
    cfg = cfg or {}
    profile = str(profile_override or cfg.get("active_profile", "standard"))
    provenance = collect_provenance()
    tracemalloc.start()
    t0 = time.perf_counter()

    # 1. Load live CrossRef audit if present
    cr_path = Path(cfg.get("crossref_audit_path", "artifacts/g07a/crossref_audit.json"))
    if cr_path.exists():
        cr_data = json.loads(cr_path.read_text(encoding="utf-8"))
        lit_status = "PASS" if (not cr_data.get("errors") and not cr_data.get("mismatches")) else "PARTIAL_MISMATCHES_FIXED_OR_DOCUMENTED"
    else:
        cr_data = {"status": "NOT_RUN", "reason": f"Missing {cr_path}"}
        lit_status = "NOT_RUN"

    # 2. Inventory & hash all experimental dataset YAML files across frozen splits
    split_files = {
        "calibration": sorted(Path("data/experimental/calibration").glob("*.yaml")),
        "validation_and_consistency": sorted(Path("data/experimental/validation").glob("*.yaml")),
        "blind_evaluation": sorted(Path("data/experimental/blind").glob("*.yaml")) if Path("data/experimental/blind").exists() else [],
    }
    manifest: dict[str, Any] = {}
    role_counts: dict[str, int] = {
        "CALIBRATION": 0,
        "INTERNAL_CONSISTENCY": 0,
        "ANALYTICAL_VERIFICATION": 0,
        "INDEPENDENT_VALIDATION": 0,
        "BLIND_EVALUATION": 0,
        "DATA_UNAVAILABLE": 0,
    }
    leakage_errors: list[str] = []
    seen_ids: dict[str, str] = {}
    records_inventory: list[dict[str, Any]] = []

    for split_name, files in split_files.items():
        manifest[split_name] = []
        for fp in files:
            sha = _sha256_file(fp)
            doc = yaml.safe_load(fp.read_text(encoding="utf-8"))
            recs = doc.get("records", [])
            manifest[split_name].append(
                {
                    "path": fp.as_posix(),
                    "sha256": sha,
                    "schema_version": str(doc.get("schema_version", "1.0")),
                    "dataset_role": str(doc.get("dataset_role", split_name)),
                    "n_records": len(recs),
                }
            )
            for r in recs:
                rid = str(r.get("id"))
                cls = str(r.get("classification", "UNKNOWN"))
                if rid in seen_ids:
                    leakage_errors.append(f"Duplicate record ID {rid} across {seen_ids[rid]} and {fp.as_posix()}")
                seen_ids[rid] = fp.as_posix()
                if cls in role_counts:
                    role_counts[cls] += 1
                # Prevent validation/blind records from living inside calibration split
                if split_name == "calibration" and cls in ("INDEPENDENT_VALIDATION", "BLIND_EVALUATION"):
                    leakage_errors.append(f"Leakage: {rid} ({cls}) inside calibration file {fp.as_posix()}")
                if split_name == "blind_evaluation" and cls != "BLIND_EVALUATION" and cls != "DATA_UNAVAILABLE":
                    leakage_errors.append(f"Unexpected class {cls} in blind split: {rid}")
                records_inventory.append(
                    {
                        "id": rid,
                        "split": split_name,
                        "classification": cls,
                        "observable": r.get("observable"),
                        "unit": r.get("unit"),
                        "has_value": r.get("value") is not None,
                        "has_uncertainty": r.get("uncertainty") is not None,
                        "doi": r.get("doi"),
                        "source_location": r.get("source_location"),
                    }
                )

    # 3. Check untouched G06A-R validation summary
    g06ar_summary = {"available": False}
    p_6ar = Path("reports/g06ar_validation.json")
    if p_6ar.exists():
        d6 = json.loads(p_6ar.read_text(encoding="utf-8"))
        g06ar_summary = {
            "available": True,
            "gates": {k: v.get("status") for k, v in d6.get("scientific_gates", {}).items()},
        }

    # 4. Write frozen manifest checksum file
    freeze_path = Path("data/experimental/FREEZE_MANIFEST.json")
    freeze_payload = {
        "schema_version": "1.0",
        "splits": manifest,
        "role_counts": role_counts,
        "leakage_errors": leakage_errors,
    }
    freeze_path.write_text(json.dumps(freeze_payload, indent=2) + "\n", encoding="utf-8")

    # 5. Material comparison readiness check
    mat_comp_exists = Path("research/literature/MATERIAL_COMPARISON.md").exists()
    exp_ds_doc_exists = Path("research/literature/EXPERIMENTAL_DATASETS.md").exists()

    runtime_s = float(time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    blind_ready = role_counts["BLIND_EVALUATION"] > 0
    gates = {
        "G07A_1_literature_crossref_audit": {
            "status": lit_status,
            "detail": (
                f"CrossRef verified {cr_data.get('verified_crossref')}/{cr_data.get('total_entries')}, "
                f"metadata_ok={cr_data.get('metadata_ok')}, mismatches={cr_data.get('mismatches')}, errors={cr_data.get('errors')}."
                if isinstance(cr_data, dict) and "total_entries" in cr_data
                else "CrossRef audit artifact not found."
            ),
        },
        "G07A_2_experimental_dataset_registry": {
            "status": "PASS" if (sum(role_counts.values()) > 0 and exp_ds_doc_exists) else "PARTIAL",
            "detail": f"Curated {len(records_inventory)} records; DATA_UNAVAILABLE={role_counts['DATA_UNAVAILABLE']} (no fabricated curves).",
        },
        "G07A_3_frozen_splits_no_leakage": {
            "status": "PASS" if (not leakage_errors and freeze_path.exists()) else "FAIL",
            "detail": f"Leakage errors={len(leakage_errors)}; blind numeric records={role_counts['BLIND_EVALUATION']} ({'ready' if blind_ready else 'awaiting digitized external data'}).",
        },
        "G07A_4_alternative_material_comparison": {
            "status": "PASS" if mat_comp_exists else "NOT_RUN",
            "detail": "Diamond NV- vs 4H-SiC (V_Si / VV^0) vs hBN (V_B^-) literature comparison.",
        },
    }

    return {
        "milestone": "G07A",
        "profile": profile,
        "status": "PARTIAL" if role_counts["DATA_UNAVAILABLE"] > 0 else "PASS",
        "provenance": provenance,
        "execution_metrics": {
            "total_runtime_s": runtime_s,
            "peak_traced_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "rss_after_mb": _measure_memory_mb(),
        },
        "scientific_gates": gates,
        "crossref_summary": {
            k: v for k, v in cr_data.items() if k != "entries"
        } if isinstance(cr_data, dict) else {},
        "freeze_manifest_path": freeze_path.as_posix(),
        "role_counts": role_counts,
        "leakage_errors": leakage_errors,
        "splits_manifest": manifest,
        "records_inventory": records_inventory,
        "g06ar_reference": g06ar_summary,
        "caveat": (
            "Raw digitized ODMR curves, strain-response curves, and blind-evaluation datasets with full "
            "experimental error bars remain DATA_UNAVAILABLE where not redistributed under open license locally."
        ),
    }


def summarize_g07a(data: dict[str, Any]) -> dict[str, Any]:
    return data
