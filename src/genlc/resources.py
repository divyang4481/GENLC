"""T-ENG04: shared resource guards and fingerprinted checkpoints.

Every resumable stage of the AUDIT06 -> DOC05 package uses ``FingerprintedCheckpoint``: each JSONL
record carries the SHA-256 fingerprint of the full simulation settings that produced it. A record
whose fingerprint differs from the current settings is never reused (AUDIT06 finding A06-07: the
G08D/G06FR2 checkpoints were keyed only by (concentration, k), so a changed time grid or field
would have silently reused stale results).

``ResourceGuard`` enforces a wall-clock deadline and a free-memory floor and reports the reason
as RESOURCE_LIMITED_TIME / RESOURCE_LIMITED_MEMORY instead of failing silently.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Iterator

import numpy as np

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None


def _canon(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _canon(obj[k]) for k in sorted(obj, key=str)}
    if isinstance(obj, (list, tuple)):
        return [_canon(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _canon(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return repr(f) if math.isfinite(f) else str(f)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def fingerprint(settings: dict[str, Any]) -> str:
    """Canonical SHA-256 of a settings dict (key order, numpy types and float repr normalized)."""
    blob = json.dumps(_canon(settings), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def available_mb() -> float:
    if psutil is None:
        return float("inf")
    return psutil.virtual_memory().available / 1024 ** 2


def rss_mb() -> float:
    if psutil is None:
        return float("nan")
    return psutil.Process().memory_info().rss / 1024 ** 2


class ResourceGuard:
    def __init__(self, max_runtime_s: float, min_free_mb: float):
        self.t0 = time.time()
        self.deadline = self.t0 + float(max_runtime_s)
        self.min_free_mb = float(min_free_mb)
        self.peak_rss_mb = rss_mb()

    def check(self) -> str | None:
        self.peak_rss_mb = max(self.peak_rss_mb, rss_mb()) if math.isfinite(rss_mb()) else self.peak_rss_mb
        if time.time() > self.deadline:
            return "RESOURCE_LIMITED_TIME"
        if available_mb() < self.min_free_mb:
            return "RESOURCE_LIMITED_MEMORY"
        return None

    def summary(self) -> dict[str, Any]:
        return {"elapsed_s": time.time() - self.t0, "peak_rss_mb": self.peak_rss_mb,
                "min_free_mb_guard": self.min_free_mb, "deadline_s": self.deadline - self.t0}


class FingerprintedCheckpoint:
    """Append-only JSONL checkpoint keyed by (key, settings fingerprint)."""

    def __init__(self, path: str | Path, settings: dict[str, Any]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fp = fingerprint(settings)
        self.settings = settings
        self.records: dict[str, dict[str, Any]] = {}
        self.n_stale = 0
        if self.path.exists():
            for ln in self.path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("_fp") == self.fp:
                    self.records[str(r["_key"])] = r
                else:
                    self.n_stale += 1

    def get(self, key: Any) -> dict[str, Any] | None:
        return self.records.get(str(key))

    def put(self, key: Any, rec: dict[str, Any]) -> dict[str, Any]:
        row = {"_key": str(key), "_fp": self.fp, **rec}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        self.records[str(key)] = row
        return row

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.records.values())

    def info(self) -> dict[str, Any]:
        return {"path": self.path.as_posix(), "fingerprint_sha256": self.fp, "n_valid": len(self.records),
                "n_stale_ignored": self.n_stale}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
