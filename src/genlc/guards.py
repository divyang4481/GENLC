"""Scientific-rule guards shared by the AUDIT06 -> DOC05 stages."""
from __future__ import annotations

from typing import Any

FORBIDDEN_PARAMETER_KEYS = ("g_tensor", "delta_g", "gtensor")


def assert_no_gtensor(params: Any, path: str = "params") -> None:
    """Raise if a parameter tree tries to feed the unvalidated S=1 GIPAW g-tensor into a model.

    The GIPAW Delta-g for the NV- triplet (G06H) is NOT_PHYSICALLY_VALIDATED; the free-electron
    g = 2.0028 (EXTERNAL) is the only admissible electron g in predictive stages.
    """
    if isinstance(params, dict):
        for k, v in params.items():
            if any(f in str(k).lower() for f in FORBIDDEN_PARAMETER_KEYS):
                raise ValueError(f"{path}.{k}: the unvalidated GIPAW g-tensor may not be used as a predictive parameter")
            assert_no_gtensor(v, f"{path}.{k}")
    elif isinstance(params, (list, tuple)):
        for i, v in enumerate(params):
            assert_no_gtensor(v, f"{path}[{i}]")
