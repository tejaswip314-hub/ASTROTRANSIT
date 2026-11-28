"""Quality-flag handling for Kepler light curves.

Supports both QUALITY and SAP_QUALITY. Filtering is configurable and explicitly reported.
This module does not claim any policy is scientifically optimal.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from astrotransit.preprocessing.models import PreprocessingConfig


def quality_mask(
    quality: np.ndarray, config: PreprocessingConfig
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return boolean keep mask and a report for quality filtering.

    Policies:
    - ``zero``: keep only cadences where quality == 0.
    - ``ignore_bits``: keep cadences where (quality & ~ignore_mask) == 0.
    """
    q = np.asarray(quality, dtype=np.int64)
    ignore_mask = np.int64(0)
    for bit in config.quality_ignore_bits:
        ignore_mask |= np.int64(int(bit))

    if config.quality_policy == "zero":
        keep = q == 0
    elif config.quality_policy == "ignore_bits":
        keep = (q & ~ignore_mask) == 0
    else:
        raise ValueError(f"unknown quality_policy: {config.quality_policy!r}")

    unique, counts = np.unique(q, return_counts=True)
    top = sorted(
        ((int(u), int(c)) for u, c in zip(unique, counts, strict=False)),
        key=lambda x: x[1],
        reverse=True,
    )
    report = {
        "policy": config.quality_policy,
        "ignore_bits": [int(b) for b in config.quality_ignore_bits],
        "ignore_mask": int(ignore_mask),
        "n_input": int(len(q)),
        "n_keep": int(keep.sum()),
        "n_reject": int((~keep).sum()),
        "unique_quality_values": int(len(unique)),
        "top_quality_values": top[:20],
        "rejected_quality_counts": {
            str(int(u)): int(c)
            for u, c in zip(unique, counts, strict=False)
            if not bool(
                ((np.int64(u) & ~ignore_mask) == 0)
                if config.quality_policy == "ignore_bits"
                else (int(u) == 0)
            )
        },
    }
    return keep, report
