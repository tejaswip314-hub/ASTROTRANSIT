"""Segment-wise normalization (D-008: no cross-segment normalization)."""

from __future__ import annotations

import numpy as np


def normalize_segments(
    flux: np.ndarray,
    segment_id: np.ndarray,
    valid_mask: np.ndarray,
    method: str = "median_divide_minus_one",
) -> tuple[np.ndarray, dict[int, float]]:
    """Normalize flux independently within each segment.

    Only ``valid_mask`` points contribute to the segment median. Output is NaN for invalid
    points or segments where normalization is undefined.
    """
    x = np.asarray(flux, dtype=np.float64)
    seg = np.asarray(segment_id, dtype=np.int32)
    valid = np.asarray(valid_mask, dtype=bool)
    out = np.full_like(x, np.nan)
    medians: dict[int, float] = {}

    if method != "median_divide_minus_one":
        raise ValueError(f"unknown normalization method: {method!r}")

    for sid in sorted(set(int(s) for s in seg if s >= 0)):
        in_seg = seg == sid
        use = in_seg & valid & np.isfinite(x)
        if not np.any(use):
            medians[sid] = float("nan")
            continue
        median = float(np.median(x[use]))
        medians[sid] = median
        if not np.isfinite(median) or median == 0.0:
            continue
        target = in_seg & valid & np.isfinite(x)
        out[target] = (x[target] / median) - 1.0

    return out, medians
