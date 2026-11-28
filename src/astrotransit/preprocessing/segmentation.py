"""Observing segment identification (D-008).

Segments are split at large time gaps. Each segment is processed independently;
results may be combined later without interpolation across gaps or cross-segment smoothing.
"""

from __future__ import annotations

import numpy as np

from astrotransit.preprocessing.models import PreprocessingConfig


def identify_segments(
    time_bkjd: np.ndarray,
    config: PreprocessingConfig,
    quarter: np.ndarray | None = None,
) -> np.ndarray:
    """Assign a segment ID to each cadence based on time gaps and quarter boundaries.

    Quarter boundaries are always respected: a change in quarter starts a new segment even
    if the time gap is smaller than ``segment_gap_days``. Segments are processed independently
    downstream (D-008).

    Returns an int array of length n where -1 means no valid segment assignment
    (e.g. non-finite time). Segment IDs are contiguous starting at 0 in time order.
    """
    t = np.asarray(time_bkjd, dtype=np.float64)
    seg = np.full(t.shape, -1, dtype=np.int32)
    finite = np.isfinite(t)
    idx = np.where(finite)[0]
    if len(idx) == 0:
        return seg

    q = None
    if quarter is not None:
        q = np.asarray(quarter)

    # Split where gap exceeds threshold OR quarter changes.
    gaps = np.diff(t[idx])
    gap_breaks = gaps > float(config.segment_gap_days)
    quarter_breaks = np.zeros(len(idx) - 1, dtype=bool)
    if q is not None:
        q_idx = q[idx]
        # Treat any quarter change (including to/from unknown) as a boundary.
        quarter_breaks = q_idx[1:] != q_idx[:-1]
    breaks = np.where(gap_breaks | quarter_breaks)[0]
    # breaks are indices in idx array; break after idx[b]
    start = 0
    seg_id = 0
    for b in list(breaks) + [len(idx) - 1]:
        seg[idx[start : b + 1]] = seg_id
        seg_id += 1
        start = b + 1

    # Remove undersized segments
    for sid in range(seg_id):
        mask = seg == sid
        if int(mask.sum()) < int(config.min_segment_samples):
            seg[mask] = -1

    # Re-number contiguously
    remaining = sorted(set(int(x) for x in seg if x >= 0))
    remap = {old: new for new, old in enumerate(remaining)}
    out = np.full_like(seg, -1)
    for old, new in remap.items():
        out[seg == old] = new
    return out
