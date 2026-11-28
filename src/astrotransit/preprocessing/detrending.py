"""Conservative robust low-frequency detrending (D-007).

Detrending is applied independently per observing segment. No catalogue-guided
transit masking is used. The default rolling-median baseline is intended to be
conservative and transit-preserving, but it is not claimed scientifically optimal
without experimental assessment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from astrotransit.preprocessing.models import PreprocessingConfig


def detrend_segments(
    flux: np.ndarray,
    segment_id: np.ndarray,
    valid_mask: np.ndarray,
    config: PreprocessingConfig,
) -> tuple[np.ndarray, np.ndarray, dict[int, dict[str, float]]]:
    """Remove low-frequency trend per segment.

    Returns (detrended_flux, trend, per_segment_report). Both outputs have NaN where
    input is invalid or trend cannot be estimated.
    """
    x = np.asarray(flux, dtype=np.float64)
    seg = np.asarray(segment_id, dtype=np.int32)
    valid = np.asarray(valid_mask, dtype=bool)
    out = np.full_like(x, np.nan)
    trend = np.full_like(x, np.nan)
    reports: dict[int, dict[str, float]] = {}

    method = config.detrend_method
    if method != "rolling_median":
        raise ValueError(f"unknown detrend_method: {method!r}")

    window = int(config.detrend_window_cadences)
    if window < 3:
        raise ValueError("detrend_window_cadences must be >= 3")
    if window % 2 == 0:
        window += 1
    min_periods = max(3, int(config.detrend_min_window_cadences))

    edge_mode = str(config.detrend_edge_mode)
    if edge_mode not in {"nearest", "bfill_ffill", "reflect"}:
        raise ValueError(f"unknown detrend_edge_mode: {edge_mode!r}")
    # reflect is not implemented as true signal reflection to avoid inventing NaN-filled edges;
    # reconcile by using nearest within-segment baseline fill and reporting explicitly.
    effective_edge_mode = (
        "nearest" if edge_mode in {"nearest", "bfill_ffill", "reflect"} else edge_mode
    )

    for sid in sorted(set(int(s) for s in seg if s >= 0)):
        in_seg = seg == sid
        idx = np.where(in_seg)[0]
        seg_valid = valid[in_seg]
        seg_x = np.where(seg_valid & np.isfinite(x[in_seg]), x[in_seg], np.nan)
        series = pd.Series(seg_x, dtype="float64")
        baseline = series.rolling(window=window, center=True, min_periods=min_periods).median()

        # Edge handling within segment only. No cross-segment fill.
        if effective_edge_mode == "nearest":
            baseline = baseline.bfill().ffill()
        baseline_arr = baseline.to_numpy(dtype=np.float64)

        good = seg_valid & np.isfinite(seg_x) & np.isfinite(baseline_arr)
        out[idx[good]] = seg_x[good] - baseline_arr[good]
        trend[idx[good]] = baseline_arr[good]
        reports[sid] = {
            "window_cadences": float(window),
            "min_periods": float(min_periods),
            "edge_mode_requested": edge_mode,
            "edge_mode_effective": effective_edge_mode,
            "n_trend_estimated": float(np.isfinite(baseline_arr[seg_valid]).sum()),
            "n_segment_valid": float(seg_valid.sum()),
        }

    return out, trend, reports
