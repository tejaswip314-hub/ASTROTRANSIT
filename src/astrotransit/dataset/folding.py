"""Phase-folding and fixed-length binning for BLS-derived candidates.

Uses BLS-estimated period/epoch only (no KOI catalogue ephemerides).
No interpolation across long gaps or quarter boundaries: binning aggregates existing
observations; empty bins remain missing.
"""

from __future__ import annotations

import numpy as np

from astrotransit.dataset.models import DatasetConfig


def compute_phase(time_bkjd: np.ndarray, period_days: float, epoch_bkjd: float) -> np.ndarray:
    """Compute transit-centred phase in [-0.5, 0.5)."""
    if period_days <= 0:
        raise ValueError("period_days must be > 0")
    return ((time_bkjd - epoch_bkjd + 0.5 * period_days) % period_days) / period_days - 0.5


def compute_half_width_phase(
    period_days: float, duration_hours: float, cfg: DatasetConfig
) -> float:
    if period_days <= 0 or duration_hours <= 0:
        raise ValueError("period_days and duration_hours must be > 0")
    duration_days = duration_hours / 24.0
    half_width = cfg.phase_window_k_duration * duration_days / period_days
    return float(np.clip(half_width, cfg.min_half_phase, cfg.max_half_phase))


def bin_phase_folded(
    phase: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None,
    cfg: DatasetConfig,
    half_width_phase: float,
    duration_phase_half: float,
) -> dict[str, np.ndarray | float | int]:
    """Bin phase-folded observations into fixed-length sequence.

    Returns arrays of length n_bins. Empty bins are NaN for flux/flux_err and 0 for counts.
    Coverage mask is 1 for occupied bins, 0 for empty bins.
    """
    n_bins = cfg.n_bins
    edges = np.linspace(-half_width_phase, half_width_phase, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    in_window = (phase >= -half_width_phase) & (phase <= half_width_phase)
    phase_w = phase[in_window]
    flux_w = flux[in_window]
    err_w = flux_err[in_window] if flux_err is not None else None

    flux_bins = np.full(n_bins, np.nan, dtype=np.float32)
    err_bins = np.full(n_bins, np.nan, dtype=np.float32)
    counts = np.zeros(n_bins, dtype=np.int32)

    if len(phase_w) > 0:
        # digitize into bins; np.digitize returns 1..n_bins+1
        idx = np.digitize(phase_w, edges) - 1
        idx = np.clip(idx, 0, n_bins - 1)
        for b in range(n_bins):
            sel = idx == b
            c = int(np.sum(sel))
            counts[b] = c
            if c == 0:
                continue
            vals = flux_w[sel]
            finite = np.isfinite(vals)
            if not np.any(finite):
                continue
            if cfg.bin_aggregation == "median":
                flux_bins[b] = float(np.median(vals[finite]))
            else:
                flux_bins[b] = float(np.mean(vals[finite]))
            if err_w is not None:
                evals = err_w[sel]
                efinite = np.isfinite(evals) & (evals > 0)
                if np.any(efinite):
                    # conservative aggregate: sqrt(sum(err^2))/n for mean-like; median for median
                    err_bins[b] = float(np.median(evals[efinite]))

    occupied = counts > 0
    coverage_mask = occupied.astype(np.float32)
    if cfg.coverage_channel == "fraction":
        max_count = int(counts.max()) if counts.size else 0
        coverage_value = (counts / max_count).astype(np.float32) if max_count > 0 else coverage_mask
    else:
        max_count = int(counts.max()) if counts.size else 0
        coverage_value = (counts / max_count).astype(np.float32) if max_count > 0 else coverage_mask

    in_transit_bins = np.abs(centers) <= duration_phase_half
    in_transit_occupied = occupied & in_transit_bins
    # In-transit observation count: observations with |phase|<=duration_phase_half in window
    in_transit_obs = int(np.sum(np.abs(phase_w) <= duration_phase_half)) if len(phase_w) else 0

    return {
        "phase_centers": centers.astype(np.float32),
        "flux": flux_bins,
        "flux_err": err_bins,
        "counts": counts,
        "coverage_mask": coverage_mask,
        "coverage_value": coverage_value,
        "n_occupied_bins": int(np.sum(occupied)),
        "empty_bin_fraction": float(1.0 - np.mean(occupied)) if n_bins else 1.0,
        "n_window_observations": int(np.sum(in_window)),
        "n_in_transit_bins_occupied": int(np.sum(in_transit_occupied)),
        "n_in_transit_observations": in_transit_obs,
    }