"""Candidate-to-tensor extraction using BLS-estimated ephemerides only."""

from __future__ import annotations

import hashlib
from typing import Any
from typing import Any as _Any

import numpy as np

from astrotransit.dataset.folding import bin_phase_folded, compute_half_width_phase, compute_phase
from astrotransit.dataset.models import DatasetConfig, ExtractionResult
from astrotransit.search.models import BLSCandidate


def _sample_id(
    kepid: int | None,
    candidate_id: str,
    cfg: DatasetConfig,
    *,
    source_sha256: str | None = None,
    period_days: float | None = None,
    epoch_bkjd: float | None = None,
    duration_hours: float | None = None,
) -> str:
    raw = "|".join(
        [
            str(kepid),
            str(candidate_id),
            str(source_sha256 or ""),
            "" if period_days is None else f"{float(period_days):.12f}",
            "" if epoch_bkjd is None else f"{float(epoch_bkjd):.12f}",
            "" if duration_hours is None else f"{float(duration_hours):.12f}",
            str(cfg.n_bins),
            str(cfg.representation),
            str(cfg.phase_window_k_duration),
        ]
    )
    h = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    kep = f"kep{int(kepid):09d}" if kepid is not None else "kepunknown"
    return f"ds-{kep}-{h}"


def build_tensor(
    flux_bins: np.ndarray, coverage_value: np.ndarray, cfg: DatasetConfig
) -> np.ndarray:
    """Build model input tensor.

    Flux NaNs (empty bins) are filled with 0.0 ONLY in the tensor output and only where
    coverage is 0; coverage mask/channel preserves missingness. This is explicit, not silent.
    """
    flux = np.asarray(flux_bins, dtype=np.float32).copy()
    empty = ~np.isfinite(flux)
    flux[empty] = 0.0  # explicit fill; coverage mask indicates missing
    flux = flux.reshape(-1, 1)
    if cfg.representation == "flux_plus_coverage":
        cov = np.asarray(coverage_value, dtype=np.float32).reshape(-1, 1)
        return np.concatenate([flux, cov], axis=1).astype(np.float32)
    return flux.astype(np.float32)


def extract_candidate(
    candidate: BLSCandidate,
    preprocessed: _Any,
    cfg: DatasetConfig,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> ExtractionResult:
    kepid = preprocessed.kepid
    if kepid is None:
        return ExtractionResult(
            sample_id=_sample_id(None, candidate.candidate_id, cfg, source_sha256=preprocessed.source_sha256, period_days=float(getattr(candidate,"period_days",float("nan"))), epoch_bkjd=float(getattr(candidate,"epoch_bkjd",float("nan"))), duration_hours=float(getattr(candidate,"duration_hours",float("nan")))),  # noqa: E501
            candidate_id=candidate.candidate_id,
            kepid=None,
            status="failed",
            exclusion_reason="missing_kepid",
            tensor=None,
            coverage_mask=None,
            bin_counts=None,
        )

    # BLS-derived alignment only
    period = float(candidate.period_days)
    epoch = float(candidate.epoch_bkjd)
    duration_h = float(candidate.duration_hours)
    if not (np.isfinite(period) and np.isfinite(epoch) and np.isfinite(duration_h)):
        return ExtractionResult(
            sample_id=_sample_id(kepid, candidate.candidate_id, cfg, source_sha256=preprocessed.source_sha256, period_days=float(candidate.period_days), epoch_bkjd=float(candidate.epoch_bkjd), duration_hours=float(candidate.duration_hours)),  # noqa: E501
            candidate_id=candidate.candidate_id,
            kepid=kepid,
            status="failed",
            exclusion_reason="non_finite_bls_parameters",
            tensor=None,
            coverage_mask=None,
            bin_counts=None,
        )
    if period <= 0 or duration_h <= 0:
        return ExtractionResult(
            sample_id=_sample_id(kepid, candidate.candidate_id, cfg, source_sha256=preprocessed.source_sha256, period_days=float(candidate.period_days), epoch_bkjd=float(candidate.epoch_bkjd), duration_hours=float(candidate.duration_hours)),  # noqa: E501
            candidate_id=candidate.candidate_id,
            kepid=kepid,
            status="failed",
            exclusion_reason="invalid_bls_parameters",
            tensor=None,
            coverage_mask=None,
            bin_counts=None,
        )

    time = np.asarray(preprocessed.combined_time_bkjd, dtype=np.float64)
    flux = np.asarray(preprocessed.combined_flux, dtype=np.float64)
    ferr = np.asarray(preprocessed.combined_flux_err, dtype=np.float64)
    seg = np.asarray(preprocessed.combined_segment_id)
    qtr = np.asarray(preprocessed.combined_quarter)

    finite = np.isfinite(time) & np.isfinite(flux)
    time, flux, ferr, seg, qtr = time[finite], flux[finite], ferr[finite], seg[finite], qtr[finite]
    if len(time) < cfg.min_observations:
        return ExtractionResult(
            sample_id=_sample_id(kepid, candidate.candidate_id, cfg, source_sha256=preprocessed.source_sha256, period_days=float(candidate.period_days), epoch_bkjd=float(candidate.epoch_bkjd), duration_hours=float(candidate.duration_hours)),  # noqa: E501
            candidate_id=candidate.candidate_id,
            kepid=kepid,
            status="excluded",
            exclusion_reason="insufficient_observations",
            tensor=None,
            coverage_mask=None,
            bin_counts=None,
            metadata={"n_observations": int(len(time))},
        )

    try:
        half_width_phase = compute_half_width_phase(period, duration_h, cfg)
        duration_phase_half = (duration_h / 24.0) / (2.0 * period)
        phase = compute_phase(time, period, epoch)
    except Exception as exc:
        return ExtractionResult(
            sample_id=_sample_id(kepid, candidate.candidate_id, cfg, source_sha256=preprocessed.source_sha256, period_days=float(candidate.period_days), epoch_bkjd=float(candidate.epoch_bkjd), duration_hours=float(candidate.duration_hours)),  # noqa: E501
            candidate_id=candidate.candidate_id,
            kepid=kepid,
            status="failed",
            exclusion_reason=f"phase_computation_failed:{exc}",
            tensor=None,
            coverage_mask=None,
            bin_counts=None,
        )

    binned = bin_phase_folded(phase, flux, ferr, cfg, half_width_phase, duration_phase_half)
    n_transits = candidate.n_transits_observed
    if n_transits is None:
        # conservative fallback: count unique transit cycles with in-transit observations
        in_t = np.abs(phase) <= duration_phase_half
        if np.any(in_t):
            cycles = np.floor((time[in_t] - epoch) / period + 0.5).astype(int)
            n_transits = int(len(np.unique(cycles)))
        else:
            n_transits = 0

    reasons: list[str] = []
    if n_transits < cfg.min_observed_transits:
        reasons.append("insufficient_transits")
    if int(binned["n_in_transit_observations"]) < cfg.min_in_transit_points:
        reasons.append("insufficient_in_transit_observations")
    if int(binned["n_occupied_bins"]) < cfg.min_occupied_bins:
        reasons.append("insufficient_occupied_bins")
    if float(binned["empty_bin_fraction"]) > cfg.max_empty_bin_fraction:
        reasons.append("excessive_empty_bin_fraction")
    if int(binned["n_in_transit_bins_occupied"]) < cfg.min_in_transit_bins:
        reasons.append("insufficient_in_transit_bins")

    tensor = build_tensor(binned["flux"], binned["coverage_value"], cfg)
    # NaN/Inf check on final tensor: flux was filled where empty, coverage is finite.
    if not np.all(np.isfinite(tensor)):
        reasons.append("tensor_non_finite")

    status = "ok" if not reasons else "excluded"
    exclusion_reason = ";".join(reasons) if reasons else None

    meta = {
        "sample_id": _sample_id(kepid, candidate.candidate_id, cfg, source_sha256=preprocessed.source_sha256, period_days=float(candidate.period_days), epoch_bkjd=float(candidate.epoch_bkjd), duration_hours=float(candidate.duration_hours)),  # noqa: E501
        "candidate_id": candidate.candidate_id,
        "kepid": int(kepid),
        "bls_period_days": period,
        "bls_epoch_bkjd": epoch,
        "bls_duration_hours": duration_h,
        "n_transits_observed": int(n_transits) if n_transits is not None else None,
        "n_points_in_transit_bls": candidate.n_points_in_transit,
        "n_window_observations": int(binned["n_window_observations"]),
        "n_in_transit_observations": int(binned["n_in_transit_observations"]),
        "n_occupied_bins": int(binned["n_occupied_bins"]),
        "n_in_transit_bins_occupied": int(binned["n_in_transit_bins_occupied"]),
        "empty_bin_fraction": float(binned["empty_bin_fraction"]),
        "half_width_phase": float(half_width_phase),
        "duration_phase_half": float(duration_phase_half),
        "n_bins": int(cfg.n_bins),
        "representation": cfg.representation,
        "empty_bin_fill_strategy": "nan_in_raw_flux_zero_in_tensor_with_coverage_mask",
        "source_fits_path": str(preprocessed.source_path) if getattr(preprocessed, "source_path", None) else None,  # noqa: E501
        "source_fits_sha256": getattr(preprocessed, "source_sha256", None),
        "source_fits_sha256s": (getattr(preprocessed, "summary", {}) or {}).get("source_fits_sha256s", [getattr(preprocessed, "source_sha256", None)] if getattr(preprocessed, "source_sha256", None) else []),  # noqa: E501
        "preprocessing_quarter_header": getattr(preprocessed, "quarter_header", None),
        "discovery_mode": (getattr(preprocessed, "summary", {}) or {}).get("discovery_mode", "single_source"),  # noqa: E501
    }
    if extra_metadata:
        meta.update(extra_metadata)

    return ExtractionResult(
        sample_id=_sample_id(kepid, candidate.candidate_id, cfg, source_sha256=preprocessed.source_sha256, period_days=float(candidate.period_days), epoch_bkjd=float(candidate.epoch_bkjd), duration_hours=float(candidate.duration_hours)),  # noqa: E501
        candidate_id=candidate.candidate_id,
        kepid=int(kepid),
        status=status,
        exclusion_reason=exclusion_reason,
        tensor=tensor if status == "ok" else None,
        coverage_mask=np.asarray(binned["coverage_mask"], dtype=np.float32),
        bin_counts=np.asarray(binned["counts"], dtype=np.int32),
        metadata=meta,
    )
