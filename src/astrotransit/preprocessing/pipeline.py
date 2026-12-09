"""End-to-end light-curve preprocessing pipeline.

Implements D-007/D-008: conservative transit-preserving detrending, independent
segment processing, and combination of valid timestamped observations without
cross-segment smoothing or long-gap interpolation. No KOI catalogue ephemerides
are used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from astrotransit.config import load_config
from astrotransit.data.fits_reader import read_lightcurve, sha256_file
from astrotransit.preprocessing.detrending import detrend_segments
from astrotransit.preprocessing.models import (
    PreprocessingConfig,
    PreprocessingResult,
    SegmentMetadata,
)
from astrotransit.preprocessing.normalization import normalize_segments
from astrotransit.preprocessing.quality import quality_mask
from astrotransit.preprocessing.segmentation import identify_segments


def load_preprocessing_config(name_or_path: str | Path = "preprocessing") -> PreprocessingConfig:
    """Load preprocessing config from config/ or an explicit path."""
    if isinstance(name_or_path, PreprocessingConfig):
        return name_or_path
    if isinstance(name_or_path, Path) or (
        isinstance(name_or_path, str)
        and (
            name_or_path.endswith((".yaml", ".yml"))
            or "/" in name_or_path
            or "\\" in name_or_path
        )
    ):
        from astrotransit.config import load_yaml

        raw = load_yaml(Path(name_or_path))
    else:
        raw = load_config(str(name_or_path))

    p = raw.get("preprocessing", raw)
    return PreprocessingConfig(
        flux_column=str(p.get("flux_column", PreprocessingConfig.flux_column)),
        flux_err_column=str(p.get("flux_err_column", PreprocessingConfig.flux_err_column)),
        quality_column_preference=tuple(
            p.get("quality_column_preference", PreprocessingConfig.quality_column_preference)
        ),
        quality_policy=str(p.get("quality_policy", PreprocessingConfig.quality_policy)),
        quality_ignore_bits=tuple(int(b) for b in p.get("quality_ignore_bits", ())),
        segment_gap_days=float(p.get("segment_gap_days", PreprocessingConfig.segment_gap_days)),
        min_segment_samples=int(
            p.get("min_segment_samples", PreprocessingConfig.min_segment_samples)
        ),
        normalization_method=str(
            p.get("normalization_method", PreprocessingConfig.normalization_method)
        ),
        detrend_method=str(p.get("detrend_method", PreprocessingConfig.detrend_method)),
        detrend_window_cadences=int(
            p.get("detrend_window_cadences", PreprocessingConfig.detrend_window_cadences)
        ),
        detrend_min_window_cadences=int(
            p.get("detrend_min_window_cadences", PreprocessingConfig.detrend_min_window_cadences)
        ),
        detrend_edge_mode=str(p.get("detrend_edge_mode", PreprocessingConfig.detrend_edge_mode)),
        max_interpolation_gap_days=float(
            p.get("max_interpolation_gap_days", PreprocessingConfig.max_interpolation_gap_days)
        ),
        random_seed=int(p.get("random_seed", PreprocessingConfig.random_seed)),
    )


def _reason_counts(reasons: np.ndarray) -> dict[str, int]:
    vals, counts = np.unique(reasons[reasons != ""], return_counts=True)
    return {str(v): int(c) for v, c in zip(vals, counts, strict=False)}


def preprocess_lightcurve_file(
    path: str | Path,
    config: PreprocessingConfig | str | Path | None = None,
    *,
    expected_kepid: int | None = None,
) -> PreprocessingResult:
    """Preprocess a Kepler light-curve FITS file.

    If expected_kepid is provided, target identity is validated before preprocessing.
    """
    cfg = (
        config
        if isinstance(config, PreprocessingConfig)
        else load_preprocessing_config(config or "preprocessing")
    )
    lc = read_lightcurve(path, expected_kepid=expected_kepid)
    return preprocess_lightcurve(lc.path, lc, cfg, expected_kepid=expected_kepid)


def preprocess_lightcurve(
    source_path: str | Path,
    lc: Any,
    config: PreprocessingConfig,
    *,
    expected_kepid: int | None = None,
) -> PreprocessingResult:
    """Preprocess a loaded LightCurveData object.

    ``lc`` is expected to have attributes produced by ``read_lightcurve``.
    If expected_kepid is provided, lc.kepid must match before processing.
    """
    path = Path(source_path)
    identity_validation = {
        "mode": "inspection_only",
        "validated": False,
        "expected_kepid": None,
        "observed_kepid": getattr(lc, "kepid", None),
        "status": "not_validated",
    }
    if expected_kepid is not None:
        from astrotransit.data.fits_reader import FitsTargetIdentityError

        expected = int(expected_kepid)
        actual = getattr(lc, "kepid", None)
        if actual is None:
            raise FitsTargetIdentityError(
                f"FITS target identity missing for {path}: expected KEPID {expected}",
                status="missing_kepid_header",
                detail={"expected_kepid": expected, "actual_kepid": actual, "path": str(path)},
            )
        if int(actual) != expected:
            raise FitsTargetIdentityError(
                (
                    f"FITS target identity mismatch for {path}: "
                    f"expected KEPID {expected}, got {int(actual)}"
                ),
                status="mismatch",
                detail={"expected_kepid": expected, "actual_kepid": int(actual), "path": str(path)},
            )
        identity_validation = {
            "mode": "target_validated",
            "validated": True,
            "expected_kepid": expected,
            "observed_kepid": int(actual),
            "status": "match",
        }
    source_sha256 = sha256_file(path)
    n = int(lc.n_rows)
    time = np.asarray(lc.time_bkjd, dtype=np.float64)
    raw_flux = np.asarray(lc.pdcsap_flux, dtype=np.float64)
    raw_flux_err = np.asarray(lc.pdcsap_flux_err, dtype=np.float64)
    quality = np.asarray(lc.quality, dtype=np.int64)
    cadenceno = None if lc.cadenceno is None else np.asarray(lc.cadenceno)
    q_attr = getattr(lc, "quarter", None)
    if isinstance(q_attr, (np.ndarray, list, tuple)):
        quarter_arr = np.asarray(q_attr, dtype=np.int32)
        if quarter_arr.shape[0] != n:
            raise ValueError("quarter array length must match n_rows")
    else:
        per_cadence = getattr(lc, "quarter_arr", None)
        if per_cadence is not None:
            quarter_arr = np.asarray(per_cadence, dtype=np.int32)
            if quarter_arr.shape[0] != n:
                raise ValueError("quarter_arr length must match n_rows")
        else:
            quarter_arr = np.full(n, int(q_attr) if q_attr is not None else -1, dtype=np.int32)

    exclusion_reason = np.array([""] * n, dtype=object)
    is_valid = np.ones(n, dtype=bool)

    # 1) Finite time
    bad_time = ~np.isfinite(time)
    is_valid &= ~bad_time
    exclusion_reason[bad_time & (exclusion_reason == "")] = "non_finite_time"

    # 2) Finite/invalid flux
    bad_flux = ~np.isfinite(raw_flux)
    is_valid &= ~bad_flux
    exclusion_reason[bad_flux & (exclusion_reason == "")] = "non_finite_flux"

    # 3) Quality filtering
    q_keep, quality_report = quality_mask(quality, config)
    bad_quality = ~q_keep
    newly_bad_quality = bad_quality & (exclusion_reason == "")
    exclusion_reason[newly_bad_quality] = "quality_flag"
    is_valid &= q_keep

    # 4) Segment identification (D-008)
    seg_all = identify_segments(time, config, quarter=quarter_arr)
    bad_seg = seg_all < 0
    newly_bad_seg = bad_seg & (exclusion_reason == "")
    # Distinguish undersized/gap-unassigned from time issues
    newly_bad_seg = newly_bad_seg & np.isfinite(time)
    exclusion_reason[newly_bad_seg] = "segment_unassigned_or_undersized"
    is_valid &= seg_all >= 0

    # 5) Segment-wise normalization (independent per segment)
    norm_flux, medians = normalize_segments(
        raw_flux, seg_all, is_valid, config.normalization_method
    )
    # Scale flux uncertainties by the same segment median so normalized/detrended
    # flux and flux_err remain in consistent units for downstream weighting/SNR.
    norm_flux_err = np.full_like(raw_flux_err, np.nan)
    for sid, median in medians.items():
        if not np.isfinite(median) or median == 0.0:
            continue
        in_seg = seg_all == int(sid)
        target = in_seg & is_valid & np.isfinite(raw_flux_err) & np.isfinite(norm_flux)
        norm_flux_err[target] = raw_flux_err[target] / abs(float(median))

    bad_norm = is_valid & ~np.isfinite(norm_flux)
    exclusion_reason[bad_norm & (exclusion_reason == "")] = "normalization_failed"
    is_valid &= np.isfinite(norm_flux) | ~is_valid

    # 6) Conservative detrending (independent per segment, D-007)
    detrended, trend, detrend_reports = detrend_segments(norm_flux, seg_all, is_valid, config)
    bad_detrend = is_valid & ~np.isfinite(detrended)
    exclusion_reason[bad_detrend & (exclusion_reason == "")] = "detrend_failed"
    is_valid &= np.isfinite(detrended) | ~is_valid

    # Final valid mask requires processed value
    final_valid = is_valid & np.isfinite(detrended) & (seg_all >= 0)
    # ensure exclusion reason for anything not final_valid
    for i in np.where(~final_valid & (exclusion_reason == ""))[0]:
        exclusion_reason[i] = "excluded"

    # Segment metadata
    segments: list[SegmentMetadata] = []
    for sid in sorted(set(int(s) for s in seg_all if s >= 0)):
        in_seg = seg_all == sid
        seg_valid = final_valid & in_seg
        seg_reasons = _reason_counts(exclusion_reason[in_seg & ~final_valid])
        t_seg = time[in_seg & np.isfinite(time)]
        seg_quarters = quarter_arr[in_seg]
        uniq_q = sorted(set(int(q) for q in seg_quarters.tolist()))
        seg_quarter = uniq_q[0] if len(uniq_q) == 1 else None
        segments.append(
            SegmentMetadata(
                segment_id=int(sid),
                quarter=seg_quarter,
                start_index=int(np.where(in_seg)[0][0]),
                end_index=int(np.where(in_seg)[0][-1]) + 1,
                n_input=int(in_seg.sum()),
                n_retained=int(seg_valid.sum()),
                n_rejected=int(in_seg.sum() - seg_valid.sum()),
                time_start_bkjd=float(np.min(t_seg)) if len(t_seg) else None,
                time_end_bkjd=float(np.max(t_seg)) if len(t_seg) else None,
                rejection_reasons=seg_reasons,
            )
        )

    # Combined valid observations in time order, no interpolation
    order = np.argsort(time, kind="mergesort")
    comb_mask = final_valid[order]
    comb_idx = order[comb_mask]
    combined_time = time[comb_idx]
    combined_flux = detrended[comb_idx]
    combined_flux_err = norm_flux_err[comb_idx]
    combined_seg = seg_all[comb_idx]
    combined_quality = quality[comb_idx]
    combined_quarter = quarter_arr[comb_idx]
    combined_cadenceno = None if cadenceno is None else cadenceno[comb_idx]

    summary: dict[str, Any] = {
        "n_input": n,
        "n_retained": int(final_valid.sum()),
        "n_rejected": int((~final_valid).sum()),
        "rejection_reasons": _reason_counts(exclusion_reason),
        "quality_report": quality_report,
        "segment_medians": {str(k): v for k, v in medians.items()},
        "detrend_reports": {str(k): v for k, v in detrend_reports.items()},
        "combined_span_days": (
            float(combined_time[-1] - combined_time[0]) if len(combined_time) > 1 else 0.0
        ),
        "config_not_scientifically_optimal": True,
        "target_identity_validation": identity_validation,
    }

    return PreprocessingResult(
        source_path=path,
        source_sha256=source_sha256,
        kepid=lc.kepid,
        quarter_header=lc.quarter,
        config=config,
        time_bkjd=time,
        raw_flux=raw_flux,
        raw_flux_err=raw_flux_err,
        quality=quality,
        quality_column=lc.quality_column,
        cadenceno=cadenceno,
        quarter=quarter_arr,
        segment_id=seg_all,
        is_valid=final_valid,
        exclusion_reason=exclusion_reason,
        normalized_flux=norm_flux,
        detrended_flux=detrended,
        combined_time_bkjd=combined_time,
        combined_flux=combined_flux,
        combined_flux_err=combined_flux_err,
        combined_segment_id=combined_seg,
        combined_quality=combined_quality,
        combined_quarter=combined_quarter,
        combined_cadenceno=combined_cadenceno,
        segments=segments,
        summary=summary,
    )


def save_preprocessing_result(
    result: PreprocessingResult, output_dir: str | Path
) -> dict[str, Path]:
    """Save processed arrays and metadata. Does not modify raw data."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = result.source_path.stem
    npz_path = out / f"{stem}_preprocessed.npz"
    meta_path = out / f"{stem}_preprocessing.json"

    np.savez_compressed(
        npz_path,
        time_bkjd=result.time_bkjd,
        raw_flux=result.raw_flux,
        raw_flux_err=result.raw_flux_err,
        quality=result.quality,
        quarter=result.quarter,
        segment_id=result.segment_id,
        is_valid=result.is_valid,
        exclusion_reason=result.exclusion_reason.astype("U64"),
        normalized_flux=result.normalized_flux,
        detrended_flux=result.detrended_flux,
        combined_time_bkjd=result.combined_time_bkjd,
        combined_flux=result.combined_flux,
        combined_flux_err=result.combined_flux_err,
        combined_segment_id=result.combined_segment_id,
        combined_quality=result.combined_quality,
        combined_quarter=result.combined_quarter,
        combined_cadenceno=(
            result.combined_cadenceno
            if result.combined_cadenceno is not None
            else np.array([], dtype=np.int64)
        ),
    )
    meta_path.write_text(json.dumps(result.to_metadata(), indent=2) + "\n", encoding="utf-8")
    return {"npz": npz_path, "metadata": meta_path}
