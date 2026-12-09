"""Data models for preprocessing inputs, outputs, and provenance."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PreprocessingConfig:
    """Explicit preprocessing configuration.

    All parameters are configurable and must not be described as scientifically optimal
    without experimental assessment.
    """

    flux_column: str = "PDCSAP_FLUX"
    flux_err_column: str = "PDCSAP_FLUX_ERR"
    quality_column_preference: tuple[str, ...] = ("SAP_QUALITY", "QUALITY")
    quality_policy: str = "zero"  # "zero" keeps quality==0; "bitmask_allow" allows only ignore_bits
    quality_ignore_bits: tuple[int, ...] = ()

    # Segment identification (D-008)
    segment_gap_days: float = 0.75  # new segment when time gap exceeds this
    min_segment_samples: int = 32

    # Normalization
    normalization_method: str = "median_divide_minus_one"

    # Detrending (D-007): conservative robust low-frequency trend removal
    detrend_method: str = "rolling_median"
    detrend_window_cadences: int = 121  # odd window; ~2.5 days for Kepler LC
    detrend_min_window_cadences: int = 31
    # nearest valid baseline within segment; no cross-segment fill
    detrend_edge_mode: str = "nearest"

    # Gap/smoothing safety
    max_interpolation_gap_days: float = 0.0  # 0 means no interpolation

    random_seed: int = 42


@dataclass
class SegmentMetadata:
    segment_id: int
    quarter: int | None
    start_index: int
    end_index: int  # exclusive in original arrays
    n_input: int
    n_retained: int
    n_rejected: int
    time_start_bkjd: float | None
    time_end_bkjd: float | None
    rejection_reasons: dict[str, int] = field(default_factory=dict)


@dataclass
class PreprocessingResult:
    """Preprocessing output with provenance and exclusion accounting."""

    source_path: Path
    source_sha256: str
    kepid: int | None
    quarter_header: int | None
    config: PreprocessingConfig

    # Original arrays (length n_input)
    time_bkjd: np.ndarray
    raw_flux: np.ndarray
    raw_flux_err: np.ndarray
    quality: np.ndarray
    quality_column: str
    cadenceno: np.ndarray | None
    quarter: np.ndarray  # per-cadence quarter label (from header; Kepler file is single quarter)

    # Per-cadence processing labels (length n_input)
    segment_id: np.ndarray  # -1 for excluded/unassigned
    is_valid: np.ndarray  # boolean mask for retained observations
    exclusion_reason: np.ndarray  # empty string for retained

    # Processed arrays (length n_input; NaN for excluded/invalid)
    normalized_flux: np.ndarray
    detrended_flux: np.ndarray

    # Combined valid observations (no interpolation, ordered by time)
    combined_time_bkjd: np.ndarray
    combined_flux: np.ndarray
    combined_flux_err: np.ndarray
    combined_segment_id: np.ndarray
    combined_quality: np.ndarray
    combined_quarter: np.ndarray
    combined_cadenceno: np.ndarray | None

    segments: list[SegmentMetadata]
    summary: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        identity = self.summary.get("target_identity_validation")
        return {
            "source_path": str(self.source_path),
            "source_sha256": self.source_sha256,
            "kepid": self.kepid,
            "quarter_header": self.quarter_header,
            "quality_column": self.quality_column,
            "n_input": int(len(self.time_bkjd)),
            "n_retained": int(self.is_valid.sum()),
            "n_rejected": int((~self.is_valid).sum()),
            "n_segments": len(self.segments),
            "config": self.config.__dict__,
            "segments": [s.__dict__ for s in self.segments],
            "summary": self.summary,
            "target_identity_validation": identity,
        }
