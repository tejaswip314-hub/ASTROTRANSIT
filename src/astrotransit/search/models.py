"""Data models for BLS discovery search."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BLSSearchConfig:
    """Configurable BLS search parameters (D-012).

    Defaults are initial values, not scientifically optimal thresholds.
    """

    period_min_days: float = 0.5
    period_max_days: float = 300.0
    duration_min_hours: float = 1.0
    duration_max_hours: float = 15.0
    n_durations: int = 15
    min_n_transits: int = 2
    frequency_factor: float = 5.0  # oversampling factor
    max_periods: int = 200_000  # safety cap

    # Candidate ranking / selection
    top_n_peaks: int = 5
    peak_min_separation_factor: float = 0.75  # fraction of period for local-peak suppression
    power_threshold: float | None = None  # None => no threshold; must be set via experiments
    snr_threshold: float | None = None

    # BLS objective
    objective: str = "likelihood"  # astropy BoxLeastSquares objective

    # Safety / provenance
    min_observations: int = 100
    min_baseline_fraction: float = 2.0  # baseline must be >= factor * period_min


@dataclass
class BLSCandidate:
    candidate_id: str
    target_id: str | int | None
    period_days: float
    epoch_bkjd: float
    duration_hours: float
    power: float
    depth: float
    snr: float
    n_transits_observed: int | None
    n_points_in_transit: int | None
    v_shape_metric: float | None
    astropy_depth_snr: float | None = None
    transit_snr: float | None = None
    statistics: dict[str, Any] = field(default_factory=dict)
    quality_flags: list[str] = field(default_factory=list)
    ambiguity_flags: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "target_id": self.target_id,
            "period_days": self.period_days,
            "epoch_bkjd": self.epoch_bkjd,
            "duration_hours": self.duration_hours,
            "power": self.power,
            "depth": self.depth,
            "snr": self.snr,
            "astropy_depth_snr": self.astropy_depth_snr,
            "transit_snr": self.transit_snr,
            "n_transits_observed": self.n_transits_observed,
            "n_points_in_transit": self.n_points_in_transit,
            "v_shape_metric": self.v_shape_metric,
            "statistics": self.statistics,
            "quality_flags": self.quality_flags,
            "ambiguity_flags": self.ambiguity_flags,
            "provenance": self.provenance,
        }


@dataclass
class BLSSearchResult:
    source_path: Path | None
    source_sha256: str | None
    target_id: str | int | None
    config: BLSSearchConfig
    preprocessing_provenance: dict[str, Any]
    usable_baseline_days: float
    n_observations: int
    periods_evaluated: int
    durations_evaluated: int
    period_grid_min_days: float | None
    period_grid_max_days: float | None
    candidates: list[BLSCandidate]
    periodogram: dict[str, np.ndarray] | None
    warnings: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path) if self.source_path else None,
            "source_sha256": self.source_sha256,
            "target_id": self.target_id,
            "config": self.config.__dict__,
            "preprocessing_provenance": self.preprocessing_provenance,
            "usable_baseline_days": self.usable_baseline_days,
            "n_observations": self.n_observations,
            "periods_evaluated": self.periods_evaluated,
            "durations_evaluated": self.durations_evaluated,
            "period_grid_min_days": self.period_grid_min_days,
            "period_grid_max_days": self.period_grid_max_days,
            "n_candidates": len(self.candidates),
            "candidates": [c.to_dict() for c in self.candidates],
            "warnings": self.warnings,
            "limitations": self.limitations,
        }
