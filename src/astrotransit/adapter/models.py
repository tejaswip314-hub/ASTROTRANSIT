"""Data models for the isolated AstroNet view adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ViewDiagnostics:
    """Per-view diagnostics recorded for provenance/audit."""

    view_name: str
    num_bins: int
    bin_width: float
    t_min: float
    t_max: float
    n_input_points: int
    n_empty_bins: int
    n_nonempty_bins: int
    empty_bin_fraction: float
    nonempty_bin_fraction: float
    min_bin_count: int
    max_bin_count: int
    median_input_values: float
    median_view_before_center: float
    min_view_after_center: float
    normalization_denominator: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_name": self.view_name,
            "num_bins": self.num_bins,
            "bin_width": self.bin_width,
            "t_min": self.t_min,
            "t_max": self.t_max,
            "n_input_points": self.n_input_points,
            "n_empty_bins": self.n_empty_bins,
            "n_nonempty_bins": self.n_nonempty_bins,
            "empty_bin_fraction": self.empty_bin_fraction,
            "nonempty_bin_fraction": self.nonempty_bin_fraction,
            "min_bin_count": self.min_bin_count,
            "max_bin_count": self.max_bin_count,
            "median_input_values": self.median_input_values,
            "median_view_before_center": self.median_view_before_center,
            "min_view_after_center": self.min_view_after_center,
            "normalization_denominator": self.normalization_denominator,
        }


@dataclass
class AdapterResult:
    """Successful adapter output."""

    status: str  # "ok"
    candidate_id: str
    kepid: int
    global_view: np.ndarray
    local_view: np.ndarray
    global_diagnostics: ViewDiagnostics
    local_diagnostics: ViewDiagnostics
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "candidate_id": self.candidate_id,
            "kepid": self.kepid,
            "global_view_shape": list(self.global_view.shape),
            "global_view_dtype": str(self.global_view.dtype),
            "local_view_shape": list(self.local_view.shape),
            "local_view_dtype": str(self.local_view.dtype),
            "global_diagnostics": self.global_diagnostics.to_dict(),
            "local_diagnostics": self.local_diagnostics.to_dict(),
            "provenance": self.provenance,
        }


@dataclass
class AdapterFailure:
    """Structured fail-closed adapter failure record."""

    status: str  # "failed"
    candidate_id: str | None
    kepid: int | None
    reason: str
    error_code: str
    diagnostics: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "candidate_id": self.candidate_id,
            "kepid": self.kepid,
            "reason": self.reason,
            "error_code": self.error_code,
            "diagnostics": self.diagnostics,
            "provenance": self.provenance,
        }
