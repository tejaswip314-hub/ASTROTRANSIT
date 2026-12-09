"""Data models for CNN dataset construction.

All experimental parameters must be explicitly marked UNVALIDATED until supported by evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset construction configuration.

    Defaults are initial experimental settings and UNVALIDATED unless noted.
    """

    dataset_version: str = "v0.1.0"
    random_seed: int = 42

    representation: str = "flux_only"  # flux_only | flux_plus_coverage
    supported_representations: tuple[str, ...] = ("flux_only", "flux_plus_coverage")
    n_bins: int = 256
    supported_n_bins: tuple[int, ...] = (128, 256, 512)

    phase_window_k_duration: float = 3.0
    min_half_phase: float = 0.05
    max_half_phase: float = 0.25
    transit_center_phase: float = 0.0

    bin_aggregation: str = "median"
    empty_bin_fill: str = "nan"
    coverage_channel: str = "fraction"

    min_observations: int = 100
    min_observed_transits: int = 2
    min_in_transit_points: int = 10
    min_occupied_bins: int = 32
    max_empty_bin_fraction: float = 0.75
    min_in_transit_bins: int = 4

    require_complete_match_evidence: bool = True
    require_epoch_match: bool = True
    require_period_match: bool = True
    reject_duration_contradiction: bool = True
    ambiguous_outcomes_excluded: bool = True
    exclude_mixed_label_kepids: bool = True
    retain_distinct_candidates: bool = True

    split_seed: int = 42
    split_strategy: str = "kepid_grouped_stratified"
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    min_targets_per_class_per_split: int = 1
    allow_small_dataset: bool = False

    storage_format: str = "npz_shards"
    shard_size: int = 1024
    compression: str = "npz_compressed"
    write_checksums: bool = True

    config_hash_fields: tuple[str, ...] = (
        "dataset",
        "preprocessing",
        "search",
        "matching",
    )


@dataclass
class ExtractionResult:
    """Result of extracting one BLS candidate into a tensor sample."""

    sample_id: str
    candidate_id: str
    kepid: int | None
    status: str  # ok | excluded | failed
    exclusion_reason: str | None
    tensor: np.ndarray | None  # shape (N,C)
    coverage_mask: np.ndarray | None  # shape (N,)
    bin_counts: np.ndarray | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_metadata_record(self) -> dict[str, Any]:
        rec = dict(self.metadata)
        rec.update(
            {
                "sample_id": self.sample_id,
                "candidate_id": self.candidate_id,
                "kepid": self.kepid,
                "extraction_status": self.status,
                "exclusion_reason": self.exclusion_reason,
            }
        )
        return rec


@dataclass
class LabelEligibility:
    """Supervised label eligibility decision for one candidate."""

    candidate_id: str
    kepid: int | None
    eligible: bool
    label: int | None
    label_class: str | None
    label_source: str
    reason: str
    matched_kepoi_name: str | None = None
    koi_pdisposition: str | None = None
    koi_disposition: str | None = None


@dataclass
class DatasetBuildReport:
    """Audit/provenance report for dataset construction."""

    dataset_id: str
    config: dict[str, Any]
    counts: dict[str, Any]
    splits: dict[str, Any]
    provenance: dict[str, Any]
    exclusions: list[dict[str, Any]]
    limitations: list[str]
    warnings: list[str]
    checksums: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "config": self.config,
            "counts": self.counts,
            "splits": self.splits,
            "provenance": self.provenance,
            "exclusions": self.exclusions,
            "limitations": self.limitations,
            "warnings": self.warnings,
            "checksums": self.checksums,
        }