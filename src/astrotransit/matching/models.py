"""Data models for post-discovery KOI matching (D-011).

Matching is a separate, post-discovery evaluation stage. It must not guide BLS
discovery, must not be used as CNN input, and must not be interpreted as planet
confirmation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MatchingConfig:
    """Configurable matching tolerances and gates.

    Defaults/tolerances are not scientifically validated unless explicitly reviewed.
    """

    enabled: bool = True
    epoch_unit_verified: bool = False
    epoch_reference: str = ""
    require_epoch_verification: bool = True
    tolerances_validated: bool = False

    period_tolerance_frac: float = 0.01
    alias_period_tolerance_frac: float = 0.01
    epoch_tolerance_days: float = 0.5
    duration_tolerance_frac: float = 0.25

    allow_aliases: tuple[float, ...] = (1.0, 2.0, 0.5)
    ambiguous_margin: float = 0.10
    min_match_score: float = 0.0

    catalogue_snapshot_sha256: str | None = None
    catalogue_snapshot_path: str | None = None


@dataclass
class MatchEvidence:
    """Evidence for comparing one BLS candidate to one KOI row."""

    kepid: int
    kepoi_name: str | None
    koi_disposition: str | None
    koi_pdisposition: str | None

    candidate_period_days: float
    koi_period_days: float | None
    period_relation: str  # P, 2P, P/2, none
    period_abs_frac_diff: float | None
    period_match: bool

    candidate_epoch_bkjd: float
    koi_time0bk: float | None
    epoch_offset_days: float | None
    epoch_phase_offset_days: float | None
    epoch_match: bool | None  # None when epoch comparison not performed
    epoch_comparison_performed: bool
    epoch_gate_reason: str | None

    candidate_duration_hours: float
    koi_duration_hours: float | None
    duration_abs_frac_diff: float | None
    duration_match: bool | None

    score: float | None
    score_components: dict[str, float | None]
    score_complete: bool = True
    score_available_components: dict[str, bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kepid": self.kepid,
            "kepoi_name": self.kepoi_name,
            "koi_disposition": self.koi_disposition,
            "koi_pdisposition": self.koi_pdisposition,
            "candidate_period_days": self.candidate_period_days,
            "koi_period_days": self.koi_period_days,
            "period_relation": self.period_relation,
            "period_abs_frac_diff": self.period_abs_frac_diff,
            "period_match": self.period_match,
            "candidate_epoch_bkjd": self.candidate_epoch_bkjd,
            "koi_time0bk": self.koi_time0bk,
            "epoch_offset_days": self.epoch_offset_days,
            "epoch_phase_offset_days": self.epoch_phase_offset_days,
            "epoch_match": self.epoch_match,
            "epoch_comparison_performed": self.epoch_comparison_performed,
            "epoch_gate_reason": self.epoch_gate_reason,
            "candidate_duration_hours": self.candidate_duration_hours,
            "koi_duration_hours": self.koi_duration_hours,
            "duration_abs_frac_diff": self.duration_abs_frac_diff,
            "duration_match": self.duration_match,
            "score": self.score,
            "score_components": self.score_components,
            "score_complete": self.score_complete,
            "score_available_components": self.score_available_components,
            "notes": self.notes,
        }


@dataclass
class CandidateMatchResult:
    """Matching outcome for one BLS candidate."""

    candidate_id: str
    target_id: str | int | None
    outcome: str  # matched | ambiguous | unmatched
    best_match: MatchEvidence | None
    all_evidence: list[MatchEvidence] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "target_id": self.target_id,
            "outcome": self.outcome,
            "best_match": self.best_match.to_dict() if self.best_match else None,
            "all_evidence": [e.to_dict() for e in self.all_evidence],
            "reasons": self.reasons,
        }


@dataclass
class MatchingReport:
    """Aggregate report for a post-discovery matching run."""

    config: MatchingConfig
    catalogue_provenance: dict[str, Any]
    n_candidates: int
    n_matched: int
    n_ambiguous: int
    n_unmatched: int
    results: list[CandidateMatchResult]
    limitations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.__dict__,
            "catalogue_provenance": self.catalogue_provenance,
            "n_candidates": self.n_candidates,
            "n_matched": self.n_matched,
            "n_ambiguous": self.n_ambiguous,
            "n_unmatched": self.n_unmatched,
            "results": [r.to_dict() for r in self.results],
            "limitations": self.limitations,
            "warnings": self.warnings,
        }
