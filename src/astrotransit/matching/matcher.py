"""Post-discovery KOI matching (D-011).

This module compares BLS candidates to KOI catalogue rows AFTER independent
discovery. It must never guide BLS search, never be used as a CNN feature, and
never be interpreted as planet confirmation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from astrotransit.data.koi_catalogue import sha256_file
from astrotransit.matching.config import load_matching_config
from astrotransit.matching.models import (
    CandidateMatchResult,
    MatchEvidence,
    MatchingConfig,
    MatchingReport,
)
from astrotransit.search.models import BLSCandidate

REQUIRED_KOI_COLUMNS = [
    "kepid",
    "kepoi_name",
    "koi_disposition",
    "koi_pdisposition",
    "koi_period",
    "koi_time0bk",
    "koi_duration",
]


class MatchingError(ValueError):
    """Raised for invalid matching inputs/config."""


def _as_int_kepid(value: Any) -> int | None:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return int(value)
    except Exception:
        return None


def _phase_offset_days(delta_days: float, period_days: float) -> float | None:
    if not np.isfinite(period_days) or period_days <= 0:
        return None
    wrapped = abs(delta_days) % period_days
    return float(min(wrapped, period_days - wrapped))


def _safe_float(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        v = float(value)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def load_koi_catalogue(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(Path(path))
    missing = [c for c in REQUIRED_KOI_COLUMNS if c not in df.columns]
    if missing:
        raise MatchingError(f"KOI catalogue missing required columns: {missing}")
    return df


def _validate_config(config: MatchingConfig) -> list[str]:
    warnings: list[str] = []
    if config.period_tolerance_frac < 0:
        raise MatchingError("period_tolerance_frac must be >= 0")
    if config.alias_period_tolerance_frac < 0:
        raise MatchingError("alias_period_tolerance_frac must be >= 0")
    if config.epoch_tolerance_days < 0:
        raise MatchingError("epoch_tolerance_days must be >= 0")
    if config.duration_tolerance_frac < 0:
        raise MatchingError("duration_tolerance_frac must be >= 0")
    if not config.allow_aliases:
        raise MatchingError("allow_aliases must not be empty")
    if config.require_epoch_verification and not config.epoch_unit_verified:
        warnings.append(
            "epoch_unit_not_verified: epoch comparison will be gated off until verified"
        )
    if not config.tolerances_validated:
        warnings.append(
            "tolerances_unvalidated: matching tolerances are not scientifically validated"
        )
    return warnings


def _compare_to_koi(
    candidate: BLSCandidate, koi: pd.Series, config: MatchingConfig
) -> MatchEvidence:
    kepid = int(koi["kepid"])
    koi_period = _safe_float(koi.get("koi_period"))
    koi_t0 = _safe_float(koi.get("koi_time0bk"))
    koi_dur = _safe_float(koi.get("koi_duration"))

    # Period/alias comparison
    best_relation = "none"
    best_period_diff = None
    best_period_match = False
    for factor in config.allow_aliases:
        if koi_period is None or koi_period <= 0:
            continue
        expected = koi_period * float(factor)
        if expected <= 0:
            continue
        diff = abs(candidate.period_days - expected) / expected
        tol = (
            config.period_tolerance_frac
            if abs(float(factor) - 1.0) < 1e-9
            else config.alias_period_tolerance_frac
        )
        is_match = diff <= tol
        if best_period_diff is None or diff < best_period_diff:
            best_period_diff = diff
            best_relation = (
                "P"
                if abs(float(factor) - 1.0) < 1e-9
                else (
                    "2P"
                    if abs(float(factor) - 2.0) < 1e-9
                    else ("P/2" if abs(float(factor) - 0.5) < 1e-9 else f"{factor}P")
                )
            )
            best_period_match = is_match

    notes: list[str] = []
    if koi_period is None:
        notes.append("missing_koi_period")

    # Epoch comparison (gated). Never silently enable unverified comparisons.
    epoch_comparison_performed = False
    epoch_gate_reason = None
    epoch_match = None
    epoch_offset = None
    epoch_phase_offset = None
    if not config.epoch_unit_verified:
        epoch_gate_reason = "epoch_unit_not_verified"
        notes.append("epoch_comparison_gated_unverified_units")
    elif koi_t0 is None:
        epoch_gate_reason = "missing_koi_time0bk"
        notes.append("missing_koi_time0bk")
    elif koi_period is None or koi_period <= 0:
        epoch_gate_reason = "missing_koi_period_for_epoch"
    else:
        epoch_comparison_performed = True
        # Phase-wrap by KOI physical period for all relations (P, 2P, P/2).
        # This checks whether candidate epoch lands on the KOI transit grid;
        # using alias period would accept incompatible phases (e.g. P/2 half-phase).
        phase_period = koi_period
        raw_delta = float(candidate.epoch_bkjd) - float(koi_t0)
        epoch_offset = raw_delta
        epoch_phase_offset = _phase_offset_days(raw_delta, phase_period)
        if epoch_phase_offset is not None:
            epoch_match = epoch_phase_offset <= config.epoch_tolerance_days
        if best_relation != "P":
            notes.append(f"epoch_compared_on_koi_period_for_relation_{best_relation}")

    # Duration comparison
    duration_match = None
    duration_diff = None
    if koi_dur is None:
        notes.append("missing_koi_duration")
    elif koi_dur > 0:
        duration_diff = abs(candidate.duration_hours - koi_dur) / koi_dur
        duration_match = duration_diff <= config.duration_tolerance_frac

    # Heuristic score - transparent, not validated.
    # Unknown/missing evidence is represented as None and excluded from scoring;
    # scores with missing components are not comparable to complete scores.
    score_components: dict[str, float | None] = {}
    score_available: dict[str, bool] = {}

    period_available = koi_period is not None and koi_period > 0
    score_components["period"] = (1.0 if best_period_match else 0.0) if period_available else None
    score_available["period"] = period_available

    epoch_available = epoch_comparison_performed and epoch_match is not None
    score_components["epoch"] = (
        (1.0 if epoch_match else 0.0) if epoch_available else None
    )
    score_available["epoch"] = epoch_available

    duration_available = duration_match is not None
    score_components["duration"] = (
        (1.0 if duration_match else 0.0) if duration_available else None
    )
    score_available["duration"] = duration_available

    weights = {"period": 0.6, "epoch": 0.25, "duration": 0.15}
    available_weight = sum(w for k, w in weights.items() if score_available.get(k))
    score_complete = all(score_available.values())
    if available_weight > 0:
        score = sum(
            weights[k] * float(score_components[k])
            for k in weights
            if score_available.get(k) and score_components[k] is not None
        ) / available_weight
    else:
        score = None
    if not score_complete:
        notes.append("incomplete_evidence_score_not_comparable")
    if best_relation != "P" and best_period_match and score is not None:
        score *= 0.9  # small alias penalty; heuristic, not validated
        notes.append("alias_penalty_applied_heuristic")

    return MatchEvidence(
        kepid=kepid,
        kepoi_name=None if pd.isna(koi.get("kepoi_name")) else str(koi.get("kepoi_name")),
        koi_disposition=None
        if pd.isna(koi.get("koi_disposition"))
        else str(koi.get("koi_disposition")),
        koi_pdisposition=None
        if pd.isna(koi.get("koi_pdisposition"))
        else str(koi.get("koi_pdisposition")),
        candidate_period_days=float(candidate.period_days),
        koi_period_days=koi_period,
        period_relation=best_relation,
        period_abs_frac_diff=best_period_diff,
        period_match=best_period_match,
        candidate_epoch_bkjd=float(candidate.epoch_bkjd),
        koi_time0bk=koi_t0,
        epoch_offset_days=epoch_offset,
        epoch_phase_offset_days=epoch_phase_offset,
        epoch_match=epoch_match,
        epoch_comparison_performed=epoch_comparison_performed,
        epoch_gate_reason=epoch_gate_reason,
        candidate_duration_hours=float(candidate.duration_hours),
        koi_duration_hours=koi_dur,
        duration_abs_frac_diff=duration_diff,
        duration_match=duration_match,
        score=float(score) if score is not None else None,
        score_components=score_components,
        score_complete=score_complete,
        score_available_components=score_available,
        notes=notes,
    )


def _classify_candidate(
    candidate: BLSCandidate, evidence: list[MatchEvidence], config: MatchingConfig
) -> CandidateMatchResult:
    if not evidence:
        return CandidateMatchResult(
            candidate_id=candidate.candidate_id,
            target_id=candidate.target_id,
            outcome="unmatched",
            best_match=None,
            all_evidence=[],
            reasons=["no_koi_rows_for_kepid"],
        )

    ranked = sorted(evidence, key=lambda e: e.score, reverse=True)
    best = ranked[0]
    reasons: list[str] = []

    # A "match" requires period match and not contradicted by strong evidence.
    score_val = best.score if best.score is not None else 0.0
    strong = best.period_match and score_val >= config.min_match_score
    if not strong:
        return CandidateMatchResult(
            candidate_id=candidate.candidate_id,
            target_id=candidate.target_id,
            outcome="unmatched",
            best_match=best,
            all_evidence=ranked,
            reasons=["no_period_match_within_tolerance"],
        )

    # Ambiguity checks
    if len(ranked) > 1:
        second = ranked[1]
        if (best.score - second.score) <= config.ambiguous_margin and second.period_match:
            reasons.append("ambiguous_close_scores_multiple_kois")
            return CandidateMatchResult(
                candidate_id=candidate.candidate_id,
                target_id=candidate.target_id,
                outcome="ambiguous",
                best_match=best,
                all_evidence=ranked,
                reasons=reasons,
            )

    if not config.epoch_unit_verified:
        reasons.append("epoch_not_verified_period_only_match")
        # Never claim a confident match when epoch units are unverified.
        return CandidateMatchResult(
            candidate_id=candidate.candidate_id,
            target_id=candidate.target_id,
            outcome="ambiguous",
            best_match=best,
            all_evidence=ranked,
            reasons=reasons,
        )
    if best.epoch_comparison_performed is False:
        reasons.append("epoch_evidence_unavailable")
        return CandidateMatchResult(
            candidate_id=candidate.candidate_id,
            target_id=candidate.target_id,
            outcome="ambiguous",
            best_match=best,
            all_evidence=ranked,
            reasons=reasons,
        )

    if best.epoch_match is False:
        reasons.append("period_match_but_epoch_mismatch")
        return CandidateMatchResult(
            candidate_id=candidate.candidate_id,
            target_id=candidate.target_id,
            outcome="ambiguous",
            best_match=best,
            all_evidence=ranked,
            reasons=reasons,
        )

    if best.duration_match is False:
        reasons.append("period_match_but_duration_mismatch")
        return CandidateMatchResult(
            candidate_id=candidate.candidate_id,
            target_id=candidate.target_id,
            outcome="ambiguous",
            best_match=best,
            all_evidence=ranked,
            reasons=reasons,
        )

    if not best.score_complete:
        reasons.append("incomplete_evidence_not_comparable")
        return CandidateMatchResult(
            candidate_id=candidate.candidate_id,
            target_id=candidate.target_id,
            outcome="ambiguous",
            best_match=best,
            all_evidence=ranked,
            reasons=reasons,
        )

    reasons.append("period_match_with_consistent_evidence")
    if best.period_relation != "P":
        reasons.append(f"alias_relation_{best.period_relation}")
    return CandidateMatchResult(
        candidate_id=candidate.candidate_id,
        target_id=candidate.target_id,
        outcome="matched",
        best_match=best,
        all_evidence=ranked,
        reasons=reasons,
    )


def match_bls_candidates(
    candidates: list[BLSCandidate],
    koi_catalogue: pd.DataFrame | str | Path,
    config: MatchingConfig | str | Path | None = None,
    *,
    catalogue_path: str | Path | None = None,
) -> MatchingReport:
    cfg = (
        config if isinstance(config, MatchingConfig) else load_matching_config(config or "matching")
    )
    warnings = _validate_config(cfg)
    limitations = [
        "Post-discovery matching only; not used for BLS discovery and not a CNN feature.",
        "Matching is not planet confirmation; KOI disposition is not independent confirmation.",
        "Unmatched candidates are not automatically false positives.",
        "Matching tolerances/score are heuristic unless explicitly validated.",
    ]
    if not cfg.tolerances_validated:
        limitations.append("Configured tolerances are marked as unvalidated.")
    if cfg.require_epoch_verification and not cfg.epoch_unit_verified:
        limitations.append(
            "Epoch comparison gated off because epoch units are not verified in config."
        )

    if isinstance(koi_catalogue, (str, Path)):
        catalogue_path = Path(koi_catalogue)
        df = load_koi_catalogue(catalogue_path)
    else:
        df = koi_catalogue.copy()
        missing = [c for c in REQUIRED_KOI_COLUMNS if c not in df.columns]
        if missing:
            raise MatchingError(f"KOI catalogue missing required columns: {missing}")

    cat_sha = None
    if catalogue_path is not None and Path(catalogue_path).exists():
        cat_sha = sha256_file(Path(catalogue_path))
    elif cfg.catalogue_snapshot_path:
        p = Path(cfg.catalogue_snapshot_path)
        if p.exists():
            cat_sha = sha256_file(p)

    prov = {
        "catalogue_path": str(catalogue_path) if catalogue_path else cfg.catalogue_snapshot_path,
        "catalogue_sha256": cat_sha,
        "catalogue_rows": int(len(df)),
        "epoch_reference": cfg.epoch_reference,
        "epoch_unit_verified": cfg.epoch_unit_verified,
    }

    # Index by kepid for same-KEPID lookup
    koi_by_kepid: dict[int, pd.DataFrame] = {}
    for kepid, group in df.groupby(df["kepid"].apply(_as_int_kepid)):
        if kepid is None:
            continue
        koi_by_kepid[int(kepid)] = group

    results: list[CandidateMatchResult] = []
    for cand in candidates:
        kepid = _as_int_kepid(cand.target_id)
        if kepid is None:
            results.append(
                CandidateMatchResult(
                    candidate_id=cand.candidate_id,
                    target_id=cand.target_id,
                    outcome="unmatched",
                    best_match=None,
                    all_evidence=[],
                    reasons=["missing_or_invalid_target_kepid"],
                )
            )
            continue
        rows = koi_by_kepid.get(kepid)
        if rows is None or len(rows) == 0:
            results.append(
                CandidateMatchResult(
                    candidate_id=cand.candidate_id,
                    target_id=cand.target_id,
                    outcome="unmatched",
                    best_match=None,
                    all_evidence=[],
                    reasons=["no_koi_rows_for_kepid"],
                )
            )
            continue
        evidence = [_compare_to_koi(cand, row, cfg) for _, row in rows.iterrows()]
        results.append(_classify_candidate(cand, evidence, cfg))

    n_matched = sum(r.outcome == "matched" for r in results)
    n_ambiguous = sum(r.outcome == "ambiguous" for r in results)
    n_unmatched = sum(r.outcome == "unmatched" for r in results)
    return MatchingReport(
        config=cfg,
        catalogue_provenance=prov,
        n_candidates=len(results),
        n_matched=n_matched,
        n_ambiguous=n_ambiguous,
        n_unmatched=n_unmatched,
        results=results,
        limitations=limitations,
        warnings=warnings,
    )
