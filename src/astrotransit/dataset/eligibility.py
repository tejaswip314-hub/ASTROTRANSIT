"""Supervised label eligibility (D-001, D-011, D-014, DS-001, DS-003)."""

from __future__ import annotations

from astrotransit.data.label_mapping import load_label_mapping_policy, map_disposition
from astrotransit.dataset.models import DatasetConfig, LabelEligibility
from astrotransit.matching.models import CandidateMatchResult

D014_POLICY_ID = "D-014"
D014_EXCLUDED_2P_REASON = "excluded_2p_alias_supervised_policy"


def evaluate_label_eligibility(
    candidate_id: str,
    kepid: int | None,
    match_result: CandidateMatchResult | None,
    dataset_cfg: DatasetConfig,
    label_policy: dict | None = None,
) -> LabelEligibility:
    """Determine if a candidate is eligible for supervised binary training.

    DS-001: only sufficiently unambiguous D-011 matches with complete evidence,
    no hard contradictions, and valid D-001 labels enter supervised dataset.
    """
    policy = label_policy or load_label_mapping_policy("label_mapping")

    if match_result is None:
        return LabelEligibility(
            candidate_id=candidate_id,
            kepid=kepid,
            eligible=False,
            label=None,
            label_class=None,
            label_source="no_matching_result",
            reason="missing_matching_result",
        )

    # Must be matched outcome
    if match_result.outcome != "matched":
        return LabelEligibility(
            candidate_id=candidate_id,
            kepid=kepid,
            eligible=False,
            label=None,
            label_class=None,
            label_source=f"d011_{match_result.outcome}",
            reason=f"d011_outcome_{match_result.outcome}",
        )

    best = match_result.best_match
    if best is None:
        return LabelEligibility(
            candidate_id=candidate_id,
            kepid=kepid,
            eligible=False,
            label=None,
            label_class=None,
            label_source="d011_matched_without_evidence",
            reason="missing_best_match_evidence",
        )

    # D-014: matched 2P alias candidates are preserved in discovery/matching records
    # but excluded from ordinary supervised training arrays (conservative policy).
    # Reuse existing D-011 alias classification (MatchEvidence.period_relation).
    if best.period_relation == "2P":
        original_label = None
        original_label_class = None
        label_source = "koi_pdisposition_via_d011_match"
        try:
            mapped = map_disposition(best.koi_pdisposition, policy)
            if mapped.status == "mapped" and mapped.label is not None:
                original_label = int(mapped.label)
                original_label_class = mapped.class_name
            else:
                label_source = "d001_excluded"
        except Exception as exc:
            # Preserve D-011 match/provenance; original label unavailable due mapping error.
            label_source = f"d001_mapping_error:{exc}"
        return LabelEligibility(
            candidate_id=candidate_id,
            kepid=kepid,
            eligible=False,
            label=original_label,
            label_class=original_label_class,
            label_source=label_source,
            reason=D014_EXCLUDED_2P_REASON,
            matched_kepoi_name=best.kepoi_name,
            koi_pdisposition=best.koi_pdisposition,
            koi_disposition=best.koi_disposition,
        )

    # DS-001: complete evidence, no hard contradictions
    if dataset_cfg.require_complete_match_evidence and not best.score_complete:
        return LabelEligibility(
            candidate_id=candidate_id,
            kepid=kepid,
            eligible=False,
            label=None,
            label_class=None,
            label_source="d011_incomplete_evidence",
            reason="incomplete_match_evidence",
            matched_kepoi_name=best.kepoi_name,
            koi_pdisposition=best.koi_pdisposition,
            koi_disposition=best.koi_disposition,
        )
    if dataset_cfg.require_period_match and not best.period_match:
        return LabelEligibility(
            candidate_id=candidate_id,
            kepid=kepid,
            eligible=False,
            label=None,
            label_class=None,
            label_source="d011_period_mismatch",
            reason="period_not_matched",
            matched_kepoi_name=best.kepoi_name,
            koi_pdisposition=best.koi_pdisposition,
            koi_disposition=best.koi_disposition,
        )
    if dataset_cfg.require_epoch_match and best.epoch_match is not True:
        return LabelEligibility(
            candidate_id=candidate_id,
            kepid=kepid,
            eligible=False,
            label=None,
            label_class=None,
            label_source="d011_epoch_not_confirmed",
            reason="epoch_not_confirmed",
            matched_kepoi_name=best.kepoi_name,
            koi_pdisposition=best.koi_pdisposition,
            koi_disposition=best.koi_disposition,
        )
    if dataset_cfg.reject_duration_contradiction and best.duration_match is False:
        return LabelEligibility(
            candidate_id=candidate_id,
            kepid=kepid,
            eligible=False,
            label=None,
            label_class=None,
            label_source="d011_duration_contradiction",
            reason="duration_contradiction",
            matched_kepoi_name=best.kepoi_name,
            koi_pdisposition=best.koi_pdisposition,
            koi_disposition=best.koi_disposition,
        )

    # D-001 label mapping (fail closed)
    try:
        mapped = map_disposition(best.koi_pdisposition, policy)
    except Exception as exc:
        return LabelEligibility(
            candidate_id=candidate_id,
            kepid=kepid,
            eligible=False,
            label=None,
            label_class=None,
            label_source="d001_mapping_error",
            reason=f"d001_mapping_error:{exc}",
            matched_kepoi_name=best.kepoi_name,
            koi_pdisposition=best.koi_pdisposition,
            koi_disposition=best.koi_disposition,
        )

    if mapped.status != "mapped" or mapped.label is None:
        return LabelEligibility(
            candidate_id=candidate_id,
            kepid=kepid,
            eligible=False,
            label=None,
            label_class=None,
            label_source="d001_excluded",
            reason=f"d001_{mapped.reason}",
            matched_kepoi_name=best.kepoi_name,
            koi_pdisposition=best.koi_pdisposition,
            koi_disposition=best.koi_disposition,
        )

    return LabelEligibility(
        candidate_id=candidate_id,
        kepid=kepid,
        eligible=True,
        label=int(mapped.label),
        label_class=mapped.class_name,
        label_source="koi_pdisposition_via_d011_match",
        reason="eligible",
        matched_kepoi_name=best.kepoi_name,
        koi_pdisposition=best.koi_pdisposition,
        koi_disposition=best.koi_disposition,
    )