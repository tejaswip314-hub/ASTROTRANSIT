from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from astrotransit.dataset.builder import build_dataset
from astrotransit.dataset.config import load_dataset_config
from astrotransit.matching.models import CandidateMatchResult, MatchEvidence
from astrotransit.preprocessing.models import PreprocessingConfig, PreprocessingResult
from astrotransit.search.models import BLSCandidate


def _make_preprocessed(
    kepid=100, n=2000, period=10.0, epoch=100.0, duration_hours=3.0, depth=0.01
):
    t = np.linspace(0, 100, n, dtype=np.float64)
    flux = np.zeros(n, dtype=np.float64)
    dur_days = duration_hours / 24.0
    phase = ((t - epoch + 0.5 * period) % period) - 0.5 * period
    flux[np.abs(phase) < dur_days / 2] -= depth
    err = np.full(n, 0.001, dtype=np.float64)
    seg = np.zeros(n, dtype=np.int32)
    qtr = np.zeros(n, dtype=np.int32)
    quality = np.zeros(n, dtype=np.int32)
    return PreprocessingResult(
        source_path=Path(f"fake_{kepid}.fits"),
        source_sha256=f"sha-{kepid}",
        kepid=kepid,
        quarter_header=1,
        config=PreprocessingConfig(),
        time_bkjd=t,
        raw_flux=flux,
        raw_flux_err=err,
        quality=quality,
        quality_column="SAP_QUALITY",
        cadenceno=None,
        quarter=qtr,
        segment_id=seg,
        is_valid=np.ones(n, dtype=bool),
        exclusion_reason=np.array([""] * n, dtype=object),
        normalized_flux=flux,
        detrended_flux=flux,
        combined_time_bkjd=t,
        combined_flux=flux,
        combined_flux_err=err,
        combined_segment_id=seg,
        combined_quality=quality,
        combined_quarter=qtr,
        combined_cadenceno=None,
        segments=[],
        summary={
            "target_identity_validation": {
                "status": "match",
                "validated": True,
                "expected_kepid": kepid,
                "observed_kepid": kepid,
                "mode": "target_validated",
            }
        },
    )


def _make_candidate(kepid=100, period=10.0, epoch=100.0, duration_hours=3.0, cid="cand-1"):
    return BLSCandidate(
        candidate_id=cid,
        target_id=kepid,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=duration_hours,
        power=10.0,
        depth=0.01,
        snr=10.0,
        n_transits_observed=8,
        n_points_in_transit=80,
        v_shape_metric=None,
    )


def _make_match(
    candidate,
    *,
    pdisp="CANDIDATE",
    koi_name="K00001.01",
    period_relation="P",
    koi_period=None,
):
    koi_period = float(candidate.period_days) if koi_period is None else float(koi_period)
    ev = MatchEvidence(
        kepid=int(candidate.target_id),
        kepoi_name=koi_name,
        koi_disposition="CANDIDATE" if pdisp == "CANDIDATE" else "FALSE POSITIVE",
        koi_pdisposition=pdisp,
        candidate_period_days=candidate.period_days,
        koi_period_days=koi_period,
        period_relation=period_relation,
        period_abs_frac_diff=0.0,
        period_match=True,
        candidate_epoch_bkjd=candidate.epoch_bkjd,
        koi_time0bk=candidate.epoch_bkjd,
        epoch_offset_days=0.0,
        epoch_phase_offset_days=0.0,
        epoch_match=True,
        epoch_comparison_performed=True,
        epoch_gate_reason=None,
        candidate_duration_hours=candidate.duration_hours,
        koi_duration_hours=candidate.duration_hours,
        duration_abs_frac_diff=0.0,
        duration_match=True,
        score=1.0,
        score_components={"period": 1.0, "epoch": 1.0, "duration": 1.0},
        score_complete=True,
        score_available_components={"period": True, "epoch": True, "duration": True},
    )
    return CandidateMatchResult(
        candidate_id=candidate.candidate_id,
        target_id=candidate.target_id,
        outcome="matched",
        best_match=ev,
        all_evidence=[ev],
        reasons=["period_match_with_consistent_evidence"],
    )


def _cfg():
    cfg = load_dataset_config("dataset")
    return replace(
        cfg,
        allow_small_dataset=True,
        min_targets_per_class_per_split=0,
        max_empty_bin_fraction=1.0,
    )


def _build(items, tmp_path, name):
    out = tmp_path / name
    report = build_dataset(
        items,
        dataset_config=_cfg(),
        out_dir=out,
        dataset_id=name,
        official_pilot=False,
    )
    return out, report


def test_d014_matched_p_candidate_remains_eligible(tmp_path: Path):
    cand = _make_candidate(kepid=100, period=10.0, epoch=10.0, cid="kep000000100-bls-0001-p")
    prep = _make_preprocessed(kepid=100, period=10.0, epoch=10.0)
    match = _make_match(
        cand, pdisp="CANDIDATE", koi_name="K00001.01", period_relation="P", koi_period=10.0
    )
    out, _ = _build(
        [{"candidate": cand, "preprocessed": prep, "match_result": match}],
        tmp_path,
        "d014-p",
    )
    meta = pd.read_csv(out / "samples_metadata.csv")
    r = meta.iloc[0]
    assert r["label_reason"] == "eligible"
    assert bool(r["label_eligible"]) is True
    assert int(r["label"]) == 1
    assert r["d011_outcome"] == "matched"


def test_d014_matched_2p_excluded_but_preserved(tmp_path: Path):
    cand = _make_candidate(kepid=100, period=20.0, epoch=10.0, cid="kep000000100-bls-0001-2p")
    prep = _make_preprocessed(kepid=100, period=20.0, epoch=10.0)
    match = _make_match(
        cand, pdisp="CANDIDATE", koi_name="K00001.01", period_relation="2P", koi_period=10.0
    )
    out, report = _build(
        [{"candidate": cand, "preprocessed": prep, "match_result": match}],
        tmp_path,
        "d014-2p",
    )
    meta = pd.read_csv(out / "samples_metadata.csv")
    r = meta.iloc[0]
    # excluded from supervised arrays
    assert bool(r["included_in_supervised_arrays"]) is False
    assert r["label_reason"] == "excluded_2p_alias_supervised_policy"
    # sole candidate on its KEPID: the D-014 reason must not be masked by the
    # KEPID-level split-stage reason (no_eligible_supervised_label)
    assert r["split_exclusion_reason"] == "excluded_2p_alias_supervised_policy"
    # preserved in discovery/metadata
    assert r["candidate_id"] == cand.candidate_id
    assert r["d011_outcome"] == "matched"
    assert r["matched_kepoi_name"] == "K00001.01"
    # original label/provenance preserved
    assert int(r["label"]) == 1
    assert r["label_class"] == "candidate_like"
    assert r["label_source"] == "koi_pdisposition_via_d011_match"
    assert r["koi_pdisposition"] == "CANDIDATE"
    assert r["extraction_status"] == "ok"
    # audit counts
    counts = report.counts
    assert counts["n_d014_2p_alias_excluded_supervised"] == 1
    assert counts["n_d014_2p_alias_matched_preserved_in_records"] == 1
    assert counts["n_supervised_eligible_after_d014"] == 0
    assert counts["exclusion_reason_counts"]["excluded_2p_alias_supervised_policy"] == 1
    # summary count must agree exactly with row-level D-014 reasons
    assert counts["n_d014_2p_alias_excluded_supervised"] == int(
        (meta["label_reason"] == "excluded_2p_alias_supervised_policy").sum()
    )
    assert counts["n_d014_2p_alias_excluded_supervised"] == int(
        (meta["split_exclusion_reason"] == "excluded_2p_alias_supervised_policy").sum()
    )


def test_d014_p_not_excluded_because_related_2p_exists(tmp_path: Path):
    # same KEPID/KOI: one P and one 2P
    prep = _make_preprocessed(kepid=100, period=10.0, epoch=10.0)
    p_cand = _make_candidate(kepid=100, period=10.0, epoch=10.0, cid="kep000000100-bls-0001-p")
    p2_cand = _make_candidate(kepid=100, period=20.0, epoch=10.0, cid="kep000000100-bls-0002-2p")
    p_match = _make_match(
        p_cand, pdisp="CANDIDATE", koi_name="K00001.01", period_relation="P", koi_period=10.0
    )
    p2_match = _make_match(
        p2_cand, pdisp="CANDIDATE", koi_name="K00001.01", period_relation="2P", koi_period=10.0
    )
    items = [
        {"candidate": p_cand, "preprocessed": prep, "match_result": p_match},
        {"candidate": p2_cand, "preprocessed": prep, "match_result": p2_match},
    ]
    out, report = _build(items, tmp_path, "d014-pair")
    meta = pd.read_csv(out / "samples_metadata.csv").set_index("candidate_id")
    p = meta.loc[p_cand.candidate_id]
    p2 = meta.loc[p2_cand.candidate_id]
    assert p["label_reason"] == "eligible"
    assert bool(p["included_in_supervised_arrays"]) is True
    assert p2["label_reason"] == "excluded_2p_alias_supervised_policy"
    assert bool(p2["included_in_supervised_arrays"]) is False
    assert p2["split_exclusion_reason"] == "excluded_2p_alias_supervised_policy"
    # both remain in metadata
    assert len(meta) == 2
    assert report.counts["n_d014_2p_alias_excluded_supervised"] == 1
    # summary count must agree exactly with row-level D-014 reasons
    assert report.counts["n_d014_2p_alias_excluded_supervised"] == int(
        (meta["label_reason"] == "excluded_2p_alias_supervised_policy").sum()
    )
    assert report.counts["n_d014_2p_alias_excluded_supervised"] == int(
        (meta["split_exclusion_reason"] == "excluded_2p_alias_supervised_policy").sum()
    )


def test_d014_unmatched_candidate_unaffected(tmp_path: Path):
    cand = _make_candidate(kepid=100, period=10.0, epoch=10.0, cid="kep000000100-bls-0001-u")
    prep = _make_preprocessed(kepid=100, period=10.0, epoch=10.0)
    match = CandidateMatchResult(
        candidate_id=cand.candidate_id,
        target_id=100,
        outcome="unmatched",
        best_match=None,
        all_evidence=[],
        reasons=[],
    )
    out, _ = _build(
        [{"candidate": cand, "preprocessed": prep, "match_result": match}],
        tmp_path,
        "d014-unmatched",
    )
    r = pd.read_csv(out / "samples_metadata.csv").iloc[0]
    assert r["label_reason"] == "d011_outcome_unmatched"
    assert bool(r["label_eligible"]) is False


def test_d014_split_exclusion_reason_precedence_over_target_reason(tmp_path: Path):
    # KEPID with a D-014 candidate plus an unmatched candidate only: no record
    # is label-eligible, so the KEPID is split-excluded with
    # no_eligible_supervised_label. The D-014 record must still carry the
    # D-014 split exclusion reason; the unmatched record keeps target_reason.
    prep = _make_preprocessed(kepid=100, period=10.0, epoch=10.0)
    d014_cand = _make_candidate(kepid=100, period=20.0, epoch=10.0, cid="kep000000100-bls-0001-2p")
    d014_match = _make_match(
        d014_cand, pdisp="CANDIDATE", koi_name="K00001.01", period_relation="2P", koi_period=10.0
    )
    unmatched_cand = _make_candidate(
        kepid=100, period=7.0, epoch=10.0, cid="kep000000100-bls-0002-u"
    )
    unmatched_match = CandidateMatchResult(
        candidate_id=unmatched_cand.candidate_id,
        target_id=100,
        outcome="unmatched",
        best_match=None,
        all_evidence=[],
        reasons=[],
    )
    out, report = _build(
        [
            {"candidate": d014_cand, "preprocessed": prep, "match_result": d014_match},
            {
                "candidate": unmatched_cand,
                "preprocessed": prep,
                "match_result": unmatched_match,
            },
        ],
        tmp_path,
        "d014-2p-unmatched",
    )
    meta = pd.read_csv(out / "samples_metadata.csv").set_index("candidate_id")
    d014 = meta.loc[d014_cand.candidate_id]
    unmatched = meta.loc[unmatched_cand.candidate_id]
    assert d014["label_reason"] == "excluded_2p_alias_supervised_policy"
    assert d014["split_exclusion_reason"] == "excluded_2p_alias_supervised_policy"
    assert bool(d014["label_eligible"]) is False
    assert bool(d014["included_in_supervised_arrays"]) is False
    assert unmatched["label_reason"] == "d011_outcome_unmatched"
    assert unmatched["split_exclusion_reason"] == "no_eligible_supervised_label"
    assert bool(unmatched["included_in_supervised_arrays"]) is False
    # summary count must agree exactly with row-level D-014 reasons
    assert report.counts["n_d014_2p_alias_excluded_supervised"] == 1
    assert report.counts["n_d014_2p_alias_excluded_supervised"] == int(
        (meta["label_reason"] == "excluded_2p_alias_supervised_policy").sum()
    )
    assert report.counts["n_d014_2p_alias_excluded_supervised"] == int(
        (meta["split_exclusion_reason"] == "excluded_2p_alias_supervised_policy").sum()
    )
    assert report.counts["n_supervised_eligible_after_d014"] == 0


def test_d014_existing_ineligibility_reasons_still_work(tmp_path: Path):
    cand = _make_candidate(kepid=100, period=10.0, epoch=10.0, cid="kep000000100-bls-0001-a")
    prep = _make_preprocessed(kepid=100, period=10.0, epoch=10.0)
    # ambiguous outcome
    match = CandidateMatchResult(
        candidate_id=cand.candidate_id,
        target_id=100,
        outcome="ambiguous",
        best_match=None,
        all_evidence=[],
        reasons=["ambiguous"],
    )
    out, _ = _build(
        [{"candidate": cand, "preprocessed": prep, "match_result": match}],
        tmp_path,
        "d014-amb",
    )
    r = pd.read_csv(out / "samples_metadata.csv").iloc[0]
    assert r["label_reason"] == "d011_outcome_ambiguous"


def test_d014_kepid_grouped_split_integrity(tmp_path: Path):
    # two KEPIDs, each with P candidate; ensures splits don't leak by KEPID
    items = []
    cases = [
        (100, "CANDIDATE", "K00001.01"),
        (200, "FALSE POSITIVE", "K00002.01"),
        (300, "CANDIDATE", "K00003.01"),
    ]
    for kepid, pdisp, koi in cases:
        cand = _make_candidate(
            kepid=kepid, period=10.0, epoch=10.0, cid=f"kep{kepid:09d}-bls-0001-p"
        )
        prep = _make_preprocessed(kepid=kepid, period=10.0, epoch=10.0)
        match = _make_match(
            cand, pdisp=pdisp, koi_name=koi, period_relation="P", koi_period=10.0
        )
        items.append({"candidate": cand, "preprocessed": prep, "match_result": match})
    out, _ = _build(items, tmp_path, "d014-split")
    meta = pd.read_csv(out / "samples_metadata.csv")
    included = meta[meta["included_in_supervised_arrays"] == True]  # noqa: E712
    # each kepid should be in only one split
    by_kepid = included.groupby("kepid")["split"].nunique()
    assert (by_kepid <= 1).all()


def test_d014_audit_counts_and_policy_recorded(tmp_path: Path):
    prep = _make_preprocessed(kepid=100, period=10.0, epoch=10.0)
    p_cand = _make_candidate(kepid=100, period=10.0, epoch=10.0, cid="kep000000100-bls-0001-p")
    p2_cand = _make_candidate(kepid=100, period=20.0, epoch=10.0, cid="kep000000100-bls-0002-2p")
    p_match = _make_match(
        p_cand, pdisp="CANDIDATE", koi_name="K00001.01", period_relation="P", koi_period=10.0
    )
    p2_match = _make_match(
        p2_cand, pdisp="CANDIDATE", koi_name="K00001.01", period_relation="2P", koi_period=10.0
    )
    out, _report = _build(
        [
            {"candidate": p_cand, "preprocessed": prep, "match_result": p_match},
            {"candidate": p2_cand, "preprocessed": prep, "match_result": p2_match},
        ],
        tmp_path,
        "d014-audit",
    )
    audit = json.loads((out / "audit_report.json").read_text(encoding="utf-8"))
    d014 = audit["provenance"]["supervised_eligibility_policy_d014"]
    assert d014["policy_id"] == "D-014"
    assert d014["authoritative_alias_field"] == "MatchEvidence.period_relation"
    assert d014["authoritative_alias_value"] == "2P"
    assert audit["counts"]["n_d014_2p_alias_excluded_supervised"] == 1
    assert audit["counts"]["n_d014_2p_alias_matched_preserved_in_records"] == 1
    md = (out / "audit_report.md").read_text(encoding="utf-8")
    assert "D-014" in md
    assert "excluded_2p_alias_supervised_policy" in md


def test_d014_no_new_alias_classifier_logic_in_eligibility():
    # Guard: eligibility should use D-011 period_relation only (no new tolerance math).
    src = Path("src/astrotransit/dataset/eligibility.py").read_text(encoding="utf-8")
    assert 'period_relation == "2P"' in src
    assert "D014_EXCLUDED_2P_REASON" in src
    # no new numeric alias tolerance introduced
    assert "alias_period_tolerance" not in src.lower()
    assert "0.01" not in src

def test_d014_period_relation_2p_persisted_in_metadata(tmp_path: Path):
    cand = _make_candidate(kepid=100, period=20.0, epoch=10.0, cid="kep000000100-bls-0001-2p")
    prep = _make_preprocessed(kepid=100, period=20.0, epoch=10.0)
    match = _make_match(
        cand, pdisp="CANDIDATE", koi_name="K00001.01", period_relation="2P", koi_period=10.0
    )
    out, _ = _build(
        [{"candidate": cand, "preprocessed": prep, "match_result": match}],
        tmp_path,
        "d014-2p-meta",
    )
    r = pd.read_csv(out / "samples_metadata.csv").iloc[0]
    assert r["d011_period_relation"] == "2P"
    assert r["label_reason"] == "excluded_2p_alias_supervised_policy"


def test_d014_period_relation_p_persisted_for_eligible_candidate(tmp_path: Path):
    cand = _make_candidate(kepid=100, period=10.0, epoch=10.0, cid="kep000000100-bls-0001-p")
    prep = _make_preprocessed(kepid=100, period=10.0, epoch=10.0)
    match = _make_match(
        cand, pdisp="CANDIDATE", koi_name="K00001.01", period_relation="P", koi_period=10.0
    )
    out, _ = _build(
        [{"candidate": cand, "preprocessed": prep, "match_result": match}],
        tmp_path,
        "d014-p-meta",
    )
    r = pd.read_csv(out / "samples_metadata.csv").iloc[0]
    assert r["d011_period_relation"] == "P"
    assert bool(r["label_eligible"]) is True


def test_d014_mapping_error_preserves_raw_evidence_without_label(tmp_path: Path, monkeypatch):
    import astrotransit.dataset.eligibility as elig_mod

    def boom(*_args, **_kwargs):
        raise RuntimeError("mapping boom")

    monkeypatch.setattr(elig_mod, "map_disposition", boom)

    cand = _make_candidate(kepid=100, period=20.0, epoch=10.0, cid="kep000000100-bls-0001-2p")
    prep = _make_preprocessed(kepid=100, period=20.0, epoch=10.0)
    match = _make_match(
        cand, pdisp="CANDIDATE", koi_name="K00001.01", period_relation="2P", koi_period=10.0
    )
    out, _ = _build(
        [{"candidate": cand, "preprocessed": prep, "match_result": match}],
        tmp_path,
        "d014-maperr",
    )
    r = pd.read_csv(out / "samples_metadata.csv").iloc[0]
    assert r["label_reason"] == "excluded_2p_alias_supervised_policy"
    assert pd.isna(r["label"])
    assert pd.isna(r["label_class"])
    assert str(r["label_source"]).startswith("d001_mapping_error")
    assert r["koi_pdisposition"] == "CANDIDATE"
    assert r["koi_disposition"] == "CANDIDATE"
    assert r["matched_kepoi_name"] == "K00001.01"
    assert r["d011_outcome"] == "matched"
    assert r["d011_period_relation"] == "2P"
    assert bool(r["included_in_supervised_arrays"]) is False


def test_d014_extraction_failure_preserves_reason_and_provenance(tmp_path: Path, monkeypatch):
    import astrotransit.dataset.builder as builder_mod
    from astrotransit.dataset.models import ExtractionResult

    real = builder_mod.extract_candidate

    def fail_extract(candidate, preprocessed, cfg, *, extra_metadata=None):
        base = real(candidate, preprocessed, cfg, extra_metadata=extra_metadata)
        return ExtractionResult(
            sample_id=base.sample_id,
            candidate_id=base.candidate_id,
            kepid=base.kepid,
            status="failed",
            exclusion_reason="synthetic_extraction_failure",
            tensor=None,
            coverage_mask=base.coverage_mask,
            bin_counts=base.bin_counts,
            metadata=dict(base.metadata),
        )

    monkeypatch.setattr(builder_mod, "extract_candidate", fail_extract)

    cand = _make_candidate(kepid=100, period=20.0, epoch=10.0, cid="kep000000100-bls-0001-2p")
    prep = _make_preprocessed(kepid=100, period=20.0, epoch=10.0)
    match = _make_match(
        cand, pdisp="CANDIDATE", koi_name="K00001.01", period_relation="2P", koi_period=10.0
    )
    out, _ = _build(
        [{"candidate": cand, "preprocessed": prep, "match_result": match}],
        tmp_path,
        "d014-fail",
    )
    meta = pd.read_csv(out / "samples_metadata.csv")
    assert len(meta) == 1
    r = meta.iloc[0]
    assert r["candidate_id"] == cand.candidate_id
    assert r["extraction_status"] == "failed"
    assert r["label_reason"] == "excluded_2p_alias_supervised_policy"
    assert r["d011_outcome"] == "matched"
    assert r["matched_kepoi_name"] == "K00001.01"
    assert r["d011_period_relation"] == "2P"
    assert r["koi_pdisposition"] == "CANDIDATE"
    assert bool(r["included_in_supervised_arrays"]) is False
