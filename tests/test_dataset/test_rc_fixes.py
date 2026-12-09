from pathlib import Path

import numpy as np
import pytest

from astrotransit.dataset.builder import build_dataset
from astrotransit.dataset.config import load_dataset_config
from astrotransit.dataset.extraction import extract_candidate
from astrotransit.preprocessing.combined import combine_preprocessing_results
from astrotransit.preprocessing.models import PreprocessingConfig, PreprocessingResult
from astrotransit.search.models import BLSCandidate


def _make_prep(kepid=1, quarter=1, sha="a" * 64, t0=0.0, n=120):
    time = np.linspace(t0, t0 + 10, n)
    flux = np.zeros(n)
    ferr = np.full(n, 0.001)
    return PreprocessingResult(
        source_path=Path(f"{sha[:8]}_q{quarter}.fits"),
        source_sha256=sha,
        kepid=kepid,
        quarter_header=quarter,
        config=PreprocessingConfig(),
        time_bkjd=time,
        raw_flux=flux,
        raw_flux_err=ferr,
        quality=np.zeros(n, dtype=int),
        quality_column="SAP_QUALITY",
        cadenceno=None,
        quarter=np.full(n, quarter, dtype=int),
        segment_id=np.zeros(n, dtype=int),
        is_valid=np.ones(n, dtype=bool),
        exclusion_reason=np.array([""] * n, dtype=object),
        normalized_flux=flux,
        detrended_flux=flux,
        combined_time_bkjd=time,
        combined_flux=flux,
        combined_flux_err=ferr,
        combined_segment_id=np.zeros(n, dtype=int),
        combined_quality=np.zeros(n, dtype=int),
        combined_quarter=np.full(n, quarter, dtype=int),
        combined_cadenceno=None,
        segments=[],
        summary={"target_identity_validation": {"status": "match", "validated": True}},
    )


def _cand(cid, period=1.0, epoch=0.5, dur=2.0):
    return BLSCandidate(
        candidate_id=cid,
        target_id=1,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=dur,
        power=10.0,
        depth=0.01,
        snr=5.0,
        n_transits_observed=3,
        n_points_in_transit=20,
        v_shape_metric=None,
        astropy_depth_snr=5.0,
        transit_snr=5.0,
        statistics={},
        quality_flags=[],
        ambiguity_flags=[],
        provenance={},
    )


def test_rc1_sample_id_unique_across_sources_and_ephemerides():
    cfg = load_dataset_config("dataset")
    p1 = _make_prep(sha="1" * 64, quarter=1)
    p2 = _make_prep(sha="2" * 64, quarter=2)
    c1 = _cand("kep000000001-bls-0001-a", period=1.0, epoch=0.5)
    c2 = _cand("kep000000001-bls-0001-b", period=2.0, epoch=1.0)
    s1 = extract_candidate(c1, p1, cfg)
    s2 = extract_candidate(c1, p2, cfg)
    s3 = extract_candidate(c2, p1, cfg)
    assert s1.sample_id != s2.sample_id
    assert s1.sample_id != s3.sample_id
    # deterministic
    s1b = extract_candidate(c1, p1, cfg)
    assert s1.sample_id == s1b.sample_id


def test_rc1_builder_fails_closed_on_duplicate_sample_id(tmp_path, monkeypatch):
    cfg = load_dataset_config("dataset")
    p = _make_prep()
    c = _cand("kep000000001-bls-0001-a")
    item = {"candidate": c, "preprocessed": p, "match_result": None}
    import astrotransit.dataset.builder as b

    orig = b.extract_candidate

    def fake(*args, **kwargs):
        r = orig(*args, **kwargs)
        r.sample_id = "dup"
        r.metadata["sample_id"] = "dup"
        return r

    monkeypatch.setattr(b, "extract_candidate", fake)
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        build_dataset(
            [item, item],
            dataset_config=cfg,
            out_dir=tmp_path,
            dataset_id="rc1",
            official_pilot=False,
        )


def test_rc2_scientific_eligibility_preserved_on_split_exclusion(tmp_path):
    cfg = load_dataset_config("dataset")
    cfg = cfg.__class__(
        **{
            **cfg.__dict__,
            "allow_small_dataset": False,
            "min_observations": 50,
            "max_empty_bin_fraction": 1.0,
        }
    )
    p = _make_prep(kepid=123)
    c = _cand("kep000000123-bls-0001-a")
    from astrotransit.matching.models import CandidateMatchResult, MatchEvidence

    ev = MatchEvidence(
        kepid=123,
        kepoi_name="K00001.01",
        koi_disposition="CANDIDATE",
        koi_pdisposition="CANDIDATE",
        candidate_period_days=1.0,
        koi_period_days=1.0,
        period_relation="P",
        period_abs_frac_diff=0.0,
        period_match=True,
        candidate_epoch_bkjd=0.5,
        koi_time0bk=0.5,
        epoch_offset_days=0.0,
        epoch_phase_offset_days=0.0,
        epoch_match=True,
        epoch_comparison_performed=True,
        epoch_gate_reason=None,
        candidate_duration_hours=2.0,
        koi_duration_hours=2.0,
        duration_abs_frac_diff=0.0,
        duration_match=True,
        score=1.0,
        score_components={},
        score_complete=True,
    )
    mr = CandidateMatchResult(
        candidate_id=c.candidate_id,
        target_id=123,
        outcome="matched",
        best_match=ev,
        all_evidence=[ev],
        reasons=[],
    )
    item = {"candidate": c, "preprocessed": p, "match_result": mr}
    build_dataset(
        [item],
        dataset_config=cfg,
        out_dir=tmp_path,
        dataset_id="rc2",
        official_pilot=False,
    )
    import pandas as pd

    s = pd.read_csv(tmp_path / "samples_metadata.csv")
    assert "scientific_label_eligible" in s.columns
    assert bool(s.loc[0, "scientific_label_eligible"]) is True
    assert bool(s.loc[0, "included_in_supervised_arrays"]) is False


def test_rc3_combine_preserves_time_order_and_provenance():
    p1 = _make_prep(kepid=1, quarter=1, sha="1" * 64, t0=0.0)
    p2 = _make_prep(kepid=1, quarter=2, sha="2" * 64, t0=20.0)
    c = combine_preprocessing_results([p2, p1])
    assert c.kepid == 1
    assert c.summary["discovery_mode"] == "unified_d008"
    assert c.summary["n_source_files"] == 2
    assert np.all(np.diff(c.combined_time_bkjd) >= 0)
    assert len(c.combined_time_bkjd) == 240
    assert set(c.summary["source_fits_sha256s"]) == {"1" * 64, "2" * 64}


def test_rc1_bls_candidate_id_deterministic_and_distinct_ephemerides():
    from astrotransit.preprocessing.models import PreprocessingConfig, PreprocessingResult
    from astrotransit.search.bls import search_bls_from_preprocessing
    from astrotransit.search.models import BLSSearchConfig

    n = 500
    time = np.linspace(0, 50, n)
    flux = np.ones(n)
    # inject two different simple dips
    for t0, per, dur in [(5.0, 5.0, 0.1), (7.0, 7.7, 0.08)]:
        phase = ((time - t0 + 0.5 * per) % per) - 0.5 * per
        flux[np.abs(phase) < dur / 2] -= 0.01
    prep = PreprocessingResult(
        source_path=Path("a.fits"), source_sha256="a" * 64, kepid=1, quarter_header=1,
        config=PreprocessingConfig(), time_bkjd=time, raw_flux=flux, raw_flux_err=np.full(n, 0.001),
        quality=np.zeros(n, dtype=int), quality_column="SAP_QUALITY", cadenceno=None,
        quarter=np.ones(n, dtype=int), segment_id=np.zeros(n, dtype=int),
        is_valid=np.ones(n, dtype=bool), exclusion_reason=np.array([""] * n, dtype=object),
        normalized_flux=flux, detrended_flux=flux, combined_time_bkjd=time, combined_flux=flux,
        combined_flux_err=np.full(n, 0.001), combined_segment_id=np.zeros(n, dtype=int),
        combined_quality=np.zeros(n, dtype=int), combined_quarter=np.ones(n, dtype=int),
        combined_cadenceno=None, segments=[], summary={},
    )
    cfg = BLSSearchConfig(period_min_days=1.0, period_max_days=20.0, top_n_peaks=3)
    r1 = search_bls_from_preprocessing(prep, cfg)
    r2 = search_bls_from_preprocessing(prep, cfg)
    ids1 = [c.candidate_id for c in r1.candidates]
    ids2 = [c.candidate_id for c in r2.candidates]
    assert ids1 == ids2
    assert len(set(ids1)) == len(ids1)
    # different ephemerides should not be collapsed if present
    if len(r1.candidates) >= 2:
        keys = {
            (
                round(c.period_days, 6),
                round(c.epoch_bkjd, 6),
                round(c.duration_hours, 6),
            )
            for c in r1.candidates
        }
        assert len(keys) == len(r1.candidates)


def test_rc3_combine_preserves_segment_ids_and_gaps():
    p1 = _make_prep(kepid=1, quarter=1, sha="1" * 64, t0=0.0)
    p2 = _make_prep(kepid=1, quarter=2, sha="2" * 64, t0=100.0)  # large gap
    c = combine_preprocessing_results([p1, p2])
    assert np.all(np.diff(c.combined_time_bkjd) >= 0)
    # gap preserved - no points fabricated between 10 and 100
    assert not np.any((c.combined_time_bkjd > 10.5) & (c.combined_time_bkjd < 99.5))
    assert len(np.unique(c.combined_segment_id)) >= 2
    assert set(np.unique(c.combined_quarter).tolist()) == {1, 2}


def _make_prep_with_identity(
    *, kepid, quarter, sha, expected_kepid, validated, status, mode, path=None, t0=0.0
):
    p = _make_prep(kepid=kepid, quarter=quarter, sha=sha, t0=t0)
    ident = {
        "expected_kepid": expected_kepid,
        "observed_kepid": kepid,
        "validated": validated,
        "status": status,
        "mode": mode,
    }
    p.summary = {**(p.summary or {}), "target_identity_validation": ident}
    if path is not None:
        p.source_path = Path(path)
    return p


def test_combine_preserves_per_source_identity_reports():
    p1 = _make_prep_with_identity(
        kepid=100, quarter=1, sha="1" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/kplr000000100-1_llc.fits", t0=0.0,
    )
    p2 = _make_prep_with_identity(
        kepid=100, quarter=2, sha="2" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/kplr000000100-2_llc.fits", t0=20.0,
    )
    combined = combine_preprocessing_results([p1, p2])
    reports = combined.summary.get("source_identity_reports")
    assert isinstance(reports, list)
    assert len(reports) == 2
    by_sha = {r["source_sha256"]: r for r in reports}
    assert by_sha["1" * 64]["expected_kepid"] == 100
    assert by_sha["1" * 64]["observed_kepid"] == 100
    assert by_sha["1" * 64]["validated"] is True
    assert by_sha["1" * 64]["status"] == "match"
    assert by_sha["1" * 64]["mode"] == "target_validated"
    assert by_sha["1" * 64]["source_path"].endswith("kplr000000100-1_llc.fits")
    assert by_sha["2" * 64]["source_sha256"] == "2" * 64


def test_collect_identity_reports_expands_combined_sources():
    from astrotransit.dataset.builder import _collect_identity_reports

    p1 = _make_prep_with_identity(
        kepid=100, quarter=1, sha="1" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/a.fits", t0=0.0,
    )
    p2 = _make_prep_with_identity(
        kepid=100, quarter=2, sha="2" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/b.fits", t0=20.0,
    )
    combined = combine_preprocessing_results([p1, p2])
    reports = _collect_identity_reports([{"preprocessed": combined}])
    assert len(reports) == 2
    paths = {r["source_path"] for r in reports}
    assert paths == {str(Path("data/raw/kepler/a.fits")), str(Path("data/raw/kepler/b.fits"))}
    assert all(r["validated"] is True and r["status"] == "match" for r in reports)


def test_collect_identity_reports_dedups_same_combined_result():
    from astrotransit.dataset.builder import _collect_identity_reports

    p1 = _make_prep_with_identity(
        kepid=100, quarter=1, sha="1" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/a.fits", t0=0.0,
    )
    p2 = _make_prep_with_identity(
        kepid=100, quarter=2, sha="2" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/b.fits", t0=20.0,
    )
    combined = combine_preprocessing_results([p1, p2])
    reports = _collect_identity_reports([{"preprocessed": combined}, {"preprocessed": combined}])
    assert len(reports) == 2


def test_official_pilot_rejects_combined_with_bad_source_identity(tmp_path):
    from astrotransit.dataset.builder import OfficialPilotIdentityError
    from astrotransit.matching.models import CandidateMatchResult, MatchEvidence

    good = _make_prep_with_identity(
        kepid=100, quarter=1, sha="1" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/good.fits", t0=0.0,
    )
    bad = _make_prep_with_identity(
        kepid=100, quarter=2, sha="2" * 64, expected_kepid=100,
        validated=False, status="not_validated", mode="inspection_only",
        path="data/raw/kepler/bad.fits", t0=20.0,
    )
    combined = combine_preprocessing_results([good, bad])
    c = BLSCandidate(
        candidate_id="kep000000100-bls-0001-a", target_id=100, period_days=1.0, epoch_bkjd=0.5,
        duration_hours=2.0, power=10.0, depth=0.01, snr=5.0, n_transits_observed=3,
        n_points_in_transit=20, v_shape_metric=None, astropy_depth_snr=5.0, transit_snr=5.0,
        statistics={}, quality_flags=[], ambiguity_flags=[], provenance={},
    )
    ev = MatchEvidence(
        kepid=100,
        kepoi_name="K00001.01",
        koi_disposition="CANDIDATE",
        koi_pdisposition="CANDIDATE",
        candidate_period_days=1.0, koi_period_days=1.0, period_relation="P",
        period_abs_frac_diff=0.0, period_match=True,
        candidate_epoch_bkjd=0.5, koi_time0bk=0.5, epoch_offset_days=0.0,
        epoch_phase_offset_days=0.0, epoch_match=True, epoch_comparison_performed=True,
        epoch_gate_reason=None, candidate_duration_hours=2.0, koi_duration_hours=2.0,
        duration_abs_frac_diff=0.0, duration_match=True, score=1.0, score_components={},
        score_complete=True,
    )
    mr = CandidateMatchResult(
        candidate_id=c.candidate_id, target_id=100, outcome="matched",
        best_match=ev, all_evidence=[ev], reasons=[],
    )
    item = {"candidate": c, "preprocessed": combined, "match_result": mr}
    with pytest.raises(OfficialPilotIdentityError):
        build_dataset(
            [item],
            dataset_config=load_dataset_config("dataset"),
            out_dir=tmp_path,
            official_pilot=True,
        )


def test_non_combined_identity_behavior_unchanged():
    from astrotransit.dataset.builder import _collect_identity_reports

    p = _make_prep_with_identity(
        kepid=123, quarter=1, sha="a" * 64, expected_kepid=123,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/single.fits", t0=0.0,
    )
    reports = _collect_identity_reports([{"preprocessed": p}])
    assert len(reports) == 1
    r = reports[0]
    assert r["source_path"].endswith("single.fits")
    assert r["source_sha256"] == "a" * 64
    assert r["observed_kepid"] == 123
    assert r["expected_kepid"] == 123
    assert r["validated"] is True
    assert r["status"] == "match"
    assert r["mode"] == "target_validated"


def _official_item_from_combined(combined, kepid=100):
    from astrotransit.matching.models import CandidateMatchResult, MatchEvidence

    c = BLSCandidate(
        candidate_id=f"kep{int(kepid):09d}-bls-0001-a",
        target_id=kepid,
        period_days=1.0,
        epoch_bkjd=0.5,
        duration_hours=2.0,
        power=10.0,
        depth=0.01,
        snr=5.0,
        n_transits_observed=3,
        n_points_in_transit=20,
        v_shape_metric=None,
        astropy_depth_snr=5.0,
        transit_snr=5.0,
        statistics={},
        quality_flags=[],
        ambiguity_flags=[],
        provenance={},
    )
    ev = MatchEvidence(
        kepid=kepid,
        kepoi_name="K00001.01",
        koi_disposition="CANDIDATE",
        koi_pdisposition="CANDIDATE",
        candidate_period_days=1.0,
        koi_period_days=1.0,
        period_relation="P",
        period_abs_frac_diff=0.0,
        period_match=True,
        candidate_epoch_bkjd=0.5,
        koi_time0bk=0.5,
        epoch_offset_days=0.0,
        epoch_phase_offset_days=0.0,
        epoch_match=True,
        epoch_comparison_performed=True,
        epoch_gate_reason=None,
        candidate_duration_hours=2.0,
        koi_duration_hours=2.0,
        duration_abs_frac_diff=0.0,
        duration_match=True,
        score=1.0,
        score_components={},
        score_complete=True,
    )
    mr = CandidateMatchResult(
        candidate_id=c.candidate_id,
        target_id=kepid,
        outcome="matched",
        best_match=ev,
        all_evidence=[ev],
        reasons=[],
    )
    return {"candidate": c, "preprocessed": combined, "match_result": mr}


def test_official_pilot_rejects_empty_source_identity_reports(tmp_path):
    from astrotransit.dataset.builder import OfficialPilotIdentityError

    good = _make_prep_with_identity(
        kepid=100, quarter=1, sha="1" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/good.fits", t0=0.0,
    )
    combined = combine_preprocessing_results([good])
    combined.summary["source_identity_reports"] = []
    item = _official_item_from_combined(combined)
    with pytest.raises(OfficialPilotIdentityError):
        build_dataset(
            [item], dataset_config=load_dataset_config("dataset"),
            out_dir=tmp_path, official_pilot=True,
        )


def test_official_pilot_rejects_malformed_source_identity_reports(tmp_path):
    from astrotransit.dataset.builder import OfficialPilotIdentityError

    good = _make_prep_with_identity(
        kepid=100, quarter=1, sha="1" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/good.fits", t0=0.0,
    )
    combined = combine_preprocessing_results([good])
    combined.summary["source_identity_reports"] = ["not-a-dict", 123]
    item = _official_item_from_combined(combined)
    with pytest.raises(OfficialPilotIdentityError):
        build_dataset(
            [item], dataset_config=load_dataset_config("dataset"),
            out_dir=tmp_path, official_pilot=True,
        )


def test_malformed_source_reports_without_paths_not_collapsed():
    from astrotransit.dataset.builder import _collect_identity_reports

    good = _make_prep_with_identity(
        kepid=100, quarter=1, sha="1" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/good.fits", t0=0.0,
    )
    combined = combine_preprocessing_results([good])
    combined.summary["source_identity_reports"] = [
        {"source_path": "", "validated": False, "status": "not_validated"},
        {"source_path": "", "validated": False, "status": "not_validated"},
        "bad-entry",
    ]
    reports = _collect_identity_reports([{"preprocessed": combined}])
    assert len(reports) == 3
    assert all(r["validated"] is False for r in reports)
    assert all(r["status"] == "not_validated" for r in reports)


def test_official_pilot_rejects_mixed_valid_and_missing_identity(tmp_path):
    from astrotransit.dataset.builder import OfficialPilotIdentityError

    valid = _make_prep_with_identity(
        kepid=100, quarter=1, sha="1" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/good.fits", t0=0.0,
    )
    missing = _make_prep(kepid=100, quarter=2, sha="2" * 64, t0=20.0)
    missing.summary = {}  # missing target_identity_validation
    missing.source_path = Path("data/raw/kepler/missing.fits")
    combined = combine_preprocessing_results([valid, missing])
    item = _official_item_from_combined(combined)
    with pytest.raises(OfficialPilotIdentityError):
        build_dataset(
            [item], dataset_config=load_dataset_config("dataset"),
            out_dir=tmp_path, official_pilot=True,
        )


def test_official_pilot_accepts_valid_combined_source_reports(tmp_path):
    good1 = _make_prep_with_identity(
        kepid=100, quarter=1, sha="1" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/good1.fits", t0=0.0,
    )
    good2 = _make_prep_with_identity(
        kepid=100, quarter=2, sha="2" * 64, expected_kepid=100,
        validated=True, status="match", mode="target_validated",
        path="data/raw/kepler/good2.fits", t0=20.0,
    )
    combined = combine_preprocessing_results([good1, good2])
    item = _official_item_from_combined(combined)
    # Should not raise identity enforcement; may raise later for dataset/split reasons,
    # but identity gate must pass. Use non-official out dir and catch non-identity errors.
    try:
        build_dataset(
            [item], dataset_config=load_dataset_config("dataset"),
            out_dir=tmp_path, official_pilot=True,
        )
    except Exception as exc:
        from astrotransit.dataset.builder import OfficialPilotIdentityError
        assert not isinstance(exc, OfficialPilotIdentityError), exc


def _official_item_from_combined_custom(
    combined,
    *,
    kepid=100,
    candidate_id="kep000000100-bls-0001-a",
    period_days=1.0,
    epoch_bkjd=0.5,
    duration_hours=2.0,
    koi_name="K00001.01",
):
    from astrotransit.matching.models import CandidateMatchResult, MatchEvidence

    c = BLSCandidate(
        candidate_id=candidate_id,
        target_id=kepid,
        period_days=period_days,
        epoch_bkjd=epoch_bkjd,
        duration_hours=duration_hours,
        power=10.0,
        depth=0.01,
        snr=5.0,
        n_transits_observed=3,
        n_points_in_transit=20,
        v_shape_metric=None,
        astropy_depth_snr=5.0,
        transit_snr=5.0,
        statistics={},
        quality_flags=[],
        ambiguity_flags=[],
        provenance={"source": "test"},
    )
    ev = MatchEvidence(
        kepid=kepid,
        kepoi_name=koi_name,
        koi_disposition="CANDIDATE",
        koi_pdisposition="CANDIDATE",
        candidate_period_days=period_days,
        koi_period_days=period_days,
        period_relation="P",
        period_abs_frac_diff=0.0,
        period_match=True,
        candidate_epoch_bkjd=epoch_bkjd,
        koi_time0bk=epoch_bkjd,
        epoch_offset_days=0.0,
        epoch_phase_offset_days=0.0,
        epoch_match=True,
        epoch_comparison_performed=True,
        epoch_gate_reason=None,
        candidate_duration_hours=duration_hours,
        koi_duration_hours=duration_hours,
        duration_abs_frac_diff=0.0,
        duration_match=True,
        score=1.0,
        score_components={},
        score_complete=True,
    )
    mr = CandidateMatchResult(
        candidate_id=c.candidate_id,
        target_id=kepid,
        outcome="matched",
        best_match=ev,
        all_evidence=[ev],
        reasons=[],
    )
    return {"candidate": c, "preprocessed": combined, "match_result": mr}


def test_official_pilot_build_succeeds_for_unified_combined_multi_candidate(tmp_path):
    """Regression for RC-3 recovery failure at derived identity enforcement.

    Proves official-pilot build passes when a unified CombinedPreprocessingResult
    (multiple source FITS) carries valid per-source identity evidence and multiple
    candidates share that combined result.
    """
    from dataclasses import replace

    good1 = _make_prep_with_identity(
        kepid=100,
        quarter=1,
        sha="1" * 64,
        expected_kepid=100,
        validated=True,
        status="match",
        mode="target_validated",
        path="data/raw/kepler/kplr000000100-2009166043257_llc.fits",
        t0=0.0,
    )
    good2 = _make_prep_with_identity(
        kepid=100,
        quarter=2,
        sha="2" * 64,
        expected_kepid=100,
        validated=True,
        status="match",
        mode="target_validated",
        path="data/raw/kepler/kplr000000100-2009259160929_llc.fits",
        t0=20.0,
    )
    combined = combine_preprocessing_results([good1, good2])

    # Two candidates sharing the same unified combined preprocessing result.
    item1 = _official_item_from_combined_custom(
        combined,
        kepid=100,
        candidate_id="kep000000100-bls-0001-aabbccddeeff1122",
        period_days=1.0,
        epoch_bkjd=0.5,
        duration_hours=2.0,
        koi_name="K00001.01",
    )
    item2 = _official_item_from_combined_custom(
        combined,
        kepid=100,
        candidate_id="kep000000100-bls-0002-1122334455667788",
        period_days=2.0,
        epoch_bkjd=1.0,
        duration_hours=2.5,
        koi_name="K00001.02",
    )

    cfg = load_dataset_config("dataset")
    # Allow small dataset so this test exercises identity+build boundary, not split feasibility.
    cfg = replace(cfg, allow_small_dataset=True, min_targets_per_class_per_split=0)

    report = build_dataset(
        [item1, item2],
        dataset_config=cfg,
        out_dir=tmp_path,
        official_pilot=True,
    )

    # No OfficialPilotIdentityError was raised (would have aborted above).
    # Build completed through identity gate; extraction outcomes may vary by config/data.
    assert report.counts["n_input_items"] == 2

    # Source identity reports preserved (no collapse/loss) in written audit manifest.
    audit = __import__("json").loads((tmp_path / "audit_report.json").read_text(encoding="utf-8"))
    identity_reports = audit.get("input_identity_reports", [])
    assert len(identity_reports) == 2
    srcs = {r["source_path"] for r in identity_reports}
    assert len(srcs) == 2
    assert any("2009166043257" in s for s in srcs)
    assert any("2009259160929" in s for s in srcs)
    assert all(r["validated"] is True for r in identity_reports)
    assert all(r["status"] == "match" for r in identity_reports)
    assert all(int(r["expected_kepid"]) == 100 for r in identity_reports)
    assert all(int(r["observed_kepid"]) == 100 for r in identity_reports)
    tiv = audit.get("target_identity_validation", {})
    assert tiv.get("all_inputs_validated") is True
    assert tiv.get("n_inputs") == 2
    assert tiv.get("n_validated_match") == 2

    # Multiple candidates sharing one combined result do not create duplicate identity handling.
    import csv

    with (tmp_path / "samples_metadata.csv").open(encoding="utf-8", newline="") as f:
        sample_ids = [row["sample_id"] for row in csv.DictReader(f)]
    assert len(sample_ids) == 2
    assert len(set(sample_ids)) == 2


def test_legacy_workflow_identity_defaults_fail_closed(tmp_path, monkeypatch):
    # Actual workflow code path: missing validated/status in preprocessing identity
    # evidence must produce fail-closed identity reports.
    import argparse
    import json
    import types

    from astrotransit.preprocessing.models import PreprocessingConfig, PreprocessingResult

    # Minimal fake manifest integrity
    dm_path = tmp_path / "dm.json"
    fits_path = tmp_path / "kplr000000100-2020000000000_llc.fits"
    fits_path.write_bytes(b"fake")
    dm = {
        "manifest_type": "pilot_download_manifest",
        "products": [{
            "requested_kepid": 100, "quarter": 1, "status": "verified",
            "local_path": str(fits_path), "sha256": "a" * 64,
            "productFilename": fits_path.name,
            "fits_validation": {"header_kepid": 100, "header_quarter": 1},
        }],
    }
    dm_path.write_text(json.dumps(dm), encoding="utf-8")

    n = 120
    time = np.linspace(0, 10, n)
    prep = PreprocessingResult(
        source_path=fits_path, source_sha256="a" * 64, kepid=100, quarter_header=1,
        config=PreprocessingConfig(),
        time_bkjd=time,
        raw_flux=np.zeros(n),
        raw_flux_err=np.full(n, 0.001),
        quality=np.zeros(n, dtype=int), quality_column="SAP_QUALITY", cadenceno=None,
        quarter=np.full(n, 1, dtype=int), segment_id=np.zeros(n, dtype=int),
        is_valid=np.ones(n, dtype=bool), exclusion_reason=np.array([""] * n, dtype=object),
        normalized_flux=np.zeros(n), detrended_flux=np.zeros(n),
        combined_time_bkjd=time, combined_flux=np.zeros(n), combined_flux_err=np.full(n, 0.001),
        combined_segment_id=np.zeros(n, dtype=int), combined_quality=np.zeros(n, dtype=int),
        combined_quarter=np.full(n, 1, dtype=int), combined_cadenceno=None,
        segments=[],
        summary={"target_identity_validation": {"expected_kepid": 100, "observed_kepid": 100}},
    )

    captured = {}

    class DummyCfg:
        def __init__(self):
            self.__dict__ = {}

    def fake_preprocess(*args, **kwargs):
        return prep

    def fake_build_dataset(items, **kwargs):
        captured["identity_reports"] = kwargs.get("input_identity_reports")
        raise RuntimeError("stop-after-capture")

    monkeypatch.setattr("astrotransit.pilot.acquisition.verify_download_manifest_integrity",
                        lambda *a, **k: {"ok": True, "manifest": dm, "actual_sha256": "x"})
    monkeypatch.setattr("astrotransit.data.fits_reader.sha256_file", lambda *a, **k: "a" * 64)
    monkeypatch.setattr(
        "astrotransit.preprocessing.pipeline.load_preprocessing_config",
        lambda *a, **k: DummyCfg(),
    )
    monkeypatch.setattr(
        "astrotransit.preprocessing.pipeline.preprocess_lightcurve_file",
        fake_preprocess,
    )
    monkeypatch.setattr(
        "astrotransit.search.bls.search_bls_from_preprocessing",
        lambda *a, **k: types.SimpleNamespace(candidates=[]),
    )
    monkeypatch.setattr("astrotransit.search.config.load_search_config", lambda *a, **k: DummyCfg())
    monkeypatch.setattr("astrotransit.matching.load_matching_config", lambda *a, **k: DummyCfg())
    monkeypatch.setattr(
        "astrotransit.matching.match_bls_candidates",
        lambda *a, **k: types.SimpleNamespace(results=[]),
    )
    monkeypatch.setattr("astrotransit.dataset.load_dataset_config", lambda *a, **k: DummyCfg())
    monkeypatch.setattr("astrotransit.dataset.build_dataset", fake_build_dataset)

    from scripts.pilot_workflow import _cmd_process_local

    args = argparse.Namespace(
        fits=[str(fits_path)],
        koi_catalogue=str(tmp_path / "koi.csv"),
        out_dir=str(tmp_path / "out"),
        dataset_id="t", dataset_config="dataset", preprocessing_config="preprocessing",
        search_config="search",
        matching_config="matching",
        expected_kepid=[100],
        target_manifest=None,
        non_pilot_experimental=False, download_manifest=str(dm_path), download_manifest_sha256=None,
    )
    (tmp_path / "koi.csv").write_text("kepid\n100\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="stop-after-capture"):
        _cmd_process_local(args)
    reps = captured["identity_reports"]
    assert reps is not None and len(reps) == 1
    assert reps[0]["validated"] is False
    assert reps[0]["status"] == "not_validated"
