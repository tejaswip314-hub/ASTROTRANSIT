"""Tests for post-discovery KOI matching (D-011)."""

from __future__ import annotations

import pandas as pd
import pytest

from astrotransit.matching.matcher import MatchingError, match_bls_candidates
from astrotransit.matching.models import MatchingConfig
from astrotransit.search.models import BLSCandidate


def make_candidate(**kw):
    d = dict(
        candidate_id="cand-1",
        target_id=100,
        period_days=10.0,
        epoch_bkjd=100.0,
        duration_hours=3.0,
        power=10.0,
        depth=0.001,
        snr=5.0,
        n_transits_observed=3,
        n_points_in_transit=30,
        v_shape_metric=None,
    )
    d.update(kw)
    return BLSCandidate(**d)


def make_koi(rows):
    return pd.DataFrame(rows)


def base_cfg(**kw):
    d = dict(
        epoch_unit_verified=True,
        require_epoch_verification=True,
        tolerances_validated=False,
        period_tolerance_frac=0.01,
        alias_period_tolerance_frac=0.01,
        epoch_tolerance_days=0.5,
        duration_tolerance_frac=0.25,
        allow_aliases=(1.0, 2.0, 0.5),
        ambiguous_margin=0.10,
    )
    d.update(kw)
    return MatchingConfig(**d)


def test_exact_same_target_match():
    cand = make_candidate(target_id=100, period_days=10.0, epoch_bkjd=100.0, duration_hours=3.0)
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K00100.01",
                "koi_disposition": "CONFIRMED",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    report = match_bls_candidates([cand], koi, base_cfg())
    assert report.n_matched == 1
    r = report.results[0]
    assert r.outcome == "matched"
    assert r.best_match.kepoi_name == "K00100.01"
    assert r.best_match.period_match is True
    assert r.best_match.epoch_match is True


def test_different_kepid_rejection():
    cand = make_candidate(target_id=100)
    koi = make_koi(
        [
            {
                "kepid": 999,
                "kepoi_name": "K00999.01",
                "koi_disposition": "FALSE POSITIVE",
                "koi_pdisposition": "FALSE POSITIVE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    report = match_bls_candidates([cand], koi, base_cfg())
    assert report.n_unmatched == 1
    assert report.results[0].outcome == "unmatched"


def test_period_agreement():
    cand = make_candidate(period_days=10.05)  # 0.5% diff
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    report = match_bls_candidates([cand], koi, base_cfg(period_tolerance_frac=0.01))
    assert report.results[0].best_match.period_match is True


def test_common_aliases():
    # candidate found at 2x KOI period
    cand = make_candidate(period_days=20.0, epoch_bkjd=100.0)
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    report = match_bls_candidates([cand], koi, base_cfg())
    ev = report.results[0].best_match
    assert ev.period_match is True
    assert ev.period_relation == "2P"

    cand2 = make_candidate(period_days=5.0, epoch_bkjd=100.0)
    report2 = match_bls_candidates([cand2], koi, base_cfg())
    assert report2.results[0].best_match.period_relation == "P/2"


def test_epoch_agreement_and_disagreement():
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    cand_ok = make_candidate(period_days=10.0, epoch_bkjd=100.2)
    r_ok = match_bls_candidates([cand_ok], koi, base_cfg(epoch_tolerance_days=0.5)).results[0]
    assert r_ok.best_match.epoch_match is True
    assert r_ok.outcome == "matched"

    cand_bad = make_candidate(period_days=10.0, epoch_bkjd=103.0)
    r_bad = match_bls_candidates([cand_bad], koi, base_cfg(epoch_tolerance_days=0.5)).results[0]
    assert r_bad.best_match.epoch_match is False
    assert r_bad.outcome == "ambiguous"
    assert "period_match_but_epoch_mismatch" in r_bad.reasons


def test_duration_agreement_and_disagreement():
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    cand_ok = make_candidate(duration_hours=3.5)  # within 25%
    ev_ok = match_bls_candidates([cand_ok], koi, base_cfg()).results[0].best_match
    assert ev_ok.duration_match is True
    cand_bad = make_candidate(duration_hours=6.0)
    ev_bad = match_bls_candidates([cand_bad], koi, base_cfg()).results[0].best_match
    assert ev_bad.duration_match is False


def test_multiple_kois_for_one_kepid():
    cand = make_candidate(target_id=100, period_days=10.0, epoch_bkjd=100.0, duration_hours=3.0)
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K00100.01",
                "koi_disposition": "CONFIRMED",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            },
            {
                "kepid": 100,
                "kepoi_name": "K00100.02",
                "koi_disposition": "FALSE POSITIVE",
                "koi_pdisposition": "FALSE POSITIVE",
                "koi_period": 20.0,
                "koi_time0bk": 105.0,
                "koi_duration": 4.0,
            },
        ]
    )
    report = match_bls_candidates([cand], koi, base_cfg())
    r = report.results[0]
    assert r.outcome == "matched"
    assert r.best_match.kepoi_name == "K00100.01"
    assert len(r.all_evidence) == 2


def test_ambiguous_matches():
    cand = make_candidate(target_id=100, period_days=10.0, epoch_bkjd=100.0, duration_hours=3.0)
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            },
            {
                "kepid": 100,
                "kepoi_name": "K2",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.01,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            },
        ]
    )
    report = match_bls_candidates([cand], koi, base_cfg(ambiguous_margin=0.5))
    assert report.results[0].outcome == "ambiguous"


def test_unmatched_candidates():
    cand = make_candidate(target_id=100, period_days=10.0)
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 30.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    report = match_bls_candidates([cand], koi, base_cfg())
    assert report.results[0].outcome == "unmatched"
    assert report.n_unmatched == 1


def test_missing_catalogue_values():
    cand = make_candidate(target_id=100, period_days=10.0)
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": None,
                "koi_time0bk": None,
                "koi_duration": None,
            }
        ]
    )
    report = match_bls_candidates([cand], koi, base_cfg())
    r = report.results[0]
    assert r.outcome == "unmatched"
    ev = r.best_match
    assert "missing_koi_period" in ev.notes
    assert ev.epoch_comparison_performed is False


def test_unverified_epoch_unit_gate():
    cand = make_candidate(target_id=100, period_days=10.0, epoch_bkjd=100.0)
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    cfg = base_cfg(epoch_unit_verified=False, require_epoch_verification=True)
    report = match_bls_candidates([cand], koi, cfg)
    r = report.results[0]
    assert r.outcome == "ambiguous"
    assert r.best_match.epoch_comparison_performed is False
    assert r.best_match.epoch_gate_reason == "epoch_unit_not_verified"
    assert any("epoch_unit_not_verified" in w for w in report.warnings)


def test_no_catalogue_information_entering_bls_search():
    import inspect

    import astrotransit.search.bls as bls

    src = inspect.getsource(bls).lower()
    forbidden = [
        "koi_period",
        "koi_time0bk",
        "koi_duration",
        "koi_disposition",
        "koi_pdisposition",
        "koi_catalogue",
    ]
    for token in forbidden:
        assert token not in src


def test_no_matching_fields_entering_cnn_features():
    # Catalogue ephemeris/labels must not be CNN features (D-001/D-002/D-003).
    from astrotransit.data.label_mapping import get_model_feature_columns

    cols = [
        "kepid",
        "period_days",
        "match_score",
        "koi_period",
        "koi_time0bk",
        "koi_duration",
        "matched_koi",
        "label",
    ]
    allowed = get_model_feature_columns(cols)
    assert "koi_period" not in allowed
    assert "koi_time0bk" not in allowed
    assert "koi_duration" not in allowed
    assert "kepid" not in allowed
    assert "label" not in allowed
    # Matching package must remain separate from model/training code paths.
    import pathlib

    root = pathlib.Path("D:/ASTROTRANSIT/src/astrotransit")
    model_files = list((root / "models").glob("*.py")) if (root / "models").exists() else []
    training_files = list((root / "training").glob("*.py")) if (root / "training").exists() else []
    for p in model_files + training_files:
        text = p.read_text(encoding="utf-8").lower()
        assert "astrotransit.matching" not in text


def test_missing_catalogue_columns_raise():
    cand = make_candidate()
    bad = pd.DataFrame([{"kepid": 100}])
    with pytest.raises(MatchingError):
        match_bls_candidates([cand], bad, base_cfg())


def test_epoch_direct_period_agreement():
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    cand = make_candidate(target_id=100, period_days=10.0, epoch_bkjd=100.0, duration_hours=3.0)
    r = match_bls_candidates([cand], koi, base_cfg()).results[0]
    assert r.outcome == "matched"
    assert r.best_match.epoch_phase_offset_days == pytest.approx(0.0, abs=1e-9)


def test_epoch_offset_one_koi_period_is_consistent():
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    cand = make_candidate(target_id=100, period_days=10.0, epoch_bkjd=110.0, duration_hours=3.0)
    r = match_bls_candidates([cand], koi, base_cfg()).results[0]
    assert r.best_match.epoch_match is True
    assert r.best_match.epoch_phase_offset_days == pytest.approx(0.0, abs=1e-9)


def test_epoch_offset_half_koi_period_is_incompatible():
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    cand = make_candidate(target_id=100, period_days=10.0, epoch_bkjd=105.0, duration_hours=3.0)
    r = match_bls_candidates([cand], koi, base_cfg()).results[0]
    assert r.best_match.epoch_match is False
    assert r.outcome == "ambiguous"


def test_alias_2p_epoch_uses_koi_period_grid():
    # BLS period = 2*KOI period. Epoch shifted by one KOI period is compatible.
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    cand = make_candidate(target_id=100, period_days=20.0, epoch_bkjd=110.0, duration_hours=3.0)
    r = match_bls_candidates([cand], koi, base_cfg()).results[0]
    assert r.best_match.period_relation == "2P"
    assert r.best_match.epoch_match is True
    assert r.best_match.epoch_phase_offset_days == pytest.approx(0.0, abs=1e-9)


def test_alias_2p_epoch_offset_one_candidate_period_is_consistent():
    # candidate period = 20, KOI period = 10; offset by 20 days is 0 mod 10
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    cand = make_candidate(target_id=100, period_days=20.0, epoch_bkjd=120.0, duration_hours=3.0)
    r = match_bls_candidates([cand], koi, base_cfg()).results[0]
    assert r.best_match.period_relation == "2P"
    assert r.best_match.epoch_match is True


def test_alias_half_period_rejects_incompatible_half_phase():
    # BLS period = KOI/2. Epoch at half KOI period is NOT on KOI transit grid.
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    cand = make_candidate(target_id=100, period_days=5.0, epoch_bkjd=105.0, duration_hours=3.0)
    r = match_bls_candidates([cand], koi, base_cfg()).results[0]
    assert r.best_match.period_relation == "P/2"
    assert r.best_match.epoch_match is False
    assert r.outcome == "ambiguous"


def test_alias_half_period_accepts_koi_grid_epoch():
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    cand = make_candidate(target_id=100, period_days=5.0, epoch_bkjd=110.0, duration_hours=3.0)
    r = match_bls_candidates([cand], koi, base_cfg()).results[0]
    assert r.best_match.period_relation == "P/2"
    assert r.best_match.epoch_match is True


def test_incomplete_evidence_score_not_comparable():
    # Missing duration -> score incomplete, not matched as high-confidence complete match
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": None,
            }
        ]
    )
    cand = make_candidate(target_id=100, period_days=10.0, epoch_bkjd=100.0, duration_hours=3.0)
    r = match_bls_candidates([cand], koi, base_cfg()).results[0]
    assert r.best_match.score_complete is False
    assert r.best_match.score_available_components["duration"] is False
    assert "incomplete_evidence_score_not_comparable" in r.best_match.notes
    assert r.outcome == "ambiguous"


def test_duration_contradiction_cannot_be_overridden_by_score():
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    cand = make_candidate(target_id=100, period_days=10.0, epoch_bkjd=100.0, duration_hours=10.0)
    r = match_bls_candidates([cand], koi, base_cfg()).results[0]
    assert r.best_match.period_match is True
    assert r.best_match.epoch_match is True
    assert r.best_match.duration_match is False
    assert r.outcome == "ambiguous"
    assert "period_match_but_duration_mismatch" in r.reasons


def test_epoch_gate_cannot_be_silently_disabled():
    koi = make_koi(
        [
            {
                "kepid": 100,
                "kepoi_name": "K1",
                "koi_disposition": "CANDIDATE",
                "koi_pdisposition": "CANDIDATE",
                "koi_period": 10.0,
                "koi_time0bk": 100.0,
                "koi_duration": 3.0,
            }
        ]
    )
    cand = make_candidate(target_id=100, period_days=10.0, epoch_bkjd=100.0, duration_hours=3.0)
    # Even if require_epoch_verification is False, unverified units must not be compared.
    cfg = base_cfg(epoch_unit_verified=False, require_epoch_verification=False)
    r = match_bls_candidates([cand], koi, cfg).results[0]
    assert r.best_match.epoch_comparison_performed is False
    assert r.outcome == "ambiguous"
    assert "epoch_not_verified_period_only_match" in r.reasons
