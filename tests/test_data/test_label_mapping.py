"""Tests for D-001 label mapping (approved 2026-11-27)."""

from __future__ import annotations

import pandas as pd
import pytest

from astrotransit.data.label_mapping import (
    MANDATORY_NON_FEATURE_COLUMNS,
    LabelMappingError,
    apply_label_mapping,
    get_model_feature_columns,
    load_label_mapping_policy,
    map_disposition,
)


@pytest.fixture(scope="module")
def policy():
    return load_label_mapping_policy("label_mapping")


def test_policy_metadata(policy):
    assert policy["decision_id"] == "D-001"
    assert policy["status"] == "approved"
    assert policy["source_field"] == "koi_pdisposition"
    assert "koi_score" in policy["model_input_exclude_columns"]


def test_candidate_maps_to_positive(policy):
    res = map_disposition("CANDIDATE", policy)
    assert res.status == "mapped"
    assert res.label == 1
    assert res.class_name == "candidate_like"


def test_false_positive_maps_to_negative(policy):
    res = map_disposition("FALSE POSITIVE", policy)
    assert res.status == "mapped"
    assert res.label == 0
    assert res.class_name == "false_positive_like"


def test_not_dispositioned_excluded(policy):
    res = map_disposition("NOT DISPOSITIONED", policy)
    assert res.status == "excluded"
    assert res.label is None
    assert res.class_name is None


def test_missing_value_fails_closed(policy):
    with pytest.raises(LabelMappingError):
        map_disposition(None, policy)
    with pytest.raises(LabelMappingError):
        map_disposition(float("nan"), policy)


def test_unexpected_category_fails_closed(policy):
    with pytest.raises(LabelMappingError):
        map_disposition("CONFIRMED", policy)  # not in koi_pdisposition policy
    with pytest.raises(LabelMappingError):
        map_disposition("SOMETHING_ELSE", policy)


def test_confirmed_koi_disposition_does_not_override_candidate(policy):
    df = pd.DataFrame(
        {
            "kepid": [1],
            "kepoi_name": ["K00001.01"],
            "koi_disposition": ["CONFIRMED"],
            "koi_pdisposition": ["CANDIDATE"],
        }
    )
    out, report = apply_label_mapping(df, policy)
    assert out.loc[0, "label"] == 1
    assert out.loc[0, "label_class"] == "candidate_like"
    assert report["mapped_rows"] == 1


def test_confirmed_koi_disposition_does_not_override_false_positive(policy):
    df = pd.DataFrame(
        {
            "kepid": [2],
            "kepoi_name": ["K00002.01"],
            "koi_disposition": ["CONFIRMED"],
            "koi_pdisposition": ["FALSE POSITIVE"],
        }
    )
    out, report = apply_label_mapping(df, policy)
    assert out.loc[0, "label"] == 0
    assert out.loc[0, "label_class"] == "false_positive_like"
    assert report["mapped_rows"] == 1


def test_koi_score_excluded_from_model_features(policy):
    cols = [
        "kepid",
        "koi_period",
        "koi_duration",
        "koi_depth",
        "koi_score",
        "koi_time0bk",
        "pdcsap_flux_norm",
    ]
    features = get_model_feature_columns(cols, policy)
    assert "koi_score" not in features
    # Catalogue ephemeris fields are also excluded from CNN features (D-002/D-003 hardening).
    assert "koi_period" not in features
    assert "koi_time0bk" not in features
    assert "koi_duration" not in features
    assert "koi_depth" not in features
    assert features == ["pdcsap_flux_norm"]


def test_all_prohibited_columns_excluded_from_model_features(policy):
    prohibited = [
        "koi_score",
        "koi_pdisposition",
        "koi_disposition",
        "koi_period",
        "koi_time0bk",
        "koi_duration",
        "koi_depth",
        "kepid",
        "kepoi_name",
        "label",
        "label_class",
        "label_status",
        "label_reason",
    ]
    # All prohibited columns present, plus safe light-curve-derived placeholders.
    cols = prohibited + ["pdcsap_flux_norm", "time_bkjd"]
    features = get_model_feature_columns(cols, policy)
    for col in prohibited:
        assert col not in features, f"{col} must not be a model feature"
    assert features == ["pdcsap_flux_norm", "time_bkjd"]
    assert tuple(prohibited) == MANDATORY_NON_FEATURE_COLUMNS


def test_apply_label_mapping_reports_exclusions(policy):
    df = pd.DataFrame(
        {
            "kepid": [1, 2, 3],
            "kepoi_name": ["K00001.01", "K00002.01", "K00003.01"],
            "koi_disposition": ["CONFIRMED", "FALSE POSITIVE", "CANDIDATE"],
            "koi_pdisposition": ["CANDIDATE", "FALSE POSITIVE", "NOT DISPOSITIONED"],
        }
    )
    out, report = apply_label_mapping(df, policy)
    assert report["mapped_rows"] == 2
    assert report["excluded_rows"] == 1
    assert out.loc[2, "label_status"] == "excluded"