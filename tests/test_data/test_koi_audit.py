"""Tests for the Day 2 KOI disposition audit calculations."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "audit_koi_dispositions.py"


@pytest.fixture(scope="module")
def audit_mod():
    spec = importlib.util.spec_from_file_location("audit_koi_dispositions", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def sample_df():
    # Small synthetic fixture - NOT real astronomical observations
    return pd.DataFrame(
        {
            "kepid": [100, 100, 200, 300, 300, 300],
            "kepoi_name": [
                "K00001.01", "K00001.02", "K00002.01",
                "K00003.01", "K00003.02", "K00003.03",
            ],
            "koi_disposition": [
                "CONFIRMED", "CANDIDATE", "FALSE POSITIVE",
                "CONFIRMED", "CANDIDATE", "FALSE POSITIVE",
            ],
            "koi_pdisposition": [
                "CANDIDATE", "CANDIDATE", "FALSE POSITIVE",
                "CONFIRMED", "FALSE POSITIVE", "FALSE POSITIVE",
            ],
            "koi_score": [1.0, 0.8, 0.0, 0.9, None, 0.1],
            "koi_period": [10.0, 20.0, 5.0, 15.0, 30.0, 40.0],
            "koi_duration": [2.0, 3.0, 1.0, 2.5, 4.0, 5.0],
            "koi_depth": [100.0, 200.0, None, 150.0, 300.0, 400.0],
            "koi_time0bk": [170.0, 180.0, 160.0, 175.0, 185.0, 190.0],
            "koi_fpflag_nt": [0, 0, 0, 0, 0, 0],
            "koi_fpflag_ss": [0, 0, 1, 0, 0, 0],
            "koi_fpflag_co": [0, 0, 0, 0, 0, 0],
            "koi_fpflag_ec": [0, 0, 0, 0, 0, 0],
        }
    )


def test_verify_schema_ok(audit_mod, sample_df):
    schema = audit_mod.verify_schema(sample_df, audit_mod.REQUIRED_COLUMNS)
    assert schema["columns_match_expected"] is True
    assert schema["missing_expected_columns"] == []
    assert schema["unexpected_columns"] == []


def test_missingness(audit_mod, sample_df):
    rows = audit_mod.missingness(sample_df, ["koi_score", "koi_depth", "kepid"])
    by_col = {r["column"]: r for r in rows}
    assert by_col["koi_score"]["missing_count"] == 1
    assert by_col["koi_score"]["missing_percent"] == pytest.approx(1 / 6 * 100)
    assert by_col["koi_depth"]["missing_count"] == 1
    assert by_col["kepid"]["missing_count"] == 0


def test_distribution_preserves_values(audit_mod, sample_df):
    dist = audit_mod.distribution(sample_df, "koi_disposition")
    assert dist == {"CONFIRMED": 2, "CANDIDATE": 2, "FALSE POSITIVE": 2}


def test_disagreement(audit_mod, sample_df):
    result = audit_mod.disagreement_analysis(sample_df)
    # Disagreements: row0 CONFIRMED!=CANDIDATE, row4 CANDIDATE!=FALSE POSITIVE
    # row0: CONFIRMED vs CANDIDATE -> disagree
    # row1: CANDIDATE vs CANDIDATE -> same
    # row2: FALSE POSITIVE vs FALSE POSITIVE -> same
    # row3: CONFIRMED vs CONFIRMED -> same
    # row4: CANDIDATE vs FALSE POSITIVE -> disagree
    # row5: FALSE POSITIVE vs FALSE POSITIVE -> same
    assert result["disagree_count"] == 2
    assert result["disagree_percent"] == pytest.approx(2 / 6 * 100)
    assert len(result["sample"]) == 2
    assert result["sample"][0]["kepoi_name"] == "K00001.01"


def test_crosstab(audit_mod, sample_df):
    ct = audit_mod.crosstab_dispositions(sample_df)
    assert ct.loc["CONFIRMED", "CANDIDATE"] == 1
    assert ct.loc["CONFIRMED", "CONFIRMED"] == 1
    assert ct.loc["CANDIDATE", "CANDIDATE"] == 1
    assert ct.loc["CANDIDATE", "FALSE POSITIVE"] == 1
    assert ct.loc["FALSE POSITIVE", "FALSE POSITIVE"] == 2
    assert int(ct.values.sum()) == 6


def test_duplicates_and_multiple_kois(audit_mod, sample_df):
    d = audit_mod.duplicate_analysis(sample_df)
    assert d["unique_kepid_count"] == 3
    assert d["targets_with_multiple_kois"] == 2  # kepid 100 has 2, 300 has 3
    assert d["max_kois_per_target"] == 3
    # 100 has 2, 200 has 1, 300 has 3
    assert d["kois_per_target_distribution"] == {"1": 1, "2": 1, "3": 1}
    assert d["duplicate_kepoi_name_values"] == 0
    assert d["duplicate_kepoi_name_rows"] == 0


def test_build_audit_smoke(audit_mod, sample_df, tmp_path):
    csv = tmp_path / "sample.csv"
    sample_df.to_csv(csv, index=False)
    audit = audit_mod.build_audit(sample_df, csv, manifest_path=None)
    assert audit["snapshot"]["row_count"] == 6
    assert audit["unique_counts"]["unique_kepoi_name"] == 6
    assert audit["disagreement"]["count"] == 2
    assert audit["manifest"]["matches_snapshot"] is None