"""Tests for the KOI catalogue snapshot module."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from astrotransit.data import koi_catalogue as kc


def test_query_contains_required_fields() -> None:
    query = kc.build_query()
    assert query.startswith("select ")
    assert " from cumulative" in query
    for field in kc.REQUIRED_FIELDS:
        assert field in query


def test_query_rejects_invalid_identifier() -> None:
    with pytest.raises(ValueError):
        kc.build_query(fields=("kepid; drop table cumulative",))


def test_sha256_of_empty_bytes() -> None:
    assert kc.sha256_bytes(b"") == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )


@pytest.mark.integration
def test_snapshot_matches_manifest(
    latest_koi_manifest: Path, project_root: Path, load_json
) -> None:
    manifest = load_json(latest_koi_manifest)
    snapshot = project_root / manifest["snapshot"]["path"]
    assert snapshot.is_file(), snapshot

    verification = kc.verify_snapshot(snapshot, latest_koi_manifest)
    assert verification["sha256_match"] is True
    assert verification["size_match"] is True
    assert verification["row_count_match"] is True

    assert manifest["label_policy"]["status"] == "OPEN"
    field_names = {field["name"] for field in manifest["fields"]}
    assert set(kc.DISPOSITION_FIELDS).issubset(field_names)
    assert manifest["checks"]["disposition_fields_are_separate_columns"] is True


@pytest.mark.integration
def test_disposition_columns_are_distinct(
    latest_koi_manifest: Path, project_root: Path, load_json
) -> None:
    manifest = load_json(latest_koi_manifest)
    snapshot = project_root / manifest["snapshot"]["path"]
    frame = pd.read_csv(snapshot, usecols=list(kc.DISPOSITION_FIELDS))
    assert list(frame.columns) == list(kc.DISPOSITION_FIELDS)
    assert frame.shape[1] == 2
