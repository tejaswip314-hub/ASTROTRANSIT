from __future__ import annotations

import pytest

from astrotransit.pilot.manifests import atomic_write_json, read_manifest
from astrotransit.pilot.selection import select_pilot_targets


def test_selects_30_unique_kepids_from_real_snapshot(project_root):
    snapshot = project_root / "data/raw/koi/koi_cumulative_20261127T121456Z.csv"
    manifest = select_pilot_targets(snapshot, n_targets=30, seed=42)
    targets = manifest["targets"]
    kepids = [t["kepid"] for t in targets]
    assert len(targets) == 30
    assert len(set(kepids)) == 30
    assert manifest["summary"]["unique_kepids"] == 30
    assert manifest["selection"]["seed"] == 42
    assert manifest["selection"]["koi_snapshot_sha256"]
    # provenance fields
    for t in targets:
        assert "koi_row_count" in t
        assert "koi_pdispositions" in t
        assert "koi_dispositions" in t
        assert "has_multiple_kois" in t


def test_selection_is_deterministic(project_root):
    snapshot = project_root / "data/raw/koi/koi_cumulative_20261127T121456Z.csv"
    m1 = select_pilot_targets(snapshot, n_targets=30, seed=123)
    m2 = select_pilot_targets(snapshot, n_targets=30, seed=123)
    assert [t["kepid"] for t in m1["targets"]] == [t["kepid"] for t in m2["targets"]]
    assert m1["selection"]["koi_snapshot_sha256"] == m2["selection"]["koi_snapshot_sha256"]


def test_selection_fails_when_insufficient_targets(tmp_path):
    # create tiny snapshot
    p = tmp_path / "koi.csv"
    p.write_text(
        "kepid,kepoi_name,koi_disposition,koi_pdisposition\n"
        "1,K00001.01,CANDIDATE,CANDIDATE\n"
        "2,K00002.01,FALSE POSITIVE,FALSE POSITIVE\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Insufficient eligible KEPID targets"):
        select_pilot_targets(p, n_targets=30, seed=1)


def test_atomic_write_json(tmp_path):
    path = tmp_path / "m.json"
    atomic_write_json(path, {"a": 1})
    assert read_manifest(path) == {"a": 1}
    atomic_write_json(path, {"a": 2})
    assert read_manifest(path) == {"a": 2}
    # no temp files left behind
    leftovers = list(tmp_path.glob(".m.json.*.tmp"))
    assert leftovers == []