from __future__ import annotations

import json

import pytest

from astrotransit.data import mast_client
from astrotransit.data.mast_client import (
    inspect_kepler_long_cadence_availability_with_retry,
    is_transient_mast_error,
    retry_kepid_in_availability_manifest,
)


def _ok(kepid):
    return {
        "kepid": kepid,
        "query_status": "ok",
        "products_found": 1,
        "products": [{"dataURI": f"mast:{kepid}", "quarter": 1}],
        "quarters_available": [1],
    }


def _err(kepid, msg, transient=True, error_type="RemoteDisconnected"):
    return {
        "kepid": kepid,
        "query_status": "error",
        "error": msg,
        "error_type": error_type,
        "transient": transient,
        "products_found": 0,
        "products": [],
        "quarters_available": [],
    }


def test_first_retry_succeeds(monkeypatch):
    calls = {"n": 0}

    def fake(kepid, radius_deg=0.001):
        calls["n"] += 1
        if calls["n"] == 1:
            return _err(kepid, "Remote end closed connection without response")
        return _ok(kepid)

    monkeypatch.setattr(mast_client, "inspect_kepler_long_cadence_availability", fake)
    sleeps = []
    res = inspect_kepler_long_cadence_availability_with_retry(
        6932987, max_attempts=3, backoff_base_seconds=0.5, sleep_fn=sleeps.append
    )
    assert res["query_status"] == "ok"
    assert calls["n"] == 2
    assert res["retry"]["attempts_used"] == 2
    assert len(res["retry"]["attempts"]) == 2
    assert sleeps == [0.5]


def test_all_retries_fail(monkeypatch):
    monkeypatch.setattr(
        mast_client,
        "inspect_kepler_long_cadence_availability",
        lambda kepid, radius_deg=0.001: _err(kepid, "RemoteDisconnected"),
    )
    sleeps = []
    res = inspect_kepler_long_cadence_availability_with_retry(
        6932987, max_attempts=3, backoff_base_seconds=1.0, sleep_fn=sleeps.append
    )
    assert res["query_status"] == "error"
    assert res["retry"]["attempts_used"] == 3
    assert res["retry"]["stopped_reason"] == "max_attempts_exhausted"
    assert sleeps == [1.0, 2.0]
    assert res["retry"]["original_error"] == "RemoteDisconnected"


def test_permanent_error_does_not_retry(monkeypatch):
    calls = {"n": 0}

    def fake(kepid, radius_deg=0.001):
        calls["n"] += 1
        return _err(kepid, "bad request", transient=False, error_type="ValueError")

    monkeypatch.setattr(mast_client, "inspect_kepler_long_cadence_availability", fake)
    sleeps = []
    res = inspect_kepler_long_cadence_availability_with_retry(
        6932987, max_attempts=3, sleep_fn=sleeps.append
    )
    assert res["query_status"] == "error"
    assert calls["n"] == 1
    assert sleeps == []
    assert res["retry"]["stopped_reason"] == "non_transient_error"


def test_manifest_update_preserves_other_29_and_is_atomic(tmp_path, monkeypatch):
    # build manifest with 30 entries; one failed
    results = []
    for i in range(29):
        kepid = 1000 + i
        results.append(_ok(kepid))
    results.append(_err(6932987, "RemoteDisconnected"))
    manifest = {
        "schema_version": "1.0",
        "manifest_type": "mast_availability",
        "results": results,
    }
    path = tmp_path / "avail.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    original = json.loads(path.read_text(encoding="utf-8"))

    monkeypatch.setattr(
        mast_client,
        "inspect_kepler_long_cadence_availability",
        lambda kepid, radius_deg=0.001: _ok(kepid),
    )

    updated = retry_kepid_in_availability_manifest(
        path, 6932987, max_attempts=3, sleep_fn=lambda *_: None, authorized=True
    )
    # 29 unchanged
    for i in range(29):
        assert updated["results"][i] == original["results"][i]
    assert updated["results"][29]["query_status"] == "ok"
    assert updated["results"][29]["kepid"] == 6932987
    assert "retry" in updated["results"][29]
    # atomic: no temp files
    assert list(tmp_path.glob(".avail.json.*.tmp")) == []
    # file on disk matches returned manifest
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["results"][0] == original["results"][0]


def test_retry_requires_authorization(tmp_path):
    path = tmp_path / "avail.json"
    path.write_text(json.dumps({"results": [_err(6932987, "x")]}), encoding="utf-8")
    with pytest.raises(mast_client.DownloadAuthorizationError):
        retry_kepid_in_availability_manifest(path, 6932987, authorized=False)


def test_transient_error_detection():
    class RemoteDisconnected(Exception):
        pass

    assert is_transient_mast_error(RemoteDisconnected("closed"))
    assert not is_transient_mast_error(ValueError("bad"))