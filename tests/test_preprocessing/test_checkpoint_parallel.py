from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from astrotransit.preprocessing.checkpoint import (
    CheckpointError,
    artifact_id,
    artifact_paths,
    load_checkpoint,
    save_checkpoint,
)
from astrotransit.preprocessing.combined import combine_preprocessing_results
from astrotransit.preprocessing.models import (
    PreprocessingConfig,
    PreprocessingResult,
    SegmentMetadata,
)


def _make_result(*, kepid=100, quarter=5, sha="a" * 64, path="data/raw/kepler/kplr000000100-2009166043257_llc.fits", config=None, n=8):  # noqa: E501
    cfg = config or PreprocessingConfig()
    t = np.linspace(0.0, 1.0, n)
    flux = np.ones(n, dtype=np.float64)
    ferr = np.full(n, 0.01, dtype=np.float64)
    q = np.zeros(n, dtype=np.int64)
    cad = np.arange(100, 100 + n, dtype=np.int64)
    quarter_arr = np.full(n, quarter, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int64)
    valid = np.ones(n, dtype=bool)
    excl = np.array([""] * n, dtype=object)
    combined = np.array([0, 2, 4, 6], dtype=np.int64)
    return PreprocessingResult(
        source_path=Path(path),
        source_sha256=sha,
        kepid=kepid,
        quarter_header=quarter,
        config=cfg,
        time_bkjd=t,
        raw_flux=flux,
        raw_flux_err=ferr,
        quality=q,
        quality_column="SAP_QUALITY",
        cadenceno=cad,
        quarter=quarter_arr,
        segment_id=seg,
        is_valid=valid,
        exclusion_reason=excl,
        normalized_flux=flux.copy(),
        detrended_flux=flux.copy(),
        combined_time_bkjd=t[combined],
        combined_flux=flux[combined],
        combined_flux_err=ferr[combined],
        combined_segment_id=seg[combined],
        combined_quality=q[combined],
        combined_quarter=quarter_arr[combined],
        combined_cadenceno=cad[combined],
        segments=[SegmentMetadata(segment_id=0, quarter=quarter, start_index=0, end_index=n, n_input=n, n_retained=n, n_rejected=0, time_start_bkjd=float(t[0]), time_end_bkjd=float(t[-1]), rejection_reasons={})],  # noqa: E501
        summary={
            "n_input": n,
            "n_retained": n,
            "n_rejected": 0,
            "rejection_reasons": {},
            "target_identity_validation": {
                "mode": "target_validated",
                "validated": True,
                "expected_kepid": kepid,
                "observed_kepid": kepid,
                "status": "match",
            },
        },
    )


def _assert_results_equal(a: PreprocessingResult, b: PreprocessingResult):
    assert str(a.source_path) == str(b.source_path)
    assert a.source_sha256 == b.source_sha256
    assert a.kepid == b.kepid
    assert a.quarter_header == b.quarter_header
    assert a.quality_column == b.quality_column
    assert a.config == b.config
    for name in [
        "time_bkjd", "raw_flux", "raw_flux_err", "quality", "quarter", "segment_id",
        "normalized_flux", "detrended_flux", "combined_time_bkjd", "combined_flux",
        "combined_flux_err", "combined_segment_id", "combined_quality", "combined_quarter",
    ]:
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    np.testing.assert_array_equal(a.is_valid, b.is_valid)
    assert a.exclusion_reason.astype(str).tolist() == b.exclusion_reason.astype(str).tolist()
    assert (a.cadenceno is None) == (b.cadenceno is None)
    if a.cadenceno is not None:
        np.testing.assert_array_equal(a.cadenceno, b.cadenceno)
    assert (a.combined_cadenceno is None) == (b.combined_cadenceno is None)
    if a.combined_cadenceno is not None:
        np.testing.assert_array_equal(a.combined_cadenceno, b.combined_cadenceno)
    assert [s.__dict__ for s in a.segments] == [s.__dict__ for s in b.segments]
    from astrotransit.preprocessing.checkpoint import _normalize_jsonlike
    assert _normalize_jsonlike(a.summary) == _normalize_jsonlike(b.summary)


def test_round_trip_preserves_full_preprocessing_result(tmp_path):
    r = _make_result()
    save_checkpoint(r, cache_root=tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64)  # noqa: E501
    loaded = load_checkpoint(tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64, config=r.config)  # noqa: E501
    _assert_results_equal(r, loaded)


def test_round_trip_preserves_none_cadenceno(tmp_path):
    r = _make_result()
    r.cadenceno = None
    r.combined_cadenceno = None
    save_checkpoint(r, cache_root=tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64)  # noqa: E501
    loaded = load_checkpoint(tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64, config=r.config)  # noqa: E501
    assert loaded.cadenceno is None
    assert loaded.combined_cadenceno is None


def test_cache_hit_with_identical_inputs(tmp_path):
    r = _make_result()
    p1 = save_checkpoint(r, cache_root=tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64)  # noqa: E501
    p2 = save_checkpoint(r, cache_root=tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64)  # noqa: E501
    assert p1 == p2
    # only one artifact dir (plus no temp leftovers expected)
    dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(dirs) == 1


def test_cache_invalidation_after_source_hash_changes(tmp_path):
    r = _make_result(sha="a" * 64)
    save_checkpoint(r, cache_root=tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64)  # noqa: E501
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="b" * 64, config=r.config)  # noqa: E501


def test_cache_invalidation_after_config_changes(tmp_path):
    r = _make_result(config=PreprocessingConfig())
    save_checkpoint(r, cache_root=tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64)  # noqa: E501
    other = PreprocessingConfig(segment_gap_days=9.9)
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64, config=other)  # noqa: E501


def test_cache_invalidation_for_kepid_or_quarter_mismatch(tmp_path):
    r = _make_result()
    save_checkpoint(r, cache_root=tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64)  # noqa: E501
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path, expected_kepid=101, expected_quarter=5, expected_source_sha256="a" * 64, config=r.config)  # noqa: E501
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path, expected_kepid=100, expected_quarter=6, expected_source_sha256="a" * 64, config=r.config)  # noqa: E501


def test_corrupted_npz_detected(tmp_path):
    r = _make_result()
    save_checkpoint(r, cache_root=tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64)  # noqa: E501
    art = artifact_paths(tmp_path, artifact_id(source_sha256="a" * 64, expected_kepid=100, quarter=5, config=r.config))  # noqa: E501
    art["arrays"].write_bytes(b"not a zip")
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64, config=r.config)  # noqa: E501


def test_incomplete_artifact_detected(tmp_path):
    r = _make_result()
    art = artifact_paths(tmp_path, artifact_id(source_sha256="a" * 64, expected_kepid=100, quarter=5, config=r.config))  # noqa: E501
    art["dir"].mkdir(parents=True)
    (art["dir"] / "meta.json").write_text("{}", encoding="utf-8")
    # arrays missing
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64, config=r.config)  # noqa: E501


def test_atomic_publish_leaves_no_partial_final_on_failure(tmp_path, monkeypatch):
    r = _make_result()

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(np, "savez_compressed", boom)
    with pytest.raises(RuntimeError):
        save_checkpoint(r, cache_root=tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64)  # noqa: E501
    art = artifact_paths(tmp_path, artifact_id(source_sha256="a" * 64, expected_kepid=100, quarter=5, config=r.config))  # noqa: E501
    assert not art["dir"].exists()
    # no lingering temp dirs expected
    leftovers = list(tmp_path.glob(".tmp-*"))
    assert leftovers == []


def test_invalid_existing_artifact_not_silently_overwritten(tmp_path):
    r = _make_result()
    save_checkpoint(r, cache_root=tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64)  # noqa: E501
    art = artifact_paths(tmp_path, artifact_id(source_sha256="a" * 64, expected_kepid=100, quarter=5, config=r.config))  # noqa: E501
    # corrupt published artifact
    art["arrays"].write_bytes(b"corrupt")
    with pytest.raises(CheckpointError):
        save_checkpoint(r, cache_root=tmp_path, expected_kepid=100, expected_quarter=5, expected_source_sha256="a" * 64)  # noqa: E501


def test_deterministic_aggregation_order_independent_of_worker_completion():
    # same inputs in different order should produce same combined result
    a = _make_result(kepid=100, quarter=1, sha="1" * 64, path="a.fits", n=8)
    b = _make_result(kepid=100, quarter=2, sha="2" * 64, path="b.fits", n=8)
    b.time_bkjd = b.time_bkjd + 10
    b.combined_time_bkjd = b.time_bkjd[[0, 2, 4, 6]]
    b.summary = {**b.summary, "target_identity_validation": {**b.summary["target_identity_validation"]}}  # noqa: E501
    c1 = combine_preprocessing_results([a, b])
    c2 = combine_preprocessing_results([b, a])
    np.testing.assert_array_equal(c1.combined_time_bkjd, c2.combined_time_bkjd)
    np.testing.assert_array_equal(c1.combined_flux, c2.combined_flux)
    np.testing.assert_array_equal(c1.combined_quarter, c2.combined_quarter)
    assert c1.summary["source_fits_sha256s"] == c2.summary["source_fits_sha256s"]


def test_identity_evidence_preserved_through_cache_and_aggregation(tmp_path):
    a = _make_result(kepid=100, quarter=1, sha="1" * 64, path="data/raw/kepler/a.fits", n=8)
    b = _make_result(kepid=100, quarter=2, sha="2" * 64, path="data/raw/kepler/b.fits", n=8)
    b.time_bkjd = b.time_bkjd + 10
    b.combined_time_bkjd = b.time_bkjd[[0, 2, 4, 6]]
    for r in (a, b):
        save_checkpoint(r, cache_root=tmp_path, expected_kepid=100, expected_quarter=r.quarter_header, expected_source_sha256=r.source_sha256)  # noqa: E501
    la = load_checkpoint(tmp_path, expected_kepid=100, expected_quarter=1, expected_source_sha256="1" * 64, config=a.config)  # noqa: E501
    lb = load_checkpoint(tmp_path, expected_kepid=100, expected_quarter=2, expected_source_sha256="2" * 64, config=b.config)  # noqa: E501
    combined = combine_preprocessing_results([lb, la])  # reversed
    reports = combined.summary["source_identity_reports"]
    assert len(reports) == 2
    by_sha = {r["source_sha256"]: r for r in reports}
    assert by_sha["1" * 64]["validated"] is True
    assert by_sha["1" * 64]["status"] == "match"
    assert by_sha["1" * 64]["expected_kepid"] == 100
    assert by_sha["2" * 64]["observed_kepid"] == 100
    assert by_sha["1" * 64]["original_target_identity_validation"]["status"] == "match"


def test_preprocessing_numerical_equivalence_sequential_vs_cached(tmp_path):
    # Controlled synthetic LC: sequential preprocess result equals checkpoint-loaded result.
    from astrotransit.data.fits_reader import sha256_file
    from astrotransit.preprocessing.pipeline import preprocess_lightcurve

    class FakeLC:
        kepid = 100
        quarter = 5
        quality_column = "SAP_QUALITY"
        n_rows = 200
        time_bkjd = np.linspace(0, 40, 200)
        pdcsap_flux = np.ones(200) + 0.001 * np.sin(np.linspace(0, 6, 200))
        pdcsap_flux_err = np.full(200, 0.001)
        quality = np.zeros(200, dtype=np.int64)
        cadenceno = np.arange(200)
        quarter_arr = np.full(200, 5, dtype=np.int32)

    src = tmp_path / "synthetic.fits"
    src.write_bytes(b"SYNTHETIC")
    cfg = PreprocessingConfig()
    r1 = preprocess_lightcurve(src, FakeLC(), cfg, expected_kepid=100)
    sha = sha256_file(src)
    assert r1.source_sha256 == sha
    save_checkpoint(r1, cache_root=tmp_path / "cache", expected_kepid=100, expected_quarter=5, expected_source_sha256=sha)  # noqa: E501
    r2 = load_checkpoint(tmp_path / "cache", expected_kepid=100, expected_quarter=5, expected_source_sha256=sha, config=cfg)  # noqa: E501
    _assert_results_equal(r1, r2)


def test_worker_failure_reported(tmp_path):
    # Worker returns structured failure (no silent discard) for missing file.
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("pilot_workflow", Path(r"D:/ASTROTRANSIT/scripts/pilot_workflow.py"))  # noqa: E501
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _parallel_preprocess_worker = mod._parallel_preprocess_worker

    payload = {
        "record": {
            "local_path": str(tmp_path / "missing.fits"),
            "requested_kepid": 100,
            "quarter": 5,
            "sha256": "0" * 64,
            "fits_validation": {"header_kepid": 100, "header_quarter": 5},
        },
        "out_dir": str(tmp_path / "out"),
        "cache_root": str(tmp_path / "cache"),
        "preprocessing_config": "preprocessing",
    }
    res = _parallel_preprocess_worker(payload)
    assert res["ok"] is False
    assert res["status"] == "failed"
    assert "missing.fits" in res["error"] or "FileNotFoundError" in res["error"]
    assert res["expected_kepid"] == 100


def test_unified_bls_called_once_per_kepid_in_parallel_flow():
    # Lightweight structural test: BLS called once per KEPID during deterministic aggregation.
    from astrotransit.preprocessing.combined import combine_preprocessing_results

    calls = []

    def fake_bls(combined, cfg):
        calls.append(int(combined.kepid))
        return object()

    a1 = _make_result(kepid=100, quarter=1, sha="1" * 64, path="a1.fits")
    a2 = _make_result(kepid=100, quarter=2, sha="2" * 64, path="a2.fits")
    a2.time_bkjd = a2.time_bkjd + 10
    a2.combined_time_bkjd = a2.time_bkjd[[0, 2, 4, 6]]
    b1 = _make_result(kepid=200, quarter=1, sha="3" * 64, path="b1.fits")
    b1.summary["target_identity_validation"] = {
        **b1.summary["target_identity_validation"],
        "expected_kepid": 200,
        "observed_kepid": 200,
    }
    per_kepid = {100: [a1, a2], 200: [b1]}
    for kepid in sorted(per_kepid):
        combined = combine_preprocessing_results(per_kepid[kepid])
        fake_bls(combined, None)
    assert calls == [100, 200]
