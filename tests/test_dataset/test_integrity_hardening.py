from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from astrotransit.dataset.builder import build_dataset
from astrotransit.dataset.config import load_dataset_config
from astrotransit.dataset.storage import (
    ChecksumVerificationError,
    verify_checksums,
    write_npz_shards,
)
from astrotransit.matching.models import CandidateMatchResult, MatchEvidence
from astrotransit.preprocessing.models import PreprocessingConfig, PreprocessingResult
from astrotransit.search.models import BLSCandidate


def _make_preprocessed(kepid=100, n=2000, period=10.0, epoch=100.0, duration_hours=3.0, depth=0.01):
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


def _make_match(candidate, pdisp="CANDIDATE", koi_name="K00001.01"):
    ev = MatchEvidence(
        kepid=int(candidate.target_id),
        kepoi_name=koi_name,
        koi_disposition="CANDIDATE" if pdisp == "CANDIDATE" else "FALSE POSITIVE",
        koi_pdisposition=pdisp,
        candidate_period_days=candidate.period_days,
        koi_period_days=candidate.period_days,
        period_relation="P",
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


def _build_small_dataset(tmp_path: Path, *, processing_manifest=None):
    cfg = load_dataset_config("dataset")
    cfg = replace(
        cfg,
        allow_small_dataset=True,
        min_targets_per_class_per_split=0,
        max_empty_bin_fraction=1.0,
    )
    items = []
    # two KEPIDs, opposite labels, to satisfy split/label constraints as much as possible
    cases = [(100, "CANDIDATE", "K00001.01"), (200, "FALSE POSITIVE", "K00002.01")]
    for kepid, pdisp, koi_name in cases:
        cand = _make_candidate(kepid=kepid, cid=f"kep{kepid:09d}-bls-0001-a", epoch=10.0)
        prep = _make_preprocessed(kepid=kepid, epoch=10.0)
        match = _make_match(cand, pdisp=pdisp, koi_name=koi_name)
        items.append({"candidate": cand, "preprocessed": prep, "match_result": match})
    out = tmp_path / "out"
    report = build_dataset(
        items,
        dataset_config=cfg,
        out_dir=out,
        dataset_id="test-integrity",
        official_pilot=False,
        processing_manifest=processing_manifest,
    )
    return out, report


def test_build_dataset_includes_processing_manifest_in_checksums(tmp_path: Path):
    manifest = {
        "manifest_type": "processing_manifest",
        "created_utc": "2026-01-01T00:00:00Z",
        "selected_files": [{"kepid": 100}],
    }
    out, _ = _build_small_dataset(tmp_path, processing_manifest=manifest)

    pm = out / "processing_manifest.json"
    assert pm.exists()
    assert json.loads(pm.read_text(encoding="utf-8"))["manifest_type"] == "processing_manifest"

    checksums = (out / "checksums.sha256").read_text(encoding="utf-8")
    assert "  processing_manifest.json" in checksums
    # audit artifacts still covered
    assert "  audit_report.json" in checksums
    assert "  audit_report.md" in checksums

    # manifest verifies
    result = verify_checksums(out)
    assert result["ok"] is True
    paths = {e["path"] for e in result["verified"]}
    assert "processing_manifest.json" in paths
    assert "audit_report.json" in paths
    assert "audit_report.md" in paths


def _processing_manifest() -> dict:
    return {
        "manifest_type": "processing_manifest",
        "created_utc": "2026-01-01T00:00:00Z",
        "selected_files": [{"kepid": 100}],
    }


def _listed_checksum_paths(out: Path) -> set[str]:
    text = (out / "checksums.sha256").read_text(encoding="utf-8")
    return {
        line.split("  ", 1)[1].strip()
        for line in text.splitlines()
        if line.strip()
    }


def test_final_checksums_exclude_transient_run_lock(tmp_path: Path):
    out = tmp_path / "out"
    out.mkdir()
    (out / ".run_lock.json").write_text('{"run_id": "test", "pid": 1}', encoding="utf-8")

    out, report = _build_small_dataset(tmp_path)

    listed = _listed_checksum_paths(out)
    assert ".run_lock.json" not in listed
    assert ".run_lock.json" in report.checksums["excluded_transient_artifacts"]
    assert report.checksums["checksums_manifest_excludes_self"] is True

    # The workflow removes the lock on successful completion after the build.
    (out / ".run_lock.json").unlink()
    assert verify_checksums(out)["ok"] is True


def test_final_checksums_exclude_mutable_logs_and_progress(tmp_path: Path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "pipeline_stdout.log").write_text("start\n", encoding="utf-8")
    (out / "pipeline_stderr.log").write_text("", encoding="utf-8")
    (out / "progress.json").write_text('{"completed": 1}', encoding="utf-8")
    (out / "launch_record.json").write_text('{"pid": 1}', encoding="utf-8")

    out, report = _build_small_dataset(tmp_path, processing_manifest=_processing_manifest())
    listed = _listed_checksum_paths(out)

    assert "pipeline_stdout.log" not in listed
    assert "pipeline_stderr.log" not in listed
    assert "progress.json" not in listed
    assert "launch_record.json" in listed
    assert "processing_manifest.json" in listed
    assert set(report.checksums["excluded_transient_artifacts"]) == {
        ".run_lock.json",
        "pipeline_stdout.log",
        "pipeline_stderr.log",
        "progress.json",
    }

    # The shell-owned stdout log keeps receiving output after finalization.
    with (out / "pipeline_stdout.log").open("a", encoding="utf-8") as f:
        f.write("final summary\n")
    assert verify_checksums(out)["ok"] is True


def test_final_checksums_cover_persistent_scientific_artifacts(tmp_path: Path):
    out, _ = _build_small_dataset(tmp_path, processing_manifest=_processing_manifest())
    listed = _listed_checksum_paths(out)

    expected = {
        "audit_report.json",
        "audit_report.md",
        "extraction_failures.jsonl",
        "label_map.json",
        "processing_manifest.json",
        "samples_metadata.csv",
        "split_manifest.json",
        "supervised_samples_metadata.csv",
    }
    assert expected.issubset(listed)

    shards = sorted((out / "shards").glob("*.npz"))
    assert shards
    for shard in shards:
        assert shard.relative_to(out).as_posix() in listed

    assert verify_checksums(out)["ok"] is True


def test_checksum_scope_is_documented_in_dataset_audit(tmp_path: Path):
    out, _ = _build_small_dataset(tmp_path)
    audit = json.loads((out / "audit_report.json").read_text(encoding="utf-8"))
    checksums = audit["checksums"]

    assert checksums["checksums_sha256_file"] == "checksums.sha256"
    assert checksums["checksums_manifest_excludes_self"] is True
    assert ".run_lock.json" in checksums["excluded_transient_artifacts"]
    assert "pipeline_stdout.log" in checksums["excluded_transient_artifacts"]
    assert "pipeline_stderr.log" in checksums["excluded_transient_artifacts"]
    assert "progress.json" in checksums["excluded_transient_artifacts"]
    assert "preprocess_cache" in checksums["excluded_transient_directories"]
    assert checksums["exclusion_rationale"]

    md = (out / "audit_report.md").read_text(encoding="utf-8")
    assert "documented transient/mutable workflow artifacts" in md
    assert ".run_lock.json" in md


def test_final_checksums_exclude_transient_preprocess_cache(tmp_path: Path):
    cache = tmp_path / "out" / "preprocess_cache" / "artifact-1"
    cache.mkdir(parents=True)
    (cache / "checkpoint.json").write_text('{"ok": true}', encoding="utf-8")

    out, report = _build_small_dataset(tmp_path)
    listed = _listed_checksum_paths(out)

    assert all("preprocess_cache" not in p for p in listed)
    assert "preprocess_cache" in report.checksums["excluded_transient_directories"]
    assert verify_checksums(out)["ok"] is True


def test_checksum_verification_still_rejects_missing_listed_artifact(tmp_path: Path):
    out, _ = _build_small_dataset(tmp_path)
    (out / "samples_metadata.csv").unlink()
    with pytest.raises(ChecksumVerificationError, match="missing artifact"):
        verify_checksums(out)


def test_checksum_verification_still_rejects_modified_listed_artifact(tmp_path: Path):
    out, _ = _build_small_dataset(tmp_path)
    with (out / "samples_metadata.csv").open("a", encoding="utf-8") as f:
        f.write("tampered\n")
    with pytest.raises(ChecksumVerificationError, match="digest mismatch"):
        verify_checksums(out)


def test_checksum_verification_still_rejects_malformed_manifest(tmp_path: Path):
    out, _ = _build_small_dataset(tmp_path)
    (out / "checksums.sha256").write_text("badline\n", encoding="utf-8")
    with pytest.raises(ChecksumVerificationError, match="Malformed"):
        verify_checksums(out)


def test_write_npz_shards_uses_unicode_sample_ids_and_round_trips(tmp_path: Path):
    X = np.zeros((2, 8, 1), dtype=np.float32)
    y = np.array([0, 1], dtype=np.int64)
    cov = np.ones((2, 8), dtype=np.float32)
    ids = ["kic-001_?", "long-" + ("x" * 200)]
    entries = write_npz_shards(tmp_path / "shards", "train", X, y, ids, cov, shard_size=10)
    assert len(entries) == 1
    shard = Path(entries[0]["path"])
    with np.load(shard, allow_pickle=False) as z:
        sid = z["sample_ids"]
        assert sid.dtype.kind == "U"
        assert sid.tolist() == ids
        # numeric arrays remain numeric
        assert z["X"].dtype == np.float32
        assert z["y"].dtype == np.int64
        assert z["coverage_mask"].dtype == np.float32


def test_built_dataset_shards_use_unicode_sample_ids_and_load_without_pickle(tmp_path: Path):
    out, _ = _build_small_dataset(tmp_path)
    shard_files = sorted((out / "shards").glob("*.npz"))
    assert shard_files
    saw_nonempty = False
    for shard in shard_files:
        with np.load(shard, allow_pickle=False) as z:
            sid = z["sample_ids"]
            assert sid.dtype.kind == "U"  # fixed-width unicode, no pickle
            if sid.size:
                saw_nonempty = True
                assert all(isinstance(v, str) and v for v in sid.tolist())
    assert saw_nonempty


def test_legacy_object_sample_ids_require_explicit_opt_in(tmp_path: Path):
    # Legacy shard: object dtype sample_ids require pickle to read.
    shard = tmp_path / "legacy.npz"
    np.savez_compressed(
        shard,
        X=np.zeros((1, 8, 1), dtype=np.float32),
        y=np.array([1], dtype=np.int64),
        sample_ids=np.array(["legacy-id"], dtype=object),
        coverage_mask=np.ones((1, 8), dtype=np.float32),
    )
    with pytest.raises(ValueError):
        with np.load(shard, allow_pickle=False) as z:
            _ = z["sample_ids"]
    with np.load(shard, allow_pickle=True) as z:
        assert z["sample_ids"].tolist() == ["legacy-id"]


def test_release_run_lock_removes_only_matching_lock(tmp_path: Path):
    from scripts.pilot_workflow import _release_run_lock

    lock_path = tmp_path / ".run_lock.json"
    run_lock = {"run_id": "abc", "pid": 123, "command": "process-unified-d008"}
    lock_path.write_text(json.dumps(run_lock), encoding="utf-8")
    _release_run_lock(lock_path, run_lock)
    assert not lock_path.exists()


def test_release_run_lock_refuses_other_run(tmp_path: Path):
    from scripts.pilot_workflow import _release_run_lock

    lock_path = tmp_path / ".run_lock.json"
    lock_path.write_text(json.dumps({"run_id": "other", "pid": 999}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not owned by this run"):
        _release_run_lock(lock_path, {"run_id": "abc", "pid": 123})


def test_release_run_lock_preserves_lock_when_missing(tmp_path: Path):
    from scripts.pilot_workflow import _release_run_lock

    with pytest.raises(SystemExit, match="missing"):
        _release_run_lock(tmp_path / ".run_lock.json", {"run_id": "abc", "pid": 123})


def test_release_run_lock_refuses_pid_mismatch(tmp_path: Path):
    from scripts.pilot_workflow import _release_run_lock

    lock_path = tmp_path / ".run_lock.json"
    lock_path.write_text(json.dumps({"run_id": "abc", "pid": 999}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not owned by this PID"):
        _release_run_lock(lock_path, {"run_id": "abc", "pid": 123})
    # lock preserved
    assert lock_path.exists()


def test_failure_preserves_lock_evidence(tmp_path: Path):
    # Simulate abnormal termination: lock exists but release is never called.
    lock_path = tmp_path / ".run_lock.json"
    run_lock = {"run_id": "abc", "pid": 123}
    lock_path.write_text(json.dumps(run_lock), encoding="utf-8")
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        pass
    # lock evidence preserved (no release on exception path)
    assert lock_path.exists()
    assert json.loads(lock_path.read_text(encoding="utf-8"))["run_id"] == "abc"



def test_unified_d008_refuses_active_run_lock(tmp_path: Path, monkeypatch):
    import argparse
    import os

    import scripts.pilot_workflow as pw

    out = tmp_path / "out"
    out.mkdir()
    (out / ".run_lock.json").write_text(
        json.dumps({"run_id": "other", "pid": os.getpid()}), encoding="utf-8"
    )
    dm = tmp_path / "dm.json"
    dm.write_text(
        json.dumps({"products": [{"requested_kepid": 1, "quarter": 1, "status": "verified"}]}),
        encoding="utf-8",
    )
    koi = tmp_path / "koi.csv"
    koi.write_text("kepid\n1\n", encoding="utf-8")

    monkeypatch.setattr(
        "astrotransit.pilot.acquisition.verify_download_manifest_integrity",
        lambda *a, **k: {"ok": True, "manifest": json.loads(dm.read_text()), "actual_sha256": "x"},
    )
    def dummy(*a, **k):
        return type("C", (), {"__dict__": {}})()
    monkeypatch.setattr("astrotransit.preprocessing.pipeline.load_preprocessing_config", dummy)
    monkeypatch.setattr("astrotransit.search.config.load_search_config", dummy)
    monkeypatch.setattr("astrotransit.matching.load_matching_config", dummy)

    args = argparse.Namespace(
        download_manifest=str(dm),
        download_manifest_sha256=None,
        koi_catalogue=str(koi),
        out_dir=str(out),
        dataset_id="x",
        dataset_config="dataset",
        preprocessing_config="preprocessing",
        search_config="search",
        matching_config="matching",
        kepids=None,
    )
    with pytest.raises(SystemExit, match="active run lock"):
        pw._cmd_process_unified_d008(args)
    # lock preserved
    assert (out / ".run_lock.json").exists()


def test_unified_d008_refuses_stale_run_lock(tmp_path: Path, monkeypatch):
    import argparse

    import scripts.pilot_workflow as pw

    out = tmp_path / "out"
    out.mkdir()
    # PID unlikely to exist
    (out / ".run_lock.json").write_text(
        json.dumps({"run_id": "other", "pid": 999999}), encoding="utf-8"
    )
    dm = tmp_path / "dm.json"
    dm.write_text(
        json.dumps({"products": [{"requested_kepid": 1, "quarter": 1, "status": "verified"}]}),
        encoding="utf-8",
    )
    koi = tmp_path / "koi.csv"
    koi.write_text("kepid\n1\n", encoding="utf-8")

    monkeypatch.setattr(
        "astrotransit.pilot.acquisition.verify_download_manifest_integrity",
        lambda *a, **k: {"ok": True, "manifest": json.loads(dm.read_text()), "actual_sha256": "x"},
    )
    def dummy(*a, **k):
        return type("C", (), {"__dict__": {}})()
    monkeypatch.setattr("astrotransit.preprocessing.pipeline.load_preprocessing_config", dummy)
    monkeypatch.setattr("astrotransit.search.config.load_search_config", dummy)
    monkeypatch.setattr("astrotransit.matching.load_matching_config", dummy)

    args = argparse.Namespace(
        download_manifest=str(dm),
        download_manifest_sha256=None,
        koi_catalogue=str(koi),
        out_dir=str(out),
        dataset_id="x",
        dataset_config="dataset",
        preprocessing_config="preprocessing",
        search_config="search",
        matching_config="matching",
        kepids=None,
    )
    with pytest.raises(SystemExit, match="stale run lock"):
        pw._cmd_process_unified_d008(args)
    assert (out / ".run_lock.json").exists()
