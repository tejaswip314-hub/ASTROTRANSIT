from __future__ import annotations

from pathlib import Path

import pytest

from astrotransit.dataset.storage import (
    ChecksumVerificationError,
    sha256_file,
    verify_checksums,
    write_checksums,
)


def test_verify_checksums_ok(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "b.txt").write_text("world", encoding="utf-8")
    write_checksums(tmp_path, [tmp_path / "a.txt", tmp_path / "b.txt"])
    report = verify_checksums(tmp_path)
    assert report["ok"] is True
    assert report["n_entries"] == 2


def test_verify_checksums_detects_modified_file(tmp_path: Path):
    p = tmp_path / "a.txt"
    p.write_text("hello", encoding="utf-8")
    write_checksums(tmp_path, [p])
    p.write_text("tampered", encoding="utf-8")
    with pytest.raises(ChecksumVerificationError, match="digest mismatch"):
        verify_checksums(tmp_path)


def test_verify_checksums_detects_missing_file(tmp_path: Path):
    p = tmp_path / "a.txt"
    p.write_text("hello", encoding="utf-8")
    write_checksums(tmp_path, [p])
    p.unlink()
    with pytest.raises(ChecksumVerificationError, match="missing artifact"):
        verify_checksums(tmp_path)


def test_verify_checksums_rejects_malformed_line(tmp_path: Path):
    (tmp_path / "checksums.sha256").write_text("badline\n", encoding="utf-8")
    with pytest.raises(ChecksumVerificationError, match="Malformed"):
        verify_checksums(tmp_path)


def test_verify_checksums_rejects_self_entry(tmp_path: Path):
    p = tmp_path / "a.txt"
    p.write_text("hello", encoding="utf-8")
    write_checksums(tmp_path, [p])
    manifest = tmp_path / "checksums.sha256"
    # append self entry with correct digest so self-check is reached
    self_digest = sha256_file(manifest)
    manifest.write_text(
        manifest.read_text(encoding="utf-8") + f"{self_digest}  checksums.sha256\n",
        encoding="utf-8",
    )
    with pytest.raises(ChecksumVerificationError, match="must not include itself"):
        verify_checksums(tmp_path)


def test_verify_checksums_external_manifest_uses_dataset_root(tmp_path: Path):
    dataset = tmp_path / "dataset"
    (dataset / "nested").mkdir(parents=True)
    (dataset / "a.txt").write_text("hello", encoding="utf-8")
    (dataset / "nested" / "b.txt").write_text("world", encoding="utf-8")
    manifest = tmp_path / "reports" / "external.sha256"

    write_checksums(
        dataset,
        [dataset / "a.txt", dataset / "nested" / "b.txt"],
        manifest_path=manifest,
    )
    assert manifest.exists()
    assert not (dataset / "checksums.sha256").exists()

    report = verify_checksums(dataset, checksum_manifest=manifest)
    assert report["ok"] is True
    assert report["manifest"] == str(manifest)
    assert report["n_entries"] == 2
    assert {e["path"] for e in report["verified"]} == {"a.txt", "nested/b.txt"}


def test_verify_checksums_external_manifest_detects_modified_file(tmp_path: Path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    p = dataset / "a.txt"
    p.write_text("hello", encoding="utf-8")
    manifest = tmp_path / "reports" / "external.sha256"
    write_checksums(dataset, [p], manifest_path=manifest)
    p.write_text("tampered", encoding="utf-8")

    with pytest.raises(ChecksumVerificationError, match="digest mismatch"):
        verify_checksums(dataset, checksum_manifest=manifest)


def test_verify_checksums_external_manifest_detects_missing_file(tmp_path: Path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    p = dataset / "a.txt"
    p.write_text("hello", encoding="utf-8")
    manifest = tmp_path / "reports" / "external.sha256"
    write_checksums(dataset, [p], manifest_path=manifest)
    p.unlink()

    with pytest.raises(ChecksumVerificationError, match="missing artifact"):
        verify_checksums(dataset, checksum_manifest=manifest)
