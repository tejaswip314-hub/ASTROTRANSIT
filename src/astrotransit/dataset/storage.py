"""Dataset storage: NPZ tensor shards, metadata, manifests, checksums (DS-005)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def write_npz_shards(
    out_dir: Path,
    split_name: str,
    X: np.ndarray,
    y: np.ndarray,
    sample_ids: list[str],
    coverage_masks: np.ndarray,
    shard_size: int,
) -> list[dict[str, Any]]:
    """Write NPZ shards and return shard manifest entries."""
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    n = len(sample_ids)
    for i in range(0, n, shard_size):
        j = min(i + shard_size, n)
        shard_name = f"{split_name}_{i:06d}_{j:06d}.npz"
        shard_path = out_dir / shard_name
        np.savez_compressed(
            shard_path,
            X=X[i:j].astype(np.float32),
            y=y[i:j].astype(np.int64),
            # Fixed-width Unicode (no pickle) for safe default loading.
            sample_ids=np.array(sample_ids[i:j], dtype=np.str_),
            coverage_mask=coverage_masks[i:j].astype(np.float32),
        )
        entries.append(
            {
                "split": split_name,
                "path": str(shard_path),
                "filename": shard_name,
                "start": i,
                "end": j,
                "count": j - i,
                "sha256": sha256_file(shard_path),
            }
        )
    return entries


def write_checksums(
    out_dir: Path,
    files: list[Path],
    *,
    manifest_path: str | Path | None = None,
) -> Path:
    """Write a SHA-256 manifest for *files* relative to *out_dir*.

    By default the manifest is written to ``<out_dir>/checksums.sha256``. When
    *manifest_path* is supplied, the manifest is written there instead (for
    example an externally auditable sidecar), while entry paths remain relative
    to *out_dir*.
    """
    lines = []
    for p in sorted(files):
        if p.is_file():
            rel = p.relative_to(out_dir).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    path = Path(manifest_path) if manifest_path is not None else out_dir / "checksums.sha256"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# Finalized-dataset checksum scope policy (D-014 checksum lifecycle hardening).
#
# A finalized manifest must cover scientific artifacts and persistent provenance,
# but must not cover artifacts that are transient or that mutate after
# build_dataset() writes checksums.sha256. The pilot workflow creates several
# such files directly in the dataset directory:
#
#   .run_lock.json       single-run concurrency lock; removed on success by
#                        pilot_workflow._release_run_lock() after build_dataset().
#   pipeline_stdout.log  shell-owned stdout capture; the workflow's final JSON
#                        summary is printed after build_dataset() returns, so the
#                        file keeps growing after hashing.
#   pipeline_stderr.log  shell-owned stderr capture; mutable for the same reason.
#   progress.json        mutable progress telemetry, not scientific provenance.
#   preprocess_cache/    transient checkpoint cache used by the parallel
#                        workflow; not part of the finalized dataset contract.
#
# The exclusions are explicit and documented. Everything else, including
# processing_manifest.json, launch_record.json, metadata, audits, and shards,
# remains covered by checksums.sha256.
CHECKSUM_EXCLUDED_FILENAMES: frozenset[str] = frozenset(
    {
        ".run_lock.json",
        "pipeline_stdout.log",
        "pipeline_stderr.log",
        "progress.json",
        "checksums.sha256",
    }
)
CHECKSUM_EXCLUDED_DIRNAMES: frozenset[str] = frozenset({"preprocess_cache"})
CHECKSUM_EXCLUSION_RATIONALE = (
    "Transient/mutable workflow artifacts are excluded from the finalized "
    "manifest: the run lock is removed on success, shell-owned logs are still "
    "written when build_dataset() returns, progress telemetry is mutable, and "
    "preprocess caches are transient. Scientific artifacts and persistent "
    "provenance remain covered."
)


def is_checksum_excluded(path: Path, out_dir: Path) -> bool:
    """Return True if *path* is a documented transient/mutable artifact."""
    try:
        rel = path.relative_to(out_dir)
    except ValueError:
        return False
    if rel.name in CHECKSUM_EXCLUDED_FILENAMES:
        return True
    return any(part in CHECKSUM_EXCLUDED_DIRNAMES for part in rel.parts)


def select_checksum_files(out_dir: Path) -> list[Path]:
    """Return finalized files that belong in checksums.sha256.

    All regular files under *out_dir* are selected except the documented
    transient/mutable workflow artifacts. The strict verifier
    (``verify_checksums``) is unchanged and still rejects missing listed
    artifacts, malformed entries, self-entries, and digest mismatches.
    """
    out_dir = Path(out_dir)
    return [
        p
        for p in out_dir.rglob("*")
        if p.is_file() and not is_checksum_excluded(p, out_dir)
    ]


class ChecksumVerificationError(ValueError):
    """Raised when checksum verification fails."""


def verify_checksums(
    dataset_dir: str | Path,
    checksum_filename: str = "checksums.sha256",
    *,
    checksum_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Verify dataset artifact checksums.

    By default reads ``<dataset_dir>/<checksum_filename>``. If
    *checksum_manifest* is supplied, that external manifest is read instead,
    but every listed path is still resolved relative to *dataset_dir*.
    Raises ChecksumVerificationError on missing file, malformed lines, missing
    artifacts, or digest mismatch. Never modifies the dataset.
    """
    root = Path(dataset_dir)
    manifest_path = (
        Path(checksum_manifest)
        if checksum_manifest is not None
        else root / checksum_filename
    )
    if not manifest_path.exists():
        raise ChecksumVerificationError(f"Checksum manifest not found: {manifest_path}")

    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    entries: list[dict[str, str]] = []
    for i, raw in enumerate(lines, start=1):
        if not raw.strip():
            # empty line is malformed/unexpected in strict mode
            raise ChecksumVerificationError(
                f"Malformed checksum manifest {manifest_path}: empty line at {i}"
            )
        if "  " not in raw:
            raise ChecksumVerificationError(
                f"Malformed checksum manifest {manifest_path}: line {i} missing '  ' separator"
            )
        digest, rel = raw.split("  ", 1)
        digest = digest.strip().lower()
        rel = rel.strip()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ChecksumVerificationError(
                f"Malformed checksum manifest {manifest_path}: invalid sha256 digest at line {i}"
            )
        if not rel or rel.startswith("/") or rel.startswith("\\") or ".." in Path(rel).parts:
            raise ChecksumVerificationError(
                f"Malformed checksum manifest {manifest_path}: unsafe or empty path at line {i}"
            )
        entries.append({"sha256": digest, "path": rel, "line": i})

    if not entries:
        raise ChecksumVerificationError(f"Checksum manifest is empty: {manifest_path}")

    # Manifest must not list itself (builder policy); reject if present.
    self_entry: str | None = checksum_filename
    if checksum_manifest is not None:
        try:
            self_entry = manifest_path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            # External manifest is outside the dataset root; no relative entry
            # can resolve to it.
            self_entry = None
    for entry in entries:
        if self_entry is not None and entry["path"] == self_entry:
            raise ChecksumVerificationError(
                f"Checksum manifest must not include itself: {self_entry}"
            )

    verified = []
    for entry in entries:
        target = root / entry["path"]
        if not target.exists() or not target.is_file():
            raise ChecksumVerificationError(
                "Checksum verification failed: missing artifact listed in manifest: "
                f"{entry['path']}"
            )
        actual = sha256_file(target)
        if actual.lower() != entry["sha256"]:
            raise ChecksumVerificationError(
                "Checksum verification failed: digest mismatch for "
                f"{entry['path']} (expected {entry['sha256']}, got {actual})"
            )
        verified.append({"path": entry["path"], "sha256": actual})

    return {
        "ok": True,
        "manifest": str(manifest_path),
        "n_entries": len(verified),
        "verified": verified,
    }


def write_metadata_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(path, index=False)