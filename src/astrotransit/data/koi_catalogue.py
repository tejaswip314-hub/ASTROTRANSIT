"""KOI catalogue snapshot retrieval and provenance (Day 1, task D1-03).

The NASA Exoplanet Archive KOI cumulative table is retrieved through its
official TAP/sync interface. The response bytes are stored unmodified and a
provenance manifest is written next to the raw file.

This module deliberately does **not** choose a label policy. Decision D-001
(``koi_disposition`` vs ``koi_pdisposition``) remains open.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from astrotransit.paths import data_dir, manifests_dir, project_root

TAP_SYNC_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
CATALOGUE_TABLE = "cumulative"

# Fields required by TECHNICAL_SPEC.md 5.2 and DATA_DICTIONARY.md 3.
REQUIRED_FIELDS: tuple[str, ...] = (
    "kepid",
    "kepoi_name",
    "koi_disposition",
    "koi_pdisposition",
    "koi_score",
    "koi_period",
    "koi_duration",
    "koi_depth",
    "koi_time0bk",
    "koi_fpflag_nt",
    "koi_fpflag_ss",
    "koi_fpflag_co",
    "koi_fpflag_ec",
)

DISPOSITION_FIELDS = ("koi_disposition", "koi_pdisposition")
MANIFEST_VERSION = "1.0"


@dataclass(frozen=True)
class SnapshotResult:
    """Paths and manifest produced by a snapshot retrieval."""

    snapshot_path: Path
    manifest_path: Path
    manifest: dict[str, Any]


def build_query(
    fields: Sequence[str] = REQUIRED_FIELDS,
    table: str = CATALOGUE_TABLE,
) -> str:
    """Build the TAP query for the required catalogue columns."""
    for identifier in (table, *fields):
        if not identifier.replace("_", "").isalnum():
            raise ValueError(f"invalid SQL identifier: {identifier!r}")
    return f"select {', '.join(fields)} from {table}"


def sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_to_project(path: Path) -> str:
    try:
        relative = path.resolve().relative_to(project_root())
    except ValueError:
        relative = path
    return str(relative).replace("\\", "/")


def _iso_utc(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _disposition_counts(series: pd.Series) -> dict[str, int]:
    counts: dict[str, int] = {}
    for key, value in series.value_counts(dropna=False).items():
        label = "<missing>" if pd.isna(key) else str(key)
        counts[label] = int(value)
    return dict(sorted(counts.items()))


def _field_summary(frame: pd.DataFrame, fields: Sequence[str]) -> list[dict[str, Any]]:
    return [
        {
            "name": field,
            "inferred_type": str(frame[field].dtype),
            "missing_count": int(frame[field].isna().sum()),
        }
        for field in fields
    ]


def fetch_snapshot(
    raw_dir: str | Path | None = None,
    manifest_dir: str | Path | None = None,
    *,
    session: requests.Session | None = None,
    timeout: float = 120.0,
    retrieved_at: datetime | None = None,
    force: bool = False,
) -> SnapshotResult:
    """Download the KOI catalogue and write the raw file plus provenance.

    Args:
        raw_dir: Destination for the unmodified CSV (default ``data/raw/koi``).
        manifest_dir: Destination for the manifest (default ``data/manifests``).
        session: Optional pre-configured ``requests`` session.
        timeout: HTTP timeout in seconds.
        retrieved_at: Timezone-aware retrieval timestamp (default: now UTC).
        force: Overwrite an existing snapshot with the same timestamp.

    Raises:
        RuntimeError: if the archive request fails or returns a non-CSV body.
        ValueError: if required columns are absent from the response.
    """
    raw_root = Path(raw_dir) if raw_dir else data_dir("raw", "koi")
    manifest_root = Path(manifest_dir) if manifest_dir else manifests_dir()
    raw_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)

    moment = retrieved_at or datetime.now(UTC)
    if moment.tzinfo is None:
        raise ValueError("retrieved_at must be timezone-aware")

    query = build_query()
    http = session or requests.Session()
    response = http.get(
        TAP_SYNC_URL,
        params={"query": query, "format": "csv"},
        timeout=timeout,
        headers={"User-Agent": "astrotransit/0.1 (research project)"},
    )
    if response.status_code != 200:
        body = response.text[:500].replace("\n", " ")
        raise RuntimeError(
            f"TAP request failed with HTTP {response.status_code}: {body}"
        )

    content = response.content
    if not content:
        raise RuntimeError("TAP request returned an empty body")
    if content.lstrip()[:1] == b"<":
        raise RuntimeError("TAP request returned HTML instead of CSV")

    digest = sha256_bytes(content)
    stamp = moment.strftime("%Y%m%dT%H%M%SZ")
    filename = f"koi_cumulative_{stamp}.csv"
    snapshot_path = raw_root / filename
    if snapshot_path.exists() and not force:
        raise FileExistsError(
            f"snapshot already exists: {snapshot_path} (use force=True to overwrite)"
        )

    # Preserve the response bytes exactly as received.
    snapshot_path.write_bytes(content)
    written_digest = sha256_file(snapshot_path)
    if written_digest != digest:
        raise RuntimeError("snapshot checksum changed while writing to disk")

    frame = pd.read_csv(io.BytesIO(content))
    missing = [field for field in REQUIRED_FIELDS if field not in frame.columns]
    if missing:
        raise ValueError(f"required catalogue columns missing: {missing}")

    left = frame["koi_disposition"].fillna("<missing>").astype(str)
    right = frame["koi_pdisposition"].fillna("<missing>").astype(str)

    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "dataset_id": f"koi_cumulative_{stamp}_{digest[:8]}",
        "created_utc": _iso_utc(datetime.now(UTC)),
        "source": {
            "archive": "NASA Exoplanet Archive",
            "url": TAP_SYNC_URL,
            "interface": "TAP/sync",
            "table": CATALOGUE_TABLE,
            "format": "csv",
            "query": query,
            "request_url": response.url,
        },
        "retrieved_utc": _iso_utc(moment),
        "snapshot": {
            "path": _relative_to_project(snapshot_path),
            "filename": filename,
            "format": "csv",
            "size_bytes": len(content),
            "sha256": digest,
            "sha256_verified_after_write": True,
            "row_count": int(frame.shape[0]),
        },
        "fields": _field_summary(frame, REQUIRED_FIELDS),
        "type_source": "inferred from the CSV response (TAP schema types not exposed)",
        "dispositions": {
            field: _disposition_counts(frame[field]) for field in DISPOSITION_FIELDS
        },
        "checks": {
            "required_fields_present": True,
            "disposition_fields_are_separate_columns": (
                frame.columns.is_unique
                and all(field in frame.columns for field in DISPOSITION_FIELDS)
            ),
            "rows_with_both_dispositions": int(
                (frame["koi_disposition"].notna() & frame["koi_pdisposition"].notna()).sum()
            ),
            "rows_where_dispositions_differ": int((left != right).sum()),
        },
        "label_policy": {
            "status": "OPEN",
            "decision": "D-001",
            "note": "No label policy was selected by this snapshot.",
        },
        "software": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "requests": requests.__version__,
        },
        "notes": [
            "Raw response bytes were stored without modification.",
            "Field types are inferred from the CSV response.",
            "koi_disposition and koi_pdisposition are recorded separately.",
        ],
    }

    manifest_path = manifest_root / f"koi_cumulative_{stamp}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return SnapshotResult(
        snapshot_path=snapshot_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def verify_snapshot(snapshot_path: str | Path, manifest_path: str | Path) -> dict[str, Any]:
    """Verify a snapshot against its manifest checksum and row count."""
    snapshot = Path(snapshot_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    recorded = manifest["snapshot"]
    actual_digest = sha256_file(snapshot)
    frame = pd.read_csv(snapshot)
    return {
        "sha256_match": actual_digest == recorded["sha256"],
        "size_match": snapshot.stat().st_size == recorded["size_bytes"],
        "row_count_match": int(frame.shape[0]) == int(recorded["row_count"]),
        "sha256": actual_digest,
        "row_count": int(frame.shape[0]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    result = fetch_snapshot(
        raw_dir=args.raw_dir,
        manifest_dir=args.manifest_dir,
        timeout=args.timeout,
        force=args.force,
    )
    summary = {
        "snapshot": _relative_to_project(result.snapshot_path),
        "manifest": _relative_to_project(result.manifest_path),
        "sha256": result.manifest["snapshot"]["sha256"],
        "row_count": result.manifest["snapshot"]["row_count"],
        "dispositions": result.manifest["dispositions"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
